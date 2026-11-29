// SPDX-License-Identifier: Apache-2.0

use bytes::Bytes;
use parquet::basic::Encoding;
use vortex::buffer::{BitBuffer, BitBufferMut, ByteBuffer};

use super::hybrid_codes::{Run, RunParser};

#[cfg(test)]
thread_local! {
    static FAST_OUTPUT_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
pub(super) fn record_fast_output(count: usize) {
    FAST_OUTPUT_ROWS.with(|rows| rows.set(rows.get() + count));
}

pub(super) fn one_bit(data: &Bytes, count: usize, encoding: Encoding) -> Option<BitBuffer> {
    if encoding == Encoding::BIT_PACKED {
        let bytes = count.div_ceil(8);
        data.get(..bytes)?;
        return Some(BitBuffer::new(ByteBuffer::from(data.slice(..bytes)), count));
    }
    if encoding != Encoding::RLE {
        return None;
    }
    if count == 0 {
        return Some(BitBuffer::new_unset(0));
    }
    let mut parser = RunParser::new(data, 1, count);
    let first = parser.next()?;
    if parser.remaining == 0 {
        return Some(match first {
            Run::Repeated { value, count } => {
                if value == 1 {
                    BitBuffer::new_set(count)
                } else {
                    BitBuffer::new_unset(count)
                }
            }
            Run::Packed { range, count } => {
                let bytes = data.slice(range.start..range.start + count.div_ceil(8));
                BitBuffer::new(ByteBuffer::from(bytes), count)
            }
        });
    }
    let mut output = BitBufferMut::with_capacity(count);
    let mut owner = None;
    append(&mut output, &mut owner, data, first);
    while parser.remaining != 0 {
        append(&mut output, &mut owner, data, parser.next()?);
    }
    Some(output.freeze())
}

fn append(output: &mut BitBufferMut, owner: &mut Option<ByteBuffer>, data: &Bytes, run: Run) {
    match run {
        Run::Repeated { value, count } => output.append_n(value == 1, count),
        Run::Packed { range, count } => {
            let owner = owner.get_or_insert_with(|| ByteBuffer::from(data.clone()));
            let bits = BitBuffer::new(
                owner.slice(range.start..range.start + count.div_ceil(8)),
                count,
            );
            output.append_buffer(&bits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::encodings::rle::{RleDecoder, RleEncoder};

    fn reference(data: Bytes, count: usize, maximum: i16) -> Vec<bool> {
        let width = u8::try_from(16 - maximum.leading_zeros()).unwrap();
        let mut decoder = RleDecoder::new(width);
        decoder.set_data(data).unwrap();
        let mut levels = vec![0i16; count];
        assert_eq!(decoder.get_batch(&mut levels).unwrap(), count);
        levels.into_iter().map(|level| level == maximum).collect()
    }

    #[test]
    fn packed_flat_levels_alias_the_clipped_payload() {
        for count in [1usize, 5, 8, 9, 16] {
            let data = Bytes::from_static(&[5, 0x96, 0xff]);
            let bits = crate::pages::decode_levels(data.clone(), count, 1, Encoding::RLE).unwrap();
            assert_eq!(bits.inner().as_ptr(), data.as_ptr().wrapping_add(1));
            assert_eq!(bits.len(), count);
            assert_eq!(bits.iter().collect::<Vec<_>>(), reference(data, count, 1));
        }
        let data = Bytes::from_static(&[0x96, 0xff]);
        let bits = crate::pages::decode_levels(data.clone(), 9, 1, Encoding::BIT_PACKED).unwrap();
        assert_eq!(bits.inner().as_ptr(), data.as_ptr());
        assert_eq!(
            bits.iter().collect::<Vec<_>>(),
            [false, true, true, false, true, false, false, true, true]
        );
    }

    #[test]
    fn mixed_flat_runs_keep_nulls_and_unaligned_word_tails_exact() {
        for count in [0usize, 1, 7, 8, 9, 63, 64, 65, 129, 4099] {
            let expected = (0..count)
                .map(|i| i % 197 < 129 && i % 17 != 4)
                .collect::<Vec<_>>();
            let mut encoder = RleEncoder::new(1, count * 2 + 128);
            for &value in &expected {
                encoder.put(u64::from(value));
            }
            let data = Bytes::copy_from_slice(encoder.flush_buffer());
            let bits = one_bit(&data, count, Encoding::RLE).unwrap();
            assert_eq!(bits.iter().collect::<Vec<_>>(), expected);
            assert_eq!(bits.iter().collect::<Vec<_>>(), reference(data, count, 1));
        }
        // Three TRUEs, eight packed bits, five FALSEs, then three logical tail bits.
        let data = Bytes::from_static(&[6, 1, 3, 0x96, 10, 0, 3, 0xe9]);
        let bits = one_bit(&data, 19, Encoding::RLE).unwrap();
        assert_eq!(
            bits.iter().collect::<Vec<_>>(),
            [
                true, true, true, false, true, true, false, true, false, false, true, false, false,
                false, false, false, true, false, false
            ]
        );
        assert_eq!(bits.iter().collect::<Vec<_>>(), reference(data, 19, 1));
    }

    #[test]
    fn legacy_short_padding_and_higher_definition_levels_keep_the_reference_route() {
        let data = Bytes::from_static(&[5, 0x96]);
        assert!(one_bit(&data, 5, Encoding::RLE).is_none());
        let actual = crate::pages::decode_levels(data.clone(), 5, 1, Encoding::RLE).unwrap();
        assert_eq!(actual.iter().collect::<Vec<_>>(), reference(data, 5, 1));
        let expected = [0u64, 1, 2, 3, 3, 2, 1, 0, 3];
        let mut encoder = RleEncoder::new(2, 128);
        for level in expected {
            encoder.put(level);
        }
        let data = Bytes::copy_from_slice(encoder.flush_buffer());
        let actual =
            crate::pages::decode_levels(data.clone(), expected.len(), 3, Encoding::RLE).unwrap();
        assert_eq!(
            actual.iter().collect::<Vec<_>>(),
            expected.map(|level| level == 3)
        );
        assert_eq!(
            actual.iter().collect::<Vec<_>>(),
            reference(data, expected.len(), 3)
        );
    }

    #[test]
    fn serialized_v1_v2_plain_and_split_values_preserve_mixed_nulls() {
        use super::super::{
            LazyParquetPage, new_page_array, read_compressed_chunk, value_stream_and_levels,
        };
        use crate::metrics::ScanMetrics;
        use crate::options::ReaderOptions;
        use arrow_array::{Int32Array, RecordBatch};
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::{WriterProperties, WriterVersion};
        use parquet::file::reader::FileReader;
        use parquet::file::serialized_reader::SerializedFileReader;
        use std::sync::Arc;
        use vortex::VortexSessionDefault;
        use vortex::array::VortexSessionExecute;
        use vortex::array::arrays::PrimitiveArray;
        use vortex::dtype::{DType, Nullability, PType};
        use vortex::session::VortexSession;
        let expected = (0..4099)
            .map(|i| (i % 197 < 129 && i % 17 != 4).then_some(i * 19 + 11))
            .collect::<Vec<_>>();
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "v",
            arrow_schema::DataType::Int32,
            true,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(expected.clone()))],
        )
        .unwrap();
        let session = VortexSession::default();
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            for encoding in [Encoding::PLAIN, Encoding::BYTE_STREAM_SPLIT] {
                let properties = WriterProperties::builder()
                    .set_writer_version(version)
                    .set_dictionary_enabled(false)
                    .set_encoding(encoding)
                    .set_compression(parquet::basic::Compression::ZSTD(Default::default()))
                    .set_data_page_row_count_limit(8192)
                    .build();
                let mut writer =
                    ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(properties))
                        .unwrap();
                writer.write(&batch).unwrap();
                let bytes = Bytes::from(writer.into_inner().unwrap());
                let file = SerializedFileReader::new(bytes.clone()).unwrap();
                let column = file.metadata().row_group(0).column(0);
                let pages = read_compressed_chunk(&bytes, column).unwrap();
                let mut row = 0;
                for page in pages.into_iter().filter(LazyParquetPage::is_data_page) {
                    assert!(page.shared.decompressed.get().is_none());
                    let decoded = page.page().unwrap();
                    assert_eq!(decoded.encoding(), encoding);
                    let (values, levels) = value_stream_and_levels(decoded, 1).unwrap();
                    let levels = levels.unwrap();
                    let actual = one_bit(&levels.bytes, levels.count, levels.encoding).unwrap();
                    let count = actual.len();
                    assert_eq!(
                        actual.iter().collect::<Vec<_>>(),
                        expected[row..row + count]
                            .iter()
                            .map(Option::is_some)
                            .collect::<Vec<_>>()
                    );
                    assert!(!values.is_empty());
                    let array = new_page_array(
                        page,
                        None,
                        None,
                        column.column_descr_ptr(),
                        DType::Primitive(PType::I32, Nullability::Nullable),
                        ReaderOptions::default(),
                        Arc::new(ScanMetrics::default()),
                    )
                    .unwrap();
                    let before = FAST_OUTPUT_ROWS.with(std::cell::Cell::get);
                    let output = array
                        .execute::<PrimitiveArray>(&mut session.create_execution_ctx())
                        .unwrap();
                    assert_eq!(
                        FAST_OUTPUT_ROWS.with(std::cell::Cell::get) - before,
                        count,
                        "canonical value execution must use flat bits, not the i16 fallback"
                    );
                    let mask = output
                        .validity()
                        .unwrap()
                        .execute_mask(count, &mut session.create_execution_ctx())
                        .unwrap();
                    for (i, expected) in expected[row..row + count].iter().enumerate() {
                        assert_eq!(mask.value(i), expected.is_some());
                        if let Some(expected) = expected {
                            assert_eq!(output.as_slice::<i32>()[i], *expected);
                        }
                    }
                    row += count;
                }
                assert_eq!(row, expected.len());
            }
        }
    }
}
