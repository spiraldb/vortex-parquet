// SPDX-License-Identifier: Apache-2.0

use parquet::basic::ZstdLevel;
use parquet::encodings::rle::RleEncoder;
use parquet::schema::parser::parse_message_type;
use vortex::VortexSessionDefault;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Bool;
use vortex::array::arrays::bool::BoolArrayExt;

use super::*;

fn descriptor(schema: &str) -> ColumnDescPtr {
    let schema = SchemaDescriptor::new(Arc::new(parse_message_type(schema).unwrap()));
    schema.column(0)
}
fn data_page(values: Bytes, count: usize) -> Page {
    Page::DataPage {
        buf: values,
        num_values: u32::try_from(count).unwrap(),
        encoding: Encoding::PLAIN,
        def_level_encoding: Encoding::RLE,
        rep_level_encoding: Encoding::RLE,
        statistics: None,
    }
}

#[test]
fn memory_plain_bool_borrows_the_payload_and_clips_the_tail() {
    let session = VortexSession::default();
    let mut ctx = session.create_execution_ctx();
    let payload = Bytes::from_static(&[0b1010_1101, 0xff]);
    let ptr = payload.as_ptr();
    let array = new_page_array(
        LazyParquetPage::new(
            data_page(payload, 9),
            2,
            Compression::UNCOMPRESSED,
            None,
            None,
        ),
        None,
        None,
        descriptor("message t { REQUIRED BOOLEAN v; }"),
        DType::Bool(vortex::dtype::Nullability::NonNullable),
        ReaderOptions::default(),
        Arc::new(ScanMetrics::default()),
    )
    .unwrap();
    let output = array.execute::<BoolArray>(&mut ctx).unwrap();
    let bits = output.to_bit_buffer();
    assert_eq!(bits.len(), 9);
    assert_eq!(bits.inner().as_ptr(), ptr);
    assert_eq!(
        bits.iter().collect::<Vec<_>>(),
        [true, false, true, true, false, true, false, true, true]
    );
}

#[test]
fn memory_sparse_fallback_uses_present_ranks_and_only_selected_validity() {
    let rows = 4097;
    let expected = (0..rows)
        .map(|i| (i % 13 != 0).then_some(i32::try_from(i * 19 + 7).unwrap()))
        .collect::<Vec<_>>();
    let mut levels = RleEncoder::new(1, rows * 2);
    for value in &expected {
        levels.put(u64::from(value.is_some()));
    }
    let presence = hybrid_array::Presence::encoded(
        Bytes::copy_from_slice(levels.flush_buffer()),
        rows,
        1,
        Encoding::RLE,
    );
    let payload = expected
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let mut decoder = get_decoder::<Int32Type>(
        descriptor("message t { OPTIONAL INT32 v; }"),
        Encoding::PLAIN,
    )
    .unwrap();
    decoder
        .set_data(Bytes::from(payload), expected.iter().flatten().count())
        .unwrap();
    let indices = vec![0, 1, 64, 65, 130, 2000, 4095, 4096];
    let mask = Mask::from_indices(rows, indices.clone());
    let (values, valid) =
        decode_masked::<Int32Type, i32>(decoder.as_mut(), Some(&presence), &mask).unwrap();
    let (values, validity) = scatter(values, valid);
    let session = VortexSession::default();
    let mut ctx = session.create_execution_ctx();
    let valid = validity.execute_mask(indices.len(), &mut ctx).unwrap();
    assert_eq!(values.len(), indices.len());
    for (i, &source) in indices.iter().enumerate() {
        assert_eq!(valid.value(i), expected[source].is_some());
        assert_eq!(values[i], expected[source].unwrap_or_default());
    }
}

#[test]
fn memory_dictionary_fallback_reuses_one_typed_table_and_independent_cursors() {
    let source = LazyParquetPage::new(
        Page::DictionaryPage {
            buf: Bytes::from(
                [10i32, 20, 30]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            ),
            num_values: 3,
            encoding: Encoding::PLAIN,
            is_sorted: false,
        },
        12,
        Compression::UNCOMPRESSED,
        None,
        None,
    );
    let descriptor = descriptor("message t { OPTIONAL INT32 v; }");
    let mut a = dictionary_decoder::new::<Int32Type>(&source, &descriptor).unwrap();
    let table = Arc::clone(source.shared.dictionary_table.get().unwrap());
    let mut b = dictionary_decoder::new::<Int32Type>(&source.clone(), &descriptor).unwrap();
    assert!(Arc::ptr_eq(
        &table,
        source.shared.dictionary_table.get().unwrap()
    ));
    let mut codes = RleEncoder::new(2, 64);
    for code in [0, 1, 1, 2, 0] {
        codes.put(code);
    }
    let mut bytes = vec![2];
    bytes.extend_from_slice(codes.flush_buffer());
    let bytes = Bytes::from(bytes);
    a.set_data(bytes.clone(), 5).unwrap();
    b.set_data(bytes, 5).unwrap();
    let mut out = [0; 5];
    assert_eq!(a.get(&mut out).unwrap(), 5);
    assert_eq!(out, [10, 20, 20, 30, 10]);
    assert_eq!(a.values_left(), 0);
    assert_eq!(b.skip(3).unwrap(), 3);
    let mut tail = [0; 2];
    assert_eq!(b.get(&mut tail).unwrap(), 2);
    assert_eq!(tail, [30, 10]);
}

#[test]
fn memory_crc_success_and_page_initialization_are_shared_by_clones() {
    let source = vec![7u8; 8192];
    let encoded = zstd::bulk::compress(&source, 3).unwrap();
    let crc = crc32fast::hash(&encoded);
    let page = LazyParquetPage::new(
        data_page(Bytes::from(encoded), source.len()),
        source.len(),
        Compression::ZSTD(ZstdLevel::default()),
        Some(crc),
        None,
    );
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let handles = (0..8)
        .map(|_| {
            let page = page.clone();
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                Arc::clone(page.page().unwrap())
            })
        })
        .collect::<Vec<_>>();
    let results = handles
        .into_iter()
        .map(|h| h.join().unwrap())
        .collect::<Vec<_>>();
    assert!(results.iter().all(|v| Arc::ptr_eq(v, &results[0])));
    assert!(page.shared.crc_verified.get().is_some());
    assert_eq!(&results[0].buffer()[..], source);
    let bad = LazyParquetPage::new(
        data_page(Bytes::from_static(&[1, 2, 3]), 3),
        3,
        Compression::UNCOMPRESSED,
        Some(0),
        None,
    );
    assert!(bad.page().is_err());
    assert!(bad.shared.crc_verified.get().is_none());
}

#[test]
fn memory_cached_dictionary_slice_retains_and_releases_its_backing_owner() {
    use std::sync::atomic::AtomicBool;
    struct Backing {
        bytes: Vec<u8>,
        dropped: Arc<AtomicBool>,
    }
    impl AsRef<[u8]> for Backing {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }
    impl Drop for Backing {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }
    let dropped = Arc::new(AtomicBool::new(false));
    let bytes = Bytes::from_owner(Backing {
        bytes: vec![0; 4096],
        dropped: Arc::clone(&dropped),
    });
    let reader = SegmentChunkReader::new(ByteBuffer::from(bytes), 0..4096, 4096).unwrap();
    let payload = reader.get_bytes(64, 12).unwrap();
    let array = new_page_array(
        LazyParquetPage::new(
            Page::DictionaryPage {
                buf: payload,
                num_values: 3,
                encoding: Encoding::PLAIN,
                is_sorted: false,
            },
            12,
            Compression::UNCOMPRESSED,
            None,
            None,
        ),
        None,
        None,
        descriptor("message t { REQUIRED INT32 v; }"),
        DType::Primitive(PType::I32, vortex::dtype::Nullability::NonNullable),
        ReaderOptions::default(),
        Arc::new(ScanMetrics::default()),
    )
    .unwrap();
    let cache = OnceLock::new();
    cache.set(array).unwrap();
    drop(reader);
    assert!(
        !dropped.load(Ordering::SeqCst),
        "small dictionary cache still owns the column backing"
    );
    drop(cache);
    assert!(
        dropped.load(Ordering::SeqCst),
        "reader/cache teardown releases the backing owner"
    );
}

#[test]
fn memory_raw_validity_and_dictionary_codes_share_the_same_presence_owner() {
    use arrow_array::{Int32Array, RecordBatch};
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::{WriterProperties, WriterVersion};
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::SerializedFileReader;
    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "v",
        arrow_schema::DataType::Int32,
        true,
    )]));
    let values = (0..4096)
        .map(|i| (i % 17 != 0).then_some(i / 128 % 5))
        .collect::<Vec<_>>();
    let expected = values.iter().map(Option::is_some).collect::<Vec<_>>();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(values))],
    )
    .unwrap();
    let properties = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut writer = ArrowWriter::try_new(Vec::new(), schema, Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    let bytes = Bytes::from(writer.into_inner().unwrap());
    let file = SerializedFileReader::new(bytes.clone()).unwrap();
    let column = file.metadata().row_group(0).column(0);
    let array = decode_page_reader(
        read_compressed_chunk(&bytes, column).unwrap(),
        &column.column_descr_ptr(),
        &DType::Primitive(PType::I32, vortex::dtype::Nullability::Nullable),
        Some(4096),
        ReaderOptions::default(),
        Arc::new(ScanMetrics::default()),
        Arc::new(OnceLock::new()),
    )
    .unwrap()
    .unwrap();
    let data = array.as_::<ParquetRleDictionary>().data();
    let session = VortexSession::default();
    let mut ctx = session.create_execution_ctx();
    let Validity::Array(valid) = array.validity().unwrap() else {
        panic!("mixed page validity");
    };
    let output = valid.execute::<BoolArray>(&mut ctx).unwrap();
    assert_eq!(output.to_bit_buffer().iter().collect::<Vec<_>>(), expected);
    assert!(data.page.shared.decompressed.get().is_none());
    let presence = data
        .page
        .shared
        .presence
        .get()
        .unwrap()
        .source
        .as_ref()
        .unwrap();
    let codes =
        decode_dictionary_codes(data, data.dictionary_values.as_ref().unwrap().len()).unwrap();
    assert!(hybrid_array::shares_presence(&codes, presence));
    assert!(Arc::ptr_eq(
        presence,
        &data.page.presence(1).unwrap().unwrap()
    ));
}

fn plain_with_requested_dtype(
    boolean: bool,
    optional: bool,
    present: &[bool],
    dtype: DType,
) -> (ArrayRef, *const u8) {
    let mut payload = Vec::new();
    if optional {
        let mut levels = RleEncoder::new(1, present.len() * 2 + 64);
        for &value in present {
            levels.put(u64::from(value));
        }
        let levels = levels.flush_buffer();
        payload.extend_from_slice(&u32::try_from(levels.len()).unwrap().to_le_bytes());
        payload.extend_from_slice(levels);
    }
    let value_offset = payload.len();
    let count = present.iter().filter(|&&v| v).count();
    if boolean {
        let bits = (0..count).map(|i| i % 3 != 1).collect::<BitBuffer>();
        payload.extend_from_slice(bits.inner().as_slice());
    } else {
        payload
            .extend((0..count).flat_map(|i| (i64::try_from(i).unwrap() * 37 - 111).to_le_bytes()));
    }
    let payload = Bytes::from(payload);
    let ptr = payload.as_ptr().wrapping_add(value_offset);
    let repetition = if optional { "OPTIONAL" } else { "REQUIRED" };
    let physical = if boolean {
        "BOOLEAN v"
    } else {
        "INT64 v (DECIMAL(15,2))"
    };
    let column = descriptor(&format!("message t {{ {repetition} {physical}; }}"));
    let bytes = payload.len();
    let array = new_page_array(
        LazyParquetPage::new(
            data_page(payload, present.len()),
            bytes,
            Compression::UNCOMPRESSED,
            None,
            None,
        ),
        None,
        None,
        column,
        dtype,
        ReaderOptions::default(),
        Arc::new(ScanMetrics::default()),
    )
    .unwrap();
    (array, ptr)
}

#[test]
fn memory_bool_and_decimal_keep_requested_nullability_through_full_and_filtered_decode() {
    use vortex::array::Canonical;
    use vortex::dtype::Nullability;
    let session = VortexSession::default();
    let mut ctx = session.create_execution_ctx();
    for boolean in [true, false] {
        for optional in [false, true] {
            let nullable = if optional {
                Nullability::NonNullable
            } else {
                Nullability::Nullable
            };
            let dtype = if boolean {
                DType::Bool(nullable)
            } else {
                DType::Decimal(DecimalDType::new(15, 2), nullable)
            };
            let (array, ptr) =
                plain_with_requested_dtype(boolean, optional, &[true; 9], dtype.clone());
            let output = array
                .clone()
                .execute::<Canonical>(&mut ctx)
                .unwrap()
                .into_array();
            assert_eq!(output.dtype(), &dtype);
            assert_eq!(output.len(), 9);
            if boolean {
                assert_eq!(output.as_::<Bool>().to_bit_buffer().inner().as_ptr(), ptr);
            }
            let selected = filter_page_parts(
                array.as_::<ParquetPlain>().data(),
                &dtype,
                &Mask::from_indices(9, [0, 2, 8]),
                &mut ctx,
            )
            .unwrap()
            .execute::<Canonical>(&mut ctx)
            .unwrap()
            .into_array();
            assert_eq!(selected.dtype(), &dtype);
            assert_eq!(selected.len(), 3);
        }
        let nullable_dtype = if boolean {
            DType::Bool(Nullability::Nullable)
        } else {
            DType::Decimal(DecimalDType::new(15, 2), Nullability::Nullable)
        };
        let target = nullable_dtype.as_nonnullable();
        let (array, _) =
            plain_with_requested_dtype(boolean, true, &[true, false, true], nullable_dtype);
        let data = array.as_::<ParquetPlain>().data();
        let selected = filter_page_parts(data, &target, &Mask::from_indices(3, [0, 2]), &mut ctx)
            .unwrap()
            .execute::<Canonical>(&mut ctx)
            .unwrap()
            .into_array();
        assert_eq!(selected.dtype(), &target);
        assert!(
            filter_page_parts(data, &target, &Mask::from_indices(3, [1]), &mut ctx)
                .and_then(|a| a.execute::<Canonical>(&mut ctx).map(|_| ()))
                .is_err()
        );
        let (invalid, _) = plain_with_requested_dtype(boolean, true, &[true, false, true], target);
        assert!(invalid.execute::<Canonical>(&mut ctx).is_err());
    }
}

#[test]
fn memory_selected_delta_prefix_does_not_skip_the_discarded_tail() {
    use parquet::encodings::encoding::get_encoder;
    let descriptor = descriptor("message t { REQUIRED INT32 v; }");
    let values = (0i32..4096).map(|i| i * 37 - i % 7).collect::<Vec<_>>();
    let mut encoder = get_encoder::<Int32Type>(Encoding::DELTA_BINARY_PACKED, &descriptor).unwrap();
    encoder.put(&values).unwrap();
    let bytes = encoder.flush_buffer().unwrap();
    let mut decoder =
        get_decoder::<Int32Type>(Arc::clone(&descriptor), Encoding::DELTA_BINARY_PACKED).unwrap();
    decoder.set_data(bytes.clone(), values.len()).unwrap();
    let (selected, validity) = decode_masked::<Int32Type, i32>(
        decoder.as_mut(),
        None,
        &Mask::from_indices(values.len(), [0, 1, 2]),
    )
    .unwrap();
    assert_eq!(selected, values[..3]);
    assert!(validity.is_none());
    assert_eq!(decoder.values_left(), values.len() - 3);
    let mut next = [0];
    decoder.get(&mut next).unwrap();
    assert_eq!(next[0], values[3]);
    let mut decoder = get_decoder::<Int32Type>(descriptor, Encoding::DELTA_BINARY_PACKED).unwrap();
    decoder.set_data(bytes, values.len()).unwrap();
    let (selected, _) =
        decode_masked::<Int32Type, i32>(decoder.as_mut(), None, &Mask::AllFalse(values.len()))
            .unwrap();
    assert!(selected.is_empty());
    assert_eq!(decoder.values_left(), values.len());
}

#[test]
fn memory_fixed_byte_lengths_are_a_constant_with_v2_presence_without_value_decompression() {
    let expected = (0..129).map(|i| i % 7 != 1).collect::<Vec<_>>();
    let present = expected.iter().filter(|&&v| v).count();
    let mut levels = RleEncoder::new(1, 512);
    for &value in &expected {
        levels.put(u64::from(value));
    }
    let levels = levels.flush_buffer();
    let mut payload = levels.to_vec();
    payload.extend_from_slice(&zstd::bulk::compress(&vec![0u8; present * 4], 3).unwrap());
    let raw = Page::DataPageV2 {
        buf: Bytes::from(payload),
        num_values: 129,
        encoding: Encoding::PLAIN,
        num_nulls: u32::try_from(129 - present).unwrap(),
        num_rows: 129,
        def_levels_byte_len: u32::try_from(levels.len()).unwrap(),
        rep_levels_byte_len: 0,
        is_compressed: true,
        statistics: None,
    };
    let page = LazyParquetPage::new(
        raw,
        levels.len() + present * 4,
        Compression::ZSTD(ZstdLevel::default()),
        None,
        Some(129 - present),
    );
    let shared = Arc::clone(&page.shared);
    let dtype = DType::Binary(vortex::dtype::Nullability::Nullable);
    let array = new_page_array(
        page,
        None,
        None,
        descriptor("message t { OPTIONAL FIXED_LEN_BYTE_ARRAY(4) v; }"),
        dtype.clone(),
        ReaderOptions::default(),
        Arc::new(ScanMetrics::default()),
    )
    .unwrap();
    let lengths = byte_length_page(array.as_::<ParquetPlain>().data(), &dtype)
        .unwrap()
        .unwrap();
    assert!(shared.decompressed.get().is_none());
    let session = VortexSession::default();
    let mut ctx = session.create_execution_ctx();
    let result = lengths.execute::<PrimitiveArray>(&mut ctx).unwrap();
    let mask = result
        .validity()
        .unwrap()
        .execute_mask(129, &mut ctx)
        .unwrap();
    for (i, &present) in expected.iter().enumerate() {
        assert_eq!(mask.value(i), present);
        if present {
            assert_eq!(result.as_slice::<u64>()[i], 4);
        }
    }
    assert!(
        shared.decompressed.get().is_none(),
        "fixed lengths and V2 presence need no value codec"
    );
}
