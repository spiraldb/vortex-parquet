// SPDX-License-Identifier: Apache-2.0

//! Parquet data pages as lazy Vortex arrays.
//!
//! Parquet's wire encodings are not Vortex encodings. In particular, Parquet's hybrid RLE/bit-pack
//! stream is not FastLanes bit-packing. This module therefore keeps the Parquet page and uses
//! parquet-rs's decoders, with a direct PLAIN byte-array path. The array boundary is useful: scalar
//! functions can be fused with the decoder later, without changing the layout or teaching the scan
//! engine about Parquet.

// Parquet keeps BIT_PACKED and PLAIN_DICTIONARY for reading legacy files. They still need distinct
// Vortex wrapper vtables even though new writers should not emit them.
#![allow(deprecated)]

mod buffer_pool;
mod codec;
mod dictionary_decoder;
mod dictionary_set;
mod hybrid_array;
mod hybrid_codes;
mod levels;
#[cfg(test)]
mod memory_tests;
mod page_validity;
mod utf8;

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
mod neon_compare;

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
mod neon_narrow;

use std::any::Any;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::io::Read;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::Arc;
use std::sync::Once;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use parking_lot::Mutex;
use parquet::basic::Compression;
use parquet::basic::Encoding;
use parquet::basic::Type as PhysicalType;
use parquet::column::page::Page;
use parquet::column::reader::ColumnReaderImpl;
use parquet::compression::CodecOptions;
use parquet::compression::create_codec;
use parquet::data_type::BoolType;
use parquet::data_type::ByteArray;
use parquet::data_type::ByteArrayType;
use parquet::data_type::DataType as ParquetDataType;
use parquet::data_type::DoubleType;
use parquet::data_type::FixedLenByteArray;
use parquet::data_type::FixedLenByteArrayType;
use parquet::data_type::FloatType;
use parquet::data_type::Int32Type;
use parquet::data_type::Int64Type;
use parquet::data_type::Int96;
use parquet::data_type::Int96Type;
use parquet::encodings::decoding::Decoder;
use parquet::encodings::decoding::get_decoder;
use parquet::encodings::rle::RleDecoder;
use parquet::file::metadata::ColumnChunkMetaData;
use parquet::file::reader::ChunkReader;
use parquet::file::serialized_reader::SerializedPageReader;
use parquet::format::PageHeader;
#[allow(deprecated)]
use parquet::format::PageLocation;
use parquet::format::PageType;
use parquet::schema::types::ColumnDescPtr;
use parquet::schema::types::SchemaDescriptor;
use parquet::thrift::TSerializable;
use parquet::util::bit_util::BitReader;
use parquet::util::bit_util::num_required_bits;
use thrift::protocol::TCompactInputProtocol;
use vortex::array::Array;
use vortex::array::ArrayEq;
use vortex::array::ArrayHash;
use vortex::array::ArrayParts;
use vortex::array::ArrayRef;
use vortex::array::ArraySlots;
use vortex::array::ArrayView;
use vortex::array::EqMode;
use vortex::array::ExecutionCtx;
use vortex::array::ExecutionResult;
use vortex::array::IntoArray;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::Chunked;
use vortex::array::arrays::ChunkedArray;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::DecimalArray;
use vortex::array::arrays::Dict;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::ExtensionArray;
use vortex::array::arrays::Filter;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::ScalarFn;
use vortex::array::arrays::ScalarFnArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::arrays::decimal::copy_to_canonical_width;
use vortex::array::arrays::dict::TakeExecute;
use vortex::array::arrays::dict::TakeExecuteAdaptor;
use vortex::array::arrays::filter::FilterExecuteAdaptor;
use vortex::array::arrays::filter::FilterKernel;
use vortex::array::arrays::primitive::PrimitiveArrayExt;
use vortex::array::arrays::scalar_fn::AnyScalarFn;
use vortex::array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex::array::arrays::slice::SliceExecuteAdaptor;
use vortex::array::arrays::slice::SliceKernel;
use vortex::array::arrays::varbinview::BinaryView;
use vortex::array::buffer::BufferHandle;
use vortex::array::builders::ArrayBuilder;
use vortex::array::builders::VarBinViewBuilder;
use vortex::array::builders::builder_with_capacity;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::optimizer::kernels::ArrayKernelsExt;
use vortex::array::optimizer::rules::ArrayParentReduceRule;
use vortex::array::stats::Precision;
use vortex::array::stats::Stat;
use vortex::array::validity::Validity;
use vortex::array::vtable::OperationsVTable;
use vortex::array::vtable::VTable;
use vortex::array::vtable::ValidityVTable;
use vortex::array::vtable::with_empty_buffers;
use vortex::buffer::Alignment;
use vortex::buffer::BitBuffer;
use vortex::buffer::BitBufferMut;
use vortex::buffer::Buffer;
use vortex::buffer::BufferMut;
use vortex::buffer::ByteBuffer;
use vortex::dtype::DType;
use vortex::dtype::DecimalDType;
use vortex::dtype::NativeDecimalType;
use vortex::dtype::NativePType;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::error::vortex_panic;
use vortex::extension::datetime::AnyTemporal;
use vortex::extension::datetime::TemporalMetadata;
use vortex::extension::datetime::TimeUnit;
use vortex::functions::byte_length::ByteLength;
use vortex::functions::byte_length::ByteLengthExecuteAdaptor;
use vortex::functions::byte_length::ByteLengthKernel;
use vortex::functions::like::Like;
use vortex::functions::like::LikeExecuteAdaptor;
use vortex::functions::like::LikeKernel;
use vortex::functions::like::LikeOptions;
use vortex::mask::Mask;
use vortex::scalar::Scalar;
use vortex::scalar_fn::ScalarFnVTable;
use vortex::scalar_fn::builtin::cast::Cast;
use vortex::scalar_fn::builtin::cast::CastExecuteAdaptor;
use vortex::scalar_fn::builtin::cast::CastKernel;
use vortex::scalar_fn::builtin::compare::Compare;
use vortex::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex::scalar_fn::builtin::compare::CompareKernel;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex::session::SessionExt;
use vortex::session::SessionVar;
use vortex::session::VortexSession;
use vortex::session::registry::CachedId;

use crate::chunk_reader::SegmentChunkReader;
use crate::metrics::ScanMetrics;
use crate::options::ReaderOptions;
use crate::options::SnappyDecoderKind;

/// Returns the physical leaf for a top-level field when that field is represented by one leaf.
pub fn single_leaf_index(schema: &SchemaDescriptor, root_column: usize) -> Option<usize> {
    let mut found = None;
    for leaf in 0..schema.num_columns() {
        if schema.get_column_root_idx(leaf) == root_column {
            if found.is_some() {
                return None;
            }
            found = Some(leaf);
        }
    }
    found
}

/// Byte values retained when a fused predicate decodes them before projection.
#[derive(Debug)]
struct DecodedByteValues {
    values: ByteValues,
    valid: Option<BitBuffer>,
}

/// PLAIN values borrow one page buffer instead of allocating a reference-counted `Bytes` handle
/// for every row. Other encodings can reconstruct strings, so retain their decoder-owned values.
#[derive(Debug)]
enum ByteValues {
    Plain {
        buffer: ByteBuffer,
        views: Buffer<BinaryView>,
        utf8_validated: OnceLock<()>,
    },
    Decoded(Vec<ByteArray>),
}

impl ByteValues {
    fn len(&self) -> usize {
        match self {
            Self::Plain { views, .. } => views.len(),
            Self::Decoded(values) => values.len(),
        }
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = &[u8]> + Clone {
        (0..self.len()).map(|index| match self {
            Self::Plain { buffer, views, .. } => {
                let view = &views[index];
                if view.is_inlined() {
                    view.as_inlined().value()
                } else {
                    let view = view.as_view();
                    let start = view.offset as usize;
                    &buffer[start..start + view.size as usize]
                }
            }
            Self::Decoded(values) => values[index].data(),
        })
    }
}

/// A Parquet page whose outer compression is deliberately left intact.
///
/// `Page` is used for the header-derived shape because parquet-rs's value decoders already consume
/// it, but its buffer is still the compressed wire payload until [`Self::page`] is called.  The
/// decompressed page is retained only by arrays which are still live; dropping the array releases
/// both buffers and prevents a scan-wide decompression cache.
#[derive(Clone, Debug)]
struct LazyParquetPage {
    compressed: Arc<Page>,
    uncompressed_size: usize,
    compression: Compression,
    crc: Option<u32>,
    null_count: Option<usize>,
    shared: Arc<PageSharedState>,
    snappy_decoder: Option<SnappyDecoderKind>,
}

#[derive(Debug, Default)]
struct PageSharedState {
    decompressed: OnceLock<Arc<Page>>,
    initialized: Mutex<()>,
    crc_verified: OnceLock<()>,
    dictionary_table: OnceLock<Arc<dyn Any + Send + Sync>>,
    presence: OnceLock<PresenceDomain>,
}

#[derive(Debug)]
struct PresenceDomain {
    maximum: i16,
    source: Option<Arc<hybrid_array::Presence>>,
}

impl LazyParquetPage {
    fn new(
        compressed: Page,
        uncompressed_size: usize,
        compression: Compression,
        crc: Option<u32>,
        null_count: Option<usize>,
    ) -> Self {
        Self {
            compressed: Arc::new(compressed),
            uncompressed_size,
            compression,
            crc,
            null_count,
            shared: Arc::new(PageSharedState::default()),
            snappy_decoder: None,
        }
    }

    fn encoding(&self) -> Encoding {
        self.compressed.encoding()
    }

    fn num_values(&self) -> u32 {
        self.compressed.num_values()
    }

    fn is_data_page(&self) -> bool {
        self.compressed.is_data_page()
    }

    fn is_dictionary_page(&self) -> bool {
        self.compressed.is_dictionary_page()
    }

    fn page(&self) -> VortexResult<&Arc<Page>> {
        if let Some(page) = self.shared.decompressed.get() {
            return Ok(page);
        }
        let uncompressed = self.compression == Compression::UNCOMPRESSED
            || matches!(
                self.compressed.as_ref(),
                Page::DataPageV2 {
                    is_compressed: false,
                    ..
                }
            );
        if uncompressed && (self.crc.is_none() || self.shared.crc_verified.get().is_some()) {
            return Ok(&self.compressed);
        }
        // Only first-use work is serialized. Errors leave initialization retryable.
        let _initializing = self.shared.initialized.lock();
        if let Some(page) = self.shared.decompressed.get() {
            return Ok(page);
        }
        self.verify_crc()?;
        if uncompressed {
            return Ok(&self.compressed);
        }
        if self.shared.decompressed.get().is_none() {
            let page = decompress_page(
                self.compressed.as_ref(),
                self.uncompressed_size,
                self.compression,
                self.snappy_decoder,
            )?;
            drop(self.shared.decompressed.set(Arc::new(page)));
        }
        self.shared
            .decompressed
            .get()
            .ok_or_else(|| vortex_err!("Parquet page decompression cache was not initialized"))
    }
    // Callers hold shared.initialized while publishing verification.
    fn verify_crc(&self) -> VortexResult<()> {
        if let Some(expected) = self
            .crc
            .filter(|_| self.shared.crc_verified.get().is_none())
        {
            let actual = crc32fast::hash(self.compressed.buffer());
            vortex_ensure!(
                actual == expected,
                "Parquet page CRC mismatch: expected {expected:#010x}, found {actual:#010x}"
            );
            let _ = self.shared.crc_verified.set(());
        }
        Ok(())
    }

    /// Only definition-level framing may use this view: V2 values can still be compressed.
    fn levels_page(&self) -> VortexResult<&Arc<Page>> {
        if matches!(self.compressed.as_ref(), Page::DataPageV2 { .. }) {
            if self.crc.is_some() && self.shared.crc_verified.get().is_none() {
                let _initializing = self.shared.initialized.lock();
                self.verify_crc()?;
            }
            Ok(&self.compressed)
        } else {
            self.page()
        }
    }

    fn presence(&self, maximum: i16) -> VortexResult<Option<Arc<hybrid_array::Presence>>> {
        if self.shared.presence.get().is_none() {
            // Level framing is captured before any code-initialization lock. V2 does not
            // decompress values here. This source owns bytes/metadata only, never this page.
            let page = self.levels_page()?;
            let (_, source) = dictionary_stream_and_presence(page, maximum, self.null_count)?;
            drop(self.shared.presence.set(PresenceDomain { maximum, source }));
        }
        let domain = self
            .shared
            .presence
            .get()
            .ok_or_else(|| vortex_err!("page presence publication"))?;
        vortex_ensure!(
            domain.maximum == maximum,
            "shared page definition domain changed"
        );
        Ok(domain.source.clone())
    }
}

fn decompress_page(
    compressed: &Page,
    uncompressed_size: usize,
    compression: Compression,
    snappy_decoder: Option<SnappyDecoderKind>,
) -> VortexResult<Page> {
    let offset = match compressed {
        Page::DataPageV2 {
            def_levels_byte_len,
            rep_levels_byte_len,
            ..
        } => usize::try_from(*def_levels_byte_len)?
            .checked_add(usize::try_from(*rep_levels_byte_len)?)
            .ok_or_else(|| vortex_err!("Parquet V2 level byte lengths overflow usize"))?,
        _ => 0,
    };
    vortex_ensure!(
        offset <= compressed.buffer().len() && offset <= uncompressed_size,
        "Parquet page level prefix exceeds its payload"
    );
    let mut buffer = buffer_pool::PageBuffer::new(uncompressed_size);
    let output = &mut buffer.0;
    output.extend_from_slice(&compressed.buffer()[..offset]);
    let expected_values = uncompressed_size - offset;
    if matches!(compression, Compression::ZSTD(_)) {
        if expected_values != 0 {
            codec::zstd(&compressed.buffer()[offset..], output, expected_values)?;
        }
    } else if compression == Compression::SNAPPY
        && let Some(decode) = snappy_decoder
    {
        match decode {
            SnappyDecoderKind::Slice(decode) => {
                output.resize(uncompressed_size, 0);
                if expected_values != 0 {
                    decode(&compressed.buffer()[offset..], &mut output[offset..])?;
                }
            }
            SnappyDecoderKind::Append(decode) => {
                if expected_values != 0 {
                    decode(&compressed.buffer()[offset..], output, expected_values)?;
                }
            }
        }
    } else {
        let mut codec = create_codec(compression, &CodecOptions::default())
            .map_err(|error| vortex_err!("failed to construct Parquet page codec: {error}"))?
            .ok_or_else(|| vortex_err!("compressed Parquet page has no decompressor"))?;
        if expected_values != 0 {
            codec
                .decompress(
                    &compressed.buffer()[offset..],
                    output,
                    Some(expected_values),
                )
                .map_err(|error| vortex_err!("failed to decompress Parquet page: {error}"))?;
        }
    }
    vortex_ensure!(
        output.len() == uncompressed_size,
        "Parquet page decompressed to {} bytes, expected {uncompressed_size}",
        output.len()
    );
    let buf = buffer.into_bytes();
    Ok(match compressed {
        Page::DataPage {
            num_values,
            encoding,
            def_level_encoding,
            rep_level_encoding,
            statistics,
            ..
        } => Page::DataPage {
            buf,
            num_values: *num_values,
            encoding: *encoding,
            def_level_encoding: *def_level_encoding,
            rep_level_encoding: *rep_level_encoding,
            statistics: statistics.clone(),
        },
        Page::DataPageV2 {
            num_values,
            encoding,
            num_nulls,
            num_rows,
            def_levels_byte_len,
            rep_levels_byte_len,
            is_compressed,
            statistics,
            ..
        } => Page::DataPageV2 {
            buf,
            num_values: *num_values,
            encoding: *encoding,
            num_nulls: *num_nulls,
            num_rows: *num_rows,
            def_levels_byte_len: *def_levels_byte_len,
            rep_levels_byte_len: *rep_levels_byte_len,
            is_compressed: *is_compressed,
            statistics: statistics.clone(),
        },
        Page::DictionaryPage {
            num_values,
            encoding,
            is_sorted,
            ..
        } => Page::DictionaryPage {
            buf,
            num_values: *num_values,
            encoding: *encoding,
            is_sorted: *is_sorted,
        },
    })
}

/// Per-page state.
#[derive(Clone, Debug)]
pub struct ParquetPageData {
    identity: u64,
    page: LazyParquetPage,
    dictionary: Option<LazyParquetPage>,
    dictionary_values: Option<ArrayRef>,
    descriptor: ColumnDescPtr,
    options: ReaderOptions,
    metrics: Arc<ScanMetrics>,
    decoded_bytes: Arc<OnceLock<DecodedByteValues>>,
    dictionary_codes: Arc<OnceLock<ArrayRef>>,
    validity_array: Arc<OnceLock<ArrayRef>>,
}

impl Display for ParquetPageData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.page.encoding())
    }
}

impl ArrayHash for ParquetPageData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.identity.hash(state);
    }
}

impl ArrayEq for ParquetPageData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.identity == other.identity
    }
}

impl ParquetPageData {
    /// The Parquet value encoding used by this page.
    pub fn encoding(&self) -> Encoding {
        self.page.encoding()
    }

    /// Decompresses this page on first use and returns parquet-rs's decoder input.
    pub fn page(&self) -> VortexResult<&Arc<Page>> {
        self.page.page()
    }

    /// Borrow a null-free PLAIN INT32 payload for decoding signed 16-bit output ranges.
    ///
    /// The requested logical type must be i16. Required pages and optional pages
    /// with one canonical all-present definition-level run are supported; other pages return
    /// `None`. Payload length is checked here, and each decoded range checks its values' bounds.
    pub fn plain_i16_view(&self, dtype: &DType) -> VortexResult<Option<PlainI16Page>> {
        if self.page.encoding() != Encoding::PLAIN
            || !self.page.is_data_page()
            || self.descriptor.physical_type() != PhysicalType::INT32
            || self.descriptor.max_rep_level() != 0
            || !matches!(dtype, DType::Primitive(PType::I16, _))
        {
            return Ok(None);
        }
        let page = self.page.page()?;
        let values = match self.descriptor.max_def_level() {
            0 => value_stream_and_validity(page, 0)?.0,
            1 => match single_present_run_values(page) {
                Some(values) => values,
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        let length = usize::try_from(self.page.num_values())?
            .checked_mul(4)
            .ok_or_else(|| vortex_err!("PLAIN numeric payload length overflow"))?;
        vortex_ensure!(length <= values.len(), "truncated PLAIN numeric payload");
        Ok(Some(PlainI16Page {
            values: values.slice(..length),
        }))
    }
}

/// A shared, null-free PLAIN INT32 payload decoded into signed 16-bit output on demand.
#[derive(Clone)]
pub struct PlainI16Page {
    values: Bytes,
}

impl PlainI16Page {
    /// Number of values in the page.
    pub fn len(&self) -> usize {
        self.values.len() / 4
    }

    /// Whether the page contains no values.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Decode a range into caller-owned slots, validating the signed 16-bit domain.
    ///
    /// The destination length must equal the range length. On success every slot is initialized.
    /// On error its contents are unspecified; values outside the requested range are not decoded.
    pub fn decode_range_into(
        &self,
        range: Range<usize>,
        output: &mut [MaybeUninit<i16>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            range.start <= range.end && range.end <= self.len(),
            "PLAIN narrow range is out of bounds"
        );
        vortex_ensure!(
            output.len() == range.len(),
            "PLAIN narrow output length mismatch"
        );
        let (values, _) = self.values[range.start * 4..range.end * 4].as_chunks::<4>();
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        // SAFETY: compiled only for little-endian aarch64 with NEON; lengths were checked above.
        let in_range = unsafe { neon_narrow::i16_values_into(values, output) };
        #[cfg(not(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        )))]
        let in_range = {
            let mut lost_bits = 0i32;
            for (bytes, slot) in values.iter().zip(output) {
                let low = i16::from_le_bytes([bytes[0], bytes[1]]);
                lost_bits |= i32::from_le_bytes(*bytes) ^ i32::from(low);
                slot.write(low);
            }
            lost_bits == 0
        };
        vortex_ensure!(in_range, "PLAIN integer value exceeds logical i16 range");
        Ok(())
    }
}

fn validate_page(
    data: &ParquetPageData,
    dtype: &DType,
    len: usize,
    slots: &[Option<ArrayRef>],
    encoding: Encoding,
) -> VortexResult<()> {
    vortex_ensure!(
        data.page.is_data_page() || data.page.is_dictionary_page(),
        "a Parquet page array must hold a data or dictionary page"
    );
    vortex_ensure!(
        data.page.encoding() == encoding,
        "page encoding does not match its vtable"
    );
    vortex_ensure!(
        usize::try_from(data.page.num_values())? == len,
        "Parquet page value count does not match array length"
    );
    vortex_ensure!(
        slots.len() == 1,
        "Parquet page array expects one validity slot"
    );
    if let Some(validity) = &slots[0] {
        vortex_ensure!(
            dtype.is_nullable(),
            "non-nullable page has a validity array"
        );
        vortex_ensure!(validity.len() == len, "page validity length mismatch");
    }
    Ok(())
}

macro_rules! parquet_page_encoding {
    ($vtable:ident, $array:ident, $id:literal, $encoding:path) => {
        #[doc = concat!("A lazy Vortex array holding a Parquet `", stringify!($encoding), "` page.")]
        pub type $array = Array<$vtable>;

        #[doc = concat!("VTable for Parquet `", stringify!($encoding), "` pages.")]
        #[derive(Clone, Debug)]
        pub struct $vtable;

        impl VTable for $vtable {
            type TypedArrayData = ParquetPageData;
            type OperationsVTable = Self;
            type ValidityVTable = Self;

            fn id(&self) -> vortex::array::ArrayId {
                static ID: CachedId = CachedId::new($id);
                *ID
            }

            fn validate(
                &self,
                data: &Self::TypedArrayData,
                dtype: &DType,
                len: usize,
                slots: &[Option<ArrayRef>],
            ) -> VortexResult<()> {
                validate_page(data, dtype, len, slots, $encoding)
            }

            fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
                0
            }

            fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
                vortex_panic!("Parquet page array buffer index {idx} out of bounds")
            }

            fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
                None
            }

            fn with_buffers(
                &self,
                array: ArrayView<'_, Self>,
                buffers: &[BufferHandle],
            ) -> VortexResult<ArrayParts<Self>> {
                with_empty_buffers(self, array, buffers)
            }

            fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
                match idx {
                    0 => "validity".to_owned(),
                    _ => vortex_panic!("Parquet page array slot {idx} out of bounds"),
                }
            }

            fn execute(
                array: Array<Self>,
                ctx: &mut ExecutionCtx,
            ) -> VortexResult<ExecutionResult> {
                if matches!(array.dtype(), DType::Utf8(_) | DType::Binary(_))
                    && let Some(values) = binary_dictionary_values(array.data())?
                {
                    let codes = decode_dictionary_codes(array.data(), values.len())?;
                    let dictionary = DictArray::try_new(codes, values)?.into_array();
                    return Ok(ExecutionResult::done(if array.dtype().is_utf8() {
                        utf8::validate_selected(dictionary, array.dtype())?
                    } else {
                        dictionary
                    }));
                }
                Ok(ExecutionResult::done(decode_page_parts(
                    array.data(),
                    array.dtype(),
                    ctx,
                )?))
            }
        }

        impl ArrayParentReduceRule<$vtable> for $vtable {
            type Parent = AnyScalarFn;

            fn reduce_parent(
                &self,
                array: ArrayView<'_, $vtable>,
                parent: ArrayView<'_, ScalarFn>,
                child_idx: usize,
            ) -> VortexResult<Option<ArrayRef>> {
                reduce_page_parent(array, $vtable, parent.as_ref(), child_idx)
            }
        }

        impl FilterKernel for $vtable {
            fn filter(
                array: ArrayView<'_, Self>,
                mask: &Mask,
                ctx: &mut ExecutionCtx,
            ) -> VortexResult<Option<ArrayRef>> {
                let threshold = array
                    .data()
                    .options
                    .filter_kernel_threshold(array.data().encoding());
                // Keep i32 dictionaries on the encoded-code filter path, like i64 and Decimal.
                // A dense row mask can still select compact RLE code runs.
                if (matches!(array.dtype(), DType::Utf8(_) | DType::Binary(_))
                    || array.data().dictionary_codes.get().is_some()
                    || small_dictionary(array.data())
                    || (matches!(
                        $encoding,
                        Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
                    ) && (mask.density() <= threshold
                        || matches!(
                            array.dtype(),
                            DType::Decimal(..) | DType::Primitive(PType::I32 | PType::I64, _)
                        ))))
                    && let Some(dictionary) = reduce_dictionary_page(array.data(), array.dtype())?
                {
                    return Ok(Some(dictionary.filter(mask.clone())?));
                }
                if mask.density() > threshold {
                    return Ok(None);
                }
                array.data().metrics.record_decoder_filter();
                Ok(Some(filter_page_parts(
                    array.data(),
                    array.dtype(),
                    mask,
                    ctx,
                )?))
            }
        }

        impl TakeExecute for $vtable {
            fn take(
                array: ArrayView<'_, Self>,
                indices: &ArrayRef,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<Option<ArrayRef>> {
                if !matches!(
                    array.dtype(),
                    DType::Primitive(..) | DType::Bool(..) | DType::Decimal(..)
                ) {
                    return Ok(None);
                }
                reduce_dictionary_page(array.data(), array.dtype())?
                    .map(|dictionary| dictionary.take(indices.clone()))
                    .transpose()
            }
        }
        impl SliceKernel for $vtable {
            fn slice(
                array: ArrayView<'_, Self>,
                range: Range<usize>,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<Option<ArrayRef>> {
                if !matches!(
                    array.dtype(),
                    DType::Primitive(..) | DType::Bool(..) | DType::Decimal(..)
                ) {
                    return Ok(None);
                }
                reduce_dictionary_page(array.data(), array.dtype())?
                    .map(|dictionary| dictionary.slice(range))
                    .transpose()
            }
        }

        impl LikeKernel for $vtable {
            fn like(
                array: ArrayView<'_, Self>,
                pattern: &ArrayRef,
                options: LikeOptions,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<Option<ArrayRef>> {
                like_page(array.data(), array.dtype(), pattern, options)
            }
        }

        impl CompareKernel for $vtable {
            fn compare(
                lhs: ArrayView<'_, Self>,
                rhs: &ArrayRef,
                operator: CompareOperator,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<Option<ArrayRef>> {
                compare_page(lhs.data(), lhs.dtype(), rhs, operator)
            }
        }

        impl CastKernel for $vtable {
            fn cast(
                array: ArrayView<'_, Self>,
                dtype: &DType,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<Option<ArrayRef>> {
                cast_page(array.data(), array.dtype(), dtype, _ctx)
            }
        }

        impl ByteLengthKernel for $vtable {
            fn byte_length(
                array: ArrayView<'_, Self>,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<Option<ArrayRef>> {
                byte_length_page(array.data(), array.dtype())
            }
        }

        impl OperationsVTable<$vtable> for $vtable {
            type ProbeState = ();
            fn scalar_at(
                array: ArrayView<'_, $vtable>,
                index: usize,
                ctx: &mut ExecutionCtx,
            ) -> VortexResult<Scalar> {
                if matches!(
                    array.dtype(),
                    DType::Primitive(..) | DType::Bool(..) | DType::Decimal(..)
                ) && let Some(dictionary) = reduce_dictionary_page(array.data(), array.dtype())?
                {
                    return dictionary.execute_scalar(index, ctx);
                }
                decode_page_parts(array.data(), array.dtype(), ctx)?.execute_scalar(index, ctx)
            }
        }

        impl ValidityVTable<$vtable> for $vtable {
            fn validity(array: ArrayView<'_, $vtable>) -> VortexResult<Validity> {
                if let Some(validity) = array.slots()[0].as_ref() {
                    return Ok(Validity::Array(validity.clone()));
                }
                if !array.dtype().is_nullable() {
                    return Ok(Validity::NonNullable);
                }
                page_validity::validity(array.data(), array.len())
            }
        }
    };
}

parquet_page_encoding!(
    ParquetPlain,
    ParquetPlainArray,
    "vortex.parquet.plain",
    Encoding::PLAIN
);
parquet_page_encoding!(
    ParquetPlainDictionary,
    ParquetPlainDictionaryArray,
    "vortex.parquet.plain-dictionary",
    Encoding::PLAIN_DICTIONARY
);
parquet_page_encoding!(
    ParquetRle,
    ParquetRleArray,
    "vortex.parquet.rle",
    Encoding::RLE
);
parquet_page_encoding!(
    ParquetBitPacked,
    ParquetBitPackedArray,
    "vortex.parquet.bit-packed",
    Encoding::BIT_PACKED
);
parquet_page_encoding!(
    ParquetDeltaBinaryPacked,
    ParquetDeltaBinaryPackedArray,
    "vortex.parquet.delta-binary-packed",
    Encoding::DELTA_BINARY_PACKED
);
parquet_page_encoding!(
    ParquetDeltaLengthByteArray,
    ParquetDeltaLengthByteArrayArray,
    "vortex.parquet.delta-length-byte-array",
    Encoding::DELTA_LENGTH_BYTE_ARRAY
);
parquet_page_encoding!(
    ParquetDeltaByteArray,
    ParquetDeltaByteArrayArray,
    "vortex.parquet.delta-byte-array",
    Encoding::DELTA_BYTE_ARRAY
);
parquet_page_encoding!(
    ParquetRleDictionary,
    ParquetRleDictionaryArray,
    "vortex.parquet.rle-dictionary",
    Encoding::RLE_DICTIONARY
);
parquet_page_encoding!(
    ParquetByteStreamSplit,
    ParquetByteStreamSplitArray,
    "vortex.parquet.byte-stream-split",
    Encoding::BYTE_STREAM_SPLIT
);

fn new_page_array(
    page: LazyParquetPage,
    dictionary: Option<LazyParquetPage>,
    dictionary_values: Option<ArrayRef>,
    descriptor: ColumnDescPtr,
    dtype: DType,
    options: ReaderOptions,
    metrics: Arc<ScanMetrics>,
) -> VortexResult<ArrayRef> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let len = usize::try_from(page.num_values())?;
    let encoding = page.encoding();
    let null_count = (descriptor.max_rep_level() == 0 && page.is_data_page())
        .then_some(page.null_count)
        .flatten();
    vortex_ensure!(
        null_count.is_none_or(|n| n <= len),
        "page null count exceeds length"
    );
    let mut slots = ArraySlots::new();
    // Definition levels are part of the compressed page.  Decoding them here would force outer
    // decompression merely to construct the array, unlike Vortex FlatReader.  Kernels obtain
    // validity together with the value stream after they have established that the page is needed.
    slots.push(None);
    let data = ParquetPageData {
        identity: NEXT.fetch_add(1, Ordering::Relaxed),
        page,
        dictionary,
        dictionary_values,
        descriptor,
        options,
        metrics,
        decoded_bytes: Arc::new(OnceLock::new()),
        dictionary_codes: Arc::new(OnceLock::new()),
        validity_array: Arc::new(OnceLock::new()),
    };

    macro_rules! build {
        ($vtable:expr) => {
            Array::try_from_parts(ArrayParts::new($vtable, dtype, len, data, slots))?.into_array()
        };
    }
    let array = match encoding {
        Encoding::PLAIN => build!(ParquetPlain),
        Encoding::PLAIN_DICTIONARY => build!(ParquetPlainDictionary),
        Encoding::RLE => build!(ParquetRle),
        Encoding::BIT_PACKED => build!(ParquetBitPacked),
        Encoding::DELTA_BINARY_PACKED => build!(ParquetDeltaBinaryPacked),
        Encoding::DELTA_LENGTH_BYTE_ARRAY => build!(ParquetDeltaLengthByteArray),
        Encoding::DELTA_BYTE_ARRAY => build!(ParquetDeltaByteArray),
        Encoding::RLE_DICTIONARY => build!(ParquetRleDictionary),
        Encoding::BYTE_STREAM_SPLIT => build!(ParquetByteStreamSplit),
    };
    if let Some(count) = null_count {
        array
            .statistics()
            .set(Stat::NullCount, Precision::exact(count as u64));
    }
    Ok(array)
}

/// A `Read` adaptor which reports how many bytes the compact Thrift page header consumed.
struct TrackedRead<R> {
    inner: R,
    bytes_read: usize,
}

impl<R: Read> Read for TrackedRead<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let read = self.inner.read(buffer)?;
        self.bytes_read += read;
        Ok(read)
    }
}

fn wire_encoding(encoding: parquet::format::Encoding) -> VortexResult<Encoding> {
    Ok(if encoding == parquet::format::Encoding::PLAIN {
        Encoding::PLAIN
    } else if encoding == parquet::format::Encoding::PLAIN_DICTIONARY {
        Encoding::PLAIN_DICTIONARY
    } else if encoding == parquet::format::Encoding::RLE {
        Encoding::RLE
    } else if encoding == parquet::format::Encoding::BIT_PACKED {
        Encoding::BIT_PACKED
    } else if encoding == parquet::format::Encoding::DELTA_BINARY_PACKED {
        Encoding::DELTA_BINARY_PACKED
    } else if encoding == parquet::format::Encoding::DELTA_LENGTH_BYTE_ARRAY {
        Encoding::DELTA_LENGTH_BYTE_ARRAY
    } else if encoding == parquet::format::Encoding::DELTA_BYTE_ARRAY {
        Encoding::DELTA_BYTE_ARRAY
    } else if encoding == parquet::format::Encoding::RLE_DICTIONARY {
        Encoding::RLE_DICTIONARY
    } else if encoding == parquet::format::Encoding::BYTE_STREAM_SPLIT {
        Encoding::BYTE_STREAM_SPLIT
    } else {
        vortex_bail!("unsupported Parquet wire encoding {encoding:?}")
    })
}

/// Parses one header and retains its payload without applying the column codec.
fn read_compressed_page<R: ChunkReader>(
    reader: &R,
    offset: u64,
    available: u64,
    compression: Compression,
) -> VortexResult<(Option<LazyParquetPage>, u64)> {
    let mut tracked = TrackedRead {
        inner: reader
            .get_read(offset)
            .map_err(|error| vortex_err!("failed to read Parquet page header: {error}"))?,
        bytes_read: 0,
    };
    let header = {
        let mut protocol = TCompactInputProtocol::new(&mut tracked);
        PageHeader::read_from_in_protocol(&mut protocol)
            .map_err(|error| vortex_err!("failed to decode Parquet page header: {error}"))?
    };
    let header_len = u64::try_from(tracked.bytes_read)?;
    let compressed_size = u64::try_from(header.compressed_page_size)
        .map_err(|_| vortex_err!("Parquet page has a negative compressed size"))?;
    let uncompressed_size = usize::try_from(header.uncompressed_page_size)
        .map_err(|_| vortex_err!("Parquet page has a negative uncompressed size"))?;
    let consumed = header_len
        .checked_add(compressed_size)
        .ok_or_else(|| vortex_err!("Parquet page byte length overflows u64"))?;
    vortex_ensure!(
        consumed <= available,
        "Parquet page consumes {consumed} bytes but only {available} remain"
    );
    let payload_offset = offset
        .checked_add(header_len)
        .ok_or_else(|| vortex_err!("Parquet page payload offset overflows u64"))?;
    let payload = reader
        .get_bytes(payload_offset, usize::try_from(compressed_size)?)
        .map_err(|error| vortex_err!("failed to retain compressed Parquet page: {error}"))?;
    let crc = header
        .crc
        .map(|value| u32::from_le_bytes(value.to_le_bytes()));

    let mut null_count = None;
    let page = if header.type_ == PageType::INDEX_PAGE {
        None
    } else if header.type_ == PageType::DICTIONARY_PAGE {
        let dictionary = header
            .dictionary_page_header
            .ok_or_else(|| vortex_err!("Parquet dictionary page has no dictionary header"))?;
        Some(Page::DictionaryPage {
            buf: payload,
            num_values: u32::try_from(dictionary.num_values)?,
            encoding: wire_encoding(dictionary.encoding)?,
            is_sorted: dictionary.is_sorted.unwrap_or(false),
        })
    } else if header.type_ == PageType::DATA_PAGE {
        let data = header
            .data_page_header
            .ok_or_else(|| vortex_err!("Parquet V1 data page has no data header"))?;
        null_count = data
            .statistics
            .as_ref()
            .and_then(|s| s.null_count)
            .map(usize::try_from)
            .transpose()?;
        Some(Page::DataPage {
            buf: payload,
            num_values: u32::try_from(data.num_values)?,
            encoding: wire_encoding(data.encoding)?,
            def_level_encoding: wire_encoding(data.definition_level_encoding)?,
            rep_level_encoding: wire_encoding(data.repetition_level_encoding)?,
            statistics: None,
        })
    } else if header.type_ == PageType::DATA_PAGE_V2 {
        let data = header
            .data_page_header_v2
            .ok_or_else(|| vortex_err!("Parquet V2 data page has no data header"))?;
        null_count = Some(usize::try_from(data.num_nulls)?);
        Some(Page::DataPageV2 {
            buf: payload,
            num_values: u32::try_from(data.num_values)?,
            encoding: wire_encoding(data.encoding)?,
            num_nulls: u32::try_from(data.num_nulls)?,
            num_rows: u32::try_from(data.num_rows)?,
            def_levels_byte_len: u32::try_from(data.definition_levels_byte_length)?,
            rep_levels_byte_len: u32::try_from(data.repetition_levels_byte_length)?,
            is_compressed: data.is_compressed.unwrap_or(true),
            statistics: None,
        })
    } else {
        vortex_bail!("unsupported Parquet page type {:?}", header.type_)
    };
    Ok((
        page.map(|page| {
            LazyParquetPage::new(page, uncompressed_size, compression, crc, null_count)
        }),
        consumed,
    ))
}

fn read_compressed_chunk<R: ChunkReader>(
    reader: &R,
    column_metadata: &ColumnChunkMetaData,
) -> VortexResult<Vec<LazyParquetPage>> {
    let (mut offset, length) = column_metadata.byte_range();
    let mut remaining = length;
    let mut pages = Vec::new();
    while remaining != 0 {
        let (page, consumed) =
            read_compressed_page(reader, offset, remaining, column_metadata.compression())?;
        offset = offset
            .checked_add(consumed)
            .ok_or_else(|| vortex_err!("Parquet page offset overflows u64"))?;
        remaining -= consumed;
        if let Some(page) = page {
            pages.push(page);
        }
    }
    apply_complete_page_null_count(&mut pages, column_metadata);
    Ok(pages)
}

/// The already-loaded footer count is a page count only when this data page covers
/// the entire column value domain. A selected page from a multi-page chunk must not
/// inherit its row group's null count.
fn apply_complete_page_null_count(pages: &mut [LazyParquetPage], column: &ColumnChunkMetaData) {
    let Some(count) = column
        .statistics()
        .and_then(|s| s.null_count_opt())
        .and_then(|count| usize::try_from(count).ok())
    else {
        return;
    };
    let mut data_pages = pages.iter_mut().filter(|p| p.is_data_page());
    let Some(page) = data_pages.next() else {
        return;
    };
    if data_pages.next().is_none()
        && page.null_count.is_none()
        && i64::from(page.num_values()) == column.num_values()
    {
        page.null_count = Some(count);
    }
}

#[allow(deprecated)]
fn read_compressed_locations<R: ChunkReader>(
    reader: &R,
    column_metadata: &ColumnChunkMetaData,
    locations: &[PageLocation],
) -> VortexResult<Vec<LazyParquetPage>> {
    let mut pages = Vec::new();
    if let Some(dictionary_offset) = column_metadata.dictionary_page_offset() {
        let start = u64::try_from(dictionary_offset)?;
        let data_start = u64::try_from(column_metadata.data_page_offset())?;
        if start < data_start {
            let (dictionary, consumed) = read_compressed_page(
                reader,
                start,
                data_start - start,
                column_metadata.compression(),
            )?;
            vortex_ensure!(
                consumed == data_start - start,
                "Parquet dictionary range contains trailing bytes"
            );
            if let Some(dictionary) = dictionary {
                pages.push(dictionary);
            }
        }
    }
    for location in locations {
        let offset = u64::try_from(location.offset)?;
        let length = u64::try_from(location.compressed_page_size)?;
        let (page, consumed) =
            read_compressed_page(reader, offset, length, column_metadata.compression())?;
        vortex_ensure!(
            consumed == length,
            "Parquet offset-index page length is {length}, header describes {consumed}"
        );
        if let Some(page) = page {
            pages.push(page);
        }
    }
    apply_complete_page_null_count(&mut pages, column_metadata);
    Ok(pages)
}

/// Decodes a flat physical column chunk into one lazy Vortex array per Parquet data page.
///
/// `Ok(None)` means the logical type or Dremel levels require the field-level Arrow fallback.
#[expect(clippy::too_many_arguments)]
pub fn decode_chunk(
    chunk_reader: SegmentChunkReader,
    column_metadata: &ColumnChunkMetaData,
    descriptor: &ColumnDescPtr,
    dtype: &DType,
    row_count: u64,
    options: ReaderOptions,
    metrics: Arc<ScanMetrics>,
    dictionary_values: Arc<OnceLock<ArrayRef>>,
) -> VortexResult<Option<ArrayRef>> {
    if descriptor.max_rep_level() != 0 || descriptor.max_def_level() > 1 {
        return Ok(None);
    }
    if !direct_dtype(dtype, descriptor.physical_type()) {
        return Ok(None);
    }

    let row_count = usize::try_from(row_count)?;
    let pages = read_compressed_chunk(&chunk_reader, column_metadata)?;
    decode_page_reader(
        pages,
        descriptor,
        dtype,
        Some(row_count),
        options,
        metrics,
        dictionary_values,
    )
}

/// Decodes the indexed pages needed by a sparse flat-column selection and filters within those
/// pages through the native Parquet page arrays.
#[allow(deprecated)]
#[expect(clippy::too_many_arguments)]
pub(crate) fn decode_selected_chunk(
    chunk_reader: SegmentChunkReader,
    column_metadata: &ColumnChunkMetaData,
    descriptor: &ColumnDescPtr,
    dtype: &DType,
    row_count: u64,
    all_locations: &[PageLocation],
    selected_locations: Vec<PageLocation>,
    row_range: &Range<usize>,
    mask: &Mask,
    options: ReaderOptions,
    metrics: Arc<ScanMetrics>,
    dictionary_values: Arc<OnceLock<ArrayRef>>,
) -> VortexResult<Option<ArrayRef>> {
    if descriptor.max_rep_level() != 0
        || descriptor.max_def_level() > 1
        || !direct_dtype(dtype, descriptor.physical_type())
    {
        return Ok(None);
    }
    let total_rows = usize::try_from(row_count)?;
    if row_range.end < row_range.start
        || row_range.end - row_range.start != mask.len()
        || row_range.end > total_rows
    {
        return Ok(None);
    }
    let pages = read_compressed_locations(&chunk_reader, column_metadata, &selected_locations)?;
    let Some(array) = decode_page_reader(
        pages,
        descriptor,
        dtype,
        None,
        options,
        metrics,
        dictionary_values,
    )?
    else {
        return Ok(None);
    };

    let mut selected = BitBufferMut::with_capacity(array.len());
    for location in &selected_locations {
        let Some(page) = all_locations
            .iter()
            .position(|candidate| candidate.offset == location.offset)
        else {
            return Ok(None);
        };
        let start = usize::try_from(location.first_row_index)?;
        let end = all_locations
            .get(page + 1)
            .map_or(Ok(total_rows), |next| usize::try_from(next.first_row_index))?;
        if end < start || end > total_rows {
            return Ok(None);
        }
        let overlap_start = start.max(row_range.start);
        let overlap_end = end.min(row_range.end);
        if overlap_start >= overlap_end {
            selected.append_n(false, end - start);
            continue;
        }
        selected.append_n(false, overlap_start - start);
        match mask.slice(overlap_start - row_range.start..overlap_end - row_range.start) {
            Mask::AllTrue(len) => selected.append_n(true, len),
            Mask::AllFalse(len) => selected.append_n(false, len),
            Mask::Values(values) => selected.append_buffer(values.bit_buffer()),
        }
        selected.append_n(false, end - overlap_end);
    }
    if selected.len() != array.len() {
        return Ok(None);
    }
    Ok(Some(filter_page_chunks(
        array,
        Mask::from_buffer(selected.freeze()),
    )?))
}

/// Distributes a selection over decoded page chunks without resolving a chunk for every row.
///
/// The generic chunked filter turns a moderately dense mask into per-row take indices. These
/// chunks are Parquet pages, so retaining per-page masks also lets their decoder filter kernels
/// skip unselected values while the pages are still encoded.
pub(crate) fn filter_page_chunks(array: ArrayRef, mask: Mask) -> VortexResult<ArrayRef> {
    vortex_ensure!(
        array.len() == mask.len(),
        "page filter mask length mismatch"
    );
    if mask.all_true() || mask.all_false() {
        return array.filter(mask);
    }
    let Some(chunked) = array.as_opt::<Chunked>() else {
        return array.filter(mask);
    };
    let mut offset = 0;
    let mut chunks = Vec::with_capacity(chunked.nchunks());
    for chunk in chunked.chunks() {
        let end = offset + chunk.len();
        let selected = mask.slice(offset..end);
        if !selected.all_false() {
            chunks.push(chunk.filter(selected)?);
        }
        offset = end;
    }
    Ok(ChunkedArray::try_new(chunks, array.dtype().clone())?.into_array())
}

/// Decodes sparse flat-column records directly into Vortex buffers.
///
/// This is the no-offset-index counterpart of [`decode_selected_chunk`]. It cannot avoid fetching
/// the column chunk, but `ColumnReaderImpl::skip_records` can skip complete pages from their headers
/// and skip encoded runs within the boundary pages. Unlike the Arrow fallback, the selected values
/// are constructed as Vortex arrays directly.
pub(crate) fn decode_selected_records(
    chunk_reader: SegmentChunkReader,
    column_metadata: &ColumnChunkMetaData,
    dtype: &DType,
    row_count: u64,
    row_range: &Range<usize>,
    mask: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let descriptor = column_metadata.column_descr_ptr();
    if descriptor.max_rep_level() != 0
        || descriptor.max_def_level() > 1
        || !direct_dtype(dtype, descriptor.physical_type())
    {
        return Ok(None);
    }
    let row_count = usize::try_from(row_count)?;
    vortex_ensure!(
        row_range.end >= row_range.start
            && row_range.end - row_range.start == mask.len()
            && row_range.end <= row_count,
        "selected row range does not fit the Parquet column chunk"
    );
    let reader =
        SerializedPageReader::new(Arc::new(chunk_reader), column_metadata, row_count, None)
            .map_err(|error| vortex_err!("failed to open selected-record page reader: {error}"))?;

    macro_rules! selected {
        ($parquet_type:ty) => {{
            read_selected_records::<$parquet_type>(
                ColumnReaderImpl::new(Arc::clone(&descriptor), Box::new(reader)),
                &descriptor,
                row_range,
                mask,
            )?
        }};
    }

    Ok(Some(match descriptor.physical_type() {
        PhysicalType::BOOLEAN => {
            let (values, validity) = selected!(BoolType);
            let mut values = values.into_iter();
            let array: BoolArray = match validity {
                Some(validity) => validity
                    .iter()
                    .map(|valid| valid.then(|| values.next()).flatten())
                    .collect(),
                None => values.collect(),
            };
            logicalize(array.into_array(), dtype)?
        }
        PhysicalType::INT32 if dtype.is_decimal() => {
            let (values, validity) = selected!(Int32Type);
            build_decimal(values, validity, dtype, ctx)?
        }
        PhysicalType::INT32 => {
            let (values, validity) = selected!(Int32Type);
            let (values, validity) = scatter(values, validity);
            logicalize(
                PrimitiveArray::new(Buffer::from(values), validity).into_array(),
                dtype,
            )?
        }
        PhysicalType::INT64 if dtype.is_decimal() => {
            let (values, validity) = selected!(Int64Type);
            build_decimal(values, validity, dtype, ctx)?
        }
        PhysicalType::INT64 => {
            let (values, validity) = selected!(Int64Type);
            let (values, validity) = scatter(values, validity);
            logicalize(
                PrimitiveArray::new(Buffer::from(values), validity).into_array(),
                dtype,
            )?
        }
        PhysicalType::FLOAT => {
            let (values, validity) = selected!(FloatType);
            let (values, validity) = scatter(values, validity);
            logicalize(
                PrimitiveArray::new(Buffer::from(values), validity).into_array(),
                dtype,
            )?
        }
        PhysicalType::DOUBLE => {
            let (values, validity) = selected!(DoubleType);
            let (values, validity) = scatter(values, validity);
            logicalize(
                PrimitiveArray::new(Buffer::from(values), validity).into_array(),
                dtype,
            )?
        }
        PhysicalType::BYTE_ARRAY => {
            let (values, validity) = selected!(ByteArrayType);
            build_bytes(values.iter().map(ByteArray::data), validity.as_ref(), dtype)?
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            let (values, validity) = selected!(FixedLenByteArrayType);
            build_fixed_bytes(values, validity, dtype)?
        }
        PhysicalType::INT96 => {
            let (values, validity) = selected!(Int96Type);
            build_int96(values, validity, dtype)?
        }
    }))
}

type SelectedRecords<T> = (Vec<T>, Option<BitBuffer>);

fn read_selected_records<T: ParquetDataType>(
    mut reader: ColumnReaderImpl<T>,
    descriptor: &ColumnDescPtr,
    row_range: &Range<usize>,
    mask: &Mask,
) -> VortexResult<SelectedRecords<T::T>> {
    let selected = mask.true_count();
    let mut values = Vec::with_capacity(selected);
    let mut definition_levels =
        (descriptor.max_def_level() > 0).then(|| Vec::with_capacity(selected));

    let skipped = reader
        .skip_records(row_range.start)
        .map_err(|error| vortex_err!("failed to skip leading Parquet records: {error}"))?;
    vortex_ensure!(
        skipped == row_range.start,
        "skipped {skipped} of {} leading Parquet records",
        row_range.start
    );

    let mut cursor = 0usize;
    let all_slice = [(0, mask.len())];
    let slices: &[(usize, usize)] = match mask.slices() {
        vortex::mask::AllOr::All => &all_slice,
        vortex::mask::AllOr::None => &[],
        vortex::mask::AllOr::Some(slices) => slices,
    };
    if descriptor.max_def_level() == 0 && !slices.is_empty() {
        // Calling parquet-rs once for every isolated hit is expensive for highly fragmented masks.
        // Coalesce nearby runs, decode the small intervening gaps, and discard those gap values
        // before returning. The gap limit follows the mask density: sparse masks tolerate a wider
        // gap while denser masks avoid degenerating into a full-column decode.
        let max_gap = (mask.len() / selected / 2).clamp(1, 64);
        let mut cursor = 0usize;
        let mut slice_index = 0usize;
        while slice_index < slices.len() {
            let first_slice = slice_index;
            let start = slices[slice_index].0;
            let mut end = slices[slice_index].1;
            slice_index += 1;
            while let Some(&(next_start, next_end)) = slices.get(slice_index) {
                if next_start - end > max_gap {
                    break;
                }
                end = next_end;
                slice_index += 1;
            }

            let gap = start - cursor;
            if gap != 0 {
                let skipped = reader
                    .skip_records(gap)
                    .map_err(|error| vortex_err!("failed to skip Parquet mask gap: {error}"))?;
                vortex_ensure!(skipped == gap, "skipped {skipped} of {gap} Parquet records");
            }

            let span = end - start;
            let mut decoded = Vec::with_capacity(span);
            let mut span_levels =
                (descriptor.max_def_level() > 0).then(|| Vec::with_capacity(span));
            let (records, decoded_values, levels) = reader
                .read_records(span, span_levels.as_mut(), None, &mut decoded)
                .map_err(|error| vortex_err!("failed to read selected Parquet records: {error}"))?;
            vortex_ensure!(
                records == span && levels == span,
                "read {records} records, {decoded_values} values, and {levels} levels of {span} Parquet records"
            );

            let included = &slices[first_slice..slice_index];
            let mut included_index = 0usize;
            let mut decoded = decoded.into_iter();
            for offset in 0..span {
                let row = start + offset;
                while row >= included[included_index].1 {
                    included_index += 1;
                }
                let level = span_levels
                    .as_ref()
                    .map_or_else(|| descriptor.max_def_level(), |levels| levels[offset]);
                let value = (level == descriptor.max_def_level())
                    .then(|| decoded.next())
                    .flatten();
                if row >= included[included_index].0 {
                    if let Some(levels) = definition_levels.as_mut() {
                        levels.push(level);
                    }
                    if let Some(value) = value {
                        values.push(value);
                    }
                }
            }
            vortex_ensure!(
                decoded.next().is_none(),
                "Parquet decoder returned more than {decoded_values} values for a coalesced span"
            );
            cursor = end;
        }
        let validity = definition_levels.map(|levels| {
            levels
                .into_iter()
                .map(|level| level == descriptor.max_def_level())
                .collect::<BitBuffer>()
        });
        let expected_values = validity.as_ref().map_or(selected, |validity| {
            validity.iter().filter(|valid| *valid).count()
        });
        vortex_ensure!(
            validity.as_ref().map_or(selected, BitBuffer::len) == selected
                && values.len() == expected_values,
            "decoded the wrong number of selected Parquet records or values"
        );
        return Ok((values, validity));
    }

    for &(start, end) in slices {
        let gap = start.saturating_sub(cursor);
        if gap != 0 {
            let skipped = reader
                .skip_records(gap)
                .map_err(|error| vortex_err!("failed to skip Parquet mask gap: {error}"))?;
            vortex_ensure!(skipped == gap, "skipped {skipped} of {gap} Parquet records");
        }
        let wanted = end - start;
        let (records, _values, levels) = reader
            .read_records(wanted, definition_levels.as_mut(), None, &mut values)
            .map_err(|error| vortex_err!("failed to read selected Parquet records: {error}"))?;
        vortex_ensure!(
            records == wanted && levels == wanted,
            "read {records} records and {levels} levels of {wanted} selected Parquet records"
        );
        cursor = end;
    }

    let validity = definition_levels.map(|levels| {
        levels
            .into_iter()
            .map(|level| level == descriptor.max_def_level())
            .collect::<BitBuffer>()
    });
    Ok((values, validity))
}

fn decode_page_reader(
    wire_pages: Vec<LazyParquetPage>,
    descriptor: &ColumnDescPtr,
    dtype: &DType,
    expected_rows: Option<usize>,
    options: ReaderOptions,
    metrics: Arc<ScanMetrics>,
    dictionary_values_cache: Arc<OnceLock<ArrayRef>>,
) -> VortexResult<Option<ArrayRef>> {
    let mut dictionary: Option<LazyParquetPage> = None;
    let mut data_pages = Vec::new();
    let mut decoded_rows = 0usize;
    for mut page in wire_pages {
        page.snappy_decoder = options.snappy_decoder();
        if page.is_dictionary_page() {
            if dictionary.replace(page).is_some() {
                return Ok(None);
            }
            continue;
        }
        if matches!(
            page.encoding(),
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
        ) && dictionary.is_none()
            && dictionary_values_cache.get().is_none()
        {
            return Ok(None);
        }
        decoded_rows = decoded_rows.saturating_add(usize::try_from(page.num_values())?);
        data_pages.push(page);
    }

    if expected_rows.is_some_and(|row_count| decoded_rows != row_count) {
        return Ok(None);
    }
    let uses_dictionary = data_pages.iter().any(|page| {
        matches!(
            page.encoding(),
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
        )
    });
    let dictionary_values = if uses_dictionary {
        if let Some(values) = dictionary_values_cache.get() {
            Some(values.clone())
        } else {
            dictionary
                .as_ref()
                .map(|dictionary| {
                    new_page_array(
                        dictionary.clone(),
                        None,
                        None,
                        Arc::clone(descriptor),
                        dtype.as_nonnullable(),
                        options,
                        Arc::clone(&metrics),
                    )
                })
                .transpose()?
                .map(|values| dictionary_values_cache.get_or_init(|| values).clone())
        }
    } else {
        None
    };

    let mut pages = data_pages
        .into_iter()
        .map(|page| {
            new_page_array(
                page,
                dictionary.clone(),
                dictionary_values.clone(),
                Arc::clone(descriptor),
                dtype.clone(),
                options,
                Arc::clone(&metrics),
            )
        })
        .collect::<VortexResult<Vec<_>>>()?;
    Ok(Some(match pages.len() {
        0 => builder_with_capacity(dtype, 0).finish(),
        1 => pages.swap_remove(0),
        _ => ChunkedArray::try_new(pages, dtype.clone())?.into_array(),
    }))
}

pub(crate) fn direct_dtype(dtype: &DType, physical: PhysicalType) -> bool {
    if matches!(
        (dtype, physical),
        (DType::Bool(_), PhysicalType::BOOLEAN)
            | (DType::Primitive(PType::I32, _), PhysicalType::INT32)
            | (DType::Primitive(PType::I64, _), PhysicalType::INT64)
            | (DType::Primitive(PType::F32, _), PhysicalType::FLOAT)
            | (DType::Primitive(PType::F64, _), PhysicalType::DOUBLE)
            | (DType::Utf8(_), PhysicalType::BYTE_ARRAY)
            | (DType::Binary(_), PhysicalType::BYTE_ARRAY)
    ) {
        return true;
    }

    match (dtype, physical) {
        // These are value-preserving numeric adaptations from Parquet's wider physical integer.
        (
            DType::Primitive(PType::I8 | PType::I16 | PType::U8 | PType::U16, _),
            PhysicalType::INT32,
        ) => true,
        (DType::Primitive(PType::U32, _), PhysicalType::INT32)
        | (DType::Primitive(PType::U64, _), PhysicalType::INT64) => true,
        (DType::Decimal(..), PhysicalType::INT32 | PhysicalType::INT64) => true,
        (DType::Binary(_), PhysicalType::FIXED_LEN_BYTE_ARRAY) => true,
        (DType::Extension(ext), PhysicalType::INT96) => matches!(
            ext.metadata_opt::<AnyTemporal>(),
            Some(TemporalMetadata::Timestamp(..))
        ),
        // Temporal extension arrays store the same integer found on the Parquet wire. Constructing
        // the extension is metadata-only, not a numerical cast.
        (DType::Extension(ext), PhysicalType::INT32) => {
            matches!(ext.storage_dtype(), DType::Primitive(PType::I32, _))
        }
        (DType::Extension(ext), PhysicalType::INT64) => {
            matches!(ext.storage_dtype(), DType::Primitive(PType::I64, _))
        }
        _ => false,
    }
}

/// Small shared value tables are cheap to export and amortize decoding their u32 codes;
/// larger dictionaries use the separate dtype- and mask-specific preservation policies.
fn small_dictionary(data: &ParquetPageData) -> bool {
    data.dictionary_values.as_ref().is_some_and(|values| {
        !values.is_empty()
            && values.len() <= 256
            && usize::try_from(data.page.num_values()).is_ok_and(|rows| values.len() * 8 <= rows)
    })
}

fn decode_page_parts(
    data: &ParquetPageData,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // Preserve shared dictionary values for strings, decimals and i64 during export. Plain pages
    // cannot reduce to a dictionary, including a plain fallback after a dictionary page.
    if matches!(
        data.page.encoding(),
        Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
    ) && (matches!(
        dtype,
        DType::Utf8(_) | DType::Binary(_) | DType::Decimal(..) | DType::Primitive(PType::I64, _)
    ) || data.dictionary_codes.get().is_some()
        || small_dictionary(data))
        && data
            .dictionary_values
            .as_ref()
            .is_some_and(|values| values.dtype().eq_ignore_nullability(dtype))
        && let Some(dictionary) = reduce_dictionary_page(data, dtype)?
    {
        return Ok(dictionary);
    }
    if data.descriptor.physical_type() == PhysicalType::BYTE_ARRAY
        && let Some(decoded) = data.decoded_bytes.get()
    {
        return build_page_bytes(data, &decoded.values, decoded.valid.as_ref(), dtype, ctx);
    }
    let page = data.page.page()?;
    // Narrow PLAIN integers preserve the requested nullability themselves. A single all-present
    // definition-level run needs no expanded validity buffer or subsequent population count.
    let narrow_values = (data.page.encoding() == Encoding::PLAIN
        && matches!(
            dtype,
            DType::Primitive(PType::I8 | PType::I16 | PType::U8 | PType::U16, _)
        )
        && data.descriptor.max_def_level() == 1)
        .then(|| single_present_run_values(page))
        .flatten();
    let (values, valid) = match narrow_values {
        Some(values) => (values, None),
        None => value_stream_and_validity(page, data.descriptor.max_def_level())?,
    };
    let present = valid.as_ref().map_or_else(
        || usize::try_from(data.page.num_values()),
        |v| Ok(v.iter().filter(|x| *x).count()),
    )?;
    match data.descriptor.physical_type() {
        PhysicalType::BOOLEAN => logicalize(decode_bool(data, values, valid, present)?, dtype),
        PhysicalType::INT32 if dtype.is_decimal() => {
            decode_decimal_primitive::<Int32Type, i32>(data, values, valid, present, dtype, ctx)
        }
        PhysicalType::INT32 => {
            if let Some(array) = decode_plain_narrow(data, &values, valid.as_ref(), present, dtype)?
            {
                return Ok(array);
            }
            decode_primitive::<Int32Type, i32>(data, values, valid, present, dtype)
        }
        PhysicalType::INT64 if dtype.is_decimal() => {
            decode_decimal_primitive::<Int64Type, i64>(data, values, valid, present, dtype, ctx)
        }
        PhysicalType::INT64 => {
            decode_primitive::<Int64Type, i64>(data, values, valid, present, dtype)
        }
        PhysicalType::FLOAT => {
            decode_primitive::<FloatType, f32>(data, values, valid, present, dtype)
        }
        PhysicalType::DOUBLE => {
            decode_primitive::<DoubleType, f64>(data, values, valid, present, dtype)
        }
        PhysicalType::BYTE_ARRAY => decode_bytes(data, values, valid, present, dtype, ctx),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            decode_fixed_bytes(data, values, valid, present, dtype)
        }
        PhysicalType::INT96 => decode_int96(data, values, valid, present, dtype),
    }
}

/// Casts directly from the Parquet physical representation when the target is one this reader can
/// decode natively. In particular, Vortex deliberately has no generic Binary-to-Utf8 cast because
/// it cannot assume arbitrary bytes are UTF-8; here the cast is explicit and the UTF-8 builder
/// validates every decoded dictionary value.
fn cast_page(
    data: &ParquetPageData,
    source_dtype: &DType,
    target_dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    if source_dtype == target_dtype || !direct_dtype(target_dtype, data.descriptor.physical_type())
    {
        return Ok(None);
    }
    Ok(Some(decode_page_parts(data, target_dtype, ctx)?))
}

#[derive(Debug)]
enum SimpleLike {
    Equal(Vec<u8>),
    StartsWith(Vec<u8>),
    EndsWith(Vec<u8>),
    // `memmem::find` constructs a two-way/SIMD searcher on every call. A Parquet page invokes this
    // once per value, so compiling the finder with the SQL pattern is material: ClickBench's
    // `%google%` predicate otherwise spends a visible fraction of the scan rebuilding the identical
    // searcher hundreds of thousands of times.
    Contains(memchr::memmem::Finder<'static>),
    Always,
}

impl SimpleLike {
    fn compile(pattern: &str) -> Option<Self> {
        #[derive(Debug)]
        enum Token {
            Literal(Vec<u8>),
            Percent,
        }

        let mut tokens = Vec::new();
        let mut literal = Vec::new();
        let mut escaped = false;
        for byte in pattern.bytes() {
            if escaped {
                literal.push(byte);
                escaped = false;
                continue;
            }
            match byte {
                b'\\' => escaped = true,
                // `_` needs UTF-8 character semantics. Decline it, and all multi-component patterns,
                // to Vortex's complete LIKE implementation below this fast path.
                b'_' => return None,
                b'%' => {
                    if !literal.is_empty() {
                        tokens.push(Token::Literal(std::mem::take(&mut literal)));
                    }
                    if !matches!(tokens.last(), Some(Token::Percent)) {
                        tokens.push(Token::Percent);
                    }
                }
                _ => literal.push(byte),
            }
        }
        if escaped {
            return None;
        }
        if !literal.is_empty() {
            tokens.push(Token::Literal(literal));
        }

        match tokens.as_slice() {
            [] | [Token::Literal(_)] if pattern.is_empty() => Some(Self::Equal(Vec::new())),
            [Token::Literal(value)] => Some(Self::Equal(value.clone())),
            [Token::Literal(value), Token::Percent] => Some(Self::StartsWith(value.clone())),
            [Token::Percent, Token::Literal(value)] => Some(Self::EndsWith(value.clone())),
            [Token::Percent, Token::Literal(value), Token::Percent] => Some(Self::Contains(
                memchr::memmem::Finder::new(value).into_owned(),
            )),
            [Token::Percent] => Some(Self::Always),
            _ => None,
        }
    }

    #[inline]
    fn matches(&self, value: &[u8]) -> bool {
        match self {
            Self::Equal(pattern) => value == pattern,
            Self::StartsWith(pattern) => value.starts_with(pattern),
            Self::EndsWith(pattern) => value.ends_with(pattern),
            Self::Contains(finder) => finder.find(value).is_some(),
            Self::Always => true,
        }
    }
}

fn decoded_byte_predicate(
    data: &ParquetPageData,
    dtype: &DType,
    other_nullability: vortex::dtype::Nullability,
    mut predicate: impl FnMut(&[u8]) -> bool,
) -> VortexResult<ArrayRef> {
    let decoded = decoded_byte_values(data)?;
    let valid = decoded.valid.as_ref();

    let logical_len = valid.map_or(decoded.values.len(), BitBuffer::len);
    let mut bits = BitBufferMut::with_capacity(logical_len);
    let mut values = decoded.values.iter();
    match valid {
        Some(valid) if !valid.iter().all(|is_valid| is_valid) => {
            for is_valid in valid.iter() {
                bits.append(if is_valid {
                    predicate(
                        values.next().ok_or_else(|| {
                            vortex_err!("Parquet validity exceeds decoded values")
                        })?,
                    )
                } else {
                    false
                });
            }
        }
        _ => {
            for value in values.by_ref() {
                bits.append(predicate(value));
            }
        }
    }
    vortex_ensure!(
        values.next().is_none(),
        "Parquet predicate left decoded values unconsumed"
    );

    let validity = match valid {
        Some(valid) if valid.iter().all(|is_valid| is_valid) => Validity::AllValid,
        Some(valid) => Validity::from(valid.clone()),
        None => Validity::from(dtype.nullability()),
    };
    Ok(BoolArray::new(bits.freeze(), validity.union_nullability(other_nullability)).into_array())
}

fn decoded_byte_values(data: &ParquetPageData) -> VortexResult<&DecodedByteValues> {
    if data.decoded_bytes.get().is_none() {
        let page = data.page.page()?;
        let _initializing = data.page.shared.initialized.lock();
        if data.decoded_bytes.get().is_none() {
            let (values, valid) = value_stream_and_validity(page, data.descriptor.max_def_level())?;
            let present = valid.as_ref().map_or_else(
                || usize::try_from(data.page.num_values()),
                |bits| Ok(bits.true_count()),
            )?;
            let decoded = decode_byte_values(data, values, present)?;
            drop(data.decoded_bytes.set(DecodedByteValues {
                values: decoded,
                valid,
            }));
        }
    }
    let decoded = data
        .decoded_bytes
        .get()
        .ok_or_else(|| vortex_err!("Parquet byte decode cache was not initialized"))?;
    Ok(decoded)
}

fn byte_length_page(data: &ParquetPageData, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
    if !matches!(dtype, DType::Utf8(_) | DType::Binary(_)) {
        return Ok(None);
    }
    let (lengths, validity) = match data.descriptor.physical_type() {
        PhysicalType::BYTE_ARRAY => {
            let decoded = decoded_byte_values(data)?;
            let lengths = decoded
                .values
                .iter()
                .map(|value| u64::try_from(value.len()))
                .collect::<Result<Vec<_>, _>>()?;
            match decoded.valid.as_ref() {
                Some(valid) if !valid.iter().all(|is_valid| is_valid) => {
                    scatter(lengths, Some(valid.clone()))
                }
                Some(_) => (lengths, Validity::AllValid),
                None => (lengths, Validity::from(dtype.nullability())),
            }
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            let len = usize::try_from(data.page.num_values())?;
            let width = u64::try_from(data.descriptor.type_length())?;
            let constant =
                ConstantArray::new(Scalar::primitive(width, dtype.nullability()), len).into_array();
            return match page_validity::validity(data, len)? {
                Validity::Array(mask) => constant.mask(mask).map(Some),
                Validity::AllInvalid => Ok(Some(
                    ConstantArray::new(Scalar::null(constant.dtype().clone()), len).into_array(),
                )),
                Validity::AllValid | Validity::NonNullable => Ok(Some(constant)),
            };
        }
        _ => return Ok(None),
    };
    Ok(Some(
        PrimitiveArray::new(Buffer::from(lengths), validity).into_array(),
    ))
}

/// Search PLAIN storage in large runs without constructing a view for every value. Length
/// prefixes and adjacent strings may contain candidate bytes, so only matches wholly inside
/// one payload count. Even after the last match, parse every value to retain bounds validation.
fn plain_contains_page(
    data: &ParquetPageData,
    dtype: &DType,
    finder: &memchr::memmem::Finder<'_>,
    options: LikeOptions,
    pattern_nullability: vortex::dtype::Nullability,
) -> VortexResult<ArrayRef> {
    let page = data.page.page()?;
    let (values, valid) = value_stream_and_validity(page, data.descriptor.max_def_level())?;
    let count = usize::try_from(data.page.num_values())?;
    let needle_len = finder.needle().len();
    let mut next_match = finder.find(&values);
    let mut cursor = 0;
    let mut bits = BitBufferMut::with_capacity(count);
    for row in 0..count {
        if valid.as_ref().is_some_and(|valid| !valid.value(row)) {
            bits.append(false);
            continue;
        }
        let (length, rest) = values[cursor..]
            .split_first_chunk::<4>()
            .ok_or_else(|| vortex_err!("truncated PLAIN byte-array length"))?;
        let length = usize::try_from(u32::from_le_bytes(*length))?;
        vortex_ensure!(length <= rest.len(), "truncated PLAIN byte-array payload");
        let start = cursor + 4;
        let end = start + length;
        while let Some(position) = next_match
            && position < start
        {
            // An invalid candidate can overlap a valid payload match (notably with NULs).
            let resume = position + 1;
            next_match = finder.find(&values[resume..]).map(|offset| resume + offset);
        }
        let found =
            next_match.is_some_and(|position| position <= end && needle_len <= end - position);
        bits.append(found != options.negated);
        if found {
            // One hit is sufficient for this row. Resume at its boundary, including the next
            // length prefix so candidate offsets remain relative to the original page buffer.
            next_match = finder.find(&values[end..]).map(|offset| end + offset);
        }
        cursor = end;
    }
    let validity = match valid {
        Some(valid) if valid.iter().all(|valid| valid) => Validity::AllValid,
        Some(valid) => Validity::from(valid),
        None => Validity::from(dtype.nullability()),
    };
    Ok(BoolArray::new(
        bits.freeze(),
        validity.union_nullability(pattern_nullability),
    )
    .into_array())
}

fn like_page(
    data: &ParquetPageData,
    dtype: &DType,
    pattern: &ArrayRef,
    options: LikeOptions,
) -> VortexResult<Option<ArrayRef>> {
    if data.descriptor.physical_type() != PhysicalType::BYTE_ARRAY
        || !dtype.is_utf8()
        || options.case_insensitive
    {
        return Ok(None);
    }
    let Some(pattern_scalar) = pattern.as_constant() else {
        return Ok(None);
    };
    let pattern_nullability = pattern_scalar.dtype().nullability();
    let Some(pattern) = pattern_scalar.as_utf8_opt().and_then(|value| value.value()) else {
        return Ok(None);
    };
    let Some(compiled) = SimpleLike::compile(pattern.as_str()) else {
        return Ok(None);
    };
    let result = if data.page.encoding() == Encoding::PLAIN
        && let SimpleLike::Contains(finder) = &compiled
    {
        plain_contains_page(data, dtype, finder, options, pattern_nullability)?
    } else {
        decoded_byte_predicate(data, dtype, pattern_nullability, |value| {
            compiled.matches(value) != options.negated
        })?
    };
    data.metrics.record_fused_like_predicate();
    Ok(Some(result))
}

fn compare_page(
    data: &ParquetPageData,
    dtype: &DType,
    rhs: &ArrayRef,
    operator: CompareOperator,
) -> VortexResult<Option<ArrayRef>> {
    let Some(rhs) = rhs.as_constant() else {
        return Ok(None);
    };
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if let Some(result) = compare_plain_narrow(data, dtype, rhs, operator)? {
        return Ok(Some(result));
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if let Some(result) = compare_plain_i64(data, dtype, rhs, operator)? {
        return Ok(Some(result));
    }
    if data.descriptor.physical_type() != PhysicalType::BYTE_ARRAY
        || !matches!(dtype, DType::Utf8(_) | DType::Binary(_))
    {
        return Ok(None);
    }
    let bytes = match rhs.dtype() {
        DType::Utf8(_) => rhs
            .as_utf8_opt()
            .and_then(|value| value.value())
            .map(|value| value.as_bytes()),
        DType::Binary(_) => rhs
            .as_binary_opt()
            .and_then(|value| value.value())
            .map(|value| value.as_slice()),
        _ => None,
    };
    let Some(bytes) = bytes else {
        return Ok(None);
    };
    let predicate = match operator {
        CompareOperator::Eq => |ordering: std::cmp::Ordering| ordering.is_eq(),
        CompareOperator::NotEq => |ordering: std::cmp::Ordering| ordering.is_ne(),
        CompareOperator::Gt => |ordering: std::cmp::Ordering| ordering.is_gt(),
        CompareOperator::Gte => |ordering: std::cmp::Ordering| ordering.is_ge(),
        CompareOperator::Lt => |ordering: std::cmp::Ordering| ordering.is_lt(),
        CompareOperator::Lte => |ordering: std::cmp::Ordering| ordering.is_le(),
    };
    let result = decoded_byte_predicate(data, dtype, rhs.dtype().nullability(), |value| {
        predicate(value.cmp(bytes))
    })?;
    data.metrics.record_fused_compare_predicate();
    Ok(Some(result))
}

/// Compare null-free PLAIN i64 bytes directly, without an aligned logical-value copy.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
fn compare_plain_i64(
    data: &ParquetPageData,
    dtype: &DType,
    rhs: &Scalar,
    operator: CompareOperator,
) -> VortexResult<Option<ArrayRef>> {
    if data.page.encoding() != Encoding::PLAIN
        || data.descriptor.physical_type() != PhysicalType::INT64
        || data.descriptor.max_rep_level() != 0
        || !matches!(dtype, DType::Primitive(PType::I64, _))
        || !dtype.eq_ignore_nullability(rhs.dtype())
        || rhs.is_null()
    {
        return Ok(None);
    }
    let constant = i64::try_from(rhs)?;
    let page = data.page.page()?;
    let values = match data.descriptor.max_def_level() {
        0 => value_stream_and_validity(page, 0)?.0,
        1 => match single_present_run_values(page) {
            Some(values) => values,
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    let len = usize::try_from(data.page.num_values())?;
    let byte_len = len
        .checked_mul(8)
        .ok_or_else(|| vortex_err!("PLAIN numeric payload length overflow"))?;
    vortex_ensure!(byte_len <= values.len(), "truncated PLAIN numeric payload");
    let (values, _) = values[..byte_len].as_chunks::<8>();
    // SAFETY: compiled only for little-endian aarch64 with NEON; the full payload is checked.
    let bits = unsafe { neon_compare::compare_i64(values, constant, operator) };
    let validity = Validity::from(dtype.nullability()).union_nullability(rhs.dtype().nullability());
    data.metrics.record_fused_compare_predicate();
    Ok(Some(BoolArray::new(bits, validity).into_array()))
}

/// Compare a null-free PLAIN narrow integer page without allocating its logical value buffer.
/// Validate every physical value before exposing the selection mask.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
fn compare_plain_narrow(
    data: &ParquetPageData,
    dtype: &DType,
    rhs: &Scalar,
    operator: CompareOperator,
) -> VortexResult<Option<ArrayRef>> {
    if data.page.encoding() != Encoding::PLAIN
        || data.descriptor.physical_type() != PhysicalType::INT32
        || !dtype.eq_ignore_nullability(rhs.dtype())
        || rhs.is_null()
    {
        return Ok(None);
    }
    macro_rules! bounds {
        ($native:ty) => {
            (
                i32::from(<$native>::MIN),
                i32::from(<$native>::MAX),
                i32::from(<$native>::try_from(rhs)?),
            )
        };
    }
    let (low, high, constant) = match dtype {
        DType::Primitive(PType::I8, _) => bounds!(i8),
        DType::Primitive(PType::I16, _) => bounds!(i16),
        DType::Primitive(PType::U8, _) => bounds!(u8),
        DType::Primitive(PType::U16, _) => bounds!(u16),
        _ => return Ok(None),
    };
    let page = data.page.page()?;
    let present_run = (data.descriptor.max_def_level() == 1)
        .then(|| single_present_run_values(page))
        .flatten();
    let (values, valid) = match present_run {
        Some(values) => (values, None),
        None => value_stream_and_validity(page, data.descriptor.max_def_level())?,
    };
    if valid
        .as_ref()
        .is_some_and(|valid| valid.iter().any(|valid| !valid))
    {
        return Ok(None);
    }
    let len = usize::try_from(data.page.num_values())?;
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| vortex_err!("PLAIN numeric payload length overflow"))?;
    vortex_ensure!(byte_len <= values.len(), "truncated PLAIN numeric payload");
    let (values, _) = values[..byte_len].as_chunks::<4>();
    // SAFETY: this function is compiled only when little-endian aarch64 NEON is enabled.
    let (bits, min, max) = unsafe { neon_compare::compare(values, constant, operator) };
    vortex_ensure!(
        min >= low && max <= high,
        "PLAIN integer value exceeds logical {dtype} range"
    );
    let validity = Validity::from(dtype.nullability()).union_nullability(rhs.dtype().nullability());
    data.metrics.record_fused_compare_predicate();
    Ok(Some(BoolArray::new(bits, validity).into_array()))
}

/// Registers reduction and execution kernels for every Parquet page encoding in `session`.
///
/// Registration is idempotent for a session. A `ParquetFormat` may open thousands of files against
/// one session, and appending the same kernel on every open would turn kernel dispatch into a linear
/// walk through the file count.
pub(crate) fn register_kernels(session: &VortexSession) {
    session.get::<ParquetKernelRegistration>().0.call_once(|| {
        dictionary_set::register(session);
        hybrid_array::register(session);
        page_validity::register(session);
        let kernels = session.kernels();
        kernels.register_execute_parent_kernel(
            Dict.id(),
            ParquetRleDictionary,
            TakeExecuteAdaptor(ParquetRleDictionary),
        );
        kernels.register_execute_parent_kernel(
            Dict.id(),
            ParquetPlainDictionary,
            TakeExecuteAdaptor(ParquetPlainDictionary),
        );
        kernels.register_execute_parent_kernel(
            Slice.id(),
            ParquetRleDictionary,
            SliceExecuteAdaptor(ParquetRleDictionary),
        );
        kernels.register_execute_parent_kernel(
            Slice.id(),
            ParquetPlainDictionary,
            SliceExecuteAdaptor(ParquetPlainDictionary),
        );

        register_filter_kernels(session);
        register_like_kernels(session);
        register_compare_kernels(session);
        register_cast_kernels(session);
        register_byte_length_kernels(session);
    });
}

#[derive(Clone, Debug, Default)]
struct ParquetKernelRegistration(Arc<Once>);

impl SessionVar for ParquetKernelRegistration {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn register_byte_length_kernels(session: &VortexSession) {
    macro_rules! register {
        ($vtable:expr) => {{
            let kernels = session.kernels();
            if !kernels.has_execute_parent(ByteLength.id(), $vtable.id()) {
                kernels.register_execute_parent_kernel(
                    ByteLength.id(),
                    $vtable,
                    ByteLengthExecuteAdaptor($vtable),
                );
            }
        }};
    }
    register!(ParquetPlain);
    register!(ParquetPlainDictionary);
    register!(ParquetRle);
    register!(ParquetBitPacked);
    register!(ParquetDeltaBinaryPacked);
    register!(ParquetDeltaLengthByteArray);
    register!(ParquetDeltaByteArray);
    register!(ParquetRleDictionary);
    register!(ParquetByteStreamSplit);
}

fn register_filter_kernels(session: &VortexSession) {
    macro_rules! register {
        ($vtable:expr) => {{
            let kernels = session.kernels();
            if !kernels.has_execute_parent(Filter.id(), $vtable.id()) {
                kernels.register_execute_parent_kernel(
                    Filter.id(),
                    $vtable,
                    FilterExecuteAdaptor($vtable),
                );
            }
        }};
    }
    register!(ParquetPlain);
    register!(ParquetPlainDictionary);
    register!(ParquetRle);
    register!(ParquetBitPacked);
    register!(ParquetDeltaBinaryPacked);
    register!(ParquetDeltaLengthByteArray);
    register!(ParquetDeltaByteArray);
    register!(ParquetRleDictionary);
    register!(ParquetByteStreamSplit);
}

fn register_like_kernels(session: &VortexSession) {
    macro_rules! register {
        ($vtable:expr) => {{
            let kernels = session.kernels();
            if !kernels.has_execute_parent(Like.id(), $vtable.id()) {
                kernels.register_execute_parent_kernel(
                    Like.id(),
                    $vtable,
                    LikeExecuteAdaptor($vtable),
                );
            }
        }};
    }
    register!(ParquetPlain);
    register!(ParquetPlainDictionary);
    register!(ParquetRle);
    register!(ParquetBitPacked);
    register!(ParquetDeltaBinaryPacked);
    register!(ParquetDeltaLengthByteArray);
    register!(ParquetDeltaByteArray);
    register!(ParquetRleDictionary);
    register!(ParquetByteStreamSplit);
}

fn register_compare_kernels(session: &VortexSession) {
    macro_rules! register {
        ($vtable:expr) => {{
            let kernels = session.kernels();
            if !kernels.has_execute_parent(Compare.id(), $vtable.id()) {
                kernels.register_execute_parent_kernel(
                    Compare.id(),
                    $vtable,
                    CompareExecuteAdaptor($vtable),
                );
            }
        }};
    }
    register!(ParquetPlain);
    register!(ParquetPlainDictionary);
    register!(ParquetRle);
    register!(ParquetBitPacked);
    register!(ParquetDeltaBinaryPacked);
    register!(ParquetDeltaLengthByteArray);
    register!(ParquetDeltaByteArray);
    register!(ParquetRleDictionary);
    register!(ParquetByteStreamSplit);
}

fn register_cast_kernels(session: &VortexSession) {
    macro_rules! register {
        ($vtable:expr) => {{
            let kernels = session.kernels();
            kernels.register_reduce_parent_rule(AnyScalarFn, $vtable, const { &$vtable });
            if !kernels.has_execute_parent(Cast.id(), $vtable.id()) {
                kernels.register_execute_parent_kernel(
                    Cast.id(),
                    $vtable,
                    CastExecuteAdaptor($vtable),
                );
            }
        }};
    }
    register!(ParquetPlain);
    register!(ParquetPlainDictionary);
    register!(ParquetRle);
    register!(ParquetBitPacked);
    register!(ParquetDeltaBinaryPacked);
    register!(ParquetDeltaLengthByteArray);
    register!(ParquetDeltaByteArray);
    register!(ParquetRleDictionary);
    register!(ParquetByteStreamSplit);
}

/// Filters a page while its Parquet decoder is live, skipping encoded values for false mask runs.
fn filter_page_parts(
    data: &ParquetPageData,
    dtype: &DType,
    mask: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let page = data.page.page()?;
    let (values, _) = value_stream_and_levels(page, data.descriptor.max_def_level())?;
    let valid = data.page.presence(data.descriptor.max_def_level())?;
    vortex_ensure!(
        mask.len() == usize::try_from(data.page.num_values())?,
        "filter mask length does not match Parquet page"
    );
    let present = valid.as_deref().map_or_else(
        || usize::try_from(data.page.num_values()),
        |bits| Ok(bits.present()),
    )?;

    match data.descriptor.physical_type() {
        PhysicalType::BOOLEAN => {
            let mut decoder = make_decoder::<BoolType>(data, values, present)?;
            let selected_valid = selected_validity(valid.as_deref(), mask);
            let count = selected_valid
                .as_ref()
                .map_or_else(|| mask.true_count(), BitBuffer::true_count);
            let mut output = BitBufferMut::with_capacity(count);
            let mut scratch = [false; 256];
            visit_masked(
                decoder.as_mut(),
                valid.as_deref(),
                mask,
                |decoder, mut count| {
                    while count != 0 {
                        let n = count.min(scratch.len());
                        let got = decoder.get(&mut scratch[..n]).map_err(|e| {
                            vortex_err!("failed to read selected Boolean values: {e}")
                        })?;
                        vortex_ensure!(got == n, "truncated selected Boolean values");
                        for &v in &scratch[..n] {
                            output.append(v);
                        }
                        count -= n;
                    }
                    Ok(())
                },
            )?;
            logicalize(scatter_bool(output.freeze(), selected_valid)?, dtype)
        }
        PhysicalType::INT32 if dtype.is_decimal() => {
            filter_decimal::<Int32Type, i32>(data, values, valid, present, mask, dtype, ctx)
        }
        PhysicalType::INT32 => {
            filter_primitive::<Int32Type, i32>(data, values, valid, present, mask, dtype)
        }
        PhysicalType::INT64 if dtype.is_decimal() => {
            filter_decimal::<Int64Type, i64>(data, values, valid, present, mask, dtype, ctx)
        }
        PhysicalType::INT64 => {
            filter_primitive::<Int64Type, i64>(data, values, valid, present, mask, dtype)
        }
        PhysicalType::FLOAT => {
            filter_primitive::<FloatType, f32>(data, values, valid, present, mask, dtype)
        }
        PhysicalType::DOUBLE => {
            filter_primitive::<DoubleType, f64>(data, values, valid, present, mask, dtype)
        }
        PhysicalType::BYTE_ARRAY => {
            let mut decoder = make_decoder::<ByteArrayType>(data, values, present)?;
            let (decoded, selected_valid) = decode_masked::<ByteArrayType, ByteArray>(
                decoder.as_mut(),
                valid.as_deref(),
                mask,
            )?;
            build_bytes(
                decoded.iter().map(ByteArray::data),
                selected_valid.as_ref(),
                dtype,
            )
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            let mut decoder = make_decoder::<FixedLenByteArrayType>(data, values, present)?;
            let (decoded, selected_valid) = decode_masked::<
                FixedLenByteArrayType,
                FixedLenByteArray,
            >(decoder.as_mut(), valid.as_deref(), mask)?;
            build_fixed_bytes(decoded, selected_valid, dtype)
        }
        PhysicalType::INT96 => {
            let mut decoder = make_decoder::<Int96Type>(data, values, present)?;
            let (decoded, selected_valid) =
                decode_masked::<Int96Type, Int96>(decoder.as_mut(), valid.as_deref(), mask)?;
            build_int96(decoded, selected_valid, dtype)
        }
    }
}

fn filter_primitive<T, N>(
    data: &ParquetPageData,
    values: Bytes,
    valid: Option<Arc<hybrid_array::Presence>>,
    present: usize,
    mask: &Mask,
    dtype: &DType,
) -> VortexResult<ArrayRef>
where
    T: ParquetDataType<T = N>,
    N: NativePType + Default,
{
    if let Some(values) = filter_plain_numeric::<N>(data, &values, valid.as_deref(), present, mask)?
    {
        return logicalize(
            PrimitiveArray::new(values, Validity::from(dtype.nullability())).into_array(),
            dtype,
        );
    }
    let mut decoder = make_decoder::<T>(data, values, present)?;
    let (decoded, selected_valid) =
        decode_masked::<T, N>(decoder.as_mut(), valid.as_deref(), mask)?;
    let (values, validity) = scatter(decoded, selected_valid);
    logicalize(
        PrimitiveArray::new(Buffer::from(values), validity).into_array(),
        dtype,
    )
}

fn filter_decimal<T, N>(
    data: &ParquetPageData,
    values: Bytes,
    valid: Option<Arc<hybrid_array::Presence>>,
    present: usize,
    mask: &Mask,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef>
where
    T: ParquetDataType<T = N>,
    N: NativePType + NativeDecimalType + Default,
{
    if let Some(values) = filter_plain_numeric::<N>(data, &values, valid.as_deref(), present, mask)?
    {
        let DType::Decimal(decimal_dtype, _) = dtype else {
            vortex_bail!("Parquet decimal decoder received non-decimal dtype {dtype}")
        };
        return logicalize(
            decimal_array(
                values,
                *decimal_dtype,
                Validity::from(dtype.nullability()),
                ctx,
            )?,
            dtype,
        );
    }
    let mut decoder = make_decoder::<T>(data, values, present)?;
    let (decoded, selected_valid) =
        decode_masked::<T, N>(decoder.as_mut(), valid.as_deref(), mask)?;
    build_decimal(decoded, selected_valid, dtype, ctx)
}

/// PLAIN numeric offsets are known without advancing a decoder. Read just the selected values,
/// including unaligned payloads, after validating the complete payload (also its unselected tail).
fn filter_plain_numeric<N: NativePType>(
    data: &ParquetPageData,
    values: &[u8],
    valid: Option<&hybrid_array::Presence>,
    present: usize,
    mask: &Mask,
) -> VortexResult<Option<Buffer<N>>> {
    if data.page.encoding() != Encoding::PLAIN || valid.is_some_and(|valid| valid.len() != present)
    {
        return Ok(None);
    }
    let width = size_of::<N>();
    let byte_len = present
        .checked_mul(width)
        .ok_or_else(|| vortex_err!("PLAIN numeric payload length overflow"))?;
    vortex_ensure!(byte_len <= values.len(), "truncated PLAIN numeric payload");
    // Result collection loses the iterator's exact lower size bound. Reserve the known output
    // length explicitly so a sparse selection allocates once instead of growing while gathering.
    let mut selected = BufferMut::with_capacity(mask.true_count());
    let mut read = |index: usize| -> VortexResult<()> {
        selected.push(N::try_from_le_bytes(
            &values[index * width..(index + 1) * width],
        )?);
        Ok(())
    };
    match mask.indices() {
        vortex::mask::AllOr::All => (0..present).try_for_each(read)?,
        vortex::mask::AllOr::None => {}
        vortex::mask::AllOr::Some(indices) => indices.iter().copied().try_for_each(&mut read)?,
    }
    Ok(Some(selected.freeze()))
}

/// Uses `Decoder::skip` for false runs and `Decoder::get` for true runs.
fn selected_validity(validity: Option<&hybrid_array::Presence>, mask: &Mask) -> Option<BitBuffer> {
    let all = [(0, mask.len())];
    let slices = match mask.slices() {
        vortex::mask::AllOr::All => &all[..],
        vortex::mask::AllOr::None => &[],
        vortex::mask::AllOr::Some(slices) => slices,
    };
    validity.map(|validity| {
        let mut selected = BitBufferMut::with_capacity(mask.true_count());
        for &(start, end) in slices {
            let mut row = start;
            for (present_start, present_end) in validity.slices(start..end) {
                selected.append_n(false, present_start - row);
                selected.append_n(true, present_end - present_start);
                row = present_end;
            }
            selected.append_n(false, end - row);
        }
        selected.freeze()
    })
}

fn decode_masked<T, N>(
    decoder: &mut dyn Decoder<T>,
    validity: Option<&hybrid_array::Presence>,
    mask: &Mask,
) -> VortexResult<(Vec<N>, Option<BitBuffer>)>
where
    T: ParquetDataType<T = N>,
    N: Default,
{
    let selected_valid = selected_validity(validity, mask);
    let count = selected_valid
        .as_ref()
        .map_or_else(|| mask.true_count(), BitBuffer::true_count);
    let mut decoded = Vec::with_capacity(count);
    visit_masked(decoder, validity, mask, |decoder, present| {
        let offset = decoded.len();
        decoded.resize_with(offset + present, N::default);
        let count = decoder
            .get(&mut decoded[offset..])
            .map_err(|e| vortex_err!("failed to read selected Parquet values: {e}"))?;
        vortex_ensure!(count == present, "truncated selected Parquet values");
        Ok(())
    })?;
    Ok((decoded, selected_valid))
}

fn visit_masked<T: ParquetDataType>(
    decoder: &mut dyn Decoder<T>,
    validity: Option<&hybrid_array::Presence>,
    mask: &Mask,
    mut read: impl FnMut(&mut dyn Decoder<T>, usize) -> VortexResult<()>,
) -> VortexResult<()> {
    let all = [(0, mask.len())];
    let slices = match mask.slices() {
        vortex::mask::AllOr::All => &all[..],
        vortex::mask::AllOr::None => &[],
        vortex::mask::AllOr::Some(slices) => slices,
    };
    let present_in = |start, end| validity.map_or(end - start, |p| p.rank(end) - p.rank(start));
    let mut previous = 0;
    // This local decoder is discarded after selection. Do not decode/validate an unused tail.
    for (start, end) in slices.iter().copied() {
        let skip = present_in(previous, start);
        if skip != 0 {
            let got = decoder
                .skip(skip)
                .map_err(|e| vortex_err!("failed to skip Parquet values: {e}"))?;
            vortex_ensure!(got == skip, "truncated skipped Parquet values");
        }
        let present = present_in(start, end);
        if present != 0 {
            read(decoder, present)?;
        }
        previous = end;
    }
    Ok(())
}

/// Returns a dictionary's binary payload without decoding codes or validating unreferenced text.
fn binary_dictionary_values(data: &ParquetPageData) -> VortexResult<Option<ArrayRef>> {
    if data.page.is_dictionary_page()
        || data.descriptor.physical_type() != PhysicalType::BYTE_ARRAY
        || !matches!(
            data.encoding(),
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
        )
    {
        return Ok(None);
    }
    let Some(source) = data.dictionary_values.as_ref() else {
        return Ok(None);
    };
    if matches!(source.dtype(), DType::Binary(_)) {
        return Ok(Some(source.clone()));
    }
    let Some(page) = source.as_opt::<ParquetPlain>() else {
        return Ok(None);
    };
    if !page.data().page.is_dictionary_page() {
        return Ok(None);
    }
    // A Parquet dictionary page contains bytes regardless of its field's logical string type.
    // Relabel only this known page representation, without executing a fallible UTF-8 cast.
    Ok(Some(
        Array::try_from_parts(ArrayParts::new(
            ParquetPlain,
            DType::Binary(page.dtype().nullability()),
            page.len(),
            page.data().clone(),
            page.slots().iter().cloned().collect::<ArraySlots>(),
        ))?
        .into_array(),
    ))
}

/// Reduces a Parquet dictionary page to Vortex's native dictionary representation.
///
/// This is deliberately a structural reduction rather than a catalogue of predicate kernels.
/// Once the values and codes are separate, Vortex's generic `DictArray` rules can push any safe
/// scalar function through the dictionary. Those rules make the decision from scalar-function
/// properties such as fallibility and null sensitivity, and therefore automatically cover new
/// scalar functions without this crate learning their names.
fn reduce_dictionary_page(data: &ParquetPageData, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
    if data.page.is_dictionary_page()
        || !matches!(
            data.page.encoding(),
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
        )
    {
        return Ok(None);
    }

    let values = data
        .dictionary_values
        .as_ref()
        .ok_or_else(|| vortex_err!("dictionary-encoded page has no dictionary values"))?
        .clone();
    // A metadata-only cast can leave the dictionary in the original physical dtype. Keep that
    // path on the page decoder so conversion and validation happen in the requested dtype.
    if !values.dtype().eq_ignore_nullability(dtype) {
        return Ok(None);
    }
    let codes = decode_dictionary_codes(data, values.len())?;
    Ok(Some(DictArray::try_new(codes, values)?.into_array()))
}

fn decode_dictionary_codes(
    data: &ParquetPageData,
    dictionary_len: usize,
) -> VortexResult<ArrayRef> {
    if let Some(codes) = data.dictionary_codes.get() {
        return Ok(codes.clone());
    }
    let page = data.page.page()?;
    // A complete all-present run needs neither a row-sized validity allocation nor a scatter.
    // Keep its nullable type even though every code in this page is valid.
    let present_run = (data.descriptor.max_def_level() == 1)
        .then(|| single_present_run_values(page))
        .flatten();
    let all_present = present_run.is_some();
    let (encoded_codes, valid) = match present_run {
        Some(values) => (values, None),
        None => (
            value_stream_and_levels(page, data.descriptor.max_def_level())?.0,
            data.page.presence(data.descriptor.max_def_level())?,
        ),
    };
    let _initializing = data.page.shared.initialized.lock();
    if let Some(codes) = data.dictionary_codes.get() {
        return Ok(codes.clone());
    }
    vortex_ensure!(
        !encoded_codes.is_empty(),
        "dictionary code stream has no bit width"
    );
    let codes = hybrid_array::codes_with_presence(
        encoded_codes.slice(1..),
        encoded_codes[0],
        usize::try_from(data.page.num_values())?,
        dictionary_len,
        if all_present { None } else { valid },
        data.descriptor.max_def_level() != 0,
    )?;
    // Predicate reduction and projection share this immutable page and dictionary. Retain the
    // encoded codes with the page, just as we retain decompressed bytes, so each consumer can
    // reuse preparation. The page's first-use lock serializes publication.
    drop(data.dictionary_codes.set(codes.clone()));
    Ok(codes)
}

fn reduce_dictionary_parent(
    data: &ParquetPageData,
    dtype: &DType,
    parent: &ArrayRef,
    child_idx: usize,
) -> VortexResult<Option<ArrayRef>> {
    let Some(parent) = parent.as_opt::<ScalarFn>() else {
        return Ok(None);
    };
    let Some(dictionary) = reduce_dictionary_page(data, dtype)? else {
        return Ok(None);
    };
    let mut children = parent.iter_children().cloned().collect::<Vec<_>>();
    let Some(child) = children.get_mut(child_idx) else {
        return Ok(None);
    };
    *child = dictionary;
    Ok(Some(
        ScalarFnArray::try_new(parent.scalar_fn().clone(), children)?.into_array(),
    ))
}

fn reduce_page_parent<V>(
    array: ArrayView<'_, V>,
    vtable: V,
    parent: &ArrayRef,
    child_idx: usize,
) -> VortexResult<Option<ArrayRef>>
where
    V: VTable<TypedArrayData = ParquetPageData>,
{
    if child_idx == 0
        && let Some(parent) = parent.as_opt::<ScalarFn>()
        && parent.scalar_fn().id() == Cast.id()
        && direct_dtype(parent.dtype(), array.data().descriptor.physical_type())
        && (parent.dtype().is_nullable() || !array.dtype().is_nullable())
    {
        if matches!(
            (array.dtype(), parent.dtype()),
            (DType::Primitive(..), DType::Primitive(..))
        ) && let Some(dictionary) = reduce_dictionary_page(array.data(), array.dtype())?
        {
            return Ok(Some(dictionary.cast(parent.dtype().clone())?));
        }
        // A cast target supported by the Parquet decoder is a metadata rewrite until somebody asks
        // for values. This preserves the encoded page below LIKE/compare and performs conversion
        // (including UTF-8 validation) exactly once during decode.
        let slots: ArraySlots = array.slots().iter().cloned().collect();
        let cast = Array::try_from_parts(ArrayParts::new(
            vtable,
            parent.dtype().clone(),
            array.len(),
            array.data().clone(),
            slots,
        ))?
        .into_array();
        return Ok(Some(cast));
    }
    reduce_dictionary_parent(array.data(), array.dtype(), parent, child_idx)
}

fn make_decoder<T: ParquetDataType>(
    data: &ParquetPageData,
    values: Bytes,
    present: usize,
) -> VortexResult<Box<dyn Decoder<T>>>
where
    T::T: Sync,
{
    // The legacy PLAIN_DICTIONARY enum is valid on a dictionary-page header, but the dictionary
    // payload itself is always PLAIN encoded. Passing that header enum to parquet-rs asks it to
    // construct a *code* decoder and either fails immediately or recursively asks for another
    // dictionary. Data-page headers retain their actual value encoding.
    let encoding = if data.page.is_dictionary_page() {
        Encoding::PLAIN
    } else {
        data.page.encoding()
    };
    let mut decoder: Box<dyn Decoder<T>> = if matches!(
        encoding,
        Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
    ) {
        let dictionary = data
            .dictionary
            .as_ref()
            .ok_or_else(|| vortex_err!("dictionary-encoded page has no dictionary"))?;
        dictionary_decoder::new::<T>(dictionary, &data.descriptor)?
    } else {
        get_decoder::<T>(Arc::clone(&data.descriptor), encoding)
            .map_err(|e| vortex_err!("failed to construct Parquet {encoding} decoder: {e}"))?
    };
    decoder
        .set_data(values, present)
        .map_err(|e| vortex_err!("failed to initialize Parquet {encoding} decoder: {e}"))?;
    Ok(decoder)
}

/// PLAIN numbers already have their native representation on little-endian hosts. Null-free
/// pages can borrow that storage; unaligned payloads need one copy, without zero initialization.
fn plain_numeric_buffer<N: NativePType>(
    data: &ParquetPageData,
    values: &Bytes,
    valid: Option<&BitBuffer>,
    present: usize,
) -> VortexResult<Option<Buffer<N>>> {
    // Callers already counted present values while decoding definition levels.
    // A matching logical row count proves there are no nulls without another full pass.
    if !cfg!(target_endian = "little")
        || data.page.encoding() != Encoding::PLAIN
        || valid.is_some_and(|valid| valid.len() != present)
    {
        return Ok(None);
    }
    let byte_len = present
        .checked_mul(size_of::<N>())
        .ok_or_else(|| vortex_err!("PLAIN numeric payload length overflow"))?;
    vortex_ensure!(byte_len <= values.len(), "truncated PLAIN numeric payload");
    let buffer = ByteBuffer::from(values.slice(..byte_len)).aligned(Alignment::of::<N>());
    Ok(Some(Buffer::from_byte_buffer(buffer)))
}

/// Decode PLAIN INT32 directly into a smaller logical integer buffer. Validate every narrowed
/// value by round-tripping it before exposing the result, without a separate range scan.
fn decode_plain_narrow(
    data: &ParquetPageData,
    values: &[u8],
    valid: Option<&BitBuffer>,
    present: usize,
    dtype: &DType,
) -> VortexResult<Option<ArrayRef>> {
    if data.page.encoding() != Encoding::PLAIN
        || !matches!(
            dtype,
            DType::Primitive(PType::I8 | PType::I16 | PType::U8 | PType::U16, _)
        )
        || valid.is_some_and(|valid| valid.len() != present)
    {
        return Ok(None);
    }
    let byte_len = present
        .checked_mul(4)
        .ok_or_else(|| vortex_err!("PLAIN numeric payload length overflow"))?;
    vortex_ensure!(byte_len <= values.len(), "truncated PLAIN numeric payload");
    let (values, _) = values[..byte_len].as_chunks::<4>();
    // The Arrow schema may override physical field nullability. Every value is present here,
    // so preserve the requested logical nullability just as logicalize does for other decoders.
    let validity = Validity::from(dtype.nullability());
    macro_rules! narrow {
        ($native:ty) => {{
            let mut lost_bits = 0i32;
            let mut narrowed = BufferMut::<$native>::with_capacity(values.len());
            #[expect(
                clippy::cast_possible_truncation,
                reason = "round-trip validation rejects any truncation before returning the array"
            )]
            for (bytes, slot) in values
                .iter()
                .zip(&mut narrowed.spare_capacity_mut()[..values.len()])
            {
                let value = i32::from_le_bytes(*bytes);
                let narrow = value as $native;
                // OR preserves any mismatch, including signed-extension and unsigned-range
                // errors. Invalid values can never cancel one another in the reduction.
                lost_bits |= value ^ i32::from(narrow);
                slot.write(narrow);
            }
            vortex_ensure!(
                lost_bits == 0,
                "PLAIN integer value exceeds logical {dtype} range"
            );
            // SAFETY: the two equal-length slices above initialize every output slot exactly
            // once. No partially initialized buffer is exposed, including on validation failure.
            unsafe { narrowed.set_len(values.len()) };
            Some(PrimitiveArray::new(narrowed.freeze(), validity).into_array())
        }};
    }
    Ok(match dtype {
        DType::Primitive(PType::I8, _) => narrow!(i8),
        DType::Primitive(PType::I16, _) => {
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            {
                // SAFETY: this branch is compiled only for little-endian aarch64 with NEON.
                let (values, in_range) = unsafe { neon_narrow::i16_values(values) };
                vortex_ensure!(
                    in_range,
                    "PLAIN integer value exceeds logical {dtype} range"
                );
                Some(PrimitiveArray::new(values, validity).into_array())
            }
            #[cfg(not(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            )))]
            {
                narrow!(i16)
            }
        }
        DType::Primitive(PType::U8, _) => narrow!(u8),
        DType::Primitive(PType::U16, _) => narrow!(u16),
        _ => None,
    })
}

fn decode_primitive<T, N>(
    data: &ParquetPageData,
    values: Bytes,
    valid: Option<BitBuffer>,
    present: usize,
    dtype: &DType,
) -> VortexResult<ArrayRef>
where
    T: ParquetDataType<T = N>,
    N: NativePType + Default,
{
    if let Some(values) = plain_numeric_buffer::<N>(data, &values, valid.as_ref(), present)? {
        let validity = if valid.is_some() {
            Validity::AllValid
        } else {
            Validity::NonNullable
        };
        return logicalize(PrimitiveArray::new(values, validity).into_array(), dtype);
    }
    let mut decoder = make_decoder::<T>(data, values, present)?;
    let mut decoded = vec![N::default(); present];
    let count = decoder
        .get(&mut decoded)
        .map_err(|e| vortex_err!("failed to decode Parquet values: {e}"))?;
    vortex_ensure!(
        count == present,
        "Parquet decoder returned {count} of {present} values"
    );
    let (values, validity) = scatter(decoded, valid);
    logicalize(
        PrimitiveArray::new(Buffer::from(values), validity).into_array(),
        dtype,
    )
}

fn decode_decimal_primitive<T, N>(
    data: &ParquetPageData,
    values: Bytes,
    valid: Option<BitBuffer>,
    present: usize,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef>
where
    T: ParquetDataType<T = N>,
    N: NativePType + NativeDecimalType + Default,
{
    if let Some(values) = plain_numeric_buffer::<N>(data, &values, valid.as_ref(), present)? {
        let DType::Decimal(decimal_dtype, _) = dtype else {
            vortex_bail!("Parquet decimal decoder received non-decimal dtype {dtype}")
        };
        let validity = if valid.is_some() {
            Validity::AllValid
        } else {
            Validity::NonNullable
        };
        return logicalize(decimal_array(values, *decimal_dtype, validity, ctx)?, dtype);
    }
    let mut decoder = make_decoder::<T>(data, values, present)?;
    let mut decoded = vec![N::default(); present];
    let count = decoder
        .get(&mut decoded)
        .map_err(|e| vortex_err!("failed to decode Parquet decimal values: {e}"))?;
    vortex_ensure!(
        count == present,
        "Parquet decoder returned {count} of {present} decimal values"
    );
    build_decimal(decoded, valid, dtype, ctx)
}

fn build_decimal<N>(
    decoded: Vec<N>,
    valid: Option<BitBuffer>,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef>
where
    N: NativePType + NativeDecimalType + Default,
{
    let DType::Decimal(decimal_dtype, _) = dtype else {
        vortex_bail!("Parquet decimal decoder received non-decimal dtype {dtype}")
    };
    let (values, validity) = scatter(decoded, valid);
    logicalize(
        decimal_array(Buffer::from(values), *decimal_dtype, validity, ctx)?,
        dtype,
    )
}

/// Applies Parquet's logical annotation without going through Arrow.
fn logicalize(array: ArrayRef, dtype: &DType) -> VortexResult<ArrayRef> {
    if array.dtype() == dtype {
        return Ok(array);
    }
    if let DType::Extension(ext) = dtype
        && ext.storage_dtype() == array.dtype()
    {
        return Ok(ExtensionArray::try_new(ext.clone(), array)?.into_array());
    }
    if let (Some(primitive), DType::Primitive(target, nullability)) =
        (array.as_opt::<Primitive>(), dtype)
        && primitive.ptype().byte_width() == target.byte_width()
        && primitive.ptype().is_signed_int()
        && target.is_unsigned_int()
    {
        let reinterpreted = primitive.reinterpret_cast(*target).into_array();
        return if reinterpreted.dtype().nullability() == *nullability {
            Ok(reinterpreted)
        } else {
            reinterpreted.cast(dtype.clone())
        };
    }
    array.cast(dtype.clone())
}

fn decode_bool(
    data: &ParquetPageData,
    values: Bytes,
    valid: Option<BitBuffer>,
    present: usize,
) -> VortexResult<ArrayRef> {
    let bits = if data.encoding() == Encoding::PLAIN {
        vortex_ensure!(
            present.div_ceil(8) <= values.len(),
            "truncated PLAIN Boolean payload"
        );
        BitBuffer::new(
            ByteBuffer::from(values.slice(..present.div_ceil(8))),
            present,
        )
    } else {
        let mut decoder = make_decoder::<BoolType>(data, values, present)?;
        let mut out = BitBufferMut::with_capacity(present);
        let mut scratch = [false; 256];
        while out.len() < present {
            let n = (present - out.len()).min(scratch.len());
            let got = decoder
                .get(&mut scratch[..n])
                .map_err(|e| vortex_err!("failed to decode Parquet Boolean values: {e}"))?;
            vortex_ensure!(got == n, "truncated Boolean values");
            for &v in &scratch[..n] {
                out.append(v);
            }
        }
        out.freeze()
    };
    scatter_bool(bits, valid)
}

fn scatter_bool(bits: BitBuffer, valid: Option<BitBuffer>) -> VortexResult<ArrayRef> {
    let Some(valid) = valid else {
        return Ok(BoolArray::new(bits, Validity::NonNullable).into_array());
    };
    if valid.true_count() == valid.len() {
        return Ok(BoolArray::new(bits, Validity::AllValid).into_array());
    }
    let mut out = BitBufferMut::with_capacity(valid.len());
    let mut rank = 0;
    let mut row = 0;
    for (start, end) in valid.set_slices() {
        out.append_n(false, start - row);
        out.append_buffer(&bits.slice(rank..rank + end - start));
        rank += end - start;
        row = end;
    }
    out.append_n(false, valid.len() - row);
    Ok(BoolArray::new(out.freeze(), Validity::from(valid)).into_array())
}

fn decode_bytes(
    data: &ParquetPageData,
    values: Bytes,
    valid: Option<BitBuffer>,
    present: usize,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    {
        // The caller has already opened this page; do not reacquire page() while initializing.
        let _initializing = data.page.shared.initialized.lock();
        if data.decoded_bytes.get().is_none() {
            let decoded = decode_byte_values(data, values, present)?;
            drop(data.decoded_bytes.set(DecodedByteValues {
                values: decoded,
                valid,
            }));
        }
    }
    let decoded = decoded_byte_values(data)?;
    build_page_bytes(data, &decoded.values, decoded.valid.as_ref(), dtype, ctx)
}

fn decode_byte_values(
    data: &ParquetPageData,
    values: Bytes,
    present: usize,
) -> VortexResult<ByteValues> {
    if data.page.encoding() == Encoding::PLAIN {
        let mut remaining = values.as_ref();
        let views = BufferMut::try_from_trusted_len_iter((0..present).map(|_| {
            let (length, rest) = remaining
                .split_first_chunk::<4>()
                .ok_or_else(|| vortex_err!("truncated PLAIN byte-array length"))?;
            let length = usize::try_from(u32::from_le_bytes(*length))?;
            vortex_ensure!(length <= rest.len(), "truncated PLAIN byte-array payload");
            let start = values.len() - rest.len();
            let view = BinaryView::make_view(&rest[..length], 0, u32::try_from(start)?);
            remaining = &rest[length..];
            Ok(view)
        }))?;
        return Ok(ByteValues::Plain {
            buffer: ByteBuffer::from(values),
            views: views.freeze(),
            utf8_validated: OnceLock::new(),
        });
    }
    let mut decoder = make_decoder::<ByteArrayType>(data, values, present)?;
    let mut decoded = vec![ByteArray::default(); present];
    let count = decoder
        .get(&mut decoded)
        .map_err(|e| vortex_err!("failed to decode Parquet byte arrays: {e}"))?;
    vortex_ensure!(
        count == present,
        "Parquet decoder returned {count} of {present} byte arrays"
    );
    Ok(ByteValues::Decoded(decoded))
}

fn decode_fixed_bytes(
    data: &ParquetPageData,
    values: Bytes,
    valid: Option<BitBuffer>,
    present: usize,
    dtype: &DType,
) -> VortexResult<ArrayRef> {
    let mut decoder = make_decoder::<FixedLenByteArrayType>(data, values, present)?;
    let mut decoded = vec![FixedLenByteArray::default(); present];
    let count = decoder
        .get(&mut decoded)
        .map_err(|e| vortex_err!("failed to decode Parquet fixed byte arrays: {e}"))?;
    vortex_ensure!(
        count == present,
        "Parquet decoder returned {count} of {present} fixed byte arrays"
    );
    build_fixed_bytes(decoded, valid, dtype)
}

fn build_fixed_bytes(
    decoded: Vec<FixedLenByteArray>,
    valid: Option<BitBuffer>,
    dtype: &DType,
) -> VortexResult<ArrayRef> {
    let logical_len = valid.as_ref().map_or(decoded.len(), BitBuffer::len);
    let mut builder = VarBinViewBuilder::with_capacity(dtype.clone(), logical_len);
    let mut next = decoded.into_iter();
    match valid {
        Some(valid) if valid.iter().all(|is_valid| is_valid) => {
            for value in next {
                builder.append_value(value.data());
            }
        }
        Some(valid) => {
            for is_valid in valid.iter() {
                if is_valid {
                    let value = next.next().ok_or_else(|| {
                        vortex_err!("Parquet validity exceeds decoded fixed byte arrays")
                    })?;
                    builder.append_value(value.data());
                } else {
                    builder.append_null();
                }
            }
        }
        None => {
            for value in next {
                builder.append_value(value.data());
            }
        }
    }
    Ok(builder.finish())
}

fn decode_int96(
    data: &ParquetPageData,
    values: Bytes,
    valid: Option<BitBuffer>,
    present: usize,
    dtype: &DType,
) -> VortexResult<ArrayRef> {
    let mut decoder = make_decoder::<Int96Type>(data, values, present)?;
    let mut decoded = vec![Int96::default(); present];
    let count = decoder
        .get(&mut decoded)
        .map_err(|e| vortex_err!("failed to decode Parquet INT96 values: {e}"))?;
    vortex_ensure!(
        count == present,
        "Parquet decoder returned {count} of {present} INT96 values"
    );
    build_int96(decoded, valid, dtype)
}

fn build_int96(
    decoded: Vec<Int96>,
    valid: Option<BitBuffer>,
    dtype: &DType,
) -> VortexResult<ArrayRef> {
    let DType::Extension(ext) = dtype else {
        vortex_bail!("Parquet INT96 requires a temporal extension dtype, found {dtype}")
    };
    let Some(TemporalMetadata::Timestamp(unit, _)) = ext.metadata_opt::<AnyTemporal>() else {
        vortex_bail!("Parquet INT96 requires a timestamp dtype, found {dtype}")
    };
    let values = decoded
        .into_iter()
        .map(|value| match unit {
            TimeUnit::Nanoseconds => value.to_nanos(),
            TimeUnit::Microseconds => value.to_micros(),
            TimeUnit::Milliseconds => value.to_millis(),
            TimeUnit::Seconds => value.to_seconds(),
            TimeUnit::Days => value.to_seconds().div_euclid(86_400),
        })
        .collect();
    let (values, validity) = scatter(values, valid);
    let storage = PrimitiveArray::new(Buffer::from(values), validity).into_array();
    Ok(ExtensionArray::try_new(ext.clone(), storage)?.into_array())
}

fn build_bytes<'a>(
    decoded: impl ExactSizeIterator<Item = &'a [u8]>,
    valid: Option<&BitBuffer>,
    dtype: &DType,
) -> VortexResult<ArrayRef> {
    let logical_len = valid.map_or_else(|| decoded.len(), BitBuffer::len);
    let mut builder = VarBinViewBuilder::with_capacity(dtype.clone(), logical_len);
    let mut next = decoded;
    match valid {
        Some(valid) if valid.iter().all(|is_valid| is_valid) => {
            for value in next {
                builder.append_value(value);
            }
        }
        Some(valid) => {
            for is_valid in valid.iter() {
                if is_valid {
                    let value = next
                        .next()
                        .ok_or_else(|| vortex_err!("Parquet validity exceeds decoded values"))?;
                    builder.append_value(value);
                } else {
                    builder.append_null();
                }
            }
        }
        None => {
            for value in next {
                builder.append_value(value);
            }
        }
    }
    Ok(builder.finish())
}

/// Like Vortex's varbinview validation, check contiguous storage in bulk. PLAIN interleaves
/// four-byte lengths with payloads: ASCII lengths can remain inside a UTF-8 validation run,
/// while non-ASCII lengths delimit runs and are excluded. ASCII separators also prevent an
/// incomplete character in one string from being completed by bytes in the next string.
fn validate_plain_utf8(buffer: &[u8], count: usize) -> VortexResult<()> {
    let mut cursor = 0;
    let mut start = 0;
    for _ in 0..count {
        let (length, rest) = buffer[cursor..]
            .split_first_chunk::<4>()
            .ok_or_else(|| vortex_err!("truncated PLAIN byte-array length"))?;
        let size = usize::try_from(u32::from_le_bytes(*length))?;
        vortex_ensure!(size <= rest.len(), "truncated PLAIN byte-array payload");
        if !length.is_ascii() {
            vortex_ensure!(
                simdutf8::basic::from_utf8(&buffer[start..cursor]).is_ok(),
                "PLAIN byte-array payload is not valid UTF-8"
            );
            start = cursor + 4;
        }
        cursor += 4 + size;
    }
    vortex_ensure!(
        simdutf8::basic::from_utf8(&buffer[start..cursor]).is_ok(),
        "PLAIN byte-array payload is not valid UTF-8"
    );
    Ok(())
}

fn build_page_bytes(
    data: &ParquetPageData,
    decoded: &ByteValues,
    valid: Option<&BitBuffer>,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if let ByteValues::Plain {
        buffer,
        views,
        utf8_validated,
    } = decoded
    {
        vortex_ensure!(
            matches!(dtype, DType::Utf8(_) | DType::Binary(_)),
            "byte-array page requires a UTF-8 or binary dtype"
        );
        if dtype.is_utf8() && utf8_validated.get().is_none() {
            validate_plain_utf8(buffer, views.len())?;
            utf8_validated.get_or_init(|| ());
        }
        let (views, validity) = match valid {
            None => (views.clone(), Validity::from(dtype.nullability())),
            Some(valid) if valid.iter().all(|valid| valid) => (views.clone(), Validity::AllValid),
            Some(valid) => {
                let mut output = BufferMut::with_capacity(valid.len());
                let mut next = views.iter();
                for is_valid in valid.iter() {
                    output.push(if is_valid {
                        *next
                            .next()
                            .ok_or_else(|| vortex_err!("Parquet validity exceeds decoded values"))?
                    } else {
                        BinaryView::default()
                    });
                }
                vortex_ensure!(
                    next.next().is_none(),
                    "Parquet byte decode returned more values than its validity"
                );
                (output.freeze(), Validity::from(valid.clone()))
            }
        };
        vortex_ensure!(
            dtype.nullability() == validity.nullability(),
            "validity nullability is incompatible with dtype nullability"
        );
        // SAFETY: decode_byte_values checked every length and offset and built the views with
        // BinaryView::make_view, including matching prefixes and buffer index zero. UTF-8 was
        // checked above for every present value. The loop above inserts empty views at nulls
        // and constructs equally sized validity; dtype and nullability are checked explicitly.
        return Ok(unsafe {
            VarBinViewArray::new_unchecked(
                views,
                Arc::from([buffer.clone()]),
                dtype.clone(),
                validity,
            )
        }
        .into_array());
    }
    let mut candidates = vec![data.page.page()?.buffer().clone()];
    if let Some(dictionary) = &data.dictionary {
        candidates.push(dictionary.page()?.buffer().clone());
    }
    if let Some(array) = try_build_zero_copy_bytes(decoded.iter(), valid, dtype, &candidates, ctx)?
    {
        return Ok(array);
    }
    build_bytes(decoded.iter(), valid, dtype)
}

/// Builds views directly over decompressed Parquet storage when its decoder returned `Bytes`
/// slices into a page or dictionary buffer. Encodings such as delta byte array may reconstruct
/// values elsewhere; those safely decline this path and use the copying builder.
fn try_build_zero_copy_bytes<'a>(
    decoded: impl ExactSizeIterator<Item = &'a [u8]>,
    valid: Option<&BitBuffer>,
    dtype: &DType,
    candidates: &[Bytes],
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let mut views =
        BufferMut::<BinaryView>::with_capacity(valid.map_or_else(|| decoded.len(), BitBuffer::len));
    let logical_valid = valid;
    let logical_len = valid.map_or_else(|| decoded.len(), BitBuffer::len);
    let mut next = decoded;
    for index in 0..logical_len {
        if valid.is_some() && !logical_valid.is_none_or(|valid| valid.value(index)) {
            views.push(BinaryView::default());
            continue;
        }
        let value = next
            .next()
            .ok_or_else(|| vortex_err!("Parquet validity exceeds decoded values"))?;
        let bytes = value;
        if bytes.len() <= BinaryView::MAX_INLINED_SIZE {
            views.push(BinaryView::make_view(bytes, 0, 0));
            continue;
        }
        let value_start = bytes.as_ptr() as usize;
        let Some((buffer_index, offset)) =
            candidates.iter().enumerate().find_map(|(idx, buffer)| {
                let buffer_start = buffer.as_ptr() as usize;
                let offset = value_start.checked_sub(buffer_start)?;
                (offset.checked_add(bytes.len())? <= buffer.len()).then_some((idx, offset))
            })
        else {
            return Ok(None);
        };
        let Ok(buffer_index) = u32::try_from(buffer_index) else {
            return Ok(None);
        };
        let Ok(offset) = u32::try_from(offset) else {
            return Ok(None);
        };
        views.push(BinaryView::make_view(bytes, buffer_index, offset));
    }
    vortex_ensure!(
        next.next().is_none(),
        "Parquet byte decode returned more values than its validity"
    );
    let validity = match valid {
        Some(valid) if valid.iter().all(|is_valid| is_valid) => Validity::AllValid,
        Some(valid) => Validity::from(valid.clone()),
        None => Validity::from(dtype.nullability()),
    };
    let buffers: Arc<[ByteBuffer]> = candidates
        .iter()
        .cloned()
        .map(ByteBuffer::from)
        .collect::<Vec<_>>()
        .into();
    Ok(Some(
        VarBinViewArray::try_new(views.freeze(), buffers, dtype.clone(), validity, ctx)?
            .into_array(),
    ))
}

// Decoder output supplies a value for every present position, in logical order.
fn scatter<T: Copy + Default>(values: Vec<T>, valid: Option<BitBuffer>) -> (Vec<T>, Validity) {
    let Some(valid) = valid else {
        return (values, Validity::NonNullable);
    };
    if valid.iter().all(|is_valid| is_valid) {
        return (values, Validity::AllValid);
    }
    // The legacy decode callers have chosen their expanded-value path. Pack validity through
    // the central kernel, then copy contiguous present spans instead of updating a value vector
    // and a packed bitmap together one row at a time.
    let bits = valid;
    let mut out = Vec::with_capacity(bits.len());
    let mut source = 0;
    for (start, end) in bits.set_slices() {
        let count = end - start;
        out.resize(start, T::default());
        out.extend_from_slice(&values[source..source + count]);
        source += count;
    }
    out.resize(bits.len(), T::default());
    (out, Validity::from(bits))
}

/// Recognize exactly one canonical RLE definition-level run marking every row present.
/// Other encodings, multiple runs, nulls, and malformed streams retain the general decoder.
fn single_present_run_values(page: &Page) -> Option<Bytes> {
    let (buf, count, start, end) = match page {
        Page::DataPage {
            buf,
            num_values,
            def_level_encoding: Encoding::RLE,
            ..
        } => {
            let length = u32::from_le_bytes(*buf.first_chunk::<4>()?);
            let end = 4usize.checked_add(usize::try_from(length).ok()?)?;
            (buf, *num_values, 4, end)
        }
        Page::DataPageV2 {
            buf,
            num_values,
            def_levels_byte_len,
            rep_levels_byte_len: 0,
            ..
        } => (
            buf,
            *num_values,
            0,
            usize::try_from(*def_levels_byte_len).ok()?,
        ),
        _ => return None,
    };
    if count == 0 {
        return None;
    }
    let mut levels = buf.get(start..end)?;
    let mut header = u64::from(count) << 1;
    loop {
        let mut expected = u8::try_from(header & 0x7f).ok()?;
        header >>= 7;
        if header != 0 {
            expected |= 0x80;
        }
        let (&byte, rest) = levels.split_first()?;
        if byte != expected {
            return None;
        }
        levels = rest;
        if header == 0 {
            break;
        }
    }
    (levels == [1]).then(|| buf.slice(end..))
}

struct DefinitionLevels {
    bytes: Bytes,
    count: usize,
    encoding: Encoding,
}

fn value_stream_and_validity(
    page: &Page,
    max_def_level: i16,
) -> VortexResult<(Bytes, Option<BitBuffer>)> {
    let (values, levels) = value_stream_and_levels(page, max_def_level)?;
    let valid = levels
        .map(|levels| decode_levels(levels.bytes, levels.count, max_def_level, levels.encoding))
        .transpose()?;
    Ok((values, valid))
}

fn dictionary_stream_and_presence(
    page: &Page,
    max_def_level: i16,
    null_count: Option<usize>,
) -> VortexResult<(Bytes, Option<Arc<hybrid_array::Presence>>)> {
    let (values, levels) = value_stream_and_levels(page, max_def_level)?;
    let valid = levels
        .map(|levels| {
            let source = hybrid_array::Presence::encoded(
                levels.bytes,
                levels.count,
                max_def_level,
                levels.encoding,
            );
            let source = if let Some(nulls) = null_count {
                let present = levels
                    .count
                    .checked_sub(nulls)
                    .ok_or_else(|| vortex_err!("page null count exceeds definition-level count"))?;
                source.with_present_count(present)
            } else {
                source
            };
            Ok::<_, vortex::error::VortexError>(Arc::new(source))
        })
        .transpose()?;
    Ok((values, valid))
}

fn value_stream_and_levels(
    page: &Page,
    max_def_level: i16,
) -> VortexResult<(Bytes, Option<DefinitionLevels>)> {
    match page {
        Page::DataPage {
            buf,
            num_values,
            def_level_encoding,
            ..
        } => {
            if max_def_level == 0 {
                return Ok((buf.clone(), None));
            }
            let count = usize::try_from(*num_values)?;
            let (end, levels) = match def_level_encoding {
                Encoding::RLE => {
                    vortex_ensure!(buf.len() >= 4, "truncated V1 definition-level length");
                    let level_bytes =
                        u32::from_le_bytes(buf[..4].try_into().map_err(|_| {
                            vortex_err!("definition-level length is not four bytes")
                        })?) as usize;
                    let end = 4usize
                        .checked_add(level_bytes)
                        .ok_or_else(|| vortex_err!("definition-level length overflows"))?;
                    vortex_ensure!(end <= buf.len(), "definition levels extend past the page");
                    (end, buf.slice(4..end))
                }
                Encoding::BIT_PACKED => {
                    let bit_width = usize::from(num_required_bits(u64::try_from(max_def_level)?));
                    let level_bytes = count
                        .checked_mul(bit_width)
                        .and_then(|bits| bits.checked_add(7))
                        .map(|bits| bits / 8)
                        .ok_or_else(|| vortex_err!("definition-level length overflows"))?;
                    vortex_ensure!(
                        level_bytes <= buf.len(),
                        "BIT_PACKED definition levels extend past the page"
                    );
                    (level_bytes, buf.slice(..level_bytes))
                }
                encoding => vortex_bail!("invalid V1 definition-level encoding {encoding}"),
            };
            Ok((
                buf.slice(end..),
                Some(DefinitionLevels {
                    bytes: levels,
                    count,
                    encoding: *def_level_encoding,
                }),
            ))
        }
        Page::DataPageV2 {
            buf,
            num_values,
            def_levels_byte_len,
            rep_levels_byte_len,
            ..
        } => {
            vortex_ensure!(
                *rep_levels_byte_len == 0,
                "nested V2 page reached flat decoder"
            );
            if max_def_level == 0 {
                return Ok((buf.clone(), None));
            }
            let end = usize::try_from(*def_levels_byte_len)?;
            vortex_ensure!(
                end <= buf.len(),
                "V2 definition levels extend past the page"
            );
            Ok((
                buf.slice(end..),
                Some(DefinitionLevels {
                    bytes: buf.slice(0..end),
                    count: usize::try_from(*num_values)?,
                    encoding: Encoding::RLE,
                }),
            ))
        }
        // A dictionary page is not a row stream, but its payload is a PLAIN value stream. Modeling
        // that stream as a lazy page array is what permits cast-on-decode and dictionary-value
        // predicates without eagerly materializing the dictionary.
        Page::DictionaryPage { buf, .. } => Ok((buf.clone(), None)),
    }
}

fn decode_levels(
    data: Bytes,
    count: usize,
    max_level: i16,
    encoding: Encoding,
) -> VortexResult<BitBuffer> {
    if max_level == 1
        && let Some(bits) = levels::one_bit(&data, count, encoding)
    {
        #[cfg(test)]
        levels::record_fast_output(count);
        return Ok(bits);
    }
    let width = num_required_bits(u64::try_from(max_level)?);
    let mut rle = RleDecoder::new(width);
    let mut packed = BitReader::new(data.clone());
    if encoding == Encoding::RLE {
        rle.set_data(data)
            .map_err(|e| vortex_err!("failed to initialize definition levels: {e}"))?;
    } else {
        vortex_ensure!(
            encoding == Encoding::BIT_PACKED,
            "invalid definition-level encoding {encoding}"
        );
    }
    let mut bits = BitBufferMut::with_capacity(count);
    let mut scratch = [0i16; 64];
    while bits.len() < count {
        let n = (count - bits.len()).min(scratch.len());
        let read = if encoding == Encoding::RLE {
            rle.get_batch(&mut scratch[..n])
                .map_err(|e| vortex_err!("failed to decode definition levels: {e}"))?
        } else {
            packed.get_batch(&mut scratch[..n], usize::from(width))
        };
        vortex_ensure!(read == n, "truncated definition levels");
        for &level in &scratch[..n] {
            bits.append(level == max_level);
        }
    }
    Ok(bits.freeze())
}

fn decimal_array<N: NativeDecimalType>(
    values: Buffer<N>,
    dtype: DecimalDType,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let width = dtype.canonical_values_type();
    let values = if N::DECIMAL_TYPE == width {
        BufferHandle::new_host(values.into_byte_buffer())
    } else {
        let mask = validity.execute_mask(values.len(), ctx)?;
        copy_to_canonical_width(values.as_slice(), &mask, dtype)?
    };
    Ok(DecimalArray::try_new_handle_from_trusted_values(
        values,
        dtype.canonical_values_type(),
        dtype,
        validity,
    )?
    .into_array())
}

#[cfg(test)]
mod presence_tests {
    use super::*;

    #[test]
    fn bitmap_framing_keeps_the_v1_v2_dictionary_value_stream() {
        let levels = [6, 1, 3, 0x96, 10, 0, 3, 0xe9];
        let payload = [2, 3, 0xe4, 0xe4];
        let mut v1 = u32::try_from(levels.len()).unwrap().to_le_bytes().to_vec();
        v1.extend_from_slice(&levels);
        v1.extend_from_slice(&payload);
        let mut v2 = levels.to_vec();
        v2.extend_from_slice(&payload);
        let pages = [
            Page::DataPage {
                buf: Bytes::from(v1),
                num_values: 19,
                encoding: Encoding::RLE_DICTIONARY,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
            Page::DataPageV2 {
                buf: Bytes::from(v2),
                num_values: 19,
                encoding: Encoding::RLE_DICTIONARY,
                num_nulls: 11,
                num_rows: 19,
                def_levels_byte_len: 8,
                rep_levels_byte_len: 0,
                is_compressed: false,
                statistics: None,
            },
        ];
        let expected = [
            true, true, true, false, true, true, false, true, false, false, true, false, false,
            false, false, false, true, false, false,
        ];
        for page in pages {
            let (values, bits) = dictionary_stream_and_presence(&page, 1, None).unwrap();
            assert_eq!(&values[..], payload);
            assert_eq!(
                (0..expected.len())
                    .map(|row| bits.as_ref().unwrap().value(row))
                    .collect::<Vec<_>>(),
                expected
            );
            let (values, bytes) = value_stream_and_validity(&page, 1).unwrap();
            assert_eq!(&values[..], payload);
            assert_eq!(bytes.unwrap().iter().collect::<Vec<_>>(), expected);
        }
    }
}

#[cfg(test)]
mod scatter_tests {
    use vortex::VortexSessionDefault;
    use vortex::array::VortexSessionExecute;

    use super::*;

    #[test]
    fn bulk_scatter_preserves_rows_nulls_and_word_tails() {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        for len in [0, 1, 63, 64, 65, 129, 2049] {
            for pattern in 0..5 {
                let expected = (0..len)
                    .map(|row| {
                        let present = match pattern {
                            0 => true,
                            1 => false,
                            2 => row % 2 == 0,
                            3 => ![0, 63, 64, 127, 128, 2048].contains(&row),
                            _ => row % 129 < 91,
                        };
                        present.then_some(i64::try_from(row).unwrap() * 37 + 11)
                    })
                    .collect::<Vec<_>>();
                let values = expected.iter().flatten().copied().collect();
                let valid = expected.iter().map(Option::is_some).collect();
                let (result, validity) = scatter(values, Some(valid));
                assert_eq!(
                    result,
                    expected
                        .iter()
                        .map(|v| v.unwrap_or_default())
                        .collect::<Vec<_>>()
                );
                let mask = validity.execute_mask(len, &mut ctx).unwrap();
                assert_eq!(
                    (0..len).map(|row| mask.value(row)).collect::<Vec<_>>(),
                    expected.iter().map(Option::is_some).collect::<Vec<_>>()
                );
            }
        }
        let (values, validity) = scatter(vec![7i32, 11], None);
        assert_eq!(values, [7, 11]);
        assert!(matches!(validity, Validity::NonNullable));
    }
}

#[cfg(test)]
mod metadata_input_tests {
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::SerializedFileReader;
    use vortex::array::arrays::bool::BoolArrayExt;

    use super::*;

    #[test]
    fn raw_page_validity_requests_are_lazy_cached_and_match_actual_nulls() {
        use arrow_array::Int32Array;
        use arrow_array::RecordBatch;
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::EnabledStatistics;
        use parquet::file::properties::WriterProperties;
        use parquet::file::properties::WriterVersion;
        use vortex::VortexSessionDefault;
        use vortex::array::VortexSessionExecute;
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        let expected = (0..4096)
            .map(|i| (i % 17 != 3).then_some(i % 29))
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
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = WriterProperties::builder()
                .set_writer_version(version)
                .set_statistics_enabled(EnabledStatistics::None)
                .set_dictionary_enabled(false)
                .set_compression(Compression::ZSTD(Default::default()))
                .build();
            let mut writer =
                ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(properties)).unwrap();
            writer.write(&batch).unwrap();
            let bytes = Bytes::from(writer.into_inner().unwrap());
            let file = SerializedFileReader::new(bytes.clone()).unwrap();
            let column = file.metadata().row_group(0).column(0);
            let pages = read_compressed_chunk(&bytes, column).unwrap();
            let page = pages
                .into_iter()
                .find(LazyParquetPage::is_data_page)
                .unwrap();
            assert!(page.shared.decompressed.get().is_none());
            let decoded = Arc::clone(&page.shared);
            let array = new_page_array(
                page,
                None,
                None,
                column.column_descr_ptr(),
                DType::Primitive(PType::I32, vortex::dtype::Nullability::Nullable),
                ReaderOptions::default(),
                Arc::new(ScanMetrics::default()),
            )
            .unwrap();
            let a = array.validity().unwrap();
            let b = array.validity().unwrap();
            assert!(
                decoded.decompressed.get().is_none(),
                "validity must not decompress V1 or V2"
            );
            let (Validity::Array(a), Validity::Array(b)) = (a, b) else {
                panic!("mixed validity stays lazy");
            };
            assert!(
                ArrayRef::ptr_eq(&a, &b),
                "repeat access reuses same lazy child"
            );
            assert_eq!(
                a.dtype(),
                &DType::Bool(vortex::dtype::Nullability::NonNullable)
            );
            let selected = a.slice(61..203).unwrap();
            assert!(
                decoded.decompressed.get().is_none(),
                "slicing validity remains lazy"
            );
            let actual = selected.execute::<BoolArray>(&mut ctx).unwrap();
            if version == WriterVersion::PARQUET_2_0 {
                assert!(
                    decoded.decompressed.get().is_none(),
                    "V2 validity must not decompress value payload"
                );
            } else {
                assert!(
                    decoded.decompressed.get().is_some(),
                    "V1 mixed levels are inside compression"
                );
            }
            for (row, value) in expected[61..203].iter().enumerate() {
                assert_eq!(actual.to_bit_buffer().value(row), value.is_some());
            }
        }
    }

    #[test]
    #[ignore = "explicit metadata-only observation of a retained input file"]
    fn inspect_counts_without_decompressing() {
        let path = std::env::var("VP_METADATA_INPUT").unwrap();
        let requested = std::env::var("VP_METADATA_COLUMNS").unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let reader = SerializedFileReader::new(file.try_clone().unwrap()).unwrap();
        for name in requested.split(',') {
            let mut pages = 0usize;
            let mut known = 0usize;
            let mut rows = 0u64;
            let mut known_rows = 0u64;
            let mut known_nulls = 0usize;
            for group in reader.metadata().row_groups() {
                let column = group
                    .columns()
                    .iter()
                    .find(|c| c.column_descr().name() == name)
                    .unwrap();
                for page in read_compressed_chunk(&file, column).unwrap() {
                    assert!(page.shared.decompressed.get().is_none());
                    if page.is_data_page() {
                        pages += 1;
                        rows += u64::from(page.num_values());
                        if let Some(count) = page.null_count {
                            known += 1;
                            known_rows += u64::from(page.num_values());
                            known_nulls += count;
                        }
                    }
                }
            }
            eprintln!(
                "PAGE_COUNT_METADATA column={name} pages={pages} known={known} rows={rows} known_rows={known_rows} known_nulls={known_nulls}"
            );
        }
    }
}
