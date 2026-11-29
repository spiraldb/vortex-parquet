// SPDX-License-Identifier: Apache-2.0

//! Parquet hybrid codes stay encoded until an operation actually needs their values.

use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::Result as FmtResult;
use std::hash::Hash;
use std::hash::Hasher;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use parquet::encodings::rle::RleDecoder;
use vortex::array::AnyColumnar;
use vortex::array::Array;
use vortex::array::ArrayEq;
use vortex::array::ArrayHash;
use vortex::array::ArrayId;
use vortex::array::ArrayParts;
use vortex::array::ArrayRef;
use vortex::array::ArraySlots;
use vortex::array::ArrayView;
use vortex::array::Canonical;
use vortex::array::EqMode;
use vortex::array::ExecutionCtx;
use vortex::array::ExecutionResult;
use vortex::array::IntoArray;
use vortex::array::VTable;
use vortex::array::arrays::Bool;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::Dict;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::Filter;
use vortex::array::arrays::MaskedArray;
use vortex::array::arrays::PiecewiseSequenceArray;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::RunEnd;
use vortex::array::arrays::Slice;
use vortex::array::arrays::bool::BoolArrayExt;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::dict::TakeExecute;
use vortex::array::arrays::dict::TakeExecuteAdaptor;
use vortex::array::arrays::dict::TakeReduce;
use vortex::array::arrays::dict::TakeReduceAdaptor;
use vortex::array::arrays::filter::FilterExecuteAdaptor;
use vortex::array::arrays::filter::FilterKernel;
use vortex::array::arrays::filter::FilterReduce;
use vortex::array::arrays::filter::FilterReduceAdaptor;
use vortex::array::arrays::slice::SliceExecuteAdaptor;
use vortex::array::arrays::slice::SliceKernel;
use vortex::array::arrays::slice::SliceReduce;
use vortex::array::arrays::slice::SliceReduceAdaptor;
use vortex::array::buffer::BufferHandle;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::child_to_validity;
use vortex::array::match_each_integer_ptype;
use vortex::array::match_each_unsigned_integer_ptype;
use vortex::array::optimizer::kernels::ArrayKernelsExt;
use vortex::array::require_opt_child;
use vortex::array::require_validity;
use vortex::array::validity::Validity;
use vortex::array::validity_to_child;
use vortex::array::vtable::OperationsVTable;
use vortex::array::vtable::ValidityVTable;
use vortex::array::vtable::with_empty_buffers;
use vortex::buffer::BitBuffer;
use vortex::buffer::BitBufferMut;
use vortex::buffer::BitChunkIterator;
use vortex::buffer::Buffer;
use vortex::buffer::BufferMut;
use vortex::buffer::filter::append_filtered;
use vortex::dtype::DType;
use vortex::dtype::NativePType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::error::vortex_panic;
use vortex::mask::Mask;
use vortex::scalar::NumericOperator;
use vortex::scalar::Scalar;
use vortex::scalar_fn::ScalarFnVTable;
use vortex::scalar_fn::builtin::cast::Cast;
use vortex::scalar_fn::builtin::cast::CastExecuteAdaptor;
use vortex::scalar_fn::builtin::cast::CastKernel;
use vortex::scalar_fn::builtin::cast::CastReduce;
use vortex::scalar_fn::builtin::cast::CastReduceAdaptor;
use vortex::scalar_fn::builtin::fill_null::FillNull;
use vortex::scalar_fn::builtin::fill_null::FillNullExecuteAdaptor;
use vortex::scalar_fn::builtin::fill_null::FillNullKernel;
use vortex::scalar_fn::builtin::fill_null::FillNullReduce;
use vortex::scalar_fn::builtin::fill_null::FillNullReduceAdaptor;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::session::VortexSession;
use vortex::session::registry::CachedId;

mod prepare;
mod presence;
mod summary;

pub(super) use presence::Presence;

#[cfg(test)]
pub(in crate::pages) fn shares_presence(array: &ArrayRef, presence: &Arc<Presence>) -> bool {
    array
        .as_opt::<HybridCodes>()
        .and_then(|codes| codes.data().source.valid.as_ref())
        .is_some_and(|source| Arc::ptr_eq(source, presence))
}

use super::hybrid_codes::Run;
use super::hybrid_codes::RunParser;
use super::hybrid_codes::parse_runs;
use super::hybrid_codes::unpack_block;

#[derive(Debug)]
struct Source {
    bytes: Bytes,
    width: u8,
    len: usize,
    dictionary_len: usize,
    valid: Option<Arc<Presence>>,
    index: OnceLock<Option<Index>>,
    null_runs: OnceLock<usize>,
    #[cfg(test)]
    canonical_rows: AtomicU64,
}
#[derive(Debug)]
struct Index {
    runs: Vec<Run>,
    ends: Vec<usize>,
    logical_ends: OnceLock<Vec<usize>>,
}
impl Index {
    fn range_work(&self, range: Range<usize>) -> usize {
        if range.is_empty() {
            return 0;
        }
        let mut run = self.ends.partition_point(|&end| end <= range.start);
        let mut work = 0usize;
        while run < self.runs.len() {
            let start = if run == 0 { 0 } else { self.ends[run - 1] };
            if start >= range.end {
                break;
            }
            let a = range.start.max(start) - start;
            let b = range.end.min(self.ends[run]) - start;
            work = work.saturating_add(match self.runs[run] {
                Run::Repeated { .. } => 1,
                Run::Packed { .. } => (b - 1) / 32 - a / 32 + 1,
            });
            run += 1;
        }
        work
    }
    fn selected_work(&self, positions: &[(usize, usize)]) -> usize {
        let mut run = 0;
        let mut previous = None;
        let mut work = 0;
        for &(rank, _) in positions {
            while self.ends[run] <= rank {
                run += 1;
            }
            let start = if run == 0 { 0 } else { self.ends[run - 1] };
            let block = match self.runs[run] {
                Run::Repeated { .. } => 0,
                Run::Packed { .. } => (rank - start) / 32,
            };
            let key = (run, block);
            if previous != Some(key) {
                work += 1;
                previous = Some(key);
            }
        }
        work
    }
}
impl Source {
    fn index(&self) -> Option<&Index> {
        self.index
            .get_or_init(|| {
                let runs = parse_runs(&self.bytes, usize::from(self.width), self.present())?;
                let mut total = 0;
                let ends = runs
                    .iter()
                    .map(|run| {
                        total += run_len(run);
                        total
                    })
                    .collect();
                Some(Index {
                    runs,
                    ends,
                    logical_ends: OnceLock::new(),
                })
            })
            .as_ref()
    }
    fn null_runs(&self) -> usize {
        *self.null_runs.get_or_init(|| {
            let Some(bits) = &self.valid else {
                return 0;
            };
            let mut previous = 0;
            let mut count = 0;
            for (start, end) in bits.slices(0..self.len) {
                count += usize::from(start > previous);
                previous = end;
            }
            count + usize::from(previous < bits.len())
        })
    }
    fn logical_ends<'a>(&self, index: &'a Index) -> &'a [usize] {
        let Some(valid) = &self.valid else {
            return &index.ends;
        };
        index.logical_ends.get_or_init(|| {
            let mut spans = valid.slices(0..self.len);
            let mut span = spans.next().unwrap_or((0, 0));
            let mut rank = 0;
            let mut ends: Vec<_> = index
                .ends
                .iter()
                .map(|&end| {
                    while end > rank + span.1 - span.0 {
                        rank += span.1 - span.0;
                        span = spans.next().unwrap_or((self.len, self.len));
                    }
                    span.0 + end - rank
                })
                .collect();
            if let Some(last) = ends.last_mut() {
                *last = self.len;
            }
            ends
        })
    }
    fn present(&self) -> usize {
        self.valid
            .as_ref()
            .map_or(self.len, |valid| valid.present())
    }
    fn rank(&self, row: usize) -> usize {
        self.valid.as_ref().map_or(row, |valid| valid.rank(row))
    }
}
fn run_len(run: &Run) -> usize {
    match run {
        Run::Repeated { count, .. } | Run::Packed { count, .. } => *count,
    }
}

#[derive(Clone, Debug)]
enum Rows {
    Range(Range<usize>),
    Mask { range: Range<usize>, mask: Mask },
    Indices(ArrayRef),
}
impl Rows {
    fn array(&self) -> VortexResult<ArrayRef> {
        let (ranges, len): (Vec<_>, usize) = match self {
            Self::Range(range) => (vec![range.clone()], range.len()),
            Self::Mask { range, mask } => (
                mask.to_bit_buffer()
                    .set_slices()
                    .map(|(a, b)| range.start + a..range.start + b)
                    .collect(),
                mask.true_count(),
            ),
            Self::Indices(array) => return Ok(array.clone()),
        };
        let starts = PrimitiveArray::new(
            Buffer::from(ranges.iter().map(|r| r.start as u64).collect::<Vec<_>>()),
            Validity::NonNullable,
        )
        .into_array();
        let lengths = PrimitiveArray::new(
            Buffer::from(ranges.iter().map(|r| r.len() as u64).collect::<Vec<_>>()),
            Validity::NonNullable,
        )
        .into_array();
        Ok(PiecewiseSequenceArray::try_new(
            starts,
            lengths,
            ConstantArray::new(1u64, ranges.len()).into_array(),
            len,
        )?
        .into_array())
    }
}

#[derive(Clone, Debug)]
struct CodeState {
    identity: u64,
    source: Arc<Source>,
    rows: Rows,
    validity: Validity,
    fill: Option<u64>,
}
// Logical metadata is independent of the arrays the scheduler may replace.
#[derive(Clone, Debug)]
enum RowSelection {
    Range(Range<usize>),
    Mask { range: Range<usize>, mask: Mask },
    Indices,
}
#[derive(Clone, Debug)]
pub(super) struct CodeData {
    identity: u64,
    source: Arc<Source>,
    rows: RowSelection,
    fill: Option<u64>,
}
const INDICES: usize = 0;
const VALIDITY: usize = 1;
const INDEX_VALIDITY: usize = 2;

fn state(a: ArrayView<'_, HybridCodes>) -> CodeState {
    let data = a.data();
    CodeState {
        identity: data.identity,
        source: Arc::clone(&data.source),
        rows: match &data.rows {
            RowSelection::Range(range) => Rows::Range(range.clone()),
            RowSelection::Mask { range, mask } => Rows::Mask {
                range: range.clone(),
                mask: mask.clone(),
            },
            RowSelection::Indices => Rows::Indices(
                a.slots()[INDICES]
                    .as_ref()
                    .vortex_expect("indexed view has indices")
                    .clone(),
            ),
        },
        validity: child_to_validity(a.slots()[VALIDITY].as_ref(), a.dtype().nullability()),
        fill: data.fill,
    }
}

fn ready_mask(validity: &Validity, len: usize) -> Mask {
    match validity {
        Validity::NonNullable | Validity::AllValid => Mask::AllTrue(len),
        Validity::AllInvalid => Mask::AllFalse(len),
        Validity::Array(array) => {
            if let Some(scalar) = array.as_constant() {
                if scalar.as_bool().value() == Some(true) {
                    Mask::AllTrue(len)
                } else {
                    Mask::AllFalse(len)
                }
            } else {
                Mask::from(array.as_::<Bool>().to_bit_buffer())
            }
        }
    }
}

impl Display for CodeData {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "{}-bit Parquet hybrid codes", self.source.width)
    }
}
impl ArrayHash for CodeData {
    fn array_hash<H: Hasher>(&self, h: &mut H, _: EqMode) {
        self.identity.hash(h);
    }
}
impl ArrayEq for CodeData {
    fn array_eq(&self, other: &Self, _: EqMode) -> bool {
        self.identity == other.identity
    }
}
fn identity() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
fn build(data: CodeState, dtype: DType, len: usize) -> VortexResult<ArrayRef> {
    let (rows, indices) = match data.rows {
        Rows::Range(range) => (RowSelection::Range(range), None),
        Rows::Mask { range, mask } => (RowSelection::Mask { range, mask }, None),
        Rows::Indices(indices) => (RowSelection::Indices, Some(indices)),
    };
    let index_validity = indices
        .as_ref()
        .map(|indices| indices.validity().map(|v| validity_to_child(&v, len)))
        .transpose()?
        .flatten();
    let slots = [
        indices,
        validity_to_child(&data.validity, len),
        index_validity,
    ]
    .into_iter()
    .collect::<ArraySlots>();
    Array::try_from_parts(ArrayParts::new(
        HybridCodes,
        dtype,
        len,
        CodeData {
            identity: data.identity,
            source: data.source,
            rows,
            fill: data.fill,
        },
        slots,
    ))
    .map(IntoArray::into_array)
}

#[cfg(test)]
pub(super) fn codes(
    bytes: Bytes,
    width: u8,
    len: usize,
    dictionary_len: usize,
    valid: Option<Vec<bool>>,
    nullable: bool,
) -> VortexResult<ArrayRef> {
    codes_with_presence(
        bytes,
        width,
        len,
        dictionary_len,
        valid.map(|v| Arc::new(Presence::bitmap(BitBuffer::from(v)))),
        nullable,
    )
}

pub(super) fn codes_with_presence(
    bytes: Bytes,
    width: u8,
    len: usize,
    dictionary_len: usize,
    valid: Option<Arc<Presence>>,
    nullable: bool,
) -> VortexResult<ArrayRef> {
    vortex_ensure!(width <= 32, "invalid Parquet dictionary bit width");
    vortex_ensure!(
        valid.as_ref().is_none_or(|v| v.len() == len),
        "dictionary validity length mismatch"
    );
    // Construction retains encoded levels. Counting/rank metadata is deferred until
    // an operation actually needs to address the sparse nonnull code stream.
    let validity = valid.as_ref().map_or_else(
        || Validity::from(Nullability::from(nullable)),
        |v| v.validity(),
    );
    let ptype = if width <= 8 {
        PType::U8
    } else if width <= 16 {
        PType::U16
    } else {
        PType::U32
    };
    build(
        CodeState {
            identity: identity(),
            source: Arc::new(Source {
                bytes,
                width,
                len,
                dictionary_len,
                valid,
                index: OnceLock::new(),
                null_runs: OnceLock::new(),
                #[cfg(test)]
                canonical_rows: AtomicU64::new(0),
            }),
            rows: Rows::Range(0..len),
            validity,
            fill: None,
        },
        DType::Primitive(ptype, Nullability::from(nullable)),
        len,
    )
}

#[derive(Clone, Debug)]
pub(super) struct HybridCodes;
impl VTable for HybridCodes {
    type TypedArrayData = CodeData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.parquet.hybrid-codes");
        *ID
    }
    fn validate(
        &self,
        data: &CodeData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            slots.len() == 3 && dtype.is_unsigned_int(),
            "hybrid codes require unsigned integer dtype"
        );
        vortex_ensure!(
            dtype.as_ptype().bit_width() >= usize::from(data.source.width),
            "cast would truncate encoded codes"
        );
        vortex_ensure!(
            slots[INDICES].is_some() == matches!(data.rows, RowSelection::Indices)
                && slots[INDICES].as_ref().is_none_or(|a| {
                    a.len() == len && matches!(a.dtype(), DType::Primitive(p, _) if p.is_int())
                }),
            "indexed view requires matching indices"
        );
        for slot in [VALIDITY, INDEX_VALIDITY] {
            vortex_ensure!(
                slots[slot].as_ref().is_none_or(
                    |a| a.len() == len && *a.dtype() == DType::Bool(Nullability::NonNullable)
                ),
                "hybrid validity slot mismatch"
            );
        }
        Ok(())
    }
    fn nbuffers(_: ArrayView<'_, Self>) -> usize {
        0
    }
    fn buffer(_: ArrayView<'_, Self>, _: usize) -> BufferHandle {
        vortex_panic!("hybrid source buffers are immutable")
    }
    fn buffer_name(_: ArrayView<'_, Self>, _: usize) -> Option<String> {
        None
    }
    fn with_buffers(
        &self,
        a: ArrayView<'_, Self>,
        b: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, a, b)
    }
    fn slot_name(_: ArrayView<'_, Self>, index: usize) -> String {
        match index {
            INDICES => "indices",
            VALIDITY => "validity",
            INDEX_VALIDITY => "index_validity",
            _ => vortex_panic!("invalid hybrid slot"),
        }
        .to_owned()
    }
    fn execute(a: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        if a.is_empty() {
            return Ok(ExecutionResult::done(Canonical::empty(a.dtype())));
        }
        require_validity!(a, VALIDITY);
        let data = state(a.as_view());
        let output_valid = ready_mask(&data.validity, a.len());
        if output_valid.all_false() {
            return Ok(ExecutionResult::done(ConstantArray::new(
                Scalar::null(a.dtype().as_nullable()),
                a.len(),
            )));
        }
        require_opt_child!(a, a.slots()[INDICES].as_ref(), INDICES => Primitive);
        require_validity!(a, INDEX_VALIDITY);
        let data = state(a.as_view());
        let result = if let Rows::Indices(rows) = &data.rows {
            #[cfg(test)]
            data.source
                .canonical_rows
                .fetch_add(a.len() as u64, Ordering::Relaxed);
            let validity = child_to_validity(
                a.slots()[INDEX_VALIDITY].as_ref(),
                rows.dtype().nullability(),
            );
            let valid = ready_mask(&validity, a.len());
            let indices = rows.as_::<Primitive>();
            let indices = PrimitiveArray::from_buffer_handle(
                indices.buffer_handle().clone(),
                indices.ptype(),
                Validity::from_mask(valid.clone(), rows.dtype().nullability()),
            );
            data.take_canonical(&indices, a.len(), a.dtype(), &valid, &output_valid, ctx)?
        } else {
            data.flat_codes(a.len(), a.dtype(), ctx)?
        };
        Ok(ExecutionResult::done(result))
    }
}
impl ValidityVTable<HybridCodes> for HybridCodes {
    fn validity(a: ArrayView<'_, Self>) -> VortexResult<Validity> {
        Ok(state(a).validity)
    }
}
impl OperationsVTable<HybridCodes> for HybridCodes {
    type ProbeState = ();
    fn scalar_at(
        a: ArrayView<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = select_slice(a, index..index + 1)?;
        array
            .execute::<Canonical>(ctx)?
            .into_array()
            .execute_scalar(0, ctx)
    }
}

#[derive(Default, Debug)]
struct Work {
    #[cfg(test)]
    blocks: usize,
    #[cfg(test)]
    packed_codes: usize,
    #[cfg(test)]
    repeated_spans: usize,
}
enum Values<'a> {
    Repeat(Option<u64>, usize),
    Packed(&'a [u32]),
}
struct MaskRank<'a> {
    words: BitChunkIterator<'a>,
    remainder: u64,
    word_index: usize,
    word: u64,
    before: usize,
}
impl<'a> MaskRank<'a> {
    fn new(bits: &'a BitBuffer) -> Self {
        let chunks = bits.chunks();
        let remainder = chunks.remainder_bits();
        let mut words = chunks.iter();
        let word = words.next().unwrap_or(remainder);
        Self {
            words,
            remainder,
            word_index: 0,
            word,
            before: 0,
        }
    }
    // All callers walk disjoint source runs in increasing order.
    fn rank(&mut self, row: usize) -> usize {
        assert!(row / 64 >= self.word_index);
        while self.word_index < row / 64 {
            self.before += self.word.count_ones() as usize;
            self.word_index += 1;
            self.word = self.words.next().unwrap_or(self.remainder);
        }
        self.before + (self.word & ((1u64 << (row % 64)) - 1)).count_ones() as usize
    }
    fn count(&mut self, range: Range<usize>) -> usize {
        let start = self.rank(range.start);
        self.rank(range.end) - start
    }
}
struct TakePositions {
    selected: Vec<(usize, usize)>,
    fill_rows: Vec<usize>,
}

// The selected logical interval is recoverable from the existing logical ends and current view.
// Repeated spans need only their output count; avoid retaining a Range in every plan entry.
#[derive(Clone, Copy)]
struct SelectedRun {
    index: usize,
    count: usize,
}

struct Reader<'a> {
    source: &'a Source,
    cached: (usize, usize),
    run_hint: usize,
    block: [u32; 32],
    legacy: Option<RleDecoder>,
    stream: RunParser<'a>,
    current: Option<(Run, Range<usize>, usize)>,
    stream_end: usize,
    stream_id: usize,
    position: usize,
    work: Work,
}
impl<'a> Reader<'a> {
    fn new(source: &'a Source) -> VortexResult<Self> {
        // Ordered range decoding does not need a whole-source random-access index.
        // Reuse an index prepared by run planning, otherwise stream the requested ranks.
        let legacy = if matches!(source.index.get(), Some(None)) {
            let mut d = RleDecoder::new(source.width);
            d.set_data(source.bytes.clone())
                .map_err(|e| vortex_err!("{e}"))?;
            Some(d)
        } else {
            None
        };
        Ok(Self {
            source,
            cached: (usize::MAX, usize::MAX),
            run_hint: 0,
            block: [0; 32],
            legacy,
            stream: RunParser::new(&source.bytes, usize::from(source.width), source.present()),
            current: None,
            stream_end: 0,
            stream_id: 0,
            position: 0,
            work: Work::default(),
        })
    }
    fn visit(
        &mut self,
        range: Range<usize>,
        mut f: impl FnMut(Values<'_>) -> VortexResult<()>,
    ) -> VortexResult<()> {
        if range.is_empty() {
            return Ok(());
        }
        if let Some(decoder) = &mut self.legacy {
            vortex_ensure!(
                range.start >= self.position,
                "legacy ranges must be ordered"
            );
            let n = range.start - self.position;
            vortex_ensure!(
                decoder.skip(n).map_err(|e| vortex_err!("{e}"))? == n,
                "truncated codes"
            );
            let mut remaining = range.len();
            while remaining > 0 {
                let n = remaining.min(32);
                vortex_ensure!(
                    decoder
                        .get_batch(&mut self.block[..n])
                        .map_err(|e| vortex_err!("{e}"))?
                        == n,
                    "truncated codes"
                );
                #[cfg(test)]
                {
                    self.work.blocks += 1;
                    self.work.packed_codes += n;
                }
                f(Values::Packed(&self.block[..n]))?;
                remaining -= n;
            }
            self.position = range.end;
            return Ok(());
        }
        let Some(index) = self.source.index.get().and_then(Option::as_ref) else {
            return self.visit_stream(range, f);
        };
        let mut row = range.start;
        let mut run = self.run_hint;
        if run >= index.ends.len()
            || row >= index.ends[run]
            || (run != 0 && row < index.ends[run - 1])
        {
            run = index.ends.partition_point(|end| *end <= row);
        }
        while row < range.end {
            self.run_hint = run;
            let base = if run == 0 { 0 } else { index.ends[run - 1] };
            let end = range.end.min(index.ends[run]);
            self.emit_run(run, &index.runs[run], base, row..end, &mut f)?;
            row = end;
            run += 1;
        }
        Ok(())
    }

    fn visit_stream(
        &mut self,
        range: Range<usize>,
        mut f: impl FnMut(Values<'_>) -> VortexResult<()>,
    ) -> VortexResult<()> {
        let mut row = range.start;
        while row < range.end {
            while self.current.as_ref().is_none_or(|(_, r, _)| row >= r.end) {
                let Some(run) = self.stream.next() else {
                    // Keep the legacy short-padding acceptance, restarting its cursor at the
                    // still-unwritten suffix rather than replaying any prior output.
                    let mut decoder = RleDecoder::new(self.source.width);
                    decoder
                        .set_data(self.source.bytes.clone())
                        .map_err(|e| vortex_err!("{e}"))?;
                    self.legacy = Some(decoder);
                    self.position = 0;
                    return self.visit(row..range.end, f);
                };
                let end = self.stream_end + run_len(&run);
                self.current = Some((run, self.stream_end..end, self.stream_id));
                self.stream_end = end;
                self.stream_id += 1;
            }
            let (run, source_range, id) =
                self.current.as_ref().vortex_expect("current run").clone();
            vortex_ensure!(
                row >= source_range.start,
                "streaming ranges must be ordered"
            );
            let end = range.end.min(source_range.end);
            self.emit_run(id, &run, source_range.start, row..end, &mut f)?;
            row = end;
        }
        Ok(())
    }

    fn emit_run(
        &mut self,
        run: usize,
        encoded: &Run,
        base: usize,
        range: Range<usize>,
        mut f: impl FnMut(Values<'_>) -> VortexResult<()>,
    ) -> VortexResult<()> {
        let mut row = range.start;
        let end = range.end;
        match encoded {
            Run::Repeated { value, .. } => {
                #[cfg(test)]
                {
                    self.work.repeated_spans += 1;
                }
                f(Values::Repeat(Some(u64::from(*value)), end - row))?;
            }
            Run::Packed {
                range: bytes,
                count,
            } => {
                while row < end {
                    let block = (row - base) / 32 * 32;
                    let n = (count - block).min(32);
                    if self.cached != (run, block) {
                        let offset = bytes.start + (block / 8) * usize::from(self.source.width);
                        let size = (n * usize::from(self.source.width)).div_ceil(8);
                        let mut padded = [0; 128];
                        let input = if n == 32 {
                            &self.source.bytes[offset..offset + size]
                        } else {
                            padded[..size]
                                .copy_from_slice(&self.source.bytes[offset..offset + size]);
                            &padded
                        };
                        // SAFETY: MaybeUninit<u32> has u32's layout. The exclusive
                        // borrow is preserved, and writing any u32 leaves this already
                        // initialized buffer valid even if decoding unwinds.
                        let output =
                            unsafe { &mut *(&raw mut self.block).cast::<[MaybeUninit<u32>; 32]>() };
                        unpack_block(input, output, usize::from(self.source.width));
                        self.cached = (run, block);
                        #[cfg(test)]
                        {
                            self.work.blocks += 1;
                            self.work.packed_codes += n;
                        }
                    }
                    let stop = end.min(base + block + n);
                    f(Values::Packed(
                        &self.block[row - base - block..stop - base - block],
                    ))?;
                    row = stop;
                }
            }
        }
        Ok(())
    }
}

impl CodeState {
    fn ranges(&self, mut visit: impl FnMut(Range<usize>) -> VortexResult<()>) -> VortexResult<()> {
        match &self.rows {
            Rows::Range(range) => visit(range.clone()),
            Rows::Mask { range, mask } => {
                for (a, b) in mask.to_bit_buffer().set_slices() {
                    visit(range.start + a..range.start + b)?;
                }
                Ok(())
            }
            Rows::Indices(_) => unreachable!("indexed rows use the take path"),
        }
    }
    fn visit(&self, mut f: impl FnMut(Values<'_>) -> VortexResult<()>) -> VortexResult<Work> {
        let mut reader = Reader::new(&self.source)?;
        self.ranges(|range| {
            if let Some(valid) = &self.source.valid {
                let mut rank = self.source.rank(range.start);
                let mut row = 0;
                for (start, end) in valid.slices(range.clone()) {
                    let local_start = start - range.start;
                    let local_end = end - range.start;
                    if local_start > row {
                        f(Values::Repeat(self.fill, local_start - row))?;
                    }
                    reader.visit(rank..rank + local_end - local_start, &mut f)?;
                    rank += local_end - local_start;
                    row = local_end;
                }
                if row < range.len() {
                    f(Values::Repeat(self.fill, range.len() - row))?;
                }
            } else {
                reader.visit(range, &mut f)?;
            }
            Ok(())
        })?;
        Ok(reader.work)
    }
    fn run_selection(
        &self,
        run: Range<usize>,
        ranks: Option<&mut MaskRank<'_>>,
    ) -> Option<(Range<usize>, usize)> {
        let (range, mask) = match &self.rows {
            Rows::Range(range) => (range, None),
            Rows::Mask { range, mask } => (range, Some(mask)),
            Rows::Indices(_) => return None,
        };
        let selected = run.start.max(range.start)..run.end.min(range.end);
        if selected.is_empty() {
            return None;
        }
        let count = if let Some(mask) = mask {
            if mask.all_true() {
                selected.len()
            } else if mask.all_false() {
                0
            } else {
                ranks?.count(selected.start - range.start..selected.end - range.start)
            }
        } else {
            selected.len()
        };
        (count != 0).then_some((selected, count))
    }

    #[allow(clippy::cast_possible_truncation)]
    fn run_end_codes(&self, len: usize, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if len == 0 || matches!(self.rows, Rows::Indices(_)) {
            return Ok(None);
        }
        let Some(index) = self.source.index() else {
            return Ok(None);
        };
        if !index
            .runs
            .iter()
            .any(|run| matches!(run, Run::Repeated { count, .. } if *count > 1))
        {
            return Ok(None);
        }
        let logical_ends = self.source.logical_ends(index);
        let rank_bits = match &self.rows {
            Rows::Mask { mask, .. } if !mask.all_true() && !mask.all_false() => {
                Some(mask.to_bit_buffer())
            }
            _ => None,
        };
        let mut ranks = rank_bits.as_ref().map(MaskRank::new);
        let mut entries = self.source.null_runs().saturating_mul(2);
        let mut start = 0;
        for (run, &end) in index.runs.iter().zip(logical_ends) {
            if let Some((_, count)) = self.run_selection(start..end, ranks.as_mut()) {
                entries = entries.saturating_add(if matches!(run, Run::Repeated { .. }) {
                    1
                } else {
                    count
                });
            }
            start = end;
        }
        let end_width = if u32::try_from(len).is_ok() { 4 } else { 8 };
        // This is a conservative final-buffer estimate. NULL spans can split original code
        // runs, while selection may remove/merge them. No packed payload is read to choose.
        if entries.saturating_mul(
            end_width + dtype.as_ptype().byte_width() + usize::from(dtype.is_nullable()),
        ) >= len.saturating_mul(dtype.as_ptype().byte_width())
        {
            return Ok(None);
        }
        if end_width == 4 {
            self.build_run_codes::<u32>(len, dtype, entries).map(Some)
        } else {
            self.build_run_codes::<u64>(len, dtype, entries).map(Some)
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn build_run_codes<E>(
        &self,
        len: usize,
        dtype: &DType,
        capacity: usize,
    ) -> VortexResult<ArrayRef>
    where
        E: NativePType + TryFrom<usize>,
    {
        match_each_unsigned_integer_ptype!(dtype.as_ptype(), |P| {
            let mut ends = Vec::<E>::with_capacity(capacity);
            let mut values = Vec::<P>::with_capacity(capacity);
            let mut valid = BitBufferMut::empty();
            let mut has_null = false;
            let mut last = None;
            let mut output = 0usize;
            self.visit(|chunk| {
                match chunk {
                    Values::Repeat(value, count) => {
                        if count == 0 {
                            return Ok(());
                        }
                        output += count;
                        let end = E::try_from(output)
                            .ok()
                            .vortex_expect("run end fits selected integer width");
                        if last == Some(value) {
                            *ends.last_mut().vortex_expect("previous run exists") = end;
                        } else {
                            ends.push(end);
                            values.push(value.unwrap_or(0) as P);
                            valid.append(value.is_some());
                            has_null |= value.is_none();
                        }
                        last = Some(value);
                    }
                    Values::Packed(codes) => {
                        let first = output;
                        output += codes.len();
                        ends.extend((first + 1..=output).map(|end| {
                            E::try_from(end)
                                .ok()
                                .vortex_expect("run end fits selected integer width")
                        }));
                        values.extend(codes.iter().map(|code| *code as P));
                        valid.append_n(true, codes.len());
                        if let Some(code) = codes.last() {
                            last = Some(Some(u64::from(*code)));
                        }
                    }
                }
                Ok(())
            })?;
            vortex_ensure!(output == len, "code runs cover selected rows");
            let validity = if has_null {
                Validity::from(valid.freeze())
            } else {
                Validity::from(dtype.nullability())
            };
            vortex_ensure!(
                validity.nullability() == dtype.nullability(),
                "code run validity matches result dtype"
            );
            let ends = PrimitiveArray::new(Buffer::from(ends), Validity::NonNullable).into_array();
            let values = PrimitiveArray::new(Buffer::from(values), validity).into_array();
            // SAFETY: positive counts append increasing ends, coalescing changes only the last
            // end, packed ends advance once per value, lengths match, and final coverage is checked.
            Ok(unsafe { RunEnd::new_unchecked(ends, values, 0, len) }.into_array())
        })
    }

    // Boolean consumers can restore source NULL positions with a separate lazy overlay.
    // Keep each encoded RLE span whole here, rather than splitting it at every NULL hole.
    fn logical_run_codes(&self, len: usize, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if len == 0 || matches!(self.rows, Rows::Indices(_)) {
            return Ok(None);
        }
        let Some(index) = self.source.index() else {
            return Ok(None);
        };
        if !index
            .runs
            .iter()
            .any(|run| matches!(run, Run::Repeated { count, .. } if *count > 1))
        {
            return Ok(None);
        }
        let logical_ends = self.source.logical_ends(index);
        let rank_bits = match &self.rows {
            Rows::Mask { mask, .. } if !mask.all_true() && !mask.all_false() => {
                Some(mask.to_bit_buffer())
            }
            _ => None,
        };
        let mut ranks = rank_bits.as_ref().map(MaskRank::new);
        let mut plan = Vec::new();
        let mut entries = 0usize;
        let mut start = 0;
        let end_width = if u32::try_from(len).is_ok() { 4 } else { 8 };
        let budget = len.saturating_mul(dtype.as_ptype().byte_width());
        for (run_index, (run, &end)) in index.runs.iter().zip(logical_ends).enumerate() {
            if let Some((_, count)) = self.run_selection(start..end, ranks.as_mut()) {
                entries = entries.saturating_add(if matches!(run, Run::Repeated { .. }) {
                    1
                } else {
                    count
                });
                if entries.saturating_mul(end_width + dtype.as_ptype().byte_width()) >= budget {
                    return Ok(None);
                }
                plan.push(SelectedRun { index: run_index, count });
            }
            start = end;
        }
        if entries.saturating_mul(end_width + dtype.as_ptype().byte_width())
            >= len.saturating_mul(dtype.as_ptype().byte_width())
        {
            return Ok(None);
        }
        if end_width == 4 {
            self.build_logical_runs::<u32>(index, logical_ends, &plan, entries, len, dtype)
                .map(Some)
        } else {
            self.build_logical_runs::<u64>(index, logical_ends, &plan, entries, len, dtype)
                .map(Some)
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn build_logical_runs<E>(
        &self,
        index: &Index,
        logical_ends: &[usize],
        plan: &[SelectedRun],
        capacity: usize,
        len: usize,
        dtype: &DType,
    ) -> VortexResult<ArrayRef>
    where
        E: NativePType + TryFrom<usize>,
    {
        match_each_unsigned_integer_ptype!(dtype.as_ptype(), |P| {
            let mut ends = Vec::<E>::with_capacity(capacity);
            let mut values = Vec::<P>::with_capacity(capacity);
            let mut output = 0usize;
            for &SelectedRun { index: run_index, count } in plan {
                match &index.runs[run_index] {
                    Run::Repeated { value, .. } => {
                        output += count;
                        ends.push(
                            E::try_from(output)
                                .ok()
                                .vortex_expect("selected run end fits width"),
                        );
                        values.push(*value as P);
                    }
                    Run::Packed { .. } => {
                        let current = match &self.rows {
                            Rows::Range(range) | Rows::Mask { range, .. } => range,
                            Rows::Indices(_) => unreachable!(),
                        };
                        let start = if run_index == 0 { 0 } else { logical_ends[run_index - 1] };
                        let range = start.max(current.start)..logical_ends[run_index].min(current.end);
                        let mut view = self.clone();
                        view.rows = match &self.rows {
                            Rows::Range(_) => Rows::Range(range),
                            Rows::Mask {
                                range: source,
                                mask,
                            } => Rows::Mask {
                                range: range.clone(),
                                mask: mask
                                    .slice(range.start - source.start..range.end - source.start),
                            },
                            Rows::Indices(_) => unreachable!(),
                        };
                        // These NULL placeholders are not observed: the Boolean overlay restores
                        // the source presence domain after lookup into the already-ready table.
                        view.fill = Some(0);
                        view.visit(|chunk| {
                            match chunk {
                                Values::Repeat(value, count) => {
                                    if count != 0 {
                                        output += count;
                                        ends.push(
                                            E::try_from(output)
                                                .ok()
                                                .vortex_expect("selected run end fits width"),
                                        );
                                        values.push(value.unwrap_or(0) as P);
                                    }
                                }
                                Values::Packed(chunk) => {
                                    let first = output;
                                    output += chunk.len();
                                    ends.extend((first + 1..=output).map(|end| {
                                        E::try_from(end)
                                            .ok()
                                            .vortex_expect("selected run end fits width")
                                    }));
                                    values.extend(chunk.iter().map(|&value| value as P));
                                }
                            }
                            Ok(())
                        })?;
                    }
                }
            }
            vortex_ensure!(output == len, "logical code runs cover the selected rows");
            let ends = PrimitiveArray::new(Buffer::from(ends), Validity::NonNullable).into_array();
            let values =
                PrimitiveArray::new(Buffer::from(values), Validity::NonNullable).into_array();
            // SAFETY: every nonempty selected span appends positive output coverage; ends are
            // strictly increasing, values have matching length, and final coverage equals len.
            Ok(unsafe { RunEnd::new_unchecked(ends, values, 0, len) }.into_array())
        })
    }

    fn selected_source_validity(&self) -> VortexResult<Validity> {
        let Some(valid) = &self.source.valid else {
            return Ok(Validity::NonNullable);
        };
        match &self.rows {
            Rows::Range(range) => valid.slice_validity(range.clone()),
            Rows::Mask { range, mask } => valid.slice_validity(range.clone())?.filter(mask),
            Rows::Indices(_) => unreachable!("indexed selections restore their own validity"),
        }
    }

    // FillNull(D) addresses the extra F(NULL) entry after the original D dictionary
    // results. If those original results are uniform, only source presence matters.
    // This uses the encoded domain metadata, without reading or certifying codes.
    fn original_domain_constant(
        &self,
        table: ArrayView<'_, Bool>,
        bits: &BitBuffer,
        true_count: usize,
        len: usize,
    ) -> VortexResult<Option<(Option<bool>, Option<bool>)>> {
        let dictionary_len = self.source.dictionary_len;
        if dictionary_len == 0
            || dictionary_len >= len
            || matches!(self.rows, Rows::Indices(_))
            || table.len().checked_sub(1) != Some(dictionary_len)
            || self.fill.and_then(|code| usize::try_from(code).ok()) != Some(dictionary_len)
        {
            return Ok(None);
        }
        let valid = ready_mask(&table.validity()?, table.len());
        let null_valid = valid.value(dictionary_len);
        let original_valid = valid.true_count() - usize::from(null_valid);
        let original = if original_valid == 0 {
            None
        } else if original_valid == dictionary_len {
            let original_true = true_count - usize::from(bits.value(dictionary_len));
            if original_true == 0 {
                Some(false)
            } else if original_true == dictionary_len {
                Some(true)
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };
        let missing = null_valid.then(|| bits.value(dictionary_len));
        Ok(Some((original, missing)))
    }

    #[allow(clippy::cast_possible_truncation)]
    fn flat_codes(
        &self,
        len: usize,
        dtype: &DType,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        #[cfg(test)]
        self.source
            .canonical_rows
            .fetch_add(len as u64, Ordering::Relaxed);
        if len == 0 {
            return Ok(Canonical::empty(dtype).into_array());
        }
        vortex_ensure!(
            !matches!(self.rows, Rows::Indices(_)),
            "indexed codes require prepared inputs"
        );
        match_each_unsigned_integer_ptype!(dtype.as_ptype(), |P| {
            let bulk = if let Rows::Mask { range, mask } = &self.rows {
                mask.first()
                    .zip(mask.last())
                    .filter(|(first, last)| last - first < mask.true_count().saturating_mul(2))
                    .map(|(first, last)| (range.clone(), mask, first, last + 1))
            } else {
                None
            };
            let (view, selection) = if let Some((range, mask, start, end)) = bulk {
                let mut view = self.clone();
                view.rows = Rows::Range(range.start + start..range.start + end);
                (view, Some(mask.slice(start..end)))
            } else {
                (self.clone(), None)
            };
            let capacity = selection.as_ref().map_or(len, Mask::len);
            let mut out = Vec::<P>::with_capacity(capacity);
            view.visit(|values| {
                match values {
                    Values::Repeat(value, n) => out.resize(out.len() + n, value.unwrap_or(0) as P),
                    Values::Packed(values) => out.extend(values.iter().map(|v| *v as P)),
                };
                Ok(())
            })?;
            let output = if let Some(mask) = selection {
                let mut selected = BufferMut::<P>::with_capacity(len);
                if let Some(values) = mask.values() {
                    append_filtered(&out, values.selection(), &mut selected);
                } else if mask.all_true() {
                    selected.extend_from_slice(&out);
                }
                selected.freeze()
            } else {
                Buffer::from(out)
            };
            Ok(PrimitiveArray::new(output, self.validity.clone()).into_array())
        })
    }
    fn take_positions<I: Copy>(
        &self,
        rows: &[I],
        valid: &Mask,
        output_valid: &Mask,
    ) -> VortexResult<TakePositions>
    where
        usize: TryFrom<I>,
    {
        let mut selected = Vec::with_capacity(rows.len());
        let mut fill_rows = Vec::new();
        for (out, &value) in rows.iter().enumerate() {
            if !output_valid.value(out) {
                continue;
            }
            if !valid.value(out) {
                fill_rows.push(out);
                continue;
            }
            let row = source_row(value)?;
            vortex_ensure!(row < self.source.len, "take index out of bounds");
            let rank = if self.fill.is_some() {
                self.source
                    .valid
                    .as_ref()
                    .map_or(Some(row), |bits| bits.rank_if_present(row))
            } else {
                // Output validity already established presence for this unfilled row.
                Some(self.source.rank(row))
            };
            if let Some(rank) = rank {
                selected.push((rank, out));
            } else {
                fill_rows.push(out);
            }
        }
        Ok(TakePositions {
            selected,
            fill_rows,
        })
    }

    #[allow(clippy::cast_possible_truncation)]
    fn dense_take(
        &self,
        indices: &PrimitiveArray,
        dtype: &DType,
        valid: &Mask,
        unique: usize,
        positions: &[(usize, usize)],
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let bounds = match_each_integer_ptype!(indices.ptype(), |I| {
            index_bounds(indices.as_slice::<I>(), valid)?
        });
        let Some((first, last)) = bounds else {
            return Ok(None);
        };
        vortex_ensure!(last < self.source.len, "take index out of bounds");
        let span = first..last + 1;
        let mut dense = self.clone();
        dense.rows = Rows::Range(span.clone());
        // NULL positions are placeholders in this internal domain. Restore the already
        // prepared output validity once, after Take, instead of re-reading presence.
        dense.fill = Some(self.fill.unwrap_or(0));
        dense.validity = Validity::NonNullable;
        let bulk_packed = span.len() <= unique.saturating_mul(4);
        let span_dtype = dtype.as_nonnullable();
        let values = if let Some(base) = dense.run_end_codes(span.len(), &span_dtype)? {
            base
        } else if bulk_packed
            && self
                .source
                .index
                .get()
                .and_then(Option::as_ref)
                .is_none_or(|index| {
                    index.range_work(self.source.rank(first)..self.source.rank(last + 1))
                        <= index.selected_work(positions).saturating_mul(2)
                })
        {
            dense.flat_codes(span.len(), &span_dtype, ctx)?
        } else {
            return Ok(None);
        };
        let index_nullability = if valid.all_true() {
            indices.dtype().nullability()
        } else {
            Nullability::Nullable
        };
        let index_validity = Validity::from_mask(valid.clone(), index_nullability);
        let shifted = if first == 0 {
            PrimitiveArray::from_buffer_handle(
                indices.buffer_handle().clone(),
                indices.ptype(),
                index_validity,
            )
            .into_array()
        } else {
            match_each_integer_ptype!(indices.ptype(), |I| {
                let offset = first as I;
                let values = indices.as_slice::<I>();
                let shifted = if valid.all_true() {
                    values
                        .iter()
                        .map(|&value| value - offset)
                        .collect::<Vec<_>>()
                } else {
                    values
                        .iter()
                        .enumerate()
                        .map(|(row, &value)| if valid.value(row) { value - offset } else { 0 })
                        .collect()
                };
                PrimitiveArray::new(Buffer::from(shifted), index_validity).into_array()
            })
        };
        let selected = values
            .take(shifted)?
            .fill_null(Scalar::from(self.fill.unwrap_or(0)).cast(&span_dtype)?)?;
        if matches!(self.validity, Validity::NonNullable) {
            return Ok(Some(selected.cast(dtype.clone())?));
        }
        // The fill makes the child all-present. Keep the requested mask separately so
        // NULL indices introduced after a prior FillNull remain NULL.
        Ok(Some(
            MaskedArray::try_new(selected, self.validity.clone(), ctx)?.into_array(),
        ))
    }
    #[allow(clippy::cast_possible_truncation)]
    fn take_canonical(
        &self,
        rows: &PrimitiveArray,
        len: usize,
        dtype: &DType,
        row_valid: &Mask,
        output_valid: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let TakePositions {
            mut selected,
            fill_rows,
        } = match_each_integer_ptype!(rows.ptype(), |I| {
            self.take_positions(rows.as_slice::<I>(), row_valid, output_valid)?
        });
        if !selected.windows(2).all(|v| v[0].0 <= v[1].0) {
            selected.sort_unstable_by_key(|v| v.0);
        }
        let unique = usize::from(!selected.is_empty())
            + selected.windows(2).filter(|v| v[0].0 != v[1].0).count();
        let active = row_valid & output_valid;
        if let Some(array) = self.dense_take(rows, dtype, &active, unique, &selected, ctx)? {
            return Ok(array);
        }
        let bounds = selected
            .iter()
            .fold(None, |range: Option<(usize, usize)>, &(rank, _)| {
                Some(range.map_or((rank, rank), |(a, b)| (a.min(rank), b.max(rank))))
            });
        let bulk = bounds
            .filter(|(a, b)| b - a < unique.saturating_mul(4))
            .filter(|(a, b)| {
                self.source
                    .index
                    .get()
                    .and_then(Option::as_ref)
                    .is_none_or(|index| {
                        index.range_work(*a..b + 1)
                            <= index.selected_work(&selected).saturating_mul(2)
                    })
            });
        let mut reader = Reader::new(&self.source)?;
        match_each_unsigned_integer_ptype!(dtype.as_ptype(), |P| {
            let mut out = vec![0 as P; len];
            for row in &fill_rows {
                out[*row] = self.fill.unwrap_or(0) as P;
            }
            if let Some((start, end)) = bulk {
                let mut decoded = Vec::<P>::with_capacity(end - start + 1);
                reader.visit(start..end + 1, |values| {
                    match values {
                        Values::Repeat(value, n) => {
                            decoded.resize(decoded.len() + n, value.unwrap_or(0) as P)
                        }
                        Values::Packed(values) => decoded.extend(values.iter().map(|v| *v as P)),
                    };
                    Ok(())
                })?;
                for (rank, row) in &selected {
                    out[*row] = decoded[rank - start];
                }
                return Ok(
                    PrimitiveArray::new(Buffer::from(out), self.validity.clone()).into_array(),
                );
            }
            let mut previous = None;
            let mut code = 0;
            for (rank, row) in &selected {
                if previous != Some(*rank) {
                    reader.visit(*rank..rank + 1, |values| {
                        code = match values {
                            Values::Repeat(Some(v), _) => v,
                            Values::Packed(v) => u64::from(v[0]),
                            _ => 0,
                        };
                        Ok(())
                    })?;
                    previous = Some(*rank);
                }
                out[*row] = code as P;
            }
            Ok(PrimitiveArray::new(Buffer::from(out), self.validity.clone()).into_array())
        })
    }
}

fn source_row<I>(value: I) -> VortexResult<usize>
where
    usize: TryFrom<I>,
{
    usize::try_from(value).map_err(|_| vortex_err!("negative or oversized take index"))
}

fn index_bounds<I: Copy + Ord>(values: &[I], valid: &Mask) -> VortexResult<Option<(usize, usize)>>
where
    usize: TryFrom<I>,
{
    // Reduce copied values together so LLVM can vectorize both bounds in one pass.
    let (first, last) = if valid.all_true() {
        let Some((&first, rest)) = values.split_first() else {
            return Ok(None);
        };
        rest.iter()
            .copied()
            .fold((first, first), |(lo, hi), value| {
                (lo.min(value), hi.max(value))
            })
    } else {
        let mut present = values
            .iter()
            .enumerate()
            .filter(|(row, _)| valid.value(*row))
            .map(|(_, &value)| value);
        let Some(first) = present.next() else {
            return Ok(None);
        };
        present.fold((first, first), |(lo, hi), value| {
            (lo.min(value), hi.max(value))
        })
    };
    Ok(Some((source_row(first)?, source_row(last)?)))
}

fn changed(
    a: ArrayView<'_, HybridCodes>,
    mut data: CodeState,
    dtype: DType,
    len: usize,
) -> VortexResult<ArrayRef> {
    data.identity = identity();
    let _ = a;
    build(data, dtype, len)
}
fn select_filter(a: ArrayView<'_, HybridCodes>, mask: &Mask) -> VortexResult<ArrayRef> {
    let mut data = state(a);
    data.rows = match &data.rows {
        Rows::Range(range) => Rows::Mask {
            range: range.clone(),
            mask: mask.clone(),
        },
        Rows::Mask { range, mask: old } => Rows::Mask {
            range: range.clone(),
            mask: old.intersect_by_rank(mask),
        },
        Rows::Indices(rows) => Rows::Indices(rows.filter(mask.clone())?),
    };
    data.validity = if a.dtype().is_nullable()
        && data.fill.is_none()
        && !matches!(data.rows, Rows::Indices(_))
        && let Some(source) = &data.source.valid
    {
        // Code selection and source presence have the identical coordinate map. Share
        // the composed immutable mask instead of composing the same rank filter twice.
        source.selected_validity(data.rows.clone(), mask.true_count())?
    } else {
        data.validity.filter(mask)?
    };
    changed(a, data, a.dtype().clone(), mask.true_count())
}
fn select_slice(a: ArrayView<'_, HybridCodes>, range: Range<usize>) -> VortexResult<ArrayRef> {
    let mut data = state(a);
    data.validity = data.validity.slice(range.clone())?;
    data.rows = match &data.rows {
        Rows::Range(old) => Rows::Range(old.start + range.start..old.start + range.end),
        Rows::Mask { range: old, mask } => {
            let bits = mask.to_bit_buffer();
            let start = bits
                .select(range.start)
                .ok_or_else(|| vortex_err!("slice start out of bounds"))?;
            let end = bits
                .select(range.end - 1)
                .ok_or_else(|| vortex_err!("slice end out of bounds"))?
                + 1;
            Rows::Mask {
                range: old.start + start..old.start + end,
                mask: mask.slice(start..end),
            }
        }
        Rows::Indices(rows) => Rows::Indices(rows.slice(range.clone())?),
    };
    changed(a, data, a.dtype().clone(), range.len())
}
impl FilterReduce for HybridCodes {
    fn filter(a: ArrayView<'_, Self>, m: &Mask) -> VortexResult<Option<ArrayRef>> {
        select_filter(a, m).map(Some)
    }
}
impl FilterKernel for HybridCodes {
    fn filter(
        a: ArrayView<'_, Self>,
        m: &Mask,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        select_filter(a, m).map(Some)
    }
}
impl SliceReduce for HybridCodes {
    fn slice(a: ArrayView<'_, Self>, r: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        select_slice(a, r).map(Some)
    }
}
impl SliceKernel for HybridCodes {
    fn slice(
        a: ArrayView<'_, Self>,
        r: Range<usize>,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        select_slice(a, r).map(Some)
    }
}
impl TakeReduce for HybridCodes {
    fn take(a: ArrayView<'_, Self>, indices: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        if !indices.is::<Primitive>()
            || indices
                .validity()?
                .as_array()
                .is_some_and(|a| !a.is::<AnyColumnar>())
        {
            return Ok(None);
        }
        let mut data = state(a);
        data.validity = data.validity.take(indices)?;
        data.rows = Rows::Indices(match &data.rows {
            Rows::Range(range) => {
                if range.start == 0 {
                    indices.clone()
                } else {
                    let ptype = indices.dtype().as_ptype();
                    let bits = ptype.bit_width() - usize::from(!indices.dtype().is_unsigned_int());
                    let maximum = (range.end - 1) as u64;
                    let target = if bits == 64 || maximum < (1u64 << bits) {
                        ptype
                    } else {
                        PType::min_unsigned_ptype_for_value(maximum)
                    };
                    let dtype = DType::Primitive(target, indices.dtype().nullability());
                    let offset = Scalar::from(range.start as u64).cast(&dtype.as_nonnullable())?;
                    indices.cast(dtype)?.numeric(
                        ConstantArray::new(offset, indices.len()).into_array(),
                        NumericOperator::Add,
                    )?
                }
            }
            _ => data.rows.array()?.take(indices.clone())?,
        });
        let dtype = a.dtype().union_nullability(indices.dtype().nullability());
        changed(a, data, dtype, indices.len()).map(Some)
    }
}
impl TakeExecute for HybridCodes {
    fn take(
        a: ArrayView<'_, Self>,
        i: &ArrayRef,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !i.is::<Primitive>() {
            return Ok(None);
        }
        if i.validity()?
            .as_array()
            .is_some_and(|a| !a.is::<AnyColumnar>())
        {
            return prepare::take(i, a.array()).map(Some);
        }
        <Self as TakeReduce>::take(a, i)
    }
}
impl CastReduce for HybridCodes {
    fn cast(a: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !dtype.is_unsigned_int()
            || dtype.as_ptype().bit_width() < a.dtype().as_ptype().bit_width()
        {
            return Ok(None);
        }
        let mut data = state(a);
        let validity = if !dtype.is_nullable()
            && summary::cached_bound(&data.validity, a.len(), true) == Some(true)
        {
            Validity::NonNullable
        } else if let Some(validity) = data
            .validity
            .clone()
            .trivially_cast_nullability(dtype.nullability(), a.len())?
        {
            validity
        } else {
            return Ok(None);
        };
        data.validity = validity;
        changed(a, data, dtype.clone(), a.len()).map(Some)
    }
}
impl CastKernel for HybridCodes {
    fn cast(
        a: ArrayView<'_, Self>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !dtype.is_unsigned_int()
            || dtype.as_ptype().bit_width() < a.dtype().as_ptype().bit_width()
        {
            return Ok(None);
        }
        let mut data = state(a);
        if !dtype.is_nullable() {
            let Some(valid) = summary::prepare_bound(&data.validity, a.len(), true, ctx)? else {
                return prepare::cast(a.array(), dtype).map(Some);
            };
            vortex_ensure!(valid, "cannot cast NULL codes to nonnullable");
            data.validity = Validity::NonNullable;
        } else {
            data.validity = data.validity.into_nullable();
        }
        changed(a, data, dtype.clone(), a.len()).map(Some)
    }
}
impl FillNullReduce for HybridCodes {
    fn fill_null(a: ArrayView<'_, Self>, fill: &Scalar) -> VortexResult<Option<ArrayRef>> {
        if a.data().fill.is_some() {
            return Ok(None);
        }
        let value = fill
            .cast(&DType::Primitive(PType::U64, Nullability::NonNullable))?
            .as_primitive()
            .typed_value::<u64>()
            .ok_or_else(|| vortex_err!("fill value is NULL"))?;
        let mut data = state(a);
        data.fill = Some(value);
        data.validity = Validity::from(fill.dtype().nullability());
        changed(a, data, a.dtype().with_nullability(fill.dtype().nullability()), a.len()).map(Some)
    }
}

impl FillNullKernel for HybridCodes {
    fn fill_null(
        a: ArrayView<'_, Self>,
        fill: &Scalar,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        <Self as FillNullReduce>::fill_null(a, fill)
    }
}

// Keep useful Boolean runs visible, with source NULL positions in a lazy overlay.
// Other consumers retain the direct leaf fallback after their parent kernels decline.
fn map_code_runs(
    child: &ArrayRef,
    parent: &ArrayRef,
    child_idx: usize,
    _ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    if child_idx != 0 || !matches!(parent.dtype(), DType::Bool(_)) {
        return Ok(None);
    }
    let dict = parent.as_::<Dict>();
    if matches!(parent.dtype(), DType::Bool(_)) {
        let value_mask_ready = if let Some(values) = dict.values().as_opt::<Bool>() {
            values
                .validity()?
                .as_array()
                .is_none_or(|a| a.is::<AnyColumnar>())
        } else {
            true
        };
        if !dict.values().is::<AnyColumnar>() || !value_mask_ready {
            return prepare::prepare(child, parent).map(Some);
        }
        if dict.values().as_constant().is_some() {
            return Ok(None);
        }
        if dict.values().validity()?.definitely_all_null() {
            return Ok(Some(
                ConstantArray::new(Scalar::null(parent.dtype().as_nullable()), parent.len())
                    .into_array(),
            ));
        }
    }
    let codes = child.as_::<HybridCodes>();
    if let Some(table) = dict.values().as_opt::<Bool>() {
        let bits = table.to_bit_buffer();
        let true_count = bits.true_count();
        if table.validity()?.definitely_no_nulls() && (true_count == 0 || true_count == bits.len())
        {
            let result = ConstantArray::new(
                Scalar::bool(true_count != 0, parent.dtype().nullability()),
                parent.len(),
            )
            .into_array();
            let validity = child.validity()?;
            return Ok(Some(if validity.definitely_no_nulls() {
                result
            } else {
                result
                    .mask(validity.to_array(parent.len()))?
                    .cast(parent.dtype().clone())?
            }));
        }
        let data = state(codes);
        if matches!(data.rows, Rows::Indices(_)) {
            return Ok(None);
        }
        if let Some((original, missing)) =
            data.original_domain_constant(table, &bits, true_count, codes.len())?
        {
            let constant = |value: Option<bool>| {
                ConstantArray::new(
                    value.map_or_else(
                        || Scalar::null(parent.dtype().as_nullable()),
                        |value| Scalar::bool(value, parent.dtype().nullability()),
                    ),
                    parent.len(),
                )
                .into_array()
            };
            let result = if original == missing {
                constant(original)
            } else {
                let present = data.selected_source_validity()?.to_array(codes.len());
                match (original, missing) {
                    (Some(true), Some(false)) => present,
                    (Some(false), Some(true)) => present.not()?,
                    (Some(value), None) => constant(Some(value)).mask(present)?,
                    (None, Some(value)) => constant(Some(value)).mask(present.not()?)?,
                    _ => unreachable!("distinct uniform Boolean domains"),
                }
            };
            return Ok(Some(result.cast(parent.dtype().clone())?));
        }
        if let Some(selected) = data.logical_run_codes(codes.len(), codes.dtype())? {
            let base = DictArray::try_new(selected, dict.values().clone())?
                .into_array()
                .cast(parent.dtype().clone())?;
            let validity = data.selected_source_validity()?;
            if validity.definitely_no_nulls() {
                return Ok(Some(base));
            }
            let present = validity.to_array(codes.len());
            let fill = if let Some(code) = data.fill {
                let code = usize::try_from(code)?;
                let table_valid = ready_mask(&table.validity()?, table.len());
                table_valid
                    .value(code)
                    .then(|| table.to_bit_buffer().value(code))
            } else {
                None
            };
            let result = match fill {
                Some(false) => base.boolean(present, BooleanOperator::And)?,
                Some(true) => base.boolean(present.not()?, BooleanOperator::Or)?,
                None => base.mask(present)?,
            };
            return Ok(Some(result.cast(parent.dtype().clone())?));
        }
        // No compact logical plan. Decode this selected view directly, with no temporary
        // intrinsic code RunEnd that the final row-domain Boolean consumer cannot use.
        return Ok(Some(
            DictArray::try_new(
                data.flat_codes(codes.len(), codes.dtype(), _ctx)?,
                dict.values().clone(),
            )?
            .into_array(),
        ));
    }
    Ok(None)
}

pub(super) fn register(session: &VortexSession) {
    presence::register(session);
    let k = session.kernels();
    k.register_execute_parent(Dict.id(), HybridCodes.id(), &[map_code_runs]);
    k.register_reduce_parent_rule(Filter, HybridCodes, &FilterReduceAdaptor(HybridCodes));
    k.register_execute_parent_kernel(Filter.id(), HybridCodes, FilterExecuteAdaptor(HybridCodes));
    k.register_reduce_parent_rule(Slice, HybridCodes, &SliceReduceAdaptor(HybridCodes));
    k.register_execute_parent_kernel(Slice.id(), HybridCodes, SliceExecuteAdaptor(HybridCodes));
    k.register_reduce_parent_rule(Dict, HybridCodes, &TakeReduceAdaptor(HybridCodes));
    k.register_execute_parent_kernel(Dict.id(), HybridCodes, TakeExecuteAdaptor(HybridCodes));
    k.register_reduce_parent_rule(Cast, HybridCodes, &CastReduceAdaptor(HybridCodes));
    k.register_reduce_parent_rule(FillNull, HybridCodes, &FillNullReduceAdaptor(HybridCodes));
    k.register_execute_parent_kernel(Cast.id(), HybridCodes, CastExecuteAdaptor(HybridCodes));
    k.register_execute_parent_kernel(
        FillNull.id(),
        HybridCodes,
        FillNullExecuteAdaptor(HybridCodes),
    );
}

#[cfg(test)]
mod tests {
    use parquet::encodings::rle::RleEncoder;
    use vortex::VortexSessionDefault;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::DecimalArray;
    use vortex::array::arrays::ScalarFnArray;
    use vortex::array::arrays::runend::RunEndArraySlotsExt;
    use vortex::dtype::DecimalDType;
    use vortex::scalar_fn::Arity;
    use vortex::scalar_fn::ChildName;
    use vortex::scalar_fn::EmptyOptions;
    use vortex::scalar_fn::ExecutionArgs;
    use vortex::scalar_fn::ScalarFnExecutionResult;
    use vortex::scalar_fn::ScalarFnId;
    use vortex::scalar_fn::TypedScalarFnInstance;

    use super::*;

    fn session() -> VortexSession {
        let s = VortexSession::default();
        register(&s);
        s
    }
    fn packed(n: usize) -> Bytes {
        let mut encoder = RleEncoder::new(3, n * 2 + 64);
        for i in 0..n {
            encoder.put((i % 8) as u64);
        }
        Bytes::copy_from_slice(encoder.flush_buffer())
    }
    fn materialize(array: ArrayRef, session: &VortexSession) -> Vec<Option<u8>> {
        let mut ctx = session.create_execution_ctx();
        let len = array.len();
        let array = array.execute::<PrimitiveArray>(&mut ctx).unwrap();
        let valid = array
            .validity()
            .unwrap()
            .execute_mask(len, &mut ctx)
            .unwrap();
        array
            .as_slice::<u8>()
            .iter()
            .enumerate()
            .map(|(row, &value)| valid.value(row).then_some(value))
            .collect()
    }
    // One real scalar-function step reveals the encoded child only after Dict has
    // suspended with its codes slot detached. This exercises stack_execute_parent.
    #[derive(Clone)]
    struct RevealCodes;
    impl ScalarFnVTable for RevealCodes {
        type Options = EmptyOptions;
        fn id(&self) -> ScalarFnId {
            ScalarFnId::new_static("test.parquet-reveal-codes")
        }
        fn arity(&self, _: &EmptyOptions) -> Arity {
            Arity::Exact(1)
        }
        fn child_name(&self, _: &EmptyOptions, _: usize) -> ChildName {
            "codes".into()
        }
        fn return_dtype(&self, _: &EmptyOptions, inputs: &[DType]) -> VortexResult<DType> {
            Ok(inputs[0].clone())
        }
        fn execute(
            &self,
            _: &EmptyOptions,
            _: &dyn ExecutionArgs,
            _: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            vortex_panic!("reveal uses one execution step")
        }
        fn execute_step(
            &self,
            _: &EmptyOptions,
            args: &dyn ExecutionArgs,
            _: &mut ExecutionCtx,
        ) -> VortexResult<ScalarFnExecutionResult> {
            Ok(ScalarFnExecutionResult::done(args.get(0)?))
        }
    }
    #[test]
    fn late_hybrid_codes_prepare_values_through_a_suspended_dictionary() {
        let session = session();
        let codes = codes(packed(256), 3, 256, 8, None, false).unwrap();
        let deferred = ScalarFnArray::try_new(
            TypedScalarFnInstance::new(RevealCodes, EmptyOptions).erased(),
            [codes],
        )
        .unwrap()
        .into_array();
        let table = BoolArray::from_iter((0..8).map(|code| code % 2 == 0))
            .into_array()
            .not()
            .unwrap();
        let dict = DictArray::try_new(deferred, table).unwrap().into_array();
        let actual = dict
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(actual.dtype(), &DType::Bool(Nullability::NonNullable));
        for row in 0..256 {
            assert_eq!(actual.to_bit_buffer().value(row), row % 2 != 0);
        }
    }

    fn domain_input(packed_codes: bool) -> (ArrayRef, Vec<bool>) {
        let present = (0..270)
            .map(|row| row % 5 != 1 && row % 11 != 0)
            .collect::<Vec<_>>();
        let mut encoder = RleEncoder::new(1, 1024);
        for rank in 0..present.iter().filter(|&&v| v).count() {
            encoder.put(if packed_codes { (rank % 2) as u64 } else { 1 });
        }
        let input = codes(
            Bytes::copy_from_slice(encoder.flush_buffer()),
            1,
            270,
            2,
            Some(present.clone()),
            true,
        )
        .unwrap();
        (input, present)
    }
    fn assert_bool_values(array: ArrayRef, expected: &[Option<bool>], session: &VortexSession) {
        let actual = array
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        let valid = actual
            .validity()
            .unwrap()
            .execute_mask(expected.len(), &mut session.create_execution_ctx())
            .unwrap();
        for (row, value) in expected.iter().enumerate() {
            assert_eq!(valid.value(row), value.is_some(), "validity at {row}");
            if let Some(value) = value {
                assert_eq!(actual.to_bit_buffer().value(row), *value, "value at {row}");
            }
        }
    }
    #[test]
    fn uniform_nonnull_domain_uses_selected_presence_without_parsing_codes() {
        for packed_codes in [false, true] {
            for original in [Some(false), Some(true), None] {
                for null in [Some(false), Some(true), None] {
                    let session = session();
                    let (input, present) = domain_input(packed_codes);
                    let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
                    let filled = input
                        .cast(DType::Primitive(PType::U16, Nullability::Nullable))
                        .unwrap()
                        .fill_null(2u16)
                        .unwrap();
                    let table = BoolArray::from_iter([original, original, null]).into_array();
                    let dict = DictArray::try_new(filled, table).unwrap().into_array();
                    let mask = Mask::from_indices(250, (0..250).filter(|row| row % 3 != 0));
                    let selected = dict.slice(5..255).unwrap().filter(mask).unwrap();
                    assert_eq!(selected.dtype(), &DType::Bool(Nullability::Nullable));
                    let expected = (0..250)
                        .filter(|row| row % 3 != 0)
                        .map(|row| if present[5 + row] { original } else { null })
                        .collect::<Vec<_>>();
                    assert_bool_values(selected, &expected, &session);
                    assert!(
                        source.index.get().is_none(),
                        "domain {original:?}/{null:?}, packed={packed_codes}"
                    );
                    assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
                }
            }
        }
    }
    #[test]
    fn nonuniform_original_domain_keeps_code_selection() {
        let session = session();
        let (input, present) = domain_input(true);
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let dict = DictArray::try_new(
            input.fill_null(2u8).unwrap(),
            BoolArray::from_iter([false, true, false]).into_array(),
        )
        .unwrap()
        .into_array();
        let mut rank = 0;
        let expected = present
            .iter()
            .map(|&v| {
                if v {
                    let result = rank % 2 != 0;
                    rank += 1;
                    Some(result)
                } else {
                    Some(false)
                }
            })
            .collect::<Vec<_>>();
        assert_bool_values(dict, &expected, &session);
        assert!(source.index.get().is_some());
    }
    #[test]
    fn uniform_domain_keeps_null_take_indices_separate_from_source_null_fill() {
        let session = session();
        let (input, present) = domain_input(true);
        let filled = input
            .fill_null(2u8)
            .unwrap()
            .execute_until::<HybridCodes>(&mut session.create_execution_ctx())
            .unwrap();
        let indices = PrimitiveArray::from_option_iter([
            Some(1u16),
            None,
            Some(2),
            Some(11),
            Some(20),
            Some(2),
        ])
        .into_array();
        let taken = <HybridCodes as TakeReduce>::take(filled.as_::<HybridCodes>(), &indices)
            .unwrap()
            .unwrap();
        assert!(matches!(
            state(taken.as_::<HybridCodes>()).rows,
            Rows::Indices(_)
        ));
        let dict = DictArray::try_new(
            taken,
            BoolArray::from_iter([true, true, false]).into_array(),
        )
        .unwrap()
        .into_array();
        let expected = [
            Some(present[1]),
            None,
            Some(present[2]),
            Some(present[11]),
            Some(present[20]),
            Some(present[2]),
        ];
        assert_eq!(dict.dtype(), &DType::Bool(Nullability::Nullable));
        assert_bool_values(dict, &expected, &session);
    }

    #[test]
    fn generic_step_decodes_its_leaf_without_temporary_runs() {
        let s = session();
        let input = repeated_codes_with_nulls();
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let (next, step) = HybridCodes::execute(
            input.downcast::<HybridCodes>(),
            &mut s.create_execution_ctx(),
        )
        .unwrap()
        .into_parts();
        assert!(matches!(step, vortex::array::ExecutionStep::Done));
        assert!(next.is::<Primitive>());
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 258);
        assert!(source.null_runs.get().is_none());
        assert!(source.index().unwrap().logical_ends.get().is_none());
        let expected = (0..258)
            .map(|row| match row {
                10 | 140 => None,
                0..=128 => Some(1),
                _ => Some(2),
            })
            .collect::<Vec<_>>();
        assert_eq!(materialize(next, &s), expected);
    }

    #[test]
    fn boolean_step_retains_runs_before_mask_expansion() {
        let s = session();
        let input = repeated_codes_with_nulls();
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let mapped = DictArray::try_new(
            input,
            BoolArray::from_iter([false, true, false]).into_array(),
        )
        .unwrap()
        .into_array();
        let mapped = map_code_runs(
            mapped.as_::<Dict>().codes(),
            &mapped,
            0,
            &mut s.create_execution_ctx(),
        )
        .unwrap();
        let mapped = mapped.unwrap();
        let runs = mapped
            .depth_first_traversal()
            .find(|a| a.is::<RunEnd>())
            .unwrap();
        assert_eq!(runs.as_::<RunEnd>().values().len(), 2);
        let result = mapped
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        let valid = result
            .validity()
            .unwrap()
            .execute_mask(258, &mut s.create_execution_ctx())
            .unwrap();
        for row in 0..258 {
            assert_eq!(valid.value(row), row != 10 && row != 140);
            if valid.value(row) {
                assert_eq!(result.to_bit_buffer().value(row), row <= 128);
            }
        }
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn decimal_leaf_fallback_preserves_source_fill_and_value_nulls() {
        let s = session();
        let mut ctx = s.create_execution_ctx();
        let codes = repeated_codes_with_nulls();
        let source = Arc::clone(&codes.as_::<HybridCodes>().data().source);
        let dtype = DecimalDType::new(15, 2);
        let table = DecimalArray::new(
            Buffer::from(vec![100i64, 123, 456, 999]),
            dtype,
            Validity::from(BitBuffer::from(vec![true, true, false, true])),
            &mut ctx,
        )
        .into_array();
        let mapped = DictArray::try_new(codes.fill_null(3u8).unwrap(), table)
            .unwrap()
            .into_array();
        assert_eq!(
            mapped.dtype(),
            &DType::Decimal(dtype, Nullability::Nullable)
        );
        let actual = mapped.execute::<Canonical>(&mut ctx).unwrap().into_array();
        let coefficients = (0..258)
            .map(|row| match row {
                10 | 140 => 999i64,
                0..=128 => 123,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let validity = Validity::from(BitBuffer::from(
            (0..258)
                .map(|row| row <= 128 || row == 140)
                .collect::<Vec<_>>(),
        ));
        let expected =
            DecimalArray::new(Buffer::from(coefficients), dtype, validity, &mut ctx).into_array();
        for row in 0..258 {
            assert_eq!(
                actual.execute_scalar(row, &mut ctx).unwrap(),
                expected.execute_scalar(row, &mut ctx).unwrap()
            );
        }
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 258);
        assert!(source.null_runs.get().is_none());
        assert!(source.index().unwrap().logical_ends.get().is_none());
    }

    #[test]
    fn filter_keeps_the_original_payload_and_skips_unselected_blocks() {
        let s = session();
        let bytes = packed(4096);
        let pointer = bytes.as_ptr();
        let array = codes(bytes, 3, 4096, 8, None, false).unwrap();
        assert!(
            array
                .as_::<HybridCodes>()
                .data()
                .source
                .index
                .get()
                .is_none()
        );
        let filtered = array
            .filter(Mask::from_indices(4096, [1000, 1001, 3000]))
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        let data = filtered.as_::<HybridCodes>();
        assert_eq!(data.data().source.bytes.as_ptr(), pointer);
        assert!(data.data().source.index.get().is_none());
        let work = state(data).visit(|_| Ok(())).unwrap();
        assert_eq!(work.blocks, 2);
        assert!(work.packed_codes <= 64);
        assert_eq!(materialize(filtered, &s), [Some(0), Some(1), Some(0)]);
    }
    #[test]
    fn repeated_spans_and_nulls_are_filtered_without_expanding_the_spans() {
        let s = session();
        let bytes = Bytes::from(vec![16, 1, 16, 2]);
        let mut valid = vec![true; 18];
        valid[1] = false;
        valid[10] = false;
        let array = codes(bytes, 2, 18, 3, Some(valid), true).unwrap();
        let filtered = array
            .filter(Mask::from_indices(18, [0, 1, 9, 10, 17]))
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        let work = state(filtered.as_::<HybridCodes>())
            .visit(|_| Ok(()))
            .unwrap();
        assert_eq!(work.blocks, 0);
        assert_eq!(
            materialize(filtered, &s),
            [Some(1), None, Some(2), None, Some(2)]
        );
    }
    #[test]
    fn unordered_take_preserves_duplicates_and_null_indices() {
        let s = session();
        let array = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let indices = PrimitiveArray::new(
            Buffer::from(vec![3001u16, 0, 5, 3001]),
            Validity::from(BitBuffer::from(vec![true, false, true, true])),
        )
        .into_array();
        let taken = array
            .take(indices)
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(
            taken
                .as_::<HybridCodes>()
                .data()
                .source
                .index
                .get()
                .is_none()
        );
        assert_eq!(materialize(taken, &s), [Some(1), None, Some(5), Some(1)]);
    }

    #[test]
    fn take_step_schedules_lazy_indices_before_reading_code_payload() {
        let s = session();
        let array = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let source = Arc::clone(&array.as_::<HybridCodes>().data().source);
        let indices = PrimitiveArray::new(
            Buffer::from(vec![1000u32, 3000, 1000]),
            Validity::NonNullable,
        )
        .into_array()
        .numeric(
            ConstantArray::new(3u32, 3).into_array(),
            NumericOperator::Add,
        )
        .unwrap();
        let taken = array.take(indices).unwrap();
        let (_, step) = Dict::execute(
            taken.clone().downcast::<Dict>(),
            &mut s.create_execution_ctx(),
        )
        .unwrap()
        .into_parts();
        assert!(matches!(
            step,
            vortex::array::ExecutionStep::ExecuteSlot(0, _)
        ));
        assert!(source.index.get().is_none());
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
        let taken = taken
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(
            taken.as_::<HybridCodes>().slots()[INDICES]
                .as_ref()
                .unwrap()
                .is::<Primitive>()
        );
        assert!(source.index.get().is_none());
        assert_eq!(materialize(taken, &s), [Some(3), Some(3), Some(3)]);
    }

    #[test]
    fn take_step_schedules_lazy_validity_even_when_null_indices_are_filled() {
        let s = session();
        let array = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let source = Arc::clone(&array.as_::<HybridCodes>().data().source);
        let valid = BoolArray::new(BitBuffer::from(vec![false, true]), Validity::NonNullable)
            .into_array()
            .not()
            .unwrap();
        let indices = PrimitiveArray::new(
            Buffer::from(vec![1003u32, u32::MAX]),
            Validity::Array(valid),
        )
        .into_array();
        assert!(
            <HybridCodes as TakeReduce>::take(array.as_::<HybridCodes>(), &indices)
                .unwrap()
                .is_none()
        );
        let taken = <HybridCodes as TakeExecute>::take(
            array.as_::<HybridCodes>(),
            &indices,
            &mut s.create_execution_ctx(),
        )
        .unwrap()
        .unwrap();
        let (_, step) = prepare::PrepareTake::execute(
            taken.clone().downcast::<prepare::PrepareTake>(),
            &mut s.create_execution_ctx(),
        )
        .unwrap()
        .into_parts();
        assert!(matches!(
            step,
            vortex::array::ExecutionStep::ExecuteSlot(2, _)
        ));
        assert!(source.index.get().is_none());
        let filled = taken
            .fill_null(6u8)
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(source.index.get().is_none());
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
        assert_eq!(materialize(filled, &s), [Some(3), Some(6)]);
    }

    #[derive(Clone)]
    struct CountedIndices;

    static INDEX_EVALUATIONS: AtomicU64 = AtomicU64::new(0);

    impl ScalarFnVTable for CountedIndices {
        type Options = EmptyOptions;
        fn id(&self) -> ScalarFnId {
            ScalarFnId::new_static("test.parquet-counted-indices")
        }
        fn arity(&self, _: &EmptyOptions) -> Arity {
            Arity::Exact(1)
        }
        fn child_name(&self, _: &EmptyOptions, _: usize) -> ChildName {
            "indices".into()
        }
        fn return_dtype(&self, _: &EmptyOptions, _: &[DType]) -> VortexResult<DType> {
            Ok(DType::Primitive(PType::U32, Nullability::Nullable))
        }
        fn execute(
            &self,
            _: &EmptyOptions,
            _: &dyn ExecutionArgs,
            _: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            vortex_panic!("counted indices use execute_step")
        }
        fn execute_step(
            &self,
            _: &EmptyOptions,
            args: &dyn ExecutionArgs,
            _: &mut ExecutionCtx,
        ) -> VortexResult<ScalarFnExecutionResult> {
            vortex::array::require_input!(args, 0 => Primitive);
            INDEX_EVALUATIONS.fetch_add(1, Ordering::Relaxed);
            let input = args.get(0)?;
            let input = input.as_::<Primitive>();
            Ok(ScalarFnExecutionResult::done(
                PrimitiveArray::from_buffer_handle(
                    input.buffer_handle().clone(),
                    PType::U32,
                    Validity::AllValid,
                ),
            ))
        }
    }

    #[test]
    fn take_evaluates_nullable_index_expression_once_before_encoding_selection() {
        let s = session();
        let array = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let source = Arc::clone(&array.as_::<HybridCodes>().data().source);
        let indices = ScalarFnArray::try_new(
            TypedScalarFnInstance::new(CountedIndices, EmptyOptions).erased(),
            [PrimitiveArray::from_iter([1003u32, 1007, 1003]).into_array()],
        )
        .unwrap()
        .into_array();
        INDEX_EVALUATIONS.store(0, Ordering::Relaxed);
        let taken = array
            .take(indices)
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(INDEX_EVALUATIONS.load(Ordering::Relaxed), 1);
        assert!(source.index.get().is_none());
        assert_eq!(materialize(taken, &s), [Some(3), Some(7), Some(3)]);
        assert_eq!(INDEX_EVALUATIONS.load(Ordering::Relaxed), 1);
    }
    #[test]
    fn fill_then_take_does_not_fill_null_indices_added_by_take() {
        let s = session();
        let array = codes(
            Bytes::from(vec![8, 1, 8, 2]),
            2,
            10,
            3,
            Some(vec![
                true, false, true, true, true, false, true, true, true, true,
            ]),
            true,
        )
        .unwrap();
        let filled = array
            .fill_null(7u8)
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        let indices = PrimitiveArray::new(
            Buffer::from(vec![1u8, 0, 9]),
            Validity::from(BitBuffer::from(vec![true, false, true])),
        )
        .into_array();
        assert_eq!(
            materialize(filled.take(indices).unwrap(), &s),
            [Some(7), None, Some(2)]
        );
    }
    #[test]
    fn take_then_fill_replaces_both_source_nulls_and_null_indices() {
        let s = session();
        let array = codes(
            Bytes::from(vec![8, 1, 8, 2]),
            2,
            10,
            3,
            Some(vec![
                true, false, true, true, true, false, true, true, true, true,
            ]),
            true,
        )
        .unwrap();
        let indices = PrimitiveArray::new(
            Buffer::from(vec![1u8, 0, 9]),
            Validity::from(BitBuffer::from(vec![true, false, true])),
        )
        .into_array();
        let filled = array
            .take(indices)
            .unwrap()
            .fill_null(7u8)
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(
            filled
                .as_::<HybridCodes>()
                .data()
                .source
                .index
                .get()
                .is_none()
        );
        assert_eq!(materialize(filled, &s), [Some(7), Some(7), Some(2)]);
    }
    #[test]
    fn bool_gather_handles_mixed_runs_and_partial_words() {
        let s = session();
        let mut bytes = vec![16, 1, 16, 2, 17];
        bytes.extend_from_slice(&[0xe4; 16]);
        let mut valid = vec![true; 84];
        for i in [1, 4, 30, 60] {
            valid[i] = false;
        }
        let array = codes(Bytes::from(bytes), 2, 84, 4, Some(valid.clone()), true).unwrap();
        let source = Arc::clone(&array.as_::<HybridCodes>().data().source);
        let dictionary = DictArray::try_new(
            array,
            BoolArray::from_iter([false, true, true, false]).into_array(),
        )
        .unwrap()
        .into_array();
        let actual = dictionary
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 84);
        let bits = actual.to_bit_buffer();
        let mask = actual
            .validity()
            .unwrap()
            .execute_mask(84, &mut s.create_execution_ctx())
            .unwrap();
        let mut rank = 0;
        for (row, &present) in valid.iter().enumerate() {
            assert_eq!(mask.value(row), present);
            if present {
                let code = if rank < 8 {
                    1
                } else if rank < 16 {
                    2
                } else {
                    (rank - 16) % 4
                };
                assert_eq!(bits.value(row), [false, true, true, false][code]);
                rank += 1;
            }
        }
    }
    #[test]
    fn constant_bool_result_does_not_unpack_or_parse_code_runs() {
        let s = session();
        let array = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let source = Arc::clone(&array.as_::<HybridCodes>().data().source);
        let result = DictArray::try_new(array, BoolArray::from_iter([false; 8]).into_array())
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(result.to_bit_buffer().true_count(), 0);
        assert!(source.index.get().is_none());
    }
    #[test]
    fn short_final_padding_remains_lazy_and_uses_the_legacy_decoder() {
        let s = session();
        let a = codes(Bytes::from(vec![3, 0x08]), 3, 2, 8, None, false).unwrap();
        assert!(a.as_::<HybridCodes>().data().source.index.get().is_none());
        assert_eq!(materialize(a, &s), [Some(0), Some(1)]);
    }
    #[test]
    fn widening_and_null_fill_can_resolve_to_presence_without_code_expansion() {
        let s = session();
        let mut encoder = RleEncoder::new(8, 1024);
        for code in 0..256 {
            encoder.put(code);
        }
        let bytes = Bytes::copy_from_slice(encoder.flush_buffer());
        let mut valid = vec![true; 264];
        for row in [1, 33, 65, 97, 129, 161, 193, 225] {
            valid[row] = false;
        }
        let array = codes(bytes, 8, 264, 256, Some(valid.clone()), true).unwrap();
        let source = Arc::clone(&array.as_::<HybridCodes>().data().source);
        let filled = array
            .cast(DType::Primitive(PType::U16, Nullability::Nullable))
            .unwrap()
            .fill_null(256u16)
            .unwrap();
        assert!(source.index.get().is_none());
        let values = BoolArray::from_iter((0..257).map(|i| i == 256)).into_array();
        let result = DictArray::try_new(filled, values)
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
        assert!(source.index.get().is_none());
        assert_eq!(
            result.to_bit_buffer(),
            BitBuffer::from(valid.into_iter().map(|v| !v).collect::<Vec<_>>())
        );
    }
    #[test]
    fn slice_after_filter_keeps_selected_rows_encoded() {
        let s = session();
        let array = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let source = Arc::clone(&array.as_::<HybridCodes>().data().source);
        let selected = array
            .filter(Mask::from_indices(4096, [1, 33, 1001, 3000, 4095]))
            .unwrap()
            .slice(1..4)
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(source.index.get().is_none());
        assert_eq!(materialize(selected, &s), [Some(1), Some(1), Some(0)]);
    }

    #[test]
    fn uniform_nullable_bool_values_keep_declared_nullability() {
        let s = session();
        let array = codes(packed(128), 3, 128, 8, None, false).unwrap();
        let values = BoolArray::from_iter([Some(false); 8]).into_array();
        let result = DictArray::try_new(array, values)
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(result.dtype(), &DType::Bool(Nullability::Nullable));
        assert_eq!(result.to_bit_buffer().true_count(), 0);
    }
    #[test]
    fn nonnullable_cast_after_filter_materializes_only_selected_codes() {
        let s = session();
        let mut valid = vec![true; 130];
        valid[0] = false;
        valid[65] = false;
        let array = codes(packed(128), 3, 130, 8, Some(valid), true).unwrap();
        let source = Arc::clone(&array.as_::<HybridCodes>().data().source);
        let codes = array
            .filter(Mask::from_indices(130, [1, 2, 66, 129]))
            .unwrap()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))
            .unwrap();
        let values =
            BoolArray::from_iter([true, false, true, false, true, false, true, false]).into_array();
        let result = DictArray::try_new(codes, values)
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 4);
        assert_eq!(
            result.to_bit_buffer(),
            BitBuffer::from(vec![true, false, true, false])
        );
    }

    #[test]
    fn boolean_gather_fills_long_runs_across_word_boundaries() {
        let session = session();
        let expected: Vec<_> = [vec![true; 128], vec![false; 65], vec![true; 128]].concat();
        let mut encoder = RleEncoder::new(2, 1024);
        for &value in &expected {
            encoder.put(if value { 1 } else { 2 });
        }
        let bytes = Bytes::copy_from_slice(encoder.flush_buffer());
        let codes = codes(bytes, 2, expected.len(), 3, None, false).unwrap();
        let values = BoolArray::from_iter([false, true, false]).into_array();
        let result = DictArray::try_new(codes, values)
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(result.to_bit_buffer(), BitBuffer::from(expected));
    }

    #[test]
    fn dense_take_rebases_a_span_and_preserves_duplicate_indices() {
        let session = session();
        let array = codes(packed(128), 3, 128, 8, None, false).unwrap();
        let indices =
            PrimitiveArray::new(Buffer::from(vec![103u16, 107, 103]), Validity::NonNullable)
                .into_array();
        assert_eq!(
            materialize(array.take(indices).unwrap(), &session),
            [Some(7), Some(3), Some(7)]
        );
    }

    #[test]
    fn dense_boolean_filter_preserves_source_and_value_nulls() {
        let session = session();
        let mut valid = vec![true; 260];
        for row in [2, 7, 67, 128] {
            valid[row] = false;
        }
        let codes = codes(packed(256), 3, 260, 8, Some(valid.clone()), true).unwrap();
        let positions: Vec<_> = (0..260).step_by(2).collect();
        let codes = codes
            .filter(Mask::from_indices(260, positions.iter().copied()))
            .unwrap();
        let table = [
            Some(false),
            Some(true),
            None,
            Some(true),
            Some(false),
            Some(true),
            Some(false),
            Some(true),
        ];
        let result = DictArray::try_new(codes, BoolArray::from_iter(table).into_array())
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        let bits = result.to_bit_buffer();
        let mask = result
            .validity()
            .unwrap()
            .execute_mask(positions.len(), &mut session.create_execution_ctx())
            .unwrap();
        for (output, row) in positions.into_iter().enumerate() {
            let expected = valid[row]
                .then(|| table[valid[..row].iter().filter(|&&v| v).count() % 8])
                .flatten();
            assert_eq!(mask.value(output), expected.is_some());
            if let Some(expected) = expected {
                assert_eq!(bits.value(output), expected);
            }
        }
    }

    #[test]
    fn mask_rank_counts_unaligned_ranges_across_words() {
        let bits =
            BitBuffer::from((0..150).map(|row| row % 3 == 0).collect::<Vec<_>>()).slice(5..142);
        let mut ranks = MaskRank::new(&bits);
        assert_eq!(ranks.count(0..64), 21);
        assert_eq!(ranks.count(64..128), 22);
        assert_eq!(ranks.count(128..137), 3);
        assert_eq!(MaskRank::new(&bits).count(63..66), 1);
        assert_eq!(MaskRank::new(&bits).count(64..64), 0);
    }

    #[test]
    fn duplicate_take_does_not_expand_the_bounding_span() {
        let session = session();
        let input = codes(packed(1_000_000), 3, 1_000_000, 8, None, false).unwrap();
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let indices =
            PrimitiveArray::from_iter((0..40_000).map(|i| if i % 2 == 0 { 0u32 } else { 999_999 }))
                .into_array();
        let actual = input
            .take(indices)
            .unwrap()
            .execute::<PrimitiveArray>(&mut session.create_execution_ctx())
            .unwrap();
        for (i, &value) in actual.as_slice::<u8>().iter().enumerate() {
            assert_eq!(value, if i % 2 == 0 { 0 } else { 7 });
        }
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 40_000);
    }

    #[test]
    fn nested_filters_share_the_composed_presence_coordinates() {
        let session = session();
        let valid = (0..1025)
            .map(|i| i % 11 != 3 && i % 17 != 5)
            .collect::<Vec<_>>();
        let present = valid.iter().filter(|&&v| v).count();
        let first = (0..1025).filter(|row| row % 3 != 1).collect::<Vec<_>>();
        let second = (0..first.len())
            .filter(|rank| rank % 5 == 2 || rank % 7 == 0)
            .collect::<Vec<_>>();
        let expected = second
            .iter()
            .map(|&rank| {
                let row = first[rank];
                valid[row]
                    .then(|| u8::try_from(valid[..row].iter().filter(|&&v| v).count() % 8).unwrap())
            })
            .collect::<Vec<_>>();
        let array = codes(packed(present), 3, 1025, 8, Some(valid), true)
            .unwrap()
            .filter(Mask::from_indices(1025, first.iter().copied()))
            .unwrap()
            .filter(Mask::from_indices(first.len(), second.iter().copied()))
            .unwrap()
            .execute_until::<HybridCodes>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(
            array
                .validity()
                .unwrap()
                .as_array()
                .unwrap()
                .encoding_id()
                .to_string(),
            "vortex.parquet.presence"
        );
        assert_eq!(materialize(array, &session), expected);
    }

    #[test]
    fn cast_reduce_uses_only_cached_proof_and_execution_preserves_codes() {
        let session = session();
        let input = codes(packed(128), 3, 128, 8, None, true).unwrap();
        let mut data = state(input.as_::<HybridCodes>());
        data.validity = Validity::Array(
            BoolArray::new(BitBuffer::new_set(128), Validity::NonNullable).into_array(),
        );
        let input = build(data, input.dtype().clone(), 128).unwrap();
        let target = DType::Primitive(PType::U16, Nullability::NonNullable);
        assert!(
            <HybridCodes as CastReduce>::cast(input.as_::<HybridCodes>(), &target)
                .unwrap()
                .is_none()
        );
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let cast = input
            .cast(target.clone())
            .unwrap()
            .execute_until::<HybridCodes>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(cast.dtype(), &target);
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn sequential_slice_does_not_build_a_full_code_index() {
        let session = session();
        let input = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let actual = input
            .slice(7..73)
            .unwrap()
            .execute::<PrimitiveArray>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(
            actual.as_slice::<u8>(),
            (7..73).map(|i| (i % 8) as u8).collect::<Vec<_>>()
        );
        assert!(source.index.get().is_none());
    }

    fn repeated_codes_with_nulls() -> ArrayRef {
        let mut valid = vec![true; 258];
        valid[10] = false;
        valid[140] = false;
        // Two RLE runs of 128 codes: first dictionary entry 1, then entry 2.
        codes(
            Bytes::from(vec![0x80, 0x02, 1, 0x80, 0x02, 2]),
            2,
            258,
            3,
            Some(valid),
            true,
        )
        .unwrap()
    }

    #[test]
    fn compact_logical_plan_reconstructs_clipped_mixed_ranges_and_masks() {
        let session = session();
        let mut bytes = vec![0x80, 0x01, 1, 9]; // 64 repeated codes, then 32 packed codes.
        bytes.extend_from_slice(&[0xe4; 8]);
        bytes.extend_from_slice(&[0x80, 0x08, 2, 9]); // 512 repeated codes, then 32 packed codes.
        bytes.extend_from_slice(&[0x1b; 8]);
        bytes.extend_from_slice(&[0x80, 0x01, 1]);
        let expected_codes = (0..64).map(|_| 1usize)
            .chain((0..32).map(|i| i % 4))
            .chain((0..512).map(|_| 2))
            .chain((0..32).map(|i| 3 - i % 4))
            .chain((0..64).map(|_| 1))
            .collect::<Vec<_>>();
        let null_rows = [1, 66, 68, 99, 164, 590, 617, 625, 690];
        let valid = (0..713).map(|row| !null_rows.contains(&row)).collect::<Vec<_>>();
        let mut rank = 0;
        let original = valid.iter().map(|&present| {
            present.then(|| {
                let value = expected_codes[rank];
                rank += 1;
                value
            })
        }).collect::<Vec<_>>();
        assert_eq!(rank, expected_codes.len());
        let table = [Some(false), Some(true), None, Some(false)];
        for masked in [false, true] {
            for filled in [false, true] {
                let input = codes(Bytes::from(bytes.clone()), 2, 713, 4, Some(valid.clone()), true).unwrap();
                let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
                // Both ends clip packed spans, and the middle includes a long RLE span plus NULL holes.
                let mut selected = input.slice(70..630).unwrap();
                let positions = (70..630).filter(|row| !masked || (row - 70) % 5 != 2).collect::<Vec<_>>();
                if masked {
                    selected = selected.filter(Mask::from_indices(560, positions.iter().map(|row| row - 70))).unwrap();
                }
                if filled {
                    selected = selected.fill_null(3u8).unwrap();
                }
                let selected = selected.execute_until::<HybridCodes>(&mut session.create_execution_ctx()).unwrap();
                let dictionary = DictArray::try_new(selected, BoolArray::from_iter(table).into_array()).unwrap().into_array();
                let lazy = map_code_runs(dictionary.as_::<Dict>().codes(), &dictionary, 0, &mut session.create_execution_ctx()).unwrap().unwrap();
                assert!(lazy.depth_first_traversal().any(|a| a.is::<RunEnd>()));
                let actual = lazy.execute::<BoolArray>(&mut session.create_execution_ctx()).unwrap();
                assert_eq!(actual.dtype(), &DType::Bool(Nullability::Nullable));
                let actual_valid = actual.validity().unwrap().execute_mask(positions.len(), &mut session.create_execution_ctx()).unwrap();
                let bits = actual.to_bit_buffer();
                for (output, row) in positions.into_iter().enumerate() {
                    let expected = original[row].map_or_else(|| filled.then_some(false), |code| table[code]);
                    assert_eq!(actual_valid.value(output), expected.is_some());
                    if let Some(value) = expected {
                        assert_eq!(bits.value(output), value);
                    }
                }
                assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
            }
        }
    }

    #[test]
    fn rle_null_overlay_does_not_replace_null_dictionary_values() {
        let session = session();
        let input = repeated_codes_with_nulls();
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let positions: Vec<_> = (0..258).step_by(2).collect();
        let selected = input
            .filter(Mask::from_indices(258, positions.iter().copied()))
            .unwrap()
            .fill_null(3u8)
            .unwrap();
        let table = BoolArray::from_iter([Some(false), Some(true), None, Some(false)]).into_array();
        let result = DictArray::try_new(selected, table)
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        let valid = result
            .validity()
            .unwrap()
            .execute_mask(129, &mut session.create_execution_ctx())
            .unwrap();
        let bits = result.to_bit_buffer();
        for (out, row) in positions.into_iter().enumerate() {
            let expected = if row == 10 || row == 140 {
                Some(false)
            } else if row <= 128 {
                Some(true)
            } else {
                None
            };
            assert_eq!(valid.value(out), expected.is_some());
            if let Some(expected) = expected {
                assert_eq!(bits.value(out), expected);
            }
        }
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn native_run_mapping_stays_lazy_and_handles_true_fill() {
        let session = session();
        let input = repeated_codes_with_nulls();
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let table = BoolArray::from_iter([Some(false), Some(true), None, Some(true)]).into_array();
        let codes = input
            .fill_null(3u8)
            .unwrap()
            .execute_until::<HybridCodes>(&mut session.create_execution_ctx())
            .unwrap();
        let expr = DictArray::try_new(codes, table).unwrap().into_array();
        let lazy = map_code_runs(
            expr.as_::<Dict>().codes(),
            &expr,
            0,
            &mut session.create_execution_ctx(),
        )
        .unwrap();
        let lazy = lazy.unwrap();
        assert!(
            lazy.depth_first_traversal()
                .any(|array| array.is::<RunEnd>())
        );
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
        let result = lazy
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        let valid = result
            .validity()
            .unwrap()
            .execute_mask(258, &mut session.create_execution_ctx())
            .unwrap();
        assert!(valid.value(10));
        assert!(valid.value(140));
        assert!(!valid.value(257));
        assert!(result.to_bit_buffer().value(10));
        assert!(result.to_bit_buffer().value(140));
    }

    #[test]
    fn source_null_holes_do_not_split_a_repeated_boolean_code_run() {
        let session = session();
        let mut encoder = RleEncoder::new(2, 256);
        for _ in 0..256 {
            encoder.put(1);
        }
        let input = codes(
            Bytes::copy_from_slice(encoder.flush_buffer()),
            2,
            512,
            3,
            Some((0..512).map(|row| row % 2 == 0).collect()),
            true,
        )
        .unwrap();
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let codes = input
            .fill_null(2u8)
            .unwrap()
            .execute_until::<HybridCodes>(&mut session.create_execution_ctx())
            .unwrap();
        let dict = DictArray::try_new(
            codes,
            BoolArray::from_iter([false, true, false]).into_array(),
        )
        .unwrap()
        .into_array();
        let lazy = map_code_runs(
            dict.as_::<Dict>().codes(),
            &dict,
            0,
            &mut session.create_execution_ctx(),
        )
        .unwrap()
        .unwrap();
        let run_arrays = lazy
            .depth_first_traversal()
            .filter(|a| a.is::<RunEnd>())
            .collect::<Vec<_>>();
        assert_eq!(run_arrays.len(), 1);
        assert_eq!(run_arrays[0].as_::<RunEnd>().values().len(), 1);
        assert_eq!(
            run_arrays[0].as_::<RunEnd>().ends().dtype().as_ptype(),
            PType::U32
        );
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
        let actual = lazy
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(actual.dtype(), &DType::Bool(Nullability::NonNullable));
        for row in 0..512 {
            assert_eq!(actual.to_bit_buffer().value(row), row % 2 == 0);
        }
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn rle_null_overlay_preserves_null_rows_and_nullable_dtype() {
        let session = session();
        let input = repeated_codes_with_nulls();
        let table = BoolArray::from_iter([false, true, false]).into_array();
        let result = DictArray::try_new(input, table)
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(result.dtype(), &DType::Bool(Nullability::Nullable));
        let valid = result
            .validity()
            .unwrap()
            .execute_mask(258, &mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(valid.true_count(), 256);
        assert!(!valid.value(10));
        assert!(!valid.value(140));
        assert!(result.to_bit_buffer().value(0));
        assert!(!result.to_bit_buffer().value(257));
    }

    #[test]
    fn rle_gather_keeps_declared_nullability_without_actual_nulls() {
        let session = session();
        let input = codes(
            Bytes::from(vec![0x80, 0x02, 1, 0x80, 0x02, 2]),
            2,
            256,
            3,
            None,
            true,
        )
        .unwrap();
        let table = BoolArray::from_iter([false, true, false]).into_array();
        let result = DictArray::try_new(input, table)
            .unwrap()
            .into_array()
            .execute::<BoolArray>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(result.dtype(), &DType::Bool(Nullability::Nullable));
        assert_eq!(result.to_bit_buffer().true_count(), 128);
    }

    #[test]
    fn dense_take_accepts_signed_nullable_indices_without_widening() {
        let session = session();
        let input = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let indices = PrimitiveArray::new(
            Buffer::from(vec![103i16, i16::MIN, 107, 103]),
            Validity::from(BitBuffer::from(vec![true, false, true, true])),
        )
        .into_array();
        let taken = input
            .take(indices)
            .unwrap()
            .execute_until::<HybridCodes>(&mut session.create_execution_ctx())
            .unwrap();
        let Rows::Indices(rows) = &state(taken.as_::<HybridCodes>()).rows else {
            unreachable!()
        };
        assert_eq!(
            rows.dtype(),
            &DType::Primitive(PType::I16, Nullability::Nullable)
        );
        assert_eq!(
            materialize(taken, &session),
            [Some(7), None, Some(3), Some(7)]
        );
    }

    #[test]
    fn nonzero_slice_offset_widens_indices_only_as_far_as_needed() {
        let session = session();
        let input = codes(packed(4096), 3, 4096, 8, None, false).unwrap();
        let indices =
            PrimitiveArray::new(Buffer::from(vec![1u8, 2]), Validity::NonNullable).into_array();
        let taken = input
            .slice(1000..1200)
            .unwrap()
            .take(indices)
            .unwrap()
            .execute_until::<HybridCodes>(&mut session.create_execution_ctx())
            .unwrap();
        let Rows::Indices(rows) = &state(taken.as_::<HybridCodes>()).rows else {
            unreachable!()
        };
        assert_eq!(
            rows.dtype(),
            &DType::Primitive(PType::U16, Nullability::NonNullable)
        );
        assert_eq!(materialize(taken, &session), [Some(1), Some(2)]);
    }

    #[test]
    fn sparse_take_from_one_long_rle_run_does_not_expand_its_span() {
        let session = session();
        let input = codes(
            Bytes::from(vec![0x80, 0x80, 0x08, 1]),
            2,
            65536,
            3,
            None,
            false,
        )
        .unwrap();
        let source = Arc::clone(&input.as_::<HybridCodes>().data().source);
        let indices = PrimitiveArray::new(
            Buffer::from(vec![65535u32, 0, 32768]),
            Validity::NonNullable,
        )
        .into_array();
        assert_eq!(
            materialize(input.take(indices).unwrap(), &session),
            [Some(1), Some(1), Some(1)]
        );
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 3);
    }

    async fn real_dictionary_page(s: &VortexSession) -> ArrayRef {
        real_dictionary_page_with_cardinality(s, 8).await
    }

    async fn real_dictionary_page_with_cardinality(
        s: &VortexSession,
        cardinality: i32,
    ) -> ArrayRef {
        use arrow_array::ArrayRef as ArrowArrayRef;
        use arrow_array::Int32Array;
        use arrow_array::RecordBatch;
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::WriterProperties;
        use vortex::array::stream::ArrayStreamExt;
        use vortex::buffer::ByteBuffer;
        use vortex::layout::scan::scan_builder::ScanBuilder;

        use crate::ParquetFormat;
        use crate::file::FileHandle;
        use crate::pages::ParquetRleDictionary;
        let values = Int32Array::from(
            (0..4096)
                .map(|row| (![5, 29].contains(&row)).then_some(row % cardinality))
                .collect::<Vec<_>>(),
        );
        let batch =
            RecordBatch::try_from_iter([("id", Arc::new(values) as ArrowArrayRef)]).unwrap();
        let properties = WriterProperties::builder()
            .set_dictionary_enabled(true)
            .set_max_row_group_row_count(Some(4096))
            .build();
        let mut bytes = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let bytes = ByteBuffer::copy_from(bytes);
        let len = bytes.len() as u64;
        let reader = ParquetFormat::new()
            .open(FileHandle::new(Arc::new(bytes), len, s.clone()))
            .await
            .unwrap();
        let array = ScanBuilder::new(s.clone(), reader)
            .into_array_stream()
            .unwrap()
            .read_all()
            .await
            .unwrap();
        array
            .depth_first_traversal()
            .find(|a| a.is::<ParquetRleDictionary>())
            .unwrap()
    }
    #[test]
    fn dense_filter_of_large_dictionary_keeps_selection_before_value_expansion() {
        use vortex::io::runtime::single::block_on;
        use vortex::io::session::RuntimeSessionExt;

        use crate::pages::ParquetRleDictionary;
        block_on(|handle| async move {
            let s = session().with_handle(handle);
            let page = real_dictionary_page_with_cardinality(&s, 1024).await;
            let selected = (0..4096).filter(|row| row % 3 != 0).collect::<Vec<_>>();
            let expected = selected
                .iter()
                .map(|&row| (![5, 29].contains(&row)).then_some(i32::try_from(row % 1024).unwrap()))
                .collect::<Vec<_>>();
            let result = page
                .filter(Mask::from_indices(4096, selected))
                .unwrap()
                .execute::<PrimitiveArray>(&mut s.create_execution_ctx())
                .unwrap();
            let validity = result
                .validity()
                .unwrap()
                .execute_mask(result.len(), &mut s.create_execution_ctx())
                .unwrap();
            let actual = result
                .as_slice::<i32>()
                .iter()
                .enumerate()
                .map(|(row, &value)| validity.value(row).then_some(value))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
            let data = page.as_::<ParquetRleDictionary>();
            assert!(
                data.data().dictionary_codes.get().is_some(),
                "dense large dictionaries must reach the encoded-code filter"
            );
            let codes = data.data().dictionary_codes.get().unwrap();
            assert_eq!(
                codes
                    .as_::<HybridCodes>()
                    .data()
                    .source
                    .canonical_rows
                    .load(Ordering::Relaxed),
                expected.len() as u64
            );
        });
    }

    #[test]
    fn real_page_slice_and_take_do_not_decode_all_codes() {
        use vortex::io::runtime::single::block_on;
        use vortex::io::session::RuntimeSessionExt;

        use crate::pages::ParquetRleDictionary;
        block_on(|handle| async move {
            let s = session().with_handle(handle);
            let page = real_dictionary_page(&s).await;
            let indices =
                PrimitiveArray::new(Buffer::from(vec![3u16, 7, 3]), Validity::NonNullable)
                    .into_array();
            let result = page
                .slice(100..200)
                .unwrap()
                .take(indices)
                .unwrap()
                .execute::<PrimitiveArray>(&mut s.create_execution_ctx())
                .unwrap();
            assert_eq!(result.as_slice::<i32>(), &[7, 3, 7]);
            let codes = page
                .as_::<ParquetRleDictionary>()
                .data()
                .dictionary_codes
                .get()
                .unwrap();
            assert_eq!(
                codes
                    .as_::<HybridCodes>()
                    .data()
                    .source
                    .canonical_rows
                    .load(Ordering::Relaxed),
                8 // Three-row output request plus the five-row enclosing span, not all 4096 rows.
            );
        });
    }
    #[test]
    fn real_page_scalar_access_decodes_only_one_code() {
        use vortex::io::runtime::single::block_on;
        use vortex::io::session::RuntimeSessionExt;

        use crate::pages::ParquetRleDictionary;
        block_on(|handle| async move {
            let s = session().with_handle(handle);
            let page = real_dictionary_page(&s).await;
            let result = page
                .execute_scalar(1001, &mut s.create_execution_ctx())
                .unwrap();
            assert_eq!(result.as_primitive().typed_value::<i32>(), Some(1));
            let codes = page
                .as_::<ParquetRleDictionary>()
                .data()
                .dictionary_codes
                .get()
                .unwrap();
            assert_eq!(
                codes
                    .as_::<HybridCodes>()
                    .data()
                    .source
                    .canonical_rows
                    .load(Ordering::Relaxed),
                1
            );
        });
    }
}
