// SPDX-License-Identifier: Apache-2.0

//! Independent presence over logical rows, retaining the encoded page allocation.
//!
//! Construction, Slice and Filter do not decode levels or allocate a presence bitmap.
//! Rank metadata is built only when sparse value addressing needs it. Execution exposes
//! a constant, a borrowed packed span, or only the requested canonical output bits.

use parquet::basic::Encoding;
use parquet::util::bit_util::BitReader;
use vortex::array::aggregate_fn::AggregateFnRef;
use vortex::array::aggregate_fn::AggregateFnVTable;
use vortex::array::aggregate_fn::fns::max::Max;
use vortex::array::aggregate_fn::fns::min::Min;
use vortex::array::aggregate_fn::fns::min_max::MinMax;
use vortex::array::aggregate_fn::fns::sum::Sum;
use vortex::array::aggregate_fn::kernels::DynAggregateKernel;
use vortex::array::aggregate_fn::session::AggregateFnSessionExt;
use vortex::array::arrays::BoolArray;
use vortex::array::require_child;
use vortex::array::stats::Precision;
use vortex::array::stats::Stat;
#[cfg(test)]
use vortex::array::stats::StatsProvider;
use vortex::buffer::BitSliceIterator;
use vortex::buffer::ByteBuffer;

mod words;

use super::*;
use crate::pages::hybrid_codes::read_header;

#[derive(Debug)]
enum Storage {
    Encoded {
        bytes: Bytes,
        maximum: i16,
        encoding: Encoding,
    },
    #[cfg(test)]
    Bitmap(BitBuffer),
}

#[derive(Debug)]
enum Span {
    Repeat(bool),
    Packed {
        bits: BitBuffer,
        ranks: OnceLock<Vec<usize>>,
    },
}
#[derive(Debug)]
struct Segment {
    end: usize,
    present_before: usize,
    span: Span,
}
#[derive(Debug)]
struct Parsed {
    segments: Vec<Segment>,
    present: usize,
}

#[derive(Debug)]
pub(in crate::pages) struct Presence {
    storage: Storage,
    len: usize,
    parsed: OnceLock<Parsed>,
    whole_count: OnceLock<usize>,
    executed: OnceLock<ArrayRef>,
    #[cfg(test)]
    canonical_rows: AtomicU64,
    #[cfg(test)]
    raw_count_calls: AtomicU64,
}
impl Presence {
    pub(in crate::pages) fn encoded(
        bytes: Bytes,
        len: usize,
        maximum: i16,
        encoding: Encoding,
    ) -> Self {
        Self {
            storage: Storage::Encoded {
                bytes,
                maximum,
                encoding,
            },
            len,
            parsed: OnceLock::new(),
            whole_count: OnceLock::new(),
            executed: OnceLock::new(),
            #[cfg(test)]
            canonical_rows: AtomicU64::new(0),
            #[cfg(test)]
            raw_count_calls: AtomicU64::new(0),
        }
    }
    #[cfg(test)]
    pub(super) fn bitmap(bits: BitBuffer) -> Self {
        Self {
            len: bits.len(),
            storage: Storage::Bitmap(bits),
            parsed: OnceLock::new(),
            whole_count: OnceLock::new(),
            executed: OnceLock::new(),
            canonical_rows: AtomicU64::new(0),
            raw_count_calls: AtomicU64::new(0),
        }
    }
    pub(in crate::pages) fn len(&self) -> usize {
        self.len
    }
    #[cfg(test)]
    fn with_present_count(self, count: usize) -> Self {
        assert!(count <= self.len);
        assert!(self.whole_count.set(count).is_ok(), "new presence summary");
        self
    }

    fn parse(&self) -> VortexResult<Parsed> {
        let Storage::Encoded {
            bytes,
            maximum: 1,
            encoding: Encoding::RLE,
        } = &self.storage
        else {
            let bits = match &self.storage {
                #[cfg(test)]
                Storage::Bitmap(bits) => bits.clone(),
                Storage::Encoded {
                    bytes,
                    maximum,
                    encoding,
                } => {
                    // Older/multi-level streams also wait until execution/rank demand.
                    // Bounded scratch only: no row-sized Vec<bool> or level vector.
                    let width = u8::try_from(16 - maximum.leading_zeros())?;
                    let mut rle = RleDecoder::new(width);
                    let mut packed = BitReader::new(bytes.clone());
                    if *encoding == Encoding::RLE {
                        rle.set_data(bytes.clone())
                            .map_err(|e| vortex_err!("{e}"))?;
                    }
                    let mut bits = BitBufferMut::with_capacity(self.len);
                    let mut scratch = [0i16; 64];
                    while bits.len() < self.len {
                        let n = (self.len - bits.len()).min(scratch.len());
                        let read = if *encoding == Encoding::RLE {
                            rle.get_batch(&mut scratch[..n])
                                .map_err(|e| vortex_err!("{e}"))?
                        } else {
                            vortex_ensure!(
                                *encoding == Encoding::BIT_PACKED,
                                "invalid level encoding"
                            );
                            packed.get_batch(&mut scratch[..n], usize::from(width))
                        };
                        vortex_ensure!(read == n, "truncated definition levels");
                        for &level in &scratch[..n] {
                            vortex_ensure!(
                                (0..=*maximum).contains(&level),
                                "invalid definition levels"
                            );
                            bits.append(level == *maximum);
                        }
                    }
                    bits.freeze()
                }
            };
            let present = bits.true_count();
            return Ok(Parsed {
                segments: vec![Segment {
                    end: self.len,
                    present_before: 0,
                    span: Span::Packed {
                        bits,
                        ranks: OnceLock::new(),
                    },
                }],
                present,
            });
        };
        let mut input = bytes.as_ref();
        let mut row = 0usize;
        let mut present = 0usize;
        let mut segments = Vec::new();
        let owner = ByteBuffer::from(bytes.clone());
        while row < self.len {
            let header =
                read_header(&mut input).ok_or_else(|| vortex_err!("truncated level header"))?;
            let count = usize::try_from(header >> 1)?;
            vortex_ensure!(count > 0, "empty definition-level run");
            let (n, span, ones) = if header & 1 == 0 {
                let (&value, rest) = input
                    .split_first()
                    .ok_or_else(|| vortex_err!("truncated RLE level"))?;
                input = rest;
                vortex_ensure!(value <= 1, "invalid repeated definition levels");
                let n = count.min(self.len - row);
                (n, Span::Repeat(value == 1), if value == 1 { n } else { 0 })
            } else {
                let n = count
                    .checked_mul(8)
                    .ok_or_else(|| vortex_err!("level run overflow"))?
                    .min(self.len - row);
                let size = n.div_ceil(8);
                vortex_ensure!(size <= input.len(), "truncated packed levels");
                let start = bytes.len() - input.len();
                let bits = BitBuffer::new(owner.slice(start..start + size), n);
                input = &input[size..];
                let ones = bits.true_count();
                (
                    n,
                    Span::Packed {
                        bits,
                        ranks: OnceLock::new(),
                    },
                    ones,
                )
            };
            row += n;
            segments.push(Segment {
                end: row,
                present_before: present,
                span,
            });
            present += ones;
        }
        Ok(Parsed { segments, present })
    }
    pub(in crate::pages) fn validate(&self) -> VortexResult<()> {
        if self.parsed.get().is_none() {
            drop(self.parsed.set(self.parse()?));
        }
        Ok(())
    }

    fn parsed(&self) -> &Parsed {
        self.parsed.get_or_init(|| {
            // Exact page metadata can prove the entire presence domain without opening levels.
            if let Some(&count) = self.whole_count.get()
                && (count == 0 || count == self.len)
            {
                return Parsed {
                    segments: vec![Segment {
                        end: self.len,
                        present_before: 0,
                        span: Span::Repeat(count != 0),
                    }],
                    present: count,
                };
            }
            self.parse().vortex_expect("valid definition-level framing")
        })
    }
    pub(in crate::pages) fn present(&self) -> usize {
        self.whole_count
            .get()
            .copied()
            .unwrap_or_else(|| self.parsed().present)
    }
    pub(in crate::pages) fn rank(&self, row: usize) -> usize {
        assert!(row <= self.len);
        if row == 0 {
            return 0;
        }
        if let Some(&count) = self.whole_count.get() {
            if count == 0 {
                return 0;
            }
            if count == self.len {
                return row;
            }
        }
        let parsed = self.parsed();
        if row == self.len {
            return parsed.present;
        }
        let run = parsed.segments.partition_point(|s| s.end <= row);
        let start = if run == 0 {
            0
        } else {
            parsed.segments[run - 1].end
        };
        let segment = &parsed.segments[run];
        segment.present_before
            + match &segment.span {
                Span::Repeat(value) => {
                    if *value {
                        row - start
                    } else {
                        0
                    }
                }
                Span::Packed { bits, ranks } => {
                    let offset = row - start;
                    packed_rank(bits, ranks, offset)
                }
            }
    }
    pub(in crate::pages) fn value(&self, row: usize) -> bool {
        assert!(row < self.len);
        if let Some(&count) = self.whole_count.get()
            && (count == 0 || count == self.len)
        {
            return count != 0;
        }
        let parsed = self.parsed();
        let run = parsed.segments.partition_point(|s| s.end <= row);
        let start = if run == 0 {
            0
        } else {
            parsed.segments[run - 1].end
        };
        match &parsed.segments[run].span {
            Span::Repeat(value) => *value,
            Span::Packed { bits, .. } => bits.value(row - start),
        }
    }
    pub(super) fn rank_if_present(&self, row: usize) -> Option<usize> {
        assert!(row < self.len);
        if let Some(&count) = self.whole_count.get() {
            if count == 0 {
                return None;
            }
            if count == self.len {
                return Some(row);
            }
        }
        let parsed = self.parsed();
        let run = parsed.segments.partition_point(|s| s.end <= row);
        let start = if run == 0 {
            0
        } else {
            parsed.segments[run - 1].end
        };
        let segment = &parsed.segments[run];
        match &segment.span {
            Span::Repeat(false) => None,
            Span::Repeat(true) => Some(segment.present_before + row - start),
            Span::Packed { bits, ranks } => {
                let offset = row - start;
                if !bits.value(offset) {
                    return None;
                }
                Some(segment.present_before + packed_rank(bits, ranks, offset))
            }
        }
    }
    pub(in crate::pages) fn slices(&self, range: Range<usize>) -> PresentSlices<'_> {
        assert!(range.start <= range.end && range.end <= self.len);
        let segments = &self.parsed().segments;
        PresentSlices {
            segments,
            run: segments.partition_point(|s| s.end <= range.start),
            row: range.start,
            end: range.end,
            packed: None,
            packed_base: 0,
        }
    }
    fn selected_count(&self, rows: &Rows) -> Option<usize> {
        let whole = match rows {
            Rows::Range(range) => range.start == 0 && range.end == self.len,
            Rows::Mask { range, mask } => {
                range.start == 0 && range.end == self.len && mask.all_true()
            }
            Rows::Indices(_) => false,
        };
        if whole {
            // Full-source counts are immutable. Reuse the count already obtained by
            // rank/output preparation, or compute it once on actual count demand.
            // This neither creates run metadata nor expands a presence bitmap.
            return Some(*self.whole_count.get_or_init(|| {
                self.parsed.get().map_or_else(
                    || {
                        self.selected_count_uncached(rows)
                            .vortex_expect("full presence count is supported")
                    },
                    |parsed| parsed.present,
                )
            }));
        }
        if let Some(count) = self.selected_count_ready(rows) {
            return Some(count);
        }
        self.selected_count_uncached(rows)
    }

    fn selected_any(&self, rows: &Rows, target: bool) -> Option<bool> {
        let (range, mask) = match rows {
            Rows::Range(r) => (r.clone(), None),
            Rows::Mask { range, mask } => {
                if mask.all_false() {
                    return Some(false);
                }
                (range.clone(), mask.values().map(|m| m.bit_buffer()))
            }
            Rows::Indices(_) => return None,
        };
        if range.is_empty() {
            return Some(false);
        }
        if let Some(count) = self
            .whole_count
            .get()
            .copied()
            .or_else(|| self.parsed.get().map(|p| p.present))
        {
            if count == 0 {
                return Some(!target);
            }
            if count == self.len {
                return Some(target);
            }
            if range.start == 0 && range.end == self.len && mask.is_none() {
                return Some(true);
            }
        }
        if let Some(ready) = self.executed.get() {
            if let Some(scalar) = ready.as_constant() {
                return Some(scalar.as_bool().value()? == target);
            }
            if let Some(bits) = ready.as_opt::<Bool>() {
                return Some(words::any_bits(
                    bits.bit_buffer_view().slice(range),
                    mask,
                    target,
                ));
            }
        }
        if let Storage::Encoded {
            bytes,
            maximum: 1,
            encoding: Encoding::RLE,
        } = &self.storage
        {
            return Some(
                words::any(bytes, self.len, range, mask, target)
                    .vortex_expect("valid encoded presence bound"),
            );
        }
        // Legacy/higher-level streams retain their established checked decoder fallback.
        self.selected_count(rows).map(|count| {
            if target {
                count != 0
            } else {
                count != mask.map_or_else(|| range.len(), |m| m.true_count())
            }
        })
    }
    /// Reuse only results already obtained by a consumer. Do not prepare a bitmap,
    /// run index, mask-index vector or whole-source count for this shortcut.
    fn selected_count_ready(&self, rows: &Rows) -> Option<usize> {
        let (range, mask) = match rows {
            Rows::Range(range) => (range.clone(), None),
            Rows::Mask { range, mask } => {
                if mask.all_false() {
                    return Some(0);
                }
                (range.clone(), mask.values())
            }
            Rows::Indices(_) => return None,
        };
        let len = mask.map_or_else(|| range.len(), |m| m.true_count());
        if len == 0 {
            return Some(0);
        }
        if let Some(count) = self
            .whole_count
            .get()
            .copied()
            .or_else(|| self.parsed.get().map(|p| p.present))
        {
            if count == 0 {
                return Some(0);
            }
            if count == self.len {
                return Some(len);
            }
        }
        let ready = self.executed.get()?;
        if let Some(scalar) = ready.as_constant() {
            return Some(if scalar.as_bool().value() == Some(true) {
                len
            } else {
                0
            });
        }
        let ready = ready.as_opt::<Bool>()?;
        let present = ready.bit_buffer_view().slice(range);
        let Some(mask) = mask else {
            return Some(present.true_count());
        };
        if mask.true_count() <= present.len() / 64 {
            // Sparse selection reads only the required existing bits. Prefer an
            // already-cached index vector; otherwise visit set bits without allocating one.
            let mut count = 0;
            if let Some(indices) = mask.cached_indices() {
                count = indices.iter().filter(|&&i| present.value(i)).count();
            } else {
                mask.bit_buffer()
                    .for_each_set_index(|i| count += usize::from(present.value(i)));
            }
            Some(count)
        } else {
            // Dense selections use word AND/popcount without a filtered bitmap.
            let left = present.chunks();
            let right = mask.bit_buffer().chunks();
            Some(
                left.iter_padded()
                    .zip(right.iter_padded())
                    .map(|(p, s)| (p & s).count_ones() as usize)
                    .sum(),
            )
        }
    }
    fn selected_count_uncached(&self, rows: &Rows) -> Option<usize> {
        #[cfg(test)]
        self.raw_count_calls.fetch_add(1, Ordering::Relaxed);
        if let Storage::Encoded {
            bytes,
            maximum: 1,
            encoding: Encoding::RLE,
        } = &self.storage
        {
            let (range, mask) = match rows {
                Rows::Range(range) => (range.clone(), None),
                Rows::Mask { range, mask } => {
                    if mask.all_false() {
                        return Some(0);
                    }
                    (range.clone(), mask.values().map(|m| m.bit_buffer()))
                }
                Rows::Indices(_) => return None,
            };
            return Some(
                words::count(bytes, self.len, range, mask)
                    .vortex_expect("valid encoded presence count"),
            );
        }

        match rows {
            Rows::Range(range) => Some(self.rank(range.end) - self.rank(range.start)),
            Rows::Mask { range, mask } => {
                if mask.all_false() {
                    return Some(0);
                }
                if mask.all_true() {
                    return Some(self.rank(range.end) - self.rank(range.start));
                }
                // Count directly over borrowed words: no TRUE-span enumeration and
                // no selected bitmap. Constant encoded runs need only mask counts.
                let parsed = self.parsed();
                let selection = mask.to_bit_buffer();
                let mut run = parsed.segments.partition_point(|s| s.end <= range.start);
                let mut row = range.start;
                let mut count = 0usize;
                while row < range.end {
                    let segment = &parsed.segments[run];
                    let start = if run == 0 {
                        0
                    } else {
                        parsed.segments[run - 1].end
                    };
                    let end = segment.end.min(range.end);
                    let selected = selection
                        .as_view()
                        .slice(row - range.start..end - range.start);
                    count += match &segment.span {
                        Span::Repeat(false) => 0,
                        Span::Repeat(true) => selected.true_count(),
                        Span::Packed { bits, .. } => {
                            let present = bits.as_view().slice(row - start..end - start);
                            let left = present.chunks();
                            let right = selected.chunks();
                            left.iter_padded()
                                .zip(right.iter_padded())
                                .map(|(present, selected)| {
                                    (present & selected).count_ones() as usize
                                })
                                .sum::<usize>()
                        }
                    };
                    row = end;
                    run += 1;
                }
                Some(count)
            }
            Rows::Indices(_) => None,
        }
    }
    pub(in crate::pages) fn array(self: &Arc<Self>) -> ArrayRef {
        build_presence(Arc::clone(self), Rows::Range(0..self.len), self.len)
            .vortex_expect("nonnullable independent presence source")
    }
    pub(super) fn validity(self: &Arc<Self>) -> Validity {
        #[cfg(test)]
        if let Storage::Bitmap(bits) = &self.storage {
            return Validity::from(bits.clone());
        }
        Validity::Array(self.array())
    }
    pub(super) fn slice_validity(self: &Arc<Self>, range: Range<usize>) -> VortexResult<Validity> {
        let len = range.len();
        Ok(Validity::Array(build_presence(
            Arc::clone(self),
            Rows::Range(range),
            len,
        )?))
    }
    pub(super) fn selected_validity(
        self: &Arc<Self>,
        rows: Rows,
        len: usize,
    ) -> VortexResult<Validity> {
        build_presence(Arc::clone(self), rows, len).map(Validity::Array)
    }
    fn execute_selected(&self, range: Range<usize>, mask: Option<&Mask>) -> VortexResult<ArrayRef> {
        if let Some(ready) = self.executed.get() {
            let selected = ready.slice(range)?;
            return match mask {
                Some(mask) => selected.filter(mask.clone()),
                None => Ok(selected),
            };
        }
        let full = range.start == 0 && range.end == self.len && mask.is_none_or(Mask::all_true);
        let result = self.execute_uncached(range, mask)?;
        if full {
            // Only actual full-array execution publishes. Native Bool/Constant results
            // own bytes and have no reference back to Presence. First-use races may duplicate work.
            drop(self.executed.set(result.clone()));
        }
        Ok(result)
    }
    fn execute_uncached(&self, range: Range<usize>, mask: Option<&Mask>) -> VortexResult<ArrayRef> {
        let dtype = DType::Bool(Nullability::NonNullable);
        if range.is_empty() || mask.is_some_and(Mask::all_false) {
            return Ok(Canonical::empty(&dtype).into_array());
        }
        let parsed = self.parsed();
        let mut run = parsed.segments.partition_point(|s| s.end <= range.start);
        let len = mask.map_or_else(|| range.len(), Mask::true_count);
        // One packed span already is a native bitmap. Keep its bulk density-aware
        // compaction rather than walking individual selected ranges unnecessarily.
        if parsed.segments[run].end >= range.end {
            let start = if run == 0 {
                0
            } else {
                parsed.segments[run - 1].end
            };
            return match &parsed.segments[run].span {
                Span::Repeat(value) => Ok(ConstantArray::new(*value, len).into_array()),
                Span::Packed { bits, .. } => {
                    let array = BoolArray::new(
                        bits.slice(range.start - start..range.end - start),
                        Validity::NonNullable,
                    )
                    .into_array();
                    match mask.filter(|m| !m.all_true()) {
                        Some(mask) => <Bool as FilterReduce>::filter(array.as_::<Bool>(), mask)?
                            .ok_or_else(|| vortex_err!("native Boolean filter declined")),
                        None => Ok(array),
                    }
                }
            };
        }
        let mut output = BitBufferMut::with_capacity(len);
        let mut append = |selected: Range<usize>| {
            // Selection ranges and encoded runs are both ordered. Advance each cursor
            // monotonically, skipping unselected runs without decoding their payloads.
            while parsed.segments[run].end <= selected.start {
                run += 1;
            }
            let mut row = selected.start;
            while row < selected.end {
                let segment = &parsed.segments[run];
                let start = if run == 0 {
                    0
                } else {
                    parsed.segments[run - 1].end
                };
                let end = segment.end.min(selected.end);
                match &segment.span {
                    Span::Repeat(value) => output.append_n(*value, end - row),
                    Span::Packed { bits, .. } => {
                        output.append_buffer(&bits.slice(row - start..end - start))
                    }
                }
                row = end;
                if row == segment.end {
                    run += 1;
                }
            }
        };
        if let Some(mask) = mask.filter(|m| !m.all_true()) {
            for (start, end) in mask.to_bit_buffer().set_slices() {
                append(range.start + start..range.start + end);
            }
        } else {
            append(range);
        }
        vortex_ensure!(output.len() == len, "selected presence coverage");
        Ok(BoolArray::new(output.freeze(), Validity::NonNullable).into_array())
    }
}

fn packed_rank(bits: &BitBuffer, ranks: &OnceLock<Vec<usize>>, offset: usize) -> usize {
    let counts = ranks.get_or_init(|| {
        let mut counts = Vec::with_capacity(bits.len() / 512 + 1);
        let mut total = 0;
        for start in (0..=bits.len()).step_by(512) {
            counts.push(total);
            total += bits
                .as_view()
                .slice(start..(start + 512).min(bits.len()))
                .true_count();
        }
        counts
    });
    counts[offset / 512]
        + bits
            .as_view()
            .slice(offset / 512 * 512..offset)
            .true_count()
}

pub(in crate::pages) struct PresentSlices<'a> {
    segments: &'a [Segment],
    run: usize,
    row: usize,
    end: usize,
    packed: Option<BitSliceIterator<'a>>,
    packed_base: usize,
}
impl Iterator for PresentSlices<'_> {
    type Item = (usize, usize);
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(bits) = &mut self.packed {
                if let Some((a, b)) = bits.next() {
                    return Some((self.packed_base + a, self.packed_base + b));
                }
                self.packed = None;
            }
            if self.row >= self.end {
                return None;
            }
            let segment = &self.segments[self.run];
            let start = if self.run == 0 {
                0
            } else {
                self.segments[self.run - 1].end
            };
            let row = self.row;
            let end = segment.end.min(self.end);
            self.row = end;
            self.run += 1;
            match &segment.span {
                Span::Repeat(true) => return Some((row, end)),
                Span::Repeat(false) => {}
                Span::Packed { bits, .. } => {
                    self.packed = Some(bits.as_view().slice(row - start..end - start).set_slices());
                    self.packed_base = row;
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct PresenceData {
    identity: u64,
    source: Arc<Presence>,
    rows: RowSelection,
}
impl Display for PresenceData {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "encoded Parquet presence")
    }
}
impl ArrayHash for PresenceData {
    fn array_hash<H: Hasher>(&self, h: &mut H, _: EqMode) {
        self.identity.hash(h);
    }
}
impl ArrayEq for PresenceData {
    fn array_eq(&self, other: &Self, _: EqMode) -> bool {
        self.identity == other.identity
    }
}
#[derive(Clone, Debug)]
struct EncodedPresence;
fn presence_rows(a: ArrayView<'_, EncodedPresence>) -> Rows {
    match &a.data().rows {
        RowSelection::Range(r) => Rows::Range(r.clone()),
        RowSelection::Mask { range, mask } => Rows::Mask {
            range: range.clone(),
            mask: mask.clone(),
        },
        RowSelection::Indices => Rows::Indices(
            a.slots()[0]
                .as_ref()
                .vortex_expect("presence indices")
                .clone(),
        ),
    }
}
fn build_presence(source: Arc<Presence>, rows: Rows, len: usize) -> VortexResult<ArrayRef> {
    // Standard statistics describe this logical view. A whole-source count is not
    // transferable to an arbitrary selection, except when the source is constant.
    let count = source.whole_count.get().and_then(|&count| match &rows {
        Rows::Indices(_) => None,
        Rows::Range(r) if r.start == 0 && r.end == source.len => Some(count),
        Rows::Range(_) | Rows::Mask { .. } if count == 0 => Some(0),
        Rows::Range(_) | Rows::Mask { .. } if count == source.len => Some(len),
        _ => None,
    });
    let (rows, indices) = match rows {
        Rows::Range(r) => (RowSelection::Range(r), None),
        Rows::Mask { range, mask } => (RowSelection::Mask { range, mask }, None),
        Rows::Indices(a) => (RowSelection::Indices, Some(a)),
    };
    let nullable = indices.as_ref().is_some_and(|a| a.dtype().is_nullable());
    let validity = indices
        .as_ref()
        .map(|a| a.validity().map(|v| validity_to_child(&v, len)))
        .transpose()?
        .flatten();
    let array = Array::try_from_parts(ArrayParts::new(
        EncodedPresence,
        DType::Bool(Nullability::from(nullable)),
        len,
        PresenceData {
            identity: identity(),
            source,
            rows,
        },
        [indices, validity].into_iter().collect::<ArraySlots>(),
    ))
    .map(IntoArray::into_array)?;
    if let Some(count) = count {
        array
            .statistics()
            .set(Stat::Sum, Precision::exact(count as u64));
        if len != 0 {
            array
                .statistics()
                .set(Stat::Min, Precision::exact(count == len));
            array
                .statistics()
                .set(Stat::Max, Precision::exact(count != 0));
        }
    }
    Ok(array)
}
impl VTable for EncodedPresence {
    type TypedArrayData = PresenceData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.parquet.presence");
        *ID
    }
    fn validate(
        &self,
        _: &PresenceData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            matches!(dtype, DType::Bool(_)) && slots.len() == 2,
            "presence shape"
        );
        vortex_ensure!(
            slots[0]
                .as_ref()
                .is_none_or(|a| a.len() == len && a.dtype().is_int()),
            "presence integer coordinates"
        );
        vortex_ensure!(
            slots[1].as_ref().is_none_or(
                |a| a.len() == len && *a.dtype() == DType::Bool(Nullability::NonNullable)
            ),
            "presence index validity"
        );
        Ok(())
    }
    fn nbuffers(_: ArrayView<'_, Self>) -> usize {
        0
    }
    fn buffer(_: ArrayView<'_, Self>, _: usize) -> BufferHandle {
        vortex_panic!("presence owns retained page bytes")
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
    fn slot_name(_: ArrayView<'_, Self>, slot: usize) -> String {
        if slot == 0 {
            "positions"
        } else {
            "index_validity"
        }
        .to_owned()
    }
    fn execute(a: Array<Self>, _: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let source = &a.data().source;
        let result = match presence_rows(a.as_view()) {
            Rows::Range(range) => source.execute_selected(range, None)?,
            Rows::Mask { range, mask } => source.execute_selected(range, Some(&mask))?,
            Rows::Indices(_) => {
                let a = require_child!(a, a.slots()[0].as_ref().vortex_expect("presence positions"), 0 => Primitive);
                require_validity!(a, 1);
                let indices = a.slots()[0]
                    .as_ref()
                    .vortex_expect("presence indices")
                    .as_::<Primitive>();
                let validity =
                    child_to_validity(a.slots()[1].as_ref(), indices.dtype().nullability());
                let mask = ready_mask(&validity, a.len());
                let mut bits = BitBufferMut::with_capacity(a.len());
                match_each_integer_ptype!(indices.ptype(), |I| {
                    for (row, &value) in indices.as_slice::<I>().iter().enumerate() {
                        bits.append(mask.value(row) && a.data().source.value(source_row(value)?));
                    }
                });
                #[cfg(test)]
                a.data()
                    .source
                    .canonical_rows
                    .fetch_add(a.len() as u64, Ordering::Relaxed);
                return Ok(ExecutionResult::done(BoolArray::new(
                    bits.freeze(),
                    Validity::from_mask(mask, a.dtype().nullability()),
                )));
            }
        };
        Ok(ExecutionResult::done(result))
    }
}
impl ValidityVTable<EncodedPresence> for EncodedPresence {
    fn validity(a: ArrayView<'_, Self>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            a.slots()[1].as_ref(),
            a.dtype().nullability(),
        ))
    }
}
impl OperationsVTable<EncodedPresence> for EncodedPresence {
    type ProbeState = ();
    fn scalar_at(
        a: ArrayView<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let row = match presence_rows(a) {
            Rows::Range(range) => range.start + index,
            Rows::Mask { range, mask } => {
                range.start
                    + mask
                        .to_bit_buffer()
                        .select(index)
                        .vortex_expect("presence selected row")
            }
            Rows::Indices(indices) => {
                let value = indices.execute_scalar(index, ctx)?;
                if value.is_null() {
                    return Ok(Scalar::null(a.dtype().clone()));
                }
                usize::try_from(&value)?
            }
        };
        Scalar::from(a.data().source.value(row)).cast(a.dtype())
    }
}
impl SliceReduce for EncodedPresence {
    fn slice(a: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let rows = match presence_rows(a) {
            Rows::Range(old) => Rows::Range(old.start + range.start..old.start + range.end),
            Rows::Mask { range: old, mask } => {
                if range.is_empty() {
                    Rows::Range(old.start..old.start)
                } else {
                    let bits = mask.to_bit_buffer();
                    let start = bits
                        .select(range.start)
                        .vortex_expect("presence slice start");
                    let end = bits
                        .select(range.end - 1)
                        .vortex_expect("presence slice end")
                        + 1;
                    Rows::Mask {
                        range: old.start + start..old.start + end,
                        mask: mask.slice(start..end),
                    }
                }
            }
            Rows::Indices(indices) => Rows::Indices(indices.slice(range.clone())?),
        };
        build_presence(Arc::clone(&a.data().source), rows, range.len()).map(Some)
    }
}
impl SliceKernel for EncodedPresence {
    fn slice(
        a: ArrayView<'_, Self>,
        r: Range<usize>,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        <Self as SliceReduce>::slice(a, r)
    }
}
impl FilterReduce for EncodedPresence {
    fn filter(a: ArrayView<'_, Self>, mask: &Mask) -> VortexResult<Option<ArrayRef>> {
        let rows = match presence_rows(a) {
            Rows::Range(range) => Rows::Mask {
                range,
                mask: mask.clone(),
            },
            Rows::Mask { range, mask: old } => Rows::Mask {
                range,
                mask: old.intersect_by_rank(mask),
            },
            Rows::Indices(indices) => Rows::Indices(indices.filter(mask.clone())?),
        };
        build_presence(Arc::clone(&a.data().source), rows, mask.true_count()).map(Some)
    }
}
impl FilterKernel for EncodedPresence {
    fn filter(
        a: ArrayView<'_, Self>,
        m: &Mask,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        <Self as FilterReduce>::filter(a, m)
    }
}
impl TakeReduce for EncodedPresence {
    fn take(a: ArrayView<'_, Self>, indices: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        let rows = presence_rows(a);
        let positions = match &rows {
            Rows::Range(range) if range.start == 0 && range.end == a.data().source.len => {
                indices.clone()
            }
            _ => rows.array()?.take(indices.clone())?,
        };
        build_presence(
            Arc::clone(&a.data().source),
            Rows::Indices(positions),
            indices.len(),
        )
        .map(Some)
    }
}
impl TakeExecute for EncodedPresence {
    fn take(
        a: ArrayView<'_, Self>,
        indices: &ArrayRef,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        <Self as TakeReduce>::take(a, indices)
    }
}
#[derive(Debug)]
struct PresenceSum;
impl DynAggregateKernel for PresenceSum {
    fn aggregate(
        &self,
        function: &AggregateFnRef,
        array: &ArrayRef,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !function.is::<Sum>() || array.dtype().is_nullable() {
            return Ok(None);
        }
        let Some(array) = array.as_opt::<EncodedPresence>() else {
            return Ok(None);
        };
        Ok(array
            .data()
            .source
            .selected_count(&presence_rows(array))
            .map(|count| Scalar::primitive(count as u64, Nullability::Nullable)))
    }
}
#[derive(Debug)]
struct PresenceBounds;
impl DynAggregateKernel for PresenceBounds {
    fn aggregate(
        &self,
        function: &AggregateFnRef,
        array: &ArrayRef,
        _: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if array.dtype().is_nullable() {
            return Ok(None);
        }
        let Some(a) = array.as_opt::<EncodedPresence>() else {
            return Ok(None);
        };
        let dtype = function
            .return_dtype(array.dtype())
            .vortex_expect("Boolean bound dtype");
        if array.is_empty() {
            return Ok(Some(Scalar::null(dtype)));
        }
        let rows = presence_rows(a);
        let source = &a.data().source;
        let read = |target| source.selected_any(&rows, target);
        let value = if function.is::<Max>() {
            read(true).map(|v| Scalar::bool(v, Nullability::Nullable))
        } else if function.is::<Min>() {
            read(false).map(|v| Scalar::bool(!v, Nullability::Nullable))
        } else if function.is::<MinMax>() {
            read(true).zip(read(false)).map(|(t, f)| {
                Scalar::struct_(
                    dtype,
                    vec![
                        Scalar::bool(!f, Nullability::NonNullable),
                        Scalar::bool(t, Nullability::NonNullable),
                    ],
                )
            })
        } else {
            None
        };
        Ok(value)
    }
}
pub(super) fn register(session: &VortexSession) {
    session.aggregate_fns().register_aggregate_kernel(
        EncodedPresence.id(),
        Some(Sum.id()),
        &PresenceSum,
    );
    for function in [Max.id(), Min.id(), MinMax.id()] {
        session.aggregate_fns().register_aggregate_kernel(
            EncodedPresence.id(),
            Some(function),
            &PresenceBounds,
        );
    }
    let k = session.kernels();
    k.register_reduce_parent_rule(Slice, EncodedPresence, &SliceReduceAdaptor(EncodedPresence));
    k.register_execute_parent_kernel(
        Slice.id(),
        EncodedPresence,
        SliceExecuteAdaptor(EncodedPresence),
    );
    k.register_reduce_parent_rule(
        Filter,
        EncodedPresence,
        &FilterReduceAdaptor(EncodedPresence),
    );
    k.register_execute_parent_kernel(
        Filter.id(),
        EncodedPresence,
        FilterExecuteAdaptor(EncodedPresence),
    );
    k.register_reduce_parent_rule(Dict, EncodedPresence, &TakeReduceAdaptor(EncodedPresence));
    k.register_execute_parent_kernel(
        Dict.id(),
        EncodedPresence,
        TakeExecuteAdaptor(EncodedPresence),
    );
}

#[cfg(test)]
mod tests {
    use parquet::encodings::rle::RleEncoder;
    use vortex::VortexSessionDefault;
    use vortex::array::VortexSessionExecute;
    use vortex::array::stats::StatsProviderExt;

    use super::*;

    fn session() -> VortexSession {
        let s = VortexSession::default();
        super::super::register(&s);
        s
    }

    #[test]
    fn metadata_uniformity_answers_ranks_values_and_spans_without_levels() {
        for value in [false, true] {
            let len = 513;
            let mut encoder = RleEncoder::new(1, 1024);
            for _ in 0..len {
                encoder.put(u64::from(value));
            }
            let source = Presence::encoded(
                Bytes::copy_from_slice(encoder.flush_buffer()),
                len,
                1,
                Encoding::RLE,
            )
            .with_present_count(if value { len } else { 0 });
            assert_eq!(source.present(), if value { len } else { 0 });
            for row in [0, 1, 63, 64, 512] {
                assert_eq!(source.rank(row), if value { row } else { 0 });
                assert_eq!(source.value(row), value);
            }
            assert!(source.parsed.get().is_none());
            assert_eq!(
                source.slices(5..501).collect::<Vec<_>>(),
                if value { vec![(5, 501)] } else { vec![] }
            );
            assert!(
                matches!(source.parsed.get().unwrap().segments[0].span, Span::Repeat(v) if v == value)
            );
        }
    }

    #[test]
    fn canonical_presence_does_not_require_an_exact_count_prepass() {
        let s = session();
        let (source, expected) = mixed();
        let actual = source
            .array()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(actual.to_bit_buffer().iter().collect::<Vec<_>>(), expected);
        assert_eq!(source.raw_count_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_known_mixed_count_prepares_code_headers_without_parsing_levels() {
        let (source, expected) = mixed();
        let count = expected.iter().filter(|&&v| v).count();
        let source = Arc::new(Arc::try_unwrap(source).unwrap().with_present_count(count));
        let mut codes = RleEncoder::new(1, 128);
        for _ in 0..count {
            codes.put(1);
        }
        let array = codes_with_presence(
            Bytes::copy_from_slice(codes.flush_buffer()),
            1,
            expected.len(),
            2,
            Some(Arc::clone(&source)),
            true,
        )
        .unwrap();
        assert!(array.as_::<HybridCodes>().data().source.index().is_some());
        assert!(shares_presence(&array, &source));
        assert!(source.parsed.get().is_none());
        for row in 0..expected.len() {
            assert_eq!(
                source.rank_if_present(row),
                expected[row].then(|| expected[..row].iter().filter(|&&v| v).count())
            );
        }
    }

    #[test]
    fn standard_bound_kernels_keep_mixed_presence_encoded() {
        let s = session();
        let (source, _) = mixed();
        let a = source.array();
        let validity = Validity::Array(a.clone());
        assert_eq!(
            summary::prepare_bound(&validity, a.len(), false, &mut s.create_execution_ctx())
                .unwrap(),
            Some(true)
        );
        assert_eq!(
            summary::prepare_bound(&validity, a.len(), true, &mut s.create_execution_ctx())
                .unwrap(),
            Some(false)
        );
        assert_eq!(
            a.statistics().get_as::<bool>(Stat::Max),
            Precision::exact(true)
        );
        assert_eq!(
            a.statistics().get_as::<bool>(Stat::Min),
            Precision::exact(false)
        );
        assert!(!matches!(
            a.statistics().get(Stat::Sum),
            Precision::Exact(_)
        ));
        assert!(source.parsed.get().is_none());
        assert!(source.executed.get().is_none());
    }
    fn mixed() -> (Arc<Presence>, Vec<bool>) {
        let bytes = Bytes::from(vec![16, 1, 5, 0x5a, 0xe4, 10, 0, 3, 0xfd]);
        let expected: Vec<_> = [true; 8]
            .into_iter()
            .chain((0..16).map(|i| [0x5au8, 0xe4][i / 8] & (1 << (i % 8)) != 0))
            .chain([false; 5])
            .chain([true, false, true])
            .collect();
        (
            Arc::new(Presence::encoded(bytes, expected.len(), 1, Encoding::RLE)),
            expected,
        )
    }
    #[test]
    fn construction_and_selected_array_keep_encoded_levels_untouched() {
        let s = session();
        let (source, expected) = mixed();
        let array = source
            .array()
            .slice(3..31)
            .unwrap()
            .filter(Mask::from_indices(28, [0, 6, 8, 14, 22, 27]))
            .unwrap()
            .execute_until::<EncodedPresence>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(array.is::<EncodedPresence>());
        assert!(
            source.parsed.get().is_none(),
            "construction and selection must not parse/decode levels"
        );
        let actual = array
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(
            actual.to_bit_buffer().iter().collect::<Vec<_>>(),
            [0, 6, 8, 14, 22, 27].map(|i| expected[3 + i])
        );
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }
    #[test]
    fn rank_and_spans_borrow_packed_bytes_without_a_decoded_presence_array() {
        let (source, expected) = mixed();
        for row in 0..=expected.len() {
            assert_eq!(
                source.rank(row),
                expected[..row].iter().filter(|&&b| b).count()
            );
            if row < expected.len() {
                assert_eq!(source.value(row), expected[row]);
            }
        }
        let actual = source
            .slices(5..31)
            .flat_map(|(a, b)| a..b)
            .collect::<Vec<_>>();
        assert_eq!(actual, (5..31).filter(|&i| expected[i]).collect::<Vec<_>>());
        let Storage::Encoded { bytes, .. } = &source.storage else {
            unreachable!()
        };
        for segment in &source.parsed().segments {
            if let Span::Packed { bits, .. } = &segment.span {
                let offset = (bits.inner().as_ptr() as usize) - (bytes.as_ptr() as usize);
                assert!(offset < bytes.len());
                assert_eq!(bits.inner().as_ptr(), bytes[offset..].as_ptr());
            }
        }
    }
    #[test]
    fn nullable_signed_duplicate_take_reads_only_the_requested_presence_positions() {
        let s = session();
        let (source, expected) = mixed();
        let indices =
            PrimitiveArray::from_option_iter([Some(13i16), None, Some(0), Some(13), Some(27)])
                .into_array();
        let array = source
            .array()
            .take(indices)
            .unwrap()
            .execute_until::<EncodedPresence>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(source.parsed.get().is_none());
        let actual = array
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(actual.dtype(), &DType::Bool(Nullability::Nullable));
        let valid = actual
            .validity()
            .unwrap()
            .execute_mask(5, &mut s.create_execution_ctx())
            .unwrap();
        let expected = [
            Some(expected[13]),
            None,
            Some(expected[0]),
            Some(expected[13]),
            Some(expected[27]),
        ];
        for (row, value) in expected.into_iter().enumerate() {
            assert_eq!(valid.value(row), value.is_some());
            if let Some(value) = value {
                assert_eq!(actual.to_bit_buffer().value(row), value);
            }
        }
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 5);
    }
    #[test]
    fn writer_streams_and_prefixes_preserve_rank_and_alias_tails() {
        for len in [0, 1, 7, 8, 9, 63, 64, 65, 511, 512, 513, 4097] {
            let expected = (0..len)
                .map(|i| i % 147 < 100 && i % 17 != 0)
                .collect::<Vec<_>>();
            let mut writer = RleEncoder::new(1, len * 2 + 64);
            for &value in &expected {
                writer.put(u64::from(value));
            }
            let bytes = Bytes::copy_from_slice(writer.flush_buffer());
            for prefix in [0, len / 2, len] {
                let source = Presence::encoded(bytes.clone(), prefix, 1, Encoding::RLE);
                assert!(source.parsed.get().is_none());
                for row in 0..=prefix {
                    assert_eq!(
                        source.rank(row),
                        expected[..row].iter().filter(|&&v| v).count()
                    );
                }
                let rows = source
                    .slices(0..prefix)
                    .flat_map(|(a, b)| a..b)
                    .collect::<Vec<_>>();
                assert_eq!(
                    rows,
                    (0..prefix).filter(|&i| expected[i]).collect::<Vec<_>>()
                );
            }
        }
        let source = Presence::encoded(Bytes::from(vec![5, 0x96]), 5, 1, Encoding::RLE);
        assert_eq!(
            (0..5).map(|i| source.value(i)).collect::<Vec<_>>(),
            [false, true, true, false, true]
        );
    }
    #[test]
    fn executed_single_packed_slice_aliases_the_original_payload() {
        let s = session();
        let bytes = Bytes::from(vec![5, 0x5a, 0xe4]);
        let pointer = bytes[1..].as_ptr();
        let source = Arc::new(Presence::encoded(bytes, 13, 1, Encoding::RLE));
        let sliced = source.array().slice(3..12).unwrap();
        assert!(source.parsed.get().is_none());
        let actual = sliced
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        let bits = actual.to_bit_buffer();
        assert_eq!(bits.inner().as_ptr(), pointer);
        assert_eq!(bits.offset(), 3);
        let expected = (3..12)
            .map(|i| [0x5au8, 0xe4][i / 8] & (1 << (i % 8)) != 0)
            .collect::<Vec<_>>();
        assert_eq!(bits.iter().collect::<Vec<_>>(), expected);
    }
    #[test]
    fn take_after_filtered_slice_preserves_the_selected_coordinate_domain() {
        let s = session();
        let (source, expected) = mixed();
        let selected = [0, 3, 9, 14, 23];
        let array = source
            .array()
            .slice(5..31)
            .unwrap()
            .filter(Mask::from_indices(26, selected))
            .unwrap()
            .take(PrimitiveArray::from_iter([4u8, 1, 4, 0]).into_array())
            .unwrap()
            .execute_until::<EncodedPresence>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(source.parsed.get().is_none());
        let actual = array
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(
            actual.to_bit_buffer().iter().collect::<Vec<_>>(),
            [4, 1, 4, 0].map(|i| expected[5 + selected[i]])
        );
    }
    #[test]
    fn whole_result_is_reused_only_after_an_actual_whole_execution() {
        let s = session();
        let (source, expected) = mixed();
        let selected = source.array().slice(5..15).unwrap();
        assert!(source.executed.get().is_none());
        selected
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(
            source.executed.get().is_none(),
            "selected execution cannot expand/cache the full source"
        );
        source.rank(17);
        assert!(
            source.executed.get().is_none(),
            "rank metadata is not a decoded presence array"
        );
        let full = source
            .array()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(full.to_bit_buffer().iter().collect::<Vec<_>>(), expected);
        let cached = source.executed.get().unwrap().as_::<Bool>().to_bit_buffer();
        assert_eq!(
            full.to_bit_buffer().inner().as_ptr(),
            cached.inner().as_ptr()
        );
        let sliced = source
            .array()
            .slice(3..27)
            .unwrap()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(
            sliced.to_bit_buffer().inner().as_ptr(),
            cached.inner().as_ptr()
        );
        assert_eq!(
            sliced.to_bit_buffer().iter().collect::<Vec<_>>(),
            expected[3..27]
        );
        let filtered = source
            .array()
            .slice(3..27)
            .unwrap()
            .filter(Mask::from_indices(24, [0, 3, 7, 19, 23]))
            .unwrap()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(
            filtered.to_bit_buffer().iter().collect::<Vec<_>>(),
            [0, 3, 7, 19, 23].map(|i| expected[3 + i])
        );
    }
    #[test]
    fn arbitrary_take_cannot_publish_a_whole_presence_bitmap() {
        let s = session();
        let (source, expected) = mixed();
        let actual = source
            .array()
            .take(PrimitiveArray::from_iter([27u8, 0, 13, 27]).into_array())
            .unwrap()
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(
            actual.to_bit_buffer().iter().collect::<Vec<_>>(),
            [27, 0, 13, 27].map(|i| expected[i])
        );
        assert!(source.executed.get().is_none());
    }
    #[test]
    fn count_goal_keeps_selected_presence_encoded() {
        use vortex::array::aggregate_fn::fns::sum::sum;
        let s = session();
        let (source, expected) = mixed();
        let selected = [0, 3, 7, 13, 19, 23];
        let array = source
            .array()
            .slice(5..31)
            .unwrap()
            .filter(Mask::from_indices(26, selected))
            .unwrap();
        let oracle = selected.iter().filter(|&&i| expected[5 + i]).count();
        assert_eq!(
            sum(&array, &mut s.create_execution_ctx())
                .unwrap()
                .as_primitive()
                .typed_value::<u64>(),
            Some(oracle as u64)
        );
        let counted = array
            .execute_until::<EncodedPresence>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(counted.is::<EncodedPresence>());
        assert!(source.executed.get().is_none());
        assert!(
            source.parsed.get().is_none(),
            "count must not allocate per-run descriptors"
        );
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
        let actual = counted
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(
            actual.to_bit_buffer().iter().collect::<Vec<_>>(),
            selected.map(|i| expected[5 + i])
        );
    }
    #[test]
    fn native_sum_uses_encoded_presence_without_a_bitmap() {
        use vortex::array::aggregate_fn::fns::sum::sum;
        let s = session();
        let (source, expected) = mixed();
        let array = source.array();
        assert!(!matches!(
            array.statistics().get(Stat::Sum),
            Precision::Exact(_)
        ));
        let count = sum(&array, &mut s.create_execution_ctx()).unwrap();
        assert_eq!(
            count.as_primitive().typed_value::<u64>(),
            Some(expected.iter().filter(|&&v| v).count() as u64)
        );
        assert!(source.executed.get().is_none());
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }
    #[test]
    fn dictionary_preparation_keeps_code_validity_encoded() {
        let s = session();
        let (source, expected) = mixed();
        let count = expected.iter().filter(|&&v| v).count();
        let mut writer = RleEncoder::new(1, 64);
        for _ in 0..count {
            writer.put(0);
        }
        let bytes = Bytes::copy_from_slice(writer.flush_buffer());
        let codes =
            codes_with_presence(bytes, 1, expected.len(), 2, Some(Arc::clone(&source)), true)
                .unwrap();
        let values = BoolArray::from_iter([true, false])
            .into_array()
            .not()
            .unwrap();
        let dict = DictArray::try_new(codes.clone(), values)
            .unwrap()
            .into_array();
        let prepared = prepare::prepare(&codes, &dict)
            .unwrap()
            .execute_until::<Dict>(&mut s.create_execution_ctx())
            .unwrap();
        let validity = prepared.as_::<Dict>().codes().validity().unwrap();
        assert!(validity.as_array().unwrap().is::<EncodedPresence>());
        assert!(source.executed.get().is_none());
        assert_eq!(
            summary::cached_bound(&validity, expected.len(), false),
            Some(true)
        );
        let actual = prepared
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        let validity = actual
            .validity()
            .unwrap()
            .execute_mask(expected.len(), &mut s.create_execution_ctx())
            .unwrap();
        for (row, &present) in expected.iter().enumerate() {
            assert_eq!(validity.value(row), present);
            if present {
                assert!(!actual.to_bit_buffer().value(row));
            }
        }
    }
    #[test]
    fn counted_all_present_slice_casts_codes_without_bitmap_or_code_expansion() {
        let s = session();
        let (source, expected) = mixed();
        let count = expected.iter().filter(|&&v| v).count();
        let mut writer = RleEncoder::new(1, 64);
        for _ in 0..count {
            writer.put(0);
        }
        let codes = codes_with_presence(
            Bytes::copy_from_slice(writer.flush_buffer()),
            1,
            expected.len(),
            2,
            Some(Arc::clone(&source)),
            true,
        )
        .unwrap()
        .slice(0..8)
        .unwrap()
        .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
        .unwrap();
        let valid = codes.validity().unwrap();
        assert_eq!(
            summary::prepare_bound(&valid, codes.len(), true, &mut s.create_execution_ctx())
                .unwrap(),
            Some(true)
        );
        let cast = codes
            .cast(DType::Primitive(PType::U16, Nullability::NonNullable))
            .unwrap()
            .execute_until::<HybridCodes>(&mut s.create_execution_ctx())
            .unwrap();
        assert!(cast.is::<HybridCodes>());
        assert!(!cast.dtype().is_nullable());
        assert!(source.executed.get().is_none());
        assert_eq!(
            cast.as_::<HybridCodes>()
                .data()
                .source
                .canonical_rows
                .load(Ordering::Relaxed),
            0
        );
    }
    #[test]
    fn encoded_word_count_matches_offset_masks_at_sparse_and_dense_densities() {
        use vortex::array::aggregate_fn::fns::sum::sum;
        let s = session();
        for len in [65, 129, 513, 4099] {
            let expected = (0..len)
                .map(|i| i % 193 < 133 && i % 17 != 4)
                .collect::<Vec<_>>();
            let mut writer = RleEncoder::new(1, len * 2 + 64);
            for &value in &expected {
                writer.put(u64::from(value));
            }
            let bytes = Bytes::copy_from_slice(writer.flush_buffer());
            for offset in [1, 5, 13] {
                for period in [2, 7, 31, 4096] {
                    for dense in [false, true] {
                        let source =
                            Arc::new(Presence::encoded(bytes.clone(), len, 1, Encoding::RLE));
                        let start = 5;
                        let end = len - 3;
                        let width = end - start;
                        let buffer = BitBuffer::from_iter(
                            (0..width + offset).map(|i| (i % period != 1) == dense),
                        )
                        .slice(offset..offset + width);
                        let mask = Mask::from(buffer);
                        let oracle = (0..width)
                            .filter(|&i| mask.value(i) && expected[start + i])
                            .count();
                        let array = source
                            .array()
                            .slice(start..end)
                            .unwrap()
                            .filter(mask)
                            .unwrap();
                        let actual = sum(&array, &mut s.create_execution_ctx()).unwrap();
                        assert_eq!(
                            actual.as_primitive().typed_value::<u64>(),
                            Some(oracle as u64),
                            "len={len},offset={offset},period={period},dense={dense}"
                        );
                        assert!(source.executed.get().is_none());
                        assert!(
                            source.parsed.get().is_none(),
                            "count-only path retains raw bytes without run descriptors"
                        );
                        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
                    }
                }
            }
        }
    }
    #[test]
    fn mixed_runs_and_offset_masks_merge_without_intermediate_fragment_bitmaps() {
        let s = session();
        for len in [65, 129, 1025, 4099] {
            let expected = (0..len)
                .map(|i| i % 193 < 133 && i % 17 != 4)
                .collect::<Vec<_>>();
            let mut writer = RleEncoder::new(1, len * 2 + 64);
            for &value in &expected {
                writer.put(u64::from(value));
            }
            let bytes = Bytes::copy_from_slice(writer.flush_buffer());
            for (period, dense) in [2, 7, 31, 4096]
                .into_iter()
                .flat_map(|period| [false, true].map(|dense| (period, dense)))
            {
                let source = Arc::new(Presence::encoded(bytes.clone(), len, 1, Encoding::RLE));
                let start = 5;
                let end = len - 3;
                let original_mask =
                    Mask::from_iter((0..len + 9).map(|i| (i % period != 1) == dense));
                let mask = original_mask.slice(3..3 + end - start);
                let selected = source
                    .array()
                    .slice(start..end)
                    .unwrap()
                    .filter(mask.clone())
                    .unwrap();
                assert!(source.parsed.get().is_none());
                let actual = selected
                    .execute::<BoolArray>(&mut s.create_execution_ctx())
                    .unwrap();
                let oracle = (0..end - start)
                    .filter(|&i| mask.value(i))
                    .map(|i| expected[start + i])
                    .collect::<Vec<_>>();
                assert_eq!(
                    actual.to_bit_buffer().iter().collect::<Vec<_>>(),
                    oracle,
                    "len={len} period={period} dense={dense}"
                );
                assert!(
                    source.executed.get().is_none(),
                    "sparse/partial output must not publish a full decoded source"
                );
            }
        }
    }
    #[test]
    fn partial_counts_reuse_actual_full_execution_at_sparse_and_dense_masks() {
        use vortex::array::aggregate_fn::fns::sum::sum;
        let s = session();
        for len in [65, 129, 513, 4099] {
            let expected = (0..len)
                .map(|i| i % 193 < 133 && i % 17 != 4)
                .collect::<Vec<_>>();
            let mut writer = RleEncoder::new(1, len * 2 + 64);
            for &value in &expected {
                writer.put(u64::from(value));
            }
            let source = Arc::new(Presence::encoded(
                Bytes::copy_from_slice(writer.flush_buffer()),
                len,
                1,
                Encoding::RLE,
            ));
            source
                .array()
                .execute::<BoolArray>(&mut s.create_execution_ctx())
                .unwrap();
            assert!(source.executed.get().is_some());
            let calls = source.raw_count_calls.load(Ordering::Relaxed);
            for offset in [1, 5, 13] {
                for period in [2, 7, 97, 4096] {
                    for dense in [false, true] {
                        for cached_indices in [false, true] {
                            let range = 5..len - 3;
                            let bits = BitBuffer::from_iter(
                                (0..offset + range.len()).map(|i| (i % period != 1) == dense),
                            )
                            .slice(offset..offset + range.len());
                            let mask = Mask::from(bits);
                            if cached_indices {
                                let _ = mask.indices();
                            }
                            let oracle = (0..range.len())
                                .filter(|&i| mask.value(i) && expected[range.start + i])
                                .count();
                            // Direct helper assertion pins this particular reuse route;
                            // the real array sum below checks its aggregate registration.
                            assert_eq!(
                                source.selected_count_ready(&Rows::Mask {
                                    range: range.clone(),
                                    mask: mask.clone(),
                                }),
                                Some(oracle)
                            );
                            let array = source.array().slice(range).unwrap().filter(mask).unwrap();
                            let actual = sum(&array, &mut s.create_execution_ctx()).unwrap();
                            assert_eq!(
                                actual.as_primitive().typed_value::<u64>(),
                                Some(oracle as u64)
                            );
                            assert_eq!(source.raw_count_calls.load(Ordering::Relaxed), calls);
                        }
                    }
                }
            }
            let range = 7..len - 1;
            assert_eq!(
                source.selected_count(&Rows::Range(range.clone())),
                Some(expected[range].iter().filter(|&&v| v).count())
            );
            assert_eq!(source.raw_count_calls.load(Ordering::Relaxed), calls);
        }
    }
    #[test]
    fn uniform_source_counts_answer_partial_masks_without_execution_or_parsing() {
        let len = 1025;
        for value in [false, true] {
            let mut writer = RleEncoder::new(1, 64);
            for _ in 0..len {
                writer.put(u64::from(value));
            }
            let source = Presence::encoded(
                Bytes::copy_from_slice(writer.flush_buffer()),
                len,
                1,
                Encoding::RLE,
            );
            assert_eq!(
                source.selected_count(&Rows::Range(0..len)),
                Some(if value { len } else { 0 })
            );
            for mask in [
                Mask::new_false(len - 13),
                Mask::new_true(len - 13),
                Mask::from_iter((0..len - 13).map(|i| i % 17 == 3)),
            ] {
                assert_eq!(
                    source.selected_count(&Rows::Mask {
                        range: 5..len - 8,
                        mask: mask.clone(),
                    }),
                    Some(if value { mask.true_count() } else { 0 })
                );
            }
            assert_eq!(source.raw_count_calls.load(Ordering::Relaxed), 1);
            assert!(source.parsed.get().is_none());
            assert!(source.executed.get().is_none());
        }
    }
    #[test]
    fn unknown_partial_counts_keep_raw_source_without_creating_reuse_state() {
        let (source, expected) = mixed();
        let range = 5..31;
        let mask = Mask::from_indices(range.len(), [0, 1, 3, 7, 19]);
        let oracle = (0..range.len())
            .filter(|&i| mask.value(i) && expected[range.start + i])
            .count();
        let rows = Rows::Mask { range, mask };
        assert_eq!(source.selected_count_ready(&rows), None);
        assert_eq!(source.selected_count(&rows), Some(oracle));
        assert_eq!(source.raw_count_calls.load(Ordering::Relaxed), 1);
        assert!(source.whole_count.get().is_none());
        assert!(source.parsed.get().is_none());
        assert!(source.executed.get().is_none());
    }
    #[test]
    fn metadata_populates_native_statistics_without_decoding_levels() {
        use vortex::array::matcher::Matcher;
        let (source, expected) = mixed();
        let count = expected.iter().filter(|&&v| v).count();
        let source = Arc::try_unwrap(source).unwrap().with_present_count(count);
        let source = Arc::new(source);
        let full = source.array();
        assert_eq!(
            full.statistics().get_as::<usize>(Stat::Sum),
            Precision::exact(count)
        );
        assert_eq!(
            full.statistics().get_as::<bool>(Stat::Min),
            Precision::exact(false)
        );
        assert_eq!(
            full.statistics().get_as::<bool>(Stat::Max),
            Precision::exact(true)
        );
        let selected = full
            .slice(5..31)
            .unwrap()
            .filter(Mask::from_indices(26, [0, 1, 3, 7, 19]))
            .unwrap();
        assert!(
            !matches!(selected.statistics().get(Stat::Sum), Precision::Exact(_)),
            "whole-page mixed count cannot be transferred to a selected view"
        );
        assert!(source.parsed.get().is_none());
        assert!(source.executed.get().is_none());
        assert_eq!(source.raw_count_calls.load(Ordering::Relaxed), 0);
        for value in [false, true] {
            let len = 32;
            let mut writer = RleEncoder::new(1, 64);
            for _ in 0..len {
                writer.put(u64::from(value));
            }
            let source = Presence::encoded(
                Bytes::copy_from_slice(writer.flush_buffer()),
                len,
                1,
                Encoding::RLE,
            );
            let source = Arc::new(source.with_present_count(if value { len } else { 0 }));
            let selected = source
                .array()
                .slice(5..31)
                .unwrap()
                .filter(Mask::from_indices(26, [0, 1, 3, 7, 19]))
                .unwrap()
                .execute_until::<summary::CountReady>(&mut session().create_execution_ctx())
                .unwrap();
            assert_eq!(
                summary::CountReady::try_match(&selected),
                Some(if value { 5usize } else { 0 })
            );
            assert!(source.parsed.get().is_none());
            assert!(source.executed.get().is_none());
        }
    }
    #[test]
    fn whole_count_is_shared_by_new_views_without_contaminating_selected_counts() {
        use vortex::array::aggregate_fn::fns::sum::sum;
        let s = session();
        let (source, expected) = mixed();
        let mask = Mask::from_indices(26, [0, 1, 3, 7, 19]);
        let selected = source
            .array()
            .slice(5..31)
            .unwrap()
            .filter(mask.clone())
            .unwrap();
        let selected_expected = (0..26)
            .filter(|&i| mask.value(i) && expected[5 + i])
            .count();
        let count = |array: &ArrayRef| {
            sum(array, &mut s.create_execution_ctx())
                .unwrap()
                .as_primitive()
                .typed_value::<u64>()
                .unwrap()
        };
        assert_eq!(count(&selected), selected_expected as u64);
        assert!(source.whole_count.get().is_none());
        let full_expected = expected.iter().filter(|&&b| b).count();
        for _ in 0..3 {
            // New array identities share only the immutable page-local source.
            assert_eq!(count(&source.array()), full_expected as u64);
            assert_eq!(count(&selected), selected_expected as u64);
        }
        assert_eq!(source.whole_count.get(), Some(&full_expected));
        assert!(source.parsed.get().is_none());
        assert!(source.executed.get().is_none());
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }
    #[test]
    fn whole_count_reuses_existing_rank_summary_without_bitmap_execution() {
        use vortex::array::aggregate_fn::fns::sum::sum;
        let s = session();
        let (source, expected) = mixed();
        let row = expected.len() / 2;
        assert_eq!(
            source.rank(row),
            expected[..row].iter().filter(|&&b| b).count()
        );
        assert!(source.parsed.get().is_some());
        assert!(source.whole_count.get().is_none());
        let full_expected = expected.iter().filter(|&&b| b).count();
        assert_eq!(
            sum(&source.array(), &mut s.create_execution_ctx())
                .unwrap()
                .as_primitive()
                .typed_value::<u64>(),
            Some(full_expected as u64)
        );
        assert_eq!(source.whole_count.get(), Some(&full_expected));
        assert!(source.executed.get().is_none());
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }
    #[test]
    fn higher_definition_levels_defer_equality_decoding_to_execution() {
        let s = session();
        let source = Arc::new(Presence::encoded(
            Bytes::from_static(&[2, 0, 2, 1, 2, 2, 2, 3]),
            4,
            3,
            Encoding::RLE,
        ));
        let array = source.array();
        assert!(source.parsed.get().is_none());
        let actual = array
            .execute::<BoolArray>(&mut s.create_execution_ctx())
            .unwrap();
        assert_eq!(
            actual.to_bit_buffer().iter().collect::<Vec<_>>(),
            [false, false, false, true]
        );
    }
}
