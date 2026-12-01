// SPDX-License-Identifier: Apache-2.0

//! Sequential one-bit hybrid input, batched across encoded-run boundaries.
//! Only fixed-size word scratch is decoded; the owning presence array retains page bytes.

use std::ops::Range;

use vortex::buffer::BitBuffer;
use vortex::buffer::BitBufferView;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;

use crate::pages::hybrid_codes::read_header;

const BATCH_WORDS: usize = 32;

#[derive(Debug)]
enum Run {
    Empty,
    Repeated {
        value: bool,
        remaining: usize,
    },
    Packed {
        start: usize,
        bit: usize,
        remaining: usize,
    },
}
struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
    remaining: usize,
    run: Run,
    #[cfg(test)]
    words: usize,
}
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], len: usize) -> Self {
        Self {
            bytes,
            offset: 0,
            remaining: len,
            run: Run::Empty,
            #[cfg(test)]
            words: 0,
        }
    }
    #[inline]
    fn prepare(&mut self) -> VortexResult<()> {
        let available = match self.run {
            Run::Empty => 0,
            Run::Repeated { remaining, .. } | Run::Packed { remaining, .. } => remaining,
        };
        if available > 0 {
            return Ok(());
        }
        vortex_ensure!(self.remaining > 0, "read past logical presence length");
        let mut input = &self.bytes[self.offset..];
        let header =
            read_header(&mut input).ok_or_else(|| vortex_err!("truncated presence header"))?;
        self.offset = self.bytes.len() - input.len();
        let count = usize::try_from(header >> 1)?;
        vortex_ensure!(count > 0, "empty presence run");
        self.run = if header & 1 == 0 {
            let value = *input
                .first()
                .ok_or_else(|| vortex_err!("truncated repeated presence"))?
                == 1;
            self.offset += 1;
            Run::Repeated {
                value,
                remaining: count.min(self.remaining),
            }
        } else {
            let count = count
                .checked_mul(8)
                .ok_or_else(|| vortex_err!("presence length overflow"))?
                .min(self.remaining);
            let bytes = count.div_ceil(8);
            vortex_ensure!(bytes <= input.len(), "truncated packed presence");
            let start = self.offset;
            self.offset += bytes;
            Run::Packed {
                start,
                bit: 0,
                remaining: count,
            }
        };
        Ok(())
    }
    #[inline]
    fn skip(&mut self, mut count: usize) -> VortexResult<()> {
        vortex_ensure!(count <= self.remaining, "presence skip out of bounds");
        while count > 0 {
            self.prepare()?;
            let available = match &mut self.run {
                Run::Repeated { remaining, .. } => remaining,
                Run::Packed { remaining, .. } => remaining,
                Run::Empty => unreachable!(),
            };
            let take = count.min(*available);
            *available -= take;
            if let Run::Packed { bit, .. } = &mut self.run {
                *bit += take;
            }
            count -= take;
            self.remaining -= take;
        }
        Ok(())
    }
    #[inline]
    fn word(&mut self, count: usize) -> VortexResult<u64> {
        #[cfg(test)]
        {
            self.words += 1;
        }
        vortex_ensure!(
            count <= 64 && count <= self.remaining,
            "presence word out of bounds"
        );
        let mut output = 0u64;
        let mut written = 0;
        while written < count {
            self.prepare()?;
            let (take, value) = match &mut self.run {
                Run::Repeated { value, remaining } => {
                    let take = (count - written).min(*remaining);
                    *remaining -= take;
                    (take, if *value { low_bits(take) } else { 0 })
                }
                Run::Packed {
                    start,
                    bit,
                    remaining,
                } => {
                    let take = (count - written).min(*remaining);
                    let value = packed_word(&self.bytes[*start..], *bit, take)?;
                    *bit += take;
                    *remaining -= take;
                    (take, value)
                }
                Run::Empty => unreachable!(),
            };
            output |= value << written;
            written += take;
            self.remaining -= take;
        }
        Ok(output)
    }

    fn count_unmasked(&mut self, mut count: usize) -> VortexResult<usize> {
        let mut total = 0;
        while count > 0 {
            self.prepare()?;
            match &mut self.run {
                Run::Repeated { value, remaining } => {
                    let n = count.min(*remaining);
                    if *value {
                        total += n;
                    }
                    *remaining -= n;
                    self.remaining -= n;
                    count -= n;
                }
                Run::Packed { .. } => {
                    let n = count.min(64);
                    total += self.word(n)?.count_ones() as usize;
                    count -= n;
                }
                Run::Empty => unreachable!(),
            }
        }
        Ok(total)
    }

    fn find_unmasked(&mut self, mut count: usize, target: bool) -> VortexResult<bool> {
        while count > 0 {
            self.prepare()?;
            match &mut self.run {
                Run::Repeated { value, remaining } => {
                    if *value == target {
                        return Ok(true);
                    }
                    let n = count.min(*remaining);
                    *remaining -= n;
                    self.remaining -= n;
                    count -= n;
                }
                Run::Packed { .. } => {
                    let n = count.min(64);
                    let word = self.word(n)?;
                    if (if target { word } else { !word }) & low_bits(n) != 0 {
                        return Ok(true);
                    }
                    count -= n;
                }
                Run::Empty => unreachable!(),
            }
        }
        Ok(false)
    }
}
#[inline]
fn low_bits(count: usize) -> u64 {
    if count == 64 {
        u64::MAX
    } else {
        (1u64 << count) - 1
    }
}
#[inline]
fn packed_word(bytes: &[u8], bit: usize, count: usize) -> VortexResult<u64> {
    let offset = bit % 8;
    let size = (offset + count).div_ceil(8);
    let input = bytes
        .get(bit / 8..bit / 8 + size)
        .ok_or_else(|| vortex_err!("packed presence read out of bounds"))?;
    let mut low = [0u8; 8];
    let copied = size.min(8);
    low[..copied].copy_from_slice(&input[..copied]);
    let mut word = u64::from_le_bytes(low) >> offset;
    if size > 8 {
        word |= u64::from(input[8]) << (64 - offset);
    }
    Ok(word & low_bits(count))
}

// Keep the regular, contiguous count loop separate from the branchy encoded-run cursor.
// This is portable Rust; inspect the release loop before claiming autovectorization.
#[inline(never)]
fn and_count(present: &[u64], selected: &[u64]) -> usize {
    present
        .iter()
        .zip(selected)
        .map(|(&p, &s)| (p & s).count_ones() as usize)
        .sum()
}

pub(super) fn count(
    bytes: &[u8],
    len: usize,
    range: Range<usize>,
    mask: Option<&BitBuffer>,
) -> VortexResult<usize> {
    vortex_ensure!(
        range.start <= range.end && range.end <= len,
        "presence count range out of bounds"
    );
    vortex_ensure!(
        mask.is_none_or(|m| m.len() == range.len()),
        "presence count mask length"
    );
    let mut reader = Reader::new(bytes, len);
    reader.skip(range.start)?;
    if mask.is_none() {
        return reader.count_unmasked(range.len());
    }
    let mut remaining = range.len();
    let mut present = [0u64; BATCH_WORDS];
    let mut selected = [u64::MAX; BATCH_WORDS];
    let chunks = mask.map(BitBuffer::chunks);
    let mut mask_words = chunks.as_ref().map(|c| c.iter_padded());
    let mut count = 0;
    while remaining > 0 {
        let words = remaining.div_ceil(64).min(BATCH_WORDS);
        for i in 0..words {
            let bits = remaining.min(64);
            selected[i] = mask_words.as_mut().map_or(u64::MAX, |m| {
                m.next().vortex_expect("mask has all logical words")
            });
            if selected[i] == 0 {
                reader.skip(bits)?;
                present[i] = 0;
            } else {
                present[i] = reader.word(bits)?;
            }
            remaining -= bits;
        }
        count += and_count(&present[..words], &selected[..words]);
    }
    Ok(count)
}

/// Whether a selected logical row has `target`, stopping at its first witness.
pub(super) fn any(
    bytes: &[u8],
    len: usize,
    range: Range<usize>,
    mask: Option<&BitBuffer>,
    target: bool,
) -> VortexResult<bool> {
    vortex_ensure!(
        range.start <= range.end && range.end <= len,
        "presence bounds range"
    );
    vortex_ensure!(
        mask.is_none_or(|m| m.len() == range.len()),
        "presence bounds mask"
    );
    let mut reader = Reader::new(bytes, len);
    reader.skip(range.start)?;
    let Some(mask) = mask else {
        return reader.find_unmasked(range.len(), target);
    };
    let chunks = mask.chunks();
    let mut remaining = range.len();
    for selected in chunks.iter_padded() {
        if remaining == 0 {
            break;
        }
        let n = remaining.min(64);
        let selected = selected & low_bits(n);
        if selected == 0 {
            reader.skip(n)?;
        } else {
            let word = reader.word(n)?;
            if (if target { word } else { !word }) & selected != 0 {
                return Ok(true);
            }
        }
        remaining -= n;
    }
    Ok(false)
}

pub(super) fn any_bits(bits: BitBufferView<'_>, mask: Option<&BitBuffer>, target: bool) -> bool {
    let present = bits.chunks();
    let selected = mask.map(BitBuffer::chunks);
    let mut selected = selected.as_ref().map(|c| c.iter_padded());
    let mut remaining = bits.len();
    for word in present.iter_padded() {
        if remaining == 0 {
            break;
        }
        let n = remaining.min(64);
        let selected = selected
            .as_mut()
            .map_or(u64::MAX, |m| m.next().vortex_expect("mask words"))
            & low_bits(n);
        if (if target { word } else { !word }) & selected != 0 {
            return true;
        }
        remaining -= n;
    }
    false
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use parquet::encodings::rle::RleEncoder;

    use super::*;

    #[test]
    fn long_repeated_runs_use_headers_without_word_expansion() {
        let bytes = encoded(&vec![true; 1_000_000]);
        let mut reader = Reader::new(&bytes, 1_000_000);
        assert_eq!(reader.count_unmasked(1_000_000).unwrap(), 1_000_000);
        assert_eq!(reader.words, 0);
        let mut reader = Reader::new(&bytes, 1_000_000);
        assert!(!reader.find_unmasked(1_000_000, false).unwrap());
        assert_eq!(reader.words, 0);
        assert!(any(&bytes, 1_000_000, 5..999_995, None, true).unwrap());
    }

    fn encoded(values: &[bool]) -> Bytes {
        let mut writer = RleEncoder::new(1, values.len() * 2 + 64);
        for &value in values {
            writer.put(u64::from(value));
        }
        Bytes::copy_from_slice(writer.flush_buffer())
    }
    #[test]
    fn cursor_crosses_runs_words_and_skip_boundaries() {
        let expected = (0..8197)
            .map(|i| i % 193 < 133 && i % 17 != 4)
            .collect::<Vec<_>>();
        let data = encoded(&expected);
        for start in [0, 1, 5, 7, 8, 31, 63, 64, 65, 511, 512, 513, 4095] {
            let mut reader = Reader::new(&data, expected.len());
            reader.skip(start).unwrap();
            let mut row = start;
            for width in [1, 7, 8, 31, 32, 63, 64, 5, 64, 3, 64] {
                let actual = reader.word(width).unwrap();
                let oracle =
                    (0..width).fold(0u64, |word, i| word | (u64::from(expected[row + i]) << i));
                assert_eq!(actual, oracle, "start={start},row={row},width={width}");
                row += width;
                reader.skip(3).unwrap();
                row += 3;
            }
        }
    }
    #[test]
    fn batches_keep_offsets_tails_and_masked_words_exact() {
        for len in [0, 1, 7, 8, 9, 63, 64, 65, 511, 512, 513, 2048, 2049, 8197] {
            let expected = (0..len)
                .map(|i| i % 193 < 133 && i % 17 != 4)
                .collect::<Vec<_>>();
            let data = encoded(&expected);
            for start in [0, len / 3, len] {
                let range = start..len;
                assert_eq!(
                    count(&data, len, range.clone(), None).unwrap(),
                    expected[start..].iter().filter(|&&b| b).count()
                );
                for offset in [0, 1, 5, 13] {
                    let mask =
                        BitBuffer::from_iter((0..offset + range.len()).map(|i| i % 127 > 63))
                            .slice(offset..offset + range.len());
                    let oracle = (0..range.len())
                        .filter(|&i| mask.value(i) && expected[start + i])
                        .count();
                    assert_eq!(
                        count(&data, len, range.clone(), Some(&mask)).unwrap(),
                        oracle,
                        "len={len},start={start},offset={offset}"
                    );
                }
            }
        }
    }
    #[test]
    fn clipped_unused_padding_and_long_repeated_runs_remain_supported() {
        assert_eq!(count(&[5, 0x96], 5, 0..5, None).unwrap(), 3);
        // Oversized final repeated run is clipped to the logical row count.
        assert_eq!(count(&[0x80, 0x10, 1], 1000, 3..997, None).unwrap(), 994);
        let data = [6, 1, 3, 0x96, 10, 0, 3, 0xe9];
        let expected = [
            true, true, true, false, true, true, false, true, false, false, true, false, false,
            false, false, false, true, false, false,
        ];
        let mut reader = Reader::new(&data, expected.len());
        assert_eq!(
            reader.word(19).unwrap(),
            expected
                .into_iter()
                .enumerate()
                .fold(0, |v, (i, b)| v | (u64::from(b) << i))
        );
    }
}
