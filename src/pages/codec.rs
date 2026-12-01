// SPDX-License-Identifier: Apache-2.0

//! Decoder-only contexts and direct writes into the retained output allocation.

use std::cell::RefCell;
use std::io::Cursor;

use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;

thread_local! {
    // Take the decoder out before calling it: nested decoding never holds a RefCell borrow.
    static ZSTD: RefCell<Option<zstd::bulk::Decompressor<'static>>> = const { RefCell::new(None) };
}

pub(super) fn zstd(input: &[u8], output: &mut Vec<u8>, expected: usize) -> VortexResult<()> {
    let mut decoder = ZSTD
        .with(|slot| slot.borrow_mut().take())
        .map_or_else(zstd::bulk::Decompressor::new, Ok)
        .map_err(|e| vortex_err!("failed to initialize ZSTD decoder: {e}"))?;
    let prefix = output.len();
    // A Cursor starts the safe WriteBuf at the initialized V2 level prefix. Vec's spare
    // capacity is the destination, and the codec publishes only successfully written bytes.
    output.reserve(expected);
    let mut cursor = Cursor::new(output);
    cursor.set_position(u64::try_from(prefix)?);
    let result = decoder.decompress_to_buffer(input, &mut cursor);
    ZSTD.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(decoder);
        }
    });
    let written = result.map_err(|e| vortex_err!("failed to decompress ZSTD page: {e}"))?;
    vortex_ensure!(
        written == expected,
        "ZSTD page produced {written} bytes, expected {expected}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_zstd_preserves_prefix_and_allocation_and_recovers_after_error() {
        let values: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
        let encoded = zstd::bulk::compress(&values, 3).unwrap();
        for prefix in [vec![], vec![0x12, 0x34, 0x56, 0x78, 0x9a]] {
            let mut output = Vec::with_capacity(prefix.len() + values.len());
            output.extend_from_slice(&prefix);
            let pointer = output.as_ptr();
            zstd(&encoded, &mut output, values.len()).unwrap();
            assert_eq!(output.as_ptr(), pointer);
            assert_eq!(&output[..prefix.len()], &prefix);
            assert_eq!(&output[prefix.len()..], &values);
        }
        let mut bad = Vec::with_capacity(values.len());
        assert!(zstd(b"not a frame", &mut bad, values.len()).is_err());
        let mut output = Vec::with_capacity(values.len());
        zstd(&encoded, &mut output, values.len()).unwrap();
        assert_eq!(output, values);
        assert!(ZSTD.with(|slot| slot.borrow().is_some()));
    }
}
