//! The tile codec: differences along each row, a byte shuffle, then deflate (zlib framing, which a browser
//! inflates natively with `DecompressionStream("deflate")`).
//!
//! A 16-bit plane takes differences of whole codes (wrapping), then splits them into a high-byte plane and a
//! low-byte plane. The packed wind plane takes differences byte by byte, because its two bytes are two numbers.
//! The browser undoes it in `wx/decode.ts`, which is this file read backwards line for line.

use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use crate::cube::{TILE, TILE_TEXELS};

/// How a plane's codes are differenced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delta {
    /// 16-bit codes: one number a texel.
    Word,
    /// Two 8-bit numbers a texel (wind: u high, v low).
    Bytes,
}

pub fn encode_tile(codes: &[u16], delta: Delta, level: u32) -> Vec<u8> {
    debug_assert_eq!(codes.len(), TILE_TEXELS);
    let mut planes = vec![0u8; 2 * TILE_TEXELS];
    let (hi, lo) = planes.split_at_mut(TILE_TEXELS);
    for y in 0..TILE {
        let row = &codes[y * TILE..(y + 1) * TILE];
        match delta {
            Delta::Word => {
                // Zigzag: a small step down becomes a small number, so the high-byte plane is nearly all zeros.
                let mut prev = 0u16;
                for (x, &c) in row.iter().enumerate() {
                    let d = c.wrapping_sub(prev) as i16;
                    prev = c;
                    let z = ((d << 1) ^ (d >> 15)) as u16;
                    hi[y * TILE + x] = (z >> 8) as u8;
                    lo[y * TILE + x] = z as u8;
                }
            }
            Delta::Bytes => {
                let (mut ph, mut pl) = (0u8, 0u8);
                for (x, &c) in row.iter().enumerate() {
                    let (h, l) = ((c >> 8) as u8, c as u8);
                    hi[y * TILE + x] = h.wrapping_sub(ph);
                    lo[y * TILE + x] = l.wrapping_sub(pl);
                    ph = h;
                    pl = l;
                }
            }
        }
    }
    let mut z = ZlibEncoder::new(Vec::with_capacity(TILE_TEXELS / 4), Compression::new(level));
    z.write_all(&planes).expect("deflate into memory");
    z.finish().expect("deflate into memory")
}

pub fn decode_tile(blob: &[u8], delta: Delta) -> Vec<u16> {
    use flate2::read::ZlibDecoder;
    use std::io::Read;
    let mut planes = Vec::with_capacity(2 * TILE_TEXELS);
    ZlibDecoder::new(blob).read_to_end(&mut planes).expect("inflate a tile");
    let (hi, lo) = planes.split_at(TILE_TEXELS);
    let mut out = vec![0u16; TILE_TEXELS];
    for y in 0..TILE {
        match delta {
            Delta::Word => {
                let mut prev = 0u16;
                for x in 0..TILE {
                    let i = y * TILE + x;
                    let z = ((hi[i] as u16) << 8) | lo[i] as u16;
                    let d = ((z >> 1) as i16) ^ -((z & 1) as i16);
                    prev = prev.wrapping_add(d as u16);
                    out[i] = prev;
                }
            }
            Delta::Bytes => {
                let (mut ph, mut pl) = (0u8, 0u8);
                for x in 0..TILE {
                    let i = y * TILE + x;
                    ph = ph.wrapping_add(hi[i]);
                    pl = pl.wrapping_add(lo[i]);
                    out[i] = ((ph as u16) << 8) | pl as u16;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip() {
        let codes: Vec<u16> = (0..TILE_TEXELS).map(|i| ((i * 37) % 65536) as u16 ^ (i as u16 >> 3)).collect();
        for d in [Delta::Word, Delta::Bytes] {
            assert_eq!(decode_tile(&encode_tile(&codes, d, 6), d), codes);
        }
    }
}
