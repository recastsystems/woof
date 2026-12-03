//! The WCX1 block codec and header (the format is in the crate's top comment). Pure: no files, so the page's wasm
//! module decodes a block with this same code.
//!
//! A block's codes are cell-major (`codes[i * levels + k]`). The residual is taken up each column, then from cell to
//! cell level by level ("lorenzo"), zigzagged, split into high bytes then low bytes, and deflated as one zlib stream.

use std::io::{Read, Write};

use serde_json::Value;

use crate::coding::Coding;
use crate::{fail, Result, BLOCK_CELLS, MAGIC, SCHEME};

/// `zigzag16`: a wrapping difference to an unsigned word, small magnitudes to small words.
#[inline]
pub fn zigzag(d: u16) -> u16 {
    let s = d as i16;
    ((s << 1) ^ (s >> 15)) as u16
}

/// The inverse of [`zigzag`].
#[inline]
pub fn unzigzag(z: u16) -> u16 {
    (((z >> 1) as i16) ^ -((z & 1) as i16)) as u16
}

/// Blocks a file of `cells` cells holds.
pub fn block_count(cells: usize, block: usize) -> usize {
    cells.div_ceil(block)
}

/// The cells of block `b`: `(first, count)`.
pub fn block_cells(b: usize, cells: usize, block: usize) -> (usize, usize) {
    let first = b * block;
    (first, block.min(cells.saturating_sub(first)))
}

/// A block's codes (`n` cells x `levels`, cell-major) to its `2 n levels` residual bytes (high bytes, then low).
pub fn residual_bytes(codes: &[u16], n: usize, levels: usize) -> Vec<u8> {
    assert_eq!(codes.len(), n * levels, "a block holds n x levels codes");
    let m = n * levels;
    let mut out = vec![0u8; 2 * m];
    let (hi, lo) = out.split_at_mut(m);
    let mut prev_r = vec![0u16; levels];
    for i in 0..n {
        let mut below = 0u16;
        let row = &codes[i * levels..(i + 1) * levels];
        for (k, &c) in row.iter().enumerate() {
            let r = c.wrapping_sub(below);
            below = c;
            let d = r.wrapping_sub(prev_r[k]);
            prev_r[k] = r;
            let z = zigzag(d);
            hi[i * levels + k] = (z >> 8) as u8;
            lo[i * levels + k] = z as u8;
        }
    }
    out
}

/// The inverse of [`residual_bytes`]: an inflated block back to its codes, into `out` (`n * levels` long).
pub fn codes_from_residuals(raw: &[u8], n: usize, levels: usize, out: &mut [u16]) -> Result<()> {
    let m = n * levels;
    if raw.len() != 2 * m || out.len() != m {
        return fail(format!("a WCX1 block of {n} cells x {levels} levels inflated to {} bytes, not {}", raw.len(), 2 * m));
    }
    let (hi, lo) = raw.split_at(m);
    let mut prev_r = vec![0u16; levels];
    for i in 0..n {
        let mut below = 0u16;
        for k in 0..levels {
            let j = i * levels + k;
            let d = unzigzag((u16::from(hi[j]) << 8) | u16::from(lo[j]));
            let r = prev_r[k].wrapping_add(d);
            prev_r[k] = r;
            below = below.wrapping_add(r);
            out[j] = below;
        }
    }
    Ok(())
}

/// One block's deflated bytes.
pub fn encode_block(codes: &[u16], n: usize, levels: usize, deflate: u32) -> Vec<u8> {
    let raw = residual_bytes(codes, n, levels);
    let mut z = flate2::write::ZlibEncoder::new(Vec::with_capacity(raw.len() / 3), flate2::Compression::new(deflate));
    z.write_all(&raw).expect("deflate into memory");
    z.finish().expect("deflate into memory")
}

/// One block's deflated bytes back to its codes.
pub fn decode_block(blob: &[u8], n: usize, levels: usize) -> Result<Vec<u16>> {
    let mut raw = Vec::with_capacity(2 * n * levels);
    flate2::read::ZlibDecoder::new(blob)
        .read_to_end(&mut raw)
        .map_err(|e| crate::ColumnsError(format!("inflate a WCX1 block: {e}")))?;
    let mut out = vec![0u16; n * levels];
    codes_from_residuals(&raw, n, levels, &mut out)?;
    Ok(out)
}

/// A file's header and block table.
#[derive(Debug, Clone)]
pub struct Header {
    /// The header JSON as written.
    pub json: Value,
    pub field: String,
    pub grid: String,
    pub levels: usize,
    pub hour: u32,
    pub cells: usize,
    pub block: usize,
    /// One coding a level, bottom first.
    pub coding: Vec<Coding>,
    /// `blocks + 1` absolute offsets; the last is the file's size.
    pub offsets: Vec<u64>,
}

impl Header {
    pub fn blocks(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The byte range `[start, end)` of block `b`.
    pub fn range(&self, b: usize) -> (u64, u64) {
        (self.offsets[b], self.offsets[b + 1])
    }

    /// The block holding position `pos` and the cell's place in it.
    pub fn locate(&self, pos: usize) -> (usize, usize) {
        (pos / self.block, pos % self.block)
    }

    /// The cells of block `b`.
    pub fn cells_of(&self, b: usize) -> (usize, usize) {
        block_cells(b, self.cells, self.block)
    }

    pub fn units(&self) -> &str {
        self.json.get("units").and_then(Value::as_str).unwrap_or("")
    }
}

/// The bytes a reader needs before it can parse the header and block table: `8 + H + 8 (blocks + 1)`. `first` must
/// hold at least the magic, the length and the JSON (a reader that took [`crate::FIRST_READ`] bytes always does at
/// this format's sizes; a test holds that).
pub fn header_needs(first: &[u8]) -> Result<usize> {
    if first.len() < 8 || first[..4] != MAGIC {
        return fail("not a WCX1 column file");
    }
    let h = u32::from_le_bytes(first[4..8].try_into().unwrap()) as usize;
    if first.len() < 8 + h {
        return Ok(8 + h);
    }
    let json: Value = serde_json::from_slice(&first[8..8 + h])?;
    let cells = json.get("cells").and_then(Value::as_u64).unwrap_or(0) as usize;
    let block = json.get("block").and_then(Value::as_u64).unwrap_or(BLOCK_CELLS as u64) as usize;
    Ok(8 + h + 8 * (block_count(cells, block.max(1)) + 1))
}

/// Parse the header and block table from the file's first bytes.
pub fn parse_header(first: &[u8]) -> Result<Header> {
    let need = header_needs(first)?;
    if first.len() < need {
        return fail(format!("a WCX1 header and block table need {need} bytes; {} were read", first.len()));
    }
    let h = u32::from_le_bytes(first[4..8].try_into().unwrap()) as usize;
    let json: Value = serde_json::from_slice(&first[8..8 + h])?;
    let s = |k: &str| json.get(k).and_then(Value::as_str).map(str::to_string);
    let u = |k: &str| json.get(k).and_then(Value::as_u64);
    let (Some(field), Some(levels), Some(cells), Some(block)) = (s("field"), u("levels"), u("cells"), u("block")) else {
        return fail("a WCX1 header lacks field, levels, cells or block");
    };
    if json.get("scheme").and_then(Value::as_str) != Some(SCHEME) {
        return fail(format!("a WCX1 file of {field} is not in the {SCHEME} scheme"));
    }
    let coding: Vec<Coding> = json
        .get("coding")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Coding::from_json).collect())
        .unwrap_or_default();
    if coding.len() != levels as usize {
        return fail(format!("a WCX1 file of {field} has {} codings for {levels} levels", coding.len()));
    }
    let (cells, block) = (cells as usize, block as usize);
    let blocks = block_count(cells, block);
    let at = 8 + h;
    let offsets: Vec<u64> =
        (0..=blocks).map(|i| u64::from_le_bytes(first[at + 8 * i..at + 8 * i + 8].try_into().unwrap())).collect();
    if offsets.windows(2).any(|w| w[1] < w[0]) || offsets[0] != need as u64 {
        return fail(format!("the block table of a WCX1 file of {field} is not in order"));
    }
    Ok(Header {
        grid: s("grid").unwrap_or_default(),
        hour: u("hour").unwrap_or(0) as u32,
        field,
        levels: levels as usize,
        cells,
        block,
        coding,
        offsets,
        json,
    })
}

/// A whole file from its header JSON and deflated blocks (the header gets `blocks`; offsets are made here).
pub fn file_bytes(header: &Value, blobs: &[Vec<u8>]) -> Vec<u8> {
    let mut head = header.clone();
    head["blocks"] = Value::from(blobs.len());
    let text = serde_json::to_vec(&head).expect("a header is JSON");
    let base = 8 + text.len() + 8 * (blobs.len() + 1);
    let total = base + blobs.iter().map(Vec::len).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(&text);
    let mut at = base as u64;
    out.extend_from_slice(&at.to_le_bytes());
    for b in blobs {
        at += b.len() as u64;
        out.extend_from_slice(&at.to_le_bytes());
    }
    for b in blobs {
        out.extend_from_slice(b);
    }
    out
}

/// Codes of one field and hour, held in memory plane by plane (`planes[k][pos]`), regrouped into the blocks of a
/// file (cell-major in each block). Block `b` only.
pub fn block_codes(planes: &[Vec<u16>], b: usize, cells: usize, block: usize) -> Vec<u16> {
    let levels = planes.len();
    let (first, n) = block_cells(b, cells, block);
    let mut out = vec![0u16; n * levels];
    for (k, plane) in planes.iter().enumerate() {
        for i in 0..n {
            out[i * levels + k] = plane[first + i];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[test]
    fn zigzag_round_trips_every_word() {
        for d in 0..=u16::MAX {
            assert_eq!(unzigzag(zigzag(d)), d);
        }
        assert_eq!(zigzag(0), 0);
        assert_eq!(zigzag(1), 2);
        assert_eq!(zigzag(u16::MAX), 1); // -1
    }

    #[test]
    fn a_block_round_trips_codes_0_1_and_the_extremes() {
        let (n, l) = (37, 127);
        let mut seed = 7;
        let mut codes = vec![0u16; n * l];
        for (j, c) in codes.iter_mut().enumerate() {
            *c = match j % 7 {
                0 => 0,
                1 => 1,
                2 => 65535,
                3 => 2,
                _ => lcg(&mut seed) as u16,
            };
        }
        let blob = encode_block(&codes, n, l, 6);
        assert_eq!(decode_block(&blob, n, l).unwrap(), codes);
    }

    #[test]
    fn a_short_inflated_block_is_refused() {
        let mut out = vec![0u16; 4];
        assert!(codes_from_residuals(&[0u8; 7], 2, 2, &mut out).is_err());
    }

    #[test]
    fn block_edges_cover_every_cell_once() {
        let cells = 1_472_532;
        let blocks = block_count(cells, BLOCK_CELLS);
        assert_eq!(blocks, 1439);
        let (first, n) = block_cells(blocks - 1, cells, BLOCK_CELLS);
        assert_eq!(first + n, cells);
        assert_eq!(n, cells - 1438 * 1024);
        assert_eq!(block_cells(blocks, cells, BLOCK_CELLS).1, 0);
    }
}
