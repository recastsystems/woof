//! The nearest cell of a published static file, for every cell of a grid the
//! file does not describe.
//!
//! The file is one block of big-endian f32 levels (a classic netCDF variable
//! as stored), read by position; the caller holds it to a pin.
use super::{clear_error, guard, set_error, utf8, ERR, OK};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// `out[level * n + k]` is the level's value at the cell nearest `(x[k], y[k])`,
/// 0-based cell centres; NaN where the point is outside the grid.
pub fn nearest(file: &mut (impl Read + Seek), offset: u64, levels: usize, ny: usize, nx: usize,
               x: &[f64], y: &[f64], out: &mut [f32]) -> Result<(), String> {
    let n = x.len();
    let row = nx.checked_mul(4).filter(|&b| b > 0).ok_or("source row is empty")?;
    if y.len() != n || out.len() != levels.checked_mul(n).ok_or("output size overflow")? {
        return Err("coordinate and output lengths differ".into());
    }
    let cell = |v: f64, count: usize| {
        let nearest = (v + 0.5).floor();
        (nearest >= 0.0 && nearest < count as f64).then_some(nearest as usize)
    };
    let cells: Vec<Option<(usize, usize)>> = x.iter().zip(y)
        .map(|(&x, &y)| Some((cell(y, ny)?, cell(x, nx)?))).collect();
    out.fill(f32::NAN);
    let Some(first) = cells.iter().flatten().map(|c| c.0).min() else { return Ok(()) };
    let last = cells.iter().flatten().map(|c| c.0).max().unwrap_or(first);
    let mut rows = vec![0u8; (last - first + 1) * row];
    for (level, out) in out.chunks_exact_mut(n).enumerate() {
        let start = offset + (level * ny + first) as u64 * row as u64;
        file.seek(SeekFrom::Start(start)).and_then(|_| file.read_exact(&mut rows))
            .map_err(|e| format!("level {level} at byte {start}: {e}"))?;
        for (value, cell) in out.iter_mut().zip(&cells) {
            if let Some((j, i)) = cell {
                let at = (j - first) * row + i * 4;
                *value = f32::from_be_bytes(rows[at..at + 4].try_into().unwrap());
            }
        }
    }
    Ok(())
}

/// # Safety
/// `path` must address `path_len` readable bytes, `x` and `y` `n` f64 each,
/// and `out` `levels * n` writable f32.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gpuwm_static_source_cells_f32(
    path: *const u8, path_len: usize, offset: u64, levels: usize, ny: usize, nx: usize,
    x: *const f64, y: *const f64, n: usize, out: *mut f32,
) -> i32 {
    guard(ERR, || {
        clear_error();
        let Some(path) = (unsafe { utf8(path, path_len) }) else {
            return set_error("source path pointer/UTF-8 invalid");
        };
        let total = levels.checked_mul(n).filter(|&t| t > 0 && t <= isize::MAX as usize / 8);
        let (Some(total), false) = (total, x.is_null() || y.is_null() || out.is_null()) else {
            return set_error("source cells need coordinates and an output");
        };
        let (x, y, out) = unsafe {
            (std::slice::from_raw_parts(x, n), std::slice::from_raw_parts(y, n),
             std::slice::from_raw_parts_mut(out, total))
        };
        let result = File::open(path).map_err(|e| e.to_string())
            .and_then(|mut file| nearest(&mut file, offset, levels, ny, nx, x, y, out));
        match result {
            Ok(()) => OK,
            Err(error) => set_error(format!("{path}: {error}")),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn each_point_takes_its_nearest_cell_and_outside_is_missing() {
        // Two levels of a 3 x 4 grid after five bytes of header: 10 * j + i, then the same plus 100.
        let mut bytes = vec![9u8; 5];
        for level in 0..2 { for j in 0..3 { for i in 0..4 {
            bytes.extend((level as f32 * 100.0 + j as f32 * 10.0 + i as f32).to_be_bytes());
        } } }
        let x = [0.0, 1.4, 1.6, 3.4, 3.6, -0.6, 2.0];
        let y = [0.0, 1.0, 0.6, 2.4, 1.0, 1.0, f64::NAN];
        let mut out = vec![0f32; 14];
        nearest(&mut Cursor::new(&bytes), 5, 2, 3, 4, &x, &y, &mut out).unwrap();
        assert_eq!(&out[..4], &[0.0, 11.0, 12.0, 23.0]);
        assert_eq!(&out[7..11], &[100.0, 111.0, 112.0, 123.0]);
        assert!(out[4..7].iter().chain(&out[11..]).all(|v| v.is_nan()));
        assert!(nearest(&mut Cursor::new(&bytes[..60]), 5, 2, 3, 4, &x, &y, &mut out).is_err());
    }
}
