//! Large frames, a band of rows at a time.
//!
//! An import holds about a dozen 3-D fields of its frame at 8 bytes a point, and as many again while its products are
//! computed. A band of rows read as a file of its own ([`WrfFile::open_band`]) gives every product of its columns, so
//! a frame too large to hold is read and computed band by band and its 2-D planes are joined.
//!
//! THE BREAKAGE THIS PREVENTS (gpuwm-hex, 22 Dec 2026): the whole-globe view of a moving 3 km run is a frame of
//! 1582 x 792 x 59 points. Its import held 13 to 17 GB, two hours of it at once, and a host with 16 GB free ran out of
//! memory with everything else that ran on it.

use std::ops::Range;

use wrf_core::WrfFile;

/// Bytes one frame's import holds for each 3-D point (`wrf_process`, FrameBudget).
pub const FRAME_BYTES_PER_POINT: u64 = 352;
/// A frame priced at no more than this is imported whole.
const WHOLE_FRAME_BYTES: u64 = 4 << 30;
/// What one band may be priced at.
const BAND_BYTES: u64 = 2 << 30;
/// Rows read beyond each side of a band: the horizontal derivatives (vorticity, updraft helicity) read one.
const HALO_ROWS: usize = 2;
/// Bands narrower than this read more halo than frame.
const FEWEST_ROWS: usize = 16;
/// `0` imports every frame whole; another number is the rows of a band, whatever the frame's size.
pub const BAND_ROWS_ENV: &str = "RUSTWX_IMPORT_BAND_ROWS";

/// One band: the rows it answers for, and the rows it reads to do so.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Band {
    pub keep: Range<usize>,
    pub read: Range<usize>,
}

impl Band {
    /// The rows it answers for, counted from the first row it reads, as cells of a plane `nx` wide.
    pub fn kept_cells(&self, nx: usize) -> Range<usize> {
        (self.keep.start - self.read.start) * nx..(self.keep.end - self.read.start) * nx
    }
}

fn asked_rows() -> Option<usize> {
    std::env::var(BAND_ROWS_ENV).ok()?.trim().parse().ok()
}

fn frame_bytes(nx: usize, ny: usize, nz: usize) -> u64 {
    (nx as u64).saturating_mul(ny as u64).saturating_mul(nz.max(1) as u64).saturating_mul(FRAME_BYTES_PER_POINT)
}

/// The rows of a band for a frame of this size, or `None` for a frame imported whole.
fn band_rows(nx: usize, ny: usize, nz: usize, asked: Option<usize>) -> Option<usize> {
    let rows = match asked {
        Some(rows) => rows,
        None if frame_bytes(nx, ny, nz) <= WHOLE_FRAME_BYTES => 0,
        None => ((BAND_BYTES / frame_bytes(nx, 1, nz).max(1)) as usize).max(FEWEST_ROWS),
    };
    (rows > 0 && rows < ny).then_some(rows)
}

/// The bands of a frame of `ny` rows, of about `rows` rows each.
fn split(ny: usize, rows: usize) -> Vec<Band> {
    let count = ny.div_ceil(rows);
    (0..count)
        .map(|k| {
            let keep = ny * k / count..ny * (k + 1) / count;
            let read = keep.start.saturating_sub(HALO_ROWS)..(keep.end + HALO_ROWS).min(ny);
            Band { keep, read }
        })
        .collect()
}

/// The bands `file` is imported in, or `None` for one imported whole: a frame of an ordinary size, a column sample
/// or a band itself.
pub fn of(file: &WrfFile) -> Option<Vec<Band>> {
    if file.is_band() || file.column_sample().is_some() || file.ny_stag != file.ny + 1 {
        return None;
    }
    band_rows(file.nx, file.ny, file.nz, asked_rows()).map(|rows| split(file.ny, rows))
}

/// What one import of a frame of `cells` columns and `levels` levels is budgeted: a frame imported in bands holds one
/// band's 3-D fields and the whole hour's planes (`HOUR_BYTES_PER_CELL`).
pub fn import_bytes(cells: usize, levels: usize, banded: bool) -> u64 {
    if !banded {
        return frame_bytes(cells, 1, levels);
    }
    BAND_BYTES.saturating_add((cells as u64).saturating_mul(HOUR_BYTES_PER_CELL))
}

/// The finished hour of a frame, for each column: its 2-D planes, its 37-level volumes and what the shared recipes make
/// of them. MEASURED (1600 x 801 x 55 points, 225 fields, 22 Dec 2026): 4.9 GiB at the peak, bands included.
const HOUR_BYTES_PER_CELL: u64 = 2400;

/// `columns(file)`, planes of `file`'s columns one after another (`[planes, ny, nx]` in one list), for the whole frame:
/// computed band by band on a frame [`of`] splits, else on the file itself.
pub fn planes<F>(file: &WrfFile, columns: F) -> Result<Vec<f32>, String>
where
    F: Fn(&WrfFile) -> Result<Vec<f32>, String>,
{
    let Some(bands) = of(file) else {
        return columns(file);
    };
    let mut parts = Vec::with_capacity(bands.len());
    for band in &bands {
        let part = file.open_band(band.read.clone()).map_err(|error| error.to_string())?;
        let values = columns(&part)?;
        let cells = part.ny * part.nx;
        if cells == 0 || values.len() % cells != 0 {
            return Err(format!("a band of {cells} columns gave {} values", values.len()));
        }
        parts.push((band.kept_cells(file.nx), cells, values));
    }
    let count = parts[0].2.len() / parts[0].1;
    if parts.iter().any(|(_, cells, values)| values.len() / cells != count) {
        return Err("the bands of one frame gave different planes".to_string());
    }
    let mut out = Vec::with_capacity(count * file.ny * file.nx);
    for plane in 0..count {
        for (kept, cells, values) in &parts {
            out.extend_from_slice(&values[plane * cells..][kept.clone()]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bands_cover_every_row_once_and_read_their_neighbours() {
        for (ny, rows) in [(792, 65), (100, 16), (17, 16), (33, 1)] {
            let bands = split(ny, rows);
            assert_eq!(bands.iter().flat_map(|band| band.keep.clone()).collect::<Vec<_>>(), (0..ny).collect::<Vec<_>>());
            for band in &bands {
                assert!(band.keep.len() <= rows);
                assert_eq!(band.read.start, band.keep.start.saturating_sub(HALO_ROWS));
                assert_eq!(band.read.end, (band.keep.end + HALO_ROWS).min(ny));
                assert_eq!(band.kept_cells(3).len(), 3 * band.keep.len());
            }
        }
    }

    #[test]
    fn a_large_frame_is_split_and_an_ordinary_one_is_not() {
        // The whole-globe view of a 3 km run, 37.7 GB of a host at two hours before this.
        let rows = band_rows(1582, 792, 59, None).unwrap();
        assert!(frame_bytes(1582, rows, 59) <= BAND_BYTES);
        assert!(import_bytes(1582 * 792, 59, true) < 5 << 30);
        // A 300 x 300 x 49 forecast.
        assert_eq!(band_rows(300, 300, 49, None), None);
        assert_eq!(import_bytes(300 * 300, 49, false), frame_bytes(300, 300, 49));
        assert_eq!(band_rows(1582, 792, 59, Some(0)), None);
        assert_eq!(band_rows(300, 300, 49, Some(40)), Some(40));
        assert_eq!(band_rows(300, 30, 49, Some(40)), None);
    }
}
