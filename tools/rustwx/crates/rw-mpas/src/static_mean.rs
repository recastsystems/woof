//! The mean of the source pixels in each cell, for both programs that make a static: MPAS-A's (`static_builder`) and
//! RRFS-MPAS's (`rrfs_static`). Terrain, plant cover, leaf area, ground albedo and snow albedo go through here.
//!
//! THE BREAKAGE THIS PREVENTS: the RRFS builder began as a copy of the other, and a repair of one did not reach its
//! twin. Until 22 Dec 2026 half of the land cells of a 1.25 km region had an albedo of 8 per cent and a snow albedo of
//! 0 there, in east-west stripes, because no sample of the 0.05-degree albedo pixels lay in them; the other builder
//! had the rule for such cells ([`fill_cells_without_a_sample`]) already.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI32, AtomicI64, Ordering};

use crate::error::MpasResult;
use crate::static_geog::{GeogDataset, TileRef};
use crate::static_memory::checked_vec;

/// Add a run of equal-cell contributions with one atomic operation.
///
/// Consecutive source pixels overwhelmingly land in the same destination
/// cell, so folding the run before touching the shared accumulator is what
/// keeps the parallel loop from being a queue at a handful of cache lines.
/// The fold is integer addition, which is what makes it free of consequences.
#[inline]
// MPAS: mpas_init_atm_static.F:1511,1537. I8KIND integer accumulation.
pub(crate) fn flush_i64(target: &[AtomicI64], index: usize, acc: i64) {
    if acc != 0 {
        target[index].fetch_add(acc, Ordering::Relaxed);
    }
}

#[inline]
// MPAS: mpas_init_atm_static.F:140,1512,1538,1772. Default INTEGER counts.
pub(crate) fn flush_i32(target: &[AtomicI32], index: usize, acc: i32) {
    if acc != 0 {
        target[index].fetch_add(acc, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn plane_raw_at(ds: &GeogDataset, plane: &[i64], i: usize, j: usize) -> i64 {
    let b = ds.index.tile_bdr as usize;
    let nx = ds.index.full_tile_nx();
    plane[(j + b) * nx + (i + b)]
}

/// How far a land cell without an albedo sample looks for one, in 0.05-degree pixels: 100 km.
const NEAREST_VALUE_PIXELS: i64 = 18;

/// How far, in pixels, a land cell without one plant pixel (the middle of a large town at 3 km) looks for one: 0.3
/// degree, 33 km. Every town on Earth has one so near; the ice of Antarctica has none and stays without plants.
fn nearest_plant_pixels(row_height_degrees: f64) -> i64 {
    ((0.3 / row_height_degrees.abs()).ceil() as i64).max(2)
}

/// A month in which every pixel of a cell is blank takes the nearest month in which one is not: in the satellite set 1
/// pixel in 1,000 of cropland and woodland snow has such a gap, and no plants at all for that month is not its meaning.
pub(crate) fn fill_empty_months(sums: &[AtomicI64], count: &[AtomicI32], months: usize) {
    for (sum, n) in sums.chunks_exact(months).zip(count.chunks_exact(months)) {
        let held: Vec<bool> = n.iter().map(|n| n.load(Ordering::Relaxed) != 0).collect();
        if held.iter().all(|&h| h) || !held.iter().any(|&h| h) { continue; }
        for z in (0..months).filter(|&z| !held[z]) {
            let near = (1..months).flat_map(|d| [(z + months - d) % months, (z + d) % months]).find(|&m| held[m]);
            if let Some(m) = near {
                sum[z].store(sum[m].load(Ordering::Relaxed), Ordering::Relaxed);
                n[z].store(n[m].load(Ordering::Relaxed), Ordering::Relaxed);
            }
        }
    }
}

/// One source pixel under a mean policy's missing-value rule: the word to
/// accumulate, or nothing when the policy skips the pixel.
/// MPAS: mpas_init_atm_static.F:564,585 converts snow's missing value to
/// I8KIND; monthly fields compare RKIND directly at 809,828,1043,1061.
///
/// THE BREAKAGE THIS PREVENTS: native counts a missing albedo sample (water) as
/// a raw 8, and the mean is scaled by 0.01 afterwards (:1048-1100), so it
/// counts as 0.08 per cent, not 8: a land cell on a lake shore was nearly
/// black, 0.1 per cent for 15 to 20. The centred form leaves the sample out, as
/// native does for the snow albedo; `native` keeps native's word.
///
/// The same for plants: the satellite set has no value over built-up ground, and native counts such a pixel as 0 per
/// cent. City cells of a 3 km Florida region held 17.6 per cent of plant cover where the known pixels and HRRR say 47,
/// their afternoons came out 0.5 to 0.9 K too warm and their dew points 0.3 to 0.5 K too low (23 Dec 2026). WPS
/// averages the known pixels too.
fn mean_sample(ds: &GeogDataset, policy: MeanPolicy, raw: i64, native: bool) -> Option<i64> {
    let missing = match policy {
        MeanPolicy::Green | MeanPolicy::Albedo | MeanPolicy::Lai => ds.index.missing_value_rkind == Some(raw as f32),
        _ => ds.index.missing_value == Some(raw),
    };
    if !missing { return Some(raw); }
    match policy {
        MeanPolicy::Snow => None,
        MeanPolicy::Green | MeanPolicy::Lai => native.then_some(0),
        MeanPolicy::Albedo => native.then_some(8),
        MeanPolicy::Terrain => Some(raw),
    }
}

/// Which field a mean is of: its missing-value rule, its mask, its scale and what an empty cell keeps.
/// MPAS: mpas_init_atm_static.F:1506-1514,736-879,972-1113,488-640; `Lai` is RRFS-MPAS's alone.
#[derive(Clone, Copy)]
pub(crate) enum MeanPolicy { Terrain, Green, Albedo, Snow, Lai }

/// Whether cell `c` takes samples at all: land, and every cell for the terrain, which has no mask.
#[inline]
fn takes_samples(landmask: Option<&[i32]>, policy: MeanPolicy, c: usize) -> bool {
    landmask.is_none_or(|m| if matches!(policy, MeanPolicy::Lai) { m[c] == 1 } else { m[c] != 0 })
}

/// The sums and counts of a field's samples, one per cell and plane.
pub(crate) struct CellSums<'a> {
    pub ds: &'a GeogDataset,
    pub policy: MeanPolicy,
    pub landmask: Option<&'a [i32]>,
    /// MPAS's own rules for blank pixels (`--native-subpixels`).
    pub native: bool,
    pub sums: Vec<AtomicI64>,
    pub count: Vec<AtomicI32>,
}

impl CellSums<'_> {
    fn planes(&self) -> usize { self.ds.index.nz() }

    /// The word this pixel adds, if any.
    fn sample(&self, plane: &[i64], i: usize, j: usize) -> Option<i64> {
        mean_sample(self.ds, self.policy, plane_raw_at(self.ds, plane, i, j), self.native)
    }

    /// Every sample of one tile into the cell `map` gives it (`factor` x `factor` samples to a pixel).
    pub fn add_tile(&self, tile: &TileRef, map: &[i32], factor: usize) -> MpasResult<()> {
        if map.iter().all(|&cell| cell < 0) { return Ok(()); }
        let (nz, sub) = (self.planes(), factor * factor);
        for z in 0..nz {
            let plane = self.ds.read_plane(tile, z)?;
            let mut run_slot = usize::MAX;
            let mut acc = 0i64;
            let mut n = 0i32;
            for j in 0..self.ds.index.tile_y as usize {
                for i in 0..self.ds.index.tile_x as usize {
                    let Some(raw) = self.sample(&plane, i, j) else { continue };
                    let pixel = j * self.ds.index.tile_x as usize + i;
                    for q in 0..sub {
                        let c = map[pixel * sub + q];
                        if c < 0 || !takes_samples(self.landmask, self.policy, c as usize) { continue; }
                        let slot = c as usize * nz + z;
                        if slot != run_slot {
                            if run_slot != usize::MAX {
                                flush_i64(&self.sums, run_slot, acc);
                                flush_i32(&self.count, run_slot, n);
                            }
                            run_slot = slot; acc = 0; n = 0;
                        }
                        acc = acc.wrapping_add(raw); n = n.wrapping_add(1);
                    }
                }
            }
            if run_slot != usize::MAX {
                flush_i64(&self.sums, run_slot, acc);
                flush_i32(&self.count, run_slot, n);
            }
        }
        Ok(())
    }

    /// The cells that take samples and have none in any plane.
    fn empty_cells(&self) -> Vec<usize> {
        let nz = self.planes();
        (0..self.count.len() / nz.max(1))
            .filter(|&c| takes_samples(self.landmask, self.policy, c)
                && self.count[c * nz..][..nz].iter().all(|n| n.load(Ordering::Relaxed) == 0))
            .collect()
    }

    /// One sample for each hit whose pixel holds a value; how many cells got one in the first plane.
    fn seed(&self, by_tile: BTreeMap<usize, Vec<(usize, usize, usize)>>) -> MpasResult<usize> {
        let (nz, mut seeded) = (self.planes(), 0);
        for (k, hits) in by_tile {
            for z in 0..nz {
                let plane = self.ds.read_plane(&self.ds.tiles[k], z)?;
                for &(c, i, j) in &hits {
                    let Some(raw) = self.sample(&plane, i, j) else { continue };
                    self.sums[c * nz + z].store(raw, Ordering::Relaxed);
                    self.count[c * nz + z].store(1, Ordering::Relaxed);
                    seeded += usize::from(z == 0);
                }
            }
        }
        Ok(seeded)
    }

    /// A cell no sample reached, being narrower than the samples lie apart, takes the pixel under its centre. One that
    /// still has none (all its pixels are blank) takes the nearest pixel that holds a value, and a month without a
    /// value of its plants the nearest month with one. Returns how many cells the first rule filled.
    ///
    /// Native knows neither: such a cell has an albedo of 8 per cent, a snow albedo of 0, no plants, and 0/0 for its
    /// height. With `native` only the first rule applies, and only a builder that always had it asks for it then.
    pub fn fill_cells_without_a_sample(&self, latitudes: &[f64], longitudes: &[f64]) -> MpasResult<usize> {
        let seeded = self.seed(self.ds.centre_pixels(latitudes, longitudes, &self.empty_cells()))?;
        if self.native || matches!(self.policy, MeanPolicy::Terrain) { return Ok(seeded); }
        let plants = matches!(self.policy, MeanPolicy::Green | MeanPolicy::Lai);
        let reach = if plants { nearest_plant_pixels(self.ds.index.dy) } else { NEAREST_VALUE_PIXELS };
        let holds = |raw: i64| mean_sample(self.ds, self.policy, raw, false).is_some();
        self.seed(self.ds.nearest_value_pixels(latitudes, longitudes, &self.empty_cells(), reach, &holds)?)?;
        if plants { fill_empty_months(&self.sums, &self.count, self.planes()); }
        Ok(seeded)
    }

    /// Integer accumulation followed by the RKIND assignment in each native driver.
    /// MPAS: mpas_init_atm_static.F:1559-1620,736-879,972-1113,488-640.
    pub fn means(&self) -> MpasResult<Vec<f32>> {
        let nz = self.planes();
        let mut out = checked_vec::<f32>(self.sums.len(), "continuous", "destination field")?;
        // MPAS: mpas_init_atm_static.F:1092-1098: no accumulated
        // albedo samples (including water) use unscaled fillVal=8.
        let fill = if matches!(self.policy, MeanPolicy::Albedo) { 8.0 } else { 0.0 };
        let scale = if matches!(self.policy, MeanPolicy::Green) { 1.0 } else { self.ds.index.scale_factor as f32 };
        for (slot, value) in out.iter_mut().enumerate() {
            let n = self.count[slot].load(Ordering::Relaxed);
            *value = if !takes_samples(self.landmask, self.policy, slot / nz)
                || (n == 0 && !matches!(self.policy, MeanPolicy::Terrain)) { fill } else {
                crate::static_native::scaled_mean(self.sums[slot].load(Ordering::Relaxed), n, scale)
            };
        }
        Ok(out)
    }
}

/// The same first rule for the soil mixture, whose count is one for the whole column: a land cell no sample reached
/// takes the column under its centre, and stays at 0 where the archive has none there. Without it such a cell had a soil
/// of no sand and no clay: 35,563 of 127,657 land cells of a 250 m Oklahoma region sampled 3 x 3 to a pixel.
pub(crate) fn fill_soil_columns_without_a_sample(
    ds: &GeogDataset, latitudes: &[f64], longitudes: &[f64], landmask: &[i32], sums: &[AtomicI64], count: &[AtomicI32],
) -> MpasResult<()> {
    let nz = ds.index.nz();
    let empty: Vec<usize> = (0..count.len())
        .filter(|&c| landmask[c] != 0 && count[c].load(Ordering::Relaxed) == 0).collect();
    for (k, hits) in ds.centre_pixels(latitudes, longitudes, &empty) {
        let first = ds.read_plane(&ds.tiles[k], 0)?;
        let holds = |i, j| ds.index.missing_value_rkind != Some(plane_raw_at(ds, &first, i, j) as f32);
        for z in 0..nz {
            let plane = ds.read_plane(&ds.tiles[k], z)?;
            for &(c, i, j) in hits.iter().filter(|&&(_, i, j)| holds(i, j)) {
                sums[c * nz + z].store(plane_raw_at(ds, &plane, i, j), Ordering::Relaxed);
                count[c].store(1, Ordering::Relaxed);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_month_without_a_value_takes_the_nearest_one_that_has_it() {
        let words = |v: &[i64]| -> Vec<AtomicI64> { v.iter().map(|&v| AtomicI64::new(v)).collect() };
        let counts = |v: &[i32]| -> Vec<AtomicI32> { v.iter().map(|&v| AtomicI32::new(v)).collect() };
        // One cell without its first and fifth month, one with every month, one without any.
        let (sum, n) = (words(&[0, 40, 50, 60, 0, 70, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0]),
            counts(&[0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]));
        fill_empty_months(&sum, &n, 6);
        let sum: Vec<i64> = sum.iter().map(|v| v.load(Ordering::Relaxed)).collect();
        assert_eq!(sum, [70, 40, 50, 60, 60, 70, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0]);
        let n: Vec<i32> = n.iter().map(|v| v.load(Ordering::Relaxed)).collect();
        assert_eq!(n, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]);
    }
}
