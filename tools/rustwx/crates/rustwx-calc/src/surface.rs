//! Surface diagnostics that more than one writer must compute the same way: the map renderer (rw-wrfbatch, its
//! `apcp` plane) and the any-point column store's surface section (rw-soundings `--columns`), so a
//! value a point forecast reads from the store is the value the map draws at that point.
//!
//! Moved here from rw-wrfbatch's `wrf_process.rs` (`clean_values`, `total_precip`) without a change
//! of arithmetic; the renderer now calls these.

/// A history value as the renderer keeps it: NaN for a non-finite value, WRF's fill words (|v| >= 1e30) and the
/// -9999-style missing markers (v <= -9998), else the value as f32.
#[inline]
pub fn clean_value(value: f64) -> f32 {
    if !value.is_finite() || value.abs() >= 1.0e30 || value <= -9998.0 {
        f32::NAN
    } else {
        value as f32
    }
}

/// Every value of a plane through [`clean_value`].
pub fn clean_values(values: &[f64]) -> Vec<f32> {
    values.iter().map(|v| clean_value(*v)).collect()
}

/// The run's total precipitation (kg m-2 = mm) from its accumulation planes, summed in the order given in f32 (the
/// renderer's `apcp`: RAINC, RAINNC, RAINSH, each the planes that exist): a point where any plane is not finite is
/// NaN. `None` when no plane is given.
pub fn total_precip(planes: &[&[f64]], cells: usize) -> Option<Vec<f32>> {
    if planes.is_empty() {
        return None;
    }
    let mut total = vec![0.0f32; cells];
    for plane in planes {
        for (accum, value) in total.iter_mut().zip(plane.iter().map(|v| clean_value(*v))) {
            if value.is_finite() {
                *accum += value;
            } else {
                *accum = f32::NAN;
            }
        }
    }
    Some(total)
}

/// The physical range a reflectivity value must lie in (dBZ): WRF and third-party NetCDF writers use several
/// large-magnitude fill conventions (-999, -8888, -9999, +9999), rejected before a vertical maximum or a linear-Z
/// interpolation can turn them into a false echo.
pub const MIN_VALID_REFLECTIVITY_DBZ: f64 = -100.0;
pub const MAX_VALID_REFLECTIVITY_DBZ: f64 = 120.0;

#[inline]
pub fn valid_reflectivity_dbz(value: f64) -> bool {
    value.is_finite() && (MIN_VALID_REFLECTIVITY_DBZ..=MAX_VALID_REFLECTIVITY_DBZ).contains(&value)
}

/// Composite reflectivity: the largest valid value of each column of a [nz][cells] dBZ volume, NaN where no level
/// holds one (the renderer's composite map from REFL_10CM).
pub fn composite_reflectivity_from_dbz(dbz_3d: &[f64], nz: usize, cells: usize) -> Result<Vec<f64>, String> {
    let expected = nz
        .checked_mul(cells)
        .ok_or_else(|| "reflectivity volume length overflows the platform address space".to_string())?;
    if dbz_3d.len() != expected {
        return Err(format!(
            "reflectivity volume requires {expected} values for {nz} levels and {cells} columns, got {}",
            dbz_3d.len()
        ));
    }
    let mut composite = vec![f64::NAN; cells];
    for k in 0..nz {
        let offset = k * cells;
        for ij in 0..cells {
            let value = dbz_3d[offset + ij];
            if valid_reflectivity_dbz(value) && (!composite[ij].is_finite() || value > composite[ij]) {
                composite[ij] = value;
            }
        }
    }
    Ok(composite)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precip_sums_in_order_and_a_missing_plane_value_is_nan() {
        let a = [1.0, 2.0, f64::NAN];
        let b = [0.5, 1e31, 3.0];
        let t = total_precip(&[&a, &b], 3).unwrap();
        assert_eq!(t[0], 1.5);
        assert!(t[1].is_nan());
        assert!(t[2].is_nan());
        assert!(total_precip(&[], 3).is_none());
    }
}
