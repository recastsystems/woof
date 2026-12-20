//! Snow diagnostics in mm. SLR uses saved interval ends, not every model step.
use rayon::prelude::*;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnowMethod {
    LiquidEquivalent,
    TenToOne,
    Kuchera,
    /// A snow-to-liquid ratio supplied per cell for each interval (the NBM
    /// SNOWLR plane on the run's grid); `accumulate`'s fourth plane is that
    /// ratio, not a temperature.
    GivenRatio,
}
pub const EXCEEDANCE_MM: [f64; 4] = [25.4, 101.6, 203.2, 304.8];
/// NOAA forecast-guide Kuchera diagnostic with nonnegative floor.
pub fn kuchera_slr(t: f32) -> f32 {
    if !t.is_finite() {
        return f32::NAN;
    }
    let d = 271.16 - t;
    (if t > 271.16 { 12.0 + 2.0 * d } else { 12.0 + d }).max(0.0)
}
/// COUNTER WOBBLE. A decrease of a since-the-start counter this small is float32 rounding of the counter itself, not
/// a reset: 8 float32 steps of the counter's size, and one millionth of a millimetre for a counter near zero.
pub const COUNTER_WOBBLE_RELATIVE: f64 = 1.0e-6;
pub const COUNTER_WOBBLE_FLOOR_MM: f64 = 1.0e-6;

/// The change of a since-the-start counter (mm) over one saved interval: `now - before`, where a decrease no larger
/// than the counter's own float32 rounding (COUNTER WOBBLE) is no change, 0. A larger decrease is returned as it is
/// (negative): a reset or a restarted counter, which callers leave unknown. A missing value stays NaN.
/// WHAT BREAKAGE THIS PREVENTS (the NAM route, GFS 24 Nov 2026 00Z +60 h, 36 h, grid 218, 262,792 cells): the map frame's
/// precipitation is RAINNC + RAINC, each interpolated in float32, and the NAM route's RAINNC is itself the float32
/// difference total - convective, so in an hour with no new rain the sum moved by one float32 step (81 cells went down,
/// the worst by 9.5e-7 mm on 14.27 mm, the median by 1e-8 mm; RAINNC read -7e-10 mm at dry cells). Every such cell was
/// taken for a counter reset and its snow, sleet, freezing rain and rain totals were NaN for the rest of the run: holes
/// in every typed amount and snowfall map and in the point text (84 cells by hour 36, 3 of them from SNOWNC the same way).
pub fn counter_step(now: f64, before: f64) -> f64 {
    let step = now - before;
    if step < 0.0 && -step <= COUNTER_WOBBLE_RELATIVE * now.abs().max(before.abs()) + COUNTER_WOBBLE_FLOOR_MM {
        0.0
    } else {
        step
    }
}

/// Level-major native mass levels, surface through 500 hPa inclusive.
pub fn column_max(t: &[f64], p: &[f64], nz: usize, cells: usize) -> Result<Vec<f32>, String> {
    if nz == 0 || cells == 0 || nz.checked_mul(cells) != Some(t.len()) || p.len() != t.len() {
        return Err("temperature/pressure must have the same nonempty [nz,ny,nx] shape".into());
    }
    Ok((0..cells)
        .into_par_iter()
        .map(|i| {
            let mut best = f64::NEG_INFINITY;
            for k in 0..nz {
                let p = p[k * cells + i];
                if !p.is_finite() || p <= 0.0 || p > 1.0e30 {
                    return f32::NAN;
                }
                if p < 50000.0 {
                    break;
                }
                let t = t[k * cells + i];
                if !t.is_finite() || t <= 0.0 || t > 1.0e30 {
                    return f32::NAN;
                }
                best = best.max(t);
            }
            if best.is_finite() {
                best as f32
            } else {
                f32::NAN
            }
        })
        .collect())
}
pub fn accumulate(
    a: &mut [f32],
    prev: &[f32],
    curr: &[f32],
    t: &[f32],
    method: SnowMethod,
) -> Result<(), String> {
    if prev.len() != a.len()
        || curr.len() != a.len()
        || (matches!(method, SnowMethod::Kuchera | SnowMethod::GivenRatio) && t.len() != a.len())
    {
        return Err("snowfall interval planes have different lengths".into());
    }
    a.par_iter_mut().enumerate().for_each(|(i, a)| {
        // COUNTER WOBBLE: a float32 step down, or a counter a rounding step below zero, is no snow, not a reset.
        let d = curr[i] - prev[i];
        let d = if d < 0.0 && counter_step(f64::from(curr[i]), f64::from(prev[i])) == 0.0 { 0.0 } else { d };
        let ratio = match method {
            SnowMethod::LiquidEquivalent => 1.0,
            SnowMethod::TenToOne => 10.0,
            SnowMethod::Kuchera => kuchera_slr(t[i]),
            // A missing or negative supplied ratio leaves the cell unknown.
            SnowMethod::GivenRatio => {
                if t[i].is_finite() && t[i] >= 0.0 { t[i] } else { f32::NAN }
            }
        };
        if prev[i].is_finite()
            && f64::from(prev[i]) >= -COUNTER_WOBBLE_FLOOR_MM
            && d.is_finite()
            && d >= 0.0
            && ratio.is_finite()
            && a.is_finite()
        {
            *a += d * ratio;
        } else {
            *a = f32::NAN;
        }
    });
    Ok(())
}
/// SNOWH is standing depth in m. Negative changes retain melt and settling.
pub fn depth_change_mm(c: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
    if c.len() != b.len() {
        return Err("snow depth planes have different lengths".into());
    }
    Ok(c.par_iter()
        .zip(b)
        .map(|(&c, &b)| {
            if c.is_finite() && b.is_finite() && c >= 0.0 && b >= 0.0 {
                (c - b) * 1000.0
            } else {
                f32::NAN
            }
        })
        .collect())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn intervals_and_resets() {
        let mut a = vec![0.; 3];
        accumulate(
            &mut a,
            &[2.; 3],
            &[3., 1., f32::NAN],
            &[272.16; 3],
            SnowMethod::Kuchera,
        )
        .unwrap();
        assert!((a[0] - 10.).abs() < 0.001);
        assert!(a[1].is_nan() && a[2].is_nan());
        accumulate(
            &mut a,
            &[3., 1., 0.],
            &[4., 2., 1.],
            &[269.16; 3],
            SnowMethod::Kuchera,
        )
        .unwrap();
        assert!((a[0] - 24.).abs() < 0.001);
        assert!(a[1].is_nan() && a[2].is_nan());
    }
    #[test]
    fn a_rounding_step_down_is_no_change_and_a_reset_stays_a_reset() {
        // the NAM route, GFS 24 Nov 2026 00Z +60 h, grid 218 cell (41, 579), 19.46N 67.93W: RAINNC and RAINC of the map
        // frame at hours 27 and 28 (float32, as stored). Nothing fell; the sum went down by one float32 step.
        let (nc27, c27, nc28, c28) = (12.754700660705566f32, 1.5113532543182373f32, 12.75469970703125f32, 1.5113532543182373f32);
        let (before, now) = (f64::from(nc27) + f64::from(c27), f64::from(nc28) + f64::from(c28));
        assert!(now < before && before - now < 1.0e-6, "the stored counters do go down: {}", before - now);
        assert_eq!(counter_step(now, before), 0.0);
        // a dry cell whose RAINNC is a rounding step below zero (hour 16 of the same cell: -6.18e-10 mm)
        assert_eq!(counter_step(-7.263547541214166e-10, 7.540930102578614e-10), 0.0);
        // real precipitation, however small beside the total, is kept; a real reset stays negative; missing stays missing
        assert_eq!(counter_step(14.2752, 14.2661), 14.2752 - 14.2661);
        assert!(counter_step(0.0, 14.27) < -14.0);
        assert!(counter_step(14.266, 14.27) < 0.0);
        assert!(counter_step(f64::NAN, 1.0).is_nan() && counter_step(1.0, f64::NAN).is_nan());
        // the single run's snowfall windows: the same cell-hours are 0 snow, not NaN; a reset still is
        let mut a = vec![1.0f32; 3];
        accumulate(&mut a, &[nc27 + c27, -6.2e-10, 5.0], &[nc28 + c28, 0.0, 1.0], &[272.16; 3], SnowMethod::TenToOne).unwrap();
        assert_eq!(&a[..2], &[1.0, 1.0]);
        assert!(a[2].is_nan());
    }
    #[test]
    fn given_ratio_multiplies_each_interval_and_keeps_missing_unknown() {
        let mut a = vec![0.; 3];
        accumulate(&mut a, &[0.; 3], &[2., 2., 2.], &[15., f32::NAN, 0.], SnowMethod::GivenRatio).unwrap();
        assert!((a[0] - 30.).abs() < 1e-5);
        assert!(a[1].is_nan());
        assert_eq!(a[2], 0.);
        accumulate(&mut a, &[2.; 3], &[3., 3., 3.], &[8., 8., 8.], SnowMethod::GivenRatio).unwrap();
        assert!((a[0] - 38.).abs() < 1e-5);
        assert!(a[1].is_nan());
        assert!((a[2] - 8.).abs() < 1e-5);
        assert!(accumulate(&mut a, &[2.; 3], &[3.; 3], &[1.; 2], SnowMethod::GivenRatio).is_err());
    }
    #[test]
    fn signed_depth() {
        let a = depth_change_mm(&[0.15, 0.3, f32::NAN], &[0.2, 0.1, 0.]).unwrap();
        assert!((a[0] + 50.).abs() < 0.001 && (a[1] - 200.).abs() < 0.001);
        assert!(a[2].is_nan());
    }
}
