//! Precipitation type at the ground from the microphysics: the one classifier the map renderer (rw-wrfbatch
//! `push_precip_type`, the `precipitation_type` and `categorical_*` maps) and the any-point column store's surface
//! section (rw-soundings `--columns`, planes `ptype_*` and `warm_layer_aloft`) both call, so the type a point
//! forecast reads is the type the map draws at that point.
//!
//! Moved here from rw-wrfbatch's `wrf_process.rs` `push_precip_type` without a change of arithmetic.
//!
//! Method: hydrometeor fall FLUX at the lowest model level (rho q Vt, with Vt 5 m/s rain, 1 m/s snow, 3 m/s
//! graupel); precipitation where the liquid-equivalent rate reaches 0.1 mm/h. Frozen share >= 0.7: snow, or ice
//! pellets when graupel outweighs snow beneath a melting layer (T > 0 C within 3 km above a sub-freezing 2 m).
//! Frozen share <= 0.3: rain, or freezing rain where T2 <= 0 C. Between: a mix, rain and snow both set.
use rayon::prelude::*;

/// The four flags, in the renderer's order.
pub const RAIN: usize = 0;
pub const FREEZING_RAIN: usize = 1;
pub const ICE_PELLETS: usize = 2;
pub const SNOW: usize = 3;

const FREEZING_K: f64 = 273.15;
/// The melting layer counts when it is this far above the ground or lower (m).
const WARM_LAYER_TOP_M: f64 = 3000.0;
/// The lowest-level fall flux that counts as precipitation (mm/h liquid equivalent).
const MIN_RATE_MM_H: f64 = 0.1;

/// Whether a column has a melting layer within 3 km above a sub-freezing 2 m: T2 <= 0 C and some mass level at or
/// below 3,000 m above ground warmer than 0 C. `temp_k` and `height_agl_m` are level-major [nz][cells]. False where T2
/// is not finite or not above 0 K.
pub fn warm_layer_aloft(temp_k: &[f64], height_agl_m: &[f64], t2_k: &[f64], nz: usize, cells: usize) -> Vec<bool> {
    (0..cells)
        .into_par_iter()
        .map(|i| {
            let t = t2_k[i];
            t.is_finite()
                && t > 0.0
                && t <= FREEZING_K
                && (0..nz).any(|k| {
                    let z = height_agl_m[k * cells + i];
                    z <= WARM_LAYER_TOP_M && temp_k[k * cells + i] > FREEZING_K
                })
        })
        .collect()
}

/// The four flags (0 or 1; NaN where T2 or PSFC is not usable) per cell, from the LOWEST level's rain, snow and
/// graupel mixing ratios (the first `cells` values of each volume are enough), T2 (K), PSFC (Pa) and
/// [`warm_layer_aloft`]. Graupel is optional (a microphysics without it never calls ice pellets).
pub fn classify(
    qrain: &[f64],
    qsnow: &[f64],
    qgraup: Option<&[f64]>,
    t2_k: &[f64],
    psfc_pa: &[f64],
    warm_aloft: &[bool],
    cells: usize,
) -> [Vec<f32>; 4] {
    let per: Vec<[f32; 4]> = (0..cells)
        .into_par_iter()
        .map(|i| {
            let (t, p) = (t2_k[i], psfc_pa[i]);
            let mut out = [0.0f32; 4];
            if !t.is_finite() || !p.is_finite() || t <= 0.0 {
                return [f32::NAN; 4];
            }
            let rho = p / (287.04 * t);
            let r = qrain[i].max(0.0) * 5.0;
            let s = qsnow[i].max(0.0) * 1.0;
            let g = qgraup.map_or(0.0, |q| q[i].max(0.0)) * 3.0;
            let rate_mm_h = rho * (r + s + g) * 3600.0;
            if !rate_mm_h.is_finite() || rate_mm_h < MIN_RATE_MM_H {
                return out;
            }
            let frozen = (s + g) / (r + s + g);
            if frozen >= 0.7 {
                if g > s && warm_aloft[i] {
                    out[ICE_PELLETS] = 1.0
                } else {
                    out[SNOW] = 1.0
                }
            } else if frozen <= 0.3 {
                if t <= FREEZING_K {
                    out[FREEZING_RAIN] = 1.0
                } else {
                    out[RAIN] = 1.0
                }
            } else {
                out[RAIN] = 1.0;
                out[SNOW] = 1.0;
            }
            out
        })
        .collect();
    let mut flags: [Vec<f32>; 4] = [vec![0.0; cells], vec![0.0; cells], vec![0.0; cells], vec![0.0; cells]];
    for (i, f) in per.into_iter().enumerate() {
        for k in 0..4 {
            flags[k][i] = f[k];
        }
    }
    flags
}

/// The four flags and rain's liquid share per cell, as the renderer's amounts by type use them (rw-wrfbatch
/// `wrf_process::precip_type_cells`, which `ptype_series` types each saved frame with): [`classify`]'s flags, and
/// with `skin` (TSK) a liquid cell is also freezing rain where the ground is below 273.15 K (the ensemble's FRAM and
/// type kernels' gate). The share is 1 for rain, the rain part of a rain-snow mix (float32), else 0; NaN with the
/// flags where T2 or PSFC is not usable.
#[allow(clippy::too_many_arguments)]
pub fn classify_with_share(
    qrain: &[f64],
    qsnow: &[f64],
    qgraup: Option<&[f64]>,
    t2_k: &[f64],
    psfc_pa: &[f64],
    skin_k: Option<&[f64]>,
    warm_aloft: &[bool],
    cells: usize,
) -> ([Vec<f32>; 4], Vec<f32>) {
    let per: Vec<([f32; 4], f32)> = (0..cells)
        .into_par_iter()
        .map(|i| {
            let (t, p) = (t2_k[i], psfc_pa[i]);
            let mut out = [0.0f32; 4];
            if !t.is_finite() || !p.is_finite() || t <= 0.0 {
                return ([f32::NAN; 4], f32::NAN);
            }
            let rho = p / (287.04 * t);
            let r = qrain[i].max(0.0) * 5.0;
            let s = qsnow[i].max(0.0) * 1.0;
            let g = qgraup.map_or(0.0, |q| q[i].max(0.0)) * 3.0;
            let rate_mm_h = rho * (r + s + g) * 3600.0;
            if !rate_mm_h.is_finite() || rate_mm_h < MIN_RATE_MM_H {
                return (out, 0.0);
            }
            let frozen = (s + g) / (r + s + g);
            let mut share = 0.0f32;
            if frozen >= 0.7 {
                if g > s && warm_aloft[i] {
                    out[ICE_PELLETS] = 1.0
                } else {
                    out[SNOW] = 1.0
                }
            } else if frozen <= 0.3 {
                let cold_ground = skin_k.is_some_and(|k| k[i].is_finite() && k[i] < FREEZING_K);
                if t <= FREEZING_K || cold_ground {
                    out[FREEZING_RAIN] = 1.0
                } else {
                    out[RAIN] = 1.0;
                    share = 1.0;
                }
            } else {
                out[RAIN] = 1.0;
                out[SNOW] = 1.0;
                share = (r / (r + s + g)) as f32;
            }
            (out, share)
        })
        .collect();
    let mut flags: [Vec<f32>; 4] = [vec![0.0; cells], vec![0.0; cells], vec![0.0; cells], vec![0.0; cells]];
    let mut share = vec![0.0f32; cells];
    for (i, (f, s)) in per.into_iter().enumerate() {
        for k in 0..4 {
            flags[k][i] = f[k];
        }
        share[i] = s;
    }
    (flags, share)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two levels, six columns: snow, ice pellets under a melting layer, freezing rain, rain, a rain-snow mix, and
    /// none.
    #[test]
    fn the_four_types_and_the_mix() {
        let cells = 6;
        let t2 = [268.0, 268.0, 271.0, 280.0, 274.0, 268.0];
        let ps = [100000.0; 6];
        //            snow   pellets freezing rain   mix    none
        let qr = [0.0, 0.0, 1e-4, 1e-4, 1e-4, 0.0];
        let qs = [5e-4, 1e-5, 0.0, 0.0, 5e-4, 0.0];
        let qg = [0.0, 3e-4, 0.0, 0.0, 0.0, 0.0];
        // level 0 (near the ground) then level 1 (1.5 km): column 1 warm aloft
        let temp = [268.0, 268.0, 271.0, 280.0, 274.0, 268.0, 265.0, 276.0, 276.0, 275.0, 272.0, 265.0];
        let hagl = [10.0; 6].iter().chain([1500.0; 6].iter()).copied().collect::<Vec<_>>();
        let warm = warm_layer_aloft(&temp, &hagl, &t2, 2, cells);
        assert_eq!(warm, vec![false, true, true, false, false, false]);
        let f = classify(&qr, &qs, Some(&qg), &t2, &ps, &warm, cells);
        let row = |i: usize| [f[0][i], f[1][i], f[2][i], f[3][i]];
        assert_eq!(row(0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(row(1), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(row(2), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(row(3), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(row(4), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(row(5), [0.0, 0.0, 0.0, 0.0]);
        // Without graupel the pellet column's flux is its snow's alone, below 0.1 mm/h: no precipitation.
        let f = classify(&qr, &qs, None, &t2, &ps, &warm, cells);
        assert_eq!([f[0][1], f[1][1], f[2][1], f[3][1]], [0.0, 0.0, 0.0, 0.0]);
        // An unusable 2 m temperature is missing, not "no precipitation".
        let f = classify(&qr, &qs, Some(&qg), &[f64::NAN; 6], &ps, &warm, cells);
        assert!(f[3][0].is_nan());
    }

    /// The amounts' classifier gives classify's flags, a cold skin under warm 2 m air turns rain into freezing rain,
    /// and the shares are rain's: 1 for rain, the rain part of the mix, 0 otherwise.
    #[test]
    fn the_amounts_classifier_and_its_shares() {
        let cells = 6;
        let t2 = [268.0, 268.0, 271.0, 280.0, 274.0, 268.0];
        let ps = [100000.0; 6];
        let qr = [0.0, 0.0, 1e-4, 1e-4, 1e-4, 0.0];
        let qs = [5e-4, 1e-5, 0.0, 0.0, 5e-4, 0.0];
        let qg = [0.0, 3e-4, 0.0, 0.0, 0.0, 0.0];
        let warm = [false, true, true, false, false, false];
        let plain = classify(&qr, &qs, Some(&qg), &t2, &ps, &warm, cells);
        let (f, share) = classify_with_share(&qr, &qs, Some(&qg), &t2, &ps, None, &warm, cells);
        assert_eq!(f, plain);
        assert_eq!(share[3], 1.0);
        assert_eq!(share[4], (5e-4 / (5e-4 + 5e-4)) as f32);
        assert_eq!([share[0], share[1], share[2], share[5]], [0.0; 4]);
        let skin = [268.0, 268.0, 271.0, 272.0, 274.0, 268.0];
        let (f, share) = classify_with_share(&qr, &qs, Some(&qg), &t2, &ps, Some(&skin), &warm, cells);
        assert_eq!([f[0][3], f[1][3]], [0.0, 1.0]);
        assert_eq!(share[3], 0.0);
    }
}
