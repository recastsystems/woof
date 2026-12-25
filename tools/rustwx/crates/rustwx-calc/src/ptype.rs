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
//! Frozen share <= 0.3: rain, or freezing rain where T2 <= 0 C or the ground is below it. Between: snow and rain both
//! set, or snow and freezing rain where T2 <= 0 C: no rain falls as rain into freezing air (Benjamin et al. 2016, Weather
//! and Forecasting 31, 609-619, section 3a: rain at a 2 m temperature below 0 C is diagnosed freezing rain, beside snow
//! or not). THE BREAKAGE THIS PREVENTS (21 Dec 2026): the type map called every such mix rain and snow, down to -6 C at
//! 2 m, over an area larger than its freezing rain (1,792 and 1,087 of 29,751 wet cells of a 5 Jan 2025 3 km frame),
//! while the run's own amounts counted the same water as freezing rain.
//!
//! Where the 2 m air is 3 C or more ([`NO_ICE_AT_K`]) the type is rain whatever falls (Benjamin et al. 2016, section 3a: "If
//! the 2-m temperature is >= 3 C, rain is diagnosed instead"; no sleet above 3 C, to keep hail out). THE BREAKAGE THIS
//! PREVENTS (22 Dec 2026): hail and melting graupel under warm storms were typed snow, and up to 1.4 in of 10:1 snow was
//! drawn over Oklahoma where the air never fell below 10 C.
use rayon::prelude::*;

/// The four flags, in the renderer's order.
pub const RAIN: usize = 0;
pub const FREEZING_RAIN: usize = 1;
pub const ICE_PELLETS: usize = 2;
pub const SNOW: usize = 3;

const FREEZING_K: f64 = 273.15;
/// The 2 m temperature (K) from which nothing that lands is snow, sleet or freezing rain: ice there is hail or melting
/// graupel, and its water is rain. 3 C in the 32 bits the histories hold, so that 3.00 C is 3 C here and in the ensemble's
/// kernels (precip_type.cu, ice_accretion.cu).
pub const NO_ICE_AT_K: f64 = 276.15_f32 as f64;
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

/// The precipitation falling at the lowest level in millimetres of water an hour, from the fluxes [`classify`] types a
/// cell by (NaN where T2 or PSFC is not usable).
pub fn fall_rate_mm_h(
    qrain: &[f64],
    qsnow: &[f64],
    qgraup: Option<&[f64]>,
    t2_k: &[f64],
    psfc_pa: &[f64],
    cells: usize,
) -> Vec<f32> {
    (0..cells)
        .into_par_iter()
        .map(|i| {
            let (t, p) = (t2_k[i], psfc_pa[i]);
            if !t.is_finite() || !p.is_finite() || t <= 0.0 {
                return f32::NAN;
            }
            let flux = qrain[i].max(0.0) * 5.0 + qsnow[i].max(0.0) + qgraup.map_or(0.0, |q| q[i].max(0.0)) * 3.0;
            (p / (287.04 * t) * flux * 3600.0) as f32
        })
        .collect()
}

/// The four flags (0 or 1; NaN where T2 or PSFC is not usable) per cell, from the LOWEST level's rain, snow and
/// graupel mixing ratios (the first `cells` values of each volume are enough), T2 (K), PSFC (Pa), the skin temperature
/// (TSK, K) where the frame has it, and [`warm_layer_aloft`]. Graupel is optional (a microphysics without it never calls
/// ice pellets).
#[allow(clippy::too_many_arguments)]
pub fn classify(
    qrain: &[f64],
    qsnow: &[f64],
    qgraup: Option<&[f64]>,
    t2_k: &[f64],
    psfc_pa: &[f64],
    skin_k: Option<&[f64]>,
    warm_aloft: &[bool],
    cells: usize,
) -> [Vec<f32>; 4] {
    classify_with_share(qrain, qsnow, qgraup, t2_k, psfc_pa, skin_k, warm_aloft, cells).0
}

/// The four flags and rain's liquid share per cell, as the renderer's amounts by type use them (rw-wrfbatch
/// `wrf_process::precip_type_cells`, which `ptype_series` types each saved frame with): the maps' flags; with
/// `skin` (TSK) a liquid cell is also freezing rain where the ground is below 273.15 K (the ensemble's FRAM and type
/// kernels' gate). The share is 1 for rain, the rain part of a rain-snow mix (float32), else 0; NaN with the flags where
/// T2 or PSFC is not usable.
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
            let no_ice = t >= NO_ICE_AT_K;
            let frozen = if no_ice { 0.0 } else { (s + g) / (r + s + g) };
            let mut share = 0.0f32;
            if frozen >= 0.7 {
                if g > s && warm_aloft[i] {
                    out[ICE_PELLETS] = 1.0
                } else {
                    out[SNOW] = 1.0
                }
            } else if frozen <= 0.3 {
                let cold_ground = skin_k.is_some_and(|k| k[i].is_finite() && (k[i] as f32) < FREEZING_K as f32);
                if t <= FREEZING_K || (cold_ground && !no_ice) {
                    out[FREEZING_RAIN] = 1.0
                } else {
                    out[RAIN] = 1.0;
                    share = 1.0;
                }
            } else if t <= FREEZING_K {
                out[FREEZING_RAIN] = 1.0;
                out[SNOW] = 1.0;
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
        let f = classify(&qr, &qs, Some(&qg), &t2, &ps, None, &warm, cells);
        let row = |i: usize| [f[0][i], f[1][i], f[2][i], f[3][i]];
        assert_eq!(row(0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(row(1), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(row(2), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(row(3), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(row(4), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(row(5), [0.0, 0.0, 0.0, 0.0]);
        let rate = fall_rate_mm_h(&qr, &qs, Some(&qg), &t2, &ps, cells);
        assert_eq!(rate[5], 0.0);
        assert!((rate[3] - 1.0e5 / (287.04 * 280.0) * 5.0e-4 * 3600.0).abs() < 1.0e-4, "rain at 5 m/s");
        for i in 0..cells {
            assert_eq!(rate[i] >= 0.1, row(i) != [0.0; 4], "a typed cell is one with a rate of 0.1 mm/h, cell {i}");
        }
        // Without graupel the pellet column's flux is its snow's alone, below 0.1 mm/h: no precipitation.
        let f = classify(&qr, &qs, None, &t2, &ps, None, &warm, cells);
        assert_eq!([f[0][1], f[1][1], f[2][1], f[3][1]], [0.0, 0.0, 0.0, 0.0]);
        // An unusable 2 m temperature is missing, not "no precipitation".
        let f = classify(&qr, &qs, Some(&qg), &[f64::NAN; 6], &ps, None, &warm, cells);
        assert!(f[3][0].is_nan());
    }

    /// A mix below 0 C is snow and freezing rain, never rain (Benjamin et al. 2016); above it, snow and rain.
    #[test]
    fn a_mix_in_freezing_air_is_not_rain() {
        let (t2, ps) = ([267.0, 273.0, 273.3], [100000.0; 3]);
        let (qr, qs) = ([1e-4; 3], [5e-4; 3]);
        let (flags, share) = classify_with_share(&qr, &qs, None, &t2, &ps, None, &[true, true, false], 3);
        let row = |i: usize| [flags[RAIN][i], flags[FREEZING_RAIN][i], flags[ICE_PELLETS][i], flags[SNOW][i]];
        assert_eq!([row(0), row(1), row(2)], [[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]);
        assert_eq!((share[0], share[1], share[2]), (0.0, 0.0, 0.5));
    }

    /// Hail and melting graupel under a warm storm are rain at 3 C or more, and frozen ground makes no freezing rain there;
    /// just below 3 C all is as it was.
    #[test]
    fn nothing_is_snow_or_ice_at_3_c() {
        let below = f64::from(f32::from_bits(276.15f32.to_bits() - 1));
        let at = f64::from(276.15f32);      // 3.00 C as a history holds it, a hair under 276.15
        let (t2, ps) = ([at, below, at, below, 285.0, 285.0], [100000.0; 6]);
        //         graupel alone      a mix           rain on frozen ground, a mix with hail
        let (qr, qs) = ([0.0, 0.0, 1e-4, 1e-4, 1e-4, 1e-4], [0.0, 0.0, 5e-4, 5e-4, 0.0, 0.0]);
        let qg = [5e-4, 5e-4, 0.0, 0.0, 0.0, 3e-4];
        let skin = [280.0, 280.0, 280.0, 280.0, 270.0, 280.0];
        let (flags, share) = classify_with_share(&qr, &qs, Some(&qg), &t2, &ps, Some(&skin), &[false; 6], 6);
        let row = |i: usize| [flags[RAIN][i], flags[FREEZING_RAIN][i], flags[ICE_PELLETS][i], flags[SNOW][i]];
        let (rain, snow, both) = ([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!([row(0), row(1), row(2), row(3), row(4), row(5)], [rain, snow, rain, both, rain, rain]);
        assert_eq!([share[0], share[2], share[4], share[5]], [1.0; 4]);
    }

    /// The amounts' classifier gives classify's flags, a cold skin under 2 C air turns rain into freezing rain,
    /// and the shares are rain's: 1 for rain, the rain part of the mix, 0 otherwise.
    #[test]
    fn the_amounts_classifier_and_its_shares() {
        let cells = 6;
        let t2 = [268.0, 268.0, 271.0, 275.0, 274.0, 268.0];
        let ps = [100000.0; 6];
        let qr = [0.0, 0.0, 1e-4, 1e-4, 1e-4, 0.0];
        let qs = [5e-4, 1e-5, 0.0, 0.0, 5e-4, 0.0];
        let qg = [0.0, 3e-4, 0.0, 0.0, 0.0, 0.0];
        let warm = [false, true, true, false, false, false];
        let plain = classify(&qr, &qs, Some(&qg), &t2, &ps, None, &warm, cells);
        let (f, share) = classify_with_share(&qr, &qs, Some(&qg), &t2, &ps, None, &warm, cells);
        assert_eq!(f, plain);
        assert_eq!(share[3], 1.0);
        assert_eq!(share[4], (5e-4 / (5e-4 + 5e-4)) as f32);
        assert_eq!([share[0], share[1], share[2], share[5]], [0.0; 4]);
        let skin = [268.0, 268.0, 271.0, 272.0, 274.0, 268.0];
        let (f, share) = classify_with_share(&qr, &qs, Some(&qg), &t2, &ps, Some(&skin), &warm, cells);
        assert_eq!([f[0][3], f[1][3]], [0.0, 1.0]);
        assert_eq!(share[3], 0.0);
        // Melting snow is held at 273.15 K, which a binary32 field stores as 273.1499939: the ground is not below it.
        let skin = [268.0, 268.0, 271.0, f64::from(273.15f32), 274.0, 268.0];
        let (f, _) = classify_with_share(&qr, &qs, Some(&qg), &t2, &ps, Some(&skin), &warm, cells);
        assert_eq!([f[0][3], f[1][3]], [1.0, 0.0]);
    }
}
