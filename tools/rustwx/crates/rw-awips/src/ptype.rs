//! Precipitation type, in GRIB2 code table 4.201.
//!
//! At the ground the four flags are the map renderer's classifier
//! (`rustwx_calc::ptype`), so the exported type is the one the
//! precipitation-type map draws.  The code adds what the flags cannot say:
//! graupel and hail.  On model levels the same fall-flux shares decide, with
//! the cell's own temperature in place of the 2 m temperature.

use rayon::prelude::*;

use crate::catalog::ptype_code as code;
use crate::hail::HAIL_MIN_DIAMETER_M;
use crate::history::Columns;
use crate::{refuse, Result};

const FREEZING_K: f32 = 273.15;
/// Fall speeds (m/s) of the classifier, and hail's.
const FALL: [f32; 4] = [5.0, 1.0, 3.0, 15.0];
const MIN_RATE_MM_H: f32 = 0.1;

/// Rain, snow-like, graupel-like and hail mixing ratios of one cell.
///
/// P3 has one ice: its rime mass falls as graupel and the rest as snow, the
/// split its own rime fraction makes.  Other schemes' cloud ice does not
/// precipitate here, as in the renderer.
fn masses(c: &Columns, i: usize) -> [f32; 4] {
    let at = |s: usize| c.mass[s].as_ref().map_or(0.0, |v| v[i]).max(0.0);
    match &c.p3 {
        Some(p) => {
            let mut total = at(2);
            let mut rime = p.rime[i].max(0.0);
            if let Some(b) = &p.second {
                total += b[0][i].max(0.0);
                rime += b[2][i].max(0.0);
            }
            let rime = rime.min(total);
            [at(0), total - rime, rime, 0.0]
        }
        None => [at(0), at(1), at(3), at(4)],
    }
}

pub struct Ground {
    pub code: Vec<f32>,
    /// Rain, freezing rain, ice pellets, snow (0, 1 or missing).
    pub flags: [Vec<f32>; 4],
}

pub fn ground(c: &Columns, hail: Option<&[f32]>) -> Result<Ground> {
    let cells = c.cells();
    let (Some(t2), Some(psfc)) = (&c.t2, &c.psfc) else {
        return Err(refuse("the history carries no T2 or PSFC, which decide between rain and freezing rain at the ground"));
    };
    let wide = |v: &[f32]| -> Vec<f64> { v.par_iter().map(|x| f64::from(*x)).collect() };
    let split: Vec<[f32; 4]> = (0..cells).into_par_iter().map(|i| masses(c, i)).collect();
    let pick = |s: usize| -> Vec<f64> { split.iter().map(|m| f64::from(m[s])).collect() };
    // The classifier knows three species; hail falls with graupel there.
    let frozen: Vec<f64> = split.iter().map(|m| f64::from(m[2] + m[3])).collect();
    let height: Vec<f64> = (0..c.height.len()).into_par_iter().map(|i| c.height[i] - c.terrain[i % cells]).collect();
    let (t2, psfc) = (wide(t2), wide(psfc));
    let skin = c.skin.as_deref().map(wide);
    let warm = rustwx_calc::ptype::warm_layer_aloft(&c.temperature, &height, &t2, c.nz, cells);
    let (flags, _) = rustwx_calc::ptype::classify_with_share(&pick(0), &pick(1), Some(&frozen), &t2, &psfc, skin.as_deref(), &warm, cells);
    let code = (0..cells)
        .into_par_iter()
        .map(|i| {
            let [rain, freezing, pellets, snow] = [0, 1, 2, 3].map(|k| flags[k][i]);
            if rain.is_nan() {
                return f32::NAN;
            }
            let on = |f: f32| f > 0.5;
            if !(on(rain) || on(freezing) || on(pellets) || on(snow)) {
                return code::NONE;
            }
            let m = split[i];
            let flux: [f32; 4] = std::array::from_fn(|s| m[s] * FALL[s]);
            let stone = hail.is_some_and(|h| h[i] >= HAIL_MIN_DIAMETER_M) || flux[3] > flux[0] + flux[1] + flux[2];
            if stone {
                code::HAIL
            } else if on(freezing) {
                code::FREEZING_RAIN
            } else if on(pellets) {
                code::ICE_PELLETS
            } else if on(rain) && on(snow) {
                code::RAIN_AND_SNOW
            } else if on(rain) {
                code::RAIN
            } else if flux[2] > flux[1] {
                code::GRAUPEL
            } else if t2[i] > f64::from(FREEZING_K) {
                code::WET_SNOW
            } else {
                code::SNOW
            }
        })
        .collect();
    Ok(Ground { code, flags })
}

/// The type in every model cell.
pub fn aloft(c: &Columns, hail: Option<&[f32]>) -> Vec<f32> {
    (0..c.pressure.len())
        .into_par_iter()
        .with_min_len(4096)
        .map(|i| {
            let (p, t) = (c.pressure[i], c.temperature[i] as f32);
            if !p.is_finite() || !t.is_finite() {
                return f32::NAN;
            }
            one(masses(c, i), p / (287.04 * t), t, hail.map(|h| h[i]))
        })
        .collect()
}

fn one(m: [f32; 4], density: f32, t: f32, hail: Option<f32>) -> f32 {
    let flux: [f32; 4] = std::array::from_fn(|s| density * m[s] * FALL[s] * 3600.0);
    let total: f32 = flux.iter().sum();
    if !(total >= MIN_RATE_MM_H) {
        return code::NONE;
    }
    if hail.is_some_and(|d| d >= HAIL_MIN_DIAMETER_M) || flux[3] > total - flux[3] {
        return code::HAIL;
    }
    let frozen = (total - flux[0]) / total;
    if frozen >= 0.7 {
        if flux[2] > flux[1] {
            code::GRAUPEL
        } else if t > FREEZING_K {
            code::WET_SNOW
        } else {
            code::SNOW
        }
    } else if frozen > 0.3 {
        code::RAIN_AND_SNOW
    } else if t < FREEZING_K {
        code::FREEZING_RAIN
    } else {
        code::RAIN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_mixture_gets_its_code() {
        let rho = 1.0;
        assert_eq!(one([1e-3, 0.0, 0.0, 0.0], rho, 290.0, None), code::RAIN);
        assert_eq!(one([1e-3, 0.0, 0.0, 0.0], rho, 265.0, None), code::FREEZING_RAIN);
        assert_eq!(one([0.0, 1e-3, 0.0, 0.0], rho, 265.0, None), code::SNOW);
        assert_eq!(one([0.0, 1e-3, 0.0, 0.0], rho, 274.0, None), code::WET_SNOW);
        assert_eq!(one([0.0, 1e-4, 1e-3, 0.0], rho, 265.0, None), code::GRAUPEL);
        assert_eq!(one([1e-4, 5e-4, 0.0, 0.0], rho, 273.5, None), code::RAIN_AND_SNOW);
        assert_eq!(one([1e-3, 0.0, 1e-4, 0.0], rho, 290.0, Some(0.02)), code::HAIL);
        assert_eq!(one([1e-3, 0.0, 1e-4, 0.0], rho, 290.0, Some(0.004)), code::RAIN);
        assert_eq!(one([0.0, 1e-9, 0.0, 0.0], rho, 265.0, None), code::NONE);
    }
}
