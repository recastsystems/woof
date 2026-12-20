//! The level sets a volume is written on, and the interpolation onto them.
//!
//! Reflectivity is interpolated as mm6 m-3 and the polarimetric quantities as
//! the additive moments they are ratios of.  Interpolating ZDR or the
//! correlation coefficient themselves would average a 1 dBZ cell and a 60 dBZ
//! cell as equals.  Hail diameter and type are taken from the nearest model
//! level: a diameter halfway to zero is a hailstone nobody forecast.

use rayon::prelude::*;

use crate::hail::isotherm_height;
use crate::history::Columns;
use crate::request::Levels;
use crate::scatter::Moments;

/// No echo, dBZ: the floor WOOF's microphysics give reflectivity itself.
pub const NO_ECHO_DBZ: f32 = -35.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Msl,
    Agl,
    Isotherm,
    Native,
}

impl Kind {
    /// GRIB2 fixed surface type (code table 4.5).
    pub fn surface(self) -> u8 {
        match self {
            Kind::Msl => 102,
            Kind::Agl => 103,
            Kind::Isotherm => 20,
            Kind::Native => 105,
        }
    }
    /// The NetCDF dimension, which is also its coordinate variable.
    pub fn dimension(self) -> &'static str {
        match self {
            Kind::Msl => "height_msl",
            Kind::Agl => "height_agl",
            Kind::Isotherm => "isotherm",
            Kind::Native => "model_level",
        }
    }
    /// Ending of a NetCDF variable on this set.
    pub fn suffix(self) -> &'static str {
        match self {
            Kind::Msl => "",
            Kind::Agl => "_agl",
            Kind::Isotherm => "_isotherm",
            Kind::Native => "_native",
        }
    }
    /// AWIPS II master level name.
    pub fn awips(self) -> &'static str {
        match self {
            Kind::Msl => "FH",
            Kind::Agl => "FHAG",
            Kind::Isotherm => "TMPL",
            Kind::Native => "HYB",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Set {
    pub kind: Kind,
    /// Metres, kelvin or the model level counted from 1 at the ground: the
    /// value the GRIB2 fixed surface carries.
    pub values: Vec<f64>,
}

pub fn sets(l: &Levels, nz: usize) -> Vec<Set> {
    let mut out = Vec::new();
    let mut add = |kind, mut values: Vec<f64>, rising: bool| {
        if !values.is_empty() {
            values.sort_by(|a, b| if rising { a.total_cmp(b) } else { b.total_cmp(a) });
            out.push(Set { kind, values });
        }
    };
    add(Kind::Msl, l.msl_m.clone(), true);
    add(Kind::Agl, l.agl_m.clone(), true);
    // Warm to cold is bottom to top.
    add(Kind::Isotherm, l.isotherm_c.iter().map(|c| (c + 273.15) * 100.0).map(|k| k.round() / 100.0).collect(), false);
    if l.native {
        add(Kind::Native, (1..=nz).map(|k| k as f64).collect(), true);
    }
    out
}

/// Where a level lies in one column: between mass levels `k` and `k + 1` at
/// weight `w`, or nowhere (below ground, above the model top, or a column the
/// history marks missing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    k: u32,
    w: f64,
}

const NOWHERE: Place = Place { k: u32::MAX, w: 0.0 };

impl Place {
    pub fn inside(self) -> bool {
        self.k != u32::MAX
    }
    fn nearest(self) -> usize {
        self.k as usize + usize::from(self.w >= 0.5)
    }
}

/// `target` in the height above ground of one column.  Between the ground and
/// the lowest mass level the lowest level's value holds, as a surface field
/// would; above the highest mass level there is no forecast.
fn by_height(c: &Columns, cell: usize, target_agl: f64) -> Place {
    let top = c.above_ground(c.nz - 1, cell);
    if !(target_agl >= 0.0 && target_agl <= top) {
        return NOWHERE;
    }
    if target_agl <= c.above_ground(0, cell) {
        return Place { k: 0, w: 0.0 };
    }
    // The first mass level above the target, by bisection.
    let (mut lo, mut hi) = (0usize, c.nz - 1);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if c.above_ground(mid, cell) < target_agl { lo = mid } else { hi = mid }
    }
    let (a, b) = (c.above_ground(lo, cell), c.above_ground(hi, cell));
    Place { k: lo as u32, w: ((target_agl - a) / (b - a)).clamp(0.0, 1.0) }
}

pub fn places(c: &Columns, set: &Set, index: usize) -> Vec<Place> {
    let cells = c.cells();
    let value = set.values[index];
    (0..cells)
        .into_par_iter()
        .map(|i| match set.kind {
            Kind::Msl => by_height(c, i, value - c.terrain[i]),
            Kind::Agl => by_height(c, i, value),
            Kind::Native => {
                if c.height[index * cells + i].is_finite() { Place { k: index as u32, w: 0.0 } } else { NOWHERE }
            }
            Kind::Isotherm => {
                let found = isotherm_height(&|k| c.temperature[k * cells + i], &|k| c.above_ground(k, i), c.nz, value);
                match found {
                    Some((k, z)) => {
                        let (a, b) = (c.above_ground(k, i), c.above_ground(k + 1, i));
                        Place { k: k as u32, w: ((z - a) / (b - a)).clamp(0.0, 1.0) }
                    }
                    None => NOWHERE,
                }
            }
        })
        .collect()
}

/// mm6 m-3 of a reflectivity; missing stays missing.
pub fn linear_z(dbz: f32) -> f64 {
    if dbz.is_nan() { f64::NAN } else { 10f64.powf(f64::from(dbz.max(NO_ECHO_DBZ)) * 0.1) }
}

pub fn to_dbz(z: f64) -> f32 {
    if z.is_nan() { f32::NAN } else { ((10.0 * z.max(1.0e-9).log10()) as f32).max(NO_ECHO_DBZ) }
}

/// Reflectivity (dBZ) on one level.
pub fn reflectivity(dbz: &[f32], places: &[Place]) -> Vec<f32> {
    let cells = places.len();
    places
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            if !p.inside() {
                return f32::NAN;
            }
            let k = p.k as usize;
            let a = dbz[k * cells + i];
            if p.w == 0.0 {
                return if a.is_nan() { f32::NAN } else { a.max(NO_ECHO_DBZ) };
            }
            let b = dbz[(k + 1) * cells + i];
            to_dbz((1.0 - p.w) * linear_z(a) + p.w * linear_z(b))
        })
        .collect()
}

/// ZDR (dB), Kdp (degree km-1) and correlation coefficient on one level,
/// missing where `reflectivity` is below `min_dbz` or the cell scatters nothing.
pub fn polarimetric(moments: &[Moments], places: &[Place], reflectivity: &[f32], min_dbz: f32) -> [Vec<f32>; 3] {
    let cells = places.len();
    let per: Vec<[f32; 3]> = places
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let z = reflectivity[i];
            if !p.inside() || !(z >= min_dbz) {
                return [f32::NAN; 3];
            }
            let k = p.k as usize;
            let a = &moments[k * cells + i];
            let m: Moments = if p.w == 0.0 {
                *a
            } else {
                let b = &moments[(k + 1) * cells + i];
                std::array::from_fn(|j| ((1.0 - p.w) * f64::from(a[j]) + p.w * f64::from(b[j])) as f32)
            };
            ratios(&m)
        })
        .collect();
    std::array::from_fn(|j| per.iter().map(|v| v[j]).collect())
}

/// ZDR, Kdp, correlation coefficient of one set of additive moments.
pub fn ratios(m: &Moments) -> [f32; 3] {
    let [zh, zv, re, im, kdp] = *m;
    if !(zh > 0.0 && zv > 0.0) {
        return [f32::NAN; 3];
    }
    let rho = (f64::from(re).hypot(f64::from(im)) / (f64::from(zh) * f64::from(zv)).sqrt()).clamp(0.0, 1.0);
    [10.0 * (zh / zv).log10(), kdp, rho as f32]
}

/// The nearest model level's value.
pub fn nearest(values: &[f32], places: &[Place]) -> Vec<f32> {
    let cells = places.len();
    places.par_iter().enumerate().map(|(i, p)| if p.inside() { values[p.nearest() * cells + i] } else { f32::NAN }).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One column: mass levels 100, 600, 1600, 3600 m above a 500 m ground,
    /// 288, 284, 275, 260 K.
    pub(crate) fn column() -> Columns {
        let none = || None;
        Columns {
            nx: 1, ny: 1, nz: 4,
            pressure: vec![95_000.0, 89_000.0, 79_000.0, 61_000.0],
            temperature: vec![288.0, 284.0, 275.0, 260.0],
            vapor: vec![0.0; 4],
            height: vec![600.0, 1100.0, 2100.0, 4100.0],
            terrain: vec![500.0],
            t2: Some(vec![289.0]), skin: Some(vec![289.0]), psfc: Some(vec![96_000.0]),
            refl: None, cloud: None,
            mass: [none(), none(), none(), none(), none()],
            number: [none(), none(), none(), none(), none()],
            volume: [none(), none()],
            p3: None, specific_volume: None, planes: vec![], present: vec![],
        }
    }

    fn set(kind: Kind, v: f64) -> Set {
        Set { kind, values: vec![v] }
    }

    #[test]
    fn levels_land_where_their_definition_says() {
        let c = column();
        // Below ground and above the top: nothing.
        assert!(!places(&c, &set(Kind::Msl, 400.0), 0)[0].inside());
        assert!(!places(&c, &set(Kind::Msl, 4200.0), 0)[0].inside());
        // Between ground and lowest mass level: the lowest level.
        assert_eq!(places(&c, &set(Kind::Msl, 520.0), 0)[0], Place { k: 0, w: 0.0 });
        // 1600 m above sea level is 1100 m above this ground.
        assert_eq!(places(&c, &set(Kind::Msl, 1600.0), 0)[0], Place { k: 1, w: 0.5 });
        assert_eq!(places(&c, &set(Kind::Agl, 1100.0), 0)[0], Place { k: 1, w: 0.5 });
        // 267.5 K is halfway from 275 to 260.
        let p = places(&c, &set(Kind::Isotherm, 267.5), 0)[0];
        assert_eq!(p.k, 2);
        assert!((p.w - 0.5).abs() < 1e-6);
        assert!(!places(&c, &set(Kind::Isotherm, 300.0), 0)[0].inside());
    }

    /// 60 dBZ and 0 dBZ average to 57 dBZ in power, 30 in decibels; a ZDR of
    /// 3 dB in the strong cell stays near 3 dB.
    #[test]
    fn strong_echo_dominates_the_interpolated_value() {
        let p = [Place { k: 0, w: 0.5 }];
        let z = reflectivity(&[60.0, 0.0], &p);
        assert!((z[0] - 56.99).abs() < 0.01, "{}", z[0]);
        let strong = [1.0e6, 1.0e6 / 10f32.powf(0.3), 1.0e6 / 10f32.powf(0.15), 0.0, 4.0];
        let weak = [1.0, 1.0, 1.0, 0.0, 0.0];
        let [zdr, kdp, rho] = polarimetric(&[strong, weak], &p, &z, 0.0);
        assert!((zdr[0] - 3.0).abs() < 0.001, "{}", zdr[0]);
        assert!((kdp[0] - 2.0).abs() < 1e-6);
        assert!((rho[0] - 1.0).abs() < 1e-3);
        // Below the echo threshold there is no polarimetric value.
        assert!(polarimetric(&[strong, weak], &p, &z, 58.0)[0][0].is_nan());
    }

    #[test]
    fn no_echo_keeps_its_floor_and_missing_stays_missing() {
        let p = [Place { k: 0, w: 0.5 }];
        assert_eq!(reflectivity(&[-35.0, -60.0], &p)[0], NO_ECHO_DBZ);
        assert!(reflectivity(&[f32::NAN, 20.0], &p)[0].is_nan());
        assert!(reflectivity(&[10.0, 20.0], &[NOWHERE])[0].is_nan());
        assert_eq!(nearest(&[0.0, 0.03], &[Place { k: 0, w: 0.5 }])[0], 0.03);
        assert_eq!(nearest(&[0.0, 0.03], &[Place { k: 0, w: 0.4 }])[0], 0.0);
    }
}
