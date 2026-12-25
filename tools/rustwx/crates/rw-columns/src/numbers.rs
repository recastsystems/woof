//! The sounding numbers of a native column, by the sounding renderer's own analysis: the column is put into the
//! renderer's profile exactly as `rw_soundings` does (`analysis.rs` `to_column` then `analyze`: surface anchor first,
//! levels at or under it dropped, pressure strictly falling and height strictly rising, dewpoint at most the
//! temperature, non-finite levels dropped; then `sharppyrs::Profile::new`), and each number is read the way
//! `sharppyrs::DerivedParams::compute` reads it. The ECAPE family is not computed: `DerivedParams::compute` would
//! fill it, so it is not called; the few numbers shown are taken one by one.
//!
//! The page's wasm module runs this same code, so the browser draws and does no thermodynamics.

use serde_json::{json, Value};
use sharppyrs::sharprs;
use sharprs::params::indices;
use sharprs::winds;

use crate::column::SoundingColumn;

const MS_TO_KT: f64 = 1.943_844_492_440_604_7;
const PRESSURE_EPSILON_HPA: f64 = 0.1;
const HEIGHT_EPSILON_M: f64 = 1.0;
/// Highest freezing level reported, m above the lowest level.
pub const FREEZING_TOP_M: f64 = 12_000.0;

/// The renderer's profile arrays: what `rw_soundings` hands sharppyrs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Kept {
    pub p: Vec<f64>,
    pub z: Vec<f64>,
    pub t: Vec<f64>,
    pub td: Vec<f64>,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub omega: Vec<f64>,
}

/// `rw_soundings::analysis::to_column`, with level 1 as the surface anchor (`column.rs`).
pub fn keep_levels(c: &SoundingColumn) -> Kept {
    let mut k = Kept::default();
    let mut om = vec![];
    let push = |k: &mut Kept, om: &mut Vec<f64>, p: f64, z: f64, t: f64, td: f64, u: f64, v: f64, o: f64| {
        if ![p, z, t, td, u, v].iter().all(|x| x.is_finite()) {
            return;
        }
        if let (Some(lp), Some(lz)) = (k.p.last(), k.z.last()) {
            if p >= *lp || z <= *lz {
                return;
            }
        }
        k.p.push(p);
        k.z.push(z);
        k.t.push(t);
        k.td.push(td.min(t));
        k.u.push(u);
        k.v.push(v);
        om.push(o);
    };
    if c.is_empty() {
        return k;
    }
    let (ps, zs) = (c.p[0], c.z[0]);
    // Level 1 is the anchor, so the surface row is level 1 with its own omega.
    push(&mut k, &mut om, ps, zs, c.t[0], c.td[0], c.u[0], c.v[0], c.omega.first().copied().unwrap_or(f64::NAN));
    for i in 0..c.len() {
        if c.p[i] >= ps - PRESSURE_EPSILON_HPA || c.z[i] <= zs + HEIGHT_EPSILON_M {
            continue;
        }
        push(&mut k, &mut om, c.p[i], c.z[i], c.t[i], c.td[i], c.u[i], c.v[i], c.omega.get(i).copied().unwrap_or(f64::NAN));
    }
    if om.len() > 1 && om.iter().skip(1).all(|x| x.is_finite()) {
        if !om[0].is_finite() {
            om[0] = om[1];
        }
        k.omega = om;
    }
    k
}

/// The renderer's profile of a column (`analyze`'s `Profile::new`).
pub fn profile(k: &Kept, lat: f64, lon: f64) -> Option<sharppyrs::Profile> {
    if k.p.len() < 2 {
        return None;
    }
    let wspd: Vec<f64> = k.u.iter().zip(&k.v).map(|(u, v)| u.hypot(*v) * MS_TO_KT).collect();
    let wdir: Vec<f64> = k.u.iter().zip(&k.v).map(|(u, v)| (-u).atan2(-v).to_degrees().rem_euclid(360.0)).collect();
    sharppyrs::Profile::new(sharppyrs::SoundingData {
        pres: k.p.clone(),
        hght: k.z.clone(),
        tmpc: k.t.clone(),
        dwpc: k.td.clone(),
        wdir,
        wspd,
        omeg: (!k.omega.is_empty()).then(|| k.omega.clone()),
        latitude: Some(lat),
        longitude: Some(lon),
        missing: None,
    })
}

fn qc(x: f64) -> bool {
    x.is_finite()
}

fn num(x: f64, d: i32) -> Value {
    if !x.is_finite() {
        return Value::Null;
    }
    let m = 10f64.powi(d);
    json!((x * m).round() / m)
}

fn shear_kt(inner: &sharprs::Profile, pbot: f64, ptop: f64) -> f64 {
    if !qc(pbot) || !qc(ptop) {
        return f64::NAN;
    }
    winds::wind_shear(inner, pbot, ptop).map(|(u, v)| u.hypot(v)).unwrap_or(f64::NAN)
}

fn motion(u: f64, v: f64) -> Value {
    if !qc(u) || !qc(v) {
        return Value::Null;
    }
    // Direction the motion comes from, as the renderer labels winds.
    let dir = (-u).atan2(-v).to_degrees().rem_euclid(360.0);
    json!({"uKt": num(u, 2), "vKt": num(v, 2), "fromDeg": num(dir, 0), "kt": num(u.hypot(v), 1)})
}

fn parcel(p: &sharprs::params::cape::ParcelResult) -> Value {
    json!({
        "capeJkg": num(p.bplus, 0), "cinJkg": num(p.bminus, 0),
        "lclM": num(p.lclhght, 0), "lfcM": num(p.lfchght, 0), "elM": num(p.elhght, 0),
        "lclHpa": num(p.lclpres, 1), "lfcHpa": num(p.lfcpres, 1), "elHpa": num(p.elpres, 1),
    })
}

/// The numbers the page shows beside a native sounding, all from the renderer's analysis. Heights are above the
/// lowest level (the profile's surface is level 1), m.
pub fn numbers(prof: &sharppyrs::Profile) -> Value {
    let inner = &prof.inner;
    let sfc_pres = inner.sfc_pressure();
    let p_at = |h_agl: f64| inner.pres_at_height(inner.to_msl(h_agl));
    let (p1km, p6km) = (p_at(1000.0), p_at(6000.0));
    let (rstu, rstv, lstu, lstv) = prof.srwind;
    // The storm's own mover (the left one south of the equator), positive for a cyclonic updraft: the maps' rule.
    let (stu, stv) = prof.storm();
    let helicity = |top: f64| prof.cyclonic() * sharppyrs::extras::helicity(inner, 0.0, top, stu, stv).0;
    let pw_in = indices::precip_water(inner, None, None).unwrap_or(f64::NAN);
    let frz_p = indices::temp_lvl(inner, 0.0, false).unwrap_or(f64::NAN);
    // The first 0 C crossing up the column, kept only in the troposphere: over the poles a column freezing from the
    // ground up crosses 0 C again near the stratopause (35 to 40 km over Antarctica at hour 0), which is no freezing
    // level a forecaster means.
    let frz_m = if qc(frz_p) { inner.to_agl(inner.interp_hght(frz_p)) } else { f64::NAN };
    let frz_m = if frz_m <= FREEZING_TOP_M { frz_m } else { f64::NAN };
    json!({
        "lowestLevel": parcel(&prof.sfcpcl),
        "mixedLayer": parcel(&prof.mlpcl),
        "mostUnstable": parcel(&prof.mupcl),
        "precipitableWaterMm": num(pw_in * 25.4, 1),
        "lapse700500": num(indices::lapse_rate(inner, 700.0, 500.0, true).unwrap_or(f64::NAN), 1),
        "lapse03km": num(sharppyrs::extras::lapse_rate_agl(inner, 0.0, 3000.0), 1),
        "freezingLevelM": num(frz_m, 0),
        "shear01Kt": num(shear_kt(inner, sfc_pres, p1km), 1),
        "shear06Kt": num(shear_kt(inner, sfc_pres, p6km), 1),
        "srh01": num(helicity(1000.0), 0),
        "srh03": num(helicity(3000.0), 0),
        "bunkersRight": motion(rstu, rstv),
        "bunkersLeft": motion(lstu, lstv),
        "lowestHpa": num(sfc_pres, 1),
        "lowestM": num(inner.sfc_height(), 1),
        "levels": inner.num_levels(),
    })
}

/// Everything the page draws for one cell: the kept levels and the numbers.
pub fn sounding(c: &SoundingColumn, lat: f64, lon: f64) -> Value {
    let k = keep_levels(c);
    let n = match profile(&k, lat, lon) {
        Some(p) => numbers(&p),
        None => Value::Null,
    };
    let arr = |v: &[f64], d: i32| Value::Array(v.iter().map(|&x| num(x, d)).collect());
    json!({
        "levels": {"p": arr(&k.p, 3), "z": arr(&k.z, 1), "t": arr(&k.t, 3), "td": arr(&k.td, 3),
                   "u": arr(&k.u, 3), "v": arr(&k.v, 3), "omega": arr(&k.omega, 5)},
        "kept": k.p.len(),
        "numbers": n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Level 1 is the sounding's surface row, and it keeps the model's own omega there (it was written as 0: over
    /// Denver at +12 h the model's level-1 omega is -0.19 Pa/s).
    #[test]
    fn level_one_keeps_its_omega() {
        let n = 30;
        let c = SoundingColumn {
            p: (0..n).map(|k| 1000.0 * (-(k as f64) * 300.0 / 8400.0).exp()).collect(),
            z: (0..n).map(|k| 1609.0 + k as f64 * 300.0).collect(),
            t: (0..n).map(|k| 10.0 - 2.0 * k as f64).collect(),
            td: (0..n).map(|k| 2.0 - 2.5 * k as f64).collect(),
            u: vec![5.0; n],
            v: vec![1.0; n],
            omega: (0..n).map(|k| -0.19 + 0.01 * k as f64).collect(),
            ground_m: 1600.0,
        };
        let k = keep_levels(&c);
        assert_eq!(k.p.len(), n);
        assert_eq!(k.omega.len(), n);
        assert_eq!(k.omega[0], -0.19);
        assert_eq!(&k.omega[1..], &c.omega[1..]);
    }
}
