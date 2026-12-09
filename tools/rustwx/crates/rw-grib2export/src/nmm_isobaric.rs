//
// Copyright 2026 the WOOF authors.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not
// use this file except in compliance with the License.  You may obtain a copy
// of the License at https://www.apache.org/licenses/LICENSE-2.0.  Unless
// required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied.

//! Isobaric records of NAM's awphys and hiresf files from the NMMB hybrid column, for a field set
//! whose profile asks for them (`isobaric_rule: "nmm-isobaric"`; the key is a contract with woof-nam's
//! profile builder and is renamed together with it).
//!
//! Per pressure level of the profile (Pa, any order), one plane per record: `HGT` geopotential
//! height (gpm), `TMP` temperature (K), `SPFH` specific humidity (kg/kg), `RH` relative humidity
//! over liquid water (%), `UGRD` / `VGRD` wind (m/s, in the frame's orientation), `DZDT` vertical
//! velocity (m/s), `VVEL` pressure vertical velocity (Pa/s), and `Q2` (twice the turbulent kinetic
//! energy, m2/s2) when the frame carries the model's TKE. Every grid point has a value on every
//! level: below the ground and in the top model layer included, as in NCEP's archived records.
//!
//! The column, index 0 the lowest layer, on the model's hydrostatic interface pressures (the NMMB
//! hybrid sigma-pressure coordinate, Janjic and Gall 2012, NCAR/TN-489+STR):
//!
//! * Interface heights by the hypsometric equation from the terrain upward, each layer at its
//!   virtual temperature Tv = T (1 + (1/eps - 1) q) (Wallace and Hobbs 2006, Atmospheric Science,
//!   2nd ed., ch. 3). A level's height is the height of the interface below it plus
//!   the thickness from that interface to the level at the layer's Tv.
//! * Between the lowest and the top mid layer: T, q, the winds, w, omega and q2 linear in ln p
//!   between the two mid layers around the level; omega = -rho g w = -p g w / (Rd Tv) on the mid
//!   layers (hydrostatic relation, Wallace and Hobbs ch. 3). RH from the level's T, q and p.
//! * In the top model layer (above its lower interface): the top layer's values, as NCEP's records
//!   carry them.
//! * Below the lowest mid layer, the ground included: T rises downward at the lapse rate of the
//!   U.S. Standard Atmosphere 1976 troposphere, 6.5 K/km, from the second model layer (the first
//!   above the surface layer, whose own temperature carries the day's surface heating or the
//!   night's inversion), which on a hydrostatic column is T(p) = T2 (p / p2)^(Rd gamma / g); RH is
//!   that layer's and q follows from it; the winds, w, omega and q2 are the lowest layer's. Below
//!   the ground the height is the hypsometric thickness down from the terrain at the mean of the
//!   virtual temperatures at the ground and at the level.
//! * The 1000 hPa height, where the frame carries the sea-level pressure written with these
//!   records: the hypsometric thickness from sea level to 1000 hPa at the 1000 hPa temperature,
//!   so the 1000 hPa height and the sea-level pressure agree, as they do in NCEP's files.
//! * Saturation vapour pressure over liquid water at every temperature: Tetens's formula with
//!   Murray's constants, es = 610.78 exp(17.2693882 (T - 273.16) / (T - 35.86)) Pa (Tetens 1930,
//!   Z. Geophys. 6, 297-309; Murray 1967, J. Appl. Meteor. 6, 203-204). NCEP's own isobaric T, SPFH
//!   and RH are consistent with this curve to 0.1-0.2 % from 205 to 260 K (the fire-weather nest
//!   hiresf06 file), where the Murphy and Koop (2005) liquid curve sits 1-6 % above it and the ice
//!   curve 13-67 % below; the curve is not taken over ice.
//!
//! Constants: Rd = 287.04 J/kg/K, the model's own dry-air gas constant; g = 9.81 m/s2 and
//! eps = Rd/Rv = 0.622 (Wallace and Hobbs 2006); gamma = 6.5 K/km (U.S. Standard Atmosphere 1976,
//! NOAA/NASA/USAF). On the 2024-11-05 12Z native start at +0 h the heights differ from NCEP's
//! archived records by 0.07 m (mean absolute) at 500 hPa and 0.37 m at 50 hPa.
//! Record identities, levels and units: NCEP's awphys and hiresf inventories and the NCEP GRIB2
//! tables. Judged value by value against NCEP's archived awphys of 2024-11-05 12Z (native start)
//! and on maps across the forecast.

use rayon::prelude::*;

/// Planes produced per level, in this order.
pub const FIELDS: [&str; 9] = ["HGT", "TMP", "SPFH", "RH", "UGRD", "VGRD", "DZDT", "VVEL", "Q2"];
const NF: usize = FIELDS.len();

/// Gas constant of dry air, J kg-1 K-1: the value the NMMB model integrates with.
pub const RD: f64 = 287.04;
/// Gravity, m s-2 (Wallace and Hobbs 2006); heights are geopotential metres.
pub const G: f64 = 9.81;
/// Temperature lapse rate of the U.S. Standard Atmosphere 1976 below 11 km, K m-1.
pub const GAMMA: f64 = 0.0065;
/// Rd / Rv (Wallace and Hobbs 2006).
const EPS: f64 = 0.622;

/// The model columns, bottom-up (index 0 the lowest layer / the ground interface), `n` columns
/// per level.
pub struct Columns<'a> {
    pub nz: usize,
    pub n: usize,
    /// Mid-layer pressure, Pa [nz][n].
    pub pmid: &'a [f32],
    /// Interface pressure, Pa [nz+1][n]; index 0 is the ground.
    pub pint: &'a [f32],
    /// Temperature K, specific humidity kg/kg, grid winds m/s, w m/s at the mid layers [nz][n].
    pub t: &'a [f32],
    pub q: &'a [f32],
    pub u: &'a [f32],
    pub v: &'a [f32],
    pub w: &'a [f32],
    /// MYJ q2 (= 2 TKE) at the mid layers, when the frame carries it.
    pub q2: Option<&'a [f32]>,
    /// Terrain height, m [n].
    pub terrain: &'a [f32],
    /// Sea-level pressure written with these records, Pa [n], when the frame carries it: the
    /// 1000 hPa height is its thickness above sea level.
    pub mslp: Option<&'a [f32]>,
}

/// Every [`FIELDS`] plane at every level, `data[(level * n + cell) * FIELDS.len() + field]`.
pub struct Planes {
    pub levels: Vec<f64>,
    pub n: usize,
    pub has_q2: bool,
    data: Vec<f32>,
}

impl Planes {
    /// The plane of `field` (one of [`FIELDS`]) at `pa`, if computed.
    pub fn get(&self, field: &str, pa: f64) -> Option<Vec<f32>> {
        let f = FIELDS.iter().position(|x| *x == field)?;
        if field == "Q2" && !self.has_q2 {
            return None;
        }
        let l = self.levels.iter().position(|x| (*x - pa).abs() < 0.5)?;
        let base = l * self.n * NF + f;
        Some((0..self.n).into_par_iter().map(|i| self.data[base + i * NF]).collect())
    }
}

/// Saturation vapour pressure over liquid water, Pa, at `t` K: Tetens (1930) with Murray's (1967)
/// constants.
pub fn saturation_vapour_pressure(t: f64) -> f64 {
    610.78 * (17.269_388_2 * (t - 273.16) / (t - 35.86)).exp()
}

/// Virtual temperature, K.
fn tv(t: f64, q: f64) -> f64 {
    t * (1.0 + (1.0 / EPS - 1.0) * q)
}

/// Relative humidity over liquid water, %, from T (K), specific humidity and p (Pa), within 0-100.
fn rh_of(t: f64, q: f64, p: f64) -> f64 {
    let e = q * p / (EPS + (1.0 - EPS) * q);
    (100.0 * e / saturation_vapour_pressure(t)).clamp(0.0, 100.0)
}

/// Specific humidity at RH (%), T (K) and p (Pa).
fn q_of_rh(rh: f64, t: f64, p: f64) -> f64 {
    let e = (0.01 * rh * saturation_vapour_pressure(t)).min(p);
    EPS * e / (p - (1.0 - EPS) * e)
}

/// Every [`FIELDS`] plane at every level of `levels` (Pa, any order), every column on its own task.
pub fn interpolate(c: &Columns, levels: &[f64]) -> Result<Planes, String> {
    let (nz, n) = (c.nz, c.n);
    if nz < 2 {
        return Err(format!("the NMMB isobaric records need at least two model layers (the frame has {nz})"));
    }
    let vol = nz * n;
    for (name, len, want) in [
        ("pmid", c.pmid.len(), vol),
        ("pint", c.pint.len(), vol + n),
        ("t", c.t.len(), vol),
        ("q", c.q.len(), vol),
        ("u", c.u.len(), vol),
        ("v", c.v.len(), vol),
        ("w", c.w.len(), vol),
        ("terrain", c.terrain.len(), n),
    ] {
        if len != want {
            return Err(format!("NMMB isobaric column {name} holds {len} values where {want} are due ({nz} layers x {n} columns)"));
        }
    }
    let q2 = c.q2.filter(|a| a.len() == vol);
    let mslp = c.mslp.filter(|a| a.len() == n);

    // interface heights, [cell][k], k = 0 the ground
    let ni = nz + 1;
    let mut zint = vec![f32::NAN; ni * n];
    zint.par_chunks_mut(ni).enumerate().for_each(|(i, zc)| {
        let mut z = f64::from(c.terrain[i]);
        zc[0] = z as f32;
        for k in 0..nz {
            let tvk = tv(f64::from(c.t[k * n + i]), f64::from(c.q[k * n + i]).max(0.0));
            z += RD / G * tvk * (f64::from(c.pint[k * n + i]) / f64::from(c.pint[(k + 1) * n + i])).ln();
            zc[k + 1] = z as f32;
        }
    });

    let x = RD * GAMMA / G;
    let mut data = vec![f32::NAN; levels.len() * n * NF];
    data.par_chunks_mut(NF).enumerate().for_each(|(li, out)| {
        let (l, i) = (li / n, li % n);
        let p = levels[l];
        let at = |a: &[f32], k: usize| f64::from(a[k * n + i]);
        let pm0 = at(c.pmid, 0);
        let ps = at(c.pint, 0);
        let zs = f64::from(c.terrain[i]);
        if !(p > 0.0 && pm0 > 0.0 && ps > 0.0 && zs.is_finite()) {
            return;
        }
        let zi = |k: usize| f64::from(zint[i * ni + k]);
        let q2k = |k: usize| q2.map_or(f64::NAN, |a| at(a, k));
        let qk = |k: usize| at(c.q, k).max(0.0);
        let omega = |k: usize| {
            let pk = at(c.pmid, k);
            -G * pk * at(c.w, k) / (RD * tv(at(c.t, k), qk(k)))
        };
        let ktop = nz - 1;
        let ptop_layer = at(c.pint, ktop);
        // [HGT, TMP, SPFH, RH, UGRD, VGRD, DZDT, VVEL, Q2]
        let mut v = [f64::NAN; NF];
        if p >= pm0 {
            // below the lowest mid layer: T on the standard lapse rate and RH from the second layer, the
            // motion and turbulence of the lowest
            let (t0, q0) = (at(c.t, 0), qk(0));
            let (t1, q1, pm1) = (at(c.t, 1), qk(1), at(c.pmid, 1));
            let rh1 = rh_of(t1, q1, pm1);
            let tp = t1 * (p / pm1).powf(x);
            let qp = q_of_rh(rh1, tp, p);
            v[0] = if p <= ps {
                zi(0) + RD / G * tv(t0, q0) * (ps / p).ln()
            } else {
                let tsfc = t1 * (ps / pm1).powf(x);
                let tv_sfc = tv(tsfc, q_of_rh(rh1, tsfc, ps));
                zs - RD / G * 0.5 * (tv_sfc + tv(tp, qp)) * (p / ps).ln()
            };
            v[1] = tp;
            v[2] = qp;
            v[3] = rh1;
            v[4] = at(c.u, 0);
            v[5] = at(c.v, 0);
            v[6] = at(c.w, 0);
            v[7] = omega(0);
            v[8] = q2k(0);
        } else if p <= ptop_layer {
            // in the top model layer, or above the model
            let (tt, qt) = (at(c.t, ktop), qk(ktop));
            v[0] = zi(ktop) + RD / G * tv(tt, qt) * (ptop_layer / p).ln();
            v[1] = tt;
            v[2] = qt;
            v[3] = rh_of(tt, qt, p);
            v[4] = at(c.u, ktop);
            v[5] = at(c.v, ktop);
            v[6] = at(c.w, ktop);
            v[7] = omega(ktop);
            v[8] = q2k(ktop);
        } else {
            // between mid layers lo and hi = lo + 1: pmid[lo] > p >= ... > pmid[hi]
            let (mut lo, mut hi) = (0usize, ktop);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if at(c.pmid, mid) >= p {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let (pl, ph) = (at(c.pmid, lo), at(c.pmid, hi));
            let a = (pl / p).ln() / (pl / ph).ln();
            let lerp = |yl: f64, yh: f64| yl + a * (yh - yl);
            let tp = lerp(at(c.t, lo), at(c.t, hi));
            let qp = lerp(qk(lo), qk(hi)).max(0.0);
            // the height from the interface below the level, at its layer's virtual temperature
            let (mut jl, mut jh) = (0usize, ktop);
            while jh - jl > 1 {
                let mid = (jl + jh) / 2;
                if at(c.pint, mid) >= p {
                    jl = mid;
                } else {
                    jh = mid;
                }
            }
            v[0] = zi(jl) + RD / G * tv(at(c.t, jl), qk(jl)) * (at(c.pint, jl) / p).ln();
            v[1] = tp;
            v[2] = qp;
            v[3] = rh_of(tp, qp, p);
            v[4] = lerp(at(c.u, lo), at(c.u, hi));
            v[5] = lerp(at(c.v, lo), at(c.v, hi));
            v[6] = lerp(at(c.w, lo), at(c.w, hi));
            v[7] = lerp(omega(lo), omega(hi));
            v[8] = lerp(q2k(lo), q2k(hi));
        }
        if (p - 100_000.0).abs() < 0.5 {
            if let Some(m) = mslp.map(|a| f64::from(a[i])).filter(|m| *m > 0.0) {
                v[0] = RD / G * v[1] * (m / p).ln();
            }
        }
        for (o, x) in out.iter_mut().zip(v) {
            *o = x as f32;
        }
    });
    Ok(Planes { levels: levels.to_vec(), n, has_q2: q2.is_some(), data })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A column of `nz` layers on interfaces from `ps` to `ptop` (Pa), equal in ln p.
    struct Col {
        nz: usize,
        pmid: Vec<f32>,
        pint: Vec<f32>,
        t: Vec<f32>,
        q: Vec<f32>,
        u: Vec<f32>,
        v: Vec<f32>,
        w: Vec<f32>,
        q2: Vec<f32>,
        terrain: Vec<f32>,
    }

    fn column(nz: usize, ps: f64, ptop: f64, zs: f32, t: impl Fn(f64) -> f64, q: impl Fn(f64) -> f64) -> Col {
        let pint: Vec<f64> = (0..=nz).map(|k| ps * (ptop / ps).powf(k as f64 / nz as f64)).collect();
        let pmid: Vec<f64> = (0..nz).map(|k| 0.5 * (pint[k] + pint[k + 1])).collect();
        Col {
            nz,
            pmid: pmid.iter().map(|&p| p as f32).collect(),
            pint: pint.iter().map(|&p| p as f32).collect(),
            t: pmid.iter().map(|&p| t(p) as f32).collect(),
            q: pmid.iter().map(|&p| q(p) as f32).collect(),
            u: pmid.iter().map(|&p| (p / 1000.0).ln() as f32).collect(),
            v: pmid.iter().map(|&p| -2.0 * (p / 1000.0).ln() as f32).collect(),
            w: pmid.iter().map(|&p| 0.01 * (p / 1000.0).ln() as f32).collect(),
            q2: pmid.iter().map(|&p| 0.5 * (p / 1000.0).ln() as f32).collect(),
            terrain: vec![zs],
        }
    }

    fn cols<'a>(c: &'a Col, mslp: Option<&'a [f32]>) -> Columns<'a> {
        Columns {
            nz: c.nz,
            n: 1,
            pmid: &c.pmid,
            pint: &c.pint,
            t: &c.t,
            q: &c.q,
            u: &c.u,
            v: &c.v,
            w: &c.w,
            q2: Some(&c.q2),
            terrain: &c.terrain,
            mslp,
        }
    }

    fn one(p: &Planes, f: &str, pa: f64) -> f64 {
        f64::from(p.get(f, pa).unwrap()[0])
    }

    #[test]
    fn isothermal_dry_heights_are_the_hypsometric_thickness() {
        let c = column(60, 95_000.0, 200.0, 500.0, |_| 250.0, |_| 0.0);
        let levels = [90_000.0, 50_000.0, 20_000.0, 5_000.0];
        let p = interpolate(&cols(&c, None), &levels).unwrap();
        for &pa in &levels {
            let want = 500.0 + RD / G * 250.0 * (95_000.0f64 / pa).ln();
            let got = one(&p, "HGT", pa);
            assert!((got - want).abs() < 0.05, "{pa}: {got} vs {want}");
            assert!((one(&p, "TMP", pa) - 250.0).abs() < 1e-3);
        }
    }

    #[test]
    fn fields_linear_in_ln_p_come_back_exactly() {
        let c = column(40, 100_000.0, 1_000.0, 0.0, |p| 200.0 + 10.0 * (p / 1000.0).ln(), |_| 0.0);
        for pa in [85_000.0, 60_000.0, 30_000.0, 10_000.0] {
            let p = interpolate(&cols(&c, None), &[pa]).unwrap();
            let s = (pa / 1000.0f64).ln();
            assert!((one(&p, "TMP", pa) - (200.0 + 10.0 * s)).abs() < 2e-3);
            assert!((one(&p, "UGRD", pa) - s).abs() < 1e-4);
            assert!((one(&p, "VGRD", pa) + 2.0 * s).abs() < 1e-4);
            assert!((one(&p, "DZDT", pa) - 0.01 * s).abs() < 1e-6);
            assert!((one(&p, "Q2", pa) - 0.5 * s).abs() < 1e-4);
        }
    }

    #[test]
    fn below_ground_follows_the_standard_lapse_rate_and_holds_the_rest() {
        // ground at 85 kPa, 1500 m
        let c = column(60, 85_000.0, 200.0, 1500.0, |p| 280.0 * (p / 85_000.0).powf(0.19), |p| 0.004 * p / 85_000.0);
        let levels = [90_000.0, 95_000.0, 97_500.0];
        let p = interpolate(&cols(&c, None), &levels).unwrap();
        let (pm1, t1) = (f64::from(c.pmid[1]), f64::from(c.t[1]));
        let rh1 = rh_of(t1, f64::from(c.q[1]), pm1);
        let x = RD * GAMMA / G;
        let mut zprev = 1500.0;
        for &pa in &levels {
            let t = one(&p, "TMP", pa);
            assert!((t - t1 * (pa / pm1).powf(x)).abs() < 1e-3);
            assert!((one(&p, "RH", pa) - rh1).abs() < 1e-3);
            assert!((one(&p, "UGRD", pa) - f64::from(c.u[0])).abs() < 1e-6);
            assert!((one(&p, "VVEL", pa) - one(&p, "VVEL", 90_000.0)).abs() < 1e-9);
            assert!((one(&p, "Q2", pa) - f64::from(c.q2[0])).abs() < 1e-6);
            // about 6.5 K per km between the ground and the level
            let z = one(&p, "HGT", pa);
            assert!(z < zprev, "{pa}: {z} not below {zprev}");
            let lapse = (t - t1 * (85_000.0 / pm1).powf(x)) / (1500.0 - z);
            assert!((lapse - GAMMA).abs() < 1.5e-4, "{pa}: lapse {lapse}");
            zprev = z;
        }
    }

    #[test]
    fn the_top_layer_holds_its_values() {
        let c = column(60, 100_000.0, 200.0, 0.0, |p| 200.0 + 5.0 * (p / 1000.0).ln(), |_| 1e-6);
        let ptop_layer = f64::from(c.pint[59]);
        // above the top mid layer, and between it and the layer's lower interface
        let levels = [205.0, ptop_layer - 1.0];
        assert!(f64::from(c.pmid[59]) > 205.0 && f64::from(c.pmid[59]) < ptop_layer - 1.0);
        let p = interpolate(&cols(&c, None), &levels).unwrap();
        for &pa in &levels {
            assert!((one(&p, "DZDT", pa) - f64::from(c.w[59])).abs() < 1e-9);
            assert!((one(&p, "TMP", pa) - f64::from(c.t[59])).abs() < 1e-4);
        }
        assert!(one(&p, "HGT", 205.0) > one(&p, "HGT", ptop_layer - 1.0));
    }

    #[test]
    fn rh_is_100_at_saturation_and_q_round_trips() {
        for t in [230.0, 260.0, 273.16, 300.0] {
            let p = 70_000.0;
            let q = q_of_rh(100.0, t, p);
            assert!((rh_of(t, q, p) - 100.0).abs() < 1e-9);
            assert!((rh_of(t, q_of_rh(37.0, t, p), p) - 37.0).abs() < 1e-9);
        }
        // the triple point and 20 C (611.657 Pa; about 2339 Pa)
        assert!((saturation_vapour_pressure(273.16) - 610.78).abs() < 1e-9);
        assert!((saturation_vapour_pressure(293.15) - 2339.0).abs() < 10.0);
    }

    #[test]
    fn the_1000_hpa_height_is_its_thickness_above_sea_level() {
        let c = column(60, 92_000.0, 200.0, 800.0, |_| 280.0, |_| 0.003);
        let slp = [101_800.0f32];
        let p = interpolate(&cols(&c, Some(&slp)), &[100_000.0, 97_500.0]).unwrap();
        let t = one(&p, "TMP", 100_000.0);
        let want = RD / G * t * (101_800.0f64 / 100_000.0).ln();
        assert!((one(&p, "HGT", 100_000.0) - want).abs() < 0.01);
        // the other levels keep the column's own heights
        let q = interpolate(&cols(&c, None), &[97_500.0]).unwrap();
        assert_eq!(one(&p, "HGT", 97_500.0), one(&q, "HGT", 97_500.0));
    }

    #[test]
    fn a_column_off_the_grid_is_missing_and_bad_shapes_are_refused() {
        let mut c = column(10, 100_000.0, 1_000.0, 0.0, |_| 250.0, |_| 0.0);
        c.pint[0] = f32::NAN;
        c.pmid[0] = f32::NAN;
        let p = interpolate(&cols(&c, None), &[50_000.0]).unwrap();
        assert!(FIELDS.iter().all(|f| !p.get(f, 50_000.0).unwrap()[0].is_finite()));
        let mut c = column(10, 100_000.0, 1_000.0, 0.0, |_| 250.0, |_| 0.0);
        c.t.pop();
        assert!(interpolate(&cols(&c, None), &[50_000.0]).is_err());
    }

    #[test]
    fn q2_is_absent_when_the_frame_has_no_tke() {
        let c = column(10, 100_000.0, 1_000.0, 0.0, |_| 250.0, |_| 0.0);
        let mut k = cols(&c, None);
        k.q2 = None;
        let p = interpolate(&k, &[50_000.0]).unwrap();
        assert!(!p.has_q2 && p.get("Q2", 50_000.0).is_none() && p.get("TMP", 50_000.0).is_some());
    }
}
