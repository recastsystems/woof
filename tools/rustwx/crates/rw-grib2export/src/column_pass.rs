//
// Copyright 2026 the WOOF authors.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not
// use this file except in compliance with the License.  You may obtain a copy
// of the License at https://www.apache.org/licenses/LICENSE-2.0.  Unless
// required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied.

//! NAM's column records, all of them from one pass over each model column.
//!
//! [`run`] reads every column once and computes every column record the field set asks for: the
//! parcel records (CAPE and CIN of each parcel, the lifted indices), the Haines index, the storm
//! motion, the storm-relative helicity, the vertical shear, the echo top, the reflectivity at heights
//! above ground and the surface gust. Each record then reads its plane from [`Planes`].
//!
//! Sources:
//! * Parcel thermodynamics: Bolton (1980), The computation of equivalent potential temperature,
//!   Mon. Wea. Rev. 108, 1046-1053: saturation vapour pressure (eq. 10), temperature at the lifting
//!   condensation level (eq. 15), equivalent potential temperature (eq. 43); the moist ascent is the
//!   pseudo-adiabat of constant theta-e. Poisson's exponent 0.2854 (Bolton).
//! * Buoyancy with the virtual temperatures of parcel and environment: Doswell and Rasmussen (1994),
//!   The effect of neglecting the virtual temperature correction on CAPE calculations, Wea.
//!   Forecasting 9, 625-629. CAPE is the parcel's positive buoyant energy up to the equilibrium level,
//!   CIN the negative energy below the level of free convection (Moncrieff and Miller 1976, QJRMS 102,
//!   373-394; Colby 1984, Mon. Wea. Rev. 112, 2239-2252).
//! * Lifted index: Galway (1956), The lifted index as a predictor of latent instability, BAMS 37,
//!   528-529: the environment temperature at 500 hPa minus the parcel's (its virtual temperature,
//!   Doswell and Rasmussen 1994), the parcel lifted from the lowest model level (surface record), from
//!   the lowest 30 hPa (PLI) or from the best of the six 30 hPa layers in the lowest 180 hPa (4LFTX).
//! * Haines index: Haines (1988), A lower atmosphere severity index for wildland fires, National
//!   Weather Digest 13, 23-27: the three elevation variants and their category limits.
//! * Storm motion and the 0-6 km shear: Bunkers, Klimowski, Zeitler, Thompson and Weisman (2000),
//!   Predicting supercell motion using a new hodograph technique, Wea. Forecasting 15, 61-79 (the
//!   internal dynamics method: the 0-6 km non-pressure-weighted mean wind, 7.5 m/s to the right of
//!   the shear from the 0-0.5 km mean wind to the 5.5-6 km mean wind; the means over the model levels
//!   in each layer).
//! * Storm-relative helicity: Davies-Jones, Burgess and Foster (1990), Test of helicity as a
//!   tornado forecast parameter, 16th Conf. Severe Local Storms, 588-592; the layer sum of
//!   (u_k+1 - cx)(v_k - cy) - (u_k - cx)(v_k+1 - cy) over the hodograph from the lowest model level.
//! * Echo top: the height of the highest level with at least 18.3 dBZ (18 dBZ, the threshold of
//!   radar echo tops; Lakshmanan, Hondl, Potvin and Preignitz 2013, Wea. Forecasting 28, 481-488).
//! * Surface gust: the boundary-layer momentum mixed down to the ground, as NOAA describes the RAP and
//!   HRRR gust diagnostic (rapidrefresh.noaa.gov, "RAP variable diagnosis"): the 10 m wind plus the
//!   largest weighted excess of the boundary layer's wind over it, the weight 1 at the ground falling
//!   to 0.5 at 1 km; the boundary-layer top from the bulk Richardson number, critical value 0.25
//!   (Troen and Mahrt 1986, Boundary-Layer Meteor. 37, 129-148; Vogelezang and Holtslag 1996,
//!   Boundary-Layer Meteor. 81, 245-269).
//!
//! Where a published method leaves a choice open (which saturation curve, which parcel, how a layer
//! is averaged), the choice is the one NCEP's own archived NAM files are consistent with, judged
//! record by record against those files.

use rayon::prelude::*;

/// Gravity, m s-2.
pub const G: f64 = 9.80665;
/// Water vapour to dry air molar mass ratio.
pub const EPS: f64 = 0.622;
/// Poisson's exponent for dry air (Bolton 1980).
pub const KAPPA: f64 = 0.2854;
/// The reflectivity of the echo top, dBZ.
pub const ECHO_TOP_DBZ: f64 = 18.3;
/// The echo top where no level reaches [`ECHO_TOP_DBZ`], m (the value NCEP's files carry there).
pub const NO_ECHO_TOP: f64 = -5000.0;
/// NCEP's surface lifted index record (0.7.192) carries the index plus 273.15 K.
pub const LFTX_OFFSET: f64 = 273.15;
/// The deviation of the right-moving storm from the mean wind, m/s (Bunkers et al. 2000).
pub const BUNKERS_D: f64 = 7.5;
/// Critical bulk Richardson number of the boundary-layer top (Vogelezang and Holtslag 1996).
pub const RI_CRIT: f64 = 0.25;

/// The parcels of NCEP's CAPE and CIN records.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Parcel {
    /// From the lowest model level ("surface").
    Surface,
    /// The best of the six 30 hPa layers in the lowest 180 hPa ("180-0 mb above ground").
    Best180,
}

impl Parcel {
    const ALL: [Parcel; 2] = [Parcel::Surface, Parcel::Best180];
    fn index(self) -> usize {
        self as usize
    }
}

/// One record of the pass.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Rec {
    Retop,
    /// Reflectivity at a height above ground, m.
    RefdAgl(f64),
    Lftx,
    Pli,
    Best4,
    Haines,
    Cape(Parcel),
    Cin(Parcel),
    /// 0-6 km shear, frame orientation.
    Ushr6,
    Vshr6,
    /// Storm-relative helicity from the ground to a height above ground, m.
    Hlcy(f64),
    /// Storm motion, frame orientation.
    Ustm,
    Vstm,
    Gust,
}

/// The column state of a frame, level-major (`a[k * n + i]`), heights above sea level.
pub struct Columns<'a> {
    pub n: usize,
    pub nz: usize,
    /// Mid-layer pressure, Pa.
    pub p: &'a [f32],
    /// Mid-layer temperature, K.
    pub tk: &'a [f32],
    /// Mid-layer water vapour mixing ratio, kg/kg.
    pub r: &'a [f32],
    /// Mid-layer height, m.
    pub zm: &'a [f32],
    pub u: &'a [f32],
    pub v: &'a [f32],
    /// Interface pressure and height, nz + 1 levels, the ground first.
    pub pint: &'a [f32],
    pub zint: &'a [f32],
    pub refl: Option<&'a [f32]>,
    pub land: Option<&'a [f32]>,
    pub u10: Option<&'a [f32]>,
    pub v10: Option<&'a [f32]>,
}

/// The planes of one pass.
pub struct Planes {
    n: usize,
    recs: Vec<Rec>,
    data: Vec<f32>,
}

impl Planes {
    /// The plane of `rec`, or why it was not made.
    pub fn get(&self, rec: Rec) -> Result<Vec<f32>, String> {
        let j = self.recs.iter().position(|r| *r == rec).ok_or_else(|| format!("{rec:?} was not asked of the column pass"))?;
        let m = self.recs.len();
        Ok((0..self.n).into_par_iter().map(|i| self.data[i * m + j]).collect())
    }
}

/// Why a record cannot be made from this frame, or None.
fn missing(c: &Columns<'_>, recs: &[Rec]) -> Option<String> {
    for r in recs {
        match r {
            Rec::Retop | Rec::RefdAgl(_) if c.refl.is_none() => return Some("the frame carries no 3-D REFL_10CM".into()),
            Rec::Haines if c.land.is_none() => return Some("the frame carries no LANDMASK".into()),
            Rec::Gust if c.u10.is_none() || c.v10.is_none() => return Some("the gust needs U10 and V10 in the frame".into()),
            _ => {}
        }
    }
    None
}

/// Every record of `recs`, from one pass over each column.
pub fn run(c: &Columns<'_>, recs: &[Rec]) -> Result<Planes, String> {
    let (n, nz) = (c.n, c.nz);
    let vol = n * nz;
    let ivol = n * (nz + 1);
    for (name, a, len) in [("p", c.p, vol), ("tk", c.tk, vol), ("r", c.r, vol), ("zm", c.zm, vol), ("u", c.u, vol), ("v", c.v, vol),
                           ("pint", c.pint, ivol), ("zint", c.zint, ivol)] {
        if a.len() != len {
            return Err(format!("column pass: {name} has {} values, not {len}", a.len()));
        }
    }
    if let Some(why) = missing(c, recs) {
        return Err(why);
    }
    let m = recs.len();
    let mut data = vec![f32::NAN; n * m];
    let need_parcels: [bool; 2] = Parcel::ALL.map(|pc| recs.iter().any(|r| matches!(r, Rec::Cape(x) | Rec::Cin(x) if *x == pc)));
    data.par_chunks_mut(m).enumerate().for_each_init(
        || Col::with_levels(nz),
        |col, (i, out)| {
            col.load(c, i);
            let res = col.records(recs, need_parcels);
            for (o, v) in out.iter_mut().zip(res) {
                *o = v as f32;
            }
        },
    );
    Ok(Planes { n, recs: recs.to_vec(), data })
}

// ------------------------------------------------------------------ thermodynamics (Bolton 1980)

/// Saturation vapour pressure over liquid water, Pa (Bolton 1980, eq. 10).
pub fn es(t: f64) -> f64 {
    let tc = t - 273.15;
    611.2 * (17.67 * tc / (tc + 243.5)).exp()
}

/// Mixing ratio, kg/kg, of vapour pressure `e` at pressure `p`.
pub fn mixr(e: f64, p: f64) -> f64 {
    EPS * e / (p - e).max(1.0)
}

/// Dew point, K, of vapour pressure `e` (eq. 10 inverted).
pub fn dewpoint(e: f64) -> f64 {
    let l = (e.max(1e-6) / 611.2).ln();
    273.15 + 243.5 * l / (17.67 - l)
}

/// Temperature at the lifting condensation level, K (eq. 15).
pub fn t_lcl(t: f64, td: f64) -> f64 {
    1.0 / (1.0 / (td - 56.0) + (t / td).ln() / 800.0) + 56.0
}

/// Equivalent potential temperature, K (eq. 43), of air at T (K), p (Pa), mixing ratio r (kg/kg)
/// whose lifting condensation level is at `tl`.
pub fn theta_e(t: f64, p: f64, r: f64, tl: f64) -> f64 {
    let rg = r * 1000.0;
    t * (1.0e5 / p).powf(KAPPA * (1.0 - 0.28e-3 * rg)) * ((3.376 / tl - 0.00254) * rg * (1.0 + 0.81e-3 * rg)).exp()
}

fn theta_e_sat(t: f64, p: f64) -> f64 {
    theta_e(t, p, mixr(es(t), p), t)
}

/// Temperature at `p` on the pseudo-adiabat of `the`, Newton's method from `guess`.
fn t_moist(the: f64, p: f64, guess: f64) -> f64 {
    let mut t = guess;
    for _ in 0..30 {
        let f = theta_e_sat(t, p) - the;
        let d = (theta_e_sat(t + 0.05, p) - theta_e_sat(t - 0.05, p)) / 0.1;
        let step = (f / d).clamp(-20.0, 20.0);
        t -= step;
        if step.abs() < 1e-4 {
            break;
        }
    }
    t
}

/// Virtual temperature, K.
pub fn tv(t: f64, r: f64) -> f64 {
    t * (1.0 + r / EPS) / (1.0 + r)
}

/// A parcel: its start and the constants of its ascent.
#[derive(Clone, Copy, Debug)]
struct Lifted {
    t0: f64,
    p0: f64,
    r0: f64,
    /// Pressure of the lifting condensation level.
    p_lcl: f64,
    t_lcl: f64,
    the: f64,
}

impl Lifted {
    fn new(t0: f64, p0: f64, r0: f64) -> Lifted {
        let r0 = r0.max(1e-8);
        let e0 = r0 * p0 / (EPS + r0);
        let td = dewpoint(e0).min(t0);
        let tl = t_lcl(t0, td);
        Lifted { t0, p0, r0, p_lcl: p0 * (tl / t0).powf(1.0 / KAPPA), t_lcl: tl, the: theta_e(t0, p0, r0, tl) }
    }
    /// The parcel's temperature and mixing ratio at `p`, `guess` a temperature near the answer.
    fn at(&self, p: f64, guess: f64) -> (f64, f64) {
        if p >= self.p_lcl {
            (self.t0 * (p / self.p0).powf(KAPPA), self.r0)
        } else {
            let t = t_moist(self.the, p, guess.min(self.t_lcl));
            (t, mixr(es(t), p))
        }
    }
}

// ------------------------------------------------------------------ one column

struct Col {
    nz: usize,
    p: Vec<f64>,
    t: Vec<f64>,
    r: Vec<f64>,
    tve: Vec<f64>,
    /// heights above ground of the mid layers, m
    h: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    pi: Vec<f64>,
    zi: Vec<f64>,
    refl: Vec<f64>,
    land: f64,
    u10: f64,
    v10: f64,
}

impl Col {
    fn with_levels(nz: usize) -> Col {
        let z = || vec![0.0; nz];
        Col { nz, p: z(), t: z(), r: z(), tve: z(), h: z(), u: z(), v: z(), pi: vec![0.0; nz + 1], zi: vec![0.0; nz + 1], refl: z(),
              land: f64::NAN, u10: f64::NAN, v10: f64::NAN }
    }

    fn load(&mut self, c: &Columns<'_>, i: usize) {
        let n = c.n;
        let at = |a: &[f32], k: usize| f64::from(a[k * n + i]);
        for k in 0..=self.nz {
            self.pi[k] = at(c.pint, k);
            self.zi[k] = at(c.zint, k);
        }
        for k in 0..self.nz {
            self.p[k] = at(c.p, k);
            self.t[k] = at(c.tk, k);
            self.r[k] = at(c.r, k).max(0.0);
            self.tve[k] = tv(self.t[k], self.r[k]);
            self.h[k] = at(c.zm, k) - self.zi[0];
            self.u[k] = at(c.u, k);
            self.v[k] = at(c.v, k);
        }
        if let Some(rf) = c.refl {
            for k in 0..self.nz {
                self.refl[k] = at(rf, k);
            }
        }
        let one = |a: Option<&[f32]>| a.map_or(f64::NAN, |a| f64::from(a[i]));
        self.land = one(c.land);
        self.u10 = one(c.u10);
        self.v10 = one(c.v10);
    }

    /// `a` at pressure `px`, linear in ln p between the mid layers around it (held beyond the column).
    fn at_p(&self, a: &[f64], px: f64) -> f64 {
        if px >= self.p[0] {
            return a[0];
        }
        for k in 1..self.nz {
            if self.p[k] <= px {
                let w = (px.ln() - self.p[k - 1].ln()) / (self.p[k].ln() - self.p[k - 1].ln());
                return a[k - 1] + w * (a[k] - a[k - 1]);
            }
        }
        a[self.nz - 1]
    }

    /// `a` at height `hx` above ground, linear in height between the mid layers (held below the lowest).
    fn at_h(&self, a: &[f64], hx: f64) -> f64 {
        if hx <= self.h[0] {
            return a[0];
        }
        for k in 1..self.nz {
            if self.h[k] >= hx {
                let w = (hx - self.h[k - 1]) / (self.h[k] - self.h[k - 1]);
                return a[k - 1] + w * (a[k] - a[k - 1]);
            }
        }
        a[self.nz - 1]
    }

    /// Pressure-weighted means of T and r over the layer from `p_bot` up to `p_top` (model layers by
    /// their overlap with it).
    fn layer_mean(&self, p_top: f64, p_bot: f64) -> (f64, f64) {
        let (mut st, mut sr, mut sw) = (0.0, 0.0, 0.0);
        for k in 0..self.nz {
            let w = self.pi[k].min(p_bot) - self.pi[k + 1].max(p_top);
            if w > 0.0 {
                st += w * self.t[k];
                sr += w * self.r[k];
                sw += w;
            }
        }
        if sw > 0.0 {
            (st / sw, sr / sw)
        } else {
            (self.at_p(&self.t, 0.5 * (p_top + p_bot)), self.at_p(&self.r, 0.5 * (p_top + p_bot)))
        }
    }

    /// Lifted index of a parcel: the environment temperature at 500 hPa minus the parcel's virtual
    /// temperature there.
    fn lifted_index(&self, pc: &Lifted) -> f64 {
        let (t, r) = pc.at(50_000.0, 250.0);
        self.at_p(&self.t, 50_000.0) - tv(t, r)
    }

    /// The parcels of the six 30 hPa layers above the ground whose middle is below 500 hPa.
    fn layer_parcels(&self) -> Vec<Lifted> {
        let ps = self.pi[0];
        (0..6)
            .filter_map(|j| {
                let pb = ps - 3000.0 * j as f64;
                let pt = pb - 3000.0;
                let pm = 0.5 * (pt + pb);
                (pm > 50_000.0).then(|| {
                    let (t, r) = self.layer_mean(pt, pb);
                    Lifted::new(t, pm, r)
                })
            })
            .collect()
    }

    /// CAPE and CIN (J/kg) of a parcel starting at pressure `pc.p0`. The buoyancy b = (Tv_parcel -
    /// Tv_env) / Tv_env at each mid layer above the start is integrated in height, g (b_k + b_k+1) / 2
    /// (z_k+1 - z_k), between consecutive mid layers. CAPE is the sum of every positive step up to
    /// the equilibrium level (the last positive one); CIN the sum of the negative steps below the level
    /// of free convection, the base of the buoyant layer that reaches the equilibrium level; both 0 for
    /// a parcel never positively buoyant.
    fn cape_cin(&self, pc: &Lifted) -> (f64, f64) {
        let mut guess = pc.t_lcl;
        // energy of each step between consecutive mid layers above the start (trapezoid in height)
        let mut e: [f64; 128] = [0.0; 128];
        let mut m = 0;
        let mut prev: Option<(f64, f64)> = None; // (buoyancy, height)
        for k in 0..self.nz {
            if self.p[k] > pc.p0 || m >= e.len() {
                continue;
            }
            let (t, r) = pc.at(self.p[k], guess);
            guess = t;
            let b = (tv(t, r) - self.tve[k]) / self.tve[k];
            let z = self.h[k];
            e[m] = match prev {
                Some((b0, z0)) => G * 0.5 * (b + b0) * (z - z0),
                None => G * b * (self.zi[k + 1] - self.zi[k]),
            };
            m += 1;
            prev = Some((b, z));
        }
        let e = &e[..m];
        let Some(el) = e.iter().rposition(|x| *x > 0.0) else { return (0.0, 0.0) };
        let first = e.iter().position(|x| *x > 0.0).unwrap_or(el);
        let lfc = e[..el].iter().rposition(|x| *x <= 0.0).map_or(first, |j| (j + 1).max(first));
        let cape: f64 = e.iter().filter(|x| **x > 0.0).sum();
        let cin: f64 = e[..lfc].iter().filter(|x| **x < 0.0).sum();
        (cape, cin)
    }

    fn parcel(&self, which: Parcel) -> Lifted {
        match which {
            Parcel::Surface => Lifted::new(self.t[0], self.p[0], self.r[0]),
            Parcel::Best180 => {
                let mut best = Lifted::new(self.t[0], self.p[0], self.r[0]);
                let mut li = f64::INFINITY;
                for pc in self.layer_parcels() {
                    let x = self.lifted_index(&pc);
                    if x < li {
                        li = x;
                        best = pc;
                    }
                }
                best
            }
        }
    }

    /// Haines (1988), over land: the low-elevation variant where the surface pressure is at least
    /// 950 hPa, the mid-elevation variant from 850 to 950 hPa, the high-elevation variant above; each
    /// the sum of a stability and a moisture category with Haines's limits (low: T950 - T850 at most 3,
    /// 7 K; mid: T850 - T700 at most 5, 10 K; high: T700 - T500 at most 17, 21 K; dew-point depression
    /// at most 5, 9 K low, 5, 12 K mid, 14, 20 K high). The low variant takes its dew-point depression
    /// at 950 hPa, the level NCEP's files are consistent with (96 % of land points exactly, against
    /// 72 % at 850 hPa, on NCEP's own isobaric fields).
    fn haines(&self) -> f64 {
        if !(self.land >= 0.5) {
            return f64::NAN;
        }
        let cat = |x: f64, a: f64, b: f64| if x <= a { 1.0 } else if x <= b { 2.0 } else { 3.0 };
        let t = |hpa: f64| self.at_p(&self.t, hpa * 100.0);
        let td = |hpa: f64| {
            let r = self.at_p(&self.r, hpa * 100.0).max(1e-8);
            dewpoint(r * hpa * 100.0 / (EPS + r)).min(t(hpa))
        };
        let ps = self.pi[0];
        if ps >= 95_000.0 {
            cat(t(950.0) - t(850.0), 3.0, 7.0) + cat(t(950.0) - td(950.0), 5.0, 9.0)
        } else if ps >= 85_000.0 {
            cat(t(850.0) - t(700.0), 5.0, 10.0) + cat(t(850.0) - td(850.0), 5.0, 12.0)
        } else {
            cat(t(700.0) - t(500.0), 17.0, 21.0) + cat(t(700.0) - td(700.0), 14.0, 20.0)
        }
    }

    /// Mean of the mid-layer winds whose height above ground is within [lo, hi] (None if none is).
    fn level_mean_wind(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        let (mut su, mut sv, mut c) = (0.0, 0.0, 0.0);
        for k in 0..self.nz {
            let hk = self.h[k];
            if hk > hi {
                break;
            }
            if hk >= lo {
                su += self.u[k];
                sv += self.v[k];
                c += 1.0;
            }
        }
        (c > 0.0).then(|| (su / c, sv / c))
    }

    /// Bunkers et al. (2000): (shear u, shear v, storm u, storm v).
    fn storm(&self) -> (f64, f64, f64, f64) {
        let (um, vm) = self.level_mean_wind(0.0, 6000.0).unwrap_or((self.u[0], self.v[0]));
        let (ub, vb) = self.level_mean_wind(0.0, 500.0).unwrap_or((self.u[0], self.v[0]));
        let (ut, vt) = self.level_mean_wind(5500.0, 6000.0).unwrap_or_else(|| (self.at_h(&self.u, 5750.0), self.at_h(&self.v, 5750.0)));
        let (sx, sy) = (ut - ub, vt - vb);
        let s = sx.hypot(sy);
        let (cx, cy) = if s > 1e-6 { (um + BUNKERS_D * sy / s, vm - BUNKERS_D * sx / s) } else { (um, vm) };
        (sx, sy, cx, cy)
    }

    /// Storm-relative helicity, m2 s-2, from the ground to `top` m above ground, for storm motion (cx, cy).
    fn helicity(&self, top: f64, cx: f64, cy: f64) -> f64 {
        let mut sum = 0.0;
        let (mut u0, mut v0) = (self.u[0], self.v[0]);
        for k in 1..self.nz {
            let (u1, v1, last) = if self.h[k] >= top {
                (self.at_h(&self.u, top), self.at_h(&self.v, top), true)
            } else {
                (self.u[k], self.v[k], false)
            };
            sum += (u1 - cx) * (v0 - cy) - (u0 - cx) * (v1 - cy);
            if last {
                break;
            }
            u0 = u1;
            v0 = v1;
        }
        sum
    }

    /// Echo top, m above sea level: the height of the highest mid layer whose reflectivity is at least
    /// [`ECHO_TOP_DBZ`]; [`NO_ECHO_TOP`] where none is.
    fn echo_top(&self) -> f64 {
        (0..self.nz).rev().find(|&k| self.refl[k] >= ECHO_TOP_DBZ).map_or(NO_ECHO_TOP, |k| self.zi[0] + self.h[k])
    }

    /// Height above ground, m, of the boundary-layer top: where the bulk Richardson number from the
    /// lowest model level first reaches [`RI_CRIT`], linear between the mid layers (Vogelezang and
    /// Holtslag 1996; Troen and Mahrt 1986).
    fn pbl_top_ri(&self) -> f64 {
        let thv = |k: usize| tv(self.t[k], self.r[k]) * (1.0e5 / self.p[k]).powf(KAPPA);
        let th0 = thv(0);
        let mut prev = 0.0;
        for k in 1..self.nz {
            let du2 = (self.u[k] - self.u[0]).powi(2) + (self.v[k] - self.v[0]).powi(2) + 1e-6;
            let ri = G * (thv(k) - th0) * (self.h[k] - self.h[0]) / (th0 * du2);
            if ri > RI_CRIT {
                let w = ((RI_CRIT - prev) / (ri - prev)).clamp(0.0, 1.0);
                return self.h[k - 1] + w * (self.h[k] - self.h[k - 1]);
            }
            prev = ri;
        }
        self.h[self.nz - 1]
    }

    /// Surface gust: the 10 m wind speed plus the largest excess of the boundary layer's wind speed
    /// over it, each level's excess weighted by f(z), 1 at the ground falling linearly to 0.5 at 1 km
    /// and 0.5 above (NOAA's published description of the RAP/HRRR gust diagnostic), within the
    /// bulk-Richardson boundary layer ([`Col::pbl_top_ri`]).
    fn gust(&self) -> f64 {
        let s10 = self.u10.hypot(self.v10);
        let top = self.pbl_top_ri();
        let mut ex = 0.0f64;
        for k in 0..self.nz {
            if self.h[k] > top {
                break;
            }
            let f = (1.0 - 0.5 * self.h[k] / 1000.0).clamp(0.5, 1.0);
            ex = ex.max(f * (self.u[k].hypot(self.v[k]) - s10));
        }
        s10 + ex
    }

    fn records(&self, recs: &[Rec], need: [bool; 2]) -> Vec<f64> {
        let mut cc = [(f64::NAN, f64::NAN); 2];
        for pc in Parcel::ALL {
            if need[pc.index()] {
                cc[pc.index()] = self.cape_cin(&self.parcel(pc));
            }
        }
        let wants_storm = recs.iter().any(|r| matches!(r, Rec::Ushr6 | Rec::Vshr6 | Rec::Ustm | Rec::Vstm | Rec::Hlcy(_)));
        let st = if wants_storm { self.storm() } else { (f64::NAN, f64::NAN, f64::NAN, f64::NAN) };
        recs.iter()
            .map(|r| match *r {
                Rec::Retop => self.echo_top(),
                Rec::RefdAgl(h) => self.at_h(&self.refl, h).max(f64::from(crate::rrfs_upp::NO_ECHO_DBZ)),
                Rec::Lftx => self.lifted_index(&self.parcel(Parcel::Surface)) + LFTX_OFFSET,
                Rec::Pli => {
                    let ps = self.pi[0];
                    let (t, r) = self.layer_mean(ps - 3000.0, ps);
                    self.lifted_index(&Lifted::new(t, ps - 1500.0, r))
                }
                Rec::Best4 => self.layer_parcels().iter().map(|pc| self.lifted_index(pc)).fold(f64::INFINITY, f64::min),
                Rec::Haines => self.haines(),
                Rec::Cape(pc) => cc[pc.index()].0,
                Rec::Cin(pc) => cc[pc.index()].1,
                Rec::Ushr6 => st.0,
                Rec::Vshr6 => st.1,
                Rec::Ustm => st.2,
                Rec::Vstm => st.3,
                Rec::Hlcy(top) => self.helicity(top, st.2, st.3),
                Rec::Gust => self.gust(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A column of `nz` layers 250 m deep over ground at 1000 hPa: temperature `t(z)`, mixing ratio
    /// `r(z)`, wind `w(z)`, pressure hydrostatic.
    fn column(nz: usize, t: impl Fn(f64) -> f64, r: impl Fn(f64) -> f64, w: impl Fn(f64) -> (f64, f64)) -> Vec<Vec<f32>> {
        let dz = 250.0;
        let (mut pi, mut zi) = (vec![100_000.0f64], vec![0.0f64]);
        let (mut p, mut tk, mut rr, mut zm, mut u, mut v) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        for k in 0..nz {
            let z = (k as f64 + 0.5) * dz;
            let tv_ = tv(t(z), r(z));
            let p_top = pi[k] * (-G * dz / (287.04 * tv_)).exp();
            p.push((pi[k] * p_top).sqrt());
            pi.push(p_top);
            zi.push(zi[k] + dz);
            tk.push(t(z));
            rr.push(r(z));
            zm.push(z);
            let (a, b) = w(z);
            u.push(a);
            v.push(b);
        }
        [p, tk, rr, zm, u, v, pi, zi].into_iter().map(|x| x.into_iter().map(|y| y as f32).collect()).collect()
    }

    fn run1(c: &[Vec<f32>], refl: Option<&[f32]>, recs: &[Rec]) -> Vec<f32> {
        let nz = c[0].len();
        let (land, u10, v10) = (vec![1.0f32], vec![c[4][0]], vec![c[5][0]]);
        let cols = Columns { n: 1, nz, p: &c[0], tk: &c[1], r: &c[2], zm: &c[3], u: &c[4], v: &c[5], pint: &c[6], zint: &c[7], refl,
                             land: Some(&land), u10: Some(&u10), v10: Some(&v10) };
        let pl = run(&cols, recs).unwrap();
        recs.iter().map(|r| pl.get(*r).unwrap()[0]).collect()
    }

    #[test]
    fn bolton_values() {
        // Bolton (1980): es(0 C) = 611.2 Pa; the dew point inverts es
        assert!((es(273.15) - 611.2).abs() < 1e-9);
        assert!((dewpoint(es(285.0)) - 285.0).abs() < 1e-9);
        // a saturated parcel's LCL temperature is its own
        assert!((t_lcl(290.0, 290.0) - 290.0).abs() < 0.01);
        // theta-e of dry air is theta
        assert!((theta_e(300.0, 85_000.0, 0.0, 280.0) - 300.0 * (1.0e5f64 / 85_000.0).powf(KAPPA)).abs() < 1e-9);
        // the pseudo-adiabat keeps theta-e
        let th = theta_e_sat(295.0, 90_000.0);
        let t = t_moist(th, 50_000.0, 260.0);
        assert!((theta_e_sat(t, 50_000.0) - th).abs() < 1e-3 && t < 295.0);
    }

    #[test]
    fn a_stable_dry_column_has_no_cape_and_a_positive_lifted_index() {
        let c = column(60, |z| 288.0 - 0.004 * z, |_| 0.001, |_| (0.0, 0.0));
        let v = run1(&c, None, &[Rec::Cape(Parcel::Surface), Rec::Cin(Parcel::Surface), Rec::Lftx, Rec::Pli, Rec::Best4]);
        assert_eq!(v[0], 0.0);
        assert_eq!(v[1], 0.0);
        assert!(v[2] as f64 - LFTX_OFFSET > 5.0 && v[3] > 5.0 && v[4] > 5.0, "{v:?}");
    }

    #[test]
    fn a_warm_moist_column_under_a_cool_one_is_unstable() {
        // 7 K/km below 12 km, moist near the ground
        let c = column(60, |z| if z < 12_000.0 { 300.0 - 0.007 * z } else { 216.0 }, |z| 0.016 * (-z / 2500.0).exp(), |_| (0.0, 0.0));
        let all = [Rec::Cape(Parcel::Surface), Rec::Cin(Parcel::Surface), Rec::Cape(Parcel::Best180), Rec::Lftx, Rec::Best4];
        let v = run1(&c, None, &all);
        assert!(v[0] > 1000.0, "{v:?}");
        assert!(v[1] <= 0.0);
        assert!(v[2] > 0.0, "{v:?}");
        assert!((v[3] as f64) - LFTX_OFFSET < -3.0 && v[4] < -3.0, "{v:?}");
    }

    #[test]
    fn haines_categories() {
        // dry and steep: the highest index in the low variant (ground at 1000 hPa)
        let c = column(60, |z| 300.0 - 0.0098 * z.min(3000.0) - 0.006 * (z - 3000.0).max(0.0), |_| 0.002, |_| (0.0, 0.0));
        assert_eq!(run1(&c, None, &[Rec::Haines])[0], 6.0);
        // moist and isothermal: the lowest
        let c = column(60, |_| 280.0, |_| 0.0062, |_| (0.0, 0.0));
        assert_eq!(run1(&c, None, &[Rec::Haines])[0], 2.0);
    }

    #[test]
    fn calm_columns_have_no_shear_helicity_or_storm_motion() {
        let c = column(60, |z| 288.0 - 0.0065 * z, |_| 0.005, |_| (0.0, 0.0));
        let v = run1(&c, None, &[Rec::Ushr6, Rec::Vshr6, Rec::Ustm, Rec::Vstm, Rec::Hlcy(3000.0), Rec::Hlcy(1000.0)]);
        assert!(v.iter().all(|x| x.abs() < 1e-6), "{v:?}");
    }

    #[test]
    fn veering_wind_gives_positive_helicity_and_a_right_moving_storm() {
        // the wind turns clockwise with height at 10 m/s: a circular hodograph
        let w = |z: f64| {
            let a = (z / 6000.0).min(1.0) * std::f64::consts::FRAC_PI_2;
            (-10.0 * a.cos(), 10.0 * a.sin())
        };
        let c = column(60, |z| 288.0 - 0.0065 * z, |_| 0.005, w);
        let v = run1(&c, None, &[Rec::Ushr6, Rec::Vshr6, Rec::Ustm, Rec::Vstm, Rec::Hlcy(3000.0)]);
        // shear points from (-10, 0) toward (0, 10): east and north
        assert!(v[0] > 5.0 && v[1] > 5.0, "{v:?}");
        // a storm right of the shear sees streamwise vorticity: positive helicity
        assert!(v[4] > 20.0, "{v:?}");
    }

    #[test]
    fn echo_top_and_reflectivity_above_ground() {
        let c = column(40, |z| 288.0 - 0.0065 * z, |_| 0.005, |_| (0.0, 0.0));
        let refl: Vec<f32> = (0..40).map(|k| if k < 20 { 30.0 } else { -30.0 }).collect();
        let v = run1(&c, Some(&refl), &[Rec::Retop, Rec::RefdAgl(1000.0)]);
        assert_eq!(v[0], 4875.0); // the 20th layer's middle
        assert_eq!(v[1], 30.0);
        let none = vec![-35.0f32; 40];
        let v = run1(&c, Some(&none), &[Rec::Retop, Rec::RefdAgl(1000.0)]);
        assert_eq!(v[0] as f64, NO_ECHO_TOP);
        assert_eq!(v[1], crate::rrfs_upp::NO_ECHO_DBZ);
    }

    #[test]
    fn gust_mixes_down_the_boundary_layer_wind() {
        // a neutral, well-mixed layer below 1.5 km under an inversion, the wind growing with height
        let t = |z: f64| if z < 1500.0 { 300.0 - 0.0098 * z } else { 300.0 - 0.0098 * 1500.0 + 0.01 * (z - 1500.0) };
        let c = column(60, t, |_| 0.0, |z| (5.0 + z / 100.0, 0.0));
        let g = run1(&c, None, &[Rec::Gust])[0] as f64;
        let s10 = 5.0 + 125.0 / 100.0;
        assert!(g > s10 + 1.0 && g < 5.0 + 1500.0 / 100.0, "{g}");
        // a strongly stable column keeps the gust near the 10 m wind
        let c = column(60, |z| 270.0 + 0.02 * z, |_| 0.0, |z| (5.0 + z / 100.0, 0.0));
        let g = run1(&c, None, &[Rec::Gust])[0] as f64;
        assert!(g < s10 + 1.5, "{g}");
    }

    #[test]
    fn a_frame_without_reflectivity_says_so() {
        let c = column(10, |_| 280.0, |_| 0.001, |_| (0.0, 0.0));
        let cols = Columns { n: 1, nz: 10, p: &c[0], tk: &c[1], r: &c[2], zm: &c[3], u: &c[4], v: &c[5], pint: &c[6], zint: &c[7], refl: None,
                             land: None, u10: None, v10: None };
        assert!(run(&cols, &[Rec::Retop]).err().unwrap().contains("REFL_10CM"));
        assert!(run(&cols, &[Rec::Haines]).err().unwrap().contains("LANDMASK"));
        assert!(run(&cols, &[Rec::Pli]).is_ok());
    }
}
