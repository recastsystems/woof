//! NAM awphys and hiresf surface, near-surface and column records that the RRFS field set does not
//! carry (group A), one plane per call from the frame's column state (rw-post mass and interface
//! slots, k = 0 at the bottom, heights above mean sea level), each column on its own task.
//!
//! Identities, levels and units are those of NCEP's awphys and hiresf inventories and the NCEP GRIB2
//! tables (code tables 4.2 and 4.5). Every method is judged against NCEP's archived files of the same
//! cycle, record by record and on maps.
//!
//! Published sources (each named at the step it is used for):
//! - Thermodynamics: Bolton 1980, Mon. Wea. Rev. 108, 1046-1053 (saturation vapour pressure, eq. 10,
//!   and its inverse for the dew point); Wallace and Hobbs 2006, Atmospheric Science, 2nd ed., ch. 3
//!   (constants, potential and virtual temperature, saturation humidity eps e_s / p, the hydrostatic
//!   relation); the psychrometric relation (AMS Glossary of Meteorology, "wet-bulb temperature").
//! - Layer means and column integrals over pressure: the hydrostatic relation, dm = dp / g.
//! - Tropopause: the WMO lapse-rate definition (WMO Bulletin 6 (1957), 134-138); NCEP level type 7.
//! - Maximum wind level: NCEP level type 6, searched between 500 and 100 hPa, the range NCEP's archived
//!   records span.
//! - Boundary-layer height from the bulk Richardson number: Stull 1988, An Introduction to Boundary
//!   Layer Meteorology, sec. 5.6; Vogelezang and Holtslag 1996, Bound.-Layer Meteor. 81, 245-269
//!   (critical value 0.25).
//! - Ventilation rate: NWS fire-weather usage (mixing height times transport wind).
//! - Visibility from hydrometeor extinction: Stoelinga and Warner 1999, J. Appl. Meteor. 38, 385-404;
//!   Koschmieder's law with the 2 % contrast threshold (WMO-No. 8); rain water from rain rate:
//!   Marshall and Palmer 1948, J. Meteor. 5, 165-166.
//! - Below-ground temperature: the U.S. Standard Atmosphere 1976 lapse rate, 6.5 K/km.
//! - Brightness temperature from outgoing longwave: the Stefan-Boltzmann law.

use rayon::prelude::*;
use rw_post::state::{InterfaceState as I, MassState as M};

/// The frame's column state on the output grid.
pub struct Cols<'a> {
    pub n: usize,
    pub nz: usize,
    pub mass: &'a [f32],
    pub int: &'a [f32],
    pub terrain: &'a [f32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Var {
    T,
    Q,
    P,
    U,
    V,
    Rh,
    /// Height above mean sea level of the mass level (NAM nest max-wind height).
    Z,
}

/// One plane, or the reason the record is left out.
pub type Got = Result<Vec<f32>, String>;

/// The left-out reason of a record this build has no method for (manifest and run index text).
pub fn no_method(record: &str) -> Got {
    Err(format!("no method yet for {record}"))
}

// ---------------------------------------------------------------- constants and thermodynamics

/// Standard gravity (m s-2).
pub const G: f64 = 9.80665;
/// Gas constant of dry air and specific heat at constant pressure (J kg-1 K-1), Wallace and Hobbs 2006.
pub const RD: f64 = 287.0;
pub const CP: f64 = 1004.0;
/// Latent heat of vaporization at 0 C (J kg-1).
pub const LV: f64 = 2.5e6;
/// Rd / Rv.
pub const EPS: f64 = 0.622;
pub const KAPPA: f64 = RD / CP;
pub const T0: f64 = 273.15;
/// U.S. Standard Atmosphere 1976 tropospheric lapse rate (K m-1).
pub const STD_LAPSE: f64 = 0.0065;
/// Stefan-Boltzmann constant (W m-2 K-4), CODATA 2018.
pub const SIGMA: f64 = 5.670_374_419e-8;
/// The largest visibility the record carries (m): 15 statute miles, the top of NCEP's archived VIS.
pub const VIS_MAX: f64 = 24_140.0;
/// Critical bulk Richardson number (Vogelezang and Holtslag 1996).
pub const RIB_CRIT: f64 = 0.25;

/// Saturation vapour pressure over liquid water (Pa), Bolton 1980 eq. 10.
#[inline]
pub fn es(t: f64) -> f64 {
    611.2 * ((17.67 * (t - T0)) / (t - 29.65)).exp()
}

/// Saturation specific humidity (kg/kg) at temperature `t` (K) and pressure `p` (Pa).
#[inline]
pub fn qsat(t: f64, p: f64) -> f64 {
    let e = es(t);
    EPS * e / (p - (1.0 - EPS) * e).max(1.0e-3 * p)
}

/// Relative humidity (%) with respect to liquid water: q / q_s with the saturation humidity taken as
/// eps e_s / p (Wallace and Hobbs 2006, sec. 3.5), in 0..100.
#[inline]
pub fn rh_pct(t: f64, q: f64, p: f64) -> f64 {
    (100.0 * q.max(0.0) * p / (EPS * es(t))).clamp(0.0, 100.0)
}

/// Dew point (K) from specific humidity and pressure: the inverse of Bolton 1980 eq. 10.
#[inline]
pub fn dewpoint(q: f64, p: f64) -> f64 {
    let q = q.max(1.0e-10);
    let e = (q * p / (EPS + (1.0 - EPS) * q)).max(1.0e-3);
    let x = (e / 611.2).ln();
    T0 + 243.5 * x / (17.67 - x)
}

/// Wet-bulb temperature (K) of air at `t` (K), specific humidity `q`, pressure `p` (Pa): the root of the
/// psychrometric relation cp (T - Tw) = Lv (r_s(Tw, p) - r), mixing ratios r, by bisection between the dew
/// point and the temperature (the function is monotone there).
pub fn wet_bulb(t: f64, q: f64, p: f64) -> f64 {
    if !(t.is_finite() && q.is_finite() && p.is_finite()) {
        return f64::NAN;
    }
    let q = q.max(1.0e-10);
    let r = q / (1.0 - q);
    let rs = |tw: f64| {
        let e = es(tw);
        EPS * e / (p - e).max(1.0e-3 * p)
    };
    let f = |tw: f64| CP * (t - tw) - LV * (rs(tw) - r);
    let mut hi = t;
    let mut lo = dewpoint(q, p).min(t) - 1.0;
    if f(hi) >= 0.0 {
        return t; // saturated or supersaturated: the wet bulb is the air temperature
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

// ---------------------------------------------------------------- column access

impl Cols<'_> {
    #[inline]
    fn m(&self, s: M, k: usize, i: usize) -> f64 {
        f64::from(self.mass[(s as usize * self.nz + k) * self.n + i])
    }
    #[inline]
    fn pi(&self, k: usize, i: usize) -> f64 {
        f64::from(self.int[(I::PInt as usize * (self.nz + 1) + k) * self.n + i])
    }
    #[inline]
    fn zi(&self, k: usize, i: usize) -> f64 {
        f64::from(self.int[(I::ZInt as usize * (self.nz + 1) + k) * self.n + i])
    }
    fn plane(&self, f: impl Fn(usize) -> f64 + Sync + Send) -> Vec<f32> {
        (0..self.n).into_par_iter().map(|i| f(i) as f32).collect()
    }
    fn check(&self) -> Result<(), String> {
        let vol = self.nz * self.n;
        if self.mass.len() < M::COUNT * vol || self.int.len() < 2 * (self.nz + 1) * self.n {
            return Err("the frame's column state is shorter than its shape".into());
        }
        Ok(())
    }
    /// `v` on mass level `k`.
    fn at_level(&self, v: Var, k: usize, i: usize) -> f64 {
        match v {
            Var::T => self.m(M::Tk, k, i),
            Var::Q => self.m(M::Q, k, i),
            Var::P => self.m(M::PFull, k, i),
            Var::U => self.m(M::U, k, i),
            Var::V => self.m(M::V, k, i),
            Var::Z => self.m(M::ZMass, k, i),
            Var::Rh => rh_pct(self.m(M::Tk, k, i), self.m(M::Q, k, i), self.m(M::PFull, k, i)),
        }
    }

    /// `v` at height `z` (m above mean sea level): linear in height between mass levels; pressure with ln p
    /// linear in height (the hydrostatic relation for a layer of uniform temperature). Below the lowest mass level
    /// pressure continues the slope from the ground interface to the lowest mass level, temperature follows the
    /// standard-atmosphere lapse rate from the lowest mass level and the other variables keep the lowest level's
    /// value. Above the highest mass level: missing.
    fn at_height(&self, v: Var, z: f64, i: usize) -> f64 {
        let nz = self.nz;
        let z0 = self.m(M::ZMass, 0, i);
        if z < z0 {
            return match v {
                Var::P => {
                    let (zg, pg) = (self.zi(0, i), self.pi(0, i));
                    let p0 = self.m(M::PFull, 0, i);
                    if z0 - zg <= 0.0 {
                        return p0;
                    }
                    let slope = (p0.ln() - pg.ln()) / (z0 - zg);
                    (p0.ln() + slope * (z - z0)).exp()
                }
                Var::T => self.m(M::Tk, 0, i) + STD_LAPSE * (z0 - z),
                Var::Z => z,
                Var::Rh => {
                    let t = self.at_height(Var::T, z, i);
                    let p = self.at_height(Var::P, z, i);
                    rh_pct(t, self.m(M::Q, 0, i), p)
                }
                _ => self.at_level(v, 0, i),
            };
        }
        for k in 0..nz - 1 {
            let (za, zb) = (self.m(M::ZMass, k, i), self.m(M::ZMass, k + 1, i));
            if z >= za && z <= zb {
                let w = if zb > za { (z - za) / (zb - za) } else { 0.0 };
                return match v {
                    Var::P => {
                        let (pa, pb) = (self.m(M::PFull, k, i), self.m(M::PFull, k + 1, i));
                        (pa.ln() + (pb.ln() - pa.ln()) * w).exp()
                    }
                    Var::Z => z,
                    Var::Rh => {
                        let t = self.at_height(Var::T, z, i);
                        let p = self.at_height(Var::P, z, i);
                        let q = self.at_height(Var::Q, z, i);
                        rh_pct(t, q, p)
                    }
                    _ => {
                        let (a, b) = (self.at_level(v, k, i), self.at_level(v, k + 1, i));
                        a + (b - a) * w
                    }
                };
            }
        }
        f64::NAN
    }

    /// Calls `f(k, dp)` for every model layer k (between interfaces k and k + 1) that overlaps the pressure
    /// layer [p_lo, p_hi], dp the overlap (Pa).
    fn overlap(&self, i: usize, p_lo: f64, p_hi: f64, mut f: impl FnMut(usize, f64)) {
        for k in 0..self.nz {
            let lo = self.pi(k, i).min(p_hi);
            let hi = self.pi(k + 1, i).max(p_lo);
            let dp = lo - hi;
            if dp > 0.0 {
                f(k, dp);
            }
        }
    }

    /// The pressure layer `top`..`bot` Pa above the ground of column i, as (p_lo, p_hi).
    fn pdiff_bounds(&self, i: usize, top: f64, bot: f64) -> (f64, f64) {
        let ps = self.pi(0, i);
        let (far, near) = if top >= bot { (top, bot) } else { (bot, top) };
        (ps - far, ps - near)
    }

    /// Pressure-thickness weighted mean of `g(k)` over [p_lo, p_hi].
    fn layer_mean(&self, i: usize, p_lo: f64, p_hi: f64, g: impl Fn(usize) -> f64) -> f64 {
        let (mut w, mut s) = (0.0, 0.0);
        self.overlap(i, p_lo, p_hi, |k, dp| {
            w += dp;
            s += dp * g(k);
        });
        if w > 0.0 { s / w } else { f64::NAN }
    }

    /// The first upward crossing of `thr` by the profile (z, x) that starts at (z_start, x_start) and continues
    /// through the mass levels: (height of the crossing, linear in height), or None when the profile does
    /// not cross below the model top. The start must be warmer than `thr`.
    fn first_crossing(&self, i: usize, z_start: f64, x_start: f64, thr: f64, x_at: impl Fn(usize) -> f64) -> Option<f64> {
        let (mut za, mut xa) = (z_start, x_start);
        for k in 0..self.nz {
            let zb = self.m(M::ZMass, k, i);
            if zb <= za {
                continue;
            }
            let xb = x_at(k);
            if !xb.is_finite() {
                return None;
            }
            if xb <= thr {
                let w = if xa > xb { (xa - thr) / (xa - xb) } else { 0.0 };
                return Some(za + (zb - za) * w);
            }
            za = zb;
            xa = xb;
        }
        None
    }

    /// Bulk Richardson boundary-layer height (m above mean sea level) of column i: the lowest height above the
    /// lowest mass level at which Ri_b = g (theta_v(z) - theta_v0) (z - z0) / (theta_v0 |V(z) - V0|^2) reaches
    /// [`RIB_CRIT`], linear in height between mass levels (Stull 1988 sec. 5.6; Vogelezang and Holtslag 1996, the
    /// shear form, referred to the lowest mass level).
    fn pbl_top(&self, i: usize) -> f64 {
        let z0 = self.m(M::ZMass, 0, i);
        let th0 = self.m(M::ThetaV, 0, i);
        let (u0, v0) = (self.m(M::U, 0, i), self.m(M::V, 0, i));
        if !(z0.is_finite() && th0.is_finite() && u0.is_finite() && v0.is_finite()) {
            return f64::NAN;
        }
        let (mut zp, mut rp) = (z0, 0.0);
        for k in 1..self.nz {
            let zk = self.m(M::ZMass, k, i);
            let (du, dv) = (self.m(M::U, k, i) - u0, self.m(M::V, k, i) - v0);
            let shear2 = (du * du + dv * dv).max(1.0e-6);
            let rib = G * (self.m(M::ThetaV, k, i) - th0) * (zk - z0) / (th0 * shear2);
            if !rib.is_finite() {
                return f64::NAN;
            }
            if rib >= RIB_CRIT {
                let w = if rib > rp { (RIB_CRIT - rp) / (rib - rp) } else { 0.0 };
                return zp + (zk - zp) * w;
            }
            zp = zk;
            rp = rib;
            if self.m(M::PFull, k, i) < 10_000.0 {
                break;
            }
        }
        zp
    }

    /// Pressure-thickness weighted mean wind (u, v) from the ground to height `ztop` (m above mean sea level).
    fn mean_wind_below(&self, i: usize, ztop: f64) -> (f64, f64) {
        let (mut w, mut su, mut sv) = (0.0, 0.0, 0.0);
        for k in 0..self.nz {
            let (za, zb) = (self.zi(k, i), self.zi(k + 1, i));
            if za >= ztop && k > 0 {
                break;
            }
            let frac = if zb <= ztop || zb <= za { 1.0 } else { ((ztop - za) / (zb - za)).clamp(0.0, 1.0) };
            let dp = (self.pi(k, i) - self.pi(k + 1, i)) * if k == 0 { frac.max(1.0e-3) } else { frac };
            w += dp;
            su += dp * self.m(M::U, k, i);
            sv += dp * self.m(M::V, k, i);
        }
        if w > 0.0 { (su / w, sv / w) } else { (f64::NAN, f64::NAN) }
    }
}

// ---------------------------------------------------------------- the records

impl Cols<'_> {
    /// `v` at `h` m above ground (NAM's 80 m TMP, SPFH and PRES records, level type 103): linear in height
    /// between mass levels, pressure ln p linear in height (hydrostatic).
    pub fn at_agl(&self, v: Var, h: f64) -> Got {
        self.check()?;
        Ok(self.plane(|i| self.at_height(v, self.zi(0, i) + h, i)))
    }

    /// `v` at `h` m above mean sea level (the hiresf flight-level TMP, UGRD and VGRD records, level type 102);
    /// below the ground temperature follows the standard-atmosphere lapse rate and wind keeps the lowest
    /// level's value.
    pub fn at_msl(&self, v: Var, h: f64) -> Got {
        self.check()?;
        Ok(self.plane(|i| self.at_height(v, h, i)))
    }

    /// RH (%) at mass level `k` (the hiresf RH record on hybrid level `k + 1`, level type 105), with respect to
    /// liquid water (Bolton 1980).
    pub fn rh_level(&self, k: usize) -> Got {
        self.check()?;
        if k >= self.nz {
            return Err(format!("the frame has no mass level {}", k + 1));
        }
        Ok(self.plane(|i| self.at_level(Var::Rh, k, i)))
    }

    /// The column integral of the summed mixing ratios `q` ([k][cell], kg/kg), kg m-2, over every model
    /// layer or, with `colder_than` (K), only the layers colder than that (the hiresf column-total
    /// records, level type 200): sum of q dp / g over the model layers (hydrostatic).
    pub fn column_integral(&self, q: &[f32], colder_than: Option<f64>) -> Got {
        self.check()?;
        if q.len() < self.nz * self.n {
            return Err("the mixing-ratio field is shorter than the column".into());
        }
        Ok(self.plane(|i| {
            let mut s = 0.0;
            for k in 0..self.nz {
                if let Some(c) = colder_than {
                    if !(self.m(M::Tk, k, i) < c) {
                        continue;
                    }
                }
                let x = f64::from(q[k * self.n + i]);
                if x.is_finite() && x > 0.0 {
                    s += x * (self.pi(k, i) - self.pi(k + 1, i)) / G;
                }
            }
            s
        }))
    }

    /// The mean of a 3-D field `a` ([k][cell]) over the layer `top`..`bot` Pa above the ground, or with
    /// `integral` its column integral over the layer (kg m-2 for a mixing ratio): the hiresf PWAT and VVEL
    /// records between two pressure differences from the ground (level type 108). Pressure-thickness weights.
    pub fn pdiff_of(&self, a: &[f32], top: f64, bot: f64, integral: bool) -> Got {
        self.check()?;
        if a.len() < self.nz * self.n {
            return Err("the field is shorter than the column".into());
        }
        Ok(self.plane(|i| {
            let (lo, hi) = self.pdiff_bounds(i, top, bot);
            if integral {
                let mut s = 0.0;
                self.overlap(i, lo, hi, |k, dp| s += f64::from(a[k * self.n + i]).max(0.0) * dp / G);
                s
            } else {
                self.layer_mean(i, lo, hi, |k| f64::from(a[k * self.n + i]))
            }
        }))
    }

    /// A 3-D field `a` ([k][cell]) on the pressure surface `pa` (Pa): the hiresf isobaric records of
    /// frame carriers (`iso:NAME`, for example the rime factor), level type 100. Linear in ln p between mass
    /// levels; below the lowest mass level the lowest level's value; above the highest, missing.
    pub fn iso_of(&self, a: &[f32], pa: f64) -> Got {
        self.check()?;
        if a.len() < self.nz * self.n {
            return Err("the field is shorter than the column".into());
        }
        let lnp = pa.ln();
        Ok(self.plane(|i| {
            let val = |k: usize| f64::from(a[k * self.n + i]);
            if pa >= self.m(M::PFull, 0, i) {
                return val(0);
            }
            for k in 0..self.nz - 1 {
                let (pa_, pb) = (self.m(M::PFull, k, i), self.m(M::PFull, k + 1, i));
                if pa <= pa_ && pa >= pb {
                    let w = (pa_.ln() - lnp) / (pa_.ln() - pb.ln());
                    return val(k) + (val(k + 1) - val(k)) * w;
                }
            }
            f64::NAN
        }))
    }

    /// `v` over the layer `top`..`bot` Pa above the ground (TMP, SPFH, PRES, RH, UGRD, VGRD between two
    /// pressure differences from the ground, level type 108): pressure-thickness weighted layer means; RH is
    /// that of the layer's mean temperature, specific humidity and pressure.
    pub fn pdiff_layer(&self, v: Var, top: f64, bot: f64) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let (lo, hi) = self.pdiff_bounds(i, top, bot);
            match v {
                Var::Rh => {
                    let t = self.layer_mean(i, lo, hi, |k| self.m(M::Tk, k, i));
                    let q = self.layer_mean(i, lo, hi, |k| self.m(M::Q, k, i));
                    let p = self.layer_mean(i, lo, hi, |k| self.m(M::PFull, k, i));
                    rh_pct(t, q, p)
                }
                _ => self.layer_mean(i, lo, hi, |k| self.at_level(v, k, i)),
            }
        }))
    }

    /// Potential temperature (K) of the layer `top`..`bot` Pa above the ground (hiresf POT, level type 108):
    /// the pressure-thickness weighted mean of theta = T (p0 / p)^(Rd/cp) (Wallace and Hobbs 2006).
    pub fn pdiff_potential_temperature(&self, top: f64, bot: f64) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let (lo, hi) = self.pdiff_bounds(i, top, bot);
            self.layer_mean(i, lo, hi, |k| self.m(M::Tk, k, i) * (1.0e5 / self.m(M::PFull, k, i)).powf(KAPPA))
        }))
    }

    /// Dew point (K) of the layer `top`..`bot` Pa above the ground (hiresf DPT, level type 108): of the layer's
    /// mean specific humidity and pressure (Bolton 1980 eq. 10 inverted).
    pub fn pdiff_dewpoint(&self, top: f64, bot: f64) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let (lo, hi) = self.pdiff_bounds(i, top, bot);
            let q = self.layer_mean(i, lo, hi, |k| self.m(M::Q, k, i));
            let p = self.layer_mean(i, lo, hi, |k| self.m(M::PFull, k, i));
            dewpoint(q, p)
        }))
    }

    /// RH (%) over the sigma layer `s_top`..`s_bot` (p / psfc; NAM's RH 0.33-1.0, level type 104): the
    /// pressure-thickness weighted mean of each model layer's RH.
    pub fn sigma_rh(&self, s_top: f64, s_bot: f64) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let ps = self.pi(0, i);
            let (lo, hi) = (s_top.min(s_bot) * ps, s_top.max(s_bot) * ps);
            self.layer_mean(i, lo, hi, |k| self.at_level(Var::Rh, k, i))
        }))
    }

    /// Height (m above mean sea level) of the lowest wet-bulb zero (level type 245), from the 2 m state
    /// (`t2` K, `q2` specific humidity, `psfc` Pa) and the column: the first upward 0 C crossing of the
    /// wet-bulb temperature, linear in height, starting at 2 m. Where the wet bulb is at or below 0 C at 2 m the
    /// crossing is continued below the ground at the standard-atmosphere lapse rate from 2 m.
    pub fn wet_bulb_zero(&self, t2: &[f32], q2: &[f32], psfc: &[f32]) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let zs = self.zi(0, i) + 2.0;
            let tw2 = wet_bulb(f64::from(t2[i]), f64::from(q2[i]), f64::from(psfc[i]));
            if !tw2.is_finite() {
                return f64::NAN;
            }
            if tw2 <= T0 {
                return zs - (T0 - tw2) / STD_LAPSE;
            }
            self.first_crossing(i, zs, tw2, T0, |k| {
                wet_bulb(self.m(M::Tk, k, i), self.m(M::Q, k, i), self.m(M::PFull, k, i))
            })
            .unwrap_or(f64::NAN)
        }))
    }

    /// Height (m above mean sea level) of the 0 C isotherm (level type 4), from the 2 m temperature and the
    /// column: the first upward 0 C crossing, linear in height, starting at 2 m. Where 2 m is at or below 0 C the
    /// isotherm is continued below the ground at the standard-atmosphere lapse rate and floored at mean sea
    /// level (NCEP's archived record carries no negative height).
    pub fn freezing_level(&self, t2: &[f32]) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let zs = self.zi(0, i) + 2.0;
            let t = f64::from(t2[i]);
            if !t.is_finite() {
                return f64::NAN;
            }
            if t <= T0 {
                return (zs - (T0 - t) / STD_LAPSE).max(0.0);
            }
            self.first_crossing(i, zs, t, T0, |k| self.m(M::Tk, k, i)).unwrap_or(f64::NAN)
        }))
    }

    /// Surface visibility (m), from the hydrometeors on the lowest mass level (`qc`, `qr`, `qi`, `qs`, mixing
    /// ratios, level 0 of each) and the convective scheme's precipitation rate at the output time (`conv`,
    /// kg m-2 s-1; absent for a run without a convection scheme). Extinction coefficients (km-1) of
    /// Stoelinga and Warner 1999 from mass concentrations C (g m-3): cloud water 144.7 C^0.88, rain 2.24 C^0.75,
    /// cloud ice 327.8 C, snow 10.36 C^0.7776; convective rain adds the Marshall-Palmer rain water 0.089 R^0.84
    /// g m-3 (R in mm/h); visibility = -ln(0.02) / beta (Koschmieder), at most [`VIS_MAX`].
    pub fn visibility(&self, qc: &[f32], qr: &[f32], qi: &[f32], qs: &[f32], conv: Option<&[f32]>) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let (t, q, p) = (self.m(M::Tk, 0, i), self.m(M::Q, 0, i), self.m(M::PFull, 0, i));
            let rho = p / (RD * t * (1.0 + 0.608 * q.max(0.0)));
            let c = |x: &[f32]| (1000.0 * rho * f64::from(x[i]).max(0.0)).max(0.0);
            let mut cr = c(qr);
            if let Some(cv) = conv {
                let rate = f64::from(cv[i]) * 3600.0;
                if rate.is_finite() && rate > 0.0 {
                    cr += 0.089 * rate.powf(0.84);
                }
            }
            let beta = 144.7 * c(qc).powf(0.88) + 2.24 * cr.powf(0.75) + 327.8 * c(qi) + 10.36 * c(qs).powf(0.7776);
            if !beta.is_finite() {
                return f64::NAN;
            }
            if beta <= 0.0 { VIS_MAX } else { (1000.0 * -(0.02f64.ln()) / beta).min(VIS_MAX) }
        }))
    }

    /// The tropopause pressure of column i (Pa). The lapse rate of each layer between consecutive mass levels
    /// stands at the layer's middle (ln p mean); the tropopause is the lowest layer above 500 hPa whose lapse rate
    /// is 2 K/km or less and whose mean lapse rate to every level within the next 2 km stays so (WMO 1957), placed
    /// where the lapse rate crosses 2 K/km, linear in ln p between that layer's middle and the one below. The
    /// highest mass level when no layer qualifies.
    fn tropopause_p(&self, i: usize) -> f64 {
        let k = self.tropopause_level(i);
        let nz = self.nz;
        if k + 1 >= nz || k == 0 {
            return self.m(M::PFull, k.min(nz - 1), i);
        }
        let lapse = |j: usize| (self.m(M::Tk, j, i) - self.m(M::Tk, j + 1, i)) / (self.m(M::ZMass, j + 1, i) - self.m(M::ZMass, j, i));
        let mid = |j: usize| 0.5 * (self.m(M::PFull, j, i).ln() + self.m(M::PFull, j + 1, i).ln());
        let (gb, ga) = (lapse(k - 1), lapse(k));
        if !(gb > 0.002 && gb > ga) {
            return mid(k).exp();
        }
        let w = (gb - 0.002) / (gb - ga);
        (mid(k - 1) + (mid(k) - mid(k - 1)) * w).exp()
    }

    /// `v` at pressure `px` (linear in ln p between mass levels; missing outside them).
    fn at_pressure(&self, v: Var, px: f64, i: usize) -> f64 {
        for k in 0..self.nz - 1 {
            let (pa, pb) = (self.m(M::PFull, k, i), self.m(M::PFull, k + 1, i));
            if px <= pa && px >= pb {
                let w = (pa / px).ln() / (pa / pb).ln();
                let (a, b) = (self.at_level(v, k, i), self.at_level(v, k + 1, i));
                return a + (b - a) * w;
            }
        }
        f64::NAN
    }

    /// The layer index of the WMO tropopause (see [`Cols::tropopause_p`]).
    fn tropopause_level(&self, i: usize) -> usize {
        let nz = self.nz;
        for k in 0..nz - 1 {
            if self.m(M::PFull, k, i) > 50_000.0 {
                continue;
            }
            let (tk, zk) = (self.m(M::Tk, k, i), self.m(M::ZMass, k, i));
            let lapse = |j: usize| (tk - self.m(M::Tk, j, i)) / (self.m(M::ZMass, j, i) - zk);
            if lapse(k + 1) > 0.002 {
                continue;
            }
            let mut ok = true;
            for j in k + 1..nz {
                if self.m(M::ZMass, j, i) - zk > 2000.0 {
                    break;
                }
                if lapse(j) > 0.002 {
                    ok = false;
                    break;
                }
            }
            if ok {
                return k;
            }
        }
        nz - 1
    }

    /// Tropopause pressure (Pa), temperature (K) or wind component (m/s, the frame's orientation), level type 7.
    pub fn tropopause(&self, v: Var) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let p = self.tropopause_p(i);
            if v == Var::P { p } else { self.at_pressure(v, p, i) }
        }))
    }

    /// Pressure (Pa), height (m) or wind component at the maximum wind level (level type 6): the mass level of
    /// the strongest wind between 500 and 100 hPa.
    pub fn max_wind(&self, v: Var) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let mut best = (f64::NEG_INFINITY, usize::MAX);
            for k in 0..self.nz {
                let p = self.m(M::PFull, k, i);
                if p > 50_000.0 {
                    continue;
                }
                if p < 10_000.0 {
                    break;
                }
                let (u, w) = (self.m(M::U, k, i), self.m(M::V, k, i));
                let s = u * u + w * w;
                if s > best.0 {
                    best = (s, k);
                }
            }
            if best.1 == usize::MAX { f64::NAN } else { self.at_level(v, best.1, i) }
        }))
    }

    /// The boundary-layer height of NAM's planetary boundary layer records (m above ground, level type 220):
    /// the bulk Richardson height ([`Cols::pbl_top`]) above the ground.
    pub fn pbl_height(&self) -> Got {
        self.check()?;
        Ok(self.plane(|i| self.pbl_top(i) - self.zi(0, i)))
    }

    /// The mean wind component in that boundary layer (Var::U / Var::V, level type 220): pressure-thickness
    /// weighted from the ground to the boundary-layer top.
    pub fn pbl_mean_wind(&self, v: Var) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let (u, w) = self.mean_wind_below(i, self.pbl_top(i));
            if v == Var::V { w } else { u }
        }))
    }

    /// Ventilation rate (m2/s) of that boundary layer (level type 220): the boundary-layer height times the
    /// speed of its mean wind (NWS fire-weather ventilation index).
    pub fn ventilation(&self) -> Got {
        self.check()?;
        Ok(self.plane(|i| {
            let top = self.pbl_top(i);
            let (u, w) = self.mean_wind_below(i, top);
            (top - self.zi(0, i)) * (u * u + w * w).sqrt()
        }))
    }

    /// Total condensate (kg/kg) on mass level `k` from the frame's hydrometeor carriers `species` (each
    /// [k][cell]; hiresf TCOND on a hybrid level): the sum of their mixing ratios.
    pub fn total_condensate(&self, species: &[&[f32]], k: usize) -> Got {
        self.check()?;
        if k >= self.nz {
            return Err(format!("the frame has no mass level {}", k + 1));
        }
        if species.is_empty() {
            return Err("the frame carries no hydrometeor mixing ratio".into());
        }
        Ok(self.plane(|i| {
            species.iter().map(|s| f64::from(s[k * self.n + i])).filter(|x| x.is_finite() && *x > 0.0).sum()
        }))
    }

    /// Brightness temperature (K) at the top of the atmosphere from the outgoing longwave flux `olr` (W m-2),
    /// the hiresf BRTMP record: the Stefan-Boltzmann temperature (olr / sigma)^(1/4).
    pub fn brightness_temperature(&self, olr: &[f32]) -> Got {
        if olr.len() < self.n {
            return Err("the outgoing longwave plane is shorter than the grid".into());
        }
        Ok(self.plane(|i| {
            let f = f64::from(olr[i]);
            if f.is_finite() && f > 0.0 { (f / SIGMA).powf(0.25) } else { f64::NAN }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A column of `nz` levels over `n` cells: isothermal-lapse atmosphere (6.5 K/km from 288 K at 0 m),
    /// hydrostatic pressure from 1000 hPa, wind u = 0.002 z, q = 0.005 kg/kg.
    fn column(n: usize, nz: usize, dz: f64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let vol = nz * n;
        let ivol = (nz + 1) * n;
        let mut mass = vec![0.0f32; M::COUNT * vol];
        let mut int = vec![0.0f32; 2 * ivol];
        let t_at = |z: f64| 288.0 - 0.0065 * z;
        let p_at = |z: f64| 100_000.0 * (t_at(z) / 288.0).powf(G / (RD * 0.0065));
        for i in 0..n {
            for k in 0..=nz {
                let z = k as f64 * dz;
                int[k * n + i] = p_at(z) as f32;
                int[ivol + k * n + i] = z as f32;
            }
            for k in 0..nz {
                let z = (k as f64 + 0.5) * dz;
                let set = |m: &mut Vec<f32>, s: M, x: f64| m[(s as usize * nz + k) * n + i] = x as f32;
                let (t, p, q) = (t_at(z), p_at(z), 0.005);
                set(&mut mass, M::Tk, t);
                set(&mut mass, M::PFull, p);
                set(&mut mass, M::Q, q);
                set(&mut mass, M::R, q / (1.0 - q));
                set(&mut mass, M::ZMass, z);
                set(&mut mass, M::U, 0.002 * z);
                set(&mut mass, M::V, 0.0);
                set(&mut mass, M::ThetaV, t * (1.0e5 / p).powf(KAPPA) * (1.0 + 0.608 * q));
            }
        }
        (mass, int, vec![0.0f32; n])
    }

    #[test]
    fn bolton_saturation_and_dewpoint_invert() {
        assert!((es(273.15) - 611.2).abs() < 1e-9);
        for &(t, p) in &[(300.0, 95_000.0), (273.15, 70_000.0), (250.0, 50_000.0)] {
            let q = qsat(t, p);
            assert!((dewpoint(q, p) - t).abs() < 1e-6, "{t} {p}");
            assert!((rh_pct(t, q, p) - 100.0).abs() < 1e-9);
        }
    }

    #[test]
    fn wet_bulb_between_dewpoint_and_temperature() {
        let (t, p) = (295.0, 95_000.0);
        let q = 0.5 * qsat(t, p);
        let tw = wet_bulb(t, q, p);
        assert!(tw < t && tw > dewpoint(q, p), "{tw}");
        // the psychrometric relation holds at the root
        let r = q / (1.0 - q);
        let rs = EPS * es(tw) / (p - es(tw));
        assert!((CP * (t - tw) - LV * (rs - r)).abs() < 1e-3);
        assert!((wet_bulb(t, qsat(t, p), p) - t).abs() < 1e-9, "saturated air: the wet bulb is the temperature");
    }

    #[test]
    fn heights_layers_and_integrals() {
        let (n, nz, dz) = (3, 40, 250.0);
        let (mass, int, terrain) = column(n, nz, dz);
        let c = Cols { n, nz, mass: &mass, int: &int, terrain: &terrain };
        // 80 m above ground lies below the lowest mass level (125 m): the standard lapse rate from there
        let t80 = c.at_agl(Var::T, 80.0).unwrap();
        assert!((f64::from(t80[0]) - (288.0 - 0.0065 * 80.0)).abs() < 1e-3, "{}", t80[0]);
        let u = c.at_msl(Var::U, 1000.0).unwrap();
        assert!((u[1] - 2.0).abs() < 1e-4);
        // layer mean of a linear-in-z temperature over 0-30 hPa lies inside the layer's range
        let tl = c.pdiff_layer(Var::T, 3000.0, 0.0).unwrap();
        assert!(tl[0] < 288.0 && tl[0] > 285.0, "{}", tl[0]);
        // column integral of q: q (p_bottom - p_top) / g
        let q = vec![0.005f32; nz * n];
        let w = c.column_integral(&q, None).unwrap();
        let want = 0.005 * (f64::from(int[0]) - f64::from(int[nz * n])) / G;
        assert!((f64::from(w[0]) - want).abs() < 1e-3 * want);
        // the freezing level of a 288 K, 6.5 K/km atmosphere: 14.85 K / 6.5 K/km
        let t2 = vec![288.0f32; n];
        let fz = c.freezing_level(&t2).unwrap();
        assert!((f64::from(fz[0]) - 14.85 / 0.0065).abs() < 1.0, "{}", fz[0]);
        let cold = vec![268.0f32; n];
        assert_eq!(c.freezing_level(&cold).unwrap()[0], 0.0, "floored at mean sea level");
        // a constant-q column has a sigma-layer RH equal to the mean of its levels' RH, inside 0..100
        let rh = c.sigma_rh(0.33, 1.0).unwrap();
        assert!(rh[0] > 0.0 && rh[0] < 100.0);
        // brightness temperature inverts the Stefan-Boltzmann law
        let bt = c.brightness_temperature(&[(SIGMA * 250f64.powi(4)) as f32; 3]).unwrap();
        assert!((bt[0] - 250.0).abs() < 1e-3);
    }

    #[test]
    fn visibility_clear_and_in_cloud() {
        let (n, nz) = (2, 10);
        let (mass, int, terrain) = column(n, nz, 250.0);
        let c = Cols { n, nz, mass: &mass, int: &int, terrain: &terrain };
        let z = vec![0.0f32; n];
        let mut qc = vec![0.0f32; n];
        qc[1] = 3.0e-4;
        let v = c.visibility(&qc, &z, &z, &z, None).unwrap();
        assert_eq!(f64::from(v[0]), VIS_MAX);
        assert!(v[1] < 200.0 && v[1] > 50.0, "{}", v[1]);
        // convective rain alone lowers the visibility
        let rate = vec![10.0f32 / 3600.0; n];
        let vr = c.visibility(&z, &z, &z, &z, Some(&rate)).unwrap();
        assert!(f64::from(vr[0]) < VIS_MAX);
    }

    #[test]
    fn stable_layer_and_shear_make_a_boundary_layer() {
        let (n, nz) = (1, 40);
        let (mut mass, int, terrain) = column(n, nz, 100.0);
        // a mixed layer to 1 km (constant theta_v), stable above
        for k in 0..nz {
            let z = (k as f64 + 0.5) * 100.0;
            let th = if z < 1000.0 { 300.0 } else { 300.0 + 0.01 * (z - 1000.0) };
            mass[(M::ThetaV as usize * nz + k) * n] = th as f32;
        }
        let c = Cols { n, nz, mass: &mass, int: &int, terrain: &terrain };
        let h = c.pbl_height().unwrap()[0];
        // Ri_b is 0 through the mixed layer and 4.1 at the first stable level (1050 m): the critical value is
        // crossed just above the last mixed level (950 m)
        assert!(h > 950.0 && h < 1050.0, "{h}");
        let vr = c.ventilation().unwrap()[0];
        assert!(vr > 0.0);
    }
}
