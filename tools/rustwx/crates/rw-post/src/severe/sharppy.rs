//
// The parcel of the maps and the soundings, for the files (CPU reference, f64).
//
// The breakage this prevents: at 40.65N 93.23W on 28 Jul 2026 06Z one column's mixed-layer CAPE read 556 J/kg on the
// map, 487 on the sounding and 371 in the GRIB2 file, and its CIN -17, -51 and -54.  Each lifted its own parcel.
//
// This is SHARPpy's parcel (BSD-3-Clause, NOTICE), operation for operation as the maps lift it (wrf-core
// `met::thermo::sharppy`) and the soundings (sharprs `params::cape`): the parcel rises dry to its LCL, its negative
// area counted every hPa, then moist (Wobus) from level to level; each layer adds g (Tv,p - Tv,e) / Tv,e dz by the
// trapezoid rule in height; CAPE and CIN are those of the dominant positive layer (the most positive area; CIN the
// negative area from the start to its LFC), with SHARPpy's 5 hPa LFC and EL searches.
//
// The CUDA kernel in kernels/severe_c.cu carries the same functions, statement for statement.  The column is read
// through `Walk`, which holds two points at a time, so a thread needs no memory per level.

use super::parcel::Column;
use crate::math as m;

const ZEROCNK: f64 = 273.15;
const ROCP: f64 = 0.28571426;
const G: f64 = 9.80665;
const EPSILON: f64 = 0.62197;
const LN10: f64 = 2.302585092994046;
const LOG10E: f64 = 0.4342944819032518;

#[inline]
fn theta(p: f64, t: f64, p2: f64) -> f64 {
    (t + ZEROCNK) * m::pow(p2 / p, ROCP) - ZEROCNK
}

#[inline]
fn sq(x: f64) -> f64 {
    x * x
}

#[inline]
fn vappres(t: f64) -> f64 {
    let pol = t * (1.1112018e-17 + t * (-3.0994571e-20));
    let pol = t * (2.1874425e-13 + t * (-1.789232e-15 + pol));
    let pol = t * (4.3884180e-09 + t * (-2.988388e-11 + pol));
    let pol = t * (7.8736169e-05 + t * (-6.111796e-07 + pol));
    let pol = 0.99999683 + t * (-9.082695e-03 + pol);
    6.1078 / sq(sq(sq(pol)))
}

#[inline]
fn mixratio(p: f64, t: f64) -> f64 {
    let x = 0.02 * (t - 12.5 + 7500.0 / p);
    let wfw = 1.0 + 0.0000045 * p + 0.0014 * x * x;
    let fwesw = wfw * vappres(t);
    621.97 * (fwesw / (p - fwesw))
}

fn temp_at_mixrat(w: f64, p: f64) -> f64 {
    let x = LOG10E * m::ln(w * p / (622.0 + w));
    (m::exp(LN10 * (0.0498646455 * x + 2.4082965)) - 7.07475 + 38.9114 * sq(m::exp(LN10 * (0.0915 * x)) - 1.2035)) - ZEROCNK
}

#[inline]
fn virtemp(p: f64, t: f64, td: f64) -> f64 {
    let tk = t + ZEROCNK;
    let w = 0.001 * mixratio(p, td);
    if !(w >= 0.0) {
        return t;
    }
    (tk * (1.0 + w / EPSILON) / (1.0 + w)) - ZEROCNK
}

fn wobf(t: f64) -> f64 {
    let t = t - 20.0;
    if t <= 0.0 {
        let npol = 1.0
            + t * (-8.841660499999999e-3
                + t * (1.4714143e-4 + t * (-9.671989000000001e-7 + t * (-3.2607217e-8 + t * (-3.8598073e-10)))));
        15.13 / sq(sq(npol))
    } else {
        let ppol = t
            * (4.9618922e-07
                + t * (-6.1059365e-09 + t * (3.9401551e-11 + t * (-1.2588129e-13 + t * 1.6688280e-16))));
        let ppol = 1.0 + t * (3.6182989e-03 + t * (-1.3603273e-05 + ppol));
        29.93 / sq(sq(ppol)) + 0.96 * t - 14.8
    }
}

fn satlift(p: f64, thetam: f64) -> f64 {
    let off = p - 1000.0;
    if off <= 0.001 && off >= -0.001 {
        return thetam;
    }
    let pwrp = m::pow(p / 1000.0, ROCP);
    let mut t1 = (thetam + ZEROCNK) * pwrp - ZEROCNK;
    let mut e1 = wobf(t1) - wobf(thetam);
    let mut rate = 1.0;
    let mut eor = 999.0;
    let mut iters = 0;
    while (eor > 0.1 || eor < -0.1) && iters < 100 {
        let t2 = t1 - e1 * rate;
        let e2_base = (t2 + ZEROCNK) / pwrp - ZEROCNK;
        let e2 = e2_base + wobf(t2) - wobf(e2_base) - thetam;
        eor = e2 * rate;
        rate = (t2 - t1) / (e2 - e1);
        if !(rate - rate == 0.0) {
            break;
        }
        t1 = t2;
        e1 = e2;
        iters += 1;
    }
    t1 - eor
}

/// Temperature at `p2` of a saturated parcel now at (`p`, `t`).
fn wetlift(p: f64, t: f64, p2: f64) -> f64 {
    let thta = theta(p, t, 1000.0);
    satlift(p2, thta - wobf(thta) + wobf(t))
}

/// (pressure, temperature) of the LCL.
fn drylift(p: f64, t: f64, td: f64) -> (f64, f64) {
    let s = t - td;
    let dlt = s * (1.2185 + 0.001278 * t + s * (-0.00219 + 1.173e-5 * s - 0.0000052 * t));
    let t2 = t - dlt;
    let ratio = (theta(p, t, 1000.0) + ZEROCNK) / (t2 + ZEROCNK);
    (1000.0 / m::pow(ratio, 1.0 / ROCP), t2)
}

/// Dewpoint (C) of a mixing ratio (kg/kg) at p (hPa), Bolton's inverse, as the maps and soundings read it.
#[inline]
fn dewpoint(r: f64, p: f64) -> f64 {
    let q = if r > 1e-10 { r } else { 1e-10 };
    let u = q * p / (0.622 + q) / 6.112;
    let l = m::ln(if u > 1e-10 { u } else { 1e-10 });
    243.5 * l / (17.67 - l)
}

/// The dewpoint (C) at p (hPa) of a parcel of mixing ratio `r` (kg/kg) and temperature `t` (C), never above it.
#[inline]
pub fn parcel_dewpoint(r: f64, p: f64, t: f64) -> f64 {
    let td = dewpoint(r, p);
    if td < t { td } else { t }
}

/// One point of the sounding: hPa, ln p, m above ground, C, C, C (virtual).
#[derive(Clone, Copy, Debug)]
struct Point {
    p: f64,
    lnp: f64,
    h: f64,
    t: f64,
    td: f64,
    tv: f64,
}

/// A column as the soundings take it: point 0 is the ground (2 m values at the surface pressure), then every mass
/// level above it.
pub struct Sounding<'a> {
    col: &'a Column,
    /// Mass level of point 1; levels within 0.1 hPa or 1 m of the ground are the ground.
    first: usize,
    /// Number of points.
    pub n: usize,
    /// Ground and top pressure (hPa).
    pub pg: f64,
    ptop: f64,
}

impl<'a> Sounding<'a> {
    pub fn new(col: &'a Column) -> Self {
        let nz = col.p.len();
        let pg = col.psfc / 100.0;
        let mut first = 0;
        while first < nz && (col.p[first] / 100.0 >= pg - 0.1 || 0.5 * (col.z_int[first] + col.z_int[first + 1]) - col.zsfc <= 1.0) {
            first += 1;
        }
        let ptop = if nz > first { col.p[nz - 1] / 100.0 } else { pg };
        Sounding { col, first, n: nz - first + 1, pg, ptop }
    }

    fn point(&self, i: usize) -> Point {
        let c = self.col;
        let (p, t, r, h) = if i == 0 {
            (self.pg, c.t2 - 273.15, c.q2, 0.0)
        } else {
            let k = self.first + i - 1;
            (c.p[k] / 100.0, c.tk[k] - 273.15, c.r[k], 0.5 * (c.z_int[k] + c.z_int[k + 1]) - c.zsfc)
        };
        let td = parcel_dewpoint(r, p, t);
        Point { p, lnp: m::ln(p), h, t, td, tv: virtemp(p, t, td) }
    }

    fn walk(&self) -> Walk {
        Walk { i: 0, a: self.point(0), b: self.point(1) }
    }

    /// The surface parcel (hPa, C, C): the 2 m air at the ground.
    pub fn ground(&self) -> (f64, f64, f64) {
        let a = self.point(0);
        (a.p, a.t, a.td)
    }

    /// The mixed-layer parcel (hPa, C, C): potential temperature and mixing ratio averaged by mass (trapezoids in
    /// pressure) over the lowest 100 hPa, brought to the ground.
    pub fn mixed_layer(&self) -> (f64, f64, f64) {
        let depth = 100.0;
        let top_p = self.pg - depth;
        let mut w = self.walk();
        let (mut p0, mut th0, mut w0) = (w.a.p, theta(w.a.p, w.a.t, 1000.0), mixratio(w.a.p, w.a.td));
        let (mut sth, mut sw) = (0.0, 0.0);
        let mut i = 1;
        loop {
            let q = if i < self.n { self.point(i) } else { w.a };
            let top = i >= self.n || q.p <= top_p;
            let (p1, t1, td1) = if top { (top_p, self.at(&mut w, top_p, T), self.at(&mut w, top_p, TD)) } else { (q.p, q.t, q.td) };
            let th1 = theta(p1, t1, 1000.0);
            let w1 = mixratio(p1, td1);
            sth += 0.5 * (th0 + th1) * (p0 - p1);
            sw += 0.5 * (w0 + w1) * (p0 - p1);
            if top {
                break;
            }
            (p0, th0, w0) = (p1, th1, w1);
            i += 1;
        }
        let t = (sth / depth + ZEROCNK) * m::pow(self.pg / 1000.0, ROCP) - ZEROCNK;
        (self.pg, t, temp_at_mixrat(sw / depth, self.pg))
    }

    /// The most unstable parcel of the lowest 300 hPa (hPa, C, C): every hPa, the one whose parcel lifted to its LCL
    /// and brought moist to 1000 hPa is warmest.
    pub fn most_unstable(&self) -> (f64, f64, f64) {
        let mut w = self.walk();
        let mut best = (self.pg, w.a.t, w.a.td);
        let mut best_val = -1.0e30;
        let ptop = self.pg - 300.0;
        let mut p = self.pg;
        while p >= ptop {
            let t = self.at(&mut w, p, T);
            let td = self.at(&mut w, p, TD);
            let (p2, t2) = drylift(p, t, td);
            let mt = wetlift(p2, t2, 1000.0);
            if mt > best_val {
                best_val = mt;
                best = (p, t, td);
            }
            p -= 1.0;
        }
        best
    }

    /// Value of one field at pressure p, linear in ln p; missing outside the column.
    fn at(&self, w: &mut Walk, p: f64, field: usize) -> f64 {
        if !(p <= self.pg && p >= self.ptop) {
            return f64::NAN;
        }
        if w.a.p < p {
            *w = self.walk();
        }
        while w.i + 2 < self.n && w.b.p > p {
            w.i += 1;
            w.a = w.b;
            w.b = self.point(w.i + 1);
        }
        let (f0, f1) = match field {
            H => (w.a.h, w.b.h),
            T => (w.a.t, w.b.t),
            TD => (w.a.td, w.b.td),
            _ => (w.a.tv, w.b.tv),
        };
        f0 + (f1 - f0) * ((m::ln(p) - w.a.lnp) / (w.b.lnp - w.a.lnp))
    }

    /// CAPE and CIN (J/kg) of the parcel (hPa, C, C) lifted through the column.  No LFC: CAPE 0, CIN missing.
    pub fn lift(&self, start: (f64, f64, f64)) -> (f64, f64) {
        let (pres, tmpc, dwpc) = start;
        let none = (0.0, f64::NAN);
        if self.n < 2 || !(pres - pres == 0.0 && tmpc - tmpc == 0.0 && dwpc - dwpc == 0.0) {
            return none;
        }
        let dwpc = if dwpc < tmpc { dwpc } else { tmpc };
        let (lcl_p, lcl_t) = drylift(pres, tmpc, dwpc);
        if !(lcl_p - lcl_p == 0.0) {
            return none;
        }
        let mut w = self.walk();
        let (mut totp, mut neg) = (0.0, 0.0);

        // Below the LCL: the negative area every hPa.
        let theta_parcel = theta(lcl_p, lcl_t, 1000.0);
        let blmr = mixratio(pres, dwpc);
        let mut p = if self.pg > pres { pres } else { self.pg };
        let (mut prev_d, mut prev_h) = (f64::NAN, f64::NAN);
        while p >= lcl_p - 1.0 {
            let h = self.at(&mut w, p, H);
            let env_theta = theta(p, self.at(&mut w, p, T), 1000.0);
            let tv_env = virtemp(p, env_theta, self.at(&mut w, p, TD));
            let d = (virtemp(p, theta_parcel, temp_at_mixrat(blmr, p)) - tv_env) / (tv_env + ZEROCNK);
            let area = G * (prev_d + d) / 2.0 * (h - prev_h);
            if area < 0.0 {
                neg += area;
            }
            prev_d = d;
            prev_h = h;
            p -= 1.0;
        }

        // Above it: from the LCL to the next level, then level to level.
        let mut pbot = if self.pg > pres { pres } else { self.pg };
        if pbot > lcl_p {
            pbot = lcl_p;
        }
        if pbot < self.ptop {
            return none;
        }
        let lclpres = if lcl_p < self.pg { lcl_p } else { self.pg };
        let mut pe1 = pbot;
        let mut h1 = self.at(&mut w, pe1, H);
        let mut te1 = self.at(&mut w, pe1, TV);
        let mut tp1 = wetlift(lcl_p, lcl_t, pe1);
        let mut area = 0.0;
        let (mut open, mut open_lfc, mut open_totp, mut open_neg) = (false, 0.0, 0.0, 0.0);
        let mut lfcpres = f64::NAN;
        let (mut have, mut cape, mut cin) = (false, 0.0, f64::NAN);
        for i in 1..self.n {
            let q = self.point(i);
            if q.p >= pbot {
                continue;
            }
            let tp2 = wetlift(pe1, tp1, q.p);
            let d1 = (virtemp(pe1, tp1, tp1) - te1) / (te1 + ZEROCNK);
            let d2 = (virtemp(q.p, tp2, tp2) - q.tv) / (q.tv + ZEROCNK);
            let last = area;
            area = G * (d1 + d2) / 2.0 * (q.h - h1);
            if area > 0.0 {
                totp += area;
            }
            if area < 0.0 {
                neg += area;
            }
            let pelast = pe1;
            pe1 = q.p;
            te1 = q.tv;
            tp1 = tp2;
            h1 = q.h;

            // A layer opens: its LFC, in 5 hPa steps from the last level.
            if area >= 0.0 && last <= 0.0 {
                let mut found = false;
                let mut pe3 = pelast;
                while pe3 > 0.0 {
                    let wl = wetlift(pe1, tp1, pe3);
                    if self.at(&mut w, pe3, TV) < virtemp(pe3, wl, wl) {
                        lfcpres = pe3;
                        found = true;
                        break;
                    }
                    pe3 -= 5.0;
                }
                if lfcpres >= lclpres {
                    lfcpres = lclpres;
                }
                if found && !open {
                    open = true;
                    open_lfc = lfcpres;
                    open_totp = totp - if area > 0.0 { area } else { 0.0 };
                    open_neg = neg - if area < 0.0 { area } else { 0.0 };
                }
            }

            // A layer ends: its EL, the same way.
            if area <= 0.0 && last >= 0.0 {
                let mut pe3 = pelast;
                loop {
                    let wl = wetlift(pe1, tp1, pe3);
                    if self.at(&mut w, pe3, TV) >= virtemp(pe3, wl, wl) {
                        break;
                    }
                    pe3 -= 5.0;
                    if pe3 <= 0.0 {
                        break;
                    }
                }
                if open {
                    open = false;
                    let held = totp - open_totp;
                    if pe3 < open_lfc && held > 0.0 && (!have || held > cape) {
                        (have, cape, cin) = (true, held, open_neg);
                    }
                }
            }
        }
        // Still buoyant at the top: the layer ends there.
        if open {
            let held = totp - open_totp;
            if self.ptop < open_lfc && held > 0.0 && (!have || held > cape) {
                (cape, cin) = (held, open_neg);
            }
        }
        (cape, cin)
    }
}

const H: usize = 0;
const T: usize = 1;
const TD: usize = 2;
const TV: usize = 3;

/// Two neighbouring points, moved up the column as pressures are asked for.
#[derive(Clone, Copy, Debug)]
struct Walk {
    i: usize,
    a: Point,
    b: Point,
}

/// A test column set against its own surface parcel: at each level the environment's temperature is the parcel's
/// virtual temperature plus `d(p in hPa)` K in dry air, so d > 0 is a parcel colder than its surroundings.
#[cfg(test)]
pub fn environment_against_parcel(d: impl Fn(f64) -> f64) -> Column {
    let (pg, t, r) = (1000.0, 25.0, 0.017);
    let td = parcel_dewpoint(r, pg, t);
    let (lcl_p, lcl_t) = drylift(pg, t, td);
    let mut col = Column { psfc: 100.0 * pg, p2: 100.0 * pg, t2: t + 273.15, q2: r, ..Default::default() };
    let mut p = pg - 10.0;
    while p > 100.0 {
        let tv = if p >= lcl_p {
            virtemp(p, theta(pg, t, p), temp_at_mixrat(mixratio(pg, td), p))
        } else {
            let tm = wetlift(lcl_p, lcl_t, p);
            virtemp(p, tm, tm)
        };
        col.p.push(100.0 * p);
        col.tk.push(tv + d(p) + 273.15);
        col.r.push(0.0);
        p -= 10.0;
    }
    heights(&mut col);
    col
}

/// Hydrostatic interfaces around a test column's mass levels.
#[cfg(test)]
pub fn heights(col: &mut Column) {
    let nz = col.p.len();
    let (mut z, mut p, mut mass) = (0.0, col.psfc, vec![]);
    for k in 0..nz {
        z += 287.0 * col.tk[k] / G * (p / col.p[k]).ln();
        p = col.p[k];
        mass.push(z);
    }
    // Interfaces whose midpoints are the mass heights.
    (col.p_int, col.z_int) = (vec![col.psfc], vec![0.0]);
    for k in 0..nz {
        col.z_int.push(2.0 * mass[k] - col.z_int[k]);
        let above = if k + 1 < nz { col.p[k + 1] } else { col.p[k] * 0.9 };
        col.p_int.push(0.5 * (col.p[k] + above));
    }
}
