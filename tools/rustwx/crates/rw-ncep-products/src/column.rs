//! Column diagnostics from a wrfout's 3-D state, on all cores.
//!
//! The NCEP files carry layer and column fields the WOOF post does not
//! write.  Each is computed here per column from the mass-level state
//! (WRF ARW technical note, NCAR/TN-556): pressure P + PB, dry potential
//! temperature T + 300 K, mixing ratios, winds unstaggered to mass points,
//! heights from (PH + PHB) / g at the w levels.  The methods, by `op`:
//!
//! * `layer_mean` (var, a, b): the mean over the mass levels whose
//!   pressure lies between psfc - a and psfc - b Pa (NCEP's 30 hPa
//!   boundary-layer slabs); the nearest level when none does.
//! * `layer_pwat` (a, b): the water vapour integral q dp / g over that slab.
//! * `column_integral` (var = Q species, comma separated): q dp / g over
//!   the column.
//! * `column_max` (var): the column maximum (CLDFRA x 100 is the maximum
//!   overlap total cloud cover).
//! * `height_agl` / `height_msl` (var, a = metres): linear in height between
//!   the bracketing mass levels (pressure log-linear); missing below the
//!   lowest level for `height_msl` over terrain higher than `a`.
//! * `pbl_mean` (var = u or v): the mean over mass levels below PBLH;
//!   `vrate`: PBLH times the PBL-mean wind speed (ventilation rate).
//! * `echo_top` (a = dBZ): the highest height above sea level where
//!   REFL_10CM reaches a; missing where it never does.
//! * `vil`: 3.44e-6 Z^(4/7) dz from REFL_10CM (Greene and Clark 1972).
//! * `isotherm` (var, a = K): var linear in temperature at the lowest
//!   crossing of a from below (REFD at the 263 K level).
//!
//! * `ptype` (var = rain, snow, icep, frzr or cpofp): the explicit
//!   precipitation type from the lowest mass level's hydrometeors, the
//!   GSD (HRRR/RRFS) way: precipitation is reaching the ground where
//!   QRAIN + QSNOW + QGRAUP there exceeds `a` kg/kg (default 1e-6); the
//!   frozen fraction is (QSNOW + QGRAUP) / that sum; at least one half
//!   frozen is snow (ice pellets where graupel outweighs snow); otherwise
//!   freezing rain where the 2 m temperature is at or below 273.15 K, else
//!   rain.  `cpofp` is 100 x the frozen fraction where it precipitates and
//!   -50 elsewhere (NCEP's convention).  This is not NCEP's four-algorithm
//!   dominant type that HiresW's own post wrote.
//! Variables: t (K), theta, q (specific humidity), rh (% over water),
//! td (K), u, v, omega (Pa s-1), refl (dBZ), and any wrfout 3-D name.

use std::collections::HashMap;

use rayon::prelude::*;

const G: f64 = 9.81;
const RD: f64 = 287.04;
const CP: f64 = 1004.5;

pub struct Column {
    pub n: usize,
    nz: usize,
    p: Vec<f32>,
    z: Vec<f32>,
    hgt: Vec<f32>,
    psfc: Vec<f32>,
    ptop: f64,
    t: Vec<f32>,
    qv: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
    w: Vec<f32>,
    pblh: Vec<f32>,
    extra: std::sync::Mutex<HashMap<String, std::sync::Arc<Vec<f32>>>>,
}

fn read(h: &netcrust::File, name: &str) -> Result<Vec<f64>, String> {
    h.read_f64_first_record_or_all(name).map_err(|e| format!("the history has no {name} ({e})"))
}

fn dims(h: &netcrust::File, name: &str) -> Result<Vec<usize>, String> {
    let v = h.variable(name).ok_or_else(|| format!("the history has no {name}"))?;
    Ok(v.shape().iter().map(|&d| d as usize).collect())
}

impl Column {
    pub fn load(h: &netcrust::File) -> Result<Column, String> {
        let sh = dims(h, "T")?;
        let (nz, ny, nx) = match sh.as_slice() {
            [_, nz, ny, nx] => (*nz, *ny, *nx),
            [nz, ny, nx] => (*nz, *ny, *nx),
            _ => return Err("T is not [Time,] bottom_top x south_north x west_east".into()),
        };
        let n = nx * ny;
        // Every variable on its own worker: one thread reading eleven 3-D
        // fields in turn was most of a CONUS hour's post (26 s at 1 core).
        const NAMES: [&str; 11] = ["P", "PB", "T", "QVAPOR", "PH", "PHB", "U", "V", "W", "HGT", "PSFC"];
        let mut got: Vec<Result<Vec<f64>, String>> = NAMES.par_iter().map(|nm| read(h, nm)).collect();
        let mut take = |i: usize| std::mem::replace(&mut got[i], Ok(Vec::new()));
        let (p, pb, t, qv) = (take(0)?, take(1)?, take(2)?, take(3)?);
        let (ph, phb) = (take(4)?, take(5)?);
        let (u, v, w) = (take(6)?, take(7)?, take(8)?);
        let hgt = take(9)?;
        let psfc = take(10)?;
        let pblh = read(h, "PBLH").unwrap_or_else(|_| vec![f64::NAN; n]);
        let ptop = read(h, "P_TOP").ok().and_then(|x| x.first().copied()).unwrap_or(5000.0);
        if p.len() != nz * n || ph.len() != (nz + 1) * n || u.len() != nz * ny * (nx + 1) || v.len() != nz * (ny + 1) * nx {
            return Err("the history's 3-D shapes are not ARW mass/staggered shapes".into());
        }
        let layers: Vec<_> = (0..nz)
            .into_par_iter()
            .map(|k| {
                let mut pp = vec![0f32; n];
                let mut zz = vec![0f32; n];
                let mut tt = vec![0f32; n];
                let mut qq = vec![0f32; n];
                let mut uu = vec![0f32; n];
                let mut vv = vec![0f32; n];
                let mut ww = vec![0f32; n];
                for j in 0..ny {
                    for i in 0..nx {
                        let c = j * nx + i;
                        let m = k * n + c;
                        let pres = p[m] + pb[m];
                        let th = t[m] + 300.0;
                        pp[c] = pres as f32;
                        tt[c] = (th * (pres / 1.0e5).powf(RD / CP)) as f32;
                        qq[c] = qv[m].max(0.0) as f32;
                        let zl = (ph[k * n + c] + phb[k * n + c]) / G;
                        let zu = (ph[(k + 1) * n + c] + phb[(k + 1) * n + c]) / G;
                        zz[c] = (0.5 * (zl + zu)) as f32;
                        let us = k * ny * (nx + 1) + j * (nx + 1) + i;
                        uu[c] = (0.5 * (u[us] + u[us + 1])) as f32;
                        let vs = k * (ny + 1) * nx + j * nx + i;
                        vv[c] = (0.5 * (v[vs] + v[vs + nx])) as f32;
                        ww[c] = (0.5 * (w[k * n + c] + w[(k + 1) * n + c])) as f32;
                    }
                }
                (pp, zz, tt, qq, uu, vv, ww)
            })
            .collect();
        let mut col = Column {
            n,
            nz,
            p: Vec::with_capacity(nz * n),
            z: Vec::with_capacity(nz * n),
            hgt: hgt.iter().map(|&x| x as f32).collect(),
            psfc: psfc.iter().map(|&x| x as f32).collect(),
            ptop,
            t: Vec::with_capacity(nz * n),
            qv: Vec::with_capacity(nz * n),
            u: Vec::with_capacity(nz * n),
            v: Vec::with_capacity(nz * n),
            w: Vec::with_capacity(nz * n),
            pblh: pblh.iter().map(|&x| x as f32).collect(),
            extra: Default::default(),
        };
        for (pp, zz, tt, qq, uu, vv, ww) in layers {
            col.p.extend(pp);
            col.z.extend(zz);
            col.t.extend(tt);
            col.qv.extend(qq);
            col.u.extend(uu);
            col.v.extend(vv);
            col.w.extend(ww);
        }
        Ok(col)
    }

    /// A 3-D mass-level wrfout variable, read once and kept.
    fn raw(&self, h: &netcrust::File, name: &str) -> Result<std::sync::Arc<Vec<f32>>, String> {
        if let Some(v) = self.extra.lock().unwrap().get(name) {
            return Ok(v.clone());
        }
        let v = read(h, name)?;
        if v.len() != self.nz * self.n {
            return Err(format!("{name} is not a mass-level 3-D field"));
        }
        let a = std::sync::Arc::new(v.into_iter().map(|x| x as f32).collect::<Vec<f32>>());
        self.extra.lock().unwrap().insert(name.to_string(), a.clone());
        Ok(a)
    }

    /// Per-level value of a named variable at (level k, column c).
    fn getter<'s>(&'s self, h: &netcrust::File, var: &str) -> Result<Box<dyn Fn(usize, usize) -> f64 + Sync + 's>, String> {
        let n = self.n;
        Ok(match var {
            "t" => Box::new(move |k, c| self.t[k * n + c] as f64),
            "theta" => Box::new(move |k, c| {
                let m = k * n + c;
                self.t[m] as f64 * (1.0e5 / self.p[m] as f64).powf(RD / CP)
            }),
            "q" => Box::new(move |k, c| {
                let q = self.qv[k * n + c] as f64;
                q / (1.0 + q)
            }),
            "rh" => Box::new(move |k, c| {
                let m = k * n + c;
                let (q, p, t) = (self.qv[m] as f64, self.p[m] as f64, self.t[m] as f64);
                let e = q * p / (0.622 + q);
                (100.0 * e / es(t)).clamp(0.0, 100.0)
            }),
            "td" => Box::new(move |k, c| {
                let m = k * n + c;
                let (q, p) = (self.qv[m] as f64, self.p[m] as f64);
                td((q * p / (0.622 + q)).max(1e-3))
            }),
            "u" => Box::new(move |k, c| self.u[k * n + c] as f64),
            "v" => Box::new(move |k, c| self.v[k * n + c] as f64),
            "omega" => Box::new(move |k, c| {
                let m = k * n + c;
                let tv = self.t[m] as f64 * (1.0 + 0.61 * self.qv[m] as f64);
                -(self.p[m] as f64) / (RD * tv) * G * self.w[m] as f64
            }),
            "refl" => {
                let r = self.raw(h, "REFL_10CM")?;
                Box::new(move |k, c| r[k * n + c] as f64)
            }
            other => {
                let r = self.raw(h, other)?;
                Box::new(move |k, c| r[k * n + c] as f64)
            }
        })
    }

    /// Pressure thickness of mass level k in column c (Pa).
    fn dp(&self, k: usize, c: usize) -> f64 {
        let n = self.n;
        let pk = |kk: usize| self.p[kk * n + c] as f64;
        let below = if k == 0 { self.psfc[c] as f64 } else { 0.5 * (pk(k - 1) + pk(k)) };
        let above = if k + 1 == self.nz { self.ptop } else { 0.5 * (pk(k) + pk(k + 1)) };
        (below - above).max(0.0)
    }

    fn interp_height(&self, f: &(dyn Fn(usize, usize) -> f64 + Sync), c: usize, zt: f64, log_p: bool) -> f64 {
        let n = self.n;
        let z = |k: usize| self.z[k * n + c] as f64;
        if zt < z(0) {
            return f64::NAN;
        }
        for k in 0..self.nz - 1 {
            if z(k) <= zt && zt <= z(k + 1) {
                let w = (zt - z(k)) / (z(k + 1) - z(k)).max(1e-6);
                let (a, b) = (f(k, c), f(k + 1, c));
                return if log_p { (a.ln() * (1.0 - w) + b.ln() * w).exp() } else { a * (1.0 - w) + b * w };
            }
        }
        f64::NAN
    }

    pub fn diagnostic<'a>(&self, h: &netcrust::File, op: &str, var: Option<&'a str>, a: f64, b: f64) -> Result<Vec<f64>, String> {
        let n = self.n;
        let nz = self.nz;
        let need = |v: Option<&'a str>| -> Result<&'a str, String> { v.ok_or_else(|| format!("column op {op} needs var")) };
        match op {
            "layer_mean" => {
                let f = self.getter(h, need(var)?)?;
                Ok((0..n)
                    .into_par_iter()
                    .map(|c| {
                        let ps = self.psfc[c] as f64;
                        let (hi, lo) = (ps - a, ps - b);
                        let (mut s, mut k_in) = (0.0, 0usize);
                        let mut nearest = (f64::INFINITY, 0usize);
                        for k in 0..nz {
                            let p = self.p[k * n + c] as f64;
                            if p <= lo && p >= hi {
                                s += f(k, c);
                                k_in += 1;
                            }
                            let d = (p - 0.5 * (hi + lo)).abs();
                            if d < nearest.0 {
                                nearest = (d, k);
                            }
                        }
                        if k_in > 0 { s / k_in as f64 } else { f(nearest.1, c) }
                    })
                    .collect())
            }
            "layer_pwat" => Ok((0..n)
                .into_par_iter()
                .map(|c| {
                    let ps = self.psfc[c] as f64;
                    let (hi, lo) = (ps - a, ps - b);
                    (0..nz)
                        .filter(|&k| {
                            let p = self.p[k * n + c] as f64;
                            p <= lo && p >= hi
                        })
                        .map(|k| self.qv[k * n + c] as f64 * self.dp(k, c) / G)
                        .sum()
                })
                .collect()),
            "column_integral" => {
                let names: Vec<&str> = need(var)?.split(',').collect();
                let fields: Vec<std::sync::Arc<Vec<f32>>> = names.iter().filter_map(|nm| self.raw(h, nm).ok()).collect();
                if fields.is_empty() {
                    return Err(format!("the history carries none of {}", need(var)?));
                }
                Ok((0..n)
                    .into_par_iter()
                    .map(|c| (0..nz).map(|k| fields.iter().map(|f| (f[k * n + c] as f64).max(0.0)).sum::<f64>() * self.dp(k, c) / G).sum())
                    .collect())
            }
            "column_max" => {
                let f = self.getter(h, need(var)?)?;
                Ok((0..n).into_par_iter().map(|c| (0..nz).map(|k| f(k, c)).fold(f64::NEG_INFINITY, f64::max) * (if b != 0.0 { b } else { 1.0 })).collect())
            }
            "height_agl" | "height_msl" => {
                let v = need(var)?;
                let log_p = v == "p";
                let f: Box<dyn Fn(usize, usize) -> f64 + Sync> =
                    if log_p { Box::new(move |k, c| self.p[k * n + c] as f64) } else { self.getter(h, v)? };
                let msl = op == "height_msl";
                Ok((0..n)
                    .into_par_iter()
                    .map(|c| {
                        let zt = if msl { a } else { self.hgt[c] as f64 + a };
                        self.interp_height(f.as_ref(), c, zt, log_p)
                    })
                    .collect())
            }
            "pbl_mean" => {
                let f = self.getter(h, need(var)?)?;
                Ok((0..n)
                    .into_par_iter()
                    .map(|c| {
                        let top = self.hgt[c] as f64 + (self.pblh[c] as f64).max(1.0);
                        let ks: Vec<usize> = (0..nz).filter(|&k| (self.z[k * n + c] as f64) <= top).collect();
                        if ks.is_empty() { f(0, c) } else { ks.iter().map(|&k| f(k, c)).sum::<f64>() / ks.len() as f64 }
                    })
                    .collect())
            }
            "vrate" => {
                let u = self.diagnostic(h, "pbl_mean", Some("u"), 0.0, 0.0)?;
                let v = self.diagnostic(h, "pbl_mean", Some("v"), 0.0, 0.0)?;
                Ok((0..n).into_par_iter().map(|c| (self.pblh[c] as f64).max(0.0) * (u[c] * u[c] + v[c] * v[c]).sqrt()).collect())
            }
            "echo_top" => {
                let r = self.raw(h, "REFL_10CM")?;
                Ok((0..n)
                    .into_par_iter()
                    .map(|c| {
                        for k in (0..nz).rev() {
                            if r[k * n + c] as f64 >= a {
                                if k + 1 < nz {
                                    let (r0, r1) = (r[k * n + c] as f64, r[(k + 1) * n + c] as f64);
                                    let (z0, z1) = (self.z[k * n + c] as f64, self.z[(k + 1) * n + c] as f64);
                                    let w = ((r0 - a) / (r0 - r1).max(1e-6)).clamp(0.0, 1.0);
                                    return z0 + w * (z1 - z0);
                                }
                                return self.z[k * n + c] as f64;
                            }
                        }
                        f64::NAN
                    })
                    .collect())
            }
            "vil" => {
                let r = self.raw(h, "REFL_10CM")?;
                Ok((0..n)
                    .into_par_iter()
                    .map(|c| {
                        (0..nz)
                            .map(|k| {
                                let zlin = 10f64.powf((r[k * n + c] as f64).min(56.0) / 10.0);
                                let dz = if k + 1 < nz {
                                    0.5 * (self.z[(k + 1) * n + c] - if k > 0 { self.z[(k - 1) * n + c] } else { self.hgt[c] }) as f64
                                } else {
                                    (self.z[k * n + c] - self.z[(k - 1) * n + c]) as f64
                                };
                                if zlin > 1.0 { 3.44e-6 * zlin.powf(4.0 / 7.0) * dz.max(0.0) } else { 0.0 }
                            })
                            .sum()
                    })
                    .collect())
            }
            "isotherm" => {
                let f = self.getter(h, need(var)?)?;
                Ok((0..n)
                    .into_par_iter()
                    .map(|c| {
                        for k in 0..nz - 1 {
                            let (t0, t1) = (self.t[k * n + c] as f64, self.t[(k + 1) * n + c] as f64);
                            if t0 >= a && t1 <= a {
                                let w = ((t0 - a) / (t0 - t1).max(1e-6)).clamp(0.0, 1.0);
                                return f(k, c) * (1.0 - w) + f(k + 1, c) * w;
                            }
                        }
                        f64::NAN
                    })
                    .collect())
            }
            "ptype" => {
                let which = need(var)?;
                let thresh = if a > 0.0 { a } else { 1e-6 };
                let qr = self.raw(h, "QRAIN")?;
                let qs = self.raw(h, "QSNOW")?;
                let qg = self.raw(h, "QGRAUP")?;
                let t2 = read(h, "T2")?;
                if t2.len() != n {
                    return Err("T2 is not a 2-D field of this grid".into());
                }
                let kind = match which {
                    "rain" => 0,
                    "snow" => 1,
                    "icep" => 2,
                    "frzr" => 3,
                    "cpofp" => 4,
                    o => return Err(format!("ptype var {o} is not rain, snow, icep, frzr or cpofp")),
                };
                Ok((0..n)
                    .into_par_iter()
                    .map(|c| {
                        let (r, sn, g) = ((qr[c] as f64).max(0.0), (qs[c] as f64).max(0.0), (qg[c] as f64).max(0.0));
                        let all = r + sn + g;
                        if !(all > thresh) {
                            return if kind == 4 { -50.0 } else { 0.0 };
                        }
                        let ff = (sn + g) / all;
                        if kind == 4 {
                            return 100.0 * ff;
                        }
                        let cat = if ff >= 0.5 {
                            if g > sn { 2 } else { 1 }
                        } else if t2[c] <= 273.15 {
                            3
                        } else {
                            0
                        };
                        if cat == kind { 1.0 } else { 0.0 }
                    })
                    .collect())
            }
            other => Err(format!("column op {other} is not one of layer_mean, layer_pwat, column_integral, column_max, height_agl, height_msl, pbl_mean, vrate, echo_top, vil, isotherm, ptype")),
        }
    }
}

/// Saturation vapour pressure over water (Pa), Bolton (1980) eq. 10.
fn es(t: f64) -> f64 {
    611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp()
}

/// Dewpoint (K) of vapour pressure e (Pa), the inverse of [`es`].
fn td(e: f64) -> f64 {
    let l = (e / 611.2).ln();
    273.15 + 243.5 * l / (17.67 - l)
}
