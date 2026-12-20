//! The four instability planes of the surface section (sbcape_jkg, sbcin_jkg, mlcape_jkg, mucape_jkg) in one pass
//! over the columns: the numbers the workspace's wrf-core (vendor/crates-io/wrf-core) gives through `getvar` for
//! sbcape, sbcin, mlcape and mucape (`met::composite::compute_cape_cin`, then `met::thermo::cape_cin_lfc_el_core` with
//! the surface, 100 hPa mixed-layer and 300 hPa most-unstable parcels and no top: the CAPE and CIN of the parcel's
//! dominant positive layer), value for value.
//!
//! Every floating-point operation that decides a stored value is the one wrf-core makes, in its order, on the same
//! numbers, through wrf-core's own functions where they are called whole (dewpoint_from_q, wobf, virtual_temp,
//! mixratio, drylift, interp_linear, the two parcel selectors, get_env_at_pres on a column that is not ordered). What
//! is not repeated is work whose result no stored plane reads, or that gives a value already in hand:
//! - each column's environment (hPa, dewpoint, the surface level, the dewpoint clamp) is built once for the three
//!   parcels instead of once per parcel, and its level logarithms and virtual temperatures once per level instead of
//!   once per use;
//! - the environment at a sub-step pressure is found by a cursor that moves up the column instead of a scan from the
//!   ground; on a column whose pressure never rises with height it is the same layer (see [`Column::env_at`]), and
//!   any other column takes wrf-core's scan itself;
//! - satlift's wobf(thetam), constant along one parcel's ascent, is taken once per parcel, and the ascent's satlift
//!   calls run four at a time in lockstep ([`satlift_many`]: each value the scalar one);
//! - a crossing's buoyancy one level down is the one pass 1 computed a step earlier (wrf-core computes it again), and
//!   the LCL, LFC and EL heights, which feed only outputs the column file does not store, are not computed;
//! - a most-unstable parcel that is the surface parcel (the same three numbers, bit for bit) takes the surface
//!   parcel's CAPE instead of lifting the same parcel twice.
//!
//! THE BREAKAGE THIS PREVENTS: the column store of a 12 km CONUS frame spent about 3.5 s of its 10 s (24 threads)
//! and 45 s of its 71 s (one thread) in wrf-core's four CAPE calls (woof-nam 0.3.3's measurement, 15 Dec 2026), and
//! every engine that stores columns (ArWen, hex, woof-nam) pays it on every frame.
//! `tests::fused_planes_are_wrf_cores` holds all four planes to wrf-core's bit for bit on columns that take every
//! branch; `tests::real_frame_planes_are_wrf_cores` does the same on a real history frame (RW_COLUMNS_WRFOUT).
use rayon::prelude::*;
use wrf_core::met::composite::dewpoint_from_q;
use wrf_core::met::thermo::{self as th, RD, ROCP, ZEROCNK};

/// The four planes, one value per grid column (J/kg).
pub struct Instability {
    pub sbcape: Vec<f64>,
    pub sbcin: Vec<f64>,
    pub mlcape: Vec<f64>,
    pub mucape: Vec<f64>,
}

/// Columns one task takes (each column is tens of microseconds, so a task is a few milliseconds).
const COLUMNS_PER_TASK: usize = 128;

/// The planes of every column, on the caller's rayon pool. Inputs as wrf-core's `compute_cape_fields` reads them:
/// pressure (Pa), temperature (C) and water vapour mixing ratio (kg/kg), [nz][ny][nx]; surface pressure (Pa), 2 m
/// temperature (K) and 2 m mixing ratio (kg/kg), [ny][nx].
#[allow(clippy::too_many_arguments)]
pub fn planes(
    p_pa: &[f64],
    t_c: &[f64],
    qv: &[f64],
    h_agl: &[f64],
    psfc: &[f64],
    t2: &[f64],
    q2: &[f64],
    nxy: usize,
    nz: usize,
) -> Result<Instability, String> {
    for (name, len, want) in [
        ("pressure", p_pa.len(), nz * nxy),
        ("height above ground", h_agl.len(), nz * nxy),
        ("temperature", t_c.len(), nz * nxy),
        ("QVAPOR", qv.len(), nz * nxy),
        ("PSFC", psfc.len(), nxy),
        ("T2", t2.len(), nxy),
        ("Q2", q2.len(), nxy),
    ] {
        if len != want {
            return Err(format!("instability: {name} holds {len} values, expected {want}"));
        }
    }
    let mut out = vec![[0.0f64; 4]; nxy];
    out.par_chunks_mut(COLUMNS_PER_TASK).enumerate().for_each(|(c, chunk)| {
        let mut col = Column::with_levels(nz);
        let mut s = Scratch::default();
        for (r, o) in chunk.iter_mut().enumerate() {
            let ij = c * COLUMNS_PER_TASK + r;
            col.load(p_pa, t_c, qv, h_agl, psfc[ij], t2[ij], q2[ij], nxy, nz, ij);
            *o = col.planes(&mut s);
        }
    });
    let take = |k: usize| -> Vec<f64> { out.par_iter().with_min_len(crate::CELLS_PER_TASK).map(|v| v[k]).collect() };
    Ok(Instability { sbcape: take(0), sbcin: take(1), mlcape: take(2), mucape: take(3) })
}

/// One task's reusable buffers for one ascent.
#[derive(Default)]
struct Scratch {
    /// Parcel temperatures (C) of a run of pressures.
    t_parc: Vec<f64>,
    /// The moist sub-steps: their (p1, p2) and midpoints.
    p12: Vec<(f64, f64)>,
    p_mid: Vec<f64>,
    /// The positive layers bottom up, (LFC pressure, EL pressure), and each one's CAPE and CIN.
    layers: Vec<(f64, f64)>,
    layer_cape: Vec<f64>,
    layer_cin: Vec<f64>,
}

/// One column as `cape_cin_lfc_el_core` sees it after its unit step: the surface level first, then the model levels,
/// pressure (hPa) falling, dewpoint clamped to the temperature.
struct Column {
    /// `compute_cape_cin`'s column before the core prepends the surface (hPa, C, C).
    cp: Vec<f64>,
    ct: Vec<f64>,
    ctd: Vec<f64>,
    ch: Vec<f64>,
    p: Vec<f64>,
    t: Vec<f64>,
    td: Vec<f64>,
    /// Height above ground (m), 0 at the surface level: only for whether the surface parcel has an LFC height.
    h: Vec<f64>,
    /// ln(p) of each level: `get_env_at_pres`'s log_p1 and log_p2.
    lnp: Vec<f64>,
    /// virtual_temp(t, p, td) of each level: pass 1's environment.
    tv: Vec<f64>,
    /// Pressure never rises going up (no NaN): the cursor finds `get_env_at_pres`'s layer.
    ordered: bool,
}

impl Column {
    fn with_levels(nz: usize) -> Column {
        let v = || Vec::with_capacity(nz + 1);
        Column { cp: v(), ct: v(), ctd: v(), ch: v(), p: v(), t: v(), td: v(), h: v(), lnp: v(), tv: v(), ordered: true }
    }

    /// `compute_cape_cin`'s column extraction and the core's unit standardisation and surface prepend, in their order
    /// and arithmetic.
    #[allow(clippy::too_many_arguments)]
    fn load(&mut self, p_pa: &[f64], t_c: &[f64], qv: &[f64], h_agl: &[f64], psfc: f64, t2: f64, q2: f64, nxy: usize, nz: usize, ij: usize) {
        let Column { cp, ct, ctd, ch, p, t, td, h, lnp, tv, .. } = self;
        for v in [&mut *cp, &mut *ct, &mut *ctd, &mut *ch, &mut *p, &mut *t, &mut *td, &mut *h, &mut *lnp, &mut *tv] {
            v.clear();
        }
        // compute_cape_cin: hPa, the dewpoint from q at that pressure; surface first.
        for k in 0..nz {
            let idx = k * nxy + ij;
            let ph = p_pa[idx] / 100.0;
            cp.push(ph);
            ct.push(t_c[idx]);
            ctd.push(dewpoint_from_q(qv[idx], ph));
            ch.push(h_agl[idx]);
        }
        if cp.len() > 1 && cp[0] < cp[cp.len() - 1] {
            cp.reverse();
            ct.reverse();
            ctd.reverse();
            ch.reverse();
        }
        let psfc_hpa = psfc / 100.0;
        let t2m_c = t2 - ZEROCNK;
        let td2m_c = dewpoint_from_q(q2, psfc_hpa);
        // The core: the unit guesses, the 2 m dewpoint clamp, the surface level prepended.
        let pressure_in_pa = psfc_hpa > 2000.0;
        let temperature_in_k = t2m_c > 150.0;
        let psfc_val = if pressure_in_pa { psfc_hpa / 100.0 } else { psfc_hpa };
        let t2m_val = if temperature_in_k { t2m_c - ZEROCNK } else { t2m_c };
        let mut td2m_val = if temperature_in_k { td2m_c - ZEROCNK } else { td2m_c };
        if td2m_val > t2m_val {
            td2m_val = t2m_val;
        }
        p.push(psfc_val);
        t.push(t2m_val);
        td.push(td2m_val);
        h.push(0.0);
        for i in 0..cp.len() {
            let pressure = if pressure_in_pa { cp[i] / 100.0 } else { cp[i] };
            let temperature = if temperature_in_k { ct[i] - ZEROCNK } else { ct[i] };
            let dewpoint = if temperature_in_k { ctd[i] - ZEROCNK } else { ctd[i] };
            p.push(pressure);
            t.push(temperature);
            td.push(if dewpoint <= temperature { dewpoint } else { temperature });
            h.push(ch[i]);
        }
        let mut ordered = true;
        for i in 0..p.len() {
            lnp.push(p[i].ln());
            tv.push(th::virtual_temp(t[i], p[i], td[i]));
            if i + 1 < p.len() && !(p[i] >= p[i + 1]) {
                ordered = false;
            }
        }
        self.ordered = ordered;
    }

    /// [sbcape, sbcin, mlcape, mucape] of this column.
    fn planes(&self, s: &mut Scratch) -> [f64; 4] {
        let sb = (self.p[0], self.t[0], self.td[0]);
        let (sbcape, cin, lfc_p) = self.lift(sb, s);
        // getvar("sbcin") is NaN where the parcel has no LFC height (wrf-core diag::cape::cin_plane): none found, or
        // get_height_at_pres giving NaN at the dominant layer's LFC (lfc_p is NaN when there is no positive layer).
        let sbcin = if th::get_height_at_pres(lfc_p, &self.p, &self.h).is_nan() { f64::NAN } else { cin };
        let ml = th::get_mixed_layer_parcel(&self.p, &self.t, &self.td, 100.0);
        let (mlcape, _, _) = self.lift(ml, s);
        let mu = th::get_most_unstable_parcel(&self.p, &self.t, &self.td, 300.0);
        let same = |a: (f64, f64, f64), b: (f64, f64, f64)| {
            a.0.to_bits() == b.0.to_bits() && a.1.to_bits() == b.1.to_bits() && a.2.to_bits() == b.2.to_bits()
        };
        let mucape = if same(mu, sb) { sbcape } else { self.lift(mu, s).0 };
        [sbcape, sbcin, mlcape, mucape]
    }

    /// `get_env_at_pres(x, p, t, td)`: the first layer i with p[i] >= x >= p[i + 1], interpolated in ln p; the top
    /// level's values when there is none. On an ordered column (p[i] >= p[i + 1] everywhere, no NaN) that layer is the
    /// smallest i with p[i + 1] <= x, provided p[i] >= x: every lower layer fails x >= p[j + 1], and for i > 0,
    /// p[i] > x because layer i - 1 failed. `cursor` holds a layer every lower layer of which failed for an earlier x;
    /// it is kept when p[cursor] > x (then all of them fail for this x too) and otherwise restarts at the ground.
    fn env_at(&self, x: f64, cursor: &mut usize) -> (f64, f64) {
        if !self.ordered {
            return th::get_env_at_pres(x, &self.p, &self.t, &self.td);
        }
        let (p, n) = (&self.p, self.p.len());
        let mut i = *cursor;
        if i > 0 && !(p[i] > x) {
            i = 0;
        }
        while i + 1 < n && !(p[i + 1] <= x) {
            i += 1;
        }
        *cursor = i;
        if i + 1 >= n || !(p[i] >= x) {
            return (self.t[n - 1], self.td[n - 1]);
        }
        let log_p = x.ln();
        let (log_p1, log_p2) = (self.lnp[i], self.lnp[i + 1]);
        (
            th::interp_linear(log_p, log_p1, log_p2, self.t[i], self.t[i + 1]),
            th::interp_linear(log_p, log_p1, log_p2, self.td[i], self.td[i + 1]),
        )
    }

    /// `cape_cin_lfc_el_core`'s CAPE and CIN of the parcel (p_start, t_start, td_start), top_m None: the LCL; pass 1's
    /// positive layers (LFC and EL of each); the dry CIN to the LCL and the moist integration to the topmost EL, each
    /// positive sub-step credited to the layer whose LFC is the highest at or below it and each layer's CIN the negative
    /// area from the start to its LFC; then the layer with the most CAPE: its CAPE, its CIN and its LFC pressure (NaN
    /// when the parcel has no positive layer, which returns 0 CAPE and 0 CIN).
    fn lift(&self, (p_start, t_start, td_start): (f64, f64, f64), s: &mut Scratch) -> (f64, f64, f64) {
        let p = &self.p;
        let n = p.len();
        let (p_lcl, t_lcl) = th::drylift(p_start, t_start, td_start);
        let theta_start_k = (t_lcl + ZEROCNK) * ((1000.0 / p_lcl).powf(ROCP));
        let theta_start_c = theta_start_k - ZEROCNK;
        let thetam = theta_start_c - th::wobf(theta_start_c) + th::wobf(t_lcl);
        let wobf_thetam = th::wobf(thetam);

        // Pass 1: the positive layers.
        let mut el_p = p_lcl;
        let mut found_positive_layer = false;
        let mut in_pos_layer = false;
        s.layers.clear();
        let mut start_idx = 0;
        for i in 0..n {
            if p[i] <= p_lcl {
                start_idx = i;
                break;
            }
        }
        satlift_many(&p[start_idx..], thetam, wobf_thetam, &mut s.t_parc);
        let mut buoy_prev = f64::NAN;
        for i in start_idx..n {
            let p_curr = p[i];
            let t_parc = s.t_parc[i - start_idx];
            let tv_parc = th::virtual_temp(t_parc, p_curr, t_parc);
            let buoyancy = tv_parc - self.tv[i];
            if buoyancy > 0.0 {
                if !in_pos_layer {
                    in_pos_layer = true;
                    // The LFC of this layer: the crossing from level i - 1 (that level's buoyancy is this loop's
                    // previous step, or, at the loop's first level, wrf-core's computation of it).
                    let curr_pos_bottom = if i > 0 {
                        let p_prev = p[i - 1];
                        let below = if i > start_idx {
                            buoy_prev
                        } else {
                            let t_parc_prev = satlift(p_prev, thetam, wobf_thetam);
                            th::virtual_temp(t_parc_prev, p_prev, t_parc_prev) - self.tv[i - 1]
                        };
                        if buoyancy != below {
                            let frac = (0.0 - below) / (buoyancy - below);
                            p_prev + frac * (p_curr - p_prev)
                        } else {
                            p_curr
                        }
                    } else {
                        p_curr
                    };
                    el_p = p[n - 1];
                    found_positive_layer = true;
                    s.layers.push((curr_pos_bottom, el_p));
                }
            } else if in_pos_layer {
                in_pos_layer = false;
                // In a positive layer only from an earlier step of this loop, so level i - 1 was its previous step.
                let p_prev = p[i - 1];
                let curr_pos_top = if buoyancy != buoy_prev {
                    let frac = (0.0 - buoy_prev) / (buoyancy - buoy_prev);
                    p_prev + frac * (p_curr - p_prev)
                } else {
                    p_curr
                };
                el_p = curr_pos_top;
                if let Some(layer) = s.layers.last_mut() {
                    layer.1 = curr_pos_top;
                }
            }
            buoy_prev = buoyancy;
        }
        if in_pos_layer {
            el_p = p[n - 1];
            if let Some(layer) = s.layers.last_mut() {
                layer.1 = el_p;
            }
        }
        if !found_positive_layer {
            return (0.0, 0.0, f64::NAN);
        }
        for layer in s.layers.iter_mut() {
            if layer.0.is_nan() || layer.0 > p_lcl {
                layer.0 = p_lcl;
            }
        }
        let nl = s.layers.len();
        s.layer_cape.clear();
        s.layer_cape.resize(nl, 0.0);
        s.layer_cin.clear();
        s.layer_cin.resize(nl, f64::NAN);

        // Pass 2: CIN from the start to the LCL on the dry adiabat, then the moist ascent to the EL.
        let p_top_limit = el_p;
        let mut total_cin = 0.0_f64;
        let mut cursor = 0usize;
        let mut curr_dry_p = p_start;
        let mut dry_idx = start_idx;
        let dry_theta_start_k = (t_start + ZEROCNK) * ((1000.0 / p_start).powf(ROCP));
        let dry_parcel_mixratio = th::mixratio(p_start, td_start);
        while curr_dry_p > p_lcl {
            let mut next_p = -1.0_f64;
            let mut temp_idx = dry_idx;
            while temp_idx < n {
                if p[temp_idx] < curr_dry_p - 0.01 {
                    next_p = p[temp_idx];
                    dry_idx = temp_idx;
                    break;
                }
                temp_idx += 1;
            }
            let target_dry_p = if next_p == -1.0 || next_p < p_lcl { p_lcl } else { next_p };
            let p1 = curr_dry_p;
            let p2 = target_dry_p;
            let p_mid = (p1 + p2) / 2.0;
            let (t_env, td_env) = self.env_at(p_mid, &mut cursor);
            let tv_env = th::virtual_temp(t_env, p_mid, td_env);
            let t_parc_k = dry_theta_start_k * ((p_mid / 1000.0).powf(ROCP));
            let t_parc = t_parc_k - ZEROCNK;
            let tv_parc = (t_parc + ZEROCNK) * (1.0 + 0.61 * (dry_parcel_mixratio / 1000.0)) - ZEROCNK;
            let val = RD * (tv_parc - tv_env) * (p1 / p2).ln();
            if val < 0.0 {
                total_cin += val;
            }
            curr_dry_p = target_dry_p;
        }
        let mut neg_run = total_cin;

        // The moist sub-steps, in wrf-core's order.
        s.p12.clear();
        s.p_mid.clear();
        let mut curr_p = p_lcl;
        let mut idx = 0;
        while idx < n && p[idx] > p_lcl {
            idx += 1;
        }
        while curr_p > p_top_limit {
            let mut next_model_p = -1.0_f64;
            let mut temp_idx = idx;
            while temp_idx < n {
                if p[temp_idx] < curr_p - 0.01 {
                    next_model_p = p[temp_idx];
                    idx = temp_idx;
                    break;
                }
                temp_idx += 1;
            }
            let target_p = if next_model_p == -1.0 || next_model_p < p_top_limit { p_top_limit } else { next_model_p };
            let dp_total = curr_p - target_p;
            let n_steps = if dp_total > 10.0 { (dp_total / 10.0) as usize + 1 } else { 1 };
            let step_size = dp_total / n_steps as f64;
            for k in 0..n_steps {
                let p1 = curr_p - k as f64 * step_size;
                let p2 = curr_p - (k + 1) as f64 * step_size;
                s.p12.push((p1, p2));
                s.p_mid.push((p1 + p2) / 2.0);
            }
            curr_p = target_p;
        }
        // Their parcel temperatures together, then each sub-step's area and its layer's books.
        satlift_many(&s.p_mid, thetam, wobf_thetam, &mut s.t_parc);
        for (j, &(p1, p2)) in s.p12.iter().enumerate() {
            let p_mid = s.p_mid[j];
            let (t_env, td_env) = self.env_at(p_mid, &mut cursor);
            let tv_env = th::virtual_temp(t_env, p_mid, td_env);
            let t_parc = s.t_parc[j];
            let tv_parc = th::virtual_temp(t_parc, p_mid, t_parc);
            let ln_ratio = (p1 / p2).ln();
            let val = RD * (tv_parc - tv_env) * ln_ratio;
            if val > 0.0 {
                let region = s.layers.iter().rposition(|l| p_mid <= l.0).unwrap_or(0);
                s.layer_cape[region] += val;
            }
            for (l, layer) in s.layers.iter().enumerate() {
                if s.layer_cin[l].is_nan() && p2 <= layer.0 {
                    let below = ((p1 / layer.0).ln() / ln_ratio).clamp(0.0, 1.0);
                    s.layer_cin[l] = neg_run + val.min(0.0) * below;
                }
            }
            neg_run += val.min(0.0);
        }
        let mut best = 0;
        for l in 1..nl {
            if s.layer_cape[l] > s.layer_cape[best] {
                best = l;
            }
        }
        let cin = if s.layer_cin[best].is_nan() { neg_run } else { s.layer_cin[best] };
        (s.layer_cape[best], cin, s.layers[best].0)
    }
}

/// wrf-core's `satlift(p, thetam)` with its wobf(thetam) handed in (the same number every call of one ascent).
#[inline]
fn satlift(p: f64, thetam: f64, wobf_thetam: f64) -> f64 {
    if p >= 1000.0 {
        return thetam;
    }
    let pwrp = (p / 1000.0_f64).powf(ROCP);
    let mut t1 = (thetam + ZEROCNK) * pwrp - ZEROCNK;
    let mut e1 = th::wobf(t1) - wobf_thetam;
    let mut rate = 1.0;
    for _ in 0..7 {
        if e1.abs() < 0.001 {
            break;
        }
        let t2 = t1 - (e1 * rate);
        let mut e2 = (t2 + ZEROCNK) / pwrp - ZEROCNK;
        e2 += th::wobf(t2) - th::wobf(e2) - thetam;
        rate = (t2 - t1) / (e2 - e1);
        t1 = t2;
        e1 = e2;
    }
    t1 - e1 * rate
}

/// [`satlift`] of every pressure of `ps` along one ascent, into `out`: four at a time in lockstep, each lane running
/// the scalar iteration on its own numbers (a lane that has converged, or run its seventh step, keeps them while the
/// others finish), so each value is the one [`satlift`] gives; the four independent chains overlap in the core.
fn satlift_many(ps: &[f64], thetam: f64, wobf_thetam: f64, out: &mut Vec<f64>) {
    const L: usize = 4;
    out.clear();
    out.resize(ps.len(), 0.0);
    let full = ps.len() / L * L;
    for (pc, oc) in ps[..full].chunks_exact(L).zip(out[..full].chunks_exact_mut(L)) {
        let mut pwrp = [1.0f64; L];
        let mut t1 = [0.0f64; L];
        let mut e1 = [0.0f64; L];
        let mut rate = [1.0f64; L];
        let mut live = [false; L];
        for j in 0..L {
            if pc[j] >= 1000.0 {
                continue;
            }
            pwrp[j] = (pc[j] / 1000.0_f64).powf(ROCP);
            t1[j] = (thetam + ZEROCNK) * pwrp[j] - ZEROCNK;
            e1[j] = th::wobf(t1[j]) - wobf_thetam;
            live[j] = !(e1[j].abs() < 0.001);
        }
        for _ in 0..7 {
            if !live.iter().any(|l| *l) {
                break;
            }
            for j in 0..L {
                if !live[j] {
                    continue;
                }
                let t2 = t1[j] - (e1[j] * rate[j]);
                let mut e2 = (t2 + ZEROCNK) / pwrp[j] - ZEROCNK;
                e2 += th::wobf(t2) - th::wobf(e2) - thetam;
                rate[j] = (t2 - t1[j]) / (e2 - e1[j]);
                t1[j] = t2;
                e1[j] = e2;
                live[j] = !(e2.abs() < 0.001);
            }
        }
        for j in 0..L {
            oc[j] = if pc[j] >= 1000.0 { thetam } else { t1[j] - e1[j] * rate[j] };
        }
    }
    for (p, o) in ps[full..].iter().zip(out[full..].iter_mut()) {
        *o = satlift(*p, thetam, wobf_thetam);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (no new dependency).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    /// The lockstep lift is wrf-core's satlift, value for value, over pressures and adiabats that converge at
    /// different steps, sit at or above 1000 hPa, or are NaN, in runs of every length.
    #[test]
    fn satlift_many_is_wrf_cores_satlift() {
        let mut r = Lcg(3);
        let mut out = vec![];
        for _ in 0..2000 {
            let thetam = -40.0 + 80.0 * r.next();
            let len = (r.next() * 23.0) as usize;
            let mut ps: Vec<f64> = (0..len).map(|_| 30.0 + 1000.0 * r.next()).collect();
            if len > 3 {
                ps[1] = 1000.0;
                ps[2] = f64::NAN;
            }
            satlift_many(&ps, thetam, th::wobf(thetam), &mut out);
            for (p, got) in ps.iter().zip(&out) {
                assert_eq!(got.to_bits(), th::satlift(*p, thetam).to_bits(), "satlift({p}, {thetam})");
            }
        }
    }

    /// Columns of many kinds: warm and moist (deep CAPE, often reaching the top), cold and dry (none), capped, two
    /// positive layers split by a warm nose, an elevated most-unstable parcel, a column stored top first
    /// (compute_cape_cin's reversal), a column whose pressure rises somewhere (wrf-core's own scan), NaN and negative
    /// moisture. (The core's unit guesses, a surface pressure above 2000 hPa or a 2 m temperature above 423 K, turn
    /// the profile into nonsense on which wrf-core's own integration can run for hours, so they are not exercised.)
    fn grid(nx: usize, nz: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut r = Lcg(seed);
        let (mut p, mut t, mut q) = (vec![0.0; nz * nx], vec![0.0; nz * nx], vec![0.0; nz * nx]);
        let (mut ps, mut t2, mut q2) = (vec![0.0; nx], vec![0.0; nx], vec![0.0; nx]);
        for ij in 0..nx {
            let kind = ij % 12;
            let sfc = 1013.0 - 250.0 * r.next() - if kind == 3 { 300.0 } else { 0.0 };
            let top = 50.0 + 100.0 * r.next();
            let t0 = match kind {
                0 | 1 | 2 | 11 => 22.0 + 12.0 * r.next(),
                4 => -25.0 + 10.0 * r.next(),
                _ => -5.0 + 35.0 * r.next(),
            };
            let lapse = 5.0 + 4.0 * r.next();
            let rh0 = 0.3 + 0.7 * r.next();
            for k in 0..nz {
                let f = k as f64 / (nz - 1) as f64;
                let pr = sfc - 2.0 - (sfc - top) * f.powf(1.3);
                let z_km = 7.29 * (sfc / pr).ln();
                let mut tc = t0 - lapse * z_km + if kind == 5 && (0.08..0.2).contains(&f) { 9.0 } else { 0.0 };
                if (kind == 6 || kind == 11) && (0.3..0.4).contains(&f) {
                    tc += if kind == 6 { -6.0 } else { 7.0 };
                }
                tc = tc.max(-75.0 + 5.0 * r.next());
                let es = 6.112 * (17.67 * tc / (tc + 243.5)).exp();
                let rh = (rh0 * (1.0 - 0.8 * f) + 0.05 * r.next()).min(1.0);
                let qq = 0.622 * rh * es / (pr - rh * es).max(1.0);
                p[k * nx + ij] = pr * 100.0;
                t[k * nx + ij] = tc;
                q[k * nx + ij] = if kind == 7 && k == 2 { -1.0e-4 } else { qq };
            }
            ps[ij] = sfc * 100.0;
            t2[ij] = t0 + 273.15 + 1.5 * r.next();
            q2[ij] = q[ij] * (1.0 + 0.2 * r.next());
            match kind {
                8 => {
                    for a in [&mut p, &mut t, &mut q] {
                        let col: Vec<f64> = (0..nz).map(|k| a[k * nx + ij]).collect();
                        for k in 0..nz {
                            a[k * nx + ij] = col[nz - 1 - k];
                        }
                    }
                }
                9 => p[(nz / 2) * nx + ij] = p[(nz / 2 - 2) * nx + ij] + 50.0,
                10 => t[(nz / 3) * nx + ij] = f64::NAN,
                _ => {}
            }
        }
        (p, t, q, ps, t2, q2)
    }

    #[allow(clippy::too_many_arguments)]
    fn wrf_core_planes(p: &[f64], t: &[f64], q: &[f64], h: &[f64], ps: &[f64], t2: &[f64], q2: &[f64], nx: usize, nz: usize) -> [Vec<f64>; 4] {
        use wrf_core::met::composite::compute_cape_cin;
        let (sbcape, cin, _, lfc) = compute_cape_cin(p, t, q, h, ps, t2, q2, nx, 1, nz, "sb");
        // getvar("sbcin")'s mask (diag::cape::cin_plane): NaN where the parcel has no LFC height.
        let sbcin = cin.iter().zip(&lfc).map(|(c, l)| if l.is_nan() { f64::NAN } else { *c }).collect();
        let (mlcape, _, _, _) = compute_cape_cin(p, t, q, h, ps, t2, q2, nx, 1, nz, "ml");
        let (mucape, _, _, _) = compute_cape_cin(p, t, q, h, ps, t2, q2, nx, 1, nz, "mu");
        [sbcape, sbcin, mlcape, mucape]
    }

    fn differing(a: &[f64], b: &[f64]) -> usize {
        a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
    }

    /// Every plane, every column, bit for bit wrf-core's (fails on any change of arithmetic or order).
    #[test]
    fn fused_planes_are_wrf_cores() {
        for (nx, nz, seed) in [(2400, 50, 1u64), (1200, 35, 7), (600, 65, 42)] {
            let (p, t, q, ps, t2, q2) = grid(nx, nz, seed);
            let h: Vec<f64> = (0..nz * nx).map(|i| (i / nx) as f64 * 250.0).collect();
            let want = wrf_core_planes(&p, &t, &q, &h, &ps, &t2, &q2, nx, nz);
            let got = planes(&p, &t, &q, &h, &ps, &t2, &q2, nx, nz).unwrap();
            for (name, w, g) in [("sbcape", &want[0], &got.sbcape), ("sbcin", &want[1], &got.sbcin), ("mlcape", &want[2], &got.mlcape), ("mucape", &want[3], &got.mucape)] {
                assert_eq!(differing(w, g), 0, "{name}: {} of {nx} columns differ (nz {nz})", differing(w, g));
            }
            // The columns are not all trivial: CAPE, CIN and an elevated most-unstable parcel are each met.
            assert!(got.sbcape.iter().filter(|v| **v > 100.0).count() > nx / 10, "too few unstable columns");
            assert!(got.sbcin.iter().filter(|v| **v < -1.0).count() > nx / 20, "too few capped columns");
            assert!(got.sbcin.iter().any(|v| v.is_nan()), "no column without an LFC");
            assert!(got.mucape.iter().zip(&got.sbcape).filter(|(a, b)| a.to_bits() != b.to_bits()).count() > nx / 20);
        }
    }

    /// The four planes of a real history frame (`RW_COLUMNS_WRFOUT`, time 0) against wrf-core's getvar, bit for bit.
    #[test]
    fn real_frame_planes_are_wrf_cores() {
        let Ok(path) = std::env::var("RW_COLUMNS_WRFOUT") else { return };
        let f = wrf_core::WrfFile::open(std::path::Path::new(&path)).unwrap();
        let opts = wrf_core::ComputeOpts::default();
        let get = |name: &str| wrf_core::getvar(&f, name, Some(0), &opts).unwrap().data;
        let want = [get("sbcape"), get("sbcin"), get("mlcape"), get("mucape")];
        let got = planes(
            &f.full_pressure(0).unwrap(),
            &f.temperature_c(0).unwrap(),
            &f.qvapor(0).unwrap(),
            &f.height_agl(0).unwrap(),
            &f.psfc(0).unwrap(),
            &f.t2(0).unwrap(),
            &f.q2(0).unwrap(),
            f.nx * f.ny,
            f.nz,
        )
        .unwrap();
        for (name, w, g) in [("sbcape", &want[0], &got.sbcape), ("sbcin", &want[1], &got.sbcin), ("mlcape", &want[2], &got.mlcape), ("mucape", &want[3], &got.mucape)] {
            assert_eq!(differing(w, g), 0, "{name} differs in {} columns", differing(w, g));
        }
    }
}
