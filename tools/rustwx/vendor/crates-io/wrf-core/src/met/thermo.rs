/// Meteorological thermodynamic functions ported from wrfsolar's metfuncs.py.
/// Pure math - no external dependencies. All functions are direct ports of the
/// SHARPpy-derived implementations used in the Python codebase.
///
/// Vendored from wx-math crate for self-contained builds.

// --- Physical Constants ---
pub const RD: f64 = 287.058; // Dry air gas constant (J/(kg*K))
pub const RV: f64 = 461.5; // Water vapor gas constant (J/(kg*K))
pub const CP: f64 = 1005.7; // Specific heat at constant pressure (J/(kg*K))
pub const G: f64 = 9.80665; // Gravitational acceleration (m/s^2)
pub const ROCP: f64 = 0.28571426; // Rd/Cp
pub const ZEROCNK: f64 = 273.15; // 0 Celsius in Kelvin
pub const MISSING: f64 = -9999.0;
pub const EPS: f64 = 0.62197; // Rd/Rv = Mw/Md (ratio of molecular weights)
pub const LV: f64 = 2.501e6; // Latent heat of vaporization (J/kg)
pub const LAPSE_STD: f64 = 0.0065; // Standard atmosphere lapse rate (K/m)
pub const P0_STD: f64 = 1013.25; // Standard sea level pressure (hPa)
pub const T0_STD: f64 = 288.15; // Standard sea level temperature (K)

// --- SHARPpy Thermodynamic Approximations ---

/// Wobus function for computing moist adiabats.
/// Input: temperature in Celsius.
pub fn wobf(t: f64) -> f64 {
    let t = t - 20.0;
    if t <= 0.0 {
        let npol = 1.0
            + t * (-8.841660499999999e-3
                + t * (1.4714143e-4
                    + t * (-9.671989000000001e-7 + t * (-3.2607217e-8 + t * (-3.8598073e-10)))));
        15.13 / (npol * npol * npol * npol)
    } else {
        let ppol = t
            * (4.9618922e-07
                + t * (-6.1059365e-09
                    + t * (3.9401551e-11 + t * (-1.2588129e-13 + t * (1.6688280e-16)))));
        let ppol = 1.0 + t * (3.6182989e-03 + t * (-1.3603273e-05 + ppol));
        (29.93 / (ppol * ppol * ppol * ppol)) + (0.96 * t) - 14.8
    }
}

/// Lifts a saturated parcel.
/// p: Pressure (hPa), thetam: Saturation Potential Temperature (Celsius).
/// Uses 7 Newton-Raphson iterations.
///
/// At 1000 hPa the answer is `thetam` itself (SHARPpy: within 0.001 hPa).  Air at a higher pressure is solved for as
/// any other is: returning `thetam` there gave the temperature at 1000 hPa, 1.2 C too cold at 1030 hPa.
pub fn satlift(p: f64, thetam: f64) -> f64 {
    if (p - 1000.0).abs() <= 0.001 {
        return thetam;
    }

    let pwrp = (p / 1000.0_f64).powf(ROCP);
    let mut t1 = (thetam + ZEROCNK) * pwrp - ZEROCNK;
    let mut e1 = wobf(t1) - wobf(thetam);
    let mut rate = 1.0;

    for _ in 0..7 {
        if e1.abs() < 0.001 {
            break;
        }
        let t2 = t1 - (e1 * rate);
        let mut e2 = (t2 + ZEROCNK) / pwrp - ZEROCNK;
        e2 += wobf(t2) - wobf(e2) - thetam;
        rate = (t2 - t1) / (e2 - e1);
        t1 = t2;
        e1 = e2;
    }

    t1 - e1 * rate
}

/// LCL temperature from temperature and dewpoint (both Celsius).
pub fn lcltemp(t: f64, td: f64) -> f64 {
    let s = t - td;
    let dlt = s * (1.2185 + 0.001278 * t + s * (-0.00219 + 1.173e-5 * s - 0.0000052 * t));
    t - dlt
}

/// Dry lift to LCL. Returns (p_lcl, t_lcl) in (hPa, Celsius).
pub fn drylift(p: f64, t: f64, td: f64) -> (f64, f64) {
    let t_lcl = lcltemp(t, td);
    let p_lcl =
        1000.0 * ((t_lcl + ZEROCNK) / ((t + ZEROCNK) * ((1000.0 / p).powf(ROCP)))).powf(1.0 / ROCP);
    (p_lcl, t_lcl)
}

/// Saturation vapor pressure (hPa) at given temperature (Celsius).
/// Uses the SHARPpy 8th-order polynomial approximation (Eschner).
pub fn vappres(t: f64) -> f64 {
    let pol = t * (1.1112018e-17 + (t * -3.0994571e-20));
    let pol = t * (2.1874425e-13 + (t * (-1.789232e-15 + pol)));
    let pol = t * (4.3884180e-09 + (t * (-2.988388e-11 + pol)));
    let pol = t * (7.8736169e-05 + (t * (-6.111796e-07 + pol)));
    let pol = 0.99999683 + (t * (-9.082695e-03 + pol));
    6.1078 / pol.powi(8)
}

/// Mixing ratio (g/kg) of a parcel at pressure p (hPa) and temperature t (Celsius).
/// Includes Wexler enhancement factor for non-ideal gas behavior.
pub fn mixratio(p: f64, t: f64) -> f64 {
    // Enhancement Factor (Wexler)
    let x = 0.02 * (t - 12.5 + (7500.0 / p));
    let wfw = 1.0 + (0.0000045 * p) + (0.0014 * x * x);

    // Saturation Vapor Pressure (with enhancement)
    let fwesw = wfw * vappres(t);

    // Mixing Ratio (g/kg)
    621.97 * (fwesw / (p - fwesw))
}

/// Virtual temperature. Inputs and output all in Celsius.
/// t: temperature (C), p: pressure (hPa), td: dewpoint (C).
pub fn virtual_temp(t: f64, p: f64, td: f64) -> f64 {
    let w = mixratio(p, td) / 1000.0;
    let tk = t + ZEROCNK;
    let vt = tk * (1.0 + 0.61 * w);
    vt - ZEROCNK
}

/// Equivalent potential temperature. Returns value in Celsius.
/// p (hPa), t (C), td (C).
pub fn thetae(p: f64, t: f64, td: f64) -> f64 {
    let (p_lcl, t_lcl) = drylift(p, t, td);
    let theta = (t_lcl + ZEROCNK) * ((1000.0 / p_lcl).powf(ROCP));
    let r = mixratio(p, td) / 1000.0;
    let lc = 2500.0 - 2.37 * t_lcl;
    let te_k = theta * ((lc * 1000.0 * r) / (CP * (t_lcl + ZEROCNK))).exp();
    te_k - ZEROCNK
}

/// Temperature (Celsius) of air at given mixing ratio (g/kg) and pressure (hPa).
/// Ported from SHARPpy params.py.
pub fn temp_at_mixrat(w: f64, p: f64) -> f64 {
    let c1: f64 = 0.0498646455;
    let c2: f64 = 2.4082965;
    let c3: f64 = 7.07475;
    let c4: f64 = 38.9114;
    let c5: f64 = 0.0915;
    let c6: f64 = 1.2035;

    let x = (w * p / (622.0 + w)).log10();
    (10.0_f64.powf(c1 * x + c2) - c3 + c4 * (10.0_f64.powf(c5 * x) - c6).powi(2)) - ZEROCNK
}

// --- Helper Functions ---

/// Linear interpolation: given x between x1 and x2, interpolate between y1 and y2.
pub fn interp_linear(x: f64, x1: f64, x2: f64, y1: f64, y2: f64) -> f64 {
    if x2 == x1 {
        return y1;
    }
    y1 + (x - x1) * (y2 - y1) / (x2 - x1)
}

/// Interpolate height at a target pressure from pressure and height profiles
/// (both in decreasing pressure order, i.e. surface first).
pub fn get_height_at_pres(target_p: f64, p_prof: &[f64], h_prof: &[f64]) -> f64 {
    for i in 0..p_prof.len() - 1 {
        if p_prof[i] >= target_p && target_p >= p_prof[i + 1] {
            return interp_linear(target_p, p_prof[i], p_prof[i + 1], h_prof[i], h_prof[i + 1]);
        }
    }
    // Bounds check
    if target_p > p_prof[0] {
        return h_prof[0];
    }
    if target_p < p_prof[p_prof.len() - 1] {
        return h_prof[h_prof.len() - 1];
    }
    f64::NAN
}

/// Interpolate environmental temperature and dewpoint at a target pressure.
/// Uses log-pressure interpolation. Returns (t_interp, td_interp) in Celsius.
pub fn get_env_at_pres(
    target_p: f64,
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
) -> (f64, f64) {
    for i in 0..p_prof.len() - 1 {
        if p_prof[i] >= target_p && target_p >= p_prof[i + 1] {
            let log_p = target_p.ln();
            let log_p1 = p_prof[i].ln();
            let log_p2 = p_prof[i + 1].ln();
            let t_interp = interp_linear(log_p, log_p1, log_p2, t_prof[i], t_prof[i + 1]);
            let td_interp = interp_linear(log_p, log_p1, log_p2, td_prof[i], td_prof[i + 1]);
            return (t_interp, td_interp);
        }
    }
    (t_prof[t_prof.len() - 1], td_prof[td_prof.len() - 1])
}

// --- Parcel Selectors ---

/// The mixed-layer parcel of the lowest `depth` hPa: the pressure-weighted (mass-weighted) means of the layer's
/// potential temperature and mixing ratio, by the trapezoid rule in pressure over the layer's own levels with the top
/// interpolated (log-pressure), so every hPa of air weighs the same however the levels are spaced. The parcel starts
/// at the surface pressure with the mean potential temperature and the dewpoint of the mean mixing ratio.
/// Returns (p_start, t_start, td_start) in (hPa, Celsius, Celsius).
///
/// THE DEFECT THIS FIXES (hex 0.7.0, renderer patch 0024): this was SHARPpy's 1-2-1 weighting of the level VALUES
/// (each inner level twice, the ends once) and the mixing ratio of the mean pressure and mean dewpoint, so on a model
/// column with many thin levels near the ground that air counted several times over, and the map's mixed-layer
/// parcel was not the sounding's (sharprs `layer_mean`, renderer patch 0023) at the same point.
pub fn get_mixed_layer_parcel(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    depth: f64,
) -> (f64, f64, f64) {
    let sfc_p = p_prof[0];
    let top_p = sfc_p - depth;
    if !(depth > 0.0) || p_prof.len() < 2 {
        return (sfc_p, t_prof[0], td_prof[0]);
    }
    let theta = |p: f64, t: f64| (t + ZEROCNK) * ((1000.0 / p).powf(ROCP));
    let mut pts: Vec<(f64, f64, f64)> = vec![(sfc_p, theta(sfc_p, t_prof[0]), mixratio(sfc_p, td_prof[0]))];
    for i in 1..p_prof.len() {
        let p = p_prof[i];
        if p <= top_p {
            break;
        }
        if p < sfc_p {
            pts.push((p, theta(p, t_prof[i]), mixratio(p, td_prof[i])));
        }
    }
    let (t_top, td_top) = get_env_at_pres(top_p, p_prof, t_prof, td_prof);
    pts.push((top_p, theta(top_p, t_top), mixratio(top_p, td_top)));
    let (mut th_sum, mut w_sum) = (0.0, 0.0);
    for w in pts.windows(2) {
        let dp = w[0].0 - w[1].0;
        th_sum += 0.5 * (w[0].1 + w[1].1) * dp;
        w_sum += 0.5 * (w[0].2 + w[1].2) * dp;
    }
    let (avg_theta, avg_w) = (th_sum / depth, w_sum / depth);

    // Parcel T: the mean theta brought back to the surface pressure; Td: the dewpoint of the mean mixing ratio there.
    let avg_t = avg_theta * ((sfc_p / 1000.0).powf(ROCP)) - ZEROCNK;
    let parcel_td = temp_at_mixrat(avg_w, sfc_p);

    (sfc_p, avg_t, parcel_td)
}

#[cfg(test)]
mod tests_mixed_layer_parcel {
    use super::*;

    /// Nine thin moist levels in the lowest 8 hPa under dry air: each hPa weighs the same, so the moist air is about a
    /// tenth of the layer's mixing ratio; the 1-2-1 mean of level values gave the moist levels 17 of 22 votes. Evenly
    /// spaced levels give the trapezoid of the mixing ratio itself.
    #[test]
    fn mixed_layer_parcel_is_pressure_weighted() {
        let mut p = vec![1000.0, 999.0, 998.0, 997.0, 996.0, 995.0, 994.0, 993.0, 992.0];
        let mut t = vec![25.0; 9];
        let mut td = vec![20.0; 9];
        for (pp, z) in [(990.0, 90.0), (950.0, 450.0), (900.0, 900.0), (850.0, 1400.0), (700.0, 3000.0)] {
            p.push(pp);
            t.push(25.0 - 0.0098 * z);
            td.push(0.0);
        }
        let (ps, _t0, td0) = get_mixed_layer_parcel(&p, &t, &td, 100.0);
        assert_eq!(ps, 1000.0);
        assert!(td0 < 6.0, "the mixed-layer dewpoint is the layer's, not the lowest levels': {td0}");

        let p = [1000.0, 975.0, 950.0, 925.0, 900.0, 850.0];
        let t = [30.0, 27.0, 24.0, 21.0, 18.0, 14.0];
        let td = [22.0, 21.0, 20.0, 18.0, 16.0, 10.0];
        let w = (0.5 * mixratio(1000.0, 22.0) + mixratio(975.0, 21.0) + mixratio(950.0, 20.0)
            + mixratio(925.0, 18.0) + 0.5 * mixratio(900.0, 16.0)) / 4.0;
        let th = |p: f64, t: f64| (t + ZEROCNK) * ((1000.0 / p).powf(ROCP));
        let theta = (0.5 * th(1000.0, 30.0) + th(975.0, 27.0) + th(950.0, 24.0) + th(925.0, 21.0)
            + 0.5 * th(900.0, 18.0)) / 4.0;
        let (_, t0, td0) = get_mixed_layer_parcel(&p, &t, &td, 100.0);
        assert!((t0 - (theta - ZEROCNK)).abs() < 1e-9, "{t0}");
        assert!((td0 - temp_at_mixrat(w, 1000.0)).abs() < 1e-9, "{td0}");
    }
}

/// Returns Most Unstable Parcel (highest theta-e in the lowest `depth` hPa).
/// Returns (p, t, td) all in (hPa, Celsius, Celsius).
pub fn get_most_unstable_parcel(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    depth: f64,
) -> (f64, f64, f64) {
    let sfc_p = p_prof[0];
    let limit_p = sfc_p - depth;
    let mut max_thetae = -999.0_f64;
    let mut best_idx = 0_usize;

    for i in 0..p_prof.len() {
        if p_prof[i] < limit_p {
            break;
        }
        let te = thetae(p_prof[i], t_prof[i], td_prof[i]);
        if te > max_thetae {
            max_thetae = te;
            best_idx = i;
        }
    }

    (p_prof[best_idx], t_prof[best_idx], td_prof[best_idx])
}

// --- Core CAPE/CIN Computation ---

/// Compute CAPE, CIN, LCL height, and LFC height for a grid column.
///
/// Inputs:
/// - p_prof, t_prof, td_prof: Model level profiles (surface first, decreasing pressure).
///   May be in Pa or hPa; may be in K or C (auto-detected and converted).
/// - height_agl: Height AGL profile (meters) matching model levels.
/// - psfc: Surface pressure (Pa or hPa).
/// - t2m: 2-meter temperature (K or C).
/// - td2m: 2-meter dewpoint (K or C).
/// - parcel_type: "sb", "ml", or "mu".
/// - ml_depth: Mixed layer depth in hPa (default 100).
/// - mu_depth: Most unstable search depth in hPa (default 300).
/// - top_m: Optional cap on integration height (meters AGL).
///
/// Returns (cape, cin, h_lcl, h_lfc) in (J/kg, J/kg, m AGL, m AGL).
pub fn cape_cin_core(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    height_agl: &[f64],
    psfc: f64,
    t2m: f64,
    td2m: f64,
    parcel_type: &str,
    ml_depth: f64,
    mu_depth: f64,
    top_m: Option<f64>,
) -> (f64, f64, f64, f64) {
    let (cape, cin, h_lcl, h_lfc, _) = cape_cin_lfc_el_core(
        p_prof, t_prof, td_prof, height_agl, psfc, t2m, td2m, parcel_type, ml_depth, mu_depth, top_m,
    );
    (cape, cin, h_lcl, h_lfc)
}

/// [`cape_cin_core`] with the EL height (m AGL) as a fifth value: the EL of the same positive layer the CAPE, CIN and
/// LFC are taken from (the dominant layer). NaN when the parcel has no LFC.
///
/// The parcel is lifted the way the soundings lift it (sharprs `parcelx`, SHARPpy's parcel trace), on the column's
/// own levels: the surface (`psfc`, `t2m`, `td2m`, height 0) and every level above it; the parcel is the surface's
/// ("sb"), the pressure-weighted mean of the lowest `ml_depth` hPa ("ml", [`get_mixed_layer_parcel`]) or the level of
/// the lowest `mu_depth` hPa, searched every hPa, whose parcel brought to 1000 hPa is warmest ("mu"); it rises dry to
/// its LCL with the negative area counted every hPa, then moist (Wobus) from level to level, and each layer adds
/// `g * (Tv_parcel - Tv_env) / Tv_env * dz` by the trapezoid rule in height. CAPE, CIN, LFC and EL are those of the
/// dominant buoyant layer (the most positive area; CIN the negative area from the start to its LFC), with SHARPpy's
/// 5 hPa LFC and EL searches. With `top_m` the CAPE is the positive area from the LCL to `top_m` (the soundings'
/// 0-3 km CAPE when `top_m` is 3000) and the CIN all the negative area under it.
///
/// THE DEFECT THIS FIXES (gpuwm-hex 0.7.0; ArWen 20 Dec 2026): the maps integrated `Rd * (Tv_parcel - Tv_env) * dln p` in
/// 10 hPa steps with the parcel and the environment taken at each step's middle, the point soundings and meteograms
/// (rw_hex_points, wx-math) lifted a MetPy moist adiabat, and the click soundings (rw_soundings) lifted SHARPpy's
/// parcel: three routines, so one column read three CAPEs (on the 60 km globe at +6 h the point sounding's mixed-layer
/// CAPE was a median 84 J/kg from the click sounding's at the same column, the map's 8 to 12 J/kg). Every map, point
/// sounding, meteogram and click sounding now lifts this one parcel.
pub fn cape_cin_lfc_el_core(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    height_agl: &[f64],
    psfc: f64,
    t2m: f64,
    td2m: f64,
    parcel_type: &str,
    ml_depth: f64,
    mu_depth: f64,
    top_m: Option<f64>,
) -> (f64, f64, f64, f64, f64) {
    let Some(prof) = parcel_column(p_prof, t_prof, td_prof, height_agl, psfc, t2m, td2m) else {
        return (0.0, 0.0, f64::NAN, f64::NAN, f64::NAN);
    };
    lift_from(&prof, parcel_type, ml_depth, mu_depth, top_m)
}

/// (CAPE, CIN, LFC height) of the surface, the 100 hPa mixed-layer and the 300 hPa most unstable parcels of one column:
/// [`cape_cin_lfc_el_core`]'s for each, the column built once.
pub fn surface_mixed_unstable(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    height_agl: &[f64],
    psfc: f64,
    t2m: f64,
    td2m: f64,
) -> [(f64, f64, f64); 3] {
    let Some(prof) = parcel_column(p_prof, t_prof, td_prof, height_agl, psfc, t2m, td2m) else {
        return [(0.0, 0.0, f64::NAN); 3];
    };
    ["sb", "ml", "mu"].map(|kind| {
        let (cape, cin, _, lfc, _) = lift_from(&prof, kind, 100.0, 300.0, None);
        (cape, cin, lfc)
    })
}

/// The mixing ratio (g/kg) of the parcel the "mu" CAPE of [`cape_cin_lfc_el_core`] lifts from one column (the surface,
/// then the levels above it, as there): the most unstable of the lowest `mu_depth` hPa. NaN where there is no parcel.
#[allow(clippy::too_many_arguments)]
pub fn most_unstable_mixing_ratio(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    height_agl: &[f64],
    psfc: f64,
    t2m: f64,
    td2m: f64,
    mu_depth: f64,
) -> f64 {
    let Some(prof) = parcel_column(p_prof, t_prof, td_prof, height_agl, psfc, t2m, td2m) else {
        return f64::NAN;
    };
    let p = prof.most_unstable_level(prof.pres[0], prof.pres[0] - mu_depth);
    sharppy::mixratio(p, prof.interp(p, &prof.dwpc).min(prof.interp(p, &prof.tmpc)))
}

/// The column every parcel is lifted through, or None when it holds no parcel.
#[allow(clippy::too_many_arguments)]
fn parcel_column(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    height_agl: &[f64],
    psfc: f64,
    t2m: f64,
    td2m: f64,
) -> Option<sharppy::Column> {
    let pressure_in_pa = psfc > 2000.0;
    let temperature_in_k = t2m > 150.0;
    let psfc_val = if pressure_in_pa { psfc / 100.0 } else { psfc };
    let t2m_val = if temperature_in_k { t2m - ZEROCNK } else { t2m };
    let mut td2m_val = if temperature_in_k { td2m - ZEROCNK } else { td2m };
    if td2m_val > t2m_val {
        td2m_val = t2m_val;
    }
    if !(psfc_val.is_finite() && t2m_val.is_finite() && td2m_val.is_finite()) {
        return None;
    }

    // --- 1. The column: the surface, then every level above it (as the soundings take it, rw-soundings
    // `to_column`): a level within 0.1 hPa of the surface pressure or 1 m of its height is the surface itself (a
    // caller that starts the column at its parcel's level gives the surface that level's height), and a level that
    // is not above the one under it is left out.
    let mut pres = vec![psfc_val];
    let mut tmpc = vec![t2m_val];
    let mut dwpc = vec![td2m_val];
    let mut hght = vec![0.0];
    for i in 0..p_prof.len().min(t_prof.len()).min(td_prof.len()).min(height_agl.len()) {
        let p = if pressure_in_pa { p_prof[i] / 100.0 } else { p_prof[i] };
        let t = if temperature_in_k { t_prof[i] - ZEROCNK } else { t_prof[i] };
        let td = if temperature_in_k { td_prof[i] - ZEROCNK } else { td_prof[i] };
        let h = height_agl[i];
        if !(p.is_finite() && t.is_finite() && td.is_finite() && h.is_finite()) {
            continue;
        }
        if pres.len() == 1 && (p - psfc_val).abs() <= 0.1 {
            hght[0] = h;
            continue;
        }
        if p >= psfc_val - 0.1 || h <= hght[0] + 1.0 {
            continue;
        }
        if p >= pres[pres.len() - 1] || h <= hght[hght.len() - 1] {
            continue;
        }
        pres.push(p);
        tmpc.push(t);
        dwpc.push(td.min(t));
        hght.push(h);
    }
    if pres.len() < 2 {
        return None;
    }
    Some(sharppy::Column::new(pres, hght, tmpc, dwpc))
}

/// One parcel of the column, chosen and lifted: (CAPE, CIN, LCL, LFC, EL).
fn lift_from(prof: &sharppy::Column, parcel_type: &str, ml_depth: f64, mu_depth: f64, top_m: Option<f64>) -> (f64, f64, f64, f64, f64) {
    let (p_start, t_start, td_start) = match parcel_type {
        "ml" => get_mixed_layer_parcel(&prof.pres, &prof.tmpc, &prof.dwpc, ml_depth),
        "mu" => {
            let p = prof.most_unstable_level(prof.pres[0], prof.pres[0] - mu_depth);
            (p, prof.interp(p, &prof.tmpc), prof.interp(p, &prof.dwpc))
        }
        _ => (prof.pres[0], prof.tmpc[0], prof.dwpc[0]),
    };
    if !(p_start.is_finite() && t_start.is_finite() && td_start.is_finite()) {
        return (0.0, 0.0, f64::NAN, f64::NAN, f64::NAN);
    }
    prof.parcelx(p_start, t_start, td_start.min(t_start), top_m)
}

/// The sounding parcel's arithmetic (sharprs `params::cape`, SHARPpy's `parcelx`), operation for operation, so a map
/// and the sounding of the same column give the same CAPE and CIN.
mod sharppy {
    use super::{G, ROCP, ZEROCNK};
    use std::cell::Cell;

    const EPSILON: f64 = 0.62197;

    #[inline]
    fn ctok(tc: f64) -> f64 {
        tc + ZEROCNK
    }

    #[inline]
    fn theta(p: f64, t: f64, p2: f64) -> f64 {
        (t + ZEROCNK) * (p2 / p).powf(ROCP) - ZEROCNK
    }

    #[inline]
    fn vappres(t: f64) -> f64 {
        let pol = t * (1.1112018e-17 + t * (-3.0994571e-20));
        let pol = t * (2.1874425e-13 + t * (-1.789232e-15 + pol));
        let pol = t * (4.3884180e-09 + t * (-2.988388e-11 + pol));
        let pol = t * (7.8736169e-05 + t * (-6.111796e-07 + pol));
        let pol = 0.99999683 + t * (-9.082695e-03 + pol);
        6.1078 / pol.powi(8)
    }

    #[inline]
    pub(super) fn mixratio(p: f64, t: f64) -> f64 {
        let x = 0.02 * (t - 12.5 + 7500.0 / p);
        let wfw = 1.0 + 0.0000045 * p + 0.0014 * x * x;
        let fwesw = wfw * vappres(t);
        621.97 * (fwesw / (p - fwesw))
    }

    fn temp_at_mixrat(w: f64, p: f64) -> f64 {
        const C1: f64 = 0.0498646455;
        const C2: f64 = 2.4082965;
        const C3: f64 = 7.07475;
        const C4: f64 = 38.9114;
        const C5: f64 = 0.0915;
        const C6: f64 = 1.2035;
        let x = (w * p / (622.0 + w)).log10();
        (10.0_f64.powf(C1 * x + C2) - C3 + C4 * (10.0_f64.powf(C5 * x) - C6).powi(2)) - ZEROCNK
    }

    #[inline]
    fn virtemp(p: f64, t: f64, td: f64) -> f64 {
        let tk = t + ZEROCNK;
        let w = 0.001 * mixratio(p, td);
        if w < 0.0 || !w.is_finite() {
            return t;
        }
        (tk * (1.0 + w / EPSILON) / (1.0 + w)) - ZEROCNK
    }

    fn wobf(t: f64) -> f64 {
        let t = t - 20.0;
        if t <= 0.0 {
            let npol = 1.0
                + t * (-8.841660499999999e-3
                    + t * (1.4714143e-4
                        + t * (-9.671989000000001e-7 + t * (-3.2607217e-8 + t * (-3.8598073e-10)))));
            15.13 / npol.powi(4)
        } else {
            let ppol = t
                * (4.9618922e-07
                    + t * (-6.1059365e-09
                        + t * (3.9401551e-11 + t * (-1.2588129e-13 + t * 1.6688280e-16))));
            let ppol = 1.0 + t * (3.6182989e-03 + t * (-1.3603273e-05 + ppol));
            29.93 / ppol.powi(4) + 0.96 * t - 14.8
        }
    }

    fn satlift(p: f64, thetam: f64, conv: f64) -> f64 {
        if (p - 1000.0).abs() <= 0.001 {
            return thetam;
        }
        let pwrp = (p / 1000.0).powf(ROCP);
        let mut t1 = (thetam + ZEROCNK) * pwrp - ZEROCNK;
        let mut e1 = wobf(t1) - wobf(thetam);
        let mut rate = 1.0_f64;
        let mut eor = 999.0_f64;
        let mut iters = 0;
        while eor.abs() > conv && iters < 100 {
            let t2 = t1 - e1 * rate;
            let e2_base = (t2 + ZEROCNK) / pwrp - ZEROCNK;
            let e2 = e2_base + wobf(t2) - wobf(e2_base) - thetam;
            eor = e2 * rate;
            rate = (t2 - t1) / (e2 - e1);
            if !rate.is_finite() {
                break;
            }
            t1 = t2;
            e1 = e2;
            iters += 1;
        }
        t1 - eor
    }

    fn wetlift(p: f64, t: f64, p2: f64) -> f64 {
        let thta = theta(p, t, 1000.0);
        let thetam = thta - wobf(thta) + wobf(t);
        satlift(p2, thetam, 0.1)
    }

    fn lcltemp(t: f64, td: f64) -> f64 {
        let s = t - td;
        let dlt = s * (1.2185 + 0.001278 * t + s * (-0.00219 + 1.173e-5 * s - 0.0000052 * t));
        t - dlt
    }

    fn thalvl(th: f64, t: f64) -> f64 {
        let t_k = t + ZEROCNK;
        let th_k = th + ZEROCNK;
        1000.0 / (th_k / t_k).powf(1.0 / ROCP)
    }

    pub(super) fn drylift(p: f64, t: f64, td: f64) -> (f64, f64) {
        let t2 = lcltemp(t, td);
        let p2 = thalvl(theta(p, t, 1000.0), t2);
        (p2, t2)
    }

    /// One positively buoyant layer (sharprs `BuoyantLayer`).
    #[derive(Clone, Copy)]
    struct Layer {
        lfcpres: f64,
        lfchght: f64,
        elpres: f64,
        elhght: f64,
        cape: f64,
        cin: f64,
        totp0: f64,
    }

    /// The positive layers of one ascent (sharprs `BuoyantLayers`).
    #[derive(Default)]
    struct Layers {
        done: Vec<Layer>,
        open: Option<Layer>,
    }

    impl Layers {
        fn lfc(&mut self, pres: f64, hght: f64, totp_before: f64, neg_below: f64) {
            if self.open.is_none() {
                self.open = Some(Layer {
                    lfcpres: pres,
                    lfchght: hght,
                    elpres: f64::NAN,
                    elhght: f64::NAN,
                    cape: 0.0,
                    cin: neg_below,
                    totp0: totp_before,
                });
            }
        }

        fn el(&mut self, pres: f64, hght: f64, totp: f64) {
            if let Some(mut layer) = self.open.take() {
                layer.elpres = pres;
                layer.elhght = hght;
                layer.cape = totp - layer.totp0;
                if layer.elpres < layer.lfcpres && layer.cape > 0.0 {
                    self.done.push(layer);
                }
            }
        }

        fn dominant(mut self, top_pres: f64, top_hght: f64, totp: f64) -> Option<Layer> {
            self.el(top_pres, top_hght, totp);
            let mut best: Option<Layer> = None;
            for layer in self.done {
                if best.is_none_or(|b| layer.cape > b.cape) {
                    best = Some(layer);
                }
            }
            best
        }
    }

    /// A column, surface first (hPa, m, C, C), with its virtual temperature, interpolated linearly in ln p as
    /// sharprs does (`interp_pres`); the bracket search starts where the last one ended, which changes no value.
    pub(super) struct Column {
        pub(super) pres: Vec<f64>,
        lnp: Vec<f64>,
        hght: Vec<f64>,
        pub(super) tmpc: Vec<f64>,
        pub(super) dwpc: Vec<f64>,
        vtmp: Vec<f64>,
        hint: Cell<usize>,
    }

    impl Column {
        pub(super) fn new(pres: Vec<f64>, hght: Vec<f64>, tmpc: Vec<f64>, dwpc: Vec<f64>) -> Self {
            let lnp = pres.iter().map(|p| p.ln()).collect();
            let vtmp = (0..pres.len()).map(|i| virtemp(pres[i], tmpc[i], dwpc[i])).collect();
            Column { pres, lnp, hght, tmpc, dwpc, vtmp, hint: Cell::new(0) }
        }

        /// The first i (as sharprs scans from the surface) with pres[i] >= p >= pres[i + 1].
        fn bracket(&self, p: f64) -> Option<usize> {
            let n = self.pres.len();
            if n < 2 || p.is_nan() || p > self.pres[0] || p < self.pres[n - 1] {
                return None;
            }
            let mut i = self.hint.get().saturating_sub(1).min(n - 2);
            if self.pres[i] < p {
                i = 0;
            }
            while i + 2 < n && self.pres[i + 1] > p {
                i += 1;
            }
            self.hint.set(i);
            Some(i)
        }

        pub(super) fn interp(&self, p: f64, field: &[f64]) -> f64 {
            match self.bracket(p) {
                Some(i) => {
                    let (f0, f1) = (field[i], field[i + 1]);
                    let frac = (p.ln() - self.lnp[i]) / (self.lnp[i + 1] - self.lnp[i]);
                    f0 + (f1 - f0) * frac
                }
                None => f64::NAN,
            }
        }

        fn interp_pres_from_hght(&self, h: f64) -> f64 {
            if h.is_nan() {
                return f64::NAN;
            }
            for i in 0..self.hght.len() - 1 {
                let (h0, h1) = (self.hght[i], self.hght[i + 1]);
                if h >= h0 && h <= h1 {
                    let frac = (h - h0) / (h1 - h0);
                    return (self.lnp[i] + (self.lnp[i + 1] - self.lnp[i]) * frac).exp();
                }
            }
            f64::NAN
        }

        /// sharprs `most_unstable_level`: every hPa from `pbot` to `ptop`, the level whose parcel, lifted to its LCL
        /// and brought moist to 1000 hPa, is warmest.
        pub(super) fn most_unstable_level(&self, pbot: f64, ptop: f64) -> f64 {
            let mut best_pres = pbot;
            let mut best_val = f64::NEG_INFINITY;
            let mut p = pbot;
            while p >= ptop {
                let t = self.interp(p, &self.tmpc);
                let td = self.interp(p, &self.dwpc);
                if !t.is_nan() && !td.is_nan() {
                    let (p2, t2) = drylift(p, t, td);
                    let mt = wetlift(p2, t2, 1000.0);
                    if mt > best_val {
                        best_val = mt;
                        best_pres = p;
                    }
                }
                p -= 1.0;
            }
            best_pres
        }

        /// sharprs `parcelx` for the parcel (pres, tmpc, dwpc): (CAPE, CIN, LCL, LFC, EL) of its dominant layer,
        /// heights in the column's frame (m above its surface). With `top_m`: the positive area from the LCL to
        /// `top_m` (sharprs `b3km` for 3000 m) and all the negative area under it.
        pub(super) fn parcelx(&self, pres: f64, tmpc: f64, dwpc: f64, top_m: Option<f64>) -> (f64, f64, f64, f64, f64) {
            let n = self.pres.len();
            let top = n - 1;
            let mut pbot = self.pres[0];
            if pbot > pres {
                pbot = pres;
            }
            let mut totp = 0.0_f64;
            let mut negall = 0.0_f64;
            let mut layers = Layers::default();

            let (lcl_pres, lcl_temp) = drylift(pres, tmpc, dwpc);
            if !lcl_pres.is_finite() {
                return (0.0, 0.0, f64::NAN, f64::NAN, f64::NAN);
            }
            let lclpres = lcl_pres.min(self.pres[0]);
            let lclhght = self.interp(lclpres, &self.hght);

            let theta_parcel = theta(lcl_pres, lcl_temp, 1000.0);
            let blmr = mixratio(pres, dwpc);

            // Sub-LCL CIN at 1 hPa increments.
            {
                let mut p = pbot;
                let mut prev_tdef = f64::NAN;
                let mut prev_h = f64::NAN;
                while p >= lcl_pres - 1.0 {
                    let h = self.interp(p, &self.hght);
                    let env_theta = theta(p, self.interp(p, &self.tmpc), 1000.0);
                    let env_dwpt = self.interp(p, &self.dwpc);
                    let tv_env = if !env_dwpt.is_nan() { virtemp(p, env_theta, env_dwpt) } else { env_theta };
                    let pcl_t = virtemp(p, theta_parcel, temp_at_mixrat(blmr, p));
                    let tdef = (pcl_t - tv_env) / ctok(tv_env);
                    if !prev_tdef.is_nan() && !prev_h.is_nan() && !h.is_nan() {
                        let lyre = G * (prev_tdef + tdef) / 2.0 * (h - prev_h);
                        if lyre < 0.0 {
                            negall += lyre;
                        }
                    }
                    prev_tdef = tdef;
                    prev_h = h;
                    p -= 1.0;
                }
            }

            if pbot > lcl_pres {
                pbot = lcl_pres;
            }
            let capped_none = |negall: f64| (0.0, negall, lclhght, f64::NAN, f64::NAN);
            if pbot < self.pres[top] {
                return if top_m.is_some() { capped_none(negall) } else { (0.0, 0.0, lclhght, f64::NAN, f64::NAN) };
            }
            let Some(lptr) = self.pres.iter().position(|&pp| pp < pbot) else {
                return if top_m.is_some() { capped_none(negall) } else { (0.0, 0.0, lclhght, f64::NAN, f64::NAN) };
            };

            // The capped CAPE (sharprs b3km): zero when the LCL is at or above the cap.
            let h_cap = top_m;
            let mut b_cap = match h_cap {
                Some(h) if !(lclhght < h) => 0.0,
                _ => f64::NAN,
            };
            let mut neg_cap = f64::NAN;

            let mut pe1 = pbot;
            let mut h1 = self.interp(pe1, &self.hght);
            let mut te1 = self.interp(pe1, &self.vtmp);
            let mut tp1 = wetlift(lcl_pres, lcl_temp, pe1);
            let mut lyre: f64 = 0.0;
            let mut lfcpres = f64::NAN;
            let mut lfchght = f64::NAN;

            for i in lptr..n {
                let pe2 = self.pres[i];
                let h2 = self.hght[i];
                let te2 = self.vtmp[i];
                let tp2 = wetlift(pe1, tp1, pe2);
                let tdef1 = (virtemp(pe1, tp1, tp1) - te1) / ctok(te1);
                let tdef2 = (virtemp(pe2, tp2, tp2) - te2) / ctok(te2);
                let lyrlast = lyre;
                lyre = G * (tdef1 + tdef2) / 2.0 * (h2 - h1);
                if lyre > 0.0 {
                    totp += lyre;
                }
                if lyre < 0.0 {
                    negall += lyre;
                }
                let pelast = pe1;
                pe1 = pe2;
                te1 = te2;
                tp1 = tp2;

                let crosses_cap = matches!(h_cap, Some(hc) if b_cap.is_nan() && h1 <= hc && h2 >= hc);
                if let (true, Some(hc)) = (crosses_cap, h_cap) {
                    let pe3 = pelast;
                    let h3 = self.interp(pe3, &self.hght);
                    let te3 = self.interp(pe3, &self.vtmp);
                    let tp3 = wetlift(pe1, tp1, pe3);
                    b_cap = if lyre > 0.0 { totp - lyre } else { totp };
                    neg_cap = if lyre < 0.0 { negall - lyre } else { negall };
                    let pe4 = self.interp_pres_from_hght(hc);
                    if !pe4.is_nan() {
                        let te2f = self.interp(pe4, &self.vtmp);
                        let tp2f = wetlift(pe3, tp3, pe4);
                        let tdef3 = (virtemp(pe3, tp3, tp3) - te3) / ctok(te3);
                        let tdef2f = (virtemp(pe4, tp2f, tp2f) - te2f) / ctok(te2f);
                        let lyrf = G * (tdef3 + tdef2f) / 2.0 * (hc - h3);
                        if lyrf > 0.0 {
                            b_cap += lyrf;
                        } else {
                            neg_cap += lyrf;
                        }
                    }
                }

                h1 = h2;

                // LFC possibility
                if lyre >= 0.0 && lyrlast <= 0.0 {
                    let mut lfc_now = false;
                    let tp3 = tp1;
                    let pe3 = pelast;
                    let wl = wetlift(pe1, tp3, pe3);
                    if self.interp(pe3, &self.vtmp) < virtemp(pe3, wl, wl) {
                        lfcpres = pe3;
                        lfchght = self.interp(pe3, &self.hght);
                        lfc_now = true;
                    } else {
                        let mut pe3s = pe3;
                        loop {
                            if pe3s <= 0.0 {
                                break;
                            }
                            let wl2 = wetlift(pe1, tp3, pe3s);
                            if self.interp(pe3s, &self.vtmp) < virtemp(pe3s, wl2, wl2) {
                                lfcpres = pe3s;
                                lfchght = self.interp(pe3s, &self.hght);
                                lfc_now = true;
                                break;
                            }
                            pe3s -= 5.0;
                        }
                    }
                    if !lfcpres.is_nan() && lfcpres >= lclpres {
                        lfcpres = lclpres;
                        lfchght = lclhght;
                    }
                    if lfc_now {
                        layers.lfc(lfcpres, lfchght, totp - lyre.max(0.0), negall - lyre.min(0.0));
                    }
                }

                // EL possibility
                if lyre <= 0.0 && lyrlast >= 0.0 {
                    let tp3 = tp1;
                    let mut pe3 = pelast;
                    loop {
                        let wl = wetlift(pe1, tp3, pe3);
                        if self.interp(pe3, &self.vtmp) >= virtemp(pe3, wl, wl) {
                            break;
                        }
                        pe3 -= 5.0;
                        if pe3 <= 0.0 {
                            break;
                        }
                    }
                    layers.el(pe3, self.interp(pe3, &self.hght), totp);
                }
            }

            let dominant = layers.dominant(self.pres[top], self.hght[top], totp);
            let (lfc_h, el_h) = match &dominant {
                Some(layer) => (layer.lfchght, layer.elhght),
                None => (f64::NAN, f64::NAN),
            };
            if h_cap.is_some() {
                // The column ends under the cap: everything it holds.
                let b = if b_cap.is_nan() { totp } else { b_cap };
                let c = if neg_cap.is_nan() { negall } else { neg_cap };
                return (b, c, lclhght, lfc_h, el_h);
            }
            match dominant {
                Some(layer) => (layer.cape, layer.cin, lclhght, layer.lfchght, layer.elhght),
                None => (0.0, 0.0, lclhght, f64::NAN, f64::NAN),
            }
        }
    }
}

// =============================================================================
// Saturation / Moisture Functions
// =============================================================================

/// Saturation vapor pressure (hPa) using Bolton (1980) formula.
/// Input: temperature in Celsius.
pub fn saturation_vapor_pressure(t_c: f64) -> f64 {
    6.112 * ((17.67 * t_c) / (t_c + 243.5)).exp()
}

/// Dewpoint (Celsius) from temperature (Celsius) and relative humidity (%).
/// Uses the Magnus formula inverted.
pub fn dewpoint_from_rh(t_c: f64, rh: f64) -> f64 {
    let rh_frac = rh / 100.0;
    let es = saturation_vapor_pressure(t_c);
    let e = rh_frac * es;
    // Invert Bolton: Td = 243.5 * ln(e/6.112) / (17.67 - ln(e/6.112))
    let ln_ratio = (e / 6.112).ln();
    243.5 * ln_ratio / (17.67 - ln_ratio)
}

// =============================================================================
// Potential Temperature Functions
// =============================================================================

/// Equivalent potential temperature (K) using Bolton (1980) formula.
/// p_hpa: pressure (hPa), t_c: temperature (C), td_c: dewpoint (C).
pub fn equivalent_potential_temperature(p_hpa: f64, t_c: f64, td_c: f64) -> f64 {
    let t_k = t_c + ZEROCNK;
    let td_k = td_c + ZEROCNK;
    // Bolton LCL temperature (Bolton 1980 eq 15)
    let t_lcl = 56.0 + 1.0 / (1.0 / (td_k - 56.0) + (t_k / td_k).ln() / 800.0);
    // Vapor pressure and mixing ratio at dewpoint (kg/kg)
    let e = saturation_vapor_pressure(td_c);
    let r = EPS * e / (p_hpa - e);
    // Bolton (1980) eq 39 (matches MetPy's implementation)
    // theta_DL = T * (1000/(p-e))^kappa * (T/T_L)^(0.28*r)
    let theta_dl = t_k * (1000.0 / (p_hpa - e)).powf(ROCP) * (t_k / t_lcl).powf(0.28 * r);
    // theta_E = theta_DL * exp((3036/T_L - 1.78) * r * (1 + 0.448*r))
    theta_dl * ((3036.0 / t_lcl - 1.78) * r * (1.0 + 0.448 * r)).exp()
}

/// Wet bulb temperature (Celsius) using iterative Normand's rule.
/// p_hpa: pressure (hPa), t_c: temperature (C), td_c: dewpoint (C).
pub fn wet_bulb_temperature(p_hpa: f64, t_c: f64, td_c: f64) -> f64 {
    // Lift parcel to LCL, then descend moist adiabatically
    let (p_lcl, t_lcl) = drylift(p_hpa, t_c, td_c);
    // theta_m for the moist descent
    let theta_c = t_lcl + ZEROCNK;
    let theta_sfc = theta_c * ((1000.0 / p_lcl).powf(ROCP));
    let theta_start_c = theta_sfc - ZEROCNK;
    let thetam = theta_start_c - wobf(theta_start_c) + wobf(t_lcl);
    // Descend moist adiabatically from LCL to original pressure
    satlift(p_hpa, thetam)
}

/// Wet bulb potential temperature (K) from pressure (hPa), temp (C), dewpoint (C).
/// Computed by finding the wet bulb temperature, then computing its potential temperature
/// along the moist adiabat to 1000 hPa.
pub fn wet_bulb_potential_temperature(p_hpa: f64, t_c: f64, td_c: f64) -> f64 {
    // Lift to LCL, then descend moist adiabatically to 1000 hPa
    let (p_lcl, t_lcl) = drylift(p_hpa, t_c, td_c);
    let theta_c = t_lcl + ZEROCNK;
    let theta_sfc = theta_c * ((1000.0 / p_lcl).powf(ROCP));
    let theta_start_c = theta_sfc - ZEROCNK;
    let thetam = theta_start_c - wobf(theta_start_c) + wobf(t_lcl);
    let tw_1000 = satlift(1000.0, thetam);
    tw_1000 + ZEROCNK
}

// =============================================================================
// Lifted / Parcel Functions
// =============================================================================

/// Lift a parcel and compute parcel temperature at each level.
/// Returns parcel virtual temperature profile above LCL via moist adiabat.
fn lift_parcel_profile(p_prof: &[f64], t_prof: &[f64], td_prof: &[f64]) -> (f64, f64, Vec<f64>) {
    // Use surface-based parcel
    let p_sfc = p_prof[0];
    let t_sfc = t_prof[0];
    let td_sfc = td_prof[0];

    let (p_lcl, t_lcl) = drylift(p_sfc, t_sfc, td_sfc);

    // Compute thetam for moist ascent
    let theta_k = (t_lcl + ZEROCNK) * ((1000.0 / p_lcl).powf(ROCP));
    let theta_c = theta_k - ZEROCNK;
    let thetam = theta_c - wobf(theta_c) + wobf(t_lcl);

    // Compute parcel Tv at each level
    let mut parcel_tv = Vec::with_capacity(p_prof.len());
    let theta_dry_k = (t_sfc + ZEROCNK) * ((1000.0 / p_sfc).powf(ROCP));
    let r_parcel = mixratio(p_sfc, td_sfc);

    for i in 0..p_prof.len() {
        let p = p_prof[i];
        if p > p_lcl {
            // Below LCL: dry adiabat
            let t_parc_k = theta_dry_k * ((p / 1000.0).powf(ROCP));
            let t_parc = t_parc_k - ZEROCNK;
            let tv = (t_parc + ZEROCNK) * (1.0 + 0.61 * (r_parcel / 1000.0)) - ZEROCNK;
            parcel_tv.push(tv);
        } else {
            // Above LCL: moist adiabat
            let t_parc = satlift(p, thetam);
            let tv = virtual_temp(t_parc, p, t_parc);
            parcel_tv.push(tv);
        }
    }

    (p_lcl, t_lcl, parcel_tv)
}

/// Equilibrium Level (EL).
/// Returns Option<(pressure_hPa, temperature_C)> of the EL.
/// Profiles should be surface-first, decreasing pressure.
pub fn el(p_profile: &[f64], t_profile: &[f64], td_profile: &[f64]) -> Option<(f64, f64)> {
    let (p_lcl, _t_lcl, parcel_tv) = lift_parcel_profile(p_profile, t_profile, td_profile);

    let mut found_positive = false;
    let mut last_el: Option<(f64, f64)> = None;

    for i in 1..p_profile.len() {
        if p_profile[i] > p_lcl {
            continue;
        }
        let tv_env_prev = virtual_temp(t_profile[i - 1], p_profile[i - 1], td_profile[i - 1]);
        let tv_env = virtual_temp(t_profile[i], p_profile[i], td_profile[i]);
        let buoy_prev = parcel_tv[i - 1] - tv_env_prev;
        let buoy = parcel_tv[i] - tv_env;

        if buoy > 0.0 {
            found_positive = true;
        }

        if found_positive && buoy_prev > 0.0 && buoy <= 0.0 {
            let frac = (0.0 - buoy_prev) / (buoy - buoy_prev);
            let p_el = p_profile[i - 1] + frac * (p_profile[i] - p_profile[i - 1]);
            let t_el = t_profile[i - 1] + frac * (t_profile[i] - t_profile[i - 1]);
            last_el = Some((p_el, t_el));
        }
    }

    last_el
}
