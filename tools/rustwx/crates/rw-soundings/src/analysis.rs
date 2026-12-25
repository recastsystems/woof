//! Column -> rustwx-sounding `SoundingColumn` contract -> sharppyrs analysis,
//! with the user's analysis options (parcel depths, user parcel, storm
//! motion). All numerics are sharprs/sharppyrs; this module only selects
//! which of their functions run.
//!
//! ECAPE / NCAPE: never offered and never computed
//! (`DerivedParams::compute_without_ecape`); never serialised, and the two
//! table cells are always blanked by the renderer.

use rustwx_sounding::{SoundingColumn, SoundingMetadata};
use serde_json::{Value, json};
use sharppyrs::sharprs;
use sharprs::params::cape::{ParcelResult, ParcelType as SP, define_parcel};

use crate::store::{RawColumn, Res};

const MS_TO_KT: f64 = 1.943_844_492_440_604_7;
const PRESSURE_EPSILON_HPA: f64 = 0.1;
const HEIGHT_EPSILON_M: f64 = 1.0;

/// Storm-motion choice. The two Bunkers movers are the maps' ([`map_movers`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StormMotion {
    /// The cyclonic supercell's: the right mover, and the left mover south of the equator.
    Cyclonic,
    Brm,
    Blm,
    Mean06,
    Mean06Npw,
    CorfidiUp,
    CorfidiDown,
    NonParcelBunkers,
    User { dir_deg: f64, spd_kt: f64 },
}

impl StormMotion {
    pub fn parse(s: &str, dir: Option<f64>, spd: Option<f64>) -> Res<Self> {
        Ok(match s {
            "" => StormMotion::Cyclonic,
            "brm" | "bunkers_right" | "bunkers_rm" => StormMotion::Brm,
            "blm" | "bunkers_left" | "bunkers_lm" => StormMotion::Blm,
            "mean06" | "mean_0_6km" | "mean_wind" => StormMotion::Mean06,
            "mean06npw" | "mean_0_6km_npw" | "mean_wind_npw" => StormMotion::Mean06Npw,
            "corfidi_up" | "upshear" => StormMotion::CorfidiUp,
            "corfidi_down" | "corfidi_dn" | "downshear" => StormMotion::CorfidiDown,
            "bunkers_np" | "nonparcel_bunkers" => StormMotion::NonParcelBunkers,
            "user" => StormMotion::User {
                dir_deg: dir.ok_or("sm=user needs sm_dir (deg, direction FROM)")?,
                spd_kt: spd.ok_or("sm=user needs sm_spd (kt)")?,
            },
            other => return Err(format!("unknown sm '{other}'")),
        })
    }
    pub fn label(&self) -> String {
        match self {
            StormMotion::Cyclonic | StormMotion::Brm => "Bunkers Right".into(),
            StormMotion::Blm => "Bunkers Left".into(),
            StormMotion::Mean06 => "0-6 km Mean".into(),
            StormMotion::Mean06Npw => "0-6 km Mean (npw)".into(),
            StormMotion::CorfidiUp => "Corfidi Up".into(),
            StormMotion::CorfidiDown => "Corfidi Down".into(),
            StormMotion::NonParcelBunkers => "Bunkers Right (non-parcel)".into(),
            StormMotion::User { .. } => "User storm motion".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct AnalysisOpts {
    pub ml_depth_hpa: f64,
    pub mu_depth_hpa: f64,
    /// (pres hPa, T C, Td C), each defaulting to the surface value:
    /// replaces the FCST parcel slot.
    pub user_parcel: Option<(Option<f64>, Option<f64>, Option<f64>)>,
    pub storm_motion: StormMotion,
}

impl Default for AnalysisOpts {
    fn default() -> Self {
        AnalysisOpts {
            ml_depth_hpa: 100.0,
            mu_depth_hpa: 300.0,
            user_parcel: None,
            storm_motion: StormMotion::Cyclonic,
        }
    }
}

pub struct Analysis {
    pub column: SoundingColumn,
    pub prof: sharppyrs::Profile,
    pub derived: sharppyrs::DerivedParams,
    pub notes: Vec<String>,
    /// Some(label) when the storm motion is not the default Bunkers right.
    pub sm_label: Option<String>,
    pub user_parcel: bool,
}

/// Build the bridge column from a raw column. Same convention as rw-ui
/// `skewt::build_sounding_column` (production `wxprofile_sounding_render`):
/// start at the model surface (psfc / orography / 2 m T,Td / 10 m wind),
/// drop levels at or below it (p >= psfc - 0.1 hPa or z <= orog + 1 m),
/// keep p strictly decreasing and z strictly increasing, clamp Td <= T,
/// drop non-finite levels. Omega is carried when every kept level has it.
pub fn to_column(raw: &RawColumn, meta: SoundingMetadata) -> Res<SoundingColumn> {
    let mut c = SoundingColumn {
        pressure_hpa: vec![],
        height_m_msl: vec![],
        temperature_c: vec![],
        dewpoint_c: vec![],
        u_ms: vec![],
        v_ms: vec![],
        omega_pa_s: vec![],
        metadata: meta,
    };
    let s = &raw.sfc;
    let mut omega = vec![];
    let mut push =
        |c: &mut SoundingColumn, p: f64, z: f64, t: f64, td: f64, u: f64, v: f64, om: f64| {
            if ![p, z, t, td, u, v].iter().all(|x| x.is_finite()) {
                return;
            }
            if let (Some(lp), Some(lz)) = (c.pressure_hpa.last(), c.height_m_msl.last())
                && (p >= *lp || z <= *lz)
            {
                return;
            }
            c.pressure_hpa.push(p);
            c.height_m_msl.push(z);
            c.temperature_c.push(t);
            c.dewpoint_c.push(td.min(t));
            c.u_ms.push(u);
            c.v_ms.push(v);
            omega.push(om);
        };
    push(
        &mut c,
        s.psfc_hpa,
        s.orog_m,
        s.t2_c,
        s.td2_c,
        s.u10,
        s.v10,
        f64::NAN,
    );
    if c.pressure_hpa.is_empty() {
        return Err(
            "surface anchor (psfc / orography / 2 m / 10 m) is missing at this point".into(),
        );
    }
    // A level that is the surface anchor itself (a native column whose lowest level is its anchor) carries the
    // anchor's own omega.
    let mut anchor_omega = f64::NAN;
    for k in 0..raw.levels() {
        if raw.p[k] >= s.psfc_hpa - PRESSURE_EPSILON_HPA || raw.z[k] <= s.orog_m + HEIGHT_EPSILON_M
        {
            if anchor_omega.is_nan()
                && (raw.p[k] - s.psfc_hpa).abs() <= PRESSURE_EPSILON_HPA
                && (raw.z[k] - s.orog_m).abs() <= HEIGHT_EPSILON_M
            {
                anchor_omega = raw.omega.get(k).copied().unwrap_or(f64::NAN);
            }
            continue;
        }
        push(
            &mut c,
            raw.p[k],
            raw.z[k],
            raw.t[k],
            raw.td[k],
            raw.u[k],
            raw.v[k],
            raw.omega.get(k).copied().unwrap_or(f64::NAN),
        );
    }
    // omega meter: the surface row carries the anchor level's own omega when the
    // anchor is a model level, else the first level's value, so the column stays
    // rectangular; only when the levels have it.
    if omega.iter().skip(1).all(|x| x.is_finite()) && omega.len() > 1 {
        omega[0] = if anchor_omega.is_finite() { anchor_omega } else { omega[1] };
        c.omega_pa_s = omega;
    }
    if c.len() < 2 {
        return Err(format!(
            "only {} usable level(s) above the surface",
            c.len()
        ));
    }
    c.validate().map_err(|e| e.to_string())?;
    Ok(c)
}

fn lift(prof: &sharppyrs::Profile, t: SP) -> ParcelResult {
    let cp = sharppyrs::extras::cape_profile(&prof.inner);
    sharppyrs::extras::parcelx_sharppy(&cp, &define_parcel(&cp, t), None, None)
}

/// The two Bunkers movers (right u, v, left u, v; kt) as every map and point sounding of the run takes them: the
/// 0-6 km mean wind by height (Bunkers et al. 2000), 7.5 m/s either side of the 0-0.5 to 5.5-6 km shear, from the
/// 10 m wind at the ground up (wrf-core `bunkers_storm_motion`). `None` for a column that stops under 6 km, which
/// keeps SHARPpy's.
///
/// THE DEFECT THIS FIXES (3.0.19): the sounding took SHARPpy's parcel-based motion, whose layer follows the most
/// unstable parcel, and the maps this one, so a sounding's helicity was not the map's at its point (0-3 km, one column
/// of a global run: +33 m2/s2 by the maps' motion, -37 by the sounding's).
fn map_movers(column: &SoundingColumn) -> Option<(f64, f64, f64, f64)> {
    let ground = *column.height_m_msl.first()?;
    let agl: Vec<f64> = column.height_m_msl.iter().map(|z| z - ground).collect();
    if agl.len() < 3 || *agl.last()? < 6000.0 {
        return None;
    }
    let (right, left, _) = wrf_core::met::wind::bunkers_storm_motion(&column.u_ms, &column.v_ms, &agl);
    let kt = [right.0, right.1, left.0, left.1].map(|x| x * MS_TO_KT);
    kt.iter().all(|x| x.is_finite()).then_some((kt[0], kt[1], kt[2], kt[3]))
}

/// Run sharppyrs on the column with the requested analysis options.
pub fn analyze(column: SoundingColumn, opts: &AnalysisOpts) -> Res<Analysis> {
    let wspd: Vec<f64> = column
        .u_ms
        .iter()
        .zip(&column.v_ms)
        .map(|(u, v)| u.hypot(*v) * MS_TO_KT)
        .collect();
    let wdir: Vec<f64> = column
        .u_ms
        .iter()
        .zip(&column.v_ms)
        .map(|(u, v)| (-u).atan2(-v).to_degrees().rem_euclid(360.0))
        .collect();
    let mut prof = sharppyrs::Profile::new(sharppyrs::SoundingData {
        pres: column.pressure_hpa.clone(),
        hght: column.height_m_msl.clone(),
        tmpc: column.temperature_c.clone(),
        dwpc: column.dewpoint_c.clone(),
        wdir,
        wspd,
        omeg: (!column.omega_pa_s.is_empty()).then(|| column.omega_pa_s.clone()),
        latitude: column.metadata.latitude_deg,
        longitude: column.metadata.longitude_deg,
        missing: None,
    })
    .ok_or("sharppyrs rejected the sounding profile")?;
    if let Some(movers) = map_movers(&column) {
        prof.srwind = movers;
        if prof.ebotm.is_finite() && prof.etopm.is_finite() {
            let (u, v) = prof.storm();
            prof.right_esrh = prof.cyclonic() * sharppyrs::extras::helicity(&prof.inner, prof.ebotm, prof.etopm, u, v).0;
        }
    }
    let mut notes = vec![];
    if (opts.ml_depth_hpa - 100.0).abs() > 1e-9 {
        prof.mlpcl = lift(
            &prof,
            SP::MixedLayer {
                depth_hpa: opts.ml_depth_hpa,
            },
        );
        notes.push(format!(
            "ML parcel uses a {:.0} hPa mixed layer",
            opts.ml_depth_hpa
        ));
    }
    if (opts.mu_depth_hpa - 300.0).abs() > 1e-9 {
        prof.mupcl = lift(
            &prof,
            SP::MostUnstable {
                depth_hpa: opts.mu_depth_hpa,
            },
        );
        notes.push(format!(
            "MU parcel searched over the lowest {:.0} hPa; effective inflow layer stays SHARPpy's (MU 300 hPa)",
            opts.mu_depth_hpa
        ));
    }
    let user_parcel = opts.user_parcel.is_some();
    if let Some((p, t, td)) = opts.user_parcel {
        let sfc = prof.inner.sfc;
        let p = p.unwrap_or(prof.inner.pres[sfc]);
        let t = t.unwrap_or(prof.inner.tmpc[sfc]);
        let td = td.unwrap_or(prof.inner.dwpc[sfc]);
        prof.fcstpcl = lift(
            &prof,
            SP::UserDefined {
                pres: p,
                tmpc: t,
                dwpc: td,
            },
        );
        notes.push(format!(
            "FCST parcel row holds the user parcel {p:.0} hPa {t:.1}/{td:.1} C"
        ));
    }
    let mut sm_label = None;
    if opts.storm_motion == StormMotion::Brm && prof.storm_left {
        prof.storm_left = false;
        if prof.ebotm.is_finite() && prof.etopm.is_finite() {
            let (u, v) = prof.storm();
            prof.right_esrh = prof.cyclonic() * sharppyrs::extras::helicity(&prof.inner, prof.ebotm, prof.etopm, u, v).0;
        }
        notes.push("storm motion Bunkers Right, as asked; south of the equator the cyclonic supercell is the left mover".into());
    } else if !matches!(opts.storm_motion, StormMotion::Cyclonic | StormMotion::Brm) {
        let inner = &prof.inner;
        let sfc_p = inner.sfc_pressure();
        let p6 = inner.pres_at_height(inner.to_msl(6000.0));
        let (lu, lv) = (prof.srwind.2, prof.srwind.3);
        let uv: Option<(f64, f64)> = match opts.storm_motion {
            StormMotion::Blm => Some((lu, lv)),
            StormMotion::Mean06 => sharprs::winds::mean_wind(inner, sfc_p, p6, -1.0, 0.0, 0.0).ok(),
            StormMotion::Mean06Npw => {
                sharprs::winds::mean_wind_npw(inner, sfc_p, p6, -1.0, 0.0, 0.0).ok()
            }
            StormMotion::CorfidiUp => sharprs::winds::corfidi_mcs_motion(inner)
                .ok()
                .map(|c| (c.0, c.1)),
            StormMotion::CorfidiDown => sharprs::winds::corfidi_mcs_motion(inner)
                .ok()
                .map(|c| (c.2, c.3)),
            StormMotion::NonParcelBunkers => sharprs::winds::non_parcel_bunkers_motion(inner)
                .ok()
                .map(|c| (c.0, c.1)),
            StormMotion::User { dir_deg, spd_kt } => {
                let r = dir_deg.to_radians();
                Some((-spd_kt * r.sin(), -spd_kt * r.cos()))
            }
            StormMotion::Cyclonic | StormMotion::Brm => None,
        };
        let (u, v) = uv.ok_or("storm motion could not be computed for this profile")?;
        prof.srwind.0 = u;
        prof.srwind.1 = v;
        prof.storm_left = false;
        if prof.ebotm.is_finite() && prof.etopm.is_finite() {
            prof.right_esrh = prof.cyclonic()
                * sharppyrs::extras::helicity(&prof.inner, prof.ebotm, prof.etopm, u, v).0;
        }
        sm_label = Some(opts.storm_motion.label());
        notes.push(format!(
            "storm motion {} drives SRH/SR winds and is drawn in the Bunkers-right slot",
            opts.storm_motion.label()
        ));
    }
    // Never ECAPE: the family is neither shown nor computed.
    let derived = sharppyrs::DerivedParams::compute_without_ecape(&prof);
    Ok(Analysis {
        column,
        prof,
        derived,
        notes,
        sm_label,
        user_parcel,
    })
}

fn f(v: f64) -> Value {
    if v.is_finite() {
        json!((v * 1000.0).round() / 1000.0)
    } else {
        Value::Null
    }
}

fn parcel_json(p: &ParcelResult, _prof: &sharppyrs::Profile) -> Value {
    // sharprs parcel heights (lclhght, lfchght, elhght, mplhght) are already AGL (params/cape.rs)
    let agl = |h: f64| h;
    json!({
        "lpl_hpa": f(p.pres), "lpl_t_c": f(p.tmpc), "lpl_td_c": f(p.dwpc),
        "cape_jkg": f(p.bplus), "cin_jkg": f(p.bminus),
        "lcl_hpa": f(p.lclpres), "lcl_m_agl": f(agl(p.lclhght)),
        "lfc_hpa": f(p.lfcpres), "lfc_m_agl": f(agl(p.lfchght)),
        "el_hpa": f(p.elpres), "el_m_agl": f(agl(p.elhght)),
        "mpl_hpa": f(p.mplpres), "mpl_m_agl": f(agl(p.mplhght)),
        "li500_c": f(p.li5), "li300_c": f(p.li3), "limax_c": f(p.limax),
        "cape_0_3km_jkg": f(p.b3km), "cape_0_6km_jkg": f(p.b6km), "cape_frz_jkg": f(p.bfzl),
        "cap_c": f(p.cap), "cap_hpa": f(p.cappres),
    })
}

fn comp(c: (f64, f64)) -> Value {
    json!({"u_kt": f(c.0), "v_kt": f(c.1), "dir_deg": f((-c.0).atan2(-c.1).to_degrees().rem_euclid(360.0)), "spd_kt": f(c.0.hypot(c.1))})
}
fn vect(c: (f64, f64)) -> Value {
    json!({"dir_deg": f(c.0), "spd_kt": f(c.1)})
}

/// Full JSON of an analysis (no ECAPE / NCAPE anywhere).
pub fn analysis_json(a: &Analysis) -> Value {
    let p = &a.prof;
    let d = &a.derived;
    let inner = &p.inner;
    let levels: Vec<Value> = (0..inner.pres.len())
        .map(|i| {
            json!([
                f(inner.pres[i]),
                f(inner.hght[i]),
                f(inner.to_agl(inner.hght[i])),
                f(inner.tmpc[i]),
                f(inner.dwpc[i]),
                f(inner.wetbulb.get(i).copied().unwrap_or(f64::NAN)),
                f(inner.vtmp.get(i).copied().unwrap_or(f64::NAN)),
                f(inner.thetae.get(i).copied().unwrap_or(f64::NAN)),
                f(inner.relh.get(i).copied().unwrap_or(f64::NAN)),
                f(inner.wdir[i]),
                f(inner.wspd[i]),
                f(inner.omeg.get(i).copied().unwrap_or(f64::NAN))
            ])
        })
        .collect();
    let hodo: Vec<Value> = (0..inner.pres.len())
        .filter(|&i| inner.u[i].is_finite() && inner.v[i].is_finite())
        .map(|i| json!([f(inner.to_agl(inner.hght[i])), f(inner.u[i]), f(inner.v[i])]))
        .collect();
    json!({
        "profile": {
            "columns": ["p_hpa","z_m_msl","z_m_agl","t_c","td_c","tw_c","tv_c","thetae_k","rh_pct","wdir_deg","wspd_kt","omega_pa_s"],
            "levels": levels,
            "surface_hpa": f(inner.sfc_pressure()),
            "elevation_m": f(inner.hght[inner.sfc]),
            "lat": f(p.latitude()),
            "lon": f(a.column.metadata.longitude_deg.unwrap_or(f64::NAN)),
        },
        "parcels": {
            "sb": parcel_json(&p.sfcpcl, p),
            (if a.user_parcel { "user" } else { "fcst" }): parcel_json(&p.fcstpcl, p),
            "mu": parcel_json(&p.mupcl, p),
            "ml": parcel_json(&p.mlpcl, p),
        },
        "effective_inflow": {"bottom_hpa": f(p.ebottom), "top_hpa": f(p.etop), "bottom_m_agl": f(p.ebotm), "top_m_agl": f(p.etopm), "esrh_m2s2": f(p.right_esrh)},
        "storm_motion": {
            "label": a.sm_label.clone().unwrap_or_else(|| if p.storm_left { "Bunkers Left" } else { "Bunkers Right" }.into()),
            "right": comp((p.srwind.0, p.srwind.1)),
            "left": comp((p.srwind.2, p.srwind.3)),
            "corfidi_up": comp(d.corfidi_up), "corfidi_down": comp(d.corfidi_dn),
        },
        "hodograph": {"columns": ["z_m_agl","u_kt","v_kt"], "points": hodo},
        "dcape_jkg": f(p.dcape),
        "max_lapse_2_6km": {"c_per_km": f(p.max_lapse_rate_2_6.0), "pbot_hpa": f(p.max_lapse_rate_2_6.1), "ptop_hpa": f(p.max_lapse_rate_2_6.2)},
        "thermo": {
            "pwat_in": f(d.pwat), "k_index": f(d.k_idx), "tei": f(d.tei), "esp": f(d.esp), "mmp": f(d.mmp), "wndg": f(d.wndg),
            "dcp": f(d.dcp), "mburst": f(d.mburst), "sweat": f(d.sweat), "dcape_jkg": f(d.dcape), "downrush_t_f": f(d.drush_f),
            "mean_mixr_gkg": f(d.mean_mixr), "low_rh_pct": f(d.low_rh), "mid_rh_pct": f(d.mid_rh), "total_totals": f(d.totals_totals),
            "convective_t_f": f(d.conv_t_f), "max_t_f": f(d.max_t_f), "thetae_diff_k": f(d.thetae_diff),
            "lapse_0_3km": f(d.lapserate_3km), "lapse_3_6km": f(d.lapserate_3_6km), "lapse_850_500": f(d.lapserate_850_500),
            "lapse_700_500": f(d.lapserate_700_500), "lapse_sfc_500m": f(d.lapserate_sfc_500m), "lapse_sfc_1km": f(d.lapserate_sfc_1km),
            "wbz_m_agl": f(d.wbz_height), "hgz_cape_jkg": f(d.hgz_cape), "cape_0_3km_jkg": f(d.cape_0_3km), "cape_0_6km_jkg": f(d.cape_0_6km),
        },
        "kinematics": {
            "srh_0_500m": f(d.srh500), "srh_0_1km": f(d.srh1km), "srh_0_3km": f(d.srh3km), "esrh": f(d.right_esrh),
            "shear_0_500m": comp(d.sfc_500m_shear), "shear_0_1km": comp(d.sfc_1km_shear), "shear_0_3km": comp(d.sfc_3km_shear),
            "shear_0_6km": comp(d.sfc_6km_shear), "shear_0_8km": comp(d.sfc_8km_shear), "shear_effective": comp(d.eff_shear),
            "ebwd": comp(d.ebwd), "shear_lcl_el": comp(d.lcl_el_shear),
            "mean_wind_0_500m": comp(d.mean_wind_sfc_500m), "mean_wind_0_1km": vect(d.mean_1km), "mean_wind_0_3km": vect(d.mean_3km),
            "mean_wind_0_6km": vect(d.mean_6km), "mean_wind_0_8km": vect(d.mean_8km), "mean_wind_effective": comp(d.mean_eff),
            "mean_wind_ebw": comp(d.mean_ebw), "mean_wind_lcl_el": vect(d.mean_lcl_el),
            "srw_0_500m": comp(d.srw_sfc_500m), "srw_0_1km": vect(d.srw_1km), "srw_0_3km": vect(d.srw_3km), "srw_0_6km": vect(d.srw_6km),
            "srw_0_8km": vect(d.srw_8km), "srw_4_6km": vect(d.srw_4_6km), "srw_effective": comp(d.srw_eff), "srw_ebw": comp(d.srw_ebw),
            "srw_lcl_el": vect(d.srw_lcl_el), "wind_1km": vect(d.wind1km), "wind_6km": vect(d.wind6km),
            "critical_angle_deg": f(d.right_critical_angle), "brn_shear": f(d.brnshear),
        },
        "severe": {
            "stp_cin": f(d.stp_cin), "stp_fixed": f(d.stp_fixed), "scp_right": f(if p.storm_left { d.left_scp } else { d.right_scp }), "scp_left": f(if p.storm_left { d.right_scp } else { d.left_scp }),
            "ship": f(d.ship), "sig_severe": f(d.sig_severe), "ehi_0_1km": f(d.ehi_0_1km), "ehi_0_3km": f(d.ehi_0_3km),
            "vgp": f(d.vgp), "peskov": f(d.peskov), "mcs_index": f(d.mcs_index), "lrghail": f(d.lrghail), "lscp": f(d.lscp),
            "nstp": f(d.nstp), "moshe": f(d.modified_sherbe),
        },
        "notes": a.notes,
    })
}

/// Compact per-member summary row (for spaghetti / plumes tables).
pub fn summary_json(a: &Analysis) -> Value {
    let p = &a.prof;
    let d = &a.derived;
    json!({
        "sbcape": f(p.sfcpcl.bplus), "sbcin": f(p.sfcpcl.bminus), "mlcape": f(p.mlpcl.bplus), "mlcin": f(p.mlpcl.bminus),
        "mucape": f(p.mupcl.bplus), "mllcl_m": f(p.mlpcl.lclhght),
        "srh01": f(d.srh1km), "srh03": f(d.srh3km), "esrh": f(d.right_esrh), "shear06_kt": f(d.sfc_6km_shear.0.hypot(d.sfc_6km_shear.1)),
        "ebwd_kt": f(d.ebwd.0.hypot(d.ebwd.1)), "stp_cin": f(d.stp_cin), "stp_fixed": f(d.stp_fixed), "scp": f(d.right_scp),
        "ship": f(d.ship), "pwat_in": f(d.pwat), "dcape": f(d.dcape), "lapse_700_500": f(d.lapserate_700_500),
    })
}

/// The indices whose spread across the members stands beside an ensemble's tables: [`summary_json`]'s key, the words,
/// the unit and the decimals drawn.
pub const MEMBER_INDICES: [(&str, &str, &str, usize); 5] = [
    ("mlcape", "ML CAPE", "J/kg", 0),
    ("srh01", "SRH 0-1 km", "m2/s2", 0),
    ("shear06_kt", "Shear 0-6 km", "kt", 0),
    ("scp", "Supercell Comp", "", 1),
    ("stp_cin", "STP (cin)", "", 1),
];

/// One index across the members: the 10th, 50th and 90th percentile, the mean and the members that have a value.
#[derive(Clone, Debug)]
pub struct MemberSpread {
    pub key: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    pub decimals: usize,
    pub p10: f64,
    pub p50: f64,
    pub p90: f64,
    pub mean: f64,
    pub members: usize,
}

/// Each of [`MEMBER_INDICES`] across the members' own soundings.
///
/// THE BREAKAGE THIS CLOSES: an ensemble's tables hold the indices of the averaged profile. With members split between
/// storm air and cold outflow that profile has almost no CAPE: 35.7N 98.1W, 23 Dec 2026 01Z, 126 J/kg in the table where
/// the members' own values average 488 and five of the ten have 730 or more. Nothing on the picture said so.
pub fn member_spread(members: &[Value]) -> Vec<MemberSpread> {
    MEMBER_INDICES
        .iter()
        .map(|&(key, label, unit, decimals)| {
            let mut v: Vec<f64> = members.iter().filter_map(|m| m[key].as_f64()).filter(|x| x.is_finite()).collect();
            let mut at = |q: f64| crate::store::percentile(&mut v, q);
            let (p10, p50, p90) = (at(10.0), at(50.0), at(90.0));
            let mean = if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
            MemberSpread { key, label, unit, decimals, p10, p50, p90, mean, members: v.len() }
        })
        .collect()
}

/// [`member_spread`] for the picture's JSON, by the index's key.
pub fn member_spread_json(rows: &[MemberSpread]) -> Value {
    Value::Object(rows.iter().map(|r| (r.key.to_string(),
        json!({"p10": f(r.p10), "p50": f(r.p50), "p90": f(r.p90), "mean": f(r.mean), "members": r.members}))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Sfc;
    /// 35.70N 98.11W, 23 Dec 2026 01Z: the ten members' own mixed-layer CAPE. The table's 144 J/kg (science check) is the averaged
    /// profile's; a member without a value is left out of the count, not taken as 0.
    #[test]
    fn the_members_own_indices_are_spread_beside_the_mean_profiles() {
        let cape = [0.0, 308.0, 1064.0, 864.0, 0.0, 15.0, 0.0, 732.0, 962.0, 1025.0];
        let mut members: Vec<Value> = cape.iter().map(|c| json!({"mlcape": c, "scp": 1.0})).collect();
        members.push(json!({"mlcape": null, "scp": 3.0}));
        let rows = member_spread(&members);
        assert_eq!(rows.iter().map(|r| r.key).collect::<Vec<_>>(), ["mlcape", "srh01", "shear06_kt", "scp", "stp_cin"]);
        assert_eq!((rows[0].members, rows[3].members, rows[4].members), (10, 11, 0));
        assert!((rows[0].mean - 497.0).abs() < 1e-9 && (rows[0].p50 - 520.0).abs() < 1e-9, "{:?}", rows[0]);
        assert!(rows[0].p10 == 0.0 && (rows[0].p90 - 1028.9).abs() < 1e-9, "{:?}", rows[0]);
        let j = member_spread_json(&rows);
        assert_eq!(j["mlcape"]["members"], 10);
        assert!(j["stp_cin"]["p50"].is_null());
    }


    /// A native column (the 20 km globe's, whose lowest model level is its own surface anchor): 40 levels of a warm,
    /// moist, conditionally unstable column with omega on every level.
    fn native_column() -> RawColumn {
        let n = 40;
        let p: Vec<f64> = (0..n).map(|k| 1000.0 * (-(k as f64) * 400.0 / 8400.0).exp()).collect();
        let z: Vec<f64> = (0..n).map(|k| 14.0 + k as f64 * 400.0).collect();
        let t: Vec<f64> = (0..n).map(|k| 28.0 - 6.5 * (z[k] - 14.0) / 1000.0).map(|x: f64| x.max(-60.0)).collect();
        let td: Vec<f64> = (0..n).map(|k| t[k] - 2.0 - k as f64 * 0.8).collect();
        let u: Vec<f64> = (0..n).map(|k| 2.0 + k as f64 * 0.6).collect();
        let v: Vec<f64> = (0..n).map(|k| 3.0 - k as f64 * 0.1).collect();
        let omega: Vec<f64> = (0..n).map(|k| -0.19 + k as f64 * 0.01).collect();
        let sfc = Sfc { psfc_hpa: p[0], orog_m: z[0], t2_c: t[0], td2_c: td[0], u10: u[0], v10: v[0] };
        RawColumn { p, z, t, td, u, v, omega, sfc }
    }

    /// A column and its mirror image across the equator (the same place's latitude and the meridional wind negated)
    /// are the same storm, so every number is the same: the left mover carries the southern one.
    #[test]
    fn a_southern_storm_is_the_northern_one_mirrored() {
        let mut north = native_column();
        for k in 0..north.p.len() {
            let turn = (k as f64 / 12.0).min(1.0) * std::f64::consts::FRAC_PI_2;
            (north.u[k], north.v[k]) = (4.0 + 14.0 * (1.0 - turn.cos()) + 0.5 * k as f64, -6.0 + 14.0 * turn.sin());
        }
        (north.sfc.u10, north.sfc.v10) = (north.u[0], north.v[0]);
        let mut south = native_column();
        south.u = north.u.clone();
        south.v = north.v.iter().map(|v| -v).collect();
        (south.sfc.u10, south.sfc.v10) = (south.u[0], south.v[0]);
        let run = |raw: &RawColumn, lat: f64, opts: &AnalysisOpts| {
            let meta = SoundingMetadata { latitude_deg: Some(lat), longitude_deg: Some(-60.0), ..Default::default() };
            analyze(to_column(raw, meta).unwrap(), opts).unwrap()
        };
        let usual = AnalysisOpts::default();
        let (n, s) = (run(&north, 35.0, &usual), run(&south, -35.0, &usual));
        assert_eq!((n.prof.storm_left, s.prof.storm_left), (false, true));
        let numbers = |a: &Analysis| {
            let d = &a.derived;
            [d.srh1km, d.srh3km, d.right_esrh, d.right_scp, d.stp_cin, d.stp_fixed, d.ehi_0_1km, d.ehi_0_3km, d.lrghail]
        };
        assert!(n.derived.srh3km > 100.0, "{:?}", numbers(&n));
        for (a, b) in numbers(&n).into_iter().zip(numbers(&s)) {
            assert!((a - b).abs() < 1e-6 * a.abs().max(1.0) || (a.is_nan() && b.is_nan()), "{:?} {:?}", numbers(&n), numbers(&s));
        }
        assert_eq!(analysis_json(&s)["storm_motion"]["label"], "Bunkers Left");
        // The right mover is still there for whoever asks for it by name.
        let right = run(&south, -35.0, &AnalysisOpts { storm_motion: StormMotion::Brm, ..Default::default() });
        assert!(right.derived.srh3km < n.derived.srh3km - 50.0);
    }

    /// The surface row of a column whose lowest level is its anchor keeps that level's own omega (it was written 0).
    #[test]
    fn anchor_level_keeps_its_omega() {
        let raw = native_column();
        let c = to_column(&raw, SoundingMetadata::default()).unwrap();
        assert_eq!(c.omega_pa_s.len(), c.pressure_hpa.len());
        assert_eq!(c.omega_pa_s[0], -0.19);
        assert_eq!(c.omega_pa_s[1], raw.omega[1]);
    }

    /// A store column whose anchor (psfc, 2 m, 10 m) sits under its first level gives the surface row the first
    /// level's omega, as the meter's comment always said.
    #[test]
    fn anchor_under_the_levels_takes_the_first_level_omega() {
        let mut raw = native_column();
        raw.sfc.psfc_hpa = 1012.0;
        raw.sfc.orog_m = -90.0;
        let c = to_column(&raw, SoundingMetadata::default()).unwrap();
        assert_eq!(c.omega_pa_s[0], raw.omega[0]);
        assert_eq!(c.omega_pa_s[1], raw.omega[0]);
    }

    /// The window's analysis never evaluates the ECAPE family (it used to compute it and throw it away).
    #[test]
    fn analysis_never_computes_ecape() {
        use std::sync::atomic::Ordering;
        let raw = native_column();
        let c = to_column(&raw, SoundingMetadata::default()).unwrap();
        let before = sharppyrs::derived::ECAPE_EVALUATIONS.load(Ordering::SeqCst);
        let a = analyze(c, &AnalysisOpts::default()).unwrap();
        assert!(a.prof.mupcl.bplus > 0.0, "the column has CAPE, so ECAPE would have been evaluated");
        assert_eq!(sharppyrs::derived::ECAPE_EVALUATIONS.load(Ordering::SeqCst), before);
        assert!(a.derived.ecape.is_nan() && a.derived.ncape.is_nan());
        let full = sharppyrs::DerivedParams::compute(&a.prof);
        assert!(sharppyrs::derived::ECAPE_EVALUATIONS.load(Ordering::SeqCst) > before);
        let _ = full;
    }

    /// A column with its storm motion and helicity worked out apart from this code.
    fn shared_column(lat: f64) -> (SoundingColumn, serde_json::Value) {
        let v: serde_json::Value = serde_json::from_str(include_str!("../testdata/storm_motion_column.json")).unwrap();
        let list = |k: &str| v[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<f64>>();
        let one = |k: &str| v["sfc"][k].as_f64().unwrap();
        let raw = RawColumn {
            p: list("p"), z: list("z"), t: list("t"), td: list("td"), u: list("u"), v: list("v"), omega: vec![],
            sfc: Sfc { psfc_hpa: one("psfc_hpa"), orog_m: one("orog_m"), t2_c: one("t2_c"), td2_c: one("td2_c"),
                       u10: one("u10"), v10: one("v10") },
        };
        let meta = SoundingMetadata { latitude_deg: Some(lat), longitude_deg: Some(-97.0), ..Default::default() };
        (to_column(&raw, meta).unwrap(), v)
    }

    /// 3.0.19: a sounding's storm motion and helicity were not the map's at its point.
    #[test]
    fn a_click_reads_the_maps_storm_motion_and_helicity() {
        let (column, want) = shared_column(35.0);
        let (z0, n) = (column.height_m_msl[0], column.len());
        let agl: Vec<f64> = column.height_m_msl.iter().map(|z| z - z0).collect();
        let map = |top: f64| wrf_core::met::composite::compute_srh(&column.u_ms, &column.v_ms, &agl, 1, 1, n, top)[0];
        let (srh1, srh3) = (map(1000.0), map(3000.0));
        assert!((srh1 - want["srh_0_1km_m2_s2"].as_f64().unwrap()).abs() < 0.01, "{srh1}");
        assert!((srh3 - want["srh_0_3km_m2_s2"].as_f64().unwrap()).abs() < 0.01, "{srh3}");
        let a = analyze(column, &AnalysisOpts::default()).unwrap();
        assert!((a.derived.srh1km - srh1).abs() < 0.5, "0-1 km: click {} map {srh1}", a.derived.srh1km);
        assert!((a.derived.srh3km - srh3).abs() < 0.5, "0-3 km: click {} map {srh3}", a.derived.srh3km);
        for (got, key, i) in [(a.prof.srwind.0, "right_u_v_m_s", 0), (a.prof.srwind.1, "right_u_v_m_s", 1),
                              (a.prof.srwind.2, "left_u_v_m_s", 0), (a.prof.srwind.3, "left_u_v_m_s", 1)] {
            assert!((got / MS_TO_KT - want[key][i].as_f64().unwrap()).abs() < 1e-3, "{key}[{i}] {got}");
        }
    }

    /// The board's "4-6km SR Wind" is the storm-relative mean wind over 4 to 6 km AGL; it showed the 4 to 5 km layer
    /// under the 4-6 km label.  And no panel carries the NSTP box, which a sounding (no surface vorticity) never filled.
    #[test]
    fn the_4_6_km_storm_relative_wind_is_that_layer_and_no_nstp_box() {
        let mut raw = native_column();
        // Veering and strengthening with height, so the 4-5 and 4-6 km layers differ by several knots.
        for k in 0..raw.p.len() {
            (raw.u[k], raw.v[k]) = (2.0 + 1.6 * k as f64, 6.0 - 0.9 * k as f64);
        }
        (raw.sfc.u10, raw.sfc.v10) = (raw.u[0], raw.v[0]);
        let a = analyze(to_column(&raw, SoundingMetadata::default()).unwrap(), &AnalysisOpts::default()).unwrap();
        let inner = &a.prof.inner;
        let (p4, p6) = (inner.pres_at_height(inner.to_msl(4000.0)), inner.pres_at_height(inner.to_msl(6000.0)));
        let storm = a.prof.storm();
        // The independent value: sharprs's own storm-relative mean over the named layer (the hazard panel's call).
        let (u, v) = sharprs::winds::sr_wind(inner, p4, p6, storm.0, storm.1, -1.0).unwrap();
        let want = u.hypot(v);
        let d = &a.derived;
        assert!((d.srw_4_6km.1 - want).abs() < 0.5, "4-6 km SR wind {:?} against {want}", d.srw_4_6km);
        assert!((d.srw_4_5km.1 - want).abs() > 1.0, "the column does not tell the layers apart: {:?}", d.srw_4_5km);
        let json = analysis_json(&a);
        let spd = json["kinematics"]["srw_4_6km"]["spd_kt"].as_f64().unwrap();
        assert!((spd - d.srw_4_6km.1).abs() < 0.05, "{}", json["kinematics"]);
        let severe = sharppyrs::diagnostic_table::native_diagnostic_slot_ids(
            sharppyrs::diagnostic_table::DiagnosticTablePanelKind::Severe);
        assert!(!severe.contains(&"severe.nstp"), "{severe:?}");
    }
}
