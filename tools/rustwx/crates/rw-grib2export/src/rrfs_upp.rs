//! The RRFS v2 field set: the fields of NOAA's RRFS v2 GRIB2 files, written
//! with NOAA's parameter identities, levels and product templates, in the
//! three files RRFS v2 writes per forecast hour:
//!
//! * `prslev`: POSTPRS (the isobaric block and soil) + POSTTWO;
//! * `natlev`: POSTNAT (the 59 native levels and soil) + POSTTWO;
//! * `testbed`: POSTTWO (surface, column and single-level fields).
//!
//! The field list and identities are a table
//! (`profiles/rrfs_mpas_postcntrl_L60.json`); a profile read at run time
//! (`--profile-json`, NAM's awphys and hiresf sets) replaces it. Every
//! plane comes from the WOOF post
//! (rw-post Groups A to E, GPU), the RRFS extras kernels
//! (`kernels/rrfs_upp.cu`, GPU) or the frame's own carriers under their
//! MPASSIT names.  A field whose input the frame does not carry is left out
//! and named in the manifest with the carrier it needs; nothing is filled.
//!
//! Input: one WRF-shaped frame on the output grid, the layout MPASSIT
//! writes (`rw_mpas_convert --field-set mpassit` gathers a hex history onto
//! any Lambert window, RRFS v2's 1800 x 1060 3 km grid among them).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use wx_core::grib2::{MessageBuilder, PackingMethod, ProductDefinition, StatisticalInterval};
#[allow(unused_imports)]
use wx_core::grib2::Grib2Writer;

use crate::export::{self, Devices};
use crate::grid;
use crate::request::Request;
use crate::{fail, refuse, Result};

pub const PROFILE_JSON: &str = include_str!("../profiles/rrfs_mpas_postcntrl_L60.json");
pub const PROFILE: &str = "rrfs-mpas-postcntrl-L60";

/// The no-echo value of the RRFS reflectivity records (composite, 1 km and 4 km above ground, -10 C),
/// dBZ: the smallest value each of these records carries in NCEP's RRFS GRIB2 files (-20 dBZ in every
/// one of them; NCEP's NAM awphys reflectivity records carry the same).
pub const NO_ECHO_DBZ: f32 = -20.0;

/// The no-echo value on a reflectivity plane ([`NO_ECHO_DBZ`] where there is no echo). Missing points
/// stay missing.
pub fn no_echo_floor(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(|x| if x.is_finite() { x.max(NO_ECHO_DBZ) } else { x }).collect()
}

/// One field of the control file.
#[derive(Clone, Debug, Deserialize)]
pub struct Field {
    pub file: String,
    pub datset: String,
    pub shortname: String,
    pub pname: String,
    pub discipline: u8,
    pub category: u8,
    pub number: u8,
    pub ncep_local: bool,
    pub level_type: u8,
    pub levels: Vec<f64>,
    pub level2_type: Option<u8>,
    pub levels2: Vec<f64>,
    pub template: u8,
    pub stat: Option<u8>,
    pub aerosol: Option<String>,
    /// `last-hour-label`: a run total labelled as the last hour's window (the RRFS
    /// runoff records); absent: the window the field's statistic implies.
    #[serde(default)]
    pub window: Option<String>,
    /// Bits per value of this field's messages (complex packing); absent: the export's `--bits`.
    #[serde(default)]
    pub bits: Option<u8>,
    /// NCEP precision of this field's messages: the decimal scale factor D (and binary scale
    /// factor E, absent = 0) the NCEP file being reproduced carries for the record. Present:
    /// complex packing at that precision, the bit width following the data (wins over `bits`).
    #[serde(default)]
    pub decimal_scale: Option<i16>,
    #[serde(default)]
    pub binary_scale: Option<i16>,
    /// Scale factors of the first and second fixed surface as the reproduced NCEP file writes them
    /// (absent: the smallest exact one).
    #[serde(default)]
    pub level_scale: Option<u8>,
    #[serde(default)]
    pub level2_scale: Option<u8>,
    /// This field's message and the next field's are one GRIB2 message with two fields (sections 4-7
    /// repeated, wgrib2 `N.1`/`N.2`): NCEP packs U and V so (`wgrib2 -submsg_uv`, NAM's nest hiresf files).
    /// When either is not written the other is written alone.
    #[serde(default)]
    pub pair_next: bool,
}

#[derive(Deserialize)]
struct ProfileDoc {
    #[serde(default)]
    profile: Option<String>,
    /// Section 3 resolution and component flags (code table 3.3) on every message; absent: 0x08.
    #[serde(default)]
    resolution_flags: Option<u8>,
    /// `nmm-isobaric`: the isobaric records of NAM's files from the NMMB column ([`crate::nmm_isobaric`];
    /// the key is a contract with woof-nam's profile builder); absent: the WOOF post's isobaric fields.
    #[serde(default)]
    isobaric_rule: Option<String>,
    /// A frame carrier that is 0 where the output grid has no model data (an output grid wider than the
    /// model domain, as NAM's nest grids are): every plane is missing there (bitmap section 6), as NCEP's.
    #[serde(default)]
    mask_carrier: Option<String>,
    /// The statistics (code table 4.10: 0 average, 1 accumulation) written at the initial time as a 0-0 window,
    /// and the time unit of that window (code table 4.4). Absent: accumulations only, in hours (NAM's awphys00).
    /// NAM's nest hiresf00 carries its 3 h bucket averages and accumulations so, as "0-0 day" (unit 2).
    #[serde(default)]
    initial_window_stats: Option<Vec<u8>>,
    #[serde(default)]
    initial_window_unit: Option<u8>,
    fields: Vec<Field>,
}

pub fn profile() -> Vec<Field> {
    serde_json::from_str::<ProfileDoc>(PROFILE_JSON).expect("profile JSON is checked in").fields
}

/// The field set one export writes: the built-in RRFS v2 set, or a set read at run time
/// (`--profile-json`, the same schema), so another NCEP product file (NAM's awphys, one row per
/// record in NOAA's order) is a table, not a new code path.
pub struct Profile {
    pub name: String,
    pub fields: Vec<Field>,
    pub resolution_flags: u8,
    pub isobaric_rule: Option<String>,
    pub mask_carrier: Option<String>,
    pub initial_window_stats: Vec<u8>,
    pub initial_window_unit: Option<u8>,
}

pub fn load_profile(path: Option<&Path>) -> Result<Profile> {
    let (text, default_name) = match path {
        Some(p) => (
            std::fs::read_to_string(p).map_err(|e| refuse(format!("profile {} cannot be read ({e}), so no field set is known", p.display())))?,
            p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        ),
        None => (PROFILE_JSON.to_string(), PROFILE.to_string()),
    };
    let doc: ProfileDoc = serde_json::from_str(&text)
        .map_err(|e| refuse(format!("profile is not a field-set document ({e}); a misread row would write a mislabelled record")))?;
    if doc.fields.is_empty() {
        return Err(refuse("the profile has no fields, so the export would write empty files"));
    }
    match doc.isobaric_rule.as_deref() {
        None | Some("nmm-isobaric") => {}
        Some(other) => return Err(refuse(format!("isobaric_rule {other:?} is not known (nmm-isobaric or absent); isobaric records would be made by a method the profile did not ask for"))),
    }
    Ok(Profile {
        name: doc.profile.unwrap_or(default_name),
        fields: doc.fields,
        resolution_flags: doc.resolution_flags.unwrap_or(0x08),
        isobaric_rule: doc.isobaric_rule,
        mask_carrier: doc.mask_carrier,
        initial_window_stats: doc.initial_window_stats.unwrap_or_else(|| vec![1]),
        initial_window_unit: doc.initial_window_unit,
    })
}

/// History carriers a profile names directly (`carrier:NAME` or `carrier:NAME[k]` shortnames).
fn profile_carriers(fields: &[Field]) -> Vec<String> {
    let mut v: Vec<String> = fields
        .iter()
        .filter_map(|f| f.shortname.strip_prefix("carrier:"))
        .map(|s| s.split('[').next().unwrap_or(s).to_string())
        .collect();
    v.sort();
    v.dedup();
    v
}

/// Number of messages a field writes (one per level, at least one).
pub fn message_count(f: &Field) -> usize {
    f.levels.len().max(1)
}

/// The pressure levels the profile needs (POSTPRS and POSTTWO), Pa.
pub fn isobaric_levels(fields: &[Field]) -> Vec<f64> {
    let mut v: Vec<f64> = fields.iter().filter(|f| f.level_type == 100).flat_map(|f| f.levels.iter().copied()).collect();
    v.sort_by(|a, b| b.partial_cmp(a).unwrap());
    v.dedup();
    v
}

/// Options of one export.
#[derive(Clone, Debug)]
pub struct Options {
    pub out: PathBuf,
    /// The model time step, s: INST_PRATE is the last step's precipitation over it.
    pub dt_seconds: Option<f64>,
    /// The bucket interval of PREC_ACC_* and SNOW_ACC_NC, s (RRFS: 3600).
    pub bucket_seconds: i64,
    pub bits: u8,
    pub post_device: String,
    /// File stem prefix, for example `hexrrfs`.
    pub prefix: String,
    /// A field set read at run time instead of the built-in RRFS set ([`load_profile`]).
    pub profile_json: Option<PathBuf>,
    /// Write every message of the frame, in profile order, to ONE file of this name instead of the
    /// RRFS prslev/natlev/testbed set. `{HH}` is the cycle hour, `{FF}` / `{FFF}` the forecast hour
    /// (for example `nam.t{HH}z.awphys{FF}.tm00.grib2`).
    pub file_name: Option<String>,
}

/// Carried between consecutive frames (bucket fields with no bucket carrier).
#[derive(Default)]
pub struct Carry {
    valid: i64,
    acgraup: Option<Vec<f32>>,
}

// ---------------------------------------------------------------- reading

fn read_var(path: &Path, name: &str) -> Option<Vec<f32>> {
    let file = netcrust::File::open(path).ok()?;
    let var = file.variable(name)?;
    let dtype = var.dtype();
    let v: Vec<f32> = match dtype {
        netcrust::DataType::F32 => match file.read_array::<f32>(name) {
            Ok(a) => a.iter().copied().collect(),
            Err(_) => file.read_array_f64(name).ok()?.values().iter().map(|&x| x as f32).collect(),
        },
        _ => file.read_array_f64(name).ok()?.values().iter().map(|&x| x as f32).collect(),
    };
    let fill = var.attribute("_FillValue").and_then(|a| a.as_f64());
    Some(match fill {
        Some(f) => v.into_iter().map(|x| if f64::from(x) == f { f32::NAN } else { x }).collect(),
        None => v,
    })
}

/// Every carrier the profile can use, read in parallel (one handle per thread).
const CARRIERS: &[&str] = &[
    "QCLOUD", "QICE", "QRAIN", "QSNOW", "QGRAUP", "QNCLOUD", "QNICE", "QNRAIN", "QNGRAUPEL", "QNGRAUP", "QNWFA", "QNIFA",
    "COMPOSITE_REFL_10CM",
    "REFL_10CM", "CLDFRA_BL", "QKE", "EL_PBL", "W", "TSLB", "SMOIS", "HGT", "PSFC", "T2", "Q2", "U10", "V10", "PBLH",
    "RAINNCV", "SNOWNCV", "GRAUPELNCV", "RAINCV", "ISLTYP", "LANDMASK", "XLAND", "LH", "MAVAIL", "CANWAT", "RMOL", "ALBEDO", "ALBSOL",
    "SWDOWN", "SWDDNI", "SWDDIF", "SWUPT", "OLR", "SFROFF", "UDROFF", "ACSNOW", "ACGRAUP", "ACFRAIN", "SNOWFALLAC",
    "PREC_ACC_NC", "PREC_ACC_C", "SNOW_ACC_NC", "REFC", "REFL_10CM_1KM", "REFD_MAX", "UP_HELI_MAX", "UP_HELI_MIN",
    "UP_HELI_MAX02", "UP_HELI_MIN02", "UP_HELI_MAX03", "UP_HELI_MIN03", "W_UP_MAX", "W_MEAN", "WSPD10MAX", "U10MAX",
    "V10MAX", "HAIL_MAX2D", "HAIL_MAXK1", "SNOW", "SNOWH", "GLW", "LWUPB", "GRDFLX", "LAI", "PRATE_MAX",
    "PREC_MAX_1MIN", "PREC_MAX_5MIN", "PREC_MAX_10MIN", "REFD_MAX_M10C", "REFC_MAX", "VORT_MAX01", "VORT_MAX02",
    "GRPL_MAX", "LTG3_MAX", "SMOKE_FINE", "AOD", "FRP_MEAN", "HWP", "EBB_SMOKE", "MSLP",
];

/// Frame carriers the column records read ([`crate::column_pass`]): the turn from grid-218-relative to
/// NAM's native rotated lat-lon orientation, and the model's interface pressures.
const NAM_C_CARRIERS: &[&str] = &["NATIVE_COSB", "NATIVE_SINB", "PINT"];

/// Frame carriers the NAM group A records read beyond CARRIERS: the hourly 2 m RH extremes (NAM_MAXRH_2m /
/// NAM_MINRH_2m), and the convective scheme's precipitation rate at the output time (NAM_VIS: NAM_CONV_PRATE,
/// kg m-2 s-1). Without them in the read list the arms report "the frame carries no RH02MAX" even when it
/// does, and NAM_VIS would see no convective rain.
const NAM_A_CARRIERS: &[&str] = &["RH02MAX", "RH02MIN", "NAM_CONV_PRATE"];

/// Frame carriers the NAM nest (hiresf) records read beyond the others: the rime factor (3-D) and the
/// top-of-atmosphere longwave (brightness temperature).
const NAM_H_CARRIERS: &[&str] = &["F_RIMEF", "RLWTOA", "NAM_Q2_SPECIFIC", "PSHLTR"];

// ---------------------------------------------------------------- geometry

/// Earth-to-grid rotation of the output grid (Lambert conformal): alpha =
/// n (lon - stand_lon), n the cone constant (Snyder, Map Projections - A
/// Working Manual, USGS PP 1395 (1987) eq. 15-3, tangent and secant cases).
/// Grid components from earth ones: u_g = u cos - v sin, v_g = v cos + u sin.
fn lambert_rotation(meta: &export::FrameMeta) -> Option<(Vec<f32>, Vec<f32>, f64)> {
    let p = &meta.projection;
    if p.map_proj != 1 {
        return None;
    }
    let (t1, t2) = (p.truelat1.to_radians(), p.truelat2.to_radians());
    let n = if (p.truelat1 - p.truelat2).abs() < 1e-9 {
        t1.sin()
    } else {
        (t1.cos() / t2.cos()).ln()
            / ((std::f64::consts::FRAC_PI_4 + t2 / 2.0).tan() / (std::f64::consts::FRAC_PI_4 + t1 / 2.0).tan()).ln()
    };
    let (s, c): (Vec<f32>, Vec<f32>) = meta
        .lon
        .par_iter()
        .map(|&lon| {
            let mut d = lon - p.stand_lon;
            while d > 180.0 {
                d -= 360.0;
            }
            while d < -180.0 {
                d += 360.0;
            }
            let a = n * d.to_radians() * p.truelat1.signum();
            (a.sin() as f32, a.cos() as f32)
        })
        .unzip();
    Some((s, c, n))
}

/// Lambert conformal map factor and the Coriolis parameter per point.
fn map_factor(meta: &export::FrameMeta, n: f64) -> (Vec<f32>, Vec<f32>) {
    let p = &meta.projection;
    let t1 = p.truelat1.to_radians();
    let tq = |phi: f64| (std::f64::consts::FRAC_PI_4 - phi / 2.0).tan();
    meta.lat
        .par_iter()
        .map(|&lat| {
            let phi = lat.to_radians();
            let m = (t1.cos() / phi.cos()) * (tq(phi) / tq(t1)).powf(n);
            (m as f32, (2.0 * 7.292e-5 * phi.sin()) as f32)
        })
        .unzip()
}

/// Map factor and the Coriolis parameter per point on a polar stereographic or Mercator output grid, both
/// true at `truelat1` (Snyder 1987, the sphere: eqs. 21-4 and 7-2).
fn map_factor_conformal(meta: &export::FrameMeta) -> Option<(Vec<f32>, Vec<f32>)> {
    let p = &meta.projection;
    let lad = p.truelat1.to_radians();
    let south = p.truelat1 < 0.0;
    match p.map_proj {
        2 => Some(
            meta.lat
                .par_iter()
                .map(|&lat| {
                    let phi = lat.to_radians();
                    let m = if south { (1.0 - lad.sin()) / (1.0 - phi.sin()) } else { (1.0 + lad.sin()) / (1.0 + phi.sin()) };
                    (m as f32, (2.0 * 7.292e-5 * phi.sin()) as f32)
                })
                .unzip(),
        ),
        3 => Some(
            meta.lat
                .par_iter()
                .map(|&lat| {
                    let phi = lat.to_radians();
                    ((lad.cos() / phi.cos()) as f32, (2.0 * 7.292e-5 * phi.sin()) as f32)
                })
                .unzip(),
        ),
        _ => None,
    }
}

/// A frame cut from a larger output grid (woof-nam products: the window of a NOAA nest grid the model covers;
/// the rest of the grid is off the model and missing): the full grid's size, the window's first point in it and
/// the full grid's first and last point, as frame attributes WOOF_FULL_NX/NY, WOOF_I0/J0, WOOF_FULL_LA1/LO1/LA2/LO2.
/// Every plane is computed on the window and written on the full grid, missing outside (bitmap).
struct Pad {
    nx: usize,
    ny: usize,
    i0: usize,
    j0: usize,
    corners: [f64; 4],
}

fn read_pad(path: &Path, nx: usize, ny: usize) -> Result<Option<Pad>> {
    let file = netcrust::File::open(path).map_err(|e| fail(format!("open {}: {e}", path.display())))?;
    let a = |n: &str| file.attribute(n).and_then(|x| x.as_f64());
    let Some(fnx) = a("WOOF_FULL_NX") else { return Ok(None) };
    let need = |n: &str| a(n).ok_or_else(|| refuse(format!("the frame names a full grid (WOOF_FULL_NX) but not {n}, so its section 3 would be wrong")));
    let pad = Pad {
        nx: fnx as usize,
        ny: need("WOOF_FULL_NY")? as usize,
        i0: need("WOOF_I0")? as usize,
        j0: need("WOOF_J0")? as usize,
        corners: [need("WOOF_FULL_LA1")?, need("WOOF_FULL_LO1")?, need("WOOF_FULL_LA2")?, need("WOOF_FULL_LO2")?],
    };
    if pad.i0 + nx > pad.nx || pad.j0 + ny > pad.ny {
        return Err(refuse(format!("the frame window {nx} x {ny} at ({}, {}) does not fit the full {} x {} grid", pad.i0, pad.j0, pad.nx, pad.ny)));
    }
    Ok(Some(pad))
}

/// One GRIB2 message holding the fields of two (`a` then `b`, both complete messages on the same grid and
/// discipline): a's sections 0-7, b's sections 4-7, the end section, with the total length in section 0
/// updated. None when they do not share the discipline and section 3 (they are then written as two messages).
pub fn merge_two_field_message(a: &[u8], b: &[u8]) -> Option<Vec<u8>> {
    fn sections(m: &[u8]) -> Option<Vec<(usize, usize, u8)>> {
        if m.len() < 20 || &m[..4] != b"GRIB" || &m[m.len() - 4..] != b"7777" {
            return None;
        }
        let mut out = Vec::new();
        let mut q = 16;
        while q + 5 <= m.len() - 4 {
            let len = u32::from_be_bytes(m[q..q + 4].try_into().ok()?) as usize;
            if len < 5 || q + len > m.len() - 4 {
                return None;
            }
            out.push((q, len, m[q + 4]));
            q += len;
        }
        Some(out)
    }
    let (sa, sb) = (sections(a)?, sections(b)?);
    if a[6] != b[6] {
        return None;
    }
    let s3 = |m: &[u8], s: &[(usize, usize, u8)]| s.iter().find(|x| x.2 == 3).map(|x| m[x.0..x.0 + x.1].to_vec());
    if s3(a, &sa)? != s3(b, &sb)? {
        return None;
    }
    let from = sb.iter().find(|x| x.2 == 4)?.0;
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(&a[..a.len() - 4]);
    out.extend_from_slice(&b[from..b.len() - 4]);
    out.extend_from_slice(b"7777");
    let total = out.len() as u64;
    out[8..16].copy_from_slice(&total.to_be_bytes());
    Some(out)
}

// ---------------------------------------------------------------- planes

struct Ctx<'a> {
    n: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    surface: &'a BTreeMap<&'static str, Vec<f32>>,
    plev_index: BTreeMap<i64, usize>,
    plev: &'a [Vec<Vec<f32>>],
    iso: &'a [f32],
    iso_levels: &'a [f64],
    absv: &'a [f32],
    extras: &'a [f32],
    vars: &'a BTreeMap<String, Vec<f32>>,
    state_mass: &'a [f32],
    /// The interface state (rw-post PInt, ZInt), [slot][k][cell], nz + 1 levels.
    state_int: &'a [f32],
    omega_native: &'a [f32],
    rot: Option<&'a (Vec<f32>, Vec<f32>, f64)>,
    earth_frame: bool,
    lead: i64,
    dt: Option<f64>,
    bucket_graupel: Option<Vec<f32>>,
    /// The NMMB isobaric planes when the profile asks for them (`isobaric_rule`), or why they are not made.
    nmm: Option<&'a std::result::Result<crate::nmm_isobaric::Planes, String>>,
    /// Whether this export had a card for the extras, isobaric-extra and ABSV planes ([`export_frame`]).
    card: bool,
    /// The column records of this frame ([`crate::column_pass`]), when the profile asks for any.
    colpass: Option<&'a std::result::Result<crate::column_pass::Planes, String>>,
}

/// The albedo the ground had for the sun. A run with the sun-angle albedo (`alb_sol = 1`, the HRRR suite) keeps it in
/// ALBSOL, where snow that falls or melts also goes, and its ALBEDO stays at the start's value; every other frame
/// (WRF, MPAS, `alb_sol = 0`) has ALBEDO alone.
fn ground_albedo(vars: &BTreeMap<String, Vec<f32>>) -> &'static str {
    if vars.contains_key("ALBSOL") { "ALBSOL" } else { "ALBEDO" }
}

/// Why a record made on the card is left out of an export that had none.
const NO_CARD: &str = "computed on a CUDA device, and this export ran with none";

/// The column view of the column pass ([`crate::column_pass`]): a frame's column state and carriers.
fn column_view<'a>(n: usize, nz: usize, state_mass: &'a [f32], state_int: &'a [f32], vars: &'a BTreeMap<String, Vec<f32>>) -> crate::column_pass::Columns<'a> {
    use rw_post::state::{InterfaceState as I, MassState as M};
    let vol = nz * n;
    let ivol = (nz + 1) * n;
    let slot = |s: M| &state_mass[s as usize * vol..(s as usize + 1) * vol];
    let islot = |s: I| &state_int[s as usize * ivol..(s as usize + 1) * ivol];
    let refl = vars.get("REFL_10CM").filter(|v| v.len() == vol).map(Vec::as_slice);
    let plane2 = |name: &str| vars.get(name).filter(|v| v.len() >= n).map(|v| &v[..n]);
    // the model's own interface pressures when the frame carries them
    let pint = vars.get("PINT").filter(|v| v.len() == ivol).map_or_else(|| islot(I::PInt), Vec::as_slice);
    crate::column_pass::Columns { n, nz, p: slot(M::PFull), tk: slot(M::Tk), r: slot(M::R), zm: slot(M::ZMass),
                                  u: slot(M::U), v: slot(M::V), pint, zint: islot(I::ZInt), refl,
                                  land: plane2("LANDMASK"), u10: plane2("U10"), v10: plane2("V10") }
}

/// The column records a field set asks for, in the column pass's terms.
pub fn column_records(fields: &[Field]) -> Vec<crate::column_pass::Rec> {
    use crate::column_pass::{Parcel, Rec};
    let mut out: Vec<Rec> = Vec::new();
    for f in fields {
        for lev in &f.levels {
            let rec = match f.shortname.split_once("|nan=").map_or(f.shortname.as_str(), |x| x.0) {
                "NAM_RETOP_ON_ENTIRE_ATMOS" => Rec::Retop,
                "NAM_REFD_ON_SPEC_HGT_LVL_ABOVE_GRND" => Rec::RefdAgl(*lev),
                "NAM_LFTX_ON_ISOBARIC_SFC_500-1000hpa" => Rec::Lftx,
                "NAM_PLI_ON_SPEC_PRES_ABOVE_GRND_30-0mb" => Rec::Pli,
                "NAM_4LFTX_ON_SPEC_PRES_ABOVE_GRND_180-0mb" => Rec::Best4,
                "NAM_HINDEX_ON_SURFACE" => Rec::Haines,
                "NAM_CAPE_ON_SURFACE" => Rec::Cape(Parcel::Surface),
                "NAM_CIN_ON_SURFACE" => Rec::Cin(Parcel::Surface),
                "NAM_CAPE_ON_SPEC_PRES_ABOVE_GRND_180-0mb" => Rec::Cape(Parcel::Best180),
                "NAM_CIN_ON_SPEC_PRES_ABOVE_GRND_180-0mb" => Rec::Cin(Parcel::Best180),
                "NAM_VUCSH_ON_SPEC_HGT_LVL_ABOVE_GRND_0-6km" | "NAM_VVCSH_ON_SPEC_HGT_LVL_ABOVE_GRND_0-6km" => {
                    for r in [Rec::Ushr6, Rec::Vshr6] {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                    continue;
                }
                "NAM_HLCY_ON_SPEC_HGT_LVL_ABOVE_GRND" => Rec::Hlcy(*lev),
                "NAM_USTM_ON_SPEC_HGT_LVL_ABOVE_GRND" | "NAM_VSTM_ON_SPEC_HGT_LVL_ABOVE_GRND" => {
                    for r in [Rec::Ustm, Rec::Vstm] {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                    continue;
                }
                "NAM_GUST" => Rec::Gust,
                _ => continue,
            };
            if !out.contains(&rec) {
                out.push(rec);
            }
        }
    }
    out
}

/// Why a record that reads the RRFS extras is left out of a processor-only export.
const NO_EXTRAS: &str = "the RRFS extras are computed on a CUDA device, and this export ran without one";

/// Isobaric extras, in `iso` field order.
const ISO_FIELDS: [&str; 10] = ["SPFH", "VVEL", "CLMR", "ICMR", "RWMR", "SNMR", "GRLE", "PMTF", "PMTC", "DZDT"];

type Got = std::result::Result<Vec<f32>, String>;

impl<'a> Ctx<'a> {
    fn s(&self, id: &str) -> Got {
        self.surface.get(id).cloned().ok_or_else(|| format!("WOOF post plane {id} was not computed for this frame"))
    }
    fn v(&self, name: &str) -> Got {
        self.vars.get(name).filter(|v| v.len() >= self.n).map(|v| v[..self.n].to_vec()).ok_or_else(|| format!("the frame carries no {name}"))
    }
    fn v3(&self, name: &str, k: usize) -> Got {
        let v = self.vars.get(name).ok_or_else(|| format!("the frame carries no {name}"))?;
        if v.len() < (k + 1) * self.n {
            return Err(format!("{name} has no level {}", k + 1));
        }
        Ok(v[k * self.n..(k + 1) * self.n].to_vec())
    }
    /// `NAME` (a 2-D carrier) or `NAME[k]` (level k, from 0, of a 3-D carrier), as the frame holds it.
    fn carrier(&self, spec: &str) -> Got {
        match spec.split_once('[') {
            Some((name, rest)) => {
                let k: usize = rest.trim_end_matches(']').parse().map_err(|_| format!("carrier:{spec}: the level index is not a number"))?;
                self.v3(name, k)
            }
            None => self.v(spec),
        }
    }
    fn mass(&self, slot: rw_post::state::MassState, k: usize) -> Vec<f32> {
        let vol = self.nz * self.n;
        self.state_mass[slot as usize * vol + k * self.n..slot as usize * vol + (k + 1) * self.n].to_vec()
    }
    fn x(&self, name: &str) -> Got {
        if self.extras.is_empty() {
            return Err(NO_EXTRAS.into());
        }
        let i = crate::rrfs_gpu::OUT_NAMES.iter().position(|o| *o == name).expect("extras plane name");
        if !self.card {
            return Err(NO_CARD.into());
        }
        Ok(self.extras[i * self.n..(i + 1) * self.n].to_vec())
    }
    fn plev(&self, pa: f64, f: usize) -> Got {
        let li = *self.plev_index.get(&(pa.round() as i64)).ok_or("pressure level not computed")?;
        Ok(self.plev[li][f].clone())
    }
    fn iso(&self, name: &str, pa: f64) -> Got {
        if self.iso.is_empty() {
            return Err(NO_EXTRAS.into());
        }
        let fi = ISO_FIELDS.iter().position(|f| *f == name).unwrap();
        if !self.card {
            return Err(NO_CARD.into());
        }
        let li = self.iso_levels.iter().position(|l| (*l - pa).abs() < 0.5).ok_or("pressure level not computed")?;
        let nl = self.iso_levels.len();
        Ok(self.iso[(fi * nl + li) * self.n..(fi * nl + li + 1) * self.n].to_vec())
    }
    /// The grid-relative `want_u` component of a wind pair in the frame's own orientation.
    fn wind(&self, u: Got, v: Got, want_u: bool) -> Got {
        let (u, v) = (u?, v?);
        match (self.earth_frame, self.rot) {
            (true, Some((s, c, _))) => Ok((0..self.n)
                .into_par_iter()
                .map(|i| if want_u { u[i] * c[i] - v[i] * s[i] } else { v[i] * c[i] + u[i] * s[i] })
                .collect()),
            (true, None) => Err("earth-relative winds on a grid with no Lambert rotation".into()),
            (false, _) => Ok(if want_u { u } else { v }),
        }
    }
    /// The column view NAM's group A diagnostics read (crate::nam_awphys_a).
    fn cols(&self) -> std::result::Result<crate::nam_awphys_a::Cols<'_>, String> {
        let terrain = self.surface.get("terrain").ok_or("WOOF post plane terrain was not computed for this frame")?;
        Ok(crate::nam_awphys_a::Cols { n: self.n, nz: self.nz, mass: self.state_mass, int: self.state_int, terrain })
    }
    fn map2(&self, a: Got, f: impl Fn(f32) -> f32 + Sync + Send) -> Got {
        Ok(a?.into_par_iter().map(f).collect())
    }
    fn zip2(&self, a: Got, b: Got, f: impl Fn(f32, f32) -> f32 + Sync + Send) -> Got {
        let (a, b) = (a?, b?);
        Ok(a.par_iter().zip(b.par_iter()).map(|(&x, &y)| f(x, y)).collect())
    }

    /// A column record ([`crate::column_pass`]) of this frame, from the pass made before the records.
    fn col(&self, rec: crate::column_pass::Rec) -> Got {
        match self.colpass {
            Some(Ok(pl)) => pl.get(rec),
            Some(Err(e)) => Err(e.clone()),
            None => Err("the column pass was not run for this profile".into()),
        }
    }

    /// The 0-6 km shear in the orientation NCEP's archived VUCSH/VVCSH records are in: NAM's native
    /// rotated lat-lon grid. The frame carries the turn (NATIVE_COSB/SINB, woof-nam products).
    fn shear(&self, want_u: bool) -> Got {
        use crate::column_pass::Rec;
        let ug = self.wind(self.col(Rec::Ushr6), self.col(Rec::Vshr6), true)?;
        let vg = self.wind(self.col(Rec::Ushr6), self.col(Rec::Vshr6), false)?;
        let (c, s) = (self.v("NATIVE_COSB")?, self.v("NATIVE_SINB")?);
        Ok((0..self.n)
            .into_par_iter()
            .map(|i| if want_u { ug[i] * c[i] - vg[i] * s[i] } else { ug[i] * s[i] + vg[i] * c[i] })
            .collect())
    }

    /// An NMMB isobaric record ([`crate::nmm_isobaric`]), when the profile asks for that rule.
    fn nmm_plane(&self, name: &str, lev: f64, level_type: u8) -> Option<Got> {
        if level_type != 100 {
            return None;
        }
        let field = match name {
            "HGT_ON_ISOBARIC_SFC" => "HGT",
            "TMP_ON_ISOBARIC_SFC" => "TMP",
            "SPFH_ON_ISOBARIC_SFC" => "SPFH",
            "RH_ON_ISOBARIC_SFC" => "RH",
            "UGRD_ON_ISOBARIC_SFC" => "UGRD",
            "VGRD_ON_ISOBARIC_SFC" => "VGRD",
            "DZDT_ON_ISOBARIC_SFC" => "DZDT",
            "VVEL_ON_ISOBARIC_SFC" => "VVEL",
            "Q2_ON_ISOBARIC_SFC" => "Q2",
            _ => return None,
        };
        let Some(nmm) = self.nmm else {
            return (field == "Q2").then(|| Err("MYJ q2 on isobaric levels is made by the nmm-isobaric rule only".into()));
        };
        // the profile asked for the rule: its records come from it or are left out with its reason, never from
        // another method
        let nmm = match nmm {
            Ok(p) => p,
            Err(why) => return Some(Err(why.clone())),
        };
        if field == "Q2" && !nmm.has_q2 {
            return Some(Err("the frame carries no TKE_PBL (MYJ q2 / 2), so q2 on isobaric levels is not written".into()));
        }
        let plane = nmm.get(field, lev).ok_or_else(|| "pressure level not computed".to_string());
        Some(match field {
            "UGRD" => self.wind(plane, nmm.get("VGRD", lev).ok_or_else(|| "pressure level not computed".to_string()), true),
            "VGRD" => self.wind(nmm.get("UGRD", lev).ok_or_else(|| "pressure level not computed".to_string()), plane, false),
            _ => plane,
        })
    }

    fn plane(&self, f: &Field, li: usize) -> Got {
        use rw_post::state::MassState as M;
        let lev = f.levels.get(li).copied().unwrap_or(0.0);
        if let Some(got) = self.nmm_plane(f.shortname.as_str(), lev, f.level_type) {
            return got;
        }
        let k = || (lev.round() as usize).saturating_sub(1);
        let lev2 = || f.levels2.first().copied().ok_or_else(|| format!("{}: the record needs a second fixed surface", f.shortname));
        use crate::nam_awphys_a::Var as NA;
        use crate::column_pass::{Parcel as CP, Rec as CR};
        let name = f.shortname.as_str();
        // a native-level record past the frame's top level (the RRFS L60 table on a 50-level WRF frame) is left
        // out with its reason; it read past the end of the column before
        if name.ends_with("_ON_HYBRID_LVL") && k() >= self.nz {
            return Err(format!("native level {}: the frame has {} levels", k() + 1, self.nz));
        }
        let need44 = |what: &str| Err(format!("needs {what}, an RRFSx/MPAS-Model 44c0849 output (54064b34) the hex 1d6e370e route does not write yet"));
        let smoke = || Err("smoke and dust are off in the hrrrv5 run (RRFS-SD, gap 10): the frame carries no smoke carrier".to_string());
        match (f.datset.as_str(), name) {
            // ---------------- isobaric
            (_, "TMP_ON_ISOBARIC_SFC") => self.plev(lev, 1),
            (_, "HGT_ON_ISOBARIC_SFC") => self.plev(lev, 0),
            (_, "DPT_ON_ISOBARIC_SFC") => self.plev(lev, 2),
            (_, "RH_ON_ISOBARIC_SFC") => self.plev(lev, 3),
            (_, "UGRD_ON_ISOBARIC_SFC") => self.wind(self.plev(lev, 4), self.plev(lev, 5), true),
            (_, "VGRD_ON_ISOBARIC_SFC") => self.wind(self.plev(lev, 4), self.plev(lev, 5), false),
            (_, "SPFH_ON_ISOBARIC_SFC") => self.iso("SPFH", lev),
            (_, "VVEL_ON_ISOBARIC_SFC") => self.iso("VVEL", lev),
            (_, "DZDT_ON_ISOBARIC_SFC") => self.iso("DZDT", lev),
            (_, "CLMR_ON_ISOBARIC_SFC") => self.iso("CLMR", lev),
            (_, "ICMR_ON_ISOBARIC_SFC") => self.iso("ICMR", lev),
            (_, "RWMR_ON_ISOBARIC_SFC") => self.iso("RWMR", lev),
            (_, "SNMR_ON_ISOBARIC_SFC") => self.iso("SNMR", lev),
            (_, "GRLE_ON_ISOBARIC_SFC") => self.iso("GRLE", lev),
            (_, "NCWFA_ON_ISOBARIC_SFC") => self.iso("PMTF", lev),
            (_, "NCIFA_ON_ISOBARIC_SFC") => self.iso("PMTC", lev),
            (_, "ABSV_ON_ISOBARIC_SFC") => {
                // under the NMMB isobaric rule the vorticity is of that rule's winds, or left out with its reason
                if let Some(Err(why)) = self.nmm {
                    return Err(why.clone());
                }
                let li =self.iso_levels.iter().position(|l| (*l - lev).abs() < 0.5).ok_or("pressure level not computed")?;
                if !self.card {
                    return Err(NO_CARD.into());
                }
                if self.absv.is_empty() {
                    return Err("absolute vorticity needs a conformal output grid (Lambert; polar stereographic or Mercator with grid-relative winds)".into());
                }
                Ok(self.absv[li * self.n..(li + 1) * self.n].to_vec())
            }
            (_, "LFTX_ON_ISOBARIC_SFC_500-1000hpa") => self.x("lftx"),
            (_, "MAX_MAXUVV_ON_ISOBARIC_SFC_100-1000hpa") => self.v("W_UP_MAX"),
            // ---------------- native levels
            (_, "PRES_ON_HYBRID_LVL") => Ok(self.mass(M::PFull, k())),
            (_, "HGT_ON_HYBRID_LVL") => Ok(self.mass(M::ZMass, k())),
            (_, "TMP_ON_HYBRID_LVL") => Ok(self.mass(M::Tk, k())),
            (_, "SPFH_ON_HYBRID_LVL") => Ok(self.mass(M::Q, k())),
            (_, "UGRD_ON_HYBRID_LVL") => self.wind(Ok(self.mass(M::U, k())), Ok(self.mass(M::V, k())), true),
            (_, "VGRD_ON_HYBRID_LVL") => self.wind(Ok(self.mass(M::U, k())), Ok(self.mass(M::V, k())), false),
            (_, "VVEL_ON_HYBRID_LVL") => Ok(self.omega_native[k() * self.n..(k() + 1) * self.n].to_vec()),
            (_, "CLMR_ON_HYBRID_LVL") => self.v3("QCLOUD", k()),
            (_, "ICMR_ON_HYBRID_LVL") => self.v3("QICE", k()),
            (_, "RWMR_ON_HYBRID_LVL") => self.v3("QRAIN", k()),
            (_, "SNMR_ON_HYBRID_LVL") => self.v3("QSNOW", k()),
            (_, "GRLE_ON_HYBRID_LVL") => self.v3("QGRAUP", k()),
            (_, "NCCD_ON_HYBRID_LVL") => self.v3("QNCLOUD", k()),
            (_, "NCIP_ON_HYBRID_LVL") => self.v3("QNICE", k()),
            (_, "NCRAIN_ON_HYBRID_LVL") => self.v3("QNRAIN", k()),
            (_, "NCGRAUP_ON_HYBRID_LVL") => self.v3("QNGRAUPEL", k()).or_else(|_| self.v3("QNGRAUP", k())),
            (_, "NCWFA_ON_HYBRID_LVL") => self.v3("QNWFA", k()),
            (_, "NCIFA_ON_HYBRID_LVL") => self.v3("QNIFA", k()),
            (_, "REFD_ON_HYBRID_LVL") => self.v3("REFL_10CM", k()),
            (_, "TKE_ON_HYBRID_LVL") => self.map2(self.v3("QKE", k()), |q| 0.5 * q),
            (_, "MIXL_ON_HYBRID_LVL") => self.v3("EL_PBL", k()),
            (_, "FRACCC_ON_HYBRID_LVL") => self.v3("CLDFRA_BL", k()),
            (_, "SMOKE_ON_HYBRID_LVL") => smoke(),
            // ---------------- soil (RUC, 9 levels: 0 1 4 10 30 60 100 160 300 cm)
            (_, "TSOIL_ON_DEPTH_BEL_LAND_SFC") => self.v3("TSLB", li),
            (_, "SOILW_ON_DEPTH_BEL_LAND_SFC") => self.v3("SMOIS", li),
            (_, "RUC_MSTAV_ON_DEPTH_BEL_LAND_SFC") => self.map2(self.v("MAVAIL"), |m| 100.0 * m),
            // ---------------- 2 m, 10 m, 80 m, surface
            (_, "TMP_ON_SPEC_HGT_LVL_ABOVE_GRND_2m") => self.s("t2"),
            (_, "DPT_ON_SPEC_HGT_LVL_ABOVE_GRND_2m") => self.s("td2"),
            (_, "RH_ON_SPEC_HGT_LVL_ABOVE_GRND_2m") => self.s("rh2"),
            (_, "GSD_POT_ON_SPEC_HGT_LVL_ABOVE_GRND_2m") => self.s("potential_temperature2"),
            (_, "SPFH_ON_SPEC_HGT_LVL_ABOVE_GRND_2m") => self.s("specific_humidity2"),
            (_, "UGRD_ON_SPEC_HGT_LVL_ABOVE_GRND_10m") => self.wind(self.v("U10"), self.v("V10"), true),
            (_, "VGRD_ON_SPEC_HGT_LVL_ABOVE_GRND_10m") => self.wind(self.v("U10"), self.v("V10"), false),
            (_, "UGRD_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.wind(self.s("u80"), self.s("v80"), true),
            (_, "VGRD_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.wind(self.s("u80"), self.s("v80"), false),
            (_, "PRES_ON_SURFACE") => self.s("surface_pressure"),
            (_, "HGT_ON_SURFACE") => self.s("terrain"),
            (_, "TMP_ON_SURFACE") => self.s("skin_temperature"),
            (_, "WEASD_ON_SURFACE") => self.s("snow_water"),
            (_, "SNOD_ON_SURFACE") => self.s("snow_depth"),
            (_, "SNOWC_ON_SURFACE") => self.s("snow_cover"),
            (_, "SDEN_ON_SURFACE") => self.zip2(self.v("SNOW"), self.v("SNOWH"), |w, d| if d > 0.0 { w / d } else { f32::NAN }),
            (_, "VEG_ON_SURFACE") => self.s("vegetation_fraction"),
            (_, "VEG_MIN_ON_SURFACE") => self.s("vegetation_min"),
            (_, "VEG_MAX_ON_SURFACE") => self.s("vegetation_max"),
            (_, "LAI_ON_SURFACE") => self.s("leaf_area_index"),
            (_, "SOTYP_ON_SURFACE") => self.v("ISLTYP"),
            (_, "VGTYP_ON_SURFACE") => self.s("vegetation_type"),
            (_, "ICEC_ON_SURFACE") => self.s("sea_ice_fraction"),
            (_, "LAND_ON_SURFACE") => self.v("LANDMASK").or_else(|_| self.map2(self.v("XLAND"), |x| if x.is_finite() { if x < 1.5 { 1.0 } else { 0.0 } } else { f32::NAN })),
            (_, "SFCR_ON_SURFACE") => self.s("roughness_length"),
            (_, "FRICV_ON_SURFACE") => self.s("friction_velocity"),
            (_, "OBUKHOV_RECIPROCAL_ON_SURFACE") => self.v("RMOL"),
            (_, "CNWAT_ON_SURFACE") => self.v("CANWAT"),
            (_, "HPBL_ON_SURFACE") => self.v("PBLH"),
            (_, "INST_GFLUX_ON_SURFACE") => self.s("ground_heat_flux"),
            (_, "INST_SHTFL_ON_SURFACE") => self.s("sensible_heat_flux"),
            (_, "INST_LHTFL_ON_SURFACE") => self.s("latent_heat_flux").and_then(|p| if p.iter().any(|x| x.is_finite()) { Ok(p) } else { Err(String::new()) }).or_else(|_| self.v("LH")),
            (_, "INST_DSWRF_ON_SURFACE") => self.s("downward_shortwave"),
            (_, "INST_DLWRF_ON_SURFACE") => self.s("downward_longwave"),
            (_, "INST_USWRF_ON_SURFACE") => self.zip2(self.v("SWDOWN"), self.v(ground_albedo(self.vars)), |s, a| s * a),
            (_, "INST_ULWRF_ON_SURFACE") => self.v("LWUPB").map_err(|_| "needs LWUPB (upward longwave at the surface), which the hrrrv5 diag stream does not write".into()),
            (_, "INST_SWDDNI_ON_SURFACE") => self.v("SWDDNI"),
            (_, "INST_SWDDIF_ON_SURFACE") => self.v("SWDDIF"),
            (_, "INST_ULWRF_ON_TOP_OF_ATMOS") => self.v("OLR"),
            (_, "INST_USWRF_ON_TOP_OF_ATMOS") => self.v("SWUPT"),
            (_, "MAPS_PRMSL_ON_MEAN_SEA_LVL") => self.s("maps_mslp"),
            (_, "GUST_ON_SURFACE") => self.s("gust"),
            // ---------------- convective
            (_, "CAPE_ON_SURFACE") => self.s("sbcape"),
            (_, "CIN_ON_SURFACE") => self.s("sbcin"),
            (_, "BEST_CAPE_ON_SPEC_PRES_ABOVE_GRND") => self.s("cape_best180"),
            (_, "BEST_CIN_ON_SPEC_PRES_ABOVE_GRND") => self.s("cin_best180"),
            (_, "MIXED_LAYER_CAPE_ON_SPEC_PRES_ABOVE_GRND") => self.s("mlcape"),
            (_, "MIXED_LAYER_CIN_ON_SPEC_PRES_ABOVE_GRND") => self.s("mlcin"),
            (_, "UNSTABLE_CAPE_ON_SPEC_PRES_ABOVE_GRND") => self.x("mucape255"),
            (_, "UNSTABLE_CIN_ON_SPEC_PRES_ABOVE_GRND") => self.x("mucin255"),
            (_, "PLPL_ON_SPEC_PRES_ABOVE_GRND") => self.x("plpl255"),
            (_, "CAPE_ON_0_3KM_ABOVE_GRND") => self.x("cape_0_3km"),
            (_, "4LFTX_ON_SPEC_PRES_ABOVE_GRND") => self.x("best_lftx"),
            (_, "HGT_ON_LFC") => self.x("lfc_height"),
            (_, "HGT_ON_EQUIL_LVL") => self.x("el_height"),
            (_, "HGT_ON_LVL_OF_ADIAB_COND_FROM_SFC") => self.zip2(self.s("lcl_height"), self.s("terrain"), |h, z| h + z),
            (_, "PWAT_ON_ENTIRE_ATMOS_SINGLE_LYR") => self.s("pwat"),
            (_, "HLCY_ON_SPEC_HGT_LVL_ABOVE_GRND") => {
                if lev >= 2999.0 { self.s("srh_0_3km") } else { self.s("srh_0_1km") }
            }
            (_, "EFF_HLCY_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.x("effective_srh"),
            (_, "DENDRITIC_LAYER_DEPTH") => self.x("dendritic_depth"),
            (_, "ENHANCED_STRETCHING_POTENTIAL") => self.x("esp"),
            (_, "CRITICAL_ANGLE") => self.x("critical_angle"),
            (_, "USTM_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.wind(self.s("storm_motion_u"), self.s("storm_motion_v"), true),
            (_, "VSTM_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.wind(self.s("storm_motion_u"), self.s("storm_motion_v"), false),
            (_, "VUCSH_ON_SPEC_HGT_LVL_ABOVE_GRND_0-1km") => self.wind(self.s("shear_u_0_1km"), self.s("shear_v_0_1km"), true),
            (_, "VVCSH_ON_SPEC_HGT_LVL_ABOVE_GRND_0-1km") => self.wind(self.s("shear_u_0_1km"), self.s("shear_v_0_1km"), false),
            (_, "VUCSH_ON_SPEC_HGT_LVL_ABOVE_GRND_0-6km") => self.wind(self.s("shear_u_0_6km"), self.s("shear_v_0_6km"), true),
            (_, "VVCSH_ON_SPEC_HGT_LVL_ABOVE_GRND_0-6km") => self.wind(self.s("shear_u_0_6km"), self.s("shear_v_0_6km"), false),
            (_, "UGRD_ON_PLANETARY_BOUND_LYR") => self.wind(self.x("u_pbl"), self.x("v_pbl"), true),
            (_, "VGRD_ON_PLANETARY_BOUND_LYR") => self.wind(self.x("u_pbl"), self.x("v_pbl"), false),
            (_, "VRATE_ON_PLANETARY_BOUND_LYR") => self.x("ventilation_rate"),
            // ---------------- reflectivity, cloud, visibility
            // composite, 1 km, 4 km and -10 C reflectivity carry the no-echo value NO_ECHO_DBZ
            (_, "REFC_ON_ENTIRE_ATMOS") => self.v("REFC").or_else(|_| self.v("COMPOSITE_REFL_10CM"))
                .or_else(|_| self.s("composite_reflectivity"))
                .map(no_echo_floor),
            (_, "GSD_REFL_ON_SPEC_HGT_LVL_ABOVE_GRND_1km") => self.v("REFL_10CM_1KM").or_else(|_| self.x("refl_1km")).map(no_echo_floor),
            (_, "GSD_REFL_ON_SPEC_HGT_LVL_ABOVE_GRND_4km") => self.x("refl_4km").map(no_echo_floor),
            (_, "REFD_ON_ISOTHERMAL") => self.x("refl_minus10c").map(no_echo_floor),
            (_, "GSD_ECHOTOP_ON_CLOUD_TOP") => self.x("echo_top"),
            (_, "VIL_ON_ENTIRE_ATMOS") => self.x("vil"),
            (_, "GSD_VIS_ON_SURFACE") => self.s("visibility"),
            (_, "GSD_HGT_ON_CLOUD_CEILING") => self.s("cloud_ceiling"),
            (_, "GSD_EXP_CEILING") => self.zip2(self.s("cloud_ceiling"), self.s("terrain"), |c, z| c - z),
            (_, "GSD_EXP_CEILING_2") => self.zip2(self.s("cloud_base"), self.s("terrain"), |c, z| c - z),
            (_, "HGT_ON_CLOUD_BASE") => self.s("cloud_base"),
            (_, "HGT_ON_CLOUD_TOP") => self.s("cloud_top"),
            (_, "PRES_ON_CLOUD_BASE") => self.x("pres_cloud_base"),
            (_, "PRES_ON_CLOUD_TOP") => self.x("pres_cloud_top"),
            (_, "TMP_ON_CLOUD_TOP") => self.x("tmp_cloud_top"),
            (_, "PRES_ON_LVL_OF_ADIAB_COND_FROM_SFC") => self.x("pres_lcl"),
            (_, "LCDC_ON_LOW_CLOUD_LYR") => self.s("low_cloud"),
            (_, "MCDC_ON_MID_CLOUD_LYR") => self.s("mid_cloud"),
            (_, "HCDC_ON_HIGH_CLOUD_LYR") => self.s("high_cloud"),
            (_, "INST_TCDC_ON_ENTIRE_ATMOS") => self.x("tcdc_total"),
            (_, "TCDC_ON_BOUND_LYR") => self.x("tcdc_pbl"),
            (_, "TCOLW_ON_ENTIRE_ATMOS") => self.x("tcolw"),
            (_, "TCOLI_ON_ENTIRE_ATMOS") => self.x("tcoli"),
            (_, "TCOLP_ON_ENTIRE_ATMOS") => self.x("tcolp"),
            (_, "GSD_RH_WRT_PRECIP_WATER_ON_ENTIRE_ATMOS") => self.x("rh_wrt_pw"),
            // ---------------- freezing levels
            (_, "HGT_ON_0C_ISOTHERM") => self.s("freezing_height"),
            (_, "GSD_PRES_ON_0C_ISOTHERM") => self.s("freezing_pressure"),
            (_, "RH_ON_0C_ISOTHERM") => self.x("rh_freezing"),
            (_, "HGT_ON_HGHST_TROP_FRZ_LVL") => self.s("highest_freezing_height"),
            (_, "GSD_PRES_ON_HGHST_TROP_FRZ_LVL") => self.s("highest_freezing_pressure"),
            (_, "RH_ON_HGHST_TROP_FRZ_LVL") => self.x("rh_highest_freezing"),
            (_, "HGT_ON_HGHST_TROP_-10C_LVL") => self.s("minus10_height"),
            (_, "HGT_ON_HGHST_TROP_-20C_LVL") => self.s("minus20_height"),
            // ---------------- precipitation type and rate
            (_, "GSD_INST_CRAIN_ON_SURFACE") => self.x("crain"),
            (_, "GSD_CSNOW_ON_SURFACE") => self.x("csnow"),
            (_, "GSD_CICEP_ON_SURFACE") => self.x("cicep"),
            (_, "GSD_CFRZR_ON_SURFACE") => self.x("cfrzr"),
            (_, "CPOFP_ON_SURFACE") => self.x("cpofp"),
            (_, "INST_PRATE_ON_SURFACE") => {
                let dt = self.dt.ok_or("needs the model time step (--dt): RAINNCV is the last step's precipitation")?;
                let nc = self.v("RAINNCV")?;
                let c = self.v("RAINCV").ok();
                Ok((0..self.n).into_par_iter().map(|i| (nc[i] + c.as_ref().map_or(0.0, |c| c[i])) / dt as f32).collect())
            }
            (_, "MAX_PRATE_ON_SURFACE") => self.v("PRATE_MAX").or_else(|_| need44("prate_max (1 h maximum precipitation rate)")),
            (_, "MAX_PRATE_1MIN_ON_SURFACE") => self.v("PREC_MAX_1MIN").or_else(|_| need44("the 1 min maximum precipitation rate")),
            (_, "MAX_PRATE_5MIN_ON_SURFACE") => self.v("PREC_MAX_5MIN").or_else(|_| need44("the 5 min maximum precipitation rate")),
            (_, "MAX_PRATE_10MIN_ON_SURFACE") => self.v("PREC_MAX_10MIN").or_else(|_| need44("the 10 min maximum precipitation rate")),
            // ---------------- accumulations (template 4.8)
            (_, "ACM_APCP_ON_SURFACE") => self.s("total_precipitation"),
            (_, "ACM_WEASD_ON_SURFACE") => self.v("ACSNOW"),
            (_, "ACM_GRAUPEL_ON_SURFACE") => self.v("ACGRAUP"),
            (_, "ACM_FRAIN_ON_SURFACE") => self.v("ACFRAIN"),
            (_, "GSD_ACM_SNOD_ON_SURFACE") => self.map2(self.v("SNOWFALLAC"), |mm| mm / 1000.0),
            (_, "ACM_SSRUN_ON_SURFACE") => self.v("SFROFF"),
            (_, "ACM_BGRUN_ON_SURFACE") => self.v("UDROFF").map_err(|_| "needs UDROFF (subsurface runoff), which the hrrrv5 history does not write".into()),
            (_, "BUCKET_APCP_ON_SURFACE") => match self.v("PREC_ACC_C") {
                Ok(c) => self.zip2(self.v("PREC_ACC_NC"), Ok(c), |a, b| a + b),
                Err(_) => self.v("PREC_ACC_NC"),
            },
            (_, "BUCKET_WEASD_ON_SURFACE") => self.v("SNOW_ACC_NC"),
            (_, "BUCKET_GRAUPEL_ON_SURFACE") => self.bucket_graupel.clone().ok_or_else(|| "needs the previous hour's ACGRAUP (process frames in order)".into()),
            // ---------------- window extremes (template 4.8)
            (_, "MAX_WIND_ON_SPEC_HGT_LVL_ABOVE_GRND_10m") => self.v("WSPD10MAX"),
            (_, "MAX_UGD_ON_SPEC_HGT_LVL_ABOVE_GRND_10m") => self.wind(self.v("U10MAX"), self.v("V10MAX"), true).map_err(|_| "needs U10MAX/V10MAX (hourly maximum 10 m wind components), which the hrrrv5 diag stream does not write".into()),
            (_, "MAX_VGD_ON_SPEC_HGT_LVL_ABOVE_GRND_10m") => self.wind(self.v("U10MAX"), self.v("V10MAX"), false).map_err(|_| "needs U10MAX/V10MAX, which the hrrrv5 diag stream does not write".into()),
            (_, "MAX_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_2-5km") => self.v("UP_HELI_MAX"),
            (_, "GSD_MIN_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_2-5km") => self.v("UP_HELI_MIN").map_err(|_| "needs UP_HELI_MIN (2-5 km minimum updraft helicity): the hrrrv5 diag stream writes updraft_helicity_min only for 0-1, 0-2, 0-3 and 1-6 km".into()),
            (_, "GSD_MAX_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_0-2km") => self.v("UP_HELI_MAX02"),
            (_, "GSD_MIN_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_0-2km") => self.v("UP_HELI_MIN02"),
            (_, "GSD_MAX_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_0-3km") => self.v("UP_HELI_MAX03"),
            (_, "GSD_MIN_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_0-3km") => self.v("UP_HELI_MIN03"),
            (_, "GSD_MAX_REL_VORT_ON_SPEC_HGT_LVL_ABOVE_GRND_0-2km") => self.v("VORT_MAX02").map_err(|_| "needs an hourly 0-2 km maximum relative vorticity carrier, which no MPAS diag stream writes".into()),
            (_, "GSD_MAX_REL_VORT_ON_SPEC_HGT_LVL_ABOVE_GRND_0-1km") => self.v("VORT_MAX01").map_err(|_| "needs an hourly 0-1 km maximum relative vorticity carrier, which no MPAS diag stream writes".into()),
            (_, "MAX_GRAUPEL_HAIL_DIAMETER_IN_COLUMN") => self.v("HAIL_MAX2D"),
            (_, "MAX_GRAUPEL_HAIL_DIAMETER_AT_LOWEST_LVL") => self.v("HAIL_MAXK1"),
            (_, "AVE_DZDT_ON_SIGMA_LVL_0.5-0.8") => self.v("W_MEAN"),
            (_, "MAXVIG_ON_ENTIRE_ATMOS_SINGLE_LYR") => self.v("GRPL_MAX").map_err(|_| "needs an hourly maximum vertically integrated graupel carrier, which the hrrrv5 diag stream does not write".into()),
            (_, "MAX_REF_ON_SPEC_HGT_LVL_ABOVE_GRND_1km") => self.v("REFD_MAX"),
            (_, "MAX_REF_ON_ISOTHERMAL_-10C") => self.v("REFD_MAX_M10C").map_err(|_| "needs an hourly maximum -10 C reflectivity carrier, which the hrrrv5 diag stream does not write".into()),
            (_, "MAX_REFC_ON_ENTIRE_ATMOS") => self.v("REFC_MAX").map_err(|_| "needs an hourly maximum composite reflectivity carrier; refl10cm_max is the instantaneous column maximum (written as REFC)".into()),
            (_, "GSD_MAX_LTG_THREAT3_ON_ENTIRE_ATMOS") => self.v("LTG3_MAX").map_err(|_| "needs the McCaul lightning threat carrier (LTG3_MAX), which the hrrrv5 diag stream does not write".into()),
            // ---------------- smoke, dust, fire (off in hrrrv5)
            (_, "SMOKE_ON_SPEC_HGT_LVL_ABOVE_GRND_8m") | (_, "SMOKE_ON_ENTIRE_ATMOS_SINGLE_LYR") | (_, "BIOMASS_BURNING_EMISSIONS")
            | (_, "AOD_ON_ENTIRE_ATMOS_SINGLE_LYR") | (_, "AOD_ON_SURFACE") | (_, "MEAN_FIRE_RDIATV_PWR") | (_, "HWP_ON_SURFACE") => smoke(),
            // ---------------- NAM awphys: group A (surface and near-surface; crate::nam_awphys_a states each record)
            (_, "NAM_TMP_AGL") => self.cols()?.at_agl(NA::T, lev),
            (_, "NAM_SPFH_AGL") => self.cols()?.at_agl(NA::Q, lev),
            (_, "NAM_PRES_AGL") => self.cols()?.at_agl(NA::P, lev),
            (_, "NAM_TMP_PDIFF") => self.cols()?.pdiff_layer(NA::T, lev, lev2()?),
            (_, "NAM_RH_PDIFF") => self.cols()?.pdiff_layer(NA::Rh, lev, lev2()?),
            (_, "NAM_UGRD_PDIFF") => { let c = self.cols()?; self.wind(c.pdiff_layer(NA::U, lev, lev2()?), c.pdiff_layer(NA::V, lev, lev2()?), true) }
            (_, "NAM_VGRD_PDIFF") => { let c = self.cols()?; self.wind(c.pdiff_layer(NA::U, lev, lev2()?), c.pdiff_layer(NA::V, lev, lev2()?), false) }
            (_, "NAM_RH_SIGMA_LYR") => self.cols()?.sigma_rh(lev, lev2()?),
            (_, "NAM_HGT_WETBULB_ZERO") => self.cols()?.wet_bulb_zero(&self.v("T2")?, &self.v("Q2")?, &self.v("PSFC")?),
            (_, "NAM_HGT_0C") => self.cols()?.freezing_level(&self.v("T2")?),
            (_, "NAM_VIS") => {
                let q = |n: &str| self.v3(n, 0).or_else(|_| Ok::<Vec<f32>, String>(vec![0.0; self.n]));
                // the convective scheme's rain at the output time (woof-nam's hand-off carrier, kg m-2 s-1); a frame
                // from a run with no convection scheme has none
                let conv = self.v("NAM_CONV_PRATE").ok();
                self.cols()?.visibility(&q("QCLOUD")?, &q("QRAIN")?, &q("QICE")?, &q("QSNOW")?, conv.as_deref())
            }
            (_, "NAM_PRES_TROP") => self.cols()?.tropopause(NA::P),
            (_, "NAM_TMP_TROP") => self.cols()?.tropopause(NA::T),
            (_, "NAM_UGRD_TROP") => { let c = self.cols()?; self.wind(c.tropopause(NA::U), c.tropopause(NA::V), true) }
            (_, "NAM_VGRD_TROP") => { let c = self.cols()?; self.wind(c.tropopause(NA::U), c.tropopause(NA::V), false) }
            (_, "NAM_PRES_MAXWIND") => self.cols()?.max_wind(NA::P),
            (_, "NAM_UGRD_MAXWIND") => { let c = self.cols()?; self.wind(c.max_wind(NA::U), c.max_wind(NA::V), true) }
            (_, "NAM_VGRD_MAXWIND") => { let c = self.cols()?; self.wind(c.max_wind(NA::U), c.max_wind(NA::V), false) }
            (_, "NAM_HGT_PBL") => self.cols()?.pbl_height(),
            (_, "NAM_UGRD_PBL") => { let c = self.cols()?; self.wind(c.pbl_mean_wind(NA::U), c.pbl_mean_wind(NA::V), true) }
            (_, "NAM_VGRD_PBL") => { let c = self.cols()?; self.wind(c.pbl_mean_wind(NA::U), c.pbl_mean_wind(NA::V), false) }
            (_, "NAM_VRATE_PBL") => self.cols()?.ventilation(),
            (_, "NAM_GUST") => self.col(CR::Gust),
            // io-max-fields keeps the 2 m RH extremes as fractions (capped 0.99); the record is in percent
            (_, "NAM_MAXRH_2m") => self.map2(self.v("RH02MAX"), |r| 100.0 * r),
            (_, "NAM_MINRH_2m") => self.map2(self.v("RH02MIN"), |r| 100.0 * r),
            // ---------------- NAM nest hiresf (crate::nam_awphys_a states each record)
            (_, "NAM_TMP_MSL") => self.cols()?.at_msl(NA::T, lev),
            (_, "NAM_UGRD_MSL") => { let c = self.cols()?; self.wind(c.at_msl(NA::U, lev), c.at_msl(NA::V, lev), true) }
            (_, "NAM_VGRD_MSL") => { let c = self.cols()?; self.wind(c.at_msl(NA::U, lev), c.at_msl(NA::V, lev), false) }
            (_, "NAM_PRES_PDIFF") => self.cols()?.pdiff_layer(NA::P, lev, lev2()?),
            (_, "NAM_SPFH_PDIFF") => self.cols()?.pdiff_layer(NA::Q, lev, lev2()?),
            (_, "NAM_POT_PDIFF") => self.cols()?.pdiff_potential_temperature(lev, lev2()?),
            (_, "NAM_DPT_PDIFF") => self.cols()?.pdiff_dewpoint(lev, lev2()?),
            (_, "NAM_PWAT_PDIFF") => {
                let vol = self.nz * self.n;
                let qv = &self.state_mass[M::Q as usize * vol..(M::Q as usize + 1) * vol];
                self.cols()?.pdiff_of(qv, lev, lev2()?, true)
            }
            (_, "NAM_VVEL_PDIFF") => self.cols()?.pdiff_of(self.omega_native, lev, lev2()?, false),
            (_, "NAM_HGT_MAXWIND") => self.cols()?.max_wind(NA::Z),
            (_, "NAM_RH_HYBRID") => self.cols()?.rh_level(k()),
            (_, "NAM_TCOND_HYBRID") => {
                let vol = self.nz * self.n;
                let species: Vec<&[f32]> = ["QCLOUD", "QRAIN", "QICE", "QSNOW"]
                    .iter()
                    .filter_map(|name| self.vars.get(*name).filter(|v| v.len() == vol).map(Vec::as_slice))
                    .collect();
                self.cols()?.total_condensate(&species, k())
            }
            (_, s) if s.starts_with("NAM_TCOL:") || s.starts_with("NAM_TCOL<") => {
                // NAM_TCOL:QCLOUD+QRAIN (column total of the named carriers), NAM_TCOL<273.15:QCLOUD (only the
                // layers colder than that)
                let rest = &s["NAM_TCOL".len()..];
                let (cold, names) = match rest.split_once(':') {
                    Some((c, nms)) => (c.strip_prefix('<').and_then(|t| t.parse::<f64>().ok()), nms),
                    None => (None, rest),
                };
                let vol = self.nz * self.n;
                let mut sum = vec![0.0f32; vol];
                for name in names.split('+') {
                    let q = self.vars.get(name).filter(|v| v.len() == vol).ok_or_else(|| format!("the frame carries no 3-D {name}"))?;
                    sum.par_iter_mut().zip(q.par_iter()).for_each(|(x, y)| if y.is_finite() { *x += y });
                }
                self.cols()?.column_integral(&sum, cold)
            }
            (_, s) if s.starts_with("iso:") => {
                // a 3-D frame carrier on an isobaric surface, e.g. iso:F_RIMEF (the RIME record)
                let name = &s[4..];
                let vol = self.nz * self.n;
                let a = self.vars.get(name).filter(|v| v.len() == vol).ok_or_else(|| format!("the frame carries no 3-D {name}"))?;
                self.cols()?.iso_of(a, lev)
            }
            (_, "NAM_BRTMP") => self.cols()?.brightness_temperature(&self.v("RLWTOA")?),
            // ---------------- sea level (NCEP names)
            (_, "PRMSL_ON_MEAN_SEA_LVL") => self.s("mslp"),
            // Eta/NAM membrane reduction: the model's own sea-level pressure carrier (MSLP), never a substitute.
            (_, "MSLET_ON_MEAN_SEA_LVL") => self.v("MSLP").map_err(|_| "needs MSLP (the model's membrane sea-level pressure) in the frame".into()),
            // ---------------- NAM column records, all from the one column pass ([`crate::column_pass`] states each)
            (_, "NAM_RETOP_ON_ENTIRE_ATMOS") => self.col(CR::Retop),
            (_, "NAM_REFD_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.col(CR::RefdAgl(lev)),
            (_, "NAM_LFTX_ON_ISOBARIC_SFC_500-1000hpa") => self.col(CR::Lftx),
            (_, "NAM_PLI_ON_SPEC_PRES_ABOVE_GRND_30-0mb") => self.col(CR::Pli),
            (_, "NAM_4LFTX_ON_SPEC_PRES_ABOVE_GRND_180-0mb") => self.col(CR::Best4),
            (_, "NAM_HINDEX_ON_SURFACE") => self.col(CR::Haines),
            (_, "NAM_CAPE_ON_SURFACE") => self.col(CR::Cape(CP::Surface)),
            (_, "NAM_CIN_ON_SURFACE") => self.col(CR::Cin(CP::Surface)),
            (_, "NAM_CAPE_ON_SPEC_PRES_ABOVE_GRND_180-0mb") => self.col(CR::Cape(CP::Best180)),
            (_, "NAM_CIN_ON_SPEC_PRES_ABOVE_GRND_180-0mb") => self.col(CR::Cin(CP::Best180)),
            (_, "NAM_VUCSH_ON_SPEC_HGT_LVL_ABOVE_GRND_0-6km") => self.shear(true),
            (_, "NAM_VVCSH_ON_SPEC_HGT_LVL_ABOVE_GRND_0-6km") => self.shear(false),
            (_, "NAM_HLCY_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.col(CR::Hlcy(lev)),
            // the storm motion of NAM's USTM/VSTM records, grid-relative like every vector record
            (_, "NAM_USTM_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.wind(self.col(CR::Ustm), self.col(CR::Vstm), true),
            (_, "NAM_VSTM_ON_SPEC_HGT_LVL_ABOVE_GRND") => self.wind(self.col(CR::Ustm), self.col(CR::Vstm), false),
            // ---------------- a frame carrier as it is (2-D, or one level of a 3-D carrier)
            (_, s) if s.starts_with("carrier:") => self.carrier(&s["carrier:".len()..]),
            _ => Err(format!("{name}: no source mapped")),
        }
    }
}

#[cfg(test)]
mod window_tests {
    use super::window_rule;

    #[test]
    fn nam_buckets() {
        let h = 3600;
        assert_eq!(window_rule("since:12h", 6 * h), Some(Ok(6 * h)));
        assert_eq!(window_rule("since:12h", 12 * h), Some(Ok(12 * h)));
        assert_eq!(window_rule("since:12h", 13 * h), Some(Ok(h)));
        assert_eq!(window_rule("since:3h", 6 * h), Some(Ok(3 * h)));
        assert_eq!(window_rule("since:3h", 4 * h), Some(Ok(h)));
        assert!(matches!(window_rule("since:3h!since:12h", 3 * h), Some(Err(_))));
        assert!(matches!(window_rule("since:3h!since:12h", 15 * h), Some(Err(_))));
        assert_eq!(window_rule("since:3h!since:12h", 6 * h), Some(Ok(3 * h)));
        assert_eq!(window_rule("last:1h", 6 * h), Some(Ok(h)));
        assert_eq!(window_rule("last-hour-label", 6 * h), None);
        // the 3 h bucket only in the 3-hourly files, never where it equals the 12 h accumulation
        let b3 = "since:3h@3h!since:12h";
        assert!(matches!(window_rule(b3, 4 * h), Some(Err(_))));
        assert!(matches!(window_rule(b3, 3 * h), Some(Err(_))));
        assert!(matches!(window_rule(b3, 15 * h), Some(Err(_))));
        assert!(matches!(window_rule(b3, 0), Some(Err(_))));
        assert_eq!(window_rule(b3, 12 * h), Some(Ok(3 * h)));
        assert_eq!(window_rule(b3, 6 * h), Some(Ok(3 * h)));
        // the initial time: a 0-0 h accumulation
        assert_eq!(window_rule("since:12h", 0), Some(Ok(0)));
    }
}

// ---------------------------------------------------------------- writing

/// A named statistical-window rule of a profile field (`window`), for products whose windows follow a
/// model's own buckets (NAM's awphys inventories: accumulations since the last 12 h and the last 3 h reset):
///
/// * `since:Nh` - from the last multiple of N hours before the valid time (lead 12 h -> 0-12, 13 h -> 12-13);
/// * `last:Nh` - the last N hours (at most the lead);
/// * `RULE@Nh` - as RULE, written only at leads that are multiples of N hours (NAM's 3 h bucket is in the
///   3-hourly files only);
/// * `RULE!since:Mh` - as RULE, but the record is left out when its window equals the `since:Mh` one (NAM
///   writes its 3 h bucket only where it differs from the 12 h accumulation: at 3 and 15 h it is absent).
///
/// At the initial time a rule's window is 0 (NAM writes its accumulations there as 0-0 h, zero).
///
/// Returns the window length in seconds, `Err(reason)` for a record the rule leaves out, `None` when
/// `spec` is not a rule (`last-hour-label` and the default rules are handled by the caller).
pub fn window_rule(spec: &str, lead_s: i64) -> Option<std::result::Result<i64, String>> {
    fn one(rule: &str, lead_s: i64) -> Option<i64> {
        let (kind, n) = rule.split_once(':')?;
        let hours: i64 = n.strip_suffix('h')?.parse().ok()?;
        if hours <= 0 {
            return None;
        }
        if lead_s <= 0 {
            return matches!(kind, "since" | "last").then_some(0);
        }
        let period = hours * 3600;
        match kind {
            "since" => Some(lead_s - ((lead_s - 1) / period) * period),
            "last" => Some(period.min(lead_s)),
            _ => None,
        }
    }
    let (main, unless) = match spec.split_once('!') {
        Some((a, b)) => (a, Some(b)),
        None => (spec, None),
    };
    let (main, every) = match main.split_once('@') {
        Some((a, b)) => (a, b.strip_suffix('h').and_then(|h| h.parse::<i64>().ok()).filter(|h| *h > 0)),
        None => (main, None),
    };
    let w = one(main, lead_s)?;
    if let Some(n) = every {
        if lead_s % (n * 3600) != 0 {
            return Some(Err(format!("window {spec}: written only every {n} h (left out at this hour, as in NCEP's files)")));
        }
    }
    if let Some(other) = unless.and_then(|u| one(u, lead_s)) {
        if other == w {
            return Some(Err(format!("window {spec}: the same window as {} at this hour (left out, as in NCEP's files)", unless.unwrap_or(""))));
        }
    }
    Some(Ok(w))
}

fn builder(f: &Field, li: usize, plane: &[f32], grid_def: &wx_core::grib2::GridDefinition, meta: &export::FrameMeta, opts: &Options, bucket: i64, flags: u8, init_unit: Option<u8>) -> Result<MessageBuilder> {
    let reference = export::utc(meta.start)?;
    let valid = export::utc(meta.valid)?;
    let lead_s = meta.valid - meta.start;
    let (unit, lead_v) = export::lead(lead_s)?;
    let lev = f.levels.get(li).copied().unwrap_or(0.0);
    let values: Vec<f64> = plane.iter().map(|&x| if x.is_finite() { f64::from(x) } else { f64::NAN }).collect();
    // Statistical window: accumulations from the start (ACM) or over the
    // bucket (BUCKET_*), extremes and averages over the last output interval.
    let stat = f.stat.map(|process| {
        let last_hour_label = f.window.as_deref() == Some("last-hour-label");
        let ruled = f.window.as_deref().and_then(|w| window_rule(w, lead_s)).and_then(|r| r.ok());
        let window = if let Some(w) = ruled {
            w
        } else if f.shortname.starts_with("BUCKET_") || f.stat != Some(1) || last_hour_label {
            bucket.min(lead_s)
        } else {
            lead_s
        };
        let (wu, wl) = export::lead(window).unwrap_or((1, 0));
        let (ou, ov) = export::lead(lead_s - window).unwrap_or((1, 0));
        let (u, off, len) = if wu == ou { (wu, ov, wl) } else { (13, (lead_s - window) as u32, window as u32) };
        // the initial time's 0-0 window, in the unit the reproduced file writes it in
        let u = if lead_s == 0 && window == 0 { init_unit.unwrap_or(u) } else { u };
        (process, u, off, len)
    });
    let product = ProductDefinition {
        template: if stat.is_some() { 8 } else { 0 },
        parameter_category: f.category,
        parameter_number: f.number,
        generating_process: export::GENERATING_PROCESS,
        forecast_time: stat.map_or(lead_v, |s| s.2),
        time_range_unit: stat.map_or(unit, |s| s.1),
        level_type: f.level_type,
        level_value: lev,
    };
    let is_wind = matches!(f.pname.as_str(), "UGRD" | "VGRD" | "USTM" | "VSTM" | "VUCSH" | "VVCSH" | "MAXUW" | "MAXVW");
    let mut m = MessageBuilder::new(f.discipline, values)
        .center(export::CENTRE, 0)
        .generating_process_identifier(export::GENERATING_PROCESS_ID)
        .master_table_version(export::MASTER_TABLES)
        .local_table_version(export::LOCAL_TABLES)
        .reference_time(reference)
        .grid(grid_def.clone())
        .product(product)
        .packing(match (f.decimal_scale, f.binary_scale) {
            (None, None) => PackingMethod::ComplexSpatial { bits_per_value: f.bits.unwrap_or(opts.bits), order: 2 },
            (d, e) => PackingMethod::ComplexSpatialScaled { decimal_scale: d.unwrap_or(0), binary_scale: e.unwrap_or(0), order: 2 },
        })
        // The grid section NCEP's own rapid-refresh GRIB2 carries (HRRR
        // wrfsfc, decoded with eccodes): earth shape 6 and resolution flags 8
        // on every message, so hex files sit on "the HRRR grid" in NOAA's tools.
        // Vector components are grid-relative (bit 0x08): earth-relative inputs
        // are rotated in `Ctx::wind`.
        .earth_shape(6)
        .resolution_flags(flags)
        .surface_scale_factors(f.level_scale, f.level2_scale);
    let _ = is_wind;
    if let Some(t2) = f.level2_type {
        let v2 = if f.levels2.len() == f.levels.len() { f.levels2[li] } else { f.levels2.first().copied().unwrap_or(0.0) };
        m = m.second_surface(t2, v2);
    }
    if let Some((process, u, _, len)) = stat {
        m = m.statistical_interval(StatisticalInterval { end_time: valid, statistical_process: process, time_unit: u, length: len });
    }
    let _ = &f.aerosol;
    Ok(m)
}

fn jobs_len_hint(fields: &[Field]) -> usize {
    fields.iter().map(message_count).sum()
}

/// Export one frame; returns its manifest record.
///
/// `gpu`: the card the derived column, isobaric-extra and ABSV planes are computed on. `rw_rrfs_upp` always passes
/// one (it stops when no card opens). With `None` every record that needs those planes is left out and named in the
/// manifest with the reason, and every other record is written: a processor-only check of the rest of the field set
/// (`examples/nmm_isobaric_check.rs`, `examples/frame_cpu.rs`).
pub fn export_frame(path: &Path, opts: &Options, devices: &mut Devices, gpu: Option<&crate::rrfs_gpu::RrfsGpu>, carry: &mut Carry) -> Result<Value> {
    let t0 = Instant::now();
    let mut timings: BTreeMap<&str, f64> = BTreeMap::new();
    let prof = load_profile(opts.profile_json.as_deref())?;
    let flags = prof.resolution_flags;
    let nmm_rule = prof.isobaric_rule.as_deref() == Some("nmm-isobaric");
    let mask_name = prof.mask_carrier.clone();
    let init_stats = prof.initial_window_stats.clone();
    let init_unit = prof.initial_window_unit;
    let prof_name = prof.name.clone();
    let fields = prof.fields;
    let meta = export::frame_meta(path, None)?;
    let n = meta.nx * meta.ny;
    let levels = isobaric_levels(&fields);
    let mut req: Request = serde_json::from_value(json!({
        "schema": crate::request::SCHEMA, "inputs": [path], "out": opts.out, "fields": "surface",
        "winds": "grid", "post_device": opts.post_device,
    }))
    .map_err(|e| fail(e.to_string()))?;
    req.levels_pa_override = Some(levels.clone());
    req.skip_vertical_extras = true;
    let t = Instant::now();
    let mut planes = export::compute(path, &req, devices, &meta)?;
    timings.insert("woof_post_groups_a_to_e", t.elapsed().as_secs_f64());
    let state = planes.state.take().ok_or_else(|| fail("the post kept no column state"))?;
    let nz = state.shape.nz;

    // ---- carriers, read in parallel (one netCDF handle per thread)
    let t = Instant::now();
    let mut names: Vec<String> = CARRIERS.iter().map(|s| s.to_string()).collect();
    names.extend(profile_carriers(&fields));
    if nmm_rule {
        // w on the mid layers as the model holds it, and MYJ TKE (q2 / 2)
        names.extend(["W_MASS", "TKE_PBL", "PINT", "MSLP", "PSFC"].map(String::from));
    }
    names.extend(NAM_C_CARRIERS.iter().map(|s| s.to_string()));
    names.extend(NAM_A_CARRIERS.iter().map(|s| s.to_string()));
    names.extend(NAM_H_CARRIERS.iter().map(|s| s.to_string()));
    if let Some(m) = &mask_name {
        names.push(m.clone());
    }
    names.sort();
    names.dedup();
    let vars: BTreeMap<String, Vec<f32>> = names.par_iter().filter_map(|name| read_var(path, name).map(|v| (name.clone(), v))).collect();
    timings.insert("read_carriers", t.elapsed().as_secs_f64());

    // ---- frame orientation: an MPAS frame carries earth-relative winds
    // (SINALPHA = 0, COSALPHA = 1); a WRF frame carries grid-relative ones.
    let earth_frame = match (read_var(path, "SINALPHA"), read_var(path, "COSALPHA")) {
        (Some(s), Some(c)) => s.iter().all(|x| x.abs() < 1e-6) && c.iter().all(|x| (x - 1.0).abs() < 1e-6),
        _ => true,
    };
    // On a Mercator output grid the grid axes are the earth's: earth-relative winds are grid-relative already.
    let earth_frame = earth_frame && meta.projection.map_proj != 3;
    let rot = lambert_rotation(&meta);

    // ---- GPU extras (column diagnostics, then isobaric interpolation of the extra 3-D fields) on their own thread,
    // in the same order on the same stream as before, while the cores run the CPU stages that do not read them (the
    // NMMB isobaric rule). Breakage it prevents: the cores idled through the column kernel (9 s an hour on the 3 km
    // CONUS nest) and then ran those stages after it.
    use rw_post::state::{InterfaceState, MassState as M};
    let vol = nz * n;
    let ivol = (nz + 1) * n;
    let mass = |slot: M| &state.mass[slot as usize * vol..(slot as usize + 1) * vol];
    let nan3 = vec![f32::NAN; vol];
    let carrier3 = |name: &str| vars.get(name).filter(|v| v.len() == vol).map(Vec::as_slice).unwrap_or(&nan3);
    // Packed on every core (one slot per task), not by a serial memcpy.
    let pack = |parts: Vec<&[f32]>| -> Vec<f32> {
        let mut out = vec![0.0f32; parts.len() * vol];
        out.par_chunks_mut(vol).zip(parts.par_iter()).for_each(|(d, s)| d.copy_from_slice(s));
        out
    };
    let t = Instant::now();
    let w = vars.get("W").filter(|w| w.len() == ivol);
    let w_mass: Vec<f32> = match (vars.get("W_MASS").filter(|w| w.len() == vol), w) {
        // a frame from a model whose w lives on the mid layers (NMMB) carries it there
        (Some(wm), _) => wm.clone(),
        (None, Some(w)) => (0..vol).into_par_iter().map(|i| 0.5 * (w[i] + w[i + n])).collect(),
        (None, None) => nan3.clone(),
    };
    let (p_full, tv) = (mass(M::PFull), mass(M::Tv));
    let omega_native: Vec<f32> = (0..vol)
        .into_par_iter()
        .map(|i| -(p_full[i] / (rw_post::consts::RD * tv[i])) * rw_post::consts::G * w_mass[i])
        .collect();
    timings.insert("omega_native", t.elapsed().as_secs_f64());
    let t_overlap = Instant::now();
    let (gpu_out, nmm, t_nmm) = std::thread::scope(|sc| -> Result<_> {
        let gpu_thread = sc.spawn(|| -> std::result::Result<(Vec<f32>, Vec<f32>, f64, f64), String> {
            // no card: the records made from these planes are left out, each with its reason (Ctx::x, Ctx::iso)
            let Some(gpu) = gpu else {
                return Ok((Vec::new(), Vec::new(), 0.0, 0.0));
            };
            let t = Instant::now();
            let v3 = pack(vec![
                mass(M::PFull), mass(M::Tk), mass(M::R), mass(M::ZMass), mass(M::U), mass(M::V),
                carrier3("QCLOUD"), carrier3("QICE"), carrier3("QRAIN"), carrier3("QSNOW"), carrier3("QGRAUP"),
                carrier3("REFL_10CM"), carrier3("CLDFRA_BL"),
            ]);
            let vi = [
                &state.interface[InterfaceState::PInt as usize * ivol..(InterfaceState::PInt as usize + 1) * ivol],
                &state.interface[InterfaceState::ZInt as usize * ivol..(InterfaceState::ZInt as usize + 1) * ivol],
            ]
            .concat();
            let nan2 = vec![f32::NAN; n];
            let sp = |id: &str| planes.surface.get(id).map(Vec::as_slice).unwrap_or(&nan2);
            let cv = |name: &str| vars.get(name).filter(|v| v.len() == n).map(Vec::as_slice).unwrap_or(&nan2);
            let s2 = [
                sp("terrain"), cv("PSFC"), cv("T2"), cv("Q2"), sp("shelter_pressure"), cv("U10"), cv("V10"), cv("PBLH"),
                sp("storm_motion_u"), sp("storm_motion_v"), sp("mlcape"), sp("freezing_height"), sp("highest_freezing_height"),
                sp("cloud_base"), sp("cloud_top"), sp("low_cloud"), sp("mid_cloud"), sp("high_cloud"), cv("RAINNCV"),
                cv("SNOWNCV"), cv("GRAUPELNCV"), cv("NAM_Q2_SPECIFIC"), cv("PSHLTR"),
            ]
            .concat();
            let extras = gpu.column(nz, n, &v3, &vi, &s2)?;
            drop(v3);
            let t_column = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let f3 = pack(vec![
                mass(M::Q), &omega_native, carrier3("QCLOUD"), carrier3("QICE"), carrier3("QRAIN"), carrier3("QSNOW"),
                carrier3("QGRAUP"), carrier3("QNWFA"), carrier3("QNIFA"), &w_mass,
            ]);
            let iso = gpu.isobaric(nz, n, p_full, &f3, ISO_FIELDS.len(), &levels)?;
            drop(f3);
            Ok((extras, iso, t_column, t.elapsed().as_secs_f64()))
        });

        // ---- the NMMB isobaric records (profile isobaric_rule = nmm-isobaric), every core
        let t = Instant::now();
        let nmm = if nmm_rule {
            let q2: Option<Vec<f32>> = vars.get("TKE_PBL").filter(|v| v.len() == vol).map(|v| v.par_iter().map(|x| 2.0 * x).collect());
            // the model's own interface pressures when the frame carries them
            let pint = match vars.get("PINT").filter(|v| v.len() == ivol) {
                Some(v) => v.as_slice(),
                None => &state.interface[InterfaceState::PInt as usize * ivol..(InterfaceState::PInt as usize + 1) * ivol],
            };
            let terrain = planes.surface.get("terrain").ok_or_else(|| fail("the nmm-isobaric rule needs the terrain plane"))?;
            let cols = crate::nmm_isobaric::Columns {
                nz, n, pmid: p_full, pint, t: mass(M::Tk), q: mass(M::Q), u: mass(M::U), v: mass(M::V), w: &w_mass,
                q2: q2.as_deref(), terrain,
                // the sea-level pressure the file carries (woof-nam's MSLET carrier): the 1000 hPa height agrees with it
                mslp: vars.get("MSLP").filter(|v| v.len() == n).map(Vec::as_slice),
            };
            Some(crate::nmm_isobaric::interpolate(&cols, &levels))
        } else {
            None
        };
        let t_nmm = t.elapsed().as_secs_f64();
        let gpu_out = gpu_thread.join().map_err(|_| fail("the GPU extras thread panicked"))?.map_err(fail)?;
        Ok((gpu_out, nmm, t_nmm))
    })?;
    let (extras, iso, t_column, t_iso) = gpu_out;
    timings.insert("gpu_extras_column", t_column);
    timings.insert("gpu_extras_isobaric", t_iso);
    timings.insert("nmm_isobaric", t_nmm);
    timings.insert("gpu_and_cpu_extras_overlapped", t_overlap.elapsed().as_secs_f64());

    // ---- GPU extras: absolute vorticity on the isobaric levels (grid-relative winds)
    let t = Instant::now();
    let plev_index: BTreeMap<i64, usize> = levels.iter().enumerate().map(|(i, p)| (p.round() as i64, i)).collect();
    let absv = match (gpu, &rot) {
        // an export with no card ([`export_frame`] with `gpu` None): ABSV is left out with its reason
        (None, _) => Vec::new(),
        (Some(gpu), Some((s, c, cone))) => {
            let (mapf, fcor) = map_factor(&meta, *cone);
            let nl = levels.len();
            let mut ug = vec![0.0f32; nl * n];
            let mut vg = vec![0.0f32; nl * n];
            ug.par_chunks_mut(n).zip(vg.par_chunks_mut(n)).enumerate().for_each(|(l, (ub, vb))| {
                let nmm_uv = nmm.as_ref().and_then(|r| r.as_ref().ok()).and_then(|p| Some((p.get("UGRD", levels[l])?, p.get("VGRD", levels[l])?)));
                let (u, v) = match &nmm_uv {
                    Some((u, v)) => (u, v),
                    None => (&planes.plev[l][4], &planes.plev[l][5]),
                };
                for i in 0..n {
                    if earth_frame {
                        ub[i] = u[i] * c[i] - v[i] * s[i];
                        vb[i] = v[i] * c[i] + u[i] * s[i];
                    } else {
                        ub[i] = u[i];
                        vb[i] = v[i];
                    }
                }
            });
            gpu.absv(meta.nx, meta.ny, nl, meta.projection.dx, &ug, &vg, &mapf, &fcor).map_err(fail)?
        }
        // a polar stereographic or Mercator output grid whose frame carries grid-relative winds (NAM's Alaska,
        // Hawaii and Puerto Rico nest grids): the same conformal vorticity with that grid's map factor
        (Some(gpu), None) if !earth_frame => match map_factor_conformal(&meta) {
            Some((mapf, fcor)) => {
                let nl = levels.len();
                let mut ug = vec![0.0f32; nl * n];
                let mut vg = vec![0.0f32; nl * n];
                ug.par_chunks_mut(n).zip(vg.par_chunks_mut(n)).enumerate().for_each(|(l, (ub, vb))| {
                    let nmm_uv = nmm.as_ref().and_then(|r| r.as_ref().ok()).and_then(|p| Some((p.get("UGRD", levels[l])?, p.get("VGRD", levels[l])?)));
                    let (u, v) = match &nmm_uv {
                        Some((u, v)) => (u, v),
                        None => (&planes.plev[l][4], &planes.plev[l][5]),
                    };
                    ub.copy_from_slice(&u[..n]);
                    vb.copy_from_slice(&v[..n]);
                });
                gpu.absv(meta.nx, meta.ny, nl, meta.projection.dx, &ug, &vg, &mapf, &fcor).map_err(fail)?
            }
            None => Vec::new(),
        },
        (Some(_), None) => Vec::new(),
    };
    timings.insert("gpu_extras_absv", t.elapsed().as_secs_f64());

    // ---- bucket graupel from the previous frame
    let acg = vars.get("ACGRAUP").filter(|v| v.len() == n).cloned();
    let bucket_graupel = match (&carry.acgraup, &acg) {
        (Some(prev), Some(now)) if meta.valid - carry.valid == opts.bucket_seconds => {
            Some(now.par_iter().zip(prev.par_iter()).map(|(a, b)| a - b).collect())
        }
        _ => None,
    };

    // ---- the column records (CAPE, CIN, lifted indices, helicity, shear, echo top, gust ...), all from
    // one pass over each column, before the records are written
    let t = Instant::now();
    let col_recs = column_records(&fields);
    let colpass = (!col_recs.is_empty()).then(|| crate::column_pass::run(&column_view(n, nz, &state.mass, &state.interface, &vars), &col_recs));
    timings.insert("column_pass", t.elapsed().as_secs_f64());

    let ctx = Ctx {
        n,
        nx: meta.nx,
        ny: meta.ny,
        nz,
        surface: &planes.surface,
        plev_index,
        plev: &planes.plev,
        iso: &iso,
        iso_levels: &levels,
        absv: &absv,
        extras: &extras,
        vars: &vars,
        state_mass: &state.mass,
        state_int: &state.interface,
        omega_native: &omega_native,
        rot: rot.as_ref(),
        earth_frame,
        lead: meta.valid - meta.start,
        dt: opts.dt_seconds,
        bucket_graupel,
        nmm: nmm.as_ref(),
        card: gpu.is_some(),
        colpass: colpass.as_ref(),
    };
    let _ = (ctx.nx, ctx.ny, ctx.lead);

    // ---- plane -> message -> bytes for every (field, level), all cores.
    // Each job keeps only its packed message: holding every plane (and its
    // f64 copy for the packer) of a 1800 x 1060 frame at once took a 64 GB host past
    // 60 GB and the kernel killed the export.
    let t = Instant::now();
    let lead_s = meta.valid - meta.start;
    let pad = read_pad(path, meta.nx, meta.ny)?;
    let grid_def = match &pad {
        Some(pd) => {
            // section 3 of the full grid: the writer reads only its first and last point from the coordinates
            let fnn = pd.nx * pd.ny;
            let (mut la, mut lo) = (vec![0.0f64; fnn], vec![0.0f64; fnn]);
            la[0] = pd.corners[0];
            lo[0] = pd.corners[1];
            la[fnn - 1] = pd.corners[2];
            lo[fnn - 1] = pd.corners[3];
            grid::definition(&meta.projection, pd.nx, pd.ny, &la, &lo)?
        }
        None => grid::definition(&meta.projection, meta.nx, meta.ny, &meta.lat, &meta.lon)?,
    };
    let mask: Option<&Vec<f32>> = match &mask_name {
        Some(m) => Some(vars.get(m).filter(|v| v.len() == n).ok_or_else(|| {
            refuse(format!("the profile masks the output grid with {m}, which the frame does not carry, so points outside the model would be written as data"))
        })?),
        None => None,
    };
    let jobs: Vec<(usize, usize)> = fields.iter().enumerate().flat_map(|(fi, f)| (0..message_count(f)).map(move |li| (fi, li))).collect();
    // per record: wall seconds of its plane and of its encoding (the manifest's record_seconds: where an hour goes)
    let rec_t: std::sync::Mutex<Vec<(usize, usize, f64, f64)>> = std::sync::Mutex::new(Vec::with_capacity(jobs_len_hint(&fields)));
    let packed: Vec<std::result::Result<Vec<u8>, String>> = jobs
        .par_iter()
        .map(|&(fi, li)| {
            let tj = Instant::now();
            let f = &fields[fi];
            let rule = f.window.as_deref().and_then(|w| window_rule(w, lead_s));
            if let Some(Err(why)) = &rule {
                return Err(why.clone());
            }
            // An accumulation under a window rule is written at the initial time as a 0-0 h window (NAM's
            // awphys00 carries APCP/ACPCP so); every other statistic has no window there.
            let zero_ok = f.stat.is_some_and(|st| init_stats.contains(&st)) && matches!(rule, Some(Ok(0)));
            if f.stat.is_some() && lead_s == 0 && !zero_ok {
                return Err("zero-length statistical window at the initial time".to_string());
            }
            let mut p = match f.shortname.split_once("|nan=") {
                Some((src, fill)) => {
                    let fill: f32 = fill.parse().map_err(|_| format!("{}: the |nan= value is not a number", f.shortname))?;
                    let mut g = f.clone();
                    g.shortname = src.to_string();
                    let mut q = ctx.plane(&g, li)?;
                    q.par_iter_mut().for_each(|x| {
                        if !x.is_finite() {
                            *x = fill
                        }
                    });
                    q
                }
                None => ctx.plane(f, li)?,
            };
            if let Some(mask) = mask {
                p.par_iter_mut().zip(mask.par_iter()).for_each(|(x, &m)| {
                    if !(m >= 0.5) {
                        *x = f32::NAN
                    }
                });
            }
            if p.iter().all(|x| !x.is_finite()) {
                return Err("missing in every grid point".into());
            }
            let p = match &pad {
                Some(pd) => {
                    let mut full = vec![f32::NAN; pd.nx * pd.ny];
                    full.par_chunks_mut(pd.nx).enumerate().for_each(|(j, row)| {
                        if j >= pd.j0 && j < pd.j0 + meta.ny {
                            let src = &p[(j - pd.j0) * meta.nx..(j - pd.j0 + 1) * meta.nx];
                            row[pd.i0..pd.i0 + meta.nx].copy_from_slice(src);
                        }
                    });
                    full
                }
                None => p,
            };
            // At the reproduced file's decimal scale a plane whose range is far beyond that file's (a field NCEP wrote
            // all zero, with an arbitrary D) does not fit 32 bits: the scale is lowered one digit at a time until it
            // fits, never the hour lost (each step is a tenth of the precision, only for that plane).
            let tp = tj.elapsed().as_secs_f64();
            let mut g = f.clone();
            let mut tries = 0;
            loop {
                let m = builder(&g, li, &p, &grid_def, &meta, opts, opts.bucket_seconds, flags, init_unit).map_err(|e| format!("FATAL {e}"))?;
                match wx_core::grib2::Grib2Writer::new().add_message(m).to_bytes() {
                    Ok(b) => {
                        rec_t.lock().unwrap_or_else(|e| e.into_inner()).push((fi, li, tp, tj.elapsed().as_secs_f64() - tp));
                        break Ok(b);
                    }
                    Err(e) if e.to_string().contains("more than 32 bits") && g.decimal_scale.is_some() && tries < 12 => {
                        g.decimal_scale = g.decimal_scale.map(|d| d - 1);
                        tries += 1;
                    }
                    Err(e) => break Err(format!("FATAL GRIB2 encoding of {} ({} level {}): {e}", f.shortname, f.pname, f.levels.get(li).copied().unwrap_or(0.0))),
                }
            }
        })
        .collect();
    timings.insert("planes_and_encode", t.elapsed().as_secs_f64());
    let mut bytes: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
    let mut all: Vec<u8> = Vec::new();
    let mut all_count = 0usize;
    let mut written: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
    let mut omitted: Vec<Value> = Vec::new();
    // A field with pair_next is held until the next job: both written -> one two-field message.
    let mut held: Option<Vec<u8>> = None;
    for (ji, (&(fi, li), g)) in jobs.iter().zip(packed.into_iter()).enumerate() {
        let f = &fields[fi];
        let lev = f.levels.get(li).copied();
        let pairs_with_next = f.pair_next && message_count(f) == 1 && jobs.get(ji + 1).is_some_and(|&(fj, _)| fj == fi + 1);
        match g {
            Ok(b) => {
                if opts.file_name.is_some() {
                    if pairs_with_next {
                        if let Some(h) = held.take() {
                            all.extend_from_slice(&h);
                            all_count += 1;
                        }
                        held = Some(b.clone());
                    } else if let Some(h) = held.take() {
                        match merge_two_field_message(&h, &b) {
                            Some(m) => all.extend_from_slice(&m),
                            None => {
                                all.extend_from_slice(&h);
                                all.extend_from_slice(&b);
                                all_count += 1;
                            }
                        }
                        all_count += 1;
                    } else {
                        all.extend_from_slice(&b);
                        all_count += 1;
                    }
                }
                bytes.entry(f.datset.as_str()).or_default().extend_from_slice(&b);
                written.entry(f.datset.as_str()).or_default().push(json!({"shortname": f.shortname, "level": lev}));
            }
            Err(why) if why.starts_with("FATAL") => return Err(fail(why)),
            Err(why) => {
                if let Some(h) = held.take() {
                    all.extend_from_slice(&h);
                    all_count += 1;
                }
                omitted.push(json!({"field": fi, "shortname": f.shortname, "datset": f.datset, "level": lev, "reason": why}))
            }
        }
    }
    if let Some(h) = held.take() {
        all.extend_from_slice(&h);
        all_count += 1;
    }
    let empty = Vec::new();
    let two = bytes.get("POSTTWO").unwrap_or(&empty);
    let reference = chrono::DateTime::from_timestamp(meta.start, 0).ok_or_else(|| refuse("bad start time"))?;
    let stem = format!("{}.t{}z", opts.prefix, reference.format("%H"));
    let fhr = format!("f{:03}", lead_s / 3600);
    let mut files = Vec::new();
    std::fs::create_dir_all(&opts.out)?;
    if let Some(pattern) = &opts.file_name {
        let name = pattern
            .replace("{HH}", &reference.format("%H").to_string())
            .replace("{FFF}", &format!("{:03}", lead_s / 3600))
            .replace("{FF}", &format!("{:02}", lead_s / 3600));
        let dest = opts.out.join(&name);
        export::write_atomic(&dest, &all)?;
        files.push(json!({"path": name, "kind": prof_name, "bytes": all.len(), "messages": all_count}));
    }
    for (kind, set) in [("prslev", "POSTPRS"), ("natlev", "POSTNAT"), ("testbed", "POSTTWO")] {
        if opts.file_name.is_some() {
            break;
        }
        let mut b = if set == "POSTTWO" { Vec::new() } else { bytes.get(set).cloned().unwrap_or_default() };
        b.extend_from_slice(two);
        let dest = opts.out.join(format!("{stem}.{kind}.{fhr}.grib2"));
        export::write_atomic(&dest, &b)?;
        let count = written.get(set).map_or(0, Vec::len) + if set == "POSTTWO" { 0 } else { written.get("POSTTWO").map_or(0, Vec::len) };
        files.push(json!({"path": dest.file_name().unwrap().to_string_lossy(), "kind": kind, "bytes": b.len(), "messages": count}));
    }
    // carry for the next frame
    carry.valid = meta.valid;
    carry.acgraup = acg;

    // per field row: a field set may list one shortname in many rows (NAM's awphys: one row per record), so the
    // count matches the row, not the name (matching by name subtracted every row's misses from each, underflowing)
    let field_status: Vec<Value> = fields
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let total = message_count(f);
            let miss: Vec<&Value> = omitted.iter().filter(|o| o["field"] == fi).collect();
            json!({"datset": f.datset, "shortname": f.shortname, "pname": f.pname,
                   "grib": format!("{}.{}.{}", f.discipline, f.category, f.number), "level_type": f.level_type,
                   "template": if f.stat.is_some() { 8 } else { 0 }, "messages": total, "written": total - miss.len(),
                   "reason": miss.first().map(|o| o["reason"].clone())})
        })
        .collect();
    let mut rt = rec_t.into_inner().unwrap_or_else(|e| e.into_inner());
    let (plane_sum, encode_sum): (f64, f64) = rt.iter().fold((0.0, 0.0), |(a, b), r| (a + r.2, b + r.3));
    rt.sort_by(|a, b| (b.2 + b.3).total_cmp(&(a.2 + a.3)));
    let record_seconds = json!({
        "plane_sum": plane_sum, "encode_sum": encode_sum, "records": rt.len(),
        "slowest": rt.iter().take(40).map(|r| json!({"shortname": fields[r.0].shortname, "level": fields[r.0].levels.get(r.1),
                                                     "plane_s": r.2, "encode_s": r.3})).collect::<Vec<_>>(),
    });
    Ok(json!({
        "source": path.display().to_string(),
        "profile": prof.name,
        "record_seconds": record_seconds,
        "valid": crate::export::utc(meta.valid)?.format("%Y-%m-%dT%H:%M:%SZ").to_string(),
        "reference_time": crate::export::utc(meta.start)?.format("%Y-%m-%dT%H:%M:%SZ").to_string(),
        "files": files,
        "fields": field_status,
        "devices": planes.devices,
        "extras_device": gpu.map(|g| g.label.clone()),
        "earth_relative_input_winds": earth_frame,
        "winds_written": "grid-relative (resolution flags 0x38) where a Lambert rotation exists",
        "vertical_source": planes.vertical_source,
        "pressure_source": planes.pressure_source,
        "woof_post_timings": planes.timings,
        "timings": timings,
        "seconds": t0.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod profile_identity_tests {
    use super::*;

    /// Identities of the built-in RRFS v2 field-set table, as NCEP's RRFS GRIB2 files write the same
    /// records (the operational prslev and 2dfld inventories): composite reflectivity, VIL, total cloud
    /// cover and precipitable water on the entire atmosphere as a single layer (code table 4.5, 200); an
    /// isobaric set that ends at 1000 hPa; the runoff records' window, the last hour ending at the lead;
    /// precipitation's window from the initial time. TCOLW and TCOLI are on the same level type as the
    /// other column totals.
    #[test]
    fn field_set_identities() {
        let fields = profile();
        let named = |name: &str| fields.iter().find(|f| f.shortname == name).unwrap_or_else(|| panic!("{name}"));
        for name in ["REFC_ON_ENTIRE_ATMOS", "VIL_ON_ENTIRE_ATMOS", "INST_TCDC_ON_ENTIRE_ATMOS",
                     "TCOLW_ON_ENTIRE_ATMOS", "TCOLI_ON_ENTIRE_ATMOS", "PWAT_ON_ENTIRE_ATMOS_SINGLE_LYR"] {
            assert_eq!(named(name).level_type, 200, "{name}: entire atmosphere (single layer)");
        }
        for f in fields.iter().filter(|f| f.level_type == 100) {
            assert!(!f.levels.contains(&101320.0), "{}: the isobaric set stops at 1000 hPa", f.shortname);
        }
        assert_eq!(named("TMP_ON_ISOBARIC_SFC").levels.len() + named("HGT_ON_ISOBARIC_SFC").levels.len() > 0, true);
        for name in ["ACM_SSRUN_ON_SURFACE", "ACM_BGRUN_ON_SURFACE"] {
            assert_eq!(named(name).window.as_deref(), Some("last-hour-label"), "{name}");
        }
        assert_eq!(named("ACM_APCP_ON_SURFACE").window, None, "precipitation keeps its run-total window");
    }

    #[test]
    fn reflected_sunlight_uses_the_albedo_the_sun_met() {
        assert!(CARRIERS.contains(&"ALBSOL"), "read from the frame");
        let mut vars = BTreeMap::from([("ALBEDO".to_string(), vec![0.5f32])]);
        assert_eq!(ground_albedo(&vars), "ALBEDO");
        vars.insert("ALBSOL".to_string(), vec![0.2f32]);
        assert_eq!(ground_albedo(&vars), "ALBSOL");
    }

    #[test]
    fn reflectivity_no_echo_floor() {
        let v = no_echo_floor(vec![-35.0, -20.5, -20.0, -3.25, 47.5, f32::NAN]);
        assert_eq!(&v[..5], &[-20.0, -20.0, -20.0, -3.25, 47.5]);
        assert!(v[5].is_nan(), "missing stays missing");
    }
}
