//! The case-9 lateral-boundary-condition stream builder.
//!
//! A transcription of `init_atm_case_lbc` (`mpas_init_atm_cases.F`, MPAS
//! v8.4.2 mpas_init_atm_cases.F:5434-6218): per boundary time, read one WPS intermediate file, horizontally
//! and vertically interpolate to the regional mesh, run the same base-state +
//! hydrostatic chain the init case runs, and write the `lbc` stream — one
//! CDF-5 file per boundary time carrying FULL-MESH fields (`lbc_u` over every
//! edge, the cell fields over every cell), not a boundary strip.  Which
//! elements the consuming model reads out of them is the model's business.
//!
//! ## What is shared with case 7 and what is not
//! The met reader (`init::metfile`), the horizontal interpolation
//! (`init::hinterp`), the vertical kernel (`init::vinterp`), the mesh/metric
//! reading (`init::capsule`) and the constants (`init::dynamics::constants`,
//! [`crate::init::dynamics::rslf`]) are the case-7 machinery, reused as-is.
//! The pipeline around them is NOT case 7 and is transcribed separately,
//! because `init_atm_case_lbc` genuinely differs line-by-line:
//!
//! * only nine met fields are consumed (`UU VV TT RH SPECHUMD GHT SOILHGT
//!   PRES PRESSURE`); no soil, no snow, no sea ice, no skin temperature, and
//!   therefore no land-sea interpolation mask anywhere;
//! * there is no PSFC: the isobaric branch leaves the surface pressure row at
//!   zero and the pressure column substitutes `1.0` (log = 0) at the surface
//!   before the sentinel sorts it out of the profile;
//! * edge wind columns extrapolate LINEARLY (`extrap = 1`) where case 7 uses
//!   constant — `interp_edge_column` in `init::dynamics` documents the same
//!   difference from the other side;
//! * the first `rho_zz` is formed with NO virtual-temperature factor at all
//!   (case 7 uses `rvord - 1` there); the hydrostatic loop, `theta_m` and the
//!   final recovery all use the literal `1.61`, as in case 7's
//!   `VirtualFactor::ReproduceFortran` arm;
//! * relative humidity is never rewritten with respect to ice, and no surface
//!   or soil companion field is produced.
//!
//! ## The other route through this module
//! Everything above builds a boundary state from an external model's first
//! guess.  [`parent`] builds one from another run's own output instead —
//! a parent's prognostic state, sampled onto the child's cells and edges and
//! remapped onto its levels, which is what a cascade of separate runs needs.
//! Which route runs is decided by a row of the driving-source registry in
//! [`source`], never by a switch naming a model, and both routes emit through
//! the same [`emit`] writer, so the file a consumer reads is the same file
//! either way.
//!
//! ## The garbage cell
//! On a culled regional mesh some outer edges have one adjacent cell; the
//! file stores `0` in `cellsOnEdge` there (measured on the reference cull:
//! 756 such edges).  Native MPAS redirects index 0 to the allocated-but-never
//! -written cell `nCells+1`, whose fields hold their post-allocation default
//! of `0.0`.  This module reproduces that arithmetic — a stored 0 contributes
//! `0.0` to every average it appears in — rather than clamping to a real
//! cell, because the clamp would put a real cell's column where the reference
//! put zeros.

#![allow(clippy::needless_range_loop)]

pub mod compare;
pub mod emit;
pub mod parent;
pub mod projection;
pub mod source;
pub mod sphere;

use std::path::PathBuf;

use rayon::prelude::*;

use crate::error::{MpasError, MpasResult};
use crate::init::capsule::{self, MeshGeometry, VerticalMetrics};
use crate::init::dynamics::constants::{CP, CV, GRAVITY, P0, RGAS, T0B};
use crate::init::dynamics::rslf;
use crate::init::hinterp::{
    interp_sequence, InterpContext, LatLonProjection, Method, Slab, Underflow,
};
use crate::init::metfile::{read_lbc_met_file, MetSlab, IPROJ_GAUSS, IPROJ_LATLON};
use crate::init::vinterp::{
    sorted_column, vertical_interp, Extrap, SURFACE_LEVEL_TAG, SURFACE_SENTINEL,
};
use crate::init::DEG_PER_RAD;

const MSGVAL: f32 = -1.0e30;

/// `config_physics_mode` (the engine's correct-mode key, gpuwm/correct_mode.py): `Exact` reproduces native
/// `init_atm_case_lbc` (MPAS-A v8.4.2) word for word; `Correct` applies the corrections of the
/// patched init_atmosphere, each named by its finding id:
///
/// * IN4: edge winds extrapolate below and above the first-guess column with the same CONSTANT
///   rule as the initial conditions (`init_atm_case_gfs`, [`crate::init::dynamics::interp_edge_column`]),
///   so initial and boundary winds agree for the same input at the same valid time.  Native case 9
///   extrapolates linearly; the two routines differ only in that flag, with no comment, and the
///   commit that wrote case 9 says it borrows from case 7.
/// * IN5: every record of a boundary time's intermediate file must carry that valid time (hdate).
///   Native case 9 opens the hour's file for any time in the hour and stamps its data with the
///   requested time without checking.
/// * IN7: the first guess's own cloud water, rain, ice, snow and graupel, and their numbers, are
///   carried on every boundary time (`first_guess_hydrometeors`).  Native case 9 zeroes `lbc_scalars`
///   and fills only `qv`, so every cloud and all rain stopped at the edge of the region.
///
/// The default is `Correct` (2.9.0: correct mode is the engine default, fixed means default).
/// `Exact` stays selectable, and every identity proof against native names it explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PhysicsMode {
    Exact,
    #[default]
    Correct,
}

impl PhysicsMode {
    /// Parse `--physics-mode`.  Anything but `exact` or `correct` is refused, so a typo never
    /// silently means exact.
    pub fn parse(text: &str) -> Result<PhysicsMode, String> {
        match text {
            "exact" => Ok(PhysicsMode::Exact),
            "correct" => Ok(PhysicsMode::Correct),
            other => Err(format!(
                "--physics-mode takes exact or correct, not \"{other}\"; exact reproduces native init_atmosphere v8.4.2, correct applies IN4 and IN5"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PhysicsMode::Exact => "exact",
            PhysicsMode::Correct => "correct",
        }
    }

    /// The finding ids this mode changes in the boundary producer.
    pub fn corrections(self) -> Vec<String> {
        match self {
            PhysicsMode::Exact => Vec::new(),
            PhysicsMode::Correct => vec!["IN4".to_string(), "IN5".to_string(), "IN6".to_string()],
        }
    }

    /// The finding ids a run changes: the mode's own, and IN7 when the hydrometeors are read.
    pub fn corrections_with(self, hydrometeors: bool) -> Vec<String> {
        let mut out = self.corrections();
        if hydrometeors {
            out.push("IN7".to_string());
        }
        out
    }

    /// IN4: the edge-wind extrapolation rule.
    pub fn edge_wind_extrap(self) -> Extrap {
        match self {
            PhysicsMode::Exact => Extrap::Linear,
            PhysicsMode::Correct => Extrap::Constant,
        }
    }
}

/// IN5: refuse a boundary file whose records are not valid at the requested time.  A record's
/// `hdate` is `YYYY-MM-DD_HH:MM:SS`, possibly shortened to the hour or minute by its writer.
pub fn check_valid_time<'a>(slabs: impl IntoIterator<Item = &'a MetSlab>, valid_time: &str, path: &std::path::Path) -> MpasResult<()> {
    let want = valid_time.get(..19).unwrap_or(valid_time);
    for slab in slabs {
        let mut have = slab.hdate.trim_end().to_string();
        if have.len() == 13 {
            have.push_str(":00:00");
        } else if have.len() == 16 {
            have.push_str(":00");
        }
        if have.get(..19).unwrap_or(&have) != want {
            return Err(MpasError::Refusal(format!(
                "{}: field {} is valid at {}, not at the requested boundary time {want}.  Stale or mislabelled first-guess data would be written as the boundary state of another time (IN5, --physics-mode correct)",
                path.display(),
                slab.field.trim_end(),
                slab.hdate.trim_end()
            )));
        }
    }
    Ok(())
}

/// The literal `1.61` the Fortran uses in the hydrostatic loop, in `theta_m`
/// and in the recovery of `lbc_theta` — not `rvord - 1`.  See
/// `init::dynamics` for the history of that mix; the lbc case carries no
/// switch because `init_atm_case_lbc` has no `rvord - 1` site at all.
const VIRTUAL_161: f32 = 1.61;

/// The nine met fields `init_atm_case_lbc` consumes.  Everything else in the
/// intermediate file is read past and reported, never guessed at.
const LBC_MET_FIELDS: [&str; 9] = [
    "UU", "VV", "TT", "RH", "SPECHUMD", "GHT", "SOILHGT", "PRES", "PRESSURE",
];

/// One boundary time to produce: the valid time and the intermediate file
/// carrying that time's first guess.  Which source model produced the
/// intermediate is invisible here by design — cadence and availability are
/// the caller's registry data, and the file format is the source-agnostic WPS
/// intermediate the arbitrary ingest already emits for every registered
/// source.
#[derive(Debug, Clone)]
pub struct BoundaryInterval {
    /// `YYYY-MM-DD_HH:MM:SS`.
    pub valid_time: String,
    pub met_path: PathBuf,
}

/// Everything the caller must state.  As with `rw_mpas_init`, the switches
/// that select physics have no defaults.
#[derive(Debug, Clone)]
pub struct LbcConfig {
    /// The regional initial-conditions file: mesh geometry, vertical metrics
    /// and the parent identity all come from here, exactly as native case 9
    /// reads its `input` stream.
    pub grid_path: PathBuf,
    pub out_dir: PathBuf,
    /// `config_start_time`: the epoch of the `Time` axis.
    pub start_time: String,
    /// `config_stop_time`, stamped into the header.
    pub stop_time: String,
    pub intervals: Vec<BoundaryInterval>,
    pub n_fg_levels: usize,
    pub extrap_airtemp: Extrap,
    pub use_spechumd: bool,
    pub theta_adv_order: i32,
    pub coef_3rd_order: f32,
    /// `config_fg_interval` in seconds, stamped into the header.  The data in
    /// each file depends only on that file's own valid time; the interval is
    /// registry metadata carried for the consumer.
    pub fg_interval_seconds: i64,
    pub oned_underflow: Underflow,
    /// `--physics-mode`: exact (native) or correct (IN4, IN5).
    pub physics_mode: PhysicsMode,
    /// `--first-guess-hydrometeors` (IN7): carry the first guess's cloud, rain, ice, snow and graupel on
    /// every boundary time.  The door's default follows the mode: yes in correct, no in exact.
    pub first_guess_hydrometeors: bool,
    /// `--column-cloud`: with `first_guess_hydrometeors`, and a first guess without cloud by level, put the cloud
    /// and rain it has for the whole column on the layers ([`crate::column_cloud`]).
    pub column_cloud: bool,
    /// `--condensate-load`: the hydrostatic column carries the weight of the hydrometeors this file holds, as the
    /// start's does ([`crate::lbc::condensate`]).  Native case 9 balances on vapour alone.
    pub condensate_load: bool,
    /// `--corrections`: the steps the start beside these files took on the air of a source with few levels
    /// ([`crate::source_air`]); none of them is native case 9.  The rows that only a start has are passed over.
    pub corrections: crate::corrections::Corrections,
    /// Overrides for header config attributes that are namelist metadata
    /// rather than producer switches (met prefix, geography table names, ...).
    /// Names must exist in the v8.4.2 table and must not shadow a producer
    /// switch.  See [`emit::config_attributes`].
    pub attr_overrides: std::collections::BTreeMap<String, serde_json::Value>,
    pub provenance: String,
}

/// Receipt for one produced boundary time.
#[derive(Debug, Default, serde::Serialize)]
pub struct IntervalReceipt {
    pub valid_time: String,
    pub met_path: String,
    pub out_path: String,
    pub time_seconds: f64,
    pub met_records_read: usize,
    pub met_records_used: usize,
    pub met_records_ignored: Vec<String>,
    pub first_guess_levels_found: usize,
    /// `isobaric` or `model-level`, the branch the pressure content selected.
    pub pressure_branch: String,
    pub oned_underflow_sites: u64,
    pub hydrostatic_iterations_max: u32,
    pub hydrostatic_cells_hitting_the_cap: usize,
    /// Edges whose second (or first) adjacent cell is the stored-0 garbage
    /// cell; their columns carry the reference's zero contributions.
    pub one_cell_edges: usize,
    pub out_sha256: String,
    pub seconds: f64,
    /// IN6, correct mode only: first-guess RH values below zero read as zero (`hinterp::zero_negative_relhum`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relhum_negative_zeroed: Option<u64>,
    /// IN7: what the boundary time took from the first guess's own hydrometeors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hydrometeors: Option<HydrometeorReceipt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_air: Option<crate::source_air::Receipt>,
}

/// IN7's record for one boundary time.
#[derive(Debug, Default, serde::Serialize)]
pub struct HydrometeorReceipt {
    /// Species read from the first guess.  Empty when the source publishes none: the file is then the
    /// native one, with zero cloud and rain.
    pub species_read: Vec<String>,
    /// Species written, the numbers made from their masses included.
    pub species_written: Vec<String>,
    /// Records on a level no first-guess profile holds, left out because they have no height.
    pub records_without_a_height: usize,
    /// Points given a rain, droplet and ice number from their mass (`number_from_mass`), in that order.
    pub numbers_from_mass: [u64; 3],
    pub max_mixing_ratio: std::collections::BTreeMap<String, f32>,
    /// What was put on the layers from the source's column amounts, when it has no cloud by level.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column_cloud: Option<crate::column_cloud::Receipt>,
}

/// The whole run's receipt.
#[derive(Debug, Default, serde::Serialize)]
pub struct LbcReceipt {
    pub grid_path: String,
    pub start_time: String,
    pub n_cells: usize,
    pub n_edges: usize,
    pub n_vert_levels: usize,
    pub extrap_airtemp: String,
    pub use_spechumd: bool,
    pub oned_underflow: String,
    /// `--physics-mode correct` and the finding ids it changed.  Written only in correct mode, so an
    /// exact-mode receipt stays byte-identical to the receipt of the producer before the mode existed
    /// (the engine's correct-mode key, gpuwm/correct_mode.py).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub physics_mode: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub corrections: Vec<String>,
    pub intervals: Vec<IntervalReceipt>,
    pub seconds: f64,
}

/// First-guess arrays for one boundary time, `[point][level]`.
struct FgLbc {
    vert_level: Vec<f32>,
    t: Vec<Vec<f32>>,
    rh: Vec<Vec<f32>>,
    sh: Vec<Vec<f32>>,
    z: Vec<Vec<f32>>,
    p: Vec<Vec<f32>>,
    u: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    soilz: Vec<f32>,
    /// The ground's pressure, read only for [`crate::source_air`]; native case 9 has none.
    psfc: Vec<f32>,
    /// IN7: the first guess's hydrometeors by species, `[cell][level]`, zero on a level it publishes none on.
    species: std::collections::BTreeMap<&'static str, Vec<Vec<f32>>>,
    /// Cloud and rain of the whole column, and its covers, by record name (`crate::column_cloud::FIELDS`).
    columns: std::collections::BTreeMap<&'static str, Vec<f32>>,
}

/// Seconds between two `YYYY-MM-DD_HH:MM:SS` stamps on the proleptic
/// Gregorian calendar (`config_calendar_type = 'gregorian'`).
pub fn seconds_between(start: &str, end: &str) -> MpasResult<i64> {
    Ok(epoch_seconds(end)? - epoch_seconds(start)?)
}

fn epoch_seconds(stamp: &str) -> MpasResult<i64> {
    let bad = || MpasError::Refusal(format!("time stamp '{stamp}' is not YYYY-MM-DD_HH:MM:SS"));
    let b: Vec<char> = stamp.chars().collect();
    if b.len() < 19 {
        return Err(bad());
    }
    let num = |from: usize, n: usize| -> MpasResult<i64> {
        b[from..from + n]
            .iter()
            .collect::<String>()
            .parse::<i64>()
            .map_err(|_| bad())
    };
    let (y, m, d) = (num(0, 4)?, num(5, 2)?, num(8, 2)?);
    let (hh, mm, ss) = (num(11, 2)?, num(14, 2)?, num(17, 2)?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(bad());
    }
    // Days-from-civil (Howard Hinnant's algorithm), proleptic Gregorian.
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Ok(days * 86400 + hh * 3600 + mm * 60 + ss)
}

/// Build the whole boundary series.
/// MPAS v8.4.2 mpas_init_atm_cases.F:320-369 (clock loop) and
/// :5637-5660 (vertical grid validation).
pub fn build_lbc(cfg: &LbcConfig) -> MpasResult<LbcReceipt> {
    let started = std::time::Instant::now();

    if cfg.intervals.is_empty() {
        return Err(MpasError::Refusal(
            "no boundary intervals were given.  Each --interval names one valid time and the \
             intermediate file carrying it; without at least one there is nothing to produce"
                .to_string(),
        ));
    }

    let mesh = capsule::read_mesh_geometry(&cfg.grid_path)?;
    let metrics = capsule::read_vertical_metrics(&cfg.grid_path, mesh.n_cells, mesh.n_edges)?;
    let max_zgrid = metrics
        .zgrid
        .iter()
        .flat_map(|col| col.iter())
        .fold(f32::MIN, |a, &b| a.max(b));
    if max_zgrid == 0.0 {
        // The native check, kept verbatim in spirit: an input stream without
        // vertical grid information interpolates everything to height zero.
        return Err(MpasError::Refusal(format!(
            "the maximum value of zgrid in {} is 0; the grid file carries no vertical grid \
             information, and every column would be interpolated to height zero",
            cfg.grid_path.display()
        )));
    }

    let header = emit::HeaderSource::from_grid(&cfg.grid_path)?;

    let mut receipt = LbcReceipt {
        grid_path: cfg.grid_path.display().to_string(),
        start_time: cfg.start_time.clone(),
        n_cells: mesh.n_cells,
        n_edges: mesh.n_edges,
        n_vert_levels: metrics.n_vert_levels,
        extrap_airtemp: cfg.extrap_airtemp.label().to_string(),
        use_spechumd: cfg.use_spechumd,
        oned_underflow: cfg.oned_underflow.label().to_string(),
        physics_mode: (cfg.physics_mode == PhysicsMode::Correct).then(|| cfg.physics_mode.label().to_string()),
        corrections: cfg.physics_mode.corrections_with(cfg.first_guess_hydrometeors),
        ..Default::default()
    };

    std::fs::create_dir_all(&cfg.out_dir)?;

    for interval in &cfg.intervals {
        let one = build_one_time(cfg, &mesh, &metrics, &header, interval)?;
        receipt.intervals.push(one);
    }

    receipt.seconds = started.elapsed().as_secs_f64();
    Ok(receipt)
}

/// MPAS v8.4.2 mpas_init_atm_cases.F:5869-6218: pressure dispatch,
/// vertical interpolation, humidity, hydrostatic balance and all LBC fields.
fn build_one_time(
    cfg: &LbcConfig,
    mesh: &MeshGeometry,
    metrics: &VerticalMetrics,
    header: &emit::HeaderSource,
    interval: &BoundaryInterval,
) -> MpasResult<IntervalReceipt> {
    let started = std::time::Instant::now();
    let n_cells = mesh.n_cells;
    let n_edges = mesh.n_edges;
    let nz = metrics.n_vert_levels;

    let mut receipt = IntervalReceipt {
        valid_time: interval.valid_time.clone(),
        met_path: interval.met_path.display().to_string(),
        ..Default::default()
    };

    let slabs = read_lbc_met_file(&interval.met_path)?;
    if cfg.physics_mode == PhysicsMode::Correct {
        check_valid_time(slabs.iter().map(|(slab, _)| slab), &interval.valid_time, &interval.met_path)?;
    }
    let mut fg = horizontal_pass(&slabs, mesh, cfg, &mut receipt)?;
    // IN6: exact mode keeps the native RH its horizontal stencil returns, negative values included.
    if cfg.physics_mode == PhysicsMode::Correct {
        receipt.relhum_negative_zeroed = Some(crate::init::hinterp::zero_negative_relhum(&mut fg.rh));
    }
    let nfg = fg.vert_level.len();
    if nfg < 2 {
        return Err(MpasError::Refusal(format!(
            "{} delivered {nfg} first-guess level(s) among the fields the lbc case consumes; \
             a column cannot be interpolated from fewer than two",
            interval.met_path.display()
        )));
    }

    // Isobaric vs model-level, decided the way the Fortran decides it: on
    // whether ANY pressure content arrived.
    let isobaric = fg.p.iter().all(|col| col[..nfg].iter().all(|&v| v == 0.0));
    if isobaric {
        receipt.pressure_branch = "isobaric".to_string();
        for c in 0..n_cells {
            for (k, &lvl) in fg.vert_level.iter().enumerate() {
                if lvl != SURFACE_LEVEL_TAG {
                    fg.p[c][k] = lvl;
                }
            }
        }
    } else {
        receipt.pressure_branch = "model-level".to_string();
        for k in 0..nfg {
            if fg.vert_level[k] == SURFACE_LEVEL_TAG {
                for c in 0..n_cells {
                    fg.z[c][k] = fg.soilz[c];
                }
            }
        }
    }

    // IN7, on the first guess's heights before anything below reuses them.
    let mut species = if cfg.first_guess_hydrometeors {
        species_columns(&fg, &metrics.zgrid, nz)
    } else {
        std::collections::BTreeMap::new()
    };

    // Rotate the first-guess winds onto the edge normal, in place, exactly as
    // the Fortran overwrites its own fg % u.
    for e in 0..n_edges {
        let angle = mesh.angle_edge[e];
        let (sin, cos) = (angle.sin(), angle.cos());
        for k in 0..nfg {
            fg.u[e][k] = cos * fg.u[e][k] + sin * fg.v[e][k];
        }
    }

    // Vertical interpolation on cells: t, relhum, spechum, pressure.
    let zgrid = &metrics.zgrid;
    let extrap_t = cfg.extrap_airtemp;
    type CellCol = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
    let columns: Vec<MpasResult<CellCol>> = (0..n_cells)
        .into_par_iter()
        .map(|c| {
            let mut coord = vec![0.0f32; nfg];
            let mut value = vec![0.0f32; nfg];
            let prep = |coord: &mut Vec<f32>, value: &mut Vec<f32>, src: &dyn Fn(usize) -> f32| {
                for k in 0..nfg {
                    coord[k] = if fg.vert_level[k] == SURFACE_LEVEL_TAG {
                        SURFACE_SENTINEL
                    } else {
                        fg.z[c][k]
                    };
                    value[k] = src(k);
                }
                sorted_column(coord, value);
            };

            let mut t = vec![0.0f32; nz];
            let mut relhum = vec![0.0f32; nz];
            let mut spechum = vec![0.0f32; nz];
            let mut pressure = vec![0.0f32; nz];

            prep(&mut coord, &mut value, &|k| fg.t[c][k]);
            for k in 0..nz {
                let target = 0.5 * (zgrid[c][k] + zgrid[c][k + 1]);
                t[k] = vertical_interp(target, &coord[..nfg - 1], &value[..nfg - 1], extrap_t)
                    .map_err(|_| {
                        MpasError::Refusal(format!(
                            "temperature extrapolation above the first-guess column top under \
                             the lapse-rate mode at cell {c} level {k}.  This is the Fortran's \
                             own fatal error in init_atm_case_lbc, not a port limitation"
                        ))
                    })?;
            }

            prep(&mut coord, &mut value, &|k| fg.rh[c][k]);
            for k in (0..nz).rev() {
                let target = 0.5 * (zgrid[c][k] + zgrid[c][k + 1]);
                relhum[k] = vertical_interp(
                    target,
                    &coord[..nfg - 1],
                    &value[..nfg - 1],
                    Extrap::Constant,
                )
                .unwrap_or(value[0]);
            }

            prep(&mut coord, &mut value, &|k| fg.sh[c][k].max(0.0));
            for k in (0..nz).rev() {
                let target = 0.5 * (zgrid[c][k] + zgrid[c][k + 1]);
                spechum[k] = vertical_interp(
                    target,
                    &coord[..nfg - 1],
                    &value[..nfg - 1],
                    Extrap::Constant,
                )
                .unwrap_or(value[0]);
            }

            // The surface pressure slot is given `1.0` (a value whose log is
            // valid) before the log; the sentinel then sorts it out of the
            // profile.  There is no PSFC in this case.
            prep(&mut coord, &mut value, &|k| {
                if fg.vert_level[k] == SURFACE_LEVEL_TAG {
                    1.0f32.ln()
                } else {
                    fg.p[c][k].ln()
                }
            });
            for k in 0..nz {
                let target = 0.5 * (zgrid[c][k] + zgrid[c][k + 1]);
                pressure[k] =
                    vertical_interp(target, &coord[..nfg - 1], &value[..nfg - 1], Extrap::Linear)
                        .unwrap_or(value[nfg - 2])
                        .exp();
            }

            Ok((t, relhum, spechum, pressure))
        })
        .collect();

    let mut t_col = Vec::with_capacity(n_cells);
    let mut rh_col = Vec::with_capacity(n_cells);
    let mut sh_col = Vec::with_capacity(n_cells);
    let mut p_col = Vec::with_capacity(n_cells);
    for c in columns {
        let (t, rh, sh, p) = c?;
        t_col.push(t);
        rh_col.push(rh);
        sh_col.push(sh);
        p_col.push(p);
    }

    // Edge wind columns: two-cell mean coordinate, four-point mean target,
    // LINEAR extrapolation in exact mode (CONSTANT in correct mode, IN4) — and the
    // stored-0 garbage cell contributes zeros.
    let edge_extrap = cfg.physics_mode.edge_wind_extrap();
    let garbage_z = vec![0.0f32; nfg];
    let garbage_zgrid = vec![0.0f32; nz + 1];
    let zfg_of = |c: usize| -> &[f32] {
        if c >= 1 && c <= n_cells {
            &fg.z[c - 1]
        } else {
            &garbage_z
        }
    };
    let zgrid_of = |c: usize| -> &[f32] {
        if c >= 1 && c <= n_cells {
            &zgrid[c - 1]
        } else {
            &garbage_zgrid
        }
    };
    let one_cell_edges = mesh
        .cells_on_edge
        .iter()
        .filter(|&&[c1, c2]| c1 == 0 || c1 > n_cells || c2 == 0 || c2 > n_cells)
        .count();
    receipt.one_cell_edges = one_cell_edges;

    let mut u_edge: Vec<Vec<f32>> = (0..n_edges)
        .into_par_iter()
        .map(|e| {
            let [c1, c2] = mesh.cells_on_edge[e];
            let z1 = zfg_of(c1);
            let z2 = zfg_of(c2);
            let g1 = zgrid_of(c1);
            let g2 = zgrid_of(c2);
            let mut coord = vec![0.0f32; nfg];
            let mut value = vec![0.0f32; nfg];
            for k in 0..nfg {
                coord[k] = if fg.vert_level[k] == SURFACE_LEVEL_TAG {
                    SURFACE_SENTINEL
                } else {
                    0.5 * (z1[k] + z2[k])
                };
                value[k] = fg.u[e][k];
            }
            sorted_column(&mut coord, &mut value);
            (0..nz)
                .map(|k| {
                    let target = 0.25 * (g1[k] + g1[k + 1] + g2[k] + g2[k + 1]);
                    vertical_interp(target, &coord[..nfg - 1], &value[..nfg - 1], edge_extrap)
                        .unwrap_or(value[nfg - 2])
                })
                .collect()
        })
        .collect();

    // Water vapour: the spechum path only when it was asked for AND delivered.
    let sh_all_zero = sh_col.iter().all(|col| col.iter().all(|&v| v == 0.0));
    let use_sh = cfg.use_spechumd && !sh_all_zero;
    if cfg.corrections.column() {
        // fg.u is the wind across the edge by now.
        let source = crate::source_air::Source { levels: &fg.vert_level, isobaric, z: &fg.z, t: &fg.t, sh: &fg.sh,
            rh: &fg.rh, p: &fg.p, ground_height: &fg.soilz, ground_pressure: &fg.psfc,
            ground: crate::source_air::has_ground(slabs.iter().map(|(slab, _)| slab.field.as_str())) };
        receipt.source_air = Some(crate::source_air::repair_cells(&cfg.corrections, &source, use_sh, extrap_t, zgrid,
            &mut t_col, &mut rh_col, &mut sh_col, &mut p_col));
        let ten = fg.vert_level.iter().position(|&level| level == SURFACE_LEVEL_TAG);
        if let (true, Some(ten)) = (cfg.corrections.ground_air
            && crate::source_air::has_ten_metre_wind(slabs.iter().map(|(slab, _)| (slab.field.as_str(), slab.xlvl))), ten)
        {
            crate::source_air::lay_winds(&source, |e, k| fg.u[e][k], |e| fg.u[e][ten], &mesh.cells_on_edge, zgrid, &mut u_edge);
        }
    }
    let mut qv: Vec<Vec<f32>> = (0..n_cells)
        .into_par_iter()
        .map(|c| {
            (0..nz)
                .map(|k| {
                    if use_sh {
                        sh_col[c][k] / (1.0 - sh_col[c][k])
                    } else {
                        let rs = rslf(p_col[c][k], t_col[c][k]);
                        0.01 * rs * rh_col[c][k]
                    }
                })
                .collect()
        })
        .collect();

    // Before the balance below, so the vapour the cloudy layers are brought to is weighed with the rest.
    if !fg.columns.is_empty() && !species.contains_key("qc") && !species.contains_key("qi") {
        if let Some(placed) = crate::column_cloud::place(&fg.columns, zgrid, &t_col, &p_col, &mut qv) {
            for (name, values) in placed.masses {
                species.entry(name).or_insert(values);
            }
            receipt.hydrometeors.get_or_insert_with(Default::default).column_cloud = Some(placed.receipt);
        }
    }

    // The dynamics chain, per cell.  `theta` is the reused `t` array of the
    // Fortran: temperature, then potential temperature, then theta_m.
    struct CellState {
        theta_m: Vec<f32>,
        rho_zz: Vec<f32>,
        iterations: Vec<u32>,
    }
    let load = cfg
        .condensate_load
        .then(|| condensate(["qc", "qr", "qi", "qs", "qg"].iter().filter_map(|name| species.get(name).map(Vec::as_slice))))
        .flatten();
    let states: Vec<CellState> = (0..n_cells)
        .into_par_iter()
        .map(|c| {
            let zz = &metrics.zz[c];
            let mut theta = vec![0.0f32; nz];
            let mut exner = vec![0.0f32; nz];
            let mut rho_zz = vec![0.0f32; nz];
            let mut pressure = p_col[c].clone();

            // Exner, theta, and the first rho_zz — with NO virtual factor,
            // which is where this case departs from case 7.
            for k in 0..nz {
                exner[k] = (pressure[k] / P0).powf(RGAS / CP);
                theta[k] = t_col[c][k] * (P0 / pressure[k]).powf(RGAS / CP);
                rho_zz[k] = pressure[k] / RGAS / (exner[k] * theta[k]);
                rho_zz[k] /= 1.0 + qv[c][k];
            }

            // Base state: dry isothermal at t0b.
            let mut ppb = vec![0.0f32; nz];
            let mut rb = vec![0.0f32; nz];
            let mut pp = vec![0.0f32; nz];
            let mut rr = vec![0.0f32; nz];
            for k in 0..nz {
                let ztemp = 0.5 * (zgrid[c][k + 1] + zgrid[c][k]);
                ppb[k] = P0 * (-GRAVITY * ztemp / (RGAS * T0B)).exp();
                let pb = (ppb[k] / P0).powf(RGAS / CP);
                rb[k] = ppb[k] / (RGAS * T0B);
                exner[k] = pb;
                pp[k] = 0.0;
                rr[k] = 0.0;
            }

            // Couple to the vertical metric.
            for k in 0..nz {
                rb[k] /= zz[k];
                rho_zz[k] /= zz[k];
                pp[k] = pressure[k] - ppb[k];
                rr[k] = rho_zz[k] - rb[k];
            }

            // Vapour, and under `condensate_load` every water the file carries by mass.
            let water = |k: usize| match &load {
                Some(load) => qv[c][k] + load[c * nz + k],
                None => qv[c][k],
            };

            // Hydrostatic rebalance: level 1 seeded, then the 30-pass 1e-4 Pa
            // fixed point, all with the literal 1.61.
            let mut iterations = vec![0u32; nz];
            rho_zz[0] = ((pressure[0] / P0).powf(CV / CP)) * (P0 / RGAS)
                / (theta[0] * (1.0 + VIRTUAL_161 * qv[c][0]))
                / zz[0];
            rr[0] = rho_zz[0] - rb[0];
            for k in 1..nz {
                let mut it = 0u32;
                let mut p_check = 2.0 * 0.0001f32;
                while it < 30 && p_check > 0.0001 {
                    p_check = pp[k];
                    pp[k] = pp[k - 1]
                        - (metrics.fzm[k] * rr[k] + metrics.fzp[k] * rr[k - 1])
                            * GRAVITY
                            * metrics.dzu[k]
                        - (metrics.fzm[k] * rho_zz[k] * water(k)
                            + metrics.fzp[k] * rho_zz[k - 1] * water(k - 1))
                            * GRAVITY
                            * metrics.dzu[k];
                    pressure[k] = pp[k] + ppb[k];
                    exner[k] = (pressure[k] / P0).powf(RGAS / CP);
                    rho_zz[k] = pressure[k]
                        / RGAS
                        / (exner[k] * theta[k] * (1.0 + VIRTUAL_161 * qv[c][k]))
                        / zz[k];
                    rr[k] = rho_zz[k] - rb[k];
                    p_check = (p_check - pp[k]).abs();
                    it += 1;
                }
                iterations[k] = it;
            }

            // theta_m.  (The Fortran also decouples rho_p here; nothing this
            // case writes reads it, so it is not carried.)
            let mut theta_m = theta;
            for k in 0..nz {
                theta_m[k] *= 1.0 + VIRTUAL_161 * qv[c][k];
            }

            CellState {
                theta_m,
                rho_zz,
                iterations,
            }
        })
        .collect();

    let mut it_max = 0u32;
    let mut capped = 0usize;
    for s in &states {
        let mut hit = false;
        for &i in &s.iterations[1..] {
            it_max = it_max.max(i);
            if i >= 30 {
                hit = true;
            }
        }
        if hit {
            capped += 1;
        }
    }
    receipt.hydrostatic_iterations_max = it_max;
    receipt.hydrostatic_cells_hitting_the_cap = capped;

    // ru on every edge, garbage cells contributing zero density.
    let rz_of = |c: usize, k: usize| -> f32 {
        if c >= 1 && c <= n_cells {
            states[c - 1].rho_zz[k]
        } else {
            0.0
        }
    };
    let mut ru = vec![vec![0.0f32; nz]; n_edges];
    for e in 0..n_edges {
        let [c1, c2] = mesh.cells_on_edge[e];
        for k in 0..nz {
            ru[e][k] = u_edge[e][k] * 0.5 * (rz_of(c1, k) + rz_of(c2, k));
        }
    }

    // rw, accumulated per cell over its edges in stored order, then w.
    let nzp1 = nz + 1;
    let mut rw = vec![vec![0.0f32; nzp1]; n_cells];
    for c in 0..n_cells {
        for i in 0..mesh.n_edges_on_cell[c] {
            let e = mesh.edges_on_cell[c][i];
            if e == 0 || e > n_edges {
                return Err(MpasError::Refusal(format!(
                    "edgesOnCell names edge {e} at cell {} slot {i}, outside 1..{n_edges}; the \
                     reference cull stores no zeros in valid edgesOnCell slots, so this grid \
                     file is not one this producer understands",
                    c + 1
                )));
            }
            let e = e - 1;
            let side_one = mesh.cells_on_edge[e][0] == c + 1;
            for k in 1..nz {
                let flux = metrics.fzm[k] * ru[e][k] + metrics.fzp[k] * ru[e][k - 1];
                let metric =
                    metrics.fzm[k] * metrics.zz[c][k] + metrics.fzp[k] * metrics.zz[c][k - 1];
                if side_one {
                    rw[c][k] -= metric * metrics.zb[e][0][k] * flux;
                } else {
                    rw[c][k] += metric * metrics.zb[e][1][k] * flux;
                }
                if cfg.theta_adv_order == 3 {
                    // MPAS v8.4.2 mpas_init_atm_cases.F:6181-6188:
                    // SIGN copies the sign bit, including that of -0.0.
                    let sign = 1.0f32.copysign(ru[e][k]);
                    if side_one {
                        rw[c][k] +=
                            sign * cfg.coef_3rd_order * metric * metrics.zb3[e][0][k] * flux;
                    } else {
                        rw[c][k] -=
                            sign * cfg.coef_3rd_order * metric * metrics.zb3[e][1][k] * flux;
                    }
                }
            }
        }
    }
    let mut w = vec![vec![0.0f32; nzp1]; n_cells];
    for c in 0..n_cells {
        for k in 1..nz {
            w[c][k] = rw[c][k]
                / (metrics.fzp[k] * states[c].rho_zz[k - 1] + metrics.fzm[k] * states[c].rho_zz[k]);
        }
    }

    // The lbc fields.
    let mut lbc_qv = Vec::with_capacity(n_cells * nz);
    let mut lbc_rho = Vec::with_capacity(n_cells * nz);
    let mut lbc_theta = Vec::with_capacity(n_cells * nz);
    for c in 0..n_cells {
        for k in 0..nz {
            lbc_qv.push(qv[c][k]);
            lbc_rho.push(states[c].rho_zz[k] * metrics.zz[c][k]);
            lbc_theta.push(states[c].theta_m[k] / (1.0 + VIRTUAL_161 * qv[c][k]));
        }
    }
    let mut lbc_u = Vec::with_capacity(n_edges * nz);
    for e in 0..n_edges {
        lbc_u.extend_from_slice(&u_edge[e][..nz]);
    }
    let mut lbc_w = Vec::with_capacity(n_cells * nzp1);
    for c in 0..n_cells {
        lbc_w.extend_from_slice(&w[c][..nzp1]);
    }

    let time_seconds = seconds_between(&cfg.start_time, &interval.valid_time)?;
    receipt.time_seconds = time_seconds as f64;

    let out_path = cfg.out_dir.join(emit::lbc_file_name(&interval.valid_time));
    let species = number_the_species(species, &lbc_rho, cfg.corrections.ice_number.then_some(&t_col[..]), &mut receipt);
    // Without IN7, and with a first guess that publishes none, qc and qr are computed-as-zero:
    // `init_atm_case_lbc` zeroes lbc_scalars at entry and only ever fills the qv slice.
    let zeros = vec![0.0f32; n_cells * nz];
    let of = |name: &str| species.get(name).map(Vec::as_slice);
    let fields = emit::LbcFields {
        qv: &lbc_qv,
        qc: of("qc").unwrap_or(&zeros),
        qr: of("qr").unwrap_or(&zeros),
        extra: species
            .iter()
            .filter(|(name, _)| !matches!(**name, "qc" | "qr"))
            .map(|(name, values)| (*name, values.as_slice()))
            .collect(),
        u: &lbc_u,
        w: &lbc_w,
        rho: &lbc_rho,
        theta: &lbc_theta,
    };
    emit::write_lbc_file(
        &out_path,
        cfg,
        header,
        n_cells,
        n_edges,
        nz,
        &interval.valid_time,
        time_seconds as f32,
        &fields,
    )?;
    receipt.out_path = out_path.display().to_string();
    receipt.out_sha256 = crate::sha256_file(&out_path)?;
    receipt.seconds = started.elapsed().as_secs_f64();
    Ok(receipt)
}

/// The mass of cloud water, rain, ice, snow and graupel at every point, flat `[cell][layer]`, or `None` when there is
/// none to weigh.
///
/// THE FAULT THIS FIXES: the lowest pressure of a boundary column is the driving model's, which carries the weight of
/// its cloud and rain.  Case 9 takes the column up from there with vapour alone, so the pressure within and above a
/// storm on the edge was too high by the condensate's weight (HRRR 2024-05-21 13Z, 3 km, Iowa: up to 2.2 hPa, 121 of
/// 1,715 edge columns over 0.5 hPa) and the start beside it, which carries the weight, was not.
pub fn condensate<'a>(masses: impl IntoIterator<Item = &'a [f32]>) -> Option<Vec<f32>> {
    let mut total: Option<Vec<f32>> = None;
    for mass in masses {
        if mass.iter().all(|&q| q <= 0.0) {
            continue;
        }
        let total = total.get_or_insert_with(|| vec![0.0f32; mass.len()]);
        for (sum, &q) in total.iter_mut().zip(mass) {
            *sum += q.max(0.0);
        }
    }
    total
}

/// The boundary species a first-guess record names, or `None` (IN7).  One table with the start
/// ([`crate::init::FIRST_GUESS_SPECIES`]), so the edges carry what the start read.
fn boundary_species(field: &str) -> Option<&'static str> {
    crate::init::FIRST_GUESS_SPECIES
        .iter()
        .find(|(name, _)| *name == field)
        .map(|(_, species)| *species)
        .filter(|species| {
            matches!(*species, "qc" | "qr") || emit::LBC_HYDROMETEORS.iter().any(|(name, _, _)| name == species)
        })
}

/// IN7: each species on the model's layers, flat `[cell][layer]`, interpolated the way the start
/// interpolates it (`init::build_init`): sorted on the first guess's heights with the tagged surface set
/// aside, held nonnegative, constant beyond the column.
fn species_columns(fg: &FgLbc, zgrid: &[Vec<f32>], nz: usize) -> std::collections::BTreeMap<&'static str, Vec<f32>> {
    let nfg = fg.vert_level.len();
    let mut out = std::collections::BTreeMap::new();
    for (&name, field) in &fg.species {
        let mut values = vec![0.0f32; zgrid.len() * nz];
        values.par_chunks_mut(nz).enumerate().for_each(|(c, column)| {
            let mut coord = vec![0.0f32; nfg];
            let mut value = vec![0.0f32; nfg];
            for k in 0..nfg {
                coord[k] = if fg.vert_level[k] == SURFACE_LEVEL_TAG { SURFACE_SENTINEL } else { fg.z[c][k] };
                value[k] = field[c][k].max(0.0);
            }
            sorted_column(&mut coord, &mut value);
            for (k, slot) in column.iter_mut().enumerate() {
                let target = 0.5 * (zgrid[c][k] + zgrid[c][k + 1]);
                *slot = vertical_interp(target, &coord[..nfg - 1], &value[..nfg - 1], Extrap::Constant)
                    .unwrap_or(value[0])
                    .max(0.0);
            }
        });
        out.insert(name, values);
    }
    out
}

/// IN7: rain, droplet and ice numbers for masses the first guess gave no number (a one-moment source),
/// made from the mass on the boundary's own dry density as the start makes them.  A two-moment scheme
/// reads mass with number zero as the largest drops it allows, which rains out along the edge.
fn number_the_species(
    mut species: std::collections::BTreeMap<&'static str, Vec<f32>>,
    dry_density: &[f32],
    ice_by_temperature: Option<&[Vec<f32>]>,
    receipt: &mut IntervalReceipt,
) -> std::collections::BTreeMap<&'static str, Vec<f32>> {
    use crate::rrfs_init::scalars::{ice_number, number_from_mass, Species};
    let nz = ice_by_temperature.and_then(|t| t.first()).map_or(1, Vec::len).max(1);
    let Some(record) = receipt.hydrometeors.as_mut() else {
        return species;
    };
    if species.is_empty() {
        return species;
    }
    // A species this source publishes none of is written as zero, as native case 9 writes every one: a model
    // drives the leading species a file holds, and a gap in them would leave the later ones undriven.
    for name in ["qc", "qr", "qi", "qs", "qg"] {
        species.entry(name).or_insert_with(|| vec![0.0f32; dry_density.len()]);
    }
    for (slot, (mass, number, kind)) in
        [("qr", "nr", Species::Rain), ("qc", "nc", Species::Cloud), ("qi", "ni", Species::Ice)].into_iter().enumerate()
    {
        let carried = species.remove(number);
        let q = &species[mass];
        let mut n = carried.unwrap_or_else(|| vec![0.0f32; q.len()]);
        record.numbers_from_mass[slot] = n
            .par_iter_mut()
            .zip(q.par_iter())
            .zip(dry_density.par_iter())
            .enumerate()
            .map(|(i, ((n, &q), &rho))| {
                if q > 0.0 && *n == 0.0 {
                    *n = match (kind, ice_by_temperature) {
                        (Species::Ice, Some(t)) => ice_number(q, t[i / nz][i % nz]),
                        _ => number_from_mass(kind, q, rho),
                    };
                    u64::from(*n > 0.0)
                } else {
                    0
                }
            })
            .sum();
        species.insert(number, n);
    }
    for name in ["qc", "qr", "qi", "qs", "qg"] {
        let max = species[name].par_iter().copied().reduce(|| 0.0f32, f32::max);
        record.max_mixing_ratio.insert(name.to_string(), max);
    }
    record.species_written = species.keys().map(|name| name.to_string()).collect();
    species
}

/// MPAS v8.4.2 mpas_init_atm_cases.F:5666-5898: complete case-9
/// first-guess field dispatch, level accounting and horizontal interpolation.
fn horizontal_pass(
    slabs: &[(MetSlab, i32)],
    mesh: &MeshGeometry,
    cfg: &LbcConfig,
    receipt: &mut IntervalReceipt,
) -> MpasResult<FgLbc> {
    let n_cells = mesh.n_cells;
    let n_edges = mesh.n_edges;
    let nfg_cap = cfg.n_fg_levels;

    let mut fg = FgLbc {
        vert_level: Vec::new(),
        t: vec![vec![0.0; nfg_cap]; n_cells],
        rh: vec![vec![0.0; nfg_cap]; n_cells],
        sh: vec![vec![0.0; nfg_cap]; n_cells],
        z: vec![vec![0.0; nfg_cap]; n_cells],
        p: vec![vec![0.0; nfg_cap]; n_cells],
        u: vec![vec![0.0; nfg_cap]; n_edges],
        v: vec![vec![0.0; nfg_cap]; n_edges],
        soilz: vec![0.0; n_cells],
        psfc: Vec::new(),
        species: std::collections::BTreeMap::new(),
        columns: std::collections::BTreeMap::new(),
    };
    // IN7: hydrometeor records wait until the profiles have named every level, so a species never adds a
    // level of its own (one with no height, which the vertical pass would place at the ground).
    let mut species_records: Vec<(&'static str, usize)> = Vec::new();

    let cell_lat: Vec<f32> = mesh.lat_cell.iter().map(|v| v * DEG_PER_RAD).collect();
    let cell_lon: Vec<f32> = mesh.lon_cell.iter().map(|v| v * DEG_PER_RAD).collect();
    let edge_lat: Vec<f32> = mesh.lat_edge.iter().map(|v| v * DEG_PER_RAD).collect();
    let edge_lon: Vec<f32> = mesh.lon_edge.iter().map(|v| v * DEG_PER_RAD).collect();

    // Distinct levels among the consumed fields, counted past the cap the way
    // the Fortran keeps counting through its hash table, so the refusal can
    // name the config_nfglevels actually needed.
    let mut distinct_levels: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    let mut too_many = false;

    let underflow_hits = std::sync::atomic::AtomicU64::new(0);
    let methods: [Method; 2] = [Method::SixteenPoint, Method::Search];
    let methods_of_columns: [Method; 2] = [Method::FourPoint, Method::Search];

    for (index, (s, _)) in slabs.iter().enumerate() {
        if let Some(name) = cfg.first_guess_hydrometeors.then(|| boundary_species(&s.field)).flatten() {
            species_records.push((name, index));
        }
    }
    let read_as_species: std::collections::BTreeSet<usize> = species_records.iter().map(|(_, index)| *index).collect();
    let profiles = slabs.iter().enumerate().filter(|(index, _)| !read_as_species.contains(index));
    let hydrometeors = species_records.iter().map(|(_, index)| (*index, &slabs[*index]));
    for (index, (s, iproj)) in profiles.chain(hydrometeors) {
        receipt.met_records_read += 1;
        let species = species_records.iter().find(|(_, i)| *i == index).map(|(name, _)| *name);
        let column = (cfg.first_guess_hydrometeors && cfg.column_cloud)
            .then(|| crate::column_cloud::FIELDS.into_iter().find(|name| *name == s.field))
            .flatten();
        let ground_pressure = s.field == "PSFC" && cfg.corrections.column();
        if species.is_none() && column.is_none() && !ground_pressure && !LBC_MET_FIELDS.contains(&s.field.as_str()) {
            if !receipt.met_records_ignored.contains(&s.field) {
                receipt.met_records_ignored.push(s.field.clone());
            }
            continue;
        }
        if species.is_some() && !fg.vert_level.contains(&s.xlvl) {
            receipt.hydrometeors.get_or_insert_with(Default::default).records_without_a_height += 1;
            continue;
        }
        receipt.met_records_used += 1;

        let level_index = if s.field != "SOILHGT" && !ground_pressure && column.is_none() {
            distinct_levels.insert(s.xlvl.to_bits());
            if distinct_levels.len() > nfg_cap {
                too_many = true;
            }
            if too_many {
                continue;
            }
            match fg.vert_level.iter().position(|&v| v == s.xlvl) {
                Some(i) => i,
                None => {
                    fg.vert_level.push(s.xlvl);
                    fg.vert_level.len() - 1
                }
            }
        } else {
            0
        };

        // MPAS v8.4.2 mpas_init_atm_cases.F:5731-5752 initializes only
        // these projections. Sampling a consumed Lambert/Mercator/polar field
        // through an uninitialized or lat/lon map would use the wrong points.
        if *iproj != IPROJ_LATLON && *iproj != IPROJ_GAUSS {
            return Err(MpasError::Refusal(format!(
                "case-9 field {} uses projection code {iproj}; native case 9 initializes only lat/lon (0) and Gaussian (4) maps",
                s.field
            )));
        }
        let proj = LatLonProjection {
            lat1: s.start_lat,
            lon1: s.start_lon,
            latinc: s.delta_lat,
            loninc: s.delta_lon,
            knowni: 1.0,
            knownj: 1.0,
            nx: s.nx,
            ny: s.ny,
        };
        let gaussian = if *iproj == IPROJ_GAUSS {
            Some(projection::Gaussian::new(
                s.delta_lat,
                s.start_lat,
                s.start_lon,
                s.nx,
                s.ny,
            )?)
        } else {
            None
        };
        let array = Slab::from_met(&s.values, s.nx, s.ny);
        let ctx = InterpContext {
            array: &array,
            msgval: MSGVAL,
            maskval: None,
            mask: None,
            underflow: cfg.oned_underflow,
            underflow_hits: Some(&underflow_hits),
        };
        let sample = |i: usize, lat: &[f32], lon: &[f32]| -> f32 {
            let (x, y) = match &gaussian {
                Some(g) => g.locate(lat[i], lon[i]),
                None => proj.locate(lat[i], lon[i]),
            };
            // A column amount is taken between the source's points: the sixteen-point curve goes below zero at an edge.
            let methods = if column.is_some() { &methods_of_columns } else { &methods };
            interp_sequence(x, y, &ctx, methods, 0)
        };

        let on_edges = s.field == "UU" || s.field == "VV";
        if on_edges {
            let values: Vec<f32> = (0..n_edges)
                .into_par_iter()
                .map(|e| sample(e, &edge_lat, &edge_lon))
                .collect();
            let dest = if s.field == "UU" {
                &mut fg.u
            } else {
                &mut fg.v
            };
            for (e, v) in values.into_iter().enumerate() {
                dest[e][level_index] = v;
            }
            continue;
        }

        let values: Vec<f32> = (0..n_cells)
            .into_par_iter()
            .map(|c| sample(c, &cell_lat, &cell_lon))
            .collect();
        if let Some(name) = column {
            fg.columns.insert(name, values);
            continue;
        }
        if let Some(name) = species {
            let field = fg.species.entry(name).or_insert_with(|| vec![vec![0.0; nfg_cap]; n_cells]);
            for (c, v) in values.iter().enumerate() {
                field[c][level_index] = *v;
            }
            continue;
        }
        match s.field.as_str() {
            "TT" => {
                for (c, v) in values.iter().enumerate() {
                    fg.t[c][level_index] = *v;
                }
            }
            "RH" => {
                for (c, v) in values.iter().enumerate() {
                    fg.rh[c][level_index] = *v;
                }
            }
            "SPECHUMD" => {
                for (c, v) in values.iter().enumerate() {
                    fg.sh[c][level_index] = *v;
                }
            }
            "GHT" => {
                for (c, v) in values.iter().enumerate() {
                    fg.z[c][level_index] = *v;
                }
            }
            "PRES" | "PRESSURE" => {
                for (c, v) in values.iter().enumerate() {
                    fg.p[c][level_index] = *v;
                }
            }
            "SOILHGT" => fg.soilz.copy_from_slice(&values),
            "PSFC" => fg.psfc = values,
            other => unreachable!("{other} passed the lbc field filter"),
        }
    }

    if too_many {
        return Err(MpasError::Refusal(format!(
            "the intermediate file holds {} distinct levels among the fields the lbc case \
             consumes, more than the declared {nfg_cap}; raise --nfglevels to at least {} and \
             re-run",
            distinct_levels.len(),
            distinct_levels.len()
        )));
    }

    if cfg.first_guess_hydrometeors {
        receipt.hydrometeors.get_or_insert_with(Default::default).species_read =
            fg.species.keys().map(|name| name.to_string()).collect();
    }
    receipt.oned_underflow_sites = underflow_hits.load(std::sync::atomic::Ordering::Relaxed);
    receipt.first_guess_levels_found = fg.vert_level.len();
    Ok(fg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gregorian_clock_agrees_with_known_intervals() {
        assert_eq!(
            seconds_between("2026-08-12_06:00:00", "2026-08-12_06:00:00").unwrap(),
            0
        );
        assert_eq!(
            seconds_between("2026-08-12_06:00:00", "2026-08-12_09:00:00").unwrap(),
            10800
        );
        assert_eq!(
            seconds_between("2026-08-12_06:00:00", "2026-08-13_06:00:00").unwrap(),
            86400
        );
        // Across the 2028 leap day.
        assert_eq!(
            seconds_between("2028-02-28_00:00:00", "2028-03-01_00:00:00").unwrap(),
            2 * 86400
        );
        // Across a non-leap February.
        assert_eq!(
            seconds_between("2026-02-28_00:00:00", "2026-03-01_00:00:00").unwrap(),
            86400
        );
        assert!(seconds_between("nope", "2026-08-12_09:00:00").is_err());
    }

    #[test]
    fn the_lbc_case_consumes_exactly_nine_met_fields() {
        // The dispatch difference from case 7 in one place: no PSFC, no PMSL,
        // no SKINTEMP, no SNOW, no SEAICE, no soil fields.
        for f in [
            "PSFC", "PMSL", "SKINTEMP", "SNOW", "SEAICE", "ST000010", "SM000010",
        ] {
            assert!(!LBC_MET_FIELDS.contains(&f), "{f} must not be consumed");
        }
        for f in [
            "UU", "VV", "TT", "RH", "SPECHUMD", "GHT", "SOILHGT", "PRES", "PRESSURE",
        ] {
            assert!(LBC_MET_FIELDS.contains(&f), "{f} must be consumed");
        }
    }

    fn slab(hdate: &str) -> MetSlab {
        MetSlab {
            format_version: 5,
            xfcst: 0.0,
            start_i: 1.0,
            start_j: 1.0,
            wind_grid_rel: false,
            dx: 0.0,
            dy: 0.0,
            stdlon: 0.0,
            truelat1: 0.0,
            truelat2: 0.0,
            iproj: 0,
            polar: None,
            hdate: hdate.to_string(),
            map_source: String::new(),
            field: "TT".to_string(),
            units: String::new(),
            desc: String::new(),
            xlvl: 100000.0,
            nx: 1,
            ny: 1,
            start_lat: 0.0,
            start_lon: 0.0,
            delta_lat: 1.0,
            delta_lon: 1.0,
            earth_radius_km: 6371.229,
            values: vec![0.0],
        }
    }

    #[test]
    fn in4_correct_mode_extrapolates_boundary_winds_like_the_initial_conditions() {
        // Input winds 10 and 20 m/s at 100 and 300 m; the lowest model edge sits at 50 m.
        // Case 7 (initial conditions) holds the lowest wind constant: 10 m/s.
        let (coord, value) = ([100.0f32, 300.0], [10.0f32, 20.0]);
        let initial = crate::init::dynamics::interp_edge_column(50.0, &coord, &value);
        assert_eq!(initial, 10.0);
        let exact = vertical_interp(50.0, &coord, &value, PhysicsMode::Exact.edge_wind_extrap()).unwrap();
        let correct = vertical_interp(50.0, &coord, &value, PhysicsMode::Correct.edge_wind_extrap()).unwrap();
        assert_eq!(exact, 7.5, "native case 9 extrapolates linearly: IC and LBC disagree");
        assert_eq!(correct.to_bits(), initial.to_bits(), "correct mode: IC and LBC agree");
        // Inside the column both modes interpolate identically.
        let inside = |m: PhysicsMode| vertical_interp(200.0, &coord, &value, m.edge_wind_extrap()).unwrap();
        assert_eq!(inside(PhysicsMode::Exact).to_bits(), inside(PhysicsMode::Correct).to_bits());
    }

    #[test]
    fn in5_correct_mode_refuses_records_of_another_time() {
        let path = std::path::Path::new("MET:2023-03-31_12:15");
        let hour = [slab("2023-03-31_12:00:00")];
        let quarter = [slab("2023-03-31_12:15:00")];
        let err = check_valid_time(&hour, "2023-03-31_12:15:00", path).unwrap_err().to_string();
        assert!(err.contains("not at the requested boundary time 2023-03-31_12:15:00"), "{err}");
        assert!(check_valid_time(&quarter, "2023-03-31_12:15:00", path).is_ok());
        // Writers that shorten hdate to the hour or minute are read as that full time.
        assert!(check_valid_time(&[slab("2023-03-31_12")], "2023-03-31_12:00:00", path).is_ok());
        assert!(check_valid_time(&[slab("2023-03-31_12:15")], "2023-03-31_12:15:00", path).is_ok());
        assert!(check_valid_time(&[slab("2023-03-31_12")], "2023-03-31_12:15:00", path).is_err());
    }

    #[test]
    fn exact_mode_receipt_carries_no_mode_keys() {
        // MODE-KEY plumbing: an exact-mode receipt is the receipt of the producer before the switch.
        let receipt = |m: PhysicsMode| LbcReceipt {
            physics_mode: (m == PhysicsMode::Correct).then(|| m.label().to_string()),
            corrections: m.corrections(),
            ..Default::default()
        };
        let exact = serde_json::to_string_pretty(&receipt(PhysicsMode::Exact)).unwrap();
        assert!(!exact.contains("physics_mode") && !exact.contains("corrections"), "{exact}");
        let correct = serde_json::to_value(receipt(PhysicsMode::Correct)).unwrap();
        assert_eq!(correct["physics_mode"], "correct");
        assert_eq!(correct["corrections"], serde_json::json!(["IN4", "IN5", "IN6"]));
    }

    #[test]
    fn the_mode_key_refuses_anything_but_exact_or_correct() {
        assert_eq!(PhysicsMode::parse("exact").unwrap(), PhysicsMode::Exact);
        assert_eq!(PhysicsMode::parse("correct").unwrap(), PhysicsMode::Correct);
        assert!(PhysicsMode::parse("corect").is_err());
        assert_eq!(PhysicsMode::default(), PhysicsMode::Correct);
        assert!(PhysicsMode::Exact.corrections().is_empty());
        assert_eq!(PhysicsMode::Correct.corrections(), vec!["IN4", "IN5", "IN6"]);
    }

    #[test]
    fn the_virtual_factor_here_is_the_literal_not_rvord() {
        use crate::init::dynamics::constants::RVORD;
        assert_eq!(VIRTUAL_161, 1.61f32);
        assert_ne!(
            VIRTUAL_161,
            RVORD - 1.0,
            "1.61 is not rvord - 1, and the difference is the point"
        );
    }
}
