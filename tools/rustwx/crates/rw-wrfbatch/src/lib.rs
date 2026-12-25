//! The wrfout import lane and the panel/overlay seam, as a library.
//!
//! `main.rs` (the `rw_wrfbatch` binary) keeps its own `#[path]` module
//! declarations and is not built from this target -- adding a library here
//! is purely additive, and the renderer binary's bytes are unaffected by
//! anything in this file.  What the library exists for is the two SIBLING
//! binaries in this crate:
//!
//! * `rw_ensbatch` -- ensemble products (mean, spread, max, NMEP, PMM,
//!   paintball) from N member wrfouts at one valid time;
//! * `rw_obsgrid` -- the `gpuwm-obs.radar-grid` observation grid (v1 and
//!   the windowed v2), read natively rather than disguised as a forecast.
//!
//! Both need the same three things `rw_wrfbatch` already has: the hardened
//! wrfout import ([`wrf_process`]), a way to put an arbitrary 2-D plane
//! through the production render path ([`panel`]), and a way to put a
//! place known in degrees onto that panel ([`annotate`]).

pub mod cyclone_products;
pub mod solar_products;
pub mod annotate;
pub mod compare;
pub mod latlon_pair;
pub mod coverage;
pub mod nowcast_frames;
pub mod da_sheet;
pub mod verification;
/// The numbers behind `gpuwm verify-ensemble` (experimental): `rw_verify --ensemble-score COMMAND ...`.
pub mod ens_score;
pub mod scorecard;
pub mod verification_io;
pub mod verification_render;
pub mod station_overlay;
pub mod panel;
pub mod nextgen_products;
pub mod ocean_products;
pub mod ensemble_look;
pub mod ensemble_products;
pub mod ensemble_reduce;
/// The projection a WRF-shaped grid is laid out on, recovered from its XLAT/XLONG (ensemble aggregates carry no
/// MAP_PROJ).
pub mod mesh_projection;
pub mod sfire;
pub mod fire_observations;
pub mod snowfall;
// The binary compiles its own copy of some modules; `rw_wrfbatch::` names this library's from either (snowfall::handed).
extern crate self as rw_wrfbatch;
pub mod nbm_slr;
pub mod ptype_series;
mod visibility;
mod source_memo;
pub mod domain_naming;

#[path = "grib_import.rs"]
pub mod grib_import;
#[path = "local_import.rs"]
pub mod local_import;
#[path = "nest_move.rs"]
mod nest_move;
#[path = "postproc_severe.rs"]
pub mod postproc_severe;
mod row_bands;
#[path = "wrf_process.rs"]
pub mod wrf_process;
#[path = "wrf_volumes.rs"]
pub mod wrf_volumes;
/// Keep profiles (`--keep-profile globe|all`): which planes a store keep computes.
pub mod keep_profile;

pub mod obs_grid;
pub mod scales;
pub mod section;
pub mod process_request;
pub mod viewer_profile;
mod isobaric_vorticity;
mod wrf_chart_planes;
mod wrf_column_planes;
mod ivt;

pub mod cf_grid;
pub mod gridded_verification;
pub mod cf_render;
pub mod comparison_observations;

pub mod hubwind_products;
pub mod lightning_verification;
mod wrf_vertical_velocity;
mod wrf_level_planes;
mod observed_radar;
mod mslp_smoothing;
