//! `rw_ensbatch` -- ensemble products from N member wrfouts, one valid
//! time, one panel.
//!
//! `rw_wrfbatch`'s contract is one run's frames into one store, and its
//! positional list means "these files are the same run" -- so N members at
//! one valid time cannot be expressed in it at all, and `gpuwm.rustwx`
//! already drives it one file per invocation with its own store root for
//! exactly that reason.  This binary is the shape that DOES fit: every
//! member imported into its own store, one 2-D plane read from each, the
//! reduction done in Rust (`rustwx-ensemble`), and the result put through
//! the same production render path a deterministic panel takes.
//!
//! A MEMBER is a time series, not a file: `frames_per_outfile = 1` is
//! WRF's default, so a member normally arrives as N single-frame wrfouts
//! and all N enter that member's store together.  `--frames` then indexes
//! real valid times.
//!
//! What the reductions are, and what each one is for, is documented once,
//! in `rustwx-ensemble`, because that is where they can be tested.
//!
//! ```text
//! rw_ensbatch --store-root DIR --out-dir DIR
//!             (--manifest FILE.json | --member N=WRFOUT_OR_MEMBER_DIR ...)
//!             [--field refl|uh|precip|t2|wspd10|visibility|fog_prob]
//!             [--products mean,spread,prob,pmm,paintball,max]
//!             [--threshold V] [--neighborhood-km V] [--frames all|N]
//!             [--nan-policy mask|refuse] [--pmm-tie-rule average|flat-index]
//!             [--accept-status LIST] [--width N --height N | --layout-scale S]
//!             [--source-label TEXT] [--overlays FILE] [--annotate FILE]
//! rw_ensbatch --list-fields | --help | --abi
//! ```

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rustwx_core::{CanonicalField, FieldSelector};
use rustwx_ensemble::{
    MemberStack, NanPolicy, PmmTieRule, ensemble_max, ensemble_mean, ensemble_spread,
    exceedance_probability,
    member_color, missingness_report, pmm_tie_report, probability_matched_mean,
};
use rustwx_render::{
    Color, ColorScale, ContourLayer, DiscreteColorScale, ExtendMode, LegendControls, LegendMode,
    LevelDensity, RenderDensity,
};
use rusty_weather::render_all::StoreFieldSource;
use rw_wrfbatch::annotate::{MapOverlays, PanelAnnotations, parse_color};
use rw_wrfbatch::ensemble_look::{Reach, limit_words, paintball_areas, quiet_note, spread_look, value_legend};
use rw_wrfbatch::panel::{PanelRequest, canvas_size, layout_path, render_panel_chance, render_panel_keyed, render_panel_values, safe_component};
use rw_wrfbatch::scales;
use rw_wrfbatch::wrf_process::{WrfProcessMessage, WrfProcessOptions, spawn_process_paths};

/// The `--abi` contract line, in the shape the two sibling binaries use:
/// the vocabulary the PYTHON half parses, not a version number.
use crate::cli_contracts::ENSBATCH as ABI_MARKER;

/// Member statuses averaged without an explicit opt-in.
///
/// Both spellings are real: `DONE` is what `gpuwm.ensemble.manifest`
/// records and `complete` is the older spelling manifests in the field
/// still carry.  Deliberately short -- `RUNNING` and `FAILED` are exactly
/// the members that must not be averaged.
const DEFAULT_ACCEPT_STATUS: [&str; 2] = ["DONE", "complete"];

struct FieldSpec {
    name: &'static str,
    title: &'static str,
    units: &'static str,
    unit_slug: &'static str,
    default_threshold: f64,
}

fn field_specs() -> Vec<FieldSpec> {
    vec![
        FieldSpec {name:"visibility",title:"visibility",units:"m",unit_slug:"m",default_threshold:1000.0},
        FieldSpec {name:"fog_prob",title:"visibility",units:"m",unit_slug:"m",default_threshold:1000.0},
        FieldSpec {
            name: "refl",
            title: "composite reflectivity",
            units: "dBZ",
            unit_slug: "dbz",
            default_threshold: 40.0,
        },
        FieldSpec {
            name: "uh",
            // The stored value is the largest since the frame before (UP_HELI_MAX); this program reads frames alone and
            // cannot tell how long that is.
            title: "max 2-5 km updraft helicity since the last output",
            units: "m2 s-2",
            unit_slug: "m2s2",
            default_threshold: 75.0,
        },
        // The low-level interval-max layers (UP_HELI_MAX01/02/03; WOOF
        // uh-layers, 2026-11-02): 0-1 km thresholded at 10 by default (it runs
        // an order weaker than 2-5 km), 0-2 and 0-3 km at 50.
        FieldSpec { name: "uh01", title: "max 0-1 km updraft helicity since the last output", units: "m2 s-2", unit_slug: "m2s2", default_threshold: 10.0 },
        FieldSpec { name: "uh02", title: "max 0-2 km updraft helicity since the last output", units: "m2 s-2", unit_slug: "m2s2", default_threshold: 50.0 },
        FieldSpec { name: "uh03", title: "max 0-3 km updraft helicity since the last output", units: "m2 s-2", unit_slug: "m2s2", default_threshold: 50.0 },
        FieldSpec {
            name: "precip",
            title: "accumulated precipitation",
            units: "mm",
            unit_slug: "mm",
            default_threshold: 25.0,
        },
        FieldSpec {
            name: "t2",
            title: "2 m temperature",
            units: "K",
            unit_slug: "k",
            // 30 C (86 F), as in the maps the ensemble run draws itself; 303 K was named 29.9 C beside them.
            default_threshold: 303.15,
        },
        FieldSpec {
            name: "wspd10",
            title: "10 m wind speed",
            units: "m s-1",
            unit_slug: "ms",
            default_threshold: 25.0,
        },
        // Window totals (importer env GPUWM_SNOW_SINCE): snowfall between
        // a named start frame and the drawn frame, so storm and daily
        // totals exist for members that started before the window.
        FieldSpec {
            name: "snowfall_win",
            title: "snowfall over the window (land model)",
            units: "mm",
            unit_slug: "mm",
            default_threshold: 25.4,
        },
        FieldSpec {
            name: "snow10_win",
            title: "10:1 snowfall over the window",
            units: "mm",
            unit_slug: "mm",
            default_threshold: 25.4,
        },
        FieldSpec { name: "snowkuchera_win", title: "Kuchera snowfall over the saved-frame window", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_depth", title: "standing snow depth", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        // 10 m gust (UPP method, importer) and the snow-level guide (ft MSL).
        FieldSpec {
            name: "gust",
            title: "10 m wind gust",
            units: "m s-1",
            unit_slug: "ms",
            default_threshold: 25.93,
        },
        FieldSpec {
            name: "snowlevel",
            title: "snow level guide (wet-bulb 0 C height)",
            units: "ft",
            unit_slug: "ft",
            default_threshold: 5000.0,
        },
        // The winter fields of the ArWen route's ensemble (woof ensemble/precip_type.py), the same names, units and
        // thresholds (series_thresholds), made from each member's own history (rw_wrfbatch::ptype_series), not from
        // a store import. 23 Nov 2026: a hex ensemble drew no snow, sleet or freezing rain.
        FieldSpec { name: "ptype_snow", title: "snow at the valid time", units: "1", unit_slug: "", default_threshold: 0.5 },
        FieldSpec { name: "ptype_ice_pellets", title: "sleet at the valid time", units: "1", unit_slug: "", default_threshold: 0.5 },
        FieldSpec { name: "ptype_freezing_rain", title: "freezing rain at the valid time", units: "1", unit_slug: "", default_threshold: 0.5 },
        FieldSpec { name: "ptype_rain", title: "rain at the valid time", units: "1", unit_slug: "", default_threshold: 0.5 },
        FieldSpec { name: "snow_10to1_total", title: "snowfall since the start, 10:1 (snow and sleet)", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_kuchera_total", title: "snowfall since the start, Kuchera ratio", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_nbm_total", title: "snowfall since the start, NBM snow ratio", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_liquid_total", title: "snow since the start (liquid)", units: "mm", unit_slug: "mm", default_threshold: 2.54 },
        FieldSpec { name: "snow_model_total", title: "snowfall since the start, model snow (land model density)", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_depth_now", title: "snow depth", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "freezing_rain_total", title: "freezing rain since the start (liquid)", units: "mm", unit_slug: "mm", default_threshold: 1.0 },
        FieldSpec { name: "ice_pellets_total", title: "sleet since the start (liquid)", units: "mm", unit_slug: "mm", default_threshold: 0.254 },
        FieldSpec { name: "rain_liquid_total", title: "rain since the start (not freezing)", units: "mm", unit_slug: "mm", default_threshold: 2.54 },
        // The single run's 24 h snowfalls and snow depth change (winter products check r3, defect 6).
        FieldSpec { name: "snow_10to1_24h", title: "24 h snowfall, 10:1 (snow and sleet)", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_kuchera_24h", title: "24 h snowfall, Kuchera ratio", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_nbm_24h", title: "24 h snowfall, NBM snow ratio", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_model_24h", title: "24 h snowfall, model snow (land model density)", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
        FieldSpec { name: "snow_depth_change", title: "snow depth change since the start", units: "mm", unit_slug: "mm", default_threshold: 25.4 },
    ]
}

/// The probability thresholds of the winter fields, first the default: the ArWen route's DEFAULT_THRESHOLDS rows
/// (woof ensemble/batch_products.py), so both routes offer the same chances.
fn series_thresholds(field: &str) -> Option<&'static [f64]> {
    Some(match field {
        "snow_10to1_total" | "snow_kuchera_total" | "snow_nbm_total" | "snow_model_total"
        | "snow_10to1_24h" | "snow_kuchera_24h" | "snow_nbm_24h" | "snow_model_24h" => &[25.4, 50.8, 101.6, 152.4, 203.2, 304.8],
        "snow_depth_change" => &[25.4, 152.4, 304.8],
        "snow_depth_now" => &[25.4, 152.4, 304.8],
        "snow_liquid_total" => &[2.54, 6.35, 12.7, 25.4],
        "freezing_rain_total" => &[1.0, 5.0, 10.0],
        "ice_pellets_total" => &[0.254, 2.54, 6.35, 12.7],
        "rain_liquid_total" => &[2.54, 12.7, 25.4],
        "ptype_snow" | "ptype_ice_pellets" | "ptype_freezing_rain" | "ptype_rain" => &[0.5],
        _ => return None,
    })
}

/// The colours a winter field is drawn on: the single run's snowfall product for snow depths, its precipitation
/// colours for liquid amounts; a type's chance has none (field_panel draws it on the probability colours).
fn series_style(field: &str) -> Option<rustwx_products::viewer::StoreVariableStyle> {
    use rustwx_products::viewer::operational_style_for_store_variable as style;
    match field {
        "snow_10to1_total" | "snow_kuchera_total" | "snow_nbm_total" | "snow_model_total" | "snow_depth_now"
        | "snow_10to1_24h" | "snow_kuchera_24h" | "snow_nbm_24h" | "snow_model_24h" | "snow_depth_change" => rw_wrfbatch::ensemble_products::snowfall_style("mm"),
        "snow_liquid_total" | "freezing_rain_total" | "ice_pellets_total" | "rain_liquid_total" => style("rain_total",
            &serde_json::to_value(FieldSelector::surface(CanonicalField::TotalPrecipitation)).ok()?, "mm",
            rustwx_core::ModelId::WrfGdex),
        _ => None,
    }
}

/// The canonical store selector each field reads.
///
/// Selectors, never stored variable NAMES: the name is an import-lane
/// spelling and the selector is the physical identity, which is what makes
/// the ensemble mean of reflectivity wear the same NWS ladder the
/// deterministic panel wears.
fn field_selector(field: &str) -> Option<FieldSelector> {
    match field {
        "visibility" | "fog_prob" => Some(FieldSelector::surface(CanonicalField::Visibility)),
        "refl" => Some(FieldSelector::entire_atmosphere(
            CanonicalField::CompositeReflectivity,
        )),
        "uh" => Some(FieldSelector::height_layer_agl(
            CanonicalField::UpdraftHelicity,
            2000,
            5000,
        )),
        "uh01" => Some(FieldSelector::height_layer_agl(CanonicalField::UpdraftHelicity, 0, 1000)),
        "uh02" => Some(FieldSelector::height_layer_agl(CanonicalField::UpdraftHelicity, 0, 2000)),
        "uh03" => Some(FieldSelector::height_layer_agl(CanonicalField::UpdraftHelicity, 0, 3000)),
        "precip" => Some(FieldSelector::surface(CanonicalField::TotalPrecipitation)),
        "t2" => Some(FieldSelector::height_agl(CanonicalField::Temperature, 2)),
        "wspd10" => Some(FieldSelector::height_agl(CanonicalField::WindSpeed, 10)),
        "gust" => Some(FieldSelector::height_agl(CanonicalField::WindGust, 10)),
        "snowfall_win" => Some(FieldSelector::surface(CanonicalField::ModelSnowfall)),
        "snow10_win" => Some(FieldSelector::surface(CanonicalField::Snowfall10to1)),
        "snowkuchera_win" => Some(FieldSelector::surface(CanonicalField::SnowfallKuchera)),
        "snow_depth" => Some(FieldSelector::surface(CanonicalField::SnowDepth)),
        _ => None,
    }
}

/// The store planes an ensemble member import keeps: the plane each field
/// reads, for the field this call draws and every field named in
/// `RUSTWX_ENS_IMPORT_FIELDS` (comma list), so several calls that share one
/// member store (one import, many fields) agree on one scoped run.
///
/// WHAT BREAKAGE THIS PREVENTS (gate law): every member import ran the WHOLE
/// WRF science plan (13 parcel diagnostics, the isobaric and sounding
/// volumes, simulated IR, every raw plane) to read ONE 2-D plane per field:
/// 82-282 s per member, 474-795 s per 18-member, 5-time OK-WoFS cycle on a
/// 64-core box (2026-11-03), most of the cycle's map budget.
///
/// `None` (the whole plan, as before) for a field this table does not
/// scope: the snow windows read a baseline frame and the snow level a named
/// variable, so they keep the import they were proven on.
fn import_scope(field: &str) -> Option<Vec<String>> {
    let mut fields = vec![field.to_string()];
    if let Ok(extra) = std::env::var("RUSTWX_ENS_IMPORT_FIELDS") {
        fields.extend(extra.split(',').map(str::trim).filter(|f| !f.is_empty()).map(str::to_string));
    }
    let mut names = Vec::new();
    for field in &fields {
        match field.as_str() {
            "refl" | "uh" | "uh01" | "uh02" | "uh03" | "precip" | "t2" | "wspd10" | "gust"
            | "visibility" | "fog_prob" => names.push(
                rw_wrfbatch::wrf_process::store_name_for_selector(field_selector(field)?),
            ),
            _ => return None,
        }
    }
    names.sort();
    names.dedup();
    Some(names)
}

fn field_variable(field: &str) -> Option<&'static str> {
    match field {
        "snowlevel" => Some("wrf_snow_level_ft"),
        _ => None,
    }
}

struct Args {
    store_root: PathBuf,
    out_dir: PathBuf,
    /// Member number -> the wrfout frames that ARE that member, in
    /// model-time order.  A member is a time series, not a file.
    members: Vec<(u32, Vec<PathBuf>)>,
    field: String,
    products: Vec<String>,
    threshold: Option<f64>,
    /// Extra probability thresholds (`--thresholds a,b,...`): one `prob`
    /// panel per value from ONE member import.
    thresholds: Vec<f64>,
    neighborhood_km: f64,
    frames: Option<usize>,
    nan_policy: NanPolicy,
    tie_rule: PmmTieRule,
    width: u32,
    height: u32,
    /// `--layout-scale`: each planned canvas this many times its standard size.
    layout_scale: f64,
    source_label: String,
    overlays: Option<MapOverlays>,
    annotations: Option<PanelAnnotations>,
}

fn usage() -> &'static str {
    "usage: rw_ensbatch --store-root DIR --out-dir DIR \
(--manifest FILE.json | --member N=WRFOUT_OR_MEMBER_DIR ...) [--field refl|uh|precip|t2|wspd10|visibility|fog_prob] \
[--products mean,spread,prob,pmm,paintball,max] [--threshold V] [--neighborhood-km V] \
[--frames all|N] [--nan-policy mask|refuse] [--pmm-tie-rule average|flat-index] \
[--accept-status LIST] [--domain dNN] [--width N --height N | --layout-scale S] [--source-label TEXT] \
[--overlays FILE.json] [--annotate FILE.json]\n       \
rw_ensbatch --list-fields | --help | --abi"
}

enum Invocation {
    Run(Box<Args>),
    ListFields,
    Abi,
    Help,
}

fn parse_args() -> Result<Invocation, String> {
    let mut store_root = None;
    let mut out_dir = None;
    let mut manifest: Option<PathBuf> = None;
    let mut explicit: Vec<(u32, PathBuf)> = Vec::new();
    // Which NEST to reduce, when a member holds more than one.  Kept as
    // a request rather than applied as it is parsed, because the flag
    // may arrive after the --member it selects within.
    let mut domain: Option<String> = None;
    let mut field = "refl".to_string();
    let mut products: Option<String> = None;
    let mut threshold: Option<f64> = None;
    let mut thresholds: Vec<f64> = Vec::new();
    let mut neighborhood_km = 0.0f64;
    let mut frames: Option<usize> = None;
    let mut nan_policy = NanPolicy::Mask;
    let mut tie_rule = PmmTieRule::default();
    let (mut width, mut height) = (None, None);
    let mut layout_scale: Option<f64> = None;
    let mut source_label = crate::cli_contracts::default_source_label();
    let mut accept_status: Vec<String> =
        DEFAULT_ACCEPT_STATUS.iter().map(|s| s.to_string()).collect();
    let mut overlays_path: Option<PathBuf> = None;
    let mut annotate_path: Option<PathBuf> = None;

    let mut raw = std::env::args().skip(1);
    while let Some(arg) = raw.next() {
        let mut value = || -> Result<String, String> {
            raw.next()
                .ok_or_else(|| format!("{arg} requires a value"))
        };
        match arg.as_str() {
            "--store-root" => store_root = Some(PathBuf::from(value()?)),
            "--out-dir" => out_dir = Some(PathBuf::from(value()?)),
            "--manifest" => manifest = Some(PathBuf::from(value()?)),
            "--member" => {
                let spec = value()?;
                let (number, path) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("--member wants NUMBER=PATH, got {spec:?}"))?;
                let number: u32 = number
                    .trim()
                    .parse()
                    .map_err(|err| format!("--member {spec:?}: {err}"))?;
                // One file, or the member DIRECTORY holding its frames --
                // the manifest route and this one describe the same thing,
                // so they accept the same thing.  The directory is walked
                // after the whole command line is read, so --domain
                // selects within it wherever the two flags were typed.
                explicit.push((number, PathBuf::from(path)));
            }
            "--field" => field = value()?,
            "--products" => products = Some(value()?),
            "--thresholds" => {
                for item in value()?.split(',').filter(|t| !t.trim().is_empty()) {
                    thresholds.push(
                        item.trim()
                            .parse()
                            .map_err(|err| format!("invalid --thresholds: {err}"))?,
                    );
                }
            }
            "--threshold" => {
                threshold = Some(
                    value()?
                        .parse()
                        .map_err(|err| format!("invalid --threshold: {err}"))?,
                )
            }
            "--neighborhood-km" => {
                neighborhood_km = value()?
                    .parse()
                    .map_err(|err| format!("invalid --neighborhood-km: {err}"))?
            }
            "--frames" => {
                let raw_value = value()?;
                if !raw_value.eq_ignore_ascii_case("all") {
                    frames = Some(
                        raw_value
                            .parse()
                            .map_err(|err| format!("invalid --frames: {err}"))?,
                    );
                }
            }
            "--nan-policy" => {
                nan_policy = NanPolicy::parse(&value()?).map_err(|err| err.to_string())?
            }
            "--pmm-tie-rule" => {
                tie_rule = PmmTieRule::parse(&value()?).map_err(|err| err.to_string())?
            }
            "--accept-status" => {
                accept_status = value()?
                    .split(',')
                    .map(|token| token.trim().to_string())
                    .filter(|token| !token.is_empty())
                    .collect();
            }
            "--width" => {
                width = Some(value()?
                    .parse()
                    .map_err(|err| format!("invalid --width: {err}"))?)
            }
            "--height" => {
                height = Some(value()?
                    .parse()
                    .map_err(|err| format!("invalid --height: {err}"))?)
            }
            // Which nest to reduce.  A member directory holding two
            // nests is two forecasts, and the roster loader refuses it
            // rather than pick; this is how the operator picks.
            "--domain" => {
                let token = value()?;
                if !domain_token_shape(&token) {
                    return Err(format!(
                        "--domain wants a nest token like d02, got {token:?}"
                    ));
                }
                domain = Some(token);
            }
            "--source-label" => source_label = value()?,
            "--layout-scale" => {
                let scale: f64 = value()?.parse().map_err(|err| format!("invalid --layout-scale: {err}"))?;
                if !(0.25..=4.0).contains(&scale) {
                    return Err(format!("--layout-scale {scale} is outside 0.25 to 4"));
                }
                layout_scale = Some(scale);
            }
            "--overlays" => overlays_path = Some(PathBuf::from(value()?)),
            "--annotate" => annotate_path = Some(PathBuf::from(value()?)),
            "--list-fields" => return Ok(Invocation::ListFields),
            "--abi" => return Ok(Invocation::Abi),
            "--help" | "-h" => return Ok(Invocation::Help),
            other => return Err(format!("unknown option {other}")),
        }
    }

    let mut members: Vec<(u32, Vec<PathBuf>)> = Vec::new();
    for (number, path) in explicit {
        let frames = if path.is_dir() {
            member_wrfout_series(&path, domain.as_deref())
                .map_err(|problem| format!("--member {number}: {problem}"))?
        } else {
            vec![path]
        };
        members.push((number, frames));
    }
    if let Some(path) = &manifest {
        members.extend(load_manifest(path, &accept_status, domain.as_deref())?);
    }
    members.sort_by_key(|(number, _)| *number);
    members.dedup_by_key(|(number, _)| *number);
    if members.is_empty() {
        return Err("no members: pass --manifest FILE.json or one or more \
                    --member NUMBER=WRFOUT (a single frame) or \
                    NUMBER=MEMBER_DIR (its whole series)"
            .to_string());
    }
    if field_selector(&field).is_none() && field_variable(&field).is_none()
        && !rw_wrfbatch::ptype_series::is_field(&field) {
        return Err(format!(
            "unknown --field {field:?}; --list-fields prints the vocabulary"
        ));
    }
    // The matched mean suits echo and rain; of wind or temperature it is drawn when it is named (enprod's pmm_in_all).
    let products: Vec<String> = products
        .as_deref()
        .unwrap_or(if matches!(field.as_str(), "refl" | "precip") {
            "mean,spread,prob,pmm,paintball,max"
        } else {
            "mean,spread,prob,paintball,max"
        })
        .split(',')
        .map(|token| token.trim().to_ascii_lowercase())
        .filter(|token| !token.is_empty())
        .collect();
    for product in &products {
        if !matches!(
            product.as_str(),
            "mean" | "spread" | "prob" | "pmm" | "paintball" | "max"
        ) {
            return Err(format!(
                "unknown product {product:?}; choose from mean, spread, prob, pmm, paintball, max"
            ));
        }
    }

    if layout_scale.is_some() && (width.is_some() || height.is_some()) {
        return Err("--layout-scale sizes a planned canvas; --width and --height name the pixels instead".into());
    }
    let layout_scale = layout_scale.unwrap_or(1.0);
    // No size: each map's canvas is planned from the members' grid (a whole globe keeps its own canvas).
    let (width, height) = canvas_size(width, height, rw_wrfbatch::ensemble_products::DEFAULT_CANVAS);
    Ok(Invocation::Run(Box::new(Args {
        store_root: store_root.ok_or("--store-root is required")?,
        out_dir: out_dir.ok_or("--out-dir is required")?,
        members,
        field,
        products,
        threshold,
        thresholds,
        neighborhood_km,
        frames,
        nan_policy,
        tie_rule,
        width,
        height,
        layout_scale,
        source_label,
        overlays: overlays_path
            .as_deref()
            .map(MapOverlays::load)
            .transpose()?,
        annotations: annotate_path
            .as_deref()
            .map(PanelAnnotations::load)
            .transpose()?,
    })))
}

/// `ensemble-manifest.json` (`gpuwm-ensemble-manifest.v1`) -> the roster.
///
/// The roster comes from the manifest and is never guessed from a
/// directory listing, because a member that failed to run leaves no
/// directory and would silently shrink the ensemble.  A member whose
/// status is not accepted is REPORTED with its status, so the operator
/// learns the right `--accept-status` from the refusal rather than from
/// documentation.
///
/// `domain` is the operator's nest choice (`--domain d02`), applied to
/// every member by the same token, which is the disambiguation the
/// per-member ambiguity refusal below asks for.
fn load_manifest(
    path: &Path,
    accept_status: &[String],
    domain: Option<&str>,
) -> Result<Vec<(u32, Vec<PathBuf>)>, String> {
    let bytes =
        std::fs::read(path).map_err(|err| format!("read manifest {}: {err}", path.display()))?;
    let document: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|err| format!("parse manifest {}: {err}", path.display()))?;
    let root = path.parent().unwrap_or(Path::new("."));
    let records = document
        .get("members")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            format!(
                "{}: 'members' must be a list of member records",
                path.display()
            )
        })?;
    let mut members = Vec::new();
    let mut refused: Vec<String> = Vec::new();
    let mut statuses_seen: BTreeMap<String, usize> = BTreeMap::new();
    for (index, record) in records.iter().enumerate() {
        let number = ["member", "id", "index", "number"]
            .iter()
            .find_map(|key| record.get(*key).and_then(serde_json::Value::as_u64))
            .map(|value| value as u32);
        let Some(number) = number else {
            refused.push(format!(
                "members[{index}]: no member number (member/id/index/number)"
            ));
            continue;
        };
        let status = record
            .get("status")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        *statuses_seen.entry(status.to_string()).or_default() += 1;
        if !accept_status.iter().any(|accepted| accepted == status) {
            refused.push(format!("member {number}: status {status:?}"));
            continue;
        }
        let directory = ["member_dir", "dir", "directory", "path"]
            .iter()
            .find_map(|key| record.get(*key).and_then(serde_json::Value::as_str))
            .map(|value| root.join(value))
            .unwrap_or_else(|| root.join(format!("member_{number:03}")));
        match member_wrfout_series(&directory, domain) {
            Ok(wrfouts) => members.push((number, wrfouts)),
            Err(problem) => refused.push(format!("member {number}: {problem}")),
        }
    }
    if members.is_empty() {
        let found = statuses_seen
            .iter()
            .map(|(status, count)| format!("{status:?} x{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "{}: no member survived the roster gate. Accepting {:?}; the \
             manifest carries {}. Problems: {}",
            path.display(),
            accept_status,
            if found.is_empty() {
                "no statuses".to_string()
            } else {
                found
            },
            refused.join("; ")
        ));
    }
    for problem in &refused {
        eprintln!("MEMBER_SKIPPED\t{problem}");
    }
    Ok(members)
}

/// `true` for a nest token the filenames can actually carry: `d` and two
/// digits, the shape `wrfout_dNN_...` is written with.
///
/// The shape is checked at the DOOR so `--domain 2` is one sentence about
/// the flag rather than "no d2 wrfout" repeated once per member.
fn domain_token_shape(token: &str) -> bool {
    let mut chars = token.chars();
    chars.next() == Some('d')
        && token.len() == 3
        && chars.all(|c| c.is_ascii_digit())
}

/// The `dNN` token of one wrfout filename, or `None`.
///
/// The FILENAME token and not a global attribute, so the engine and the
/// python half that asks for `--domain d02` are reading the same fact
/// off the same string.
fn wrfout_domain_token(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let rest = name.strip_prefix("wrfout_d")?;
    let digits: String = rest.chars().take(2).collect();
    (digits.len() == 2 && digits.chars().all(|c| c.is_ascii_digit()))
        .then(|| format!("d{digits}"))
}

/// One member's wrfout time series, in model-time order, or `Err` naming
/// the ambiguity.
///
/// A member directory holding two NESTS is not a member with two files,
/// it is two forecasts, and picking one of them by filename order would
/// average d01 for some members and d02 for others with nothing on the
/// transcript saying so.  The domain is therefore required to be
/// unambiguous, and the refusal names both domains it found and the flag
/// that picks one: `--domain dNN` selects the nest in every member by the
/// same token, so the choice is made once for the whole ensemble.
///
/// Several files of ONE domain are a TIME SERIES, and all of them are the
/// member: `frames_per_outfile = 1` is WRF's default and what every
/// member this tree has prepped actually wrote, so a member's frames
/// normally arrive one per file.  Returning only the newest -- which is
/// what this did -- imported exactly the final valid time into the
/// member's store, so `--frames 0` silently rendered the last hour under
/// the name of the first and `--frames 1` refused with "its store has 1
/// frame(s)".  rw-store merges files written into ONE run, which is
/// precisely what a member's own frames are, so the whole series goes in
/// together and `--frames` indexes real valid times.
///
/// Ordered by the model timestamp in the filename rather than by raw
/// name, the same rule `local_import::parse_wrf_timestamp` exists to
/// serve; a file whose name carries no parsable stamp sorts after the
/// stamped ones, by name, rather than being dropped.
fn member_wrfout_series(
    directory: &Path,
    domain: Option<&str>,
) -> Result<Vec<PathBuf>, String> {
    let mut found: Vec<PathBuf> = Vec::new();
    let entries = std::fs::read_dir(directory)
        .map_err(|err| format!("read {}: {err}", directory.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|name| name.to_str())
                .map(|name| name.starts_with("wrfout"))
                .unwrap_or(false)
        {
            found.push(path);
        }
    }
    let domains: std::collections::BTreeSet<String> = found
        .iter()
        .filter_map(|path| wrfout_domain_token(path))
        .collect();
    if let Some(wanted) = domain {
        // The operator has named the nest, so this is a selection and
        // not an ambiguity: keep that nest's frames and nothing else.
        found.retain(|path| wrfout_domain_token(path).as_deref() == Some(wanted));
        if found.is_empty() {
            return Err(format!(
                "{} holds no {} wrfout; it holds {}. Name a nest every \
                 member carries with --domain dNN",
                directory.display(),
                wanted,
                if domains.is_empty() {
                    "no wrfout_dNN file".to_string()
                } else {
                    domains.into_iter().collect::<Vec<_>>().join(", ")
                }
            ));
        }
    } else if domains.len() > 1 {
        return Err(format!(
            "{} holds more than one domain ({}); an ensemble product of \
             mixed nests is not an ensemble product. Pick the nest with \
             --domain dNN, or point --member at the file you mean",
            directory.display(),
            domains.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    if found.is_empty() {
        return Err(format!("no wrfout under {}", directory.display()));
    }
    found.sort_by_cached_key(|path| {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_string();
        match wrf_model_timestamp(&name) {
            Some(stamp) => (0u8, stamp, name),
            None => (1u8, String::new(), name),
        }
    });
    Ok(found)
}

/// The sortable `YYYYMMDDHHMMSS` stamp inside a wrfout filename.
///
/// The same scan `local_import::parse_wrf_timestamp` runs, kept here
/// because that one is `pub(crate)` to the library target and this is a
/// binary: both accept the `_` and `:` time separators WRF and the
/// exact-time lane emit.
fn wrf_model_timestamp(name: &str) -> Option<String> {
    let bytes = name.as_bytes();
    if bytes.len() < 19 {
        return None;
    }
    for start in 0..=bytes.len().saturating_sub(19) {
        let slice = &name[start..start + 19];
        let chars = slice.as_bytes();
        let shaped = chars[4] == b'-'
            && chars[7] == b'-'
            && chars[10] == b'_'
            && matches!(chars[13], b':' | b'_')
            && matches!(chars[16], b':' | b'_')
            && chars
                .iter()
                .enumerate()
                .filter(|(index, _)| !matches!(index, 4 | 7 | 10 | 13 | 16))
                .all(|(_, byte)| byte.is_ascii_digit());
        if shaped {
            return Some(
                slice
                    .chars()
                    .filter(|character| character.is_ascii_digit())
                    .collect(),
            );
        }
    }
    None
}

/// One member's imported store plus the plane the requested field resolves
/// to in it.
struct MemberPlane {
    number: u32,
    values: Vec<f64>,
    ny: usize,
    nx: usize,
}

pub static SOURCE_REV_STAMP: &str =
    concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

pub(crate) fn main() -> ExitCode {
    let _ = std::hint::black_box(SOURCE_REV_STAMP);
    if let Some(result) = rw_wrfbatch::ensemble_products::try_cli(
        &std::env::args().skip(1).collect::<Vec<_>>(),
    ) {
        return match result {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("FAILED\t{message}");
                ExitCode::FAILURE
            }
        };
    }
    match parse_args() {
        Ok(Invocation::Abi) => {
            println!("{ABI_MARKER}");
            println!("{SOURCE_REV_STAMP}");
            ExitCode::SUCCESS
        }
        Ok(Invocation::Help) => {
            println!("{}", usage());
            ExitCode::SUCCESS
        }
        Ok(Invocation::ListFields) => {
            for spec in field_specs() {
                // The unit SLUG travels with the row: it reaches the
                // delivered filename, and a caller that kept its own
                // copy of it spelled one field's threshold in different
                // units from the engine that drew it.
                println!(
                    "FIELD\t{}\t{}\t{}\tdefault_threshold={}\tunit_slug={}\tdefault_thresholds={}",
                    spec.name,
                    spec.title,
                    spec.units,
                    spec.default_threshold,
                    spec.unit_slug,
                    if matches!(spec.name, "snowfall_win" | "snow10_win" | "snowkuchera_win" | "snow_depth") {
                        rustwx_calc::snow::EXCEEDANCE_MM.iter().map(|v|v.to_string()).collect::<Vec<_>>().join(",")
                    } else if let Some(list) = series_thresholds(spec.name) {
                        list.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")
                    } else { spec.default_threshold.to_string() }
                );
            }
            println!("PRODUCTS\tmean\tspread\tprob\tpmm\tpaintball\tmax");
            ExitCode::SUCCESS
        }
        Ok(Invocation::Run(args)) => match run(*args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("{message}");
                ExitCode::FAILURE
            }
        },
        Err(message) => {
            eprintln!("{message}");
            eprintln!("{}", usage());
            ExitCode::from(2)
        }
    }
}

fn run(args: Args) -> Result<(), String> {
    if args.layout_scale != 1.0 {
        rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Auto {
            class: rustwx_render::SizeClass::Standard,
            scale: args.layout_scale,
        });
    }
    let specs = field_specs();
    let spec = specs
        .iter()
        .find(|spec| spec.name == args.field)
        .ok_or_else(|| format!("unknown --field {}", args.field))?;
    let selector = field_selector(&args.field);
    let threshold = args.threshold.unwrap_or(spec.default_threshold);

    // --- import every member into its OWN store -------------------------
    //
    // One store per member, never a shared one: rw-store merges files
    // written into one run, and merging two members would average a member
    // with itself and call it an ensemble.
    let mut planes: Vec<MemberPlane> = Vec::new();
    let mut geometry: Option<(Vec<f32>, Vec<f32>, Option<rustwx_core::GridProjection>)> = None;
    let mut style: Option<rustwx_products::viewer::StoreVariableStyle> = None;
    let mut member_stores: Vec<(u32, PathBuf, String, String, u16)> = Vec::new();
    // Whether the members are one frame of a moving nest, cut to its place.
    let mut nest_frame = false;

    // The winter fields come from each member's own history (rw_wrfbatch::ptype_series), not from an import.
    let series = rw_wrfbatch::ptype_series::is_field(&args.field);
    if series {
        let index = args.frames.unwrap_or(0);
        for (number, wrfouts) in &args.members {
            let frame = wrfouts.get(index).ok_or_else(|| format!(
                "member {number}: --frames {index} out of range; it has {} frame(s)", wrfouts.len()))?;
            let member = rw_wrfbatch::ptype_series::member_field(frame, &args.field)
                .map_err(|err| format!("member {number}: {err}"))?;
            if let Some((lat, _, _)) = &geometry {
                if lat.len() != member.ny * member.nx {
                    return Err(format!("member {number}: grid is {}x{}; the first member's grid has {} point(s). \
                        An ensemble of two grids is not an ensemble", member.ny, member.nx, lat.len()));
                }
            } else {
                geometry = Some((member.lat_deg.clone(), member.lon_deg.clone(), member.projection.clone()));
                style = series_style(&args.field);
            }
            planes.push(MemberPlane {
                number: *number,
                values: member.values.iter().map(|value| f64::from(*value)).collect(),
                ny: member.ny,
                nx: member.nx,
            });
        }
    }
    let import_members: &[(u32, Vec<PathBuf>)] = if series { &[] } else { &args.members };

    // The import keeps only the planes the drawn fields read (import_scope).
    let import_scope = import_scope(&args.field);
    // Every member imports at once (each on its own worker; their frames
    // share the importer's memory budget) and is collected in member order.
    let mut tasks = Vec::with_capacity(args.members.len());
    for (number, wrfouts) in import_members {
        let store_root = args.store_root.join(format!("member_{number:03}"));
        std::fs::create_dir_all(&store_root)
            .map_err(|err| format!("create {}: {err}", store_root.display()))?;
        // The member's WHOLE series in one import: rw-store merges files
        // written into one run, and a member's own frames are exactly
        // that.  One file per call would leave the store holding whichever
        // frame went last.
        let task = spawn_process_paths(
            wrfouts.clone(),
            store_root.clone(),
            WrfProcessOptions {
                snow_since: std::env::var("GPUWM_SNOW_SINCE").ok().filter(|s| !s.trim().is_empty()),
                named_products_only: import_scope.is_some(),
                required_fields: import_scope.clone(),
                ..Default::default()
            },
        );
        tasks.push((number, store_root, task));
    }
    let mut last_context = None;
    for (number, store_root, task) in tasks {
        let import = loop {
            match task
                .rx
                .recv()
                .map_err(|err| format!("member {number}: importer exited: {err}"))?
            {
                WrfProcessMessage::Progress(_) => {}
                WrfProcessMessage::Done(result) => break result?,
            }
        };
        let manifest_path = store_root
            .join(&import.model)
            .join(&import.run)
            .join("run.json");
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&manifest_path)
                .map_err(|err| format!("read {}: {err}", manifest_path.display()))?,
        )
        .map_err(|err| format!("parse {}: {err}", manifest_path.display()))?;
        let mut slots: Vec<u16> = manifest
            .get("hours")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| format!("{} has no hours object", manifest_path.display()))?
            .keys()
            .filter_map(|key| key.parse::<u16>().ok())
            .collect();
        slots.sort_unstable();
        let index = args.frames.unwrap_or(0);
        let slot = slots.get(index).copied().ok_or_else(|| {
            format!(
                "member {number}: --frames {index} out of range; its store has {} frame(s)",
                slots.len()
            )
        })?;
        last_context = Some(import.run_context.clone());
        member_stores.push((
            *number,
            store_root,
            import.model.clone(),
            import.run.clone(),
            slot,
        ));
    }
    // The render context the last member's import set, as when the members
    // imported one after another.
    if let Some(context) = last_context {
        context.apply();
    }

    // Members are reduced cell by cell, so they are cut alike.
    let runs: Vec<&str> = member_stores.iter().map(|(_, _, _, run, _)| run.as_str()).collect();
    rusty_weather::render_all::share_boundary_rows(&runs);
    for (number, store_root, model, run_slug, slot) in &member_stores {
        // A moving nest is drawn on its place at this frame, as a single run is.
        let source = StoreFieldSource::open(store_root, model, run_slug, *slot)
            .map_err(|err| err.to_string())
            .and_then(StoreFieldSource::following_the_nest)
            .map_err(|err| format!("member {number}: open store: {err}"))?;
        nest_frame |= source.follows_moving_nest();
        let Some(variable) = field_variable(&args.field).map(str::to_string)
            .or_else(|| selector.as_ref().and_then(|s| source.resolve(s).map(str::to_string))) else {
            return Err(format!(
                "member {number}: no stored variable carries {}; the field \
                 '{}' is not in this member's wrfout",
                selector.as_ref().map(|s| s.key()).unwrap_or_else(|| args.field.clone()),
                args.field
            ));
        };
        let (field_grid, field_values) = match &selector {
            Some(selector) => source.fetch(selector)
                .map(|field| (field.grid, field.values)).map_err(|err| err.to_string()),
            None => source.generic_grid(&variable)
                .map(|field| (field.grid, field.values)).map_err(|err| err.to_string()),
        }.map_err(|err| format!("member {number}: read {variable}: {err}"))?;
        let (ny, nx) = (field_grid.shape.ny, field_grid.shape.nx);
        if geometry.is_none() {
            geometry = Some((
                field_grid.lat_deg.to_vec(),
                field_grid.lon_deg.to_vec(),
                source.projection().cloned(),
            ));
            let meta = source
                .surface_variable(&variable)
                .ok_or_else(|| format!("member {number}: {variable} vanished from the store"))?
                .clone();
            let model_id: rustwx_core::ModelId = model
                .parse()
                .map_err(|err| format!("store model slug {model:?}: {err}"))?;
            style = rustwx_products::viewer::operational_style_for_store_variable(
                &variable,
                &meta.selector,
                &meta.units,
                model_id,
            )
            .or_else(|| {
                rustwx_products::viewer::curated_style_for_store_variable(
                    &variable,
                    &meta.selector,
                    &meta.units,
                    model_id,
                )
            });
        }
        let expected = geometry.as_ref().map(|(lat, _, _)| lat.len()).unwrap_or(0);
        if ny * nx != expected {
            return Err(format!(
                "member {number}: grid is {ny}x{nx} ({} point(s)); the first \
                 member's grid has {expected}. An ensemble of two grids is \
                 not an ensemble",
                ny * nx,
                ));
        }
        planes.push(MemberPlane {
            number: *number,
            values: field_values.iter().map(|value| f64::from(*value)).collect(),
            ny,
            nx,
        });
    }

    let (lat_deg, lon_deg, projection) =
        geometry.ok_or("no member produced a grid; nothing to render")?;
    // Units by place, as a single run's maps of this grid are drawn. One program draws one grid.
    rustwx_products::plot_design::draw_every_map_in(
        rustwx_products::plot_design::UnitSystem::for_points(&lat_deg, &lon_deg));
    let ny = planes[0].ny;
    let nx = planes[0].nx;
    let stack = MemberStack::new(
        ny,
        nx,
        planes
            .iter()
            .map(|plane| (plane.number, plane.values.clone()))
            .collect(),
    )
    .map_err(|err| err.to_string())?;

    let coverage = missingness_report(&stack, args.nan_policy).map_err(|err| err.to_string())?;
    println!(
        "MEMBERS n={} numbers={:?} grid={ny}x{nx}",
        stack.len(),
        stack.numbers()
    );
    println!(
        "COVERAGE nonfinite={} min_finite_members={} fully_missing_points={} partly_missing_points={} coverage={:.4}",
        coverage.nonfinite_values,
        coverage.min_finite_members,
        coverage.fully_missing_points,
        coverage.partly_missing_points,
        coverage.coverage
    );

    // Neighbourhood radius in CELLS, from the request in kilometres and
    // the grid's own spacing.  A radius given in cells would mean a
    // different distance on every nest.
    //
    // The radius also reaches the FILENAME (`radius_token`): the CLI takes
    // a list of radii and drives this binary once per radius, so a slug
    // that omitted it made `--neighborhood-km 0,9,27` write one file three
    // times and report three panels.
    // A grid whose cells are not square has no such radius, and the chance is refused by name: a global
    // latitude-longitude grid drew "within 40 km" over 9,167 km at the equator, or over no circle at all.
    let radius_cells = if args.neighborhood_km > 0.0 {
        grid_spacing_km(&lat_deg, &lon_deg, ny, nx).map(|dx_km| args.neighborhood_km / dx_km)
    } else {
        Ok(0.0)
    };

    let domain_token = format!("ens{:02}", stack.len());
    let valid_day = "ensemble".to_string();
    // The valid time as the ensemble's other maps write it ("Valid Mon 14 Dec 2026 00Z"), from the members' frame name.
    let valid_line = args.members.first()
        .and_then(|(_, frames)| frames.get(args.frames.unwrap_or(0)))
        .and_then(|frame| frame_valid_stamp(frame))
        .map(|stamp| format!("Valid {}", rw_wrfbatch::ensemble_products::valid_text(&stamp)));
    let mut rendered = 0usize;
    let mut failed = 0usize;

    let mut jobs: Vec<(String, f64)> = Vec::new();
    for product in &args.products {
        // A type flag (0/1): its chance is the probability map (>= 0.5) and its paintball; its mean is that map
        // again and its spread, max and matched mean say nothing more (the ArWen route draws the same set).
        if spec.name.starts_with("ptype_") && !matches!(product.as_str(), "prob" | "paintball") {
            continue;
        }
        jobs.push((product.clone(), threshold));
        if product == "prob" {
            if matches!(spec.name,"visibility"|"fog_prob") && args.threshold.is_none() && args.thresholds.is_empty() {
                jobs.push((product.clone(),400.0));
            }
            let defaults: Vec<f64> = if args.threshold.is_none() && args.thresholds.is_empty()
                && matches!(args.field.as_str(), "snowfall_win" | "snow10_win" | "snowkuchera_win" | "snow_depth") {
                rustwx_calc::snow::EXCEEDANCE_MM[1..].to_vec()
            } else if let (None, true, Some(list)) = (args.threshold, args.thresholds.is_empty(), series_thresholds(&args.field)) {
                list[1..].to_vec()
            } else { args.thresholds.clone() };
            for extra in defaults { jobs.push((product.clone(), extra)); }
        }
    }
    for (product, threshold) in &jobs {
        let (product, threshold) = (product, *threshold);
        let outcome = render_product(
            product,
            &args,
            spec,
            &stack,
            &coverage,
            threshold,
            &radius_cells,
            &lat_deg,
            &lon_deg,
            projection.as_ref(),
            style.as_ref(),
            &domain_token,
            &valid_day,
            valid_line.as_deref(),
            nest_frame,
        );
        match outcome {
            Ok(Some(path)) => {
                rendered += 1;
                println!("RENDERED {product} {}", path.display());
            }
            Ok(None) => println!("SKIPPED {product} not requested for this field"),
            Err(message) => {
                failed += 1;
                eprintln!("FAILED {product} {message}");
            }
        }
    }
    println!("FINISHED rendered={rendered} failed={failed}");
    if rendered == 0 || failed > 0 {
        return Err(format!(
            "ensemble batch incomplete: rendered={rendered} failed={failed}"
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_product(
    product: &str,
    args: &Args,
    spec: &FieldSpec,
    stack: &MemberStack,
    coverage: &rustwx_ensemble::MissingnessReport,
    threshold: f64,
    radius_cells: &Result<f64, String>,
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&rustwx_core::GridProjection>,
    style: Option<&rustwx_products::viewer::StoreVariableStyle>,
    domain_token: &str,
    valid_day: &str,
    valid: Option<&str>,
    nest_frame: bool,
) -> Result<Option<PathBuf>, String> {
    let members = stack.len();
    // A winter amount (snowfall, snow depth, liquid by type) is drawn as the single run draws the same quantity: its
    // colour classes, flat fill, class-break bar and inches (rw_wrfbatch::ensemble_products::winter_amount_presentation;
    // amount check, 23 Nov 2026: a stepped bar painted the snowfall means one class high).
    let amount = rw_wrfbatch::ensemble_products::winter_amount_presentation(&spec.name)
        .filter(|_| matches!(product, "mean" | "max" | "spread" | "pmm"));
    let amount_style = match (&amount, style) {
        (Some(a), Some(s)) => Some(rustwx_products::viewer::StoreVariableStyle {
            scale: a.scale.clone(), convert: a.convert, display_units: a.display_units.clone(),
            legend_mode: a.legend.mode, ..s.clone() }),
        _ => None,
    };
    // The limit in the units of the field's own maps, whatever the product.
    let limit = threshold_label(spec, threshold, style);
    let style = amount_style.as_ref().or(style);
    // The bar of a map of the field's values: the single run's for the field. A chance and a spread have one flat
    // colour a class, a paintball its member key (see `paintball_member_key`).
    let value_bar = if style.is_none() && spec.units == "1" { scales::FLAT_STEPS } else { value_legend(style) };
    let below = matches!(spec.name, "visibility" | "fog_prob");
    // What a map with nothing on it says, and the areas under a paintball's lines.
    let mut empty_note: Option<String> = None;
    let mut areas: Option<Vec<Color>> = None;
    let mut cbar_tick_step: Option<f64> = None;

    // The subtitle row has three slots and the renderer centres the middle
    // one on the PANEL, not in the gap between the other two -- so a long
    // centre string is drawn over both of them.  Everything long therefore
    // rides in the LEFT slot (which has the row's width budget and its own
    // ellipsis) and the centre stays empty.  The right slot is the
    // provenance stamp and is never competed with.
    let (values, title, units, scale, subtitle_left, contours, slug, legend) = match product {
        "mean" => {
            let mean = ensemble_mean(&counted(spec.name, stack), args.nan_policy).map_err(|e| e.to_string())?;
            let (values, scale, units) = field_panel(&mean, style, spec, threshold);
            (
                values,
                format!("Ensemble mean {}", spec.title),
                units,
                scale,
                subtitle_line(coverage, members, valid),
                Vec::new(),
                format!("ens_mean_{}", spec.name),
                value_bar,
            )
        }
        "max" => {
            // The member maximum on the field's own ladder: the strongest
            // value any member reached, under the mean's NaN policy and
            // with the mean's coverage stamp.
            let max = ensemble_max(stack, args.nan_policy).map_err(|e| e.to_string())?;
            let (values, scale, units) = field_panel(&max, style, spec, threshold);
            (
                values,
                max_title(spec.title),
                units,
                scale,
                subtitle_line(coverage, members, valid),
                Vec::new(),
                format!("ens_max_{}", spec.name),
                value_bar,
            )
        }
        "spread" => {
            let spread = ensemble_spread(&counted(spec.name, stack), 1, args.nan_policy).map_err(|e| e.to_string())?;
            // A spread of an amount is an amount: the amount's classes and inches (the winter amounts, and the rain
            // since the start on the total precipitation's classes). Every other spread in its mean map's units on classes
            // of a fixed top per field (ensemble_look::spread_look), never one fitted to the frame. THE BREAKAGE THIS
            // PREVENTS (WOOF, 14 Dec 2026): the ramp ran to each frame's largest spread, so one spread read in other
            // colours frame to frame and run to run.
            let (values, units, scale, bar) = match (&amount, style) {
                (Some(a), _) => (spread.iter().map(|v| a.convert.apply(*v as f32)).collect(), a.display_units.clone(), a.scale.clone(), value_bar),
                (None, Some(s)) if spec.name == "precip" => (spread.iter().map(|v| s.convert.apply(*v as f32)).collect(), s.display_units.clone(), s.scale.clone(), value_bar),
                _ => {
                    let look = spread_look(spec.name, spec.units, style);
                    cbar_tick_step = Some(look.tick);
                    (spread.iter().map(|v| *v as f32 * look.factor).collect::<Vec<f32>>(), look.units, look.scale, scales::FLAT_STEPS)
                }
            };
            (
                values,
                format!("Ensemble spread {}", spec.title),
                units,
                scale,
                subtitle_line(coverage, members, valid),
                Vec::new(),
                format!("ens_spread_{}", spec.name),
                bar,
            )
        }
        "prob" => {
            let radius_cells = radius_cells.clone()?;
            // The members are 32-bit numbers, and so is the limit they stand on (a member at 303.15 K is at the limit).
            let stands_on = f64::from(threshold as f32);
            let probability = if below {
                rustwx_ensemble::below_threshold_probability(stack,stands_on,radius_cells,args.nan_policy)
            } else {exceedance_probability(stack,stands_on,radius_cells,args.nan_policy)}
                .map_err(|e|e.to_string())?;
            let neighborhood = if radius_cells > 0.0 {
                format!(" within {:.0} km", args.neighborhood_km)
            } else {
                String::new()
            };
            // In percent: 0.7 and 0.9 in the renderer's 32 bits lie a hair under their class's edge, 70 and 90 on it.
            let chances = to_f32(&probability);
            empty_note = rw_wrfbatch::ensemble_products::zero_probability_note(
                &chances, members, spec.title, if below { "<" } else { ">=" },
                // A yes/no kind of precipitation has no amount a reader knows: "snow at the valid time >= 0.5".
                if spec.name.starts_with("ptype_") { "" } else { &limit }, "");
            cbar_tick_step = Some(10.0);
            (
                chances.iter().map(|chance| chance * 100.0).collect(),
                if spec.units == "1" && spec.name.starts_with("ptype_") {
                    format!("Chance of {}{neighborhood}", spec.title)
                } else {
                    format!(
                        "Chance of {} {} {}{neighborhood}",
                        spec.title, if below {"<"} else {">="}, limit
                    )
                },
                "%".to_string(),
                scales::probability_percent_scale(),
                subtitle_line(coverage, members, valid),
                Vec::new(),
                format!(
                    "ens_prob_{}_p{}{}{}{}",
                    spec.name, if below {"lt"} else {""},
                    format!("{threshold}").replace(['.', '-'], "_"),
                    spec.unit_slug,
                    radius_token(radius_cells, args.neighborhood_km)
                ),
                scales::FLAT_STEPS,
            )
        }
        "pmm" => {
            let stack = counted(spec.name, stack);
            let pmm = probability_matched_mean(&stack, args.nan_policy, args.tie_rule)
                .map_err(|e| e.to_string())?;
            let ties = pmm_tie_report(&stack, args.nan_policy).map_err(|e| e.to_string())?;
            println!(
                "TIES tied_points={} largest_group={} tied_fraction={:.4} rule={}",
                ties.tied_points,
                ties.largest_tie_group,
                ties.tied_fraction,
                args.tie_rule.as_str()
            );
            let (values, scale, units) = field_panel(&pmm, style, spec, threshold);
            (
                values,
                format!(
                    "Probability-matched mean {}",
                    spec.title
                ),
                units,
                scale,
                subtitle_line(coverage, members, valid),
                Vec::new(),
                format!("ens_pmm_{}", spec.name),
                value_bar,
            )
        }
        "paintball" => {
            // Not a plane: each member's area, filled thinly, and N contour
            // layers, one per member, one level, colour keyed to the member
            // NUMBER.  A blank fill underneath so the map, basemap and
            // chrome are the panel's own.
            let grids: Vec<&[f64]> = stack.members().map(|(_, grid)| &grid[..]).collect();
            let colors: Vec<Color> = stack.numbers().iter().map(|number| parse_color(member_color(*number))).collect();
            // The same members the chance counts: at the limit counts, in the members' 32-bit numbers.
            let stands_on = f64::from(threshold as f32);
            let holds = |member: usize, cell: usize| {
                let value = grids[member][cell];
                value.is_finite().then_some(if below { value < stands_on } else { value >= stands_on })
            };
            let (filled, reach) = paintball_areas(stack.ny(), stack.nx(), &colors, holds);
            let words = if spec.name.starts_with("ptype_") { spec.title.to_string() }
                else { format!("{} {} {limit}", spec.title, if below { "<" } else { ">=" }) };
            empty_note = reach.note(members, &words);
            areas = (reach == Reach::Somewhere).then_some(filled);
            let mut contours = Vec::with_capacity(members);
            for (number, grid) in stack.members().filter(|_| reach == Reach::Somewhere) {
                contours.push(ContourLayer {
                    data: grid
                        .iter()
                        .map(|value| if value.is_finite() { *value as f32 } else { f32::NAN })
                        .collect(),
                    levels: vec![threshold],
                    color: parse_color(member_color(number)),
                    width: 2,
                    labels: false,
                    show_extrema: false,
                    pattern: Default::default(),
                    major_every: None,
                    major_width: None, rules: None,
                });
            }
            let roster = stack
                .numbers()
                .iter()
                .map(|number| format!("{number}={}", member_color(*number)))
                .collect::<Vec<_>>()
                .join(" ");
            println!("PAINTBALL_LEGEND\t{roster}");
            (
                vec![f32::NAN; stack.points()],
                // A type flag reads plainly (winter products check r3, defect 7: "Paintball snow at the valid time > 0.5").
                if spec.name.starts_with("ptype_") {
                    format!("Paintball: {} (each member where it shows)", spec.title)
                } else {
                    format!(
                        "Paintball {} {} {}",
                        spec.title, if below { "<" } else { ">=" }, limit
                    )
                },
                // Beside the numbers it speaks of; in the line under the title it made a 640 px picture taller than
                // the others of its set.
                if members > 1 && reach == Reach::Somewhere { "member (line colour), higher numbers on top" }
                    else { "member (line colour)" }.to_string(),
                // The member key is drawn ON the picture as the colour bar:
                // one labelled band per member number in that member's
                // contour colour.  Breakage this fixes (hex production
                // check 2026-10-24): the key went to stdout only, so the
                // published map had coloured contours and no way to read
                // which member drew which.  The roster also stays on stdout
                // (PAINTBALL_LEGEND) for the Python half.
                paintball_member_key(stack.numbers()),
                paintball_line(coverage, members, valid),
                contours,
                format!("ens_paintball_{}", spec.name),
                // The fill is all-NaN; the bar is the category member key,
                // not a value scale.
                LegendControls { density: LevelDensity::default(), mode: LegendMode::Categories },
            )
        }
        other => return Err(format!("unknown product {other}")),
    };

    // A moving nest's frame says the area it shows, as the single run's does;
    // first, so the row's ellipsis never cuts it.
    let subtitle_left = if nest_frame {
        format!("{} | {subtitle_left}", rusty_weather::batch_render::NEST_FRAME_AREA)
    } else {
        subtitle_left
    };
    // The source alone, as on every other map: the header read "source: Init GEFS 2026-12-13 18Z x5 | EXPERIMENTAL --
    // uncalibrated ensemble", jargon on every map a customer saw (WOOF R6.18 staging, 14 Dec 2026).
    let subtitle_right = format!("source: {}", args.source_label);
    // A whole globe on the single run's globe canvas (rw_wrfbatch::ensemble_products::ensemble_canvas).
    let (width, height) = rw_wrfbatch::ensemble_products::ensemble_canvas(args.width, args.height, lat_deg, lon_deg);
    let scaled = |pixels: u32| (f64::from(pixels) * args.layout_scale).round() as u32;
    let (width, height) = (scaled(width), scaled(height));
    let out_path = layout_path(
        &args.out_dir,
        domain_token,
        &slug,
        valid_day,
        &format!("arwen_{}_{}", safe_component(&slug, "product"), members),
    );
    // The two units of this map, for a theme's colour steps.
    rustwx_products::plot_design::name_unit_pair(&slug, rustwx_products::plot_design::unit_pair_drawn(|| {
        rw_wrfbatch::ensemble_products::winter_amount_presentation(&spec.name).map(|amount| amount.display_units)
            .or_else(|| series_style(&spec.name).map(|style| style.display_units))
            .or_else(|| {
                let selector = serde_json::to_value(field_selector(&spec.name)?).ok()?;
                rustwx_products::viewer::operational_style_for_store_variable(
                    &spec.name, &selector, &spec.units, rustwx_core::ModelId::WrfGdex).map(|style| style.display_units)
            })
    }));
    let panel = PanelRequest {
        lat_deg,
        lon_deg,
        projection,
        ny: stack.ny(),
        nx: stack.nx(),
        values,
        product_slug: slug.clone(),
        title,
        // The bar's unit as the title spells it ("°F", not "degF").
        display_units: rustwx_render::chrome_plan::fixed_display_units(&units),
        scale,
        cbar_tick_step,
        legend,
        render_density: RenderDensity::default(),
        subtitle_left,
        subtitle_center: None,
        subtitle_right,
        width,
        height,
        contours,
        colorbar: true,
        overlays: args.overlays.as_ref(),
        annotations: args.annotations.as_ref(),
        out_path,
    };
    let path = match product {
        "prob" => render_panel_chance(panel, empty_note)?.0,
        "paintball" => render_panel_keyed(panel, Vec::new(), areas, empty_note)?.0,
        _ => {
            let note = quiet_note(&panel.scale, &panel.values, &panel.display_units);
            render_panel_values(panel, note)?.0
        }
    };
    Ok(Some(path))
}

/// The paintball member key as a category colour scale: one band per member
/// number from the lowest to the highest in the stack, centred on the number
/// (so the category bar labels each band with its member number), filled with
/// that member's contour colour.  A number missing from the stack (a member
/// that was not accepted) keeps its band, transparent, so every label still
/// sits on its own member's colour.
fn paintball_member_key(numbers: &[u32]) -> ColorScale {
    let lo = numbers.iter().copied().min().unwrap_or(0);
    let hi = numbers.iter().copied().max().unwrap_or(0);
    let levels = (lo..=hi + 1).map(|code| f64::from(code) - 0.5).collect();
    let colors = (lo..=hi)
        .map(|code| {
            if numbers.contains(&code) {
                parse_color(member_color(code))
            } else {
                Color::TRANSPARENT
            }
        })
        .collect();
    ColorScale::Discrete(DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Neither,
        mask_below: None,
    })
}

/// The members as the mean, the spread and the matched mean of a field count them (`MemberStack::counted_from`): the
/// table of the maps the ensemble run draws itself, ensemble_reduce.rs `counted_from`. The largest member, chances and
/// paintballs keep the members' own values.
fn counted<'a>(field: &str, stack: &'a MemberStack) -> Cow<'a, MemberStack> {
    if field == "refl" { Cow::Owned(stack.counted_from(0.0)) } else { Cow::Borrowed(stack) }
}

/// The title of the largest value any member has: "Ensemble max 2 m temperature", and "Ensemble max 2-5 km updraft
/// helicity since the last output" for a field whose own words begin with it.
fn max_title(words: &str) -> String {
    format!("Ensemble max {}", words.strip_prefix("max ").unwrap_or(words))
}

/// The left subtitle: the members, and how many cells are empty because some of them have no value there.
///
/// Cells no member has (outside a region that does not fill the picture) are not counted: nothing is lost there.
/// THE BREAKAGE THIS PREVENTS (21 Aug 2026, a regional ensemble): every one of its maps read "fewer in places".
fn subtitle_line(coverage: &rustwx_ensemble::MissingnessReport, members: usize, valid: Option<&str>) -> String {
    let roster = match coverage.partly_missing_points {
        0 => format!("{members} members"),
        1 => format!("{members} members, 1 cell empty where some have no value"),
        cells => format!("{members} members, {cells} cells empty where some have no value"),
    };
    with_valid_time(roster, valid)
}

/// The left subtitle of a paintball map, which draws each member wherever it has a value.
fn paintball_line(coverage: &rustwx_ensemble::MissingnessReport, members: usize, valid: Option<&str>) -> String {
    with_valid_time(if coverage.partly_missing_points == 0 { format!("{members} members") } else {
        format!("{members} members, fewer in places")
    }, valid)
}

fn with_valid_time(roster: String, valid: Option<&str>) -> String {
    match valid {
        Some(valid) => format!("{roster} | {valid}"),
        None => roster,
    }
}

/// The valid time of the members' frame, from its file name ("wrfout_d01_2026-12-14_00:00:00",
/// "history.2026-12-14_00.00.00.nc"): "2026-12-14_00:00:00", or None when the name carries none.
fn frame_valid_stamp(frame: &std::path::Path) -> Option<String> {
    let name = frame.file_name()?.to_str()?;
    let bytes = name.as_bytes();
    (0..bytes.len().saturating_sub(18)).find_map(|i| {
        let s = &bytes[i..i + 19];
        let digits = |r: std::ops::Range<usize>| s[r].iter().all(u8::is_ascii_digit);
        let shaped = digits(0..4) && s[4] == b'-' && digits(5..7) && s[7] == b'-' && digits(8..10)
            && matches!(s[10], b'_' | b'T') && digits(11..13) && matches!(s[13], b':' | b'_' | b'.')
            && digits(14..16) && matches!(s[16], b':' | b'_' | b'.') && digits(17..19);
        shaped.then(|| format!("{}_{}:{}:{}", &name[i..i + 10], &name[i + 11..i + 13], &name[i + 14..i + 16], &name[i + 17..i + 19]))
    })
}

/// A limit in the units the field's own maps are drawn in ([`limit_words`]): a chance of a gust reads in knots beside a
/// mean gust in knots. `style` is the single run's style of the field.
fn threshold_label(spec: &FieldSpec, threshold: f64, style: Option<&rustwx_products::viewer::StoreVariableStyle>) -> String {
    let amount = rw_wrfbatch::ensemble_products::winter_amount_presentation(spec.name);
    let shown = amount.as_ref().map(|amount| (amount.convert, amount.display_units.as_str()))
        .or_else(|| style.map(|style| (style.convert, style.display_units.as_str())));
    let (number, units) = limit_words(threshold, spec.units, shown);
    if spec.units == "1" { number } else { format!("{number} {units}") }
}

fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|value| *value as f32).collect()
}

/// A panel that shows the field itself (mean, PMM, max): its values, colour
/// scale and units.
///
/// The field's operational ladder is calibrated in the units its own
/// product is drawn in (2 m temperature in degF, precipitation in inches,
/// 10 m wind in knots) while a member store holds the field in stored
/// units (K, mm, m/s), so the values go through the style's own
/// conversion before they meet that ladder, as the deterministic
/// picture's values do.  Without it a 300 K mean was drawn as 300 degF.
fn field_panel(
    values: &[f64],
    style: Option<&rustwx_products::viewer::StoreVariableStyle>,
    spec: &FieldSpec,
    threshold: f64,
) -> (Vec<f32>, rustwx_render::ColorScale, String) {
    match style {
        Some(style) => (
            values
                .iter()
                .map(|value| style.convert.apply(*value as f32))
                .collect(),
            style.scale.clone(),
            style.display_units.clone(),
        ),
        // No operational ladder resolved: say so rather than inventing
        // one.  A generic ramp under a reflectivity title would be read
        // as the NWS table by anyone who has seen the deterministic panel.
        None if spec.units == "1" && spec.name.starts_with("ptype_") => (
            to_f32(values),
            scales::probability_scale(),
            "fraction".to_string(),
        ),
        None => (
            to_f32(values),
            scales::spread_scale(threshold * 2.0),
            spec.units.to_string(),
        ),
    }
}


/// The filename token for a neighbourhood radius: `9` -> `_r9km`.
///
/// Empty when no neighbourhood was applied, which is the same statement
/// `gpuwm.da.enprod.radius_slug` makes and for the same reason: an
/// `r0km` on a point probability claims a neighbourhood of zero radius
/// was applied, which is true and useless.  The spelling is that
/// function's, so the two engines' filenames read as one grammar.
///
/// `radius_cells` rather than the kilometres decides, because that is
/// what the reduction actually used: a radius smaller than a cell is a
/// point probability whatever the request said.
fn radius_token(radius_cells: f64, neighborhood_km: f64) -> String {
    if radius_cells <= 0.0 {
        return String::new();
    }
    // `{}` on f64 is Rust's shortest round-trip form, so 9.0 prints as
    // `9` and 7.5 as `7.5`; the two substitutions are the Python
    // function's, so `.` cannot be misread as an extension and a leading
    // `-` cannot be misread as the next token.
    let number = format!("{neighborhood_km}").replace('-', "m").replace('.', "p");
    format!("_r{number}km")
}

/// The grid's cell size in kilometres, from its own coordinates: the middle
/// value of the ground distances between neighbours, or why it has none.
///
/// The rule of the maps the ensemble run draws itself
/// (`gpuwm.ensemble.pool.lattice_spacing_m`), to the word: a circle is
/// counted in cells of one size, so a grid whose two sizes differ by more
/// than 5 percent is refused by name.
fn grid_spacing_km(lat_deg: &[f32], lon_deg: &[f32], ny: usize, nx: usize) -> Result<f64, String> {
    if ny < 2 || nx < 2 || lat_deg.len() != ny * nx || lon_deg.len() != ny * nx {
        return Err("neighbourhood probabilities need a lattice of at least 2 x 2 points".into());
    }
    let place = |cell: usize| (f64::from(lat_deg[cell]).to_radians(), f64::from(lon_deg[cell]).to_radians());
    let middle = |step: usize, cells: Vec<usize>| {
        let mut metres: Vec<f64> = cells.into_iter().map(|cell| {
            let ((lat, lon), (lat2, lon2)) = (place(cell), place(cell + step));
            let half = ((lat2 - lat) / 2.0).sin().powi(2) + lat.cos() * lat2.cos() * ((lon2 - lon) / 2.0).sin().powi(2);
            2.0 * 6_370_000.0 * half.sqrt().asin()
        }).collect();
        metres.sort_unstable_by(f64::total_cmp);
        (metres[(metres.len() - 1) / 2] + metres[metres.len() / 2]) / 2.0
    };
    let south_north = middle(nx, (0..(ny - 1) * nx).collect());
    let west_east = middle(1, (0..ny * nx).filter(|cell| cell % nx + 1 < nx).collect());
    if !((south_north - west_east).abs() <= 0.05 * south_north.max(west_east)) {
        return Err(format!("neighbourhood probabilities count cells of one grid spacing; this lattice's are \
            {south_north:.0} m south to north and {west_east:.0} m west to east"));
    }
    Ok((south_north + west_east) / 2000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Outside the United States a chance is titled in the unit its map is drawn in.
    #[test]
    fn a_metric_chance_is_titled_in_centimetres_and_millimetres() {
        use rustwx_products::plot_design::{UnitSystem, enter_unit_system};
        let spec = |name: &str| field_specs().into_iter().find(|f| f.name == name).unwrap();
        assert_eq!(threshold_label(&spec("snow_10to1_total"), 152.4, None), "6 in");
        // A limit reads in the units of its field's own maps, here and elsewhere.
        let styled = |name: &str| {
            let spec = spec(name);
            let selector = serde_json::to_value(field_selector(spec.name).unwrap()).unwrap();
            let style = rustwx_products::viewer::operational_style_for_store_variable(
                spec.name, &selector, spec.units, rustwx_core::ModelId::WrfGdex);
            (spec, style)
        };
        let label = |name: &str, limit: f64| { let (spec, style) = styled(name); threshold_label(&spec, limit, style.as_ref()) };
        assert_eq!(label("t2", 303.15), "86 °F");
        assert_eq!(label("wspd10", 15.0), "29.2 kt (15 m/s)");
        assert_eq!(label("precip", 25.4), "1 in");
        let _metric = enter_unit_system(UnitSystem::Metric);
        assert_eq!(threshold_label(&spec("snow_10to1_total"), 152.4, None), "15.24 cm");
        assert_eq!(threshold_label(&spec("snow_liquid_total"), 6.35, None), "6.35 mm");
        assert_eq!(label("t2", 303.15), "30 °C");
        assert_eq!(label("wspd10", 15.0), "29.2 kt (15 m/s)");
    }

    /// The circle's cell is the ensemble run's own (gpuwm.ensemble.pool.lattice_spacing_m), and both refuse in one sentence.
    /// THE BREAKAGE THIS PREVENTS (23 Dec 2026): the first two cells of the southernmost row gave it, so on a global grid
    /// whose first row lies at 89.75 S a circle of 40 km reached 9,167 km at the equator.
    #[test]
    fn the_circles_cell_is_the_middle_of_the_whole_grid_or_a_refusal() {
        let grid = |ny: usize, nx: usize, place: &dyn Fn(f32, f32) -> (f32, f32)| -> (Vec<f32>, Vec<f32>) {
            (0..ny * nx).map(|c| place((c / nx) as f32, (c % nx) as f32)).unzip()
        };
        // 3 km cells at 36 N, the southernmost row pulled together to a third.
        let (lat, mut lon) = grid(31, 41, &|y, x| (35.6 + 0.02698 * y, -98.0 + 0.0333 * x));
        let whole = grid_spacing_km(&lat, &lon, 31, 41).unwrap();
        assert!((whole - 3.0).abs() < 0.01, "{whole}");
        for x in 0..41 {
            lon[x] = -98.0 + 0.0111 * x as f32;
        }
        assert!((grid_spacing_km(&lat, &lon, 31, 41).unwrap() - whole).abs() < 0.002);
        let (lat, lon) = grid(360, 720, &|y, x| (-89.75 + 0.5 * y, -180.0 + 0.5 * x));
        let refusal = grid_spacing_km(&lat, &lon, 360, 720).unwrap_err();
        assert!(refusal.starts_with("neighbourhood probabilities count cells of one grid spacing; this lattice's are 55589 m"),
                "{refusal}");
    }

    /// "Fewer in places" stood on every map of a region that does not fill its picture, where no member has a value.
    #[test]
    fn a_map_counts_the_cells_a_member_leaves_empty_and_no_others() {
        let nan = f64::NAN;
        let line = |members: Vec<(u32, Vec<f64>)>| {
            let stack = MemberStack::new(1, 3, members).unwrap();
            let coverage = missingness_report(&stack, NanPolicy::Mask).unwrap();
            (subtitle_line(&coverage, 2, Some("Valid now")), paintball_line(&coverage, 2, None))
        };
        assert_eq!(line(vec![(1, vec![1.0, 2.0, nan]), (2, vec![1.0, 2.0, nan])]),
                   ("2 members | Valid now".to_string(), "2 members".to_string()));
        assert_eq!(line(vec![(1, vec![1.0, nan, nan]), (2, vec![1.0, 2.0, nan])]),
                   ("2 members, 1 cell empty where some have no value | Valid now".to_string(),
                    "2 members, fewer in places".to_string()));
    }

    #[test]
    fn echo_counts_from_zero_and_no_other_field_does() {
        let stack = MemberStack::new(1, 1, vec![(1, vec![0.0]), (2, vec![-35.0])]).unwrap();
        assert_eq!(ensemble_mean(&counted("refl", &stack), NanPolicy::Mask).unwrap(), [0.0]);
        for field in ["t2", "precip", "uh"] {
            assert_eq!(ensemble_mean(&counted(field, &stack), NanPolicy::Mask).unwrap(), [-17.5], "{field}");
        }
    }

    #[test]
    fn the_warm_limit_is_thirty_degrees_as_in_the_runs_own_maps() {
        let spec = field_specs().into_iter().find(|f| f.name == "t2").unwrap();
        assert_eq!(spec.default_threshold, 303.15);
        // A member that stands on it, in the members' 32-bit numbers, is at the limit.
        let stack = MemberStack::new(1, 1, vec![(1, vec![f64::from(303.15f32)])]).unwrap();
        assert_eq!(exceedance_probability(&stack, f64::from(303.15f64 as f32), 0.0, NanPolicy::Mask).unwrap(), [1.0]);
    }

    #[test]
    fn enprod_maps_read_their_members_and_valid_time_and_keep_fixed_spread_tops() {
        use std::path::Path;
        // The valid time comes from the members' frame name, in the words the ensemble's other maps use.
        assert_eq!(frame_valid_stamp(Path::new("/r/t000/member_001/wrfout_d01_2026-12-14_00:00:00")).as_deref(),
                   Some("2026-12-14_00:00:00"));
        assert_eq!(frame_valid_stamp(Path::new("history.2026-12-14_06.00.00.nc")).as_deref(), Some("2026-12-14_06:00:00"));
        assert_eq!(frame_valid_stamp(Path::new("wrfout_d01_2026-12-14_00_00_00")).as_deref(), Some("2026-12-14_00:00:00"));
        assert_eq!(frame_valid_stamp(Path::new("member_001")), None);
        assert_eq!(format!("Valid {}", rw_wrfbatch::ensemble_products::valid_text("2026-12-14_00:00:00")),
                   "Valid Mon 14 Dec 2026 00Z");
        // Every spread keeps one top per field, whatever the frame's spread.
        let top = |field: &str, units: &str| {
            let ColorScale::Discrete(ladder) = spread_look(field, units, None).scale else { panic!("a ladder") };
            *ladder.levels.last().unwrap()
        };
        assert_eq!((top("t2", "K"), top("wspd10", "m s-1"), top("refl", "dBZ")), (3.0, 10.0, 30.0));
        assert_eq!((top("uh", "m2 s-2"), top("uh01", "m2 s-2"), top("fog_prob", "1")), (150.0, 75.0, 1.0));
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            // Parallel tests read one clock tick on the 2.8.6 windows-2025 runner and collided on this name; the counter keeps each call distinct.
            static NEXT_SCRATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "rw-ensbatch-test-{tag}-{}-{:?}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
                NEXT_SCRATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            ));
            std::fs::create_dir_all(&path).expect("scratch dir");
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_member(root: &Path, member_dir: &str, names: &[&str]) {
        let dir = root.join(member_dir);
        std::fs::create_dir_all(&dir).expect("member dir");
        for name in names {
            std::fs::write(dir.join(name), b"not a real netcdf").expect("wrfout stub");
        }
    }

    fn write_manifest(root: &Path, records: &str) -> PathBuf {
        let path = root.join("ensemble-manifest.json");
        std::fs::write(
            &path,
            format!("{{\"schema\":\"gpuwm-ensemble-manifest.v1\",\"members\":[{records}]}}"),
        )
        .expect("manifest");
        path
    }

    fn accepted() -> Vec<String> {
        DEFAULT_ACCEPT_STATUS.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn winter_fields_have_the_arwen_routes_names_thresholds_and_colours() {
        let names: Vec<_> = field_specs().iter().map(|s| s.name).collect();
        // snow_sleet_liquid_total is the single run's 10:1 window counter (snowfall.rs typed_counter), not an ensemble
        // field: the typed-liquids merge (62b4e5e3) added it to FIELDS and this test failed since.
        for (field, units) in rw_wrfbatch::ptype_series::FIELDS.iter().filter(|(f, _)| *f != "snow_sleet_liquid_total") {
            let spec = field_specs().into_iter().find(|s| s.name == *field)
                .unwrap_or_else(|| panic!("{field} missing from rw_ensbatch's vocabulary ({names:?})"));
            assert_eq!(spec.units, *units, "{field}");
            let list = series_thresholds(field).unwrap();
            assert_eq!(list[0], spec.default_threshold, "{field}: the default is the first threshold");
            if *units == "mm" {
                assert!(series_style(field).is_some_and(|s| s.display_units == "in"), "{field} draws in inches");
            }
        }
        assert_eq!(series_thresholds("snow_10to1_total").unwrap(), &[25.4, 50.8, 101.6, 152.4, 203.2, 304.8]);
        let spec = field_specs().into_iter().find(|s| s.name == "ice_pellets_total").unwrap();
        assert_eq!(threshold_label(&spec, 6.35, None), "0.25 in");
        assert!(field_selector("ptype_snow").is_none(), "made from the history, not a store plane");
    }

    #[test]
    fn a_member_written_one_frame_per_file_ingests_every_frame() {
        // The defect: the roster kept the LAST wrfout in a member
        // directory, so a run written with frames_per_outfile=1 -- WRF's
        // default, and what every gefs/aigefs member produced -- imported
        // exactly its final valid time.  `--frames 0` then rendered hour
        // N while calling itself frame 0, and `--frames 1` refused with
        // "its store has 1 frame(s)".
        let scratch = Scratch::new("series");
        let root = scratch.0.as_path();
        write_member(
            root,
            "member_000",
            &[
                "wrfout_d01_2026-08-17_02_00_00",
                "wrfout_d01_2026-08-17_00_00_00",
                "wrfout_d01_2026-08-17_01_00_00",
            ],
        );
        let manifest = write_manifest(root, "{\"member\":0,\"status\":\"DONE\"}");

        let members = load_manifest(&manifest, &accepted(), None).expect("roster");

        assert_eq!(members.len(), 1);
        let (number, files) = &members[0];
        assert_eq!(*number, 0);
        let names: Vec<String> = files
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "wrfout_d01_2026-08-17_00_00_00".to_string(),
                "wrfout_d01_2026-08-17_01_00_00".to_string(),
                "wrfout_d01_2026-08-17_02_00_00".to_string(),
            ],
            "a member's frames enter the store in model-time order, all of them"
        );
    }

    #[test]
    fn a_member_holding_two_nests_is_still_refused_by_name() {
        // The refusal the one-file rule was protecting stays: averaging
        // d01 for one member against d02 for another is not an ensemble.
        let scratch = Scratch::new("nests");
        let root = scratch.0.as_path();
        write_member(
            root,
            "member_000",
            &[
                "wrfout_d01_2026-08-17_00_00_00",
                "wrfout_d02_2026-08-17_00_00_00",
            ],
        );
        let manifest = write_manifest(root, "{\"member\":0,\"status\":\"DONE\"}");

        let err = load_manifest(&manifest, &accepted(), None).expect_err("mixed nests refuse");

        assert!(err.contains("d01"), "{err}");
        assert!(err.contains("d02"), "{err}");
        assert!(err.contains("--domain"), "the refusal names the way out: {err}");
    }

    #[test]
    fn domain_picks_the_nest_the_ambiguity_refusal_asks_for() {
        // The python half removed its own "--domain is not implemented
        // on --engine rust" refusal and forwards the flag here.  The
        // flag has to exist, and it has to mean the selection the
        // ambiguity refusal names.
        let scratch = Scratch::new("pick");
        let root = scratch.0.as_path();
        write_member(
            root,
            "member_000",
            &[
                "wrfout_d01_2026-08-17_00_00_00",
                "wrfout_d02_2026-08-17_00_00_00",
                "wrfout_d02_2026-08-17_01_00_00",
            ],
        );
        let manifest = write_manifest(root, "{\"member\":0,\"status\":\"DONE\"}");

        let members = load_manifest(&manifest, &accepted(), Some("d02")).expect("roster");

        let (_, files) = &members[0];
        let names: Vec<String> = files
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "wrfout_d02_2026-08-17_00_00_00".to_string(),
                "wrfout_d02_2026-08-17_01_00_00".to_string(),
            ],
            "--domain d02 reduces d02, all of its frames, and nothing else"
        );

        let err = load_manifest(&manifest, &accepted(), Some("d03"))
            .expect_err("a nest no member holds is not a roster");
        assert!(err.contains("d03"), "{err}");
        assert!(err.contains("d01"), "{err}");
    }

    #[test]
    fn the_paintball_key_has_one_band_per_member_number_in_its_contour_colour() {
        // Production check 2026-10-24: the member key went to stdout only.
        let ColorScale::Discrete(key) = paintball_member_key(&[1, 2, 4]) else {
            panic!("the member key is a discrete category scale");
        };
        assert_eq!(key.levels, vec![0.5, 1.5, 2.5, 3.5, 4.5]);
        assert_eq!(key.colors.len(), 4);
        assert_eq!(key.colors[0], parse_color(member_color(1)));
        assert_eq!(key.colors[1], parse_color(member_color(2)));
        assert_eq!(key.colors[2], Color::TRANSPARENT, "member 3 was not accepted");
        assert_eq!(key.colors[3], parse_color(member_color(4)));
    }

    #[test]
    fn a_domain_token_is_checked_for_shape_at_the_door() {
        assert!(domain_token_shape("d01"));
        assert!(domain_token_shape("d02"));
        assert!(!domain_token_shape("2"));
        assert!(!domain_token_shape("d2"));
        assert!(!domain_token_shape("domain02"));
        assert!(!domain_token_shape(""));
    }

    #[test]
    fn an_unaccepted_status_is_reported_with_its_status() {
        let scratch = Scratch::new("status");
        let root = scratch.0.as_path();
        write_member(root, "member_000", &["wrfout_d01_2026-08-17_00_00_00"]);
        let manifest = write_manifest(root, "{\"member\":0,\"status\":\"RUNNING\"}");

        let err =
            load_manifest(&manifest, &accepted(), None).expect_err("RUNNING is not averaged");

        assert!(err.contains("RUNNING"), "{err}");
    }

    #[test]
    fn an_explicit_member_may_name_a_directory_of_frames() {
        // The manifest route and the explicit route describe the same
        // thing, so they accept the same thing: one file, or the member
        // directory that holds its frames.
        let scratch = Scratch::new("explicit");
        let root = scratch.0.as_path();
        write_member(
            root,
            "member_007",
            &[
                "wrfout_d01_2026-08-17_00_00_00",
                "wrfout_d01_2026-08-17_01_00_00",
            ],
        );

        let files = member_wrfout_series(&root.join("member_007"), None).expect("series");

        assert_eq!(files.len(), 2);
    }

    /// One mean or PMM panel of a two-member stack whose members both
    /// hold `values`, drawn under `style` into `out_dir`; its PNG bytes.
    fn field_panel_png(
        out_dir: &Path,
        field: &str,
        product: &str,
        values: &[f64],
        style: &rustwx_products::viewer::StoreVariableStyle,
    ) -> Vec<u8> {
        let (ny, nx) = (3usize, 4usize);
        let lat: Vec<f32> = (0..ny * nx).map(|cell| 35.0 + (cell / nx) as f32).collect();
        let lon: Vec<f32> = (0..ny * nx).map(|cell| -100.0 + (cell % nx) as f32).collect();
        let spec = field_specs()
            .into_iter()
            .find(|spec| spec.name == field)
            .expect("field spec");
        let args = Args {
            store_root: out_dir.join("stores"),
            out_dir: out_dir.to_path_buf(),
            members: Vec::new(),
            field: field.to_string(),
            products: vec![product.to_string()],
            threshold: None,
            thresholds: Vec::new(),
            neighborhood_km: 0.0,
            frames: None,
            nan_policy: NanPolicy::Mask,
            tie_rule: PmmTieRule::Average,
            width: 480,
            height: 360,
            layout_scale: 1.0,
            source_label: "test".to_string(),
            overlays: None,
            annotations: None,
        };
        let stack = MemberStack::new(ny, nx, vec![(1, values.to_vec()), (2, values.to_vec())])
            .expect("stack");
        let coverage = missingness_report(&stack, NanPolicy::Mask).expect("coverage");
        let path = render_product(
            product,
            &args,
            &spec,
            &stack,
            &coverage,
            spec.default_threshold,
            &Ok(0.0),
            &lat,
            &lon,
            None,
            Some(style),
            "ens02",
            "ensemble",
            Some("Valid Mon 14 Dec 2026 00Z"),
            false,
        )
        .expect("render")
        .expect("a mean or PMM panel is drawn");
        std::fs::read(path).expect("panel png")
    }

    #[test]
    fn the_max_panel_is_the_member_maximum_with_a_nan_member_masked() {
        // Member 2 is missing at two cells.  The max panel must be empty
        // there, named ens_max_<field>, and differ from the mean panel of
        // the same stack.
        let scratch = Scratch::new("max-panel");
        let (ny, nx) = (3usize, 4usize);
        let low: Vec<f64> = (0..ny * nx).map(|cell| 5.0 + 4.0 * cell as f64).collect();
        let mut high: Vec<f64> = low.iter().map(|value| value + 10.0).collect();
        high[0] = f64::NAN;
        high[5] = f64::NAN;
        let stack = MemberStack::new(ny, nx, vec![(1, low.clone()), (2, high.clone())])
            .expect("stack");
        let max = ensemble_max(&stack, NanPolicy::Mask).expect("max");
        let expected: Vec<f64> = low
            .iter()
            .zip(&high)
            .map(|(a, b)| if b.is_nan() { f64::NAN } else { a.max(*b) })
            .collect();
        assert_eq!(max.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        let spec = field_specs()
            .into_iter()
            .find(|spec| spec.name == "refl")
            .expect("refl spec");
        let lat: Vec<f32> = (0..ny * nx).map(|cell| 35.0 + (cell / nx) as f32).collect();
        let lon: Vec<f32> = (0..ny * nx).map(|cell| -100.0 + (cell % nx) as f32).collect();
        let args = Args {
            store_root: scratch.0.join("stores"),
            out_dir: scratch.0.clone(),
            members: Vec::new(),
            field: "refl".to_string(),
            products: vec!["max".to_string(), "mean".to_string()],
            threshold: None,
            thresholds: Vec::new(),
            neighborhood_km: 0.0,
            frames: None,
            nan_policy: NanPolicy::Mask,
            tie_rule: PmmTieRule::Average,
            width: 480,
            height: 360,
            layout_scale: 1.0,
            source_label: "test".to_string(),
            overlays: None,
            annotations: None,
        };
        let coverage = missingness_report(&stack, NanPolicy::Mask).expect("coverage");
        let draw = |product: &str| {
            render_product(
                product, &args, &spec, &stack, &coverage, spec.default_threshold, &Ok(0.0),
                &lat, &lon, None, None, "ens02", "ensemble", Some("Valid Mon 14 Dec 2026 00Z"), false,
            )
            .expect("render")
            .expect("panel drawn")
        };
        let max_path = draw("max");
        let mean_path = draw("mean");
        let name = max_path.file_name().unwrap().to_string_lossy().to_string();
        assert!(name.contains("ens_max_refl"), "{name}");
        assert_ne!(
            std::fs::read(&max_path).expect("max png"),
            std::fs::read(&mean_path).expect("mean png"),
            "the max panel is not the mean panel"
        );
    }

    #[test]
    fn a_field_panel_draws_stored_values_in_the_units_of_its_ladder() {
        // A member store holds 2 m temperature in K, 10 m wind in m/s and
        // precipitation in mm; each field's operational ladder is drawn in
        // other units.  The panel of the stored values must be the panel
        // of the same field already in the ladder's units, and must not be
        // the panel of the stored numbers read straight off that ladder.
        let scratch = Scratch::new("ladder-units");
        for (field, variable, stored_units, first, step) in [
            ("t2", "temperature_2m", "K", 265.0, 4.0),
            ("wspd10", "wind_speed_10m", "m/s", 1.0, 2.5),
            ("precip", "apcp", "kg/m^2", 0.0, 6.0),
        ] {
            let selector = field_selector(field).expect("selector");
            let style = rustwx_products::viewer::operational_style_for_store_variable(
                variable,
                &serde_json::to_value(selector).expect("selector json"),
                stored_units,
                rustwx_core::ModelId::WrfGdex,
            )
            .unwrap_or_else(|| panic!("{field}: operational ladder"));
            assert!(
                !style.convert.is_none(),
                "{field}: the ladder is drawn in {} while the store holds {stored_units}",
                style.display_units
            );
            let stored: Vec<f64> = (0..12).map(|cell| first + step * f64::from(cell)).collect();
            let in_ladder_units: Vec<f64> = stored
                .iter()
                .map(|value| f64::from(style.convert.apply(*value as f32)))
                .collect();
            let mut settled = style.clone();
            settled.convert = rustwx_products::viewer::UnitConvert::None;
            for product in ["mean", "pmm", "max"] {
                let root = scratch.0.join(format!("{field}-{product}"));
                let drawn = field_panel_png(&root.join("stored"), field, product, &stored, &style);
                let expected = field_panel_png(
                    &root.join("settled"),
                    field,
                    product,
                    &in_ladder_units,
                    &settled,
                );
                let unconverted =
                    field_panel_png(&root.join("raw"), field, product, &stored, &settled);
                assert!(
                    drawn == expected,
                    "{field} {product}: stored {stored_units} values must be drawn in {}",
                    style.display_units
                );
                assert!(
                    drawn != unconverted,
                    "{field} {product}: the panel must not read {stored_units} numbers off a {} ladder",
                    style.display_units
                );
            }
        }
    }
}
