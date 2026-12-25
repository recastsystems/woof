//! Convert MPAS history frames into wrfout-shaped frames the renderer takes.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rw_mpas::composite::{CompositePlan, CompositeSource, COMPOSITE_CONTEXT_FACTOR};
use rw_mpas::convert::{
    convert_frame, convert_frame_composite, convert_frame_remapped, CompositeGather,
    CompositeLayer, ConvertOptions, TerrainAuthority,
};
use rw_mpas::remap::{
    read_mesh_topology_from_file_with_area, remap_cache_key, save_remap_cache,
    try_load_remap_cache, ProductRemap, RemapCacheExpectation,
};
use rw_mpas::history::{
    assert_mesh_agrees, read_history_on_mesh_with_field_set,
    read_history_on_open_mesh_with_field_set, read_init_fields, MpasFrame, Timestamp,
};
use rw_mpas::{sha256_file, sha256_open_file};
use rw_mpas::weights::{
    build_weights, build_weights_on, read_mesh_cell_spacing,
    read_mesh_cell_spacing_and_area_from_file, read_mesh_coordinates,
    read_mesh_coordinates_from_file, KdTree, ON_MESH_SPACING_FACTOR,
};
use rw_mpas::window::{Window, GLOBAL_MESH_WINDOW, REGION_LATLON_SPEC_PREFIX, REGION_SPEC_PREFIX};
use rw_store::netcdf_classic::NcFormat;

const USAGE: &str = "\
usage: rw_mpas_convert --history FILE... --mesh FILE --out-dir DIR
                       [--init FILE] [--mesh-sha256 HEX] [--init-sha256 HEX]
                       [--window focus|global|global-mesh|mesh|composite|region:...|region-latlon:...|latlon:...|lambert:...]
                       [--terrain-authority FIXED_CF_FRAME]
                       [--compose SOURCES.json] [--compose-base-only]
                       [--field-set full|surface|record|grib2|grib2-surface]
                       [--simulation-start YYYY-MM-DD_HH:MM:SS]
                       [--prefix NAME] [--format cdf2|cdf5] [--clobber]
                       [--json FILE] [--model-label NAME] [--grid-label TEXT]
                       [--remap nearest|product] [--keep-boundary-zone]
       rw_mpas_convert --views all|NAME,... --plan VIEWS.json --history FILE... --mesh FILE
                       --out-dir DIR [--remap cells|product] [--view-jobs N] [--init FILE] ...
       rw_mpas_convert --help | --abi

--views all|NAME,... converts every listed view of a store plan (--plan: the
store's views.json or index.json; each view names its window, and its grid
label is the store's) from ONE read of each history: the mesh, its k-d tree
and each view's maps are built once a call, the init is read once, and each
history is read and hashed once.  Each view's frame and its receipt (the
single-view schema) are written under OUT-DIR/<view>/; stdout lines carry a
VIEW<TAB><name> prefix, and KEEP_TIMING lines time each stage.  Under
--remap cells no conservative weights are built (nothing under cells takes
them; they fed only the BUDGET line): every variable is the same words as one
call a view, and the frame's MPAS_PRODUCT_REMAP says \"conservative\": null.
--no-history-digest (with --views, opt-in) does not hash the history: the
frames' MPAS_HISTORY_SHA256 and the receipts' history_sha256 then say so in
words.  At 15 km the digest of the 13.5 GB history is the read's long pole.

The single-view maps (nearest cell, triangles, conservative overlaps) are kept
on disk between calls, keyed by the mesh digest, window, remap and boundary
choice: GPUWM_REMAP_CACHE_DIR names the folder (default
~/.cache/rw-mpas/remap-v3), GPUWM_REMAP_CACHE=0 turns it off.  A kept map is
never trusted: each call asks the mesh's own k-d tree for every point's
nearest cell, rebuilds the triangle weights and re-integrates every overlap
row, and a map that differs in any bit is refused and built again.  The
frames are the same bytes with the cache on, off, cold or warm.

windows:
  focus   a fixed 240x150 Lambert box at 22 km over the CONUS. Frozen
          geometry: its weights digests are already recorded in evidence.
  global  a fixed 0.25 degree lat-lon overview of the whole sphere.
  global-mesh  DERIVED from --mesh: the whole sphere on a lat-lon grid at
          the mesh's own median spacing (rounded down, never coarser), so a
          15 km mesh draws at 15 km and a 60 km mesh at 60 km.
  region:CLAT,CLON,WIDTH_KM,HEIGHT_KM[,TRUELAT1,TRUELAT2]
          DERIVED from --mesh: a Lambert box of that ground extent (lat-lon
          near the equator) whose dx is the median spacing of the mesh cells
          inside it, rounded down. The caller names the ground; the mesh
          names the resolution.
  region-latlon:CLAT,CLON,WIDTH_KM,HEIGHT_KM
          the same box at the mesh's own spacing, held on a regular lat-lon
          grid at any latitude. Lat-lon frames carry CF 1-D coordinates
          (lat, lon, Time, bottom_top, bottom_top_stag, soil_layers_stag),
          so this is the window an ArWen domain reads as its parent.
  latlon:SOUTH,NORTH,WEST,EAST,SPACING_DEG
          explicit fixed grid shared across independently meshed segments.
          Spacing must partition both extents. --terrain-authority FRAME
          binds HGT from an earlier CF frame on the identical grid; other
          atmospheric columns and absolute heights remain unchanged.
  lambert:CLAT,CLON,DX_M,NX,NY,TRUELAT1,TRUELAT2,STAND_LON
          an explicit WRF-style Lambert grid, for landing on another
          model's own grid point for point.
  mesh    DERIVED from --mesh: the cells within 2x the mesh's minimum
          spacing are its refined region, and the window is centred on
          them, at their median spacing, covering their extent. A mesh
          refined anywhere renders its own fine region with this, and no
          new box has to be added for the next placement.
  composite  DERIVED from --compose: one frame covering every fine region
          in the source list, at the finest spacing among them, pulled out
          to 3x their extent so the coarse field around them is visible.

--compose SOURCES.json composes several runs of the same hours into one
frame -- the coarse run everywhere, each fine run inside the ground it
actually resolves:

  {\"base\":     {\"label\": \"coarse\", \"mesh\": \"g96.static.nc\",
                \"history\": [\"...06.nc\", \"...09.nc\"]},
   \"overlays\": [{\"label\": \"s01\", \"mesh\": \"s01.static.nc\",
                 \"history\": [\"...06.nc\", \"...09.nc\"]}]}

A point takes the finest source whose refined region it falls inside, and
the base everywhere else. The change of source is a hard switch: nothing is
blended, and the frame carries COMPOSITE_SOURCE and COMPOSITE_DX_KM so the
seam can be drawn and audited.

--model-label NAME writes NAME into each frame as GPUWM_MODEL_LABEL, the
model the renderer names in a plot's metadata row in place of the generic
WRF identity every wrfout-shaped frame imports under (at most 32 characters,
no '|').

Every single-source frame also carries GPUWM_GRID_LABEL, the grid a plot's
headline names: the model label (or 'mesh') and the spacing the mesh is
known by, read from the mesh itself -- 'hex 15 km', 'hex 60-3 km' -- in
place of WRF's 'd01' nest token and the resample grid's spacing.

--grid-label TEXT (single-source only) names the picture instead: TEXT is
written as GPUWM_GRID_LABEL and as the receipt's grid_label, and the label
the mesh alone would have given is kept in the receipt as mesh_grid_label.
'{spacing}' in TEXT becomes the spacing of the mesh cells this window
samples, finest first ('Core zoom {spacing}' -> 'Core zoom 8-38 km'; one
value on a uniform mesh).  At most 32 characters, no '|', no control
character.  Without it every frame is written exactly as before.

--keep-boundary-zone draws a limited-area mesh's boundary rings.  By default
the window points whose nearest cell has bdyMaskCell 1-7 (rings 1-5 relaxed
toward the boundary file, 6-7 overwritten by it every step) are left blank
like points off the mesh, as operational limited-area products leave them;
stdout's BOUNDARY_ZONE line and the receipt's boundary_zone say how many
points that hid.  A mesh without bdyMaskCell (every global mesh) is
unchanged.

--field-set surface keeps what the surface maps read: the 2-D fields and, of
the columns, pressure, temperature, humidity, heights, winds, echo, cloud water
and ice, and rain, snow and graupel (QRAIN QSNOW QGRAUP: visibility and
precipitation type).  full (the default) adds the number concentrations.

--remap product (single-source only) carries each field the way its quantity
needs: linear (barycentric on the mesh's own Delaunay triangles) for state,
first-order area-conservative for accumulated precipitation, the nearest
cell's own value for categories, soil and the peaks of storms (echo, updraft
helicity, hail).  Each frame records the method per variable
(MPAS_RESAMPLE) and the remap digest; stdout adds REMAP and per-frame BUDGET
lines comparing the window integral of RAINC+RAINNC with the mesh's own.
--remap nearest (the default) is the frozen nearest-cell map.

A split-stream history (RRFS-MPAS writes its history with no latCell/lonCell
and its 2 m, 10 m, precipitation and reflectivity fields to diag.*.nc) takes
its cell centres from --mesh, once the cell counts and the static fields both
files carry (shdmin, shdmax) agree, and reads the fields it lacks from the
diag file of the same time beside it (history.T.nc -> diag.T.nc).  The frame
names both files (MPAS_CELL_CENTRES_*, MPAS_DIAG_*).  A history that carries
its own centres, as MPAS-A writes it, keeps them; a mapped field it lacks is
read from its diag file of the same time when one is beside it (MPAS-A writes
refl10cm_max, which becomes REFC, only to its diagnostics stream), and the
frame names that file (MPAS_DIAG_*).  A history that carries every field
converts exactly as before.

--jobs N (single-source only) converts N history frames at a time.  The
default converts as many at once as there are frames, cores and host memory
for (each frame in flight holds its history in memory; the bound is half the
available memory over twice the history file's size).  A frame is read,
remapped, written and hashed on its own, so frames are independent; stdout
lines and the JSON receipt keep the order of --history whatever N is, and
every output file is the same bytes.

--compose-base-only frames the same window from the same sources and then
converts the BASE alone, so the composite has a coarse counterpart over
exactly the same ground to be compared against.";

/// The window name that is derived rather than served from the catalogue.
const MESH_WINDOW: &str = "mesh";

/// The tape contract: the output schema name and the stdout progress
/// tokens, which is the literal a stale build gets wrong. It stays `v1`
/// across the derived window because the stdout grammar is untouched --
/// `--window mesh` reports what it derived on STDERR, the way the mesh
/// reader already advises about inferred angle units. `gpuwm.bridges` and
/// `gpuwm.mpas_mesh` both carry this literal; a change here is a change
/// there.
///
/// It also names the flags a caller may pass that an older build refuses
/// (`--remap`, with its REMAP and BUDGET stdout lines, and `--jobs`).  THE
/// BREAKAGE THIS PREVENTS: the literal did not move when 2.9.0 added them,
/// so a converter staged before 2.9.0 in `~/.gpuwm/bridges` passed `gpuwm
/// doctor` and `fetch-bridges` as current, and the gpuwm-hex product stage
/// then died on `rw_mpas_convert: unknown flag --remap` with no maps drawn.
const ABI: &str = "gpuwm-rw-mpas-convert-v1\tCONVERTED\tWINDOW\tWEIGHTS\tFINISHED\tREMAP\tBUDGET\t--remap nearest|product\t--jobs N\t--terrain-authority FILE\t--window latlon:S,N,W,E,SPACING\t--field-set record\t--views all|NAME,...\t--plan FILE";

/// `GPUWM_BRIDGE_SOURCE_REV=<40-hex commit>`: the source revision this
/// binary was built from, embedded so the gpuwm release cut can prove a
/// staged bridge matches the commit being released by reading bytes alone
/// (`tools/build_bridge_bundle.py pin --source-rev`).  `build.rs` injects
/// the value; `main` references the constant so the linker cannot discard
/// it.
pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str =
    concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

struct Args {
    history: Vec<PathBuf>,
    mesh: Option<PathBuf>,
    mesh_sha256: Option<String>,
    init: Option<PathBuf>,
    init_sha256: Option<String>,
    out_dir: Option<PathBuf>,
    window: String,
    field_set: String,
    simulation_start: Option<String>,
    prefix: String,
    format: NcFormat,
    clobber: bool,
    json: Option<PathBuf>,
    compose: Option<PathBuf>,
    compose_base_only: bool,
    model_label: Option<String>,
    /// `--grid-label`: the caller's headline grid name, `{spacing}` not yet filled.
    grid_label: Option<String>,
    remap: String,
    jobs: usize,
    terrain_authority: Option<PathBuf>,
    keep_boundary_zone: bool,
    /// `--views all|NAME,...`: every listed view of `--plan` from one read of each history.
    views: Option<String>,
    /// `--plan FILE`: the store plan (`views.json`, or a store's `index.json`).
    plan: Option<PathBuf>,
    /// `--view-jobs N`: views converted at a time (0: sized from memory).
    view_jobs: usize,
    /// `--no-history-digest` (with `--views`): the history is not hashed; frames say so.
    no_history_digest: bool,
}

/// One run named in a `--compose` source list.
#[derive(Debug, serde::Deserialize)]
struct ComposeEntry {
    label: String,
    mesh: PathBuf,
    history: Vec<PathBuf>,
}

#[derive(Debug, serde::Deserialize)]
struct ComposeSpec {
    base: ComposeEntry,
    #[serde(default)]
    overlays: Vec<ComposeEntry>,
}

/// One source, read and resampled onto the shared window.
struct LoadedSource {
    label: String,
    source: CompositeSource,
    frames: Vec<MpasFrame>,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        history: Vec::new(),
        mesh: None,
        mesh_sha256: None,
        init: None,
        init_sha256: None,
        out_dir: None,
        window: "focus".to_string(),
        field_set: "full".to_string(),
        simulation_start: None,
        prefix: "wrfout_d01".to_string(),
        format: NcFormat::Offset64,
        clobber: false,
        json: None,
        compose: None,
        compose_base_only: false,
        model_label: None,
        grid_label: None,
        remap: "nearest".to_string(),
        // 0 = not given: sized from the frames, cores and memory in run().
        jobs: 0,
        terrain_authority: None,
        keep_boundary_zone: false,
        views: None,
        plan: None,
        view_jobs: 0,
        no_history_digest: false,
    };
    let mut raw = std::env::args().skip(1).peekable();
    while let Some(flag) = raw.next() {
        let mut value = || -> Result<String, String> {
            raw.next()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--history" => {
                while let Some(next) = raw.peek() {
                    if next.starts_with("--") {
                        break;
                    }
                    args.history.push(PathBuf::from(raw.next().unwrap()));
                }
                if args.history.is_empty() {
                    return Err("--history needs at least one file".to_string());
                }
            }
            "--mesh" => args.mesh = Some(PathBuf::from(value()?)),
            "--mesh-sha256" => args.mesh_sha256 = Some(value()?),
            "--init" => args.init = Some(PathBuf::from(value()?)),
            "--terrain-authority" => args.terrain_authority = Some(PathBuf::from(value()?)),
            "--init-sha256" => args.init_sha256 = Some(value()?),
            "--out-dir" => args.out_dir = Some(PathBuf::from(value()?)),
            "--window" => args.window = value()?,
            "--field-set" => args.field_set = value()?,
            "--simulation-start" => args.simulation_start = Some(value()?),
            "--prefix" => args.prefix = value()?,
            "--format" => {
                args.format = match value()?.as_str() {
                    "cdf2" => NcFormat::Offset64,
                    "cdf5" => NcFormat::Data64,
                    other => return Err(format!("--format '{other}' is not cdf2 or cdf5")),
                }
            }
            "--clobber" => args.clobber = true,
            "--keep-boundary-zone" => args.keep_boundary_zone = true,
            "--json" => args.json = Some(PathBuf::from(value()?)),
            "--compose" => args.compose = Some(PathBuf::from(value()?)),
            "--compose-base-only" => args.compose_base_only = true,
            "--model-label" => args.model_label = Some(checked_model_label(&value()?)?),
            // Checked again once `{spacing}` is filled (caller_grid_label); refused here when
            // it can never pass, before any mesh is read.
            "--grid-label" => {
                let text = value()?;
                rw_mpas::convert::caller_grid_label(&text, Some("0 km"))?;
                args.grid_label = Some(text);
            }
            "--remap" => {
                args.remap = value()?;
                if !matches!(args.remap.as_str(), "nearest" | "product" | "cells") {
                    return Err(format!("--remap '{}' is not nearest, product or cells", args.remap));
                }
            }
            "--jobs" => {
                args.jobs = value()?
                    .parse()
                    .ok()
                    .filter(|n| (1..=64).contains(n))
                    .ok_or("--jobs takes a whole number from 1 to 64")?;
            }
            "--views" => args.views = Some(value()?),
            "--no-history-digest" => args.no_history_digest = true,
            "--plan" => args.plan = Some(PathBuf::from(value()?)),
            "--view-jobs" => {
                args.view_jobs = value()?
                    .parse()
                    .ok()
                    .filter(|n| (1..=256).contains(n))
                    .ok_or("--view-jobs takes a whole number from 1 to 256")?;
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    Ok(args)
}

/// `--model-label`, refused here rather than written into a frame the
/// renderer would then decline: the row's limits are the renderer's
/// (`rustwx_products::shared_context::checked_model_label`).
fn checked_model_label(raw: &str) -> Result<String, String> {
    let label = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if label.is_empty() {
        return Err("--model-label needs a name".to_string());
    }
    if label.chars().count() > 32 {
        return Err(format!("--model-label {label:?} is longer than 32 characters"));
    }
    if label.chars().any(|ch| ch.is_control() || ch == '|') {
        return Err(format!(
            "--model-label {label:?} holds a control character or '|', the plot metadata row's separator"
        ));
    }
    Ok(label)
}

/// `{"min": .., "median": .., "max": ..}` of a mesh's per-cell spacing, in
/// km, for the receipt: the numbers the grid label and a derived window's
/// dx were read from.
fn spacing_summary_km(spacing_m: &[f64]) -> String {
    let mut sorted: Vec<f64> = spacing_m.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return "null".to_string();
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    format!(
        "{{\"min\": {:.4}, \"median\": {:.4}, \"max\": {:.4}}}",
        sorted[0] / 1000.0,
        sorted[sorted.len() / 2] / 1000.0,
        sorted[sorted.len() - 1] / 1000.0
    )
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Read one source's mesh, resample it onto `window`, and read its frames.
fn load_source(
    entry: &ComposeEntry,
    window: &Window,
    window_name: &str,
    is_base: bool,
    field_set: &str,
) -> Result<LoadedSource, String> {
    if entry.history.is_empty() {
        return Err(format!(
            "composite source '{}' names no history file, so it has nothing to contribute at \
             any hour",
            entry.label
        ));
    }
    let mesh = read_mesh_coordinates(&entry.mesh, None).map_err(|e| e.to_string())?;
    let spacing = read_mesh_cell_spacing(&entry.mesh).map_err(|e| e.to_string())?;
    if spacing.spacing_metres.len() != mesh.n_cells() {
        return Err(format!(
            "composite source '{}' mesh {} carries {} cell centre(s) but {} spacing value(s)",
            entry.label,
            entry.mesh.display(),
            mesh.n_cells(),
            spacing.spacing_metres.len()
        ));
    }
    let weights = build_weights(&mesh, window_name, window).map_err(|e| e.to_string())?;
    let source = if is_base {
        CompositeSource::base(entry.label.clone(), &mesh, weights, spacing.spacing_metres)
    } else {
        CompositeSource::overlay(entry.label.clone(), &mesh, weights, spacing.spacing_metres)
    }
    .map_err(|e| e.to_string())?;
    let mut frames = Vec::with_capacity(entry.history.len());
    for history in &entry.history {
        let frame =
            read_history_on_mesh_with_field_set(history, None, None, None, Some(&mesh), field_set)
                .map_err(|e| e.to_string())?;
        assert_mesh_agrees(&frame, &mesh, 1.0e-4).map_err(|e| e.to_string())?;
        frames.push(frame);
    }
    Ok(LoadedSource {
        label: entry.label.clone(),
        source,
        frames,
    })
}

/// Read the refined cells of every overlay and size one window over all of
/// them.  It reads the meshes itself rather than taking loaded sources
/// because the weights cannot be built until the window exists, and the
/// window is what this returns.
fn composite_window(overlays: &[&ComposeEntry]) -> Result<Window, String> {
    if overlays.is_empty() {
        return Err("--window composite sizes itself to the fine regions in --compose; the \
                    source list names no overlay, so there is no fine region to frame and \
                    nothing to composite. Use --window global for the base alone"
            .to_string());
    }
    let mut lat = Vec::new();
    let mut lon = Vec::new();
    let mut spacing = Vec::new();
    for entry in overlays {
        let mesh = read_mesh_coordinates(&entry.mesh, None).map_err(|e| e.to_string())?;
        let spacings = read_mesh_cell_spacing(&entry.mesh).map_err(|e| e.to_string())?;
        let refined = Window::refined_region(&spacings.spacing_metres).map_err(|e| {
            format!(
                "composite source '{}' has no refined region to frame: {e}",
                entry.label
            )
        })?;
        for cell in refined {
            lat.push(mesh.latitude_degrees[cell]);
            lon.push(mesh.longitude_degrees[cell]);
            spacing.push(spacings.spacing_metres[cell]);
        }
    }
    Window::composite_focus(&lat, &lon, &spacing, COMPOSITE_CONTEXT_FACTOR)
        .map_err(|e| e.to_string())
}

fn run_compose(args: Args, spec_path: &Path) -> Result<(), String> {
    if args.remap != "nearest" {
        return Err("--remap product interpolates across one mesh; a composite switches \
                    source point by point, so it keeps the nearest-cell map"
            .to_string());
    }
    if !args.history.is_empty() || args.mesh.is_some() {
        return Err(
            "--compose owns the mesh and history list; passing --mesh or --history as well \
             would leave two source lists that can disagree about which run is the base"
                .to_string(),
        );
    }
    let out_dir = args.out_dir.clone().ok_or("--out-dir is required")?;
    let simulation_start = match &args.simulation_start {
        Some(text) => Some(Timestamp::parse(text).map_err(|e| e.to_string())?),
        None => None,
    };
    let bytes =
        std::fs::read(spec_path).map_err(|e| format!("read {}: {e}", spec_path.display()))?;
    let spec: ComposeSpec = serde_json::from_slice(&bytes)
        .map_err(|e| format!("parse {}: {e}", spec_path.display()))?;

    let started = std::time::Instant::now();
    let overlay_refs: Vec<&ComposeEntry> = spec.overlays.iter().collect();
    let window = match args.window.as_str() {
        "composite" => composite_window(&overlay_refs)?,
        MESH_WINDOW => {
            return Err(
                "--window mesh derives from ONE mesh's refined region; a composite has \
                 several. Use --window composite, which frames all of them at once"
                    .to_string(),
            )
        }
        other => Window::named(other).map_err(|e| e.to_string())?,
    };
    eprintln!(
        "rw_mpas_convert: advisory: composite window: {}",
        window.description()
    );

    let base = load_source(&spec.base, &window, &args.window, true, &args.field_set)?;
    let mut overlays = Vec::with_capacity(spec.overlays.len());
    for entry in &spec.overlays {
        overlays.push(load_source(entry, &window, &args.window, false, &args.field_set)?);
    }
    // --compose-base-only builds the SAME window from the same overlays and
    // then converts the base alone. It exists so the composite can be
    // compared against what the coarse run shows over the identical ground:
    // without it the only coarse counterpart is on a different frame, and a
    // comparison across two frames cannot separate what the fine data added
    // from what the reframing did.
    let overlay_sources: Vec<&CompositeSource> = if args.compose_base_only {
        Vec::new()
    } else {
        overlays.iter().map(|o| &o.source).collect()
    };
    let plan = CompositePlan::build(&base.source, &overlay_sources).map_err(|e| e.to_string())?;

    println!(
        "WINDOW\t{}\t{}x{}\tcells={}",
        args.window,
        plan.ny,
        plan.nx,
        base.source.weights.n_cells
    );
    for (index, label) in plan.labels.iter().enumerate() {
        println!(
            "COMPOSITE\t{index}\t{label}\tpoints={}\tshare={:.4}",
            plan.counts[index],
            plan.counts[index] as f64 / plan.points() as f64
        );
    }
    println!(
        "COMPOSITE\tseam\tboundary_points={}",
        plan.boundary_slots().len()
    );

    // Only hours every source carries can be composed. A frame missing
    // from one overlay is dropped by name rather than composed without it:
    // silently falling back to the base for that hour would put a coarse
    // patch in the middle of a fine sequence with nothing saying so.
    let mut shared: Vec<Timestamp> = Vec::new();
    for frame in &base.frames {
        let mut everywhere = true;
        for overlay in &overlays {
            if !overlay
                .frames
                .iter()
                .any(|f| f.valid_time.label() == frame.valid_time.label())
            {
                everywhere = false;
                eprintln!(
                    "rw_mpas_convert: advisory: dropping {} -- composite source '{}' has no \
                     frame at that time",
                    frame.valid_time.label(),
                    overlay.label
                );
            }
        }
        if everywhere {
            shared.push(frame.valid_time);
        }
    }
    if shared.is_empty() {
        return Err(format!(
            "no valid time is carried by all {} source(s); the base has {} frame(s) and none \
             of them line up",
            overlays.len() + 1,
            base.frames.len()
        ));
    }

    let mut records: Vec<String> = Vec::new();
    for valid in &shared {
        let base_frame = base
            .frames
            .iter()
            .find(|f| f.valid_time.label() == valid.label())
            .expect("shared times come from the base");
        let mut layers: Vec<CompositeLayer<'_>> = vec![CompositeLayer {
            label: &base.label,
            frame: base_frame,
            weights: &base.source.weights,
        }];
        if !args.compose_base_only {
            for overlay in &overlays {
                let frame = overlay
                    .frames
                    .iter()
                    .find(|f| f.valid_time.label() == valid.label())
                    .expect("shared times are carried by every source");
                layers.push(CompositeLayer {
                    label: &overlay.label,
                    frame,
                    weights: &overlay.source.weights,
                });
            }
        }
        let gather = CompositeGather {
            plan: &plan,
            layers: &layers,
        };
        let stamp = valid.label().replace(':', "_");
        let destination = Path::new(&out_dir).join(format!("{}_{stamp}", args.prefix));
        let options = ConvertOptions {
            simulation_start,
            field_set: args.field_set.clone(),
            format: args.format,
            clobber: args.clobber,
            model_label: args.model_label.clone(),
            ..ConvertOptions::default()
        };
        let emitted = convert_frame_composite(
            base_frame,
            &base.source.weights,
            Some(&gather),
            &destination,
            &options,
        )
        .map_err(|e| e.to_string())?;
        println!(
            "CONVERTED\t{}\t{:.3}s\t{} bytes\t{} written\t{} absent",
            emitted.path.display(),
            emitted.seconds,
            emitted.bytes,
            emitted.written.len(),
            emitted.absent.len()
        );
        for stat in &emitted.seam {
            println!(
                "SEAM\t{}\t{}\tpoints={}\tmean={:.4}\tp95={:.4}\tmax={:.4}\tframe_range={:.4}",
                emitted.valid_time.label(),
                stat.field,
                stat.points,
                stat.mean_abs,
                stat.p95_abs,
                stat.max_abs,
                stat.frame_range
            );
        }
        records.push(format!(
            "{{\"seam\": [{}], \"output\": \"{}\", \"output_bytes\": {}, \"valid_time\": \"{}\", \"convert_seconds\": {}, \"written_variables\": [{}], \"absent_wrf_fields\": [{}]}}",
            emitted
                .seam
                .iter()
                .map(|s| s.json())
                .collect::<Vec<_>>()
                .join(", "),
            json_escape(&emitted.path.display().to_string()),
            emitted.bytes,
            emitted.valid_time.iso(),
            emitted.seconds,
            emitted
                .written
                .iter()
                .map(|n| format!("\"{n}\""))
                .collect::<Vec<_>>()
                .join(", "),
            emitted
                .absent
                .iter()
                .map(|n| format!("\"{n}\""))
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }

    if let Some(path) = &args.json {
        let body = format!(
            "{{\n  \"schema\": \"{}\",\n  \"engine\": \"rw-mpas {} (rust)\",\n  \"window\": \"{}\",\n  \"window_spec\": {},\n  \"composite\": {},\n  \"resample_method\": \"{}\",\n  \"field_set\": \"{}\",\n  \"frames\": [\n    {}\n  ]\n}}\n",
            rw_mpas::convert::BRIDGE_SCHEMA,
            env!("CARGO_PKG_VERSION"),
            args.window,
            window.spec_json(),
            plan.spec_json(),
            rw_mpas::weights::RESAMPLE_METHOD,
            args.field_set,
            records.join(",\n    ")
        );
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, body).map_err(|e| e.to_string())?;
        println!("REPORT\t{}", path.display());
    }
    println!(
        "FINISHED\tframes={}\telapsed_s={:.3}",
        shared.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileIdentity {
    len: u64,
    modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

fn file_identity_from_meta(meta: &std::fs::Metadata) -> FileIdentity {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        FileIdentity {
            len: meta.len(),
            modified: meta.modified().ok(),
            dev: meta.dev(),
            ino: meta.ino(),
            mtime: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        }
    }
    #[cfg(not(unix))]
    {
        FileIdentity {
            len: meta.len(),
            modified: meta.modified().ok(),
        }
    }
}

fn pin_and_hash_mesh(path: &Path) -> Result<(std::fs::File, FileIdentity, String), String> {
    let mut pinned = std::fs::File::open(path)
        .map_err(|e| rw_mpas::MpasError::Io(e).to_string())?;
    let id_before = file_identity_from_meta(
        &pinned.metadata().map_err(|e| rw_mpas::MpasError::Io(e).to_string())?,
    );
    // Hash strictly via the open file descriptor (never re-resolving `path`).
    let digest = sha256_open_file(&mut pinned).map_err(|e| e.to_string())?;
    verify_open_mesh_unchanged(&pinned, path, &id_before)?;
    Ok((pinned, id_before, digest))
}

fn open_netcrust_from_pinned(
    pinned: &std::fs::File,
    display_path: &Path,
    expected: &FileIdentity,
) -> Result<netcrust::File, String> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // Opening `/proc/self/fd/<fd>` binds both netcrust backends (classic
        // and HDF5) directly to the exact pinned inode, bypassing any symlink
        // or pathname swap on `display_path`.
        let fd_path = PathBuf::from(format!("/proc/self/fd/{}", pinned.as_raw_fd()));
        let file = netcrust::File::open(&fd_path)
            .map_err(|e| rw_mpas::MpasError::from(e).to_string())?;
        verify_open_mesh_unchanged(pinned, display_path, expected)?;
        Ok(file)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let file = netcrust::File::open(display_path)
            .map_err(|e| rw_mpas::MpasError::from(e).to_string())?;
        let path_meta = std::fs::metadata(display_path).map_err(|e| e.to_string())?;
        if file_identity_from_meta(&path_meta) != *expected {
            return Err(format!(
                "mesh {} changed on disk while reading; refusing mismatched digest/contents",
                display_path.display()
            ));
        }
        verify_open_mesh_unchanged(pinned, display_path, expected)?;
        Ok(file)
    }
}

fn verify_open_mesh_unchanged(
    pinned: &std::fs::File,
    display_path: &Path,
    expected: &FileIdentity,
) -> Result<(), String> {
    let fd_meta = pinned.metadata().map_err(|e| e.to_string())?;
    if file_identity_from_meta(&fd_meta) != *expected {
        return Err(format!(
            "mesh {} was modified in place while reading; refusing mismatched digest/contents",
            display_path.display()
        ));
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args = parse()?;
    if let Some(spec) = args.compose.clone() {
        if args.views.is_some() {
            return Err("--compose frames several runs on one window; --views frames one run on a store's views".into());
        }
        if args.terrain_authority.is_some() {
            return Err("--terrain-authority binds a single-source segment export; compose segments after exporting each source".into());
        }
        if args.grid_label.is_some() {
            // A composite writes no grid label at all (each source keeps its own mesh), so a
            // caller's would be dropped without a word.
            return Err("--grid-label names one mesh's picture; a --compose frame switches \
                        meshes point by point and carries no grid label"
                .into());
        }
        return run_compose(args, &spec);
    }
    if let Some(selection) = args.views.clone() {
        return run_views(args, &selection);
    }
    if args.plan.is_some() || args.view_jobs > 0 || args.no_history_digest {
        return Err("--plan, --view-jobs and --no-history-digest belong to --views".to_string());
    }
    let mesh_path = args.mesh.ok_or("--mesh is required")?;
    let out_dir = args.out_dir.ok_or("--out-dir is required")?;
    if args.history.is_empty() {
        return Err("--history is required".to_string());
    }
    let simulation_start = match &args.simulation_start {
        Some(text) => Some(Timestamp::parse(text).map_err(|e| e.to_string())?),
        None => None,
    };

    let started = std::time::Instant::now();
    // Bind the digest and the single netcrust handle to the same immutable file
    // revision: hold the hashed File open across netcrust::File::open and verify
    // file identity before & after opening and before publishing to cache.
    let (hashed_mesh_file, mesh_identity, mesh_digest) =
        pin_and_hash_mesh(&mesh_path)?;
    if let Some(want) = args.mesh_sha256.as_deref() {
        if mesh_digest != want {
            return Err(format!(
                "mesh {} is sha256 {mesh_digest}, expected {want}",
                mesh_path.display()
            ));
        }
    }
    let mesh_file = open_netcrust_from_pinned(&hashed_mesh_file, &mesh_path, &mesh_identity)?;
    let mesh = read_mesh_coordinates_from_file(&mesh_file, &mesh_path, mesh_digest)
        .map_err(|e| e.to_string())?;
    let mesh_seconds = started.elapsed().as_secs_f64();

    // Cache spacing (+ raw areaCell) and raw bdyMaskCell lazily in this single
    // open handle so each array is read at most once while preserving the exact
    // validation order and error wording for every window mode.
    let mut cached_spacing: Option<(rw_mpas::weights::MeshSpacing, Option<Vec<f64>>)> = None;
    let mut cached_bdy_raw: Option<Option<Vec<f64>>> = None;

    // The window is built AFTER the mesh, and the order is the point: a
    // derived window is a property OF the mesh, so it cannot be named before
    // the mesh has been read. The two fixed windows do not care when they are
    // built, and their geometry is untouched by the move.
    let window = if args.window == MESH_WINDOW {
        let (spacing, raw_area) =
            read_mesh_cell_spacing_and_area_from_file(&mesh_file, &mesh_path)
                .map_err(|e| e.to_string())?;
        if spacing.spacing_metres.len() != mesh.n_cells() {
            return Err(format!(
                "mesh {} carries {} cell centre(s) but {} spacing value(s); a window derived \
                 from mismatched arrays would pair one cell's position with another cell's \
                 resolution",
                mesh_path.display(),
                mesh.n_cells(),
                spacing.spacing_metres.len()
            ));
        }
        let raw_bdy = if mesh_file.variable("bdyMaskCell").is_some() {
            let mask = mesh_file
                .read_f64("bdyMaskCell")
                .map_err(|e| e.to_string())?;
            if mask.len() != mesh.n_cells()
                || mask.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 7.0 || v.fract() != 0.0)
            {
                return Err("bdyMaskCell must contain one finite integer ring 0..7 per cell".to_string());
            }
            Some(mask)
        } else {
            None
        };
        let is_regional = raw_bdy.as_ref().is_some_and(|m| m.iter().any(|&v| v > 0.0));
        let uniform_globe =
            !is_regional && Window::refined_region(&spacing.spacing_metres).is_err();
        let derived = if uniform_globe {
            Window::global_at_mesh_spacing(&spacing.spacing_metres)
        } else if is_regional {
            Window::regional_focus(
                &mesh.latitude_degrees,
                &mesh.longitude_degrees,
                &spacing.spacing_metres,
            )
        } else {
            Window::mesh_focus(
                &mesh.latitude_degrees,
                &mesh.longitude_degrees,
                &spacing.spacing_metres,
            )
        }
        .map_err(|e| e.to_string())?;
        eprintln!(
            "rw_mpas_convert: advisory: --window mesh derived from {} using {}: {}",
            mesh_path.display(),
            spacing.source.label(),
            derived.description()
        );
        cached_spacing = Some((spacing, raw_area));
        cached_bdy_raw = Some(raw_bdy);
        derived
    } else if args.window == GLOBAL_MESH_WINDOW
        || args.window.starts_with(REGION_SPEC_PREFIX)
        || args.window.starts_with(REGION_LATLON_SPEC_PREFIX)
    {
        let (spacing, raw_area) =
            read_mesh_cell_spacing_and_area_from_file(&mesh_file, &mesh_path)
                .map_err(|e| e.to_string())?;
        if spacing.spacing_metres.len() != mesh.n_cells() {
            return Err(format!(
                "mesh {} carries {} cell centre(s) but {} spacing value(s); a window sized \
                 from mismatched arrays would pair one cell's position with another cell's \
                 resolution",
                mesh_path.display(),
                mesh.n_cells(),
                spacing.spacing_metres.len()
            ));
        }
        let derived = if args.window == GLOBAL_MESH_WINDOW {
            Window::global_at_mesh_spacing(&spacing.spacing_metres)
        } else {
            Window::region_at_mesh_spacing(
                &args.window,
                &mesh.latitude_degrees,
                &mesh.longitude_degrees,
                &spacing.spacing_metres,
            )
        }
        .map_err(|e| e.to_string())?;
        eprintln!(
            "rw_mpas_convert: advisory: --window {} derived from {} using {}: {}",
            args.window,
            mesh_path.display(),
            spacing.source.label(),
            derived.description()
        );
        cached_spacing = Some((spacing, raw_area));
        derived
    } else {
        Window::named(&args.window).map_err(|e| e.to_string())?
    };

    let (footprint_spacing, raw_area_cell) = match cached_spacing {
        Some(pair) => pair,
        None => read_mesh_cell_spacing_and_area_from_file(&mesh_file, &mesh_path)
            .map_err(|e| e.to_string())?,
    };
    if footprint_spacing.spacing_metres.len() != mesh.n_cells() {
        return Err(format!(
            "mesh {} carries {} cell centre(s) but {} spacing value(s); a \
             footprint derived from mismatched arrays would mask one cell's \
             window points using another cell's resolution",
            mesh_path.display(),
            mesh.n_cells(),
            footprint_spacing.spacing_metres.len()
        ));
    }

    let boundary_rings: Option<Vec<i32>> = match cached_bdy_raw {
        Some(Some(raw)) => {
            let rings: Vec<i32> = raw.iter().map(|&v| v as i32).collect();
            if rings.iter().any(|&r| r > 0) { Some(rings) } else { None }
        }
        Some(None) => None,
        None => {
            if mesh_file.variable("bdyMaskCell").is_none() {
                None
            } else {
                let raw = mesh_file
                    .read_f64("bdyMaskCell")
                    .map_err(|e| rw_mpas::MpasError::from(e).to_string())?;
                if raw
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0.0 || *v > 7.0 || v.fract() != 0.0)
                {
                    return Err(format!(
                        "mesh {} bdyMaskCell holds a value that is not a ring 0..7; a boundary zone \
                         read from it would hide or draw the wrong cells",
                        mesh_path.display()
                    ));
                }
                let rings: Vec<i32> = raw.iter().map(|&v| v as i32).collect();
                if rings.iter().any(|&r| r > 0) { Some(rings) } else { None }
            }
        }
    };
    if !args.keep_boundary_zone {
        if let Some(ref rings) = boundary_rings {
            if rings.len() != mesh.n_cells() {
                return Err(format!(
                    "the boundary zone needs one bdyMaskCell per cell; got {} for {} cells",
                    rings.len(),
                    mesh.n_cells()
                ));
            }
        }
    }

    let want_product = args.remap == "product" || args.remap == "cells";
    // The k-d tree and the triangles are built before the cache is consulted: a cached map is checked against them
    // (remap.rs, the v3 cache), and a miss builds from the same ones. A mesh whose triangles cannot be read takes the
    // cold path, which reads them again at the same place as before and refuses with the same words.
    let tree_started = std::time::Instant::now();
    let tree = KdTree::build_from_mesh(&mesh);
    let tree_seconds = tree_started.elapsed().as_secs_f64();
    let mut topology_read: Option<rw_mpas::remap::MeshTopology> = if want_product {
        read_mesh_topology_from_file_with_area(&mesh_file, &mesh_path, mesh.n_cells(), raw_area_cell.as_deref()).ok()
    } else {
        None
    };
    let cache_expect = RemapCacheExpectation {
        window_name: &args.window,
        window: &window,
        remap_mode: &args.remap,
        keep_boundary_zone: args.keep_boundary_zone,
        footprint_factor: ON_MESH_SPACING_FACTOR,
        spacing_metres: &footprint_spacing.spacing_metres,
        boundary_rings: boundary_rings.as_deref(),
        tree: &tree,
        topology: topology_read.as_ref(),
        expect_product: want_product,
        expect_cells_flag: args.remap == "cells",
        expect_conservative_built: want_product,
    };
    let cache_key = remap_cache_key(
        &mesh.source_sha256,
        &args.window,
        &window.spec_json_compact(),
        &args.remap,
        args.keep_boundary_zone,
        ON_MESH_SPACING_FACTOR,
    );
    verify_open_mesh_unchanged(&hashed_mesh_file, &mesh_path, &mesh_identity)?;
    let cached_bundle = try_load_remap_cache(&cache_key, &mesh, &cache_expect);

    let (mut weights, off_mesh, boundary_zone_pair, cache_hit, cached_product_payload, cached_prod_load_s) =
        if let Some(bundle) = cached_bundle {
            (
                bundle.weights,
                bundle.off_mesh_points,
                bundle.boundary_zone,
                true,
                bundle.product,
                bundle.product_load_seconds,
            )
        } else {
            let weights_started = std::time::Instant::now();
            let mut w = build_weights_on(&mesh, &tree, &args.window, &window)
                .map_err(|e| e.to_string())?;
            w.build_seconds = weights_started.elapsed().as_secs_f64();
            let off_mesh = w
                .mark_footprint(&footprint_spacing.spacing_metres, ON_MESH_SPACING_FACTOR)
                .map_err(|e| e.to_string())?;
            let bdy = match boundary_rings.as_deref() {
                Some(rings) => {
                    let zone_cells = rings.iter().filter(|&&r| r > 0).count();
                    let hidden = if args.keep_boundary_zone {
                        0
                    } else {
                        w.mask_boundary_zone(rings).map_err(|e| e.to_string())?
                    };
                    Some((zone_cells, hidden))
                }
                None => None,
            };
            (w, off_mesh, bdy, false, None, 0.0)
        };
    // Both paths built the same tree first: it is part of the map's cost either way.
    weights.build_seconds += tree_seconds;
    let weights = weights;

    let boundary_zone = match boundary_zone_pair {
        Some((zone_cells, hidden)) => {
            println!(
                "BOUNDARY_ZONE\tzone_cells={zone_cells}\thidden_points={hidden}\tkept={}",
                args.keep_boundary_zone
            );
            format!(
                "{{\"rings\": \"1-7\", \"zone_cells\": {zone_cells}, \"hidden_points\": {hidden}, \"kept\": {}}}",
                args.keep_boundary_zone
            )
        }
        None => "null".to_string(),
    };
    let mesh_grid_label =
        rw_mpas::convert::grid_label(args.model_label.as_deref(), &footprint_spacing.spacing_metres);
    let grid_label = match &args.grid_label {
        None => mesh_grid_label.clone(),
        Some(text) => {
            let sampled: Vec<usize> = weights
                .cell_index
                .iter()
                .enumerate()
                .filter(|(i, c)| **c >= 0 && !weights.off_mesh.get(*i).copied().unwrap_or(false))
                .map(|(_, c)| *c as usize)
                .collect::<std::collections::BTreeSet<usize>>()
                .into_iter()
                .collect();
            let spacing =
                rw_mpas::convert::window_spacing_label(&footprint_spacing.spacing_metres, &sampled);
            let label = rw_mpas::convert::caller_grid_label(text, spacing.as_deref())?;
            println!("GRID_LABEL\t{label}\tmesh={}", mesh_grid_label.as_deref().unwrap_or("-"));
            Some(label)
        }
    };
    let spacing_stats = spacing_summary_km(&footprint_spacing.spacing_metres);
    println!(
        "WINDOW\t{}\t{}x{}\tcells={}",
        args.window,
        weights.ny,
        weights.nx,
        weights.n_cells
    );
    println!(
        "WEIGHTS\t{}\tbuild_s={:.3}\tmesh_read_s={:.3}\tmax_nn_km={:.3}\tmean_nn_km={:.3}",
        weights.weights_sha256,
        weights.build_seconds,
        mesh_seconds,
        weights.max_distance_km(),
        weights.mean_distance_km()
    );
    println!(
        "FOOTPRINT\toff_mesh_points={}\tof={}\ton_mesh_max_nn_km={:.3}\tfactor={:.1}",
        off_mesh,
        weights.ny * weights.nx,
        weights.max_on_mesh_distance_km(),
        ON_MESH_SPACING_FACTOR
    );

    let product = if want_product {
        let remap = if let Some(payload) = cached_product_payload {
            verify_open_mesh_unchanged(&hashed_mesh_file, &mesh_path, &mesh_identity)?;
            payload.into_remap(&weights, cached_prod_load_s)
        } else {
            let topology = match topology_read.take() {
                Some(t) => t,
                None => read_mesh_topology_from_file_with_area(
                    &mesh_file,
                    &mesh_path,
                    mesh.n_cells(),
                    raw_area_cell.as_deref(),
                )
                .map_err(|e| e.to_string())?,
            };
            verify_open_mesh_unchanged(&hashed_mesh_file, &mesh_path, &mesh_identity)?;
            let mut remap = ProductRemap::build_with_tree(
                &mesh,
                &topology,
                &footprint_spacing.spacing_metres,
                &weights,
                &tree,
            )
            .map_err(|e| e.to_string())?;
            remap.cells = args.remap == "cells";
            verify_open_mesh_unchanged(&hashed_mesh_file, &mesh_path, &mesh_identity)?;
            save_remap_cache(
                &cache_key,
                &args.remap,
                args.keep_boundary_zone,
                &weights,
                Some(&remap),
            );
            remap
        };
        println!(
            "REMAP\t{}\t{}\tbuild_s={:.3}\tlinear_contained={}\tlinear_widened={}\tlinear_clamped={}\tsamples_per_pixel={}..{}",
            args.remap,
            remap.sha256,
            remap.build_seconds,
            remap.linear.contained,
            remap.linear.widened,
            remap.linear.clamped,
            remap.conservative.samples_min,
            remap.conservative.samples_max
        );
        Some(remap)
    } else {
        verify_open_mesh_unchanged(&hashed_mesh_file, &mesh_path, &mesh_identity)?;
        if !cache_hit {
            save_remap_cache(
                &cache_key,
                &args.remap,
                args.keep_boundary_zone,
                &weights,
                None,
            );
        }
        None
    };
    drop(topology_read);
    drop(tree);

    // One frame: what it prints, in order, and its receipt record.  Frames
    // share only read-only state (the mesh, the weights, the remap), so
    // --jobs converts several at a time; results are consumed in --history
    // order, so stdout and the receipt do not depend on which finished first.
    // The init's fields are the same for every frame: hash and read the init
    // once (read_init_fields names the 419 GB-per-view breakage this removes).
    let init_fields = match args.init.as_deref() {
        Some(path) => Some(
            read_init_fields(path, args.init_sha256.as_deref()).map_err(|e| e.to_string())?,
        ),
        None => None,
    };
    let terrain_authority = args.terrain_authority.as_deref()
        .map(|path|TerrainAuthority::read(path,&weights).map(std::sync::Arc::new))
        .transpose().map_err(|e|e.to_string())?;
    let convert_one = |history: &PathBuf| -> Result<(Vec<String>, String), String> {
        let mut lines: Vec<String> = Vec::new();
        let frame = read_history_on_open_mesh_with_field_set(
            history,
            init_fields.as_ref(),
            None,
            None,
            Some(&mesh),
            Some(&mesh_file),
            &args.field_set,
        )
        .map_err(|e| e.to_string())?;
        verify_open_mesh_unchanged(&hashed_mesh_file, &mesh_path, &mesh_identity)?;
        let (dlat, dlon) =
            assert_mesh_agrees(&frame, &mesh, 1.0e-4).map_err(|e| e.to_string())?;
        // A split-stream history (RRFS-MPAS) took its centres from --mesh and
        // fields from its diag stream: said on stderr and in the receipt,
        // and only for such a frame, so MPAS-A receipts are unchanged.
        let split_json = match &frame.split {
            None => String::new(),
            Some(split) => {
                eprintln!(
                    "rw_mpas_convert: advisory: history {} carries no cell centres; they are                      the mesh's {} (static fields agreeing cell for cell: {}); {} field(s)                      from the diag stream {}: {}",
                    history.display(),
                    split.coordinates_path.display(),
                    if split.agreed_static_fields.is_empty() {
                        "none".to_string()
                    } else {
                        split.agreed_static_fields.join(", ")
                    },
                    split.diag_fields.len(),
                    split
                        .diag_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "(none beside it)".to_string()),
                    split.diag_fields.join(", ")
                );
                format!(
                    ", \"split_streams\": {{\"cell_centres_from\": \"{}\", \"cell_centres_sha256\": \"{}\", \"agreed_static_fields\": [{}], \"diag\": {}, \"diag_sha256\": {}, \"diag_fields\": [{}]}}",
                    json_escape(&split.coordinates_path.display().to_string()),
                    split.coordinates_sha256,
                    split
                        .agreed_static_fields
                        .iter()
                        .map(|n| format!("\"{n}\""))
                        .collect::<Vec<_>>()
                        .join(", "),
                    match &split.diag_path {
                        Some(p) => format!("\"{}\"", json_escape(&p.display().to_string())),
                        None => "null".to_string(),
                    },
                    match &split.diag_sha256 {
                        Some(d) => format!("\"{d}\""),
                        None => "null".to_string(),
                    },
                    split
                        .diag_fields
                        .iter()
                        .map(|n| format!("\"{n}\""))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
        };
        // A history with its own centres completed from its diag stream
        // (MPAS-A's output stream carries no refl10cm_max): named in the
        // receipt, and only for such a frame.
        let split_json = match &frame.companion_diag {
            None => split_json,
            Some(diag) => format!(
                "{split_json}, \"diag_stream\": {{\"diag\": \"{}\", \"diag_sha256\": {}, \"diag_fields\": [{}]}}",
                json_escape(&diag.path.display().to_string()),
                match &diag.sha256 {
                    Some(d) => format!("\"{d}\""),
                    None => "null".to_string(),
                },
                diag.fields.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", ")
            ),
        };
        let stamp = frame.valid_time.label().replace(':', "_");
        let destination = Path::new(&out_dir).join(format!("{}_{stamp}", args.prefix));
        let options = ConvertOptions {
            simulation_start,
            field_set: args.field_set.clone(),
            format: args.format,
            clobber: args.clobber,
            model_label: args.model_label.clone(),
            grid_label: grid_label.clone(),
            terrain_authority: terrain_authority.clone(),
            ..ConvertOptions::default()
        };
        let emitted = match &product {
            Some(remap) => convert_frame_remapped(&frame, remap, &destination, &options),
            None => convert_frame(&frame, &weights, &destination, &options),
        }
        .map_err(|e| e.to_string())?;
        // The accumulation budget: the window's integral of total
        // precipitation against the mesh's own sum(value * areaCell).
        let mut budget_json = "null".to_string();
        if let Some(remap) = &product {
            if let (Some((rc, 1)), Some((rnc, 1))) = (
                frame.fields.get("RAINC").map(|(v, l)| (v, *l)),
                frame.fields.get("RAINNC").map(|(v, l)| (v, *l)),
            ) {
                let total: Vec<f32> = rc.iter().zip(rnc.iter()).map(|(a, b)| a + b).collect();
                let remapped = remap.conservative.gather(&total, 1);
                let (mesh_integral, grid_integral, covered) =
                    remap.conservative.budget(&total, &remap.area_unit, &remapped);
                // The two integrals are the same water only when the window
                // holds the whole mesh; a regional window holds part of it,
                // and its difference from the mesh total is geography, not
                // remap error, so no relative difference is claimed there.
                let whole = (covered - 1.0).abs() <= 1.0e-3;
                let rel = if !whole {
                    None
                } else if mesh_integral != 0.0 {
                    Some(grid_integral / mesh_integral - 1.0)
                } else {
                    Some(0.0)
                };
                let rel_text = match rel {
                    Some(v) => format!("{v:.3e}"),
                    None => "n/a(partial-window)".to_string(),
                };
                lines.push(format!(
                    "BUDGET\t{}\tRAINC+RAINNC\tmesh={:.9e}\tgrid={:.9e}\trel={}\tcovered={:.9}",
                    frame.valid_time.label(),
                    mesh_integral,
                    grid_integral,
                    rel_text,
                    covered
                ));
                budget_json = format!(
                    "{{\"field\": \"RAINC+RAINNC\", \"mesh_integral_unit_sphere_mm\": {mesh_integral:e}, \"grid_integral_unit_sphere_mm\": {grid_integral:e}, \"relative_difference\": {}, \"covered_mesh_area_fraction\": {covered}}}",
                    match rel {
                        Some(v) => format!("{v:e}"),
                        None => "null".to_string(),
                    }
                );
            }
        }
        lines.push(format!(
            "CONVERTED\t{}\t{:.3}s\t{} bytes\t{} written\t{} absent",
            emitted.path.display(),
            emitted.seconds,
            emitted.bytes,
            emitted.written.len(),
            emitted.absent.len()
        ));
        // The receipt's output digest is the OUTPUT's.  It was the history's
        // digest written a second time under this name, so a consumer that
        // verified the frame it was handed against the receipt refused
        // every frame the converter had just written.
        let output_sha256 = sha256_file(&emitted.path).map_err(|e| e.to_string())?;
        let record = format!(
            "{{\"output\": \"{}\", \"output_sha256\": \"{}\", \"output_bytes\": {}, \"valid_time\": \"{}\", \"simulation_start\": \"{}\", \"lead_seconds\": {}, \"convert_seconds\": {}, \"history_sha256\": \"{}\", \"init_sha256\": \"{}\", \"max_latitude_error_degrees\": {:e}, \"max_longitude_error_degrees\": {:e}, \"written_variables\": [{}], \"absent_wrf_fields\": [{}], \"record_planes\": {}, \"planes_not_kept\": [{}], \"precipitation_budget\": {}{}}}",
            json_escape(&emitted.path.display().to_string()),
            output_sha256,
            emitted.bytes,
            emitted.valid_time.iso(),
            emitted.simulation_start.iso(),
            emitted.lead_seconds,
            emitted.seconds,
            frame.history_sha256,
            frame.init_sha256.clone().unwrap_or_default(),
            dlat,
            dlon,
            emitted
                .written
                .iter()
                .map(|n| format!("\"{n}\""))
                .collect::<Vec<_>>()
                .join(", "),
            emitted
                .absent
                .iter()
                .map(|n| format!("\"{n}\""))
                .collect::<Vec<_>>()
                .join(", "),
            frame.passthrough.len(),
            frame
                .not_kept
                .iter()
                .map(|line| format!("\"{}\"", json_escape(line)))
                .collect::<Vec<_>>()
                .join(", "),
            budget_json,
            split_json,
        );
        for line in &frame.not_kept {
            lines.push(format!("NOT-KEPT\t{}\t{line}", emitted.path.display()));
        }
        Ok((lines, record))
    };
    let jobs = if args.jobs > 0 { args.jobs } else { auto_frame_jobs(&args.history) };
    let mut records: Vec<String> = Vec::new();
    for chunk in args.history.chunks(jobs.max(1)) {
        let done: Vec<Result<(Vec<String>, String), String>> = if chunk.len() == 1 {
            vec![convert_one(&chunk[0])]
        } else {
            use rayon::prelude::*;
            chunk.par_iter().map(&convert_one).collect()
        };
        for result in done {
            let (lines, record) = result?;
            for line in lines {
                println!("{line}");
            }
            records.push(record);
        }
    }

    if let Some(path) = &args.json {
        let body = format!(
            "{{\n  \"schema\": \"{}\",\n  \"engine\": \"rw-mpas {} (rust)\",\n  \"product_remap\": {},\n  \"boundary_zone\": {},\n  \"window\": \"{}\",\n  \"window_spec\": {},\n  \"window_description\": \"{}\",\n  \"grid_label\": {},\n  \"mesh_spacing_km\": {},\n  \"mesh_sha256\": \"{}\",\n  \"weights_sha256\": \"{}\",\n  \"resample_method\": \"{}\",\n  \"field_set\": \"{}\",\n  \"weights_build_seconds\": {},\n  \"frames\": [\n    {}\n  ]\n}}\n",
            rw_mpas::convert::BRIDGE_SCHEMA,
            env!("CARGO_PKG_VERSION"),
            product.as_ref().map(|r| r.summary_json()).unwrap_or_else(|| "null".to_string()),
            boundary_zone,
            json_escape(&args.window),
            window.spec_json(),
            json_escape(window.description()),
            {
                let quoted = |label: &Option<String>| match label {
                    Some(label) => format!("\"{}\"", json_escape(label)),
                    None => "null".to_string(),
                };
                // The mesh's own label rides beside a caller's only when one was
                // given, so a receipt without --grid-label is byte-identical.
                if args.grid_label.is_some() {
                    format!("{},\n  \"mesh_grid_label\": {}", quoted(&grid_label), quoted(&mesh_grid_label))
                } else {
                    quoted(&grid_label)
                }
            },
            spacing_stats,
            weights.mesh_sha256,
            weights.weights_sha256,
            if product.is_some() { rw_mpas::remap::PRODUCT_REMAP_METHOD } else { rw_mpas::weights::RESAMPLE_METHOD },
            args.field_set,
            weights.build_seconds,
            records.join(",\n    ")
        );
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, body).map_err(|e| e.to_string())?;
        println!("REPORT\t{}", path.display());
    }
    println!(
        "FINISHED\tframes={}\telapsed_s={:.3}",
        args.history.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `KEEP_TIMING stage=<name> wall_s=<x> cpu_s=<y> rss_gb=<z>`: the line the store bench parses, CPU and peak RSS of
/// this process so far.
fn keep_timing(stage: &str, wall_s: f64) {
    let (cpu_s, rss_gb) = process_usage();
    println!("KEEP_TIMING stage={stage} wall_s={wall_s:.3} cpu_s={cpu_s:.2} rss_gb={rss_gb:.3}");
}

#[cfg(unix)]
fn process_usage() -> (f64, f64) {
    // /proc/self/stat utime+stime (clock ticks) and /proc/self/status VmHWM (kB): no libc binding needed.
    let ticks = 100.0;
    let cpu = std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let after = s.rsplit_once(')')?.1;
            let fields: Vec<&str> = after.split_whitespace().collect();
            let utime: f64 = fields.get(11)?.parse().ok()?;
            let stime: f64 = fields.get(12)?.parse().ok()?;
            Some((utime + stime) / ticks)
        })
        .unwrap_or(-1.0);
    let rss = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
            let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
            Some(kb / 1024.0 / 1024.0)
        })
        .unwrap_or(-1.0);
    (cpu, rss)
}

#[cfg(not(unix))]
fn process_usage() -> (f64, f64) {
    (-1.0, -1.0)
}

/// `--views`: every selected view of a store plan from one read of each history.
///
/// THE COST THIS REMOVES (hex store keep, 27 Nov 2026): the store converted each view of each hour in its own
/// process, so every view read the mesh five times, rebuilt its k-d tree, spacing, rings, triangles and conservative
/// weights, and read and hashed the whole history: 2 x 13.5 GB a view at 15 km, ten reads of 3.4 GB an hour on the
/// variable mesh. Here the mesh is read and its tree built once a call, each view's maps once a call, the init once,
/// and each history once (hashed once beside the read, because every frame carries the digest). Under `--remap
/// cells` no conservative weights are built (`ProductRemap::cells_only`); the frames' variables are the same words as
/// one call a view, which `BUILD-A.md` proves view by view.
fn run_views(args: Args, selection: &str) -> Result<(), String> {
    use rw_mpas::keep::maps::{plan_views, prepare_view, MeshParts};
    use rw_mpas::history::{read_history_with, HistoryRead};
    use rw_mpas::remap::ProductRemap;
    use rayon::prelude::*;

    if args.terrain_authority.is_some() || args.grid_label.is_some() || args.window != "focus" {
        return Err("--views takes each view's window and grid label from --plan; --window, --grid-label and \
                    --terrain-authority belong to a single-view call"
            .to_string());
    }
    if !matches!(args.remap.as_str(), "cells" | "product") {
        return Err(format!(
            "--views converts a store's views, which keep --remap cells (or product, by name); --remap {} is not one",
            args.remap
        ));
    }
    let plan_path = args.plan.clone().ok_or("--views needs --plan VIEWS.json (or the store's index.json)")?;
    let mesh_path = args.mesh.clone().ok_or("--mesh is required")?;
    let out_dir = args.out_dir.clone().ok_or("--out-dir is required")?;
    if args.history.is_empty() {
        return Err("--history is required".to_string());
    }
    let simulation_start = match &args.simulation_start {
        Some(text) => Some(Timestamp::parse(text).map_err(|e| e.to_string())?),
        None => None,
    };
    let started = std::time::Instant::now();
    let plan_bytes =
        std::fs::read(&plan_path).map_err(|e| format!("read {}: {e}", plan_path.display()))?;
    let plan: serde_json::Value = serde_json::from_slice(&plan_bytes)
        .map_err(|e| format!("parse {}: {e}", plan_path.display()))?;
    let planned = plan_views(&plan).map_err(|e| e.to_string())?;
    let chosen: Vec<_> = if selection == "all" {
        planned
    } else {
        let names: Vec<&str> = selection.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        let mut out = Vec::new();
        for name in &names {
            match planned.iter().find(|v| v.name == *name) {
                Some(view) => out.push(view.clone()),
                None => {
                    return Err(format!(
                        "--views names {name}, which {} does not plan (it plans {})",
                        plan_path.display(),
                        planned.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", ")
                    ))
                }
            }
        }
        if out.is_empty() {
            return Err("--views names no view".to_string());
        }
        out
    };

    // The mesh, once.
    let parts = MeshParts::read(&mesh_path, args.mesh_sha256.as_deref()).map_err(|e| e.to_string())?;
    keep_timing("mesh-read", parts.read_seconds);
    // Each view's maps, once a call, side by side.
    let prep_started = std::time::Instant::now();
    let prepared: Vec<_> = chosen
        .par_iter()
        .map(|v| {
            prepare_view(&parts, &v.name, &v.window, Some(v.grid_label.clone()), v.role.clone(), args.keep_boundary_zone)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    keep_timing("views-prepare", prep_started.elapsed().as_secs_f64());
    let mesh_grid_label = rw_mpas::convert::grid_label(args.model_label.as_deref(), &parts.spacing.spacing_metres);
    let spacing_stats = spacing_summary_km(&parts.spacing.spacing_metres);

    // The remap of each view: the cells remap from the triangles already built, or the product remap by name.
    let remap_started = std::time::Instant::now();
    let (views, bound_linears): (
        Vec<(rw_mpas::keep::maps::PreparedView, f64)>,
        Vec<rw_mpas::remap::BoundLinear>,
    ) = prepared
        .into_iter()
        .map(|mut view| {
            let bound = view.take_bound_linear();
            ((view, 0.0), bound)
        })
        .unzip();
    let remaps: Vec<ProductRemap<'_>> = views
        .par_iter()
        .zip(bound_linears.into_par_iter())
        .map(|((view, _), bound)| -> Result<ProductRemap<'_>, String> {
            if args.remap == "cells" {
                Ok(ProductRemap::cells_only(
                    view.weights(),
                    bound.into_inner(),
                    parts.topology.area_unit.clone(),
                    view.seconds,
                ))
            } else {
                ProductRemap::build_with_bound_linear(
                    &parts.coords,
                    &parts.topology,
                    &parts.spacing.spacing_metres,
                    view.weights(),
                    &parts.tree,
                    bound,
                )
                .map_err(|e| e.to_string())
            }
        })
        .collect::<Result<_, _>>()?;
    keep_timing("views-remap", remap_started.elapsed().as_secs_f64());
    for ((view, _), remap) in views.iter().zip(remaps.iter()) {
        let name = &view.name;
        if let Some((zone_cells, hidden)) = view.boundary_zone {
            println!(
                "VIEW\t{name}\tBOUNDARY_ZONE\tzone_cells={zone_cells}\thidden_points={hidden}\tkept={}",
                args.keep_boundary_zone
            );
        }
        if let Some(label) = &view.grid_label {
            println!("VIEW\t{name}\tGRID_LABEL\t{label}\tmesh={}", mesh_grid_label.as_deref().unwrap_or("-"));
        }
        let w = view.weights();
        println!("VIEW\t{name}\tWINDOW\t{}\t{}x{}\tcells={}", view.window_spec, w.ny, w.nx, w.n_cells);
        println!(
            "VIEW\t{name}\tWEIGHTS\t{}\tbuild_s={:.3}\tmesh_read_s={:.3}\tmax_nn_km={:.3}\tmean_nn_km={:.3}",
            w.weights_sha256,
            w.build_seconds,
            parts.read_seconds,
            w.max_distance_km(),
            w.mean_distance_km()
        );
        println!(
            "VIEW\t{name}\tFOOTPRINT\toff_mesh_points={}\tof={}\ton_mesh_max_nn_km={:.3}\tfactor={:.1}",
            view.off_mesh_points,
            w.ny * w.nx,
            w.max_on_mesh_distance_km(),
            rw_mpas::weights::ON_MESH_SPACING_FACTOR
        );
        println!(
            "VIEW\t{name}\tREMAP\t{}\t{}\tbuild_s={:.3}\tlinear_contained={}\tlinear_widened={}\tlinear_clamped={}\tsamples_per_pixel={}..{}",
            args.remap,
            remap.sha256,
            remap.build_seconds,
            remap.linear.contained,
            remap.linear.widened,
            remap.linear.clamped,
            remap.conservative.samples_min,
            remap.conservative.samples_max
        );
    }

    let init_started = std::time::Instant::now();
    let init_fields = match args.init.as_deref() {
        Some(path) => Some(read_init_fields(path, args.init_sha256.as_deref()).map_err(|e| e.to_string())?),
        None => None,
    };
    keep_timing("init-read", init_started.elapsed().as_secs_f64());

    let mut records: Vec<Vec<String>> = vec![Vec::new(); views.len()];
    for history in &args.history {
        let read_started = std::time::Instant::now();
        let frame = read_history_with(
            history,
            init_fields.as_ref(),
            None,
            Some(&parts.coords),
            &args.field_set,
            &HistoryRead { hash: !args.no_history_digest, ..HistoryRead::default() },
        )
        .map_err(|e| e.to_string())?;
        let (dlat, dlon) = assert_mesh_agrees(&frame, &parts.coords, 1.0e-4).map_err(|e| e.to_string())?;
        keep_timing("history-read", read_started.elapsed().as_secs_f64());
        let split_json = split_receipt(&frame, history);
        let stamp = frame.valid_time.label().replace(':', "_");
        // Views in flight at once: each holds up to eight gridded fields of its own; the frame is shared.
        let max_levels = frame.fields.values().map(|(_, l)| *l).max().unwrap_or(1).max(1);
        let jobs = if args.view_jobs > 0 {
            args.view_jobs
        } else {
            let largest = views.iter().map(|(v, _)| v.weights().nx * v.weights().ny).max().unwrap_or(1);
            // eight slabs with their staggered copies and the radar winds: about 12 field-planes of the largest view
            // (measured at 15 km: 18 GB a view in flight beside the 22.7 GB hour)
            let per_view = (largest as u64) * (max_levels as u64) * 4 * 12 + (256u64 << 20);
            let by_memory = rw_host_memory::available_bytes()
                .map(|a| ((a / 2) / per_view.max(1)).max(1) as usize)
                .unwrap_or(1);
            let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            views.len().min(by_memory).min(cores).max(1)
        };
        let write_started = std::time::Instant::now();
        let order: Vec<usize> = (0..views.len()).collect();
        type Converted = (Vec<String>, rw_mpas::convert::EmittedFrame, String);
        let mut done: Vec<(usize, Result<(Vec<String>, String), String>)> = Vec::new();
        // Each frame's receipt digest is taken on a thread of its own while the next views convert (a 15 km frame is
        // 9.8 GB: hashing it in line held the next view back by about 11 s).
        std::thread::scope(|scope| {
        let mut pending = Vec::new();
        for chunk in order.chunks(jobs) {
            let results: Vec<(usize, Result<Converted, String>)> = chunk
                .par_iter()
                .map(|&i| {
                    let (view, _) = &views[i];
                    let remap = &remaps[i];
                    let destination = out_dir.join(&view.name).join(format!("{}_{stamp}", args.prefix));
                    let options = ConvertOptions {
                        simulation_start,
                        field_set: args.field_set.clone(),
                        format: args.format,
                        clobber: args.clobber,
                        model_label: args.model_label.clone(),
                        grid_label: view.grid_label.clone(),
                        ..ConvertOptions::default()
                    };
                    let result = (|| -> Result<Converted, String> {
                        let emitted = convert_frame_remapped(&frame, remap, &destination, &options)
                            .map_err(|e| e.to_string())?;
                        let mut lines = vec![format!(
                            "CONVERTED\t{}\t{:.3}s\t{} bytes\t{} written\t{} absent",
                            emitted.path.display(),
                            emitted.seconds,
                            emitted.bytes,
                            emitted.written.len(),
                            emitted.absent.len()
                        )];
                        let budget_json = budget_receipt(&frame, remap, &mut lines);
                        Ok((lines, emitted, budget_json))
                    })();
                    (i, result)
                })
                .collect();
            for (i, result) in results {
                match result {
                    Ok((lines, emitted, budget_json)) => {
                        let path = emitted.path.clone();
                        let digest = scope.spawn(move || sha256_file(&path).map_err(|e| e.to_string()));
                        pending.push((i, lines, emitted, budget_json, digest));
                    }
                    Err(e) => done.push((i, Err(e))),
                }
            }
        }
        for (i, mut lines, emitted, budget_json, digest) in pending {
            let result = match digest.join() {
                Ok(Ok(output_sha256)) => {
                    let record =
                        frame_record(&emitted, &output_sha256, &frame, dlat, dlon, &budget_json, &split_json);
                    for line in &frame.not_kept {
                        lines.push(format!("NOT-KEPT\t{}\t{line}", emitted.path.display()));
                    }
                    Ok((lines, record))
                }
                Ok(Err(e)) => Err(e),
                Err(_) => Err("the frame digest thread panicked".to_string()),
            };
            done.push((i, result));
        }
        });
        done.sort_by_key(|(i, _)| *i);
        for (i, result) in done {
            let (lines, record) = result.map_err(|e| format!("view {}: {e}", views[i].0.name))?;
            for line in lines {
                println!("VIEW\t{}\t{line}", views[i].0.name);
            }
            records[i].push(record);
        }
        keep_timing("frames-write", write_started.elapsed().as_secs_f64());
    }

    // One receipt a view, in the single-view schema, beside its frames.
    for (i, (view, _)) in views.iter().enumerate() {
        let remap = &remaps[i];
        let path = out_dir.join(&view.name).join("convert.json");
        let boundary_zone = match view.boundary_zone {
            Some((zone_cells, hidden)) => format!(
                "{{\"rings\": \"1-7\", \"zone_cells\": {zone_cells}, \"hidden_points\": {hidden}, \"kept\": {}}}",
                args.keep_boundary_zone
            ),
            None => "null".to_string(),
        };
        let quoted = |label: &Option<String>| match label {
            Some(label) => format!("\"{}\"", json_escape(label)),
            None => "null".to_string(),
        };
        let body = format!(
            "{{\n  \"schema\": \"{}\",\n  \"engine\": \"rw-mpas {} (rust)\",\n  \"product_remap\": {},\n  \"boundary_zone\": {},\n  \"window\": \"{}\",\n  \"window_spec\": {},\n  \"window_description\": \"{}\",\n  \"grid_label\": {},\n  \"mesh_grid_label\": {},\n  \"mesh_spacing_km\": {},\n  \"mesh_sha256\": \"{}\",\n  \"weights_sha256\": \"{}\",\n  \"resample_method\": \"{}\",\n  \"field_set\": \"{}\",\n  \"weights_build_seconds\": {},\n  \"view\": \"{}\",\n  \"frames\": [\n    {}\n  ]\n}}\n",
            rw_mpas::convert::BRIDGE_SCHEMA,
            env!("CARGO_PKG_VERSION"),
            remap.summary_json(),
            boundary_zone,
            json_escape(&view.window_spec),
            view.window.spec_json(),
            json_escape(view.window.description()),
            quoted(&view.grid_label),
            quoted(&mesh_grid_label),
            spacing_stats,
            view.weights().mesh_sha256,
            view.weights().weights_sha256,
            rw_mpas::remap::PRODUCT_REMAP_METHOD,
            args.field_set,
            view.weights().build_seconds,
            json_escape(&view.name),
            records[i].join(",\n    ")
        );
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, body).map_err(|e| e.to_string())?;
        println!("VIEW\t{}\tREPORT\t{}", view.name, path.display());
    }
    if let Some(path) = &args.json {
        // The call's own record: which views, where their receipts are.
        let body = format!(
            "{{\n  \"schema\": \"rw-mpas.convert-views/v1\",\n  \"plan\": \"{}\",\n  \"plan_sha256\": \"{}\",\n  \"views\": [{}],\n  \"frames\": {},\n  \"elapsed_s\": {:.3}\n}}\n",
            json_escape(&plan_path.display().to_string()),
            rw_mpas::keep::maps::sha256_hex(&plan_bytes),
            views
                .iter()
                .map(|(v, _)| format!(
                    "{{\"name\": \"{}\", \"receipt\": \"{}\"}}",
                    json_escape(&v.name),
                    json_escape(&out_dir.join(&v.name).join("convert.json").display().to_string())
                ))
                .collect::<Vec<_>>()
                .join(", "),
            args.history.len(),
            started.elapsed().as_secs_f64()
        );
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, body).map_err(|e| e.to_string())?;
        println!("REPORT\t{}", path.display());
    }
    keep_timing("convert-total", started.elapsed().as_secs_f64());
    println!(
        "FINISHED\tframes={}\tviews={}\telapsed_s={:.3}",
        args.history.len(),
        views.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The receipt's `split_streams` / `diag_stream` members, as the single-view route writes them (and its advisory).
fn split_receipt(frame: &MpasFrame, history: &Path) -> String {
    let split_json = match &frame.split {
        None => String::new(),
        Some(split) => {
            eprintln!(
                "rw_mpas_convert: advisory: history {} carries no cell centres; they are the mesh's {} (static \
                 fields agreeing cell for cell: {}); {} field(s) from the diag stream {}: {}",
                history.display(),
                split.coordinates_path.display(),
                if split.agreed_static_fields.is_empty() {
                    "none".to_string()
                } else {
                    split.agreed_static_fields.join(", ")
                },
                split.diag_fields.len(),
                split
                    .diag_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "(none beside it)".to_string()),
                split.diag_fields.join(", ")
            );
            format!(
                ", \"split_streams\": {{\"cell_centres_from\": \"{}\", \"cell_centres_sha256\": \"{}\", \"agreed_static_fields\": [{}], \"diag\": {}, \"diag_sha256\": {}, \"diag_fields\": [{}]}}",
                json_escape(&split.coordinates_path.display().to_string()),
                split.coordinates_sha256,
                split.agreed_static_fields.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", "),
                match &split.diag_path {
                    Some(p) => format!("\"{}\"", json_escape(&p.display().to_string())),
                    None => "null".to_string(),
                },
                match &split.diag_sha256 {
                    Some(d) => format!("\"{d}\""),
                    None => "null".to_string(),
                },
                split.diag_fields.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", ")
            )
        }
    };
    match &frame.companion_diag {
        None => split_json,
        Some(diag) => format!(
            "{split_json}, \"diag_stream\": {{\"diag\": \"{}\", \"diag_sha256\": {}, \"diag_fields\": [{}]}}",
            json_escape(&diag.path.display().to_string()),
            match &diag.sha256 {
                Some(d) => format!("\"{d}\""),
                None => "null".to_string(),
            },
            diag.fields.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// The precipitation budget, only when the remap built its conservative weights (the product remap).
fn budget_receipt(frame: &MpasFrame, remap: &rw_mpas::remap::ProductRemap<'_>, lines: &mut Vec<String>) -> String {
    if !remap.conservative_built {
        return "null".to_string();
    }
    let (Some((rc, 1)), Some((rnc, 1))) = (
        frame.fields.get("RAINC").map(|(v, l)| (v, *l)),
        frame.fields.get("RAINNC").map(|(v, l)| (v, *l)),
    ) else {
        return "null".to_string();
    };
    let total: Vec<f32> = rc.iter().zip(rnc.iter()).map(|(a, b)| a + b).collect();
    let remapped = remap.conservative.gather(&total, 1);
    let (mesh_integral, grid_integral, covered) = remap.conservative.budget(&total, &remap.area_unit, &remapped);
    let whole = (covered - 1.0).abs() <= 1.0e-3;
    let rel = if !whole {
        None
    } else if mesh_integral != 0.0 {
        Some(grid_integral / mesh_integral - 1.0)
    } else {
        Some(0.0)
    };
    let rel_text = match rel {
        Some(v) => format!("{v:.3e}"),
        None => "n/a(partial-window)".to_string(),
    };
    lines.push(format!(
        "BUDGET\t{}\tRAINC+RAINNC\tmesh={:.9e}\tgrid={:.9e}\trel={}\tcovered={:.9}",
        frame.valid_time.label(),
        mesh_integral,
        grid_integral,
        rel_text,
        covered
    ));
    format!(
        "{{\"field\": \"RAINC+RAINNC\", \"mesh_integral_unit_sphere_mm\": {mesh_integral:e}, \"grid_integral_unit_sphere_mm\": {grid_integral:e}, \"relative_difference\": {}, \"covered_mesh_area_fraction\": {covered}}}",
        match rel {
            Some(v) => format!("{v:e}"),
            None => "null".to_string(),
        }
    )
}

/// One frame's receipt record, in the single-view schema.
fn frame_record(
    emitted: &rw_mpas::convert::EmittedFrame,
    output_sha256: &str,
    frame: &MpasFrame,
    dlat: f64,
    dlon: f64,
    budget_json: &str,
    split_json: &str,
) -> String {
    format!(
        "{{\"output\": \"{}\", \"output_sha256\": \"{}\", \"output_bytes\": {}, \"valid_time\": \"{}\", \"simulation_start\": \"{}\", \"lead_seconds\": {}, \"convert_seconds\": {}, \"history_sha256\": \"{}\", \"init_sha256\": \"{}\", \"max_latitude_error_degrees\": {:e}, \"max_longitude_error_degrees\": {:e}, \"written_variables\": [{}], \"absent_wrf_fields\": [{}], \"record_planes\": {}, \"planes_not_kept\": [{}], \"precipitation_budget\": {}{}}}",
        json_escape(&emitted.path.display().to_string()),
        output_sha256,
        emitted.bytes,
        emitted.valid_time.iso(),
        emitted.simulation_start.iso(),
        emitted.lead_seconds,
        emitted.seconds,
        frame.history_sha256,
        frame.init_sha256.clone().unwrap_or_default(),
        dlat,
        dlon,
        emitted.written.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", "),
        emitted.absent.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", "),
        frame.passthrough.len(),
        frame.not_kept.iter().map(|line| format!("\"{}\"", json_escape(line))).collect::<Vec<_>>().join(", "),
        budget_json,
        split_json,
    )
}

/// Frames converted at a time when --jobs is not given: every frame, up to the
/// cores, and no more than half the available host memory holds at about
/// twice each history file's size (its fields as read, plus the plane being
/// written).
fn auto_frame_jobs(history: &[PathBuf]) -> usize {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let largest = history
        .iter()
        .filter_map(|path| std::fs::metadata(path).ok())
        .map(|meta| meta.len())
        .max()
        .unwrap_or(0);
    let per_frame = largest.saturating_mul(2).saturating_add(256 << 20);
    let by_memory = match rw_host_memory::available_bytes() {
        Some(available) => ((available / 2) / per_frame.max(1)).max(1) as usize,
        None => 1,
    };
    history.len().min(cores).min(by_memory).clamp(1, 64)
}

fn main() -> ExitCode {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if argv.iter().any(|a| a == "--abi") {
        println!("{ABI}");
        return ExitCode::SUCCESS;
    }
    if argv.is_empty() {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rw_mpas_convert: {message}");
            ExitCode::FAILURE
        }
    }
}
