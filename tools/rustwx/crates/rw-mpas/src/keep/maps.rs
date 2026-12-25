//! The store's maps: everything about the mesh and its views that does not change between hours, built once per
//! store and read back every hour.
//!
//! `STORE/maps/` holds `maps.json` (this module's record: the mesh, the plan, each view's files) and, per view,
//! `<view>.cells.u32` (the cell each grid point takes, [`OFF_POINT`] where the point is off the mesh or in a
//! limited-area mesh's boundary zone), `<view>.linear.bin` (the three cells and three f32 weights of each point's
//! triangle, for the fields the cells remap takes linearly) and `<view>.xlat.f32` / `<view>.xlong.f32` (the frame's
//! XLAT and XLONG). `cells.latlon.f64` holds the mesh's cell centres in degrees, as the converter reads them.
//!
//! Every per-view array is built by [`prepare_view`], the same function `rw_mpas_convert --views` converts through,
//! so a map and a work frame cannot disagree about where a cell lands.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::KeepError;
use crate::remap::{build_linear, read_mesh_topology, LinearWeights, MeshTopology};
use crate::weights::{
    build_weights_on, read_boundary_rings, read_mesh_cell_spacing, read_mesh_coordinates, unit_vector, KdTree,
    MeshCoordinates, MeshSpacing, NearestCellWeights, ON_MESH_SPACING_FACTOR,
};
use crate::window::{ProjAttr, Window, GLOBAL_MESH_WINDOW, REGION_LATLON_SPEC_PREFIX, REGION_SPEC_PREFIX};
use crate::MpasResult;

pub const MAPS_SCHEMA: &str = "rw-mpas.store-maps/v1";
pub const MAPS_FILE: &str = "maps.json";
/// The plan file the maps were built from, beside them; its sha256 is the plan identity.
pub const VIEWS_FILE: &str = "views.json";
/// The mesh's cell centres (latitude then longitude, f64 degrees, as `read_mesh_coordinates` gives them).
pub const CENTRES_FILE: &str = "cells.latlon.f64";
/// `cell_of_point` at a grid point no cell is drawn at: off a limited-area mesh, or in its boundary zone.
pub const OFF_POINT: u32 = u32::MAX;

/// A projection or frame attribute as the frame header carries it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value")]
pub enum MetaValue {
    Int(i32),
    Float(f32),
    Text(String),
}

/// What today's work frame header carries about a view, so a keep that writes no frame has it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameMeta {
    /// The converter window spec (`latlon:S,N,W,E,D`, ...), as `MPAS_RENDER_WINDOW`.
    pub window: String,
    /// `Window::spec_json`, as `MPAS_RENDER_WINDOW_SPEC`.
    pub window_spec_json: String,
    pub window_description: String,
    /// The headline grid name (`GPUWM_GRID_LABEL`).
    pub grid_label: Option<String>,
    /// The view's role in the plan (`globe`, `tier`, `fill`, `domain`).
    pub role: Option<String>,
    /// The projection attributes in the frame's order (MAP_PROJ, DX, DY, CEN_LAT, ... as the frame writes them).
    pub projection: Vec<(String, MetaValue)>,
    pub mesh_sha256: String,
    /// `MPAS_WEIGHTS_SHA256`: the nearest-cell map's digest.
    pub weights_sha256: String,
    /// `MPAS_MAX_NEAREST_CELL_KM`.
    pub max_nearest_cell_km: f32,
    pub off_mesh_points: usize,
    /// `(zone_cells, hidden_points)` when the mesh has a boundary zone.
    pub boundary_zone: Option<(usize, usize)>,
    /// XLAT and XLONG as the frame writes them (f32 of the window's f64 coordinates), `ny * nx`.
    #[serde(skip)]
    pub xlat: Vec<f32>,
    #[serde(skip)]
    pub xlong: Vec<f32>,
}

/// The triangle weights of one view: per grid point, three cells and three weights (`remap::LinearWeights`).
#[derive(Debug, Clone, Default)]
pub struct LinearMap {
    pub cells: Vec<[u32; 3]>,
    pub weights: Vec<[f32; 3]>,
}

/// One view's maps.
#[derive(Debug, Clone)]
pub struct ViewMap {
    pub name: String,
    pub nx: usize,
    pub ny: usize,
    /// `nx * ny`, row-major from the south-west: the cell each grid point takes under the cells remap, or
    /// [`OFF_POINT`].
    pub cell_of_point: Vec<u32>,
    pub frame_meta: FrameMeta,
    /// The triangle weights for the fields the cells remap takes linearly (`fieldmap::CELL_LINEAR_FIELDS`).
    pub linear: LinearMap,
}

impl ViewMap {
    pub fn points(&self) -> usize {
        self.nx * self.ny
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MeshRecord {
    path: String,
    sha256: String,
    bytes: u64,
    mtime_ns: i128,
    n_cells: usize,
    angle_units: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ViewRecord {
    name: String,
    nx: usize,
    ny: usize,
    frame_meta: FrameMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MapsRecord {
    schema: String,
    engine: String,
    source_rev: String,
    mesh: MeshRecord,
    plan_sha256: String,
    remap: String,
    keep_boundary_zone: bool,
    views: Vec<ViewRecord>,
    build_seconds: f64,
}

/// The maps of one store, read back.
#[derive(Debug, Clone)]
pub struct StoreMaps {
    pub dir: PathBuf,
    pub mesh_path: PathBuf,
    pub mesh_sha256: String,
    pub plan_sha256: String,
    pub n_cells: usize,
    /// The mesh's cell centres, as the converter reads them.
    pub mesh: MeshCoordinates,
    views: Vec<ViewMap>,
}

fn mtime_ns(meta: &std::fs::Metadata) -> i128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(-1)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    crate::weights::hex(&Sha256::digest(bytes))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id()
    ));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

fn read_words<T: Copy, const N: usize>(path: &Path, count: usize, from: fn([u8; N]) -> T) -> Result<Vec<T>, KeepError> {
    let bytes = std::fs::read(path)?;
    if bytes.len() != count * N {
        return Err(KeepError::StaleMaps(format!(
            "{} holds {} bytes; its record says {count} words of {N} bytes",
            path.display(),
            bytes.len()
        )));
    }
    Ok(bytes.chunks_exact(N).map(|c| from(c.try_into().expect("exact chunk"))).collect())
}

impl StoreMaps {
    /// Read the maps in `dir`, refusing them (exit 2, `stale-maps`) when their plan file is not the one they were
    /// built from, when the mesh they name has changed size or time since, or when a map file does not hold what the
    /// record says.
    pub fn open(dir: &Path) -> Result<StoreMaps, KeepError> {
        Self::open_expecting(dir, None, None)
    }

    /// [`StoreMaps::open`], also refusing maps built for another mesh digest or another plan digest than the
    /// caller's (the store index names both).
    pub fn open_expecting(
        dir: &Path,
        mesh_sha256: Option<&str>,
        plan_sha256: Option<&str>,
    ) -> Result<StoreMaps, KeepError> {
        let record_path = dir.join(MAPS_FILE);
        let record: MapsRecord = serde_json::from_slice(&std::fs::read(&record_path).map_err(|e| {
            KeepError::StaleMaps(format!("{} cannot be read ({e}); run rw_mpas_keepplan first", record_path.display()))
        })?)?;
        if record.schema != MAPS_SCHEMA {
            return Err(KeepError::StaleMaps(format!(
                "{} is schema {}, this build reads {MAPS_SCHEMA}",
                record_path.display(),
                record.schema
            )));
        }
        let plan_bytes = std::fs::read(dir.join(VIEWS_FILE))?;
        let plan_sha = sha256_hex(&plan_bytes);
        if plan_sha != record.plan_sha256 {
            return Err(KeepError::StaleMaps(format!(
                "{} is sha256 {plan_sha} but the maps were built from {}",
                dir.join(VIEWS_FILE).display(),
                record.plan_sha256
            )));
        }
        if let Some(want) = plan_sha256 {
            if want != record.plan_sha256 {
                return Err(KeepError::StaleMaps(format!(
                    "the maps are of plan {} and the store's plan is {want}",
                    record.plan_sha256
                )));
            }
        }
        if let Some(want) = mesh_sha256 {
            if want != record.mesh.sha256 {
                return Err(KeepError::StaleMaps(format!(
                    "the maps are of mesh {} and the store's mesh is {want}",
                    record.mesh.sha256
                )));
            }
        }
        let mesh_path = PathBuf::from(&record.mesh.path);
        if let Ok(meta) = std::fs::metadata(&mesh_path) {
            if meta.len() != record.mesh.bytes || mtime_ns(&meta) != record.mesh.mtime_ns {
                return Err(KeepError::StaleMaps(format!(
                    "mesh {} is {} bytes at mtime {} ns; the maps were built from {} bytes at {} ns",
                    mesh_path.display(),
                    meta.len(),
                    mtime_ns(&meta),
                    record.mesh.bytes,
                    record.mesh.mtime_ns
                )));
            }
        }
        let n = record.mesh.n_cells;
        let centres = read_words::<f64, 8>(&dir.join(CENTRES_FILE), 2 * n, f64::from_le_bytes)?;
        let angle_units = match record.mesh.angle_units.as_str() {
            l if l == crate::weights::AngleUnits::InferredFromRange.label() => {
                crate::weights::AngleUnits::InferredFromRange
            }
            _ => crate::weights::AngleUnits::Declared,
        };
        let mesh = MeshCoordinates {
            latitude_degrees: centres[..n].to_vec(),
            longitude_degrees: centres[n..].to_vec(),
            source_path: mesh_path.clone(),
            source_sha256: record.mesh.sha256.clone(),
            angle_units,
        };
        let mut views = Vec::with_capacity(record.views.len());
        for view in &record.views {
            let points = view.nx * view.ny;
            let base = |suffix: &str| dir.join(format!("{}.{suffix}", view.name));
            let cell_of_point = read_words::<u32, 4>(&base("cells.u32"), points, u32::from_le_bytes)?;
            if let Some(bad) = cell_of_point.iter().find(|&&c| c != OFF_POINT && c as usize >= n) {
                return Err(KeepError::StaleMaps(format!("view {} names cell {bad} of a {n}-cell mesh", view.name)));
            }
            let raw = read_words::<u32, 4>(&base("linear.bin"), points * 6, u32::from_le_bytes)?;
            let mut linear = LinearMap { cells: Vec::with_capacity(points), weights: Vec::with_capacity(points) };
            for row in raw.chunks_exact(6) {
                linear.cells.push([row[0], row[1], row[2]]);
                linear.weights.push([f32::from_bits(row[3]), f32::from_bits(row[4]), f32::from_bits(row[5])]);
            }
            let mut frame_meta = view.frame_meta.clone();
            frame_meta.xlat = read_words::<f32, 4>(&base("xlat.f32"), points, f32::from_le_bytes)?;
            frame_meta.xlong = read_words::<f32, 4>(&base("xlong.f32"), points, f32::from_le_bytes)?;
            views.push(ViewMap { name: view.name.clone(), nx: view.nx, ny: view.ny, cell_of_point, frame_meta, linear });
        }
        Ok(StoreMaps {
            dir: dir.to_path_buf(),
            mesh_path,
            mesh_sha256: record.mesh.sha256,
            plan_sha256: record.plan_sha256,
            n_cells: n,
            mesh,
            views,
        })
    }

    /// Maps made in memory, for the tests of what reads them.
    #[cfg(test)]
    pub(crate) fn of_views(mesh: MeshCoordinates, views: Vec<ViewMap>) -> StoreMaps {
        StoreMaps {
            dir: PathBuf::new(), mesh_path: mesh.source_path.clone(), mesh_sha256: String::new(),
            plan_sha256: String::new(), n_cells: mesh.n_cells(), mesh, views,
        }
    }

    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    pub fn views(&self) -> &[ViewMap] {
        &self.views
    }

    /// The index of the view named `name`.
    pub fn view_index(&self, name: &str) -> Option<usize> {
        self.views.iter().position(|v| v.name == name)
    }

    /// Build the maps of `plan` (the store plan, `{"views": [...]}` with each view's `name`, `window`, `role` and
    /// `spacing_km`) over `mesh`, and write them into `dir` beside `views.json` (written here, byte for byte as given).
    pub fn build(
        dir: &Path,
        mesh: &Path,
        plan_bytes: &[u8],
        keep_boundary_zone: bool,
        threads: usize,
    ) -> Result<(StoreMaps, Vec<PreparedView>), KeepError> {
        let started = std::time::Instant::now();
        let plan: serde_json::Value = serde_json::from_slice(plan_bytes)?;
        let views = plan_views(&plan)?;
        let pool = super::pool(threads)?;
        let (parts, prepared) = pool.install(|| -> Result<_, KeepError> {
            let parts = MeshParts::read(mesh, None)?;
            use rayon::prelude::*;
            let prepared: Vec<PreparedView> = views
                .par_iter()
                .map(|v| prepare_view(&parts, &v.name, &v.window, Some(v.grid_label.clone()), v.role.clone(), keep_boundary_zone))
                .collect::<MpasResult<_>>()?;
            Ok((parts, prepared))
        })?;
        std::fs::create_dir_all(dir)?;
        write_atomic(&dir.join(VIEWS_FILE), plan_bytes)?;
        let n = parts.coords.n_cells();
        let mut centres = Vec::with_capacity(n * 16);
        for v in parts.coords.latitude_degrees.iter().chain(parts.coords.longitude_degrees.iter()) {
            centres.extend_from_slice(&v.to_le_bytes());
        }
        write_atomic(&dir.join(CENTRES_FILE), &centres)?;
        // Each view's four files, the views side by side; the maps are returned as built (open() reads them back).
        let built: Vec<(ViewRecord, ViewMap)> = pool.install(|| {
            use rayon::prelude::*;
            prepared
                .par_iter()
                .map(|view| -> Result<(ViewRecord, ViewMap), KeepError> {
                    let base = |suffix: &str| dir.join(format!("{}.{suffix}", view.name));
                    let cells = view.cell_of_point();
                    let mut bytes = Vec::with_capacity(cells.len() * 4);
                    for c in &cells {
                        bytes.extend_from_slice(&c.to_le_bytes());
                    }
                    write_atomic(&base("cells.u32"), &bytes)?;
                    let mut bytes = Vec::with_capacity(cells.len() * 24);
                    for (c, w) in view.linear.cells.iter().zip(view.linear.weights.iter()) {
                        for k in 0..3 {
                            bytes.extend_from_slice(&c[k].to_le_bytes());
                        }
                        for k in 0..3 {
                            bytes.extend_from_slice(&w[k].to_bits().to_le_bytes());
                        }
                    }
                    write_atomic(&base("linear.bin"), &bytes)?;
                    let meta = view.frame_meta()?;
                    let f32s = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
                    write_atomic(&base("xlat.f32"), &f32s(&meta.xlat))?;
                    write_atomic(&base("xlong.f32"), &f32s(&meta.xlong))?;
                    let map = ViewMap {
                        name: view.name.clone(),
                        nx: view.weights.nx,
                        ny: view.weights.ny,
                        cell_of_point: cells,
                        frame_meta: meta.clone(),
                        linear: LinearMap { cells: view.linear.cells.clone(), weights: view.linear.weights.clone() },
                    };
                    let record = ViewRecord { name: view.name.clone(), nx: view.weights.nx, ny: view.weights.ny, frame_meta: meta };
                    Ok((record, map))
                })
                .collect::<Result<Vec<_>, KeepError>>()
        })?;
        let (records, view_maps): (Vec<ViewRecord>, Vec<ViewMap>) = built.into_iter().unzip();
        let meta = std::fs::metadata(mesh)?;
        let record = MapsRecord {
            schema: MAPS_SCHEMA.to_string(),
            engine: concat!("rw-mpas ", env!("CARGO_PKG_VERSION"), " (rust)").to_string(),
            source_rev: env!("GPUWM_BRIDGE_SOURCE_REV").to_string(),
            mesh: MeshRecord {
                path: std::fs::canonicalize(mesh).unwrap_or_else(|_| mesh.to_path_buf()).display().to_string(),
                sha256: parts.coords.source_sha256.clone(),
                bytes: meta.len(),
                mtime_ns: mtime_ns(&meta),
                n_cells: n,
                angle_units: parts.coords.angle_units.label().to_string(),
            },
            plan_sha256: sha256_hex(plan_bytes),
            remap: "cells".to_string(),
            keep_boundary_zone,
            views: records,
            build_seconds: started.elapsed().as_secs_f64(),
        };
        write_atomic(&dir.join(MAPS_FILE), serde_json::to_string_pretty(&record)?.as_bytes())?;
        let maps = StoreMaps {
            dir: dir.to_path_buf(),
            mesh_path: PathBuf::from(&record.mesh.path),
            mesh_sha256: record.mesh.sha256.clone(),
            plan_sha256: record.plan_sha256.clone(),
            n_cells: n,
            mesh: parts.coords,
            views: view_maps,
        };
        Ok((maps, prepared))
    }
}

/// One view as the store plan names it.
#[derive(Debug, Clone)]
pub struct PlannedView {
    pub name: String,
    pub window: String,
    pub role: Option<String>,
    pub spacing_km: f64,
    /// The headline a view's maps carry (`hexcore.store_record._grid_label`): `Globe 54 km`, `Tier 2.3 km`.
    pub grid_label: String,
}

/// The views of a store plan: `{"views": [...]}` (views.json, or the index's `plan`), or a whole store index
/// (`{"plan": {"views": [...]}}`).
///
/// THE BREAKAGE THIS PREVENTS: a store index also holds its own per-view contents under `"views"` (an object keyed by
/// view name), so taking the first `"views"` key refused every real index ("the plan holds no views list"; the
/// globe-keep fold's first 60 km keep, 27 Nov 2026). The list is taken where it is a list.
pub fn plan_views(plan: &serde_json::Value) -> Result<Vec<PlannedView>, KeepError> {
    let list = plan
        .get("views")
        .and_then(|v| v.as_array())
        .or_else(|| plan.get("plan").and_then(|p| p.get("views")).and_then(|v| v.as_array()))
        .ok_or_else(|| KeepError::Refusal("the plan holds no \"views\" list".to_string()))?;
    let mut out = Vec::with_capacity(list.len());
    for view in list {
        let name = view.get("name").and_then(|v| v.as_str()).ok_or_else(|| {
            KeepError::Refusal("a plan view has no name".to_string())
        })?;
        let window = view.get("window").and_then(|v| v.as_str()).ok_or_else(|| {
            KeepError::Refusal(format!("plan view {name} has no window"))
        })?;
        if name.is_empty() || name.contains('/') || name.contains('\\') || name.starts_with('.') {
            return Err(KeepError::Refusal(format!("plan view name {name:?} cannot name a folder")));
        }
        let role = view.get("role").and_then(|v| v.as_str()).map(str::to_string);
        let spacing_km = view.get("spacing_km").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let grid_label = match view.get("grid_label").and_then(|v| v.as_str()) {
            Some(label) => label.to_string(),
            None => store_grid_label(role.as_deref(), spacing_km),
        };
        out.push(PlannedView { name: name.to_string(), window: window.to_string(), role, spacing_km, grid_label });
    }
    if out.is_empty() {
        return Err(KeepError::Refusal("the plan lists no view".to_string()));
    }
    Ok(out)
}

/// `hexcore.store_record._grid_label`: `{kind} {km} km`, the spacing to one decimal under 10 km and whole above,
/// cut to 32 characters. Rust's `{:.1}` and Python's `f"{:.1f}"` both round the exact binary value half to even.
pub fn store_grid_label(role: Option<&str>, spacing_km: f64) -> String {
    let text = if spacing_km < 10.0 { format!("{spacing_km:.1}") } else { format!("{spacing_km:.0}") };
    let kind = match role {
        Some("globe") => "Globe",
        Some("domain") => "Domain",
        _ => "Tier",
    };
    format!("{kind} {text} km").chars().take(32).collect()
}

/// What every view of one mesh shares, read once: the cell centres (and the mesh's digest), the spacing, the boundary
/// rings, the triangles, and the k-d tree over the centres.
pub struct MeshParts {
    pub coords: MeshCoordinates,
    pub spacing: MeshSpacing,
    pub rings: Option<Vec<i32>>,
    pub topology: MeshTopology,
    pub centres: Vec<[f64; 3]>,
    pub tree: KdTree,
    pub read_seconds: f64,
}

impl MeshParts {
    pub fn read(mesh: &Path, mesh_sha256: Option<&str>) -> MpasResult<MeshParts> {
        let started = std::time::Instant::now();
        // The centres (and the mesh's digest), the spacing and the rings are separate reads: side by side.
        let (coords, (spacing, rings)) = rayon::join(
            || read_mesh_coordinates(mesh, mesh_sha256),
            || rayon::join(|| read_mesh_cell_spacing(mesh), || read_boundary_rings(mesh)),
        );
        let (coords, spacing, rings) = (coords?, spacing?, rings?);
        if spacing.spacing_metres.len() != coords.n_cells() {
            return Err(crate::MpasError::Refusal(format!(
                "mesh {} carries {} cell centre(s) but {} spacing value(s); a footprint derived from mismatched \
                 arrays would mask one cell's window points using another cell's resolution",
                mesh.display(),
                coords.n_cells(),
                spacing.spacing_metres.len()
            )));
        }
        // The triangles are read while the k-d tree is built.
        let (topology, (centres, tree)) = rayon::join(
            || read_mesh_topology(mesh, coords.n_cells()),
            || {
                use rayon::prelude::*;
                let centres: Vec<[f64; 3]> = (0..coords.n_cells())
                    .into_par_iter()
                    .map(|i| unit_vector(coords.latitude_degrees[i], coords.longitude_degrees[i]))
                    .collect();
                let tree = KdTree::build(centres.clone());
                (centres, tree)
            },
        );
        let topology = topology?;
        Ok(MeshParts { coords, spacing, rings, topology, centres, tree, read_seconds: started.elapsed().as_secs_f64() })
    }
}

/// A window spec resolved against the mesh, as `rw_mpas_convert` resolves it: the fixed and explicit windows by name,
/// `global-mesh` and `region:`/`region-latlon:` at the mesh's own spacing. `mesh` (the refined-region focus) is
/// refused here: a store plan names its windows explicitly.
pub fn resolve_window(spec: &str, parts: &MeshParts) -> MpasResult<Window> {
    let spacing = &parts.spacing.spacing_metres;
    if spec == GLOBAL_MESH_WINDOW {
        Window::global_at_mesh_spacing(spacing)
    } else if spec.starts_with(REGION_SPEC_PREFIX) || spec.starts_with(REGION_LATLON_SPEC_PREFIX) {
        Window::region_at_mesh_spacing(spec, &parts.coords.latitude_degrees, &parts.coords.longitude_degrees, spacing)
    } else {
        Window::named(spec)
    }
}

/// One view's resampling, built from the shared mesh parts exactly as `rw_mpas_convert` builds it for that window
/// under `--remap cells`: the nearest-cell map, its footprint, the boundary zone hidden unless kept, and the triangle
/// weights.
///
/// `weights` and `linear` are private: the sealed [`crate::remap::BoundLinear`] token binds the triangle
/// weights to this view's nearest map, and two same-shaped views' public `linear` fields could be exchanged before the
/// token was taken, carrying one window's triangles under the other's identity. Read them through
/// [`PreparedView::weights`] and [`PreparedView::linear`].
pub struct PreparedView {
    pub name: String,
    pub window_spec: String,
    pub window: Window,
    weights: NearestCellWeights,
    linear: LinearWeights,
    pub off_mesh_points: usize,
    pub boundary_zone: Option<(usize, usize)>,
    pub grid_label: Option<String>,
    pub role: Option<String>,
    pub seconds: f64,
}

impl PreparedView {
    /// This view's nearest-cell map (its footprint and boundary zone applied).
    pub fn weights(&self) -> &NearestCellWeights {
        &self.weights
    }

    /// This view's triangle weights; empty once [`Self::take_bound_linear`] has moved them out.
    pub fn linear(&self) -> &LinearWeights {
        &self.linear
    }

    /// Move out the prepared linear weights wrapped in a sealed token bound to
    /// this view's `weights_sha256` and `mesh_sha256`.
    pub fn take_bound_linear(&mut self) -> crate::remap::BoundLinear {
        let linear = std::mem::replace(
            &mut self.linear,
            LinearWeights {
                cells: Vec::new(),
                weights: Vec::new(),
                contained: 0,
                widened: 0,
                clamped: 0,
            },
        );
        crate::remap::BoundLinear::new(
            linear,
            self.weights.weights_sha256.clone(),
            self.weights.mesh_sha256.clone(),
        )
    }
}

pub fn prepare_view(
    parts: &MeshParts,
    name: &str,
    window_spec: &str,
    grid_label: Option<String>,
    role: Option<String>,
    keep_boundary_zone: bool,
) -> MpasResult<PreparedView> {
    let started = std::time::Instant::now();
    let window = resolve_window(window_spec, parts)?;
    let mut weights = build_weights_on(&parts.coords, &parts.tree, window_spec, &window)?;
    let off_mesh_points = weights.mark_footprint(&parts.spacing.spacing_metres, ON_MESH_SPACING_FACTOR)?;
    let boundary_zone = match &parts.rings {
        Some(rings) => {
            let zone_cells = rings.iter().filter(|&&r| r > 0).count();
            let hidden = if keep_boundary_zone { 0 } else { weights.mask_boundary_zone(rings)? };
            Some((zone_cells, hidden))
        }
        None => None,
    };
    let targets: Vec<[f64; 3]> = weights
        .target_latitude
        .iter()
        .zip(weights.target_longitude.iter())
        .map(|(&la, &lo)| unit_vector(la, lo))
        .collect();
    let linear = build_linear(&parts.centres, &parts.topology, &weights.cell_index, &targets);
    // The caller's label, checked as rw_mpas_convert --grid-label checks it (a store label holds no {spacing}).
    let grid_label = match grid_label {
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
            let spacing = crate::convert::window_spacing_label(&parts.spacing.spacing_metres, &sampled);
            Some(crate::convert::caller_grid_label(&text, spacing.as_deref()).map_err(crate::MpasError::Refusal)?)
        }
        None => crate::convert::grid_label(None, &parts.spacing.spacing_metres),
    };
    Ok(PreparedView {
        name: name.to_string(),
        window_spec: window_spec.to_string(),
        window,
        weights,
        linear,
        off_mesh_points,
        boundary_zone,
        grid_label,
        role,
        seconds: started.elapsed().as_secs_f64(),
    })
}

impl PreparedView {
    /// The cell each point takes, [`OFF_POINT`] where the frame writes the off-mesh fill.
    pub fn cell_of_point(&self) -> Vec<u32> {
        self.weights
            .cell_index
            .iter()
            .enumerate()
            .map(|(i, &c)| if self.weights.off_mesh.get(i).copied().unwrap_or(false) { OFF_POINT } else { c as u32 })
            .collect()
    }

    pub fn frame_meta(&self) -> MpasResult<FrameMeta> {
        let projection = self
            .window
            .projection_attributes()?
            .into_iter()
            .map(|(name, value)| {
                let value = match value {
                    ProjAttr::Int(v) => MetaValue::Int(v),
                    ProjAttr::Float(v) => MetaValue::Float(v as f32),
                    ProjAttr::Text(v) => MetaValue::Text(v),
                };
                (name, value)
            })
            .collect();
        Ok(FrameMeta {
            window: self.window_spec.clone(),
            window_spec_json: self.window.spec_json(),
            window_description: self.window.description().to_string(),
            grid_label: self.grid_label.clone(),
            role: self.role.clone(),
            projection,
            mesh_sha256: self.weights.mesh_sha256.clone(),
            weights_sha256: self.weights.weights_sha256.clone(),
            max_nearest_cell_km: self.weights.max_distance_km(),
            off_mesh_points: self.off_mesh_points,
            boundary_zone: self.boundary_zone,
            xlat: self.weights.target_latitude.iter().map(|&v| v as f32).collect(),
            xlong: self.weights.target_longitude.iter().map(|&v| v as f32).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The labels Python's `f"{km:.1f}"` / `f"{km:.0f}"` give, ties included (2.25 is exact in binary and rounds to
    /// even; 12.5 too).
    #[test]
    fn grid_labels_round_as_the_python_planner_does() {
        assert_eq!(store_grid_label(Some("globe"), 54.0), "Globe 54 km");
        assert_eq!(store_grid_label(Some("tier"), 2.25), "Tier 2.2 km");
        assert_eq!(store_grid_label(Some("tier"), 2.35), "Tier 2.4 km");
        assert_eq!(store_grid_label(Some("fill"), 0.45), "Tier 0.5 km");
        assert_eq!(store_grid_label(Some("globe"), 12.5), "Globe 12 km");
        assert_eq!(store_grid_label(Some("globe"), 13.5), "Globe 14 km");
        assert_eq!(store_grid_label(Some("domain"), 3.0), "Domain 3.0 km");
        assert_eq!(store_grid_label(None, 9.96), "Tier 10.0 km");
    }
}

#[cfg(test)]
mod plan_views_tests {
    use super::plan_views;

    #[test]
    fn a_store_index_gives_its_plan_views_not_its_view_contents() {
        let view = serde_json::json!({"name": "global", "role": "globe", "window": "latlon:-90,90,-180,179.6,0.4",
                                      "spacing_km": 44.0});
        let plain = serde_json::json!({"views": [view.clone()]});
        let index = serde_json::json!({"plan": {"views": [view]},
                                       "views": {"global": {"hours": [3], "planes": [], "bytes": 0}}});
        let a = plan_views(&plain).expect("views.json");
        let b = plan_views(&index).expect("a store index");
        assert_eq!(a.len(), 1);
        assert_eq!(b.len(), 1);
        assert_eq!(a[0].name, b[0].name);
        assert!(plan_views(&serde_json::json!({"views": {}})).is_err());
    }
}
