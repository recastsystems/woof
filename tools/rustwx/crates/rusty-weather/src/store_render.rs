#![allow(dead_code)]

//! Store -> render glue shared by the render-side bins (`rw_render`, and
//! Task 6's `rw_batch`): open one stored hour, resolve plot-recipe
//! `FieldSelector`s and derived recipe slugs against the stored variable
//! metadata (built from each variable's selector JSON, not hardcoded
//! tables, so coverage is provable), and feed the EXISTING rustwx-products
//! render paths — `render_direct_recipes_from_selected_fields` for direct
//! recipes and `render_derived_recipes_from_store_grids` for derived/heavy
//! recipes. No render logic lives here; this module only reads fields and
//! reports which requested products cannot resolve against the store.
//!
//! Reads are full-field (`read_full_2d` via `read_field_2d`/`read_grid_2d`,
//! ~3.6 ms per field): the direct render path crops in render space from
//! the full grid (`crop_direct_fields_for_domain` inside the products
//! crate) and the derived path crops values after the projected-domain
//! classification, so a store-side windowed read would change the data the
//! proven render paths see. Windowed reads stay a later optimization for
//! when a render lane learns to consume pre-windowed grids.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use rustwx_core::{Field2D, FieldSelector, ProductKey, SelectedField2D};
use rustwx_models::{LatestRun, plot_recipe_store_requirements};
use rustwx_products::derived::{
    DerivedBatchRequest, DerivedRenderedRecipe, StoreProductGrid,
    render_derived_recipes_from_store_grids, store_plane_conversion,
};
use rustwx_products::direct::{
    DirectBatchRequest, DirectRenderedRecipe, build_projected_map_with_projection,
    direct_map_frame_aspect_ratio, direct_render_chunk_size, panel_resolved_projection,
    CompositeDoesNotFit, render_direct_recipes_chunked_from_loader,
};
use rustwx_products::plot_design::StaticPlotDesign;
use rustwx_products::viewer::{
    curated_style_for_store_variable, generic_style_for_store_variable,
    operational_style_for_store_variable,
};
use rustwx_render::{
    MapRenderRequest, PngWriteOptions, ProductVisualMode, ProjectedDomain,
    save_png_profile_with_options,
};
use rw_store::RwsExactTime;
use rw_store::error::RwStoreError;
use rw_store::format::RwsVariableMeta;
use rw_store::grid::GridFile;
use rw_store::ingest::{StoredField2D, derived_selector_slug, read_field_2d, read_grid_2d};
use rw_store::reader::HourReader;
use rw_store::run::{RwsRunManifest, validate_store_component};

fn canonical_contained_path(
    run_dir: &Path,
    path: &Path,
    label: &str,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let canonical = std::fs::canonicalize(path)
        .map_err(|error| format!("cannot resolve {label} {}: {error}", path.display()))?;
    if !canonical.starts_with(run_dir) {
        return Err(format!(
            "{label} {} resolves outside run directory {}",
            path.display(),
            run_dir.display()
        )
        .into());
    }
    Ok(canonical)
}

/// One stored hour opened for rendering: the hour reader, the run grid,
/// and the resolution maps built from the stored variable metadata.
pub struct StoreFieldSource {
    hour_path: PathBuf,
    reader: HourReader,
    /// The grid this source serves: the run grid without the rows its
    /// lateral boundary holds ([`set_boundary_rows`]), or a moving nest's
    /// frame cut from it ([`Self::following_the_nest`]).
    grid: GridFile,
    /// Set when the served grid is a window of the stored one: the run grid
    /// the planes are stored on, and that window.
    cut: Option<(GridFile, NestWindow)>,
    /// The window is one frame's place of a moving nest, so it differs from
    /// frame to frame.
    moving: bool,
    /// The outer rows of this run its lateral boundary holds.
    boundary_rows: usize,
    /// `FieldSelector` -> stored 2D variable name. First write wins on
    /// selector collisions, mirroring GRIB file-order semantics: the sfc
    /// file's two APCP accumulations share the plain TotalPrecipitation
    /// selector, and the run total (`apcp_run_total`, stored first) is the
    /// one the direct lane's extraction would have picked.
    selector_vars: HashMap<FieldSelector, String>,
    /// Derived/heavy variable slugs present in this hour (store order),
    /// keyed from each variable's `{"derived": slug}` selector marker.
    derived_slugs: Vec<String>,
    /// The COMPLETE `surface2d` inventory in stable file order, including
    /// variables whose selector is neither a canonical `FieldSelector` nor
    /// a derived marker.  The generic render lane serves these; the
    /// canonical maps above deliberately never learn about them.
    surface_variables: Vec<RwsVariableMeta>,
    /// Physical timing carried by an exact-time v2 store. `None` for the
    /// legacy whole-hour v1 axis.
    exact_time: Option<RwsExactTime>,
}

impl StoreFieldSource {
    /// Open one manifest entry plus the run's `grid.rwg` and build the
    /// selector/derived resolution maps. For v2 stores, `hour` is the ordinal
    /// storage slot and [`Self::exact_time`] exposes its physical timing.
    pub fn open(
        store_root: &Path,
        model_slug: &str,
        run_slug: &str,
        hour: u16,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        validate_store_component("model", model_slug)?;
        validate_store_component("run", run_slug)?;
        let root = std::fs::canonicalize(store_root).map_err(|error| {
            format!(
                "cannot resolve store root {}: {error}",
                store_root.display()
            )
        })?;
        let requested_run = root.join(model_slug).join(run_slug);
        let run_dir = std::fs::canonicalize(&requested_run).map_err(|error| {
            format!(
                "cannot resolve run directory {}: {error}",
                requested_run.display()
            )
        })?;
        if !run_dir.starts_with(&root) {
            return Err(format!(
                "run directory {} resolves outside store root {}",
                requested_run.display(),
                root.display()
            )
            .into());
        }
        let manifest_path =
            canonical_contained_path(&run_dir, &run_dir.join("run.json"), "run manifest")?;
        let manifest = RwsRunManifest::load_for_run(&manifest_path, model_slug, run_slug)?;
        let entry = manifest.hours.get(&hour).ok_or_else(|| {
            RwStoreError::Meta(format!(
                "forecast hour f{hour:03} is absent from {model_slug}/{run_slug}/run.json"
            ))
        })?;
        let exact_time = entry.exact_time();
        let hour_path = canonical_contained_path(
            &run_dir,
            &run_dir.join(&entry.file),
            &format!("forecast hour f{hour:03}"),
        )?;
        let reader = HourReader::open(&hour_path)
            .map_err(|err| format!("open {}: {err}", hour_path.display()))?;
        let grid_path = canonical_contained_path(&run_dir, &run_dir.join("grid.rwg"), "grid file")?;
        let grid = GridFile::open(&grid_path)
            .map_err(|err| format!("open {}: {err}", grid_path.display()))?;
        manifest.validate_grid(&grid.hash, grid.nx, grid.ny)?;
        manifest.validate_hour_meta(hour, reader.meta())?;

        let mut selector_vars = HashMap::new();
        let mut derived_slugs = Vec::new();
        let mut surface_variables = Vec::new();
        for var in &reader.meta().variables {
            if var.kind != "surface2d" {
                continue;
            }
            surface_variables.push(var.clone());
            if let Some(slug) = derived_selector_slug(&var.selector) {
                derived_slugs.push(slug.to_string());
                continue;
            }
            // A selector that is neither a canonical FieldSelector nor a
            // derived marker is NOT fatal: one unknown diagnostic used to
            // abort the whole render hour.  The variable stays in the
            // surface inventory (renderable via the generic lane) and only
            // skips canonical selector indexing.
            if let Ok(selector) = serde_json::from_value::<FieldSelector>(var.selector.clone()) {
                selector_vars
                    .entry(selector)
                    .or_insert_with(|| var.name.clone());
            }
        }

        let mut source = Self {
            hour_path,
            reader,
            grid,
            cut: None,
            moving: false,
            boundary_rows: boundary_rows(run_slug),
            selector_vars,
            derived_slugs,
            surface_variables,
            exact_time,
        };
        // A moving nest's outer rows sit at another place in every frame:
        // they are cut with its footprint (`following_the_nest`).
        if source.surface_variable(NEST_FOOTPRINT_VARIABLE).is_none() {
            let whole = NestWindow::whole(source.grid.nx, source.grid.ny);
            source.cut_to(whole.inside(source.boundary_rows));
        }
        Ok(source)
    }

    /// Serve only `window` of the stored grid; the whole grid is not cut.
    fn cut_to(&mut self, window: NestWindow) {
        if window == NestWindow::whole(self.grid.nx, self.grid.ny) {
            return;
        }
        let view = GridFile {
            nx: window.nx(),
            ny: window.ny(),
            lat: window.cut(&self.grid.lat, self.grid.nx),
            lon: window.cut(&self.grid.lon, self.grid.nx),
            projection: self.grid.projection.clone(),
            hash: self.grid.hash.clone(),
        };
        let stored = std::mem::replace(&mut self.grid, view);
        self.cut = Some((stored, window));
    }

    pub fn hour_path(&self) -> &Path {
        &self.hour_path
    }

    /// This frame of a moving nest on its own place: every plane and the
    /// grid are cut to the window its footprint ([`NEST_FOOTPRINT_VARIABLE`])
    /// covers, so the frame is drawn as a nest that never moved is drawn
    /// there.  A moving nest's frames are stored on the fixed union of the
    /// places it visited (rw-wrfbatch `nest_move`); drawn on that union,
    /// every frame after a move showed blank strips on ground the nest had
    /// left, and the map's frame jumped (a 1 km nest moved four times,
    /// 3.0.15 E2).  The rows the nest's own boundary holds are left out of
    /// the window.  A store with no footprint (every fixed grid) is returned
    /// as it was opened.
    pub fn following_the_nest(mut self) -> Result<Self, String> {
        if self.cut.is_some() || self.surface_variable(NEST_FOOTPRINT_VARIABLE).is_none() {
            return Ok(self);
        }
        let footprint = read_grid_2d(&self.reader, &self.grid, NEST_FOOTPRINT_VARIABLE)
            .map_err(|err| format!("read the moving nest's footprint: {err}"))?;
        let covered: Vec<bool> = footprint.values.iter().map(|value| *value > 0.5).collect();
        let window = NestWindow::covering(&covered, self.grid.nx, self.grid.ny);
        self.moving = window.is_some();
        let window = window.unwrap_or_else(|| NestWindow::whole(self.grid.nx, self.grid.ny));
        self.cut_to(window.inside(self.boundary_rows));
        Ok(self)
    }

    /// Whether this source serves one frame of a moving nest cut from the
    /// run grid ([`Self::following_the_nest`]).
    pub fn follows_moving_nest(&self) -> bool {
        self.moving
    }

    fn stored_grid_file(&self) -> &GridFile {
        self.cut.as_ref().map_or(&self.grid, |(stored, _)| stored)
    }

    fn view_grid(&self) -> rustwx_core::LatLonGrid {
        rustwx_core::LatLonGrid {
            shape: rustwx_core::GridShape {
                nx: self.grid.nx,
                ny: self.grid.ny,
            },
            lat_deg: self.grid.lat.clone().into(),
            lon_deg: self.grid.lon.clone().into(),
        }
    }

    /// Exact lead/valid time for a v2 store slot.
    pub fn exact_time(&self) -> Option<RwsExactTime> {
        self.exact_time
    }

    /// The stored 2D variable carrying this selector, if any.
    pub fn resolve(&self, selector: &FieldSelector) -> Option<&str> {
        self.selector_vars.get(selector).map(String::as_str)
    }

    /// Read one selector's full field back as the `SelectedField2D` the
    /// render lanes consume (bit-exact f32 round-trip of the extraction).
    pub fn fetch(
        &self,
        selector: &FieldSelector,
    ) -> Result<SelectedField2D, Box<dyn std::error::Error>> {
        let name = self
            .resolve(selector)
            .ok_or_else(|| format!("no stored variable carries selector {}", selector.key()))?;
        let mut field = read_field_2d(&self.reader, self.stored_grid_file(), name)?;
        if let Some((stored, window)) = &self.cut {
            field.values = window.cut(&field.values, stored.nx);
            field.grid = self.view_grid();
        }
        Ok(field)
    }

    /// Derived/heavy recipe slugs stored in this hour, in store order.
    pub fn derived_slugs(&self) -> &[String] {
        &self.derived_slugs
    }

    /// All stored 2-D variables in stable file order, including variables
    /// whose selector is intentionally opaque to production recipes.
    pub fn surface_variables(&self) -> &[RwsVariableMeta] {
        &self.surface_variables
    }

    pub fn surface_variable(&self, name: &str) -> Option<&RwsVariableMeta> {
        self.surface_variables.iter().find(|var| var.name == name)
    }

    /// Read an arbitrary stored 2-D plane without pretending it is a known
    /// operational recipe.
    pub fn generic_grid(&self, name: &str) -> Result<StoredField2D, RwStoreError> {
        let mut field = read_grid_2d(&self.reader, self.stored_grid_file(), name)?;
        if let Some((stored, window)) = &self.cut {
            field.values = window.cut(&field.values, stored.nx);
            field.grid = self.view_grid();
        }
        Ok(field)
    }

    /// The grid a windowed map is drawn on: for a moving nest's frame the
    /// whole run grid, the union of the places the nest visited; for every
    /// other run the grid its other maps are drawn on.
    pub fn windowed_grid(&self) -> rustwx_core::LatLonGrid {
        if !self.moving {
            return self.full_grid();
        }
        let grid = self.stored_grid_file();
        rustwx_core::LatLonGrid {
            shape: rustwx_core::GridShape {
                nx: grid.nx,
                ny: grid.ny,
            },
            lat_deg: grid.lat.clone().into(),
            lon_deg: grid.lon.clone().into(),
        }
    }

    /// A windowed plane, computed on the whole stored grid, on
    /// [`Self::windowed_grid`].
    pub fn on_the_windowed_grid<T: Copy>(&self, values: Vec<T>) -> Vec<T> {
        match &self.cut {
            Some((stored, window)) if !self.moving && values.len() == stored.nx * stored.ny => {
                window.cut(&values, stored.nx)
            }
            _ => values,
        }
    }

    /// The full hour grid (coordinates from `grid.rwg`).
    pub fn full_grid(&self) -> rustwx_core::LatLonGrid {
        rustwx_core::LatLonGrid {
            shape: rustwx_core::GridShape {
                nx: self.grid.nx,
                ny: self.grid.ny,
            },
            lat_deg: self.grid.lat.clone().into(),
            lon_deg: self.grid.lon.clone().into(),
        }
    }

    pub fn projection(&self) -> Option<&rustwx_core::GridProjection> {
        self.grid.projection.as_ref()
    }

    /// Borrow the run grid coordinates without cloning the full arrays.
    /// Batch orchestration uses this to derive a native-domain extent once;
    /// the render paths continue to receive their existing owned grid value.
    pub fn grid_coordinates(&self) -> (&[f32], &[f32]) {
        (&self.grid.lat, &self.grid.lon)
    }

    /// Provenance strings for the rendered-recipe reports (never pixels).
    pub fn fetch_key(&self) -> String {
        let meta = self.reader.meta();
        format!(
            "rw-store:{}:{}:f{:03}",
            meta.model, meta.run, meta.forecast_hour
        )
    }
}

/// The stored plane that marks where one frame of a moving nest sits on the
/// fixed grid its frames are stored on (rw-wrfbatch `nest_move`): 1 on the
/// cells the frame covered, 0 elsewhere.
pub const NEST_FOOTPRINT_VARIABLE: &str = "nest_sample_coverage";

/// The outer rows the lateral boundary holds, by run slug.
static BOUNDARY_ROWS: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());

/// State how many outer rows of a run its lateral boundary holds: the rows a
/// limited-area run blends toward the model that drives it.  Every map of the
/// run is drawn without them.
///
/// THE BREAKAGE THIS PREVENTS (ArWen, 3 km Iowa run, 28 Jul 2026 20Z F014):
/// the west edge of the surface-based CAPE map read 3522 J/kg (median) where
/// the cells 12 in from it read 1632, so the map carried a red and purple
/// frame that reads as severe weather along the domain edge; dew point,
/// vorticity, omega and wind maps were framed the same way.  The rows were
/// also searched for the highs, lows and largest values a map marks.
pub fn set_boundary_rows(run_slug: &str, rows: usize) {
    let mut known = BOUNDARY_ROWS.lock().unwrap_or_else(|poison| poison.into_inner());
    if rows == 0 {
        known.remove(run_slug);
    } else {
        known.insert(run_slug.to_string(), rows);
    }
}

/// The outer rows [`set_boundary_rows`] stated for a run; 0 when none were.
pub fn boundary_rows(run_slug: &str) -> usize {
    let known = BOUNDARY_ROWS.lock().unwrap_or_else(|poison| poison.into_inner());
    known.get(run_slug).copied().unwrap_or(0)
}

/// Runs that are laid cell on cell (panels of one sheet, an ensemble's
/// members) are cut alike: each takes the largest width stated for any of
/// them, so a run whose files state none still shares the others' grid.
pub fn share_boundary_rows(run_slugs: &[&str]) {
    let rows = run_slugs.iter().map(|run| boundary_rows(run)).max().unwrap_or(0);
    for run in run_slugs {
        set_boundary_rows(run, rows);
    }
}

/// The half-open index window `[i0, i1) x [j0, j1)` a moving nest's frame
/// covers on its run grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NestWindow {
    pub i0: usize,
    pub i1: usize,
    pub j0: usize,
    pub j1: usize,
}

impl NestWindow {
    /// The whole of an `nx` by `ny` grid.
    pub fn whole(nx: usize, ny: usize) -> Self {
        Self { i0: 0, i1: nx, j0: 0, j1: ny }
    }

    /// The window without its `rows` outer rows on each side.  A window too
    /// small to spare them (less than half of it would be left either way)
    /// is returned as it is.
    pub fn inside(self, rows: usize) -> Self {
        if self.nx().min(self.ny()) <= 4 * rows {
            return self;
        }
        Self { i0: self.i0 + rows, i1: self.i1 - rows, j0: self.j0 + rows, j1: self.j1 - rows }
    }

    /// Which cells of an `nx` by `ny` grid the window holds, row by row.
    pub fn cells(&self, nx: usize, ny: usize) -> Vec<bool> {
        (0..nx * ny)
            .map(|cell| (self.i0..self.i1).contains(&(cell % nx)) && (self.j0..self.j1).contains(&(cell / nx)))
            .collect()
    }

    /// The window of the covered cells of an `nx` by `ny` grid; `None`
    /// when no cell, or every cell, is covered.
    pub fn covering(covered: &[bool], nx: usize, ny: usize) -> Option<Self> {
        if nx == 0 || covered.len() != nx * ny {
            return None;
        }
        let (mut i0, mut i1, mut j0, mut j1) = (nx, 0, ny, 0);
        for (index, _) in covered.iter().enumerate().filter(|(_, covered)| **covered) {
            let (i, j) = (index % nx, index / nx);
            i0 = i0.min(i);
            i1 = i1.max(i + 1);
            j0 = j0.min(j);
            j1 = j1.max(j + 1);
        }
        if i0 >= i1 || (i0, i1, j0, j1) == (0, nx, 0, ny) {
            return None;
        }
        Some(Self { i0, i1, j0, j1 })
    }

    pub fn nx(&self) -> usize {
        self.i1 - self.i0
    }

    pub fn ny(&self) -> usize {
        self.j1 - self.j0
    }

    /// The cells of a row-major plane `nx` wide that lie in the window.
    pub fn cut<T: Copy>(&self, values: &[T], nx: usize) -> Vec<T> {
        (self.j0..self.j1)
            .flat_map(|j| values[j * nx + self.i0..j * nx + self.i1].iter().copied())
            .collect()
    }
}

#[cfg(test)]
mod nest_window_tests {
    use super::NestWindow;

    #[test]
    fn a_moving_nests_frame_is_cut_to_the_window_it_covered() {
        // A 4 x 3 union grid; the frame covered columns 1..3 of rows 1..3.
        let mut covered = vec![false; 12];
        for index in [5, 6, 9, 10] {
            covered[index] = true;
        }
        let window = NestWindow::covering(&covered, 4, 3).unwrap();
        assert_eq!((window.i0, window.i1, window.j0, window.j1), (1, 3, 1, 3));
        assert_eq!((window.nx(), window.ny()), (2, 2));
        let values: Vec<u32> = (0..12).collect();
        assert_eq!(window.cut(&values, 4), vec![5, 6, 9, 10]);
        assert_eq!(NestWindow::covering(&[true; 12], 4, 3), None, "the whole grid is not cut");
        assert_eq!(NestWindow::covering(&[false; 12], 4, 3), None, "an empty footprint is not cut");
    }

    #[test]
    fn the_boundary_rows_come_off_every_side_and_a_tiny_grid_keeps_its_own() {
        let window = NestWindow::whole(30, 24).inside(5);
        assert_eq!((window.i0, window.i1, window.j0, window.j1), (5, 25, 5, 19));
        let cells = window.cells(30, 24);
        assert_eq!(cells.iter().filter(|held| **held).count(), 20 * 14);
        assert!(cells[5 * 30 + 5] && !cells[5 * 30 + 4] && !cells[19 * 30 + 5]);
        // A moving nest's frame on the union of its places: its own rows come off, wherever it sits.
        let mut covered = vec![false; 60 * 50];
        for cell in 0..60 * 50 {
            covered[cell] = (20..50).contains(&(cell % 60)) && (10..34).contains(&(cell / 60));
        }
        let frame = NestWindow::covering(&covered, 60, 50).unwrap().inside(5);
        assert_eq!((frame.i0, frame.i1, frame.j0, frame.j1), (25, 45, 15, 29));
        let whole = NestWindow::whole(30, 20);
        assert_eq!(whole.inside(5), whole, "half of the rows would go");
        assert_eq!(whole.inside(0), whole);
    }

    #[test]
    fn runs_laid_cell_on_cell_are_cut_alike() {
        use super::{boundary_rows, set_boundary_rows, share_boundary_rows};
        set_boundary_rows("share_a", 5);
        assert_eq!((boundary_rows("share_a"), boundary_rows("share_b")), (5, 0));
        share_boundary_rows(&["share_a", "share_b"]);
        assert_eq!((boundary_rows("share_a"), boundary_rows("share_b")), (5, 5));
    }
}

/// One requested product that cannot render from this store hour, with the
/// reason (missing selector(s) or an unstored derived slug). The blocker
/// pattern: record why, never invent a substitute.
#[derive(Debug, Clone)]
pub struct StoreRenderSkip {
    pub slug: String,
    pub reason: String,
}

/// Outcome of one direct-lane store render pass.
pub struct DirectStoreOutcome {
    pub rendered: Vec<DirectRenderedRecipe>,
    pub skipped: Vec<StoreRenderSkip>,
}

/// Render the requested direct recipes from stored fields through the
/// direct lane's chunked render entry (the same planning, crop,
/// render-request build, and save path the GRIB lane runs — recipes render
/// in bounded chunks whose fields are loaded from the store on demand, so
/// the full ~2 GB selector set never sits in RAM at once). A recipe is
/// renderable iff every selector in its model-identity-free store
/// requirements resolves in the store; unresolvable recipes are returned
/// as skips naming the missing fields (never a model-identity reason).
/// A composite whose maps do not fit the canvas size the caller named is a
/// skip too, naming the smallest size that holds it.
pub fn render_direct_recipes_from_store(
    source: &StoreFieldSource,
    request: &DirectBatchRequest,
    latest: &LatestRun,
    recipe_slugs: &[String],
    chunk_gate: Option<&dyn Fn()>,
) -> Result<DirectStoreOutcome, Box<dyn std::error::Error>> {
    let mut renderable = Vec::new();
    let mut skipped = Vec::new();
    for slug in recipe_slugs {
        let requirements = match plot_recipe_store_requirements(slug) {
            Ok(requirements) => requirements,
            Err(err) => {
                skipped.push(StoreRenderSkip {
                    slug: slug.clone(),
                    reason: format!("unknown plot recipe: {err}"),
                });
                continue;
            }
        };
        let missing: Vec<String> = requirements
            .iter()
            .filter_map(|requirement| match requirement.selector {
                Some(selector) => source
                    .resolve(&selector)
                    .is_none()
                    .then(|| selector.key()),
                None => Some(format!(
                    "{} (no canonical store selector exists for this field)",
                    requirement.field_key
                )),
            })
            .collect();
        if missing.is_empty() {
            renderable.push(slug.clone());
        } else {
            skipped.push(StoreRenderSkip {
                slug: slug.clone(),
                reason: format!("missing stored selector(s): {}", missing.join(", ")),
            });
        }
    }
    if renderable.is_empty() {
        return Ok(DirectStoreOutcome {
            rendered: Vec::new(),
            skipped,
        });
    }

    let mut load_field = |selector: &FieldSelector| source.fetch(selector);
    loop {
        let outcome = render_direct_recipes_chunked_from_loader(
            request,
            latest,
            &renderable,
            &mut load_field,
            direct_render_chunk_size(),
            chunk_gate,
            "rw-store",
            source.hour_path().display().to_string(),
            source.fetch_key(),
        );
        // A composite refused for its size stops its own drawing only: `--products all` on a small canvas still
        // draws every other product, and the refusal is reported as the skip it is.
        let refused = match outcome {
            Ok(rendered) => return Ok(DirectStoreOutcome { rendered, skipped }),
            Err(error) => *error.downcast::<CompositeDoesNotFit>()?,
        };
        renderable.retain(|slug| *slug != refused.slug);
        skipped.push(StoreRenderSkip {
            slug: refused.slug,
            reason: format!("not drawn at this size: {}", refused.size),
        });
        if renderable.is_empty() {
            return Ok(DirectStoreOutcome { rendered: Vec::new(), skipped });
        }
    }
}

/// Outcome of one derived/heavy-lane store render pass.
pub struct DerivedStoreOutcome {
    pub rendered: Vec<DerivedRenderedRecipe>,
    pub skipped: Vec<StoreRenderSkip>,
}

/// Render metadata for an arbitrary stored 2-D variable.
pub struct GenericRenderedVariable {
    pub variable: String,
    pub input_units: String,
    pub display_units: String,
    pub output_path: PathBuf,
    pub total_ms: u128,
    /// What the finished PNG maps to on the Earth, when the save path
    /// could publish it (gpuwm addition, VENDOR.md).
    pub georeference: Option<rustwx_render::PanelGeoReference>,
    /// Why `georeference` is `None`, from the save path itself.
    pub georeference_absent_reason: Option<String>,
}

/// Render an arbitrary `surface2d` variable through the same native map,
/// basemap, static design, and PNG writer used by production recipes.
/// Operationally recognized selector metadata retains its production style;
/// otherwise a deterministic full-finite-range generic style is used.
///
/// Vendor divergence from upstream fe56726: the finite range is computed
/// from the decoded plane itself rather than the writer-recorded tile
/// statistics (`stats_2d`), because this lane always decodes the full
/// plane anyway and the vendored rw-store predates the stats reader.
pub fn render_generic_store_variable(
    source: &StoreFieldSource,
    config: &super::StoreRenderConfig,
    storage_slot: u16,
    variable: &str,
) -> Result<GenericRenderedVariable, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let meta = source
        .surface_variable(variable)
        .ok_or_else(|| format!("stored 2-D variable {variable:?} does not exist"))?
        .clone();
    let mut stored = source.generic_grid(variable)?;
    let mut finite_range: Option<(f32, f32)> = None;
    for value in &stored.values {
        if value.is_finite() {
            finite_range = Some(match finite_range {
                None => (*value, *value),
                Some((lo, hi)) => (lo.min(*value), hi.max(*value)),
            });
        }
    }
    // Units by place (render-anywhere items 11, 36, 45): a stored plane drawn on a map wears the map's unit system,
    // as every product map does (rustwx_products::plot_design::UnitSystem::for_bounds).
    let _units = rustwx_products::plot_design::enter_unit_system(
        rustwx_products::plot_design::UnitSystem::for_bounds(config.domain.bounds),
    );
    // Style resolution ladder: the variable's own production style, then
    // the curated same-quantity mapping, then the generic full-range ramp.
    let style =
        operational_style_for_store_variable(variable, &meta.selector, &meta.units, config.model)
            .or_else(|| {
                curated_style_for_store_variable(
                    variable,
                    &meta.selector,
                    &meta.units,
                    config.model,
                )
            })
            .unwrap_or_else(|| {
                // The generic ramp is a correct fallback, not an error --
                // but say so, per variable, so an unstyled gallery frame is
                // traceable to a missing colortable mapping rather than to
                // a silent style decision.
                rustwx_render::advisory::advise(format!(
                    "GENERIC_STYLE\t{variable}\tno operational or curated colortable \
                     resolved; using the full-finite-range generic fill"
                ));
                generic_style_for_store_variable(variable, &meta.units, finite_range)
            });
    let bar_names = rustwx_products::viewer::curated_bar_names(variable, &style);
    if !style.convert.is_none() {
        for value in &mut stored.values {
            if value.is_finite() {
                *value = style.convert.apply(*value);
            }
        }
    }

    // The SAME frame geometry the direct lane gives named products
    // (visual-mode, domain-frame, and chrome-scale aware).  The plain
    // `map_frame_aspect_ratio` built a narrower frame whose subtitle row
    // truncated text that named products fit at the same canvas size.
    // Borrowed before `stored.grid` is moved into the field below; the
    // overlay pass needs the same mesh the projection was built from.
    let stored_lat = stored.grid.lat_deg.clone();
    let stored_lon = stored.grid.lon_deg.clone();
    // One ratio local feeds the map build, the published projection, and
    // the overlay pass below.  Rebuilding the expression at each use is
    // how a published transform ends up resolved through a different
    // frame than the one that was drawn.
    let target_ratio = direct_map_frame_aspect_ratio(
        ProductVisualMode::FilledMeteorology,
        config.output_width,
        config.output_height,
        source.projection(),
    );
    let projected = build_projected_map_with_projection(
        &stored.grid.lat_deg,
        &stored.grid.lon_deg,
        source.projection(),
        config.domain.bounds,
        target_ratio,
    )?;
    let field = Field2D::new(
        ProductKey::named(generic_variable_output_slug(variable)),
        style.display_units.clone(),
        stored.grid,
        stored.values,
    )?;
    let presentation = super::hour_presentation(config, storage_slot, source.exact_time())?;
    let (subtitle_left, subtitle_right) = generic_subtitle_row(config, &presentation);
    // The two units of this plane, for a theme's colour steps.
    rustwx_products::plot_design::name_unit_pair(
        &generic_variable_output_slug(variable),
        rustwx_products::viewer::store_variable_unit_pair(variable, &meta.selector, &meta.units, config.model),
    );
    let mut request = MapRenderRequest::from_core_field(field, style.scale);
    StaticPlotDesign::new(config.domain.bounds, ProductVisualMode::FilledMeteorology)
        .apply_to_request(&mut request);
    request.width = config.output_width;
    request.height = config.output_height;
    request.title = Some(style.title);
    request.cbar_tick_step = style.cbar_tick_step;
    request.render_density = style.colormap_options.render_density;
    request.legend = style.colormap_options.legend;
    request.cbar_names = bar_names;
    request.empty_note = style.empty_note;
    request.subtitle_left = Some(subtitle_left);
    request.subtitle_right = Some(subtitle_right);
    request.projected_domain = Some(ProjectedDomain {
        x: projected.projected_x,
        y: projected.projected_y,
        extent: projected.extent,
    });
    request.projected_lines = projected.lines;
    request.projected_polygons = projected.polygons;
    request.projected_place_labels.extend(projected.labels);
    request.inverse_raster_projection = projected.inverse_raster_projection;
    // gpuwm addition (VENDOR.md): publish the panel's own transform with
    // EXACTLY the arguments the `build_projected_map_with_projection`
    // call above took, so the georeference the save path emits can never
    // describe a different map than the one drawn.
    request.resolved_projection = Some(panel_resolved_projection(
        &stored_lat,
        &stored_lon,
        source.projection(),
        config.domain.bounds,
        target_ratio,
    )?);
    request.geographic_bounds = Some(config.domain.bounds);

    // gpuwm addition (VENDOR.md): the same `--overlays`/`--annotate`
    // payload the direct lane applies, projected with the SAME bounds and
    // aspect ratio this function's own `build_projected_map_with_projection`
    // call above used.  A generic `var:` panel and a named product panel
    // of the same run must carry the overlay in the same place.  Both are
    // `None` unless the flags were passed, so the default render is
    // byte-unchanged.
    if let Some(overlays) = config.geographic_overlays.as_ref() {
        overlays.apply(
            &mut request,
            &stored_lat,
            &stored_lon,
            source.projection(),
            config.domain.bounds,
            target_ratio,
        )?;
    }
    if let Some(annotations) = config.panel_annotations.as_ref() {
        annotations.apply(&mut request);
    }

    // The user's own scale for this plane (`var:NAME`), if one was set
    // (rustwx_products::plot_design::apply_user_scale).
    rustwx_products::plot_design::apply_user_scale(&format!("var:{variable}"), &mut request);
    std::fs::create_dir_all(&config.out_dir)?;
    // Same shape as the direct lane's artifact name --
    // `rustwx_{model}_{date}_{cycle}z_f{hour:03}_{domain}_{slug}{_suffix}.png`
    // -- so one gallery sorts named and generic products together.
    let suffix = presentation
        .output_suffix
        .as_deref()
        .map(|value| format!("_{value}"))
        .unwrap_or_default();
    let output_path = config.out_dir.join(format!(
        "rustwx_{}_{}_{}z_f{:03}_{}_{}{}.png",
        config.model.as_str().replace('-', "_"),
        config.date_yyyymmdd,
        config.cycle_utc,
        presentation.forecast_hour,
        config.domain.slug,
        generic_variable_output_slug(variable),
        suffix,
    ));
    let save_timing = save_png_profile_with_options(
        &request,
        &output_path,
        &PngWriteOptions {
            compression: config.png_compression,
        },
    )?;
    Ok(GenericRenderedVariable {
        variable: variable.to_string(),
        input_units: meta.units.clone(),
        display_units: style.display_units,
        output_path,
        total_ms: started.elapsed().as_millis(),
        georeference: save_timing.georeference,
        georeference_absent_reason: save_timing.georeference_absent_reason,
    })
}

/// The subtitle row for a generic render: the same shape named products
/// carry, so the same text always survives the renderer's width budget.
///
/// The right half is EXACTLY the provenance stamp and nothing else.  The
/// renderer measures the right subtitle and end-ellipsizes it inside a
/// half-row cap, so any variable/units segment sharing that string made
/// the stamp the casualty ("rw-store variable el [m] | sour...").  The
/// variable identity and stored units live in the TITLE row instead,
/// which has the full row width and its own ellipsis -- a long variable
/// name gives way there, never the stamp, and the left half (init /
/// lead / full valid time) keeps the width named products get.
pub(crate) fn generic_subtitle_row(
    config: &super::StoreRenderConfig,
    presentation: &super::HourPresentation,
) -> (String, String) {
    let left = presentation.subtitle_left.clone().unwrap_or_else(|| {
        rustwx_products::shared_context::model_time_subtitle(
            config.model,
            &config.date_yyyymmdd,
            config.cycle_utc,
            presentation.forecast_hour,
        )
    });
    let right = super::source_subtitle_override(config)
        .unwrap_or_else(|| format!("source: {}", config.source));
    (left, right)
}

/// Deterministic filename token for an arbitrary stored variable name,
/// spelled from the name itself and nothing else.
///
/// Lowercase ASCII letters, digits and `_` stand for themselves, which is
/// every byte of every variable the wrfout import writes, so a folder is
/// the variable's own name: `var_wrf_t2`.  Any other byte is written
/// `-XX` (its lowercase hex), and `-` is never written for itself, so the
/// spelling is reversible and two different names can never share a
/// folder -- which is the whole job the hash suffix used to do.
///
/// WHAT BREAKAGE THIS PREVENTS (gate law): the hash made every raw
/// variable's folder unreadable (`var_wrf_t2_1222df9c491fb635`) beside the
/// named product drawing the same grid, and a reader could not tell which
/// variable a folder held without decoding a hash.
///
/// The one bound: a spelling longer than [`GENERIC_TOKEN_MAX_BYTES`] would
/// not fit in a filename beside the rest of the engine's name, so only
/// such a name keeps the truncated-plus-hash form.
pub fn generic_variable_output_slug(variable: &str) -> String {
    let mut spelled = String::with_capacity(variable.len() + 4);
    for byte in variable.bytes() {
        if byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' {
            spelled.push(char::from(byte));
        } else {
            spelled.push_str(&format!("-{byte:02x}"));
        }
    }
    if spelled.len() <= GENERIC_TOKEN_MAX_BYTES {
        return format!("var_{spelled}");
    }
    hashed_generic_variable_output_slug(variable)
}

/// How long a spelled variable token may be before it no longer fits a
/// filename beside the engine's model, cycle, lead and domain tokens.
const GENERIC_TOKEN_MAX_BYTES: usize = 96;

/// The bounded form for a name too long to spell: the sanitized name,
/// truncated, plus an FNV-1a hash of the exact original.
fn hashed_generic_variable_output_slug(variable: &str) -> String {
    let mut safe = safe_artifact_component(variable);
    safe.truncate(56);
    let hash = variable
        .as_bytes()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    format!("var_{safe}_{hash:016x}")
}

fn safe_artifact_component(value: &str) -> String {
    let mut safe = String::with_capacity(value.len().min(64));
    let mut underscore = false;
    for byte in value.bytes() {
        let next = if byte.is_ascii_alphanumeric() {
            underscore = false;
            Some((byte as char).to_ascii_lowercase())
        } else if !underscore {
            underscore = true;
            Some('_')
        } else {
            None
        };
        if let Some(next) = next {
            safe.push(next);
        }
    }
    let safe = safe.trim_matches('_');
    if safe.is_empty() {
        "unnamed".to_string()
    } else {
        safe.to_string()
    }
}

/// Render the requested derived/heavy recipes from their precomputed store
/// grids through the derived lane's store-render seam (the same projected
/// crop, styles, scales, and save path the GRIB lane runs). A recipe is
/// renderable iff its slug-named grid exists in the hour; `theta_e_2m_10m_winds`
/// additionally needs the stored 10 m u/v planes for its barb overlay.
pub fn render_derived_recipes_from_store(
    source: &StoreFieldSource,
    request: &DerivedBatchRequest,
    cycle_utc: u8,
    recipe_slugs: &[String],
) -> Result<DerivedStoreOutcome, Box<dyn std::error::Error>> {
    use rustwx_core::CanonicalField;

    let mut grids = Vec::new();
    let mut renderable = Vec::new();
    let mut skipped = Vec::new();
    let mut winds: Option<(Vec<f64>, Vec<f64>)> = None;
    for slug in recipe_slugs {
        let stored = match source.generic_grid(slug) {
            Ok(stored) => stored,
            Err(RwStoreError::UnknownVariable(_)) => {
                skipped.push(StoreRenderSkip {
                    slug: slug.clone(),
                    reason: "not stored: ingest did not realize this recipe grid".to_string(),
                });
                continue;
            }
            Err(err) => return Err(format!("read derived grid '{slug}': {err}").into()),
        };
        // A plane stored in a unit its product's colour bar cannot be
        // reached from is not drawn: its numbers would be read in the
        // wrong unit.  Skipped by name, so the rest of the hour still draws.
        if let Err(reason) = store_plane_conversion(slug, &stored.units) {
            skipped.push(StoreRenderSkip {
                slug: slug.clone(),
                reason: format!("stored grid present but {reason}"),
            });
            continue;
        }
        if slug == "theta_e_2m_10m_winds" && winds.is_none() {
            let u10 = FieldSelector::height_agl(CanonicalField::UWind, 10);
            let v10 = FieldSelector::height_agl(CanonicalField::VWind, 10);
            if source.resolve(&u10).is_none() || source.resolve(&v10).is_none() {
                skipped.push(StoreRenderSkip {
                    slug: slug.clone(),
                    reason: "stored grid present but the 10 m u/v planes its barb overlay \
                             needs are not stored"
                        .to_string(),
                });
                continue;
            }
            let to_f64 =
                |field: SelectedField2D| field.values.iter().map(|&v| f64::from(v)).collect();
            winds = Some((to_f64(source.fetch(&u10)?), to_f64(source.fetch(&v10)?)));
        }
        grids.push(StoreProductGrid {
            slug: slug.clone(),
            units: stored.units,
            values: stored.values.iter().map(|&v| f64::from(v)).collect(),
        });
        renderable.push(slug.clone());
    }
    if renderable.is_empty() {
        return Ok(DerivedStoreOutcome {
            rendered: Vec::new(),
            skipped,
        });
    }

    let mut sub_request = request.clone();
    sub_request.recipe_slugs = renderable;
    let full_grid = source.full_grid();
    let rendered = render_derived_recipes_from_store_grids(
        &sub_request,
        cycle_utc,
        &full_grid,
        source.projection(),
        &grids,
        winds
            .as_ref()
            .map(|(u10, v10)| (u10.as_slice(), v10.as_slice())),
        vec![source.fetch_key()],
    )?;
    Ok(DerivedStoreOutcome { rendered, skipped })
}

#[cfg(test)]
mod generic_name_tests {
    use super::generic_variable_output_slug;

    #[test]
    fn an_imported_variable_is_filed_under_its_own_name() {
        assert_eq!(generic_variable_output_slug("wrf_t2"), "var_wrf_t2");
        assert_eq!(
            generic_variable_output_slug("geopotential_height_500hpa"),
            "var_geopotential_height_500hpa"
        );
    }

    #[test]
    fn names_that_sanitize_alike_never_share_a_folder_and_carry_no_hash() {
        let upper = generic_variable_output_slug("wrf_T2");
        let lower = generic_variable_output_slug("wrf_t2");
        let dashed = generic_variable_output_slug("wrf-t2");
        assert_ne!(upper, lower);
        assert_ne!(dashed, lower);
        assert_ne!(dashed, upper);
        assert_eq!(upper, "var_wrf_-542");
        assert_eq!(dashed, "var_wrf-2dt2");
        // The escape itself is escaped, so a name containing "-54" cannot
        // collide with one containing "T".
        assert_ne!(generic_variable_output_slug("wrf_-542"), upper);
    }

    #[test]
    fn only_a_name_too_long_for_a_filename_keeps_the_hashed_form() {
        let long = "x".repeat(200);
        let slug = generic_variable_output_slug(&long);
        assert!(slug.len() < 100, "{slug}");
        let hash = slug.rsplit('_').next().unwrap();
        assert_eq!(hash.len(), 16, "{slug}");
    }
}
