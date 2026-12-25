//! One 2-D plane -> one production PNG, for planes that are not a stored
//! model variable.
//!
//! `store_render::render_generic_store_variable` already does this for a
//! plane that IS a stored variable, and this is deliberately the same
//! sequence of calls: the same projected map and basemap
//! (`build_projected_map_with_projection`), the same frame aspect
//! (`direct_map_frame_aspect_ratio` at `FilledMeteorology`), the same
//! `StaticPlotDesign`, the same `save_png_profile_with_options`.  What it
//! adds is that the values may be anything -- an ensemble reduction, an
//! observation grid -- and that overlays and annotations can ride on top.
//!
//! **What this is not.**  It is not a layout engine.  Multi-panel sheets,
//! lead rows, verification pairs and evolution strips are composition over
//! finished panels, and `gpuwm/pair_compose.py` already does that with
//! Pillow ("pixels are pasted, never recomputed").  Nor is there a footer
//! BAND: `MapRenderRequest` has a title and three subtitle slots and no
//! fourth text region, so a multi-paragraph accuracy footer has nowhere
//! accurate to go and is not silently squeezed into a subtitle.

use std::path::{Path, PathBuf};
use rayon::prelude::*;

use rustwx_core::{Field2D, GridProjection, GridShape, LatLonGrid, ProductKey};
use rustwx_products::direct::{build_full_domain_projected_map_with_projection,
    full_domain_panel_resolved_projection, direct_map_frame_aspect_ratio,
    build_projected_map_with_projection, panel_resolved_projection,
    build_requested_projected_map_with_projection, requested_panel_resolved_projection,
    panel_frame_aspect, panel_map_on_plan, plan_panel_map};
use rustwx_products::plot_design::StaticPlotDesign;
use rustwx_render::{
    ColorScale, ContourLayer, LegendControls, MapRenderRequest, PngCompressionMode,
    PngWriteOptions, PolygonRole, ProductVisualMode, ProjectedDomain, ProjectedPolygonFill,
    RenderDensity,
    save_png_profile_with_options,
};

use crate::annotate::{MapOverlays, PanelAnnotations};

/// A [`PanelRequest`]'s width and height when no pixel size is asked for: the panel plans its own canvas from what it
/// shows (the grid's projected shape, or the requested box's), with the colour bar under a wide map and beside any
/// other, exactly as `rw_wrfbatch` plans a run's maps.
///
/// THE BREAKAGE THIS CLOSES (15 Dec 2026): the doors that draw through this module (comparison sheets, CF grids,
/// observation and probability grids, hub-height, solar, fire, ocean, inundation, storm-track and reference-snow maps)
/// defaulted to one fixed canvas, 1200 x 900 for most, so a wide or tall domain sat as a box in the middle of it: the
/// three maps of a 150 x 340 3 km domain's comparison sheet filled 22 % of it, and 67 % once planned from the map.
pub const PLANNED: u32 = 0;

/// A door's canvas from the pixel size its caller named: that size (the half not named from `default`), or
/// [`PLANNED`] when none was.
pub fn canvas_size(width: Option<u32>, height: Option<u32>, default: (u32, u32)) -> (u32, u32) {
    match (width, height) {
        (None, None) => (PLANNED, PLANNED),
        (width, height) => (width.unwrap_or(default.0), height.unwrap_or(default.1)),
    }
}

/// Everything one panel needs that is not the map itself.
pub struct PanelRequest<'a> {
    pub lat_deg: &'a [f32],
    pub lon_deg: &'a [f32],
    pub projection: Option<&'a GridProjection>,
    pub ny: usize,
    pub nx: usize,
    /// The filled plane, row-major, `ny * nx`.
    pub values: Vec<f32>,
    /// Filename/product token (`ens_mean_refl`, `obs_z_composite`).
    pub product_slug: String,
    pub title: String,
    pub display_units: String,
    pub scale: ColorScale,
    pub cbar_tick_step: Option<f64>,
    pub legend: LegendControls,
    pub render_density: RenderDensity,
    pub subtitle_left: String,
    pub subtitle_center: Option<String>,
    pub subtitle_right: String,
    /// The canvas in pixels, or [`PLANNED`] for both: a canvas planned from the map.
    pub width: u32,
    pub height: u32,
    /// Contour layers on the SAME grid (paintball members, analysis lines).
    pub contours: Vec<ContourLayer>,
    /// Draw the colourbar.  `false` for a panel whose fill carries no
    /// quantity -- a paintball sheet is contours over nothing, and a
    /// colourbar beside it invites reading a value off an empty scale.
    pub colorbar: bool,
    pub overlays: Option<&'a MapOverlays>,
    pub annotations: Option<&'a PanelAnnotations>,
    pub out_path: PathBuf,
}

/// Render, and return the path written.
pub fn render_panel(request: PanelRequest<'_>) -> Result<PathBuf, String> {
    render_panel_with(request, None, None).map(|(path, _)| path)
}

/// Render cell values without interpolation across categorical boundaries.
pub fn render_panel_cells(request: PanelRequest<'_>) -> Result<PathBuf, String> {
    render_panel_impl(request, None, None, true, None, Vec::new()).map(|(path, _)| path)
}

/// Keep inactive ocean cells in the raster itself. A separate underlay is
/// clipped by the inverse raster's alpha mask and disappears in missing cells.
/// The resulting alpha outline follows wet ocean, never an absent wave system.
pub fn render_panel_cells_with_missing(request: PanelRequest<'_>, missing: &[bool]) -> Result<PathBuf, String> {
    if missing.len()!=request.values.len(){return Err("missing partition mask shape differs".into())}
    let scale=request.scale.resolved_discrete();
    if scale.colors.is_empty()||scale.levels.len()!=scale.colors.len()+1{return Err("missing partition fill needs a valid discrete colour scale".into())}
    let pixels=request.values.par_iter().zip(missing).map(|(&v,&missing)|if missing{crate::coverage::NO_COVERAGE_FILL}else if !v.is_finite(){rustwx_render::Color::rgba(0,0,0,0)}else{let bin=scale.levels.partition_point(|x|*x<=v as f64).saturating_sub(1).min(scale.colors.len()-1);scale.colors[bin]}).collect();
    render_panel_impl(request, None, Some(pixels), true, None, Vec::new()).map(|(path, _)| path)
}

/// [`render_panel`], with the cells `unobserved` marks (row-major on the
/// request's grid) filled flat light grey UNDER the data raster, so an
/// observed panel shows where nothing was observed instead of leaving it
/// blank like an observed "nothing" (see [`crate::coverage`]).  `None` is
/// exactly [`render_panel`].
pub fn render_panel_with_unobserved(
    request: PanelRequest<'_>,
    unobserved: Option<&[bool]>,
) -> Result<PathBuf, String> {
    render_panel_with(request, unobserved, None).map(|(path, _)| path)
}

/// A sparse geographic product keeps the requested map frame even where
/// no moving-domain sample exists. Coverage masking does not crop context.
pub fn render_panel_with_unobserved_bounds(
    request: PanelRequest<'_>, unobserved: Option<&[bool]>,
    bounds: (f64,f64,f64,f64),
) -> Result<PathBuf,String> {
    render_panel_impl(request,unobserved,None,false,Some(bounds),Vec::new()).map(|(path,_)|path)
}

/// A geographic context raster shares the numeric field's exact fine grid.
/// The numeric values and legend remain available to the normal render path.
/// Returns the panel's map transform with the path, so the caller folds it
/// into its own georeference record; no per-picture sidecar is written (one
/// was, and every panel of every other door left a stray `.georef.json`).
pub fn render_panel_with_rgba(request:PanelRequest<'_>,rgba:Option<Vec<rustwx_render::Color>>)
    -> Result<(PathBuf,Option<rustwx_render::PanelGeoReference>),String> {
    render_panel_with(request, None, rgba)
}

/// The one panel body behind the three entries above.
fn render_panel_with(
    request: PanelRequest<'_>,
    unobserved: Option<&[bool]>,
    rgba: Option<Vec<rustwx_render::Color>>,
) -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    render_panel_impl(request, unobserved, rgba, false, None, Vec::new())
}

/// Render on an explicit geographic frame, shared by diagnostic and observation panels.
pub fn render_panel_bounds(request: PanelRequest<'_>, bounds: Option<(f64,f64,f64,f64)>) -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>),String> {
    render_panel_impl(request, None, None, false, bounds, Vec::new())
}

/// A panel of contour sets with a line key: the name of each set after a piece of its line, drawn in the colour bar's
/// slot beside the map when the panel has no colour bar (`rustwx_render::line_key`), never over the map. `areas` is a
/// colour a grid cell under the lines, `empty_note` what a map with nothing to draw says. A paintball or spaghetti map
/// names its members this way.
pub fn render_panel_keyed(request: PanelRequest<'_>, key: Vec<rustwx_render::LineKeyEntry>,
                          areas: Option<Vec<rustwx_render::Color>>, empty_note: Option<String>)
    -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    render_panel_noted(request, None, areas, false, None, key, empty_note)
}

/// The aspect of a panel of this grid when its canvas is planned ([`PLANNED`]): what a strip of such panels is
/// planned from.
pub fn planned_aspect(
    lat_deg: &[f32], lon_deg: &[f32], projection: Option<&GridProjection>, ny: usize, nx: usize,
) -> Result<f64, String> {
    let recovered = own_projection(lat_deg, lon_deg, projection, ny, nx);
    let bounds = grid_bounds(lat_deg, lon_deg, projection)?;
    panel_frame_aspect(lat_deg, lon_deg, projection.or(recovered.as_ref()), bounds, false)
        .map_err(|err| format!("plan the map canvas: {err}"))
}

/// The map of one panel, on one cell of a planned sheet or strip (`member`, which has no header and no bar of its
/// own), ready for the renderer and not written.
pub fn sheet_member(
    request: PanelRequest<'_>, unobserved: Option<&[bool]>, member: rustwx_render::CanvasPlan,
) -> Result<MapRenderRequest, String> {
    map_request(request, unobserved, None, false, None, Vec::new(), Some(member)).map(|(request, _)| request)
}

/// The projection the grid's own latitudes and longitudes lie straight on, when the caller has none to name.
/// A canvas sized to the whole grid needs it: a guessed cone, centred on the domain, turns a grid cut from another
/// model's, and the frame cut from the turned footprint loses its corners.
fn own_projection(
    lat_deg: &[f32], lon_deg: &[f32], projection: Option<&GridProjection>, ny: usize, nx: usize,
) -> Option<GridProjection> {
    if projection.is_some() { None } else { crate::mesh_projection::recover(lat_deg, lon_deg, ny, nx) }
}

/// The grid's bounds. A Cartesian model plane is framed on its own kilometres; the degree rules (half-degree
/// padding, longitude wrap) would stretch them.
fn grid_bounds(
    lat_deg: &[f32], lon_deg: &[f32], projection: Option<&GridProjection>,
) -> Result<(f64, f64, f64, f64), String> {
    let domain = if rustwx_core::is_cartesian_projection(projection) {
        rusty_weather::batch_render::cartesian_grid_domain_from_coordinates(lat_deg, lon_deg)?
    } else {
        rusty_weather::batch_render::native_grid_domain_from_coordinates(lat_deg, lon_deg)?
    };
    Ok(domain.bounds)
}

/// A chance map: each grid cell in the colour of its own chance, nothing blended with the cells beside it, and
/// `empty_note` on a map with no chance anywhere in place of the renderer's "No values to plot" (a 3.0.20 ensemble
/// gate, 21 Dec 2026: the chance of a 500 hPa height no member reached read as if the field had failed). A lone cell keeps a pixel where the grid has more cells than the map
/// has pixels (the renderer's keep_lone_subpixel_values).
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): blended with the clear cells around it, a cell with one member
/// of ten was over the drawn 10 % only at its very middle, so 112 of the 228 separate 40 dBZ areas of a 10-member map
/// were on no chance map.
pub fn render_panel_chance(request: PanelRequest<'_>, empty_note: Option<String>)
    -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    render_panel_noted(request, None, None, true, None, Vec::new(), empty_note)
}

/// A panel of a field's own values, with `empty_note` on a map where no value reaches the first class
/// ([`crate::ensemble_look::quiet_note`]). `None` is exactly [`render_panel_with_rgba`] without a raster of its own.
pub fn render_panel_values(request: PanelRequest<'_>, empty_note: Option<String>)
    -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    render_panel_noted(request, None, None, false, None, Vec::new(), empty_note)
}

/// [`render_panel_chance`] on an explicit geographic frame (a cyclone's common Earth grid).
pub fn render_panel_chance_bounds(request: PanelRequest<'_>, bounds: (f64,f64,f64,f64), empty_note: Option<String>)
    -> Result<PathBuf, String> {
    render_panel_noted(request, None, None, true, Some(bounds), Vec::new(), empty_note).map(|(path, _)| path)
}

fn render_panel_impl(
    request: PanelRequest<'_>,
    unobserved: Option<&[bool]>,
    rgba: Option<Vec<rustwx_render::Color>>,
    cells: bool,
    bounds: Option<(f64,f64,f64,f64)>,
    key: Vec<rustwx_render::LineKeyEntry>,
) -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    render_panel_noted(request, unobserved, rgba, cells, bounds, key, None)
}

fn render_panel_noted(
    request: PanelRequest<'_>,
    unobserved: Option<&[bool]>,
    rgba: Option<Vec<rustwx_render::Color>>,
    cells: bool,
    bounds: Option<(f64,f64,f64,f64)>,
    key: Vec<rustwx_render::LineKeyEntry>,
    empty_note: Option<String>,
) -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    let slug = request.product_slug.clone();
    let (mut map_request, out_path) = map_request(request, unobserved, rgba, cells, bounds, key, None)?;
    if empty_note.is_some() {
        // The ensemble's notes are made from the values of the map they stand on.
        map_request.empty_note = empty_note.map(rustwx_render::EmptyNote::Always);
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("create {}: {err}", parent.display()))?;
    }
    let timing=save_png_profile_with_options(
        &map_request,
        &out_path,
        &PngWriteOptions {
            compression: PngCompressionMode::default(),
        },
    )
    .map_err(|err| format!("{slug}: write PNG: {err}"))?;
    Ok((out_path, timing.georeference))
}

/// One panel as the renderer's own request, and where it is to be written. `member` is the sheet cell it is drawn
/// on; with none, the request's own canvas.
fn map_request(
    request: PanelRequest<'_>,
    unobserved: Option<&[bool]>,
    rgba: Option<Vec<rustwx_render::Color>>,
    cells: bool,
    bounds: Option<(f64,f64,f64,f64)>,
    key: Vec<rustwx_render::LineKeyEntry>,
    member: Option<rustwx_render::CanvasPlan>,
) -> Result<(MapRenderRequest, PathBuf), String> {
    let points = request.ny * request.nx;
    if request.lat_deg.len() != points || request.lon_deg.len() != points {
        return Err(format!(
            "{}: the {}x{} grid needs {points} coordinate pair(s); got lat {} lon {}",
            request.product_slug,
            request.ny,
            request.nx,
            request.lat_deg.len(),
            request.lon_deg.len()
        ));
    }
    if request.values.len() != points {
        return Err(format!(
            "{}: the {}x{} grid needs {points} value(s); got {}",
            request.product_slug,
            request.ny,
            request.nx,
            request.values.len()
        ));
    }
    for layer in &request.contours {
        if layer.data.len() != points {
            return Err(format!(
                "{}: a contour layer carries {} value(s) on a {points}-point grid",
                request.product_slug,
                layer.data.len()
            ));
        }
    }

    let grid_bounds = grid_bounds(request.lat_deg, request.lon_deg, request.projection)?;
    let frame_bounds = bounds.unwrap_or(grid_bounds);
    let mut request = request;
    let planned = if member.is_some() || (request.width, request.height) == (PLANNED, PLANNED) {
        let recovered = if bounds.is_some() { None } else {
            own_projection(request.lat_deg, request.lon_deg, request.projection, request.ny, request.nx)
        };
        let projection = request.projection.or(recovered.as_ref());
        let planned = match member {
            Some(member) => panel_map_on_plan(request.lat_deg, request.lon_deg, projection, frame_bounds,
                bounds.is_some(), member),
            None => {
                let (class, scale) = match rustwx_render::layout_mode() {
                    rustwx_render::LayoutMode::Auto { class, scale } => (class, scale),
                    rustwx_render::LayoutMode::Fixed => (rustwx_render::SizeClass::Standard, 1.0),
                };
                plan_panel_map(request.lat_deg, request.lon_deg, projection, frame_bounds, bounds.is_some(), class,
                    scale)
            }
        }
        .map_err(|err| format!("{}: plan the map canvas: {err}", request.product_slug))?;
        request.width = planned.plan.canvas_w;
        request.height = planned.plan.canvas_h;
        Some(planned)
    } else {
        None
    };
    let target_ratio = direct_map_frame_aspect_ratio(
        ProductVisualMode::FilledMeteorology,
        request.width,
        request.height,
        request.projection,
    );
    // A global regular grid needs the presentation builder's Robinson
    // frame and its matching inverse raster transform. The full-domain
    // builder used degrees with an inverse in metres, sampling only a
    // tiny equatorial neighbourhood across the map.
    let global_geographic = matches!(request.projection, None | Some(GridProjection::Geographic))
        && (frame_bounds.1 - frame_bounds.0).abs() >= 300.0
        && (frame_bounds.3 - frame_bounds.2).abs() >= 150.0;
    let resolve_projection = if bounds.is_some() { requested_panel_resolved_projection }
        else if global_geographic { panel_resolved_projection }
        else { full_domain_panel_resolved_projection };
    let build_projection = if bounds.is_some() { build_requested_projected_map_with_projection }
        else if global_geographic { build_projected_map_with_projection }
        else { build_full_domain_projected_map_with_projection };
    let (target_ratio, resolved, projected) = match planned {
        Some(planned) => (planned.target_ratio, planned.resolved, planned.projected),
        None => {
            let resolved = resolve_projection(request.lat_deg,request.lon_deg,
                request.projection,frame_bounds,target_ratio).map_err(|err|err.to_string())?;
            let projected = build_projection(
                request.lat_deg,
                request.lon_deg,
                request.projection,
                frame_bounds,
                target_ratio,
            )
            .map_err(|err| format!("{}: project map: {err}", request.product_slug))?;
            (target_ratio, resolved, projected)
        }
    };

    let grid = LatLonGrid {
        shape: GridShape {
            nx: request.nx,
            ny: request.ny,
        },
        lat_deg: request.lat_deg.to_vec().into(),
        lon_deg: request.lon_deg.to_vec().into(),
    };
    let field = Field2D::new(
        ProductKey::named(request.product_slug.clone()),
        request.display_units.clone(),
        grid,
        request.values,
    )
    .map_err(|err| format!("{}: build field: {err}", request.product_slug))?;

    let mut map_request = MapRenderRequest::from_core_field(field, request.scale);
    if cells {
        map_request.raster_sample_mode = rustwx_render::RasterSampleMode::Nearest;
        map_request.supersample_factor = 1;
    }
    if let Some(pixels)=rgba {
        map_request.rgba_grid=Some(rustwx_render::RgbaGridField::new(map_request.field.grid.clone(),pixels)
            .map_err(|err|format!("{}: context raster: {err}",request.product_slug))?);
    }
    StaticPlotDesign::new(frame_bounds, ProductVisualMode::FilledMeteorology)
        .apply_to_request(&mut map_request);
    // A requested diagnostic frame belongs to the extent, not the finite
    // weather footprint. Native-grid framing and recentering otherwise move
    // model and observation panels differently.
    if bounds.is_some() {
        map_request.domain_frame = Some(rustwx_render::DomainFrame::map_viewport_default());
    }
    map_request.width = request.width;
    map_request.height = request.height;
    map_request.chrome_scale = rustwx_products::shared_context::static_chrome_scale();
    map_request.title = Some(request.title);
    map_request.cbar_tick_step = request.cbar_tick_step;
    map_request.render_density = request.render_density;
    map_request.legend = request.legend;
    map_request.subtitle_left = Some(request.subtitle_left);
    map_request.subtitle_center = request.subtitle_center;
    // An empty right subtitle is a panel that carries no source label:
    // it is passed as none, so a theme's own label is not drawn in its
    // place and the left subtitle keeps the whole row.
    map_request.subtitle_right = (!request.subtitle_right.trim().is_empty())
        .then_some(request.subtitle_right);
    if let Some(mask) = unobserved {
        if mask.len() != points {
            return Err(format!(
                "{}: the coverage mask carries {} cell(s) on a {points}-point grid",
                request.product_slug,
                mask.len()
            ));
        }
        let rings = crate::coverage::fill_rings(
            mask,
            request.nx,
            request.ny,
            &projected.projected_x,
            &projected.projected_y,
        );
        if !rings.is_empty() {
            map_request.projected_data_polygons.push(ProjectedPolygonFill {
                rings,
                color: crate::coverage::NO_COVERAGE_FILL,
                role: PolygonRole::Generic,
            });
        }
    }
    map_request.projected_domain = Some(ProjectedDomain {
        x: projected.projected_x,
        y: projected.projected_y,
        extent: projected.extent,
    });
    map_request.projected_lines = projected.lines;
    map_request.projected_polygons = projected.polygons;
    map_request.projected_place_labels.extend(projected.labels);
    map_request.inverse_raster_projection = projected.inverse_raster_projection;
    map_request.resolved_projection = Some(resolved);
    map_request.geographic_bounds = Some(frame_bounds);
    map_request.contours = request.contours;
    map_request.colorbar = request.colorbar;
    map_request.line_key = key;
    map_request.member_plan = member;

    if let Some(overlays) = request.overlays {
        overlays.apply(
            &mut map_request,
            request.lat_deg,
            request.lon_deg,
            request.projection,
            frame_bounds,
            target_ratio,
        )?;
    }
    if let Some(annotations) = request.annotations {
        annotations.apply(&mut map_request);
    }

    Ok((map_request, request.out_path))
}

/// `<out_dir>/<domain>/<product>/<valid-day>/<stem>.png`.
///
/// The render folder layout is a standing project ruling ("case folder
/// -> domain -> product subfolders, organised at render time"), and 2.5.0's
/// `<out>/<domain>/<product>/<valid-day>/` extends it.  Filing at write
/// time rather than sorting afterwards is the whole point of the ruling, so
/// these binaries do it themselves rather than leaning on the Python
/// re-filer that only knows the `rw_wrfbatch` filename grammar.
pub fn layout_path(
    out_dir: &Path,
    domain_token: &str,
    product: &str,
    valid_day: &str,
    stem: &str,
) -> PathBuf {
    out_dir
        .join(safe_component(domain_token, "native_grid"))
        .join(safe_component(product, "product"))
        .join(safe_component(valid_day, "undated"))
        .join(format!("{}.png", safe_component(stem, "panel")))
}

/// A filename component with every separator collapsed.
///
/// `.` survives because a 3:1 nest of a 12 km parent is 1.333 km and
/// `d03-1_333km` reads as a typo (the same rule `batch_render::safe_slug`
/// applies).  But a RUN of dots does not survive: these components come
/// from a caller-supplied product name and a file-derived valid day, and
/// `..` in a path element is a directory traversal.  Runs collapse to one
/// dot and leading/trailing dots are trimmed, so `../../etc` is `etc` and
/// `..` alone is the fallback.
pub fn safe_component(value: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut underscore = false;
    let mut dot = false;
    for character in value.trim().chars() {
        if character == '.' {
            if !dot {
                dot = true;
                underscore = false;
                out.push('.');
            }
            continue;
        }
        dot = false;
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
            underscore = false;
            out.push(character.to_ascii_lowercase());
        } else if !underscore {
            underscore = true;
            out.push('_');
        }
    }
    let trimmed = out.trim_matches(|c| c == '_' || c == '.').to_string();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_is_domain_then_product_then_valid_day() {
        let path = layout_path(
            Path::new("out"),
            "d02-1km",
            "ens_mean_refl",
            "1974-04-03",
            "arwen_ens_mean_refl_19740403_1800z",
        );
        assert_eq!(
            path,
            Path::new("out")
                .join("d02-1km")
                .join("ens_mean_refl")
                .join("1974-04-03")
                .join("arwen_ens_mean_refl_19740403_1800z.png")
        );
    }

    #[test]
    fn a_component_never_becomes_a_path_element() {
        assert_eq!(safe_component("../../etc", "x"), "etc");
        assert_eq!(safe_component("..", "fallback"), "fallback");
        assert_eq!(safe_component("d03-1.333km", "x"), "d03-1.333km");
        assert_eq!(safe_component("   ", "fallback"), "fallback");
        assert_eq!(safe_component("A B/C", "x"), "a_b_c");
        for probe in ["..", "../x", "a/../b", "\\..\\", "..."] {
            let component = safe_component(probe, "fallback");
            assert!(!component.contains(".."), "{probe} -> {component}");
            assert!(!component.contains(['/', '\\']), "{probe} -> {component}");
        }
    }
}
