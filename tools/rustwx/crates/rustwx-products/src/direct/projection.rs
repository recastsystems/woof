use rustwx_core::GridProjection;
use rustwx_render::{
    BasemapDetail, DomainFrame, DomainFrameSource, GeographicClipBounds, InverseRasterProjection,
    ProductVisualMode, ProjectedFrameSource, ProjectedMap, ProjectedMapBuildOptions,
};

use crate::shared_context::static_chrome_scale;

use super::domain::{
    is_global_scale_domain, longitude_bounds_span_deg, normalize_longitude_for_bounds,
};

pub fn build_projected_map(
    lat_deg: &[f32],
    lon_deg: &[f32],
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    build_projected_map_with_projection(lat_deg, lon_deg, None, bounds, target_ratio)
}

/// The projection when it is a flat model plane (an idealized grid whose
/// coordinates are kilometres, `GridProjection::Cartesian`).
fn cartesian(projection: Option<&GridProjection>) -> Option<&GridProjection> {
    projection.filter(|projection| projection.is_cartesian())
}

/// The one way every panel of a Cartesian model plane is built, whatever
/// builder the lane calls: the whole grid on its own kilometre plane, no
/// basemap, no lat/lon frame (the domain's "bounds" are kilometres, and
/// every bounds rule below -- projection choice, global test, county and
/// place-name tables, padding -- reads them as degrees), and the
/// renderer's own kilometre axes.
///
/// THE BREAKAGE THIS PREVENTS (gpuwm 3.0.11 user runs, 4 Dec 2026): a
/// `gpuwm les-batch` history could not be drawn at all; sent through the
/// bounds rules its 14 km box would have been framed as a 14 degree box
/// and given a projection, a coastline and place names it does not have.
fn cartesian_map_options(
    projection: &GridProjection,
    target_ratio: f64,
) -> ProjectedMapBuildOptions {
    let mut options = ProjectedMapBuildOptions::full_domain(target_ratio)
        .with_projection(projection.clone())
        .without_basemap();
    options.domain.pad_fraction = 0.0;
    options
}

fn build_cartesian_projected_map(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: &GridProjection,
    target_ratio: f64,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    rustwx_render::build_projected_map_with_options(
        lat_deg,
        lon_deg,
        &cartesian_map_options(projection, target_ratio),
    )
}

pub fn build_projected_map_with_projection(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    build_framed_map(lat_deg, lon_deg, projection, bounds, target_ratio, planned_grid_frame(bounds))
}

/// The map one cell of a sheet is drawn on, at the cell's own aspect: a planned frame under either layout, because a
/// sheet's cells are planned whether its canvas was sized from the domain or named by the caller. On a named canvas the
/// cell can be far smaller than the maps the layer table was written for, so it also loses the lines it has no room
/// for ([`drop_layers_the_cell_is_too_small_for`]).
pub(super) fn build_sheet_member_map(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    member: &rustwx_render::CanvasPlan,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    let planned = frame_can_be_planned(bounds);
    let mut projected = build_framed_map(lat_deg, lon_deg, projection, bounds, member.map_aspect, planned)?;
    if !rustwx_render::auto_layout_active() && cartesian(projection).is_none() {
        drop_layers_the_cell_is_too_small_for(&mut projected, bounds, member);
    }
    Ok(projected)
}

/// The layer table says which lines a frame of so many kilometres carries on a map of the standard size. A sheet's cell
/// on a small named canvas is drawn with the same one- and two-pixel lines in a fraction of the pixels, so the county
/// mesh and the lake outlines are also dropped by the kilometres one of its pixels stands for (`sheet.fixed`).
///
/// THE BREAKAGE THIS PREVENTS (15 Dec 2026): on a 101 x 78 pixel map of a 3 km Ohio valley run the counties of Kentucky
/// and West Virginia were one grey block over the cloud cover, and on a 119 x 83 map of CONUS the lakes of Manitoba and
/// Ontario were another.
fn drop_layers_the_cell_is_too_small_for(
    projected: &mut ProjectedMap,
    bounds: (f64, f64, f64, f64),
    member: &rustwx_render::CanvasPlan,
) {
    let km_per_px = frame_short_side_km(bounds) / f64::from(member.canvas_w.min(member.canvas_h).max(1));
    let fixed = &rustwx_render::LayoutTable::builtin().sheet.fixed;
    projected.lines.retain(|line| match line.role {
        rustwx_render::LineworkRole::County => km_per_px <= fixed.counties_max_km_per_px,
        rustwx_render::LineworkRole::Lake => km_per_px <= fixed.lakes_max_km_per_px,
        _ => true,
    });
}

/// `planned`: the frame is the grid's own box, laid out by a canvas plan ([`planned_grid_frame`]).
fn build_framed_map(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
    planned: bool,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    if let Some(plane) = cartesian(projection) {
        return build_cartesian_projected_map(lat_deg, lon_deg, plane, target_ratio);
    }
    if full_domain_projected_frame_enabled(projection, bounds) {
        return build_full_domain_framed_map(lat_deg, lon_deg, projection, bounds, target_ratio, planned);
    }

    let (options, frame_bounds) =
        presentation_framed_map_options(projection, bounds, target_ratio, planned);
    let mut projected =
        rustwx_render::build_projected_map_with_options(lat_deg, lon_deg, &options)?;
    projected.inverse_raster_projection =
        presentation_inverse_raster(projection, bounds, frame_bounds, lat_deg, lon_deg);
    drop_layers_the_frame_is_too_large_for(&mut projected, bounds, planned);
    Ok(projected)
}

/// The regular-grid inverse raster of a presentation map: the family the map itself is drawn in.
///
/// The map's projection is chosen from the requested bounds; a geographic map's frame is then widened to the canvas
/// aspect (`frame_bounds`). Choosing the inverse again from the widened frame can name another family: a 95 by 45
/// degree box over North America is a broad continent (geographic), and its frame widened to 95 by 71 degrees is a
/// North America Lambert candidate. The fill was then sampled through a Lambert inverse onto a frame laid out in
/// degrees, so every pixel read one edge column of the grid.
///
/// THE BREAKAGE THIS PREVENTS (store-is-the-record proof, 24 Nov 2026): all 603 maps of the 23 Nov 18Z kept store's
/// 9.3 km tier (-144.5 to -49.5 E, 16.4 to 61.1 N) came out one flat colour or empty and were reported drawn, while
/// the bare frames of the same store were right. Where both choices agree (every other view) the inverse is exactly
/// what it was.
fn presentation_inverse_raster(
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    frame_bounds: (f64, f64, f64, f64),
    lat_deg: &[f32],
    lon_deg: &[f32],
) -> Option<InverseRasterProjection> {
    let inverse = inverse_raster_projection_for_latlon_mesh(projection, frame_bounds, lat_deg, lon_deg)?;
    let drawn = presentation_projection_for_bounds(projection, bounds, projection_presentation_variant());
    match drawn {
        Some(drawn) if std::mem::discriminant(&drawn) != std::mem::discriminant(&inverse.projection) => {
            let mut aligned = inverse_raster_projection_for_latlon_mesh(projection, bounds, lat_deg, lon_deg)?;
            if std::mem::discriminant(&aligned.projection) != std::mem::discriminant(&drawn) {
                return None; // no regular-grid inverse of the drawn family: the forward raster draws it
            }
            // The frame drawn is the widened one: clip and centre on it, as the inverse did before.
            aligned.clip_bounds = inverse_raster_clip_bounds(frame_bounds, &aligned.projection);
            if matches!(aligned.projection, rustwx_render::ProjectionSpec::Geographic) {
                aligned.reference_longitude_deg = Some(center_longitude_for_bounds(frame_bounds));
            }
            Some(aligned)
        }
        _ => Some(inverse),
    }
}

/// The short side of a frame, in km, from its geographic bounds.
pub fn frame_short_side_km(bounds: (f64, f64, f64, f64)) -> f64 {
    const KM_PER_DEG: f64 = 111.32;
    let mid_lat = (0.5 * (bounds.2 + bounds.3)).to_radians();
    let height = (bounds.3 - bounds.2).abs() * KM_PER_DEG;
    let width = longitude_bounds_span_deg(bounds) * KM_PER_DEG * mid_lat.cos().abs();
    width.min(height)
}

/// A planned frame drops the county mesh when its short side is past the
/// layer table's county limit.
fn drop_layers_the_frame_is_too_large_for(
    projected: &mut ProjectedMap,
    bounds: (f64, f64, f64, f64),
    planned: bool,
) {
    if !planned {
        return;
    }
    let layers = &rustwx_render::LayoutTable::builtin().layers;
    if !layers.counties_visible(frame_short_side_km(bounds)) {
        projected
            .lines
            .retain(|line| line.role != rustwx_render::LineworkRole::County);
    }
}

/// The place labels a planned frame carries: the catalog density the layer
/// table names for the frame's short side.  `None` under fixed layout, and
/// `None` on a Cartesian model plane, which has no places (its bounds are
/// kilometres; read as degrees they name somewhere in the Gulf of Guinea).
pub fn planned_place_labels(
    bounds: (f64, f64, f64, f64),
    projection: Option<&GridProjection>,
) -> Option<crate::places::PlaceLabelOverlay> {
    if cartesian(projection).is_some() || !planned_grid_frame(bounds) {
        return None;
    }
    let row = rustwx_render::LayoutTable::builtin()
        .layers
        .place_row(frame_short_side_km(bounds))?;
    let density = match row.tier.as_str() {
        "dense" => crate::places::PlaceLabelDensityTier::Dense,
        "major_and_aux" => crate::places::PlaceLabelDensityTier::MajorAndAux,
        "major" => crate::places::PlaceLabelDensityTier::Major,
        _ => return None,
    };
    Some(crate::places::PlaceLabelOverlay {
        density,
        included_place_slugs: Vec::new(),
        frame_plan: Some(crate::places::PlaceFramePlan {
            max_count: row.max_count,
            min_center_spacing_km: row.min_spacing_km,
        }),
    })
}

/// The options (and the frame bounds they were derived from) that
/// [`build_projected_map_with_projection`] builds for a non-full-domain
/// frame.
///
/// gpuwm divergence (VENDOR.md): a pure extraction of the body that was
/// inline above, so [`project_points_with_projection`] can reuse the exact
/// same option build.  A second, hand-copied option build is how a marker
/// ends up half a frame away from the fill it is annotating.
fn presentation_projected_map_options(
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> (ProjectedMapBuildOptions, (f64, f64, f64, f64)) {
    presentation_framed_map_options(projection, bounds, target_ratio, planned_grid_frame(bounds))
}

fn presentation_framed_map_options(
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
    planned_frame: bool,
) -> (ProjectedMapBuildOptions, (f64, f64, f64, f64)) {
    let variant = projection_presentation_variant();
    let presentation_projection = presentation_projection_for_bounds(projection, bounds, variant);
    let frame_bounds = presentation_frame_bounds_for_projection(
        bounds,
        presentation_projection.as_ref(),
        target_ratio,
    );
    let mut options = ProjectedMapBuildOptions::from_bounds(frame_bounds, target_ratio);
    if planned_frame {
        // The frame is the grid's own projected box: the canvas was sized
        // to it, so there is nothing to pad and no lat/lon rectangle to
        // widen it past the grid's edges.
        options.domain.frame_source = ProjectedFrameSource::FullDomain;
    } else if straight_western_projection_enabled(bounds) {
        options = options
            .with_geographic_grid_intersection_frame(frame_bounds)
            .with_natural_frame_aspect();
    }
    if let Some(presentation_projection) = presentation_projection {
        let reference_latitude =
            reference_latitude_for_projection_variant(variant, projection, frame_bounds);
        options = options.with_projection(presentation_projection);
        if let Some(reference_latitude) = reference_latitude {
            options.domain.reference_latitude_deg = Some(reference_latitude);
        }
    }
    options = options.with_basemap_detail(basemap_detail_for_bounds(frame_bounds));
    options.domain.pad_fraction = if planned_frame {
        0.0
    } else {
        presentation_pad_fraction_for_bounds(frame_bounds)
    };
    (options, frame_bounds)
}

/// Whether this frame is laid out by the canvas plan: auto layout is on
/// and the domain is regional.  A global frame keeps its padded Robinson
/// silhouette.
fn planned_grid_frame(bounds: (f64, f64, f64, f64)) -> bool {
    // A zoom (`--bounds`) is framed on its own box; the canvas is planned
    // from that box's shape in `natural_grid_aspect`.  Breakage it prevents:
    // the auto canvas drew the whole grid and dropped the requested zoom, so
    // a lake close-up was cut from a whole-domain picture afterwards and lost
    // its title's end and its colour bar's legibility.
    rustwx_render::auto_layout_active() && frame_can_be_planned(bounds)
}

/// The domain half of [`planned_grid_frame`]: a regional frame that is not a zoom. All there is to ask of a sheet's
/// cell, which is planned under either layout.
fn frame_can_be_planned(bounds: (f64, f64, f64, f64)) -> bool {
    !is_global_scale_domain(bounds) && !crate::shared_context::zoom_frame_requested()
}

/// The grid's own projected aspect (width over height) in the projection
/// its panels are drawn in: the frame a planned canvas is sized from.
pub fn natural_grid_aspect(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
) -> Result<f64, Box<dyn std::error::Error>> {
    if let Some(plane) = cartesian(projection) {
        let mut domain = cartesian_map_options(plane, 1.0).domain;
        domain.fit_to_target_aspect = false;
        let projected = rustwx_render::build_projected_domain(lat_deg, lon_deg, &domain)?;
        let dx = projected.extent.x_max - projected.extent.x_min;
        let dy = projected.extent.y_max - projected.extent.y_min;
        return if dx.is_finite() && dy.is_finite() && dx > 0.0 && dy > 0.0 {
            Ok(dx / dy)
        } else {
            Err("the plane grid's extent is empty".into())
        };
    }
    if is_global_scale_domain(bounds) {
        return Ok(GLOBAL_FRAME_ASPECT);
    }
    let planned = frame_can_be_planned(bounds);
    let options = if full_domain_projected_frame_enabled(projection, bounds) {
        full_domain_framed_map_options(lat_deg, lon_deg, projection, bounds, 1.0, planned)
    } else {
        let zoom = crate::shared_context::zoom_frame_requested();
        let ratio = if zoom { requested_degree_aspect(bounds) } else { 1.0 };
        presentation_framed_map_options(projection, bounds, ratio, planned).0
    };
    let mut domain = options.domain;
    if !crate::shared_context::zoom_frame_requested() {
        domain.frame_source = ProjectedFrameSource::FullDomain;
    }
    domain.pad_fraction = 0.0;
    domain.fit_to_target_aspect = false;
    let projected = rustwx_render::build_projected_domain(lat_deg, lon_deg, &domain)?;
    let dx = projected.extent.x_max - projected.extent.x_min;
    let dy = projected.extent.y_max - projected.extent.y_min;
    if dx.is_finite() && dy.is_finite() && dx > 0.0 && dy > 0.0 {
        Ok(dx / dy)
    } else {
        Err("the grid's projected extent is empty".into())
    }
}

/// The shape of a requested box in degrees: what a map drawn in plain longitude and latitude is planned from.
///
/// THE BREAKAGE THIS CLOSES: such a map's box is widened to the aspect it is asked for, and the planner asked for 1,
/// so every zoom of a latitude-longitude map got a square canvas and a frame of more degrees than were requested.
fn requested_degree_aspect(bounds: (f64, f64, f64, f64)) -> f64 {
    let aspect = longitude_bounds_span_deg(bounds) / (bounds.3 - bounds.2).abs().max(1.0e-6);
    if aspect.is_finite() && aspect > 0.0 { aspect } else { 1.0 }
}

/// A global frame's fixed aspect: Robinson is about twice as wide as tall.
const GLOBAL_FRAME_ASPECT: f64 = 2.0;

/// Plan and register the canvas for a grid when auto layout is on, and
/// return it.  `None` in fixed mode: the caller keeps its pixel size.
pub fn plan_canvas_for_grid(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
) -> Result<Option<rustwx_render::CanvasPlan>, Box<dyn std::error::Error>> {
    let rustwx_render::LayoutMode::Auto { class, scale } = rustwx_render::layout_mode() else {
        return Ok(None);
    };
    let aspect = natural_grid_aspect(lat_deg, lon_deg, projection, bounds)?;
    let plan = rustwx_render::LayoutTable::builtin().plan_map(aspect, class, scale);
    rustwx_render::register_canvas_plan(plan);
    Ok(Some(plan))
}

/// Where `(lat, lon)` degree pairs land in the projected space
/// [`build_projected_map_with_projection`] produced for the same mesh,
/// projection, bounds and aspect ratio.
///
/// gpuwm addition (VENDOR.md).  This is the seam every hand-rolled
/// matplotlib overlay in the tree needed and could not have: radar sites
/// and their range rings, SPC storm reports, a domain-boundary box, tile
/// seams.  Additive -- no existing caller.
pub fn project_points_with_projection(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
    points: &[(f64, f64)],
) -> Result<Vec<(f64, f64)>, Box<dyn std::error::Error>> {
    // A plane refuses degree points by name (rustwx-render).
    let options = if let Some(plane) = cartesian(projection) {
        cartesian_map_options(plane, target_ratio)
    } else if full_domain_projected_frame_enabled(projection, bounds) {
        full_domain_projected_map_options(lat_deg, lon_deg, projection, bounds, target_ratio)
    } else {
        presentation_projected_map_options(projection, bounds, target_ratio).0
    };
    rustwx_render::project_geographic_points_with_options(lat_deg, lon_deg, &options, points)
}

/// The projection a panel is actually drawn in, with every parameter the
/// builder derives from the data resolved.
///
/// gpuwm addition (VENDOR.md).  A finished PNG published its projection
/// nowhere, so anything wanting to draw on top of one had to recover the
/// mapping by registration -- which cannot work, because a global panel is
/// Robinson and no linear fit describes Robinson.  This returns the
/// renderer's own answer instead.
///
/// It selects options through the SAME two-branch choice
/// [`build_projected_map_with_projection`] makes, for the same reason
/// [`project_points_with_projection`] does: the full-domain branch and the
/// presentation branch resolve different reference parameters, and a
/// published transform that took the other branch describes a different
/// map than the one that was drawn.
pub fn panel_resolved_projection(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> Result<rustwx_render::ResolvedProjection, Box<dyn std::error::Error>> {
    let options = if let Some(plane) = cartesian(projection) {
        cartesian_map_options(plane, target_ratio)
    } else if full_domain_projected_frame_enabled(projection, bounds) {
        full_domain_projected_map_options(lat_deg, lon_deg, projection, bounds, target_ratio)
    } else {
        presentation_projected_map_options(projection, bounds, target_ratio).0
    };
    rustwx_render::resolved_projection_for_options(lat_deg, lon_deg, &options.domain)
}

/// The resolved projection of a panel built through
/// [`build_requested_projected_map_with_projection`] -- the requested-frame
/// variant the RRFS-A derived lane draws in.
///
/// gpuwm addition (VENDOR.md).  That builder never takes the two-branch
/// full-domain choice, so [`panel_resolved_projection`] would resolve the
/// wrong options for it on any domain where the branches differ.  This
/// reuses [`presentation_projected_map_options`], which is the extracted
/// body of that builder's option construction, for the same
/// cannot-disagree reason the other resolvers reuse theirs.
pub fn requested_panel_resolved_projection(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> Result<rustwx_render::ResolvedProjection, Box<dyn std::error::Error>> {
    let options = match cartesian(projection) {
        Some(plane) => cartesian_map_options(plane, target_ratio),
        None => presentation_projected_map_options(projection, bounds, target_ratio).0,
    };
    rustwx_render::resolved_projection_for_options(lat_deg, lon_deg, &options.domain)
}

pub fn build_requested_projected_map_with_projection(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    if let Some(plane) = cartesian(projection) {
        return build_cartesian_projected_map(lat_deg, lon_deg, plane, target_ratio);
    }
    // The option build is [`presentation_projected_map_options`] -- this
    // body was a byte-identical inline copy of it, collapsed (VENDOR.md)
    // when [`requested_panel_resolved_projection`] started resolving the
    // published transform through the shared extraction: two copies of
    // one option build is how a published transform drifts from the map
    // that was drawn.
    let (options, frame_bounds) =
        presentation_projected_map_options(projection, bounds, target_ratio);
    let mut projected =
        rustwx_render::build_projected_map_with_options(lat_deg, lon_deg, &options)?;
    projected.inverse_raster_projection =
        presentation_inverse_raster(projection, bounds, frame_bounds, lat_deg, lon_deg);
    Ok(projected)
}

pub fn build_natural_projected_map_with_projection(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    build_natural_projected_map_with_projection_inner(
        lat_deg,
        lon_deg,
        projection,
        bounds,
        target_ratio,
        None,
    )
}

pub fn build_natural_projected_map_with_projection_and_basemap_padding(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
    line_pad_fraction: f64,
    polygon_pad_fraction: f64,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    build_natural_projected_map_with_projection_inner(
        lat_deg,
        lon_deg,
        projection,
        bounds,
        target_ratio,
        Some((line_pad_fraction, polygon_pad_fraction)),
    )
}

fn build_natural_projected_map_with_projection_inner(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
    basemap_padding: Option<(f64, f64)>,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    if let Some(plane) = cartesian(projection) {
        let mut options = cartesian_map_options(plane, target_ratio).with_natural_frame_aspect();
        options.domain.pad_fraction = 0.0;
        return Ok(rustwx_render::build_projected_map_with_options(lat_deg, lon_deg, &options)?);
    }
    let variant = projection_presentation_variant();
    let presentation_projection = presentation_projection_for_bounds(projection, bounds, variant);
    let frame_bounds = bounds;
    let mut options = ProjectedMapBuildOptions::from_bounds(frame_bounds, target_ratio)
        .with_geographic_grid_intersection_frame(frame_bounds)
        .with_natural_frame_aspect();
    if let Some(presentation_projection) = presentation_projection {
        let reference_latitude =
            reference_latitude_for_projection_variant(variant, projection, frame_bounds);
        options = options.with_projection(presentation_projection);
        if let Some(reference_latitude) = reference_latitude {
            options.domain.reference_latitude_deg = Some(reference_latitude);
        }
    }
    options = options.with_basemap_detail(basemap_detail_for_bounds(frame_bounds));
    if let Some((line_pad_fraction, polygon_pad_fraction)) = basemap_padding {
        options = options.with_basemap_padding(line_pad_fraction, polygon_pad_fraction);
    }
    options.domain.pad_fraction = presentation_pad_fraction_for_bounds(frame_bounds);
    let mut projected =
        rustwx_render::build_projected_map_with_options(lat_deg, lon_deg, &options)?;
    projected.inverse_raster_projection =
        inverse_raster_projection_for_latlon_mesh(projection, frame_bounds, lat_deg, lon_deg);
    Ok(projected)
}

/// The same pure extraction as [`presentation_projected_map_options`], for
/// the full-domain frame branch (VENDOR.md).
fn full_domain_projected_map_options(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> ProjectedMapBuildOptions {
    full_domain_framed_map_options(
        lat_deg, lon_deg, projection, bounds, target_ratio, planned_grid_frame(bounds),
    )
}

fn full_domain_framed_map_options(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
    planned: bool,
) -> ProjectedMapBuildOptions {
    let mut options = ProjectedMapBuildOptions::full_domain(target_ratio);
    if let Some(projection) = projection {
        options = options.with_projection(projection.clone());
    }
    let basemap_bounds = latlon_mesh_bounds(lat_deg, lon_deg).unwrap_or(bounds);
    options = options.with_basemap_detail(basemap_detail_for_bounds(basemap_bounds));
    options.domain.pad_fraction = if planned {
        0.0
    } else {
        full_domain_projected_frame_pad_fraction()
    };
    options
}

pub fn build_full_domain_projected_map_with_projection(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    build_full_domain_framed_map(
        lat_deg, lon_deg, projection, bounds, target_ratio, planned_grid_frame(bounds),
    )
}

fn build_full_domain_framed_map(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
    planned: bool,
) -> Result<ProjectedMap, Box<dyn std::error::Error>> {
    if let Some(plane) = cartesian(projection) {
        return build_cartesian_projected_map(lat_deg, lon_deg, plane, target_ratio);
    }
    let options =
        full_domain_framed_map_options(lat_deg, lon_deg, projection, bounds, target_ratio, planned);
    let basemap_bounds = latlon_mesh_bounds(lat_deg, lon_deg).unwrap_or(bounds);
    let mut projected =
        rustwx_render::build_projected_map_with_options(lat_deg, lon_deg, &options)?;
    projected.inverse_raster_projection =
        inverse_raster_projection_for_latlon_mesh(projection, basemap_bounds, lat_deg, lon_deg);
    if let Some(inverse) = &mut projected.inverse_raster_projection {
        // A full-domain frame uses the native/inferred projector above.
        // The regular-grid inverse must use that exact projector too; the
        // presentation projector can be a different family, leaving every
        // otherwise valid weather pixel outside the frame (cyclone proof).
        let resolved = rustwx_render::resolved_projection_for_options(lat_deg, lon_deg, &options.domain)?;
        inverse.projection = resolved.spec();
        inverse.reference_latitude_deg = match resolved {
            rustwx_render::ResolvedProjection::LambertConformal { reference_latitude_deg, .. } => Some(reference_latitude_deg),
            _ => None,
        };
        inverse.reference_longitude_deg = match resolved {
            rustwx_render::ResolvedProjection::Geographic { central_meridian_deg } => Some(central_meridian_deg),
            _ => None,
        };
        inverse.clip_bounds = inverse_raster_clip_bounds(basemap_bounds, &inverse.projection);
    }
    drop_layers_the_frame_is_too_large_for(&mut projected, bounds, planned);
    Ok(projected)
}

/// One panel's canvas and map, planned together from what the panel shows.
pub struct PlannedPanelMap {
    pub plan: rustwx_render::CanvasPlan,
    /// The map frame's aspect on that canvas.
    pub target_ratio: f64,
    pub projected: ProjectedMap,
    pub resolved: rustwx_render::ResolvedProjection,
}

/// The map options of one panel's frame: the whole grid on its own projected box, or (`requested`, and on a whole
/// globe) the geographic box `bounds`.
fn panel_options(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    requested: bool,
    ratio: f64,
) -> ProjectedMapBuildOptions {
    match cartesian(projection) {
        Some(plane) => cartesian_map_options(plane, ratio),
        None if requested || is_global_scale_domain(bounds) => {
            presentation_framed_map_options(projection, bounds, ratio, false).0
        }
        None => full_domain_framed_map_options(lat_deg, lon_deg, projection, bounds, ratio, true),
    }
}

/// The projected aspect (width over height) of one panel's frame: the whole grid, the requested `bounds`
/// (`requested`), or a whole globe. What a canvas, or a strip's cells, are shaped to.
///
/// The frame is an argument, not the process-wide layout mode and zoom request [`natural_grid_aspect`] reads, so a
/// door that draws a requested box and whole grids on several threads gives each its own shape.
pub fn panel_frame_aspect(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    requested: bool,
) -> Result<f64, Box<dyn std::error::Error>> {
    if cartesian(projection).is_none() && is_global_scale_domain(bounds) {
        return Ok(GLOBAL_FRAME_ASPECT);
    }
    let ratio = requested_degree_aspect(bounds);
    let mut domain = panel_options(lat_deg, lon_deg, projection, bounds, requested, ratio).domain;
    domain.pad_fraction = 0.0;
    domain.fit_to_target_aspect = false;
    let projected = rustwx_render::build_projected_domain(lat_deg, lon_deg, &domain)?;
    let dx = projected.extent.x_max - projected.extent.x_min;
    let dy = projected.extent.y_max - projected.extent.y_min;
    if dx.is_finite() && dy.is_finite() && dx > 0.0 && dy > 0.0 {
        Ok(dx / dy)
    } else {
        Err("the panel's projected extent is empty".into())
    }
}

/// One panel's map built for `plan`: a canvas of its own, which the caller registers, or a sheet's cell, whose plan
/// travels with the map (`MapRenderRequest::member_plan`). `bounds` and `requested` name the frame as in
/// [`panel_frame_aspect`].
pub fn panel_map_on_plan(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    requested: bool,
    plan: rustwx_render::CanvasPlan,
) -> Result<PlannedPanelMap, Box<dyn std::error::Error>> {
    let target_ratio = plan.map_aspect;
    let options = panel_options(lat_deg, lon_deg, projection, bounds, requested, target_ratio);
    let projected = if cartesian(projection).is_some() {
        rustwx_render::build_projected_map_with_options(lat_deg, lon_deg, &options)?
    } else if requested || is_global_scale_domain(bounds) {
        let frame_bounds = presentation_framed_map_options(projection, bounds, target_ratio, false).1;
        let mut projected =
            rustwx_render::build_projected_map_with_options(lat_deg, lon_deg, &options)?;
        projected.inverse_raster_projection =
            presentation_inverse_raster(projection, bounds, frame_bounds, lat_deg, lon_deg);
        drop_layers_the_frame_is_too_large_for(&mut projected, bounds, true);
        projected
    } else {
        build_full_domain_framed_map(lat_deg, lon_deg, projection, bounds, target_ratio, true)?
    };
    let resolved = rustwx_render::resolved_projection_for_options(lat_deg, lon_deg, &options.domain)?;
    Ok(PlannedPanelMap { plan, target_ratio, projected, resolved })
}

/// Plan a canvas for one panel ([`rustwx_render::LayoutTable::plan_map`] at [`panel_frame_aspect`]), register it so
/// the renderer lays the panel out on it, and build the panel's map.
pub fn plan_panel_map(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    requested: bool,
    class: rustwx_render::SizeClass,
    scale: f64,
) -> Result<PlannedPanelMap, Box<dyn std::error::Error>> {
    let aspect = panel_frame_aspect(lat_deg, lon_deg, projection, bounds, requested)?;
    let plan = rustwx_render::LayoutTable::builtin().plan_map(aspect, class, scale);
    rustwx_render::register_canvas_plan(plan);
    panel_map_on_plan(lat_deg, lon_deg, projection, bounds, requested, plan)
}

/// The exact transform of the native-grid frame, without requested geographic
/// padding that would shrink a fine grid inside its intended canvas.
pub fn full_domain_panel_resolved_projection(
    lat_deg: &[f32], lon_deg: &[f32], projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64), target_ratio: f64,
) -> Result<rustwx_render::ResolvedProjection, Box<dyn std::error::Error>> {
    let options = match cartesian(projection) {
        Some(plane) => cartesian_map_options(plane, target_ratio),
        None => full_domain_projected_map_options(lat_deg, lon_deg, projection, bounds, target_ratio),
    };
    rustwx_render::resolved_projection_for_options(lat_deg, lon_deg, &options.domain)
}

fn full_domain_projected_frame_enabled(
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
) -> bool {
    if crate::shared_context::zoom_frame_requested() {
        // A zoom is drawn over the box asked for, however large.
        return false;
    }
    let auto = full_domain_projected_frame_default(projection, bounds);
    std::env::var("RUSTWX_PROJECTED_FRAME_SOURCE")
        .ok()
        .map(|value| match value.trim().to_ascii_lowercase().as_str() {
            "full-domain" | "full_domain" | "native" | "native-domain" | "native_domain" => true,
            "requested" | "request" | "bounds" | "domain" | "map-bounds" | "map_bounds" => false,
            "auto" | "" => auto,
            other => matches!(other, "1" | "true" | "yes" | "on"),
        })
        .unwrap_or(auto)
}

pub(super) fn full_domain_projected_frame_default(
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
) -> bool {
    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    !matches!(projection, Some(GridProjection::Geographic) | None)
        && (lat_span >= 25.0 || lon_span >= 45.0)
}

fn full_domain_projected_frame_pad_fraction() -> f64 {
    std::env::var("RUSTWX_PROJECTED_FRAME_PAD_FRACTION")
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(0.02)
        .clamp(0.0, 0.25)
}

fn latlon_mesh_bounds(lat_deg: &[f32], lon_deg: &[f32]) -> Option<(f64, f64, f64, f64)> {
    let mut west = f64::INFINITY;
    let mut east = f64::NEG_INFINITY;
    let mut south = f64::INFINITY;
    let mut north = f64::NEG_INFINITY;
    for (&lat, &lon) in lat_deg.iter().zip(lon_deg.iter()) {
        let lat = lat as f64;
        let lon = lon as f64;
        if !lat.is_finite() || !lon.is_finite() {
            continue;
        }
        south = south.min(lat);
        north = north.max(lat);
        west = west.min(lon);
        east = east.max(lon);
    }
    (west.is_finite() && east.is_finite() && south.is_finite() && north.is_finite())
        .then_some((west, east, south, north))
}

pub(crate) fn inverse_raster_projection_for_grid(
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    grid: &rustwx_core::LatLonGrid,
) -> Option<InverseRasterProjection> {
    inverse_raster_projection_for_latlon_mesh(projection, bounds, &grid.lat_deg, &grid.lon_deg)
}

fn inverse_raster_projection_for_latlon_mesh(
    projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    lat_deg: &[f32],
    lon_deg: &[f32],
) -> Option<InverseRasterProjection> {
    let regular_latlon = matches!(projection, Some(GridProjection::Geographic) | None)
        && rectilinear_latlon_mesh_for_inverse(lat_deg, lon_deg);
    if !regular_latlon {
        return None;
    }
    let variant = projection_presentation_variant();
    let projection =
        presentation_projection_for_bounds(Some(&GridProjection::Geographic), bounds, variant)?;
    let reference_longitude_deg = match projection {
        rustwx_render::ProjectionSpec::Geographic => Some(center_longitude_for_bounds(bounds)),
        _ => None,
    };
    match projection {
        rustwx_render::ProjectionSpec::AlbersEqualArea { .. }
        | rustwx_render::ProjectionSpec::Geographic
        | rustwx_render::ProjectionSpec::LambertConformal { .. }
        | rustwx_render::ProjectionSpec::Mercator { .. }
        | rustwx_render::ProjectionSpec::Robinson { .. } => {
            let clip_bounds = inverse_raster_clip_bounds(bounds, &projection);
            Some(InverseRasterProjection {
                projection,
                reference_latitude_deg: reference_latitude_for_projection_variant(
                    variant,
                    Some(&GridProjection::Geographic),
                    bounds,
                ),
                reference_longitude_deg,
                clip_bounds,
            })
        }
        _ => None,
    }
}

pub(super) fn inverse_raster_clip_bounds(
    bounds: (f64, f64, f64, f64),
    projection: &rustwx_render::ProjectionSpec,
) -> Option<GeographicClipBounds> {
    if !env_flag_enabled("RUSTWX_INVERSE_RASTER_GEO_CLIP", true) {
        return None;
    }
    if !matches!(projection, rustwx_render::ProjectionSpec::Geographic) {
        return None;
    }
    Some(GeographicClipBounds::new(
        bounds.0, bounds.1, bounds.2, bounds.3,
    ))
}

fn env_flag_enabled(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(default)
}

pub(super) fn rectilinear_latlon_mesh_for_inverse(lat_deg: &[f32], lon_deg: &[f32]) -> bool {
    if lat_deg.len() != lon_deg.len() || lat_deg.len() < 9 {
        return false;
    }
    let len = lat_deg.len();
    let mut nx = 0usize;
    for idx in 1..len {
        if (lat_deg[idx] - lat_deg[0]).abs() > 1.0e-4 {
            nx = idx;
            break;
        }
    }
    if nx < 2 || len % nx != 0 {
        return false;
    }
    let ny = len / nx;
    if ny < 2 {
        return false;
    }
    let sample_rows = [0, ny / 2, ny - 1];
    let sample_cols = [0, nx / 2, nx - 1];
    for &row in &sample_rows {
        let row_offset = row * nx;
        let row_lat = lat_deg[row_offset];
        for &col in &sample_cols {
            if (lat_deg[row_offset + col] - row_lat).abs() > 1.0e-3 {
                return false;
            }
        }
    }
    for &col in &sample_cols {
        let col_lon = lon_deg[col];
        for &row in &sample_rows {
            if longitude_delta_abs_deg(lon_deg[row * nx + col], col_lon) > 1.0e-3 {
                return false;
            }
        }
    }
    true
}

fn longitude_delta_abs_deg(a: f32, b: f32) -> f32 {
    let mut delta = (a - b).abs();
    while delta > 180.0 {
        delta = (delta - 360.0).abs();
    }
    delta
}

pub fn model_data_domain_frame_for_projection(
    _projection: Option<&GridProjection>,
) -> Option<DomainFrame> {
    Some(DomainFrame {
        inset_px: 2,
        outline_width: 2,
        source: DomainFrameSource::ProjectedGrid,
        ..DomainFrame::map_viewport_default()
    })
}

/// The direct lane's map-frame target ratio: visual-mode, domain-frame,
/// and chrome-scale aware.  Public so the generic store-variable lane can
/// build its projected frame with the SAME geometry named products get --
/// a plain `map_frame_aspect_ratio` produced a narrower frame whose
/// subtitle row truncated text that named products fit at the same size.
pub fn direct_map_frame_aspect_ratio(
    visual_mode: ProductVisualMode,
    width: u32,
    height: u32,
    projection: Option<&GridProjection>,
) -> f64 {
    rustwx_render::map_frame_aspect_ratio_for_mode_with_domain_frame_and_chrome_scale(
        visual_mode,
        width,
        height,
        true,
        true,
        model_data_domain_frame_for_projection(projection).is_some(),
        static_chrome_scale(),
    )
}

fn basemap_detail_for_bounds(bounds: (f64, f64, f64, f64)) -> BasemapDetail {
    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    if is_global_scale_domain(bounds) {
        BasemapDetail::Global
    } else if lat_span >= 60.0 || lon_span >= 120.0 {
        BasemapDetail::Broad
    } else {
        BasemapDetail::Regional
    }
}

fn presentation_pad_fraction_for_bounds(bounds: (f64, f64, f64, f64)) -> f64 {
    if let Ok(value) = std::env::var("RUSTWX_PRESENTATION_PAD_FRACTION") {
        if let Ok(parsed) = value.trim().parse::<f64>() {
            return parsed.clamp(0.0, 0.25);
        }
    }
    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    if is_global_scale_domain(bounds) {
        0.06
    } else if lat_span >= 45.0 || lon_span >= 65.0 {
        0.045
    } else {
        0.025
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProjectionPresentationVariant {
    Adaptive,
    AlbersEqualArea,
    RectangularGeographic,
    Mercator,
    PivotalLambert,
    Robinson,
}

pub(super) const PIVOTAL_CONUS_STANDARD_PARALLEL_1_DEG: f64 = 33.0;
pub(super) const PIVOTAL_CONUS_STANDARD_PARALLEL_2_DEG: f64 = 45.0;
pub(super) const PIVOTAL_CONUS_CENTRAL_MERIDIAN_DEG: f64 = -96.0;
pub(super) const PIVOTAL_CONUS_REFERENCE_LATITUDE_DEG: f64 = 39.0;
const NORTH_AMERICA_LAMBERT_REFERENCE_LATITUDE_DEG: f64 = 45.0;
pub(super) const PIVOTAL_GEOGRAPHIC_CROP_PAD_DEG: f64 = 18.0;

pub(super) fn projection_presentation_variant() -> ProjectionPresentationVariant {
    std::env::var("RUSTWX_PROJECTION_VARIANT")
        .ok()
        .map(
            |value| match normalize_projection_variant_name(&value).as_str() {
                "albers" | "albersequalarea" | "aea" => {
                    ProjectionPresentationVariant::AlbersEqualArea
                }
                "rectangular" | "geographic" | "platecarree" | "crop" => {
                    ProjectionPresentationVariant::RectangularGeographic
                }
                "mercator" | "webmap" | "webmercator" | "straight" | "northup"
                | "northupmercator" | "weststraight" | "straightwest" | "westernstraight" => {
                    ProjectionPresentationVariant::Mercator
                }
                "pivotallambert" | "pivotal" => ProjectionPresentationVariant::PivotalLambert,
                "robinson" | "atlas" => ProjectionPresentationVariant::Robinson,
                _ => ProjectionPresentationVariant::Adaptive,
            },
        )
        .unwrap_or(ProjectionPresentationVariant::Adaptive)
}

fn normalize_projection_variant_name(value: &str) -> String {
    value.trim().to_ascii_lowercase().replace(['-', '_'], "")
}

pub(super) fn presentation_projection_for_bounds(
    native_projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    variant: ProjectionPresentationVariant,
) -> Option<rustwx_render::ProjectionSpec> {
    if is_global_scale_domain(bounds) {
        return Some(rustwx_render::ProjectionSpec::Robinson {
            central_meridian_deg: center_longitude_for_bounds(bounds),
        });
    }

    if !matches!(variant, ProjectionPresentationVariant::Adaptive) {
        return Some(regional_latlon_presentation_projection(bounds, variant));
    }

    if straight_western_projection_enabled(bounds) {
        return Some(straight_western_presentation_projection(bounds));
    }

    match native_projection {
        Some(GridProjection::Geographic) | None => {
            Some(regional_latlon_presentation_projection(bounds, variant))
        }
        Some(projection) => Some(projection.clone().into()),
    }
}

fn regional_latlon_presentation_projection(
    bounds: (f64, f64, f64, f64),
    variant: ProjectionPresentationVariant,
) -> rustwx_render::ProjectionSpec {
    match variant {
        ProjectionPresentationVariant::AlbersEqualArea => conus_albers_presentation_projection(),
        ProjectionPresentationVariant::RectangularGeographic => {
            rustwx_render::ProjectionSpec::Geographic
        }
        ProjectionPresentationVariant::Mercator => {
            regional_mercator_presentation_projection(bounds)
        }
        ProjectionPresentationVariant::PivotalLambert if is_conus_lambert_candidate(bounds) => {
            pivotal_lambert_conus_projection()
        }
        ProjectionPresentationVariant::PivotalLambert
            if is_north_america_projection_candidate(bounds) =>
        {
            north_america_lambert_presentation_projection()
        }
        ProjectionPresentationVariant::Robinson => robinson_presentation_projection(bounds),
        _ => regional_presentation_projection(bounds),
    }
}

fn presentation_frame_bounds_for_projection(
    bounds: (f64, f64, f64, f64),
    projection: Option<&rustwx_render::ProjectionSpec>,
    target_ratio: f64,
) -> (f64, f64, f64, f64) {
    if !matches!(projection, Some(rustwx_render::ProjectionSpec::Geographic))
        || is_global_scale_domain(bounds)
    {
        return bounds;
    }
    expand_geographic_bounds_to_aspect(bounds, target_ratio)
}

pub(super) fn presentation_frame_bounds_for_grid(
    native_projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
    variant: ProjectionPresentationVariant,
    target_ratio: f64,
) -> (f64, f64, f64, f64) {
    let presentation_projection =
        presentation_projection_for_bounds(native_projection, bounds, variant);
    presentation_frame_bounds_for_projection(bounds, presentation_projection.as_ref(), target_ratio)
}

fn expand_geographic_bounds_to_aspect(
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> (f64, f64, f64, f64) {
    let safe_ratio = target_ratio.max(1.0e-6);
    let mut south = bounds.2.min(bounds.3).clamp(-89.5, 89.5);
    let mut north = bounds.2.max(bounds.3).clamp(-89.5, 89.5);
    if north <= south {
        south = (south - 0.5).clamp(-89.5, 89.0);
        north = (north + 0.5).clamp(-89.0, 89.5);
    }
    let lat_span = (north - south).max(1.0e-6);
    let lon_span = longitude_bounds_span_deg(bounds).max(1.0e-6);
    let current_ratio = lon_span / lat_span;
    if current_ratio < safe_ratio {
        let wanted_lon_span = (lat_span * safe_ratio).min(360.0);
        let center = center_longitude_for_bounds(bounds);
        let west = normalize_longitude_for_bounds(center - wanted_lon_span / 2.0);
        let east_unwrapped = center + wanted_lon_span / 2.0;
        let east = if east_unwrapped > 180.0 {
            east_unwrapped
        } else {
            normalize_longitude_for_bounds(east_unwrapped)
        };
        (west, east, south, north)
    } else {
        let wanted_lat_span = lon_span / safe_ratio;
        let center = ((south + north) / 2.0).clamp(-89.0, 89.0);
        south = (center - wanted_lat_span / 2.0).clamp(-89.5, 89.5);
        north = (center + wanted_lat_span / 2.0).clamp(-89.5, 89.5);
        if north - south < wanted_lat_span {
            if south <= -89.5 {
                north = (south + wanted_lat_span).clamp(-89.5, 89.5);
            } else if north >= 89.5 {
                south = (north - wanted_lat_span).clamp(-89.5, 89.5);
            }
        }
        (bounds.0, bounds.1, south, north)
    }
}

fn conus_albers_presentation_projection() -> rustwx_render::ProjectionSpec {
    rustwx_render::ProjectionSpec::AlbersEqualArea {
        standard_parallel_1_deg: 29.5,
        standard_parallel_2_deg: 45.5,
        central_meridian_deg: -96.0,
        latitude_of_origin_deg: 23.0,
    }
}

fn pivotal_lambert_conus_projection() -> rustwx_render::ProjectionSpec {
    rustwx_render::ProjectionSpec::LambertConformal {
        standard_parallel_1_deg: PIVOTAL_CONUS_STANDARD_PARALLEL_1_DEG,
        standard_parallel_2_deg: PIVOTAL_CONUS_STANDARD_PARALLEL_2_DEG,
        central_meridian_deg: PIVOTAL_CONUS_CENTRAL_MERIDIAN_DEG,
    }
}

fn north_america_lambert_presentation_projection() -> rustwx_render::ProjectionSpec {
    rustwx_render::ProjectionSpec::LambertConformal {
        standard_parallel_1_deg: 25.0,
        standard_parallel_2_deg: 60.0,
        central_meridian_deg: -100.0,
    }
}

fn regional_mercator_presentation_projection(
    bounds: (f64, f64, f64, f64),
) -> rustwx_render::ProjectionSpec {
    if bounds.3 <= -55.0 || bounds.2 >= 55.0 {
        return regional_presentation_projection(bounds);
    }

    rustwx_render::ProjectionSpec::Mercator {
        latitude_of_true_scale_deg: ((bounds.2 + bounds.3) / 2.0).clamp(-85.0, 85.0),
        central_meridian_deg: center_longitude_for_bounds(bounds),
    }
}

pub(super) fn reference_latitude_for_projection_variant(
    variant: ProjectionPresentationVariant,
    native_projection: Option<&GridProjection>,
    bounds: (f64, f64, f64, f64),
) -> Option<f64> {
    let _ = variant;
    match native_projection {
        Some(GridProjection::Geographic) | None if !is_global_scale_domain(bounds) => {
            if is_conus_lambert_candidate(bounds) {
                Some(PIVOTAL_CONUS_REFERENCE_LATITUDE_DEG)
            } else if is_north_america_projection_candidate(bounds) {
                Some(NORTH_AMERICA_LAMBERT_REFERENCE_LATITUDE_DEG)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_conus_lambert_candidate(bounds: (f64, f64, f64, f64)) -> bool {
    let west = normalize_longitude_for_bounds(bounds.0);
    let east = normalize_longitude_for_bounds(bounds.1);
    if west > east {
        return false;
    }

    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    bounds.2 >= 20.0
        && bounds.3 <= 56.0
        && west >= -132.0
        && east <= -60.0
        && lat_span >= 5.0
        && lat_span <= 38.0
        && lon_span >= 8.0
        && lon_span <= 75.0
}

fn is_north_america_projection_candidate(bounds: (f64, f64, f64, f64)) -> bool {
    let west = normalize_longitude_for_bounds(bounds.0);
    let east = normalize_longitude_for_bounds(bounds.1);
    if west > east {
        return false;
    }

    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    bounds.2 >= -5.0
        && bounds.3 <= 88.0
        && west >= -180.0
        && east <= -35.0
        && lat_span >= 45.0
        && lon_span >= 80.0
        && lon_span <= 155.0
}

fn regional_presentation_projection(bounds: (f64, f64, f64, f64)) -> rustwx_render::ProjectionSpec {
    let center_lat = ((bounds.2 + bounds.3) / 2.0).clamp(-85.0, 85.0);
    let center_lon = center_longitude_for_bounds(bounds);
    let lat_span = (bounds.3 - bounds.2).abs();

    if bounds.3 <= -55.0 {
        return rustwx_render::ProjectionSpec::PolarStereographic {
            true_latitude_deg: -71.0,
            central_meridian_deg: center_lon,
            south_pole_on_projection_plane: true,
        };
    }
    if bounds.2 >= 55.0 {
        return rustwx_render::ProjectionSpec::PolarStereographic {
            true_latitude_deg: 71.0,
            central_meridian_deg: center_lon,
            south_pole_on_projection_plane: false,
        };
    }
    if is_north_america_projection_candidate(bounds) {
        return north_america_lambert_presentation_projection();
    }
    if is_broad_continent_scale_domain(bounds) {
        return rustwx_render::ProjectionSpec::Geographic;
    }
    if bounds.2 < -25.0 && bounds.3 > 25.0 {
        return rustwx_render::ProjectionSpec::Mercator {
            latitude_of_true_scale_deg: center_lat,
            central_meridian_deg: center_lon,
        };
    }

    let inset = (lat_span / 6.0).clamp(2.0, 12.0);
    let sp1 = stabilize_presentation_parallel(bounds.2 + inset);
    let sp2 = stabilize_presentation_parallel(bounds.3 - inset);
    rustwx_render::ProjectionSpec::LambertConformal {
        standard_parallel_1_deg: sp1,
        standard_parallel_2_deg: if (sp2 - sp1).abs() < 0.25 { sp1 } else { sp2 },
        central_meridian_deg: center_lon,
    }
}

pub(super) fn is_broad_continent_scale_domain(bounds: (f64, f64, f64, f64)) -> bool {
    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    !is_conus_lambert_candidate(bounds) && (lat_span >= 50.0 || lon_span >= 90.0)
}

fn robinson_presentation_projection(bounds: (f64, f64, f64, f64)) -> rustwx_render::ProjectionSpec {
    rustwx_render::ProjectionSpec::Robinson {
        central_meridian_deg: center_longitude_for_bounds(bounds),
    }
}

pub(super) fn center_longitude_for_bounds(bounds: (f64, f64, f64, f64)) -> f64 {
    if longitude_bounds_span_deg(bounds) >= 359.0 {
        return 0.0;
    }
    let west = normalize_longitude_for_bounds(bounds.0);
    let mut east = normalize_longitude_for_bounds(bounds.1);
    if east < west {
        east += 360.0;
    }
    normalize_longitude_for_bounds((west + east) / 2.0)
}

fn stabilize_presentation_parallel(lat_deg: f64) -> f64 {
    let lat = lat_deg.clamp(-80.0, 80.0);
    if lat.abs() < 1.0 {
        10.0_f64.copysign(if lat < 0.0 { -1.0 } else { 1.0 })
    } else {
        lat
    }
}

/// The north-up Mercator presentation for western domains.  Off unless
/// `RUSTWX_STRAIGHT_WEST_PROJECTION` asks for it: chosen by where a domain
/// sat on the Earth, it drew a Lambert grid as a slanted quadrilateral
/// with canvas-colour wedges in its corners, and it was the only way a
/// western domain reached the whitespace crop.  The canvas is now sized
/// from the grid itself, so no location needs a different frame.
fn straight_western_projection_enabled(bounds: (f64, f64, f64, f64)) -> bool {
    env_flag_enabled("RUSTWX_STRAIGHT_WEST_PROJECTION", false)
        && is_straight_western_projection_candidate(bounds)
}

fn is_straight_western_projection_candidate(bounds: (f64, f64, f64, f64)) -> bool {
    let west = normalize_longitude_for_bounds(bounds.0);
    let east = normalize_longitude_for_bounds(bounds.1);
    if west > east {
        return false;
    }
    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    bounds.2 >= 25.0
        && bounds.3 <= 55.0
        && west >= -130.0
        && west <= -115.0
        && east >= -123.0
        && east <= -104.0
        && lat_span >= 4.0
        && lon_span <= 28.0
}

fn straight_western_presentation_projection(
    bounds: (f64, f64, f64, f64),
) -> rustwx_render::ProjectionSpec {
    regional_mercator_presentation_projection(bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conus_sized_domains_keep_regional_basemap_detail() {
        assert_eq!(
            basemap_detail_for_bounds((-127.0, -66.0, 23.0, 51.5)),
            BasemapDetail::Regional
        );
        assert_eq!(
            basemap_detail_for_bounds((-134.0, -60.0, 21.0, 54.0)),
            BasemapDetail::Regional
        );
    }

    #[test]
    fn continent_sized_domains_use_broad_basemap_detail() {
        assert_eq!(
            basemap_detail_for_bounds((-170.0, -50.0, 5.0, 84.0)),
            BasemapDetail::Broad
        );
    }
}

#[cfg(test)]
mod drawn_family_tests {
    use super::*;
    use rustwx_core::{GridShape, LatLonGrid};

    /// The 23 Nov 18Z kept store's 9.3 km tier: a broad-continent box drawn geographic, whose frame widened to the
    /// canvas aspect is a North America Lambert candidate. The inverse raster must be the drawn family.
    #[test]
    fn inverse_raster_follows_the_drawn_family_when_the_widened_frame_would_choose_another() {
        let bounds = (-144.5162, -49.5004, 16.4389, 61.0673);
        let (nx, ny) = (5usize, 4usize);
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                lat.push((bounds.2 + (bounds.3 - bounds.2) * j as f64 / (ny - 1) as f64) as f32);
                lon.push((bounds.0 + (bounds.1 - bounds.0) * i as f64 / (nx - 1) as f64) as f32);
            }
        }
        let grid = LatLonGrid::new(GridShape::new(nx, ny).unwrap(), lat, lon).unwrap();
        let variant = ProjectionPresentationVariant::Adaptive;
        let drawn = presentation_projection_for_bounds(Some(&GridProjection::Geographic), bounds, variant).unwrap();
        assert!(matches!(drawn, rustwx_render::ProjectionSpec::Geographic));
        let frame = presentation_frame_bounds_for_grid(Some(&GridProjection::Geographic), bounds, variant, 1287.0 / 918.0);
        let widened = presentation_projection_for_bounds(Some(&GridProjection::Geographic), frame, variant).unwrap();
        assert!(!matches!(widened, rustwx_render::ProjectionSpec::Geographic), "the case needs the widened frame to differ");
        let inverse = presentation_inverse_raster(Some(&GridProjection::Geographic), bounds, frame, &grid.lat_deg, &grid.lon_deg)
            .expect("a regular grid keeps its inverse raster");
        assert!(matches!(inverse.projection, rustwx_render::ProjectionSpec::Geographic));
        assert_eq!(inverse.reference_longitude_deg, Some(center_longitude_for_bounds(frame)));
    }
}
