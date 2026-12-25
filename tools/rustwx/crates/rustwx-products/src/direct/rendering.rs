use std::collections::HashMap;
use std::time::Instant;

use rustwx_core::{
    CanonicalField, FieldProduct, FieldSelector, SelectedField2D, SourceId, VerticalSelector,
};
use rustwx_models::{PlotRecipe, RenderStyle};
use rustwx_render::{
    Color, ColorScale, ContourLayer, DiscreteColorScale, EmptyNote, ExtendMode, LegendMode, LevelDensity,
    MapRenderRequest, ProductVisualMode, ProjectedContourLineStyle, ProjectedDomain, ProjectedMap,
    RasterSampleMode, WindBarbLayer, WindStreamlineLayer, build_projected_contour_geometry_profile,
    densify_discrete_scale,
};

use crate::derived::NativeContourRenderMode;
use crate::shared_context::{
    static_chrome_scale, static_supersample_factor, static_supersample_sharpen,
    static_title_with_suffix,
};
use crate::plot_design::Hemisphere;
use crate::viewer::UnitConvert;

use super::domain::{
    is_global_scale_domain, longitude_bounds_span_deg, range_step, visible_grid_span,
};
use super::projection::{is_broad_continent_scale_domain, rectilinear_latlon_mesh_for_inverse};
use super::types::DirectRequestBuildTiming;
use super::{
    BarbStrideCacheKey, SharedBarbLayerCache, SharedBarbStrideCache, SharedContourLayerCache,
    SharedStreamlineLayerCache,
};

/// The direct lane's per-recipe colorbar overrides: an optional legend-mode
/// override and an optional tick step. Factored out of
/// [`apply_direct_recipe_render_controls`] so the store viewer resolver
/// reads the SAME controls the render request gets.
pub(crate) fn direct_recipe_render_controls(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
) -> (Option<LegendMode>, Option<f64>) {
    if let Some(row) = crate::plot_design::smooth_fill_row(recipe.slug) {
        // A smooth ladder in fine steps, labelled at the row's tick step.
        return (None, Some(row.tick_step));
    }
    if filled_selector.field == CanonicalField::SmokeMassDensity {
        // Smoke aliases retain the sparse-signal legend and transparent scale.
        (None, None)
    } else if filled_selector.field == CanonicalField::FogFlag
        || matches!(recipe.style, RenderStyle::WeatherCategorical)
    {
        (Some(LegendMode::Categories), None)
    } else if matches!(recipe.style, RenderStyle::WeatherQpf) {
        // One listed colour per band (`crate::qpf::qpf_inches_scale`).
        (Some(crate::qpf::qpf_legend_mode()), None)
    } else if matches!(recipe.style, RenderStyle::WeatherVisibility) {
        (Some(LegendMode::Thresholds), None)
    } else if matches!(recipe.style, RenderStyle::WeatherHail) {
        // Every hail step labelled: the inch steps (25.4, 38.1, 50.8, 76.2 ...) must be read off the bar.
        (Some(LegendMode::Thresholds), None)
    } else if matches!(recipe.style, RenderStyle::AirQualityPm25 | RenderStyle::AirQualityOzone | RenderStyle::WeatherSnowfall | RenderStyle::WeatherIceLiquid | RenderStyle::WeatherSnowDepth | RenderStyle::WeatherSnowDepthChange)
        || matches!(filled_selector.field, CanonicalField::SnowfallLiquidEquivalent | CanonicalField::SnowLiquidAccumulation | CanonicalField::RainAccumulation)
    {
        // Amounts read by class: each class one flat colour, the bar labelled at the class breaks (a blended fill
        // under a linear bar read one class high against its flat swatches).
        (Some(LegendMode::Thresholds), None)
    } else if matches!(recipe.style, RenderStyle::WeatherPrecipitableWater) {
        // One box per band (render-anywhere item 26): on a bar linear in value the bands under a quarter inch (5 mm),
        // the whole range of an Arctic map, took one twelfth of the bar and could not be read off it.
        (Some(LegendMode::Thresholds), None)
    } else if matches!(recipe.style, RenderStyle::WeatherHaines) {
        (Some(LegendMode::Categories), None)
    } else if matches!(recipe.style, RenderStyle::WeatherLightningThreat | RenderStyle::WeatherFlashRate) {
        (Some(LegendMode::Thresholds), None)
    } else if matches!(recipe.style, RenderStyle::WeatherDewpoint) {
        let metric = crate::plot_design::active_unit_system()
            == crate::plot_design::UnitSystem::Metric;
        let tick = matches!(
            filled_selector.vertical,
            VerticalSelector::HeightAboveGroundMeters(2)
        )
        .then_some(if metric { 5.0 } else { 10.0 });
        (Some(LegendMode::Stepped), tick)
    } else if matches!(recipe.style, RenderStyle::WeatherRh)
        && matches!(
            filled_selector.vertical,
            VerticalSelector::HeightAboveGroundMeters(2)
        )
    {
        (Some(LegendMode::Stepped), Some(25.0))
    } else {
        (None, None)
    }
}

/// The physical reason a recipe's map can hold nothing to draw, and when it is true (`rustwx_render::EmptyNote`);
/// `None` lets the values and the scale speak.
pub(crate) fn empty_note_for_recipe(recipe: &PlotRecipe, selector: FieldSelector) -> Option<EmptyNote> {
    let missing = |text: &str| Some(EmptyNote::Missing(text.into()));
    let zero = |text: &str| Some(EmptyNote::Zero(text.into()));
    if let VerticalSelector::IsothermCelsius(celsius) = selector.vertical {
        // The model top is always colder than any isotherm drawn here, so a
        // missing level means the whole column is colder.
        return Some(EmptyNote::Missing(format!("No {celsius} C level: the air is colder than {celsius} C at every height")));
    }
    // A spread of zero is agreement, not dry weather.
    if recipe.slug.ends_with("_stddev") {
        return zero("No spread: every member has the same value");
    }
    match selector.field {
        CanonicalField::HainesLow => return missing("No low-elevation Haines Index: 950 hPa is below ground here"),
        CanonicalField::HainesMid => return missing("No middle-elevation Haines Index: 850 hPa is below ground here"),
        CanonicalField::HainesHigh => return missing("No high-elevation Haines Index: 700 hPa is below ground here"),
        CanonicalField::SnowfallLiquidEquivalent => return zero("No snowfall in this period"),
        CanonicalField::SnowLiquidAccumulation => return zero("No snow since the start"),
        CanonicalField::SnowDepth => return zero("No snow on the ground"),
        CanonicalField::IcePelletsAccumulation => return zero("No sleet since the start"),
        CanonicalField::FreezingRainAccumulation => return zero("No freezing rain since the start"),
        CanonicalField::RainAccumulation => return zero("No rain (above freezing) since the start"),
        CanonicalField::CategoricalRain => return zero("No rain here at this time"),
        CanonicalField::CategoricalFreezingRain => return zero("No freezing rain here at this time"),
        CanonicalField::CategoricalIcePellets => return zero("No sleet here at this time"),
        CanonicalField::CategoricalSnow => return zero("No snow falling here at this time"),
        _ => {}
    }
    match recipe.style {
        RenderStyle::WeatherSnowfall => zero("No snowfall in this period"),
        RenderStyle::WeatherQpf => zero(crate::qpf::NO_PRECIPITATION_NOTE),
        _ => None,
    }
}

fn apply_direct_recipe_render_controls(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
    request: &mut MapRenderRequest,
) {
    let (legend_mode, tick_step) = direct_recipe_render_controls(recipe, filled_selector);
    if let Some(mode) = legend_mode {
        request.legend.mode = mode;
    }
    if let Some(step) = tick_step {
        request.cbar_tick_step = Some(step);
    }
}

pub(super) fn build_render_request(
    recipe: &PlotRecipe,
    filled: &SelectedField2D,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
    projected: ProjectedMap,
    bounds: (f64, f64, f64, f64),
    output_width: u32,
    output_height: u32,
    // The cell this map is drawn in, when it is a member of a sheet.
    member_plan: Option<rustwx_render::CanvasPlan>,
    contour_layer_cache: &SharedContourLayerCache,
    barb_layer_cache: &SharedBarbLayerCache,
    streamline_layer_cache: &SharedStreamlineLayerCache,
    barb_stride_cache: &SharedBarbStrideCache,
    contour_mode: NativeContourRenderMode,
    native_fill_level_multiplier: usize,
) -> Result<(MapRenderRequest, DirectRequestBuildTiming), Box<dyn std::error::Error>> {
    let mut timing = DirectRequestBuildTiming::default();
    // Units by place (render-anywhere item 11): the fill conversion and its
    // ladder below both read this map's unit system.
    let _units = crate::plot_design::enter_unit_system(
        crate::plot_design::UnitSystem::for_bounds(bounds),
    );
    let field_prepare_start = Instant::now();
    let (mut filled_field, companion_fill) = render_filled_field_marked(recipe, filled, extracted)?;
    // Vorticity on a map that holds both hemispheres: one sign convention, cyclonic positive, so a storm south of the
    // equator takes the colours of one north of it. THE BREAKAGE THIS PREVENTS: the whole globe was drawn on the
    // northern scale as stored, so every southern storm, negative there, lay in the scale's grey end while northern
    // ones ran orange to purple. A view wholly in one hemisphere keeps the stored sign on that hemisphere's scale.
    let cyclonic = draws_cyclonic_positive(
        recipe, filled.selector, bounds, crate::plot_design::styles_fixed_for_the_run());
    if cyclonic {
        cyclonic_signed(&mut filled_field.values, &filled.grid.lat_deg);
    }
    timing.field_prepare_ms = field_prepare_start.elapsed().as_millis();
    let overlay_only = should_render_overlay_only(filled.selector, recipe.contours.is_some());
    let visual_mode = visual_mode_for_direct_recipe(recipe, filled.selector, overlay_only);
    let mut request = if overlay_only {
        let mut request = MapRenderRequest::contour_only(filled_field.clone().into());
        let contour_prepare_start = Instant::now();
        if let Some(layer) = cached_contour_layer(
            filled.selector,
            &filled.values,
            filled.grid.shape.nx,
            filled.grid.shape.ny,
            contour_layer_cache,
        ) {
            request.contours.push(layer);
        }
        timing.contour_prepare_ms += contour_prepare_start.elapsed().as_millis();
        request
    } else {
        // One style per plane for every hour and view of a run on the globe's
        // tiles (plot_design::styles_fixed_for_the_run): no ladder fitted to
        // this frame, and one hemisphere's sign convention for every view
        // (the whole globe's, as its own view draws it).
        let fixed = crate::plot_design::styles_fixed_for_the_run();
        let grid_km = crate::plot_design::grid_longer_side_km(
            &filled.grid.lat_deg,
            &filled.grid.lon_deg,
            filled.grid.shape.nx,
            filled.grid.shape.ny,
        );
        // One scale per product and grid for the whole run
        // (plot_design::ScaleHold): the first frame drawn sets it.
        let hold_key = crate::plot_design::hold_key(
            recipe.slug,
            &filled.grid.lat_deg,
            &filled.grid.lon_deg,
            filled.grid.shape.nx,
            filled.grid.shape.ny,
            grid_km,
        );
        MapRenderRequest::new(
            filled_field.clone().into(),
            scale_for_filled_selector_on_fitted(
                recipe,
                filled.selector,
                &filled_field.values,
                if fixed || cyclonic { Hemisphere::Northern } else { Hemisphere::for_bounds(bounds) },
                grid_km,
                !fixed,
                Some((crate::plot_design::ScaleHold::for_the_run(), hold_key.as_str())),
            ),
        )
    };
    // Keep a fixed hurricane-range ceiling across member/frame sheets.
    // An unset override preserves the operational standalone wind scale.
    if matches!(recipe.slug, "10m_wind_speed_and_direction" | "mslp_10m_winds" | "gefs_avg_mslp_10m_winds") {
        if let Ok(text) = std::env::var("RUSTWX_WIND_MAX_KT") {
            let ceiling = text.parse::<f64>()
                .map_err(|_| "RUSTWX_WIND_MAX_KT must be numeric")?;
            if !ceiling.is_finite() || ceiling <= 0. {
                return Err("RUSTWX_WIND_MAX_KT must be finite and positive".into());
            }
            let mut scale = request.scale.resolved_discrete();
            let intervals = scale.levels.len() - 1;
            scale.levels = (0..=intervals)
                .map(|i| ceiling * i as f64 / intervals as f64).collect();
            scale.mask_below = None;
            request.scale = ColorScale::Discrete(scale);
        }
    }
    crate::plot_design::StaticPlotDesign::new(bounds, visual_mode)
        .overlay_only(overlay_only)
        .apply_to_request(&mut request);
    apply_direct_recipe_render_controls(recipe, filled.selector, &mut request);
    request.empty_note = empty_note_for_recipe(recipe, filled.selector);
    request.title = Some(static_title_with_suffix(recipe.title));
    request.fill_title = fill_title(recipe, companion_wind(recipe, filled, extracted).is_some());
    // A run difference of a product that fills the companion wind speed
    // (MSLP / 10m Winds, the isobaric Height / Winds and Heights / Wind
    // Speed maps) subtracts the product's own field, the pressure or the
    // height, in the units its own fill would draw
    // (rustwx_render::difference).  THE BREAKAGE THIS PREVENTS: the
    // difference took the drawn fill, so a run with its pressure raised drew
    // no differing cell, in kt.  Only while a difference is in progress:
    // every other render is unchanged.
    if rustwx_render::difference::stage().is_some() {
        carry_own_field(recipe, filled, companion_fill, &mut request);
    }
    // A cloud-cover plane stored yes/no (a run that wrote no cloud fraction) is drawn as one; any other on the fixed
    // cloud-cover table, whatever this frame's values (plot_design::present_cloud_plane).
    if recipe.style == RenderStyle::WeatherCloudCover {
        crate::plot_design::present_cloud_plane(&mut request, recipe.slug, &filled.units);
    }
    request.width = output_width;
    request.height = output_height;
    request.member_plan = member_plan;
    request.chrome_scale = static_chrome_scale();
    request.supersample_factor = static_supersample_factor();
    request.supersample_sharpen = static_supersample_sharpen();
    request.projected_domain = Some(ProjectedDomain {
        x: projected.projected_x,
        y: projected.projected_y,
        extent: projected.extent,
    });
    request.projected_lines = projected.lines;
    request.projected_polygons = projected.polygons;
    request.projected_place_labels.extend(projected.labels);
    request.inverse_raster_projection = projected.inverse_raster_projection;
    if cyclonic {
        add_map_note(&mut request, "cyclonic positive in both hemispheres");
    }
    let contour_prepare_start = Instant::now();
    if overlay_only {
        request
            .contours
            .extend(build_contour_layers(recipe, extracted, contour_layer_cache));
    } else {
        request.contours = build_contour_layers(recipe, extracted, contour_layer_cache);
    }
    request.contour_fills = build_contour_fill_layers(recipe, extracted);
    timing.contour_prepare_ms += contour_prepare_start.elapsed().as_millis();
    let barb_prepare_start = Instant::now();
    request.wind_streamlines = build_streamline_layers(
        recipe,
        extracted,
        bounds,
        streamline_layer_cache,
        barb_stride_cache,
    );
    request.wind_barbs = build_barb_layers(
        recipe,
        extracted,
        bounds,
        barb_layer_cache,
        barb_stride_cache,
    );
    // A zoom (`--bounds`) draws a box of a larger grid: its barbs are spaced
    // by the cells inside the box, not by the whole grid's.
    let cells_across = if crate::shared_context::zoom_frame_requested() && !request.wind_barbs.is_empty() {
        let (visible_nx, visible_ny) = visible_grid_span(&filled.grid, bounds);
        Some((visible_nx, visible_ny))
    } else {
        None
    };
    apply_planned_wind_layers(&mut request, filled.grid.shape, cells_across);
    timing.barb_prepare_ms = barb_prepare_start.elapsed().as_millis();
    if !overlay_only {
        let contour_fill_start = Instant::now();
        maybe_apply_below_ground_mask_overlay(filled.selector, extracted, &mut request)?;
        maybe_apply_experimental_projected_contours(
            recipe,
            &mut request,
            contour_mode,
            native_fill_level_multiplier,
        )?;
        timing.contour_prepare_ms += contour_fill_start.elapsed().as_millis();
    }
    Ok((request, timing))
}

/// Wind layers on a planned canvas.
///
/// Barbs are spaced by map pixels, the table's `barb_spacing_px`, from the
/// map's own pixels per grid cell: a stride counted in grid cells from the
/// domain's lat/lon span drew 28 barbs across a 300 km square and across a
/// continent alike, whatever size the map came out.
///
/// Streamlines left on automatic are dropped when the product draws
/// barbs: every WRF grid turned them on, and under barbs they read as
/// hatching.  `--streamlines` still draws them.
///
/// `visible`: the grid points across and down the map when it shows only
/// part of the grid (a `--bounds` zoom).  THE BREAKAGE THIS PREVENTS: a zoom
/// of a 60 km global grid onto a 50 x 26 degree box spaced its barbs by the
/// whole globe's 664 columns across the map, about 300 px apart, so eight
/// barbs (or arrows) drew over a deep low.  `None` keeps the whole grid.
fn apply_planned_wind_layers(
    request: &mut MapRenderRequest,
    shape: rustwx_core::GridShape,
    visible: Option<(usize, usize)>,
) {
    let Some(plan) = request.canvas_plan() else {
        return;
    };
    let (nx, ny) = visible.unwrap_or((shape.nx, shape.ny));
    let cells_x = nx.saturating_sub(1).max(1) as f64;
    let cells_y = ny.saturating_sub(1).max(1) as f64;
    let px_per_cell_x = plan.map.w as f64 / cells_x;
    let px_per_cell_y = plan.map.h as f64 / cells_y;
    // The glyph grows with the size class the way its spacing does: a
    // large frame spaced 20 px barbs 88 px apart, a scatter of ticks.
    let glyph_scale = if plan.scale.is_finite() && plan.scale > 1.0 { plan.scale } else { 1.0 };
    for layer in &mut request.wind_barbs {
        layer.stride_x = planned_barb_stride(plan.barb_spacing_px, px_per_cell_x);
        layer.stride_y = planned_barb_stride(plan.barb_spacing_px, px_per_cell_y);
        layer.spacing_px = 0.0;
        layer.length_px *= glyph_scale;
        layer.width = ((layer.width.max(1) as f64) * glyph_scale).round() as u32;
        layer.halo_width = ((layer.halo_width as f64) * glyph_scale).round() as u32;
    }
    if !request.wind_barbs.is_empty()
        && matches!(static_streamline_setting(), StreamlineSetting::Auto)
    {
        request.wind_streamlines.clear();
    }
}

/// Grid cells between barbs for a pixel spacing: never less than one.
pub(super) fn planned_barb_stride(spacing_px: f64, px_per_cell: f64) -> usize {
    if !(px_per_cell > 0.0) || !spacing_px.is_finite() {
        return 1;
    }
    ((spacing_px / px_per_cell).round() as usize).max(1)
}

pub(super) fn apply_source_raster_policy(source: SourceId, request: &mut MapRenderRequest) {
    if matches!(source, SourceId::AifsInference)
        && request.raster_sample_mode == RasterSampleMode::Nearest
    {
        request.raster_sample_mode = RasterSampleMode::Linear;
    }
}

fn maybe_apply_below_ground_mask_overlay(
    filled_selector: FieldSelector,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
    request: &mut MapRenderRequest,
) -> Result<(), Box<dyn std::error::Error>> {
    let VerticalSelector::IsobaricHpa(level_hpa) = filled_selector.vertical else {
        return Ok(());
    };
    let Some(projected_domain) = request.projected_domain.as_ref() else {
        return Ok(());
    };
    let Some(surface_pressure) = extracted.get(&FieldSelector::surface(CanonicalField::Pressure))
    else {
        return Ok(());
    };

    let nx = surface_pressure.grid.shape.nx;
    let ny = surface_pressure.grid.shape.ny;
    if nx < 2 || ny < 2 {
        return Ok(());
    }
    if projected_domain.x.len() != nx * ny || projected_domain.y.len() != nx * ny {
        return Ok(());
    }

    let target_pa = level_hpa as f32 * 100.0;
    let masked: Vec<bool> = surface_pressure
        .values
        .iter()
        .map(|value| value.is_finite() && *value < target_pa)
        .collect();
    if !masked.iter().any(|value| *value) {
        return Ok(());
    }

    let render_mask = dilate_mask(&masked, nx, ny);
    apply_below_ground_nan_mask(&render_mask, &mut request.field.values);
    for contour in &mut request.contours {
        apply_below_ground_nan_mask(&render_mask, &mut contour.data);
    }
    for barb in &mut request.wind_barbs {
        apply_below_ground_nan_mask(&render_mask, &mut barb.u);
        apply_below_ground_nan_mask(&render_mask, &mut barb.v);
    }

    let idx = |j: usize, i: usize| j * nx + i;
    let cell_masked = |j: usize, i: usize| {
        render_mask[idx(j, i)]
            && render_mask[idx(j, i + 1)]
            && render_mask[idx(j + 1, i)]
            && render_mask[idx(j + 1, i + 1)]
    };

    for j in 0..(ny - 1) {
        let mut i = 0usize;
        while i < nx - 1 {
            if !cell_masked(j, i) {
                i += 1;
                continue;
            }
            let start = i;
            let mut end = i;
            while end + 1 < nx - 1 && cell_masked(j, end + 1) {
                end += 1;
            }

            let mut ring = Vec::with_capacity(((end - start + 2) * 2) + 1);
            for col in start..=end + 1 {
                ring.push((
                    projected_domain.x[idx(j, col)],
                    projected_domain.y[idx(j, col)],
                ));
            }
            for col in (start..=end + 1).rev() {
                ring.push((
                    projected_domain.x[idx(j + 1, col)],
                    projected_domain.y[idx(j + 1, col)],
                ));
            }
            if let Some(first) = ring.first().copied() {
                ring.push(first);
            }
            if ring.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
                request
                    .projected_data_polygons
                    .push(rustwx_render::ProjectedPolygonFill {
                        rings: vec![ring],
                        color: Color::rgba(210, 200, 181, 255),
                        role: rustwx_render::PolygonRole::Generic,
                    });
            }
            i = end + 1;
        }
    }
    Ok(())
}

fn dilate_mask(mask: &[bool], nx: usize, ny: usize) -> Vec<bool> {
    let mut dilated = vec![false; mask.len()];
    for j in 0..ny {
        let j0 = j.saturating_sub(1);
        let j1 = (j + 1).min(ny - 1);
        for i in 0..nx {
            let i0 = i.saturating_sub(1);
            let i1 = (i + 1).min(nx - 1);
            let masked = (j0..=j1).any(|jj| (i0..=i1).any(|ii| mask[jj * nx + ii]));
            dilated[j * nx + i] = masked;
        }
    }
    dilated
}

fn apply_below_ground_nan_mask(mask: &[bool], values: &mut [f32]) {
    if values.len() != mask.len() {
        return;
    }
    for (value, masked) in values.iter_mut().zip(mask.iter().copied()) {
        if masked {
            *value = f32::NAN;
        }
    }
}

fn maybe_apply_experimental_projected_contours(
    _recipe: &PlotRecipe,
    request: &mut MapRenderRequest,
    contour_mode: NativeContourRenderMode,
    native_fill_level_multiplier: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let enabled = match contour_mode {
        NativeContourRenderMode::Automatic
        | NativeContourRenderMode::LegacyRaster
        | NativeContourRenderMode::Signature => false,
        NativeContourRenderMode::ExperimentalAllProjected => true,
    };
    // A run difference subtracts the field cell by cell, and this fill moves
    // it into polygons and leaves the field NaN, so a difference keeps the
    // raster fill.
    if !enabled || rustwx_render::difference::stage().is_some() {
        return Ok(());
    }
    let Some(projected_domain) = request.projected_domain.as_ref() else {
        return Ok(());
    };
    request.scale =
        densify_direct_native_contour_scale(request.scale.clone(), native_fill_level_multiplier);
    let (geometry, _) = build_projected_contour_geometry_profile(
        &request.field,
        projected_domain,
        &request.scale,
        &[],
        ProjectedContourLineStyle::default(),
    )?;
    request.projected_data_polygons.extend(geometry.fills);
    request.projected_lines.extend(geometry.lines);
    request.field.values.fill(f32::NAN);
    Ok(())
}

fn densify_direct_native_contour_scale(
    scale: ColorScale,
    native_fill_level_multiplier: usize,
) -> ColorScale {
    if native_fill_level_multiplier <= 1 {
        return scale;
    }
    let discrete = scale.resolved_discrete();
    ColorScale::Discrete(densify_discrete_scale(
        &discrete,
        LevelDensity {
            multiplier: native_fill_level_multiplier,
            min_source_level_count: 2,
        },
    ))
}

pub(super) fn visual_mode_for_direct_recipe(
    recipe: &PlotRecipe,
    selector: FieldSelector,
    overlay_only: bool,
) -> ProductVisualMode {
    if overlay_only {
        return ProductVisualMode::OverlayAnalysis;
    }

    if matches!(recipe.style, RenderStyle::WeatherHeight)
        || matches!(selector.vertical, VerticalSelector::IsobaricHpa(_))
    {
        return ProductVisualMode::UpperAirAnalysis;
    }

    let slug = recipe.slug.to_ascii_lowercase();
    if [
        "cape", "cin", "stp", "scp", "ehi", "srh", "shear", "lapse", "uh", "helicity",
    ]
    .iter()
    .any(|token| slug.contains(token))
    {
        return ProductVisualMode::SevereDiagnostic;
    }

    ProductVisualMode::FilledMeteorology
}

pub(super) fn sanitize_output_suffix(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if matches!(ch, '_' | '-' | '.') {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('_');
        }
    }
    out.trim_matches(['_', '-', '.']).to_string()
}

fn selector_is_spread_product(selector: FieldSelector) -> bool {
    matches!(
        selector.product,
        FieldProduct::EnsembleStandardDeviation | FieldProduct::EnsembleSpread
    )
}

pub(super) fn render_filled_field(
    recipe: &PlotRecipe,
    field: &SelectedField2D,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
) -> Result<rustwx_core::Field2D, Box<dyn std::error::Error>> {
    Ok(render_filled_field_marked(recipe, field, extracted)?.0)
}

/// The field a product fills, and whether that fill is the companion wind
/// speed of the product's own field rather than the field itself.
fn render_filled_field_marked(
    recipe: &PlotRecipe,
    field: &SelectedField2D,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
) -> Result<(rustwx_core::Field2D, bool), Box<dyn std::error::Error>> {
    if let Some(wind_speed) = derived_companion_wind_speed_fill(recipe, field, extracted)? {
        return Ok((wind_speed, true));
    }
    let mut converted = convert_filled_field(recipe, field);
    if crate::plot_design::smooth_fill_row(recipe.slug)
        .is_some_and(|row| row.fill == crate::plot_design::SmoothFill::CyclonicSigned)
    {
        cyclonic_signed(&mut converted.values, &field.grid.lat_deg);
    }
    Ok((converted, false))
}

/// The product's own field beside a companion fill, for a run difference to subtract
/// (`rustwx_render::MapRenderRequest::difference_field`): converted as a fill of it would be (MSLP in hPa). Nothing
/// for a map that fills its own field.
pub(super) fn carry_own_field(
    recipe: &PlotRecipe,
    filled: &SelectedField2D,
    companion_fill: bool,
    request: &mut MapRenderRequest,
) {
    if companion_fill {
        request.difference_field = Some(convert_filled_field(recipe, filled).into());
    }
}

/// Say something about the whole map in its header, after any note it already has.
pub(crate) fn add_map_note(request: &mut MapRenderRequest, note: &str) {
    request.subtitle_center = Some(match request.subtitle_center.take() {
        Some(existing) if !existing.is_empty() => format!("{existing}; {note}"),
        _ => note.to_string(),
    });
}

/// Whether a map's vorticity is drawn cyclonic positive on both sides of the equator: it is stored positive
/// counter-clockwise, and the map (`bounds`: west, east, south, north) holds both hemispheres or shares one scale with
/// every view of its run (`fixed`). The rows whose fill is already cyclonic positive
/// (`plot_design::SmoothFill::CyclonicSigned`) are left as they are.
pub(super) fn draws_cyclonic_positive(
    recipe: &PlotRecipe,
    selector: FieldSelector,
    bounds: (f64, f64, f64, f64),
    fixed: bool,
) -> bool {
    (fixed || (bounds.2 < 0.0 && bounds.3 > 0.0))
        && recipe.style == RenderStyle::WeatherVorticity
        && matches!(selector.field, CanonicalField::AbsoluteVorticity | CanonicalField::RelativeVorticity)
        && crate::plot_design::smooth_fill_row(recipe.slug).is_none()
}

/// A field times the sign of the latitude, in place: cyclonic positive in both hemispheres
/// (`plot_design::SmoothFill::CyclonicSigned`). South of the equator the sign is reversed; on and north of it the
/// field is as it is.
pub(crate) fn cyclonic_signed(values: &mut [f32], lat_deg: &[f32]) {
    for (value, lat) in values.iter_mut().zip(lat_deg) {
        if *lat < 0.0 {
            *value = -*value;
        }
    }
}

/// What a map of several fields fills, for a title that names the fill alone
/// (`rustwx_render::MapRenderRequest::fill_title`); None for a map of one
/// field.  `wind` is true when the fill is the speed of the barb wind.
///
/// THE BREAKAGE THIS PREVENTS (a WRF benchmark pair in the site's compare
/// view, 15 Dec 2026): a run difference took the title up to ` / ` for the
/// fill, and the pressure and height maps contour what they name first, so
/// the 10 m wind speed difference was titled `MSLP difference (kt)` and the
/// isobaric ones `500mb Height difference (kt)`.
pub(super) fn fill_title(recipe: &PlotRecipe, wind: bool) -> Option<String> {
    if !wind {
        return (recipe.contours.is_some() || recipe.barbs_u.is_some())
            .then(|| {
                recipe.title.split_once(" / ").or_else(|| {
                    // `10m AGL Wind Speed and Direction`: the barbs are the direction.
                    recipe.title.split_once(" and ").filter(|(_, rest)| rest.ends_with("Direction"))
                })
            })
            .flatten()
            .map(|(filled, _)| filled.trim().to_string());
    }
    let level = match recipe.barbs_u.as_ref()?.selector?.vertical {
        VerticalSelector::HeightAboveGroundMeters(height) => format!("{height}m AGL "),
        VerticalSelector::IsobaricHpa(level) => format!("{level}mb "),
        _ => String::new(),
    };
    let model = if recipe.title.starts_with("GEFS ") { "GEFS " } else { "" };
    let mean = if recipe.title.ends_with(" Mean") { " Mean" } else { "" };
    Some(format!("{model}{level}Wind Speed{mean}"))
}

/// The wind whose speed a pressure or height map fills: its barbs' own
/// components.  None for a map that fills its own field.
pub(super) fn companion_wind<'a>(
    recipe: &PlotRecipe,
    field: &SelectedField2D,
    extracted: &'a HashMap<FieldSelector, SelectedField2D>,
) -> Option<(&'a SelectedField2D, &'a SelectedField2D)> {
    let should_fill_with_companion_wind = (recipe.slug == "mslp_10m_winds"
        || recipe.slug == "gefs_avg_mslp_10m_winds")
        || (recipe.style == RenderStyle::WeatherHeight
            && field.selector.field == CanonicalField::GeopotentialHeight)
        || crate::plot_design::smooth_fill_row(recipe.slug)
            .is_some_and(|row| row.fill == crate::plot_design::SmoothFill::CompanionWindSpeed);
    if !should_fill_with_companion_wind {
        return None;
    }
    let u_selector = recipe.barbs_u.as_ref()?.selector?;
    let v_selector = recipe.barbs_v.as_ref()?.selector?;
    Some((extracted.get(&u_selector)?, extracted.get(&v_selector)?))
}

fn derived_companion_wind_speed_fill(
    recipe: &PlotRecipe,
    field: &SelectedField2D,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
) -> Result<Option<rustwx_core::Field2D>, Box<dyn std::error::Error>> {
    let Some((u, v)) = companion_wind(recipe, field, extracted) else {
        return Ok(None);
    };

    let values: Vec<f32> = u
        .values
        .iter()
        .zip(&v.values)
        .map(|(u_value, v_value)| {
            let speed_ms = ((*u_value as f64).powi(2) + (*v_value as f64).powi(2)).sqrt();
            (speed_ms * 1.943_844_5) as f32
        })
        .collect();

    let field = rustwx_core::Field2D::new(
        rustwx_core::ProductKey::named(format!("{}_wind_speed", recipe.slug)),
        "kt",
        u.grid.clone(),
        values,
    )?;
    Ok(Some(field))
}

/// The unit conversion + display-units override the direct lane applies to
/// a filled field BEFORE its color scale — the single conversion table
/// behind [`convert_filled_field`], factored out so the store viewer
/// resolver converts raw stored values with the SAME arithmetic.
/// The hail maps' colour-bar unit: mm, with the inch the scale's steps are built on.
pub(crate) const VISIBILITY_UNITS: &str = "m, 1600 = 1 mi, 4800 = 3 mi, 8000 = 5 mi";

pub(crate) const HAIL_SIZE_UNITS: &str = "mm, 25.4 mm = 1 in";

pub(crate) fn direct_fill_unit_conversion(
    recipe: &PlotRecipe,
    selector: FieldSelector,
) -> (UnitConvert, Option<&'static str>) {
    let us = us_fill_unit_conversion(recipe, selector);
    if crate::plot_design::active_unit_system() != crate::plot_design::UnitSystem::Metric {
        return us;
    }
    // A metric map: degrees C for degrees F, millimetres of water and centimetres of snow for inches, on the ladders
    // `plot_design::metric_fill_scale` makes. Every other unit (kt, hPa, dBZ) is one unit everywhere.
    match us {
        (UnitConvert::KelvinToFahrenheit, Some("degF")) => (UnitConvert::KelvinToCelsius, Some("degC")),
        (UnitConvert::CelsiusToFahrenheit, Some("degF")) => (UnitConvert::None, Some("degC")),
        (UnitConvert::MmToInches, Some("in"))
            if crate::plot_design::snow_is_measured_in_centimetres(recipe.style) =>
        {
            (UnitConvert::ScaleByDecade(1), Some("cm"))
        }
        (UnitConvert::MmToInches, Some("in")) => (UnitConvert::None, Some("mm")),
        other => other,
    }
}

/// The unit the US map of a recipe is drawn in, where the drawing converts the stored values.
pub(crate) fn us_fill_units(recipe: &PlotRecipe, selector: FieldSelector) -> Option<&'static str> {
    us_fill_unit_conversion(recipe, selector).1
}

fn us_fill_unit_conversion(
    recipe: &PlotRecipe,
    selector: FieldSelector,
) -> (UnitConvert, Option<&'static str>) {
    if selector.field == CanonicalField::SmokeMassDensity {
        (UnitConvert::KgM3ToUgM3, Some("ug/m^3"))
    } else if selector.field == CanonicalField::ColumnIntegratedSmoke {
        (UnitConvert::KgM2ToMgM2, Some("mg/m^2"))
    } else if matches!(
        selector.field,
        CanonicalField::SpecificHumidity
            | CanonicalField::CloudWaterMixingRatio
            | CanonicalField::RainWaterMixingRatio
            | CanonicalField::CloudIceMixingRatio
            | CanonicalField::SnowMixingRatio
            | CanonicalField::GraupelMixingRatio
    ) {
        // A mixing ratio is drawn in grams per kilogram on every route: the
        // section route already speaks g kg-1 and a bar in kg kg-1 read
        // its every tick as 0.
        (UnitConvert::KgPerKgToGPerKg, Some("g kg-1"))
    } else if selector.field == CanonicalField::SupercooledLiquidWaterPath {
        (UnitConvert::None, Some("g m-2"))
    } else if matches!(
        recipe.style,
        RenderStyle::WeatherTemperature | RenderStyle::WeatherDewpoint
    ) {
        if selector_is_spread_product(selector) {
            (UnitConvert::None, Some("K"))
        } else if matches!(
            selector.vertical,
            VerticalSelector::HeightAboveGroundMeters(2)
        ) {
            (UnitConvert::KelvinToFahrenheit, Some("degF"))
        } else {
            (UnitConvert::KelvinToCelsius, Some("degC"))
        }
    } else if recipe.style == RenderStyle::WeatherWbgt {
        // Stored in C; drawn in the F every other 2 m temperature map speaks.
        (UnitConvert::CelsiusToFahrenheit, Some("degF"))
    } else if selector.field == CanonicalField::PressureReducedToMeanSeaLevel {
        (UnitConvert::PaToHpa, Some("hPa"))
    } else if selector.field == CanonicalField::PrecipitableWater {
        (UnitConvert::MmToInches, Some("in"))
    } else if selector.field == CanonicalField::Visibility {
        (UnitConvert::None, Some(VISIBILITY_UNITS))
    } else if selector.field == CanonicalField::AbsoluteVorticity {
        (UnitConvert::PerSecondToE5PerSecond, Some("10^-5 s^-1"))
    } else if matches!(
        selector.field,
        CanonicalField::WindSpeed | CanonicalField::WindGust
    ) || (recipe.style == RenderStyle::WeatherWindComponent
        && matches!(selector.field, CanonicalField::UWind | CanonicalField::VWind))
    {
        (UnitConvert::MsToKnots, Some("kt"))
    } else if selector.field == CanonicalField::TotalPrecipitation {
        if matches!(recipe.style, RenderStyle::WeatherQpf) {
            (UnitConvert::MmToInches, Some("in"))
        } else {
            (UnitConvert::None, Some("mm"))
        }
    } else if matches!(selector.field, CanonicalField::ModelSnowfall | CanonicalField::Snowfall10to1 | CanonicalField::SnowfallKuchera | CanonicalField::SnowfallLiquidEquivalent | CanonicalField::SnowfallNbmRatio | CanonicalField::SnowDepth | CanonicalField::SnowDepthChange) {
        (UnitConvert::MmToInches, Some("in"))
    } else if winter_single_mm(selector.field) {
        // Stored in mm (of snow for the 24 h snowfalls, of liquid for the amounts by type), drawn in inches (/25.4).
        (UnitConvert::MmToInches, Some("in"))
    } else if matches!(recipe.style, RenderStyle::WeatherHail) {
        // Hail size in mm on the scale's inch steps (25.4, 38.1, 50.8, 76.2, 101.6 mm = 1, 1.5, 2, 3, 4 in), every
        // step labelled (direct_recipe_render_controls); the bar says how the two read.  THE BREAKAGE THIS
        // PREVENTS: the bar said only "mm", while hail reports and warnings read inches.
        (UnitConvert::None, Some(HAIL_SIZE_UNITS))
    } else {
        (UnitConvert::None, None)
    }
}

/// How a single run's amount recipe (a snowfall, a snow depth, a liquid amount by type) is drawn: its colour classes,
/// its legend (flat classes, the bar labelled at the class breaks) and its display conversion and units.  The single
/// run's direct lane draws the recipe with exactly these (scale_for_filled_selector_in, direct_recipe_render_controls,
/// direct_fill_unit_conversion); the ensemble's maps of the same quantity (rw-wrfbatch ensemble_products, rw_ensbatch)
/// take them from here, so a member's map and the single run's map share one colour table, one fill and one bar.
///
/// WHAT BREAKAGE THIS PREVENTS (amount check, 23 Nov 2026): the ensemble snowfall maps took the snowfall levels
/// through a stepped legend, which densifies the classes and samples the rain palette by value: a cell part way through
/// a class was painted toward the next class's colour, under a bar ticked linearly 0, 5, 10 ... 60, and 89 % of the
/// cells whose 2-member mean 10:1 was 8-10 in were painted in the 10-12 in class.
#[derive(Debug, Clone)]
pub struct AmountPresentation {
    pub scale: ColorScale,
    pub legend: rustwx_render::LegendControls,
    pub convert: crate::viewer::UnitConvert,
    pub display_units: String,
}

/// [`AmountPresentation`] of the amount recipe `slug`; None for a slug that is not an amount drawn by class.
pub fn amount_presentation(slug: &str) -> Option<AmountPresentation> {
    let recipe = rustwx_models::plot_recipe(slug)?;
    let selector = recipe.filled.selector?;
    let (mode, _) = direct_recipe_render_controls(recipe, selector);
    if mode != Some(LegendMode::Thresholds) {
        return None;
    }
    let (convert, units) = direct_fill_unit_conversion(recipe, selector);
    Some(AmountPresentation {
        scale: scale_for_filled_selector_in(recipe, selector, &[], Hemisphere::Northern),
        legend: rustwx_render::LegendControls { density: LevelDensity::default(), mode: LegendMode::Thresholds },
        convert,
        display_units: units.unwrap_or("").to_string(),
    })
}

/// The single run's winter fields stored in mm and drawn in inches: the 24 h snowfalls and the liquid since the start
/// by precipitation type.
pub fn winter_single_mm(field: CanonicalField) -> bool {
    matches!(field, CanonicalField::Snowfall10to1Day | CanonicalField::SnowfallKucheraDay
        | CanonicalField::ModelSnowfallDay | CanonicalField::SnowfallNbmRatioDay
        | CanonicalField::SnowLiquidAccumulation | CanonicalField::IcePelletsAccumulation
        | CanonicalField::FreezingRainAccumulation | CanonicalField::RainAccumulation)
}

pub(super) fn convert_filled_field(
    recipe: &PlotRecipe,
    field: &SelectedField2D,
) -> rustwx_core::Field2D {
    let mut core = field.clone().into_field2d();
    let (convert, units_override) = direct_fill_unit_conversion(recipe, field.selector);
    if !matches!(convert, UnitConvert::None) {
        for value in &mut core.values {
            *value = convert.apply(*value);
        }
    }
    if let Some(units) = units_override {
        core.units = units.to_string();
    }
    core
}

pub(super) fn should_render_overlay_only(
    selector: FieldSelector,
    has_explicit_contours: bool,
) -> bool {
    if has_explicit_contours {
        return false;
    }
    // An isobaric geopotential height is a contour-analysis field: the
    // convention is heights as contours, colour reserved for the wind.
    // The SURFACE member of the same canonical field is a different
    // physical quantity -- orography -- and reads only as a fill; sending
    // it down the contour-analysis path would draw a blank map.  The
    // height of an ISOTHERM is a third quantity, where the air reaches a
    // named temperature, and reads as a fill for the same reason: drawn
    // overlay-only it came out as decametre contours on a blank map.
    matches!(selector.field, CanonicalField::GeopotentialHeight)
        && !matches!(
            selector.vertical,
            VerticalSelector::Surface | VerticalSelector::IsothermCelsius(_)
        )
}

pub(super) fn scale_for_filled_selector(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
    values: &[f32],
) -> ColorScale {
    scale_for_filled_selector_in(
        recipe, filled_selector, values, Hemisphere::Northern)
}

pub(super) fn scale_for_filled_selector_in(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
    values: &[f32],
    hemisphere: Hemisphere,
) -> ColorScale {
    scale_for_filled_selector_on(recipe, filled_selector, values, hemisphere, None)
}

/// [`scale_for_filled_selector_in`] on a grid whose longer side is `grid_km`
/// (plot_design::grid_longer_side_km of the filled field's own grid), which a
/// fitted-scale row's `small_grid_km` reads; None draws it as a large grid.
pub(super) fn scale_for_filled_selector_on(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
    values: &[f32],
    hemisphere: Hemisphere,
    grid_km: Option<f64>,
) -> ColorScale {
    scale_for_filled_selector_on_fitted(
        recipe, filled_selector, values, hemisphere, grid_km,
        !crate::plot_design::styles_fixed_for_the_run(), None)
}

/// The fill scale of a request; `fit_to_frame` false (the globe's tiles,
/// `plot_design::styles_fixed_for_the_run`) fits nothing to the frame: a
/// fixed ladder as it is, or the fitted-scale table's ladder for the whole
/// globe, so each hour and view of a run is coded on the one ladder its
/// plane's style serves.
pub(super) fn scale_for_filled_selector_fitted(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
    values: &[f32],
    hemisphere: Hemisphere,
    fit_to_frame: bool,
) -> ColorScale {
    scale_for_filled_selector_on_fitted(recipe, filled_selector, values, hemisphere, None, fit_to_frame, None)
}

/// The fill scale on a grid whose longer side is `grid_km`, fitted to the
/// frame only when `fit_to_frame` (both rules above in one place).
///
/// `hold`: the run's held scales and this product's key on this grid
/// (plot_design::hold_key).  With it a fitted scale is chosen once, by the
/// first frame drawn, and held for every later frame of the run
/// (plot_design::held_fill_scale); without it the scale is fitted to this
/// frame alone.  The 10 m wind is never fitted: its fixed ladder on every
/// frame, view and run (the breakage is named below).  A product the user gave a scale
/// (`--scale product=...`) is not fitted here: `standard` keeps the ladder
/// as it is, and a range is applied where every door saves
/// (plot_design::apply_user_scale).
pub(super) fn scale_for_filled_selector_on_fitted(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
    values: &[f32],
    hemisphere: Hemisphere,
    grid_km: Option<f64>,
    fit_to_frame: bool,
    hold: Option<(&crate::plot_design::ScaleHold, &str)>,
) -> ColorScale {
    if selector_is_spread_product(filled_selector) {
        return ensemble_spread_scale(values);
    }
    let scale = scale_for_recipe_in(recipe, filled_selector, hemisphere);
    // A smooth-fill row's ladder is fixed for every frame and view (plot_design::SMOOTH_FILL_ROWS).
    if crate::plot_design::smooth_fill_row(recipe.slug).is_some() {
        return scale;
    }
    if crate::plot_design::user_scale_for(recipe.slug).is_some() {
        return scale;
    }
    if !fit_to_frame {
        // The table's ladder for the whole globe, never one fitted to this
        // frame (plot_design::tile_ladder).
        return match (&recipe.style, scale) {
            (RenderStyle::WeatherTemperature | RenderStyle::WeatherDewpoint, ColorScale::Discrete(discrete)) => {
                match crate::plot_design::fitted_scale_row(filled_selector) {
                    Some(row) => ColorScale::Discrete(crate::plot_design::tile_ladder(discrete, filled_selector, row)),
                    None => ColorScale::Discrete(discrete),
                }
            }
            (_, scale) => scale,
        };
    }
    // The 10 m wind (its own map, and the companion wind magnitude these
    // pressure recipes fill in knots) keeps the product's fixed ladder on
    // every frame, view and run: an amount above its top takes the top
    // colour under the bar's arrow.  THE BREAKAGE THIS PREVENTS (WOOF,
    // 14 Dec 2026): the ladder was stretched past the first frame's strongest
    // wind and its colours resampled, so the whole-globe 10 m wind of one hex
    // run drew 0-60 kt and the same wind on another run 0-100 kt, every
    // colour moved; a regional map with a wind over 60 kt moved the same way.
    if recipe.slug == "mslp_10m_winds" || recipe.slug == "gefs_avg_mslp_10m_winds" {
        return scale;
    }
    match (&recipe.style, filled_selector.field, filled_selector.vertical, scale) {
        (_, CanonicalField::WindSpeed, VerticalSelector::HeightAboveGroundMeters(10), scale) => scale,
        // A temperature fill's fixed ladder is fitted to its field by the
        // fitted-scale table (data/fitted-scales.json): isobaric levels and the
        // 2 m dewpoint widen past a field outside the ladder; 2 m temperature on a small grid
        // gets a narrow ladder cut for it at every frame, and on a larger grid
        // a narrow field's ladder widens smoothly to the fixed one.
        (RenderStyle::WeatherTemperature | RenderStyle::WeatherDewpoint, _, _, ColorScale::Discrete(discrete)) => {
            match (crate::plot_design::fitted_scale_row(filled_selector), hold) {
                (Some(row), Some((hold, key))) => ColorScale::Discrete(crate::plot_design::held_fill_scale(
                    hold, key, recipe.slug, discrete, values, row, grid_km)),
                (Some(row), None) => ColorScale::Discrete(
                    crate::plot_design::fit_scale_to_field_on(discrete, values, row, grid_km)),
                (None, _) => ColorScale::Discrete(discrete),
            }
        }
        (_, _, _, scale) => scale,
    }
}


fn ensemble_spread_scale(values: &[f32]) -> ColorScale {
    let mut finite = values
        .iter()
        .filter_map(|value| {
            let value = *value as f64;
            value.is_finite().then_some(value.max(0.0))
        })
        .collect::<Vec<_>>();
    finite.sort_by(|a, b| a.total_cmp(b));
    let p99 = percentile_sorted(&finite, 0.99).unwrap_or(1.0);
    let upper = nice_spread_upper_bound(p99);
    let step = nice_spread_step(upper / 16.0);
    ColorScale::Discrete(DiscreteColorScale {
        levels: range_step(0.0, upper + step * 0.5, step),
        colors: ensemble_spread_colors(),
        extend: ExtendMode::Max,
        mask_below: None,
    })
}

fn percentile_sorted(values: &[f64], percentile: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let index = ((values.len() - 1) as f64 * percentile.clamp(0.0, 1.0)).round() as usize;
    values.get(index).copied()
}

fn nice_spread_upper_bound(value: f64) -> f64 {
    let value = if value.is_finite() && value > 0.0 {
        value
    } else {
        1.0
    };
    let magnitude = 10_f64.powf(value.log10().floor());
    for multiple in [1.0, 2.0, 2.5, 5.0, 10.0] {
        let candidate = multiple * magnitude;
        if candidate >= value {
            return candidate.max(0.1);
        }
    }
    (10.0 * magnitude).max(0.1)
}

fn nice_spread_step(value: f64) -> f64 {
    let value = if value.is_finite() && value > 0.0 {
        value
    } else {
        0.1
    };
    let magnitude = 10_f64.powf(value.log10().floor());
    for multiple in [1.0, 2.0, 2.5, 5.0, 10.0] {
        let candidate = multiple * magnitude;
        if candidate >= value {
            return candidate.max(0.01);
        }
    }
    (10.0 * magnitude).max(0.01)
}

fn ensemble_spread_colors() -> Vec<Color> {
    vec![
        Color::rgba(247, 251, 255, 255),
        Color::rgba(222, 235, 247, 255),
        Color::rgba(198, 219, 239, 255),
        Color::rgba(158, 202, 225, 255),
        Color::rgba(107, 174, 214, 255),
        Color::rgba(49, 130, 189, 255),
        Color::rgba(8, 81, 156, 255),
        Color::rgba(8, 48, 107, 255),
    ]
}

pub(super) fn scale_for_recipe(recipe: &PlotRecipe, filled_selector: FieldSelector) -> ColorScale {
    scale_for_recipe_in(recipe, filled_selector, Hemisphere::Northern)
}

pub(super) fn scale_for_recipe_in(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
    hemisphere: Hemisphere,
) -> ColorScale {
    crate::plot_design::operational_fill_scale_for_recipe_in(
        recipe, filled_selector, hemisphere)
}

pub(super) fn build_contour_layers(
    recipe: &PlotRecipe,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
    contour_layer_cache: &SharedContourLayerCache,
) -> Vec<ContourLayer> {
    let Some(spec) = &recipe.contours else {
        return Vec::new();
    };
    let Some(selector) = spec.selector else {
        return Vec::new();
    };
    let Some(field) = extracted.get(&selector) else {
        return Vec::new();
    };
    // A row that draws its contours its own way (plot_design::ROW_CONTOURS): its own levels, from its own prepared
    // field. Never through the shared cache, which holds the field's operational layer for the older rows.
    if let Some(row) = crate::plot_design::row_contours(recipe.slug) {
        let terrain = row
            .high_ground
            .and_then(|_| extracted.get(&FieldSelector::surface(CanonicalField::GeopotentialHeight)))
            .filter(|terrain| terrain.values.len() == field.values.len())
            .map(|terrain| terrain.values.as_slice());
        return crate::plot_design::row_contour_layer(row, selector, &field.values, &field.grid, terrain)
            .into_iter()
            .collect();
    }

    cached_contour_layer(
        selector,
        &field.values,
        field.grid.shape.nx,
        field.grid.shape.ny,
        contour_layer_cache,
    )
    .into_iter()
    .collect()
}

/// The translucent fill under the recipe's contour overlay, where the
/// overlay field has one (the UH overlays on reflectivity).
fn build_contour_fill_layers(
    recipe: &PlotRecipe,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
) -> Vec<rustwx_render::ContourFillLayer> {
    let Some(selector) = recipe.contours.as_ref().and_then(|spec| spec.selector) else {
        return Vec::new();
    };
    let Some(field) = extracted.get(&selector) else {
        return Vec::new();
    };
    crate::plot_design::operational_contour_fill_for_values(selector, &field.values)
        .into_iter()
        .collect()
}

fn cached_contour_layer(
    selector: FieldSelector,
    values: &[f32],
    nx: usize,
    ny: usize,
    contour_layer_cache: &SharedContourLayerCache,
) -> Option<ContourLayer> {
    let key = (selector, nx, ny);
    {
        let cache = contour_layer_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(layer) = cache.get(&key) {
            return layer.clone();
        }
    }

    let contour_values = contour_values_for_render(selector, values, nx, ny);
    let layer = crate::plot_design::operational_contour_layer_for_values(selector, &contour_values);
    let mut cache = contour_layer_cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.entry(key).or_insert_with(|| layer.clone()).clone()
}

fn contour_values_for_render(
    selector: FieldSelector,
    values: &[f32],
    nx: usize,
    ny: usize,
) -> Vec<f32> {
    if selector.field == CanonicalField::PressureReducedToMeanSeaLevel {
        smooth_contour_values(values, nx, ny, pressure_contour_smoothing_passes())
    } else {
        values.to_vec()
    }
}

fn pressure_contour_smoothing_passes() -> usize {
    std::env::var("RUSTWX_PRESSURE_CONTOUR_SMOOTH_PASSES")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .or_else(|| rustwx_render::theme::active_theme().contour_smooth_passes("mslp"))
        .unwrap_or(0)
        .clamp(0, 12)
}

fn smooth_contour_values(values: &[f32], nx: usize, ny: usize, passes: usize) -> Vec<f32> {
    if passes == 0 || nx < 3 || ny < 3 || values.len() != nx.saturating_mul(ny) {
        return values.to_vec();
    }

    let mut current = values.to_vec();
    let mut next = current.clone();
    for _ in 0..passes {
        for j in 0..ny {
            let y0 = j.saturating_sub(2);
            let y1 = (j + 2).min(ny - 1);
            for i in 0..nx {
                let x0 = i.saturating_sub(2);
                let x1 = (i + 2).min(nx - 1);
                let mut sum = 0.0_f32;
                let mut count = 0usize;
                for yy in y0..=y1 {
                    let row = yy * nx;
                    for xx in x0..=x1 {
                        let value = current[row + xx];
                        if value.is_finite() {
                            sum += value;
                            count += 1;
                        }
                    }
                }
                next[j * nx + i] = if count > 0 {
                    sum / count as f32
                } else {
                    f32::NAN
                };
            }
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

fn build_streamline_layers(
    recipe: &PlotRecipe,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
    bounds: (f64, f64, f64, f64),
    streamline_layer_cache: &SharedStreamlineLayerCache,
    barb_stride_cache: &SharedBarbStrideCache,
) -> Vec<WindStreamlineLayer> {
    if recipe.style == RenderStyle::WeatherIvt { return Vec::new(); }
    let (Some(u_spec), Some(v_spec)) = (&recipe.barbs_u, &recipe.barbs_v) else {
        return Vec::new();
    };
    let (Some(u_selector), Some(v_selector)) = (u_spec.selector, v_spec.selector) else {
        return Vec::new();
    };
    let (Some(u), Some(v)) = (extracted.get(&u_selector), extracted.get(&v_selector)) else {
        return Vec::new();
    };
    if u_selector.field == CanonicalField::IvtEastward || !static_streamlines_enabled_for_grid(&u.grid) {
        return Vec::new();
    }
    let key = BarbStrideCacheKey {
        u_selector,
        v_selector,
        bounds_bits: [
            bounds.0.to_bits(),
            bounds.1.to_bits(),
            bounds.2.to_bits(),
            bounds.3.to_bits(),
        ],
    };
    {
        let cache = streamline_layer_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(layers) = cache.get(&key) {
            return layers.clone();
        }
    }

    let (stride_x, stride_y) =
        cached_streamline_strides(u_selector, v_selector, &u.grid, bounds, barb_stride_cache);
    let style = crate::plot_design::operational_wind_streamline_style(stride_x, stride_y);
    let layers = vec![WindStreamlineLayer {
        u: u.values.iter().map(|value| value * 1.943_844_5).collect(),
        v: v.values.iter().map(|value| value * 1.943_844_5).collect(),
        stride_x: style.stride_x,
        stride_y: style.stride_y,
        color: style.color,
        width: style.width,
        max_steps: style.max_steps,
        step_cells: style.step_cells,
        min_speed: style.min_speed,
    }];
    let mut cache = streamline_layer_cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.entry(key).or_insert_with(|| layers.clone()).clone()
}

fn build_barb_layers(
    recipe: &PlotRecipe,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
    bounds: (f64, f64, f64, f64),
    barb_layer_cache: &SharedBarbLayerCache,
    barb_stride_cache: &SharedBarbStrideCache,
) -> Vec<WindBarbLayer> {
    let (Some(u_spec), Some(v_spec)) = (&recipe.barbs_u, &recipe.barbs_v) else {
        return Vec::new();
    };
    let (Some(u_selector), Some(v_selector)) = (u_spec.selector, v_spec.selector) else {
        return Vec::new();
    };
    let (Some(u), Some(v)) = (extracted.get(&u_selector), extracted.get(&v_selector)) else {
        return Vec::new();
    };
    let is_transport = u_selector.field == CanonicalField::IvtEastward || recipe.style == RenderStyle::WeatherIvt;
    let key = BarbStrideCacheKey {
        u_selector,
        v_selector,
        bounds_bits: [
            bounds.0.to_bits(),
            bounds.1.to_bits(),
            bounds.2.to_bits(),
            bounds.3.to_bits(),
        ],
    };
    {
        let cache = barb_layer_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(layers) = cache.get(&key) {
            return layers.clone();
        }
    }

    let (stride_x, stride_y) =
        cached_barb_strides(u_selector, v_selector, &u.grid, bounds, barb_stride_cache);
    let layers = vec![WindBarbLayer {
        direction_arrows: is_transport,
        u: u.values.iter().map(|value| value * if is_transport {1.0} else {1.943_844_5}).collect(),
        v: v.values.iter().map(|value| value * if is_transport {1.0} else {1.943_844_5}).collect(),
        stride_x,
        stride_y,
        spacing_px: static_barb_spacing_px(),
        color: Color::BLACK,
        halo_color: Color::WHITE,
        halo_width: static_barb_halo_width(),
        width: static_barb_width(),
        length_px: static_barb_length_px(),
        // Speed-scaled arrows only when a caller asked (`--quivers`,
        // `--curved-quivers`); a transport layer keeps its direction arrows.
        quiver: if is_transport {
            None
        } else {
            crate::shared_context::wind_quiver_style_kt(crate::plot_design::wind_arrow_key_kt(u_selector.vertical))
        },
    }];
    let mut cache = barb_layer_cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.entry(key).or_insert_with(|| layers.clone()).clone()
}

fn cached_barb_strides(
    u_selector: FieldSelector,
    v_selector: FieldSelector,
    grid: &rustwx_core::LatLonGrid,
    bounds: (f64, f64, f64, f64),
    barb_stride_cache: &SharedBarbStrideCache,
) -> (usize, usize) {
    let key = BarbStrideCacheKey {
        u_selector,
        v_selector,
        bounds_bits: [
            bounds.0.to_bits(),
            bounds.1.to_bits(),
            bounds.2.to_bits(),
            bounds.3.to_bits(),
        ],
    };

    {
        let cache = barb_stride_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(&strides) = cache.get(&key) {
            return strides;
        }
    }

    let (visible_nx, visible_ny) = visible_grid_span(grid, bounds);
    let density = static_barb_density_scale();
    let (target_columns, target_rows) = barb_target_columns_rows(bounds);
    let strides = (
        ((visible_nx as f64 / (target_columns * density)).round() as usize).clamp(2, 128),
        ((visible_ny as f64 / (target_rows * density)).round() as usize).clamp(2, 96),
    );

    let mut cache = barb_stride_cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *cache.entry(key).or_insert(strides)
}

pub(super) fn barb_target_columns_rows(bounds: (f64, f64, f64, f64)) -> (f64, f64) {
    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    if is_global_scale_domain(bounds) {
        (34.0, 16.0)
    } else if is_broad_continent_scale_domain(bounds) {
        (26.0, 13.0)
    } else if lat_span <= 12.0 && lon_span <= 20.0 {
        (28.0, 18.0)
    } else {
        (23.0, 14.0)
    }
}

fn cached_streamline_strides(
    u_selector: FieldSelector,
    v_selector: FieldSelector,
    grid: &rustwx_core::LatLonGrid,
    bounds: (f64, f64, f64, f64),
    barb_stride_cache: &SharedBarbStrideCache,
) -> (usize, usize) {
    let barb_strides = cached_barb_strides(u_selector, v_selector, grid, bounds, barb_stride_cache);
    let density = static_streamline_density_scale();
    (
        ((barb_strides.0 as f64 / density).round() as usize).clamp(2, 96),
        ((barb_strides.1 as f64 / density).round() as usize).clamp(2, 64),
    )
}

fn static_barb_width() -> u32 {
    std::env::var("RUSTWX_BARB_WIDTH")
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(1)
        .clamp(1, 8)
}

fn static_barb_halo_width() -> u32 {
    std::env::var("RUSTWX_BARB_HALO_WIDTH")
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(1)
        .clamp(0, 8)
}

fn static_barb_length_px() -> f64 {
    std::env::var("RUSTWX_BARB_LENGTH_PX")
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(20.0)
        .clamp(6.0, 48.0)
}

fn static_barb_spacing_px() -> f64 {
    std::env::var("RUSTWX_BARB_SPACING_PX")
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(0.0)
        .clamp(0.0, 160.0)
}

fn static_barb_density_scale() -> f64 {
    std::env::var("RUSTWX_BARB_DENSITY")
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(1.0)
        .clamp(0.25, 4.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StreamlineSetting {
    Auto,
    Enabled,
    Disabled,
}

/// The streamline choice in force: an explicit front-door request first,
/// then `RUSTWX_WIND_STREAMLINES`, then the automatic per-grid decision.
///
/// The command line outranks the environment on purpose. A user who types
/// `--streamlines` and gets barbs because a shell profile exported
/// `RUSTWX_WIND_STREAMLINES=0` months ago has no way to see why, and the
/// flag would silently be a lie. The variable keeps working for every
/// caller that has been setting it.
pub(super) fn static_streamline_setting() -> StreamlineSetting {
    if let Some(request) = crate::shared_context::wind_streamline_request() {
        return if request {
            StreamlineSetting::Enabled
        } else {
            StreamlineSetting::Disabled
        };
    }
    // Arrows asked for are the wind layer: no automatic streamlines under them.
    if crate::shared_context::wind_quiver_request().is_some() {
        return StreamlineSetting::Disabled;
    }
    std::env::var("RUSTWX_WIND_STREAMLINES")
        .ok()
        .map(|value| match value.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" => StreamlineSetting::Disabled,
            "1" | "true" | "on" | "yes" | "force" => StreamlineSetting::Enabled,
            _ => StreamlineSetting::Auto,
        })
        .unwrap_or(StreamlineSetting::Auto)
}

fn static_streamlines_enabled_for_grid(grid: &rustwx_core::LatLonGrid) -> bool {
    streamlines_enabled_for_grid(static_streamline_setting(), grid)
}

pub(super) fn streamlines_enabled_for_grid(
    setting: StreamlineSetting,
    grid: &rustwx_core::LatLonGrid,
) -> bool {
    match setting {
        StreamlineSetting::Disabled => false,
        StreamlineSetting::Enabled => true,
        StreamlineSetting::Auto => {
            !rectilinear_latlon_mesh_for_inverse(&grid.lat_deg, &grid.lon_deg)
        }
    }
}

fn static_streamline_density_scale() -> f64 {
    std::env::var("RUSTWX_STREAMLINE_DENSITY")
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(1.0)
        .clamp(0.25, 4.0)
}
