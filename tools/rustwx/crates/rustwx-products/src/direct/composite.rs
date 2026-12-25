use std::collections::HashMap;

use rustwx_core::{FieldSelector, SelectedField2D};
use rustwx_models::{LatestRun, PlotRecipe, RenderStyle, plot_recipe};
use rustwx_render::{LayoutMode, LayoutTable, SheetDoesNotFit, SheetHeader, SheetPlan};

use super::projection::natural_grid_aspect;
use super::rendering::direct_fill_unit_conversion;
use super::titles::direct_panel_title_for_request;
use super::types::{CLOUD_LEVEL_COMPONENT_SLUGS, DirectBatchRequest, PRECIPITATION_TYPE_COMPONENT_SLUGS};
use crate::shared_context::{model_time_subtitle, source_subtitle, static_title_with_suffix};

/// A product drawn as a composed canvas of several member maps: which products its members are. Where they stand is
/// the layout table's answer for the canvas ([`composite_sheet`]), never a property of the product.
#[derive(Debug, Clone, Copy)]
pub(super) struct CompositePanelSpec {
    pub(super) component_slugs: &'static [&'static str],
}

pub(super) fn composite_panel_spec(slug: &str) -> Option<CompositePanelSpec> {
    match slug {
        "cloud_cover_levels" => Some(CompositePanelSpec { component_slugs: CLOUD_LEVEL_COMPONENT_SLUGS }),
        "precipitation_type" => Some(CompositePanelSpec { component_slugs: PRECIPITATION_TYPE_COMPONENT_SLUGS }),
        _ => None,
    }
}

/// A composite with no plan on the canvas it was asked for: the product by name, and the smallest size that holds it.
///
/// THE BREAKAGE THIS PREVENTS (15 Dec 2026): at 320x240 the panels were drawn with no map in them and the run
/// reported a rendered picture.
#[derive(Debug, Clone)]
pub struct CompositeDoesNotFit {
    pub slug: String,
    pub size: SheetDoesNotFit,
}

impl std::fmt::Display for CompositeDoesNotFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} is not drawn at this size: {}", self.slug, self.size)
    }
}

impl std::error::Error for CompositeDoesNotFit {}

/// One composite laid out for its request: the sheet and the text written on it.
#[derive(Debug, Clone)]
pub(super) struct CompositeSheet {
    pub(super) plan: SheetPlan,
    pub(super) labels: Vec<String>,
    title: String,
    units: String,
    subtitle_left: String,
    subtitle_right: String,
}

impl CompositeSheet {
    pub(super) fn header(&self) -> SheetHeader<'_> {
        SheetHeader {
            title: Some(&self.title),
            units: Some(&self.units),
            subtitle_left: Some(&self.subtitle_left),
            subtitle_center: None,
            subtitle_right: Some(&self.subtitle_right),
        }
    }
}

/// `recipe`'s sheet on the request's canvas. Under auto layout the domain's planned canvas says the grid's shape and
/// the table says the sheet's size; on a canvas of a named size the sheet fills exactly that canvas, or the product is
/// refused by name ([`CompositeDoesNotFit`]).
pub(super) fn composite_sheet(
    recipe: &PlotRecipe,
    spec: CompositePanelSpec,
    request: &DirectBatchRequest,
    latest: &LatestRun,
    extracted: &HashMap<FieldSelector, SelectedField2D>,
) -> Result<CompositeSheet, Box<dyn std::error::Error>> {
    let mut members = Vec::with_capacity(spec.component_slugs.len());
    for slug in spec.component_slugs {
        let component = plot_recipe(slug).ok_or_else(|| format!("missing component recipe '{slug}'"))?;
        let selector =
            component.filled.selector.ok_or("component recipe filled field missing selector binding")?;
        let field =
            extracted.get(&selector).ok_or_else(|| format!("missing component selector {selector:?}"))?;
        members.push((component, field));
    }
    let (first_recipe, first) = *members.first().ok_or("a composite product names no component")?;

    let labels: Vec<String> = members.iter().map(|(component, field)| member_label(component, field)).collect();
    // A yes/no sheet says so once, in its title; its panels name their layers.
    let yes_no = members.iter().any(|(component, field)| drawn_yes_no(component, field));
    let title = direct_panel_title_for_request(
        request,
        if yes_no { rustwx_models::CLOUD_YES_NO_LEVELS_TITLE } else { recipe.title },
    );
    let units = member_units(first_recipe, first);
    let subtitle_left = request.subtitle_left_override.clone().unwrap_or_else(|| {
        model_time_subtitle(request.model, &request.date_yyyymmdd, latest.cycle.hour_utc, request.forecast_hour)
    });
    // Resolved as a single map resolves its provenance, through the active theme.
    let subtitle_right = rustwx_render::theme::active_theme()
        .source_subtitle(Some(
            request.subtitle_right_override.clone().unwrap_or_else(|| source_subtitle(latest.source)),
        ))
        .unwrap_or_default();

    let table = LayoutTable::builtin();
    let planned = match rustwx_render::layout_mode() {
        LayoutMode::Auto { class, scale } => {
            rustwx_render::canvas_plan_for(request.output_width, request.output_height)
                .map(|canvas| table.plan_sheet(members.len(), canvas.grid_aspect, class, scale))
        }
        LayoutMode::Fixed => None,
    };
    let plan = match planned {
        Some(plan) => plan,
        None => {
            let aspect = natural_grid_aspect(
                &first.grid.lat_deg,
                &first.grid.lon_deg,
                first.projection.as_ref(),
                request.domain.bounds,
            )?;
            let header = rustwx_render::chrome_plan::PlanHeaderText::compose(
                Some(&title),
                Some(&units),
                Some(&subtitle_left),
                None,
                Some(&subtitle_right),
            );
            table
                .plan_sheet_on(request.output_width, request.output_height, aspect, &header, &labels)
                .map_err(|size| CompositeDoesNotFit { slug: recipe.slug.to_string(), size })?
        }
    };
    Ok(CompositeSheet { plan, labels, title, units, subtitle_left, subtitle_right })
}

/// What a member map is called over its panel: its own title, the domain left to the sheet's header.
fn member_label(component: &PlotRecipe, field: &SelectedField2D) -> String {
    let title = if drawn_yes_no(component, field) {
        rustwx_models::cloud_yes_no_layer(component.slug).to_string()
    } else {
        static_title_with_suffix(component.title)
    };
    rustwx_render::chrome_plan::without_domain_label(&title)
}

/// The units a member's colour bar is in, as its map's own legend names them; empty for a yes/no plane.
fn member_units(component: &PlotRecipe, field: &SelectedField2D) -> String {
    if drawn_yes_no(component, field) {
        return String::new();
    }
    let (_, converted) = direct_fill_unit_conversion(component, field.selector);
    rustwx_render::legend_units_label(converted.unwrap_or(&field.units)).unwrap_or_default()
}

/// Whether a member is a cloud plane stored yes/no, which is drawn and titled as one (plot_design::present_cloud_plane).
fn drawn_yes_no(component: &PlotRecipe, field: &SelectedField2D) -> bool {
    component.style == RenderStyle::WeatherCloudCover && crate::plot_design::cloud_plane_is_yes_no(&field.units)
}
