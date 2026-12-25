use crate::color::Rgba;
use crate::chrome_plan::{PlanHeaderText, draw_plan_colorbar, draw_plan_header};
use crate::colorbar;
use crate::layout_plan::{BarSide, CanvasPlan, canvas_plan_for};
use crate::colormap::LeveledColormap;
use crate::draw;
use crate::overlay::{
    BarbOverlay, ContourFillOverlay, ContourOverlay, InverseProjectedGrid, MapExtent,
    ProjectedGrid, ProjectedPlaceLabelOverlay, ProjectedPointOverlay, ProjectedPolygon,
    ProjectedPolyline, StreamlineOverlay,
};
use crate::presentation::{
    ColorbarOrientation, ProductVisualMode, RenderPresentation, TitleAnchor,
};
use crate::rasterize;
use crate::request::{
    ChromeScale, DomainFrame, DomainFrameSource, ProjectedLabelPlacement, ProjectedMarkerShape,
    ProjectedPlaceLabelPriority, RasterSampleMode,
};
use crate::text;
use image::ExtendedColorType;
use image::ImageEncoder;
use image::RgbaImage;
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::{FilterType, crop_imm, filter3x3, resize};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

#[cfg(test)]
use std::cell::Cell;
#[cfg(test)]
use std::sync::Mutex;

/// Full render configuration.
#[derive(Clone)]
pub struct RenderOpts {
    pub width: u32,
    pub height: u32,
    pub cmap: LeveledColormap,
    pub background: Rgba,
    pub colorbar: bool,
    pub colorbar_units: Option<String>,
    pub title: Option<String>,
    pub subtitle_left: Option<String>,
    pub subtitle_center: Option<String>,
    pub subtitle_right: Option<String>,
    pub cbar_tick_step: Option<f64>,
    /// See [`crate::MapRenderRequest::cbar_names`].
    pub cbar_names: Vec<(f64, String)>,
    pub colorbar_mode: crate::colormap::LegendMode,
    pub chrome_scale: ChromeScale,
    pub supersample_factor: u32,
    /// Drawn pixels to one pixel of the output image: 1, or the factor of a supersampled draw (set by the
    /// supersampling itself), so a limit in output pixels holds at any factor.
    pub supersampled_by: u32,
    pub supersample_sharpen: bool,
    pub raster_sample_mode: RasterSampleMode,
    pub domain_frame: Option<DomainFrame>,
    pub map_extent: Option<MapExtent>,
    pub projected_grid: Option<ProjectedGrid>,
    pub(crate) inverse_projected_grid: Option<InverseProjectedGrid>,
    pub rgba_grid: Option<Vec<Rgba>>,
    /// Filled polygons (lat/lon-derived). Drawn BEFORE the data raster so the
    /// data overlays on top; ordering within the list is bottom-to-top.
    /// Typical stack: ocean → land → lakes.
    pub projected_polygons: Vec<ProjectedPolygon>,
    pub projected_data_polygons: Vec<ProjectedPolygon>,
    /// An unstructured mesh drawn cell by cell in the variable-data pass.
    pub mesh_cells: Option<MeshCellsOverlay>,
    pub projected_place_labels: Vec<ProjectedPlaceLabelOverlay>,
    pub projected_points: Vec<ProjectedPointOverlay>,
    pub projected_lines: Vec<ProjectedPolyline>,
    /// Translucent banded fills drawn over the data raster and under the
    /// linework and contour lines; empty draws nothing.
    pub contour_fills: Vec<ContourFillOverlay>,
    pub contours: Vec<ContourOverlay>,
    pub barbs: Vec<BarbOverlay>,
    pub streamlines: Vec<StreamlineOverlay>,
    pub presentation: RenderPresentation,
    /// The product's own reason for a map with nothing to draw. See [`crate::empty_note::empty_map_note`].
    pub empty_note: Option<crate::empty_note::EmptyNote>,
    /// The map's line key (label, line colour): drawn in the colour bar's slot when the map has no colour bar,
    /// which then keeps the slot a colour-bar map has (`crate::line_key`). Empty draws nothing.
    pub line_key: Vec<(String, Rgba)>,
    /// The layout of this map as one cell of a sheet (`MapRenderRequest::member_plan`).
    pub member_plan: Option<CanvasPlan>,
}

impl RenderOpts {
    /// Whether the layout keeps the colour bar's slot: for the bar, or for a line key drawn in its place. A map
    /// with neither lays out exactly as before.
    pub(crate) fn legend_slot(&self) -> bool {
        self.colorbar || !self.line_key.is_empty()
    }
}

/// The mesh layer as the renderer holds it: the cells and the resolved
/// style, so the supersample pass can scale the hairline without reaching
/// back into the theme.
#[derive(Debug, Clone)]
pub struct MeshCellsOverlay {
    pub cells: Vec<crate::mesh_cells::MeshCell>,
    pub style: crate::mesh_cells::MeshDrawStyle,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RenderImageTiming {
    pub layout_ms: u128,
    pub background_ms: u128,
    pub polygon_fill_ms: u128,
    pub projected_pixel_ms: u128,
    pub rasterize_ms: u128,
    pub raster_blit_ms: u128,
    pub linework_ms: u128,
    pub contour_ms: u128,
    #[serde(default)]
    pub contour_bucket_ms: u128,
    #[serde(default)]
    pub contour_extrema_ms: u128,
    #[serde(default)]
    pub contour_label_draw_ms: u128,
    #[serde(default)]
    pub contour_segment_count: u64,
    pub barb_ms: u128,
    #[serde(default)]
    pub outside_frame_clear_ms: u128,
    pub chrome_ms: u128,
    pub colorbar_ms: u128,
    #[serde(default)]
    pub downsample_ms: u128,
    pub postprocess_ms: u128,
    pub total_ms: u128,
    /// The map frame's pixel box inside the image: origin then size.
    ///
    /// gpuwm addition (VENDOR.md): `map_w`/`map_h` were already published
    /// here, but a size without an origin cannot place a point -- the
    /// title row and the colourbar push the map down and right by tens of
    /// pixels, which at global scale is degrees.  Anything georeferencing
    /// a finished panel needs all four.
    #[serde(default)]
    pub map_x: u32,
    #[serde(default)]
    pub map_y: u32,
    #[serde(default)]
    pub map_w: u32,
    #[serde(default)]
    pub map_h: u32,
    /// True when the map rectangle above still describes the PNG that was
    /// written.
    ///
    /// gpuwm addition (VENDOR.md).  Three post-render passes can move the
    /// map inside the canvas after the layout is fixed -- the map-viewport
    /// crop, the horizontal recentre, and the optional vertical trim.
    /// Each of them reports the offset it applied and the save path folds
    /// that offset back into `map_x`/`map_y`, so the rectangle FOLLOWS the
    /// map.  Where the moved rectangle overhangs the written image (a
    /// regional grid drawn in a frame wider than its data is recentred by
    /// more than its margin; a crop or trim cuts into the padded
    /// viewport), the rectangle is CLIPPED to the pixels that survive and
    /// the four `map_clip_*` fractions below say how much of each side
    /// went, so the projected extent can be cut by the same fraction and
    /// the published transform still describes the file.  This goes false
    /// only when no pixel of the rectangle survives inside the written
    /// image, because a rectangle with no area places nothing; the flag
    /// lets a consumer refuse instead of guessing.
    #[serde(default)]
    pub plot_rect_describes_the_png: bool,
    /// The fraction of the UNCLIPPED map rectangle's pixel span (its
    /// width or height less one, the span `PanelGeoReference` maps the
    /// extent onto) that a post-render pass cut off each side.  All zero
    /// when the whole rectangle is inside the written image.
    #[serde(default)]
    pub map_clip_left: f64,
    #[serde(default)]
    pub map_clip_right: f64,
    #[serde(default)]
    pub map_clip_top: f64,
    #[serde(default)]
    pub map_clip_bottom: f64,
    /// The written image's own size.
    ///
    /// gpuwm addition (VENDOR.md): the map-viewport crop and the vertical
    /// trim SHRINK the canvas below the requested width/height, so
    /// anything describing the finished file (the published georeference)
    /// must read the file's size here, not the request's.
    #[serde(default)]
    pub image_w: u32,
    #[serde(default)]
    pub image_h: u32,
    /// Net movement the post-render passes applied to the map inside the
    /// canvas: positive x is rightward, positive y is downward, and both
    /// are already folded into `map_x`/`map_y` above.
    ///
    /// gpuwm addition (VENDOR.md).  Published separately so a consumer
    /// (or a test) can reconstruct the PRE-pass layout exactly -- which is
    /// how the pixel gate proves an unadjusted rectangle is measurably
    /// wrong rather than trusting the adjustment by construction.
    #[serde(default)]
    pub postprocess_offset_x: i64,
    /// The right end of the columns the map is centred on when its colour bar stands beside it: the bar and room for
    /// four characters of numbers, whatever this product's numbers are. `None` with no bar there.
    pub centring_right_px: Option<u32>,
    #[serde(default)]
    pub postprocess_offset_y: i64,
    #[serde(default)]
    pub has_projected_grid: bool,
    #[serde(default)]
    pub has_inverse_raster: bool,
    #[serde(default)]
    pub projection_clip_mask_present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain_clip_rect: Option<[u32; 4]>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RenderPngTiming {
    pub image_timing: RenderImageTiming,
    #[serde(default)]
    pub render_to_image_ms: u128,
    pub png_encode_ms: u128,
    #[serde(default)]
    pub png_write_ms: u128,
    pub total_ms: u128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PngCompressionMode {
    #[default]
    Default,
    Fast,
    Fastest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PngWriteOptions {
    #[serde(default)]
    pub compression: PngCompressionMode,
}

impl Default for PngWriteOptions {
    fn default() -> Self {
        Self {
            compression: PngCompressionMode::Default,
        }
    }
}

impl Default for RenderOpts {
    fn default() -> Self {
        Self {
            width: 1100,
            height: 850,
            cmap: LeveledColormap {
                levels: vec![],
                colors: vec![],
                legend_levels: vec![],
                legend_colors: vec![],
                under_color: None,
                over_color: None,
                mask_below: None,
                categories: false,
                equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
            },
            background: Rgba::WHITE,
            colorbar: true,
            colorbar_units: None,
            title: None,
            subtitle_left: None,
            subtitle_center: None,
            subtitle_right: None,
            cbar_tick_step: None,
            cbar_names: Vec::new(),
            colorbar_mode: crate::colormap::LegendMode::Stepped,
            chrome_scale: ChromeScale::default(),
            supersample_factor: 1,
            supersampled_by: 1,
            supersample_sharpen: true,
            raster_sample_mode: RasterSampleMode::default(),
            domain_frame: None,
            map_extent: None,
            projected_grid: None,
            inverse_projected_grid: None,
            rgba_grid: None,
            projected_polygons: vec![],
            projected_data_polygons: vec![],
            mesh_cells: None,
            projected_place_labels: vec![],
            projected_points: vec![],
            projected_lines: vec![],
            contour_fills: vec![],
            contours: vec![],
            barbs: vec![],
            streamlines: vec![],
            presentation: RenderPresentation::for_mode_from_env(
                ProductVisualMode::FilledMeteorology,
            ),
            empty_note: None,
            line_key: vec![],
            member_plan: None,
        }
    }
}

impl RenderOpts {
    /// The plan this map is laid out by: its own as a sheet's cell, else the one registered for its canvas.
    pub(crate) fn canvas_plan(&self) -> Option<CanvasPlan> {
        self.member_plan.or_else(|| canvas_plan_for(self.width, self.height))
    }
}

struct Layout {
    map_x: u32,
    map_y: u32,
    map_w: u32,
    map_h: u32,
    cbar_x: u32,
    cbar_y: u32,
    cbar_w: u32,
    cbar_h: u32,
    title_y: u32,
    subtitle_y: u32,
    text_scale: u32,
    label_gap: u32,
    /// Label halo (opaque; each use sets its own alpha).  White unless a
    /// theme names the surface colour.
    halo: Rgba,
    /// Title size factor from the theme; 1.0 draws exactly as before.
    title_factor: f32,
    /// Subtitle and colorbar label size factor from the theme.
    label_factor: f32,
    /// The planned geometry, when the canvas was sized from the grid
    /// (`layout_plan`).  The map and bar rectangles above are copied from
    /// it; the chrome reads its header rows and font sizes.
    plan: Option<CanvasPlan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LocalRect {
    min_x: u32,
    max_x: u32,
    min_y: u32,
    max_y: u32,
}

impl LocalRect {
    fn from_bounds(bounds: (u32, u32, u32, u32)) -> Self {
        let (min_x, max_x, min_y, max_y) = bounds;
        Self {
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }

    fn width(self) -> u32 {
        self.max_x.saturating_sub(self.min_x).saturating_add(1)
    }

    fn height(self) -> u32 {
        self.max_y.saturating_sub(self.min_y).saturating_add(1)
    }

    fn expanded_within(self, padding: u32, max_w: u32, max_h: u32) -> Self {
        Self {
            min_x: self.min_x.saturating_sub(padding),
            max_x: self
                .max_x
                .saturating_add(padding)
                .min(max_w.saturating_sub(1)),
            min_y: self.min_y.saturating_sub(padding),
            max_y: self
                .max_y
                .saturating_add(padding)
                .min(max_h.saturating_sub(1)),
        }
    }
}

#[derive(Clone)]
struct CachedProjectedPixels {
    grid_hash: u64,
    nx: usize,
    ny: usize,
    map_w: u32,
    map_h: u32,
    extent_bits: [u64; 4],
    pixels: Arc<[Option<(f32, f32)>]>,
}

impl CachedProjectedPixels {
    fn new(
        grid: &ProjectedGrid,
        extent: &MapExtent,
        layout: &Layout,
        pixels: Arc<[Option<(f32, f32)>]>,
    ) -> Self {
        Self {
            grid_hash: hash_projected_grid(grid),
            nx: grid.nx,
            ny: grid.ny,
            map_w: layout.map_w,
            map_h: layout.map_h,
            extent_bits: extent_bits(extent),
            pixels,
        }
    }

    fn matches(&self, grid: &ProjectedGrid, extent: &MapExtent, layout: &Layout) -> bool {
        self.nx == grid.nx
            && self.ny == grid.ny
            && self.map_w == layout.map_w
            && self.map_h == layout.map_h
            && self.extent_bits == extent_bits(extent)
            && self.grid_hash == hash_projected_grid(grid)
    }
}

#[derive(Clone)]
struct CachedStaticBase {
    key: u64,
    image: RgbaImage,
}

struct VariableLayerTiming {
    rasterize_ms: u128,
    raster_blit_ms: u128,
    linework_ms: u128,
    contour_ms: u128,
    contour_profile: ContourDrawTiming,
    barb_ms: u128,
    outside_frame_clear_ms: u128,
    domain_frame_rect: Option<LocalRect>,
    domain_clip_rect: Option<LocalRect>,
    projection_clip_mask_present: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct ContourDrawTiming {
    bucket_ms: u128,
    extrema_ms: u128,
    label_draw_ms: u128,
    segment_count: u64,
}

impl ContourDrawTiming {
    fn add(&mut self, other: Self) {
        self.bucket_ms = self.bucket_ms.saturating_add(other.bucket_ms);
        self.extrema_ms = self.extrema_ms.saturating_add(other.extrema_ms);
        self.label_draw_ms = self.label_draw_ms.saturating_add(other.label_draw_ms);
        self.segment_count = self.segment_count.saturating_add(other.segment_count);
    }
}

thread_local! {
    static PROJECTED_PIXEL_CACHE: RefCell<Option<CachedProjectedPixels>> = const { RefCell::new(None) };
    static STATIC_BASE_CACHE: RefCell<Option<CachedStaticBase>> = const { RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    static PROJECTED_PIXEL_CACHE_MISSES: Cell<usize> = const { Cell::new(0) };
}
#[cfg(test)]
static PROJECTED_PIXEL_CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn compute_layout(
    total_w: u32,
    total_h: u32,
    has_cbar: bool,
    has_title: bool,
    presentation: RenderPresentation,
    chrome_scale: ChromeScale,
) -> Layout {
    let chrome_scale = resolve_chrome_scale(total_w, total_h, chrome_scale);
    let metrics = scaled_layout_metrics(presentation.layout, chrome_scale);
    let text_scale = text_scale_from_chrome(chrome_scale);
    let vertical_colorbar = has_cbar
        && matches!(
            presentation.colorbar.orientation,
            ColorbarOrientation::VerticalRight
        );
    let title_line_h = text::bold_line_height(text_scale);
    let subtitle_line_h = text::regular_line_height(text_scale);
    let label_gap = scale_u32(12, chrome_scale).max(subtitle_line_h.saturating_add(6));
    let header_row_gap = scale_u32(3, chrome_scale);
    let header_top_pad = scale_u32(5, chrome_scale);
    let header_bottom_pad = scale_u32(5, chrome_scale);
    let map_x = metrics.margin_x.min(total_w.saturating_sub(1));
    let title_h = if has_title {
        metrics.title_h.max(
            header_top_pad
                .saturating_add(title_line_h)
                .saturating_add(header_row_gap)
                .saturating_add(subtitle_line_h)
                .saturating_add(header_bottom_pad),
        )
    } else {
        0
    };
    let footer_h = if has_cbar && !vertical_colorbar {
        metrics
            .footer_h
            .max(metrics.colorbar_h + metrics.colorbar_gap + 10)
    } else {
        metrics.footer_h.min(18)
    };
    let map_y = title_h.min(total_h.saturating_sub(1));
    let vertical_cbar_w = metrics.colorbar_h.max(8);
    let side_legend_w = if vertical_colorbar {
        vertical_cbar_w
            .saturating_add(metrics.colorbar_gap)
            .saturating_add(metrics.colorbar_margin_x)
    } else {
        0
    };
    let map_w = total_w.saturating_sub(map_x.saturating_mul(2)).max(1);
    let map_w = map_w.saturating_sub(side_legend_w).max(1);
    let map_h = total_h
        .saturating_sub(map_y)
        .saturating_sub(footer_h)
        .max(1);
    let cbar_h = if vertical_colorbar {
        map_h
    } else if has_cbar {
        metrics.colorbar_h.max(8)
    } else {
        0
    };
    let cbar_x = if vertical_colorbar {
        map_x
            .saturating_add(map_w)
            .saturating_add(metrics.colorbar_gap)
            .min(total_w.saturating_sub(1))
    } else if has_cbar {
        map_x
            .saturating_add(metrics.colorbar_margin_x)
            .min(total_w.saturating_sub(1))
    } else {
        0
    };
    let cbar_w = if vertical_colorbar {
        vertical_cbar_w
    } else if has_cbar {
        map_w
            .saturating_sub(metrics.colorbar_margin_x.saturating_mul(2))
            .max(1)
    } else {
        0
    };
    let cbar_y = if vertical_colorbar {
        map_y
    } else if has_cbar {
        total_h
            .saturating_sub(metrics.colorbar_gap)
            .saturating_sub(cbar_h)
            .max(map_y + map_h)
    } else {
        0
    };

    Layout {
        map_x,
        map_y,
        map_w,
        map_h,
        cbar_x,
        cbar_y,
        cbar_w,
        cbar_h,
        title_y: if has_title { header_top_pad } else { 0 },
        subtitle_y: if has_title {
            header_top_pad
                .saturating_add(title_line_h)
                .saturating_add(header_row_gap)
        } else {
            0
        },
        text_scale,
        label_gap,
        halo: presentation.theme.halo_with_alpha(255),
        title_factor: presentation.theme.title_factor(),
        label_factor: presentation.theme.label_factor(),
        plan: None,
    }
}

fn compute_effective_layout(
    total_w: u32,
    total_h: u32,
    has_cbar: bool,
    has_title: bool,
    presentation: RenderPresentation,
    chrome_scale: ChromeScale,
    has_domain_frame: bool,
    plan: Option<CanvasPlan>,
) -> Layout {
    let mut layout = compute_layout(
        total_w,
        total_h,
        has_cbar,
        has_title,
        presentation,
        chrome_scale,
    );
    reserve_domain_frame_legend_space(
        &mut layout,
        has_cbar,
        has_domain_frame,
        presentation.colorbar.orientation,
    );
    if let Some(plan) = plan {
        apply_canvas_plan(&mut layout, plan, has_cbar);
    }
    layout
}

/// The planned rectangles replace the proportional ones.  Map labels
/// (contours, extrema, places) keep the chrome text scale they always
/// had; only the header and the bar read the plan's pixel sizes.
fn apply_canvas_plan(layout: &mut Layout, plan: CanvasPlan, has_cbar: bool) {
    layout.map_x = plan.map.x;
    layout.map_y = plan.map.y;
    layout.map_w = plan.map.w.max(1);
    layout.map_h = plan.map.h.max(1);
    match plan.bar.filter(|_| has_cbar) {
        Some(bar) => {
            layout.cbar_x = bar.x;
            layout.cbar_y = bar.y;
            layout.cbar_w = bar.w;
            layout.cbar_h = bar.h;
        }
        None => {
            layout.cbar_x = 0;
            layout.cbar_y = 0;
            layout.cbar_w = 0;
            layout.cbar_h = 0;
        }
    }
    layout.plan = Some(plan);
}

fn fit_map_viewport_layout_to_extent(
    layout: &mut Layout,
    total_w: u32,
    has_cbar: bool,
    colorbar_orientation: ColorbarOrientation,
    domain_frame: Option<DomainFrame>,
    extent: Option<&MapExtent>,
) {
    if layout.plan.is_some() {
        return;
    }
    if !matches!(domain_frame, Some(frame) if matches!(frame.source, DomainFrameSource::MapViewport))
    {
        return;
    }
    let Some(extent) = extent else {
        return;
    };
    let dx = extent.x_max - extent.x_min;
    let dy = extent.y_max - extent.y_min;
    if !dx.is_finite() || !dy.is_finite() || dx <= 0.0 || dy <= 0.0 {
        return;
    }

    let target_aspect = dx / dy;
    let current_aspect = layout.map_w as f64 / layout.map_h.max(1) as f64;
    if target_aspect >= current_aspect * 0.98 {
        return;
    }

    let old_map_w = layout.map_w;
    let new_map_w = ((layout.map_h as f64) * target_aspect)
        .round()
        .clamp(1.0, old_map_w as f64) as u32;
    if new_map_w >= old_map_w {
        return;
    }

    let old_cbar_x = layout.cbar_x;
    let cbar_gap = if has_cbar && matches!(colorbar_orientation, ColorbarOrientation::VerticalRight)
    {
        old_cbar_x.saturating_sub(layout.map_x.saturating_add(old_map_w))
    } else {
        0
    };
    let right_span =
        if has_cbar && matches!(colorbar_orientation, ColorbarOrientation::VerticalRight) {
            total_w.saturating_sub(old_cbar_x)
        } else {
            0
        };
    let group_w = new_map_w
        .saturating_add(cbar_gap)
        .saturating_add(right_span)
        .min(total_w);
    let centered_x = total_w.saturating_sub(group_w) / 2;

    layout.map_x = centered_x.max(1);
    layout.map_w = new_map_w.max(1);
    if has_cbar && matches!(colorbar_orientation, ColorbarOrientation::VerticalRight) {
        layout.cbar_x = layout
            .map_x
            .saturating_add(layout.map_w)
            .saturating_add(cbar_gap)
            .min(total_w.saturating_sub(1));
    }
}

fn reserve_domain_frame_legend_space(
    layout: &mut Layout,
    has_cbar: bool,
    has_domain_frame: bool,
    colorbar_orientation: ColorbarOrientation,
) {
    if !has_cbar
        || !has_domain_frame
        || matches!(colorbar_orientation, ColorbarOrientation::VerticalRight)
    {
        return;
    }

    let label_top = layout.cbar_y.saturating_sub(layout.label_gap);
    let required_gap = 6u32.saturating_mul(layout.text_scale.max(1));
    let max_map_bottom = label_top.saturating_sub(required_gap);
    let current_map_bottom = layout.map_y.saturating_add(layout.map_h).saturating_sub(1);
    if current_map_bottom <= max_map_bottom {
        return;
    }

    let shrink_by = current_map_bottom.saturating_sub(max_map_bottom);
    layout.map_h = layout.map_h.saturating_sub(shrink_by).max(1);
}

fn resolve_chrome_scale(total_w: u32, total_h: u32, chrome_scale: ChromeScale) -> f32 {
    match chrome_scale {
        ChromeScale::Fixed(value) => value.clamp(0.5, 4.0),
        ChromeScale::Auto {
            base_width,
            base_height,
            min,
            max,
        } => {
            let base_area = (base_width.max(1) as f64) * (base_height.max(1) as f64);
            let area = (total_w.max(1) as f64) * (total_h.max(1) as f64);
            ((area / base_area).sqrt() as f32).clamp(min, max)
        }
    }
}

fn scale_u32(value: u32, scale: f32) -> u32 {
    ((value as f32) * scale).round().max(1.0) as u32
}

fn scaled_layout_metrics(
    metrics: crate::presentation::LayoutMetrics,
    scale: f32,
) -> crate::presentation::LayoutMetrics {
    crate::presentation::LayoutMetrics {
        margin_x: scale_u32(metrics.margin_x, scale),
        title_h: scale_u32(metrics.title_h, scale),
        footer_h: scale_u32(metrics.footer_h, scale),
        colorbar_h: scale_u32(metrics.colorbar_h, scale),
        colorbar_gap: scale_u32(metrics.colorbar_gap, scale),
        colorbar_margin_x: scale_u32(metrics.colorbar_margin_x, scale),
    }
}

fn text_scale_from_chrome(chrome_scale: f32) -> u32 {
    ((chrome_scale * 3.0).ceil() as u32)
        .saturating_add(1)
        .clamp(3, 12)
}

pub fn map_frame_aspect_ratio(total_w: u32, total_h: u32, has_cbar: bool, has_title: bool) -> f64 {
    map_frame_aspect_ratio_for_mode(
        ProductVisualMode::FilledMeteorology,
        total_w,
        total_h,
        has_cbar,
        has_title,
    )
}

pub fn map_frame_aspect_ratio_for_mode(
    mode: ProductVisualMode,
    total_w: u32,
    total_h: u32,
    has_cbar: bool,
    has_title: bool,
) -> f64 {
    map_frame_aspect_ratio_for_mode_with_chrome_scale(
        mode,
        total_w,
        total_h,
        has_cbar,
        has_title,
        ChromeScale::default(),
    )
}

pub fn map_frame_aspect_ratio_for_mode_with_chrome_scale(
    mode: ProductVisualMode,
    total_w: u32,
    total_h: u32,
    has_cbar: bool,
    has_title: bool,
    chrome_scale: ChromeScale,
) -> f64 {
    // A planned canvas has one map shape whatever lane asks, so every lane
    // frames its extent to the rectangle the map is drawn in.
    if let Some(plan) = canvas_plan_for(total_w, total_h) {
        return plan.map_aspect;
    }
    let layout = compute_layout(
        total_w,
        total_h,
        has_cbar,
        has_title,
        RenderPresentation::for_mode_from_env(mode),
        chrome_scale,
    );
    layout.map_w as f64 / (layout.map_h.max(1) as f64)
}

pub fn map_frame_aspect_ratio_for_mode_with_domain_frame_and_chrome_scale(
    mode: ProductVisualMode,
    total_w: u32,
    total_h: u32,
    has_cbar: bool,
    has_title: bool,
    has_domain_frame: bool,
    chrome_scale: ChromeScale,
) -> f64 {
    let layout = compute_effective_layout(
        total_w,
        total_h,
        has_cbar,
        has_title,
        RenderPresentation::for_mode_from_env(mode),
        chrome_scale,
        has_domain_frame,
        canvas_plan_for(total_w, total_h),
    );
    layout.map_w as f64 / (layout.map_h.max(1) as f64)
}

pub(crate) fn pick_ticks(levels: &[f64], step: Option<f64>) -> Vec<f64> {
    if levels.is_empty() {
        return vec![];
    }
    let lo = levels[0];
    let hi = levels[levels.len() - 1];

    if let Some(s) = step {
        let mut ticks = Vec::new();
        let mut v = lo;
        while v <= hi + s * 0.01 {
            ticks.push(v);
            v += s;
        }
        return ticks;
    }

    let range = hi - lo;
    if range <= 0.0 {
        return vec![lo];
    }
    let raw_step = range / 10.0;
    let mag = 10.0_f64.powf(raw_step.log10().floor());
    let nice = if raw_step / mag < 1.5 {
        mag
    } else if raw_step / mag < 3.5 {
        2.0 * mag
    } else if raw_step / mag < 7.5 {
        5.0 * mag
    } else {
        10.0 * mag
    };

    let mut ticks = Vec::new();
    let start = (lo / nice).ceil() * nice;
    let mut v = start;
    while v <= hi + nice * 0.01 {
        ticks.push(v);
        v += nice;
    }
    ticks
}

/// The values the colorbar labels: the category codes at band centres for a
/// category colormap, otherwise [`pick_ticks`] over the legend levels.
pub(crate) fn legend_ticks(cmap: &LeveledColormap, step: Option<f64>) -> Vec<f64> {
    if cmap.equal_bands {
        // A threshold bar labels its boundaries: a stepped tick between two
        // boundaries would sit inside a band at a place that means nothing.
        return cmap.legend_levels_for_display().to_vec();
    }
    cmap.category_codes()
        .unwrap_or_else(|| pick_ticks(cmap.legend_levels_for_display(), step))
}

/// The values the colour bar is labelled at and their words: the map's own names where it carries them
/// ([`crate::MapRenderRequest::cbar_names`]), otherwise [`legend_ticks`] as numbers.
pub(crate) fn legend_labels(
    cmap: &LeveledColormap,
    step: Option<f64>,
    names: &[(f64, String)],
) -> (Vec<f64>, Vec<String>) {
    if !names.is_empty() {
        return names.iter().cloned().unzip();
    }
    let ticks = legend_ticks(cmap, step);
    let labels = text::format_tick_labels(&ticks);
    (ticks, labels)
}

/// A tick's place on the colour bar (0..1): linear in value, as the bar has
/// always placed ticks, except on an equal-band threshold bar, where it is
/// the boundary's own place ([`LeveledColormap::legend_fraction`]).
pub(crate) fn legend_tick_position(cmap: &LeveledColormap, tick: f64, lo: f64, range: f64) -> f64 {
    if cmap.equal_bands {
        if let Some(frac) = cmap.legend_fraction(tick) {
            return frac;
        }
    }
    (tick - lo) / range
}

pub(crate) fn colorbar_levels_for_ticks(cmap: &LeveledColormap) -> &[f64] {
    cmap.legend_levels_for_display()
}

fn measure_text_width(text: &str, scale: u32, bold: bool) -> u32 {
    if bold {
        text::text_width_bold(text, scale)
    } else {
        text::text_width(text, scale)
    }
}

fn measure_text_width_with_factor(text: &str, scale: u32, size_factor: f32, bold: bool) -> u32 {
    if bold {
        text::text_width_bold_with_factor(text, scale, size_factor)
    } else {
        text::text_width_with_factor(text, scale, size_factor)
    }
}

fn centered_text_left(text: &str, center_x: u32, scale: u32, bold: bool) -> i32 {
    let width = measure_text_width(text, scale, bold) as i32;
    center_x as i32 - width / 2
}

/// `ellipsize_text_to_width`, plus whether anything was actually dropped.
///
/// The plain form returns a bare `String`, so a caller cannot tell a
/// subtitle that fitted from one that lost its tail -- which is how the
/// provenance line came to be cut at "| WRF..." on ordinary domains with
/// nothing anywhere saying so (B-13).
fn fit_text_to_width(text: &str, max_width: u32, scale: u32, bold: bool) -> (String, bool) {
    let fitted = ellipsize_text_to_width(text, max_width, scale, bold);
    let truncated = fitted != text;
    (fitted, truncated)
}

/// Say once, per distinct text, that a subtitle lost its tail.
///
/// Deduplicated because a batch render draws the same provenance line on
/// every product in the catalog, and 150 copies of one warning is a way
/// of not being read.  Silence was the actual defect: the plot claims to
/// carry its provenance and the cut is invisible in the image.
///
/// The say-once bookkeeping lives in [`crate::advisory`] rather than here,
/// because under a batch render's worker pool the copy that survives must
/// be chosen by catalog position, not by which thread arrived first.
fn warn_subtitle_truncated(slot: &str, full: &str, fitted: &str) {
    crate::advisory::advise_once(
        crate::advisory::subtitle_truncated_key(slot, full),
        format!(
            "warning: the {slot} subtitle does not fit the plot width and was \
             drawn as {fitted:?}; the full text is {full:?} -- widen the image \
             (--size WxH) to keep the whole provenance line"
        ),
    );
}

/// Width for the left half of the subtitle row, given what the right
/// half actually needs.
///
/// This used to be `subtitle_available / 2` whenever a right subtitle
/// existed at all.  The right subtitle is the source label -- "source:
/// ArWen", about a seventh of the row -- so a fixed half-and-half split
/// spent 50% of the width on it and ellipsized the provenance to fit the
/// other 50%, while a third of the row stayed empty.  Measure the right
/// text, give it what it needs, and the left keeps the rest.
fn subtitle_left_width(
    available: u32,
    right: Option<&str>,
    scale: u32,
    gap: u32,
) -> u32 {
    let Some(right) = right.map(str::trim).filter(|text| !text.is_empty()) else {
        return available;
    };
    let needed = measure_text_width(right, scale, false).saturating_add(gap);
    // Never give the right MORE than the old even split: a pathologically
    // long source label must not squeeze the provenance below what it
    // used to get.
    let reserved = needed.min(available / 2);
    available.saturating_sub(reserved).max(1)
}

fn ellipsize_text_to_width(text: &str, max_width: u32, scale: u32, bold: bool) -> String {
    ellipsize_text_to_width_with_factor(text, max_width, scale, 1.0, bold)
}

fn fit_chrome_title_metadata(
    title: Option<&str>,
    metadata: Option<&str>,
    row_width: u32,
    _row_gap: u32,
    scale: u32,
) -> (Option<String>, Option<String>) {
    let row_width = row_width.max(1);
    let fitted_title = title.map(|text| ellipsize_text_to_width(text, row_width, scale, true));
    let fitted_metadata =
        metadata.map(|text| ellipsize_text_to_width(text, row_width, scale, false));
    (fitted_title, fitted_metadata)
}

fn ellipsize_text_to_width_with_factor(
    text: &str,
    max_width: u32,
    scale: u32,
    size_factor: f32,
    bold: bool,
) -> String {
    if measure_text_width_with_factor(text, scale, size_factor, bold) <= max_width {
        return text.to_string();
    }

    let ellipsis = "...";
    let ellipsis_w = measure_text_width_with_factor(ellipsis, scale, size_factor, bold);
    if ellipsis_w >= max_width {
        return ellipsis.to_string();
    }

    let mut kept = String::new();
    for ch in text.chars() {
        let mut candidate = kept.clone();
        candidate.push(ch);
        candidate.push_str(ellipsis);
        if measure_text_width_with_factor(&candidate, scale, size_factor, bold) > max_width {
            break;
        }
        kept.push(ch);
    }

    if kept.is_empty() {
        ellipsis.to_string()
    } else {
        format!("{kept}{ellipsis}")
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn filter_tick_labels_to_fit(
    ticks: &[f64],
    lo: f64,
    range: f64,
    cbar_x: u32,
    cbar_w: u32,
    label_left_bound: u32,
    label_right_bound: u32,
    img_w: u32,
    text_scale: u32,
) -> Vec<(f64, i32, String)> {
    let fracs: Vec<f64> = ticks.iter().map(|tick| (tick - lo) / range).collect();
    filter_tick_labels_at(
        ticks, &text::format_tick_labels(ticks), &fracs, cbar_x, cbar_w, label_left_bound, label_right_bound, img_w, text_scale,
    )
}

/// [`filter_tick_labels_to_fit`] with each tick's place on the bar given
/// (`fracs`, 0..1), so an equal-band threshold bar places its labels where
/// its boundaries are drawn.
fn filter_tick_labels_at(
    ticks: &[f64],
    texts: &[String],
    fracs: &[f64],
    cbar_x: u32,
    cbar_w: u32,
    label_left_bound: u32,
    label_right_bound: u32,
    img_w: u32,
    text_scale: u32,
) -> Vec<(f64, i32, String)> {
    let min_gap_px = (6 * text_scale.max(1)) as i32;
    let min_x = label_left_bound.min(img_w.saturating_sub(1)) as i32;
    let max_x = label_right_bound.min(img_w) as i32;
    if max_x <= min_x {
        return Vec::new();
    }
    let mut labels = Vec::with_capacity(ticks.len());
    let mut last_right = i32::MIN / 4;

    for ((tick_val, label), frac) in ticks.iter().zip(texts.iter().cloned()).zip(fracs) {
        let px = cbar_x as f64 + frac * cbar_w as f64;
        let lw = text::text_width(&label, text_scale) as i32;
        if lw >= max_x.saturating_sub(min_x) {
            continue;
        }
        let centered_lx = (px as i32) - (lw / 2);
        let max_lx = max_x.saturating_sub(lw);
        let lx = centered_lx.clamp(min_x, max_lx.max(min_x));
        if !labels.is_empty() && lx <= last_right.saturating_add(min_gap_px) {
            continue;
        }
        last_right = lx.saturating_add(lw);
        labels.push((*tick_val, lx, label));
    }

    labels
}

#[cfg_attr(not(test), allow(dead_code))]
fn filter_vertical_tick_labels_to_fit(
    ticks: &[f64],
    lo: f64,
    range: f64,
    cbar_y: u32,
    cbar_h: u32,
    label_top_bound: u32,
    label_bottom_bound: u32,
    img_h: u32,
    text_scale: u32,
) -> Vec<(f64, i32, String)> {
    let fracs: Vec<f64> = ticks.iter().map(|tick| (tick - lo) / range).collect();
    filter_vertical_tick_labels_at(
        ticks, &text::format_tick_labels(ticks), &fracs, cbar_y, cbar_h, label_top_bound, label_bottom_bound, img_h, text_scale,
    )
}

/// [`filter_vertical_tick_labels_to_fit`] with each tick's place on the bar
/// given (`fracs`, 0 at the bottom, 1 at the top).
fn filter_vertical_tick_labels_at(
    ticks: &[f64],
    texts: &[String],
    fracs: &[f64],
    cbar_y: u32,
    cbar_h: u32,
    label_top_bound: u32,
    label_bottom_bound: u32,
    img_h: u32,
    text_scale: u32,
) -> Vec<(f64, i32, String)> {
    let line_h = text::regular_line_height(text_scale) as i32;
    let min_gap_px = (2 * text_scale.max(1)) as i32;
    let min_y = label_top_bound.min(img_h.saturating_sub(1)) as i32;
    let max_y = label_bottom_bound.min(img_h) as i32;
    if max_y <= min_y {
        return Vec::new();
    }

    let mut candidates = Vec::with_capacity(ticks.len());
    for ((tick_val, label), &frac) in ticks.iter().zip(texts.iter().cloned()).zip(fracs) {
        if !frac.is_finite() {
            continue;
        }
        let py = cbar_y as f64 + (1.0 - frac) * cbar_h as f64;
        let centered_y = (py.round() as i32) - (line_h / 2);
        let max_label_y = max_y.saturating_sub(line_h);
        let y = centered_y.clamp(min_y, max_label_y.max(min_y));
        candidates.push((*tick_val, y, label));
    }
    candidates.sort_by_key(|(_, y, _)| *y);

    let mut labels = Vec::with_capacity(candidates.len());
    let mut last_bottom = i32::MIN / 4;
    for (tick_val, y, label) in candidates {
        if !labels.is_empty() && y <= last_bottom.saturating_add(min_gap_px) {
            continue;
        }
        last_bottom = y.saturating_add(line_h);
        labels.push((tick_val, y, label));
    }

    labels
}

fn grid_to_pixel(i: f64, j: f64, nx: usize, ny: usize, layout: &Layout) -> (f64, f64) {
    let x = layout.map_x as f64
        + i / (nx.saturating_sub(1).max(1)) as f64 * (layout.map_w.saturating_sub(1)) as f64;
    let y = layout.map_y as f64
        + (1.0 - j / (ny.saturating_sub(1).max(1)) as f64)
            * (layout.map_h.saturating_sub(1)) as f64;
    (x, y)
}

fn mask_contains_local_pixel(mask: &RgbaImage, x: f64, y: f64) -> bool {
    if !x.is_finite() || !y.is_finite() {
        return false;
    }
    let px = x.round() as i32;
    let py = y.round() as i32;
    if px < 0 || py < 0 || px >= mask.width() as i32 || py >= mask.height() as i32 {
        return false;
    }
    mask.get_pixel(px as u32, py as u32).0[3] > 0
}

fn segment_intersects_mask(mask: &RgbaImage, x0: f64, y0: f64, x1: f64, y1: f64) -> bool {
    const SAMPLE_STEPS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
    SAMPLE_STEPS.iter().any(|t| {
        let x = x0 + (x1 - x0) * t;
        let y = y0 + (y1 - y0) * t;
        mask_contains_local_pixel(mask, x, y)
    })
}

fn build_alpha_clip_mask(img: &RgbaImage) -> Option<RgbaImage> {
    let mut has_transparent = false;
    let mut has_opaque = false;
    let mut mask = RgbaImage::new(img.width(), img.height());
    for py in 0..img.height() {
        for px in 0..img.width() {
            if img.get_pixel(px, py).0[3] > 0 {
                has_opaque = true;
                mask.put_pixel(px, py, Rgba::WHITE.to_image_rgba());
            } else {
                has_transparent = true;
            }
        }
    }
    (has_opaque && has_transparent).then_some(mask)
}

fn project_ring_unclipped(
    extent: &MapExtent,
    ring: &[(f64, f64)],
    layout: &Layout,
) -> Vec<(f64, f64)> {
    let dx = extent.x_max - extent.x_min;
    let dy = extent.y_max - extent.y_min;
    if dx.abs() < 1e-12 || dy.abs() < 1e-12 {
        return Vec::new();
    }
    let w = layout.map_w.saturating_sub(1) as f64;
    let h = layout.map_h.saturating_sub(1) as f64;
    ring.iter()
        .map(|&(x, y)| {
            let rx = (x - extent.x_min) / dx;
            let ry = 1.0 - (y - extent.y_min) / dy;
            (layout.map_x as f64 + rx * w, layout.map_y as f64 + ry * h)
        })
        .collect()
}

fn draw_projected_polygons(
    img: &mut RgbaImage,
    layout: &Layout,
    extent: &MapExtent,
    polygons: &[ProjectedPolygon],
    presentation: RenderPresentation,
    clip_rect: Option<(i32, i32, i32, i32)>,
) {
    for poly in polygons {
        if poly.rings.is_empty() {
            continue;
        }
        let style = presentation.polygon_style(poly.role, poly.color);
        if !style.visible {
            continue;
        }
        let rings: Vec<Vec<(f64, f64)>> = poly
            .rings
            .iter()
            .map(|ring| project_ring_unclipped(extent, ring, layout))
            .collect();
        draw::fill_polygon(img, &rings, style.color, clip_rect);
    }
}

/// Liang-Barsky: the parameters `(t0, t1)`, `0 <= t0 < t1 <= 1`, of the part
/// of the segment `a -> b` that lies inside the closed rectangle
/// `[min_x, max_x] x [min_y, max_y]`, or `None` when no stretch of it does
/// (a segment that only touches the rectangle at one point has no stretch).
fn clip_segment_to_rect(
    a: (f64, f64),
    b: (f64, f64),
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
) -> Option<(f64, f64)> {
    if ![a.0, a.1, b.0, b.1].iter().all(|value| value.is_finite()) {
        return None;
    }
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    for (p, q) in [
        (-dx, a.0 - min_x),
        (dx, max_x - a.0),
        (-dy, a.1 - min_y),
        (dy, max_y - a.1),
    ] {
        if p == 0.0 {
            // Parallel to this edge: wholly outside it or never crossing it.
            if q < 0.0 {
                return None;
            }
            continue;
        }
        let r = q / p;
        if p < 0.0 {
            if r > t1 {
                return None;
            }
            t0 = t0.max(r);
        } else {
            if r < t0 {
                return None;
            }
            t1 = t1.min(r);
        }
    }
    (t1 > t0).then_some((t0, t1))
}

/// Draws basemap linework cut at the map rectangle.
///
/// Every segment is clipped to the map rectangle before it is drawn, and the
/// stroke itself is confined to that rectangle, so no line reaches past the
/// frame into the margin. `MapExtent::to_pixel` keeps vertices up to 10 % of
/// the extent outside the map so that a line leaving the map is still drawn up
/// to the edge; before this cut, the polyline kept those vertices as they
/// were, and county lines leaving the bottom of a 12 km map were drawn in the
/// margin below the frame. The clip mask then decides, per clipped segment,
/// whether the segment is drawn at all: one that touches the mask is drawn up
/// to the rectangle, and the pass that clears outside the mask trims the rest.
fn draw_projected_lines(
    img: &mut RgbaImage,
    layout: &Layout,
    extent: &MapExtent,
    lines: &[ProjectedPolyline],
    presentation: RenderPresentation,
    clip_mask: Option<&RgbaImage>,
) {
    if layout.map_w == 0 || layout.map_h == 0 {
        return;
    }
    let local_max_x = layout.map_w.saturating_sub(1) as f64;
    let local_max_y = layout.map_h.saturating_sub(1) as f64;
    let pixel_clip = (
        layout.map_x as i32,
        layout.map_y as i32,
        layout.map_x.saturating_add(layout.map_w).saturating_sub(1) as i32,
        layout.map_y.saturating_add(layout.map_h).saturating_sub(1) as i32,
    );
    let to_canvas = |(x, y): (f64, f64)| (layout.map_x as f64 + x, layout.map_y as f64 + y);
    let along = |a: (f64, f64), b: (f64, f64), t: f64| {
        // The unclipped ends stay bit-identical to the projected vertex.
        if t <= 0.0 {
            a
        } else if t >= 1.0 {
            b
        } else {
            (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
        }
    };
    // Collect all projected+clipped polylines first so we can either
    // dispatch them all as one GPU batch (single canvas round-trip) or
    // fall back to per-polyline CPU drawing.
    let mut chunks: Vec<(Vec<(f64, f64)>, crate::color::Rgba, u32)> = Vec::new();
    let push_chunk =
        |current: &mut Vec<(f64, f64)>,
         color: crate::color::Rgba,
         width: u32,
         chunks: &mut Vec<(Vec<(f64, f64)>, crate::color::Rgba, u32)>| {
            if current.len() >= 2 {
                chunks.push((std::mem::take(current), color, width));
            } else {
                current.clear();
            }
        };
    for line in lines {
        let style = presentation.linework_style(line.role, line.color, line.width);
        if !style.visible {
            continue;
        }
        let mut current: Vec<(f64, f64)> = Vec::with_capacity(line.points.len());
        let mut previous_local: Option<(f64, f64)> = None;
        for &(x, y) in &line.points {
            let Some(point) = extent.to_pixel(x, y, layout.map_w, layout.map_h) else {
                push_chunk(&mut current, style.color, style.width, &mut chunks);
                previous_local = None;
                continue;
            };
            if let Some(previous) = previous_local {
                let clipped =
                    clip_segment_to_rect(previous, point, 0.0, local_max_x, 0.0, local_max_y);
                match clipped {
                    Some((t0, t1)) => {
                        let start = along(previous, point, t0);
                        let end = along(previous, point, t1);
                        let visible = clip_mask.is_none_or(|mask| {
                            segment_intersects_mask(mask, start.0, start.1, end.0, end.1)
                        });
                        if visible {
                            // A segment that enters the rectangle starts a new
                            // piece at the edge; one that leaves it ends its
                            // piece at the edge.
                            if t0 > 0.0 || current.is_empty() {
                                push_chunk(&mut current, style.color, style.width, &mut chunks);
                                current.push(to_canvas(start));
                            }
                            current.push(to_canvas(end));
                            if t1 < 1.0 {
                                push_chunk(&mut current, style.color, style.width, &mut chunks);
                            }
                        } else {
                            push_chunk(&mut current, style.color, style.width, &mut chunks);
                        }
                    }
                    None => push_chunk(&mut current, style.color, style.width, &mut chunks),
                }
            }
            previous_local = Some(point);
        }
        push_chunk(&mut current, style.color, style.width, &mut chunks);
    }

    // NOTE: GPU linework swap was tried (cuda_draw_linework) but caused a
    // 100x regression because the per-polyline-launch ordering preservation
    // serializes sync overhead per polyline. Re-enable only when the canvas
    // can stay GPU-resident across multiple draw passes — see the
    // canvas-resident pipeline plan.
    for (points, color, width) in chunks {
        draw::draw_polyline_aa_clipped(img, &points, color, width, pixel_clip);
    }
}

fn draw_projected_points(
    img: &mut RgbaImage,
    layout: &Layout,
    extent: &MapExtent,
    points: &[ProjectedPointOverlay],
    clip_mask: Option<&RgbaImage>,
) {
    for point in points {
        let Some((px, py)) = extent.to_pixel(point.x, point.y, layout.map_w, layout.map_h) else {
            continue;
        };
        if let Some(mask) = clip_mask {
            if !mask_contains_local_pixel(mask, px, py) {
                continue;
            }
        }

        let x = layout.map_x as f64 + px.clamp(0.0, layout.map_w.saturating_sub(1) as f64);
        let y = layout.map_y as f64 + py.clamp(0.0, layout.map_h.saturating_sub(1) as f64);
        let radius = point.radius_px.max(1) as f64;
        let width = point.width_px.max(1);
        match point.shape {
            ProjectedMarkerShape::Circle => {
                if let Some(fill) = point.fill {
                    draw::draw_circle_fill_aa(img, x, y, radius, fill);
                }
                draw::draw_circle_stroke_aa(img, x, y, radius, point.color, width);
            }
            ProjectedMarkerShape::Plus => {
                draw::draw_plus_marker_aa(img, x, y, radius, point.color, width);
            }
            ProjectedMarkerShape::Cross => {
                draw::draw_cross_marker_aa(img, x, y, radius, point.color, width);
            }
            shape => {
                let corners = draw::marker_corners(shape, x, y, radius);
                draw::draw_polygon_marker_aa(img, &corners, point.color, width, point.fill);
            }
        }
    }
}

fn label_bounds(layout: &Layout, clip_rect: Option<LocalRect>) -> (i32, i32, i32, i32) {
    if let Some(rect) = clip_rect {
        (
            (layout.map_x + rect.min_x) as i32,
            (layout.map_x + rect.max_x) as i32,
            (layout.map_y + rect.min_y) as i32,
            (layout.map_y + rect.max_y) as i32,
        )
    } else {
        let max_x = layout.map_x.saturating_add(layout.map_w).saturating_sub(1) as i32;
        let max_y = layout.map_y.saturating_add(layout.map_h).saturating_sub(1) as i32;
        (layout.map_x as i32, max_x, layout.map_y as i32, max_y)
    }
}

fn label_line_height_with_factor(scale: u32, size_factor: f32, bold: bool) -> u32 {
    if bold {
        text::bold_line_height_with_factor(scale, size_factor)
    } else {
        text::regular_line_height_with_factor(scale, size_factor)
    }
}

fn draw_styled_text(
    img: &mut RgbaImage,
    text_value: &str,
    x: i32,
    y: i32,
    color: Rgba,
    scale: u32,
    size_factor: f32,
    bold: bool,
) {
    if bold {
        text::draw_text_bold_with_factor(img, text_value, x, y, color, scale, size_factor);
    } else {
        text::draw_text_with_factor(img, text_value, x, y, color, scale, size_factor);
    }
}

fn label_top_left(
    placement: ProjectedLabelPlacement,
    anchor_x: i32,
    anchor_y: i32,
    label_width: u32,
    label_height: u32,
) -> (i32, i32) {
    let width = label_width as i32;
    let height = label_height as i32;
    match placement {
        ProjectedLabelPlacement::Center => (anchor_x - width / 2, anchor_y - height / 2),
        ProjectedLabelPlacement::Left => (anchor_x - width, anchor_y - height / 2),
        ProjectedLabelPlacement::Right => (anchor_x, anchor_y - height / 2),
        ProjectedLabelPlacement::Above => (anchor_x - width / 2, anchor_y - height),
        ProjectedLabelPlacement::Below => (anchor_x - width / 2, anchor_y),
        ProjectedLabelPlacement::AboveLeft => (anchor_x - width, anchor_y - height),
        ProjectedLabelPlacement::AboveRight => (anchor_x, anchor_y - height),
        ProjectedLabelPlacement::BelowLeft => (anchor_x - width, anchor_y),
        ProjectedLabelPlacement::BelowRight => (anchor_x, anchor_y),
    }
}

/// Where a digit centred on a number's decimal point starts, from the label's left edge.
///
/// A halo follows the ink, so it leaves a hole above a decimal point: the contour under the label showed through it
/// and 142.5 read as 142:5.  The halo of a digit standing on the point closes the hole.  None for other text.
fn digit_over_the_point(text_value: &str, scale: u32, size_factor: f32, bold: bool) -> Option<i32> {
    text_value.parse::<f64>().ok()?;
    let point = text_value.find('.')?;
    let width = |value: &str| {
        if bold {
            text::text_width_bold_with_factor(value, scale, size_factor) as i32
        } else {
            text::text_width_with_factor(value, scale, size_factor) as i32
        }
    };
    Some((width(&text_value[..point]) + width(&text_value[..=point]) - width("1")) / 2)
}

fn draw_text_halo(
    img: &mut RgbaImage,
    text_value: &str,
    x: i32,
    y: i32,
    label_color: Rgba,
    halo_color: Rgba,
    halo_width_px: u32,
    scale: u32,
    size_factor: f32,
    bold: bool,
) {
    let halo_width_px = halo_width_px as i32;
    if halo_color.a > 0 && halo_width_px > 0 {
        if let Some(digit_x) = digit_over_the_point(text_value, scale, size_factor, bold) {
            for dy in -halo_width_px..=halo_width_px {
                for dx in -halo_width_px..=halo_width_px {
                    draw_styled_text(img, "1", x + digit_x + dx, y + dy, halo_color, scale, size_factor, bold);
                }
            }
        }
        for dy in -halo_width_px..=halo_width_px {
            for dx in -halo_width_px..=halo_width_px {
                if dx == 0 && dy == 0 {
                    continue;
                }
                if dx.abs().max(dy.abs()) > halo_width_px {
                    continue;
                }
                draw_styled_text(
                    img,
                    text_value,
                    x + dx,
                    y + dy,
                    halo_color,
                    scale,
                    size_factor,
                    bold,
                );
            }
        }
    }
    draw_styled_text(img, text_value, x, y, label_color, scale, size_factor, bold);
}

#[derive(Debug, Clone, Copy)]
struct PlaceLabelRenderAdjustments {
    text_size_factor: f32,
    text_alpha_factor: f32,
    halo_alpha_factor: f32,
    marker_scale_factor: f32,
    marker_alpha_factor: f32,
    outline_width_factor: f32,
    halo_width_factor: f32,
    offset_factor: f32,
}

fn place_label_render_adjustments(
    priority: ProjectedPlaceLabelPriority,
) -> PlaceLabelRenderAdjustments {
    match priority {
        ProjectedPlaceLabelPriority::Primary => PlaceLabelRenderAdjustments {
            text_size_factor: 1.0,
            text_alpha_factor: 1.0,
            halo_alpha_factor: 1.0,
            marker_scale_factor: 1.0,
            marker_alpha_factor: 1.0,
            outline_width_factor: 1.0,
            halo_width_factor: 1.0,
            offset_factor: 1.0,
        },
        ProjectedPlaceLabelPriority::Auxiliary => PlaceLabelRenderAdjustments {
            text_size_factor: 0.90,
            text_alpha_factor: 0.84,
            halo_alpha_factor: 0.78,
            marker_scale_factor: 0.82,
            marker_alpha_factor: 0.84,
            outline_width_factor: 0.75,
            halo_width_factor: 0.75,
            offset_factor: 0.92,
        },
        ProjectedPlaceLabelPriority::Micro => PlaceLabelRenderAdjustments {
            text_size_factor: 0.82,
            text_alpha_factor: 0.72,
            halo_alpha_factor: 0.62,
            marker_scale_factor: 0.68,
            marker_alpha_factor: 0.72,
            outline_width_factor: 0.50,
            halo_width_factor: 0.50,
            offset_factor: 0.85,
        },
    }
}

fn scale_alpha(color: Rgba, factor: f32) -> Rgba {
    Rgba::with_alpha(
        color.r,
        color.g,
        color.b,
        ((color.a as f32) * factor.clamp(0.0, 1.0)).round() as u8,
    )
}

fn scale_nonzero_u32(value: u32, factor: f32) -> u32 {
    if value == 0 {
        0
    } else {
        ((value as f32) * factor).round().max(1.0) as u32
    }
}

fn scale_i32(value: i32, factor: f32) -> i32 {
    ((value as f32) * factor).round() as i32
}

fn draw_projected_place_labels(
    img: &mut RgbaImage,
    layout: &Layout,
    extent: &MapExtent,
    place_labels: &[ProjectedPlaceLabelOverlay],
    clip_mask: Option<&RgbaImage>,
    clip_rect: Option<LocalRect>,
) {
    let (min_x, max_x, min_y, max_y) = label_bounds(layout, clip_rect);
    let available_width = max_x.saturating_sub(min_x).saturating_add(1) as u32;
    let available_height = max_y.saturating_sub(min_y).saturating_add(1) as u32;

    for place_label in place_labels {
        let adjustments = place_label_render_adjustments(place_label.priority);
        let Some((px, py)) =
            extent.to_pixel(place_label.x, place_label.y, layout.map_w, layout.map_h)
        else {
            continue;
        };

        if let Some(mask) = clip_mask {
            if !mask_contains_local_pixel(mask, px, py) {
                continue;
            }
        }
        // A place past the map's edge is not on the map.  The selection
        // works from the frame's lat/lon box, which a Lambert grid's corners
        // overhang, and clamping such a place onto the frame line drew a
        // city marker on the border, as if the city were there.
        if !(px >= 0.0 && py >= 0.0 && px < layout.map_w as f64 && py < layout.map_h as f64) {
            continue;
        }

        let marker_x = layout.map_x as f64 + px.clamp(0.0, layout.map_w.saturating_sub(1) as f64);
        let marker_y = layout.map_y as f64 + py.clamp(0.0, layout.map_h.saturating_sub(1) as f64);
        let marker_radius = scale_nonzero_u32(
            place_label.style.marker_radius_px,
            adjustments.marker_scale_factor,
        );
        let marker_outline_width = scale_nonzero_u32(
            place_label.style.marker_outline_width,
            adjustments.outline_width_factor,
        );
        if marker_radius > 0 {
            draw::draw_circle_fill_aa(
                img,
                marker_x,
                marker_y,
                marker_radius as f64,
                scale_alpha(
                    place_label.style.marker_fill,
                    adjustments.marker_alpha_factor,
                ),
            );
            let marker_outline = scale_alpha(
                place_label.style.marker_outline,
                adjustments.marker_alpha_factor,
            );
            if marker_outline_width > 0 && marker_outline.a > 0 {
                draw::draw_circle_stroke_aa(
                    img,
                    marker_x,
                    marker_y,
                    marker_radius as f64,
                    marker_outline,
                    marker_outline_width,
                );
            }
        }

        let Some(label) = place_label
            .label
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        else {
            continue;
        };

        let bold = place_label.style.label_bold;
        // A user's label size multiplies the priority's own size factor
        // (1000 permille leaves it untouched).
        let text_size_factor = if place_label.style.label_size_permille == 1000 {
            adjustments.text_size_factor
        } else {
            adjustments.text_size_factor * f32::from(place_label.style.label_size_permille) / 1000.0
        };
        let scale = place_label.style.label_scale.max(1);
        let fitted_label = ellipsize_text_to_width_with_factor(
            label,
            available_width.max(1),
            scale,
            text_size_factor,
            bold,
        );
        let label_width = measure_text_width_with_factor(
            &fitted_label,
            scale,
            text_size_factor,
            bold,
        );
        let label_height = label_line_height_with_factor(scale, text_size_factor, bold);
        if label_width == 0 || label_height == 0 || label_height > available_height {
            continue;
        }

        let anchor_x = marker_x.round() as i32
            + scale_i32(
                place_label.style.label_offset_x_px,
                adjustments.offset_factor,
            );
        let anchor_y = marker_y.round() as i32
            + scale_i32(
                place_label.style.label_offset_y_px,
                adjustments.offset_factor,
            );
        let (mut text_x, mut text_y) = label_top_left(
            place_label.style.label_placement,
            anchor_x,
            anchor_y,
            label_width,
            label_height,
        );
        let max_label_x = max_x.saturating_sub(label_width as i32).saturating_add(1);
        let max_label_y = max_y.saturating_sub(label_height as i32).saturating_add(1);
        text_x = text_x.clamp(min_x, max_label_x.max(min_x));
        text_y = text_y.clamp(min_y, max_label_y.max(min_y));

        draw_text_halo(
            img,
            &fitted_label,
            text_x,
            text_y,
            scale_alpha(place_label.style.label_color, adjustments.text_alpha_factor),
            scale_alpha(place_label.style.label_halo, adjustments.halo_alpha_factor),
            scale_nonzero_u32(
                place_label.style.label_halo_width_px,
                adjustments.halo_width_factor,
            ),
            scale,
            text_size_factor,
            bold,
        );
    }
}

fn projected_grid_to_pixels(
    grid: &ProjectedGrid,
    extent: &MapExtent,
    layout: &Layout,
) -> Vec<Option<(f32, f32)>> {
    grid.x
        .iter()
        .zip(grid.y.iter())
        .map(|(&x, &y)| {
            extent
                .to_pixel(x, y, layout.map_w, layout.map_h)
                .filter(|(px, py)| px.is_finite() && py.is_finite())
                .map(|(px, py)| (px as f32, py as f32))
        })
        .collect()
}

fn projected_grid_to_pixels_cached(
    grid: &ProjectedGrid,
    extent: &MapExtent,
    layout: &Layout,
) -> Arc<[Option<(f32, f32)>]> {
    if let Some(pixels) = PROJECTED_PIXEL_CACHE.with(|slot| {
        slot.borrow().as_ref().filter(|cached| cached.matches(grid, extent, layout))
            .map(|cached| Arc::clone(&cached.pixels))
    }) {
        return pixels;
    }
    let pixels: Arc<[Option<(f32, f32)>]> =
        projected_grid_to_pixels(grid, extent, layout).into();
    PROJECTED_PIXEL_CACHE.with(|slot| {
        slot.replace(Some(CachedProjectedPixels::new(
            grid, extent, layout, Arc::clone(&pixels),
        )));
    });
    #[cfg(test)]
    PROJECTED_PIXEL_CACHE_MISSES.with(|count| count.set(count.get() + 1));
    pixels
}

fn hash_rgba(hasher: &mut impl Hasher, color: Rgba) {
    color.r.hash(hasher);
    color.g.hash(hasher);
    color.b.hash(hasher);
    color.a.hash(hasher);
}

fn hash_extent(hasher: &mut impl Hasher, extent: &MapExtent) {
    extent.x_min.to_bits().hash(hasher);
    extent.x_max.to_bits().hash(hasher);
    extent.y_min.to_bits().hash(hasher);
    extent.y_max.to_bits().hash(hasher);
}

fn hash_projected_polygons(hasher: &mut impl Hasher, polygons: &[ProjectedPolygon]) {
    polygons.len().hash(hasher);
    for polygon in polygons {
        hash_rgba(hasher, polygon.color);
        std::mem::discriminant(&polygon.role).hash(hasher);
        polygon.rings.len().hash(hasher);
        for ring in &polygon.rings {
            ring.len().hash(hasher);
            for &(x, y) in ring {
                x.to_bits().hash(hasher);
                y.to_bits().hash(hasher);
            }
        }
    }
}

fn static_base_cache_key(
    opts: &RenderOpts,
    layout: &Layout,
    extent: Option<&MapExtent>,
    domain_frame_rect: Option<LocalRect>,
    canvas_background: Rgba,
    map_background: Rgba,
    draw_static_polygons: bool,
) -> u64 {
    let mut hasher = DefaultHasher::new();
    opts.width.hash(&mut hasher);
    opts.height.hash(&mut hasher);
    std::mem::discriminant(&opts.presentation.mode).hash(&mut hasher);
    std::mem::discriminant(&opts.presentation.plot_style).hash(&mut hasher);
    layout.map_x.hash(&mut hasher);
    layout.map_y.hash(&mut hasher);
    layout.map_w.hash(&mut hasher);
    layout.map_h.hash(&mut hasher);
    hash_rgba(&mut hasher, canvas_background);
    hash_rgba(&mut hasher, map_background);
    draw_static_polygons.hash(&mut hasher);
    opts.domain_frame.is_some().hash(&mut hasher);
    if let Some(frame) = opts.domain_frame {
        frame.clear_outside.hash(&mut hasher);
    }
    domain_frame_rect
        .map(|rect| (rect.min_x, rect.max_x, rect.min_y, rect.max_y).hash(&mut hasher));
    if let Some(extent) = extent {
        hash_extent(&mut hasher, extent);
    } else {
        0u8.hash(&mut hasher);
    }
    hash_projected_polygons(&mut hasher, &opts.projected_polygons);
    hasher.finish()
}

fn build_static_base_image(
    opts: &RenderOpts,
    layout: &Layout,
    extent: Option<&MapExtent>,
    domain_frame_rect: Option<LocalRect>,
    canvas_background: Rgba,
    map_background: Rgba,
    polygon_clip_rect: (i32, i32, i32, i32),
    draw_static_polygons: bool,
) -> (RgbaImage, u128, u128) {
    let background_start = Instant::now();
    let mut img = RgbaImage::from_pixel(opts.width, opts.height, canvas_background.to_image_rgba());
    if matches!(opts.domain_frame, Some(frame) if frame.clear_outside)
        && domain_frame_rect.is_some()
    {
        let rect = domain_frame_rect.expect("checked is_some above");
        for py in rect.min_y..=rect.max_y.min(layout.map_h.saturating_sub(1)) {
            for px in rect.min_x..=rect.max_x.min(layout.map_w.saturating_sub(1)) {
                img.put_pixel(
                    layout.map_x + px,
                    layout.map_y + py,
                    map_background.to_image_rgba(),
                );
            }
        }
    } else {
        let map_right = layout.map_x.saturating_add(layout.map_w).min(img.width());
        let map_bottom = layout.map_y.saturating_add(layout.map_h).min(img.height());
        for py in layout.map_y..map_bottom {
            for px in layout.map_x..map_right {
                img.put_pixel(px, py, map_background.to_image_rgba());
            }
        }
    }
    let background_ms = background_start.elapsed().as_millis();

    let polygon_start = Instant::now();
    if draw_static_polygons {
        if let Some(extent) = extent {
            draw_projected_polygons(
                &mut img,
                layout,
                extent,
                &opts.projected_polygons,
                opts.presentation,
                Some(polygon_clip_rect),
            );
        }
    }
    let polygon_fill_ms = polygon_start.elapsed().as_millis();
    (img, background_ms, polygon_fill_ms)
}

fn cached_static_base_image(
    opts: &RenderOpts,
    layout: &Layout,
    extent: Option<&MapExtent>,
    domain_frame_rect: Option<LocalRect>,
    canvas_background: Rgba,
    map_background: Rgba,
    polygon_clip_rect: (i32, i32, i32, i32),
    draw_static_polygons: bool,
) -> (RgbaImage, u128, u128) {
    let static_base_key = static_base_cache_key(
        opts,
        layout,
        extent,
        domain_frame_rect,
        canvas_background,
        map_background,
        draw_static_polygons,
    );
    if let Some(image) = STATIC_BASE_CACHE.with(|slot| {
        slot.borrow().as_ref().filter(|cached| cached.key == static_base_key)
            .map(|cached| cached.image.clone())
    }) {
        return (image, 0, 0);
    }
    // Keep TLS borrows out of drawing, which may yield to another product.
    let (image, background_ms, polygon_fill_ms) = build_static_base_image(
        opts, layout, extent, domain_frame_rect, canvas_background,
        map_background, polygon_clip_rect, draw_static_polygons,
    );
    STATIC_BASE_CACHE.with(|slot| {
        slot.replace(Some(CachedStaticBase {
            key: static_base_key,
            image: image.clone(),
        }));
    });
    (image, background_ms, polygon_fill_ms)
}

fn field_and_colormap_are_opaque(data: &[f64], opts: &RenderOpts) -> bool {
    if opts.cmap.mask_below.is_some() || opts.cmap.colors.is_empty() || opts.cmap.levels.len() < 2 {
        return false;
    }
    let opaque_color = |color: Rgba| color.a == 255;
    if !opts.cmap.colors.iter().copied().all(opaque_color) {
        return false;
    }
    if !opts.cmap.under_color.is_some_and(opaque_color) {
        return false;
    }
    if !opts.cmap.over_color.is_some_and(opaque_color) {
        return false;
    }
    data.iter().all(|value| value.is_finite())
}

fn draw_static_polygons_for_render(data: &[f64], opts: &RenderOpts) -> bool {
    !field_and_colormap_are_opaque(data, opts)
}

fn draw_projected_grid_boundary(
    img: &mut RgbaImage,
    layout: &Layout,
    grid: &ProjectedGrid,
    pixel_points: &[Option<(f32, f32)>],
    color: Rgba,
    width: u32,
) -> bool {
    if grid.nx < 2 || grid.ny < 2 || pixel_points.len() != grid.nx * grid.ny {
        return false;
    }

    let idx = |j: usize, i: usize| j * grid.nx + i;
    let mut boundary = Vec::with_capacity((grid.nx + grid.ny) * 2 + 1);
    let mut visible_min_x = f64::INFINITY;
    let mut visible_max_x = f64::NEG_INFINITY;
    let mut visible_min_y = f64::INFINITY;
    let mut visible_max_y = f64::NEG_INFINITY;

    for &(px, py) in pixel_points.iter().flatten() {
        let x = layout.map_x as f64 + px as f64;
        let y = layout.map_y as f64 + py as f64;
        visible_min_x = visible_min_x.min(x);
        visible_max_x = visible_max_x.max(x);
        visible_min_y = visible_min_y.min(y);
        visible_max_y = visible_max_y.max(y);
    }

    for i in 0..grid.nx {
        let Some((px, py)) = pixel_points[idx(0, i)] else {
            return draw_visible_projected_grid_bounds(
                img,
                visible_min_x,
                visible_max_x,
                visible_min_y,
                visible_max_y,
                color,
                width,
            );
        };
        boundary.push((
            layout.map_x as f64 + px as f64,
            layout.map_y as f64 + py as f64,
        ));
    }
    for j in 1..grid.ny {
        let Some((px, py)) = pixel_points[idx(j, grid.nx - 1)] else {
            return draw_visible_projected_grid_bounds(
                img,
                visible_min_x,
                visible_max_x,
                visible_min_y,
                visible_max_y,
                color,
                width,
            );
        };
        boundary.push((
            layout.map_x as f64 + px as f64,
            layout.map_y as f64 + py as f64,
        ));
    }
    for i in (0..grid.nx.saturating_sub(1)).rev() {
        let Some((px, py)) = pixel_points[idx(grid.ny - 1, i)] else {
            return draw_visible_projected_grid_bounds(
                img,
                visible_min_x,
                visible_max_x,
                visible_min_y,
                visible_max_y,
                color,
                width,
            );
        };
        boundary.push((
            layout.map_x as f64 + px as f64,
            layout.map_y as f64 + py as f64,
        ));
    }
    for j in (1..grid.ny.saturating_sub(1)).rev() {
        let Some((px, py)) = pixel_points[idx(j, 0)] else {
            return draw_visible_projected_grid_bounds(
                img,
                visible_min_x,
                visible_max_x,
                visible_min_y,
                visible_max_y,
                color,
                width,
            );
        };
        boundary.push((
            layout.map_x as f64 + px as f64,
            layout.map_y as f64 + py as f64,
        ));
    }

    if let Some(first) = boundary.first().copied() {
        boundary.push(first);
    }

    if boundary.len() >= 2 {
        draw::draw_polyline_aa(img, &boundary, color, width);
        true
    } else {
        false
    }
}

fn draw_visible_projected_grid_bounds(
    img: &mut RgbaImage,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    color: Rgba,
    width: u32,
) -> bool {
    if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
        return false;
    }
    draw::draw_polyline_aa(
        img,
        &[
            (min_x, min_y),
            (max_x, min_y),
            (max_x, max_y),
            (min_x, max_y),
            (min_x, min_y),
        ],
        color,
        width,
    );
    true
}

fn raster_alpha_bounds(map_img: &RgbaImage) -> Option<(u32, u32, u32, u32)> {
    const OUTLINE_ALPHA_THRESHOLD: u8 = 128;
    let mut min_x: Option<u32> = None;
    let mut max_x: Option<u32> = None;
    let mut min_y: Option<u32> = None;
    let mut max_y: Option<u32> = None;

    for py in 0..map_img.height() {
        for px in 0..map_img.width() {
            if map_img.get_pixel(px, py).0[3] < OUTLINE_ALPHA_THRESHOLD {
                continue;
            }
            min_x = Some(min_x.map_or(px, |v| v.min(px)));
            max_x = Some(max_x.map_or(px, |v| v.max(px)));
            min_y = Some(min_y.map_or(py, |v| v.min(py)));
            max_y = Some(max_y.map_or(py, |v| v.max(py)));
        }
    }

    match (min_x, max_x, min_y, max_y) {
        (Some(min_x), Some(max_x), Some(min_y), Some(max_y)) => Some((min_x, max_x, min_y, max_y)),
        _ => None,
    }
}

fn inset_rect(bounds: LocalRect, inset: u32) -> Option<LocalRect> {
    let LocalRect {
        min_x,
        max_x,
        min_y,
        max_y,
    } = bounds;
    if max_x <= min_x.saturating_add(inset.saturating_mul(2))
        || max_y <= min_y.saturating_add(inset.saturating_mul(2))
    {
        return None;
    }
    Some(LocalRect {
        min_x: min_x + inset,
        max_x: max_x - inset,
        min_y: min_y + inset,
        max_y: max_y - inset,
    })
}

fn build_rect_clip_mask(map_w: u32, map_h: u32, rect: LocalRect) -> RgbaImage {
    let mut mask = RgbaImage::new(map_w, map_h);
    for py in rect.min_y..=rect.max_y.min(map_h.saturating_sub(1)) {
        for px in rect.min_x..=rect.max_x.min(map_w.saturating_sub(1)) {
            mask.put_pixel(px, py, Rgba::WHITE.to_image_rgba());
        }
    }
    mask
}

fn intersect_alpha_clip_masks(a: &RgbaImage, b: &RgbaImage) -> RgbaImage {
    let width = a.width().min(b.width());
    let height = a.height().min(b.height());
    let mut mask = RgbaImage::new(width, height);
    for py in 0..height {
        for px in 0..width {
            let alpha = a.get_pixel(px, py).0[3].min(b.get_pixel(px, py).0[3]);
            if alpha > 0 {
                mask.put_pixel(px, py, image::Rgba([255, 255, 255, alpha]));
            }
        }
    }
    mask
}

fn draw_local_rect_outline(
    img: &mut RgbaImage,
    layout: &Layout,
    rect: LocalRect,
    color: Rgba,
    width: u32,
) {
    draw::draw_polyline_aa(
        img,
        &[
            (
                layout.map_x as f64 + rect.min_x as f64,
                layout.map_y as f64 + rect.min_y as f64,
            ),
            (
                layout.map_x as f64 + rect.max_x as f64,
                layout.map_y as f64 + rect.min_y as f64,
            ),
            (
                layout.map_x as f64 + rect.max_x as f64,
                layout.map_y as f64 + rect.max_y as f64,
            ),
            (
                layout.map_x as f64 + rect.min_x as f64,
                layout.map_y as f64 + rect.max_y as f64,
            ),
            (
                layout.map_x as f64 + rect.min_x as f64,
                layout.map_y as f64 + rect.min_y as f64,
            ),
        ],
        color,
        width,
    );
}

fn covered(mask: &RgbaImage, x: u32, y: u32) -> bool {
    mask.get_pixel(x, y).0[3] > 0
}

fn row_coverage_count(mask: &RgbaImage, y: u32, x0: u32, x1: u32) -> u32 {
    (x0..=x1).filter(|&x| covered(mask, x, y)).count() as u32
}

fn col_coverage_count(mask: &RgbaImage, x: u32, y0: u32, y1: u32) -> u32 {
    (y0..=y1).filter(|&y| covered(mask, x, y)).count() as u32
}

fn inner_rect_from_coverage(mask: &RgbaImage, inset: u32) -> Option<LocalRect> {
    let (bx0, bx1, by0, by1) = raster_alpha_bounds(mask)?;
    let mut rect = LocalRect::from_bounds((bx0, bx1, by0, by1));
    const EDGE_COVERAGE_NUM: u32 = 9;
    const EDGE_COVERAGE_DEN: u32 = 10;

    for _ in 0..3 {
        let width = rect.width();
        let min_row_coverage = ((width * EDGE_COVERAGE_NUM) / EDGE_COVERAGE_DEN).max(1);
        let top = (rect.min_y..=rect.max_y)
            .find(|&y| row_coverage_count(mask, y, rect.min_x, rect.max_x) >= min_row_coverage)?;
        let bottom = (rect.min_y..=rect.max_y)
            .rev()
            .find(|&y| row_coverage_count(mask, y, rect.min_x, rect.max_x) >= min_row_coverage)?;
        rect.min_y = top;
        rect.max_y = bottom;
        if rect.min_y >= rect.max_y {
            return None;
        }

        let height = rect.height();
        let min_col_coverage = ((height * EDGE_COVERAGE_NUM) / EDGE_COVERAGE_DEN).max(1);
        let left = (rect.min_x..=rect.max_x)
            .find(|&x| col_coverage_count(mask, x, rect.min_y, rect.max_y) >= min_col_coverage)?;
        let right = (rect.min_x..=rect.max_x)
            .rev()
            .find(|&x| col_coverage_count(mask, x, rect.min_y, rect.max_y) >= min_col_coverage)?;
        rect.min_x = left;
        rect.max_x = right;
        if rect.min_x >= rect.max_x {
            return None;
        }
    }

    inset_rect(rect, inset)
}

/// Every covered pixel, trimmed by the frame inset -- the bounding box of
/// the coverage rather than a rectangle inscribed in it.
///
/// gpuwm divergence (VENDOR.md): the counterpart to
/// [`inner_rect_from_coverage`] for grids whose screen footprint is not a
/// rectangle.
fn covering_rect_from_coverage(mask: &RgbaImage, inset: u32) -> Option<LocalRect> {
    let bounds = raster_alpha_bounds(mask)?;
    inset_rect(LocalRect::from_bounds(bounds), inset)
}

/// The domain frame for a projected grid.
///
/// `inscribe_in_coverage` says whether the grid's screen footprint is an
/// axis-aligned rectangle.  When it is -- a wrfout drawn on its own map
/// projection -- the frame is the largest rectangle INSCRIBED in the
/// coverage, so the ragged antialiased rim is trimmed off the outline.
///
/// gpuwm divergence (VENDOR.md): a regular lat/lon field resampled into a
/// PRESENTATION projection (every lat/lon source at a regional window:
/// GFS, GDAS, GEFS, ICON, the AI atmospheres) has a curved footprint, and
/// on a curve the inscribed rectangle is a thin horizontal band -- the
/// three 90%-coverage erosion passes below keep shrinking because the
/// rows near the top and bottom edges really are clipped by the arcs.
/// `clear_outside` then erases everything outside that band, which is
/// most of the model domain.  Measured on a 0.25 deg 20-55N / 130-60W
/// window: 256 of 900 rows survived.  For those grids the frame is the
/// bounding box of the coverage instead, which is identical to the
/// inscribed rectangle whenever the footprint IS a rectangle, so no
/// native-projection render moves a pixel.
///
/// The same holds for any other grid whose footprint is turned or curved on
/// the map it is drawn on (a Lambert grid's own latitudes and longitudes
/// drawn in degrees, as `--cf` draws them): the inscribed rectangle stands
/// only while it holds nine tenths of the covered pixels.  A 480 x 480 grid
/// of 2.5 km lost its southern half at `--size 1200x900`, and one east of
/// its cone's centre all but a strip.
fn compute_projected_domain_frame_rect(
    frame: DomainFrame,
    grid: &ProjectedGrid,
    pixel_points: &[Option<(f32, f32)>],
    map_w: u32,
    map_h: u32,
    _overlay_padding_px: u32,
    inscribe_in_coverage: bool,
) -> Option<LocalRect> {
    let mask =
        rasterize::rasterize_projected_coverage_mask(grid.ny, grid.nx, pixel_points, map_w, map_h);
    let inscribed = if inscribe_in_coverage { inner_rect_from_coverage(&mask, frame.inset_px) } else { None };
    inscribed
        .filter(|rect| holds_the_coverage(&mask, rect))
        .or_else(|| covering_rect_from_coverage(&mask, frame.inset_px))
}

/// Whether `rect` holds at least nine tenths of the covered pixels.
fn holds_the_coverage(mask: &RgbaImage, rect: &LocalRect) -> bool {
    let (mut inside, mut all) = (0u64, 0u64);
    for (x, y, pixel) in mask.enumerate_pixels() {
        if pixel.0[3] > 0 {
            all += 1;
            inside += u64::from((rect.min_x..=rect.max_x).contains(&x) && (rect.min_y..=rect.max_y).contains(&y));
        }
    }
    inside * 10 >= all * 9
}

fn overlay_frame_padding_px(opts: &RenderOpts, layout: &Layout) -> u32 {
    let mut padding = 0u32;
    for barb in &opts.barbs {
        let width = barb.width.saturating_add(barb.halo_width.saturating_mul(2));
        padding = padding.max(barb_glyph_margin_px(barb.length_px, width).ceil() as u32);
    }
    for contour in &opts.contours {
        let line_width = contour
            .width
            .max(contour.major_width.unwrap_or(contour.width))
            .saturating_add(contour.rules.map_or(0, |rules| rules.casing_px.saturating_mul(2)));
        let label_padding = if contour.labels {
            text::regular_line_height(1).saturating_add(8)
        } else {
            0
        };
        padding = padding.max(line_width.saturating_add(label_padding));
    }
    for point in &opts.projected_points {
        padding = padding.max(
            point
                .radius_px
                .saturating_add(point.width_px)
                .saturating_add(2),
        );
    }
    for line in &opts.projected_lines {
        padding = padding.max(line.width.saturating_add(2));
    }
    for label in &opts.projected_place_labels {
        let style = &label.style;
        let marker_padding = style
            .marker_radius_px
            .saturating_add(style.marker_outline_width)
            .saturating_add(2);
        let label_width = label
            .label
            .as_deref()
            .map(|text| {
                measure_text_width_with_factor(
                    text,
                    style.label_scale.max(1),
                    f32::from(style.label_size_permille) / 1000.0,
                    style.label_bold,
                )
            })
            .unwrap_or(0);
        let label_padding = style
            .label_halo_width_px
            .saturating_mul(2)
            .saturating_add(label_width)
            .saturating_add(style.label_offset_x_px.unsigned_abs())
            .saturating_add(style.label_offset_y_px.unsigned_abs());
        padding = padding.max(marker_padding.saturating_add(label_padding));
    }

    let cap = layout.map_w.min(layout.map_h) / 3;
    padding.min(cap)
}

fn compute_domain_frame_rect(frame: DomainFrame, map_w: u32, map_h: u32) -> Option<LocalRect> {
    if map_w == 0 || map_h == 0 {
        return None;
    }
    inset_rect(
        LocalRect {
            min_x: 0,
            max_x: map_w.saturating_sub(1),
            min_y: 0,
            max_y: map_h.saturating_sub(1),
        },
        frame.inset_px,
    )
}

fn scale_render_opts_for_supersample(opts: &RenderOpts, factor: u32) -> RenderOpts {
    let factor = factor.max(1);
    let mut scaled = opts.clone();
    let resolved_chrome_scale = resolve_chrome_scale(opts.width, opts.height, opts.chrome_scale);
    scaled.width = scaled.width.saturating_mul(factor);
    scaled.height = scaled.height.saturating_mul(factor);
    if let Some(frame) = scaled.domain_frame.as_mut() {
        frame.inset_px = frame.inset_px.saturating_mul(factor);
        frame.outline_width = frame.outline_width.max(1).saturating_mul(factor);
    }
    scaled.chrome_scale = ChromeScale::Fixed(resolved_chrome_scale * factor as f32);
    scaled.member_plan = opts.member_plan.map(|plan| plan.scaled(factor));
    for line in &mut scaled.projected_lines {
        line.width = line.width.max(1).saturating_mul(factor);
    }
    for point in &mut scaled.projected_points {
        point.radius_px = point.radius_px.max(1).saturating_mul(factor);
        point.width_px = point.width_px.max(1).saturating_mul(factor);
    }
    for place_label in &mut scaled.projected_place_labels {
        place_label.style.marker_radius_px =
            place_label.style.marker_radius_px.saturating_mul(factor);
        place_label.style.marker_outline_width = place_label
            .style
            .marker_outline_width
            .saturating_mul(factor);
        place_label.style.label_halo_width_px =
            place_label.style.label_halo_width_px.saturating_mul(factor);
        place_label.style.label_scale = place_label.style.label_scale.max(1).saturating_mul(factor);
        place_label.style.label_offset_x_px = place_label
            .style
            .label_offset_x_px
            .saturating_mul(factor as i32);
        place_label.style.label_offset_y_px = place_label
            .style
            .label_offset_y_px
            .saturating_mul(factor as i32);
    }
    if let Some(mesh) = scaled.mesh_cells.as_mut() {
        mesh.style.edge_width_px *= factor as f32;
    }
    for contour in &mut scaled.contours {
        contour.width = contour.width.max(1).saturating_mul(factor);
        contour.major_width = contour
            .major_width
            .map(|width| width.max(1).saturating_mul(factor));
        if let Some(rules) = contour.rules.as_mut() {
            rules.casing_px = rules.casing_px.saturating_mul(factor);
            rules.min_ring_px = rules.min_ring_px.saturating_mul(factor);
            rules.wide_widths = (rules.wide_widths.0.saturating_mul(factor), rules.wide_widths.1.saturating_mul(factor));
            rules.min_gap_px = rules.min_gap_px.saturating_mul(factor);
        }
    }
    for barb in &mut scaled.barbs {
        barb.width = barb.width.max(1).saturating_mul(factor);
        barb.halo_width = barb.halo_width.saturating_mul(factor);
        barb.spacing_px *= factor as f64;
        barb.length_px *= factor as f64;
    }
    for streamline in &mut scaled.streamlines {
        streamline.width = streamline.width.max(1).saturating_mul(factor);
    }
    scaled.supersample_factor = 1;
    scaled.supersampled_by = factor;
    scaled
}

fn clear_map_outside_local_rect(
    img: &mut RgbaImage,
    layout: &Layout,
    rect: LocalRect,
    clear_color: Rgba,
) {
    let x0 = layout.map_x + rect.min_x;
    let x1 = layout.map_x + rect.max_x;
    let y0 = layout.map_y + rect.min_y;
    let y1 = layout.map_y + rect.max_y;

    let clear = clear_color.to_image_rgba();
    let map_right = layout.map_x.saturating_add(layout.map_w).min(img.width());
    let map_bottom = layout.map_y.saturating_add(layout.map_h).min(img.height());

    for py in layout.map_y..map_bottom {
        for px in layout.map_x..map_right {
            if px < x0 || px > x1 || py < y0 || py > y1 {
                img.put_pixel(px, py, clear);
            }
        }
    }
}

fn clear_map_outside_local_mask(
    img: &mut RgbaImage,
    layout: &Layout,
    mask: &RgbaImage,
    background: Rgba,
) {
    let clear = background.to_image_rgba();
    let map_right = layout.map_x.saturating_add(layout.map_w).min(img.width());
    let map_bottom = layout.map_y.saturating_add(layout.map_h).min(img.height());
    for py in layout.map_y..map_bottom {
        let local_y = py - layout.map_y;
        if local_y >= mask.height() {
            continue;
        }
        for px in layout.map_x..map_right {
            let local_x = px - layout.map_x;
            if local_x < mask.width() && mask.get_pixel(local_x, local_y).0[3] == 0 {
                img.put_pixel(px, py, clear);
            }
        }
    }
}

fn local_mask_covered(mask: &RgbaImage, x: i32, y: i32) -> bool {
    if x < 0 || y < 0 || x >= mask.width() as i32 || y >= mask.height() as i32 {
        return false;
    }
    mask.get_pixel(x as u32, y as u32).0[3] > 0
}

fn draw_local_mask_outline(
    img: &mut RgbaImage,
    layout: &Layout,
    mask: &RgbaImage,
    color: Rgba,
    width: u32,
    stroked_rect: Option<(LocalRect, u32)>,
) {
    let radius = width.saturating_sub(1).min(3) as i32;
    for local_y in 0..mask.height() {
        for local_x in 0..mask.width() {
            if mask.get_pixel(local_x, local_y).0[3] == 0 {
                continue;
            }
            if let Some((rect, band)) = stroked_rect {
                let near_edge = local_x.abs_diff(rect.min_x) <= band
                    || local_x.abs_diff(rect.max_x) <= band
                    || local_y.abs_diff(rect.min_y) <= band
                    || local_y.abs_diff(rect.max_y) <= band;
                if near_edge {
                    continue;
                }
            }
            let x = local_x as i32;
            let y = local_y as i32;
            let edge = !local_mask_covered(mask, x - 1, y)
                || !local_mask_covered(mask, x + 1, y)
                || !local_mask_covered(mask, x, y - 1)
                || !local_mask_covered(mask, x, y + 1);
            if !edge {
                continue;
            }
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    draw::blend_pixel(
                        img,
                        layout.map_x as i32 + x + dx,
                        layout.map_y as i32 + y + dy,
                        color,
                    );
                }
            }
        }
    }
}

fn chrome_anchor_bounds(
    layout: &Layout,
    frame: Option<DomainFrame>,
    frame_rect: Option<LocalRect>,
) -> (u32, u32, u32) {
    if matches!(frame, Some(frame) if frame.chrome_follows_frame) {
        if let Some(rect) = frame_rect {
            let left = layout.map_x + rect.min_x;
            let right = layout.map_x + rect.max_x;
            let center = left + right.saturating_sub(left) / 2;
            return (left, right, center);
        }
    }

    let left = layout.map_x;
    let right = layout.map_x + layout.map_w;
    let center = left + right.saturating_sub(left) / 2;
    (left, right, center)
}

fn chrome_anchor_rows(
    layout: &Layout,
    frame: Option<DomainFrame>,
    frame_rect: Option<LocalRect>,
) -> (u32, u32) {
    if matches!(frame, Some(frame) if frame.chrome_follows_frame) {
        if let Some(rect) = frame_rect {
            let frame_top = layout.map_y + rect.min_y;
            let title_h = text::bold_line_height(layout.text_scale);
            let subtitle_h = text::regular_line_height(layout.text_scale);
            let bottom_gap = 5u32.saturating_mul(layout.text_scale.max(1));
            let row_gap = 2u32.saturating_mul(layout.text_scale.max(1));
            let subtitle_y = frame_top.saturating_sub(subtitle_h.saturating_add(bottom_gap));
            let title_y = subtitle_y.saturating_sub(title_h.saturating_add(row_gap));
            return (title_y, subtitle_y);
        }
    }

    (layout.title_y, layout.subtitle_y)
}

/// Where the header goes: its row bounds `(left, right, center)` and its
/// `(title, subtitle)` rows.
///
/// A header follows its domain frame so the title sits over the map it
/// names.  A narrow frame (a tall nest on a wide canvas) leaves most of
/// the header row unused while its own width cuts the subtitle, which
/// dropped the valid time from every narrow nest at any image width, so
/// the advice to widen the image could not help.  When the header text
/// does not fit over the frame, its row widens, on the same rows and
/// centred on the frame, to the narrowest width the text fits.  It stays
/// inside the canvas row, and when a vertical colour bar stands beside
/// the frame it ends at the frame's right edge, so it never runs into the
/// bar or the units above it.  Text that still does not fit is cut and
/// warned about as before, and a wider image now widens the row.
fn header_anchor(
    layout: &Layout,
    opts: &RenderOpts,
    frame_rect: Option<LocalRect>,
) -> ((u32, u32, u32), (u32, u32)) {
    let bounds = chrome_anchor_bounds(layout, opts.domain_frame, frame_rect);
    let rows = chrome_anchor_rows(layout, opts.domain_frame, frame_rect);
    let (frame_left, frame_right, frame_center) = bounds;
    let frame_width = frame_right.saturating_sub(frame_left);
    if frame_width >= layout.map_w || header_text_fits(layout, opts, frame_width) {
        return (bounds, rows);
    }
    let room_left = layout.map_x.min(frame_left);
    let canvas_right = layout.map_x.saturating_add(layout.map_w);
    let bar_beside_frame = opts.colorbar
        && matches!(
            opts.presentation.colorbar.orientation,
            ColorbarOrientation::VerticalRight
        )
        && colorbar_anchor_rect(
            layout,
            ColorbarOrientation::VerticalRight,
            opts.domain_frame,
            frame_rect,
        )
        .0 < layout.cbar_x;
    let room_right = if bar_beside_frame {
        frame_right.min(canvas_right)
    } else {
        canvas_right.max(frame_right)
    };
    let room = room_right.saturating_sub(room_left);
    if room <= frame_width {
        return (bounds, rows);
    }
    // The narrowest row the header fits, found by bisection: whether it
    // fits only grows with the row's width.
    let width = if header_text_fits(layout, opts, room) {
        let (mut cut, mut fits) = (frame_width, room);
        while fits - cut > 1 {
            let middle = cut + (fits - cut) / 2;
            if header_text_fits(layout, opts, middle) {
                fits = middle;
            } else {
                cut = middle;
            }
        }
        fits
    } else {
        room
    };
    let left = frame_center
        .saturating_sub(width / 2)
        .clamp(room_left, room_right - width);
    let right = left + width;
    ((left, right, left + width / 2), rows)
}

/// Whether every header text fits a row `row_width` pixels wide, measured
/// exactly as `draw_chrome_and_colorbar` fits them.
fn header_text_fits(layout: &Layout, opts: &RenderOpts, row_width: u32) -> bool {
    let row_width = row_width.max(1);
    let scale = layout.text_scale;
    fn present(text: Option<&str>) -> Option<&str> {
        text.map(str::trim).filter(|text| !text.is_empty())
    }
    let fits = |text: &str, width: u32, bold: bool| measure_text_width(text, scale, bold) <= width;
    if !present(opts.title.as_deref()).is_none_or(|title| fits(title, row_width, true)) {
        return false;
    }
    if !opts.presentation.plot_style.uses_operational_presentation() {
        return joined_subtitle_metadata(opts)
            .is_none_or(|metadata| fits(&metadata, row_width, false));
    }
    let available = row_width.saturating_sub(18u32.saturating_mul(scale));
    let right = present(opts.subtitle_right.as_deref());
    let left_fits = present(opts.subtitle_left.as_deref()).is_none_or(|left| {
        let width = subtitle_left_width(available, right, scale, 6u32.saturating_mul(scale));
        fits(left, width.max(1), false)
    });
    let center_fits =
        present(opts.subtitle_center.as_deref()).is_none_or(|center| fits(center, available, false));
    let right_fits = right.is_none_or(|right| {
        let width = subtitle_right_width(available, opts.subtitle_left.is_some(), right, scale);
        fits(right, width.max(1), false)
    });
    left_fits && center_fits && right_fits
}

/// Width for the right half of the subtitle row.
///
/// The right label is measured first (`subtitle_left_width`), so it keeps
/// what it needs; this bound only stops a pathological label from eating
/// the whole row.
fn subtitle_right_width(available: u32, has_left: bool, right: &str, scale: u32) -> u32 {
    if has_left {
        available
            .saturating_sub(subtitle_left_width(
                available,
                Some(right),
                scale,
                6u32.saturating_mul(scale),
            ))
            .max(available / 2)
    } else {
        available
    }
}

/// The source-label wrap's marker in a built renderer: a host that composes long source labels for the fixed canvases
/// reads it to know this renderer keeps them whole (a site worker checks it before it sends long labels).
static SOURCE_LABEL_WRAP_MARKER: [u8; 27] = *b"rustwx.source-label-wrap.v1";

/// A source label too long for its share of the subtitle row (`subtitle_right_width`), split at its " · "
/// separators into `(head, tail)`: the tail, the longest run of its last segments that fits that share, stays on the
/// subtitle row whole; the head moves to the free right of the title row (`title_free` pixels), shortened with "..."
/// when it must be, and dropped (said once) when not even that fits. `None` -- the label is drawn exactly as before --
/// when it fits, has no separator, or its last segment alone does not fit.
///
/// THE BREAKAGE THIS PREVENTS (WOOF, 10 Dec 2026): a map from Environment and Climate Change Canada's GEM data must
/// carry its 50-character licence line ("Data Source: Environment and Climate Change Canada"); on the fixed canvases
/// (hub-height and ensemble maps at 1200 x 900, the hex maps at 1400 x 1000) the source slot is half the subtitle row,
/// so the start data's name ("Init HRDPS 2026-12-10 00Z") could stand beside the credit only by cutting the credit.
fn wrap_source_label(
    right: &str,
    available: u32,
    has_left: bool,
    title_free: u32,
    scale: u32,
) -> Option<(String, String)> {
    let (head, fitted, tail) = split_source_label(right, available, has_left, title_free, scale)?;
    if fitted != head {
        warn_subtitle_truncated("right", &head, &fitted);
    }
    Some((fitted, tail))
}

/// `wrap_source_label`'s split, `(head, head as drawn, tail)`, measured and not said: the head as drawn differs from
/// the head when it was shortened or dropped.
///
/// THE BREAKAGE THIS PREVENTS (3.0.16 fold, 15 Dec 2026): operational_header_cuts measured with wrap_source_label,
/// which says when it shortens the head. A source line whose head the title row would cut is laid out whole by
/// fit_header, yet the render still printed "warning: the right subtitle does not fit the plot width and was drawn
/// as ..." and asked for a wider image. Only a drawing says what it cut.
fn split_source_label(
    right: &str,
    available: u32,
    has_left: bool,
    title_free: u32,
    scale: u32,
) -> Option<(String, String, String)> {
    std::hint::black_box(SOURCE_LABEL_WRAP_MARKER.as_ptr());
    let right = right.trim();
    let fits = |text: &str| {
        measure_text_width(text, scale, false)
            <= subtitle_right_width(available, has_left, text, scale).max(1)
    };
    if right.is_empty() || fits(right) {
        return None;
    }
    let parts: Vec<&str> = right.split(" · ").collect();
    let split = (1..parts.len()).find(|&k| fits(&parts[k..].join(" · ")))?;
    let head = parts[..split].join(" · ");
    let tail = parts[split..].join(" · ");
    let ellipsis_fits = measure_text_width("...", scale, false) < title_free;
    let fitted = if ellipsis_fits {
        ellipsize_text_to_width(&head, title_free.max(1), scale, false)
    } else {
        String::new()
    };
    Some((head, fitted, tail))
}

/// A header laid out again with every word whole (`fit_header`), every word at its usual size:
/// the title on `title_lines` (one line when it fits the row), `title_piece` on the free right of the last title
/// line, then `rows`, each a left part (the metadata, whole, at its " | " separators when it needs more than one row)
/// and a right-aligned part (the source line, or a run of its " · " segments), across the canvas's whole header row.
/// The header reads down from where the canvas put it and ends above the map, its frame and the colour bar's units;
/// the canvas grows by what that needs (draw_fitted_header, render_to_image_profile), and the map keeps its size.
#[derive(Debug, Clone, PartialEq)]
struct FittedHeader {
    title_lines: Vec<String>,
    title_piece: Option<String>,
    rows: Vec<(String, String)>,
}

/// `tokens` packed in order onto lines at most `width` pixels wide at `scale`, joined by `sep`; a token wider than a
/// line is split at its spaces, and a word wider than a line is shortened with "..." (said once).
fn pack_header_tokens(tokens: &[&str], sep: &str, width: u32, scale: u32, bold: bool) -> Vec<String> {
    let fits = |text: &str| measure_text_width(text, scale, bold) <= width;
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    for token in tokens.iter().map(|token| token.trim()).filter(|token| !token.is_empty()) {
        let trial = if line.is_empty() { token.to_string() } else { format!("{line}{sep}{token}") };
        if fits(&trial) {
            line = trial;
            continue;
        }
        if !line.is_empty() {
            lines.push(std::mem::take(&mut line));
        }
        if fits(token) {
            line = token.to_string();
            continue;
        }
        for word in token.split(' ').filter(|word| !word.is_empty()) {
            let trial = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
            if fits(&trial) {
                line = trial;
                continue;
            }
            if !line.is_empty() {
                lines.push(std::mem::take(&mut line));
            }
            if fits(word) {
                line = word.to_string();
            } else {
                let fitted = ellipsize_text_to_width(word, width.max(1), scale, bold);
                warn_subtitle_truncated("header", word, &fitted);
                lines.push(fitted);
            }
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// Whether the operational header as drawn so far cuts any of its text: the title shortened to its row, the source
/// line's head shortened beside the title (`wrap_source_label`), or the metadata, the centre text or the source line
/// shortened on the subtitle row. The same measures the drawing takes, so a header with nothing cut is drawn exactly
/// as before. `title_free` is the room beside the title as the header draws it.
#[allow(clippy::too_many_arguments)]
fn operational_header_cuts(
    title: Option<&str>,
    left: Option<&str>,
    center: Option<&str>,
    right: Option<&str>,
    row_width: u32,
    available: u32,
    title_free: u32,
    scale: u32,
) -> bool {
    fn trimmed(text: Option<&str>) -> Option<&str> {
        text.map(str::trim).filter(|text| !text.is_empty())
    }
    if let Some(title) = trimmed(title) {
        if ellipsize_text_to_width(title, row_width, scale, true) != title {
            return true;
        }
    }
    // Measured, not said: a header this finds cut is laid out whole (fit_header), so nothing here was cut.
    let wrapped = right.and_then(|label| split_source_label(label, available, left.is_some(), title_free, scale));
    if let Some((head, drawn, _)) = wrapped.as_ref() {
        if drawn.is_empty() || drawn != head {
            return true;
        }
    }
    let right = match &wrapped {
        Some((_, _, tail)) => Some(tail.as_str()),
        None => right,
    };
    if let Some(text) = trimmed(left) {
        let width = subtitle_left_width(available, right, scale, 6u32.saturating_mul(scale));
        if fit_text_to_width(text, width.max(1), scale, false).1 {
            return true;
        }
    }
    if let Some(text) = trimmed(center) {
        if fit_text_to_width(text, available, scale, false).1 {
            return true;
        }
    }
    if let Some(text) = trimmed(right) {
        let width = subtitle_right_width(available, left.is_some(), text, scale);
        if fit_text_to_width(text, width.max(1), scale, false).1 {
            return true;
        }
    }
    false
}

/// A header the drawing so far would cut (operational_header_cuts) laid out with every word whole, at the usual
/// sizes, across `wide`, the canvas's whole header row. The title keeps its row (or wraps at its spaces when it is
/// wider than the row) and the metadata keeps all of its words (at its " | " separators when it needs more than one
/// row). The source line, when there is one, takes the first room that holds it: each " · " split with its head
/// beside the title and its tail beside the metadata (the longest tail first, as `wrap_source_label` chooses); the
/// whole line beside the metadata; each split the other way round; the whole line beside the title; else rows of its
/// own under the metadata, at its " · " separators.
///
/// THE BREAKAGE THIS PREVENTS (12 Dec 2026): a map's source line carries the start and its licence credit ("Init ICON
/// 2026-12-12 06Z · Deutscher Wetterdienst, modified"); on a tall map the header ends at the frame's right edge,
/// so a long product title left no room for the start ("Init ICON 202..."), a credit wider than half the row was cut
/// ("Data Source: Environment and Climate ..."), and a source line kept whole cut the metadata beside it ("| hex |
/// rend...", losing the model name and the grid spacing a site's label reader looks for), or the title ("F...").
fn fit_header(right: Option<&str>, left: Option<&str>, title: Option<&str>, wide: u32, scale: u32) -> FittedHeader {
    let right = right.map(str::trim).unwrap_or("");
    let parts: Vec<&str> = if right.is_empty() { Vec::new() } else { right.split(" · ").collect() };
    let row_width = wide.max(1);
    // The fitted header stands above the map, its frame and the colour bar (draw_fitted_header grows the canvas for
    // it), so the room beside a narrow frame is free.
    let available = row_width.saturating_sub(18u32.saturating_mul(scale));
    let width = |text: &str| measure_text_width(text, scale, false);
    let gap = 6u32.saturating_mul(scale);
    let title = title.map(str::trim).filter(|text| !text.is_empty());
    let title_lines: Vec<String> = match title {
        Some(text) if measure_text_width(text, scale, true) <= row_width => vec![text.to_string()],
        Some(text) => {
            let words: Vec<&str> = text.split(' ').collect();
            pack_header_tokens(&words, " ", row_width.max(1), scale, true)
        }
        None => Vec::new(),
    };
    let beside_title = match title_lines.last() {
        Some(line) => {
            row_width.saturating_sub(measure_text_width(line, scale, true).saturating_add(12u32.saturating_mul(scale)))
        }
        None => row_width,
    };
    let left_lines: Vec<String> = match left.map(str::trim).filter(|text| !text.is_empty()) {
        Some(text) if width(text) <= available => vec![text.to_string()],
        Some(text) => {
            let tokens: Vec<&str> = text.split(" | ").collect();
            pack_header_tokens(&tokens, " | ", available.max(1), scale, false)
        }
        None => Vec::new(),
    };
    let beside_left = available.saturating_sub(left_lines.last().map_or(0, |line| width(line).saturating_add(gap)));
    let rows_with = |piece: Option<String>| -> Vec<(String, String)> {
        let mut rows: Vec<(String, String)> = left_lines.iter().map(|line| (line.clone(), String::new())).collect();
        if rows.is_empty() {
            rows.push((String::new(), String::new()));
        }
        if let (Some(piece), Some(last)) = (piece, rows.last_mut()) {
            last.1 = piece;
        }
        rows
    };
    let fitted = |title_piece: Option<String>, piece: Option<String>| FittedHeader {
        title_lines: title_lines.clone(),
        title_piece,
        rows: rows_with(piece),
    };
    if parts.is_empty() {
        return fitted(None, None);
    }
    for k in 1..parts.len() {
        let (head, tail) = (parts[..k].join(" · "), parts[k..].join(" · "));
        if width(&head) <= beside_title && width(&tail) <= beside_left {
            return fitted(Some(head), Some(tail));
        }
    }
    if width(right) <= beside_left {
        return fitted(None, Some(right.to_string()));
    }
    for k in 1..parts.len() {
        let (head, tail) = (parts[..k].join(" · "), parts[k..].join(" · "));
        if width(&tail) <= beside_title && width(&head) <= beside_left {
            return fitted(Some(tail), Some(head));
        }
    }
    if width(right) <= beside_title {
        return fitted(Some(right.to_string()), None);
    }
    // Rows of its own under the metadata, at its " · " separators.
    let mut fit = fitted(None, None);
    let lines = pack_header_tokens(&parts, " · ", available.max(1), scale, false);
    for line in lines {
        fit.rows.push((String::new(), line));
    }
    if fit.rows.first().is_some_and(|(left, right)| left.is_empty() && right.is_empty()) {
        fit.rows.remove(0);
    }
    fit
}

thread_local! {
    /// The pixels the header has been given above the map for the rows of a fitted source line (render_to_image_profile).
    static HEADER_SHIFT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The pixels a fitted source line's rows asked for in the drawing just done.
    static HEADER_NEED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Draw a fitted header (fit_header) from the title row at `title_y` down, right-aligned to `chrome_right` (the
/// canvas's whole header row, or as far as a colour bar standing beside it). A drawing whose rows reach `rows_limit`
/// (the subtitle row at `subtitle_y`, or a colour bar's unit label under the header) says how much taller the canvas
/// must be (HEADER_NEED, counting the growth it was drawn with, HEADER_SHIFT), and render_to_image_profile draws the
/// picture again on it.
#[allow(clippy::too_many_arguments)]
fn draw_fitted_header(
    img: &mut RgbaImage,
    layout: &Layout,
    opts: &RenderOpts,
    fit: &FittedHeader,
    chrome_left: u32,
    chrome_right: u32,
    chrome_center: u32,
    title_y: u32,
    subtitle_y: u32,
    rows_limit: u32,
) {
    let scale = layout.text_scale;
    let title_color = opts.presentation.chrome.title_color;
    let subtitle_color = opts.presentation.chrome.subtitle_color;
    // A header held against the top of the canvas has its rows pressed together (chrome_anchor_rows); its title
    // row keeps its own height here.
    let title_step = subtitle_y
        .saturating_sub(title_y)
        .max(text::bold_line_height(scale).saturating_add(2u32.saturating_mul(scale)));
    let row_step = text::regular_line_height(scale).saturating_add(2u32.saturating_mul(scale));
    let title_lines = fit.title_lines.len().max(1) as u32;
    // The header starts where the canvas drew it (no higher than its top margin) and reads down; it ends a gap above
    // the subtitle row as the canvas draws it, where the colour bar's units stand beside a narrow frame. The canvas
    // grows by what it lacks (HEADER_NEED), and everything under the header moves down by that.
    let shift = HEADER_SHIFT.with(std::cell::Cell::get);
    let top = title_y.saturating_sub(shift).max(layout.title_y.saturating_sub(shift));
    let bottom = top
        + title_lines * title_step
        + (fit.rows.len().max(1) as u32 - 1) * row_step
        + text::regular_line_height(scale)
        + 2u32.saturating_mul(scale);
    if bottom > rows_limit {
        HEADER_NEED.with(|need| need.set(need.get().max(shift.saturating_add(bottom - rows_limit))));
    }
    for (index, line) in fit.title_lines.iter().enumerate() {
        text::draw_text_bold_with_factor(
            img,
            line,
            chrome_left as i32,
            (top + index as u32 * title_step) as i32,
            title_color,
            scale,
            layout.title_factor,
        );
    }
    if let Some(piece) = fit.title_piece.as_deref() {
        let below = text::bold_line_height(scale).saturating_sub(text::regular_line_height(scale));
        text::draw_text_right_with_factor(
            img,
            piece,
            chrome_right as i32,
            (top + (title_lines - 1) * title_step + below) as i32,
            subtitle_color,
            scale,
            layout.label_factor,
        );
    }
    let rows_top = top + title_lines * title_step;
    for (index, (left, right)) in fit.rows.iter().enumerate() {
        let y = (rows_top + index as u32 * row_step) as i32;
        if !left.is_empty() {
            text::draw_text_with_factor(img, left, chrome_left as i32, y, subtitle_color, scale, layout.label_factor);
        }
        if !right.is_empty() {
            text::draw_text_right_with_factor(
                img,
                right,
                chrome_right as i32,
                y,
                subtitle_color,
                scale,
                layout.label_factor,
            );
        }
    }
    if let Some(center) = opts.subtitle_center.as_deref().map(str::trim).filter(|text| !text.is_empty()) {
        let available = chrome_right.saturating_sub(chrome_left).saturating_sub(18u32.saturating_mul(scale));
        let (fitted, truncated) = fit_text_to_width(center, available.max(1), scale, false);
        if truncated {
            warn_subtitle_truncated("center", center, &fitted);
        }
        text::draw_text_with_factor(
            img,
            &fitted,
            centered_text_left(&fitted, chrome_center, scale, false),
            rows_top as i32,
            subtitle_color,
            scale,
            layout.label_factor,
        );
    }
}

fn joined_subtitle_metadata(opts: &RenderOpts) -> Option<String> {
    let mut parts = Vec::with_capacity(3);
    if let Some(text) = opts
        .subtitle_left
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
    {
        parts.push(text);
    }
    if let Some(text) = opts
        .subtitle_center
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
    {
        parts.push(text);
    }
    if let Some(text) = opts
        .subtitle_right
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
    {
        parts.push(text);
    }

    (!parts.is_empty()).then(|| parts.join(" | "))
}

fn colorbar_anchor_rect(
    layout: &Layout,
    orientation: ColorbarOrientation,
    frame: Option<DomainFrame>,
    frame_rect: Option<LocalRect>,
) -> (u32, u32, u32) {
    let mut cbar_x = layout.cbar_x;
    let mut cbar_y = layout.cbar_y;
    let mut cbar_w = layout.cbar_w;

    if matches!(orientation, ColorbarOrientation::VerticalRight) {
        if matches!(frame, Some(frame) if frame.legend_follows_frame) {
            if let Some(rect) = frame_rect {
                let domain_right = layout.map_x.saturating_add(rect.max_x);
                let frame_gap = (2u32.saturating_mul(layout.text_scale.max(1))).clamp(4, 8);
                let anchored_x = domain_right.saturating_add(frame_gap);
                if anchored_x < cbar_x {
                    cbar_x = anchored_x;
                }
            }
        }
        return (cbar_x, cbar_y, cbar_w);
    }

    if matches!(frame, Some(frame) if frame.legend_follows_frame) {
        if let Some(rect) = frame_rect {
            let domain_left = layout.map_x + rect.min_x;
            let domain_right = layout.map_x + rect.max_x;
            let domain_bottom = layout.map_y + rect.max_y;
            let baseline_margin = layout.cbar_x.saturating_sub(layout.map_x);
            let margin = baseline_margin.min(rect.width().saturating_sub(1) / 4);

            cbar_x = domain_left.saturating_add(margin);
            cbar_w = domain_right
                .saturating_sub(domain_left)
                .saturating_sub(margin.saturating_mul(2))
                .max(1);
            cbar_y = domain_bottom
                .saturating_add(layout.label_gap)
                .saturating_add(8)
                .min(layout.cbar_y);
        }
    }

    (cbar_x, cbar_y, cbar_w)
}

fn extent_bits(extent: &MapExtent) -> [u64; 4] {
    [
        extent.x_min.to_bits(),
        extent.x_max.to_bits(),
        extent.y_min.to_bits(),
        extent.y_max.to_bits(),
    ]
}

fn hash_projected_grid(grid: &ProjectedGrid) -> u64 {
    let mut hasher = DefaultHasher::new();
    grid.nx.hash(&mut hasher);
    grid.ny.hash(&mut hasher);
    grid.x.len().hash(&mut hasher);
    grid.y.len().hash(&mut hasher);
    for value in &grid.x {
        value.to_bits().hash(&mut hasher);
    }
    for value in &grid.y {
        value.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

/// Where `level` crosses the edge from `a` to `b`, if it does.
///
/// Each corner is classified once, at-or-above the level or below it, and
/// an edge is crossed only when its two corners fall on different sides.
/// A corner lying exactly ON the level used to count as a crossing on BOTH
/// of its edges: the cell then had three intersection points (or two copies
/// of the same corner), the walk drew only the first pair, and the real
/// segment from that corner to the opposite edge was never drawn.  A small
/// closed isobar in a nearly flat field showed a one-cell gap with nothing
/// in it (2.9.9 R10 look, U-E9: the R11 d01 MSLP/10 m winds map, north-east
/// corner).  With the classification a cell always has 0, 2 or 4 crossings;
/// values off the level take exactly the arithmetic they always did.
fn interp_point(a: (f64, f64, f64), b: (f64, f64, f64), level: f64) -> Option<(f64, f64)> {
    let (x0, y0, v0) = a;
    let (x1, y1, v1) = b;
    if !v0.is_finite() || !v1.is_finite() {
        return None;
    }
    if (v0 >= level) == (v1 >= level) {
        return None;
    }
    // Opposite sides, so v1 != v0 and t lies in [0, 1].
    let t = (level - v0) / (v1 - v0);
    Some((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
}

fn levels_are_sorted_finite(levels: &[f64]) -> bool {
    levels.iter().all(|value| value.is_finite()) && levels.windows(2).all(|w| w[0] <= w[1])
}

fn lower_bound(levels: &[f64], target: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = levels.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if levels[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn upper_bound(levels: &[f64], target: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = levels.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if levels[mid] <= target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn finite_minmax_4(v0: f64, v1: f64, v2: f64, v3: f64) -> Option<(f64, f64)> {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut finite_count = 0usize;
    for value in [v0, v1, v2, v3] {
        if value.is_finite() {
            min_v = min_v.min(value);
            max_v = max_v.max(value);
            finite_count += 1;
        }
    }
    if finite_count >= 2 {
        Some((min_v, max_v))
    } else {
        None
    }
}

fn contour_cell_corners(
    layout: &Layout,
    overlay: &ContourOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    base: usize,
    cell_step: usize,
) -> Option<((f64, f64), (f64, f64), (f64, f64), (f64, f64))> {
    let cell_step = cell_step.max(1);
    if let Some(points) = pixel_points {
        match (
            points[base],
            points[base + cell_step],
            points[base + cell_step * overlay.nx + cell_step],
            points[base + cell_step * overlay.nx],
        ) {
            (Some(a), Some(b), Some(c), Some(d)) => {
                let a = (a.0 as f64, a.1 as f64);
                let b = (b.0 as f64, b.1 as f64);
                let c = (c.0 as f64, c.1 as f64);
                let d = (d.0 as f64, d.1 as f64);
                projected_quad_is_continuous(a, b, c, d).then_some((a, b, c, d))
            }
            _ => None,
        }
    } else {
        let i = base % overlay.nx;
        let j = base / overlay.nx;
        Some((
            grid_to_pixel(i as f64, j as f64, overlay.nx, overlay.ny, layout),
            grid_to_pixel(
                (i + cell_step) as f64,
                j as f64,
                overlay.nx,
                overlay.ny,
                layout,
            ),
            grid_to_pixel(
                (i + cell_step) as f64,
                (j + cell_step) as f64,
                overlay.nx,
                overlay.ny,
                layout,
            ),
            grid_to_pixel(
                i as f64,
                (j + cell_step) as f64,
                overlay.nx,
                overlay.ny,
                layout,
            ),
        ))
    }
}

fn projected_quad_is_continuous(
    c0: (f64, f64),
    c1: (f64, f64),
    c2: (f64, f64),
    c3: (f64, f64),
) -> bool {
    let top = point_distance(c0, c1);
    let right = point_distance(c1, c2);
    let bottom = point_distance(c2, c3);
    let left = point_distance(c3, c0);
    if ![top, right, bottom, left]
        .iter()
        .all(|value| value.is_finite())
    {
        return false;
    }

    let horizontal = top.max(bottom);
    let vertical = right.max(left);
    let large = horizontal.max(vertical);
    let small = horizontal.min(vertical).max(1.0e-6);
    !(large > 128.0 && large / small > 10.0)
}

fn point_distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    (b.0 - a.0).hypot(b.1 - a.1)
}

fn emit_interp_point(
    pts: &mut [(f64, f64); 4],
    count: &mut usize,
    a: (f64, f64, f64),
    b: (f64, f64, f64),
    level: f64,
) {
    if let Some(point) = interp_point(a, b, level) {
        pts[*count] = point;
        *count += 1;
    }
}

fn contour_cell_intersections(
    layout: &Layout,
    overlay: &ContourOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    base: usize,
    cell_step: usize,
    level: f64,
) -> Option<([(f64, f64); 4], usize, f64)> {
    let cell_step = cell_step.max(1);
    let (c0, c1, c2, c3) = contour_cell_corners(layout, overlay, pixel_points, base, cell_step)?;
    let extent = point_distance(c0, c1)
        .max(point_distance(c1, c2))
        .max(point_distance(c2, c3))
        .max(point_distance(c3, c0));
    let p0 = (c0.0, c0.1, overlay.data[base]);
    let p1 = (c1.0, c1.1, overlay.data[base + cell_step]);
    let p2 = (
        c2.0,
        c2.1,
        overlay.data[base + cell_step * overlay.nx + cell_step],
    );
    let p3 = (c3.0, c3.1, overlay.data[base + cell_step * overlay.nx]);

    let mut pts = [(0.0, 0.0); 4];
    let mut count = 0usize;
    emit_interp_point(&mut pts, &mut count, p0, p1, level);
    emit_interp_point(&mut pts, &mut count, p1, p2, level);
    emit_interp_point(&mut pts, &mut count, p2, p3, level);
    emit_interp_point(&mut pts, &mut count, p3, p0, level);

    if count >= 2 { Some((pts, count, extent)) } else { None }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LabelRect {
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
}

impl LabelRect {
    fn padded(self, padding: i32) -> Self {
        Self {
            min_x: self.min_x.saturating_sub(padding),
            max_x: self.max_x.saturating_add(padding),
            min_y: self.min_y.saturating_sub(padding),
            max_y: self.max_y.saturating_add(padding),
        }
    }

    fn intersects(self, other: Self) -> bool {
        self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_y <= other.max_y
            && self.max_y >= other.min_y
    }
}

#[derive(Debug, Default)]
struct ContourLabelPlacer {
    occupied: Vec<LabelRect>,
    labels: Vec<DeferredContourLabel>,
}

impl ContourLabelPlacer {
    fn can_place(&mut self, rect: LabelRect) -> bool {
        let padded = rect.padded(mark_rules().label_pad_px);
        if self
            .occupied
            .iter()
            .any(|existing| padded.intersects(*existing))
        {
            return false;
        }
        self.occupied.push(padded);
        true
    }

    /// Ground another mark stands on: no label is placed there.
    fn keep_clear(&mut self, rect: LabelRect) {
        self.occupied.push(rect.padded(mark_rules().label_pad_px));
    }

    fn push(&mut self, label: DeferredContourLabel) {
        self.labels.push(label);
    }

    fn draw(&self, img: &mut RgbaImage) {
        for label in &self.labels {
            draw_text_halo(
                img,
                &label.text,
                label.x,
                label.y,
                label.color,
                label.halo,
                label.halo_width_px,
                label.scale,
                label.size_factor,
                label.bold,
            );
        }
    }
}

#[derive(Debug, Clone)]
struct DeferredContourLabel {
    text: String,
    x: i32,
    y: i32,
    color: Rgba,
    halo: Rgba,
    halo_width_px: u32,
    scale: u32,
    size_factor: f32,
    bold: bool,
}

#[derive(Debug)]
struct ContourLevelLabelState {
    enabled: bool,
    max_labels: usize,
    min_spacing_sq: f64,
    centers: Vec<(f64, f64)>,
    /// Longest projected side, in pixels, of the grid cell whose segments
    /// are being offered.  Set by the contour walk before each cell.
    cell_extent_px: f64,
}

impl ContourLevelLabelState {
    fn new(enabled: bool, layout: &Layout) -> Self {
        let map_area = layout.map_w as u64 * layout.map_h as u64;
        let r = mark_rules();
        let max_labels = ((map_area / r.label_area_per as u64) as usize).clamp(r.label_max_min, r.label_max_max);
        let min_spacing = (layout.map_w.max(layout.map_h) as f64 / r.label_spacing_div).clamp(r.label_spacing_min, r.label_spacing_max);
        Self {
            enabled,
            max_labels,
            min_spacing_sq: min_spacing * min_spacing,
            centers: Vec::with_capacity(max_labels),
            cell_extent_px: f64::INFINITY,
        }
    }

    fn can_try_at(&self, center: (f64, f64)) -> bool {
        self.enabled
            && self.centers.len() < self.max_labels
            && self.centers.iter().all(|existing| {
                let dx = center.0 - existing.0;
                let dy = center.1 - existing.1;
                dx * dx + dy * dy >= self.min_spacing_sq
            })
    }

    fn record(&mut self, center: (f64, f64)) {
        self.centers.push(center);
    }
}

fn maybe_place_contour_label(
    layout: &Layout,
    overlay: &ContourOverlay,
    level_index: usize,
    level: f64,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    label_state: &mut ContourLevelLabelState,
    label_placer: &mut ContourLabelPlacer,
    clip_mask: Option<&RgbaImage>,
) {
    if !contour_level_gets_label(overlay, level_index) {
        return;
    }
    let segment_len = (x1 - x0).hypot(y1 - y0);
    if segment_len <= contour_label_min_segment_px(label_state.cell_extent_px) {
        return;
    }
    let center = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
    if !label_state.can_try_at(center) {
        return;
    }
    if place_contour_label_at(layout, overlay.color, &text::format_tick(level), false, center, label_placer, clip_mask) {
        label_state.record(center);
    }
}

/// Hold a contour's label with its middle at `center` (map pixels), where its
/// whole box is on the map, inside the clip and clear of the labels already
/// held; whether it was.  `as_drawn` measures the box in the bold face it is
/// drawn in, halo included: the regular face's narrower box lets a label run
/// over the map's frame.
fn place_contour_label_at(
    layout: &Layout,
    color: Rgba,
    label: &str,
    as_drawn: bool,
    center: (f64, f64),
    label_placer: &mut ContourLabelPlacer,
    clip_mask: Option<&RgbaImage>,
) -> bool {
    let label_scale = contour_label_scale(layout);
    let label_size_factor = contour_label_size_factor(layout);
    let label_w = measure_text_width_with_factor(label, label_scale, label_size_factor, as_drawn) as i32;
    let edge = if as_drawn { contour_label_halo_width(layout) as i32 } else { 0 };
    let label_h = text::regular_line_height_with_factor(label_scale, label_size_factor) as i32;
    if label_w <= 0 || label_h <= 0 {
        return false;
    }

    let tx = (layout.map_x as f64 + center.0) as i32 - label_w / 2;
    let ty = (layout.map_y as f64 + center.1) as i32 - label_h / 2;
    let rect = LabelRect {
        min_x: tx,
        max_x: tx.saturating_add(label_w),
        min_y: ty,
        max_y: ty.saturating_add(label_h),
    };
    let map_rect = LabelRect {
        min_x: layout.map_x as i32 + 2 + edge,
        max_x: layout.map_x as i32 + layout.map_w as i32 - 3 - edge,
        min_y: layout.map_y as i32 + 2 + edge,
        max_y: layout.map_y as i32 + layout.map_h as i32 - 3 - edge,
    };
    if rect.min_x < map_rect.min_x
        || rect.max_x > map_rect.max_x
        || rect.min_y < map_rect.min_y
        || rect.max_y > map_rect.max_y
        || !label_rect_inside_clip_mask(layout, rect, contour_label_halo_width(layout), clip_mask)
        || !label_placer.can_place(rect)
    {
        return false;
    }

    let label_color = Rgba { a: 255, ..color };
    label_placer.push(DeferredContourLabel {
        text: label.to_string(),
        x: tx,
        y: ty,
        color: label_color,
        halo: Rgba { a: 248, ..layout.halo },
        halo_width_px: contour_label_halo_width(layout),
        scale: label_scale,
        size_factor: label_size_factor,
        bold: true,
    });
    true
}

/// The shortest segment a contour label may sit on.  Two pixels keeps a
/// label off a cell corner the line merely clips, which is what the floor
/// was for on grids whose cells span several pixels.  On a grid whose
/// cells are a pixel or less (a 3 km CONUS grid on a 1200 px panel) EVERY
/// segment is two pixels or shorter, so a fixed floor rejected every
/// segment and no contour label was ever drawn, though one was requested
/// (the WOOF-vs-HRRR 500 hPa height sheets).  The floor is therefore half
/// the cell's longest projected side, capped at the old two pixels:
/// identical on coarse grids, and a dense grid's segments qualify.
fn contour_label_min_segment_px(cell_extent_px: f64) -> f64 {
    if cell_extent_px.is_finite() && cell_extent_px > 0.0 {
        (0.5 * cell_extent_px).min(2.0)
    } else {
        2.0
    }
}

/// A label is drawn only where its whole box, halo included, survives the
/// clear outside the drawn domain.  Before, a label placed inside the map
/// rectangle but across the domain frame was cut in half by that clear
/// (a "564" reading "64" at the frame edge).
fn label_rect_inside_clip_mask(
    layout: &Layout,
    rect: LabelRect,
    halo_px: u32,
    clip_mask: Option<&RgbaImage>,
) -> bool {
    let Some(mask) = clip_mask else {
        return true;
    };
    let halo = halo_px as i32;
    let x0 = rect.min_x - halo - layout.map_x as i32;
    let x1 = rect.max_x + halo - layout.map_x as i32;
    let y0 = rect.min_y - halo - layout.map_y as i32;
    let y1 = rect.max_y + halo - layout.map_y as i32;
    let xs = [x0, (x0 + x1) / 2, x1];
    let ys = [y0, (y0 + y1) / 2, y1];
    xs.iter().all(|&x| {
        ys.iter()
            .all(|&y| mask_contains_local_pixel(mask, x as f64, y as f64))
    })
}

fn contour_level_gets_label(overlay: &ContourOverlay, level_index: usize) -> bool {
    overlay
        .major_every
        .filter(|every| *every > 0)
        .is_none_or(|every| level_index % every == 0)
}

fn contour_label_scale(layout: &Layout) -> u32 {
    if layout.map_w >= 1100 || layout.map_h >= 700 {
        2
    } else {
        1
    }
}

fn contour_label_size_factor(layout: &Layout) -> f32 {
    if contour_label_scale(layout) > 1 {
        0.78
    } else {
        1.0
    }
}

fn contour_label_halo_width(layout: &Layout) -> u32 {
    if contour_label_scale(layout) > 1 {
        2
    } else {
        1
    }
}

fn contour_level_width(overlay: &ContourOverlay, level_index: usize) -> u32 {
    contour_level_width_every(overlay, overlay.major_every, level_index)
}

fn contour_level_is_major(major_every: Option<usize>, level_index: usize) -> bool {
    major_every
        .filter(|every| *every > 0)
        .is_some_and(|every| level_index % every == 0)
}

fn contour_level_width_every(overlay: &ContourOverlay, major_every: Option<usize>, level_index: usize) -> u32 {
    if contour_level_is_major(major_every, level_index) {
        overlay
            .major_width
            .unwrap_or_else(|| overlay.width.saturating_add(1))
            .max(1)
    } else {
        overlay.width.max(1)
    }
}

/// The map box's pixels on the canvas (left, top, right, bottom; all four drawn).
fn map_box(layout: &Layout) -> (i32, i32, i32, i32) {
    (
        layout.map_x as i32,
        layout.map_y as i32,
        (layout.map_x + layout.map_w) as i32 - 1,
        (layout.map_y + layout.map_h) as i32 - 1,
    )
}

/// One contour piece, kept inside `clip` (`map_box`). THE BREAKAGE THIS PREVENTS (19 Dec 2026): on a zoomed map
/// (`--bounds`) the grid cells at the edge reach past the view, and the isobars of every sea-level pressure and 2 m
/// temperature map ran up to a cell's width over the frame into the margin and the colour bar.
fn draw_contour_stroke(
    img: &mut RgbaImage,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    color: Rgba,
    width: u32,
    pattern: crate::request::ContourLinePattern,
    clip: (i32, i32, i32, i32),
) {
    if !matches!(pattern, crate::request::ContourLinePattern::Dashed) {
        draw::draw_line_aa_width_in(img, (x0, y0), (x1, y1), color, width, clip);
        return;
    }

    let len = (x1 - x0).hypot(y1 - y0);
    if !len.is_finite() || len <= 0.0 {
        return;
    }
    let dash = (7.0 * width.max(1) as f64).clamp(7.0, 18.0);
    let gap = (4.0 * width.max(1) as f64).clamp(4.0, 12.0);
    let period = dash + gap;
    let dx = (x1 - x0) / len;
    let dy = (y1 - y0) / len;
    let phase = (x0 * dx + y0 * dy).rem_euclid(period);
    let mut offset = if phase < dash {
        let end = (dash - phase).min(len);
        draw::draw_line_aa_width_in(img, (x0, y0), (x0 + dx * end, y0 + dy * end), color, width, clip);
        end + gap
    } else {
        period - phase
    };
    while offset < len {
        let end = (offset + dash).min(len);
        draw::draw_line_aa_width_in(
            img,
            (x0 + dx * offset, y0 + dy * offset),
            (x0 + dx * end, y0 + dy * end),
            color,
            width,
            clip,
        );
        offset += period;
    }
}

fn draw_contour_segments(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &ContourOverlay,
    level_index: usize,
    level: f64,
    pts: &[(f64, f64); 4],
    count: usize,
    clip_mask: Option<&RgbaImage>,
    label_state: &mut ContourLevelLabelState,
    label_placer: &mut ContourLabelPlacer,
) {
    let segments: &[(usize, usize)] = if count == 4 {
        &[(0, 1), (2, 3)]
    } else {
        &[(0, 1)]
    };

    for &(a, b) in segments {
        let (x0, y0) = pts[a];
        let (x1, y1) = pts[b];
        if clip_mask.is_some_and(|mask| !segment_intersects_mask(mask, x0, y0, x1, y1)) {
            continue;
        }
        draw_contour_stroke(
            img,
            layout.map_x as f64 + x0,
            layout.map_y as f64 + y0,
            layout.map_x as f64 + x1,
            layout.map_y as f64 + y1,
            overlay.color,
            contour_level_width(overlay, level_index),
            overlay.pattern,
            map_box(layout),
        );
        maybe_place_contour_label(
            layout,
            overlay,
            level_index,
            level,
            x0,
            y0,
            x1,
            y1,
            label_state,
            label_placer,
            clip_mask,
        );
    }
}

fn build_contour_buckets(
    overlay: &ContourOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    cell_step: usize,
) -> Vec<Vec<u32>> {
    build_contour_buckets_at(overlay, &overlay.levels, pixel_points, cell_step)
}

/// The grid cells each of `levels` (sorted, finite) crosses.
fn build_contour_buckets_at(
    overlay: &ContourOverlay,
    levels: &[f64],
    pixel_points: Option<&[Option<(f32, f32)>]>,
    cell_step: usize,
) -> Vec<Vec<u32>> {
    let n_levels = levels.len();
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); n_levels];
    if n_levels == 0 {
        return buckets;
    }
    let cell_step = cell_step.max(1);
    let rows: Vec<usize> = (0..overlay.ny.saturating_sub(cell_step))
        .step_by(cell_step)
        .collect();
    if rows.is_empty() {
        return buckets;
    }
    let nx_end = overlay.nx.saturating_sub(cell_step);
    let band_rows = (rows.len() / (rayon::current_num_threads() * 2).max(1)).clamp(8, 64);
    let scan_band = |row_slice: &[usize]| -> Vec<Vec<u32>> {
        let mut local: Vec<Vec<u32>> = vec![Vec::new(); n_levels];
        for &j in row_slice {
            let row_base = j * overlay.nx;
            for i in (0..nx_end).step_by(cell_step) {
                let base = row_base + i;
                if let Some(points) = pixel_points {
                    if !matches!(
                        (
                            points[base],
                            points[base + cell_step],
                            points[base + cell_step * overlay.nx + cell_step],
                            points[base + cell_step * overlay.nx]
                        ),
                        (Some(_), Some(_), Some(_), Some(_))
                    ) {
                        continue;
                    }
                }

                let Some((min_v, max_v)) = finite_minmax_4(
                    overlay.data[base],
                    overlay.data[base + cell_step],
                    overlay.data[base + cell_step * overlay.nx + cell_step],
                    overlay.data[base + cell_step * overlay.nx],
                ) else {
                    continue;
                };

                let lo = lower_bound(levels, min_v);
                let hi = upper_bound(levels, max_v);
                if lo >= hi {
                    continue;
                }

                let cell_id = base as u32;
                for bucket in &mut local[lo..hi] {
                    bucket.push(cell_id);
                }
            }
        }
        local
    };
    if rayon::current_num_threads() <= 1 || rows.len() <= band_rows || nx_end < 64 {
        return scan_band(&rows);
    }
    use rayon::prelude::*;
    let mut partials: Vec<Vec<Vec<u32>>> = rows.par_chunks(band_rows).map(scan_band).collect();
    if partials.is_empty() {
        return buckets;
    }
    // Reuse band 0's Vecs directly and merge one level at a time, freeing each
    // band's level buffer immediately so peak live capacity never holds two
    // complete copies of every level simultaneously.
    let mut partials_iter = partials.into_iter();
    let mut merged = partials_iter.next().unwrap();
    let mut rest: Vec<Vec<Vec<u32>>> = partials_iter.collect();
    for level in 0..n_levels {
        let extra: usize = rest.iter().map(|p| p[level].len()).sum();
        if extra == 0 {
            continue;
        }
        merged[level].reserve_exact(extra);
        for p in &mut rest {
            let chunk = std::mem::take(&mut p[level]);
            merged[level].extend_from_slice(&chunk);
        }
    }
    merged
}

fn draw_contours_bucketed(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &ContourOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
    label_placer: &mut ContourLabelPlacer,
    cell_step: usize,
) -> ContourDrawTiming {
    let mut timing = ContourDrawTiming::default();
    let bucket_start = Instant::now();
    let buckets = build_contour_buckets(overlay, pixel_points, cell_step);
    timing.bucket_ms = bucket_start.elapsed().as_millis();

    for (level_index, &level) in overlay.levels.iter().enumerate() {
        let mut label_state = ContourLevelLabelState::new(overlay.labels, layout);
        for &base in &buckets[level_index] {
            let Some((pts, count, cell_extent)) = contour_cell_intersections(
                layout,
                overlay,
                pixel_points,
                base as usize,
                cell_step,
                level,
            ) else {
                continue;
            };
            label_state.cell_extent_px = cell_extent;
            timing.segment_count =
                timing
                    .segment_count
                    .saturating_add(if count == 4 { 2 } else { 1 });
            draw_contour_segments(
                img,
                layout,
                overlay,
                level_index,
                level,
                &pts,
                count,
                clip_mask,
                &mut label_state,
                label_placer,
            );
        }
    }
    timing
}

fn draw_contours_legacy(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &ContourOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
    label_placer: &mut ContourLabelPlacer,
    cell_step: usize,
) -> ContourDrawTiming {
    let mut timing = ContourDrawTiming::default();
    let cell_step = cell_step.max(1);
    for (level_index, &level) in overlay.levels.iter().enumerate() {
        let mut label_state = ContourLevelLabelState::new(overlay.labels, layout);
        for j in (0..overlay.ny.saturating_sub(cell_step)).step_by(cell_step) {
            let row_base = j * overlay.nx;
            for i in (0..overlay.nx.saturating_sub(cell_step)).step_by(cell_step) {
                let base = row_base + i;
                let Some((pts, count, cell_extent)) = contour_cell_intersections(
                    layout,
                    overlay,
                    pixel_points,
                    base,
                    cell_step,
                    level,
                ) else {
                    continue;
                };
                label_state.cell_extent_px = cell_extent;
                timing.segment_count =
                    timing
                        .segment_count
                        .saturating_add(if count == 4 { 2 } else { 1 });

                draw_contour_segments(
                    img,
                    layout,
                    overlay,
                    level_index,
                    level,
                    &pts,
                    count,
                    clip_mask,
                    &mut label_state,
                    label_placer,
                );
            }
        }
    }
    timing
}

fn draw_contours(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &ContourOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
    label_placer: &mut ContourLabelPlacer,
) -> ContourDrawTiming {
    if overlay.nx < 2 || overlay.ny < 2 {
        return ContourDrawTiming::default();
    }

    let cell_step = contour_render_cell_step(overlay, layout);
    if levels_are_sorted_finite(&overlay.levels) && overlay.data.len() <= u32::MAX as usize {
        if let Some(rules) = overlay.rules {
            return draw_ruled_contours(img, layout, overlay, rules, pixel_points, clip_mask, label_placer, cell_step);
        }
        draw_contours_bucketed(
            img,
            layout,
            overlay,
            pixel_points,
            clip_mask,
            label_placer,
            cell_step,
        )
    } else {
        draw_contours_legacy(
            img,
            layout,
            overlay,
            pixel_points,
            clip_mask,
            label_placer,
            cell_step,
        )
    }
}

/// A level counts as a line in view when what is seen of it is at least this
/// share of the map's shorter side: a line that only nicks a corner is not one.
const CONTOUR_IN_VIEW_SHARE: f64 = 0.1;

/// One piece of a contour line in view, its ends in map pixels.
struct ContourPiece {
    level_index: usize,
    a: (f64, f64),
    b: (f64, f64),
    cell_extent_px: f64,
}

impl ContourPiece {
    fn center(&self) -> (f64, f64) {
        ((self.a.0 + self.b.0) * 0.5, (self.a.1 + self.b.1) * 0.5)
    }

    fn length(&self) -> f64 {
        (self.b.0 - self.a.0).hypot(self.b.1 - self.a.1)
    }
}

/// The kilometres of ground the map's shorter side shows, from the middle value of `spans_km` per pixel: the grid and
/// the view alone, so the same for every hour of a run.
fn view_short_side_km(layout: &Layout, overlay: &ContourOverlay, pixel_points: Option<&[Option<(f32, f32)>]>) -> Option<f64> {
    let (w, h) = (layout.map_w as f64, layout.map_h as f64);
    let at = |k: usize| match pixel_points {
        Some(points) => points[k].map(|p| (f64::from(p.0), f64::from(p.1))),
        None => Some(grid_to_pixel((k % overlay.nx) as f64, (k / overlay.nx) as f64, overlay.nx, overlay.ny, layout)),
    };
    let mut scales: Vec<f64> = overlay
        .spans_km
        .iter()
        .filter_map(|&(a, b, km)| {
            let (a, b) = (at(a)?, at(b)?);
            let px = point_distance(a, b);
            (px > 0.0 && a.0 >= 0.0 && a.1 >= 0.0 && a.0 <= w && a.1 <= h).then_some(km / px)
        })
        .collect();
    scales.sort_by(f64::total_cmp);
    scales.get(scales.len() / 2).map(|km_per_px| km_per_px * w.min(h))
}

/// The levels a map draws under `rules`, their major spacing, and whether it is a wide map. The field is not read.
fn ruled_levels(
    layout: &Layout,
    overlay: &ContourOverlay,
    rules: crate::request::ContourRules,
    pixel_points: Option<&[Option<(f32, f32)>]>,
) -> (Vec<f64>, Option<usize>, bool) {
    let view_km = view_short_side_km(layout, overlay, pixel_points);
    let wide = rules.wide_from_km > 0 && view_km.is_some_and(|km| km >= f64::from(rules.wide_from_km));
    let mut levels = overlay.levels.clone();
    let mut major_every = overlay.major_every;
    if wide {
        levels = levels.into_iter().step_by(rules.wide_every.max(1)).collect();
    }
    for below in rules.halve_below_km {
        if view_km.is_some_and(|km| km < f64::from(below)) {
            levels = halved_levels(&levels);
            // A halved level sits between two of the layer's own: the same lines stay the major ones.
            major_every = Some(major_every.filter(|every| *every > 0).unwrap_or(1).saturating_mul(2));
        }
    }
    (levels, major_every, wide)
}

/// Where the lines of four levels or more stand closer than `gap_px`, keep every second level's, or every fourth's, up
/// to every sixteenth's. The closeness is the ink of the neighbourhood, about ten gaps across, so a line stops where
/// its neighbours crowd it; a line neither breaks for a few pixels nor leaves a few behind.
fn thin_packed_lines(layout: &Layout, pieces: &mut Vec<ContourPiece>, gap_px: f64) {
    if !(gap_px > 0.0) || pieces.is_empty() {
        return;
    }
    let side = 2.0 * gap_px;
    let (nx, ny) = (
        (layout.map_w as f64 / side).ceil().max(1.0) as usize,
        (layout.map_h as f64 / side).ceil().max(1.0) as usize,
    );
    let block = |p: (f64, f64)| (((p.0 / side).max(0.0) as usize).min(nx - 1), ((p.1 / side).max(0.0) as usize).min(ny - 1));
    let mut ink = vec![0.0f64; nx * ny];
    let mut levels = vec![0u128; nx * ny];
    for piece in pieces.iter() {
        let (i, j) = block(piece.center());
        ink[j * nx + i] += piece.length();
        levels[j * nx + i] |= 1u128 << (piece.level_index % 128);
    }
    // Lines per pixel about each block, where enough levels meet to crowd each other.
    const WEIGHTS: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    let mut close = vec![0.0f64; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let (mut length, mut weight, mut seen) = (0.0, 0.0, 0u128);
            for jj in j.saturating_sub(2)..=(j + 2).min(ny - 1) {
                for ii in i.saturating_sub(2)..=(i + 2).min(nx - 1) {
                    let w = WEIGHTS[jj + 2 - j] * WEIGHTS[ii + 2 - i];
                    length += w * ink[jj * nx + ii];
                    weight += w;
                    seen |= levels[jj * nx + ii];
                }
            }
            if seen.count_ones() >= 4 {
                close[j * nx + i] = length / (weight * side * side);
            }
        }
    }
    let at = |p: (f64, f64)| {
        let (x, y) = ((p.0 / side - 0.5).clamp(0.0, (nx - 1) as f64), (p.1 / side - 0.5).clamp(0.0, (ny - 1) as f64));
        let (i, j) = (x as usize, y as usize);
        let (fx, fy) = (x - i as f64, y - j as f64);
        let (i1, j1) = ((i + 1).min(nx - 1), (j + 1).min(ny - 1));
        (close[j * nx + i] * (1.0 - fx) + close[j * nx + i1] * fx) * (1.0 - fy)
            + (close[j1 * nx + i] * (1.0 - fx) + close[j1 * nx + i1] * fx) * fy
    };
    let mut kept: Vec<bool> = pieces
        .iter()
        .map(|piece| {
            let lines_per_px = at(piece.center());
            let mut every = 1usize;
            while every < 16 && lines_per_px * gap_px > every as f64 {
                every *= 2;
            }
            piece.level_index % every == 0
        })
        .collect();
    if kept.iter().all(|kept| *kept) {
        return;
    }
    flip_short_runs(pieces, &mut kept, 10.0 * gap_px);
    let mut kept = kept.into_iter();
    pieces.retain(|_| kept.next().unwrap_or(true));
}

/// Keep each dropped run of a line shorter than `least_px` between kept ones, then drop each kept run as short that
/// touches a dropped one.
fn flip_short_runs(pieces: &[ContourPiece], kept: &mut [bool], least_px: f64) {
    fn root(parent: &mut [usize], mut k: usize) -> usize {
        while parent[k] != k {
            parent[k] = parent[parent[k]];
            k = parent[k];
        }
        k
    }
    // Two cells give the crossing of their shared edge to a rounding error.
    let end = |level: usize, p: (f64, f64)| (level, (p.0 * 8.0).round() as i64, (p.1 * 8.0).round() as i64);
    for run_of in [false, true] {
        let mut parent: Vec<usize> = (0..pieces.len()).collect();
        let mut first: HashMap<(usize, i64, i64), usize> = HashMap::new();
        let mut others: std::collections::HashSet<(usize, i64, i64)> = std::collections::HashSet::new();
        for (k, piece) in pieces.iter().enumerate() {
            for p in [piece.a, piece.b] {
                let key = end(piece.level_index, p);
                if kept[k] != run_of {
                    others.insert(key);
                } else if let Some(&other) = first.get(&key) {
                    let (a, b) = (root(&mut parent, other), root(&mut parent, k));
                    parent[a] = b;
                } else {
                    first.insert(key, k);
                }
            }
        }
        let mut length = vec![0.0f64; pieces.len()];
        let mut touches = vec![false; pieces.len()];
        for (k, piece) in pieces.iter().enumerate().filter(|(k, _)| kept[*k] == run_of) {
            let run = root(&mut parent, k);
            length[run] += piece.length();
            touches[run] |= [piece.a, piece.b].iter().any(|p| others.contains(&end(piece.level_index, *p)));
        }
        let short: Vec<usize> = (0..pieces.len())
            .filter(|k| kept[*k] == run_of)
            .filter(|k| {
                let run = root(&mut parent, *k);
                touches[run] && length[run] < least_px
            })
            .collect();
        for k in short {
            kept[k] = !run_of;
        }
    }
}

/// Which of a level's crossed cells (grid indices, ascending) belong to a closed ring smaller than `least_px` both
/// ways. One that reaches the grid's edge is no ring.
fn small_ring_cells(overlay: &ContourOverlay, cells: &[u32], boxes: &[Option<[f64; 4]>], cell_step: usize, least_px: f64) -> Vec<bool> {
    fn root(parent: &mut [usize], mut k: usize) -> usize {
        while parent[k] != k {
            parent[k] = parent[parent[k]];
            k = parent[k];
        }
        k
    }
    let nx = overlay.nx;
    let mut parent: Vec<usize> = (0..cells.len()).collect();
    for (k, &cell) in cells.iter().enumerate() {
        // A line goes from cell to cell across a shared side: the one to the left and the one a row before.
        let cell = cell as usize;
        let left = (cell % nx >= cell_step).then(|| cell - cell_step);
        for before in [left, cell.checked_sub(cell_step * nx)].into_iter().flatten() {
            if let Ok(other) = cells[..k].binary_search(&(before as u32)) {
                let (a, b) = (root(&mut parent, k), root(&mut parent, other));
                parent[a] = b;
            }
        }
    }
    let mut spans = vec![[f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY]; cells.len()];
    let mut open = vec![false; cells.len()];
    for (k, &cell) in cells.iter().enumerate() {
        let r = root(&mut parent, k);
        let (i, j) = (cell as usize % nx, cell as usize / nx);
        open[r] |= i == 0 || j == 0 || i + 2 * cell_step >= nx || j + 2 * cell_step >= overlay.ny;
        if let Some(b) = boxes[k] {
            spans[r] = [spans[r][0].min(b[0]), spans[r][1].min(b[1]), spans[r][2].max(b[2]), spans[r][3].max(b[3])];
        }
    }
    (0..cells.len())
        .map(|k| {
            let r = root(&mut parent, k);
            !open[r] && spans[r][2] - spans[r][0] < least_px && spans[r][3] - spans[r][1] < least_px
        })
        .collect()
}

/// The pieces of `levels`' lines that are in view, level by level, without the rings too small to read.
fn contour_pieces_in_view(
    layout: &Layout,
    overlay: &ContourOverlay,
    levels: &[f64],
    least_ring_px: f64,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
    cell_step: usize,
) -> Vec<ContourPiece> {
    let (w, h) = (layout.map_w as f64, layout.map_h as f64);
    let on_map = |p: (f64, f64)| p.0 >= 0.0 && p.1 >= 0.0 && p.0 <= w && p.1 <= h;
    let mut pieces = Vec::new();
    let buckets = build_contour_buckets_at(overlay, levels, pixel_points, cell_step);
    for (level_index, (&level, cells)) in levels.iter().zip(&buckets).enumerate() {
        let crossings: Vec<_> = cells
            .iter()
            .map(|&base| contour_cell_intersections(layout, overlay, pixel_points, base as usize, cell_step, level))
            .collect();
        let boxes: Vec<Option<[f64; 4]>> = crossings
            .iter()
            .map(|crossing| {
                crossing.as_ref().map(|(pts, count, _)| {
                    pts[..*count].iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| {
                        [b[0].min(p.0), b[1].min(p.1), b[2].max(p.0), b[3].max(p.1)]
                    })
                })
            })
            .collect();
        let small = small_ring_cells(overlay, cells, &boxes, cell_step, least_ring_px);
        for (crossing, small) in crossings.into_iter().zip(small) {
            let Some((pts, count, cell_extent_px)) = crossing.filter(|_| !small) else {
                continue;
            };
            let ends: &[(usize, usize)] = if count == 4 { &[(0, 1), (2, 3)] } else { &[(0, 1)] };
            for &(i, j) in ends {
                let (a, b) = (pts[i], pts[j]);
                if (on_map(a) || on_map(b))
                    && clip_mask.is_none_or(|mask| segment_intersects_mask(mask, a.0, a.1, b.0, b.1))
                {
                    pieces.push(ContourPiece { level_index, a, b, cell_extent_px });
                }
            }
        }
    }
    pieces
}

/// How many levels show as a line among `pieces` ([`CONTOUR_IN_VIEW_SHARE`]).
fn contour_lines_in_view(layout: &Layout, levels: usize, pieces: &[ContourPiece]) -> usize {
    let mut seen = vec![0.0f64; levels];
    for piece in pieces {
        seen[piece.level_index] += piece.length();
    }
    let least = CONTOUR_IN_VIEW_SHARE * layout.map_w.min(layout.map_h) as f64;
    seen.into_iter().filter(|length| *length >= least).count()
}

/// Draw a contour layer that has [`crate::request::ContourRules`]: the
/// interval the view gives, every line's casing under every line, and the
/// labels.
#[allow(clippy::too_many_arguments)]
fn draw_ruled_contours(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &ContourOverlay,
    rules: crate::request::ContourRules,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
    label_placer: &mut ContourLabelPlacer,
    cell_step: usize,
) -> ContourDrawTiming {
    let start = Instant::now();
    let (levels, major_every, wide) = ruled_levels(layout, overlay, rules, pixel_points);
    let least_ring_px = f64::from(rules.min_ring_px);
    let mut pieces = contour_pieces_in_view(layout, overlay, &levels, least_ring_px, pixel_points, clip_mask, cell_step);
    if !wide {
        thin_packed_lines(layout, &mut pieces, f64::from(rules.min_gap_px));
    }
    let lines = contour_lines_in_view(layout, levels.len(), &pieces);
    let mut timing = ContourDrawTiming::default();
    timing.bucket_ms = start.elapsed().as_millis();
    timing.segment_count = pieces.len() as u64;

    let map = map_box(layout);
    let mut stroke = |piece: &ContourPiece, color: Rgba, width: u32| {
        let (ox, oy) = (layout.map_x as f64, layout.map_y as f64);
        draw::draw_line_aa_width_in(
            img,
            (ox + piece.a.0, oy + piece.a.1),
            (ox + piece.b.0, oy + piece.b.1),
            color,
            width,
            map,
        );
    };
    let width_of = |major_every: Option<usize>, level_index: usize| {
        match (wide, contour_level_is_major(major_every, level_index)) {
            (false, _) => contour_level_width_every(overlay, major_every, level_index),
            (true, false) => rules.wide_widths.0.max(1),
            (true, true) => rules.wide_widths.1.max(1),
        }
    };
    // Every casing before every line: a line is never cut by its neighbour's casing.
    if rules.casing_px > 0 && !wide {
        let casing = Rgba { a: 255, ..layout.halo };
        for piece in &pieces {
            let width = width_of(major_every, piece.level_index);
            stroke(piece, casing, width.saturating_add(rules.casing_px.saturating_mul(2)));
        }
    }
    let ink = Rgba { a: 255, ..overlay.color };
    for piece in &pieces {
        stroke(piece, ink, width_of(major_every, piece.level_index));
    }

    if overlay.labels {
        let label_every = if lines <= rules.label_all_up_to { 1 } else { major_every.unwrap_or(1).max(1) };
        place_ruled_labels(layout, overlay.color, &levels, label_every, rules, &mut pieces, label_placer, clip_mask);
    }
    timing
}

/// `levels` with a level halfway between each two.
fn halved_levels(levels: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(levels.len().saturating_mul(2));
    for (index, &level) in levels.iter().enumerate() {
        if index > 0 {
            out.push((levels[index - 1] + level) * 0.5);
        }
        out.push(level);
    }
    out
}

/// The labels of a layer drawn under rules: each labelled level's first label
/// near the middle of what is seen of its line, further ones (as many and as
/// far apart as [`mark_rules`] gives) toward its ends.  Where none of that
/// finds room, one label is set as near to a line as it fits.
#[allow(clippy::too_many_arguments)]
fn place_ruled_labels(
    layout: &Layout,
    color: Rgba,
    levels: &[f64],
    label_every: usize,
    rules: crate::request::ContourRules,
    pieces: &mut [ContourPiece],
    label_placer: &mut ContourLabelPlacer,
    clip_mask: Option<&RgbaImage>,
) {
    const ALONG: [f64; 3] = [0.5, 1.0 / 6.0, 5.0 / 6.0];
    // As one set, so that a quarter step says 80.25 and not 80.2.
    let texts = text::format_tick_labels(levels);
    let mut placed = 0usize;
    for level_pieces in pieces.chunk_by_mut(|a, b| a.level_index == b.level_index) {
        let level_index = level_pieces[0].level_index;
        if level_index % label_every != 0 {
            continue;
        }
        // Along the line as the map shows it: across for a line that runs mostly across, down for one that runs down.
        let span = |axis: fn((f64, f64)) -> f64| {
            let (lo, hi) = level_pieces
                .iter()
                .map(|piece| axis(piece.center()))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
            hi - lo
        };
        let axis: fn((f64, f64)) -> f64 = if span(|p| p.0) >= span(|p| p.1) { |p| p.0 } else { |p| p.1 };
        level_pieces.sort_by(|a, b| axis(a.center()).total_cmp(&axis(b.center())));
        let count = level_pieces.len();
        let mut state = ContourLevelLabelState::new(true, layout);
        for along in ALONG {
            let from = ((count as f64 * along) as usize).min(count - 1);
            // Outward from that place, a sixth of the line each way.
            let found = (0..=count / 6 + 1)
                .flat_map(|step| [from.checked_sub(step), from.checked_add(step).filter(|at| *at < count)])
                .flatten()
                .find(|at| {
                    let piece = &level_pieces[*at];
                    let center = piece.center();
                    piece.length() > contour_label_min_segment_px(piece.cell_extent_px)
                        && state.can_try_at(center)
                        && place_contour_label_at(layout, color, &texts[level_index], true, center, label_placer, clip_mask)
                });
            if let Some(at) = found {
                state.record(level_pieces[at].center());
                placed += 1;
            }
        }
    }
    if placed > 0 || !rules.always_label || pieces.is_empty() {
        return;
    }
    // No label fitted on a line: the least move toward the middle of the map that gives one room.
    let middle = (layout.map_w as f64 * 0.5, layout.map_h as f64 * 0.5);
    let every = (pieces.len() / 200).max(1);
    for step in 0..=20 {
        let move_by = step as f64 / 20.0;
        for piece in pieces.iter().step_by(every) {
            let at = piece.center();
            let center = (at.0 + (middle.0 - at.0) * move_by, at.1 + (middle.1 - at.1) * move_by);
            if place_contour_label_at(layout, color, &texts[piece.level_index], true, center, label_placer, clip_mask) {
                return;
            }
        }
    }
}

fn contour_render_cell_step(overlay: &ContourOverlay, layout: &Layout) -> usize {
    let _ = (overlay, layout);
    std::env::var("RUSTWX_CONTOUR_CELL_STEP")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 8)
}

fn extrema_analysis_stride(nx: usize, ny: usize) -> usize {
    let _ = (nx, ny);
    std::env::var("RUSTWX_EXTREMA_ANALYSIS_STRIDE")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 16)
}

fn extrema_analysis_grid(
    data: &[f64],
    nx: usize,
    ny: usize,
    stride: usize,
) -> (Vec<f64>, usize, usize) {
    if stride <= 1 {
        return (data.to_vec(), nx, ny);
    }

    let analysis_nx = nx.div_ceil(stride);
    let analysis_ny = ny.div_ceil(stride);
    let mut analysis = Vec::with_capacity(analysis_nx.saturating_mul(analysis_ny));
    for aj in 0..analysis_ny {
        let j0 = aj.saturating_mul(stride);
        let j1 = (j0 + stride).min(ny);
        for ai in 0..analysis_nx {
            let i0 = ai.saturating_mul(stride);
            let i1 = (i0 + stride).min(nx);
            let mut sum = 0.0;
            let mut count = 0usize;
            for j in j0..j1 {
                let row = j * nx;
                for i in i0..i1 {
                    let value = data[row + i];
                    if value.is_finite() {
                        sum += value;
                        count += 1;
                    }
                }
            }
            analysis.push(if count > 0 {
                sum / count as f64
            } else {
                f64::NAN
            });
        }
    }
    (analysis, analysis_nx, analysis_ny)
}

fn finite_box_blur(src: &[f64], nx: usize, ny: usize, radius: usize) -> Vec<f64> {
    if radius == 0 || src.len() != nx.saturating_mul(ny) {
        return src.to_vec();
    }

    let mut horizontal = vec![f64::NAN; src.len()];
    for j in 0..ny {
        let row = j * nx;
        let mut sum = 0.0;
        let mut count = 0usize;
        for i in 0..nx {
            if i == 0 {
                let right = radius.min(nx.saturating_sub(1));
                for ii in 0..=right {
                    let value = src[row + ii];
                    if value.is_finite() {
                        sum += value;
                        count += 1;
                    }
                }
            } else {
                if i > radius {
                    let value = src[row + i - radius - 1];
                    if value.is_finite() {
                        sum -= value;
                        count = count.saturating_sub(1);
                    }
                }
                let add = i + radius;
                if add < nx {
                    let value = src[row + add];
                    if value.is_finite() {
                        sum += value;
                        count += 1;
                    }
                }
            }
            if count > 0 {
                horizontal[row + i] = sum / count as f64;
            }
        }
    }

    let mut blurred = vec![f64::NAN; src.len()];
    for i in 0..nx {
        let mut sum = 0.0;
        let mut count = 0usize;
        for j in 0..ny {
            if j == 0 {
                let bottom = radius.min(ny.saturating_sub(1));
                for jj in 0..=bottom {
                    let value = horizontal[jj * nx + i];
                    if value.is_finite() {
                        sum += value;
                        count += 1;
                    }
                }
            } else {
                if j > radius {
                    let value = horizontal[(j - radius - 1) * nx + i];
                    if value.is_finite() {
                        sum -= value;
                        count = count.saturating_sub(1);
                    }
                }
                let add = j + radius;
                if add < ny {
                    let value = horizontal[add * nx + i];
                    if value.is_finite() {
                        sum += value;
                        count += 1;
                    }
                }
            }
            if count > 0 {
                blurred[j * nx + i] = sum / count as f64;
            }
        }
    }

    blurred
}

fn sliding_extrema_line(input: &[f64], radius: usize, output: &mut [f64], want_max: bool) {
    debug_assert_eq!(input.len(), output.len());
    if input.is_empty() {
        return;
    }

    let mut deque: VecDeque<usize> = VecDeque::new();
    let mut next_right = 0usize;
    for center in 0..input.len() {
        let right = center.saturating_add(radius).min(input.len() - 1);
        while next_right <= right {
            let value = input[next_right];
            if value.is_finite() {
                while let Some(&back) = deque.back() {
                    let back_value = input[back];
                    let discard_back = if want_max {
                        back_value <= value
                    } else {
                        back_value >= value
                    };
                    if discard_back {
                        deque.pop_back();
                    } else {
                        break;
                    }
                }
                deque.push_back(next_right);
            }
            next_right += 1;
        }

        let left = center.saturating_sub(radius);
        while deque.front().is_some_and(|&front| front < left) {
            deque.pop_front();
        }

        output[center] = deque.front().map(|&front| input[front]).unwrap_or(f64::NAN);
    }
}

fn sliding_window_extrema(
    src: &[f64],
    nx: usize,
    ny: usize,
    radius: usize,
    want_max: bool,
) -> Vec<f64> {
    if radius == 0 || src.len() != nx.saturating_mul(ny) {
        return src.to_vec();
    }

    let mut horizontal = vec![f64::NAN; src.len()];
    for j in 0..ny {
        let row = j * nx;
        sliding_extrema_line(
            &src[row..row + nx],
            radius,
            &mut horizontal[row..row + nx],
            want_max,
        );
    }

    let mut output = vec![f64::NAN; src.len()];
    let mut column = vec![f64::NAN; ny];
    let mut filtered = vec![f64::NAN; ny];
    for i in 0..nx {
        for j in 0..ny {
            column[j] = horizontal[j * nx + i];
        }
        sliding_extrema_line(&column, radius, &mut filtered, want_max);
        for j in 0..ny {
            output[j * nx + i] = filtered[j];
        }
    }

    output
}

fn percentile_pair(values: &[f64], low_percent: usize, high_percent: usize) -> Option<(f64, f64)> {
    let mut finite: Vec<f64> = values.iter().filter(|v| v.is_finite()).copied().collect();
    if finite.is_empty() {
        return None;
    }

    let low_idx = finite.len().saturating_mul(low_percent) / 100;
    finite.select_nth_unstable_by(low_idx, |left, right| left.total_cmp(right));
    let low = finite[low_idx];

    let high_idx = finite.len().saturating_mul(high_percent) / 100;
    finite.select_nth_unstable_by(high_idx, |left, right| left.total_cmp(right));
    let high = finite[high_idx];
    Some((low, high))
}

/// The H and L marks a contour layer shows on this picture, chosen before any contour label is placed, so that the
/// labels keep clear of them.
fn extrema_marks(
    layout: &Layout,
    overlay: &ContourOverlay,
    contour_index: usize,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
) -> Vec<ExtremaMark> {
    let source_ny = overlay.ny;
    let source_nx = overlay.nx;
    let source_data = &overlay.data;
    let analysis_stride = extrema_analysis_stride(source_nx, source_ny);
    let wide = wide_extrema(layout, overlay, pixel_points);
    let candidates = match &wide {
        Some(marks) if analysis_stride == 1 => Some(marks.clone()),
        _ => extrema_candidates_strided(source_data, source_nx, source_ny, analysis_stride),
    };
    let Some((highs, lows)) = candidates else {
        return Vec::new();
    };
    let spacing = ExtremaSpacing::of(layout, wide.is_some());

    // Convert grid (j,i) to pixel coordinates
    let to_px = |j: usize, i: usize| -> Option<(i32, i32)> {
        let source_j = j
            .saturating_mul(analysis_stride)
            .saturating_add(analysis_stride / 2)
            .min(source_ny.saturating_sub(1));
        let source_i = i
            .saturating_mul(analysis_stride)
            .saturating_add(analysis_stride / 2)
            .min(source_nx.saturating_sub(1));
        if let Some(points) = pixel_points {
            let idx = source_j * source_nx + source_i;
            points.get(idx)?.map(|(px, py)| {
                (
                    layout.map_x as i32 + px as i32,
                    layout.map_y as i32 + py as i32,
                )
            })
        } else {
            let (px, py) = grid_to_pixel(
                source_i as f64,
                source_j as f64,
                source_nx,
                source_ny,
                layout,
            );
            Some((px as i32, py as i32))
        }
    };
    let visible_at = |px: i32, py: i32| -> bool {
        clip_mask.is_none_or(|mask| {
            mask_contains_local_pixel(
                mask,
                (px - layout.map_x as i32) as f64,
                (py - layout.map_y as i32) as f64,
            )
        })
    };
    let highs = select_extrema_labels(
        highs
            .into_iter()
            .filter_map(|(j, i, value, score)| {
                let (px, py) = to_px(j, i)?;
                visible_at(px, py).then_some(ExtremaCandidate {
                    value,
                    score,
                    px,
                    py,
                    j,
                    i,
                })
            })
            .collect(),
        true,
        spacing,
    );
    let lows = select_extrema_labels(
        lows.into_iter()
            .filter_map(|(j, i, value, score)| {
                let (px, py) = to_px(j, i)?;
                visible_at(px, py).then_some(ExtremaCandidate {
                    value,
                    score,
                    px,
                    py,
                    j,
                    i,
                })
            })
            .collect(),
        false,
        spacing,
    );
    // The marks this picture shows, in grid space (a second output gives a globe the renderer's own choice for
    // this grid: `sink::note_extrema`). With the analysis stride above 1 the place is the analysis cell's.
    let grid_of = |c: &ExtremaCandidate| {
        (
            (c.j * analysis_stride + analysis_stride / 2).min(source_ny.saturating_sub(1)),
            (c.i * analysis_stride + analysis_stride / 2).min(source_nx.saturating_sub(1)),
            c.value,
            c.score,
        )
    };
    // Deep royal blue for H, brick red for L — saturated enough to read as
    // labels but muted so they don't feel neon over colored data.
    let (h_color, l_color) = extrema_colors();
    let mut marks = highs
        .into_iter()
        .map(|point| ("H", point, h_color))
        .chain(lows.into_iter().map(|point| ("L", point, l_color)))
        .map(|(kind, point, color)| {
            (point, ExtremaMark { kind, value: point.value, px: point.px, py: point.py, side: ValueSide::Below, color })
        })
        .collect::<Vec<_>>();
    if wide.is_some() {
        // On a wide map the marks stand closer: the stronger system takes its place first, whichever kind it is, and
        // one that finds no room beside those already there is left out.
        marks.sort_by(|a, b| b.0.score.abs().total_cmp(&a.0.score.abs()));
        let mut kept: Vec<(ExtremaCandidate, ExtremaMark)> = Vec::with_capacity(marks.len());
        for (point, mark) in marks {
            if let Some(mark) = mark.placed(layout, clip_mask, kept.iter().map(|(_, other)| other)) {
                kept.push((point, mark));
            }
        }
        marks = kept;
    }
    let noted = |kind: &str| marks.iter().filter(|(_, mark)| mark.kind == kind).map(|(point, _)| grid_of(point)).collect();
    crate::sink::note_extrema(contour_index, noted("H"), noted("L"));
    marks.into_iter().map(|(_, mark)| mark).collect()
}

/// One H or L as it is drawn: its letter, its value and the pixel it stands on.
struct ExtremaMark {
    kind: &'static str,
    value: f64,
    px: i32,
    py: i32,
    side: ValueSide,
    color: Rgba,
}

/// Where a mark's value stands from its letter. Under it on every regional map; a wide map takes the first with room.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ValueSide {
    Below,
    Above,
    Right,
    Left,
}

impl ExtremaMark {
    /// The boxes of the letter and of its value. Under or over it, the pair is centred on the mark's place; beside
    /// it, the letter is.
    fn boxes(&self, layout: &Layout) -> (LabelRect, LabelRect) {
        let (letter_scale, value_scale) = extrema_marker_scales(layout);
        let letter_w = text::text_width_bold(self.kind, letter_scale) as i32;
        let letter_h = text::bold_line_height(letter_scale) as i32;
        let value_w = text::text_width(&text::format_tick(self.value), value_scale) as i32;
        let value_h = text::regular_line_height(value_scale) as i32;
        let gap = layout.text_scale.max(1) as i32;
        let top = self.py - (letter_h + gap + value_h) / 2;
        let boxed = |x: i32, w: i32, y: i32, h: i32| LabelRect { min_x: x, max_x: x + w, min_y: y, max_y: y + h };
        let (letter_x, value_x) = (self.px - letter_w / 2, self.px - value_w / 2);
        let beside = |x: i32| {
            (boxed(letter_x, letter_w, self.py - letter_h / 2, letter_h), boxed(x, value_w, self.py - value_h / 2, value_h))
        };
        match self.side {
            ValueSide::Below => (boxed(letter_x, letter_w, top, letter_h), boxed(value_x, value_w, top + letter_h + gap, value_h)),
            ValueSide::Above => (boxed(letter_x, letter_w, top + value_h + gap, letter_h), boxed(value_x, value_w, top, value_h)),
            ValueSide::Right => beside(letter_x + letter_w + 3 * gap),
            ValueSide::Left => beside(letter_x - 3 * gap - value_w),
        }
    }

    /// The mark with its value where both are on the map whole and clear of the marks already there: under the
    /// letter, over it, or beside it. At the limb of a whole globe the letter itself may need a step inward, never
    /// more than its own height. None where there is no room: a mark away from its centre misleads.
    ///
    /// THE BREAKAGE THIS PREVENTS (whole-globe pressure maps, 20 Dec 2026): a value cut by the edge of the globe; a
    /// high's value over the neighbouring low; and, to make room for the value, a low's letter 60 pixels off it.
    fn placed<'a>(mut self, layout: &Layout, clip_mask: Option<&RgbaImage>, there: impl Iterator<Item = &'a ExtremaMark>) -> Option<Self> {
        let taken: Vec<LabelRect> = there.flat_map(|mark| <[LabelRect; 2]>::from(mark.boxes(layout))).collect();
        let map = map_box(layout);
        let middle = (layout.map_x as i32 + layout.map_w as i32 / 2, layout.map_y as i32 + layout.map_h as i32 / 2);
        let start = (self.px, self.py);
        let toward = |from: i32, to: i32, by: i32| from + (to - from).signum() * by.min((to - from).abs());
        let beside = if start.0 < middle.0 { [ValueSide::Right, ValueSide::Left] } else { [ValueSide::Left, ValueSide::Right] };
        let reach = text::bold_line_height(extrema_marker_scales(layout).0) as i32;
        for step in (0..=reach).step_by(3) {
            for (dx, dy) in [(step, 0), (0, step), (step, step)] {
                (self.px, self.py) = (toward(start.0, middle.0, dx), toward(start.1, middle.1, dy));
                for side in [ValueSide::Below, ValueSide::Above, beside[0], beside[1]] {
                    self.side = side;
                    let boxes = <[LabelRect; 2]>::from(self.boxes(layout));
                    let room = boxes.iter().all(|rect| {
                        rect.min_x >= map.0 && rect.max_x <= map.2 && rect.min_y >= map.1 && rect.max_y <= map.3
                            && label_rect_inside_clip_mask(layout, *rect, 2, clip_mask)
                            && !taken.iter().any(|other| rect.padded(2).intersects(*other))
                    });
                    if room {
                        return Some(self);
                    }
                }
                if step == 0 {
                    break;
                }
            }
        }
        None
    }

    fn draw(&self, img: &mut RgbaImage, layout: &Layout) {
        let halo = Rgba { a: 230, ..layout.halo };
        let (letter_scale, value_scale) = extrema_marker_scales(layout);
        let (letter, value) = self.boxes(layout);
        draw_text_halo(img, self.kind, letter.min_x, letter.min_y, self.color, halo, 2, letter_scale, 1.0, true);
        draw_text_halo(img, &text::format_tick(self.value), value.min_x, value.min_y, self.color, halo, 2, value_scale, 1.0, false);
    }
}

/// The highs and lows of a map that shows a continent or the globe, `(row, column, value, score)` as the regional
/// search gives them: found by distance on the ground, at the field's own extrema (`crate::extrema`). None on any
/// other map.
#[allow(clippy::type_complexity)]
fn wide_extrema(
    layout: &Layout,
    overlay: &ContourOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
) -> Option<(Vec<(usize, usize, f64, f64)>, Vec<(usize, usize, f64, f64)>)> {
    let (rules, places) = (overlay.rules?, overlay.places.as_ref()?);
    let view_km = view_short_side_km(layout, overlay, pixel_points)?;
    if rules.wide_from_km == 0 || view_km < f64::from(rules.wide_from_km) {
        return None;
    }
    let km_per_px = view_km / layout.map_w.min(layout.map_h).max(1) as f64;
    let sigma_km = (12.0 * km_per_px).clamp(120.0, 220.0);
    // A system is marked that has a line of its own, whatever the levels, and stands an interval from the ground about it.
    let (levels, _, _) = ruled_levels(layout, overlay, rules, pixel_points);
    let least = levels.windows(2).map(|pair| (pair[1] - pair[0]).abs()).fold(f64::INFINITY, f64::min);
    let least = if least.is_finite() { least } else { 0.0 };
    let wanted = |m: &crate::extrema::Mark, high: bool| {
        m.stands_out >= least
            && rules.wide_marks.is_none_or(|(low, tall)| if high { m.value >= f64::from(tall) } else { m.value <= f64::from(low) })
    };
    let find = |high: bool| {
        crate::extrema::wide_marks(&overlay.data, places, high, sigma_km, least, |_| false)
        .into_iter()
        .filter(|m| wanted(m, high))
        // Ranked by how far it stands out: the selection keeps the highest score of a high, the lowest of a low.
        .map(|m| (m.j, m.i, m.value, if high { m.stands_out } else { -m.stands_out }))
        .collect::<Vec<_>>()
    };
    Some((find(true), find(false)))
}

/// How far apart the H marks, and the L marks, of a picture stand, and how many it holds.
#[derive(Debug, Clone, Copy)]
struct ExtremaSpacing {
    least_px: f64,
    most: usize,
}

impl ExtremaSpacing {
    /// A wide map has a system every few hundred pixels: its marks stand closer and grow in number with its area.
    /// `ExtremaMark::placed` keeps them off one another, so the spacing only stops two marks in one system.
    fn of(layout: &Layout, wide: bool) -> Self {
        if wide {
            let area = layout.map_w as f64 * layout.map_h as f64;
            let short = layout.map_w.min(layout.map_h) as f64;
            Self { least_px: (short * 0.085).clamp(44.0, 130.0), most: ((area / 35_000.0).round() as usize).clamp(4, 24) }
        } else {
            Self { least_px: extrema_label_min_spacing_px(layout), most: extrema_label_max_per_kind(layout) }
        }
    }
}

/// How the PNG lane spaces its contour labels and its H/L marks on a map of a given size, and the marks'
/// colours: named once here, used by the drawing below, and handed to other outputs (the data tiles write
/// them beside each contour plane, so a globe spaces the renderer's marks by the renderer's own rules on its
/// own screen).
#[derive(Debug, Clone, Copy)]
pub struct MarkRules {
    /// A level's labels: at least `max(w, h) / label_spacing_div` apart, clamped to the min and max.
    pub label_spacing_div: f64,
    pub label_spacing_min: f64,
    pub label_spacing_max: f64,
    /// A level's labels: one per `label_area_per` square pixels of map, clamped to the min and max.
    pub label_area_per: f64,
    pub label_max_min: usize,
    pub label_max_max: usize,
    /// Labels keep this many pixels between their boxes.
    pub label_pad_px: i32,
    /// H and L: at least `min(w, h) * extrema_spacing_frac` apart, clamped; one per `extrema_area_per`, clamped.
    pub extrema_spacing_frac: f64,
    pub extrema_spacing_min: f64,
    pub extrema_spacing_max: f64,
    pub extrema_area_per: f64,
    pub extrema_max_min: usize,
    pub extrema_max_max: usize,
    pub high: Rgba,
    pub low: Rgba,
}

pub fn mark_rules() -> MarkRules {
    MarkRules {
        label_spacing_div: 6.5,
        label_spacing_min: 120.0,
        label_spacing_max: 240.0,
        label_area_per: 430_000.0,
        label_max_min: 1,
        label_max_max: 3,
        label_pad_px: 4,
        extrema_spacing_frac: 0.24,
        extrema_spacing_min: 170.0,
        extrema_spacing_max: 280.0,
        extrema_area_per: 450_000.0,
        extrema_max_min: 2,
        extrema_max_max: 3,
        // Deep royal blue for H, brick red for L: saturated enough to read as labels but muted so they don't
        // feel neon over coloured data.
        high: Rgba::new(24, 84, 168),
        low: Rgba::new(176, 46, 42),
    }
}

fn extrema_colors() -> (Rgba, Rgba) {
    let r = mark_rules();
    (r.high, r.low)
}

/// The H and L candidates the PNG lane's extrema pass finds on a grid, in grid space and before its spacing on
/// a picture: `(row, column, value, smoothed score)`, highs then lows. `None` where the grid is too small.
pub fn contour_extrema_candidates(data: &[f64], nx: usize, ny: usize) -> Option<(Vec<(usize, usize, f64, f64)>, Vec<(usize, usize, f64, f64)>)> {
    extrema_candidates_strided(data, nx, ny, 1)
}

#[allow(clippy::type_complexity)]
fn extrema_candidates_strided(
    source_data: &[f64],
    source_nx: usize,
    source_ny: usize,
    analysis_stride: usize,
) -> Option<(Vec<(usize, usize, f64, f64)>, Vec<(usize, usize, f64, f64)>)> {
    let (analysis_data, nx, ny) =
        extrema_analysis_grid(source_data, source_nx, source_ny, analysis_stride);
    if nx < 3 || ny < 3 {
        return None;
    }
    let data = &analysis_data;

    // Box-blur smoothing (3 passes ≈ Gaussian sigma~3)
    let mut smoothed = data.clone();
    let r = 5usize.min(ny / 4).min(nx / 4).max(1);
    for _ in 0..3 {
        smoothed = finite_box_blur(&smoothed, nx, ny, r);
    }

    // Find local extrema
    let source_window = (source_ny / 10).max(10).min(30);
    let window = source_window.div_ceil(analysis_stride).max(2).min(30);
    let edge = ((source_ny / 15).max(8)).div_ceil(analysis_stride).max(1);
    if nx <= edge.saturating_mul(2) || ny <= edge.saturating_mul(2) {
        return None;
    }
    let local_max = sliding_window_extrema(&smoothed, nx, ny, window, true);
    let local_min = sliding_window_extrema(&smoothed, nx, ny, window, false);
    let Some((p20, p90)) = percentile_pair(data, 20, 90) else {
        return None;
    };
    let mut highs: Vec<(usize, usize, f64, f64)> = Vec::new();
    let mut lows: Vec<(usize, usize, f64, f64)> = Vec::new();

    for j in edge..(ny - edge) {
        for i in edge..(nx - edge) {
            let idx = j * nx + i;
            let val = smoothed[j * nx + i];
            if !val.is_finite() {
                continue;
            }
            let raw_value = data[idx];
            if raw_value > p90 && val == local_max[idx] {
                highs.push((j, i, raw_value, val));
            }
            if raw_value < p20 && val == local_min[idx] {
                lows.push((j, i, raw_value, val));
            }
        }
    }
    // Each mark at the field's own extremum, with its value there: the smoothed field's can lie cells away, and the
    // number printed there was not the low's.
    for (marks, high) in [(&mut highs, true), (&mut lows, false)] {
        for mark in marks.iter_mut() {
            let (j, i) = crate::extrema::own_extremum(data, nx, ny, mark.0, mark.1, 2 * r, high);
            (mark.0, mark.1, mark.2) = (j, i, data[j * nx + i]);
        }
        let mut seen = std::collections::HashSet::new();
        marks.retain(|mark| seen.insert((mark.0, mark.1)));
    }
    Some((highs, lows))
}

#[derive(Debug, Clone, Copy)]
struct ExtremaCandidate {
    value: f64,
    score: f64,
    px: i32,
    py: i32,
    /// The candidate's analysis cell (row, column).
    j: usize,
    i: usize,
}

fn select_extrema_labels(
    mut candidates: Vec<ExtremaCandidate>,
    high: bool,
    spacing: ExtremaSpacing,
) -> Vec<ExtremaCandidate> {
    if high {
        candidates.sort_by(|left, right| right.score.total_cmp(&left.score));
    } else {
        candidates.sort_by(|left, right| left.score.total_cmp(&right.score));
    }

    let min_spacing_sq = spacing.least_px * spacing.least_px;
    let max_labels = spacing.most;
    let mut selected = Vec::with_capacity(max_labels);
    for candidate in candidates {
        if selected.iter().all(|kept: &ExtremaCandidate| {
            let dx = (candidate.px - kept.px) as f64;
            let dy = (candidate.py - kept.py) as f64;
            dx * dx + dy * dy >= min_spacing_sq
        }) {
            selected.push(candidate);
            if selected.len() >= max_labels {
                break;
            }
        }
    }
    selected
}

fn extrema_label_min_spacing_px(layout: &Layout) -> f64 {
    let r = mark_rules();
    (layout.map_w.min(layout.map_h) as f64 * r.extrema_spacing_frac).clamp(r.extrema_spacing_min, r.extrema_spacing_max)
}

fn extrema_label_max_per_kind(layout: &Layout) -> usize {
    let area = layout.map_w as f64 * layout.map_h as f64;
    let r = mark_rules();
    ((area / r.extrema_area_per).round() as usize).clamp(r.extrema_max_min, r.extrema_max_max)
}

fn extrema_marker_scales(layout: &Layout) -> (u32, u32) {
    (layout.text_scale.max(1).saturating_add(1).min(4), layout.text_scale.max(1).min(3))
}

fn draw_streamlines(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &StreamlineOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
) {
    if overlay.nx < 2 || overlay.ny < 2 {
        return;
    }

    let sx = overlay.stride_x.max(1);
    let sy = overlay.stride_y.max(1);
    let start_i = (sx / 2).min(overlay.nx.saturating_sub(1));
    let start_j = (sy / 2).min(overlay.ny.saturating_sub(1));

    for j in (start_j..overlay.ny).step_by(sy) {
        for i in (start_i..overlay.nx).step_by(sx) {
            let seed_i = i as f64;
            let seed_j = j as f64;
            draw_streamline_direction(
                img,
                layout,
                overlay,
                pixel_points,
                clip_mask,
                seed_i,
                seed_j,
                1.0,
            );
            draw_streamline_direction(
                img,
                layout,
                overlay,
                pixel_points,
                clip_mask,
                seed_i,
                seed_j,
                -1.0,
            );
        }
    }
}

fn draw_streamline_direction(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &StreamlineOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
    seed_i: f64,
    seed_j: f64,
    direction: f64,
) {
    let mut i = seed_i;
    let mut j = seed_j;
    let Some(mut prev) =
        grid_coord_to_canvas_pixel(i, j, overlay.nx, overlay.ny, layout, pixel_points)
    else {
        return;
    };

    for _ in 0..overlay.max_steps {
        let Some((u, v)) =
            sample_vector_bilinear(&overlay.u, &overlay.v, overlay.nx, overlay.ny, i, j)
        else {
            break;
        };
        let speed = (u * u + v * v).sqrt();
        if !speed.is_finite() || speed < overlay.min_speed {
            break;
        }

        let Some((along_i, along_j)) =
            wind_along_grid(overlay.direction_projection.as_deref(), overlay.nx, overlay.ny, i, j, u, v)
        else {
            break;
        };
        i += direction * along_i * overlay.step_cells;
        j += direction * along_j * overlay.step_cells;
        if i < 0.0
            || j < 0.0
            || i > overlay.nx.saturating_sub(1) as f64
            || j > overlay.ny.saturating_sub(1) as f64
        {
            break;
        }

        let Some(next) =
            grid_coord_to_canvas_pixel(i, j, overlay.nx, overlay.ny, layout, pixel_points)
        else {
            break;
        };

        if segment_inside_map_and_mask(layout, prev, next, clip_mask) {
            draw::draw_line_aa_width(
                img,
                prev.0,
                prev.1,
                next.0,
                next.1,
                overlay.color,
                overlay.width,
            );
        }
        prev = next;
    }
}

/// The direction of an earth-relative wind (u east, v north) along the grid's rows (i) and columns (j), one cell long:
/// the ground's east and north per cell at the nearest grid point, inverted.
///
/// THE BREAKAGE THIS PREVENTS (21 Dec 2026): streamlines stepped u along the rows and v along the columns.  A Lambert
/// grid's rows run east only on its central meridian, and a latitude-longitude grid's cells are cos(lat) as wide as
/// they are tall, so the lines crossed the wind they follow by 20 degrees and more.
fn wind_along_grid(
    projection: Option<&crate::overlay::DirectionProjection>, nx: usize, ny: usize, i: f64, j: f64, u: f64, v: f64,
) -> Option<(f64, f64)> {
    let unit = |a: f64, b: f64| {
        let length = a.hypot(b);
        (length > 0.0 && length.is_finite()).then(|| (a / length, b / length))
    };
    let Some(projection) = projection.filter(|p| p.lat_lon.len() >= nx * ny) else {
        return unit(u, v);
    };
    let (ci, cj) = ((i.round().max(0.0) as usize).min(nx - 1), (j.round().max(0.0) as usize).min(ny - 1));
    let flat = projection.projection.is_cartesian();
    let at = |i: usize, j: usize| {
        let (lat, lon) = projection.lat_lon[j * nx + i];
        (lat as f64, lon as f64)
    };
    let east_scale = if flat { 1.0 } else { at(ci, cj).0.to_radians().cos() };
    // (east, north) of one cell along an axis, across the two cells about the point (one at the grid's edge)
    let per_cell = |from: (f64, f64), to: (f64, f64), cells: f64| {
        let dlon = to.1 - from.1;
        let dlon = if flat { dlon } else { (dlon + 540.0).rem_euclid(360.0) - 180.0 };
        (dlon * east_scale / cells, (to.0 - from.0) / cells)
    };
    let (i0, i1) = (ci.saturating_sub(1), (ci + 1).min(nx - 1));
    let (j0, j1) = (cj.saturating_sub(1), (cj + 1).min(ny - 1));
    let row = per_cell(at(i0, cj), at(i1, cj), (i1 - i0) as f64);
    let column = per_cell(at(ci, j0), at(ci, j1), (j1 - j0) as f64);
    let det = row.0 * column.1 - column.0 * row.1;
    if !(det.abs() > 0.0 && det.is_finite()) {
        return None;
    }
    unit((u * column.1 - column.0 * v) / det, (row.0 * v - u * row.1) / det)
}

fn sample_vector_bilinear(
    u: &[f64],
    v: &[f64],
    nx: usize,
    ny: usize,
    i: f64,
    j: f64,
) -> Option<(f64, f64)> {
    if nx == 0
        || ny == 0
        || u.len() < nx.saturating_mul(ny)
        || v.len() < nx.saturating_mul(ny)
        || !i.is_finite()
        || !j.is_finite()
    {
        return None;
    }
    let i0 = i.floor().clamp(0.0, nx.saturating_sub(1) as f64) as usize;
    let j0 = j.floor().clamp(0.0, ny.saturating_sub(1) as f64) as usize;
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let tx = i - i0 as f64;
    let ty = j - j0 as f64;

    let sample = |values: &[f64], ii: usize, jj: usize| values[jj * nx + ii];
    let u00 = sample(u, i0, j0);
    let u10 = sample(u, i1, j0);
    let u01 = sample(u, i0, j1);
    let u11 = sample(u, i1, j1);
    let v00 = sample(v, i0, j0);
    let v10 = sample(v, i1, j0);
    let v01 = sample(v, i0, j1);
    let v11 = sample(v, i1, j1);
    if ![u00, u10, u01, u11, v00, v10, v01, v11]
        .iter()
        .all(|value| value.is_finite())
    {
        return None;
    }

    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let uu = lerp(lerp(u00, u10, tx), lerp(u01, u11, tx), ty);
    let vv = lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty);
    Some((uu, vv))
}

fn grid_coord_to_canvas_pixel(
    i: f64,
    j: f64,
    nx: usize,
    ny: usize,
    layout: &Layout,
    pixel_points: Option<&[Option<(f32, f32)>]>,
) -> Option<(f64, f64)> {
    if let Some(points) = pixel_points {
        let (local_x, local_y) = projected_pixel_bilinear(points, nx, ny, i, j)?;
        return Some((layout.map_x as f64 + local_x, layout.map_y as f64 + local_y));
    }

    Some(grid_to_pixel(i, j, nx, ny, layout))
}

fn projected_pixel_bilinear(
    points: &[Option<(f32, f32)>],
    nx: usize,
    ny: usize,
    i: f64,
    j: f64,
) -> Option<(f64, f64)> {
    if nx == 0 || ny == 0 || points.len() < nx.saturating_mul(ny) {
        return None;
    }
    let i0 = i.floor().clamp(0.0, nx.saturating_sub(1) as f64) as usize;
    let j0 = j.floor().clamp(0.0, ny.saturating_sub(1) as f64) as usize;
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let tx = i - i0 as f64;
    let ty = j - j0 as f64;

    let sample = |ii: usize, jj: usize| points.get(jj * nx + ii).and_then(|point| *point);
    let p00 = sample(i0, j0)?;
    let p10 = sample(i1, j0)?;
    let p01 = sample(i0, j1)?;
    let p11 = sample(i1, j1)?;
    if ![p00.0, p00.1, p10.0, p10.1, p01.0, p01.1, p11.0, p11.1]
        .iter()
        .all(|value| value.is_finite())
    {
        return None;
    }
    let p00 = (p00.0 as f64, p00.1 as f64);
    let p10 = (p10.0 as f64, p10.1 as f64);
    let p01 = (p01.0 as f64, p01.1 as f64);
    let p11 = (p11.0 as f64, p11.1 as f64);
    if !projected_quad_is_continuous(p00, p10, p11, p01) {
        return None;
    }

    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x = lerp(lerp(p00.0, p10.0, tx), lerp(p01.0, p11.0, tx), ty);
    let y = lerp(lerp(p00.1, p10.1, tx), lerp(p01.1, p11.1, tx), ty);
    Some((x, y))
}

fn segment_inside_map_and_mask(
    layout: &Layout,
    a: (f64, f64),
    b: (f64, f64),
    clip_mask: Option<&RgbaImage>,
) -> bool {
    let local_a = (a.0 - layout.map_x as f64, a.1 - layout.map_y as f64);
    let local_b = (b.0 - layout.map_x as f64, b.1 - layout.map_y as f64);
    if !point_inside_map(layout, local_a) || !point_inside_map(layout, local_b) {
        return false;
    }
    if let Some(mask) = clip_mask {
        return mask_contains_local_pixel(mask, local_a.0, local_a.1)
            && mask_contains_local_pixel(mask, local_b.0, local_b.1);
    }
    true
}

fn point_inside_map(layout: &Layout, point: (f64, f64)) -> bool {
    point.0 >= 0.0
        && point.1 >= 0.0
        && point.0 < layout.map_w as f64
        && point.1 < layout.map_h as f64
}

/// The footprint of one barb layer's own data, in map-local pixels, or `None` when every point
/// holds a finite u and v (then the projected coverage, if any, is the footprint as before).
///
/// THE BREAKAGE THIS PREVENTS (hex 0.7.6 walk, 8 Dec 2026): on a limited-area MPAS render the
/// points off the mesh are NaN, so the shaded field stops at the domain's rim, but the glyph test
/// only knew the projected grid's rectangle.  Barbs anchored just inside the rim drew their shafts
/// and feathers over the unshaded ground past it (Montana 2 m T SW and W rim, Seattle 10 m wind
/// west rim near 125 W).
fn barb_data_mask(
    layout: &Layout,
    overlay: &BarbOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
) -> Option<RgbaImage> {
    let points = overlay.nx.checked_mul(overlay.ny)?;
    if points == 0 || overlay.u.len() != points || overlay.v.len() != points {
        return None;
    }
    let valid: Vec<bool> = overlay
        .u
        .iter()
        .zip(overlay.v.iter())
        .map(|(u, v)| u.is_finite() && v.is_finite())
        .collect();
    if valid.iter().all(|&ok| ok) {
        return None;
    }
    let grid_points;
    let pixel_points = match pixel_points {
        Some(projected) if projected.len() == points => projected,
        _ => {
            grid_points = (0..overlay.ny)
                .flat_map(|j| (0..overlay.nx).map(move |i| (i, j)))
                .map(|(i, j)| {
                    let (x, y) = grid_to_pixel(i as f64, j as f64, overlay.nx, overlay.ny, layout);
                    Some(((x - layout.map_x as f64) as f32, (y - layout.map_y as f64) as f32))
                })
                .collect::<Vec<_>>();
            &grid_points[..]
        }
    };
    Some(rasterize::rasterize_projected_valid_mask(
        overlay.ny,
        overlay.nx,
        pixel_points,
        Some(&valid),
        layout.map_w,
        layout.map_h,
    ))
}

fn draw_barbs(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &BarbOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
    footprint_mask: Option<&RgbaImage>,
) {
    if overlay.nx == 0 || overlay.ny == 0 {
        return;
    }
    let sx = overlay.stride_x.max(1);
    let sy = overlay.stride_y.max(1);
    let spacing_px = overlay.spacing_px;
    let use_pixel_spacing = spacing_px.is_finite() && spacing_px > 0.0;
    let mut occupied_cells: HashMap<(i32, i32), (f64, f64)> = HashMap::new();

    for j in (0..overlay.ny).step_by(sy) {
        for i in (0..overlay.nx).step_by(sx) {
            let idx = j * overlay.nx + i;
            if idx >= overlay.u.len() || idx >= overlay.v.len() {
                continue;
            }
            let (x, y) = if let Some(points) = pixel_points {
                match points.get(idx).and_then(|p| *p) {
                    Some((px, py))
                        if (0.0..layout.map_w as f64).contains(&(px as f64))
                            && (0.0..layout.map_h as f64).contains(&(py as f64)) =>
                    {
                        (
                            layout.map_x as f64 + px as f64,
                            layout.map_y as f64 + py as f64,
                        )
                    }
                    None => continue,
                    _ => continue,
                }
            } else {
                grid_to_pixel(i as f64, j as f64, overlay.nx, overlay.ny, layout)
            };
            if let Some(mask) = clip_mask {
                if !mask_contains_local_pixel(
                    mask,
                    x - layout.map_x as f64,
                    y - layout.map_y as f64,
                ) {
                    continue;
                }
            }
            let local_x = x - layout.map_x as f64;
            let local_y = y - layout.map_y as f64;
            if !barb_glyph_fits_map_rect(
                local_x,
                local_y,
                layout.map_w,
                layout.map_h,
                overlay.length_px,
                overlay
                    .width
                    .saturating_add(overlay.halo_width.saturating_mul(2)),
            ) {
                continue;
            }
            if use_pixel_spacing
                && !accept_pixel_spaced_barb(&mut occupied_cells, local_x, local_y, spacing_px)
            {
                continue;
            }
            // A planned frame draws no glyph for a calm point: the calm
            // circle, repeated on a barb lattice over a light-wind area,
            // read as a grid of dots over the whole map.
            if !overlay.direction_arrows && layout.plan.is_some()
                && (overlay.u[idx] as f64).hypot(overlay.v[idx] as f64) < CALM_KT
            {
                continue;
            }
            let (u, v) = if overlay.direction_arrows {
                match projected_transport_direction(overlay.direction_projection.as_deref(), idx,
                    overlay.u[idx] as f64, overlay.v[idx] as f64, layout.map_w, layout.map_h) {
                    Some(vector) => vector, None => continue,
                }
            } else {
                barb_on_map_north(overlay.direction_projection.as_deref(), idx,
                    overlay.u[idx] as f64, overlay.v[idx] as f64, layout.map_w, layout.map_h)
            };
            let southern = overlay.latitude_deg.as_ref().and_then(|lat| lat.get(idx)).is_some_and(|lat| *lat < 0.0);
            // The whole glyph, not only its anchor, inside the drawn domain: the anchor test above
            // let a shaft and its feathers cross the edge of the masked or projected domain.
            if [clip_mask, footprint_mask].into_iter().flatten().any(|mask| {
                !barb_glyph_inside_mask(mask, local_x, local_y, u, v, overlay.length_px, overlay.direction_arrows, southern)
            }) {
                continue;
            }
            draw_wind_barb_with_halo(img, overlay, x, y, u, v, southern);
        }
    }
}

/// Below this speed (knots, the unit barbs are drawn in) a barb has no
/// pennant, half barb or shaft worth drawing.
const CALM_KT: f64 = 2.5;

fn accept_pixel_spaced_barb(
    occupied_cells: &mut HashMap<(i32, i32), (f64, f64)>,
    local_x: f64,
    local_y: f64,
    spacing_px: f64,
) -> bool {
    if spacing_px <= 0.0 || !local_x.is_finite() || !local_y.is_finite() {
        return false;
    }
    let cell_x = (local_x / spacing_px).floor() as i32;
    let cell_y = (local_y / spacing_px).floor() as i32;
    let min_distance_sq = spacing_px * spacing_px;
    for dy in -1..=1 {
        for dx in -1..=1 {
            if let Some((other_x, other_y)) = occupied_cells.get(&(cell_x + dx, cell_y + dy)) {
                let dist_sq = (local_x - other_x).powi(2) + (local_y - other_y).powi(2);
                if dist_sq < min_distance_sq {
                    return false;
                }
            }
        }
    }
    occupied_cells.insert((cell_x, cell_y), (local_x, local_y));
    true
}

/// The picture's displacement (x right, y up, pixels) for a short physical step east and one north of a grid point,
/// both of the same ground length: the projection's own derivative with the map's pixel aspect, taken on the shorter
/// side at a map seam.  `lat` is the latitude to take it at.
fn map_east_north(
    projection: &crate::overlay::DirectionProjection, lat: f64, lon: f64, width: u32, height: u32,
) -> Option<((f64, f64), (f64, f64))> {
    let origin = projection.projection.project(lat, lon);
    let h = 1e-4;
    let e = &projection.extent;
    let tangent = |dlat: f64, dlon: f64| {
        let a = projection.projection.project(lat + dlat, lon + dlon);
        let b = projection.projection.project(lat - dlat, lon - dlon);
        let forward = (a.0-origin.0, a.1-origin.1);
        let backward = (origin.0-b.0, origin.1-b.1);
        let step = if forward.0.hypot(forward.1) < backward.0.hypot(backward.1) { forward } else { backward };
        (step.0 * width as f64 / (e.x_max-e.x_min), step.1 * height as f64 / (e.y_max-e.y_min))
    };
    let (east, north) = (tangent(0.0, h / lat.to_radians().cos()), tangent(h, 0.0));
    [east.0, east.1, north.0, north.1].iter().all(|d| d.is_finite()).then_some((east, north))
}

fn projected_transport_direction(
    projection: Option<&crate::overlay::DirectionProjection>, idx: usize,
    u: f64, v: f64, width: u32, height: u32,
) -> Option<(f64, f64)> {
    let Some(projection) = projection else { return Some((u, v)); };
    let &(lat, lon) = projection.lat_lon.get(idx)?;
    let (lat, lon) = (lat as f64, lon as f64);
    // A flat model plane: kilometres, not degrees, with east right and north up.
    if projection.projection.is_cartesian() { return Some((u, v)); }
    if !lat.is_finite() || !lon.is_finite() || lat.abs() > 89.999 { return None; }
    let (east, north) = map_east_north(projection, lat, lon, width, height)?;
    let (x, y) = (u*east.0+v*north.0, u*east.1+v*north.1);
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// A barb's wind turned from the earth's east and north to the picture's: the point's own east and north as the map
/// draws them there, the speed unchanged (the feathers count it).  The barb keeps its compass angle to the drawn
/// meridian and parallel, so a latitude-longitude map, whose north is up, draws what it always did.  A flat model
/// plane has its own north: up.
///
/// THE BREAKAGE THIS PREVENTS (21 Dec 2026): barbs were drawn as if north were up everywhere.  On a Lambert map of
/// North America they were 20 to 24 degrees off their wind at the sides, on a polar map up to 180.
fn barb_on_map_north(
    projection: Option<&crate::overlay::DirectionProjection>, idx: usize,
    u: f64, v: f64, width: u32, height: u32,
) -> (f64, f64) {
    // A row on the pole itself has no east; its points take the directions a hundredth of a degree off it.
    const POLE_ROW_DEG: f64 = 89.99;
    let turned = || {
        let projection = projection.filter(|p| !p.projection.is_cartesian())?;
        let &(lat, lon) = projection.lat_lon.get(idx)?;
        let lat = (lat as f64).clamp(-POLE_ROW_DEG, POLE_ROW_DEG);
        let (east, north) = map_east_north(projection, lat, lon as f64, width, height)?;
        let (le, ln) = (east.0.hypot(east.1), north.0.hypot(north.1));
        let x = u * (east.0 / le) + v * (north.0 / ln);
        let y = u * (east.1 / le) + v * (north.1 / ln);
        let scale = u.hypot(v) / x.hypot(y);
        (scale.is_finite() && scale > 0.0).then_some((x * scale, y * scale))
    };
    turned().unwrap_or((u, v))
}

fn draw_wind_barb_with_halo(
    img: &mut RgbaImage,
    overlay: &BarbOverlay,
    x: f64,
    y: f64,
    u: f64,
    v: f64,
    southern: bool,
) {
    if overlay.direction_arrows {
        let speed = u.hypot(v);
        if !speed.is_finite() || speed <= 0.0 { return; }
        let (dx, dy) = (u / speed, -v / speed);
        let length = overlay.length_px;
        let tip = (x + dx * length * 0.5, y + dy * length * 0.5);
        let tail = (x - dx * length * 0.5, y - dy * length * 0.5);
        let head = length * 0.28;
        let draw_arrow = |img: &mut RgbaImage, color, width| {
            draw::draw_line_aa_width(img, tail.0, tail.1, tip.0, tip.1, color, width);
            for sign in [-1.0, 1.0] {
                draw::draw_line_aa_width(img, tip.0, tip.1,
                    tip.0 - head * dx + sign * head * 0.5 * dy,
                    tip.1 - head * dy - sign * head * 0.5 * dx, color, width);
            }
        };
        if overlay.halo_color.a > 0 && overlay.halo_width > 0 {
            draw_arrow(img, overlay.halo_color, overlay.width + 2 * overlay.halo_width);
        }
        draw_arrow(img, overlay.color, overlay.width);
        return;
    }
    if overlay.halo_color.a > 0 && overlay.halo_width > 0 {
        draw::draw_wind_barb_sided(
            img,
            x,
            y,
            u,
            v,
            overlay.halo_color,
            overlay.length_px,
            overlay
                .width
                .saturating_add(overlay.halo_width.saturating_mul(2)),
            southern,
        );
    }
    draw::draw_wind_barb_sided(
        img,
        x,
        y,
        u,
        v,
        overlay.color,
        overlay.length_px,
        overlay.width,
        southern,
    );
}

/// Whether a barb (or direction arrow) anchored at map-local (x, y) lies wholly inside `mask`.
/// Samples the outline of the region `draw::draw_wind_barb_sided` can paint: the shaft from the anchor
/// to the tail, the feathers and pennants on their side (counterclockwise, or clockwise south of the
/// equator) out to 0.40 of the shaft and up to a quarter shaft past the tail.  A calm point is its 2 px
/// dot; an arrow is its centred shaft.
fn barb_glyph_inside_mask(
    mask: &RgbaImage,
    x: f64,
    y: f64,
    u: f64,
    v: f64,
    length_px: f64,
    direction_arrows: bool,
    southern: bool,
) -> bool {
    let speed = u.hypot(v);
    if !speed.is_finite() {
        return false;
    }
    if !mask_contains_local_pixel(mask, x, y) {
        return false;
    }
    let length = length_px.max(0.0);
    if direction_arrows {
        if speed <= 0.0 {
            return true;
        }
        let (dx, dy) = (u / speed, -v / speed);
        let half = length * 0.5;
        let head = length * 0.28;
        return [
            (x + dx * half, y + dy * half),
            (x - dx * half, y - dy * half),
            (x + dx * half - head * dx + head * 0.5 * dy, y + dy * half - head * dy - head * 0.5 * dx),
            (x + dx * half - head * dx - head * 0.5 * dy, y + dy * half - head * dy + head * 0.5 * dx),
        ]
        .iter()
        .all(|&(px, py)| mask_contains_local_pixel(mask, px, py));
    }
    if speed < 2.5 {
        return [(-2.0, 0.0), (2.0, 0.0), (0.0, -2.0), (0.0, 2.0)]
            .iter()
            .all(|&(ox, oy)| mask_contains_local_pixel(mask, x + ox, y + oy));
    }
    // draw::draw_wind_barb_sided's frame: tail direction t and the feathered side p
    let (tx, ty) = (-u / speed, v / speed);
    let (px_, py_) = if southern { (ty, -tx) } else { (-ty, tx) };
    let reach = length * 1.25;
    let height = length * 0.40;
    let mut corners = Vec::with_capacity(12);
    for &(along, side) in &[(0.0, 0.0), (reach, 0.0), (reach, height), (0.0, height)] {
        corners.push((x + tx * along + px_ * side, y + ty * along + py_ * side));
    }
    // the outline's edge midpoints too, so a curved limb between two corners is not missed
    for k in 0..4 {
        let (a, b) = (corners[k], corners[(k + 1) % 4]);
        corners.push(((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5));
    }
    corners.iter().all(|&(cx, cy)| mask_contains_local_pixel(mask, cx, cy))
}

fn barb_glyph_fits_map_rect(
    local_x: f64,
    local_y: f64,
    map_w: u32,
    map_h: u32,
    length_px: f64,
    width: u32,
) -> bool {
    if map_w == 0 || map_h == 0 {
        return false;
    }
    let margin = barb_glyph_margin_px(length_px, width);
    local_x >= margin
        && local_y >= margin
        && local_x <= map_w.saturating_sub(1) as f64 - margin
        && local_y <= map_h.saturating_sub(1) as f64 - margin
}

fn barb_glyph_margin_px(length_px: f64, width: u32) -> f64 {
    length_px.max(0.0) + (width.max(1) as f64 * 4.0) + 2.0
}

fn effective_domain_frame_rect(
    opts: &RenderOpts,
    map_img: &RgbaImage,
    raster_frame_mask: Option<&RgbaImage>,
    projected_domain_frame_rect: Option<LocalRect>,
    overlay_padding_px: u32,
) -> Option<LocalRect> {
    match opts.domain_frame {
        Some(frame) if matches!(frame.source, DomainFrameSource::RasterAlpha) => {
            raster_alpha_bounds(raster_frame_mask.unwrap_or(map_img))
                .map(LocalRect::from_bounds)
                .and_then(|rect| inset_rect(rect, frame.inset_px))
                .map(|rect| {
                    rect.expanded_within(overlay_padding_px, map_img.width(), map_img.height())
                })
        }
        _ => projected_domain_frame_rect,
    }
}

/// Blend one translucent contour fill onto the map, rasterised through the
/// same projection branch and sample mode as the data raster beneath it (so
/// its band edges sit where the contour lines drawn after it do), inside the
/// same clip.  Drawn before linework, points, barbs and contour lines.
fn draw_contour_fill(
    img: &mut RgbaImage,
    fill: &ContourFillOverlay,
    opts: &RenderOpts,
    layout: &Layout,
    projected_pixels: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
) {
    if fill.nx < 2 || fill.ny < 2 || fill.data.len() != fill.nx * fill.ny {
        return;
    }
    let raster = match (
        projected_pixels,
        opts.inverse_projected_grid.as_ref(),
        opts.map_extent.as_ref(),
    ) {
        (_, Some(inverse), Some(extent)) => rasterize::rasterize_inverse_projected_grid(
            &fill.data,
            fill.ny,
            fill.nx,
            &inverse.lat_deg,
            &inverse.lon_deg,
            inverse.projector,
            inverse.clip_bounds,
            extent,
            &fill.cmap,
            opts.raster_sample_mode,
            layout.map_w,
            layout.map_h,
        ),
        (Some(pixel_points), _, _) => rasterize::rasterize_projected_grid(
            &fill.data,
            fill.ny,
            fill.nx,
            pixel_points,
            &fill.cmap,
            opts.raster_sample_mode,
            layout.map_w,
            layout.map_h,
        ),
        (None, _, _) => rasterize::rasterize_grid(
            &fill.data,
            fill.ny,
            fill.nx,
            &fill.cmap,
            opts.raster_sample_mode,
            layout.map_w,
            layout.map_h,
        ),
    };
    for py in 0..layout.map_h.min(raster.height()) {
        for px in 0..layout.map_w.min(raster.width()) {
            let src = raster.get_pixel(px, py);
            if src.0[3] == 0 {
                continue;
            }
            if let Some(mask) = clip_mask {
                if mask.get_pixel(px, py).0[3] == 0 {
                    continue;
                }
            }
            draw::blend_pixel(
                img,
                (layout.map_x + px) as i32,
                (layout.map_y + py) as i32,
                Rgba {
                    r: src.0[0],
                    g: src.0[1],
                    b: src.0[2],
                    a: src.0[3],
                },
            );
        }
    }
}

fn draw_variable_layers(
    img: &mut RgbaImage,
    data: &[f64],
    ny: usize,
    nx: usize,
    opts: &RenderOpts,
    layout: &Layout,
    projected_pixels: Option<&[Option<(f32, f32)>]>,
    domain_frame_rect: Option<LocalRect>,
    overlay_padding_px: u32,
    polygon_clip_rect: (i32, i32, i32, i32),
    canvas_background: Rgba,
) -> VariableLayerTiming {
    if let Some(ref extent) = opts.map_extent {
        draw_projected_polygons(
            img,
            layout,
            extent,
            &opts.projected_data_polygons,
            opts.presentation,
            Some(polygon_clip_rect),
        );
        if let Some(mesh) = opts.mesh_cells.as_ref() {
            // Projected once into pixel space, then filled and stroked.  The
            // fill colour comes from the SAME colormap the colorbar is drawn
            // from, so a reader matching a cell to a swatch is matching it to
            // the value that coloured it.
            let mut rings: Vec<Vec<(f64, f64)>> = Vec::with_capacity(mesh.cells.len());
            let mut colors: Vec<Rgba> = Vec::with_capacity(mesh.cells.len());
            for cell in &mesh.cells {
                rings.push(project_ring_unclipped(extent, &cell.ring, layout));
                colors.push(match cell.value {
                    Some(value) => opts.cmap.map(value),
                    None => mesh.style.empty,
                });
            }
            crate::mesh_cells::draw_mesh_cells_pixels(
                img,
                &rings,
                &colors,
                mesh.style,
                Some(polygon_clip_rect),
            );
        }
    }

    let rasterize_start = Instant::now();
    let mut map_img = match (
        opts.rgba_grid.as_deref(),
        projected_pixels,
        opts.inverse_projected_grid.as_ref(),
        opts.map_extent.as_ref(),
    ) {
        (Some(rgba_grid), Some(pixel_points), _, _) => rasterize::rasterize_projected_rgba_grid(
            rgba_grid,
            ny,
            nx,
            pixel_points,
            layout.map_w,
            layout.map_h,
        ),
        (Some(rgba_grid), _, _, _) => {
            rasterize::rasterize_rgba_grid(rgba_grid, ny, nx, layout.map_w, layout.map_h)
        }
        (None, _, Some(inverse), Some(extent)) => rasterize::rasterize_inverse_projected_grid(
            data,
            ny,
            nx,
            &inverse.lat_deg,
            &inverse.lon_deg,
            inverse.projector,
            inverse.clip_bounds,
            extent,
            &opts.cmap,
            opts.raster_sample_mode,
            layout.map_w,
            layout.map_h,
        ),
        (None, Some(pixel_points), _, _) => rasterize::rasterize_projected_grid(
            data,
            ny,
            nx,
            pixel_points,
            &opts.cmap,
            opts.raster_sample_mode,
            layout.map_w,
            layout.map_h,
        ),
        (None, None, _, _) => rasterize::rasterize_grid(
            data,
            ny,
            nx,
            &opts.cmap,
            opts.raster_sample_mode,
            layout.map_w,
            layout.map_h,
        ),
    };
    // A value raster (not a colour grid, not the inverse-projected path, which has no point positions) keeps a
    // pixel for a lone point that takes a colour on a grid denser than the map. See keep_lone_subpixel_values.
    if opts.rgba_grid.is_none() && !(opts.inverse_projected_grid.is_some() && opts.map_extent.is_some()) {
        rasterize::keep_lone_subpixel_values(&mut map_img, data, ny, nx, projected_pixels, &opts.cmap);
    }
    // One listed colour a class, to the class's edge. See opaque_flat_classes.
    if opts.rgba_grid.is_none() && opts.colorbar_mode == crate::colormap::LegendMode::FlatSteps {
        rasterize::opaque_flat_classes(&mut map_img, &opts.cmap);
    }
    let rasterize_ms = rasterize_start.elapsed().as_millis();
    // An explicit geographic viewport includes context outside a sparse
    // weather footprint (for example a moving storm's wind swath).
    let map_viewport_frame = matches!(opts.domain_frame, Some(frame) if matches!(frame.source, DomainFrameSource::MapViewport));
    let projection_clip_mask = match (opts.inverse_projected_grid.as_ref(), opts.map_extent.as_ref()) {
        _ if map_viewport_frame => None,
        (Some(_), _) if opts.cmap.mask_below.is_none() => build_alpha_clip_mask(&map_img),
        // A field that leaves its low values blank (rain, snow, reflectivity) takes the edge from where the grid
        // is, not from where it rained. THE BREAKAGE THIS PREVENTS: the whole-globe ensemble rain maps of 15 Dec
        // 2026 (global-120km-rain-3h-p90) had a rectangle round the canvas and no globe outline, where the wind
        // map of the same run beside them had the globe's edge.
        (Some(inverse), Some(extent)) => build_alpha_clip_mask(&rasterize::rasterize_inverse_projected_footprint(
            ny,
            nx,
            &inverse.lat_deg,
            &inverse.lon_deg,
            inverse.projector,
            inverse.clip_bounds,
            extent,
            &opts.cmap,
            opts.raster_sample_mode,
            layout.map_w,
            layout.map_h,
        )),
        _ => None,
    };
    let raster_frame_clip_mask = if matches!(
        opts.domain_frame,
        Some(frame) if frame.clear_outside && matches!(frame.source, DomainFrameSource::RasterAlpha)
    ) {
        match (opts.projected_grid.as_ref(), projected_pixels) {
            (Some(grid), Some(pixel_points)) => Some(rasterize::rasterize_projected_coverage_mask(
                grid.ny,
                grid.nx,
                pixel_points,
                layout.map_w,
                layout.map_h,
            )),
            _ => build_alpha_clip_mask(&map_img),
        }
    } else {
        None
    };
    let effective_domain_frame_rect = effective_domain_frame_rect(
        opts,
        &map_img,
        raster_frame_clip_mask.as_ref(),
        domain_frame_rect,
        overlay_padding_px,
    );

    let frame_clip_rect = match opts.domain_frame {
        Some(frame)
            if frame.clear_outside && !matches!(frame.source, DomainFrameSource::RasterAlpha) =>
        {
            effective_domain_frame_rect
        }
        _ => None,
    };
    let domain_clip_rect = frame_clip_rect.or_else(|| {
        opts.presentation
            .domain_boundary
            .and_then(|domain_boundary| {
                if !domain_boundary.visible {
                    return None;
                }
                if opts.cmap.mask_below.is_some() {
                    return None;
                }
                let inset = domain_boundary.width.saturating_add(3);
                raster_alpha_bounds(&map_img)
                    .map(LocalRect::from_bounds)
                    .and_then(|bounds| inset_rect(bounds, inset))
            })
    });
    let rect_domain_clip_mask =
        domain_clip_rect.map(|rect| build_rect_clip_mask(layout.map_w, layout.map_h, rect));
    let domain_clip_mask = raster_frame_clip_mask
        .as_ref()
        .or(rect_domain_clip_mask.as_ref());
    let combined_clip_mask = match (domain_clip_mask, projection_clip_mask.as_ref()) {
        (Some(domain), Some(projection)) => Some(intersect_alpha_clip_masks(domain, projection)),
        _ => None,
    };
    let draw_clip_mask = combined_clip_mask
        .as_ref()
        .or(domain_clip_mask)
        .or(projection_clip_mask.as_ref());

    let raster_blit_start = Instant::now();
    for py in 0..layout.map_h {
        for px in 0..layout.map_w {
            if let Some(mask) = draw_clip_mask {
                if mask.get_pixel(px, py).0[3] == 0 {
                    continue;
                }
            }
            let src = map_img.get_pixel(px, py);
            let a = src.0[3];
            if a == 0 {
                continue;
            }
            if a == 255 {
                img.put_pixel(layout.map_x + px, layout.map_y + py, *src);
            } else {
                draw::blend_pixel(
                    img,
                    (layout.map_x + px) as i32,
                    (layout.map_y + py) as i32,
                    Rgba {
                        r: src.0[0],
                        g: src.0[1],
                        b: src.0[2],
                        a,
                    },
                );
            }
        }
    }
    for fill in &opts.contour_fills {
        draw_contour_fill(img, fill, opts, layout, projected_pixels, draw_clip_mask);
    }
    let raster_blit_ms = raster_blit_start.elapsed().as_millis();

    let linework_start = Instant::now();
    if let Some(ref extent) = opts.map_extent {
        let lines = crate::admin1_density::thin_dense_admin1(
            &opts.projected_lines,
            extent,
            layout.map_w,
            layout.map_h,
            opts.supersampled_by,
        );
        draw_projected_lines(img, layout, extent, &lines, opts.presentation, draw_clip_mask);
    }
    let linework_ms = linework_start.elapsed().as_millis();

    let point_start = Instant::now();
    if let Some(ref extent) = opts.map_extent {
        draw_projected_points(img, layout, extent, &opts.projected_points, draw_clip_mask);
    }
    let point_ms = point_start.elapsed().as_millis();

    let streamline_start = Instant::now();
    for streamline in &opts.streamlines {
        draw_streamlines(img, layout, streamline, projected_pixels, draw_clip_mask);
    }
    let streamline_ms = streamline_start.elapsed().as_millis();

    let contour_start = Instant::now();
    let mut contour_profile = ContourDrawTiming::default();
    let mut contour_label_placer = ContourLabelPlacer::default();
    // The H and L marks first: a contour label placed without them stood under a mark's value.
    let extrema_start = Instant::now();
    let marks: Vec<ExtremaMark> = opts
        .contours
        .iter()
        .enumerate()
        .filter(|(_, contour)| contour.show_extrema && contour.nx >= 20 && contour.ny >= 20)
        .flat_map(|(contour_index, contour)| extrema_marks(layout, contour, contour_index, projected_pixels, draw_clip_mask))
        .collect();
    for mark in &marks {
        let (letter, value) = mark.boxes(layout);
        contour_label_placer.keep_clear(letter);
        contour_label_placer.keep_clear(value);
    }
    contour_profile.extrema_ms = contour_profile.extrema_ms.saturating_add(extrema_start.elapsed().as_millis());
    for contour in &opts.contours {
        contour_profile.add(draw_contours(
            img,
            layout,
            contour,
            projected_pixels,
            draw_clip_mask,
            &mut contour_label_placer,
        ));
    }
    let contour_line_ms = contour_start.elapsed().as_millis();

    let barb_start = Instant::now();
    // The projected grid's own footprint: every barb glyph lies wholly inside it.  A frame with no
    // domain frame (a whole-globe Robinson view) has no other edge, and an anchor on the outermost
    // row (the poles' flat edges, the limbs) drew its shaft and feathers past the globe's edge.
    let barb_footprint_mask = if opts.barbs.is_empty() {
        None
    } else {
        match (opts.projected_grid.as_ref(), projected_pixels) {
            (Some(grid), Some(pixel_points)) => Some(rasterize::rasterize_projected_coverage_mask(
                grid.ny,
                grid.nx,
                pixel_points,
                layout.map_w,
                layout.map_h,
            )),
            _ => None,
        }
    };
    let mut quiver_keys = Vec::new();
    for barb in &opts.barbs {
        // A layer with points that hold no wind (off a limited-area mesh) keeps its glyphs inside
        // its own data; a layer valid everywhere draws exactly as before.
        let data_mask = barb_data_mask(layout, barb, projected_pixels);
        let footprint = data_mask.as_ref().or(barb_footprint_mask.as_ref());
        if barb.quiver.is_some() {
            quiver_keys.extend(quiver::draw_quivers(
                img,
                layout,
                barb,
                projected_pixels,
                draw_clip_mask,
                footprint,
            ));
        } else {
            draw_barbs(img, layout, barb, projected_pixels, draw_clip_mask, footprint);
        }
    }
    let mut barb_ms = streamline_ms.saturating_add(barb_start.elapsed().as_millis());

    // Contour labels and H/L extrema go on top of the barbs: a barb drawn
    // after them covered isobar values on MSLP / 10 m wind maps (2.9.6 R10
    // look, U10).  Lines stay beneath the barbs.
    let contour_label_start = Instant::now();
    let label_draw_start = Instant::now();
    contour_label_placer.draw(img);
    contour_profile.label_draw_ms = contour_profile
        .label_draw_ms
        .saturating_add(label_draw_start.elapsed().as_millis());
    for mark in &marks {
        mark.draw(img, layout);
    }
    let contour_ms = contour_line_ms.saturating_add(contour_label_start.elapsed().as_millis());

    let label_start = Instant::now();
    if let Some(ref extent) = opts.map_extent {
        draw_projected_place_labels(
            img,
            layout,
            extent,
            &opts.projected_place_labels,
            draw_clip_mask,
            domain_clip_rect,
        );
    }
    let label_ms = label_start.elapsed().as_millis();

    let outside_frame_clear_start = Instant::now();
    if let Some(mask) = combined_clip_mask.as_ref() {
        clear_map_outside_local_mask(img, layout, mask, canvas_background);
        draw_domain_clip_mask_outline(img, layout, mask, opts, effective_domain_frame_rect);
    } else if let (Some(frame), Some(rect)) = (opts.domain_frame, effective_domain_frame_rect) {
        if frame.clear_outside {
            clear_map_outside_local_rect(img, layout, rect, canvas_background);
        }
    } else if let Some(mask) = projection_clip_mask.as_ref() {
        clear_map_outside_local_mask(img, layout, mask, canvas_background);
        draw_domain_clip_mask_outline(img, layout, mask, opts, effective_domain_frame_rect);
    }
    let outside_frame_clear_ms = outside_frame_clear_start.elapsed().as_millis();
    // The arrows' keys go on the finished map, where the clear outside the domain cannot take them.
    if !quiver_keys.is_empty() {
        let key_start = Instant::now();
        quiver::draw_quiver_keys(img, layout, effective_domain_frame_rect, &quiver_keys);
        barb_ms = barb_ms.saturating_add(key_start.elapsed().as_millis());
    }

    VariableLayerTiming {
        rasterize_ms,
        raster_blit_ms,
        linework_ms: linework_ms
            .saturating_add(point_ms)
            .saturating_add(label_ms),
        contour_ms,
        contour_profile,
        barb_ms,
        outside_frame_clear_ms,
        domain_frame_rect: effective_domain_frame_rect,
        domain_clip_rect,
        projection_clip_mask_present: projection_clip_mask.is_some(),
    }
}

/// Outline the clip mask in the domain frame's style.
///
/// `frame_rect` is the rectangle the chrome strokes afterwards
/// (`draw_frame_outlines`) when a non-raster domain frame is drawn; mask
/// edge pixels inside that stroke's band are left to it.
///
/// WHAT BREAKAGE THIS PREVENTS (gate law): a native grid whose projected
/// edge runs a pixel or two inside the frame rectangle got both strokes side
/// by side, so the left frame edge read thicker from the top corner to about
/// a third of the way down and then thinned where the two met (R10 look,
/// 2.9.4). Where the data really stops short of the rectangle the mask
/// outline still draws.
fn draw_domain_clip_mask_outline(
    img: &mut RgbaImage,
    layout: &Layout,
    mask: &RgbaImage,
    opts: &RenderOpts,
    frame_rect: Option<LocalRect>,
) {
    if let Some(frame) = opts.domain_frame {
        let frame_style = opts
            .presentation
            .domain_frame_style(frame.outline_color.into(), frame.outline_width);
        if frame_style.visible {
            let stroked = frame_rect
                .filter(|_| !matches!(frame.source, DomainFrameSource::RasterAlpha))
                .map(|rect| (rect, frame_style.width.saturating_add(1)));
            draw_local_mask_outline(img, layout, mask, frame_style.color, frame_style.width, stroked);
        }
    } else if let Some(frame) = opts.presentation.chrome.frame_color {
        draw_local_mask_outline(img, layout, mask, frame, 1, None);
    }
}

fn draw_chrome_and_colorbar(
    img: &mut RgbaImage,
    layout: &Layout,
    opts: &RenderOpts,
    projected_pixels_ref: Option<&[Option<(f32, f32)>]>,
    domain_frame_rect: Option<LocalRect>,
    domain_clip_rect: Option<LocalRect>,
    projection_clip_mask_present: bool,
    _has_title: bool,
) -> (u128, u128) {
    if let Some(plan) = layout.plan.as_ref() {
        return draw_planned_chrome(
            img,
            layout,
            plan,
            opts,
            projected_pixels_ref,
            domain_frame_rect,
            domain_clip_rect,
            projection_clip_mask_present,
        );
    }
    let chrome_start = Instant::now();
    let ((chrome_left, chrome_right, chrome_center), (title_y, subtitle_y)) =
        header_anchor(layout, opts, domain_frame_rect);
    let title_color = opts.presentation.chrome.title_color;
    let subtitle_color = opts.presentation.chrome.subtitle_color;
    let row_width = chrome_right.saturating_sub(chrome_left).max(1);
    if opts.presentation.plot_style.uses_operational_presentation() {
        let subtitle_available = row_width.saturating_sub(18u32.saturating_mul(layout.text_scale));
        let fitted_title = opts
            .title
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(|title| ellipsize_text_to_width(title, row_width, layout.text_scale, true));
        // A header the drawing below would cut anywhere (title, metadata, centre text or source line) is laid out
        // again with every word whole (fit_header), across the canvas's whole header row above the map and the colour
        // bar, on more rows when it needs them; a header with nothing cut is drawn exactly as before.
        let mut wide_right = chrome_right.max(layout.map_x.saturating_add(layout.map_w));
        // The rows end above the subtitle row as the canvas draws it, and above a vertical colour bar's unit label
        // when the bar starts below the header; a bar whose unit stands beside the header's rows (a letterboxed frame
        // under a full-height bar) bounds the row instead, as it bounds the header as drawn.
        let mut rows_limit = subtitle_y;
        if opts.colorbar && matches!(opts.presentation.colorbar.orientation, ColorbarOrientation::VerticalRight) {
            let (bar_x, bar_y, _) = colorbar_anchor_rect(
                layout,
                ColorbarOrientation::VerticalRight,
                opts.domain_frame,
                domain_frame_rect,
            );
            let unit_top = bar_y.saturating_sub(
                text::regular_line_height(layout.text_scale).saturating_add(8u32.saturating_mul(layout.text_scale)),
            );
            if unit_top <= title_y {
                wide_right = chrome_right.max(wide_right.min(bar_x.saturating_sub(6u32.saturating_mul(layout.text_scale))));
            } else {
                rows_limit = rows_limit.min(unit_top);
            }
        }
        let title_w = fitted_title
            .as_deref()
            .map(|title| measure_text_width(title, layout.text_scale, true))
            .unwrap_or(0);
        let fitted_source = operational_header_cuts(
            opts.title.as_deref(),
            opts.subtitle_left.as_deref(),
            opts.subtitle_center.as_deref(),
            opts.subtitle_right.as_deref(),
            row_width,
            subtitle_available,
            row_width.saturating_sub(title_w.saturating_add(12u32.saturating_mul(layout.text_scale))),
            layout.text_scale,
        )
        .then(|| {
            fit_header(
                opts.subtitle_right.as_deref(),
                opts.subtitle_left.as_deref(),
                opts.title.as_deref(),
                wide_right.saturating_sub(chrome_left),
                layout.text_scale,
            )
        });
        if let Some(fit) = fitted_source.as_ref() {
            draw_fitted_header(
                img,
                layout,
                opts,
                fit,
                chrome_left,
                wide_right,
                chrome_center,
                title_y,
                subtitle_y,
                rows_limit,
            );
        } else {
            // A source label too long for its half of the subtitle row keeps its tail there and moves its head to the
            // free right of the title row (wrap_source_label); a label that fits is drawn exactly as before.
            let wrapped = opts.subtitle_right.as_deref().and_then(|right| {
                let title_w = fitted_title
                    .as_deref()
                    .map(|title| measure_text_width(title, layout.text_scale, true))
                    .unwrap_or(0);
                wrap_source_label(
                    right,
                    subtitle_available,
                    opts.subtitle_left.is_some(),
                    row_width.saturating_sub(title_w.saturating_add(12u32.saturating_mul(layout.text_scale))),
                    layout.text_scale,
                )
            });
            let subtitle_right = match &wrapped {
                Some((_, tail)) => Some(tail.as_str()),
                None => opts.subtitle_right.as_deref(),
            };
            if let Some(fitted) = fitted_title.as_deref() {
                text::draw_text_bold_with_factor(
                    img,
                    fitted,
                    chrome_left as i32,
                    title_y as i32,
                    title_color,
                    layout.text_scale,
                    layout.title_factor,
                );
            }
            if let Some((head, _)) = wrapped.as_ref().filter(|(head, _)| !head.is_empty()) {
                let below = text::bold_line_height(layout.text_scale)
                    .saturating_sub(text::regular_line_height(layout.text_scale));
                text::draw_text_right_with_factor(
                    img,
                    head,
                    chrome_right as i32,
                    title_y.saturating_add(below) as i32,
                    subtitle_color,
                    layout.text_scale,
                    layout.label_factor,
                );
            }
            if let Some(left) = opts
                .subtitle_left
                .as_deref()
                .map(str::trim)
                .filter(|text| !text.is_empty())
            {
                let left_width = subtitle_left_width(
                    subtitle_available,
                    subtitle_right,
                    layout.text_scale,
                    6u32.saturating_mul(layout.text_scale),
                );
                let (fitted, truncated) =
                    fit_text_to_width(left, left_width.max(1), layout.text_scale, false);
                if truncated {
                    warn_subtitle_truncated("left", left, &fitted);
                }
                text::draw_text_with_factor(
                    img,
                    &fitted,
                    chrome_left as i32,
                    subtitle_y as i32,
                    subtitle_color,
                    layout.text_scale,
                    layout.label_factor,
                );
            }
            if let Some(center) = opts
                .subtitle_center
                .as_deref()
                .map(str::trim)
                .filter(|text| !text.is_empty())
            {
                let (fitted, truncated) =
                    fit_text_to_width(center, subtitle_available, layout.text_scale, false);
                if truncated {
                    warn_subtitle_truncated("center", center, &fitted);
                }
                text::draw_text_with_factor(
                    img,
                    &fitted,
                    centered_text_left(&fitted, chrome_center, layout.text_scale, false),
                    subtitle_y as i32,
                    subtitle_color,
                    layout.text_scale,
                    layout.label_factor,
                );
            }
            if let Some(right) = subtitle_right
                .map(str::trim)
                .filter(|text| !text.is_empty())
            {
                let right_width = subtitle_right_width(
                    subtitle_available,
                    opts.subtitle_left.is_some(),
                    right,
                    layout.text_scale,
                );
                let (fitted, truncated) =
                    fit_text_to_width(right, right_width.max(1), layout.text_scale, false);
                if truncated {
                    warn_subtitle_truncated("right", right, &fitted);
                }
                text::draw_text_right_with_factor(
                    img,
                    &fitted,
                    chrome_right as i32,
                    subtitle_y as i32,
                    subtitle_color,
                    layout.text_scale,
                    layout.label_factor,
                );
            }
        }
    } else {
        let metadata = joined_subtitle_metadata(opts);
        let row_gap = 14u32.saturating_mul(layout.text_scale.max(1));
        let (fitted_title, fitted_metadata) = fit_chrome_title_metadata(
            opts.title.as_deref(),
            metadata.as_deref(),
            row_width,
            row_gap,
            layout.text_scale,
        );

        if let Some(ref title) = fitted_title {
            let title_x = if fitted_metadata.is_none()
                && matches!(opts.presentation.chrome.title_anchor, TitleAnchor::Center)
            {
                centered_text_left(title, chrome_center, layout.text_scale, true)
            } else {
                chrome_left as i32
            };
            text::draw_text_bold(
                img,
                title,
                title_x,
                title_y as i32,
                title_color,
                layout.text_scale,
            );
        }
        if let Some(ref metadata) = fitted_metadata {
            text::draw_text_right(
                img,
                metadata,
                chrome_right as i32,
                subtitle_y as i32,
                subtitle_color,
                layout.text_scale,
            );
        }
    }
    draw_frame_outlines(
        img,
        layout,
        opts,
        projected_pixels_ref,
        domain_frame_rect,
        domain_clip_rect,
        projection_clip_mask_present,
    );
    let chrome_ms = chrome_start.elapsed().as_millis();

    let colorbar_start = Instant::now();
    if opts.colorbar {
        let colorbar_orientation = opts.presentation.colorbar.orientation;
        let (cbar_x, cbar_y, cbar_w) = colorbar_anchor_rect(
            layout,
            colorbar_orientation,
            opts.domain_frame,
            domain_frame_rect,
        );
        let levels = colorbar_levels_for_ticks(&opts.cmap);
        let (ticks, texts) = legend_labels(&opts.cmap, opts.cbar_tick_step, &opts.cbar_names);
        let (bar_x, bar_y, bar_w, bar_h) = colorbar::draw_pointed_ends(
            img,
            &opts.cmap,
            (cbar_x, cbar_y, cbar_w, layout.cbar_h),
            matches!(colorbar_orientation, ColorbarOrientation::VerticalRight),
            opts.presentation.colorbar,
        );
        match colorbar_orientation {
            ColorbarOrientation::HorizontalBottom => {
                colorbar::draw_colorbar(
                    img,
                    &opts.cmap,
                    bar_x,
                    bar_y,
                    bar_w,
                    bar_h,
                    opts.colorbar_mode,
                    opts.presentation.colorbar,
                );
                if levels.len() >= 2 {
                    let lo = levels[0];
                    let hi = levels[levels.len() - 1];
                    let range = hi - lo;
                    if range > 0.0 {
                        let tick_positions: Vec<f64> = ticks
                            .iter()
                            .map(|t| legend_tick_position(&opts.cmap, *t, lo, range))
                            .collect();
                        colorbar::draw_colorbar_ticks(
                            img,
                            bar_x,
                            bar_y,
                            bar_w,
                            &tick_positions,
                            opts.presentation.colorbar.tick_color,
                        );
                        let tick_y = bar_y.saturating_sub(layout.label_gap) as i32;
                        let label_color = opts.presentation.colorbar.label_color;
                        for (_, lx, label) in filter_tick_labels_at(
                            &ticks,
                            &texts,
                            &tick_positions,
                            bar_x,
                            bar_w,
                            bar_x,
                            bar_x.saturating_add(bar_w),
                            img.width(),
                            layout.text_scale,
                        ) {
                            text::draw_text_with_factor(
                                img,
                                &label,
                                lx,
                                tick_y,
                                label_color,
                                layout.text_scale,
                                layout.label_factor,
                            );
                        }
                    }
                }
            }
            ColorbarOrientation::VerticalRight => {
                colorbar::draw_vertical_colorbar(
                    img,
                    &opts.cmap,
                    bar_x,
                    bar_y,
                    bar_w,
                    bar_h,
                    opts.colorbar_mode,
                    opts.presentation.colorbar,
                );
                if levels.len() >= 2 {
                    let lo = levels[0];
                    let hi = levels[levels.len() - 1];
                    let range = hi - lo;
                    if range > 0.0 {
                        let tick_positions: Vec<f64> = ticks
                            .iter()
                            .map(|t| legend_tick_position(&opts.cmap, *t, lo, range))
                            .collect();
                        colorbar::draw_vertical_colorbar_ticks(
                            img,
                            bar_x,
                            bar_y,
                            bar_w,
                            bar_h,
                            &tick_positions,
                            opts.presentation.colorbar.tick_color,
                        );
                        let label_color = opts.presentation.colorbar.label_color;
                        let label_x = bar_x
                            .saturating_add(bar_w)
                            .saturating_add(6u32.saturating_mul(layout.text_scale.max(1)))
                            as i32;
                        for (_, ly, label) in filter_vertical_tick_labels_at(
                            &ticks,
                            &texts,
                            &tick_positions,
                            bar_y,
                            bar_h,
                            bar_y,
                            bar_y.saturating_add(bar_h),
                            img.height(),
                            layout.text_scale,
                        ) {
                            text::draw_text_with_factor(
                                img,
                                &label,
                                label_x,
                                ly,
                                label_color,
                                layout.text_scale,
                                layout.label_factor,
                            );
                        }
                    }
                }
            }
        }
        if let Some(units) = opts.colorbar_units.as_deref().filter(|s| !s.trim().is_empty()) {
            let units = units.trim();
            let width = text::text_width_with_factor(
                units, layout.text_scale, layout.label_factor);
            let height = text::regular_line_height_with_factor(
                layout.text_scale, layout.label_factor);
            let gap = 4u32.saturating_mul(layout.text_scale.max(1));
            let mut vertical_label = None;
            let (x, y) = match colorbar_orientation {
                ColorbarOrientation::HorizontalBottom => (
                    cbar_x.saturating_sub(width.saturating_add(gap)),
                    cbar_y.saturating_add(layout.cbar_h).saturating_sub(height),
                ),
                ColorbarOrientation::VerticalRight
                    if cbar_y >= height + gap
                        && width <= img.width().saturating_sub(cbar_x) => (
                    cbar_x.saturating_add(cbar_w / 2)
                        .saturating_sub(width / 2).max(cbar_x),
                    cbar_y - height - gap,
                ),
                ColorbarOrientation::VerticalRight => {
                    // The header belongs to the map's title and timestamps.
                    // If the label has no complete row within the legend
                    // column, retain every glyph in the side margin.
                    let tick_width = texts.iter().map(|label| {
                        text::text_width_with_factor(
                            label, layout.text_scale, layout.label_factor)
                    }).max().unwrap_or(0);
                    let label = text::vertical_text(units, layout.text_scale, layout.label_factor);
                    let legend_left = cbar_x.saturating_add(cbar_w)
                        .saturating_add(6 * layout.text_scale.max(1))
                        .saturating_add(tick_width).saturating_add(gap);
                    let spare_width = img.width().saturating_sub(legend_left);
                    let position = (
                        legend_left.saturating_add(spare_width.saturating_sub(label.width) / 2),
                        cbar_y.saturating_add(layout.cbar_h / 2).saturating_sub(label.height / 2),
                    );
                    vertical_label = Some(label);
                    position
                }
            };
            if let Some(label) = vertical_label {
                label.draw(img, x, y, opts.presentation.colorbar.label_color);
            } else {
                text::draw_text_with_factor(
                    img, units,
                    x.min(img.width().saturating_sub(width)) as i32,
                    y.min(img.height().saturating_sub(height)) as i32,
                    opts.presentation.colorbar.label_color, layout.text_scale,
                    layout.label_factor,
                );
            }
        }
    } else if !opts.line_key.is_empty() {
        // The key in the bar's slot (line_key), in the fixed chrome's own face and sizes: beside the frame from the
        // bar's top to the canvas's right margin, or under it across the bar's width.
        let orientation = opts.presentation.colorbar.orientation;
        let (cbar_x, cbar_y, cbar_w) = colorbar_anchor_rect(layout, orientation, opts.domain_frame, domain_frame_rect);
        let margin = 6u32.saturating_mul(layout.text_scale.max(1));
        let slot = match orientation {
            ColorbarOrientation::VerticalRight => crate::line_key::KeySlot {
                x: cbar_x, y: cbar_y, w: img.width().saturating_sub(margin).saturating_sub(cbar_x), h: layout.cbar_h,
                flow: crate::line_key::KeyFlow::Column,
            },
            _ => crate::line_key::KeySlot {
                x: cbar_x, y: cbar_y, w: cbar_w, h: img.height().saturating_sub(margin).saturating_sub(cbar_y),
                flow: crate::line_key::KeyFlow::Rows,
            },
        };
        let scale = layout.text_scale;
        let width = move |text: &str, factor: f32| text::text_width_bold_with_factor(text, scale, factor);
        let line_h = move |factor: f32| text::bold_line_height_with_factor(scale, factor);
        let face = crate::line_key::KeyFace { width: &width, line_h: &line_h };
        draw_line_key_in(img, slot, &opts.line_key, layout.label_factor, &face, opts.presentation.chrome.subtitle_color,
                         &move |img: &mut RgbaImage, value: &str, x: i32, y: i32, color: Rgba, factor: f32| {
                             text::draw_text_bold_with_factor(img, value, x, y, color, scale, factor)
                         });
    }
    let colorbar_ms = colorbar_start.elapsed().as_millis();

    (chrome_ms, colorbar_ms)
}

/// Lay out and draw a map's line key in `slot`, as large as the slot holds it, from `largest` down to seven tenths
/// of it (line_key). A roster the slot cannot hold whole is drawn cut, and the render says so once.
fn draw_line_key_in(
    img: &mut RgbaImage,
    slot: crate::line_key::KeySlot,
    key: &[(String, Rgba)],
    largest: f32,
    face: &crate::line_key::KeyFace,
    text_color: Rgba,
    draw: &dyn Fn(&mut RgbaImage, &str, i32, i32, Rgba, f32),
) {
    let labels: Vec<&str> = key.iter().map(|(label, _)| label.as_str()).collect();
    let colors: Vec<Rgba> = key.iter().map(|(_, color)| *color).collect();
    let layout = crate::line_key::layout_line_key(&labels, slot, largest, largest * 0.72, face);
    if !layout.whole {
        crate::advisory::advise_once(
            format!("line-key-cut\u{1}{}\u{1}{}x{}", labels.len(), slot.w, slot.h),
            format!(
                "WARN: a map's key of {} labels does not fit whole in its {} x {} px legend slot; each label keeps its number and is cut to its room",
                labels.len(),
                slot.w,
                slot.h
            ),
        );
    }
    crate::line_key::draw_line_key(img, &layout, &colors, text_color, draw);
}

/// The map's rectangular frame, the domain frame outline and the domain
/// boundary: shared by the fixed-canvas chrome and the planned chrome.
fn draw_frame_outlines(
    img: &mut RgbaImage,
    layout: &Layout,
    opts: &RenderOpts,
    projected_pixels_ref: Option<&[Option<(f32, f32)>]>,
    domain_frame_rect: Option<LocalRect>,
    domain_clip_rect: Option<LocalRect>,
    projection_clip_mask_present: bool,
) {
    if let Some(frame) = opts.presentation.chrome.frame_color {
        let draw_rectangular_frame = opts.domain_frame.is_none() && !projection_clip_mask_present;
        if draw_rectangular_frame {
            let map_right = layout.map_x + layout.map_w.saturating_sub(1);
            let map_bottom = layout.map_y + layout.map_h.saturating_sub(1);
            for px in layout.map_x..=map_right.min(img.width().saturating_sub(1)) {
                if layout.map_y < img.height() {
                    img.put_pixel(px, layout.map_y, frame.to_image_rgba());
                }
                if map_bottom < img.height() {
                    img.put_pixel(px, map_bottom, frame.to_image_rgba());
                }
            }
            for py in layout.map_y..=map_bottom.min(img.height().saturating_sub(1)) {
                if layout.map_x < img.width() {
                    img.put_pixel(layout.map_x, py, frame.to_image_rgba());
                }
                if map_right < img.width() {
                    img.put_pixel(map_right, py, frame.to_image_rgba());
                }
            }
        }
    }

    if let Some(frame) = opts.domain_frame {
        if let Some(rect) = domain_frame_rect {
            if !matches!(frame.source, DomainFrameSource::RasterAlpha) {
                let frame_style = opts
                    .presentation
                    .domain_frame_style(frame.outline_color.into(), frame.outline_width);
                if frame_style.visible {
                    draw_local_rect_outline(
                        img,
                        layout,
                        rect,
                        frame_style.color,
                        frame_style.width,
                    );
                }
            }
        }
    }

    if let Some(domain_boundary) = opts.presentation.domain_boundary {
        if domain_boundary.visible {
            if let Some(rect) = domain_clip_rect.filter(|_| domain_frame_rect.is_none()) {
                draw_local_rect_outline(
                    img,
                    layout,
                    rect,
                    domain_boundary.color,
                    domain_boundary.width,
                );
            } else {
                let drew_grid_boundary = match (&opts.projected_grid, projected_pixels_ref) {
                    (Some(grid), Some(pixel_points)) => draw_projected_grid_boundary(
                        img,
                        layout,
                        grid,
                        pixel_points,
                        domain_boundary.color,
                        domain_boundary.width,
                    ),
                    _ => false,
                };
                if !drew_grid_boundary {
                    let map_right = layout.map_x + layout.map_w.saturating_sub(1);
                    let map_bottom = layout.map_y + layout.map_h.saturating_sub(1);
                    draw::draw_polyline_aa(
                        img,
                        &[
                            (layout.map_x as f64, layout.map_y as f64),
                            (map_right as f64, layout.map_y as f64),
                            (map_right as f64, map_bottom as f64),
                            (layout.map_x as f64, map_bottom as f64),
                            (layout.map_x as f64, layout.map_y as f64),
                        ],
                        domain_boundary.color,
                        domain_boundary.width,
                    );
                }
            }
        }
    }
}

/// The planned header's text for `opts`, as draw_planned_chrome composes it.
fn planned_header_text(opts: &RenderOpts) -> PlanHeaderText {
    PlanHeaderText::compose(
        opts.title.as_deref(),
        opts.colorbar_units.as_deref().filter(|_| opts.colorbar),
        opts.subtitle_left.as_deref(),
        opts.subtitle_center.as_deref(),
        opts.subtitle_right.as_deref(),
    )
}

/// `opts` on a taller canvas when its planned header must wrap onto more rows than the plan for its canvas gave it
/// (chrome_plan::wrapped_plan_header): the plan with the taller header is registered at the new canvas size, so the
/// map and the bar sit below every row and nothing overlaps. None -- `opts` is drawn as it is -- with no plan, or a
/// header its planned rows hold.
fn planned_header_growth(opts: &RenderOpts) -> Option<RenderOpts> {
    let plan = opts.canvas_plan()?;
    if plan.header.h == 0 || plan.header_rows == 0 {
        return None;
    }
    let header = planned_header_text(opts);
    if !crate::chrome_plan::plan_header_cuts(&plan, &header) {
        return None;
    }
    let wrapped = crate::chrome_plan::wrapped_plan_header(&plan, &header);
    let height = crate::chrome_plan::wrapped_header_height(&plan, &wrapped);
    if height <= plan.header.h {
        return None;
    }
    let rows = (wrapped.title_lines.len().max(1) + wrapped.meta_lines.len()).min(u8::MAX as usize) as u8;
    let grown = plan.with_header_height(height, rows);
    crate::layout_plan::register_canvas_plan(grown);
    let mut grown_opts = opts.clone();
    grown_opts.height = grown.canvas_h;
    Some(grown_opts)
}

/// The chrome of a planned canvas: the header across the content width,
/// the frame outlines, and the colour bar at exactly the map's length.
#[allow(clippy::too_many_arguments)]
fn draw_planned_chrome(
    img: &mut RgbaImage,
    layout: &Layout,
    plan: &CanvasPlan,
    opts: &RenderOpts,
    projected_pixels_ref: Option<&[Option<(f32, f32)>]>,
    domain_frame_rect: Option<LocalRect>,
    domain_clip_rect: Option<LocalRect>,
    projection_clip_mask_present: bool,
) -> (u128, u128) {
    let chrome_start = Instant::now();
    let header = planned_header_text(opts);
    // A header its planned rows hold is drawn on them as always; one they would cut wraps onto more rows, which
    // planned_header_growth gave the canvas before it was drawn.
    let cut = if crate::chrome_plan::plan_header_cuts(plan, &header) {
        let wrapped = crate::chrome_plan::wrapped_plan_header(plan, &header);
        crate::chrome_plan::draw_wrapped_plan_header(
            img,
            plan,
            &wrapped,
            opts.presentation.chrome.title_color,
            opts.presentation.chrome.subtitle_color,
        );
        wrapped.cut
    } else {
        draw_plan_header(
            img,
            plan,
            &header,
            opts.presentation.chrome.title_color,
            opts.presentation.chrome.subtitle_color,
        )
    };
    if cut {
        let full = [header.title.as_str(), header.when.as_deref().unwrap_or(""), header.meta.as_str()]
            .join(" / ");
        warn_subtitle_truncated("header", &full, "(cut to fit)");
    }
    draw_frame_outlines(
        img,
        layout,
        opts,
        projected_pixels_ref,
        domain_frame_rect,
        domain_clip_rect,
        projection_clip_mask_present,
    );
    let chrome_ms = chrome_start.elapsed().as_millis();

    let colorbar_start = Instant::now();
    if opts.colorbar {
        if let Some(bar) = plan.bar {
            let levels = colorbar_levels_for_ticks(&opts.cmap);
            if levels.len() >= 2 {
                let (ticks, texts) = legend_labels(&opts.cmap, opts.cbar_tick_step, &opts.cbar_names);
                draw_plan_colorbar(
                    img,
                    plan,
                    bar,
                    plan.bar_side,
                    &opts.cmap,
                    opts.colorbar_mode,
                    opts.presentation.colorbar,
                    &ticks,
                    &texts,
                    levels[0],
                    levels[levels.len() - 1],
                );
            }
        }
    } else if let (false, Some(bar)) = (opts.line_key.is_empty(), plan.bar) {
        // The key in the bar's slot (line_key): beside the map from its top to the content's right edge (the
        // header's), or under it across the map to the canvas's bottom margin. The map box is the plan's either way.
        let margin = plan.header.x;
        let slot = match plan.bar_side {
            BarSide::Right => crate::line_key::KeySlot {
                x: bar.x, y: bar.y, w: plan.canvas_w.saturating_sub(margin).saturating_sub(bar.x), h: bar.h,
                flow: crate::line_key::KeyFlow::Column,
            },
            BarSide::Bottom => crate::line_key::KeySlot {
                x: bar.x, y: bar.y, w: bar.w, h: img.height().saturating_sub(margin).saturating_sub(bar.y),
                flow: crate::line_key::KeyFlow::Rows,
            },
        };
        let width = |value: &str, size: f32| text::text_width_px(value, size, true);
        let line_h = |size: f32| text::line_height_px(size, true);
        let face = crate::line_key::KeyFace { width: &width, line_h: &line_h };
        draw_line_key_in(img, slot, &opts.line_key, plan.tick_px, &face, opts.presentation.chrome.subtitle_color,
                         &|img: &mut RgbaImage, value: &str, x: i32, y: i32, color: Rgba, size: f32| {
                             text::draw_text_px(img, value, x, y, color, size, true)
                         });
    }
    (chrome_ms, colorbar_start.elapsed().as_millis())
}

fn render_to_image_profile_inner(
    data: &[f64],
    ny: usize,
    nx: usize,
    opts: &RenderOpts,
) -> (RgbaImage, RenderImageTiming) {
    let total_start = Instant::now();
    let layout_start = Instant::now();
    let has_title = opts.title.is_some()
        || opts.subtitle_left.is_some()
        || opts.subtitle_center.is_some()
        || opts.subtitle_right.is_some();
    // A fitted source line's header rows (HEADER_SHIFT): the canvas was made that much taller, and everything under
    // the header moves down by it, laid out as on the canvas it was asked for.
    let header_shift = HEADER_SHIFT.with(std::cell::Cell::get).min(opts.height.saturating_sub(1));
    // A line key takes the colour bar's slot, so a keyed map's box is a colour-bar map's (line_key).
    let mut layout = compute_effective_layout(
        opts.width,
        opts.height - header_shift,
        opts.legend_slot(),
        has_title,
        opts.presentation,
        opts.chrome_scale,
        opts.domain_frame.is_some(),
        opts.member_plan.or_else(|| canvas_plan_for(opts.width, opts.height - header_shift)),
    );
    fit_map_viewport_layout_to_extent(
        &mut layout,
        opts.width,
        opts.legend_slot(),
        opts.presentation.colorbar.orientation,
        opts.domain_frame,
        opts.map_extent.as_ref(),
    );
    if header_shift > 0 {
        layout.map_y += header_shift;
        layout.cbar_y += header_shift;
        layout.title_y += header_shift;
        layout.subtitle_y += header_shift;
    }
    let layout_ms = layout_start.elapsed().as_millis();

    let projected_pixel_start = Instant::now();
    let projected_pixels = match (&opts.projected_grid, &opts.map_extent) {
        (Some(grid), Some(extent)) if grid.nx == nx && grid.ny == ny => {
            Some(projected_grid_to_pixels_cached(grid, extent, &layout))
        }
        _ => None,
    };
    let projected_pixel_ms = projected_pixel_start.elapsed().as_millis();
    let overlay_padding_px = overlay_frame_padding_px(opts, &layout);
    let planned_full_frame = layout
        .plan
        .is_some_and(|plan| !plan.aspect_clamped && opts.inverse_projected_grid.is_none());
    let domain_frame_rect = match (
        opts.domain_frame,
        opts.projected_grid.as_ref(),
        projected_pixels.as_deref(),
    ) {
        // A planned map is the grid's own box, edge to edge: the frame is
        // the whole map rectangle, with no coverage scan that could leave
        // the last antialiased pixel row outside it.
        (Some(frame), _, _) if planned_full_frame => compute_domain_frame_rect(
            DomainFrame { inset_px: 0, ..frame },
            layout.map_w,
            layout.map_h,
        ),
        (Some(frame), Some(grid), Some(pixel_points))
            if matches!(frame.source, DomainFrameSource::ProjectedGrid) =>
        {
            compute_projected_domain_frame_rect(
                frame,
                grid,
                pixel_points,
                layout.map_w,
                layout.map_h,
                overlay_padding_px,
                // An inverse-raster render is, by construction, a regular
                // lat/lon field resampled into a different presentation
                // projection: its footprint curves, so the inscribed
                // rectangle is not its frame.
                opts.inverse_projected_grid.is_none(),
            )
        }
        (Some(frame), _, _) if matches!(frame.source, DomainFrameSource::RasterAlpha) => None,
        (Some(frame), _, _) => compute_domain_frame_rect(frame, layout.map_w, layout.map_h),
        _ => None,
    };
    let polygon_clip_rect = domain_frame_rect
        .filter(|_| matches!(opts.domain_frame, Some(frame) if frame.clear_outside))
        .map(|rect| {
            (
                (layout.map_x + rect.min_x) as i32,
                (layout.map_y + rect.min_y) as i32,
                (layout.map_x + rect.max_x) as i32,
                (layout.map_y + rect.max_y) as i32,
            )
        })
        .unwrap_or_else(|| {
            let map_right = layout.map_x.saturating_add(layout.map_w).saturating_sub(1) as i32;
            let map_bottom = layout.map_y.saturating_add(layout.map_h).saturating_sub(1) as i32;
            (
                layout.map_x as i32,
                layout.map_y as i32,
                map_right,
                map_bottom,
            )
        });

    let canvas_background = if opts.background == Rgba::WHITE {
        opts.presentation.canvas_background
    } else {
        opts.background
    };
    let map_background = if opts.background == Rgba::WHITE {
        opts.presentation.map_background
    } else {
        opts.background
    };
    let draw_static_polygons = draw_static_polygons_for_render(data, opts);
    let (mut img, background_ms, polygon_fill_ms) = cached_static_base_image(
        opts,
        &layout,
        opts.map_extent.as_ref(),
        domain_frame_rect,
        canvas_background,
        map_background,
        polygon_clip_rect,
        draw_static_polygons,
    );
    let variable_timing = draw_variable_layers(
        &mut img,
        data,
        ny,
        nx,
        opts,
        &layout,
        projected_pixels.as_deref(),
        domain_frame_rect,
        overlay_padding_px,
        polygon_clip_rect,
        canvas_background,
    );
    let effective_domain_frame_rect = variable_timing.domain_frame_rect.or(domain_frame_rect);
    let effective_domain_clip_rect = variable_timing
        .domain_clip_rect
        .or(effective_domain_frame_rect);
    let (chrome_ms, colorbar_ms) = draw_chrome_and_colorbar(
        &mut img,
        &layout,
        opts,
        projected_pixels.as_deref(),
        effective_domain_frame_rect,
        variable_timing.domain_clip_rect,
        variable_timing.projection_clip_mask_present,
        has_title,
    );

    let timing = RenderImageTiming {
        layout_ms,
        background_ms,
        polygon_fill_ms,
        projected_pixel_ms,
        rasterize_ms: variable_timing.rasterize_ms,
        raster_blit_ms: variable_timing.raster_blit_ms,
        linework_ms: variable_timing.linework_ms,
        contour_ms: variable_timing.contour_ms,
        contour_bucket_ms: variable_timing.contour_profile.bucket_ms,
        contour_extrema_ms: variable_timing.contour_profile.extrema_ms,
        contour_label_draw_ms: variable_timing.contour_profile.label_draw_ms,
        contour_segment_count: variable_timing.contour_profile.segment_count,
        barb_ms: variable_timing.barb_ms,
        outside_frame_clear_ms: variable_timing.outside_frame_clear_ms,
        chrome_ms,
        colorbar_ms,
        downsample_ms: 0,
        postprocess_ms: 0,
        total_ms: total_start.elapsed().as_millis(),
        map_x: layout.map_x,
        map_y: layout.map_y,
        map_w: layout.map_w,
        map_h: layout.map_h,
        // Set true here because nothing in this function moves the map
        // after the layout; `save_png_profile_with_options_and_style`
        // folds each post-render pass's reported offset into the
        // rectangle, clips the rectangle to the pixels that survive in
        // the written image, and clears this only when none survive.
        plot_rect_describes_the_png: true,
        map_clip_left: 0.0,
        map_clip_right: 0.0,
        map_clip_top: 0.0,
        map_clip_bottom: 0.0,
        image_w: img.width(),
        image_h: img.height(),
        postprocess_offset_x: 0,
        centring_right_px: centring_right(&layout, opts, domain_frame_rect),
        postprocess_offset_y: 0,
        has_projected_grid: opts.projected_grid.is_some(),
        has_inverse_raster: opts.inverse_projected_grid.is_some(),
        projection_clip_mask_present: variable_timing.projection_clip_mask_present,
        domain_clip_rect: effective_domain_clip_rect
            .map(|rect| [rect.min_x, rect.max_x, rect.min_y, rect.max_y]),
    };

    (img, timing)
}

/// The note of a radar map on a dry day: its values are there and all of them lie below the first colour of its scale.
/// `None` for any other field, for a radar field with no value at all, and for a map that has an echo to draw.
///
/// WHAT BREAKAGE THIS PREVENTS: the first forecast of WOOF's README, on a dry morning over Oklahoma (24 Dec 2026),
/// opened with a reflectivity map that said "No values to plot", as if the run had failed.
pub(crate) fn no_echo_note(request: &crate::request::MapRenderRequest) -> Option<crate::empty_note::EmptyNote> {
    if request.field.units != "dBZ" {
        return None;
    }
    let floor = request.scale.resolved_discrete().mask_below.filter(|floor| *floor > 0.0)?;
    // A mesh map holds its values on the cells, over a placeholder grid with none.
    let cells = request.mesh_cells.iter().flat_map(|mesh| &mesh.cells).filter_map(|cell| cell.value);
    let mut values = request.field.values.iter().map(|value| f64::from(*value)).chain(cells)
        .filter(|value| value.is_finite()).peekable();
    values.peek()?;
    values.all(|value| value < floor)
        .then(|| crate::empty_note::EmptyNote::Always(format!("No echo of {floor} dBZ or more")))
}

/// Draw `note` centred on the map rectangle of a finished image, on a panel
/// in the canvas colour with a hairline in the frame colour, so it reads as
/// a statement about the map rather than as data.
fn draw_empty_map_note(img: &mut RgbaImage, timing: &RenderImageTiming, note: &str, opts: &RenderOpts) {
    // The frame that is drawn, where it is narrower than the map's place: on a domain taller than wide the note of a
    // chance map ran over the colour bar beside the frame (three members over Iowa, 21 May 2024).
    let (map_x, map_y, map_w, map_h) = match timing.domain_clip_rect {
        Some([left, right, top, bottom]) if right >= left + 39 && bottom >= top + 23 => {
            (timing.map_x + left, timing.map_y + top, right - left + 1, bottom - top + 1)
        }
        _ => (timing.map_x, timing.map_y, timing.map_w, timing.map_h),
    };
    if map_w < 40 || map_h < 24 {
        return;
    }
    // The face the rest of the chrome uses: Source Sans 3 on a fixed
    // canvas, the planned chrome face otherwise (the run's layout is
    // automatic, or this panel planned its own canvas).
    let fixed = opts.member_plan.is_none()
        && matches!(
            crate::layout_plan::layout_mode(),
            crate::layout_plan::LayoutMode::Fixed
        )
        && canvas_plan_for(opts.width, opts.height).is_none();
    let width_at = |text: &str, size: f32| {
        if fixed {
            text::text_width_bold_with_factor(text, 1, size / 15.0)
        } else {
            text::text_width_px(text, size, true)
        }
    };
    let mut size = (timing.map_h as f32 / 28.0).clamp(10.0, 22.0);
    let mut text_w = width_at(note, size);
    while text_w + 2 * (size * 0.8) as u32 > map_w.saturating_sub(8) && size > 10.0 {
        size -= 1.0;
        text_w = width_at(note, size);
    }
    let mut pad = (size * 0.8).round() as u32;
    // A note wider than the map even at the smallest size is wrapped at its spaces. THE BREAKAGE THIS PREVENTS (a
    // four-panel sheet at 640x480, 15 Dec 2026): "Not diagnosed anywhere at this time" was drawn on one line past
    // both sides of its map.
    let mut lines = vec![note.to_string()];
    if text_w + 4 > map_w.saturating_sub(4) {
        pad = pad.min(4);
        let room = map_w.saturating_sub(4 + 2 * pad);
        lines.clear();
        for word in note.split_whitespace() {
            match lines.last_mut() {
                Some(line) if width_at(&format!("{line} {word}"), size) <= room => {
                    line.push(' ');
                    line.push_str(word);
                }
                _ => lines.push(word.to_string()),
            }
        }
        text_w = lines.iter().map(|line| width_at(line, size)).max().unwrap_or(0);
    }
    let line_h = if fixed {
        text::bold_line_height_with_factor(1, size / 15.0)
    } else {
        text::line_height_px(size, true)
    };
    let box_w = (text_w + 2 * pad).min(map_w.saturating_sub(4));
    let box_h = line_h * lines.len() as u32 + pad;
    let box_x = map_x + (map_w.saturating_sub(box_w)) / 2;
    let box_y = map_y + (map_h.saturating_sub(box_h)) / 2;
    let fill = opts.presentation.canvas_background;
    let edge = opts.presentation.colorbar.frame_color;
    for y in box_y..(box_y + box_h).min(img.height()) {
        for x in box_x..(box_x + box_w).min(img.width()) {
            let on_edge = y == box_y || x == box_x || y + 1 == box_y + box_h || x + 1 == box_x + box_w;
            let color = if on_edge { edge } else { fill };
            img.put_pixel(x, y, image::Rgba([color.r, color.g, color.b, 255]));
        }
    }
    let color = opts.presentation.chrome.title_color;
    let text_h = line_h as f32 * lines.len() as f32;
    for (index, line) in lines.iter().enumerate() {
        let text_x = (box_x + (box_w.saturating_sub(width_at(line, size))) / 2) as i32;
        let text_y =
            (box_y as f32 + (box_h as f32 - text_h) / 2.0 + line_h as f32 * index as f32).round() as i32;
        if fixed {
            text::draw_text_bold_with_factor(img, line, text_x, text_y, color, 1, size / 15.0);
        } else {
            text::draw_text_px(img, line, text_x, text_y, color, size, true);
        }
    }
}

pub fn render_to_image_profile(
    data: &[f64],
    ny: usize,
    nx: usize,
    opts: &RenderOpts,
) -> (RgbaImage, RenderImageTiming) {
    // A planned header its rows would cut is given a taller canvas before anything is drawn (planned_header_growth).
    let planned = planned_header_growth(opts);
    let opts = planned.as_ref().unwrap_or(opts);
    // A render worker waiting on its own parallel raster can pick up another map and draw it whole, here, inside the
    // first. The header growth this thread holds (HEADER_SHIFT, HEADER_NEED) is the first map's: the second is drawn
    // from none, and the first finds its own again.
    let held = (HEADER_SHIFT.with(|shift| shift.replace(0)), HEADER_NEED.with(|need| need.get()));
    // A source line laid out on header rows of its own (draw_fitted_header) asks for their height in its first
    // drawing; the picture is then drawn again on a canvas that much taller, the map at its own size under the rows.
    HEADER_NEED.with(|need| need.set(0));
    let (mut image, mut timing) = render_to_image_profile_unnoted(data, ny, nx, opts);
    let factor = opts.supersample_factor.max(1);
    let mut grown: Option<RenderOpts> = None;
    let mut shift = 0u32;
    // A header held against the canvas top moves down less than the canvas grows, so a second growth can be asked.
    for _ in 0..4 {
        let need = HEADER_NEED.with(|need| need.replace(0));
        if need <= shift {
            break;
        }
        let rows = need.div_ceil(factor);
        let mut taller = opts.clone();
        taller.height = opts.height.saturating_add(rows);
        shift = rows * factor;
        HEADER_SHIFT.with(|cell| cell.set(shift));
        (image, timing) = render_to_image_profile_unnoted(data, ny, nx, &taller);
        grown = Some(taller);
    }
    HEADER_SHIFT.with(|cell| cell.set(held.0));
    HEADER_NEED.with(|need| need.set(held.1));
    let opts = grown.as_ref().unwrap_or(opts);
    if let Some(note) = crate::empty_note::empty_map_note(data, opts) {
        draw_empty_map_note(&mut image, &timing, &note, opts);
    }
    (image, timing)
}

fn render_to_image_profile_unnoted(
    data: &[f64],
    ny: usize,
    nx: usize,
    opts: &RenderOpts,
) -> (RgbaImage, RenderImageTiming) {
    let factor = opts.supersample_factor.max(1);
    if factor == 1 {
        return render_to_image_profile_inner(data, ny, nx, opts);
    }

    let total_start = Instant::now();
    let scaled_opts = scale_render_opts_for_supersample(opts, factor);
    let (hires, mut timing) = render_to_image_profile_inner(data, ny, nx, &scaled_opts);
    let downsample_start = Instant::now();

    // Upstream gates a cuda downsample+sharpen fast-path here; this port
    // always takes the CPU Lanczos path.
    let image_opt: Option<RgbaImage> = None;

    let image = match image_opt {
        Some(img) => img,
        None => {
            let image = resize(&hires, opts.width, opts.height, FilterType::Lanczos3);
            if opts.supersample_sharpen {
                sharpen_downsampled_image(&image)
            } else {
                image
            }
        }
    };

    timing.downsample_ms = downsample_start.elapsed().as_millis();
    timing.postprocess_ms = timing.downsample_ms;
    timing.total_ms = total_start.elapsed().as_millis();
    timing.map_x /= factor;
    timing.centring_right_px = timing.centring_right_px.map(|right| right / factor);
    timing.map_y /= factor;
    timing.map_w /= factor;
    timing.map_h /= factor;
    timing.image_w = image.width();
    timing.image_h = image.height();
    if let Some(rect) = timing.domain_clip_rect.as_mut() {
        for value in rect {
            *value /= factor;
        }
    }
    (image, timing)
}

fn sharpen_downsampled_image(image: &RgbaImage) -> RgbaImage {
    filter3x3(
        image,
        &[0.0, -0.22, 0.0, -0.22, 1.88, -0.22, 0.0, -0.22, 0.0],
    )
}

pub fn render_to_image(data: &[f64], ny: usize, nx: usize, opts: &RenderOpts) -> RgbaImage {
    render_to_image_profile(data, ny, nx, opts).0
}

fn row_is_canvas_background(img: &RgbaImage, y: u32, background: Rgba) -> bool {
    let bg = background.to_image_rgba().0;
    (0..img.width()).all(|x| {
        let px = img.get_pixel(x, y).0;
        let diff = px[0].abs_diff(bg[0]) as u16
            + px[1].abs_diff(bg[1]) as u16
            + px[2].abs_diff(bg[2]) as u16
            + px[3].abs_diff(bg[3]) as u16;
        diff <= 6
    })
}

/// Also returns the rows removed off the TOP -- everything in the image
/// moved up by that many pixels.  gpuwm addition (VENDOR.md): until the
/// pass reported it, the plot rectangle could not follow the map and
/// every trimmed panel shipped without a georeference.
pub(crate) fn trim_vertical_canvas_whitespace(
    img: &RgbaImage,
    background: Rgba,
) -> (RgbaImage, u32) {
    if img.height() <= 2 {
        return (img.clone(), 0);
    }

    let first_non_bg = (0..img.height()).find(|&y| !row_is_canvas_background(img, y, background));
    let last_non_bg = (0..img.height()).rfind(|&y| !row_is_canvas_background(img, y, background));

    let (Some(first), Some(last)) = (first_non_bg, last_non_bg) else {
        return (img.clone(), 0);
    };

    let top_pad = 2u32;
    let bottom_pad = 2u32;
    let crop_top = first.saturating_sub(top_pad);
    let crop_bottom = (last.saturating_add(bottom_pad)).min(img.height().saturating_sub(1));
    let crop_h = crop_bottom.saturating_sub(crop_top).saturating_add(1);
    if crop_top == 0 && crop_h == img.height() {
        return (img.clone(), 0);
    }

    (
        crop_imm(img, 0, crop_top, img.width(), crop_h).to_image(),
        crop_top,
    )
}

/// Also returns `(left, top)` -- the columns and rows removed off the
/// left and top edges, i.e. how far everything in the image moved left
/// and up.  gpuwm addition (VENDOR.md): the map-viewport crop is the
/// biggest mover of the three post-render passes (tens of pixels), and
/// until it reported its offset the plot rectangle could not follow the
/// map through it.
pub(crate) fn crop_canvas_whitespace(
    img: &RgbaImage,
    background: Rgba,
    pad: u32,
) -> (RgbaImage, (u32, u32)) {
    if img.width() <= 2 || img.height() <= 2 {
        return (img.clone(), (0, 0));
    }

    let mut min_x = img.width();
    let mut max_x = 0;
    let mut min_y = img.height();
    let mut max_y = 0;
    for y in 0..img.height() {
        for x in 0..img.width() {
            if !pixel_matches_background(*img.get_pixel(x, y), background) {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }

    if min_x > max_x || min_y > max_y {
        return (img.clone(), (0, 0));
    }

    let crop_x = min_x.saturating_sub(pad);
    let crop_y = min_y.saturating_sub(pad);
    let crop_right = max_x.saturating_add(pad).min(img.width().saturating_sub(1));
    let crop_bottom = max_y
        .saturating_add(pad)
        .min(img.height().saturating_sub(1));
    let crop_w = crop_right.saturating_sub(crop_x).saturating_add(1);
    let crop_h = crop_bottom.saturating_sub(crop_y).saturating_add(1);
    if crop_x == 0 && crop_y == 0 && crop_w == img.width() && crop_h == img.height() {
        return (img.clone(), (0, 0));
    }

    (
        crop_imm(img, crop_x, crop_y, crop_w, crop_h).to_image(),
        (crop_x, crop_y),
    )
}

fn pixel_matches_background(px: image::Rgba<u8>, background: Rgba) -> bool {
    if px.0[3] <= 6 {
        return true;
    }

    let bg = background.to_image_rgba().0;
    let diff = px.0[0].abs_diff(bg[0]) as u16
        + px.0[1].abs_diff(bg[1]) as u16
        + px.0[2].abs_diff(bg[2]) as u16
        + px.0[3].abs_diff(bg[3]) as u16;
    diff <= 6
}

/// Also returns the signed horizontal shift it applied to the content
/// (positive = rightward).  gpuwm addition (VENDOR.md): this is the pass
/// every regional domain-framed panel takes, so until it reported its
/// shift no regional panel could publish a georeference at all.
pub(crate) fn center_horizontal_canvas_content(
    img: &RgbaImage,
    background: Rgba,
) -> (RgbaImage, i64) {
    center_horizontal_canvas_content_on_rows(img, background, None, None)
}

/// [`RenderImageTiming::centring_right_px`]. THE BREAKAGE THIS PREVENTS: centred on the numbers themselves, the 24 h
/// temperature maps of a run stood two pixels right of its 6 h precipitation map on one 400 x 300 canvas, because the
/// numbers beside one bar are wider than beside the other, and two maps of one hour did not lie on each other.
fn centring_right(layout: &Layout, opts: &RenderOpts, frame_rect: Option<LocalRect>) -> Option<u32> {
    let side = ColorbarOrientation::VerticalRight;
    (opts.legend_slot() && matches!(opts.presentation.colorbar.orientation, ColorbarOrientation::VerticalRight)).then(|| {
        let (bar_x, _, bar_w) = colorbar_anchor_rect(layout, side, opts.domain_frame, frame_rect);
        bar_x
            .saturating_add(bar_w)
            .saturating_add(6 * layout.text_scale.max(1))
            .saturating_add(text::text_width_with_factor("0.01", layout.text_scale, layout.label_factor))
    })
}

/// The inked columns of `rows` (all rows when None), or None when nothing there is inked.
fn inked_columns(img: &RgbaImage, background: Rgba, rows: Option<(u32, u32)>) -> Option<(u32, u32)> {
    let (top, bottom) = rows.unwrap_or((0, img.height()));
    let mut min_x = img.width();
    let mut max_x = 0;
    for y in top.min(img.height())..bottom.min(img.height()) {
        for x in 0..img.width() {
            if !pixel_matches_background(*img.get_pixel(x, y), background) {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
    }
    (min_x <= max_x).then_some((min_x, max_x))
}

/// gpuwm addition (VENDOR.md): centre on the inked columns of `rows` only -- the plot rows, map and colour bar, which
/// are the same picture at every time of a product -- and move the whole canvas by that, as far as keeps every inked
/// pixel inside it.  Centred on ALL the ink, the header text counted, a frame between hours (a longer header,
/// "+001:15 | Valid 12/18 13:15Z" against "F001 | Valid 12/18 13Z") had its map moved 23 px further than the hourly
/// frames' maps, and an animation of a 15-minute run jumped four times an hour (a recorded run,
/// 2026-11-10).
pub(crate) fn center_horizontal_canvas_content_on_rows(
    img: &RgbaImage,
    background: Rgba,
    rows: Option<(u32, u32)>,
    right: Option<u32>,
) -> (RgbaImage, i64) {
    if img.width() <= 2 {
        return (img.clone(), 0);
    }

    let Some((all_min, all_max)) = inked_columns(img, background, None) else {
        return (img.clone(), 0);
    };
    let (min_x, max_x) = rows
        .and_then(|rows| inked_columns(img, background, Some(rows)))
        .unwrap_or((all_min, all_max));
    let max_x = right.map_or(max_x, |right| right.clamp(min_x, img.width() - 1));

    let left_margin = min_x;
    let right_margin = img.width().saturating_sub(max_x).saturating_sub(1);
    let room_left = -(all_min as i64);
    let room_right = img.width() as i64 - 1 - all_max as i64;
    let shift = ((right_margin as i64 - left_margin as i64) / 2).clamp(room_left.min(0), room_right.max(0));
    if shift == 0 {
        return (img.clone(), 0);
    }

    let mut centered = RgbaImage::from_pixel(img.width(), img.height(), background.to_image_rgba());
    for y in 0..img.height() {
        for x in 0..img.width() {
            let pixel = *img.get_pixel(x, y);
            if pixel_matches_background(pixel, background) {
                continue;
            }

            let dest_x = x as i64 + shift;
            if (0..img.width() as i64).contains(&dest_x) {
                centered.put_pixel(dest_x as u32, y, pixel);
            }
        }
    }

    (centered, shift)
}

pub fn encode_rgba_png_profile_with_options(
    image: &RgbaImage,
    options: &PngWriteOptions,
) -> (Vec<u8>, u128) {
    let encode_start = Instant::now();
    // Filter selection note: `Adaptive` tries all 5 filter types per
    // scanline and picks the best — that's expensive (~30-40% of encode
    // time for typical RGBA8 image content). `Up` is the next-best
    // single-filter choice for our typical map images and is well
    // within 5% of Adaptive's compressed size on this workload.
    let (compression, filter) = match options.compression {
        PngCompressionMode::Default => (CompressionType::Default, PngFilterType::Up),
        PngCompressionMode::Fast => (CompressionType::Fast, PngFilterType::Up),
        PngCompressionMode::Fastest => (CompressionType::Fast, PngFilterType::NoFilter),
    };
    let mut buf = Vec::new();
    let encoder = PngEncoder::new_with_quality(&mut buf, compression, filter);
    encoder
        .write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            ExtendedColorType::Rgba8,
        )
        .expect("PNG encoding failed");
    (buf, encode_start.elapsed().as_millis())
}

pub fn render_to_png_profile_with_options(
    data: &[f64],
    ny: usize,
    nx: usize,
    opts: &RenderOpts,
    png_options: &PngWriteOptions,
) -> (Vec<u8>, RenderPngTiming) {
    let total_start = Instant::now();
    let (image, image_timing) = render_to_image_profile(data, ny, nx, opts);
    let render_to_image_ms = image_timing.total_ms;
    let (buf, png_encode_ms) = encode_rgba_png_profile_with_options(&image, png_options);
    let timing = RenderPngTiming {
        image_timing,
        render_to_image_ms,
        png_encode_ms,
        png_write_ms: 0,
        total_ms: total_start.elapsed().as_millis(),
    };
    (buf, timing)
}

pub fn render_to_png_profile(
    data: &[f64],
    ny: usize,
    nx: usize,
    opts: &RenderOpts,
) -> (Vec<u8>, RenderPngTiming) {
    render_to_png_profile_with_options(data, ny, nx, opts, &PngWriteOptions::default())
}

pub fn render_to_png(data: &[f64], ny: usize, nx: usize, opts: &RenderOpts) -> Vec<u8> {
    render_to_png_profile(data, ny, nx, opts).0
}

#[cfg(test)]
fn reset_projected_pixel_cache_for_tests() {
    PROJECTED_PIXEL_CACHE.with(|cache_cell| {
        *cache_cell.borrow_mut() = None;
    });
    PROJECTED_PIXEL_CACHE_MISSES.with(|count| count.set(0));
}

#[cfg(test)]
fn projected_pixel_cache_miss_count_for_tests() -> usize {
    PROJECTED_PIXEL_CACHE_MISSES.with(Cell::get)
}

mod quiver;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod source_label_wrap_tests {
    use super::*;

    const CREDIT: &str = "Data Source: Environment and Climate Change Canada";

    /// A subtitle row whose right share is just wider than the credit.
    fn row_for_credit() -> u32 {
        2 * measure_text_width(CREDIT, 1, false) + 40
    }

    #[test]
    fn a_label_that_fits_its_share_is_left_alone() {
        assert_eq!(wrap_source_label(CREDIT, row_for_credit(), true, 400, 1), None);
        assert_eq!(wrap_source_label("  ", row_for_credit(), true, 400, 1), None);
    }

    #[test]
    fn the_credit_stays_whole_on_the_subtitle_row_and_the_start_moves_up() {
        let label = format!("WOOF · Init HRDPS 2026-12-10 00Z · {CREDIT}");
        let (head, tail) = wrap_source_label(&label, row_for_credit(), true, 2000, 1).expect("wrapped");
        assert_eq!(head, "WOOF · Init HRDPS 2026-12-10 00Z");
        assert_eq!(tail, CREDIT);
        // A title row with little room shortens our words, never the credit; with none it drops them.
        let (short, tail) = wrap_source_label(&label, row_for_credit(), true, 60, 1).expect("wrapped");
        assert!(short.ends_with("...") && short.len() < head.len(), "{short}");
        assert_eq!(tail, CREDIT);
        let (none, tail) = wrap_source_label(&label, row_for_credit(), true, 0, 1).expect("wrapped");
        assert_eq!((none.as_str(), tail.as_str()), ("", CREDIT));
    }

    #[test]
    fn a_label_with_no_separator_or_a_last_segment_too_long_is_drawn_as_before() {
        let one = CREDIT.repeat(2);
        assert_eq!(wrap_source_label(&one, row_for_credit(), true, 2000, 1), None);
        let long_tail = format!("Init HRDPS 00Z · {one}");
        assert_eq!(wrap_source_label(&long_tail, row_for_credit(), true, 2000, 1), None);
    }

    #[test]
    fn the_marker_is_the_one_hosts_read() {
        assert_eq!(&SOURCE_LABEL_WRAP_MARKER, b"rustwx.source-label-wrap.v1");
    }
}

#[cfg(test)]
mod source_label_fit_tests {
    use super::*;

    const ICON: &str = "Init ICON 2026-12-12 06Z · Deutscher Wetterdienst, modified";
    const IFS: &str = "Init IFS 2026-12-12 06Z · © 2026 ECMWF, CC BY 4.0, modified";
    const ERA5: &str = "ERA5 06Z · Contains modified Copernicus C3S information 2025";
    const GEM: &str = "HRDPS · Data Source: Environment and Climate Change Canada";
    const GEM_INIT: &str = "Init HRDPS 2026-12-12 06Z · Data Source: Environment and Climate Change Canada";
    const CREDIT: &str = "Data Source: Environment and Climate Change Canada";
    const LABELS: [&str; 6] = [ICON, IFS, ERA5, GEM, GEM_INIT, CREDIT];
    const LEFT: &str = "Init 12/12 06Z | F003 | Valid 12/12 09Z | hex | render grid 3.0 km";
    const TITLE: &str = "Composite Reflectivity / UH (Region 3 km) incl. parameterised convection";

    fn width(text: &str) -> u32 {
        measure_text_width(text, 1, false)
    }

    /// Whether the header as drawn before the fit kept `label` whole: in its share of the subtitle row, or wrapped
    /// with its head whole on the title row.
    fn whole_before(label: &str, available: u32, title_free: u32) -> bool {
        width(label) <= subtitle_right_width(available, true, label, 1).max(1)
            || matches!(wrap_source_label(label, available, true, title_free, 1),
                Some((head, tail)) if format!("{head} · {tail}") == label)
    }

    /// The fit for a header row `row` wide under `title`, as the chrome asks for it.
    fn fit(label: &str, row: u32, title: &str) -> (Option<FittedHeader>, u32) {
        let available = row - 18;
        let fitted = ellipsize_text_to_width(title, row, 1, true);
        let title_free = row.saturating_sub(measure_text_width(&fitted, 1, true) + 12);
        let cuts = operational_header_cuts(Some(title), Some(LEFT), None, Some(label), row, available, title_free, 1);
        (cuts.then(|| fit_header(Some(label), Some(LEFT), Some(title), row, 1)), title_free)
    }

    #[test]
    fn a_header_with_a_cut_is_laid_out_again_and_one_drawn_whole_is_left_alone() {
        for label in LABELS {
            for row in (260..1600).step_by(13) {
                for title in ["2m AGL Temperature", TITLE] {
                    let (fitted, title_free) = fit(label, row, title);
                    if !whole_before(label, row - 18, title_free) {
                        assert!(fitted.is_some(), "{label:?} row={row}: a cut source line is laid out again");
                    }
                    if fitted.is_none() {
                        assert!(whole_before(label, row - 18, title_free), "{label:?} row={row}");
                        assert!(measure_text_width(title, 1, true) <= row, "{title:?} row={row}");
                    }
                }
            }
        }
        // Nothing cut: drawn as before. Metadata cut with no source line: laid out again, the metadata whole.
        assert!(!operational_header_cuts(Some("T"), Some("Init 12/12 06Z"), None, None, 500, 482, 400, 1));
        let row = width(LEFT) / 2;
        assert!(operational_header_cuts(Some("T"), Some(LEFT), None, None, row, row - 18, row / 2, 1));
        let fitted = fit_header(None, Some(LEFT), Some("T"), row, 1);
        let left: Vec<&str> = fitted.rows.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(left.join(" | "), LEFT);
        assert!(fitted.rows.iter().all(|(l, r)| r.is_empty() && width(l) <= row - 18));
    }

    #[test]
    fn measuring_a_header_says_nothing() {
        // 3.0.16 fold: a source line whose head the title row would cut was laid out whole, and the render still
        // said "the right subtitle does not fit the plot width and was drawn as ..." from the measure.
        let mut heads_cut = 0;
        for label in LABELS {
            for row in (260..1600).step_by(13) {
                for title in ["2m AGL Temperature", TITLE] {
                    let ((_, title_free), said) = crate::advisory::hold(|| fit(label, row, title));
                    let lines: Vec<&str> = said.iter().map(|advice| advice.line.as_str()).collect();
                    assert!(lines.is_empty(), "{label:?} row={row}: measuring said {lines:?}");
                    // A header the drawing would cut: drawing its source line says so.
                    let (_, drawing_said) =
                        crate::advisory::hold(|| wrap_source_label(label, row - 18, true, title_free, 1));
                    if !drawing_said.is_empty() {
                        heads_cut += 1;
                    }
                }
            }
        }
        assert!(heads_cut > 0, "some header here has a head the title row would cut");
        // Drawing a head shortened still says so, once per text.
        let label = format!("WOOF · Init HRDPS 2026-12-10 00Z · {CREDIT}");
        let row = 2 * width(CREDIT) + 40;
        let (wrapped, said) = crate::advisory::hold(|| wrap_source_label(&label, row, true, 60, 1));
        let (head, _) = wrapped.expect("wrapped");
        assert!(head.ends_with("..."), "{head}");
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].line.starts_with("warning: the right subtitle does not fit"), "{}", said[0].line);
    }

    #[test]
    fn a_fitted_header_keeps_every_word_whole_at_its_usual_size() {
        for label in LABELS {
            for row in (260..1600).step_by(13) {
                for title in ["2m AGL Temperature", TITLE] {
                    let (Some(fitted), title_free) = fit(label, row, title) else { continue };
                    let available = row - 18;
                    // The title, whole, on one line or wrapped at its spaces.
                    assert_eq!(fitted.title_lines.join(" "), title, "row={row}");
                    for line in &fitted.title_lines {
                        assert!(measure_text_width(line, 1, true) <= row, "{line}");
                    }
                    // The metadata, whole.
                    let left: Vec<&str> = fitted.rows.iter().map(|(l, _)| l.as_str()).filter(|l| !l.is_empty()).collect();
                    assert_eq!(left.join(" | "), LEFT, "row={row}");
                    // The source line, whole, in its own order across the title row and the rows.
                    let mut pieces: Vec<&str> = fitted.title_piece.iter().map(String::as_str).collect();
                    pieces.extend(fitted.rows.iter().map(|(_, r)| r.as_str()).filter(|r| !r.is_empty()));
                    let joined = pieces.join(" · ");
                    let swapped = pieces.iter().rev().copied().collect::<Vec<_>>().join(" · ");
                    assert!(joined == label || swapped == label, "{label:?} row={row}: {fitted:?}");
                    // Every row holds its words.
                    for (l, r) in &fitted.rows {
                        let both = if l.is_empty() || r.is_empty() { width(l) + width(r) } else { width(l) + 6 + width(r) };
                        assert!(both <= available, "row={row}: {l:?} {r:?}");
                    }
                    if let Some(piece) = &fitted.title_piece {
                        let last = fitted.title_lines.last().map_or(0, |line| measure_text_width(line, 1, true));
                        let room = if fitted.title_lines.len() > 1 { row.saturating_sub(last + 12) } else { title_free };
                        assert!(width(piece) <= room, "row={row}: {piece:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn with_no_room_beside_the_title_or_the_metadata_the_line_takes_a_row_of_its_own() {
        let row = measure_text_width(TITLE, 1, true) + 20;
        assert!(!whole_before(ICON, row - 18, 8));
        let (fitted, _) = fit(ICON, row, TITLE);
        let fitted = fitted.expect("fitted");
        assert_eq!((fitted.title_lines.clone(), fitted.title_piece.clone()), (vec![TITLE.to_string()], None));
        assert_eq!(fitted.rows, vec![(LEFT.to_string(), String::new()), (String::new(), ICON.to_string())]);
    }

    #[test]
    fn a_credit_alone_goes_beside_a_short_title() {
        let row = width(LEFT) + 6 + width(CREDIT) / 2 + 18;
        let (fitted, title_free) = fit(CREDIT, row, "2m AGL Temperature");
        assert!(!whole_before(CREDIT, row - 18, title_free));
        let fitted = fitted.expect("fitted");
        assert_eq!(fitted.title_piece.as_deref(), Some(CREDIT));
        assert_eq!(fitted.rows, vec![(LEFT.to_string(), String::new())]);
    }

    #[test]
    fn a_credit_too_wide_beside_the_metadata_goes_beside_the_title_and_the_start_beside_the_metadata() {
        let credit = "Contains modified Copernicus C3S information 2025";
        let row = width(LEFT) + 6 + width("ERA5 06Z") * 5 / 2 + 18;
        let (fitted, title_free) = fit(ERA5, row, "2m AGL Temperature");
        assert!(!whole_before(ERA5, row - 18, title_free));
        let fitted = fitted.expect("fitted");
        assert_eq!(fitted.title_piece.as_deref(), Some(credit));
        assert_eq!(fitted.rows, vec![(LEFT.to_string(), "ERA5 06Z".to_string())]);
    }
}
