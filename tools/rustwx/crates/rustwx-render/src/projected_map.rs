use rayon::prelude::*;
use std::error::Error;
use std::mem::{size_of, size_of_val};
use std::sync::Arc;

#[cfg(test)]
mod cache_tests;

use crate::MapExtent;
use crate::features::{
    BasemapDetail, BasemapStyle, load_styled_basemap_features_for_detail,
    load_styled_basemap_polygons_for_detail,
};
use crate::presentation::LineworkRole;
use crate::projection::{ProjectionProjector, ProjectionSpec};
use crate::request::{
    Color, InverseRasterProjection, ProjectedDomain, ProjectedExtent, ProjectedLabelPlacement,
    ProjectedLineOverlay, ProjectedPlaceLabel, ProjectedPlaceLabelPriority,
    ProjectedPlaceLabelStyle, ProjectedPolygonFill,
};

const DEFAULT_BASEMAP_GRATICULE: bool = false;

/// Maximum retained coordinate and basemap storage shared by product renders.
pub const PROJECTED_MAP_CACHE_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedMap {
    pub projected_x: Vec<f64>,
    pub projected_y: Vec<f64>,
    pub extent: ProjectedExtent,
    pub lines: Vec<ProjectedLineOverlay>,
    pub polygons: Vec<ProjectedPolygonFill>,
    pub inverse_raster_projection: Option<InverseRasterProjection>,
    /// Text the map itself carries, in projected coordinates: the axis
    /// values of a Cartesian plane ([`ProjectionSpec::Cartesian`]).  Empty
    /// on every earth projection, so a geographic panel is unchanged.  A
    /// caller copies them into `MapRenderRequest::projected_place_labels`
    /// beside `lines`.
    pub labels: Vec<ProjectedPlaceLabel>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProjectedBasemap {
    pub lines: Vec<ProjectedLineOverlay>,
    pub polygons: Vec<ProjectedPolygonFill>,
}

impl ProjectedMap {
    pub fn domain(&self) -> ProjectedDomain {
        ProjectedDomain {
            x: self.projected_x.clone(),
            y: self.projected_y.clone(),
            extent: self.extent.clone(),
        }
    }

    pub fn basemap(&self) -> ProjectedBasemap {
        ProjectedBasemap {
            lines: self.lines.clone(),
            polygons: self.polygons.clone(),
        }
    }

    pub fn split(self) -> (ProjectedDomain, ProjectedBasemap) {
        let domain = ProjectedDomain {
            x: self.projected_x,
            y: self.projected_y,
            extent: self.extent,
        };
        let basemap = ProjectedBasemap {
            lines: self.lines,
            polygons: self.polygons,
        };
        (domain, basemap)
    }

    pub fn rotated_degrees(mut self, degrees: f64) -> Self {
        if !degrees.is_finite() || degrees.abs() < 1.0e-9 {
            return self;
        }
        let radians = degrees.to_radians();
        let sin = radians.sin();
        let cos = radians.cos();
        let center = (
            (self.extent.x_min + self.extent.x_max) * 0.5,
            (self.extent.y_min + self.extent.y_max) * 0.5,
        );

        rotate_parallel_points(
            &mut self.projected_x,
            &mut self.projected_y,
            center,
            sin,
            cos,
        );
        for line in &mut self.lines {
            rotate_points(&mut line.points, center, sin, cos);
        }
        for polygon in &mut self.polygons {
            for ring in &mut polygon.rings {
                rotate_points(ring, center, sin, cos);
            }
        }
        for label in &mut self.labels {
            (label.x, label.y) = rotate_point((label.x, label.y), center, sin, cos);
        }
        self.extent = rotated_extent(self.extent, center, sin, cos);
        self.inverse_raster_projection = None;
        self
    }
}

fn rotate_parallel_points(xs: &mut [f64], ys: &mut [f64], center: (f64, f64), sin: f64, cos: f64) {
    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
        (*x, *y) = rotate_point((*x, *y), center, sin, cos);
    }
}

fn rotate_points(points: &mut [(f64, f64)], center: (f64, f64), sin: f64, cos: f64) {
    for point in points {
        *point = rotate_point(*point, center, sin, cos);
    }
}

fn rotate_point(point: (f64, f64), center: (f64, f64), sin: f64, cos: f64) -> (f64, f64) {
    let dx = point.0 - center.0;
    let dy = point.1 - center.1;
    (
        center.0 + dx * cos - dy * sin,
        center.1 + dx * sin + dy * cos,
    )
}

fn rotated_extent(
    extent: ProjectedExtent,
    center: (f64, f64),
    sin: f64,
    cos: f64,
) -> ProjectedExtent {
    let corners = [
        (extent.x_min, extent.y_min),
        (extent.x_max, extent.y_min),
        (extent.x_max, extent.y_max),
        (extent.x_min, extent.y_max),
    ];
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for point in corners {
        let (x, y) = rotate_point(point, center, sin, cos);
        x_min = x_min.min(x);
        x_max = x_max.max(x);
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    ProjectedExtent {
        x_min,
        x_max,
        y_min,
        y_max,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeographicBounds {
    pub west_deg: f64,
    pub east_deg: f64,
    pub south_deg: f64,
    pub north_deg: f64,
}

impl GeographicBounds {
    pub fn new(west_deg: f64, east_deg: f64, south_deg: f64, north_deg: f64) -> Self {
        Self {
            west_deg,
            east_deg,
            south_deg: south_deg.min(north_deg),
            north_deg: south_deg.max(north_deg),
        }
    }

    fn contains(self, lat_deg: f64, lon_deg: f64) -> bool {
        if !lat_deg.is_finite() || !lon_deg.is_finite() {
            return false;
        }
        if lat_deg < self.south_deg || lat_deg > self.north_deg {
            return false;
        }
        if self.longitude_span_deg() >= 359.0 {
            return true;
        }
        let west = normalize_longitude_deg(self.west_deg);
        let east = normalize_longitude_deg(self.east_deg);
        let lon = normalize_longitude_deg(lon_deg);
        if west <= east {
            lon >= west && lon <= east
        } else {
            lon >= west || lon <= east
        }
    }

    fn center_longitude(self) -> f64 {
        if self.longitude_span_deg() >= 359.0 {
            return 0.0;
        }
        let west = normalize_longitude_deg(self.west_deg);
        let mut east = normalize_longitude_deg(self.east_deg);
        if east < west {
            east += 360.0;
        }
        normalize_longitude_deg((west + east) / 2.0)
    }

    fn longitude_span_deg(self) -> f64 {
        let raw_span = (self.east_deg - self.west_deg).abs();
        if raw_span >= 359.0 {
            return raw_span.min(360.0);
        }

        let west = normalize_longitude_deg(self.west_deg);
        let east = normalize_longitude_deg(self.east_deg);
        if west <= east {
            east - west
        } else {
            east + 360.0 - west
        }
    }
}

impl From<(f64, f64, f64, f64)> for GeographicBounds {
    fn from(value: (f64, f64, f64, f64)) -> Self {
        Self::new(value.0, value.1, value.2, value.3)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectedFrameSource {
    FullDomain,
    GeographicBounds(GeographicBounds),
    GeographicGridIntersection(GeographicBounds),
}

impl ProjectedFrameSource {
    fn matches(self, lat_deg: f64, lon_deg: f64) -> bool {
        match self {
            Self::FullDomain => true,
            Self::GeographicBounds(bounds) | Self::GeographicGridIntersection(bounds) => {
                bounds.contains(lat_deg, lon_deg)
            }
        }
    }

    fn geographic_bounds(self) -> Option<GeographicBounds> {
        match self {
            Self::FullDomain => None,
            Self::GeographicBounds(bounds) | Self::GeographicGridIntersection(bounds) => {
                Some(bounds)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedDomainBuildOptions {
    pub projection: Option<ProjectionSpec>,
    /// Optional latitude of origin for projection families that benefit from a
    /// caller-provided reference latitude. When absent, the builder uses the
    /// lat/lon mesh midpoint.
    pub reference_latitude_deg: Option<f64>,
    pub frame_source: ProjectedFrameSource,
    pub target_aspect_ratio: f64,
    pub fit_to_target_aspect: bool,
    pub pad_fraction: f64,
}

impl ProjectedDomainBuildOptions {
    pub fn from_bounds(bounds: (f64, f64, f64, f64), target_aspect_ratio: f64) -> Self {
        Self {
            projection: None,
            reference_latitude_deg: None,
            frame_source: ProjectedFrameSource::GeographicBounds(bounds.into()),
            target_aspect_ratio,
            fit_to_target_aspect: true,
            pad_fraction: 0.0,
        }
    }

    pub fn full_domain(target_aspect_ratio: f64) -> Self {
        Self {
            projection: None,
            reference_latitude_deg: None,
            frame_source: ProjectedFrameSource::FullDomain,
            target_aspect_ratio,
            fit_to_target_aspect: true,
            pad_fraction: 0.0,
        }
    }

    pub fn with_projection(mut self, projection: impl Into<ProjectionSpec>) -> Self {
        self.projection = Some(projection.into());
        self
    }

    pub fn with_reference_latitude(mut self, reference_latitude_deg: f64) -> Self {
        self.reference_latitude_deg = Some(reference_latitude_deg);
        self
    }

    pub fn with_geographic_grid_intersection_frame(
        mut self,
        bounds: impl Into<GeographicBounds>,
    ) -> Self {
        self.frame_source = ProjectedFrameSource::GeographicGridIntersection(bounds.into());
        self
    }

    pub fn with_natural_frame_aspect(mut self) -> Self {
        self.fit_to_target_aspect = false;
        self
    }

    pub fn with_padding(mut self, pad_fraction: f64) -> Self {
        self.pad_fraction = pad_fraction.max(0.0);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedBasemapBuildOptions {
    pub style: BasemapStyle,
    pub detail: BasemapDetail,
    pub polygon_pad_fraction: f64,
    pub line_pad_fraction: f64,
}

impl Default for ProjectedBasemapBuildOptions {
    fn default() -> Self {
        Self {
            style: BasemapStyle::Filled,
            detail: BasemapDetail::Regional,
            polygon_pad_fraction: 0.50,
            line_pad_fraction: 0.10,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedMapBuildOptions {
    pub domain: ProjectedDomainBuildOptions,
    pub basemap: Option<ProjectedBasemapBuildOptions>,
}

impl ProjectedMapBuildOptions {
    pub fn from_bounds(bounds: (f64, f64, f64, f64), target_aspect_ratio: f64) -> Self {
        Self {
            domain: ProjectedDomainBuildOptions::from_bounds(bounds, target_aspect_ratio),
            basemap: Some(ProjectedBasemapBuildOptions::default()),
        }
    }

    pub fn full_domain(target_aspect_ratio: f64) -> Self {
        Self {
            domain: ProjectedDomainBuildOptions::full_domain(target_aspect_ratio),
            basemap: Some(ProjectedBasemapBuildOptions::default()),
        }
    }

    pub fn with_projection(mut self, projection: impl Into<ProjectionSpec>) -> Self {
        self.domain = self.domain.with_projection(projection);
        self
    }

    pub fn with_geographic_grid_intersection_frame(
        mut self,
        bounds: impl Into<GeographicBounds>,
    ) -> Self {
        self.domain = self.domain.with_geographic_grid_intersection_frame(bounds);
        self
    }

    pub fn with_natural_frame_aspect(mut self) -> Self {
        self.domain = self.domain.with_natural_frame_aspect();
        self
    }

    pub fn without_basemap(mut self) -> Self {
        self.basemap = None;
        self
    }

    pub fn with_basemap_detail(mut self, detail: BasemapDetail) -> Self {
        let mut basemap = self.basemap.unwrap_or_default();
        basemap.detail = detail;
        self.basemap = Some(basemap);
        self
    }

    pub fn with_basemap_padding(
        mut self,
        line_pad_fraction: f64,
        polygon_pad_fraction: f64,
    ) -> Self {
        let mut basemap = self.basemap.unwrap_or_default();
        basemap.line_pad_fraction = line_pad_fraction.max(0.0);
        basemap.polygon_pad_fraction = polygon_pad_fraction.max(0.0);
        self.basemap = Some(basemap);
        self
    }
}

pub fn build_projected_domain(
    lat_deg: &[f32],
    lon_deg: &[f32],
    options: &ProjectedDomainBuildOptions,
) -> Result<ProjectedDomain, Box<dyn Error>> {
    validate_lat_lon_mesh(lat_deg, lon_deg)?;
    let projector = resolved_projector(lat_deg, lon_deg, options)?;
    let (projected_x, projected_y, extent) = project_domain(
        lat_deg,
        lon_deg,
        projector,
        plane_frame_source(projector, options.frame_source),
        options.pad_fraction,
        options.target_aspect_ratio,
        options.fit_to_target_aspect,
    )?;

    Ok(ProjectedDomain {
        x: projected_x,
        y: projected_y,
        extent,
    })
}

pub fn build_projected_map_with_options(
    lat_deg: &[f32],
    lon_deg: &[f32],
    options: &ProjectedMapBuildOptions,
) -> Result<ProjectedMap, Box<dyn Error>> {
    // Batch products build separate requests for the same mesh. Share only
    // geometry, never weather values, and bound retained memory across grids.
    static CACHE: std::sync::Mutex<ProjectedMapCache> = std::sync::Mutex::new(ProjectedMapCache {
        entries: Vec::new(),
        bytes: 0,
    });
    let cached = CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(lat_deg, lon_deg, options);
    if let Some(map) = cached {
        return Ok((*map).clone());
    }
    // Neither projection nor the caller's full coordinate copy holds the
    // cache mutex. Nested Rayon work must never wait for its own parent.
    let map = Arc::new(build_projected_map_uncached(lat_deg, lon_deg, options)?);
    let map = {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = cache.get(lat_deg, lon_deg, options) {
            cached
        } else {
            cache.insert(
                lat_deg,
                lon_deg,
                options,
                PROJECTED_MAP_CACHE_BYTES as usize,
                map,
            )
        }
    };
    Ok(Arc::try_unwrap(map).unwrap_or_else(|map| (*map).clone()))
}

struct CachedMap {
    lat: Vec<f32>,
    lon: Vec<f32>,
    options: String,
    map: Arc<ProjectedMap>,
    bytes: usize,
}

struct ProjectedMapCache {
    entries: Vec<CachedMap>,
    bytes: usize,
}

impl ProjectedMapCache {
    fn get(
        &mut self,
        lat: &[f32],
        lon: &[f32],
        options: &ProjectedMapBuildOptions,
    ) -> Option<Arc<ProjectedMap>> {
        // Debug's float spelling retains signed zero and every finite bit.
        // Comparing the entire request avoids reusing geometry across crops,
        // projections, aspect ratios, basemap styles or moving meshes.
        let options = format!("{options:?}");
        let same_bits = |a: &[f32], b: &[f32]| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        if let Some(index) = self.entries.iter().position(|entry| {
            entry.options == options && same_bits(&entry.lat, lat) && same_bits(&entry.lon, lon)
        }) {
            let entry = self.entries.remove(index);
            let map = entry.map.clone();
            self.entries.push(entry);
            return Some(map);
        }
        None
    }

    fn insert(
        &mut self,
        lat: &[f32],
        lon: &[f32],
        options: &ProjectedMapBuildOptions,
        byte_limit: usize,
        map: Arc<ProjectedMap>,
    ) -> Arc<ProjectedMap> {
        let options = format!("{options:?}");
        let mut bytes = (lat.len() + lon.len())
            .saturating_mul(size_of::<f32>())
            .saturating_add(
                (map.projected_x.len() + map.projected_y.len()).saturating_mul(size_of::<f64>()),
            )
            .saturating_add(options.len());
        for line in &map.lines {
            bytes = bytes.saturating_add(size_of_val(line))
                .saturating_add(line.points.len().saturating_mul(size_of::<(f64, f64)>()));
        }
        for label in &map.labels {
            bytes = bytes.saturating_add(size_of_val(label))
                .saturating_add(label.label.as_ref().map_or(0, String::len));
        }
        for polygon in &map.polygons {
            bytes = bytes.saturating_add(size_of_val(polygon));
            for ring in &polygon.rings {
                bytes = bytes.saturating_add(size_of_val(ring))
                    .saturating_add(ring.len().saturating_mul(size_of::<(f64, f64)>()));
            }
        }
        // Large grids still render normally; keeping another full copy could
        // otherwise crowd the forecast's host working set out of memory.
        if bytes <= byte_limit {
            while !self.entries.is_empty()
                && (self.entries.len() >= 4 || self.bytes.saturating_add(bytes) > byte_limit) {
                self.bytes -= self.entries.remove(0).bytes;
            }
            self.entries.push(CachedMap {
                lat: lat.to_vec(), lon: lon.to_vec(), options, map: map.clone(), bytes,
            });
            self.bytes += bytes;
        }
        map
    }

    #[cfg(test)]
    fn get_or_build(
        &mut self,
        lat: &[f32],
        lon: &[f32],
        options: &ProjectedMapBuildOptions,
        byte_limit: usize,
        build: impl FnOnce() -> Result<ProjectedMap, Box<dyn Error>>,
    ) -> Result<Arc<ProjectedMap>, Box<dyn Error>> {
        if let Some(map) = self.get(lat, lon, options) {
            return Ok(map);
        }
        let map = Arc::new(build()?);
        Ok(self.insert(lat, lon, options, byte_limit, map))
    }
}

fn build_projected_map_uncached(
    lat_deg: &[f32],
    lon_deg: &[f32],
    options: &ProjectedMapBuildOptions,
) -> Result<ProjectedMap, Box<dyn Error>> {
    validate_lat_lon_mesh(lat_deg, lon_deg)?;
    let projector = resolved_projector(lat_deg, lon_deg, &options.domain)?;
    let (projected_x, projected_y, extent) = project_domain(
        lat_deg,
        lon_deg,
        projector,
        plane_frame_source(projector, options.domain.frame_source),
        options.domain.pad_fraction,
        options.domain.target_aspect_ratio,
        options.domain.fit_to_target_aspect,
    )?;

    if projector.is_cartesian() {
        // A model plane has no coastline, border or place on it: the
        // basemap is replaced by kilometre axes, whatever was asked for.
        let (lines, labels) = cartesian_plane_axes(&projected_x, &projected_y);
        return Ok(ProjectedMap {
            projected_x,
            projected_y,
            extent,
            lines,
            polygons: Vec::new(),
            inverse_raster_projection: None,
            labels,
        });
    }

    let basemap = options
        .basemap
        .as_ref()
        .map(|basemap| {
            build_projected_basemap(projector, &extent, options.domain.frame_source, *basemap)
        })
        .transpose()?
        .unwrap_or_default();

    Ok(ProjectedMap {
        projected_x,
        projected_y,
        extent,
        lines: basemap.lines,
        polygons: basemap.polygons,
        inverse_raster_projection: None,
        labels: Vec::new(),
    })
}

/// A model plane is always framed on its whole grid: a geographic frame
/// (a lat/lon box) means nothing on it, and testing its kilometre
/// coordinates against one as if they were degrees would crop a plane by
/// a made-up place.
fn plane_frame_source(
    projector: ProjectionProjector,
    frame_source: ProjectedFrameSource,
) -> ProjectedFrameSource {
    if projector.is_cartesian() {
        ProjectedFrameSource::FullDomain
    } else {
        frame_source
    }
}

/// The refusal for placing degree coordinates on a model plane.
const CARTESIAN_PLACES_REFUSAL: &str = "this grid is a Cartesian model plane (an idealized \
     case, MAP_PROJ = 0) on x/y kilometre axes; it has no place on the earth, so latitude/\
     longitude points, rings and overlays cannot be placed on it";

/// The round step, in kilometres, for about six axis values across `span_km`.
fn cartesian_axis_step_km(span_km: f64) -> f64 {
    if !(span_km.is_finite() && span_km > 0.0) {
        return 1.0;
    }
    let raw = span_km / 6.0;
    let magnitude = 10f64.powf(raw.log10().floor());
    for factor in [1.0, 2.0, 2.5, 5.0, 10.0] {
        if factor * magnitude >= raw * 0.999 {
            return factor * magnitude;
        }
    }
    10.0 * magnitude
}

/// An axis value as the label prints it: `12`, `2.5`, `0.25`.  It keeps
/// as many decimals as the step itself has, so a 2.5 km step reads 2.5,
/// 5, 7.5 (not 2, 5, 8).
fn cartesian_axis_text(value_km: f64, step_km: f64) -> String {
    let decimals = (0..=6usize)
        .find(|&places| {
            let scaled = step_km * 10f64.powi(places as i32);
            (scaled - scaled.round()).abs() <= 1e-6 * scaled.abs().max(1.0)
        })
        .unwrap_or(6);
    let text = format!("{value_km:.decimals$}");
    let text = if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text
    };
    if text == "-0" { "0".to_string() } else { text }
}

/// Kilometre axes for a Cartesian model plane: faint lines at round
/// kilometre values across the grid, the values along its south and west
/// edges, and the axis names, so a plane map reads as a plot on x/y axes
/// rather than a map with no place.
///
/// THE BREAKAGE THIS PREVENTS (gpuwm 3.0.11 user runs, 4 Dec 2026): a
/// `gpuwm les-batch` history had no way onto a picture at all; drawn on a
/// plane with no axes, the 14 km box would have no scale either.
fn cartesian_plane_axes(
    projected_x: &[f64],
    projected_y: &[f64],
) -> (Vec<ProjectedLineOverlay>, Vec<ProjectedPlaceLabel>) {
    let mut bounds = ProjectedBounds::default();
    for (&x, &y) in projected_x.iter().zip(projected_y) {
        if x.is_finite() && y.is_finite() {
            bounds.include(x, y);
        }
    }
    if !bounds.is_valid() || bounds.max_x <= bounds.min_x || bounds.max_y <= bounds.min_y {
        return (Vec::new(), Vec::new());
    }
    let (x0, x1) = (bounds.min_x / 1000.0, bounds.max_x / 1000.0);
    let (y0, y1) = (bounds.min_y / 1000.0, bounds.max_y / 1000.0);
    let step = cartesian_axis_step_km((x1 - x0).max(y1 - y0));
    let values = |lo: f64, hi: f64| -> Vec<f64> {
        let first = (lo / step).ceil() as i64;
        let last = (hi / step).floor() as i64;
        (first..=last).map(|k| k as f64 * step).collect()
    };
    let line_color = Color::rgba(40, 44, 52, 70);
    let mut lines = Vec::new();
    for x in values(x0, x1) {
        lines.push(ProjectedLineOverlay {
            points: vec![(x * 1000.0, bounds.min_y), (x * 1000.0, bounds.max_y)],
            color: line_color,
            width: 1,
            role: LineworkRole::Generic,
        });
    }
    for y in values(y0, y1) {
        lines.push(ProjectedLineOverlay {
            points: vec![(bounds.min_x, y * 1000.0), (bounds.max_x, y * 1000.0)],
            color: line_color,
            width: 1,
            role: LineworkRole::Generic,
        });
    }
    let style = |placement, offset_x_px, offset_y_px, bold| ProjectedPlaceLabelStyle {
        marker_radius_px: 0,
        label_placement: placement,
        label_offset_x_px: offset_x_px,
        label_offset_y_px: offset_y_px,
        label_bold: bold,
        ..ProjectedPlaceLabelStyle::default()
    };
    let label = |x: f64, y: f64, text: String, style: ProjectedPlaceLabelStyle| {
        ProjectedPlaceLabel::new(x, y)
            .with_label(text)
            .with_priority(ProjectedPlaceLabelPriority::Primary)
            .with_style(style)
    };
    let mut labels = Vec::new();
    // x values sit just inside the south edge, y values just inside the west
    // edge; the end values are left to the axis names.  Anchored a fiftieth
    // of the box inside its outermost cells: a label anchored on them falls
    // outside a panel's coverage mask and is not drawn (the hub-height
    // panels of a les-batch plane showed no axis values at all).
    let inset_x = 0.02 * (bounds.max_x - bounds.min_x);
    let inset_y = 0.02 * (bounds.max_y - bounds.min_y);
    let (south, west) = (bounds.min_y + inset_y, bounds.min_x + inset_x);
    let (north, east) = (bounds.max_y - inset_y, bounds.max_x - inset_x);
    let x_values = values(x0, x1);
    let y_values = values(y0, y1);
    for x in x_values.iter().filter(|&&x| x1 - x > 0.4 * step) {
        labels.push(label(
            x * 1000.0,
            south,
            cartesian_axis_text(*x, step),
            style(ProjectedLabelPlacement::Above, 0, -2, false),
        ));
    }
    for y in y_values.iter().filter(|&&y| y1 - y > 0.4 * step && y - y0 > 0.4 * step) {
        labels.push(label(
            west,
            y * 1000.0,
            cartesian_axis_text(*y, step),
            style(ProjectedLabelPlacement::Right, 2, 0, false),
        ));
    }
    labels.push(label(
        east,
        south,
        "x (km)".to_string(),
        style(ProjectedLabelPlacement::AboveLeft, -2, -2, true),
    ));
    labels.push(label(
        west,
        north,
        "y (km)".to_string(),
        style(ProjectedLabelPlacement::BelowRight, 2, 2, true),
    ));
    (lines, labels)
}

pub fn build_projected_map(
    lat_deg: &[f32],
    lon_deg: &[f32],
    bounds: (f64, f64, f64, f64),
    target_ratio: f64,
) -> Result<ProjectedMap, Box<dyn Error>> {
    build_projected_map_with_options(
        lat_deg,
        lon_deg,
        &ProjectedMapBuildOptions::from_bounds(bounds, target_ratio),
    )
}

/// Project arbitrary `(lat, lon)` degree pairs into the SAME projected
/// space [`build_projected_map_with_options`] produces from the same mesh
/// and the same options.
///
/// gpuwm addition (VENDOR.md).  Every projected overlay type in
/// [`crate::request`] -- points, lines, place labels -- takes projected
/// coordinates, and until now the only way to obtain any was to be a
/// basemap feature or a grid cell.  A radar site, a range ring, a storm
/// report and a domain-boundary box are none of those: they are places,
/// known in degrees, that have to land where the map already put that
/// place.  Nothing existing calls this, so it cannot move an existing
/// pixel; it reuses `resolved_projector` rather than rebuilding one so a
/// marker can never land in a different frame than the fill it sits on.
pub fn project_geographic_points_with_options(
    lat_deg: &[f32],
    lon_deg: &[f32],
    options: &ProjectedMapBuildOptions,
    points: &[(f64, f64)],
) -> Result<Vec<(f64, f64)>, Box<dyn Error>> {
    validate_lat_lon_mesh(lat_deg, lon_deg)?;
    let projector = resolved_projector(lat_deg, lon_deg, &options.domain)?;
    if projector.is_cartesian() {
        return Err(CARTESIAN_PLACES_REFUSAL.into());
    }
    Ok(points
        .iter()
        .map(|(lat, lon)| projector.project(*lat, *lon))
        .collect())
}

/// Project `(lat, lon)` rings in the map's own projection, splitting each
/// ring at that projection's cut. Each output retains its input ring index.
/// Point-wise longitude normalization alone reconnects the two map edges
/// across the interior and paints a full-width band for a seam-crossing cell.
pub fn project_geographic_rings_with_options(
    lat_deg: &[f32],
    lon_deg: &[f32],
    options: &ProjectedMapBuildOptions,
    rings: &[Vec<(f64, f64)>],
) -> Result<Vec<(usize, Vec<(f64, f64)>)>, Box<dyn Error>> {
    validate_lat_lon_mesh(lat_deg, lon_deg)?;
    let projector = resolved_projector(lat_deg, lon_deg, &options.domain)?;
    if projector.is_cartesian() {
        return Err(CARTESIAN_PLACES_REFUSAL.into());
    }
    let mut projected = Vec::with_capacity(rings.len());
    for (index, ring) in rings.iter().enumerate() {
        let lonlat: Vec<_> = ring.iter().map(|&(lat, lon)| (lon, lat)).collect();
        for piece in project_ring_at_seam(projector, &lonlat) {
            projected.push((index, piece));
        }
    }
    Ok(projected)
}

/// The projection a panel built with these options is actually drawn in,
/// with every parameter the builder derives from the data resolved.
///
/// gpuwm addition (VENDOR.md).  A caller that wants to publish the
/// transform of a finished panel cannot reconstruct it from
/// [`ProjectedDomainBuildOptions::projection`]: that field is often
/// `None` (the spec is inferred from the mesh), and even when it is set,
/// `Geographic` has no central meridian in it and `LambertConformal` has
/// no reference latitude.  Both are filled in here, from the data, by
/// exactly the code the render uses.  This function reuses
/// `resolved_projector` for that reason -- a second, hand-copied
/// resolution is how a published transform ends up describing a different
/// map than the one that was drawn.
pub fn resolved_projection_for_options(
    lat_deg: &[f32],
    lon_deg: &[f32],
    options: &ProjectedDomainBuildOptions,
) -> Result<crate::georeference::ResolvedProjection, Box<dyn Error>> {
    validate_lat_lon_mesh(lat_deg, lon_deg)?;
    let projector = resolved_projector(lat_deg, lon_deg, options)?;
    Ok(crate::georeference::ResolvedProjection::from_projector(
        projector,
    ))
}

fn resolved_projector(
    lat_deg: &[f32],
    lon_deg: &[f32],
    options: &ProjectedDomainBuildOptions,
) -> Result<ProjectionProjector, Box<dyn Error>> {
    let projection = options
        .projection
        .clone()
        .or_else(|| ProjectionSpec::infer_from_latlon_grid(lat_deg, lon_deg))
        .ok_or("projected map builder requires at least one finite lat/lon point")?;
    let reference_longitude_deg = match (&projection, options.frame_source) {
        (ProjectionSpec::Geographic, source) => source
            .geographic_bounds()
            .map(GeographicBounds::center_longitude),
        _ => None,
    };
    projection
        .build_projector(
            options.reference_latitude_deg,
            reference_longitude_deg,
            lat_deg,
            lon_deg,
        )
        .map_err(Into::into)
}

fn validate_lat_lon_mesh(lat_deg: &[f32], lon_deg: &[f32]) -> Result<(), Box<dyn Error>> {
    if lat_deg.len() != lon_deg.len() {
        return Err("lat/lon arrays must have the same length".into());
    }
    if lat_deg.is_empty() {
        return Err("lat/lon arrays must not be empty".into());
    }
    Ok(())
}

fn project_domain(
    lat_deg: &[f32],
    lon_deg: &[f32],
    projector: ProjectionProjector,
    frame_source: ProjectedFrameSource,
    pad_fraction: f64,
    target_aspect_ratio: f64,
    fit_to_target_aspect: bool,
) -> Result<(Vec<f64>, Vec<f64>, ProjectedExtent), Box<dyn Error>> {
    let (projected_x, projected_y): (Vec<_>, Vec<_>) = lat_deg
        .par_iter()
        .zip(lon_deg)
        .map(|(&lat, &lon)| projector.project(lat as f64, lon as f64))
        .unzip();
    let mut full_bounds = ProjectedBounds::default();
    let mut framed_bounds = ProjectedBounds::default();

    // Keep the bounds fold in input order, including signed-zero ties.
    for (((&lat, &lon), &x), &y) in lat_deg
        .iter()
        .zip(lon_deg)
        .zip(&projected_x)
        .zip(&projected_y)
    {
        let lat = lat as f64;
        let lon = lon as f64;
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        full_bounds.include(x, y);
        if frame_source.matches(lat, lon) {
            framed_bounds.include(x, y);
        }
    }

    let bounds = match frame_source {
        ProjectedFrameSource::GeographicBounds(bounds) => {
            if !framed_bounds.is_valid() {
                return Err(
                    "requested geographic bounds crop does not intersect the model grid".into(),
                );
            }
            projected_geographic_frame_bounds(projector, bounds).unwrap_or(framed_bounds)
        }
        ProjectedFrameSource::GeographicGridIntersection(_) => {
            if !framed_bounds.is_valid() {
                return Err(
                    "requested geographic bounds crop does not intersect the model grid".into(),
                );
            }
            framed_bounds
        }
        ProjectedFrameSource::FullDomain if framed_bounds.is_valid() => framed_bounds,
        ProjectedFrameSource::FullDomain => full_bounds,
    };
    if !bounds.is_valid() {
        return Err("projected extent produced no finite coordinates".into());
    }

    let padded = bounds.expanded(pad_fraction.max(0.0));
    let extent = if fit_to_target_aspect {
        MapExtent::from_bounds(
            padded.min_x,
            padded.max_x,
            padded.min_y,
            padded.max_y,
            target_aspect_ratio,
        )
    } else {
        MapExtent {
            x_min: padded.min_x,
            x_max: padded.max_x,
            y_min: padded.min_y,
            y_max: padded.max_y,
        }
    };

    Ok((
        projected_x,
        projected_y,
        ProjectedExtent {
            x_min: extent.x_min,
            x_max: extent.x_max,
            y_min: extent.y_min,
            y_max: extent.y_max,
        },
    ))
}

fn projected_geographic_frame_bounds(
    projector: ProjectionProjector,
    bounds: GeographicBounds,
) -> Option<ProjectedBounds> {
    let mut projected = ProjectedBounds::default();
    let segments = if bounds.longitude_span_deg() >= 300.0 {
        180
    } else {
        96
    };
    let west = normalize_longitude_deg(bounds.west_deg);
    let mut east = normalize_longitude_deg(bounds.east_deg);
    if bounds.longitude_span_deg() >= 359.0 {
        east = west + 360.0;
    } else if east < west {
        east += 360.0;
    }

    for step in 0..=segments {
        let t = step as f64 / segments as f64;
        let lon = normalize_longitude_deg(west + (east - west) * t);
        include_projected_point(&mut projected, projector.project(bounds.south_deg, lon));
        include_projected_point(&mut projected, projector.project(bounds.north_deg, lon));
    }
    for step in 0..=segments {
        let t = step as f64 / segments as f64;
        let lat = bounds.south_deg + (bounds.north_deg - bounds.south_deg) * t;
        include_projected_point(&mut projected, projector.project(lat, bounds.west_deg));
        include_projected_point(&mut projected, projector.project(lat, bounds.east_deg));
    }

    // Full-world and near-global frames cannot be represented safely by only
    // sampling the geographic rectangle perimeter. At the antimeridian,
    // normalized -180 and +180 can collapse onto the same projected side, and
    // projections such as Robinson reach their widest x extent around the
    // equator rather than along the north/south frame edges. Sample the
    // interior grid so the fitted projected frame is centered on the real map
    // silhouette instead of being biased toward one seam side.
    if should_sample_geographic_frame_interior(bounds) {
        let lat_segments = 72usize;
        let lon_segments = 180usize;
        for lat_step in 0..=lat_segments {
            let lat_t = lat_step as f64 / lat_segments as f64;
            let lat = bounds.south_deg + (bounds.north_deg - bounds.south_deg) * lat_t;
            for lon_step in 0..=lon_segments {
                let lon_t = lon_step as f64 / lon_segments as f64;
                let lon = normalize_longitude_deg(west + (east - west) * lon_t);
                include_projected_point(&mut projected, projector.project(lat, lon));
            }
        }
    }

    projected.is_valid().then_some(projected)
}

fn should_sample_geographic_frame_interior(bounds: GeographicBounds) -> bool {
    bounds.longitude_span_deg() >= 300.0 || (bounds.north_deg - bounds.south_deg).abs() >= 120.0
}

fn include_projected_point(bounds: &mut ProjectedBounds, point: (f64, f64)) {
    if point.0.is_finite() && point.1.is_finite() {
        bounds.include(point.0, point.1);
    }
}

fn build_projected_basemap(
    projector: ProjectionProjector,
    extent: &ProjectedExtent,
    frame_source: ProjectedFrameSource,
    options: ProjectedBasemapBuildOptions,
) -> Result<ProjectedBasemap, Box<dyn Error>> {
    let line_bbox = expanded_bbox(extent, options.line_pad_fraction.max(0.0));
    let polygon_bbox = expanded_bbox(extent, options.polygon_pad_fraction.max(0.0));
    let geographic_clip = basemap_geographic_clip(frame_source);

    let mut lines = Vec::new();
    if subtle_graticule_enabled(options.detail) {
        append_graticule_lines(
            &mut lines,
            projector,
            line_bbox,
            geographic_clip,
            options.detail,
        );
    }

    let line_densify_step_deg = basemap_line_densify_step_deg(options.detail);
    let max_projected_step = max_projected_basemap_segment_length(line_bbox);
    for layer in load_styled_basemap_features_for_detail(options.style, options.detail) {
        let color = Color::rgba(layer.color.r, layer.color.g, layer.color.b, layer.color.a);
        for line in layer.lines {
            let mut current = Vec::<(f64, f64)>::with_capacity(line.len());
            let mut previous_lonlat: Option<(f64, f64)> = None;
            let mut previous_projected: Option<(f64, f64)> = None;
            for (lon, lat) in line {
                if let Some((prev_lon, prev_lat)) = previous_lonlat {
                    let steps = densified_lonlat_segment_steps(
                        prev_lon,
                        prev_lat,
                        lon,
                        lat,
                        line_densify_step_deg,
                    );
                    for step in 1..=steps {
                        let t = step as f64 / steps as f64;
                        let point_lon = interpolate_longitude(prev_lon, lon, t);
                        let point_lat = prev_lat + (lat - prev_lat) * t;
                        push_projected_line_point(
                            &mut lines,
                            &mut current,
                            &mut previous_projected,
                            projector,
                            geographic_clip,
                            line_bbox,
                            max_projected_step,
                            point_lon,
                            point_lat,
                            color,
                            layer.width,
                            layer.role,
                        );
                    }
                } else {
                    push_projected_line_point(
                        &mut lines,
                        &mut current,
                        &mut previous_projected,
                        projector,
                        geographic_clip,
                        line_bbox,
                        max_projected_step,
                        lon,
                        lat,
                        color,
                        layer.width,
                        layer.role,
                    );
                }
                previous_lonlat = Some((lon, lat));
            }
            if current.len() >= 2 {
                lines.push(ProjectedLineOverlay {
                    points: current,
                    color,
                    width: layer.width,
                    role: layer.role,
                });
            }
        }
    }

    let mut polygons = Vec::new();
    let polygon_densify_step_deg = basemap_polygon_densify_step_deg(options.detail);
    for layer in load_styled_basemap_polygons_for_detail(options.style, options.detail) {
        let color = Color::rgba(layer.color.r, layer.color.g, layer.color.b, layer.color.a);
        for polygon in layer.polygons {
            let rings: Vec<Vec<(f64, f64)>> = polygon
                .into_iter()
                .filter(|ring| {
                    geographic_clip
                        .map(|bounds| ring.iter().any(|&(lon, lat)| bounds.contains(lat, lon)))
                        .unwrap_or(true)
                })
                .flat_map(|ring| project_densified_ring(projector, &ring, polygon_densify_step_deg))
                .filter(|ring| ring_overlaps_bbox(ring, polygon_bbox))
                .collect();
            if !rings.is_empty() {
                polygons.push(ProjectedPolygonFill {
                    rings,
                    color,
                    role: layer.role,
                });
            }
        }
    }

    Ok(ProjectedBasemap { lines, polygons })
}

fn basemap_geographic_clip(frame_source: ProjectedFrameSource) -> Option<GeographicBounds> {
    let _ = frame_source;
    None
}

fn subtle_graticule_enabled(detail: BasemapDetail) -> bool {
    if matches!(detail, BasemapDetail::Regional) {
        return false;
    }
    std::env::var("RUSTWX_BASEMAP_GRATICULE")
        .ok()
        .map(|value| parse_basemap_graticule_flag(&value))
        .unwrap_or(DEFAULT_BASEMAP_GRATICULE)
}

fn parse_basemap_graticule_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn append_graticule_lines(
    lines: &mut Vec<ProjectedLineOverlay>,
    projector: ProjectionProjector,
    bbox: (f64, f64, f64, f64),
    geographic_clip: Option<GeographicBounds>,
    detail: BasemapDetail,
) {
    let color = match detail {
        BasemapDetail::Global => Color::rgba(42, 52, 66, 30),
        BasemapDetail::Broad => Color::rgba(42, 52, 66, 24),
        BasemapDetail::Regional => Color::rgba(42, 52, 66, 0),
    };
    let step_deg = match detail {
        BasemapDetail::Global => 2.0,
        BasemapDetail::Broad => 1.0,
        BasemapDetail::Regional => 0.5,
    };
    let max_projected_step = max_projected_basemap_segment_length(bbox);

    let latitude_lines: &[f64] = match detail {
        BasemapDetail::Global => &[-60.0, -30.0, 0.0, 30.0, 60.0],
        BasemapDetail::Broad => &[-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0, 80.0],
        BasemapDetail::Regional => &[],
    };
    for &lat in latitude_lines {
        let mut current = Vec::new();
        let mut previous_projected = None;
        let mut lon = -180.0;
        while lon <= 180.0 {
            push_projected_line_point(
                lines,
                &mut current,
                &mut previous_projected,
                projector,
                geographic_clip,
                bbox,
                max_projected_step,
                lon,
                lat,
                color,
                1,
                LineworkRole::Generic,
            );
            lon += step_deg;
        }
        flush_projected_line(lines, &mut current, color, 1, LineworkRole::Generic);
    }

    let lon_step = match detail {
        BasemapDetail::Global => 30,
        BasemapDetail::Broad => 20,
        BasemapDetail::Regional => 30,
    };
    for lon in (-180..=180).step_by(lon_step) {
        let mut current = Vec::new();
        let mut previous_projected = None;
        let mut lat = -80.0;
        while lat <= 80.0 {
            push_projected_line_point(
                lines,
                &mut current,
                &mut previous_projected,
                projector,
                geographic_clip,
                bbox,
                max_projected_step,
                lon as f64,
                lat,
                color,
                1,
                LineworkRole::Generic,
            );
            lat += step_deg;
        }
        flush_projected_line(lines, &mut current, color, 1, LineworkRole::Generic);
    }
}

fn basemap_line_densify_step_deg(detail: BasemapDetail) -> f64 {
    match detail {
        BasemapDetail::Global => 1.25,
        BasemapDetail::Broad => 0.9,
        BasemapDetail::Regional => 0.65,
    }
}

fn basemap_polygon_densify_step_deg(detail: BasemapDetail) -> f64 {
    match detail {
        BasemapDetail::Global => 2.0,
        BasemapDetail::Broad => 1.5,
        BasemapDetail::Regional => 1.0,
    }
}

fn max_projected_basemap_segment_length(bbox: (f64, f64, f64, f64)) -> f64 {
    let width = (bbox.1 - bbox.0).abs();
    let height = (bbox.3 - bbox.2).abs();
    width.max(height).max(1.0) * 0.30
}

fn densified_lonlat_segment_steps(
    lon0: f64,
    lat0: f64,
    lon1: f64,
    lat1: f64,
    max_step_deg: f64,
) -> usize {
    if !lon0.is_finite()
        || !lat0.is_finite()
        || !lon1.is_finite()
        || !lat1.is_finite()
        || !max_step_deg.is_finite()
        || max_step_deg <= 0.0
    {
        return 1;
    }
    let lon_span = wrapped_longitude_delta_deg(lon0, lon1).abs();
    let lat_span = (lat1 - lat0).abs();
    (lon_span.max(lat_span) / max_step_deg).ceil().max(1.0) as usize
}

fn wrapped_longitude_delta_deg(lon0: f64, lon1: f64) -> f64 {
    let mut delta = normalize_longitude_deg(lon1) - normalize_longitude_deg(lon0);
    if delta > 180.0 {
        delta -= 360.0;
    } else if delta < -180.0 {
        delta += 360.0;
    }
    delta
}

fn interpolate_longitude(lon0: f64, lon1: f64, t: f64) -> f64 {
    normalize_longitude_deg(
        normalize_longitude_deg(lon0) + wrapped_longitude_delta_deg(lon0, lon1) * t,
    )
}

fn push_projected_line_point(
    lines: &mut Vec<ProjectedLineOverlay>,
    current: &mut Vec<(f64, f64)>,
    previous_projected: &mut Option<(f64, f64)>,
    projector: ProjectionProjector,
    geographic_clip: Option<GeographicBounds>,
    bbox: (f64, f64, f64, f64),
    max_projected_step: f64,
    lon: f64,
    lat: f64,
    color: Color,
    width: u32,
    role: LineworkRole,
) {
    if geographic_clip.is_some_and(|bounds| !bounds.contains(lat, lon)) {
        flush_projected_line(lines, current, color, width, role);
        *previous_projected = None;
        return;
    }
    let point = projector.project(lat, lon);
    if !point.0.is_finite() || !point.1.is_finite() {
        flush_projected_line(lines, current, color, width, role);
        *previous_projected = None;
        return;
    }

    if let Some(previous) = *previous_projected {
        if projected_distance(previous, point) > max_projected_step {
            flush_projected_line(lines, current, color, width, role);
            if point_in_bbox(point, bbox) {
                current.push(point);
            }
            *previous_projected = Some(point);
            return;
        }
        append_clipped_projected_segment(lines, current, previous, point, bbox, color, width, role);
    } else if point_in_bbox(point, bbox) {
        current.push(point);
    }

    if !point_in_bbox(point, bbox) {
        flush_projected_line(lines, current, color, width, role);
    }
    *previous_projected = Some(point);
}

fn flush_projected_line(
    lines: &mut Vec<ProjectedLineOverlay>,
    current: &mut Vec<(f64, f64)>,
    color: Color,
    width: u32,
    role: LineworkRole,
) {
    if current.len() >= 2 {
        lines.push(ProjectedLineOverlay {
            points: std::mem::take(current),
            color,
            width,
            role,
        });
    } else {
        current.clear();
    }
}

fn append_clipped_projected_segment(
    lines: &mut Vec<ProjectedLineOverlay>,
    current: &mut Vec<(f64, f64)>,
    previous: (f64, f64),
    point: (f64, f64),
    bbox: (f64, f64, f64, f64),
    color: Color,
    width: u32,
    role: LineworkRole,
) {
    let Some((start, end)) = clip_projected_segment_to_bbox(previous, point, bbox) else {
        if !point_in_bbox(point, bbox) {
            flush_projected_line(lines, current, color, width, role);
        }
        return;
    };

    if current.is_empty() {
        current.push(start);
    } else if current
        .last()
        .is_some_and(|&last| !projected_points_close(last, start))
    {
        flush_projected_line(lines, current, color, width, role);
        current.push(start);
    }
    if current
        .last()
        .is_none_or(|&last| !projected_points_close(last, end))
    {
        current.push(end);
    }
}

fn clip_projected_segment_to_bbox(
    p0: (f64, f64),
    p1: (f64, f64),
    bbox: (f64, f64, f64, f64),
) -> Option<((f64, f64), (f64, f64))> {
    let (x_min, x_max, y_min, y_max) = bbox;
    if x_min > x_max || y_min > y_max {
        return None;
    }

    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let mut t0 = 0.0;
    let mut t1 = 1.0;

    for (p, q) in [
        (-dx, p0.0 - x_min),
        (dx, x_max - p0.0),
        (-dy, p0.1 - y_min),
        (dy, y_max - p0.1),
    ] {
        if p.abs() <= f64::EPSILON {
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
            if r > t0 {
                t0 = r;
            }
        } else {
            if r < t0 {
                return None;
            }
            if r < t1 {
                t1 = r;
            }
        }
    }

    Some((
        (p0.0 + dx * t0, p0.1 + dy * t0),
        (p0.0 + dx * t1, p0.1 + dy * t1),
    ))
}

fn projected_points_close(a: (f64, f64), b: (f64, f64)) -> bool {
    projected_distance(a, b) <= 1.0e-6
}

fn projected_distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

/// Projects one lon/lat ring, densified, into one or more projected rings.
///
/// D-08 (2.8.8 acceptance row CY1): a ring that straddles the projection's
/// cut meridian (`central + 180`) used to come back as ONE ring whose
/// vertices jump from one edge of the projected plane to the other.  Its
/// projected bounding box then spans the whole plane, so it passed
/// `ring_overlaps_bbox` and the scanline fill painted every row the ring
/// covers across the full width of the map.  On the cyclone d01 Mercator
/// grid (central meridian -89.3) the Tibetan lakes Nam Co and Yamdrok Tso
/// sit on the cut at 90.7E and drew two full-width lake-coloured bands at
/// their own latitudes (about 30.7N and 29.0N), over the Gulf coast.
///
/// A ring that crosses the cut is therefore split there: each piece runs
/// from the cut back to the cut on one side of the plane and is closed
/// along the cut itself, which is where the true boundary of the visible
/// half lies.  A piece far from the frame is then culled like any other
/// ring.  A ring that never crosses the cut is projected exactly as before.
fn project_densified_ring(
    projector: ProjectionProjector,
    ring: &[(f64, f64)],
    max_step_deg: f64,
) -> Vec<Vec<(f64, f64)>> {
    if ring.is_empty() {
        return Vec::new();
    }
    let mut dense = Vec::with_capacity(ring.len());
    let mut previous_lonlat: Option<(f64, f64)> = None;
    for &(lon, lat) in ring {
        if let Some((prev_lon, prev_lat)) = previous_lonlat {
            let steps = densified_lonlat_segment_steps(prev_lon, prev_lat, lon, lat, max_step_deg);
            for step in 1..=steps {
                let t = step as f64 / steps as f64;
                let point_lon = interpolate_longitude(prev_lon, lon, t);
                let point_lat = prev_lat + (lat - prev_lat) * t;
                dense.push((point_lon, point_lat));
            }
        } else {
            dense.push((lon, lat));
        }
        previous_lonlat = Some((lon, lat));
    }
    project_ring_at_seam(projector, &dense)
}

fn project_ring_at_seam(
    projector: ProjectionProjector,
    ring: &[(f64, f64)],
) -> Vec<Vec<(f64, f64)>> {
    let project_all = |points: &[(f64, f64)]| -> Vec<(f64, f64)> {
        points
            .iter()
            .map(|&(lon, lat)| projector.project(lat, lon))
            .filter(|point| point.0.is_finite() && point.1.is_finite())
            .collect()
    };
    let pieces = projector
        .seam_longitude_deg()
        .and_then(|seam| split_lonlat_ring_at_seam(ring, seam));
    match pieces {
        None => vec![project_all(ring)],
        Some(pieces) => pieces
            .iter()
            .map(|piece| project_all(piece))
            .filter(|piece| piece.len() >= 3)
            .collect(),
    }
}

/// How far inside the cut a seam vertex is placed, in degrees, so it
/// projects onto the intended edge of the plane.
const SEAM_EDGE_EPSILON_DEG: f64 = 1.0e-9;

/// A vertex this close to the cut, in degrees, lies on it.  A basemap ring cut
/// at the date line holds vertices at 180 W and 180 E, and interpolating
/// towards one gives -179.99999999999997 as often as 180: without the snap the
/// two rounding cases of one vertex lie on opposite edges of the plane.
const SEAM_SNAP_DEG: f64 = 1.0e-7;

/// Splits a densified lon/lat ring where it crosses the cut meridian
/// `seam_deg`.  Returns `None` when it never does (the caller keeps the
/// ring untouched), otherwise one closed-along-the-cut piece per side run.
fn split_lonlat_ring_at_seam(dense: &[(f64, f64)], seam_deg: f64) -> Option<Vec<Vec<(f64, f64)>>> {
    if dense.len() < 2 || !seam_deg.is_finite() {
        return None;
    }
    let central = seam_deg - 180.0;
    // Longitudes relative to the plane's centre, in (-180, 180]; a vertex on
    // the cut is 180 exactly and is placed just inside the eastern edge.
    //
    // THE BREAKAGE THIS PREVENTS (gpuwm-hex 0.7.6 to 0.7.13, a whole globe
    // drawn about 0): Wrangel Island's western part has vertices at 180 W.
    // One came out of the interpolation as -179.99999999999997, the next as
    // 180, no crossing was found between them, and the piece held a segment
    // from one edge of the map to the other. The land mask of the
    // sea-surface temperature and sea-ice maps turned over along it: a false
    // line over the Arctic Ocean at about 71.5 N.
    let relative = |lon: f64| {
        let rel = normalize_longitude_deg(lon - central);
        if 180.0 - rel.abs() < SEAM_SNAP_DEG { 180.0 } else { rel }
    };
    let placed = |rel: f64| central + if rel == 180.0 { 180.0 - SEAM_EDGE_EPSILON_DEG } else { rel };
    let mut walk: Vec<(f64, f64)> = dense.iter().map(|&(lon, lat)| (relative(lon), lat)).collect();
    if walk.first() != walk.last() {
        walk.push(walk[0]);
    }
    let touches = walk.iter().any(|point| point.0 == 180.0);
    let mut pieces: Vec<Vec<(f64, f64)>> = vec![vec![(placed(walk[0].0), walk[0].1)]];
    for pair in walk.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let rel_a = a.0;
        let delta = wrapped_longitude_delta_deg(a.0, b.0);
        let reached = rel_a + delta;
        let (bound, exit_rel, enter_rel) = if reached > 180.0 + SEAM_EDGE_EPSILON_DEG {
            (
                180.0,
                180.0 - SEAM_EDGE_EPSILON_DEG,
                -180.0 + SEAM_EDGE_EPSILON_DEG,
            )
        } else if reached <= -180.0 + SEAM_EDGE_EPSILON_DEG {
            (
                -180.0,
                -180.0 + SEAM_EDGE_EPSILON_DEG,
                180.0 - SEAM_EDGE_EPSILON_DEG,
            )
        } else {
            pieces.last_mut().expect("one piece is always open").push((placed(b.0), b.1));
            continue;
        };
        let t = if delta.abs() > 0.0 {
            ((bound - rel_a) / delta).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let lat = a.1 + (b.1 - a.1) * t;
        pieces
            .last_mut()
            .expect("one piece is always open")
            .push((central + exit_rel, lat));
        pieces.push(vec![(central + enter_rel, lat), (placed(b.0), b.1)]);
    }
    if pieces.len() < 2 {
        // Never crossed. A ring with a vertex on the cut lies on its eastern side and is drawn there.
        return touches.then_some(pieces);
    }
    // The walk is closed, so the last run continues straight into the first.
    let first = pieces.remove(0);
    let last = pieces.last_mut().expect("at least one crossing");
    last.extend(first.into_iter().skip(1));
    // A ring goes round a pole when its longitude winds a whole turn; a ring that only touches the cut (a vertex
    // on 180 W or 180 E, as the basemap's land along the date line has) winds none, whatever its crossings.
    let winding: f64 = walk.windows(2).map(|pair| wrapped_longitude_delta_deg(pair[0].0, pair[1].0)).sum();
    if winding.abs() > 180.0 {
        close_pole_ring_through_its_pole(&mut pieces, dense, central);
    }
    Some(pieces)
}

/// A ring whose longitude winds a whole turn goes round a pole (Antarctica on a globe centred away from 0).
/// Its one piece enters the plane at one edge and leaves it at the other at the same latitude, so the straight
/// closing segment between them ran across the whole map at that latitude, and the fill between that line and the
/// pole was lost. The piece is closed through the pole instead: down the cut on the exit edge, along the pole line,
/// and up the cut on the entry edge. A piece whose two ends already sit at the pole is left as it was.
///
/// THE BREAKAGE THIS PREVENTS (gpuwm-hex 0.7.6, 8 Dec 2026, a 60 km gfs_v17 globe drawn about 175 W): the Antarctic
/// land polygon stopped at a straight line near 76 S, so the sea-ice map's land mask left the interior open and the
/// fill drawn under the land showed as a streaked band of ice south of it.
fn close_pole_ring_through_its_pole(pieces: &mut [Vec<(f64, f64)>], dense: &[(f64, f64)], central: f64) {
    const AT_POLE_DEG: f64 = 89.999;
    const STEP_DEG: f64 = 1.0;
    let mean_lat = dense.iter().map(|p| p.1).sum::<f64>() / dense.len().max(1) as f64;
    let pole = if mean_lat < 0.0 { -90.0 } else { 90.0 };
    for piece in pieces.iter_mut() {
        let (Some(&start), Some(&end)) = (piece.first(), piece.last()) else {
            continue;
        };
        let rel_start = normalize_longitude_deg(start.0 - central);
        let rel_end = normalize_longitude_deg(end.0 - central);
        let on_opposite_edges =
            rel_start.abs() > 179.0 && rel_end.abs() > 179.0 && rel_start.signum() != rel_end.signum();
        // The basemap's Antarctica holds the pole line itself, as two vertices at 180 W and 180 E. Where the cut is
        // that meridian (the usual centre, 0) both lie on the eastern edge, down the cut to the pole and back up it:
        // no area, so the piece is closed through the pole like any other.
        if !on_opposite_edges || (start.1.abs() >= AT_POLE_DEG && end.1.abs() >= AT_POLE_DEG) {
            continue;
        }
        let toward = |from: f64| -> Vec<f64> {
            let span = pole - from;
            let steps = (span.abs() / STEP_DEG).ceil().max(1.0) as usize;
            (1..=steps).map(|k| from + span * k as f64 / steps as f64).collect()
        };
        let down: Vec<(f64, f64)> = toward(end.1).into_iter().map(|lat| (end.0, lat)).collect();
        let mut up: Vec<(f64, f64)> = toward(start.1).into_iter().map(|lat| (start.0, lat)).collect();
        up.reverse();
        piece.extend(down);
        // `up` starts at the pole on the entry edge and climbs to just below the piece's first point.
        piece.extend(up.into_iter().filter(|p| (p.1 - start.1).abs() > 1.0e-12));
    }
}

fn point_in_bbox(point: (f64, f64), bbox: (f64, f64, f64, f64)) -> bool {
    point.0 >= bbox.0 && point.0 <= bbox.1 && point.1 >= bbox.2 && point.1 <= bbox.3
}

fn expanded_bbox(extent: &ProjectedExtent, pad_fraction: f64) -> (f64, f64, f64, f64) {
    let pad_x = 0.5 * pad_fraction * (extent.x_max - extent.x_min);
    let pad_y = 0.5 * pad_fraction * (extent.y_max - extent.y_min);
    (
        extent.x_min - pad_x,
        extent.x_max + pad_x,
        extent.y_min - pad_y,
        extent.y_max + pad_y,
    )
}

fn ring_overlaps_bbox(ring: &[(f64, f64)], bbox: (f64, f64, f64, f64)) -> bool {
    let mut bounds = ProjectedBounds::default();
    for &(x, y) in ring {
        bounds.include(x, y);
    }
    bounds.is_valid()
        && !(bounds.max_x < bbox.0
            || bounds.min_x > bbox.1
            || bounds.max_y < bbox.2
            || bounds.min_y > bbox.3)
}

fn normalize_longitude_deg(lon_deg: f64) -> f64 {
    let mut lon = lon_deg % 360.0;
    if lon > 180.0 {
        lon -= 360.0;
    } else if lon <= -180.0 {
        lon += 360.0;
    }
    lon
}

#[derive(Debug, Clone, Copy)]
struct ProjectedBounds {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl Default for ProjectedBounds {
    fn default() -> Self {
        Self {
            min_x: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            min_y: f64::INFINITY,
            max_y: f64::NEG_INFINITY,
        }
    }
}

impl ProjectedBounds {
    fn include(&mut self, x: f64, y: f64) {
        self.min_x = self.min_x.min(x);
        self.max_x = self.max_x.max(x);
        self.min_y = self.min_y.min(y);
        self.max_y = self.max_y.max(y);
    }

    fn is_valid(self) -> bool {
        self.min_x.is_finite()
            && self.max_x.is_finite()
            && self.min_y.is_finite()
            && self.max_y.is_finite()
    }

    fn expanded(self, pad_fraction: f64) -> Self {
        let width = self.max_x - self.min_x;
        let height = self.max_y - self.min_y;
        let pad_x = width * pad_fraction / 2.0;
        let pad_y = height * pad_fraction / 2.0;
        Self {
            min_x: self.min_x - pad_x,
            max_x: self.max_x + pad_x,
            min_y: self.min_y - pad_y,
            max_y: self.max_y + pad_y,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::ProjectionSpec;

    fn sample_lat_lon() -> (Vec<f32>, Vec<f32>) {
        (
            vec![35.0, 35.0, 35.0, 36.0, 36.0, 36.0],
            vec![-100.0, -99.0, -98.0, -100.0, -99.0, -98.0],
        )
    }

    #[test]
    fn projected_domain_builder_supports_full_domain_geographic_projection() {
        let (lat, lon) = sample_lat_lon();
        let domain = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::full_domain(2.0)
                .with_projection(ProjectionSpec::Geographic),
        )
        .expect("domain should build");

        assert_eq!(domain.x.len(), lat.len());
        assert_eq!(domain.y.len(), lat.len());
        assert!(domain.extent.x_min < 0.0);
        assert!(domain.extent.x_max > 0.0);
        assert!(domain.extent.y_max > domain.extent.y_min);
    }

    #[test]
    fn projected_domain_builder_respects_geographic_crop_bounds() {
        let (lat, lon) = sample_lat_lon();
        let full = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::full_domain(1.5)
                .with_projection(ProjectionSpec::Geographic),
        )
        .expect("full domain");
        let cropped = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::from_bounds((-99.25, -98.25, 35.0, 36.0), 1.5)
                .with_projection(ProjectionSpec::Geographic),
        )
        .expect("cropped domain");

        assert!(
            cropped.extent.x_max - cropped.extent.x_min < full.extent.x_max - full.extent.x_min
        );
    }

    #[test]
    fn grid_intersection_frame_uses_model_cells_not_requested_rectangle() {
        let lat = vec![0.0, 0.0, 1.0, 1.0];
        let lon = vec![0.0, 1.0, 0.2, 0.8];
        let rectangle = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::from_bounds((0.1, 0.9, 0.0, 1.0), 1.0)
                .with_projection(ProjectionSpec::Geographic),
        )
        .expect("rectangle frame");
        let grid_intersection = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::from_bounds((0.1, 0.9, 0.0, 1.0), 1.0)
                .with_projection(ProjectionSpec::Geographic)
                .with_geographic_grid_intersection_frame((0.1, 0.9, 0.0, 1.0)),
        )
        .expect("grid intersection frame");

        assert!(
            grid_intersection.extent.x_max - grid_intersection.extent.x_min
                < rectangle.extent.x_max - rectangle.extent.x_min
        );
    }

    #[test]
    fn projected_frames_do_not_geographically_clip_basemap_linework() {
        let bounds = GeographicBounds::new(-125.0, -110.0, 30.0, 49.0);

        assert!(basemap_geographic_clip(ProjectedFrameSource::GeographicBounds(bounds)).is_none());
        assert!(
            basemap_geographic_clip(ProjectedFrameSource::GeographicGridIntersection(bounds))
                .is_none()
        );
    }

    #[test]
    fn projected_segments_clip_to_bbox_edges() {
        let bbox = (0.0, 10.0, 0.0, 10.0);

        let clipped = clip_projected_segment_to_bbox((-5.0, 5.0), (5.0, 5.0), bbox)
            .expect("segment should enter bbox");
        assert!((clipped.0.0 - 0.0).abs() < 1.0e-9);
        assert!((clipped.0.1 - 5.0).abs() < 1.0e-9);
        assert!((clipped.1.0 - 5.0).abs() < 1.0e-9);
        assert!((clipped.1.1 - 5.0).abs() < 1.0e-9);

        let clipped = clip_projected_segment_to_bbox((5.0, 5.0), (15.0, 5.0), bbox)
            .expect("segment should exit bbox");
        assert!((clipped.0.0 - 5.0).abs() < 1.0e-9);
        assert!((clipped.0.1 - 5.0).abs() < 1.0e-9);
        assert!((clipped.1.0 - 10.0).abs() < 1.0e-9);
        assert!((clipped.1.1 - 5.0).abs() < 1.0e-9);

        assert!(clip_projected_segment_to_bbox((-5.0, -5.0), (-1.0, -1.0), bbox).is_none());
    }

    #[test]
    fn geographic_crop_bounds_can_cross_antimeridian() {
        let lat = vec![-20.0, -18.0, -20.0, -18.0, 0.0, 0.0, 40.0, -40.0];
        let lon = vec![176.0, 178.0, -179.0, -178.0, -60.0, 30.0, 120.0, -100.0];
        let cropped = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::from_bounds((176.0, -178.0, -22.0, -15.0), 1.5)
                .with_projection(ProjectionSpec::Geographic),
        )
        .expect("cropped antimeridian domain");

        assert!(
            cropped.extent.x_max - cropped.extent.x_min < 20.0,
            "antimeridian crop should not frame the whole globe: {:?}",
            cropped.extent
        );
    }

    #[test]
    fn global_geographic_bounds_center_on_greenwich() {
        let bounds = GeographicBounds::new(-180.0, 179.999, -90.0, 90.0);

        assert_eq!(bounds.center_longitude(), 0.0);
        assert!(bounds.contains(0.0, 180.0));
        assert!(bounds.contains(0.0, -179.75));
        assert!(bounds.contains(0.0, 0.0));
    }

    #[test]
    fn global_robinson_frame_is_centered_on_world_silhouette() {
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for row_lat in [-85.0_f32, -60.0, -30.0, 0.0, 30.0, 60.0, 85.0] {
            for col_lon in (-180..=180).step_by(30) {
                lat.push(row_lat);
                lon.push(col_lon as f32);
            }
        }

        let domain = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::from_bounds((-180.0, 180.0, -85.0, 85.0), 16.0 / 9.0)
                .with_projection(ProjectionSpec::Robinson {
                    central_meridian_deg: 0.0,
                }),
        )
        .expect("global Robinson domain should build");

        let center_x = (domain.extent.x_min + domain.extent.x_max) / 2.0;
        let width = domain.extent.x_max - domain.extent.x_min;
        assert!(
            center_x.abs() < width * 0.01,
            "global Robinson frame should be centered, got extent {:?}",
            domain.extent
        );
    }

    #[test]
    fn basemap_densification_takes_short_antimeridian_path() {
        assert_eq!(
            densified_lonlat_segment_steps(179.0, 0.0, -179.0, 0.0, 1.0),
            2
        );
        assert!((interpolate_longitude(179.0, -179.0, 0.5).abs() - 180.0).abs() < 1.0e-9);
    }

    #[test]
    fn projected_ring_densification_adds_curve_support_points() {
        let projector = ProjectionSpec::Robinson {
            central_meridian_deg: 0.0,
        }
        .build_projector(None, None, &[0.0, 10.0], &[0.0, 20.0])
        .expect("projector");
        let ring = vec![(0.0, 0.0), (20.0, 10.0)];
        let projected = project_densified_ring(projector, &ring, 2.0);

        assert_eq!(projected.len(), 1);
        assert!(projected[0].len() > ring.len());
    }

    fn mercator_gulf_projector() -> ProjectionProjector {
        // The 2.8.8 acceptance CY1 d01 grid: Mercator, stand_lon -89.3, so
        // the projection is cut at 90.7E.
        ProjectionSpec::Mercator {
            latitude_of_true_scale_deg: 24.4,
            central_meridian_deg: -89.3,
        }
        .build_projector(None, None, &[15.0, 33.0], &[-100.0, -78.0])
        .expect("projector")
    }

    /// The width of the projected plane: from just west of the cut at 90.7E
    /// (its east edge) to just east of it (its west edge).
    fn projected_plane_width(projector: ProjectionProjector) -> f64 {
        projector.project(0.0, 90.7 - 1.0e-6).0 - projector.project(0.0, 90.7 + 1.0e-6).0
    }

    fn ring_x_span(ring: &[(f64, f64)]) -> f64 {
        let min = ring.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let max = ring.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        max - min
    }

    /// D-08: a ring straddling the projection cut must not come back as one
    /// ring spanning the whole plane (it drew a full-width lake band).
    #[test]
    fn ring_straddling_the_projection_cut_is_split_at_the_cut() {
        let projector = mercator_gulf_projector();
        assert!((projector.seam_longitude_deg().unwrap() - 90.7).abs() < 1.0e-9);
        // A lake-sized box across 90.7E at the latitude of Nam Co.
        let ring = vec![
            (90.2, 30.5),
            (91.0, 30.5),
            (91.0, 30.9),
            (90.2, 30.9),
            (90.2, 30.5),
        ];
        let pieces = project_densified_ring(projector, &ring, 1.0);
        assert_eq!(pieces.len(), 2, "one piece per side of the cut");
        let world = projected_plane_width(projector);
        for piece in &pieces {
            assert!(
                ring_x_span(piece) < 0.01 * world,
                "a piece spans {} of a {} wide plane",
                ring_x_span(piece),
                world
            );
            let all_east = piece.iter().all(|p| p.0 > 0.0);
            let all_west = piece.iter().all(|p| p.0 < 0.0);
            assert!(all_east || all_west, "a piece stays on one side: {piece:?}");
        }
    }

    #[test]
    fn mesh_ring_projection_keeps_indices_and_splits_rotated_seam() {
        let lat = [15.0, 33.0];
        let lon = [-100.0, -78.0];
        let options = ProjectedMapBuildOptions::full_domain(1.5).with_projection(
            ProjectionSpec::Mercator {
                latitude_of_true_scale_deg: 24.4,
                central_meridian_deg: -89.3,
            });
        // Input rings use (lat, lon), unlike the private basemap helper.
        let rings = vec![
            vec![(30.5, 90.2), (30.5, 91.0), (30.9, 91.0), (30.9, 90.2)],
            vec![(30.0, -90.4), (30.0, -89.7), (30.35, -89.7), (30.35, -90.4)],
        ];
        let pieces = project_geographic_rings_with_options(&lat, &lon, &options, &rings)
            .expect("mesh ring projection");
        assert_eq!(pieces.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 0, 1]);
        let world = projected_plane_width(mercator_gulf_projector());
        for (_, ring) in &pieces[..2] {
            assert!(ring_x_span(ring) < world * 0.01, "seam cell spans the map");
        }
        assert_eq!(pieces[2].1,
            project_geographic_points_with_options(&lat, &lon, &options, &rings[1])
                .expect("unchanged off-seam cell"));
    }

    /// Whether `point` lies inside `rings` by the fill's own even-odd rule.
    fn inside_even_odd(rings: &[Vec<(f64, f64)>], point: (f64, f64)) -> bool {
        let mut inside = false;
        for ring in rings {
            for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                if (a.1 > point.1) != (b.1 > point.1)
                    && point.0 < (b.0 - a.0) * (point.1 - a.1) / (b.1 - a.1) + a.0
                {
                    inside = !inside;
                }
            }
        }
        inside
    }

    /// The whole-globe land outlines, drawn about any centre, never step across the map: the western part of Wrangel
    /// Island has vertices at 180 W, one of which came out of the interpolation as -179.99999999999997 and the next as
    /// 180, and the sea-surface temperature and sea-ice maps drew a line over the Arctic Ocean at about 71.5 N.
    #[test]
    fn no_land_outline_of_the_whole_globe_steps_across_the_map() {
        let wrangel = vec![
            (-180.0, 71.51571433642827), (-179.87187500000003, 71.55762), (-179.02, 71.5555), (-177.5779, 71.2694),
            (-177.6635, 71.1327), (-178.6937, 70.8930), (-180.0, 70.83219920854673), (-180.0, 71.51571433642827),
        ];
        let mut rings = vec![wrangel];
        let root = crate::checked_in_natural_earth_110m_root().expect("the basemap is in the source tree");
        for polygon in crate::features::load_polygons_from_shapefile(&root.join("ne_110m_admin_0_countries.shp"))
            .expect("the countries")
        {
            rings.extend(polygon);
        }
        assert!(rings.len() > 200, "{} rings", rings.len());
        for central in [0.0, -175.0, 175.0, -100.0, 137.77, 1.4] {
            let projector = ProjectionSpec::Robinson { central_meridian_deg: central }
                .build_projector(None, None, &[-80.0, 80.0], &[-180.0, 180.0])
                .expect("robinson projector");
            let edge = projector.project(0.0, central + 179.999).0 - projector.project(0.0, central - 179.999).0;
            let pole = projector.project(89.9, central).1;
            for ring in &rings {
                for piece in project_densified_ring(projector, ring, 2.0) {
                    for (a, b) in piece.iter().zip(piece.iter().cycle().skip(1)) {
                        let along_the_pole = a.1.abs() >= pole && b.1.abs() >= pole;
                        assert!(along_the_pole || (a.0 - b.0).abs() < 0.5 * edge.abs(),
                            "about {central}: a land outline runs from {a:?} to {b:?}");
                    }
                }
            }
        }
    }

    /// gpuwm-hex 0.7.6 (8 Dec 2026): a globe drawn about 175 W cut the Antarctic ring once, and its closing segment ran
    /// straight across the map near 76 S, so the land mask stopped there and the sea-ice fill under the land showed.
    #[test]
    fn a_ring_round_a_pole_cut_once_is_closed_through_the_pole() {
        let ring: Vec<(f64, f64)> = (0..=72).map(|k| (-180.0 + 5.0 * k as f64, -70.0 - 3.0 * ((k % 7) as f64 / 7.0))).collect();
        let central = -175.0;
        let pieces = split_lonlat_ring_at_seam(&ring, central + 180.0).expect("crosses the cut once");
        assert_eq!(pieces.len(), 1);
        let piece = &pieces[0];
        assert!(piece.iter().any(|p| p.1 == -90.0), "closed through the south pole");
        // every point added south of the ring lies on the cut, never across the map
        for p in piece.iter().filter(|p| p.1 < -73.0) {
            assert!(normalize_longitude_deg(p.0 - central).abs() > 179.0, "{p:?} is off the cut");
        }
        // the Robinson outline of the piece reaches the pole line
        let projector = ProjectionSpec::Robinson { central_meridian_deg: central }
            .build_projector(None, None, &[-80.0, 80.0], &[-180.0, 180.0])
            .expect("robinson projector");
        let projected = project_ring_at_seam(projector, &ring);
        let lowest = projected.iter().flatten().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let pole_y = projector.project(-90.0, central).1;
        assert!((lowest - pole_y).abs() < 1.0e-6 * pole_y.abs().max(1.0), "{lowest} vs {pole_y}");
        // a ring that winds no turn is never closed through a pole, though it touches the cut (180 W) on its way
        let touching: Vec<(f64, f64)> = vec![(-180.0, 66.0), (-170.0, 66.0), (-170.0, 70.0), (-180.0, 70.0), (-180.0, 68.0),
                                             (179.0, 68.0), (179.0, 67.0), (-180.0, 67.0), (-180.0, 66.0)];
        for seam in [180.0, 5.0] {
            if let Some(pieces) = split_lonlat_ring_at_seam(&touching, seam) {
                assert!(pieces.iter().flatten().all(|p| p.1.abs() < 89.0), "{seam}: {pieces:?}");
            }
        }
        // a ring that holds the pole line itself (the basemap's Antarctica at the usual centre) covers the pole too
        let mut at_pole = vec![(-180.0, -90.0)];
        at_pole.extend((0..=72).map(|k| (-180.0 + 5.0 * k as f64, -70.0)));
        at_pole.push((180.0, -90.0));
        let central_zero = split_lonlat_ring_at_seam(&at_pole, 180.0).expect("cut at 180");
        for lon in [-179.0, -90.0, 0.0, 90.0, 179.0] {
            assert!(inside_even_odd(&central_zero, (lon, -80.0)), "{lon} E 80 S is Antarctica: {central_zero:?}");
            assert!(!inside_even_odd(&central_zero, (lon, -60.0)), "{lon} E 60 S is sea");
        }
        // the same ring drawn about 175 W is closed through the pole on the cut at 5 E
        let shifted = split_lonlat_ring_at_seam(&at_pole, central + 180.0).expect("cut at 5 E");
        assert!(shifted.iter().flatten().any(|p| p.1 == -90.0 && normalize_longitude_deg(p.0 - central).abs() > 179.0));
    }

    #[test]
    fn ring_clear_of_the_projection_cut_is_projected_unchanged() {
        let projector = mercator_gulf_projector();
        // Lake Pontchartrain-sized box, nowhere near 90.7E.
        let ring = vec![
            (-90.4, 30.0),
            (-89.7, 30.0),
            (-89.7, 30.35),
            (-90.4, 30.35),
            (-90.4, 30.0),
        ];
        let pieces = project_densified_ring(projector, &ring, 1.0);
        assert_eq!(pieces.len(), 1);
        let expected: Vec<(f64, f64)> = ring
            .iter()
            .map(|&(lon, lat)| projector.project(lat, lon))
            .collect();
        assert_eq!(pieces[0], expected);
    }

    #[test]
    fn polar_stereographic_has_no_cut() {
        let projector = ProjectionSpec::PolarStereographic {
            true_latitude_deg: 60.0,
            central_meridian_deg: -105.0,
            south_pole_on_projection_plane: false,
        }
        .build_projector(None, None, &[50.0, 70.0], &[-120.0, -90.0])
        .expect("projector");
        assert!(projector.seam_longitude_deg().is_none());
    }

    /// The widest horizontal step between consecutive vertices of a ring,
    /// its implicit closing edge included.  A ring that jumps across the
    /// projection cut has one step about as wide as the whole plane.
    fn ring_widest_x_step(ring: &[(f64, f64)]) -> f64 {
        (0..ring.len())
            .map(|i| (ring[(i + 1) % ring.len()].0 - ring[i].0).abs())
            .fold(0.0, f64::max)
    }

    /// D-08 end to end: no basemap ring built for the CY1 d01 frame jumps
    /// across the projection cut.  Before the fix the Nam Co and Yamdrok Tso
    /// rings (and the ocean ring) each carried an edge spanning the whole
    /// Mercator plane, and the lake rings filled as full-width bands.
    #[test]
    fn gulf_mercator_basemap_has_no_plane_spanning_lake_rings() {
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for row in 0..19 {
            for col in 0..26 {
                lat.push(15.0 + row as f32);
                lon.push(-101.0 + col as f32);
            }
        }
        let projected = build_projected_map_with_options(
            &lat,
            &lon,
            &ProjectedMapBuildOptions {
                domain: ProjectedDomainBuildOptions::full_domain(1.4).with_projection(
                    ProjectionSpec::Mercator {
                        latitude_of_true_scale_deg: 24.4,
                        central_meridian_deg: -89.3,
                    },
                ),
                basemap: Some(ProjectedBasemapBuildOptions::default()),
            },
        )
        .expect("map");
        let projector = mercator_gulf_projector();
        let plane = projected_plane_width(projector);
        assert!(!projected.polygons.is_empty(), "the frame has lakes to fill");
        for polygon in &projected.polygons {
            for ring in &polygon.rings {
                assert!(
                    ring_widest_x_step(ring) < 0.5 * plane,
                    "a basemap ring steps {:.0} m sideways on a {:.0} m wide plane",
                    ring_widest_x_step(ring),
                    plane
                );
            }
        }
    }

    #[test]
    fn hrrr_like_crop_outside_footprint_errors_instead_of_framing_full_domain() {
        let (lat, lon) = sample_lat_lon();
        let err = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::from_bounds((8.0, 15.0, 45.0, 52.0), 1.5)
                .with_projection(ProjectionSpec::Geographic),
        )
        .expect_err("outside HRRR-like footprint should error");

        assert!(
            err.to_string().contains("does not intersect"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn rap_like_crop_outside_footprint_errors_instead_of_framing_full_domain() {
        let lat = vec![20.0, 20.0, 55.0, 55.0, 35.0, 45.0];
        let lon = vec![-135.0, -60.0, -135.0, -60.0, -100.0, -80.0];
        let err = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::from_bounds((120.0, 150.0, -40.0, -20.0), 1.5)
                .with_projection(ProjectionSpec::Geographic),
        )
        .expect_err("outside RAP-like footprint should error");

        assert!(
            err.to_string().contains("does not intersect"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn gfs_like_global_crop_inside_footprint_still_builds() {
        let lat = vec![60.0, 60.0, 30.0, 30.0, 0.0, 0.0, -30.0, -30.0];
        let lon = vec![-130.0, -70.0, -120.0, -80.0, 0.0, 90.0, 120.0, -120.0];
        let cropped = build_projected_domain(
            &lat,
            &lon,
            &ProjectedDomainBuildOptions::from_bounds((-125.0, -75.0, 25.0, 50.0), 1.5)
                .with_projection(ProjectionSpec::Geographic),
        )
        .expect("GFS-like in-footprint crop should build");

        assert!(cropped.extent.x_min < cropped.extent.x_max);
        assert!(cropped.extent.y_min < cropped.extent.y_max);
    }

    #[test]
    fn projected_map_builder_can_skip_basemap_for_reusable_domain_scaffolds() {
        let (lat, lon) = sample_lat_lon();
        let projected = build_projected_map_with_options(
            &lat,
            &lon,
            &ProjectedMapBuildOptions::full_domain(1.4)
                .with_projection(ProjectionSpec::Geographic)
                .without_basemap(),
        )
        .expect("projected map");

        assert!(projected.lines.is_empty());
        assert!(projected.polygons.is_empty());
    }

    #[test]
    fn projected_map_rotation_transforms_domain_and_basemap_together() {
        let projected = ProjectedMap {
            projected_x: vec![0.0, 2.0],
            projected_y: vec![0.0, 0.0],
            extent: ProjectedExtent {
                x_min: 0.0,
                x_max: 2.0,
                y_min: 0.0,
                y_max: 2.0,
            },
            lines: vec![ProjectedLineOverlay {
                points: vec![(0.0, 1.0), (2.0, 1.0)],
                color: Color::BLACK,
                width: 1,
                role: crate::presentation::LineworkRole::Generic,
            }],
            polygons: vec![ProjectedPolygonFill {
                rings: vec![vec![(1.0, 0.0), (2.0, 1.0)]],
                color: Color::WHITE,
                role: crate::presentation::PolygonRole::Generic,
            }],
            inverse_raster_projection: None,
            labels: Vec::new(),
        }
        .rotated_degrees(90.0);

        assert!((projected.projected_x[0] - 2.0).abs() < 1.0e-9);
        assert!((projected.projected_y[0] - 0.0).abs() < 1.0e-9);
        assert!((projected.projected_x[1] - 2.0).abs() < 1.0e-9);
        assert!((projected.projected_y[1] - 2.0).abs() < 1.0e-9);
        assert!((projected.lines[0].points[0].0 - 1.0).abs() < 1.0e-9);
        assert!((projected.lines[0].points[1].0 - 1.0).abs() < 1.0e-9);
        assert!((projected.extent.x_min - 0.0).abs() < 1.0e-9);
        assert!((projected.extent.x_max - 2.0).abs() < 1.0e-9);
        assert!((projected.extent.y_min - 0.0).abs() < 1.0e-9);
        assert!((projected.extent.y_max - 2.0).abs() < 1.0e-9);
    }

    #[test]
    fn broad_and_global_graticules_are_opt_in() {
        assert!(!DEFAULT_BASEMAP_GRATICULE);
        assert!(!parse_basemap_graticule_flag(""));
        assert!(!parse_basemap_graticule_flag("false"));
        assert!(parse_basemap_graticule_flag("true"));
        assert!(parse_basemap_graticule_flag("on"));
        assert!(!subtle_graticule_enabled(BasemapDetail::Regional));
    }

    /// A 14 km les-batch plane, 117 x 117 cells of 120 m: the grid's
    /// coordinates are km north (lat slot) and km east (lon slot).
    fn les_plane() -> (Vec<f32>, Vec<f32>) {
        let n = 117usize;
        let mut north = Vec::with_capacity(n * n);
        let mut east = Vec::with_capacity(n * n);
        for j in 0..n {
            for i in 0..n {
                north.push(((j as f64 + 0.5) * 0.12) as f32);
                east.push(((i as f64 + 0.5) * 0.12) as f32);
            }
        }
        (north, east)
    }

    fn plane_options() -> ProjectedMapBuildOptions {
        // What a lane asks for a map with a basemap: the plane must still
        // come back with no coastline, border or lake.
        ProjectedMapBuildOptions::from_bounds((-90.0, -80.0, 30.0, 40.0), 1.0).with_projection(
            ProjectionSpec::Cartesian {
                dx_m: 120.0,
                dy_m: 120.0,
            },
        )
    }

    /// THE BREAKAGE THIS HOLDS (gpuwm 3.0.11, 4 Dec 2026): a les-batch
    /// history could not be drawn at all; drawn on the earth it would be
    /// a map faked from no coordinates.
    #[test]
    fn a_cartesian_plane_draws_on_kilometre_axes_with_no_basemap() {
        let (north, east) = les_plane();
        let map = build_projected_map_with_options(&north, &east, &plane_options())
            .expect("the plane builds");

        // Identity projection, km to metres: mass point (i, j) at
        // ((i + 1/2) DX, (j + 1/2) DY), and the frame is the grid itself,
        // whatever geographic bounds the lane asked for.
        assert!((map.projected_x[0] - 60.0).abs() < 1e-3, "{}", map.projected_x[0]);
        assert!((map.projected_y[0] - 60.0).abs() < 1e-3, "{}", map.projected_y[0]);
        assert!((map.projected_x[116] - 13_980.0).abs() < 1e-2);
        // The grid arrives in f32 kilometres: the frame holds the outermost
        // mass points to within a centimetre.
        assert!(map.extent.x_min <= 60.01 && map.extent.x_max >= 13_979.99, "{:?}", map.extent);
        assert!(map.extent.y_min <= 60.01 && map.extent.y_max >= 13_979.99, "{:?}", map.extent);
        assert!(map.extent.x_max - map.extent.x_min < 15_000.0, "{:?}", map.extent);
        assert!(map.inverse_raster_projection.is_none());

        // No geography: only the plane's own grid lines.
        assert!(map.polygons.is_empty(), "a plane has no land or lakes");
        assert!(!map.lines.is_empty(), "kilometre grid lines are drawn");
        assert!(map
            .lines
            .iter()
            .all(|line| line.role == crate::presentation::LineworkRole::Generic));

        let texts: Vec<&str> = map.labels.iter().filter_map(|l| l.label.as_deref()).collect();
        assert!(texts.contains(&"x (km)") && texts.contains(&"y (km)"), "{texts:?}");
        // 14 km on about six ticks: a 2.5 km step, printed as it is.
        for value in ["2.5", "5", "7.5", "10", "12.5"] {
            assert!(texts.contains(&value), "missing axis value {value}: {texts:?}");
        }
        assert!(!texts.contains(&"8"), "2.5 km steps must not round: {texts:?}");

        // Every anchor sits inside the outermost cells, not on them: a
        // panel's coverage mask drops a label anchored on the data edge.
        for label in &map.labels {
            for value in [label.x, label.y] {
                assert!(value > 60.0 + 100.0 && value < 13_980.0 - 100.0, "{label:?}");
            }
        }
    }

    #[test]
    fn a_cartesian_plane_refuses_places_given_in_degrees() {
        let (north, east) = les_plane();
        let error = project_geographic_points_with_options(
            &north,
            &east,
            &plane_options(),
            &[(37.7, -84.1)],
        )
        .expect_err("a plane has no latitude/longitude to place a city on");
        assert!(error.to_string().contains("Cartesian"), "{error}");
    }

    #[test]
    fn cartesian_axis_values_print_with_the_steps_own_decimals() {
        assert_eq!(cartesian_axis_step_km(14.04), 2.5);
        assert_eq!(cartesian_axis_text(7.5, 2.5), "7.5");
        assert_eq!(cartesian_axis_text(10.0, 2.5), "10");
        assert_eq!(cartesian_axis_text(0.25, 0.25), "0.25");
        assert_eq!(cartesian_axis_text(40.0, 20.0), "40");
        assert_eq!(cartesian_axis_text(-0.0, 1.0), "0");
    }

    #[test]
    fn projected_map_split_preserves_domain_and_basemap_layers() {
        let projected = ProjectedMap {
            projected_x: vec![0.0, 1.0],
            projected_y: vec![0.0, 1.0],
            extent: ProjectedExtent {
                x_min: 0.0,
                x_max: 1.0,
                y_min: 0.0,
                y_max: 1.0,
            },
            lines: vec![ProjectedLineOverlay {
                points: vec![(0.0, 0.0), (1.0, 1.0)],
                color: Color::BLACK,
                width: 2,
                role: crate::presentation::LineworkRole::Generic,
            }],
            polygons: vec![ProjectedPolygonFill {
                rings: vec![vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]],
                color: Color::WHITE,
                role: crate::presentation::PolygonRole::Generic,
            }],
            inverse_raster_projection: None,
            labels: Vec::new(),
        };

        let (domain, basemap) = projected.split();
        assert_eq!(domain.x, vec![0.0, 1.0]);
        assert_eq!(basemap.lines.len(), 1);
        assert_eq!(basemap.polygons.len(), 1);
    }
}
