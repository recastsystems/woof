//! Map overlays and panel annotations, given in DEGREES and read from JSON.
//!
//! `rustwx-render` has carried every primitive these describe since before
//! this crate existed -- [`ProjectedLineOverlay`], [`ProjectedPointOverlay`],
//! [`ProjectedPlaceLabel`], the three subtitle slots -- and all of them take
//! PROJECTED coordinates, which is why nothing outside the renderer could
//! reach them.  Four separate matplotlib modules in this repository
//! hand-rolled the same four overlays (radar sites and range rings, SPC
//! storm reports, a domain-boundary box, tile seams) precisely because a
//! place known in degrees had nowhere to go.
//!
//! This module is that seam: one JSON file, coordinates in `(lat, lon)`
//! degrees, projected with [`project_points_with_projection`] -- the same
//! option build the fill underneath is projected with, so a marker cannot
//! land in a different frame than the data it annotates.
//!
//! ## Schema (all fields optional)
//!
//! The user-facing description, with a worked example, is
//! `docs/public/RENDER-OVERLAYS.md`; this is the same thing in brief.
//!
//! ```json
//! {
//!   "lines":  [{"points": [[38.0,-98.0],[39.0,-97.0]], "color": "#ff0000",
//!               "width": 2, "closed": false}],
//!   "points": [{"lat": 35.33, "lon": -97.28, "color": "#111111",
//!               "radius_px": 7, "width_px": 2, "shape": "triangle",
//!               "fill": "#ff0000"}],
//!   "labels": [{"lat": 35.33, "lon": -97.28, "text": "KTLX", "size": 2.0,
//!               "color": "#000000", "halo": "#ffffff", "bold": true,
//!               "placement": "above_right", "dot": true}],
//!   "rings":  [{"lat": 35.33, "lon": -97.28, "radii_km": [50,100,150],
//!               "color": "#444444", "width": 1}],
//!   "tables": [{"csv": "reports.csv", "lat_column": "Lat", "lon_column": "Lon",
//!               "label_column": "Location",
//!               "marker": {"shape": "triangle", "fill": "#ff0000"},
//!               "label": {"size": 1.5}}]
//! }
//! ```
//!
//! `shape` is one of `circle`, `plus` (the default), `cross`, `triangle`,
//! `triangle_down`, `square`, `diamond` or `star`; any other name is refused.
//! `fill` fills a closed shape.  A label's `size` multiplies its text size
//! (1 is today's size; 0.25 to 8); `dot: false` drops the small dot under it;
//! `placement` is `center`, `left`, `right`, `above`, `below`, `above_left`,
//! `above_right` (the default), `below_left` or `below_right`.
//!
//! `tables` reads points and labels from CSV files (path relative to the
//! overlay file): one marker per row from `marker` (a `points` entry without
//! `lat`/`lon`), and one label per row from `label` (a `labels` entry without
//! `lat`/`lon`/`text`) when `label_column` names the text.  The first row is
//! the header; a later row holding both coordinate column names starts a new
//! section (the combined storm-report file); quoted fields may hold commas.
//! The coordinate columns default to `lat`/`latitude` and `lon`/`longitude`
//! in any case.  A row whose coordinates do not read as numbers is skipped.
//!
//! `rings` is a convenience that expands to closed `lines`: a great-circle
//! circle of the given radius about a centre, which is the range ring both
//! DA render modules draw and the one construction a caller cannot express
//! as a literal point list without re-deriving the geodesy.

use std::path::Path;

use crate::direct::project_points_with_projection;
use rustwx_render::{
    Color, ColorScale, ColormapBuildOptions, MapRenderRequest, ProjectedLabelPlacement,
    ProjectedLineOverlay, ProjectedMarkerShape, ProjectedPlaceLabel, ProjectedPointOverlay,
    StaticPlotStyle, build_colormap,
};
use serde::{Deserialize, Serialize};

/// Mean Earth radius, metres.  The ring geodesy is a spherical
/// small-circle walk: at the 50-500 km radii an operator draws, the
/// spherical/ellipsoidal difference is well under a pixel at any sane
/// canvas size, and stating the sphere is accurate where quietly using one
/// under an ellipsoidal name would not be.
const EARTH_RADIUS_M: f64 = 6_371_000.0;

fn default_line_width() -> u32 {
    2
}

fn default_marker_radius() -> u32 {
    6
}

fn default_marker_width() -> u32 {
    2
}

fn default_ring_segments() -> usize {
    180
}

fn default_color() -> String {
    "#101418".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineSpec {
    /// `(lat, lon)` degree pairs, in draw order.
    pub points: Vec<(f64, f64)>,
    #[serde(default = "default_color")]
    pub color: String,
    #[serde(default = "default_line_width")]
    pub width: u32,
    /// Repeat the first point at the end (a boundary box, a tile outline).
    #[serde(default)]
    pub closed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointSpec {
    pub lat: f64,
    pub lon: f64,
    #[serde(default = "default_color")]
    pub color: String,
    #[serde(default = "default_marker_radius")]
    pub radius_px: u32,
    #[serde(default = "default_marker_width")]
    pub width_px: u32,
    /// `circle`, `plus` (the default), `cross`, `triangle`, `triangle_down`,
    /// `square`, `diamond` or `star`.
    #[serde(default)]
    pub shape: String,
    /// `#rrggbb` inside a closed shape; absent, the outline only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<String>,
}

impl Default for PointSpec {
    fn default() -> Self {
        Self {
            lat: 0.0,
            lon: 0.0,
            color: default_color(),
            radius_px: default_marker_radius(),
            width_px: default_marker_width(),
            shape: String::new(),
            fill: None,
        }
    }
}

/// A measured or scored scalar in the map's display units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValuePointSpec {
    pub lat: f64,
    pub lon: f64,
    pub value: f64,
}

/// Scalar dots using the field palette, or an explicitly supplied error palette.
/// Product selection is metadata, so the same overlay file can accompany a batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValuePointLayer {
    #[serde(default)]
    pub products: Vec<String>,
    pub units: String,
    pub points: Vec<ValuePointSpec>,
    #[serde(default)]
    pub scale: Option<ColorScale>,
    #[serde(default = "default_marker_radius")]
    pub radius_px: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelSpec {
    pub lat: f64,
    pub lon: f64,
    pub text: String,
    /// Text size as a multiple of the default (0.25 to 8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    /// The outline drawn round the text so it reads over any colour.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halo: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bold: bool,
    /// Where the text sits from its point (`above_right` when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<String>,
    /// The small dot drawn at the point; absent or true draws it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dot: Option<bool>,
}

impl Default for LabelSpec {
    fn default() -> Self {
        Self {
            lat: 0.0,
            lon: 0.0,
            text: String::new(),
            size: None,
            color: None,
            halo: None,
            bold: false,
            placement: None,
            dot: None,
        }
    }
}

/// Points and labels read from a CSV file (see the module documentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableSpec {
    /// The CSV file, relative to the overlay file.
    pub csv: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lat_column: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lon_column: Option<String>,
    /// The column a label's text comes from; absent, no labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_column: Option<String>,
    /// A `points` entry without `lat`/`lon`: every row's marker.  Absent, a
    /// row draws a marker only when no label column is named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker: Option<serde_json::Value>,
    /// A `labels` entry without `lat`/`lon`/`text`: every row's label style.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingSpec {
    pub lat: f64,
    pub lon: f64,
    /// Radii in kilometres, one closed ring each.
    pub radii_km: Vec<f64>,
    #[serde(default = "default_color")]
    pub color: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default = "default_ring_segments")]
    pub segments: usize,
}

/// Everything one `--overlays FILE.json` can add to a panel.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MapOverlays {
    #[serde(default)]
    pub lines: Vec<LineSpec>,
    #[serde(default)]
    pub points: Vec<PointSpec>,
    #[serde(default)]
    pub labels: Vec<LabelSpec>,
    #[serde(default)]
    pub rings: Vec<RingSpec>,
    #[serde(default)]
    pub value_layers: Vec<ValuePointLayer>,
    /// CSV files of points and labels, expanded into `points` and `labels`
    /// by [`MapOverlays::load`] (or [`MapOverlays::expand_tables`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<TableSpec>,
}

/// Every field of a CSV line; a quoted field may hold commas and `""`.
fn csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.trim_end_matches(['\r', '\n']).chars().peekable();
    while let Some(ch) = chars.next() {
        match (ch, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', true) => quoted = false,
            ('"', false) if field.trim().is_empty() => {
                field.clear();
                quoted = true;
            }
            (',', false) => fields.push(std::mem::take(&mut field).trim().to_string()),
            (other, _) => field.push(other),
        }
    }
    fields.push(field.trim().to_string());
    fields
}

fn find_column(header: &[String], wanted: Option<&str>, defaults: &[&str]) -> Option<usize> {
    let matches = |name: &str, column: &String| column.eq_ignore_ascii_case(name.trim());
    match wanted {
        Some(name) => header.iter().position(|column| matches(name, column)),
        None => defaults
            .iter()
            .find_map(|name| header.iter().position(|column| matches(name, column))),
    }
}

/// One table's rows as points and labels.
fn read_table(table: &TableSpec, base: Option<&Path>) -> Result<(Vec<PointSpec>, Vec<LabelSpec>), String> {
    let path = Path::new(&table.csv);
    let path = match (path.is_absolute(), base) {
        (false, Some(base)) => base.join(path),
        _ => path.to_path_buf(),
    };
    let text = std::fs::read_to_string(&path)
        .map_err(|err| format!("overlay table {}: {err}", path.display()))?;
    let template = |value: &Option<serde_json::Value>, what: &str| -> Result<serde_json::Map<String, serde_json::Value>, String> {
        match value {
            None => Ok(serde_json::Map::new()),
            Some(serde_json::Value::Object(map)) => Ok(map.clone()),
            Some(_) => Err(format!("overlay table {}: {what} must be an object", table.csv)),
        }
    };
    let marker = template(&table.marker, "marker")?;
    let label_style = template(&table.label, "label")?;
    let draw_markers = table.marker.is_some() || table.label_column.is_none();
    let mut points = Vec::new();
    let mut labels = Vec::new();
    let mut columns: Option<(usize, usize, Option<usize>)> = None;
    let mut skipped = 0usize;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let fields = csv_fields(line);
        let lat_header = find_column(&fields, table.lat_column.as_deref(), &["lat", "latitude"]);
        let lon_header = find_column(&fields, table.lon_column.as_deref(), &["lon", "longitude"]);
        if let (Some(lat), Some(lon)) = (lat_header, lon_header) {
            let label = match &table.label_column {
                Some(name) => Some(find_column(&fields, Some(name), &[]).ok_or_else(|| {
                    format!("overlay table {}: no column {name:?} in its header {fields:?}", table.csv)
                })?),
                None => None,
            };
            columns = Some((lat, lon, label));
            continue;
        }
        let Some((lat_index, lon_index, label_index)) = columns else {
            return Err(format!(
                "overlay table {}: the first row must be a header naming the latitude and longitude \
                 columns (lat_column/lon_column, or lat/latitude and lon/longitude)",
                table.csv
            ));
        };
        let number = |index: usize| fields.get(index).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite());
        let (Some(lat), Some(lon)) = (number(lat_index), number(lon_index)) else {
            skipped += 1;
            continue;
        };
        if !(-90.0..=90.0).contains(&lat) || !(-360.0..=360.0).contains(&lon) {
            skipped += 1;
            continue;
        }
        if draw_markers {
            let mut entry = marker.clone();
            entry.insert("lat".into(), lat.into());
            entry.insert("lon".into(), lon.into());
            let point: PointSpec = serde_json::from_value(serde_json::Value::Object(entry))
                .map_err(|err| format!("overlay table {}: marker: {err}", table.csv))?;
            points.push(point);
        }
        if let Some(index) = label_index {
            let text = fields.get(index).cloned().unwrap_or_default();
            if !text.is_empty() {
                let mut entry = label_style.clone();
                entry.insert("lat".into(), lat.into());
                entry.insert("lon".into(), lon.into());
                entry.insert("text".into(), text.into());
                let label: LabelSpec = serde_json::from_value(serde_json::Value::Object(entry))
                    .map_err(|err| format!("overlay table {}: label: {err}", table.csv))?;
                labels.push(label);
            }
        }
    }
    if columns.is_none() {
        return Err(format!("overlay table {}: no header row naming the coordinate columns", table.csv));
    }
    if points.is_empty() && labels.is_empty() && skipped > 0 {
        return Err(format!(
            "overlay table {}: none of its {skipped} rows has readable coordinates",
            table.csv
        ));
    }
    Ok((points, labels))
}

fn parse_placement(value: &str) -> Result<ProjectedLabelPlacement, String> {
    Ok(match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "center" | "centre" => ProjectedLabelPlacement::Center,
        "left" => ProjectedLabelPlacement::Left,
        "right" => ProjectedLabelPlacement::Right,
        "above" => ProjectedLabelPlacement::Above,
        "below" => ProjectedLabelPlacement::Below,
        "above_left" => ProjectedLabelPlacement::AboveLeft,
        "above_right" => ProjectedLabelPlacement::AboveRight,
        "below_left" => ProjectedLabelPlacement::BelowLeft,
        "below_right" => ProjectedLabelPlacement::BelowRight,
        other => {
            return Err(format!(
                "label placement {other:?} is not one of center, left, right, above, below, \
                 above_left, above_right, below_left, below_right"
            ))
        }
    })
}

/// A label's place on the map with its user style applied.
fn styled_label(label: &LabelSpec, x: f64, y: f64) -> Result<ProjectedPlaceLabel, String> {
    let mut place = ProjectedPlaceLabel::new(x, y);
    place.label = Some(label.text.clone());
    if let Some(size) = label.size {
        if !(size.is_finite() && (0.25..=8.0).contains(&size)) {
            return Err(format!("label {:?}: size {size} is not within 0.25-8", label.text));
        }
        place.style.label_size_permille = (size * 1000.0).round() as u16;
    }
    if let Some(color) = &label.color {
        place.style.label_color = parse_color_strict(color).map_err(|err| format!("label {:?}: {err}", label.text))?;
    }
    if let Some(halo) = &label.halo {
        place.style.label_halo = parse_color_strict(halo).map_err(|err| format!("label {:?}: {err}", label.text))?;
    }
    if label.bold {
        place.style.label_bold = true;
    }
    if let Some(placement) = &label.placement {
        place.style.label_placement = parse_placement(placement)?;
        // The default offset leans up and right; a label set elsewhere
        // keeps the same gap from its point on that side.
        let gap = place.style.label_offset_x_px.abs();
        let (dx, dy) = match place.style.label_placement {
            ProjectedLabelPlacement::Center => (0, 0),
            ProjectedLabelPlacement::Left => (-gap, 0),
            ProjectedLabelPlacement::Right => (gap, 0),
            ProjectedLabelPlacement::Above => (0, -gap),
            ProjectedLabelPlacement::Below => (0, gap),
            ProjectedLabelPlacement::AboveLeft => (-gap, place.style.label_offset_y_px),
            ProjectedLabelPlacement::AboveRight => (gap, place.style.label_offset_y_px),
            ProjectedLabelPlacement::BelowLeft => (-gap, -place.style.label_offset_y_px),
            ProjectedLabelPlacement::BelowRight => (gap, -place.style.label_offset_y_px),
        };
        place.style.label_offset_x_px = dx;
        place.style.label_offset_y_px = dy;
    }
    if label.dot == Some(false) {
        place.style.marker_radius_px = 0;
    }
    Ok(place)
}

/// Everything one `--annotate FILE.json` can say on a panel.
///
/// Three slots, because three is what the renderer has.  A multi-paragraph
/// accuracy footer (the `IC_FOOTER` block in `tilestream/bigdomain_render.py`)
/// does NOT fit in them and is not silently truncated into them; there is
/// no footer band in `MapRenderRequest` to squeeze one into.
///
/// **`subtitle_center` overlaps if it is long.**  The renderer centres the
/// middle slot on the PANEL, not in the gap between the other two, so a
/// centre string wide enough to reach them is drawn over them.  It is
/// offered because a short badge (`PAST LAST OBS`, `VERIFIED`) belongs
/// exactly there; anything sentence-length belongs in `subtitle_left`,
/// which owns the row's width budget and has its own ellipsis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PanelAnnotations {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub title_suffix: Option<String>,
    #[serde(default)]
    pub subtitle_left: Option<String>,
    #[serde(default)]
    pub subtitle_center: Option<String>,
    #[serde(default)]
    pub subtitle_right: Option<String>,
    /// A note added to ONE product's title, keyed by its recipe slug
    /// (`composite_reflectivity`), before any `title_suffix`.  `rw_wrfbatch`
    /// fills it from what its frames say about a field (`GPUWM_REFC_NOTE`:
    /// a coarse hex row's REFC includes the cumulus scheme's reflectivity);
    /// empty for every other caller, so their titles are unchanged.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub title_notes: std::collections::BTreeMap<String, String>,
    /// The headline's grid parenthetical (`(d01 2 km)`) for a local wrfout render: a label replaces the one read off the
    /// file, an empty string drops it.  `rw_wrfbatch` reads it once for the whole call (every lane's title takes the same
    /// provenance); absent, the file's own label stands and the render is byte-unchanged.  A caller whose own header row
    /// names the grid and the time (the live ensemble product: "Cycle 03:15Z · Member 5 · +15 min") has no use for the
    /// internal domain id in the title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_label: Option<String>,
}

impl MapOverlays {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|err| format!("read overlays {}: {err}", path.display()))?;
        let mut overlays: Self = serde_json::from_slice(&bytes)
            .map_err(|err| format!("parse overlays {}: {err}", path.display()))?;
        overlays
            .expand_tables(path.parent())
            .and_then(|()| overlays.check())
            .map_err(|err| format!("overlays {}: {err}", path.display()))?;
        Ok(overlays)
    }

    /// Read every `tables` CSV into `points` and `labels` (paths relative to
    /// `base`), leaving `tables` empty.
    pub fn expand_tables(&mut self, base: Option<&Path>) -> Result<(), String> {
        for table in std::mem::take(&mut self.tables) {
            let (points, labels) = read_table(&table, base)?;
            self.points.extend(points);
            self.labels.extend(labels);
        }
        Ok(())
    }

    /// Refuse what would otherwise draw something other than what was
    /// written: an unknown marker shape or label placement, a bad colour on
    /// the new style keys, a label size out of range.
    pub fn check(&self) -> Result<(), String> {
        for point in &self.points {
            parse_shape(&point.shape)?;
            if let Some(fill) = &point.fill {
                parse_color_strict(fill).map_err(|err| format!("point fill: {err}"))?;
            }
        }
        for label in &self.labels {
            styled_label(label, 0.0, 0.0)?;
        }
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
            && self.points.is_empty()
            && self.labels.is_empty()
            && self.rings.is_empty()
            && self.value_layers.is_empty()
            && self.tables.is_empty()
    }

    /// Every `(lat, lon)` this overlay set needs projected, in the order
    /// [`Self::apply`] consumes them.  One projection call for the whole
    /// file: the projector build reads the mesh, and doing it per feature
    /// would be O(features) passes over the grid.
    fn geographic_points(&self) -> Vec<(f64, f64)> {
        let mut points = Vec::new();
        for line in &self.lines {
            points.extend(line.points.iter().copied());
        }
        for point in &self.points {
            points.push((point.lat, point.lon));
        }
        for label in &self.labels {
            points.push((label.lat, label.lon));
        }
        for ring in &self.rings {
            for radius_km in &ring.radii_km {
                points.extend(ring_points(ring.lat, ring.lon, *radius_km, ring.segments));
            }
        }
        for layer in &self.value_layers {
            points.extend(layer.points.iter().map(|point| (point.lat, point.lon)));
        }
        points
    }

    /// Project and attach.  `bounds`/`target_ratio` must be exactly the
    /// values the panel's own [`build_projected_map_with_projection`] call
    /// used, or the overlay lands in a different frame than the fill.
    pub fn apply(
        &self,
        request: &mut MapRenderRequest,
        lat_deg: &[f32],
        lon_deg: &[f32],
        projection: Option<&rustwx_core::GridProjection>,
        bounds: (f64, f64, f64, f64),
        target_ratio: f64,
    ) -> Result<(), String> {
        if self.is_empty() {
            return Ok(());
        }
        let geographic = self.geographic_points();
        let projected = if let Some(resolved)=request.resolved_projection {
            geographic.iter().map(|(lat,lon)|resolved.project(*lat,*lon)).collect()
        } else {
            project_points_with_projection(lat_deg,lon_deg,projection,bounds,target_ratio,&geographic)
                .map_err(|err|format!("project overlay points: {err}"))?
        };
        let mut cursor = 0usize;
        let mut take = |count: usize| {
            let slice = projected[cursor..cursor + count].to_vec();
            cursor += count;
            slice
        };

        for line in &self.lines {
            let mut points = take(line.points.len());
            if line.closed && points.len() > 2 {
                points.push(points[0]);
            }
            request.projected_lines.push(ProjectedLineOverlay {
                points,
                color: parse_color(&line.color),
                width: line.width.max(1),
                role: Default::default(),
            });
        }
        for point in &self.points {
            let xy = take(1)[0];
            request.projected_points.push(ProjectedPointOverlay {
                x: xy.0,
                y: xy.1,
                color: parse_color(&point.color),
                radius_px: point.radius_px.max(1),
                width_px: point.width_px.max(1),
                shape: parse_shape(&point.shape)?,
                fill: match &point.fill {
                    Some(fill) => Some(parse_color_strict(fill).map_err(|err| format!("point fill: {err}"))?),
                    None => None,
                },
            });
        }
        for label in &self.labels {
            let xy = take(1)[0];
            request.projected_place_labels.push(styled_label(label, xy.0, xy.1)?);
        }
        for ring in &self.rings {
            for _radius_km in &ring.radii_km {
                let mut points = take(ring.segments.max(8));
                if let Some(first) = points.first().copied() {
                    points.push(first);
                }
                request.projected_lines.push(ProjectedLineOverlay {
                    points,
                    color: parse_color(&ring.color),
                    width: ring.width.max(1),
                    role: Default::default(),
                });
            }
        }
        for layer in &self.value_layers {
            let points = take(layer.points.len());
            if !layer.products.is_empty()
                && !layer.products.iter().any(|product| {
                    request.field.product.as_named() == Some(product.as_str())
                })
            {
                continue;
            }
            // Dots that borrow the map's palette must be in the map's units,
            // or a value is read off a bar it was never on.  A layer that
            // carries its own ladder (observation-minus-background dots
            // over a shaded field) is read on that ladder, not the map's.
            if layer.scale.is_none() && layer.units != request.field.units {
                return Err(format!(
                    "scalar overlay units {:?} differ from map units {:?}",
                    layer.units, request.field.units
                ));
            }
            let cmap = build_colormap(
                layer.scale.as_ref().unwrap_or(&request.scale),
                ColormapBuildOptions {
                    render_density: StaticPlotStyle::from_env().render_density(request.render_density),
                    legend: request.legend,
                },
            );
            for (point, xy) in layer.points.iter().zip(points) {
                if !point.value.is_finite() || !xy.0.is_finite() || !xy.1.is_finite() {
                    continue;
                }
                let mut dot = ProjectedPlaceLabel::new(xy.0, xy.1);
                dot.style.marker_radius_px = layer.radius_px.max(1);
                dot.style.marker_fill = cmap.map(point.value).into();
                dot.style.marker_outline = Color::rgba(20, 24, 28, 255);
                dot.style.marker_outline_width = 1;
                request.projected_place_labels.push(dot);
            }
        }
        Ok(())
    }
}

impl PanelAnnotations {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|err| format!("read annotations {}: {err}", path.display()))?;
        serde_json::from_slice(&bytes)
            .map_err(|err| format!("parse annotations {}: {err}", path.display()))
    }

    pub fn apply(&self, request: &mut MapRenderRequest) {
        if let Some(title) = &self.title {
            request.title = Some(title.clone());
            // The caller's own name for the map also names its difference.
            request.fill_title = None;
        }
        if let Some(suffix) = &self.title_suffix {
            request.title = Some(match request.title.take() {
                Some(existing) => format!("{} {}", existing.trim_end(), suffix.trim_start()),
                None => suffix.clone(),
            });
        }
        if let Some(text) = &self.subtitle_left {
            request.subtitle_left = Some(text.clone());
        }
        if let Some(text) = &self.subtitle_center {
            request.subtitle_center = Some(text.clone());
        }
        if let Some(text) = &self.subtitle_right {
            request.subtitle_right = Some(text.clone());
        }
    }
}

/// Points on a spherical small circle of `radius_km` about `(lat, lon)`.
///
/// `segments` samples, evenly spaced in bearing, first point due north.
/// Returned open; the caller closes it.
fn ring_points(lat_deg: f64, lon_deg: f64, radius_km: f64, segments: usize) -> Vec<(f64, f64)> {
    let segments = segments.max(8);
    let angular = (radius_km * 1_000.0) / EARTH_RADIUS_M;
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let (sin_lat, cos_lat) = (lat.sin(), lat.cos());
    let (sin_ang, cos_ang) = (angular.sin(), angular.cos());
    (0..segments)
        .map(|step| {
            let bearing = std::f64::consts::TAU * step as f64 / segments as f64;
            let sin_point = sin_lat * cos_ang + cos_lat * sin_ang * bearing.cos();
            let point_lat = sin_point.clamp(-1.0, 1.0).asin();
            let point_lon = lon
                + (bearing.sin() * sin_ang * cos_lat)
                    .atan2(cos_ang - sin_lat * sin_point);
            (point_lat.to_degrees(), normalize_longitude(point_lon.to_degrees()))
        })
        .collect()
}

fn normalize_longitude(mut lon_deg: f64) -> f64 {
    while lon_deg > 180.0 {
        lon_deg -= 360.0;
    }
    while lon_deg <= -180.0 {
        lon_deg += 360.0;
    }
    lon_deg
}

/// `#rrggbb`, `#rrggbbaa`, or the documented fallback.
///
/// A malformed colour is opaque black rather than a refusal: the overlay
/// file is hand-written, and losing a whole render over one typo'd swatch
/// is a worse trade than one wrong-coloured line the reader can see.
pub fn parse_color(value: &str) -> Color {
    let text = value.trim().trim_start_matches('#');
    let byte = |index: usize| u8::from_str_radix(&text[index..index + 2], 16).ok();
    match text.len() {
        6 => match (byte(0), byte(2), byte(4)) {
            (Some(r), Some(g), Some(b)) => Color::rgba(r, g, b, 255),
            _ => Color::BLACK,
        },
        8 => match (byte(0), byte(2), byte(4), byte(6)) {
            (Some(r), Some(g), Some(b), Some(a)) => Color::rgba(r, g, b, a),
            _ => Color::BLACK,
        },
        _ => Color::BLACK,
    }
}

/// A colour on a key this module added: a typo is refused, because unlike the
/// older keys nothing depends on it drawing black.
fn parse_color_strict(value: &str) -> Result<Color, String> {
    let text = value.trim().trim_start_matches('#');
    if matches!(text.len(), 6 | 8) && text.chars().all(|c| c.is_ascii_hexdigit()) {
        Ok(parse_color(value))
    } else {
        Err(format!("{value:?} is not a #rrggbb or #rrggbbaa colour"))
    }
}

/// An empty shape is the documented default, `plus`; an unknown name is
/// refused (it used to draw a plus without a word).
fn parse_shape(value: &str) -> Result<ProjectedMarkerShape, String> {
    if value.trim().is_empty() {
        return Ok(ProjectedMarkerShape::Plus);
    }
    ProjectedMarkerShape::from_name(value).ok_or_else(|| {
        format!(
            "marker shape {value:?} is not one of {}",
            ProjectedMarkerShape::NAMES.join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ring_is_the_requested_distance_from_its_centre() {
        let points = ring_points(35.333, -97.278, 100.0, 72);
        assert_eq!(points.len(), 72);
        for (lat, lon) in points {
            let distance_km = haversine_km(35.333, -97.278, lat, lon);
            assert!(
                (distance_km - 100.0).abs() < 0.5,
                "ring point at {distance_km} km, not 100"
            );
        }
    }

    #[test]
    fn a_ring_is_closed_by_construction_and_starts_due_north() {
        let points = ring_points(40.0, -100.0, 50.0, 36);
        assert!(points[0].0 > 40.0, "first point is north of the centre");
        assert!((points[0].1 - -100.0).abs() < 1.0e-9, "and on its meridian");
    }

    #[test]
    fn colours_parse_both_lengths_and_a_typo_is_visible_not_fatal() {
        assert_eq!(parse_color("#ff8000"), Color::rgba(255, 128, 0, 255));
        assert_eq!(parse_color("ff800080"), Color::rgba(255, 128, 0, 128));
        assert_eq!(parse_color("#nonsense"), Color::BLACK);
        assert_eq!(parse_color(""), Color::BLACK);
    }

    #[test]
    fn the_schema_reads_a_hand_written_file() {
        let json = r##"{
            "lines": [{"points": [[38.0,-98.0],[39.0,-97.0]], "color": "#ff0000"}],
            "points": [{"lat": 35.3, "lon": -97.3, "shape": "circle"}],
            "labels": [{"lat": 35.3, "lon": -97.3, "text": "KTLX"}],
            "rings": [{"lat": 35.3, "lon": -97.3, "radii_km": [50, 100]}]
        }"##;
        let overlays: MapOverlays = serde_json::from_str(json).unwrap();
        assert_eq!(overlays.lines[0].width, 2, "the documented default");
        assert!(!overlays.lines[0].closed);
        assert_eq!(overlays.points[0].radius_px, 6);
        assert_eq!(overlays.rings[0].segments, 180);
        // One projection call must cover every feature, so the count has
        // to match what `apply` consumes.
        assert_eq!(overlays.geographic_points().len(), 2 + 1 + 1 + 360);
    }

    #[test]
    fn an_empty_overlay_file_is_a_no_op_rather_than_an_error() {
        let overlays: MapOverlays = serde_json::from_str("{}").unwrap();
        assert!(overlays.is_empty());
    }

    #[test]
    fn scalar_marks_use_the_field_colormap_and_product_selection() {
        use rustwx_core::{Field2D, GridShape, LatLonGrid, ProductKey};
        let lat = vec![34.0, 34.0, 35.0, 35.0];
        let lon = vec![-99.0, -98.0, -99.0, -98.0];
        let scale = ColorScale::Discrete(rustwx_render::DiscreteColorScale {
            levels: vec![0.0, 10.0, 20.0],
            colors: vec![Color::rgba(0, 0, 200, 255), Color::rgba(200, 0, 0, 255)],
            extend: rustwx_render::ExtendMode::Both,
            mask_below: None,
        });
        let field = Field2D::new(ProductKey::named("scalar"), "degC", LatLonGrid {
            shape: GridShape {nx: 2, ny: 2}, lat_deg: lat.clone().into(), lon_deg: lon.clone().into(),
        }, vec![15.0; 4]).unwrap();
        let mut request = MapRenderRequest::from_core_field(field, scale.clone());
        let marks = MapOverlays {
            value_layers: vec![ValuePointLayer {
                products: vec!["scalar".to_string()], units: "degC".to_string(),
                points: vec![ValuePointSpec {lat: 34.5, lon: -98.5, value: 15.0}],
                scale: None, radius_px: 5,
            }], ..MapOverlays::default()
        };
        marks.apply(&mut request, &lat, &lon, None, (-99.0,-98.0,34.0,35.0), 1.0).unwrap();
        let cmap = build_colormap(&scale, ColormapBuildOptions {
            render_density: StaticPlotStyle::from_env().render_density(request.render_density),
            legend: request.legend,
        });
        assert_eq!(request.projected_place_labels.len(), 1);
        assert_eq!(request.projected_place_labels[0].style.marker_fill, Color::from(cmap.map(15.0)));
        request.field.product = rustwx_render::ProductKey::named("other");
        request.projected_place_labels.clear();
        marks.apply(&mut request, &lat, &lon, None, (-99.0,-98.0,34.0,35.0), 1.0).unwrap();
        assert!(request.projected_place_labels.is_empty());
    }

    #[test]
    fn dots_on_their_own_ladder_may_carry_other_units_than_the_map() {
        use rustwx_core::{Field2D, GridShape, LatLonGrid, ProductKey};
        let lat = vec![34.0, 34.0, 35.0, 35.0];
        let lon = vec![-99.0, -98.0, -99.0, -98.0];
        let scale = |low: f64| ColorScale::Discrete(rustwx_render::DiscreteColorScale {
            levels: vec![low, 0.0, 10.0],
            colors: vec![Color::rgba(0, 0, 200, 255), Color::rgba(200, 0, 0, 255)],
            extend: rustwx_render::ExtendMode::Both,
            mask_below: None,
        });
        let field = Field2D::new(ProductKey::named("shaded"), "dBZ", LatLonGrid {
            shape: GridShape {nx: 2, ny: 2}, lat_deg: lat.clone().into(), lon_deg: lon.clone().into(),
        }, vec![30.0; 4]).unwrap();
        let mut request = MapRenderRequest::from_core_field(field, scale(-10.0));
        let layer = |own: Option<ColorScale>| MapOverlays {
            value_layers: vec![ValuePointLayer {
                products: Vec::new(), units: "K".to_string(),
                points: vec![ValuePointSpec {lat: 34.5, lon: -98.5, value: 2.0}],
                scale: own, radius_px: 4,
            }], ..MapOverlays::default()
        };
        // Borrowing the map's dBZ palette for kelvin is refused ...
        assert!(layer(None).apply(&mut request, &lat, &lon, None, (-99.0,-98.0,34.0,35.0), 1.0).is_err());
        // ... and a departure layer read on its own ladder is drawn.
        layer(Some(scale(-10.0))).apply(&mut request, &lat, &lon, None, (-99.0,-98.0,34.0,35.0), 1.0).unwrap();
        assert_eq!(request.projected_place_labels.len(), 1);
    }

    #[test]
    fn overlays_follow_the_published_native_frame_transform() {
        use rustwx_core::{Field2D,GridShape,LatLonGrid,ProductKey};
        let field=Field2D::new(ProductKey::named("probe"),"1",LatLonGrid {
            shape:GridShape {nx:1,ny:1},lat_deg:vec![32.6].into(),lon_deg:vec![-116.4].into()},vec![0.]).unwrap();
        let mut request=MapRenderRequest::from_core_field(field,rustwx_render::ColorScale::Discrete(
            rustwx_render::DiscreteColorScale {levels:vec![0.,1.],colors:vec![Color::BLACK],
                extend:rustwx_render::ExtendMode::Neither,mask_below:None}));
        request.resolved_projection=Some(rustwx_render::ResolvedProjection::Geographic {central_meridian_deg:-120.});
        let overlays=MapOverlays {labels:vec![LabelSpec {lat:32.6,lon:-116.4,text:"32.60°N".into(),..Default::default()}],..Default::default()};
        // The supplied bounds would select a different presentation anchor.
        // The actual PNG's transform is authoritative for all annotations.
        overlays.apply(&mut request,&[32.6],&[-116.4],None,(-117.,-116.,32.,33.),1.).unwrap();
        let label=&request.projected_place_labels[0];
        assert!((label.x-3.6).abs()<1e-10);assert!((label.y-32.6).abs()<1e-10);
    }

    #[test]
    fn annotations_replace_only_the_slots_they_name() {
        use rustwx_core::{Field2D, GridShape, LatLonGrid, ProductKey};

        let field = Field2D::new(
            ProductKey::named("probe"),
            "1".to_string(),
            LatLonGrid {
                shape: GridShape { nx: 1, ny: 1 },
                lat_deg: vec![0.0].into(),
                lon_deg: vec![0.0].into(),
            },
            vec![0.0f32],
        )
        .unwrap();
        let mut request = MapRenderRequest::from_core_field(
            field,
            rustwx_render::ColorScale::Discrete(rustwx_render::DiscreteColorScale {
                levels: vec![0.0, 1.0],
                colors: vec![rustwx_render::Color::BLACK],
                extend: rustwx_render::ExtendMode::Neither,
                mask_below: None,
            }),
        );
        request.title = Some("Composite Reflectivity".to_string());
        request.subtitle_right = Some("source: keep me".to_string());
        let annotations: PanelAnnotations =
            serde_json::from_str(r#"{"title_suffix": "EXPERIMENTAL", "subtitle_center": "note"}"#)
                .unwrap();
        annotations.apply(&mut request);
        assert_eq!(
            request.title.as_deref(),
            Some("Composite Reflectivity EXPERIMENTAL")
        );
        assert_eq!(request.subtitle_center.as_deref(), Some("note"));
        assert_eq!(request.subtitle_right.as_deref(), Some("source: keep me"));
        request.title = Some("Kuchera snowfall, window total (d02 750 m)".into());
        let annotations: PanelAnnotations = serde_json::from_str(
            r#"{"title_suffix": ", 24 h ending Mon 12 Oct 18Z"}"#,
        ).unwrap();
        annotations.apply(&mut request);
        assert_eq!(request.title.as_deref(), Some(
            "Kuchera snowfall, window total (d02 750 m) , 24 h ending Mon 12 Oct 18Z"
        ));
    }

    #[test]
    fn every_marker_shape_reads_and_an_unknown_one_is_refused() {
        for name in ProjectedMarkerShape::NAMES {
            assert!(parse_shape(name).is_ok(), "{name}");
        }
        assert_eq!(parse_shape("").unwrap(), ProjectedMarkerShape::Plus, "the documented default");
        assert_eq!(parse_shape("Triangle-Down").unwrap(), ProjectedMarkerShape::TriangleDown);
        let err = parse_shape("triangel").unwrap_err();
        assert!(err.contains("triangle"), "{err}");
        let file: MapOverlays = serde_json::from_str(r#"{"points":[{"lat":1,"lon":2,"shape":"hexagon"}]}"#).unwrap();
        assert!(file.check().unwrap_err().contains("hexagon"));
    }

    #[test]
    fn a_label_carries_its_size_colour_placement_and_dot() {
        let label: LabelSpec = serde_json::from_str(
            r##"{"lat":1,"lon":2,"text":"Lexington","size":2.5,"color":"#112233","bold":true,
                "placement":"below","dot":false}"##,
        )
        .unwrap();
        let place = styled_label(&label, 0.0, 0.0).unwrap();
        assert_eq!(place.style.label_size_permille, 2500);
        assert_eq!(place.style.label_color, Color::rgba(0x11, 0x22, 0x33, 255));
        assert!(place.style.label_bold);
        assert_eq!(place.style.label_placement, ProjectedLabelPlacement::Below);
        assert_eq!(place.style.marker_radius_px, 0);
        // A plain label is exactly what it always was.
        let plain = styled_label(&LabelSpec { text: "x".into(), ..Default::default() }, 0.0, 0.0).unwrap();
        let mut old = ProjectedPlaceLabel::new(0.0, 0.0);
        old.label = Some("x".into());
        assert_eq!(plain, old);
        for bad in [r#"{"lat":1,"lon":2,"text":"a","size":20}"#, r#"{"lat":1,"lon":2,"text":"a","placement":"up"}"#,
                    r#"{"lat":1,"lon":2,"text":"a","color":"red"}"#] {
            let label: LabelSpec = serde_json::from_str(bad).unwrap();
            assert!(styled_label(&label, 0.0, 0.0).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_csv_table_becomes_markers_and_labels_with_quoted_commas_and_sections() {
        let dir = std::env::temp_dir().join(format!("overlay-table-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("reports.csv"),
            "Time,F_Scale,Location,County,State,Lat,Lon,Comments\n\
             2239,EF3,\"West Liberty, KY\",Morgan,KY,37.92,-83.26,\"8 deaths, \"\"long\"\" track\"\n\
             2300,UNK,Nowhere,X,KY,,,missing coordinates\n\
             Time,Speed,Location,County,State,Lat,Lon,Comments\n\
             2310,60,Salyersville,Magoffin,KY,37.75,-83.07,wind\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("overlay.json"),
            r##"{"tables":[{"csv":"reports.csv","label_column":"Location",
                "marker":{"shape":"triangle","fill":"#ff0000","radius_px":8},"label":{"size":1.5}}]}"##,
        )
        .unwrap();
        let overlays = MapOverlays::load(&dir.join("overlay.json")).unwrap();
        assert!(overlays.tables.is_empty(), "expanded at load");
        assert_eq!(overlays.points.len(), 2);
        assert_eq!(overlays.points[0].shape, "triangle");
        assert_eq!(overlays.points[0].fill.as_deref(), Some("#ff0000"));
        assert_eq!(overlays.points[0].radius_px, 8);
        assert_eq!((overlays.points[1].lat, overlays.points[1].lon), (37.75, -83.07));
        let texts: Vec<&str> = overlays.labels.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, vec!["West Liberty, KY", "Salyersville"]);
        assert_eq!(overlays.labels[0].size, Some(1.5));
        assert_eq!(csv_fields(r#"a,"b ""c"", d",e"#), vec!["a", r#"b "c", d"#, "e"]);
        std::fs::write(dir.join("bad.json"), r#"{"tables":[{"csv":"reports.csv","label_column":"Town"}]}"#).unwrap();
        assert!(MapOverlays::load(&dir.join("bad.json")).unwrap_err().contains("Town"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
        let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
        let dp = p2 - p1;
        let dl = (lon2 - lon1).to_radians();
        let a = (dp / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
        2.0 * a.sqrt().asin() * EARTH_RADIUS_M / 1_000.0
    }
}
