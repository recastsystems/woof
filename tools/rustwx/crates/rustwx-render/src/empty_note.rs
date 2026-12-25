//! The words on a map that has nothing to draw.
//!
//! THE BREAKAGE THIS PREVENTS: a map is empty for two different reasons, and one sentence stood for both. A map of
//! 0.03 in of snow read "No snowfall accumulated in this window" (the first class starts at 0.1 in), a map whose
//! values are all there and all under the first class read "No values to plot", and a product whose plane held no
//! value at all could say that no snow had fallen.

use crate::colormap::LeveledColormap;
use crate::render::RenderOpts;
use serde::{Deserialize, Serialize};

/// A product's own reason for an empty map, and when that reason is true.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmptyNote {
    /// True where the field has no value anywhere on the map: no 0 C level, no level of free convection.
    Missing(String),
    /// True where the field has values and none is above zero, dust of the arithmetic aside ([`DUST`]): no snow fell.
    Zero(String),
    /// True of every empty map of the product.
    Always(String),
}

/// The note of a map whose field has no value anywhere on it, when the product gives no reason.
pub const NO_VALUES_NOTE: &str = "This field has no value anywhere on this map";

/// The note of a map of lines alone (a paintball of members) that no line crosses: no value passes a contour, or every
/// value does.
pub const NO_LINES_NOTE: &str = "No contour line crosses this map";

/// The note of a map of classes (kinds of precipitation, flags) that holds none of them.
pub const NO_CLASS_NOTE: &str = "None on this map at this time";

/// The note to draw on a filled map that has nothing to draw: no value of the field inside the frame takes a visible
/// colour on its scale, no mesh cell does either, and no contour, shaded contour, barb, streamline or RGBA layer
/// draws anything over it. `None` when anything is drawn, and for a map without a colour bar (overlay-only pictures
/// are blank fills by design).
///
/// WHAT BREAKAGE THIS PREVENTS (gate law): a map with nothing to draw for a valid reason (no 0 C level in a cold
/// column, the Haines layer below ground, an accumulation at F000) looked exactly like a failed render (R10 look,
/// 2.9.4).
///
/// Only what lies inside the frame counts. A regional map of a stored plane carries the whole grid, so sea ice
/// outside the region left the region's empty map without a word. Mesh cells, contours, barbs and streamlines outside
/// the frame are no more on the map than such a fill.
///
/// The mesh layer counts as data. A `mesh:`/`meshdiff:` product carries its values on the cells and hands the raster
/// a 2x2 NaN placeholder, so a check of `data` alone put the note over every mesh panel whose cells were plainly
/// coloured (autodiff U9 sheets, 2026-11-03).
///
/// An overlay counts only when it draws. A 500 mb chart of a les-batch plane whose model top is near 620 hPa holds
/// no value in its fill, its height contours or its barbs, and came out as a bare frame (fx3012). A reflectivity map
/// with updraft helicity contours holds a zero at every point on a quiet day: its lowest contour is never reached,
/// and the bare map had no note either.
pub fn empty_map_note(data: &[f64], opts: &RenderOpts) -> Option<String> {
    if !opts.legend_slot() || opts.rgba_grid.is_some() || data.is_empty() {
        return None;
    }
    let colored = |value: f64| opts.cmap.map(value).a > 0;
    let view = View::of(data.len(), opts);
    if any_in_frame(data.iter().map(|value| colored(*value)), data.len(), opts) {
        return None;
    }
    let cells = || {
        opts.mesh_cells
            .iter()
            .flat_map(|mesh| &mesh.cells)
            .filter(|cell| ring_reaches(&cell.ring, opts.map_extent.as_ref()))
            .filter_map(|cell| cell.value)
    };
    if cells().any(colored) || overlay_draws(opts) {
        return None;
    }
    let inside = data.iter().enumerate().filter(|(index, value)| value.is_finite() && view.reaches(*index));
    let highest = inside
        .map(|(_, value)| *value)
        .chain(cells().filter(|value| value.is_finite()))
        .reduce(f64::max);
    // A field with no value under contours that hold some: the map is its lines.
    if highest.is_none() && opts.empty_note.is_none()
        && opts.contours.iter()
            .any(|layer| any_in_frame(layer.data.iter().map(|value| value.is_finite()), layer.data.len(), opts))
    {
        return Some(NO_LINES_NOTE.to_string());
    }
    Some(words(opts.empty_note.as_ref(), highest, &opts.cmap, opts.colorbar_units.as_deref()))
}

/// The part of the first drawn class under which a value counts as zero. A July run over Colorado holds 6e-10 mm of
/// snowfall, and "Under 0.1 in everywhere on this map" reads there as if some snow had fallen.
const DUST: f64 = 1.0e-4;

/// The product's reason where it is true of the map's `highest` value (`None`: it holds none), else what
/// the values and the scale themselves say.
fn words(note: Option<&EmptyNote>, highest: Option<f64>, cmap: &LeveledColormap, units: Option<&str>) -> String {
    // The lowest value the scale draws, read off the scale itself.
    let mut edges: Vec<f64> = cmap.levels.iter().copied().chain(cmap.mask_below).filter(|edge| edge.is_finite()).collect();
    edges.sort_by(f64::total_cmp);
    let first = edges.into_iter().find(|edge| cmap.map(*edge).a > 0);
    let nothing = |high: f64| high <= 0.0 || first.is_some_and(|first| high < first * DUST);
    let own = match (note, highest) {
        (Some(EmptyNote::Always(text)), _) | (Some(EmptyNote::Missing(text)), None) => Some(text),
        (Some(EmptyNote::Zero(text)), Some(high)) if nothing(high) => Some(text),
        _ => None,
    };
    if let Some(text) = own.filter(|text| !text.trim().is_empty()) {
        return text.clone();
    }
    let Some(high) = highest else {
        return NO_VALUES_NOTE.to_string();
    };
    if cmap.categories {
        return NO_CLASS_NOTE.to_string();
    }
    let with_units = |edge: f64| {
        // Written beside zero, so 0.01 in keeps its digits; alone it was "0".
        let number = crate::text::format_tick_labels(&[0.0, edge]).remove(1);
        // The unit alone: the hail bar's is "mm, 25.4 mm = 1 in". "0.1 fraction" is no amount a reader knows.
        let unit = units.map(|units| crate::chrome_plan::display_units(units.split(',').next().unwrap_or(units)));
        match unit.filter(|unit| !matches!(unit.trim(), "" | "fraction" | "index")) {
            Some(unit) => format!("{number} {}", unit.trim()),
            None => number,
        }
    };
    match first {
        Some(first) if high < first => {
            format!("Under {} everywhere on this map", with_units(first))
        }
        _ => "No value here lies in the range the map draws".to_string(),
    }
}

/// Whether a contour, a shaded contour, a barb or a streamline draws anything inside the frame. Contour lines stand
/// between the smallest and the largest value; marks of highs and lows need only a value.
fn overlay_draws(opts: &RenderOpts) -> bool {
    opts.contours.iter().any(|layer| {
        let view = View::of(layer.data.len(), opts);
        let (low, high) = layer
            .data
            .iter()
            .enumerate()
            .filter(|(index, value)| value.is_finite() && view.reaches(*index))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), (_, value)| (low.min(*value), high.max(*value)));
        low <= high
            && (layer.show_extrema || layer.rules.is_some()
                || layer.levels.iter().any(|level| (low..=high).contains(level)))
    }) || opts.contour_fills.iter().any(|layer| {
        any_in_frame(layer.data.iter().map(|value| layer.cmap.map(*value).a > 0), layer.data.len(), opts)
    }) || opts.barbs.iter().any(|layer| {
        any_in_frame(layer.u.iter().zip(&layer.v).map(|(u, v)| u.is_finite() && v.is_finite()), layer.u.len(), opts)
    }) || opts.streamlines.iter().any(|layer| {
        any_in_frame(layer.u.iter().zip(&layer.v).map(|(u, v)| u.is_finite() && v.is_finite()), layer.u.len(), opts)
    })
}

/// Whether a grid point that is drawn (`drawn`, one answer a point) lies inside the frame.
fn any_in_frame(drawn: impl Iterator<Item = bool>, points: usize, opts: &RenderOpts) -> bool {
    let view = View::of(points, opts);
    drawn.enumerate().any(|(index, drawn)| drawn && view.reaches(index))
}

/// Whether the box of a mesh cell's ring meets the frame.
fn ring_reaches(ring: &[(f64, f64)], frame: Option<&crate::overlay::MapExtent>) -> bool {
    let Some(frame) = frame else {
        return true;
    };
    let span = |(low, high): (f64, f64), value: f64| (low.min(value), high.max(value));
    let (x, y) = ring.iter().fold(
        ((f64::INFINITY, f64::NEG_INFINITY), (f64::INFINITY, f64::NEG_INFINITY)),
        |(x, y), point| (span(x, point.0), span(y, point.1)),
    );
    x.0 <= frame.x_min.max(frame.x_max) && x.1 >= frame.x_min.min(frame.x_max)
        && y.0 <= frame.y_min.max(frame.y_max) && y.1 >= frame.y_min.min(frame.y_max)
}

/// The frame of the map over its grid.
struct View<'a> {
    /// The projected grid, its row length, and the frame as (x low, x high, y low, y high); `None` where the map is
    /// the whole grid.
    framed: Option<(&'a crate::overlay::ProjectedGrid, (f64, f64, f64, f64))>,
    /// The grid may go round the Earth: its first and last columns are neighbours.
    round: bool,
}

impl<'a> View<'a> {
    fn of(points: usize, opts: &'a RenderOpts) -> Self {
        let framed = match (&opts.projected_grid, &opts.map_extent) {
            (Some(grid), Some(extent)) if points == grid.nx * grid.ny && grid.x.len() == points && grid.y.len() == points => {
                let sides = (
                    extent.x_min.min(extent.x_max),
                    extent.x_min.max(extent.x_max),
                    extent.y_min.min(extent.y_max),
                    extent.y_min.max(extent.y_max),
                );
                Some((grid, sides))
            }
            _ => None,
        };
        Self { framed, round: opts.inverse_projected_grid.is_some() }
    }

    /// Whether the grid point can colour a pixel of the map: the box of the point and its eight neighbours meets the
    /// frame, so a map inside one coarse cell, or a point one cell outside the frame, still counts.
    fn reaches(&self, index: usize) -> bool {
        let Some((grid, (left, right, bottom, top))) = self.framed else {
            return true;
        };
        let (row, column) = (index / grid.nx, index % grid.nx);
        let columns: [Option<usize>; 3] = [
            if column > 0 { Some(column - 1) } else { self.round.then(|| grid.nx - 1) },
            Some(column),
            if column + 1 < grid.nx { Some(column + 1) } else { self.round.then_some(0) },
        ];
        let (mut x, mut y) = ((f64::INFINITY, f64::NEG_INFINITY), (f64::INFINITY, f64::NEG_INFINITY));
        for j in row.saturating_sub(1)..=(row + 1).min(grid.ny - 1) {
            for i in columns.iter().flatten() {
                let (px, py) = (grid.x[j * grid.nx + i], grid.y[j * grid.nx + i]);
                if px.is_finite() && py.is_finite() {
                    x = (x.0.min(px), x.1.max(px));
                    y = (y.0.min(py), y.1.max(py));
                }
            }
        }
        x.0 <= right && x.1 >= left && y.0 <= top && y.1 >= bottom
    }
}
