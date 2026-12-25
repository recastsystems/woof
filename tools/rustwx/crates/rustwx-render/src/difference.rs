//! Run differences: one product drawn as run A minus run B, on the grid both
//! runs share, at the valid time both runs share.
//!
//! The difference is taken on the values the product itself draws.  Every
//! lane (direct fields, derived diagnostics, stored variables) ends at one
//! save call with a finished [`MapRenderRequest`]; this module sits in front
//! of that call.  A difference run renders run B first with the stage set to
//! [`DifferenceStage::Capture`]: each product's drawn field is kept instead
//! of written.  Run A then renders with the stage set to
//! [`DifferenceStage::Subtract`]: each product's field has run B's field of
//! the same product subtracted from it, cell by cell, and the result is
//! drawn in place of run A's picture.  So a derived product is computed from
//! each run's own inputs first and differenced after, and no product needs
//! code of its own to take part.
//!
//! Rules, each one because the alternative draws something untrue:
//!
//! * The two fields must be on one grid: the same shape and the same cell
//!   coordinates to within [`GRID_TOLERANCE_DEG`].  Anything else is refused
//!   by name.  Nothing is regridded, because a regrid invents values and a
//!   difference of invented values is a picture of the regrid.
//! * Units must match.  A product drawn in two units by two runs is refused.
//! * A product that draws values below a floor as nothing (reflectivity
//!   below its first level, CAPE below its mask) differences those values as
//!   the floor, and a cell below the floor in both runs is drawn as no
//!   difference and left out of the extent and the bar
//!   ([`drawn_difference`]).  Otherwise every no-echo cell of both runs
//!   would be drawn as a large difference of two sentinels.
//! * An RGB product and a category product carry no quantity to subtract
//!   and are refused by name.  So is a sheet composed of several panels.
//! * Overlays (contours, shaded contours, barbs, streamlines, fills drawn as
//!   projected polygons) are left out: two runs' contours cannot be
//!   subtracted into one set of lines, and run A's alone would be drawn over
//!   a field that is not run A's.  So a map of several fields is differenced
//!   in the one it fills, and the title, the units and the printed extent
//!   are that field's ([`difference_title`]).
//! * A product whose fill is a companion of its own field is differenced on
//!   its own field ([`MapRenderRequest::difference_field`]): the MSLP and
//!   isobaric height-and-wind maps fill the wind speed under pressure or
//!   height contours, and their difference is of the pressure or the
//!   height, in its units, titled by it.  Wind speed has its own products.
//! * The colour bar is symmetric about zero; its half range comes from
//!   `data/difference.json` (see [`half_range`]) and the rule that set it is
//!   reported with every panel.  A table range is a fixed bar for a loop,
//!   and it never hides a difference: when every cell's |A - B| would fall
//!   inside the table bar's neutral bands, the bar is fitted to the
//!   difference instead ([`RangeRule::Adaptive`]).
//! * Every panel prints the largest |A - B| and how many cells differ (or
//!   that A and B are identical), so the picture says what it compared even
//!   where the bands round it away.
//! * `RUSTWX_DIFFERENCE_TABLE` replaces the table: `auto` fits every bar to
//!   its own difference, `table` is the built-in table, and a path names a
//!   JSON file whose top-level keys replace the built-in table's.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use serde::Deserialize;

use crate::chrome_plan;
use crate::colormap::{LegendMode, LevelDensity, RenderDensity};
use crate::presentation::{ProductVisualMode, StaticPlotStyle};
use crate::render::PngWriteOptions;
use crate::request::{
    Color, ColorScale, DiscreteColorScale, ExtendMode, Field2D, LatLonGrid, MapRenderRequest,
    ProductKey,
};
use crate::{RenderSaveTiming, RustRenderer, RustwxRenderError};

/// Two grids whose cell coordinates differ by more than this many degrees
/// anywhere are two grids.  About 11 m: far below any model spacing, far
/// above the rounding of one grid written twice.
pub const GRID_TOLERANCE_DEG: f32 = 1.0e-4;

const TABLE_JSON: &str = include_str!("../data/difference.json");

/// The environment variable that replaces the difference table: `auto`
/// (every bar fitted to its own difference), `table` (the built-in table),
/// or the path of a JSON file whose top-level keys replace the built-in
/// table's (so `{"rows": []}` alone is `auto`, and a file with only `rows`
/// sets one's own fixed bars).
pub const DIFFERENCE_TABLE_ENV: &str = "RUSTWX_DIFFERENCE_TABLE";

#[derive(Debug, Clone, Deserialize)]
pub struct DifferenceTable {
    pub bands: usize,
    pub neutral_bands: usize,
    pub percentile: f64,
    pub colors: Vec<String>,
    pub rows: Vec<DifferenceRow>,
    /// Products whose title names more than the filled field and whose lane
    /// does not say which part is the fill (see [`difference_title`]).
    #[serde(default)]
    pub titles: Vec<DifferenceTitle>,
}

/// The name of the quantity a product's difference subtracts, for a
/// product whose own title also names what its overlays draw.
#[derive(Debug, Clone, Deserialize)]
pub struct DifferenceTitle {
    pub product: String,
    pub title: String,
}

/// `product_key` without the exact time a frame between whole hours carries
/// behind its product (`_valid_20140215_000200z_lead_000h02m00s`).
fn untimed_key(product_key: &str) -> &str {
    match product_key.rsplit_once("_valid_") {
        Some((head, time)) if time.contains("z_lead_") => head,
        _ => product_key,
    }
}

/// True when `product_key` is `product` or ends with `_<product>`: the key
/// carries the domain in front of the product (`d01-3km_2m_temperature`).
///
/// WHAT BREAKAGE THIS PREVENTS (gate law): the frames of one loop on
/// different bars. The key of a frame between whole hours ends in its time,
/// so no row and no title named it: 2 m temperature stood on the table's
/// +/-10 °F at 01:00 and on a bar fitted to the frame at 01:15.
fn key_names(product_key: &str, product: &str) -> bool {
    let product_key = untimed_key(product_key);
    product_key == product
        || product_key
            .strip_suffix(product)
            .is_some_and(|head| head.ends_with('_'))
}

/// A fixed half range for one product in one unit, so every frame of a
/// loop shares one bar.
#[derive(Debug, Clone, Deserialize)]
pub struct DifferenceRow {
    pub product: String,
    pub units: String,
    pub half_range: f64,
    /// The bar is this one whatever the frame holds. Without it a frame that
    /// would be drawn all neutral has its bar fitted to it.
    ///
    /// WHAT BREAKAGE THIS PREVENTS (gate law): the hours of one map on
    /// different bars. A caller that measured every lead and asked for one
    /// bar got +/-0.1 hPa at 6 h and +/-0.5 hPa after, and the strongest
    /// colours stood at the hour with the smallest differences.
    #[serde(default)]
    pub fixed: bool,
}

impl DifferenceTable {
    pub fn builtin() -> &'static DifferenceTable {
        static TABLE: OnceLock<DifferenceTable> = OnceLock::new();
        TABLE.get_or_init(|| {
            let table: DifferenceTable = serde_json::from_str(TABLE_JSON)
                .expect("data/difference.json is compiled in and parsed by a unit test");
            table
        })
    }

    /// The table this process draws with: the built-in one, or the one
    /// [`DIFFERENCE_TABLE_ENV`] names.  A value that cannot be read is
    /// refused by name rather than drawn with a table the caller did not ask
    /// for.
    pub fn active() -> Result<&'static DifferenceTable, RustwxRenderError> {
        static ACTIVE: OnceLock<Result<DifferenceTable, String>> = OnceLock::new();
        ACTIVE
            .get_or_init(|| {
                let value = std::env::var(DIFFERENCE_TABLE_ENV).unwrap_or_default();
                Self::from_setting(value.trim())
            })
            .as_ref()
            .map_err(|message| RustwxRenderError::Difference(message.clone()))
    }

    /// The table one [`DIFFERENCE_TABLE_ENV`] value names.
    pub fn from_setting(value: &str) -> Result<DifferenceTable, String> {
        match value {
            "" | "table" | "default" => Ok(Self::builtin().clone()),
            "auto" => {
                let mut table = Self::builtin().clone();
                table.rows.clear();
                Ok(table)
            }
            path => {
                let text = std::fs::read_to_string(path).map_err(|err| {
                    format!(
                        "{DIFFERENCE_TABLE_ENV}={path}: cannot read the difference table: {err} \
                         (give auto, table, or the path of a JSON difference table)"
                    )
                })?;
                Self::overlaid(&text)
                    .map_err(|err| format!("{DIFFERENCE_TABLE_ENV}={path}: {err}"))
            }
        }
    }

    /// The built-in table with `text`'s top-level keys put in place of its
    /// own, checked as the built-in table is.
    pub fn overlaid(text: &str) -> Result<DifferenceTable, String> {
        let replacement: serde_json::Value =
            serde_json::from_str(text).map_err(|err| format!("not JSON: {err}"))?;
        let serde_json::Value::Object(replacement) = replacement else {
            return Err("a difference table is a JSON object".to_string());
        };
        let mut merged: serde_json::Value =
            serde_json::from_str(TABLE_JSON).expect("the built-in table parses");
        let object = merged.as_object_mut().expect("the built-in table is an object");
        for (key, value) in replacement {
            object.insert(key, value);
        }
        let table: DifferenceTable = serde_json::from_value(merged)
            .map_err(|err| format!("not a difference table: {err}"))?;
        table.check()?;
        Ok(table)
    }

    /// What a table must hold to draw a true bar.
    pub fn check(&self) -> Result<(), String> {
        if self.bands < 2 {
            return Err(format!("bands is {}; a bar needs at least 2", self.bands));
        }
        if self.neutral_bands >= self.bands {
            return Err(format!(
                "neutral_bands {} leaves no coloured band of {}",
                self.neutral_bands, self.bands
            ));
        }
        if !(self.percentile > 0.0 && self.percentile <= 100.0) {
            return Err(format!("percentile {} is not in (0, 100]", self.percentile));
        }
        for hex in &self.colors {
            crate::theme::parse_color(hex).map_err(|err| format!("colour {hex:?}: {err}"))?;
        }
        for row in &self.rows {
            if !(row.half_range.is_finite() && row.half_range > 0.0) {
                return Err(format!(
                    "row {} ({}) has half_range {}; it must be a positive number",
                    row.product, row.units, row.half_range
                ));
            }
        }
        Ok(())
    }

    /// How far a bar of `half_range` is neutral, the same on both sides of
    /// zero: the inner edge of the first coloured band.  A field whose every
    /// |A - B| is below this draws as no difference at all (a value on the
    /// edge is in the coloured band, `neutral_band.rs`).
    pub fn neutral_reach(&self, half_range: f64) -> f64 {
        let bands = self.bands.max(2);
        let neutral = self.neutral_bands.min(bands);
        if neutral == 0 {
            return 0.0;
        }
        let start = (bands - neutral) / 2;
        let step = 2.0 * half_range / bands as f64;
        let low = -half_range + step * start as f64;
        let high = -half_range + step * (start + neutral) as f64;
        low.abs().min(high.abs())
    }

    /// The row for `product_key` drawn in `units`: the longest row product
    /// that the key ends with, at a `_` boundary.  The key carries the
    /// domain in front of the product (`d01-3km_2m_temperature`).
    pub fn row_for(&self, product_key: &str, units: &str) -> Option<&DifferenceRow> {
        self.rows
            .iter()
            .filter(|row| row.units == units)
            .filter(|row| key_names(product_key, &row.product))
            .max_by_key(|row| row.product.len())
    }

    /// The table's title for `product_key`'s difference, if it has one.
    pub fn title_for(&self, product_key: &str) -> Option<&str> {
        self.titles
            .iter()
            .filter(|row| key_names(product_key, &row.product))
            .max_by_key(|row| row.product.len())
            .map(|row| row.title.as_str())
    }

    /// The band colours: the theme's diverging ramp when it names one,
    /// otherwise the table's own, with the bands nearest zero neutral.
    pub fn band_colors(&self) -> Vec<Color> {
        let bands = self.bands.max(2);
        let theme = crate::theme::active_theme();
        let mut colors = match theme.diverging_colors(bands) {
            Some(colors) => {
                let neutral = theme
                    .diverging_colors(3)
                    .map(|mid| mid[1])
                    .unwrap_or(Color::WHITE);
                let mut colors = colors;
                neutralize(&mut colors, self.neutral_bands, neutral);
                colors
            }
            None => {
                let anchors: Vec<crate::Rgba> = self
                    .colors
                    .iter()
                    .filter_map(|hex| crate::theme::parse_color(hex).ok())
                    .collect();
                if anchors.len() == bands {
                    anchors.into_iter().map(Color::from).collect()
                } else {
                    crate::theme::resample(&anchors, bands)
                }
            }
        };
        colors.truncate(bands);
        colors
    }
}

fn neutralize(colors: &mut [Color], neutral_bands: usize, neutral: Color) {
    let n = colors.len();
    let neutral_bands = neutral_bands.min(n);
    let start = (n - neutral_bands) / 2;
    for color in colors.iter_mut().skip(start).take(neutral_bands) {
        *color = neutral;
    }
}

/// How the half range of one difference bar was chosen.
#[derive(Debug, Clone, PartialEq)]
pub enum RangeRule {
    /// The table row for the product in its units.
    Table,
    /// The table's percentile of |A - B| (`observed`), rounded up to a
    /// 1-2-5 band step.
    Percentile { percentile: f64, observed: f64 },
    /// Fewer cells differ than the percentile reaches, so the percentile is
    /// zero: the largest |A - B| (`observed`), rounded up to a 1-2-5 band
    /// step, so the cells that differ are drawn.
    Maximum { observed: f64 },
    /// The table row's bar (`table`) would draw every cell in its neutral
    /// colour, so the bar is fitted to the difference by `fitted`
    /// ([`RangeRule::Percentile`] or [`RangeRule::Maximum`]).
    Adaptive { table: f64, fitted: Box<RangeRule> },
    /// No cell has a defined difference, or every one is zero.
    NoDifference,
}

impl RangeRule {
    /// One token (no spaces): the receipt line splits on spaces.
    pub fn describe(&self) -> String {
        match self {
            RangeRule::Table => "table".to_string(),
            RangeRule::Percentile {
                percentile,
                observed,
            } => format!("p{percentile}={observed:.4}"),
            RangeRule::Maximum { observed } => format!("max={}", magnitude_label(*observed)),
            RangeRule::Adaptive { table, fitted } => {
                format!("adaptive(table={table},{})", fitted.describe())
            }
            RangeRule::NoDifference => "no-difference".to_string(),
        }
    }
}

/// A magnitude to three significant figures, in plain decimals down to
/// 0.001 and in exponent form below, so a difference of one unit in the
/// last place of a 32-bit temperature still reads as a number.
pub fn magnitude_label(value: f64) -> String {
    if !value.is_finite() {
        return format!("{value}");
    }
    let magnitude = value.abs();
    if magnitude == 0.0 {
        "0".to_string()
    } else if magnitude >= 100.0 {
        format!("{value:.0}")
    } else if magnitude >= 1.0e-3 {
        let places = (2 - magnitude.log10().floor() as i32).max(0) as usize;
        format!("{value:.places$}")
    } else {
        format!("{value:.2e}")
    }
}

/// The next 1-2-5 step at or above `value`; 1 for zero or less.
pub fn nice_step(value: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 {
        return 1.0;
    }
    let exponent = value.log10().floor();
    let base = 10f64.powf(exponent);
    for step in [1.0, 2.0, 5.0, 10.0] {
        if value <= step * base * 1.000_001 {
            return step * base;
        }
    }
    10.0 * base
}

/// The largest |A - B| over the cells where the difference is defined, and
/// how many of those cells there are and how many differ.
pub fn difference_extent(values: &[f32]) -> (f64, usize, usize) {
    let mut max_abs = 0.0f64;
    let mut defined = 0usize;
    let mut differing = 0usize;
    for value in values.iter().filter(|value| value.is_finite()) {
        defined += 1;
        if *value != 0.0 {
            differing += 1;
        }
        max_abs = max_abs.max(f64::from(value.abs()));
    }
    (max_abs, defined, differing)
}

/// The bar's half range and the rule that set it.
///
/// A table row wins, so the frames of a loop share one bar, unless that bar
/// would hide the whole difference: when some cell differs but no |A - B|
/// reaches past the bar's neutral bands, the bar is fitted to the
/// difference ([`RangeRule::Adaptive`]).  (A 0.9 °F difference on every
/// cell drew as a blank map on the table's +/-10 °F bar, whose neutral
/// bands reach 2 °F.)
///
/// Without a row, the half range is the table's percentile of |A - B| over
/// the cells where the difference is defined, rounded up so that one band is
/// a 1, 2 or 5 step: with 10 bands a 99th percentile of 7.3 gives bands of 2
/// and a half range of 10.  When fewer cells differ than the percentile
/// reaches (the percentile is zero but some cell is not), the largest
/// |A - B| sets it instead, so those cells are drawn.
pub fn half_range(
    table: &DifferenceTable,
    product_key: &str,
    units: &str,
    values: &[f32],
) -> (f64, RangeRule) {
    if let Some(row) = table.row_for(product_key, units) {
        if row.fixed {
            return (row.half_range, RangeRule::Table);
        }
        let (max_abs, _, _) = difference_extent(values);
        // Decide from the table's percentile of |A - B| over the cells that
        // differ, not from the single largest value: one cell past the
        // neutral reach kept the table bar and left every other differing
        // cell white (+0.5 K everywhere plus +2 K on one cell drew a blank
        // map with one light-blue cell).
        if max_abs > 0.0
            && differing_percentile(table, values) <= table.neutral_reach(row.half_range)
        {
            let (half, fitted) = fitted_half_range(table, values);
            return (
                half,
                RangeRule::Adaptive {
                    table: row.half_range,
                    fitted: Box::new(fitted),
                },
            );
        }
        return (row.half_range, RangeRule::Table);
    }
    fitted_half_range(table, values)
}

/// The table's percentile of |A - B| over the finite cells that differ
/// (zero when none does).
fn differing_percentile(table: &DifferenceTable, values: &[f32]) -> f64 {
    let mut magnitudes: Vec<f32> = values
        .iter()
        .filter(|value| value.is_finite() && **value != 0.0)
        .map(|value| value.abs())
        .collect();
    if magnitudes.is_empty() {
        return 0.0;
    }
    let rank = ((table.percentile / 100.0) * magnitudes.len() as f64).ceil() as usize;
    let index = rank.clamp(1, magnitudes.len()) - 1;
    let (_, observed, _) = magnitudes.select_nth_unstable_by(index, |a, b| a.total_cmp(b));
    f64::from(*observed)
}

/// The half range fitted to the difference itself: the table's percentile
/// of |A - B|, or the largest |A - B| when the percentile is zero, rounded
/// up to a 1-2-5 band step.
fn fitted_half_range(table: &DifferenceTable, values: &[f32]) -> (f64, RangeRule) {
    let half_bands = (table.bands.max(2) / 2) as f64;
    let mut magnitudes: Vec<f32> = values
        .iter()
        .filter(|value| value.is_finite())
        .map(|value| value.abs())
        .collect();
    if magnitudes.is_empty() {
        return (nice_step(0.0) * half_bands, RangeRule::NoDifference);
    }
    let largest = magnitudes
        .iter()
        .fold(0.0f64, |acc, value| acc.max(f64::from(*value)));
    let rank = ((table.percentile / 100.0) * magnitudes.len() as f64).ceil() as usize;
    let index = rank.clamp(1, magnitudes.len()) - 1;
    let (_, observed, _) = magnitudes.select_nth_unstable_by(index, |a, b| a.total_cmp(b));
    let observed = f64::from(*observed);
    if observed > 0.0 {
        return (
            nice_step(observed / half_bands) * half_bands,
            RangeRule::Percentile {
                percentile: table.percentile,
                observed,
            },
        );
    }
    if largest > 0.0 {
        return (
            nice_step(largest / half_bands) * half_bands,
            RangeRule::Maximum { observed: largest },
        );
    }
    (nice_step(0.0) * half_bands, RangeRule::NoDifference)
}

/// The panel's statement of what it compared, in the units it draws:
/// `max abs diff 0.900 °F` and how many cells differ, or that the two runs
/// are identical on every cell, so a picture whose bands round a difference
/// away still says there is one.
pub fn extent_tokens(max_abs: f64, defined: usize, differing: usize, units: &str) -> Vec<String> {
    let units = units.trim();
    let with_units = |value: String| {
        if units.is_empty() { value } else { format!("{value} {units}") }
    };
    if defined == 0 {
        return vec!["no cell defined in both runs".to_string()];
    }
    if differing == 0 {
        return vec![format!("identical on all {defined} cells")];
    }
    vec![
        format!("max abs diff {}", with_units(magnitude_label(max_abs))),
        format!("{differing} of {defined} cells differ"),
    ]
}

/// The zero-centred bar over `half_range`: `bands` equal bands from
/// `-half_range` to `+half_range`, zero on the middle edge, arrows both ways.
pub fn difference_scale(table: &DifferenceTable, half_range: f64) -> DiscreteColorScale {
    let bands = table.bands.max(2);
    let span = if half_range.is_finite() && half_range > 0.0 {
        half_range
    } else {
        1.0
    };
    let levels = (0..=bands)
        .map(|index| {
            let level = -span + 2.0 * span * index as f64 / bands as f64;
            // The middle edge is exactly zero, not -0 or 1e-16.
            if level.abs() < span * 1.0e-9 { 0.0 } else { level }
        })
        .collect();
    DiscreteColorScale {
        levels,
        colors: table.band_colors(),
        extend: ExtendMode::Both,
        mask_below: None,
    }
}

/// The value below which `scale` draws nothing, if it has one: its mask,
/// or its first level when it does not extend below it.
pub fn undrawn_floor(scale: &ColorScale) -> Option<f64> {
    let discrete = scale.resolved_discrete();
    if let Some(mask) = discrete.mask_below {
        return Some(mask);
    }
    match discrete.extend {
        ExtendMode::Neither | ExtendMode::Max => discrete.levels.first().copied(),
        ExtendMode::Min | ExtendMode::Both => None,
    }
}

/// Refuse two grids that are not one grid.
pub fn check_same_grid(a: &LatLonGrid, b: &LatLonGrid) -> Result<(), RustwxRenderError> {
    if a.shape != b.shape {
        return Err(RustwxRenderError::Difference(format!(
            "run A is on a {}x{} grid and run B on a {}x{} grid; a difference is taken on one \
             native grid and is never regridded",
            a.shape.nx, a.shape.ny, b.shape.nx, b.shape.ny
        )));
    }
    let mut worst = 0.0f32;
    let mut worst_cell = 0usize;
    for (index, ((lat_a, lat_b), (lon_a, lon_b))) in a
        .lat_deg
        .iter()
        .zip(&b.lat_deg)
        .zip(a.lon_deg.iter().zip(&b.lon_deg))
        .enumerate()
    {
        let dlon = (lon_a - lon_b).abs();
        let dlon = dlon.min((360.0 - dlon).abs());
        let off = (lat_a - lat_b).abs().max(dlon);
        if off > worst || off.is_nan() {
            worst = if off.is_nan() { f32::INFINITY } else { off };
            worst_cell = index;
        }
    }
    if worst > GRID_TOLERANCE_DEG {
        let nx = a.shape.nx.max(1);
        return Err(RustwxRenderError::Difference(format!(
            "run A and run B are both {}x{} but are not one grid: their cell coordinates differ \
             by {worst:.4} degrees at column {} row {}; a difference is taken on one native grid \
             and is never regridded",
            a.shape.nx,
            a.shape.ny,
            worst_cell % nx,
            worst_cell / nx
        )));
    }
    Ok(())
}

/// A minus B, cell by cell, on the one grid both are on.
///
/// With a `floor`, a value below it is taken as the floor, and a cell below
/// it in both runs is NaN (undrawn).  A NaN in either run is NaN.
pub fn subtract_fields(
    a: &Field2D,
    b: &Field2D,
    floor: Option<f64>,
) -> Result<Vec<f32>, RustwxRenderError> {
    check_same_grid(&a.grid, &b.grid)?;
    if a.units.trim() != b.units.trim() {
        return Err(RustwxRenderError::Difference(format!(
            "run A draws this product in {:?} and run B in {:?}; a difference needs one unit",
            a.units, b.units
        )));
    }
    let floor = floor.map(|value| value as f32);
    Ok(a.values
        .iter()
        .zip(&b.values)
        .map(|(&va, &vb)| {
            if va.is_nan() || vb.is_nan() {
                return f32::NAN;
            }
            match floor {
                Some(floor) if va < floor && vb < floor => f32::NAN,
                Some(floor) => va.max(floor) - vb.max(floor),
                None => va - vb,
            }
        })
        .collect())
}

/// The difference as it is drawn: a cell below the floor in both runs
/// (undefined in `diff`, a value in both `a` and `b`) is drawn as no
/// difference, 0, in the bar's neutral colour.  The extent printed on the
/// panel and the bar's range are taken from `diff` and still count only
/// the cells where a run is above the floor.  A cell either run has no value
/// for (off a limited-area mesh) stays empty, and is still the domain's edge.
///
/// THE BREAKAGE THIS PREVENTS (hex 60 km region windows, 18 Dec 2026): an
/// empty cell is transparent, and on an inverse-projected map the renderer
/// takes the raster's transparency for the edge of the domain, so every area
/// where neither run had rain (and, on a generic `var:` map, every cell below
/// its ramp in both runs) was cleared of its basemap and outlined in the
/// domain frame's thick black stroke, like coastlines that are not there.
pub fn drawn_difference(diff: &MapRenderRequest, a: &Field2D, b: &Field2D) -> MapRenderRequest {
    let mut drawn = diff.clone();
    for ((value, va), vb) in drawn.field.values.iter_mut().zip(&a.values).zip(&b.values) {
        if value.is_nan() && va.is_finite() && vb.is_finite() {
            *value = 0.0;
        }
    }
    drawn
}

/// What run B's pass kept of one product.
#[derive(Debug, Clone)]
pub struct CapturedPanel {
    /// The field the difference subtracts ([`differenced_field`]).
    pub field: Field2D,
    /// Whether the drawn fill was a companion of `field`
    /// ([`MapRenderRequest::difference_field`]).
    pub companion_fill: bool,
    pub scale: ColorScale,
    pub categories: bool,
    pub rgb: bool,
    pub title: Option<String>,
    pub subtitle_left: Option<String>,
    /// Run B's own picture, when the caller asked for the run panels.
    pub panel: Option<PathBuf>,
}

impl CapturedPanel {
    pub fn from_request(request: &MapRenderRequest, panel: Option<PathBuf>) -> Self {
        Self {
            field: differenced_field(request).clone(),
            companion_fill: request.difference_field.is_some(),
            scale: request.scale.clone(),
            categories: request.legend.mode == LegendMode::Categories,
            rgb: request.rgba_grid.is_some(),
            title: request.title.clone(),
            subtitle_left: request.subtitle_left.clone(),
            panel,
        }
    }
}

/// The field a difference of `request` subtracts: the product's own field
/// when the drawn fill is a companion of it, otherwise the drawn fill.
pub fn differenced_field(request: &MapRenderRequest) -> &Field2D {
    request.difference_field.as_ref().unwrap_or(&request.field)
}

/// The two runs' names, as the metadata line prints them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DifferenceLabels {
    pub a: String,
    pub b: String,
}

impl Default for DifferenceLabels {
    fn default() -> Self {
        Self {
            a: "A".to_string(),
            b: "B".to_string(),
        }
    }
}

/// One drawn difference, as the caller reports it.
#[derive(Debug, Clone)]
pub struct DrawnDifference {
    pub key: String,
    pub output: PathBuf,
    pub a_panel: Option<PathBuf>,
    pub b_panel: Option<PathBuf>,
    pub units: String,
    pub half_range: f64,
    pub step: f64,
    pub rule: RangeRule,
    /// Cells with a defined difference, how many of them differ, and the
    /// largest |A - B| among them.
    pub defined_cells: usize,
    pub differing_cells: usize,
    pub max_abs: f64,
}

fn split_tokens(text: Option<&str>) -> Vec<String> {
    text.map(|text| {
        text.split(" | ")
            .map(str::trim)
            .filter(|token| !token.is_empty())
            .map(str::to_string)
            .collect()
    })
    .unwrap_or_default()
}

/// The difference panel's title: `<product> difference (<units>), A minus B`,
/// with the grid label kept at the end so the header moves it to the
/// metadata row as it does on every map.
///
/// Only the filled field is differenced; the overlays are dropped.  So a
/// product that draws several fields is named by its filled one alone: the
/// table's title row when it has one, else what the lane that drew the map
/// says it fills ([`MapRenderRequest::fill_title`]), else, under overlays,
/// the title up to its first ` / ` (`Composite Reflectivity / UH`).
///
/// The text alone cannot say it: `MSLP / 10m Winds` and `500mb Height /
/// Winds` fill the wind speed and contour what they name first, so their
/// wind-speed differences were titled `MSLP difference (kt)` and `500mb
/// Height difference (kt)`.
pub fn difference_title(
    a_title: Option<&str>,
    fill_title: Option<&str>,
    product_key: &str,
    units: &str,
    had_overlays: bool,
    table: &DifferenceTable,
) -> String {
    let (base, domain) = chrome_plan::split_domain_label(a_title.unwrap_or(""));
    let mut base = if base.trim().is_empty() {
        untimed_key(product_key).replace('_', " ")
    } else {
        base
    };
    if let Some(title) = table.title_for(product_key).filter(|_| had_overlays) {
        base = title.to_string();
    } else if let Some(title) = fill_title {
        base = title.to_string();
    } else if let Some((filled, _)) = base.split_once(" / ").filter(|_| had_overlays) {
        base = filled.trim().to_string();
    }
    if !units.is_empty() {
        base = base.replace(&format!(" ({units})"), "");
    }
    let mut title = if units.is_empty() {
        format!("{base} difference, A minus B")
    } else {
        format!("{base} difference ({units}), A minus B")
    };
    if let Some(domain) = domain {
        title.push_str(&format!(" ({domain})"));
    }
    title
}

/// The difference panel's metadata tokens: the shared valid time (and lead
/// when both runs share it), then each run's name with its own
/// initialisation, then run A's remaining tokens.
pub fn difference_subtitle(
    a_left: Option<&str>,
    b_left: Option<&str>,
    labels: &DifferenceLabels,
) -> String {
    let a_tokens = split_tokens(a_left);
    let b_tokens = split_tokens(b_left);
    let find = |tokens: &[String], pick: &dyn Fn(&str) -> bool| {
        tokens.iter().find(|token| pick(token)).cloned()
    };
    let is_init = |token: &str| token.starts_with("Init");
    let is_valid = |token: &str| token.starts_with("Valid ");
    let is_lead = |token: &str| chrome_plan::is_lead_token(token);
    let a_lead = find(&a_tokens, &is_lead);
    let b_lead = find(&b_tokens, &is_lead);
    let same_lead = a_lead == b_lead;
    let mut out: Vec<String> = Vec::new();
    if let Some(valid) = find(&a_tokens, &is_valid) {
        out.push(valid);
    }
    if same_lead {
        if let Some(lead) = a_lead.clone() {
            out.push(lead);
        }
    }
    let run_token = |label: &str, tokens: &[String], lead: &Option<String>| {
        let mut parts = vec![label.to_string()];
        if let Some(init) = find(tokens, &is_init) {
            parts.push(init);
        }
        if !same_lead {
            if let Some(lead) = lead {
                parts.push(lead.clone());
            }
        }
        parts.join(", ")
    };
    out.push(format!("A: {}", run_token(&labels.a, &a_tokens, &a_lead)));
    out.push(format!("B: {}", run_token(&labels.b, &b_tokens, &b_lead)));
    for token in &a_tokens {
        if is_init(token) || is_valid(token) || is_lead(token) {
            continue;
        }
        out.push(token.clone());
    }
    out.join(" | ")
}

/// The difference request: run A's request with its field replaced by
/// A minus B, the zero-centred bar, the difference title and metadata, and
/// no overlays.  Returns the request and the bar's half range, step and rule.
pub fn difference_request(
    a: &MapRenderRequest,
    b: &CapturedPanel,
    product_key: &str,
    labels: &DifferenceLabels,
    table: &DifferenceTable,
) -> Result<(MapRenderRequest, f64, f64, RangeRule), RustwxRenderError> {
    if a.rgba_grid.is_some() || b.rgb {
        return Err(RustwxRenderError::Difference(format!(
            "{product_key} is drawn from an RGB image, which has no value to subtract"
        )));
    }
    if a.legend.mode == LegendMode::Categories || b.categories {
        return Err(RustwxRenderError::Difference(format!(
            "{product_key} draws category codes, and the difference of two codes is not a \
             quantity"
        )));
    }
    let companion_fill = a.difference_field.is_some();
    if companion_fill != b.companion_fill {
        return Err(RustwxRenderError::Difference(format!(
            "{product_key} fills a companion of its own field in one run and not in the other, so \
             the two runs drew different quantities"
        )));
    }
    let a_field = differenced_field(a);
    // The floor is the drawn scale's: a companion fill's scale says nothing
    // about the product's own field, which draws no floor.
    let floor = if companion_fill { None } else { undrawn_floor(&a.scale) };
    let values = subtract_fields(a_field, &b.field, floor)?;
    let units = chrome_plan::display_units(&a_field.units);
    let (half, rule) = half_range(table, product_key, &units, &values);
    let (max_abs, defined, differing) = difference_extent(&values);
    let scale = difference_scale(table, half);
    let step = 2.0 * half / table.bands.max(2) as f64;
    // A companion fill counts as an overlay of the product's own field: the
    // title names that field (`MSLP / 10m Winds` differences MSLP), not the
    // fill it drew ([`MapRenderRequest::fill_title`]).
    let had_overlays = companion_fill
        || !a.contours.is_empty()
        || !a.contour_fills.is_empty()
        || !a.wind_barbs.is_empty()
        || !a.wind_streamlines.is_empty();
    let fill_title = if companion_fill { None } else { a.fill_title.as_deref() };
    let mut request = a.clone();
    let product_name = match &a.field.product {
        ProductKey::Named(name) => name.clone(),
    };
    request.field = a_field.clone();
    request.difference_field = None;
    request.units = a.units.map(crate::map_units::MapUnits::of_a_difference);
    // Its own product name, so a theme's colormap for the product itself
    // is not laid over the difference bar.
    request.field.product = ProductKey::Named(format!("{product_name}_difference"));
    request.field.values = values;
    request.scale = ColorScale::Discrete(scale);
    request.colorbar = true;
    request.cbar_tick_step = Some(step);
    request.legend = Default::default();
    // Stepped bands, not a smoothed ramp: densifying the palette would
    // blend the neutral bands into their neighbours, and a colour between
    // two bands reads as a difference the bar does not say.
    request.render_density = RenderDensity {
        fill: LevelDensity::default(),
        palette_multiplier: 1,
    };
    request.visual_mode = ProductVisualMode::FilledMeteorology;
    request.rgba_grid = None;
    request.contours.clear();
    request.contour_fills.clear();
    request.projected_data_polygons.clear();
    request.wind_barbs.clear();
    request.wind_streamlines.clear();
    request.title = Some(difference_title(
        a.title.as_deref(),
        fill_title,
        product_key,
        &units,
        had_overlays,
        table,
    ));
    // The extent leads the metadata row, so a narrow canvas that has to
    // shorten the row drops run A's trailing tokens, never this.
    let mut subtitle = extent_tokens(max_abs, defined, differing, &units);
    subtitle.push(difference_subtitle(
        a.subtitle_left.as_deref(),
        b.subtitle_left.as_deref(),
        labels,
    ));
    request.subtitle_left = Some(subtitle.join(" | "));
    Ok((request, half, step, rule))
}

/// The product identity of an output file: its name after the run's own
/// model, cycle and lead (`rustwx_wrf_20250315_12z_f012_d01-3km_2m_temperature`
/// is `d01-3km_2m_temperature`), so one product of two runs with different
/// starts meets under one key.
pub fn difference_key(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let bytes = stem.as_bytes();
    let mut index = 0;
    while let Some(found) = stem[index..].find("z_f") {
        let start = index + found + 3;
        let digits = bytes[start..]
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        let after = start + digits;
        if digits > 0 && bytes.get(after) == Some(&b'_') {
            return stem[after + 1..].to_string();
        }
        index = start;
    }
    stem
}

/// Where the difference of the product run A would write at `path` goes:
/// the same name with `_difference`, so it files as its own product.
pub fn difference_path(path: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let extension = path
        .extension()
        .map(|ext| ext.to_string_lossy().into_owned())
        .unwrap_or_else(|| "png".to_string());
    path.with_file_name(format!("{stem}_difference.{extension}"))
}

/// Which half of a difference run is rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DifferenceStage {
    Capture,
    Subtract,
}

struct Session {
    stage: DifferenceStage,
    labels: DifferenceLabels,
    panel_dir: Option<PathBuf>,
    captured: HashMap<String, CapturedPanel>,
    drawn: Vec<DrawnDifference>,
}

thread_local! {
    static DRAWING_STEPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// True while this thread draws a difference panel.  The dense plot styles
/// resample every palette into a smooth ramp, which blends the neutral
/// bands into their neighbours (the band just below zero came out pale
/// blue), so a difference panel keeps its stepped bands under every style.
pub(crate) fn drawing_stepped() -> bool {
    DRAWING_STEPPED.with(std::cell::Cell::get)
}

/// Whether a value of the panel lies past the low and the high end of its
/// bar: that end is drawn pointed.
pub(crate) fn past_ends(values: &[f32], levels: &[f64]) -> [bool; 2] {
    let (Some(low), Some(high)) = (levels.first(), levels.last()) else {
        return [false; 2];
    };
    let mut finite = values.iter().copied().filter(|value| value.is_finite()).map(f64::from);
    finite.try_fold([false; 2], |past, value| {
        let past = [past[0] || value < *low, past[1] || value > *high];
        if past == [true; 2] { Err(past) } else { Ok(past) }
    }).unwrap_or_else(|both| both)
}

fn draw_stepped(
    request: &MapRenderRequest,
    path: &Path,
    png_options: &PngWriteOptions,
    plot_style: StaticPlotStyle,
) -> Result<RenderSaveTiming, RustwxRenderError> {
    DRAWING_STEPPED.with(|flag| flag.set(true));
    let result = RustRenderer.save_drawn_png(request, path, png_options, plot_style);
    DRAWING_STEPPED.with(|flag| flag.set(false));
    result
}

fn session() -> &'static Mutex<Option<Session>> {
    static SESSION: OnceLock<Mutex<Option<Session>>> = OnceLock::new();
    SESSION.get_or_init(|| Mutex::new(None))
}

fn lock() -> std::sync::MutexGuard<'static, Option<Session>> {
    session().lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Start run B's pass: every product is kept, not drawn.  With a
/// `panel_dir`, both runs' own pictures are drawn as well, for a
/// three-panel sheet: run B's where its pass writes, run A's in the folder.
pub fn begin_capture(labels: DifferenceLabels, panel_dir: Option<PathBuf>) {
    *lock() = Some(Session {
        stage: DifferenceStage::Capture,
        labels,
        panel_dir,
        captured: HashMap::new(),
        drawn: Vec::new(),
    });
}

/// Start run A's pass over what run B's pass kept.
pub fn begin_subtract() -> Result<usize, RustwxRenderError> {
    let mut guard = lock();
    let session = guard.as_mut().ok_or_else(|| {
        RustwxRenderError::Difference("a difference pass started with no run B captured".into())
    })?;
    session.stage = DifferenceStage::Subtract;
    Ok(session.captured.len())
}

/// End the difference: what was drawn, and the run B products no run A
/// product met.
pub fn finish() -> (Vec<DrawnDifference>, Vec<String>) {
    match lock().take() {
        Some(session) => {
            let mut unmatched: Vec<String> = session.captured.into_keys().collect();
            unmatched.sort();
            (session.drawn, unmatched)
        }
        None => (Vec::new(), Vec::new()),
    }
}

/// The stage in progress, if any.
pub fn stage() -> Option<DifferenceStage> {
    lock().as_ref().map(|session| session.stage)
}

/// A composed multi-panel sheet in a difference run: refused by name.
pub(crate) fn refuse_composed(path: &Path) -> Option<RustwxRenderError> {
    stage().map(|_| {
        RustwxRenderError::Difference(format!(
            "{} is a sheet composed of several panels; a difference is drawn per map product",
            difference_key(path)
        ))
    })
}

/// The save path's hook.  `None` when no difference is in progress.
pub(crate) fn intercept(
    request: &MapRenderRequest,
    path: &Path,
    png_options: &PngWriteOptions,
    plot_style: StaticPlotStyle,
) -> Option<Result<RenderSaveTiming, RustwxRenderError>> {
    let (stage, labels, panel_dir) = {
        let guard = lock();
        let session = guard.as_ref()?;
        (
            session.stage,
            session.labels.clone(),
            session.panel_dir.clone(),
        )
    };
    let key = difference_key(path);
    Some(match stage {
        DifferenceStage::Capture => {
            capture(request, path, &key, panel_dir, png_options, plot_style)
        }
        DifferenceStage::Subtract => subtract(
            request,
            path,
            &key,
            &labels,
            panel_dir,
            png_options,
            plot_style,
        ),
    })
}

fn capture(
    request: &MapRenderRequest,
    path: &Path,
    key: &str,
    panel_dir: Option<PathBuf>,
    png_options: &PngWriteOptions,
    plot_style: StaticPlotStyle,
) -> Result<RenderSaveTiming, RustwxRenderError> {
    // Run B's pass writes into the caller's work folder, never the
    // delivery, and every lane reads back the file it asked for; so a
    // file is always left at `path`: run B's own picture when the run
    // panels were asked for, an empty placeholder otherwise.
    let (timing, panel) = match panel_dir {
        Some(_) => {
            let timing = RustRenderer.save_drawn_png(request, path, png_options, plot_style)?;
            (timing, Some(path.to_path_buf()))
        }
        None => {
            std::fs::write(path, b"").map_err(|source| RustwxRenderError::WriteFile {
                path: path.display().to_string(),
                source,
            })?;
            (
                RenderSaveTiming {
                    georeference_absent_reason: Some(
                        "kept as run B of a difference; nothing was drawn".to_string(),
                    ),
                    ..RenderSaveTiming::default()
                },
                None,
            )
        }
    };
    let captured = CapturedPanel::from_request(request, panel);
    if let Some(session) = lock().as_mut() {
        session.captured.insert(key.to_string(), captured);
    }
    Ok(timing)
}

fn subtract(
    request: &MapRenderRequest,
    path: &Path,
    key: &str,
    labels: &DifferenceLabels,
    panel_dir: Option<PathBuf>,
    png_options: &PngWriteOptions,
    plot_style: StaticPlotStyle,
) -> Result<RenderSaveTiming, RustwxRenderError> {
    let b = lock()
        .as_mut()
        .and_then(|session| session.captured.remove(key))
        .ok_or_else(|| {
            RustwxRenderError::Difference(format!(
                "run B drew no {key} at this valid time, so there is nothing to subtract"
            ))
        })?;
    let table = DifferenceTable::active()?;
    let (diff, half_range, step, rule) = difference_request(request, &b, key, labels, table)?;
    // Written where the lane asked, because every lane reads back the file
    // it asked for; the caller moves it to [`difference_path`] once the
    // product is reported, and `output` names where it will be.
    let a_field = differenced_field(request);
    let timing = draw_stepped(&drawn_difference(&diff, a_field, &b.field), path, png_options, plot_style)?;
    let output = difference_path(path);
    let a_panel = match panel_dir {
        Some(dir) => {
            let panel = dir.join(format!("{key}_a.png"));
            RustRenderer.save_drawn_png(request, &panel, png_options, plot_style)?;
            Some(panel)
        }
        None => None,
    };
    let (max_abs, defined_cells, differing_cells) = difference_extent(&diff.field.values);
    {
        let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab, mut sd, mut sdd) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        for ((d, x), y) in diff.field.values.iter().zip(&a_field.values).zip(&b.field.values) {
            if !d.is_finite() || !x.is_finite() || !y.is_finite() { continue; }
            let (d, x, y) = (*d as f64, *x as f64, *y as f64);
            n += 1.0; sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y; sd += d; sdd += d * d;
        }
        if n > 0.0 {
            let cov = sab / n - (sa / n) * (sb / n);
            let va = saa / n - (sa / n).powi(2);
            let vb = sbb / n - (sb / n).powi(2);
            let corr = if va > 0.0 && vb > 0.0 { cov / (va * vb).sqrt() } else { f64::NAN };
            println!("FULLSTATS	{key}	{}	{}	{:.6}	{:.6}	{:.6}	{:.6}	{:.6}	{max_abs}", a_field.units, n as u64, sd / n, (sdd / n).sqrt(), corr, sa / n, sb / n);
        }
    }
    let drawn = DrawnDifference {
        key: key.to_string(),
        output,
        a_panel,
        b_panel: b.panel.clone(),
        units: chrome_plan::display_units(&a_field.units),
        half_range,
        step,
        rule,
        defined_cells,
        differing_cells,
        max_abs,
    };
    if let Some(session) = lock().as_mut() {
        session.drawn.push(drawn);
    }
    Ok(timing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::GridShape;

    fn grid(nx: usize, ny: usize, shift: f32) -> LatLonGrid {
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                lat.push(35.0 + j as f32 * 0.03 + shift);
                lon.push(-100.0 + i as f32 * 0.03);
            }
        }
        LatLonGrid::new(GridShape::new(nx, ny).unwrap(), lat, lon).unwrap()
    }

    fn field(grid: LatLonGrid, units: &str, values: Vec<f32>) -> Field2D {
        Field2D::new(ProductKey::Named("t2".into()), units, grid, values).unwrap()
    }

    fn ramp(n: usize) -> Vec<f32> {
        (0..n).map(|index| 250.0 + (index % 37) as f32 * 0.7).collect()
    }

    #[test]
    fn the_table_parses_and_its_colours_are_one_per_band() {
        let table = DifferenceTable::builtin();
        assert_eq!(table.colors.len(), table.bands);
        assert!(table.neutral_bands < table.bands);
        for hex in &table.colors {
            crate::theme::parse_color(hex).expect("table colour");
        }
        for row in &table.rows {
            assert!(row.half_range > 0.0, "{row:?}");
        }
        assert_eq!(difference_scale(table, 10.0).colors.len(), table.bands);
    }

    #[test]
    fn identical_runs_give_an_all_zero_field_and_a_zero_centred_bar() {
        let values = ramp(12 * 9);
        let a = field(grid(12, 9, 0.0), "K", values.clone());
        let b = field(grid(12, 9, 0.0), "K", values);
        let diff = subtract_fields(&a, &b, None).unwrap();
        assert!(diff.iter().all(|value| *value == 0.0));
        let table = DifferenceTable::builtin();
        let (half, rule) = half_range(table, "d01-3km_unlisted_product", "K", &diff);
        assert_eq!(rule, RangeRule::NoDifference);
        let scale = difference_scale(table, half);
        let levels = &scale.levels;
        assert_eq!(levels.len(), table.bands + 1);
        assert_eq!(levels[table.bands / 2], 0.0, "zero is the middle edge");
        for (low, high) in levels.iter().zip(levels.iter().rev()) {
            assert_eq!(*low, -*high, "the bar is symmetric about zero");
        }
        assert_eq!(scale.extend, ExtendMode::Both);
        // The two bands either side of zero are one neutral colour.
        let mid = table.bands / 2;
        assert_eq!(scale.colors[mid - 1], scale.colors[mid]);
        assert_ne!(scale.colors[mid - 2], scale.colors[mid - 1]);
    }

    #[test]
    fn a_known_offset_gives_that_offset_everywhere() {
        let values = ramp(10 * 8);
        let a = field(grid(10, 8, 0.0), "K", values.iter().map(|v| v + 1.5).collect());
        let b = field(grid(10, 8, 0.0), "K", values);
        let diff = subtract_fields(&a, &b, None).unwrap();
        assert!(diff.iter().all(|value| (value - 1.5).abs() < 1.0e-4), "{diff:?}");
        let reverse = subtract_fields(&b, &a, None).unwrap();
        assert!(reverse.iter().all(|value| (value + 1.5).abs() < 1.0e-4));
        // No table row: the 99th percentile, 1.5, over 5 half-bands is a
        // 0.3 step, rounded up to 0.5, so the bar spans -2.5 to 2.5.
        let (half, rule) = half_range(DifferenceTable::builtin(), "x_unlisted", "K", &diff);
        assert!(matches!(rule, RangeRule::Percentile { .. }), "{rule:?}");
        assert!((half - 2.5).abs() < 1.0e-9, "{half}");
    }

    #[test]
    fn mismatched_grids_are_refused_by_name() {
        let a = field(grid(10, 8, 0.0), "K", ramp(80));
        let b = field(grid(8, 10, 0.0), "K", ramp(80));
        let err = subtract_fields(&a, &b, None).unwrap_err().to_string();
        assert!(err.contains("10x8") && err.contains("8x10"), "{err}");
        assert!(err.contains("never regridded"), "{err}");
        let shifted = field(grid(10, 8, 0.05), "K", ramp(80));
        let err = subtract_fields(&a, &shifted, None).unwrap_err().to_string();
        assert!(err.contains("not one grid"), "{err}");
        let units = field(grid(10, 8, 0.0), "degF", ramp(80));
        let err = subtract_fields(&a, &units, None).unwrap_err().to_string();
        assert!(err.contains("one unit"), "{err}");
    }

    #[test]
    fn values_below_the_floor_difference_as_the_floor_and_empty_in_both_is_undrawn() {
        let g = grid(3, 1, 0.0);
        let a = field(g.clone(), "dBZ", vec![-30.0, 40.0, 20.0]);
        let b = field(g, "dBZ", vec![-20.0, -35.0, 25.0]);
        let diff = subtract_fields(&a, &b, Some(5.0)).unwrap();
        assert!(diff[0].is_nan(), "no echo in either run is undrawn");
        assert_eq!(diff[1], 35.0, "echo against no echo is echo minus the floor");
        assert_eq!(diff[2], -5.0);
    }

    #[test]
    fn a_table_row_fixes_the_range_for_its_product_and_units_only() {
        let table = DifferenceTable::builtin();
        // 3 °F leaves the +/-10 °F bar's neutral bands, so the table bar stands.
        let values = vec![3.0f32; 4];
        let (half, rule) = half_range(table, "d01-3km_2m_temperature", "°F", &values);
        assert_eq!((half, rule), (10.0, RangeRule::Table));
        // Same product in a unit the table does not list: the percentile rule.
        let (_, rule) = half_range(table, "d01-3km_2m_temperature", "furlongs", &values);
        assert!(matches!(rule, RangeRule::Percentile { .. }));
        // Identical runs keep the table bar: there is nothing to hide.
        let (half, rule) = half_range(table, "d01-3km_2m_temperature", "°F", &[0.0f32; 4]);
        assert_eq!((half, rule), (10.0, RangeRule::Table));
        // A longer product name that merely ends in a listed one's tail.
        assert!(table.row_for("d01-3km_x2m_temperature", "°F").is_none());
    }

    #[test]
    fn a_difference_inside_the_table_bars_neutral_bands_gets_a_fitted_bar() {
        // The reproduced case: run B 0.5 K warmer at 2 m, so A minus B is
        // -0.9 °F on every cell.  The table's +/-10 °F bar has neutral bands
        // reaching 2 °F, so it drew a blank map.
        let table = DifferenceTable::builtin();
        assert!((table.neutral_reach(10.0) - 2.0).abs() < 1.0e-12);
        let values = vec![-0.9f32; 8000];
        let (half, rule) = half_range(table, "d01-12km_2m_temperature", "°F", &values);
        assert!((half - 1.0).abs() < 1.0e-9, "{half}");
        assert!(
            matches!(&rule, RangeRule::Adaptive { table, fitted }
                if *table == 10.0 && matches!(**fitted, RangeRule::Percentile { .. })),
            "{rule:?}"
        );
        assert!(!rule.describe().contains(' '), "{}", rule.describe());
        // On the fitted bar the difference is past the neutral bands.
        assert!(0.9 > table.neutral_reach(half));
        // A difference the table bar already shows keeps the table bar.
        let visible = vec![3.0f32; 8000];
        let (half, rule) = half_range(table, "d01-12km_2m_temperature", "°F", &visible);
        assert_eq!((half, rule), (10.0, RangeRule::Table));
        // One cell past the neutral reach does not keep the table bar when
        // every other differing cell is inside it (2.9.1 verify: 7,999 cells
        // at -0.9 °F and one at 3.6 °F were drawn white but for that one cell).
        let mut outlier = values.clone();
        outlier[17] = 3.6;
        let (half, rule) = half_range(table, "d01-12km_2m_temperature", "°F", &outlier);
        assert!(matches!(rule, RangeRule::Adaptive { .. }), "{rule:?}");
        assert!(0.9 > table.neutral_reach(half), "{half}");
        // Reflectivity: nothing past the 10 dBZ edge of the +/-50 dBZ bar's
        // neutral bands, so the bar is fitted.
        let (half, rule) = half_range(table, "composite_reflectivity", "dBZ", &[0.0, 4.0, -10.0]);
        assert!(matches!(rule, RangeRule::Adaptive { .. }), "{rule:?}");
        assert!(half < 50.0);
        // A caller's row marked fixed is the bar of every frame.
        let own = DifferenceTable::overlaid(
            r#"{"rows": [{"product": "var_mslp", "units": "hPa", "half_range": 1.5, "fixed": true}]}"#,
        )
        .unwrap();
        for frame in [[0.02f32; 4], [0.4; 4], [9.0; 4]] {
            let (half, rule) = half_range(&own, "hex60km_var_mslp", "hPa", &frame);
            assert_eq!((half, rule), (1.5, RangeRule::Table));
        }
    }

    /// WHAT BREAKAGE THIS PREVENTS (gate law): a band's colour was looked up
    /// by its edge's position along the scale. On a +/-1.5 hPa bar the edges
    /// fall just under a multiple of a tenth, the bands below zero took the
    /// colour of the band before, and no difference was drawn pale blue.
    #[test]
    fn every_band_of_a_difference_bar_has_its_own_colour_at_any_range() {
        let table = DifferenceTable::builtin();
        let bands: Vec<crate::Rgba> = table.band_colors().into_iter().map(Into::into).collect();
        for step in [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0] {
            for power in [0.01, 0.1, 1.0, 10.0] {
                let half = step * power;
                let mut request = MapRenderRequest::new(
                    field(grid(3, 3, 0.0), "hPa", vec![(half * 1.2) as f32; 9]),
                    ColorScale::Discrete(difference_scale(table, half)),
                );
                request.render_density =
                    RenderDensity { fill: LevelDensity::default(), palette_multiplier: 1 };
                for style in [StaticPlotStyle::OperationalFast, StaticPlotStyle::OperationalQuality2x] {
                    DRAWING_STEPPED.with(|flag| flag.set(true));
                    let cmap = crate::fill_colormap(&request, false, style);
                    DRAWING_STEPPED.with(|flag| flag.set(false));
                    assert_eq!(cmap.colors, bands, "+/-{half}");
                    assert_eq!(cmap.legend_colors, bands, "+/-{half}");
                    assert_eq!(cmap.levels, cmap.legend_levels, "+/-{half}");
                    assert_eq!(cmap.pointed, [false, true], "+/-{half}");
                }
            }
        }
    }

    #[test]
    fn a_frame_between_whole_hours_keeps_its_products_row_and_title() {
        let table = DifferenceTable::builtin();
        let values = [12.0f32; 4];
        let hour = difference_key(Path::new("/o/rustwx_wrf_20140215_0z_f001_d01-3km_2m_temperature.png"));
        let between = difference_key(Path::new(
            "/o/rustwx_wrf_20140215_0z_f000_d01-3km_2m_temperature_valid_20140215_000200z_lead_000h02m00s.png",
        ));
        assert_ne!(hour, between);
        for key in [&hour, &between] {
            assert_eq!(half_range(table, key, "°F", &values), (10.0, RangeRule::Table), "{key}");
        }
        for row in &table.titles {
            let key = format!("d01-3km_{}_valid_20140215_000200z_lead_000h02m00s", row.product);
            assert_eq!(table.title_for(&key), Some(row.title.as_str()), "{key}");
        }
        assert_eq!(untimed_key("d01_valid_rain"), "d01_valid_rain");
    }

    #[test]
    fn a_bar_is_pointed_at_the_end_a_value_lies_past() {
        let levels = [-1.5, 0.0, 1.5];
        assert_eq!(past_ends(&[f32::NAN, -1.5, 1.5], &levels), [false, false]);
        assert_eq!(past_ends(&[0.2, -1.6, f32::NAN], &levels), [true, false]);
        assert_eq!(past_ends(&[2.0, 0.0], &levels), [false, true]);
        assert_eq!(past_ends(&[2.0, -2.0, 0.0], &levels), [true, true]);
        assert_eq!(past_ends(&[2.0], &[]), [false, false]);
    }

    #[test]
    fn a_few_differing_cells_are_drawn_when_the_percentile_is_zero() {
        // 3 of 1000 cells differ by about one unit in the last place: the
        // 99th percentile is zero, which used to report no difference.
        let mut values = vec![0.0f32; 1000];
        values[3] = 3.0e-5;
        values[500] = -1.5e-5;
        values[999] = 1.0e-5;
        let table = DifferenceTable::builtin();
        let (half, rule) = half_range(table, "x_unlisted", "K", &values);
        assert_eq!(rule, RangeRule::Maximum { observed: f64::from(3.0e-5f32) });
        assert!(half >= 3.0e-5 && half <= 1.0e-4, "{half}");
        assert!(f64::from(3.0e-5f32) > table.neutral_reach(half));
        let (max_abs, defined, differing) = difference_extent(&values);
        assert_eq!((defined, differing), (1000, 3));
        assert_eq!(
            extent_tokens(max_abs, defined, differing, "K"),
            vec!["max abs diff 3.00e-5 K".to_string(), "3 of 1000 cells differ".to_string()]
        );
        assert_eq!(
            extent_tokens(0.0, 1000, 0, "K"),
            vec!["identical on all 1000 cells".to_string()]
        );
        assert_eq!(magnitude_label(0.9), "0.900");
        assert_eq!(magnitude_label(12.345), "12.3");
        assert_eq!(magnitude_label(1234.4), "1234");
    }

    #[test]
    fn the_table_setting_is_builtin_auto_or_a_file_and_a_bad_one_is_refused() {
        let builtin = DifferenceTable::builtin();
        let table = DifferenceTable::from_setting("").unwrap();
        assert_eq!(table.rows.len(), builtin.rows.len());
        let auto = DifferenceTable::from_setting("auto").unwrap();
        assert!(auto.rows.is_empty());
        let (_, rule) = half_range(&auto, "d01-3km_2m_temperature", "°F", &[3.0f32; 4]);
        assert!(matches!(rule, RangeRule::Percentile { .. }), "{rule:?}");
        let own = DifferenceTable::overlaid(
            r#"{"rows": [{"product": "2m_temperature", "units": "°F", "half_range": 1}]}"#,
        )
        .unwrap();
        assert_eq!(own.rows.len(), 1);
        assert_eq!(own.bands, builtin.bands, "keys the file leaves out keep the built-in value");
        let (half, rule) = half_range(&own, "d01-3km_2m_temperature", "°F", &[0.5f32; 4]);
        assert_eq!((half, rule), (1.0, RangeRule::Table));
        for bad in [
            "[]",
            "not json",
            r#"{"bands": 1}"#,
            r#"{"neutral_bands": 10}"#,
            r#"{"rows": [{"product": "x", "units": "K", "half_range": 0}]}"#,
        ] {
            assert!(DifferenceTable::overlaid(bad).is_err(), "{bad}");
        }
        let err = DifferenceTable::from_setting("/no/such/difference-table.json").unwrap_err();
        assert!(err.contains(DIFFERENCE_TABLE_ENV) && err.contains("cannot read"), "{err}");
    }

    #[test]
    fn the_key_drops_the_run_and_keeps_the_product() {
        let path = Path::new("/o/rustwx_wrf_20250315_12z_f012_d01-3km_2m_temperature.png");
        assert_eq!(difference_key(path), "d01-3km_2m_temperature");
        let other = Path::new("/o/rustwx_wrf_20250316_0z_f000_d01-3km_2m_temperature.png");
        assert_eq!(difference_key(other), difference_key(path));
        assert_eq!(
            difference_path(path),
            Path::new("/o/rustwx_wrf_20250315_12z_f012_d01-3km_2m_temperature_difference.png")
        );
    }

    #[test]
    fn the_title_says_a_minus_b_with_units_and_the_metadata_names_both_runs() {
        let table = DifferenceTable::builtin();
        let title =
            difference_title(Some("2m AGL Temperature (d01 3 km)"), None, "k", "°F", false, table);
        assert_eq!(title, "2m AGL Temperature difference (°F), A minus B (d01 3 km)");
        // Overlays are not differenced, so the title names the filled field
        // only: by the table's row, by what the map says it fills, or by the
        // part before ` / `.
        let wind = difference_title(
            Some("10m AGL Wind Speed and Direction (d01 3 km)"),
            None,
            "d01-3km_10m_wind_speed_and_direction",
            "kt",
            true,
            table,
        );
        assert_eq!(wind, "10m AGL Wind Speed difference (kt), A minus B (d01 3 km)");
        let uh = difference_title(Some("Composite Reflectivity / UH"), None, "cref_uh", "dBZ", true, table);
        assert_eq!(uh, "Composite Reflectivity difference (dBZ), A minus B");
        for had_overlays in [true, false] {
            let mslp = difference_title(Some("MSLP / 10m Winds (d01 3 km)"), Some("10m AGL Wind Speed"),
                "d01-3km_mslp_10m_winds", "kt", had_overlays, table);
            assert_eq!(mslp, "10m AGL Wind Speed difference (kt), A minus B (d01 3 km)");
        }
        let plain = difference_title(Some("A / B ratio"), None, "ratio", "", false, table);
        assert_eq!(plain, "A / B ratio difference, A minus B");
        let labels = DifferenceLabels {
            a: "IFS start".into(),
            b: "GFS start".into(),
        };
        let meta = difference_subtitle(
            Some("Init 03/15 12Z | F012 | Valid 03/16 00Z | WRF"),
            Some("Init 03/15 12Z | F012 | Valid 03/16 00Z | WRF"),
            &labels,
        );
        assert_eq!(
            meta,
            "Valid 03/16 00Z | F012 | A: IFS start, Init 03/15 12Z | B: GFS start, Init 03/15 12Z | WRF"
        );
        let staggered = difference_subtitle(
            Some("Init 03/15 12Z | F012 | Valid 03/16 00Z"),
            Some("Init 03/15 18Z | F006 | Valid 03/16 00Z"),
            &labels,
        );
        assert!(staggered.contains("A: IFS start, Init 03/15 12Z, F012"), "{staggered}");
        assert!(staggered.contains("B: GFS start, Init 03/15 18Z, F006"), "{staggered}");
    }

    #[test]
    fn a_cell_below_the_floor_in_both_runs_is_drawn_as_no_difference_and_off_the_mesh_stays_empty() {
        let g = grid(4, 1, 0.0);
        // Cell 0 has no echo in either run; cell 1 has echo in one run; cell 2 is off the
        // mesh in run B; cell 3 has echo in both.
        let a = field(g.clone(), "dBZ", vec![-30.0, 40.0, 20.0, 30.0]);
        let b = field(g, "dBZ", vec![-35.0, -20.0, f32::NAN, 25.0]);
        let mut diff = MapRenderRequest::new(a.clone(), ColorScale::Discrete(difference_scale(DifferenceTable::builtin(), 50.0)));
        diff.field.values = subtract_fields(&a, &b, Some(5.0)).unwrap();
        // The extent counts the cells a run draws.
        assert_eq!(difference_extent(&diff.field.values), (35.0, 2, 2));
        let drawn = drawn_difference(&diff, &a, &b);
        assert_eq!(drawn.field.values[0], 0.0, "no echo in either run is drawn as no difference");
        assert_eq!(drawn.field.values[1], 35.0);
        assert!(drawn.field.values[2].is_nan(), "off the mesh stays empty: it is the domain's edge");
        assert_eq!(drawn.field.values[3], 5.0);
    }

    /// One run's `MSLP / 10m Winds` request as the direct path builds it in
    /// a difference: the companion wind speed filled (kt), MSLP contoured
    /// and carried as the field the difference subtracts (hPa), barbs, and
    /// a translucent fill under the contours.
    fn mslp_winds_request(mslp_hpa: f32, wind_kt: f32) -> MapRenderRequest {
        let g = grid(6, 5, 0.0);
        let cells = 30;
        let mut request = MapRenderRequest::new(
            field(g.clone(), "kt", vec![wind_kt; cells]),
            ColorScale::Discrete(DiscreteColorScale {
                levels: vec![10.0, 20.0, 30.0, 40.0],
                colors: vec![Color::BLACK; 3],
                extend: ExtendMode::Max,
                mask_below: Some(10.0),
            }),
        );
        request.title = Some("MSLP / 10m Winds".into());
        request.contours.push(crate::request::ContourLayer {
            data: vec![mslp_hpa; cells],
            levels: vec![1000.0, 1004.0],
            color: Color::BLACK,
            width: 1,
            labels: true,
            show_extrema: false,
            pattern: Default::default(),
            major_every: None,
            major_width: None, rules: None,
        });
        request.contour_fills.push(crate::request::ContourFillLayer {
            data: vec![mslp_hpa; cells],
            levels: vec![1000.0],
            colors: vec![Color::BLACK],
        });
        request.difference_field = Some(field(g, "hPa", vec![mslp_hpa; cells]));
        request
    }

    #[test]
    fn a_companion_fill_is_differenced_on_the_products_own_field_with_its_units_and_title() {
        // The reproduced case: run A's pressure 3 hPa higher, the wind the
        // same.  The difference drew the wind: no differing cell, "kt", and a
        // title that said MSLP.
        let table = DifferenceTable::builtin();
        let a = mslp_winds_request(1013.0, 25.0);
        let b = CapturedPanel::from_request(&mslp_winds_request(1010.0, 25.0), None);
        assert!(b.companion_fill);
        assert_eq!(b.field.units, "hPa");
        let (diff, _, _, _) =
            difference_request(&a, &b, "d01-60km_mslp_10m_winds", &DifferenceLabels::default(), table)
                .unwrap();
        assert_eq!(diff.field.units, "hPa");
        assert!(diff.field.values.iter().all(|value| (value - 3.0).abs() < 1.0e-4), "{:?}", diff.field.values);
        assert_eq!(diff.title.as_deref(), Some("MSLP difference (hPa), A minus B"));
        assert!(diff.difference_field.is_none());
        // Every overlay of run A is left out of the difference.
        assert!(diff.contours.is_empty() && diff.contour_fills.is_empty() && diff.wind_barbs.is_empty());
        assert!(diff.projected_data_polygons.is_empty());
        // The wind scale's 10 kt floor is not applied to pressure.
        assert!(diff.field.values.iter().all(|value| value.is_finite()));
        // A run that drew the product without the companion fill drew another quantity.
        let mut plain = mslp_winds_request(1010.0, 25.0);
        plain.difference_field = None;
        let err = difference_request(
            &a,
            &CapturedPanel::from_request(&plain, None),
            "d01-60km_mslp_10m_winds",
            &DifferenceLabels::default(),
            table,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("companion"), "{err}");
    }
}
