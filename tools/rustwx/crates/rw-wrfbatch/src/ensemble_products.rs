//! Resident ensemble probability planes, read without member histories.
//!
//! The producer has already reduced the resident member roster on the GPU.
//! This reader validates that contract and passes each aggregate plane through
//! the same production panel renderer and probability scale as `rw_ensbatch`.

use std::{path::{Path, PathBuf}, time::Instant, io::{BufWriter, Write}};
use netcrust::File;
use rayon::prelude::*;
use rustwx_core::GridProjection;
use rustwx_products::viewer::{StoreVariableStyle, UnitConvert};
use rustwx_render::{ContourLayer, LegendControls, LegendMode, LevelDensity, RenderDensity, advisory};
use crate::{ensemble_look::{Reach, limit_words, member_lines_words, paintball_areas, quiet_note, spread_look, value_legend},
            panel::{PanelRequest, layout_path, render_panel_chance, render_panel_keyed, render_panel_values, safe_component},
            scales};

pub const ABI: &str = "gpuwm-rw-wrfbatch-resident-ensemble-v2\tCDF5\tmean\tspread\tmin\tmax\tprobability\tpaintball\tpostage\tfraction\ttyped-diagnostic\ts2s-window\tglobal-ensemble-projection\tnmep\tnmep-cpu\tlpmm\tpercentile\tRENDERED\tFAILED";
const CONTRACT: &str = "gpuwm-resident-ensemble-products.v1";
/// The byte marker a site worker finds inside a built rw_wrfbatch to know it draws and reduces ensemble percentiles
/// (the `percentile` token of [`ABI`] says the same to a caller that runs it). Kept by its use in `try_cli`.
pub const PERCENTILE_MARKER: &str = "gpuwm.ensemble-percentile.v1";
/// What `<field>_members` says it is (`ensemble_product`) when it is there for the members' lines and no stamps were
/// asked for.
const SPAGHETTI_SOURCE: &str = "spaghetti_source";

fn attr(file: &File, name: &str) -> Result<String, String> {
    file.attribute(name).and_then(|v| v.as_string().map(str::to_string))
        .ok_or_else(|| format!("ensemble product is missing string attribute {name}"))
}

fn shaped(file: &File, name: &str, expected: &[usize]) -> Result<Vec<f32>, String> {
    let variable = file.variable(name).ok_or_else(|| format!("missing variable {name}"))?;
    let names: Vec<&str> = variable.dimensions().iter().map(|d| d.name()).collect();
    let threshold_dimension = name.strip_suffix("_probability").map(|f| format!("{f}_threshold"));
    let wanted = if let Some(ref threshold) = threshold_dimension {
        vec![threshold.as_str(), "south_north", "west_east"]
    } else { vec!["south_north", "west_east"] };
    if names != wanted {
        return Err(format!("{name} has dimensions {names:?}, expected {wanted:?}; equal square extents do not permit transposition"));
    }
    let array = file.read_array_f64(name).map_err(|e| format!("read {name}: {e}"))?;
    if array.shape() != expected {
        return Err(format!("{name} has shape {:?}, expected {expected:?}; dimensions cannot be interchanged", array.shape()));
    }
    Ok(array.values().iter().map(|&v| v as f32).collect())
}

// S2S window means and anomalies have declared units and fixed comparison
// scales. The generic 0..100 fallback would hide every height/MSLP mean.
fn s2s_scale(field: &str, kind: &str) -> Option<rustwx_render::ColorScale> {
    let anomaly = field.ends_with("_anomaly");
    let base = field.strip_suffix("_anomaly").unwrap_or(field);
    let (low, high, delta, spread) = match base {
        "temperature2" => (240.0, 320.0, 10.0, 10.0),
        "precipitation_rate" | "freezing_rain_rate" => (0.0, 10.0, 5.0, 5.0),
        "z500" => (4500.0, 6200.0, 300.0, 150.0),
        "mslp" => (960.0, 1040.0, 20.0, 15.0),
        _ => return None,
    };
    if kind == "spread" { return Some(scales::spread_ladder(spread, spread / 10.0)); }
    if anomaly {
        use rustwx_render::difference::{difference_scale, DifferenceTable};
        return Some(rustwx_render::ColorScale::Discrete(difference_scale(DifferenceTable::builtin(), delta)));
    }
    if base == "temperature2" { return None; } // canonical operational temperature palette
    let mut scale = scales::spread_scale(high - low);
    if let rustwx_render::ColorScale::Discrete(ref mut ladder) = scale {
        for level in &mut ladder.levels { *level += low; }
        ladder.extend = rustwx_render::ExtendMode::Both;
    }
    Some(scale)
}


/// How one map's values are drawn: the colours, the bar beside the map and the step of the bar's numbers (`None`: the
/// renderer's own round step).
#[derive(Clone)]
struct Look { scale: rustwx_render::ColorScale, legend: LegendControls, tick: Option<f64> }

/// One stored plane as its map draws it: the turn into the map's units, those units, and its look.
struct Drawn { convert: UnitConvert, units: String, look: Look }

/// A map of the values of `field` (stored in `units`) themselves: the mean, minimum, maximum, matched mean, percentile
/// and each member's stamp. The single run's classes, units and bar wherever a single run draws the field. `seasonal`
/// marks the window means of a seasonal run, which have ladders of their own.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): the freezing rain rate was drawn on the spread ramp, 0 to
/// 10 mm/h with nothing left clear, so a map with no freezing rain was black and 0.5 mm/h, which is most freezing rain,
/// was the same black. It takes the ice amounts' classes, in inches or millimetres an hour, clear under the first.
fn value_map(field: &str, units: &str, seasonal: bool, style: Option<&StoreVariableStyle>) -> Drawn {
    let smooth = value_legend(None);
    if let Some(amount) = winter_amount_presentation(field) {
        return Drawn { convert: amount.convert, units: amount.display_units,
                       look: Look { scale: amount.scale, legend: amount.legend, tick: None } };
    }
    let rate = field == "freezing_rain_rate" && !seasonal;
    if is_ice(field) || rate {
        let (convert, mut shown) = ice_units();
        if rate { shown.push_str("/h"); }
        return Drawn { convert, units: shown, look: Look { scale: ice_scale(), legend: ice_legend(), tick: None } };
    }
    if seasonal || matches!(field, "mslp" | "z500") {
        if let Some(scale) = s2s_scale(field, "mean") {
            let legend = if field.ends_with("_anomaly") { STEPPED } else { smooth };
            return Drawn { convert: UnitConvert::None, units: units.to_string(), look: Look { scale, legend, tick: None } };
        }
    }
    if let Some(style) = style {
        return Drawn { convert: style.convert, units: style.display_units.clone(),
                       look: Look { scale: style.scale.clone(), legend: value_legend(Some(style)), tick: None } };
    }
    let (scale, legend) = if is_ptype(field) || units == "1" { (scales::probability_scale(), scales::FLAT_STEPS) }
        else { (scales::spread_scale(depth_top(field).unwrap_or(100.0)), smooth) };
    let shown = if is_ptype(field) { "fraction" } else { units };
    Drawn { convert: UnitConvert::None, units: shown.to_string(), look: Look { scale, legend, tick: None } }
}

/// The look of a sea-level pressure map that holds a pressure under the bar's lower end (960 hPa): the bar goes on down,
/// 40 hPa at a time and at most to 840 hPa. Every other map keeps its look.
///
/// THE BREAKAGE THIS PREVENTS (24 Dec 2026, a typhoon of 932 hPa in three GFS members): everything under 960 hPa, an
/// eighth of the map, was one black disc, and the depth of the storm could not be read.
fn down_to_the_lowest_pressure(mut look: Look, field: &str, seasonal: bool, values: &[f32]) -> Look {
    if field != "mslp" || seasonal { return look; }
    let lowest = values.iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min) as f64;
    if let rustwx_render::ColorScale::Discrete(ref mut ladder) = look.scale {
        if let (Some(&low), Some(&high)) = (ladder.levels.first(), ladder.levels.last()) {
            if lowest < low {
                let longer = 1.0 + 40.0 * ((low - lowest) / 40.0).ceil().min(3.0) / (high - low);
                for level in &mut ladder.levels { *level = high - (high - *level) * longer; }
            }
        }
    }
    look
}

/// The map of the spread of `field`: the spread turned into the mean map's units (`f32`: the factor), those units, and
/// its look. A spread of an amount is an amount and wears the amount's own classes; every other spread wears a ladder
/// of its own ([`spread_look`]).
fn spread_map(field: &str, units: &str, seasonal: bool, style: Option<&StoreVariableStyle>) -> (f32, String, Look) {
    if winter_amount_presentation(field).is_some() || (field == "freezing_rain_rate" && !seasonal)
        || (spread_as_amount(field) && style.is_some()) {
        // Amounts turn by a factor alone, so a spread turns as a value does.
        let drawn = value_map(field, units, seasonal, style);
        return (drawn.convert.apply(1.0), drawn.units, drawn.look);
    }
    if is_ice(field) {
        let (convert, shown) = ice_units();
        let top = if metric_maps() { 12.5 } else { 0.5 };
        return (convert.apply(1.0), shown,
                Look { scale: scales::spread_ladder(top, top / 10.0), legend: scales::FLAT_STEPS, tick: Some(top / 5.0) });
    }
    if seasonal {
        if let Some(scale) = s2s_scale(field, "spread") {
            return (1.0, units.to_string(), Look { scale, legend: scales::FLAT_STEPS, tick: None });
        }
    }
    let look = spread_look(field, units, style);
    (look.factor, look.units, Look { scale: look.scale, legend: scales::FLAT_STEPS, tick: Some(look.tick) })
}

/// The bar of a seasonal anomaly: bands on either side of a neutral one.
const STEPPED: LegendControls = LegendControls { density: LevelDensity { multiplier: 1, min_source_level_count: usize::MAX }, mode: LegendMode::Stepped };

fn is_ice(field: &str) -> bool {
    matches!(field, "ice_accretion" | "ice_accretion_horizontal")
}
/// Snow depths (mm of snow) drawn in inches on the single run's snowfall colours.
fn is_snow_depth(field: &str) -> bool {
    matches!(field, "snow_10to1_total" | "snow_kuchera_total" | "snow_nbm_total" | "snow_model_total" | "snow_depth"
        | "snow_10to1_24h" | "snow_kuchera_24h" | "snow_nbm_24h" | "snow_model_24h" | "snow_depth_change")
}
/// Liquid amounts by type (mm) drawn in inches on the precipitation colours, as rain_total is.
/// The rain totals drawn on the total-precipitation scale and bar.
pub fn is_rain_total(field: &str) -> bool {
    matches!(field, "rain_total" | "qpf_24h" | "qpf_48h")
}

fn is_liquid_by_type(field: &str) -> bool {
    matches!(field, "snow_liquid_total" | "ice_pellets_total" | "rain_liquid_total" | "freezing_rain_total")
}
/// The winter amounts this ensemble change added (snowfall since the start at 10:1, Kuchera, NBM ratio and model
/// snow, snow depth, snow, sleet and rain liquid): drawn at whole hours of the run ([`on_the_hour`]), not at every saved
/// frame.
/// THE BREAKAGE THIS PREVENTS (winter products check r1, 24 Nov 2026): drawn at all four 15-minute frames of an hour they
/// were about 1,900 of the run's 4,800 maps (HRRR 3 Feb 2022 06Z, 2 members, 3 h, against 2,913 before) and the
/// product stage took 74% longer; a total since the start read at a quarter past the hour says nothing the hour's
/// does not. The type chances (instantaneous) and freezing rain (drawn every frame before this change) keep every
/// frame.
fn is_hourly_winter_amount(field: &str) -> bool {
    is_snow_depth(field) || matches!(field, "snow_liquid_total" | "ice_pellets_total" | "rain_liquid_total")
}
/// Whether a frame is a whole number of hours after the totals' start (`totals_since`); on the clock's hour when the
/// file names no start. A time that is not a stamp ("week 3") counts as one.
/// THE BREAKAGE THIS PREVENTS (23 Dec 2026): a run from 21:30 has its hours at 22:30 and 23:30, and by the clock's hour
/// no winter amount of it was ever drawn.
fn on_the_hour(valid: &str, since: Option<&str>) -> bool {
    let minutes = |text: &str| Stamp::read(text).map(|stamp| stamp.minutes);
    minutes(valid).is_none_or(|now| (now - since.and_then(minutes).unwrap_or(0)).rem_euclid(60) == 0)
}
/// A member's precipitation type at the valid time (0/1): its mean is the chance.
fn is_ptype(field: &str) -> bool {
    matches!(field, "ptype_snow" | "ptype_ice_pellets" | "ptype_freezing_rain" | "ptype_rain")
}
/// The ice ladder (0.01-2 in): the single run's sleet and freezing-rain recipe's colours (RenderStyle::WeatherIceLiquid,
/// one definition in rustwx-products), for the FRAM ice maps and the freezing rain rate too.
pub(crate) fn ice_scale() -> rustwx_render::ColorScale {
    rustwx_products::direct::amount_presentation("freezing_rain_accumulation")
        .expect("the freezing-rain recipe is an amount drawn by class").scale
}

/// [`ice_scale`]'s bar: one listed colour a class, a number at each class break.
fn ice_legend() -> LegendControls {
    LegendControls { density: LevelDensity::default(), mode: LegendMode::Thresholds }
}

/// The turn of stored ice (mm) into the maps' unit, and that unit.
fn ice_units() -> (UnitConvert, String) {
    if metric_maps() { (UnitConvert::None, "mm".into()) } else { (UnitConvert::MmToInches, "in".into()) }
}

/// The single run's amount recipe each ensemble winter amount is drawn as (both ensemble routes: the ArWen collector's
/// fields and rw_ensbatch's), so the ensemble's mean, spread, minimum, maximum, PMM and member maps of a quantity carry
/// the single run's colour classes, flat fill and class-break bar (rustwx_products::direct::amount_presentation).
pub fn winter_amount_recipe(field: &str) -> Option<&'static str> {
    Some(match field {
        "snow_10to1_total" | "snow10_win" => "snow_10to1_window",
        "snow_kuchera_total" | "snowkuchera_win" => "snow_kuchera_window",
        "snow_nbm_total" | "snownbm_win" => "snow_nbm_window",
        "snow_model_total" | "snowfall_win" => "snowfall_window",
        "snow_depth" | "snow_depth_now" => "snow_depth_total",
        // check r3 defect 6: the single run's 24 h snowfalls and snow depth change, the same classes
        "snow_10to1_24h" => "snowfall_10to1_24h",
        "snow_kuchera_24h" => "snowfall_kuchera_24h",
        "snow_nbm_24h" => "snowfall_nbm_24h",
        "snow_model_24h" => "snowfall_explicit_24h",
        "snow_depth_change" => "snow_depth_change",
        "snow_liquid_total" => "snow_liquid_accumulation",
        "ice_pellets_total" => "ice_pellets_accumulation",
        "freezing_rain_total" => "freezing_rain_accumulation",
        "rain_liquid_total" => "rain_accumulation",
        _ => return None,
    })
}

/// [`winter_amount_recipe`]'s presentation: the single run's scale, legend, conversion (mm to inches) and units.
pub fn winter_amount_presentation(field: &str) -> Option<rustwx_products::direct::AmountPresentation> {
    rustwx_products::direct::amount_presentation(winter_amount_recipe(field)?)
}
/// Whether the maps being drawn are metric (rustwx_products::plot_design::UnitSystem).
fn metric_maps() -> bool {
    use rustwx_products::plot_design::{UnitSystem, active_unit_system};
    active_unit_system() == UnitSystem::Metric
}

/// The two units an ensemble's map of `field` (stored in `units`) is drawn in, for a theme's colour steps
/// (rustwx_products::plot_design::name_unit_pair). A plane drawn as stored shows neither and takes none.
pub fn drawn_unit_pair(field: &str, units: &str) -> Option<rustwx_render::map_units::UnitPair> {
    rustwx_products::plot_design::unit_pair_drawn(||
        Some(value_map(field, units, false, field_style(field, units).as_ref()).units))
}

/// A limit of `field` (stored in `units`) as its chance, paintball and spaghetti titles write it, in the units of the
/// field's own maps: (number, units) ([`limit_words`]).
fn threshold_display(field: &str, threshold: f64, units: &str) -> (String, String) {
    let map = value_map(field, units, false, field_style(field, units).as_ref());
    let (number, shown) = limit_words(threshold, units, Some((map.convert, map.units.as_str())));
    // A number without a unit (a parameter, a type flag) is stored in units of "1", which is no word of a title.
    (number, if units == "1" { String::new() } else { shown })
}

/// The word a map title uses for an ensemble statistic. "pmm" is a code, not a word a reader knows (an
/// ensemble map review, 11 Dec 2026): "Ensemble pmm forecast precipitation" reads "Ensemble
/// probability-matched mean ...".
fn kind_title(kind: &str) -> &str {
    match kind {
        "pmm" => "probability-matched mean",
        "lpmm" => "localized probability-matched mean",
        other => other,
    }
}

/// An observed field drawn through this path declares it in its source line ("observed: NOAA MRMS ...").
fn is_observed(source: &str) -> bool {
    source.trim_start().to_ascii_lowercase().starts_with("observed")
}

/// The hours of a rain window field. Its scale is the window's one scale on every map of that window, single run and
/// ensemble alike (rustwx_products::plot_design::qpf_window_scale: 1 h to 3 in, 3 h to 6, 6 h to 8).
fn rain_window_hours(field: &str) -> Option<u32> {
    match field { "qpf_1h" => Some(1), "qpf_3h" => Some(3), "qpf_6h" => Some(6), _ => None }
}

/// Rain amounts drawn as the single run draws them: the classes and their class-break bar (rain windows, rain totals).
fn is_rain_amount(field: &str) -> bool {
    is_rain_total(field) || rain_window_hours(field).is_some()
}

/// Cloud layer depth across 0 to -20 C (m): top of its ramp.
const DEPTH_TOP_THICK_LAYER: f64 = 8000.0;

/// Fields whose spread is drawn as an amount on the field's own classes.
fn spread_as_amount(field: &str) -> bool {
    is_rain_amount(field) || is_lightning_threat(field)
}

/// McCaul et al. (2009) lightning threat, each of its three forms: LTG1 from the graupel flux at -15 C, LTG2 from the
/// column's ice, LTG3 from both (flashes km-2 5min-1). The storm-scale lightning door reads all three from every member.
fn is_lightning_threat(field: &str) -> bool {
    matches!(field, "ltg1" | "ltg2" | "ltg3")
}

/// A depth field with no production palette: a ramp to its own top (m), not the generic 0-100.
fn depth_top(field: &str) -> Option<f64> {
    match field {
        "thick_layer" => Some(DEPTH_TOP_THICK_LAYER),
        _ => None,
    }
}

/// The line colour of each member on a paintball or spaghetti map, by its number in the run (from 1).
fn member_line_color(number: usize) -> rustwx_render::Color {
    crate::annotate::parse_color(rustwx_ensemble::member_color(number as u32))
}

/// A point exceedance probability map's title, values, units, scale and colour-bar step: plain words and percent, as
/// the neighbourhood probabilities and the site name them ("Probability of composite reflectivity >= 35 dBZ", bar
/// 0-100 %). A type flag's probability is "Chance of snow at the valid time". THE BREAKAGE THIS CLOSES (a
/// storm-scale-8 pooled run, 11 Dec 2026): the point probability still drew "P(composite reflectivity >= 35 dBZ)"
/// over a 0-1 "fraction" bar beside percent neighbourhood maps.
fn point_probability_plane(field: &str, relation: &str, threshold: &str, units: &str, fractions: &[f32])
    -> (String, Vec<f32>, String, rustwx_render::ColorScale, f64) {
    point_probability_plane_words(field, field_title(field), relation, threshold, units, fractions)
}

/// The note of a chance map that is 0 % at every point that has a chance: no member reaches the amount anywhere. `None`
/// when any point has a chance above zero or none has one at all (that map keeps the renderer's own note); a set whose
/// members do not cover the map alike says where it looked. THE BREAKAGE THIS CLOSES (a 3.0.20 ensemble gate, 21 Dec 2026): the probability of
/// 500 hPa height >= 5880 m on a day no member reached it read "No values to plot", as if the field had failed.
pub fn zero_probability_note(fractions: &[f32], members: usize, words: &str, relation: &str, threshold: &str, units: &str)
    -> Option<String> {
    let mut with_a_chance = fractions.iter().filter(|value| value.is_finite()).peekable();
    if with_a_chance.peek().is_none() || !with_a_chance.all(|value| *value == 0.0) {
        return None;
    }
    let place = if fractions.iter().all(|value| value.is_finite()) { "everywhere" }
        else { "wherever all members have a value" };
    let units = if units.is_empty() || units == "1" { String::new() } else { format!(" {units}") };
    let who = if members == 1 { "not in the member".to_string() } else { format!("in none of the {members} members") };
    let amount = if threshold.is_empty() { String::new() } else { format!(" {relation} {threshold}{units}") };
    Some(format!("0 % {place}: {words}{amount}, {who}"))
}

/// [`zero_probability_note`] of `field`: a yes/no kind of precipitation has no amount a reader knows ("snow at the valid
/// time >= 0.5"), so its note names none.
fn no_chance_note(field: &str, fractions: &[f32], members: usize, words: &str, relation: &str, threshold: &str,
                  units: &str) -> Option<String> {
    let (relation, threshold, units) = if is_ptype(field) { ("", "", "") } else { (relation, threshold, units) };
    zero_probability_note(fractions, members, words, relation, threshold, units)
}

/// [`point_probability_plane`] with the field's words given (a total names its period: [`field_words`]).
fn point_probability_plane_words(field: &str, words: &str, relation: &str, threshold: &str, units: &str,
                                 fractions: &[f32]) -> (String, Vec<f32>, String, rustwx_render::ColorScale, f64) {
    let title = if is_ptype(field) { format!("Chance of {words}") } else {
        let units = if units.is_empty() || units == "1" { String::new() } else { format!(" {units}") };
        format!("Probability of {words} {relation} {threshold}{units}")
    };
    (title, fractions.iter().map(|v| v * 100.0).collect(), "%".into(), scales::probability_percent_scale(), 10.0)
}

/// The member key of a paintball or spaghetti map: each member's label after a piece of its line, in the order of the
/// members. The renderer draws it in the colour bar's slot beside the map (rustwx_render::line_key), so it never covers
/// the map and the map keeps the control map's box and georef.
///
/// THE BREAKAGE THIS CLOSES (a 10-member HRRR ensemble, 14 Dec 2026): the key was drawn as map
/// labels at grid points near the domain's north-east corner. Once the maps showed the whole domain on the control
/// map's canvas (d01 968 x 796, map box 854 x 704 at (16, 76); d02 978 x 786, 864 x 694), "Member 1" to "Member 10"
/// sat inside the frame at its top right, over the members' outlines, beside an empty legend column.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): the key was names alone, each darkened until small type read
/// on the light page and so no longer in its line's colour: of 10 names 5 were nearer to another member's line.
fn paintball_key(labels: &[String], numbers: &[usize]) -> Vec<rustwx_render::LineKeyEntry> {
    labels.iter().zip(numbers).map(|(label, &number)| rustwx_render::LineKeyEntry {
        label: label.clone(),
        color: member_line_color(number),
    }).collect()
}

fn field_title(field: &str) -> &str {
    match field {
        "qpf_1h" => "1 h precipitation", "qpf_3h" => "3 h precipitation",
        "qpf_6h" => "6 h precipitation", "rain_total" => "forecast precipitation",
        "wind10" => "10 m wind speed", "gust" => "wind gust",
        "temperature2" | "temperature2_below_freezing" => "2 m temperature",
        "freezing_rain_rate" => "freezing rain rate",
        "freezing_rain_total" => "freezing rain since the start (liquid)",
        "snow_10to1_total" => "snowfall since the start, 10:1 (snow and sleet)",
        "snow_kuchera_total" => "snowfall since the start, Kuchera ratio",
        "snow_nbm_total" => "snowfall since the start, NBM snow ratio",
        "snow_model_total" => "snowfall since the start, model snow (land model density)",
        "snow_depth" => "snow depth",
        "snow_10to1_24h" => "24 h snowfall, 10:1 (snow and sleet)",
        "snow_kuchera_24h" => "24 h snowfall, Kuchera ratio",
        "snow_nbm_24h" => "24 h snowfall, NBM snow ratio",
        "snow_model_24h" => "24 h snowfall, model snow (land model density)",
        "snow_depth_change" => "snow depth change since the start",
        "snow_liquid_total" => "snow since the start (liquid)",
        "ice_pellets_total" => "sleet since the start (liquid)",
        "rain_liquid_total" => "rain since the start (not freezing)",
        "ptype_snow" => "snow at the valid time", "ptype_ice_pellets" => "sleet at the valid time",
        "ptype_freezing_rain" => "freezing rain at the valid time", "ptype_rain" => "rain at the valid time",
        "ice_accretion" => "radial ice since the start",
        "ice_accretion_horizontal" => "ice on flat surfaces since the start", "dewpoint2" => "2 m dewpoint",
        "refl" => "composite reflectivity", "uh" => "2-5 km updraft helicity",
        "uh01" => "0-1 km updraft helicity", "uh02" => "0-2 km updraft helicity",
        "uh03" => "0-3 km updraft helicity",
        "humidity2" => "2 m relative humidity",
        "z500" => "500 hPa geopotential height", "mslp" => "sea level pressure",
        "precipitation_rate" => "precipitation rate",
        "temperature2_anomaly" => "2 m temperature anomaly",
        "z500_anomaly" => "500 hPa geopotential height anomaly",
        "mslp_anomaly" => "mean sea level pressure anomaly",
        "precipitation_rate_anomaly" => "precipitation rate anomaly",
        "wind10_max" => "10 m wind, hourly maximum",
        "qpf_24h" => "24 h precipitation", "qpf_48h" => "48 h precipitation",
        // A code is never a word on a map: the probability and mean titles read "ltg3" before (11 Dec 2026).
        "ltg3" => "lightning threat", "flash_rate" => "model flash rate",
        "sbcape" => "surface-based CAPE", "mlcape" => "mixed-layer CAPE", "mucape" => "most-unstable CAPE",
        "srh_0_1km" => "0-1 km storm-relative helicity", "srh_0_3km" => "0-3 km storm-relative helicity",
        "shear_0_6km" => "0-6 km wind shear", "stp_fixed" => "significant tornado parameter (fixed layer)",
        "hail" => "HAILCAST maximum hail diameter",
        "ltg1" => "lightning threat from graupel flux", "ltg2" => "lightning threat from column ice",
        "cu_top_t" => "convective cloud-top temperature",
        "thick_layer" => "cloud layer depth across 0 to -20 C",
        "wind49m" => "49 m wind speed", "wind61m" => "61 m wind speed", "wind139m" => "139 m wind speed",
        "shear_10_15km" => "10-15 km wind shear", "temperature2_cold" => "2 m temperature",
        other => other,
    }
}

/// The title of a paintball or spaghetti map. A type flag (0/1) has no threshold a reader needs: "Paintball: snow at
/// the valid time (each member where it shows)"; the subtitle gives the member count. THE BREAKAGE THIS PREVENTS: a
/// type flag's title read "paintball snow at the valid time >= 0.5 1".
pub fn contour_title(contour_product: &str, field: &str, relation: &str, threshold: &dyn std::fmt::Display,
                     units: &dyn std::fmt::Display, members: usize) -> String {
    contour_title_words(contour_product, field, field_title(field), relation, threshold, units, members)
}

/// [`contour_title`] with the field's words given (a total names its period: [`field_words`]).
fn contour_title_words(contour_product: &str, field: &str, words: &str, relation: &str, threshold: &dyn std::fmt::Display,
                       units: &dyn std::fmt::Display, _members: usize) -> String {
    let form = if contour_product == "spaghetti" { "Spaghetti" } else { "Paintball" };
    if is_ptype(field) {
        format!("{form}: {words} (each member where it shows)")
    } else {
        // A title starts with a capital and names its form like the type flags' (an ensemble map review,
        // 11 Dec 2026: "paintball composite reflectivity >= 40 dBZ" read as a fragment).
        format!("{form}: {words} {relation} {threshold} {units}").trim_end().to_string()
    }
}

/// The title of a full-size map of one ensemble statistic (`kind`: mean, spread, min, max, pmm) of a field, given the
/// field's words ([`field_words`]) and its display units.
fn statistic_title(kind: &str, words: &str, display_units: &str) -> String {
    format!("Ensemble {} {words} ({display_units})", kind_title(kind))
}

fn field_recipe(field: &str) -> &str {
    match field {
        "temperature2" | "temperature2_below_freezing" => "2m_temperature", "dewpoint2" => "2m_dewpoint",
        "humidity2" => "2m_relative_humidity", "wind10" => "10m_wind_speed_and_direction",
        "gust" => "10m_wind_gusts", "rain_total" => "total_qpf",
        "refl" => "composite_reflectivity", "uh" => "uh_2to5km",
        "uh01" => "uh_0to1km", "uh02" => "uh_0to2km", "uh03" => "uh_0to3km", other => other,
    }
}

fn field_style(field: &str, units: &str) -> Option<rustwx_products::viewer::StoreVariableStyle> {
    use rustwx_core::{CanonicalField as F, FieldSelector as S};
    let selector = match field {
        // The single run's visibility map (surface visibility in metres, its threshold bar). Through the derived
        // lookup the ensemble's visibility took the generic 0-100 ramp, so every member and the mean of a clear night
        // (about 20 km) drew numbers in metres on a 0-100 bar.
        "visibility" => S::surface(F::Visibility),
        "refl" => S::entire_atmosphere(F::CompositeReflectivity),
        "temperature2" | "temperature2_below_freezing" | "temperature2_cold" => S::height_agl(F::Temperature, 2),
        "dewpoint2" => S::height_agl(F::Dewpoint, 2),
        "humidity2" => S::height_agl(F::RelativeHumidity, 2),
        "wind10" => S::height_agl(F::WindSpeed, 10),
        "gust" => S::height_agl(F::WindGust, 10),
        "rain_total" | "freezing_rain_total" | "qpf_1h" | "qpf_3h" | "qpf_6h" | "qpf_24h" | "qpf_48h" | "snow_liquid_total"
        | "ice_pellets_total" | "rain_liquid_total" => S::surface(F::TotalPrecipitation),
        // The single run's snowfall product and colours (snow_10to1_window, mm of snow, drawn in inches).
        "snow_10to1_total" | "snow_kuchera_total" | "snow_nbm_total" | "snow_model_total" | "snow_depth"
        | "snow_10to1_24h" | "snow_kuchera_24h" | "snow_nbm_24h" | "snow_model_24h" | "snow_depth_change" => return snowfall_style(units),
        "ptype_snow" | "ptype_ice_pellets" | "ptype_freezing_rain" | "ptype_rain" => return None,
        "ltg1" | "ltg2" | "ltg3" => return lightning_threat_style(field, units),
        "hail" => return hail_style(units),
        "uh" => S::height_layer_agl(F::UpdraftHelicity, 2000, 5000),
        "uh01" => S::height_layer_agl(F::UpdraftHelicity, 0, 1000),
        "uh02" => S::height_layer_agl(F::UpdraftHelicity, 0, 2000),
        "uh03" => S::height_layer_agl(F::UpdraftHelicity, 0, 3000),
        // Tower winds and upper-level shear (m s-1): the 10 m wind's speed scale and kt, so a
        // tower, hub or 10 m wind map reads alike. THE BREAKAGE THIS CLOSES (a 48 h heavy-rain ensemble,
        // 11 Dec 2026): they fell to the generic 0-100 ramp in m s-1 and drew almost black.
        "wind49m" | "wind61m" | "wind139m" | "shear_10_15km" => S::height_agl(F::WindSpeed, 10),
        _ => return rustwx_products::viewer::operational_style_for_store_variable(
            field, &serde_json::json!({"derived": field_recipe(field)}), units, rustwx_core::ModelId::WrfGdex),
    };
    // The 24 h and 48 h totals take the total-precipitation scale, as rain_total does.
    let name = if matches!(field, "qpf_24h" | "qpf_48h") { "rain_total" } else if field.starts_with("qpf_") { "apcp_1h" } else if is_snow_depth(field) { "snow_10to1_window" } else { field };
    let style = rustwx_products::viewer::operational_style_for_store_variable(
        name, &serde_json::to_value(selector).ok()?, units,
        rustwx_core::ModelId::WrfGdex)?;
    // A rain window: its window's one scale, the same as its single-run map's (the 1 h style is the single run's 1 h
    // window; a 3 h or 6 h window takes its own top on the same classes).
    Some(match rain_window_hours(field) {
        Some(hours) => rustwx_products::viewer::StoreVariableStyle {
            scale: rustwx_render::ColorScale::Discrete(rustwx_products::plot_design::qpf_window_scale(hours)),
            ..style
        },
        None => style,
    })
}

/// The McCaul lightning threat (flashes km-2 5min-1): the single run's lightning_threat_1/2/3 recipe colours
/// (RenderStyle::WeatherLightningThreat, 0.001 to 20 on a threshold bar), so an ensemble and a member's lightning map
/// read alike. THE BREAKAGE THIS CLOSES (an ensemble map review, 11 Dec 2026): the ensemble mean drew on the generic
/// 0-100 ramp, values of 0.01-1 in its first band, a black map. LTG1 and LTG2 took that ramp until 18 Dec 2026: the
/// storm-scale lightning set read them from every member and logged them, but drew only LTG3.
fn lightning_threat_style(field: &str, units: &str) -> Option<rustwx_products::viewer::StoreVariableStyle> {
    use rustwx_core::{CanonicalField as F, FieldSelector as S};
    let (slug, canonical) = match field {
        "ltg1" => ("lightning_threat_1", F::LightningThreat1),
        "ltg2" => ("lightning_threat_2", F::LightningThreat2),
        _ => ("lightning_threat_3", F::LightningThreat3),
    };
    let recipe = rustwx_models::plot_recipe(slug)?;
    let base = rustwx_products::viewer::operational_style_for_store_variable(
        "rain_total", &serde_json::to_value(S::surface(F::TotalPrecipitation)).ok()?, "mm",
        rustwx_core::ModelId::WrfGdex)?;
    Some(rustwx_products::viewer::StoreVariableStyle {
        title: recipe.title.to_string(),
        display_units: units.to_string(),
        convert: rustwx_products::viewer::UnitConvert::None,
        scale: rustwx_products::plot_design::operational_fill_scale_for_recipe(recipe, S::surface(canonical)),
        empty_note: None,
        ..base
    })
}

/// HAILCAST's largest hail (mm): the single run's hail_max_hailcast recipe colours, from 5 mm to 8 in.
fn hail_style(units: &str) -> Option<rustwx_products::viewer::StoreVariableStyle> {
    use rustwx_core::{CanonicalField as F, FieldSelector as S};
    rustwx_products::viewer::operational_style_for_store_variable("hail_max_hailcast",
        &serde_json::to_value(S::surface(F::HailcastMax)).ok()?, units, rustwx_core::ModelId::WrfGdex)
}

/// A snow depth in mm of snow, drawn in inches on the single run's snowfall colours: the 10:1 snowfall product's own
/// recipe (snow_10to1_window, RenderStyle::WeatherSnowfall) for the scale, the precipitation style's mm-to-inch
/// conversion. Shared by both ensemble routes (rw_ensbatch's winter fields call it too).
pub fn snowfall_style(units: &str) -> Option<rustwx_products::viewer::StoreVariableStyle> {
    use rustwx_core::{CanonicalField as F, FieldSelector as S};
    let recipe = rustwx_models::plot_recipe("snow_10to1_window")?;
    let base = rustwx_products::viewer::operational_style_for_store_variable(
        "rain_total", &serde_json::to_value(S::surface(F::TotalPrecipitation)).ok()?, units,
        rustwx_core::ModelId::WrfGdex)?;
    Some(rustwx_products::viewer::StoreVariableStyle {
        title: recipe.title.to_string(),
        scale: rustwx_products::plot_design::operational_fill_scale_for_recipe(recipe, S::surface(F::Snowfall10to1)),
        ..base
    })
}

/// Exact typed transport for bounded diagnostic replay. The Rust decoder owns
/// the NetCDF parsing; the caller receives little-endian float32 stored words.
fn dump_diagnostic(args: &[String]) -> Result<(), String> {
    let path = args.get(1).ok_or("--ensemble-diagnostic-dump requires a CDF5 path")?;
    let mut field = None; let mut output = None; let mut row = 0usize; let mut rows = None;
    let mut i = 2;
    while i < args.len() {
        let value = args.get(i + 1).ok_or_else(|| format!("{} requires a value", args[i]))?;
        match args[i].as_str() {
            "--field" => field = Some(value.clone()), "--output" => output = Some(PathBuf::from(value)),
            "--row" => row = value.parse().map_err(|_| "invalid --row")?,
            "--rows" => rows = Some(value.parse::<usize>().map_err(|_| "invalid --rows")?),
            other => return Err(format!("unknown diagnostic dump option {other}")),
        }
        i += 2;
    }
    let file = netcrust::open(path).map_err(|e| e.to_string())?;
    if attr(&file, "ensemble_diagnostic_contract")? != "gpuwm-ensemble-diagnostic-spool.v1" {
        return Err("diagnostic replay requires the diagnostic spool contract".into());
    }
    let field = field.ok_or("--field is required")?;
    let variable = file.variable(&field).ok_or_else(|| format!("missing diagnostic {field}"))?;
    let names: Vec<_> = variable.dimensions().iter().map(|d| d.name()).collect();
    let shape = variable.shape();
    if names != ["pack_member", "south_north", "west_east"] || shape.len() != 3 {
        return Err("diagnostic dimensions must be pack_member,south_north,west_east".into());
    }
    let rows = rows.ok_or("--rows is required")?;
    if rows == 0 || row.checked_add(rows).is_none_or(|end| end > shape[1]) {
        return Err("diagnostic row selection exceeds the stored grid".into());
    }
    use netcrust::{NcSliceInfo, NcSliceInfoElem::Slice};
    let selection = NcSliceInfo { selections: vec![
        Slice {start: 0, end: shape[0] as u64, step: 1},
        Slice {start: row as u64, end: (row + rows) as u64, step: 1},
        Slice {start: 0, end: shape[2] as u64, step: 1}] };
    let array = file.read_array_slice::<f32>(&field, &selection).map_err(|e| e.to_string())?;
    let output = output.ok_or("--output is required")?;
    let mut writer = BufWriter::new(std::fs::File::create(&output).map_err(|e| e.to_string())?);
    for value in &array { writer.write_all(&value.to_bits().to_le_bytes()).map_err(|e| e.to_string())?; }
    writer.flush().map_err(|e| e.to_string())?;
    println!("{}", serde_json::json!({"schema":"gpuwm-ensemble-diagnostic-dump.v1", "dtype":"<f4",
        "shape":array.shape(), "output":output, "row":row, "rows":rows}));
    Ok(())
}

fn validate_probability(values: &[f32], counts: &[f32], members: usize) -> Result<(), String> {
    for (&v, &n) in values.iter().zip(counts.iter().cycle()) {
        if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > members as f32 {
            return Err("finite_count is outside the declared member roster".into());
        }
        if n == members as f32 {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err("complete-roster probability is missing or outside [0,1]".into());
            }
        } else if !v.is_nan() {
            return Err("incomplete-roster probability must be masked; its denominator cannot change".into());
        }
    }
    Ok(())
}

/// The subtitle row of a full-size ensemble map: the roster and the valid
/// time on the left, the source label on the right.
/// `gaps` marks a map some of whose members have no value in places, so that a statistic of the whole set has none
/// there.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): a set of members that do not cover the map alike was blank
/// over 60 % of it, with nothing to say that the blank was no forecast and not a quiet one.
fn subtitles_of(roster: &str, members: usize, gaps: bool, valid: &str, source: &str) -> (String, String) {
    // One plane is a deterministic field (a single run or an observation),
    // not an ensemble of one: no roster to name.
    let valid = valid_text(valid);
    if members == 1 {
        return (format!("Valid {valid}"), format!("source: {source}"));
    }
    let place = if gaps { ", drawn where all have a value" } else { "" };
    (format!("{roster}{place} | Valid {valid}"), format!("source: {source}"))
}

/// The edge of the area where every member has a value, as a thin grey line, from the count of members with a value at
/// each cell. `None` when they all have one everywhere, or when the gaps are scattered through the map (a field that
/// is missing here and there, such as a cloud top where there is no cloud), where a line round each would hide the map.
fn coverage_rim(counts: &[f32], members: usize, ny: usize, nx: usize) -> Option<ContourLayer> {
    let whole = |cell: usize| counts[cell] == members as f32;
    let mut sides = 0usize;
    for j in 0..ny {
        for i in 0..nx {
            let cell = j * nx + i;
            sides += usize::from(i + 1 < nx && whole(cell) != whole(cell + 1));
            sides += usize::from(j + 1 < ny && whole(cell) != whole(cell + nx));
        }
    }
    // One outline without bays has at most as many cell sides as the map's own edge.
    if sides == 0 || sides > 3 * (nx + ny) { return None; }
    Some(ContourLayer {
        data: (0..ny * nx).map(|cell| f32::from(u8::from(whole(cell)))).collect(),
        levels: vec![0.5], color: rustwx_render::Color::rgba(110, 110, 110, 255), width: 1, labels: false,
        show_extrema: false, pattern: Default::default(), major_every: None, major_width: None, rules: None,
    })
}

/// Whether a map of `values` has a colour anywhere. The renderer writes its note on an empty map only when no line is
/// on it either, so an empty map gets no rim.
fn draws_a_colour(look: &Look, values: &[f32]) -> bool {
    let colours = rustwx_render::build_colormap(&look.scale, rustwx_render::ColormapBuildOptions {
        render_density: RenderDensity::default(), legend: look.legend });
    values.iter().any(|value| colours.map(f64::from(*value)).a > 0)
}

/// [`valid_text`] without its weekday and year ("8 Dec 01Z"), for a stamp's line that has no room for them: the
/// full-size maps of the same frame carry the whole date.
fn valid_text_short(valid: &str) -> String {
    Stamp::read(valid).map_or_else(|| valid.to_string(),
        |stamp| format!("{} {} {}Z", stamp.day, MONTHS[(stamp.month - 1) as usize], stamp.clock()))
}

const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/// A frame's valid time as a reader of the maps reads it: "Tue 8 Dec 2026 01Z", with its minutes when it is not on the
/// hour ("Tue 8 Dec 2026 01:15Z"), from the aggregate's "2026-12-08_01:00:00"; any other text is returned as it is.
/// Breakage this prevents (36-member wofs ladder, GFS 2026-12-08 00Z): every ensemble map and postage stamp printed
/// the file's own "2026-12-08_01:00:00".
pub fn valid_text(valid: &str) -> String {
    const WEEKDAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];   // from 1970-01-01, a Thursday
    let Some(stamp) = Stamp::read(valid) else { return valid.to_string() };
    let days = stamp.minutes.div_euclid(1440);
    format!("{} {} {} {} {}Z", WEEKDAYS[days.rem_euclid(7) as usize], stamp.day, MONTHS[(stamp.month - 1) as usize],
            &valid[..4], stamp.clock())
}

/// One of the aggregate's time stamps ("2026-12-08_01:00:00", or with "T" or " " between date and time).
struct Stamp { minutes: i64, month: i64, day: i64, hour: i64, minute: i64 }

impl Stamp {
    fn read(text: &str) -> Option<Stamp> {
        let bytes = text.as_bytes();
        let number = |a: usize, b: usize| text.get(a..b).filter(|s| s.bytes().all(|c| c.is_ascii_digit()))
            .and_then(|s| s.parse::<i64>().ok());
        let shaped = bytes.len() >= 16 && bytes[4] == b'-' && bytes[7] == b'-' && matches!(bytes[10], b'_' | b'T' | b' ')
            && bytes[13] == b':';
        let (year, month, day, hour, minute) = (number(0, 4)?, number(5, 7)?, number(8, 10)?, number(11, 13)?, number(14, 16)?);
        if !shaped || !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || minute > 59 {
            return None;
        }
        // Days since 1970-01-01 of a proleptic Gregorian date (the civil-from-days inverse).
        let y = if month <= 2 { year - 1 } else { year };
        let era = y.div_euclid(400);
        let yoe = y - era * 400;
        let doy = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
        let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
        Some(Stamp { minutes: days * 1440 + hour * 60 + minute, month, day, hour, minute })
    }

    /// "01" on the hour, "01:15" off it.
    fn clock(&self) -> String {
        if self.minute == 0 { format!("{:02}", self.hour) } else { format!("{:02}:{:02}", self.hour, self.minute) }
    }
}

/// A total counted from the run's start, in the words its period goes before. The breakage this closes (a pooled
/// storm-scale ensemble, 12 Dec 2026): the pooled rain maps read "Ensemble
/// probability-matched mean forecast precipitation (in)" at every hour, with nothing to say it was the rain of 3 h at
/// F003 and of 24 h at F024; the freezing rain, rain, sleet and snow totals said "since the start" without the start.
fn since_start_words(field: &str) -> Option<&'static str> {
    Some(match field {
        "rain_total" => "total precipitation",
        "rain_liquid_total" => "rain (not freezing)",
        "freezing_rain_total" => "freezing rain (liquid)",
        "snow_liquid_total" => "snow (liquid)",
        "ice_pellets_total" => "sleet (liquid)",
        "snow_10to1_total" => "snowfall, 10:1 (snow and sleet)",
        "snow_kuchera_total" => "snowfall, Kuchera ratio",
        "snow_nbm_total" => "snowfall, NBM snow ratio",
        "snow_model_total" => "snowfall, model snow (land model density)",
        "snow_depth_change" => "snow depth change",
        "ice_accretion" => "radial ice",
        "ice_accretion_horizontal" => "ice on flat surfaces",
        _ => return None,
    })
}

/// The largest value of a window that ends at the valid time, in the words its period goes before.
fn window_max_words(field: &str) -> Option<&'static str> {
    Some(match field {
        "uh" => "max 2-5 km updraft helicity",
        "uh01" => "max 0-1 km updraft helicity",
        "uh02" => "max 0-2 km updraft helicity",
        "uh03" => "max 0-3 km updraft helicity",
        "hail" => "max hail diameter (HAILCAST)",
        "ltg1" => "max lightning threat from graupel flux",
        "ltg2" => "max lightning threat from column ice",
        "ltg3" => "max lightning threat",
        _ => return None,
    })
}

/// The words of a window's largest value with the window's length: "1 h max 2-5 km updraft helicity", from the time the
/// window began (the producer's `maxima_since`). `None` for any other field, or without that time.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): one title, "2-5 km updraft helicity", stood for the largest
/// value of 15 minutes, of an hour or of three, by how often the run wrote its output.
fn maximum_words(field: &str, valid: &str, since: Option<&str>) -> Option<String> {
    let (words, since, at) = (window_max_words(field)?, Stamp::read(since?)?, Stamp::read(valid)?);
    (at.minutes > since.minutes).then(|| format!("{} {words}", period_words(at.minutes - since.minutes)))
}

/// The start of each maximum's window at this frame, by field (the producer's `maxima_since`, a JSON object of time
/// stamps). An aggregate without it names none.
fn maxima_since(file: &File) -> std::collections::BTreeMap<String, String> {
    file.attribute("maxima_since").and_then(|a| a.as_string().map(str::to_string))
        .and_then(|text| serde_json::from_str(&text).ok()).unwrap_or_default()
}

/// How long a total has run: "3 h", "24 h", "2 h 15 min", "45 min".
fn period_words(minutes: i64) -> String {
    match (minutes / 60, minutes % 60) {
        (hours, 0) => format!("{hours} h"),
        (0, rest) => format!("{rest} min"),
        (hours, rest) => format!("{hours} h {rest} min"),
    }
}

/// A field's words in the titles of the maps at `valid`: (full, short). A total since the run's start names its
/// period, and in the full form its start, when the aggregate says where its totals start (its `totals_since`
/// attribute, the same stamp form as `valid_time`): ("24 h total precipitation (since 12 Dec 00Z)", "24 h total
/// precipitation"). The short form is for the titles with no room for the start (a 480 px postage stamp, a
/// neighbourhood probability's radius words). Any other field, or an aggregate without `totals_since` (a producer that
/// does not write it), keeps its plain words in both.
fn field_words(field: &str, valid: &str, since: Option<&str>) -> (String, String) {
    let plain = field_title(field).to_string();
    let (Some(words), Some(since), Some(at)) = (since_start_words(field), since.and_then(Stamp::read), Stamp::read(valid))
        else { return (plain.clone(), plain) };
    if at.minutes < since.minutes {
        return (plain.clone(), plain);
    }
    let short = format!("{} {words}", period_words(at.minutes - since.minutes));
    (format!("{short} (since {} {} {}Z)", since.day, MONTHS[since.month as usize - 1], since.clock()), short)
}

/// The engine's default canvas of a full-size ensemble map (the callers' 1200 x 900).
pub const DEFAULT_CANVAS: (u32, u32) = (1200, 900);
/// The single run's whole-globe canvas (the hex products door's whole-globe views).
pub const WHOLE_GLOBE_CANVAS: (u32, u32) = (1800, 1000);

/// The canvas of a full-size ensemble map: the caller's, except that a whole-globe grid asked for at the default
/// [`DEFAULT_CANVAS`] is drawn on the single run's [`WHOLE_GLOBE_CANVAS`]. THE BREAKAGE THIS PREVENTS (WOOF, 14 Dec 2026):
/// a hex globe ensemble's maps drew the 2:1 globe inside a 4:3 canvas, about half of it empty, beside the same globe's
/// member maps at 1800 x 1000. A regional grid, and any size a caller names, is drawn as asked; a map with no size
/// named ([`crate::panel::PLANNED`]) is the same globe canvas on a whole globe and planned from any other grid.
pub fn ensemble_canvas(width: u32, height: u32, latitude: &[f32], longitude: &[f32]) -> (u32, u32) {
    let unnamed = [DEFAULT_CANVAS, (crate::panel::PLANNED, crate::panel::PLANNED)].contains(&(width, height));
    if unnamed && is_whole_globe(latitude, longitude) { WHOLE_GLOBE_CANVAS } else { (width, height) }
}

/// Whether a grid spans the whole globe: at least 355 degrees of longitude and 170 of latitude among its finite points.
pub fn is_whole_globe(latitude: &[f32], longitude: &[f32]) -> bool {
    let span = |values: &[f32]| {
        let (low, high) = values.iter().filter(|v| v.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &v| (low.min(v), high.max(v)));
        high - low
    };
    span(longitude) >= 355.0 && span(latitude) >= 170.0
}

/// "10 members", or "9 of 10 members" for a frame drawn without a member that did not finish.
fn roster_words(members: usize, planned: usize) -> String {
    if planned > members { format!("{members} of {planned} members") }
    else if members == 1 { "1 member".to_string() } else { format!("{members} members") }
}

/// What the subtitle row of one postage stamp may say, longest line first.
///
/// A stamp is a 480 px panel. The roster line and the source label do not
/// fit its row together, and the cut took the valid time: every stamp read
/// "2 members | va...". The stamp's title already names its member and the
/// full-size maps of the same frame carry the roster and the source, so
/// the stamp's row carries the valid time alone. Where the map frame is
/// narrow inside the stamp (a 500x400 grid at 12 km) even "valid TIME"
/// lost its seconds, so the bare time is the second line a stamp tries, and
/// the time without its weekday and year the last.
fn stamp_valid_lines(valid: &str) -> [String; 3] {
    let full = valid_text(valid);
    [format!("Valid {full}"), full, valid_text_short(valid)]
}

/// The one colour scale every postage stamp of `field` takes at a frame, fitted to all its members' values (in the
/// style's display units) by the single run's own fitting code (rustwx_products::plot_design): 2 m temperature and
/// 2 m dew point by the fitted-scale table's 2 m small-grid rule (fit_scale_to_field_on). None: the field's fixed
/// ladder, as its single-run map keeps (the 10 m wind, humidity, reflectivity, helicity, the amounts with their zero at
/// the bottom). One scale for every member, so the members compare stamp by stamp and page by page.
/// Breakage this prevents (36-member wofs ladder, GFS 2026-12-08 00Z, 3 km, 300 x 300 km): every 2 m temperature
/// stamp was drawn on the fixed -60 to 120 F ladder, so members between about 35 and 60 F were one flat colour each.
fn stamp_scale(field: &str, fixed: &rustwx_render::ColorScale, values: &[f32]) -> Option<rustwx_render::ColorScale> {
    use rustwx_core::{CanonicalField as F, FieldSelector as S};
    use rustwx_products::plot_design as design;
    use rustwx_render::ColorScale;
    let ColorScale::Discrete(discrete) = fixed else { return None };
    match field {
        // The dew point's single-run map has no fitted row, and its fixed -30 to 90 F ladder drew every member of the
        // same 300 km dry evening (about 15 to 30 F) as one flat tan: on the stamps it takes the 2 m temperature
        // row's small-grid rule on its own ladder and colours.
        "temperature2" | "temperature2_below_freezing" | "dewpoint2" => {
            // A stamp is drawn as the single run draws a small grid: the narrow ladder cut for the field at this
            // frame (plot_design::narrow_window: 2nd and 98th percentiles to whole range_snaps, about 20 bands). On
            // the grid's own size (300 km here) the table keeps the fixed ladder once the field spans full_bands
            // (12 F), and members spanning about 20 F stayed flat.
            let row = design::fitted_scale_row(S::height_agl(F::Temperature, 2))?;
            Some(ColorScale::Discrete(design::fit_scale_to_field_on(discrete.clone(), values, row, row.small_grid_km)))
        }
        // The 10 m wind keeps its fixed ladder, as the single run's 10 m wind map does on every frame and run. THE
        // BREAKAGE THIS PREVENTS (WOOF, 14 Dec 2026): the stamps' ladder was stretched past the strongest member's
        // wind and its colours resampled, so one wind read in different colours stamp page to stamp page.
        _ => None,
    }
}

/// Draw one stamp with the longest valid-time line its row holds.
///
/// `cut` counts the lines the earlier stamps of this file found too long.
/// Every stamp of a file has the same frame, so a line that was cut once
/// is not drawn again. `draw` receives the (left, right) subtitles and
/// draws the stamp; a stamp drawn with a cut line is drawn again over
/// itself with the next one, and its warning is not said. A stamp whose
/// shortest line is still cut keeps it, and the renderer's own warning is
/// said as for any other map.
fn stamp<F>(cut: &mut usize, valid: &str, draw: F) -> Result<PathBuf, String>
where F: Fn((String, String)) -> Result<PathBuf, String> {
    stamp_lines(cut, &stamp_valid_lines(valid), draw)
}

/// The left lines of one member's stamp, longest first. With the member's family they lead with it
/// (`rrfs-ens | valid TIME`, then `rrfs-ens | TIME`) and fall back to the plain lines; without one they are
/// exactly the plain lines.
fn stamp_member_lines(valid: &str, family: Option<&str>) -> Vec<String> {
    let plain = stamp_valid_lines(valid);
    match family {
        // A family line too long for the row first drops the valid time's weekday and year, then its "Valid" ("Init 7 Dec
        // 18Z | Valid Tue 8 Dec 01Z" does not fit a 480 px stamp of a 300 km grid; "... | Valid 8 Dec 01Z" does).
        Some(family) => {
            let short = valid_text_short(valid);
            let [first, second, last] = plain;
            vec![format!("{family} | {first}"), format!("{family} | Valid {short}"), format!("{family} | {short}"),
                 first, second, last]
        }
        None => plain.to_vec(),
    }
}

/// The size of a postage stamp's own cell on its page.
const STAMP: (u32, u32) = (480, 360);

/// The rows the stamp drawn at `path` stands over its cell, 0 when it keeps it: the renderer lays a header its rows
/// would cut out whole on a taller canvas, so a line too long for the stamp's row shows as a taller stamp, not as a
/// cut.
fn stamp_rows_over_cell(path: &Path) -> u32 {
    image::image_dimensions(path).map_or(0, |(_, height)| height.saturating_sub(STAMP.1))
}

/// `stamp`'s choice over any list of lines, longest first: a line the stamp's row cut, or one the renderer laid out
/// on a taller stamp than its cell (stamp_rows_over_cell), is drawn again with the next line. When the shortest line
/// outgrows the cell as far (the title, not the line, is laid out on more rows), the line is kept: the longest line
/// that leaves the stamp no taller, and the next stamp starts there.
///
/// THE BREAKAGE THIS PREVENTS (3.0.16 fold, 15 Dec 2026): since a map header that would be cut is laid out whole,
/// the renderer stopped saying the line was cut, so every stamp kept its longest line on a canvas 64 rows taller
/// than its 480 x 360 cell, and the page drew the next row of stamps over the bottom of each. A title too long for
/// the stamp's row ("Member 1 24 h total precipitation" on a narrow frame) is laid out whole whatever the line, so
/// the stamp takes no shorter line for it: the member's family stays on the line, for this field and the next.
fn stamp_lines<F>(cut: &mut usize, lines: &[String], draw: F) -> Result<PathBuf, String>
where F: Fn((String, String)) -> Result<PathBuf, String> {
    let last = lines.len() - 1;
    // One drawing with line `index`: the stamp, what was said, whether the stamp's row cut the line, and the rows
    // the stamp stands over its cell.
    let attempt = |index: usize| {
        let line = &lines[index];
        let cut_key = advisory::subtitle_truncated_key("left", line);
        let (drawn, said) = advisory::hold(|| draw((line.clone(), String::new())));
        let was_cut = said.iter().any(|advice| advice.once_key.as_deref() == Some(cut_key.as_str()));
        let over = drawn.as_deref().map_or(0, stamp_rows_over_cell);
        (drawn, said, was_cut, over)
    };
    let mut shortest_over = None;
    let (drawn, said) = loop {
        let index = (*cut).min(last);
        let (drawn, said, was_cut, over) = attempt(index);
        if drawn.is_err() || index == last || (!was_cut && over == 0) {
            break (drawn, said);
        }
        if !was_cut && *shortest_over.get_or_insert_with(|| attempt(last).3) >= over {
            let (drawn, said, _, _) = attempt(index);
            break (drawn, said);
        }
        *cut += 1;
    };
    for advice in said {
        match advice.once_key {
            Some(key) => advisory::advise_once(key, advice.line),
            None => advisory::advise(advice.line),
        }
    }
    drawn
}

#[allow(clippy::too_many_arguments)]
fn plane(out: &Path, domain: &str, valid: &str, subtitles: (String, String),
         latitude: &[f32], longitude: &[f32], ny: usize, nx: usize, projection: Option<&GridProjection>,
         slug: String, title: String, values: Vec<f32>, units: String,
         look: Look, contours: Vec<ContourLayer>,
         colorbar: bool, width: u32, height: u32) -> Result<PathBuf, String> {
    plane_geo(out, domain, valid, subtitles, latitude, longitude, ny, nx, projection, slug, title, values, units,
              look, contours, colorbar, width, height).map(|(path, _)| path)
}

/// One drawn map's lines on stdout: `RENDERED\t<path>`, then `GEOREF\t<path>\t<json>` with its map transform
/// (one rustwx.render-georef/v1 panel), which the caller folds into the folder's `render-georef.json`.
/// THE BREAKAGE THIS CLOSES: every ensemble product map (a recorded run: 2,016 of them) went out with
/// no transform, so a click on it could not become a latitude and longitude and the site's soundings were off.
fn said(target: &Path, geo: Option<&rustwx_render::PanelGeoReference>) {
    println!("RENDERED\t{}", target.display());
    if let Some(json) = geo.and_then(|g| serde_json::to_string(g).ok()) {
        println!("GEOREF\t{}\t{json}", target.display());
    }
}

#[allow(clippy::too_many_arguments)]
fn plane_geo(out: &Path, domain: &str, valid: &str, subtitles: (String, String),
         latitude: &[f32], longitude: &[f32], ny: usize, nx: usize, projection: Option<&GridProjection>,
         slug: String, title: String, values: Vec<f32>, units: String,
         look: Look, contours: Vec<ContourLayer>,
         colorbar: bool, width: u32, height: u32)
         -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    plane_geo_with(out, domain, valid, subtitles, latitude, longitude, ny, nx, projection, slug, title, values, units,
                   look, contours, colorbar, width, height, MAP_OVERLAYS.get())
}

#[allow(clippy::too_many_arguments)]
fn plane_geo_with(out: &Path, domain: &str, valid: &str, subtitles: (String, String),
         latitude: &[f32], longitude: &[f32], ny: usize, nx: usize, projection: Option<&GridProjection>,
         slug: String, title: String, values: Vec<f32>, units: String,
         look: Look, contours: Vec<ContourLayer>,
         colorbar: bool, width: u32, height: u32, overlays: Option<&crate::annotate::MapOverlays>)
         -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    let day = valid.get(..10).unwrap_or(valid);
    let target = layout_path(out, domain, &slug, day,
                            &format!("{slug}_{}", safe_component(valid, "valid")));
    let note = quiet_note(&look.scale, &values, &units);
    render_panel_values(PanelRequest {
        lat_deg: latitude, lon_deg: longitude, projection, ny, nx, values,
        product_slug: slug, title, display_units: units, scale: look.scale, cbar_tick_step: look.tick,
        legend: look.legend,
        render_density: RenderDensity::default(),
        subtitle_left: subtitles.0, subtitle_center: None,
        subtitle_right: subtitles.1, width, height,
        contours, colorbar, overlays, annotations: None, out_path: target,
    }, note)
}

/// [`plane_geo_with`] for a map of the members' lines (paintball, spaghetti) over their filled areas, `areas`, or over
/// nothing: no colour bar, the process's `--overlays`, `key` naming the lines in the bar's slot beside the map
/// ([`paintball_key`]), and `note` on a map with nothing to draw.
#[allow(clippy::too_many_arguments)]
fn plane_geo_keyed(out: &Path, domain: &str, valid: &str, subtitles: (String, String),
         latitude: &[f32], longitude: &[f32], ny: usize, nx: usize, projection: Option<&GridProjection>,
         slug: String, title: String, values: Vec<f32>, units: String,
         look: Look, contours: Vec<ContourLayer>,
         width: u32, height: u32, key: Vec<rustwx_render::LineKeyEntry>,
         areas: Option<Vec<rustwx_render::Color>>, note: Option<String>)
         -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    let day = valid.get(..10).unwrap_or(valid);
    let target = layout_path(out, domain, &slug, day,
                            &format!("{slug}_{}", safe_component(valid, "valid")));
    render_panel_keyed(PanelRequest {
        lat_deg: latitude, lon_deg: longitude, projection, ny, nx, values,
        product_slug: slug, title, display_units: units, scale: look.scale, cbar_tick_step: look.tick,
        legend: look.legend,
        render_density: RenderDensity::default(),
        subtitle_left: subtitles.0, subtitle_center: None,
        subtitle_right: subtitles.1, width, height,
        contours, colorbar: false, overlays: MAP_OVERLAYS.get(), annotations: None, out_path: target,
    }, key, areas, note)
}

/// The `--overlays` of this process's one `--ensemble-products` call.
static MAP_OVERLAYS: std::sync::OnceLock<crate::annotate::MapOverlays> = std::sync::OnceLock::new();

fn typed_shape(file: &File, name: &str, dims: &[&str], shape: &[usize]) -> Result<(), String> {
    let variable = file.variable(name).ok_or_else(|| format!("missing variable {name}"))?;
    let names: Vec<_> = variable.dimensions().iter().map(|d| d.name()).collect();
    if names != dims || variable.shape() != shape {
        return Err(format!("{name} has dimensions {names:?} and shape {:?}, expected {dims:?} {shape:?}", variable.shape()));
    }
    Ok(())
}

/// The projection this aggregate's grid is drawn in: its WRF map attributes (MAP_PROJ and the rest) when it carries
/// them, as a control map reads them from its wrfout, else the projection recovered from XLAT/XLONG
/// ([`crate::mesh_projection`]). `None` keeps the renderer's own inference (a regular latitude-longitude mesh, or a
/// grid no projection lays out as a rectangle).
///
/// THE BREAKAGE THIS CLOSES (a 10-member HRRR ensemble, 14 Dec 2026): every ensemble map was drawn with no projection,
/// so the renderer inferred a cone centred on the domain. Its domains near 81 W are cut from HRRR's cone (standard
/// longitude 97.5 W), which that inference turned by ten degrees; the frame inscribed in the turned footprint held 42 %
/// of d01's points (a band, 28.1-29.8 N of 26.1-30.5 N) and 70 % of d02's, and the rest was erased.
fn grid_projection(file: &File, latitude: &[f32], longitude: &[f32], ny: usize, nx: usize) -> Option<GridProjection> {
    if file.attribute("MAP_PROJ").is_some() {
        return crate::wrf_process::netcdf_projection(file);
    }
    crate::mesh_projection::recover(latitude, longitude, ny, nx)
}

/// The canvas a control map of this grid is drawn on: `rw_wrfbatch`'s auto layout (standard size class, scale 1)
/// planned from the grid's own projected shape and registered, so each map is laid out on that plan.
///
/// THE BREAKAGE THIS CLOSES (the same ensemble): every ensemble map was a fixed 1200 x 900 canvas, so a domain
/// whose shape is not that canvas's sat as a box inside it with the colour bar running the canvas's full height,
/// while its control maps (968 x 796 and 978 x 786) were sized to the domain.
fn planned_canvas(latitude: &[f32], longitude: &[f32], projection: Option<&GridProjection>)
                  -> Result<(u32, u32), String> {
    rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Auto {
        class: rustwx_render::SizeClass::Standard, scale: 1.0,
    });
    let bounds = if rustwx_core::is_cartesian_projection(projection) {
        rusty_weather::batch_render::cartesian_grid_domain_from_coordinates(latitude, longitude)?
    } else {
        rusty_weather::batch_render::native_grid_domain_from_coordinates(latitude, longitude)?
    }.bounds;
    let plan = rustwx_products::direct::plan_canvas_for_grid(latitude, longitude, projection, bounds)
        .map_err(|error| format!("plan the ensemble map canvas: {error}"))?
        .ok_or("plan the ensemble map canvas: the auto layout is not active")?;
    Ok((plan.canvas_w, plan.canvas_h))
}

/// Draw every asked product of one aggregate frame. `size` is a fixed canvas in pixels (stamps keep their own
/// 480 x 360); `None` sizes each map's canvas from its domain as the domain's control maps are ([`planned_canvas`]).
pub fn render(path: &Path, out: &Path, fields: &[String], domain: &str,
              source: &str, size: Option<(u32, u32)>, products: &[String]) -> Result<Vec<PathBuf>, String> {
    let file = netcrust::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if attr(&file, "ensemble_contract")? != CONTRACT {
        return Err(format!("{} is not a {CONTRACT} aggregate file", path.display()));
    }
    if attr(&file, "probability_scale")? != "fraction" {
        return Err("probability_scale must be fraction; percent values would use the wrong colour scale".into());
    }
    let members = file.attribute("ensemble_members").and_then(|a| a.as_f64())
        .filter(|&n| n.is_finite() && n >= 1.0 && n.fract() == 0.0)
        .ok_or("ensemble_members must name the complete integer roster")? as usize;
    // The members the run asked for, written when some of them did not finish and this frame holds the others.
    let planned = file.attribute("ensemble_members_planned").and_then(|a| a.as_f64()).map_or(members, |n| n as usize);
    let valid = attr(&file, "valid_time")?;
    // Where the totals since the run's start begin (the producer's `totals_since`): their titles name the period.
    let totals_since = file.attribute("totals_since").and_then(|a| a.as_string().map(str::to_string));
    let maxima = maxima_since(&file);
    // The roster's words on every map: "10 members", "9 of 10 members", and "10 members, weighted" where they do not count the same in the
    // mean and the chances. The members' numbers in the run's order name and colour their lines.
    let mut roster = roster_words(members, planned);
    if unequal_weights(&file) { roster.push_str(", weighted"); }
    let numbers = member_numbers(&file, members);
    let is_s2s = file.attribute("s2s_window").is_some();
    let lat = file.read_array_f64("XLAT").map_err(|e| format!("read XLAT: {e}"))?;
    if lat.shape().len() != 2 || lat.shape().contains(&0) {
        return Err("XLAT must be a nonempty (south_north,west_east) plane".into());
    }
    let shape = lat.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let latitude = shaped(&file, "XLAT", shape)?;
    let longitude = shaped(&file, "XLONG", shape)?;
    if latitude.iter().chain(&longitude).any(|v| !v.is_finite()) {
        return Err("ensemble product grid has nonfinite coordinates".into());
    }
    let projection = grid_projection(&file, &latitude, &longitude, ny, nx);
    // Units by place, as a single run's maps of this grid are drawn: a member's map, the mean and the chances of one
    // ensemble read in one unit.
    let _units = rustwx_products::plot_design::enter_unit_system(
        rustwx_products::plot_design::UnitSystem::for_points(&latitude, &longitude));
    // A size the caller names, with a whole globe asked for at the default on the single run's globe canvas
    // (ensemble_canvas); no size: a whole globe on that globe canvas, any other grid on the canvas its control maps
    // are planned on (planned_canvas).
    let (width, height) = match size {
        Some((width, height)) => ensemble_canvas(width, height, &latitude, &longitude),
        None if is_whole_globe(&latitude, &longitude) => {
            rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Fixed);
            WHOLE_GLOBE_CANVAS
        }
        None => planned_canvas(&latitude, &longitude, projection.as_ref())?,
    };
    let mut selected = fields.to_vec();
    if selected.is_empty() {
        selected = file.variables().map_err(|e| e.to_string())?.iter()
            .filter_map(|v| v.name().strip_suffix("_mean").map(str::to_string)).collect();
        selected.sort();
    }
    if selected.is_empty() { return Err("aggregate file has no ensemble fields".into()); }
    // Each field writes distinct product paths and owns a native reader. The
    // old serial loop left a card waiting behind minutes of single-core plots.
    // Open a separate reader per field instead of sharing a NetCDF handle.
    let mut seen = std::collections::HashSet::new();
    selected.retain(|field| seen.insert(field.clone()));
    if selected.len() > 1 {
        let frames: Result<Vec<Vec<PathBuf>>, String> = selected.par_iter()
            .map(|field| render(path, out, std::slice::from_ref(field), domain,
                                source, Some((width, height)), products))
            .collect();
        return frames.map(|rows| rows.into_iter().flatten().collect());
    }
    let mut written = Vec::new();
    // How many of a stamp's valid-time lines this file's frame has cut.
    let mut stamp_lines_cut = 0usize;
    for field in selected {
        if is_hourly_winter_amount(&field) && !on_the_hour(&valid, totals_since.as_deref()) {
            continue;
        }
        let mean_name = format!("{field}_mean");
        let units = file.variable(&mean_name).and_then(|v| v.attribute("units").and_then(|a| a.as_string()).map(str::to_string))
            .ok_or_else(|| format!("{mean_name} has no declared units"))?;
        let style = field_style(&field, &units);
        let (title_words, short_words) = match maximum_words(&field, &valid, maxima.get(&field).map(String::as_str)) {
            Some(words) => (words.clone(), words),
            None => field_words(&field, &valid, totals_since.as_deref()),
        };
        // Where every member has a value, when some have none in places (a set of members that do not cover the map
        // alike): the maps say so and carry the edge of it.
        let count_name = format!("{field}_finite_count");
        let gaps = if file.variable(&count_name).is_some() {
            Some(shaped(&file, &count_name, &[ny, nx])?).filter(|counts| counts.iter().any(|n| *n != members as f32))
        } else { None };
        let rim = gaps.as_ref().and_then(|counts| coverage_rim(counts, members, ny, nx));
        let subtitles = subtitles_of(&roster, members, gaps.is_some(), &valid, source);
        // The statistics, then the percentile planes (experimental, opt-in): each level drawn as the mean is (the
        // field's own scale, bar and units), slug ens_pct<NN>_<field>.
        let percentile_planes = if products.iter().any(|p| p == "percentile") && !is_ptype(&field) {
            percentile_planes(&file, &field, ny, nx)?
        } else { Vec::new() };
        let statistics = ["mean", "spread", "min", "max", "pmm", "lpmm"].into_iter().map(|kind| (kind, None));
        for (kind, percentile) in statistics.chain(percentile_planes.into_iter().map(|plane| ("percentile", Some(plane)))) {
            if percentile.is_none()
                && (!products.iter().any(|p| p == kind) || file.variable(&format!("{field}_{kind}")).is_none()) { continue; }
            // A type flag (0/1 per member): the chance of the type is its probability map (>= 0.5, the share of
            // members) with the paintball and postage stamps; its mean is that same map again, and its spread, min,
            // max and matched mean say nothing the chance does not (winter products check, 24 Nov 2026: 16 such maps a
            // frame, the first cut; the collector no longer stores them either).
            if is_ptype(&field) { continue; }
            let (mut values, percentile) = match percentile {
                Some((level, values)) => (values, Some(level)),
                None => (shaped(&file, &format!("{field}_{kind}"), &[ny, nx])?, None),
            };
            // A percentile is a value of the field: drawn on the mean's scale.
            let kind = if percentile.is_some() { "mean" } else { kind };
            let (display_units, look) = if kind == "spread" {
                let (factor, shown, look) = spread_map(&field, &units, is_s2s, style.as_ref());
                values.iter_mut().for_each(|v| *v *= factor);
                (shown, look)
            } else {
                let drawn = value_map(&field, &units, is_s2s, style.as_ref());
                values.iter_mut().for_each(|v| *v = drawn.convert.apply(*v));
                (drawn.units, drawn.look)
            };
            let look = down_to_the_lowest_pressure(look, &field, is_s2s || kind == "spread", &values);
            let contours: Vec<ContourLayer> = rim.iter().filter(|_| draws_a_colour(&look, &values)).cloned().collect();
            let slug = match percentile {
                Some(level) => format!("ens_pct{}_{}", percentile_token(level), safe_component(&field, "field")),
                None => format!("ens_{kind}_{}", safe_component(&field, "field")),
            };
            rustwx_products::plot_design::name_unit_pair(&slug, drawn_unit_pair(&field, &units));
            let (target, geo) = plane_geo(out, domain, &valid, subtitles.clone(), &latitude, &longitude,
                ny, nx, projection.as_ref(), slug,
                if let Some(level) = percentile {
                    percentile_title(level, &title_words, &display_units)
                } else if members == 1 && kind == "mean" && is_observed(source) {
                    // An observed truth drawn through this path (its source line says "observed") is titled as an
                    // observation, never "forecast precipitation" over radar-gauge rainfall.
                    format!("Observed {} ({display_units})", title_words.trim_start_matches("forecast "))
                } else if members == 1 && kind == "mean" {
                    // The plain product title for one deterministic plane.
                    format!("{title_words} ({display_units})")
                } else if is_ptype(&field) && kind == "mean" {
                    format!("Chance of {title_words} (share of members)")
                } else if kind == "lpmm" {
                    // The localized PMM names its calculation radius.
                    let radius = file.variable(&format!("{field}_lpmm")).and_then(|v| v.attribute("lpmm_radius_km").and_then(|a| a.as_f64()))
                        .filter(|r| r.is_finite() && *r > 0.0)
                        .ok_or_else(|| format!("{field}_lpmm has no positive lpmm_radius_km"))?;
                    format!("Localized probability-matched mean ({} km) {title_words} ({display_units})", radius as f32)
                } else {
                    statistic_title(kind, &title_words, &display_units)
                },
                values, display_units, look, contours, true, width, height)?;
            said(&target, geo.as_ref()); written.push(target);
        }
        // A field asked for its lines and not its stamps has its members' values here for the lines alone.
        let stamps = file.variable(&format!("{field}_members")).is_some_and(|values| values.attribute("ensemble_product")
            .and_then(|a| a.as_string()).is_none_or(|word| word != SPAGHETTI_SOURCE));
        if products.iter().any(|p| p == "postage") && stamps {
            let member_name = format!("{field}_members"); let member_dim = format!("{field}_member");
            typed_shape(&file, &member_name, &[&member_dim, "south_north", "west_east"], &[members, ny, nx])?;
            let values = file.read_array::<f32>(&member_name).map_err(|e| e.to_string())?;
            let values = values.as_slice().ok_or("member diagnostic is not contiguous")?;
            let member_titles = member_stamp_identities(&file, &member_name, members);
            let drawn = value_map(&field, &units, is_s2s, style.as_ref());
            let mut look = down_to_the_lowest_pressure(drawn.look, &field, is_s2s, values);
            if style.is_some() {
                let all: Vec<f32> = values.iter().map(|v| drawn.convert.apply(*v)).collect();
                if let Some(shared) = stamp_scale(&field, &look.scale, &all) { look.scale = shared; }
            }
            let display_units = stamp_units(&drawn.units);
            for first in (0..members).step_by(16) {
                let end = (first + 16).min(members); let columns = (end - first).min(4);
                let rows = (end - first + columns - 1) / columns;
                let mut stamps: Vec<image::RgbaImage> = Vec::new();
                let mut parts = Vec::new();
                let slug = format!("ens_postage_{}_page_{}", safe_component(&field, "field"), first / 16 + 1);
                for member in first..end {
                    let member_values: Vec<f32> = values[member * ny * nx..(member + 1) * ny * nx].iter()
                        .map(|v| drawn.convert.apply(*v)).collect();
                    let part_slug = format!("{slug}_member_{}", member + 1);
                    rustwx_products::plot_design::name_unit_pair(&part_slug, drawn_unit_pair(&field, &units));
                    let (label, family) = member_titles.get(member).cloned().unwrap_or((None, None));
                    let title = stamp_title_words(member, &short_words, label.as_deref());
                    let lines = stamp_member_lines(&valid, family.as_deref());
                    let part = stamp_lines(&mut stamp_lines_cut, &lines, |subtitles| plane(out, domain, &valid, subtitles,
                        &latitude, &longitude, ny, nx, projection.as_ref(), part_slug.clone(), title.clone(),
                        member_values.clone(), display_units.clone(), look.clone(), vec![], true, 480, 360))?;
                    stamps.push(image::open(&part).map_err(|e| e.to_string())?.to_rgba8());
                    parts.push(part);
                }
                let target = layout_path(out, domain, &slug, valid.get(..10).unwrap_or(&valid),
                    &format!("{slug}_{}", safe_component(&valid, "valid")));
                if let Some(parent) = target.parent() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
                postage_sheet(columns, rows, &stamps).ok_or("a postage page drew no member")?
                    .save(&target).map_err(|e| e.to_string())?;
                for part in parts {
                    std::fs::remove_file(&part).map_err(|e| e.to_string())?;
                    // A stamp was the only file of its <slug>/<day>/ folders: leave no empty product folder behind.
                    for folder in part.ancestors().skip(1).take(2) { if std::fs::remove_dir(folder).is_err() { break; } }
                }
                println!("RENDERED\t{}", target.display()); written.push(target);
            }
        }
        let threshold_name = format!("{field}_thresholds");
        if file.variable(&threshold_name).is_none() { continue; }
        let thresholds = file.read_array_f64(&threshold_name).map_err(|e| format!("read {threshold_name}: {e}"))?;
        if thresholds.shape().len() != 1 || thresholds.values().is_empty() || thresholds.values().iter().any(|v| !v.is_finite()) {
            return Err(format!("{threshold_name} must be a nonempty finite threshold vector"));
        }
        let count = thresholds.values().len();
        let variable = file.variable(&threshold_name).ok_or("threshold metadata disappeared")?;
        if variable.dimensions().len() != 1 || variable.dimensions()[0].name() != format!("{field}_threshold") {
            return Err(format!("{threshold_name} does not use its own threshold dimension"));
        }
        let units = variable.attribute("units").and_then(|a| a.as_string()).ok_or("threshold units are missing")?.to_string();
        let probability_name = format!("{field}_probability");
        let probabilities = shaped(&file, &probability_name, &[count, ny, nx])?;
        let variable = file.variable(&probability_name).ok_or("probability metadata disappeared")?;
        let comparison = variable.attribute("comparison").and_then(|a| a.as_string()).ok_or("threshold comparison is missing")?;
        let relation = match comparison { "ge" => ">=", "gt" => ">", "le" => "<=", "lt" => "<", other => return Err(format!("unknown threshold comparison {other:?}")) };
        let counts = shaped(&file, &format!("{field}_finite_count"), &[ny, nx])?;
        validate_probability(&probabilities, &counts, members)?;
        let line_colors: Vec<rustwx_render::Color> = numbers.iter().map(|&number| member_line_color(number)).collect();
        // A paintball fills each member's area from the stored membership and outlines it. A spaghetti map draws each
        // member's own line at the limit, from the members' values: THE BREAKAGE THIS CLOSES (science check, 23 Dec
        // 2026): it was the paintball's outlines, pixel for pixel, under another title, half a cell off the line it was
        // named after.
        let member_words = (members + 63) / 64;
        let masks = if products.iter().any(|p| p == "paintball") && file.variable(&format!("{field}_paintball")).is_some() {
            let name = format!("{field}_paintball");
            typed_shape(&file, &name, &[&format!("{field}_threshold"), &format!("{field}_member_word"), "south_north", "west_east"],
                        &[count, member_words, ny, nx])?;
            Some(file.read_array::<u64>(&name).map_err(|e| e.to_string())?)
        } else { None };
        let member_values = if products.iter().any(|p| p == "spaghetti") {
            let name = format!("{field}_members");
            if file.variable(&name).is_some() {
                typed_shape(&file, &name, &[&format!("{field}_member"), "south_north", "west_east"], &[members, ny, nx])?;
                Some(file.read_array::<f32>(&name).map_err(|e| e.to_string())?)
            } else {
                // Only the statistics are here (the public frame): a member's own line needs its values.
                println!("NOT_DRAWN\tens_spaghetti_{field}\tthis file holds no member values");
                None
            }
        } else { None };
        for (index, &threshold) in thresholds.values().iter().enumerate() {
            // The producer stores float32 thresholds. Its shortest round-trip
            // spelling is both exact and readable on a product title.
            let threshold_label = format!("{}", threshold as f32);
            let (display_threshold, threshold_units) = threshold_display(&field, threshold, &units);
            // The limit in the words of the titles, for a map with nothing to draw.
            let limit = if is_ptype(&field) { title_words.clone() }
                else { format!("{title_words} {relation} {display_threshold} {threshold_units}").trim_end().to_string() };
            for contour_product in ["paintball", "spaghetti"] {
                let everybody = |cell: usize| counts[cell] == members as f32;
                let (layers, areas, reach) = if contour_product == "paintball" {
                    let Some(masks) = &masks else { continue };
                    let masks = masks.as_slice().ok_or("paintball words are not contiguous")?;
                    let holds = |member: usize, cell: usize| everybody(cell)
                        .then(|| (masks[(index * member_words + member / 64) * ny * nx + cell] >> (member % 64)) & 1 == 1);
                    let (areas, reach) = paintball_areas(ny, nx, &line_colors, holds);
                    let layers: Vec<(Vec<f32>, f64)> = if reach != Reach::Somewhere { Vec::new() } else {
                        (0..members).map(|member| ((0..ny * nx).map(|cell| holds(member, cell)
                            .map_or(f32::NAN, |held| f32::from(u8::from(held)))).collect(), 0.5)).collect()
                    };
                    (layers, Some(areas), reach)
                } else {
                    let Some(values) = &member_values else { continue };
                    let values = values.as_slice().ok_or("member diagnostic is not contiguous")?;
                    let limit = threshold as f32;
                    let holds = |member: usize, cell: usize| everybody(cell).then(|| {
                        let value = values[member * ny * nx + cell];
                        match comparison { "ge" => value >= limit, "gt" => value > limit, "le" => value <= limit, _ => value < limit }
                    });
                    let (_, reach) = paintball_areas(ny, nx, &line_colors, holds);
                    let reach = reach.of_lines(members, ny * nx, holds);
                    let layers = if reach != Reach::Somewhere { Vec::new() } else {
                        (0..members).map(|member| ((0..ny * nx).map(|cell| if everybody(cell) { values[member * ny * nx + cell] }
                            else { f32::NAN }).collect(), threshold)).collect()
                    };
                    (layers, None, reach)
                };
                let drawn = reach == Reach::Somewhere;
                let contours = rim.iter().filter(|_| drawn).cloned().chain(layers.into_iter().zip(&line_colors)
                    .map(|((data, level), color)| ContourLayer {
                        data, levels: vec![level], color: *color,
                        width: 2, labels: false, show_extrema: false, pattern: Default::default(), major_every: None, major_width: None, rules: None,
                    })).collect();
                let slug = format!("ens_{contour_product}_{}_{}_{}", safe_component(&field, "field"), comparison, safe_component(&threshold_label, "threshold"));
                let key_labels: Vec<String> = member_stamp_identities(&file, &format!("{field}_members"), members)
                    .into_iter().enumerate()
                    .map(|(i, (label, _))| label.unwrap_or_else(|| format!("Member {}", i + 1))).collect();
                let (target, geo) = plane_geo_keyed(out, domain, &valid,
                    subtitles_of(&if drawn { member_lines_words(&roster, members) } else { roster.clone() }, members,
                                 gaps.is_some(), &valid, source), &latitude, &longitude, ny, nx,
                    projection.as_ref(), slug,
                    contour_title_words(contour_product, &field, &title_words, relation, &display_threshold, &threshold_units, members),
                    vec![f32::NAN; ny * nx], units.clone(),
                    Look { scale: scales::spread_scale(1.0), legend: STEPPED, tick: None }, contours, width, height,
                    paintball_key(&key_labels, &numbers), areas.filter(|_| drawn), reach.note(members, &limit))?;
                said(&target, geo.as_ref()); written.push(target);
            }
            if !products.iter().any(|p| p == "prob") { continue; }
            let slug = format!("ens_prob_{}_{}_{}", safe_component(&field, "field"), comparison,
                               safe_component(&threshold_label, "threshold"));
            let day = valid.get(..10).unwrap_or(&valid);
            let target = layout_path(out, domain, &slug, day,
                                     &format!("{slug}_{}", safe_component(&valid, "valid")));
            let started = Instant::now();
            let plane = &probabilities[index * ny * nx..(index + 1) * ny * nx];
            let none_reach = no_chance_note(&field, plane, members, &title_words, relation, &display_threshold, &threshold_units);
            let (title, values, display_units, scale, tick) = point_probability_plane_words(&field, &title_words, relation,
                &display_threshold, &threshold_units, plane);
            let (target, geo) = render_panel_chance(PanelRequest {
                lat_deg: &latitude, lon_deg: &longitude, projection: projection.as_ref(), ny, nx,
                contours: rim.iter().filter(|_| values.iter().any(|chance| *chance > 0.0)).cloned().collect(),
                values, product_slug: slug, title, display_units, scale, cbar_tick_step: Some(tick),
                legend: scales::FLAT_STEPS, render_density: RenderDensity::default(),
                subtitle_left: subtitles.0.clone(), subtitle_center: None,
                subtitle_right: subtitles.1.clone(), width, height,
                colorbar: true, overlays: MAP_OVERLAYS.get(), annotations: None, out_path: target,
            }, none_reach)?;
            said(&target, geo.as_ref());
            println!("ENSEMBLE_PLANE\t{field}\tthreshold={threshold}\tcomparison={comparison}\tmembers={members}\trender_ms={:.3}", started.elapsed().as_secs_f64() * 1000.0);
            written.push(target);
        }
        // NMEP planes (radius, threshold, y, x): one map per radius and threshold.
        let nmep_name = format!("{field}_nmep");
        if products.iter().any(|p| p == "nmep") && file.variable(&nmep_name).is_some() {
            let radius_name = format!("{field}_nmep_radius_km");
            let radii = file.read_array_f64(&radius_name).map_err(|e| format!("read {radius_name}: {e}"))?;
            let radii: Vec<f64> = radii.values().iter().copied().collect();
            if radii.is_empty() || radii.iter().any(|r| !r.is_finite() || *r <= 0.0) {
                return Err(format!("{radius_name} must be a nonempty vector of positive radii"));
            }
            let radius_dim = format!("{field}_nmep_radius");
            let threshold_dim = format!("{field}_threshold");
            typed_shape(&file, &nmep_name, &[&radius_dim, &threshold_dim, "south_north", "west_east"],
                        &[radii.len(), count, ny, nx])?;
            let nmep_comparison = file.variable(&nmep_name).and_then(|v| v.attribute("comparison").and_then(|a| a.as_string().map(str::to_string)))
                .ok_or("NMEP comparison is missing")?;
            if nmep_comparison != comparison {
                return Err(format!("{nmep_name} compares {nmep_comparison} but its probability compares {comparison}"));
            }
            let planes = file.read_array::<f32>(&nmep_name).map_err(|e| e.to_string())?;
            let planes = planes.as_slice().ok_or("NMEP planes are not contiguous")?;
            validate_probability(planes, &counts, members)?;
            for (r, &radius) in radii.iter().enumerate() {
                let radius_label = format!("{}", radius as f32);
                for (index, &threshold) in thresholds.values().iter().enumerate() {
                    let threshold_label = format!("{}", threshold as f32);
                    let (display_threshold, threshold_units) = threshold_display(&field, threshold, &units);
                    let slug = format!("ens_nmep_{}_{}_{}_r{}km", safe_component(&field, "field"), comparison,
                                       safe_component(&threshold_label, "threshold"), safe_component(&radius_label, "radius"));
                    let target = layout_path(out, domain, &slug, valid.get(..10).unwrap_or(&valid),
                                             &format!("{slug}_{}", safe_component(&valid, "valid")));
                    let start = (r * count + index) * ny * nx;
                    // Plain words and percent, as the site names these maps: "Probability of lightning threat >= 0.15
                    // flashes km-2 5min-1 within 18.52 km (10 NM)" (never "NMEP" or "P(...)"; the bar in %).
                    let chances = &planes[start..start + ny * nx];
                    let none_reach = no_chance_note(&field, chances, members, &short_words, relation, &display_threshold, &threshold_units);
                    let (target, geo) = render_panel_chance(PanelRequest {
                        lat_deg: &latitude, lon_deg: &longitude, projection: projection.as_ref(), ny, nx,
                        contours: rim.iter().filter(|_| chances.iter().any(|chance| *chance > 0.0)).cloned().collect(),
                        values: chances.iter().map(|v| v * 100.0).collect(),
                        product_slug: slug,
                        title: nmep_title(&short_words, relation, &display_threshold, &threshold_units, radius),
                        display_units: "%".into(), scale: scales::probability_percent_scale(), cbar_tick_step: Some(10.0),
                        legend: scales::FLAT_STEPS, render_density: RenderDensity::default(),
                        subtitle_left: subtitles.0.clone(), subtitle_center: None,
                        subtitle_right: subtitles.1.clone(), width, height,
                        colorbar: true, overlays: MAP_OVERLAYS.get(), annotations: None, out_path: target,
                    }, none_reach)?;
                    said(&target, geo.as_ref());
                    written.push(target);
                }
            }
        }
    }
    Ok(written)
}

/// The percentile planes of `field` (experimental, opt-in): (level in percent, its (ny, nx) plane) for each level of
/// `{field}_percentiles`, read from `{field}_percentile` (level, south_north, west_east). None stored: none drawn.
fn percentile_planes(file: &File, field: &str, ny: usize, nx: usize) -> Result<Vec<(f64, Vec<f32>)>, String> {
    let (levels_name, planes_name) = (format!("{field}_percentiles"), format!("{field}_percentile"));
    if file.variable(&planes_name).is_none() { return Ok(Vec::new()); }
    let levels = file.read_array_f64(&levels_name).map_err(|e| format!("read {levels_name}: {e}"))?;
    let levels: Vec<f64> = levels.values().to_vec();
    if levels.is_empty() || levels.iter().any(|p| !p.is_finite() || !(0.0..=100.0).contains(p)) {
        return Err(format!("{levels_name} must be a nonempty vector of levels from 0 to 100"));
    }
    let level_dim = format!("{field}_percentile_level");
    typed_shape(file, &planes_name, &[&level_dim, "south_north", "west_east"], &[levels.len(), ny, nx])?;
    let planes = file.read_array::<f32>(&planes_name).map_err(|e| format!("read {planes_name}: {e}"))?;
    let planes = planes.as_slice().ok_or("percentile planes are not contiguous")?;
    Ok(levels.iter().enumerate().map(|(i, &p)| (p, planes[i * ny * nx..(i + 1) * ny * nx].to_vec())).collect())
}

/// A level's slug token: `10` for the 10th percentile, `2p5` for 2.5 (never `p10`: the site reads `p<number>` as a
/// postage page).
fn percentile_token(level: f64) -> String {
    let text = format!("{}", level as f32);
    text.replace('.', "p")
}

/// "Ensemble 10th percentile 1 h precipitation (in)"; the 50th is "Ensemble median ...".
fn percentile_title(level: f64, words: &str, display_units: &str) -> String {
    if level == 50.0 { return format!("Ensemble median {words} ({display_units})"); }
    let number = format!("{}", level as f32);
    let whole = level.fract() == 0.0;
    let suffix = if !whole { "th" } else {
        let n = level as i64;
        match (n % 10, n % 100) { (1, r) if r != 11 => "st", (2, r) if r != 12 => "nd", (3, r) if r != 13 => "rd", _ => "th" }
    };
    format!("Ensemble {number}{suffix} percentile {words} ({display_units})")
}

/// A neighbourhood probability's title in the site's words: the radius in km, and in nautical miles when it is a
/// whole number of them (radii are often given in NM: 18.52 km = 10 NM, 9.26 km = 5 NM).
fn nmep_title(field: &str, relation: &str, threshold: &str, units: &str, radius_km: f64) -> String {
    let nm = radius_km / 1.852;
    let miles = if (nm - nm.round()).abs() < 0.005 && nm.round() >= 1.0 { format!(" ({} NM)", nm.round() as i64) } else { String::new() };
    let units = if units.is_empty() || units == "1" { String::new() } else { format!(" {units}") };
    format!("Probability of {field} {relation} {threshold}{units} within {} km{miles}", radius_km as f32)
}

/// Additive dispatch: existing deterministic WRF invocations retain their ABI.
/// Validated presentation settings shared by the CLI and bounded resident worker.
pub struct RenderOptions {
    input: PathBuf,
    out: PathBuf,
    fields: Vec<String>,
    domain: String,
    source: String,
    /// A fixed canvas, when `--width` or `--height` names one (the other keeps 1200 or 900). Neither: each map's
    /// canvas is planned from its domain, as that domain's control maps are.
    size: Option<(u32, u32)>,
    products: Vec<String>,
}

impl RenderOptions {
    /// Parse only; this never opens a weather frame or initializes CUDA.
    pub fn parse(args: &[String]) -> Result<Self, String> {
        if args.first().map(String::as_str) != Some("--ensemble-products") {
            return Err("expected --ensemble-products".into());
        }
        let input = args.get(1).ok_or("--ensemble-products requires a CDF5 path")?;
        let mut out = None; let mut fields = Vec::new(); let mut domain = "d01".to_string();
        let mut source = match std::env::var("GPUWM_ENGINE_VERSION") {
            Ok(version) if !version.trim().is_empty() => format!("WOOF {}", version.trim()),
            _ => String::from("WOOF"),
        }; let mut width = None; let mut height = None;
        let mut products = vec!["mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti", "nmep", "lpmm", "percentile"].into_iter().map(str::to_string).collect::<Vec<_>>();
        let mut i = 2;
        while i < args.len() {
            let value = args.get(i + 1).ok_or_else(|| format!("{} requires a value", args[i]))?;
            match args[i].as_str() {
                "--out-dir" => out = Some(PathBuf::from(value)),
                "--fields" => fields = value.split(',').map(str::trim).filter(|v| !v.is_empty()).map(str::to_string).collect(),
                "--products" => products = value.split(',').map(str::trim).filter(|v| !v.is_empty()).map(str::to_string).collect(),
                "--domain" => domain = value.clone(), "--source-label" => source = value.clone(),
                "--width" => width = Some(value.parse::<u32>().map_err(|_| "invalid --width")?),
                "--height" => height = Some(value.parse::<u32>().map_err(|_| "invalid --height")?),
                // Geographic lines, labels and rings drawn over every map this
                // call paints (the same schema as rw_wrfbatch --overlays): a
                // nest's box and name over its parent, a track, a site.
                "--overlays" => {
                    let loaded = crate::annotate::MapOverlays::load(std::path::Path::new(value))?;
                    let _ = MAP_OVERLAYS.set(loaded);
                }
                other => return Err(format!("unknown ensemble product option {other}")),
            }
            i += 2;
        }
        let size = (width.is_some() || height.is_some()).then(|| (width.unwrap_or(1200), height.unwrap_or(900)));
        if size.is_some_and(|(width, height)| width < 160 || height < 120) {
            return Err("ensemble map dimensions must be at least 160x120".into());
        }
        if products.is_empty() || products.iter().any(|p| !["mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti", "nmep", "lpmm", "percentile"].contains(&p.as_str())) {
            return Err("ensemble products must name mean,spread,min,max,prob,paintball,postage,pmm,spaghetti,nmep,lpmm,percentile".into());
        }
        Ok(Self { input: PathBuf::from(input), out: out.ok_or("--out-dir is required")?, fields, domain, source, size, products })
    }

    pub fn render_at(&self, input: &Path, out: &Path) -> Result<(), String> {
        // One layout per call: a fixed size never inherits the auto layout an earlier call of a resident worker set.
        if self.size.is_some() {
            rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Fixed);
        }
        render(input, out, &self.fields, &self.domain, &self.source, self.size, &self.products).map(|_| ())
    }
}

pub fn try_cli(args: &[String]) -> Option<Result<(), String>> {
    if args.first().map(String::as_str) == Some("--ensemble-sheet") {
        return Some(compose_family_sheet(args));
    }
    if args.first().map(String::as_str) == Some("--ensemble-diagnostic-reduce-abi") {
        println!("{}", crate::ensemble_reduce::ABI);
        return Some(Ok(()));
    }
    if args.first().map(String::as_str) == Some("--ensemble-diagnostic-reduce") {
        return Some(crate::ensemble_reduce::cli(args));
    }
    if args.first().map(String::as_str) == Some("--ensemble-diagnostic-dump") {
        return Some(dump_diagnostic(args));
    }
    if args.first().map(String::as_str) == Some("--ensemble-products-abi") {
        std::hint::black_box(PERCENTILE_MARKER);
        println!("{ABI}"); return Some(Ok(()));
    }
    if args.first().map(String::as_str) != Some("--ensemble-products") { return None; }
    Some(RenderOptions::parse(args).and_then(|options| options.render_at(&options.input, &options.out)))
}

/// Whether a member record's string is one line of display text, as `_stamp_text` in gpuwm/ensemble/batch_products.py
/// reads it: a JSON object or array (a lineage record's canonical identity, whole or cut) is never a label.
///
/// THE BREAKAGE THIS CLOSES (a 10-member HRRR ensemble, 14 Dec 2026): the lineage rows' own "label" is that JSON,
/// and the paintball key printed it for all ten members ('"cycle":"2026-12-14T17","donor":{},"family":"hrrr",...')
/// in rows across the top of the map, once the whole domain was drawn and the key's corner no longer cut away.
fn display_text(text: &str) -> bool {
    let text = text.trim();
    !text.is_empty() && !text.starts_with(['{', '[']) && !text.contains(['\n', '\r'])
}

/// One stamp's (member label, family line) from optional parent family and member label. The label goes in the
/// title where "Member N" stood, so a stamp title is no longer than before; the family goes on the subtitle line.
/// A label that already starts with its family (`rrfs`, `rrfs-l06`, `RRFS m01` for family `rrfs`/`RRFS`) does not
/// repeat it. Breakage this prevents (REFS fold check, 8 Dec 2026): "<family> <member> composite reflectivity"
/// was cut on every 480 px stamp ("rrfs-ens m001 composite reflectivi...") and read "hrrr hrrr", "rrfs rrfs-l06".
fn stamp_identity(family: Option<&str>, label: Option<&str>) -> (Option<String>, Option<String>) {
    // "ai" and "physics" sort members for family products; they are not a family a stamp names (as in Python).
    let fam = family.map(str::trim)
        .filter(|s| display_text(s) && !s.eq_ignore_ascii_case("ai") && !s.eq_ignore_ascii_case("physics"));
    let lbl = label.map(str::trim).filter(|s| display_text(s));
    let names = |l: &str, f: &str| {
        l.len() >= f.len() && l.is_char_boundary(f.len()) && l[..f.len()].eq_ignore_ascii_case(f)
            && l[f.len()..].chars().next().map_or(true, |c| !c.is_alphanumeric())
    };
    match (fam, lbl) {
        (Some(f), Some(l)) if names(l, f) => (Some(l.to_string()), None),
        (Some(f), Some(l)) => (Some(l.to_string()), Some(f.to_string())),
        (None, Some(l)) => (Some(l.to_string()), None),
        (Some(f), None) => (None, Some(f.to_string())),
        (None, None) => (None, None),
    }
}

/// A member record's family as its stamps name it, read as `_member_stamp_metadata` and `_stamp_family` in
/// gpuwm/ensemble/batch_products.py read it: the first of the record's `family`, its provenance's `family`, its
/// `parent_family` and its provenance's `parent_family` that names a family. An internal word ("ai", "physics": they
/// sort members for family products) or a value that is not one line of text names none, and the next is read; a
/// source id is drawn in capitals (hrrr -> HRRR).
///
/// THE BREAKAGE THIS CLOSES (the lineage rows of a 10-member HRRR ensemble, 14 Dec 2026): `parent_family` was read
/// before `family` and then dropped as "physics", so a member of family "hrrr" was read as having none, and a run of
/// HRRR and RRFS members had no family line where Python's stamps name HRRR and RRFS.
fn record_family(row: &serde_json::Value) -> Option<String> {
    let provenance = row.get("provenance").filter(|p| p.is_object());
    [row.get("family"), provenance.and_then(|p| p.get("family")),
     row.get("parent_family"), provenance.and_then(|p| p.get("parent_family"))]
        .into_iter().flatten().filter_map(|value| value.as_str()).find_map(stamp_family)
}

/// One family value as a stamp draws it (`_stamp_family`): None for an internal word or a value that is not one line
/// of text, a lower-case source id in capitals, anything else as written.
fn stamp_family(value: &str) -> Option<String> {
    let text = value.trim();
    if !display_text(text) || text.eq_ignore_ascii_case("ai") || text.eq_ignore_ascii_case("physics") {
        return None;
    }
    let mut chars = text.chars();
    let source_id = chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '-'));
    Some(if source_id { text.to_ascii_uppercase() } else { text.to_string() })
}

fn parse_string_list_attr(raw: Option<String>, members: usize) -> Option<Vec<String>> {
    let raw = raw?;
    let parsed: Vec<String> = serde_json::from_str(&raw).ok()?;
    (parsed.len() == members).then_some(parsed)
}

fn member_stamp_identities(file: &File, member_var: &str, members: usize) -> Vec<(Option<String>, Option<String>)> {
    let var = file.variable(member_var);
    let read_str = |key: &str| -> Option<String> {
        var.as_ref()
            .and_then(|v| v.attribute(key).and_then(|a| a.as_string().map(str::to_string)))
            .or_else(|| file.attribute(key).and_then(|a| a.as_string().map(str::to_string)))
    };
    let labels = parse_string_list_attr(read_str("member_labels"), members);
    let families = parse_string_list_attr(read_str("member_families"), members);
    if labels.is_some() || families.is_some() {
        return (0..members)
            .map(|i| {
                let f = families.as_ref().and_then(|v| v.get(i)).map(String::as_str);
                let l = labels.as_ref().and_then(|v| v.get(i)).map(String::as_str);
                stamp_identity(f, l)
            })
            .collect();
    }
    if let Some(meta_raw) = file.attribute("ensemble_member_metadata").and_then(|a| a.as_string().map(str::to_string)) {
        if let Ok(rows) = serde_json::from_str::<Vec<serde_json::Value>>(&meta_raw) {
            if rows.len() == members {
                return record_stamp_identities(&rows, &member_numbers(file, members));
            }
        }
    }
    member_numbers(file, members).into_iter().enumerate()
        .map(|(i, number)| ((number != i + 1).then(|| format!("Member {number}")), None)).collect()
}

/// Each member's number from 1 as the run's order counts it: from the file's member records ([`stamp_order_numbers`]),
/// else from its `ensemble_member_order`, else its place. Its name and the colour of its line follow it.
/// THE BREAKAGE THIS PREVENTS (ten members, 23 Dec 2026): maps drawn from members 6 to 10 while the rest still ran called
/// them "Member 1" to "Member 5", in those members' colours.
fn member_numbers(file: &File, members: usize) -> Vec<usize> {
    let list = |name: &str| file.attribute(name).and_then(|a| a.as_string().map(str::to_string))
        .and_then(|text| serde_json::from_str::<Vec<serde_json::Value>>(&text).ok()).filter(|rows| rows.len() == members);
    let order = list("ensemble_member_order");
    match list("ensemble_member_metadata") {
        Some(rows) => stamp_order_numbers(&rows, order.as_deref()),
        None => stamp_order_numbers(&vec![serde_json::Value::Null; members], order.as_deref()),
    }
}

/// Whether the members of this file count differently (`ensemble_weighting`, gpuwm/ensemble/member_weights.py).
fn unequal_weights(file: &File) -> bool {
    let weights: Vec<f64> = file.attribute("ensemble_weighting").and_then(|a| a.as_string().map(str::to_string))
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|receipt| receipt.get("member_weights")?.as_array()
            .map(|rows| rows.iter().filter_map(|row| row.get("weight")?.as_f64()).collect()))
        .unwrap_or_default();
    weights.iter().any(|weight| *weight != weights[0])
}

/// Each member's (label, family line) from the run's member records, built as Python's `_member_stamp_metadata`
/// (gpuwm/ensemble/batch_products.py) builds the `member_labels` and `member_families` it writes beside a member
/// plane, then read as those are ([`stamp_identity`]), so an aggregate that carries only the records draws the stamps
/// a Python-written one does:
/// - the label is the record's first one-line `member_label`, `label`, `key` or `member_tag`, else "Member N", N the
///   member's place in the run's order ([`stamp_order_numbers`]);
/// - the family line names only what tells the members apart: the member's family ([`record_family`], else its start
///   source) where families differ, its source member where those differ, and its start cycle where cycles differ
///   ("17Z", or "7 Dec 18Z" when the cycles fall on more than one day and nothing else is on the line; "Init 17Z"
///   alone). With nothing to tell apart there is no family line.
///
/// THE BREAKAGE THIS CLOSES (fold check of the ensemble map shape, a 10-member time-lagged HRRR run, 14 Dec 2026):
/// read here, `parent_family` came before `family` and was then dropped as "physics", so members of families
/// "hrrr" and "rrfs" under parent family "physics" had no family line where Python's name HRRR and RRFS; and the
/// time-lagged members, which Python tells apart by start cycle ("Init 17Z", "Init 16Z"), were not told apart.
fn record_stamp_identities(rows: &[serde_json::Value], numbers: &[usize]) -> Vec<(Option<String>, Option<String>)> {
    let line = |value: Option<&serde_json::Value>| {
        value.and_then(|v| v.as_str()).map(str::trim).filter(|text| display_text(text)).map(str::to_string)
    };
    let starts: Vec<(String, String, String)> = rows
        .iter()
        .map(|row| {
            let provenance = row.get("provenance").filter(|p| p.is_object());
            let both = |key: &str| [row.get(key), provenance.and_then(|p| p.get(key))];
            let source = both("source").into_iter().flatten().filter_map(|v| v.as_str()).find_map(stamp_family);
            let member = both("source_member").into_iter().find_map(line).unwrap_or_default();
            let cycle = both("cycle").into_iter().find_map(line).filter(|c| is_stamp_cycle(c))
                .map(|c| c.chars().take(13).collect()).unwrap_or_default();
            (record_family(row).or(source).unwrap_or_default(), member, cycle)
        })
        .collect();
    let distinct = |part: fn(&(String, String, String)) -> &str| {
        starts.iter().map(part).collect::<std::collections::HashSet<_>>().len()
    };
    let differ = [distinct(|s| &s.0) > 1, distinct(|s| &s.1) > 1, distinct(|s| &s.2) > 1];
    let whole_date = distinct(|s| s.2.get(..10).unwrap_or(s.2.as_str())) > 1 && !(differ[0] || differ[1]);
    let families: Vec<String> = starts
        .iter()
        .map(|(family, member, cycle)| {
            let mut parts: Vec<String> = Vec::new();
            if differ[0] && !family.is_empty() {
                parts.push(family.clone());
            }
            if differ[1] && !member.is_empty() {
                parts.push(member.clone());
            }
            if differ[2] && !cycle.is_empty() {
                let text = stamp_cycle(cycle, whole_date);
                parts.push(if parts.is_empty() { format!("Init {text}") } else { text });
            }
            parts.join(" ")
        })
        .collect();
    let any_family = families.iter().any(|family| !family.is_empty());
    rows.iter()
        .zip(numbers)
        .zip(&families)
        .enumerate()
        .map(|(i, ((row, number), family))| {
            let own = ["member_label", "label", "key", "member_tag"].into_iter().find_map(|key| line(row.get(key)));
            // "Member N" with N the member's place is what a stamp without a label says already.
            let label = own.or_else(|| (*number != i + 1).then(|| format!("Member {number}")));
            stamp_identity(any_family.then_some(family.as_str()), label.as_deref())
        })
        .collect()
}

/// Each member's number from 1 as the run's order counts it (`_stamp_order_numbers`): the ladder variant its record's
/// physics arm names ("m0003-base" is the order's member 4), else its `member_id` + 1 (`order` where the records name
/// none), else its place.
fn stamp_order_numbers(rows: &[serde_json::Value], order: Option<&[serde_json::Value]>) -> Vec<usize> {
    let ids: Vec<Option<u64>> = rows.iter().map(|row| row.get("member_id").and_then(|v| v.as_u64())).collect();
    let ids = if ids.iter().all(Option::is_some) { Some(ids) } else {
        order.map(|order| order.iter().map(|v| v.as_u64()).collect())
    };
    let places: Vec<usize> = ids
        .and_then(|ids: Vec<Option<u64>>| ids.into_iter().collect::<Option<Vec<u64>>>())
        .filter(|ids| ids.len() == rows.len() && ids.iter().collect::<std::collections::HashSet<_>>().len() == ids.len())
        .map(|ids| ids.into_iter().map(|id| id as usize + 1).collect())
        .unwrap_or_else(|| (1..=rows.len()).collect());
    let mut numbers = Vec::with_capacity(rows.len());
    for row in rows {
        let recipe_arm = || row.get("perturbation_recipe").filter(|r| r.is_object()).and_then(|r| r.get("physics_arm"));
        let arm = match row.get("physics_arm") {
            Some(value) => Some(value),
            None => recipe_arm(),
        };
        let variant = arm.and_then(|v| v.as_str()).and_then(|arm| {
            let bytes = arm.as_bytes();
            (bytes.len() >= 6 && bytes[0] == b'm' && bytes[1..5].iter().all(u8::is_ascii_digit) && bytes[5] == b'-')
                .then(|| arm[1..5].parse::<usize>().ok())
                .flatten()
        });
        match variant {
            Some(index) => numbers.push(index + 1),
            None => return places,
        }
    }
    let distinct: std::collections::HashSet<_> = numbers.iter().collect();
    if distinct.len() == numbers.len() { numbers } else { places }
}

/// Whether a start cycle reads as one (`YYYY-MM-DDTHH` or `YYYY-MM-DD HH` at its start), as `_stamp_start` asks.
fn is_stamp_cycle(cycle: &str) -> bool {
    let b = cycle.as_bytes();
    let digits = |range: std::ops::Range<usize>| b[range].iter().all(u8::is_ascii_digit);
    b.len() >= 13 && digits(0..4) && b[4] == b'-' && digits(5..7) && b[7] == b'-' && digits(8..10)
        && matches!(b[10], b'T' | b' ') && digits(11..13)
}

/// A start cycle as a stamp's family line writes it (`_stamp_cycle`): "18Z", or "7 Dec 18Z" with `whole_date`.
fn stamp_cycle(cycle: &str, whole_date: bool) -> String {
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let hour = format!("{}Z", &cycle[11..13]);
    if !whole_date {
        return hour;
    }
    let day: u32 = cycle[8..10].parse().unwrap_or(0);
    let month = cycle[5..7].parse::<usize>().ok().and_then(|m| m.checked_sub(1)).and_then(|m| MONTHS.get(m));
    format!("{day} {} {hour}", month.unwrap_or(&"?"))
}

/// The title of one postage stamp: the member's label when it has one, else `Member N` (its family, when known,
/// is on the subtitle line: `stamp_member_lines`).
#[cfg(test)]
fn stamp_title_with_label(member: usize, field: &str, member_label: Option<&str>) -> String {
    stamp_title_words(member, field_title(field), member_label)
}

/// [`stamp_title_with_label`] with the field's words given (a total names its period: [`field_words`]'s short form,
/// "Member 3 24 h total precipitation").
fn stamp_title_words(member: usize, words: &str, member_label: Option<&str>) -> String {
    match member_label.map(str::trim).filter(|s| !s.is_empty()) {
        Some(label) => format!("{label} {words}"),
        None => format!("Member {} {words}", member + 1),
    }
}

/// The units a postage stamp's colour bar names, in the spelling every map header prints them in ("°F", "m²/s²",
/// "mm/h"). THE BREAKAGE THIS CLOSES (3.0.18 header lane, 17 Dec 2026): the stamps drew the lane's spelling over their
/// bars, "degF", "m2 s-2", "mm h-1", beside full-size maps of the same field titled in °F, m²/s² and mm/h.
fn stamp_units(display_units: &str) -> String {
    rustwx_render::chrome_plan::fixed_display_units(display_units)
}

/// The title of one postage stamp. The units stand on the stamp's own colour bar; in the title they pushed
/// "Member 10 composite reflectivity (dBZ)" past the 480 px stamp and the title was cut.
#[cfg(test)]
fn stamp_title(member: usize, field: &str) -> String {
    stamp_title_with_label(member, field, None)
}

/// An empty postage page of `columns` x `rows` cells of `cell` pixels in the page colour of its first stamp (its top-left
/// pixel, opaque), as the comparison sheets do. A page whose last row is not full showed its unused stamps as
/// transparent black before.
fn postage_page(columns: usize, rows: usize, cell: (u32, u32), first: &image::RgbaImage) -> image::RgbaImage {
    let corner = first.get_pixel(0, 0).0;
    image::RgbaImage::from_pixel(columns as u32 * cell.0, rows as u32 * cell.1, image::Rgba([corner[0], corner[1], corner[2], 255]))
}

/// The postage page of `stamps`, in member order, `columns` to a row. Each stamp has a 480 x 360 cell. When a stamp is
/// taller (a header no line keeps on the stamp's rows, such as a title too long for its row, laid out whole), every
/// cell is as tall as the tallest stamp, and each stamp stands at its cell's bottom so the maps of a row stand at one height. A
/// page of 480 x 360 stamps is the page drawn before. None: no stamp.
///
/// THE BREAKAGE THIS PREVENTS (3.0.16 fold, 15 Dec 2026): the page put each stamp at a fixed 360-row step, so a stamp
/// laid out on a taller canvas lost its bottom rows (map, colour bar) under the next row's stamps, or past the page.
fn postage_sheet(columns: usize, rows: usize, stamps: &[image::RgbaImage]) -> Option<image::RgbaImage> {
    let first = stamps.first()?;
    let cell = stamps.iter().fold(STAMP, |(width, height), stamp| (width.max(stamp.width()), height.max(stamp.height())));
    let mut page = postage_page(columns, rows, cell, first);
    for (position, stamp) in stamps.iter().enumerate() {
        let x = (position % columns) as u32 * cell.0;
        let y = (position / columns) as u32 * cell.1 + (cell.1 - stamp.height());
        image::imageops::overlay(&mut page, stamp, i64::from(x), i64::from(y));
    }
    Some(page)
}

fn compose_family_sheet(args: &[String]) -> Result<(), String> {
    #[derive(serde::Deserialize)]
    struct Request { rows: Vec<Vec<PathBuf>>, output: PathBuf, title: String, valid_time: String }
    let input = args.get(1).ok_or("--ensemble-sheet needs a JSON request")?;
    let request: Request = serde_json::from_slice(&std::fs::read(input).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if request.rows.is_empty() || request.rows[0].is_empty()
        || request.rows.iter().any(|row| row.len() != request.rows[0].len()) {
        return Err("ensemble sheet needs rectangular nonempty panel rows".into());
    }
    let rows: Result<Vec<Vec<image::RgbaImage>>, String> = request.rows.par_iter().map(|row|
        row.iter().map(|path| image::open(path).map(|image| image.to_rgba8()).map_err(|e| e.to_string())).collect()
    ).collect();
    let sheet = crate::compare::compose_sheet_rows(&rows?, &crate::compare::SheetHeader {
        title: request.title, subtitle: format!("valid {} UTC", request.valid_time),
    })?;
    if let Some(parent) = request.output.parent() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
    sheet.save(&request.output).map_err(|e| e.to_string())?;
    println!("RENDERED\t{}", request.output.display());
    Ok(())
}

#[cfg(test)]
mod title_tests {
    use super::*;

    #[test]
    fn neighbourhood_probabilities_read_plainly_in_percent() {
        // An ensemble map review (11 Dec 2026): "NMEP: P(...)" with a fraction bar read as code.
        assert_eq!(nmep_title("lightning threat", ">=", "0.15", "flashes km-2 5min-1", 18.52),
                   "Probability of lightning threat >= 0.15 flashes km-2 5min-1 within 18.52 km (10 NM)");
        assert_eq!(nmep_title("composite reflectivity", ">=", "30", "dBZ", 9.26),
                   "Probability of composite reflectivity >= 30 dBZ within 9.26 km (5 NM)");
        assert_eq!(nmep_title("1 h precipitation", ">=", "0.5", "in", 40.0),
                   "Probability of 1 h precipitation >= 0.5 in within 40 km");
        assert!(!nmep_title("x", ">=", "1", "1", 18.52).contains("NMEP"));
        match scales::probability_percent_scale() {
            rustwx_render::ColorScale::Discrete(d) => {
                assert_eq!(d.levels.first().copied(), Some(0.0));
                assert_eq!(d.levels.last().copied(), Some(100.0));
                assert!(d.mask_below.is_some_and(|clear| clear > 0.0 && clear < 1e-6), "only a chance of zero is clear");
            }
            _ => panic!("discrete"),
        }
    }

    #[test]
    fn type_paintballs_and_stamps_read_plainly() {
        assert_eq!(contour_title("paintball", "ptype_snow", ">=", &"0.5", &"1", 2),
                   "Paintball: snow at the valid time (each member where it shows)");
        // A stamp carries no unit in its title (its own bar has it): no "1" after a type flag.
        assert_eq!(stamp_title(0, "ptype_ice_pellets"), "Member 1 sleet at the valid time");
        assert_eq!(stamp_title(1, "freezing_rain_total"), "Member 2 freezing rain since the start (liquid)");
        assert_eq!(contour_title("spaghetti", "snow_10to1_total", ">=", &"4", &"in", 2),
                   "Spaghetti: snowfall since the start, 10:1 (snow and sleet) >= 4 in");
        // Every title starts with a capital and names its form (an ensemble map review, 11 Dec 2026).
        assert_eq!(contour_title("paintball", "refl", ">=", &"40", &"dBZ", 2), "Paintball: composite reflectivity >= 40 dBZ");
    }

    #[test]
    fn fields_take_their_own_scales() {
        // Lightning threat: the single run's LTG1, LTG2 and LTG3 classes on their threshold bar, not the 0-100 ramp
        // (LTG1 and LTG2 took the ramp until 18 Dec 2026).
        for (field, slug) in [("ltg1", "lightning_threat_1"), ("ltg2", "lightning_threat_2"), ("ltg3", "lightning_threat_3")] {
            let ltg = field_style(field, "flashes km-2 5min-1").unwrap_or_else(|| panic!("{field}: lightning threat style"));
            match &ltg.scale {
                rustwx_render::ColorScale::Discrete(d) => assert!(d.levels.iter().any(|&l| (l - 0.01).abs() < 1e-6) && *d.levels.last().unwrap() <= 50.0, "{field}"),
                _ => panic!("{field}: discrete"),
            }
            assert_eq!(ltg.title, rustwx_models::plot_recipe(slug).expect("recipe").title, "{field}");
            assert_eq!(ltg.display_units, "flashes km-2 5min-1", "{field}");
            assert!(spread_as_amount(field), "{field}");
            assert!(field_title(field).starts_with("lightning threat"), "{field}: {}", field_title(field));
        }
        // The severe and pressure maps of an ensemble (20 Dec 2026 list): the single run's colours for each, a plain
        // title, and a spread bar of the field's own size.
        let top_of = |field: &str, units: &str| {
            let (_, _, look) = spread_map(field, units, false, field_style(field, units).as_ref());
            let rustwx_render::ColorScale::Discrete(ladder) = look.scale else { panic!("{field}: a ladder") };
            *ladder.levels.last().unwrap()
        };
        for (field, units, shown, top) in [("sbcape", "J kg-1", "J kg-1", 1000.0), ("mlcape", "J kg-1", "J kg-1", 1000.0),
            ("mucape", "J kg-1", "J kg-1", 1000.0), ("srh_0_1km", "m2 s-2", "m2 s-2", 150.0), ("srh_0_3km", "m2 s-2", "m2 s-2", 150.0),
            ("shear_0_6km", "m s-1", "kt", 20.0), ("stp_fixed", "1", "1", 2.0), ("hail", "mm", "mm", 25.0)] {
            let style = field_style(field, units).unwrap_or_else(|| panic!("{field}: the single run's style"));
            // Hail's bar says "mm (25.4 mm = 1 in)".
            assert!(style.display_units.starts_with(shown), "{field}: {}", style.display_units);
            assert_ne!(field_title(field), field, "a map title is words, not a code");
            assert_eq!(top_of(field, units), top, "{field}");
        }
        for (field, units) in [("mslp", "hPa"), ("z500", "m")] {
            assert!(s2s_scale(field, "mean").is_some() && field_title(field) != field && top_of(field, units) < 100.0);
            assert!(!statistic_title("mean", field_title(field), units).contains("mean mean"));
        }
        // Tower winds and shear: the 10 m wind's scale and units.
        let w10 = field_style("wind10", "m s-1").expect("10 m wind");
        for f in ["wind49m", "wind61m", "wind139m", "shear_10_15km"] {
            let st = field_style(f, "m s-1").unwrap_or_else(|| panic!("{f}"));
            assert_eq!(st.display_units, w10.display_units);
            assert_eq!(format!("{:?}", st.scale), format!("{:?}", w10.scale));
        }
        assert_eq!(top_of("wind139m", "m s-1"), 20.0);
        assert_eq!(top_of("visibility", "m"), 10_000.0);
        assert_eq!(depth_top("thick_layer"), Some(DEPTH_TOP_THICK_LAYER));
        assert!(spread_as_amount("rain_total") && spread_as_amount("qpf_1h") && spread_as_amount("ltg3") && !spread_as_amount("refl"));
    }

    /// The bar of every value map and spread map shows, at each value, the colour the map has there. With the stepped
    /// bar every one of these maps had, the upper half of a class wore the colour of the class above.
    #[test]
    fn the_bar_shows_the_maps_own_colour_at_every_value() {
        for system in [rustwx_products::plot_design::UnitSystem::Us, rustwx_products::plot_design::UnitSystem::Metric] {
            let _units = rustwx_products::plot_design::enter_unit_system(system);
            for (field, units) in [("temperature2", "K"), ("dewpoint2", "K"), ("humidity2", "%"), ("wind10", "m s-1"),
                ("gust", "m s-1"), ("refl", "dBZ"), ("uh", "m2 s-2"), ("uh01", "m2 s-2"), ("sbcape", "J kg-1"),
                ("srh_0_1km", "m2 s-2"), ("shear_0_6km", "m s-1"), ("stp_fixed", "1"), ("rain_total", "mm"),
                ("qpf_1h", "mm"), ("snow_10to1_total", "mm"), ("freezing_rain_rate", "mm h-1"), ("ice_accretion", "mm"),
                ("visibility", "m"), ("hail", "mm"), ("ltg3", "flashes km-2 5min-1"), ("mslp", "hPa"), ("z500", "m")] {
                let style = field_style(field, units);
                let mean = value_map(field, units, false, style.as_ref()).look;
                let (_, _, spread) = spread_map(field, units, false, style.as_ref());
                for (kind, look) in [("mean", mean), ("spread", spread)] {
                    let cmap = rustwx_render::build_colormap(&look.scale, rustwx_render::ColormapBuildOptions {
                        render_density: rustwx_render::StaticPlotStyle::OperationalFast.render_density(RenderDensity::default()),
                        legend: look.legend });
                    let levels = look.scale.resolved_discrete().levels;
                    let mut worst = (0u32, 0.0);
                    for class in levels.windows(2) {
                        for part in [0.1, 0.3, 0.5, 0.7, 0.9] {
                            let value = class[0] + part * (class[1] - class[0]);
                            let map = cmap.map(value);
                            if map.a == 0 { continue; }
                            let bar = rustwx_render::legend_color_at_rel(&cmap, look.legend.mode,
                                rustwx_render::legend_tick_rel(&cmap, value).expect("a value on the bar"));
                            let apart = [(map.r, bar.r), (map.g, bar.g), (map.b, bar.b)].iter()
                                .map(|&(a, b)| u32::from(a.abs_diff(b))).max().unwrap();
                            if apart > worst.0 { worst = (apart, value); }
                        }
                    }
                    // Reflectivity goes from dark red to white between two of the bar's pixels at 60 dBZ.
                    assert!(worst.0 <= 16, "{field} {kind}, {system:?}: at {} the bar is {} off the map", worst.1, worst.0);
                }
            }
        }
    }

    /// Each member's line shows on the light page (3 to 1, the least a line needs) and is told from every other's.
    ///
    /// Before, the lines of members 1, 3, 5 ... were pale colours darkened to 3 to 1 and the names darkened further to
    /// 7 to 1, so 3 of 8, 5 of 10, 10 of 16 and 30 of 40 names were nearer to another member's line than to their own.
    #[test]
    fn a_members_name_stands_after_its_own_line_and_the_lines_are_apart() {
        let linear = |c: u8| { let c = f64::from(c) / 255.0; if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) } };
        let contrast = |c: rustwx_render::Color| 1.05 / (0.2126 * linear(c.r) + 0.7152 * linear(c.g) + 0.0722 * linear(c.b) + 0.05);
        // Distance in CIE Lab, enough to tell a repeated colour from two of a kind.
        let lab = |c: rustwx_render::Color| {
            let [r, g, b] = [linear(c.r), linear(c.g), linear(c.b)];
            let f = |t: f64| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
            let (x, y, z) = (f((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047), f(0.2126 * r + 0.7152 * g + 0.0722 * b),
                             f((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883));
            [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
        };
        let lines: Vec<rustwx_render::Color> = (1..=40).map(member_line_color).collect();
        for (k, line) in lines.iter().enumerate() {
            assert!(contrast(*line) >= 3.0, "member {}: {:.2} to 1", k + 1, contrast(*line));
        }
        // The colours of 3.0.20 were 32, 16, 16 and 7 apart, and nearer still once darkened to show as lines.
        for (members, least) in [(8usize, 45.0), (10, 29.0), (16, 23.0), (40, 14.0)] {
            for a in 0..members { for b in a + 1..members {
                let (p, q) = (lab(lines[a]), lab(lines[b]));
                let apart = (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>().sqrt();
                assert!(apart >= least, "members {} and {} of {members}: {apart:.1}", a + 1, b + 1);
            } }
        }
        // The key's pieces of line are the lines' own colours, by the members' numbers.
        let labels: Vec<String> = (1..=8).map(|n| format!("Member {n}")).collect();
        let key = paintball_key(&labels, &(1..=8).collect::<Vec<_>>());
        for (k, entry) in key.iter().enumerate() {
            assert_eq!((entry.label.as_str(), entry.color), (labels[k].as_str(), lines[k]));
        }
        // A set without its members 2 and 3 keeps member 4's colour.
        assert_eq!(paintball_key(&labels[..2], &[1, 4])[1].color, lines[3]);
    }

    #[test]
    fn a_hosts_own_fields_have_words_and_limits_read_in_the_maps_units() {
        // A field a host adds to the ensemble table is drawn with its words, never its code.
        for (field, title) in [("flash_rate", "model flash rate"), ("cu_top_t", "convective cloud-top temperature"),
            ("thick_layer", "cloud layer depth across 0 to -20 C"), ("wind49m", "49 m wind speed"),
            ("wind139m", "139 m wind speed"), ("shear_10_15km", "10-15 km wind shear")] {
            assert_eq!(field_title(field), title);
        }
        // The limits of the default table in the units of their mean maps, here in the United States and elsewhere.
        use rustwx_products::plot_design::{UnitSystem, enter_unit_system};
        let limit = |field: &str, stored: f64, units: &str| {
            let (number, units) = threshold_display(field, stored, units);
            format!("{number} {units}").trim_end().to_string()
        };
        for (field, stored, units, here, elsewhere) in [
            ("temperature2_cold", 277.59000396728516, "K", "40 °F", "4.4 °C"),
            ("temperature2", 308.15, "K", "95 °F", "35 °C"),
            ("temperature2_below_freezing", 273.15, "K", "32 °F", "0 °C"),
            ("dewpoint2", 293.15, "K", "68 °F", "20 °C"),
            ("gust", 25.0, "m s-1", "48.6 kt (25 m/s)", "48.6 kt (25 m/s)"),
            ("shear_0_6km", 20.0, "m s-1", "38.9 kt (20 m/s)", "38.9 kt (20 m/s)"),
            ("qpf_1h", 25.0, "mm", "0.98 in (25 mm)", "25 mm"),
            ("rain_total", 50.8, "mm", "2 in", "50.8 mm"),
            ("freezing_rain_total", 1.0, "mm", "0.04 in (1 mm)", "1 mm"),
            ("freezing_rain_rate", 5.0, "mm h-1", "0.2 in/h (5 mm/h)", "5 mm/h"),
            ("ice_accretion", 6.35, "mm", "0.25 in", "6.35 mm"),
            ("snow_10to1_total", 101.6, "mm", "4 in", "10.16 cm"),
            ("hail", 25.4, "mm", "25.4 mm (1 in)", "25.4 mm (1 in)"),
            ("visibility", 400.0, "m", "400 m", "400 m"),
            ("refl", 40.0, "dBZ", "40 dBZ", "40 dBZ"),
            ("mslp", 990.0, "hPa", "990 hPa", "990 hPa"),
            ("stp_fixed", 3.0, "1", "3", "3"),
        ] {
            assert_eq!(limit(field, stored, units), here, "{field}");
            let _metric = enter_unit_system(UnitSystem::Metric);
            assert_eq!(limit(field, stored, units), elsewhere, "{field}, metric");
        }
    }

    #[test]
    fn an_ensemble_title_never_prints_a_lanes_unit_spelling() {
        // Every field the ensemble threshold table carries (gpuwm/ensemble/batch_products.py PRODUCT_THRESHOLDS), in
        // the units it stores: each statistic title, as the header composes it, and each threshold, name their units
        // in the display spelling. 3.0.17 printed "Ensemble max freezing rain rate (mm h-1)", "Probability of wind
        // gust >= 15 m s-1", "... updraft helicity >= 75 m2 s-2".
        use rustwx_render::chrome_plan::{PlanHeaderText, display_units};
        let lane_only = [" s-1", " h-1", " s-2", "m2 ", "kg-1", "m-2"];
        let valid = "2026-12-14_18:00:00";
        for (field, units, threshold) in [
            ("wind10", "m s-1", 10.0), ("gust", "m s-1", 15.0), ("refl", "dBZ", 35.0), ("temperature2", "K", 273.15),
            ("dewpoint2", "K", 293.15), ("uh", "m2 s-2", 75.0), ("uh01", "m2 s-2", 10.0), ("uh02", "m2 s-2", 25.0),
            ("uh03", "m2 s-2", 25.0), ("humidity2", "%", 15.0), ("visibility", "m", 1000.0),
            ("temperature2_below_freezing", "K", 273.15), ("freezing_rain_rate", "mm h-1", 1.0),
            ("freezing_rain_total", "mm", 1.0), ("ice_accretion", "mm", 6.35), ("qpf_1h", "mm", 12.7),
            ("rain_total", "mm", 25.4), ("snow_nbm_total", "mm", 101.6), ("ice_pellets_total", "mm", 6.35),
        ] {
            let (number, spelled) = threshold_display(field, threshold, units);
            let probability = point_probability_plane(field, ">=", &number, &spelled, &[]).0;
            assert!(lane_only.iter().all(|raw| !probability.contains(raw)), "{field}: {probability:?}");
            if let Some(style) = field_style(field, units) {
                let stamp = stamp_units(&style.display_units);
                assert!(lane_only.iter().all(|raw| !format!("{stamp} ").contains(raw)) && stamp != "degF",
                        "{field}: a postage stamp's bar names {stamp:?}");
                let (words, _) = field_words(field, valid, None);
                for kind in ["mean", "spread", "max", "min", "pmm"] {
                    let title = statistic_title(kind, &words, &style.display_units);
                    let drawn = PlanHeaderText::compose(Some(&title), Some(style.display_units.as_str()), Some("Valid Mon 14 Dec 18Z"),
                                                     None, None).title;
                    assert!(lane_only.iter().all(|raw| !drawn.contains(raw)), "{field}: {drawn:?}");
                }
            }
        }
        assert_eq!(threshold_display("gust", 15.0, "m s-1"), ("29.2".to_string(), "kt (15 m/s)".to_string()));
        assert_eq!(threshold_display("freezing_rain_rate", 1.0, "mm h-1"), ("0.04".to_string(), "in/h (1 mm/h)".to_string()));
        assert_eq!(threshold_display("uh", 75.0, "m2 s-2"), ("75".to_string(), display_units("m2 s-2")));
    }

    #[test]
    fn a_probability_no_member_reaches_says_so_and_not_no_values() {
        let note = zero_probability_note(&[0.0; 6], 4, "500 hPa geopotential height", ">=", "5880", "m").unwrap();
        assert_eq!(note, "0 % everywhere: 500 hPa geopotential height >= 5880 m, in none of the 4 members");
        assert_eq!(no_chance_note("ptype_snow", &[0.0; 6], 10, "snow at the valid time", ">=", "0.5", "1").unwrap(),
                   "0 % everywhere: snow at the valid time, in none of the 10 members");
        assert!(zero_probability_note(&[0.0, 0.25, 0.0], 4, "x", ">=", "1", "m").is_none());
        // A set whose members do not cover the map alike: no member where they all have a value.
        assert_eq!(zero_probability_note(&[0.0, f32::NAN], 4, "x", ">=", "1", "m").unwrap(),
                   "0 % wherever all members have a value: x >= 1 m, in none of the 4 members");
        assert!(zero_probability_note(&[f32::NAN; 3], 4, "x", ">=", "1", "m").is_none());
        assert!(zero_probability_note(&[], 4, "x", ">=", "1", "m").is_none());
    }

    #[test]
    fn point_probabilities_read_plainly_in_percent() {
        // A storm-scale-8 pooled run (11 Dec 2026): "P(composite reflectivity >= 35 dBZ)" over a 0-1 fraction bar.
        let (title, values, units, scale, tick) = point_probability_plane("refl", ">=", "35", "dBZ", &[0.0, 0.125, 1.0]);
        assert_eq!(title, "Probability of composite reflectivity >= 35 dBZ");
        assert!(!title.contains("P(") && !title.contains("fraction"));
        assert_eq!(values, vec![0.0, 12.5, 100.0]);
        assert_eq!(units, "%");
        assert_eq!(tick, 10.0);
        assert_eq!(format!("{scale:?}"), format!("{:?}", scales::probability_percent_scale()));
        // A dimensionless threshold carries no "1"; a type flag's probability is its chance.
        assert_eq!(point_probability_plane("ltg3", ">=", "0.5", "1", &[]).0, "Probability of lightning threat >= 0.5");
        assert_eq!(point_probability_plane("ptype_snow", ">=", "0.5", "1", &[0.5]).0, "Chance of snow at the valid time");
        assert_eq!(point_probability_plane("ptype_snow", ">=", "0.5", "1", &[0.5]).1, vec![50.0]);
    }

    #[test]
    fn map_polish_titles_scales_and_paintball_key() {
        // pmm is never a word on a map.
        assert_eq!(kind_title("pmm"), "probability-matched mean");
        assert_eq!(kind_title("lpmm"), "localized probability-matched mean");
        assert_eq!(kind_title("mean"), "mean");
        // An observed plane says so; a forecast source does not.
        assert!(is_observed("observed: NOAA MRMS (radar-gauge QPE, Pass 2)"));
        assert!(!is_observed("WOOF"));
        // Rain windows: their own tops on the same classes, one colour per band, the window's one scale.
        let top = |field: &str| match field_style(field, "mm").expect("rain style").scale {
            rustwx_render::ColorScale::Discrete(d) => {
                assert_eq!(d.colors.len(), d.levels.len() - 1, "{field}");
                *d.levels.last().unwrap()
            }
            _ => panic!("a discrete scale"),
        };
        assert_eq!((top("qpf_1h"), top("qpf_3h"), top("qpf_6h")), (3.0, 6.0, 8.0));
        assert_eq!(top("rain_total"), 30.0);
        assert_eq!(rain_window_hours("rain_total"), None);
        // The ensemble's 1 h scale is the single run's 1 h map's, class for class and colour for colour.
        let single = rustwx_products::viewer::operational_style_for_store_variable("apcp_1h",
            &serde_json::to_value(rustwx_core::FieldSelector::surface(rustwx_core::CanonicalField::TotalPrecipitation)).unwrap(),
            "mm", rustwx_core::ModelId::WrfGdex).expect("the single run's 1 h style");
        assert_eq!(field_style("qpf_1h", "mm").unwrap().scale.resolved_discrete(), single.scale.resolved_discrete());
        // The key: one label per member after its line, in the members' order (the renderer draws it top down in the
        // bar's slot beside the map; tests/ensemble_member_key.rs holds where).
        let labels: Vec<String> = ["HRRR start (control)", "RRFS start", "Wetter ground and warmer sea"].iter().map(|s| s.to_string()).collect();
        let key = paintball_key(&labels, &[1, 2, 3]);
        assert_eq!(key.iter().map(|entry| entry.label.as_str()).collect::<Vec<_>>(), labels);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn a_whole_globe_takes_the_single_runs_globe_canvas_at_the_default_size() {
        let (ny, nx) = (91usize, 180usize);
        let lat: Vec<f32> = (0..ny * nx).map(|c| -90.0 + (c / nx) as f32 * 2.0).collect();
        let lon: Vec<f32> = (0..ny * nx).map(|c| -180.0 + (c % nx) as f32 * 2.0).collect();
        assert!(is_whole_globe(&lat, &lon));
        assert_eq!(ensemble_canvas(1200, 900, &lat, &lon), (1800, 1000));
        // A size the caller names is kept, and a regional grid keeps the default.
        assert_eq!(ensemble_canvas(1600, 1200, &lat, &lon), (1600, 1200));
        let region_lat: Vec<f32> = lat.iter().map(|v| 30.0 + v / 9.0).collect();
        let region_lon: Vec<f32> = lon.iter().map(|v| -100.0 + v / 9.0).collect();
        assert!(!is_whole_globe(&region_lat, &region_lon));
        assert_eq!(ensemble_canvas(1200, 900, &region_lat, &region_lon), (1200, 900));
    }
    /// Outside the United States an ensemble's amounts, chances and ice are in mm and cm, like the single run's maps.
    #[test] fn a_metric_ensemble_reads_in_millimetres_and_centimetres() {
        use rustwx_products::plot_design::{UnitSystem, enter_unit_system};
        let _metric = enter_unit_system(UnitSystem::Metric);
        let shown = |field: &str, mm: f64| { let (n, u) = threshold_display(field, mm, "mm"); format!("{n} {u}") };
        assert_eq!(shown("snow_10to1_total", 152.4), "15.24 cm");
        assert_eq!(shown("ice_pellets_total", 6.35), "6.35 mm");
        assert_eq!(shown("freezing_rain_total", 12.7), "12.7 mm");
        for (field, units, factor) in [("snow_10to1_total", "cm", 0.1_f32), ("ice_pellets_total", "mm", 1.0)] {
            let amount = winter_amount_presentation(field).expect("drawn by class");
            assert_eq!(amount.display_units, units, "{field}");
            assert!((amount.convert.apply(100.0) - 100.0 * factor).abs() < 1e-3, "{field}");
        }
        let ice = value_map("ice_accretion", "mm", false, None);
        assert_eq!((ice.units.as_str(), ice.convert.apply(25.4)), ("mm", 25.4));
        let (factor, units, look) = spread_map("ice_accretion", "mm", false, None);
        let rustwx_render::ColorScale::Discrete(ladder) = look.scale else { panic!("a ladder") };
        assert_eq!((factor, units.as_str(), *ladder.levels.last().unwrap()), (1.0, "mm", 12.5));
        assert_eq!(value_map("freezing_rain_rate", "mm h-1", false, None).units, "mm/h");
        assert_eq!(field_style("temperature2", "K").unwrap().display_units, "degC");
    }
    #[test] fn a_pressure_bar_goes_down_to_a_deep_storm_and_stays_as_it_is_otherwise() {
        let look = |field: &str| value_map(field, if field == "mslp" { "hPa" } else { "m" }, false, None).look;
        let levels = |look: &Look| look.scale.resolved_discrete().levels;
        let usual = levels(&look("mslp"));
        assert_eq!((usual[0], *usual.last().unwrap()), (960.0, 1040.0));
        for (pressures, low) in [([960.0_f32, 1002.0], 960.0), ([959.0, f32::NAN], 920.0), ([931.9, 1002.0], 920.0),
                                 ([915.0, 1002.0], 880.0), ([300.0, 1002.0], 840.0), ([f32::NAN; 2], 960.0)] {
            let drawn = levels(&down_to_the_lowest_pressure(look("mslp"), "mslp", false, &pressures));
            assert_eq!((drawn.len(), drawn[0], *drawn.last().unwrap()), (usual.len(), low, 1040.0), "{pressures:?}");
            assert!(drawn.windows(2).all(|class| class[0] < class[1]));
        }
        // A seasonal mean keeps its fixed scale, for its weeks are compared; no other field is touched.
        assert_eq!(levels(&down_to_the_lowest_pressure(look("mslp"), "mslp", true, &[931.9])), usual);
        assert_eq!(levels(&down_to_the_lowest_pressure(look("z500"), "z500", false, &[1.0])), levels(&look("z500")));
    }
    #[test] fn a_stamp_title_names_the_member_and_field_without_units() {
        assert_eq!(stamp_title(13, "refl"), format!("Member 14 {}", field_title("refl")));
        assert!(!stamp_title(13, "refl").contains('('));
    }
    #[test] fn postage_stamp_titles_name_the_member_and_the_subtitle_its_family() {
        let id = |f: Option<&str>, l: Option<&str>| stamp_identity(f, l);
        assert_eq!(id(Some("RRFS"), Some("m01")), (Some("m01".into()), Some("RRFS".into())));
        assert_eq!(id(Some("rrfs-ens"), Some("m001-l06")), (Some("m001-l06".into()), Some("rrfs-ens".into())));
        // A label that already names its family does not repeat it.
        assert_eq!(id(Some("hrrr"), Some("hrrr")), (Some("hrrr".into()), None));
        assert_eq!(id(Some("rrfs"), Some("rrfs-l06")), (Some("rrfs-l06".into()), None));
        assert_eq!(id(Some("RRFS"), Some("RRFS m01")), (Some("RRFS m01".into()), None));
        assert_eq!(id(Some("rrfs"), Some("rrfsx")), (Some("rrfsx".into()), Some("rrfs".into())));
        assert_eq!(id(Some("HRRR"), None), (None, Some("HRRR".into())));
        assert_eq!(id(None, None), (None, None));
        // The title is no longer than "Member N <field>": the label stands where "Member N" stood.
        assert_eq!(stamp_title_with_label(0, "refl", Some("m001-l06")), "m001-l06 composite reflectivity");
        assert_eq!(stamp_title_with_label(2, "refl", None), "Member 3 composite reflectivity");
    }
    #[test] fn a_member_stamp_leads_its_subtitle_with_the_family_and_falls_back_to_the_plain_lines() {
        let valid = "2026-12-07_06:00:00";
        assert_eq!(stamp_member_lines(valid, None), stamp_valid_lines(valid).to_vec());
        assert_eq!(stamp_member_lines(valid, Some("rrfs-ens")),
                   vec!["rrfs-ens | Valid Mon 7 Dec 2026 06Z".to_string(), "rrfs-ens | Valid 7 Dec 06Z".to_string(),
                        "rrfs-ens | 7 Dec 06Z".to_string(), "Valid Mon 7 Dec 2026 06Z".to_string(),
                        "Mon 7 Dec 2026 06Z".to_string(), "7 Dec 06Z".to_string()]);
        // The family line that does not fit falls back through the shared cut counter.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let lines = stamp_member_lines(valid, Some("rrfs-ens"));
        let (result, said) = advisory::hold(|| stamp_lines(&mut cut, &lines, stamp_row(26, &drawn)));
        assert!(result.is_ok() && said.is_empty() && cut == 1);
        assert_eq!(*drawn.borrow(), [lines[0].clone(), lines[1].clone()]);
    }
    #[test] fn member_stamp_labels_read_from_netcdf_attributes_and_fallback_when_absent() {
        use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
        let dir = std::env::temp_dir().join(format!("rw-stamp-labels-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let labelled_path = dir.join("labelled.nc");
        {
            let mut schema = Schema::new(NcFormat::Cdf5);
            let m = schema.def_dim("refl_member", 2, false).unwrap();
            let y = schema.def_dim("south_north", 2, false).unwrap();
            let x = schema.def_dim("west_east", 2, false).unwrap();
            let v = schema.def_var("refl_members", NcType::Float, &[m, y, x]).unwrap();
            schema.put_var_attr(v, "member_labels", AttrValue::Text(r#"["m01","m05"]"#.into())).unwrap();
            schema.put_var_attr(v, "member_families", AttrValue::Text(r#"["RRFS","HRRR"]"#.into())).unwrap();
            let mut w = NcWriter::create(&labelled_path, schema).unwrap();
            w.write_var(v, VarData::F32(&[0.0f32; 8])).unwrap();
            w.finish().unwrap();
        }
        let f = File::open(&labelled_path).unwrap();
        let labels = member_stamp_identities(&f, "refl_members", 2);
        assert_eq!(labels, vec![(Some("m01".into()), Some("RRFS".into())), (Some("m05".into()), Some("HRRR".into()))]);

        let plain_path = dir.join("plain.nc");
        {
            let mut schema = Schema::new(NcFormat::Cdf5);
            let m = schema.def_dim("refl_member", 2, false).unwrap();
            let y = schema.def_dim("south_north", 2, false).unwrap();
            let x = schema.def_dim("west_east", 2, false).unwrap();
            let v = schema.def_var("refl_members", NcType::Float, &[m, y, x]).unwrap();
            let mut w = NcWriter::create(&plain_path, schema).unwrap();
            w.write_var(v, VarData::F32(&[0.0f32; 8])).unwrap();
            w.finish().unwrap();
        }
        let fp = File::open(&plain_path).unwrap();
        assert_eq!(member_stamp_identities(&fp, "refl_members", 2), vec![(None, None), (None, None)]);

        // Lineage rows whose own "label" is their canonical JSON identity (14 Dec 2026): no label is
        // drawn from it, so the paintball key and stamps say "Member N"; a later plain key is still read.
        let lineage_path = dir.join("lineage.nc");
        {
            let identity = |member: u32| serde_json::json!({"cycle": "2026-12-14T17", "member": member}).to_string();
            let rows = serde_json::json!([
                {"label": identity(0), "family": "hrrr", "parent_family": "physics"},
                {"label": identity(1), "member_tag": "m02", "family": "hrrr", "parent_family": "physics"},
            ]);
            let mut schema = Schema::new(NcFormat::Cdf5);
            schema.put_global_attr("ensemble_member_metadata", AttrValue::Text(rows.to_string())).unwrap();
            let m = schema.def_dim("refl_member", 2, false).unwrap();
            let y = schema.def_dim("south_north", 2, false).unwrap();
            let x = schema.def_dim("west_east", 2, false).unwrap();
            let v = schema.def_var("refl_members", NcType::Float, &[m, y, x]).unwrap();
            let mut w = NcWriter::create(&lineage_path, schema).unwrap();
            w.write_var(v, VarData::F32(&[0.0f32; 8])).unwrap();
            w.finish().unwrap();
        }
        let fl = File::open(&lineage_path).unwrap();
        // Both are HRRR members (family "hrrr" under parent_family "physics") from one start: nothing tells them
        // apart, so there is no family line, as in Python (record_stamp_identities).
        assert_eq!(member_stamp_identities(&fl, "refl_members", 2), vec![(None, None), (Some("m02".into()), None)]);

        // Maps from part of the members (23 Dec 2026): members 6, 7 and 10 of ten keep their numbers and their colours,
        // from the records or, without records, from the order; and their unequal weights are read.
        for (case, records) in [("records", true), ("order", false)] {
            let path = dir.join(format!("part-{case}.nc"));
            let mut schema = Schema::new(NcFormat::Cdf5);
            schema.put_global_attr("ensemble_member_order", AttrValue::Text("[5, 6, 9]".into())).unwrap();
            if records {
                let rows = serde_json::json!([{"member_id": 5, "weight": 1.0}, {"member_id": 6}, {"member_id": 9}]);
                schema.put_global_attr("ensemble_member_metadata", AttrValue::Text(rows.to_string())).unwrap();
            }
            let shares = serde_json::json!({"member_weights": [{"member_id": 5, "weight": 1.0},
                {"member_id": 6, "weight": 1.0}, {"member_id": 9, "weight": if records { 3.0 } else { 1.0 }}]});
            schema.put_global_attr("ensemble_weighting", AttrValue::Text(shares.to_string())).unwrap();
            let x = schema.def_dim("west_east", 1, false).unwrap();
            let v = schema.def_var("refl_mean", NcType::Float, &[x]).unwrap();
            let mut w = NcWriter::create(&path, schema).unwrap();
            w.write_var(v, VarData::F32(&[0.0f32])).unwrap();
            w.finish().unwrap();
            let file = File::open(&path).unwrap();
            assert_eq!(member_numbers(&file, 3), vec![6, 7, 10], "{case}");
            assert_eq!(member_stamp_identities(&file, "refl_members", 3).into_iter().map(|(l, _)| l).collect::<Vec<_>>(),
                       ["Member 6", "Member 7", "Member 10"].map(|l| Some(l.to_string())), "{case}");
            assert_eq!(unequal_weights(&file), records, "{case}");
        }
        // A frame drawn without member 2 of four, which did not finish: the others keep their numbers, and so their colours,
        // through a loop (24 Dec 2026: the fifth member's storms took the fourth's colour from the hour it was lost).
        let left = serde_json::json!([0, 2, 3]);
        assert_eq!(stamp_order_numbers(&vec![serde_json::Value::Null; 3], left.as_array().map(|ids| ids.as_slice())), vec![1, 3, 4]);
        // Repeated or missing numbers: the members' places, as before.
        let numbers = |ids: serde_json::Value| stamp_order_numbers(ids.as_array().unwrap(), None);
        assert_eq!(numbers(serde_json::json!([{"member_id": 4}, {"member_id": 4}])), vec![1, 2]);
        assert_eq!(numbers(serde_json::json!([{"member_id": 4}, {}])), vec![1, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test] fn stamps_drawn_from_member_records_say_what_pythons_say() {
        // Each case's labels and family lines are what Python's _member_stamp_metadata gives for the same records
        // (run on a development machine at this commit's tree, 15 Dec 2026) and writes as member_labels / member_families; the stamps
        // drawn from the records alone must be the stamps drawn from those attributes (stamp_identity).
        use serde_json::json;
        let lagged = |hour: &str| json!({"label": json!({"cycle": format!("2026-12-14T{hour}")}).to_string(), "family": "hrrr",
                                         "parent_family": "physics", "source": "hrrr", "cycle": format!("2026-12-14T{hour}"),
                                         "physics_arm": "base"});
        let cases: Vec<(&str, Vec<serde_json::Value>, Vec<&str>, Option<Vec<&str>>)> = vec![
            ("mixed", vec![json!({"family": "hrrr", "parent_family": "physics", "source": "hrrr", "cycle": "2026-12-14T17"}),
                           json!({"family": "rrfs", "parent_family": "physics", "source": "rrfs", "cycle": "2026-12-14T17"})],
             vec!["Member 1", "Member 2"], Some(vec!["HRRR", "RRFS"])),
            ("lagged", vec![lagged("17"), lagged("16"), lagged("15")],
             vec!["Member 1", "Member 2", "Member 3"], Some(vec!["Init 17Z", "Init 16Z", "Init 15Z"])),
            ("days", vec![json!({"family": "gfs", "cycle": "2026-12-07T18"}), json!({"family": "gfs", "cycle": "2026-12-08T00"})],
             vec!["Member 1", "Member 2"], Some(vec!["Init 7 Dec 18Z", "Init 8 Dec 00Z"])),
            ("family_and_cycle", vec![json!({"family": "hrrr", "cycle": "2026-12-14T17"}), json!({"family": "rrfs", "cycle": "2026-12-14T16"})],
             vec!["Member 1", "Member 2"], Some(vec!["HRRR 17Z", "RRFS 16Z"])),
            ("source_member", vec![json!({"source": "gefs", "source_member": "p01", "cycle": "2026-12-14T12"}),
                                   json!({"source": "gefs", "source_member": "p02", "cycle": "2026-12-14T12"})],
             vec!["Member 1", "Member 2"], Some(vec!["p01", "p02"])),
            ("ladder", vec![json!({"family": "gfs", "physics_arm": "m0003-base"}),
                            json!({"family": "gfs", "perturbation_recipe": {"physics_arm": "m0007-thompson"}})],
             vec!["Member 4", "Member 8"], None),
            ("source_only", vec![json!({"source": "gfs"}), json!({"provenance": {"source": "ifs"}})],
             vec!["Member 1", "Member 2"], Some(vec!["GFS", "IFS"])),
            ("labels", vec![json!({"member_label": "RRFS m01", "label": "ignored", "family": "rrfs"}),
                            json!({"key": "hrrr-m02", "family": "hrrr"})],
             vec!["RRFS m01", "hrrr-m02"], Some(vec!["RRFS", "HRRR"])),
            ("same", vec![json!({"family": "hrrr", "parent_family": "physics", "cycle": "2026-12-14T17"}); 2],
             vec!["Member 1", "Member 2"], None),
        ];
        // A stamp as drawn: its title's label ("Member N" when it has none) and its family line.
        let drawn = |identities: Vec<(Option<String>, Option<String>)>| -> Vec<(String, Option<String>)> {
            identities.into_iter().enumerate()
                .map(|(i, (label, family))| (label.unwrap_or_else(|| format!("Member {}", i + 1)), family))
                .collect()
        };
        for (name, rows, labels, families) in cases {
            let from_attributes = drawn((0..rows.len())
                .map(|i| stamp_identity(families.as_ref().map(|f| f[i]), Some(labels[i])))
                .collect());
            assert_eq!(drawn(record_stamp_identities(&rows, &stamp_order_numbers(&rows, None))), from_attributes, "{name}");
        }
    }
    #[test] fn a_member_records_family_is_read_as_python_reads_it() {
        // _member_stamp_metadata: family, provenance family, parent_family, provenance parent_family, the first
        // that _stamp_family keeps; an internal word or a JSON value names none and the next is read.
        let family = |row: serde_json::Value| record_family(&row);
        assert_eq!(family(serde_json::json!({"parent_family": "physics", "family": "hrrr"})), Some("HRRR".into()));
        assert_eq!(family(serde_json::json!({"family": "hrrr", "parent_family": "ai"})), Some("HRRR".into()));
        assert_eq!(family(serde_json::json!({"family": "ai", "provenance": {"family": "rrfs-ens", "parent_family": "physics"}})),
                   Some("RRFS-ENS".into()));
        assert_eq!(family(serde_json::json!({"family": "physics", "parent_family": "gfs"})), Some("GFS".into()));
        assert_eq!(family(serde_json::json!({"family": "AIFS Single"})), Some("AIFS Single".into()));
        assert_eq!(family(serde_json::json!({"family": "{\"cycle\":\"2026-12-14T17\"}", "parent_family": "Physics"})), None);
        assert_eq!(family(serde_json::json!({"parent_family": "physics"})), None);
        assert_eq!(family(serde_json::json!({"family": 3})), None);
    }
    #[test] fn an_ensemble_title_names_its_units_once_in_the_spelling_of_the_control_map() {
        // The header each map is drawn with: PlanHeaderText::compose of the title and units the panel request
        // carries (render.rs draw_planned_chrome). THE BREAKAGE THIS CLOSES (a 10-member HRRR ensemble on its planned
        // canvas, 14 Dec 2026): "Ensemble mean 2 m temperature (degF) (°F)", "Ensemble max 2-5 km updraft helicity
        // (m2 s-2) (m²/s²)". Each control map's own title and units: rw_wrfbatch's 2 m temperature (degF), its UH
        // (wrf_process.rs pushes UP_HELI_MAX in m2/s2) and its 10 m wind (kt).
        use rustwx_render::chrome_plan::PlanHeaderText;
        let valid = "2026-12-14_18:00:00";
        let header = |title: &str, units: &str| {
            PlanHeaderText::compose(Some(title), Some(units), Some("Valid Mon 14 Dec 18Z"), None, None).title
        };
        for (field, units, control_title, control_units) in [
            ("temperature2", "K", "2m AGL Temperature", "degF"),
            ("uh", "m2 s-2", "Updraft Helicity 2-5 km", "m2/s2"),
            ("wind10", "m s-1", "10m AGL Wind Speed and Direction", "kt"),
        ] {
            let style = field_style(field, units).unwrap_or_else(|| panic!("{field} has a style"));
            let control = header(control_title, control_units);
            let (_, spelled) = control.rsplit_once(" (").unwrap_or_else(|| panic!("{control} names no units"));
            let spelled = format!("({spelled}");
            let (words, _) = field_words(field, valid, None);
            let units = &style.display_units;
            for title in [statistic_title("mean", &words, units), statistic_title("spread", &words, units),
                          statistic_title("max", &words, units), statistic_title("pmm", &words, units),
                          percentile_title(90.0, &words, units), format!("{words} ({units})")] {
                let drawn = header(&title, units);
                assert_eq!(drawn.matches('(').count(), title.matches('(').count(),
                           "{field}: {drawn:?} names its units twice (title {title:?}, units {units:?})");
                assert!(drawn.ends_with(&spelled), "{field}: {drawn:?} does not name its units as the control map does: {control:?}");
            }
        }
    }
    #[test] fn unused_postage_stamps_take_the_page_colour() {
        let stamp = image::RgbaImage::from_pixel(480, 360, image::Rgba([246, 248, 250, 255]));
        let page = postage_page(4, 4, STAMP, &stamp);
        assert_eq!((page.width(), page.height()), (1920, 1440));
        assert_eq!(page.get_pixel(1919, 1439).0, [246, 248, 250, 255]);
    }
    /// Latitudes and longitudes of a 3 km Lambert conformal grid of `ny` x `nx` points centred on 38.5 N 97.5 W
    /// (the HRRR / RRFS CONUS frame: true latitude 38.5, standard longitude -97.5), spherical earth.
    fn conus_lambert_grid(ny: usize, nx: usize) -> (Vec<f32>, Vec<f32>) {
        let (r, dx) = (6_370_000.0f64, 3_000.0f64);
        let (phi1, lam0) = (38.5f64.to_radians(), -97.5f64.to_radians());
        let n = phi1.sin();
        let t = |phi: f64| (std::f64::consts::FRAC_PI_4 + phi / 2.0).tan();
        let f = phi1.cos() * t(phi1).powf(n) / n;
        let rho0 = r * f / t(phi1).powf(n);
        let (mut lat, mut lon) = (Vec::with_capacity(ny * nx), Vec::with_capacity(ny * nx));
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 - (nx - 1) as f64 / 2.0) * dx;
                let y = (j as f64 - (ny - 1) as f64 / 2.0) * dx;
                let rho = (x * x + (rho0 - y) * (rho0 - y)).sqrt();
                let theta = x.atan2(rho0 - y);
                lat.push((2.0 * (r * f / rho).powf(1.0 / n).atan() - std::f64::consts::FRAC_PI_2).to_degrees() as f32);
                lon.push((lam0 + theta / n).to_degrees() as f32);
            }
        }
        (lat, lon)
    }
    /// A postage stamp of a 3 km CONUS member (1799 x 1059 points drawn in a 480 x 360 stamp, about five points per
    /// pixel) draws a small echo. THE BREAKAGE THIS CLOSES: a member whose only echo was a few points at or above the
    /// scale floor got no pixel at all (each pixel takes the value at its centre), while the empty-map note, which
    /// reads the values, stayed off, so the stamp was blank with no "No values to plot" (REFS m001, 8 Dec 2026). The
    /// echo here is m001's own three points at or above 10 dBZ that 13Z (11.57, 10.28, 10.12 dBZ, an L of three
    /// points), placed on the CONUS grid; moving it must change the stamp, and only near the two places.
    #[test] fn a_conus_member_stamp_draws_a_three_point_echo() {
        let (ny, nx) = (1059usize, 1799usize);
        let (lat, lon) = conus_lambert_grid(ny, nx);
        let style = field_style("refl", "dBZ").expect("the reflectivity style");
        let dir = std::env::temp_dir().join(format!("rw-stamp-echo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stamp = |j: usize, i: usize, slug: &str| {
            let mut values = vec![-35.0f32; ny * nx];
            for (dj, di, v) in [(0usize, 0usize, 11.57f32), (0, 1, 10.28), (1, 0, 10.12)] {
                values[(j + dj) * nx + i + di] = v;
            }
            values.iter_mut().for_each(|v| *v = style.convert.apply(*v));
            let path = plane(&dir, "d01", "2026-12-08_13:00:00", ("rrfs-ens".into(), "2026-12-08_13:00:00".into()),
                             &lat, &lon, ny, nx, None, slug.into(), "m001 composite reflectivity".into(), values,
                             style.display_units.clone(),
                             Look { scale: style.scale.clone(), legend: value_legend(Some(&style)), tick: None }, vec![], true, 480, 360).unwrap();
            image::open(&path).unwrap().to_rgba8()
        };
        let mut changed = Vec::new();
        for (j, i) in [(529usize, 900usize), (700, 1301), (301, 451), (850, 333)] {
            let here = stamp(j, i, &format!("here_{j}_{i}"));
            let there = stamp(200, 1600, &format!("there_{j}_{i}"));
            let differing: Vec<(u32, u32)> = here.enumerate_pixels().zip(there.pixels())
                .filter(|((_, _, a), b)| a != b).map(|((x, y, _), _)| (x, y)).collect();
            changed.push(((j, i), differing.len()));
            assert!(!differing.is_empty(), "the echo at point ({j}, {i}) drew no pixel on the stamp");
            assert!(differing.len() <= 8, "moving three points changed {} pixels", differing.len());
        }
        eprintln!("stamp pixels changed by moving the echo: {changed:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test] fn roster_mask_is_checked() {
        assert!(validate_probability(&[0.3, f32::NAN], &[10.0, 9.0], 10).is_ok());
        assert!(validate_probability(&[0.3, 0.2], &[10.0, 9.0], 10).is_err());
        assert!(validate_probability(&[1.1], &[10.0], 10).is_err());
        assert!(validate_probability(&[0.5], &[11.0], 10).is_err());
    }
    #[test] fn a_full_map_keeps_its_roster_and_its_source() {
        let valid = "2026-10-02_18:00:00";
        let (left, right) = subtitles_of("20 members", 20, false, valid, "ArWen");
        assert_eq!(left, "20 members | Valid Fri 2 Oct 2026 18Z");
        assert_eq!(right, "source: ArWen");
        // One plane is a deterministic field, not an ensemble of one.
        assert_eq!(subtitles_of("1 member", 1, false, valid, "ArWen").0, "Valid Fri 2 Oct 2026 18Z");
        // Members that do not cover the map alike: the blank places are explained.
        assert_eq!(subtitles_of("20 members", 20, true, valid, "ArWen").0,
                   "20 members, drawn where all have a value | Valid Fri 2 Oct 2026 18Z");
        // Drawn from the members that finished.
        assert_eq!(subtitles_of(&roster_words(9, 10), 9, false, valid, "ArWen").0,
                   "9 of 10 members | Valid Fri 2 Oct 2026 18Z");
    }
    #[test] fn the_hour_of_a_run_is_counted_from_its_start() {
        let half = Some("2026-01-24_21:30:00");
        assert!(on_the_hour("2026-01-24_22:30:00", half) && on_the_hour("2026-01-25_00:30:00", half));
        assert!(!on_the_hour("2026-01-24_23:00:00", half) && !on_the_hour("2026-01-24_21:45:00", half));
        let full = Some("2026-01-24_21:00:00");
        assert!(on_the_hour("2026-01-24_22:00:00", full) && !on_the_hour("2026-01-24_22:15:00", full));
        assert!(on_the_hour("2026-01-24_22:00:00", None) && !on_the_hour("2026-01-24_22:30:00", None));
        assert!(on_the_hour("week 3", None));
    }
    #[test] fn a_valid_time_reads_as_words() {
        assert_eq!(valid_text("2026-12-08_01:00:00"), "Tue 8 Dec 2026 01Z");
        assert_eq!(valid_text("2026-12-08_01:15:00"), "Tue 8 Dec 2026 01:15Z");
        assert_eq!(valid_text("2024-02-29T23:00:00"), "Thu 29 Feb 2024 23Z");
        assert_eq!(valid_text("1970-01-01_00:00:00"), "Thu 1 Jan 1970 00Z");
        assert_eq!(valid_text("1944-09-14_12:00:00"), "Thu 14 Sep 1944 12Z");
        assert_eq!(valid_text("2000-03-01_06:30:00"), "Wed 1 Mar 2000 06:30Z");
        // Not the aggregate's form: left as it is.
        assert_eq!(valid_text("week 3"), "week 3");
        assert_eq!(valid_text_short("2026-12-08_01:00:00"), "8 Dec 01Z");
        assert_eq!(valid_text_short("week 3"), "week 3");
        assert_eq!(valid_text("2026-13-08_01:00:00"), "2026-13-08_01:00:00");
        assert_eq!(stamp_valid_lines("2026-12-08_01:00:00"), ["Valid Tue 8 Dec 2026 01Z".to_string(), "Tue 8 Dec 2026 01Z".to_string(), "8 Dec 01Z".to_string()]);
    }
    #[test] fn stamps_share_one_scale_fitted_like_the_single_run_map() {
        use rustwx_render::ColorScale;
        // Sixteen members of a 100 x 100 grid between 40 and 57 F.
        let (nx, ny) = (100usize, 100usize);
        let members: Vec<f32> = (0..16 * ny * nx).map(|i| 40.0 + 15.0 * ((i % (ny * nx)) as f32 / (ny * nx) as f32)
            + (i / (ny * nx)) as f32 * 0.1).collect();
        let fixed = field_style("temperature2", "K").expect("2 m temperature style").scale;
        let ColorScale::Discrete(ref ladder) = fixed else { panic!("a discrete ladder") };
        assert!(ladder.levels.first().copied().unwrap() <= -50.0 && ladder.levels.last().copied().unwrap() >= 110.0);
        let fitted = stamp_scale("temperature2", &fixed, &members).expect("fitted");
        let ColorScale::Discrete(fitted) = fitted else { panic!("a discrete ladder") };
        let (low, high) = (fitted.levels[0], *fitted.levels.last().unwrap());
        // The members' 2nd and 98th percentiles (about 40.3 and 56.2 F) to whole 5 F: 40 to 60 F, bands of 1 F.
        assert_eq!((low, high), (40.0, 60.0));
        assert!(fitted.levels[1] - fitted.levels[0] <= 1.0 + 1e-9, "{:?}", &fitted.levels[..3]);
        // Fields whose single-run maps keep their fixed ladder keep it on the stamps.
        let below = field_style("temperature2_below_freezing", "K").expect("below-freezing style").scale;
        assert!(stamp_scale("temperature2_below_freezing", &below, &members).is_some());
        // Visibility takes the single run's ladder in metres (0 to 16,000 m, the aviation limits), not a 0-100 ramp.
        let visibility = field_style("visibility", "m").expect("visibility style");
        let ColorScale::Discrete(ref vis) = visibility.scale else { panic!("a discrete ladder") };
        assert_eq!(*vis.levels.last().unwrap(), 16000.0, "{:?}", vis.levels);
        assert_eq!(visibility.legend_mode, LegendMode::Thresholds);
        let dew = field_style("dewpoint2", "K").expect("2 m dew point style").scale;
        let ColorScale::Discrete(dew) = stamp_scale("dewpoint2", &dew, &members).expect("fitted") else { panic!() };
        assert_eq!((dew.levels[0], *dew.levels.last().unwrap()), (40.0, 60.0));
        for field in ["refl", "qpf_1h", "rain_total", "humidity2", "uh"] {
            if let Some(style) = field_style(field, "K") {
                assert!(stamp_scale(field, &style.scale, &members).is_none(), "{field}");
            }
        }
        // The 10 m wind keeps its fixed ladder on the stamps, whatever the members blow: calm or 95 kt.
        let wind = field_style("wind10", "m s-1").expect("10 m wind style").scale;
        assert!(stamp_scale("wind10", &wind, &[5.0, 20.0, 30.0]).is_none());
        assert!(stamp_scale("wind10", &wind, &[5.0, 95.0, 140.0]).is_none());
    }
    /// A stamp row that holds `room` characters and cuts, with the map
    /// renderer's own say-once advisory, anything longer.
    fn stamp_row(room: usize, drawn: &std::cell::RefCell<Vec<String>>)
            -> impl Fn((String, String)) -> Result<PathBuf, String> + '_ {
        move |(left, right)| {
            assert!(right.is_empty(), "a source label beside it cut the valid time on a 480 px stamp");
            if left.len() > room {
                advisory::advise_once(advisory::subtitle_truncated_key("left", &left),
                                      format!("warning: the left subtitle does not fit: {left}"));
            }
            drawn.borrow_mut().push(left);
            Ok(PathBuf::from("stamp.png"))
        }
    }
    #[test] fn a_postage_stamp_takes_the_longest_valid_line_its_row_holds() {
        let valid = "2026-10-03_01:00:00";
        let long = "Valid Sat 3 Oct 2026 01Z".to_string();
        let bare = "Sat 3 Oct 2026 01Z";
        let short = "3 Oct 01Z";
        // A row with room for the whole line: one draw, nothing said.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let (result, said) = advisory::hold(|| stamp(&mut cut, valid, stamp_row(25, &drawn)));
        assert!(result.is_ok() && said.is_empty() && cut == 0);
        assert_eq!(*drawn.borrow(), [long.clone()]);
        // A narrow frame: "valid TIME" is cut, so the stamp is drawn again
        // with the bare time, and the warning about the copy that was
        // replaced is not said.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let (result, said) = advisory::hold(|| stamp(&mut cut, valid, stamp_row(18, &drawn)));
        assert!(result.is_ok() && said.is_empty() && cut == 1);
        assert_eq!(*drawn.borrow(), [long.clone(), bare.to_string()]);
        // The next stamp of the same file does not try the cut line again.
        let (result, said) = advisory::hold(|| stamp(&mut cut, valid, stamp_row(18, &drawn)));
        assert!(result.is_ok() && said.is_empty() && cut == 1);
        assert_eq!(drawn.borrow().len(), 3);
        assert_eq!(drawn.borrow()[2], bare);
        // A frame too narrow for the bare time drops the weekday and year; too narrow for that too, it keeps it, and
        // the cut is said.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let (result, said) = advisory::hold(|| stamp(&mut cut, valid, stamp_row(8, &drawn)));
        assert!(result.is_ok() && cut == 2);
        assert_eq!(*drawn.borrow(), [long, bare.to_string(), short.to_string()]);
        assert_eq!(said.len(), 1);
        assert_eq!(said[0].once_key.as_deref(), Some(advisory::subtitle_truncated_key("left", short).as_str()));
        // A stamp that failed to draw is not drawn again.
        let mut cut = 0;
        let failed = stamp(&mut cut, valid, |_| Err::<PathBuf, String>("write PNG".into()));
        assert!(failed.is_err() && cut == 0);
    }
    #[test] fn neighbourhood_products_are_advertised_and_accepted() {
        let advertised: Vec<&str> = ABI.split('\t').collect();
        assert!(advertised.contains(&"nmep") && advertised.contains(&"lpmm"));
        assert_eq!(advertised.last(), Some(&"FAILED"));
        let args: Vec<String> = ["--ensemble-products", "frame.nc", "--out-dir", "maps", "--products", "nmep,lpmm"]
            .iter().map(|s| s.to_string()).collect();
        let options = RenderOptions::parse(&args).unwrap();
        assert_eq!(options.products, ["nmep", "lpmm"]);
        let args: Vec<String> = ["--ensemble-products", "frame.nc", "--out-dir", "maps", "--products", "nmep,fuzzy"]
            .iter().map(|s| s.to_string()).collect();
        assert!(RenderOptions::parse(&args).is_err());
    }
    #[test] fn ensemble_fields_have_plain_titles() {
        assert_eq!(field_title("wind10_max"), "10 m wind, hourly maximum");
        assert_eq!(field_title("qpf_24h"), "24 h precipitation");
        assert_eq!(field_title("qpf_48h"), "48 h precipitation");
        assert_eq!(field_title("refl"), "composite reflectivity");
    }
    #[test] fn deterministic_cli_is_not_claimed() {
        assert!(try_cli(&["--products".into(), "t2".into()]).is_none());
    }
    #[test] fn headline_fields_use_the_production_style_and_conversion() {
        for (field, units) in [("temperature2", "K"), ("dewpoint2", "K"), ("wind10", "m s-1"),
            ("humidity2", "%"), ("refl", "dBZ"), ("rain_total", "mm"), ("qpf_1h", "mm"),
            ("qpf_3h", "mm"), ("qpf_6h", "mm"), ("gust", "m s-1"), ("uh", "m2 s-2"),
            ("uh01", "m2 s-2"), ("uh02", "m2 s-2"), ("uh03", "m2 s-2")] {
            assert!(field_style(field, units).is_some(), "no production style for {field}");
        }
        assert_eq!(field_style("temperature2", "K").unwrap().display_units, "degF");
    }
    #[test] fn winter_amounts_take_the_single_runs_classes_and_bar() {
        // amount check, 23 Nov 2026: one presentation per quantity, the single run's.
        for field in ["snow_10to1_total", "snow_kuchera_total", "snow_nbm_total", "snow_model_total", "snow_depth",
                      "snow_depth_now", "snow10_win", "snowkuchera_win", "snownbm_win", "snowfall_win",
                      "snow_liquid_total", "ice_pellets_total", "freezing_rain_total", "rain_liquid_total",
                      "snow_10to1_24h", "snow_kuchera_24h", "snow_nbm_24h", "snow_model_24h"] {
            let amount = winter_amount_presentation(field).unwrap_or_else(|| panic!("{field}"));
            let single = rustwx_products::direct::amount_presentation(winter_amount_recipe(field).unwrap()).unwrap();
            assert_eq!(format!("{:?}", amount.scale), format!("{:?}", single.scale), "{field}");
            assert_eq!(amount.legend.mode, LegendMode::Thresholds, "{field}: flat classes, the bar at the breaks");
            assert_eq!(amount.display_units, "in", "{field}");
            assert!((amount.convert.apply(25.4) - 1.0).abs() < 1e-6, "{field}: 25.4 mm is 1 in");
        }
        for field in ["temperature2", "ptype_snow", "refl", "rain_total", "ice_accretion"] {
            assert!(winter_amount_presentation(field).is_none(), "{field}");
        }
        let rustwx_render::ColorScale::Discrete(ice) = ice_scale() else { panic!("ice ladder") };
        assert_eq!(ice.levels, vec![0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0]);
    }
    #[test] fn winter_fields_read_in_inches_on_the_single_run_colours() {
        // 23 Nov 2026: the ensemble's snow, sleet and rain by type (woof ensemble/precip_type.py).
        for field in ["snow_10to1_total", "snow_kuchera_total", "snow_nbm_total", "snow_model_total", "snow_depth"] {
            let style = field_style(field, "mm").unwrap_or_else(|| panic!("no snowfall style for {field}"));
            assert_eq!(style.display_units, "in", "{field}");
            assert!((style.convert.apply(25.4) - 1.0).abs() < 1e-4, "{field}: 25.4 mm of snow is 1 in");
            // The single run's 10:1 snowfall colours (0.1, 0.5, 1, 2, 3 ... 60 in).
            let rustwx_render::ColorScale::Discrete(ladder) = &style.scale else { panic!("{field}: not a ladder") };
            assert_eq!(&ladder.levels[..5], &[0.1, 0.5, 1.0, 2.0, 3.0], "{field}");
        }
        for field in ["snow_liquid_total", "ice_pellets_total", "rain_liquid_total", "freezing_rain_total"] {
            let style = field_style(field, "mm").unwrap_or_else(|| panic!("no precipitation style for {field}"));
            assert_eq!(style.display_units, "in", "{field}");
        }
        assert_eq!(threshold_display("snow_10to1_total", 152.4, "mm"), ("6".to_string(), "in".to_string()));
        assert_eq!(threshold_display("ice_pellets_total", 6.35, "mm"), ("0.25".to_string(), "in".to_string()));
        assert_eq!(threshold_display("ice_pellets_total", 0.254, "mm"), ("0.01".to_string(), "in".to_string()));
        for field in ["ptype_snow", "ptype_ice_pellets", "ptype_freezing_rain", "ptype_rain"] {
            assert!(field_style(field, "1").is_none() && is_ptype(field));
            assert!(!field_title(field).contains('_'), "{field} has a plain title");
        }
        for field in ["freezing_rain_total", "snow_10to1_total", "ice_pellets_total"] {
            assert!(!field_title(field).contains("saved-frame") && !field_title(field).contains('_'));
        }
    }
    #[test] fn typed_cdf5_words_keep_high_member_bits_and_float_payloads() {
        use netcdf_writer::{Schema, NcFormat, NcType, NcWriter, VarData};
        let directory = std::env::temp_dir().join(format!("ensemble-typed-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("words.nc");
        let mut schema = Schema::new(NcFormat::Cdf5);
        let n = schema.def_dim("n", 4, false).unwrap();
        let bits = schema.def_var("bits", NcType::UInt64, &[n]).unwrap();
        let floats = schema.def_var("floats", NcType::Float, &[n]).unwrap();
        let masks = [1u64, (1u64 << 53) | 3, (1u64 << 63) | 5, u64::MAX];
        let words = [0x80000000u32, 0x7fc01234, 0x00000001, 0x3f800000];
        let values = words.map(f32::from_bits);
        let mut writer = NcWriter::create(&path, schema).unwrap();
        writer.write_var(bits, VarData::U64(&masks)).unwrap();
        writer.write_var(floats, VarData::F32(&values)).unwrap();
        writer.finish().unwrap();
        let file = netcrust::open(&path).unwrap();
        assert_eq!(file.read_array::<u64>("bits").unwrap().as_slice().unwrap(), masks);
        assert_eq!(file.read_array::<f32>("floats").unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), words);
        let selection = netcrust::NcSliceInfo { selections: vec![netcrust::NcSliceInfoElem::Slice {start: 1, end: 3, step: 1}] };
        assert_eq!(file.read_array_slice::<u64>("bits", &selection).unwrap().as_slice().unwrap(), &masks[1..3]);
        assert_eq!(file.read_array_slice::<f32>("floats", &selection).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), words[1..3]);
        drop(file);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(directory).unwrap();
    }
}

/// The pooled rain maps name their accumulation period, drawn through `render` from an aggregate as the collector
/// writes it (a pooled storm-scale ensemble, 12 Dec 2026: every rain_total map read
/// "forecast precipitation" at every hour). Only the header may change: the same aggregate with and without the
/// producer's `totals_since` draws every map kind with the same pixels from the map frame down (a longer title widens
/// the header to its left, and the subtitle row starts where the title does).
#[cfg(test)]
mod rain_period_maps {
    use super::*;
    use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

    fn aggregate(path: &Path, valid: &str, since: Option<&str>) {
        let (ny, nx, members) = (48usize, 40usize, 2usize);
        let mut schema = Schema::new(NcFormat::Cdf5);
        schema.put_global_attr("ensemble_contract", AttrValue::Text(CONTRACT.into())).unwrap();
        schema.put_global_attr("probability_scale", AttrValue::Text("fraction".into())).unwrap();
        schema.put_global_attr("ensemble_members", AttrValue::Ints(vec![members as i32])).unwrap();
        schema.put_global_attr("valid_time", AttrValue::Text(valid.into())).unwrap();
        if let Some(since) = since {
            schema.put_global_attr("totals_since", AttrValue::Text(since.into())).unwrap();
        }
        let y = schema.def_dim("south_north", ny, false).unwrap();
        let x = schema.def_dim("west_east", nx, false).unwrap();
        let t = schema.def_dim("rain_total_threshold", 1, false).unwrap();
        let m = schema.def_dim("rain_total_member", members, false).unwrap();
        let lat = schema.def_var("XLAT", NcType::Float, &[y, x]).unwrap();
        let lon = schema.def_var("XLONG", NcType::Float, &[y, x]).unwrap();
        let planes: Vec<usize> = ["mean", "spread", "min", "max", "pmm", "finite_count"].iter().map(|kind| {
            let v = schema.def_var(&format!("rain_total_{kind}"), NcType::Float, &[y, x]).unwrap();
            let units = if *kind == "finite_count" { "members" } else { "mm" };
            schema.put_var_attr(v, "units", AttrValue::Text(units.into())).unwrap();
            v
        }).collect();
        let thresholds = schema.def_var("rain_total_thresholds", NcType::Float, &[t]).unwrap();
        schema.put_var_attr(thresholds, "units", AttrValue::Text("mm".into())).unwrap();
        let probability = schema.def_var("rain_total_probability", NcType::Float, &[t, y, x]).unwrap();
        schema.put_var_attr(probability, "units", AttrValue::Text("1".into())).unwrap();
        schema.put_var_attr(probability, "comparison", AttrValue::Text("ge".into())).unwrap();
        let stamps = schema.def_var("rain_total_members", NcType::Float, &[m, y, x]).unwrap();
        schema.put_var_attr(stamps, "units", AttrValue::Text("mm".into())).unwrap();
        let mut w = NcWriter::create(path, schema).unwrap();
        let (mut la, mut lo) = (Vec::new(), Vec::new());
        for j in 0..ny { for i in 0..nx { la.push(27.0 + 0.05 * j as f32); lo.push(-81.5 + 0.05 * i as f32); } }
        w.write_var(lat, VarData::F32(&la)).unwrap();
        w.write_var(lon, VarData::F32(&lo)).unwrap();
        // A rain core of up to 60 mm on the coast, the same in every file.
        let rain: Vec<f32> = (0..ny * nx).map(|c| {
            let (j, i) = ((c / nx) as f32 - 24.0, (c % nx) as f32 - 20.0);
            (60.0 - 0.2 * (j * j + i * i)).max(0.0)
        }).collect();
        for (k, v) in planes.iter().enumerate() {
            let values: Vec<f32> = if k == 5 { vec![members as f32; ny * nx] } else { rain.clone() };
            w.write_var(*v, VarData::F32(&values)).unwrap();
        }
        w.write_var(thresholds, VarData::F32(&[25.4])).unwrap();
        let p: Vec<f32> = rain.iter().map(|v| if *v >= 25.4 { 1.0 } else { 0.0 }).collect();
        w.write_var(probability, VarData::F32(&p)).unwrap();
        let both: Vec<f32> = rain.iter().chain(rain.iter()).copied().collect();
        w.write_var(stamps, VarData::F32(&both)).unwrap();
        w.finish().unwrap();
    }

    fn draw(dir: &Path, name: &str, valid: &str, since: Option<&str>) -> Vec<(String, image::RgbaImage)> {
        let path = dir.join(format!("{name}.nc"));
        aggregate(&path, valid, since);
        let out = dir.join(name);
        let products: Vec<String> = ["mean", "spread", "max", "pmm", "prob", "postage"].iter().map(|s| s.to_string()).collect();
        let mut maps: Vec<(String, image::RgbaImage)> = render(&path, &out, &["rain_total".to_string()], "d01", "test",
                                                               Some((1200, 900)), &products).unwrap().into_iter()
            .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), image::open(&p).unwrap().to_rgba8()))
            .collect();
        maps.sort_by(|a, b| a.0.cmp(&b.0));
        maps
    }

    /// A postage page `y` of 480 x 360 stamps as drawn again with a title its stamps' rows would cut: since 3.0.16 the
    /// header is laid out whole, every stamp is taller by the rows it adds, and so is every cell of the page
    /// (postage_sheet). Each cell with those rows taken off its top, so the rows under the header line up with `x`'s;
    /// a page of `x`'s size as it is.
    fn under_the_same_header_rows(name: &str, x: &image::RgbaImage, y: &image::RgbaImage) -> image::RgbaImage {
        if !name.contains("postage") || y.dimensions() == x.dimensions() {
            return y.clone();
        }
        let rows = x.height() / 360;
        assert!(x.height() == rows * 360 && y.width() == x.width() && y.height() > x.height() && y.height() % rows == 0,
                "{name}: {:?} and {:?}", x.dimensions(), y.dimensions());
        let added = y.height() / rows - 360;
        let mut cells = image::RgbaImage::new(x.width(), x.height());
        for row in 0..rows {
            let cell = image::imageops::crop_imm(y, 0, row * (360 + added) + added, y.width(), 360).to_image();
            image::imageops::replace(&mut cells, &cell, 0, i64::from(row * 360));
        }
        cells
    }

    /// The rows of each map that differ between the two drawings, as (map name, first, last) on a 360 px stamp row
    /// for a postage page and on the whole map otherwise. A postage page drawn taller the second time is compared
    /// under its stamps' headers (under_the_same_header_rows).
    fn differing_rows(a: &[(String, image::RgbaImage)], b: &[(String, image::RgbaImage)]) -> Vec<(String, Option<(u32, u32)>)> {
        assert_eq!(a.iter().map(|m| &m.0).collect::<Vec<_>>(), b.iter().map(|m| &m.0).collect::<Vec<_>>());
        a.iter().zip(b).map(|((name, x), (_, y))| {
            let y = &under_the_same_header_rows(name, x, y);
            assert_eq!(x.dimensions(), y.dimensions(), "{name}");
            let rows: Vec<u32> = x.enumerate_pixels().zip(y.pixels()).filter(|((_, _, p), q)| p != q)
                .map(|((_, row, _), _)| if name.contains("postage") { row % 360 } else { row }).collect();
            (name.clone(), rows.iter().min().copied().zip(rows.iter().max().copied()))
        }).collect()
    }

    #[test]
    fn every_rain_total_map_names_its_period_in_its_title_and_nothing_else_moves() {
        let dir = std::env::temp_dir().join(format!("rw-rain-period-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for valid in ["2026-12-12_03:00:00", "2026-12-13_00:00:00"] {
            let tag = &valid[8..13];
            let plain = draw(&dir, &format!("plain-{tag}"), valid, None);
            let named = draw(&dir, &format!("named-{tag}"), valid, Some("2026-12-12_00:00:00"));
            assert_eq!(plain.len(), 6, "{:?}", plain.iter().map(|m| &m.0).collect::<Vec<_>>());
            for (name, rows) in differing_rows(&plain, &named) {
                let (first, last) = rows.unwrap_or_else(|| panic!("{name} at {valid}: the title did not change"));
                // The header: the title and subtitle rows, above the map frame (which starts near row 70 on both).
                assert!(first < 30 && last < 60, "{name} at {valid}: rows {first}-{last} changed, not only the header");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The words of the titles of totals since the run's start, at F003 and F024 of a run from 12 Dec 00Z.
#[cfg(test)]
mod rain_period_titles {
    use super::*;
    const SINCE: Option<&str> = Some("2026-12-12_00:00:00");

    #[test]
    fn rain_total_titles_name_3_h_at_f003_and_24_h_at_f024() {
        let f003 = field_words("rain_total", "2026-12-12_03:00:00", SINCE);
        let f024 = field_words("rain_total", "2026-12-13_00:00:00", SINCE);
        assert_eq!(f003, ("3 h total precipitation (since 12 Dec 00Z)".to_string(), "3 h total precipitation".to_string()));
        assert_eq!(f024, ("24 h total precipitation (since 12 Dec 00Z)".to_string(), "24 h total precipitation".to_string()));
        // Every rain_total map kind of the pooled eight, at F024.
        let (words, short) = f024;
        assert_eq!(statistic_title("pmm", &words, "in"),
                   "Ensemble probability-matched mean 24 h total precipitation (since 12 Dec 00Z) (in)");
        assert_eq!(statistic_title("max", &words, "in"), "Ensemble max 24 h total precipitation (since 12 Dec 00Z) (in)");
        assert_eq!(statistic_title("mean", &words, "in"), "Ensemble mean 24 h total precipitation (since 12 Dec 00Z) (in)");
        assert_eq!(statistic_title("spread", &words, "in"), "Ensemble spread 24 h total precipitation (since 12 Dec 00Z) (in)");
        assert_eq!(statistic_title("min", &words, "in"), "Ensemble min 24 h total precipitation (since 12 Dec 00Z) (in)");
        assert_eq!(stamp_title_words(7, &short, None), "Member 8 24 h total precipitation");
        assert_eq!(stamp_title_words(0, &short, Some("m001-l06")), "m001-l06 24 h total precipitation");
        assert_eq!(contour_title_words("paintball", "rain_total", &words, ">=", &"1", &"in", 8),
                   "Paintball: 24 h total precipitation (since 12 Dec 00Z) >= 1 in");
        assert_eq!(contour_title_words("spaghetti", "rain_total", &words, ">=", &"2", &"in", 8),
                   "Spaghetti: 24 h total precipitation (since 12 Dec 00Z) >= 2 in");
        assert_eq!(nmep_title(&short, ">=", "50.8", "mm", 18.52),
                   "Probability of 24 h total precipitation >= 50.8 mm within 18.52 km (10 NM)");
        // At F003 every kind says 3 h.
        let (words, short) = field_words("rain_total", "2026-12-12_03:00:00", SINCE);
        assert_eq!(statistic_title("pmm", &words, "in"),
                   "Ensemble probability-matched mean 3 h total precipitation (since 12 Dec 00Z) (in)");
        assert_eq!(stamp_title_words(0, &short, None), "Member 1 3 h total precipitation");
    }

    #[test]
    fn the_other_totals_since_the_start_name_their_period_too() {
        let at = "2026-12-13_00:00:00";
        assert_eq!(field_words("rain_liquid_total", at, SINCE).0, "24 h rain (not freezing) (since 12 Dec 00Z)");
        assert_eq!(field_words("freezing_rain_total", at, SINCE).0, "24 h freezing rain (liquid) (since 12 Dec 00Z)");
        assert_eq!(field_words("snow_10to1_total", at, SINCE).1, "24 h snowfall, 10:1 (snow and sleet)");
        assert_eq!(field_words("snow_depth_change", "2026-12-12_02:15:00", SINCE).1, "2 h 15 min snow depth change");
        assert_eq!(field_words("rain_total", "2026-12-12_00:45:00", Some("2026-12-12_00:00:00")).1,
                   "45 min total precipitation");
        // A start off the hour, across a month's end.
        assert_eq!(field_words("rain_total", "2026-12-01_06:00:00", Some("2026-11-30_18:30:00")).0,
                   "11 h 30 min total precipitation (since 30 Nov 18:30Z)");
    }

    #[test]
    fn windows_and_aggregates_without_a_start_keep_their_words() {
        let at = "2026-12-13_00:00:00";
        // A window names its own period: unchanged.
        for field in ["qpf_1h", "qpf_3h", "qpf_6h", "qpf_24h", "refl", "ptype_snow"] {
            assert_eq!(field_words(field, at, SINCE), (field_title(field).to_string(), field_title(field).to_string()));
        }
        // A producer that does not write totals_since, or one whose start is after the valid time, draws as before.
        assert_eq!(field_words("rain_total", at, None).0, "forecast precipitation");
        assert_eq!(field_words("rain_total", at, Some("2026-12-14_00:00:00")).0, "forecast precipitation");
        assert_eq!(field_words("rain_total", at, Some("not a time")).0, "forecast precipitation");
    }
}

#[cfg(test)]
mod percentile_tests {
    use super::*;

    #[test]
    fn percentile_slugs_and_titles_read_as_the_site_names_them() {
        assert_eq!(percentile_token(10.0), "10");
        assert_eq!(percentile_token(2.5), "2p5");
        assert_eq!(percentile_title(10.0, "1 h precipitation", "in"), "Ensemble 10th percentile 1 h precipitation (in)");
        assert_eq!(percentile_title(25.0, "wind gust", "kt"), "Ensemble 25th percentile wind gust (kt)");
        assert_eq!(percentile_title(50.0, "10 m wind speed", "kt"), "Ensemble median 10 m wind speed (kt)");
        assert_eq!(percentile_title(1.0, "x", "u"), "Ensemble 1st percentile x (u)");
        assert_eq!(percentile_title(92.0, "x", "u"), "Ensemble 92nd percentile x (u)");
        assert_eq!(percentile_title(13.0, "x", "u"), "Ensemble 13th percentile x (u)");
        assert!(ABI.split('\t').any(|token| token == "percentile"));
        assert_eq!(PERCENTILE_MARKER, "gpuwm.ensemble-percentile.v1");
    }
}

#[cfg(test)]
mod stamp_cell_tests {
    use super::*;

    /// A stamp's cell on its page.
    const CELL: (u32, u32) = (480, 360);

    /// A stamp drawn as the renderer has drawn it since 3.0.16, where a header its rows would cut is laid out whole
    /// on 64 more rows and nothing is said: a title too long for its row adds `title` such rows whatever the line,
    /// and a line longer than `room` characters adds one more. It writes the PNG it stands for.
    fn whole_header_stamp<'a>(title: u32, room: usize, path: &'a Path, drawn: &'a std::cell::RefCell<Vec<String>>)
            -> impl Fn((String, String)) -> Result<PathBuf, String> + 'a {
        move |(left, _)| {
            let height = CELL.1 + 64 * (title + u32::from(left.len() > room));
            image::RgbaImage::from_pixel(CELL.0, height, image::Rgba([246, 248, 250, 255]))
                .save(path).map_err(|e| e.to_string())?;
            drawn.borrow_mut().push(left);
            Ok(path.to_path_buf())
        }
    }

    #[test] fn a_stamp_takes_the_longest_line_that_keeps_its_cell() {
        let dir = std::env::temp_dir().join(format!("rw-stamp-cell-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stamp.png");
        let lines = stamp_member_lines("2026-12-08_01:00:00", Some("Init 8 Dec 00Z"));
        assert_eq!(lines[0], "Init 8 Dec 00Z | Valid Tue 8 Dec 2026 01Z");
        let (first, last) = (lines[0].clone(), lines[lines.len() - 1].clone());
        let size = |result: Result<PathBuf, String>| image::image_dimensions(result.unwrap()).unwrap();
        // The family's first line outgrows the cell and the shortest does not: the second keeps it, nothing is said,
        // and the next stamp starts there.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let (result, said) = advisory::hold(|| stamp_lines(&mut cut, &lines, whole_header_stamp(0, lines[1].len(), &path, &drawn)));
        assert!(said.is_empty(), "{said:?}");
        assert_eq!((cut, drawn.borrow().clone()), (1, vec![first.clone(), last.clone(), lines[1].clone()]));
        assert_eq!(size(result), CELL);
        let result = stamp_lines(&mut cut, &lines, whole_header_stamp(0, lines[1].len(), &path, &drawn));
        assert_eq!((size(result), drawn.borrow().len(), drawn.borrow()[3].clone()), (CELL, 4, lines[1].clone()));
        // A title laid out on more rows whatever the line: no line keeps the cell, and the stamp keeps the longest line
        // that leaves it no taller than the shortest does (the second; the first adds a row of its own).
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let result = stamp_lines(&mut cut, &lines, whole_header_stamp(1, lines[1].len(), &path, &drawn));
        assert_eq!(size(result), (CELL.0, CELL.1 + 64));
        assert_eq!((cut, drawn.borrow().clone()), (1, vec![first.clone(), last.clone(), lines[1].clone(), lines[1].clone()]));
        // The same title with every line short enough: the first line is kept, and the next stamp keeps it too.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let result = stamp_lines(&mut cut, &lines, whole_header_stamp(1, usize::MAX, &path, &drawn));
        assert_eq!(size(result), (CELL.0, CELL.1 + 64));
        assert_eq!((cut, drawn.borrow().clone()), (0, vec![first.clone(), last.clone(), first.clone()]));
        let result = stamp_lines(&mut cut, &lines, whole_header_stamp(1, usize::MAX, &path, &drawn));
        assert_eq!((size(result), cut, drawn.borrow()[5].clone()), ((CELL.0, CELL.1 + 64), 0, first.clone()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test] fn a_page_of_cell_sized_stamps_is_drawn_as_before_and_a_taller_stamp_loses_no_row() {
        let stamp = |shade: u8, height: u32| image::RgbaImage::from_fn(STAMP.0, height, |x, y| {
            image::Rgba([shade, (x % 251) as u8, (y % 241) as u8, 255])
        });
        let stamps: Vec<_> = (0..6u8).map(|k| stamp(40 * k, STAMP.1)).collect();
        // The page as it was drawn before: each stamp at its 480 x 360 step.
        let mut before = postage_page(4, 2, STAMP, &stamps[0]);
        for (k, s) in stamps.iter().enumerate() {
            image::imageops::overlay(&mut before, s, (k % 4 * 480) as i64, (k / 4 * 360) as i64);
        }
        assert!(postage_sheet(4, 2, &stamps).unwrap() == before);
        // One stamp 64 rows taller: every cell is 424 rows, each stamp at its cell's bottom, every pixel on the page.
        let mut tall = stamps.clone();
        tall[1] = stamp(77, STAMP.1 + 64);
        let page = postage_sheet(4, 2, &tall).unwrap();
        assert_eq!((page.width(), page.height()), (1920, 2 * 424));
        for (k, s) in tall.iter().enumerate() {
            let (left, top) = ((k % 4) as u32 * 480, (k / 4) as u32 * 424 + 424 - s.height());
            assert!((0..s.height()).all(|y| (0..s.width()).all(|x| page.get_pixel(left + x, top + y) == s.get_pixel(x, y))),
                    "stamp {k} whole on the page");
        }
        assert!(postage_sheet(4, 2, &[]).is_none());
    }
}
