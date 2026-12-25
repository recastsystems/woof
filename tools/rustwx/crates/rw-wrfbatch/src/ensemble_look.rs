//! How an ensemble's maps look, whichever program draws them: `rw_wrfbatch --ensemble-products` (the maps an ArWen
//! ensemble makes of itself) and `rw_ensbatch` (`woof enprod`, gpuwm-hex). The units a limit and a spread are written
//! in, the classes a spread is drawn on, the bar beside a map, and the filled areas of a paintball are one definition
//! here, so a quantity reads alike from both.

use rayon::prelude::*;
use rustwx_products::viewer::{StoreVariableStyle, UnitConvert};
use rustwx_render::{Color, ColorScale, LegendControls, LegendMode, LevelDensity};

use crate::scales;

/// The bar of a map of a field's own values (mean, minimum, maximum, matched mean, percentile, one member's stamp): the
/// bar the single run's map of the field has; a smooth ramp for a field of a host that has no such map.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): every such map had a stepped bar, each class in the colour of
/// its lower edge, over a fill of sixteen shades a class running to the next one's colour, so the upper half of a class
/// read as the class above: 492 of 1,000 places on a gust map, 489 of 1,000 on a 10 m wind map, 431 on a temperature
/// map. A single run's stepped bar had the fault too; it now shows the fill's own colours between its class edges
/// (rustwx_render::legend_color_at_rel).
pub fn value_legend(style: Option<&StoreVariableStyle>) -> LegendControls {
    LegendControls {
        density: LevelDensity { multiplier: 1, min_source_level_count: usize::MAX },
        mode: style.map_or(LegendMode::SmoothRamp, |style| style.legend_mode),
    }
}

/// A spread map's units, the factor that takes a stored spread into them, its classes and the step of its bar's numbers.
pub struct SpreadLook {
    pub factor: f32,
    pub units: String,
    pub scale: ColorScale,
    pub tick: f64,
}

/// The one name of a field the two programs name differently.
fn one_name(field: &str) -> &str {
    match field {
        "t2" => "temperature2",
        "wspd10" => "wind10",
        "precip" => "rain_total",
        other => other,
    }
}

/// What turns a DIFFERENCE of two stored values into the map's units: the scale of the conversion without its offset.
fn difference_factor(convert: UnitConvert) -> f32 {
    match convert {
        UnitConvert::KelvinToFahrenheit | UnitConvert::CelsiusToFahrenheit => 1.8,
        UnitConvert::KelvinToCelsius => 1.0,
        other => other.apply(1.0),
    }
}

/// The spread of `field` (stored in `stored_units`) in the units of its mean map, on classes with round edges that reach
/// the spreads an event reaches. The top class stands for everything above it, and the ladder is the field's own on
/// every frame and run, never fitted to one.
///
/// THE BREAKAGES THIS CLOSES (science check, 23 Dec 2026): a temperature spread was drawn in K beside a mean in degrees
/// F and a wind spread in m/s beside a mean in knots; and visibility had no row, so its ladder ended at 50 m where the
/// middle spread was 2,747 m and 99.5 % of the map was the one colour past the top.
pub fn spread_look(field: &str, stored_units: &str, style: Option<&StoreVariableStyle>) -> SpreadLook {
    let factor = style.map_or(1.0, |style| difference_factor(style.convert));
    // The unit alone: a bar's explanation of it ("m, 1600 = 1 mi") names values of the field, not of its spread.
    let units = style.map_or(stored_units, |style| style.display_units.split(',').next().unwrap_or_default());
    let units = units.trim().to_string();
    let knots = style.is_some_and(|style| style.convert == UnitConvert::MsToKnots);
    let (top, class) = match one_name(field) {
        "stp_fixed" => (2.0, 0.2),
        _ if stored_units == "1" => (1.0, 0.1),
        "temperature2" | "temperature2_below_freezing" | "temperature2_cold" | "dewpoint2" =>
            if factor > 1.0 { (5.0, 0.5) } else { (3.0, 0.25) },
        "wind10" | "gust" | "wind10_max" | "wind49m" | "wind61m" | "wind139m" | "shear_10_15km" | "shear_0_6km" =>
            if knots { (20.0, 2.0) } else { (10.0, 1.0) },
        "humidity2" => (40.0, 5.0),
        "refl" => (30.0, 2.5),
        "uh" => (150.0, 15.0),
        "uh01" | "uh02" | "uh03" => (75.0, 7.5),
        "visibility" => (10_000.0, 1_000.0),
        "sbcape" | "mlcape" | "mucape" => (1_000.0, 100.0),
        "srh_0_1km" | "srh_0_3km" => (150.0, 15.0),
        "hail" => (25.0, 2.5),
        "mslp" => (5.0, 0.5),
        "z500" => (60.0, 5.0),
        "thick_layer" => (4_000.0, 500.0),
        _ => (50.0, 5.0),
    };
    SpreadLook { factor, units, scale: scales::spread_ladder(top, class), tick: 2.0 * class }
}

/// `value` with at most `decimals` decimals, and with more only where rounding would move it by more than a twentieth
/// (0.1 mm/h of freezing rain is "0.004 in/h", not "0 in/h").
fn rounded(value: f64, decimals: usize) -> String {
    let mut places = decimals;
    while places < 9 {
        let scale = 10f64.powi(places as i32);
        if ((value * scale).round() / scale - value).abs() <= 0.05 * value.abs() { break; }
        places += 1;
    }
    let scale = 10f64.powi(places as i32);
    // Adding zero turns "-0" into "0".
    format!("{}", (value * scale).round() / scale + 0.0)
}

fn decimals_in(text: &str) -> usize {
    text.split_once('.').map_or(0, |(_, places)| places.len())
}

/// A limit of a chance, paintball or spaghetti map in the units its amount map is drawn in: (number, units). `shown` is
/// that map's conversion and units, `None` for a field drawn as stored.
///
/// A limit that is round as stored and not in the map's units keeps its round form behind it, for it says what was
/// counted: ("29.2", "kt (15 m/s)"), ("0.98", "in (25 mm)"). A wind limit that is a round number of miles an hour (the
/// severe gust, 58 mph) says that instead.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): on a run in the United States the mean maps were in degrees F,
/// knots and inches and the limits beside them in K, m/s and mm ("2 m temperature >= 303.15 K", "wind gust >= 15 m/s",
/// "1 h precipitation >= 25 mm"); elsewhere the limit was in K beside a mean in degrees C, and rw_ensbatch wrote wind
/// limits in mph beside maps in knots.
pub fn limit_words(stored: f64, stored_units: &str, shown: Option<(UnitConvert, &str)>) -> (String, String) {
    let own_units = rustwx_render::chrome_plan::display_units(stored_units);
    // The producer stores float32 limits: their shortest spelling is exact and readable.
    let own = format!("{}", stored as f32);
    let Some((convert, units)) = shown else { return (own, own_units) };
    // A bar may explain its unit ("mm, 25.4 mm = 1 in"); a limit takes the unit alone, and the inches it stands for.
    let (units, explained) = units.split_once(',').unwrap_or((units, ""));
    let units = rustwx_render::chrome_plan::display_units(units.trim());
    if convert == UnitConvert::None {
        let inches = stored / 25.4;
        if explained.contains("= 1 in") && (inches * 4.0 - (inches * 4.0).round()).abs() < 1e-3 {
            return (own, format!("{units} ({} in)", (inches * 4.0).round() / 4.0));
        }
        return (own, units);
    }
    let value = f64::from(convert.apply(stored as f32));
    let decimals = match convert {
        UnitConvert::KelvinToFahrenheit | UnitConvert::KelvinToCelsius | UnitConvert::CelsiusToFahrenheit
        | UnitConvert::MsToKnots => 1,
        _ => 2,
    };
    // A temperature is rounded as it is: 0.04 F off 0 F is no reason for more decimals.
    let text = if matches!(convert, UnitConvert::KelvinToFahrenheit | UnitConvert::KelvinToCelsius
                                    | UnitConvert::CelsiusToFahrenheit) {
        format!("{}", (value * 10.0).round() / 10.0 + 0.0)
    } else {
        rounded(value, decimals)
    };
    // Written in full (152.4 mm is 15.24 cm), or as short as the stored number: nothing to add.
    let in_full = text.parse::<f64>().is_ok_and(|read| (read - value).abs() <= 1e-6 * value.abs().max(1.0));
    if in_full || decimals_in(&own) >= decimals_in(&text) {
        let miles = stored * 2.236_936;
        if convert == UnitConvert::MsToKnots && decimals_in(&text) > 0 && (miles - miles.round()).abs() < 0.02 {
            return (text, format!("{units} ({} mph)", miles.round()));
        }
        return (text, units);
    }
    (text, format!("{units} ({own} {own_units})"))
}

/// The note of a map of a field's own values that shows nothing because every value is under the first class. `None`
/// when some value has a colour or none is there at all (that map keeps the renderer's own note).
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): the mean freezing rain rate of a day whose largest was 0.004
/// mm/h read "No values to plot", as if the field had failed.
pub fn quiet_note(scale: &ColorScale, values: &[f32], units: &str) -> Option<String> {
    let least = scale.resolved_discrete().mask_below?;
    let mut with_a_value = values.iter().filter(|value| value.is_finite()).peekable();
    if with_a_value.peek().is_none() || with_a_value.any(|value| f64::from(*value) >= least) { return None; }
    let units = rustwx_render::chrome_plan::display_units(units.split(',').next().unwrap_or("").trim());
    Some(format!("Under {} {units}", least as f32).trim_end().to_string() + " everywhere on this map")
}

/// Whether a paintball or spaghetti map has anything to draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    /// Some member reaches the limit somewhere, and not every member does everywhere.
    Somewhere,
    /// No member reaches it anywhere.
    Nowhere,
    /// Every member reaches it at every point that has a value.
    Everywhere,
    /// This many members reach it at every point and the others nowhere, so no member's line crosses the map.
    WholeIn(usize),
}

impl Reach {
    /// The note on a map with no line to draw. `limit` is the title's own words ("composite reflectivity >= 40 dBZ").
    ///
    /// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): a map with no line looked the same when no member reached
    /// the limit and when every member did.
    pub fn note(self, members: usize, limit: &str) -> Option<String> {
        match self {
            Reach::Somewhere => None,
            Reach::Nowhere if members == 1 => Some(format!("{limit}: not in the member")),
            Reach::Nowhere => Some(format!("{limit}: in none of the {members} members")),
            Reach::Everywhere if members == 1 => Some(format!("{limit}: everywhere on this map")),
            Reach::Everywhere => Some(format!("{limit}: everywhere on this map, in all {members} members")),
            Reach::WholeIn(reached) =>
                Some(format!("{limit}: everywhere on this map in {reached} of the {members} members, nowhere in the others")),
        }
    }

    /// The same for a map of the members' lines alone, on which a member that is at the limit everywhere or nowhere has
    /// nothing. `holds` as in [`paintball_areas`].
    ///
    /// THE BREAKAGE THIS CLOSES (24 Dec 2026): 3 of 10 members warmer than the limit on the whole map and 7 colder drew
    /// no line, and the map was blank without a word.
    pub fn of_lines(self, members: usize, cells: usize, holds: impl Fn(usize, usize) -> Option<bool> + Sync) -> Reach {
        if self != Reach::Somewhere { return self; }
        let whole: Option<Vec<bool>> = (0..members).into_par_iter().map(|member| {
            let mut answers = (0..cells).filter_map(|cell| holds(member, cell));
            let first = answers.next()?;
            answers.all(|held| held == first).then_some(first)
        }).collect();
        whole.map_or(self, |held| Reach::WholeIn(held.into_iter().filter(|held| *held).count()))
    }
}

/// How much of the map under it one member's area covers.
const AREA_OPACITY: f64 = 0.30;

/// A paintball's filled areas: at each cell the mean colour of the members that reach the limit there, the more opaque
/// the more of them there are, and whether there is anything to draw. `holds(member, cell)` is `None` where the cell
/// has no answer. The order of the members does not matter to it.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): a paintball was outlines alone, member 1's under everybody
/// else's, so of member 2's line 25 % could be seen and of member 10's all of it, and nothing on the map said so.
pub fn paintball_areas(ny: usize, nx: usize, colors: &[Color],
                       holds: impl Fn(usize, usize) -> Option<bool> + Sync) -> (Vec<Color>, Reach) {
    let clear = Color::rgba(0, 0, 0, 0);
    // (the summed colour, members that reach it, members with an answer)
    let cells: Vec<([u32; 3], u32, u32)> = (0..ny * nx).into_par_iter().map(|cell| {
        let (mut sum, mut hits, mut answers) = ([0u32; 3], 0u32, 0u32);
        for (member, color) in colors.iter().enumerate() {
            let Some(held) = holds(member, cell) else { continue };
            answers += 1;
            if held {
                hits += 1;
                for (total, part) in sum.iter_mut().zip([color.r, color.g, color.b]) { *total += u32::from(part); }
            }
        }
        (sum, hits, answers)
    }).collect();
    let reach = if cells.iter().all(|(_, hits, _)| *hits == 0) { Reach::Nowhere }
        else if cells.iter().all(|(_, hits, answers)| hits == answers) { Reach::Everywhere }
        else { Reach::Somewhere };
    let mean = |sum: [u32; 3], hits: u32| sum.map(|total| ((total as f64 / f64::from(hits)).round()) as u8);
    let filled = (0..ny * nx).into_par_iter().map(|cell| {
        let (sum, hits, _) = cells[cell];
        if hits > 0 {
            let [r, g, b] = mean(sum, hits);
            let opacity = 1.0 - (1.0 - AREA_OPACITY).powi(hits as i32);
            return Color::rgba(r, g, b, (opacity * 255.0).round() as u8);
        }
        // A clear cell beside an area takes the area's hue at no opacity: the renderer blends neighbouring cells, and
        // through a clear black one an area would have a dark rim.
        let (j, i) = (cell / nx, cell % nx);
        let (mut sum, mut hits) = ([0u32; 3], 0u32);
        for jj in j.saturating_sub(1)..=(j + 1).min(ny - 1) {
            for ii in i.saturating_sub(1)..=(i + 1).min(nx - 1) {
                let (other, count, _) = cells[jj * nx + ii];
                hits += count;
                for (total, part) in sum.iter_mut().zip(other) { *total += part; }
            }
        }
        if hits == 0 { return clear; }
        let [r, g, b] = mean(sum, hits);
        Color::rgba(r, g, b, 0)
    }).collect();
    (filled, reach)
}

/// The roster's words on a paintball or spaghetti map ("10 members"), with which line is on top where lines meet: the
/// last one of the key, whose names need not be numbers ("HRRR start", "RRFS start").
pub fn member_lines_words(roster: &str, members: usize) -> String {
    if members == 1 { roster.into() } else { format!("{roster}, last in the list on top") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_written_in_its_maps_units() {
        use UnitConvert::*;
        let words = |stored: f64, units: &str, convert, shown: &str| {
            let (number, units) = limit_words(stored, units, Some((convert, shown)));
            format!("{number} {units}")
        };
        // A run in the United States: degrees F, knots, inches.
        assert_eq!(words(303.15, "K", KelvinToFahrenheit, "degF"), "86 °F");
        assert_eq!(words(273.15, "K", KelvinToFahrenheit, "degF"), "32 °F");
        assert_eq!(words(15.0, "m s-1", MsToKnots, "kt"), "29.2 kt (15 m/s)");
        assert_eq!(words(25.93, "m s-1", MsToKnots, "kt"), "50.4 kt (58 mph)");
        assert_eq!(words(25.0, "mm", MmToInches, "in"), "0.98 in (25 mm)");
        assert_eq!(words(50.8, "mm", MmToInches, "in"), "2 in");
        assert_eq!(words(6.35, "mm", MmToInches, "in"), "0.25 in");
        assert_eq!(words(1.0, "mm", MmToInches, "in"), "0.04 in (1 mm)");
        assert_eq!(words(0.1, "mm h-1", MmToInches, "in/h"), "0.004 in/h (0.1 mm/h)");
        assert_eq!(words(152.4, "mm", ScaleByDecade(1), "cm"), "15.24 cm");
        // Elsewhere: degrees C, and what is stored in mm stays so. Wind maps are in knots everywhere.
        assert_eq!(words(273.15, "K", KelvinToCelsius, "degC"), "0 °C");
        assert_eq!(words(308.15, "K", KelvinToCelsius, "degC"), "35 °C");
        assert_eq!(words(25.4, "mm", None, "mm"), "25.4 mm");
        // A bar's explanation of its unit is not part of a limit; a field drawn as stored keeps its unit.
        assert_eq!(words(1000.0, "m", None, "m, 1600 = 1 mi, 4800 = 3 mi, 8000 = 5 mi"), "1000 m");
        assert_eq!(limit_words(40.0, "dBZ", Option::None), ("40".to_string(), "dBZ".to_string()));
        assert_eq!(limit_words(75.0, "m2 s-2", Option::None).1, "m²/s²");
    }

    #[test]
    fn a_map_under_its_first_class_says_so() {
        let rate = crate::ensemble_products::ice_scale();
        assert_eq!(quiet_note(&rate, &[0.0, 0.0002, f32::NAN], "in/h").unwrap(), "Under 0.01 in/h everywhere on this map");
        assert_eq!(quiet_note(&rate, &[0.0, 0.02], "in/h"), None, "it has something to draw");
        assert_eq!(quiet_note(&rate, &[f32::NAN; 2], "in/h"), None, "it has no value at all");
        let ColorScale::Discrete(mut open) = rate else { panic!("a ladder") };
        open.mask_below = None;
        assert_eq!(quiet_note(&ColorScale::Discrete(open), &[0.0], "in/h"), None, "a scale that leaves nothing clear");
    }

    #[test]
    fn a_spread_turns_with_its_units_scale_and_never_with_their_offset() {
        assert_eq!(difference_factor(UnitConvert::KelvinToFahrenheit), 1.8);
        assert_eq!(difference_factor(UnitConvert::KelvinToCelsius), 1.0);
        assert!((difference_factor(UnitConvert::MsToKnots) - 1.943_844_5).abs() < 1e-6);
        assert!((difference_factor(UnitConvert::MmToInches) - 1.0 / 25.4).abs() < 1e-8);
        let ColorScale::Discrete(ladder) = spread_look("visibility", "m", None).scale else { panic!("a ladder") };
        assert_eq!(*ladder.levels.last().unwrap(), 10_000.0, "visibility spreads run to 10 km");
        // rw_ensbatch's names take the same rows.
        for (one, other) in [("t2", "temperature2"), ("wspd10", "wind10")] {
            assert_eq!(spread_look(one, "x", None).scale, spread_look(other, "x", None).scale);
        }
    }

    #[test]
    fn a_paintballs_areas_favour_no_member_and_an_empty_map_says_which_empty_it_is() {
        let colors = [Color::rgba(200, 0, 0, 255), Color::rgba(0, 0, 200, 255)];
        // Member 0 holds cells 0 and 1, member 1 cells 1 and 2; cell 4 has no answer.
        let hold = |member: usize, cell: usize| (cell != 4).then_some(match member { 0 => cell < 2, _ => cell == 1 || cell == 2 });
        let (filled, reach) = paintball_areas(1, 5, &colors, hold);
        assert_eq!(reach, Reach::Somewhere);
        let swapped = [colors[1], colors[0]];
        assert_eq!(paintball_areas(1, 5, &swapped, |member, cell| hold(1 - member, cell)).0, filled, "the order of members");
        assert_eq!((filled[0].r, filled[0].b), (200, 0));
        assert_eq!((filled[1].r, filled[1].b), (100, 100), "both members' colours in equal parts");
        assert!(filled[1].a > filled[0].a, "two members cover more than one");
        assert_eq!((filled[3].b, filled[3].a), (200, 0), "a clear cell beside an area keeps its hue");
        assert_eq!(paintball_areas(1, 5, &colors, |_, _| Some(false)).1, Reach::Nowhere);
        assert_eq!(paintball_areas(1, 5, &colors, |_, cell| (cell != 4).then_some(true)).1, Reach::Everywhere);
        assert_ne!(Reach::Nowhere.note(10, "x"), Reach::Everywhere.note(10, "x"));
        assert_eq!(Reach::Nowhere.note(10, "composite reflectivity >= 40 dBZ").unwrap(),
                   "composite reflectivity >= 40 dBZ: in none of the 10 members");
        assert_eq!(Reach::Somewhere.note(10, "x"), None);
        // Three members over it everywhere, two nowhere: no line, and words. One member's own line is enough for none.
        let split = |member: usize, _: usize| Some(member < 3);
        assert_eq!(Reach::Somewhere.of_lines(5, 9, split).note(5, "2 m temperature >= 86 °F").unwrap(),
                   "2 m temperature >= 86 °F: everywhere on this map in 3 of the 5 members, nowhere in the others");
        assert_eq!(Reach::Somewhere.of_lines(5, 9, |member, cell| Some(member < 3 || (member, cell) == (4, 2))), Reach::Somewhere);
        assert_eq!(Reach::Nowhere.of_lines(5, 9, |_, _| Some(false)), Reach::Nowhere);
    }
}
