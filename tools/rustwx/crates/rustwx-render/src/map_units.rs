//! The two units one product is drawn in, and what a theme's colour steps become in each.
//!
//! THE BREAKAGE THIS PREVENTS (22 Dec 2026): a theme's rain steps, written in inches when every map was in inches,
//! were laid unchanged on a map drawn in millimetres. Its bar read 0.01 to 8 mm, and a tropical storm with tens of
//! millimetres was one patch of the last colour from the second hour on.

use serde::{Deserialize, Serialize};

/// The pair of units of a product that is drawn in one unit in the United States and in another elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnitPair {
    /// Water: inches, millimetres.
    InchMillimetre,
    /// Snow: inches, centimetres.
    InchCentimetre,
    /// A temperature: degrees F, degrees C.
    Degrees,
    /// A temperature's range over a window, or the difference of two: degrees of F, degrees of C.
    DegreesOfRange,
}

/// A map's unit pair, and which of the two it is drawn in. A product with one unit everywhere (kt, hPa, dBZ) has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MapUnits {
    pub pair: UnitPair,
    pub metric: bool,
}

impl MapUnits {
    /// The units of the difference of two such maps: a difference of temperatures has no zero of its own, so 1.8 F is 1 C.
    pub fn of_a_difference(self) -> Self {
        Self { pair: self.pair.of_a_difference(), ..self }
    }
}

/// The units a row of colour steps is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StepUnits {
    /// Those of a map of the United States: inches, degrees F.
    #[default]
    Us,
    /// Those of a map elsewhere: millimetres, centimetres of snow, degrees C.
    Metric,
    /// Those of the map being drawn, whichever they are.
    Shown,
}

/// The round millimetre level of an inch class. 25 mm to the inch keeps every class round where 25.4 would not; the
/// classes that still are not (0.05 in, 2.5 in) take the nearest round value.
pub fn round_millimetres(inches: f64) -> f64 {
    const ROUNDED: [(f64, f64); 6] = [(0.05, 1.0), (0.25, 6.0), (0.75, 20.0), (1.5, 40.0), (2.5, 65.0), (3.5, 90.0)];
    let named = ROUNDED.iter().find(|(inch, _)| (inch - inches.abs()).abs() < 1.0e-9).map(|(_, mm)| *mm);
    named.unwrap_or_else(|| (inches.abs() * 25.0 * 100.0).round() / 100.0).copysign(inches)
}

/// The round centimetre level of an inch class of snow: 2.5 cm to the inch, half an inch 1 cm.
pub fn round_centimetres(inches: f64) -> f64 {
    if (inches.abs() - 0.5).abs() < 1.0e-9 { 1.0_f64.copysign(inches) } else { (inches * 250.0).round() / 100.0 }
}

impl UnitPair {
    /// The pair of the difference of two amounts in this one.
    pub fn of_a_difference(self) -> Self {
        if self == Self::Degrees { Self::DegreesOfRange } else { self }
    }

    /// A US step at the round metric value the crate's own scales give it.
    fn round_metric(self, us: f64) -> f64 {
        match self {
            Self::InchMillimetre => round_millimetres(us),
            Self::InchCentimetre => round_centimetres(us),
            Self::Degrees | Self::DegreesOfRange => (self.metric(us) * 10.0).round() / 10.0,
        }
    }

    /// A metric step at a round US value: the same 25 mm to the inch.
    fn round_us(self, metric: f64) -> f64 {
        let (per_inch, digits) = match self {
            Self::InchMillimetre => (25.0, 1000.0),
            Self::InchCentimetre => (2.5, 1000.0),
            Self::Degrees | Self::DegreesOfRange => return (self.us(metric) * 10.0).round() / 10.0,
        };
        (metric / per_inch * digits).round() / digits
    }

    fn metric(self, us: f64) -> f64 {
        match self {
            Self::InchMillimetre => us * 25.4,
            Self::InchCentimetre => us * 2.54,
            Self::Degrees => (us - 32.0) / 1.8,
            Self::DegreesOfRange => us / 1.8,
        }
    }

    fn us(self, metric: f64) -> f64 {
        match self {
            Self::InchMillimetre => metric / 25.4,
            Self::InchCentimetre => metric / 2.54,
            Self::Degrees => metric * 1.8 + 32.0,
            Self::DegreesOfRange => metric * 1.8,
        }
    }
}

/// `steps`, written in `written`, in the units of `map`: at round values, or at the exact ones where rounding would
/// make two steps one (0.75 and 0.8 in are both 20 mm).
pub fn steps_on_map(steps: Vec<f64>, written: StepUnits, map: Option<MapUnits>) -> Vec<f64> {
    let Some(MapUnits { pair, metric }) = map else { return steps };
    let to = |round: fn(UnitPair, f64) -> f64, exact: fn(UnitPair, f64) -> f64| -> Vec<f64> {
        let rounded: Vec<f64> = steps.iter().map(|step| round(pair, *step)).collect();
        if rounded.windows(2).all(|two| two[0] < two[1]) {
            rounded
        } else {
            steps.iter().map(|step| exact(pair, *step)).collect()
        }
    };
    match (written, metric) {
        (StepUnits::Us, true) => to(UnitPair::round_metric, UnitPair::metric),
        (StepUnits::Metric, false) => to(UnitPair::round_us, UnitPair::us),
        _ => steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WATER: UnitPair = UnitPair::InchMillimetre;

    fn on(pair: UnitPair, metric: bool) -> Option<MapUnits> {
        Some(MapUnits { pair, metric })
    }

    #[test]
    fn inch_steps_become_round_millimetres_and_stay_distinct() {
        let six_hours = vec![0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0];
        assert_eq!(
            steps_on_map(six_hours.clone(), StepUnits::Us, on(WATER, true)),
            [0.25, 1.0, 2.5, 6.0, 12.5, 20.0, 25.0, 40.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0]
        );
        assert_eq!(steps_on_map(six_hours.clone(), StepUnits::Us, on(WATER, false)), six_hours);
        assert_eq!(steps_on_map(six_hours.clone(), StepUnits::Shown, on(WATER, true)), six_hours);
        assert_eq!(steps_on_map(six_hours.clone(), StepUnits::Us, None), six_hours);
        // 0.75 in rounds to 20 mm, which 0.8 in is.
        let close = steps_on_map(vec![0.7, 0.75, 0.8], StepUnits::Us, on(WATER, true));
        assert!(close.windows(2).all(|two| two[0] < two[1]), "{close:?}");
        assert!((close[1] - 19.05).abs() < 1.0e-9);
    }

    /// THE BREAKAGE THIS PREVENTS: the steps of a 2 m temperature difference lost 32 degrees, and two equal runs were
    /// dark red on a bar of -19.8 to -15.8.
    #[test]
    fn a_difference_of_temperatures_has_no_offset() {
        let difference = on(UnitPair::Degrees, true).map(MapUnits::of_a_difference);
        assert_eq!(steps_on_map(vec![-3.6, 0.0, 3.6], StepUnits::Us, difference), [-2.0, 0.0, 2.0]);
        let rain = on(WATER, true).map(MapUnits::of_a_difference);
        assert_eq!(steps_on_map(vec![-1.0, 0.0, 1.0], StepUnits::Us, rain), [-25.0, 0.0, 25.0]);
    }

    #[test]
    fn snow_and_degrees_take_their_own_rules_and_metric_steps_go_back() {
        assert_eq!(steps_on_map(vec![0.5, 1.0, 4.0], StepUnits::Us, on(UnitPair::InchCentimetre, true)), [1.0, 2.5, 10.0]);
        assert_eq!(steps_on_map(vec![14.0, 32.0, 68.0], StepUnits::Us, on(UnitPair::Degrees, true)), [-10.0, 0.0, 20.0]);
        assert_eq!(steps_on_map(vec![9.0, 18.0], StepUnits::Us, on(UnitPair::DegreesOfRange, true)), [5.0, 10.0]);
        assert_eq!(steps_on_map(vec![0.25, 2.5, 25.0, 100.0], StepUnits::Metric, on(WATER, false)), [0.01, 0.1, 1.0, 4.0]);
        assert_eq!(steps_on_map(vec![0.25, 2.5, 25.0], StepUnits::Metric, on(WATER, true)), [0.25, 2.5, 25.0]);
    }
}
