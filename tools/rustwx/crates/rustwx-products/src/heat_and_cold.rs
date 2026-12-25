//! The maps of heat stress and of wind chill, which say something only in heat or in cold.
//!
//! WHAT BREAKAGE THIS PREVENTS (a 3 km January snowstorm, 5 Jan 2025 12Z): a run that names no product drew a wet bulb
//! globe temperature map at every hour, and every one was one dark blue: about 0.2 % of the region, at most, reached
//! the 50 F at which its colours begin. A set of maps (`all`, or a door's own default list) now leaves such a map out,
//! with the reason, and draws it from the first frame on which one cell in a hundred of the map reaches
//! [`HeatOrColdMap::shows_from`] ([`HeatOrColdMap::shows_on`]). A map asked for by name is always drawn.

/// One row of [`HEAT_AND_COLD_MAPS`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatOrColdMap {
    pub slug: &'static str,
    /// The smallest value worth a map, in the degrees C its plane is stored in. A plane holds no value where its
    /// quantity is not defined, so a row whose every defined value counts has no lower end.
    pub shows_from: f32,
    /// What a run without the map lacks, in the words of its reason.
    pub lacks: &'static str,
}

pub const HEAT_AND_COLD_MAPS: &[HeatOrColdMap] = &[
    // The bottom of its colours.
    HeatOrColdMap { slug: "wbgt_2m", shows_from: 10.0, lacks: "wet-bulb globe temperature of 50 \u{b0}F (10 \u{b0}C) or more" },
    // The first entry of the National Weather Service's heat index chart. Below it the index is the air temperature.
    HeatOrColdMap { slug: "heat_index_2m", shows_from: 26.66, lacks: "heat index of 80 \u{b0}F (27 \u{b0}C) or more" },
    // Its plane has values only in air at 50 F or colder, where wind chill is defined.
    HeatOrColdMap { slug: "wind_chill_2m", shows_from: f32::MIN, lacks: "air at 50 \u{b0}F (10 \u{b0}C) or colder" },
];

/// How the reason of a map with nothing on it begins. The doors read it: such a map was not due, and is not a failure.
pub const NOTHING_TO_SHOW: &str = "nothing to show yet: ";

impl HeatOrColdMap {
    pub fn shows(&self, value: f32) -> bool {
        value.is_finite() && value >= self.shows_from
    }

    /// Whether one frame's plane shows something on this map: one cell in a hundred of the map reaches
    /// [`Self::shows_from`]. Fewer is a speck on a map of one colour.
    pub fn shows_on(&self, values: &[f32]) -> bool {
        let reached = values.iter().filter(|value| self.shows(**value)).count();
        reached > 0 && reached * 100 >= values.len()
    }

    pub fn reason(&self) -> String {
        format!(
            "{NOTHING_TO_SHOW}{} covers less than one cell in a hundred of the map in these frames; \
             name the map to draw it all the same",
            self.lacks
        )
    }
}

/// The [`HEAT_AND_COLD_MAPS`] row of `slug`.
pub fn heat_or_cold_map(slug: &str) -> Option<&'static HeatOrColdMap> {
    HEAT_AND_COLD_MAPS.iter().find(|row| row.slug == slug)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wet_bulb_globe_map_waits_for_the_bottom_of_its_colours() {
        let recipe = rustwx_models::plot_recipe("wbgt_2m").unwrap();
        let ladder = crate::plot_design::operational_fill_scale_for_recipe(recipe, recipe.filled.selector.unwrap());
        let bottom = ladder.resolved_discrete().levels[0];
        let celsius = if bottom > 40.0 { (bottom - 32.0) / 1.8 } else { bottom };
        assert!((celsius - f64::from(heat_or_cold_map("wbgt_2m").unwrap().shows_from)).abs() < 0.01, "{bottom}");
    }

    #[test]
    fn a_map_shows_from_its_own_value_and_never_from_a_missing_one() {
        let row = |slug| heat_or_cold_map(slug).unwrap();
        assert!(!row("wbgt_2m").shows(9.9) && row("wbgt_2m").shows(10.0));
        assert!(!row("heat_index_2m").shows(26.0) && row("heat_index_2m").shows(26.7));
        assert!(row("wind_chill_2m").shows(-40.0) && !row("wind_chill_2m").shows(f32::NAN));
        assert_eq!(heat_or_cold_map("2m_temperature"), None);
        assert!(row("wind_chill_2m").reason().starts_with("nothing to show yet: air at 50"));
    }

    #[test]
    fn a_speck_at_the_edge_of_the_scale_is_not_a_map() {
        let row = heat_or_cold_map("wbgt_2m").unwrap();
        let mut plane = vec![5.0_f32; 1000];
        plane[..9].fill(11.0);
        assert!(!row.shows_on(&plane), "9 cells in 1000");
        plane[9] = 11.0;
        assert!(row.shows_on(&plane), "10 cells in 1000");
        assert!(!row.shows_on(&[]));
        // Wind chill has values only in cold air; a cell outside the forecast counts as a cell of the map.
        let chill = heat_or_cold_map("wind_chill_2m").unwrap();
        let mut cold = vec![f32::NAN; 101];
        cold[0] = -3.0;
        assert!(!chill.shows_on(&cold), "1 cell in 101");
        cold.truncate(100);
        assert!(chill.shows_on(&cold), "1 cell in 100");
    }
}
