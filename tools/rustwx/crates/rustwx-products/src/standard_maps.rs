//! The maps drawn when a run names none: the ones a forecaster opens first.
//!
//! WHAT BREAKAGE THIS PREVENTS: the default used to be `all`, every named product the frames can draw. That is 146 to
//! 171 maps an hour in 173 folders, over a third of them blank and several of them the same picture under two names.
//! `all` still draws every one of them, when it is asked for.
//!
//! One row per map; a new default map is a row here and in `gpuwm/rustwx.py` (`STANDARD_MAPS`), which prices the same
//! set before a run starts. `tests/test_standard_maps.py` holds the two lists equal.

/// The product keyword that draws [`STANDARD_MAPS`]: what a render draws when nobody names a product.
pub const STANDARD_KEYWORD: &str = "standard";

/// The windowed rows of [`STANDARD_MAPS`] alone (`windowed` is every window of the catalog). A finished run draws its
/// windows in one pass over all its frames, and asks for them with this.
pub const STANDARD_WINDOWS_KEYWORD: &str = "standard_windows";

/// Product names in the order they are drawn. A map the frames cannot draw is left out, as `all` leaves it out.
pub const STANDARD_MAPS: &[&str] = &[
    // Storms
    "composite_reflectivity",
    "1km_reflectivity",
    "uh_2to5km_1h_max",
    "uh_2to5km_run_max",
    "simulated_ir_satellite",
    // Rain, snow and ice
    "qpf_1h",
    "total_qpf",
    // Drawn as `var:wrf_precip_type_rate`, one map with a colour for each type, from frames that hold its field.
    "precipitation_type",
    "snow_10to1_window",
    "snow_depth_total",
    // At the ground
    "2m_temperature",
    "2m_dewpoint",
    "2m_relative_humidity",
    "mslp_10m_winds",
    "10m_wind_speed_and_direction",
    "10m_wind_gusts",
    "10m_wind_run_max",
    "visibility",
    "cloud_cover",
    // Aloft
    "250mb_height_winds",
    "500mb_height_winds",
    "500mb_absolute_vorticity_height_winds",
    "700mb_rh_height_winds",
    "850mb_temperature_height_winds",
    "precipitable_water",
    "freezing_level",
    // Severe weather
    "sbcape",
    "mlcape",
    "mlcin",
    "srh_0_1km",
    "srh_0_3km",
    "bulk_shear_0_6km",
    "stp_fixed",
    // Drawn only by a run that carries them, and only once they show something
    "lightning_flash_density",
    "smoke_near_surface",
    "hail_max_surface_run",
];

/// A standard map that would be an empty map until its weather turns up: it is drawn from the first frame on which some
/// cell reaches `shows_from`, the smallest value its colours show, in the unit the plane is stored in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaitsForWeather {
    pub slug: &'static str,
    pub shows_from: f32,
    pub weather: &'static str,
}

pub const WAITS_FOR_WEATHER: &[WaitsForWeather] = &[
    WaitsForWeather { slug: "uh_2to5km_1h_max", shows_from: 25.0, weather: "rotating updraft" },
    WaitsForWeather { slug: "uh_2to5km_run_max", shows_from: 25.0, weather: "rotating updraft" },
    // Millimetres of snow; 0.1 in.
    WaitsForWeather { slug: "snow_10to1_window", shows_from: 2.54, weather: "new snow" },
    WaitsForWeather { slug: "snow_depth_total", shows_from: 2.54, weather: "snow on the ground" },
    WaitsForWeather { slug: "lightning_flash_density", shows_from: 1.0e-6, weather: "lightning" },
    // kg/m3; one microgram per cubic metre.
    WaitsForWeather { slug: "smoke_near_surface", shows_from: 1.0e-9, weather: "smoke" },
    // Millimetres; pea-size hail is about 6 mm.
    WaitsForWeather { slug: "hail_max_surface_run", shows_from: 1.0, weather: "hail" },
];

/// Whether `slug` is one of [`STANDARD_MAPS`].
pub fn is_standard_map(slug: &str) -> bool {
    STANDARD_MAPS.contains(&slug)
}

/// The [`WAITS_FOR_WEATHER`] row of `slug`.
pub fn waits_for_weather(slug: &str) -> Option<&'static WaitsForWeather> {
    WAITS_FOR_WEATHER.iter().find(|row| row.slug == slug)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_standard_map_is_a_product_named_once() {
        let mut known = crate::direct::store_direct_recipe_slugs_for_all();
        known.extend(crate::derived::store_derived_recipe_slugs().into_iter().map(str::to_string));
        known.extend(
            crate::windowed::HrrrWindowedProduct::supported_products().iter().map(|product| product.slug().to_string()),
        );
        for (at, slug) in STANDARD_MAPS.iter().enumerate() {
            assert!(known.iter().any(|name| name == slug), "{slug} is a product `all` draws too");
            assert!(!STANDARD_MAPS[..at].contains(slug), "{slug} is listed once");
        }
        assert!((25..=40).contains(&STANDARD_MAPS.len()), "a set a forecaster can open in one sitting");
        assert!(WAITS_FOR_WEATHER.iter().all(|row| is_standard_map(row.slug) && row.shows_from > 0.0));
    }
}
