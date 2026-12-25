//! The heat-stress and wind chill maps a set of maps leaves out of a run that has nothing to show on them
//! ([`rustwx_products::heat_and_cold`] says which, and why).

use std::path::{Path, PathBuf};

use rustwx_products::heat_and_cold::{HeatOrColdMap, heat_or_cold_map};
use rusty_weather::render_all::store_render::StoreFieldSource;

/// `product_spec` without the heat and cold maps that would show nothing, and one reason per map left out.
///
/// `asked` is the request as it was given and `when_shown` the maps of it that a door's own list named, not the user
/// (`--when-shown`): a map the user named is drawn whatever it shows. `found` looks a map up in the frames being drawn:
/// `None` where no frame stores it, which leaves the map in the list for the reason the renderer gives itself.
pub fn without_maps_that_show_nothing(
    asked: &str,
    when_shown: &[String],
    product_spec: &str,
    mut found: impl FnMut(&HeatOrColdMap) -> Option<bool>,
) -> (String, Vec<(String, String)>) {
    let named = |slug: &str| asked.split(',').any(|term| term.trim() == slug) && !when_shown.iter().any(|s| s == slug);
    let mut left_out = Vec::new();
    let mut kept = Vec::new();
    for slug in product_spec.split(',') {
        match heat_or_cold_map(slug.trim()) {
            Some(row) if !named(row.slug) && found(row) == Some(false) => left_out.push((row.slug.to_string(), row.reason())),
            _ => kept.push(slug),
        }
    }
    (kept.join(","), left_out)
}

/// Whether a frame in `stores` shows something on `row`'s map ([`HeatOrColdMap::shows_on`]), or one of the run drawn
/// before did: a run whose
/// frames are drawn one by one keeps the map once it has begun, so its loop has no holes at night. `None` where no frame
/// stores the map's field.
///
/// What was drawn before is an empty file in `run_folder`, the folder the run holds its colour scales in
/// ([`rustwx_products::plot_design::SCALE_HOLD_ENV`]), one per map and grid. Without a folder each call stands alone.
pub fn found_in(stores: &[StoreFieldSource], row: &HeatOrColdMap, run_folder: Option<&Path>) -> Option<bool> {
    let names = crate::wrf_process::required_fields_for_products(row.slug)?;
    let mut stored = false;
    for store in stores {
        for name in names.iter().filter(|name| store.surface_variable(name).is_some()) {
            let Ok(field) = store.generic_grid(name) else { continue };
            stored = true;
            let begun = run_folder.map(|folder| begun_file(folder, row.slug, &field.grid.lat_deg, &field.grid.lon_deg));
            if begun.as_deref().is_some_and(Path::exists) {
                return Some(true);
            }
            if row.shows_on(&field.values) {
                if let Some(file) = begun {
                    // Best effort: without the file a later frame decides for itself.
                    let _ = file.parent().map(std::fs::create_dir_all);
                    let _ = std::fs::write(file, b"");
                }
                return Some(true);
            }
        }
    }
    stored.then_some(false)
}

fn begun_file(folder: &Path, slug: &str, lat: &[f32], lon: &[f32]) -> PathBuf {
    let corner = |values: &[f32]| values.iter().copied().find(|v| v.is_finite()).unwrap_or(0.0);
    folder.join(format!("{slug}.begun.grid-{}-{:.2}-{:.2}", lat.len(), corner(lat), corner(lon)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &str = "2m_temperature,wbgt_2m,heat_index_2m,wind_chill_2m";

    fn cold(row: &HeatOrColdMap) -> Option<bool> {
        Some(row.slug == "wind_chill_2m")
    }

    #[test]
    fn a_set_leaves_out_the_maps_with_nothing_on_them_and_says_why() {
        let (kept, left) = without_maps_that_show_nothing("all", &[], LIST, cold);
        assert_eq!(kept, "2m_temperature,wind_chill_2m");
        assert_eq!(left.iter().map(|(slug, _)| slug.as_str()).collect::<Vec<_>>(), ["wbgt_2m", "heat_index_2m"]);
        assert!(left.iter().all(|(_, why)| why.starts_with("nothing to show yet: ")), "{left:?}");
        assert_eq!(without_maps_that_show_nothing("all", &[], LIST, |_| Some(true)), (LIST.to_string(), Vec::new()));
        // No frame stores the field: the renderer's own reason stands.
        assert_eq!(without_maps_that_show_nothing("all", &[], LIST, |_| None).0, LIST);
    }

    #[test]
    fn a_map_the_user_names_is_drawn_and_one_a_doors_list_names_waits() {
        assert_eq!(without_maps_that_show_nothing(LIST, &[], LIST, |_| Some(false)).0, LIST);
        assert_eq!(without_maps_that_show_nothing("all,wbgt_2m", &[], LIST, |_| Some(false)).0, "2m_temperature,wbgt_2m");
        let door = ["wbgt_2m".to_string(), "heat_index_2m".to_string()];
        assert_eq!(without_maps_that_show_nothing(LIST, &door, LIST, |_| Some(false)).0, "2m_temperature,wind_chill_2m");
        // A frame asked for nothing else draws nothing.
        assert_eq!(without_maps_that_show_nothing("wbgt_2m", &door, "wbgt_2m", |_| Some(false)).0, "");
    }
}
