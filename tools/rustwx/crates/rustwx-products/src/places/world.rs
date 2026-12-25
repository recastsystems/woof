//! City names for a domain outside the United States.
//!
//! WHAT BREAKAGE THIS PREVENTS (21 Dec 2026): the only place table was a hand-kept one of US cities, so a map of
//! France, Norway or southern Ontario carried no name at all and its reader had to find the place by the coastline.
//!
//! The table is Natural Earth's 1:10m populated places (public domain). A frame with no place outside the US keeps
//! the US table and its order; any other frame ranks both together by population, distance from the frame's edge and
//! closeness to its middle.

use super::{DEFAULT_PLACE_HALF_HEIGHT_DEG, PLACE_OUTPUT_ASPECT_RATIO, PlacePreset, SelectedPlace, centered_bounds,
            haversine_km};
use std::sync::OnceLock;

const WORLD_PLACES: &str = include_str!("../../data/world-places.txt");

/// The slug of a table place is this and its row, so no US preset's slug can equal it.
const SLUG_PREFIX: &str = "world_";

/// People enough for a full-size label, and for the smaller one.
const MAJOR_POPULATION: f64 = 250_000.0;
const AUX_POPULATION: f64 = 40_000.0;

/// How near the frame's edge a name may stand, as a share of the frame's short side.
const EDGE_SHARE: f64 = 0.03;

#[derive(Debug, Clone, Copy)]
pub(super) struct WorldPlace {
    pub country: &'static str,
    pub lat: f64,
    pub lon: f64,
    pub population: f64,
    pub name: &'static str,
}

/// The table, largest place first.
pub(super) fn world_places() -> &'static [WorldPlace] {
    static PLACES: OnceLock<Vec<WorldPlace>> = OnceLock::new();
    PLACES.get_or_init(|| {
        WORLD_PLACES
            .lines()
            .filter(|line| !line.starts_with('#'))
            .filter_map(|line| {
                let mut parts = line.split('\t');
                Some(WorldPlace {
                    country: parts.next()?,
                    lat: parts.next()?.parse().ok()?,
                    lon: parts.next()?.parse().ok()?,
                    population: parts.next()?.parse().ok()?,
                    name: parts.next()?,
                })
            })
            .collect()
    })
}

/// 2 for a major place of the table, 1 for a smaller one, 0 for a small one; None for a US preset's slug.
pub(crate) fn size_class(slug: &str) -> Option<u8> {
    let row: usize = slug.strip_prefix(SLUG_PREFIX)?.parse().ok()?;
    let population = world_places().get(row)?.population;
    Some(if population >= MAJOR_POPULATION { 2 } else if population >= AUX_POPULATION { 1 } else { 0 })
}

/// A place that may be named, before the frame has had its say.
#[derive(Debug, Clone)]
pub(super) struct Candidate {
    pub slug: String,
    pub label: String,
    pub lat: f64,
    /// On the turn of the globe the frame's own longitudes are on.
    pub lon: f64,
    population: f64,
}

/// `lon` on the turn of the globe `bounds` is on (a frame over the date line runs from 170 to 190).
fn on_turn(lon: f64, bounds: (f64, f64, f64, f64)) -> f64 {
    if lon < bounds.0 { lon + 360.0 } else if lon > bounds.1 { lon - 360.0 } else { lon }
}

fn inside(lat: f64, lon: f64, bounds: (f64, f64, f64, f64)) -> bool {
    lon >= bounds.0 && lon <= bounds.1 && lat >= bounds.2 && lat <= bounds.3
}

/// The places a frame may name: the table's own outside the US and the presets inside it. Empty when no place outside
/// the US is in the frame.
pub(super) fn candidates(bounds: (f64, f64, f64, f64), us_presets: &[PlacePreset]) -> Vec<Candidate> {
    let mut found: Vec<Candidate> = world_places()
        .iter()
        .enumerate()
        .filter(|(_, place)| place.country != "USA")
        .map(|(row, place)| (row, place, on_turn(place.lon, bounds)))
        .filter(|(_, place, lon)| inside(place.lat, *lon, bounds))
        .map(|(row, place, lon)| Candidate {
            slug: format!("{SLUG_PREFIX}{row}"),
            label: place.name.to_string(),
            lat: place.lat,
            lon,
            population: place.population,
        })
        .collect();
    if found.is_empty() {
        return found;
    }
    for preset in us_presets {
        let lon = on_turn(preset.center_lon, bounds);
        if !inside(preset.center_lat, lon, bounds) {
            continue;
        }
        // The presets carry no population: the table's own place there has it.
        let population = world_places()
            .iter()
            .filter(|place| place.country == "USA")
            .find(|place| haversine_km(place.lat, place.lon, preset.center_lat, preset.center_lon) < 20.0)
            .map_or(AUX_POPULATION, |place| place.population);
        found.push(Candidate {
            slug: preset.slug.to_string(),
            label: preset.label.to_string(),
            lat: preset.center_lat,
            lon,
            population,
        });
    }
    found
}

/// Where a candidate stands in the drawn frame: its distance from the nearest edge and from the middle, both as shares
/// of the frame's short side. A place outside the frame has a negative edge share.
#[derive(Debug, Clone, Copy)]
pub(super) struct Stand {
    pub edge: f64,
    pub middle: f64,
}

impl Stand {
    /// Of the point (`x`, `y`) in the box (`x0`, `x1`, `y0`, `y1`), any one unit for all.
    pub(super) fn in_box(x: f64, y: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> Self {
        let short = (x1 - x0).min(y1 - y0).max(f64::MIN_POSITIVE);
        let edge = (x - x0).min(x1 - x).min(y - y0).min(y1 - y) / short;
        Self { edge, middle: (x - 0.5 * (x0 + x1)).hypot(y - 0.5 * (y0 + y1)) / short }
    }
}

/// The names the frame carries, best first: at most `max_count`, `min_spacing_km` apart.
pub(super) fn select(
    candidates: Vec<(Candidate, Stand)>,
    max_count: usize,
    min_spacing_km: f64,
) -> Vec<SelectedPlace> {
    let score = |candidate: &Candidate, stand: &Stand| {
        let people = ((candidate.population.max(1.0).log10() - 3.0) / 4.0).clamp(0.0, 1.0);
        let interior = (stand.edge / 0.25).clamp(0.0, 1.0);
        let central = (1.0 - stand.middle / 0.75).clamp(0.0, 1.0);
        0.65 * people + 0.20 * interior + 0.15 * central
    };
    let mut ranked: Vec<(f64, Candidate, Stand)> = candidates
        .into_iter()
        .filter(|(_, stand)| stand.edge >= EDGE_SHARE)
        .map(|(candidate, stand)| (score(&candidate, &stand), candidate, stand))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.slug.cmp(&b.1.slug)));
    let mut kept: Vec<SelectedPlace> = Vec::new();
    for (ranking_score, place, _) in ranked {
        if kept.len() >= max_count {
            break;
        }
        if kept.iter().any(|k| haversine_km(k.center_lat, k.center_lon, place.lat, place.lon) < min_spacing_km) {
            continue;
        }
        kept.push(SelectedPlace {
            bounds: centered_bounds(place.lon, place.lat, DEFAULT_PLACE_HALF_HEIGHT_DEG, PLACE_OUTPUT_ASPECT_RATIO),
            slug: place.slug,
            label: place.label,
            center_lon: place.lon,
            center_lat: place.lat,
            source_index: kept.len(),
            center_distance_km: 0.0,
            edge_margin_km: 0.0,
            ranking_score,
        });
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::super::{MAJOR_US_CITY_PRESETS, PlaceFramePlan, PlaceLabelDensityTier, PlaceLabelOverlay};
    use super::*;
    use crate::shared_context::DomainSpec;

    fn names(bounds: (f64, f64, f64, f64), max_count: u32, spacing: u32) -> Vec<String> {
        let mut overlay = PlaceLabelOverlay::major_us_cities().with_density(PlaceLabelDensityTier::Major);
        overlay.frame_plan = Some(PlaceFramePlan { max_count, min_center_spacing_km: spacing });
        overlay.selected_places_for_domain(&DomainSpec::new("d01-3km", bounds)).into_iter().map(|p| p.label).collect()
    }

    #[test]
    fn the_table_reads_whole() {
        let places = world_places();
        assert_eq!(places.len(), WORLD_PLACES.lines().count() - 1);
        assert!(places.iter().all(|p| p.lat.abs() <= 90.0 && p.lon.abs() <= 180.0 && !p.name.is_empty()));
    }

    #[test]
    fn a_frame_outside_the_us_names_its_cities() {
        for (bounds, city) in [((-2.0, 7.0, 44.0, 51.0), "Paris"), ((4.0, 16.0, 57.0, 64.0), "Oslo"),
                               ((174.0, 186.0, -20.0, -14.0), "Suva")] {
            let found = names(bounds, 8, 180);
            assert!(found.iter().any(|name| name == city), "{city}: {found:?}");
        }
        assert!(names((-2.0, 7.0, 44.0, 51.0), 8, 180).len() >= 5);
    }

    #[test]
    fn a_frame_over_the_border_names_both_sides() {
        let found = names((-85.0, -76.0, 41.0, 46.0), 8, 180);
        assert!(found.iter().any(|name| name == "Toronto"), "{found:?}");
        assert!(found.iter().any(|name| name.starts_with("Detroit") || name.starts_with("Cleveland")), "{found:?}");
    }

    #[test]
    fn a_frame_inside_the_us_keeps_its_own_table() {
        let bounds = (-100.0, -92.0, 36.0, 43.0);
        assert!(candidates(bounds, MAJOR_US_CITY_PRESETS).is_empty());
        assert!(!names(bounds, 8, 180).is_empty());
    }
}
