//! Where a place is, for the units its maps and soundings are drawn in.

/// `<lat>,<lon>` in degrees.
pub fn parse_lat_lon(text: &str) -> Option<(f64, f64)> {
    let (lat, lon) = text.split_once(',')?;
    let lat: f64 = lat.trim().parse().ok()?;
    let lon: f64 = lon.trim().parse().ok()?;
    (lat.is_finite() && lon.is_finite() && lat.abs() <= 90.0).then_some((lat, lon))
}

/// The lower 48 states, a coarse outline (lon, lat) along the Canadian and
/// Mexican borders and a little offshore of each coast.  It only decides
/// which units a map is drawn in, so tens of kilometres at a border do not
/// matter.
const LOWER_48: &[(f64, f64)] = &[
    (-124.9, 48.45), (-123.25, 48.25), (-123.0, 49.0), (-95.15, 49.0), (-95.15, 49.38),
    (-94.6, 48.7), (-93.0, 48.6), (-89.6, 48.0), (-88.4, 48.3), (-84.8, 46.9),
    (-84.1, 46.4), (-82.4, 45.3), (-82.4, 43.0), (-83.1, 42.3), (-83.1, 41.9),
    (-78.9, 42.9), (-79.05, 43.3), (-76.3, 43.8), (-76.3, 44.2), (-74.7, 45.0),
    (-71.5, 45.0), (-71.1, 45.3), (-70.0, 46.7), (-69.2, 47.45), (-68.2, 47.35),
    (-67.8, 47.07), (-67.8, 45.7), (-66.9, 44.8), (-66.5, 44.2), (-69.5, 41.2),
    (-73.5, 40.2), (-74.5, 38.5), (-75.2, 35.2), (-77.5, 33.6), (-80.4, 31.0),
    (-79.9, 26.8), (-79.9, 25.0), (-80.4, 24.4), (-82.2, 24.3), (-83.0, 24.5),
    (-83.4, 27.0), (-84.6, 29.3), (-88.0, 29.6), (-89.2, 28.7), (-91.5, 28.9),
    (-94.0, 29.3), (-96.6, 27.5), (-97.1, 25.9), (-97.5, 25.85), (-99.5, 27.5),
    (-100.3, 28.3), (-101.4, 29.8), (-102.4, 29.8), (-103.1, 28.97), (-104.5, 29.6),
    (-106.5, 31.75), (-108.2, 31.78), (-108.2, 31.33), (-111.07, 31.33), (-114.8, 32.5),
    (-114.7, 32.72), (-117.12, 32.53), (-117.6, 32.4), (-120.6, 33.8), (-123.4, 37.6),
    (-124.6, 40.3), (-124.8, 43.0), (-124.4, 46.2), (-124.9, 48.45),
];

/// Alaska, Hawaii, Puerto Rico and the US Virgin Islands, Guam and the
/// Northern Marianas, American Samoa: (W, E, S, N).
const OTHER_US_AREAS: &[(f64, f64, f64, f64)] = &[
    (-170.0, -141.0, 51.0, 71.6),
    (-141.0, -130.0, 54.6, 60.0),
    (172.0, 180.0, 51.0, 53.5),
    (-180.0, -170.0, 51.0, 53.5),
    (-161.0, -154.5, 18.5, 22.5),
    (-67.5, -64.5, 17.5, 18.6),
    (144.5, 146.1, 13.2, 20.6),
    (-171.2, -168.0, -14.6, -11.0),
];

/// Whether a place lies in the United States or a US territory: whether its maps and soundings are drawn in US units.
pub fn place_is_in_united_states(lat: f64, lon: f64) -> bool {
    let lon = ((lon + 180.0).rem_euclid(360.0)) - 180.0;
    if OTHER_US_AREAS
        .iter()
        .any(|&(west, east, south, north)| lon >= west && lon <= east && lat >= south && lat <= north)
    {
        return true;
    }
    let mut inside = false;
    let n = LOWER_48.len();
    for i in 0..n {
        let (xi, yi) = LOWER_48[i];
        let (xj, yj) = LOWER_48[(i + n - 1) % n];
        if (yi > lat) != (yj > lat) && lon < (xj - xi) * (lat - yi) / (yj - yi) + xi {
            inside = !inside;
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_is_in_the_united_states_or_not() {
        for (lat, lon) in [(39.7, -105.0), (30.3, -97.7), (25.8, -80.2), (61.2, -149.9), (21.3, -157.9), (18.4, -66.1)] {
            assert!(place_is_in_united_states(lat, lon), "{lat},{lon}");
            assert!(place_is_in_united_states(lat, lon + 360.0), "{lat},{lon} east");
        }
        for (lat, lon) in [(48.9, 2.35), (43.7, -79.4), (51.0, -114.1), (-33.9, 18.4), (35.7, 139.7), (23.1, -82.4)] {
            assert!(!place_is_in_united_states(lat, lon), "{lat},{lon}");
        }
        assert_eq!(parse_lat_lon(" 48.9 , 2.35"), Some((48.9, 2.35)));
        assert_eq!(parse_lat_lon("95,0"), None);
        assert_eq!(parse_lat_lon("north"), None);
    }
}
