//! State and province lines ([`LineworkRole::State`]) drawn where they lie far enough apart to read on the map as
//! drawn.
//!
//! Natural Earth's admin-1 layer is every country's first level: the United States' states, and also France's 96
//! departements, Italy's provinces and England's counties. Their detail follows the drawn scale: the map is judged in
//! [`ADMIN1_DENSITY_TILES`] tiles a side, and in a tile where the state lines lie closer than
//! [`ADMIN1_MIN_SPACING_PX`] pixels apart (mean spacing: the tile's area over the length of line in it, read on each
//! line in steps of half the limit so a river border's meanders do not count) they are not drawn. Every other line
//! (coasts, lakes, national borders, counties) is drawn as before, and a map with no such tile draws its states as
//! before.
//!
//! THE BREAKAGE THIS PREVENTS (gpuwm-hex 0.7.8 globe, Europe view of the 120 km gfs_v17 run, 16 Dec 2026): the three
//! panels of the cloud cover levels sheet, each about 300 pixels across, were buried under the departement, province
//! and county lines of every European country. The same lines on a full-size map of one country, and the states of a
//! full-size CONUS map, lie wider apart than the limit and are drawn.

use crate::overlay::{MapExtent, ProjectedPolyline};
use crate::presentation::LineworkRole;
use std::borrow::Cow;

/// The pixels apart (of the output image) below which a tile's state and province lines are not drawn.
pub const ADMIN1_MIN_SPACING_PX: f64 = 6.0;
/// The map is judged in this many tiles a side, so a dense country loses its lines and a sparse one beside it keeps
/// them.
pub const ADMIN1_DENSITY_TILES: usize = 8;

/// The lines to draw on a map `map_w` x `map_h` pixels over `extent`; `supersampled_by` is how many drawn pixels make
/// one pixel of the output image. Borrowed, unchanged, when no tile is dense.
pub(crate) fn thin_dense_admin1<'a>(
    lines: &'a [ProjectedPolyline],
    extent: &MapExtent,
    map_w: u32,
    map_h: u32,
    supersampled_by: u32,
) -> Cow<'a, [ProjectedPolyline]> {
    if map_w < 2 || map_h < 2 || !lines.iter().any(|line| line.role == LineworkRole::State) {
        return Cow::Borrowed(lines);
    }
    let min_spacing = ADMIN1_MIN_SPACING_PX * supersampled_by.max(1) as f64;
    let n = ADMIN1_DENSITY_TILES;
    let (tile_w, tile_h) = (map_w as f64 / n as f64, map_h as f64 / n as f64);
    let tile_at = |p: (f64, f64)| -> Option<usize> {
        if !(p.0 >= 0.0 && p.1 >= 0.0 && p.0 <= map_w as f64 && p.1 <= map_h as f64) {
            return None;
        }
        let col = ((p.0 / tile_w) as usize).min(n - 1);
        let row = ((p.1 / tile_h) as usize).min(n - 1);
        Some(row * n + col)
    };
    let to_px = |p: (f64, f64)| extent.to_pixel(p.0, p.1, map_w, map_h);
    let step = 0.5 * min_spacing;
    // A long step is shared by the tiles it crosses, in pieces no longer than a quarter tile.
    let piece = 0.25 * tile_w.min(tile_h);
    let mut length = vec![0.0f64; n * n];
    for line in lines.iter().filter(|line| line.role == LineworkRole::State) {
        let mut last: Option<(f64, f64)> = None;
        let count = line.points.len();
        for (i, &p) in line.points.iter().enumerate() {
            let Some(q) = to_px(p) else {
                last = None;
                continue;
            };
            let Some(a) = last else {
                last = Some(q);
                continue;
            };
            let d = (q.0 - a.0).hypot(q.1 - a.1);
            if d >= step || i + 1 == count {
                let pieces = (d / piece).ceil().max(1.0) as usize;
                for k in 0..pieces {
                    let t = (k as f64 + 0.5) / pieces as f64;
                    if let Some(tile) = tile_at((a.0 + (q.0 - a.0) * t, a.1 + (q.1 - a.1) * t)) {
                        length[tile] += d / pieces as f64;
                    }
                }
                last = Some(q);
            }
        }
    }
    let area = tile_w * tile_h;
    let dense: Vec<bool> = length.iter().map(|&len| len > 0.0 && area / len < min_spacing).collect();
    if !dense.iter().any(|&d| d) {
        return Cow::Borrowed(lines);
    }
    let mut kept = Vec::with_capacity(lines.len());
    for line in lines {
        if line.role != LineworkRole::State {
            kept.push(line.clone());
            continue;
        }
        let piece_of = |points: Vec<(f64, f64)>| ProjectedPolyline {
            points,
            color: line.color,
            width: line.width,
            role: line.role,
        };
        let mut run: Vec<(f64, f64)> = Vec::new();
        for pair in line.points.windows(2) {
            let tile = match (to_px(pair[0]), to_px(pair[1])) {
                (Some(a), Some(b)) => tile_at((0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1))),
                _ => None,
            };
            if tile.is_some_and(|tile| dense[tile]) {
                if run.len() >= 2 {
                    kept.push(piece_of(std::mem::take(&mut run)));
                }
                run.clear();
            } else {
                if run.is_empty() {
                    run.push(pair[0]);
                }
                run.push(pair[1]);
            }
        }
        if run.len() >= 2 {
            kept.push(piece_of(run));
        }
    }
    Cow::Owned(kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Rgba;
    use crate::{
        ProjectedBasemapBuildOptions, ProjectedDomainBuildOptions, ProjectedMapBuildOptions, ProjectionSpec,
        build_projected_map_with_options,
    };

    fn line(role: LineworkRole, points: Vec<(f64, f64)>) -> ProjectedPolyline {
        ProjectedPolyline { points, color: Rgba { r: 0, g: 0, b: 0, a: 255 }, width: 1, role }
    }

    // Projected units equal pixels on an 800 x 800 map (y up: projected y 800 is the top row).
    const EXTENT: MapExtent = MapExtent { x_min: 0.0, x_max: 799.0, y_min: 0.0, y_max: 799.0 };

    fn grid(x0: f64, x1: f64, y0: f64, y1: f64, every: f64) -> Vec<ProjectedPolyline> {
        let mut out = Vec::new();
        let mut x = x0;
        while x <= x1 {
            out.push(line(LineworkRole::State, (0..=10).map(|k| (x, y0 + (y1 - y0) * k as f64 / 10.0)).collect()));
            x += every;
        }
        out
    }

    #[test]
    fn a_map_with_no_dense_tile_draws_its_lines_as_they_were() {
        let mut lines = grid(0.0, 799.0, 0.0, 799.0, 100.0);
        lines.push(line(LineworkRole::Coast, vec![(0.0, 0.0), (799.0, 799.0)]));
        let out = thin_dense_admin1(&lines, &EXTENT, 800, 800, 1);
        assert!(matches!(out, Cow::Borrowed(_)));
    }

    #[test]
    fn dense_state_lines_go_tile_by_tile_and_the_rest_stay() {
        // Lines 4 px apart over the top-left tile (pixels 0..100 across and down), a sparse state line far away, a
        // coast through the dense tile, and a state line from the dense tile out across the map.
        let mut lines = grid(2.0, 98.0, 700.0, 799.0, 4.0);
        let dense_count = lines.len();
        lines.push(line(LineworkRole::State, vec![(500.0, 0.0), (500.0, 300.0)]));
        lines.push(line(LineworkRole::Coast, vec![(10.0, 790.0), (90.0, 710.0)]));
        lines.push(line(LineworkRole::State, (0..=14).map(|k| (50.0 * k as f64, 750.0)).collect()));
        let out = thin_dense_admin1(&lines, &EXTENT, 800, 800, 1);
        let Cow::Owned(out) = out else { panic!("the dense tile should be thinned") };
        let states: Vec<_> = out.iter().filter(|l| l.role == LineworkRole::State).collect();
        assert_eq!(states.len(), 2, "{} dense lines should all go", dense_count);
        assert_eq!(states[0].points, vec![(500.0, 0.0), (500.0, 300.0)]);
        assert_eq!(states[1].points.first(), Some(&(100.0, 750.0)));
        assert_eq!(states[1].points.last(), Some(&(700.0, 750.0)));
        assert_eq!(out.iter().filter(|l| l.role == LineworkRole::Coast).count(), 1);
    }

    #[test]
    fn the_limit_is_in_pixels_of_the_output_image() {
        // 8 px apart on an 800 px map: drawn.
        let lines = grid(2.0, 98.0, 700.0, 799.0, 8.0);
        assert!(matches!(thin_dense_admin1(&lines, &EXTENT, 800, 800, 1), Cow::Borrowed(_)));
        // The same lines on a map drawn at a quarter of the size, 2 px apart, go.
        assert!(matches!(thin_dense_admin1(&lines, &EXTENT, 200, 200, 1), Cow::Owned(_)));
        // 2x supersampled 400 px output (800 drawn px): 8 drawn px apart is 4 output px, under the limit.
        assert!(matches!(thin_dense_admin1(&lines, &EXTENT, 800, 800, 2), Cow::Owned(_)));
    }

    fn state_px_length(lines: &[ProjectedPolyline], extent: &MapExtent, w: u32, h: u32) -> f64 {
        lines
            .iter()
            .filter(|l| l.role == LineworkRole::State)
            .flat_map(|l| l.points.windows(2))
            .filter_map(|p| Some((extent.to_pixel(p[0].0, p[0].1, w, h)?, extent.to_pixel(p[1].0, p[1].1, w, h)?)))
            .map(|(a, b)| (b.0 - a.0).hypot(b.1 - a.1))
            .sum()
    }

    /// The kept share of the state line length, and whether every other line stayed, on a map of `w` x `h` pixels.
    fn view(bounds: (f64, f64, f64, f64), projection: ProjectionSpec, w: u32, h: u32) -> (f64, bool) {
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for row in 0..21 {
            for col in 0..21 {
                lat.push((bounds.2 + (bounds.3 - bounds.2) * row as f64 / 20.0) as f32);
                lon.push((bounds.0 + (bounds.1 - bounds.0) * col as f64 / 20.0) as f32);
            }
        }
        let map = build_projected_map_with_options(
            &lat,
            &lon,
            &ProjectedMapBuildOptions {
                domain: ProjectedDomainBuildOptions::full_domain(1.33).with_projection(projection),
                basemap: Some(ProjectedBasemapBuildOptions::default()),
            },
        )
        .expect("map");
        let extent = MapExtent {
            x_min: map.extent.x_min,
            x_max: map.extent.x_max,
            y_min: map.extent.y_min,
            y_max: map.extent.y_max,
        };
        let lines: Vec<ProjectedPolyline> = map
            .lines
            .iter()
            .map(|l| ProjectedPolyline { points: l.points.clone(), color: l.color.into(), width: l.width, role: l.role })
            .collect();
        let out = thin_dense_admin1(&lines, &extent, w, h, 1);
        let others = |ls: &[ProjectedPolyline]| -> Vec<Vec<(f64, f64)>> {
            ls.iter().filter(|l| l.role != LineworkRole::State).map(|l| l.points.clone()).collect()
        };
        let all = state_px_length(&lines, &extent, w, h);
        assert!(all > 0.0);
        (state_px_length(&out, &extent, w, h) / all, others(&lines) == others(&out))
    }

    #[test]
    fn full_size_conus_and_france_keep_their_lines_and_a_europe_panel_drops_the_departements() {
        let lambert = |sp1: f64, sp2: f64, cm: f64| ProjectionSpec::LambertConformal {
            standard_parallel_1_deg: sp1,
            standard_parallel_2_deg: sp2,
            central_meridian_deg: cm,
        };
        let conus = ((-125.0, -66.0, 23.0, 50.0), lambert(33.0, 45.0, -97.0));
        let hrrr = ((-134.1, -60.9, 21.1, 52.6), lambert(38.5, 38.5, -97.5));
        let europe = ((-15.0, 35.0, 34.0, 66.0), lambert(40.0, 60.0, 10.0));
        let france = ((-5.0, 8.5, 42.0, 51.5), lambert(44.0, 49.0, 2.0));
        // The full-size map (about 1000 px of a 1200 x 900 image).
        for (name, (b, p)) in [("CONUS", conus.clone()), ("HRRR", hrrr.clone()), ("France", france.clone())] {
            let (kept, others) = view(b, p, 1000, 760);
            assert_eq!(kept, 1.0, "{name} full size kept {kept:.3} of its state lines");
            assert!(others);
        }
        // One panel of a three-panel sheet (about 300 px).
        let (kept, others) = view(europe.0, europe.1.clone(), 300, 230);
        assert!(kept < 0.4, "a Europe panel kept {kept:.3} of its admin-1 lines");
        assert!(others);
        let (kept_full, _) = view(europe.0, europe.1, 1000, 760);
        let (kept_france, _) = view(france.0, france.1, 300, 230);
        let (kept_conus, _) = view(conus.0, conus.1, 300, 230);
        eprintln!("kept: Europe full {kept_full:.3}, France panel {kept_france:.3}, CONUS panel {kept_conus:.3}");
        assert!(kept_full > kept);
    }
}
