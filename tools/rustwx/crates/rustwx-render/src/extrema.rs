//! Where the highs and lows of a contour field are, on a map that shows a
//! continent or the whole globe.
//!
//! THE DEFECT THIS FIXES (hex whole-globe sea-level pressure maps, 20 Dec
//! 2026).  The H and L search smoothed the field over a fixed number of grid
//! cells, about 1,200 km on a 1 degree grid, and printed the field's own value
//! at the place where the SMOOTHED field was lowest: a deep North Pacific low
//! was marked "L 968.9" beside its own 960 hPa isobar, off its centre.  It
//! asked each low to be in the lowest fifth of the whole map and marked at
//! most three, so on a globe the Southern Ocean took every mark.
//!
//! Here the search is in kilometres and goes round the Earth's seam; every
//! mark is moved to the field's own minimum or maximum and prints that value;
//! and a system is ranked by how far it stands from the pressure about it, not
//! by its place in the map's whole range.

/// The coordinates a contour field's marks and its whole-globe rules need.
#[derive(Debug, Clone)]
pub struct GridPlaces {
    pub lat_deg: Vec<f32>,
    pub lon_deg: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
    /// The first and last columns are neighbours on the ground.
    pub wraps: bool,
    /// Each row's spacing along the row, and the spacing between rows (km).
    row_km: Vec<f64>,
    column_km: f64,
}

/// One high or low: its grid place, the field's value there, and how far that
/// value stands from the mean about it (positive for either kind).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mark {
    pub j: usize,
    pub i: usize,
    pub value: f64,
    pub stands_out: f64,
}

/// How far from its centre a system's surroundings are read (km).
const RING_KM: f64 = 900.0;
/// No mark, and on a whole-globe map no line, beyond this latitude: a
/// cylindrical map draws the pole as a line, where one place is a whole row.
pub const POLE_ROWS_FROM_DEG: f32 = 84.0;

fn ground_km(a: (f32, f32), b: (f32, f32)) -> f64 {
    let (lat0, lon0) = (f64::from(a.0).to_radians(), f64::from(a.1).to_radians());
    let (lat1, lon1) = (f64::from(b.0).to_radians(), f64::from(b.1).to_radians());
    let h = ((lat1 - lat0) * 0.5).sin().powi(2) + lat0.cos() * lat1.cos() * ((lon1 - lon0) * 0.5).sin().powi(2);
    2.0 * 6371.0 * h.sqrt().min(1.0).asin()
}

impl GridPlaces {
    pub fn new(lat_deg: &[f32], lon_deg: &[f32], nx: usize, ny: usize) -> Option<Self> {
        if nx < 8 || ny < 8 || lat_deg.len() != nx * ny || lon_deg.len() != nx * ny {
            return None;
        }
        let at = |j: usize, i: usize| (lat_deg[j * nx + i], lon_deg[j * nx + i]);
        let middle = |values: Vec<f64>| {
            let mut values: Vec<f64> = values.into_iter().filter(|v| v.is_finite() && *v > 0.0).collect();
            values.sort_by(f64::total_cmp);
            values.get(values.len() / 2).copied()
        };
        let row_km: Vec<f64> = (0..ny)
            .map(|j| middle((0..nx - 1).step_by((nx / 16).max(1)).map(|i| ground_km(at(j, i), at(j, i + 1))).collect()).unwrap_or(0.0).max(0.05))
            .collect();
        let column_km = middle((0..ny - 1).step_by((ny / 16).max(1)).map(|j| ground_km(at(j, nx / 2), at(j + 1, nx / 2))).collect())?;
        let j = (0..ny).max_by(|a, b| row_km[*a].total_cmp(&row_km[*b]))?;
        let round = std::f64::consts::TAU * 6371.0 * f64::from(at(j, 0).0).to_radians().cos();
        let wraps = ground_km(at(j, 0), at(j, nx - 1)) < 1.6 * row_km[j] && row_km[j] * nx as f64 > 0.6 * round;
        Some(Self { lat_deg: lat_deg.to_vec(), lon_deg: lon_deg.to_vec(), nx, ny, wraps, row_km, column_km })
    }

    fn at(&self, k: usize) -> (f32, f32) {
        (self.lat_deg[k], self.lon_deg[k])
    }

    fn column(&self, i: i64) -> Option<usize> {
        let nx = self.nx as i64;
        if self.wraps { Some(i.rem_euclid(nx) as usize) } else { (i >= 0 && i < nx).then_some(i as usize) }
    }

    /// Every grid point within `reach_km` of point `k`, with its distance.
    fn within(&self, k: usize, reach_km: f64, mut visit: impl FnMut(usize, f64)) {
        let (j0, i0) = (k / self.nx, k % self.nx);
        let rows = (reach_km / self.column_km).ceil() as i64;
        for j in (j0 as i64 - rows).max(0)..=(j0 as i64 + rows).min(self.ny as i64 - 1) {
            let j = j as usize;
            let half = ((1.1 * reach_km / self.row_km[j]).ceil() as i64).min(self.nx as i64 / 2);
            let last = if self.wraps && 2 * half >= self.nx as i64 { half - 1 } else { half };
            for step in -half..=last {
                let Some(i) = self.column(i0 as i64 + step) else { continue };
                let other = j * self.nx + i;
                let km = ground_km(self.at(k), self.at(other));
                if km <= reach_km {
                    visit(other, km);
                }
            }
        }
    }
}

/// Three box means along one line, missing points left out; `sum` and `count`
/// are the field and its mask.
fn blur_line(sum: &mut [f64], count: &mut [f64], half: usize, wraps: bool) {
    let n = sum.len();
    let half = half.min(n.saturating_sub(1) / 2);
    if half == 0 {
        return;
    }
    let pick = |line: &[f64], k: i64| -> f64 {
        if wraps {
            line[k.rem_euclid(n as i64) as usize]
        } else if k >= 0 && k < n as i64 {
            line[k as usize]
        } else {
            0.0
        }
    };
    for line in [sum, count] {
        for _ in 0..3 {
            let before = line.to_vec();
            let half = half as i64;
            let mut run: f64 = (-half..=half).map(|k| pick(&before, k)).sum();
            for (k, value) in line.iter_mut().enumerate() {
                *value = run;
                run += pick(&before, k as i64 + half + 1) - pick(&before, k as i64 - half);
            }
            let scale = 1.0 / (2 * half + 1) as f64;
            line.iter_mut().for_each(|value| *value *= scale);
        }
    }
}

/// The field smoothed over `sigma_km` on the ground.
fn smoothed(data: &[f64], places: &GridPlaces, sigma_km: f64) -> Vec<f64> {
    let (nx, ny) = (places.nx, places.ny);
    let boxes = |km: f64| ((sigma_km / km - 0.5).round().max(1.0) as usize).min(nx / 4);
    let finite = || data.iter().filter(|v| v.is_finite());
    let mean = finite().sum::<f64>() / finite().count().max(1) as f64;
    let mut sum: Vec<f64> = data.iter().map(|v| if v.is_finite() { *v - mean } else { 0.0 }).collect();
    let mut count: Vec<f64> = data.iter().map(|v| f64::from(u8::from(v.is_finite()))).collect();
    for j in 0..ny {
        let row = j * nx..(j + 1) * nx;
        blur_line(&mut sum[row.clone()], &mut count[row], boxes(places.row_km[j]), places.wraps);
    }
    let (mut s, mut c) = (vec![0.0; ny], vec![0.0; ny]);
    for i in 0..nx {
        for j in 0..ny {
            s[j] = sum[j * nx + i];
            c[j] = count[j * nx + i];
        }
        blur_line(&mut s, &mut c, boxes(places.column_km), false);
        for j in 0..ny {
            sum[j * nx + i] = s[j];
            count[j * nx + i] = c[j];
        }
    }
    (0..nx * ny).map(|k| if count[k] > 1e-6 && data[k].is_finite() { mean + sum[k] / count[k] } else { f64::NAN }).collect()
}

/// How deep each low of a field is: how far the pressure must rise from it
/// before the ground it closes off joins a deeper low's.  Every other point
/// has 0, the field's lowest has infinity.  A low of 4 hPa has a closed
/// isobar at any 4 hPa interval.
fn depth_of_lows(field: &[f64], places: &GridPlaces) -> Vec<f64> {
    fn root(parent: &mut [u32], mut k: u32) -> u32 {
        while parent[k as usize] != k {
            parent[k as usize] = parent[parent[k as usize] as usize];
            k = parent[k as usize];
        }
        k
    }
    let (nx, ny) = (places.nx, places.ny);
    let mut order: Vec<u32> = (0..field.len() as u32).filter(|k| field[*k as usize].is_finite()).collect();
    order.sort_unstable_by(|a, b| field[*a as usize].total_cmp(&field[*b as usize]).then(a.cmp(b)));
    const NONE: u32 = u32::MAX;
    // A basin's root is its lowest point: points join in rising order.
    let mut parent = vec![NONE; field.len()];
    let mut depth = vec![0.0; field.len()];
    for k in order {
        let (j, i) = ((k as usize / nx) as i64, (k as usize % nx) as i64);
        parent[k as usize] = k;
        for (dj, di) in NEIGHBOURS {
            let Some(i) = places.column(i + di).filter(|_| j + dj >= 0 && j + dj < ny as i64) else { continue };
            let other = (j + dj) as usize * nx + i;
            if parent[other] == NONE {
                continue;
            }
            let (a, b) = (root(&mut parent, k), root(&mut parent, other as u32));
            if a == b {
                continue;
            }
            let lower = |x: u32, y: u32| field[x as usize].total_cmp(&field[y as usize]).then(x.cmp(&y)).is_lt();
            let (deep, shallow) = if lower(a, b) { (a, b) } else { (b, a) };
            depth[shallow as usize] = field[k as usize] - field[shallow as usize];
            parent[shallow as usize] = deep;
        }
    }
    for k in 0..field.len() {
        if parent[k] == k as u32 {
            depth[k] = f64::INFINITY;
        }
    }
    depth
}

const NEIGHBOURS: [(i64, i64); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];

/// The highs or the lows of a field: the smoothed field's extrema, each moved
/// to the field's own, that are closed off by at least `least`
/// ([`depth_of_lows`]).  The one that stands furthest from the mean about it
/// is first.
pub fn wide_marks(data: &[f64], places: &GridPlaces, high: bool, sigma_km: f64, least: f64, masked: impl Fn(usize) -> bool) -> Vec<Mark> {
    let (nx, ny) = (places.nx, places.ny);
    if data.len() != nx * ny {
        return Vec::new();
    }
    // Lows of the field or of its negative: one search.
    let field: Vec<f64> = if high { data.iter().map(|v| -v).collect() } else { data.to_vec() };
    let smooth = smoothed(&field, places, sigma_km);
    let around = |plane: &[f64], k: usize| -> Vec<(usize, f64)> {
        let (j, i) = ((k / nx) as i64, (k % nx) as i64);
        let mut out = Vec::with_capacity(8);
        for (dj, di) in NEIGHBOURS {
            if j + dj < 0 || j + dj >= ny as i64 {
                continue;
            }
            if let Some(i) = places.column(i + di) {
                let other = (j + dj) as usize * nx + i;
                if plane[other].is_finite() {
                    out.push((other, plane[other]));
                }
            }
        }
        out
    };
    let depth = depth_of_lows(&field, places);
    let reach_km = 2.2 * sigma_km;
    let mut marks: Vec<Mark> = Vec::new();
    for k in 0..nx * ny {
        let j = k / nx;
        if !smooth[k].is_finite() || j == 0 || j + 1 == ny || places.lat_deg[k].abs() > POLE_ROWS_FROM_DEG {
            continue;
        }
        let near = around(&smooth, k);
        if near.len() < 8 || near.iter().any(|(other, v)| *v < smooth[k] || (*v == smooth[k] && *other < k)) {
            continue;
        }
        let (mut lowest, mut best) = (true, k);
        places.within(k, reach_km, |other, km| {
            lowest &= !(smooth[other] < smooth[k]);
            if km <= 0.75 * reach_km && field[other].is_finite() && !(field[other] >= field[best]) {
                best = other;
            }
        });
        if !lowest || !field[best].is_finite() {
            continue;
        }
        // From there down the field itself: the disc's lowest point can lie on a slope at its rim.
        while let Some((next, _)) = around(&field, best).into_iter().filter(|(_, v)| *v < field[best]).min_by(|a, b| a.1.total_cmp(&b.1)) {
            best = next;
        }
        if places.lat_deg[best].abs() > POLE_ROWS_FROM_DEG || depth[best] < least || masked(best) || marks.iter().any(|m| m.j * nx + m.i == best) {
            continue;
        }
        let (mut sum, mut seen, mut all) = (0.0, 0usize, 0usize);
        places.within(best, 1.15 * RING_KM, |other, km| {
            if km >= 0.85 * RING_KM {
                all += 1;
                if field[other].is_finite() {
                    seen += 1;
                    sum += field[other];
                }
            }
        });
        // A system at the edge of the data is not seen whole.
        if seen == 0 || seen * 4 < all * 3 {
            continue;
        }
        let stands_out = sum / seen as f64 - field[best];
        if stands_out > 0.0 {
            marks.push(Mark { j: best / nx, i: best % nx, value: data[best], stands_out });
        }
    }
    marks.sort_by(|a, b| b.stands_out.total_cmp(&a.stands_out));
    marks
}

/// A candidate of the regional search moved from the smoothed field's extremum
/// to the field's own, within `reach` cells; the place itself where the field
/// only slopes past it.
pub fn own_extremum(data: &[f64], nx: usize, ny: usize, j: usize, i: usize, reach: usize, high: bool) -> (usize, usize) {
    let better = |a: f64, b: f64| if high { a > b } else { a < b };
    let (mut cj, mut ci) = (j, i);
    let step = (reach / 2).max(1);
    for _ in 0..4 {
        let (mut bj, mut bi) = (cj, ci);
        for jj in cj.saturating_sub(step)..=(cj + step).min(ny - 1) {
            for ii in ci.saturating_sub(step)..=(ci + step).min(nx - 1) {
                let (value, best) = (data[jj * nx + ii], data[bj * nx + bi]);
                if value.is_finite() && (!best.is_finite() || better(value, best)) {
                    (bj, bi) = (jj, ii);
                }
            }
        }
        if (bj, bi) == (cj, ci) {
            return (cj, ci);
        }
        if bj.abs_diff(j) > reach || bi.abs_diff(i) > reach {
            return (j, i);
        }
        (cj, ci) = (bj, bi);
    }
    (j, i)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn globe(step: f32) -> (Vec<f32>, Vec<f32>, usize, usize) {
        let (nx, ny) = ((360.0 / step) as usize, (180.0 / step) as usize + 1);
        let lat = (0..nx * ny).map(|k| -90.0 + step * (k / nx) as f32).collect();
        let lon = (0..nx * ny).map(|k| -180.0 + step * (k % nx) as f32).collect();
        (lat, lon, nx, ny)
    }

    /// 1,010 hPa with a low at each of `lows`: (lat, lon, depth, e-folding km).
    fn field(lat: &[f32], lon: &[f32], lows: &[(f32, f32, f64, f64)]) -> Vec<f64> {
        lat.iter()
            .zip(lon)
            .map(|(la, lo)| {
                1010.0
                    - lows.iter().map(|(a, o, depth, km)| depth * (-(ground_km((*la, *lo), (*a, *o)) / km).powf(1.3)).exp()).sum::<f64>()
                    - 12.0 * f64::from((la.abs() - 30.0).max(0.0) / 60.0)
            })
            .collect()
    }

    /// THE DEFECT: a deep, sharp low was marked several hPa too weak and off its centre, and only three lows of a
    /// whole globe were marked.
    #[test]
    fn every_deep_low_of_a_globe_is_marked_at_its_own_centre_with_its_own_value() {
        let (lat, lon, nx, ny) = globe(1.0);
        let lows = [
            (52.0, -178.0, 58.0, 500.0),
            (61.0, -28.0, 45.0, 450.0),
            (-58.0, 20.0, 40.0, 600.0),
            (-60.0, 95.0, 38.0, 600.0),
            (-55.0, -140.0, 36.0, 600.0),
            (15.0, 135.0, 30.0, 220.0),
        ];
        let data = field(&lat, &lon, &lows);
        let places = GridPlaces::new(&lat, &lon, nx, ny).unwrap();
        assert!(places.wraps);
        let marks = wide_marks(&data, &places, false, 220.0, 2.0, |_| false);
        for (la, lo, ..) in lows {
            let mark = marks
                .iter()
                .find(|m| ground_km((lat[m.j * nx + m.i], lon[m.j * nx + m.i]), (la, lo)) < 130.0)
                .unwrap_or_else(|| panic!("no mark at {la} {lo}: {marks:?}"));
            assert_eq!(mark.value, data[mark.j * nx + mark.i]);
            let centre = data
                .iter()
                .enumerate()
                .filter(|(k, _)| ground_km((lat[*k], lon[*k]), (la, lo)) < 300.0)
                .map(|(_, v)| *v)
                .fold(f64::INFINITY, f64::min);
            assert_eq!(mark.value, centre, "{la} {lo}");
        }
    }

    #[test]
    fn a_shoulder_between_deep_lows_is_no_high() {
        let (lat, lon, nx, ny) = globe(1.0);
        // two deep lows and, between them, pressure a little above its surroundings along one line only
        let data = field(&lat, &lon, &[(50.0, -170.0, 50.0, 700.0), (50.0, -140.0, 50.0, 700.0)]);
        let places = GridPlaces::new(&lat, &lon, nx, ny).unwrap();
        let highs = wide_marks(&data, &places, true, 220.0, 3.0, |_| false);
        assert!(
            highs.iter().all(|m| ground_km((lat[m.j * nx + m.i], lon[m.j * nx + m.i]), (50.0, -155.0)) > 1_000.0),
            "{highs:?}"
        );
    }

    #[test]
    fn a_low_is_as_deep_as_the_ground_it_closes_off() {
        let (lat, lon, nx, ny) = globe(2.0);
        // both on a grid point, so that the grid holds their full depth
        let data = field(&lat, &lon, &[(46.0, 180.0, 40.0, 500.0), (46.0, 0.0, 20.0, 500.0)]);
        let places = GridPlaces::new(&lat, &lon, nx, ny).unwrap();
        let depth = depth_of_lows(&data, &places);
        let at = |la: f32, lo: f32| (0..nx * ny).filter(|k| ground_km((lat[*k], lon[*k]), (la, lo)) < 300.0).map(|k| depth[k]).fold(0.0, f64::max);
        assert_eq!(at(46.0, 180.0), f64::INFINITY);
        assert!((15.0..25.0).contains(&at(46.0, 0.0)), "{}", at(46.0, 0.0));
    }

    #[test]
    fn a_low_astride_the_seam_is_one_low() {
        let (lat, lon, nx, ny) = globe(1.0);
        let data = field(&lat, &lon, &[(50.0, 180.0, 40.0, 500.0)]);
        let places = GridPlaces::new(&lat, &lon, nx, ny).unwrap();
        let marks = wide_marks(&data, &places, false, 220.0, 2.0, |_| false);
        assert_eq!(marks.iter().filter(|m| m.value < 980.0).count(), 1, "{marks:?}");
    }

    #[test]
    fn a_regional_mark_moves_to_the_fields_own_lowest_point() {
        let (nx, ny) = (60usize, 60usize);
        let mut data: Vec<f64> = (0..nx * ny).map(|k| 1000.0 + 0.1 * (((k % nx) as f64 - 30.0).powi(2) + ((k / nx) as f64 - 30.0).powi(2)).sqrt()).collect();
        data[33 * nx + 27] = 980.0;
        assert_eq!(own_extremum(&data, nx, ny, 30, 30, 10, false), (33, 27));
        // a field that only slopes gives the place itself
        let slope: Vec<f64> = (0..nx * ny).map(|k| (k % nx) as f64).collect();
        assert_eq!(own_extremum(&slope, nx, ny, 30, 30, 10, false), (30, 30));
    }
}
