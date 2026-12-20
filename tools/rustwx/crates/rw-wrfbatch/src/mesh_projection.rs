//! The map projection a WRF-shaped grid is laid out on, recovered from its own latitudes and longitudes.
//!
//! An ensemble aggregate (`gpuwm-resident-ensemble-products.v1`) carries XLAT and XLONG and no map projection.
//! Drawn with none, the renderer infers a Lambert cone centred on the grid's own middle longitude
//! (`rustwx_render::ProjectionSpec::infer_from_latlon_grid`). A grid cut from a larger frame keeps that frame's
//! projection: a domain cut from the HRRR grid near 81 W is a rectangle on HRRR's cone (true latitude 38.5,
//! standard longitude 97.5 W), which a cone centred on the domain turns by about ten degrees. The map frame inscribed
//! in that turned footprint held 42 % of a 3 km domain's points (a band across its north) and everything outside it
//! was erased (a 10-member HRRR ensemble of a 3 km domain and its 1 km nest, 14 Dec 2026: every ensemble map of both
//! domains, while the control maps, drawn on the wrfout's own MAP_PROJ, were whole).
//!
//! Every conformal projection WRF lays a grid on is a cone of constant `n` about a standard longitude `lam0`
//! (Mercator `n = 0`, polar stereographic `n = +-1`, Lambert in between), and on it the grid's x axis is turned
//! clockwise from true east by `n * (lon - lam0)` at every point. That turn is measured on the mesh, `n` and `lam0`
//! are fitted to it, and a candidate is taken only when the whole grid lands on it as straight, evenly spaced rows
//! and columns. A Lambert cone of the same `n` and `lam0` draws the same shape whatever its standard parallels
//! (they only scale it), so the tangent cone at `asin(n)` stands for the grid's own.

use rustwx_core::GridProjection;
use rustwx_render::ResolvedProjection;

/// How far a row or column may stray from a straight line, in grid cells, for a projection to be the grid's own.
/// Float32 coordinates of a 111 m grid stray about a hundredth of a cell; a cone turned a tenth of a degree from the
/// grid's own moves the end of a 300-cell row by a quarter of a cell.
const STRAIGHT_CELLS: f64 = 0.05;
/// How unevenly rows and columns may be spaced, as a fraction of their mean spacing. Mercator spacing on a regular
/// latitude-longitude mesh 4 degrees tall at 28 N varies by 4 %; a cone of the grid's own shape varies by none.
const EVEN_FRACTION: f64 = 0.01;

/// The projection on which `lat`, `lon` (row-major, `ny` rows of `nx`) is a rectangle of straight, evenly spaced rows
/// and columns: a Lambert cone, a polar stereographic plane or Mercator.
///
/// `None` for a regular latitude-longitude mesh (the renderer's own latitude-longitude handling draws it whole and
/// is left as it is), and for a mesh no candidate lays out as a rectangle (a rotated pole, a Cartesian plane in
/// kilometres, a damaged grid): those keep the renderer's inference.
pub fn recover(lat: &[f32], lon: &[f32], ny: usize, nx: usize) -> Option<GridProjection> {
    if ny < 3 || nx < 3 || lat.len() != ny * nx || lon.len() != ny * nx {
        return None;
    }
    if lat.iter().chain(lon).any(|v| !v.is_finite()) || lat.iter().any(|v| v.abs() > 90.0) {
        return None;
    }
    let middle = f64::from(lon[(ny / 2) * nx + nx / 2]);
    let unwrapped = |cell: usize| middle + wrap(f64::from(lon[cell]) - middle);
    if is_rectangle(ny, nx, |cell| (unwrapped(cell), f64::from(lat[cell]))) {
        return None;
    }
    candidates(lat, lon, ny, nx, middle).into_iter().find(|projection| {
        resolved(projection).is_some_and(|resolved| {
            is_rectangle(ny, nx, |cell| resolved.project(f64::from(lat[cell]), f64::from(lon[cell])))
        })
    })
}

/// The cone fitted to the grid's turn, then Mercator about its middle longitude.
fn candidates(lat: &[f32], lon: &[f32], ny: usize, nx: usize, middle: f64) -> Vec<GridProjection> {
    let mercator = GridProjection::Mercator { latitude_of_true_scale_deg: 0.0, central_meridian_deg: wrap(middle) };
    let Some((n, lam0)) = fitted_cone(lat, lon, ny, nx, middle) else {
        return vec![mercator];
    };
    let cone = if n.abs() >= 0.995 {
        Some(GridProjection::PolarStereographic {
            true_latitude_deg: 60.0f64.copysign(n),
            central_meridian_deg: wrap(lam0),
            south_pole_on_projection_plane: n < 0.0,
        })
    } else if n.abs() >= 0.02 {
        let parallel = n.asin().to_degrees();
        Some(GridProjection::LambertConformal {
            standard_parallel_1_deg: parallel,
            standard_parallel_2_deg: parallel,
            central_meridian_deg: wrap(lam0),
        })
    } else {
        None
    };
    cone.into_iter().chain([mercator]).collect()
}

/// `(n, lam0)` of the cone whose turn `n * (lon - lam0)` best fits the turn measured along the grid's rows and
/// columns. `None` when the rows and columns turn differently (no conformal grid) or the mesh spans no longitude.
fn fitted_cone(lat: &[f32], lon: &[f32], ny: usize, nx: usize, middle: f64) -> Option<(f64, f64)> {
    let step_j = ((ny - 2) / 32).max(1);
    let step_i = ((nx - 2) / 32).max(1);
    let mut samples = Vec::new();
    for j in (1..ny - 1).step_by(step_j) {
        for i in (1..nx - 1).step_by(step_i) {
            let cell = j * nx + i;
            let scale = f64::from(lat[cell]).to_radians().cos();
            if scale < 0.05 {
                continue; // the turn is undefined at a pole
            }
            let east = |a: usize, b: usize| wrap(f64::from(lon[a]) - f64::from(lon[b])) * scale;
            let north = |a: usize, b: usize| f64::from(lat[a]) - f64::from(lat[b]);
            // The x axis's turn clockwise from east, and the y axis's clockwise from north.
            let row = (-north(cell + 1, cell - 1)).atan2(east(cell + 1, cell - 1)).to_degrees();
            let column = east(cell + nx, cell - nx).atan2(north(cell + nx, cell - nx)).to_degrees();
            if wrap(row - column).abs() > 1.0 {
                return None;
            }
            samples.push((middle + wrap(f64::from(lon[cell]) - middle), row + 0.5 * wrap(column - row)));
        }
    }
    if samples.len() < 2 {
        return None;
    }
    let count = samples.len() as f64;
    let mean_lon = samples.iter().map(|s| s.0).sum::<f64>() / count;
    let mean_turn = samples.iter().map(|s| s.1).sum::<f64>() / count;
    let spread: f64 = samples.iter().map(|s| (s.0 - mean_lon).powi(2)).sum();
    if spread <= 1e-12 {
        return None;
    }
    let n = samples.iter().map(|s| (s.0 - mean_lon) * (s.1 - mean_turn)).sum::<f64>() / spread;
    let lam0 = if n.abs() >= 1e-3 { mean_lon - mean_turn / n } else { mean_lon };
    (n.is_finite() && lam0.is_finite()).then_some((n, lam0))
}

/// The renderer's own projector for `projection`, pinned at its standard parallel (a reference latitude moves the
/// origin and never the shape).
fn resolved(projection: &GridProjection) -> Option<ResolvedProjection> {
    match *projection {
        GridProjection::LambertConformal { standard_parallel_1_deg, standard_parallel_2_deg, central_meridian_deg } => {
            Some(ResolvedProjection::LambertConformal {
                standard_parallel_1_deg,
                standard_parallel_2_deg,
                central_meridian_deg,
                reference_latitude_deg: standard_parallel_1_deg,
            })
        }
        GridProjection::PolarStereographic { true_latitude_deg, central_meridian_deg, south_pole_on_projection_plane } => {
            Some(ResolvedProjection::PolarStereographic {
                true_latitude_deg,
                central_meridian_deg,
                south_pole_on_projection_plane,
            })
        }
        GridProjection::Mercator { latitude_of_true_scale_deg, central_meridian_deg } => {
            Some(ResolvedProjection::Mercator { latitude_of_true_scale_deg, central_meridian_deg })
        }
        _ => None,
    }
}

/// Whether the grid, placed at `place(cell) = (x, y)`, is straight, evenly spaced rows and columns: every row
/// within [`STRAIGHT_CELLS`] of one `y` and every column of one `x`, and successive rows and columns spaced within
/// [`EVEN_FRACTION`] of their mean spacing.
fn is_rectangle(ny: usize, nx: usize, place: impl Fn(usize) -> (f64, f64)) -> bool {
    let points: Vec<(f64, f64)> = (0..ny * nx).map(&place).collect();
    if points.iter().any(|(x, y)| !x.is_finite() || !y.is_finite()) {
        return false;
    }
    let rows: Vec<f64> = (0..ny).map(|j| (0..nx).map(|i| points[j * nx + i].1).sum::<f64>() / nx as f64).collect();
    let columns: Vec<f64> = (0..nx).map(|i| (0..ny).map(|j| points[j * nx + i].0).sum::<f64>() / ny as f64).collect();
    let Some(dy) = even_spacing(&rows) else { return false };
    let Some(dx) = even_spacing(&columns) else { return false };
    let row_stray = (0..ny * nx).map(|cell| (points[cell].1 - rows[cell / nx]).abs()).fold(0.0, f64::max);
    let column_stray = (0..ny * nx).map(|cell| (points[cell].0 - columns[cell % nx]).abs()).fold(0.0, f64::max);
    row_stray <= STRAIGHT_CELLS * dy && column_stray <= STRAIGHT_CELLS * dx
}

/// The mean step of `positions` when every step has one sign and lies within [`EVEN_FRACTION`] of the mean.
fn even_spacing(positions: &[f64]) -> Option<f64> {
    let steps: Vec<f64> = positions.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let mean = steps.iter().sum::<f64>() / steps.len() as f64;
    let even = mean.abs() > 0.0 && steps.iter().all(|step| (step - mean).abs() <= EVEN_FRACTION * mean.abs());
    even.then_some(mean.abs())
}

/// A longitude difference (or longitude) folded into (-180, 180].
fn wrap(degrees: f64) -> f64 {
    let folded = (degrees + 180.0).rem_euclid(360.0) - 180.0;
    if folded == -180.0 { 180.0 } else { folded }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WRF-shaped grid of `ny` x `nx` points `dx_m` apart, centred on (`lat_c`, `lon_c`), on `projection`.
    fn grid_on(projection: ResolvedProjection, lat_c: f64, lon_c: f64, ny: usize, nx: usize, dx_m: f64)
        -> (Vec<f32>, Vec<f32>) {
        let (xc, yc) = projection.project(lat_c, lon_c);
        let (mut lat, mut lon) = (Vec::new(), Vec::new());
        for j in 0..ny {
            for i in 0..nx {
                let x = xc + (i as f64 - (nx - 1) as f64 / 2.0) * dx_m;
                let y = yc + (j as f64 - (ny - 1) as f64 / 2.0) * dx_m;
                let (la, lo) = unproject(projection, x, y);
                lat.push(la as f32);
                lon.push(lo as f32);
            }
        }
        (lat, lon)
    }

    /// The renderer's own inverse, and a spherical polar stereographic inverse (the renderer has none).
    fn unproject(projection: ResolvedProjection, x: f64, y: f64) -> (f64, f64) {
        if let ResolvedProjection::PolarStereographic { central_meridian_deg, south_pole_on_projection_plane, .. } =
            projection
        {
            // Bisection on the forward map along the meridian through (x, y): exact to the forward's own precision.
            let lon = central_meridian_deg
                + if south_pole_on_projection_plane { x.atan2(y) } else { x.atan2(-y) }.to_degrees();
            let rho = x.hypot(y);
            let (mut lo, mut hi) = if south_pole_on_projection_plane { (-90.0, 0.0) } else { (0.0, 90.0) };
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                let (px, py) = projection.project(mid, lon);
                let further = px.hypot(py) > rho;
                if further == !south_pole_on_projection_plane { lo = mid } else { hi = mid }
            }
            return (0.5 * (lo + hi), wrap(lon));
        }
        projection.unproject(x, y).expect("an inverse inside the domain")
    }

    fn hrrr() -> ResolvedProjection {
        ResolvedProjection::LambertConformal {
            standard_parallel_1_deg: 38.5,
            standard_parallel_2_deg: 38.5,
            central_meridian_deg: -97.5,
            reference_latitude_deg: 38.5,
        }
    }

    fn cone(projection: Option<GridProjection>) -> (f64, f64) {
        match projection {
            Some(GridProjection::LambertConformal { standard_parallel_1_deg, central_meridian_deg, .. }) => {
                (standard_parallel_1_deg, central_meridian_deg)
            }
            other => panic!("expected a Lambert cone, got {other:?}"),
        }
    }

    /// A 3 km grid cut from HRRR's cone far east of its standard longitude, and a 1 km nest inside it, both recover
    /// HRRR's cone (true latitude 38.5, standard longitude 97.5 W).
    #[test]
    fn a_grid_cut_from_hrrr_far_from_its_meridian_recovers_hrrr_cone() {
        for (ny, nx, dx, lat_c, lon_c) in [(97, 132, 3000.0, 29.5, -83.0), (196, 271, 1000.0, 29.6, -82.8),
                                            (142, 172, 3000.0, 34.0, -78.5), (366, 456, 1000.0, 34.1, -78.4)] {
            let (lat, lon) = grid_on(hrrr(), lat_c, lon_c, ny, nx, dx);
            let (parallel, meridian) = cone(recover(&lat, &lon, ny, nx));
            assert!((parallel - 38.5).abs() < 0.5, "{ny}x{nx}: parallel {parallel}");
            assert!((meridian + 97.5).abs() < 0.5, "{ny}x{nx}: meridian {meridian}");
        }
    }

    /// A domain centred on its own standard longitude (the site's own domains) and a southern-hemisphere cone.
    #[test]
    fn centred_and_southern_cones_are_recovered() {
        let centred = ResolvedProjection::LambertConformal {
            standard_parallel_1_deg: 47.0, standard_parallel_2_deg: 47.0,
            central_meridian_deg: -120.5, reference_latitude_deg: 47.0,
        };
        let (lat, lon) = grid_on(centred, 47.2, -120.5, 101, 101, 3000.0);
        let (parallel, meridian) = cone(recover(&lat, &lon, 101, 101));
        assert!((parallel - 47.0).abs() < 1.0 && (meridian + 120.5).abs() < 1.0, "{parallel} {meridian}");
        let south = ResolvedProjection::LambertConformal {
            standard_parallel_1_deg: -35.0, standard_parallel_2_deg: -35.0,
            central_meridian_deg: 135.0, reference_latitude_deg: -35.0,
        };
        let (lat, lon) = grid_on(south, -33.9, 151.2, 120, 160, 3000.0);
        let (parallel, meridian) = cone(recover(&lat, &lon, 120, 160));
        assert!((parallel + 35.0).abs() < 1.0 && (meridian - 135.0).abs() < 1.0, "{parallel} {meridian}");
    }

    /// Mercator and polar stereographic grids are recovered as themselves.
    #[test]
    fn mercator_and_polar_grids_are_recovered() {
        let mercator = ResolvedProjection::Mercator { latitude_of_true_scale_deg: 20.0, central_meridian_deg: -60.0 };
        let (lat, lon) = grid_on(mercator, 15.0, -60.0, 300, 500, 9000.0);
        assert!(matches!(recover(&lat, &lon, 300, 500), Some(GridProjection::Mercator { .. })));
        let polar = ResolvedProjection::PolarStereographic {
            true_latitude_deg: 60.0, central_meridian_deg: -150.0, south_pole_on_projection_plane: false,
        };
        let (lat, lon) = grid_on(polar, 64.8, -147.7, 150, 200, 3000.0);
        match recover(&lat, &lon, 150, 200) {
            Some(GridProjection::PolarStereographic { central_meridian_deg, south_pole_on_projection_plane, .. }) => {
                assert!((central_meridian_deg + 150.0).abs() < 1.0 && !south_pole_on_projection_plane);
            }
            other => panic!("expected polar stereographic, got {other:?}"),
        }
    }

    /// A regular latitude-longitude mesh and a mesh that is no conformal grid keep the renderer's inference.
    #[test]
    fn latlon_and_irregular_meshes_keep_the_renderers_inference() {
        let (ny, nx) = (48usize, 40usize);
        let (mut lat, mut lon) = (Vec::new(), Vec::new());
        for j in 0..ny { for i in 0..nx { lat.push(27.0 + 0.05 * j as f32); lon.push(-81.5 + 0.05 * i as f32); } }
        assert_eq!(recover(&lat, &lon, ny, nx), None);
        // Sheared: rows turn, columns do not.
        let sheared_lat: Vec<f32> = (0..ny * nx).map(|c| lat[c] + 0.01 * (c % nx) as f32).collect();
        assert_eq!(recover(&sheared_lat, &lon, ny, nx), None);
        // A Cartesian plane's kilometres read as degrees are a regular mesh.
        let km_north: Vec<f32> = (0..ny * nx).map(|c| 0.5 + (c / nx) as f32).collect();
        let km_east: Vec<f32> = (0..ny * nx).map(|c| 0.5 + (c % nx) as f32).collect();
        assert_eq!(recover(&km_north, &km_east, ny, nx), None);
    }

    /// A grid crossing the antimeridian is recovered like any other.
    #[test]
    fn a_grid_across_the_antimeridian_is_recovered() {
        let aleutians = ResolvedProjection::LambertConformal {
            standard_parallel_1_deg: 52.0, standard_parallel_2_deg: 52.0,
            central_meridian_deg: -170.0, reference_latitude_deg: 52.0,
        };
        let (lat, lon) = grid_on(aleutians, 52.0, 179.0, 120, 200, 3000.0);
        assert!(lon.iter().any(|v| *v > 170.0) && lon.iter().any(|v| *v < -170.0), "the grid crosses 180");
        let (parallel, meridian) = cone(recover(&lat, &lon, 120, 200));
        assert!((parallel - 52.0).abs() < 1.0 && (meridian + 170.0).abs() < 1.0, "{parallel} {meridian}");
    }
}
