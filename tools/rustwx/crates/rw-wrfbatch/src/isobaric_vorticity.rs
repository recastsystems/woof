//! Absolute vorticity ON a pressure surface: the curl of the winds read at that pressure.
//!
//! THE BREAKAGE THIS PREVENTS (21 Dec 2026): the 500 mb absolute vorticity map took the vorticity along the model's own
//! levels and read it at 500 hPa. Those levels slope with the ground, so the vertical shear entered as vorticity: a wind
//! that turns or strengthens with height, the same at every place, showed bands along every slope. And a hex frame's
//! winds are earth-relative on a projected grid, whose own axes turn away from east and north off its centre line, so
//! their differences along the grid mixed divergence into it. NCEP's post-processor takes the curl of the isobaric winds
//! (CALVOR after the interpolation), and so does this tree's GRIB2 file.
//!
//! The curl is the circulation around the four neighbours of a cell over the area they enclose, with each earth-relative
//! wind a vector in space: no map factor, grid rotation or projection enters, a grid of any kind (Lambert, latitude and
//! longitude, across the date line, near a pole) is the same sum. On a conformal grid it is the centred difference over
//! two grid lengths. A neighbour that is missing (below the ground) or off the grid is replaced by the cell itself, which
//! is the one-sided difference.
use rayon::prelude::*;

/// The Earth radius the model's own grids are laid on, m.
const EARTH_RADIUS_M: f64 = 6_370_000.0;
/// The Earth's angular velocity, 1/s.
const OMEGA: f64 = 7.2921159e-5;

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// One plane (1/s, row-major `[ny][nx]`) from the earth-relative winds (m/s) of one pressure surface and the
/// coordinates of its cells (degrees). NaN where the cell itself has no wind, or no neighbours enclose an area.
pub(crate) fn absolute_vorticity(
    lat_deg: &[f64],
    lon_deg: &[f64],
    u_earth: &[f32],
    v_earth: &[f32],
    ny: usize,
    nx: usize,
) -> Result<Vec<f32>, String> {
    let cells = ny.checked_mul(nx).ok_or("grid size overflow")?;
    if [lat_deg.len(), lon_deg.len(), u_earth.len(), v_earth.len()].iter().any(|n| *n != cells) {
        return Err(format!("isobaric vorticity needs latitude, longitude, u and v on {ny} x {nx} cells"));
    }
    // Each cell's place on the unit sphere and its wind there, both in space.
    let point = |c: usize| -> Option<(V3, V3)> {
        let (u, v) = (f64::from(u_earth[c]), f64::from(v_earth[c]));
        if !(u.is_finite() && v.is_finite()) {
            return None;
        }
        let (sin_lat, cos_lat) = lat_deg[c].to_radians().sin_cos();
        let (sin_lon, cos_lon) = lon_deg[c].to_radians().sin_cos();
        Some((
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
            [
                -u * sin_lon - v * sin_lat * cos_lon,
                u * cos_lon - v * sin_lat * sin_lon,
                v * cos_lat,
            ],
        ))
    };
    let mut out = vec![f32::NAN; cells];
    out.par_chunks_mut(nx.max(1)).enumerate().for_each(|(j, row)| {
        for (i, slot) in row.iter_mut().enumerate() {
            let c = j * nx + i;
            let Some(centre) = point(c) else { continue };
            let near = |inside: bool, at: usize| if inside { point(at).unwrap_or(centre) } else { centre };
            let ring = [
                near(i + 1 < nx, c + 1),
                near(j + 1 < ny, c + nx),
                near(i > 0, c.wrapping_sub(1)),
                near(j > 0, c.wrapping_sub(nx)),
            ];
            let (mut circulation, mut area) = (0.0f64, 0.0f64);
            for side in 0..4 {
                let ((r1, w1), (r2, w2)) = (ring[side], ring[(side + 1) % 4]);
                let mean = [0.5 * (w1[0] + w2[0]), 0.5 * (w1[1] + w2[1]), 0.5 * (w1[2] + w2[2])];
                circulation += dot(mean, sub(r2, r1));
                let (a, b) = (sub(r1, centre.0), sub(r2, centre.0));
                let cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                area += 0.5 * dot(cross, centre.0);
            }
            // The row order of the frame may run either way; the sign of circulation over area does not depend on it.
            // Under a square metre of enclosed area the neighbours are one place (the row of cells at a pole).
            if area.abs() * EARTH_RADIUS_M * EARTH_RADIUS_M > 1.0 {
                let planetary = 2.0 * OMEGA * lat_deg[c].to_radians().sin();
                *slot = (circulation / (area * EARTH_RADIUS_M) + planetary) as f32;
            }
        }
    });
    Ok(out)
}

/// [`absolute_vorticity`] on each level of `u_planes` and `v_planes` (the same levels in the same order).
pub(crate) fn at_levels(
    lat_deg: &[f64],
    lon_deg: &[f64],
    u_planes: &[(u16, Vec<f32>)],
    v_planes: &[(u16, Vec<f32>)],
    ny: usize,
    nx: usize,
) -> Result<Vec<(u16, Vec<f32>)>, String> {
    u_planes
        .iter()
        .zip(v_planes)
        .map(|((level, u), (_, v))| Ok((*level, absolute_vorticity(lat_deg, lon_deg, u, v, ny, nx)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Lambert conformal grid (one standard latitude 40 N, centre 95 W): row-major latitude and longitude.
    fn lambert(ny: usize, nx: usize, dx: f64, off_x: f64) -> (Vec<f64>, Vec<f64>) {
        let phi1 = 40f64.to_radians();
        let n = phi1.sin();
        let half = |p: f64| (std::f64::consts::FRAC_PI_4 + p / 2.0).tan();
        let f = phi1.cos() * half(phi1).powf(n) / n;
        let rho0 = EARTH_RADIUS_M * f / half(phi1).powf(n);
        let (mut lat, mut lon) = (Vec::new(), Vec::new());
        for j in 0..ny {
            for i in 0..nx {
                let x = off_x + (i as f64 - (nx - 1) as f64 / 2.0) * dx;
                let y = (j as f64 - (ny - 1) as f64 / 2.0) * dx;
                let rho = x.hypot(rho0 - y);
                lat.push((2.0 * (EARTH_RADIUS_M * f / rho).powf(1.0 / n).atan() - std::f64::consts::FRAC_PI_2).to_degrees());
                lon.push(-95.0 + (x.atan2(rho0 - y) / n).to_degrees());
            }
        }
        (lat, lon)
    }

    /// Air turning as a solid body about the Earth's axis has relative vorticity 2 w sin(latitude) everywhere, on a
    /// grid 2,000 km east of its own centre line, in either row order, and up to the grid's edge.
    #[test]
    fn solid_rotation_is_twice_its_rate_on_any_grid() {
        let (ny, nx, w) = (41, 41, 6.0e-6);
        let (lat, lon) = lambert(ny, nx, 3000.0, 2.0e6);
        let global: (Vec<f64>, Vec<f64>) = (0..19 * 36).map(|c| ((c / 36) as f64 * 10.0 - 90.0, (c % 36) as f64 * 10.0)).unzip();
        let flipped: (Vec<f64>, Vec<f64>) = (0..ny * nx).map(|c| (lat[(ny - 1 - c / nx) * nx + c % nx], lon[(ny - 1 - c / nx) * nx + c % nx])).unzip();
        for (name, lat, lon, ny, nx, tolerance) in [
            ("lambert", lat, lon, ny, nx, 2.0e-8), ("rows southward", flipped.0, flipped.1, ny, nx, 2.0e-8),
            ("latitude and longitude", global.0, global.1, 19, 36, 2.0e-6)] {
            let u: Vec<f32> = lat.iter().map(|p| (w * EARTH_RADIUS_M * p.to_radians().cos()) as f32).collect();
            let got = absolute_vorticity(&lat, &lon, &u, &vec![0.0; u.len()], ny, nx).unwrap();
            for (c, value) in got.iter().enumerate() {
                if lat[c].abs() > 89.0 { continue; }
                // One-sided at the edge: first order in the grid length.
                let edge = c / nx == 0 || c / nx == ny - 1 || c % nx == 0 || c % nx == nx - 1;
                if edge && name == "latitude and longitude" { continue; }
                let truth = 2.0 * (w + OMEGA) * lat[c].to_radians().sin();
                let allowed = if edge { 2.0e-7 } else { tolerance };
                assert!((f64::from(*value) - truth).abs() < allowed, "{name} cell {c}: {value} against {truth}");
            }
        }
    }

    /// A cell beside ground above the pressure keeps the one-sided difference; a cell without a wind has none.
    #[test]
    fn a_missing_neighbour_leaves_the_one_sided_difference() {
        let (ny, nx) = (5, 5);
        let (lat, lon) = lambert(ny, nx, 3000.0, 0.0);
        let mut u: Vec<f32> = lat.iter().map(|p| (1.0e-5 * EARTH_RADIUS_M * p.to_radians().cos()) as f32).collect();
        u[2 * nx + 3] = f32::NAN;
        let got = absolute_vorticity(&lat, &lon, &u, &vec![0.0; ny * nx], ny, nx).unwrap();
        assert!(got[2 * nx + 3].is_nan());
        let truth = 2.0 * (1.0e-5 + OMEGA) * lat[2 * nx + 2].to_radians().sin();
        assert!((f64::from(got[2 * nx + 2]) - truth).abs() < 2.0e-7);
    }
}
