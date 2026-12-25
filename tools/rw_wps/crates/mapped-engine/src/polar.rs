//! WPS polar-stereographic projection math, for a DECLARED source grid
//! (GRIB2 Grid Definition Template 3.20: HRRR Alaska).
//!
//! Transcribed from `gpuwm.static.projection.PolarStereoGrid`, itself a
//! transcription of WPS `module_llxy.F` (`set_ps` :696, `llij_ps` :732,
//! `ijll_ps` :777).  As for the Lambert family, only what the decode path
//! needs is here: the grid a declaration implies and the
//! `(SINALPHA, COSALPHA)` field that turns grid-relative wind components
//! into the earth basis.  A polar grid is declared with the Lambert
//! parameter set: `latin1` (= `latin2`) is GRIB2's LaD, the latitude where
//! `dx_m` is true, and `lov` is LoV, the longitude parallel to +y.

use crate::lambert::{wrap180, wrap180_declared, EARTH_RADIUS_M};

const RAD_PER_DEG: f64 = std::f64::consts::PI / 180.0;
const DEG_PER_RAD: f64 = 180.0 / std::f64::consts::PI;

/// One polar-stereographic grid, set up from its known point.
#[derive(Debug, Clone)]
pub struct PolarGrid {
    pub truelat1: f64,
    pub stand_lon: f64,
    pub hemi: f64,
    rebydx: f64,
    polei: f64,
    polej: f64,
}

impl PolarGrid {
    /// `ProjectedGrid.__init__` + `PolarStereoGrid._setup` (`set_ps`).
    pub fn new(
        ref_lat: f64,
        ref_lon: f64,
        truelat1: f64,
        stand_lon: f64,
        dx: f64,
        known_x: f64,
        known_y: f64,
    ) -> Self {
        let hemi = if truelat1 < 0.0 { -1.0 } else { 1.0 };
        let rebydx = EARTH_RADIUS_M / dx;
        let reflon = stand_lon + 90.0;
        let scale_top = 1.0 + hemi * (truelat1 * RAD_PER_DEG).sin();
        let ala1 = ref_lat * RAD_PER_DEG;
        let rsw = rebydx * ala1.cos() * scale_top / (1.0 + hemi * ala1.sin());
        let alo1 = (ref_lon - reflon) * RAD_PER_DEG;
        Self {
            truelat1,
            stand_lon,
            hemi,
            rebydx,
            polei: known_x - rsw * alo1.cos(),
            polej: known_y - hemi * rsw * alo1.sin(),
        }
    }

    /// The grid a DECLARED polar source implies, its first point at (1, 1);
    /// the declared spacing is scaled by `R_WPS / earth_radius_m`, as for
    /// a declared Lambert source.
    pub fn from_declaration(parameters: &crate::model::LambertParameters) -> Self {
        let scale = EARTH_RADIUS_M / parameters.sphere_radius_m();
        Self::new(
            parameters.lat1,
            wrap180_declared(parameters.lon1),
            parameters.latin1,
            wrap180_declared(parameters.lov),
            parameters.dx_m * scale,
            1.0,
            1.0,
        )
    }

    /// `llij_ps`: one-based grid coordinates of a geographic point.
    pub fn latlon_to_ij(&self, latitude: f64, longitude: f64) -> (f64, f64) {
        let reflon = self.stand_lon + 90.0;
        let scale_top = 1.0 + self.hemi * (self.truelat1 * RAD_PER_DEG).sin();
        let ala = latitude * RAD_PER_DEG;
        let rm = self.rebydx * ala.cos() * scale_top / (1.0 + self.hemi * ala.sin());
        let alo = (longitude - reflon) * RAD_PER_DEG;
        (self.polei + rm * alo.cos(), self.polej + self.hemi * rm * alo.sin())
    }

    /// `ijll_ps` at one grid coordinate.
    pub fn ij_to_latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let reflon = self.stand_lon + 90.0;
        let scale_top = 1.0 + self.hemi * (self.truelat1 * RAD_PER_DEG).sin();
        let xx = x - self.polei;
        let yy = (y - self.polej) * self.hemi;
        let r2 = xx * xx + yy * yy;
        if r2 == 0.0 {
            return (self.hemi * 90.0, wrap180(reflon));
        }
        let gi2 = (self.rebydx * scale_top).powi(2);
        let latitude = DEG_PER_RAD * self.hemi * ((gi2 - r2) / (gi2 + r2)).asin();
        let arccos = (xx / r2.sqrt()).acos();
        let longitude = if yy > 0.0 {
            reflon + DEG_PER_RAD * arccos
        } else {
            reflon - DEG_PER_RAD * arccos
        };
        (latitude, wrap180(longitude))
    }
}

/// Source-grid `(SINALPHA, COSALPHA)` over rows `rows` and columns
/// `columns` of a declared polar grid, row major in (y, x): the angle from
/// the grid's +y to local north, `hemi * (stand_lon - lon)`, the Lambert
/// rotation with a cone of one.
pub fn declared_grid_rotation_within(
    parameters: &crate::model::LambertParameters,
    rows: [usize; 2],
    columns: [usize; 2],
) -> (Vec<f64>, Vec<f64>) {
    let grid = PolarGrid::from_declaration(parameters);
    let out: Vec<(Vec<f64>, Vec<f64>)> = crate::threads::install(|| {
        use rayon::prelude::*;
        (rows[0]..rows[1]).into_par_iter().map(|row| {
            let width = columns[1].saturating_sub(columns[0]);
            let mut sina = Vec::with_capacity(width);
            let mut cosa = Vec::with_capacity(width);
            for column in columns[0]..columns[1] {
                let (_latitude, longitude) = grid.ij_to_latlon(
                    (column + 1) as f64,
                    row as f64 * parameters.dy_m / parameters.dx_m + 1.0);
                let difference = wrap180(grid.stand_lon - longitude);
                let alpha = grid.hemi * difference * RAD_PER_DEG;
                sina.push(alpha.sin());
                cosa.push(alpha.cos());
            }
            (sina, cosa)
        }).collect()
    });
    let cells = rows[1].saturating_sub(rows[0]) * columns[1].saturating_sub(columns[0]);
    let mut sina = Vec::with_capacity(cells);
    let mut cosa = Vec::with_capacity(cells);
    for (row_sina, row_cosa) in out {
        sina.extend_from_slice(&row_sina);
        cosa.extend_from_slice(&row_cosa);
    }
    (sina, cosa)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// HRRR Alaska's own grid, from the Section 3 of a 2026-12-02 00Z
    /// wrfprsf00.ak record (GDT 3.20).
    fn hrrr_alaska() -> crate::model::LambertParameters {
        crate::model::LambertParameters {
            latin1: 60.0,
            latin2: 60.0,
            lov: 225.0,
            lat1: 41.612949,
            lon1: 185.117126,
            dx_m: 3000.0,
            dy_m: 3000.0,
            nx: 1299,
            ny: 919,
            earth_radius_m: 6_371_229.0,
            shape_of_earth: 6,
        }
    }

    #[test]
    fn the_first_point_is_one_one_and_the_inverse_returns_it() {
        let grid = PolarGrid::from_declaration(&hrrr_alaska());
        let (x, y) = grid.latlon_to_ij(41.612949, wrap180_declared(185.117126));
        assert!((x - 1.0).abs() < 1e-9 && (y - 1.0).abs() < 1e-9, "{x} {y}");
        let (lat, lon) = grid.ij_to_latlon(1.0, 1.0);
        assert!((lat - 41.612949).abs() < 1e-9, "{lat}");
        assert!((lon - wrap180_declared(185.117126)).abs() < 1e-9, "{lon}");
        for &(i, j) in &[(650.0, 460.0), (1299.0, 919.0), (1.0, 919.0), (1299.0, 1.0)] {
            let (lat, lon) = grid.ij_to_latlon(i, j);
            let (x, y) = grid.latlon_to_ij(lat, lon);
            assert!((x - i).abs() < 1e-7 && (y - j).abs() < 1e-7, "{i} {j} -> {x} {y}");
        }
    }

    #[test]
    fn the_spacing_is_true_at_the_declared_latitude() {
        // Two cells along +x at the true latitude span 2 dx on the sphere
        // of the declaration (to the map factor's first order).
        let parameters = hrrr_alaska();
        let grid = PolarGrid::from_declaration(&parameters);
        let (x, y) = grid.latlon_to_ij(60.0, -135.0);
        let (lat_a, lon_a) = grid.ij_to_latlon(x - 1.0, y);
        let (lat_b, lon_b) = grid.ij_to_latlon(x + 1.0, y);
        let (pa, pb) = ((lat_a * RAD_PER_DEG, lon_a * RAD_PER_DEG), (lat_b * RAD_PER_DEG, lon_b * RAD_PER_DEG));
        let central = (pa.0.sin() * pb.0.sin() + pa.0.cos() * pb.0.cos() * (pb.1 - pa.1).cos()).acos();
        let metres = central * parameters.earth_radius_m;
        assert!((metres - 6000.0).abs() < 1.0, "{metres}");
    }

    #[test]
    fn the_rotation_is_zero_on_the_orientation_longitude_and_a_unit_angle() {
        let mut parameters = hrrr_alaska();
        // A small grid whose middle column lies on LoV.
        let grid = PolarGrid::from_declaration(&parameters);
        let (x, _y) = grid.latlon_to_ij(60.0, -135.0);
        parameters.nx = 1299;
        let column = (x.round() as usize) - 1;
        let (sina, cosa) = declared_grid_rotation_within(&parameters, [400, 401], [column, column + 1]);
        let (lat, lon) = grid.ij_to_latlon((column + 1) as f64, 401.0);
        assert!(lat > 40.0);
        assert!((sina[0] - (wrap180(-135.0 - lon) * RAD_PER_DEG).sin()).abs() < 1e-12);
        let (sina, cosa2) = declared_grid_rotation_within(&parameters, [0, 3], [0, 3]);
        for (s, c) in sina.iter().zip(&cosa2) {
            assert!((s * s + c * c - 1.0).abs() < 1e-12);
        }
        assert!(cosa[0] > 0.99);
    }
}
