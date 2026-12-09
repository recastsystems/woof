//! WPS Mercator projection math, for a DECLARED source grid (GRIB2 Grid
//! Definition Template 3.10: the RRFS Hawaii and Puerto Rico 2.5 km grids).
//!
//! Transcribed from `gpuwm.static.projection.MercatorGrid`, itself a
//! transcription of WPS `module_llxy.F` (`set_merc` :1307, `llij_merc`
//! :1334, `ijll_merc` :1358).  As for the polar family, only what the decode
//! path needs is here: the grid a declaration implies and its
//! `(SINALPHA, COSALPHA)` field.  A Mercator grid is declared with the
//! Lambert parameter set: `latin1` (= `latin2`) is GRIB2's LaD, the latitude
//! where `dx_m` (Di) and `dy_m` (Dj) are true, and `lov` is GRIB2 3.10's
//! orientation of the grid (octets 61-64, the angle between the i direction
//! and the equator), which a declared Mercator grid states as 0.  The grid's
//! columns then lie along meridians, so grid-relative wind components ARE
//! earth-relative: the rotation is identically zero, as `get_rotang` says.

use crate::lambert::{wrap180, wrap180_declared, EARTH_RADIUS_M};

const RAD_PER_DEG: f64 = std::f64::consts::PI / 180.0;
const DEG_PER_RAD: f64 = 180.0 / std::f64::consts::PI;

/// How far the declared grid's own last point may sit from the last point
/// Section 3 publishes (La2/Lo2), in degrees.  La2/Lo2 are derived numbers
/// the producer computes and rounds; the first point, spacing and true
/// latitude are what define the grid.  A thousandth of a degree is about
/// 0.04 of a 2.5 km cell, so a grid that differs by a whole row or column, a
/// different true latitude or a different spacing is still refused.
pub const LAST_POINT_TOLERANCE_DEG: f64 = 1e-3;

/// One Mercator grid, set up from its known point.
#[derive(Debug, Clone)]
pub struct MercatorGrid {
    pub truelat1: f64,
    pub ref_lon: f64,
    dlon: f64,
    rsw: f64,
    known_x: f64,
    known_y: f64,
}

impl MercatorGrid {
    /// `ProjectedGrid.__init__` + `MercatorGrid._setup` (`set_merc`).
    pub fn new(ref_lat: f64, ref_lon: f64, truelat1: f64, dx: f64, known_x: f64, known_y: f64) -> Self {
        let clain = (RAD_PER_DEG * truelat1).cos();
        let dlon = dx / (EARTH_RADIUS_M * clain);
        let rsw = if ref_lat != 0.0 {
            (0.5 * ((ref_lat + 90.0) * RAD_PER_DEG)).tan().ln() / dlon
        } else {
            0.0
        };
        Self { truelat1, ref_lon, dlon, rsw, known_x, known_y }
    }

    /// The grid a DECLARED Mercator source implies, its first point at
    /// (1, 1); the declared spacing is scaled by `R_WPS / earth_radius_m`,
    /// as for a declared Lambert or polar source.  That scaling leaves the
    /// longitude increment `dlon` and every latitude exactly the GRIB
    /// sphere's: Mercator geometry is angular.
    pub fn from_declaration(parameters: &crate::model::LambertParameters) -> Self {
        let scale = EARTH_RADIUS_M / parameters.earth_radius_m;
        Self::new(
            parameters.lat1,
            wrap180_declared(parameters.lon1),
            parameters.latin1,
            parameters.dx_m * scale,
            1.0,
            1.0,
        )
    }

    /// `llij_merc`: one-based grid coordinates of a geographic point.
    pub fn latlon_to_ij(&self, latitude: f64, longitude: f64) -> (f64, f64) {
        let deltalon = wrap180(longitude - self.ref_lon);
        let i = self.known_x + deltalon / (self.dlon * DEG_PER_RAD);
        let j = self.known_y + (0.5 * ((latitude + 90.0) * RAD_PER_DEG)).tan().ln() / self.dlon - self.rsw;
        (i, j)
    }

    /// `ijll_merc` at one grid coordinate.
    pub fn ij_to_latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let latitude = 2.0 * (self.dlon * (self.rsw + y - self.known_y)).exp().atan() * DEG_PER_RAD - 90.0;
        let longitude = (x - self.known_x) * self.dlon * DEG_PER_RAD + self.ref_lon;
        (latitude, wrap180(longitude))
    }
}

/// Source-grid `(SINALPHA, COSALPHA)` over rows `rows` and columns
/// `columns` of a declared Mercator grid, row major in (y, x): the grid's +y
/// is local north everywhere (`get_rotang`'s PROJ_MERC branch), so the
/// angle is zero and the turn is the identity, bit for bit
/// (`u cos 0 - v sin 0 = u`).
pub fn declared_grid_rotation_within(
    _parameters: &crate::model::LambertParameters,
    rows: [usize; 2],
    columns: [usize; 2],
) -> (Vec<f64>, Vec<f64>) {
    let cells = rows[1].saturating_sub(rows[0]) * columns[1].saturating_sub(columns[0]);
    (vec![0.0; cells], vec![1.0; cells])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RRFS Hawaii's own 2.5 km grid, from Section 3 of a real record
    /// (rrfs.t00z.prslev.2p5km.f000.hi.grib2, 2026-12-07 00Z): GDT 3.10,
    /// 321 x 225, LaD 20N, first point 18.072699N 198.474999E, last point
    /// 23.087799N 206.130990E, orientation 0, Di = Dj = 2500 m, shape 6.
    pub(crate) fn rrfs_hawaii() -> crate::model::LambertParameters {
        crate::model::LambertParameters {
            latin1: 20.0,
            latin2: 20.0,
            lov: 0.0,
            lat1: 18.072699,
            lon1: 198.474999,
            dx_m: 2500.0,
            dy_m: 2500.0,
            nx: 321,
            ny: 225,
            earth_radius_m: 6_371_229.0,
            shape_of_earth: 6,
        }
    }

    /// RRFS Puerto Rico's 2.5 km grid, read from Section 3 of a real record
    /// (rrfs.t00z.prslev.2p5km.f000.pr.grib2, 2026-12-07 00Z): GDT 3.10,
    /// 544 x 310, LaD 20N, first point 15.0N 284.5E, last point 22.005N
    /// 297.491E, orientation 0, Di = Dj = 2500 m, shape 6.
    pub(crate) fn rrfs_puerto_rico() -> crate::model::LambertParameters {
        crate::model::LambertParameters {
            latin1: 20.0,
            latin2: 20.0,
            lov: 0.0,
            lat1: 15.0,
            lon1: 284.5,
            dx_m: 2500.0,
            dy_m: 2500.0,
            nx: 544,
            ny: 310,
            earth_radius_m: 6_371_229.0,
            shape_of_earth: 6,
        }
    }

    #[test]
    fn the_first_point_is_one_one_and_the_inverse_returns_it() {
        for parameters in [rrfs_hawaii(), rrfs_puerto_rico()] {
            let grid = MercatorGrid::from_declaration(&parameters);
            let (x, y) = grid.latlon_to_ij(parameters.lat1, wrap180_declared(parameters.lon1));
            assert!((x - 1.0).abs() < 1e-9 && (y - 1.0).abs() < 1e-9, "{x} {y}");
            let (lat, lon) = grid.ij_to_latlon(1.0, 1.0);
            assert!((lat - parameters.lat1).abs() < 1e-9, "{lat}");
            assert!((lon - wrap180_declared(parameters.lon1)).abs() < 1e-9, "{lon}");
            let (nx, ny) = (parameters.nx as f64, parameters.ny as f64);
            for &(i, j) in &[(nx / 2.0, ny / 2.0), (nx, ny), (1.0, ny), (nx, 1.0)] {
                let (lat, lon) = grid.ij_to_latlon(i, j);
                let (x, y) = grid.latlon_to_ij(lat, lon);
                assert!((x - i).abs() < 1e-8 && (y - j).abs() < 1e-8, "{i} {j} -> {x} {y}");
            }
        }
    }

    #[test]
    fn the_last_point_is_the_one_ncep_publishes() {
        // Section 3 states the last grid point too (La2/Lo2): the declared
        // first point, spacing and true latitude must land on it.
        for (parameters, lat2, lon2) in [
            (rrfs_hawaii(), 23.087799, 206.130990),
            (rrfs_puerto_rico(), 22.005, 297.491),
        ] {
            let grid = MercatorGrid::from_declaration(&parameters);
            let (lat, lon) = grid.ij_to_latlon(parameters.nx as f64, parameters.ny as f64);
            assert!((lat - lat2).abs() < LAST_POINT_TOLERANCE_DEG, "lat {lat} vs {lat2}");
            assert!((lon - wrap180_declared(lon2)).abs() < LAST_POINT_TOLERANCE_DEG, "lon {lon} vs {lon2}");
        }
    }

    #[test]
    fn the_spacing_is_true_at_the_declared_latitude() {
        let parameters = rrfs_puerto_rico();
        let grid = MercatorGrid::from_declaration(&parameters);
        let (x, y) = grid.latlon_to_ij(20.0, -70.0);
        let (lat_a, lon_a) = grid.ij_to_latlon(x - 1.0, y);
        let (lat_b, lon_b) = grid.ij_to_latlon(x + 1.0, y);
        let (pa, pb) = ((lat_a * RAD_PER_DEG, lon_a * RAD_PER_DEG), (lat_b * RAD_PER_DEG, lon_b * RAD_PER_DEG));
        let central = (pa.0.sin() * pb.0.sin() + pa.0.cos() * pb.0.cos() * (pb.1 - pa.1).cos()).acos();
        let metres = central * parameters.earth_radius_m;
        assert!((metres - 5000.0).abs() < 1.0, "{metres}");
        // Along j the same: Mercator is conformal.
        let (lat_c, lon_c) = grid.ij_to_latlon(x, y - 1.0);
        let (lat_d, lon_d) = grid.ij_to_latlon(x, y + 1.0);
        assert!((lon_c - lon_d).abs() < 1e-12);
        let metres = (lat_d - lat_c) * RAD_PER_DEG * parameters.earth_radius_m;
        assert!((metres - 5000.0).abs() < 1.0, "{metres}");
    }

    #[test]
    fn the_rotation_is_the_identity() {
        let (sina, cosa) = declared_grid_rotation_within(&rrfs_hawaii(), [3, 6], [10, 14]);
        assert_eq!(sina.len(), 12);
        assert!(sina.iter().all(|value| *value == 0.0));
        assert!(cosa.iter().all(|value| *value == 1.0));
    }
}
