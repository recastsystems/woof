//! Lambert conformal geometry for the product grid and the member grids.
//!
//! Spherical earth (GRIB2 shape 6, R = 6,371,229 m, as NCEP grid 227 and the
//! HRRR/RRFS CONUS grids are written).  Scan mode 0x40: i east, j north,
//! first point at the south-west corner.

use rayon::prelude::*;

pub const EARTH_RADIUS: f64 = 6_371_229.0;
/// GRIB2 shape 0 (spherical, R = 6,367,470 m).
pub const EARTH_RADIUS_SHAPE0: f64 = 6_367_470.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lambert {
    pub nx: usize,
    pub ny: usize,
    pub lat1: f64,
    pub lon1: f64,
    pub lov: f64,
    pub latin1: f64,
    pub latin2: f64,
    pub dx: f64,
    pub dy: f64,
    /// Sphere radius (m) the grid is defined on (GRIB2 earth shape).
    pub radius: f64,
}

/// NCEP grid 227 (the HREF CONUS 5 km product grid), as decoded from the
/// archived HREF files' section 3.
pub const NCEP227: Lambert = Lambert {
    nx: 1473,
    ny: 1025,
    lat1: 12.19,
    lon1: 226.541,
    lov: 265.0,
    latin1: 25.0,
    latin2: 25.0,
    dx: 5079.0,
    dy: 5079.0,
    radius: EARTH_RADIUS,
};

/// NCEP grid 212 (the SREF 40 km CONUS product grid), as decoded from the
/// archived SREF pgrb212 files' section 3.
pub const NCEP212: Lambert = Lambert {
    nx: 185,
    ny: 129,
    lat1: 12.19,
    lon1: 226.541,
    lov: 265.0,
    latin1: 25.0,
    latin2: 25.0,
    dx: 40635.0,
    dy: 40635.0,
    radius: EARTH_RADIUS,
};

/// Product grid by NCEP grid number.
pub fn by_name(name: &str) -> Option<Lambert> {
    match name {
        "227" => Some(NCEP227),
        "212" => Some(NCEP212),
        _ => None,
    }
}

fn wrap180(d: f64) -> f64 {
    let mut x = d % 360.0;
    if x > 180.0 {
        x -= 360.0;
    }
    if x < -180.0 {
        x += 360.0;
    }
    x
}

impl Lambert {
    pub fn n(&self) -> usize {
        self.nx * self.ny
    }

    fn cone(&self) -> f64 {
        let (p1, p2) = (self.latin1.to_radians(), self.latin2.to_radians());
        if (self.latin1 - self.latin2).abs() < 1e-9 {
            p1.sin()
        } else {
            (p1.cos() / p2.cos()).ln()
                / ((std::f64::consts::FRAC_PI_4 + p2 / 2.0).tan() / (std::f64::consts::FRAC_PI_4 + p1 / 2.0).tan()).ln()
        }
    }

    fn big_f(&self, n: f64) -> f64 {
        let p1 = self.latin1.to_radians();
        p1.cos() * (std::f64::consts::FRAC_PI_4 + p1 / 2.0).tan().powf(n) / n
    }

    /// Projected (x, y) in metres, pole at the origin, y toward the pole.
    pub fn forward(&self, lat: f64, lon: f64) -> (f64, f64) {
        let n = self.cone();
        let f = self.big_f(n);
        let rho = self.radius * f / (std::f64::consts::FRAC_PI_4 + lat.to_radians() / 2.0).tan().powf(n);
        let theta = n * wrap180(lon - self.lov).to_radians();
        (rho * theta.sin(), -rho * theta.cos())
    }

    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let n = self.cone();
        let f = self.big_f(n);
        let rho = n.signum() * (x * x + y * y).sqrt();
        let theta = x.atan2(-y);
        let lon = self.lov + (theta / n).to_degrees();
        let lat = 2.0 * (self.radius * f / rho).powf(1.0 / n).atan() - std::f64::consts::FRAC_PI_2;
        (lat.to_degrees(), lon)
    }

    /// Fractional grid index of a point.
    pub fn index_of(&self, lat: f64, lon: f64) -> (f64, f64) {
        let (x1, y1) = self.forward(self.lat1, self.lon1);
        let (x, y) = self.forward(lat, lon);
        ((x - x1) / self.dx, (y - y1) / self.dy)
    }

    /// Latitude and longitude of every point (j-major, i fastest).
    pub fn latlon(&self) -> (Vec<f64>, Vec<f64>) {
        let (x1, y1) = self.forward(self.lat1, self.lon1);
        let pts: Vec<(f64, f64)> = (0..self.n())
            .into_par_iter()
            .map(|p| {
                let (i, j) = ((p % self.nx) as f64, (p / self.nx) as f64);
                self.inverse(x1 + i * self.dx, y1 + j * self.dy)
            })
            .collect();
        pts.into_iter().unzip()
    }

    /// Rotation angle (radians) from grid-relative to earth-relative winds.
    pub fn angle(&self, lon: f64) -> f64 {
        self.cone() * wrap180(lon - self.lov).to_radians()
    }
}

/// A source grid mapped onto the product grid: fractional source indices
/// of every product point, and the wind-rotation terms.
pub struct RegridPlan {
    pub fi: Vec<f32>,
    pub fj: Vec<f32>,
    pub cos_src: Vec<f32>,
    pub sin_src: Vec<f32>,
    pub cos_dst: Vec<f32>,
    pub sin_dst: Vec<f32>,
}

pub fn plan(src: &Lambert, dst: &Lambert, lat: &[f64], lon: &[f64]) -> RegridPlan {
    let rows: Vec<(f32, f32, f32, f32, f32, f32)> = lat
        .par_iter()
        .zip(lon.par_iter())
        .map(|(&la, &lo)| {
            let (i, j) = src.index_of(la, lo);
            let (a, b) = (src.angle(lo), dst.angle(lo));
            (i as f32, j as f32, a.cos() as f32, a.sin() as f32, b.cos() as f32, b.sin() as f32)
        })
        .collect();
    let mut p = RegridPlan {
        fi: Vec::with_capacity(rows.len()),
        fj: Vec::with_capacity(rows.len()),
        cos_src: Vec::with_capacity(rows.len()),
        sin_src: Vec::with_capacity(rows.len()),
        cos_dst: Vec::with_capacity(rows.len()),
        sin_dst: Vec::with_capacity(rows.len()),
    };
    for r in rows {
        p.fi.push(r.0);
        p.fj.push(r.1);
        p.cos_src.push(r.2);
        p.sin_src.push(r.3);
        p.cos_dst.push(r.4);
        p.sin_dst.push(r.5);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_corner() {
        let g = NCEP227;
        let (la, lo) = g.latlon();
        assert!((la[0] - 12.19).abs() < 1e-6, "{}", la[0]);
        assert!((lo[0] - 226.541).abs() < 1e-6, "{}", lo[0]);
        let p = g.n() / 2 + 17;
        let (i, j) = g.index_of(la[p], lo[p]);
        assert!((i - (p % g.nx) as f64).abs() < 1e-6);
        assert!((j - (p / g.nx) as f64).abs() < 1e-6);
    }
}
