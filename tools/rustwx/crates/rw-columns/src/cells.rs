//! The cell file (`cells.wcc`, WCC1 versions 1 to 3) read for what columns need: each position's mesh cell id, its
//! centre and its radius. The decode is the cell file's own (`rw_mpas::keep::cells` writes it, `hexcore.mesh_centres`
//! `read_centres` reads it): a cube face, a tile, two 16-bit coordinates in the tile, and a 14-bit radius.

use crate::{fail, Result};

/// Earth radius the cell file and the site use, km.
pub const EARTH_KM: f64 = 6371.229;

/// The cube's faces as (normal, right, up) in the globe's axes (x toward 90 E, y north, z toward 0 E).
const FACES: [[[f64; 3]; 3]; 6] = [
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
];

fn face_km() -> f64 {
    std::f64::consts::PI / 2.0 * EARTH_KM
}

/// The cells of a cell file, in its order.
#[derive(Debug, Clone)]
pub struct Cells {
    pub version: u32,
    /// Mesh cell ids (1-based, the mesh's `indexToCellID`).
    pub ids: Vec<u32>,
    /// Unit vectors.
    pub xyz: Vec<[f64; 3]>,
    pub radius_km: Vec<f32>,
}

impl Cells {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Latitude and longitude, degrees, of a position (`lat = asin y`, `lon = atan2(x, z)`).
    pub fn lat_lon(&self, pos: usize) -> (f64, f64) {
        lat_lon(self.xyz[pos])
    }
}

pub fn lat_lon(p: [f64; 3]) -> (f64, f64) {
    (p[1].clamp(-1.0, 1.0).asin().to_degrees(), p[0].atan2(p[2]).to_degrees())
}

/// The unit vector of a latitude and longitude, degrees.
pub fn unit(lat: f64, lon: f64) -> [f64; 3] {
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    [la.cos() * lo.sin(), la.sin(), la.cos() * lo.cos()]
}

fn uv_vector(face: usize, u: f64, v: f64) -> [f64; 3] {
    let s = ((u * 2.0 - 1.0) * std::f64::consts::FRAC_PI_4).tan();
    let t = ((1.0 - v * 2.0) * std::f64::consts::FRAC_PI_4).tan();
    let [n, r, up] = FACES[face];
    let q = [n[0] + s * r[0] + t * up[0], n[1] + s * r[1] + t * up[1], n[2] + s * r[2] + t * up[2]];
    let m = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
    [q[0] / m, q[1] / m, q[2] / m]
}

/// Read a cell file's positions (ids, centres, radii).
pub fn read(wcc: &[u8]) -> Result<Cells> {
    if wcc.len() < 64 || &wcc[..4] != b"WCC1" {
        return fail("not a cells.wcc file (no WCC1)");
    }
    let u32_at = |o: usize| u32::from_le_bytes(wcc[o..o + 4].try_into().unwrap());
    let u16_at = |o: usize| u16::from_le_bytes(wcc[o..o + 2].try_into().unwrap());
    let version = u32_at(4);
    let n = u32_at(8) as usize;
    let tiles = u32_at(12) as usize;
    if !(1..=3).contains(&version) {
        return fail(format!("cells.wcc version {version} is not one this reader knows"));
    }
    let base = 64 + 20 * tiles;
    if wcc.len() < base + 10 * n {
        return fail(format!("cells.wcc is cut short: {} bytes for {n} cells", wcc.len()));
    }
    let mut cells = Cells { version, ids: vec![0; n], xyz: vec![[0.0; 3]; n], radius_km: vec![0.0; n] };
    for t in 0..tiles {
        let row = 64 + 20 * t;
        let (level, face) = (wcc[row] as u32, wcc[row + 1] as usize);
        let (x, y) = (f64::from(u16_at(row + 2)), f64::from(u16_at(row + 4)));
        let first = u32_at(row + 8) as usize;
        let count = u32_at(row + 12) as usize;
        if first + count > n || face > 5 {
            return fail(format!("cells.wcc tile {t} lies outside the file"));
        }
        let side = f64::from(1u32 << level);
        let at = base + 10 * first;
        for i in 0..count {
            let q = at + 6 * i;
            let (qu, qv, qr) = (f64::from(u16_at(q)), f64::from(u16_at(q + 2)), u16_at(q + 4));
            cells.xyz[first + i] = uv_vector(face, (x + qu / 65535.0) / side, (y + qv / 65535.0) / side);
            let low = if version >= 2 { qr & 16383 } else { qr };
            cells.radius_km[first + i] = (f64::from(low) / 65535.0 * face_km() / side) as f32;
            cells.ids[first + i] = u32_at(at + 6 * count + 4 * i);
        }
    }
    Ok(cells)
}

/// Great-circle distance between two unit vectors, km.
pub fn distance_km(a: [f64; 3], b: [f64; 3]) -> f64 {
    let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let s = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    s.atan2(d) * EARTH_KM
}

/// The point `km` from a latitude and longitude along an initial bearing (degrees clockwise from north).
pub fn destination(lat: f64, lon: f64, bearing_deg: f64, km: f64) -> (f64, f64) {
    let d = km / EARTH_KM;
    let (la, lo, b) = (lat.to_radians(), lon.to_radians(), bearing_deg.to_radians());
    let la2 = (la.sin() * d.cos() + la.cos() * d.sin() * b.cos()).asin();
    let lo2 = lo + (b.sin() * d.sin() * la.cos()).atan2(d.cos() - la.sin() * la2.sin());
    let lon2 = (lo2.to_degrees() + 540.0).rem_euclid(360.0) - 180.0;
    (la2.to_degrees(), lon2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_and_lat_lon_are_inverse() {
        for (lat, lon) in [(40.0, -105.0), (-33.9, 151.2), (89.0, 0.0), (0.0, 179.9)] {
            let (a, b) = lat_lon(unit(lat, lon));
            assert!((a - lat).abs() < 1e-9 && (b - lon).abs() < 1e-9, "{lat} {lon} -> {a} {b}");
        }
    }

    #[test]
    fn destination_goes_the_distance() {
        let (lat, lon) = destination(40.0, -105.0, 90.0, 1500.0);
        let d = distance_km(unit(40.0, -105.0), unit(lat, lon));
        assert!((d - 1500.0).abs() < 1e-6, "{d}");
    }
}
