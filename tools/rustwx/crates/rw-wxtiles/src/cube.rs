//! The equiangular cube sphere the tiles live on.
//!
//! Six faces, each a quadtree of 256 x 256 tiles. A point's place on its face is equiangular
//! (`u = 4/pi * atan(s)`), as on the cubed-sphere grids FV3 uses, so a texel's area varies by about 1.3x
//! over the whole Earth and nothing special happens at a pole or at the dateline.
//!
//! The unit vector is the globe shader's own: `x = cos(lat) sin(lon)`, `y = sin(lat)`, `z = cos(lat) cos(lon)`
//! (`shaders.ts`: `lat = asin(P.y)`, `lon = atan(P.x, P.z)`). The browser runs the same arithmetic
//! (`wx/cube.ts`), so both ends pick the same face and texel.

use std::f64::consts::PI;

pub const TILE: usize = 256;
pub const TILE_TEXELS: usize = TILE * TILE;
pub const MAX_LEVEL: u8 = 10;
pub const EARTH_KM: f64 = 6371.229;

/// Each face's normal, right and up axes, seen from outside (right x up = normal).
pub const FACES: [([f64; 3], [f64; 3], [f64; 3]); 6] = [
    ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
    ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
    ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
];

#[inline]
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn vec_of(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let (la, lo) = (lat_deg.to_radians(), lon_deg.to_radians());
    [la.cos() * lo.sin(), la.sin(), la.cos() * lo.cos()]
}

#[inline]
pub fn lat_lon_of(p: [f64; 3]) -> (f64, f64) {
    (p[1].clamp(-1.0, 1.0).asin().to_degrees(), p[0].atan2(p[2]).to_degrees())
}

/// The face a unit vector falls on: the axis of its largest component (ties go to x, then y).
#[inline]
pub fn face_of(p: [f64; 3]) -> usize {
    let (ax, ay, az) = (p[0].abs(), p[1].abs(), p[2].abs());
    if ax >= ay && ax >= az {
        if p[0] >= 0.0 { 0 } else { 1 }
    } else if ay >= az {
        if p[1] >= 0.0 { 2 } else { 3 }
    } else if p[2] >= 0.0 {
        4
    } else {
        5
    }
}

/// Equiangular coordinates of `p` on face `f`, each in [-1, 1].
#[inline]
pub fn face_uv(f: usize, p: [f64; 3]) -> (f64, f64) {
    let (n, r, u) = FACES[f];
    let d = dot(p, n);
    let s = dot(p, r) / d;
    let t = dot(p, u) / d;
    (s.atan() * 4.0 / PI, t.atan() * 4.0 / PI)
}

/// The unit vector at equiangular (us, ut) on face `f`.
#[inline]
pub fn vec_at(f: usize, us: f64, ut: f64) -> [f64; 3] {
    let (n, r, u) = FACES[f];
    let s = (us * PI / 4.0).tan();
    let t = (ut * PI / 4.0).tan();
    let v = [n[0] + s * r[0] + t * u[0], n[1] + s * r[1] + t * u[1], n[2] + s * r[2] + t * u[2]];
    let l = dot(v, v).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

/// Texels along one face edge at `level`.
#[inline]
pub fn face_texels(level: u8) -> usize {
    TILE << level
}

/// Nominal ground size of a texel at `level`, km (the face centre's; the corners' are about 1.3x smaller).
pub fn texel_km(level: u8) -> f64 {
    (PI / 2.0) / face_texels(level) as f64 * EARTH_KM
}

/// The global texel (column, row) of `p` on face `f` at `level`; row 0 is the face's top (its up side).
#[inline]
pub fn texel_of(f: usize, p: [f64; 3], level: u8) -> (usize, usize) {
    let n = face_texels(level) as f64;
    let (us, ut) = face_uv(f, p);
    let gx = (((us + 1.0) * 0.5) * n).floor().clamp(0.0, n - 1.0) as usize;
    let gy = (((1.0 - ut) * 0.5) * n).floor().clamp(0.0, n - 1.0) as usize;
    (gx, gy)
}

/// The unit vector at the centre of global texel (gx, gy) on face `f` at `level`.
#[inline]
pub fn texel_centre(f: usize, gx: usize, gy: usize, level: u8) -> [f64; 3] {
    let n = face_texels(level) as f64;
    let us = (gx as f64 + 0.5) / n * 2.0 - 1.0;
    let ut = 1.0 - (gy as f64 + 0.5) / n * 2.0;
    vec_at(f, us, ut)
}

/// One tile's address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileId {
    pub level: u8,
    pub face: u8,
    pub x: u16,
    pub y: u16,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_every_face() {
        for &(lat, lon) in &[(0.0, 0.0), (45.0, 90.0), (-60.0, -170.0), (89.9, 10.0), (-89.9, 179.9), (37.8, -122.3)] {
            let p = vec_of(lat, lon);
            let f = face_of(p);
            let (us, ut) = face_uv(f, p);
            assert!(us.abs() <= 1.0 + 1e-9 && ut.abs() <= 1.0 + 1e-9);
            let q = vec_at(f, us, ut);
            assert!((dot(p, q) - 1.0).abs() < 1e-12, "{lat} {lon}");
        }
        assert!((texel_km(0) - 39.09).abs() < 0.1);
    }
}
