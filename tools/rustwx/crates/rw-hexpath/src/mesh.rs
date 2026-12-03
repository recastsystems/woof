//! The mesh as the two per-mesh files give it: the cell file `cells.wcc` (version 1 to 3: its header, tile rows and
//! each tile's centres, as `rw-mpas` `keep/cells.rs` writes them and the page's `wx/cells-core.ts` reads them) and the
//! neighbour file `cells.wcn` ([`crate::wcn`]). Positions are places in the cell file's order.
//!
//! Centres are decoded with the page's arithmetic (`pointOf`), in f64: page and writer then hold the same centres,
//! to the cell file's quantisation (a 65,535th of a tile side, about 19 m on the 20 km mesh's 1,250 km tiles), and so
//! agree on every bisector.

use std::collections::HashMap;

pub const HEADER: usize = 64;
pub const ROW: usize = 20;
const MAGIC: u32 = 0x5743_4331; // "WCC1", big-endian
const FACE_KM: f64 = std::f64::consts::FRAC_PI_2 * crate::R_KM;

/// The cube's faces as (normal, right, up) in the globe's axes (x toward 90 E, y north, z toward 0 E): `cube.ts`
/// `FACES` and `keep/cells.rs` `FACES`.
pub const FACES: [[[f64; 3]; 3]; 6] = [
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
];

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
pub fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = norm(a);
    [a[0] / l, a[1] / l, a[2] / l]
}
pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
/// The angle between two unit vectors, accurate at every size.
pub fn angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}
/// The page's vectors: y north, z toward 0 N 0 E, x toward 0 N 90 E.
pub fn v3(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let (a, o) = (lat_deg.to_radians(), lon_deg.to_radians());
    [a.cos() * o.sin(), a.sin(), a.cos() * o.cos()]
}
pub fn lat_lon(p: [f64; 3]) -> (f64, f64) {
    (p[1].clamp(-1.0, 1.0).asin().to_degrees(), p[0].atan2(p[2]).to_degrees())
}

/// The point at face coordinates (u, v) of face `f` (`cells-core.ts` `pointOf`).
pub fn point_of(f: usize, u: f64, v: f64) -> [f64; 3] {
    let [n, r, up] = FACES[f];
    let a = ((2.0 * u - 1.0) * std::f64::consts::FRAC_PI_4).tan();
    let b = ((1.0 - 2.0 * v) * std::f64::consts::FRAC_PI_4).tan();
    unit([n[0] + a * r[0] + b * up[0], n[1] + a * r[1] + b * up[1], n[2] + a * r[2] + b * up[2]])
}

/// The cube face of a point and its coordinates there, u to the right and v down, in 0..1 (`keep/cells.rs` `face_uv`).
pub fn face_uv(p: [f64; 3]) -> (usize, f64, f64) {
    let a = [p[0].abs(), p[1].abs(), p[2].abs()];
    let face = if a[0] >= a[1] && a[0] >= a[2] {
        if p[0] >= 0.0 { 0 } else { 1 }
    } else if a[1] >= a[2] {
        if p[1] >= 0.0 { 2 } else { 3 }
    } else if p[2] >= 0.0 {
        4
    } else {
        5
    };
    let [normal, right, up] = FACES[face];
    let depth = dot(p, normal);
    let us = (dot(p, right) / depth).atan() * 4.0 / std::f64::consts::PI;
    let ut = (dot(p, up) / depth).atan() * 4.0 / std::f64::consts::PI;
    (face, (us + 1.0) * 0.5, (1.0 - ut) * 0.5)
}

/// One row of the cell file's tile table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileRow {
    pub level: u8,
    pub face: u8,
    pub x: u16,
    pub y: u16,
    /// The tile's first cell, a position in file order, and how many cells it lists.
    pub first: u32,
    pub count: u32,
    /// The largest cell radius in the tile, km.
    pub max_km: f32,
}

/// The tiles (indices into the tile table) a call needs and the mesh does not hold yet: fetch them and ask again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Need(pub Vec<u32>);

impl Need {
    pub fn one(t: u32) -> Need {
        Need(vec![t])
    }
}

struct Centres {
    centre: Vec<[f64; 3]>,
    radius_km: Vec<f32>,
    ids: Vec<u32>,
}

struct Neighbours {
    /// Where each cell's list starts in `nbr`, one more than the cells.
    start: Vec<u32>,
    nbr: Vec<u32>,
}

/// A mesh, whole (native) or loaded tile by tile (the page).
pub struct Mesh {
    pub cells: u32,
    pub version: u32,
    pub name: String,
    pub tiles: Vec<TileRow>,
    /// Each tile's centre and the angular radius of everything its cells cover (as `parseIndex` has them).
    tile_centre: Vec<[f64; 3]>,
    tile_reach: Vec<f64>,
    centres: Vec<Option<Centres>>,
    nbs: Vec<Option<Neighbours>>,
    lookup: HashMap<(u8, u8, u16, u16), u32>,
    levels: Vec<u8>,
}

impl Mesh {
    /// How many bytes the header and tile table take, from the first 16 bytes of the file.
    pub fn header_len(first16: &[u8]) -> Result<usize, String> {
        if first16.len() < 16 || u32::from_be_bytes(first16[0..4].try_into().unwrap()) != MAGIC {
            return Err("not a WCC1 cell file".into());
        }
        let n = u32::from_le_bytes(first16[12..16].try_into().unwrap()) as usize;
        Ok(HEADER + ROW * n)
    }

    /// The header and tile table (the first `header_len` bytes, or more).
    pub fn from_header(bytes: &[u8]) -> Result<Mesh, String> {
        let need = Self::header_len(bytes)?;
        if bytes.len() < need {
            return Err("cell file header cut short".into());
        }
        let le = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let version = le(4);
        let cells = le(8);
        let n = le(12) as usize;
        let name = String::from_utf8_lossy(&bytes[16..64]).trim_end_matches('\0').to_string();
        let mut tiles = Vec::with_capacity(n);
        let mut lookup = HashMap::new();
        let mut levels = Vec::new();
        let (mut tile_centre, mut tile_reach) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut next = 0u32;
        for i in 0..n {
            let o = HEADER + ROW * i;
            let t = TileRow {
                level: bytes[o],
                face: bytes[o + 1],
                x: u16::from_le_bytes([bytes[o + 2], bytes[o + 3]]),
                y: u16::from_le_bytes([bytes[o + 4], bytes[o + 5]]),
                first: le(o + 8),
                count: le(o + 12),
                max_km: f32::from_le_bytes(bytes[o + 16..o + 20].try_into().unwrap()),
            };
            if t.face > 5 || t.first != next {
                return Err(format!("cell file tile {i} is out of order or names face {}", t.face));
            }
            next = t.first + t.count;
            let s = (1u32 << t.level) as f64;
            let c = point_of(t.face as usize, (t.x as f64 + 0.5) / s, (t.y as f64 + 0.5) / s);
            let mut half = 0.0f64;
            for (cu, cv) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                half = half.max(angle(c, point_of(t.face as usize, (t.x as f64 + cu) / s, (t.y as f64 + cv) / s)));
            }
            tile_centre.push(c);
            tile_reach.push(half + 1.35 * t.max_km as f64 / crate::R_KM);
            lookup.insert((t.level, t.face, t.x, t.y), i as u32);
            if !levels.contains(&t.level) {
                levels.push(t.level);
            }
            tiles.push(t);
        }
        if next != cells {
            return Err(format!("cell file tiles list {next} cells, its header {cells}"));
        }
        levels.sort_unstable();
        Ok(Mesh {
            cells,
            version,
            name,
            centres: (0..n).map(|_| None).collect(),
            nbs: (0..n).map(|_| None).collect(),
            tiles,
            tile_centre,
            tile_reach,
            lookup,
            levels,
        })
    }

    /// Where a tile's cells are in the cell file: [start, end) bytes.
    pub fn tile_cell_bytes(&self, t: u32) -> (usize, usize) {
        let row = self.tiles[t as usize];
        let at = HEADER + ROW * self.tiles.len() + 10 * row.first as usize;
        (at, at + 10 * row.count as usize)
    }

    /// A tile's cells from its bytes (`tile_cell_bytes`): centres decoded as `decodeTile` does, in f64.
    pub fn load_centres(&mut self, t: u32, bytes: &[u8]) -> Result<(), String> {
        let row = *self.tiles.get(t as usize).ok_or("no such tile")?;
        let n = row.count as usize;
        if bytes.len() < 10 * n {
            return Err(format!("tile {t}: {} bytes for {n} cells", bytes.len()));
        }
        let s = (1u32 << row.level) as f64;
        let tile_km = FACE_KM / s;
        let mut c = Centres { centre: Vec::with_capacity(n), radius_km: Vec::with_capacity(n), ids: Vec::with_capacity(n) };
        for i in 0..n {
            let qu = u16::from_le_bytes([bytes[6 * i], bytes[6 * i + 1]]) as f64;
            let qv = u16::from_le_bytes([bytes[6 * i + 2], bytes[6 * i + 3]]) as f64;
            let mut qr = u16::from_le_bytes([bytes[6 * i + 4], bytes[6 * i + 5]]);
            if self.version >= 2 {
                qr &= 0x3fff;
            }
            c.centre.push(point_of(row.face as usize, (row.x as f64 + qu / 65535.0) / s, (row.y as f64 + qv / 65535.0) / s));
            c.radius_km.push(((qr as f64 / 65535.0) * tile_km) as f32);
            let o = 6 * n + 4 * i;
            c.ids.push(u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()));
        }
        self.centres[t as usize] = Some(c);
        Ok(())
    }

    /// A tile's neighbour lists from its inflated `cells.wcn` block ([`crate::wcn::decode_block`]).
    pub fn load_neighbours(&mut self, t: u32, inflated: &[u8]) -> Result<(), String> {
        let row = *self.tiles.get(t as usize).ok_or("no such tile")?;
        let lists = crate::wcn::decode_block(inflated, row.first, row.count)?;
        let mut start = Vec::with_capacity(row.count as usize + 1);
        let mut nbr = Vec::new();
        start.push(0);
        for l in lists {
            if l.iter().any(|&n| n >= self.cells) {
                return Err(format!("tile {t}: a neighbour past the mesh's {} cells", self.cells));
            }
            nbr.extend_from_slice(&l);
            start.push(nbr.len() as u32);
        }
        self.nbs[t as usize] = Some(Neighbours { start, nbr });
        Ok(())
    }

    pub fn has_centres(&self, t: u32) -> bool {
        self.centres[t as usize].is_some()
    }
    pub fn has_neighbours(&self, t: u32) -> bool {
        self.nbs[t as usize].is_some()
    }

    /// The tile a position is in.
    pub fn tile_of(&self, pos: u32) -> u32 {
        // Tiles are in file order, so the last tile starting at or before `pos`.
        (self.tiles.partition_point(|t| t.first <= pos) - 1) as u32
    }

    pub fn centre(&self, pos: u32) -> Result<[f64; 3], Need> {
        let t = self.tile_of(pos);
        match &self.centres[t as usize] {
            Some(c) => Ok(c.centre[(pos - self.tiles[t as usize].first) as usize]),
            None => Err(Need::one(t)),
        }
    }
    /// The cell's radius (centre to its farthest corner), km, as the cell file stores it.
    pub fn radius_km(&self, pos: u32) -> Result<f32, Need> {
        let t = self.tile_of(pos);
        match &self.centres[t as usize] {
            Some(c) => Ok(c.radius_km[(pos - self.tiles[t as usize].first) as usize]),
            None => Err(Need::one(t)),
        }
    }
    /// The cell's id in the mesh (1-based, `indexToCellID`).
    pub fn id(&self, pos: u32) -> Result<u32, Need> {
        let t = self.tile_of(pos);
        match &self.centres[t as usize] {
            Some(c) => Ok(c.ids[(pos - self.tiles[t as usize].first) as usize]),
            None => Err(Need::one(t)),
        }
    }
    pub fn neighbours(&self, pos: u32) -> Result<&[u32], Need> {
        let t = self.tile_of(pos);
        match &self.nbs[t as usize] {
            Some(nb) => {
                let i = (pos - self.tiles[t as usize].first) as usize;
                Ok(&nb.nbr[nb.start[i] as usize..nb.start[i + 1] as usize])
            }
            None => Err(Need::one(t)),
        }
    }

    /// The tile whose face square holds a point, at the cell file's levels (the coarsest first), if any.
    pub fn tile_at(&self, p: [f64; 3]) -> Option<u32> {
        let (f, u, v) = face_uv(p);
        for &l in &self.levels {
            let s = (1u32 << l) as f64;
            let x = ((u * s).floor().min(s - 1.0).max(0.0)) as u16;
            let y = ((v * s).floor().min(s - 1.0).max(0.0)) as u16;
            if let Some(&t) = self.lookup.get(&(l, f as u8, x, y)) {
                return Some(t);
            }
        }
        None
    }

    /// The cell holding a point: its nearest centre. Begins in the tile whose square holds the point, then steps to
    /// any closer neighbour until none is closer (on a Delaunay mesh that ends at the nearest centre).
    pub fn locate(&self, p: [f64; 3]) -> Result<u32, Need> {
        let t = match self.tile_at(p) {
            Some(t) => t,
            None => {
                // No tile at this square (a refined mesh's gap): the tile whose centre is nearest.
                let mut best = (f64::INFINITY, 0u32);
                for (i, c) in self.tile_centre.iter().enumerate() {
                    let a = angle(*c, p);
                    if a < best.0 {
                        best = (a, i as u32);
                    }
                }
                best.1
            }
        };
        let c = self.centres[t as usize].as_ref().ok_or(Need::one(t))?;
        let first = self.tiles[t as usize].first;
        let mut best = (f64::NEG_INFINITY, first);
        for (i, x) in c.centre.iter().enumerate() {
            let d = dot(*x, p);
            if d > best.0 {
                best = (d, first + i as u32);
            }
        }
        self.descend(best.1, p)
    }

    /// From `start`, step to the closest neighbour while it is closer to `p` than the cell itself.
    pub fn descend(&self, start: u32, p: [f64; 3]) -> Result<u32, Need> {
        let mut c = start;
        let mut dc = dot(self.centre(c)?, p);
        for _ in 0..100_000 {
            let mut next = None;
            let mut need = Vec::new();
            for &n in self.neighbours(c)? {
                match self.centre(n) {
                    Ok(x) => {
                        let d = dot(x, p);
                        if d > dc {
                            dc = d;
                            next = Some(n);
                        }
                    }
                    Err(Need(t)) => need.extend(t),
                }
            }
            if !need.is_empty() {
                need.sort_unstable();
                need.dedup();
                return Err(Need(need));
            }
            match next {
                Some(n) => c = n,
                None => return Ok(c),
            }
        }
        Ok(c)
    }

    /// The tiles a path's walk will reach, for fetching them in one go: those within `margin_km` of the path (and of
    /// a cell's neighbours across it). Sampled along each leg finely enough that no tile is passed between samples.
    pub fn tiles_along(&self, points: &[[f64; 3]], margin_km: f64) -> Vec<u32> {
        let mut out = Vec::new();
        let margin = margin_km / crate::R_KM;
        let step = self.tile_reach.iter().copied().fold(f64::INFINITY, f64::min).max(1e-4) * 0.5;
        for w in points.windows(2) {
            let (a, b) = (unit(w[0]), unit(w[1]));
            let th = angle(a, b);
            let k = (th / step).ceil().max(1.0) as usize;
            let t = crate::walk::tangent(a, b);
            for i in 0..=k {
                let s = th * i as f64 / k as f64;
                let p = [a[0] * s.cos() + t[0] * s.sin(), a[1] * s.cos() + t[1] * s.sin(), a[2] * s.cos() + t[2] * s.sin()];
                for (j, c) in self.tile_centre.iter().enumerate() {
                    if angle(*c, p) <= self.tile_reach[j] + margin {
                        out.push(j as u32);
                    }
                }
            }
        }
        if points.len() == 1 {
            let p = unit(points[0]);
            for (j, c) in self.tile_centre.iter().enumerate() {
                if angle(*c, p) <= self.tile_reach[j] + margin {
                    out.push(j as u32);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}
