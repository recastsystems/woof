//! Where each cube texel takes its value from on one structured grid: the nearest grid point, by chord
//! distance through `rw-mpas`'s own spherical k-d tree (the PNG lane's nearest-cell method), and how many rows
//! that point lies inside the grid's edge (for blending a nest into its parent).
//!
//! A map is the same for every product and hour on a grid, so it is built once per grid and kept on disk.
//!
//! Each texel also keeps where it falls between grid points (its fractional row and column), because the PNG lane
//! samples a grid bilinearly (`RasterSampleMode::Linear`, the default): the tiles sample it the same way, and
//! nearest only where the request asks for nearest (categories).
//!
//! A grid that holds a hex mesh's cells (each point its nearest cell's own value: a kept store written with
//! `rw_mpas_convert --remap cells`) can be drawn cell for cell instead (`TexelMap::build_cells`): wherever a cell is
//! larger than a texel, the texel takes the value of the grid point its own mesh cell owns, read as it is. Every
//! texel of a cell then holds that cell's value, so the tiles change value only at cell edges, at any depth, however
//! coarse the grid is beside the texel.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use rw_mpas::weights::KdTree;

use crate::cube::{EARTH_KM, TILE, TILE_TEXELS, TileId, face_of, face_texels, texel_centre, texel_km, texel_of, vec_of};

pub const NONE: u32 = u32::MAX;

pub struct TileMap {
    pub id: TileId,
    /// Grid index of each texel's nearest point, `NONE` off the grid.
    pub idx: Vec<u32>,
    /// Grid index of the lower corner of the four points around the texel, and the texel's place between them
    /// (0..255 along the column, then along the row).
    pub corner: Vec<u32>,
    pub fx: Vec<u8>,
    pub fy: Vec<u8>,
    /// Rows inside the grid's edge, capped at 255.
    pub edge: Vec<u8>,
    /// 1 where the texel is read at its mesh cell's own grid point, as it is (a cells map); empty when no texel is.
    pub near: Vec<u8>,
}

pub struct TexelMap {
    pub tiles: Vec<TileMap>,
    pub spacing_km: f64,
    pub nx: usize,
    pub ny: usize,
    /// Built from a mesh's cells (`build_cells`).
    pub cells: bool,
}

/// A hex mesh's cells, as a kept store holds them (`mesh-cells.bin`, written by gpuwm-hex): the centres, their
/// spacing, and the spherical k-d tree the converter finds a point's nearest cell with (`rw-mpas` weights.rs), so a
/// texel falls in the cell the converter put the grid point in.
pub struct MeshCells {
    pub spacing_km: Vec<f32>,
    /// Each cell's centre, as a unit vector (the points the tree was built from).
    pub centre: Vec<[f64; 3]>,
    pub tree: KdTree,
    pub n: usize,
    /// Changes whenever the cells do (it names the texel maps built from them).
    pub key: String,
}

/// `mesh-cells.bin`: `RWCELLS1`, the cell count (u64), every centre's latitude then every longitude (f64 degrees),
/// then every cell's spacing (f32 km, the centre-to-centre distance of a hexagon of the cell's area); little endian.
pub const MESH_CELLS_MAGIC: &[u8; 8] = b"RWCELLS1";

impl MeshCells {
    pub fn new(lat_deg: &[f64], lon_deg: &[f64], spacing_km: Vec<f32>) -> MeshCells {
        let n = lat_deg.len();
        let pts: Vec<[f64; 3]> = lat_deg.iter().zip(lon_deg).map(|(&a, &o)| vec_of(a, o)).collect();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |x: u64| {
            h ^= x;
            h = h.wrapping_mul(0x1000_0000_01b3);
        };
        eat(n as u64);
        for k in (0..n).step_by((n / 64).max(1)) {
            eat(lat_deg[k].to_bits());
            eat(lon_deg[k].to_bits());
        }
        MeshCells { spacing_km, centre: pts.clone(), tree: KdTree::build(pts), n, key: format!("{n}-{h:016x}") }
    }

    pub fn load(path: &Path) -> std::io::Result<MeshCells> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        let bad = |why: &str| std::io::Error::other(format!("{}: {why}", path.display()));
        if bytes.len() < 16 || &bytes[0..8] != MESH_CELLS_MAGIC {
            return Err(bad("not a mesh-cells file (RWCELLS1)"));
        }
        let n = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        if bytes.len() != 16 + n * 20 {
            return Err(bad(&format!("{} bytes, not the {} of {n} cells", bytes.len(), 16 + n * 20)));
        }
        let f64s = |o: usize| -> Vec<f64> { bytes[o..o + 8 * n].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect() };
        let lat = f64s(16);
        let lon = f64s(16 + 8 * n);
        let o = 16 + 16 * n;
        let spacing = bytes[o..o + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(MeshCells::new(&lat, &lon, spacing))
    }
}

/// What a cells map did, for the writer's receipt.
#[derive(Debug, Clone, Default)]
pub struct CellStats {
    /// Grid points, and the cells that own at least one (the cells the grid can show as themselves).
    pub grid_points: usize,
    pub cells_owning_a_point: usize,
    /// Texels read at their cell's own grid point; texels whose cell is smaller than the texel (read from the grid as
    /// before); texels whose cell owns no point of this grid (read at the grid point nearest the texel, a neighbour's
    /// value: the grid is too coarse for that cell, or the cell lies past its edge).
    pub texels_by_cell: usize,
    pub texels_cell_smaller: usize,
    pub texels_cell_unowned: usize,
    /// Texels that hold one cell's centre and were not that cell's by the rule above (their own centre lies in a
    /// neighbour, or the cell is smaller than the texel): given to the cell whose centre they hold.
    pub texels_cell_centre: usize,
}

/// A value at a texel: bilinear between the four grid points around it, or the nearest point when asked, or when a
/// corner holds no value (the nearest value keeps the edge of a domain). A texel of a cells map that its mesh cell
/// covers is read at that cell's own grid point, whatever is asked: it holds the cell's value, not a blend.
#[inline]
pub fn sample(values: &[f32], t: &TileMap, k: usize, nx: usize, nearest: bool) -> f32 {
    let i = t.idx[k];
    if i == NONE {
        return f32::NAN;
    }
    if nearest || t.near.get(k).is_some_and(|&n| n != 0) {
        return values[i as usize];
    }
    let c = t.corner[k] as usize;
    let (x, y) = (t.fx[k] as f32 / 255.0, t.fy[k] as f32 / 255.0);
    let (a, b, cc, d) = (values[c], values[c + 1], values[c + nx], values[c + nx + 1]);
    if !(a.is_finite() && b.is_finite() && cc.is_finite() && d.is_finite()) {
        return values[i as usize];
    }
    (a * (1.0 - x) + b * x) * (1.0 - y) + (cc * (1.0 - x) + d * x) * y
}

/// A value at a texel read bilinearly between the four grid points around it on every map, a cells map included (the
/// nearest point only where a corner holds no value). A contour plane is read so: a contour is a line through a
/// continuous field, and read cell by cell (each cell one flat value) its line runs along the cells' sides.
/// THE BREAKAGE THIS PREVENTS (look check of the globe chart rows, 27 Nov 2026): on the 20 km globe at 3 to 4 km a
/// pixel the isobars round the Amundsen Sea and Iceland lows and the 300 hPa heights over the Rockies were sawtooth
/// lines, stepping cell by cell; the fill keeps each cell's own value.
#[inline]
pub fn sample_between(values: &[f32], t: &TileMap, k: usize, nx: usize) -> f32 {
    let i = t.idx[k];
    if i == NONE {
        return f32::NAN;
    }
    let c = t.corner[k] as usize;
    let (x, y) = (t.fx[k] as f32 / 255.0, t.fy[k] as f32 / 255.0);
    let (a, b, cc, d) = (values[c], values[c + 1], values[c + nx], values[c + nx + 1]);
    if !(a.is_finite() && b.is_finite() && cc.is_finite() && d.is_finite()) {
        return values[i as usize];
    }
    (a * (1.0 - x) + b * x) * (1.0 - y) + (cc * (1.0 - x) + d * x) * y
}

/// A key that changes whenever the grid does.
pub fn grid_key(nx: usize, ny: usize, lat: &[f32], lon: &[f32]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: u32| {
        h ^= x as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    };
    eat(nx as u32);
    eat(ny as u32);
    let n = lat.len();
    for k in [0, n / 3, n / 2, (2 * n) / 3, n - 1] {
        eat(lat[k].to_bits());
        eat(lon[k].to_bits());
    }
    format!("{nx}x{ny}-{h:016x}")
}

fn chord_km(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() * EARTH_KM
}

/// A regular latitude-longitude grid: its first point and its steps, when every row has one latitude and every
/// column one longitude at even spacing. Such a grid needs no search: a texel's place on it is arithmetic.
#[derive(Debug, Clone, Copy)]
pub struct LatLonGrid {
    pub lat0: f64,
    pub dlat: f64,
    pub lon0: f64,
    pub dlon: f64,
    /// The columns go once round the Earth (a global window): longitudes wrap.
    pub wraps: bool,
}

impl LatLonGrid {
    pub fn detect(nx: usize, ny: usize, lat: &[f32], lon: &[f32]) -> Option<LatLonGrid> {
        if nx < 2 || ny < 2 || lat.len() != nx * ny || lon.len() != nx * ny {
            return None;
        }
        let (lat0, lon0) = (lat[0] as f64, lon[0] as f64);
        let dlat = (lat[(ny - 1) * nx] as f64 - lat0) / (ny - 1) as f64;
        let mut span = lon[nx - 1] as f64 - lon0;
        if span <= 0.0 {
            span += 360.0;
        }
        let dlon = span / (nx - 1) as f64;
        if !(dlat.abs() > 1e-9 && dlon > 1e-9) {
            return None;
        }
        // Every row and column checked at a spread of places, to a hundredth of a step.
        let tol_lat = dlat.abs() * 0.01 + 1e-5;
        let tol_lon = dlon * 0.01 + 1e-5;
        let wrap = |x: f64| ((x + 540.0).rem_euclid(360.0)) - 180.0;
        let rows: Vec<usize> = (0..ny).step_by((ny / 17).max(1)).chain(std::iter::once(ny - 1)).collect();
        let cols: Vec<usize> = (0..nx).step_by((nx / 17).max(1)).chain(std::iter::once(nx - 1)).collect();
        for &j in &rows {
            for &i in &cols {
                let (a, o) = (lat[j * nx + i] as f64, lon[j * nx + i] as f64);
                if (a - (lat0 + j as f64 * dlat)).abs() > tol_lat || wrap(o - (lon0 + i as f64 * dlon)).abs() > tol_lon {
                    return None;
                }
            }
        }
        Some(LatLonGrid { lat0, dlat, lon0, dlon, wraps: (nx as f64 * dlon) >= 359.999 })
    }

    /// Fractional (column, row) of a place on the grid; None off it (more than half a step outside).
    #[inline]
    pub fn frac(&self, nx: usize, ny: usize, lat: f64, lon: f64) -> Option<(f64, f64)> {
        let fj = (lat - self.lat0) / self.dlat;
        let mut fi = (lon - self.lon0).rem_euclid(360.0) / self.dlon;
        if !self.wraps && fi > (nx as f64 - 0.5) {
            // A place west of the first column, written as a large eastward offset.
            fi -= 360.0 / self.dlon;
        }
        if fj < -0.5 || fj > ny as f64 - 0.5 {
            return None;
        }
        if self.wraps {
            // Between the last column and the first (once round): the nearer of the two, as the search would.
            if fi > nx as f64 - 0.5 {
                fi = if fi > nx as f64 { 0.0 } else { (nx - 1) as f64 };
            }
        } else if fi < -0.5 || fi > nx as f64 - 0.5 {
            return None;
        }
        Some((fi, fj))
    }
}

/// Where places fall on a curvilinear grid (a Lambert or other projected grid), found by walking over the grid's own
/// points from a nearby one: each step solves the place in the tangent plane of the local grid axes and moves to the
/// point it lands nearest, until it stays. A place next to the last one starts where that one ended, so mapping a tile
/// row by row costs a step or two a texel; a cold start is seeded from a sparse lattice of the grid's points.
/// (Check 3, defect 11: the k-d tree search took 11.4 s for the California window's first map, ahead of every PNG.)
pub struct Locator {
    pub nx: usize,
    pub ny: usize,
    pts: Vec<[f64; 3]>,
    seeds: Vec<(usize, usize)>,
    pub spacing_km: f64,
}

/// A place on a grid: its fractional (column, row), the nearest point's (column, row), and the chord to that point.
#[derive(Debug, Clone, Copy)]
pub struct Found {
    pub fi: f64,
    pub fj: f64,
    pub i: usize,
    pub j: usize,
    pub km: f64,
}

impl Locator {
    pub fn new(nx: usize, ny: usize, lat: &[f32], lon: &[f32]) -> Locator {
        let pts: Vec<[f64; 3]> = lat.iter().zip(lon).map(|(&a, &o)| if a.is_finite() && o.is_finite() { vec_of(a as f64, o as f64) } else { [9.0, 9.0, 9.0] }).collect();
        let (cj, ci) = (ny / 2, nx / 2);
        let at = |j: usize, i: usize| pts[j * nx + i];
        let dx = chord_km(at(cj, ci), at(cj, (ci + 1).min(nx - 1)));
        let dy = chord_km(at(cj, ci), at((cj + 1).min(ny - 1), ci));
        let stride = (nx.max(ny) / 48).max(1);
        let mut seeds = Vec::new();
        for j in (0..ny).step_by(stride).chain(std::iter::once(ny - 1)) {
            for i in (0..nx).step_by(stride).chain(std::iter::once(nx - 1)) {
                if pts[j * nx + i][0] < 2.0 {
                    seeds.push((i, j));
                }
            }
        }
        Locator { nx, ny, pts, seeds, spacing_km: dx.max(dy).max(1e-3) }
    }

    fn p(&self, i: usize, j: usize) -> [f64; 3] {
        self.pts[j * self.nx + i]
    }

    /// The seed of the lattice nearest to a place.
    pub fn seed(&self, c: [f64; 3]) -> (usize, usize) {
        let mut best = (f64::MAX, (0, 0));
        for &(i, j) in &self.seeds {
            let d = chord_km(self.p(i, j), c);
            if d < best.0 {
                best = (d, (i, j));
            }
        }
        best.1
    }

    /// The place's fractional position, walking from `start`; None where the walk leaves the grid's points (a
    /// missing point) or ends more than `reach` km from every point.
    pub fn find(&self, c: [f64; 3], start: (usize, usize), reach: f64) -> Option<Found> {
        self.walk(c, start, reach).0
    }

    /// `find`, and the point the walk ended on (on the grid's edge when the place lies off the grid).
    pub fn walk(&self, c: [f64; 3], start: (usize, usize), reach: f64) -> (Option<Found>, (usize, usize)) {
        let (nx, ny) = (self.nx, self.ny);
        let (mut i, mut j) = start;
        let d3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut frac = (0.0, 0.0);
        for _ in 0..(nx + ny).min(4096) {
            let p0 = self.p(i, j);
            if p0[0] > 2.0 {
                return (None, (i, j));
            }
            // Local axes from the neighbours, forward where there is one.
            let axis = |di: isize, dj: isize| -> Option<[f64; 3]> {
                let (ii, jj) = (i as isize + di, j as isize + dj);
                if ii < 0 || jj < 0 || ii >= nx as isize || jj >= ny as isize {
                    return None;
                }
                let q = self.p(ii as usize, jj as usize);
                if q[0] > 2.0 {
                    return None;
                }
                let s = (di + dj) as f64;
                Some([(q[0] - p0[0]) * s, (q[1] - p0[1]) * s, (q[2] - p0[2]) * s])
            };
            let (Some(ex), Some(ey)) = (axis(1, 0).or_else(|| axis(-1, 0)), axis(0, 1).or_else(|| axis(0, -1))) else { return (None, (i, j)) };
            let dv = [c[0] - p0[0], c[1] - p0[1], c[2] - p0[2]];
            let (a11, a12, a22) = (d3(ex, ex), d3(ex, ey), d3(ey, ey));
            let (b1, b2) = (d3(ex, dv), d3(ey, dv));
            let det = a11 * a22 - a12 * a12;
            if det.abs() < 1e-30 {
                return (None, (i, j));
            }
            let (fa, fb) = ((b1 * a22 - b2 * a12) / det, (b2 * a11 - b1 * a12) / det);
            frac = (fa, fb);
            // The point the place lands nearest, one cell at most at a time near the goal, by whole cells far away.
            let step = |x: f64| if x.abs() <= 0.5 { 0 } else { x.round() as isize };
            let (si, sj) = (step(fa), step(fb));
            let ni = (i as isize + si).clamp(0, nx as isize - 1) as usize;
            let nj = (j as isize + sj).clamp(0, ny as isize - 1) as usize;
            if ni == i && nj == j {
                break;
            }
            i = ni;
            j = nj;
        }
        let km = chord_km(self.p(i, j), c);
        if km > reach {
            return (None, (i, j));
        }
        let fi = (i as f64 + frac.0).clamp(0.0, (nx - 1) as f64);
        let fj = (j as f64 + frac.1).clamp(0.0, (ny - 1) as f64);
        (Some(Found { fi, fj, i, j, km }), (i, j))
    }

    /// Whether a point is on the grid's outer row or column.
    pub fn on_edge(&self, (i, j): (usize, usize)) -> bool {
        i == 0 || j == 0 || i + 1 == self.nx || j + 1 == self.ny
    }
}

impl TexelMap {
    pub fn build(nx: usize, ny: usize, lat: &[f32], lon: &[f32], levels: std::ops::RangeInclusive<u8>) -> TexelMap {
        if let Some(g) = LatLonGrid::detect(nx, ny, lat, lon) {
            return Self::build_latlon(nx, ny, lat, lon, g, levels);
        }
        Self::build_walk(nx, ny, lat, lon, levels)
    }

    /// Any other structured grid: each tile's texels located by walking (`Locator`), row by row, each texel starting
    /// where its neighbour ended.
    fn build_walk(nx: usize, ny: usize, lat: &[f32], lon: &[f32], levels: std::ops::RangeInclusive<u8>) -> TexelMap {
        let loc = Locator::new(nx, ny, lat, lon);
        let spacing_km = loc.spacing_km;
        let reach = 0.75 * spacing_km;
        let mut tiles = Vec::new();
        for level in levels {
            let texel_km = std::f64::consts::FRAC_PI_2 / (TILE << level) as f64 * EARTH_KM;
            let stride = ((texel_km / spacing_km) / 2.0).floor().max(1.0) as usize;
            let mut touched: HashSet<(u8, u16, u16)> = HashSet::new();
            for j in (0..ny).step_by(stride).chain(std::iter::once(ny - 1)) {
                for i in (0..nx).step_by(stride).chain(std::iter::once(nx - 1)) {
                    let p = loc.p(i, j);
                    if p[0] > 2.0 {
                        continue;
                    }
                    let f = face_of(p);
                    let (gx, gy) = texel_of(f, p, level);
                    touched.insert((f as u8, (gx / TILE) as u16, (gy / TILE) as u16));
                }
            }
            let mut list: Vec<_> = touched.into_iter().collect();
            list.sort();
            let built: Vec<TileMap> = list
                .par_iter()
                .filter_map(|&(f, tx, ty)| {
                    let mut idx = vec![NONE; TILE_TEXELS];
                    let mut edge = vec![0u8; TILE_TEXELS];
                    let mut corner = vec![0u32; TILE_TEXELS];
                    let mut fxs = vec![0u8; TILE_TEXELS];
                    let mut fys = vec![0u8; TILE_TEXELS];
                    let mut any = false;
                    let n = face_texels(level);
                    let mut row_start: Option<(usize, usize)> = None;
                    for y in 0..TILE {
                        let mut last = row_start;
                        for x in 0..TILE {
                            let (gx, gy) = (tx as usize * TILE + x, ty as usize * TILE + y);
                            if gx >= n || gy >= n {
                                continue;
                            }
                            let c = texel_centre(f as usize, gx, gy, level);
                            let start = last.unwrap_or_else(|| loc.seed(c));
                            let (mut got, mut end) = loc.walk(c, start, reach);
                            // A walk that stopped inside the grid without reaching the place (a missing point, or a
                            // fold) tries once more from the lattice; one that stopped on the grid's edge is off it.
                            if got.is_none() && !loc.on_edge(end) {
                                (got, end) = loc.walk(c, loc.seed(c), reach);
                            }
                            let Some(g) = got else {
                                // Off the grid: the next texel starts where this walk ended.
                                last = Some(end);
                                continue;
                            };
                            last = Some((g.i, g.j));
                            if x == 0 || row_start.is_none() {
                                row_start = Some((g.i, g.j));
                            }
                            let (i, j) = (g.i, g.j);
                            let i0 = (g.fi.floor() as usize).min(nx.saturating_sub(2));
                            let j0 = (g.fj.floor() as usize).min(ny.saturating_sub(2));
                            let k = y * TILE + x;
                            idx[k] = (j * nx + i) as u32;
                            corner[k] = (j0 * nx + i0) as u32;
                            fxs[k] = ((g.fi - i0 as f64).clamp(0.0, 1.0) * 255.0).round() as u8;
                            fys[k] = ((g.fj - j0 as f64).clamp(0.0, 1.0) * 255.0).round() as u8;
                            edge[k] = i.min(nx - 1 - i).min(j).min(ny - 1 - j).min(255) as u8;
                            any = true;
                        }
                    }
                    any.then_some(TileMap { id: TileId { level, face: f, x: tx, y: ty }, idx, edge, corner, fx: fxs, fy: fys, near: Vec::new() })
                })
                .collect();
            tiles.extend(built);
        }
        TexelMap { tiles, spacing_km, nx, ny, cells: false }
    }

    /// The same map for a regular latitude-longitude grid, by arithmetic in place of the k-d tree search: the
    /// nearest point is the rounded place and the four around it are its floor and ceiling. This is what made the
    /// writer's first hour on a window cost 30 s (check 2: the 2.25 km core window's map took 29-31 s to search).
    fn build_latlon(nx: usize, ny: usize, lat: &[f32], lon: &[f32], g: LatLonGrid, levels: std::ops::RangeInclusive<u8>) -> TexelMap {
        let spacing_km = {
            let (cj, ci) = (ny / 2, nx / 2);
            let a = vec_of(lat[cj * nx + ci] as f64, lon[cj * nx + ci] as f64);
            let bx = vec_of(lat[cj * nx + (ci + 1).min(nx - 1)] as f64, lon[cj * nx + (ci + 1).min(nx - 1)] as f64);
            let by = vec_of(lat[(cj + 1).min(ny - 1) * nx + ci] as f64, lon[(cj + 1).min(ny - 1) * nx + ci] as f64);
            chord_km(a, bx).max(chord_km(a, by)).max(1e-3)
        };
        let mut tiles = Vec::new();
        for level in levels {
            // The tiles the grid touches: its points, thinned to about four a texel of this level.
            let texel_km = std::f64::consts::FRAC_PI_2 / (TILE << level) as f64 * EARTH_KM;
            let stride = ((texel_km / spacing_km) / 2.0).floor().max(1.0) as usize;
            let mut touched: HashSet<(u8, u16, u16)> = HashSet::new();
            for j in (0..ny).step_by(stride).chain(std::iter::once(ny - 1)) {
                for i in (0..nx).step_by(stride).chain(std::iter::once(nx - 1)) {
                    let p = vec_of(lat[j * nx + i] as f64, lon[j * nx + i] as f64);
                    let f = face_of(p);
                    let (gx, gy) = texel_of(f, p, level);
                    touched.insert((f as u8, (gx / TILE) as u16, (gy / TILE) as u16));
                }
            }
            let mut list: Vec<_> = touched.into_iter().collect();
            list.sort();
            let built: Vec<TileMap> = list
                .par_iter()
                .filter_map(|&(f, tx, ty)| {
                    let mut idx = vec![NONE; TILE_TEXELS];
                    let mut edge = vec![0u8; TILE_TEXELS];
                    let mut corner = vec![0u32; TILE_TEXELS];
                    let mut fxs = vec![0u8; TILE_TEXELS];
                    let mut fys = vec![0u8; TILE_TEXELS];
                    let mut any = false;
                    let n = face_texels(level);
                    for y in 0..TILE {
                        for x in 0..TILE {
                            let (gx, gy) = (tx as usize * TILE + x, ty as usize * TILE + y);
                            if gx >= n || gy >= n {
                                continue;
                            }
                            let (a, o) = crate::cube::lat_lon_of(texel_centre(f as usize, gx, gy, level));
                            let Some((fi, fj)) = g.frac(nx, ny, a, o) else { continue };
                            let i = (fi.round().max(0.0) as usize).min(nx - 1);
                            let j = (fj.round().max(0.0) as usize).min(ny - 1);
                            let (ci, cj) = (fi.clamp(0.0, (nx - 1) as f64), fj.clamp(0.0, (ny - 1) as f64));
                            let i0 = (ci.floor() as usize).min(nx.saturating_sub(2));
                            let j0 = (cj.floor() as usize).min(ny.saturating_sub(2));
                            let k = y * TILE + x;
                            idx[k] = (j * nx + i) as u32;
                            corner[k] = (j0 * nx + i0) as u32;
                            fxs[k] = ((ci - i0 as f64).clamp(0.0, 1.0) * 255.0).round() as u8;
                            fys[k] = ((cj - j0 as f64).clamp(0.0, 1.0) * 255.0).round() as u8;
                            let e = if g.wraps { j.min(ny - 1 - j) } else { i.min(nx - 1 - i).min(j).min(ny - 1 - j) };
                            edge[k] = e.min(255) as u8;
                            any = true;
                        }
                    }
                    any.then_some(TileMap { id: TileId { level, face: f, x: tx, y: ty }, idx, edge, corner, fx: fxs, fy: fys, near: Vec::new() })
                })
                .collect();
            tiles.extend(built);
        }
        TexelMap { tiles, spacing_km, nx, ny, cells: false }
    }

    fn build_search(nx: usize, ny: usize, lat: &[f32], lon: &[f32], levels: std::ops::RangeInclusive<u8>) -> TexelMap {
        let pts: Vec<[f64; 3]> = lat.iter().zip(lon).map(|(&a, &o)| if a.is_finite() && o.is_finite() { vec_of(a as f64, o as f64) } else { [9.0, 9.0, 9.0] }).collect();
        // Spacing: the larger of the two neighbour distances at the middle of the grid.
        let (cj, ci) = (ny / 2, nx / 2);
        let at = |j: usize, i: usize| pts[j * nx + i];
        let dx = chord_km(at(cj, ci), at(cj, (ci + 1).min(nx - 1)));
        let dy = chord_km(at(cj, ci), at((cj + 1).min(ny - 1), ci));
        let spacing_km = dx.max(dy).max(1e-3);
        let tree = KdTree::build(pts.clone());
        let mut tiles = Vec::new();
        for level in levels {
            let mut touched: HashSet<(u8, u16, u16)> = HashSet::new();
            for p in pts.iter().filter(|p| p[0] < 2.0) {
                let f = face_of(*p);
                let (gx, gy) = texel_of(f, *p, level);
                touched.insert((f as u8, (gx / TILE) as u16, (gy / TILE) as u16));
            }
            let mut list: Vec<_> = touched.into_iter().collect();
            list.sort();
            let reach = 0.75 * spacing_km;
            let built: Vec<TileMap> = list
                .par_iter()
                .filter_map(|&(f, tx, ty)| {
                    let mut idx = vec![NONE; TILE_TEXELS];
                    let mut edge = vec![0u8; TILE_TEXELS];
                    let mut corner = vec![0u32; TILE_TEXELS];
                    let mut fxs = vec![0u8; TILE_TEXELS];
                    let mut fys = vec![0u8; TILE_TEXELS];
                    let mut any = false;
                    let n = face_texels(level);
                    for y in 0..TILE {
                        for x in 0..TILE {
                            let (gx, gy) = (tx as usize * TILE + x, ty as usize * TILE + y);
                            if gx >= n || gy >= n {
                                continue;
                            }
                            let c = texel_centre(f as usize, gx, gy, level);
                            let (k, d2) = tree.nearest(c);
                            if k == u32::MAX || d2.sqrt() * EARTH_KM > reach {
                                continue;
                            }
                            let (j, i) = (k as usize / nx, k as usize % nx);
                            let e = i.min(nx - 1 - i).min(j).min(ny - 1 - j);
                            // Where the texel falls between grid points: the local grid axes, solved in the tangent plane.
                            let p0 = pts[k as usize];
                            let step = |di: isize, dj: isize| -> [f64; 3] {
                                let (ii, jj) = (i as isize + di, j as isize + dj);
                                if ii < 0 || jj < 0 || ii >= nx as isize || jj >= ny as isize {
                                    return [0.0; 3];
                                }
                                let q = pts[jj as usize * nx + ii as usize];
                                if q[0] > 2.0 {
                                    return [0.0; 3];
                                }
                                let s = (di + dj) as f64;
                                [(q[0] - p0[0]) * s, (q[1] - p0[1]) * s, (q[2] - p0[2]) * s]
                            };
                            let ex = if i + 1 < nx { step(1, 0) } else { step(-1, 0) };
                            let ey = if j + 1 < ny { step(0, 1) } else { step(0, -1) };
                            let dv = [c[0] - p0[0], c[1] - p0[1], c[2] - p0[2]];
                            let d3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                            let (a11, a12, a22) = (d3(ex, ex), d3(ex, ey), d3(ey, ey));
                            let (b1, b2) = (d3(ex, dv), d3(ey, dv));
                            let det = a11 * a22 - a12 * a12;
                            let (fa, fb) = if det.abs() > 1e-30 { ((b1 * a22 - b2 * a12) / det, (b2 * a11 - b1 * a12) / det) } else { (0.0, 0.0) };
                            let fi = (i as f64 + fa).clamp(0.0, (nx - 1) as f64);
                            let fj = (j as f64 + fb).clamp(0.0, (ny - 1) as f64);
                            let i0 = (fi.floor() as usize).min(nx.saturating_sub(2));
                            let j0 = (fj.floor() as usize).min(ny.saturating_sub(2));
                            corner[y * TILE + x] = (j0 * nx + i0) as u32;
                            fxs[y * TILE + x] = ((fi - i0 as f64).clamp(0.0, 1.0) * 255.0).round() as u8;
                            fys[y * TILE + x] = ((fj - j0 as f64).clamp(0.0, 1.0) * 255.0).round() as u8;
                            idx[y * TILE + x] = k;
                            edge[y * TILE + x] = e.min(255) as u8;
                            any = true;
                        }
                    }
                    any.then_some(TileMap { id: TileId { level, face: f, x: tx, y: ty }, idx, edge, corner, fx: fxs, fy: fys, near: Vec::new() })
                })
                .collect();
            tiles.extend(built);
        }
        TexelMap { tiles, spacing_km, nx, ny, cells: false }
    }

    /// A map of a grid that holds a mesh's cells: where the texel's own cell (the cell nearest its centre, by the
    /// converter's own search) is at least as large as the texel, the texel is read at the grid point that cell owns
    /// (of the points whose nearest cell it is, the one nearest its centre), as it is. Where the cell is smaller than
    /// the texel, the texel is read from the grid as `build` reads it (several cells fall in it).
    ///
    /// Such texels carry no nest blend: every view of one store holds a cell's own value at every point the cell
    /// owns, so a finer view and the coarser one beneath agree there, and a blend would only mix two cells.
    ///
    /// Then each cell takes the texel at its own centre: a texel that holds exactly one cell's centre is read at
    /// that cell's point, also where the texel's own centre lies in a neighbouring cell or the cell is smaller than
    /// the texel. A globe that reads each cell at its centre (the cell centres beside the manifest, `run.cells`)
    /// then reads the cell's own value at every level a view writes, not only six texels deep.
    ///
    /// THE BREAKAGE THAT PREVENTS (18Z mesh, F022, 25 Nov 2026): read at each cell's centre, 2 m temperature was the
    /// model's own value for 99.8 % of the cells of the fine areas and 96.8 % of the cells of the transition tiers;
    /// the rest read a neighbour (up to 4 F off), because a texel about as large as the cell had its centre next door.
    ///
    /// THE BREAKAGE THIS PREVENTS (18Z live cycle, 24 Nov 2026): the tiles of a 2.25 km hex mesh were read
    /// bilinearly from a 1.86 km grid; every cell showed about five values, and the value changed inside cells (43
    /// of 90 steps along a line at the East Bay) far more often than at their edges (3 of 9), so the globe could not
    /// show the cells it outlined.
    pub fn build_cells(nx: usize, ny: usize, lat: &[f32], lon: &[f32], levels: std::ops::RangeInclusive<u8>, cells: &MeshCells) -> (TexelMap, CellStats) {
        let mut map = Self::build(nx, ny, lat, lon, levels);
        // Each grid point's own cell, then each cell's point: the one of its points nearest its centre.
        let owner: Vec<(u32, f64)> = (0..nx * ny)
            .into_par_iter()
            .map(|g| {
                let (a, o) = (lat[g], lon[g]);
                if !(a.is_finite() && o.is_finite()) {
                    return (NONE, f64::INFINITY);
                }
                cells.tree.nearest(vec_of(a as f64, o as f64))
            })
            .collect();
        let mut rep = vec![NONE; cells.n];
        let mut best = vec![f64::INFINITY; cells.n];
        for (g, &(c, d2)) in owner.iter().enumerate() {
            if c != NONE && d2 < best[c as usize] {
                best[c as usize] = d2;
                rep[c as usize] = g as u32;
            }
        }
        drop(owner);
        let (by_cell, smaller, unowned) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        map.tiles.par_iter_mut().for_each(|t| {
            let tk = texel_km(t.id.level);
            let mut near = vec![0u8; TILE_TEXELS];
            let (mut b, mut s, mut u) = (0usize, 0usize, 0usize);
            for k in 0..TILE_TEXELS {
                if t.idx[k] == NONE {
                    continue;
                }
                let (gx, gy) = (t.id.x as usize * TILE + k % TILE, t.id.y as usize * TILE + k / TILE);
                let (c, _) = cells.tree.nearest(texel_centre(t.id.face as usize, gx, gy, t.id.level));
                if c == NONE {
                    continue;
                }
                if (cells.spacing_km[c as usize] as f64) < tk {
                    s += 1;
                    continue;
                }
                let r = rep[c as usize];
                if r == NONE {
                    u += 1;
                    continue;
                }
                t.idx[k] = r;
                near[k] = 1;
                t.edge[k] = 255;
                b += 1;
            }
            t.near = near;
            by_cell.fetch_add(b, Ordering::Relaxed);
            smaller.fetch_add(s, Ordering::Relaxed);
            unowned.fetch_add(u, Ordering::Relaxed);
        });
        // Each cell's own centre texel, level by level: the texels that hold one cell's centre.
        let at: HashMap<TileId, usize> = map.tiles.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
        let mut levels_here: Vec<u8> = map.tiles.iter().map(|t| t.id.level).collect();
        levels_here.sort_unstable();
        levels_here.dedup();
        let mut held: Vec<Vec<(u32, u32)>> = vec![Vec::new(); map.tiles.len()];
        for c in 0..cells.n {
            if rep[c] == NONE {
                continue;
            }
            let p = cells.centre[c];
            let f = face_of(p);
            for &level in &levels_here {
                let (gx, gy) = texel_of(f, p, level);
                let id = TileId { level, face: f as u8, x: (gx / TILE) as u16, y: (gy / TILE) as u16 };
                if let Some(&i) = at.get(&id) {
                    held[i].push((((gy % TILE) * TILE + gx % TILE) as u32, c as u32));
                }
            }
        }
        let centred = AtomicUsize::new(0);
        map.tiles.par_iter_mut().zip(held.par_iter_mut()).for_each(|(t, h)| {
            h.sort_unstable();
            let (mut n, mut i) = (0usize, 0usize);
            while i < h.len() {
                let mut j = i + 1;
                while j < h.len() && h[j].0 == h[i].0 {
                    j += 1;
                }
                let k = h[i].0 as usize;
                // One cell's centre in this texel, and the texel on the grid: the texel is that cell's.
                if j == i + 1 && t.idx[k] != NONE {
                    let r = rep[h[i].1 as usize];
                    if t.near[k] == 0 || t.idx[k] != r {
                        n += 1;
                    }
                    t.idx[k] = r;
                    t.near[k] = 1;
                    t.edge[k] = 255;
                }
                i = j;
            }
            centred.fetch_add(n, Ordering::Relaxed);
        });
        map.cells = true;
        let stats = CellStats {
            grid_points: nx * ny,
            cells_owning_a_point: rep.iter().filter(|&&r| r != NONE).count(),
            texels_by_cell: by_cell.into_inner(),
            texels_cell_smaller: smaller.into_inner(),
            texels_cell_unowned: unowned.into_inner(),
            texels_cell_centre: centred.into_inner(),
        };
        (map, stats)
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        // A name of this process's own: two writers of one map once shared "<map>.tmp", and a reader then found a
        // half-written map under the final name and panicked (18Z tiles, 24 Nov 2026: a lost view-hour).
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        w.write_all(b"WXM3")?;
        w.write_all(&self.spacing_km.to_le_bytes())?;
        w.write_all(&(self.nx as u32).to_le_bytes())?;
        w.write_all(&(self.ny as u32).to_le_bytes())?;
        w.write_all(&(self.tiles.len() as u32).to_le_bytes())?;
        w.write_all(&[self.cells as u8])?;
        for t in &self.tiles {
            w.write_all(&[t.id.level, t.id.face])?;
            w.write_all(&t.id.x.to_le_bytes())?;
            w.write_all(&t.id.y.to_le_bytes())?;
            for v in &t.idx {
                w.write_all(&v.to_le_bytes())?;
            }
            w.write_all(&t.edge)?;
            for v in &t.corner {
                w.write_all(&v.to_le_bytes())?;
            }
            w.write_all(&t.fx)?;
            w.write_all(&t.fy)?;
            w.write_all(&[!t.near.is_empty() as u8])?;
            if !t.near.is_empty() {
                w.write_all(&t.near)?;
            }
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path).inspect_err(|_| {
            std::fs::remove_file(&tmp).ok();
        })
    }

    /// A map saved by `save`; an error (never a panic) for a file of another version or one cut short.
    pub fn load(path: &Path) -> std::io::Result<TexelMap> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        let short = || std::io::Error::other("a texel map cut short");
        if bytes.len() < 25 || &bytes[0..4] != b"WXM3" {
            return Err(std::io::Error::other("not a texel map of this version"));
        }
        let spacing_km = f64::from_le_bytes(bytes[4..12].try_into().unwrap());
        let nx = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let ny = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let cells = bytes[24] != 0;
        let mut o = 25;
        let mut tiles = Vec::with_capacity(n);
        let fixed = 6 + 4 * TILE_TEXELS + TILE_TEXELS + 4 * TILE_TEXELS + 2 * TILE_TEXELS + 1;
        for _ in 0..n {
            if bytes.len() < o + fixed {
                return Err(short());
            }
            let id = TileId {
                level: bytes[o],
                face: bytes[o + 1],
                x: u16::from_le_bytes([bytes[o + 2], bytes[o + 3]]),
                y: u16::from_le_bytes([bytes[o + 4], bytes[o + 5]]),
            };
            o += 6;
            let idx: Vec<u32> = bytes[o..o + 4 * TILE_TEXELS].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            o += 4 * TILE_TEXELS;
            let edge = bytes[o..o + TILE_TEXELS].to_vec();
            o += TILE_TEXELS;
            let corner: Vec<u32> = bytes[o..o + 4 * TILE_TEXELS].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            o += 4 * TILE_TEXELS;
            let fx = bytes[o..o + TILE_TEXELS].to_vec();
            o += TILE_TEXELS;
            let fy = bytes[o..o + TILE_TEXELS].to_vec();
            o += TILE_TEXELS;
            let has_near = bytes[o] != 0;
            o += 1;
            let near = if has_near {
                if bytes.len() < o + TILE_TEXELS {
                    return Err(short());
                }
                o += TILE_TEXELS;
                bytes[o - TILE_TEXELS..o].to_vec()
            } else {
                Vec::new()
            };
            tiles.push(TileMap { id, idx, edge, corner, fx, fy, near });
        }
        if o != bytes.len() {
            return Err(short());
        }
        Ok(TexelMap { tiles, spacing_km, nx, ny, cells })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The arithmetic map of a regular latitude-longitude grid is the search's map: the same nearest point and the
    /// same four around it, texel for texel, but where a texel lies within a hair of halfway between two points.
    #[test]
    fn a_latlon_grid_maps_as_the_search_does() {
        let (nx, ny) = (161usize, 121usize);
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                lat.push(42.0 - j as f32 * 0.05);
                lon.push(-128.0 + i as f32 * 0.05);
            }
        }
        let g = LatLonGrid::detect(nx, ny, &lat, &lon).expect("a regular grid");
        assert!(!g.wraps);
        let fast = TexelMap::build(nx, ny, &lat, &lon, 6..=6);
        let slow = TexelMap::build_search(nx, ny, &lat, &lon, 6..=6);
        let ids = |m: &TexelMap| m.tiles.iter().map(|t| t.id).collect::<Vec<_>>();
        assert_eq!(ids(&fast), ids(&slow));
        let (mut same, mut both) = (0usize, 0usize);
        for (a, b) in fast.tiles.iter().zip(&slow.tiles) {
            for k in 0..TILE_TEXELS {
                if a.idx[k] != NONE && b.idx[k] != NONE {
                    both += 1;
                    same += (a.idx[k] == b.idx[k] && a.corner[k] == b.corner[k]) as usize;
                }
            }
        }
        assert!(both > 10_000, "{both}");
        assert!(same as f64 / both as f64 > 0.995, "{same} of {both}");
        // A grid that is not regular takes the search.
        let mut bent = lat.clone();
        bent[nx * 63 + 81] += 0.02; // a row and a column the check reads
        assert!(LatLonGrid::detect(nx, ny, &bent, &lon).is_none());
    }

    /// A curved grid (a Lambert-like fan of rows and columns) mapped by walking covers the texels the search covers,
    /// and puts each texel where it is: the grid's own latitudes and longitudes, read at the texel's fractional place,
    /// give back the texel's centre to a few hundredths of a cell (as well as the search's map does, or better).
    #[test]
    fn a_curved_grid_maps_by_walking_as_the_search_does() {
        let (nx, ny) = (150usize, 120usize);
        let (mut lat, mut lon) = (Vec::new(), Vec::new());
        for j in 0..ny {
            for i in 0..nx {
                // Rows bow and columns fan out, as a conic projection's do; spacing about 3 km.
                let x = i as f64 - nx as f64 / 2.0;
                let y = j as f64;
                lat.push((32.0 + 0.027 * y + 0.000004 * x * x) as f32);
                lon.push((-122.0 + 0.034 * x * (1.0 + 0.002 * y)) as f32);
            }
        }
        assert!(LatLonGrid::detect(nx, ny, &lat, &lon).is_none());
        let walk = TexelMap::build(nx, ny, &lat, &lon, 6..=6);
        let slow = TexelMap::build_search(nx, ny, &lat, &lon, 6..=6);
        let ids = |m: &TexelMap| m.tiles.iter().map(|t| t.id).collect::<Vec<_>>();
        assert_eq!(ids(&walk), ids(&slow));
        // How far (in cells) the place a map gives a texel lies from the texel's centre.
        let miss = |t: &TileMap, k: usize| -> f64 {
            let c = t.corner[k] as usize;
            let (x, y) = (t.fx[k] as f64 / 255.0, t.fy[k] as f64 / 255.0);
            let b = |v: &[f32]| ((v[c] as f64) * (1.0 - x) + v[c + 1] as f64 * x) * (1.0 - y) + (v[c + nx] as f64 * (1.0 - x) + v[c + nx + 1] as f64 * x) * y;
            let p = vec_of(b(&lat), b(&lon));
            let (gx, gy) = (t.id.x as usize * TILE + k % TILE, t.id.y as usize * TILE + k / TILE);
            chord_km(p, texel_centre(t.id.face as usize, gx, gy, t.id.level)) / walk.spacing_km
        };
        let (mut both, mut only, mut near_w, mut near_s, mut same_point) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for (a, b) in walk.tiles.iter().zip(&slow.tiles) {
            for k in 0..TILE_TEXELS {
                match (a.idx[k] != NONE, b.idx[k] != NONE) {
                    (true, true) => {
                        both += 1;
                        same_point += (a.idx[k] == b.idx[k]) as usize;
                        // Inside the grid (the place of a texel beyond its edge is clamped onto the edge).
                        let (i, j) = (a.idx[k] as usize % nx, a.idx[k] as usize / nx);
                        if i == 0 || j == 0 || i + 1 == nx || j + 1 == ny {
                            near_w += 1;
                            near_s += 1;
                            continue;
                        }
                        near_w += (miss(a, k) < 0.02) as usize;
                        near_s += (miss(b, k) < 0.02) as usize;
                    }
                    (false, false) => {}
                    _ => only += 1,
                }
            }
        }
        assert!(both > 10_000, "{both}");
        assert!(near_w as f64 / both as f64 > 0.995, "walk: {near_w} of {both} texels placed within 0.02 of a cell");
        assert!(near_w as f64 >= 0.999 * near_s as f64, "walk {near_w} placed well, search {near_s}");
        assert!(same_point as f64 / both as f64 > 0.95, "{same_point} of {both} share the nearest point");
        assert!((only as f64) < 0.002 * both as f64, "{only} texels on one map only");
    }

    /// A 2.2 km hex-like mesh (a jittered triangular lattice) kept on a 0.012-degree grid as the store keeps it
    /// (`--remap cells`: each point its nearest cell's value; here the cell's number), drawn at level 7 (0.3 km
    /// texels). Read as before (bilinear) a cell shows several values and most texels hold no cell's value at all;
    /// read through its cells, every texel holds exactly its own cell's value, and every cell one value.
    #[test]
    fn a_cells_map_reads_every_texel_at_its_own_cell() {
        let d_km = 2.2f64;
        let (dlat, dlon) = (d_km / 111.19, d_km / (111.19 * 34.5f64.to_radians().cos()));
        let (mut clat, mut clon) = (Vec::new(), Vec::new());
        let mut seed = 12345u64;
        let mut jitter = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.3
        };
        let rows = (1.2 / (dlat * 0.866)) as usize;
        let cols = (1.2 / dlon) as usize;
        for r in 0..rows {
            for c in 0..cols {
                let shift = if r % 2 == 1 { 0.5 } else { 0.0 };
                clat.push(33.9 + r as f64 * dlat * 0.866 + jitter() * dlat);
                clon.push(-120.6 + (c as f64 + shift) * dlon + jitter() * dlon);
            }
        }
        let cells = MeshCells::new(&clat, &clon, vec![d_km as f32; clat.len()]);
        let (nx, ny) = (76usize, 76usize);
        let (mut lat, mut lon, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..ny {
            for i in 0..nx {
                let (a, o) = (34.05 + j as f64 * 0.012, -120.45 + i as f64 * 0.012);
                lat.push(a as f32);
                lon.push(o as f32);
                vals.push(cells.tree.nearest(vec_of(a as f32 as f64, o as f32 as f64)).0 as f32);
            }
        }
        let before = TexelMap::build(nx, ny, &lat, &lon, 7..=7);
        let (after, stats) = TexelMap::build_cells(nx, ny, &lat, &lon, 7..=7, &cells);
        assert!(after.cells && !before.cells);
        // (texels inside the box, texels holding their own cell's value, cells showing more than one value)
        let measure = |m: &TexelMap| {
            let mut per_cell: std::collections::HashMap<u32, HashSet<u32>> = std::collections::HashMap::new();
            let (mut n, mut own) = (0usize, 0usize);
            for t in &m.tiles {
                for k in 0..TILE_TEXELS {
                    if t.idx[k] == NONE {
                        continue;
                    }
                    let (gx, gy) = (t.id.x as usize * TILE + k % TILE, t.id.y as usize * TILE + k / TILE);
                    let c = texel_centre(t.id.face as usize, gx, gy, t.id.level);
                    let (a, o) = crate::cube::lat_lon_of(c);
                    if !(34.2..=34.8).contains(&a) || !(-120.3..=-119.7).contains(&o) {
                        continue;
                    }
                    let cell = cells.tree.nearest(c).0;
                    let v = sample(&vals, t, k, nx, false);
                    n += 1;
                    own += (v == cell as f32) as usize;
                    per_cell.entry(cell).or_default().insert(v.to_bits());
                }
            }
            (n, own, per_cell.values().filter(|s| s.len() > 1).count(), per_cell.len())
        };
        let (n0, own0, mixed0, cells0) = measure(&before);
        let (n1, own1, mixed1, cells1) = measure(&after);
        eprintln!("CELLS-TEST bilinear: {own0} of {n0} texels at their own cell's value, {mixed0} of {cells0} cells with more than one value; cells map: {own1} of {n1}, {mixed1} of {cells1}");
        assert!(n1 > 40_000 && n0 == n1, "{n0} {n1}");
        // Before: the defect this map removes.
        assert!((own0 as f64) < 0.9 * n0 as f64, "bilinear: {own0} of {n0} texels at their own cell's value");
        assert!(mixed0 * 2 > cells0, "bilinear: {mixed0} of {cells0} cells show more than one value");
        // After: every texel its own cell's value, every cell one value.
        assert_eq!(own1, n1, "cells map: {own1} of {n1} texels at their own cell's value");
        assert_eq!(mixed1, 0, "cells map: {mixed1} of {cells1} cells show more than one value");
        assert_eq!(stats.texels_cell_smaller, 0);
        assert!(stats.texels_by_cell > 40_000, "{stats:?}");
        // A cell smaller than the texel is read from the grid as before (level 2: 9.8 km texels over 2.2 km cells).
        let (coarse, cstats) = TexelMap::build_cells(nx, ny, &lat, &lon, 2..=2, &cells);
        assert_eq!(cstats.texels_by_cell, 0, "{cstats:?}");
        assert!(coarse.tiles.iter().all(|t| t.near.iter().all(|&b| b == 0)));
        // The map survives the disk.
        let path = std::env::temp_dir().join(format!("wxm-cells-{}.bin", std::process::id()));
        after.save(&path).unwrap();
        let back = TexelMap::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert!(back.cells);
        assert_eq!(measure(&back), (n1, own1, mixed1, cells1));
        // A map cut short is an error, not a panic.
        let cut = std::env::temp_dir().join(format!("wxm-cut-{}.bin", std::process::id()));
        after.save(&cut).unwrap();
        let full = std::fs::read(&cut).unwrap();
        std::fs::write(&cut, &full[..full.len() / 2]).unwrap();
        assert!(TexelMap::load(&cut).is_err());
        std::fs::remove_file(&cut).ok();
    }

    /// The same 2.2 km mesh and grid, drawn where a texel is about as large as a cell (level 5, 1.2 km texels) and
    /// larger (level 4, 2.4 km): every cell that is alone in the texel at its centre finds its own value there, also
    /// the cells whose centre texel has its own centre in a neighbour (which the texel-centre rule alone gave away).
    #[test]
    fn a_cells_map_gives_each_cell_the_texel_at_its_centre() {
        let d_km = 2.2f64;
        let (dlat, dlon) = (d_km / 111.19, d_km / (111.19 * 34.5f64.to_radians().cos()));
        let (mut clat, mut clon) = (Vec::new(), Vec::new());
        let mut seed = 12345u64;
        let mut jitter = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.3
        };
        let rows = (1.2 / (dlat * 0.866)) as usize;
        let cols = (1.2 / dlon) as usize;
        for r in 0..rows {
            for c in 0..cols {
                let shift = if r % 2 == 1 { 0.5 } else { 0.0 };
                clat.push(33.9 + r as f64 * dlat * 0.866 + jitter() * dlat);
                clon.push(-120.6 + (c as f64 + shift) * dlon + jitter() * dlon);
            }
        }
        let cells = MeshCells::new(&clat, &clon, vec![d_km as f32; clat.len()]);
        let (nx, ny) = (76usize, 76usize);
        let (mut lat, mut lon, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        let mut owned = vec![false; cells.n];
        for j in 0..ny {
            for i in 0..nx {
                let (a, o) = (34.05 + j as f64 * 0.012, -120.45 + i as f64 * 0.012);
                lat.push(a as f32);
                lon.push(o as f32);
                let c = cells.tree.nearest(vec_of(a as f32 as f64, o as f32 as f64)).0;
                owned[c as usize] = true;
                vals.push(c as f32);
            }
        }
        for level in [5u8, 4u8] {
            let (map, stats) = TexelMap::build_cells(nx, ny, &lat, &lon, level..=level, &cells);
            let mut centres: HashMap<(usize, usize, usize), u32> = HashMap::new();
            for c in 0..cells.n {
                let f = face_of(cells.centre[c]);
                let (gx, gy) = texel_of(f, cells.centre[c], level);
                *centres.entry((f, gx, gy)).or_default() += 1;
            }
            // (cells alone in their centre texel, those reading their own value there, those the texel-centre rule missed)
            let (mut alone, mut own, mut missed_before) = (0usize, 0usize, 0usize);
            for c in 0..cells.n {
                if !owned[c] {
                    continue;
                }
                let f = face_of(cells.centre[c]);
                let (gx, gy) = texel_of(f, cells.centre[c], level);
                let Some(t) = map.tiles.iter().find(|t| t.id.level == level && t.id.face as usize == f && t.id.x as usize == gx / TILE && t.id.y as usize == gy / TILE) else {
                    continue;
                };
                let k = (gy % TILE) * TILE + gx % TILE;
                if t.idx[k] == NONE || centres[&(f, gx, gy)] > 1 {
                    continue;
                }
                alone += 1;
                let by_texel_centre = cells.tree.nearest(texel_centre(f, gx, gy, level)).0 as usize;
                if by_texel_centre != c || (d_km as f64) < texel_km(level) {
                    missed_before += 1;
                }
                if t.near[k] == 1 && vals[t.idx[k] as usize] as usize == c {
                    own += 1;
                }
            }
            eprintln!("CENTRE-TEST level {level}: {own} of {alone} cells alone in their centre texel read their own value there; the texel-centre rule alone missed {missed_before}; {} texels given to the cell whose centre they hold", stats.texels_cell_centre);
            assert!(alone > 500, "level {level}: only {alone} cells to judge");
            assert_eq!(own, alone, "level {level}: {own} of {alone} cells read their own value at their centre");
            // At level 5 a texel is half a cell: the texel at a cell's centre has its own centre in that cell already.
            // At level 4 the texel is larger than the cell, and the texel-centre rule read every one from the grid.
            if level == 4 {
                assert!(missed_before > 500, "level 4: the texel-centre rule missed only {missed_before} cells");
                assert!(stats.texels_cell_centre >= missed_before);
            }
        }
    }
}

#[cfg(test)]
mod between_tests {
    use super::*;

    /// A texel of a cells map is read at its cell's point for a fill (the cell's own value) and between the four grid
    /// points around it for a contour plane. Fails before: no such reader (a contour plane was read cell by cell).
    #[test]
    fn a_contour_plane_is_read_between_points_on_a_cells_map() {
        let values = [0.0f32, 10.0, 20.0, 30.0];
        let t = TileMap {
            id: TileId { level: 0, face: 0, x: 0, y: 0 },
            idx: vec![3, NONE],
            corner: vec![0, 0],
            fx: vec![128, 0],
            fy: vec![128, 0],
            edge: vec![255, 0],
            near: vec![1, 0],
        };
        assert_eq!(sample(&values, &t, 0, 2, false), 30.0, "the fill: the cell's own value");
        let v = sample_between(&values, &t, 0, 2);
        assert!((v - 15.06).abs() < 0.01, "between the points: {v}");
        assert!(sample_between(&values, &t, 1, 2).is_nan(), "off the grid");
        let with_hole = [0.0f32, f32::NAN, 20.0, 30.0];
        assert_eq!(sample_between(&with_hole, &t, 0, 2), 30.0, "the nearest point where a corner holds nothing");
    }
}
