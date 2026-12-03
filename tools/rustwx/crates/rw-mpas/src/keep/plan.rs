//! The store's view plan and drawing, in Rust: `hexcore.store_record.plan_views` and `_drawing` (with
//! `hexcore.fine_regions`) ported value for value, so a store starts in seconds instead of minutes of single-core
//! Python (112.7 s on the 705,794-cell variable mesh, 134 s at 15 km).
//!
//! Every step is the Python's, in its order: the same spacing formula, numpy's percentile, the same window bounds
//! rounded as Python's `round(x, 4)` rounds (correctly rounded, half to even, as Rust's `{:.4}` is), the same
//! connected regions (numpy's min-label propagation, step for step), the same notes word for word. The proof is
//! `views.json` and `drawing.json` equal to the Python's as parsed JSON on the real meshes (BUILD-A.md).

use std::path::Path;

use serde_json::{json, Map, Value};

use super::KeepError;

const EARTH_KM: f64 = 6371.229;
const KM_PER_DEG: f64 = EARTH_KM * std::f64::consts::PI / 180.0;
const UNIT: f64 = 1e-4;
const MARGIN_POINTS: i64 = 4;
const TIER_STEP: f64 = 2.0;
const CORE_FACTOR: f64 = 1.25;
const SIDE_LIMIT: i64 = 2000;
const POINT_LIMIT: i64 = 25_000_000;
const MIN_TIER_CELLS: usize = 40;
const COVER_FACTOR: f64 = 1.1;
const MAX_FILL_VIEWS: usize = 12;
const REFINE_GLOBE_SHARE: f64 = 0.25;
const FILL_VIEW_OVERHEAD_POINTS: i64 = 250_000;
const GLOBE_SPACINGS: &[f64] = &[
    1.0, 0.9, 0.75, 0.72, 0.6, 0.5, 0.45, 0.4, 0.375, 0.36, 0.3, 0.25, 0.24, 0.2, 0.18, 0.15, 0.125, 0.12, 0.1,
    0.09, 0.08, 0.075, 0.072, 0.06, 0.05, 0.045, 0.04, 0.036, 0.03, 0.025, 0.024, 0.02,
];
const RAD2DEG: f64 = 180.0 / std::f64::consts::PI;

// ------------------------------------------------------------------------------------------------ the mesh arrays

/// What the planner, the drawing and the cell files read from the mesh, once.
pub struct MeshArrays {
    pub n: usize,
    pub lat_rad: Vec<f64>,
    pub lon_rad: Vec<f64>,
    pub area: Vec<f64>,
    pub radius: f64,
    /// `cellsOnCell` as stored (one-based), `n * max_edges`.
    pub cells_on_cell: Vec<i64>,
    pub max_edges: usize,
    pub n_edges: Vec<i64>,
    pub bdy_any: bool,
    pub spacing_km: Vec<f64>,
    pub lat_deg: Vec<f64>,
    pub lon_deg: Vec<f64>,
}

fn read_ints(file: &netcrust::File, name: &str) -> Result<Vec<i64>, KeepError> {
    Ok(file
        .read_f64(name)
        .map_err(|e| KeepError::Refusal(format!("mesh {name}: {e}")))?
        .into_iter()
        .map(|v| v as i64)
        .collect())
}

impl MeshArrays {
    pub fn read(mesh: &Path) -> Result<MeshArrays, KeepError> {
        let file = netcrust::File::open(mesh).map_err(|e| KeepError::Refusal(format!("{}: {e}", mesh.display())))?;
        let f64s = |name: &str| -> Result<Vec<f64>, KeepError> {
            file.read_f64(name).map_err(|e| KeepError::Refusal(format!("mesh {name}: {e}")))
        };
        let lat_rad = f64s("latCell")?;
        let lon_rad = f64s("lonCell")?;
        let area = f64s("areaCell")?;
        let n = lat_rad.len();
        let mut radius = file.attribute("sphere_radius").and_then(|a| a.as_f64()).unwrap_or(1.0);
        if !(radius > 0.0) {
            radius = 1.0;
        }
        let cells_on_cell = read_ints(&file, "cellsOnCell")?;
        let n_edges = read_ints(&file, "nEdgesOnCell")?;
        if lon_rad.len() != n || area.len() != n || n_edges.len() != n || n == 0 || cells_on_cell.len() % n != 0 {
            return Err(KeepError::Refusal(format!("mesh {} arrays disagree in length", mesh.display())));
        }
        let max_edges = cells_on_cell.len() / n;
        let bdy_any = file.variable("bdyMaskCell").is_some()
            && f64s("bdyMaskCell")?.iter().any(|v| *v != 0.0);
        let rr = radius * radius;
        let sqrt3 = 3.0f64.sqrt();
        let spacing_km = area.iter().map(|a| (2.0 * (a / rr) / sqrt3).sqrt() * EARTH_KM).collect();
        let lat_deg = lat_rad.iter().map(|v| v * RAD2DEG).collect();
        let lon_deg = lon_rad.iter().map(|v| py_mod(v * RAD2DEG + 180.0, 360.0) - 180.0).collect();
        Ok(MeshArrays {
            n,
            lat_rad,
            lon_rad,
            area,
            radius,
            cells_on_cell,
            max_edges,
            n_edges,
            bdy_any,
            spacing_km,
            lat_deg,
            lon_deg,
        })
    }

    /// `plan_views`'s own test: a mesh whose `bdyMaskCell` marks any cell is limited-area.
    pub fn limited_area(&self) -> bool {
        self.bdy_any
    }

    /// `store_record.mesh_cells_bytes`: `RWCELLS1`, the cell count (u64), latitudes then longitudes (f64 degrees),
    /// spacings (f32 km), little endian.
    pub fn mesh_cells_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.n * 20);
        out.extend_from_slice(b"RWCELLS1");
        out.extend_from_slice(&(self.n as u64).to_le_bytes());
        for v in &self.lat_deg {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.lon_deg {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.spacing_km {
            out.extend_from_slice(&(*v as f32).to_le_bytes());
        }
        out
    }

    /// Whether every refined cell's refined neighbour lists it among its own neighbours.
    fn neighbours_mutual(&self, refined: &[bool]) -> bool {
        use rayon::prelude::*;
        (0..self.n).into_par_iter().all(|i| {
            !refined[i]
                || (0..self.max_edges).all(|s| match self.neighbour(i, s) {
                    Some(j) if refined[j] => (0..self.max_edges).any(|t| self.neighbour(j, t) == Some(i)),
                    _ => true,
                })
        })
    }

    /// The zero-based neighbours of cell `i` (its first `nEdgesOnCell` slots), as `_components` reads them.
    fn neighbour(&self, i: usize, slot: usize) -> Option<usize> {
        if slot as i64 >= self.n_edges[i] {
            return None;
        }
        let c = self.cells_on_cell[i * self.max_edges + slot] - 1;
        (c >= 0 && (c as usize) < self.n).then_some(c as usize)
    }
}

// ----------------------------------------------------------------------------------------- Python's arithmetic

/// numpy's float `mod`: fmod, moved to the sign of the divisor, +0 for an exact multiple.
pub(crate) fn py_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m + b
        } else {
            m
        }
    } else {
        0.0f64.copysign(b)
    }
}

/// Python's `round(x, digits)`: the nearest double to `x` correctly rounded to `digits` decimals, half to even.
pub(crate) fn py_round(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.digits$}").parse().unwrap_or(x)
}

/// Python's `repr` of a float (`0.4`, `1.0`, `1e-05`).
pub(crate) fn py_repr(x: f64) -> String {
    if x.is_finite() && x == x.trunc() && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        let text = format!("{x}");
        let a = x.abs();
        if a != 0.0 && (a < 1e-4 || a >= 1e16) {
            // Python switches to exponent form; the shortest digits are Rust's `{:e}`.
            let e = format!("{x:e}");
            let (mantissa, exponent) = e.split_once('e').unwrap_or((&e, "0"));
            let exponent: i32 = exponent.parse().unwrap_or(0);
            return format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs());
        }
        text
    }
}

/// Python's `f"{n:,}"`.
pub(crate) fn thousands(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if n < 0 {
        format!("-{out}")
    } else {
        out
    }
}

/// `np.percentile(values, q)` (method `linear`, numpy 1.22 and later).
pub(crate) fn percentile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let quantile = q / 100.0;
    let virtual_index = (n as f64 - 1.0) * quantile;
    let previous = virtual_index.floor().clamp(0.0, n as f64 - 1.0);
    let next = (previous + 1.0).min(n as f64 - 1.0);
    let gamma = virtual_index - previous;
    let a = sorted[previous as usize];
    let b = sorted[next as usize];
    let diff = b - a;
    if gamma >= 0.5 {
        b - diff * (1.0 - gamma)
    } else {
        a + diff * gamma
    }
}

fn units_of(km: f64) -> i64 {
    ((km / KM_PER_DEG / UNIT + 1e-9).floor() as i64).max(1)
}

fn spacing_text(km: f64) -> String {
    let text = if km < 10.0 { format!("{km:.1}") } else { format!("{km:.0}") };
    text.replace('.', "p") + "km"
}

fn lon_interval(lon: &[f64]) -> (f64, f64) {
    let mut values: Vec<f64> = lon.iter().map(|v| py_mod(v + 180.0, 360.0) - 180.0).collect();
    values.sort_by(|a, b| a.total_cmp(b));
    if values.len() == 1 {
        return (values[0], values[0]);
    }
    let n = values.len();
    let mut widest = 0usize;
    let mut best = f64::NEG_INFINITY;
    for i in 0..n {
        let next = if i + 1 < n { values[i + 1] } else { values[0] + 360.0 };
        let gap = next - values[i];
        if gap > best {
            best = gap;
            widest = i;
        }
    }
    let west = values[(widest + 1) % n];
    let mut east = values[widest];
    if east < west {
        east += 360.0;
    }
    (west, east)
}

// ------------------------------------------------------------------------------------------------- the grids

#[derive(Clone, Debug)]
struct Grid {
    south: f64,
    north: f64,
    west: f64,
    east: f64,
    spacing_deg: f64,
    units: i64,
    nx: i64,
    ny: i64,
    points: i64,
    window: String,
    inside: [f64; 4],
}

fn grid_window(south: f64, north: f64, west: f64, east: f64, units: i64) -> Grid {
    let step = units as f64 * UNIT;
    let k_south = ((-90.0 / step - 1e-9).ceil() as i64).max((south / step + 1e-9).floor() as i64);
    let mut k_north = ((90.0 / step + 1e-9).floor() as i64).min((north / step - 1e-9).ceil() as i64);
    k_north = k_north.max(k_south + 1);
    let k_west = (west / step + 1e-9).floor() as i64;
    let mut k_east = ((east / step - 1e-9).ceil() as i64).max(k_west + 1);
    let whole = (360.0 / step).round_ties_even() as i64;
    if k_east - k_west >= whole {
        k_east = k_west + whole - 1;
    }
    let deg = |k: i64| py_round((k * units) as f64 * UNIT, 4);
    let (south, north, west, east) = (deg(k_south), deg(k_north), deg(k_west), deg(k_east));
    let (nx, ny) = (k_east - k_west + 1, k_north - k_south + 1);
    Grid {
        south,
        north,
        west,
        east,
        spacing_deg: py_round(step, 4),
        units,
        nx,
        ny,
        points: nx * ny,
        window: format!("latlon:{south:.4},{north:.4},{west:.4},{east:.4},{step:.4}"),
        inside: [west, east, south, north],
    }
}

fn tiles(grid: &Grid, margin_deg: f64) -> Vec<Grid> {
    let units = grid.units;
    let cols = ((grid.nx as f64 / (SIDE_LIMIT - 2 * MARGIN_POINTS) as f64).ceil() as i64).max(1);
    let rows = ((grid.ny as f64 / (SIDE_LIMIT - 2 * MARGIN_POINTS) as f64).ceil() as i64).max(1);
    if cols == 1 && rows == 1 {
        let mut one = grid.clone();
        one.inside = [grid.west, grid.east, grid.south, grid.north];
        return vec![one];
    }
    let width = (grid.east - grid.west) / cols as f64;
    let height = (grid.north - grid.south) / rows as f64;
    let mut out = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let w0 = grid.west + c as f64 * width;
            let s0 = grid.south + r as f64 * height;
            let mut tile = grid_window(
                (s0 - margin_deg).max(-90.0),
                (s0 + height + margin_deg).min(90.0),
                w0 - margin_deg,
                w0 + width + margin_deg,
                units,
            );
            tile.inside = [py_round(w0, 6), py_round(w0 + width, 6), py_round(s0, 6), py_round(s0 + height, 6)];
            out.push(tile);
        }
    }
    out
}

#[derive(Clone, Debug)]
struct View {
    name: String,
    role: &'static str,
    grid: Grid,
    /// The parent grid's spacing (degrees): `spacing_km` is of the grid before it was cut into tiles.
    parent_spacing_deg: f64,
    extra: Vec<(&'static str, Value)>,
}

impl View {
    fn json(&self) -> Value {
        let g = &self.grid;
        let mut m = Map::new();
        m.insert("name".into(), json!(self.name));
        m.insert("role".into(), json!(self.role));
        m.insert("spacing_km".into(), json!(py_round(self.parent_spacing_deg * KM_PER_DEG, 3)));
        m.insert("margin_points".into(), json!(MARGIN_POINTS));
        m.insert("south".into(), json!(g.south));
        m.insert("north".into(), json!(g.north));
        m.insert("west".into(), json!(g.west));
        m.insert("east".into(), json!(g.east));
        m.insert("spacing_deg".into(), json!(g.spacing_deg));
        m.insert("units".into(), json!(g.units));
        m.insert("nx".into(), json!(g.nx));
        m.insert("ny".into(), json!(g.ny));
        m.insert("points".into(), json!(g.points));
        m.insert("window".into(), json!(g.window));
        m.insert("inside".into(), json!(g.inside.to_vec()));
        for (k, v) in &self.extra {
            m.insert((*k).into(), v.clone());
        }
        Value::Object(m)
    }
}

struct Planner<'a> {
    mesh: &'a MeshArrays,
    views: Vec<View>,
    notes: Vec<String>,
}

impl Planner<'_> {
    fn add(&mut self, name: &str, grid: Grid, role: &'static str, extra: Vec<(&'static str, Value)>) -> Result<(), KeepError> {
        let margin_deg = MARGIN_POINTS as f64 * grid.spacing_deg;
        let cut = tiles(&grid, margin_deg);
        for (index, tile) in cut.iter().enumerate() {
            let view = if cut.len() == 1 { name.to_string() } else { format!("{name}-{}", index + 1) };
            if tile.points > POINT_LIMIT {
                return Err(KeepError::Refusal(format!(
                    "view {view} would hold {} points, over the store's {} a grid",
                    thousands(tile.points),
                    thousands(POINT_LIMIT)
                )));
            }
            self.views.push(View {
                name: view,
                role,
                grid: tile.clone(),
                parent_spacing_deg: grid.spacing_deg,
                extra: extra.clone(),
            });
        }
        if cut.len() > 1 {
            self.notes.push(format!(
                "{name}: {} x {} points is over the converter's {SIDE_LIMIT} a side, so it is kept as {} overlapping tiles",
                grid.nx,
                grid.ny,
                cut.len()
            ));
        }
        Ok(())
    }

    fn sort_coarsest_first(&mut self) {
        // Python's sort(key=-spacing_deg) is stable.
        self.views.sort_by(|a, b| b.grid.spacing_deg.total_cmp(&a.grid.spacing_deg));
    }
}

/// `fine_regions._components`: numpy's min-label propagation with pointer jumping, step for step. Labels are the
/// lowest cell index of each region of `refined` cells joined through `cellsOnCell`; -1 elsewhere.
pub(crate) fn components(refined: &[bool], mesh: &MeshArrays) -> Vec<i64> {
    // When every refined cell's refined neighbour names it back (every MPAS mesh), the propagation's fixpoint is the
    // lowest index of each connected region: labels only fall, stay inside their region, and at the fixpoint a
    // cell's label is its neighbours' and the lowest cell's own index. A union-find gives that in one pass. A mesh
    // whose neighbour lists are not mutual takes numpy's own iteration, step for step.
    if mesh.neighbours_mutual(refined) {
        return components_union(refined, mesh);
    }
    components_propagated(refined, mesh)
}

fn components_union(refined: &[bool], mesh: &MeshArrays) -> Vec<i64> {
    let n = refined.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for i in 0..n {
        if !refined[i] {
            continue;
        }
        for slot in 0..mesh.max_edges {
            if let Some(j) = mesh.neighbour(i, slot) {
                if refined[j] {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                    if a != b {
                        // the lower index is the root, so a root is its region's lowest cell
                        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                        parent[hi] = lo;
                    }
                }
            }
        }
    }
    (0..n).map(|i| if refined[i] { find(&mut parent, i) as i64 } else { -1 }).collect()
}

fn components_propagated(refined: &[bool], mesh: &MeshArrays) -> Vec<i64> {
    use rayon::prelude::*;
    let count = refined.len();
    let c = count as i64;
    let mut labels: Vec<i64> = (0..count).map(|i| if refined[i] { i as i64 } else { c }).collect();
    loop {
        // padded[:count] = labels; padded[count] = count
        let step: Vec<i64> = (0..count)
            .into_par_iter()
            .map(|i| {
                if !refined[i] {
                    return c;
                }
                let mut low = c;
                for slot in 0..mesh.max_edges {
                    let v = match mesh.neighbour(i, slot) {
                        Some(j) => labels[j],
                        None => c,
                    };
                    low = low.min(v);
                }
                labels[i].min(low)
            })
            .collect();
        let mut lowest = step;
        for _ in 0..4 {
            let prev = lowest.clone();
            lowest = (0..count)
                .into_par_iter()
                .map(|i| if refined[i] { prev[(prev[i].min(c - 1)) as usize] } else { c })
                .collect();
        }
        if lowest == labels {
            break;
        }
        labels = lowest;
    }
    labels.iter().zip(refined).map(|(&l, &r)| if r { l } else { -1 }).collect()
}

/// The regions of `labels` (>= 0), in ascending label order (numpy's `unique`), each its cells in ascending order.
fn groups_of(labels: &[i64]) -> Vec<Vec<usize>> {
    let mut by: std::collections::BTreeMap<i64, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, &l) in labels.iter().enumerate() {
        if l >= 0 {
            by.entry(l).or_default().push(i);
        }
    }
    by.into_values().collect()
}

fn min_of(values: &[f64], members: &[usize]) -> f64 {
    members.iter().map(|&i| values[i]).fold(f64::INFINITY, f64::min)
}

fn max_of(values: &[f64], members: &[usize]) -> f64 {
    members.iter().map(|&i| values[i]).fold(f64::NEG_INFINITY, f64::max)
}

fn held_by(view: &View, lat: f64, lon: f64) -> bool {
    let [w, e, s, n] = view.grid.inside;
    if e - w >= 359.0 {
        return lat >= s && lat <= n;
    }
    lat >= s && lat <= n && w + py_mod(lon - w, 360.0) <= e
}

fn read_spacing(views: &[View], mesh: &MeshArrays) -> Vec<f64> {
    use rayon::prelude::*;
    let mut order: Vec<&View> = views.iter().collect();
    order.sort_by(|a, b| a.grid.spacing_deg.total_cmp(&b.grid.spacing_deg));
    (0..mesh.n)
        .into_par_iter()
        .map(|i| {
            for view in &order {
                if held_by(view, mesh.lat_deg[i], mesh.lon_deg[i]) {
                    return view.grid.spacing_deg * KM_PER_DEG;
                }
            }
            f64::NAN
        })
        .collect()
}

fn ratio_of(views: &[View], mesh: &MeshArrays) -> Vec<f64> {
    read_spacing(views, mesh).iter().zip(&mesh.spacing_km).map(|(r, s)| r / s).collect()
}

fn nanmax(values: &[f64]) -> f64 {
    values.iter().copied().filter(|v| !v.is_nan()).fold(f64::NEG_INFINITY, f64::max)
}

fn coverage(views: &[View], mesh: &MeshArrays) -> Value {
    let ratio = ratio_of(views, mesh);
    let held = ratio.iter().filter(|v| v.is_finite()).count();
    let worst = if held > 0 { json!(py_round(nanmax(&ratio), 3)) } else { Value::Null };
    json!({
        "cells": ratio.len(),
        "cells_held": held,
        "cells_read_coarser_than_factor": ratio.iter().filter(|v| **v > COVER_FACTOR).count(),
        "factor": COVER_FACTOR,
        "worst_ratio": worst,
    })
}

fn fill_points(members: &[usize], mesh: &MeshArrays) -> i64 {
    let step = units_of(min_of(&mesh.spacing_km, members)) as f64 * UNIT;
    let pad = MARGIN_POINTS as f64 * step + max_of(&mesh.spacing_km, members) / KM_PER_DEG;
    let lons: Vec<f64> = members.iter().map(|&i| mesh.lon_deg[i]).collect();
    let (mut west, mut east) = lon_interval(&lons);
    if east - west > 300.0 {
        west = -180.0;
        east = 180.0;
    }
    let rows = ((max_of(&mesh.lat_deg, members) + pad).min(90.0) - (min_of(&mesh.lat_deg, members) - pad).max(-90.0))
        / step;
    ((rows + 1.0) * ((east - west + 2.0 * pad) / step + 1.0)) as i64
}

fn overlaps(inside: [f64; 4], bx: [f64; 4]) -> bool {
    let [w, e, s, n] = inside;
    let [bw, be, bs, bn] = bx;
    if n < bs || s > bn {
        return false;
    }
    if e - w >= 359.0 || be - bw >= 359.0 {
        return true;
    }
    for shift in [-360.0, 0.0, 360.0] {
        if w + shift <= be && e + shift >= bw {
            return true;
        }
    }
    false
}

fn merged_boxes(groups: Vec<Vec<usize>>, mesh: &MeshArrays) -> Vec<Vec<usize>> {
    struct Item {
        members: Vec<usize>,
        s: f64,
        n: f64,
        w: f64,
        e: f64,
    }
    let item = |members: Vec<usize>| {
        let pad = max_of(&mesh.spacing_km, &members) / KM_PER_DEG * 2.0;
        let lons: Vec<f64> = members.iter().map(|&i| mesh.lon_deg[i]).collect();
        let (west, east) = lon_interval(&lons);
        let s = min_of(&mesh.lat_deg, &members) - pad;
        let n = max_of(&mesh.lat_deg, &members) + pad;
        Item { members, s, n, w: west - pad, e: east + pad }
    };
    let mut items: Vec<Item> = groups.into_iter().map(item).collect();
    let mut merged = true;
    while merged && items.len() > 1 {
        merged = false;
        'outer: for i in 0..items.len() {
            for j in i + 1..items.len() {
                let (a, b) = (&items[i], &items[j]);
                if a.n < b.s || b.n < a.s {
                    continue;
                }
                if !overlaps([a.w, a.e, a.s, a.n], [b.w, b.e, b.s, b.n]) {
                    continue;
                }
                let mut members = a.members.clone();
                members.extend_from_slice(&b.members);
                items[i] = item(members);
                items.remove(j);
                merged = true;
                break 'outer;
            }
        }
    }
    items.into_iter().map(|i| i.members).collect()
}

fn globe_spacing_for(want_deg: f64) -> f64 {
    GLOBE_SPACINGS.iter().copied().find(|x| *x <= want_deg + 1e-9).unwrap_or(*GLOBE_SPACINGS.last().unwrap())
}

fn cover_every_cell(p: &mut Planner<'_>) -> Result<(), KeepError> {
    let mesh = p.mesh;
    for round in 0..4 {
        let ratio = ratio_of(&p.views, mesh);
        let coarse: Vec<bool> = ratio.iter().map(|r| !(*r <= COVER_FACTOR)).collect();
        let coarse_count = coarse.iter().filter(|c| **c).count();
        if coarse_count == 0 {
            return Ok(());
        }
        let globes: Vec<&View> = p.views.iter().filter(|v| v.role == "globe").collect();
        let labels = components(&coarse, mesh);
        let groups = groups_of(&labels);
        let boxes = if groups.len() <= 20 * MAX_FILL_VIEWS { merged_boxes(groups, mesh) } else { groups };
        let coarse_cells: Vec<usize> = (0..mesh.n).filter(|&i| coarse[i]).collect();
        let want = min_of(&mesh.spacing_km, &coarse_cells) / KM_PER_DEG;
        let d = globe_spacing_for(want);
        let refine_cost = if globes.is_empty() {
            None
        } else {
            Some(
                (360.0 / d).round_ties_even() as i64 * ((180.0 / d).round_ties_even() as i64 + 1)
                    - globes.iter().map(|v| v.grid.points).sum::<i64>(),
            )
        };
        let fill_cost = if boxes.len() <= MAX_FILL_VIEWS {
            Some(boxes.iter().map(|m| fill_points(m, mesh) + FILL_VIEW_OVERHEAD_POINTS).sum::<i64>())
        } else {
            None
        };
        let coarse_mean = coarse_count as f64 / mesh.n as f64;
        if !globes.is_empty()
            && (fill_cost.is_none() || coarse_mean > REFINE_GLOBE_SHARE || refine_cost.unwrap() <= fill_cost.unwrap())
        {
            let finest_globe = globes.iter().map(|v| v.grid.spacing_deg).fold(f64::INFINITY, f64::min);
            if d >= finest_globe {
                break;
            }
            p.views.retain(|v| v.role != "globe");
            let units = (d / UNIT).round_ties_even() as i64;
            p.add("global", grid_window(-90.0, 90.0, -180.0, 180.0 - d, units), "globe", vec![("wraps", json!(true))])?;
            p.notes.push(format!(
                "the globe is kept at {} degrees, not at the mesh's background spacing: {} cells in {} patches \
                 outside the tiers are finer than that",
                py_repr(d),
                thousands(coarse_count as i64),
                boxes.len()
            ));
            continue;
        }
        let n_boxes = boxes.len();
        for (number, members) in boxes.into_iter().enumerate() {
            let number = number + 1;
            let grid_km = min_of(&mesh.spacing_km, &members);
            let mut units = units_of(grid_km);
            let abs_lat_max = members.iter().map(|&i| mesh.lat_deg[i].abs()).fold(f64::NEG_INFINITY, f64::max);
            if abs_lat_max > 90.0 - 2.0 * units as f64 * UNIT {
                let d = globe_spacing_for(grid_km / KM_PER_DEG);
                units = (d / UNIT).round_ties_even() as i64;
            }
            let pad = (MARGIN_POINTS * units) as f64 * UNIT + max_of(&mesh.spacing_km, &members) / KM_PER_DEG;
            let lons: Vec<f64> = members.iter().map(|&i| mesh.lon_deg[i]).collect();
            let (mut west, mut east) = lon_interval(&lons);
            if east - west > 300.0 {
                west = -180.0;
                east = 180.0 - units as f64 * UNIT;
            }
            let grid = grid_window(
                min_of(&mesh.lat_deg, &members) - pad,
                max_of(&mesh.lat_deg, &members) + pad,
                west - pad,
                east + pad,
                units,
            );
            let name = format!("fill-{}-{}-{number}", spacing_text(grid_km), round + 1);
            p.add(&name, grid, "fill", vec![("cells", json!(members.len()))])?;
        }
        p.notes.push(format!(
            "{n_boxes} fill views for {} cells the tiers left to a coarser grid",
            thousands(coarse_count as i64)
        ));
    }
    let ratio = ratio_of(&p.views, mesh);
    let left = ratio.iter().filter(|r| !(**r <= COVER_FACTOR)).count();
    if left > 0 {
        p.notes.push(format!(
            "{} cells are still read from a grid more than {}x coarser than they are (worst {:.2}x)",
            thousands(left as i64),
            py_repr(COVER_FACTOR),
            nanmax(&ratio)
        ));
    }
    Ok(())
}

/// `store_record.plan_views` (with `plan["cells"]`): the store's views of the mesh.
pub fn plan_views(mesh: &MeshArrays, limited_area: bool) -> Result<Value, KeepError> {
    let finest = mesh.spacing_km.iter().copied().fold(f64::INFINITY, f64::min);
    let background = percentile(&mesh.spacing_km, 99.0);
    let mut p = Planner { mesh, views: Vec::new(), notes: Vec::new() };
    let mut tiers: Vec<Value> = Vec::new();
    let all: Vec<usize> = (0..mesh.n).collect();
    let finish = |p: &Planner<'_>, tiers: Vec<Value>, coverage: Option<Value>| -> Value {
        let mut m = Map::new();
        m.insert("views".into(), Value::Array(p.views.iter().map(View::json).collect()));
        m.insert("finest_km".into(), json!(py_round(finest, 3)));
        m.insert("background_km".into(), json!(py_round(background, 3)));
        m.insert("tiers".into(), Value::Array(tiers));
        m.insert("notes".into(), json!(p.notes));
        if let Some(c) = coverage {
            m.insert("coverage".into(), c);
        }
        m.insert("cells".into(), json!(mesh.n));
        Value::Object(m)
    };
    if !limited_area {
        let d = globe_spacing_for(background / KM_PER_DEG);
        let units = (d / UNIT).round_ties_even() as i64;
        let globe = grid_window(-90.0, 90.0, -180.0, 180.0 - d, units);
        p.add("global", globe, "globe", vec![("wraps", json!(true))])?;
    } else {
        let (west, east) = lon_interval(&mesh.lon_deg);
        let units = units_of(finest);
        let pad = (MARGIN_POINTS * units) as f64 * UNIT;
        let grid = grid_window(
            min_of(&mesh.lat_deg, &all) - pad,
            max_of(&mesh.lat_deg, &all) + pad,
            west - pad,
            east + pad,
            units,
        );
        p.add(
            "domain",
            grid,
            "domain",
            vec![("cells", json!(mesh.n)), ("finest_km", json!(py_round(finest, 3)))],
        )?;
        return Ok(finish(&p, tiers, None));
    }
    if background / finest < CORE_FACTOR * 1.2 {
        p.notes.push(format!("uniform mesh ({finest:.1}-{background:.1} km): the globe is its only view"));
        cover_every_cell(&mut p)?;
        p.sort_coarsest_first();
        let cov = coverage(&p.views, mesh);
        return Ok(finish(&p, tiers, Some(cov)));
    }
    let mut thresholds = Vec::new();
    let mut t = CORE_FACTOR * finest;
    while t < background / CORE_FACTOR {
        thresholds.push(t);
        t *= TIER_STEP;
    }
    let mut previous = 0.0;
    for threshold in thresholds {
        let held: Vec<bool> = mesh.spacing_km.iter().map(|s| *s <= threshold).collect();
        let held_count = held.iter().filter(|h| **h).count();
        let band: Vec<bool> = mesh.spacing_km.iter().zip(&held).map(|(s, h)| *h && *s > previous).collect();
        let labels = components(&held, mesh);
        let mut groups: Vec<Vec<usize>> = groups_of(&labels)
            .into_iter()
            .filter(|m| m.len() >= MIN_TIER_CELLS || m.len() == held_count)
            .collect();
        groups.sort_by(|a, b| b.len().cmp(&a.len()));
        let n_groups = groups.len();
        for (number, members) in groups.iter().enumerate() {
            let number = number + 1;
            let in_band: Vec<usize> = members.iter().copied().filter(|&i| band[i]).collect();
            let grid_km = if !in_band.is_empty() {
                min_of(&mesh.spacing_km, &in_band)
            } else {
                min_of(&mesh.spacing_km, members)
            };
            let units = units_of(grid_km);
            let pad = (MARGIN_POINTS * units) as f64 * UNIT + max_of(&mesh.spacing_km, members) / KM_PER_DEG;
            let lons: Vec<f64> = members.iter().map(|&i| mesh.lon_deg[i]).collect();
            let (west, east) = lon_interval(&lons);
            let grid = grid_window(
                min_of(&mesh.lat_deg, members) - pad,
                max_of(&mesh.lat_deg, members) + pad,
                west - pad,
                east + pad,
                units,
            );
            let name = format!("tier-{}", spacing_text(grid_km))
                + &if n_groups > 1 { format!("-{number}") } else { String::new() };
            if p.views.iter().any(|v| v.grid.window == grid.window) {
                continue;
            }
            tiers.push(json!({
                "name": name,
                "cells_at_or_below_km": py_round(threshold, 3),
                "cells": members.len(),
                "grid_km": py_round(grid_km, 3),
            }));
            p.add(
                &name,
                grid,
                "tier",
                vec![("cells", json!(members.len())), ("cells_at_or_below_km", json!(py_round(threshold, 3)))],
            )?;
        }
        previous = threshold;
    }
    cover_every_cell(&mut p)?;
    p.sort_coarsest_first();
    let cov = coverage(&p.views, mesh);
    Ok(finish(&p, tiers, Some(cov)))
}

// ----------------------------------------------------------------------------------------- the fine regions

const REGION_MARGIN_FRACTION: f64 = 0.15;
const MERGE_GAP_KM: f64 = 75.0;
const MIN_REGION_SHARE: f64 = 0.02;
const MIN_REGION_CELLS: usize = 40;
const GLOBE_CENTRE_MAX_SHARE: f64 = 0.5;

fn unit3(lat: f64, lon: f64) -> [f64; 3] {
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn tangent_axes(lat0: f64, lon0: f64) -> ([f64; 3], [f64; 3]) {
    let east = [-lon0.sin(), lon0.cos(), 0.0];
    let north = [-lat0.sin() * lon0.cos(), -lat0.sin() * lon0.sin(), lat0.cos()];
    (east, north)
}

fn from_tangent(e_km: f64, n_km: f64, lat0: f64, lon0: f64) -> (f64, f64) {
    let centre = unit3(lat0, lon0);
    let (east, north) = tangent_axes(lat0, lon0);
    let (x, y) = (e_km / EARTH_KM, n_km / EARTH_KM);
    let z = (1.0 - x * x - y * y).max(0.0).sqrt();
    let point: Vec<f64> = (0..3).map(|k| centre[k] * z + east[k] * x + north[k] * y).collect();
    (point[2].clamp(-1.0, 1.0).asin(), point[1].atan2(point[0]))
}

struct BoxKm {
    lat: f64,
    lon: f64,
    width_km: f64,
    height_km: f64,
}

fn region_box(xyz: &[[f64; 3]], members: &[usize], spacing_km: &[f64]) -> BoxKm {
    let mut mean = [0.0f64; 3];
    for &i in members {
        for k in 0..3 {
            mean[k] += xyz[i][k];
        }
    }
    let count = members.len() as f64;
    for v in &mut mean {
        *v /= count;
    }
    let norm = (mean[0] * mean[0] + mean[1] * mean[1] + mean[2] * mean[2]).sqrt().max(1e-12);
    for v in &mut mean {
        *v /= norm;
    }
    let mut lat0 = mean[2].clamp(-1.0, 1.0).asin();
    let mut lon0 = mean[1].atan2(mean[0]);
    let extent = |lat0: f64, lon0: f64| {
        let (east, north) = tangent_axes(lat0, lon0);
        let mut e = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
        let mut n = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
        for &i in members {
            let ev = dot3(xyz[i], east) * EARTH_KM;
            let nv = dot3(xyz[i], north) * EARTH_KM;
            e = (e.0.min(ev), e.1.max(ev), e.2.max(ev.abs()));
            n = (n.0.min(nv), n.1.max(nv), n.2.max(nv.abs()));
        }
        (e, n)
    };
    for _ in 0..2 {
        let (e, n) = extent(lat0, lon0);
        let (la, lo) = from_tangent(0.5 * (e.1 + e.0), 0.5 * (n.1 + n.0), lat0, lon0);
        lat0 = la;
        lon0 = lo;
    }
    let (e, n) = extent(lat0, lon0);
    let pad = if members.is_empty() { 0.0 } else { max_of(spacing_km, members) };
    BoxKm {
        lat: lat0 * RAD2DEG,
        lon: py_mod(lon0 * RAD2DEG + 540.0, 360.0) - 180.0,
        width_km: 2.0 * e.2 + pad,
        height_km: 2.0 * n.2 + pad,
    }
}

/// `fine_regions.regions_from_arrays` then `spec_order` with the spec beside the grid.
pub fn mesh_regions(mesh: &MeshArrays, mesh_path: &Path) -> Vec<Value> {
    let spacing = &mesh.spacing_km;
    let finest = spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let refined: Vec<bool> = spacing.iter().map(|s| *s <= CORE_FACTOR * finest).collect();
    let labels = components(&refined, mesh);
    let xyz: Vec<[f64; 3]> = (0..mesh.n).map(|i| unit3(mesh.lat_rad[i], mesh.lon_rad[i])).collect();
    let total = refined.iter().filter(|r| **r).count();
    let mut groups: Vec<Vec<usize>> = groups_of(&labels)
        .into_iter()
        .filter(|m| !(((m.len() as f64) < (MIN_REGION_CELLS as f64).max(MIN_REGION_SHARE * total as f64)) && m.len() != total))
        .collect();
    if groups.is_empty() {
        groups = vec![(0..mesh.n).filter(|&i| refined[i]).collect()];
    }
    let gap_km = |a: &BoxKm, b: &BoxKm| -> f64 {
        let mid = (0.5 * (a.lat + b.lat)).to_radians();
        let dx = (py_mod(b.lon - a.lon + 540.0, 360.0) - 180.0).abs() * mid.cos() * EARTH_KM * std::f64::consts::PI / 180.0;
        let dy = (b.lat - a.lat).abs() * EARTH_KM * std::f64::consts::PI / 180.0;
        (dx - 0.5 * (a.width_km + b.width_km)).max(0.0).hypot((dy - 0.5 * (a.height_km + b.height_km)).max(0.0))
    };
    while groups.len() > 1 {
        let boxes: Vec<BoxKm> = groups.iter().map(|g| region_box(&xyz, g, spacing)).collect();
        let mut best: Option<(f64, usize, usize)> = None;
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                let gap = gap_km(&boxes[i], &boxes[j]);
                if gap <= MERGE_GAP_KM && best.is_none_or(|b| gap < b.0) {
                    best = Some((gap, i, j));
                }
            }
        }
        let Some((_, i, j)) = best else { break };
        let moved = groups.remove(j);
        groups[i].extend(moved);
    }
    let mut ordered: Vec<&Vec<usize>> = groups.iter().collect();
    ordered.sort_by(|a, b| b.len().cmp(&a.len()));
    let mut regions = Vec::new();
    for members in ordered {
        let bx = region_box(&xyz, members, spacing);
        let width = bx.width_km * (1.0 + 2.0 * REGION_MARGIN_FRACTION);
        let height = bx.height_km * (1.0 + 2.0 * REGION_MARGIN_FRACTION);
        let centre = unit3(bx.lat.to_radians(), bx.lon.to_radians());
        let floor = 1.25 * min_of(spacing, members);
        let finest_members: Vec<usize> = members.iter().copied().filter(|&i| spacing[i] <= floor).collect();
        let mut nearest = finest_members[0];
        let mut best = f64::NEG_INFINITY;
        for &i in &finest_members {
            let d = dot3(xyz[i], centre);
            if d > best {
                best = d;
                nearest = i;
            }
        }
        regions.push(json!({
            "lat": py_round(bx.lat, 4), "lon": py_round(bx.lon, 4),
            "width_km": py_round(width, 1), "height_km": py_round(height, 1),
            "cells": members.len(), "share": py_round(members.len() as f64 / (mesh.n.max(1)) as f64, 4),
            "finest_km": py_round(min_of(spacing, members), 3),
            "window": format!("region:{:.4},{:.4},{width:.1},{height:.1}", bx.lat, bx.lon),
            "centre_cell": {"lat": py_round(mesh.lat_rad[nearest] * RAD2DEG, 4),
                            "lon": py_round(py_mod(mesh.lon_rad[nearest] * RAD2DEG + 540.0, 360.0) - 180.0, 4)},
        }));
    }
    let spec_path = std::fs::canonicalize(mesh_path)
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("resolution-spec.json")));
    let spec: Option<Value> = spec_path
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .filter(|v: &Value| v.is_object());
    spec_order(regions, spec.as_ref())
}

fn shape_centre(shape: &Value) -> Option<(f64, f64)> {
    let kind = shape.get("kind").and_then(|k| k.as_str());
    if let Some(c) = shape.get("center_deg").and_then(|c| c.as_array()) {
        return Some((c.first()?.as_f64()?, c.get(1)?.as_f64()?));
    }
    if kind == Some("polygon") {
        let vertices = shape.get("vertices_deg")?.as_array()?;
        if vertices.is_empty() {
            return None;
        }
        let mut s = [0.0f64; 3];
        for v in vertices {
            let (a, b) = (v.get(0)?.as_f64()?.to_radians(), v.get(1)?.as_f64()?.to_radians());
            s[0] += a.cos() * b.cos();
            s[1] += a.cos() * b.sin();
            s[2] += a.sin();
        }
        return Some((s[2].atan2(s[0].hypot(s[1])).to_degrees(), s[1].atan2(s[0]).to_degrees()));
    }
    if kind == Some("lat_lon_box") {
        let g = |k: &str| shape.get(k).and_then(|v| v.as_f64());
        let (south, north, west, mut east) = (g("south_deg")?, g("north_deg")?, g("west_deg")?, g("east_deg")?);
        if east < west {
            east += 360.0;
        }
        return Some((0.5 * (south + north), py_mod(0.5 * (west + east) + 540.0, 360.0) - 180.0));
    }
    None
}

fn arc_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let (a, b) = (lat1.to_radians(), lat2.to_radians());
    let c = a.sin() * b.sin() + a.cos() * b.cos() * (lon2 - lon1).to_radians().cos();
    EARTH_KM * c.clamp(-1.0, 1.0).acos()
}

fn spec_order(regions: Vec<Value>, spec: Option<&Value>) -> Vec<Value> {
    let mut zones: Vec<(usize, f64, (f64, f64), Option<String>)> = Vec::new();
    if let Some(list) = spec.and_then(|s| s.get("regions")).and_then(|r| r.as_array()) {
        for (index, zone) in list.iter().enumerate() {
            let Some(shape) = zone.get("shape").filter(|s| s.is_object()) else { continue };
            let Some(centre) = shape_centre(shape) else { continue };
            let Some(km) = zone.get("spacing_km").and_then(|v| v.as_f64()) else { continue };
            zones.push((index, km, centre, zone.get("name").and_then(|n| n.as_str()).map(str::to_string)));
        }
    }
    if zones.is_empty() {
        return regions;
    }
    let finest = zones.iter().map(|z| z.1).fold(f64::INFINITY, f64::min);
    let fine: Vec<_> = zones.iter().filter(|z| z.1 <= CORE_FACTOR * finest).collect();
    let mut keyed: Vec<((usize, usize), Value)> = Vec::new();
    for (rank, region) in regions.into_iter().enumerate() {
        let (lat, lon) = (region["lat"].as_f64().unwrap_or(0.0), region["lon"].as_f64().unwrap_or(0.0));
        let best = fine
            .iter()
            .min_by(|a, b| arc_km(lat, lon, a.2 .0, a.2 .1).total_cmp(&arc_km(lat, lon, b.2 .0, b.2 .1)))
            .copied();
        let reach = best.map(|z| arc_km(lat, lon, z.2 .0, z.2 .1));
        let span = region["width_km"].as_f64().unwrap_or(0.0).max(region["height_km"].as_f64().unwrap_or(0.0));
        let zone = best.filter(|_| reach.is_some_and(|r| r <= span));
        let mut out = region.clone();
        if let Some(z) = zone {
            if let Some(name) = z.3.as_ref().filter(|n| !n.is_empty()) {
                out["name"] = json!(name);
            }
        }
        keyed.push(((zone.map(|z| z.0).unwrap_or(zones.len() + rank), rank), out));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.into_iter().map(|(_, r)| r).collect()
}

/// `store_record._drawing`: the place's units and the globe's central meridian, from the mesh's first fine region
/// (none for a mesh whose first region holds more than half its cells).
pub fn drawing(mesh: &MeshArrays, mesh_path: &Path) -> Value {
    let regions = mesh_regions(mesh, mesh_path);
    let mut out = Map::new();
    if let Some(first) = regions.first() {
        let share = first.get("share").and_then(|s| s.as_f64()).unwrap_or(1.0);
        if share <= GLOBE_CENTRE_MAX_SHARE {
            let (lat, lon) = (first["lat"].as_f64().unwrap_or(0.0), first["lon"].as_f64().unwrap_or(0.0));
            out.insert("units_place".into(), json!(format!("{lat:.3},{lon:.3}")));
            out.insert("globe_central_meridian".into(), json!(lon));
        }
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_arithmetic() {
        assert_eq!(py_round(2.25, 1), 2.2);
        assert_eq!(py_round(0.125, 2), 0.12);
        assert_eq!(py_mod(-360.0, 360.0), 0.0);
        assert_eq!(py_mod(-1.0, 360.0), 359.0);
        assert_eq!(py_repr(0.4), "0.4");
        assert_eq!(py_repr(1.0), "1.0");
        assert_eq!(py_repr(1.1), "1.1");
        assert_eq!(thousands(1234567), "1,234,567");
        assert_eq!(thousands(12), "12");
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 50.0), 2.5);
    }
}
