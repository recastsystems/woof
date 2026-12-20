//! Product remaps: mesh fields onto a render grid the way each quantity needs.
//!
//! The nearest-cell map in [`crate::weights`] stays the frozen default of the
//! converter binary and the composite path.  This module adds the remap a
//! product door ships by default (`rw_mpas_convert --remap product`):
//!
//! * **linear** for continuous state (temperature, pressure, moisture, wind,
//!   heights, reflectivity, fluxes): barycentric interpolation inside the
//!   triangle of the three cell centres that meet at an MPAS vertex.  Those
//!   triangles are the mesh's own Delaunay dual (`cellsOnVertex`), so the
//!   interpolant is the unique piecewise-linear surface through every cell
//!   value: it reproduces a linear field exactly, never overshoots its three
//!   cell values, and has no seams where a nearest-cell map steps.
//! * **conservative** for accumulations (`RAINC`, `RAINNC`, `SNOWNC`,
//!   `GRAUPELNC`): first-order area-weighted remap.  Each render pixel's value
//!   is the area-weighted mean of the cells that overlap its footprint on the
//!   sphere.  An MPAS cell is the Voronoi region of its generator, so a point
//!   belongs to the cell whose centre is nearest; overlap areas are measured by
//!   quadrature, sampling every pixel footprint on an `n x n` sub-grid (`n`
//!   grows where the cells are smaller than the pixel) and weighting each
//!   sample by the exact area element of the footprint at that sample.  A
//!   pixel's value is therefore a true area mean of the model's water, and the
//!   global integral of the remapped field matches the mesh's own
//!   `sum(value * areaCell)` to the quadrature error the converter reports.
//! * **nearest** for categorical and land-only fields (`LANDMASK`,
//!   `LU_INDEX`, soil): a category has no average, and soil arrays carry
//!   placeholder values over water that must not be blended into the coast.
//!
//! Window points off a limited-area mesh keep the nearest-cell footprint mask
//! and stay NaN under every method.

use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::path::Path;

use crate::error::{MpasError, MpasResult};
use crate::fieldmap::RemapClass;
use crate::weights::{
    IndexBase, KdTree, MeshCoordinates, NearestCellWeights, OFF_MESH_FILL, detect_index_base,
    unit_vector,
};
use crate::window::MPAS_EARTH_RADIUS_M;

pub const PRODUCT_REMAP_SCHEMA: &str = "gpuwm-hex.product-remap/v1";
pub const PRODUCT_REMAP_METHOD: &str = "product remap: linear barycentric on the mesh Delaunay \
     triangles (cellsOnVertex) for state; first-order area-conservative (sampled Voronoi overlap) \
     for accumulations; nearest cell for categorical and soil fields";

/// The connectivity a product remap needs, read once per mesh.
#[derive(Debug, Clone)]
pub struct MeshTopology {
    pub n_cells: usize,
    /// Zero-based cells meeting at each vertex; `u32::MAX` where the mesh has
    /// no cell (the outer ring of a limited-area mesh).
    pub cells_on_vertex: Vec<[u32; 3]>,
    /// Zero-based vertices of each cell, `vertex_offsets[c]..vertex_offsets[c+1]`.
    pub vertex_offsets: Vec<u32>,
    pub vertices: Vec<u32>,
    /// Cell areas on the unit sphere.
    pub area_unit: Vec<f64>,
}

impl MeshTopology {
    fn vertices_of(&self, cell: usize) -> &[u32] {
        &self.vertices[self.vertex_offsets[cell] as usize..self.vertex_offsets[cell + 1] as usize]
    }
}

fn read_int(file: &netcrust::File, name: &str, path: &Path) -> MpasResult<Vec<i64>> {
    if file.variable(name).is_none() {
        return Err(MpasError::Refusal(format!(
            "mesh {} has no {name}; the product remap's triangles and cell areas come from it, \
             and without them only the nearest-cell map (--remap nearest) can be drawn",
            path.display()
        )));
    }
    let raw = file.read_f64(name)?;
    Ok(raw.par_iter().map(|v| v.round() as i64).collect())
}

/// Read `nEdgesOnCell`, `verticesOnCell`, `cellsOnVertex` and `areaCell`.
pub fn read_mesh_topology(path: &Path, n_cells: usize) -> MpasResult<MeshTopology> {
    let file = netcrust::File::open(path)?;
    read_mesh_topology_from_file(&file, path, n_cells)
}

/// Read `nEdgesOnCell`, `verticesOnCell`, `cellsOnVertex` and `areaCell` from an already-opened file.
pub fn read_mesh_topology_from_file(
    file: &netcrust::File,
    path: &Path,
    n_cells: usize,
) -> MpasResult<MeshTopology> {
    read_mesh_topology_from_file_with_area(file, path, n_cells, None)
}

/// Like [`read_mesh_topology_from_file`], optionally reusing an `areaCell`
/// slice already read from the same file handle.
pub fn read_mesh_topology_from_file_with_area(
    file: &netcrust::File,
    path: &Path,
    n_cells: usize,
    preloaded_area: Option<&[f64]>,
) -> MpasResult<MeshTopology> {
    let sphere_radius = file
        .attribute("sphere_radius")
        .and_then(|a| a.as_f64())
        .filter(|r| r.is_finite() && *r > 0.0)
        .ok_or_else(|| {
            MpasError::Refusal(format!(
                "mesh {} carries no positive sphere_radius, so its areaCell cannot be put on \
                 the unit sphere and the conservative remap would weight cells in unknown units",
                path.display()
            ))
        })?;
    let n_edges_on_cell = read_int(file, "nEdgesOnCell", path)?;
    let vertices_on_cell = read_int(file, "verticesOnCell", path)?;
    let cells_on_vertex = read_int(file, "cellsOnVertex", path)?;
    let area_owned: Vec<f64>;
    let area: &[f64] = match preloaded_area {
        Some(a) => a,
        None => {
            area_owned = file.read_f64("areaCell")?;
            &area_owned
        }
    };
    if n_edges_on_cell.len() != n_cells || area.len() != n_cells {
        return Err(MpasError::Refusal(format!(
            "mesh {} carries {} nEdgesOnCell and {} areaCell values for {n_cells} cells",
            path.display(),
            n_edges_on_cell.len(),
            area.len()
        )));
    }
    if vertices_on_cell.len() % n_cells != 0 || cells_on_vertex.len() % 3 != 0 {
        return Err(MpasError::Refusal(format!(
            "mesh {} connectivity is not whole rows (verticesOnCell {} values, cellsOnVertex {})",
            path.display(),
            vertices_on_cell.len(),
            cells_on_vertex.len()
        )));
    }
    let max_edges = vertices_on_cell.len() / n_cells;
    let n_vertices = cells_on_vertex.len() / 3;
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    for c in 0..n_cells {
        let used = n_edges_on_cell[c];
        if used < 3 || used as usize > max_edges {
            return Err(MpasError::Refusal(format!(
                "mesh {} has nEdgesOnCell[{c}] = {used}, outside 3..={max_edges}",
                path.display()
            )));
        }
        for s in 0..used as usize {
            let v = vertices_on_cell[c * max_edges + s];
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let base = detect_index_base(lo, hi, n_vertices, "verticesOnCell")?;
    let shift = if base == IndexBase::One { 1 } else { 0 };
    let mut vertex_offsets = Vec::with_capacity(n_cells + 1);
    let mut vertices = Vec::with_capacity(n_cells * 6);
    vertex_offsets.push(0u32);
    for c in 0..n_cells {
        for s in 0..n_edges_on_cell[c] as usize {
            vertices.push((vertices_on_cell[c * max_edges + s] - shift) as u32);
        }
        vertex_offsets.push(vertices.len() as u32);
    }
    let cells_on_vertex: Vec<[u32; 3]> = cells_on_vertex
        .par_chunks_exact(3)
        .map(|row| {
            let mut out = [u32::MAX; 3];
            for k in 0..3 {
                let c = row[k] - shift;
                if c >= 0 && (c as usize) < n_cells {
                    out[k] = c as u32;
                }
            }
            out
        })
        .collect();
    let scale = 1.0 / (sphere_radius * sphere_radius);
    let area_unit: Vec<f64> = area.par_iter().map(|a| a * scale).collect();
    if area_unit.par_iter().any(|a| !a.is_finite() || *a <= 0.0) {
        return Err(MpasError::Refusal(format!(
            "mesh {} has a non-positive or non-finite areaCell",
            path.display()
        )));
    }
    Ok(MeshTopology {
        n_cells,
        cells_on_vertex,
        vertex_offsets,
        vertices,
        area_unit,
    })
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Barycentric coordinates of `p` in the planar triangle through `a, b, c`
/// after radial (gnomonic) projection: the solution of `p = x a + y b + z c`,
/// normalised so `x + y + z = 1`.  `None` for a degenerate triangle or one on
/// the far side of the sphere.
pub fn spherical_barycentric(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<[f64; 3]> {
    let bc = cross(b, c);
    let det = dot(a, bc);
    if det.abs() < 1e-300 {
        return None;
    }
    let x = dot(p, bc) / det;
    let y = dot(a, cross(p, c)) / det;
    let z = dot(a, cross(b, p)) / det;
    let s = x + y + z;
    if !(s > 0.0) {
        return None;
    }
    Some([x / s, y / s, z / s])
}

/// Three cells and three weights per target point.
#[derive(Debug, Clone)]
pub struct LinearWeights {
    pub cells: Vec<[u32; 3]>,
    pub weights: Vec<[f32; 3]>,
    /// Points found inside a triangle of their nearest cell.
    pub contained: usize,
    /// Points that needed the second ring of triangles.
    pub widened: usize,
    /// Points inside no triangle (outside a limited-area mesh's triangulated
    /// hull): the best triangle's weights clamped to non-negative.
    pub clamped: usize,
}

const INSIDE_EPS: f64 = -1e-9;

fn min3(w: &[f64; 3]) -> f64 {
    w[0].min(w[1]).min(w[2])
}

/// Locate every target in the mesh's vertex triangles.
pub fn build_linear(
    centres: &[[f64; 3]],
    topology: &MeshTopology,
    nearest_cell: &[i32],
    targets: &[[f64; 3]],
) -> LinearWeights {
    #[derive(Clone, Copy)]
    enum Found {
        Inside,
        Widened,
        Clamped,
    }
    let triangle = |v: u32| -> Option<[u32; 3]> {
        let t = topology.cells_on_vertex[v as usize];
        (t.iter().all(|&c| c != u32::MAX)).then_some(t)
    };
    let rows: Vec<([u32; 3], [f32; 3], Found)> = targets
        .par_iter()
        .zip(nearest_cell.par_iter())
        .map(|(&p, &near)| {
            let near = near as usize;
            let mut best: Option<([u32; 3], [f64; 3])> = None;
            let mut consider = |tri: [u32; 3], best: &mut Option<([u32; 3], [f64; 3])>| -> bool {
                if let Some(w) = spherical_barycentric(
                    p,
                    centres[tri[0] as usize],
                    centres[tri[1] as usize],
                    centres[tri[2] as usize],
                ) {
                    let inside = min3(&w) >= INSIDE_EPS;
                    if best.is_none_or(|(_, bw)| min3(&w) > min3(&bw)) {
                        *best = Some((tri, w));
                    }
                    return inside;
                }
                false
            };
            for &v in topology.vertices_of(near) {
                if let Some(tri) = triangle(v) {
                    if consider(tri, &mut best) {
                        let (t, w) = best.expect("set by consider");
                        return (t, clamp_weights(w), Found::Inside);
                    }
                }
            }
            // Second ring: every triangle touching a cell of the first ring.
            let mut ring: Vec<u32> = Vec::with_capacity(24);
            for &v in topology.vertices_of(near) {
                if let Some(tri) = triangle(v) {
                    for c in tri {
                        if c as usize != near && !ring.contains(&c) {
                            ring.push(c);
                        }
                    }
                }
            }
            for c in ring {
                for &v in topology.vertices_of(c as usize) {
                    if let Some(tri) = triangle(v) {
                        if consider(tri, &mut best) {
                            let (t, w) = best.expect("set by consider");
                            return (t, clamp_weights(w), Found::Widened);
                        }
                    }
                }
            }
            match best {
                Some((t, w)) => (t, clamp_weights(w), Found::Clamped),
                // No triangle at all near this cell: the nearest value.
                None => ([near as u32; 3], [1.0, 0.0, 0.0], Found::Clamped),
            }
        })
        .collect();
    let mut out = LinearWeights {
        cells: Vec::with_capacity(rows.len()),
        weights: Vec::with_capacity(rows.len()),
        contained: 0,
        widened: 0,
        clamped: 0,
    };
    for (t, w, found) in rows {
        out.cells.push(t);
        out.weights.push(w);
        match found {
            Found::Inside => out.contained += 1,
            Found::Widened => out.widened += 1,
            Found::Clamped => out.clamped += 1,
        }
    }
    out
}

/// Negative round-off (and a clamped outside point) to zero, renormalised.
fn clamp_weights(w: [f64; 3]) -> [f32; 3] {
    let c = [w[0].max(0.0), w[1].max(0.0), w[2].max(0.0)];
    let s = c[0] + c[1] + c[2];
    if s > 0.0 {
        [(c[0] / s) as f32, (c[1] / s) as f32, (c[2] / s) as f32]
    } else {
        [1.0, 0.0, 0.0]
    }
}

impl LinearWeights {
    /// `values` is `(n_cells, levels)`; the result is `(levels, points)`.
    pub fn gather(&self, values: &[f32], levels: usize) -> Vec<f32> {
        let points = self.cells.len();
        let mut out = vec![0.0f32; levels * points];
        if points == 0 { return out; }
        out.par_chunks_mut(points).enumerate().for_each(|(level, plane)| {
          // A surface field has one level. Split its points too, keeping
          // each point's three-term sum in exactly the original order.
          plane.par_chunks_mut(4096).enumerate().for_each(|(band, target)| {
            let first = band * 4096;
            for (local, value) in target.iter_mut().enumerate() {
                let slot = first + local;
                let cells = &self.cells[slot];
                let w = &self.weights[slot];
                let mut acc = 0.0f64;
                for k in 0..3 {
                    acc += f64::from(w[k]) * f64::from(values[cells[k] as usize * levels + level]);
                }
                *value = acc as f32;
            }
          });
        });
        out
    }
}

/// Sparse area weights: per render pixel, the overlapping cells and the
/// unit-sphere area of each overlap.
#[derive(Debug, Clone)]
pub struct ConservativeWeights {
    pub offsets: Vec<u32>,
    pub cells: Vec<u32>,
    /// Overlap area on the unit sphere.
    pub overlap: Vec<f64>,
    /// Sum of overlaps per pixel (the sampled pixel area on the mesh).
    pub pixel_area: Vec<f64>,
    pub samples_min: u32,
    pub samples_max: u32,
    pub samples_total: u64,
    /// Per-cell sampled area (sum of its overlaps over all pixels).
    pub sampled_cell_area: Vec<f64>,
}

/// How many sub-samples per pixel side a pixel of `pixel_km` needs over cells
/// of `cell_km`: at least [`CONSERVATIVE_SAMPLES_PER_CELL`] across the
/// smallest cell, never fewer than [`CONSERVATIVE_MIN_SIDE`].
///
/// MEASURED (2026-10-12) at 4 across a cell and a 6-sample floor: the
/// window integral of RAINC+RAINNC was within 1.9e-5 of the mesh on a
/// uniform 30 km mesh at its own spacing, but 3.5e-4 to 9.0e-4 low on a
/// 48-3 km mesh drawn globally at 48 km, where one pixel holds 250 cells.
/// Eight across a cell costs under a second more per window.
pub const CONSERVATIVE_SAMPLES_PER_CELL: f64 = 8.0;
pub const CONSERVATIVE_MIN_SIDE: u32 = 8;
pub const CONSERVATIVE_MAX_SIDE: u32 = 160;

fn normalized(v: [f64; 3]) -> [f64; 3] {
    let n = dot(v, v).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

/// Build the conservative weights for a `ny x nx` grid of pixel centres.
///
/// Pixel corners are the normalised mean of the four surrounding centres
/// (edges extrapolated one ghost row/column), which is the exact cell
/// boundary for a lat-lon grid and for a conformal projection to second
/// order in the pixel size.  Inside a pixel the footprint is the radial
/// projection of the bilinear patch through its corners; each sample's
/// weight is that projection's area element `|x . (x_s x x_t)| / |x|^3`.
pub(crate) fn build_conservative(
    tree: &KdTree,
    spacing_m: &[f64],
    n_cells: usize,
    centres_grid: &[[f64; 3]],
    ny: usize,
    nx: usize,
    off_mesh: &[bool],
) -> ConservativeWeights {
    build_conservative_with_nearest(tree, spacing_m, n_cells, centres_grid, ny, nx, off_mesh, None)
}

pub(crate) fn build_conservative_with_nearest(
    tree: &KdTree,
    spacing_m: &[f64],
    n_cells: usize,
    centres_grid: &[[f64; 3]],
    ny: usize,
    nx: usize,
    off_mesh: &[bool],
    nearest_cell: Option<&[i32]>,
) -> ConservativeWeights {
    build_conservative_core(
        tree,
        spacing_m,
        n_cells,
        centres_grid,
        ny,
        nx,
        off_mesh,
        nearest_cell,
        |_slot, x, hint| tree.nearest_with_hint(x, hint).0,
    )
}

/// The conservative quadrature with the cell of each sample supplied by `find(slot, sample, hint)`.
///
/// Every caller's `find` must return exactly what `tree.nearest_with_hint(sample, hint).0` returns (the k-d tree's
/// nearest centre, its tie-breaking included); the weights are then the same bytes whichever finder ran. The cold build
/// queries the tree for every sample; the warm cache load ([`verify_conservative_against_mesh`]) proves most samples'
/// cells without a query and asks the tree for the rest.
#[allow(clippy::too_many_arguments)]
fn build_conservative_core<F>(
    tree: &KdTree,
    spacing_m: &[f64],
    n_cells: usize,
    centres_grid: &[[f64; 3]],
    ny: usize,
    nx: usize,
    off_mesh: &[bool],
    nearest_cell: Option<&[i32]>,
    find: F,
) -> ConservativeWeights
where
    F: Fn(usize, [f64; 3], u32) -> u32 + Sync,
{
    if ny == 0 || nx == 0 {
        return ConservativeWeights {
            offsets: vec![0],
            cells: Vec::new(),
            overlap: Vec::new(),
            pixel_area: Vec::new(),
            samples_min: 0,
            samples_max: 0,
            samples_total: 0,
            sampled_cell_area: vec![0.0; n_cells],
        };
    }
    let at = |j: isize, i: isize| -> [f64; 3] {
        // Ghost extrapolation: 2*edge - inner, which keeps a lat-lon grid's
        // ghost on its own meridian/parallel (it crosses the pole there).
        let jj = j.clamp(0, ny as isize - 1);
        let ii = i.clamp(0, nx as isize - 1);
        let base = centres_grid[jj as usize * nx + ii as usize];
        let dj = j - jj;
        let di = i - ii;
        if dj == 0 && di == 0 {
            return base;
        }
        let inner_j = (jj - dj).clamp(0, ny as isize - 1);
        let inner_i = (ii - di).clamp(0, nx as isize - 1);
        let inner = centres_grid[inner_j as usize * nx + inner_i as usize];
        normalized([
            2.0 * base[0] - inner[0],
            2.0 * base[1] - inner[1],
            2.0 * base[2] - inner[2],
        ])
    };
    let corner_at = |j: isize, i: isize| -> [f64; 3] {
        let a = at(j - 1, i - 1);
        let b = at(j - 1, i);
        let c = at(j, i - 1);
        let d = at(j, i);
        normalized([
            a[0] + b[0] + c[0] + d[0],
            a[1] + b[1] + c[1] + d[1],
            a[2] + b[2] + c[2] + d[2],
        ])
    };
    let eval_pixel = |slot: usize, c00: [f64; 3], c10: [f64; 3], c01: [f64; 3], c11: [f64; 3]| -> (Vec<(u32, f64)>, u32) {
        let near = match nearest_cell {
            Some(nc) => nc[slot] as u32,
            None => tree.nearest(centres_grid[slot]).0,
        };
        // Pixel size from its diagonals, in km on the sphere.
        let diag = |a: [f64; 3], b: [f64; 3]| dot(a, b).clamp(-1.0, 1.0).acos();
        let pixel_km = 0.5 * (diag(c00, c11) + diag(c10, c01)) / std::f64::consts::SQRT_2
            * MPAS_EARTH_RADIUS_M
            / 1000.0;
        let cell_km = spacing_m[near as usize] / 1000.0;
        let side = ((CONSERVATIVE_SAMPLES_PER_CELL * pixel_km / cell_km).ceil() as u32)
            .clamp(CONSERVATIVE_MIN_SIDE, CONSERVATIVE_MAX_SIDE);
        let mut acc: Vec<(u32, f64)> = Vec::with_capacity(8);
        let inv = 1.0 / side as f64;
        let mut hint = near;
        for sj in 0..side {
            let t = (sj as f64 + 0.5) * inv;
            for si in 0..side {
                let s = (si as f64 + 0.5) * inv;
                let mut x = [0.0; 3];
                let mut xs = [0.0; 3];
                let mut xt = [0.0; 3];
                for k in 0..3 {
                    x[k] = (1.0 - s) * (1.0 - t) * c00[k]
                        + s * (1.0 - t) * c10[k]
                        + (1.0 - s) * t * c01[k]
                        + s * t * c11[k];
                    xs[k] = (1.0 - t) * (c10[k] - c00[k]) + t * (c11[k] - c01[k]);
                    xt[k] = (1.0 - s) * (c01[k] - c00[k]) + s * (c11[k] - c10[k]);
                }
                let r2 = dot(x, x);
                let jac = dot(x, cross(xs, xt)).abs() / (r2 * r2.sqrt());
                let w = jac * inv * inv;
                let cell = find(slot, normalized(x), hint);
                hint = cell;
                match acc.iter_mut().find(|(c, _)| *c == cell) {
                    Some(entry) => entry.1 += w,
                    None => acc.push((cell, w)),
                }
            }
        }
        acc.sort_by_key(|(c, _)| *c);
        (acc, side * side)
    };
    let cnx = nx + 1;
    // Compute shared corners per 16-row horizontal band: skips all-masked bands
    // with zero corner work and keeps corner storage L2-sized (~650 KB/worker)
    // instead of materialising a whole (ny+1)x(nx+1) corner grid up front.
    const BAND_ROWS: usize = 16;
    let n_target = ny * nx;
    let has_mask = !off_mesh.is_empty();
    if has_mask {
        assert_eq!(
            off_mesh.len(),
            n_target,
            "off_mesh mask length ({}) must match target grid size ({n_target})",
            off_mesh.len()
        );
    }
    let bands: Vec<Vec<(Vec<(u32, f64)>, u32)>> = if ny <= BAND_ROWS * 2 {
        let any_active = !has_mask || off_mesh[..n_target].iter().any(|&o| !o);
        if !any_active {
            vec![vec![(Vec::new(), 0); n_target]]
        } else {
            let corners: Vec<[f64; 3]> = (0..(ny + 1) * cnx)
                .into_par_iter()
                .map(|idx| corner_at((idx / cnx) as isize, (idx % cnx) as isize))
                .collect();
            let one_band = (0..n_target)
                .into_par_iter()
                .map(|slot| {
                    if has_mask && off_mesh[slot] {
                        return (Vec::new(), 0);
                    }
                    let j = slot / nx;
                    let i = slot % nx;
                    eval_pixel(
                        slot,
                        corners[j * cnx + i],
                        corners[j * cnx + i + 1],
                        corners[(j + 1) * cnx + i],
                        corners[(j + 1) * cnx + i + 1],
                    )
                })
                .collect();
            vec![one_band]
        }
    } else {
        let band_starts: Vec<usize> = (0..ny).step_by(BAND_ROWS).collect();
        band_starts
            .into_par_iter()
            .map(|j0| {
                let j1 = (j0 + BAND_ROWS).min(ny);
                let band_h = j1 - j0;
                let slot0 = j0 * nx;
                let slot1 = j1 * nx;
                let any_active = !has_mask || off_mesh[slot0..slot1].iter().any(|&o| !o);
                if !any_active {
                    return vec![(Vec::new(), 0); band_h * nx];
                }
                let mut corners = Vec::with_capacity((band_h + 1) * cnx);
                for j in j0..=j1 {
                    for i in 0..cnx {
                        corners.push(corner_at(j as isize, i as isize));
                    }
                }
                let mut band_out = Vec::with_capacity(band_h * nx);
                for lj in 0..band_h {
                    let row_slot = (j0 + lj) * nx;
                    let c_top = lj * cnx;
                    let c_bot = (lj + 1) * cnx;
                    for i in 0..nx {
                        let slot = row_slot + i;
                        if has_mask && off_mesh[slot] {
                            band_out.push((Vec::new(), 0));
                            continue;
                        }
                        band_out.push(eval_pixel(
                            slot,
                            corners[c_top + i],
                            corners[c_top + i + 1],
                            corners[c_bot + i],
                            corners[c_bot + i + 1],
                        ));
                    }
                }
                band_out
            })
            .collect()
    };
    let mut out = ConservativeWeights {
        offsets: Vec::with_capacity(n_target + 1),
        cells: Vec::new(),
        overlap: Vec::new(),
        pixel_area: Vec::with_capacity(n_target),
        samples_min: u32::MAX,
        samples_max: 0,
        samples_total: 0,
        sampled_cell_area: vec![0.0; n_cells],
    };
    out.offsets.push(0);
    // Stream each band directly into CSR storage (no flat copy while bands are live).
    for band in bands {
        for (acc, samples) in band {
        let mut area = 0.0;
        for (cell, w) in acc {
            out.cells.push(cell);
            out.overlap.push(w);
            out.sampled_cell_area[cell as usize] += w;
            area += w;
        }
        out.pixel_area.push(area);
        out.offsets.push(out.cells.len() as u32);
        if samples > 0 {
            out.samples_min = out.samples_min.min(samples);
            out.samples_max = out.samples_max.max(samples);
            out.samples_total += u64::from(samples);
        }
        }
    }
    if out.samples_min == u32::MAX {
        out.samples_min = 0;
    }
    out
}

/// Two triangle-weight tables are the same bytes: cells, weights (by bit pattern) and the three counts.
fn same_linear(a: &LinearWeights, b: &LinearWeights) -> bool {
    a.contained == b.contained
        && a.widened == b.widened
        && a.clamped == b.clamped
        && a.cells == b.cells
        && a.weights.len() == b.weights.len()
        && a
            .weights
            .par_iter()
            .zip(b.weights.par_iter())
            .all(|(x, y)| (0..3).all(|k| x[k].to_bits() == y[k].to_bits()))
}

/// Margin on the ball test of [`verify_conservative_against_mesh`]. The squared chords it compares are computed with
/// a relative error of a few units in the last place (every term is non-negative), so a relative margin of 1e-6 is
/// twelve orders above the rounding and the test never certifies a cell the tree would not return.
const BALL_MARGIN: f64 = 1.0 + 1.0e-6;

/// Re-integrate a cached conservative table by the live mesh quadrature and return it only if it is the same bytes.
///
/// The samples, their area elements and their accumulation are the cold build's ([`build_conservative_core`]); only
/// the question "which cell is this sample in" is answered differently, and always with the k-d tree's own answer:
///
/// * the candidate is the nearest of the cached row's cells (a hint only: nothing in the entry is trusted);
/// * if the sample lies strictly inside the ball of radius half the candidate's nearest-neighbour distance (that
///   distance from the live tree), every other centre is strictly further by the triangle inequality, so the tree's
///   answer is the candidate and no query is made. A hexagonal cell's inscribed circle is 91 % of its area;
/// * otherwise the tree is asked, seeded with the candidate (`nearest_with_hint`: the cold build's query and tie-break).
///
/// So a row with a swapped cell, a permuted overlap, a missing or an extra cell, or a changed sample count is refused,
/// and an accepted table is exactly what the cold build would write.
#[allow(clippy::too_many_arguments)]
fn verify_conservative_against_mesh(
    tree: &KdTree,
    spacing_m: &[f64],
    n_cells: usize,
    targets: &[[f64; 3]],
    ny: usize,
    nx: usize,
    off_mesh: &[bool],
    nearest_cell: &[i32],
    cached: &ConservativeWeights,
) -> Option<ConservativeWeights> {
    let n_target = ny.checked_mul(nx)?;
    if cached.offsets.len() != n_target + 1
        || cached.offsets.first().copied() != Some(0)
        || cached.offsets.windows(2).any(|w| w[1] < w[0])
        || cached.offsets.last().map(|&o| o as usize) != Some(cached.cells.len())
        || cached.overlap.len() != cached.cells.len()
        || cached.cells.par_iter().any(|&c| (c as usize) >= n_cells)
    {
        return None;
    }
    let points = tree.points();
    // The nearest-neighbour squared chord of every cell a cached row names (the others are never a candidate).
    let mut named = vec![false; n_cells];
    for &c in &cached.cells {
        named[c as usize] = true;
    }
    let nn_squared: Vec<f64> = named
        .par_iter()
        .enumerate()
        .map(|(c, &n)| if n { tree.nearest_other_squared(c as u32) } else { 0.0 })
        .collect();
    drop(named);
    let squared = |p: [f64; 3], x: [f64; 3]| (p[0] - x[0]).powi(2) + (p[1] - x[1]).powi(2) + (p[2] - x[2]).powi(2);
    let fresh = build_conservative_core(
        tree,
        spacing_m,
        n_cells,
        targets,
        ny,
        nx,
        off_mesh,
        Some(nearest_cell),
        |slot, x, hint| {
            let lo = cached.offsets[slot] as usize;
            let hi = cached.offsets[slot + 1] as usize;
            let mut best = (u32::MAX, f64::INFINITY);
            for &c in &cached.cells[lo..hi] {
                let d = squared(points[c as usize], x);
                if d < best.1 {
                    best = (c, d);
                }
            }
            if best.0 != u32::MAX {
                if 4.0 * best.1 * BALL_MARGIN < nn_squared[best.0 as usize] {
                    return best.0;
                }
                return tree.nearest_with_hint(x, best.0).0;
            }
            tree.nearest_with_hint(x, hint).0
        },
    );
    let same = fresh.offsets == cached.offsets
        && fresh.cells == cached.cells
        && fresh.samples_min == cached.samples_min
        && fresh.samples_max == cached.samples_max
        && fresh.samples_total == cached.samples_total
        && fresh.overlap.len() == cached.overlap.len()
        && fresh
            .overlap
            .par_iter()
            .zip(cached.overlap.par_iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    same.then_some(fresh)
}

impl ConservativeWeights {
    /// Area mean over each pixel footprint; NaN where the pixel has none.
    pub fn gather(&self, values: &[f32], levels: usize) -> Vec<f32> {
        let points = self.pixel_area.len();
        let mut out = vec![0.0f32; levels * points];
        if points == 0 { return out; }
        out.par_chunks_mut(points).enumerate().for_each(|(level, plane)| {
          plane.par_chunks_mut(4096).enumerate().for_each(|(band, target)| {
            for (local, value) in target.iter_mut().enumerate() {
                let slot = band * 4096 + local;
                let lo = self.offsets[slot] as usize;
                let hi = self.offsets[slot + 1] as usize;
                if hi == lo || !(self.pixel_area[slot] > 0.0) {
                    *value = OFF_MESH_FILL;
                    continue;
                }
                let mut acc = 0.0f64;
                for e in lo..hi {
                    acc += self.overlap[e] * f64::from(values[self.cells[e] as usize * levels + level]);
                }
                *value = (acc / self.pixel_area[slot]) as f32;
            }
          });
        });
        out
    }

    /// `sum(remapped * pixel_area)` against `sum(value * areaCell)` over the
    /// cells the window covers, for one surface field.  Returns
    /// `(mesh_integral, grid_integral, covered_mesh_area_fraction)` on the
    /// unit sphere; the fraction is 1 for a window covering the whole mesh.
    pub fn budget(&self, values: &[f32], area_unit: &[f64], remapped: &[f32]) -> (f64, f64, f64) {
        let mesh: f64 = values
            .iter()
            .zip(area_unit.iter())
            .map(|(v, a)| f64::from(*v) * a)
            .sum();
        let grid: f64 = remapped
            .iter()
            .zip(self.pixel_area.iter())
            .filter(|(v, a)| v.is_finite() && **a > 0.0)
            .map(|(v, a)| f64::from(*v) * a)
            .sum();
        let covered: f64 = self.sampled_cell_area.iter().sum::<f64>() / area_unit.iter().sum::<f64>();
        (mesh, grid, covered)
    }
}

/// Everything a product conversion needs beyond the nearest map.
pub struct ProductRemap<'a> {
    pub nearest: &'a NearestCellWeights,
    /// `--remap cells`: each field its cell's own value, but for [`crate::fieldmap::CELL_LINEAR_FIELDS`].
    pub cells: bool,
    pub linear: LinearWeights,
    pub conservative: ConservativeWeights,
    /// False for [`ProductRemap::cells_only`]: `conservative` is empty and the frame's remap record says so.
    pub conservative_built: bool,
    pub area_unit: Vec<f64>,
    pub sha256: String,
    pub build_seconds: f64,
}

/// A [`LinearWeights`] bound to the exact `(mesh_sha256, weights_sha256)`
/// pair it was constructed from. Only crate-internal prepared-view builders
/// can construct this token, preventing cross-window or cross-mesh mix-ups.
#[derive(Debug, Clone)]
pub struct BoundLinear {
    linear: LinearWeights,
    weights_sha256: String,
    mesh_sha256: String,
}

impl BoundLinear {
    pub(crate) fn new(linear: LinearWeights, weights_sha256: String, mesh_sha256: String) -> Self {
        Self {
            linear,
            weights_sha256,
            mesh_sha256,
        }
    }

    pub fn into_inner(self) -> LinearWeights {
        self.linear
    }
}

fn validate_linear_weights(linear: &LinearWeights, n_target: usize, n_cells: usize) -> MpasResult<()> {
    if linear.cells.len() != n_target || linear.weights.len() != n_target {
        return Err(MpasError::Refusal(format!(
            "linear remap carries {} cell triples and {} weight triples for {n_target} target points",
            linear.cells.len(),
            linear.weights.len()
        )));
    }
    let counted = linear
        .contained
        .checked_add(linear.widened)
        .and_then(|s| s.checked_add(linear.clamped));
    if counted != Some(n_target) {
        return Err(MpasError::Refusal(format!(
            "linear remap category counts ({} + {} + {}) do not sum to {n_target}",
            linear.contained, linear.widened, linear.clamped
        )));
    }
    let bad_cell = linear
        .cells
        .par_iter()
        .any(|tri| tri.iter().any(|&c| (c as usize) >= n_cells));
    if bad_cell {
        return Err(MpasError::Refusal(format!(
            "linear remap references a cell index outside the {n_cells}-cell mesh"
        )));
    }
    let bad_weight = linear.weights.par_iter().any(|w| {
        if w.iter().any(|&v| !v.is_finite() || v < 0.0 || v > 1.0) {
            return true;
        }
        let s = f64::from(w[0]) + f64::from(w[1]) + f64::from(w[2]);
        !(0.999..=1.001).contains(&s)
    });
    if bad_weight {
        return Err(MpasError::Refusal(
            "linear remap carries non-finite, out-of-range, or unnormalised weights".to_string(),
        ));
    }
    Ok(())
}

impl<'a> ProductRemap<'a> {
    /// Build both maps for the nearest map's window.
    pub fn build(
        mesh: &MeshCoordinates,
        topology: &MeshTopology,
        spacing_m: &[f64],
        nearest: &'a NearestCellWeights,
    ) -> MpasResult<ProductRemap<'a>> {
        let started = std::time::Instant::now();
        if topology.n_cells != mesh.n_cells() || spacing_m.len() != mesh.n_cells() {
            return Err(MpasError::Refusal(format!(
                "the product remap's topology ({} cells), spacing ({}) and centres ({}) disagree",
                topology.n_cells,
                spacing_m.len(),
                mesh.n_cells()
            )));
        }
        let tree = KdTree::build_from_mesh(mesh);
        Self::build_with_tree_inner(mesh, topology, spacing_m, nearest, &tree, None, started)
    }

    /// Build both maps reusing a caller-owned k-d tree, avoiding duplicate
    /// centre conversion and duplicate tree construction.
    pub fn build_with_tree(
        mesh: &MeshCoordinates,
        topology: &MeshTopology,
        spacing_m: &[f64],
        nearest: &'a NearestCellWeights,
        tree: &KdTree,
    ) -> MpasResult<ProductRemap<'a>> {
        let started = std::time::Instant::now();
        Self::build_with_tree_inner(mesh, topology, spacing_m, nearest, tree, None, started)
    }

    /// Build a product remap reusing a caller-owned k-d tree and a sealed
    /// [`BoundLinear`] token obtained from [`crate::keep::maps::PreparedView::take_bound_linear`].
    /// Verifies that the token's mesh and weights digests match `mesh` and `nearest`.
    pub fn build_with_bound_linear(
        mesh: &MeshCoordinates,
        topology: &MeshTopology,
        spacing_m: &[f64],
        nearest: &'a NearestCellWeights,
        tree: &KdTree,
        bound: BoundLinear,
    ) -> MpasResult<ProductRemap<'a>> {
        let started = std::time::Instant::now();
        if bound.mesh_sha256 != mesh.source_sha256
            || nearest.mesh_sha256 != mesh.source_sha256
            || bound.weights_sha256 != nearest.weights_sha256
        {
            return Err(MpasError::Refusal(
                "bound linear remap does not match this mesh or window weights identity".to_string(),
            ));
        }
        // THE BREAKAGE THIS PREVENTS: the conservative quadrature asks this tree which cell each
        // sample is in; a tree of another mesh with the same cell count passed the length check and drew one mesh's
        // water with another's cells.
        if !tree.is_built_from(mesh) {
            return Err(MpasError::Refusal(
                "the k-d tree passed with a bound linear remap was not built from this mesh's cell centres".to_string(),
            ));
        }
        Self::build_with_tree_inner(
            mesh,
            topology,
            spacing_m,
            nearest,
            tree,
            Some(bound.linear),
            started,
        )
    }

    fn build_with_tree_inner(
        mesh: &MeshCoordinates,
        topology: &MeshTopology,
        spacing_m: &[f64],
        nearest: &'a NearestCellWeights,
        tree: &KdTree,
        prebuilt_linear: Option<LinearWeights>,
        started: std::time::Instant,
    ) -> MpasResult<ProductRemap<'a>> {
        if topology.n_cells != mesh.n_cells() || spacing_m.len() != mesh.n_cells() {
            return Err(MpasError::Refusal(format!(
                "the product remap's topology ({} cells), spacing ({}) and centres ({}) disagree",
                topology.n_cells,
                spacing_m.len(),
                mesh.n_cells()
            )));
        }
        if tree.len() != mesh.n_cells() {
            return Err(MpasError::Refusal(format!(
                "the k-d tree holds {} centres and the mesh {} cells",
                tree.len(),
                mesh.n_cells()
            )));
        }
        let n_target = nearest.cell_index.len();
        if nearest.target_latitude.len() != n_target
            || nearest.target_longitude.len() != n_target
            || nearest.ny.checked_mul(nearest.nx) != Some(n_target)
            || (!nearest.off_mesh.is_empty() && nearest.off_mesh.len() != n_target)
        {
            return Err(MpasError::Refusal(
                "nearest-cell weights target arrays or off_mesh mask disagree with grid dimensions".to_string(),
            ));
        }
        if let Some(ref lw) = prebuilt_linear {
            validate_linear_weights(lw, n_target, mesh.n_cells())?;
        }
        let targets: Vec<[f64; 3]> = nearest
            .target_latitude
            .par_iter()
            .zip(nearest.target_longitude.par_iter())
            .map(|(&la, &lo)| unit_vector(la, lo))
            .collect();
        let linear = match prebuilt_linear {
            Some(lw) => lw,
            None => build_linear(tree.points(), topology, &nearest.cell_index, &targets),
        };
        let conservative = build_conservative_with_nearest(
            tree,
            spacing_m,
            mesh.n_cells(),
            &targets,
            nearest.ny,
            nearest.nx,
            &nearest.off_mesh,
            Some(&nearest.cell_index),
        );
        let sha256 = remap_digest(&nearest.weights_sha256, &linear, &conservative);
        Ok(ProductRemap {
            nearest,
            cells: false,
            linear,
            conservative,
            conservative_built: true,
            area_unit: topology.area_unit.clone(),
            sha256,
            build_seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// The cells remap with no conservative weights: the nearest map and the triangle weights built beside it
    /// (`keep::maps::prepare_view`).
    ///
    /// THE COST THIS REMOVES (hex store keep, 27 Nov 2026): under `--remap cells` no field takes the conservative
    /// class ([`ProductRemap::class_of`]), so its 64-or-more-samples-a-point weights fed only the receipt's BUDGET line,
    /// and were rebuilt every view and every hour (25,977,600 k-d queries for the 60 km globe view). Every variable of
    /// the frame is the same words; the frame's `MPAS_PRODUCT_REMAP` record says `"conservative": null` and its digest
    /// covers the nearest map and the triangle weights only.
    pub fn cells_only(
        nearest: &'a NearestCellWeights,
        linear: LinearWeights,
        area_unit: Vec<f64>,
        build_seconds: f64,
    ) -> ProductRemap<'a> {
        let conservative = ConservativeWeights {
            offsets: vec![0],
            cells: Vec::new(),
            overlap: Vec::new(),
            pixel_area: Vec::new(),
            samples_min: 0,
            samples_max: 0,
            samples_total: 0,
            sampled_cell_area: Vec::new(),
        };
        let sha256 = remap_digest(&nearest.weights_sha256, &linear, &conservative);
        ProductRemap {
            nearest,
            cells: true,
            linear,
            conservative,
            conservative_built: false,
            area_unit,
            sha256,
            build_seconds,
        }
    }

    /// The remap a field takes: its quantity's class, or under `cells` its cell's own value unless the renderer
    /// differentiates it.
    pub fn class_of(&self, wrf_name: &str) -> RemapClass {
        if self.cells {
            if crate::fieldmap::CELL_LINEAR_FIELDS.contains(&wrf_name) { RemapClass::Linear } else { RemapClass::Nearest }
        } else {
            crate::fieldmap::remap_class(wrf_name)
        }
    }

    /// One field through its class's remap, `(levels, ny, nx)`, with the
    /// footprint mask applied.
    pub fn gather(&self, class: RemapClass, values: &[f32], levels: usize) -> MpasResult<Vec<f32>> {
        if values.len() != self.nearest.n_cells * levels {
            return Err(MpasError::Refusal(format!(
                "field carries {} value(s); mesh has {} cells x {levels} level(s)",
                values.len(),
                self.nearest.n_cells
            )));
        }
        let mut out = match class {
            RemapClass::Nearest => return self.nearest.gather(values, levels),
            RemapClass::Linear => self.linear.gather(values, levels),
            RemapClass::Conservative => self.conservative.gather(values, levels),
        };
        if !self.nearest.off_mesh.is_empty()
            && self.nearest.off_mesh.par_iter().any(|&outside| outside)
        {
            let points = self.nearest.off_mesh.len();
            let off_mesh = &self.nearest.off_mesh;
            const MASK_BAND: usize = 64 * 1024;
            out.par_chunks_mut(points).for_each(|plane| {
                plane
                    .par_chunks_mut(MASK_BAND)
                    .enumerate()
                    .for_each(|(band, dst)| {
                        let first = band * MASK_BAND;
                        let mask = &off_mesh[first..first + dst.len()];
                        for (slot, &outside) in dst.iter_mut().zip(mask.iter()) {
                            if outside {
                                *slot = OFF_MESH_FILL;
                            }
                        }
                    });
            });
        }
        Ok(out)
    }

    /// The receipt form: what the remap is, plus how long this process took
    /// to build it.
    pub fn summary_json(&self) -> String {
        self.json(Some(self.build_seconds))
    }

    /// The form a FRAME carries (`MPAS_PRODUCT_REMAP`): what the remap is
    /// and nothing about the process that built it.  The build wall time
    /// was written into every frame, so two conversions of the same history
    /// never produced the same bytes (measured 2026-10-12: two bytes of a
    /// 2.9 GB frame, the last digits of that time), and a frame's receipt
    /// `output_sha256` could not be reproduced by converting it again.
    pub fn identity_json(&self) -> String {
        self.json(None)
    }

    fn json(&self, build_seconds: Option<f64>) -> String {
        let c = &self.conservative;
        if !self.conservative_built {
            let build = match build_seconds {
                Some(seconds) => format!(" \"build_seconds\": {seconds:.3},"),
                None => String::new(),
            };
            return format!(
                "{{\"schema\": \"{PRODUCT_REMAP_SCHEMA}\", \"sha256\": \"{}\",{} \
                 \"linear\": {{\"contained\": {}, \"widened\": {}, \"clamped\": {}}}, \
                 \"conservative\": null}}",
                self.sha256, build, self.linear.contained, self.linear.widened, self.linear.clamped
            );
        }
        let covered: f64 =
            c.sampled_cell_area.iter().sum::<f64>() / self.area_unit.iter().sum::<f64>();
        let build = match build_seconds {
            Some(seconds) => format!(" \"build_seconds\": {seconds:.3},"),
            None => String::new(),
        };
        format!(
            "{{\"schema\": \"{PRODUCT_REMAP_SCHEMA}\", \"sha256\": \"{}\",{} \
             \"linear\": {{\"contained\": {}, \"widened\": {}, \"clamped\": {}}}, \
             \"conservative\": {{\"samples_per_pixel_min\": {}, \"samples_per_pixel_max\": {}, \
             \"samples_total\": {}, \"entries\": {}, \"covered_mesh_area_fraction\": {:.9}}}}}",
            self.sha256,
            build,
            self.linear.contained,
            self.linear.widened,
            self.linear.clamped,
            c.samples_min,
            c.samples_max,
            c.samples_total,
            c.cells.len(),
            covered
        )
    }
}

fn remap_digest(nearest: &str, linear: &LinearWeights, conservative: &ConservativeWeights) -> String {
    let mut h = Sha256::new();
    h.update(PRODUCT_REMAP_SCHEMA.as_bytes());
    h.update([0u8]);
    h.update(nearest.as_bytes());
    let mut buf = Vec::with_capacity(64 * 1024);
    let flush = |h: &mut Sha256, buf: &mut Vec<u8>| {
        if !buf.is_empty() {
            h.update(buf.as_slice());
            buf.clear();
        }
    };
    for (cells, w) in linear.cells.iter().zip(linear.weights.iter()) {
        if buf.len() + 24 > buf.capacity() {
            flush(&mut h, &mut buf);
        }
        for k in 0..3 {
            buf.extend_from_slice(&cells[k].to_le_bytes());
            buf.extend_from_slice(&w[k].to_le_bytes());
        }
    }
    for o in &conservative.offsets {
        if buf.len() + 4 > buf.capacity() {
            flush(&mut h, &mut buf);
        }
        buf.extend_from_slice(&o.to_le_bytes());
    }
    for (c, w) in conservative.cells.iter().zip(conservative.overlap.iter()) {
        if buf.len() + 12 > buf.capacity() {
            flush(&mut h, &mut buf);
        }
        buf.extend_from_slice(&c.to_le_bytes());
        buf.extend_from_slice(&w.to_le_bytes());
    }
    flush(&mut h, &mut buf);
    crate::weights::hex(&h.finalize())
}

// ---------------------------------------------------------------------------
// Verified, zero-unsafe streaming on-disk cache (v3) for NearestCellWeights and
// ProductRemap across hourly launches.
//
// Only the lookup/weight tables (`cell_index`, `linear`, and CSR
// `offsets`/`cells`/`overlap`) are persisted, and on load none of them is
// believed: each is derived again from the live mesh and compared bit for bit.
//
// * the nearest cell of every window point is asked of the live k-d tree,
//   seeded with the cached cell (`nearest_with_hint`: one pass, the tree's own
//   answer and tie-breaking);
// * the triangle weights are rebuilt from the verified nearest cells and the
//   live `cellsOnVertex` triangles;
// * every conservative row is re-integrated by the live quadrature: the same
//   samples and area elements as the cold build, each sample's cell proved
//   nearest either by a ball test against the live tree's own nearest-neighbour
//   spacing (no query) or by asking the tree.
//
// A checksum-valid entry whose nearest cell, triangle, overlap or sample
// count differs from what the live mesh gives is refused (a cache miss, then
// rebuilt and healed). The entry's stored digests are compared against these
// recomputed tables; they are never the reference (before 3.0.10 an entry
// carried its own expected digests, so a swapped in-range cell or a permuted
// overlap row was accepted). `distance_km`, the masks, `pixel_area`,
// `sampled_cell_area` and `area_unit` come from the live mesh and window.
// ---------------------------------------------------------------------------

const REMAP_CACHE_MAGIC: &[u8; 8] = b"RWMPASRC";
const REMAP_CACHE_VERSION: u32 = 3;
/// Bump whenever k-d tie-breaking, barycentric/conservative quadrature,
/// footprint masking, or digest semantics change.
pub const REMAP_NUMERICAL_CONTRACT_VERSION: u32 = 1;
const CACHE_IO_BUF_BYTES: usize = 256 * 1024;
const CACHE_CHUNK_BYTES: usize = 64 * 1024;

pub struct RemapCacheExpectation<'a> {
    pub window_name: &'a str,
    pub window: &'a crate::window::Window,
    pub remap_mode: &'a str,
    pub keep_boundary_zone: bool,
    pub footprint_factor: f64,
    pub spacing_metres: &'a [f64],
    pub boundary_rings: Option<&'a [i32]>,
    /// The live k-d tree of this mesh's centres: every cached nearest cell and conservative row is checked against it.
    pub tree: &'a KdTree,
    /// The live triangles and unit-sphere cell areas; required when a product remap is expected (the triangle
    /// weights are rebuilt from them and the frame's area budget uses their `area_unit`).
    pub topology: Option<&'a MeshTopology>,
    pub expect_product: bool,
    pub expect_cells_flag: bool,
    pub expect_conservative_built: bool,
}

pub struct CachedRemapBundle {
    pub weights: NearestCellWeights,
    pub off_mesh_points: usize,
    pub boundary_zone: Option<(usize, usize)>,
    pub product: Option<CachedProductPayload>,
    pub weights_load_seconds: f64,
    pub product_load_seconds: f64,
}

pub struct CachedProductPayload {
    pub cells: bool,
    pub linear: LinearWeights,
    pub conservative: ConservativeWeights,
    pub conservative_built: bool,
    pub area_unit: Vec<f64>,
    pub sha256: String,
}

impl CachedProductPayload {
    pub fn into_remap<'a>(self, nearest: &'a NearestCellWeights, load_seconds: f64) -> ProductRemap<'a> {
        ProductRemap {
            nearest,
            cells: self.cells,
            linear: self.linear,
            conservative: self.conservative,
            conservative_built: self.conservative_built,
            area_unit: self.area_unit,
            sha256: self.sha256,
            build_seconds: load_seconds,
        }
    }
}

fn is_valid_cache_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn remap_cache_dir() -> Option<std::path::PathBuf> {
    if let Ok(v) = std::env::var("GPUWM_REMAP_CACHE") {
        let t = v.trim().to_ascii_lowercase();
        if matches!(t.as_str(), "0" | "false" | "off" | "no") {
            return None;
        }
    }
    if let Ok(dir) = std::env::var("GPUWM_REMAP_CACHE_DIR") {
        if !dir.trim().is_empty() {
            return Some(std::path::PathBuf::from(dir));
        }
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(std::path::PathBuf::from(home).join(".cache").join("rw-mpas").join("remap-v3"))
}

pub fn remap_cache_key(
    mesh_sha256: &str,
    window_name: &str,
    window_spec_compact: &str,
    remap_mode: &str,
    keep_boundary_zone: bool,
    footprint_factor: f64,
) -> String {
    remap_cache_key_with_contract(
        mesh_sha256,
        window_name,
        window_spec_compact,
        remap_mode,
        keep_boundary_zone,
        footprint_factor,
        REMAP_NUMERICAL_CONTRACT_VERSION,
    )
}

pub fn remap_cache_key_with_contract(
    mesh_sha256: &str,
    window_name: &str,
    window_spec_compact: &str,
    remap_mode: &str,
    keep_boundary_zone: bool,
    footprint_factor: f64,
    numerical_contract_version: u32,
) -> String {
    let mut h = Sha256::new();
    h.update(REMAP_CACHE_MAGIC);
    h.update(REMAP_CACHE_VERSION.to_le_bytes());
    h.update(numerical_contract_version.to_le_bytes());
    h.update(crate::weights::WEIGHTS_SCHEMA.as_bytes());
    h.update([0u8]);
    h.update(crate::weights::RESAMPLE_METHOD.as_bytes());
    h.update([0u8]);
    h.update(PRODUCT_REMAP_SCHEMA.as_bytes());
    h.update([0u8]);
    h.update(mesh_sha256.as_bytes());
    h.update([0u8]);
    h.update(window_name.as_bytes());
    h.update([0u8]);
    h.update(window_spec_compact.as_bytes());
    h.update([0u8]);
    h.update(remap_mode.as_bytes());
    h.update([0u8]);
    h.update([u8::from(keep_boundary_zone)]);
    h.update(footprint_factor.to_le_bytes());
    h.update(CONSERVATIVE_SAMPLES_PER_CELL.to_le_bytes());
    h.update(CONSERVATIVE_MIN_SIDE.to_le_bytes());
    h.update(CONSERVATIVE_MAX_SIDE.to_le_bytes());
    crate::weights::hex(&h.finalize())
}

struct HashingBufReader<R: std::io::Read> {
    reader: std::io::BufReader<R>,
    hasher: Sha256,
    remaining_payload: u64,
    scratch: Vec<u8>,
}

impl<R: std::io::Read> HashingBufReader<R> {
    fn new(inner: R, total_file_len: u64) -> Option<Self> {
        if total_file_len < 32 {
            return None;
        }
        Some(Self {
            reader: std::io::BufReader::with_capacity(CACHE_IO_BUF_BYTES, inner),
            hasher: Sha256::new(),
            remaining_payload: total_file_len - 32,
            scratch: vec![0u8; CACHE_CHUNK_BYTES],
        })
    }

    fn read_exact_hashed(&mut self, buf: &mut [u8]) -> Option<()> {
        let len_u64 = buf.len() as u64;
        if len_u64 > self.remaining_payload {
            return None;
        }
        std::io::Read::read_exact(&mut self.reader, buf).ok()?;
        self.hasher.update(&*buf);
        self.remaining_payload -= len_u64;
        Some(())
    }

    fn read_u8(&mut self) -> Option<u8> {
        let mut b = [0u8; 1];
        self.read_exact_hashed(&mut b)?;
        Some(b[0])
    }

    fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn read_u32(&mut self) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_exact_hashed(&mut b)?;
        Some(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_exact_hashed(&mut b)?;
        Some(u64::from_le_bytes(b))
    }

    fn read_usize(&mut self) -> Option<usize> {
        usize::try_from(self.read_u64()?).ok()
    }

    fn read_string(&mut self, max_len: usize) -> Option<String> {
        let len = self.read_usize()?;
        if len > max_len || (len as u64) > self.remaining_payload {
            return None;
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).ok()?;
        bytes.resize(len, 0u8);
        self.read_exact_hashed(&mut bytes)?;
        String::from_utf8(bytes).ok()
    }

    fn read_i32_vec(&mut self, expected_len: usize) -> Option<Vec<i32>> {
        let len = self.read_usize()?;
        if len != expected_len {
            return None;
        }
        let bytes_needed = (len as u64).checked_mul(4)?;
        if bytes_needed > self.remaining_payload {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        let elems_per_chunk = self.scratch.len() / 4;
        let mut left = len;
        while left > 0 {
            let n = left.min(elems_per_chunk);
            let mut buf = std::mem::take(&mut self.scratch);
            let res = self.read_exact_hashed(&mut buf[..n * 4]);
            if res.is_none() {
                self.scratch = buf;
                return None;
            }
            for c in buf[..n * 4].chunks_exact(4) {
                out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            self.scratch = buf;
            left -= n;
        }
        Some(out)
    }

    fn read_u32_vec_exact(&mut self, expected_len: usize) -> Option<Vec<u32>> {
        let len = self.read_usize()?;
        if len != expected_len {
            return None;
        }
        let bytes_needed = (len as u64).checked_mul(4)?;
        if bytes_needed > self.remaining_payload {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        let elems_per_chunk = self.scratch.len() / 4;
        let mut left = len;
        while left > 0 {
            let n = left.min(elems_per_chunk);
            let mut buf = std::mem::take(&mut self.scratch);
            let res = self.read_exact_hashed(&mut buf[..n * 4]);
            if res.is_none() {
                self.scratch = buf;
                return None;
            }
            for c in buf[..n * 4].chunks_exact(4) {
                out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            self.scratch = buf;
            left -= n;
        }
        Some(out)
    }

    fn read_f64_vec_exact(&mut self, expected_len: usize) -> Option<Vec<f64>> {
        let len = self.read_usize()?;
        if len != expected_len {
            return None;
        }
        let bytes_needed = (len as u64).checked_mul(8)?;
        if bytes_needed > self.remaining_payload {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        let elems_per_chunk = self.scratch.len() / 8;
        let mut left = len;
        while left > 0 {
            let n = left.min(elems_per_chunk);
            let mut buf = std::mem::take(&mut self.scratch);
            let res = self.read_exact_hashed(&mut buf[..n * 8]);
            if res.is_none() {
                self.scratch = buf;
                return None;
            }
            for c in buf[..n * 8].chunks_exact(8) {
                out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
            }
            self.scratch = buf;
            left -= n;
        }
        Some(out)
    }

    fn read_u32_triples(&mut self, expected_len: usize) -> Option<Vec<[u32; 3]>> {
        let len = self.read_usize()?;
        if len != expected_len {
            return None;
        }
        let bytes_needed = (len as u64).checked_mul(12)?;
        if bytes_needed > self.remaining_payload {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        let elems_per_chunk = self.scratch.len() / 12;
        let mut left = len;
        while left > 0 {
            let n = left.min(elems_per_chunk);
            let mut buf = std::mem::take(&mut self.scratch);
            let res = self.read_exact_hashed(&mut buf[..n * 12]);
            if res.is_none() {
                self.scratch = buf;
                return None;
            }
            for c in buf[..n * 12].chunks_exact(12) {
                out.push([
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    u32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                ]);
            }
            self.scratch = buf;
            left -= n;
        }
        Some(out)
    }

    fn read_f32_triples(&mut self, expected_len: usize) -> Option<Vec<[f32; 3]>> {
        let len = self.read_usize()?;
        if len != expected_len {
            return None;
        }
        let bytes_needed = (len as u64).checked_mul(12)?;
        if bytes_needed > self.remaining_payload {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        let elems_per_chunk = self.scratch.len() / 12;
        let mut left = len;
        while left > 0 {
            let n = left.min(elems_per_chunk);
            let mut buf = std::mem::take(&mut self.scratch);
            let res = self.read_exact_hashed(&mut buf[..n * 12]);
            if res.is_none() {
                self.scratch = buf;
                return None;
            }
            for c in buf[..n * 12].chunks_exact(12) {
                out.push([
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                ]);
            }
            self.scratch = buf;
            left -= n;
        }
        Some(out)
    }

    fn finish_and_verify(mut self) -> Option<()> {
        if self.remaining_payload != 0 {
            return None;
        }
        let mut expected = [0u8; 32];
        std::io::Read::read_exact(&mut self.reader, &mut expected).ok()?;
        let mut extra = [0u8; 1];
        if std::io::Read::read(&mut self.reader, &mut extra).ok()? != 0 {
            return None;
        }
        let actual = self.hasher.finalize();
        if actual.as_slice() != expected.as_slice() {
            return None;
        }
        Some(())
    }
}

struct HashingBufWriter<W: std::io::Write> {
    writer: std::io::BufWriter<W>,
    hasher: Sha256,
    scratch: Vec<u8>,
}

impl<W: std::io::Write> HashingBufWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            writer: std::io::BufWriter::with_capacity(CACHE_IO_BUF_BYTES, inner),
            hasher: Sha256::new(),
            scratch: Vec::with_capacity(CACHE_CHUNK_BYTES),
        }
    }

    fn write_hashed(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.hasher.update(bytes);
        std::io::Write::write_all(&mut self.writer, bytes)
    }

    fn flush_scratch(&mut self) -> std::io::Result<()> {
        if !self.scratch.is_empty() {
            self.hasher.update(&self.scratch);
            std::io::Write::write_all(&mut self.writer, &self.scratch)?;
            self.scratch.clear();
        }
        Ok(())
    }

    fn write_u8(&mut self, v: u8) -> std::io::Result<()> {
        self.write_hashed(&[v])
    }

    fn write_u32(&mut self, v: u32) -> std::io::Result<()> {
        self.write_hashed(&v.to_le_bytes())
    }

    fn write_u64(&mut self, v: u64) -> std::io::Result<()> {
        self.write_hashed(&v.to_le_bytes())
    }

    fn write_string(&mut self, s: &str) -> std::io::Result<()> {
        self.write_u64(s.len() as u64)?;
        self.write_hashed(s.as_bytes())
    }

    fn write_i32_slice(&mut self, slice: &[i32]) -> std::io::Result<()> {
        self.write_u64(slice.len() as u64)?;
        self.scratch.clear();
        for &v in slice {
            if self.scratch.len() + 4 > CACHE_CHUNK_BYTES {
                self.flush_scratch()?;
            }
            self.scratch.extend_from_slice(&v.to_le_bytes());
        }
        self.flush_scratch()
    }

    fn write_u32_slice(&mut self, slice: &[u32]) -> std::io::Result<()> {
        self.write_u64(slice.len() as u64)?;
        self.scratch.clear();
        for &v in slice {
            if self.scratch.len() + 4 > CACHE_CHUNK_BYTES {
                self.flush_scratch()?;
            }
            self.scratch.extend_from_slice(&v.to_le_bytes());
        }
        self.flush_scratch()
    }

    fn write_f64_slice(&mut self, slice: &[f64]) -> std::io::Result<()> {
        self.write_u64(slice.len() as u64)?;
        self.scratch.clear();
        for &v in slice {
            if self.scratch.len() + 8 > CACHE_CHUNK_BYTES {
                self.flush_scratch()?;
            }
            self.scratch.extend_from_slice(&v.to_le_bytes());
        }
        self.flush_scratch()
    }

    fn write_u32_triples(&mut self, slice: &[[u32; 3]]) -> std::io::Result<()> {
        self.write_u64(slice.len() as u64)?;
        self.scratch.clear();
        for tri in slice {
            if self.scratch.len() + 12 > CACHE_CHUNK_BYTES {
                self.flush_scratch()?;
            }
            self.scratch.extend_from_slice(&tri[0].to_le_bytes());
            self.scratch.extend_from_slice(&tri[1].to_le_bytes());
            self.scratch.extend_from_slice(&tri[2].to_le_bytes());
        }
        self.flush_scratch()
    }

    fn write_f32_triples(&mut self, slice: &[[f32; 3]]) -> std::io::Result<()> {
        self.write_u64(slice.len() as u64)?;
        self.scratch.clear();
        for tri in slice {
            if self.scratch.len() + 12 > CACHE_CHUNK_BYTES {
                self.flush_scratch()?;
            }
            self.scratch.extend_from_slice(&tri[0].to_le_bytes());
            self.scratch.extend_from_slice(&tri[1].to_le_bytes());
            self.scratch.extend_from_slice(&tri[2].to_le_bytes());
        }
        self.flush_scratch()
    }

    fn finish(mut self) -> std::io::Result<()> {
        let digest = self.hasher.finalize();
        std::io::Write::write_all(&mut self.writer, &digest)?;
        std::io::Write::flush(&mut self.writer)
    }
}

struct TempFileGuard {
    path: Option<std::path::PathBuf>,
}

impl TempFileGuard {
    fn new(path: std::path::PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

pub fn try_load_remap_cache(
    key: &str,
    mesh: &MeshCoordinates,
    expect: &RemapCacheExpectation<'_>,
) -> Option<CachedRemapBundle> {
    let dir = remap_cache_dir()?;
    let hit = try_load_remap_cache_in(&dir, key, mesh, expect);
    if let Some(line) = unused_entry_line(&dir, key, hit.is_some()) {
        eprintln!("{line}");
    }
    hit
}

/// The line that names a kept entry the caller is about to rebuild; `None` when the entry was used or there is none.
/// THE BREAKAGE THIS PREVENTS: the caller rebuilds and rewrites a refused entry, so a cache folder that keeps being
/// refused cost the slow build on every call with nothing said.
fn unused_entry_line(dir: &Path, key: &str, used: bool) -> Option<String> {
    if used || !is_valid_cache_key(key) {
        return None;
    }
    let path = dir.join(format!("{key}.bin"));
    path.is_file().then(|| {
        format!(
            "rw-mpas: remap cache entry {} was not used (it does not match the live mesh, is damaged, or is of another \
             cache version); the map is rebuilt and the entry rewritten where the folder allows",
            path.display()
        )
    })
}

pub fn try_load_remap_cache_in(
    dir: &Path,
    key: &str,
    mesh: &MeshCoordinates,
    expect: &RemapCacheExpectation<'_>,
) -> Option<CachedRemapBundle> {
    if !is_valid_cache_key(key) {
        return None;
    }
    if expect.spacing_metres.len() != mesh.n_cells() || expect.tree.len() != mesh.n_cells() {
        return None;
    }
    if expect.expect_product {
        match expect.topology {
            Some(t) if t.n_cells == mesh.n_cells() && t.area_unit.len() == mesh.n_cells() => {}
            _ => return None,
        }
    }

    let path = dir.join(format!("{key}.bin"));
    let file = std::fs::File::open(&path).ok()?;
    let total_len = file.metadata().ok()?.len();
    let mut r = HashingBufReader::new(file, total_len)?;

    let t_weights = std::time::Instant::now();
    let mut magic = [0u8; 8];
    r.read_exact_hashed(&mut magic)?;
    if &magic != REMAP_CACHE_MAGIC {
        return None;
    }
    if r.read_u32()? != REMAP_CACHE_VERSION {
        return None;
    }
    if r.read_u32()? != REMAP_NUMERICAL_CONTRACT_VERSION {
        return None;
    }
    let stored_key = r.read_string(128)?;
    if stored_key != key {
        return None;
    }
    let stored_mode = r.read_string(64)?;
    if stored_mode != expect.remap_mode {
        return None;
    }
    let stored_keep_bdy = r.read_bool()?;
    if stored_keep_bdy != expect.keep_boundary_zone {
        return None;
    }
    let n_cells = r.read_usize()?;
    let ny = r.read_usize()?;
    let nx = r.read_usize()?;
    let (exp_ny, exp_nx) = expect.window.shape().ok()?;
    if n_cells != mesh.n_cells() || ny != exp_ny || nx != exp_nx {
        return None;
    }
    let n_target = ny.checked_mul(nx)?;

    let stored_weights_sha = r.read_string(128)?;
    let cell_index = r.read_i32_vec(n_target)?;

    let has_product = r.read_bool()?;
    if has_product != expect.expect_product {
        return None;
    }
    let weights_io_s = t_weights.elapsed().as_secs_f64();

    let t_prod_io = std::time::Instant::now();
    let product_raw = if has_product {
        let cells_flag = r.read_bool()?;
        let conservative_built = r.read_bool()?;
        if cells_flag != expect.expect_cells_flag
            || conservative_built != expect.expect_conservative_built
        {
            return None;
        }
        let stored_prod_sha = r.read_string(128)?;
        let contained = r.read_usize()?;
        let widened = r.read_usize()?;
        let clamped = r.read_usize()?;
        let linear_cells = r.read_u32_triples(n_target)?;
        let linear_weights = r.read_f32_triples(n_target)?;

        let samples_min = r.read_u32()?;
        let samples_max = r.read_u32()?;
        let samples_total = r.read_u64()?;
        let expected_offsets = if conservative_built {
            n_target.checked_add(1)?
        } else {
            1
        };
        let offsets = r.read_u32_vec_exact(expected_offsets)?;
        // Validate CSR offset invariants BEFORE allocating `cons_cells` or `overlap`.
        if offsets.first().copied() != Some(0) {
            return None;
        }
        if conservative_built {
            if offsets.windows(2).any(|w| w[1] < w[0]) {
                return None;
            }
            if samples_min > samples_max {
                return None;
            }
        } else if samples_min != 0 || samples_max != 0 || samples_total != 0 {
            return None;
        }
        let expected_entries = usize::try_from(*offsets.last()?).ok()?;
        if !conservative_built && expected_entries != 0 {
            return None;
        }
        let cons_cells = r.read_u32_vec_exact(expected_entries)?;
        let overlap = r.read_f64_vec_exact(expected_entries)?;

        Some((
            stored_prod_sha,
            cells_flag,
            conservative_built,
            LinearWeights {
                cells: linear_cells,
                weights: linear_weights,
                contained,
                widened,
                clamped,
            },
            offsets,
            cons_cells,
            overlap,
            samples_min,
            samples_max,
            samples_total,
        ))
    } else {
        None
    };

    // Verify full-file SHA-256 trailer and exact EOF before accepting any payload.
    let t_trailer = std::time::Instant::now();
    r.finish_and_verify()?;
    let trailer_s = t_trailer.elapsed().as_secs_f64();
    let prod_io_s = if product_raw.is_some() {
        t_prod_io.elapsed().as_secs_f64()
    } else {
        0.0
    };

    // Recompute window coordinates, the nearest cell of every point (the live
    // tree, seeded with the cached cell), great-circle distances, footprint
    // mask, boundary-zone mask, and weights_digest from the live mesh & policy.
    let t_weights_verify = std::time::Instant::now();
    let tree = expect.tree;
    if !tree.is_built_from(mesh) {
        return None;
    }
    let (target_latitude, target_longitude) = expect.window.coordinates().ok()?;
    if target_latitude.len() != n_target || target_longitude.len() != n_target {
        return None;
    }
    if cell_index.par_iter().any(|&c| c < 0 || (c as usize) >= n_cells) {
        return None;
    }
    // The cold build's own query (`build_weights_on`: `tree.nearest`), seeded: `nearest_with_hint` returns the same
    // cell and the same squared chord bit for bit, so a cached cell that is not the tree's nearest is refused here.
    let distance_km: Vec<f32> = (0..n_target)
        .into_par_iter()
        .map(|slot| {
            let c = cell_index[slot] as u32;
            let t = unit_vector(target_latitude[slot], target_longitude[slot]);
            let (idx, chord_squared) = tree.nearest_with_hint(t, c);
            if idx != c {
                return None;
            }
            let chord = chord_squared.sqrt();
            Some((2.0 * libm::asin((chord / 2.0).clamp(0.0, 1.0)) * MPAS_EARTH_RADIUS_M / 1000.0) as f32)
        })
        .collect::<Option<Vec<f32>>>()?;
    let spec_compact = expect.window.spec_json_compact();
    let recomputed_weights_sha = crate::weights::weights_digest(
        expect.window_name,
        &spec_compact,
        &mesh.source_sha256,
        &cell_index,
    );
    if recomputed_weights_sha != stored_weights_sha {
        return None;
    }
    let mut weights = NearestCellWeights {
        window_name: expect.window_name.to_string(),
        window: expect.window.clone(),
        target_latitude,
        target_longitude,
        cell_index,
        off_mesh: Vec::new(),
        distance_km,
        n_cells,
        ny,
        nx,
        mesh_path: mesh.source_path.display().to_string(),
        mesh_sha256: mesh.source_sha256.clone(),
        mesh_angle_units: mesh.angle_units,
        weights_sha256: recomputed_weights_sha.clone(),
        build_seconds: 0.0,
    };
    let off_mesh_points = weights
        .mark_footprint(expect.spacing_metres, expect.footprint_factor)
        .ok()?;
    let boundary_zone = match expect.boundary_rings {
        Some(rings) => {
            let zone_cells = rings.iter().filter(|&&r| r > 0).count();
            let hidden = if expect.keep_boundary_zone {
                0
            } else {
                weights.mask_boundary_zone(rings).ok()?
            };
            Some((zone_cells, hidden))
        }
        None => None,
    };
    let weights_load_seconds = weights_io_s
        + t_weights_verify.elapsed().as_secs_f64()
        + if product_raw.is_none() { trailer_s } else { 0.0 };
    weights.build_seconds = weights_load_seconds;

    // Rebuild the triangle weights from the verified nearest cells and the live
    // triangles, re-integrate every conservative row by the live quadrature,
    // and refuse the entry unless both equal the cached tables bit for bit.
    let t_prod_verify = std::time::Instant::now();
    let verified_product = match product_raw {
        None => None,
        Some((
            stored_prod_sha,
            cells_flag,
            conservative_built,
            cached_linear,
            offsets,
            cons_cells,
            overlap,
            samples_min,
            samples_max,
            samples_total,
        )) => {
            let topology = expect.topology?;
            validate_linear_weights(&cached_linear, n_target, n_cells).ok()?;
            let targets: Vec<[f64; 3]> = weights
                .target_latitude
                .par_iter()
                .zip(weights.target_longitude.par_iter())
                .map(|(&la, &lo)| unit_vector(la, lo))
                .collect();
            let linear = build_linear(tree.points(), topology, &weights.cell_index, &targets);
            if !same_linear(&linear, &cached_linear) {
                return None;
            }
            drop(cached_linear);
            let conservative = if conservative_built {
                if cons_cells.par_iter().any(|&cid| (cid as usize) >= n_cells) {
                    return None;
                }
                let cached = ConservativeWeights {
                    offsets,
                    cells: cons_cells,
                    overlap,
                    pixel_area: Vec::new(),
                    samples_min,
                    samples_max,
                    samples_total,
                    sampled_cell_area: Vec::new(),
                };
                verify_conservative_against_mesh(
                    tree,
                    expect.spacing_metres,
                    n_cells,
                    &targets,
                    ny,
                    nx,
                    &weights.off_mesh,
                    &weights.cell_index,
                    &cached,
                )?
            } else {
                ConservativeWeights {
                    offsets,
                    cells: cons_cells,
                    overlap,
                    pixel_area: Vec::new(),
                    samples_min: 0,
                    samples_max: 0,
                    samples_total: 0,
                    sampled_cell_area: Vec::new(),
                }
            };
            let recomputed_prod_sha =
                remap_digest(&recomputed_weights_sha, &linear, &conservative);
            if recomputed_prod_sha != stored_prod_sha {
                return None;
            }
            Some(CachedProductPayload {
                cells: cells_flag,
                linear,
                conservative,
                conservative_built,
                area_unit: topology.area_unit.clone(),
                sha256: recomputed_prod_sha,
            })
        }
    };
    let product_load_seconds = if verified_product.is_some() {
        prod_io_s + t_prod_verify.elapsed().as_secs_f64()
    } else {
        0.0
    };

    Some(CachedRemapBundle {
        weights,
        off_mesh_points,
        boundary_zone,
        product: verified_product,
        weights_load_seconds,
        product_load_seconds,
    })
}

pub fn save_remap_cache(
    key: &str,
    remap_mode: &str,
    keep_boundary_zone: bool,
    weights: &NearestCellWeights,
    product: Option<&ProductRemap<'_>>,
) {
    let Some(dir) = remap_cache_dir() else {
        return;
    };
    save_remap_cache_in(&dir, key, remap_mode, keep_boundary_zone, weights, product);
}

pub fn save_remap_cache_in(
    dir: &Path,
    key: &str,
    remap_mode: &str,
    keep_boundary_zone: bool,
    weights: &NearestCellWeights,
    product: Option<&ProductRemap<'_>>,
) {
    if !is_valid_cache_key(key) {
        return;
    }
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let path = dir.join(format!("{key}.bin"));

    // Exclusively create a unique temporary file so concurrent workers across
    // PID namespaces or shared filesystems can never clobber each other's temp.
    static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut opened: Option<(std::path::PathBuf, std::fs::File)> = None;
    for attempt in 0u64..64 {
        let seq = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let candidate = dir.join(format!("{key}.{pid}.{nanos:x}.{seq}.{attempt}.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                opened = Some((candidate, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return,
        }
    }
    let Some((tmp_path, file)) = opened else {
        return;
    };
    let mut guard = TempFileGuard::new(tmp_path.clone());

    let write_res = (|| -> std::io::Result<()> {
        let mut w = HashingBufWriter::new(file);
        w.write_hashed(REMAP_CACHE_MAGIC)?;
        w.write_u32(REMAP_CACHE_VERSION)?;
        w.write_u32(REMAP_NUMERICAL_CONTRACT_VERSION)?;
        w.write_string(key)?;
        w.write_string(remap_mode)?;
        w.write_u8(u8::from(keep_boundary_zone))?;
        w.write_u64(weights.n_cells as u64)?;
        w.write_u64(weights.ny as u64)?;
        w.write_u64(weights.nx as u64)?;
        w.write_string(&weights.weights_sha256)?;
        w.write_i32_slice(&weights.cell_index)?;
        match product {
            Some(p) => {
                w.write_u8(1)?;
                w.write_u8(u8::from(p.cells))?;
                w.write_u8(u8::from(p.conservative_built))?;
                w.write_string(&p.sha256)?;
                w.write_u64(p.linear.contained as u64)?;
                w.write_u64(p.linear.widened as u64)?;
                w.write_u64(p.linear.clamped as u64)?;
                w.write_u32_triples(&p.linear.cells)?;
                w.write_f32_triples(&p.linear.weights)?;
                w.write_u32(p.conservative.samples_min)?;
                w.write_u32(p.conservative.samples_max)?;
                w.write_u64(p.conservative.samples_total)?;
                w.write_u32_slice(&p.conservative.offsets)?;
                w.write_u32_slice(&p.conservative.cells)?;
                w.write_f64_slice(&p.conservative.overlap)?;
            }
            None => {
                w.write_u8(0)?;
            }
        }
        w.finish()
    })();

    if write_res.is_ok() && std::fs::rename(&tmp_path, &path).is_ok() {
        // Atomic publish succeeded (healing any prior rejected/corrupt entry).
        guard.disarm();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An icosahedron-derived toy mesh: 12 generators, their 20 triangles as
    /// vertices.  Enough for exactness and conservation checks on the sphere.
    fn icosahedron() -> (Vec<[f64; 3]>, MeshTopology) {
        let t = (1.0 + 5f64.sqrt()) / 2.0;
        let raw = [
            [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
            [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
            [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
        ];
        let centres: Vec<[f64; 3]> = raw.iter().map(|v| normalized(*v)).collect();
        let faces: [[u32; 3]; 20] = [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ];
        let mut vertex_offsets = vec![0u32];
        let mut vertices = Vec::new();
        for c in 0..12u32 {
            for (f, face) in faces.iter().enumerate() {
                if face.contains(&c) {
                    vertices.push(f as u32);
                }
            }
            vertex_offsets.push(vertices.len() as u32);
        }
        let area = 4.0 * std::f64::consts::PI / 12.0;
        (
            centres,
            MeshTopology {
                n_cells: 12,
                cells_on_vertex: faces.to_vec(),
                vertex_offsets,
                vertices,
                area_unit: vec![area; 12],
            },
        )
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn barycentric_reproduces_the_vertices_and_sums_to_one() {
        let a = normalized([1.0, 0.0, 0.0]);
        let b = normalized([0.0, 1.0, 0.0]);
        let c = normalized([0.0, 0.0, 1.0]);
        assert_eq!(spherical_barycentric(a, a, b, c).map(|w| w.map(|x| (x * 1e12).round())), Some([1e12, 0.0, 0.0]));
        let p = normalized([0.3, 0.3, 0.4]);
        let w = spherical_barycentric(p, a, b, c).unwrap();
        assert!((w[0] + w[1] + w[2] - 1.0).abs() < 1e-14);
        assert!(min3(&w) > 0.0);
        // The far side of the sphere is no triangle's interior.
        assert!(spherical_barycentric([-p[0], -p[1], -p[2]], a, b, c).is_none());
    }

    /// The interpolant through cell values f(x) = a . x is exactly the
    /// gnomonic-plane linear function, so a field linear in the 3-D position
    /// comes back to round-off after normalising by the projection.
    #[test]
    fn linear_weights_reproduce_a_field_linear_in_position() {
        let (centres, topo) = icosahedron();
        let coeff = [0.7, -1.3, 2.1];
        let mut state = 7u64;
        let targets: Vec<[f64; 3]> = (0..4000)
            .map(|_| normalized([lcg(&mut state) - 0.5, lcg(&mut state) - 0.5, lcg(&mut state) - 0.5]))
            .collect();
        let tree = KdTree::build(centres.clone());
        let nearest: Vec<i32> = targets.iter().map(|p| tree.nearest(*p).0 as i32).collect();
        let lw = build_linear(&centres, &topo, &nearest, &targets);
        assert_eq!(lw.clamped, 0, "a closed mesh has a triangle for every point");
        for (k, p) in targets.iter().enumerate() {
            let tri = lw.cells[k];
            let (a, b, c) = (centres[tri[0] as usize], centres[tri[1] as usize], centres[tri[2] as usize]);
            // Exact linear interpolation of g(x)=coeff.x over the planar
            // triangle at the radial projection q of p onto it.
            let n = cross([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
            let s = dot(n, a) / dot(n, *p);
            let q = [p[0] * s, p[1] * s, p[2] * s];
            let want = dot(coeff, q);
            let got: f64 = (0..3)
                .map(|i| f64::from(lw.weights[k][i]) * dot(coeff, centres[tri[i] as usize]))
                .sum();
            assert!((got - want).abs() < 1e-5, "point {k}: {got} vs {want}");
        }
    }

    #[test]
    fn conservative_weights_tile_the_sphere_and_conserve() {
        let (centres, topo) = icosahedron();
        // A global 2-degree lat-lon grid of pixel centres.
        let (ny, nx) = (90usize, 180usize);
        let mut grid = Vec::with_capacity(ny * nx);
        for j in 0..ny {
            let lat = -90.0 + 1.0 + 2.0 * j as f64;
            for i in 0..nx {
                let lon = -180.0 + 1.0 + 2.0 * i as f64;
                grid.push(unit_vector(lat, lon));
            }
        }
        let tree = KdTree::build(centres.clone());
        let spacing = vec![7.0e6; 12];
        let cw = build_conservative(&tree, &spacing, 12, &grid, ny, nx, &[]);
        let total: f64 = cw.pixel_area.iter().sum();
        assert!((total / (4.0 * std::f64::consts::PI) - 1.0).abs() < 1e-5, "pixels tile the sphere: {total}");
        for (c, s) in cw.sampled_cell_area.iter().enumerate() {
            assert!((s / topo.area_unit[c] - 1.0).abs() < 0.01, "cell {c} sampled area {s}");
        }
        let values: Vec<f32> = (0..12).map(|c| (c as f32) * 1.5 + 0.25).collect();
        let out = cw.gather(&values, 1);
        let (mesh, grid_integral, covered) = cw.budget(&values, &topo.area_unit, &out);
        assert!((covered - 1.0).abs() < 1e-5);
        assert!((grid_integral / mesh - 1.0).abs() < 2e-3, "{grid_integral} vs {mesh}");
        // A uniform field stays exactly uniform: every pixel is a mean.
        let flat = cw.gather(&vec![3.5f32; 12], 1);
        assert!(flat.iter().all(|v| (*v - 3.5).abs() < 1e-5));
    }

    #[test]
    fn remap_cache_round_trips_derives_areas_and_masks_heals_and_handles_concurrency() {
        let (centres, topo) = icosahedron();
        let mesh = MeshCoordinates {
            latitude_degrees: centres.iter().map(|c| c[2].asin().to_degrees()).collect(),
            longitude_degrees: centres.iter().map(|c| c[1].atan2(c[0]).to_degrees()).collect(),
            source_path: std::path::PathBuf::from("test.grid.nc"),
            source_sha256: "abc123".to_string(),
            angle_units: crate::weights::AngleUnits::Declared,
        };
        let window = crate::window::Window::named("focus").unwrap();
        let tree = crate::weights::KdTree::build_from_mesh(&mesh);
        let spacing = vec![7.0e6; 12];
        let rings = vec![1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut weights = crate::weights::build_weights_on(&mesh, &tree, "focus", &window).unwrap();
        let off = weights
            .mark_footprint(&spacing, crate::weights::ON_MESH_SPACING_FACTOR)
            .unwrap();
        let hidden = weights.mask_boundary_zone(&rings).unwrap();
        let remap = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        let key = remap_cache_key(
            &mesh.source_sha256,
            "focus",
            &window.spec_json_compact(),
            "product",
            false,
            crate::weights::ON_MESH_SPACING_FACTOR,
        );
        let key_v2 = remap_cache_key_with_contract(
            &mesh.source_sha256,
            "focus",
            &window.spec_json_compact(),
            "product",
            false,
            crate::weights::ON_MESH_SPACING_FACTOR,
            REMAP_NUMERICAL_CONTRACT_VERSION + 1,
        );
        assert_ne!(key, key_v2, "contract version must invalidate cache key");

        let dir = std::env::temp_dir().join(format!("rw_mpas_remap_cache_v3_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let expect = RemapCacheExpectation {
            window_name: "focus",
            window: &window,
            remap_mode: "product",
            keep_boundary_zone: false,
            footprint_factor: crate::weights::ON_MESH_SPACING_FACTOR,
            spacing_metres: &spacing,
            boundary_rings: Some(&rings),
            tree: &tree,
            topology: Some(&topo),
            expect_product: true,
            expect_cells_flag: false,
            expect_conservative_built: true,
        };
        assert!(try_load_remap_cache_in(&dir, "../evil", &mesh, &expect).is_none());

        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&remap));

        let loaded = try_load_remap_cache_in(&dir, &key, &mesh, &expect).expect("cache hit");
        assert_eq!(loaded.off_mesh_points, off);
        assert_eq!(loaded.boundary_zone, Some((3, hidden)));
        assert_eq!(loaded.weights.weights_sha256, weights.weights_sha256);
        assert_eq!(loaded.weights.cell_index, weights.cell_index);
        assert_eq!(loaded.weights.off_mesh, weights.off_mesh);
        assert_eq!(loaded.weights.distance_km, weights.distance_km);
        assert_eq!(loaded.weights.target_latitude, weights.target_latitude);
        assert_eq!(loaded.weights.target_longitude, weights.target_longitude);

        let prod = loaded
            .product
            .expect("product payload")
            .into_remap(&loaded.weights, loaded.product_load_seconds);
        assert_eq!(prod.sha256, remap.sha256);
        assert_eq!(prod.cells, remap.cells);
        assert_eq!(prod.conservative_built, remap.conservative_built);
        assert_eq!(prod.area_unit, remap.area_unit);
        assert_eq!(prod.linear.cells, remap.linear.cells);
        assert_eq!(prod.linear.weights, remap.linear.weights);
        assert_eq!(prod.conservative.offsets, remap.conservative.offsets);
        assert_eq!(prod.conservative.cells, remap.conservative.cells);
        assert_eq!(prod.conservative.overlap, remap.conservative.overlap);
        assert_eq!(prod.conservative.pixel_area, remap.conservative.pixel_area);
        assert_eq!(prod.conservative.sampled_cell_area, remap.conservative.sampled_cell_area);

        // Verify cold vs warm gathered scientific outputs (including masked cells) are bit-identical.
        let field: Vec<f32> = (0..12).map(|i| 250.0 + i as f32 * 3.25).collect();
        for class in [RemapClass::Nearest, RemapClass::Linear, RemapClass::Conservative] {
            let cold = remap.gather(class, &field, 1).unwrap();
            let warm = prod.gather(class, &field, 1).unwrap();
            assert_eq!(cold.len(), warm.len());
            for (a, b) in cold.iter().zip(warm.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch on {class:?}");
            }
        }
        let cold_cons = remap.gather(RemapClass::Conservative, &field, 1).unwrap();
        let warm_cons = prod.gather(RemapClass::Conservative, &field, 1).unwrap();
        let cold_b = remap.conservative.budget(&field, &remap.area_unit, &cold_cons);
        let warm_b = prod.conservative.budget(&field, &prod.area_unit, &warm_cons);
        assert_eq!(cold_b.0.to_bits(), warm_b.0.to_bits());
        assert_eq!(cold_b.1.to_bits(), warm_b.1.to_bits());
        assert_eq!(cold_b.2.to_bits(), warm_b.2.to_bits());

        // Independent checksum test: start from a KNOWN-VALID cache entry, flip 1 byte -> miss, then heal!
        let path = dir.join(format!("{key}.bin"));
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_some());
        let mut valid_bytes = std::fs::read(&path).unwrap();
        let mid = valid_bytes.len() / 2;
        valid_bytes[mid] ^= 0xFF;
        std::fs::write(&path, &valid_bytes).unwrap();
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_none(), "single-byte flip must fail checksum");
        // The refused entry is named; a used one, and a key with no entry, say nothing.
        let line = unused_entry_line(&dir, &key, false).expect("a refused entry is named");
        assert!(line.contains(&path.display().to_string()) && line.contains("was not used"), "{line}");
        assert!(unused_entry_line(&dir, &key, true).is_none());
        assert!(unused_entry_line(&dir, &"0".repeat(64), false).is_none());
        assert!(unused_entry_line(&dir, "../evil", false).is_none());
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&remap));
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_some(), "healing save must restore cache hit");

        // Reject mismatched mode expectation even with a valid checksum.
        let wrong_mode = RemapCacheExpectation {
            expect_cells_flag: true,
            ..expect
        };
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &wrong_mode).is_none());

        // Reject logically bad checksum-valid cache: NaN linear weight.
        let mut bad_remap = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        bad_remap.linear.weights[0] = [f32::NAN, 0.0, 0.0];
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&bad_remap));
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_none());

        // Reject logically bad checksum-valid cache: offsets[0] != 0.
        let mut bad_csr = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        bad_csr.conservative.offsets[0] = 1;
        bad_csr.sha256 = remap_digest(&weights.weights_sha256, &bad_csr.linear, &bad_csr.conservative);
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&bad_csr));
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_none());

        // Concurrent first-use writers/readers must never produce a corrupt file or leftover temp.
        let _ = std::fs::remove_file(&path);
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&remap));
                    let hit = try_load_remap_cache_in(&dir, &key, &mesh, &expect);
                    assert!(hit.is_some());
                });
            }
        });
        let leftover_tmps = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(leftover_tmps, 0, "no temporary cache files may remain");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A finer toy than the icosahedron: 642 generators (the icosahedron refined twice, each new generator the
    /// normalised midpoint of an edge), with their Delaunay triangles, so a window pixel overlaps several cells.
    fn refined_sphere() -> (MeshCoordinates, MeshTopology, Vec<f64>) {
        let (ico, topo0) = icosahedron();
        let mut pts = ico.clone();
        let mut faces: Vec<[u32; 3]> = topo0.cells_on_vertex.clone();
        for _ in 0..3 {
            let mut mid = std::collections::HashMap::new();
            let mut next = Vec::with_capacity(faces.len() * 4);
            let mut midpoint = |a: u32, b: u32, pts: &mut Vec<[f64; 3]>| -> u32 {
                let key = (a.min(b), a.max(b));
                *mid.entry(key).or_insert_with(|| {
                    let (p, q) = (pts[a as usize], pts[b as usize]);
                    pts.push(normalized([p[0] + q[0], p[1] + q[1], p[2] + q[2]]));
                    (pts.len() - 1) as u32
                })
            };
            for f in &faces {
                let ab = midpoint(f[0], f[1], &mut pts);
                let bc = midpoint(f[1], f[2], &mut pts);
                let ca = midpoint(f[2], f[0], &mut pts);
                next.extend_from_slice(&[[f[0], ab, ca], [f[1], bc, ab], [f[2], ca, bc], [ab, bc, ca]]);
            }
            faces = next;
        }
        let n = pts.len();
        let mut vertex_offsets = vec![0u32];
        let mut vertices = Vec::new();
        let mut of_cell: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (f, face) in faces.iter().enumerate() {
            for &c in face {
                of_cell[c as usize].push(f as u32);
            }
        }
        for list in &of_cell {
            vertices.extend_from_slice(list);
            vertex_offsets.push(vertices.len() as u32);
        }
        let area = 4.0 * std::f64::consts::PI / n as f64;
        let mesh = MeshCoordinates {
            latitude_degrees: pts.iter().map(|c| c[2].asin().to_degrees()).collect(),
            longitude_degrees: pts.iter().map(|c| c[1].atan2(c[0]).to_degrees()).collect(),
            source_path: std::path::PathBuf::from("refined.grid.nc"),
            source_sha256: "def456".to_string(),
            angle_units: crate::weights::AngleUnits::Declared,
        };
        let topo = MeshTopology {
            n_cells: n,
            cells_on_vertex: faces,
            vertex_offsets,
            vertices,
            area_unit: vec![area; n],
        };
        // About 8.6 degrees between neighbours; 12 degrees of spacing keeps every second-nearest centre on the footprint.
        let spacing = vec![12.0f64.to_radians() * MPAS_EARTH_RADIUS_M; n];
        (mesh, topo, spacing)
    }

    /// THE BREAKAGE THESE PREVENT: a checksum-valid entry that carries its own expected digests.
    /// Each forgery below is written by the cache's own writer with every digest recomputed to match, so only a
    /// check against the live mesh can refuse it. On 3.0.9 all three were accepted.
    #[test]
    fn a_forged_cache_entry_with_matching_digests_is_refused() {
        let (mesh, topo, spacing) = refined_sphere();
        let window = crate::window::Window::named("focus").unwrap();
        let tree = KdTree::build_from_mesh(&mesh);
        let mut weights = crate::weights::build_weights_on(&mesh, &tree, "focus", &window).unwrap();
        weights.mark_footprint(&spacing, crate::weights::ON_MESH_SPACING_FACTOR).unwrap();
        let remap = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        let key = remap_cache_key(
            &mesh.source_sha256,
            "focus",
            &window.spec_json_compact(),
            "product",
            false,
            crate::weights::ON_MESH_SPACING_FACTOR,
        );
        let expect = RemapCacheExpectation {
            window_name: "focus",
            window: &window,
            remap_mode: "product",
            keep_boundary_zone: false,
            footprint_factor: crate::weights::ON_MESH_SPACING_FACTOR,
            spacing_metres: &spacing,
            boundary_rings: None,
            tree: &tree,
            topology: Some(&topo),
            expect_product: true,
            expect_cells_flag: false,
            expect_conservative_built: true,
        };
        let dir = std::env::temp_dir().join(format!("rw_mpas_remap_cache_forge_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // The matching entry is accepted and gives the cold tables.
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&remap));
        let matching = try_load_remap_cache_in(&dir, &key, &mesh, &expect).expect("the matching entry is a hit");
        let prod = matching.product.expect("product");
        assert_eq!(prod.sha256, remap.sha256);
        assert_eq!(prod.conservative.overlap, remap.conservative.overlap);
        assert_eq!(prod.conservative.pixel_area, remap.conservative.pixel_area);
        assert_eq!(prod.area_unit, remap.area_unit);

        // 1. A swapped in-range nearest cell: the point's SECOND-nearest centre (inside the footprint, so no mask
        //    or row-count check sees it), its weights digest and product digest recomputed.
        let slot = weights.cell_index.len() / 2;
        let target = unit_vector(weights.target_latitude[slot], weights.target_longitude[slot]);
        let second = tree.nearest_k(target, 2)[1].0;
        let mut forged = weights.clone();
        forged.cell_index[slot] = second as i32;
        assert_ne!(forged.cell_index[slot], weights.cell_index[slot]);
        forged.weights_sha256 = crate::weights::weights_digest(
            "focus",
            &window.spec_json_compact(),
            &mesh.source_sha256,
            &forged.cell_index,
        );
        let mut forged_remap = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        forged_remap.sha256 = remap_digest(&forged.weights_sha256, &forged_remap.linear, &forged_remap.conservative);
        save_remap_cache_in(&dir, &key, "product", false, &forged, Some(&forged_remap));
        assert!(
            try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_none(),
            "a cached nearest cell that is not the tree's nearest must be refused"
        );

        // 2. A permuted overlap row: two cells' overlaps exchanged, the product digest recomputed.
        let c = &remap.conservative;
        let row = (0..c.pixel_area.len())
            .find(|&s| {
                let (lo, hi) = (c.offsets[s] as usize, c.offsets[s + 1] as usize);
                hi - lo >= 2 && c.overlap[lo] != c.overlap[lo + 1]
            })
            .expect("the refined sphere has a pixel over two cells with unequal overlaps");
        let mut permuted = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        let lo = permuted.conservative.offsets[row] as usize;
        permuted.conservative.overlap.swap(lo, lo + 1);
        permuted.sha256 = remap_digest(&weights.weights_sha256, &permuted.linear, &permuted.conservative);
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&permuted));
        assert!(
            try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_none(),
            "a permuted overlap row must be refused"
        );

        // 2b. The row's cell swapped for another in-range cell (same overlaps).
        let mut recelled = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        let first = recelled.conservative.offsets[row] as usize;
        recelled.conservative.cells[first] = (recelled.conservative.cells[first] + 7) % mesh.n_cells() as u32;
        recelled.sha256 = remap_digest(&weights.weights_sha256, &recelled.linear, &recelled.conservative);
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&recelled));
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_none(), "a swapped row cell must be refused");

        // 3. A permuted triangle weight, the product digest recomputed.
        let mut tri = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        let k = (0..tri.linear.weights.len())
            .find(|&k| tri.linear.weights[k][0] != tri.linear.weights[k][1])
            .expect("a point with unequal barycentric weights");
        tri.linear.weights[k].swap(0, 1);
        tri.sha256 = remap_digest(&weights.weights_sha256, &tri.linear, &tri.conservative);
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&tri));
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_none(), "a permuted triangle weight must be refused");

        // 4. A changed sample count with both scientific digests unchanged (R4: it changed the frame's metadata).
        let mut counted = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
        counted.conservative.samples_total += 1;
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&counted));
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_none(), "a changed sample count must be refused");

        // 5. A tree of other centres is refused, not trusted on its length.
        let mut moved = mesh.clone();
        moved.latitude_degrees[3] += 1.0e-9;
        let other_tree = KdTree::build_from_mesh(&moved);
        save_remap_cache_in(&dir, &key, "product", false, &weights, Some(&remap));
        let wrong_tree = RemapCacheExpectation { tree: &other_tree, ..expect };
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &wrong_tree).is_none());
        assert!(try_load_remap_cache_in(&dir, &key, &mesh, &expect).is_some(), "the healed matching entry is a hit");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The warm quadrature (ball test, else the tree) gives the cold build's bytes on a mesh where pixels straddle
    /// many cells, and asks the tree for only a minority of samples.
    #[test]
    fn the_warm_quadrature_is_the_cold_quadrature() {
        let (mesh, topo, spacing) = refined_sphere();
        let tree = KdTree::build_from_mesh(&mesh);
        for name in ["focus"] {
            let window = crate::window::Window::named(name).unwrap();
            let weights = crate::weights::build_weights_on(&mesh, &tree, name, &window).unwrap();
            let cold = ProductRemap::build_with_tree(&mesh, &topo, &spacing, &weights, &tree).unwrap();
            let targets: Vec<[f64; 3]> = weights
                .target_latitude
                .iter()
                .zip(weights.target_longitude.iter())
                .map(|(&la, &lo)| unit_vector(la, lo))
                .collect();
            let warm = verify_conservative_against_mesh(
                &tree,
                &spacing,
                mesh.n_cells(),
                &targets,
                weights.ny,
                weights.nx,
                &weights.off_mesh,
                &weights.cell_index,
                &cold.conservative,
            )
            .expect("a matching table verifies");
            assert_eq!(warm.offsets, cold.conservative.offsets);
            assert_eq!(warm.cells, cold.conservative.cells);
            assert!(warm.overlap.iter().zip(&cold.conservative.overlap).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(warm
                .pixel_area
                .iter()
                .zip(&cold.conservative.pixel_area)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(warm
                .sampled_cell_area
                .iter()
                .zip(&cold.conservative.sampled_cell_area)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn a_bound_linear_remap_refuses_a_tree_of_other_centres() {
        let (mesh, topo, spacing) = refined_sphere();
        let tree = KdTree::build_from_mesh(&mesh);
        let window = crate::window::Window::named("focus").unwrap();
        let weights = crate::weights::build_weights_on(&mesh, &tree, "focus", &window).unwrap();
        let targets: Vec<[f64; 3]> = weights
            .target_latitude
            .iter()
            .zip(weights.target_longitude.iter())
            .map(|(&la, &lo)| unit_vector(la, lo))
            .collect();
        let linear = build_linear(tree.points(), &topo, &weights.cell_index, &targets);
        let bound = || BoundLinear::new(linear.clone(), weights.weights_sha256.clone(), mesh.source_sha256.clone());
        let mut moved = mesh.clone();
        moved.longitude_degrees[10] += 1.0e-9;
        let other = KdTree::build_from_mesh(&moved);
        assert!(ProductRemap::build_with_bound_linear(&mesh, &topo, &spacing, &weights, &other, bound()).is_err());
        assert!(ProductRemap::build_with_bound_linear(&mesh, &topo, &spacing, &weights, &tree, bound()).is_ok());
    }

    #[test]
    fn conservative_handles_empty_and_all_masked_grids() {
        let (centres, _topo) = icosahedron();
        let tree = crate::weights::KdTree::build(centres);
        let spacing = vec![7.0e6; 12];
        let empty = build_conservative_with_nearest(&tree, &spacing, 12, &[], 0, 0, &[], None);
        assert_eq!(empty.offsets, vec![0]);
        assert!(empty.cells.is_empty());

        let ny = 40;
        let nx = 8;
        let centres = vec![[1.0, 0.0, 0.0]; ny * nx];
        let all_masked = vec![true; ny * nx];
        let masked = build_conservative_with_nearest(&tree, &spacing, 12, &centres, ny, nx, &all_masked, None);
        assert_eq!(masked.offsets.len(), ny * nx + 1);
        assert!(masked.cells.is_empty());
        assert_eq!(masked.samples_total, 0);
    }
}
