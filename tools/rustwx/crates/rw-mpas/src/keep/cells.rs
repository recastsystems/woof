//! `cells.wcc`, the cell-centre file the globe draws each cell to its own edge from: `hexcore.mesh_centres`
//! ported byte for byte (the layout is that module's docstring, and the site tool's).
//!
//! The barb ranks are chosen in numpy's `default_rng(20261124).permutation(n)` order, so that generator is here too:
//! `SeedSequence` (Melissa O'Neill's seed_seq_fe hashing, as numpy implements it), PCG64 (XSL-RR 128/64, stepped
//! then output) and the Fisher-Yates shuffle with numpy's masked rejection `random_interval`. A unit test holds it to
//! numpy's own output.

use std::path::Path;

use serde_json::{json, Value};

use super::plan::MeshArrays;
use super::KeepError;

const MAGIC: &[u8; 4] = b"WCC1";
const TRIANGLES_MAGIC: &[u8; 4] = b"WCT1";
const EARTH_KM: f64 = 6371.229;
const MAX_LEVEL: i64 = 7;
const CELLS_PER_SIDE: f64 = 64.0;
const STRIDES: [usize; 3] = [8, 4, 2];
const RANK_SEED: u32 = 20261124;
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

// --------------------------------------------------------------------------------------------- numpy's generator

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut value = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let result = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^ (result >> XSHIFT)
}

/// `np.random.SeedSequence(entropy).generate_state(4, np.uint64)` for an entropy under 2**32.
fn seed_state(entropy: u32) -> [u64; 4] {
    let entropy_array = [entropy];
    let mut pool = [0u32; 4];
    let mut hash_const = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(if i < entropy_array.len() { entropy_array[i] } else { 0 }, &mut hash_const);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                let h = hashmix(pool[i_src], &mut hash_const);
                pool[i_dst] = mix(pool[i_dst], h);
            }
        }
    }
    let mut words = [0u32; 8];
    let mut hash_const = INIT_B;
    for (i, w) in words.iter_mut().enumerate() {
        let mut data = pool[i % 4] ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        data = data.wrapping_mul(hash_const);
        *w = data ^ (data >> XSHIFT);
    }
    let mut out = [0u64; 4];
    for k in 0..4 {
        out[k] = u64::from(words[2 * k]) | (u64::from(words[2 * k + 1]) << 32);
    }
    out
}

const PCG_MULT: u128 = (0x2360_ed05_1fc6_5da4u128 << 64) | 0x4385_df64_9fcc_f645u128;

struct Pcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Pcg64 {
    fn from_seed(seed: u32) -> Pcg64 {
        let v = seed_state(seed);
        let initstate = (u128::from(v[0]) << 64) | u128::from(v[1]);
        let initseq = (u128::from(v[2]) << 64) | u128::from(v[3]);
        let mut rng = Pcg64 { state: 0, inc: (initseq << 1) | 1, has_uint32: false, uinteger: 0 };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    fn next64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }

    fn next32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    /// numpy's `random_interval`: uniform in `0..=max` by masked rejection.
    fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for s in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> s;
        }
        if max <= 0xffff_ffff {
            loop {
                let value = u64::from(self.next32()) & mask;
                if value <= max {
                    return value;
                }
            }
        }
        loop {
            let value = self.next64() & mask;
            if value <= max {
                return value;
            }
        }
    }
}

/// `np.random.default_rng(seed).permutation(n)`.
pub fn numpy_permutation(seed: u32, n: usize) -> Vec<usize> {
    let mut rng = Pcg64::from_seed(seed);
    let mut data: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.interval(i as u64) as usize;
        data.swap(i, j);
    }
    data
}

// ----------------------------------------------------------------------------------------------- the geometry

fn norm3(p: [f64; 3]) -> f64 {
    ((p[0] * p[0] + p[1] * p[1]) + p[2] * p[2]).sqrt()
}

fn unit(x: f64, y: f64, z: f64) -> [f64; 3] {
    let n = norm3([x, y, z]);
    [x / n, y / n, z / n]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// `face_uv`: the cube face and its coordinates there (u to the right, v down), both in 0..1.
fn face_uv(p: [f64; 3]) -> (usize, f64, f64) {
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

/// `barb_ranks`: greedy, in the fixed permutation order, by whole-cell strides along the neighbours.
fn barb_ranks(mesh: &MeshArrays) -> Vec<u8> {
    let n = mesh.n;
    let mut rank = vec![3u8; n];
    let order = numpy_permutation(RANK_SEED, n);
    // Each cell's neighbours (its first nEdgesOnCell slots, zero-based), flat.
    let mut offsets = Vec::with_capacity(n + 1);
    let mut near: Vec<i64> = Vec::with_capacity(n * 6);
    offsets.push(0usize);
    for i in 0..n {
        for s in 0..mesh.n_edges[i].max(0) as usize {
            near.push(mesh.cells_on_cell[i * mesh.max_edges + s] - 1);
        }
        offsets.push(near.len());
    }
    let mut seen = vec![u32::MAX; n];
    let mut stamp = 0u32;
    let (mut front, mut following): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    for (j, &stride) in STRIDES.iter().enumerate() {
        let j8 = j as u8;
        let mut blocked = vec![false; n];
        // Every cell fewer than `stride` steps from `cell` (breadth first, as the Python's set walk).
        let mut block = |cell: usize, blocked: &mut Vec<bool>| {
            stamp += 1;
            seen[cell] = stamp;
            blocked[cell] = true;
            front.clear();
            front.push(cell);
            for _ in 0..stride - 1 {
                following.clear();
                for &a in &front {
                    for &b in &near[offsets[a]..offsets[a + 1]] {
                        if b >= 0 && seen[b as usize] != stamp {
                            seen[b as usize] = stamp;
                            blocked[b as usize] = true;
                            following.push(b as usize);
                        }
                    }
                }
                std::mem::swap(&mut front, &mut following);
            }
        };
        for cell in 0..n {
            if rank[cell] < j8 {
                block(cell, &mut blocked);
            }
        }
        for &cell in &order {
            if rank[cell] < j8 || blocked[cell] {
                continue;
            }
            rank[cell] = j8;
            block(cell, &mut blocked);
        }
    }
    rank
}

fn read_f64(file: &netcrust::File, name: &str) -> Result<Vec<f64>, KeepError> {
    file.read_f64(name).map_err(|e| KeepError::Refusal(format!("mesh {name}: {e}")))
}

/// The bytes of `cells.wcc` for `mesh_path` (version 3 when the mesh holds `cellsOnVertex`, else 2) and the summary
/// `write_centres` returns (less the file's own path).
pub fn centres_file(mesh_path: &Path, mesh: &MeshArrays) -> Result<(Vec<u8>, Value), KeepError> {
    use rayon::prelude::*;
    let file = netcrust::File::open(mesh_path).map_err(|e| KeepError::Refusal(e.to_string()))?;
    let n = mesh.n;
    let has_ids = file.variable("indexToCellID").is_some();
    let has_cov = file.variable("cellsOnVertex").is_some();
    let names = ["xCell", "yCell", "zCell", "xVertex", "yVertex", "zVertex", "verticesOnCell", "indexToCellID", "cellsOnVertex"];
    // The arrays are read side by side, and the barb ranks (a serial greedy walk) run beside them.
    let (read, rank) = rayon::join(
        || {
            names
                .par_iter()
                .map(|name| match *name {
                    "indexToCellID" if !has_ids => Ok(Vec::new()),
                    "cellsOnVertex" if !has_cov => Ok(Vec::new()),
                    name => read_f64(&file, name),
                })
                .collect::<Vec<_>>()
        },
        || barb_ranks(mesh),
    );
    let mut read = read.into_iter().collect::<Result<Vec<Vec<f64>>, KeepError>>()?;
    let cov_raw = read.pop().expect("nine arrays");
    let ids_raw = read.pop().expect("nine arrays");
    let voc_raw = read.pop().expect("nine arrays");
    let (zv, yv, xv) = (read.pop().unwrap(), read.pop().unwrap(), read.pop().unwrap());
    let (zc, yc, xc) = (read.pop().unwrap(), read.pop().unwrap(), read.pop().unwrap());
    let centre: Vec<[f64; 3]> = (0..n).into_par_iter().map(|i| unit(yc[i], zc[i], xc[i])).collect();
    let corner: Vec<[f64; 3]> = (0..xv.len()).into_par_iter().map(|i| unit(yv[i], zv[i], xv[i])).collect();
    let corners_on_cell: Vec<i64> = voc_raw.iter().map(|v| *v as i64 - 1).collect();
    let max_corners = corners_on_cell.len() / n;
    let ids: Vec<i64> = if has_ids { ids_raw.iter().map(|v| *v as i64).collect() } else { (1..=n as i64).collect() };
    let cells_on_vertex: Option<Vec<i64>> = has_cov.then(|| cov_raw.iter().map(|v| *v as i64 - 1).collect());
    // cell_radius_km: the angle to the farthest corner, over the corner slots in order.
    let radius: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut r = 0.0f64;
            for j in 0..max_corners {
                let on = (j as i64) < mesh.n_edges[i];
                let k = if on { corners_on_cell[i * max_corners + j] } else { 0 };
                // numpy indexing: -1 is the last vertex.
                let k = if k < 0 { corner.len() as i64 + k } else { k };
                let w = corner[k as usize];
                let c = cross(centre[i], w);
                let angle = norm3(c).atan2(dot(centre[i], w));
                if on {
                    r = r.max(angle);
                }
            }
            r * EARTH_KM
        })
        .collect();
    let name = mesh_path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.split('.').next().unwrap_or("").to_string())
        .unwrap_or_default();
    let tris = cells_on_vertex.map(|cov| dual_triangles(&cov, &centre));
    centres_bytes(&centre, &radius, &ids, &name, &rank, tris.as_deref())
}

fn dual_triangles(cells_on_vertex: &[i64], centre: &[[f64; 3]]) -> Vec<[i64; 3]> {
    let mut out = Vec::with_capacity(cells_on_vertex.len() / 3);
    for t in cells_on_vertex.chunks_exact(3) {
        if t.iter().any(|&c| c < 0) {
            continue;
        }
        let (a, b, d) = (centre[t[0] as usize], centre[t[1] as usize], centre[t[2] as usize]);
        let ba = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let da = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let clockwise = dot(cross(ba, da), a) < 0.0;
        out.push(if clockwise { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] });
    }
    out
}

fn centres_bytes(
    centre: &[[f64; 3]],
    radius_km: &[f64],
    ids: &[i64],
    name: &str,
    rank: &[u8],
    tris: Option<&[[i64; 3]]>,
) -> Result<(Vec<u8>, Value), KeepError> {
    let n = centre.len();
    let fk = face_km();
    let k = CELLS_PER_SIDE * 3.0f64.sqrt();
    let mut level = vec![0i64; n];
    let mut face = vec![0usize; n];
    let mut tx = vec![0i64; n];
    let mut ty = vec![0i64; n];
    let mut qu = vec![0u16; n];
    let mut qv = vec![0u16; n];
    let mut qr = vec![0u16; n];
    let mut qr_max = 0.0f64;
    let mut qr_raw = vec![0.0f64; n];
    for i in 0..n {
        let l = ((fk / (k * radius_km[i])).log2().round_ties_even()).clamp(0.0, MAX_LEVEL as f64) as i64;
        level[i] = l;
        let (f, u, v) = face_uv(centre[i]);
        face[i] = f;
        let side = (1i64 << l) as f64;
        let x = (u * side).floor().min(side - 1.0) as i64;
        let y = (v * side).floor().min(side - 1.0) as i64;
        tx[i] = x;
        ty[i] = y;
        qu[i] = ((u * side - x as f64) * 65535.0).round_ties_even().clamp(0.0, 65535.0) as u16;
        qv[i] = ((v * side - y as f64) * 65535.0).round_ties_even().clamp(0.0, 65535.0) as u16;
        let r = (radius_km[i] / (fk / side) * 65535.0).ceil() + 1.0;
        qr_raw[i] = r;
        qr_max = qr_max.max(r);
    }
    if qr_max >= 16384.0 {
        return Err(KeepError::Refusal(format!(
            "a cell's radius needs more than 14 bits of its tile's side ({qr_max:.0}): the mesh is coarser than \
             the file's coarsest tile"
        )));
    }
    for i in 0..n {
        qr[i] = (qr_raw[i] + f64::from(rank[i]) * 16384.0) as u16;
    }
    let key: Vec<i64> = (0..n).map(|i| (((level[i] * 8 + face[i] as i64) << 40) | (ty[i] << 20)) | tx[i]).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| key[i]);
    let mut starts = Vec::new();
    for s in 0..n {
        if s == 0 || key[order[s]] != key[order[s - 1]] {
            starts.push(s);
        }
    }
    let counts: Vec<usize> = starts.iter().enumerate().map(|(t, &s)| starts.get(t + 1).copied().unwrap_or(n) - s).collect();
    let mut rows = Vec::with_capacity(starts.len() * 20);
    let mut blocks = Vec::with_capacity(n * 10);
    for (&start, &count) in starts.iter().zip(counts.iter()) {
        let members = &order[start..start + count];
        let first = members[0];
        let largest = members.iter().map(|&i| radius_km[i]).fold(f64::NEG_INFINITY, f64::max);
        rows.push(level[first] as u8);
        rows.push(face[first] as u8);
        rows.extend_from_slice(&(tx[first] as u16).to_le_bytes());
        rows.extend_from_slice(&(ty[first] as u16).to_le_bytes());
        rows.extend_from_slice(&0u16.to_le_bytes());
        rows.extend_from_slice(&(start as u32).to_le_bytes());
        rows.extend_from_slice(&(count as u32).to_le_bytes());
        rows.extend_from_slice(&(largest as f32).to_le_bytes());
        for &i in members {
            blocks.extend_from_slice(&qu[i].to_le_bytes());
            blocks.extend_from_slice(&qv[i].to_le_bytes());
            blocks.extend_from_slice(&qr[i].to_le_bytes());
        }
        for &i in members {
            blocks.extend_from_slice(&(ids[i] as u32).to_le_bytes());
        }
    }
    let version: u32 = if tris.is_none() { 2 } else { 3 };
    let mut out = Vec::with_capacity(64 + rows.len() + blocks.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(starts.len() as u32).to_le_bytes());
    let mut name_bytes: Vec<u8> = name.chars().map(|c| if c.is_ascii() { c as u8 } else { b'?' }).take(48).collect();
    name_bytes.resize(48, 0);
    out.extend_from_slice(&name_bytes);
    out.extend_from_slice(&rows);
    out.extend_from_slice(&blocks);
    let mut by_level = serde_json::Map::new();
    let mut levels: Vec<i64> = level.clone();
    levels.sort_unstable();
    levels.dedup();
    for l in levels {
        by_level.insert(l.to_string(), json!(level.iter().filter(|&&x| x == l).count()));
    }
    let mut summary = json!({
        "cells": n, "tiles": starts.len(), "most_cells_in_a_tile": counts.iter().copied().max().unwrap_or(0),
        "cells_by_level": by_level, "version": version,
    });
    if let Some(tris) = tris {
        let (tail, halo) = triangles_bytes(tris, &level, &face, &tx, &ty, &qu, &qv, &order, &starts, &counts)?;
        out.extend_from_slice(&tail);
        summary["triangles"] = json!(tris.len());
        summary["halo_cells"] = json!(halo);
    }
    let mut ranks = [0usize; 4];
    for &r in rank {
        ranks[r as usize] += 1;
    }
    summary["bytes"] = json!(out.len());
    summary["barb_ranks"] = json!(ranks.to_vec());
    let rmin = radius_km.iter().copied().fold(f64::INFINITY, f64::min);
    let rmax = radius_km.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    summary["radius_km"] = json!([super::plan::py_round(rmin, 3), super::plan::py_round(rmax, 3)]);
    summary["mesh"] = json!(name);
    Ok((out, summary))
}

#[allow(clippy::too_many_arguments)]
fn triangles_bytes(
    tris: &[[i64; 3]],
    level: &[i64],
    face: &[usize],
    tx: &[i64],
    ty: &[i64],
    qu: &[u16],
    qv: &[u16],
    order: &[usize],
    starts: &[usize],
    counts: &[usize],
) -> Result<(Vec<u8>, usize), KeepError> {
    let n = level.len();
    let mut tile_of = vec![0usize; n];
    let mut local_of = vec![0usize; n];
    for (k, (&s, &m)) in starts.iter().zip(counts.iter()).enumerate() {
        for (local, &i) in order[s..s + m].iter().enumerate() {
            tile_of[i] = k;
            local_of[i] = local;
        }
    }
    // Stable sort of the triangles by their first cell's tile.
    let mut by: Vec<usize> = (0..tris.len()).collect();
    by.sort_by_key(|&t| tile_of[tris[t][0] as usize]);
    let tiles = starts.len();
    let mut t_start = vec![0usize; tiles];
    let mut t_count = vec![0usize; tiles];
    for (pos, &t) in by.iter().enumerate().rev() {
        let owner = tile_of[tris[t][0] as usize];
        t_start[owner] = pos;
        t_count[owner] += 1;
    }
    for k in 0..tiles {
        if t_count[k] == 0 {
            // np.searchsorted(owner, k, 'left'): the first triangle owned by a later tile.
            t_start[k] = by.partition_point(|&t| tile_of[tris[t][0] as usize] < k);
        }
    }
    let mut rows = Vec::with_capacity(tiles * 16);
    let mut blocks = Vec::new();
    let mut halo_total = 0usize;
    for k in 0..tiles {
        let m = counts[k];
        let group = &by[t_start[k]..t_start[k] + t_count[k]];
        let mut halo_cells: Vec<usize> = group
            .iter()
            .flat_map(|&t| tris[t].iter().map(|&c| c as usize))
            .filter(|&c| tile_of[c] != k)
            .collect();
        halo_cells.sort_unstable();
        halo_cells.dedup();
        let mut idx: Vec<u32> = Vec::with_capacity(group.len() * 3);
        for &t in group {
            for &c in &tris[t] {
                let c = c as usize;
                let v = if tile_of[c] == k {
                    local_of[c]
                } else {
                    m + halo_cells.binary_search(&c).expect("a halo cell of this tile")
                };
                idx.push(v as u32);
            }
        }
        if let Some(&max) = idx.iter().max() {
            if max > 65535 {
                return Err(KeepError::Refusal(format!(
                    "a tile's cells and halo cells are over 65535: {}",
                    max + 1
                )));
            }
        }
        rows.extend_from_slice(&(halo_total as u32).to_le_bytes());
        rows.extend_from_slice(&(halo_cells.len() as u32).to_le_bytes());
        rows.extend_from_slice(&(t_start[k] as u32).to_le_bytes());
        rows.extend_from_slice(&(group.len() as u32).to_le_bytes());
        for &c in &halo_cells {
            blocks.push(level[c] as u8);
            blocks.push(face[c] as u8);
            blocks.extend_from_slice(&(tx[c] as u16).to_le_bytes());
            blocks.extend_from_slice(&(ty[c] as u16).to_le_bytes());
            blocks.extend_from_slice(&qu[c].to_le_bytes());
            blocks.extend_from_slice(&qv[c].to_le_bytes());
        }
        for v in idx {
            blocks.extend_from_slice(&(v as u16).to_le_bytes());
        }
        halo_total += halo_cells.len();
    }
    let mut out = Vec::with_capacity(16 + rows.len() + blocks.len());
    out.extend_from_slice(TRIANGLES_MAGIC);
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    out.extend_from_slice(&(halo_total as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&rows);
    out.extend_from_slice(&blocks);
    Ok((out, halo_total))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// numpy 2.5: `np.random.SeedSequence(20261124).generate_state(4, np.uint64)` and
    /// `np.random.default_rng(20261124).permutation(...)`.
    #[test]
    fn the_generator_is_numpys() {
        assert_eq!(seed_state(20261124), [0x4fa8ae4eacda5ca0, 0xedbadd9024d90040, 0x68f98a8f799b9c91, 0xcdebae113ae08639]);
        assert_eq!(numpy_permutation(20261124, 12), vec![7, 10, 8, 5, 6, 4, 0, 1, 11, 2, 3, 9]);
        assert_eq!(&numpy_permutation(20261124, 163842)[..8], &[76878, 50091, 146582, 60771, 135966, 126954, 11018, 111634]);
    }
}
