//! The page's side: a plain C ABI over the module's linear memory, no bindings crate. The page (`cells/hexpath.ts`)
//! fetches the cell file's header and tiles and the neighbour file's blocks (inflating them with the browser's own
//! `DecompressionStream`), copies the bytes in through `hp_alloc`, and reads answers from the output buffer
//! (`hp_out_ptr`, `hp_out_len`, f64 values).
//!
//! Return codes: 0 done (the answer is in the output buffer); 1 tiles needed (their indices are in the output
//! buffer: fetch them, load them, ask again); -1 a leg too long (output: the leg, its degrees); -2 any other refusal.
//!
//! The module is single-threaded (wasm32 without threads), so its state is two plain statics.
#![allow(unsafe_op_in_unsafe_fn, static_mut_refs)]

use crate::mesh::Mesh;
use crate::walk::{walk, WalkError};

static mut MESH: Option<Mesh> = None;
static mut OUT: Vec<f64> = Vec::new();

#[allow(static_mut_refs)]
fn out() -> &'static mut Vec<f64> {
    unsafe { &mut OUT }
}
#[allow(static_mut_refs)]
fn mesh() -> Option<&'static mut Mesh> {
    unsafe { MESH.as_mut() }
}

fn need(tiles: &[u32]) -> i32 {
    let o = out();
    o.clear();
    o.extend(tiles.iter().map(|&t| t as f64));
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn hp_alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` and `n` must be what `hp_alloc` gave.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hp_free(p: *mut u8, n: usize) {
    drop(Vec::from_raw_parts(p, 0, n.max(1)));
}

#[unsafe(no_mangle)]
pub extern "C" fn hp_out_ptr() -> *const f64 {
    out().as_ptr()
}
#[unsafe(no_mangle)]
pub extern "C" fn hp_out_len() -> u32 {
    out().len() as u32
}

/// The cell file's header and tile table. Output: cells, tiles, version.
///
/// # Safety
/// `p` must hold `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hp_init(p: *const u8, n: usize) -> i32 {
    let b = std::slice::from_raw_parts(p, n);
    match Mesh::from_header(b) {
        Ok(m) => {
            let o = out();
            o.clear();
            o.extend([m.cells as f64, m.tiles.len() as f64, m.version as f64]);
            MESH = Some(m);
            0
        }
        Err(_) => -2,
    }
}

/// One tile's cells (the cell file's bytes for it).
///
/// # Safety
/// `p` must hold `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hp_load_centres(t: u32, p: *const u8, n: usize) -> i32 {
    match mesh() {
        Some(m) if (t as usize) < m.tiles.len() => match m.load_centres(t, std::slice::from_raw_parts(p, n)) {
            Ok(()) => 0,
            Err(_) => -2,
        },
        _ => -2,
    }
}

/// One tile's neighbours (its inflated `cells.wcn` block).
///
/// # Safety
/// `p` must hold `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hp_load_neighbours(t: u32, p: *const u8, n: usize) -> i32 {
    match mesh() {
        Some(m) if (t as usize) < m.tiles.len() => match m.load_neighbours(t, std::slice::from_raw_parts(p, n)) {
            Ok(()) => 0,
            Err(_) => -2,
        },
        _ => -2,
    }
}

unsafe fn points(p: *const f64, n: usize) -> Vec<[f64; 3]> {
    std::slice::from_raw_parts(p, 3 * n).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

/// The walk. `p` holds `n` points, three f64 each. Output: ten f64 a crossing (pos, s0 km, s1 km, enter xyz, exit
/// xyz, leg).
///
/// # Safety
/// `p` must hold `3 n` f64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hp_walk(p: *const f64, n: usize) -> i32 {
    let Some(m) = mesh() else { return -2 };
    match walk(m, &points(p, n)) {
        Ok(cs) => {
            let o = out();
            o.clear();
            for c in cs {
                o.extend([c.pos as f64, c.s0_km, c.s1_km, c.enter[0], c.enter[1], c.enter[2], c.exit[0], c.exit[1], c.exit[2], c.leg as f64]);
            }
            0
        }
        Err(WalkError::Need(t)) => need(&t.0),
        Err(WalkError::LegTooLong { leg, deg }) => {
            let o = out();
            o.clear();
            o.extend([leg as f64, deg]);
            -1
        }
        Err(WalkError::BadPath(_)) => -2,
    }
}

/// The tiles a walk along these points will reach (fetch them before walking). Output: tile indices.
///
/// # Safety
/// `p` must hold `3 n` f64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hp_tiles_along(p: *const f64, n: usize, margin_km: f64) -> i32 {
    let Some(m) = mesh() else { return -2 };
    let t = m.tiles_along(&points(p, n), margin_km);
    need(&t);
    0
}

/// The cell holding a point. Output: its position.
#[unsafe(no_mangle)]
pub extern "C" fn hp_locate(x: f64, y: f64, z: f64) -> i32 {
    let Some(m) = mesh() else { return -2 };
    match m.locate(crate::mesh::unit([x, y, z])) {
        Ok(pos) => {
            let o = out();
            o.clear();
            o.push(pos as f64);
            0
        }
        Err(t) => need(&t.0),
    }
}

/// A cell's corners, counter-clockwise from outside. Output: three f64 a corner.
#[unsafe(no_mangle)]
pub extern "C" fn hp_polygon(pos: u32) -> i32 {
    let Some(m) = mesh() else { return -2 };
    if pos >= m.cells {
        return -2;
    }
    match crate::polygon::polygon(m, pos) {
        Ok(cs) => {
            let o = out();
            o.clear();
            for c in cs {
                o.extend(c);
            }
            0
        }
        Err(t) => need(&t.0),
    }
}

/// A cell's centre, radius and mesh id. Output: x, y, z, radius km, id, neighbour count.
#[unsafe(no_mangle)]
pub extern "C" fn hp_cell(pos: u32) -> i32 {
    let Some(m) = mesh() else { return -2 };
    if pos >= m.cells {
        return -2;
    }
    let (c, r, id) = match (m.centre(pos), m.radius_km(pos), m.id(pos)) {
        (Ok(c), Ok(r), Ok(id)) => (c, r, id),
        (Err(t), _, _) | (_, Err(t), _) | (_, _, Err(t)) => return need(&t.0),
    };
    let k = match m.neighbours(pos) {
        Ok(l) => l.len() as f64,
        Err(t) => return need(&t.0),
    };
    let o = out();
    o.clear();
    o.extend([c[0], c[1], c[2], r as f64, id as f64, k]);
    0
}
