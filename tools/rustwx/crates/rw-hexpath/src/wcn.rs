//! `cells.wcn`: each cell's neighbours, in the cell file's order, written once per mesh beside `cells.wcc` from the
//! grid's own `cellsOnCell`. Little-endian:
//!
//! ```text
//! bytes 0-3    'WCN1'
//! 4-7          u32 version (1)
//! 8-11         u32 cells             (the cell file's)
//! 12-15        u32 tiles             (the cell file's tile table, row for row)
//! 16-47        sha256 of cells.wcc   (raw 32 bytes; a reader refuses the file when its cell file differs)
//! 48-51        u32 J: bytes of the JSON note after the table (what wrote it, from which grid)
//! 52-63        zero
//! 64..         the table, 16 bytes a tile: u64 offset of its block from the file's start, u32 block bytes,
//!              u32 cells (the tile's count in the cell file)
//! then         J bytes of JSON, then the blocks
//! a block      one zlib stream (the browser's DecompressionStream("deflate")) of: one u8 a cell, its neighbour
//!              count; then for each neighbour in turn, zigzag(position of the neighbour - position of the cell) as
//!              u32, written as four byte planes (all low bytes, then the next, ...)
//! ```
//!
//! The header and table fit the first 64 KiB for up to 4,000 tiles (the 20 km mesh has 384). Neighbours are listed
//! in the grid's own order (counter-clockwise); the polygon code sorts them anyway.

pub const MAGIC: &[u8; 4] = b"WCN1";
pub const FIXED: usize = 64;
pub const ROW: usize = 16;

/// The fixed header and table, read from the file's first bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct WcnHeader {
    pub version: u32,
    pub cells: u32,
    pub tiles: u32,
    pub cells_sha256: [u8; 32],
    pub json_len: u32,
    /// (offset, bytes, cells) a tile.
    pub table: Vec<(u64, u32, u32)>,
}

impl WcnHeader {
    /// Bytes the fixed header, table and note take (what a first read must cover).
    pub fn len(&self) -> usize {
        FIXED + ROW * self.tiles as usize + self.json_len as usize
    }

    pub fn parse(b: &[u8]) -> Result<WcnHeader, String> {
        if b.len() < FIXED || &b[0..4] != MAGIC {
            return Err("not a WCN1 neighbour file".into());
        }
        let le = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let (version, cells, tiles) = (le(4), le(8), le(12));
        if version != 1 {
            return Err(format!("neighbour file version {version}: this reader knows 1"));
        }
        let mut sha = [0u8; 32];
        sha.copy_from_slice(&b[16..48]);
        let json_len = le(48);
        let need = FIXED + ROW * tiles as usize;
        if b.len() < need {
            return Err("neighbour file table cut short".into());
        }
        let table = (0..tiles as usize)
            .map(|i| {
                let o = FIXED + ROW * i;
                (u64::from_le_bytes(b[o..o + 8].try_into().unwrap()), le(o + 8), le(o + 12))
            })
            .collect();
        Ok(WcnHeader { version, cells, tiles, cells_sha256: sha, json_len, table })
    }

    pub fn sha_hex(&self) -> String {
        self.cells_sha256.iter().map(|b| format!("{b:02x}")).collect()
    }
}

fn zigzag(d: i64) -> u32 {
    ((d << 1) ^ (d >> 63)) as u32
}
fn unzigzag(z: u32) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

/// One tile's inflated block from its cells' lists (positions in file order; the tile's cells from `first`).
pub fn encode_block(first: u32, lists: &[Vec<u32>]) -> Result<Vec<u8>, String> {
    let m: usize = lists.iter().map(|l| l.len()).sum();
    let mut out = Vec::with_capacity(lists.len() + 4 * m);
    for l in lists {
        if l.len() > 255 {
            return Err("a cell with more than 255 neighbours".into());
        }
        out.push(l.len() as u8);
    }
    let mut z = Vec::with_capacity(m);
    for (i, l) in lists.iter().enumerate() {
        let me = first as i64 + i as i64;
        for &n in l {
            z.push(zigzag(n as i64 - me));
        }
    }
    for plane in 0..4 {
        out.extend(z.iter().map(|v| (v >> (8 * plane)) as u8));
    }
    Ok(out)
}

/// A tile's lists back from its inflated block.
pub fn decode_block(b: &[u8], first: u32, count: u32) -> Result<Vec<Vec<u32>>, String> {
    let n = count as usize;
    if b.len() < n {
        return Err("neighbour block shorter than its cell count".into());
    }
    let m: usize = b[..n].iter().map(|&c| c as usize).sum();
    if b.len() != n + 4 * m {
        return Err(format!("neighbour block is {} bytes; {n} cells with {m} neighbours take {}", b.len(), n + 4 * m));
    }
    let planes = &b[n..];
    let mut out = Vec::with_capacity(n);
    let mut k = 0usize;
    for i in 0..n {
        let me = first as i64 + i as i64;
        let mut l = Vec::with_capacity(b[i] as usize);
        for _ in 0..b[i] {
            let z = planes[k] as u32
                | (planes[m + k] as u32) << 8
                | (planes[2 * m + k] as u32) << 16
                | (planes[3 * m + k] as u32) << 24;
            let p = me + unzigzag(z);
            if p < 0 || p > u32::MAX as i64 {
                return Err("a neighbour position out of range".into());
            }
            l.push(p as u32);
            k += 1;
        }
        out.push(l);
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
pub mod native {
    //! The writer (from the grid) and the whole-file reader.
    use super::*;
    use crate::mesh::Mesh;
    use flate2::{read::ZlibDecoder, write::ZlibEncoder, Compression};
    use sha2::{Digest, Sha256};
    use std::io::{Read, Write};
    use std::path::Path;

    pub fn sha256(b: &[u8]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b);
        h.finalize().into()
    }

    /// A whole cell file as a mesh with every tile's centres loaded.
    pub fn mesh_from_wcc(wcc: &[u8]) -> Result<Mesh, String> {
        let mut m = Mesh::from_header(wcc)?;
        for t in 0..m.tiles.len() as u32 {
            let (a, b) = m.tile_cell_bytes(t);
            if wcc.len() < b {
                return Err("cell file cut short".into());
            }
            m.load_centres(t, &wcc[a..b])?;
        }
        Ok(m)
    }

    /// Loads every tile's neighbours from a whole `cells.wcn`, refusing it when it is not of this cell file.
    pub fn load_wcn(mesh: &mut Mesh, wcn: &[u8], wcc_sha: &[u8; 32]) -> Result<WcnHeader, String> {
        let h = WcnHeader::parse(wcn)?;
        if &h.cells_sha256 != wcc_sha {
            return Err(format!(
                "cells.wcn was written for another cell file (its cells.wcc sha256 {}; this one {})",
                h.sha_hex(),
                wcc_sha.iter().map(|b| format!("{b:02x}")).collect::<String>()
            ));
        }
        if h.cells != mesh.cells || h.tiles as usize != mesh.tiles.len() {
            return Err("cells.wcn and cells.wcc differ in cells or tiles".into());
        }
        for (t, &(off, len, cnt)) in h.table.iter().enumerate() {
            if cnt != mesh.tiles[t].count {
                return Err(format!("cells.wcn tile {t} lists {cnt} cells, cells.wcc {}", mesh.tiles[t].count));
            }
            let (a, b) = (off as usize, off as usize + len as usize);
            if wcn.len() < b {
                return Err("cells.wcn cut short".into());
            }
            let mut raw = Vec::new();
            ZlibDecoder::new(&wcn[a..b]).read_to_end(&mut raw).map_err(|e| format!("cells.wcn tile {t}: {e}"))?;
            mesh.load_neighbours(t as u32, &raw)?;
        }
        Ok(h)
    }

    /// The bytes of `cells.wcn` from neighbour lists in file order.
    pub fn encode(mesh: &Mesh, lists: &[Vec<u32>], wcc_sha: &[u8; 32], note: &serde_json::Value) -> Result<Vec<u8>, String> {
        let json = serde_json::to_vec(note).map_err(|e| e.to_string())?;
        let nt = mesh.tiles.len();
        let mut blocks = Vec::with_capacity(nt);
        for t in &mesh.tiles {
            let raw = encode_block(t.first, &lists[t.first as usize..(t.first + t.count) as usize])?;
            let mut z = ZlibEncoder::new(Vec::new(), Compression::new(9));
            z.write_all(&raw).map_err(|e| e.to_string())?;
            blocks.push(z.finish().map_err(|e| e.to_string())?);
        }
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&mesh.cells.to_le_bytes());
        out.extend_from_slice(&(nt as u32).to_le_bytes());
        out.extend_from_slice(wcc_sha);
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.resize(FIXED, 0);
        let mut off = (FIXED + ROW * nt + json.len()) as u64;
        for (t, b) in mesh.tiles.iter().zip(&blocks) {
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(&t.count.to_le_bytes());
            off += b.len() as u64;
        }
        out.extend_from_slice(&json);
        for b in blocks {
            out.extend_from_slice(&b);
        }
        Ok(out)
    }

    /// Each cell's neighbours, in file order, from the grid's `cellsOnCell` (and `nEdgesOnCell`, `indexToCellID`),
    /// checked: every neighbour is a cell of the file, the relation is symmetric, and no neighbour lies farther than
    /// three of the larger cell's radii.
    pub fn lists_from_grid(mesh: &Mesh, grid: &Path) -> Result<(Vec<Vec<u32>>, serde_json::Value), String> {
        let f = netcrust::File::open(grid).map_err(|e| format!("{}: {e}", grid.display()))?;
        let rd = |name: &str| f.read_f64(name).map_err(|e| format!("{}: {name}: {e}", grid.display()));
        let n_edges = rd("nEdgesOnCell")?;
        let coc = rd("cellsOnCell")?;
        let n = n_edges.len();
        if n != mesh.cells as usize {
            return Err(format!("the grid has {n} cells and cells.wcc {}", mesh.cells));
        }
        let max_edges = coc.len() / n;
        let ids: Vec<u32> = if f.variable("indexToCellID").is_some() {
            rd("indexToCellID")?.iter().map(|v| *v as u32).collect()
        } else {
            (1..=n as u32).collect()
        };
        // id -> grid index, and grid index -> file position (by the ids the cell file lists).
        let mut index_of_id = std::collections::HashMap::with_capacity(n);
        for (i, &id) in ids.iter().enumerate() {
            index_of_id.insert(id, i);
        }
        let mut pos_of_index = vec![u32::MAX; n];
        for p in 0..mesh.cells {
            let id = mesh.id(p).map_err(|_| "cell file not loaded")?;
            let i = *index_of_id.get(&id).ok_or_else(|| format!("cells.wcc lists cell id {id}, which the grid does not have"))?;
            pos_of_index[i] = p;
        }
        if pos_of_index.contains(&u32::MAX) {
            return Err("cells.wcc does not list every cell of the grid".into());
        }
        let mut lists = vec![Vec::new(); n];
        let mut counts = std::collections::BTreeMap::new();
        for i in 0..n {
            let k = n_edges[i] as usize;
            if k > max_edges || k < 3 {
                return Err(format!("grid cell {} has {k} edges", i + 1));
            }
            let p = pos_of_index[i];
            let mut l = Vec::with_capacity(k);
            for j in 0..k {
                // cellsOnCell holds 1-based cell indices (equal to the ids on a global mesh).
                let v = coc[i * max_edges + j] as i64 - 1;
                if v < 0 || v as usize >= n {
                    return Err(format!("grid cell {} has no neighbour in slot {j}", i + 1));
                }
                l.push(pos_of_index[v as usize]);
            }
            *counts.entry(k).or_insert(0usize) += 1;
            lists[p as usize] = l;
        }
        let mut worst = 0.0f64;
        for p in 0..n {
            let c = mesh.centre(p as u32).unwrap();
            let rc = mesh.radius_km(p as u32).unwrap() as f64;
            for &q in &lists[p] {
                if !lists[q as usize].contains(&(p as u32)) {
                    return Err(format!("cell at position {p} names {q} a neighbour, and {q} does not name it"));
                }
                let d = crate::mesh::angle(c, mesh.centre(q).unwrap()) * crate::R_KM;
                let r = rc.max(mesh.radius_km(q).unwrap() as f64);
                worst = worst.max(d / r);
                if d > 3.0 * r {
                    return Err(format!("neighbours at positions {p} and {q} are {d:.1} km apart, more than three radii"));
                }
            }
        }
        let note = serde_json::json!({
            "schema": "woof-wxcellsnb/1",
            "from": "cellsOnCell",
            "mesh": mesh.name,
            "cells": n,
            "neighbourCounts": counts.iter().map(|(k, v)| (k.to_string(), serde_json::json!(v))).collect::<serde_json::Map<_, _>>(),
            "farthestNeighbourInRadii": (worst * 1000.0).round() / 1000.0,
            "writer": concat!("rw_hexpath ", env!("CARGO_PKG_VERSION")),
        });
        Ok((lists, note))
    }
}
