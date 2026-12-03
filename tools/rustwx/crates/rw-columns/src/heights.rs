//! The run's interface heights (`zgrid`, m above sea level, 128 a cell) as a WCX1 file, written once a run:
//! `columns/static/zgrid.wcx`, every level coded linear at 1 m from -1,000 m (so a height read back is within 0.5 m of
//! the run's own), in the cell file's order. Its numbers beside it, `columns/static/zgrid.json`: the model's
//! interface weights `fzm` and `fzp`, the top, and the ground's range.
//!
//! The zgrid file holds the mesh's cells in the mesh's order (an extract of the run's `init.nc`: `zgrid`, `ter`,
//! `fzm`, `fzp`, ...); a cell file position takes the mesh cell its id names.

use std::path::Path;

use rayon::prelude::*;
use serde_json::{json, Value};

use crate::coding::Coding;
use crate::wcx::{block_count, encode_block, file_bytes};
use crate::write::write_atomic;
use crate::{fail, Result, BLOCK_CELLS, SCHEME, ZGRID_FILE};

/// The coding of every interface: 1 m steps from -1,000 m (code 2), up to 64,533 m.
pub const ZGRID_CODING: Coding = Coding::Linear { lo: -1000.0, step: 1.0 };

/// Write `columns/static/zgrid.wcx` and `zgrid.json` for a run folder from its zgrid file.
pub fn write_heights(root: &Path, zgrid_nc: &Path, deflate: u32) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let wcc = std::fs::read(root.join("cells.wcc"))?;
    let sha = crate::read::sha256_hex(&wcc);
    let cells = crate::cells::read(&wcc)?;
    let frame = rw_mpas::keep::levels::Frame::open(zgrid_nc).map_err(|e| crate::ColumnsError(e.to_string()))?;
    let (zgrid, interfaces) = frame.read("zgrid").map_err(|e| crate::ColumnsError(e.to_string()))?;
    let ter = frame.read_f64("ter").map_err(|e| crate::ColumnsError(e.to_string()))?;
    let fzm = frame.read_f64("fzm").map_err(|e| crate::ColumnsError(e.to_string()))?;
    let fzp = frame.read_f64("fzp").map_err(|e| crate::ColumnsError(e.to_string()))?;
    let n = frame.n_cells;
    if n != cells.len() {
        return fail(format!("the zgrid file holds {n} cells and cells.wcc {}", cells.len()));
    }
    // Position -> mesh index (ids are 1-based mesh cells).
    let at: Vec<usize> = cells.ids.iter().map(|&id| id as usize - 1).collect();
    if at.iter().any(|&i| i >= n) {
        return fail("cells.wcc names a cell the zgrid file does not hold");
    }
    // The ground in the zgrid file must be its terrain: the breakage this prevents is heights of another mesh order.
    let worst = at.iter().map(|&i| (f64::from(zgrid[i * interfaces]) - ter[i]).abs()).fold(0.0, f64::max);
    if worst > 0.5 {
        return fail(format!("zgrid's first interface is {worst:.1} m off ter: the file is not one mesh's"));
    }
    let blocks = block_count(n, BLOCK_CELLS);
    let blobs: Vec<Vec<u8>> = (0..blocks)
        .into_par_iter()
        .map(|b| {
            let (first, m) = crate::wcx::block_cells(b, n, BLOCK_CELLS);
            let mut codes = vec![0u16; m * interfaces];
            for i in 0..m {
                let c = at[first + i];
                for k in 0..interfaces {
                    codes[i * interfaces + k] = ZGRID_CODING.encode_linear(f64::from(zgrid[c * interfaces + k]));
                }
            }
            encode_block(&codes, m, interfaces, deflate)
        })
        .collect();
    let header = json!({
        "field": "zgrid", "grid": "interface", "levels": interfaces, "hour": 0, "cells": n, "order": "cells.wcc",
        "cellsSha256": sha, "block": BLOCK_CELLS, "scheme": SCHEME, "units": "m",
        "coding": vec![ZGRID_CODING.to_json(); interfaces],
        "source": "the run's zgrid (init.nc extract), m above sea level; interface 1 is the ground",
    });
    let bytes = file_bytes(&header, &blobs);
    write_atomic(&root.join(ZGRID_FILE), &bytes)?;
    let top = (0..n).map(|i| f64::from(zgrid[i * interfaces + interfaces - 1])).fold(f64::NEG_INFINITY, f64::max);
    let (tmin, tmax) = ter.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| (a.min(t), b.max(t)));
    // The zgrid file's own sha256, from the line kept beside it (the file is gigabytes: zxu is on the edges).
    let side = zgrid_nc.with_file_name(format!("{}.sha256", zgrid_nc.file_name().and_then(|s| s.to_str()).unwrap_or("")));
    let zgrid_sha = std::fs::read_to_string(side).ok().and_then(|s| s.split_whitespace().next().map(str::to_string));
    let numbers = json!({
        "fzm": fzm, "fzp": fzp, "topM": top, "groundMinM": tmin, "groundMaxM": tmax, "interfaces": interfaces,
        "bytes": bytes.len(), "zgridSha256": zgrid_sha,
        "fzmFzp": "the model's interface weights: an interface value k (2..L) is fzm[k] q[k] + fzp[k] q[k-1] of the full levels k and k-1 (1-based); w at full level k is the mean of interfaces k and k+1",
        "s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    });
    write_atomic(&root.join("columns").join("static").join("zgrid.json"), &serde_json::to_vec_pretty(&numbers)?)?;
    Ok(numbers)
}
