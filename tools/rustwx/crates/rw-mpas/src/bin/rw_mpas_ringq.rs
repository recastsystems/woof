//! `rw_mpas_ringq`: noise of a forecast by mesh spacing band, read from MPAS history frames.
//! A referee tool: it is on no run path and writes no model file.
//!
//! usage: rw_mpas_ringq --grid GRID.nc --history FRAME.nc [FRAME.nc ...] [--out STATS.json]
//!            [--w-var w] [--w-level K] [--div-var divergence] [--div-level K] [--p-var mslp]
//!            [--bands 3.3,4.5,6.6,9,13] [--rim-rings N] [--quiet-w M_PER_S]
//!
//! Cells are grouped by spacing (the across-flats width of the regular hexagon of the cell's area, km).
//! For each frame and band: the rms of vertical velocity and of divergence at one level, and of the
//! change of the pressure field since the frame before (frames in time order). Beside each rms is its
//! ROUGH part: the rms of (value minus the mean of the cell's neighbours), which is what grid-scale
//! noise looks like and weather mostly does not. Boundary-ring cells (`bdyMaskCell > 0`) and cells
//! within `--rim-rings` cells of them are left out. Inside the finest band the same numbers are given
//! for cells that are not hexagons or touch one, against the hexagons away from them. With `--quiet-w`
//! each band also gets a "quiet air" row for divergence and the pressure change: the cells where the
//! vertical velocity at `--w-level` is under that speed in the cell, its neighbours and theirs.

use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rw_mpas_ringq: {e}");
            ExitCode::from(2)
        }
    }
}

struct Acc {
    n: usize,
    s2: f64,
    r2: f64,
    max: f64,
}
impl Acc {
    fn new() -> Self {
        Acc { n: 0, s2: 0.0, r2: 0.0, max: 0.0 }
    }
    fn add(&mut self, v: f64, rough: f64) {
        self.n += 1;
        self.s2 += v * v;
        self.r2 += rough * rough;
        if v.abs() > self.max {
            self.max = v.abs();
        }
    }
    fn json(&self) -> serde_json::Value {
        if self.n == 0 {
            return serde_json::json!({"cells": 0});
        }
        serde_json::json!({"cells": self.n, "rms": (self.s2 / self.n as f64).sqrt(), "rough_rms": (self.r2 / self.n as f64).sqrt(), "max_abs": self.max})
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut grid = None;
    let mut out = None;
    let mut frames: Vec<String> = Vec::new();
    let (mut w_var, mut div_var, mut p_var) = ("w".to_string(), "divergence".to_string(), "mslp".to_string());
    let (mut w_level, mut div_level) = (20usize, 5usize);
    let mut bands: Vec<f64> = vec![3.3, 4.5, 6.6, 9.0, 13.0];
    let mut rim_rings = 6usize;
    let mut quiet_w = 0.0f64;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let val = |i: usize| args.get(i + 1).cloned().ok_or(format!("{a} needs a value"));
        match a {
            "--grid" => { grid = Some(val(i)?); i += 2; }
            "--out" => { out = Some(val(i)?); i += 2; }
            "--w-var" => { w_var = val(i)?; i += 2; }
            "--div-var" => { div_var = val(i)?; i += 2; }
            "--p-var" => { p_var = val(i)?; i += 2; }
            "--w-level" => { w_level = val(i)?.parse().map_err(|e| format!("--w-level: {e}"))?; i += 2; }
            "--div-level" => { div_level = val(i)?.parse().map_err(|e| format!("--div-level: {e}"))?; i += 2; }
            "--quiet-w" => { quiet_w = val(i)?.parse().map_err(|e| format!("--quiet-w: {e}"))?; i += 2; }
            "--rim-rings" => { rim_rings = val(i)?.parse().map_err(|e| format!("--rim-rings: {e}"))?; i += 2; }
            "--bands" => {
                bands = val(i)?.split(',').map(|t| t.parse::<f64>().map_err(|e| format!("--bands: {e}"))).collect::<Result<_, _>>()?;
                i += 2;
            }
            "--history" => {
                i += 1;
                while i < args.len() && !args[i].starts_with("--") {
                    frames.push(args[i].clone());
                    i += 1;
                }
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let grid = grid.ok_or("--grid is required")?;
    if frames.is_empty() {
        return Err("--history needs at least one frame".into());
    }
    let g = netcrust::File::open(&grid).map_err(|e| format!("{grid}: {e}"))?;
    let rd = |n: &str| g.read_f64(n).map_err(|e| format!("{grid}: {n}: {e}"));
    let sphere_radius = g.attribute("sphere_radius").and_then(|a| a.as_f64()).unwrap_or(1.0);
    let len_km = 6371.229 / sphere_radius;
    let area = rd("areaCell")?;
    let n_cells = area.len();
    let ne: Vec<usize> = rd("nEdgesOnCell")?.iter().map(|&v| v as usize).collect();
    let coc: Vec<i64> = rd("cellsOnCell")?.iter().map(|&v| v as i64).collect();
    let max_edges = coc.len() / n_cells;
    let bdy: Vec<i64> = match g.read_f64("bdyMaskCell") {
        Ok(v) if v.len() == n_cells => v.iter().map(|&b| b as i64).collect(),
        _ => vec![0; n_cells],
    };
    let h: Vec<f64> = area.iter().map(|&a| (2.0 * a / 3f64.sqrt()).sqrt() * len_km).collect();
    let nbrs: Vec<Vec<usize>> = (0..n_cells)
        .map(|c| (0..ne[c]).filter_map(|k| { let j = coc[c * max_edges + k]; if j > 0 { Some((j - 1) as usize) } else { None } }).collect())
        .collect();
    let neighbours = |c: usize| nbrs[c].iter().copied();
    // keep: not a boundary-ring cell, and not within rim_rings cells of one
    let mut depth: Vec<usize> = bdy.iter().map(|&b| if b > 0 { 0 } else { usize::MAX }).collect();
    let mut front: Vec<usize> = (0..n_cells).filter(|&c| depth[c] == 0).collect();
    let mut d = 0;
    while !front.is_empty() && d < rim_rings {
        d += 1;
        let mut next = Vec::new();
        for &c in &front {
            for j in neighbours(c) {
                if depth[j] == usize::MAX {
                    depth[j] = d;
                    next.push(j);
                }
            }
        }
        front = next;
    }
    let keep: Vec<bool> = depth.iter().map(|&x| x == usize::MAX).collect();
    let band_of = |x: f64| bands.iter().position(|&b| x < b).unwrap_or(bands.len());
    let n_bands = bands.len() + 1;
    // in the finest band: a cell that is not a hexagon, or touches one
    let near_defect: Vec<bool> = (0..n_cells).map(|c| ne[c] != 6 || neighbours(c).any(|j| ne[j] != 6)).collect();
    let band_names: Vec<String> = (0..n_bands)
        .map(|b| match b {
            0 => format!("under {} km", bands[0]),
            b if b == bands.len() => format!("{} km and over", bands[b - 1]),
            b => format!("{} to {} km", bands[b - 1], bands[b]),
        })
        .collect();

    let level = |file: &netcrust::File, path: &str, name: &str, k: usize| -> Result<Option<Vec<f64>>, String> {
        let v = match file.read_f64(name) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        if v.len() % n_cells != 0 {
            return Err(format!("{path}: {name} has {} values, not a multiple of {n_cells} cells", v.len()));
        }
        let per = v.len() / n_cells;
        let kk = k.min(per - 1);
        Ok(Some((0..n_cells).map(|c| v[c * per + kk]).collect()))
    };
    let rough = |f: &[f64], c: usize| -> f64 {
        let (mut s, mut n) = (0.0, 0.0);
        for j in neighbours(c) {
            s += f[j];
            n += 1.0;
        }
        if n > 0.0 { f[c] - s / n } else { 0.0 }
    };
    let stats = |f: &[f64], quiet: Option<&Vec<bool>>| -> serde_json::Value {
        let mut acc: Vec<Acc> = (0..n_bands).map(|_| Acc::new()).collect();
        let mut qacc: Vec<Acc> = (0..n_bands).map(|_| Acc::new()).collect();
        let (mut near, mut far) = (Acc::new(), Acc::new());
        for c in 0..n_cells {
            if !keep[c] || !f[c].is_finite() {
                continue;
            }
            let r = rough(f, c);
            let b = band_of(h[c]);
            acc[b].add(f[c], r);
            if let Some(q) = quiet {
                if q[c] {
                    qacc[b].add(f[c], r);
                }
            }
            if b == 0 {
                if near_defect[c] { near.add(f[c], r) } else { far.add(f[c], r) }
            }
        }
        let mut m = serde_json::Map::new();
        for b in 0..n_bands {
            m.insert(band_names[b].clone(), acc[b].json());
            if quiet.is_some() {
                m.insert(format!("{}, quiet air", band_names[b]), qacc[b].json());
            }
        }
        m.insert("finest band, at or beside a cell that is not a hexagon".into(), near.json());
        m.insert("finest band, hexagons away from them".into(), far.json());
        serde_json::Value::Object(m)
    };

    let mut rows = Vec::new();
    let mut p_before: Option<Vec<f64>> = None;
    for path in &frames {
        let f = netcrust::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut row = serde_json::Map::new();
        row.insert("frame".into(), serde_json::json!(path));
        // quiet air: |w| under the threshold in the cell, its neighbours and theirs, in this frame
        let mut quiet: Option<Vec<bool>> = None;
        if let Some(w) = level(&f, path, &w_var, w_level)? {
            if quiet_w > 0.0 {
                let calm: Vec<bool> = w.iter().map(|v| v.abs() < quiet_w).collect();
                let ring1: Vec<bool> = (0..n_cells).map(|c| calm[c] && neighbours(c).all(|j| calm[j])).collect();
                quiet = Some((0..n_cells).map(|c| ring1[c] && neighbours(c).all(|j| ring1[j])).collect());
            }
            row.insert(format!("{w_var} at level index {w_level}"), stats(&w, None));
        }
        if let Some(dv) = level(&f, path, &div_var, div_level)? {
            row.insert(format!("{div_var} at level index {div_level}"), stats(&dv, quiet.as_ref()));
        }
        if let Some(p) = level(&f, path, &p_var, 0)? {
            if let Some(q) = &p_before {
                let dp: Vec<f64> = (0..n_cells).map(|c| p[c] - q[c]).collect();
                row.insert(format!("{p_var} change since the frame before"), stats(&dp, quiet.as_ref()));
            }
            p_before = Some(p);
        }
        rows.push(serde_json::Value::Object(row));
    }
    let kept_by_band: Vec<usize> = (0..n_bands).map(|b| (0..n_cells).filter(|&c| keep[c] && band_of(h[c]) == b).count()).collect();
    let report = serde_json::json!({
        "grid": grid,
        "cells": n_cells,
        "cells_kept": keep.iter().filter(|&&k| k).count(),
        "rim_rings_left_out": rim_rings,
        "bands": band_names,
        "cells_kept_by_band": kept_by_band,
        "cells_not_hexagons_kept": (0..n_cells).filter(|&c| keep[c] && ne[c] != 6).count(),
        "frames": rows,
    });
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(o) = out {
        std::fs::write(&o, &text).map_err(|e| format!("{o}: {e}"))?;
    } else {
        println!("{text}");
    }
    Ok(())
}
