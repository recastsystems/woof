//! `rw_mpas_columns`: the column companion of a hex run's level planes (rw-columns).
//!
//! ```text
//! rw_mpas_columns heights --root RUN --zgrid ZGRID.nc                 the interface heights, once a run
//! rw_mpas_columns write   --root RUN --hour H [--fields a,b] [--force] one hour of columns from its planes, then the index
//! rw_mpas_columns index   --root RUN [--wasm FILE]                    the index again
//! rw_mpas_columns presets --root RUN --hour H --mesh GRID.nc          the jet, front and storm paths of an hour
//! rw_mpas_columns style   --root RUN                                  the section and sounding styles
//! rw_mpas_columns column  --root RUN --hour H (--pos N | --lat Y --lon X) [--frame] [--numbers]
//! rw_mpas_columns check   --root RUN --hour H [--cells 2000] [--zgrid ZGRID.nc]
//! rw_mpas_columns look    --root RUN --hour H --field F --path P.json [--cells-mode] [--top-km 20] --out PNG
//! rw_mpas_columns bench   --root RUN [--path P.json ...]
//! ```
//! Every subcommand prints one JSON answer; a refusal is one plain line on stderr and exit 1.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rw_columns::read::{cell_inputs, ColumnFile, Run};
use rw_columns::{fail, Result};
use serde_json::{json, Value};

/// Release verification reads the source revision from the executable bytes.
pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str = concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

struct Args(Vec<String>);

impl Args {
    fn get(&self, k: &str) -> Option<String> {
        self.0.iter().position(|a| a == k).and_then(|i| self.0.get(i + 1)).cloned()
    }
    fn all(&self, k: &str) -> Vec<String> {
        self.0.windows(2).filter(|w| w[0] == k).map(|w| w[1].clone()).collect()
    }
    fn has(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
    fn need(&self, k: &str) -> Result<String> {
        self.get(k).ok_or_else(|| rw_columns::ColumnsError(format!("{k} is needed")))
    }
    fn path(&self, k: &str) -> Result<PathBuf> {
        self.need(k).map(PathBuf::from)
    }
    fn num<T: std::str::FromStr>(&self, k: &str) -> Result<Option<T>> {
        match self.get(k) {
            None => Ok(None),
            Some(v) => v.parse().map(Some).map_err(|_| rw_columns::ColumnsError(format!("{k} takes a number, not {v}"))),
        }
    }
}

fn threads(a: &Args) -> Result<()> {
    if let Some(n) = a.num::<usize>("--threads")? {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().map_err(|e| rw_columns::ColumnsError(e.to_string()))?;
    }
    Ok(())
}

fn nearest(cells: &rw_columns::cells::Cells, lat: f64, lon: f64) -> usize {
    let p = rw_columns::cells::unit(lat, lon);
    let mut best = (f64::NEG_INFINITY, 0);
    for (i, x) in cells.xyz.iter().enumerate() {
        let d = x[0] * p[0] + x[1] * p[1] + x[2] * p[2];
        if d > best.0 {
            best = (d, i);
        }
    }
    best.1
}

fn valid_iso(run: &Run, hour: u32) -> Option<String> {
    let start = run.index.pointer("/caption/start").and_then(Value::as_str)?;
    // "2026-11-25T12:00:00Z" + hours.
    let (date, time) = start.trim_end_matches('Z').split_once('T')?;
    let mut ymd: Vec<i64> = date.split('-').filter_map(|s| s.parse().ok()).collect();
    let hh: i64 = time.split(':').next()?.parse().ok()?;
    let mut h = hh + i64::from(hour);
    while h >= 24 {
        h -= 24;
        let mdays = [31, if ymd[0] % 4 == 0 && (ymd[0] % 100 != 0 || ymd[0] % 400 == 0) { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        ymd[2] += 1;
        if ymd[2] > mdays[(ymd[1] - 1) as usize] {
            ymd[2] = 1;
            ymd[1] += 1;
            if ymd[1] > 12 {
                ymd[1] = 1;
                ymd[0] += 1;
            }
        }
    }
    Some(format!("{:04}-{:02}-{:02}T{:02}:00:00Z", ymd[0], ymd[1], ymd[2], h))
}

fn column(a: &Args) -> Result<Value> {
    let t0 = Instant::now();
    let root = a.path("--root")?;
    let hour: u32 = a.num("--hour")?.ok_or_else(|| rw_columns::ColumnsError("--hour is needed".into()))?;
    let run = Run::open(&root)?;
    let cells = run.cells()?;
    let pos = match (a.num::<usize>("--pos")?, a.num::<f64>("--lat")?, a.num::<f64>("--lon")?) {
        (Some(p), _, _) => p,
        (None, Some(lat), Some(lon)) => nearest(&cells, lat, lon),
        _ => return fail("--pos, or --lat and --lon, is needed"),
    };
    if pos >= cells.len() {
        return fail(format!("position {pos} is outside the {} cells", cells.len()));
    }
    let (lat, lon) = cells.lat_lon(pos);
    let inputs = cell_inputs(&run, hour, pos)?;
    let col = rw_columns::column::sounding_column(&inputs);
    let mut c = col.to_json(lat, lon);
    c["pos"] = json!(pos);
    c["levels"] = json!(col.len());
    c["radiusKm"] = json!(cells.radius_km[pos]);
    let valid = valid_iso(&run, hour);
    let mesh = run.index.pointer("/caption/meshKm").and_then(Value::as_f64);
    let read_ms = t0.elapsed().as_secs_f64() * 1e3;
    if a.has("--frame") {
        // The sounding renderer's json-columns frame (rw_soundings input.rs JsonFrame), one column.
        let mut f = json!({"valid": valid, "columns": [c], "model": "Hex"});
        if let Some(s) = run.index.pointer("/caption/start").and_then(Value::as_str) {
            f["init"] = json!(s);
        }
        if let Some(m) = mesh {
            f["shape"] = json!(format!("Global {:.0} km", m));
        }
        return Ok(f);
    }
    let mut out = json!({"column": c, "valid": valid, "hour": hour, "readMs": (read_ms * 10.0).round() / 10.0});
    if a.has("--inputs") {
        // The cell's column values as stored (the wasm module's inputs), for the parity test.
        out["inputs"] = json!({"lat": lat, "lon": lon, "p_hpa": inputs.p_hpa, "t_k": inputs.t_k, "qv_gkg": inputs.qv_gkg,
                               "u": inputs.u, "v": inputs.v, "w": inputs.w, "zi": inputs.zi});
    }
    if a.has("--numbers") {
        let t = Instant::now();
        out["sounding"] = rw_columns::numbers::sounding(&col, lat, lon);
        out["numbersMs"] = json!((t.elapsed().as_secs_f64() * 1e4).round() / 10.0);
    }
    Ok(out)
}

/// The comparer: every column value against the level planes at `n` positions x every level, for every field of an
/// hour, read through the planes' own decoder; and the heights against the zgrid file.
fn check(a: &Args) -> Result<Value> {
    use rayon::prelude::*;
    let root = a.path("--root")?;
    let hour: u32 = a.num("--hour")?.ok_or_else(|| rw_columns::ColumnsError("--hour is needed".into()))?;
    let n: usize = a.num("--cells")?.unwrap_or(2000);
    let run = Run::open(&root)?;
    let cells_n = run.index.get("cells").and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut seed = 20261127u64 + u64::from(hour);
    let mut positions: Vec<usize> = (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as usize) % cells_n
        })
        .collect();
    // Always the first and last cell, and both cells on each side of a block edge.
    positions.extend([0, cells_n - 1, 1023, 1024, cells_n - (cells_n % 1024), cells_n - (cells_n % 1024) - 1]);
    let ids: Vec<String> = run
        .index
        .get("fields")
        .and_then(Value::as_array)
        .map(|f| f.iter().filter_map(|r| r.get("id").and_then(Value::as_str).map(str::to_string)).collect())
        .unwrap_or_default();
    let mut rows = Vec::new();
    let mut failed = 0usize;
    for id in &ids {
        let t = Instant::now();
        let mut file = run.field(id, hour)?;
        let l = file.header.levels;
        let blocks = file.blocks(&positions.iter().map(|&p| p / 1024).collect::<Vec<_>>())?;
        let col_codes: Vec<Vec<u16>> = positions
            .iter()
            .map(|&p| {
                let (b, i) = file.header.locate(p);
                blocks[&b][i * l..(i + 1) * l].to_vec()
            })
            .collect();
        // The planes, through the level planes' own decoder.
        let per_level: Vec<Result<(usize, usize, usize, f64)>> = (1..=l)
            .into_par_iter()
            .map(|k| {
                let path = rw_mpas::keep::levels::plane_path(&root, id, k, hour);
                let bytes = std::fs::read(&path)?;
                let (head, codes) = rw_mpas::keep::levels::read_wcp(&bytes).map_err(|e| rw_columns::ColumnsError(e.to_string()))?;
                let pc = rw_mpas::keep::levels::PlaneCoding::from_json(&head["coding"]).ok_or_else(|| rw_columns::ColumnsError("coding".into()))?;
                let (mut code_bad, mut value_bad, mut valued) = (0, 0, 0);
                let mut worst = 0.0f64;
                for (j, &p) in positions.iter().enumerate() {
                    let (cc, pc_code) = (col_codes[j][k - 1], codes[p]);
                    if cc != pc_code {
                        code_bad += 1;
                    }
                    let (va, vb) = (file.header.coding[k - 1].decode(cc), pc.decode(pc_code));
                    if va.is_finite() || vb.is_finite() {
                        valued += 1;
                        if va.to_bits() != vb.to_bits() {
                            value_bad += 1;
                            worst = worst.max((va - vb).abs());
                        }
                    }
                }
                Ok((code_bad, value_bad, valued, worst))
            })
            .collect();
        let (mut code_bad, mut value_bad, mut valued) = (0, 0, 0);
        for r in per_level {
            let (c, v, n, _) = r?;
            code_bad += c;
            value_bad += v;
            valued += n;
        }
        failed += code_bad + value_bad;
        rows.push(json!({"field": id, "levels": l, "positions": positions.len(), "compared": positions.len() * l,
                         "valued": valued, "codesDiffer": code_bad, "valuesDiffer": value_bad,
                         "s": (t.elapsed().as_secs_f64() * 10.0).round() / 10.0}));
    }
    // The heights against the run's zgrid file.
    let mut heights = Value::Null;
    if let Some(zg) = a.get("--zgrid") {
        let frame = rw_mpas::keep::levels::Frame::open(Path::new(&zg)).map_err(|e| rw_columns::ColumnsError(e.to_string()))?;
        let (z, li) = frame.read("zgrid").map_err(|e| rw_columns::ColumnsError(e.to_string()))?;
        let cells = run.cells()?;
        let mut hf = run.heights()?;
        let got = hf.values(&positions)?;
        let mut worst = 0.0f64;
        for (j, &p) in positions.iter().enumerate() {
            let c = cells.ids[p] as usize - 1;
            for k in 0..li {
                worst = worst.max((f64::from(got[j * li + k]) - f64::from(z[c * li + k])).abs());
            }
        }
        if worst > 0.5 + 1e-3 {
            failed += 1;
        }
        heights = json!({"positions": positions.len(), "interfaces": li, "worstM": (worst * 1000.0).round() / 1000.0, "boundM": 0.5});
    }
    Ok(json!({"hour": hour, "fields": rows, "heights": heights, "failed": failed, "pass": failed == 0}))
}

fn look(a: &Args) -> Result<Value> {
    let path = a.path("--path")?;
    let spec = rw_columns::look::LookSpec {
        root: a.path("--root")?,
        hour: a.num("--hour")?.unwrap_or(0),
        field: a.need("--field")?,
        cells_mode: a.has("--cells-mode"),
        top_km: a.num("--top-km")?.unwrap_or(20.0),
        width: a.num("--width")?.unwrap_or(1800),
        height: a.num("--height")?.unwrap_or(900),
        out: a.path("--out")?,
        path_name: a.get("--name").unwrap_or_default(),
        path: rw_columns::look::read_path(&path)?,
    };
    rw_columns::look::look(&spec)
}

/// Read timings natively, as the page reads (byte ranges of the blocks a path touches), and the hours' receipts.
fn bench(a: &Args) -> Result<Value> {
    let root = a.path("--root")?;
    let run = Run::open(&root)?;
    let hours = run.hours_whole();
    let mut receipts = Vec::new();
    for &h in &hours {
        if let Ok(b) = std::fs::read(root.join(format!("columns/hours/{h:03}.json"))) {
            let m: Value = serde_json::from_slice(&b)?;
            receipts.push(json!({"hour": h, "receipt": m.get("receipt"), "bytes": m.get("bytes"), "planeBytes": m.get("planeBytes"),
                                 "fields": m.get("fields").and_then(Value::as_object).map(|f| f.iter().map(|(k, v)| (k.clone(), v.get("bytes").cloned().unwrap_or(Value::Null))).collect::<serde_json::Map<_, _>>())}));
        }
    }
    let hour = hours.first().copied().unwrap_or(0);
    let mut reads = Vec::new();
    for p in a.all("--path") {
        let path = rw_columns::look::read_path(Path::new(&p))?;
        let pos: Vec<usize> = path.iter().map(|c| c.pos).collect();
        let t = Instant::now();
        let (mut bytes, mut requests) = (0, 0);
        for f in ["temperature", "theta", "u", "v", "pressure", "w"] {
            let mut file = run.field(f, hour)?;
            let _ = file.values(&pos)?;
            bytes += file.bytes_read;
            requests += file.reads;
        }
        reads.push(json!({"path": p, "cells": pos.len(), "fields": 6, "ms": (t.elapsed().as_secs_f64() * 1e4).round() / 10.0, "bytes": bytes, "reads": requests}));
        let t = Instant::now();
        let (mut bytes, mut requests) = (0, 0);
        for f in rw_columns::COLUMN_FIELDS {
            let mut file = run.field(f, hour)?;
            let _ = file.values(&pos[pos.len() / 2..pos.len() / 2 + 1])?;
            bytes += file.bytes_read;
            requests += file.reads;
        }
        reads.push(json!({"column": pos[pos.len() / 2], "fields": 14, "ms": (t.elapsed().as_secs_f64() * 1e4).round() / 10.0, "bytes": bytes, "reads": requests}));
    }
    Ok(json!({"hours": hours, "receipts": receipts, "nativeReads": reads}))
}

fn main_() -> Result<Value> {
    let args = Args(std::env::args().skip(1).collect());
    let cmd = args.0.first().cloned().unwrap_or_default();
    threads(&args)?;
    match cmd.as_str() {
        "heights" => rw_columns::heights::write_heights(&args.path("--root")?, &args.path("--zgrid")?, rw_columns::DEFLATE_LEVEL),
        "write" => {
            let root = args.path("--root")?;
            let opts = rw_columns::write::HourOptions {
                root: root.clone(),
                hour: args.num("--hour")?.ok_or_else(|| rw_columns::ColumnsError("--hour is needed".into()))?,
                fields: args.get("--fields").map(|s| s.split(',').map(str::to_string).collect()).unwrap_or_default(),
                force: args.has("--force"),
                ..Default::default()
            };
            let marker = rw_columns::write::write_hour(&opts)?;
            let index = rw_columns::index::write_index(&root, None).ok();
            Ok(json!({"written": marker.is_some(), "marker": marker, "hoursWhole": index.and_then(|i| i.get("hoursWhole").cloned())}))
        }
        "index" => rw_columns::index::write_index(&args.path("--root")?, args.get("--wasm").as_deref().map(Path::new)),
        "presets" => rw_columns::presets::write_presets(
            &args.path("--root")?,
            args.num("--hour")?.ok_or_else(|| rw_columns::ColumnsError("--hour is needed".into()))?,
            &args.path("--mesh")?,
        ),
        "style" => rw_columns::style::write_styles(&args.path("--root")?),
        "column" => column(&args),
        "check" => check(&args),
        "look" => look(&args),
        "bench" => bench(&args),
        "--abi" => Ok(json!({"abi": "gpuwm-columns.v1 heights write index presets style column check look bench", "schema": rw_columns::INDEX_SCHEMA})),
        _ => fail("usage: rw_mpas_columns heights|write|index|presets|style|column|check|look|bench --root RUN ..."),
    }
}

fn main() {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    match main_() {
        Ok(v) => println!("{}", serde_json::to_string(&v).unwrap_or_default()),
        Err(e) => {
            eprintln!("rw_mpas_columns: {e}");
            std::process::exit(1);
        }
    }
}

#[allow(dead_code)]
fn _uses(_: ColumnFile) {}
