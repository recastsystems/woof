//! Writing one hour of columns from the run's finished level planes (`levels/<field>/<LLL>/<HHH>.wcp`), read
//! through the level planes' own decoder (`rw_mpas::keep::levels::read_wcp`), so a column's codes are the planes'
//! codes and its values are the globe's, bit for bit.
//!
//! The discipline is the level writer's: an hour is written only once `levels/hours/HHH.json` says its planes are
//! whole; a claim stops two workers writing one hour (a dead worker's claim is taken over); the hour's files are
//! written in a private lane `columns/.lanes/columns-HHH/` and moved in one by one; then the marker
//! `columns/hours/HHH.json`; then the index is written again. A killed hour leaves no marker, and the index lists
//! only hours with one.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use serde_json::{json, Value};

use crate::wcx::{block_codes, block_count, encode_block, file_bytes};
use crate::{fail, Result, BLOCK_CELLS, COLUMN_FIELDS, DEFLATE_LEVEL, SCHEME};

pub(crate) fn read_json(path: &Path) -> Option<Value> {
    std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

/// Write a file through a dot-named neighbour and a rename, so a reader never sees half of it.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id()
    ));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Whether the worker `pid` holding a claim is alive. Linux reads `/proc/<pid>` (a host with no `/proc` and no other
/// rule counts every worker alive, so a claim waits and is never taken from a live one); Windows asks the process
/// table. THE BREAKAGE (3.0.8, public ci native windows-2025): Windows has no `/proc`, so every claim read as alive and
/// a dead worker's hour was never written again.
fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        windows_pid_alive(pid)
    }
    #[cfg(not(windows))]
    {
        Path::new(&format!("/proc/{pid}")).exists() || !Path::new("/proc").exists()
    }
}

/// Windows: the process table. `OpenProcess` with the least access, then `GetExitCodeProcess` still reporting
/// `STILL_ACTIVE`; a process this user may not open (access denied) exists, so it is alive. A process that exited
/// with code 259 reads as alive: such a claim waits, it is never taken from a live worker.
#[cfg(windows)]
fn windows_pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: plain Win32 calls on a handle this function opens and closes; `code` outlives the call writing it.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut code: u32 = 0;
        let read = GetExitCodeProcess(handle, &mut code);
        CloseHandle(handle);
        read != 0 && code == STILL_ACTIVE as u32
    }
}

/// Claim an hour (`columns/.lanes/columns-HHH.claim` holding the pid). `None` when a live worker holds it.
pub fn claim_hour(root: &Path, hour: u32) -> Result<Option<PathBuf>> {
    use std::io::Write;
    let lanes = root.join("columns").join(".lanes");
    std::fs::create_dir_all(&lanes)?;
    let claim = lanes.join(format!("columns-{hour:03}.claim"));
    for _ in 0..2 {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&claim) {
            Ok(mut f) => {
                writeln!(f, "{}", std::process::id())?;
                return Ok(Some(claim));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let holder = std::fs::read_to_string(&claim).ok().and_then(|s| s.trim().parse::<u32>().ok());
                match holder {
                    Some(pid) if pid != std::process::id() && pid_alive(pid) => return Ok(None),
                    _ => {
                        let _ = std::fs::remove_file(&claim);
                    }
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(None)
}

/// The levels index of a run folder.
pub fn levels_index(root: &Path) -> Result<Value> {
    let p = root.join("levels").join("index.json");
    read_json(&p).ok_or_else(|| crate::ColumnsError(format!("{} is missing or unreadable: the run has no level planes", p.display())))
}

/// A field's grid and level count, from the levels index.
pub fn field_grid(levels: &Value, id: &str) -> Result<(String, usize)> {
    let row = levels
        .get("fields")
        .and_then(Value::as_array)
        .and_then(|a| a.iter().find(|f| f.get("id").and_then(Value::as_str) == Some(id)))
        .ok_or_else(|| crate::ColumnsError(format!("the level planes offer no {id}")))?;
    let grid = row.get("grid").and_then(Value::as_str).unwrap_or("full").to_string();
    let count = levels.pointer(&format!("/grids/{grid}/count")).and_then(Value::as_u64).unwrap_or(0) as usize;
    if count == 0 {
        return fail(format!("the levels index gives no level count for the {grid} grid of {id}"));
    }
    Ok((grid, count))
}

/// The cell file's sha256, checked against the levels index (the planes' cells).
pub fn cells_sha(root: &Path, levels: &Value) -> Result<String> {
    let bytes = std::fs::read(root.join("cells.wcc"))?;
    let have = crate::read::sha256_hex(&bytes);
    let want = levels.get("cellsSha256").and_then(Value::as_str).unwrap_or_default();
    if have != want {
        return fail(format!(
            "cells.wcc (sha256 {}) is not the cell file the level planes were written for ({}): no columns are written \
             at another mesh's cells",
            &have[..12],
            want.get(..12).unwrap_or(want)
        ));
    }
    Ok(have)
}

/// What one field's file came to.
#[derive(Debug, Clone)]
pub struct FieldWritten {
    pub field: String,
    pub bytes: u64,
    pub plane_bytes: u64,
    pub header_bytes: u64,
    pub read_s: f64,
    pub encode_s: f64,
}

/// One field's 127 (or 128) planes of an hour: their codes plane by plane, their codings, and their bytes on disk.
pub fn read_planes(root: &Path, field: &str, levels: usize, hour: u32, cells: usize) -> Result<(Vec<Vec<u16>>, Vec<Value>, u64)> {
    let got: Vec<Result<(Vec<u16>, Value, u64)>> = (1..=levels)
        .into_par_iter()
        .map(|k| {
            let path = rw_mpas::keep::levels::plane_path(root, field, k, hour);
            let bytes = std::fs::read(&path).map_err(|e| crate::ColumnsError(format!("{}: {e}", path.display())))?;
            let (head, codes) = rw_mpas::keep::levels::read_wcp(&bytes)
                .map_err(|e| crate::ColumnsError(format!("{}: {e}", path.display())))?;
            let same = head.get("field").and_then(Value::as_str) == Some(field)
                && head.get("level").and_then(Value::as_u64) == Some(k as u64)
                && head.get("hour").and_then(Value::as_u64) == Some(u64::from(hour))
                && head.get("order").and_then(Value::as_str) == Some("cells.wcc")
                && codes.len() == cells;
            if !same {
                return fail(format!("{} is not {field} level {k} hour {hour} on {cells} cells", path.display()));
            }
            let coding = head.get("coding").cloned().unwrap_or(Value::Null);
            if crate::coding::Coding::from_json(&coding).is_none() {
                return fail(format!("{}: a coding this writer does not know", path.display()));
            }
            Ok((codes, coding, bytes.len() as u64))
        })
        .collect();
    let mut planes = Vec::with_capacity(levels);
    let mut codings = Vec::with_capacity(levels);
    let mut bytes = 0;
    for g in got {
        let (c, h, b) = g?;
        planes.push(c);
        codings.push(h);
        bytes += b;
    }
    Ok((planes, codings, bytes))
}

/// One field's WCX1 file of an hour, from its planes.
pub fn field_file(
    field: &str,
    grid: &str,
    hour: u32,
    planes: &[Vec<u16>],
    codings: &[Value],
    units: &str,
    cells_sha: &str,
    deflate: u32,
) -> Vec<u8> {
    let cells = planes[0].len();
    let levels = planes.len();
    let blocks = block_count(cells, BLOCK_CELLS);
    let blobs: Vec<Vec<u8>> = (0..blocks)
        .into_par_iter()
        .map(|b| {
            let codes = block_codes(planes, b, cells, BLOCK_CELLS);
            encode_block(&codes, codes.len() / levels, levels, deflate)
        })
        .collect();
    let header = json!({
        "field": field, "grid": grid, "levels": levels, "hour": hour, "cells": cells, "order": "cells.wcc",
        "cellsSha256": cells_sha, "block": BLOCK_CELLS, "scheme": SCHEME, "units": units, "coding": codings,
    });
    file_bytes(&header, &blobs)
}

/// CPU seconds and peak memory of this process so far (Linux `/proc`; None elsewhere).
pub fn usage() -> (Option<f64>, Option<f64>) {
    let cpu = std::fs::read_to_string("/proc/self/stat").ok().and_then(|s| {
        let rest = s.rsplit_once(')')?.1;
        let f: Vec<&str> = rest.split_whitespace().collect();
        let (u, k) = (f.get(11)?.parse::<f64>().ok()?, f.get(12)?.parse::<f64>().ok()?);
        Some((u + k) / 100.0)
    });
    let peak = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
        Some(line.split_whitespace().nth(1)?.parse::<f64>().ok()? / 1024.0)
    });
    (cpu, peak)
}

/// What a write asks.
#[derive(Debug, Clone)]
pub struct HourOptions {
    pub root: PathBuf,
    pub hour: u32,
    /// Empty: [`COLUMN_FIELDS`].
    pub fields: Vec<String>,
    pub deflate: u32,
    /// Write again when the hour is already whole.
    pub force: bool,
}

/// Write one hour of columns. `Ok(None)` when another live worker holds the hour or it is already whole.
pub fn write_hour(opts: &HourOptions) -> Result<Option<Value>> {
    let t0 = Instant::now();
    let root = &opts.root;
    let hour = opts.hour;
    if read_json(&root.join("levels").join("hours").join(format!("{hour:03}.json"))).is_none() {
        return fail(format!("hour {hour} of the level planes is not whole yet (no levels/hours/{hour:03}.json)"));
    }
    let marker_path = root.join("columns").join("hours").join(format!("{hour:03}.json"));
    if !opts.force && read_json(&marker_path).is_some() {
        return Ok(None);
    }
    let levels = levels_index(root)?;
    let cells = levels.get("cells").and_then(Value::as_u64).unwrap_or(0) as usize;
    let sha = cells_sha(root, &levels)?;
    let fields: Vec<String> =
        if opts.fields.is_empty() { COLUMN_FIELDS.iter().map(|s| s.to_string()).collect() } else { opts.fields.clone() };
    let Some(claim) = claim_hour(root, hour)? else { return Ok(None) };
    let lane = root.join("columns").join(".lanes").join(format!("columns-{hour:03}"));
    let _ = std::fs::remove_dir_all(&lane);
    std::fs::create_dir_all(&lane)?;
    let result = (|| -> Result<Value> {
        let mut written = Vec::new();
        for id in &fields {
            let (grid, count) = field_grid(&levels, id)?;
            let units = levels
                .get("fields")
                .and_then(Value::as_array)
                .and_then(|a| a.iter().find(|f| f.get("id").and_then(Value::as_str) == Some(id.as_str())))
                .and_then(|f| f.get("units"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let t = Instant::now();
            let (planes, codings, plane_bytes) = read_planes(root, id, count, hour, cells)?;
            let read_s = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let bytes = field_file(id, &grid, hour, &planes, &codings, &units, &sha, opts.deflate);
            drop(planes);
            let header_bytes = 8 + u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as u64
                + 8 * (block_count(cells, BLOCK_CELLS) as u64 + 1);
            std::fs::write(lane.join(format!("{id}.wcx")), &bytes)?;
            written.push(FieldWritten {
                field: id.clone(),
                bytes: bytes.len() as u64,
                plane_bytes,
                header_bytes,
                read_s,
                encode_s: t.elapsed().as_secs_f64(),
            });
        }
        // Moved in one by one, then the marker.
        for w in &written {
            let to = root.join(crate::column_file(&w.field, hour));
            std::fs::create_dir_all(to.parent().unwrap())?;
            std::fs::rename(lane.join(format!("{}.wcx", w.field)), &to)?;
        }
        let (cpu, peak) = usage();
        let wall = t0.elapsed().as_secs_f64();
        let exe = std::env::current_exe().ok().and_then(|p| std::fs::read(p).ok()).map(|b| crate::read::sha256_hex(&b));
        let marker = json!({
            "hour": hour, "cellsSha256": sha, "block": BLOCK_CELLS, "scheme": SCHEME,
            "fields": written.iter().map(|w| (w.field.clone(), json!({
                "bytes": w.bytes, "planeBytes": w.plane_bytes, "headerBytes": w.header_bytes,
                "readS": (w.read_s * 100.0).round() / 100.0, "encodeS": (w.encode_s * 100.0).round() / 100.0,
            }))).collect::<serde_json::Map<String, Value>>(),
            "bytes": written.iter().map(|w| w.bytes).sum::<u64>(),
            "planeBytes": written.iter().map(|w| w.plane_bytes).sum::<u64>(),
            "receipt": {"wallS": (wall * 10.0).round() / 10.0, "cpuS": cpu.map(|c| (c * 10.0).round() / 10.0),
                        "peakMb": peak.map(f64::round), "threads": rayon::current_num_threads(), "deflate": opts.deflate},
            "writer": {"rw_mpas_columns": exe},
        });
        write_atomic(&marker_path, &serde_json::to_vec_pretty(&marker)?)?;
        Ok(marker)
    })();
    let _ = std::fs::remove_dir_all(&lane);
    let _ = std::fs::remove_file(&claim);
    result.map(Some)
}

/// The whole hours of the columns: markers that parse, name their hour, and whose files are all there at the sizes
/// the marker gives.
pub fn whole_hours(root: &Path) -> Vec<(u32, Value)> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir(root.join("columns").join("hours")) else { return out };
    for e in dir.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let Some(Ok(hour)) = name.strip_suffix(".json").map(str::parse::<u32>) else { continue };
        let Some(marker) = read_json(&e.path()) else { continue };
        if marker.get("hour").and_then(Value::as_u64) != Some(u64::from(hour)) {
            continue;
        }
        let whole = marker.get("fields").and_then(Value::as_object).is_some_and(|f| {
            !f.is_empty()
                && f.iter().all(|(id, row)| {
                    let want = row.get("bytes").and_then(Value::as_u64);
                    std::fs::metadata(root.join(crate::column_file(id, hour))).ok().map(|m| m.len()) == want
                })
        });
        if whole {
            out.push((hour, marker));
        }
    }
    out.sort_by_key(|(h, _)| *h);
    out
}

impl Default for HourOptions {
    fn default() -> Self {
        HourOptions { root: PathBuf::new(), hour: 0, fields: Vec::new(), deflate: DEFLATE_LEVEL, force: false }
    }
}
