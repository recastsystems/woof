//! The native-level planes of a hex run for the globe: every field of the level table (`rw_mpas::keep::levels`) on
//! every model level, one per-cell plane a field, level and hour, straight from the history (no work frame, no
//! importer, no lat-lon view: each plane holds the cells' own values, to the row's stated step).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rayon::prelude::*;
use serde_json::{json, Value};

use rw_mpas::keep::levels::{self, Grid, Inputs, LevelField, Source};
use rw_mpas::keep::KeepError;

const USAGE: &str = "\
usage: rw_mpas_levels cells --root RUN_FOLDER (--mesh MESH | --cells-from CELLS.wcc) [--threads N]
       rw_mpas_levels hour  --root RUN_FOLDER --history FILE --start YYYY-MM-DD_HH:MM:SS
                            [--fields all|demo|id,id,...] [--levels-subset 1,22,47] [--zgrid ZGRID.nc]
                            [--landmask STATIC.nc] [--threads N] [--deflate 6] [--again]
       rw_mpas_levels table
       rw_mpas_levels --help | --abi

cells: RUN_FOLDER/cells.wcc (from the mesh, byte for byte the store's, or copied) and levels/mesh.json.
hour:  one forecast hour's planes, levels/<field>/<LLL>/<HHH>.wcp, written in a private lane and moved in one by
       one, then levels/stats/<HHH>.json, then the hour's marker levels/hours/<HHH>.json (last: an hour without a
       marker is not whole). A claim (levels/.lanes/levels-<HHH>.claim) stops two workers drawing one hour; a dead
       worker's claim is taken over. An hour already whole is left as it is unless --again. A frame whose own xtime
       disagrees with its name is refused. Land rows (soil) are drawn over land only, from the history's landmask or
       xland, else --landmask's (the run's static or init file); with neither they are left out, and the marker says
       why. The soil layers' thicknesses come from dzs, else the four Noah layers of every MPAS init.
table: the level table as JSON.
stdout: LEVELS_TIMING stage=<name> wall_s= cpu_s= rss_gb= lines, then LEVELS_HOUR or CLAIMED or HELD.
Exit 2 names a refusal a caller acts on (stale-maps, missing-field); 1 any other.";

const ABI: &str = "gpuwm-rw-mpas-levels-v1\tWCP1\twoof-wxlevels/1\tLEVELS_TIMING\tLEVELS_HOUR\tCLAIMED\tHELD";

pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str =
    concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn need(args: &[String], name: &str) -> Result<String, KeepError> {
    arg(args, name).ok_or_else(|| KeepError::Refusal(format!("{name} is required")))
}

fn usage() -> (f64, f64) {
    let cpu = std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let fields: Vec<String> = s.rsplit_once(')')?.1.split_whitespace().map(str::to_string).collect();
            Some((fields.get(11)?.parse::<f64>().ok()? + fields.get(12)?.parse::<f64>().ok()?) / 100.0)
        })
        .unwrap_or(-1.0);
    let rss = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:"))?.split_whitespace().nth(1)?.parse::<f64>().ok())
        .map(|kb| kb / 1024.0 / 1024.0)
        .unwrap_or(-1.0);
    (cpu, rss)
}

fn timing(stage: &str, wall_s: f64) {
    let (cpu_s, rss_gb) = usage();
    println!("LEVELS_TIMING stage={stage} wall_s={wall_s:.3} cpu_s={cpu_s:.2} rss_gb={rss_gb:.3}");
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), KeepError> {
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

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let d = Sha256::digest(bytes);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn own_sha256() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .map(|b| sha256_hex(&b))
        .unwrap_or_default()
}

fn r1(x: f64) -> Value {
    if x.is_finite() {
        json!((x * 10.0).round() / 10.0)
    } else {
        Value::Null
    }
}

fn r3(x: f64) -> Value {
    if x.is_finite() {
        json!((x * 1000.0).round() / 1000.0)
    } else {
        Value::Null
    }
}

// ------------------------------------------------------------------------------------------------ cells

fn run_cells(args: &[String]) -> Result<(), KeepError> {
    let root = PathBuf::from(need(args, "--root")?);
    std::fs::create_dir_all(root.join("levels"))?;
    let target = root.join("cells.wcc");
    let t = Instant::now();
    let mut mesh_km: Option<f64> = None;
    let mut mesh_name = String::new();
    if let Some(mesh) = arg(args, "--mesh") {
        let mesh = PathBuf::from(mesh);
        let arrays = rw_mpas::keep::plan::MeshArrays::read(&mesh)?;
        let file = netcrust::File::open(&mesh).map_err(|e| KeepError::Refusal(e.to_string()))?;
        if let Ok(mut dc) = file.read_f64("dcEdge") {
            let m = dc.len() / 2;
            dc.select_nth_unstable_by(m, |a, b| a.partial_cmp(b).unwrap());
            // A grid file is on the unit sphere (its sphere_radius is 1): the spacing is then times the Earth's
            // radius the cell file uses.
            let metres = if dc[m] < 10.0 { dc[m] * 6_371_229.0 } else { dc[m] };
            mesh_km = Some(metres / 1000.0);
        }
        mesh_name = mesh.file_name().and_then(|n| n.to_str()).unwrap_or("").split('.').take(2).collect::<Vec<_>>().join(".");
        if !target.is_file() || args.iter().any(|a| a == "--again") {
            let (bytes, summary) = rw_mpas::keep::cells::centres_file(&mesh, &arrays)?;
            write_atomic(&target, &bytes)?;
            println!("CELLS\tcells.wcc\t{}", serde_json::to_string(&summary)?);
        }
    } else if let Some(from) = arg(args, "--cells-from") {
        if !target.is_file() {
            let bytes = std::fs::read(&from)?;
            write_atomic(&target, &bytes)?;
        }
    } else if !target.is_file() {
        return Err(KeepError::Refusal("--mesh or --cells-from names where cells.wcc comes from".into()));
    }
    let bytes = std::fs::read(&target)?;
    let ids = levels::wcc_ids(&bytes)?;
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let doc = json!({
        "cells": ids.len(), "cellsSha256": sha256_hex(&bytes), "cellsVersion": version, "cellsBytes": bytes.len(),
        "meshKm": mesh_km.map(|k| (k * 10.0).round() / 10.0), "dcEdgeMedianKm": mesh_km.map(|k| (k * 1000.0).round() / 1000.0),
        "mesh": mesh_name,
    });
    write_atomic(&root.join("levels").join("mesh.json"), serde_json::to_string_pretty(&doc)?.as_bytes())?;
    timing("cells", t.elapsed().as_secs_f64());
    println!("FINISHED\tcells={}\tsha256={}", ids.len(), doc["cellsSha256"].as_str().unwrap_or(""));
    Ok(())
}

// ------------------------------------------------------------------------------------------------ one hour

fn parse_levels(spec: Option<String>) -> Result<Option<Vec<usize>>, KeepError> {
    let Some(spec) = spec else { return Ok(None) };
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            let (a, b): (usize, usize) = (
                a.parse().map_err(|_| KeepError::Refusal(format!("bad level {part}")))?,
                b.parse().map_err(|_| KeepError::Refusal(format!("bad level {part}")))?,
            );
            out.extend(a..=b);
        } else {
            out.push(part.parse().map_err(|_| KeepError::Refusal(format!("bad level {part}")))?);
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(Some(out))
}

struct FieldResult {
    id: &'static str,
    grid: Grid,
    levels: Vec<usize>,
    bytes: u64,
    stats: BTreeMap<usize, levels::PlaneStats>,
    files: Vec<(PathBuf, PathBuf)>,
}

#[allow(clippy::too_many_arguments)]
fn draw_field(
    field: &'static LevelField,
    inputs: &Inputs<'_>,
    order: &[u32],
    count: usize,
    subset: Option<&[usize]>,
    hour: u32,
    deflate: u32,
    lane: &Path,
    root: &Path,
) -> Result<FieldResult, KeepError> {
    let levels_wanted: Vec<usize> = (1..=count).filter(|l| subset.is_none_or(|s| s.contains(l))).collect();
    let made: Vec<Result<(usize, u64, Option<levels::PlaneStats>, PathBuf, PathBuf), KeepError>> = levels_wanted
        .par_iter()
        .map(|&level| {
            let (bytes, stats) = levels::make_plane(field, inputs, order, level - 1, hour, deflate);
            let at = levels::plane_path(lane, field.id, level, hour);
            if let Some(parent) = at.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&at, &bytes)?;
            Ok((level, bytes.len() as u64, stats, at, levels::plane_path(root, field.id, level, hour)))
        })
        .collect();
    let mut out = FieldResult { id: field.id, grid: field.grid, levels: Vec::new(), bytes: 0, stats: BTreeMap::new(), files: Vec::new() };
    for m in made {
        let (level, bytes, stats, from, to) = m?;
        out.levels.push(level);
        out.bytes += bytes;
        if let Some(s) = stats {
            out.stats.insert(level, s);
        }
        out.files.push((from, to));
    }
    Ok(out)
}

fn run_hour(args: &[String]) -> Result<(), KeepError> {
    let started = Instant::now();
    let root = PathBuf::from(need(args, "--root")?);
    let history = PathBuf::from(need(args, "--history")?);
    let start = rw_mpas::history::Timestamp::parse(&need(args, "--start")?)?;
    let valid = rw_mpas::history::Timestamp::of_history_file(&history)?;
    let seconds = valid.seconds_since(&start);
    if seconds < 0 || seconds % 3600 != 0 {
        return Err(KeepError::Refusal(format!(
            "{} is {seconds} s after the start: not a whole forecast hour",
            history.display()
        )));
    }
    let hour = (seconds / 3600) as u32;
    let fields = levels::select_fields(&arg(args, "--fields").unwrap_or_else(|| "all".into()))?;
    let subset = parse_levels(arg(args, "--levels-subset"))?;
    let deflate: u32 = arg(args, "--deflate").map(|s| s.parse().unwrap_or(levels::DEFLATE_LEVEL)).unwrap_or(levels::DEFLATE_LEVEL);
    let threads: usize = arg(args, "--threads").map(|s| s.parse().unwrap_or(0)).unwrap_or(0);
    let zgrid = arg(args, "--zgrid").map(PathBuf::from);
    let landmask_file = arg(args, "--landmask").map(PathBuf::from);
    let again = args.iter().any(|a| a == "--again");
    let marker = root.join("levels").join("hours").join(format!("{hour:03}.json"));
    if marker.is_file() && !again {
        println!("HELD\thour={hour}\t{}", marker.display());
        return Ok(());
    }
    let identity = rw_mpas::keep::hour::hour_identity(&history)?;
    let Some(claim) = levels::claim_hour(&root, hour)? else {
        println!("CLAIMED\thour={hour}\tanother worker holds it");
        return Ok(());
    };
    let lane = root.join("levels").join(".lanes").join(format!("levels-{hour:03}-{}", std::process::id()));
    let result = (|| -> Result<(), KeepError> {
        let _ = std::fs::remove_dir_all(&lane);
        std::fs::create_dir_all(&lane)?;
        let pool = rw_mpas::keep::pool_of(threads)?;
        pool.install(|| -> Result<(), KeepError> {
            let t = Instant::now();
            let frame = levels::Frame::open(&history)?;
            let valid_from = levels::valid_time_from(&valid.iso(), frame.xtime().as_deref())
                .map_err(|e| KeepError::StaleMaps(format!("{}: {e}", history.display())))?;
            let extra = match landmask_file.as_ref() {
                Some(p) => Some(levels::Frame::open(p)?),
                None => None,
            };
            let wcc = std::fs::read(root.join("cells.wcc")).map_err(|e| {
                KeepError::Refusal(format!("{}: {e} (rw_mpas_levels cells writes it)", root.join("cells.wcc").display()))
            })?;
            let order = levels::cell_order(&wcc, &frame.read_ids()?)?;
            timing("open", t.elapsed().as_secs_f64());

            // The land mask, when a land row is asked for.
            let land = if fields.iter().any(|f| f.land_only) { levels::land_mask(&frame, extra.as_ref())? } else { None };
            let soil = levels::soil_thickness(&frame, extra.as_ref(), frame.n_soil)?;

            // The rows this history can make; the rest are named.
            let mut absent: Vec<String> = Vec::new();
            let mut absent_why = serde_json::Map::new();
            let fields: Vec<&'static LevelField> = fields
                .into_iter()
                .filter(|f| {
                    let names: Vec<&str> = match f.source {
                        Source::Direct(n) => vec![n],
                        s => s.inputs().to_vec(),
                    };
                    let ok = names.iter().all(|n| frame.has(n)) && levels::grid_count(f.grid, &frame) > 0;
                    if !ok {
                        absent.push(f.id.to_string());
                        absent_why.insert(f.id.to_string(), json!("the history does not hold it"));
                    } else if f.land_only && land.is_none() {
                        absent.push(f.id.to_string());
                        absent_why.insert(
                            f.id.to_string(),
                            json!("no land mask: landmask or xland is in neither the history nor --landmask"),
                        );
                        return false;
                    }
                    ok
                })
                .collect();

            // The shared inputs (what the derived fields read, and pressure for the level labels): read side by side.
            let t = Instant::now();
            let mut shared: Vec<&'static str> = vec!["pressure"];
            for f in &fields {
                if !matches!(f.source, Source::Direct(_)) {
                    for n in f.source.inputs() {
                        if !shared.contains(n) {
                            shared.push(n);
                        }
                    }
                }
            }
            let read: Vec<Result<(Vec<f32>, usize), KeepError>> = shared.par_iter().map(|n| frame.read(n)).collect();
            let mut held: BTreeMap<&'static str, (Vec<f32>, usize)> = BTreeMap::new();
            for (n, r) in shared.iter().zip(read) {
                held.insert(n, r?);
            }
            let land_from = land.as_ref().map(|(_, from)| from.clone());
            if let Some((mask, _)) = land {
                held.insert(levels::LAND_MASK, (mask, 1));
            }
            timing("read-shared", t.elapsed().as_secs_f64());

            // The fields in table order; a direct field not held is read beside the previous field's planes.
            let mut results: Vec<FieldResult> = Vec::new();
            let direct_name = |f: &LevelField| f.source.direct().filter(|n| !held.contains_key(n));
            let mut prefetched: Option<(&'static str, Result<(Vec<f32>, usize), KeepError>)> = None;
            let t_fields = Instant::now();
            for (i, &f) in fields.iter().enumerate() {
                let t = Instant::now();
                let own: Option<(Vec<f32>, usize)> = match direct_name(f) {
                    Some(n) => match prefetched.take() {
                        Some((m, r)) if m == n => Some(r?),
                        _ => Some(frame.read(n)?),
                    },
                    None => None,
                };
                let next_name = fields[i + 1..].iter().find_map(|&g| direct_name(g));
                let mut vars: BTreeMap<&'static str, (&[f32], usize)> =
                    held.iter().map(|(k, (v, l))| (*k, (v.as_slice(), *l))).collect();
                if let (Some(n), Some((v, l))) = (f.source.direct(), own.as_ref()) {
                    vars.insert(n, (v.as_slice(), *l));
                }
                let inputs = Inputs { vars };
                let count = levels::grid_count(f.grid, &frame);
                let (drawn, next) = rayon::join(
                    || draw_field(f, &inputs, &order, count, subset.as_deref(), hour, deflate, &lane, &root),
                    || next_name.map(|n| (n, frame.read(n))),
                );
                prefetched = next;
                let drawn = drawn?;
                println!(
                    "LEVELS_FIELD\t{}\tplanes={}\tbytes={}\twall_s={:.2}",
                    f.id,
                    drawn.levels.len(),
                    drawn.bytes,
                    t.elapsed().as_secs_f64()
                );
                results.push(drawn);
            }
            timing("planes", t_fields.elapsed().as_secs_f64());

            // The level labels: pressure over all cells, heights from zgrid (or hydrostatic from the frame).
            let t = Instant::now();
            let (p, pl) = held.get("pressure").map(|(v, l)| (v.as_slice(), *l)).unwrap();
            let pressures = levels::level_pressures(p, pl);
            let ter = frame.read_f64("ter")?;
            let (full_h, half_h, heights_from) = match zgrid.as_ref().filter(|z| z.is_file()) {
                Some(z) => {
                    let zf = levels::Frame::open(z)?;
                    let (zg, zl) = zf.read("zgrid")?;
                    if zg.len() != ter.len() * zl {
                        return Err(KeepError::StaleMaps(format!("{} is not this mesh's zgrid", z.display())));
                    }
                    let (a, b) = levels::heights_from_zgrid(&zg, &ter, zl);
                    (a, b, "zgrid")
                }
                None => {
                    let (ps, _) = frame.read("surface_pressure")?;
                    let (rho, _) = frame.read("rho")?;
                    let q = match held.get("qv") {
                        Some((v, _)) => v.clone(),
                        None => frame.read("qv")?.0,
                    };
                    let (a, b) = levels::heights_hydrostatic(&ps, &ter, p, &rho, &q, pl);
                    (a, b, "hydrostatic")
                }
            };
            timing("labels", t.elapsed().as_secs_f64());

            // The stats, then every file moved in, then the marker.
            let t = Instant::now();
            let mut planes_doc = serde_json::Map::new();
            let mut fields_doc = serde_json::Map::new();
            let (mut total_bytes, mut total_planes) = (0u64, 0usize);
            for r in &results {
                let mut per = serde_json::Map::new();
                for (level, s) in &r.stats {
                    per.insert(format!("{level:03}"), s.to_json());
                }
                planes_doc.insert(r.id.to_string(), Value::Object(per));
                let with_values: Vec<usize> = r.stats.iter().filter(|(_, s)| s.valued > 0).map(|(l, _)| *l).collect();
                let zero = !r.stats.is_empty() && r.stats.values().all(|s| s.valued == 0 || s.zero);
                fields_doc.insert(
                    r.id.to_string(),
                    json!({"grid": r.grid.name(), "levels": r.levels, "bytes": r.bytes, "zero": zero, "withValues": with_values}),
                );
                total_bytes += r.bytes;
                total_planes += r.levels.len();
            }
            let label = |h: &levels::Heights| -> Value {
                Value::Array(h.iter().map(|(sea, land, asl)| json!([r1(*sea), r1(*land), r1(*asl)])).collect())
            };
            let stats = json!({
                "schema": "woof-wxlevels-stats/1", "hour": hour, "valid": valid.iso(), "planes": planes_doc,
                "grids": {
                    "full": {"pHPa": pressures.iter().map(|(m, a, b)| json!([r3(*m), r3(*a), r3(*b)])).collect::<Vec<_>>(),
                             "z": label(&full_h)},
                    "interface": {"z": label(&half_h)},
                    "soil": soil.as_ref().map(|(dz, from)| json!({"dzM": dz, "from": from})),
                },
                "heightsFrom": heights_from,
            });
            let stats_path = root.join("levels").join("stats").join(format!("{hour:03}.json"));
            // An hour drawn again leaves the index first: its marker goes before any file of it is replaced.
            if marker.is_file() {
                std::fs::remove_file(&marker)?;
            }
            for r in &results {
                for (from, to) in &r.files {
                    if let Some(parent) = to.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::rename(from, to)?;
                }
            }
            write_atomic(&stats_path, serde_json::to_string(&stats)?.as_bytes())?;
            let (_, rss) = usage();
            let doc = json!({
                "schema": "woof-wxlevels-hour/1", "hour": hour, "valid": valid.iso(), "start": start.iso(),
                "history": history.file_name().and_then(|n| n.to_str()), "historyBytes": identity.bytes,
                "durableMark": identity.durable_mark, "cells": order.len(), "levels": frame.n_levels,
                "soilLevels": frame.n_soil, "planes": total_planes, "bytes": total_bytes, "fields": fields_doc,
                "absent": absent, "absentWhy": absent_why, "subset": subset, "table": levels::TABLE_VERSION,
                "validFrom": valid_from, "landMask": land_from,
                "writer": {"rw_mpas_levels": own_sha256(), "source_rev": env!("GPUWM_BRIDGE_SOURCE_REV")},
                "seconds": (started.elapsed().as_secs_f64() * 10.0).round() / 10.0, "peakRssGb": (rss * 100.0).round() / 100.0,
                "threads": rayon::current_num_threads(), "deflate": deflate, "heightsFrom": heights_from,
            });
            write_atomic(&marker, serde_json::to_string_pretty(&doc)?.as_bytes())?;
            timing("move-in", t.elapsed().as_secs_f64());
            println!(
                "LEVELS_HOUR\thour={hour}\tplanes={total_planes}\tbytes={total_bytes}\twall_s={:.1}\trss_gb={rss:.2}\tthreads={}",
                started.elapsed().as_secs_f64(),
                rayon::current_num_threads()
            );
            Ok(())
        })
    })();
    let _ = std::fs::remove_dir_all(&lane);
    let _ = std::fs::remove_file(&claim);
    result
}

fn run_table() -> Result<(), KeepError> {
    let rows: Vec<Value> = levels::LEVEL_FIELDS
        .iter()
        .map(|f| {
            json!({"id": f.id, "name": f.name, "units": f.units, "grid": f.grid.name(), "source": format!("{:?}", f.source),
                   "coding": format!("{:?}", f.coding), "style": format!("{:?}", f.style), "palette": format!("{:?}", f.palette),
                   "hidden": f.hidden, "demo": f.demo, "onlyIfNonzero": f.only_if_nonzero})
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&json!({"table": levels::TABLE_VERSION, "fields": rows}))?);
    Ok(())
}

fn main() -> ExitCode {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return if args.is_empty() { ExitCode::FAILURE } else { ExitCode::SUCCESS };
    }
    if args.iter().any(|a| a == "--abi") {
        println!("{ABI}");
        return ExitCode::SUCCESS;
    }
    let result = match args[0].as_str() {
        "cells" => run_cells(&args),
        "hour" => run_hour(&args),
        "table" => run_table(),
        other => Err(KeepError::Refusal(format!("unknown command {other}; see --help"))),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rw_mpas_levels: {}: {e}", e.reason());
            ExitCode::from(e.exit_code())
        }
    }
}
