//! One export request: find the frames, compute each one's fields, write the
//! files, the manifest and the localisation tree.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use chrono::NaiveDateTime;
use rayon::prelude::*;
use rw_mlexport::inputs::{self, Candidate};
use rw_mlexport::times;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::catalog::{self, Row, Shape};
use crate::grib::{self, Clock, Plane, Window};
use crate::history::{self, Columns, Meta};
use crate::levels::{self, Kind, Set};
use crate::request::Request;
use crate::scatter::{self, Volume};
use crate::{fail, hail, localization, netcdf, ptype, refuse, Result, MANIFEST_SCHEMA};

fn utc(seconds: i64) -> Result<NaiveDateTime> {
    chrono::DateTime::from_timestamp(seconds, 0)
        .map(|d| d.naive_utc())
        .ok_or_else(|| refuse(format!("time {seconds} s is outside the GRIB2 calendar range")))
}

fn stamp(seconds: i64) -> String {
    format!("{}Z", times::iso(seconds).replace(['-', ':'], ""))
}

/// The history's own reflectivity, where this request may use it: an S-band
/// quantity, and one the scheme filled.
fn own_reflectivity<'a>(c: &'a Columns, req: &Request) -> Option<&'a Vec<f32>> {
    // A scheme that writes no reflectivity (CAMMGMP, 11) keeps the array's
    // initial 0.0 in every cell, and so does any WRF history's first frame.
    // THE BREAKAGE THIS PREVENTS (2026-12-15): such a storm was exported as a
    // flat 0 dBZ over the whole domain, with a hail size of 0 from it.
    c.refl.as_ref().filter(|r| req.reflectivity == "model" && req.band == "S" && r.par_iter().any(|z| !z.is_nan() && *z != 0.0))
}

/// The reflectivity this export carries, dBZ on the mass levels, and how it
/// was made.
fn reflectivity(c: &Columns, v: &Volume, req: &Request) -> (Vec<f32>, String) {
    let operator = |i: usize| {
        let z = v.moments[i][0];
        levels::to_dbz(f64::from(z))
    };
    match own_reflectivity(c, req) {
        Some(refl) => {
            let (cells, nx, ny) = (c.cells(), c.nx, c.ny);
            let values = (0..refl.len())
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % cells % nx, i % cells / nx);
                    let edge = x == 0 || y == 0 || x + 1 == nx || y + 1 == ny;
                    // The microphysics never runs on the outermost ring, which
                    // keeps the array's initial 0.0: a false 0 dBZ frame
                    // around the domain.  The operator's value stands there.
                    if !c.temperature[i].is_finite() {
                        f32::NAN
                    } else if (edge && refl[i] == 0.0) || refl[i].is_nan() {
                        operator(i)
                    } else {
                        refl[i]
                    }
                })
                .collect();
            (values, "REFL_10CM, the microphysics scheme's own 10 cm reflectivity".into())
        }
        None => {
            let why = match (req.reflectivity.as_str(), req.band.as_str()) {
                ("operator", _) => "--reflectivity operator",
                (_, "S") if c.refl.is_some() => "REFL_10CM is 0 in every cell: never filled",
                (_, "S") => "the history carries no REFL_10CM",
                _ => "REFL_10CM is an S-band quantity",
            };
            ((0..v.moments.len()).into_par_iter().map(operator).collect(), format!("the scattering operator's Zh ({why})"))
        }
    }
}

/// Everything one frame writes.
struct Computed {
    sets: Vec<Set>,
    /// `[row][set][level]` planes.
    volumes: Vec<(&'static Row, Vec<Vec<Vec<f32>>>)>,
    planes: Vec<(&'static Row, Vec<f32>)>,
    omitted: Vec<(String, String)>,
    operator: Value,
}

fn compute(m: &Meta, c: &Columns, req: &Request, window: std::result::Result<Window, String>) -> Result<Computed> {
    let choice = scatter::choose(m.scheme, &req.band, &req.operator, &c.present);
    // Where no operator can run, the forecast still has its own reflectivity:
    // that and what follows from it are written, and each field that needs
    // the operator is left out with the reason.  An operator asked for by name
    // is run or refused.
    let v = match scatter::volume(m, c, &choice, &req.band) {
        Err(e) if e.is_refusal() && req.operator == "auto" && own_reflectivity(c, req).is_some() => scatter::none(c, m.scheme, e.message()),
        made => made?,
    };
    let (dbz, source) = reflectivity(c, &v, req);
    let (cells, nz) = (c.cells(), c.nz);
    let sets = levels::sets(&req.levels, nz);
    let mut omitted: Vec<(String, String)> = Vec::new();
    let hail3 = v.hail.as_deref().ok();
    let typed = scatter::species(c, m.scheme);
    let types = (typed.is_ok() && req.wants("hydrometeor_type")).then(|| ptype::aloft(c, hail3));

    // Volumes.
    let wanted: Vec<&'static Row> = catalog::ROWS.iter().filter(|r| r.shape == Shape::Volume && req.wants(r.id)).collect();
    let mut volumes: Vec<(&'static Row, Vec<Vec<Vec<f32>>>)> = wanted.iter().map(|r| (*r, sets.iter().map(|_| Vec::new()).collect())).collect();
    if let Err(why) = &v.hail {
        for id in ["hail_diameter", "hail_diameter_column"] {
            if req.wants(id) {
                omitted.push((id.into(), why.clone()));
            }
        }
        volumes.retain(|(r, _)| r.id != "hail_diameter");
    }
    for (ids, missing) in [(&["zdr", "kdp", "rhohv"][..], v.refused.as_ref()), (&["hydrometeor_type"][..], typed.as_ref().err())] {
        let Some(why) = missing else { continue };
        omitted.extend(ids.iter().filter(|id| req.wants(id)).map(|id| ((*id).to_owned(), why.clone())));
        volumes.retain(|(r, _)| !ids.contains(&r.id));
    }
    for (s, set) in sets.iter().enumerate() {
        for index in 0..set.values.len() {
            let places = levels::places(c, set, index);
            let z = levels::reflectivity(&dbz, &places);
            let mut polar: Option<[Vec<f32>; 3]> = None;
            for (row, out) in &mut volumes {
                let plane = match row.id {
                    "reflectivity" => z.clone(),
                    "zdr" | "kdp" | "rhohv" => {
                        let p = polar.get_or_insert_with(|| levels::polarimetric(&v.moments, &places, &z, req.min_dbz as f32));
                        std::mem::take(&mut p[["zdr", "kdp", "rhohv"].iter().position(|n| *n == row.id).expect("polarimetric row")])
                    }
                    "hail_diameter" => levels::nearest(hail3.expect("kept only with hail"), &places),
                    "hydrometeor_type" => levels::nearest(types.as_deref().expect("wanted"), &places),
                    other => return Err(fail(format!("volume row {other} has no source"))),
                };
                out[s].push(plane);
            }
        }
    }

    // Planes.
    let mut planes: Vec<(&'static Row, Vec<f32>)> = Vec::new();
    let mut put = |id: &'static str, values: Vec<f32>| {
        if req.wants(id) {
            planes.push((catalog::row_of(id), values));
        }
    };
    let column_max = |values: &[f32]| -> Vec<f32> {
        (0..cells).into_par_iter().map(|i| (0..nz).map(|k| values[k * cells + i]).fold(f32::NAN, f32::max)).collect()
    };
    put("composite_reflectivity", column_max(&dbz).into_iter().map(|z| if z.is_nan() { z } else { z.max(levels::NO_ECHO_DBZ) }).collect());
    if let Some(h) = hail3 {
        put("hail_diameter_column", column_max(h));
    }
    let witt: Vec<hail::Witt> = (0..cells)
        .into_par_iter()
        .map(|i| {
            if !c.temperature[i].is_finite() {
                return hail::Witt { shi: f32::NAN, posh: f32::NAN, mesh_mm: f32::NAN };
            }
            let temperature = |k: usize| c.temperature[k * cells + i];
            let height = |k: usize| c.above_ground(k, i);
            // A column that is never above freezing melts nothing: its 0 C
            // height is the ground.
            let h0 = hail::isotherm_height(&temperature, &height, nz, 273.15).map_or(0.0, |h| h.1);
            let hm20 = hail::isotherm_height(&temperature, &height, nz, 253.15).map_or(h0, |h| h.1);
            hail::witt(&|k| dbz[k * cells + i], &height, nz, h0, hm20)
        })
        .collect();
    put("mesh", witt.iter().map(|w| w.mesh_mm).collect());
    put("shi", witt.iter().map(|w| w.shi).collect());
    put("posh", witt.iter().map(|w| w.posh).collect());
    let kinds = ["precipitation_type", "categorical_rain", "categorical_freezing_rain", "categorical_ice_pellets", "categorical_snow"];
    if kinds.iter().any(|k| req.wants(k)) {
        match typed.map_err(refuse).and_then(|()| ptype::ground(c, hail3.map(|h| &h[..cells]))) {
            Ok(g) => {
                put(kinds[0], g.code);
                for (id, flag) in kinds[1..].iter().zip(g.flags) {
                    put(id, flag);
                }
            }
            Err(e) if e.is_refusal() => omitted.extend(kinds.iter().filter(|k| req.wants(k)).map(|k| ((*k).to_owned(), e.message().to_owned()))),
            Err(e) => return Err(e),
        }
    }
    for (id, carrier, scale) in [("hailcast_diameter", "HAILCAST_DIAM_MAX", 1.0e-3f32), ("hail_psd_ground", "HAIL_MAXK1", 1.0), ("hail_psd_column", "HAIL_MAX2D", 1.0)] {
        if !req.wants(id) {
            continue;
        }
        if carrier != "HAILCAST_DIAM_MAX" && c.plane(carrier).is_some() {
            // WRF's diagnostic package allocates both planes for every
            // scheme and leaves them 0 where it has no distribution to read.
            // THE BREAKAGE THIS PREVENTS (2026-12-15): a P3 storm with 25 mm
            // stones in its own distribution exported "no hail" in both.
            let values = c.plane(carrier).expect("checked");
            let zero = values.par_iter().all(|v| !(*v > 0.0));
            let stones = hail3.is_some_and(|h| h.par_iter().any(|d| *d >= hail::HAIL_MIN_DIAMETER_M));
            if !hail::PSD_SCHEMES.contains(&m.scheme) || (zero && stones) {
                omitted.push((id.into(), unfilled(carrier, m.scheme, &v.microphysics)));
                continue;
            }
        }
        match (c.plane(carrier), &window) {
            (None, _) if carrier == "HAILCAST_DIAM_MAX" => {
                omitted.push((id.into(), format!("the history carries no {carrier}; a woof run writes it with hailcast_opt = 1 (automatic at 4 km spacing or finer)")))
            }
            (None, _) if hail::PSD_SCHEMES.contains(&m.scheme) => omitted.push((id.into(), format!("the history carries no {carrier}"))),
            (None, _) => omitted.push((id.into(), unfilled(carrier, m.scheme, &v.microphysics))),
            (_, Err(why)) => omitted.push((id.into(), why.clone())),
            (Some(values), Ok(_)) => put(id, values.iter().map(|x| x * scale).collect()),
        }
    }
    planes.sort_by_key(|(r, _)| catalog::ROWS.iter().position(|q| q.id == r.id));
    // A field missing in every cell of every level says nothing; it is named,
    // not written.
    let empty = |p: &[f32]| p.par_iter().all(|x| !x.is_finite());
    planes.retain(|(r, p)| {
        let keep = !empty(p);
        if !keep {
            omitted.push((r.id.into(), "missing in every cell of this frame".into()));
        }
        keep
    });
    if !req.fields.is_empty() {
        // Named fields are asked for, not hoped for.
        let refused: Vec<String> = omitted.iter().filter(|(id, _)| req.fields.iter().any(|f| f == id)).map(|(id, why)| format!("{id}: {why}")).collect();
        if !refused.is_empty() {
            return Err(refuse(refused.join("; ")));
        }
    }
    let operator = json!({
        "name": v.operator, "band": req.band, "wavelength_mm": v.wavelength_mm, "description": v.description,
        "microphysics": m.scheme, "microphysics_name": v.microphysics, "reflectivity": source,
        "max_distribution_mass_error": v.mass_error, "max_light_ice_mass_fraction": v.light_mass_fraction,
    });
    Ok(Computed { sets, volumes, planes, omitted, operator })
}

fn unfilled(carrier: &str, scheme: i32, name: &str) -> String {
    format!("the forecast's size-distribution hail diagnostic ({carrier}) does not cover microphysics {scheme} ({name}); where the history carries it, its zeros do not mean no hail")
}

/// The previous history time of each frame's domain, from every input found:
/// the window of the since-the-last-frame maxima.
fn previous(candidates: &[Candidate], domain: &str, valid: i64) -> Option<i64> {
    candidates.iter().filter_map(|c| c.hint.as_ref()).filter(|(d, t)| d == domain && *t < valid).map(|(_, t)| *t).max()
}

fn window(m: &Meta, before: Option<i64>) -> Result<std::result::Result<Window, String>> {
    if m.valid == m.start {
        return Ok(Err("the initial frame has a zero-length window".into()));
    }
    let Some(before) = before.filter(|t| *t >= m.start) else {
        return Ok(Err("the previous history frame is not among the inputs, so the window of this maximum is unknown; pass the whole run folder".into()));
    };
    let (offset, length) = (before - m.start, m.valid - before);
    let (unit, per) = if offset % 3600 == 0 && length % 3600 == 0 { (1, 3600) } else if offset % 60 == 0 && length % 60 == 0 { (0, 60) } else { (13, 1) };
    let fit = |v: i64| u32::try_from(v / per).map_err(|_| refuse("a window does not fit GRIB2's forecast-time octets"));
    Ok(Ok(Window { unit, offset: fit(offset)?, length: fit(length)? }))
}

struct Written {
    record: Value,
    meta: Meta,
    sets: Vec<Set>,
    bytes: u64,
}

fn sha256(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1 << 22];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn frame(path: &Path, source: &str, identity: &str, m: Meta, before: Option<i64>, req: &Request) -> Result<Written> {
    let t0 = Instant::now();
    let axes = netcdf::axes(&m)?;
    let grid = rw_grib2export::grid::definition(&m.projection, m.nx, m.ny, &m.lat, &m.lon)?;
    let clock = Clock { reference: utc(m.start)?, valid: utc(m.valid)?, lead: rw_grib2export::export::lead(m.valid - m.start)? };
    let window = window(&m, before)?;
    let c = history::columns(path, &m)?;
    let read = t0.elapsed().as_secs_f64();
    let t = Instant::now();
    let out = compute(&m, &c, req, window.clone())?;
    let computed = t.elapsed().as_secs_f64();
    let window = window.ok();
    let name = format!("{}_{}_{}", localization::stem(&req.model_name), m.domain, stamp(m.valid));
    let mut files = Vec::new();
    let mut bytes = 0u64;
    let t = Instant::now();
    let mut messages = 0usize;
    let mut blank: Vec<Value> = Vec::new();
    let windowed = |r: &Row| if r.window_maximum { window } else { None };
    if req.formats.iter().any(|f| f == "grib2") {
        let mut planes: Vec<Plane> = Vec::new();
        for (row, sets) in &out.volumes {
            for (set, levels) in out.sets.iter().zip(sets) {
                let mut none = Vec::new();
                for (value, values) in set.values.iter().zip(levels) {
                    // A message whose every point is missing is not written.
                    // THE BREAKAGE THIS PREVENTS (2026-12-15): Unidata's
                    // netCDF-Java, the decoder family AWIPS II uses, gives
                    // such a message back as a field of zeros, so a level
                    // with no echo drew 0 dB and a correlation of 0.
                    if values.par_iter().any(|v| v.is_finite()) {
                        planes.push(Plane { row, surface: (set.kind.surface(), *value), values, window: None });
                    } else {
                        none.push(*value);
                    }
                }
                if !none.is_empty() {
                    blank.push(json!({"id": row.id, "levels": set.kind.dimension(), "values": none}));
                }
            }
        }
        for (row, values) in &out.planes {
            let Shape::Plane(surface) = row.shape else { continue };
            planes.push(Plane { row, surface: (surface.code(), 0.0), values, window: windowed(row) });
        }
        messages = planes.len();
        let encoded = grib::encode(&planes, &grid, clock)?;
        let dest = req.out.join(format!("{name}.grib2"));
        let part = dest.with_extension("grib2.part");
        {
            use std::io::Write;
            let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&part)?);
            for m in &encoded {
                f.write_all(m)?;
            }
            f.flush()?;
        }
        std::fs::rename(&part, &dest)?;
        files.push(("grib2", dest));
    }
    if req.formats.iter().any(|f| f == "netcdf") {
        let mut variables: Vec<netcdf::Variable> = Vec::new();
        for (row, sets) in &out.volumes {
            for (set, levels) in out.sets.iter().zip(sets) {
                variables.push(netcdf::Variable { row, set: Some(set), planes: levels.iter().map(Vec::as_slice).collect() });
            }
        }
        for (row, values) in &out.planes {
            variables.push(netcdf::Variable { row, set: None, planes: vec![values] });
        }
        let native = out.sets.iter().any(|s| s.kind == Kind::Native);
        let shown = |k: &str| out.operator[k].as_str().unwrap_or_default().to_owned();
        let f = netcdf::Frame {
            meta: &m,
            axes: &axes,
            sets: &out.sets,
            variables,
            native_height: native.then_some(c.height.as_slice()),
            terrain: &c.terrain,
            window_start: out.planes.iter().any(|(r, _)| r.window_maximum).then_some(before).flatten(),
            globals: vec![
                ("title", format!("{} simulated radar fields, {} valid {}Z", req.model_name, m.domain, times::iso(m.valid))),
                ("source", format!("{} forecast{}", req.model_name, m.title.as_deref().map(|t| format!(" ({t})")).unwrap_or_default())),
                ("history", format!("written by gpuwm export-awips (rw-awips {}) from {source}", env!("CARGO_PKG_VERSION"))),
                ("reference_time", times::iso(m.start)),
                ("simulated", "true: computed from a forecast, not observed by a radar".into()),
                ("radar_band", format!("{} ({} mm)", req.band, out.operator["wavelength_mm"].as_f64().map_or(0.0, |w| (w * 1000.0).round() / 1000.0))),
                ("scattering_operator", shown("description")),
                ("reflectivity_source", shown("reflectivity")),
                ("polarimetric_threshold", format!("differential reflectivity, specific differential phase and correlation coefficient are missing where reflectivity is below {} dBZ", req.min_dbz)),
                ("references", "doi:10.1175/2007MWR2083.1, doi:10.1175/2010JAMC2363.1, doi:10.5194/amt-11-3883-2018 (scattering); Witt et al. 1998, Wea. Forecasting 13, 286-303 (hail index)".into()),
            ],
        };
        let dest = req.out.join(format!("{name}.nc"));
        netcdf::write(&dest, &f)?;
        files.push(("netcdf", dest));
    }
    let written = t.elapsed().as_secs_f64();
    let mut listed = Vec::new();
    for (format, path) in &files {
        let size = std::fs::metadata(path)?.len();
        bytes += size;
        listed.push(json!({"format": format, "path": path.file_name().map(|n| n.to_string_lossy()), "bytes": size, "sha256": sha256(path)?}));
    }
    let fields: Vec<Value> = out
        .volumes
        .iter()
        .map(|(r, _)| *r)
        .chain(out.planes.iter().map(|(r, _)| *r))
        .map(|r| {
            json!({
                "id": r.id, "grib2": r.code(), "table": if r.local() { "WOOF local table 1 (centre 255)" } else { "WMO code table 4.2" },
                "units": r.units, "awips": r.awips, "packing_step": 2.0 * r.half_step(), "method": r.method,
                "levels": match r.shape { Shape::Volume => "volume", Shape::Plane(s) => if s.code() == 1 { "surface" } else { "column" } },
            })
        })
        .collect();
    let record = json!({
        "domain": m.domain, "valid_time": times::iso(m.valid), "reference_time": times::iso(m.start), "source": source,
        "source_identity": identity,
        "grid": {"name": localization::grid_name(&req.model_name, &m), "nx": m.nx, "ny": m.ny, "nz": m.nz, "dx_m": m.projection.dx, "dy_m": m.projection.dy, "map_proj": m.projection.map_proj, "earth_radius_m": rw_grib2export::grid::WRF_EARTH_RADIUS_M},
        "operator": out.operator,
        "levels": out.sets.iter().map(|s| json!({"kind": s.kind.dimension(), "grib2_surface": s.kind.surface(), "values": s.values})).collect::<Vec<_>>(),
        "fields": fields,
        "omitted": out.omitted.iter().map(|(id, why)| json!({"id": id, "reason": why})).collect::<Vec<_>>(),
        "messages": messages, "grib2_levels_without_values": blank, "files": listed,
        "seconds": {"read": read, "compute": computed, "write": written, "total": t0.elapsed().as_secs_f64()},
        "threads": rayon::current_num_threads(),
    });
    Ok(Written { record, meta: m, sets: out.sets, bytes })
}

const MANIFEST: &str = "manifest.json";

/// A history file as this export saw it.  A rerun that rewrites the file
/// changes it, and its frame is written again.
fn identity(path: &Path) -> Result<String> {
    let m = std::fs::metadata(path)?;
    let modified = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis());
    Ok(format!("{} bytes, modified {modified}", m.len()))
}

/// The frames an earlier call with the same options left in this folder.
fn earlier(req: &Request) -> Result<Vec<Value>> {
    let Ok(bytes) = std::fs::read(req.out.join(MANIFEST)) else { return Ok(Vec::new()) };
    let old: Value = serde_json::from_slice(&bytes).map_err(|e| refuse(format!("{} cannot be read ({e}), so --append cannot tell which frames it holds", req.out.join(MANIFEST).display())))?;
    if old["schema"] != MANIFEST_SCHEMA || old["content"] != req.content() {
        return Err(refuse(format!(
            "{} holds an export made with other options; one manifest cannot describe both, so give this one its own folder",
            req.out.display()
        )));
    }
    Ok(old["frames"].as_array().cloned().unwrap_or_default())
}

fn write_manifest(req: &Request, frames: &[Value], localized: &[PathBuf]) -> Result<()> {
    let manifest = json!({
        "schema": MANIFEST_SCHEMA, "experimental": true, "simulated": true, "model_name": req.model_name, "content": req.content(),
        "centre": catalog::CENTRE, "subcentre": catalog::SUBCENTRE, "generating_process": catalog::PROCESS,
        "master_tables": catalog::MASTER_TABLES, "local_tables": catalog::LOCAL_TABLES,
        "localization": localized.iter().filter_map(|p| p.strip_prefix(&req.out).ok()).map(|p| p.to_string_lossy().replace('\\', "/")).collect::<Vec<_>>(),
        "frames": frames,
    });
    let part = req.out.join(".manifest.json.part");
    std::fs::write(&part, serde_json::to_vec_pretty(&manifest).map_err(|e| fail(e.to_string()))?)?;
    std::fs::rename(&part, req.out.join(MANIFEST))?;
    Ok(())
}

/// Carry out one request; `emit` receives progress as JSON lines.
pub fn run(req: &Request, emit: &mut dyn FnMut(Value)) -> Result<Value> {
    req.validate()?;
    if let Some(n) = req.threads {
        // The first use of the global pool fixes its size; a caller that
        // already used it keeps its own.
        let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
    }
    let t0 = Instant::now();
    let candidates = inputs::discover(&req.inputs)?;
    let wanted: Vec<i64> = req.times.iter().map(|t| times::parse_named(t, "time")).collect::<Result<_>>()?;
    let start = req.start.as_deref().map(|t| times::parse_named(t, "start")).transpose()?;
    let end = req.end.as_deref().map(|t| times::parse_named(t, "end")).transpose()?;
    let chosen = |domain: &str, t: i64| {
        (req.domains.is_empty() || req.domains.iter().any(|d| d == domain))
            && (wanted.is_empty() || wanted.contains(&t))
            && start.is_none_or(|s| t >= s)
            && end.is_none_or(|e| t <= e)
    };
    std::fs::create_dir_all(&req.out).map_err(|e| fail(format!("create {}: {e}", req.out.display())))?;
    let scratch = req.out.join(".scratch");
    let mut frames = if req.append { earlier(req)? } else { Vec::new() };
    let mut grids: BTreeMap<String, Meta> = BTreeMap::new();
    let mut localized: Vec<PathBuf> = Vec::new();
    let (mut bytes, mut made, mut held) = (0u64, 0usize, 0usize);
    let same = |f: &Value, domain: &str, valid: &str| f["domain"] == domain && f["valid_time"] == valid;
    for candidate in &candidates {
        if candidate.hint.as_ref().is_some_and(|(d, t)| !chosen(d, *t)) {
            continue;
        }
        let seen = match &candidate.source {
            inputs::Source::File(p) | inputs::Source::Gz(p) => identity(p)?,
            inputs::Source::Zip { archive, .. } => identity(archive.path())?,
        };
        if let Some((d, t)) = &candidate.hint {
            let old = frames.iter().find(|f| same(f, d, &times::iso(*t)));
            let whole = |f: &Value| f["files"].as_array().is_some_and(|l| l.iter().all(|x| req.out.join(x["path"].as_str().unwrap_or("?")).is_file()));
            if old.is_some_and(|f| f["source_identity"] == seen.as_str() && whole(f)) {
                held += 1;
                continue;
            }
        }
        let on_disk = inputs::materialize(candidate, &scratch)?;
        let meta = history::meta(&on_disk.path, candidate.hint.as_ref(), req.microphysics)?;
        if !chosen(&meta.domain, meta.valid) {
            continue;
        }
        let before = previous(&candidates, &meta.domain, meta.valid);
        let w = frame(&on_disk.path, &candidate.name, &seen, meta, before, req)?;
        emit(json!({"event": "frame", "domain": w.record["domain"], "valid": w.record["valid_time"], "seconds": w.record["seconds"]["total"],
            "operator": w.record["operator"]["name"], "messages": w.record["messages"], "files": w.record["files"], "omitted": w.record["omitted"]}));
        bytes += w.bytes;
        frames.retain(|f| !same(f, &w.meta.domain, &times::iso(w.meta.valid)));
        frames.push(w.record);
        frames.sort_by_key(|f| (f["valid_time"].as_str().unwrap_or_default().to_owned(), f["domain"].as_str().unwrap_or_default().to_owned()));
        grids.entry(localization::grid_name(&req.model_name, &w.meta)).or_insert(w.meta);
        made += 1;
        if req.localization {
            let metas: Vec<Meta> = grids.values().cloned().collect();
            let mut kept: Vec<String> = frames.iter().filter_map(|f| f["grid"]["name"].as_str().map(str::to_owned)).collect();
            kept.sort();
            kept.dedup();
            localized = localization::write(&req.out, &req.model_name, &metas, &w.sets, &kept)?;
        }
        // After every frame: a call that stops part-way leaves a manifest
        // that names what it did write.
        write_manifest(req, &frames, &localized)?;
    }
    let _ = std::fs::remove_dir(&scratch);
    if made + held == 0 {
        return Err(refuse("no frame matched the request's inputs, domains and times, so nothing was exported"));
    }
    let done = json!({"event": "done", "frames": made, "already_written": held, "bytes": bytes, "seconds": t0.elapsed().as_secs_f64(), "out": req.out.display().to_string()});
    emit(done.clone());
    Ok(done)
}

/// `--awips-list`: the catalog as JSON, for the command's `--list`.
pub fn list() -> Value {
    json!({
        "experimental": true, "centre": catalog::CENTRE, "generating_process": catalog::PROCESS,
        "bands": ["S", "C", "X"], "operators": ["auto", "finite-particle", "bulk"], "formats": ["grib2", "netcdf"],
        "mrms_heights_m": crate::request::MRMS_HEIGHTS_M.to_vec(),
        "fields": catalog::ROWS.iter().map(|r| json!({
            "id": r.id, "grib2": r.code(), "table": if r.local() { "WOOF local" } else { "WMO 4.2" }, "units": r.units, "awips": r.awips,
            "shape": match r.shape { Shape::Volume => "volume", Shape::Plane(_) => "plane" }, "name": r.name, "method": r.method,
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(h: i64) -> Meta {
        Meta {
            domain: "d01".into(), valid: h * 1800, start: 0, projection: Default::default(), nx: 1, ny: 1, nz: 1,
            lat: vec![], lon: vec![], scheme: 50, title: None,
        }
    }

    /// A maximum's window is the gap to the previous frame, never a guess.
    #[test]
    fn a_window_needs_the_previous_frame() {
        let w = window(&at(3), Some(3600)).unwrap().unwrap();
        assert_eq!((w.unit, w.offset, w.length), (0, 60, 30));
        let w = window(&at(4), Some(0)).unwrap().unwrap();
        assert_eq!((w.unit, w.offset, w.length), (1, 0, 2));
        assert!(window(&at(3), None).unwrap().unwrap_err().contains("whole run folder"));
        assert!(window(&at(0), None).unwrap().unwrap_err().contains("zero-length"));
    }
}
