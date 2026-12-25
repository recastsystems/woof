//! rw_href: HREF-style ensemble products (NCEP HREF v3 product set) from a
//! set of convection-allowing members, on the card, written as NOAA-shaped
//! href.tCCz.<domain>.<type>.fFF.grib2 files with wgrib2-style .idx files.
//!
//!   rw_href --work DIR --cycle YYYYMMDDHH --hours 1-48 --out DIR
//!           [--table href_conus_v3.tsv] [--slots a,b,..] [--device 0]
//!           [--grid 227|212] [--layout href|sref] [--step H] [--bucket-h B]
//!
//! --layout sref writes NCEP SREF's ensprod shape instead: whole-run files
//! sref.YYYYMMDD/CC/ensprod/sref.tCCz.pgrb<grid>.<type>_3hrly.grib2 (every
//! --step hour appended in order, one .idx), on the --grid product grid, from
//! members whose precipitation buckets are --bucket-h hours long.
//!
//! `gpuwm href` drives it: the tables are gpuwm/data/ncep_suite/ and the
//! members are frames written by gpuwm/ncep_suite/href_members.py under
//! DIR/members/<slot>/.  Every member's provenance is in the run receipt.

mod gpu;
mod grid;
mod lpmm;
mod members;
mod pmm;
mod table;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use chrono::{Duration, NaiveDateTime};
use rayon::prelude::*;
use wx_core::grib2::{EnsembleProduct, Grib2Writer, GridDefinition, MessageBuilder, PackingMethod, ProductDefinition, StatisticalInterval};

use crate::gpu::Gpu;
use crate::table::Row;

const DEFAULT_SLOTS: &str = "namnest,namnest_lag6,hrrr,hrrr_lag6,arw,arw_lag12,arw2,arw2_lag12,fv3,fv3_lag12";
const WINDOWS: [u32; 4] = [3, 6, 12, 24];
/// Accumulated member fields kept as buckets and summed into windows.
const BUCKETS: [&str; 3] = ["apcp", "weasd", "snol"];

struct Args {
    work: PathBuf,
    out: PathBuf,
    table: PathBuf,
    cycle: NaiveDateTime,
    hours: (u32, u32),
    slots: Vec<String>,
    device: usize,
    domain: String,
    grid_name: String,
    grid: grid::Lambert,
    sref: bool,
    step: u32,
    bucket_h: u32,
}

fn args() -> Result<Args, String> {
    let mut a: HashMap<String, String> = HashMap::new();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let k = k.trim_start_matches("--").to_string();
        let v = it.next().ok_or(format!("--{k} needs a value"))?;
        a.insert(k, v);
    }
    let get = |k: &str| a.get(k).cloned().ok_or(format!("--{k} is required"));
    let cyc = get("cycle")?;
    let cycle = NaiveDateTime::parse_from_str(&format!("{cyc}0000"), "%Y%m%d%H%M%S").map_err(|e| format!("--cycle {cyc}: {e}"))?;
    let hrs = a.get("hours").cloned().unwrap_or("1-48".into());
    let (h0, h1) = hrs.split_once('-').unwrap_or((&hrs, &hrs));
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf())).unwrap_or_default();
    let table = a.get("table").map(PathBuf::from).unwrap_or_else(|| exe_dir.join("href_conus_v3.tsv"));
    Ok(Args {
        work: PathBuf::from(get("work")?),
        out: PathBuf::from(get("out")?),
        table,
        cycle,
        hours: (h0.parse().map_err(|e| format!("--hours: {e}"))?, h1.parse().map_err(|e| format!("--hours: {e}"))?),
        slots: a.get("slots").cloned().unwrap_or(DEFAULT_SLOTS.into()).split(',').map(|s| s.to_string()).collect(),
        device: a.get("device").map(|d| d.parse().unwrap_or(0)).unwrap_or(0),
        domain: a.get("domain").cloned().unwrap_or("conus".into()),
        grid_name: a.get("grid").cloned().unwrap_or("227".into()),
        grid: {
            let g = a.get("grid").cloned().unwrap_or("227".into());
            grid::by_name(&g).ok_or(format!("--grid {g}: product grids are 227 and 212"))?
        },
        sref: match a.get("layout").map(|s| s.as_str()).unwrap_or("href") {
            "href" => false,
            "sref" => true,
            l => return Err(format!("--layout {l}: href or sref")),
        },
        step: a.get("step").map(|s| s.parse::<u32>().map_err(|e| format!("--step: {e}"))).transpose()?.unwrap_or(1).max(1),
        bucket_h: a.get("bucket-h").map(|s| s.parse::<u32>().map_err(|e| format!("--bucket-h: {e}"))).transpose()?.unwrap_or(1).max(1),
    })
}

fn op_code(op: &str) -> Result<i32, String> {
    Ok(match op {
        "ge" => 0,
        "le" => 1,
        "eq" => 2,
        "range" => 3,
        _ => return Err(format!("unknown operator {op}")),
    })
}

fn griddef(g: &grid::Lambert) -> GridDefinition {
    GridDefinition {
        template: 30,
        nx: g.nx as u32,
        ny: g.ny as u32,
        lat1: g.lat1,
        lon1: g.lon1,
        dx: g.dx,
        dy: g.dy,
        latin1: g.latin1,
        latin2: g.latin2,
        lov: g.lov,
        lad: g.latin1,
        scan_mode: 0x40,
        ..GridDefinition::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn encode(row: &Row, vals: &[f32], cover: &[bool], cycle: NaiveDateTime, fh: u32, m: usize, g: &grid::Lambert, sref: bool) -> Result<Vec<u8>, String> {
    let n = vals.len();
    let mut bitmap = vec![false; n];
    let mut v = vec![0f64; n];
    for p in 0..n {
        if cover[p] && vals[p].is_finite() {
            bitmap[p] = true;
            v[p] = vals[p] as f64;
        }
    }
    let ft = if row.win > 0 { fh - row.win } else { fh };
    let lvl = |(_, s, val): (u8, u8, i64)| val as f64 / 10f64.powi(s as i32);
    let prod = ProductDefinition {
        template: row.pdt,
        parameter_category: row.cat,
        parameter_number: row.num,
        generating_process: row.tgp,
        forecast_time: ft,
        time_range_unit: 1,
        level_type: row.s1.0,
        level_value: lvl(row.s1),
    };
    let ens = match row.pdt {
        2 | 12 => EnsembleProduct::Derived { derived_code: row.dcode, members: m as u8 },
        5 | 9 => EnsembleProduct::Probability { number: 0, total: m as u8, prob_type: row.ptype, lower: row.lower, upper: row.upper },
        t => return Err(format!("row {} {}: template 4.{t} is not an ensemble template", row.file, row.seq)),
    };
    // NCEP writes the EAS records (wgrib2 from a template) with no bitmap,
    // 0 outside the members' area, resolution flags 0x30 and no southern pole.
    let eas = row.file == "eas";
    let mut mb = MessageBuilder::new(row.disc, v)
        .center(7, 0)
        .reference_time(cycle)
        .grid(griddef(g))
        .product(prod)
        .earth_shape(6)
        // NCEP SREF 212 files: resolution flags 0x08, southern pole (0, 0)
        .resolution_flags(if sref { 0x08 } else if eas { 0x30 } else { 0x38 });
    if sref {
        mb = mb.southern_pole(0.0, 0.0);
    } else if !eas {
        mb = mb.southern_pole(-90.0, 0.0);
    }
    let mut mb = mb
        .generating_process_identifier(254)
        .master_table_version(2)
        .local_table_version(1)
        .second_surface(row.s2.0, lvl(row.s2))
        .surface_scale_factors(Some(row.s1.1), Some(row.s2.1))
        .ensemble(ens)
        .packing(PackingMethod::ComplexSpatialScaled { decimal_scale: row.d, binary_scale: row.e, order: 2 });
    if !eas {
        mb = mb.bitmap(bitmap);
    }
    if row.win > 0 {
        mb = mb
            .statistical_interval(StatisticalInterval {
                end_time: cycle + Duration::hours(fh as i64),
                statistical_process: 1,
                time_unit: 1,
                length: row.win,
            })
            .interval_increment(1, 0);
    }
    Grib2Writer::new().add_message(mb).to_bytes()
}

fn run() -> Result<(), String> {
    let a = args()?;
    let rows = table::load(&std::fs::read_to_string(&a.table).map_err(|e| format!("{}: {e}", a.table.display()))?)?;
    let slots = members::discover(&a.work, &a.slots)?;
    if slots.is_empty() {
        return Err(format!("no member slots under {}", a.work.join("members").display()));
    }
    let gpu = Gpu::open(a.device)?;
    eprintln!("rw_href: {} rows, {} member slots, {}", rows.len(), slots.len(), gpu.label);
    let mut want: HashSet<String> = HashSet::new();
    for r in &rows {
        if BUCKETS.contains(&r.input.as_str()) {
            want.insert(format!("{}_{}h", r.input, a.bucket_h));
            // members that carry the run total instead of buckets (ArWen export): buckets are differences
            want.insert(format!("{}_run", r.input));
        } else {
            want.insert(r.input.clone());
        }
    }
    let mut rg = members::Regridder::new(a.grid);
    let (nx, ny) = (a.grid.nx, a.grid.ny);
    let n = nx * ny;
    let cyc_s = a.cycle.format("%Y%m%d%H").to_string();
    let hh = a.cycle.format("%H").to_string();
    let outdir = if a.sref {
        a.out.join(format!("sref.{}", a.cycle.format("%Y%m%d"))).join(&hh).join("ensprod")
    } else {
        a.out.join(format!("href.{}", a.cycle.format("%Y%m%d"))).join("ensprod")
    };
    // SREF layout: whole-run files, every hour appended (file -> (records so far, bytes so far))
    let mut runfiles: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    std::fs::create_dir_all(&outdir).map_err(|e| e.to_string())?;
    // hourly buckets per (slot, field) by valid hour, for the windows
    let mut ring: HashMap<(usize, &'static str), BTreeMap<u32, Vec<f32>>> = HashMap::new();
    // run totals of the previous frame per (slot, field), for members that carry run totals
    let mut prev_run: HashMap<(usize, &'static str), (u32, Vec<f32>)> = HashMap::new();
    // The run receipt (device, timings, member provenance) stays beside the
    // product tree, never inside the delivered ensprod/ directory.
    let rdir = a.out.join("receipts");
    std::fs::create_dir_all(&rdir).map_err(|e| e.to_string())?;
    let rname = if a.sref { format!("sref.{cyc_s}.pgrb{}.receipt.jsonl", a.grid_name) } else { format!("href.{cyc_s}.{}.receipt.jsonl", a.domain) };
    let mut receipt = std::fs::File::create(rdir.join(rname)).map_err(|e| e.to_string())?;
    let members_json: Vec<serde_json::Value> = slots
        .iter()
        .map(|s| serde_json::json!({"slot": s.slot, "source": s.source, "cycle": s.cycle, "lag_h": s.lag, "label": s.label}))
        .collect();
    writeln!(receipt, "{}", serde_json::json!({"kind": "run", "cycle": cyc_s, "domain": a.domain, "device": gpu.label, "members": members_json, "table": a.table.display().to_string(), "rows": rows.len(), "grid": a.grid_name, "layout": if a.sref { "sref" } else { "href" }, "step_h": a.step, "bucket_h": a.bucket_h})).ok();
    let bh = a.bucket_h;
    for fh in (a.hours.0..=a.hours.1).step_by(a.step as usize) {
        let t_hour = Instant::now();
        // 1. members
        let mut mf: Vec<Option<HashMap<String, Vec<f32>>>> = Vec::new();
        let (mut dec_s, mut gpu_s) = (0.0, 0.0);
        let mut present = Vec::new();
        for s in &slots {
            match members::load(&gpu, &mut rg, s, fh, &want)? {
                Some(l) => {
                    dec_s += l.decode_s;
                    gpu_s += l.gpu_s;
                    present.push(serde_json::json!({"slot": s.slot, "member_fh": l.fh}));
                    mf.push(Some(l.fields));
                }
                None => mf.push(None),
            }
        }
        // 2. accumulation windows from each member's hourly buckets
        let t_win = Instant::now();
        for (si, f) in mf.iter_mut().enumerate() {
            let Some(f) = f else { continue };
            for base in BUCKETS {
                let k1 = format!("{base}_{bh}h");
                if !f.contains_key(&k1) {
                    if let Some(tot) = f.get(&format!("{base}_run")).cloned() {
                        // bucket = this frame's run total minus the one bh hours before (the first bucket is the
                        // total itself); a gap in the frames leaves no bucket rather than a wrong one
                        let b: Option<Vec<f32>> = if fh == bh {
                            Some(tot.clone())
                        } else {
                            match prev_run.get(&(si, base)) {
                                Some((h0, p)) if *h0 + bh == fh => Some(tot.par_iter().zip(p.par_iter()).map(|(a, b)| (a - b).max(0.0)).collect()),
                                _ => None,
                            }
                        };
                        prev_run.insert((si, base), (fh, tot));
                        if let Some(b) = b {
                            f.insert(k1.clone(), b);
                        }
                    }
                }
                let Some(b) = f.get(&k1) else { continue };
                let r = ring.entry((si, base)).or_default();
                r.insert(fh, b.clone());
                while r.keys().next().is_some_and(|&h| h + 24 <= fh) {
                    let h = *r.keys().next().unwrap();
                    r.remove(&h);
                }
                for w in WINDOWS {
                    // a window is whole buckets ending at fh
                    if w % bh != 0 || fh < w || (fh + bh - w..=fh).step_by(bh as usize).any(|h| !r.contains_key(&h)) {
                        continue;
                    }
                    let mut s = vec![0f32; n];
                    for h in (fh + bh - w..=fh).step_by(bh as usize) {
                        let src = &r[&h];
                        s.par_iter_mut().zip(src.par_iter()).for_each(|(a, b)| *a += *b);
                    }
                    f.insert(format!("{base}_{w}h"), s);
                }
            }
        }
        let win_s = t_win.elapsed().as_secs_f64();
        let live: Vec<&HashMap<String, Vec<f32>>> = mf.iter().flatten().collect();
        if live.is_empty() {
            writeln!(receipt, "{}", serde_json::json!({"kind": "hour", "fh": fh, "skipped": "no member frames"})).ok();
            continue;
        }
        // coverage: points every present member covers
        let cover: Vec<bool> = (0..n)
            .into_par_iter()
            .map(|p| live.iter().all(|f| f.get("hgt_sfc").is_some_and(|h| h[p].is_finite())))
            .collect();
        // 3. products, grouped by member field
        let t_prod = Instant::now();
        let active: Vec<&Row> = rows.iter().filter(|r| r.active(fh)).collect();
        let mut by_key: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (i, r) in active.iter().enumerate() {
            by_key.entry(r.key()).or_default().push(i);
        }
        let mut results: Vec<Option<(Vec<f32>, usize)>> = vec![None; active.len()];
        let mut cpu_s = 0.0;
        let mut lpm_s = 0.0;
        let mut missing_keys = Vec::new();
        for (key, idx) in &by_key {
            let planes: Vec<&[f32]> = live.iter().filter_map(|f| f.get(key).map(|v| v.as_slice())).collect();
            let m = planes.len();
            if m == 0 {
                missing_keys.push(key.clone());
                continue;
            }
            let st = gpu.stack(&planes, n)?;
            let host_stack: Option<Vec<f32>> = None;
            let mut host_stack = host_stack;
            let mut ms: Option<(Vec<f32>, Vec<f32>)> = None;
            let mut pmm_cache: Option<Vec<f32>> = None;
            for &i in idx {
                let r = active[i];
                let out: Vec<f32> = match r.method.as_str() {
                    "mean" | "sprd" => {
                        if ms.is_none() {
                            let (mu, sd) = gpu.mean_spread(&st, m, n)?;
                            ms = Some((gpu.down(&mu)?, gpu.down(&sd)?));
                        }
                        let (mu, sd) = ms.as_ref().unwrap();
                        if r.method == "mean" { mu.clone() } else { sd.clone() }
                    }
                    "cmean" | "csprd" => {
                        let (mu, sd) = gpu.cond_mean_spread(&st, m, r.t1, n)?;
                        gpu.down(if r.method == "cmean" { &mu } else { &sd })?
                    }
                    "max" => gpu.down(&gpu.ens_max(&st, m, n)?)?,
                    "pmm" | "avrg" | "lpmm" => {
                        if ms.is_none() {
                            let (mu, sd) = gpu.mean_spread(&st, m, n)?;
                            ms = Some((gpu.down(&mu)?, gpu.down(&sd)?));
                        }
                        let mean = &ms.as_ref().unwrap().0;
                        if host_stack.is_none() {
                            let mut h = Vec::with_capacity(m * n);
                            for p in &planes {
                                h.extend_from_slice(p);
                            }
                            host_stack = Some(h);
                        }
                        let hs = host_stack.as_ref().unwrap();
                        let tc = Instant::now();
                        if r.method == "lpmm" {
                            // Localized PM mean written from Clark (2017) and Snook et al.
                            // (2019): 6-point patches (about 30 km), 30 points of halo (about
                            // 150 km), 0 where the mean is under 0.01 kg m-2; then NCEP's 3 x 3
                            // Gaussian smoothing (sigma 1 point) over the stitched patches.
                            let lp = lpmm::local_pm_mean(hs, m, nx, ny, mean, 6, 30, 0.01);
                            let dt = tc.elapsed().as_secs_f64();
                            cpu_s += dt;
                            lpm_s += dt;
                            let d = gpu.up(&lp)?;
                            let d = gpu.gsmooth(&d, nx, ny, 1, 1.0)?;
                            results[i] = Some((gpu.down(&d)?, m));
                            continue;
                        }
                        let precip = r.disc == 0 && r.cat == 1 && r.num == 8;
                        if pmm_cache.is_none() {
                            pmm_cache = Some(pmm::pmm(hs, m, n, mean, r.disc == 0 && r.cat == 16, precip));
                        }
                        cpu_s += tc.elapsed().as_secs_f64();
                        let pm = pmm_cache.as_ref().unwrap();
                        if r.method == "pmm" {
                            pm.clone()
                        } else {
                            pm.par_iter().zip(mean.par_iter()).map(|(a, b)| 0.5 * (a + b)).collect()
                        }
                    }
                    "prob" => {
                        let src = if r.nbr > 0.0 { Some(gpu.nbr_max(&st, m, nx, ny, r.nbr)?) } else { None };
                        let mut p = gpu.prob(src.as_ref().unwrap_or(&st), m, op_code(&r.op)?, r.t1, r.t2, n)?;
                        if r.gnbr > 0 {
                            p = gpu.gsmooth(&p, nx, ny, r.gnbr, r.gsig)?;
                        }
                        gpu.down(&p)?
                    }
                    "eas" => gpu.down(&gpu.eas(&st, m, nx, ny, r.t1, 0.5)?)?,
                    other => return Err(format!("unknown method {other}")),
                };
                results[i] = Some((out, m));
            }
        }
        gpu.sync()?;
        let prod_s = t_prod.elapsed().as_secs_f64();
        // 4. encode (all cores) and write, file by file in NCEP's order
        let t_enc = Instant::now();
        let encoded: Vec<Option<Result<Vec<u8>, String>>> = active
            .par_iter()
            .zip(results.par_iter())
            .map(|(r, res)| res.as_ref().map(|(v, m)| encode(r, v, &cover, a.cycle, fh, *m, &a.grid, a.sref)))
            .collect();
        let enc_s = t_enc.elapsed().as_secs_f64();
        let t_w = Instant::now();
        let mut files: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, r) in active.iter().enumerate() {
            files.entry(r.file.as_str()).or_default().push(i);
        }
        // files are assembled and written concurrently, one per worker
        let file_list: Vec<(&str, Vec<usize>)> = files.into_iter().collect();
        #[allow(clippy::type_complexity)]
        let outs: Vec<Result<Option<(String, usize, usize, Option<(Vec<u8>, String)>)>, String>> = file_list
            .into_par_iter()
            .map(|(file, mut idx)| {
                idx.sort_by_key(|&i| active[i].seq);
                let base = format!("href.t{hh}z.{}.{file}.f{fh:02}.grib2", a.domain);
                let mut bytes: Vec<u8> = Vec::new();
                let mut lines = String::new();
                let mut nrec = 0;
                for i in idx {
                    let Some(enc) = &encoded[i] else { continue };
                    let b = enc.as_ref().map_err(|e| format!("{base} row {}: {e}", active[i].seq))?;
                    let r = active[i];
                    let m = results[i].as_ref().unwrap().1;
                    nrec += 1;
                    let mut extra = r.extra.replace("{m}", &m.to_string());
                    if !extra.is_empty() {
                        extra = format!(":{extra}");
                    }
                    lines.push_str(&format!(
                        "{nrec}:{}:d={cyc_s}:{}:{}:{}{extra}
",
                        bytes.len(),
                        r.name,
                        r.level,
                        table::time_text(fh, r.win, "acc")
                    ));
                    bytes.extend_from_slice(b);
                }
                if nrec == 0 {
                    return Ok(None);
                }
                if a.sref {
                    let nb = bytes.len();
                    return Ok(Some((file.to_string(), nrec, nb, Some((bytes, lines)))));
                }
                let path = outdir.join(&base);
                std::fs::write(&path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
                std::fs::write(outdir.join(format!("{base}.idx")), lines).map_err(|e| e.to_string())?;
                Ok(Some((file.to_string(), nrec, bytes.len(), None)))
            })
            .collect();
        let mut written = serde_json::Map::new();
        for o in outs {
            if let Some((f, nrec, nb, body)) = o? {
                if let Some((bytes, lines)) = body {
                    // renumber this hour's idx lines after the records and bytes already in the run file
                    let base = format!("sref.t{hh}z.pgrb{}.{f}_3hrly.grib2", a.grid_name);
                    let (r0, b0) = runfiles.get(&f).copied().unwrap_or((0, 0));
                    let mut text = String::new();
                    for l in lines.lines() {
                        let mut it = l.splitn(3, ':');
                        let k: usize = it.next().unwrap_or("0").parse().unwrap_or(0);
                        let off: usize = it.next().unwrap_or("0").parse().unwrap_or(0);
                        let rest = it.next().unwrap_or("");
                        text.push_str(&format!("{}:{}:{rest}\n", r0 + k, b0 + off));
                    }
                    let open = |p: PathBuf| -> Result<std::fs::File, String> {
                        let mut o = std::fs::OpenOptions::new();
                        if b0 > 0 { o.append(true); } else { o.write(true).create(true).truncate(true); }
                        o.open(&p).map_err(|e| format!("{}: {e}", p.display()))
                    };
                    open(outdir.join(&base))?.write_all(&bytes).map_err(|e| e.to_string())?;
                    open(outdir.join(format!("{base}.idx")))?.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                    runfiles.insert(f.clone(), (r0 + nrec, b0 + nb));
                }
                written.insert(f, serde_json::json!({"records": nrec, "bytes": nb}));
            }
        }
        let write_s = t_w.elapsed().as_secs_f64();
        let (free, total) = gpu.mem_info();
        writeln!(
            receipt,
            "{}",
            serde_json::json!({
                "kind": "hour", "fh": fh, "members": present, "files": written, "missing_keys": missing_keys,
                "s_decode_cores": dec_s, "s_regrid_derive_gpu": gpu_s, "s_windows_cores": win_s,
                "s_products_gpu": prod_s - cpu_s, "s_pmm_lpm_cores": cpu_s, "s_lpmm_cores": lpm_s, "s_encode_cores": enc_s, "s_write": write_s,
                "s_hour": t_hour.elapsed().as_secs_f64(), "gpu_free_mib": free / 1048576, "gpu_total_mib": total / 1048576
            })
        )
        .ok();
        eprintln!(
            "f{fh:02}: {} members, {} records, {:.1}s (decode {:.1}, gpu {:.1}, products {:.1}, pmm/lpm {:.1} of which lpm {:.2}, encode {:.1})",
            present.len(),
            active.len(),
            t_hour.elapsed().as_secs_f64(),
            dec_s,
            gpu_s,
            prod_s - cpu_s,
            cpu_s,
            lpm_s,
            enc_s
        );
    }
    Ok(())
}

/// `GPUWM_BRIDGE_SOURCE_REV=<40-hex commit>`, embedded so the release cut
/// can prove a staged binary matches the commit being released.
pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str = concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

fn main() {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    if let Err(e) = run() {
        eprintln!("rw_href: {e}");
        std::process::exit(1);
    }
}
