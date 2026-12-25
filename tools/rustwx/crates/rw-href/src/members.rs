//! Member frames: one GRIB2 file of keyed messages per member and valid
//! hour (written by gpuwm/ncep_suite/href_members.py from the members' own files),
//! decoded across all cores, regridded and derived on the card.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::Deserialize;

use crate::gpu::{Buf, Gpu};
use crate::grid::{self, Lambert};

#[derive(Debug, Clone, Deserialize)]
pub struct Slot {
    pub slot: String,
    pub source: String,
    pub cycle: String,
    pub lag: u32,
    pub label: String,
    /// "grid": the member's winds are grid-relative (rotated to the product
    /// grid); "earth": earth-relative.
    pub winds: String,
    /// The sphere of a member whose files say shape 1 (a custom radius grib-core does not read): the source
    /// row names it (WRF's 6,370,000 m for ArWen export files).
    #[serde(default)]
    pub earth_radius_m: Option<f64>,
    #[serde(skip)]
    pub dir: PathBuf,
}

#[derive(Debug, Clone, Deserialize)]
struct KeySpec {
    key: String,
    interp: String,
    #[serde(default)]
    fill: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct Frame {
    fh: u32,
    keys: Vec<KeySpec>,
}

pub fn discover(work: &Path, order: &[String]) -> Result<Vec<Slot>, String> {
    let root = work.join("members");
    let mut slots = Vec::new();
    for name in order {
        let dir = root.join(name);
        let meta = dir.join("slot.json");
        if !meta.exists() {
            continue;
        }
        let text = std::fs::read_to_string(&meta).map_err(|e| format!("{}: {e}", meta.display()))?;
        let mut s: Slot = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", meta.display()))?;
        s.dir = dir;
        slots.push(s);
    }
    Ok(slots)
}

struct DevPlan {
    fi: Buf,
    fj: Buf,
    cs: Buf,
    ss: Buf,
    ct: Buf,
    st: Buf,
}

pub struct Regridder {
    pub dst: Lambert,
    lat: Vec<f64>,
    lon: Vec<f64>,
    plans: HashMap<String, DevPlan>,
}

impl Regridder {
    pub fn new(dst: Lambert) -> Self {
        let (lat, lon) = dst.latlon();
        Self { dst, lat, lon, plans: HashMap::new() }
    }

    fn plan(&mut self, gpu: &Gpu, src: &Lambert) -> Result<&DevPlan, String> {
        let sig = format!("{src:?}");
        if !self.plans.contains_key(&sig) {
            let p = grid::plan(src, &self.dst, &self.lat, &self.lon);
            let d = DevPlan {
                fi: gpu.up(&p.fi)?,
                fj: gpu.up(&p.fj)?,
                cs: gpu.up(&p.cos_src)?,
                ss: gpu.up(&p.sin_src)?,
                ct: gpu.up(&p.cos_dst)?,
                st: gpu.up(&p.sin_dst)?,
            };
            self.plans.insert(sig.clone(), d);
        }
        Ok(&self.plans[&sig])
    }
}

fn lambert_of(g: &grib_core::grib2::GridDefinition, shape1_radius: Option<f64>) -> Result<Lambert, String> {
    if g.template != 30 {
        return Err(format!("member grid template 3.{} is not Lambert (3.30)", g.template));
    }
    // the member's own sphere (code table 3.2); a custom radius (shape 1) is not read by grib-core
    let radius = match g.shape_of_earth {
        6 => grid::EARTH_RADIUS,
        0 => grid::EARTH_RADIUS_SHAPE0,
        1 => shape1_radius.ok_or("member grid earth shape 1 (custom radius): the slot names no earth_radius_m")?,
        s => return Err(format!("member grid earth shape {s} (the regrid reads shapes 0, 1 with a named radius, and 6)")),
    };
    if g.scan_mode & 0x80 != 0 || g.scan_mode & 0x20 != 0 {
        return Err(format!("member scan mode 0x{:02x} is not handled", g.scan_mode));
    }
    let lon1 = if g.lon1 < 0.0 { g.lon1 + 360.0 } else { g.lon1 };
    let lov = if g.lov < 0.0 { g.lov + 360.0 } else { g.lov };
    Ok(Lambert {
        nx: g.nx as usize,
        ny: g.ny as usize,
        lat1: g.lat1,
        lon1,
        lov,
        latin1: g.latin1,
        latin2: g.latin2,
        dx: g.dx,
        dy: g.dy,
        radius,
    })
}

const LLWS_LEVELS: [u32; 17] = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 725, 700, 675, 650, 625, 600];
// NCEP meanwind.f levels for CONUS members (475/425/375/325 skipped).
const MWIND_LEVELS: [u32; 19] = [850, 825, 800, 775, 750, 725, 700, 675, 650, 625, 600, 575, 550, 525, 500, 450, 400, 350, 300];
const MOMG_LEVELS: [u32; 9] = [700, 675, 650, 625, 600, 575, 550, 525, 500];

pub struct Loaded {
    pub fields: HashMap<String, Vec<f32>>,
    pub fh: u32,
    pub decode_s: f64,
    pub gpu_s: f64,
}

/// Decode, regrid and derive one member frame; returns the host fields the
/// table needs (`want`), or None when the member has no frame for this hour.
pub fn load(gpu: &Gpu, rg: &mut Regridder, slot: &Slot, vh: u32, want: &HashSet<String>) -> Result<Option<Loaded>, String> {
    let path = slot.dir.join(format!("v{vh:02}.grib2"));
    let kpath = slot.dir.join(format!("v{vh:02}.json"));
    if !path.exists() || !kpath.exists() {
        return Ok(None);
    }
    let t0 = std::time::Instant::now();
    let frame: Frame = serde_json::from_str(&std::fs::read_to_string(&kpath).map_err(|e| e.to_string())?)
        .map_err(|e| format!("{}: {e}", kpath.display()))?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file = grib_core::grib2::Grib2File::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.messages.len() != frame.keys.len() {
        return Err(format!("{}: {} messages for {} keys", path.display(), file.messages.len(), frame.keys.len()));
    }
    let decoded: Vec<Result<(Vec<f32>, Lambert), String>> = file
        .messages
        .par_iter()
        .map(|msg| {
            let g = lambert_of(&msg.grid, slot.earth_radius_m)?;
            let v = grib_core::grib2::unpack_message(msg).map_err(|e| e.to_string())?;
            let mut f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            if msg.grid.scan_mode & 0x40 == 0 {
                // rows stored north to south: flip to the south-first layout
                let (nx, ny) = (g.nx, g.ny);
                for j in 0..ny / 2 {
                    for i in 0..nx {
                        f.swap(j * nx + i, (ny - 1 - j) * nx + i);
                    }
                }
            }
            Ok((f, g))
        })
        .collect();
    let decode_s = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let n = rg.dst.n();
    let mut dev: HashMap<String, Buf> = HashMap::new();
    for (spec, d) in frame.keys.iter().zip(decoded) {
        let (vals, g) = d.map_err(|e| format!("{} {}: {e}", slot.slot, spec.key))?;
        let src = gpu.up(&vals)?;
        let plan = rg.plan(gpu, &g)?;
        let out = gpu.regrid(&src, g.nx, g.ny, &plan.fi, &plan.fj, n, spec.interp == "neighbor")?;
        dev.insert(spec.key.clone(), out);
    }
    // grid-relative member winds to the product grid
    if slot.winds == "grid" {
        let pairs: Vec<(String, String)> = dev
            .keys()
            .filter_map(|k| {
                let v = if let Some(r) = k.strip_prefix("ugrd_") { format!("vgrd_{r}") }
                else if k == "u10" { "v10".into() }
                else if k == "u80" { "v80".into() }
                else if k == "ushr6" { "vshr6".into() }
                else { return None };
                dev.contains_key(&v).then(|| (k.clone(), v))
            })
            .collect();
        // every member frame is on one grid, so one plan serves all pairs
        let g0 = file.messages.first().map(|m| lambert_of(&m.grid, slot.earth_radius_m)).transpose()?.ok_or("empty frame")?;
        for (uk, vk) in pairs {
            let mut u = dev.remove(&uk).unwrap();
            let mut v = dev.remove(&vk).unwrap();
            let plan = rg.plan(gpu, &g0)?;
            gpu.rotate(&mut u, &mut v, &plan.cs, &plan.ss, &plan.ct, &plan.st, n)?;
            dev.insert(uk, u);
            dev.insert(vk, v);
        }
    }
    // members that publish geometric w (m/s) instead of omega (RRFS v1)
    for p in MOMG_LEVELS {
        let (vk, wk, tk) = (format!("vvel_{p}"), format!("dzdt_{p}"), format!("tmp_{p}"));
        if !dev.contains_key(&vk) && dev.contains_key(&wk) && dev.contains_key(&tk) {
            let o = gpu.omega(&dev[&wk], &dev[&tk], p as f32 * 100.0, n)?;
            dev.insert(vk, o);
        }
    }
    // derived member fields (NCEP's derived-variable routines)
    let has = |dev: &HashMap<String, Buf>, ks: &[&str]| ks.iter().all(|k| dev.contains_key(*k));
    let mut derived: Vec<(String, Buf)> = Vec::new();
    for (name, u, v) in [
        ("wind_10m", "u10", "v10"),
        ("wind_80m", "u80", "v80"),
        ("wind_850", "ugrd_850", "vgrd_850"),
        ("wind_925", "ugrd_925", "vgrd_925"),
        ("wind_250", "ugrd_250", "vgrd_250"),
        ("bshear_0_6", "ushr6", "vshr6"),
    ] {
        if want.contains(name) && has(&dev, &[u, v]) {
            derived.push((name.into(), gpu.speed(&dev[u], &dev[v], n)?));
        }
    }
    // generic table keys: wind_<P> from ugrd_<P>/vgrd_<P>, dpt_<P> from tmp_<P>/rh_<P> (members that carry no
    // isobaric dewpoint), thk_<a>_<b> = hgt_<b> - hgt_<a> (NCEP's thickness records)
    for k in want.iter() {
        if dev.contains_key(k) || derived.iter().any(|(d, _)| d == k) {
            continue;
        }
        if let Some(p) = k.strip_prefix("wind_").filter(|p| p.parse::<u32>().is_ok()) {
            let (u, v) = (format!("ugrd_{p}"), format!("vgrd_{p}"));
            if has(&dev, &[u.as_str(), v.as_str()]) {
                derived.push((k.clone(), gpu.speed(&dev[&u], &dev[&v], n)?));
            }
        } else if let Some(p) = k.strip_prefix("dpt_").filter(|p| p.parse::<u32>().is_ok()) {
            let (t, r) = (format!("tmp_{p}"), format!("rh_{p}"));
            if has(&dev, &[t.as_str(), r.as_str()]) {
                derived.push((k.clone(), gpu.dewpoint(&dev[&t], &dev[&r], n)?));
            }
        } else if let Some((a, b)) = k.strip_prefix("thk_").and_then(|r| r.split_once('_')) {
            let (ha, hb) = (format!("hgt_{a}"), format!("hgt_{b}"));
            if has(&dev, &[ha.as_str(), hb.as_str()]) {
                derived.push((k.clone(), gpu.diff(&dev[&hb], &dev[&ha], n)?));
            }
        }
    }
    let lv_keys = |pre: &str, lv: &[u32]| lv.iter().map(|p| format!("{pre}_{p}")).collect::<Vec<_>>();
    if want.contains("llws") {
        let (uk, vk, hk) = (lv_keys("ugrd", &LLWS_LEVELS), lv_keys("vgrd", &LLWS_LEVELS), lv_keys("hgt", &LLWS_LEVELS));
        if uk.iter().chain(&vk).chain(&hk).all(|k| dev.contains_key(k)) && has(&dev, &["u10", "v10", "hgt_sfc"]) {
            let us = gpu.stack_dev(&uk.iter().map(|k| &dev[k]).collect::<Vec<_>>(), n)?;
            let vs = gpu.stack_dev(&vk.iter().map(|k| &dev[k]).collect::<Vec<_>>(), n)?;
            let hs = gpu.stack_dev(&hk.iter().map(|k| &dev[k]).collect::<Vec<_>>(), n)?;
            derived.push(("llws".into(), gpu.llws(&us, &vs, &hs, LLWS_LEVELS.len(), &dev["u10"], &dev["v10"], &dev["hgt_sfc"], n)?));
        }
    }
    if want.contains("mwind_850_300") {
        let mut ks = Vec::new();
        for p in MWIND_LEVELS {
            ks.push(format!("ugrd_{p}"));
            ks.push(format!("vgrd_{p}"));
        }
        if ks.iter().all(|k| dev.contains_key(k)) {
            let st = gpu.stack_dev(&ks.iter().map(|k| &dev[k]).collect::<Vec<_>>(), n)?;
            derived.push(("mwind_850_300".into(), gpu.level_mean(&st, MWIND_LEVELS.len(), n, true)?));
        }
    }
    if want.contains("momg_700_500") {
        let ks = lv_keys("vvel", &MOMG_LEVELS);
        if ks.iter().all(|k| dev.contains_key(k)) {
            let st = gpu.stack_dev(&ks.iter().map(|k| &dev[k]).collect::<Vec<_>>(), n)?;
            derived.push(("momg_700_500".into(), gpu.level_mean(&st, MOMG_LEVELS.len(), n, false)?));
        }
    }
    if want.contains("flight") && has(&dev, &["tcdc", "hgt_cbase", "hgt_sfc", "vis"]) {
        derived.push(("flight".into(), gpu.flight(&dev["tcdc"], &dev["hgt_cbase"], &dev["hgt_sfc"], &dev["vis"], n)?));
    }
    if want.contains("jfw") && has(&dev, &["u10", "v10", "rh2"]) {
        derived.push(("jfw".into(), gpu.joint_wind_rh(&dev["u10"], &dev["v10"], &dev["rh2"], 9.0, 20.0, n)?));
    }
    if want.contains("haines") && has(&dev, &["tmp_925", "tmp_850", "dpt_850", "tmp_700", "dpt_700", "tmp_500", "hgt_sfc"]) {
        derived.push((
            "haines".into(),
            gpu.haines(&dev["tmp_925"], &dev["tmp_850"], &dev["dpt_850"], &dev["tmp_700"], &dev["dpt_700"], &dev["tmp_500"], &dev["hgt_sfc"], n)?,
        ));
    }
    for (k, b) in derived {
        dev.insert(k, b);
    }
    // to host: only what the table (and coverage) reads
    let mut fields = HashMap::new();
    for (k, b) in &dev {
        if want.contains(k) || k == "hgt_sfc" {
            fields.insert(k.clone(), gpu.down(b)?);
        }
    }
    gpu.sync()?;
    let gpu_s = t1.elapsed().as_secs_f64();
    drop(dev);
    // fills where the member covers the point but the field is missing
    let cover: Vec<bool> = fields.get("hgt_sfc").map(|h| h.iter().map(|x| x.is_finite()).collect()).unwrap_or_default();
    for spec in &frame.keys {
        if let (Some(fv), Some(f)) = (spec.fill, fields.get_mut(&spec.key)) {
            if !cover.is_empty() {
                f.par_iter_mut().zip(cover.par_iter()).for_each(|(x, &c)| {
                    if c && !x.is_finite() {
                        *x = fv;
                    }
                });
            }
        }
    }
    // NCEP: cloud base <= 0 means no cloud (20000 m)
    if let Some(f) = fields.get_mut("hgt_cbase") {
        f.par_iter_mut().for_each(|x| {
            if x.is_finite() && *x <= 0.0 {
                *x = 20000.0;
            }
        });
    }
    Ok(Some(Loaded { fields, fh: frame.fh, decode_s, gpu_s }))
}
