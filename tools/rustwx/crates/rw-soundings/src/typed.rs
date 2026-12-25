//! The maps' own amounts by type since the run's start, stored in each column file so a point forecast's rain,
//! freezing rain, sleet, snow liquid and Kuchera snowfall are the maps' numbers at the point.
//!
//! WHAT BREAKAGE THIS PREVENTS (24 Nov 2026): the point text split each hour's water by
//! its own rule (freezing where the 2 m air is at or below 0 C, sleet where graupel falls under a melting layer), at
//! whole hours, while the maps type every saved frame with the microphysics' fall flux (rw-wrfbatch `ptype_series`). At
//! a mix point (38.40N 92.10W, HRRR 5 Jan 2025 12Z, member 0, 12-18Z) the text gave 0.126 in of freezing rain and no
//! rain where the map gave 0.056 in and 0.072 in, and 18.91 in of Kuchera snow where the map gave 18.58 in.
//!
//! Two sources, the first that applies:
//!
//! 1. **Given.** A frame that carries the ensemble collector's own totals (an ArWen member's column frame: gpuwm
//!    `live_columns.WINTER_TOTALS`, `TYPED_*_TOTAL`) stores them as they are: those planes are the member's maps.
//! 2. **Added up here** from the run's saved frames beside this one, by `ptype_series`' arithmetic: each interval's
//!    precipitation (RAINNC + RAINC + RAINSH) is split by the type at its end (the lowest level's fall flux, with the
//!    ensemble's freezing gate on the skin temperature, or the run's own categorical type where the frame carries it:
//!    a NAM-route frame's NAM_C*) into rain, freezing rain, sleet and snow liquid that add up to it (`typed_split`, the
//!    renderer's TYPED LIQUIDS rule); each interval is added in double to a float32 total. Kuchera is the Kuchera
//!    snowfall window's own (rw-wrfbatch `snowfall`, rustwx-calc `snow::accumulate`): the float32 change of the snow
//!    liquid total times the ratio of the column's warmest level up to 500 hPa at the interval's end, in float32.
//!    A missing or decreasing input stays missing (NaN), never zero. A memo of the last total (the renderer's `source_memo` rule: a
//!    file is the one the memo was made from only when its path, length, times and inode agree) means each hour adds
//!    only its own frames.
//!
//! Nothing is stored when neither applies (the run's start frame is not beside this one: an ensemble member written
//! without its totals, a store written from copies made one at a time); the note under `absent` says why, and the point
//! forecast then types each hour at its end.
use crate::surface::Plane;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use wrf_core::WrfFile;

/// The stored planes, the ensemble's field names they are (rw-wrfbatch `ptype_series::FIELDS`), and the frame field a
/// collector hands them in.
pub const PLANES: [(&str, &str, &str); 5] = [
    ("snow_liquid_total_mm", "snow_liquid_total", "TYPED_SNOW_LIQUID_TOTAL"),
    ("ice_pellets_total_mm", "ice_pellets_total", "TYPED_ICE_PELLETS_TOTAL"),
    ("freezing_rain_total_mm", "freezing_rain_total", "TYPED_FREEZING_RAIN_TOTAL"),
    ("rain_liquid_total_mm", "rain_liquid_total", "TYPED_RAIN_LIQUID_TOTAL"),
    ("snow_kuchera_total_mm", "snow_kuchera_total", "TYPED_SNOW_KUCHERA_TOTAL"),
];

pub fn notes() -> [(&'static str, &'static str); 5] {
    [
        ("snow_liquid_total_mm", "snow since the run's start, liquid water equivalent: the snow-liquid map's total at this cell (each saved interval's precipitation where the map's type at its end is snow; in a rain-snow mix, or with no type, the microphysics' frozen water of it)"),
        ("ice_pellets_total_mm", "sleet since the run's start, as water: the sleet map's total at this cell (each saved interval's precipitation where the map's type at its end is ice pellets)"),
        ("freezing_rain_total_mm", "freezing rain since the run's start, as water: the freezing-rain map's total at this cell (each saved interval's precipitation where the map's type at its end is freezing rain)"),
        ("rain_liquid_total_mm", "rain (not freezing) since the run's start: the rain map's total at this cell (each saved interval's precipitation where the map's type at its end is rain; in a rain-snow mix, what is not the microphysics' frozen water)"),
        ("snow_kuchera_total_mm", "snowfall since the run's start at the Kuchera ratio, mm of snow: the Kuchera snowfall map's total at this cell (the snow liquid of each saved interval times the ratio at its end; freezing rain, sleet and rain are never snow)"),
    ]
}

/// Where the five totals came from, for the notes.
pub enum Source {
    Given,
    Frames { records: usize, resumed: bool },
}

/// Why the frames can never say sleet: no graupel and no categorical type of the run's own (rw-wrfbatch
/// `ptype_series::absent_inputs`, which refuses the sleet map then, so no map of zeros is drawn over a sleet storm).
pub const NO_SLEET: &str = "this run's frames carry no graupel (QGRAUP) and no precipitation type of their own, so sleet cannot be told from snow";

/// The planes for the frame record `ti` of `path`, where they came from, and the planes left out with why; or why there
/// are none at all.
pub fn planes(f: &WrfFile, path: &Path, ti: usize, n: usize) -> Result<(Vec<Plane>, Source, Vec<(&'static str, String)>), String> {
    if let Some(given) = given(f, ti, n)? {
        return Ok((given, Source::Given, vec![]));
    }
    let (values, source, sleet, _snow_counter) = added_up(path, ti, n)?;
    let mut absent = vec![];
    let mut planes = vec![];
    for ((name, _, _), data) in PLANES.iter().zip(values) {
        if *name == "ice_pellets_total_mm" && !sleet {
            absent.push((*name, NO_SLEET.to_string()));
            continue;
        }
        planes.push(Plane { name, units: "mm", data });
    }
    Ok((planes, source, absent))
}

fn given(f: &WrfFile, ti: usize, n: usize) -> Result<Option<Vec<Plane>>, String> {
    if !PLANES.iter().any(|(_, _, var)| f.has_var(var)) {
        return Ok(None);
    }
    let mut out = vec![];
    for (name, _, var) in PLANES {
        if !f.has_var(var) {
            return Err(format!("the frame carries the collector's totals but not {var}"));
        }
        let v = f.read_var(var, ti).map_err(|e| format!("{var}: {e}"))?;
        if v.len() < n {
            return Err(format!("{var}: {} values for {n} cells", v.len()));
        }
        out.push(Plane { name, units: "mm", data: v[..n].iter().map(|x| if x.is_finite() && x.abs() < 1.0e30 { *x as f32 } else { f32::NAN }).collect() });
    }
    Ok(Some(out))
}

// ---- the saved frames ----

/// Neighbouring files of the same WRF domain (rw-wrfbatch `snowfall::history_paths`).
fn history_paths(path: &Path) -> Result<Vec<PathBuf>, String> {
    let mut paths = vec![path.to_path_buf()];
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.starts_with("wrfout_d") && name.as_bytes().get(10) == Some(&b'_') {
        let prefix = &name[..11];
        for entry in std::fs::read_dir(path.parent().unwrap_or(Path::new("."))).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let n = entry.file_name();
            let n = n.to_string_lossy();
            if n.starts_with(prefix) && n.len() == prefix.len() + 19 {
                paths.push(entry.path());
            }
        }
    }
    paths.sort();
    paths.dedup();
    Ok(paths)
}

/// Whether a history file's name says it starts after `until` (a frame that may still be being written).
fn named_after(path: &Path, until: i64) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return false };
    let Some(stamp) = name.get(11..) else { return false };
    chrono::NaiveDateTime::parse_from_str(&stamp.replace(':', "_"), "%Y-%m-%d_%H_%M_%S")
        .ok()
        .is_some_and(|t| t.and_utc().timestamp() > until)
}

/// A file's valid times by record, and the run's start (START_DATE, else SIMULATION_START_DATE, else XTIME's origin).
fn times(f: &WrfFile) -> Result<(Vec<i64>, Option<i64>), String> {
    let labels = f.times().map_err(|e| e.to_string())?;
    let valid: Vec<i64> = labels.iter().map(|s| crate::input::parse_time(s.trim())).collect::<Result<_, _>>()?;
    for name in ["START_DATE", "SIMULATION_START_DATE"] {
        if let Ok(s) = f.global_attr_str(name) {
            if let Ok(t) = crate::input::parse_time(s.trim_matches(char::from(0)).trim()) {
                return Ok((valid, Some(t)));
            }
        }
    }
    if f.has_var("XTIME") {
        if let Ok(x) = f.read_var("XTIME", 0) {
            if let (Some(v), Some(m)) = (valid.first(), x.first()) {
                if m.is_finite() {
                    return Ok((valid.clone(), Some(v - (m * 60.0).round() as i64)));
                }
            }
        }
    }
    Ok((valid, None))
}

/// The valid time a WRF history file's name gives (`wrfout_dNN_YYYY-MM-DD_HH:MM:SS`, `:` or `_`).
fn name_time(path: &Path) -> Option<i64> {
    let name = path.file_name()?.to_str()?;
    let stamp = name.get(11..)?;
    chrono::NaiveDateTime::parse_from_str(&stamp.replace(':', "_"), "%Y-%m-%d_%H_%M_%S").ok().map(|t| t.and_utc().timestamp())
}

/// This grid's records from the run's start through record `until` of `frame`: `(valid, path, record)` in time order.
/// One record per file (every ArWen and hex frame) is listed by its name, without opening it: a file that is then read
/// is checked to be of the same run (`same_run`). A multi-time history is opened file by file.
fn records_through(frame: &Path, until: usize) -> Result<(Vec<(i64, PathBuf, usize)>, Option<i64>), String> {
    let frame = std::fs::canonicalize(frame).map_err(|e| format!("{}: {e}", frame.display()))?;
    let file = WrfFile::open(&frame).map_err(|e| format!("{}: {e}", frame.display()))?;
    let (valid, reference) = times(&file)?;
    let now = *valid.get(until).ok_or("record missing from its frame")?;
    let mut records = vec![];
    if file.nt == 1 && name_time(&frame) == Some(now) {
        for path in history_paths(&frame)? {
            match name_time(&path) {
                Some(t) if t <= now => records.push((t, path, 0)),
                Some(_) => {}
                None => {}
            }
        }
        records.sort();
        records.dedup_by(|a, b| a.0 == b.0);
        return Ok((records, reference));
    }
    for path in history_paths(&frame)? {
        if path != frame && named_after(&path, now) {
            continue;
        }
        let Ok(f) = WrfFile::open(&path) else { continue };
        let Ok((v, r)) = times(&f) else { continue };
        if r != reference || (f.ny, f.nx) != (file.ny, file.nx) {
            continue;
        }
        for (ti, t) in v.into_iter().enumerate() {
            if t <= now {
                records.push((t, path.clone(), ti));
            }
        }
    }
    records.sort();
    records.dedup_by(|a, b| a.0 == b.0);
    Ok((records, reference))
}

fn clean(v: &[f64]) -> Vec<f64> {
    v.iter().map(|&x| if x.is_finite() && x.abs() < 1.0e30 { x } else { f64::NAN }).collect()
}

const ROUTE: [&str; 4] = ["NAM_CRAIN", "NAM_CFRZR", "NAM_CICEP", "NAM_CSNOW"];
const TWO: [&str; 15] = ["SNOWNC", "GRAUPELNC", "RAINNC", "RAINC", "RAINSH", "T2", "PSFC", "TSK", "HGT",
                         "NAM_CRAIN", "NAM_CFRZR", "NAM_CICEP", "NAM_CSNOW", "I_RAINNC", "I_RAINC"];
const THREE: [&str; 8] = ["QRAIN", "QSNOW", "QGRAUP", "T", "P", "PB", "PH", "PHB"];
/// wrf-core's constants (file.rs): its temperature and height above ground are made with them, bit for bit here.
const P0: f64 = 100_000.0;
const KAPPA: f64 = 0.2857142857;
const G: f64 = 9.80665;

/// One saved frame's inputs to the totals, read side by side (`input::read_whole`: whole slices, each variable on its
/// own core, every value promoted to f64 as wrf-core's reader promotes it).
struct Inputs {
    two: std::collections::HashMap<&'static str, Vec<f64>>,
    three: std::collections::HashMap<&'static str, Vec<f64>>,
    n: usize,
}

impl Inputs {
    fn read(f: &WrfFile, path: &Path, ti: usize, n: usize) -> Result<Self, String> {
        let mut two = crate::input::read_whole(f, path, ti, &TWO)?;
        // Rain the run emptied into its bucket counters is part of its totals.
        crate::input::refill_buckets(f, &mut two)?;
        let three = crate::input::read_whole(f, path, ti, &THREE)?;
        Ok(Self { two, three, n })
    }
    fn has(&self, name: &str) -> bool {
        self.two.contains_key(name) || self.three.contains_key(name)
    }
    /// A 2-D plane, cleaned as ptype_series cleans it (not finite or at least 1e30: NaN).
    fn plane(&self, name: &str) -> Result<Vec<f64>, String> {
        let v = self.two.get(name).ok_or_else(|| format!("the frame carries no {name}"))?;
        if v.len() != self.n {
            return Err(format!("{name}: expected one plane of {} cells, got {}", self.n, v.len()));
        }
        Ok(clean(v))
    }
    /// The lowest level of a 3-D field.
    fn lowest(&self, name: &str) -> Result<&[f64], String> {
        let v = self.three.get(name).ok_or_else(|| format!("the frame carries no {name}"))?;
        v.get(..self.n).ok_or_else(|| format!("{name}: fewer values than one level"))
    }
    fn volume(&self, name: &str) -> Result<&[f64], String> {
        self.three.get(name).map(Vec::as_slice).ok_or_else(|| format!("the frame carries no {name}"))
    }
    /// Full pressure P + PB (Pa), wrf-core's full_pressure.
    fn pressure(&self) -> Result<Vec<f64>, String> {
        let (p, pb) = (self.volume("P")?, self.volume("PB")?);
        if p.len() != pb.len() || p.len() % self.n != 0 {
            return Err("P and PB are not one [nz, ny, nx] volume".into());
        }
        Ok(p.par_iter().zip(pb.par_iter()).map(|(a, b)| a + b).collect())
    }
    /// Temperature (K) as wrf-core makes it: (T + 300) (p / P0)^kappa.
    fn temperature(&self, pressure: &[f64]) -> Result<Vec<f64>, String> {
        let t = self.volume("T")?;
        if t.len() != pressure.len() {
            return Err("T is not on the pressure's levels".into());
        }
        Ok(t.par_iter().zip(pressure.par_iter()).map(|(th, p)| (th + 300.0) * (p / P0).powf(KAPPA)).collect())
    }
    /// Height above ground (m) as wrf-core makes it: 0.5 (PH + PHB below + above) / g, less HGT.
    fn height_agl(&self) -> Result<Vec<f64>, String> {
        let (ph, phb) = (self.volume("PH")?, self.volume("PHB")?);
        let terrain = self.two.get("HGT").ok_or("the frame carries no HGT")?;
        let n = self.n;
        if ph.len() != phb.len() || ph.len() % n != 0 || ph.len() / n < 2 || terrain.len() != n {
            return Err("PH and PHB are not one staggered [nz + 1, ny, nx] volume".into());
        }
        let nz = ph.len() / n - 1;
        Ok((0..nz * n)
            .into_par_iter()
            .map(|idx| {
                let (b, t) = (idx, idx + n);
                0.5 * ((ph[b] + phb[b]) + (ph[t] + phb[t])) / G - terrain[idx % n]
            })
            .collect())
    }
}

/// The cumulative precipitation (RAINNC + RAINC + RAINSH, whichever the frame carries, in that order), mm.
fn precipitation(inp: &Inputs) -> Result<Vec<f64>, String> {
    let mut total: Option<Vec<f64>> = None;
    for name in ["RAINNC", "RAINC", "RAINSH"] {
        if inp.has(name) {
            let p = inp.plane(name)?;
            total = Some(match total {
                None => p,
                Some(t) => t.iter().zip(p).map(|(a, b)| a + b).collect(),
            });
        }
    }
    total.ok_or_else(|| "neither RAINNC, RAINC nor RAINSH is present".to_string())
}

/// The frame's type flags [rain, freezing rain, ice pellets, snow] and rain's liquid share (rw-wrfbatch
/// `ptype_series::type_planes`), with the frame's temperature when it was needed.
fn type_planes(inp: &Inputs, temperature: &[f64]) -> Result<([Vec<f32>; 4], Vec<f32>), String> {
    let n = inp.n;
    if ROUTE.iter().all(|v| inp.has(v)) {
        let mut out: [Vec<f32>; 4] = Default::default();
        for (k, name) in ROUTE.iter().enumerate() {
            out[k] = inp.plane(name)?.iter().map(|&v| if !v.is_finite() { f32::NAN } else if v >= 0.5 { 1.0 } else { 0.0 }).collect();
        }
        for i in 0..n {
            if out.iter().any(|o| o[i].is_nan()) {
                for o in out.iter_mut() {
                    o[i] = f32::NAN;
                }
            }
        }
        let share = out[0].clone();
        return Ok((out, share));
    }
    let (qr, qs) = (inp.lowest("QRAIN")?, inp.lowest("QSNOW")?);
    let qg = if inp.has("QGRAUP") { Some(inp.lowest("QGRAUP")?) } else { None };
    let (t2, psfc) = (inp.plane("T2")?, inp.plane("PSFC")?);
    let skin = if inp.has("TSK") { Some(inp.plane("TSK")?) } else { None };
    // The melting layer is read only for the sleet test, which needs graupel (ptype_series' rule).
    let warm = if qg.is_some() {
        let hagl = inp.height_agl()?;
        if hagl.len() != temperature.len() {
            return Err("the height above ground is not on the temperature's levels".into());
        }
        rustwx_calc::ptype::warm_layer_aloft(temperature, &hagl, &t2, temperature.len() / n, n)
    } else {
        vec![false; n]
    };
    Ok(rustwx_calc::ptype::classify_with_share(qr, qs, qg, &t2, &psfc, skin.as_deref(), &warm, n))
}

/// COUNTER WOBBLE (the renderer's rule, rustwx-calc `snow::counter_step`, kept equal by `counter_step_is_the_renderers`):
/// the change of a since-the-start counter (mm) over one saved interval, where a decrease no larger than the counter's
/// own float32 rounding (8 float32 steps of its size, one millionth of a millimetre near zero) is no change, 0. A
/// larger decrease is returned as it is (negative): a reset, which leaves the point unknown. NaN stays NaN.
/// WHAT BREAKAGE THIS PREVENTS (the NAM route, GFS 24 Nov 2026 00Z +60 h, 36 h, grid 218): the frame's RAINNC + RAINC went
/// down by one float32 step in hours with no new rain (81 cells, the worst 9.5e-7 mm on 14.27 mm; 3 more by SNOWNC),
/// each was taken for a counter reset, and the point text there had no snow, sleet, freezing rain or rain amounts for
/// the rest of the run, as the maps had holes.
pub const COUNTER_WOBBLE_RELATIVE: f64 = 1.0e-6;
pub const COUNTER_WOBBLE_FLOOR_MM: f64 = 1.0e-6;
pub fn counter_step(now: f64, before: f64) -> f64 {
    let step = now - before;
    if step < 0.0 && -step <= COUNTER_WOBBLE_RELATIVE * now.abs().max(before.abs()) + COUNTER_WOBBLE_FLOOR_MM {
        0.0
    } else {
        step
    }
}

/// One interval's [rain, freezing rain, sleet, snow] liquid, mm, by the type at its end: rw-wrfbatch
/// `ptype_series::typed_split`, the same rule (kept equal by `typed_split_is_the_renderers`). A typed interval gives its
/// type all of `dp`; a rain-snow mix and no type give `frozen` (the change of SNOWNC + GRAUPELNC, held to 0..dp, or
/// without the snow counter the fall flux's frozen share of `dp`) to snow and the rest to freezing rain where `cold`
/// (2 m air at or below 0 C), else rain (a cold mix's liquid was once "rain"). The four add up
/// to `dp`. A missing input is NaN, never zero.
pub fn typed_split(dp: f64, frozen: f64, flags: [f32; 4], cold: bool) -> [f64; 4] {
    if !dp.is_finite() || dp < 0.0 || flags.iter().any(|f| f.is_nan()) {
        return [f64::NAN; 4];
    }
    if dp == 0.0 {
        return [0.0; 4];
    }
    let [ra, zr, ip, sn] = flags.map(|f| f >= 0.5);
    let fz = || if frozen.is_finite() { frozen.clamp(0.0, dp) } else { f64::NAN };
    // Freezing rain with snow is the mix of freezing air: its frozen water is snow.
    if zr && sn && frozen.is_finite() {
        let f = fz();
        [0.0, dp - f, 0.0, f]
    } else if zr {
        [0.0, dp, 0.0, 0.0]
    } else if ip {
        [0.0, 0.0, dp, 0.0]
    } else if ra && sn {
        let f = fz();
        if cold { [0.0, dp - f, 0.0, f] } else { [dp - f, 0.0, 0.0, f] }
    } else if ra {
        [dp, 0.0, 0.0, 0.0]
    } else if sn {
        [0.0, 0.0, 0.0, dp]
    } else {
        let f = fz();
        if cold { [0.0, dp - f, 0.0, f] } else { [dp - f, 0.0, 0.0, f] }
    }
}

/// [`typed_split`] for a run typed from its hydrometeors whose frozen water is the microphysics' own counters
/// (SNOWNC + GRAUPELNC at the lowest level): an interval that ends in freezing rain or rain gives that frozen water,
/// held to 0..dp, to sleet and the rest to the end's type. A run with its own type (the NAM route, whose SNOWNC holds
/// frozen water that melts on the way down) and a history without the snow counter keep [`typed_split`].
/// THE BREAKAGE THIS PREVENTS (21 Dec 2026): an interval that ended in freezing rain gave it all its water, so on frames
/// hours apart the sleet before the change left the 10:1 map (gpuwm-hex's 60 km run of 5 Jan 2025 at Louisville, the
/// same rule: 1.85 in of ice fell 00-03Z under a 03Z of freezing rain, and the 10:1 total read 14.9 in on 3-hourly
/// frames against 33.3 on hourly ones). The ice is sleet: on the 10:1 map, never on Kuchera.
pub fn typed_split_keeping_ice(dp: f64, frozen: f64, flags: [f32; 4], cold: bool) -> [f64; 4] {
    let [ra, zr, ip, sn] = flags.map(|f| f >= 0.5);
    let valid = dp.is_finite() && dp > 0.0 && !flags.iter().any(|f| f.is_nan()) && frozen.is_finite();
    if valid && !sn && (zr || (ra && !ip)) {
        let f = frozen.clamp(0.0, dp);
        return if zr { [0.0, dp - f, f, 0.0] } else { [dp - f, 0.0, f, 0.0] };
    }
    typed_split(dp, frozen, flags, cold)
}

/// rw-wrfbatch `ptype_series::frozen_that_lands`, the same rule: no frozen water where the 2 m air is 3 C or more at the
/// interval's end (hail and melting graupel are rain); an unknown counter stays unknown.
pub fn frozen_that_lands(frozen: f64, t2_k: f64) -> f64 {
    if frozen.is_finite() && t2_k >= rustwx_calc::ptype::NO_ICE_AT_K { 0.0 } else { frozen }
}

/// rw-wrfbatch `ptype_series::flux_frozen_fraction`, the same rule: the frozen share of the lowest level's fall flux,
/// (snow + 3 graupel) / (5 rain + snow + 3 graupel); with nothing falling, 1 at or below 0 C at 2 m, else 0; NaN where
/// an input is missing. A history without the snow counter (a hex export) splits a mixed or untyped interval by it
/// (without it, hex point text had no snow at all).
pub fn flux_frozen_fraction(qr: &[f64], qs: &[f64], qg: Option<&[f64]>, t2: &[f64]) -> Vec<f32> {
    (0..t2.len())
        .map(|i| {
            let (r, s) = (qr[i].max(0.0) * 5.0, qs[i].max(0.0));
            let g = qg.map_or(0.0, |q| q[i].max(0.0)) * 3.0;
            let flux = r + s + g;
            if !flux.is_finite() || !t2[i].is_finite() {
                f32::NAN
            } else if flux > 0.0 {
                ((s + g) / flux) as f32
            } else if t2[i] <= 273.15 {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// The snowfall windows' frozen accumulator of a record: SNOWNC + GRAUPELNC in float32, each plane cleaned as the
/// renderer cleans it (a value that is not finite, negative or at least 1e30 is NaN) (rw-wrfbatch `snowfall::frozen`).
fn frozen32(inp: &Inputs) -> Result<Vec<f32>, String> {
    let read = |name: &str| -> Result<Vec<f32>, String> {
        let v = inp.two.get(name).ok_or_else(|| format!("the frame carries no {name}"))?;
        if v.len() != inp.n {
            return Err(format!("{name}: expected one plane of {} cells, got {}", inp.n, v.len()));
        }
        Ok(v.iter().map(|&x| if x.is_finite() && (0.0..1.0e30).contains(&x) { x as f32 } else { f32::NAN }).collect())
    };
    let mut snow = read("SNOWNC")?;
    if inp.has("GRAUPELNC") {
        for (s, g) in snow.iter_mut().zip(read("GRAUPELNC")?) {
            *s += g;
        }
    }
    Ok(snow)
}

/// Whether a frame is of the run whose start is `reference` (a frame listed by its name is checked when it is read).
fn same_run(f: &WrfFile, reference: Option<i64>, shape: (usize, usize)) -> bool {
    times(f).map(|(_, r)| r == reference).unwrap_or(false) && (f.ny, f.nx) == shape
}

// ---- the memo ----

fn stamp(path: &Path) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let canonical = std::fs::canonicalize(path).ok()?;
        let m = std::fs::metadata(&canonical).ok()?;
        let modified = m.modified().ok()?;
        if modified.elapsed().map(|e| e < std::time::Duration::from_millis(200)).unwrap_or(true) {
            return None;
        }
        // Not the change time: a hard link made to a frame moves it and leaves the frame as it is. THE BREAKAGE THIS
        // PREVENTS (gpuwm-hex 0.7.15): the products pass links each frame into its cache while the columns are written,
        // so every frame added the run up from its start again, 47 s in place of 32 for 13 frames, growing with the
        // square of the run's length.
        Some(format!("{}\u{0}{}\u{0}{}.{}\u{0}{}\u{0}{}", canonical.display(), m.len(), m.mtime(), m.mtime_nsec(),
                     m.dev(), m.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Where the memo lives: the renderer's memo root (`RW_SOURCE_CACHE_DIR`, `$XDG_CACHE_HOME`, `$HOME/.cache`), its own
/// folder; None when memos are off.
fn memo_root() -> Option<PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(dir) = set("RW_SOURCE_CACHE_DIR") {
        if dir == "off" {
            return None;
        }
        return Some(PathBuf::from(dir).join("rw-soundings-typed"));
    }
    if let Some(dir) = set("XDG_CACHE_HOME") {
        return Some(PathBuf::from(dir).join("rw-soundings-typed"));
    }
    set("HOME").map(|home| PathBuf::from(home).join(".cache").join("rw-soundings-typed"))
}

struct Memo {
    until: i64,
    sources: Vec<String>,
    /// SNOWNC, GRAUPELNC and the precipitation of the last record (f64), and its frozen accumulator (f32, as f64).
    previous: [Vec<f64>; 4],
    accumulated: Vec<Vec<f32>>,
}

fn memo_path(records: &[(i64, PathBuf, usize)], reference: Option<i64>) -> Option<PathBuf> {
    use sha2::{Digest, Sha256};
    let first = records.first()?.1.clone();
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let prefix = name.get(..11).unwrap_or(name);
    let key = format!("typed-totals-v6-typed\u{0}{}\u{0}{prefix}\u{0}{reference:?}", first.parent().map(|p| p.display().to_string()).unwrap_or_default());
    let digest: String = Sha256::digest(key.as_bytes()).iter().take(16).map(|b| format!("{b:02x}")).collect();
    Some(memo_root()?.join(format!("{digest}.memo")))
}

fn read_memo(path: &Path, n: usize) -> Option<Memo> {
    let bytes = std::fs::read(path).ok()?;
    let head_len = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?) as usize;
    let head: serde_json::Value = serde_json::from_slice(bytes.get(8..8 + head_len)?).ok()?;
    let mut at = 8 + head_len;
    if head["cells"].as_u64()? as usize != n {
        return None;
    }
    let mut f64s = |count: usize| -> Option<Vec<f64>> {
        let b = bytes.get(at..at + 8 * count)?;
        at += 8 * count;
        Some(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    };
    let previous = [f64s(n)?, f64s(n)?, f64s(n)?, f64s(n)?];
    let mut accumulated = vec![];
    for _ in 0..PLANES.len() {
        let b = bytes.get(at..at + 4 * n)?;
        at += 4 * n;
        accumulated.push(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
    }
    Some(Memo {
        until: head["until"].as_i64()?,
        sources: head["sources"].as_array()?.iter().map(|s| s.as_str().map(str::to_string)).collect::<Option<_>>()?,
        previous,
        accumulated,
    })
}

fn write_memo(path: &Path, memo: &Memo) {
    let Some(dir) = path.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let head = serde_json::json!({"until": memo.until, "sources": memo.sources, "cells": memo.previous[0].len()}).to_string();
    let mut out = Vec::with_capacity(8 + head.len() + memo.previous[0].len() * 44);
    out.extend_from_slice(&(head.len() as u64).to_le_bytes());
    out.extend_from_slice(head.as_bytes());
    for p in &memo.previous {
        for v in p {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for a in &memo.accumulated {
        for v in a {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::write(&tmp, &out).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// The five totals at record `ti` of `frame`, added up from the run's start (or from a memo of an earlier total), and
/// whether its frames can say sleet (graupel or the run's own type in each).
fn added_up(frame: &Path, ti: usize, n: usize) -> Result<(Vec<Vec<f32>>, Source, bool, bool), String> {
    let (records, reference) = records_through(frame, ti)?;
    if records.first().map(|r| Some(r.0)) != Some(reference) {
        return Err("the run's start frame is not beside this one, so its amounts by type since the start cannot be added up".into());
    }
    let stamps = |through: i64| -> Option<Vec<String>> {
        let mut seen: Vec<&PathBuf> = Vec::new();
        for (valid, source, _) in &records {
            if *valid <= through && !seen.contains(&source) {
                seen.push(source);
            }
        }
        seen.into_iter().map(|s| stamp(s)).collect()
    };
    let memo_file = memo_path(&records, reference);
    let resumed = memo_file.as_deref().and_then(|p| read_memo(p, n)).filter(|m| {
        records.iter().any(|r| r.0 == m.until) && stamps(m.until).is_some_and(|s| s == m.sources)
    });
    let was_resumed = resumed.is_some();
    let (mut acc, mut previous, through) = match resumed {
        Some(m) => {
            let [a, b, c, d] = m.previous;
            (m.accumulated, Some((a, b, c, d.iter().map(|&x| x as f32).collect::<Vec<f32>>())), m.until)
        }
        None => (vec![vec![0.0f32; n]; PLANES.len()], None, i64::MIN),
    };
    let mut sleet = true;
    let mut snow_counter = true;
    let mut shape = None;
    for (_, path, rti) in records.iter().filter(|r| r.0 > through) {
        let f = WrfFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let grid = *shape.get_or_insert((f.ny, f.nx));
        if !same_run(&f, reference, grid) {
            return Err(format!("{} beside this frame is of another run or grid, so the run's amounts by type cannot be added up", path.display()));
        }
        let inp = Inputs::read(&f, path, *rti, n)?;
        sleet &= inp.has("QGRAUP") || ROUTE.iter().all(|v| inp.has(v));
        // A frame with no snow counter (a hex export) types all four by the fall flux (flux_frozen_fraction).
        snow_counter &= inp.has("SNOWNC");
        let snow = if inp.has("SNOWNC") { inp.plane("SNOWNC")? } else { vec![f64::NAN; n] };
        let graupel = if inp.has("GRAUPELNC") { inp.plane("GRAUPELNC")? } else { vec![0.0; n] };
        let rain = precipitation(&inp)?;
        let frozen = if inp.has("SNOWNC") { frozen32(&inp)? } else { vec![f32::NAN; n] };
        if let Some((p_snow, p_graupel, p_rain, _)) = &previous {
            let pressure = inp.pressure()?;
            let temperature = inp.temperature(&pressure)?;
            let (flags, share) = type_planes(&inp, &temperature)?;
            // The Kuchera ratio's column maximum (the warmest level up to 500 hPa), rustwx-calc snow::column_max.
            let tmax = rustwx_calc::snow::column_max(&temperature, &pressure, temperature.len() / n, n)?;
            drop((pressure, temperature));
            // TYPED LIQUIDS (the renderer's rule): the interval's water split by the type at its end, in double, each
            // added to its float32 total; then Kuchera on the snow liquid total's float32 change (the Kuchera window's
            // counter, rw-wrfbatch snowfall::typed_counter).
            let t2 = inp.plane("T2")?;
            // Without the snow counter (a hex export) the frozen water is the fall flux's frozen share at the end.
            let flux_share = if inp.has("SNOWNC") {
                None
            } else {
                let qg = if inp.has("QGRAUP") { Some(inp.lowest("QGRAUP")?) } else { None };
                Some(flux_frozen_fraction(inp.lowest("QRAIN")?, inp.lowest("QSNOW")?, qg, &t2))
            };
            // The microphysics' own counters and a type from the hydrometeors: ice under freezing rain is sleet.
            let keep_ice = flux_share.is_none() && !ROUTE.iter().all(|v| inp.has(v));
            let before = acc[0].clone();
            for i in 0..n {
                // COUNTER WOBBLE: a float32 step down of a counter is no change, not a reset.
                let dp = counter_step(rain[i], p_rain[i]);
                let dfz = counter_step(snow[i] + graupel[i], p_snow[i] + p_graupel[i]);
                let fz = match &flux_share {
                    Some(q) => if dp >= 0.0 { dp * q[i] as f64 } else { f64::NAN },
                    None => if dfz >= 0.0 { dfz } else { f64::NAN },
                };
                let fz = frozen_that_lands(fz, t2[i]);
                let cold = t2[i].is_finite() && t2[i] <= 273.15;
                let types = [flags[0][i], flags[1][i], flags[2][i], flags[3][i]];
                let [ra, zr, ip, sn] = if keep_ice { typed_split_keeping_ice(dp, fz, types, cold) } else { typed_split(dp, fz, types, cold) };
                for (k, add) in [sn, ip, zr, ra].into_iter().enumerate() {
                    acc[k][i] = (acc[k][i] as f64 + add) as f32;
                }
            }
            let _ = share;
            let now = acc[0].clone();
            rustwx_calc::snow::accumulate(&mut acc[4], &before, &now, &tmax, rustwx_calc::snow::SnowMethod::Kuchera)?;
        }
        previous = Some((snow, graupel, rain, frozen));
    }
    if let (Some((snow, graupel, rain, frozen)), Some((now, _, _)), Some(file)) = (&previous, records.last(), memo_file.as_deref()) {
        if *now > through {
            if let Some(sources) = stamps(*now) {
                let frozen: Vec<f64> = frozen.iter().map(|&x| x as f64).collect();
                write_memo(file, &Memo { until: *now, sources, previous: [snow.clone(), graupel.clone(), rain.clone(), frozen],
                                         accumulated: acc.clone() });
            }
        }
    }
    Ok((acc, Source::Frames { records: records.len(), resumed: was_resumed }, sleet, snow_counter))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The collector hands its running totals in under these frame names (gpuwm live_columns.WINTER_TOTALS); the
    /// stored plane names are the ones point readers already read.
    #[test]
    fn the_collector_totals_are_read_under_their_frame_names() {
        let want = [
            ("snow_liquid_total_mm", "TYPED_SNOW_LIQUID_TOTAL"),
            ("ice_pellets_total_mm", "TYPED_ICE_PELLETS_TOTAL"),
            ("freezing_rain_total_mm", "TYPED_FREEZING_RAIN_TOTAL"),
            ("rain_liquid_total_mm", "TYPED_RAIN_LIQUID_TOTAL"),
            ("snow_kuchera_total_mm", "TYPED_SNOW_KUCHERA_TOTAL"),
        ];
        let got: Vec<(&str, &str)> = PLANES.iter().map(|(plane, _, var)| (*plane, *var)).collect();
        assert_eq!(got, want);
        assert!(notes().iter().all(|(name, text)| PLANES.iter().any(|p| p.0 == *name) && !text.is_empty()));
    }

    #[test]
    fn typed_split_is_the_renderers() {
        // [rain, freezing rain, sleet, snow] flags -> [rain, freezing rain, sleet, snow] liquid, for 4 mm with 3 frozen
        let cases: [([f32; 4], bool, [f64; 4]); 8] = [
            ([0.0, 0.0, 0.0, 1.0], false, [0.0, 0.0, 0.0, 4.0]),
            ([0.0, 0.0, 1.0, 0.0], true, [0.0, 0.0, 4.0, 0.0]),
            ([0.0, 1.0, 0.0, 0.0], true, [0.0, 4.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0, 0.0], false, [4.0, 0.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0, 1.0], false, [1.0, 0.0, 0.0, 3.0]),
            ([1.0, 0.0, 0.0, 1.0], true, [0.0, 1.0, 0.0, 3.0]),
            ([0.0, 0.0, 0.0, 0.0], true, [0.0, 1.0, 0.0, 3.0]),
            ([0.0, 0.0, 0.0, 0.0], false, [1.0, 0.0, 0.0, 3.0]),
        ];
        for (flags, cold, want) in cases {
            let got = typed_split(4.0, 3.0, flags, cold);
            assert_eq!(got, want, "{flags:?} cold {cold}");
            assert_eq!(got.iter().sum::<f64>(), 4.0, "the four add up to the precipitation");
            if flags[1] >= 0.5 || (flags[0] >= 0.5 && flags[3] < 0.5) {
                assert_eq!(got[3], 0.0, "an interval typed freezing rain or rain has no snow");
            }
        }
        assert!(typed_split(4.0, 3.0, [f32::NAN, 0.0, 0.0, 0.0], false)[3].is_nan(), "no type is no zero");
        assert!(typed_split(-1.0, 3.0, [0.0, 0.0, 0.0, 1.0], false)[3].is_nan(), "a reset is no zero");
    }

    /// rw-wrfbatch tests/winter_single.rs hail_under_a_warm_storm_is_rain, for the point forecast's copy.
    #[test]
    fn ice_that_lands_at_3_c_is_rain() {
        assert_eq!(typed_split_keeping_ice(4.0, frozen_that_lands(3.0, f64::from(276.15f32)), [0.0; 4], false), [4.0, 0.0, 0.0, 0.0]);
        assert_eq!(typed_split_keeping_ice(4.0, frozen_that_lands(3.0, 276.0), [0.0; 4], false), [1.0, 0.0, 0.0, 3.0]);
        assert!(frozen_that_lands(f64::NAN, 290.0).is_nan() && frozen_that_lands(3.0, f64::NAN) == 3.0);
    }

    #[test]
    fn typed_split_keeping_ice_is_the_renderers() {
        for (dp, frozen, flags, cold) in [(48.5, 47.0, [0.0f32, 1.0, 0.0, 0.0], true), (48.5, 47.0, [1.0, 0.0, 0.0, 0.0], false),
                                          (4.0, 9.0, [0.0, 1.0, 0.0, 0.0], true), (4.0, f64::NAN, [0.0, 1.0, 0.0, 0.0], true),
                                          (4.0, 3.0, [1.0, 0.0, 0.0, 1.0], true), (4.0, 3.0, [0.0, 0.0, 0.0, 1.0], false)] {
            let (a, b) = (typed_split_keeping_ice(dp, frozen, flags, cold),
                          rw_wrfbatch_rule(dp, frozen, flags, cold));
            assert_eq!(a, b, "{dp} {frozen} {flags:?} {cold}");
        }
        assert_eq!(typed_split_keeping_ice(48.5, 47.0, [0.0, 1.0, 0.0, 0.0], true), [0.0, 1.5, 47.0, 0.0]);
    }

    /// rw-wrfbatch's rule as its own test states it (rw-wrfbatch tests/winter_single.rs
    /// an_interval_ending_in_freezing_rain_keeps_the_sleet_before_it).
    fn rw_wrfbatch_rule(dp: f64, frozen: f64, flags: [f32; 4], cold: bool) -> [f64; 4] {
        let [ra, zr, ip, sn] = flags.map(|f| f >= 0.5);
        if frozen.is_finite() && (zr || (ra && !ip && !sn)) {
            let f = frozen.clamp(0.0, dp);
            if zr { [0.0, dp - f, f, 0.0] } else { [dp - f, 0.0, f, 0.0] }
        } else {
            typed_split(dp, frozen, flags, cold)
        }
    }

    #[test]
    fn counter_step_is_the_renderers() {
        // NAM-route grid 218 cell (41, 579), hours 27 and 28 of GFS 24 Nov 2026 00Z +60 h: RAINNC and RAINC as stored.
        let (before, now) = (f64::from(12.754700660705566f32) + f64::from(1.5113532543182373f32),
                             f64::from(12.75469970703125f32) + f64::from(1.5113532543182373f32));
        assert!(now < before && before - now < 1.0e-6);
        assert_eq!(counter_step(now, before), 0.0);
        assert_eq!(counter_step(-7.263547541214166e-10, 7.540930102578614e-10), 0.0);
        assert_eq!(counter_step(14.2752, 14.2661), 14.2752 - 14.2661);
        assert!(counter_step(0.0, 14.27) < -14.0 && counter_step(14.266, 14.27) < 0.0);
        assert!(counter_step(f64::NAN, 1.0).is_nan() && counter_step(1.0, f64::NAN).is_nan());
        // the step that went down types as no precipitation (zeros that add up), not as a reset
        assert_eq!(typed_split(counter_step(now, before), 0.0, [1.0, 0.0, 0.0, 0.0], false), [0.0; 4]);
        assert_eq!(typed_split(4.0, 9.0, [1.0, 0.0, 0.0, 1.0], false), [0.0, 0.0, 0.0, 4.0], "frozen held to dp");
    }

    #[test]
    fn the_flux_share_is_the_renderers() {
        // snow only, a 5 qr = qs mix (half frozen), graupel, nothing falling cold and warm, a missing T2
        let qr = [0.0, 2e-4, 1e-4, 0.0, 0.0, 1e-4];
        let qs = [1e-3, 1e-3, 0.0, 0.0, 0.0, 0.0];
        let qg = [0.0, 0.0, 5e-4, 0.0, 0.0, 0.0];
        let t2 = [270.0, 270.0, 270.0, 270.0, 280.0, f64::NAN];
        let got = flux_frozen_fraction(&qr, &qs, Some(&qg), &t2);
        assert_eq!(&got[..5], &[1.0, 0.5, 0.75, 1.0, 0.0]);
        assert!(got[5].is_nan());
    }

    #[test]
    fn a_later_frame_is_left_out_by_its_name() {
        let p = Path::new("/x/wrfout_d01_2025-01-05_13:15:00");
        let until = chrono::NaiveDateTime::parse_from_str("2025-01-05 13:00:00", "%Y-%m-%d %H:%M:%S").unwrap().and_utc().timestamp();
        assert!(named_after(p, until));
        assert!(!named_after(Path::new("/x/wrfout_d01_2025-01-05_13:00:00"), until));
        assert!(!named_after(Path::new("/x/wrfout_d01_2025-01-05_12_45_00"), until));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_made_to_a_frame_keeps_the_running_total_and_a_rewrite_does_not() {
        let dir = std::env::temp_dir().join(format!("typed-stamp-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let frame = dir.join("wrfout_d01_2024-01-09_12_00_00");
        let settle = || std::thread::sleep(std::time::Duration::from_millis(250));
        std::fs::write(&frame, b"first").unwrap();
        settle();
        let first = stamp(&frame).unwrap();
        std::fs::hard_link(&frame, dir.join("linked")).unwrap();
        assert_eq!(stamp(&frame).unwrap(), first);
        std::fs::write(&frame, b"other").unwrap();
        settle();
        assert_ne!(stamp(&frame).unwrap(), first);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_memo_reads_back_what_was_written() {
        let dir = std::env::temp_dir().join(format!("typed-memo-test-{}", std::process::id()));
        let path = dir.join("m.memo");
        let memo = Memo { until: 42, sources: vec!["a".into(), "b".into()],
                          previous: [vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, f64::NAN], vec![0.5, 1.5]],
                          accumulated: (0..5).map(|k| vec![k as f32, f32::NAN]).collect() };
        write_memo(&path, &memo);
        let back = read_memo(&path, 2).unwrap();
        assert_eq!(back.until, 42);
        assert_eq!(back.sources, memo.sources);
        assert_eq!(back.previous[1], vec![3.0, 4.0]);
        assert!(back.previous[2][1].is_nan());
        assert_eq!(back.accumulated[3][0], 3.0);
        assert!(back.accumulated[4][1].is_nan());
        assert!(read_memo(&path, 3).is_none());          // another grid's memo is never used
        let _ = std::fs::remove_dir_all(dir);
    }
}
