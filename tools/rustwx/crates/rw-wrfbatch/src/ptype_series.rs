//! Snow, sleet, freezing rain and rain of one ensemble member, from its own saved history.
//!
//! The hex route's ensemble (rw_ensbatch over each member's export frames) gets the same winter fields as the
//! ArWen route's GPU collector (gpuwm `ensemble/precip_type.py`, `core/kernels/precip_type.cu`): the type at a
//! frame (`rustwx_calc::ptype`, the single run's classifier, with the collector's freezing-rain gate on
//! the ground temperature), and totals since the run start by the same right-endpoint rule (an interval's
//! precipitation takes the type at its end; snow from the microphysics counters). THE BREAKAGE THIS CLOSES (23 Nov
//! 2026): a hex ensemble drew no snow, sleet or freezing rain at all (the hex ensemble's field list held t2,
//! wspd10, precip and refl, and rw_ensbatch had no type or amount-by-type field).
//!
//! Only two-dimensional planes are read for the counters; the type's warm-layer test and Kuchera's column maximum
//! read the frame's 3-D temperature, pressure and height once per frame and remember the plane they make
//! (`source_memo`), so drawing every hour of a run reads each frame's volumes once.
use std::path::{Path, PathBuf};

use rustwx_calc::snow::counter_step;
use wrf_core::WrfFile;

use crate::wrf_process::compute_var;

/// The single run's classifier (rustwx_calc::ptype, the one the `precipitation_type` map and the column store's type
/// planes call) with the freezing-rain gate on the skin temperature and rain's liquid share: the flags [rain, freezing
/// rain, ice pellets, snow] and the share.  Levels are [nz, cells] mass levels.
#[allow(clippy::too_many_arguments)]
fn precip_type_cells(qr: &[f64], qs: &[f64], qg: Option<&[f64]>, t2: &[f64], psfc: &[f64], skin: Option<&[f64]>,
                     temp: &[f64], hagl: &[f64], nz: usize, cells: usize) -> ([Vec<f32>; 4], Vec<f32>) {
    let warm = rustwx_calc::ptype::warm_layer_aloft(temp, hagl, t2, nz, cells);
    rustwx_calc::ptype::classify_with_share(qr, qs, qg, t2, psfc, skin, &warm, cells)
}

/// Fields this module makes, with their units.
pub const FIELDS: &[(&str, &str)] = &[
    ("ptype_snow", "1"), ("ptype_ice_pellets", "1"), ("ptype_freezing_rain", "1"), ("ptype_rain", "1"),
    ("snow_liquid_total", "mm"), ("snow_10to1_total", "mm"), ("snow_kuchera_total", "mm"),
    ("snow_nbm_total", "mm"), ("freezing_rain_total", "mm"), ("ice_pellets_total", "mm"),
    ("rain_liquid_total", "mm"), ("snow_model_total", "mm"), ("snow_depth_now", "mm"),
    ("snow_sleet_liquid_total", "mm"),
    ("snow_10to1_24h", "mm"), ("snow_kuchera_24h", "mm"), ("snow_nbm_24h", "mm"), ("snow_model_24h", "mm"),
    ("snow_depth_change", "mm"),
];

/// The 24 h snowfalls an ensemble offers, as the single run's windows (snowfall_*_24h): each the change of its total
/// since the start over the 24 h before the frame. THE BREAKAGE (winter products check r3, defect 6): ensembles had only the
/// totals since the start, while single runs offered the 24 h snowfalls and the snow depth change.
pub const DAY_WINDOWS: &[(&str, &str)] = &[
    ("snow_10to1_24h", "snow_10to1_total"), ("snow_kuchera_24h", "snow_kuchera_total"),
    ("snow_nbm_24h", "snow_nbm_total"), ("snow_model_24h", "snow_model_total"),
];

/// TYPED LIQUIDS. One interval's precipitation `dp` (mm) split by the type at the interval's end into
/// [rain, freezing rain, sleet, snow] liquid, adding up to `dp`: freezing rain, sleet, rain or snow takes all of it; a
/// rain-snow mix, and an interval with no type at its end (precipitation below the type's rate at that moment), give
/// the frozen water (`frozen`, the change of SNOWNC + GRAUPELNC, held to 0..dp; on a history without the snow counter
/// the fall flux's frozen share of `dp`, `flux_frozen_fraction`) to snow and the rest to freezing rain where the 2 m air
/// is at or below 0 C (`cold`), else to rain. A missing type or counter is NaN in all four, never a zero.
/// WHAT BREAKAGE THE COLD MIX PREVENTS (winter products check r3, defect 2, 24 Nov 2026): a mix gave its liquid to "rain (not
/// freezing)" whatever the 2 m air, so on HRRR 6 Jan 2025 03Z 4,798 cells that never rose above 0 C showed up to 5.7 mm
/// of rain, about 11 % of the ice zone's liquid, missing from the freezing-rain map and text.
/// WHAT BREAKAGE THIS PREVENTS (24 Nov 2026): the snowfalls were the raw microphysics counters, so they kept adding
/// snow in hours the same run typed freezing rain or rain (ArWen proof case: 84 m of 10:1 snow summed over the
/// freezing-rain cell-hours, up to 73 mm in one; the NAM route, whose SNOWNC holds all its frozen water: 20.8 in of 10:1
/// at a Quebec point with 0.60 in of water typed snow), and the four amounts by type fell 2-32 % short of the
/// precipitation by type zone, because untyped water and a mix's snow went nowhere.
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

/// The frozen water (mm) an interval's split counts: none where the 2 m air is 3 C or more at its end
/// (`rustwx_calc::ptype::NO_ICE_AT_K`), so ice that lands there is rain. An unknown counter stays unknown.
/// THE BREAKAGE THIS PREVENTS (22 Dec 2026, ten 3 km members over Oklahoma): an hour that ended after the storm had moved
/// on has no type, and its hail and graupel were snow at any temperature: 1.4 in of 10:1 snow at +10 C.
pub fn frozen_that_lands(frozen: f64, t2_k: f64) -> f64 {
    if frozen.is_finite() && t2_k >= rustwx_calc::ptype::NO_ICE_AT_K { 0.0 } else { frozen }
}

/// Where the NBM snow-to-liquid ratio planes are read: the folder the NBM step (rw_nbm_slr) fills, with
/// `snowlr_index.json` naming each NBM step's period and plane (little-endian float32 on the run's grid, NaN outside
/// NBM) for one grid key; the same contract as the ArWen collector (woof ensemble/precip_type.py).
pub const NBM_RATIO_ENV: &str = "GPUWM_NBM_SNOW_RATIO_DIR";

pub fn is_field(name: &str) -> bool {
    FIELDS.iter().any(|(field, _)| *field == name)
}

/// One member's plane of `field` at `frame`, with the frame's grid.
pub struct MemberField {
    pub values: Vec<f32>,
    pub ny: usize,
    pub nx: usize,
    pub lat_deg: Vec<f32>,
    pub lon_deg: Vec<f32>,
    pub projection: Option<rustwx_core::GridProjection>,
    pub units: &'static str,
}

fn plane(file: &WrfFile, name: &str, ti: usize) -> Result<Vec<f64>, String> {
    let v = compute_var(file, name, ti, None)?;
    if v.data.len() != file.ny * file.nx {
        return Err(format!("{name}: expected one [ny,nx] plane, got {:?}", v.shape));
    }
    Ok(v.data.iter().map(|&x| if x.is_finite() && x.abs() < 1.0e30 { x } else { f64::NAN }).collect())
}

fn lowest(file: &WrfFile, name: &str, ti: usize) -> Result<Vec<f64>, String> {
    let v = compute_var(file, name, ti, None)?;
    let cells = file.ny * file.nx;
    if v.data.len() < cells {
        return Err(format!("{name}: fewer values than one level"));
    }
    Ok(v.data[..cells].to_vec())
}

/// The cumulative precipitation of a frame (RAINNC + RAINC + RAINSH, whichever it carries), mm, with what a run
/// emptied into its bucket counters added back.
fn precipitation(file: &WrfFile, ti: usize) -> Result<Vec<f64>, String> {
    let mut total: Option<Vec<f64>> = None;
    for name in ["RAINNC", "RAINC", "RAINSH"] {
        if file.has_var(name) {
            let mut p = plane(file, name, ti)?;
            rustwx_calc::buckets::refill_from(file, name, ti, &mut p)?;
            total = Some(match total {
                None => p,
                Some(t) => t.iter().zip(p).map(|(a, b)| a + b).collect(),
            });
        }
    }
    total.ok_or_else(|| "neither RAINNC, RAINC nor RAINSH is present".to_string())
}

const TYPE_PLANE: &str = "precip-type-flags-v2";
const ROUTE_TYPE_PLANE: &str = "precip-type-flags-route-v1";
const TMAX_PLANE: &str = "column-tmax-500hpa-v1";
const FROZEN_SHARE_PLANE: &str = "frozen-share-fall-flux-v1";

/// The frozen share of the lowest level's fall flux at a frame, for a history without the snow counter (a hex export:
/// its MPAS writes no SNOWNC): (snow + 3 graupel) / (5 rain + snow + 3 graupel), the type's own flux weights
/// (`rustwx_calc::ptype::classify_with_share`), so in a rain-snow mix it is one less the type's rain share; with nothing falling
/// at the lowest level, 1 where the 2 m air is at or below 0 C, else 0. NaN where an input is missing.
/// WHAT BREAKAGE THIS PREVENTS (winter products check r3, defect 4, 24 Nov 2026): a hex ensemble and a hex single run drew
/// no snowfall at all (no snow liquid, 10:1, Kuchera or NBM ratio), because the split of a mixed or untyped interval
/// needed the snow counter, which hex frames do not carry, while ArWen ensembles drew them all.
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

fn frozen_share(file: &WrfFile, path: &Path, ti: usize) -> Result<Vec<f32>, String> {
    let cells = file.ny * file.nx;
    if let Some(plane) = crate::source_memo::recall_frame_plane(path, ti, FROZEN_SHARE_PLANE, cells) {
        return Ok(plane);
    }
    let stamp = crate::source_memo::file_stamp(path);
    let out = crate::row_bands::planes(file, |file| {
        let (qr, qs) = (lowest(file, "QRAIN", ti)?, lowest(file, "QSNOW", ti)?);
        let qg = if file.has_var("QGRAUP") { Some(lowest(file, "QGRAUP", ti)?) } else { None };
        let t2 = plane(file, "T2", ti)?;
        Ok(flux_frozen_fraction(&qr, &qs, qg.as_deref(), &t2))
    })?;
    if let Some(stamp) = stamp {
        crate::source_memo::remember_frame_plane(path, ti, FROZEN_SHARE_PLANE, &stamp, &out);
    }
    Ok(out)
}

/// The route's own categorical precipitation type, one 0/1 plane per type in the flag order [rain, freezing rain, ice
/// pellets, snow]. The NAM route's map frames carry the NAM engine's NCEP-style dominant type (its products/ptype.py: the
/// majority of five votes, the NCEP scheme of Baldwin, Treadon and Contorno 1994 and its revised form, Ramer 1993,
/// Bourgouin 2000 and the microphysics' frozen fraction, given where the model precipitates), the planes its GRIB2
/// CRAIN, CFRZR, CICEP and CSNOW records are written from.
/// WHAT BREAKAGE THIS PREVENTS: the NAM route's Ferrier-Aligo frames carry no graupel, so the lowest-level fall-flux type
/// can never say sleet there; the route's own diagnosis does (its profile votes), and the map and the totals now use it,
/// so a NAM sleet storm is drawn as sleet, as the NAM's own CICEP drew it.
pub const ROUTE_TYPE_CARRIERS: [&str; 4] = ["NAM_CRAIN", "NAM_CFRZR", "NAM_CICEP", "NAM_CSNOW"];

/// Whether a history can be typed (TYPED LIQUIDS): a precipitation counter, and the run's own type or the lowest-level
/// rain and snow with T2 and PSFC. A history that cannot keeps the microphysics' counters for its snowfalls.
pub fn can_type(file: &WrfFile) -> bool {
    let precipitation = ["RAINNC", "RAINC", "RAINSH"].iter().any(|name| file.has_var(name));
    precipitation && (has_route_type(file) || ["QRAIN", "QSNOW", "T2", "PSFC"].iter().all(|name| file.has_var(name)))
}

/// Whether a frame carries the route's own categorical type (ROUTE_TYPE_CARRIERS, all four).
pub fn has_route_type(file: &WrfFile) -> bool {
    ROUTE_TYPE_CARRIERS.iter().all(|name| file.has_var(name))
}

/// The route's own type flags [rain, freezing rain, ice pellets, snow] (0/1, NaN at a cell where any carrier is
/// missing) and rain's liquid share (1 where the type is rain: the dominant type is one type per cell, so no mix).
pub fn route_type_cells(file: &WrfFile, ti: usize) -> Result<([Vec<f32>; 4], Vec<f32>), String> {
    let cells = file.ny * file.nx;
    let mut out: [Vec<f32>; 4] = Default::default();
    for (k, name) in ROUTE_TYPE_CARRIERS.iter().enumerate() {
        let p = plane(file, name, ti)?;
        out[k] = p.iter().map(|&v| if !v.is_finite() { f32::NAN } else if v >= 0.5 { 1.0 } else { 0.0 }).collect();
    }
    for i in 0..cells {
        if out.iter().any(|o| o[i].is_nan()) {
            for o in out.iter_mut() { o[i] = f32::NAN; }
        }
    }
    let share = out[0].clone();
    Ok((out, share))
}

/// The frame's type flags [rain, freezing rain, ice pellets, snow] and rain's liquid share, five planes in one
/// (5 x cells), remembered per frame: the route's own type where the frame carries it (ROUTE_TYPE_CARRIERS), else the
/// lowest-level fall-flux type.
fn type_planes(file: &WrfFile, path: &Path, ti: usize) -> Result<Vec<f32>, String> {
    let cells = file.ny * file.nx;
    let route = has_route_type(file);
    let key = if route { ROUTE_TYPE_PLANE } else { TYPE_PLANE };
    if let Some(plane) = crate::source_memo::recall_frame_plane(path, ti, key, 5 * cells) {
        return Ok(plane);
    }
    let stamp = crate::source_memo::file_stamp(path);
    if route {
        let (flags, share) = route_type_cells(file, ti)?;
        let mut out = Vec::with_capacity(5 * cells);
        for f in flags.iter() { out.extend_from_slice(f); }
        out.extend_from_slice(&share);
        if let Some(stamp) = stamp {
            crate::source_memo::remember_frame_plane(path, ti, key, &stamp, &out);
        }
        return Ok(out);
    }
    let out = crate::row_bands::planes(file, |part| typed_columns(part, ti))?;
    if let Some(stamp) = stamp {
        crate::source_memo::remember_frame_plane(path, ti, TYPE_PLANE, &stamp, &out);
    }
    Ok(out)
}

/// The five planes of [`type_planes`] from the lowest level's fall flux, on the columns of `file`.
fn typed_columns(file: &WrfFile, ti: usize) -> Result<Vec<f32>, String> {
    let cells = file.ny * file.nx;
    let (qr, qs) = (lowest(file, "QRAIN", ti)?, lowest(file, "QSNOW", ti)?);
    let qg = if file.has_var("QGRAUP") { Some(lowest(file, "QGRAUP", ti)?) } else { None };
    let (t2, psfc) = (plane(file, "T2", ti)?, plane(file, "PSFC", ti)?);
    let skin = if file.has_var("TSK") { Some(plane(file, "TSK", ti)?) } else { None };
    // The column (temperature and height, for the melting layer within 3 km) is read only for the sleet test, which
    // needs graupel: without graupel no cell can be sleet, so a history without it (the NAM route's Ferrier-Aligo frames,
    // and their light series copies) is typed from its lowest level and 2 m fields alone, with the same flags.
    let (temp, hagl, nz) = if qg.is_some() {
        let temp = compute_var(file, "temp", ti, Some("K"))?;
        let hagl = compute_var(file, "height_agl", ti, None)?;
        if temp.shape.len() != 3 || hagl.shape != temp.shape {
            return Err("precipitation type needs [nz,ny,nx] temperature and height".into());
        }
        let nz = temp.shape[0];
        (temp.data, hagl.data, nz)
    } else {
        (Vec::new(), Vec::new(), 0)
    };
    let (flags, share) = precip_type_cells(&qr, &qs, qg.as_deref(), &t2, &psfc, skin.as_deref(),
                                           &temp, &hagl, nz, cells);
    let mut out = Vec::with_capacity(5 * cells);
    for f in flags.iter() { out.extend_from_slice(f); }
    out.extend_from_slice(&share);
    Ok(out)
}

fn column_tmax(file: &WrfFile, path: &Path, ti: usize) -> Result<Vec<f32>, String> {
    let cells = file.ny * file.nx;
    if let Some(plane) = crate::source_memo::recall_frame_plane(path, ti, TMAX_PLANE, cells) {
        return Ok(plane);
    }
    let stamp = crate::source_memo::file_stamp(path);
    let plane = crate::snowfall::column_tmax_500(file, ti, cells)?;
    if let Some(stamp) = stamp {
        crate::source_memo::remember_frame_plane(path, ti, TMAX_PLANE, &stamp, &plane);
    }
    Ok(plane)
}

/// rw_nbm_slr's grid key: SHA-256 of ny and nx (u64 little-endian) and the f32 latitudes then longitudes.
fn grid_key(lat: &[f32], lon: &[f32], ny: usize, nx: usize) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update((ny as u64).to_le_bytes());
    hash.update((nx as u64).to_le_bytes());
    for value in lat.iter().chain(lon) {
        hash.update(value.to_le_bytes());
    }
    hash.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// The ratio plane of the NBM step whose period holds `valid_unix`, on this grid; None when the step's folder has
/// none (no folder, another grid, a time NBM does not reach).
fn ratio_plane(valid_unix: i64, lat: &[f32], lon: &[f32], ny: usize, nx: usize) -> Result<Option<Vec<f32>>, String> {
    let Ok(directory) = std::env::var(NBM_RATIO_ENV) else { return Ok(None) };
    let directory = Path::new(&directory);
    let Ok(text) = std::fs::read_to_string(directory.join("snowlr_index.json")) else { return Ok(None) };
    let index: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("snowlr_index.json: {e}"))?;
    let shape = (index["ny"].as_u64(), index["nx"].as_u64());
    if shape != (Some(ny as u64), Some(nx as u64))
        || index["choice"]["grid"].as_str() != Some(grid_key(lat, lon, ny, nx).as_str()) {
        return Ok(None);
    }
    for step in index["steps"].as_array().into_iter().flatten() {
        let (Some(start), Some(end), Some(file)) =
            (step["period_start_unix"].as_i64(), step["period_end_unix"].as_i64(), step["file"].as_str()) else { continue };
        if start < valid_unix && valid_unix <= end {
            let path = directory.join(file);
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if bytes.len() != 4 * ny * nx {
                return Err(format!("{} holds {} values; the grid has {}", path.display(), bytes.len() / 4, ny * nx));
            }
            return Ok(Some(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()));
        }
    }
    Ok(None)
}

/// The member's frames from the run start through `frame` (its own folder, symlinks followed: the hex door links one
/// frame per member into a root per valid time), each `(valid unix, path, record)`, in time order.
fn history(frame: &Path) -> Result<(Vec<(i64, PathBuf, usize)>, Option<i64>), String> {
    history_through(frame, None)
}

/// [`history`] through record `until` of `frame` (its valid time) instead of its last record: the single run's
/// import draws each record of a multi-time file in turn.
fn history_through(frame: &Path, until: Option<usize>) -> Result<(Vec<(i64, PathBuf, usize)>, Option<i64>), String> {
    let frame = std::fs::canonicalize(frame).map_err(|e| format!("{}: {e}", frame.display()))?;
    let file = WrfFile::open(&frame).map_err(|e| format!("{}: {e}", frame.display()))?;
    let axis = crate::local_import::wrf_source_times(&file, &frame)?;
    let now = match until {
        Some(ti) => axis.records.iter().find(|r| r.time_index == ti).ok_or("record missing from its frame")?.valid_unix,
        None => axis.records.last().ok_or("frame has no time record")?.valid_unix,
    };
    let mut records = Vec::new();
    for path in crate::snowfall::history_paths(&frame)? {
        // A later frame may still be being written; its name gives its first time (the snowfall windows' rule).
        if path != frame && crate::snowfall::named_after(&path, now) {
            continue;
        }
        let f = WrfFile::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let a = crate::local_import::wrf_source_times(&f, &path)?;
        if a.reference_unix != axis.reference_unix || (f.ny, f.nx) != (file.ny, file.nx) {
            continue;
        }
        for r in a.records {
            if r.valid_unix <= now {
                records.push((r.valid_unix, path.clone(), r.time_index));
            }
        }
    }
    records.sort();
    records.dedup_by(|a, b| a.0 == b.0);
    Ok((records, axis.reference_unix))
}

/// The memo identity of one history's total of `field`: the folder and the history's file prefix, the run's start and
/// the field (an NBM total also its ratio folder, whose planes it multiplies).
fn series_memo_key(records: &[(i64, PathBuf, usize)], reference: Option<i64>, field: &str) -> String {
    let first = records.first().map(|r| r.1.clone()).unwrap_or_default();
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let prefix = name.get(..11).unwrap_or(name);
    let ratio = if field == "snow_nbm_total" { std::env::var(NBM_RATIO_ENV).unwrap_or_default() } else { String::new() };
    format!("ptype-series-v5-typed\u{0}{}\u{0}{prefix}\u{0}{reference:?}\u{0}{field}\u{0}{ratio}",
            first.parent().map(|p| p.display().to_string()).unwrap_or_default())
}

fn valid_label(unix: i64) -> String {
    chrono::DateTime::from_timestamp(unix, 0).map(|t| t.format("%Y-%m-%d_%H:%M:%S").to_string()).unwrap_or_default()
}

/// `field` of the member whose frame is `frame` (the last record of that file).
pub fn member_field(frame: &Path, field: &str) -> Result<MemberField, String> {
    member_field_at(frame, None, field)
}

/// The amounts by type a single run draws (rw-wrfbatch `snowfall::push`): its product slug, the field of this module
/// that is its values, and what of the history it reads beyond the precipitation counters.
pub const SINGLE_RUN_TOTALS: &[(&str, &str)] = &[
    ("snow_liquid_accumulation", "snow_liquid_total"),
    ("ice_pellets_accumulation", "ice_pellets_total"),
    ("freezing_rain_accumulation", "freezing_rain_total"),
    ("rain_accumulation", "rain_liquid_total"),
];

/// Why a history cannot carry `field` at all (a field its schemes never write), or None. Not a gap to report per
/// frame: the product is not stored and the catalog lists it as missing, as a Noah run's snowfall_window is.
///
/// WHAT BREAKAGE THIS PREVENTS: a run whose frames carry no graupel and no categorical type of their own can never
/// diagnose sleet, so its sleet total would be a map of zeros drawn as "no sleet" over a sleet storm; and a frame
/// without the lowest-level hydrometeors or the 3-D temperature cannot type anything. A frame carrying the route's own
/// categorical type (ROUTE_TYPE_CARRIERS: the NAM route's map frames and their 2-D series copies) types every amount by it,
/// sleet included, and needs no hydrometeor.
pub fn absent_inputs(file: &WrfFile, field: &str) -> Option<String> {
    let route = has_route_type(file);
    let snowfall = matches!(field, "snow_liquid_total" | "snow_sleet_liquid_total" | "snow_10to1_total"
                                   | "snow_kuchera_total" | "snow_nbm_total");
    // A history without the snow counter (hex) still has its snow where it can be typed (TYPED LIQUIDS, defect 4).
    if snowfall && !file.has_var("SNOWNC") {
        return if can_type(file) && (route || file.has_var("QRAIN")) {
            None
        } else {
            Some(format!("{field}: this run's frames carry no snow counter (SNOWNC) and no precipitation type to split by"))
        };
    }
    let mut need: Vec<&str> = match field {
        "snow_liquid_total" | "snow_sleet_liquid_total" => vec!["SNOWNC"],
        "ice_pellets_total" | "freezing_rain_total" | "rain_liquid_total" if route => vec![],
        "ice_pellets_total" | "freezing_rain_total" | "rain_liquid_total" => vec!["QRAIN", "QSNOW", "T2", "PSFC"],
        _ => return None,
    };
    if field == "ice_pellets_total" && !route {
        need.push("QGRAUP");
    }
    let missing: Vec<&str> = need.into_iter().filter(|name| !file.has_var(name)).collect();
    // (a snow total on a history without a precipitation counter keeps the microphysics' snow: TYPED LIQUIDS)
    let precipitation = matches!(field, "snow_liquid_total" | "snow_sleet_liquid_total")
        || ["RAINNC", "RAINC", "RAINSH"].iter().any(|name| file.has_var(name));
    if missing.is_empty() && precipitation {
        return None;
    }
    let mut words = missing.join(", ");
    if !precipitation {
        words = if words.is_empty() { "RAINNC".into() } else { format!("{words}, RAINNC") };
    }
    Some(if field == "ice_pellets_total" && missing.contains(&"QGRAUP") {
        format!("{field}: this run's frames carry no graupel (QGRAUP), so sleet cannot be told from snow")
    } else {
        format!("{field}: this run's frames carry no {words}")
    })
}

/// A single run's `field` at record `ti` of `frame`: the same values, by the same function, as an ensemble member's map
/// of that field at that time.
pub fn single_run_total(frame: &Path, ti: usize, field: &str) -> Result<Vec<f32>, String> {
    member_field_at(frame, Some(ti), field).map(|m| m.values)
}

/// `field` at record `until` of `frame` (its last record when None).
pub fn member_field_at(frame: &Path, until: Option<usize>, field: &str) -> Result<MemberField, String> {
    let units = FIELDS.iter().find(|(f, _)| *f == field).map(|(_, u)| *u)
        .ok_or_else(|| format!("{field} is not a precipitation-type field"))?;
    // A day window: its total now less its total 24 h before (a frame there, or nothing is said); the snow depth change
    // since the start: the depth now less the start frame's.
    let window = DAY_WINDOWS.iter().find(|(w, _)| *w == field).map(|(_, base)| *base);
    if window.is_some() || field == "snow_depth_change" {
        let (records, reference) = history_through(frame, until)?;
        let &(now, _, _) = records.last().ok_or("no history record")?;
        let (base, then) = match window {
            Some(base) => (base, now - 86_400),
            None => ("snow_depth_now", reference.ok_or("the run's start is unknown")?),
        };
        let earlier = records.iter().find(|r| r.0 == then).ok_or_else(|| format!(
            "{field}: no frame of this member at {} to take it from", valid_label(then)))?;
        let mut out = member_field_at(frame, until, base)?;
        let before = member_field_at(&earlier.1, Some(earlier.2), base)?.values;
        for (v, b) in out.values.iter_mut().zip(&before) {
            *v -= *b;   // NaN stays NaN
        }
        out.units = units;
        return Ok(out);
    }
    let (records, reference) = history_through(frame, until)?;
    let (_, last_path, last_ti) = records.last().cloned().ok_or("no history record")?;
    let last = WrfFile::open(&last_path).map_err(|e| format!("{}: {e}", last_path.display()))?;
    let (ny, nx) = (last.ny, last.nx);
    let cells = ny * nx;
    let lat_deg: Vec<f32> = last.xlat(last_ti).map_err(|e| e.to_string())?.iter().map(|&v| v as f32).collect();
    let lon_deg: Vec<f32> = last.xlong(last_ti).map_err(|e| e.to_string())?.iter().map(|&v| v as f32).collect();
    let projection = crate::wrf_process::wrf_projection(&last);
    let flag = |index: usize| -> Result<Vec<f32>, String> {
        let planes = type_planes(&last, &last_path, last_ti)?;
        Ok(planes[index * cells..(index + 1) * cells].to_vec())
    };
    let values = match field {
        "ptype_rain" => flag(0)?,
        "ptype_freezing_rain" => flag(1)?,
        "ptype_ice_pellets" => flag(2)?,
        "ptype_snow" => flag(3)?,
        // The standing snow depth at the frame (SNOWH, m). Named snow_depth_now: rw_ensbatch's import-based
        // snow_depth row stays as it was; both are titled "snow depth".
        "snow_depth_now" => plane(&last, "SNOWH", last_ti)?.iter()
            .map(|&d| if d.is_finite() && d >= 0.0 { (d * 1000.0) as f32 } else { f32::NAN }).collect(),
        _ => {
            // A total since the run start: the start frame is the baseline, or nothing is said.
            if records.first().map(|r| Some(r.0)) != Some(reference) {
                return Err(format!(
                    "{field}: the member's start frame ({}) is not beside its frames; refusing a total that would leave out what fell before",
                    reference.map(valid_label).unwrap_or_else(|| "unknown".into())));
            }
            if let Some(why) = absent_inputs(&last, field) {
                return Err(why);
            }
            // The running total is float32, each interval added in double (the GPU collector's arithmetic,
            // gpuwm core/kernels/precip_type.cu), so a total resumed from its memo is the one made from scratch.
            let key = series_memo_key(&records, reference, field);
            let stamps = |through: i64| -> Option<Vec<String>> {
                let mut seen: Vec<&PathBuf> = Vec::new();
                for (valid, source, _) in &records {
                    if *valid <= through && !seen.contains(&source) { seen.push(source); }
                }
                seen.into_iter().map(|source| crate::source_memo::file_stamp(source)).collect()
            };
            let resumed = crate::source_memo::recall_series(&key, cells).filter(|memo| {
                records.iter().any(|r| r.0 == memo.until) && stamps(memo.until).is_some_and(|s| s == memo.sources)
            });
            let (mut acc, mut previous, through) = match resumed {
                Some(memo) => (memo.accumulated, Some((memo.previous[0].clone(), memo.previous[1].clone(), memo.previous[2].clone())), memo.until),
                None => (vec![0.0f32; cells], None, i64::MIN),
            };
            // TYPED LIQUIDS: the amounts by type and the snowfalls are the precipitation split by the type at each
            // interval's end. The by-type amounts need the type; a snowfall on a history that cannot be typed (no
            // hydrometeors, no type of its own) keeps the microphysics' counters, as before.
            let by_type = matches!(field, "ice_pellets_total" | "freezing_rain_total" | "rain_liquid_total");
            for (valid, path, ti) in records.iter().filter(|r| r.0 > through) {
                let f = WrfFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
                let model = field == "snow_model_total";
                // The first counter: the land model's snowfall (RUC SNOWFALLAC, mm of snow) for its own total, SNOWNC
                // otherwise; the second: the microphysics' frozen water (SNOWNC + GRAUPELNC); the third: precipitation.
                // A frame without the snow counter (a hex export: its MPAS writes no SNOWNC) still gives its typed
                // liquids (winter products check r2, defect 3): its frozen water is unknown (NaN) here.
                let snow_nc = if f.has_var("SNOWNC") { plane(&f, "SNOWNC", *ti)? } else { vec![f64::NAN; cells] };
                let graupel = if f.has_var("GRAUPELNC") { plane(&f, "GRAUPELNC", *ti)? } else { vec![0.0; cells] };
                let frozen: Vec<f64> = snow_nc.iter().zip(&graupel).map(|(a, b)| a + b).collect();
                let snow = if model { plane(&f, "SNOWFALLAC", *ti)? } else { snow_nc };
                let types = match type_planes(&f, path, *ti) {
                    Ok(t) => Some(t),
                    Err(e) if by_type => return Err(e),
                    Err(_) => None,
                };
                let rain = match precipitation(&f, *ti) {
                    Ok(r) => r,
                    Err(e) if types.is_some() || by_type => return Err(e),
                    Err(_) => vec![f64::NAN; cells],
                };
                // Without the snow counter the frozen water of an interval is the fall flux's frozen share at its end.
                let share = if !f.has_var("SNOWNC") && types.is_some() { Some(frozen_share(&f, path, *ti)?) } else { None };
                // The microphysics' own counters and a type from the hydrometeors: ice under freezing rain is sleet.
                let keep_ice = share.is_none() && !has_route_type(&f);
                if let Some((p_snow, p_frozen, p_rain)) = &previous {
                    let t2 = if types.is_some() { plane(&f, "T2", *ti).ok() } else { None };
                    let tmax = if field == "snow_kuchera_total" { Some(column_tmax(&f, path, *ti)?) } else { None };
                    let ratio = if field == "snow_nbm_total" {
                        Some(ratio_plane(*valid, &lat_deg, &lon_deg, ny, nx)?.ok_or_else(|| format!(
                            "snow_nbm_total: no NBM snow ratio for {} (NBM covers CONUS and Alaska, to 264 h)", valid_label(*valid)))?)
                    } else { None };
                    for i in 0..cells {
                        // COUNTER WOBBLE (rustwx_calc::snow::counter_step): a float32 step down of a counter is no
                        // change, not a reset; a real decrease stays negative and the cell stays unknown.
                        let ds = counter_step(snow[i], p_snow[i]);
                        let dfz = counter_step(frozen[i], p_frozen[i]);
                        let dp = counter_step(rain[i], p_rain[i]);
                        // [rain, freezing rain, sleet, snow] of this interval; an untypeable history: its counters
                        let [ra, zr, ip, sn] = match &types {
                            Some(t) => {
                                let cold = t2.as_ref().is_some_and(|c| c[i].is_finite() && c[i] <= 273.15);
                                let fz = match &share {
                                    Some(q) => if dp >= 0.0 { dp * q[i] as f64 } else { f64::NAN },
                                    None => if dfz >= 0.0 { dfz } else { f64::NAN },
                                };
                                let fz = frozen_that_lands(fz, t2.as_ref().map_or(f64::NAN, |c| c[i]));
                                let flags = [t[i], t[cells + i], t[2 * cells + i], t[3 * cells + i]];
                                if keep_ice { typed_split_keeping_ice(dp, fz, flags, cold) } else { typed_split(dp, fz, flags, cold) }
                            }
                            None => [f64::NAN, f64::NAN, if dfz >= 0.0 && ds >= 0.0 { dfz - ds } else { f64::NAN },
                                     if ds >= 0.0 { ds } else { f64::NAN }],
                        };
                        let add = match field {
                            "snow_liquid_total" => sn,
                            "ice_pellets_total" => ip,
                            "freezing_rain_total" => zr,
                            "rain_liquid_total" => ra,
                            // the 10:1 map's title says "snow and sleet"
                            "snow_10to1_total" => 10.0 * (sn + ip),
                            "snow_sleet_liquid_total" => sn + ip,
                            "snow_kuchera_total" => sn * crate::snowfall::kuchera_slr(tmax.as_ref().unwrap()[i]) as f64,
                            "snow_nbm_total" => {
                                let q = ratio.as_ref().unwrap()[i] as f64;
                                if q.is_finite() && q >= 0.0 { sn * q } else { f64::NAN }
                            }
                            // the land model's snowfall depth, in the share of its frozen water the type calls snow
                            "snow_model_total" => {
                                let fz = dfz;
                                if !(ds >= 0.0) || !(fz >= 0.0) { f64::NAN }
                                else if types.is_none() { ds }
                                else if fz > 0.0 { ds * (sn / fz).clamp(0.0, 1.0) }
                                else { 0.0 }
                            }
                            _ => f64::NAN,
                        };
                        // NaN stays NaN: a reset or a missing input is never a zero
                        acc[i] = (acc[i] as f64 + add) as f32;
                    }
                }
                previous = Some((snow, frozen, rain));
            }
            if let (Some((snow, graupel, rain)), Some((now, _, _))) = (&previous, records.last()) {
                if *now > through {
                    if let Some(sources) = stamps(*now) {
                        crate::source_memo::remember_series(&key, &crate::source_memo::SeriesMemo {
                            until: *now, sources, previous: [snow.clone(), graupel.clone(), rain.clone()],
                            accumulated: acc.clone(),
                        });
                    }
                }
            }
            acc
        }
    };
    Ok(MemberField { values, ny, nx, lat_deg, lon_deg, projection, units })
}
