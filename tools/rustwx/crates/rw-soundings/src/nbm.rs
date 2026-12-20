//! The National Blend of Models snow-to-liquid ratio (NBM `SNOWLR`) at every column of a frame: the surface plane
//! `snow_ratio_nbm`, which the point forecast multiplies by the hour's snow liquid (SNOWNC) for its NBM-ratio snowfall.
//!
//! One path fetches and regrids NBM for a run: the box's NBM step, `rw_nbm_slr` (rw-wrfbatch `nbm_slr::prepare`). It
//! settles the run's NBM cycle and domain once, reads which leads of that cycle carry SNOWLR, and writes every step's
//! ratio on the run's own cells as little-endian f32 (`snowlr_<cycle>_<domain>_f<lead>_<grid>.f32`) with
//! `snowlr_index.json`, which names each step's file and period. The folder is `GPUWM_NBM_SNOW_RATIO_DIR` (the
//! worker sets it for the whole run: engine, renderer and column writers), else `RUSTWX_NBM_SLR_DIR` (the step's
//! older spelling), else `nbm-slr/` beside the history. This module only READS that index and its planes, so the point
//! forecast multiplies by the same bytes the maps do: the plane of the index step whose period holds the frame's valid
//! time. Nothing is fetched or regridded here, and no other ratio is put in its place: a frame with no plane (outside
//! NBM, before 2023, past f264, the step refused) has no `snow_ratio_nbm`, and the note says why.
//!
//! The worker marks the folder `snowlr_pending` while the step runs (it starts with the run's first frame and takes
//! seconds). A frame written in that time waits for the index, up to `GPUWM_NBM_SNOW_RATIO_WAIT` seconds (default 600),
//! so the run's first hours do not lose their ratio for good: a column file is written once.
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The folder the box's NBM step writes into (one folder for every member of an ensemble).
pub const DIR_ENV: &str = "GPUWM_NBM_SNOW_RATIO_DIR";
/// The step's older spelling of the same.
pub const DIR_ENV_OLD: &str = "RUSTWX_NBM_SLR_DIR";
/// How long a frame waits for a step that is still running (seconds).
pub const WAIT_ENV: &str = "GPUWM_NBM_SNOW_RATIO_WAIT";
const SIDECAR_DIR: &str = "nbm-slr";
const INDEX_FILE: &str = "snowlr_index.json";
const INDEX_SCHEMA: &str = "rw-wrfbatch.nbm-slr-index.v1";
const PENDING: &str = "snowlr_pending";
/// The row's valid range: a value outside it is missing.
const VALID: (f32, f32) = (0.0, 100.0);

/// The run grid's key, as the NBM step makes it: the first 8 bytes of SHA-256 over ny and nx (u64 LE) and every
/// latitude then every longitude as f32 LE.
pub fn grid_key(nx: usize, ny: usize, lat: &[f64], lon: &[f64]) -> String {
    let mut hash = Sha256::new();
    hash.update((ny as u64).to_le_bytes());
    hash.update((nx as u64).to_le_bytes());
    for value in lat.iter().chain(lon) {
        hash.update((*value as f32).to_le_bytes());
    }
    hash.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn folder(history: &Path) -> PathBuf {
    for name in [DIR_ENV, DIR_ENV_OLD] {
        if let Some(dir) = std::env::var_os(name).filter(|v| !v.is_empty()) {
            return PathBuf::from(dir);
        }
    }
    history.parent().unwrap_or(Path::new(".")).join(SIDECAR_DIR)
}

fn wait_limit() -> Duration {
    let seconds = std::env::var(WAIT_ENV).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite());
    Duration::from_secs_f64(seconds.unwrap_or(600.0).clamp(0.0, 3600.0))
}

/// The step's index for the grid `key` in `dir` (`snowlr_index-<grid>.json`, one per grid of a nested run; else the
/// folder's `snowlr_index.json`), waiting while the step is marked running and this grid's index is not written yet.
fn index(dir: &Path, key: &str) -> Result<serde_json::Value, String> {
    let own = dir.join(format!("snowlr_index-{key}.json"));
    let path = dir.join(INDEX_FILE);
    let started = Instant::now();
    let limit = wait_limit();
    loop {
        if let Ok(bytes) = std::fs::read(&own) {
            return serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", own.display()));
        }
        let pending = dir.join(PENDING).is_file();
        if !pending {
            if let Ok(bytes) = std::fs::read(&path) {
                return serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()));
            }
        }
        if !pending {
            return Err("no NBM snow ratio for this run (the NBM step wrote no index for it: outside NBM's US and Alaska grids, before 2023, past f264, or not run)".into());
        }
        if started.elapsed() >= limit {
            return Err(format!("no NBM snow ratio for this time (the NBM step was still running after {} s)", limit.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// The index step whose period (start, end] holds `valid`: its plane file.
pub fn step_file(index: &serde_json::Value, valid: i64) -> Option<(u64, String)> {
    index["steps"].as_array()?.iter().find_map(|step| {
        let (start, end, file) =
            (step["period_start_unix"].as_i64()?, step["period_end_unix"].as_i64()?, step["file"].as_str()?);
        (start < valid && valid <= end).then(|| (step["lead"].as_u64().unwrap_or(0), file.to_string()))
    })
}

/// The ratio at every column of the frame of `history` valid at `valid` (Unix seconds), or why there is none.
pub fn plane(history: &Path, valid: i64, nx: usize, ny: usize, lat: &[f64], lon: &[f64]) -> Result<Vec<f32>, String> {
    let dir = folder(history);
    let key = grid_key(nx, ny, lat, lon);
    let index = index(&dir, &key)?;
    if index["schema"].as_str() != Some(INDEX_SCHEMA) {
        return Err(format!("{}: not an NBM step index", dir.display()));
    }
    let choice = &index["choice"];
    let cycle = choice["cycle"].as_str().unwrap_or("?");
    if choice["grid"].as_str() != Some(key.as_str()) {
        return Err(format!("the NBM step's ratio is for another grid than this frame's (NBM {cycle})"));
    }
    let (lead, file) =
        step_file(&index, valid).ok_or_else(|| format!("this time is outside the NBM {cycle} steps the run's NBM step wrote"))?;
    let path = dir.join(&file);
    let raw = std::fs::read(&path).map_err(|_| format!("NBM {cycle} f{lead:03}'s ratio plane is missing ({file})"))?;
    if raw.len() != nx * ny * 4 {
        return Err(format!("{}: {} bytes for {} cells", path.display(), raw.len(), nx * ny));
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .map(|v| if v.is_finite() && v >= VALID.0 && v <= VALID.1 { v } else { f32::NAN })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The breakage (24 Nov 2026): this reader looked for planes under a name and folder variable the
    /// shipping NBM step does not write, so every real run's NBM columns were empty. It reads the step's own index and
    /// files, and the step whose period holds the time, whatever lead the cycle published (f038 of a cycle that carries
    /// SNOWLR hourly only to f036).
    #[test]
    fn the_box_steps_index_and_planes_are_read() {
        let dir = std::env::temp_dir().join(format!("rw-soundings-nbm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (nx, ny) = (3usize, 2usize);
        let lat = vec![38.0, 38.0, 38.0, 38.1, 38.1, 38.1];
        let lon = vec![-95.0, -94.9, -94.8, -95.0, -94.9, -94.8];
        let key = grid_key(nx, ny, &lat, &lon);
        let cycle = 1_736_082_000i64; // 2025-01-05 13Z
        let mut steps = Vec::new();
        for (lead, previous, value) in [(36i64, 35i64, 12.0f32), (38, 36, 15.5)] {
            let file = format!("snowlr_2025010513_co_f{lead:03}_{key}.f32");
            let mut plane = vec![value; nx * ny];
            plane[1] = f32::NAN;
            plane[2] = 250.0; // outside the valid range: missing
            std::fs::write(dir.join(&file), plane.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            steps.push(serde_json::json!({"lead": lead, "period_start_unix": cycle + previous * 3600,
                "period_end_unix": cycle + lead * 3600, "file": file}));
        }
        let index = serde_json::json!({"schema": INDEX_SCHEMA, "ny": ny, "nx": nx, "steps": steps,
            "choice": {"cycle": "2025010513", "domain": "co", "grid": key}});
        std::fs::write(dir.join(INDEX_FILE), serde_json::to_vec(&index).unwrap()).unwrap();
        // SAFETY: tests in this module run on one thread; the variable is this test's own.
        unsafe { std::env::set_var(DIR_ENV, &dir) };
        let history = Path::new("/nowhere/wrfout_d01_2025-01-07_02:00:00");
        let v = plane(history, cycle + 37 * 3600, nx, ny, &lat, &lon).unwrap();
        assert_eq!(v[0], 15.5, "f037 takes the cycle's next step, f038");
        assert!(v[1].is_nan() && v[2].is_nan());
        assert_eq!(plane(history, cycle + 36 * 3600, nx, ny, &lat, &lon).unwrap()[0], 12.0);
        let outside = plane(history, cycle + 39 * 3600, nx, ny, &lat, &lon).unwrap_err();
        assert!(outside.contains("outside the NBM 2025010513 steps"), "{outside}");
        let other = plane(history, cycle + 37 * 3600, nx, ny, &lat, &[0.0; 6]).unwrap_err();
        assert!(other.contains("another grid"), "{other}");
        // No index and no step running: one line, at once.
        std::fs::remove_file(dir.join(INDEX_FILE)).unwrap();
        let none = plane(history, cycle + 37 * 3600, nx, ny, &lat, &lon).unwrap_err();
        assert!(none.starts_with("no NBM snow ratio for this run"), "{none}");
        // The step still running: the frame waits for its index, then reads it.
        std::fs::write(dir.join(PENDING), "0\n").unwrap();
        let writer = {
            let dir = dir.clone();
            let index = index.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(800));
                std::fs::write(dir.join(INDEX_FILE), serde_json::to_vec(&index).unwrap()).unwrap();
                std::fs::remove_file(dir.join(PENDING)).unwrap();
            })
        };
        assert_eq!(plane(history, cycle + 37 * 3600, nx, ny, &lat, &lon).unwrap()[0], 15.5);
        writer.join().unwrap();
        // A nested run's folder: this grid's own index wins over the folder's (another domain's).
        let mut own = index.clone();
        own["steps"][1]["file"] = own["steps"][0]["file"].clone();
        std::fs::write(dir.join(format!("snowlr_index-{key}.json")), serde_json::to_vec(&own).unwrap()).unwrap();
        assert_eq!(plane(history, cycle + 37 * 3600, nx, ny, &lat, &lon).unwrap()[0], 12.0);
        unsafe { std::env::remove_var(DIR_ENV) };
        let _ = std::fs::remove_dir_all(&dir);
    }
}
