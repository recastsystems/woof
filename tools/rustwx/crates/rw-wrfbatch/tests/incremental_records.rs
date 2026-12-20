//! An incremental store's per-frame record names that frame's own variables and notes, however the import's frame
//! lanes fall, so a catalog that names every frame so far and one new frame costs the same at every hour.
//!
//! WHAT BREAKAGE THIS PREVENTS (gpuwm-hex 0.7.8 zoom globe, 18 Dec 2026): each new frame's
//! record took its whole lane's lists, which held the earlier frames' records read back, so once a lane held several
//! frames every record was about the sum of the ones before it.  The live windowed catalog read them all back each
//! hour: its peak held at 0.2-0.7 GiB to F044, then doubled every hour to 116 GiB and the host ran out of memory.
mod stored_plane_fixture;

use std::path::{Path, PathBuf};
use std::process::Command;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch() -> Scratch {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("incremental-records-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    Scratch(dir)
}

/// Two CPUs this process may run on, for `taskset`: the first two of its allowed list (Linux), if `taskset` is there
/// and takes them.
fn two_cpus() -> Option<String> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let allowed = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?.trim().to_string();
    let mut cpus = Vec::new();
    for part in allowed.split(',') {
        let (lo, hi) = part.split_once('-').unwrap_or((part, part));
        let (lo, hi): (usize, usize) = (lo.trim().parse().ok()?, hi.trim().parse().ok()?);
        cpus.extend((lo..=hi).take(2));
        if cpus.len() >= 2 {
            break;
        }
    }
    let list = format!("{},{}", cpus.first()?, cpus.get(1)?);
    let works = Command::new("taskset").args(["-c", &list, "true"]).status().is_ok_and(|s| s.success());
    works.then_some(list)
}

/// The live windowed catalog over `inputs` into `store`, on `cpus` when given.
fn catalog(root: &Path, store: &Path, inputs: &[PathBuf], cpus: Option<&str>) {
    let renderer = env!("CARGO_BIN_EXE_rw_wrfbatch");
    let mut command = match cpus {
        Some(list) => {
            let mut command = Command::new("taskset");
            command.args(["-c", list, renderer]);
            command
        }
        None => Command::new(renderer),
    };
    let output = command
        .arg("--store-root")
        .arg(store)
        .arg("--out-dir")
        .arg(store)
        .arg("--list-products")
        .arg("--save-import")
        .arg(root.join("series-import.json"))
        .args(["--products", "qpf_1h,qpf_6h"])
        .args(inputs)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RW_SOURCE_CACHE_DIR", "off")
        .env("RUSTWX_INCREMENTAL_IMPORT", "1")
        .env_remove("RUSTWX_INCREMENTAL_RUN")
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

/// Every frame record of the store's one run: (file name, variables, notes, bytes).
fn records(store: &Path) -> Vec<(String, Vec<String>, Vec<String>, u64)> {
    let runs: Vec<PathBuf> = std::fs::read_dir(store.join("wrf"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(runs.len(), 1, "one incremental run: {runs:?}");
    let mut rows = Vec::new();
    for entry in std::fs::read_dir(&runs[0]).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if !(name.starts_with("frame-source-") && name.ends_with(".json")) {
            continue;
        }
        let record: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let list = |key: &str| -> Vec<String> {
            record[key].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect()
        };
        rows.push((name, list("variables"), list("notes"), std::fs::metadata(&path).unwrap().len()));
    }
    rows.sort();
    rows
}

#[test]
fn each_frame_record_names_its_own_variables_as_the_series_grows() {
    let scratch = scratch();
    // The import splits a call's frames into at most one lane per CPU it may use; the records bloated once a lane
    // held several frames.  On two CPUs eight frames do that; with no way to pin, more frames than CPUs do.
    let cpus = two_cpus();
    let lane_cpus = match cpus {
        Some(_) => 2,
        None => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    };
    let frame_count = (lane_cpus * 3).max(8) as i64;
    let frames: Vec<PathBuf> = (0..frame_count)
        .map(|hour| stored_plane_fixture::write_rain_frame(&scratch.0, hour * 3600, 1.5 * hour as f32))
        .collect();
    let store = scratch.0.join("import-store");
    // The first frame imported alone: what one frame's record names.
    catalog(&scratch.0, &store, &frames[..1], cpus.as_deref());
    let first = records(&store);
    assert_eq!(first.len(), 1);
    let (_, own_vars, own_notes, own_bytes) = first[0].clone();
    assert!(!own_vars.is_empty());
    // One new frame a call, every frame so far named, as the live windowed catalog asks.
    for count in 2..=frames.len() {
        catalog(&scratch.0, &store, &frames[..count], cpus.as_deref());
        let rows = records(&store);
        assert_eq!(rows.len(), count, "one record per frame");
        for (name, vars, notes, bytes) in &rows {
            assert_eq!(vars, &own_vars, "{name} after {count} frames names other frames' variables");
            assert_eq!(notes, &own_notes, "{name} after {count} frames names other frames' notes");
            assert!(*bytes <= own_bytes + 64, "{name} after {count} frames is {bytes} bytes against {own_bytes}");
        }
    }
}
