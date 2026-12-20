//! A run difference of a composite map subtracts the product's own field.
//!
//! WHAT BREAKAGE THIS PREVENTS: `MSLP / 10m Winds` and the isobaric
//! `Height / Winds` maps fill the companion wind speed under their pressure
//! or height contours, and their difference took the drawn fill.  A run with
//! its pressure raised drew "MSLP difference (kt)" with no differing cell
//! (60 km hex frame, PSFC + 300 Pa: 0 cells against 2,204 for var:mslp).
//! Here run A's base pressure is 300 Pa higher, its geopotential 10 m
//! higher and its 2 m temperature 2 K higher, and its winds are run B's.
mod stored_plane_fixture;

use std::path::{Path, PathBuf};
use std::process::Command;

use netcdf_writer::{NcPatcher, VarData};
use stored_plane_fixture::{NX, NY, NZ};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run A: run B's frame with the pressure, height and 2 m temperature raised.
fn raised(b: &Path, dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let target = dir.join(b.file_name().unwrap());
    let cells = NX * NY;
    let mut patch = NcPatcher::open(b, &target).unwrap();
    let base_pressure: Vec<f32> = (0..NZ)
        .flat_map(|level| std::iter::repeat_n(stored_plane_fixture::pressure_pa(level) as f32 + 300.0, cells))
        .collect();
    patch.put("PB", Some(0), VarData::F32(&base_pressure)).unwrap();
    patch.put("PH", Some(0), VarData::F32(&vec![9.80665 * 10.0; cells * (NZ + 1)])).unwrap();
    let t2: Vec<f32> = (0..NY)
        .flat_map(|y| (0..NX).map(move |x| 297.0 + 0.1 * (x + y) as f32))
        .collect();
    patch.put("T2", Some(0), VarData::F32(&t2)).unwrap();
    patch.finish().unwrap()
}

/// `(units, differing cells)` of the product's DIFFERENCE line.
fn difference_of(stdout: &str, product: &str) -> (String, usize) {
    let line = stdout
        .lines()
        .find(|line| {
            line.starts_with("DIFFERENCE ")
                && line.split_whitespace().nth(1).is_some_and(|key| key.ends_with(product))
        })
        .unwrap_or_else(|| panic!("no DIFFERENCE line for {product}:\n{stdout}"));
    let token = |name: &str| {
        line.split_whitespace()
            .find_map(|token| token.strip_prefix(&format!("{name}=")))
            .unwrap_or_else(|| panic!("{name} missing: {line}"))
            .to_string()
    };
    (token("units"), token("differing_cells").parse().unwrap())
}

#[test]
fn a_composite_with_a_companion_wind_fill_differences_its_own_field() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = Scratch(std::env::temp_dir().join(format!("rw-difference-composites-{}-{stamp}", std::process::id())));
    std::fs::create_dir_all(root.0.join("b")).unwrap();
    let b = stored_plane_fixture::write(&root.0.join("b"));
    let a = raised(&b, &root.0.join("a"));
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args([
            "--products",
            "mslp_10m_winds,850mb_height_winds,2m_temperature,10m_wind_speed_and_direction",
            "--width",
            "480",
            "--height",
            "360",
        ])
        .arg("--store-root")
        .arg(root.0.join("store"))
        .arg("--out-dir")
        .arg(root.0.join("out"))
        .arg("--diff-against")
        .arg(&b)
        .arg(&a)
        .env("GPUWM_NO_LOCAL_GPU", "1")
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .env("RUSTWX_BATCH_RENDER_THREADS", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "stdout={stdout}\nstderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    // The pressure and the height maps difference the pressure and the height.
    let (units, differing) = difference_of(&stdout, "mslp_10m_winds");
    assert_eq!(units, "hPa", "{stdout}");
    assert!(differing > 0, "{stdout}");
    let (units, differing) = difference_of(&stdout, "850mb_height_winds");
    assert_ne!(units, "kt", "{stdout}");
    assert!(differing > 0, "{stdout}");
    // A plain fill is differenced as before, and a wind map still differences
    // the wind, which the two runs share.
    let (units, differing) = difference_of(&stdout, "2m_temperature");
    assert_eq!(units, "°F", "{stdout}");
    assert!(differing > 0, "{stdout}");
    let (units, differing) = difference_of(&stdout, "10m_wind_speed_and_direction");
    assert_eq!(units, "kt", "{stdout}");
    assert_eq!(differing, 0, "{stdout}");
}
