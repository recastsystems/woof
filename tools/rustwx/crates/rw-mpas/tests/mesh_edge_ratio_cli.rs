//! `--edge-ratio-floor` through the binary: the default repairs a graded mesh,
//! leaves a mesh that needs nothing the same file, and repairs a grid that
//! already exists when it is asked to.

use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rw-mpas-edge-ratio-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch");
    dir
}

fn run(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rw_mpas_mesh")).args(args).output().expect("run rw_mpas_mesh");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn build(args: &[&str]) -> String {
    let (ok, stdout, stderr) = run(args);
    assert!(ok, "{args:?}: {stderr}");
    stdout
}

/// The smallest dvEdge/dcEdge and the cell count, read from the file.
fn read(grid: &Path) -> (f64, usize) {
    let f = netcrust::File::open(grid).expect("open the grid");
    let (dc, dv) = (f.read_f64("dcEdge").unwrap(), f.read_f64("dvEdge").unwrap());
    let q = dc.iter().zip(&dv).map(|(c, v)| v / c).fold(f64::INFINITY, f64::min);
    (q, f.read_f64("xCell").unwrap().len())
}

/// The EDGERATIO line: before, after, floor, edges before, after, cells moved.
fn quality(stdout: &str) -> Vec<f64> {
    let line = stdout.lines().find(|l| l.starts_with("EDGERATIO\t")).expect("the quality line");
    line.split('\t').skip(1).map(|w| w.parse().expect("a number")).collect()
}

#[test]
fn a_graded_grid_is_repaired_by_default_and_an_existing_one_on_request() {
    let dir = scratch("graded");
    let spec = dir.join("spec.json");
    std::fs::write(
        &spec,
        r#"{"background_km": 480.0, "regions": [{"shape": {"kind": "cap", "center_deg": [38.5, -97.5], "radius_km": 2050.0}, "spacing_km": 60.0, "transition_km": 1800.0}]}"#,
    )
    .unwrap();
    let (spec, at) = (spec.to_str().unwrap(), |n: &str| dir.join(n).to_str().unwrap().to_string());
    let (old, new, plain, fixed) = (at("old.nc"), at("new.nc"), at("plain.nc"), at("fixed.nc"));

    // THE DEFECT: with the stage off the ladder stops near 0.04.
    let out = build(&["--spec", spec, "--out", &old, "--edge-ratio-floor", "0"]);
    assert!(!out.contains("EDGERATIO"), "the stage ran though it was off");
    let (q_old, n_old) = read(Path::new(&old));
    assert!(q_old < 0.08, "{q_old}");

    // The default repairs it, and says what it was and what it is.
    let out = build(&["--spec", spec, "--out", &new]);
    let (q_new, n_new) = read(Path::new(&new));
    assert!(q_new >= 0.15 && n_new == n_old, "{q_new} on {n_new} cells");
    let line = quality(&out);
    assert!((line[0] - q_old).abs() < 1e-4 && (line[1] - q_new).abs() < 1e-4, "{line:?}");
    assert!(line[3] > 0.0 && line[4] == 0.0 && line[5] > 0.0, "{line:?}");

    // A grid that already exists: rebuilt as it is unless the floor is named.
    build(&["--from-centres", &old, "--out", &plain]);
    assert!((read(Path::new(&plain)).0 - q_old).abs() < 1e-12);
    let out = build(&["--from-centres", &old, "--out", &fixed, "--edge-ratio-floor", "0.15"]);
    let (q_fixed, n_fixed) = read(Path::new(&fixed));
    assert!(q_fixed >= 0.15 && n_fixed == n_old, "{q_fixed}");
    assert!(quality(&out)[5] < 0.25 * n_old as f64);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A mesh with no edge under the floor is the same file with the stage on.
#[test]
fn a_uniform_grid_is_the_same_file_with_the_stage_on_and_off() {
    let dir = scratch("uniform");
    let at = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let (on, off) = (at("on.nc"), at("off.nc"));
    let out = build(&["--background-km", "480", "--out", &on]);
    assert_eq!(quality(&out)[5], 0.0);
    build(&["--background-km", "480", "--out", &off, "--edge-ratio-floor", "0"]);
    assert!(std::fs::read(&on).unwrap() == std::fs::read(&off).unwrap(), "the stage changed a file it did not repair");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_floor_no_mesh_can_have_is_refused_before_any_work() {
    for floor in ["0.5", "-0.1", "NaN"] {
        let (ok, _, stderr) = run(&["--background-km", "480", "--out", "never.nc", "--edge-ratio-floor", floor]);
        assert!(!ok && stderr.contains("twelve pentagons"), "{floor}: {stderr}");
    }
    let (ok, _, stderr) =
        run(&["--cull-parent", "p.nc", "--region", "r.json", "--out", "never.nc", "--edge-ratio-floor", "0.15"]);
    assert!(!ok && stderr.contains("--edge-ratio-floor"), "{stderr}");
}
