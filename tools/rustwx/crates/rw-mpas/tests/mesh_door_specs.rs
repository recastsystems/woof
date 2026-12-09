//! The engine's `rw_mpas_mesh` against the three graded requests the gpuwm-hex
//! doors make by default, and against words it does not know.
//!
//! THE DEFECT: the engine's generator had no `--geometry` and its parser kept
//! any `--key value`, looking up only the keys it knew. Given a door's
//! `--geometry 2 --rings keep` it dropped both words and built the request as
//! geometry 1, whose halving ladder refuses a one-ramp spec ("the requested
//! gradient (83.29% per cell) ... band about 1.1 cells"). So all three door
//! requests below were refused by the 3.0.8 and 3.0.9 generators, while the
//! generator bundled in the hex wheel (built from the unmerged geometry-2
//! branch) built them. These tests build them with the engine's own binary
//! and hold the parser to refusing a word it does not read, by name.
//!
//! The specs are the doors' own, written by gpuwm-hex 0.7.1's planner
//! (`mesh_ask.expand`) for: the California 3 km benchmark request
//! (`--point 34.0,-118.3 --fine-dx-m 3000 --radius-km 324 --background-km 96`),
//! the point-HRRR example (937.5 m to 120 km) and the manual's 10 km on 80 km.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const SPECS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/mesh_door_specs");

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rw-mpas-door-specs-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch folder");
    dir
}

fn run(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rw_mpas_mesh")).args(args).output().expect("rw_mpas_mesh ran");
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// Build one door spec with the doors' words and read the receipt.
fn build_door_spec(file: &str) -> Value {
    let spec = Path::new(SPECS).join(file);
    let dir = scratch(file.trim_end_matches(".json"));
    let grid = dir.join("grid.nc");
    let receipt = dir.join("receipt.json");
    let (ok, _, stderr) = run(&[
        "--spec", spec.to_str().unwrap(),
        "--out", grid.to_str().unwrap(),
        "--receipt", receipt.to_str().unwrap(),
        "--clobber",
        "--geometry", "2", "--rings", "keep",
    ]);
    assert!(ok, "{file} with the doors' words --geometry 2 --rings keep was refused: {stderr}");
    let made: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    made
}

fn cells(made: &Value) -> f64 {
    made["emitted"]["n_cells"].as_f64().expect("emitted.n_cells")
}

/// California, 3 km out to 324 km with a 54 km transition, on 96 km: the
/// request box leg h4 ran. The hex wheel's generator built it at 136,642 cells.
#[test]
fn the_california_3km_door_request_builds() {
    let made = build_door_spec("california-3km-on-96km.json");
    let n = cells(&made);
    eprintln!("california 3 km on 96 km: {n} cells");
    assert!((n / 136_642.0 - 1.0).abs() < 0.02, "built {n} cells; the hex wheel's generator built 136,642");
    assert_eq!(made["receipt"]["mesh"]["well_centredness"]["obtuse_triangles"], 0);
}

/// The point-HRRR example: 937.5 m out to 100 km, on 120 km.
#[test]
fn the_hrrr_937m_door_request_builds() {
    let made = build_door_spec("hrrr-937m-on-120km.json");
    eprintln!("hrrr 937.5 m on 120 km: {} cells", cells(&made));
    assert_eq!(made["receipt"]["mesh"]["well_centredness"]["obtuse_triangles"], 0);
}

/// The manual's example: 10 km out to 800 km over Missouri, on 80 km.
#[test]
fn the_10km_on_80km_door_request_builds() {
    let made = build_door_spec("missouri-10km-on-80km.json");
    eprintln!("10 km on 80 km: {} cells", cells(&made));
    assert_eq!(made["receipt"]["mesh"]["well_centredness"]["obtuse_triangles"], 0);
}

/// A word the binary does not read is refused before any work, by name. Before
/// this, `--geometery 2` (or `--geometry 2` given to a build without it) was
/// kept, never looked up, and the mesh built as if it had not been said.
#[test]
fn an_unknown_option_is_refused_by_name() {
    let dir = scratch("unknown");
    let grid = dir.join("grid.nc");
    for word in ["--geometery", "--ring", "--frobnicate"] {
        let (ok, _, stderr) = run(&["--background-km", "480", "--out", grid.to_str().unwrap(), word, "2"]);
        assert!(!ok, "{word} was accepted");
        assert!(stderr.contains(&format!("does not know the option {word}")), "{word}: {stderr}");
        assert!(!grid.exists(), "{word}: a grid was written before the refusal");
    }
    // A bare unknown word at the end is named too, not reported as a missing value.
    let (ok, _, stderr) = run(&["--background-km", "480", "--out", grid.to_str().unwrap(), "--overwrite"]);
    assert!(!ok);
    assert!(stderr.contains("does not know the option --overwrite"), "{stderr}");
    // Every word a door sends is still read.
    let (ok, _, stderr) = run(&["--background-km", "480", "--dry-run", "--geometry", "2", "--rings", "keep", "--ramp-onset", "1"]);
    assert!(ok, "the doors' words were refused: {stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The list of known options and the words the binary reads are one list: a
/// new reader with no entry would be refused at the door, an entry with no
/// reader would be accepted and ignored.
#[test]
fn the_option_list_is_every_word_the_binary_reads() {
    let source = include_str!("../src/bin/rw_mpas_mesh.rs");
    let start = source.find("pub const KNOWN_OPTIONS").expect("KNOWN_OPTIONS");
    let body = &source[start..];
    let body = &body[body.find('[').unwrap() + 1..];
    let body = &body[body.find('[').unwrap() + 1..body.find("];").unwrap()];
    let known: std::collections::BTreeSet<String> =
        body.split(',').map(|w| w.trim().trim_matches('"').to_string()).filter(|w| !w.is_empty()).collect();
    let mut read = std::collections::BTreeSet::new();
    for opener in ["get(\"", "flag(\"", ">(\"", "number(\""] {
        let mut rest = source;
        while let Some(at) = rest.find(opener) {
            rest = &rest[at + opener.len()..];
            let word = &rest[..rest.find('"').unwrap()];
            if word.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') && !word.is_empty() {
                read.insert(word.to_string());
            }
        }
    }
    // Read from argv before the parser runs.
    read.insert("list-cards".to_string());
    for word in &read {
        assert!(known.contains(word), "the binary reads --{word} but KNOWN_OPTIONS would refuse it");
    }
    for word in &known {
        assert!(read.contains(word), "KNOWN_OPTIONS accepts --{word} but nothing reads it");
    }
}
