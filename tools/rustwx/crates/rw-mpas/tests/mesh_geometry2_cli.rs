//! `rw_mpas_mesh --geometry 2` at the command line: what a door calls.
//!
//! The doors plan from `--dry-run` and then build with the same words, so
//! these run the built binary both ways on one small globe and hold the two
//! together, and they read each refusal a caller can meet.

use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rw-mpas-geometry2-cli-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch folder");
    dir
}

/// A 60 km circle of 1,500 km at 38N 92W on a 480 km globe: one region, as a
/// mesh row writes it.
fn spec_file(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("spec.json");
    std::fs::write(
        &path,
        r#"{"name": "geometry 2 cli", "background_km": 480.0, "regions": [
            {"shape": {"kind": "cap", "center_deg": [38.0, -92.0], "radius_km": 1500.0}, "spacing_km": 60.0, "transition_km": 1080.0}]}"#,
    )
    .expect("the spec");
    path
}

fn run(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rw_mpas_mesh")).args(args).output().expect("rw_mpas_mesh ran");
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn dry(spec: &str, words: &[&str]) -> Value {
    let mut args = vec!["--spec", spec, "--dry-run"];
    args.extend_from_slice(words);
    let (ok, stdout, stderr) = run(&args);
    assert!(ok, "dry run {words:?} failed: {stderr}");
    serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("dry run {words:?} did not print JSON ({e}): {stdout}"))
}

/// THE DEFECT: the dry run sized geometry 2 under geometry 1's field. With
/// the word it says geometry 2, counts the ramp, and the build that follows
/// with the same words has that many cells and no obtuse triangle.
#[test]
fn the_dry_run_with_the_word_is_the_count_the_build_makes() {
    let dir = scratch("count");
    let spec = spec_file(&dir);
    let spec = spec.to_str().unwrap();
    let plain = dry(spec, &[]);
    assert!(plain.get("geometry").is_none(), "a dry run that names no geometry grew a geometry key");
    let ramp = dry(spec, &["--geometry", "2"]);
    assert_eq!(ramp["geometry"], 2);
    assert_eq!(ramp["dry_run"], true);
    assert_eq!(ramp["ramp"]["regions_asked"], 1);
    let planned = ramp["predicted_cells"].as_f64().expect("predicted_cells");
    assert!(planned > plain["predicted_cells"].as_f64().unwrap() * 1.02, "the ramp's count is not above the steps' count");
    // Rows send --rings keep; on one region it changes nothing.
    assert_eq!(dry(spec, &["--geometry", "2", "--rings", "keep"])["predicted_cells"], ramp["predicted_cells"]);
    // The onset costs cells, and the dry run says so before anything is built.
    let bend = dry(spec, &["--geometry", "2", "--ramp-onset", "1"]);
    let planned_bend = bend["predicted_cells"].as_f64().unwrap();
    assert!(planned_bend > planned * 1.01, "onset 1 planned {planned_bend}, onset 0 planned {planned}");

    for (words, want) in [(vec!["--geometry", "2", "--rings", "keep"], planned), (vec!["--geometry", "2", "--ramp-onset", "1"], planned_bend)] {
        let grid = dir.join("grid.nc");
        let receipt = dir.join("receipt.json");
        let mut args = vec!["--spec", spec, "--out", grid.to_str().unwrap(), "--receipt", receipt.to_str().unwrap(), "--clobber"];
        args.extend_from_slice(&words);
        let (ok, _, stderr) = run(&args);
        assert!(ok, "build {words:?} failed: {stderr}");
        let made: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
        let cells = made["emitted"]["n_cells"].as_f64().expect("emitted.n_cells");
        eprintln!("{words:?}: {want} planned, {cells} built");
        assert!((cells / want - 1.0).abs() < 0.02, "{words:?}: planned {want}, built {cells}");
        assert_eq!(made["receipt"]["mesh"]["well_centredness"]["obtuse_triangles"], 0, "{words:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// THE DEFECT (mesh-studio fold, 2026-11-29): the dry run under geometry 2
/// printed no `region_attainment`, and the build's receipt read it off
/// version 1's blend. On the studio's real spec, with the words its build ran
/// with, the plan now prints the row, read on the ramp: every region met, at
/// the spacing the built grid delivered (medians 2.246 / 3.006 / 2.986 km).
/// The geometry-1 plan keeps its own row.
#[test]
fn the_dry_run_under_geometry_2_prints_the_ramps_attainment() {
    let spec = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/mesh_geometry2_attainment/mesh_studio_active.json");
    let plan = dry(spec, &["--geometry", "2", "--rings", "keep"]);
    let rows = plan["region_attainment"].as_array().expect("the geometry-2 plan prints region_attainment");
    assert_eq!(rows.len(), 3);
    for (row, built) in rows.iter().zip([2.246, 3.006, 2.986]) {
        let ratio = row["attained_over_requested"].as_f64().unwrap();
        let km = row["attained_spacing_km"].as_f64().unwrap();
        eprintln!("asked {} km: plan reads {km:.4} km ({ratio:.4}), built median {built} km", row["requested_spacing_km"]);
        assert!(ratio <= 1.0 + row["tolerance"].as_f64().unwrap(), "{row}");
        assert!((km / built - 1.0).abs() < 0.02, "{row}");
    }
    let steps = dry(spec, &[]);
    let rows = steps["region_attainment"].as_array().expect("the geometry-1 plan keeps its row");
    assert!(rows.iter().all(|r| r["attained_over_requested"].as_f64().unwrap() > 1.05), "version 1's blend on this spec reads unmet, as it always did");
}

/// Each refusal says what the word is, what it may be, and what to do.
#[test]
fn each_refusal_is_in_plain_words() {
    let dir = scratch("refusals");
    let spec = spec_file(&dir);
    let spec = spec.to_str().unwrap();
    let cases: [(&[&str], &str); 9] = [
        (&["--geometry", "3"], "--geometry takes 1 or 2, not \"3\""),
        (&["--geometry", "2", "--ramp-onset", "9"], "--ramp-onset is 9; it is the number of transition widths"),
        (&["--geometry", "2", "--ramp-onset", "-1"], "--ramp-onset is -1"),
        (&["--geometry", "2", "--ramp-widths", "0.1"], "--ramp-widths is 0.1; the spacing doubles over that many transition widths"),
        (&["--geometry", "2", "--rings", "some"], "--rings takes ramp or keep, not \"some\""),
        (&["--geometry", "2", "--ramp-shape", "curved"], "--ramp-shape takes factor or linear, not \"curved\""),
        (&["--geometry", "2", "--obtuse", "ignore"], "--obtuse takes refuse or report, not \"ignore\""),
        // A ramp word with no geometry 2 used to be taken and do nothing.
        (&["--ramp-onset", "1"], "--ramp-onset is a word of --geometry 2"),
        (&["--geometry", "1", "--rings", "keep"], "--rings is a word of --geometry 2"),
    ];
    for (words, want) in cases {
        let mut args = vec!["--spec", spec, "--dry-run"];
        args.extend_from_slice(words);
        let (ok, stdout, stderr) = run(&args);
        assert!(!ok, "{words:?} was not refused: {stdout}");
        assert!(stderr.contains(want), "{words:?}: {stderr}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// THE DEFECT (mesh-check's item 7, 2026-11-18): `--fit-spacing yes` under
/// geometry 2 fitted the spec by geometry 1's count. The plan printed the
/// unfitted spec with a scale of 1.0 and a count the build never made, and the
/// build put the asked number of cells over a spec finer than they could
/// carry: on the 3 km Honshu request at 100,000 cells the plan said 125,858,
/// the receipt said 3.063 km and the cells came out 10.4 % coarser than it
/// (delivered over requested, median 1.104). Fitted under the ramp the plan,
/// the receipt and the cells agree.
#[test]
fn fit_spacing_under_geometry_2_fits_the_ramps_count() {
    let dir = scratch("fit");
    let spec = spec_file(&dir);
    let spec = spec.to_str().unwrap();
    let need = dry(spec, &["--geometry", "2"])["predicted_cells"].as_f64().unwrap();
    // Fewer cells than the ramp needs: the spec must coarsen to fit them.
    let cells = ((need * 0.8).round() as usize).to_string();
    let words = ["--geometry", "2", "--cells", cells.as_str(), "--fit-spacing", "yes"];
    let plan = dry(spec, &words);
    let scale = plan["spec_scale_applied"].as_f64().unwrap();
    let planned = plan["predicted_cells"].as_f64().unwrap();
    let want: f64 = cells.parse().unwrap();
    assert!(scale > 1.05, "fitting 80 % of the ramp's cells must coarsen the spec, scale {scale}");
    assert!((planned / want - 1.0).abs() < 0.002, "the plan counts {planned} for {want} asked");
    let grid = dir.join("grid.nc");
    let receipt = dir.join("receipt.json");
    let mut args = vec!["--spec", spec, "--out", grid.to_str().unwrap(), "--receipt", receipt.to_str().unwrap(), "--clobber"];
    args.extend_from_slice(&words);
    let (ok, _, stderr) = run(&args);
    assert!(ok, "build {words:?} failed: {stderr}");
    let made: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    let built = made["emitted"]["n_cells"].as_f64().unwrap();
    let r = &made["receipt"];
    let median = r["delivered_over_requested_median"].as_f64().unwrap();
    eprintln!("fit {want}: planned {planned} at scale {scale:.4}, built {built}, delivered/requested median {median:.4}");
    assert!((built / planned - 1.0).abs() < 0.004, "planned {planned}, built {built}");
    assert!((r["spec_scale_applied"].as_f64().unwrap() - scale).abs() < 1e-9, "the build fitted a different scale from the plan");
    assert!((median - 1.0).abs() < 0.03, "the cells are {median:.3} of the spec the receipt reports");
    assert_eq!(r["mesh"]["well_centredness"]["obtuse_triangles"], 0);
    let _ = std::fs::remove_dir_all(&dir);
}
