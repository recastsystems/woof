//! `--list-products` of the whole plan imports a column sample of its frames
//! (`wrf_core::file::ColumnSample`) into a store of its own, and lists exactly
//! what an import of the whole grid lists.
//!
//! WHAT BREAKAGE THIS PREVENTS: the listing imported every plane of the whole
//! grid to say which products a frame can draw (25 s and 200 CPU-s for one
//! 560x557x59 hex frame, 36-44 s for two), and the sampled import that replaced
//! it must not change one row of the answer, nor leave a sampled run where a
//! render could find it.
mod stored_plane_fixture;

use std::path::{Path, PathBuf};
use std::process::Command;

use wrf_core::file::ColumnSample;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("list-sample-{tag}-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    Scratch(dir)
}

/// `(stdout, stderr)` of one listing into `<root>/store-<tag>`.
fn list(root: &Path, tag: &str, inputs: &[PathBuf], env: &[(&str, &str)], extra: &[&str]) -> (String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"));
    command
        .arg("--store-root")
        .arg(root.join(format!("store-{tag}")))
        .arg("--out-dir")
        .arg(root.join(format!("png-{tag}")))
        .arg("--list-products")
        .args(extra)
        .args(inputs)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RW_SOURCE_CACHE_DIR", "off")
        .env_remove("RUSTWX_LIST_FULL_IMPORT")
        .env_remove("RUSTWX_LIST_SAMPLE_POINTS")
        .env_remove("RUSTWX_INCREMENTAL_IMPORT");
    for (name, value) in env {
        command.env(name, value);
    }
    let output = command.output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    (
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

/// What every consumer of the listing reads (woof/rustwx.py `_catalog_listing`,
/// woof/hex/render_door.py): the PRODUCT and CATALOG lines and the deduped
/// generic variables on stderr, in order.
fn listing(stdout: &str, stderr: &str) -> Vec<String> {
    stdout
        .lines()
        .filter(|line| line.starts_with("PRODUCT\t") || line.starts_with("CATALOG "))
        .chain(stderr.lines().filter(|line| line.starts_with("GENERIC_EXCLUDED\t")))
        .map(str::to_string)
        .collect()
}

const SAMPLED: &str = "LIST_SAMPLE importing";

#[test]
fn a_sampled_listing_lists_what_the_whole_grid_lists_and_leaves_no_run() {
    let scratch = scratch("same");
    let frames = [
        stored_plane_fixture::write_rain_frame(&scratch.0, 0, 0.0),
        stored_plane_fixture::write_rain_frame(&scratch.0, 3600, 3.0),
    ];
    for (index, inputs) in [&frames[..1], &frames[..]].into_iter().enumerate() {
        let sampled_tag = format!("sampled-{index}");
        let (sampled_out, sampled_err) =
            list(&scratch.0, &sampled_tag, inputs, &[("RUSTWX_LIST_SAMPLE_POINTS", "6")], &[]);
        assert!(sampled_out.contains(SAMPLED), "the sample did not engage:\n{sampled_out}");
        let (whole_out, whole_err) =
            list(&scratch.0, &format!("whole-{index}"), inputs, &[("RUSTWX_LIST_FULL_IMPORT", "1")], &[]);
        assert!(!whole_out.contains("LIST_SAMPLE"), "the referee sampled:\n{whole_out}");

        let sampled = listing(&sampled_out, &sampled_err);
        let whole = listing(&whole_out, &whole_err);
        assert!(
            whole.iter().filter(|line| line.contains("\trenderable\t")).count() > 20,
            "the referee listed too little to compare:\n{}",
            whole.join("\n")
        );
        assert_eq!(sampled, whole, "{} frame(s): the sampled listing differs", inputs.len());
        // The sampled run was imported into a store of its own and removed:
        // the caller's store holds no run a render could take for the grid.
        assert!(
            !scratch.0.join(format!("store-{sampled_tag}")).join("wrf").exists(),
            "a sampled run was left in the caller's store"
        );
    }
}

#[test]
fn a_listing_whose_import_a_render_reuses_is_not_sampled() {
    let scratch = scratch("whole");
    let frame = stored_plane_fixture::write(&scratch.0);
    let sample = [("RUSTWX_LIST_SAMPLE_POINTS", "6")];
    let saved = scratch.0.join("import.json");
    let saved_arg = saved.to_string_lossy().to_string();
    // `--save-import`: a later render reads that import (woof/hex/render_door.py).
    let (out, _) = list(&scratch.0, "saved", &[frame.clone()], &sample, &["--save-import", &saved_arg]);
    assert!(!out.contains("LIST_SAMPLE"), "--save-import sampled:\n{out}");
    // A named listing imports what its render reads, into the caller's store.
    let (out, _) = list(&scratch.0, "named", &[frame.clone()], &sample, &["--products", "2m_temperature"]);
    assert!(!out.contains("LIST_SAMPLE"), "a named listing sampled:\n{out}");
    // The whole plan is sampled (the case the two above are told apart from).
    let (out, _) = list(&scratch.0, "plan", &[frame], &sample, &[]);
    assert!(out.contains(SAMPLED), "the whole plan was not sampled:\n{out}");
}

#[test]
fn the_sample_keeps_both_edges_and_each_staggered_axis_its_last_point() {
    let sample = ColumnSample::new(560, 557, 561, 558, 64).expect("a grid larger than the sample");
    assert_eq!(sample.dims(), (64, 64, 65, 65));
    assert_eq!(sample.full_cells(), 560 * 557);

    let mass: Vec<usize> = (0..2 * 557 * 560).collect();
    let sampled = sample.sample_planes(&mass, 557, 560).unwrap();
    assert_eq!(sampled.len(), 2 * 64 * 64);
    assert_eq!(sampled[0], 0);
    assert_eq!(sampled[64 * 64 - 1], 557 * 560 - 1, "the last column of the first plane");
    assert_eq!(*sampled.last().unwrap(), 2 * 557 * 560 - 1);

    let west_east_stag: Vec<usize> = (0..557 * 561).collect();
    let sampled = sample.sample_planes(&west_east_stag, 557, 561).unwrap();
    assert_eq!(sampled.len(), 64 * 65);
    assert_eq!(*sampled.last().unwrap(), 557 * 561 - 1);

    assert_eq!(sample.sample_shape(&[1, 59, 557, 560]), vec![1, 59, 64, 64]);
    assert_eq!(sample.sample_shape(&[1, 60, 558, 560]), vec![1, 60, 65, 64]);
    // A profile, a scalar and a plane of another grid are read as they are.
    assert_eq!(sample.sample_shape(&[1, 59]), vec![1, 59]);
    assert!(sample.sample_planes(&[0.0f64; 59 * 9], 59, 9).is_none());
    assert_eq!(sample.sample_dataset(vec![1.0f64, 2.0], &[2]), vec![1.0, 2.0]);

    // A grid no longer than the sample on either axis is read whole.
    assert!(ColumnSample::new(48, 40, 49, 41, 64).is_none());
    // One long axis is sampled and the other read whole.
    let one_axis = ColumnSample::new(200, 40, 201, 41, 64).unwrap();
    assert_eq!(one_axis.dims(), (64, 40, 65, 41));
}
