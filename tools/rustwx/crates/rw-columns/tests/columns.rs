//! The column companion against the level planes, on a small run folder written here with the level planes' own
//! encoder (`rw_mpas::keep::levels`): the round trip at codes 0, 1, linear and log10 across block edges and the last
//! short block; the header and block table inside the first read at the real run's size; a killed hour never listed;
//! the values the reader gives are the planes' values bit for bit.

use std::path::{Path, PathBuf};

use rw_columns::read::{ColumnFile, Run};
use rw_columns::wcx::{block_count, file_bytes, header_needs};
use rw_columns::{BLOCK_CELLS, FIRST_READ};
use rw_mpas::keep::levels::{encode_codes, plane_path, read_wcp, wcp_bytes, Delta, PlaneCoding};
use serde_json::{json, Value};

fn scratch(name: &str) -> PathBuf {
    let base = std::env::var_os("CARGO_TARGET_TMPDIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let p = base.join(format!("rw-columns-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn sha(bytes: &[u8]) -> String {
    rw_columns::read::sha256_hex(bytes)
}

const CELLS: usize = 2 * BLOCK_CELLS + 77;
const LEVELS: usize = 6;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

/// The codes of a field and level: no value, clear, the extremes, and a smooth field with noise.
fn plane(field: usize, k: usize, hour: u32) -> Vec<u16> {
    let mut s = (field * 1000 + k * 10 + hour as usize) as u64;
    (0..CELLS)
        .map(|i| match (i + k) % 211 {
            0 => 0,
            1 => 1,
            2 => 65535,
            3 => 2,
            _ => (30000 + (i as i64 * 7 - k as i64 * 300) % 20000 + (lcg(&mut s) % 9) as i64) as u16,
        })
        .collect()
}

/// A run folder with level planes for two fields (a linear one and a log one) and the hours given.
fn run_folder(name: &str, hours: &[u32]) -> PathBuf {
    let root = scratch(name);
    let wcc = b"WCC1 test cells: hashed, never parsed by the writer".to_vec();
    std::fs::write(root.join("cells.wcc"), &wcc).unwrap();
    let fields = [("temperature", PlaneCoding::Linear { lo: 180.0, step: 0.05 }), ("qv", PlaneCoding::Log10 { lo: -9.0, step: 2e-4, floor: 1e-9 })];
    for &hour in hours {
        for (f, (id, coding)) in fields.iter().enumerate() {
            for k in 1..=LEVELS {
                let codes = plane(f, k, hour);
                let header = json!({"field": id, "grid": "full", "level": k, "hour": hour, "cells": CELLS, "order": "cells.wcc",
                                    "units": "K", "coding": coding.to_json()});
                let p = plane_path(&root, id, k, hour);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(&p, wcp_bytes(&header, &encode_codes(&codes, Delta::Word, 6))).unwrap();
            }
        }
        std::fs::create_dir_all(root.join("levels/hours")).unwrap();
        std::fs::write(root.join(format!("levels/hours/{hour:03}.json")), json!({"hour": hour}).to_string()).unwrap();
    }
    let index = json!({
        "schema": "woof-wxlevels/1", "cells": CELLS, "cellsSha256": sha(&wcc), "hours": [0, 1, 2], "forecastHours": 2,
        "grids": {"full": {"count": LEVELS, "levels": []}},
        "fields": [{"id": "temperature", "grid": "full", "units": "K", "name": "Temperature"},
                   {"id": "qv", "grid": "full", "units": "g/kg", "name": "Water vapour"}],
        "caption": {"start": "2026-11-25T12:00:00Z"},
    });
    std::fs::write(root.join("levels/index.json"), index.to_string()).unwrap();
    // The heights the index needs.
    std::fs::create_dir_all(root.join("columns/static")).unwrap();
    std::fs::write(root.join(rw_columns::ZGRID_FILE), b"").unwrap();
    std::fs::write(root.join("columns/static/zgrid.json"), json!({"fzm": [0.0], "fzp": [0.0], "topM": 45000.0, "bytes": 0}).to_string()).unwrap();
    root
}

fn write(root: &Path, hour: u32) -> Option<Value> {
    rw_columns::write::write_hour(&rw_columns::write::HourOptions {
        root: root.to_path_buf(),
        hour,
        fields: vec!["temperature".into(), "qv".into()],
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn columns_equal_the_planes_code_for_code_and_value_for_value() {
    let root = run_folder("equal", &[0]);
    let marker = write(&root, 0).expect("hour 0 is written");
    assert_eq!(marker["hour"], 0);
    rw_columns::index::write_index(&root, None).unwrap();
    let run = Run::open(&root).unwrap();
    for id in ["temperature", "qv"] {
        let mut f = run.field(id, 0).unwrap();
        assert_eq!(f.header.blocks(), 3, "two whole blocks and a short one");
        let planes: Vec<(Value, Vec<u16>)> =
            (1..=LEVELS).map(|k| read_wcp(&std::fs::read(plane_path(&root, id, k, 0)).unwrap()).unwrap()).collect();
        // Every cell, every level: the codes, and the values through the planes' own decoder.
        let all: Vec<usize> = (0..CELLS).collect();
        let values = f.values(&all).unwrap();
        for p in 0..CELLS {
            let codes = f.codes(p).unwrap();
            for k in 0..LEVELS {
                let (head, plane) = &planes[k];
                assert_eq!(codes[k], plane[p], "{id} cell {p} level {}", k + 1);
                let want = PlaneCoding::from_json(&head["coding"]).unwrap().decode(plane[p]) as f32;
                let got = values[p * LEVELS + k];
                assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "{id} {p} {k}: {got} {want}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_killed_hour_is_never_listed() {
    let root = run_folder("killed", &[0, 1, 2]);
    write(&root, 0).unwrap();
    // Hour 1 killed after its files were moved in but before its marker: no marker, so not whole.
    write(&root, 1).unwrap();
    std::fs::remove_file(root.join("columns/hours/001.json")).unwrap();
    // Hour 2 killed mid-move: the marker is there but one file is short.
    write(&root, 2).unwrap();
    let f = root.join(rw_columns::column_file("qv", 2));
    let bytes = std::fs::read(&f).unwrap();
    std::fs::write(&f, &bytes[..bytes.len() / 2]).unwrap();
    let index = rw_columns::index::write_index(&root, None).unwrap();
    assert_eq!(index["hoursWhole"], json!([0]));
    assert_eq!(index["complete"], json!(false));
    assert!(Run::open(&root).unwrap().field("temperature", 1).is_err(), "an hour not listed is refused by the reader");
    // A lane and a dead worker's claim left behind do not stop the hour being written again.
    std::fs::create_dir_all(root.join("columns/.lanes/columns-001")).unwrap();
    std::fs::write(root.join("columns/.lanes/columns-001.claim"), "999999999\n").unwrap();
    assert!(write(&root, 1).is_some());
    let index = rw_columns::index::write_index(&root, None).unwrap();
    assert_eq!(index["hoursWhole"], json!([0, 1]));
    let _ = std::fs::remove_dir_all(&root);
}

/// Not a test on its own: the live worker `a_live_workers_claim_is_never_taken_over` holds a claim for.
#[test]
#[ignore = "a child process the claim test runs and stops"]
fn held_worker_sleeps() {
    std::thread::sleep(std::time::Duration::from_secs(120));
}

#[test]
fn a_live_workers_claim_is_never_taken_over() {
    // Another process, alive, holds hour 0's claim: the hour is not written (Windows reads the process table; it
    // read every claim as alive before 3.0.8, and a_killed_hour_is_never_listed checks the dead one).
    let root = run_folder("liveclaim", &[0]);
    let mut worker = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "held_worker_sleeps", "--test-threads=1"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    std::fs::create_dir_all(root.join("columns/.lanes")).unwrap();
    std::fs::write(root.join("columns/.lanes/columns-000.claim"), format!("{}\n", worker.id())).unwrap();
    let written = write(&root, 0);
    let _ = worker.kill();
    let _ = worker.wait();
    assert!(written.is_none(), "a live worker's hour is left to it");
    assert!(write(&root, 0).is_some(), "once it has exited, its claim is taken over");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_hour_whose_planes_are_not_whole_is_refused() {
    let root = run_folder("notwhole", &[0]);
    std::fs::remove_file(root.join("levels/hours/000.json")).unwrap();
    let r = rw_columns::write::write_hour(&rw_columns::write::HourOptions { root: root.clone(), hour: 0, ..Default::default() });
    assert!(r.unwrap_err().to_string().contains("not whole"));
    assert!(!root.join("columns/hours").exists());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn another_mesh_cell_file_is_refused() {
    let root = run_folder("mesh", &[0]);
    std::fs::write(root.join("cells.wcc"), b"another mesh").unwrap();
    let r = rw_columns::write::write_hour(&rw_columns::write::HourOptions { root: root.clone(), hour: 0, ..Default::default() });
    assert!(r.unwrap_err().to_string().contains("not the cell file"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_header_and_block_table_fit_the_first_read_at_the_run_size() {
    // The real run: 1,472,532 cells, 128 interfaces (w, the most levels), codings as long as the planes' own.
    let cells = 1_472_532;
    let coding: Vec<Value> = (0..128)
        .map(|k| json!({"type": "log10", "lo": -2.123456789012345 - k as f64 * 1e-3, "step": 0.00020000000000000001, "floor": 1e-9}))
        .collect();
    let header = json!({"field": "reflectivity", "grid": "interface", "levels": 128, "hour": 24, "cells": cells, "order": "cells.wcc",
                        "cellsSha256": "3b83b245".repeat(8), "block": BLOCK_CELLS, "scheme": "lorenzo", "units": "million per kg",
                        "coding": coding});
    let blobs = vec![vec![0u8; 64]; block_count(cells, BLOCK_CELLS)];
    assert!(file_bytes(&header, &blobs).len() > FIRST_READ);
    let bytes = file_bytes(&header, &blobs);
    let need = header_needs(&bytes[..FIRST_READ]).unwrap();
    assert!(need <= FIRST_READ, "header and table need {need} bytes");
    assert!(need > 8 * 1440, "the table is all there: {need}");
}

#[test]
fn a_file_read_from_disk_parses_with_one_read() {
    let root = run_folder("oneread", &[0]);
    write(&root, 0).unwrap();
    let f = ColumnFile::open(&root.join(rw_columns::column_file("temperature", 0))).unwrap();
    assert_eq!(f.reads, 1);
    let _ = std::fs::remove_dir_all(&root);
}
