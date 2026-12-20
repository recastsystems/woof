//! The NBM snow-to-liquid ratio step (`rw_nbm_slr`, `nbm_slr`): a run's
//! settled NBM choice is read, never remade; an interval's ratio is the plane
//! of the index step whose period holds its end; a run NBM does not serve is
//! refused with one line naming the cause and exit 3; the fetch row resolves
//! real files (network, ignored by default).
//!
//! The NBM-ratio snowfall itself (`snow_nbm_window`, the ensemble's
//! `snow_nbm_total`) is the renderer's and is tested beside it.
use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rw_wrfbatch::nbm_slr::{self, NbmChoice, NbmRun, RunGrid};
use std::path::{Path, PathBuf};
use std::process::Command;

mod support;
use support::Scratch;

const NX: usize = 12;
const NY: usize = 9;

/// A first history frame of a run starting at `start` and valid at `label` (WRF's `YYYY-MM-DD_HH:MM:SS`).
fn frame_at(dir: &Path, origin: (f32, f32), start: &str, label: &str) -> PathBuf {
    let mut s = Schema::new(NcFormat::Offset64);
    let time = s.def_dim("Time", 0, true).unwrap();
    let strlen = s.def_dim("DateStrLen", 19, false).unwrap();
    let y = s.def_dim("south_north", NY, false).unwrap();
    let x = s.def_dim("west_east", NX, false).unwrap();
    for n in ["START_DATE", "SIMULATION_START_DATE"] {
        s.put_global_attr(n, AttrValue::Text(start.into())).unwrap();
    }
    s.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![6])).unwrap();
    s.put_global_attr("GRID_ID", AttrValue::Ints(vec![1])).unwrap();
    s.put_global_attr("DX", AttrValue::Floats(vec![3000.])).unwrap();
    let times = s.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let mut ids = Vec::new();
    for (n, u) in [("XLAT", "degree_north"), ("XLONG", "degree_east"), ("SNOWNC", "mm")] {
        let id = s.def_var(n, NcType::Float, &[time, y, x]).unwrap();
        s.put_var_attr(id, "units", AttrValue::Text(u.into())).unwrap();
        ids.push(id);
    }
    let path = dir.join(format!("wrfout_d01_{}", label.replace(':', "_")));
    let mut w = NcWriter::create(&path, s).unwrap();
    w.write_record(0, times, VarData::Char(label.as_bytes())).unwrap();
    let (lat, lon) = coordinates(origin);
    for (id, v) in ids.iter().zip([lat, lon, vec![0.; NX * NY]]) {
        w.write_record(0, *id, VarData::F32(&v)).unwrap();
    }
    w.finish().unwrap();
    path
}

fn coordinates(origin: (f32, f32)) -> (Vec<f32>, Vec<f32>) {
    let lat = (0..NY).flat_map(|j| (0..NX).map(move |_| origin.0 + j as f32 * 0.03)).collect();
    let lon = (0..NY).flat_map(|_| (0..NX).map(move |i| origin.1 + i as f32 * 0.03)).collect();
    (lat, lon)
}

fn choice(cycle: &str, cycle_unix: i64, grid: &RunGrid) -> NbmChoice {
    NbmChoice {
        schema: nbm_slr::CHOICE_SCHEMA.into(),
        cycle: cycle.into(),
        cycle_unix,
        domain: "co".into(),
        domain_label: "CONUS".into(),
        product: "core/co".into(),
        reference_unix: cycle_unix,
        grid: grid.key(),
        covered_cells: NX * NY,
        cells: NX * NY,
        licence: String::new(),
    }
}

fn write_plane(path: &Path, plane: &[f32]) {
    let bytes: Vec<u8> = plane.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap();
}

/// `rw_nbm_slr` run on `frame` for `hours`, with the planes going to `out`
/// and `env` added: (exit code, stdout, stderr).
fn step(frame: &Path, hours: &str, out: &Path, env: &[(&str, &Path)]) -> (Option<i32>, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rw_nbm_slr"));
    command.args(["--frame"]).arg(frame).args(["--hours", hours]).env(nbm_slr::DIR_ENV, out);
    for (name, value) in env {
        command.env(name, value);
    }
    let output = command.output().unwrap();
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The breakage: one run mixing NBM cycles (members, frames or readers each
/// choosing their own), so a total is built from two cycles' ratios.  The
/// choice recorded beside the history is read by every later opener, and an
/// interval's ratio is the plane of the step holding its end; NBM's 0 (warm
/// air) stays 0 and a cell outside NBM's grid stays missing.
#[test]
fn a_recorded_choice_is_read_and_each_interval_takes_its_steps_plane() {
    let s = Scratch::new("nbm-slr", "choice");
    let cells = NX * NY;
    let (lat, lon) = coordinates((44.0, -100.0));
    let grid = RunGrid { lat: &lat, lon: &lon, ny: NY, nx: NX };
    let dir = s.0.join(nbm_slr::SIDECAR_DIR);
    std::fs::create_dir_all(&dir).unwrap();
    let start = 1_767_225_600; // 2026-01-01 00Z
    let choice = choice("2026010100", start, &grid);
    std::fs::write(nbm_slr::choice_path(&dir, &grid.key()), serde_json::to_vec(&choice).unwrap()).unwrap();
    let ratio1: Vec<f32> = (0..cells).map(|i| 8.0 + (i % 7) as f32).collect();
    let mut ratio2: Vec<f32> = (0..cells).map(|i| 20.0 - (i % 4) as f32 * 3.0).collect();
    ratio2[5] = 0.0;
    ratio2[7] = f32::NAN;
    write_plane(&nbm_slr::plane_path(&dir, &choice, 1), &ratio1);
    write_plane(&nbm_slr::plane_path(&dir, &choice, 2), &ratio2);
    let run = NbmRun::open(&s.0, start, start + 3600, &grid).unwrap();
    assert_eq!(run.choice, choice, "the recorded choice is read, never remade");
    let first = run.ratio(start + 3600, &grid).unwrap();
    assert_eq!(first, ratio1);
    let second = run.ratio(start + 5400, &grid).unwrap();
    assert_eq!(second[0], ratio2[0], "an interval ending at f001:30 takes f002");
    assert_eq!(second[5], 0.0, "NBM's zero is a real zero");
    assert!(second[7].is_nan(), "a cell without an NBM ratio stays missing");
    // Another grid is never given this run's planes.
    let other_lon: Vec<f32> = lon.iter().map(|v| v + 0.01).collect();
    let other = RunGrid { lat: &lat, lon: &other_lon, ny: NY, nx: NX };
    assert!(run.ratio(start + 3600, &other).is_err());
    assert_eq!(
        nbm_slr::inputs_title_note(&[s.0.join("wrfout_d01_2026-01-01_02_00_00")]).as_deref(),
        Some("- ratio from NBM 01 Jan 00Z CONUS")
    );
}

/// The breakage: the renderer taking a different NBM step from the one the
/// NBM step chose (the ensemble collectors and point columns read the
/// index): when the step's index is there, an interval's ratio is the plane
/// of the index step whose period holds its end, even at a lead no schedule
/// names (f038 of a cycle that carries SNOWLR hourly only to f036).
#[test]
fn the_ratio_follows_the_steps_index() {
    let s = Scratch::new("nbm-slr", "index");
    let cells = NX * NY;
    let (lat, lon) = coordinates((44.0, -100.0));
    let grid = RunGrid { lat: &lat, lon: &lon, ny: NY, nx: NX };
    let dir = s.0.join(nbm_slr::SIDECAR_DIR);
    std::fs::create_dir_all(&dir).unwrap();
    let cycle = 1_736_082_000; // 2025-01-05 13Z
    let choice = choice("2025010513", cycle, &grid);
    std::fs::write(nbm_slr::choice_path(&dir, &grid.key()), serde_json::to_vec(&choice).unwrap()).unwrap();
    let mut steps = Vec::new();
    for (lead, previous) in [(36u32, 35u32), (38, 36), (41, 38)] {
        let path = nbm_slr::plane_path(&dir, &choice, lead);
        write_plane(&path, &vec![lead as f32; cells]);
        steps.push(nbm_slr::IndexStep {
            lead,
            period_start_unix: cycle + i64::from(previous) * 3600,
            period_end_unix: cycle + i64::from(lead) * 3600,
            file: path.file_name().unwrap().to_string_lossy().into_owned(),
        });
    }
    let index = nbm_slr::NbmIndex { schema: "rw-wrfbatch.nbm-slr-index.v1".into(), choice: choice.clone(), ny: NY, nx: NX, steps };
    std::fs::write(dir.join(nbm_slr::INDEX_FILE), serde_json::to_vec(&index).unwrap()).unwrap();
    let run = NbmRun::open(&s.0, cycle, cycle + 3600, &grid).unwrap();
    let at = |hours: f64| run.ratio(cycle + (hours * 3600.0) as i64, &grid).unwrap()[0];
    assert_eq!(at(36.0), 36.0);
    assert_eq!(at(36.25), 38.0, "an interval ending at f036:15 takes f038, the cycle's next step");
    assert_eq!(at(37.0), 38.0, "f037 is not published by that cycle");
    assert_eq!(at(38.0), 38.0);
    assert_eq!(at(39.0), 41.0);
}

/// The breakage: a run NBM does not cover given some other ratio under the
/// NBM title, or failing its caller with a long trace.  `rw_nbm_slr` refuses
/// it with one line naming the cause, exit 3, writes no index, and fetches
/// nothing (the domains' coarse boxes decide before any transfer).
#[test]
fn the_step_refuses_a_run_outside_conus_and_alaska_in_one_line() {
    let s = Scratch::new("nbm-slr", "outside");
    let frame = frame_at(&s.0, (47.0, 8.0), "2025-01-05_12:00:00", "2025-01-05_12:00:00");
    let out = s.0.join("planes");
    // No fetch tool: a transfer attempt would exit 1, not 3.
    let none = s.0.join("no-rw_fetch");
    let (code, stdout, stderr) = step(&frame, "6", &out, &[(nbm_slr::FETCH_ENV, none.as_path())]);
    assert_eq!(code, Some(3), "{stderr}");
    assert!(stdout.is_empty(), "{stdout}");
    let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines,
        ["rw_nbm_slr: refused: the run's grid lies outside NBM's CONUS and Alaska grids, the only ones NBM publishes SNOWLR for"]
    );
    assert!(!out.join(nbm_slr::INDEX_FILE).exists());
}

/// The breakage: a run from before NBM published SNOWLR (NBM v4.0, before
/// January 2023) given a missing map with no reason, or a later cycle's
/// ratio.  With no cycle in the look-back carrying the record, `rw_nbm_slr`
/// refuses in one line naming the cycles searched, exit 3.  Offline: an
/// empty local mirror (`RUSTWX_NBM_BASE`) answers "absent" for every file,
/// as the bucket does for 2022.
#[test]
fn the_step_refuses_a_cycle_without_snowlr_in_one_line() {
    let s = Scratch::new("nbm-slr", "early");
    let frame = frame_at(&s.0, (38.5, -95.0), "2022-02-03_06:00:00", "2022-02-03_06:00:00");
    let mirror = s.0.join("mirror");
    std::fs::create_dir_all(&mirror).unwrap();
    let out = s.0.join("planes");
    let (code, _, stderr) = step(&frame, "6", &out, &[(nbm_slr::BASE_ENV, mirror.as_path())]);
    assert_eq!(code, Some(3), "{stderr}");
    let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "{stderr}");
    assert!(
        lines[0].starts_with(
            "rw_nbm_slr: refused: no NBM cycle from 2022020300 to 2022020306 carries the deterministic SNOWLR record for the run's first step (NBM publishes it from January 2023)"
        ),
        "{stderr}"
    );
    assert!(!out.join(nbm_slr::INDEX_FILE).exists());
}

/// The command line the caller relies on: a usage error exits 2 with the usage line.
#[test]
fn the_step_names_its_usage() {
    let s = Scratch::new("nbm-slr", "usage");
    let output = Command::new(env!("CARGO_BIN_EXE_rw_nbm_slr")).arg("--frame").arg(s.0.join("x")).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("usage: rw_nbm_slr --frame WRFOUT --hours H"));
    // The contract line the engine's doctor and bundle checks find in the bytes (gpuwm.bridges.BRIDGE_ABI_MARKERS).
    let abi = Command::new(env!("CARGO_BIN_EXE_rw_nbm_slr")).arg("--abi").output().unwrap();
    assert_eq!(abi.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&abi.stdout).trim(),
        "gpuwm-rw-nbm-slr.v1 --frame --hours snowlr_index.json GPUWM_NBM_SNOW_RATIO_DIR"
    );
}

/// The same refusal against NOAA's bucket (network; `--ignored`): 3 Feb 2022 06Z.
#[test]
#[ignore = "fetches from noaa-nbm-grib2-pds"]
fn the_step_refuses_3_feb_2022_against_the_bucket() {
    let s = Scratch::new("nbm-slr", "early-bucket");
    let frame = frame_at(&s.0, (38.5, -95.0), "2022-02-03_06:00:00", "2022-02-03_06:00:00");
    let (code, _, stderr) = step(&frame, "6", &s.0.join("planes"), &[]);
    assert_eq!(code, Some(3), "{stderr}");
    assert!(stderr.contains("no NBM cycle from 2022020300 to 2022020306 carries the deterministic SNOWLR record"), "{stderr}");
    println!("{}", stderr.trim());
}

/// The NBM step on cycles whose steps the table's schedule does not
/// describe (network; `--ignored`): 5 Jan 2025 13Z (SNOWLR hourly only to
/// f036, then f038, f041 ...) and 23 Nov 2026 13Z (hourly to f048, then
/// f050, f053 ...), 72 h each. Both built a whole index; the 2025 one stopped
/// at f043 and the 2026 one at f054 before the steps were read from the cycle.
#[test]
#[ignore = "fetches from noaa-nbm-grib2-pds"]
fn prepare_reads_each_cycles_own_steps() {
    for (label, start, after36) in [
        ("2025-01-05_13:00:00", 1_736_082_000i64, vec![38u32, 41, 44, 47, 50]),
        ("2026-11-23_13:00:00", 1_795_438_800, vec![37, 38, 39, 40, 41]),
    ] {
        let s = Scratch::new("nbm-slr", &label[..10]);
        let path = frame_at(&s.0, (38.5, -95.0), label, label);
        let index = nbm_slr::prepare(&path, start + 72 * 3600).unwrap_or_else(|e| panic!("{label}: {e}"));
        let leads: Vec<u32> = index.steps.iter().map(|s| s.lead).collect();
        assert_eq!(&leads[..36], &(1..=36).collect::<Vec<_>>()[..], "{label}");
        assert_eq!(&leads[36..41], &after36[..], "{label}");
        assert!(*leads.last().unwrap() >= 72, "{label}: {leads:?}");
        for pair in index.steps.windows(2) {
            assert_eq!(pair[1].period_start_unix, pair[0].period_end_unix, "{label}");
        }
        println!("{label}: {} steps, last f{:03}", leads.len(), leads.last().unwrap());
    }
}

/// The breakage: a run that ends past the cycle's last step (f264) got no
/// NBM-ratio snowfall at all, though NBM covers its first 264 h, and the
/// refusal left the cycle's f001 plane behind.  Now the index ends at f264,
/// gap-free from the start, and a ratio past it is refused by name.
#[test]
#[ignore = "fetches from noaa-nbm-grib2-pds"]
fn a_run_past_the_last_step_is_indexed_to_it() {
    let label = "2025-01-05_12:00:00";
    let start = 1_736_078_400i64; // 2025-01-05 12Z
    let s = Scratch::new("nbm-slr", "past-f264");
    let path = frame_at(&s.0, (38.5, -95.0), label, label);
    let index = nbm_slr::prepare(&path, start + 270 * 3600).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(index.choice.cycle, "2025010512");
    let leads: Vec<u32> = index.steps.iter().map(|s| s.lead).collect();
    assert_eq!(*leads.first().unwrap(), 1);
    assert_eq!(*leads.last().unwrap(), 264, "{leads:?}");
    for pair in index.steps.windows(2) {
        assert_eq!(pair[1].period_start_unix, pair[0].period_end_unix);
    }
    let (lat, lon) = coordinates((38.5, -95.0));
    let grid = RunGrid { lat: &lat, lon: &lon, ny: NY, nx: NX };
    let run = NbmRun::open(&s.0, start, start + 3600, &grid).unwrap();
    assert!(run.ratio(start + 264 * 3600, &grid).is_ok());
    let past = run.ratio(start + 265 * 3600, &grid).unwrap_err();
    assert!(past.contains("past NBM 2025010512 cycle's last step (f264)"), "{past}");
    println!("{} steps, f001 to f264", leads.len());
}

/// The fetch row against NOAA's bucket: the newest published cycle's first
/// step resolves, decodes as the deterministic SNOWLR and lands on a CONUS
/// and an Alaska grid.  Needs the network and `rw_fetch` (GPUWM_RW_FETCH);
/// run with `--ignored`.
#[test]
#[ignore = "fetches from noaa-nbm-grib2-pds"]
fn the_fetch_row_resolves_the_newest_cycle() {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    // A cycle is posted about 70 minutes after its hour; the lookback finds
    // the newest one that is.
    let reference = now - now.rem_euclid(3600);
    for (origin, domain) in [((38.5f32, -95.0f32), "co"), ((61.0, -150.0), "ak")] {
        let s = Scratch::new("nbm-slr", domain);
        let (lat, lon) = coordinates(origin);
        let grid = RunGrid { lat: &lat, lon: &lon, ny: NY, nx: NX };
        let run = NbmRun::open(&s.0, reference, reference + 3600, &grid).unwrap();
        assert_eq!(run.choice.domain, domain);
        assert!(reference - run.choice.cycle_unix <= 6 * 3600);
        assert_eq!(run.choice.covered_cells, NX * NY);
        let plane = run.ratio(reference + 3600, &grid).unwrap();
        assert!(plane.iter().all(|v| v.is_finite() && (0.0..=100.0).contains(v)), "{plane:?}");
        let far = run.ratio(reference + 100 * 3600, &grid).unwrap();
        assert_eq!(far.len(), NX * NY);
        println!(
            "{domain}: cycle {} ratio {:.1}..{:.1}",
            run.choice.cycle,
            plane.iter().copied().fold(f32::INFINITY, f32::min),
            plane.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        );
    }
}

/// The NBM step (`rw_nbm_slr`, `nbm_slr::prepare`): every step a run needs,
/// written with its index, from one frame.  Network; `--ignored`.
#[test]
#[ignore = "fetches from noaa-nbm-grib2-pds"]
fn prepare_writes_every_step_and_its_index() {
    let s = Scratch::new("nbm-slr", "prepare");
    let cells = NX * NY;
    let first = frame_at(&s.0, (38.5, -95.0), "2026-01-01_00:00:00", "2026-01-01_00:00:00");
    let start = 1_767_225_600; // 2026-01-01 00Z, the frame's start
    let index = nbm_slr::prepare(&first, start + 3 * 3600).unwrap();
    assert_eq!(index.choice.cycle, "2026010100");
    assert_eq!(index.steps.iter().map(|s| s.lead).collect::<Vec<_>>(), [1, 2, 3]);
    assert_eq!(index.steps[1].period_start_unix, start + 3600);
    assert_eq!(index.steps[1].period_end_unix, start + 7200);
    let dir = s.0.join(nbm_slr::SIDECAR_DIR);
    for step in &index.steps {
        assert!(step.file.starts_with("snowlr_2026010100_co_f00"), "{}", step.file);
        assert_eq!(std::fs::metadata(dir.join(&step.file)).unwrap().len() as usize, cells * 4);
    }
    assert!(dir.join(nbm_slr::INDEX_FILE).is_file());
    assert!(nbm_slr::grid_index_path(&dir, &index.choice.grid).is_file());
}
