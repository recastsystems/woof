//! IN7: the boundary writer carries the first guess's own cloud water, rain, ice, snow and graupel.
//! Before it, `rw_mpas_lbc` wrote zero cloud and rain on every boundary time whatever the source published,
//! so every cloud and all rain stopped at the edge of a region.

use rw_mpas::init::hinterp::Underflow;
use rw_mpas::init::vinterp::Extrap;
use rw_mpas::lbc::{build_lbc, BoundaryInterval, LbcConfig, LbcReceipt, PhysicsMode};
use rw_store::netcdf_classic::{NcAttr, NcClassicWriter, NcData, NcDim, NcFormat, NcType, NcVarDef};
use std::io::Write;
use std::path::{Path, PathBuf};

const NC: usize = 3;
const NE: usize = 3;
const NZ: usize = 4;
const TIME: &str = "2026-12-18_12:00:00";
/// Heights of the pressure levels below; the tagged surface comes first.
const LEVELS: [(f32, f32); 6] =
    [(200100.0, 0.0), (97000.0, 300.0), (90000.0, 1000.0), (75000.0, 2500.0), (50000.0, 5600.0), (20000.0, 11800.0)];
/// Layer interfaces of every column: midpoints 300, 1000, 2500 and 5600 m, so a layer reads its level exactly.
const ZGRID: [f32; NZ + 1] = [0.0, 600.0, 1400.0, 3600.0, 7600.0];

fn grid(path: &Path) {
    let dims = vec![
        NcDim::fixed("nCells", NC),
        NcDim::fixed("nEdges", NE),
        NcDim::fixed("nVertLevels", NZ),
        NcDim::fixed("nVertLevelsP1", NZ + 1),
        NcDim::fixed("TWO", 2),
        NcDim::fixed("maxEdges", 2),
    ];
    let mut attrs: Vec<NcAttr> = [
        "model_name", "core_name", "version", "source", "Conventions", "git_version", "on_a_sphere", "is_periodic",
        "mesh_spec", "file_id",
    ]
    .iter()
    .map(|name| NcAttr::text(*name, "test"))
    .collect();
    attrs.extend([
        NcAttr::float("sphere_radius", 6371229.0),
        NcAttr::float("x_period", 0.0),
        NcAttr::float("y_period", 0.0),
    ]);
    let rad = std::f32::consts::PI / 180.0;
    let degrees = |values: [f32; 3]| values.iter().map(|v| v * rad).collect::<Vec<f32>>();
    let floats: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("latCell", vec![0], degrees([40.0, 40.5, 41.0])),
        ("lonCell", vec![0], degrees([-98.0, -97.5, -97.0])),
        ("latEdge", vec![1], degrees([40.2, 40.7, 40.4])),
        ("lonEdge", vec![1], degrees([-97.8, -97.3, -97.6])),
        ("angleEdge", vec![1], vec![0.0, 0.7, -1.8]),
        ("zgrid", vec![0, 3], (0..NC).flat_map(|_| ZGRID).collect()),
        ("zz", vec![0, 2], vec![1.0; NC * NZ]),
        ("fzm", vec![3], vec![0.0, 0.5, 0.5, 0.5, 0.0]),
        ("fzp", vec![3], vec![0.0, 0.5, 0.5, 0.5, 0.0]),
        ("dzu", vec![3], vec![0.0, 700.0, 1500.0, 3100.0, 0.0]),
        ("rdzw", vec![3], vec![1.0 / 600.0, 1.0 / 800.0, 1.0 / 2200.0, 1.0 / 4000.0, 0.0]),
        ("zb", vec![1, 4, 3], vec![0.0; NE * 2 * (NZ + 1)]),
        ("zb3", vec![1, 4, 3], vec![0.0; NE * 2 * (NZ + 1)]),
    ];
    let ints: Vec<(&str, Vec<usize>, Vec<i32>)> = vec![
        ("cellsOnEdge", vec![1, 4], vec![1, 2, 2, 3, 3, 1]),
        ("nEdgesOnCell", vec![0], vec![2; NC]),
        ("edgesOnCell", vec![0, 5], vec![1, 3, 1, 2, 2, 3]),
    ];
    let vars = floats
        .iter()
        .map(|(name, dims, _)| NcVarDef::new(*name, NcType::Float, dims.clone()))
        .chain(ints.iter().map(|(name, dims, _)| NcVarDef::new(*name, NcType::Int, dims.clone())))
        .collect();
    let mut writer = NcClassicWriter::create(path, NcFormat::Data64, dims, attrs, vars, 0).unwrap();
    for (name, _, values) in &floats {
        writer.put(name, NcData::Floats(values)).unwrap();
    }
    for (name, _, values) in &ints {
        writer.put(name, NcData::Ints(values)).unwrap();
    }
    writer.finish().unwrap();
}

/// One version-5 record on a 1-degree grid, the same value at every point.
fn record(file: &mut std::fs::File, field: &str, level: f32, value: f32) {
    let mut frame = |payload: &[u8]| {
        let count = (payload.len() as u32).to_be_bytes();
        for bytes in [&count[..], payload, &count[..]] {
            file.write_all(bytes).unwrap();
        }
    };
    let text = |out: &mut Vec<u8>, value: &str, size: usize| {
        let start = out.len();
        out.extend_from_slice(value.as_bytes());
        out.resize(start + size, b' ');
    };
    let (nx, ny) = (20i32, 20i32);
    frame(&5i32.to_be_bytes());
    let mut header = Vec::new();
    text(&mut header, TIME, 24);
    header.extend_from_slice(&0.0f32.to_be_bytes());
    for (value, size) in [("test", 32), (field, 9), ("test", 25), ("test", 46)] {
        text(&mut header, value, size);
    }
    header.extend_from_slice(&level.to_be_bytes());
    for value in [nx, ny, 0] {
        header.extend_from_slice(&value.to_be_bytes());
    }
    frame(&header);
    let mut projection = Vec::new();
    text(&mut projection, "SWCORNER", 8);
    for value in [30.0f32, -107.0, 1.0, 1.0, 6371.229] {
        projection.extend_from_slice(&value.to_be_bytes());
    }
    frame(&projection);
    frame(&0i32.to_be_bytes());
    frame(&vec![value.to_be_bytes(); (nx * ny) as usize].concat());
}

/// A first guess whose species are `(name, level, value)`; the species come FIRST in the file, before any
/// profile has named a level.
fn met(path: &Path, species: &[(&str, f32, f32)]) {
    let mut file = std::fs::File::create(path).unwrap();
    for (name, level, value) in species {
        record(&mut file, name, *level, *value);
    }
    // Air that can hold a column's cloud, where a column amount is given.
    let humidity = if species.iter().any(|(name, _, _)| name.starts_with("TC")) { 92.0 } else { 60.0 };
    for (level, height) in LEVELS {
        for (name, value) in
            [("TT", 288.0 - 0.0065 * height), ("UU", 10.0), ("VV", 2.0), ("RH", humidity), ("GHT", height)]
        {
            record(&mut file, name, level, value);
        }
    }
    record(&mut file, "SOILHGT", 200100.0, 0.0);
}

fn build(dir: &Path, species: &[(&str, f32, f32)], mode: PhysicsMode, hydrometeors: bool) -> (LbcReceipt, PathBuf) {
    build_loaded(dir, species, mode, hydrometeors, false)
}

fn build_loaded(
    dir: &Path,
    species: &[(&str, f32, f32)],
    mode: PhysicsMode,
    hydrometeors: bool,
    condensate_load: bool,
) -> (LbcReceipt, PathBuf) {
    std::fs::create_dir_all(dir).unwrap();
    let (grid_path, met_path) = (dir.join("grid.nc"), dir.join("met"));
    grid(&grid_path);
    met(&met_path, species);
    let receipt = build_lbc(&LbcConfig {
        grid_path,
        out_dir: dir.join("out"),
        start_time: TIME.into(),
        stop_time: TIME.into(),
        intervals: vec![BoundaryInterval { valid_time: TIME.into(), met_path }],
        n_fg_levels: LEVELS.len(),
        extrap_airtemp: Extrap::Linear,
        use_spechumd: false,
        theta_adv_order: 3,
        coef_3rd_order: 0.25,
        fg_interval_seconds: 3600,
        oned_underflow: Underflow::Preserve,
        physics_mode: mode,
        first_guess_hydrometeors: hydrometeors,
        column_cloud: true,
        condensate_load,
        corrections: Default::default(),
        attr_overrides: Default::default(),
        provenance: "test".into(),
    })
    .unwrap();
    let out = PathBuf::from(&receipt.intervals[0].out_path);
    (receipt, out)
}

fn read(path: &Path, name: &str) -> Option<Vec<f64>> {
    let file = netcrust::File::open(path).unwrap();
    file.read_array_f64_first_record_or_all(name).ok().map(|array| array.into_values())
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lbc-hydrometeors-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

const PUBLISHED: [(&str, f32, f32); 7] = [
    ("QC", 90000.0, 4.0e-4),
    ("QR", 97000.0, 2.0e-4),
    ("QI", 50000.0, 5.0e-5),
    ("QS", 75000.0, 3.0e-4),
    ("QG", 75000.0, 1.0e-4),
    // A negative first-guess mass is no mass.
    ("QC", 50000.0, -1.0e-6),
    // A level no profile holds has no height, and must not add one.
    ("QI", 7000.0, 9.0e-3),
];

#[test]
fn every_boundary_time_carries_the_first_guess_hydrometeors() {
    let dir = scratch("carry");
    let (receipt, out) = build(&dir, &PUBLISHED, PhysicsMode::Correct, true);
    // Layer midpoints sit on the pressure levels' heights, so each layer holds its level's own value.
    for (name, column) in [
        ("lbc_qc", [0.0, 4.0e-4, 0.0, 0.0]),
        ("lbc_qr", [2.0e-4, 0.0, 0.0, 0.0]),
        ("lbc_qi", [0.0, 0.0, 0.0, 5.0e-5]),
        ("lbc_qs", [0.0, 0.0, 3.0e-4, 0.0]),
        ("lbc_qg", [0.0, 0.0, 1.0e-4, 0.0]),
    ] {
        let values = read(&out, name).unwrap_or_else(|| panic!("{name} is not in the boundary file"));
        for cell in 0..NC {
            for (k, want) in column.iter().enumerate() {
                let have = values[cell * NZ + k];
                assert!((have - want).abs() <= 1.0e-6 * want.max(1.0e-4), "{name} cell {cell} layer {k}: {have} != {want}");
            }
        }
    }
    // Mass with no published number gets one; a point with no mass has none.
    for (name, layer) in [("lbc_nr", 0), ("lbc_nc", 1), ("lbc_ni", 3)] {
        let values = read(&out, name).unwrap();
        for (k, value) in values[..NZ].iter().enumerate() {
            assert_eq!(*value > 0.0, k == layer, "{name} layer {k}: {value}");
        }
    }
    let record = receipt.intervals[0].hydrometeors.as_ref().unwrap();
    assert_eq!(record.species_read, ["qc", "qg", "qi", "qr", "qs"]);
    assert_eq!(record.records_without_a_height, 1);
    assert_eq!(record.numbers_from_mass, [NC as u64; 3]);
    assert_eq!(receipt.intervals[0].first_guess_levels_found, LEVELS.len());
    assert_eq!(receipt.corrections, ["IN4", "IN5", "IN6", "IN7"]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_source_with_cloud_water_and_ice_alone_still_writes_every_species() {
    // A model drives the leading species a file holds; a gap would leave ice and the numbers undriven.
    let dir = scratch("two");
    let (receipt, out) = build(
        &dir,
        &[("QC", 90000.0, 4.0e-4), ("QI", 50000.0, 5.0e-5), ("QNC", 90000.0, 1.5e8)],
        PhysicsMode::Correct,
        true,
    );
    for name in ["lbc_qr", "lbc_qs", "lbc_qg", "lbc_nr"] {
        assert!(read(&out, name).unwrap().iter().all(|value| *value == 0.0), "{name}");
    }
    // A published number is kept.
    assert_eq!(read(&out, "lbc_nc").unwrap()[1], 1.5e8);
    assert_eq!(receipt.intervals[0].hydrometeors.as_ref().unwrap().species_written.len(), 8);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_native_file_does_not_move() {
    // Exact mode: a first guess with hydrometeors gives the very bytes a first guess without them gives, and
    // the receipt names no correction.  Same paths, so the file identities agree too.
    let dir = scratch("native");
    let (receipt, out) = build(&dir, &PUBLISHED, PhysicsMode::Exact, false);
    let with = std::fs::read(&out).unwrap();
    let (_, out) = build(&dir, &[], PhysicsMode::Exact, false);
    assert!(with == std::fs::read(&out).unwrap(), "exact mode read a hydrometeor");
    assert!(read(&out, "lbc_qi").is_none());
    assert!(read(&out, "lbc_qc").unwrap().iter().all(|value| *value == 0.0));
    let text = serde_json::to_string(&receipt).unwrap();
    assert!(!text.contains("\"hydrometeors\"") && !text.contains("corrections"), "{text}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_source_with_no_hydrometeors_gives_the_native_three() {
    let dir = scratch("none");
    let (receipt, out) = build(&dir, &[], PhysicsMode::Correct, true);
    assert!(read(&out, "lbc_qi").is_none() && read(&out, "lbc_nr").is_none());
    assert!(read(&out, "lbc_qc").unwrap().iter().all(|value| *value == 0.0));
    let record = receipt.intervals[0].hydrometeors.as_ref().unwrap();
    assert!(record.species_read.is_empty() && record.species_written.is_empty());
    let _ = std::fs::remove_dir_all(dir);
}

/// ECMWF's open data: cloud water, cloud ice and rain of the whole column with the cover of each height band.
const COLUMN: [(&str, f32, f32); 7] = [
    ("TCLW", 200100.0, 0.25),
    ("TCIW", 200100.0, 0.1),
    ("TCRW", 200100.0, 0.3),
    ("TCC", 200100.0, 0.9),
    ("LCC", 200100.0, 0.9),
    ("MCC", 200100.0, 0.7),
    ("HCC", 200100.0, 0.1),
];

#[test]
fn a_source_with_cloud_for_the_whole_column_only_has_it_at_the_edge_too() {
    let dir = scratch("column");
    let (receipt, out) = build(&dir, &COLUMN, PhysicsMode::Correct, true);
    for name in ["lbc_qc", "lbc_qi", "lbc_qr", "lbc_nc", "lbc_ni", "lbc_nr"] {
        let values = read(&out, name).unwrap_or_else(|| panic!("{name} is not in the boundary file"));
        for cell in 0..NC {
            assert!(values[cell * NZ..(cell + 1) * NZ].iter().any(|v| *v > 0.0), "{name} cell {cell}");
        }
    }
    let placed = receipt.intervals[0].hydrometeors.as_ref().unwrap().column_cloud.as_ref().unwrap();
    assert_eq!((placed.cells, placed.cells_given_cloud), (NC, NC));
    assert!((placed.mean_cloud_source - 350.0).abs() < 0.5, "{}", placed.mean_cloud_source);
    // Cloudy layers are brought to saturation; the rest keep the source's vapour.
    let (qc, qi) = (read(&out, "lbc_qc").unwrap(), read(&out, "lbc_qi").unwrap());
    let vapour = read(&out, "lbc_qv").unwrap();
    let dry = scratch("column-off");
    let (_, plain) = build(&dry, &COLUMN, PhysicsMode::Exact, false);
    assert!(read(&plain, "lbc_qc").unwrap().iter().all(|value| *value == 0.0), "exact mode read a column amount");
    let source = read(&plain, "lbc_qv").unwrap();
    assert!((0..vapour.len()).any(|k| vapour[k] > source[k]), "no cloudy layer was moistened");
    for (k, value) in source.iter().enumerate() {
        assert!(if qc[k] + qi[k] > 0.0 { vapour[k] >= *value } else { vapour[k] == *value }, "point {k}");
    }
    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(dry);
}

#[test]
fn a_source_with_cloud_by_level_keeps_it_and_its_column_amounts_are_not_added() {
    let dir = scratch("both");
    let (_, out) = build(&dir, &[&PUBLISHED[..], &COLUMN[..]].concat(), PhysicsMode::Correct, true);
    let qc = read(&out, "lbc_qc").unwrap();
    assert!((qc[1] - 4.0e-4).abs() < 1.0e-9 && qc[2] == 0.0, "{qc:?}");
    let _ = std::fs::remove_dir_all(dir);
}

/// The lowest pressure of a boundary column is the driving model's and carries the weight of its cloud and rain; with
/// `condensate_load` the pressure above falls by that weight, and nothing else in the file moves.
#[test]
fn a_loaded_boundary_column_weighs_the_condensate_it_carries() {
    let dir = scratch("load");
    let plain = build_loaded(&dir.join("plain"), &PUBLISHED, PhysicsMode::Correct, true, false).1;
    let loaded = build_loaded(&dir.join("loaded"), &PUBLISHED, PhysicsMode::Correct, true, true).1;
    let clear = build_loaded(&dir.join("clear"), &[], PhysicsMode::Correct, true, false).1;
    let clear_loaded = build_loaded(&dir.join("clear-loaded"), &[], PhysicsMode::Correct, true, true).1;
    let pressure = |path: &Path| -> Vec<f64> {
        let (rho, theta, qv) = (read(path, "lbc_rho").unwrap(), read(path, "lbc_theta").unwrap(), read(path, "lbc_qv").unwrap());
        (0..NZ).map(|k| 1.0e5 * (287.0 * rho[k] * theta[k] * (1.0 + 1.61 * qv[k]) / 1.0e5).powf(1004.5 / 717.5)).collect()
    };
    let (before, after) = (pressure(&plain), pressure(&loaded));
    assert!((before[0] - after[0]).abs() < 0.05, "the driving model's own lowest pressure is kept");
    let mass: Vec<f64> = ["lbc_qc", "lbc_qr", "lbc_qi", "lbc_qs", "lbc_qg"]
        .iter()
        .map(|name| read(&loaded, name).unwrap())
        .fold(vec![0.0; NZ], |sum, q| sum.iter().zip(&q).map(|(a, b)| a + b).collect());
    let rho = read(&loaded, "lbc_rho").unwrap();
    let height: Vec<f64> = {
        let z = read(&dir.join("loaded/grid.nc"), "zgrid").unwrap();
        (0..NZ).map(|k| 0.5 * (z[k] + z[k + 1])).collect()
    };
    for k in 1..NZ {
        // The weight between the two mid levels, and the thinner air a lower pressure makes of the same theta.
        let step = height[k] - height[k - 1];
        let (above, below) = (rho[k] * mass[k], rho[k - 1] * mass[k - 1]);
        let thin = |j: usize| rho[j] * (717.5 / 1004.5) * (before[j] - after[j]) / after[j];
        let want = 9.80616 * step * 0.5 * (above + below - thin(k) - thin(k - 1));
        let have = (before[k] - after[k]) - (before[k - 1] - after[k - 1]);
        assert!((have - want).abs() < 0.03 * (9.80616 * step * 0.5 * (above + below)).max(1.0), "layer {k}: {have} != {want}");
    }
    assert!(before[NZ - 1] - after[NZ - 1] > 5.0, "{} Pa", before[NZ - 1] - after[NZ - 1]);
    for name in ["lbc_theta", "lbc_qv", "lbc_u", "lbc_qc", "lbc_qr", "lbc_qi", "lbc_qs", "lbc_qg"] {
        assert_eq!(read(&plain, name), read(&loaded, name), "{name}");
    }
    // The header names the first guess's own path, so the fields are compared and not the file.
    for name in ["lbc_rho", "lbc_theta", "lbc_qv", "lbc_u", "lbc_w"] {
        assert_eq!(read(&clear, name), read(&clear_loaded, name), "no condensate, the same {name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// hex asks the program for the repairs its usage names. `ice_number` ran in it and was not named, so the edges of an
/// Alaska start kept crystals of 100 um beside a start that had HRRR's.
#[test]
fn the_edge_program_names_every_repair_it_has() {
    let said = std::process::Command::new(env!("CARGO_BIN_EXE_rw_mpas_lbc")).arg("--help").output().expect("rw_mpas_lbc ran");
    let said = String::from_utf8_lossy(&said.stdout).into_owned() + &String::from_utf8_lossy(&said.stderr);
    for name in rw_mpas::corrections::AT_THE_EDGES {
        assert!(rw_mpas::corrections::Corrections::parse(name).is_ok() && said.contains(name), "{name}");
    }
}
