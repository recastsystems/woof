//! A frame too large to hold is imported in bands of rows (`src/row_bands.rs`), and its hour is the whole import's, value
//! for value.
//!
//! WHAT BREAKAGE THIS PREVENTS (22 Dec 2026): the whole-globe view of a 3 km moving region (74 million points) held every
//! 3-D field of a frame at once, 17 GB for one frame, and with others beside it a machine ran out of memory. A diagnostic
//! that takes something from the whole domain (the PR92 flash rate's greatest updraft, the snow switch of the computed
//! reflectivity, the smoothing of the sea-level pressure) must still take it from the whole domain, not from its band.
use std::path::{Path, PathBuf};
use std::process::Command;

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

mod support;
use support::Scratch;

const NX: usize = 20;
const NY: usize = 23;
const NZ: usize = 30;

/// A frame no two rows of which are alike: a mountain, storms in the middle rows, snow in the northern rows alone, the
/// strongest updraft in one row of the south.
fn frame(dir: &Path) -> PathBuf {
    let path = dir.join("wrfout_d01_2026-05-20_21_00_00");
    let mut schema = Schema::new(NcFormat::Offset64);
    let time = schema.def_dim("Time", 0, true).unwrap();
    let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
    let bt = schema.def_dim("bottom_top", NZ, false).unwrap();
    let bts = schema.def_dim("bottom_top_stag", NZ + 1, false).unwrap();
    let sn = schema.def_dim("south_north", NY, false).unwrap();
    let sns = schema.def_dim("south_north_stag", NY + 1, false).unwrap();
    let we = schema.def_dim("west_east", NX, false).unwrap();
    let wes = schema.def_dim("west_east_stag", NX + 1, false).unwrap();
    for (name, value) in [("TITLE", " OUTPUT FROM WRF V4.6.1 MODEL"), ("START_DATE", "2026-05-20_18:00:00"),
                          ("SIMULATION_START_DATE", "2026-05-20_18:00:00"), ("GRIDTYPE", "C")] {
        schema.put_global_attr(name, AttrValue::Text(value.into())).unwrap();
    }
    for (name, value) in [("MAP_PROJ", 6i32), ("GRID_ID", 1), ("PARENT_ID", 0), ("MP_PHYSICS", 8)] {
        schema.put_global_attr(name, AttrValue::Ints(vec![value])).unwrap();
    }
    for (name, value) in [("DX", 3335.8f32), ("DY", 3335.8), ("TRUELAT1", 38.0), ("TRUELAT2", 38.0), ("STAND_LON", 0.0),
                          ("CEN_LAT", 38.3), ("CEN_LON", -99.7), ("POLE_LAT", 90.0), ("POLE_LON", 0.0)] {
        schema.put_global_attr(name, AttrValue::Floats(vec![value])).unwrap();
    }
    let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut put = |name: &str, dims: &[usize], units: &str, values: Vec<f64>| {
        let id = schema.def_var(name, NcType::Float, dims).unwrap();
        schema.put_var_attr(id, "units", AttrValue::Text(units.into())).unwrap();
        rows.push((id, values.into_iter().map(|v| v as f32).collect()));
    };
    let field = |nz: usize, ny: usize, nx: usize, f: &dyn Fn(f64, f64, f64) -> f64| -> Vec<f64> {
        let mut out = Vec::with_capacity(nz * ny * nx);
        for k in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    out.push(f(k as f64, y as f64, x as f64));
                }
            }
        }
        out
    };
    let ripple = |y: f64, x: f64| (0.7 * x + 0.31 * y * y).sin();
    let terrain = |y: f64, x: f64| 300.0 + 1500.0 * (-((y - 9.0).powi(2) + (x - 11.0).powi(2)) / 20.0).exp();
    let agl = |k: f64| 16_000.0 * (k / NZ as f64).powf(1.5);
    let mass = |k: f64, y: f64, x: f64| terrain(y, x) + 0.5 * (agl(k) + agl(k + 1.0));
    let temperature = |z: f64, y: f64, x: f64| (303.0 - 0.6 * y - 0.0068 * z + ripple(y, x)).max(212.0);
    let pressure = |z: f64| 1.0e5 * (1.0 - 2.25577e-5 * z).powf(5.25588);
    let vapour = |z: f64, y: f64, x: f64| 0.016 * (-z / 2500.0).exp() * (1.0 - 0.02 * y + 0.05 * ripple(x, y));
    let storm = |y: f64, x: f64| (-((y - 12.0).powi(2) + (x - 7.0).powi(2)) / 18.0).exp();
    let layer = |z: f64, low: f64, high: f64| f64::from(z > low && z < high);

    let plane = [time, sn, we];
    let mut plane_of = |name: &str, units: &str, f: &dyn Fn(f64, f64) -> f64| {
        put(name, &plane, units, field(1, NY, NX, &|_, y, x| f(y, x)));
    };
    plane_of("XLAT", "degree_north", &|y, _| 38.0 + 0.03 * y);
    plane_of("XLONG", "degree_east", &|_, x| -100.0 + 0.03 * x);
    plane_of("HGT", "m", &terrain);
    plane_of("PSFC", "Pa", &|y, x| pressure(terrain(y, x)));
    plane_of("T2", "K", &|y, x| temperature(terrain(y, x) + 2.0, y, x));
    plane_of("Q2", "kg kg-1", &|y, x| vapour(terrain(y, x) + 2.0, y, x));
    plane_of("U10", "m s-1", &|y, x| 4.0 + 0.2 * y + ripple(y, x));
    plane_of("V10", "m s-1", &|y, x| 6.0 - 0.1 * x + ripple(x, y));
    plane_of("SINALPHA", "1", &|_, _| 0.0);
    plane_of("COSALPHA", "1", &|_, _| 1.0);
    plane_of("MAPFAC_M", "1", &|y, _| 1.0 + 0.002 * y);
    plane_of("XLAND", "1", &|y, _| if y < 4.0 { 2.0 } else { 1.0 });
    plane_of("TSK", "K", &|y, x| temperature(terrain(y, x), y, x) + 2.0);
    plane_of("SST", "K", &|y, _| 298.0 - 0.1 * y);
    plane_of("SNOW", "kg m-2", &|y, _| (y - 17.0).max(0.0));
    plane_of("SNOWH", "m", &|y, _| 0.01 * (y - 17.0).max(0.0));
    plane_of("RAINC", "mm", &|y, x| 3.0 * storm(y, x));
    plane_of("RAINNC", "mm", &|y, x| 21.0 * storm(y, x));
    plane_of("SNOWNC", "mm", &|y, x| 0.4 * (y - 17.0).max(0.0) * (1.0 + 0.1 * x));
    plane_of("GRAUPELNC", "mm", &|y, x| 2.0 * storm(y, x));
    plane_of("PBLH", "m", &|y, x| 900.0 + 100.0 * ripple(y, x));
    plane_of("UST", "m s-1", &|y, x| 0.4 + 0.1 * ripple(y, x));
    plane_of("HFX", "W m-2", &|y, x| 150.0 + 40.0 * ripple(y, x));
    plane_of("LH", "W m-2", &|y, x| 90.0 + 30.0 * ripple(y, x));
    plane_of("SWDOWN", "W m-2", &|y, x| 700.0 - 400.0 * storm(y, x));
    plane_of("ALBEDO", "1", &|y, _| 0.15 + 0.01 * y);
    plane_of("UP_HELI_MAX", "m2 s-2", &|y, x| 120.0 * storm(y, x));
    plane_of("W_UP_MAX", "m s-1", &|y, x| 30.0 * storm(y, x));
    plane_of("MU", "Pa", &|_, _| 0.0);
    plane_of("MUB", "Pa", &|y, x| pressure(terrain(y, x)) - 8000.0);
    let three = [time, bt, sn, we];
    let mut volume = |name: &str, units: &str, f: &dyn Fn(f64, f64, f64) -> f64| {
        put(name, &three, units, field(NZ, NY, NX, &|k, y, x| f(mass(k, y, x), y, x)));
    };
    volume("T", "K", &|z, y, x| temperature(z, y, x) * (1.0e5 / pressure(z)).powf(287.0 / 1004.5) - 300.0);
    volume("PB", "Pa", &|z, _, _| pressure(z));
    volume("P", "Pa", &|_, y, x| 20.0 * ripple(y, x));
    volume("QVAPOR", "kg kg-1", &vapour);
    volume("QCLOUD", "kg kg-1", &|z, y, x| 8.0e-4 * storm(y, x) * layer(z, 1000.0, 7000.0));
    volume("QRAIN", "kg kg-1", &|z, y, x| 4.0e-3 * storm(y, x) * layer(z, 0.0, 5000.0));
    volume("QICE", "kg kg-1", &|z, y, x| 3.0e-4 * storm(y, x) * layer(z, 7000.0, 12_000.0));
    // Snow in the northern rows alone: whether a frame carries any decides how its reflectivity is computed.
    volume("QSNOW", "kg kg-1", &|z, y, _| if y > 16.0 { 5.0e-4 * layer(z, 0.0, 6000.0) } else { 0.0 });
    volume("QGRAUP", "kg kg-1", &|z, y, x| 2.0e-3 * storm(y, x) * layer(z, 3000.0, 10_000.0));
    volume("CLDFRA", "1", &|z, y, x| storm(y, x) * layer(z, 1000.0, 12_000.0));
    put("U", &[time, bt, sn, wes], "m s-1", field(NZ, NY, NX + 1, &|k, y, x| 5.0 + 0.9 * k + 0.3 * ripple(y, x)));
    put("V", &[time, bt, sns, we], "m s-1", field(NZ, NY + 1, NX, &|k, y, x| 8.0 - 0.2 * k + 0.3 * ripple(x, y)));
    put("W", &[time, bts, sn, we], "m s-1", field(NZ + 1, NY, NX, &|k, y, x| {
        (12.0 * storm(y, x) + if y == 2.0 && x == 3.0 { 25.0 } else { 0.0 }) * (0.1 * k).sin()
    }));
    put("PHB", &[time, bts, sn, we], "m2 s-2", field(NZ + 1, NY, NX, &|k, y, x| 9.81 * (terrain(y, x) + agl(k))));
    put("PH", &[time, bts, sn, we], "m2 s-2", field(NZ + 1, NY, NX, &|_, _, _| 0.0));
    let eta: Vec<f64> = (0..=NZ).map(|k| (pressure(agl(k as f64)) - 8000.0) / (pressure(0.0) - 8000.0)).collect();
    put("ZNU", &[time, bt], "1", eta.windows(2).map(|pair| 0.5 * (pair[0] + pair[1])).collect());
    put("ZNW", &[time, bts], "1", eta);
    put("P_TOP", &[time], "Pa", vec![8000.0]);
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_record(0, times, VarData::Char(b"2026-05-20_21:00:00")).unwrap();
    for (id, values) in &rows {
        writer.write_record(0, *id, VarData::F32(values)).unwrap();
    }
    writer.finish().unwrap();
    path
}

/// The listing of an import of `frame` with bands of `rows` rows (0: whole), and its stored hour.
fn import(root: &Path, frame: &Path, rows: usize) -> (String, Vec<String>, PathBuf) {
    let store = root.join(format!("store-{rows}"));
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args(["--list-products", "--heavy", "--save-import"])
        .arg(root.join(format!("import-{rows}.json")))
        .arg("--store-root")
        .arg(&store)
        .arg("--out-dir")
        .arg(root.join("png"))
        .arg(frame)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RW_SOURCE_CACHE_DIR", "off")
        .env("RUSTWX_IMPORT_BAND_ROWS", rows.to_string())
        .output()
        .unwrap();
    let (out, err) = (String::from_utf8(output.stdout).unwrap(), String::from_utf8(output.stderr).unwrap());
    assert!(output.status.success(), "{err}");
    let listing = out.lines().filter(|line| line.starts_with("PRODUCT\t") || line.starts_with("CATALOG "))
        .chain(err.lines().filter(|line| line.starts_with("GENERIC_EXCLUDED\t") || line.starts_with("IMPORT_NOTE\t")))
        .map(str::to_string)
        .collect();
    let run = std::fs::read_dir(store.join("wrf")).unwrap().next().unwrap().unwrap().path();
    (out, listing, run.join("f003.rws"))
}

#[test]
fn a_frame_imported_in_bands_of_rows_is_the_whole_import() {
    let scratch = Scratch::new("row-bands", "equal");
    let frame = frame(scratch.path());
    let (said, whole_listing, whole) = import(scratch.path(), &frame, 0);
    assert!(!said.contains("Computing rows"), "{said}");
    let whole = rw_store::reader::HourReader::open(&whole).unwrap();
    for rows in [5, 9] {
        let (said, listing, hour) = import(scratch.path(), &frame, rows);
        let bands = NY.div_ceil(rows);
        assert_eq!(said.lines().filter(|line| line.contains("Computing rows")).count(), bands, "{said}");
        assert!(!said.contains("read whole"), "{said}");
        assert_eq!(listing, whole_listing, "bands of {rows} rows list something else");
        let banded = rw_store::reader::HourReader::open(&hour).unwrap();
        let variables = &whole.meta().variables;
        assert_eq!(format!("{:?}", banded.meta().variables), format!("{variables:?}"));
        assert!(variables.len() > 150, "{} planes are too few to compare", variables.len());
        let values = |hour: &rw_store::reader::HourReader, name: &str, kind: &str| -> Vec<u32> {
            let values = if kind == "pressure3d" { hour.read_full_3d(name) } else { hour.read_full_2d(name) };
            values.unwrap().into_iter().map(f32::to_bits).collect()
        };
        let differ: Vec<&str> = variables
            .iter()
            .filter(|variable| {
                values(&whole, &variable.name, &variable.kind) != values(&banded, &variable.name, &variable.kind)
            })
            .map(|variable| variable.name.as_str())
            .collect();
        assert!(differ.is_empty(), "bands of {rows} rows changed {differ:?}");
    }
}
