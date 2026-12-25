//! The earth-relative winds of a converted frame point the way the air goes at every longitude about a pole.
//!
//! THE BREAKAGE THIS PREVENTS (21 Dec 2026, a global hex run): a cell's u and v are measured on the cell's own east and
//! north, and a picture's points took them as their own. Beside a pole neighbouring meridians point every way: the rows
//! at 90 N and 90 S held one wind for all longitudes (15 kt rms off on a 11 kt wind), and the points around a pole mixed
//! three cells' components (2 kt off on a 120 km mesh).
use std::path::Path;

use rw_mpas::convert::{convert_frame, ConvertOptions};
use rw_mpas::history::{read_history_with_init, Timestamp};
use rw_mpas::weights::{build_weights, read_mesh_coordinates};
use rw_mpas::window::{LatLonWindow, Window};
use rw_store::netcdf_classic::{NcClassicWriter, NcData, NcDim, NcFormat, NcType, NcVarDef};

/// A 10 m/s wind straight across the pole, along the meridian of 0 toward 180 (and through the globe's axis, one
/// vector everywhere): its east and north at a longitude, near the pole.
fn across(lat: f64, lon: f64) -> (f64, f64) {
    // the vector (-10, 0, 0) in earth axes, x through (0 N, 0 E)
    (10.0 * lon.sin(), 10.0 * lat.sin() * lon.cos())
}

fn write_history(path: &Path, lat: &[f64], lon: &[f64]) {
    let n = lat.len();
    let dims = vec![NcDim::record("Time"), NcDim::fixed("nCells", n), NcDim::fixed("nVertLevels", 1), NcDim::fixed("nVertLevelsP1", 2)];
    let surface = |name: &str| NcVarDef::new(name, NcType::Float, vec![0, 1]);
    let volume = |name: &str| NcVarDef::new(name, NcType::Float, vec![0, 1, 2]);
    let vars = vec![NcVarDef::new("latCell", NcType::Double, vec![1]), NcVarDef::new("lonCell", NcType::Double, vec![1]),
        surface("u10"), surface("v10"), surface("t2m"), volume("theta"), volume("uReconstructZonal"), volume("uReconstructMeridional")];
    let mut w = NcClassicWriter::create(path, NcFormat::Data64, dims, vec![], vars, 1).unwrap();
    let (u, v): (Vec<f32>, Vec<f32>) = lat.iter().zip(lon).map(|(a, o)| { let (u, v) = across(*a, *o); (u as f32, v as f32) }).unzip();
    w.put("latCell", NcData::Doubles(lat)).unwrap();
    w.put("lonCell", NcData::Doubles(lon)).unwrap();
    for (name, values) in [("u10", &u), ("v10", &v), ("uReconstructZonal", &u), ("uReconstructMeridional", &v)] {
        w.put_record(name, 0, NcData::Floats(values)).unwrap();
    }
    w.put_record("t2m", 0, NcData::Floats(&vec![250.0; n])).unwrap();
    w.put_record("theta", 0, NcData::Floats(&vec![270.0; n])).unwrap();
    w.finish().unwrap();
}

#[test]
fn a_wind_across_a_pole_keeps_its_direction_at_every_longitude() {
    let dir = std::env::temp_dir().join(format!("rw-mpas-pole-winds-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // a cell on each pole and rings of cells about it, half a degree apart, as an icosahedral mesh has them
    let (mut lat, mut lon) = (Vec::new(), Vec::new());
    for sign in [1.0f64, -1.0] {
        for ring in 0..40 {
            let count = if ring == 0 { 1 } else { 6 * ring };
            for k in 0..count {
                lat.push((sign * (90.0 - 0.5 * ring as f64)).to_radians());
                lon.push(std::f64::consts::TAU * (k as f64 + 0.31 * ring as f64) / count as f64 % std::f64::consts::TAU);
            }
        }
    }
    let history = dir.join("history.2026-12-21_00.00.00.nc");
    write_history(&history, &lat, &lon);
    let mesh = read_mesh_coordinates(&history, None).unwrap();
    let time = Some(Timestamp::parse("2026-12-21_00:00:00").unwrap());
    let frame = read_history_with_init(&history, None, time, None).unwrap();
    for (south, north) in [(80.0, 90.0), (-90.0, -80.0)] {
        let window = Window::LatLon(LatLonWindow { south, north, west: -180.0, east: 179.0, spacing_degrees: 1.0,
            description: "polar cap".into() });
        let weights = build_weights(&mesh, "cap", &window).unwrap();
        let out = dir.join(format!("frame{south}.nc"));
        convert_frame(&frame, &weights, &out, &ConvertOptions { clobber: true, ..ConvertOptions::default() }).unwrap();
        let file = netcrust::open(&out).unwrap();
        let read = |name: &str| file.read_f64(name).unwrap();
        let (la, lo, u, v) = (read("XLAT"), read("XLONG"), read("U10"), read("V10"));
        let mut worst = (0.0f64, 0usize);
        for k in 0..la.len() {
            let (due_u, due_v) = across(la[k].to_radians(), lo[k].to_radians());
            let off = (u[k] - due_u).hypot(v[k] - due_v);
            if off > worst.0 { worst = (off, k); }
        }
        let k = worst.1;
        assert!(worst.0 < 0.15, "at {} N {} E: ({:.1}, {:.1}) m/s, due {:.1?}", la[k], lo[k], u[k], v[k],
            across(la[k].to_radians(), lo[k].to_radians()));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
