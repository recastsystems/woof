//! wrf-core's `avo` on the lat-lon and Lambert frames gpuwm-hex's converter writes: earth-relative winds, no
//! `MAPFAC_*`, one nominal `DX` for the whole grid.
//!
//! THE BREAKAGE THIS PREVENTS (21 Dec 2026, a global hex run): without map factors every cell was taken as `DX` wide
//! and square, so the 500 hPa vorticity map of a global run had its relative vorticity 20 % too weak at 40 to 60
//! degrees and 30 to 35 % too weak at 60 to 75, against the vorticity the model itself writes on its mesh.

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use wrf_core::compute::ComputeOpts;
use wrf_core::diag::vorticity::compute_avo;
use wrf_core::file::WrfFile;

const RADIUS: f64 = 6_370_000.0;
const OMEGA: f64 = 7.292_115_9e-5;

/// Air in solid rotation at `rate` (1/s) about the axis through (pole_lat, pole_lon): its relative vorticity is
/// 2 rate cos(distance to the axis' pole), everywhere on the sphere.
fn rotation(rate: f64, pole: (f64, f64), lat: f64, lon: f64) -> (f64, f64, f64) {
    let (p, l) = (pole.0.to_radians(), pole.1.to_radians());
    let (a, o) = (lat.to_radians(), lon.to_radians());
    let u = rate * RADIUS * (p.sin() * a.cos() - p.cos() * a.sin() * (o - l).cos());
    let v = rate * RADIUS * p.cos() * (o - l).sin();
    let zeta = 2.0 * rate * (p.sin() * a.sin() + p.cos() * a.cos() * (o - l).cos());
    (u, v, zeta)
}

/// A NetCDF frame with earth-relative winds at `nz = 1` level and no map factors.
fn frame(name: &str, map_proj: i32, dx: f64, nx: usize, ny: usize, at: &dyn Fn(f64, f64) -> (f64, f64), pole: (f64, f64)) -> (std::path::PathBuf, Vec<f64>) {
    let rate = 1.0e-5;
    let mass = |j: usize, i: usize| at(j as f64, i as f64);
    let lat: Vec<f32> = (0..ny * nx).map(|k| mass(k / nx, k % nx).0 as f32).collect();
    let lon: Vec<f32> = (0..ny * nx).map(|k| mass(k / nx, k % nx).1 as f32).collect();
    let u: Vec<f32> = (0..ny * (nx + 1)).map(|k| {
        let (a, o) = at((k / (nx + 1)) as f64, (k % (nx + 1)) as f64 - 0.5);
        rotation(rate, pole, a, o).0 as f32
    }).collect();
    let v: Vec<f32> = (0..(ny + 1) * nx).map(|k| {
        let (a, o) = at((k / nx) as f64 - 0.5, (k % nx) as f64);
        rotation(rate, pole, a, o).1 as f32
    }).collect();
    let due = (0..ny * nx).map(|k| {
        let (a, o) = mass(k / nx, k % nx);
        rotation(rate, pole, a, o).2 + 2.0 * OMEGA * a.to_radians().sin()
    }).collect();
    let path = std::env::temp_dir().join(format!("avo-map-grids-{}-{name}.nc", std::process::id()));
    write_frame(&path, map_proj, dx, nx, ny, &[("XLAT", 0, lat), ("XLONG", 0, lon), ("U", 1, u), ("V", 2, v),
        ("SINALPHA", 0, vec![0.0; nx * ny]), ("COSALPHA", 0, vec![1.0; nx * ny])]);
    (path, due)
}

/// One wrfout time at one level: the named planes on the mass (0), U (1) or V (2) points.
fn write_frame(path: &std::path::Path, map_proj: i32, dx: f64, nx: usize, ny: usize, vars: &[(&str, usize, Vec<f32>)]) {
    let mut schema = Schema::new(NcFormat::Cdf5);
    schema.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![map_proj])).unwrap();
    for name in ["DX", "DY"] {
        schema.put_global_attr(name, AttrValue::Floats(vec![dx as f32])).unwrap();
    }
    let mut dim = |name: &str, size: usize| schema.def_dim(name, size, false).unwrap();
    let (time, level) = (dim("Time", 1), dim("bottom_top", 1));
    let (y, x) = (dim("south_north", ny), dim("west_east", nx));
    let (y_stag, x_stag) = (dim("south_north_stag", ny + 1), dim("west_east_stag", nx + 1));
    dim("bottom_top_stag", 2);
    let shapes = [vec![time, y, x], vec![time, level, y, x_stag], vec![time, level, y_stag, x]];
    let ids: Vec<usize> = vars.iter().map(|(name, at, _)| schema.def_var(name, NcType::Float, &shapes[*at]).unwrap()).collect();
    let mut writer = NcWriter::create(path, schema).unwrap();
    for (id, (_, _, values)) in ids.iter().zip(vars) {
        writer.write_var(*id, VarData::F32(values)).unwrap();
    }
    writer.finish().unwrap();
}

fn check(name: &str, map_proj: i32, dx: f64, nx: usize, ny: usize, at: &dyn Fn(f64, f64) -> (f64, f64)) {
    for pole in [(90.0, 0.0), (50.0, 15.0)] {
        let (path, due) = frame(name, map_proj, dx, nx, ny, at, pole);
        let file = WrfFile::open(&path).unwrap();
        let got = compute_avo(&file, 0, &ComputeOpts::default()).unwrap();
        drop(file);
        let _ = std::fs::remove_file(&path);
        assert_eq!(got.len(), nx * ny);
        let mut worst = (0.0f64, 0usize);
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let k = j * nx + i;
                let off = (got[k] - due[k]).abs();
                if !(off <= worst.0) { worst = (off, k); }
            }
        }
        // the rotation's own vorticity is 2e-5 at its pole
        let k = worst.1;
        assert!(worst.0 < 3.0e-7, "{name}, axis {pole:?}, at {:?}: {:.3e} s-1, due {:.3e}", at((k / nx) as f64, (k % nx) as f64), got[k], due[k]);
    }
}

#[test]
fn a_latitude_longitude_frame_takes_its_cells_from_the_sphere() {
    // the whole globe at 2 degrees, cell centres off the poles, as `--window global-mesh` writes it
    check("globe", 6, 222_355.0, 180, 90, &|j, i| (-89.0 + 2.0 * j, -179.0 + 2.0 * i));
    // a regional window at 55 to 75 N
    check("region", 6, 27_794.0, 80, 80, &|j, i| (55.0 + 0.25 * j, 0.25 * i));
}

#[test]
fn a_frame_turned_from_north_keeps_its_earth_winds_on_the_earth() {
    // rows turned 30 degrees from east about (45 N, 10 E), 20 km cells, as a wide Lambert window's are at its sides
    let turn = 30.0f64.to_radians();
    let degree = RADIUS.to_radians();
    let at = move |j: f64, i: f64| {
        let (x, y) = (20_000.0 * (i - 10.0), 20_000.0 * (j - 10.0));
        let lat = 45.0 + (x * turn.sin() + y * turn.cos()) / degree;
        (lat, 10.0 + (x * turn.cos() - y * turn.sin()) / (degree * lat.to_radians().cos()))
    };
    check("turned", 1, 20_000.0, 21, 21, &at);
}
