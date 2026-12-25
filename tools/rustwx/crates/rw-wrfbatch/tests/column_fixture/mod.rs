//! A wrfout frame whose columns are given as functions of height, for tests that know the answer: hydrostatic, 45
//! layers to 16 km, `NY` x `NX` cells 0.03 degrees apart, no grid rotation.
#![allow(dead_code)]
use std::path::{Path, PathBuf};

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

pub const NX: usize = 6;
pub const NY: usize = 6;
pub const NZ: usize = 45;
pub const G: f64 = 9.81;
pub const RD: f64 = 287.0;
/// Grid metres per metre on the earth, everywhere; the air's vertical wind, m/s, everywhere.
pub const MAP_FACTOR: f64 = 1.05;
pub const UPDRAFT: f64 = 5.0;

/// One frame: every function takes metres, `z` above sea level and `h` above the ground.
pub struct Frame<'a> {
    pub south_lat: f64,
    pub west_lon: f64,
    /// Pressure at sea level, Pa.
    pub sea_level_pa: f64,
    /// Terrain (m) of cell `(y, x)`.
    pub terrain: &'a dyn Fn(usize, usize) -> f64,
    /// Temperature (K) at `z`, for the hydrostatic pressure too.
    pub temperature: &'a dyn Fn(f64) -> f64,
    /// Vapour mixing ratio (kg/kg) at `z`.
    pub vapour: &'a dyn Fn(f64) -> f64,
    /// Wind (m/s) at `(z, h)`; the 10 m wind is `(terrain + 10, 10)`.
    pub wind: &'a dyn Fn(f64, f64) -> (f64, f64),
}

impl Frame<'_> {
    /// Full pressure (Pa) at height `z`, by small hydrostatic steps from sea level.
    pub fn pressure(&self, z: f64) -> f64 {
        let steps = (z.abs() / 5.0).ceil().max(1.0) as usize;
        let dz = z / steps as f64;
        let mut lnp = self.sea_level_pa.ln();
        for step in 0..steps {
            let middle = (step as f64 + 0.5) * dz;
            let r = (self.vapour)(middle);
            lnp -= G * dz / (RD * (self.temperature)(middle) * (1.0 + r / 0.6217) / (1.0 + r));
        }
        lnp.exp()
    }

    pub fn write(&self, dir: &Path) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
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
        for (name, value) in [("MAP_PROJ", 6i32), ("GRID_ID", 1), ("PARENT_ID", 0)] {
            schema.put_global_attr(name, AttrValue::Ints(vec![value])).unwrap();
        }
        for (name, value) in [("DX", 3335.8f32), ("DY", 3335.8), ("TRUELAT1", 38.0), ("TRUELAT2", 38.0), ("STAND_LON", 0.0),
                              ("CEN_LAT", self.south_lat as f32), ("CEN_LON", self.west_lon as f32), ("POLE_LAT", 90.0),
                              ("POLE_LON", 0.0)] {
            schema.put_global_attr(name, AttrValue::Floats(vec![value])).unwrap();
        }
        let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
        let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut put = |name: &str, dims: &[usize], units: &str, values: Vec<f64>| {
            let id = schema.def_var(name, NcType::Float, dims).unwrap();
            schema.put_var_attr(id, "units", AttrValue::Text(units.into())).unwrap();
            rows.push((id, values.into_iter().map(|v| v as f32).collect()));
        };
        let plane = [time, sn, we];
        let cells: Vec<(usize, usize)> = (0..NY).flat_map(|y| (0..NX).map(move |x| (y, x))).collect();
        let over = |f: &dyn Fn(usize, usize) -> f64| cells.iter().map(|&(y, x)| f(y, x)).collect::<Vec<f64>>();
        let top = 16_000.0;
        let agl: Vec<f64> = (0..=NZ).map(|k| top * (k as f64 / NZ as f64).powf(1.5)).collect();
        let stag = |k: usize, y: usize, x: usize| (self.terrain)(y, x) + agl[k];
        let mass = |k: usize, y: usize, x: usize| 0.5 * (stag(k, y, x) + stag(k + 1, y, x));
        let volume = |f: &dyn Fn(usize, usize, usize) -> f64| {
            (0..NZ).flat_map(|k| cells.iter().map(move |&(y, x)| (k, y, x))).map(|(k, y, x)| f(k, y, x)).collect::<Vec<f64>>()
        };
        put("XLAT", &plane, "degree_north", over(&|y, _| self.south_lat + 0.03 * y as f64));
        put("XLONG", &plane, "degree_east", over(&|_, x| self.west_lon + 0.03 * x as f64));
        put("HGT", &plane, "m", over(&|y, x| (self.terrain)(y, x)));
        put("PSFC", &plane, "Pa", over(&|y, x| self.pressure((self.terrain)(y, x))));
        put("T2", &plane, "K", over(&|y, x| (self.temperature)((self.terrain)(y, x) + 2.0)));
        put("Q2", &plane, "kg kg-1", over(&|y, x| (self.vapour)((self.terrain)(y, x) + 2.0)));
        put("U10", &plane, "m s-1", over(&|y, x| (self.wind)((self.terrain)(y, x) + 10.0, 10.0).0));
        put("V10", &plane, "m s-1", over(&|y, x| (self.wind)((self.terrain)(y, x) + 10.0, 10.0).1));
        put("SINALPHA", &plane, "1", over(&|_, _| 0.0));
        put("COSALPHA", &plane, "1", over(&|_, _| 1.0));
        put("MAPFAC_M", &plane, "1", over(&|_, _| MAP_FACTOR));
        let three = [time, bt, sn, we];
        let pressure = volume(&|k, y, x| self.pressure(mass(k, y, x)));
        let temperature = volume(&|k, y, x| (self.temperature)(mass(k, y, x)));
        put("T", &three, "K", temperature.iter().zip(&pressure).map(|(t, p)| t * (1.0e5 / p).powf(RD / 1004.5) - 300.0).collect());
        put("PB", &three, "Pa", pressure);
        put("P", &three, "Pa", vec![0.0; NZ * cells.len()]);
        put("QVAPOR", &three, "kg kg-1", volume(&|k, y, x| (self.vapour)(mass(k, y, x))));
        for name in ["QCLOUD", "QRAIN", "QICE", "QSNOW"] {
            put(name, &three, "kg kg-1", vec![0.0; NZ * cells.len()]);
        }
        let interfaces = |f: &dyn Fn(usize, usize, usize) -> f64| {
            (0..=NZ).flat_map(|k| cells.iter().map(move |&(y, x)| (k, y, x))).map(|(k, y, x)| f(k, y, x)).collect::<Vec<f64>>()
        };
        put("PHB", &[time, bts, sn, we], "m2 s-2", interfaces(&|k, y, x| 9.80665 * stag(k, y, x)));
        put("PH", &[time, bts, sn, we], "m2 s-2", interfaces(&|_, _, _| 0.0));
        put("W", &[time, bts, sn, we], "m s-1", interfaces(&|_, _, _| UPDRAFT));
        // The winds on their faces, each at the mean height of the two cells beside it.
        let face = |k: usize, a: (usize, usize), b: (usize, usize)| {
            let (za, zb) = (mass(k, a.0, a.1), mass(k, b.0, b.1));
            let ground = 0.5 * ((self.terrain)(a.0, a.1) + (self.terrain)(b.0, b.1));
            let z = 0.5 * (za + zb);
            (self.wind)(z, z - ground)
        };
        let mut u = Vec::new();
        let mut v = Vec::new();
        for k in 0..NZ {
            for y in 0..NY {
                for x in 0..=NX {
                    u.push(face(k, (y, x.saturating_sub(1)), (y, x.min(NX - 1))).0);
                }
            }
            for y in 0..=NY {
                for x in 0..NX {
                    v.push(face(k, (y.saturating_sub(1), x), (y.min(NY - 1), x)).1);
                }
            }
        }
        put("U", &[time, bt, sn, wes], "m s-1", u);
        put("V", &[time, bt, sns, we], "m s-1", v);
        let mut writer = NcWriter::create(&path, schema).unwrap();
        writer.write_record(0, times, VarData::Char(b"2026-05-20_21:00:00")).unwrap();
        for (id, values) in &rows {
            writer.write_record(0, *id, VarData::F32(values)).unwrap();
        }
        writer.finish().unwrap();
        path
    }
}

/// A folder of this test's own, removed by the caller.
pub fn folder(tag: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("rw-column-{tag}-{}-{nonce}", std::process::id()))
}

/// The named planes a map of this frame draws; `core:name` is wrf-core's own diagnostic of that name (its first plane).
pub fn planes(path: &Path, names: &[&str]) -> std::collections::BTreeMap<String, Vec<f32>> {
    let file = wrf_core::WrfFile::open(path).unwrap();
    let (core, maps): (Vec<&str>, Vec<&str>) = names.iter().partition(|name| name.starts_with("core:"));
    let (planes, notes) = rw_wrfbatch::wrf_process::map_planes(&file, path, 0, &maps).unwrap();
    for name in maps {
        assert!(planes.contains_key(name), "no {name}: {notes:?}");
    }
    let mut out: std::collections::BTreeMap<String, Vec<f32>> =
        planes.into_iter().map(|(name, plane)| (name, plane.values)).collect();
    for name in core {
        let data = wrf_core::getvar(&file, &name[5..], Some(0), &wrf_core::ComputeOpts::default()).unwrap().data;
        out.insert(name.to_string(), data.iter().map(|v| *v as f32).collect());
        if data.len() == 2 * NX * NY {
            out.insert(format!("{name}:v"), data[NX * NY..].iter().map(|v| *v as f32).collect());
        }
    }
    out
}
