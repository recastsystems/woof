//! One frame of a WRF-shaped history: its identity, its grid and the columns
//! the radar operator needs.
//!
//! The history is a regional run's own file or a hex run's conversion onto a
//! Lambert or latitude-longitude grid; both carry the same names.  Volumes are
//! `[level][south_north][west_east]`, level 0 at the ground.

use std::path::Path;

use rayon::prelude::*;
use rw_grib2export::grid::Projection;
use rw_mlexport::times;

use crate::{fail, refuse, Result};

/// WRF's gravity, the one that turns geopotential into its heights.
const G: f64 = 9.81;

/// Frame identity, read before any volume.
#[derive(Clone, Debug)]
pub struct Meta {
    pub domain: String,
    pub valid: i64,
    pub start: i64,
    pub projection: Projection,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    /// `MP_PHYSICS`.
    pub scheme: i32,
    pub title: Option<String>,
}

/// The state one frame's radar fields come from.
pub struct Columns {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub pressure: Vec<f32>,
    /// K.  Heights and temperature are float64: a level's interpolation
    /// weight is a difference of two of them, and where a 60 dBZ level sits
    /// beside an empty one a float32 weight moves the result by more than the
    /// file's packing step.
    pub temperature: Vec<f64>,
    pub vapor: Vec<f32>,
    /// Mass-level height above sea level, m.
    pub height: Vec<f64>,
    pub terrain: Vec<f64>,
    pub t2: Option<Vec<f32>>,
    pub skin: Option<Vec<f32>>,
    pub psfc: Option<Vec<f32>>,
    /// The scheme's own 10 cm reflectivity, dBZ.
    pub refl: Option<Vec<f32>>,
    pub cloud: Option<Vec<f32>>,
    /// Rain, snow, ice, graupel, hail (the operator's species order).
    pub mass: [Option<Vec<f32>>; 5],
    pub number: [Option<Vec<f32>>; 5],
    /// Graupel and hail particle volume.
    pub volume: [Option<Vec<f32>>; 2],
    pub p3: Option<P3Ice>,
    /// WRF's specific volume, where the history carries it.
    pub specific_volume: Option<Vec<f32>>,
    pub planes: Vec<(&'static str, Vec<f32>)>,
    /// Every microphysics field the file holds, for the scheme's capability.
    pub present: Vec<String>,
}

/// P3's extra ice state.
pub struct P3Ice {
    pub rime: Vec<f32>,
    pub rime_volume: Vec<f32>,
    /// The transported sqrt(number x sixth moment) (three-moment P3).
    pub moment6: Option<Vec<f32>>,
    /// Mass, number, rime mass, rime volume of the second ice category.
    pub second: Option<[Vec<f32>; 4]>,
}

const PLANES: [&str; 3] = ["HAILCAST_DIAM_MAX", "HAIL_MAXK1", "HAIL_MAX2D"];
const MICROPHYSICS: [&str; 21] = [
    "QCLOUD", "QRAIN", "QICE", "QICE2", "QSNOW", "QGRAUP", "QGRAUPEL", "QHAIL", "QNCLOUD", "QNDROP", "QNRAIN", "QNICE",
    "QNICE2", "QNSNOW", "QNGRAUPEL", "QNGRAUP", "QNHAIL", "QIR", "QIB", "QVGRAUPEL", "QVHAIL",
];

fn attr_f64(file: &netcrust::File, name: &str) -> Option<f64> {
    file.attribute(name).and_then(|a| a.as_f64())
}

fn attr_text(file: &netcrust::File, name: &str) -> Option<String> {
    file.attribute(name).and_then(|a| a.as_string().map(|s| s.trim_end_matches('\0').trim().to_owned())).filter(|s| !s.is_empty())
}

fn open(path: &Path) -> Result<netcrust::File> {
    netcrust::File::open(path).map_err(|e| fail(format!("open {}: {e}", path.display())))
}

/// A one-record variable as f32, with a declared fill value read as missing
/// (a hex window's cells off the mesh).
fn read(file: &netcrust::File, name: &str, expected: usize) -> Result<Option<Vec<f32>>> {
    let Some(var) = file.variable(name) else { return Ok(None) };
    let promoted = || -> Result<Vec<f32>> {
        let a = file.read_array_f64(name).map_err(|e| fail(format!("read {name}: {e}")))?;
        Ok(a.values().par_iter().map(|&v| v as f32).collect())
    };
    let mut values: Vec<f32> = match var.dtype() {
        netcrust::DataType::F32 => match file.read_array::<f32>(name) {
            Ok(a) => a.iter().copied().collect(),
            Err(_) => promoted()?,
        },
        _ => promoted()?,
    };
    if values.len() != expected {
        return Err(refuse(format!(
            "{name} holds {} values where this grid has {expected}, so its cells cannot be placed",
            values.len()
        )));
    }
    let fill = var.attribute("_FillValue").or_else(|| var.attribute("missing_value")).and_then(|a| a.as_f64());
    if let Some(f) = fill.filter(|f| f.is_finite()) {
        values.par_iter_mut().for_each(|v| {
            if f64::from(*v) == f {
                *v = f32::NAN
            }
        });
    }
    Ok(Some(values))
}

/// The frame's MP_PHYSICS: what the history declares; else what the caller
/// names; else P3 where its rime pair is, because only P3 has one.
///
/// THE BREAKAGE THIS PREVENTS (2026-12-15): a hex history declares no scheme
/// number, so every converted hex forecast was refused.
fn scheme(file: &netcrust::File, here: &str, named: Option<i32>) -> Result<i32> {
    if let Some(declared) = attr_f64(file, "MP_PHYSICS").map(|v| v as i32) {
        return match named {
            Some(n) if n != declared => Err(refuse(format!("{here} says MP_PHYSICS {declared}, not the {n} of --microphysics; leave the option out"))),
            _ => Ok(declared),
        };
    }
    let has = |name: &str| file.variable(name).is_some();
    let p3 = has("QIR") && has("QIB") && !has("QIR2") && !has("QZI");
    match named {
        Some(n) if p3 && n != 50 => Err(refuse(format!("{here} carries QIR and QIB, which only P3 (50) has, not the {n} of --microphysics; leave the option out"))),
        Some(n) => Ok(n),
        None if p3 => Ok(50),
        None => Err(refuse(format!(
            "{here} has no MP_PHYSICS attribute, and the particle sizes behind every dual-polarisation value depend on the scheme; name it with --microphysics (6 WSM6, 8 or 28 Thompson, 18 NSSL, 900 TEMPO: the scheme the forecast ran)"
        ))),
    }
}

pub fn meta(path: &Path, hint: Option<&(String, i64)>, microphysics: Option<i32>) -> Result<Meta> {
    let file = open(path)?;
    let here = path.display();
    let stamps = file.read_strings("Times").map_err(|e| refuse(format!("{here} has no readable Times ({e}), so its valid time is unknown")))?;
    if stamps.len() != 1 {
        return Err(refuse(format!(
            "{here} holds {} times; this export reads one frame per history file, and guessing which record to take would mislabel the output",
            stamps.len()
        )));
    }
    let valid = times::parse_named(stamps[0].trim_end_matches('\0').trim(), "Times")?;
    let start_text = attr_text(&file, "SIMULATION_START_DATE")
        .or_else(|| attr_text(&file, "START_DATE"))
        .ok_or_else(|| refuse(format!("{here} has no SIMULATION_START_DATE, so the GRIB reference time and forecast hour cannot be set")))?;
    let start = times::parse_named(&start_text, "SIMULATION_START_DATE")?;
    let dim = |name: &str| file.dimension(name).map(|d| d.len()).ok_or_else(|| refuse(format!("{here} has no {name} dimension, so it holds no model columns")));
    let (nx, ny, nz) = (dim("west_east")?, dim("south_north")?, dim("bottom_top")?);
    let f64s = |name: &str| -> Result<Vec<f64>> {
        file.variable(name).ok_or_else(|| refuse(format!("{here} has no {name}, so no grid point can be placed")))?;
        file.read_f64_first_record_or_all(name).map_err(|e| fail(format!("read {name}: {e}")))
    };
    let scheme = scheme(&file, &here.to_string(), microphysics)?;
    let domain = match hint {
        Some((d, _)) => d.clone(),
        None => format!("d{:02}", attr_f64(&file, "GRID_ID").map_or(1, |v| v as i64)),
    };
    let attr = |name: &str, default: f64| attr_f64(&file, name).unwrap_or(default);
    Ok(Meta {
        domain,
        valid,
        start,
        projection: Projection {
            map_proj: attr("MAP_PROJ", -1.0) as i32,
            truelat1: attr("TRUELAT1", 0.0),
            truelat2: attr("TRUELAT2", 0.0),
            stand_lon: attr("STAND_LON", 0.0),
            pole_lat: attr("POLE_LAT", 90.0),
            pole_lon: attr("POLE_LON", 0.0),
            dx: attr("DX", 0.0),
            dy: attr("DY", 0.0),
        },
        nx,
        ny,
        nz,
        lat: f64s("XLAT")?,
        lon: f64s("XLONG")?,
        scheme,
        title: attr_text(&file, "TITLE"),
    })
}

pub fn columns(path: &Path, m: &Meta) -> Result<Columns> {
    let file = open(path)?;
    let cells = m.nx * m.ny;
    let mass = cells * m.nz;
    let stagger = cells * (m.nz + 1);
    let volume = |name: &str| read(&file, name, mass);
    let first = |names: &[&str]| -> Result<Option<Vec<f32>>> {
        for n in names {
            if let Some(v) = volume(n)? {
                return Ok(Some(v));
            }
        }
        Ok(None)
    };
    let need = |name: &str| -> Result<Vec<f32>> {
        volume(name)?.ok_or_else(|| {
            refuse(format!(
                "the history carries no {name}; this export needs the model columns (P, PB, T, PH, PHB, QVAPOR, QRAIN), which the full and severe history presets keep"
            ))
        })
    };
    let mut pressure = need("P")?;
    let base = need("PB")?;
    pressure.par_iter_mut().zip(&base).for_each(|(p, b)| *p += b);
    drop(base);
    let theta = need("T")?;
    // The exponent the operator's own reader uses for the scheme family, so a
    // cell here scatters as it does in the radar simulator.
    let kappa = if m.scheme >= 50 { 287.15 / 1005.0 } else { 2.0 / 7.0 };
    let temperature: Vec<f64> = theta.par_iter().zip(&pressure).map(|(t, p)| (f64::from(*t) + 300.0) * (f64::from(*p) * 1.0e-5).powf(kappa)).collect();
    drop(theta);
    let geopotential = |name: &str| -> Result<Vec<f32>> {
        read(&file, name, stagger)?.ok_or_else(|| refuse(format!("the history carries no {name}, so no model level has a height")))
    };
    let (ph, phb) = (geopotential("PH")?, geopotential("PHB")?);
    let interface = |i: usize| f64::from(ph[i]) + f64::from(phb[i]);
    let height: Vec<f64> = (0..mass).into_par_iter().map(|i| 0.5 * (interface(i) + interface(i + cells)) / G).collect();
    let ground: Vec<f64> = (0..cells).map(|i| interface(i) / G).collect();
    drop((ph, phb));
    let plane = |name: &str| read(&file, name, cells);
    // A hex history can write its terrain as 0; the coordinate's lowest
    // interface is the ground it ran on, for either engine.
    let terrain = ground;
    let rime = volume("QIR")?;
    let rime_volume = volume("QIB")?;
    let p3 = match (rime, rime_volume) {
        (Some(rime), Some(rime_volume)) => {
            let second = match (volume("QICE2")?, volume("QNICE2")?, volume("QIR2")?, volume("QIB2")?) {
                (Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
                _ => None,
            };
            Some(P3Ice { rime, rime_volume, moment6: volume("QZI")?, second })
        }
        _ => None,
    };
    let mut planes = Vec::new();
    for name in PLANES {
        if let Some(v) = plane(name)? {
            planes.push((name, v));
        }
    }
    Ok(Columns {
        nx: m.nx,
        ny: m.ny,
        nz: m.nz,
        pressure,
        temperature,
        vapor: need("QVAPOR")?,
        height,
        terrain,
        t2: plane("T2")?,
        skin: plane("TSK")?,
        psfc: plane("PSFC")?,
        refl: volume("REFL_10CM")?,
        cloud: volume("QCLOUD")?,
        mass: [Some(need("QRAIN")?), volume("QSNOW")?, volume("QICE")?, first(&["QGRAUP", "QGRAUPEL"])?, volume("QHAIL")?],
        number: [volume("QNRAIN")?, volume("QNSNOW")?, volume("QNICE")?, first(&["QNGRAUPEL", "QNGRAUP"])?, volume("QNHAIL")?],
        volume: [volume("QVGRAUPEL")?, volume("QVHAIL")?],
        p3,
        specific_volume: if m.scheme == 18 { volume("ALT")? } else { None },
        planes,
        present: MICROPHYSICS.iter().filter(|n| file.variable(n).is_some()).map(|n| (*n).to_owned()).collect(),
    })
}

impl Columns {
    pub fn cells(&self) -> usize {
        self.nx * self.ny
    }

    pub fn plane(&self, name: &str) -> Option<&[f32]> {
        self.planes.iter().find(|(n, _)| *n == name).map(|(_, v)| v.as_slice())
    }

    /// Mass-level height above ground, m.
    pub fn above_ground(&self, k: usize, cell: usize) -> f64 {
        self.height[k * self.cells() + cell] - self.terrain[cell]
    }
}
