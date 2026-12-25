//! Hourly forcing on a regular grid from a finished forecast's own wrfout frames.
//! Rust owns the NetCDF reads, the wind rotation, the interpolation and the accumulations.
use crate::{Result, State, hash, publish};
use chrono::{DateTime, NaiveDateTime, Timelike};
use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
};

/// GPCP v2.3 1991-2020 mean annual precipitation, mm: 72 latitudes from 88.75 S, 144 longitudes from 1.25 E, float32
/// little-endian. The twelve monthly means (NOAA PSL, public domain; SOURCES.md) times the days of a 365.25-day year.
const ANNUAL_RAIN: &[u8] = include_bytes!("annual_rain_gpcp.f32");
pub const ANNUAL_RAIN_SOURCE: &str =
    "GPCP v2.3 1991-2020 mean annual precipitation, 2.5 degrees (NOAA PSL)";
const HOUR: i64 = 3600;
/// Frames further apart than this are not joined by straight lines: a day's weather has no shape between them.
const LONGEST_GAP: i64 = 6 * HOUR;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    frames: Vec<PathBuf>,
    /// Degrees between target points; the model's own grid length when absent.
    spacing_degrees: Option<f64>,
    /// Whole hours of standard time; the grid centre's own when absent.
    utc_offset_hours: Option<i32>,
    /// One value for every cell in place of the packaged normals.
    annual_rain_mm: Option<f64>,
    /// The state of an earlier run, whose grid, clock and rainfall this forcing continues.
    state_in: Option<PathBuf>,
    output: PathBuf,
    annual_rain_output: PathBuf,
    receipt: PathBuf,
}
struct Grid {
    nx: usize,
    ny: usize,
    lat: Vec<f64>,
    /// Unwrapped about the grid centre.
    lon: Vec<f64>,
    cosa: Vec<f64>,
    sina: Vec<f64>,
    land: Vec<f64>,
    dx: f64,
}
/// Where one target point lies on the model grid: the lower corner and the weights.
#[derive(Clone, Copy)]
struct Place {
    i: usize,
    j: usize,
    wx: f64,
    wy: f64,
}
impl Place {
    fn of(&self, v: &[f64], nx: usize) -> f64 {
        let k = self.j * nx + self.i;
        (v[k] * (1. - self.wx) + v[k + 1] * self.wx) * (1. - self.wy)
            + (v[k + nx] * (1. - self.wx) + v[k + nx + 1] * self.wx) * self.wy
    }
}
/// One hour, or one frame, on the target grid: T2 and D2 K, earth winds m/s, then rain (mm) and sunshine.
#[derive(Clone)]
struct Planes([Vec<f32>; 6]);

fn near(lon: f64, centre: f64) -> f64 {
    centre + (lon - centre + 180.).rem_euclid(360.) - 180.
}
fn grid(path: &Path) -> Result<Grid> {
    let n = netcrust::open(path)?;
    let shape = n
        .variable("XLAT")
        .ok_or("a wrfout frame needs XLAT")?
        .shape();
    let [ny, nx] = shape[shape.len() - 2..] else {
        return Err("XLAT is not a map".into());
    };
    if nx < 3 || ny < 3 {
        return Err("the forecast grid is too small to interpolate".into());
    }
    let lat = n.read_f64_first_record_or_all("XLAT")?;
    let mut lon = n.read_f64_first_record_or_all("XLONG")?;
    let centre = lon[(ny / 2) * nx + nx / 2];
    lon.iter_mut().for_each(|v| *v = near(*v, centre));
    let flat = |name: &str, or: f64| -> Result<Vec<f64>> {
        if n.variable(name).is_some() {
            Ok(n.read_f64_first_record_or_all(name)?)
        } else {
            Ok(vec![or; nx * ny])
        }
    };
    let dx = n
        .attribute("DX")
        .and_then(|a| a.value().as_f64())
        .ok_or("a wrfout frame needs DX")?;
    Ok(Grid {
        cosa: flat("COSALPHA", 1.)?,
        sina: flat("SINALPHA", 0.)?,
        land: flat("LANDMASK", 1.)?,
        nx,
        ny,
        lat,
        lon,
        dx,
    })
}
/// The largest latitude-longitude box that lies wholly on the model grid.
fn inside(g: &Grid) -> [f64; 4] {
    let (mut south, mut north, mut west, mut east) = (
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
    );
    for i in 0..g.nx {
        south = south.max(g.lat[i]);
        north = north.min(g.lat[(g.ny - 1) * g.nx + i]);
    }
    for j in 0..g.ny {
        west = west.max(g.lon[j * g.nx]);
        east = east.min(g.lon[j * g.nx + g.nx - 1]);
    }
    [south, north, west, east]
}
fn axis(from: f64, to: f64, step: f64) -> Vec<f64> {
    // On whole multiples of the spacing, so two runs over one place share their points.
    let first = (from / step).ceil() as i64;
    let last = (to / step).floor() as i64;
    (first..=last).map(|k| k as f64 * step).collect()
}
/// Newton's search for a target on the model's own XLAT and XLONG, from a first guess.
fn place(g: &Grid, lat: f64, lon: f64, guess: (f64, f64)) -> Option<Place> {
    let (mut x, mut y) = guess;
    for _ in 0..40 {
        x = x.clamp(0., (g.nx - 1) as f64);
        y = y.clamp(0., (g.ny - 1) as f64);
        let i = (x as usize).min(g.nx - 2);
        let j = (y as usize).min(g.ny - 2);
        let p = Place {
            i,
            j,
            wx: x - i as f64,
            wy: y - j as f64,
        };
        let k = j * g.nx + i;
        let (a, b) = (p.of(&g.lat, g.nx), p.of(&g.lon, g.nx));
        let slope = |v: &[f64]| {
            (
                (v[k + 1] - v[k]) * (1. - p.wy) + (v[k + g.nx + 1] - v[k + g.nx]) * p.wy,
                (v[k + g.nx] - v[k]) * (1. - p.wx) + (v[k + g.nx + 1] - v[k + 1]) * p.wx,
            )
        };
        let ((ax, ay), (bx, by)) = (slope(&g.lat), slope(&g.lon));
        let det = ax * by - ay * bx;
        if det == 0. || !det.is_finite() {
            return None;
        }
        let (dx, dy) = (
            ((lat - a) * by - (lon - b) * ay) / det,
            ((lon - b) * ax - (lat - a) * bx) / det,
        );
        if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
            return Some(p);
        }
        x += dx;
        y += dy;
    }
    None
}
fn stamps(path: &Path) -> Result<Vec<i64>> {
    netcrust::open(path)?
        .read_strings("Times")?
        .iter()
        .map(|s| {
            let s = s.trim_end_matches('\0').trim();
            Ok(NaiveDateTime::parse_from_str(s, "%Y-%m-%d_%H:%M:%S")
                .map_err(|e| format!("{}: Times holds {s:?}: {e}", path.display()))?
                .and_utc()
                .timestamp())
        })
        .collect()
}
/// One frame on the target grid. Rain is the run's whole accumulation, sunshine the instant's W m-2.
fn frame(path: &Path, record: usize, g: &Grid, places: &[Place]) -> Result<Planes> {
    let n = netcrust::open(path)?;
    let read = |name: &str| -> Result<Vec<f64>> {
        n.variable(name).ok_or(format!(
            "{} has no {name}, which fire danger needs",
            path.display()
        ))?;
        let v = n
            .read_array_f64_record_or_all(name, record as u64)?
            .into_values();
        if v.len() != g.nx * g.ny {
            return Err(format!("{}: {name} is not on the forecast grid", path.display()).into());
        }
        Ok(v)
    };
    let stays = |name: &str, first: f64| -> Result<bool> {
        let v = read(name)?[0];
        Ok((v - first).abs() < 1e-3 || (near(v, first) - first).abs() < 1e-3)
    };
    if !stays("XLAT", g.lat[0])? || !stays("XLONG", g.lon[0])? {
        return Err(
            "this domain moves during the forecast; fire danger needs one that stays in place"
                .into(),
        );
    }
    // A precipitation amount with what the run emptied into its bucket counter added back.
    let whole = |name: &str| -> Result<Vec<f64>> {
        let mut v = read(name)?;
        if let Some(counter) =
            rustwx_calc::buckets::counter_of(name).filter(|c| n.variable(c).is_some())
        {
            let mm = n.attribute("BUCKET_MM").and_then(|a| a.as_f64());
            rustwx_calc::buckets::refill(name, &mut v, &read(counter)?, mm)
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(v)
    };
    let names = ["T2", "Q2", "PSFC", "U10", "V10", "RAINNC", "SWDOWN"];
    let v: Vec<Vec<f64>> = names.par_iter().map(|n| whole(n)).collect::<Result<_>>()?;
    let mut rain = v[5].clone();
    for more in ["RAINC", "RAINSH"] {
        if n.variable(more).is_some() {
            whole(more)?.iter().zip(&mut rain).for_each(|(a, r)| *r += a);
        }
    }
    let (mut u, mut w) = (v[3].clone(), v[4].clone());
    for k in 0..u.len() {
        (u[k], w[k]) = (
            u[k] * g.cosa[k] - w[k] * g.sina[k],
            w[k] * g.cosa[k] + u[k] * g.sina[k],
        );
    }
    let on = |field: &[f64]| -> Vec<f32> {
        places
            .par_iter()
            .map(|p| p.of(field, g.nx) as f32)
            .collect()
    };
    let t = on(&v[0]);
    let (q, p) = (on(&v[1]), on(&v[2]));
    let d = (0..t.len())
        .map(|i| {
            // The inverse of the vapour pressure the indices take their humidity from (main.rs).
            let (q, p, t) = (q[i].max(1e-8) as f64, p[i] as f64, t[i] as f64);
            let x = (q * p / (0.622 + q) / 610.94).ln();
            (243.04 * x / (17.625 - x) + 273.15).min(t) as f32
        })
        .collect();
    Ok(Planes([
        t,
        d,
        on(&u),
        on(&w),
        on(&rain),
        on(&v[6]).into_iter().map(|s| s.max(0.)).collect(),
    ]))
}
/// The hour that ends `at`, between two frames: straight lines in time, the frames' own rain and mean sunshine.
fn hour(a: &Planes, b: &Planes, ta: i64, tb: i64, at: i64) -> Planes {
    let whole = (tb - ta) as f32;
    let w = (at - ta) as f32 / whole;
    let back = w - HOUR as f32 / whole;
    let line = |k: usize, w: f32| -> Vec<f32> {
        a.0[k]
            .par_iter()
            .zip(&b.0[k])
            .map(|(x, y)| x * (1. - w) + y * w)
            .collect()
    };
    let sun = line(5, w)
        .into_iter()
        .zip(line(5, back))
        .map(|(x, y)| (x + y) * 0.5 * HOUR as f32)
        .collect();
    let rain = a.0[4]
        .par_iter()
        .zip(&b.0[4])
        .map(|(x, y)| (y - x).max(0.) * HOUR as f32 / whole / 1000.)
        .collect();
    Planes([line(0, w), line(1, w), line(2, w), line(3, w), rain, sun])
}
fn annual_rain(lat: &[f64], lon: &[f64]) -> Vec<f64> {
    let at = |j: usize, i: usize| {
        let k = 4 * (j * 144 + i);
        f32::from_le_bytes(ANNUAL_RAIN[k..k + 4].try_into().unwrap()) as f64
    };
    let mut out = Vec::with_capacity(lat.len() * lon.len());
    for y in lat {
        let f = ((y + 88.75) / 2.5).clamp(0., 71.);
        let (j, wy) = ((f as usize).min(70), f - (f as usize).min(70) as f64);
        for x in lon {
            let g = (x - 1.25).rem_euclid(360.) / 2.5;
            let (i, wx) = (g as usize % 144, g.fract());
            let e = (i + 1) % 144;
            out.push(
                (at(j, i) * (1. - wx) + at(j, e) * wx) * (1. - wy)
                    + (at(j + 1, i) * (1. - wx) + at(j + 1, e) * wx) * wy,
            );
        }
    }
    out
}
fn clock(t: i64) -> String {
    DateTime::from_timestamp(t, 0)
        .map(|t| t.format("%Y-%m-%d %HZ").to_string())
        .unwrap_or_default()
}

pub fn run(path: &Path) -> Result<()> {
    let r: Request = serde_json::from_slice(&fs::read(path)?)?;
    for p in [&r.output, &r.annual_rain_output, &r.receipt] {
        if p.exists() {
            return Err(format!("preserving existing {}", p.display()).into());
        }
    }
    let first = r.frames.first().ok_or("no wrfout frames")?;
    let g = grid(first)?;
    let centre = g.lon[(g.ny / 2) * g.nx + g.nx / 2];
    let held: Option<State> = r
        .state_in
        .as_ref()
        .map(|p| -> Result<State> { Ok(serde_json::from_slice(&fs::read(p)?)?) })
        .transpose()?;
    let (lat, lon) = if let Some(s) = &held {
        (s.latitude.clone(), s.longitude.clone())
    } else {
        let step = r
            .spacing_degrees
            .unwrap_or((g.dx / 111_195. * 1e4).round() / 1e4);
        if !step.is_finite() || step <= 0. {
            return Err("spacing_degrees must be positive".into());
        }
        let [south, north, west, east] = inside(&g);
        // The indices' axes run from -180 to 180: a grid across the date line keeps its larger side.
        let turn = 360. * ((centre + 180.) / 360.).floor();
        let (low, high) = ((west - turn).max(-180.), (east - turn).min(180.));
        (axis(south, north, step), axis(low, high, step))
    };
    if lat.len() < 2 || lon.len() < 2 {
        return Err("the target spacing leaves no regular grid inside the forecast's".into());
    }
    let places: Vec<Place> = lat
        .par_iter()
        .map(|y| {
            let mut guess = (g.nx as f64 / 2., g.ny as f64 / 2.);
            lon.iter()
                .map(|x| {
                    let p = place(&g, *y, near(*x, centre), guess)
                        .ok_or(format!("{y} N {x} E is not on the forecast grid"))?;
                    guess = (p.i as f64 + p.wx, p.j as f64 + p.wy);
                    Ok(p)
                })
                .collect::<std::result::Result<Vec<_>, String>>()
        })
        .collect::<std::result::Result<Vec<_>, String>>()?
        .concat();
    let offset = match (&held, r.utc_offset_hours) {
        (Some(s), _) => s.utc_offset_hours,
        (None, Some(v)) => v,
        (None, None) => (near(centre, 0.) / 15.).round() as i32,
    };
    let mut frames: Vec<(i64, usize, usize)> = vec![];
    for (f, p) in r.frames.iter().enumerate() {
        frames.extend(
            stamps(p)?
                .into_iter()
                .enumerate()
                .filter(|(_, t)| t % HOUR == 0)
                .map(|(k, t)| (t, f, k)),
        );
    }
    frames.sort();
    // A later file of the same instant (a resumed segment) is the one that stands.
    let mut kept: Vec<(i64, usize, usize)> = vec![];
    for row in frames {
        if kept.last().is_some_and(|k| k.0 == row.0) {
            kept.pop();
        }
        kept.push(row);
    }
    if kept.len() < 2 {
        return Err("the forecast has fewer than two frames on whole hours".into());
    }
    if let Some(w) = kept.windows(2).find(|w| w[1].0 - w[0].0 > LONGEST_GAP) {
        return Err(format!("the forecast has no frame between {} and {}; fire danger needs one at least every 6 hours, and an hourly history serves it best", clock(w[0].0), clock(w[1].0)).into());
    }
    let (begin, end) = (kept[0].0, kept[kept.len() - 1].0);
    // The first hour asked for: after the state's last, or after the last standard noon before the first frame.
    let local = |t: i64| {
        DateTime::from_timestamp(t + offset as i64 * HOUR, 0)
            .unwrap()
            .hour() as i64
    };
    let noon = begin - ((local(begin) - 13).rem_euclid(24) + 1) * HOUR;
    let from = held.as_ref().map_or(noon, |s| s.last_hour);
    if held.is_some() && from < begin {
        return Err(format!("the state ends at {} and the forecast begins at {}; continue it with a forecast that covers the hours between", clock(from), clock(begin)).into());
    }
    let next = from + (12 - local(from) + 23).rem_euclid(24) * HOUR + HOUR;
    if next > end {
        return Err(format!("the forecast ends at {}, before standard noon ({}): fire danger is worked out at local noon", clock(end), clock(next)).into());
    }
    let mut s = Schema::new(NcFormat::Offset64);
    let td = s.def_dim("time", 0, true)?;
    let yd = s.def_dim("latitude", lat.len(), false)?;
    let xd = s.def_dim("longitude", lon.len(), false)?;
    let tv = s.def_var("time", NcType::Double, &[td])?;
    s.put_var_attr(
        tv,
        "units",
        AttrValue::Text("seconds since 1970-01-01 00:00:00".into()),
    )?;
    let yv = s.def_var("latitude", NcType::Double, &[yd])?;
    s.put_var_attr(yv, "units", AttrValue::Text("degrees_north".into()))?;
    let xv = s.def_var("longitude", NcType::Double, &[xd])?;
    s.put_var_attr(xv, "units", AttrValue::Text("degrees_east".into()))?;
    let mv = s.def_var("land_sea_mask", NcType::Float, &[yd, xd])?;
    s.put_var_attr(
        mv,
        "standard_name",
        AttrValue::Text("land_binary_mask".into()),
    )?;
    s.put_var_attr(mv, "units", AttrValue::Text("1".into()))?;
    let mut ids = vec![];
    for (name, units) in [
        ("T2", "K"),
        ("D2", "K"),
        ("U10", "m s-1"),
        ("V10", "m s-1"),
        ("TP", "m"),
        ("SSRD", "J m-2"),
    ] {
        let id = s.def_var(name, NcType::Float, &[td, yd, xd])?;
        s.put_var_attr(id, "units", AttrValue::Text(units.into()))?;
        ids.push(id);
    }
    if let Some(p) = r.output.parent() {
        fs::create_dir_all(p)?;
    }
    let partial = r.output.with_extension("nc.partial");
    let _cleanup = crate::PendingOutput(partial.clone());
    let mut out = NcWriter::create(&partial, s)?;
    out.write_var(yv, VarData::F64(&lat))?;
    out.write_var(xv, VarData::F64(&lon))?;
    let land: Vec<f32> = places
        .iter()
        .map(|p| g.land[(p.j + p.wy.round() as usize) * g.nx + p.i + p.wx.round() as usize] as f32)
        .collect();
    out.write_var(mv, VarData::F32(&land))?;
    let mut record = 0;
    let mut write = |at: i64, planes: &Planes| -> Result<()> {
        out.write_record(record, tv, VarData::F64(&[at as f64]))?;
        for (id, v) in ids.iter().zip(&planes.0) {
            out.write_record(record, *id, VarData::F32(v))?;
        }
        record += 1;
        Ok(())
    };
    // The hours between that noon and the forecast's start have no weather of their own: they take the forecast's own
    // at the same clock hour of the first day (the nearest clock hour it has), with no rain. The hour that ends at the
    // start takes the first frame's own weather.
    let mut missing: VecDeque<i64> = (1..(begin - from).max(HOUR) / HOUR)
        .map(|h| from + h * HOUR)
        .collect();
    let filled = (begin - from).max(0) / HOUR;
    let mut first_day: Vec<(i64, Planes)> = vec![];
    let fill = |missing: &mut VecDeque<i64>,
                day: &mut Vec<(i64, Planes)>,
                write: &mut dyn FnMut(i64, &Planes) -> Result<()>|
     -> Result<()> {
        for at in missing.drain(..) {
            let apart = |t: i64| {
                let d = ((t - at) / HOUR).rem_euclid(24);
                d.min(24 - d)
            };
            let (_, donor) = day
                .iter()
                .min_by_key(|(t, _)| apart(*t))
                .ok_or("no forecast hour to fill from")?;
            let mut planes = donor.clone();
            planes.0[4].iter_mut().for_each(|r| *r = 0.);
            write(at, &planes)?;
        }
        for (at, planes) in day.drain(..) {
            write(at, &planes)?;
        }
        Ok(())
    };
    let mut before = frame(&r.frames[kept[0].1], kept[0].2, &g, &places)?;
    if begin > from {
        let mut planes = before.clone();
        planes.0[4].iter_mut().for_each(|r| *r = 0.);
        planes.0[5].iter_mut().for_each(|s| *s *= HOUR as f32);
        first_day.push((begin, planes));
    }
    for w in kept.windows(2) {
        let after = frame(&r.frames[w[1].1], w[1].2, &g, &places)?;
        let mut at = w[0].0 + HOUR;
        while at <= w[1].0 {
            if at > from {
                let planes = hour(&before, &after, w[0].0, w[1].0, at);
                if missing.is_empty() && first_day.is_empty() {
                    write(at, &planes)?;
                } else {
                    first_day.push((at, planes));
                    if first_day.len() == 25 {
                        fill(&mut missing, &mut first_day, &mut write)?;
                    }
                }
            }
            at += HOUR;
        }
        before = after;
    }
    fill(&mut missing, &mut first_day, &mut write)?;
    out.finish()?;
    fs::rename(&partial, &r.output)?;
    let (annual, source) = match (&held, r.annual_rain_mm) {
        (Some(s), _) => (s.annual_rain_mm.clone(), s.annual_rain_source.clone()),
        (None, Some(v)) if v.is_finite() && v > 0. => (
            vec![v; places.len()],
            "given on the command line".to_string(),
        ),
        (None, Some(_)) => return Err("annual_rain_mm must be positive".into()),
        (None, None) => (annual_rain(&lat, &lon), ANNUAL_RAIN_SOURCE.to_string()),
    };
    let mut s = Schema::new(NcFormat::Offset64);
    let yd = s.def_dim("latitude", lat.len(), false)?;
    let xd = s.def_dim("longitude", lon.len(), false)?;
    let yv = s.def_var("latitude", NcType::Double, &[yd])?;
    let xv = s.def_var("longitude", NcType::Double, &[xd])?;
    let v = s.def_var("annual_rain_mm", NcType::Double, &[yd, xd])?;
    s.put_var_attr(v, "units", AttrValue::Text("mm".into()))?;
    s.put_global_attr("source", AttrValue::Text(source.clone()))?;
    let mut w = NcWriter::create(&r.annual_rain_output, s)?;
    w.write_var(yv, VarData::F64(&lat))?;
    w.write_var(xv, VarData::F64(&lon))?;
    w.write_var(v, VarData::F64(&annual))?;
    w.finish()?;
    let receipt = json!({"schema":"arwen.fire-forecast-forcing.v1","request":path,"request_sha256":hash(path)?,
        "frames":kept.len(),"first_frame":clock(begin),"last_frame":clock(end),"utc_offset_hours":offset,
        "nx":lon.len(),"ny":lat.len(),"spacing_degrees":(lon[1]-lon[0]).abs(),"hours":record,"first_hour":clock(from+HOUR),
        "filled_hours":filled,"first_noon":clock(next),"annual_rain_source":source,
        "member":held.as_ref().map(|s| s.member.clone()),"nfdrs":held.as_ref().map(|s| s.nfdrs.clone()),
        "output":r.output,"output_sha256":hash(&r.output)?});
    publish(&r.receipt, &serde_json::to_vec_pretty(&receipt)?)?;
    println!("{receipt}");
    Ok(())
}
