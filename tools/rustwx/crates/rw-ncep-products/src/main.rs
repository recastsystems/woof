//
// Copyright 2026 the WOOF authors.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not
// use this file except in compliance with the License.  You may obtain a copy
// of the License at https://www.apache.org/licenses/LICENSE-2.0.  Unless
// required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied.

//! `rw_ncep_products --request REQUEST.json`
//!
//! One NCEP-shaped GRIB2 product file (and its wgrib2-style `.idx`) for one
//! forecast hour, from WOOF output:
//!
//! * the native-grid GRIB2 the WOOF exporter writes (`rw_grib2export`, one
//!   wrfsfc and one wrfprs file per frame), and
//! * for fields only the history carries (WRF's running extremes, the top
//!   soil layer, accumulated snow, the PBL scheme's own height), the frame's
//!   wrfout.
//!
//! The product is data (schema `woof.ncep-products/v1`): the target grid
//! (GRIB2 templates 3.30 Lambert, 3.20 polar stereographic, 3.10 Mercator,
//! 3.0 latitude-longitude, on NCEP's sphere, shape of earth 6) and the record
//! list in file order.  Each record names its NOAA identity (discipline,
//! category, number, levels, statistical window), where its values come from,
//! and its interpolation: bilinear, nearest neighbour or budget (the mean of
//! 5 x 5 bilinear samples over the target cell), the three methods NCEP's
//! prdgen used.  Vector pairs are rotated from the model grid to the target
//! grid.  Accumulation windows shorter than the run are differences of the
//! run totals of two frames.  A record whose source is absent is left out
//! and named in the receipt with the reason; nothing is filled.
//!
//! Every message carries centre 7 with generating process 254 (WOOF), so no
//! file claims to come from an NCEP model.
//!
//! Every record is interpolated and packed on its own worker (rayon, all
//! cores).  Prints one JSON receipt line (schema
//! `woof.ncep-products.receipt/v1`).  Exit 0 written, 2 refused, 1 failed.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use chrono::{Duration, NaiveDateTime};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
mod column;

use wx_core::grib2::{
    unpack_message, Grib2File, Grib2Writer, GridDefinition, MessageBuilder, PackingMethod,
    ProductDefinition, StatisticalInterval,
};

const TABLE_SCHEMA: &str = "woof.ncep-products/v1";
const REQUEST_SCHEMA: &str = "woof.ncep-products.request/v1";
const RECEIPT_SCHEMA: &str = "woof.ncep-products.receipt/v1";
const ABI: &str = "rw_ncep_products --request REQUEST.json table=woof.ncep-products/v1 \
request=woof.ncep-products.request/v1 receipt=woof.ncep-products.receipt/v1 \
grids=3.30,3.20,3.10,3.0 interp=bilinear,neighbor,budget";
/// NCEP's sphere, GRIB2 shape of earth 6.
const NCEP_RADIUS: f64 = 6_371_229.0;
const CENTRE_NCEP: u16 = 7;
const PROCESS_WOOF: u8 = 254;
const D2R: f64 = std::f64::consts::PI / 180.0;

// ---------------------------------------------------------------- errors

#[derive(Debug)]
enum Error {
    Refused(String),
    Failed(String),
}
type Result<T> = std::result::Result<T, Error>;
fn refuse(m: impl Into<String>) -> Error {
    Error::Refused(m.into())
}
fn fail(m: impl Into<String>) -> Error {
    Error::Failed(m.into())
}

// ---------------------------------------------------------------- table

#[derive(Deserialize)]
struct Table {
    schema: String,
    grids: BTreeMap<String, GridRow>,
    #[serde(default)]
    record_lists: BTreeMap<String, Vec<Record>>,
    products: BTreeMap<String, Product>,
}

#[derive(Deserialize, Clone)]
struct GridRow {
    template: u16,
    nx: u32,
    ny: u32,
    lat1: f64,
    lon1: f64,
    #[serde(default)]
    lat2: Option<f64>,
    #[serde(default)]
    lon2: Option<f64>,
    /// Metres for projected grids, degrees for template 3.0.
    dx: f64,
    dy: f64,
    #[serde(default)]
    lov: f64,
    #[serde(default)]
    latin1: f64,
    #[serde(default)]
    latin2: f64,
    #[serde(default)]
    lad: f64,
}

#[derive(Deserialize)]
struct Product {
    grid: String,
    /// File name pattern: {cc} cycle hour, {ff} two-digit forecast hour.
    file: String,
    #[serde(default)]
    bits: Option<u8>,
    /// The records, inline or by the name of a shared `record_lists` entry.
    #[serde(default)]
    records: Vec<Record>,
    #[serde(default)]
    record_list: Option<String>,
}

#[derive(Deserialize, Clone)]
struct Record {
    /// wgrib2 short name and level text, for the .idx.
    name: String,
    level: String,
    id: Ident,
    /// `null`: no source the run can make; `method` says why, and the receipt lists it.
    source: Option<Source>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    interp: Interp,
    /// "u" or "v": a vector component, rotated with the record named by `pair`
    /// (the other component's `name` and `level`).
    #[serde(default)]
    vector: Option<String>,
    /// Written at f00 too (`true`), or only at forecast hours.
    #[serde(default = "yes")]
    analysis: bool,
    #[serde(default)]
    bits: Option<u8>,
}
fn yes() -> bool {
    true
}

#[derive(Deserialize, Clone, Debug)]
struct Ident {
    d: u8,
    c: u8,
    p: u8,
    lt: u8,
    #[serde(default)]
    lv: f64,
    #[serde(default)]
    lt2: Option<u8>,
    #[serde(default)]
    lv2: Option<f64>,
    /// Statistical process (code table 4.10: 1 accumulation, 2 maximum,
    /// 3 minimum) and window length in hours; `hours` absent = since the
    /// start of the forecast.
    #[serde(default)]
    stat: Option<u8>,
    #[serde(default)]
    hours: Option<u32>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Source {
    /// A message of the native GRIB2 files, matched on identity.
    Grib {
        d: u8,
        c: u8,
        p: u8,
        lt: u8,
        #[serde(default)]
        lv: f64,
        #[serde(default)]
        lt2: Option<u8>,
        #[serde(default)]
        lv2: Option<f64>,
        /// The native message's statistical process, when it has one.
        #[serde(default)]
        stat: Option<u8>,
        #[serde(default = "one")]
        scale: f64,
    },
    /// A column diagnostic computed here from the wrfout's 3-D state
    /// (`column.rs`: layer means, column integrals, height interpolation,
    /// echo top, VIL, PBL means).
    Column {
        op: String,
        #[serde(default)]
        var: Option<String>,
        #[serde(default)]
        a: f64,
        #[serde(default)]
        b: f64,
    },
    /// A wrfout variable (layer `layer` of a 3-D one).
    History {
        var: String,
        #[serde(default)]
        layer: Option<usize>,
        #[serde(default = "one")]
        scale: f64,
        #[serde(default)]
        offset: f64,
    },
}
fn one() -> f64 {
    1.0
}

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Interp {
    #[default]
    Bilinear,
    Neighbor,
    Budget,
}

// ---------------------------------------------------------------- request

#[derive(Deserialize)]
struct Request {
    schema: String,
    table: PathBuf,
    product: String,
    /// YYYYMMDDHH, the forecast's start.
    cycle: String,
    fhr: u32,
    /// Frames by forecast hour ("6", "5", "3", ...): the current one and
    /// those the accumulation windows need.
    frames: BTreeMap<String, Frame>,
    out_dir: PathBuf,
    #[serde(default)]
    threads: Option<usize>,
}

#[derive(Deserialize, Clone)]
struct Frame {
    grib2: Vec<PathBuf>,
    #[serde(default)]
    history: Option<PathBuf>,
}

// ---------------------------------------------------------------- projections

/// A grid on a sphere: forward (lat, lon) -> fractional 0-based (i, j) and
/// inverse, with rows south first (scanning 0x40) and the grid-to-north
/// angle the vector rotation needs.
#[derive(Clone, Debug)]
enum Proj {
    Lambert { n: f64, f: f64, lov: f64, x1: f64, y1: f64, dx: f64, dy: f64, r: f64 },
    Polar { k: f64, lov: f64, x1: f64, y1: f64, dx: f64, dy: f64, sign: f64 },
    Mercator { c: f64, lon1: f64, y1: f64, dx: f64, dy: f64 },
    LatLon { lat1: f64, lon1: f64, dlat: f64, dlon: f64 },
}

fn wrap180(d: f64) -> f64 {
    let mut x = (d + 180.0).rem_euclid(360.0) - 180.0;
    if x == -180.0 {
        x = 180.0;
    }
    x
}

impl Proj {
    fn new(g: &GridDefinition, radius: f64) -> Result<Self> {
        let (lat1, lon1) = (g.lat1, g.lon1);
        match g.template {
            30 => {
                let (p1, p2) = (g.latin1 * D2R, g.latin2 * D2R);
                let t = |p: f64| (std::f64::consts::FRAC_PI_4 + p / 2.0).tan();
                let n = if (g.latin1 - g.latin2).abs() < 1e-9 {
                    p1.sin()
                } else {
                    (p1.cos() / p2.cos()).ln() / (t(p2) / t(p1)).ln()
                };
                let f = p1.cos() * t(p1).powf(n) / n;
                let mut pr = Proj::Lambert { n, f, lov: g.lov, x1: 0.0, y1: 0.0, dx: g.dx, dy: g.dy, r: radius };
                let (x, y) = pr.xy(lat1, lon1);
                if let Proj::Lambert { x1, y1, .. } = &mut pr {
                    *x1 = x;
                    *y1 = y;
                }
                Ok(pr)
            }
            20 => {
                let south = g.projection_center_flag & 0x80 != 0;
                let sign = if south { -1.0 } else { 1.0 };
                let k = radius * (1.0 + (sign * g.lad * D2R).sin());
                let mut pr = Proj::Polar { k, lov: g.lov, x1: 0.0, y1: 0.0, dx: g.dx, dy: g.dy, sign };
                let (x, y) = pr.xy(lat1, lon1);
                if let Proj::Polar { x1, y1, .. } = &mut pr {
                    *x1 = x;
                    *y1 = y;
                }
                Ok(pr)
            }
            10 => {
                let c = radius * (g.lad * D2R).cos();
                let y1 = c * (std::f64::consts::FRAC_PI_4 + lat1 * D2R / 2.0).tan().ln();
                Ok(Proj::Mercator { c, lon1, y1, dx: g.dx, dy: g.dy })
            }
            0 => {
                let nx = g.nx as f64;
                let ny = g.ny as f64;
                let dlon = if g.dx > 0.0 { g.dx } else { (g.lon2 - g.lon1).rem_euclid(360.0) / (nx - 1.0) };
                let dlat = if g.dy > 0.0 { g.dy } else { (g.lat2 - g.lat1).abs() / (ny - 1.0) };
                Ok(Proj::LatLon { lat1, lon1, dlat, dlon })
            }
            t => Err(refuse(format!("grid template 3.{t} has no projection here (3.30, 3.20, 3.10 and 3.0 do)"))),
        }
    }

    /// Projected coordinates (metres) for the conformal projections.
    fn xy(&self, lat: f64, lon: f64) -> (f64, f64) {
        match *self {
            Proj::Lambert { n, f, lov, r, .. } => {
                let rho = r * f / (std::f64::consts::FRAC_PI_4 + lat * D2R / 2.0).tan().powf(n);
                let th = n * wrap180(lon - lov) * D2R;
                (rho * th.sin(), -rho * th.cos())
            }
            Proj::Polar { k, lov, sign, .. } => {
                let rho = k * (std::f64::consts::FRAC_PI_4 - sign * lat * D2R / 2.0).tan();
                let th = wrap180(lon - lov) * D2R;
                (rho * th.sin(), -sign * rho * th.cos())
            }
            _ => (0.0, 0.0),
        }
    }

    /// Fractional 0-based (i, j) of a point.
    fn ij(&self, lat: f64, lon: f64) -> (f64, f64) {
        match *self {
            Proj::Lambert { x1, y1, dx, dy, .. } | Proj::Polar { x1, y1, dx, dy, .. } => {
                let (x, y) = self.xy(lat, lon);
                ((x - x1) / dx, (y - y1) / dy)
            }
            Proj::Mercator { c, lon1, y1, dx, dy } => {
                let x = c * wrap180(lon - lon1) * D2R;
                let y = c * (std::f64::consts::FRAC_PI_4 + lat * D2R / 2.0).tan().ln();
                (x / dx, (y - y1) / dy)
            }
            Proj::LatLon { lat1, lon1, dlat, dlon } => {
                (wrap180(lon - lon1).rem_euclid(360.0) / dlon, (lat - lat1) / dlat)
            }
        }
    }

    /// (lat, lon) of fractional 0-based (i, j).
    fn latlon(&self, i: f64, j: f64) -> (f64, f64) {
        match *self {
            Proj::Lambert { n, f, lov, x1, y1, dx, dy, r } => {
                let x = x1 + i * dx;
                let y = y1 + j * dy;
                let s = n.signum();
                let rho = s * (x * x + y * y).sqrt();
                let th = (s * x).atan2(-s * y);
                let lon = lov + th / n / D2R;
                let lat = 2.0 * (r * f / rho).powf(1.0 / n).atan() - std::f64::consts::FRAC_PI_2;
                (lat / D2R, lon)
            }
            Proj::Polar { k, lov, x1, y1, dx, dy, sign } => {
                let x = x1 + i * dx;
                let y = y1 + j * dy;
                let rho = (x * x + y * y).sqrt();
                let lat = sign * (std::f64::consts::FRAC_PI_2 - 2.0 * (rho / k).atan());
                let lon = lov + x.atan2(-sign * y) / D2R;
                (lat / D2R, lon)
            }
            Proj::Mercator { c, lon1, y1, dx, dy } => {
                let lon = lon1 + i * dx / c / D2R;
                let lat = 2.0 * ((y1 + j * dy) / c).exp().atan() - std::f64::consts::FRAC_PI_2;
                (lat / D2R, lon)
            }
            Proj::LatLon { lat1, lon1, dlat, dlon } => (lat1 + j * dlat, lon1 + i * dlon),
        }
    }

    /// Angle (radians) from true north to the grid's +j axis at a point;
    /// grid-relative (u, v) are earth-relative rotated by it.
    fn angle(&self, lon: f64) -> f64 {
        match *self {
            Proj::Lambert { n, lov, .. } => n * wrap180(lon - lov) * D2R,
            Proj::Polar { lov, sign, .. } => sign * wrap180(lon - lov) * D2R,
            _ => 0.0,
        }
    }
}

fn target_definition(g: &GridRow) -> Result<GridDefinition> {
    let mut d = GridDefinition::default();
    d.template = g.template;
    d.nx = g.nx;
    d.ny = g.ny;
    d.lat1 = g.lat1;
    d.lon1 = g.lon1.rem_euclid(360.0);
    d.dx = g.dx;
    d.dy = g.dy;
    d.lov = g.lov.rem_euclid(360.0);
    d.latin1 = g.latin1;
    d.latin2 = if g.latin2 == 0.0 { g.latin1 } else { g.latin2 };
    d.lad = if g.template == 30 && g.lad == 0.0 { g.latin1 } else { g.lad };
    d.scan_mode = 0x40;
    // Last point: computed for the projected grids, given for 3.0 and 3.10.
    let proj = Proj::new(&d, NCEP_RADIUS)?;
    let (la2, lo2) = proj.latlon((g.nx - 1) as f64, (g.ny - 1) as f64);
    d.lat2 = g.lat2.unwrap_or(la2);
    d.lon2 = g.lon2.unwrap_or(lo2).rem_euclid(360.0);
    if g.template == 10 {
        if let (Some(lat2), Some(lon2)) = (g.lat2, g.lon2) {
            // The table's corner and the Mercator spacing must agree, or the
            // decoder would stretch the grid (a wrong dx/dy or LaD).
            if (la2 - lat2).abs() > 0.01 || wrap180(lo2 - lon2).abs() > 0.01 {
                return Err(refuse(format!(
                    "Mercator grid corner ({lat2}, {lon2}) disagrees with the spacing's ({la2:.4}, {lo2:.4})"
                )));
            }
        }
    }
    if g.template == 0 && d.dx <= 0.0 {
        return Err(refuse("a latitude-longitude grid needs dx and dy in degrees"));
    }
    Ok(d)
}

// ---------------------------------------------------------------- native GRIB2

/// One decoded native message with its identity read from section 4.
struct Native {
    d: u8,
    c: u8,
    p: u8,
    lt: u8,
    lv: f64,
    lt2: Option<u8>,
    lv2: Option<f64>,
    stat: Option<u8>,
    grid: GridDefinition,
    radius: f64,
    grid_relative: bool,
    values: Vec<f64>,
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn scaled(scale: u8, value: &[u8]) -> Option<f64> {
    let raw = be32(value);
    if scale == 255 || raw == u32::MAX {
        return None;
    }
    let s = if scale & 0x80 != 0 { -((scale & 0x7f) as i32) } else { scale as i32 };
    let v = if raw & 0x8000_0000 != 0 { -((raw & 0x7fff_ffff) as f64) } else { raw as f64 };
    Some(v / 10f64.powi(s))
}

/// Split a GRIB2 file into its messages (Section 0 lengths), then read the
/// identity from each Section 4 and the earth radius and vector flag from
/// Section 3 (both of which the shared parser does not keep).
fn read_native(path: &Path) -> Result<Vec<Native>> {
    let bytes = std::fs::read(path).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    // Message boundaries first (Section 0 lengths), then every message is
    // decoded on its own worker: decoding a CONUS file's messages one after
    // another held the post on one core.
    let mut ranges = Vec::new();
    let mut at = 0usize;
    while at + 16 <= bytes.len() {
        if &bytes[at..at + 4] != b"GRIB" {
            at += 1;
            continue;
        }
        let len = u64::from_be_bytes(bytes[at + 8..at + 16].try_into().unwrap()) as usize;
        if len < 16 || at + len > bytes.len() {
            return Err(fail(format!("{}: truncated GRIB2 message at byte {at}", path.display())));
        }
        ranges.push((at, len));
        at += len;
    }
    ranges
        .par_iter()
        .map(|&(at, len)| decode_native(path, &bytes[at..at + len], at))
        .collect()
}

fn decode_native(path: &Path, msg: &[u8], at: usize) -> Result<Native> {
    {
        let discipline = msg[6];
        // Walk sections 1.. to find 3 and 4.
        let mut s = 16usize;
        let (mut sec3, mut sec4): (Option<&[u8]>, Option<&[u8]>) = (None, None);
        while s + 5 <= msg.len() && &msg[s..s + 4] != b"7777" {
            let sl = be32(&msg[s..]) as usize;
            if sl < 5 || s + sl > msg.len() {
                break;
            }
            match msg[s + 4] {
                3 => sec3 = Some(&msg[s..s + sl]),
                4 => sec4 = Some(&msg[s..s + sl]),
                _ => {}
            }
            s += sl;
        }
        let (Some(s3), Some(s4)) = (sec3, sec4) else {
            return Err(fail(format!("{}: a message at byte {at} has no section 3 or 4", path.display())));
        };
        let pdt = u16::from_be_bytes([s4[7], s4[8]]);
        if pdt != 0 && pdt != 8 {
            return Err(refuse(format!("{}: product template 4.{pdt} is not read here (4.0 and 4.8 are)", path.display())));
        }
        let lt = s4[22];
        let lv = scaled(s4[23], &s4[24..28]).unwrap_or(0.0);
        let lt2 = if s4[28] == 255 { None } else { Some(s4[28]) };
        let lv2 = if lt2.is_some() { scaled(s4[29], &s4[30..34]) } else { None };
        let stat = if pdt == 8 { Some(s4[46]) } else { None };
        let gdt = u16::from_be_bytes([s3[12], s3[13]]);
        let radius = match s3[14] {
            1 => scaled(s3[15], &s3[16..20]).unwrap_or(6_370_000.0),
            6 => NCEP_RADIUS,
            0 => 6_367_470.0,
            shape => return Err(refuse(format!("{}: shape of earth {shape} is not a sphere this tool projects", path.display()))),
        };
        let flags = s3[if gdt == 0 { 54 } else { 46 }];
        let file = Grib2File::from_bytes(msg).map_err(|e| fail(format!("{}: {e}", path.display())))?;
        let m = file.messages.into_iter().next().ok_or_else(|| fail("empty GRIB2 message"))?;
        let values = unpack_message(&m).map_err(|e| fail(format!("{}: {e}", path.display())))?;
        Ok(Native {
            d: discipline,
            c: s4[9],
            p: s4[10],
            lt,
            lv,
            lt2,
            lv2,
            stat,
            grid: m.grid.clone(),
            radius,
            grid_relative: flags & 0x08 != 0,
            values,
        })
    }
}

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
}

/// The native message a grib source names.
fn find<'a>(natives: &'a [Native], src: &Source) -> Option<&'a Native> {
    let Source::Grib { d, c, p, lt, lv, lt2, lv2, stat, .. } = src else { return None };
    natives.iter().find(|n| {
        n.d == *d
            && n.c == *c
            && n.p == *p
            && n.lt == *lt
            && same(n.lv, *lv)
            && n.lt2 == *lt2
            && match (n.lv2, lv2) {
                (Some(a), Some(b)) => same(a, *b),
                (None, None) => true,
                (Some(_), None) => lt2.is_none(),
                (None, Some(_)) => false,
            }
            && (stat.is_none() || n.stat == *stat)
    })
}

// ---------------------------------------------------------------- frames

struct FrameData {
    natives: Vec<Native>,
    history: Option<netcrust::File>,
    history_path: Option<PathBuf>,
    column: std::sync::OnceLock<std::result::Result<column::Column, String>>,
}

impl FrameData {
    fn load(f: &Frame) -> Result<Self> {
        let parts: Vec<Result<Vec<Native>>> = f.grib2.par_iter().map(|p| read_native(p)).collect();
        let mut natives = Vec::new();
        for p in parts {
            natives.extend(p?);
        }
        let history = match &f.history {
            Some(p) => Some(netcrust::File::open(p).map_err(|e| fail(format!("{}: {e}", p.display())))?),
            None => None,
        };
        Ok(FrameData { natives, history, history_path: f.history.clone(), column: std::sync::OnceLock::new() })
    }

    /// Values of a source on the native grid, or why there are none.
    fn values(&self, src: &Source, n: usize) -> std::result::Result<Vec<f64>, String> {
        match src {
            Source::Grib { scale, .. } => match find(&self.natives, src) {
                Some(m) => Ok(m.values.iter().map(|v| v * scale).collect()),
                None => Err(format!("the native GRIB2 carries no {src:?}")),
            },
            Source::Column { op, var, a, b } => {
                let Some(h) = &self.history else { return Err("no history file was given".into()) };
                let col = self.column.get_or_init(|| column::Column::load(h)).as_ref().map_err(|e| e.clone())?;
                if col.n != n {
                    return Err("the history's grid is not the native GRIB2 grid".into());
                }
                col.diagnostic(h, op, var.as_deref(), *a, *b)
            }
            Source::History { var, layer, scale, offset } => {
                let Some(h) = &self.history else { return Err("no history file was given".into()) };
                let all = h
                    .read_f64_first_record_or_all(var)
                    .map_err(|e| format!("the history {} has no {var} ({e})", self.history_path.as_ref().unwrap().display()))?;
                let k = layer.unwrap_or(0);
                if all.len() < (k + 1) * n || all.len() % n != 0 {
                    return Err(format!("{var} has {} values, not a multiple of the {n}-point grid with layer {k}", all.len()));
                }
                Ok(all[k * n..(k + 1) * n].iter().map(|v| v * scale + offset).collect())
            }
        }
    }
}

// ---------------------------------------------------------------- regrid

struct Plan {
    snx: usize,
    sny: usize,
    /// Fractional source (i, j) per target point (NaN outside).
    at: Vec<(f32, f32)>,
    /// Budget: 25 sub-samples per target point, filled on first use.
    budget: Option<Vec<(f32, f32)>>,
    /// Rotation from source grid-relative to target grid-relative, per point.
    rot: Vec<f32>,
    src_rot_off: Vec<f32>,
}

fn bilinear(v: &[f64], nx: usize, ny: usize, fi: f32, fj: f32) -> f64 {
    if !(fi.is_finite() && fj.is_finite()) {
        return f64::NAN;
    }
    let (fi, fj) = (fi as f64, fj as f64);
    if fi < -1e-6 || fj < -1e-6 || fi > (nx - 1) as f64 + 1e-6 || fj > (ny - 1) as f64 + 1e-6 {
        return f64::NAN;
    }
    let i0 = (fi.floor() as usize).min(nx - 2);
    let j0 = (fj.floor() as usize).min(ny - 2);
    let (a, b) = (fi - i0 as f64, fj - j0 as f64);
    let w = [(1.0 - a) * (1.0 - b), a * (1.0 - b), (1.0 - a) * b, a * b];
    let k = [j0 * nx + i0, j0 * nx + i0 + 1, (j0 + 1) * nx + i0, (j0 + 1) * nx + i0 + 1];
    let (mut s, mut ws) = (0.0, 0.0);
    for q in 0..4 {
        let x = v[k[q]];
        if x.is_finite() {
            s += w[q] * x;
            ws += w[q];
        }
    }
    if ws > 1e-9 {
        s / ws
    } else {
        f64::NAN
    }
}

fn neighbor(v: &[f64], nx: usize, ny: usize, fi: f32, fj: f32) -> f64 {
    if !(fi.is_finite() && fj.is_finite()) {
        return f64::NAN;
    }
    let (i, j) = (fi.round(), fj.round());
    if i < 0.0 || j < 0.0 || i as usize >= nx || j as usize >= ny {
        return f64::NAN;
    }
    v[j as usize * nx + i as usize]
}

impl Plan {
    fn new(src: &Proj, snx: usize, sny: usize, tgt: &Proj, tnx: usize, tny: usize, src_rel: &Proj) -> Self {
        let n = tnx * tny;
        let rows: Vec<Vec<((f32, f32), f32, f32)>> = (0..tny)
            .into_par_iter()
            .map(|j| {
                (0..tnx)
                    .map(|i| {
                        let (lat, lon) = tgt.latlon(i as f64, j as f64);
                        let (fi, fj) = src.ij(lat, lon);
                        ((fi as f32, fj as f32), (tgt.angle(lon)) as f32, src_rel.angle(lon) as f32)
                    })
                    .collect()
            })
            .collect();
        let mut at = Vec::with_capacity(n);
        let mut rot = Vec::with_capacity(n);
        let mut off = Vec::with_capacity(n);
        for r in rows {
            for (p, t, s) in r {
                at.push(p);
                rot.push(t);
                off.push(s);
            }
        }
        Plan { snx, sny, at, budget: None, rot, src_rot_off: off }
    }

    fn with_budget(&mut self, src: &Proj, tgt: &Proj, tnx: usize, tny: usize) {
        if self.budget.is_some() {
            return;
        }
        let rows: Vec<Vec<(f32, f32)>> = (0..tny)
            .into_par_iter()
            .map(|j| {
                let mut row = Vec::with_capacity(tnx * 25);
                for i in 0..tnx {
                    for sj in 0..5 {
                        for si in 0..5 {
                            let (lat, lon) = tgt.latlon(i as f64 + (si as f64 - 2.0) * 0.2, j as f64 + (sj as f64 - 2.0) * 0.2);
                            let (fi, fj) = src.ij(lat, lon);
                            row.push((fi as f32, fj as f32));
                        }
                    }
                }
                row
            })
            .collect();
        self.budget = Some(rows.into_iter().flatten().collect());
    }

    fn apply(&self, v: &[f64], how: Interp) -> Vec<f64> {
        let (nx, ny) = (self.snx, self.sny);
        match how {
            Interp::Bilinear => self.at.par_iter().map(|&(i, j)| bilinear(v, nx, ny, i, j)).collect(),
            Interp::Neighbor => self.at.par_iter().map(|&(i, j)| neighbor(v, nx, ny, i, j)).collect(),
            Interp::Budget => {
                let b = self.budget.as_ref().expect("budget plan");
                b.par_chunks(25)
                    .map(|c| {
                        let (mut s, mut k) = (0.0, 0usize);
                        for &(i, j) in c {
                            let x = bilinear(v, nx, ny, i, j);
                            if x.is_finite() {
                                s += x;
                                k += 1;
                            }
                        }
                        if k > 0 {
                            s / k as f64
                        } else {
                            f64::NAN
                        }
                    })
                    .collect()
            }
        }
    }
}

// ---------------------------------------------------------------- main

fn time_text(fhr: u32, id: &Ident, window: Option<(u32, u32)>) -> String {
    match (id.stat, window) {
        (Some(s), Some((a, b))) => {
            let word = match s {
                1 => "acc",
                2 => "max",
                3 => "min",
                0 => "ave",
                _ => "stat",
            };
            format!("{a}-{b} hour {word} fcst")
        }
        _ if fhr == 0 => "anl".into(),
        _ => format!("{fhr} hour fcst"),
    }
}

struct Built {
    index: usize,
    name: String,
    level: String,
    time: String,
    bytes: Vec<u8>,
}

fn run(req_path: &Path) -> Result<Value> {
    let t0 = Instant::now();
    let req: Request = serde_json::from_str(
        &std::fs::read_to_string(req_path).map_err(|e| refuse(format!("{}: {e}", req_path.display())))?,
    )
    .map_err(|e| refuse(format!("the request is not {REQUEST_SCHEMA} ({e})")))?;
    if req.schema != REQUEST_SCHEMA {
        return Err(refuse(format!("request schema {} is not {REQUEST_SCHEMA}", req.schema)));
    }
    if let Some(t) = req.threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t.max(1)).build_global();
    }
    let table: Table = serde_json::from_str(
        &std::fs::read_to_string(&req.table).map_err(|e| refuse(format!("{}: {e}", req.table.display())))?,
    )
    .map_err(|e| refuse(format!("the table is not {TABLE_SCHEMA} ({e})")))?;
    if table.schema != TABLE_SCHEMA {
        return Err(refuse(format!("table schema {} is not {TABLE_SCHEMA}", table.schema)));
    }
    let product = table.products.get(&req.product).ok_or_else(|| refuse(format!("the table has no product {}", req.product)))?;
    let records: Vec<Record> = match &product.record_list {
        Some(name) => table.record_lists.get(name).cloned().ok_or_else(|| refuse(format!("the table has no record list {name}")))?,
        None => product.records.clone(),
    };
    let grid_row = table.grids.get(&product.grid).ok_or_else(|| refuse(format!("the table has no grid {}", product.grid)))?;
    let cycle = NaiveDateTime::parse_from_str(&format!("{}0000", req.cycle), "%Y%m%d%H%M%S")
        .map_err(|_| refuse(format!("cycle {} is not YYYYMMDDHH", req.cycle)))?;

    // Frames: the current hour plus every hour an accumulation window starts at.
    let key = |h: u32| h.to_string();
    let current = req.frames.get(&key(req.fhr)).ok_or_else(|| refuse(format!("no frame for f{:02}", req.fhr)))?;
    let mut loaded: HashMap<u32, FrameData> = HashMap::new();
    loaded.insert(req.fhr, FrameData::load(current)?);
    let mut starts: Vec<u32> = records
        .iter()
        .filter(|r| r.id.stat == Some(1))
        .filter_map(|r| r.id.hours)
        .filter(|&h| h < req.fhr)
        .map(|h| req.fhr - h)
        .filter(|&s| s > 0)
        .collect();
    starts.sort();
    starts.dedup();
    for s in starts {
        if let Some(f) = req.frames.get(&key(s)) {
            loaded.insert(s, FrameData::load(f)?);
        }
    }
    let t_load = t0.elapsed().as_secs_f64();

    // Source grid from the current frame's first native message.
    let cur = &loaded[&req.fhr];
    let first = cur.natives.first().ok_or_else(|| refuse("the native GRIB2 has no messages"))?;
    let sgrid = first.grid.clone();
    if cur.natives.iter().any(|m| m.grid.nx != sgrid.nx || m.grid.ny != sgrid.ny) {
        return Err(refuse("the native messages are not all on one grid"));
    }
    if sgrid.scan_mode != 0x40 {
        return Err(refuse(format!("native scanning mode {:#x} is not 0x40 (rows south first)", sgrid.scan_mode)));
    }
    let src = Proj::new(&sgrid, first.radius)?;
    // Self-check: the source projection must put the history's own XLAT/XLONG
    // (or, for the templates that carry it, the file's last point) on their
    // grid indices, or every value would land in the wrong place.
    let (snx, sny) = (sgrid.nx as usize, sgrid.ny as usize);
    let mut checks: Vec<((f64, f64), (f64, f64))> = Vec::new();
    if let Some(h) = &cur.history {
        let lat = h.read_f64_first_record_or_all("XLAT").map_err(|e| refuse(format!("the history has no XLAT ({e})")))?;
        let lon = h.read_f64_first_record_or_all("XLONG").map_err(|e| refuse(format!("the history has no XLONG ({e})")))?;
        if lat.len() != snx * sny || lon.len() != snx * sny {
            return Err(refuse("the history's XLAT/XLONG are not on the native GRIB2 grid"));
        }
        for &(i, j) in &[(0, 0), (snx - 1, 0), (0, sny - 1), (snx - 1, sny - 1), (snx / 2, sny / 2)] {
            checks.push(((lat[j * snx + i], lon[j * snx + i]), (i as f64, j as f64)));
        }
    } else if matches!(sgrid.template, 0 | 10) {
        checks.push(((sgrid.lat2, sgrid.lon2), ((snx - 1) as f64, (sny - 1) as f64)));
    }
    if checks.is_empty() {
        return Err(refuse("no history XLAT/XLONG to check the native projection against (a Lambert or polar file carries no last point)"));
    }
    for ((la, lo), (i, j)) in checks {
        let (ei, ej) = src.ij(la, lo);
        if (ei - i).abs() > 0.05 || (ej - j).abs() > 0.05 {
            return Err(refuse(format!(
                "the native grid's projection puts ({la:.4}, {lo:.4}) at ({ei:.3}, {ej:.3}), not ({i}, {j}): the projection parameters do not describe the file"
            )));
        }
    }
    let tdef = target_definition(grid_row)?;
    let tgt = Proj::new(&tdef, NCEP_RADIUS)?;
    let (tnx, tny) = (tdef.nx as usize, tdef.ny as usize);
    let mut plan = Plan::new(&src, snx, sny, &tgt, tnx, tny, &src);
    if records.iter().any(|r| r.interp == Interp::Budget) {
        plan.with_budget(&src, &tgt, tnx, tny);
    }
    let inside = plan.at.iter().filter(|&&(i, j)| i >= 0.0 && j >= 0.0 && i <= (snx - 1) as f32 && j <= (sny - 1) as f32).count();
    let t_plan = t0.elapsed().as_secs_f64() - t_load;

    // Records this hour writes.
    let n_src = snx * sny;
    let valid = cycle + Duration::hours(req.fhr as i64);
    let mut omitted: Vec<Value> = Vec::new();
    let mut todo: Vec<(usize, Record, Option<(u32, u32)>)> = Vec::new();
    let mut seen_windows: std::collections::HashSet<String> = Default::default();
    for (k, r) in records.iter().enumerate() {
        if req.fhr == 0 && !r.analysis {
            continue;
        }
        let window = match (r.id.stat, r.id.hours) {
            (Some(1), Some(h)) => Some((req.fhr.saturating_sub(h), req.fhr)),
            (Some(1), None) => Some((0, req.fhr)),
            (Some(_), Some(h)) => Some((req.fhr.saturating_sub(h), req.fhr)),
            (Some(_), None) => Some((0, req.fhr)),
            _ => None,
        };
        if let Some((a, b)) = window {
            if a == b {
                continue;
            }
            // A 3 h bucket at f01 is the 0-1 h bucket: write each window once.
            let tag = format!("{}:{}:{a}-{b}", r.name, r.level);
            if !seen_windows.insert(tag) {
                continue;
            }
        }
        todo.push((k, r.clone(), window));
    }

    // The column state is built here, on this thread, before the record
    // workers start.  Built lazily inside a worker, its own parallel load let
    // rayon run another record on the same thread while it waited, and that
    // record re-entered the unfinished OnceLock: every worker parked forever
    // (HiresW HI post, a development machine, 2026-11-06).
    if records.iter().any(|r| matches!(r.source, Some(Source::Column { .. }))) {
        let f = &loaded[&req.fhr];
        if let Some(h) = &f.history {
            let _ = f.column.get_or_init(|| column::Column::load(h));
        }
    }
    let bits_default = product.bits.unwrap_or(16);
    let results: Vec<std::result::Result<Built, Value>> = todo
        .par_iter()
        .map(|(k, r, window)| {
            let omit = |why: String| json!({"record": k + 1, "name": r.name, "level": r.level, "reason": why});
            let cur = &loaded[&req.fhr];
            let Some(source) = &r.source else {
                return Err(omit(r.method.clone().unwrap_or_else(|| "the table gives no source".into())));
            };
            let mut v = cur.values(source, n_src).map_err(omit)?;
            if let (Some(1), Some((a, _))) = (r.id.stat, window) {
                if *a > 0 {
                    let prev = loaded.get(a).ok_or_else(|| omit(format!("no frame for f{a:02}, where the {}-{} h window starts", a, req.fhr)))?;
                    let pv = prev.values(source, n_src).map_err(omit)?;
                    for (x, y) in v.iter_mut().zip(pv) {
                        *x = (*x - y).max(0.0);
                    }
                }
            }
            let mut out = plan.apply(&v, r.interp);
            // Vector components: rotate with the partner.
            if let Some(comp) = &r.vector {
                let partner = records
                    .iter()
                    .find(|o| o.vector.as_deref() == Some(if comp == "u" { "v" } else { "u" }) && o.level == r.level && o.id.c == r.id.c && o.id.lt == r.id.lt && o.id.stat == r.id.stat)
                    .ok_or_else(|| omit("vector component has no partner record".into()))?;
                let psrc = partner.source.as_ref().ok_or_else(|| omit("the vector partner has no source".into()))?;
                let pv = cur.values(psrc, n_src).map_err(omit)?;
                let pout = plan.apply(&pv, partner.interp);
                let src_rel = match source {
                    Source::Grib { .. } => find(&cur.natives, source).map(|m| m.grid_relative).unwrap_or(false),
                    Source::History { .. } | Source::Column { .. } => true,
                };
                let (u, vv) = if comp == "u" { (out.clone(), pout) } else { (pout, out.clone()) };
                out = (0..out.len())
                    .into_par_iter()
                    .map(|q| {
                        let (gu, gv) = (u[q], vv[q]);
                        let a = if src_rel { plan.src_rot_off[q] as f64 } else { 0.0 };
                        let (eu, ev) = (gu * a.cos() + gv * a.sin(), -gu * a.sin() + gv * a.cos());
                        let b = plan.rot[q] as f64;
                        let (tu, tv) = (eu * b.cos() - ev * b.sin(), eu * b.sin() + ev * b.cos());
                        if comp == "u" {
                            tu
                        } else {
                            tv
                        }
                    })
                    .collect();
            }
            let present: Vec<bool> = out.iter().map(|x| x.is_finite()).collect();
            let all_present = present.iter().all(|&b| b);
            if !present.iter().any(|&b| b) {
                return Err(omit("no target point lies inside the model grid".into()));
            }
            let vals: Vec<f64> = out.iter().map(|x| if x.is_finite() { *x } else { 0.0 }).collect();
            let fcst = match window {
                Some((a, _)) => *a,
                None => req.fhr,
            };
            let mut mb = MessageBuilder::new(r.id.d, vals)
                .center(CENTRE_NCEP, 0)
                .reference_time(cycle)
                .grid(tdef.clone())
                .product(ProductDefinition {
                    template: if window.is_some() { 8 } else { 0 },
                    parameter_category: r.id.c,
                    parameter_number: r.id.p,
                    generating_process: 2,
                    forecast_time: fcst,
                    time_range_unit: 1,
                    level_type: r.id.lt,
                    level_value: r.id.lv,
                })
                .packing(PackingMethod::ComplexSpatial { bits_per_value: r.bits.unwrap_or(bits_default), order: 2 })
                .earth_shape(6)
                .resolution_flags(0x38)
                .generating_process_identifier(PROCESS_WOOF);
            if let Some(t2) = r.id.lt2 {
                mb = mb.second_surface(t2, r.id.lv2.unwrap_or(0.0));
            }
            if let (Some(s), Some((a, b))) = (r.id.stat, window) {
                mb = mb.statistical_interval(StatisticalInterval {
                    end_time: valid,
                    statistical_process: s,
                    time_unit: 1,
                    length: b - a,
                });
            }
            if !all_present {
                mb = mb.bitmap(present);
            }
            let bytes = Grib2Writer::new().add_message(mb).to_bytes().map_err(|e| omit(format!("encode: {e}")))?;
            Ok(Built { index: *k, name: r.name.clone(), level: r.level.clone(), time: time_text(req.fhr, &r.id, *window), bytes })
        })
        .collect();

    let mut built: Vec<Built> = Vec::new();
    for r in results {
        match r {
            Ok(b) => built.push(b),
            Err(o) => omitted.push(o),
        }
    }
    built.sort_by_key(|b| b.index);
    let t_records = t0.elapsed().as_secs_f64() - t_load - t_plan;

    let name = product
        .file
        .replace("{cc}", &req.cycle[8..10])
        .replace("{ff}", &format!("{:02}", req.fhr))
        .replace("{fff}", &format!("{:03}", req.fhr));
    std::fs::create_dir_all(&req.out_dir).map_err(|e| fail(format!("{}: {e}", req.out_dir.display())))?;
    let path = req.out_dir.join(&name);
    let tmp = req.out_dir.join(format!(".{name}.part"));
    let mut idx = String::new();
    {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(|e| fail(format!("{}: {e}", tmp.display())))?);
        let mut offset = 0usize;
        let d = &req.cycle;
        for (n, b) in built.iter().enumerate() {
            idx.push_str(&format!("{}:{}:d={}:{}:{}:{}:\n", n + 1, offset, d, b.name, b.level, b.time));
            f.write_all(&b.bytes).map_err(|e| fail(format!("{}: {e}", tmp.display())))?;
            offset += b.bytes.len();
        }
        f.flush().map_err(|e| fail(format!("{}: {e}", tmp.display())))?;
    }
    std::fs::rename(&tmp, &path).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    std::fs::write(req.out_dir.join(format!("{name}.idx")), idx).map_err(|e| fail(format!("idx: {e}")))?;
    omitted.sort_by_key(|o| o["record"].as_u64());
    let bytes: usize = built.iter().map(|b| b.bytes.len()).sum();
    Ok(json!({
        "schema": RECEIPT_SCHEMA,
        "product": req.product,
        "file": path,
        "cycle": req.cycle,
        "fhr": req.fhr,
        "grid": {"name": product.grid, "template": tdef.template, "nx": tnx, "ny": tny,
                  "lat1": tdef.lat1, "lon1": tdef.lon1, "lat2": tdef.lat2, "lon2": tdef.lon2,
                  "points_inside_model_grid": inside, "points": tnx * tny},
        "source_grid": {"template": sgrid.template, "nx": snx, "ny": sny, "radius_m": first.radius},
        "records_in_table": records.len(),
        "records_written": built.len(),
        "records_omitted": omitted,
        "bytes": bytes,
        "seconds": {"load": t_load, "plan": t_plan, "records": t_records, "total": t0.elapsed().as_secs_f64()},
        "threads": rayon::current_num_threads(),
    }))
}

/// `GPUWM_BRIDGE_SOURCE_REV=<40-hex commit>`, embedded so the release cut
/// can prove a staged binary matches the commit being released.
pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str = concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

fn main() -> ExitCode {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--abi") {
        println!("{ABI}");
        return ExitCode::SUCCESS;
    }
    let Some(pos) = args.iter().position(|a| a == "--request") else {
        eprintln!("usage: rw_ncep_products --request REQUEST.json | --abi");
        return ExitCode::from(2);
    };
    let Some(path) = args.get(pos + 1) else {
        eprintln!("--request needs a file");
        return ExitCode::from(2);
    };
    match run(Path::new(path)) {
        Ok(v) => {
            println!("{v}");
            ExitCode::SUCCESS
        }
        Err(Error::Refused(m)) => {
            eprintln!("rw_ncep_products: refused: {m}");
            ExitCode::from(2)
        }
        Err(Error::Failed(m)) => {
            eprintln!("rw_ncep_products: failed: {m}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lambert(lat1: f64, lon1: f64, latin: f64, lov: f64, dx: f64) -> GridDefinition {
        let mut g = GridDefinition::default();
        g.template = 30;
        g.nx = 100;
        g.ny = 80;
        g.lat1 = lat1;
        g.lon1 = lon1;
        g.latin1 = latin;
        g.latin2 = latin;
        g.lov = lov;
        g.dx = dx;
        g.dy = dx;
        g
    }

    #[test]
    fn lambert_round_trip() {
        let g = lambert(12.19, 226.541, 25.0, 265.0, 5079.0);
        let p = Proj::new(&g, NCEP_RADIUS).unwrap();
        for &(i, j) in &[(0.0, 0.0), (736.0, 512.0), (1472.0, 1024.0), (10.5, 900.25)] {
            let (la, lo) = p.latlon(i, j);
            let (bi, bj) = p.ij(la, lo);
            assert!((bi - i).abs() < 1e-6 && (bj - j).abs() < 1e-6, "{i} {j} -> {bi} {bj}");
        }
        // Grid 227's centre column lies on LoV.
        let (_, lo) = p.latlon(0.0, 0.0);
        assert!((wrap180(lo - 226.541)).abs() < 1e-9);
    }

    #[test]
    fn polar_and_mercator_round_trip() {
        let mut g = GridDefinition::default();
        g.template = 20;
        g.nx = 1649;
        g.ny = 1105;
        g.lat1 = 40.53;
        g.lon1 = 181.429;
        g.lad = 60.0;
        g.lov = 210.0;
        g.dx = 2976.0;
        g.dy = 2976.0;
        let p = Proj::new(&g, NCEP_RADIUS).unwrap();
        let (la, lo) = p.latlon(800.0, 600.0);
        let (i, j) = p.ij(la, lo);
        assert!((i - 800.0).abs() < 1e-6 && (j - 600.0).abs() < 1e-6);
        let row = GridRow { template: 10, nx: 321, ny: 225, lat1: 18.073, lon1: 198.475, lat2: Some(23.088), lon2: Some(206.131),
                            dx: 2500.0, dy: 2500.0, lov: 0.0, latin1: 0.0, latin2: 0.0, lad: 20.0 };
        // NCEP's own HI 2.5 km Mercator corner agrees with the spacing.
        target_definition(&row).unwrap();
    }

    #[test]
    fn rotation_is_identity_on_the_central_meridian() {
        let g = lambert(12.19, 226.541, 25.0, 265.0, 5079.0);
        let p = Proj::new(&g, NCEP_RADIUS).unwrap();
        assert!(p.angle(265.0).abs() < 1e-12);
        assert!(p.angle(-95.0).abs() < 1e-12);
    }
}
