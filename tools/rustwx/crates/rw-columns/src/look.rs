//! A section drawn from the column files with the Rust cross-section renderer (`rustwx-cross-section`), for looking
//! at the columns as a section shows them. Two ways, as the page draws them:
//!
//! - **cells**: each crossed cell is a column of its own boxes, its true span along the path and its own interface
//!   heights, flat in each level's value. The terrain-following levels step cell by cell over mountains.
//! - **smooth**: values sit at each cell's crossing midpoint and each level's mid-height, interpolated linearly in
//!   height up each column and then along the path between neighbouring midpoints. Never from a cell the path does
//!   not cross.
//!
//! Colours are the field's section style (`columns/style/<field>.json`), band for band: a value is put in its band
//! and the band's colour drawn, so the legend is exact. Potential-temperature contours, every tenth model interface
//! (the model's own levels) and the terrain from interface 1 are drawn over it.

use std::path::{Path, PathBuf};

use rustwx_cross_section::{
    render_scalar_section, Color, CrossSectionRenderRequest, ScalarContourOverlayBundle, ScalarSection, SectionMetadata,
    TerrainProfile, VerticalAxis,
};
use serde_json::{json, Value};

use crate::cells::lat_lon;
use crate::read::Run;
use crate::{fail, Result};

/// One crossed cell of a path (rw-hexpath `Crossed`, as JSON).
#[derive(Debug, Clone)]
pub struct Crossed {
    pub pos: usize,
    pub s0_km: f64,
    pub s1_km: f64,
    /// Entry and exit, latitude and longitude.
    pub enter: (f64, f64),
    pub exit: (f64, f64),
}

/// A path's crossings from JSON: an array, or `{"cells": [...]}`; each `{pos, s0Km|s0_km, s1Km|s1_km}` with the
/// entry and exit as `enter`/`exit` unit vectors (the cell file's axes) or `enterLatLon`/`exitLatLon`.
pub fn read_path(path: &Path) -> Result<Vec<Crossed>> {
    let v: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    // `rw_hexpath walk` writes {"crossings": [{pos, s0, s1, enterLat, enterLon, leg}, ...]}.
    let arr = v
        .get("crossings")
        .or_else(|| v.get("cells").filter(|c| c.is_array()))
        .unwrap_or(&v)
        .as_array()
        .cloned()
        .unwrap_or_default();
    let f = |c: &Value, keys: &[&str]| keys.iter().find_map(|k| c.get(*k).and_then(Value::as_f64));
    let ll = |c: &Value, vec_key: &str, ll_key: &str, lat_key: &str, lon_key: &str| -> Option<(f64, f64)> {
        if let (Some(a), Some(b)) = (c.get(lat_key).and_then(Value::as_f64), c.get(lon_key).and_then(Value::as_f64)) {
            return Some((a, b));
        }
        if let Some(a) = c.get(ll_key).and_then(Value::as_array) {
            return Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?));
        }
        let a = c.get(vec_key)?.as_array()?;
        Some(lat_lon([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?]))
    };
    let mut out = Vec::with_capacity(arr.len());
    for c in &arr {
        let (Some(pos), Some(s0), Some(s1), Some(enter)) = (
            c.get("pos").and_then(Value::as_u64),
            f(c, &["s0Km", "s0_km", "s0"]),
            f(c, &["s1Km", "s1_km", "s1"]),
            ll(c, "enter", "enterLatLon", "enterLat", "enterLon"),
        ) else {
            return fail(format!("{}: not a path of crossed cells", path.display()));
        };
        let exit = ll(c, "exit", "exitLatLon", "exitLat", "exitLon");
        out.push((pos as usize, s0, s1, enter, exit));
    }
    if out.len() < 2 {
        return fail(format!("{}: not a path of crossed cells", path.display()));
    }
    // A crossing with no exit leaves where the next enters; the last keeps the way the path was going.
    let n = out.len();
    let crossed = (0..n)
        .map(|i| {
            let (pos, s0, s1, enter, exit) = out[i];
            let exit = exit.unwrap_or_else(|| {
                if i + 1 < n {
                    out[i + 1].3
                } else {
                    let prev = out[i - 1].3;
                    (2.0 * enter.0 - prev.0, 2.0 * enter.1 - prev.1)
                }
            });
            Crossed { pos, s0_km: s0, s1_km: s1, enter, exit }
        })
        .collect();
    Ok(crossed)
}

/// What to draw.
#[derive(Debug, Clone)]
pub struct LookSpec {
    pub root: PathBuf,
    pub hour: u32,
    pub field: String,
    pub cells_mode: bool,
    pub top_km: f64,
    pub width: u32,
    pub height: u32,
    pub out: PathBuf,
    pub path: Vec<Crossed>,
    pub path_name: String,
}

fn bearing_deg(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (la1, la2, dl) = (a.0.to_radians(), b.0.to_radians(), (b.1 - a.1).to_radians());
    let y = dl.sin() * la2.cos();
    let x = la1.cos() * la2.sin() - la1.sin() * la2.cos() * dl.cos();
    y.atan2(x).to_degrees()
}

fn hex_color(s: &str) -> Color {
    let s = s.trim_start_matches('#');
    let p = |i: usize| u8::from_str_radix(s.get(i..i + 2).unwrap_or("00"), 16).unwrap_or(0);
    if s.len() >= 8 { Color::rgba(p(0), p(2), p(4), p(6)) } else { Color::rgb(p(0), p(2), p(4)) }
}

/// The style's bands: where a value falls, as a coordinate (under = 0..1, band i = 1 + i .. 2 + i, over = N+1..N+2).
struct Bands {
    edges: Vec<f64>,
    colors: Vec<Color>,
    under: Option<Color>,
    over: Option<Color>,
    mask_below: Option<f64>,
}

impl Bands {
    fn from_style(st: &Value) -> Result<Bands> {
        let edges: Vec<f64> = st.get("edges").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        let colors: Vec<Color> = st.get("colors").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(hex_color).collect()).unwrap_or_default();
        if edges.len() < 2 || colors.len() + 1 != edges.len() {
            return fail("a section style without matching edges and colours");
        }
        Ok(Bands {
            edges,
            colors,
            under: st.get("under").and_then(Value::as_str).map(hex_color),
            over: st.get("over").and_then(Value::as_str).map(hex_color),
            mask_below: st.get("maskBelow").and_then(Value::as_f64),
        })
    }

    fn n(&self) -> usize {
        self.colors.len()
    }

    /// The flat coordinate a value is drawn at (the middle of its band); NaN for no value or masked.
    fn coord(&self, v: f64) -> f32 {
        if !v.is_finite() || self.mask_below.is_some_and(|m| v < m) {
            return f32::NAN;
        }
        let e = &self.edges;
        if v < e[0] {
            return 0.5;
        }
        if v >= e[e.len() - 1] {
            return self.n() as f32 + 1.5;
        }
        let i = e.partition_point(|&x| x <= v) - 1;
        i as f32 + 1.5
    }

    /// Where a tick value sits on the bar.
    fn tick(&self, v: f64) -> f32 {
        let e = &self.edges;
        let i = e.partition_point(|&x| x <= v).clamp(1, e.len() - 1) - 1;
        (1.0 + i as f64 + (v - e[i]) / (e[i + 1] - e[i])) as f32
    }

    /// The renderer's palette: each band's colour repeated, so its blend between entries never mixes two bands.
    fn palette(&self) -> Vec<Color> {
        const REP: usize = 24;
        let mut out = Vec::new();
        let first = self.under.unwrap_or(self.colors[0]);
        let last = self.over.unwrap_or(self.colors[self.n() - 1]);
        for c in std::iter::once(first).chain(self.colors.iter().copied()).chain(std::iter::once(last)) {
            out.extend(std::iter::repeat_n(c, REP));
        }
        out
    }
}

/// One column's values on a height, by levels (`cells`: the box the height falls in) or linear in height between
/// level mid-heights (`smooth`). `zc` are the values' heights (full-level mid-heights, or interfaces for w), `zi` the
/// interfaces (`zi[0]` the ground).
fn column_at(vals: &[f64], zc: &[f64], zi: &[f64], interface_grid: bool, h: f64, cells: bool) -> f64 {
    if h < zi[0] {
        return f64::NAN;
    }
    if cells {
        if interface_grid {
            // An interface's box runs from the full level under it to the one over it.
            let i = zc.partition_point(|&z| z <= h);
            let lo = if i == 0 { zc[0] } else { 0.5 * (zc[i - 1] + zc[i.min(zc.len() - 1)]) };
            let k = if h < lo { i.saturating_sub(1) } else { i.min(vals.len() - 1) };
            return vals[k.min(vals.len() - 1)];
        }
        let k = zi.partition_point(|&z| z <= h).saturating_sub(1);
        return if k < vals.len() { vals[k] } else { f64::NAN };
    }
    if h <= zc[0] {
        return vals[0];
    }
    let i = zc.partition_point(|&z| z <= h);
    if i >= zc.len() {
        return if h <= *zi.last().unwrap() { vals[vals.len() - 1] } else { f64::NAN };
    }
    let t = (h - zc[i - 1]) / (zc[i] - zc[i - 1]);
    let (a, b) = (vals[i - 1], vals[i]);
    if a.is_finite() && b.is_finite() { a + t * (b - a) } else { f64::NAN }
}

/// Draw a section to a PNG. Returns what was drawn.
pub fn look(spec: &LookSpec) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let run = Run::open(&spec.root)?;
    let pos: Vec<usize> = spec.path.iter().map(|c| c.pos).collect();
    let m = pos.len();
    let mut zfile = run.heights()?;
    let zall: Vec<f64> = zfile.values(&pos)?.into_iter().map(f64::from).collect();
    let li = zfile.header.levels;
    // The field's values a cell: a column field, or the wind speed / across-section wind from u and v.
    let (vals, levels_n, grid, name, units) = match spec.field.as_str() {
        "wind_speed" | "across_wind" => {
            let u: Vec<f64> = run.field("u", spec.hour)?.values(&pos)?.into_iter().map(f64::from).collect();
            let v: Vec<f64> = run.field("v", spec.hour)?.values(&pos)?.into_iter().map(f64::from).collect();
            let l = u.len() / m;
            let mut out = vec![0.0; u.len()];
            for (j, c) in spec.path.iter().enumerate() {
                let b = bearing_deg(c.enter, c.exit).to_radians();
                for k in 0..l {
                    let (uu, vv) = (u[j * l + k], v[j * l + k]);
                    out[j * l + k] = if spec.field == "wind_speed" {
                        uu.hypot(vv) * 1.9438445
                    } else {
                        (vv * b.sin() - uu * b.cos()) * 1.9438445
                    };
                }
            }
            let name = if spec.field == "wind_speed" { "Wind speed" } else { "Across-section wind" };
            (out, l, "full".to_string(), name.to_string(), "kt".to_string())
        }
        f => {
            let mut file = run.field(f, spec.hour)?;
            let vals: Vec<f64> = file.values(&pos)?.into_iter().map(f64::from).collect();
            let row = run.index.get("fields").and_then(Value::as_array).and_then(|a| a.iter().find(|r| r.get("id").and_then(Value::as_str) == Some(f))).cloned().unwrap_or(Value::Null);
            let name = row.get("name").and_then(Value::as_str).unwrap_or(f).to_string();
            (vals, file.header.levels, file.header.grid.clone(), name, file.header.units().to_string())
        }
    };
    let interface_grid = grid == "interface";
    let st_path = spec.root.join(format!("columns/style/{}{}.json", spec.field, if spec.top_km > 20.5 { "-45km" } else { "" }));
    let style: Value = serde_json::from_slice(&std::fs::read(&st_path).map_err(|e| crate::ColumnsError(format!("{}: {e}", st_path.display())))?)?;
    let bands = Bands::from_style(&style)?;
    // Theta, for the contours.
    let theta: Vec<f64> = run.field("theta", spec.hour)?.values(&pos)?.into_iter().map(f64::from).collect();
    let zi = |j: usize| &zall[j * li..(j + 1) * li];
    let zf: Vec<Vec<f64>> = (0..m).map(|j| crate::column::full_heights(zi(j))).collect();
    let zc = |j: usize| if interface_grid { zi(j).to_vec() } else { zf[j].clone() };
    // The grid the renderer draws: one sample a pixel or so along the path, 600 heights.
    let total = spec.path.last().unwrap().s1_km;
    let s0 = spec.path[0].s0_km;
    let nx = (spec.width as usize).clamp(200, 2400);
    let nz = 600usize;
    let top_m = spec.top_km * 1000.0;
    let xs: Vec<f64> = (0..nx).map(|i| s0 + (total - s0) * i as f64 / (nx - 1) as f64).collect();
    let hs: Vec<f64> = (0..nz).map(|i| top_m * i as f64 / (nz - 1) as f64).collect();
    let mids: Vec<f64> = spec.path.iter().map(|c| 0.5 * (c.s0_km + c.s1_km)).collect();
    let mut field = vec![f32::NAN; nx * nz];
    let mut th = vec![f32::NAN; nx * nz];
    let mut lev = vec![f32::NAN; nx * nz];
    let mut ground = vec![0.0f64; nx];
    let level_index = |j: usize, h: f64| -> f64 {
        // The fractional interface number (1-based) at a height, linear between interfaces.
        let z = zi(j);
        if h < z[0] {
            return f64::NAN;
        }
        let i = z.partition_point(|&x| x <= h);
        if i >= z.len() {
            return f64::NAN;
        }
        i as f64 + (h - z[i - 1]) / (z[i] - z[i - 1])
    };
    for (ix, &s) in xs.iter().enumerate() {
        // The cell the sample is in, and the two midpoints around it.
        let jc = spec.path.partition_point(|c| c.s1_km <= s).min(m - 1);
        let jm = mids.partition_point(|&x| x <= s);
        let (ja, jb, t) = if jm == 0 {
            (0, 0, 0.0)
        } else if jm >= m {
            (m - 1, m - 1, 0.0)
        } else {
            (jm - 1, jm, (s - mids[jm - 1]) / (mids[jm] - mids[jm - 1]))
        };
        ground[ix] = if spec.cells_mode { zi(jc)[0] } else { zi(ja)[0] * (1.0 - t) + zi(jb)[0] * t };
        for (iz, &h) in hs.iter().enumerate() {
            let at = iz * nx + ix;
            if h < ground[ix] {
                continue;
            }
            let v = if spec.cells_mode {
                column_at(&vals[jc * levels_n..(jc + 1) * levels_n], &zc(jc), zi(jc), interface_grid, h, true)
            } else {
                let a = column_at(&vals[ja * levels_n..(ja + 1) * levels_n], &zc(ja), zi(ja), interface_grid, h, false);
                let b = column_at(&vals[jb * levels_n..(jb + 1) * levels_n], &zc(jb), zi(jb), interface_grid, h, false);
                if a.is_finite() && b.is_finite() { a + t * (b - a) } else if a.is_finite() { a } else { b }
            };
            field[at] = bands.coord(v);
            let l = theta.len() / m;
            let ta = column_at(&theta[ja * l..(ja + 1) * l], &zf[ja], zi(ja), false, h, false);
            let tb = column_at(&theta[jb * l..(jb + 1) * l], &zf[jb], zi(jb), false, h, false);
            th[at] = (ta + t * (tb - ta)) as f32;
            let (la, lb) = (level_index(ja, h), level_index(jb, h));
            lev[at] = if spec.cells_mode { level_index(jc, h) as f32 } else { (la + t * (lb - la)) as f32 };
        }
    }
    let axis = VerticalAxis::height_km(hs.iter().map(|h| h / 1000.0).collect()).map_err(|e| crate::ColumnsError(e.to_string()))?;
    let err = |e: rustwx_cross_section::CrossSectionError| crate::ColumnsError(e.to_string());
    let terrain = TerrainProfile::from_surface_height_m(xs.clone(), ground.clone()).map_err(err)?;
    let caption = run.index.get("caption").cloned().unwrap_or(Value::Null);
    let start = caption.get("start").and_then(Value::as_str).unwrap_or("");
    let title = format!(
        "{name} ({units}) · +{} h from {} · {} · {} cells · {:.0} km · {}",
        spec.hour,
        start.replace("T", " ").replace(":00:00Z", " UTC"),
        if interface_grid { format!("{} model levels ({levels_n} interfaces)", levels_n - 1) } else { format!("{levels_n} model levels") },
        m,
        total - s0,
        if spec.cells_mode { "the model's cells" } else { "smooth" }
    );
    let meta = SectionMetadata::new().titled(title).field(name.clone(), units.clone()).valid_at(spec.path_name.clone());
    let section = ScalarSection::new(xs.clone(), axis.clone(), field).map_err(err)?.with_metadata(meta).with_terrain(terrain.clone()).map_err(err)?;
    let theta_sec = ScalarSection::new(xs.clone(), axis.clone(), th).map_err(err)?;
    let lev_sec = ScalarSection::new(xs.clone(), axis, lev).map_err(err)?;
    // Potential temperature every 10 K to 400 K and every 25 K above (the style's full list is the page's, at every
    // 2 and 5 K; a 1,800-pixel picture of 20 km reads better thinned), and every tenth model interface, faint.
    let contours: Vec<f32> = style_theta_contours(&spec.root)
        .into_iter()
        .filter(|&v| if v <= 400.0 { (v / 10.0).fract().abs() < 1e-9 } else { (v / 25.0).fract().abs() < 1e-9 })
        .map(|v| v as f32)
        .collect();
    let mut theta_overlay =
        ScalarContourOverlayBundle::new(theta_sec, contours).with_label("Potential temperature").with_units("K");
    theta_overlay.color = Color::rgba(20, 24, 29, 215);
    let mut level_overlay =
        ScalarContourOverlayBundle::new(lev_sec, (1..=12).map(|i| (i * 10) as f32).collect()).with_label("Model interfaces 10, 20, ... 120");
    level_overlay.color = Color::rgba(40, 40, 40, 70);
    let ticks: Vec<(f32, String)> = style
        .get("ticks")
        .and_then(Value::as_array)
        .zip(style.get("tickLabels").and_then(Value::as_array))
        .map(|(t, l)| t.iter().zip(l).filter_map(|(t, l)| Some((bands.tick(t.as_f64()?), l.as_str()?.to_string()))).collect())
        .unwrap_or_default();
    let req = CrossSectionRenderRequest {
        width: spec.width,
        height: spec.height,
        palette: bands.palette(),
        value_range: Some((0.0, bands.n() as f32 + 2.0)),
        colorbar_ticks: ticks,
        colorbar_label: Some(format!("{name} ({units})")),
        isotherms_c: vec![],
        highlight_isotherm_c: None,
        contour_overlays: vec![level_overlay, theta_overlay],
        ..Default::default()
    };
    let r = render_scalar_section(&section, &req).map_err(err)?;
    let img = image::RgbaImage::from_raw(r.width(), r.height(), r.rgba().to_vec()).ok_or_else(|| crate::ColumnsError("render size".into()))?;
    if let Some(p) = spec.out.parent() {
        std::fs::create_dir_all(p)?;
    }
    img.save(&spec.out).map_err(|e| crate::ColumnsError(e.to_string()))?;
    Ok(json!({"out": spec.out, "cells": m, "km": total - s0, "field": spec.field, "mode": if spec.cells_mode { "cells" } else { "smooth" },
              "topKm": spec.top_km, "ms": t0.elapsed().as_millis()}))
}

fn style_theta_contours(root: &Path) -> Vec<f64> {
    std::fs::read(root.join("columns/style/theta.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| v.get("contours").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect()))
        .unwrap_or_else(crate::style::theta_contours)
}
