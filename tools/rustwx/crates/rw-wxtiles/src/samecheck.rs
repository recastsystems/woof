//! The same-samples check (SPEC 4.2): the tile writer's own sampling, run at the PNG's own pixels, must give the
//! band the PNG lane gave every pixel. It reads the fill-only PNG the sink drew of the same request, puts each pixel's
//! place on the grid (the PNG's georeference, then the grid's own points), and samples the request's values there by
//! each rule a PNG lane uses: bilinear between the four points around it, linear on the two triangles of a cell split
//! along its (i, j)-(i+1, j+1) diagonal (the PNG lane's projected-grid path), and the nearest point. A rule that is the
//! PNG's gives 100 % on every pixel the PNG draws in a table colour.

use std::collections::HashMap;
use std::path::Path;

use rustwx_render::{LeveledColormap, PanelGeoReference};
use serde_json::{Value, json};

use crate::cube::vec_of;
use crate::texmap::{LatLonGrid, Locator};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rule {
    Bilinear,
    Triangles,
    Nearest,
}

/// A value at fractional (fi, fj) by a rule; NaN where a needed point holds none.
pub fn value_at(values: &[f32], nx: usize, ny: usize, fi: f64, fj: f64, rule: Rule) -> f64 {
    let i0 = (fi.floor().max(0.0) as usize).min(nx.saturating_sub(2));
    let j0 = (fj.floor().max(0.0) as usize).min(ny.saturating_sub(2));
    let (x, y) = ((fi - i0 as f64).clamp(0.0, 1.0), (fj - j0 as f64).clamp(0.0, 1.0));
    let at = |j: usize, i: usize| values[j * nx + i] as f64;
    let (v00, v10, v01, v11) = (at(j0, i0), at(j0, i0 + 1), at(j0 + 1, i0), at(j0 + 1, i0 + 1));
    match rule {
        Rule::Nearest => at(fj.round().clamp(0.0, (ny - 1) as f64) as usize, fi.round().clamp(0.0, (nx - 1) as f64) as usize),
        Rule::Bilinear => {
            if v00 == v10 && v00 == v01 && v00 == v11 {
                return v00;
            }
            (v00 * (1.0 - x) + v10 * x) * (1.0 - y) + (v01 * (1.0 - x) + v11 * x) * y
        }
        Rule::Triangles => {
            if v00 == v10 && v00 == v01 && v00 == v11 {
                return v00;
            }
            if x >= y { v00 + x * (v10 - v00) + y * (v11 - v10) } else { v00 + y * (v01 - v00) + x * (v11 - v01) }
        }
    }
}

/// The band a value falls in on the PNG's own band list (the index of its colour), None where the PNG draws none.
fn band(cmap: &LeveledColormap, v: f64) -> Option<i64> {
    if !v.is_finite() || cmap.mask_below.is_some_and(|m| v < m) {
        return None;
    }
    let l = &cmap.levels;
    if v < l[0] {
        return Some(-1);
    }
    let n = l.len() - 1;
    if v >= l[n] {
        return Some(n as i64);
    }
    Some((l.partition_point(|e| *e <= v) - 1).min(n - 1) as i64)
}

/// Run the check on the PNG at `png`. Returns, per rule, the share of compared pixels whose band is the PNG's.
pub fn check(png: &Path, georef: &PanelGeoReference, nx: usize, ny: usize, lat: &[f32], lon: &[f32], values: &[f32], cmap: &LeveledColormap) -> Value {
    let Ok(img) = image::open(png).map(|i| i.to_rgba8()) else { return json!({"error": "no PNG"}) };
    let hexc = |c: rustwx_render::Rgba| [c.r, c.g, c.b];
    let mut bands_of: HashMap<[u8; 3], Vec<i64>> = HashMap::new();
    for (i, c) in cmap.colors.iter().enumerate() {
        bands_of.entry(hexc(*c)).or_default().push(i as i64);
    }
    if let Some(u) = cmap.under_color {
        bands_of.entry(hexc(u)).or_default().push(-1);
    }
    if let Some(o) = cmap.over_color {
        bands_of.entry(hexc(o)).or_default().push(cmap.levels.len() as i64 - 1);
    }
    let ll = LatLonGrid::detect(nx, ny, lat, lon);
    let loc = if ll.is_none() { Some(Locator::new(nx, ny, lat, lon)) } else { None };
    let rules = [Rule::Bilinear, Rule::Triangles, Rule::Nearest];
    let mut hit: HashMap<(Rule, u8), u64> = HashMap::new();
    let (mut compared, mut exact, mut drawn) = (0u64, 0u64, 0u64);
    let r = georef.plot_rect_px;
    let mut last: Option<(usize, usize)> = None;
    for py in (r.y + 1..r.y + r.height.saturating_sub(1)).step_by(2) {
        for px in (r.x + 1..r.x + r.width.saturating_sub(1)).step_by(2) {
            let p = img.get_pixel(px, py);
            if p.0[3] < 250 {
                continue;
            }
            drawn += 1;
            let Some(bs) = bands_of.get(&[p.0[0], p.0[1], p.0[2]]) else { continue };
            exact += 1;
            for (oi, off) in [0.0, 0.5].into_iter().enumerate() {
                let Some((a, o)) = georef.pixel_to_lonlat(px as f64 + off, py as f64 + off) else { continue };
                let place = if let Some(g) = ll {
                    g.frac(nx, ny, a, o)
                } else {
                    let l = loc.as_ref().unwrap();
                    let c = vec_of(a, o);
                    let start = last.unwrap_or_else(|| l.seed(c));
                    let f = l.find(c, start, 0.75 * l.spacing_km).or_else(|| l.find(c, l.seed(c), 0.75 * l.spacing_km));
                    last = f.map(|f| (f.i, f.j));
                    f.map(|f| (f.fi, f.fj))
                };
                let Some((fi, fj)) = place else { continue };
                if oi == 0 {
                    compared += 1;
                }
                for rule in rules {
                    if let Some(b) = band(cmap, value_at(values, nx, ny, fi, fj, rule)) {
                        if bs.contains(&b) {
                            *hit.entry((rule, oi as u8)).or_default() += 1;
                        }
                    }
                }
            }
        }
    }
    // Where the PNG's pixels really sample the grid (RW_TILES_SAMECHECK=2): bilinear matches for shifts of the place
    // taken for each pixel, -1..1 px by 0.25, in each half of the map.
    let mut shift = Value::Null;
    if std::env::var("RW_TILES_SAMECHECK").is_ok_and(|v| v == "2") {
        let mut halves = serde_json::Map::new();
        for (name, xa, xb, ya, yb) in [("west", 0.0, 0.5, 0.0, 1.0), ("east", 0.5, 1.0, 0.0, 1.0), ("north", 0.0, 1.0, 0.0, 0.5), ("south", 0.0, 1.0, 0.5, 1.0)] {
            let mut best = (0.0f64, 0.0, 0.0);
            for sy in -4..=4 {
                for sx in -4..=4 {
                    let (ox, oy) = (sx as f64 * 0.25, sy as f64 * 0.25);
                    let (mut n, mut ok) = (0u64, 0u64);
                    let mut last: Option<(usize, usize)> = None;
                    let x0 = r.x + 2 + (xa * r.width as f64) as u32;
                    let x1 = r.x + (xb * r.width as f64) as u32;
                    let y0 = r.y + 2 + (ya * r.height as f64) as u32;
                    let y1 = r.y + (yb * r.height as f64) as u32;
                    for py in (y0..y1.saturating_sub(2)).step_by(5) {
                        for px in (x0..x1.saturating_sub(2)).step_by(5) {
                            let p = img.get_pixel(px, py);
                            if p.0[3] < 250 {
                                continue;
                            }
                            let Some(bs) = bands_of.get(&[p.0[0], p.0[1], p.0[2]]) else { continue };
                            let Some((a, o)) = georef.pixel_to_lonlat(px as f64 + ox, py as f64 + oy) else { continue };
                            let place = if let Some(g) = ll {
                                g.frac(nx, ny, a, o)
                            } else {
                                let l = loc.as_ref().unwrap();
                                let c = vec_of(a, o);
                                let f = l.find(c, last.unwrap_or_else(|| l.seed(c)), 0.75 * l.spacing_km);
                                last = f.map(|f| (f.i, f.j));
                                f.map(|f| (f.fi, f.fj))
                            };
                            let Some((fi, fj)) = place else { continue };
                            n += 1;
                            if band(cmap, value_at(values, nx, ny, fi, fj, Rule::Bilinear)).is_some_and(|b| bs.contains(&b)) {
                                ok += 1;
                            }
                        }
                    }
                    let share = ok as f64 / n.max(1) as f64;
                    if share > best.0 {
                        best = (share, ox, oy);
                    }
                }
            }
            halves.insert(name.into(), json!({"best": (best.0 * 1e4).round() / 1e4, "dx": best.1, "dy": best.2}));
        }
        shift = Value::Object(halves);
    }
    let share = |rule: Rule, oi: u8| (*hit.get(&(rule, oi)).unwrap_or(&0) as f64 / compared.max(1) as f64 * 1e5).round() / 1e5;
    json!({
        "pixelsDrawn": drawn, "exactColour": exact, "compared": compared,
        "atIndex": {"bilinear": share(Rule::Bilinear, 0), "triangles": share(Rule::Triangles, 0), "nearest": share(Rule::Nearest, 0)},
        "atCentre": {"bilinear": share(Rule::Bilinear, 1), "triangles": share(Rule::Triangles, 1), "nearest": share(Rule::Nearest, 1)},
        "sampleShift": shift,
    })
}
