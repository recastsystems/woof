//! Parity with the PNG at the PNG's own pixels (SPEC 4.2 and 4.3 without a screenshot): for every pixel of the
//! renderer's fill-only PNG, the place under it by the PNG's own georeference, then the colour the globe's shader
//! draws there from the packed tiles (`wx/glsl.ts` `wxFillCode` and `wxFill`, line for line), and the two compared.
//!
//! A browser screenshot compared with a PNG resamples one picture into the other's pixels, so every band edge can
//! land a pixel off by the resampling alone (check 3: the screenshot test put each place on PNG pixel
//! `floor(rx * width)`, where the renderer's georeference puts it on `rx * (width - 1)`, half a pixel to a pixel off
//! over the whole map). Here no picture is resampled: each PNG pixel is compared with the shader's colour at that
//! pixel's own place, so what remains is how the two sample the same grid.

use std::collections::HashMap;
use std::path::Path;

use rustwx_render::PanelGeoReference;
use serde_json::{Value, json};

use crate::codec::{Delta, decode_tile};
use crate::cube::{TILE, TileId, face_of, face_uv, vec_of};

/// A packed plane-hour (`.wpk`), its tiles decoded on demand.
pub struct Wpk {
    bytes: Vec<u8>,
    hl: usize,
    rows: HashMap<TileId, (usize, usize)>,
    cache: HashMap<TileId, Vec<u16>>,
    delta: Delta,
}

impl Wpk {
    pub fn open(path: &Path, delta: Delta) -> std::io::Result<Wpk> {
        let bytes = std::fs::read(path)?;
        let hl = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..8 + hl]).map_err(std::io::Error::other)?;
        let mut rows = HashMap::new();
        for t in header["tiles"].as_array().into_iter().flatten() {
            let t: Vec<u64> = t.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
            rows.insert(TileId { level: t[0] as u8, face: t[1] as u8, x: t[2] as u16, y: t[3] as u16 }, (t[4] as usize, t[5] as usize));
        }
        Ok(Wpk { bytes, hl, rows, cache: HashMap::new(), delta })
    }

    pub fn levels(&self) -> Vec<u8> {
        let mut l: Vec<u8> = self.rows.keys().map(|t| t.level).collect();
        l.sort();
        l.dedup();
        l
    }

    /// The code of global texel (gx, gy) of a face at a level; None where no tile is packed.
    pub fn code(&mut self, level: u8, face: u8, gx: i64, gy: i64) -> Option<u16> {
        let id = TileId { level, face, x: (gx as usize / TILE) as u16, y: (gy as usize / TILE) as u16 };
        if !self.cache.contains_key(&id) {
            let (o, l) = *self.rows.get(&id)?;
            let blob = &self.bytes[8 + self.hl + o..8 + self.hl + o + l];
            self.cache.insert(id, decode_tile(blob, self.delta));
        }
        let c = self.cache.get(&id)?;
        Some(c[(gy as usize % TILE) * TILE + gx as usize % TILE])
    }

    pub fn has(&self, level: u8, face: u8, tx: i64, ty: i64) -> bool {
        self.rows.contains_key(&TileId { level, face, x: tx as u16, y: ty as u16 })
    }
}

/// The shader's fill read (`wxFillCode`): the finest level from `lw` down holding a value here; the texel as it is,
/// or bilinear within its tile; at a window's rim the level beneath, read the same way.
pub fn fill_code(w: &mut Wpk, face: u8, u: f64, v: f64, lw: u8, bilin: bool, mag_bilin: bool) -> f64 {
    let mut rim = 0.0;
    for l in (0..=lw).rev() {
        let n = (TILE << l) as f64;
        let gx = (u * n).floor().clamp(0.0, n - 1.0) as i64;
        let gy = (v * n).floor().clamp(0.0, n - 1.0) as i64;
        let (tx, ty) = (gx >> 8, gy >> 8);
        if !w.has(l, face, tx, ty) {
            continue;
        }
        let c = w.code(l, face, gx, gy).unwrap_or(0) as f64;
        if c == 0.0 {
            continue;
        }
        if !bilin && !(mag_bilin && l < lw) {
            return c;
        }
        let (qx, qy) = (u * n - 0.5, v * n - 0.5);
        let (t0x, t0y) = (tx << 8, ty << 8);
        let ax = (qx.floor() as i64).clamp(t0x, t0x + 255);
        let ay = (qy.floor() as i64).clamp(t0y, t0y + 255);
        let (bx, by) = ((ax + 1).clamp(t0x, t0x + 255), (ay + 1).clamp(t0y, t0y + 255));
        let (wx, wy) = ((qx - ax as f64).clamp(0.0, 1.0), (qy - ay as f64).clamp(0.0, 1.0));
        let at = |w: &mut Wpk, x: i64, y: i64| w.code(l, face, x, y).unwrap_or(0) as f64;
        let (c00, c10, c01, c11) = (at(w, ax, ay), at(w, bx, ay), at(w, ax, by), at(w, bx, by));
        let lo = c00.min(c10).min(c01).min(c11);
        if lo == 0.0 && l > 0 {
            if rim == 0.0 {
                rim = c;
            }
            continue;
        }
        if lo < 2.0 {
            return c;
        }
        let a = c00 + (c10 - c00) * wx;
        let b = c01 + (c11 - c01) * wx;
        return a + (b - a) * wy;
    }
    rim
}

/// What the shader draws for a code (`wxFill`): a band index, or None for nothing (clear, or under/over colours
/// given as `Some(-1)` / `Some(n)`).
pub fn band_of(code: f64, b0: i64, s: i64, n: i64, mask: i64) -> Option<i64> {
    let c = (code + 0.5).floor() as i64;
    if c < mask {
        return None;
    }
    if c < b0 {
        return Some(-1);
    }
    Some(((c - b0) / s).min(n))
}

fn hex(c: &str) -> [u8; 4] {
    let p = |i: usize| u8::from_str_radix(&c[i..i + 2], 16).unwrap_or(0);
    [p(0), p(2), p(4), p(6)]
}

/// Where the tiles' field sits against the PNG's: for shifts of the place taken for each PNG pixel (in PNG pixels,
/// -1.5..1.5 by 0.25), the mean band difference between the tiles and the PNG over every fourth pixel that both
/// colour with an exact table colour. A drawing registered with the tiles is best at (0, 0).
pub fn scan(png: &Path, georef: &PanelGeoReference, wpk: &mut Wpk, style: &Value, level: u8, bilinear: bool, region: [f64; 4]) -> Value {
    let img = image::open(png).expect("read the PNG").to_rgba8();
    let colors: Vec<[u8; 4]> = style["colors"].as_array().unwrap().iter().map(|c| hex(c.as_str().unwrap())).collect();
    let coding = &style["coding"];
    let (b0, s, n) = (coding["B"].as_i64().unwrap(), coding["s"].as_i64().unwrap(), coding["n"].as_i64().unwrap());
    let mut band_of_colour: HashMap<[u8; 3], i64> = HashMap::new();
    let mut dup = std::collections::HashSet::new();
    for (i, c) in colors.iter().enumerate() {
        if band_of_colour.insert([c[0], c[1], c[2]], i as i64).is_some() {
            dup.insert([c[0], c[1], c[2]]);
        }
    }
    let blend = style["blend"] == "value";
    let r = georef.plot_rect_px;
    let mut best = (f64::MAX, 0.0, 0.0);
    let mut rows = Vec::new();
    for sy in -6..=6 {
        for sx in -6..=6 {
            let (ox, oy) = (sx as f64 * 0.25, sy as f64 * 0.25);
            let (mut sum, mut cnt, mut same) = (0f64, 0u64, 0u64);
            let (x0, x1) = (r.x + 2 + (region[0] * r.width as f64) as u32, r.x + (region[1] * r.width as f64) as u32).min_max();
            let (y0, y1) = (r.y + 2 + (region[2] * r.height as f64) as u32, r.y + (region[3] * r.height as f64) as u32).min_max();
            for py in (y0..y1.saturating_sub(2)).step_by(3) {
                for px in (x0..x1.saturating_sub(2)).step_by(3) {
                    let q = img.get_pixel(px, py);
                    if q.0[3] < 250 || dup.contains(&[q.0[0], q.0[1], q.0[2]]) {
                        continue;
                    }
                    let Some(&pb) = band_of_colour.get(&[q.0[0], q.0[1], q.0[2]]) else { continue };
                    let Some((lat, lon)) = georef.pixel_to_lonlat(px as f64 + ox, py as f64 + oy) else { continue };
                    let p = vec_of(lat, lon);
                    let f = face_of(p);
                    let (us, ut) = face_uv(f, p);
                    let code = fill_code(wpk, f as u8, (us + 1.0) * 0.5, (1.0 - ut) * 0.5, level, bilinear && blend, blend);
                    let Some(tb) = (if code == 0.0 { None } else { band_of(code, b0, s, n, 2) }) else { continue };
                    if tb < 0 || tb >= n {
                        continue;
                    }
                    sum += (tb - pb).abs() as f64;
                    same += (tb == pb) as u64;
                    cnt += 1;
                }
            }
            let m = sum / cnt.max(1) as f64;
            if m < best.0 {
                best = (m, ox, oy);
            }
            if sx == 0 || sy == 0 {
                rows.push(json!([ox, oy, (m * 1000.0).round() / 1000.0, same as f64 / cnt.max(1) as f64]));
            }
        }
    }
    json!({"best": {"meanBandDiff": best.0, "dx": best.1, "dy": best.2}, "axes": rows})
}

trait MinMax {
    fn min_max(self) -> (u32, u32);
}
impl MinMax for (u32, u32) {
    fn min_max(self) -> (u32, u32) {
        (self.0.min(self.1), self.0.max(self.1))
    }
}

pub struct Options {
    pub level: u8,
    pub bilinear: bool,
    /// The place of PNG pixel (px, py) is taken at georeference pixel (px + offset, py + offset).
    pub offset: f64,
}

/// Compare one PNG with the tiles. Returns the counts as JSON and, when asked, a difference picture (green the same
/// colour, yellow within the PNG's 3 x 3, orange allowed by the spec, red not allowed, blue the PNG clear where the
/// tiles draw, magenta the tiles clear where the PNG draws).
pub fn compare(png: &Path, georef: &PanelGeoReference, wpk: &mut Wpk, style: &Value, o: &Options, diff: Option<&Path>) -> Value {
    let img = image::open(png).expect("read the PNG").to_rgba8();
    let (w, h) = img.dimensions();
    let colors: Vec<[u8; 4]> = style["colors"].as_array().unwrap().iter().map(|c| hex(c.as_str().unwrap())).collect();
    let under = style["under"].as_str().map(hex);
    let over = style["over"].as_str().map(hex);
    let coding = &style["coding"];
    let (b0, s, n) = (coding["B"].as_i64().unwrap(), coding["s"].as_i64().unwrap(), coding["n"].as_i64().unwrap());
    let mask = 2;
    // A colour to the bands that wear it (a table may give two bands one colour).
    let mut bands_of: HashMap<[u8; 3], Vec<i64>> = HashMap::new();
    for (i, c) in colors.iter().enumerate() {
        bands_of.entry([c[0], c[1], c[2]]).or_default().push(i as i64);
    }
    if let Some(u) = under {
        bands_of.entry([u[0], u[1], u[2]]).or_default().push(-1);
    }
    if let Some(v) = over {
        bands_of.entry([v[0], v[1], v[2]]).or_default().push(n);
    }
    let exact = |p: &image::Rgba<u8>| -> Option<&Vec<i64>> {
        if p.0[3] < 250 {
            return None;
        }
        bands_of.get(&[p.0[0], p.0[1], p.0[2]])
    };
    let mut colour_of_band = |b: i64| -> [u8; 3] {
        if b < 0 {
            let u = under.unwrap_or([0, 0, 0, 0]);
            return [u[0], u[1], u[2]];
        }
        let c = if b >= n { over.unwrap_or(colors[colors.len() - 1]) } else { colors[b as usize] };
        [c[0], c[1], c[2]]
    };
    let blend = style["blend"] == "value";
    let mut out = diff.map(|_| image::RgbaImage::new(w, h));
    let r = georef.plot_rect_px;
    let (mut same, mut near, mut allowed, mut bad, mut png_clear, mut tiles_clear, mut both_clear, mut png_blend_same) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut conf: HashMap<String, u64> = HashMap::new();
    for py in r.y + 1..r.y + r.height.saturating_sub(1) {
        for px in r.x + 1..r.x + r.width.saturating_sub(1) {
            let Some((lat, lon)) = georef.pixel_to_lonlat(px as f64 + o.offset, py as f64 + o.offset) else { continue };
            let gb = georef.geographic_bounds;
            if lon < gb.0 || lon > gb.1 || lat < gb.2 || lat > gb.3 {
                continue;
            }
            let p = vec_of(lat, lon);
            let f = face_of(p);
            let (us, ut) = face_uv(f, p);
            let (u, v) = ((us + 1.0) * 0.5, (1.0 - ut) * 0.5);
            let code = fill_code(wpk, f as u8, u, v, o.level, o.bilinear && blend, blend);
            let tb = if code == 0.0 { None } else { band_of(code, b0, s, n, mask) };
            let pp = img.get_pixel(px, py);
            let pe = exact(pp);
            // The PNG's pixel: a table colour (exact), its base map (clear), or an edge blend.
            let png_drawn = pp.0[3] >= 250 && pe.is_some();
            let png_is_clear = pp.0[3] < 8;
            let k = match (tb, png_drawn, png_is_clear) {
                (None, _, true) => {
                    both_clear += 1;
                    [90, 90, 90]
                }
                (None, true, _) => {
                    tiles_clear += 1;
                    [255, 0, 255]
                }
                (Some(_), _, true) => {
                    png_clear += 1;
                    [0, 120, 255]
                }
                (None, false, false) => {
                    both_clear += 1;
                    [90, 90, 90]
                }
                (Some(b), _, _) => {
                    let bc = colour_of_band(b);
                    if pp.0[3] >= 250 && [pp.0[0], pp.0[1], pp.0[2]] == bc {
                        same += 1;
                        if pe.is_none() {
                            png_blend_same += 1;
                        }
                        [0, 170, 0]
                    } else {
                        // The 3 x 3: does the PNG show the tiles' colour next door; which bands does it hold?
                        let (mut hit, mut lo, mut hi) = (false, i64::MAX, i64::MIN);
                        for dy in -1i64..=1 {
                            for dx in -1i64..=1 {
                                let q = img.get_pixel((px as i64 + dx) as u32, (py as i64 + dy) as u32);
                                if q.0[3] >= 250 && [q.0[0], q.0[1], q.0[2]] == bc {
                                    hit = true;
                                }
                                if let Some(bs) = exact(q) {
                                    for &x in bs {
                                        lo = lo.min(x);
                                        hi = hi.max(x);
                                    }
                                }
                            }
                        }
                        if hit {
                            near += 1;
                            [200, 200, 0]
                        } else if pe.is_none() || (b > lo && b < hi) {
                            allowed += 1;
                            [255, 140, 0]
                        } else {
                            bad += 1;
                            let pb = pe.map(|v| v[0]).unwrap_or(-9);
                            *conf.entry(format!("{pb}->{b}")).or_default() += 1;
                            [255, 0, 0]
                        }
                    }
                }
            };
            if let Some(img2) = out.as_mut() {
                img2.put_pixel(px, py, image::Rgba([k[0], k[1], k[2], 255]));
            }
        }
    }
    if let (Some(img2), Some(path)) = (out, diff) {
        img2.save(path).ok();
    }
    let both = same + near + allowed + bad;
    let mut top: Vec<_> = conf.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    top.truncate(8);
    json!({
        "level": o.level, "read": if o.bilinear && blend { "bilinear" } else { "nearest" }, "offset": o.offset,
        "compared": both, "same": same as f64 / both.max(1) as f64, "within3x3": (same + near) as f64 / both.max(1) as f64,
        "spec": (same + near + allowed) as f64 / both.max(1) as f64, "notAllowed": bad,
        "pngClearTilesDrawn": png_clear, "tilesClearPngDrawn": tiles_clear, "bothClear": both_clear, "pngBlendSame": png_blend_same,
        "topNotAllowed": top,
    })
}
