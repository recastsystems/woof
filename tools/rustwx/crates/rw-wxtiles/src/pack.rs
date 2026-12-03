//! Join the part files of every grid of a plane-hour into one `.wpk`, and write the run's manifest.
//!
//! `.wpk`: `WPK1`, a u32 header length, the header (JSON: every tile as level, face, x, y, offset, length, the
//! offsets counted from the end of the header), then the tiles: the whole-Earth level 0 first, so one request
//! for the first `bgEnd` bytes carries the header and the background, then the deeper levels in (level, face,
//! row, column) order for HTTP range requests.
//!
//! **Nests are blended here** (SPEC 2.3): a grid given after another writes deeper levels than it, and inside its
//! outer `BLEND_ROWS` rows its values are mixed in value space with the coarser grid's beneath (the finest tile
//! already packed at a level above the nest's first), linearly with the distance in rows, so a nest's edge shows
//! as sharper weather and not as a step (check 2, defects 5 and 6: hard seams at the edges of the windows).
//! Categories take the nest from the middle of that band inward. The browser keeps one path.
//!
//! **Two grids in one tile.** Where two grids wrote the same tile (two windows of one level that meet inside it: a
//! box cut in pieces, a box that crosses 180 degrees cut there, two nests side by side), the later grid's texels are
//! laid over the earlier grid's: a texel the later grid holds nothing at (code 0) keeps what the earlier one wrote.
//!
//! **Marks** (contour labels and highs and lows, `marks.rs`) of every grid of a plane-hour go into one
//! `marks/<plane>/<hour>.json` (and `.json.gz`), one entry per grid with the levels it draws and its footprint.
//!
//! **Windows of one globe** (`Readers`, the store's reader rule: a place is read from the last view whose `inside`
//! box holds it). The views a globe is cut into overlap by a few points of margin, and in their margins they hold
//! values made with one-sided stencils (sea-level pressure up to 6 hPa off, 500 hPa vorticity up to 21e-5 s-1 off
//! on the 20 km globe). Given the views' boxes, a texel two of them wrote takes the code of the view that reads that
//! place, never the later one's margin; and the views' highs and lows also go out as one whole-Earth entry, each
//! from the view that reads its place, so a globe shows the highs and lows of every view, not of the first only.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::codec::{Delta, decode_tile, encode_tile};
use crate::coding::{Coder, VOID_BAND, VOID_LINEAR, wind_of, wind_step};
use crate::cube::{TILE, TILE_TEXELS, TileId};

/// The nest's boundary zone: WRF relaxes a nest toward its parent over its outer five rows.
pub const BLEND_ROWS: u8 = 5;

pub fn deflate_bytes(b: &[u8]) -> Vec<u8> {
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    z.write_all(b).expect("deflate into memory");
    z.finish().expect("deflate into memory")
}
pub fn inflate_bytes(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(b).read_to_end(&mut out).expect("inflate");
    out
}

pub struct Part {
    pub id: TileId,
    pub blob: Vec<u8>,
    /// Rows inside the grid's edge, capped at `BLEND_ROWS`, deflated: only for tiles that reach that close.
    pub edge: Option<Vec<u8>>,
}

fn read_id(b: &[u8], o: usize) -> TileId {
    TileId { level: b[o], face: b[o + 1], x: u16::from_le_bytes([b[o + 2], b[o + 3]]), y: u16::from_le_bytes([b[o + 4], b[o + 5]]) }
}

pub fn read_part(path: &Path) -> std::io::Result<Vec<Part>> {
    let b = fs::read(path)?;
    let n = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    let mut o = 4;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = read_id(&b, o);
        let len = u32::from_le_bytes(b[o + 6..o + 10].try_into().unwrap()) as usize;
        o += 10;
        out.push(Part { id, blob: b[o..o + len].to_vec(), edge: None });
        o += len;
    }
    if b.len() >= o + 8 && &b[o..o + 4] == b"EDG1" {
        let m = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()) as usize;
        o += 8;
        let mut at: HashMap<TileId, usize> = out.iter().enumerate().map(|(k, p)| (p.id, k)).collect();
        for _ in 0..m {
            let id = read_id(&b, o);
            let len = u32::from_le_bytes(b[o + 6..o + 10].try_into().unwrap()) as usize;
            o += 10;
            if let Some(k) = at.remove(&id) {
                out[k].edge = Some(b[o..o + len].to_vec());
            }
            o += len;
        }
    }
    Ok(out)
}

/// How a plane's codes read as values, for blending: from the style the sink wrote beside it.
pub struct Blender {
    coder: Coder,
    delta: Delta,
    void: u16,
    stepped: bool,
}

impl Blender {
    pub fn from_style(style: &Value) -> Option<Blender> {
        let coding = &style["coding"];
        let (coder, delta, void) = match coding["type"].as_str()? {
            "band" => (Coder::band_masked(&serde_json::from_value::<Vec<f64>>(style["edges"].clone()).ok()?, style["maskBelow"].as_f64()), Delta::Word, VOID_BAND),
            "linear" => (Coder::Linear { lo: coding["lo"].as_f64()?, hi: coding["hi"].as_f64()? }, Delta::Word, VOID_LINEAR),
            "wind" => (Coder::Wind, Delta::Bytes, 0),
            _ => return None,
        };
        let stepped = style["categories"].as_bool().unwrap_or(false);
        Some(Blender { coder, delta, void, stepped })
    }

    /// `fine` mixed toward what the coarser grids hold there, with the nest's weight `w` (0 at its edge, 1 at the
    /// zone's inner side).
    fn mix_under(&self, fine: u16, under: Coarse, w: f64) -> u16 {
        if fine == 0 || fine == self.void {
            return fine;
        }
        match under {
            Coarse::Code(c) => self.mix(fine, c, w),
            Coarse::Value(b) => {
                let a = self.coder.decode(fine);
                if !a.is_finite() {
                    return fine;
                }
                let c = self.coder.encode((b + (a - b) * w) as f32);
                if c == 0 { fine } else { c }
            }
            // Wind in knots (its codes lie on a curve), coded again.
            Coarse::Wind(u, v) => {
                let m = |a: u16, b: f64| (wind_step(wind_of(a as f64 - 128.0) * w + b * (1.0 - w)) + 128).clamp(1, 255) as u16;
                (m(fine >> 8, u) << 8) | m(fine & 255, v)
            }
        }
    }

    /// `fine` mixed toward `coarse` with the nest's weight `w` (0 at its edge, 1 at the zone's inner side).
    fn mix(&self, fine: u16, coarse: u16, w: f64) -> u16 {
        if fine == 0 || coarse == 0 || fine == self.void || coarse == self.void {
            return fine;
        }
        if self.stepped {
            return if w >= 0.5 { fine } else { coarse };
        }
        if let Coder::Wind = self.coder {
            let m = |a: u16, b: u16| (wind_step(wind_of(a as f64 - 128.0) * w + wind_of(b as f64 - 128.0) * (1.0 - w)) + 128).clamp(1, 255) as u16;
            return (m(fine >> 8, coarse >> 8) << 8) | m(fine & 255, coarse & 255);
        }
        let (a, b) = (self.coder.decode(fine), self.coder.decode(coarse));
        if !(a.is_finite() && b.is_finite()) {
            return fine;
        }
        let c = self.coder.encode((b + (a - b) * w) as f32);
        if c == 0 { fine } else { c }
    }
}

/// What the coarser grids hold under a texel: their value read bilinearly between their texels (a nearest read put
/// the coarse grid's texels, 39 km blocks of the whole-Earth level, into a nest's edge zone as strips), or the
/// nearest code for categories and where a neighbour holds no value.
enum Coarse {
    Code(u16),
    Value(f64),
    Wind(f64, f64),
}

/// Codes of a packed tile, decoded once.
struct Decoded<'a> {
    tiles: &'a BTreeMap<TileId, Vec<u8>>,
    cache: HashMap<TileId, Option<Vec<u16>>>,
    delta: Delta,
}

impl Decoded<'_> {
    fn get(&mut self, id: TileId) -> Option<&Vec<u16>> {
        let tiles = self.tiles;
        let delta = self.delta;
        self.cache.entry(id).or_insert_with(|| tiles.get(&id).map(|b| decode_tile(b, delta))).as_ref()
    }

    /// The code at texel (x, y) of a level of one face, 0 where nothing is packed.
    fn code_at(&mut self, face: u8, level: u8, x: isize, y: isize) -> u16 {
        let n = (TILE << level) as isize;
        let (x, y) = (x.clamp(0, n - 1) as usize, y.clamp(0, n - 1) as usize);
        let id = TileId { level, face, x: (x / TILE) as u16, y: (y / TILE) as u16 };
        self.get(id).map_or(0, |c| c[(y % TILE) * TILE + x % TILE])
    }

    /// What the coarser grids hold under texel (gx, gy) of `level`, from the finest packed level below `below`.
    fn under(&mut self, bl: &Blender, face: u8, level: u8, gx: usize, gy: usize, below: u8) -> Option<Coarse> {
        for lc in (0..below).rev() {
            let scale = (1u64 << (level - lc)) as f64;
            let (fx, fy) = ((gx as f64 + 0.5) / scale - 0.5, (gy as f64 + 0.5) / scale - 0.5);
            let near = self.code_at(face, lc, (fx + 0.5).floor() as isize, (fy + 0.5).floor() as isize);
            if near == 0 {
                continue;
            }
            if bl.stepped || near == bl.void {
                return Some(Coarse::Code(near));
            }
            let (x0, y0) = (fx.floor() as isize, fy.floor() as isize);
            let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
            let cs = [self.code_at(face, lc, x0, y0), self.code_at(face, lc, x0 + 1, y0), self.code_at(face, lc, x0, y0 + 1), self.code_at(face, lc, x0 + 1, y0 + 1)];
            if cs.iter().any(|&c| c == 0 || c == bl.void) {
                return Some(Coarse::Code(near));
            }
            let bil = |a: f64, b: f64, c: f64, d: f64| (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty;
            if let Coder::Wind = bl.coder {
                let u = cs.map(|c| wind_of((c >> 8) as f64 - 128.0));
                let v = cs.map(|c| wind_of((c & 255) as f64 - 128.0));
                return Some(Coarse::Wind(bil(u[0], u[1], u[2], u[3]), bil(v[0], v[1], v[2], v[3])));
            }
            let vs = cs.map(|c| bl.coder.decode(c));
            if vs.iter().any(|v| !v.is_finite()) {
                return Some(Coarse::Code(near));
            }
            return Some(Coarse::Value(bil(vs[0], vs[1], vs[2], vs[3])));
        }
        None
    }
}

/// The store's reader rule for the views a globe (or a box) is cut into: a place is read from the last view, in the
/// order given, whose `inside` box (west, east, south and north, degrees) holds it. Read from
/// `{"views": [{"name": ..., "inside": [w, e, s, n]}, ...]}` (`rw_wxtiles pack --inside FILE`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Readers {
    pub views: Vec<(String, [f64; 4])>,
}

impl Readers {
    pub fn from_json(v: &Value) -> Option<Readers> {
        let views: Vec<(String, [f64; 4])> = v["views"]
            .as_array()?
            .iter()
            .filter_map(|row| {
                let b = row["inside"].as_array()?;
                let f = |k: usize| b.get(k).and_then(Value::as_f64);
                Some((row["name"].as_str()?.to_string(), [f(0)?, f(1)?, f(2)?, f(3)?]))
            })
            .collect();
        (views.len() >= 2).then_some(Readers { views })
    }

    fn holds(b: &[f64; 4], lat: f64, lon: f64) -> bool {
        let [w, e, s, n] = *b;
        if lat < s || lat > n {
            return false;
        }
        if e - w >= 360.0 {
            return true;
        }
        // The longitude taken into [w, w + 360).
        let x = w + (lon - w).rem_euclid(360.0);
        x <= e
    }

    /// The index of the view that reads (lat, lon); `None` where no box holds it.
    pub fn reader(&self, lat: f64, lon: f64) -> Option<usize> {
        self.views.iter().rposition(|(_, b)| Readers::holds(b, lat, lon))
    }

    fn index_of(&self, name: &str) -> Option<usize> {
        self.views.iter().position(|(n, _)| n == name)
    }

    /// Whether the boxes hold the whole Earth (every whole-degree cell's centre is read by some view).
    pub fn whole_earth(&self) -> bool {
        (0..180).all(|j| (0..360).all(|i| self.reader(-89.5 + j as f64, -179.5 + i as f64).is_some()))
    }
}

/// A later grid's tile laid over the tile already packed at the same address by the reader rule: where both hold a
/// code, the texel keeps the earlier grids' code when its place is read from one of them (`readers` is
/// `order_of_reader`: each reader's position in the packing order), else takes the later grid's; where one of them
/// holds nothing it is as [`lay_over`].
fn lay_over_read(earlier: &[u8], later: &[u8], delta: Delta, id: TileId, later_at: usize, readers: &Readers, order_of_reader: &[Option<usize>]) -> Vec<u8> {
    use crate::cube::{lat_lon_of, texel_centre};
    let under = decode_tile(earlier, delta);
    let mut codes = decode_tile(later, delta);
    let mut kept = false;
    for (k, (c, &u)) in codes.iter_mut().zip(&under).enumerate() {
        if u == 0 {
            continue;
        }
        let keep = *c == 0 || {
            let (gx, gy) = (id.x as usize * TILE + k % TILE, id.y as usize * TILE + k / TILE);
            let (lat, lon) = lat_lon_of(texel_centre(id.face as usize, gx, gy, id.level));
            readers.reader(lat, lon).and_then(|r| order_of_reader[r]).is_some_and(|at| at < later_at)
        };
        if keep && *c != u {
            *c = u;
            kept = true;
        }
    }
    if kept { encode_tile(&codes, delta, 6) } else { later.to_vec() }
}

/// The highs and lows of the windows of one globe as one whole-Earth window (`domain` "whole-earth", no labels: the
/// labels stay each window's): each high or low from the window that reads its place, highs strongest first and
/// lows deepest first, as `marks::marks_for` orders them. A globe page shows one window's highs and lows for the
/// whole screen, the finest that holds the screen: with no window holding the whole Earth it fell back to the first
/// window, and every view of the northern hemisphere showed no H or L (look check, 27 Nov 2026). `None` unless every
/// window is a view of `readers` and all draw the same levels.
fn whole_earth_window(windows: &[Value], readers: &Readers) -> Option<Value> {
    if windows.len() < 2 || !readers.whole_earth() {
        return None;
    }
    let levels = windows[0]["levels"].clone();
    let mut at: Vec<usize> = Vec::with_capacity(windows.len());
    for w in windows {
        if w["levels"] != levels {
            return None;
        }
        at.push(readers.index_of(w["domain"].as_str()?)?);
    }
    let pick = |path: &[&str], highs: bool| -> Vec<Value> {
        let mut out: Vec<Value> = Vec::new();
        for (w, &me) in windows.iter().zip(&at) {
            let mut node = w;
            for p in path {
                node = &node[*p];
            }
            for m in node.as_array().into_iter().flatten() {
                let (Some(lat), Some(lon)) = (m[0].as_f64(), m[1].as_f64()) else { continue };
                if readers.reader(lat, lon).is_none_or(|r| r == me) {
                    out.push(m.clone());
                }
            }
        }
        let score = |m: &Value| m[3].as_f64().unwrap_or(0.0);
        if highs {
            out.sort_by(|a, b| score(b).total_cmp(&score(a)));
        } else {
            out.sort_by(|a, b| score(a).total_cmp(&score(b)));
        }
        out.truncate(400);
        out
    };
    Some(json!({
        "domain": "whole-earth",
        "levels": levels,
        "box": [-90.0, 90.0, -180.0, 180.0],
        "levelText": windows[0]["levelText"].clone(),
        "labels": [],
        "highs": pick(&["highs"], true),
        "lows": pick(&["lows"], false),
        "picks": {"highs": pick(&["picks", "highs"], true), "lows": pick(&["picks", "lows"], false)},
    }))
}

/// A later grid's tile laid over the tile already packed at the same address: each texel the later grid holds a
/// code at takes it; a texel it holds nothing at (0: off its grid) keeps the earlier grid's. Both are whole tiles'
/// blobs; the result is one.
///
/// THE BREAKAGE THIS PREVENTS: the later grid's tile replaced the earlier one whole. Two windows of one level that
/// meet inside a tile (the 37 km tier's box, cut in three pieces of 120 degrees of longitude) left the earlier
/// window's part of that tile empty: at level 2, where a tile is 22.5 degrees wide, a blank band from 180 to 158.4 W
/// down the whole Pacific and another from 45 W to 38.4 W, on every product (24 Nov 2026, the 18Z cycle's first
/// whole-Earth cell tiling, withdrawn for it).
pub fn lay_over(earlier: &[u8], later: &[u8], delta: Delta) -> Vec<u8> {
    let under = decode_tile(earlier, delta);
    let mut codes = decode_tile(later, delta);
    let mut kept = false;
    for (c, &u) in codes.iter_mut().zip(&under) {
        if *c == 0 && u != 0 {
            *c = u;
            kept = true;
        }
    }
    if kept { encode_tile(&codes, delta, 6) } else { later.to_vec() }
}

/// Pack one plane-hour. Grids are given coarsest first: where two grids wrote the same tile, the later one's
/// texels are laid over the earlier one's (`lay_over`), and each grid after the first is blended into what is
/// beneath it over its outer rows. Returns (bgEnd, total, levels, whether marks were written).
pub fn pack_hour(dir: &Path, order: &[String], out: &Path, blend: Option<&Blender>) -> std::io::Result<(usize, usize, BTreeSet<u8>, bool)> {
    pack_hour_read(dir, order, out, blend, None)
}

/// [`pack_hour`] with the views' reader rule (`Readers`): a texel two views wrote takes the code of the view that
/// reads its place, and the views' highs and lows go out as one whole-Earth window too.
pub fn pack_hour_read(dir: &Path, order: &[String], out: &Path, blend: Option<&Blender>, readers: Option<&Readers>) -> std::io::Result<(usize, usize, BTreeSet<u8>, bool)> {
    let mut tiles: BTreeMap<TileId, Vec<u8>> = BTreeMap::new();
    let mut windows: Vec<Value> = Vec::new();
    // Each reader's position in the packing order.
    let order_of_reader: Vec<Option<usize>> = readers.map_or_else(Vec::new, |r| r.views.iter().map(|(name, _)| order.iter().position(|o| o == name)).collect());
    for (di, dom) in order.iter().enumerate() {
        if let Ok(b) = fs::read(dir.join(format!("{dom}.marks.json"))) {
            if let Ok(v) = serde_json::from_slice::<Value>(&b) {
                windows.push(v);
            }
        }
        let p = dir.join(format!("{dom}.part"));
        let Ok(parts) = read_part(&p) else { continue };
        let first = parts.iter().map(|p| p.id.level).min().unwrap_or(0);
        let mut blended: Vec<(TileId, Vec<u8>)> = Vec::new();
        if let (Some(bl), true) = (blend, di > 0 && first > 0) {
            let mut dec = Decoded { tiles: &tiles, cache: HashMap::new(), delta: bl.delta };
            for part in parts.iter().filter(|p| p.edge.is_some()) {
                let edge = inflate_bytes(part.edge.as_ref().unwrap());
                if edge.len() != TILE_TEXELS {
                    continue;
                }
                let mut codes = decode_tile(&part.blob, bl.delta);
                let mut changed = false;
                for k in 0..TILE_TEXELS {
                    let e = edge[k];
                    if e >= BLEND_ROWS || codes[k] == 0 {
                        continue;
                    }
                    let (gx, gy) = (part.id.x as usize * TILE + k % TILE, part.id.y as usize * TILE + k / TILE);
                    let Some(under) = dec.under(bl, part.id.face, part.id.level, gx, gy, first) else { continue };
                    let w = (e as f64 + 0.5) / BLEND_ROWS as f64;
                    let c = bl.mix_under(codes[k], under, w);
                    if c != codes[k] {
                        codes[k] = c;
                        changed = true;
                    }
                }
                if changed {
                    blended.push((part.id, encode_tile(&codes, bl.delta, 6)));
                }
            }
        }
        let mut redone: HashMap<TileId, Vec<u8>> = blended.into_iter().collect();
        for part in parts {
            let blob = redone.remove(&part.id).unwrap_or(part.blob);
            let blob = match (tiles.get(&part.id), blend) {
                (Some(earlier), Some(bl)) => match readers {
                    Some(r) if r.index_of(dom).is_some() => lay_over_read(earlier, &blob, bl.delta, part.id, di, r, &order_of_reader),
                    _ => lay_over(earlier, &blob, bl.delta),
                },
                (Some(_), None) => {
                    // No style beside the plane says how its tiles are coded, so they cannot be read to be joined:
                    // said, never quietly (the later grid's tile is kept whole, as before).
                    eprintln!("WXTILES_PACK\t{}\ttile L{} f{} {} {} written by two grids and the plane has no style: the earlier grid's part of it is lost", dir.display(), part.id.level, part.id.face, part.id.x, part.id.y);
                    blob
                }
                (None, _) => blob,
            };
            tiles.insert(part.id, blob);
        }
    }
    let mut rows = Vec::new();
    let mut off = 0usize;
    let mut bg = 0usize;
    let mut levels = BTreeSet::new();
    for (id, blob) in &tiles {
        rows.push(json!([id.level, id.face, id.x, id.y, off, blob.len()]));
        off += blob.len();
        if id.level == 0 {
            bg = off;
        }
        levels.insert(id.level);
    }
    let header = serde_json::to_vec(&json!({"v": 1, "tiles": rows})).unwrap();
    let mut f = Vec::with_capacity(8 + header.len() + off);
    f.extend_from_slice(b"WPK1");
    f.extend_from_slice(&(header.len() as u32).to_le_bytes());
    f.extend_from_slice(&header);
    for blob in tiles.values() {
        f.extend_from_slice(blob);
    }
    if let Some(d) = out.parent() {
        fs::create_dir_all(d)?;
    }
    fs::write(out, &f)?;
    if let Some(whole) = readers.and_then(|r| whole_earth_window(&windows, r)) {
        windows.push(whole);
    }
    let marked = !windows.is_empty();
    if marked {
        // Beside the planes: <root>/marks/<plane>/<hour>.json, from <root>/planes/<plane>/<hour>.wpk.
        let plane_dir = out.parent().unwrap();
        let root = plane_dir.parent().and_then(|p| p.parent()).unwrap();
        let plane = plane_dir.file_name().unwrap();
        let stem = out.file_stem().unwrap().to_string_lossy().to_string();
        let md = root.join("marks").join(plane);
        fs::create_dir_all(&md)?;
        let body = serde_json::to_vec(&json!({"v": 1, "windows": windows})).unwrap();
        fs::write(md.join(format!("{stem}.json.gz")), {
            let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(9));
            z.write_all(&body)?;
            z.finish()?
        })?;
        fs::write(md.join(format!("{stem}.json")), body)?;
    }
    Ok((8 + header.len() + bg, f.len(), levels, marked))
}

/// What one `pack_all` did: plane-hours packed, and those whose files are hard links to an identical plane-hour's.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PackStats {
    pub plane_hours: usize,
    pub packed: usize,
    pub linked: usize,
    /// Linked plane-hours whose link could not be made (another file system): written as a copy, same bytes.
    pub copied: usize,
}

/// The part of a plane's style its packed bytes depend on (`Blender::from_style` reads only these).
fn coding_key(style: &Value) -> String {
    json!([style["coding"], style["edges"], style["maskBelow"], style["categories"]]).to_string()
}

/// The files a plane-hour's packed bytes are made from, in the order `pack_hour` reads them.
fn input_files(dir: &Path, order: &[String]) -> Vec<std::path::PathBuf> {
    order.iter().flat_map(|dom| [dir.join(format!("{dom}.marks.json")), dir.join(format!("{dom}.part"))]).collect()
}

/// A 128-bit keyed hash of a plane-hour's inputs (each file's presence, length and bytes, and the coding). Only a
/// candidate: two plane-hours with the same key are packed once only after their files compare equal byte for byte.
fn inputs_key(files: &[std::path::PathBuf], coding: &str, keys: &(std::collections::hash_map::RandomState, std::collections::hash_map::RandomState)) -> std::io::Result<(u64, u64)> {
    use std::hash::{BuildHasher, Hasher};
    let (mut a, mut b) = (keys.0.build_hasher(), keys.1.build_hasher());
    for h in [&mut a, &mut b] {
        h.write(coding.as_bytes());
        h.write_u8(0xff);
    }
    for f in files {
        match fs::read(f) {
            Ok(bytes) => {
                for h in [&mut a, &mut b] {
                    h.write_u8(1);
                    h.write_u64(bytes.len() as u64);
                    h.write(&bytes);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                a.write_u8(0);
                b.write_u8(0);
            }
            Err(e) => return Err(e),
        }
    }
    Ok((a.finish(), b.finish()))
}

/// Whether two plane-hours' inputs are the same, file by file, byte for byte.
fn same_inputs(x: &[std::path::PathBuf], y: &[std::path::PathBuf]) -> std::io::Result<bool> {
    for (p, q) in x.iter().zip(y) {
        match (fs::read(p), fs::read(q)) {
            (Ok(a), Ok(b)) if a == b => {}
            (Err(a), Err(b)) if a.kind() == std::io::ErrorKind::NotFound && b.kind() == std::io::ErrorKind::NotFound => {}
            (Err(e), _) | (_, Err(e)) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => return Ok(false),
        }
    }
    Ok(x.len() == y.len())
}

/// `to` made a hard link to `from` (an existing `to` replaced), or, where no link can be made, a copy. Returns
/// whether it is a link.
fn link_or_copy(from: &Path, to: &Path) -> std::io::Result<bool> {
    if let Some(d) = to.parent() {
        fs::create_dir_all(d)?;
    }
    let tmp = to.with_extension(format!("link{}", std::process::id()));
    fs::remove_file(&tmp).ok();
    let linked = match fs::hard_link(from, &tmp) {
        Ok(()) => true,
        Err(_) => {
            fs::copy(from, &tmp)?;
            false
        }
    };
    fs::rename(&tmp, to)?;
    Ok(linked)
}

/// Pack every plane-hour under `root/parts` and write `root/manifest.json`.
///
/// Every grid named in `order` must have written its part of every plane-hour, except one named with a trailing
/// `?` (a grid only some planes have). A plane-hour without one is not packed and nothing is written: the run is
/// refused with the list. (Check 3, defect 2: six hours whose whole-Earth part never came home from a helper node
/// were packed from their core window alone and served; the page showed a bare globe at those hours, and thirty
/// hours had no Pacific window.)
pub fn pack_all(root: &Path, order: &[String], run: Value) -> std::io::Result<Value> {
    pack_all_counted(root, order, run).map(|(m, _)| m)
}

/// `pack_all`, with what it did.
///
/// Every plane-hour is packed on its own core (they are independent): one hour of a store's tiles is one hour of
/// many planes, and packing the planes one after another left a 10-view hour's pack on one core for 44 s, longer
/// than all ten views' draws together (profile, 27 Nov 2026).
///
/// Plane-hours made from the same files (the same parts and marks of every grid, coded the same way) pack to the
/// same bytes: such a plane-hour is packed once, and the others' `.wpk` (and marks) are hard links to it. The 850 hPa
/// winds of seven products, the 10 m winds of seven, a level's height contours four or five times: 68 of 191 plane
/// files of a 60 km hour were copies, 37 % of its bytes. Every file keeps its name and its bytes; a reader sees no
/// change. Equal inputs are proven byte for byte before a link is made, never assumed from the hash alone.
pub fn pack_all_counted(root: &Path, order: &[String], run: Value) -> std::io::Result<(Value, PackStats)> {
    pack_all_read(root, order, run, None)
}

/// [`pack_all_counted`] with the views' reader rule ([`pack_hour_read`]).
pub fn pack_all_read(root: &Path, order: &[String], run: Value, readers: Option<&Readers>) -> std::io::Result<(Value, PackStats)> {
    let required: Vec<String> = order.iter().filter(|g| !g.ends_with('?')).cloned().collect();
    let order: Vec<String> = order.iter().map(|g| g.trim_end_matches('?').to_string()).collect();
    let order = &order[..];
    let mut planes: Vec<String> = fs::read_dir(root.join("parts"))?.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string()).collect();
    planes.sort();
    let mut missing = Vec::new();
    for plane in &planes {
        for e in fs::read_dir(root.join("parts").join(plane))?.filter_map(|e| e.ok()) {
            let h = e.file_name().to_string_lossy().to_string();
            for g in &required {
                if !e.path().join(format!("{g}.part")).exists() {
                    missing.push(format!("{plane}/{h}/{g}"));
                }
            }
        }
    }
    if !missing.is_empty() {
        missing.sort();
        return Err(std::io::Error::other(format!("{} plane-hours lack a grid's part (first: {}); nothing packed", missing.len(), missing.iter().take(12).cloned().collect::<Vec<_>>().join(", "))));
    }
    let mut hours_all = BTreeSet::new();
    let mut plane_rows = serde_json::Map::new();
    let mut total_bytes = 0usize;
    // Every plane's style and hours, then every plane-hour as one job.
    let mut styles: Vec<Value> = Vec::with_capacity(planes.len());
    let mut jobs: Vec<(usize, u32)> = Vec::new();
    for (pi, plane) in planes.iter().enumerate() {
        let style: Value = fs::read(root.join("style").join(format!("{plane}.json"))).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
        styles.push(style);
        let mut hours: Vec<u32> = fs::read_dir(root.join("parts").join(plane))?.filter_map(|e| e.ok()).filter_map(|e| e.file_name().to_string_lossy().parse().ok()).collect();
        hours.sort();
        jobs.extend(hours.into_iter().map(|h| (pi, h)));
    }
    let blenders: Vec<Option<Blender>> = styles.iter().map(Blender::from_style).collect();
    let codings: Vec<String> = styles.iter().map(coding_key).collect();
    let dir_of = |&(pi, h): &(usize, u32)| root.join("parts").join(&planes[pi]).join(format!("{h:03}"));
    let out_of = |&(pi, h): &(usize, u32)| root.join("planes").join(&planes[pi]).join(format!("{h:03}.wpk"));
    let inputs: Vec<Vec<std::path::PathBuf>> = jobs.iter().map(|j| input_files(&dir_of(j), order)).collect();
    // Plane-hours with equal inputs: the first of each is packed; the rest link to it once proven equal.
    let keys = (std::collections::hash_map::RandomState::new(), std::collections::hash_map::RandomState::new());
    let hashed: Vec<(u64, u64)> = (0..jobs.len()).into_par_iter().map(|k| inputs_key(&inputs[k], &codings[jobs[k].0], &keys)).collect::<std::io::Result<_>>()?;
    let mut first_of: HashMap<(u32, (u64, u64)), usize> = HashMap::new();
    let mut candidate: Vec<Option<usize>> = vec![None; jobs.len()];
    for k in 0..jobs.len() {
        // Only plane-hours of one hour are joined: a link never crosses hours.
        match first_of.get(&(jobs[k].1, hashed[k])) {
            Some(&r) => candidate[k] = Some(r),
            None => {
                first_of.insert((jobs[k].1, hashed[k]), k);
            }
        }
    }
    let proven: Vec<Option<usize>> = (0..jobs.len())
        .into_par_iter()
        .map(|k| match candidate[k] {
            Some(r) if codings[jobs[k].0] == codings[jobs[r].0] => same_inputs(&inputs[k], &inputs[r]).map(|same| same.then_some(r)),
            _ => Ok(None),
        })
        .collect::<std::io::Result<_>>()?;
    let packed: Vec<Option<(usize, usize, BTreeSet<u8>, bool)>> = (0..jobs.len())
        .into_par_iter()
        .map(|k| {
            if proven[k].is_some() {
                return Ok(None);
            }
            pack_hour_read(&dir_of(&jobs[k]), order, &out_of(&jobs[k]), blenders[jobs[k].0].as_ref(), readers).map(Some)
        })
        .collect::<std::io::Result<_>>()?;
    let mut stats = PackStats { plane_hours: jobs.len(), ..PackStats::default() };
    let linked: Vec<bool> = (0..jobs.len())
        .into_par_iter()
        .map(|k| -> std::io::Result<bool> {
            let Some(r) = proven[k] else { return Ok(true) };
            let mut all = link_or_copy(&out_of(&jobs[r]), &out_of(&jobs[k]))?;
            if packed[r].as_ref().is_some_and(|p| p.3) {
                let marks = |&(pi, h): &(usize, u32)| root.join("marks").join(&planes[pi]).join(format!("{h:03}"));
                for ext in ["json.gz", "json"] {
                    all &= link_or_copy(&marks(&jobs[r]).with_extension(ext), &marks(&jobs[k]).with_extension(ext))?;
                }
            }
            Ok(all)
        })
        .collect::<std::io::Result<_>>()?;
    for k in 0..jobs.len() {
        match proven[k] {
            None => stats.packed += 1,
            Some(_) if linked[k] => stats.linked += 1,
            Some(_) => stats.copied += 1,
        }
    }
    for (pi, plane) in planes.iter().enumerate() {
        let style = &styles[pi];
        let done: Vec<(u32, usize, usize, BTreeSet<u8>, bool)> = (0..jobs.len())
            .filter(|&k| jobs[k].0 == pi)
            .map(|k| {
                let (bg, total, lv, marked) = packed[proven[k].unwrap_or(k)].clone().expect("a packed plane-hour");
                (jobs[k].1, bg, total, lv, marked)
            })
            .collect();
        let mut levels = BTreeSet::new();
        let mut bg_end = serde_json::Map::new();
        let mut sizes = serde_json::Map::new();
        let mut marks = false;
        for (h, bg, total, lv, marked) in &done {
            hours_all.insert(*h);
            levels.extend(lv.iter().copied());
            bg_end.insert(h.to_string(), json!(bg));
            sizes.insert(h.to_string(), json!(total));
            total_bytes += total;
            marks |= *marked;
        }
        plane_rows.insert(plane.clone(), json!({
            "kind": style["kind"], "blend": style["blend"], "delta": if style["kind"] == "wind" { "bytes" } else { "word" },
            "style": format!("style/{plane}.json"), "levels": levels, "bgEnd": bg_end, "bytes": sizes, "marks": marks,
        }));
    }
    let mut products = Vec::new();
    if let Ok(rd) = fs::read_dir(root.join("products")) {
        let mut names: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        names.sort();
        for p in names {
            if let Ok(v) = serde_json::from_slice::<Value>(&fs::read(&p)?) {
                products.push(v);
            }
        }
    }
    let manifest = json!({
        "schema": "woof-wxtiles/1",
        "run": run,
        "hours": hours_all,
        "pyramid": {"scheme": "cube-equiangular", "tile": 256, "faces": "x+ x- y+ y- z+ z-; right x up = normal; see cube.rs"},
        "planes": plane_rows,
        "products": products,
        "bytes": total_bytes,
    });
    fs::write(root.join("manifest.json"), serde_json::to_vec(&manifest).unwrap())?;
    Ok((manifest, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part_bytes(parts: &[(TileId, Vec<u16>, Option<Vec<u8>>)], delta: Delta) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for (id, codes, _) in parts {
            let b = encode_tile(codes, delta, 6);
            out.extend_from_slice(&[id.level, id.face]);
            out.extend_from_slice(&id.x.to_le_bytes());
            out.extend_from_slice(&id.y.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(&b);
        }
        let edged: Vec<_> = parts.iter().filter(|p| p.2.is_some()).collect();
        out.extend_from_slice(b"EDG1");
        out.extend_from_slice(&(edged.len() as u32).to_le_bytes());
        for (id, _, e) in edged {
            let e = deflate_bytes(e.as_ref().unwrap());
            out.extend_from_slice(&[id.level, id.face]);
            out.extend_from_slice(&id.x.to_le_bytes());
            out.extend_from_slice(&id.y.to_le_bytes());
            out.extend_from_slice(&(e.len() as u32).to_le_bytes());
            out.extend_from_slice(&e);
        }
        out
    }

    /// Plane-hours made from the same parts and coding pack once: the copies are hard links to the first, byte for
    /// byte what packing them on their own gives; a plane whose parts differ in one texel, or whose coding differs,
    /// is packed on its own; hours are never joined. Fails before: every copy was packed and written again
    /// (`linked` 0; 68 of 191 plane files of a 60 km hour were such copies).
    #[test]
    fn identical_plane_hours_pack_once_and_link_and_the_rest_are_untouched() {
        let root = std::env::temp_dir().join(format!("wxpack-link-{}", std::process::id()));
        fs::remove_dir_all(&root).ok();
        let coder = Coder::Linear { lo: 0.0, hi: 100.0 };
        let p0 = TileId { level: 0, face: 4, x: 0, y: 0 };
        let n1 = TileId { level: 1, face: 4, x: 0, y: 0 };
        let edge: Vec<u8> = (0..TILE_TEXELS).map(|k| ((k % TILE) as u8).min(BLEND_ROWS)).collect();
        let parent: Vec<u16> = (0..TILE_TEXELS).map(|k| coder.encode(10.0 + (k % 97) as f32 * 0.1)).collect();
        let nest: Vec<u16> = (0..TILE_TEXELS).map(|k| coder.encode(60.0 - (k % 89) as f32 * 0.1)).collect();
        let mut other = nest.clone();
        other[12345] = coder.encode(1.0);
        let lin = json!({"kind": "contour", "coding": {"type": "linear", "lo": 0.0, "hi": 100.0}, "label": "A"});
        let lin_b = json!({"kind": "contour", "coding": {"type": "linear", "lo": 0.0, "hi": 100.0}, "label": "B: another title"});
        let lin_c = json!({"kind": "contour", "coding": {"type": "linear", "lo": -5.0, "hi": 100.0}, "label": "A"});
        // a, b: same parts, same coding (titles differ). c: same parts, another coding. d: one texel differs.
        for (plane, nest_codes, style) in [("a~c0", &nest, &lin), ("b~c0", &nest, &lin_b), ("c~c0", &nest, &lin_c), ("d~c0", &other, &lin)] {
            for h in [3u32, 4] {
                let d = root.join("parts").join(plane).join(format!("{h:03}"));
                fs::create_dir_all(&d).unwrap();
                fs::write(d.join("g.part"), part_bytes(&[(p0, parent.clone(), None)], Delta::Word)).unwrap();
                fs::write(d.join("n.part"), part_bytes(&[(n1, nest_codes.clone(), Some(edge.clone()))], Delta::Word)).unwrap();
                fs::write(d.join("g.marks.json"), b"{\"levels\":[0,1]}").unwrap();
            }
            fs::create_dir_all(root.join("style")).unwrap();
            fs::write(root.join("style").join(format!("{plane}.json")), serde_json::to_vec(style).unwrap()).unwrap();
        }
        // What each plane-hour packs to on its own (the old path), before pack_all runs.
        let alone = |plane: &str, h: u32, style: &Value| {
            let out = root.join("alone").join(plane).join(format!("{h:03}.wpk"));
            pack_hour(&root.join("parts").join(plane).join(format!("{h:03}")), &["g".into(), "n".into()], &out, Blender::from_style(style).as_ref()).unwrap();
            fs::read(&out).unwrap()
        };
        let want: Vec<(&str, u32, Vec<u8>)> = [("a~c0", &lin), ("b~c0", &lin_b), ("c~c0", &lin_c), ("d~c0", &lin)]
            .into_iter()
            .flat_map(|(p, s)| [3u32, 4].map(|h| (p, h, alone(p, h, s))))
            .collect();
        fs::remove_dir_all(root.join("alone")).ok();
        fs::remove_dir_all(root.join("marks")).ok();
        let (m, stats) = pack_all_counted(&root, &["g".into(), "n?".into()], json!({})).unwrap();
        assert_eq!(stats, PackStats { plane_hours: 8, packed: 6, linked: 2, copied: 0 }, "only b links (to a), at each hour");
        for (plane, h, bytes) in &want {
            assert_eq!(&fs::read(root.join("planes").join(plane).join(format!("{h:03}.wpk"))).unwrap(), bytes, "{plane} f{h:03}: the bytes it packs to alone");
            for ext in ["json", "json.gz"] {
                let mine = fs::read(root.join("marks").join(plane).join(format!("{h:03}.{ext}"))).unwrap();
                assert!(!mine.is_empty());
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let ino = |p: &str, h: u32| fs::metadata(root.join("planes").join(p).join(format!("{h:03}.wpk"))).unwrap().ino();
            assert_eq!(ino("a~c0", 3), ino("b~c0", 3));
            assert_eq!(ino("a~c0", 4), ino("b~c0", 4));
            assert_ne!(ino("a~c0", 3), ino("a~c0", 4), "a link never crosses hours");
            assert_ne!(ino("a~c0", 3), ino("c~c0", 3), "another coding is its own file");
            assert_ne!(ino("a~c0", 3), ino("d~c0", 3), "one texel apart is its own file");
            let mino = |p: &str| fs::metadata(root.join("marks").join(p).join("003.json.gz")).unwrap().ino();
            assert_eq!(mino("a~c0"), mino("b~c0"));
        }
        // The manifest is what it was: every plane, both hours, each hour's size.
        assert_eq!(m["planes"].as_object().unwrap().len(), 4);
        assert_eq!(m["planes"]["b~c0"]["bytes"]["3"], json!(want[2].2.len()));
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_nest_blends_into_its_parent_over_its_edge_rows() {
        let dir = std::env::temp_dir().join(format!("wxpack-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let coder = Coder::Linear { lo: 0.0, hi: 100.0 };
        // Parent at level 0 holds 20 everywhere; the nest at level 1 holds 60, with its west edge in column 0.
        let parent = vec![coder.encode(20.0); TILE_TEXELS];
        let nest = vec![coder.encode(60.0); TILE_TEXELS];
        let edge: Vec<u8> = (0..TILE_TEXELS).map(|k| ((k % TILE) as u8).min(BLEND_ROWS)).collect();
        let p0 = TileId { level: 0, face: 4, x: 0, y: 0 };
        let n1 = TileId { level: 1, face: 4, x: 0, y: 0 };
        fs::write(dir.join("a.part"), part_bytes(&[(p0, parent, None)], Delta::Word)).unwrap();
        fs::write(dir.join("b.part"), part_bytes(&[(n1, nest, Some(edge))], Delta::Word)).unwrap();
        let style = json!({"coding": {"type": "linear", "lo": 0.0, "hi": 100.0}});
        let bl = Blender::from_style(&style).unwrap();
        let out = dir.join("planes").join("x").join("000.wpk");
        pack_hour(&dir, &["a".into(), "b".into()], &out, Some(&bl)).unwrap();
        let f = fs::read(&out).unwrap();
        let hl = u32::from_le_bytes(f[4..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&f[8..8 + hl]).unwrap();
        let row = header["tiles"].as_array().unwrap().iter().find(|r| r[0] == 1).unwrap().clone();
        let (o, l) = (row[4].as_u64().unwrap() as usize, row[5].as_u64().unwrap() as usize);
        let codes = decode_tile(&f[8 + hl + o..8 + hl + o + l], Delta::Word);
        let at = |i: usize| coder.decode(codes[7 * TILE + i]);
        assert!((at(0) - 24.0).abs() < 0.1, "edge row: {}", at(0));
        assert!(at(0) < at(2) && at(2) < at(4), "{} {} {}", at(0), at(2), at(4));
        assert!((at(5) - 60.0).abs() < 0.1 && (at(100) - 60.0).abs() < 0.1);
        fs::remove_dir_all(&dir).ok();
    }

    fn packed_tile(out: &Path, id: TileId, delta: Delta) -> Vec<u16> {
        let f = fs::read(out).unwrap();
        let hl = u32::from_le_bytes(f[4..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&f[8..8 + hl]).unwrap();
        let rows: Vec<&Value> = header["tiles"].as_array().unwrap().iter().filter(|r| r[0] == id.level && r[1] == id.face && r[2] == id.x && r[3] == id.y).collect();
        assert_eq!(rows.len(), 1, "the tile is packed once");
        let (o, l) = (rows[0][4].as_u64().unwrap() as usize, rows[0][5].as_u64().unwrap() as usize);
        decode_tile(&f[8 + hl + o..8 + hl + o + l], delta)
    }

    /// Two windows of one level that meet inside one tile, as the 37 km tier's box does when it is cut at 201.6 E
    /// (level 2, face 5, the tile from 180 to 202.5 E: the dateline's own tile). Each window wrote the tile with its
    /// own side of the cut and nothing on the other. Packed, the tile must hold both sides, in either order.
    #[test]
    fn two_windows_meeting_inside_a_tile_both_stay() {
        use crate::cube::{face_of, lat_lon_of, texel_centre, vec_of};
        let dir = std::env::temp_dir().join(format!("wxpack-seam-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let coder = Coder::Linear { lo: 0.0, hi: 100.0 };
        // The tile that holds 20 N just east of 180 at level 2.
        let p = vec_of(20.0, -179.5);
        let f = face_of(p);
        assert_eq!(f, 5, "180 degrees is the middle of face 5");
        let (gx, gy) = crate::cube::texel_of(f, p, 2);
        let id = TileId { level: 2, face: f as u8, x: (gx / TILE) as u16, y: (gy / TILE) as u16 };
        // East longitude of every texel of that tile, 0..360.
        let lon_e: Vec<f64> = (0..TILE_TEXELS).map(|k| lat_lon_of(texel_centre(f, id.x as usize * TILE + k % TILE, id.y as usize * TILE + k / TILE, 2)).1.rem_euclid(360.0)).collect();
        let (lo, hi) = lon_e.iter().fold((f64::MAX, f64::MIN), |(a, b), &l| (a.min(l), b.max(l)));
        assert!(lo >= 179.99 && lo < 181.0 && hi > 201.6 && hi < 203.0, "the tile runs from 180 E to 202.5 E: {lo} {hi}");
        // West piece: 30 west of the cut, nothing east. East piece: 70 east of the cut, nothing west.
        let west: Vec<u16> = lon_e.iter().map(|&l| if l <= 201.6 { coder.encode(30.0) } else { 0 }).collect();
        let east: Vec<u16> = lon_e.iter().map(|&l| if l > 201.6 { coder.encode(70.0) } else { 0 }).collect();
        let n_west = west.iter().filter(|&&c| c != 0).count();
        assert!(n_west > 60_000 && n_west < TILE_TEXELS, "most of the tile is the west piece's: {n_west}");
        let style = json!({"coding": {"type": "linear", "lo": 0.0, "hi": 100.0}});
        let bl = Blender::from_style(&style).unwrap();
        for (order, name) in [(["w", "e"], "we"), (["e", "w"], "ew")] {
            let d = dir.join(name);
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("w.part"), part_bytes(&[(id, west.clone(), None)], Delta::Word)).unwrap();
            fs::write(d.join("e.part"), part_bytes(&[(id, east.clone(), None)], Delta::Word)).unwrap();
            let out = d.join("planes").join("x").join("000.wpk");
            pack_hour(&d, &[order[0].to_string(), order[1].to_string()], &out, Some(&bl)).unwrap();
            let codes = packed_tile(&out, id, Delta::Word);
            let (mut empty, mut wrong) = (0usize, 0usize);
            for k in 0..TILE_TEXELS {
                let want = if lon_e[k] <= 201.6 { 30.0 } else { 70.0 };
                if codes[k] == 0 {
                    empty += 1;
                } else if (coder.decode(codes[k]) - want).abs() > 0.01 {
                    wrong += 1;
                }
            }
            assert_eq!(empty, 0, "{name}: {empty} texels of the dateline's tile are empty ({n_west} were the west piece's)");
            assert_eq!(wrong, 0, "{name}: {wrong} texels hold the other piece's value");
        }
        // Where both grids hold a code, the later one's stands (a nest over its parent's level, as before).
        let both = dir.join("both");
        fs::create_dir_all(&both).unwrap();
        fs::write(both.join("a.part"), part_bytes(&[(id, vec![coder.encode(10.0); TILE_TEXELS], None)], Delta::Word)).unwrap();
        fs::write(both.join("b.part"), part_bytes(&[(id, east.clone(), None)], Delta::Word)).unwrap();
        let out = both.join("planes").join("x").join("000.wpk");
        pack_hour(&both, &["a".into(), "b".into()], &out, Some(&bl)).unwrap();
        let codes = packed_tile(&out, id, Delta::Word);
        for k in 0..TILE_TEXELS {
            let want = if lon_e[k] > 201.6 { 70.0 } else { 10.0 };
            assert!((coder.decode(codes[k]) - want).abs() < 0.01, "texel {k}");
        }
        // The wind plane (bytes, not words) joins the same way.
        let wind_w: Vec<u16> = lon_e.iter().map(|&l| if l <= 201.6 { (140 << 8) | 120 } else { 0 }).collect();
        let wind_e: Vec<u16> = lon_e.iter().map(|&l| if l > 201.6 { (100 << 8) | 150 } else { 0 }).collect();
        let joined = decode_tile(&lay_over(&encode_tile(&wind_w, Delta::Bytes, 6), &encode_tile(&wind_e, Delta::Bytes, 6), Delta::Bytes), Delta::Bytes);
        for k in 0..TILE_TEXELS {
            assert_eq!(joined[k], if lon_e[k] <= 201.6 { (140 << 8) | 120 } else { (100 << 8) | 150 });
        }
        fs::remove_dir_all(&dir).ok();
    }

    /// Two views of one globe that meet at 10 E, each written half a degree into the other's side (its margin,
    /// where its values are made with one-sided stencils). Packed with the store's reader rule, every texel holds the
    /// value of the view that reads its place, in either packing order. Fails before: the later view's margin
    /// overlaid the earlier view's inside (a 0.35 degree strip of margin values along every seam of the 20 km globe).
    #[test]
    fn the_reader_rule_gives_each_place_the_view_that_reads_it() {
        use crate::cube::{face_of, lat_lon_of, texel_centre, texel_of, vec_of};
        let dir = std::env::temp_dir().join(format!("wxpack-read-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let coder = Coder::Linear { lo: 0.0, hi: 100.0 };
        let p = vec_of(10.0, 10.0);
        let f = face_of(p);
        let (gx, gy) = texel_of(f, p, 2);
        let id = TileId { level: 2, face: f as u8, x: (gx / TILE) as u16, y: (gy / TILE) as u16 };
        let lon: Vec<f64> = (0..TILE_TEXELS).map(|k| lat_lon_of(texel_centre(f, id.x as usize * TILE + k % TILE, id.y as usize * TILE + k / TILE, 2)).1).collect();
        assert!(lon.iter().any(|&l| l < 9.4) && lon.iter().any(|&l| l > 10.6), "the tile spans the seam");
        let west: Vec<u16> = lon.iter().map(|&l| if l <= 10.5 { coder.encode(30.0) } else { 0 }).collect();
        let east: Vec<u16> = lon.iter().map(|&l| if l >= 9.5 { coder.encode(70.0) } else { 0 }).collect();
        let readers = Readers::from_json(&json!({"views": [{"name": "w", "inside": [-180.0, 10.0, -90.0, 90.0]}, {"name": "e", "inside": [10.0, 180.0, -90.0, 90.0]}]})).unwrap();
        let style = json!({"coding": {"type": "linear", "lo": 0.0, "hi": 100.0}});
        let bl = Blender::from_style(&style).unwrap();
        for order in [["w", "e"], ["e", "w"]] {
            let d = dir.join(order.join(""));
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("w.part"), part_bytes(&[(id, west.clone(), None)], Delta::Word)).unwrap();
            fs::write(d.join("e.part"), part_bytes(&[(id, east.clone(), None)], Delta::Word)).unwrap();
            let out = d.join("planes").join("x").join("000.wpk");
            let order: Vec<String> = order.iter().map(|s| s.to_string()).collect();
            pack_hour_read(&d, &order, &out, Some(&bl), Some(&readers)).unwrap();
            let codes = packed_tile(&out, id, Delta::Word);
            let wrong = (0..TILE_TEXELS).filter(|&k| (coder.decode(codes[k]) - if lon[k] < 10.0 { 30.0 } else { 70.0 }).abs() > 0.01).count();
            assert_eq!(wrong, 0, "{order:?}: {wrong} texels hold the other view's margin");
            // Without the rule (the old path) the later view's margin stands on the earlier view's side.
            pack_hour(&d, &order, &out, Some(&bl)).unwrap();
            let codes = packed_tile(&out, id, Delta::Word);
            assert!((0..TILE_TEXELS).any(|k| (coder.decode(codes[k]) - if lon[k] < 10.0 { 30.0 } else { 70.0 }).abs() > 0.01));
        }
        fs::remove_dir_all(&dir).ok();
    }

    /// The highs and lows of a globe cut into views go out once more as one whole-Earth window: each from the view
    /// that reads its place (a low in two views' margins is one low), highs strongest first, lows deepest first, no
    /// labels (each view keeps its own). Fails before: no window held the whole Earth, so a globe page showed the
    /// first view's highs and lows only (no H or L anywhere in the northern hemisphere of the 20 km run).
    #[test]
    fn the_views_highs_and_lows_go_out_as_one_whole_earth_window() {
        let dir = std::env::temp_dir().join(format!("wxpack-marks-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        let coder = Coder::Linear { lo: 900.0, hi: 1100.0 };
        let id = TileId { level: 0, face: 4, x: 0, y: 0 };
        for (name, high, low) in [("s", json!([[-40.0, 10.0, "1030", 9.0]]), json!([[-60.0, -0.2, "951", -20.0], [-60.0, 0.2, "952", -19.0]])),
                                   ("n", json!([[50.0, 20.0, "1041", 12.0]]), json!([[-60.0, 0.2, "952", -19.0], [60.0, 30.0, "955", -15.0]]))] {
            fs::write(dir.join(format!("{name}.part")), part_bytes(&[(id, vec![coder.encode(1000.0); TILE_TEXELS], None)], Delta::Word)).unwrap();
            fs::write(dir.join(format!("{name}.marks.json")), serde_json::to_vec(&json!({"domain": name, "levels": [0, 2], "box": [-90.0, 90.0, -180.0, 180.0],
                "levelText": ["1000"], "labels": [[1.0, 2.0, 0, 3.0]], "highs": high, "lows": low, "picks": {"highs": high, "lows": []}})).unwrap()).unwrap();
        }
        // The southern view reads south of the equator, the northern view the rest.
        let readers = Readers::from_json(&json!({"views": [{"name": "s", "inside": [-180.0, 180.0, -90.0, 0.0]}, {"name": "n", "inside": [-180.0, 180.0, 0.0, 90.0]}]})).unwrap();
        assert!(readers.whole_earth());
        let style = json!({"coding": {"type": "linear", "lo": 900.0, "hi": 1100.0}});
        let bl = Blender::from_style(&style).unwrap();
        let out = dir.join("planes").join("p~c0").join("000.wpk");
        pack_hour_read(&dir, &["s".into(), "n".into()], &out, Some(&bl), Some(&readers)).unwrap();
        let m: Value = serde_json::from_slice(&fs::read(dir.join("marks").join("p~c0").join("000.json")).unwrap()).unwrap();
        let w = m["windows"].as_array().unwrap();
        assert_eq!(w.len(), 3);
        let whole = &w[2];
        assert_eq!(whole["domain"], "whole-earth");
        assert_eq!(whole["box"], json!([-90.0, 90.0, -180.0, 180.0]));
        assert_eq!(whole["labels"], json!([]));
        let texts = |k: &str| whole[k].as_array().unwrap().iter().map(|m| m[2].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(texts("highs"), ["1041", "1030"], "strongest first, both views'");
        // The 952 low sits in both views' lists; it is read from the southern view (60 S), so it is there once.
        assert_eq!(texts("lows"), ["951", "952", "955"], "deepest first, each once");
        assert_eq!(whole["picks"]["highs"].as_array().unwrap().len(), 2);
        // The views' own windows are as before.
        assert_eq!(w[0]["domain"], "s");
        assert_eq!(w[1]["lows"].as_array().unwrap().len(), 2);
        // Without the rule: the two views only.
        pack_hour(&dir, &["s".into(), "n".into()], &out, Some(&bl)).unwrap();
        let m: Value = serde_json::from_slice(&fs::read(dir.join("marks").join("p~c0").join("000.json")).unwrap()).unwrap();
        assert_eq!(m["windows"].as_array().unwrap().len(), 2);
        fs::remove_dir_all(&dir).ok();
    }
}
