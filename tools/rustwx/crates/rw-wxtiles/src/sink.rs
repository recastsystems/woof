//! The tile sink: the renderer's save path hands it every finished product (see `rustwx_render::sink`).
//!
//! For each product it writes, per plane (the fill, each contour layer, the wind), this grid's tiles of this
//! hour as one part file, plus the plane's style (the band list the PNG used, the contour and barb specs) and
//! the product's row (which planes it draws). `rw_wxtiles pack` joins the parts of every grid of an hour into
//! one file per plane-hour. Nothing here knows any product: a product is whatever the row's request holds.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use rayon::prelude::*;
use rustwx_render::sink::ProductSink;
use rustwx_render::{LeveledColormap, MapRenderRequest};
use serde_json::{Value, json};

use crate::codec::{Delta, encode_tile};
use crate::coding::{Coder, VOID_BAND, VOID_LINEAR};
use crate::cube::TILE_TEXELS;
use crate::pack::{BLEND_ROWS, deflate_bytes};
use crate::texmap::{MeshCells, NONE, TexelMap, TileMap, grid_key, sample, sample_between};

/// Where tiles go and which pyramid levels this grid writes.
#[derive(Debug, Clone)]
pub struct TileConfig {
    pub root: PathBuf,
    /// The grid's name in part files ("g", "pacific", ...).
    pub domain: String,
    pub levels: std::ops::RangeInclusive<u8>,
    /// Also draw the PNG.
    pub png: bool,
    /// The slugs asked for, to name each product from its PNG's file name.
    pub slugs: Vec<String>,
    pub deflate_level: u32,
    /// `RW_TILES_CELLS=<mesh-cells.bin>`: the grid holds a hex mesh's cells (a store kept with `--remap cells`), and
    /// every texel a cell covers is read at that cell's own grid point (`TexelMap::build_cells`).
    pub cells: Option<PathBuf>,
}

impl TileConfig {
    /// `RW_OUTPUTS=png,tiles` (or `tiles`), `RW_TILES_DIR`, `RW_TILES_DOMAIN=name:LMIN-LMAX`, `RW_TILES_SLUGS=a,b`,
    /// `RW_TILES_CELLS=<mesh-cells.bin>`.
    pub fn from_env() -> Option<TileConfig> {
        let outputs = std::env::var("RW_OUTPUTS").ok()?;
        let outs: Vec<&str> = outputs.split(',').map(str::trim).collect();
        if !outs.contains(&"tiles") {
            return None;
        }
        let root = PathBuf::from(std::env::var("RW_TILES_DIR").expect("RW_OUTPUTS names tiles: RW_TILES_DIR is required"));
        let dom = std::env::var("RW_TILES_DOMAIN").unwrap_or_else(|_| "grid:0-0".into());
        let (domain, lv) = dom.split_once(':').unwrap_or((dom.as_str(), "0-0"));
        let (a, b) = lv.split_once('-').unwrap_or((lv, lv));
        let slugs = std::env::var("RW_TILES_SLUGS").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(String::from).collect();
        Some(TileConfig {
            root,
            domain: domain.to_string(),
            levels: a.parse().unwrap_or(0)..=b.parse().unwrap_or(0),
            png: outs.contains(&"png"),
            slugs,
            // Level 6 by default: level 9 spends several times the time for about one per cent of the bytes.
            deflate_level: std::env::var("RW_TILES_DEFLATE").ok().and_then(|v| v.parse().ok()).unwrap_or(6),
            cells: std::env::var("RW_TILES_CELLS").ok().filter(|v| !v.is_empty()).map(PathBuf::from),
        })
    }
}

pub struct TileSink {
    cfg: TileConfig,
    maps: Mutex<HashMap<String, Arc<OnceLock<Arc<TexelMap>>>>>,
    receipt: Mutex<Option<fs::File>>,
    mesh: OnceLock<Arc<MeshCells>>,
    /// Planes this process has coded: the same values on the same map, coded the same way, write the same part.
    written: Planes,
}

/// What one renderer process has coded, by its inputs, so a plane drawn again by another product (the 850 hPa winds
/// under seven products, a level's height contours under five) is not coded again: its part file is a hard link to
/// the first one's, byte for byte the file coding it again would write.
///
/// The key is a 128-bit keyed hash (two independently keyed SipHash streams, keys drawn at random per process) of
/// everything the part's bytes are made from: the texel map, the hour, the code space, the void code, the deflate
/// level and every value the plane samples. THE BREAKAGE A WEAKER KEY WOULD CAUSE: a plane given another plane's
/// tiles on the globe. Two different inputs share a key with odds of about one in 2^128 per pair; the bench's byte
/// table (store_replay) checks every file against a run without this.
pub struct Planes {
    keys: (std::collections::hash_map::RandomState, std::collections::hash_map::RandomState),
    parts: Mutex<HashMap<(u64, u64), (PathBuf, usize, usize)>>,
    marks: Mutex<HashMap<(u64, u64), Arc<Vec<u8>>>>,
    pub linked: std::sync::atomic::AtomicUsize,
}

impl Default for Planes {
    fn default() -> Planes {
        Planes {
            keys: (std::collections::hash_map::RandomState::new(), std::collections::hash_map::RandomState::new()),
            parts: Mutex::new(HashMap::new()),
            marks: Mutex::new(HashMap::new()),
            linked: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl Planes {
    /// The key of a plane's inputs: `ident` (what codes it: map, hour, code space, ...) and the values it samples.
    pub fn key(&self, ident: &str, data: &[&[f32]]) -> (u64, u64) {
        use std::hash::{BuildHasher, Hasher};
        let (mut a, mut b) = (self.keys.0.build_hasher(), self.keys.1.build_hasher());
        for h in [&mut a, &mut b] {
            h.write(ident.as_bytes());
            h.write_u8(0xff);
            for d in data {
                h.write_u64(d.len() as u64);
                // f32 has no padding and every bit pattern is a valid u8 sequence: the values' own bytes.
                h.write(unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u8, std::mem::size_of_val(*d)) });
            }
        }
        (a.finish(), b.finish())
    }

    /// The part file written for `key` before, made into `path` as a hard link; its (tiles, bytes). `None` when no
    /// plane of this key was written, or the link could not be made (then the caller codes it).
    pub fn link(&self, key: (u64, u64), path: &Path) -> Option<(usize, usize)> {
        let (from, tiles, bytes) = self.parts.lock().unwrap().get(&key).cloned()?;
        let tmp = path.with_extension(format!("link{}", std::process::id()));
        fs::remove_file(&tmp).ok();
        let made = path.parent().map_or(Ok(()), fs::create_dir_all).and_then(|_| fs::hard_link(&from, &tmp)).and_then(|_| fs::rename(&tmp, path));
        if made.is_err() {
            fs::remove_file(&tmp).ok();
            return None;
        }
        self.linked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some((tiles, bytes))
    }

    pub fn wrote(&self, key: (u64, u64), path: &Path, tiles: usize, bytes: usize) {
        self.parts.lock().unwrap().entry(key).or_insert_with(|| (path.to_path_buf(), tiles, bytes));
    }

    /// A contour plane's marks for `key`, made once.
    pub fn marks(&self, key: (u64, u64), make: impl FnOnce() -> Vec<u8>) -> Arc<Vec<u8>> {
        if let Some(m) = self.marks.lock().unwrap().get(&key) {
            return m.clone();
        }
        let m = Arc::new(make());
        self.marks.lock().unwrap().entry(key).or_insert(m).clone()
    }
}

/// Install the sink when the environment asks for tiles. Returns whether it did.
pub fn install_from_env() -> bool {
    let Some(cfg) = TileConfig::from_env() else { return false };
    fs::create_dir_all(cfg.root.join("receipts")).ok();
    let receipt = fs::OpenOptions::new().create(true).append(true).open(cfg.root.join("receipts").join(format!("{}.jsonl", cfg.domain))).ok();
    rustwx_render::sink::install(Box::new(TileSink { cfg, maps: Mutex::new(HashMap::new()), receipt: Mutex::new(receipt), mesh: OnceLock::new(), written: Planes::default() }))
}

fn color_hex(c: rustwx_render::Rgba) -> String {
    format!("{:02x}{:02x}{:02x}{:02x}", c.r, c.g, c.b, c.a)
}

/// Write a file whole or not at all. A file that cannot be written is a failed product, said on a line of its own
/// that begins `FAILED` (the run's drivers count those lines): a part lost to a full disk was silent, and an hour
/// was taken as drawn with one window missing (check 3, defect 2: thirty-five hours of the round-3 run drawn on a
/// helper node came home without their Pacific window, and round 2's six hours without their whole Earth).
fn write_atomic(path: &Path, bytes: &[u8]) -> bool {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let done = path
        .parent()
        .map_or(Ok(()), fs::create_dir_all)
        .and_then(|_| fs::write(&tmp, bytes))
        .and_then(|_| fs::rename(&tmp, path));
    if let Err(e) = done {
        fs::remove_file(&tmp).ok();
        eprintln!("FAILED tiles {}: {e}", path.display());
        return false;
    }
    true
}

/// The product slug and forecast hour a PNG file name carries: `..._f048_<grid>_<slug>.png`.
fn slug_and_hour(path: &Path, slugs: &[String]) -> Option<(String, u32)> {
    let stem = path.file_stem()?.to_str()?;
    let at = stem.find("_f")?;
    let digits: String = stem[at + 2..].chars().take_while(|c| c.is_ascii_digit()).collect();
    let hour: u32 = digits.parse().ok()?;
    let mut best: Option<&String> = None;
    for s in slugs {
        if stem.ends_with(&format!("_{s}")) && best.is_none_or(|b| s.len() > b.len()) {
            best = Some(s);
        }
    }
    let slug = match best {
        Some(s) => s.clone(),
        None => stem.rsplit_once('_').map(|(_, s)| s.to_string())?,
    };
    Some((slug, hour))
}

impl TileSink {
    /// The mesh's cells named by `RW_TILES_CELLS`, read once. A file that cannot be read stops the renderer with a
    /// `FAILED` line: tiles of a hex store drawn without their cells would be blended across cell edges again, and
    /// would say nothing of it.
    fn mesh(&self) -> Option<Arc<MeshCells>> {
        let path = self.cfg.cells.as_ref()?;
        Some(
            self.mesh
                .get_or_init(|| match MeshCells::load(path) {
                    Ok(m) => Arc::new(m),
                    Err(e) => {
                        eprintln!("FAILED tiles: RW_TILES_CELLS {}: {e}", path.display());
                        std::process::exit(2);
                    }
                })
                .clone(),
        )
    }

    fn map_for(&self, req: &MapRenderRequest) -> Arc<TexelMap> {
        let g = &req.field.grid;
        let key = grid_key(g.shape.nx, g.shape.ny, &g.lat_deg, &g.lon_deg);
        let cell = {
            let mut maps = self.maps.lock().unwrap();
            maps.entry(key.clone()).or_insert_with(|| Arc::new(OnceLock::new())).clone()
        };
        cell.get_or_init(|| {
            let lv = self.cfg.levels.clone();
            let mesh = self.mesh();
            let cells_key = mesh.as_ref().map(|m| format!("-cells{}", m.key)).unwrap_or_default();
            let path = self.cfg.root.join("_maps").join(format!("{}-L{}-{}-{key}{cells_key}.bin", self.cfg.domain, lv.start(), lv.end()));
            if let Ok(m) = TexelMap::load(&path) {
                return Arc::new(m);
            }
            let t0 = Instant::now();
            let m = match &mesh {
                Some(cells) => {
                    let (m, s) = TexelMap::build_cells(g.shape.nx, g.shape.ny, &g.lat_deg, &g.lon_deg, lv, cells);
                    let line = json!({"map": self.cfg.domain, "cells": {"grid_points": s.grid_points, "cells_owning_a_point": s.cells_owning_a_point,
                        "texels_by_cell": s.texels_by_cell, "texels_cell_smaller": s.texels_cell_smaller, "texels_cell_unowned": s.texels_cell_unowned, "texels_cell_centre": s.texels_cell_centre}});
                    eprintln!("WXTILES_CELLS\t{line}");
                    if let Ok(mut r) = self.receipt.lock() {
                        if let Some(f) = r.as_mut() {
                            let _ = writeln!(f, "{line}");
                        }
                    }
                    m
                }
                None => TexelMap::build(g.shape.nx, g.shape.ny, &g.lat_deg, &g.lon_deg, lv),
            };
            fs::create_dir_all(path.parent().unwrap()).ok();
            m.save(&path).ok();
            eprintln!("WXTILES_MAP\t{}\t{} tiles\t{:.1} km\t{} ms", self.cfg.domain, m.tiles.len(), m.spacing_km, t0.elapsed().as_millis());
            Arc::new(m)
        })
        .clone()
    }

    /// Code one plane over every tile of the map and write its part file. Returns (tiles, bytes).
    /// `code(tile, k)` gives texel `k` of a tile its code (the caller samples its own arrays with `texmap::sample`).
    ///
    /// A texel on the grid whose value is missing (NaN: a pressure level under the ground, say) takes `void`, not 0.
    /// 0 is "this grid has nothing here", which sends the browser to the next coarser window, and a coarser window
    /// does have a value there (its smoother ground is lower), so the hole was drawn as a rectangle of another
    /// window's data (check 2, defect 3: dark rectangles over the Sierra where the PNG is blank). The wind plane has
    /// no void (0).
    ///
    /// Tiles within `BLEND_ROWS` rows of the grid's edge carry those rows (one byte a texel) after the tiles, so the
    /// packer can blend a nest into its parent there (SPEC 2.3).
    ///
    /// `coding` and `data` name what `code` reads: the code space and sampling rule, and every array it samples. A
    /// plane of the same inputs already coded by this process is not coded again: its part is a hard link to that
    /// one's (`Planes`).
    #[allow(clippy::too_many_arguments)]
    fn write_plane(&self, map: &TexelMap, plane: &str, hour: u32, delta: Delta, void: u16, coding: &str, data: &[&[f32]], code: &(dyn Fn(&TileMap, usize) -> u16 + Sync)) -> (usize, usize) {
        let path = self.cfg.root.join("parts").join(plane).join(format!("{hour:03}")).join(format!("{}.part", self.cfg.domain));
        let ident = format!("{:p} {hour} {delta:?} {void} {} {coding}", map as *const TexelMap, self.cfg.deflate_level);
        let key = self.written.key(&ident, data);
        if let Some(done) = self.written.link(key, &path) {
            return done;
        }
        let (tiles, bytes, ok) = self.code_plane(map, &path, delta, void, code);
        if ok {
            self.written.wrote(key, &path, tiles, bytes);
        }
        (tiles, bytes)
    }

    fn code_plane(&self, map: &TexelMap, path: &Path, delta: Delta, void: u16, code: &(dyn Fn(&TileMap, usize) -> u16 + Sync)) -> (usize, usize, bool) {
        type Blob = (crate::cube::TileId, Vec<u8>, Option<Vec<u8>>);
        let blobs: Vec<Blob> = map
            .tiles
            .par_iter()
            .filter_map(|t| {
                let mut codes = vec![0u16; TILE_TEXELS];
                let mut any = false;
                let mut near_edge = false;
                for k in 0..TILE_TEXELS {
                    if t.idx[k] != NONE {
                        let c = code(t, k);
                        codes[k] = if c == 0 { void } else { c };
                        any |= codes[k] != 0;
                        near_edge |= t.edge[k] < BLEND_ROWS;
                    }
                }
                any.then(|| {
                    let edges = near_edge.then(|| deflate_bytes(&t.edge.iter().map(|&e| e.min(BLEND_ROWS)).collect::<Vec<u8>>()));
                    (t.id, encode_tile(&codes, delta, self.cfg.deflate_level), edges)
                })
            })
            .collect();
        let mut out = Vec::with_capacity(blobs.iter().map(|b| b.1.len() + 10).sum::<usize>() + 4);
        out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        for (id, b, _) in &blobs {
            out.extend_from_slice(&[id.level, id.face]);
            out.extend_from_slice(&id.x.to_le_bytes());
            out.extend_from_slice(&id.y.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        let edged: Vec<_> = blobs.iter().filter_map(|(id, _, e)| e.as_ref().map(|e| (id, e))).collect();
        if !edged.is_empty() {
            out.extend_from_slice(b"EDG1");
            out.extend_from_slice(&(edged.len() as u32).to_le_bytes());
            for (id, e) in edged {
                out.extend_from_slice(&[id.level, id.face]);
                out.extend_from_slice(&id.x.to_le_bytes());
                out.extend_from_slice(&id.y.to_le_bytes());
                out.extend_from_slice(&(e.len() as u32).to_le_bytes());
                out.extend_from_slice(e);
            }
        }
        let ok = write_atomic(path, &out);
        (blobs.len(), out.len(), ok)
    }

    /// A fill coded in another band ladder than the plane's style already in this folder says so, on a line of its
    /// own (`WXTILES_LADDER`): one style is served per plane, so this view's tiles are read on the page in the
    /// style's ladder, not their own. The renderer fits some fixed ladders to each grid's field (the isobaric
    /// temperature rule, data/fitted-scales.json): THE BREAKAGE THIS NAMES (store replay, 27 Nov 2026): the 300 hPa
    /// temperature fill of the variable mesh's F003 was drawn on four ladders across seven views (starting -65,
    /// -64, -63 and -70 C), the style the page reads is whichever view wrote first, and the two draws of one hour
    /// differed in the tiles the packer blends. Saying it changes no byte; the ladder itself is the product path's.
    fn say_another_ladder(&self, plane: &str, hour: u32, style: &Value) {
        let path = self.cfg.root.join("style").join(format!("{plane}.json"));
        let Some(held) = fs::read(&path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { return };
        if held["edges"] != style["edges"] || held["coding"] != style["coding"] {
            let ends = |s: &Value| {
                let e = s["edges"].as_array().cloned().unwrap_or_default();
                format!("{}..{} ({} edges)", e.first().cloned().unwrap_or(Value::Null), e.last().cloned().unwrap_or(Value::Null), e.len())
            };
            eprintln!("WXTILES_LADDER\t{plane}\t{}\tf{hour:03}\tthis view {}\tthe plane's style {}", self.cfg.domain, ends(style), ends(&held));
        }
    }

    fn write_style(&self, plane: &str, style: &Value) {
        let path = self.cfg.root.join("style").join(format!("{plane}.json"));
        if !path.exists() {
            write_atomic(&path, serde_json::to_string(style).unwrap().as_bytes());
        }
    }
}

/// What the renderer's own table says of a product, for the viewer's names (check 1, defect 9: the viewer named,
/// grouped and gave units to products from lists of its own): the row's name and family, and its contour field's
/// name and the units its levels are drawn in. A product outside the plot-recipe table gives what its request
/// carries (its metadata's name and category).
struct TableRow {
    name: Option<String>,
    family: Option<String>,
    contour: Option<(String, String)>,
}

fn table_row(slug: &str, req: Option<&MapRenderRequest>) -> TableRow {
    let recipe = rustwx_models::plot_recipe(slug);
    let meta = req.and_then(|r| r.product_metadata.as_ref());
    TableRow {
        name: recipe.map(|r| r.title.to_string()).or_else(|| meta.map(|m| m.display_name.clone())),
        family: recipe.map(|r| format!("{:?}", r.filled.family)).or_else(|| meta.and_then(|m| m.category.clone())),
        contour: recipe.and_then(|r| r.contours.as_ref()).map(|c| {
            let units = c.selector.map(|s| rustwx_products::plot_design::operational_contour_units(s).1).unwrap_or_default();
            (c.label.to_string(), units)
        }),
    }
}

/// A yes/no cloud map's legend says it in words, as its map draws it: the two classes labelled "clear" and "cloud" at
/// their bands (no numeric category codes, which a page writes under the bar in their place), and the clear class
/// transparent, as the map draws clear (it is masked: nothing is drawn there).
/// THE BREAKAGE THIS PREVENTS (globe 3210, 26 Nov 2026): the legend showed a white swatch "0" and a blue one "1" while
/// the map drew clear as nothing.
fn yes_no_legend(st: &mut Value) {
    st["ticks"] = json!([0.0, 1.0]);
    st["tickLabels"] = json!(rustwx_models::CLOUD_YES_NO_LEGEND);
    st["categoryCodes"] = Value::Null;
    for key in ["legendColors", "colors"] {
        if let Some(first) = st.get_mut(key).and_then(|v| v.as_array_mut()).and_then(|a| a.first_mut()) {
            *first = json!("00000000");
        }
    }
}

/// A smooth-fill row's legend swatches (`rustwx_products::plot_design::SMOOTH_FILL_ROWS`): each the colour the map
/// draws at its legend band's middle. The shared legend samples each band at its start, which on these fine ladders
/// read up to 17 of 255 per channel off the band (values check, 27 Nov 2026: the vorticity row's grey-to-yellow
/// step); the map's coding is not touched.
fn legend_at_band_middles(st: &mut Value, cmap: &LeveledColormap) {
    if cmap.legend_levels.len() < 2 {
        return;
    }
    st["legendColors"] = json!(cmap.legend_levels.windows(2).map(|b| color_hex(cmap.map(0.5 * (b[0] + b[1])))).collect::<Vec<_>>());
}

fn fill_style(req: &MapRenderRequest, cmap: &LeveledColormap, coder: &Coder) -> Value {
    fill_style_for(&req.field.units, req.cbar_tick_step, cmap, coder)
}

/// A fill plane's style JSON from its units, tick step, colour map and band coding: one style format for the product
/// tiles and the native-level planes (`levels.rs`).
pub fn fill_style_for(units: &str, cbar_tick_step: Option<f64>, cmap: &LeveledColormap, coder: &Coder) -> Value {
    let ticks = rustwx_render::colorbar_ticks(cmap, cbar_tick_step);
    let labels = rustwx_render::format_tick_labels(&ticks);
    json!({
        "kind": "fill",
        "units": units,
        "unitsLabel": rustwx_render::legend_units_label(units),
        "edges": cmap.levels,
        "colors": cmap.colors.iter().map(|c| color_hex(*c)).collect::<Vec<_>>(),
        "under": cmap.under_color.map(color_hex),
        "over": cmap.over_color.map(color_hex),
        "maskBelow": cmap.mask_below,
        "categories": cmap.categories,
        "equalBands": cmap.equal_bands,
        "legendEdges": cmap.legend_levels,
        "legendColors": cmap.legend_colors.iter().map(|c| color_hex(*c)).collect::<Vec<_>>(),
        "ticks": ticks,
        "tickLabels": labels,
        "categoryCodes": cmap.category_codes(),
        "coding": coder.to_json(),
        "voidCode": VOID_BAND,
    })
}

impl ProductSink for TileSink {
    /// The highs and lows the PNG of this grid shows, as the renderer chose them on its canvas, beside the
    /// candidates in each contour plane's marks: a globe showing this grid at its own scale shows these first (check
    /// 3, defect 6: the page chose from the candidates by its own screen and showed lows the PNG does not).
    fn drawn(&self, req: &MapRenderRequest, output_path: &Path, extrema: &[rustwx_render::sink::DrawnExtrema]) {
        let Some((slug, hour)) = slug_and_hour(output_path, &self.cfg.slugs) else { return };
        let g = &req.field.grid;
        let (nx, ny) = (g.shape.nx, g.shape.ny);
        for e in extrema {
            let path = self.cfg.root.join("parts").join(format!("{slug}~c{}", e.contour)).join(format!("{hour:03}")).join(format!("{}.marks.json", self.cfg.domain));
            let Ok(b) = fs::read(&path) else { continue };
            let Ok(mut m) = serde_json::from_slice::<Value>(&b) else { continue };
            let one = |&(j, i, v, s): &(usize, usize, f64, f64)| {
                let (a, o) = crate::marks::place(&g.lat_deg, &g.lon_deg, nx, ny, i as f64, j as f64);
                json!([crate::marks::r4(a), crate::marks::r4(o), rustwx_render::format_tick(v), crate::marks::r4(s)])
            };
            m["picks"] = json!({"highs": e.highs.iter().map(one).collect::<Vec<_>>(), "lows": e.lows.iter().map(one).collect::<Vec<_>>()});
            write_atomic(&path, serde_json::to_string(&m).unwrap().as_bytes());
        }
    }

    fn accept_members(&self, members: &[(&MapRenderRequest, &str, LeveledColormap)], output_path: &Path) {
        let Some((slug, hour)) = slug_and_hour(output_path, &self.cfg.slugs) else { return };
        let t0 = Instant::now();
        let mut names = Vec::new();
        let (mut tiles, mut bytes) = (0, 0);
        for (req, member, cmap) in members {
            if req.field.values.is_empty() || cmap.levels.is_empty() || cmap.colors.is_empty() {
                continue;
            }
            let map = self.map_for(req);
            let coder = Coder::band_masked(&cmap.levels, cmap.mask_below);
            let name = format!("{slug}~{member}");
            let vals = &req.field.values;
            let nx = map.nx;
            let coding = format!("member {coder:?} nearest");
            let (t, b) = self.write_plane(&map, &name, hour, Delta::Word, VOID_BAND, &coding, &[vals], &|tm, k| coder.encode(sample(vals, tm, k, nx, true)));
            tiles += t;
            bytes += b;
            let mut st = fill_style(req, cmap, &coder);
            st["title"] = json!(req.title);
            st["label"] = json!(req.title);
            st["member"] = json!(member);
            st["blend"] = json!("step");
            self.write_style(&name, &st);
            names.push(json!({"plane": name, "slug": member, "title": req.title}));
        }
        let tr = table_row(&slug, None);
        let row = json!({"slug": slug, "title": null, "name": tr.name, "family": tr.family,
            "planes": {"fill": null, "contours": [], "wind": null, "members": names}});
        let rp = self.cfg.root.join("products").join(format!("{slug}.json"));
        if !rp.exists() {
            write_atomic(&rp, serde_json::to_string(&row).unwrap().as_bytes());
        }
        if let Ok(mut r) = self.receipt.lock() {
            if let Some(f) = r.as_mut() {
                let _ = writeln!(f, "{}", json!({"slug": slug, "hour": hour, "domain": self.cfg.domain, "ms": t0.elapsed().as_millis(), "tiles": tiles, "bytes": bytes, "members": members.len()}));
            }
        }
    }

    fn accept(&self, req: &MapRenderRequest, cmap: &LeveledColormap, output_path: &Path) -> bool {
        let t0 = Instant::now();
        let Some((slug, hour)) = slug_and_hour(output_path, &self.cfg.slugs) else { return true };
        if req.rgba_grid.is_some() || req.mesh_cells.is_some() || req.field.values.is_empty() {
            return true;
        }
        let map = self.map_for(req);
        let t_map = t0.elapsed().as_millis();
        let mut tr = table_row(&slug, Some(req));
        // A cloud-cover plane drawn as a yes/no mask (rustwx_products::plot_design::present_cloud_yes_no) is named so.
        let yes_no = req.title.as_deref().is_some_and(|t| t.contains(rustwx_models::CLOUD_YES_NO_MARK));
        if yes_no {
            tr.name = Some(rustwx_models::cloud_yes_no_title(&slug).to_string());
        }
        let mut tiles = 0;
        let mut bytes = 0;
        let mut planes = json!({"fill": null, "contours": [], "wind": null});

        // The fill: the request's plane in display units, coded in the PNG's own band space.
        let finite = req.field.values.iter().any(|v| v.is_finite());
        if !cmap.levels.is_empty() && !cmap.colors.is_empty() && finite {
            let coder = Coder::band_masked(&cmap.levels, cmap.mask_below);
            let vals = &req.field.values;
            let nx = map.nx;
            // The PNG lane's own sampling: bilinear unless the request asks for nearest; categories always nearest.
            let nearest = cmap.categories || matches!(req.raster_sample_mode, rustwx_render::RasterSampleMode::Nearest);
            let coding = format!("fill {coder:?} nearest={nearest}");
            let (t, b) = self.write_plane(&map, &slug, hour, Delta::Word, VOID_BAND, &coding, &[vals], &|tm, k| coder.encode(sample(vals, tm, k, nx, nearest)));
            tiles += t;
            bytes += b;
            let mut st = fill_style(req, cmap, &coder);
            if rustwx_products::plot_design::smooth_fill_row(&slug).is_some() {
                legend_at_band_middles(&mut st, cmap);
            }
            st["title"] = json!(req.title);
            // The fill is read under the row's name, as the PNG titles it (its colour bar gives the units).
            st["label"] = json!(tr.name.clone().or_else(|| req.title.clone()));
            st["blend"] = json!(if cmap.categories { "step" } else { "value" });
            if yes_no {
                yes_no_legend(&mut st);
            }
            self.say_another_ladder(&slug, hour, &st);
            self.write_style(&slug, &st);
            planes["fill"] = json!(slug);
        }
        // Contour layers: linear codes over the contour ladder with a margin.
        for (k, c) in req.contours.iter().enumerate() {
            if c.levels.is_empty() || c.data.len() != req.field.values.len() {
                continue;
            }
            let (l0, l1) = (c.levels[0], *c.levels.last().unwrap());
            let pad = ((l1 - l0).abs()).max(1.0) * 0.5;
            let coder = Coder::Linear { lo: l0 - pad, hi: l1 + pad };
            let name = format!("{slug}~c{k}");
            let data = &c.data;
            let nx = map.nx;
            // Read between the grid points on every map, a cells map included (texmap::sample_between).
            let coding = format!("contour {coder:?} between-points");
            let (t, b) = self.write_plane(&map, &name, hour, Delta::Word, VOID_LINEAR, &coding, &[data], &|tm, k| coder.encode(sample_between(data, tm, k, nx)));
            tiles += t;
            bytes += b;
            let (label, units) = match (&tr.contour, k) {
                (Some((l, u)), 0) => (json!(l), json!(u)),
                _ => (Value::Null, Value::Null),
            };
            self.write_style(&name, &json!({
                "kind": "contour", "label": label, "units": units, "levels": c.levels, "color": color_hex(c.color.into()), "width": c.width, "labels": c.labels,
                "extrema": c.show_extrema, "majorEvery": c.major_every, "majorWidth": c.major_width,
                "dashed": matches!(c.pattern, rustwx_render::ContourLinePattern::Dashed), "coding": coder.to_json(), "blend": "value",
                "voidCode": VOID_LINEAR,
                "levelText": c.levels.iter().map(|l| rustwx_render::format_tick(*l)).collect::<Vec<_>>(), "marks": crate::marks::rules(),
            }));
            // The renderer's contour labels and highs and lows on this grid, as data (`marks.rs`).
            if (c.labels || c.show_extrema) && std::env::var("RW_TILES_MARKS").map_or(true, |v| v != "0") {
                let g = &req.field.grid;
                // The same contour plane under another product has the same marks: made once.
                let ident = format!("marks {:p} {:?} {:?} {} {}", Arc::as_ptr(&map), c.levels, c.major_every, c.labels, c.show_extrema);
                let body = self.written.marks(self.written.key(&ident, &[&c.data]), || {
                    let mut m = crate::marks::marks_for(&c.data, g.shape.nx, g.shape.ny, &g.lat_deg, &g.lon_deg, &c.levels, c.major_every, c.labels, c.show_extrema);
                    m["domain"] = json!(self.cfg.domain);
                    m["levels"] = json!([self.cfg.levels.start(), self.cfg.levels.end()]);
                    m["box"] = json!(crate::marks::footprint(&g.lat_deg, &g.lon_deg));
                    serde_json::to_string(&m).unwrap().into_bytes()
                });
                let path = self.cfg.root.join("parts").join(&name).join(format!("{hour:03}")).join(format!("{}.marks.json", self.cfg.domain));
                write_atomic(&path, &body);
            }
            planes["contours"].as_array_mut().unwrap().push(json!(name));
        }
        // Wind: the first barb (or streamline) layer, packed.
        let wind = req.wind_barbs.first().map(|w| (&w.u, &w.v, Some(w))).or_else(|| req.wind_streamlines.first().map(|w| (&w.u, &w.v, None)));
        if let Some((u, v, barb)) = wind {
            if u.len() == req.field.values.len() {
                // One wind curve for every window and hour (`coding.rs`): no step chosen from this window's winds.
                let name = format!("{slug}~wind");
                let nx = map.nx;
                let (t, b) = self.write_plane(&map, &name, hour, Delta::Bytes, 0, "wind bilinear", &[u, v], &|tm, k| Coder::encode_wind(sample(u, tm, k, nx, false), sample(v, tm, k, nx, false)));
                tiles += t;
                bytes += b;
                self.write_style(&name, &json!({
                    "kind": "wind", "label": "Wind", "coding": Coder::Wind.to_json(), "blend": "value", "units": "kt",
                    "barb": barb.map(|w| json!({"spacingPx": w.spacing_px, "lengthPx": w.length_px, "color": color_hex(w.color.into()),
                        "halo": color_hex(w.halo_color.into()), "haloWidth": w.halo_width, "width": w.width, "arrows": w.direction_arrows})),
                }));
                planes["wind"] = json!(name);
            }
        }
        // The parity test's picture: the same request with every overlay taken off, drawn by the same PNG path.
        if self.cfg.png && std::env::var("RW_TILES_FILLPNG").is_ok_and(|v| v == "1") {
            let mut bare = req.clone();
            bare.contours.clear();
            bare.contour_fills.clear();
            bare.wind_barbs.clear();
            bare.wind_streamlines.clear();
            bare.projected_lines.clear();
            bare.projected_points.clear();
            bare.projected_place_labels.clear();
            let fill = output_path.with_file_name(format!("{}-fill.png", output_path.file_stem().and_then(|s| s.to_str()).unwrap_or("map")));
            if let Ok(timing) = rustwx_render::sink::without_sink(|| rustwx_render::save_png_profile(&bare, &fill)) {
                // Its own georeference: the fill-only picture is laid out on its own, not as the full PNG is.
                if let Some(g) = timing.georeference {
                    let _ = fs::write(fill.with_extension("georef.json"), serde_json::to_vec(&g).unwrap_or_default());
                    // SPEC 4.2: the writer's sampling at the PNG's own pixels, by each rule a PNG lane uses.
                    if std::env::var("RW_TILES_SAMECHECK").is_ok_and(|v| v == "1" || v == "2") {
                        let gg = &req.field.grid;
                        let mut r = crate::samecheck::check(&fill, &g, gg.shape.nx, gg.shape.ny, &gg.lat_deg, &gg.lon_deg, &req.field.values, cmap);
                        r["slug"] = json!(slug);
                        r["hour"] = json!(hour);
                        r["domain"] = json!(self.cfg.domain);
                        r["requestSample"] = json!(format!("{:?}", req.raster_sample_mode));
                        let path = self.cfg.root.join("receipts").join("samecheck.jsonl");
                        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(path) {
                            let _ = writeln!(f, "{r}");
                        }
                    }
                }
            }
        }
        let mut row = json!({"slug": slug, "title": req.title, "name": tr.name, "family": tr.family, "planes": planes, "units": req.field.units});
        // What the values are, where the product's source depends on the run (rustwx_models::recipe_note).
        if yes_no {
            row["note"] = json!(rustwx_models::CLOUD_YES_NO_NOTE);
        } else if let Some(note) = rustwx_models::recipe_note(&slug) {
            row["note"] = json!(note);
        }
        // A row labelled experimental says so (the page has the word; the row had no way to carry it).
        if rustwx_models::recipe_is_experimental(&slug) {
            row["maturity"] = json!("experimental");
        }
        let rp = self.cfg.root.join("products").join(format!("{slug}.json"));
        if !rp.exists() {
            write_atomic(&rp, serde_json::to_string(&row).unwrap().as_bytes());
        }
        if let Ok(mut r) = self.receipt.lock() {
            if let Some(f) = r.as_mut() {
                let _ = writeln!(f, "{}", json!({"slug": slug, "hour": hour, "domain": self.cfg.domain, "map_ms": t_map,
                    "ms": t0.elapsed().as_millis(), "tiles": tiles, "bytes": bytes, "png": self.cfg.png,
                    "planes_linked_so_far": self.written.linked.load(std::sync::atomic::Ordering::Relaxed)}));
            }
        }
        self.cfg.png
    }
}

#[cfg(test)]
mod plane_reuse_tests {
    use super::*;

    /// A plane drawn again with the same inputs is the first one's file (a hard link, same bytes); any change of
    /// value, code space or array is a key of its own. Fails before: no plane was ever reused (each product coded
    /// its overlays again: the 850 hPa winds seven times an hour).
    #[test]
    fn the_same_plane_again_is_a_link_and_any_other_input_is_not() {
        let p = Planes::default();
        let u: Vec<f32> = (0..1000).map(|k| k as f32 * 0.25).collect();
        let v: Vec<f32> = (0..1000).map(|k| -(k as f32)).collect();
        let mut u2 = u.clone();
        u2[999] = f32::from_bits(u2[999].to_bits() + 1);
        let k = p.key("wind 0x1 3", &[&u, &v]);
        assert_eq!(k, p.key("wind 0x1 3", &[&u, &v]));
        assert_ne!(k, p.key("wind 0x1 3", &[&u2, &v]), "one ulp apart");
        assert_ne!(k, p.key("wind 0x1 4", &[&u, &v]), "another hour");
        assert_ne!(k, p.key("wind 0x1 3", &[&v, &u]), "the arrays' order");
        assert_ne!(p.key("fill", &[&u[..500], &u[500..]]), p.key("fill", &[&u]), "array bounds");
        let dir = std::env::temp_dir().join(format!("wxsink-reuse-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        let first = dir.join("a~wind").join("003").join("g.part");
        assert!(p.link(k, &dir.join("b~wind").join("003").join("g.part")).is_none(), "nothing written yet");
        assert!(write_atomic(&first, b"PART BYTES"));
        p.wrote(k, &first, 7, 10);
        let second = dir.join("b~wind").join("003").join("g.part");
        assert_eq!(p.link(k, &second), Some((7, 10)));
        assert_eq!(fs::read(&second).unwrap(), b"PART BYTES");
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(fs::metadata(&first).unwrap().ino(), fs::metadata(&second).unwrap().ino());
        }
        assert_eq!(p.linked.load(std::sync::atomic::Ordering::Relaxed), 1);
        let mut made = 0;
        let a = p.marks(k, || {
            made += 1;
            b"{}".to_vec()
        });
        let b = p.marks(k, || {
            made += 1;
            b"other".to_vec()
        });
        assert_eq!((made, a.as_slice(), b.as_slice()), (1, &b"{}"[..], &b"{}"[..]));
        fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod one_style_a_run_tests {
    use super::*;
    use crate::coding::Coder;

    /// One hour's Cloud Cover as the tile path codes it: the request the product path builds for a plane stored in
    /// `units` (rustwx_products::plot_design::present_cloud_plane), the style the sink writes for it, and its codes.
    fn cloud_hour(values: &[f32], units: &str) -> (Value, Vec<u16>) {
        let recipe = rustwx_models::plot_recipe("cloud_cover").expect("cloud_cover is a named product");
        let selector = recipe.filled.selector.expect("cloud_cover fills a field");
        let scale = rustwx_products::plot_design::operational_fill_scale_for_recipe(recipe, selector);
        let n = values.len();
        let grid = rustwx_render::LatLonGrid::new(
            rustwx_render::GridShape::new(n, 1).unwrap(),
            vec![10.0; n],
            (0..n).map(|i| 20.0 + i as f32).collect(),
        )
        .unwrap();
        let field = rustwx_render::Field2D::new(rustwx_render::ProductKey::Named("cloud_cover".into()), "%", grid, values.to_vec()).unwrap();
        let mut req = MapRenderRequest::new(field, scale);
        req.title = Some(recipe.title.to_string());
        rustwx_products::plot_design::present_cloud_plane(&mut req, "cloud_cover", units);
        let cmap = rustwx_render::sink::colormap_for(&req, rustwx_render::StaticPlotStyle::default());
        let coder = Coder::band_masked(&cmap.levels, cmap.mask_below);
        let codes = req.field.values.iter().map(|v| coder.encode(*v)).collect();
        let mut st = fill_style(&req, &cmap, &coder);
        st["title"] = json!(req.title);
        (st, codes)
    }

    /// The coder a served style's tiles are read with on the page (its band edges and mask).
    fn page_coder(style: &Value) -> Coder {
        let edges: Vec<f64> = style["edges"].as_array().unwrap().iter().map(|e| e.as_f64().unwrap()).collect();
        Coder::band_masked(&edges, style["maskBelow"].as_f64())
    }

    /// A run whose hour 0 is all 0 (the model's cloud fraction before radiation has run) and whose later hours have
    /// graded cloud draws graded cover at the later hours: hour 0 writes the plane's style, the folder serves it for
    /// every hour, so hour 0 must take the same style as the rest, the fixed 10-100 % table. Fails before (the frame
    /// value rule of 8ec7a07f9b, an all-0 plane taken for a mask): hour 0 was drawn yes/no, its style (edges -0.5, 0.5,
    /// 1.5) was served, and hour 3's 15 to 95 % all read above that table's top: one "cloud" class.
    #[test]
    fn an_all_clear_first_hour_does_not_make_a_fraction_run_yes_no() {
        let (h0, _) = cloud_hour(&[0.0; 6], "%");
        let graded = [15.0_f32, 35.0, 55.0, 75.0, 95.0, 0.0];
        let (h3, codes) = cloud_hour(&graded, "%");
        assert_eq!(h0["edges"], h3["edges"], "one ladder every hour");
        assert_eq!(h0["coding"], h3["coding"]);
        assert_eq!(h0["title"], json!("Cloud Cover"));
        let edges = h0["edges"].as_array().unwrap();
        assert_eq!((edges[0].as_f64(), edges.last().unwrap().as_f64()), (Some(10.0), Some(100.0)));
        // Hour 3's codes read through the served (hour 0) style: each value in its own band of the table.
        let served = page_coder(&h0);
        let band = |v: f64| edges.iter().filter(|e| e.as_f64().unwrap() <= v).count();
        let read: Vec<f64> = codes.iter().map(|c| served.decode(*c)).collect();
        for (v, r) in graded[..5].iter().zip(&read) {
            assert_eq!(band(*v as f64), band(*r), "{v} % read as {r}");
        }
        let bands: std::collections::BTreeSet<usize> = read[..5].iter().map(|r| band(*r)).collect();
        assert_eq!(bands.len(), 5, "graded, not two classes: {read:?}");
        assert_eq!(codes[5], crate::coding::VOID_BAND, "clear draws nothing");
    }

    /// A run with no cloud fraction is yes/no at every hour, whatever an hour's values (all clear, or all cloud on a
    /// small view), so its style is the same whichever hour or view wrote it.
    #[test]
    fn a_yes_no_run_is_yes_no_at_every_hour_whatever_its_values() {
        let units = rustwx_models::CLOUD_YES_NO_UNITS;
        let styles: Vec<Value> = [[0.0_f32; 4], [100.0; 4], [0.0, 100.0, 0.0, 100.0]].iter().map(|v| cloud_hour(v, units).0).collect();
        for st in &styles {
            assert_eq!(st["edges"], styles[0]["edges"]);
            assert_eq!(st["edges"], json!([-0.5, 0.5, 1.5]));
            assert!(st["title"].as_str().unwrap().contains(rustwx_models::CLOUD_YES_NO_MARK), "{}", st["title"]);
        }
    }
}

#[cfg(test)]
mod yes_no_legend_tests {
    use super::*;

    /// The yes/no legend reads "clear" and "cloud", with clear transparent. Fails before: the style kept the codes
    /// "0" and "1" and a white clear swatch.
    #[test]
    fn a_yes_no_cloud_legend_says_clear_and_cloud() {
        let mut st = json!({
            "ticks": [0.0, 1.0], "tickLabels": ["0", "1"], "categoryCodes": [0.0, 1.0],
            "legendColors": ["ffffffff", "bde8f1ff"], "colors": ["ffffffff", "bde8f1ff"], "categories": true,
        });
        yes_no_legend(&mut st);
        assert_eq!(st["tickLabels"], json!(["clear", "cloud"]));
        assert_eq!(st["ticks"], json!([0.0, 1.0]));
        assert!(st["categoryCodes"].is_null());
        assert_eq!(st["legendColors"], json!(["00000000", "bde8f1ff"]));
        assert_eq!(st["colors"], json!(["00000000", "bde8f1ff"]));
    }
}

#[cfg(test)]
mod globe_chart_row_tests {
    use super::*;

    /// A smooth-fill row's legend swatch is the colour its map draws at the legend band's middle, for every band of
    /// every row. Fails before: each swatch was the band's first fine step (up to 17 of 255 per channel off on the
    /// vorticity row).
    #[test]
    fn a_smooth_rows_legend_swatch_is_its_bands_middle() {
        use rustwx_render::{ColorScale, ColormapBuildOptions, RenderDensity};
        for row in rustwx_products::plot_design::SMOOTH_FILL_ROWS {
            let scale = ColorScale::Discrete(rustwx_products::plot_design::smooth_fill_scale(row));
            let cmap = rustwx_render::build_colormap(&scale, ColormapBuildOptions { render_density: RenderDensity::default(), ..Default::default() });
            let mut st = json!({"legendColors": cmap.legend_colors.iter().map(|c| color_hex(*c)).collect::<Vec<_>>()});
            let before = st["legendColors"].clone();
            legend_at_band_middles(&mut st, &cmap);
            let got = st["legendColors"].as_array().unwrap();
            assert_eq!(got.len(), cmap.legend_levels.len() - 1, "{}", row.slug);
            for (k, b) in cmap.legend_levels.windows(2).enumerate() {
                assert_eq!(got[k], json!(color_hex(cmap.map(0.5 * (b[0] + b[1])))), "{} band {k}", row.slug);
            }
            if row.slug == "500mb_cyclonic_vorticity_height_winds" {
                assert_ne!(st["legendColors"], before, "the band-start swatches differ from the middles");
            }
        }
    }

    /// The globe chart rows are labelled experimental in the tile manifest's product row (and the older rows are
    /// not). Fails before: no product row carried its maturity.
    #[test]
    fn the_globe_chart_rows_are_experimental_and_the_older_rows_are_not() {
        for slug in rustwx_products::plot_design::NAMED_ONLY_ROWS {
            assert!(rustwx_models::recipe_is_experimental(slug), "{slug}");
            assert!(rustwx_models::recipe_note(slug).is_some_and(|n| n.starts_with("Experimental.") && n.len() <= 200), "{slug}: a note of at most 200 characters");
        }
        for slug in ["mslp_10m_winds", "500mb_height_winds", "2m_temperature_10m_winds", "500mb_absolute_vorticity_height_winds"] {
            assert!(!rustwx_models::recipe_is_experimental(slug), "{slug}");
        }
        assert!(rustwx_models::recipe_is_experimental("simulated_ir_satellite"));
    }
}
