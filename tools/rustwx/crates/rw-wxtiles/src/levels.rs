//! The native-level layers' styles, level labels and index (`levels/index.json`, schema `woof-wxlevels/1`), from
//! the hour markers and stats `rw_mpas_levels` writes, and the run manifest's one pointer to it (`"levels"`).
//!
//! The colours come only from the renderer: each row of `rw_mpas::keep::levels::LEVEL_FIELDS` names a palette, its
//! band edges go through `palette_scale` and `build_colormap`, and the style file is `sink::fill_style_for`'s JSON
//! (the product tiles' own) with the level's label, rule, the hours it was made from, and whether those are all of
//! them. A per-level range is made once per run and level from every whole hour, never from the first alone.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use rustwx_render::{
    build_colormap, palette_scale, ColorScale, ColormapBuildOptions, DiscreteColorScale, ExtendMode, WeatherPalette,
};
use rw_mpas::keep::levels::{self as lv, FixedStyle, Grid, LevelField, Palette, StyleRule};
use serde_json::{json, Value};

use crate::coding::Coder;

pub const INDEX_SCHEMA: &str = lv::INDEX_SCHEMA;

fn read_json(path: &Path) -> Option<Value> {
    std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

fn write_if_changed(path: &Path, text: &[u8]) -> std::io::Result<bool> {
    if std::fs::read(path).ok().as_deref() == Some(text) {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id()
    ));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(true)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

pub fn weather_palette(p: Palette) -> WeatherPalette {
    match p {
        Palette::Temperature => WeatherPalette::Temperature,
        Palette::Winds => WeatherPalette::Winds,
        Palette::Rh => WeatherPalette::Rh,
        Palette::Reflectivity => WeatherPalette::Reflectivity,
        Palette::Hydrometeor => WeatherPalette::Hydrometeor,
        Palette::Diverging => WeatherPalette::Advection,
        Palette::Sequential => WeatherPalette::IsothermHeight,
        Palette::Blues => WeatherPalette::SupercooledWater,
    }
}

fn range_step(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step + 1e-6).floor() as i64;
    (0..=n).map(|i| clean(start + i as f64 * step)).collect()
}

/// A value rounded to 12 significant figures (an edge made by steps carries no float dust into its label).
fn clean(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let p = 11 - x.abs().log10().floor() as i32;
    let m = 10f64.powi(p);
    (x * m).round() / m
}

/// The nice step (1, 2, 2.5 or 5 x 10^k) that cuts `span` into at most 20 bands and at least 8.
pub fn nice_step(span: f64) -> f64 {
    let span = span.abs().max(1e-12);
    let mut best = f64::NAN;
    let k0 = (span / 20.0).log10().floor() as i32 - 1;
    'out: for k in k0..k0 + 4 {
        for m in [1.0, 2.0, 2.5, 5.0] {
            let step = m * 10f64.powi(k);
            if span / step <= 20.0 + 1e-9 {
                best = step;
                break 'out;
            }
        }
    }
    best
}

/// Linear edges from `lo` to `hi` at a nice step (symmetric about zero when asked).
pub fn linear_edges(lo: f64, hi: f64, symmetric: bool, least: f64) -> Vec<f64> {
    let (mut lo, mut hi) = (lo, hi);
    if symmetric {
        let m = lo.abs().max(hi.abs());
        lo = -m;
        hi = m;
    }
    if !(hi - lo > least) {
        let mid = 0.5 * (lo + hi);
        lo = mid - 0.5 * least;
        hi = mid + 0.5 * least;
        if symmetric {
            lo = -0.5 * least;
            hi = 0.5 * least;
        }
    }
    let step = nice_step(hi - lo);
    let (a, b) = ((lo / step).floor() * step, (hi / step).ceil() * step);
    let (a, b) = if symmetric { let m = (-a).max(b); (-m, m) } else { (a, b) };
    range_step(a, b, step)
}

/// Log edges covering `lo..hi` (both over zero), with the mantissas a decade that give 8 to 24 bands.
pub fn log_edges(lo: f64, hi: f64) -> Vec<f64> {
    let lo = lo.max(1e-30);
    let hi = hi.max(lo * 10.0);
    let sets: [&[f64]; 5] = [
        &[1.0],
        &[1.0, 3.0],
        &[1.0, 2.0, 5.0],
        &[1.0, 1.5, 2.0, 3.0, 5.0, 7.0],
        &[1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0],
    ];
    let make = |set: &[f64]| -> Vec<f64> {
        let (d0, d1) = (lo.log10().floor() as i32, hi.log10().ceil() as i32);
        let mut all: Vec<f64> = Vec::new();
        for d in d0..=d1 {
            for m in set {
                all.push(clean(m * 10f64.powi(d)));
            }
        }
        let first = all.iter().rposition(|&e| e <= lo * (1.0 + 1e-12)).unwrap_or(0);
        let last = all.iter().position(|&e| e >= hi * (1.0 - 1e-12)).unwrap_or(all.len() - 1);
        all[first..=last].to_vec()
    };
    // The ladder whose band count is nearest 18 (a coarse ladder paints a level in a few flat blobs).
    let mut best: Option<Vec<f64>> = None;
    for set in sets {
        let e = make(set);
        let bands = e.len().saturating_sub(1) as i64;
        let better = best.as_ref().is_none_or(|b| (bands - 18).abs() < (b.len() as i64 - 19).abs());
        if better && bands <= 24 || best.is_none() {
            best = Some(e);
        }
    }
    best.unwrap()
}

/// The fixed scales, each from the renderer's own product table where it has one.
pub fn fixed_scale(style: FixedStyle, palette: Palette) -> DiscreteColorScale {
    match style {
        // The renderer's upper-air RH scale (plot_design relative_humidity_scale_for_selector, off the 2 m row).
        FixedStyle::Rh => palette_scale(weather_palette(palette), range_step(0.0, 100.0, 1.0), ExtendMode::Both, None),
        FixedStyle::Reflectivity => {
            rustwx_products::plot_design::reflectivity_dbz_scale_for(rustwx_render::active_radar_color_set())
        }
        FixedStyle::WaterLadder => palette_scale(weather_palette(palette), log_ladder(1e-3, 10.0), ExtendMode::Max, Some(1e-3)),
        FixedStyle::SoilTemperature => {
            palette_scale(weather_palette(palette), range_step(230.0, 330.0, 5.0), ExtendMode::Both, None)
        }
        FixedStyle::SoilMoisture => {
            palette_scale(weather_palette(palette), range_step(0.0, 0.5, 0.025), ExtendMode::Max, None)
        }
        FixedStyle::WindSpeed => palette_scale(weather_palette(palette), range_step(0.0, 200.0, 5.0), ExtendMode::Max, None),
        FixedStyle::Tke => palette_scale(
            weather_palette(palette),
            vec![0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0],
            ExtendMode::Max,
            Some(0.3),
        ),
    }
}

fn log_ladder(lo: f64, hi: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let (d0, d1) = (lo.log10().round() as i32, hi.log10().round() as i32);
    for d in d0..=d1 {
        for m in [1.0, 2.0, 5.0] {
            let e = clean(m * 10f64.powi(d));
            if e >= lo * (1.0 - 1e-9) && e <= hi * (1.0 + 1e-9) {
                out.push(e);
            }
        }
    }
    out
}

/// One style file: the product tiles' fill style JSON plus the level's own words.
/// A log field's bands (1-2-5 a decade) take the renderer's threshold legend (`LegendMode::Thresholds`: one listed
/// colour a band, equal bands on the bar, its precipitation scales' mode). THE BREAKAGE THIS PREVENTS: the default
/// mode samples the palette by value, so a 1e-3..10 g/kg ladder painted every cloud under 1 g/kg one pale colour
/// (contact sheet, F000 cloud water).
pub fn is_log_style(field: &LevelField) -> bool {
    matches!(
        field.style,
        StyleRule::Fixed(FixedStyle::WaterLadder) | StyleRule::Fixed(FixedStyle::Tke) | StyleRule::PerLevel { log: true, .. }
    )
}

pub fn style_json(field: &LevelField, scale: &DiscreteColorScale, label: &str, rule: &str, hours: &[u32], fin: bool) -> Value {
    let mut options = ColormapBuildOptions::default();
    let steps: Vec<f64> = scale.levels.windows(2).map(|w| w[1] - w[0]).collect();
    let uneven = steps.iter().cloned().fold(0.0, f64::max) > 1.01 * steps.iter().cloned().fold(f64::INFINITY, f64::min);
    if is_log_style(field) && uneven {
        options.legend.mode = rustwx_render::LegendMode::Thresholds;
    }
    let cmap = build_colormap(&ColorScale::Discrete(scale.clone()), options);
    let coder = Coder::band_masked(&cmap.levels, cmap.mask_below);
    let mut st = crate::sink::fill_style_for(field.units, None, &cmap, &coder);
    st["title"] = json!(field.name);
    st["label"] = json!(label);
    st["field"] = json!(field.id);
    st["rule"] = json!(rule);
    st["hoursUsed"] = json!(hours);
    st["final"] = json!(fin);
    // Every level field is continuous: its codes may be read between texels and between hours, as the product
    // styles' "value" says. THE BREAKAGE THIS PREVENTS: "step" made the globe read each 5 km texel as it is, and a
    // level drawn smooth showed 10 to 15 px square blocks and stair-stepped colour edges at the zooms a presenter uses.
    st["blend"] = json!("value");
    st
}

// ------------------------------------------------------------------------------------------------ the merge

/// What every whole hour said of one field.
#[derive(Default, Debug, Clone)]
pub struct FieldHours {
    pub hours: BTreeSet<u32>,
    /// level -> (lowest p0.5, highest p99.5) over the hours, of valued cells.
    pub range: BTreeMap<usize, (f64, f64)>,
    pub with_values: BTreeSet<usize>,
    pub nonzero: bool,
    pub levels: BTreeSet<usize>,
}

/// The whole hours of a run folder: markers that parse and whose stats are beside them.
pub fn whole_hours(root: &Path) -> BTreeMap<u32, (Value, Value)> {
    let mut out = BTreeMap::new();
    let Ok(dir) = std::fs::read_dir(root.join("levels").join("hours")) else { return out };
    for e in dir.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(stem) = name.strip_suffix(".json") else { continue };
        if name.starts_with('.') {
            continue;
        }
        let Ok(hour) = stem.parse::<u32>() else { continue };
        let (Some(marker), Some(stats)) =
            (read_json(&e.path()), read_json(&root.join("levels").join("stats").join(format!("{hour:03}.json"))))
        else {
            continue;
        };
        if marker.get("hour").and_then(Value::as_u64) != Some(u64::from(hour)) {
            continue;
        }
        out.insert(hour, (marker, stats));
    }
    out
}

pub fn merge_fields(hours: &BTreeMap<u32, (Value, Value)>) -> BTreeMap<String, FieldHours> {
    let mut out: BTreeMap<String, FieldHours> = BTreeMap::new();
    for (&hour, (marker, stats)) in hours {
        let Some(fields) = marker.get("fields").and_then(Value::as_object) else { continue };
        for (id, row) in fields {
            let into = out.entry(id.clone()).or_default();
            into.hours.insert(hour);
            if !row.get("zero").and_then(Value::as_bool).unwrap_or(false) {
                into.nonzero = true;
            }
            for l in row.get("levels").and_then(Value::as_array).into_iter().flatten() {
                if let Some(l) = l.as_u64() {
                    into.levels.insert(l as usize);
                }
            }
            for l in row.get("withValues").and_then(Value::as_array).into_iter().flatten() {
                if let Some(l) = l.as_u64() {
                    into.with_values.insert(l as usize);
                }
            }
            let Some(planes) = stats.pointer(&format!("/planes/{id}")).and_then(Value::as_object) else { continue };
            for (lk, s) in planes {
                let Ok(level) = lk.parse::<usize>() else { continue };
                let (Some(a), Some(b)) = (s.get("p005").and_then(Value::as_f64), s.get("p995").and_then(Value::as_f64)) else {
                    continue;
                };
                let e = into.range.entry(level).or_insert((f64::INFINITY, f64::NEG_INFINITY));
                e.0 = e.0.min(a);
                e.1 = e.1.max(b);
            }
        }
    }
    out
}

/// The per-level range of a field, each end widened to the widest of the levels within two of it.
pub fn smoothed_ranges(range: &BTreeMap<usize, (f64, f64)>) -> BTreeMap<usize, (f64, f64)> {
    let mut out = BTreeMap::new();
    for &k in range.keys() {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for j in k.saturating_sub(2)..=k + 2 {
            if let Some(&(a, b)) = range.get(&j) {
                lo = lo.min(a);
                hi = hi.max(b);
            }
        }
        out.insert(k, (lo, hi));
    }
    out
}

/// The scale a per-level style takes over `(lo, hi)`.
pub fn per_level_scale(field: &LevelField, symmetric: bool, log: bool, lo: f64, hi: f64) -> DiscreteColorScale {
    let pal = weather_palette(field.palette);
    if log {
        let floor = match field.coding {
            lv::Coding::Log10 { floor, .. } => floor,
            _ => 0.0,
        };
        let lo = if lo.is_finite() && lo > floor { lo } else { floor.max(1e-30) * 10.0 };
        let hi = if hi.is_finite() && hi > lo { hi } else { lo * 10.0 };
        // Under two decades a level is drawn on linear steps (pressure, density and the like vary by a few per cent
        // along a level, and a 1-2-5 ladder gave them one or two bands); over it, on the log ladder.
        if hi / lo < 100.0 {
            return palette_scale(pal, linear_edges(lo, hi, false, (hi - lo).max(lo * 1e-3) * 0.05), ExtendMode::Both, Some(floor));
        }
        return palette_scale(pal, log_edges(lo, hi), ExtendMode::Both, Some(floor));
    }
    let least = match field.coding {
        lv::Coding::Linear { step } => step * 20.0,
        _ => 1e-6,
    };
    let (lo, hi) = if lo.is_finite() && hi.is_finite() { (lo, hi) } else { (0.0, 0.0) };
    palette_scale(pal, linear_edges(lo, hi, symmetric, least), ExtendMode::Both, None)
}

// ------------------------------------------------------------------------------------------------ labels

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// "about 5.8 km" / "about 80 m" / "about 14 m": under 100 m to the metre (rounding level 1's 14 m to 10 m lost a
/// third of it), under 1 km to 10 m, else to 0.1 km.
pub fn height_words(z: f64) -> String {
    if z < 99.5 {
        format!("about {} m", z.round().max(0.0) as i64)
    } else if z < 1000.0 {
        format!("about {} m", ((z / 10.0).round() * 10.0).max(0.0) as i64)
    } else {
        format!("about {:.1} km", z / 1000.0)
    }
}

/// "about 493 hPa" at 100 hPa or more; under it, two significant figures ("about 21 hPa", "about 1.5 hPa").
pub fn pressure_words(p: f64) -> String {
    if p >= 99.5 {
        format!("about {} hPa", p.round() as i64)
    } else {
        let d = (1 - p.abs().log10().floor() as i32).max(0) as usize;
        let s = format!("{:.*}", d, p);
        format!("about {s} hPa")
    }
}

fn r(x: f64, d: i32) -> Value {
    if x.is_finite() {
        let m = 10f64.powi(d);
        json!((x * m).round() / m)
    } else {
        Value::Null
    }
}

/// Under this height a terrain-following level is labelled by its height above the ground; above it, by its height
/// over the sea (the note under the legend says which).
pub const GROUND_WORDS_BELOW_M: f64 = 1000.0;

/// How fully a surface follows the ground over land: 1 when its height above the ground there is its height over the
/// sea (it rides the terrain), 0 when its height above sea level is (it is flat). `(asl - sea) / (asl - agl)`, the
/// medians over land; None where the land is too low to tell.
pub fn follows_ground(sea: f64, agl: f64, asl: f64) -> Option<f64> {
    let ter = asl - agl;
    if !(sea.is_finite() && agl.is_finite() && asl.is_finite()) || ter < 10.0 {
        return None;
    }
    Some(((asl - sea) / ter).clamp(0.0, 1.0))
}

/// The grids block: each level's height over the sea, above the ground over land, its pressure, and its label.
pub fn grids_block(hours: &BTreeMap<u32, (Value, Value)>, n_full: usize, n_soil: usize) -> Value {
    let col = |path: &str, k: usize, i: usize| -> f64 {
        median(
            hours
                .values()
                .filter_map(|(_, s)| s.pointer(path)?.get(k)?.get(i)?.as_f64())
                .collect(),
        )
    };
    let full: Vec<Value> = (0..n_full)
        .map(|k| {
            let (z, land, asl) = (col("/grids/full/z", k, 0), col("/grids/full/z", k, 1), col("/grids/full/z", k, 2));
            let (p, p05, p95) = (col("/grids/full/pHPa", k, 0), col("/grids/full/pHPa", k, 1), col("/grids/full/pHPa", k, 2));
            let follows = follows_ground(z, land, asl);
            let tf = follows.is_some_and(|f| f >= 0.5);
            let place = if tf && z < GROUND_WORDS_BELOW_M { format!("{} above the ground", height_words(land)) } else { height_words(z) };
            json!({"k": k + 1, "zSeaM": r(z, 0), "zLandAglM": r(land, 0), "zLandAslM": r(asl, 0), "followsGround": follows.map_or(Value::Null, |f| r(f, 2)),
                   "terrainFollowing": tf, "pHPa": r(p, 2),
                   "pP05": r(p05, 2), "pP95": r(p95, 2),
                   "label": format!("Level {} of {n_full} · {place} · {}", k + 1, pressure_words(p))})
        })
        .collect();
    let fp: Vec<f64> = (0..n_full).map(|k| col("/grids/full/pHPa", k, 0)).collect();
    let half: Vec<Value> = (0..=n_full)
        .map(|k| {
            let (z, land, asl) = (col("/grids/interface/z", k, 0), col("/grids/interface/z", k, 1), col("/grids/interface/z", k, 2));
            // An interface's pressure: the geometric mean of the full levels either side (extended at the ends).
            let p = if k == 0 {
                fp[0] * (fp[0] / fp[1]).sqrt()
            } else if k == n_full {
                fp[n_full - 1] * (fp[n_full - 1] / fp[n_full - 2]).sqrt()
            } else {
                (fp[k - 1] * fp[k]).sqrt()
            };
            let follows = if k == 0 { Some(1.0) } else { follows_ground(z, land, asl) };
            let tf = follows.is_some_and(|f| f >= 0.5);
            let place = if k == 0 { "the ground".to_string() } else if tf && z < GROUND_WORDS_BELOW_M { format!("{} above the ground", height_words(land)) } else { height_words(z) };
            json!({"k": k + 1, "zSeaM": r(z, 0), "zLandAglM": r(land, 0), "zLandAslM": r(asl, 0), "followsGround": follows.map_or(Value::Null, |f| r(f, 2)),
                   "terrainFollowing": tf, "pHPa": r(p, 2),
                   "pFrom": "between the full levels either side",
                   "label": format!("Interface {} of {} · {place} · {}", k + 1, n_full + 1, pressure_words(p))})
        })
        .collect();
    // Each layer's depth below the ground, from the thicknesses the hour writer found (dzs, or the Noah layers).
    let soil_dz: Option<(Vec<f64>, String)> = hours.values().find_map(|(_, s)| {
        let g = s.pointer("/grids/soil")?;
        let dz: Vec<f64> = g.get("dzM")?.as_array()?.iter().filter_map(Value::as_f64).collect();
        (dz.len() == n_soil).then(|| (dz, g.get("from").and_then(Value::as_str).unwrap_or("").to_string()))
    });
    let soil: Vec<Value> = (1..=n_soil)
        .map(|k| match &soil_dz {
            Some((dz, _)) => {
                let top: f64 = dz[..k - 1].iter().sum();
                let bottom = top + dz[k - 1];
                json!({"k": k, "topM": r(top, 3), "bottomM": r(bottom, 3),
                       "label": format!("Soil layer {k} of {n_soil} · {} to {} cm below the ground",
                                        (top * 100.0).round() as i64, (bottom * 100.0).round() as i64)})
            }
            None => json!({"k": k, "label": format!("Soil layer {k} of {n_soil}")}),
        })
        .collect();
    json!({
        "full": {"name": "level", "count": n_full, "levels": full},
        "interface": {"name": "interface", "count": n_full + 1, "levels": half},
        "soil": {"name": "soil layer", "count": n_soil, "levels": soil, "depthsFrom": soil_dz.map(|(_, f)| f)},
        "note": "Heights over the sea; over land the lowest levels follow the ground.",
    })
}

// ------------------------------------------------------------------------------------------------ the index

pub struct IndexOptions {
    pub forecast_hours: Option<u32>,
    /// Caption facts from the run's own receipts (the caller reads them); merged over the mesh's.
    pub caption: Value,
    pub run_id: Option<String>,
    pub run_name: Option<String>,
}

/// Styles, the index and the manifest pointer for the run folder `root`. Returns the index.
pub fn write_index(root: &Path, opts: &IndexOptions) -> std::io::Result<Value> {
    let lroot = root.join("levels");
    let hours = whole_hours(root);
    let merged = merge_fields(&hours);
    let first = hours.values().next().map(|(m, _)| m.clone()).unwrap_or(Value::Null);
    let n_full = first.get("levels").and_then(Value::as_u64).unwrap_or(0) as usize;
    let n_soil = first.get("soilLevels").and_then(Value::as_u64).unwrap_or(0) as usize;
    let hour_list: Vec<u32> = hours.keys().copied().collect();
    let forecast_hours = opts.forecast_hours;
    let complete = forecast_hours.is_some_and(|f| (0..=f).all(|h| hours.contains_key(&h)));
    let mesh = read_json(&lroot.join("mesh.json")).unwrap_or(Value::Null);
    let cells_bytes = std::fs::read(root.join("cells.wcc")).unwrap_or_default();
    let cells_sha = if cells_bytes.is_empty() { None } else { Some(sha256_hex(&cells_bytes)) };
    let cells = first.get("cells").cloned().unwrap_or(Value::Null);

    let mut fields: Vec<Value> = Vec::new();
    let mut not_offered: Vec<Value> = Vec::new();
    let mut style_texts: Vec<u8> = Vec::new();
    for (order, f) in lv::LEVEL_FIELDS.iter().enumerate() {
        let Some(m) = merged.get(f.id) else { continue };
        if f.only_if_nonzero && !m.nonzero {
            not_offered.push(json!({"id": f.id, "why": format!("zero at every cell and level in every whole hour ({} hours)", m.hours.len())}));
            continue;
        }
        let count = match f.grid {
            Grid::Full => n_full,
            Grid::Interface => n_full + 1,
            Grid::Soil => n_soil,
        };
        let used: Vec<u32> = m.hours.iter().copied().collect();
        let is_wind = f.coding == lv::Coding::Wind;
        let style_tpl = if matches!(f.style, StyleRule::None) && !is_wind {
            Value::Null
        } else {
            json!(format!("levels/style/{}/{{L}}.json", f.id))
        };
        // Styles.
        match f.style {
            StyleRule::Fixed(fixed) => {
                let scale = fixed_scale(fixed, f.palette);
                let st = style_json(f, &scale, f.name, "fixed", &used, complete);
                let text = serde_json::to_vec(&st)?;
                let one = lroot.join("style").join(f.id).join("fixed.json");
                write_if_changed(&one, &text)?;
                style_texts.extend_from_slice(&text);
                for level in 1..=count {
                    let at = lroot.join("style").join(f.id).join(format!("{level:03}.json"));
                    let same = already_linked(&at, &one);
                    if !same {
                        let _ = std::fs::remove_file(&at);
                        if std::fs::hard_link(&one, &at).is_err() {
                            std::fs::write(&at, &text)?;
                        }
                    }
                }
            }
            StyleRule::PerLevel { symmetric, log } => {
                let ranges = smoothed_ranges(&m.range);
                for level in 1..=count {
                    let (lo, hi) = ranges.get(&level).copied().unwrap_or((f64::NAN, f64::NAN));
                    let scale = per_level_scale(f, symmetric, log, lo, hi);
                    let st = style_json(f, &scale, f.name, "per-level", &used, complete);
                    let text = serde_json::to_vec(&st)?;
                    write_if_changed(&lroot.join("style").join(f.id).join(format!("{level:03}.json")), &text)?;
                    style_texts.extend_from_slice(&text);
                }
            }
            StyleRule::None if is_wind => {
                // The hidden wind plane: the globe's barb style, the one every product's `~wind.json` carries (the
                // renderer's WindBarbStyle with the products' one-pixel white halo), so a level field draws its barbs.
                let b = rustwx_render::WindBarbStyle { halo_width: 1, ..Default::default() };
                let hex = |c: rustwx_render::Rgba| format!("{:02x}{:02x}{:02x}{:02x}", c.r, c.g, c.b, c.a);
                let st = json!({
                    "kind": "wind", "label": "Wind", "coding": Coder::Wind.to_json(), "blend": "value", "units": f.units,
                    "title": f.name, "field": f.id, "rule": "fixed", "hoursUsed": used, "final": complete,
                    "barb": {"spacingPx": b.spacing_px, "lengthPx": b.length_px, "color": hex(b.color.into()), "halo": hex(b.halo_color.into()),
                             "haloWidth": b.halo_width, "width": b.width, "arrows": false},
                });
                let text = serde_json::to_vec(&st)?;
                let one = lroot.join("style").join(f.id).join("fixed.json");
                write_if_changed(&one, &text)?;
                style_texts.extend_from_slice(&text);
                for level in 1..=count {
                    let at = lroot.join("style").join(f.id).join(format!("{level:03}.json"));
                    let same = already_linked(&at, &one);
                    if !same {
                        let _ = std::fs::remove_file(&at);
                        if std::fs::hard_link(&one, &at).is_err() {
                            std::fs::write(&at, &text)?;
                        }
                    }
                }
            }
            StyleRule::None => {}
        }
        let with = &m.with_values;
        let lwv = match (with.iter().next(), with.iter().next_back()) {
            (Some(a), Some(b)) => json!([a, b]),
            _ => Value::Null,
        };
        let partial = m.levels.len() < count;
        // Each level's valued cells and largest value at every whole hour, so the page can say a level holds nothing
        // at the hour shown (a level of cloud water with no cloud drew an empty globe with no word why).
        let valued_path = if f.coding == lv::Coding::Wind {
            Value::Null
        } else {
            let mut per_level = serde_json::Map::new();
            for level in 1..=count {
                let key = format!("{level:03}");
                let row: Vec<Value> = hours
                    .iter()
                    .map(|(h, (_, s))| match s.pointer(&format!("/planes/{}/{key}", f.id)) {
                        Some(p) => json!([h, p.get("valued").cloned().unwrap_or(Value::Null), p.get("max").cloned().unwrap_or(Value::Null)]),
                        None => json!([h, Value::Null, Value::Null]),
                    })
                    .collect();
                per_level.insert(level.to_string(), Value::Array(row));
            }
            let doc = json!({"schema": "woof-wxlevels-valued/1", "field": f.id, "cells": cells, "rows": "[hour, valued cells, largest value]", "levels": per_level});
            write_if_changed(&lroot.join(f.id).join("valued.json"), serde_json::to_string(&doc)?.as_bytes())?;
            json!(format!("levels/{}/valued.json", f.id))
        };
        let mut row = json!({
            "id": f.id, "name": f.name, "units": f.units, "family": f.family, "grid": f.grid.name(),
            "kind": if f.coding == lv::Coding::Wind { "wind" } else { "fill" },
            "source": f.source_text, "error": f.error,
            "plane": format!("levels/{}/{{L}}/{{H}}.wcp", f.id), "style": style_tpl,
            "styleRule": match f.style { StyleRule::Fixed(_) => "fixed", StyleRule::PerLevel { .. } => "per-level", StyleRule::None => "none" },
            "levelsWithValues": lwv, "levelsWithValuesCount": with.len(),
            "barbs": f.barbs, "hidden": f.hidden, "demo": f.demo, "order": order + 1,
            "hours": used, "valued": valued_path,
        });
        if partial {
            row["levelsPresent"] = json!(m.levels.iter().collect::<Vec<_>>());
        }
        fields.push(row);
    }
    let grids = grids_block(&hours, n_full, n_soil);
    let default_level = grids
        .pointer("/full/levels")
        .and_then(Value::as_array)
        .and_then(|ls| {
            ls.iter()
                .filter_map(|l| Some((l.get("k")?.as_u64()?, l.get("pHPa")?.as_f64()?)))
                .min_by(|a, b| (a.1 - 500.0).abs().partial_cmp(&(b.1 - 500.0).abs()).unwrap())
        })
        .map(|(k, _)| k);
    let top_km = grids
        .pointer("/interface/levels")
        .and_then(Value::as_array)
        .and_then(|l| l.last())
        .and_then(|l| l.get("zSeaM"))
        .and_then(Value::as_f64)
        .map(|z| (z / 100.0).round() / 10.0);
    let start = first.get("start").and_then(Value::as_str).map(|s| format!("{s}Z"));
    let mut caption = json!({"meshKm": mesh.get("meshKm"), "cells": cells, "levels": n_full, "topKm": top_km,
                             "start": start, "from": ["mesh", "levels/hours"]});
    if let Some(obj) = opts.caption.as_object() {
        for (k, v) in obj {
            if !v.is_null() {
                caption[k] = v.clone();
            }
        }
    }
    if let Some(fh) = forecast_hours {
        caption["forecastHours"] = json!(fh);
    }
    let style_word = sha256_hex(&style_texts)[..16].to_string();
    let total: u64 = hours.values().filter_map(|(m, _)| m.get("bytes").and_then(Value::as_u64)).sum();
    let writers: BTreeSet<String> = hours
        .values()
        .filter_map(|(m, _)| m.pointer("/writer/rw_mpas_levels").and_then(Value::as_str).map(str::to_string))
        .collect();
    let own = std::env::current_exe().ok().and_then(|p| std::fs::read(p).ok()).map(|b| sha256_hex(&b)).unwrap_or_default();
    let index = json!({
        "schema": INDEX_SCHEMA, "cells": cells, "order": "cells.wcc", "cellsSha256": cells_sha,
        "hours": hour_list, "hoursWhole": hour_list, "forecastHours": forecast_hours, "complete": complete,
        "styleWord": style_word, "stylesFrom": hour_list, "stylesFinal": complete,
        "grids": grids, "fields": fields, "notOffered": not_offered,
        "defaultField": "temperature", "defaultLevel": default_level,
        "caption": caption, "bytes": total,
        "writer": {"rw_mpas_levels": writers.into_iter().collect::<Vec<_>>(), "rw_wxtiles": own, "table": lv::TABLE_VERSION},
    });
    write_if_changed(&lroot.join("index.json"), serde_json::to_string_pretty(&index)?.as_bytes())?;
    write_manifest_pointer(root, &index, opts)?;
    Ok(index)
}

/// The run manifest's one new key, `"levels": "levels/index.json"`; a folder with no manifest yet gets one with no
/// product planes, whose hours are the levels' whole hours.
pub fn write_manifest_pointer(root: &Path, index: &Value, opts: &IndexOptions) -> std::io::Result<()> {
    let path = root.join("manifest.json");
    let mut m = read_json(&path).unwrap_or(Value::Null);
    if !m.is_object() {
        let start = index.pointer("/caption/start").cloned().unwrap_or(Value::Null);
        m = json!({
            "schema": "woof-wxtiles/1",
            "run": {"schema": "gpuwm-hex.tiles-run/v1", "id": opts.run_id, "name": opts.run_name, "start": start,
                    "route": "hex", "routeName": "Hex mesh", "meshCells": true, "cellValues": "cells", "cells": "cells.wcc",
                    "mesh": {"cells": index.get("cells")}, "forecastHours": index.get("forecastHours"),
                    "complete": index.get("complete")},
            "hours": index.get("hoursWhole"), "hoursWhole": index.get("hoursWhole"),
            "pyramid": {"scheme": "cube-equiangular", "tile": 256, "faces": "x+ x- y+ y- z+ z-; right x up = normal; see cube.rs"},
            "planes": {}, "products": [], "bytes": 0,
        });
    } else if m.get("planes").and_then(Value::as_object).is_some_and(|p| p.is_empty()) {
        // Still a levels-only folder: its hours follow the levels.
        m["hours"] = index.get("hoursWhole").cloned().unwrap_or(Value::Null);
        m["hoursWhole"] = m["hours"].clone();
        m["run"]["forecastHours"] = index.get("forecastHours").cloned().unwrap_or(Value::Null);
        m["run"]["complete"] = index.get("complete").cloned().unwrap_or(Value::Null);
    }
    m["levels"] = json!("levels/index.json");
    // Beside the levels, each named only where it stands (as gpuwm-hex store_tiles.levels_pointer names them): the
    // column companion cross sections and native soundings read, and the mesh's neighbour file a path walks. A merge
    // of products rewrote this manifest through here and dropped both keys the Python side had written.
    for (key, rel) in [("columns", "columns/index.json"), ("cellsNeighbours", "cells.wcn")] {
        if root.join(rel).is_file() {
            m[key] = json!(rel);
        } else if let Some(o) = m.as_object_mut() {
            o.remove(key);
        }
    }
    write_if_changed(&path, serde_json::to_string(&m)?.as_bytes())?;
    Ok(())
}

/// The value a level plane holds at one position of the cell file (for checking a readout).
pub fn probe(root: &Path, field: &str, level: usize, hour: u32, position: usize) -> Result<(u16, f64, Value), String> {
    let path: PathBuf = lv::plane_path(root, field, level, hour);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (header, codes) = lv::read_wcp(&bytes).map_err(|e| e.to_string())?;
    let code = *codes.get(position).ok_or("position past the plane")?;
    let coding = lv::PlaneCoding::from_json(&header["coding"]).ok_or("no coding")?;
    Ok((code, coding.decode(code), header))
}


// ------------------------------------------------------------------------------------------------ the contact sheet

/// What a contact sheet shows: `fields` x `levels` panels at `hour`, over `region` (lon0, lon1, lat0, lat1).
pub struct SheetSpec {
    pub fields: Vec<String>,
    pub levels: Vec<usize>,
    pub hours: Vec<u32>,
    pub panel_width: u32,
    pub region: [f64; 4],
    /// Each cell ring scaled about its centre by this (above 1 closes the sub-pixel gaps a whole-Earth panel's
    /// polygon fill leaves between 20 km cells; 1 at a zoom where a cell is several pixels).
    pub dilate: f64,
}

fn hex_rgba(s: &str) -> rustwx_render::Rgba {
    let v = u32::from_str_radix(s, 16).unwrap_or(0);
    rustwx_render::Rgba { r: (v >> 24) as u8, g: (v >> 16) as u8, b: (v >> 8) as u8, a: v as u8 }
}

/// The colour a style gives a value: its band, under/over past the ends, nothing under its mask or for no value.
pub fn style_color(style: &Value, v: f64) -> rustwx_render::Rgba {
    let none = rustwx_render::Rgba { r: 0, g: 0, b: 0, a: 0 };
    if !v.is_finite() {
        return none;
    }
    if style.get("maskBelow").and_then(Value::as_f64).is_some_and(|m| v < m) {
        return none;
    }
    let edges: Vec<f64> = style.get("edges").and_then(|e| serde_json::from_value(e.clone()).ok()).unwrap_or_default();
    let colors: Vec<String> = style.get("colors").and_then(|e| serde_json::from_value(e.clone()).ok()).unwrap_or_default();
    if edges.len() < 2 || colors.is_empty() {
        return none;
    }
    if v < edges[0] {
        return style.get("under").and_then(Value::as_str).map(hex_rgba).unwrap_or(none);
    }
    if v >= edges[edges.len() - 1] {
        return style.get("over").and_then(Value::as_str).map(hex_rgba).unwrap_or(none);
    }
    let i = edges.partition_point(|e| *e <= v).saturating_sub(1).min(colors.len() - 1);
    hex_rgba(&colors[i])
}

/// A contact sheet drawn from the level planes themselves with the renderer's mesh-cell path
/// (`rustwx_render::mesh_cells::draw_mesh_cells_pixels`), each panel coloured by its own style file.
pub fn contact_sheet(root: &Path, mesh: &Path, spec: &SheetSpec, out: &Path) -> Result<Value, String> {
    use rayon::prelude::*;
    let e = |x: rw_mpas::keep::KeepError| x.to_string();
    let wcc = std::fs::read(root.join("cells.wcc")).map_err(|x| x.to_string())?;
    let ids = lv::wcc_ids(&wcc).map_err(e)?;
    let m = lv::Frame::open(mesh).map_err(e)?;
    let mesh_ids = m.read_ids().map_err(e)?;
    let order = lv::cell_order(&wcc, &mesh_ids).map_err(e)?;
    let lat_v = m.read_f64("latVertex").map_err(e)?;
    let lon_v = m.read_f64("lonVertex").map_err(e)?;
    let lat_c = m.read_f64("latCell").map_err(e)?;
    let lon_c = m.read_f64("lonCell").map_err(e)?;
    let voc = m.read_f64("verticesOnCell").map_err(e)?;
    let noc = m.read_f64("nEdgesOnCell").map_err(e)?;
    let max_e = voc.len() / ids.len();
    let deg = 180.0 / std::f64::consts::PI;
    let [x0, x1, y0, y1] = spec.region;
    let w = spec.panel_width as f64;
    let h = (w * (y1 - y0) / (x1 - x0)).round();
    // Each position's ring in panel pixels (the ring unwrapped about its own centre), None outside the region.
    let rings: Vec<Option<Vec<(f64, f64)>>> = order
        .par_iter()
        .map(|&c| {
            let c = c as usize;
            let (clat, mut clon) = (lat_c[c] * deg, lon_c[c] * deg);
            if clon > 180.0 {
                clon -= 360.0;
            }
            if clat < y0 - 1.0 || clat > y1 + 1.0 || clon < x0 - 1.0 || clon > x1 + 1.0 {
                return None;
            }
            let n = noc[c] as usize;
            let mut ring = Vec::with_capacity(n);
            for j in 0..n {
                let v = voc[c * max_e + j] as usize - 1;
                let (mut la, mut lo) = (lat_v[v] * deg, lon_v[v] * deg);
                while lo - clon > 180.0 {
                    lo -= 360.0;
                }
                while lo - clon < -180.0 {
                    lo += 360.0;
                }
                la = clat + (la - clat) * spec.dilate;
                lo = clon + (lo - clon) * spec.dilate;
                ring.push(((lo - x0) / (x1 - x0) * w, (y1 - la) / (y1 - y0) * h));
            }
            Some(ring)
        })
        .collect();
    let keep: Vec<usize> = (0..rings.len()).filter(|&p| rings[p].is_some()).collect();
    let kept_rings: Vec<Vec<(f64, f64)>> = keep.iter().map(|&p| rings[p].clone().unwrap()).collect();
    let cols = spec.levels.len() as u32;
    let rows = (spec.fields.len() * spec.hours.len()) as u32;
    let (pw, ph, top) = (spec.panel_width, h as u32, 22u32);
    let mut sheet = rustwx_render::RgbaImage::from_pixel(cols * pw, rows * (ph + top), image::Rgba([24, 26, 30, 255]));
    let style_mesh = rustwx_render::MeshDrawStyle {
        edge: rustwx_render::Rgba { r: 0, g: 0, b: 0, a: 0 },
        edge_width_px: 0.0,
        draw_edges: false,
        empty: rustwx_render::Rgba { r: 0, g: 0, b: 0, a: 0 },
    };
    let mut notes = Vec::new();
    let mut row = 0u32;
    for field in &spec.fields {
        for &hour in &spec.hours {
            for (col, &level) in spec.levels.iter().enumerate() {
                let (x, y) = (col as u32 * pw, row * (ph + top));
                let path = lv::plane_path(root, field, level, hour);
                let Ok(bytes) = std::fs::read(&path) else {
                    notes.push(json!({"field": field, "level": level, "hour": hour, "missing": true}));
                    continue;
                };
                let (header, codes) = lv::read_wcp(&bytes).map_err(e)?;
                let coding = lv::PlaneCoding::from_json(&header["coding"]).ok_or("no coding")?;
                let style = read_json(&root.join("levels").join("style").join(field).join(format!("{level:03}.json")))
                    .ok_or(format!("no style for {field} {level}"))?;
                let colors: Vec<rustwx_render::Rgba> =
                    keep.par_iter().map(|&p| style_color(&style, coding.decode(codes[p]))).collect();
                let mut panel = rustwx_render::RgbaImage::from_pixel(pw, ph, image::Rgba([40, 44, 52, 255]));
                rustwx_render::mesh_cells::draw_mesh_cells_pixels(&mut panel, &kept_rings, &colors, style_mesh, None);
                image::imageops::overlay(&mut sheet, &panel, x as i64, (y + top) as i64);
                let label = format!("{} L{level} +{hour}h", style.get("title").and_then(Value::as_str).unwrap_or(field));
                rustwx_render::draw_text(&mut sheet, &label, x as i32 + 6, y as i32 + 4, rustwx_render::Rgba { r: 235, g: 235, b: 235, a: 255 }, 1);
                let blank = colors.iter().filter(|c| c.a == 0).count();
                notes.push(json!({"field": field, "level": level, "hour": hour, "cellsDrawn": keep.len(), "clearOrNoValue": blank,
                                  "min": header.get("min"), "max": header.get("max"), "legend": [style["legendEdges"].get(0), style["legendEdges"].as_array().and_then(|a| a.last())]}));
            }
            row += 1;
        }
    }
    sheet.save(out).map_err(|x| x.to_string())?;
    Ok(json!({"out": out.display().to_string(), "panels": notes, "panelPx": [pw, ph], "dilate": spec.dilate}))
}


/// True when `at` is already a hard link of `one` (same inode on the same device), so a level's style file is not
/// rewritten every hour. Off Unix it answers false and the link is made again, which writes the same bytes; the
/// Unix-only metadata stays behind its cfg so the Windows build of this crate compiles.
#[cfg(unix)]
fn already_linked(at: &std::path::Path, one: &std::path::Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(at).ok().zip(std::fs::metadata(one).ok()).is_some_and(|(a, b)| a.ino() == b.ino() && a.dev() == b.dev())
}

#[cfg(not(unix))]
fn already_linked(_at: &std::path::Path, _one: &std::path::Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wind_codes_are_the_globes() {
        for u in -320..=320 {
            let (u, v) = (u as f32 * 0.937, (u as f32 * 0.41).sin() * 150.0);
            assert_eq!(lv::encode_wind(u, v), Coder::encode_wind(u, v), "{u} {v}");
        }
        assert_eq!(lv::encode_wind(f32::NAN, 1.0), Coder::encode_wind(f32::NAN, 1.0));
    }

    #[test]
    fn nice_edges() {
        let e = linear_edges(201.3, 288.7, false, 1.0);
        assert!(e[0] <= 201.3 && *e.last().unwrap() >= 288.7);
        assert!((8..=21).contains(&(e.len() - 1)), "{e:?}");
        let s = linear_edges(-31.0, 12.0, true, 1.0);
        assert_eq!(s[0], -s[s.len() - 1]);
        let l = log_edges(3.2e-4, 7.5);
        assert!(l[0] <= 3.2e-4 && *l.last().unwrap() >= 7.5 && (8..=24).contains(&(l.len() - 1)), "{l:?}");
        assert_eq!(pressure_words(493.2), "about 493 hPa");
        assert_eq!(pressure_words(21.3), "about 21 hPa");
        assert_eq!(pressure_words(1.52), "about 1.5 hPa");
        assert_eq!(height_words(77.5), "about 78 m");
        assert_eq!(height_words(14.2), "about 14 m");
        assert_eq!(height_words(43.6), "about 44 m");
        assert_eq!(height_words(312.0), "about 310 m");
        assert_eq!(height_words(5803.0), "about 5.8 km");
    }

    fn hour_files(root: &Path, hour: u32, lo: f64, hi: f64) {
        let marker = json!({"hour": hour, "start": "2026-11-25T12:00:00", "cells": 3, "levels": 2, "soilLevels": 0,
            "bytes": 10, "fields": {"temperature": {"grid": "full", "levels": [1, 2], "zero": false, "withValues": [1, 2]},
                                    "gwd_u_tendency": {"grid": "full", "levels": [1, 2], "zero": true, "withValues": [1, 2]}}});
        let s = |a: f64, b: f64| json!({"p005": a, "p995": b, "valued": 3});
        let stats = json!({"hour": hour, "planes": {"temperature": {"001": s(lo, hi), "002": s(lo - 10.0, hi - 10.0)},
                                                    "gwd_u_tendency": {"001": s(0.0, 0.0), "002": s(0.0, 0.0)}},
            "grids": {"full": {"pHPa": [[1000.0, 990.0, 1010.0], [500.0, 490.0, 510.0]], "z": [[14.0, 14.0, 314.0], [5800.0, 5600.0, 5900.0]]},
                      "interface": {"z": [[0.0, 0.0, 300.0], [30.0, 30.0, 330.0], [11000.0, 10700.0, 11000.0]]}}});
        std::fs::create_dir_all(root.join("levels/hours")).unwrap();
        std::fs::create_dir_all(root.join("levels/stats")).unwrap();
        std::fs::write(root.join(format!("levels/stats/{hour:03}.json")), stats.to_string()).unwrap();
        std::fs::write(root.join(format!("levels/hours/{hour:03}.json")), marker.to_string()).unwrap();
    }

    /// The barbs over a level field need the hidden wind plane's style (the page draws no barbs without one, and the
    /// 20 km run's wind-speed levels showed none): the wind row names a style, shaped as a product's `~wind.json`.
    #[test]
    fn the_wind_plane_has_the_globes_barb_style() {
        let root = std::env::temp_dir().join(format!("wxlevels-wind-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        hour_files(&root, 0, 250.0, 260.0);
        let marker = root.join("levels/hours/000.json");
        let mut m: Value = serde_json::from_slice(&std::fs::read(&marker).unwrap()).unwrap();
        m["fields"]["wind"] = json!({"grid": "full", "levels": [1, 2], "zero": false, "withValues": [1, 2]});
        std::fs::write(&marker, m.to_string()).unwrap();
        let opts = IndexOptions { forecast_hours: Some(0), caption: json!({}), run_id: None, run_name: None };
        let index = write_index(&root, &opts).unwrap();
        let row = index["fields"].as_array().unwrap().iter().find(|f| f["id"] == "wind").cloned().expect("wind row");
        assert_eq!(row["kind"], "wind");
        assert_eq!(row["style"], "levels/style/wind/{L}.json");
        let st: Value = serde_json::from_slice(&std::fs::read(root.join("levels/style/wind/002.json")).unwrap()).unwrap();
        assert_eq!(st["kind"], "wind");
        assert_eq!(st["coding"], Coder::Wind.to_json());
        assert_eq!(st["barb"]["color"], "000000ff");
        assert_eq!(st["barb"]["haloWidth"], 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The look of the 20 km run: blocky smooth levels (a "step" blend), a temperature climb that cycled hues, a jet
    /// no stronger in colour than the surface wind, and a globe painted the top TKE colour by the scheme's start value.
    #[test]
    fn level_styles_are_continuous_one_way_and_fixed_where_a_colour_must_mean_one_value() {
        let t = lv::field("temperature").unwrap();
        let scale = per_level_scale(t, false, false, 204.0, 244.0);
        let st = style_json(t, &scale, t.name, "per-level", &[0], true);
        assert_eq!(st["blend"], "value");
        // No anchor of the temperature palette stands for two temperatures.
        for id in ["temperature", "theta"] {
            let anchors = rustwx_render::weather::weather_palette(weather_palette(lv::field(id).unwrap().palette));
            let mut seen: Vec<String> = anchors.iter().map(|c| format!("{c:?}")).collect();
            let n = seen.len();
            seen.sort();
            seen.dedup();
            assert_eq!(seen.len(), n, "{id}: a colour repeats in its palette");
        }
        // Wind speed: one ladder at every level.
        let ws = lv::field("wind_speed").unwrap();
        let StyleRule::Fixed(fixed) = ws.style else { panic!("wind speed is fixed") };
        let s = fixed_scale(fixed, ws.palette);
        let band = |v: f64| s.levels.partition_point(|e| *e <= v);
        assert!(s.levels[0] <= 0.0 && *s.levels.last().unwrap() >= 200.0);
        assert_ne!(band(40.0), band(160.0));
        // TKE: the 0.2 m2/s2 start value is under the ladder's clear edge.
        let tke = lv::field("tke").unwrap();
        let StyleRule::Fixed(fx) = tke.style else { panic!("tke is fixed") };
        let s = fixed_scale(fx, tke.palette);
        assert!(s.mask_below.is_some_and(|m| m > 0.2 + 1e-6));
    }

    #[test]
    fn soil_layers_state_their_depth() {
        let root = std::env::temp_dir().join(format!("wxlevels-soil-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        hour_files(&root, 0, 250.0, 260.0);
        let stats_at = root.join("levels/stats/000.json");
        let mut s: Value = serde_json::from_slice(&std::fs::read(&stats_at).unwrap()).unwrap();
        s["grids"]["soil"] = json!({"dzM": [0.1, 0.3, 0.6, 1.0], "from": "dzs of the history"});
        std::fs::write(&stats_at, s.to_string()).unwrap();
        let hours = whole_hours(&root);
        let g = grids_block(&hours, 2, 4);
        assert_eq!(g["soil"]["levels"][0]["label"], "Soil layer 1 of 4 · 0 to 10 cm below the ground");
        assert_eq!(g["soil"]["levels"][3]["label"], "Soil layer 4 of 4 · 100 to 200 cm below the ground");
        assert_eq!(g["soil"]["depthsFrom"], "dzs of the history");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The first-frame defect of 26 Nov: a style made from the first hour alone. Two hours with different ranges:
    /// the style covers both, and only whole hours (a marker) count.
    #[test]
    fn a_style_covers_every_whole_hour_and_a_killed_hour_is_not_listed() {
        let root = std::env::temp_dir().join(format!("wxlevels-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        hour_files(&root, 0, 250.0, 260.0);
        hour_files(&root, 1, 230.0, 300.0);
        // A killed hour: stats written, no marker.
        std::fs::write(root.join("levels/stats/002.json"), json!({"planes": {"temperature": {"001": {"p005": 100.0, "p995": 400.0}}}}).to_string()).unwrap();
        let opts = IndexOptions { forecast_hours: Some(2), caption: json!({}), run_id: None, run_name: None };
        let index = write_index(&root, &opts).unwrap();
        assert_eq!(index["hoursWhole"], json!([0, 1]));
        assert_eq!(index["complete"], json!(false));
        let st: Value = serde_json::from_slice(&std::fs::read(root.join("levels/style/temperature/001.json")).unwrap()).unwrap();
        let edges: Vec<f64> = serde_json::from_value(st["legendEdges"].clone()).unwrap();
        assert!(edges[0] <= 220.0 + 1e-9, "the lower level within two widens the range: {edges:?}");
        assert!(*edges.last().unwrap() >= 300.0, "the second hour's top is covered: {edges:?}");
        assert!(edges[0] > 100.0, "the killed hour is not read");
        assert_eq!(st["hoursUsed"], json!([0, 1]));
        // The zero tendency is not offered, and says why.
        assert!(index["fields"].as_array().unwrap().iter().all(|f| f["id"] != "gwd_u_tendency"));
        assert_eq!(index["notOffered"][0]["id"], "gwd_u_tendency");
        assert_eq!(index["grids"]["full"]["levels"][1]["label"], "Level 2 of 2 · about 5.8 km · about 500 hPa");
        assert_eq!(index["grids"]["full"]["levels"][0]["label"], "Level 1 of 2 · about 14 m above the ground · about 1000 hPa");
        assert_eq!(index["grids"]["full"]["levels"][1]["terrainFollowing"], false);
        // Each level's valued cells and largest value at every whole hour, for the page's "nothing at this level".
        assert_eq!(index["fields"][0]["valued"], "levels/temperature/valued.json");
        let v: Value = serde_json::from_slice(&std::fs::read(root.join("levels/temperature/valued.json")).unwrap()).unwrap();
        assert_eq!(v["levels"]["1"], json!([[0, 3, Value::Null], [1, 3, Value::Null]]));
        assert_eq!(index["defaultLevel"], 2);
        let m: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(m["levels"], "levels/index.json");
        assert_eq!(m["hoursWhole"], json!([0, 1]));
        // no columns and no neighbour file here: neither key is named
        assert!(m.get("columns").is_none() && m.get("cellsNeighbours").is_none());
        std::fs::create_dir_all(root.join("columns")).unwrap();
        std::fs::write(root.join("columns/index.json"), b"{}").unwrap();
        std::fs::write(root.join("cells.wcn"), b"WCN1").unwrap();
        write_manifest_pointer(&root, &index, &opts).unwrap();
        let m: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(m["columns"], "columns/index.json");
        assert_eq!(m["cellsNeighbours"], "cells.wcn");
        let _ = std::fs::remove_dir_all(&root);
    }
}
