//! A section's colours, made once a run from the Rust renderer's own tables, and the sounding renderer's colours.
//!
//! A section spans every level, so the globe's per-level styles cannot colour it. Each column field gets
//! `columns/style/<field>.json` (levels up to 20 km, the section's default top) and `<field>-45km.json` (every level,
//! for the 45 km top): the level planes' own style JSON (`rw_wxtiles::levels::style_json`, `fill_style_for` inside),
//! over the range of every whole hour's p0.5 and p99.5 of every level in that height (the rule the globe's per-level
//! styles follow, taken over levels too). Fields with a fixed style (relative humidity, reflectivity, the five water
//! fields) take the globe's own fixed style, so a section and the globe colour them alike. Two section fields are
//! made from u and v: wind speed (kt, on the level table's wind palette) and the across-section wind (kt, the
//! renderer's diverging palette, symmetric about zero). Potential temperature's file also lists its contour values:
//! every 2 K to 350 K, 5 K to 500 K, 25 K above.
//!
//! `columns/sounding-style.json` holds `sharppyrs::skewt::SkewTStyle::default()` and the hodograph's height bands
//! (`sharppyrs::panels::hodo::TRACE_COLORS`, made `pub` for this; VENDOR.md).

use std::path::Path;

use rw_mpas::keep::levels::{self as lv, LevelField, StyleRule, KT_PER_MS};
use rw_wxtiles::levels::{fixed_scale, merge_fields, per_level_scale, style_json, whole_hours};
use serde_json::{json, Value};

use crate::write::{levels_index, write_atomic};
use crate::{fail, Result, COLUMN_FIELDS};

/// The section's default top, m.
pub const TOP_M: f64 = 20_000.0;

/// The levels (1-based) whose median height over the sea is at or under `top_m`, on a grid of the levels index.
fn levels_under(levels: &Value, grid: &str, top_m: f64) -> Vec<usize> {
    levels
        .pointer(&format!("/grids/{grid}/levels"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|l| {
                    let k = l.get("k")?.as_u64()? as usize;
                    let z = l.get("zSeaM").and_then(Value::as_f64).unwrap_or(0.0);
                    (z <= top_m).then_some(k)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Potential-temperature contour values, K.
pub fn theta_contours() -> Vec<f64> {
    let mut v: Vec<f64> = (125..=175).map(|i| f64::from(i) * 2.0).collect(); // 250..350 by 2
    v.extend((71..=100).map(|i| f64::from(i) * 5.0)); // 355..500 by 5
    v.extend((21..=120).map(|i| f64::from(i) * 25.0)); // 525..3000 by 25
    v
}

/// The across-section wind's row: the u row's palette and symmetric rule, in knots.
fn across_row() -> LevelField {
    LevelField {
        id: "across_wind",
        name: "Across-section wind",
        units: "kt",
        source_text: "derived from the model's cell-centre winds and the path's direction",
        scale: KT_PER_MS,
        ..*lv::field("u").expect("the level table has u")
    }
}

/// Write every section style. Returns the files written.
pub fn write_styles(root: &Path) -> Result<Value> {
    let levels = levels_index(root)?;
    let hours = whole_hours(root);
    if hours.is_empty() {
        return fail("no hour of the level planes is whole: no section style is made");
    }
    let merged = merge_fields(&hours);
    let used: Vec<u32> = hours.keys().copied().collect();
    let fin = levels.get("stylesFinal").and_then(Value::as_bool).unwrap_or(false);
    let mut written = Vec::new();
    let ids: Vec<&str> = COLUMN_FIELDS.iter().copied().chain(["wind_speed", "across_wind"]).collect();
    for id in ids {
        let row = if id == "across_wind" { across_row() } else { *lv::field(id).ok_or_else(|| crate::ColumnsError(format!("no row {id}")))? };
        let grid = row.grid.name();
        for (suffix, top) in [("", TOP_M), ("-45km", f64::INFINITY)] {
            let under = levels_under(&levels, grid, top);
            let label = if top.is_finite() { "Every level up to 20 km" } else { "Every level" };
            let scale = match row.style {
                StyleRule::Fixed(f) => fixed_scale(f, row.palette),
                StyleRule::PerLevel { symmetric, log } => {
                    let source = if id == "across_wind" { "wind_speed" } else { id };
                    let Some(fh) = merged.get(source) else {
                        return fail(format!("the level stats hold no {source}"));
                    };
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for k in &under {
                        if let Some(&(a, b)) = fh.range.get(k) {
                            lo = lo.min(a);
                            hi = hi.max(b);
                        }
                    }
                    if id == "across_wind" {
                        // As strong across the path as the wind gets, either way.
                        let m = hi.abs().max(lo.abs());
                        (lo, hi) = (-m, m);
                    }
                    per_level_scale(&row, symmetric, log, lo, hi)
                }
                StyleRule::None => continue,
            };
            let rule = match row.style {
                StyleRule::Fixed(_) => "fixed",
                _ => "section",
            };
            let mut st = style_json(&row, &scale, label, rule, &used, fin);
            st["levelsUsed"] = json!(under.first().zip(under.last()).map(|(a, b)| [*a, *b]));
            st["topKm"] = if top.is_finite() { json!(top / 1000.0) } else { Value::Null };
            if id == "theta" {
                st["contours"] = json!(theta_contours());
            }
            if id == "wind_speed" || id == "across_wind" {
                st["fromColumns"] = json!(if id == "wind_speed" {
                    "hypot(u, v) * 1.9438445"
                } else {
                    "(v sin b - u cos b) * 1.9438445, b the path's bearing at the cell"
                });
            }
            let rel = format!("columns/style/{id}{suffix}.json");
            write_atomic(&root.join(&rel), &serde_json::to_vec(&st)?)?;
            written.push(rel);
        }
    }
    let sounding = sounding_style();
    write_atomic(&root.join("columns/sounding-style.json"), &serde_json::to_vec_pretty(&sounding)?)?;
    written.push("columns/sounding-style.json".into());
    Ok(json!({"written": written, "hoursUsed": used, "final": fin}))
}

fn rgba(c: egui::Color32) -> Value {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    json!(format!("#{r:02X}{g:02X}{b:02X}{a:02X}"))
}

/// The sounding renderer's colours, `#RRGGBBAA`.
pub fn sounding_style() -> Value {
    let s = sharppyrs::skewt::SkewTStyle::default();
    json!({
        "from": "sharppyrs SkewTStyle::default() and panels::hodo::TRACE_COLORS (the site's sounding renderer)",
        "background": rgba(s.bg_color), "foreground": rgba(s.fg_color),
        "isotherm": rgba(s.isotherm_color), "isothermHgz": rgba(s.isotherm_hgz_color),
        "dryAdiabat": rgba(s.adiab_color), "mixingRatio": rgba(s.mixr_color),
        "temperature": rgba(s.temp_color), "dewpoint": rgba(s.dewp_color), "wetBulb": rgba(s.wetbulb_color),
        "effectiveLayer": rgba(s.eff_layer_color), "height": rgba(s.hgt_color),
        "lcl": rgba(s.lcl_mkr_color), "lfc": rgba(s.lfc_mkr_color), "el": rgba(s.el_mkr_color),
        "capeFill": rgba(s.cape_fill_color), "cinFill": rgba(s.cin_fill_color),
        "omegaUp": rgba(s.omega_up_color), "omegaDown": rgba(s.omega_down_color),
        "hodograph": {
            "bandsM": [[0, 500], [500, 3000], [3000, 6000], [6000, 9000], [9000, 12000]],
            "colors": sharppyrs::panels::hodo::TRACE_COLORS.iter().map(|c| rgba(*c)).collect::<Vec<_>>(),
            "above": "the height above the lowest level",
        },
    })
}
