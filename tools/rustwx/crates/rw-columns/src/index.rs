//! `columns/index.json`, schema `woof-wxcolumns/1` (the site's `section/contracts.ts` `ColumnsIndex`), written again
//! after every whole hour. It lists only hours whose marker is there and whose files are whole, so a killed hour is
//! never listed.

use std::path::Path;

use serde_json::{json, Value};

use crate::write::{field_grid, levels_index, read_json, whole_hours, write_atomic};
use crate::{fail, Result, BLOCK_CELLS, INDEX_SCHEMA, SCHEME, ZGRID_FILE};

/// Write the index of a run folder's columns. `wasm`: the sounding module to carry with the run (copied into
/// `columns/static/` by its sha256).
pub fn write_index(root: &Path, wasm: Option<&Path>) -> Result<Value> {
    let levels = levels_index(root)?;
    let whole = whole_hours(root);
    let Some((_, first)) = whole.first() else {
        return fail("no hour of columns is whole yet: no index is written");
    };
    let sha = first.get("cellsSha256").and_then(Value::as_str).unwrap_or_default().to_string();
    if whole.iter().any(|(_, m)| m.get("cellsSha256").and_then(Value::as_str) != Some(sha.as_str())) {
        return fail("the whole hours of columns were written for different cell files");
    }
    if levels.get("cellsSha256").and_then(Value::as_str) != Some(sha.as_str()) {
        return fail("the columns were written for another cell file than the level planes'");
    }
    // A field is listed when every whole hour holds it.
    let ids: Vec<String> = first
        .get("fields")
        .and_then(Value::as_object)
        .map(|f| f.keys().cloned().collect())
        .unwrap_or_default();
    let ids: Vec<String> = crate::COLUMN_FIELDS
        .iter()
        .map(|s| s.to_string())
        .chain(ids.iter().filter(|id| !crate::COLUMN_FIELDS.contains(&id.as_str())).cloned())
        .filter(|id| whole.iter().all(|(_, m)| m.pointer(&format!("/fields/{id}")).is_some()))
        .collect();
    let mut fields = Vec::new();
    for id in &ids {
        let (grid, count) = field_grid(&levels, id)?;
        let row = levels
            .get("fields")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().find(|f| f.get("id").and_then(Value::as_str) == Some(id.as_str())))
            .cloned()
            .unwrap_or(Value::Null);
        let style = format!("columns/style/{id}.json");
        fields.push(json!({
            "id": id, "grid": grid, "levels": count, "file": format!("columns/{id}/{{H}}.wcx"),
            "name": row.get("name"), "units": row.get("units"),
            "style": if root.join(&style).exists() { Value::from(style) } else { Value::Null },
        }));
    }
    let zgrid = read_json(&root.join("columns").join("static").join("zgrid.json"));
    let Some(zgrid) = zgrid.filter(|_| root.join(ZGRID_FILE).exists()) else {
        return fail("the run's interface heights are not written yet (rw_mpas_columns heights)");
    };
    let sounding = match wasm {
        Some(p) => {
            let bytes = std::fs::read(p)?;
            let sha = crate::read::sha256_hex(&bytes);
            let rel = format!("columns/static/rw-columns-{}.wasm", &sha[..8]);
            write_atomic(&root.join(&rel), &bytes)?;
            json!({"wasm": rel, "sha256": sha})
        }
        None => read_json(&root.join("columns").join("index.json"))
            .and_then(|old| old.get("sounding").cloned())
            .filter(|s| s.get("wasm").and_then(Value::as_str).is_some_and(|w| root.join(w).exists()))
            .unwrap_or(Value::Null),
    };
    // Every hour the level planes will have, and the whole ones of the columns.
    let hours = levels.get("hours").cloned().unwrap_or(json!([]));
    let hours_whole: Vec<u32> = whole.iter().map(|(h, _)| *h).collect();
    let bytes: u64 = whole.iter().filter_map(|(_, m)| m.get("bytes").and_then(Value::as_u64)).sum::<u64>()
        + zgrid.get("bytes").and_then(Value::as_u64).unwrap_or(0);
    let styles: Vec<String> = ids
        .iter()
        .map(String::as_str)
        .chain(["wind_speed", "across_wind"])
        .filter(|id| root.join(format!("columns/style/{id}.json")).exists())
        .map(str::to_string)
        .collect();
    let forecast = levels.get("forecastHours").cloned().unwrap_or(Value::Null);
    let index = json!({
        "schema": INDEX_SCHEMA,
        "cells": levels.get("cells"),
        "cellsSha256": sha,
        "order": "cells.wcc",
        "block": BLOCK_CELLS,
        "scheme": SCHEME,
        "hours": hours,
        "hoursWhole": hours_whole,
        "forecastHours": forecast,
        "complete": forecast.as_u64().is_some_and(|f| (0..=f as u32).all(|h| hours_whole.contains(&h))),
        "fields": fields,
        "static": {
            "zgrid": ZGRID_FILE,
            "zgridCoding": crate::heights::ZGRID_CODING.to_json(),
            "fzm": zgrid.get("fzm"), "fzp": zgrid.get("fzp"), "topM": zgrid.get("topM"),
            "groundMinM": zgrid.get("groundMinM"), "groundMaxM": zgrid.get("groundMaxM"),
            "fullLevelHeight": "the mean of the level's two interfaces",
            "wFull": "w at full level k is the mean of interfaces k and k+1 (fzm and fzp are the model's interface weights)",
        },
        "presets": "columns/presets/{H}.json",
        "presetsHours": (0..=200u32).filter(|h| root.join(format!("columns/presets/{h:03}.json")).exists()).collect::<Vec<_>>(),
        "styles": {"fields": styles, "file": "columns/style/{F}.json", "top45": "columns/style/{F}-45km.json",
                   "sounding": if root.join("columns/sounding-style.json").exists() { Value::from("columns/sounding-style.json") } else { Value::Null }},
        "sounding": sounding,
        "derived": {
            "wind_speed": {"name": "Wind speed", "units": "kt", "from": ["u", "v"], "formula": "hypot(u, v) * 1.9438445"},
            "across_wind": {"name": "Across-section wind", "units": "kt", "from": ["u", "v"],
                            "formula": "(v sin b - u cos b) * 1.9438445, b the path's bearing at the cell (degrees clockwise from north, the way the path runs)",
                            "sign": "positive to the left of the way the path runs: into the page of a section drawn with its start on the left"},
        },
        "caption": levels.get("caption"),
        "bytes": bytes,
        "writer": {"rw_mpas_columns": first.pointer("/writer/rw_mpas_columns")},
    });
    write_atomic(&root.join("columns").join("index.json"), &serde_json::to_vec_pretty(&index)?)?;
    Ok(index)
}
