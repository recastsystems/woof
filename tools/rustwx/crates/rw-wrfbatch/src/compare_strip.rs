//! `rw_compare --strip`: the observations, the references and the run side by side as one picture.
//!
//! A comparison sheet (`--reference` without `--strip`) puts finished panels next to each other, each with its own
//! header and its own colour bar. A strip is one map sheet: every map of the product on the run's own grid, at one
//! size, on one colour scale, with ONE bar for all of them and nothing written on a map. Each map's name and facts
//! (its start and lead, or its observation time, the message it was read from, its source) stand over it, on as many
//! rows as they need: a narrow domain's maps carry the whole source line and licence credit.
//!
//! ```text
//! rw_compare ... --reference mrms,hrrr --strip [--strip-shape auto|row|column] WRFOUT ...
//! ```
//!
//! The maps read observations first, then the forecast references, then the run. `auto` lays them in a row, or in a
//! column when the domain is so wide that a row would be a thin band (`LayoutTable::plan_strip_for`); the bar goes under a
//! strip that is wide overall and beside one that is tall.
//!
//! A reference with no such product (MRMS has no 2 m temperature) is left out of that product's strip, named on
//! stdout (`LEFT_OUT`) and in the record beside the picture, so one command draws reflectivity against radar and
//! temperature against the forecast reference. The record (`<strip>.json`) also carries each map's place on the
//! finished picture and its projection (`rustwx.panel-georeference/v1`), so a point can be put on any of the maps.
use super::*;
use rustwx_render::{LayoutTable, SizeClass, StripCaption, StripShape};

/// One map of the strip before it is drawn.
struct StripMap {
    /// `observation`, `reference` or `run`: the panel's role, and the theme's product key.
    role: &'static str,
    caption: StripCaption,
    values: Vec<f32>,
    /// The map's own unobserved cells, filled flat grey.
    unobserved: Option<Vec<bool>>,
    record: serde_json::Value,
}

/// The chosen references that carry `spec`, observations first and each kind in the caller's order, and a line for
/// each one that does not.
pub(super) fn servers(
    chosen: &[String], forecasts: &[ReferenceSpec], spec: &ProductSpec,
) -> Result<(Vec<String>, Vec<String>), String> {
    let observations = comparison_observations::specifications()?;
    let (mut observed, mut forecast, mut left_out) = (Vec::new(), Vec::new(), Vec::new());
    for name in chosen {
        if let Some(row) = observations.iter().find(|row| &row.name == name) {
            if row.products.iter().any(|product| product.product == spec.name) {
                observed.push(name.clone());
            } else {
                left_out.push(format!("{name}\t{} has no {} product", row.label, spec.title.to_lowercase()));
            }
        } else if let Some(row) = forecasts.iter().find(|row| row.name == name) {
            if reference_serves(row, spec) {
                forecast.push(name.clone());
            } else {
                left_out.push(format!("{name}\t{} has no {} product", row.label, spec.title.to_lowercase()));
            }
        }
    }
    observed.extend(forecast);
    Ok((observed, left_out))
}

/// Whether a plane has anything its scale draws.
fn draws_something(values: &[f32], floor: Option<f64>) -> bool {
    values.iter().any(|value| value.is_finite() && floor.is_none_or(|floor| f64::from(*value) >= floor))
}

/// A reference's facts as its sheet panel states them, without the source file's name (the record keeps it).
fn reference_facts(reference: &ReferencePanel) -> Vec<String> {
    let file = reference.receipt["file"].as_str().unwrap_or_default();
    reference
        .subtitle
        .split(" | ")
        .filter(|fact| !fact.is_empty() && (file.is_empty() || *fact != file))
        .map(str::to_string)
        .chain(std::iter::once(format!("source: {}", reference.source_label)))
        .collect()
}

/// Draw one product's strip and write it with its record.
#[allow(clippy::too_many_arguments)]
pub(super) fn render(
    args: &Args,
    shape: StripShape,
    chosen: &[String],
    left_out: &[String],
    spec: &ProductSpec,
    frame: &Frame,
    times: SheetTimes,
    domain_token: &str,
    domain_label: Option<&str>,
    geometry: (&[f32], &[f32], Option<&GridProjection>, usize, usize),
    style: SheetStyle,
    run_values: Vec<f32>,
    references: Vec<ReferencePanel>,
) -> Result<PathBuf, String> {
    let (lat, lon, projection, ny, nx) = geometry;
    let theme = rustwx_render::active_theme();
    let floor = style.scale.resolved_discrete().mask_below;
    let coverage: Option<Vec<bool>> = references.iter().find_map(|reference| reference.no_coverage.clone());

    let mut maps: Vec<StripMap> = references
        .into_iter()
        .map(|reference| StripMap {
            role: if reference.receipt["kind"] == "observation" { "observation" } else { "reference" },
            caption: StripCaption { name: reference.label.clone(), facts: reference_facts(&reference) },
            record: reference.receipt,
            // A forecast reference's grid can end inside the run's: those cells are no forecast of nothing.
            unobserved: reference.no_coverage
                .or_else(|| (reference.matched.missing > 0).then(|| coverage::mask_from_nan(&reference.values))),
            values: reference.values,
        })
        .collect();
    let uncovered = maps.iter().any(|map| map.unobserved.as_ref().is_some_and(|cells| cells.iter().any(|cell| *cell)));
    maps.push(StripMap {
        role: "run",
        caption: StripCaption {
            name: args.run_label.clone(),
            facts: vec![times.run_subtitle(), args.run_source_subtitle.clone()],
        },
        values: run_values,
        unobserved: None,
        record: serde_json::json!({"name": "run", "label": args.run_label, "kind": "run", "file": frame.file,
            "init": times.run_init.to_rfc3339(), "lead_seconds": times.run_lead_seconds,
            "source_label": args.source_label}),
    });

    let aspect = rw_wrfbatch::panel::planned_aspect(lat, lon, projection, ny, nx)?;
    // The captions first: the canvas holds as many rows as the longest one needs.
    let mut captions = Vec::with_capacity(maps.len());
    let mut notes = Vec::with_capacity(maps.len());
    for map in &mut maps {
        let drawn = draws_something(&map.values, floor);
        let marks = match (args.stations.as_deref(), spec.station_quantity) {
            (Some(path), Some(quantity)) if map.role != "observation" => {
                Some(station_marks(path, quantity, times.valid, geometry, &map.values, &style, false)?)
            }
            _ => None,
        };
        let dots = marks.as_ref().and_then(|marks| marks.value_layers.first()).map_or(0, |layer| layer.points.len());
        let mut caption = std::mem::take(&mut map.caption);
        if !drawn {
            // A map with nothing to draw says so over the map: a blank one reads as a failed panel.
            caption.facts.insert(0, "nothing to draw at this time".into());
        }
        if dots > 0 {
            caption.facts.insert(1.min(caption.facts.len()), format!("dots: {dots} stations observed"));
        }
        captions.push(caption);
        notes.push((drawn, marks, dots));
    }
    let strip = LayoutTable::builtin().plan_strip_for(&captions, aspect, shape, SizeClass::Standard, 1.0);
    let mut members = Vec::with_capacity(maps.len());
    let mut records = Vec::with_capacity(maps.len());
    for (index, (map, (drawn, marks, dots))) in maps.into_iter().zip(notes).enumerate() {
        let caption = &captions[index];
        let draw = match (&map.unobserved, &coverage) {
            (Some(own), _) => CoverageDraw::Fill(own),
            (None, Some(sheet)) => CoverageDraw::Outline(sheet),
            (None, None) => CoverageDraw::None,
        };
        let name = if map.role == "run" { "run".to_string() } else { format!("reference{index}") };
        let member = with_panel_request(
            PanelFrame {
                geometry,
                width: strip.sheet.member.canvas_w,
                height: strip.sheet.member.canvas_h,
                slug: spec.slug,
                style: &style,
                scratch: &args.store_root,
            },
            &theme,
            &name,
            PanelText { title: String::new(), left: String::new(), right: String::new() },
            map.values,
            style.scale.clone(),
            style.cbar_tick_step,
            style.legend,
            &style.contour_levels,
            marks.as_ref(),
            draw,
            |request, unobserved| rw_wrfbatch::panel::sheet_member(request, unobserved, strip.sheet.member),
        )?;
        members.push(member);
        let mut record = map.record;
        record["role"] = serde_json::json!(map.role);
        record["caption"] = serde_json::json!({"name": caption.name, "facts": caption.facts});
        record["draws_something"] = serde_json::json!(drawn);
        record["station_dots"] = serde_json::json!(dots);
        records.push(record);
    }

    let mut facts = vec![format!("Valid {}", hour_label(times.valid)), times.run_lead_label()];
    if let Some(label) = domain_label {
        facts.push(label.to_string());
    }
    if uncovered {
        facts.push(NO_COVERAGE_LEGEND.to_string());
    }
    let left = facts.join(" | ");
    let drawn = rustwx_render::render_strip(
        &strip,
        members,
        &captions,
        rustwx_render::SheetHeader {
            title: Some(spec.title),
            units: Some(&style.display_units),
            subtitle_left: Some(&left),
            ..Default::default()
        },
    )
    .map_err(|error| format!("draw the strip: {error}"))?;

    let stem = format!(
        "{}_strip_{}_{}_{}_{}",
        safe_component(&args.run_label, "run"),
        chosen.join("_"),
        spec.slug,
        times.stem_token(),
        safe_component(domain_token, "native_grid")
    );
    let path = match args.layout {
        Layout::Nested => layout_path(
            &args.out_dir,
            domain_token,
            &format!("strip_{}_{}", chosen.join("_"), spec.slug),
            &times.valid.format("%Y-%m-%d").to_string(),
            &stem,
        ),
        Layout::Flat => args.out_dir.join(format!("{stem}.png")),
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    rustwx_render::save_rgba_png_profile_with_options(
        &drawn.image,
        &path,
        &PngWriteOptions { compression: PngCompressionMode::default() },
    )
    .map_err(|error| format!("write {}: {error}", path.display()))?;
    if let Some(flat) = &args.flat_dir {
        std::fs::create_dir_all(flat).map_err(|error| error.to_string())?;
        copy_flat_sheet(&path, &flat.join(format!("{stem}.png")))?;
    }

    for ((record, georeference), cell) in records.iter_mut().zip(&drawn.georeferences).zip(&strip.sheet.cells) {
        record["map_px"] = serde_json::json!([cell.x, cell.y, cell.w, cell.h]);
        record["georeference"] = serde_json::to_value(georeference).map_err(|error| error.to_string())?;
    }
    let maps_px: f64 = strip.sheet.cells.iter().map(|cell| f64::from(cell.w) * f64::from(cell.h)).sum();
    let canvas = (drawn.image.width(), drawn.image.height());
    let receipt = serde_json::json!({
        "schema": "gpuwm.compare-strip.v1", "product": spec.name, "slug": spec.slug, "title": spec.title,
        "display_units": style.display_units, "valid": times.valid.to_rfc3339(), "domain": domain_token,
        "run_frame": frame.file, "run_grid": {"ny": ny, "nx": nx}, "maps": records,
        "left_out": left_out.iter().map(|line| line.split_once('\t').unwrap_or((line.as_str(), "")))
            .map(|(name, reason)| serde_json::json!({"name": name, "reason": reason})).collect::<Vec<_>>(),
        "image_px": [canvas.0, canvas.1], "rows": strip.sheet.rows, "columns": strip.sheet.columns,
        "bar_side": strip.sheet.bar_side, "map_fill": maps_px / (f64::from(canvas.0) * f64::from(canvas.1)),
        "strip": path,
    });
    std::fs::write(
        path.with_extension("json"),
        serde_json::to_vec_pretty(&receipt).map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("write {}: {error}", path.with_extension("json").display()))?;
    Ok(path)
}
