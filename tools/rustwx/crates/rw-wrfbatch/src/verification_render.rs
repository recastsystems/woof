//! Production Rust maps and a native per-hour scorecard.

use crate::station_overlay::{scalar_dots, StationDot};
use crate::verification::{
    mapped_fields, Artifact, VerificationReceipt, VerificationRequest, RADAR_QUANTITIES,
    STATION_QUANTITIES,
};
use crate::verification_io::{ArmData, GridData, RadarData};
use rustwx_core::{CanonicalField, FieldSelector, ModelId};
use rustwx_render::{Color, ContourLayer, ContourLinePattern, PngWriteOptions, RgbaImage};
use std::path::Path;

fn save(image: &RgbaImage, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let temporary = path.with_file_name(format!(
        ".{}.partial.png",
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("verification")
    ));
    rustwx_render::save_rgba_png_profile_with_options(
        image,
        &temporary,
        &PngWriteOptions::default(),
    )
    .map_err(|e| e.to_string())?;
    #[cfg(windows)]
    if path.is_file() {
        std::fs::remove_file(path).map_err(|e| e.to_string())?;
    }
    std::fs::rename(&temporary, path).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn scorecard(receipt: &VerificationReceipt, path: &Path) -> Result<(), String> {
    let labels = receipt
        .stations
        .first()
        .map(|s| s.arms.iter().map(|a| a.label.clone()).collect::<Vec<_>>())
        .or_else(|| {
            receipt
                .radar
                .first()
                .map(|s| s.arms.iter().map(|a| a.label.clone()).collect())
        })
        .or_else(|| receipt.grid_errors.first().map(|s| s.arms.iter().map(|a| a.label.clone()).collect()))
        .unwrap_or_default();
    let (label_width, arm_width) = if receipt.grid_errors.is_empty() { (450, 330) } else { (740, 480) };
    let width = label_width + 30 + labels.len() as u32 * arm_width;
    let height = 252 + (receipt.stations.len() + receipt.radar.len()) as u32 * 48
        + if receipt.grid_errors.is_empty() { 0 } else { 60 + receipt.grid_errors.len() as u32 * 48 };
    let background = Color::rgba(245, 247, 250, 255);
    let ink = Color::rgba(23, 35, 52, 255);
    let muted = Color::rgba(75, 89, 106, 255);
    let green = Color::rgba(17, 111, 74, 255);
    let mut image = RgbaImage::from_pixel(
        width,
        height,
        image::Rgba([background.r, background.g, background.b, 255]),
    );
    let text = |img: &mut RgbaImage, t: &str, x: i32, y: i32, c: Color| {
        rustwx_render::draw_text_line(img, t, x, y, c, 2)
    };
    text(&mut image, "Observation verification", 28, 24, ink);
    text(
        &mut image,
        &format!(
            "Valid {} UTC | {}",
            receipt.valid_time.trim_end_matches('Z'),
            receipt.domain
        ),
        28,
        58,
        muted,
    );
    text(
        &mut image,
        "Stations: raw T2; bias / RMSE / count",
        28,
        106,
        ink,
    );
    for (i, label) in labels.iter().enumerate() {
        text(&mut image, label, label_width as i32 + i as i32 * arm_width as i32, 106, ink);
    }
    let mut y = 146;
    for row in &receipt.stations {
        let title = STATION_QUANTITIES
            .iter()
            .find(|(q, _, _)| *q == row.quantity)
            .map(|(_, t, _)| *t)
            .unwrap_or(&row.quantity);
        text(&mut image, &format!("{title} ({})", row.units), 28, y, ink);
        for (i, a) in row.arms.iter().enumerate() {
            let line = match (a.bias, a.rmse) {
                (Some(b), Some(r)) => format!(
                    "{b:+.3} / {r:.4} / {}{}",
                    a.count,
                    if row.winner.as_deref() == Some(&a.label) {
                        " *"
                    } else {
                        ""
                    }
                ),
                _ => format!("missing / missing / {}", a.count),
            };
            text(
                &mut image,
                &line,
                label_width as i32 + i as i32 * arm_width as i32,
                y,
                if row.winner.as_deref() == Some(&a.label) {
                    green
                } else {
                    ink
                },
            );
        }
        y += 48;
    }
    y += 12;
    text(
        &mut image,
        "Gridded observations: FSS / paired neighbourhood count",
        28,
        y,
        ink,
    );
    y += 42;
    for row in &receipt.radar {
        let prefix = RADAR_QUANTITIES.iter().find(|(q,_,_,_)|*q==row.quantity)
            .map(|(_,title,_,_)|*title).unwrap_or(&row.quantity);
        text(
            &mut image,
            &format!(
                "{prefix} >= {:.0} {} | {:.1}x{:.1} km",
                row.threshold, row.units, row.actual_width_km, row.actual_height_km
            ),
            28,
            y,
            ink,
        );
        for (i, a) in row.arms.iter().enumerate() {
            let line = if row.status == "no-observed-events" {
                format!("no observed events / {}", a.count)
            } else {
                match a.fss {
                    Some(s) => format!(
                        "{s:.4} / {}{}",
                        a.count,
                        if row.winner.as_deref() == Some(&a.label) {
                            " *"
                        } else {
                            ""
                        }
                    ),
                    None => format!("missing / {}", a.count),
                }
            };
            text(
                &mut image,
                &line,
                label_width as i32 + i as i32 * arm_width as i32,
                y,
                if row.winner.as_deref() == Some(&a.label) {
                    green
                } else {
                    muted
                },
            );
        }
        y += 48;
    }
    if !receipt.grid_errors.is_empty() {
        y += 12;
        text(&mut image, "Gridded errors: bias / RMSE / MAE / paired cells", 28, y, ink);
        y += 42;
        for row in &receipt.grid_errors {
            let title = RADAR_QUANTITIES.iter().find(|(q,_,_,_)|*q==row.quantity)
                .map(|(_,t,_,_)|*t).unwrap_or(&row.quantity);
            let units = match row.floor {
                Some(f) => format!("{}, below {f:.0} as {f:.0}", row.units),
                None => row.units.clone(),
            };
            text(&mut image, &format!("{title} ({units})"), 28, y, ink);
            for (i,a) in row.arms.iter().enumerate() {
                let line = if a.count > 0 {
                    let n=a.count as f64;
                    format!("{:+.2} / {:.2} / {:.2} / {}", a.sum_error/n,
                        (a.sum_squared_error/n).sqrt(), a.sum_absolute_error/n, a.count)
                } else { "missing / missing / missing / 0".into() };
                text(&mut image, &line, label_width as i32+i as i32*arm_width as i32, y, ink);
            }
            y += 48;
        }
    }
    text(
        &mut image,
        "* Unrounded scores choose winners; wind is speed; ties and no-event rows have no winner",
        28,
        height as i32 - 42,
        muted,
    );
    save(&image, path)
}

fn style(quantity: &str) -> Result<rustwx_products::viewer::StoreVariableStyle, String> {
    let (selector, units) = match quantity {
        "temperature_2m" => (
            FieldSelector::height_agl(CanonicalField::Temperature, 2),
            "K",
        ),
        "dewpoint_2m" => (FieldSelector::height_agl(CanonicalField::Dewpoint, 2), "K"),
        "wind_speed_10m" => (
            FieldSelector::height_agl(CanonicalField::WindSpeed, 10),
            "m/s",
        ),
        "wind_gust_10m" => (FieldSelector::height_agl(CanonicalField::WindGust,10),"m/s"),
        "composite_reflectivity" => (
            FieldSelector::entire_atmosphere(CanonicalField::CompositeReflectivity),
            "dBZ",
        ),
        "precipitation_1h" => (
            FieldSelector::surface(CanonicalField::TotalPrecipitation),
            "mm",
        ),
        "ivt_full_column" => (FieldSelector::entire_atmosphere(CanonicalField::FullColumnIvtMagnitude), "kg m-1 s-1"),
        "ivt_eastward_full_column" => (FieldSelector::entire_atmosphere(CanonicalField::FullColumnIvtEastward), "kg m-1 s-1"),
        "ivt_northward_full_column" => (FieldSelector::entire_atmosphere(CanonicalField::FullColumnIvtNorthward), "kg m-1 s-1"),
        "integrated_water_vapour" => (FieldSelector::entire_atmosphere(CanonicalField::IntegratedWaterVapour), "kg m-2"),
        _ => return Err(format!("no production style metadata for {quantity}")),
    };
    rustwx_products::viewer::operational_style_for_store_variable(
        if quantity == "precipitation_1h" {
            "apcp_1h"
        } else {
            quantity
        },
        &serde_json::to_value(selector).map_err(|e| e.to_string())?,
        units,
        ModelId::WrfGdex,
    )
    .ok_or_else(|| format!("no production colour table for {quantity}"))
}

pub fn map_sheets(
    request: &VerificationRequest,
    receipt: &VerificationReceipt,
    arms: &[ArmData],
    radars: &[RadarData],
) -> Result<Vec<Artifact>, String> {
    let Some(root) = &request.out_root else {
        return Ok(Vec::new());
    };
    let Some(grid) = arms.first().and_then(|a| a.grid.as_ref()) else {
        return Ok(Vec::new());
    };
    // Units by place, as the forecast's own maps of this grid are drawn.
    let _units = rustwx_products::plot_design::enter_unit_system(
        rustwx_products::plot_design::UnitSystem::for_points(&grid.lat, &grid.lon));
    let day = &request.valid_time[..10];
    let stamp = request.valid_time.replace(['-', ':', 'T', 'Z'], "");
    let domain = crate::panel::safe_component(&request.domain, "native_grid");
    let products = STATION_QUANTITIES
        .iter()
        .map(|(q, t, _)| (*q, *t))
        .chain(RADAR_QUANTITIES.iter().map(|(q, t, _, _)| (*q, *t)))
        .chain(std::iter::once(("wind_gust_10m","10 m wind gust")));
    let mut artifacts = Vec::new();
    for (quantity, title) in products {
        if !arms
            .iter()
            .all(|a| a.grid.is_some() && a.fields.contains_key(quantity))
        {
            continue;
        }
        rustwx_products::plot_design::name_unit_pair(
            &format!("verify_{}", crate::panel::safe_component(title, "field")),
            rustwx_products::plot_design::unit_pair_drawn(|| style(quantity).ok().map(|style| style.display_units)));
        let style = style(quantity)?;
        let folder = root
            .join(&domain)
            .join(format!("verify_{quantity}"))
            .join(day);
        std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
        let mut images = Vec::new();
        let mut panel_paths = Vec::new();
        let mut unit_rows = Vec::new();
        let mut rows: Vec<(String, Vec<f64>, Option<usize>, String)> = Vec::new();
        for (i, a) in arms.iter().enumerate() {
            rows.push((
                a.label.clone(),
                mapped_fields(grid, a.grid.as_ref().unwrap(), &a.fields[quantity])?,
                Some(i),
                request.valid_time.trim_end_matches('Z').to_string(),
            ));
        }
        let mut coverage = None;
        if let Some(r) = radars.iter().find(|r| r.quantity == quantity) {
            let observed = r
                .valid
                .iter()
                .map(|&ok| if ok { 1.0 } else { 0.0 })
                .collect::<Vec<_>>();
            coverage = coverage_edge(&mapped_fields(grid, &r.grid, &observed)?);
            let masked = r
                .values
                .iter()
                .zip(&r.valid)
                .map(|(&v, &ok)| if ok { v } else { f64::NAN })
                .collect::<Vec<_>>();
            let label = r.provenance["source"]
                .as_str()
                .unwrap_or("observed")
                .to_uppercase();
            let offset = (crate::verification::parse_time(&r.valid_time)?
                - crate::verification::parse_time(&request.valid_time)?)
            .num_seconds();
            rows.push((
                label,
                mapped_fields(grid, &r.grid, &masked)?,
                None,
                format!(
                    "{} UTC | offset {offset:+} s",
                    r.valid_time.trim_end_matches('Z')
                ),
            ));
        }
        for (i, (label, values, arm_index, valid_label)) in rows.into_iter().enumerate() {
            let raw_range = finite_range(values.iter().copied());
            let display_range = finite_range(
                values
                    .iter()
                    .map(|&value| f64::from(style.convert.apply(value as f32))),
            );
            unit_rows.push(serde_json::json!({"label":label,"valid_time":valid_label,"canonical_range":raw_range,"display_range":display_range}));
            let path = folder.join(format!(".panel-{stamp}-{i}.png"));
            let dots: Vec<_> = receipt
                .station_samples
                .iter()
                .filter_map(|s| {
                    if !crate::verification::observation_valid_at(request,quantity,&serde_json::to_value(&s.observation.values).ok()?,&s.observation.observation_time).ok()? {
                        return None;
                    }
                    let observed = *s.observation.values.get(quantity)?;
                    if !s.forecast.iter().all(|f| f.values.contains_key(quantity)) {
                        return None;
                    }
                    let forecast =
                        arm_index.and_then(|j| s.forecast[j].values.get(quantity).copied());
                    if forecast.is_none() {
                        return None;
                    }
                    Some(StationDot {
                        latitude: s.observation.latitude,
                        longitude: s.observation.longitude,
                        observed: f64::from(style.convert.apply(observed as f32)),
                        forecast: forecast.map(|v| f64::from(style.convert.apply(v as f32))),
                    })
                })
                .collect();
            let overlays =
                scalar_dots(&dots, &style.display_units, request.station_mode == "error")?;
            render_one(
                grid,
                values,
                &label,
                title,
                request,
                &style,
                Some(&overlays),
                &path,
                &valid_label,
                coverage.as_ref(),
            )?;
            let decoded = image::open(&path).map_err(|e| e.to_string())?.to_rgba8();
            images.push(decoded);
            panel_paths.push(path);
        }
        let header = crate::compare::SheetHeader {
            title: format!("{title} ({})", style.display_units),
            subtitle: if request.station_quantities.iter().any(|q|q.quantity==quantity) {
                format!(
                    "Valid {} UTC | {} | {} station dots",
                    request.valid_time.trim_end_matches('Z'),
                    request.domain,
                    request.station_mode
                )
            } else {
                format!(
                    "Valid {} UTC | {}",
                    request.valid_time.trim_end_matches('Z'),
                    request.domain
                )
            },
        };
        let sheet = crate::compare::compose_sheet(&images, &header)?;
        let sheet = if request.station_mode == "error"
            && request.station_quantities.iter().any(|q|q.quantity==quantity)
        {
            crate::station_overlay::append_error_key(
                &sheet,
                &style.display_units,
                style.colormap_options,
            )?
        } else {
            sheet
        };
        let output = folder.join(format!("verification_{stamp}.png"));
        save(&sheet, &output)?;
        for path in panel_paths {
            std::fs::remove_file(&path)
                .map_err(|e| format!("remove created panel {}: {e}", path.display()))?;
        }
        let image_artifact = Artifact::new(format!("verify_{quantity}"), output.clone())?;
        if quantity == "precipitation_1h" {
            let cmap = rustwx_render::build_colormap(&style.scale, style.colormap_options);
            let physical_reference = f64::from(style.convert.apply(25.4));
            let map_color = cmap.map(physical_reference);
            let legend_color = rustwx_render::legend_color_at_rel(
                &cmap,
                style.legend_mode,
                rustwx_render::legend_tick_rel(&cmap, physical_reference)
                    .ok_or("precipitation reference has no legend position")?,
            );
            let rgba = |color: rustwx_render::Rgba| [color.r, color.g, color.b, color.a];
            let metadata = serde_json::json!({"schema":"gpuwm.verify-visuals.units.v1","quantity":quantity,"canonical_units":"mm","display_units":style.display_units,"conversion":if style.display_units == "in" { "mm / 25.4" } else { "none" },"palette_levels":cmap.legend_levels_for_display(),"reference":{"canonical_value":25.4,"display_value":physical_reference,"map_rgba":rgba(map_color),"legend_rgba":rgba(legend_color)},"panels":unit_rows,"image_sha256":image_artifact.sha256});
            let metadata_path = folder.join(format!("verification_{stamp}.units.json"));
            std::fs::write(
                &metadata_path,
                serde_json::to_vec_pretty(&metadata).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            artifacts.push(Artifact::new(
                format!("verify_{quantity}_units"),
                metadata_path,
            )?);
        }
        artifacts.push(image_artifact);
    }
    Ok(artifacts)
}

/// The edge of the observed area and the share of the domain inside it, or
/// nothing when every cell is observed (the map is then drawn as before).
///
/// THE BREAKAGE THIS PREVENTS: a cell no radar can judge and a cell with no
/// echo are both drawn without colour. On a Hawaii forecast 56 % of the
/// domain lies beyond the radars' reach, and its showers there looked like
/// false alarms beside an empty observed map, though none of them is scored.
fn coverage_edge(observed: &[f64]) -> Option<(ContourLayer, f64)> {
    let data = observed
        .iter()
        .map(|&v| if v > 0.5 { 1.0_f32 } else { 0.0 })
        .collect::<Vec<_>>();
    let inside = data.iter().filter(|&&v| v > 0.5).count();
    if inside == data.len() {
        return None;
    }
    let share = 100.0 * inside as f64 / data.len() as f64;
    let layer = ContourLayer {
        data,
        levels: vec![0.5],
        color: Color::BLACK,
        width: 2,
        labels: false,
        show_extrema: false,
        pattern: ContourLinePattern::Dashed,
        major_every: None,
        major_width: None,
        rules: None,
    };
    Some((layer, share))
}

fn finite_range(values: impl Iterator<Item = f64>) -> Option<[f64; 2]> {
    let mut range: Option<[f64; 2]> = None;
    for value in values.filter(|value| value.is_finite()) {
        range = Some(match range {
            Some([lo, hi]) => [f64::min(lo, value), f64::max(hi, value)],
            None => [value, value],
        });
    }
    range
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_edge_of_the_observed_area_is_drawn_only_where_cells_are_unobserved() {
        assert!(coverage_edge(&[1.0; 4]).is_none());
        // A cell outside the observation's own grid arrives as not-a-number.
        let (layer, share) = coverage_edge(&[1.0, 0.0, f64::NAN, 1.0]).unwrap();
        assert_eq!(layer.data, vec![1.0, 0.0, 0.0, 1.0]);
        assert_eq!(layer.levels, vec![0.5]);
        assert_eq!(share, 50.0);
    }

    #[test]
    fn hourly_precipitation_keeps_physical_inches_in_fill_and_legend() {
        let native = style("precipitation_1h").unwrap();
        assert_eq!(native.display_units, "in");
        assert_eq!(
            native.convert,
            rustwx_products::viewer::UnitConvert::MmToInches
        );
        assert_eq!(native.convert.apply(25.4), 1.0);
        let selector =
            serde_json::to_value(FieldSelector::surface(CanonicalField::TotalPrecipitation))
                .unwrap();
        let alias = rustwx_products::viewer::operational_style_for_store_variable(
            "apcp_1h",
            &selector,
            "kg/m^2",
            ModelId::WrfGdex,
        )
        .unwrap();
        assert_eq!(native.convert, alias.convert);
        assert_eq!(native.scale, alias.scale);
        let cmap = rustwx_render::build_colormap(&native.scale, native.colormap_options);
        let display = f64::from(native.convert.apply(25.4));
        let map = cmap.map(display);
        let legend = rustwx_render::legend_color_at_rel(
            &cmap,
            native.legend_mode,
            rustwx_render::legend_tick_rel(&cmap, display).unwrap(),
        );
        assert_eq!(map, legend);
        assert_eq!(map, cmap.map(1.0));
        assert_ne!(map, cmap.map(25.4));
        assert!(cmap.legend_levels_for_display().contains(&1.0));
    }
}

fn render_one(
    grid: &GridData,
    values: Vec<f64>,
    label: &str,
    title: &str,
    request: &VerificationRequest,
    style: &rustwx_products::viewer::StoreVariableStyle,
    overlays: Option<&crate::annotate::MapOverlays>,
    path: &Path,
    valid_label: &str,
    coverage: Option<&(ContourLayer, f64)>,
) -> Result<(), String> {
    crate::panel::render_panel(crate::panel::PanelRequest {
        lat_deg: &grid.lat,
        lon_deg: &grid.lon,
        projection: grid.projection.as_ref(),
        ny: grid.ny,
        nx: grid.nx,
        values: values
            .into_iter()
            .map(|v| style.convert.apply(v as f32))
            .collect(),
        product_slug: format!("verify_{}", crate::panel::safe_component(title, "field")),
        title: label.into(),
        display_units: style.display_units.clone(),
        scale: style.scale.clone(),
        cbar_tick_step: style.cbar_tick_step,
        legend: style.colormap_options.legend,
        render_density: style.colormap_options.render_density,
        subtitle_left: valid_label.into(),
        subtitle_center: coverage.map(|(_, share)| format!("Dashed: observed area, {share:.0}%")),
        subtitle_right: request.domain.clone(),
        width: crate::panel::PLANNED,
        height: crate::panel::PLANNED,
        contours: coverage.map(|(layer, _)| layer.clone()).into_iter().collect(),
        colorbar: true,
        overlays,
        annotations: None,
        out_path: path.into(),
    })?;
    Ok(())
}
