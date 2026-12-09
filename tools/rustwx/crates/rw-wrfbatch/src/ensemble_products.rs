//! Resident ensemble probability planes, read without member histories.
//!
//! The producer has already reduced the resident member roster on the GPU.
//! This reader validates that contract and passes each aggregate plane through
//! the same production panel renderer and probability scale as `rw_ensbatch`.

use std::{path::{Path, PathBuf}, time::Instant, io::{BufWriter, Write}};
use netcrust::File;
use rayon::prelude::*;
use rustwx_render::{ContourLayer, LegendControls, LegendMode, LevelDensity, RenderDensity, advisory};
use crate::{panel::{PanelRequest, layout_path, render_panel_with_rgba, safe_component}, scales};

pub const ABI: &str = "gpuwm-rw-wrfbatch-resident-ensemble-v2\tCDF5\tmean\tspread\tmin\tmax\tprobability\tpaintball\tpostage\tfraction\ttyped-diagnostic\ts2s-window\tglobal-ensemble-projection\tnmep\tlpmm\tRENDERED\tFAILED";
const CONTRACT: &str = "gpuwm-resident-ensemble-products.v1";

fn attr(file: &File, name: &str) -> Result<String, String> {
    file.attribute(name).and_then(|v| v.as_string().map(str::to_string))
        .ok_or_else(|| format!("ensemble product is missing string attribute {name}"))
}

fn shaped(file: &File, name: &str, expected: &[usize]) -> Result<Vec<f32>, String> {
    let variable = file.variable(name).ok_or_else(|| format!("missing variable {name}"))?;
    let names: Vec<&str> = variable.dimensions().iter().map(|d| d.name()).collect();
    let threshold_dimension = name.strip_suffix("_probability").map(|f| format!("{f}_threshold"));
    let wanted = if let Some(ref threshold) = threshold_dimension {
        vec![threshold.as_str(), "south_north", "west_east"]
    } else { vec!["south_north", "west_east"] };
    if names != wanted {
        return Err(format!("{name} has dimensions {names:?}, expected {wanted:?}; equal square extents do not permit transposition"));
    }
    let array = file.read_array_f64(name).map_err(|e| format!("read {name}: {e}"))?;
    if array.shape() != expected {
        return Err(format!("{name} has shape {:?}, expected {expected:?}; dimensions cannot be interchanged", array.shape()));
    }
    Ok(array.values().iter().map(|&v| v as f32).collect())
}

// S2S window means and anomalies have declared units and fixed comparison
// scales. The generic 0..100 fallback would hide every height/MSLP mean.
fn s2s_scale(field: &str, kind: &str) -> Option<rustwx_render::ColorScale> {
    let anomaly = field.ends_with("_anomaly");
    let base = field.strip_suffix("_anomaly").unwrap_or(field);
    let (low, high, delta, spread) = match base {
        "temperature2" => (240.0, 320.0, 10.0, 10.0),
        "precipitation_rate" | "freezing_rain_rate" => (0.0, 10.0, 5.0, 5.0),
        "z500" => (4500.0, 6200.0, 300.0, 150.0),
        "mslp" => (960.0, 1040.0, 20.0, 15.0),
        _ => return None,
    };
    if kind == "spread" { return Some(scales::spread_scale(spread)); }
    if anomaly {
        use rustwx_render::difference::{difference_scale, DifferenceTable};
        return Some(rustwx_render::ColorScale::Discrete(difference_scale(DifferenceTable::builtin(), delta)));
    }
    if base == "temperature2" { return None; } // canonical operational temperature palette
    let mut scale = scales::spread_scale(high - low);
    if let rustwx_render::ColorScale::Discrete(ref mut ladder) = scale {
        for level in &mut ladder.levels { *level += low; }
        ladder.extend = rustwx_render::ExtendMode::Both;
    }
    Some(scale)
}


fn is_ice(field: &str) -> bool {
    matches!(field, "ice_accretion" | "ice_accretion_horizontal")
}
fn ice_scale() -> rustwx_render::ColorScale {
    use rustwx_render::{ColorScale, DiscreteColorScale, ExtendMode, Color};
    ColorScale::Discrete(DiscreteColorScale {
        levels: vec![0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0],
        colors: [[220,240,255],[150,210,245],[80,165,220],[45,105,180],
                 [95,60,170],[155,45,155],[210,45,115],[250,90,75]]
            .iter().map(|c| Color::rgba(c[0],c[1],c[2],255)).collect(),
        extend: ExtendMode::Max, mask_below: Some(0.01),
    })
}
fn threshold_display(field: &str, threshold: f64, units: &str) -> (String, String) {
    if is_ice(field) { return (format!("{:.2}", threshold / 25.4), "in".into()); }
    if field == "temperature2_below_freezing" {
        return (format!("{:.2}", if (threshold - 273.15).abs() < 0.0001 { 0.0 } else { threshold - 273.15 }), "C".into());
    }
    (format!("{}", threshold as f32), units.into())
}

fn field_title(field: &str) -> &str {
    match field {
        "qpf_1h" => "1 h precipitation", "qpf_3h" => "3 h precipitation",
        "qpf_6h" => "6 h precipitation", "rain_total" => "forecast precipitation",
        "wind10" => "10 m wind speed", "gust" => "wind gust",
        "temperature2" | "temperature2_below_freezing" => "2 m temperature",
        "freezing_rain_rate" => "saved-frame freezing-rain rate",
        "freezing_rain_total" => "saved-frame freezing-rain liquid",
        "ice_accretion" => "saved-frame FRAM radial ice",
        "ice_accretion_horizontal" => "saved-frame FRAM horizontal ice", "dewpoint2" => "2 m dewpoint",
        "refl" => "composite reflectivity", "uh" => "2-5 km updraft helicity",
        "uh01" => "0-1 km updraft helicity", "uh02" => "0-2 km updraft helicity",
        "uh03" => "0-3 km updraft helicity",
        "humidity2" => "2 m relative humidity",
        "z500" => "500 hPa geopotential height", "mslp" => "mean sea level pressure",
        "precipitation_rate" => "precipitation rate",
        "temperature2_anomaly" => "2 m temperature anomaly",
        "z500_anomaly" => "500 hPa geopotential height anomaly",
        "mslp_anomaly" => "mean sea level pressure anomaly",
        "precipitation_rate_anomaly" => "precipitation rate anomaly", other => other,
    }
}

fn field_recipe(field: &str) -> &str {
    match field {
        "temperature2" | "temperature2_below_freezing" => "2m_temperature", "dewpoint2" => "2m_dewpoint",
        "humidity2" => "2m_relative_humidity", "wind10" => "10m_wind_speed_and_direction",
        "gust" => "10m_wind_gusts", "rain_total" => "total_qpf",
        "refl" => "composite_reflectivity", "uh" => "uh_2to5km",
        "uh01" => "uh_0to1km", "uh02" => "uh_0to2km", "uh03" => "uh_0to3km", other => other,
    }
}

fn field_style(field: &str, units: &str) -> Option<rustwx_products::viewer::StoreVariableStyle> {
    use rustwx_core::{CanonicalField as F, FieldSelector as S};
    let selector = match field {
        "refl" => S::entire_atmosphere(F::CompositeReflectivity),
        "temperature2" | "temperature2_below_freezing" => S::height_agl(F::Temperature, 2),
        "dewpoint2" => S::height_agl(F::Dewpoint, 2),
        "humidity2" => S::height_agl(F::RelativeHumidity, 2),
        "wind10" => S::height_agl(F::WindSpeed, 10),
        "gust" => S::height_agl(F::WindGust, 10),
        "rain_total" | "freezing_rain_total" | "qpf_1h" | "qpf_3h" | "qpf_6h" => S::surface(F::TotalPrecipitation),
        "uh" => S::height_layer_agl(F::UpdraftHelicity, 2000, 5000),
        "uh01" => S::height_layer_agl(F::UpdraftHelicity, 0, 1000),
        "uh02" => S::height_layer_agl(F::UpdraftHelicity, 0, 2000),
        "uh03" => S::height_layer_agl(F::UpdraftHelicity, 0, 3000),
        _ => return rustwx_products::viewer::operational_style_for_store_variable(
            field, &serde_json::json!({"derived": field_recipe(field)}), units, rustwx_core::ModelId::WrfGdex),
    };
    let name = if field.starts_with("qpf_") { "apcp_1h" } else { field };
    rustwx_products::viewer::operational_style_for_store_variable(
        name, &serde_json::to_value(selector).ok()?, units,
        rustwx_core::ModelId::WrfGdex)
}

/// Exact typed transport for bounded diagnostic replay. The Rust decoder owns
/// the NetCDF parsing; the caller receives little-endian float32 stored words.
fn dump_diagnostic(args: &[String]) -> Result<(), String> {
    let path = args.get(1).ok_or("--ensemble-diagnostic-dump requires a CDF5 path")?;
    let mut field = None; let mut output = None; let mut row = 0usize; let mut rows = None;
    let mut i = 2;
    while i < args.len() {
        let value = args.get(i + 1).ok_or_else(|| format!("{} requires a value", args[i]))?;
        match args[i].as_str() {
            "--field" => field = Some(value.clone()), "--output" => output = Some(PathBuf::from(value)),
            "--row" => row = value.parse().map_err(|_| "invalid --row")?,
            "--rows" => rows = Some(value.parse::<usize>().map_err(|_| "invalid --rows")?),
            other => return Err(format!("unknown diagnostic dump option {other}")),
        }
        i += 2;
    }
    let file = netcrust::open(path).map_err(|e| e.to_string())?;
    if attr(&file, "ensemble_diagnostic_contract")? != "gpuwm-ensemble-diagnostic-spool.v1" {
        return Err("diagnostic replay requires the diagnostic spool contract".into());
    }
    let field = field.ok_or("--field is required")?;
    let variable = file.variable(&field).ok_or_else(|| format!("missing diagnostic {field}"))?;
    let names: Vec<_> = variable.dimensions().iter().map(|d| d.name()).collect();
    let shape = variable.shape();
    if names != ["pack_member", "south_north", "west_east"] || shape.len() != 3 {
        return Err("diagnostic dimensions must be pack_member,south_north,west_east".into());
    }
    let rows = rows.ok_or("--rows is required")?;
    if rows == 0 || row.checked_add(rows).is_none_or(|end| end > shape[1]) {
        return Err("diagnostic row selection exceeds the stored grid".into());
    }
    use netcrust::{NcSliceInfo, NcSliceInfoElem::Slice};
    let selection = NcSliceInfo { selections: vec![
        Slice {start: 0, end: shape[0] as u64, step: 1},
        Slice {start: row as u64, end: (row + rows) as u64, step: 1},
        Slice {start: 0, end: shape[2] as u64, step: 1}] };
    let array = file.read_array_slice::<f32>(&field, &selection).map_err(|e| e.to_string())?;
    let output = output.ok_or("--output is required")?;
    let mut writer = BufWriter::new(std::fs::File::create(&output).map_err(|e| e.to_string())?);
    for value in &array { writer.write_all(&value.to_bits().to_le_bytes()).map_err(|e| e.to_string())?; }
    writer.flush().map_err(|e| e.to_string())?;
    println!("{}", serde_json::json!({"schema":"gpuwm-ensemble-diagnostic-dump.v1", "dtype":"<f4",
        "shape":array.shape(), "output":output, "row":row, "rows":rows}));
    Ok(())
}

fn validate_probability(values: &[f32], counts: &[f32], members: usize) -> Result<(), String> {
    for (&v, &n) in values.iter().zip(counts.iter().cycle()) {
        if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > members as f32 {
            return Err("finite_count is outside the declared member roster".into());
        }
        if n == members as f32 {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err("complete-roster probability is missing or outside [0,1]".into());
            }
        } else if !v.is_nan() {
            return Err("incomplete-roster probability must be masked; its denominator cannot change".into());
        }
    }
    Ok(())
}

/// The subtitle row of a full-size ensemble map: the roster and the valid
/// time on the left, the source label on the right.
fn roster_subtitles(members: usize, valid: &str, source: &str) -> (String, String) {
    // One plane is a deterministic field (a single run or an observation),
    // not an ensemble of one: no roster to name.
    if members == 1 {
        return (format!("valid {valid}"), format!("source: {source}"));
    }
    (format!("{} | valid {valid}", roster_words(members)), format!("source: {source}"))
}

fn roster_words(members: usize) -> String {
    if members == 1 { "1 member".to_string() } else { format!("{members} members") }
}

/// What the subtitle row of one postage stamp may say, longest line first.
///
/// A stamp is a 480 px panel. The roster line and the source label do not
/// fit its row together, and the cut took the valid time: every stamp read
/// "2 members | va...". The stamp's title already names its member and the
/// full-size maps of the same frame carry the roster and the source, so
/// the stamp's row carries the valid time alone. Where the map frame is
/// narrow inside the stamp (a 500x400 grid at 12 km) even "valid TIME"
/// lost its seconds, so the bare time is the second line a stamp tries.
fn stamp_valid_lines(valid: &str) -> [String; 2] {
    [format!("valid {valid}"), valid.to_string()]
}

/// Draw one stamp with the longest valid-time line its row holds.
///
/// `cut` counts the lines the earlier stamps of this file found too long.
/// Every stamp of a file has the same frame, so a line that was cut once
/// is not drawn again. `draw` receives the (left, right) subtitles and
/// draws the stamp; a stamp drawn with a cut line is drawn again over
/// itself with the next one, and its warning is not said. A stamp whose
/// shortest line is still cut keeps it, and the renderer's own warning is
/// said as for any other map.
fn stamp<F>(cut: &mut usize, valid: &str, draw: F) -> Result<PathBuf, String>
where F: Fn((String, String)) -> Result<PathBuf, String> {
    stamp_lines(cut, &stamp_valid_lines(valid), draw)
}

/// The left lines of one member's stamp, longest first. With the member's family they lead with it
/// (`rrfs-ens | valid TIME`, then `rrfs-ens | TIME`) and fall back to the plain lines; without one they are
/// exactly the plain lines.
fn stamp_member_lines(valid: &str, family: Option<&str>) -> Vec<String> {
    let plain = stamp_valid_lines(valid);
    match family {
        Some(family) => vec![format!("{family} | valid {valid}"), format!("{family} | {valid}"),
                             plain[0].clone(), plain[1].clone()],
        None => plain.to_vec(),
    }
}

fn stamp_lines<F>(cut: &mut usize, lines: &[String], draw: F) -> Result<PathBuf, String>
where F: Fn((String, String)) -> Result<PathBuf, String> {
    loop {
        let line = &lines[(*cut).min(lines.len() - 1)];
        let cut_key = advisory::subtitle_truncated_key("left", line);
        let (drawn, said) = advisory::hold(|| draw((line.clone(), String::new())));
        let was_cut = said.iter().any(|advice| advice.once_key.as_deref() == Some(cut_key.as_str()));
        if was_cut && drawn.is_ok() && *cut + 1 < lines.len() {
            *cut += 1;
            continue;
        }
        for advice in said {
            match advice.once_key {
                Some(key) => advisory::advise_once(key, advice.line),
                None => advisory::advise(advice.line),
            }
        }
        return drawn;
    }
}

#[allow(clippy::too_many_arguments)]
fn plane(out: &Path, domain: &str, valid: &str, subtitles: (String, String),
         latitude: &[f32], longitude: &[f32], ny: usize, nx: usize,
         slug: String, title: String, values: Vec<f32>, units: String,
         scale: rustwx_render::ColorScale, contours: Vec<ContourLayer>,
         colorbar: bool, width: u32, height: u32) -> Result<PathBuf, String> {
    plane_geo(out, domain, valid, subtitles, latitude, longitude, ny, nx, slug, title, values, units, scale,
              contours, colorbar, width, height).map(|(path, _)| path)
}

/// One drawn map's lines on stdout: `RENDERED\t<path>`, then `GEOREF\t<path>\t<json>` with its map transform
/// (one rustwx.render-georef/v1 panel), which the caller folds into the folder's `render-georef.json`.
/// THE BREAKAGE THIS CLOSES: every ensemble product map (WOOF run_6a0d19f802e9bb6c: 2,016 of them) went out with
/// no transform, so a click on it could not become a latitude and longitude and the site's soundings were off.
fn said(target: &Path, geo: Option<&rustwx_render::PanelGeoReference>) {
    println!("RENDERED\t{}", target.display());
    if let Some(json) = geo.and_then(|g| serde_json::to_string(g).ok()) {
        println!("GEOREF\t{}\t{json}", target.display());
    }
}

#[allow(clippy::too_many_arguments)]
fn plane_geo(out: &Path, domain: &str, valid: &str, subtitles: (String, String),
         latitude: &[f32], longitude: &[f32], ny: usize, nx: usize,
         slug: String, title: String, values: Vec<f32>, units: String,
         scale: rustwx_render::ColorScale, contours: Vec<ContourLayer>,
         colorbar: bool, width: u32, height: u32)
         -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    let day = valid.get(..10).unwrap_or(valid);
    let target = layout_path(out, domain, &slug, day,
                            &format!("{slug}_{}", safe_component(valid, "valid")));
    render_panel_with_rgba(PanelRequest {
        lat_deg: latitude, lon_deg: longitude, projection: None, ny, nx, values,
        product_slug: slug, title, display_units: units, scale, cbar_tick_step: None,
        legend: LegendControls { density: LevelDensity::default(), mode: LegendMode::Stepped },
        render_density: RenderDensity::default(),
        subtitle_left: subtitles.0, subtitle_center: None,
        subtitle_right: subtitles.1, width, height,
        contours, colorbar, overlays: MAP_OVERLAYS.get(), annotations: None, out_path: target,
    }, None)
}

/// The `--overlays` of this process's one `--ensemble-products` call.
static MAP_OVERLAYS: std::sync::OnceLock<crate::annotate::MapOverlays> = std::sync::OnceLock::new();

fn typed_shape(file: &File, name: &str, dims: &[&str], shape: &[usize]) -> Result<(), String> {
    let variable = file.variable(name).ok_or_else(|| format!("missing variable {name}"))?;
    let names: Vec<_> = variable.dimensions().iter().map(|d| d.name()).collect();
    if names != dims || variable.shape() != shape {
        return Err(format!("{name} has dimensions {names:?} and shape {:?}, expected {dims:?} {shape:?}", variable.shape()));
    }
    Ok(())
}

pub fn render(path: &Path, out: &Path, fields: &[String], domain: &str,
              source: &str, width: u32, height: u32, products: &[String]) -> Result<Vec<PathBuf>, String> {
    let file = netcrust::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if attr(&file, "ensemble_contract")? != CONTRACT {
        return Err(format!("{} is not a {CONTRACT} aggregate file", path.display()));
    }
    if attr(&file, "probability_scale")? != "fraction" {
        return Err("probability_scale must be fraction; percent values would use the wrong colour scale".into());
    }
    let members = file.attribute("ensemble_members").and_then(|a| a.as_f64())
        .filter(|&n| n.is_finite() && n >= 1.0 && n.fract() == 0.0)
        .ok_or("ensemble_members must name the complete integer roster")? as usize;
    let valid = attr(&file, "valid_time")?;
    let is_s2s = file.attribute("s2s_window").is_some();
    let lat = file.read_array_f64("XLAT").map_err(|e| format!("read XLAT: {e}"))?;
    if lat.shape().len() != 2 || lat.shape().contains(&0) {
        return Err("XLAT must be a nonempty (south_north,west_east) plane".into());
    }
    let shape = lat.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let latitude = shaped(&file, "XLAT", shape)?;
    let longitude = shaped(&file, "XLONG", shape)?;
    if latitude.iter().chain(&longitude).any(|v| !v.is_finite()) {
        return Err("ensemble product grid has nonfinite coordinates".into());
    }
    let mut selected = fields.to_vec();
    if selected.is_empty() {
        selected = file.variables().map_err(|e| e.to_string())?.iter()
            .filter_map(|v| v.name().strip_suffix("_mean").map(str::to_string)).collect();
        selected.sort();
    }
    if selected.is_empty() { return Err("aggregate file has no ensemble fields".into()); }
    // Each field writes distinct product paths and owns a native reader. The
    // old serial loop left a card waiting behind minutes of single-core plots.
    // Open a separate reader per field instead of sharing a NetCDF handle.
    let mut seen = std::collections::HashSet::new();
    selected.retain(|field| seen.insert(field.clone()));
    if selected.len() > 1 {
        let frames: Result<Vec<Vec<PathBuf>>, String> = selected.par_iter()
            .map(|field| render(path, out, std::slice::from_ref(field), domain,
                                source, width, height, products))
            .collect();
        return frames.map(|rows| rows.into_iter().flatten().collect());
    }
    let mut written = Vec::new();
    // How many of a stamp's valid-time lines this file's frame has cut.
    let mut stamp_lines_cut = 0usize;
    for field in selected {
        let mean_name = format!("{field}_mean");
        let units = file.variable(&mean_name).and_then(|v| v.attribute("units").and_then(|a| a.as_string()).map(str::to_string))
            .ok_or_else(|| format!("{mean_name} has no declared units"))?;
        let style = field_style(&field, &units);
        for kind in ["mean", "spread", "min", "max", "pmm", "lpmm"] {
            if !products.iter().any(|p| p == kind) || file.variable(&format!("{field}_{kind}")).is_none() { continue; }
            let mut values = shaped(&file, &format!("{field}_{kind}"), &[ny, nx])?;
            let s2s = if is_s2s || field == "freezing_rain_rate" { s2s_scale(&field, kind) } else { None };
            let (scale, display_units) = if is_ice(&field) {
                values.iter_mut().for_each(|v| *v /= 25.4);
                (if kind == "spread" { scales::spread_scale(0.5) } else { ice_scale() }, "in".into())
            } else if let Some(scale) = s2s {
                (scale, units.clone())
            } else if kind == "spread" {
                let upper = if units == "1" { 1.0 } else { match field.as_str() { "temperature2" | "dewpoint2" => 15.0,
                    "humidity2" => 40.0, "refl" => 30.0, "uh" => 150.0,
                    "uh01" | "uh02" | "uh03" => 75.0, _ => 50.0 }
                };
                (scales::spread_scale(upper), units.clone())
            } else if let Some(ref style) = style {
                values.iter_mut().for_each(|v| *v = style.convert.apply(*v));
                (style.scale.clone(), style.display_units.clone())
            } else {
                (if units == "1" { scales::probability_scale() } else { scales::spread_scale(100.0) }, units.clone())
            };
            let slug = format!("ens_{kind}_{}", safe_component(&field, "field"));
            let (target, geo) = plane_geo(out, domain, &valid, roster_subtitles(members, &valid, source), &latitude, &longitude,
                ny, nx, slug,
                if members == 1 && kind == "mean" {
                    // The plain product title for one deterministic plane.
                    format!("{} ({display_units})", field_title(&field))
                } else if kind == "lpmm" {
                    // The localized PMM names its calculation radius.
                    let radius = file.variable(&format!("{field}_lpmm")).and_then(|v| v.attribute("lpmm_radius_km").and_then(|a| a.as_f64()))
                        .filter(|r| r.is_finite() && *r > 0.0)
                        .ok_or_else(|| format!("{field}_lpmm has no positive lpmm_radius_km"))?;
                    format!("Ensemble LPMM ({} km) {} ({display_units})", radius as f32, field_title(&field))
                } else {
                    format!("Ensemble {kind} {} ({display_units})", field_title(&field))
                },
                values, display_units, scale, vec![], true, width, height)?;
            said(&target, geo.as_ref()); written.push(target);
        }
        if products.iter().any(|p| p == "postage") && file.variable(&format!("{field}_members")).is_some() {
            let member_name = format!("{field}_members"); let member_dim = format!("{field}_member");
            typed_shape(&file, &member_name, &[&member_dim, "south_north", "west_east"], &[members, ny, nx])?;
            let values = file.read_array::<f32>(&member_name).map_err(|e| e.to_string())?;
            let values = values.as_slice().ok_or("member diagnostic is not contiguous")?;
            let member_titles = member_stamp_identities(&file, &member_name, members);
            for first in (0..members).step_by(16) {
                let end = (first + 16).min(members); let columns = (end - first).min(4);
                let rows = (end - first + columns - 1) / columns;
                let mut sheet: Option<image::RgbaImage> = None;
                let mut parts = Vec::new();
                let slug = format!("ens_postage_{}_page_{}", safe_component(&field, "field"), first / 16 + 1);
                for member in first..end {
                    let mut member_values = values[member * ny * nx..(member + 1) * ny * nx].to_vec();
                    let (scale, display_units) = if is_ice(&field) {
                        member_values.iter_mut().for_each(|v| *v /= 25.4);
                        (ice_scale(), "in".into())
                    } else if let Some(scale) = s2s_scale(&field, "mean") {
                        (scale, units.clone())
                    } else if let Some(ref style) = style {
                        member_values.iter_mut().for_each(|v| *v = style.convert.apply(*v));
                        (style.scale.clone(), style.display_units.clone())
                    } else { (if units == "1" { scales::probability_scale() } else { scales::spread_scale(100.0) }, units.clone()) };
                    let part_slug = format!("{slug}_member_{}", member + 1);
                    let (label, family) = member_titles.get(member).cloned().unwrap_or((None, None));
                    let title = stamp_title_with_label(member, &field, label.as_deref());
                    let lines = stamp_member_lines(&valid, family.as_deref());
                    let part = stamp_lines(&mut stamp_lines_cut, &lines, |subtitles| plane(out, domain, &valid, subtitles,
                        &latitude, &longitude, ny, nx, part_slug.clone(), title.clone(),
                        member_values.clone(), display_units.clone(), scale.clone(), vec![], true, 480, 360))?;
                    let pixels = image::open(&part).map_err(|e| e.to_string())?.to_rgba8();
                    let position = member - first;
                    let sheet = sheet.get_or_insert_with(|| postage_page(columns, rows, &pixels));
                    image::imageops::overlay(sheet, &pixels, (position % columns * 480) as i64, (position / columns * 360) as i64);
                    parts.push(part);
                }
                let target = layout_path(out, domain, &slug, valid.get(..10).unwrap_or(&valid),
                    &format!("{slug}_{}", safe_component(&valid, "valid")));
                if let Some(parent) = target.parent() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
                sheet.ok_or("a postage page drew no member")?.save(&target).map_err(|e| e.to_string())?;
                for part in parts {
                    std::fs::remove_file(&part).map_err(|e| e.to_string())?;
                    // A stamp was the only file of its <slug>/<day>/ folders: leave no empty product folder behind.
                    for folder in part.ancestors().skip(1).take(2) { if std::fs::remove_dir(folder).is_err() { break; } }
                }
                println!("RENDERED\t{}", target.display()); written.push(target);
            }
        }
        let threshold_name = format!("{field}_thresholds");
        if file.variable(&threshold_name).is_none() { continue; }
        let thresholds = file.read_array_f64(&threshold_name).map_err(|e| format!("read {threshold_name}: {e}"))?;
        if thresholds.shape().len() != 1 || thresholds.values().is_empty() || thresholds.values().iter().any(|v| !v.is_finite()) {
            return Err(format!("{threshold_name} must be a nonempty finite threshold vector"));
        }
        let count = thresholds.values().len();
        let variable = file.variable(&threshold_name).ok_or("threshold metadata disappeared")?;
        if variable.dimensions().len() != 1 || variable.dimensions()[0].name() != format!("{field}_threshold") {
            return Err(format!("{threshold_name} does not use its own threshold dimension"));
        }
        let units = variable.attribute("units").and_then(|a| a.as_string()).ok_or("threshold units are missing")?.to_string();
        let probability_name = format!("{field}_probability");
        let probabilities = shaped(&file, &probability_name, &[count, ny, nx])?;
        let variable = file.variable(&probability_name).ok_or("probability metadata disappeared")?;
        let comparison = variable.attribute("comparison").and_then(|a| a.as_string()).ok_or("threshold comparison is missing")?;
        let relation = match comparison { "ge" => ">=", "gt" => ">", "le" => "<=", "lt" => "<", other => return Err(format!("unknown threshold comparison {other:?}")) };
        let counts = shaped(&file, &format!("{field}_finite_count"), &[ny, nx])?;
        validate_probability(&probabilities, &counts, members)?;
        for (index, &threshold) in thresholds.values().iter().enumerate() {
            // The producer stores float32 thresholds. Its shortest round-trip
            // spelling is both exact and readable on a product title.
            let threshold_label = format!("{}", threshold as f32);
            let (display_threshold, threshold_units) = threshold_display(&field, threshold, &units);
            for contour_product in ["paintball", "spaghetti"] {
            if products.iter().any(|p| p == contour_product) && file.variable(&format!("{field}_paintball")).is_some() {
                let paint_name = format!("{field}_paintball");
                let threshold_dim = format!("{field}_threshold"); let word_dim = format!("{field}_member_word");
                let words = (members + 63) / 64;
                typed_shape(&file, &paint_name, &[&threshold_dim, &word_dim, "south_north", "west_east"], &[count, words, ny, nx])?;
                let masks = file.read_array::<u64>(&paint_name).map_err(|e| e.to_string())?;
                let masks = masks.as_slice().ok_or("paintball words are not contiguous")?;
                let contours = (0..members).map(|member| ContourLayer {
                    data: (0..ny * nx).map(|cell| if counts[cell] != members as f32 { f32::NAN }
                        else { ((masks[(index * words + member / 64) * ny * nx + cell] >> (member % 64)) & 1) as f32 }).collect(),
                    levels: vec![0.5], color: crate::annotate::parse_color(rustwx_ensemble::member_color(member as u32 + 1)),
                    width: 2, labels: false, show_extrema: false, pattern: Default::default(), major_every: None, major_width: None,
                }).collect();
                let slug = format!("ens_{contour_product}_{}_{}_{}", safe_component(&field, "field"), comparison, safe_component(&threshold_label, "threshold"));
                let (target, geo) = plane_geo(out, domain, &valid, roster_subtitles(members, &valid, source), &latitude, &longitude, ny, nx, slug,
                    format!("{contour_product} {} {relation} {display_threshold} {threshold_units}", field_title(&field)),
                    vec![f32::NAN; ny * nx], units.clone(), scales::spread_scale(1.0), contours, false, width, height)?;
                said(&target, geo.as_ref()); written.push(target);
            }
            }
            if !products.iter().any(|p| p == "prob") { continue; }
            let slug = format!("ens_prob_{}_{}_{}", safe_component(&field, "field"), comparison,
                               safe_component(&threshold_label, "threshold"));
            let day = valid.get(..10).unwrap_or(&valid);
            let target = layout_path(out, domain, &slug, day,
                                     &format!("{slug}_{}", safe_component(&valid, "valid")));
            let started = Instant::now();
            let (target, geo) = render_panel_with_rgba(PanelRequest {
                lat_deg: &latitude, lon_deg: &longitude, projection: None, ny, nx,
                values: probabilities[index * ny * nx..(index + 1) * ny * nx].to_vec(),
                product_slug: slug, title: format!("P({} {relation} {display_threshold} {threshold_units})", field_title(&field)),
                display_units: "fraction".into(), scale: scales::probability_scale(), cbar_tick_step: Some(0.1),
                legend: LegendControls { density: LevelDensity::default(), mode: LegendMode::Stepped },
                render_density: RenderDensity::default(),
                subtitle_left: roster_subtitles(members, &valid, source).0, subtitle_center: None,
                subtitle_right: roster_subtitles(members, &valid, source).1, width, height,
                contours: Vec::new(), colorbar: true, overlays: None, annotations: None, out_path: target,
            }, None)?;
            said(&target, geo.as_ref());
            println!("ENSEMBLE_PLANE\t{field}\tthreshold={threshold}\tcomparison={comparison}\tmembers={members}\trender_ms={:.3}", started.elapsed().as_secs_f64() * 1000.0);
            written.push(target);
        }
        // NMEP planes (radius, threshold, y, x): one map per radius and threshold.
        let nmep_name = format!("{field}_nmep");
        if products.iter().any(|p| p == "nmep") && file.variable(&nmep_name).is_some() {
            let radius_name = format!("{field}_nmep_radius_km");
            let radii = file.read_array_f64(&radius_name).map_err(|e| format!("read {radius_name}: {e}"))?;
            let radii: Vec<f64> = radii.values().iter().copied().collect();
            if radii.is_empty() || radii.iter().any(|r| !r.is_finite() || *r <= 0.0) {
                return Err(format!("{radius_name} must be a nonempty vector of positive radii"));
            }
            let radius_dim = format!("{field}_nmep_radius");
            let threshold_dim = format!("{field}_threshold");
            typed_shape(&file, &nmep_name, &[&radius_dim, &threshold_dim, "south_north", "west_east"],
                        &[radii.len(), count, ny, nx])?;
            let nmep_comparison = file.variable(&nmep_name).and_then(|v| v.attribute("comparison").and_then(|a| a.as_string().map(str::to_string)))
                .ok_or("NMEP comparison is missing")?;
            if nmep_comparison != comparison {
                return Err(format!("{nmep_name} compares {nmep_comparison} but its probability compares {comparison}"));
            }
            let planes = file.read_array::<f32>(&nmep_name).map_err(|e| e.to_string())?;
            let planes = planes.as_slice().ok_or("NMEP planes are not contiguous")?;
            validate_probability(planes, &counts, members)?;
            for (r, &radius) in radii.iter().enumerate() {
                let radius_label = format!("{}", radius as f32);
                for (index, &threshold) in thresholds.values().iter().enumerate() {
                    let threshold_label = format!("{}", threshold as f32);
                    let (display_threshold, threshold_units) = threshold_display(&field, threshold, &units);
                    let slug = format!("ens_nmep_{}_{}_{}_r{}km", safe_component(&field, "field"), comparison,
                                       safe_component(&threshold_label, "threshold"), safe_component(&radius_label, "radius"));
                    let target = layout_path(out, domain, &slug, valid.get(..10).unwrap_or(&valid),
                                             &format!("{slug}_{}", safe_component(&valid, "valid")));
                    let start = (r * count + index) * ny * nx;
                    let (target, geo) = render_panel_with_rgba(PanelRequest {
                        lat_deg: &latitude, lon_deg: &longitude, projection: None, ny, nx,
                        values: planes[start..start + ny * nx].to_vec(),
                        product_slug: slug,
                        title: format!("NMEP: P({} {relation} {display_threshold} {threshold_units} within {radius_label} km)", field_title(&field)),
                        display_units: "fraction".into(), scale: scales::probability_scale(), cbar_tick_step: Some(0.1),
                        legend: LegendControls { density: LevelDensity::default(), mode: LegendMode::Stepped },
                        render_density: RenderDensity::default(),
                        subtitle_left: roster_subtitles(members, &valid, source).0, subtitle_center: None,
                        subtitle_right: roster_subtitles(members, &valid, source).1, width, height,
                        contours: Vec::new(), colorbar: true, overlays: MAP_OVERLAYS.get(), annotations: None, out_path: target,
                    }, None)?;
                    said(&target, geo.as_ref());
                    written.push(target);
                }
            }
        }
    }
    Ok(written)
}

/// Additive dispatch: existing deterministic WRF invocations retain their ABI.
/// Validated presentation settings shared by the CLI and bounded resident worker.
pub struct RenderOptions {
    input: PathBuf,
    out: PathBuf,
    fields: Vec<String>,
    domain: String,
    source: String,
    width: u32,
    height: u32,
    products: Vec<String>,
}

impl RenderOptions {
    /// Parse only; this never opens a weather frame or initializes CUDA.
    pub fn parse(args: &[String]) -> Result<Self, String> {
        if args.first().map(String::as_str) != Some("--ensemble-products") {
            return Err("expected --ensemble-products".into());
        }
        let input = args.get(1).ok_or("--ensemble-products requires a CDF5 path")?;
        let mut out = None; let mut fields = Vec::new(); let mut domain = "d01".to_string();
        let mut source = match std::env::var("GPUWM_ENGINE_VERSION") {
            Ok(version) if !version.trim().is_empty() => format!("WOOF {}", version.trim()),
            _ => String::from("WOOF"),
        }; let mut width = 1200; let mut height = 900;
        let mut products = vec!["mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti", "nmep", "lpmm"].into_iter().map(str::to_string).collect::<Vec<_>>();
        let mut i = 2;
        while i < args.len() {
            let value = args.get(i + 1).ok_or_else(|| format!("{} requires a value", args[i]))?;
            match args[i].as_str() {
                "--out-dir" => out = Some(PathBuf::from(value)),
                "--fields" => fields = value.split(',').map(str::trim).filter(|v| !v.is_empty()).map(str::to_string).collect(),
                "--products" => products = value.split(',').map(str::trim).filter(|v| !v.is_empty()).map(str::to_string).collect(),
                "--domain" => domain = value.clone(), "--source-label" => source = value.clone(),
                "--width" => width = value.parse().map_err(|_| "invalid --width")?,
                "--height" => height = value.parse().map_err(|_| "invalid --height")?,
                // Geographic lines, labels and rings drawn over every map this
                // call paints (the same schema as rw_wrfbatch --overlays): a
                // nest's box and name over its parent, a track, a site.
                "--overlays" => {
                    let loaded = crate::annotate::MapOverlays::load(std::path::Path::new(value))?;
                    let _ = MAP_OVERLAYS.set(loaded);
                }
                other => return Err(format!("unknown ensemble product option {other}")),
            }
            i += 2;
        }
        if width < 160 || height < 120 { return Err("ensemble map dimensions must be at least 160x120".into()); }
        if products.is_empty() || products.iter().any(|p| !["mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti", "nmep", "lpmm"].contains(&p.as_str())) {
            return Err("ensemble products must name mean,spread,min,max,prob,paintball,postage,pmm,spaghetti,nmep,lpmm".into());
        }
        Ok(Self { input: PathBuf::from(input), out: out.ok_or("--out-dir is required")?, fields, domain, source, width, height, products })
    }

    pub fn render_at(&self, input: &Path, out: &Path) -> Result<(), String> {
        render(input, out, &self.fields, &self.domain, &self.source, self.width, self.height, &self.products).map(|_| ())
    }
}

pub fn try_cli(args: &[String]) -> Option<Result<(), String>> {
    if args.first().map(String::as_str) == Some("--ensemble-sheet") {
        return Some(compose_family_sheet(args));
    }
    if args.first().map(String::as_str) == Some("--ensemble-diagnostic-reduce-abi") {
        println!("{}", crate::ensemble_reduce::ABI);
        return Some(Ok(()));
    }
    if args.first().map(String::as_str) == Some("--ensemble-diagnostic-reduce") {
        return Some(crate::ensemble_reduce::cli(args));
    }
    if args.first().map(String::as_str) == Some("--ensemble-diagnostic-dump") {
        return Some(dump_diagnostic(args));
    }
    if args.first().map(String::as_str) == Some("--ensemble-products-abi") {
        println!("{ABI}"); return Some(Ok(()));
    }
    if args.first().map(String::as_str) != Some("--ensemble-products") { return None; }
    Some(RenderOptions::parse(args).and_then(|options| options.render_at(&options.input, &options.out)))
}

/// One stamp's (member label, family line) from optional parent family and member label. The label goes in the
/// title where "Member N" stood, so a stamp title is no longer than before; the family goes on the subtitle line.
/// A label that already starts with its family (`rrfs`, `rrfs-l06`, `RRFS m01` for family `rrfs`/`RRFS`) does not
/// repeat it. Breakage this prevents (REFS fold check, 8 Dec 2026): "<family> <member> composite reflectivity"
/// was cut on every 480 px stamp ("rrfs-ens m001 composite reflectivi...") and read "hrrr hrrr", "rrfs rrfs-l06".
fn stamp_identity(family: Option<&str>, label: Option<&str>) -> (Option<String>, Option<String>) {
    let fam = family.map(str::trim).filter(|s| !s.is_empty());
    let lbl = label.map(str::trim).filter(|s| !s.is_empty());
    let names = |l: &str, f: &str| {
        l.len() >= f.len() && l.is_char_boundary(f.len()) && l[..f.len()].eq_ignore_ascii_case(f)
            && l[f.len()..].chars().next().map_or(true, |c| !c.is_alphanumeric())
    };
    match (fam, lbl) {
        (Some(f), Some(l)) if names(l, f) => (Some(l.to_string()), None),
        (Some(f), Some(l)) => (Some(l.to_string()), Some(f.to_string())),
        (None, Some(l)) => (Some(l.to_string()), None),
        (Some(f), None) => (None, Some(f.to_string())),
        (None, None) => (None, None),
    }
}

fn parse_string_list_attr(raw: Option<String>, members: usize) -> Option<Vec<String>> {
    let raw = raw?;
    let parsed: Vec<String> = serde_json::from_str(&raw).ok()?;
    (parsed.len() == members).then_some(parsed)
}

fn member_stamp_identities(file: &File, member_var: &str, members: usize) -> Vec<(Option<String>, Option<String>)> {
    let var = file.variable(member_var);
    let read_str = |key: &str| -> Option<String> {
        var.as_ref()
            .and_then(|v| v.attribute(key).and_then(|a| a.as_string().map(str::to_string)))
            .or_else(|| file.attribute(key).and_then(|a| a.as_string().map(str::to_string)))
    };
    let labels = parse_string_list_attr(read_str("member_labels"), members);
    let families = parse_string_list_attr(read_str("member_families"), members);
    if labels.is_some() || families.is_some() {
        return (0..members)
            .map(|i| {
                let f = families.as_ref().and_then(|v| v.get(i)).map(String::as_str);
                let l = labels.as_ref().and_then(|v| v.get(i)).map(String::as_str);
                stamp_identity(f, l)
            })
            .collect();
    }
    if let Some(meta_raw) = file.attribute("ensemble_member_metadata").and_then(|a| a.as_string().map(str::to_string)) {
        if let Ok(rows) = serde_json::from_str::<Vec<serde_json::Value>>(&meta_raw) {
            if rows.len() == members {
                return rows
                    .iter()
                    .map(|row| {
                        let prov = row.get("provenance").and_then(|v| v.as_object());
                        let family = prov
                            .and_then(|p| p.get("parent_family").and_then(|v| v.as_str()))
                            .or_else(|| row.get("parent_family").and_then(|v| v.as_str()))
                            .or_else(|| row.get("family").and_then(|v| v.as_str()))
                            .or_else(|| prov.and_then(|p| p.get("family").and_then(|v| v.as_str())));
                        let label = ["label", "member_label", "key", "member_tag", "run_id"]
                            .iter()
                            .find_map(|k| row.get(*k).and_then(|v| v.as_str()));
                        stamp_identity(family, label)
                    })
                    .collect();
            }
        }
    }
    vec![(None, None); members]
}

/// The title of one postage stamp: the member's label when it has one, else `Member N` (its family, when known,
/// is on the subtitle line: `stamp_member_lines`).
fn stamp_title_with_label(member: usize, field: &str, member_label: Option<&str>) -> String {
    match member_label.map(str::trim).filter(|s| !s.is_empty()) {
        Some(label) => format!("{label} {}", field_title(field)),
        None => format!("Member {} {}", member + 1, field_title(field)),
    }
}

/// The title of one postage stamp. The units stand on the stamp's own colour bar; in the title they pushed
/// "Member 10 composite reflectivity (dBZ)" past the 480 px stamp and the title was cut.
#[cfg(test)]
fn stamp_title(member: usize, field: &str) -> String {
    stamp_title_with_label(member, field, None)
}

/// An empty postage page of `columns` x `rows` 480 x 360 stamps in the page colour of its first stamp (its top-left
/// pixel, opaque), as the comparison sheets do. A page whose last row is not full showed its unused stamps as
/// transparent black before.
fn postage_page(columns: usize, rows: usize, first: &image::RgbaImage) -> image::RgbaImage {
    let corner = first.get_pixel(0, 0).0;
    image::RgbaImage::from_pixel(columns as u32 * 480, rows as u32 * 360, image::Rgba([corner[0], corner[1], corner[2], 255]))
}

fn compose_family_sheet(args: &[String]) -> Result<(), String> {
    #[derive(serde::Deserialize)]
    struct Request { rows: Vec<Vec<PathBuf>>, output: PathBuf, title: String, valid_time: String }
    let input = args.get(1).ok_or("--ensemble-sheet needs a JSON request")?;
    let request: Request = serde_json::from_slice(&std::fs::read(input).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if request.rows.is_empty() || request.rows[0].is_empty()
        || request.rows.iter().any(|row| row.len() != request.rows[0].len()) {
        return Err("ensemble sheet needs rectangular nonempty panel rows".into());
    }
    let rows: Result<Vec<Vec<image::RgbaImage>>, String> = request.rows.par_iter().map(|row|
        row.iter().map(|path| image::open(path).map(|image| image.to_rgba8()).map_err(|e| e.to_string())).collect()
    ).collect();
    let sheet = crate::compare::compose_sheet_rows(&rows?, &crate::compare::SheetHeader {
        title: request.title, subtitle: format!("valid {} UTC", request.valid_time),
    })?;
    if let Some(parent) = request.output.parent() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
    sheet.save(&request.output).map_err(|e| e.to_string())?;
    println!("RENDERED\t{}", request.output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn a_stamp_title_names_the_member_and_field_without_units() {
        assert_eq!(stamp_title(13, "refl"), format!("Member 14 {}", field_title("refl")));
        assert!(!stamp_title(13, "refl").contains('('));
    }
    #[test] fn postage_stamp_titles_name_the_member_and_the_subtitle_its_family() {
        let id = |f: Option<&str>, l: Option<&str>| stamp_identity(f, l);
        assert_eq!(id(Some("RRFS"), Some("m01")), (Some("m01".into()), Some("RRFS".into())));
        assert_eq!(id(Some("rrfs-ens"), Some("m001-l06")), (Some("m001-l06".into()), Some("rrfs-ens".into())));
        // A label that already names its family does not repeat it.
        assert_eq!(id(Some("hrrr"), Some("hrrr")), (Some("hrrr".into()), None));
        assert_eq!(id(Some("rrfs"), Some("rrfs-l06")), (Some("rrfs-l06".into()), None));
        assert_eq!(id(Some("RRFS"), Some("RRFS m01")), (Some("RRFS m01".into()), None));
        assert_eq!(id(Some("rrfs"), Some("rrfsx")), (Some("rrfsx".into()), Some("rrfs".into())));
        assert_eq!(id(Some("HRRR"), None), (None, Some("HRRR".into())));
        assert_eq!(id(None, None), (None, None));
        // The title is no longer than "Member N <field>": the label stands where "Member N" stood.
        assert_eq!(stamp_title_with_label(0, "refl", Some("m001-l06")), "m001-l06 composite reflectivity");
        assert_eq!(stamp_title_with_label(2, "refl", None), "Member 3 composite reflectivity");
    }
    #[test] fn a_member_stamp_leads_its_subtitle_with_the_family_and_falls_back_to_the_plain_lines() {
        let valid = "2026-12-07_06:00:00";
        assert_eq!(stamp_member_lines(valid, None), stamp_valid_lines(valid).to_vec());
        assert_eq!(stamp_member_lines(valid, Some("rrfs-ens")),
                   vec![format!("rrfs-ens | valid {valid}"), format!("rrfs-ens | {valid}"),
                        format!("valid {valid}"), valid.to_string()]);
        // The family line that does not fit falls back through the shared cut counter.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let lines = stamp_member_lines(valid, Some("rrfs-ens"));
        let (result, said) = advisory::hold(|| stamp_lines(&mut cut, &lines, stamp_row(30, &drawn)));
        assert!(result.is_ok() && said.is_empty() && cut == 1);
        assert_eq!(*drawn.borrow(), [lines[0].clone(), lines[1].clone()]);
    }
    #[test] fn member_stamp_labels_read_from_netcdf_attributes_and_fallback_when_absent() {
        use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
        let dir = std::env::temp_dir().join(format!("rw-stamp-labels-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let labelled_path = dir.join("labelled.nc");
        {
            let mut schema = Schema::new(NcFormat::Cdf5);
            let m = schema.def_dim("refl_member", 2, false).unwrap();
            let y = schema.def_dim("south_north", 2, false).unwrap();
            let x = schema.def_dim("west_east", 2, false).unwrap();
            let v = schema.def_var("refl_members", NcType::Float, &[m, y, x]).unwrap();
            schema.put_var_attr(v, "member_labels", AttrValue::Text(r#"["m01","m05"]"#.into())).unwrap();
            schema.put_var_attr(v, "member_families", AttrValue::Text(r#"["RRFS","HRRR"]"#.into())).unwrap();
            let mut w = NcWriter::create(&labelled_path, schema).unwrap();
            w.write_var(v, VarData::F32(&[0.0f32; 8])).unwrap();
            w.finish().unwrap();
        }
        let f = File::open(&labelled_path).unwrap();
        let labels = member_stamp_identities(&f, "refl_members", 2);
        assert_eq!(labels, vec![(Some("m01".into()), Some("RRFS".into())), (Some("m05".into()), Some("HRRR".into()))]);

        let plain_path = dir.join("plain.nc");
        {
            let mut schema = Schema::new(NcFormat::Cdf5);
            let m = schema.def_dim("refl_member", 2, false).unwrap();
            let y = schema.def_dim("south_north", 2, false).unwrap();
            let x = schema.def_dim("west_east", 2, false).unwrap();
            let v = schema.def_var("refl_members", NcType::Float, &[m, y, x]).unwrap();
            let mut w = NcWriter::create(&plain_path, schema).unwrap();
            w.write_var(v, VarData::F32(&[0.0f32; 8])).unwrap();
            w.finish().unwrap();
        }
        let fp = File::open(&plain_path).unwrap();
        assert_eq!(member_stamp_identities(&fp, "refl_members", 2), vec![(None, None), (None, None)]);
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test] fn unused_postage_stamps_take_the_page_colour() {
        let stamp = image::RgbaImage::from_pixel(480, 360, image::Rgba([246, 248, 250, 255]));
        let page = postage_page(4, 4, &stamp);
        assert_eq!((page.width(), page.height()), (1920, 1440));
        assert_eq!(page.get_pixel(1919, 1439).0, [246, 248, 250, 255]);
    }
    /// Latitudes and longitudes of a 3 km Lambert conformal grid of `ny` x `nx` points centred on 38.5 N 97.5 W
    /// (the HRRR / RRFS CONUS frame: true latitude 38.5, standard longitude -97.5), spherical earth.
    fn conus_lambert_grid(ny: usize, nx: usize) -> (Vec<f32>, Vec<f32>) {
        let (r, dx) = (6_370_000.0f64, 3_000.0f64);
        let (phi1, lam0) = (38.5f64.to_radians(), -97.5f64.to_radians());
        let n = phi1.sin();
        let t = |phi: f64| (std::f64::consts::FRAC_PI_4 + phi / 2.0).tan();
        let f = phi1.cos() * t(phi1).powf(n) / n;
        let rho0 = r * f / t(phi1).powf(n);
        let (mut lat, mut lon) = (Vec::with_capacity(ny * nx), Vec::with_capacity(ny * nx));
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 - (nx - 1) as f64 / 2.0) * dx;
                let y = (j as f64 - (ny - 1) as f64 / 2.0) * dx;
                let rho = (x * x + (rho0 - y) * (rho0 - y)).sqrt();
                let theta = x.atan2(rho0 - y);
                lat.push((2.0 * (r * f / rho).powf(1.0 / n).atan() - std::f64::consts::FRAC_PI_2).to_degrees() as f32);
                lon.push((lam0 + theta / n).to_degrees() as f32);
            }
        }
        (lat, lon)
    }
    /// A postage stamp of a 3 km CONUS member (1799 x 1059 points drawn in a 480 x 360 stamp, about five points per
    /// pixel) draws a small echo. THE BREAKAGE THIS CLOSES: a member whose only echo was a few points at or above the
    /// scale floor got no pixel at all (each pixel takes the value at its centre), while the empty-map note, which
    /// reads the values, stayed off, so the stamp was blank with no "No values to plot" (REFS m001, 8 Dec 2026). The
    /// echo here is m001's own three points at or above 10 dBZ that 13Z (11.57, 10.28, 10.12 dBZ, an L of three
    /// points), placed on the CONUS grid; moving it must change the stamp, and only near the two places.
    #[test] fn a_conus_member_stamp_draws_a_three_point_echo() {
        let (ny, nx) = (1059usize, 1799usize);
        let (lat, lon) = conus_lambert_grid(ny, nx);
        let style = field_style("refl", "dBZ").expect("the reflectivity style");
        let dir = std::env::temp_dir().join(format!("rw-stamp-echo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stamp = |j: usize, i: usize, slug: &str| {
            let mut values = vec![-35.0f32; ny * nx];
            for (dj, di, v) in [(0usize, 0usize, 11.57f32), (0, 1, 10.28), (1, 0, 10.12)] {
                values[(j + dj) * nx + i + di] = v;
            }
            values.iter_mut().for_each(|v| *v = style.convert.apply(*v));
            let path = plane(&dir, "d01", "2026-12-08_13:00:00", ("rrfs-ens".into(), "2026-12-08_13:00:00".into()),
                             &lat, &lon, ny, nx, slug.into(), "m001 composite reflectivity".into(), values,
                             style.display_units.clone(), style.scale.clone(), vec![], true, 480, 360).unwrap();
            image::open(&path).unwrap().to_rgba8()
        };
        let mut changed = Vec::new();
        for (j, i) in [(529usize, 900usize), (700, 1301), (301, 451), (850, 333)] {
            let here = stamp(j, i, &format!("here_{j}_{i}"));
            let there = stamp(200, 1600, &format!("there_{j}_{i}"));
            let differing: Vec<(u32, u32)> = here.enumerate_pixels().zip(there.pixels())
                .filter(|((_, _, a), b)| a != b).map(|((x, y, _), _)| (x, y)).collect();
            changed.push(((j, i), differing.len()));
            assert!(!differing.is_empty(), "the echo at point ({j}, {i}) drew no pixel on the stamp");
            assert!(differing.len() <= 8, "moving three points changed {} pixels", differing.len());
        }
        eprintln!("stamp pixels changed by moving the echo: {changed:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test] fn roster_mask_is_checked() {
        assert!(validate_probability(&[0.3, f32::NAN], &[10.0, 9.0], 10).is_ok());
        assert!(validate_probability(&[0.3, 0.2], &[10.0, 9.0], 10).is_err());
        assert!(validate_probability(&[1.1], &[10.0], 10).is_err());
        assert!(validate_probability(&[0.5], &[11.0], 10).is_err());
    }
    #[test] fn a_full_map_keeps_its_roster_and_its_source() {
        let valid = "2026-10-02_18:00:00";
        let (left, right) = roster_subtitles(20, valid, "ArWen");
        assert_eq!(left, "20 members | valid 2026-10-02_18:00:00");
        assert_eq!(right, "source: ArWen");
        // One plane is a deterministic field, not an ensemble of one.
        assert_eq!(roster_subtitles(1, valid, "ArWen").0, "valid 2026-10-02_18:00:00");
    }
    /// A stamp row that holds `room` characters and cuts, with the map
    /// renderer's own say-once advisory, anything longer.
    fn stamp_row(room: usize, drawn: &std::cell::RefCell<Vec<String>>)
            -> impl Fn((String, String)) -> Result<PathBuf, String> + '_ {
        move |(left, right)| {
            assert!(right.is_empty(), "a source label beside it cut the valid time on a 480 px stamp");
            if left.len() > room {
                advisory::advise_once(advisory::subtitle_truncated_key("left", &left),
                                      format!("warning: the left subtitle does not fit: {left}"));
            }
            drawn.borrow_mut().push(left);
            Ok(PathBuf::from("stamp.png"))
        }
    }
    #[test] fn a_postage_stamp_takes_the_longest_valid_line_its_row_holds() {
        let valid = "2026-10-03_01:00:00";
        let long = format!("valid {valid}");
        // A row with room for the whole line: one draw, nothing said.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let (result, said) = advisory::hold(|| stamp(&mut cut, valid, stamp_row(25, &drawn)));
        assert!(result.is_ok() && said.is_empty() && cut == 0);
        assert_eq!(*drawn.borrow(), [long.clone()]);
        // A narrow frame: "valid TIME" is cut, so the stamp is drawn again
        // with the bare time, and the warning about the copy that was
        // replaced is not said.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let (result, said) = advisory::hold(|| stamp(&mut cut, valid, stamp_row(22, &drawn)));
        assert!(result.is_ok() && said.is_empty() && cut == 1);
        assert_eq!(*drawn.borrow(), [long.clone(), valid.to_string()]);
        // The next stamp of the same file does not try the cut line again.
        let (result, said) = advisory::hold(|| stamp(&mut cut, valid, stamp_row(22, &drawn)));
        assert!(result.is_ok() && said.is_empty() && cut == 1);
        assert_eq!(drawn.borrow().len(), 3);
        assert_eq!(drawn.borrow()[2], valid);
        // A frame too narrow for the bare time keeps it, and the cut is said.
        let (drawn, mut cut) = (std::cell::RefCell::new(Vec::new()), 0);
        let (result, said) = advisory::hold(|| stamp(&mut cut, valid, stamp_row(10, &drawn)));
        assert!(result.is_ok() && cut == 1);
        assert_eq!(*drawn.borrow(), [long, valid.to_string()]);
        assert_eq!(said.len(), 1);
        assert_eq!(said[0].once_key.as_deref(), Some(advisory::subtitle_truncated_key("left", valid).as_str()));
        // A stamp that failed to draw is not drawn again.
        let mut cut = 0;
        let failed = stamp(&mut cut, valid, |_| Err::<PathBuf, String>("write PNG".into()));
        assert!(failed.is_err() && cut == 0);
    }
    #[test] fn neighbourhood_products_are_advertised_and_accepted() {
        let advertised: Vec<&str> = ABI.split('\t').collect();
        assert!(advertised.contains(&"nmep") && advertised.contains(&"lpmm"));
        assert_eq!(advertised.last(), Some(&"FAILED"));
        let args: Vec<String> = ["--ensemble-products", "frame.nc", "--out-dir", "maps", "--products", "nmep,lpmm"]
            .iter().map(|s| s.to_string()).collect();
        let options = RenderOptions::parse(&args).unwrap();
        assert_eq!(options.products, ["nmep", "lpmm"]);
        let args: Vec<String> = ["--ensemble-products", "frame.nc", "--out-dir", "maps", "--products", "nmep,fuzzy"]
            .iter().map(|s| s.to_string()).collect();
        assert!(RenderOptions::parse(&args).is_err());
    }
    #[test] fn deterministic_cli_is_not_claimed() {
        assert!(try_cli(&["--products".into(), "t2".into()]).is_none());
    }
    #[test] fn headline_fields_use_the_production_style_and_conversion() {
        for (field, units) in [("temperature2", "K"), ("dewpoint2", "K"), ("wind10", "m s-1"),
            ("humidity2", "%"), ("refl", "dBZ"), ("rain_total", "mm"), ("qpf_1h", "mm"),
            ("qpf_3h", "mm"), ("qpf_6h", "mm"), ("gust", "m s-1"), ("uh", "m2 s-2"),
            ("uh01", "m2 s-2"), ("uh02", "m2 s-2"), ("uh03", "m2 s-2")] {
            assert!(field_style(field, units).is_some(), "no production style for {field}");
        }
        assert_eq!(field_style("temperature2", "K").unwrap().display_units, "degF");
    }
    #[test] fn typed_cdf5_words_keep_high_member_bits_and_float_payloads() {
        use netcdf_writer::{Schema, NcFormat, NcType, NcWriter, VarData};
        let directory = std::env::temp_dir().join(format!("ensemble-typed-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("words.nc");
        let mut schema = Schema::new(NcFormat::Cdf5);
        let n = schema.def_dim("n", 4, false).unwrap();
        let bits = schema.def_var("bits", NcType::UInt64, &[n]).unwrap();
        let floats = schema.def_var("floats", NcType::Float, &[n]).unwrap();
        let masks = [1u64, (1u64 << 53) | 3, (1u64 << 63) | 5, u64::MAX];
        let words = [0x80000000u32, 0x7fc01234, 0x00000001, 0x3f800000];
        let values = words.map(f32::from_bits);
        let mut writer = NcWriter::create(&path, schema).unwrap();
        writer.write_var(bits, VarData::U64(&masks)).unwrap();
        writer.write_var(floats, VarData::F32(&values)).unwrap();
        writer.finish().unwrap();
        let file = netcrust::open(&path).unwrap();
        assert_eq!(file.read_array::<u64>("bits").unwrap().as_slice().unwrap(), masks);
        assert_eq!(file.read_array::<f32>("floats").unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), words);
        let selection = netcrust::NcSliceInfo { selections: vec![netcrust::NcSliceInfoElem::Slice {start: 1, end: 3, step: 1}] };
        assert_eq!(file.read_array_slice::<u64>("bits", &selection).unwrap().as_slice().unwrap(), &masks[1..3]);
        assert_eq!(file.read_array_slice::<f32>("floats", &selection).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), words[1..3]);
        drop(file);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(directory).unwrap();
    }
}
