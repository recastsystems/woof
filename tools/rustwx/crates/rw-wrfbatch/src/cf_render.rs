//! Native CF render door on the production panel and geographic overlay seams.
use crate::{
    cf_grid::{CfGrid, ProductRow, moment, product_rows, window},
    panel::{PanelRequest, canvas_size, layout_path, render_panel_bounds},
};
use chrono::{DateTime, Utc};
use rayon::prelude::*;
use rustwx_core::GridProjection;
use rustwx_products::geographic_overlays::{
    LineSpec, MapOverlays, ValuePointLayer, ValuePointSpec,
};
use rustwx_render::{Color, ContourLayer, LegendControls, LegendMode, RenderDensity};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

pub const HELP: &str = "rw_wrfbatch CF physical-scale-v1 --cf FILE.nc --variable NAME --out-dir DIR [--valid YYYY-MM-DDTHH:MM:SSZ] [--bounds W,E,S,N] [--cf-table FILE.json] [--contours NAME[,NAME]] [--contour-file FILE.nc] [--observation FILE.nc|FILE.grib2.gz --observation-variable NAME] [--overlays FILE.json] [--width N --height N] [--receipt FILE.json]";

#[derive(Default)]
struct Args {
    cf: PathBuf,
    variable: String,
    out: PathBuf,
    valid: Option<DateTime<Utc>>,
    bounds: Option<(f64, f64, f64, f64)>,
    table: Option<PathBuf>,
    contours: Vec<String>,
    contour_file: Option<PathBuf>,
    observation: Option<PathBuf>,
    observation_variable: Option<String>,
    overlays: Option<PathBuf>,
    /// The panels' pixels, or `panel::PLANNED` for both: a canvas planned from the map.
    width: u32,
    height: u32,
    receipt: Option<PathBuf>,
}
fn parse(raw: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut args = Args::default();
    let (mut width, mut height) = (None, None);
    let mut raw = raw;
    while let Some(key) = raw.next() {
        if key == "--help" || key == "-h" {
            println!("{HELP}");
            return Err(String::new());
        }
        let value = raw.next().ok_or_else(|| format!("{key} needs a value"))?;
        match key.as_str() {
            "--cf" => args.cf = value.into(),
            "--variable" => args.variable = value,
            "--out-dir" => args.out = value.into(),
            "--valid" => args.valid = Some(moment(&value)?),
            "--cf-table" => args.table = Some(value.into()),
            "--bounds" | "--mesh-bounds" => {
                let b = value
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                if b.len() != 4
                    || b.iter().any(|v| !v.is_finite())
                    || b[0] >= b[1]
                    || b[1] - b[0] > 360.
                    || b[0] < -360.
                    || b[1] > 540.
                    || b[2] >= b[3]
                    || b[2] < -90.
                    || b[3] > 90.
                {
                    return Err("bounds require W < E with span <= 360 degrees, -360 <= W, E <= 540 and -90 <= S < N <= 90".into());
                }
                args.bounds = Some((b[0], b[1], b[2], b[3]));
            }
            "--contours" => args.contours = value.split(',').map(str::to_string).collect(),
            "--contour-file" => args.contour_file = Some(value.into()),
            "--observation" => args.observation = Some(value.into()),
            "--observation-variable" => args.observation_variable = Some(value),
            "--overlays" => args.overlays = Some(value.into()),
            "--width" => width = Some(value.parse().map_err(|e| format!("width: {e}"))?),
            "--height" => height = Some(value.parse().map_err(|e| format!("height: {e}"))?),
            "--receipt" => args.receipt = Some(value.into()),
            _ => return Err(format!("unknown CF option {key}")),
        }
    }
    if args.cf.as_os_str().is_empty() || args.variable.is_empty() || args.out.as_os_str().is_empty()
    {
        return Err(HELP.into());
    }
    (args.width, args.height) = canvas_size(width, height, (1200, 900));
    if (width.is_some() || height.is_some()) && (args.width < 400 || args.height < 300) {
        return Err("panel dimensions must be at least 400x300 for map and legend".into());
    }
    Ok(args)
}

/// CSV uses RFC-style quoting, including doubled quote escapes. Records here
/// are one line (station and track exports have no multiline text fields).
fn csv_line(line: &str) -> Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.trim_end_matches('\r').chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => {
                fields.push(std::mem::take(&mut field));
            }
            _ => field.push(c),
        }
    }
    if quoted {
        return Err("CSV record has an unterminated quote or multiline field".into());
    }
    fields.push(field);
    Ok(fields)
}
fn csv(path: &Path) -> Result<Vec<BTreeMap<String, String>>, String> {
    let data = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = data.lines().filter(|l| !l.trim().is_empty());
    let header = csv_line(lines.next().ok_or("empty CSV")?)?;
    lines
        .collect::<Vec<_>>()
        .par_iter()
        .map(|l| {
            let values = csv_line(l)?;
            if values.len() != header.len() {
                return Err(format!(
                    "{}: CSV row has {} columns, expected {}",
                    path.display(),
                    values.len(),
                    header.len()
                ));
            }
            Ok(header.iter().cloned().zip(values).collect())
        })
        .collect()
}
fn default_values() -> Vec<String> {
    vec!["value".into()]
}
fn default_time() -> String {
    "valid".into()
}
#[derive(Deserialize)]
struct CsvPoints {
    #[serde(default)]
    path: PathBuf,
    #[serde(default)]
    paths: Vec<PathBuf>,
    units: String,
    #[serde(default = "default_values")]
    value_columns: Vec<String>,
    #[serde(default = "default_time")]
    time_column: String,
    start: Option<String>,
    end: Option<String>,
}
#[derive(Deserialize, Default)]
struct CsvOverlays {
    #[serde(flatten)]
    maps: MapOverlays,
    #[serde(default)]
    csv_points: Vec<CsvPoints>,
    #[serde(default)]
    csv_tracks: Vec<PathBuf>,
}
fn load_overlays(
    path: Option<&Path>,
    row: &ProductRow,
    valid: DateTime<Utc>,
) -> Result<MapOverlays, String> {
    let Some(path) = path else {
        return Ok(MapOverlays::default());
    };
    let mut spec: CsvOverlays =
        serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let root = path.parent().unwrap_or(Path::new("."));
    for points in spec.csv_points {
        let factor = row.factor(&points.units)?;
        let start = points.start.as_deref().map(moment).transpose()?;
        let end = points
            .end
            .as_deref()
            .map(moment)
            .transpose()?
            .unwrap_or(valid);
        let mut stations: BTreeMap<String, ValuePointSpec> = BTreeMap::new();
        let mut paths = points.paths;
        if !points.path.as_os_str().is_empty() {
            paths.push(points.path);
        }
        if paths.is_empty() {
            return Err("csv_points requires path or paths".into());
        }
        let records = paths
            .par_iter()
            .map(|path| csv(&root.join(path)))
            .collect::<Result<Vec<_>, _>>()?;
        for record in records.into_iter().flatten() {
            if start.is_some() || record.contains_key(&points.time_column) {
                let t = moment(
                    record
                        .get(&points.time_column)
                        .ok_or("CSV missing time column")?,
                )?;
                if start.is_some_and(|s| t < s) || t > end {
                    continue;
                }
            }
            let value = points
                .value_columns
                .iter()
                .filter_map(|key| record.get(key)?.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.)
                .reduce(f64::max);
            let Some(value) = value else { continue };
            let lat = record
                .get("lat")
                .and_then(|v| v.parse::<f64>().ok())
                .ok_or("CSV missing numeric lat")?;
            let lon = record
                .get("lon")
                .and_then(|v| v.parse::<f64>().ok())
                .ok_or("CSV missing numeric lon")?;
            if !lat.is_finite() || lat.abs() > 90. || !lon.is_finite() {
                continue;
            }
            let key = record
                .get("station")
                .cloned()
                .unwrap_or_else(|| format!("{lat},{lon}"));
            let point = ValuePointSpec {
                lat,
                lon: (lon + 180.).rem_euclid(360.) - 180.,
                value: value * factor,
            };
            stations
                .entry(key)
                .and_modify(|p| {
                    if point.value > p.value {
                        *p = point.clone();
                    }
                })
                .or_insert(point);
        }
        let points: Vec<_> = stations.into_values().collect();
        println!(
            "OVERLAY stations={} units={} window={:?}..{}",
            points.len(),
            row.display_units,
            start,
            end
        );
        spec.maps.value_layers.push(ValuePointLayer {
            products: vec![row.product.clone()],
            units: row.display_units.clone(),
            points,
            scale: None,
            radius_px: 4,
        });
    }
    for file in spec.csv_tracks {
        let mut paths: BTreeMap<String, Vec<(i64, Option<(f64, f64)>)>> = BTreeMap::new();
        for record in csv(&root.join(file))? {
            let get = |key: &str| {
                record
                    .get(key)
                    .map(String::as_str)
                    .ok_or_else(|| format!("track CSV missing {key}"))
            };
            if moment(get("valid_time")?)? > valid {
                continue;
            }
            let step = get("step")?.parse::<i64>().map_err(|e| e.to_string())?;
            let lat = get("tclat")?.parse::<f64>().map_err(|e| e.to_string())?;
            let lon = get("tclon")?.parse::<f64>().map_err(|e| e.to_string())?;
            let point =
                (lat.is_finite() && lon.is_finite() && lat.abs() <= 90. && lon.abs() <= 360.)
                    .then_some((lat, (lon + 180.).rem_euclid(360.) - 180.));
            paths
                .entry(get("path")?.to_string())
                .or_default()
                .push((step, point));
        }
        for mut track in paths.into_values() {
            track.sort_by_key(|p| p.0);
            let mut segment = Vec::new();
            let mut last = None;
            for (step, point) in track.into_iter().chain(std::iter::once((i64::MAX, None))) {
                if point.is_none()
                    || last.is_some_and(|s| step != s + 1)
                    || point.is_some_and(|p| {
                        segment
                            .last()
                            .is_some_and(|q: &(f64, f64)| (p.1 - q.1).abs() > 180.)
                    })
                {
                    if segment.len() >= 2 {
                        spec.maps.lines.push(LineSpec {
                            points: segment.clone(),
                            color: "#111111".into(),
                            width: 2,
                            closed: false,
                        });
                    }
                    segment.clear();
                }
                if let Some(point) = point {
                    segment.push(point);
                }
                last = Some(step);
            }
        }
    }
    Ok(spec.maps)
}

struct Plane {
    lat: Vec<f32>,
    lon: Vec<f32>,
    values: Vec<f32>,
    nx: usize,
    ny: usize,
}
impl Plane {
    fn crop(
        lat: &[f32],
        lon: &[f32],
        values: &[f32],
        nx: usize,
        bounds: Option<(f64, f64, f64, f64)>,
    ) -> Result<Self, String> {
        let idx = window(lat, lon, nx, bounds)?;
        let width = idx.iter().take_while(|&&k| k / nx == idx[0] / nx).count();
        Ok(Self {
            lat: idx.par_iter().map(|&k| lat[k]).collect(),
            lon: idx.par_iter().map(|&k| lon[k]).collect(),
            values: idx.par_iter().map(|&k| values[k]).collect(),
            nx: width,
            ny: idx.len() / width,
        })
    }
}
/// A panel's title line: the product row's title and the data's source, in the row's order.
fn panel_title(row: &ProductRow, source: &str) -> String {
    if row.title_first { format!("{} | {source}", row.title) } else { format!("{source} | {}", row.title) }
}

/// What `product` is called on its own: the built-in table's row for it (its accumulation row when `accumulation`),
/// headed by the window of `seconds`; `fallback`'s title, as it stands, when the built-in table has no such row.
///
/// The breakage it prevents: a caller's table titles the model panel with the run's start and lead (woof-nam:
/// "Composite reflectivity  init 2024-05-21 00Z  valid 2024-05-21 12Z (+12h)"), and the observation panel took that
/// row's title as its own, so the MRMS panel named the model's start and lead (woof-nam 0.3.1, 4 Dec 2026, and 0.3.3,
/// 15 Dec 2026: "MRMS | refc | Composite reflectivity  init 2024-05-21 00Z  valid 2024-05-21 12Z (+12h)").
fn plain_name(product: &str, accumulation: bool, seconds: Option<u32>, fallback: &ProductRow,
              builtin: &[ProductRow]) -> String {
    let row = builtin.iter().find(|r| r.product == product && r.accumulation == accumulation)
        .or_else(|| builtin.iter().find(|r| r.product == product));
    match row {
        Some(row) => {
            let mut row = row.clone();
            row.label_window(seconds);
            row.title
        }
        None => fallback.title.clone(),
    }
}

/// The observation panel's title: the observation's own name and its own valid time, never the run's start or lead.
fn observation_title(name: &str, valid: DateTime<Utc>) -> String {
    format!("{name}  observed {}", valid.format("%Y-%m-%d %H:%MZ"))
}

/// Panels of one map frame on canvases of one size, each placed so its map stands where the others' do: the canvas is
/// grown with the panel's own background (its top-left pixel) and no pixel the renderer drew is moved or resampled.
/// Panels whose frames differ, or with no georeference, come back as drawn.
///
/// THE BREAKAGE THIS PREVENTS: a model panel titled with the caller's run line (woof-nam: "WOOF-NAM 12 km |
/// Composite reflectivity  init 2024-05-21 00Z  valid 2024-05-21 12Z (+12h)") wraps its title onto a second row at
/// 900 x 700, and the observation's own shorter title does not; the renderer drew the same 787 x 618 map frame on an
/// 858 x 753 and an 854 x 691 canvas, and compose_sheet refused panels of two widths, so no comparison sheet was made.
fn on_one_frame(panels: Vec<image::RgbaImage>, frames: &[Option<(u32, u32, u32, u32)>]) -> Vec<image::RgbaImage> {
    let Some(frames) = frames.iter().copied().collect::<Option<Vec<_>>>() else { return panels };
    if frames.len() != panels.len() || frames.iter().any(|f| (f.2, f.3) != (frames[0].2, frames[0].3))
        || panels.iter().zip(&frames).any(|(p, f)| f.0 > p.width() || f.1 > p.height()) {
        return panels;
    }
    let left = frames.iter().map(|f| f.0).max().unwrap_or(0);
    let top = frames.iter().map(|f| f.1).max().unwrap_or(0);
    let right = panels.iter().zip(&frames).map(|(p, f)| p.width() - f.0).max().unwrap_or(0);
    let bottom = panels.iter().zip(&frames).map(|(p, f)| p.height() - f.1).max().unwrap_or(0);
    let (width, height) = (left + right, top + bottom);
    if panels.iter().all(|p| (p.width(), p.height()) == (width, height)) {
        return panels;
    }
    panels.iter().zip(&frames).map(|(panel, f)| {
        let mut canvas = image::RgbaImage::from_pixel(width, height, *panel.get_pixel(0, 0));
        image::imageops::replace(&mut canvas, panel, i64::from(left - f.0), i64::from(top - f.1));
        canvas
    }).collect()
}

fn render(
    mut plane: Plane,
    row: &ProductRow,
    scale: rustwx_render::ColorScale,
    source: &str,
    subtitle: &str,
    contours: Vec<ContourLayer>,
    overlays: Option<&MapOverlays>,
    args: &Args,
    path: PathBuf,
) -> Result<(PathBuf, Option<rustwx_render::PanelGeoReference>), String> {
    row.name_classes()?;
    if row.names_its_classes() {
        row.settle_on_edges(&mut plane.values);
    }
    let subtitle = &row.class_standard.as_ref()
        .map_or_else(|| subtitle.to_owned(), |standard| format!("{subtitle} | {standard}"));
    let (legend_mode, cbar_tick_step) = if row.is_diverging() {
        let discrete = scale.resolved_discrete();
        let step = discrete.levels.last().copied().filter(|v| v.is_finite() && *v > 0.0).map(|h| h / 5.0);
        (LegendMode::Stepped, step)
    } else if row.names_its_classes() {
        (LegendMode::Thresholds, None)
    } else {
        (LegendMode::SmoothRamp, None)
    };
    render_panel_bounds(
        PanelRequest {
            lat_deg: &plane.lat,
            lon_deg: &plane.lon,
            projection: Some(&GridProjection::Geographic),
            nx: plane.nx,
            ny: plane.ny,
            values: plane.values,
            product_slug: row.product.clone(),
            title: panel_title(row, source),
            display_units: row.display_units.clone(),
            scale,
            cbar_tick_step,
            legend: LegendControls {
                mode: legend_mode,
                ..LegendControls::default()
            },
            render_density: RenderDensity::default(),
            subtitle_left: subtitle.into(),
            subtitle_center: None,
            subtitle_right: String::new(),
            width: args.width,
            height: args.height,
            contours,
            colorbar: true,
            overlays,
            annotations: None,
            out_path: path,
        },
        args.bounds,
    )
}
fn run(mut args: Args) -> Result<(), String> {
    let whole = Instant::now();
    let rows = product_rows(args.table.as_deref())?;
    let mut grid = CfGrid::open(&args.cf, args.valid)?;
    if let Some((w,e,_,_)) = args.bounds {
        if w < -180. || e > 180. { grid.recenter((w+e)*0.5); }
    }
    let (mut values, row) = grid.field(&args.variable, &rows)?;
    let blanked = grid.blank_water(&row, &mut values)?;
    let finite = values.par_iter().filter(|v| v.is_finite()).count();
    let range = values
        .par_iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (v, v))
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(a, b), (c, d)| (a.min(c), b.max(d)),
        );
    println!(
        "CF grid={}x{} valid={} source={:?} finite={} range={:?} units={}",
        grid.ny, grid.nx, grid.valid, grid.source, finite, range, row.display_units
    );
    if finite == 0 {
        return Err("selected CF field has no finite values".into());
    }
    if args.observation.is_some() && args.bounds.is_none() {
        args.bounds = Some(
            rusty_weather::batch_render::native_grid_domain_from_coordinates(&grid.lat, &grid.lon)?
                .bounds,
        );
    }
    let read_seconds = whole.elapsed().as_secs_f64();
    let stage = Instant::now();
    // Keep the native data beyond the requested rectangle: a projected
    // viewport can sample outside its curved geographic boundary. Cropping
    // first leaves artificial empty wedges on an otherwise global field.
    let plane = Plane::crop(&grid.lat, &grid.lon, &values, grid.nx, None)?;
    let mut contours = Vec::new();
    let mut contour_details = Vec::new();
    let mut contour_metrics = Vec::new();
    if !args.contours.is_empty() {
        let companion = CfGrid::open(
            args.contour_file.as_deref().unwrap_or(&args.cf),
            Some(grid.valid),
        )?;
        if grid.nx != companion.nx
            || grid.ny != companion.ny
            || grid.lat != companion.lat
            || grid.lon != companion.lon
        {
            return Err("contour and fill grids differ; co-register the CF companion before contouring to avoid misplaced boundaries".into());
        }
        for name in &args.contours {
            let (values, crow) = companion.field(name, &rows)?;
            let values =
                Plane::crop(&companion.lat, &companion.lon, &values, companion.nx, None)?.values;
            let level = crow
                .contour_level
                .ok_or("contour row needs contour_level")?;
            let region = window(&companion.lat, &companion.lon, companion.nx, args.bounds)?;
            let above = region
                .par_iter()
                .filter(|&&i| values[i] as f64 >= level)
                .count();
            contour_metrics.push(serde_json::json!({"variable":name,"source":companion.source,"level":level,"region_cells":region.len(),"region_at_or_above":above}));
            contour_details.push(format!("{name}={level} ({})", companion.source));
            contours.push(ContourLayer {
                data: values,
                levels: vec![level],
                color: Color::rgba(16, 16, 16, 255),
                width: 2,
                labels: false,
                show_extrema: false,
                pattern: Default::default(),
                major_every: None,
                major_width: None, rules: None,
            });
        }
    }
    let overlays = load_overlays(args.overlays.as_deref(), &row, grid.valid)?;
    let day = grid.valid.format("%Y-%m-%d").to_string();
    let stamp = grid.valid.format("%Y%m%d_%H%Mz").to_string();
    let subtitle = format!(
        "valid {}{}",
        grid.valid.format("%Y-%m-%d %H:%M UTC"),
        if args.contours.is_empty() {
            String::new()
        } else {
            format!(" | {}", contour_details.join(", "))
        }
    );
    let path = layout_path(
        &args.out,
        "cf-grid",
        &row.product,
        &day,
        &format!("cf_{}_{}", args.variable, stamp),
    );
    let mut scale = row.scale_for_values(&plane.values)?;
    if blanked && let rustwx_render::ColorScale::Discrete(classes) = &mut scale {
        // A scale that blanks some values keeps the basemap there. Without this the renderer takes the water for the
        // edge of the data: it cleared the coastline and drew a heavy staircase round the blank cells.
        classes.mask_below.get_or_insert(-f64::from(f32::MAX));
    }
    let (model, model_geo) = render(
        plane,
        &row,
        scale.clone(),
        &grid.source,
        &subtitle,
        contours,
        Some(&overlays),
        &args,
        path,
    )?;
    println!("RENDERED {} {}", row.product, model.display());
    let model_seconds = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let mut outputs = vec![model.clone()];
    let mut observation_info = serde_json::Value::Null;
    let mut titles = serde_json::json!({"model": panel_title(&row, &grid.source)});
    if let Some(file) = &args.observation {
        // One valid time and one colour ladder do not imply equal accumulation periods.
        let mut observed_row = row.clone();
        let builtin = product_rows(None)?;
        let model_name = plain_name(&row.product, row.accumulation, grid.accumulation_window(&args.variable), &row,
                                    &builtin);
        let (obs, source, observed_name, observed_valid) = if file.extension().is_some_and(|s| s == "nc") {
            let obs = CfGrid::open(file, Some(grid.valid))?;
            let name = args.observation_variable.as_deref().unwrap_or(&args.variable);
            let (values, orow) = obs.field(name, &rows)?;
            if orow.product != row.product || orow.display_units != row.display_units {
                return Err("observation and diagnostic select different product ladders".into());
            }
            let named = plain_name(&orow.product, orow.accumulation, obs.accumulation_window(name), &orow, &builtin);
            (
                Plane::crop(&obs.lat, &obs.lon, &values, obs.nx, None)?,
                obs.source,
                named,
                obs.valid,
            )
        } else {
            let specs = crate::comparison_observations::specifications()?;
            let product = row
                .observation_product
                .as_deref()
                .ok_or("CF product row has no observation_product")?;
            let spec = specs
                .iter()
                .find(|s| s.products.iter().any(|p| p.product == product))
                .ok_or("no matching observation product table row")?;
            let field = crate::comparison_observations::load(
                spec,
                product,
                grid.valid,
                None,
                &args.out.join("reference-cache"),
                Some(file),
                true,
            )?;
            let observed_product = spec.products.iter().find(|p| p.product == product).unwrap();
            let factor = row.factor(&observed_product.units)? as f32;
            let named = if row.accumulation {
                // The GRIB observation has its own accumulation in the observation catalogue.
                let caller = rows.iter()
                    .find(|r| r.accumulation && r.product == row.product)
                    .ok_or("no CF accumulation row")?;
                let mut fallback = caller.clone();
                fallback.label_window(observed_product.accumulation_seconds);
                plain_name(&row.product, true, observed_product.accumulation_seconds, &fallback, &builtin)
            } else {
                plain_name(&row.product, false, None, &row, &builtin)
            };
            let values: Vec<_> = field.values.par_iter().map(|v| v * factor).collect();
            observation_info = serde_json::json!({"path":file,"sha256":field.sha256,"valid":field.valid.to_rfc3339(),"nx":field.nx,"ny":field.ny,"missing_cells":field.missing_cells});
            (
                Plane::crop(&field.lat, &field.lon, &values, field.nx, None)?,
                format!("{} | {}", spec.label, product),
                named,
                field.valid,
            )
        };
        observed_row.title = observation_title(&observed_name, observed_valid);
        // The observation panel draws no contours: its subtitle names its own valid time and nothing of the model's.
        let observed_subtitle = format!("valid {}", observed_valid.format("%Y-%m-%d %H:%M UTC"));
        let path = layout_path(
            &args.out,
            "cf-grid",
            &row.product,
            &day,
            &format!("observed_{}_{}", row.product, stamp),
        );
        let (observed, observed_geo) =
            render(obs, &observed_row, scale.clone(), &source, &observed_subtitle, Vec::new(), None, &args, path)?;
        if observation_info.is_null() {
            observation_info = serde_json::json!({"path":file});
        }
        let frames: Vec<Option<(u32, u32, u32, u32)>> = [&model_geo, &observed_geo].iter()
            .map(|g| g.as_ref().map(|g| (g.plot_rect_px.x, g.plot_rect_px.y, g.plot_rect_px.width, g.plot_rect_px.height)))
            .collect();
        observation_info["georeference"] =
            serde_json::to_value(observed_geo).map_err(|e| e.to_string())?;
        let panels = [&model, &observed]
            .iter()
            .map(|p| {
                image::ImageReader::open(p)
                    .map_err(|e| e.to_string())?
                    .decode()
                    .map(|i| i.to_rgba8())
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let panels = on_one_frame(panels, &frames);
        // The sheet keeps the model's line; the observation's name follows it only when the two name different
        // quantities (a 1 h model accumulation beside a 6 h observed one).
        let sheet_title = if observed_name == model_name {
            row.title.clone()
        } else {
            format!("{} / {}", row.title, observed_name)
        };
        let header = crate::compare::SheetHeader {
            title: format!("{} ({}) | diagnostic and observation", sheet_title, row.display_units),
            subtitle: format!("{subtitle} | same ladder and extent; native grids"),
        };
        titles["observation"] = serde_json::Value::String(panel_title(&observed_row, &source));
        titles["observation_valid"] = serde_json::Value::String(observed_valid.to_rfc3339());
        titles["sheet"] = serde_json::Value::String(header.title.clone());
        let sheet = crate::compare::compose_sheet(&panels, &header)?;
        let sheet_path = layout_path(
            &args.out,
            "cf-grid",
            &row.product,
            &day,
            &format!("comparison_{}_{}", row.product, stamp),
        );
        rustwx_render::save_rgba_png_profile_with_options(&sheet, &sheet_path, &Default::default())
            .map_err(|e| e.to_string())?;
        println!("RENDERED observation {}", observed.display());
        println!("RENDERED comparison {}", sheet_path.display());
        outputs.extend([observed, sheet_path]);
    }
    let receipt = serde_json::json!({"source_revision":env!("GPUWM_BRIDGE_SOURCE_REV"),"input":args.cf,"variable":args.variable,"source":grid.source,"valid":grid.valid.to_rfc3339(),"grid":[grid.ny,grid.nx],"finite":finite,"range":range,"units":row.display_units,"bounds":args.bounds,"contours":contour_details,"contour_metrics":contour_metrics,"georeference":model_geo,"station_markers":overlays.value_layers.iter().map(|l|l.points.len()).sum::<usize>(),"track_segments":overlays.lines.len(),"observation":observation_info,"titles":titles,"outputs":outputs,"timings_seconds":{"read":read_seconds,"model_render":model_seconds,"observation_render_compose":stage.elapsed().as_secs_f64(),"total":whole.elapsed().as_secs_f64()}});
    if let Some(file) = args.receipt {
        if let Some(p) = file.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        std::fs::write(file, serde_json::to_vec_pretty(&receipt).unwrap())
            .map_err(|e| e.to_string())?;
    }
    println!("FINISHED {receipt}");
    Ok(())
}
pub fn main() -> std::process::ExitCode {
    match parse(std::env::args().skip(1)).and_then(run) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) if e.is_empty() => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("CF render: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
