//! CF diagnostic planes. No model identity or WRF state is synthesized.
use chrono::{DateTime, Duration, NaiveDateTime, Utc};
use netcrust::{File, NcSliceInfo, NcSliceInfoElem, Variable};
use rayon::prelude::*;
use rustwx_render::{Color, ColorScale, DiscreteColorScale, ExtendMode};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Clone, Debug, Deserialize)]
pub struct ProductRow {
    #[serde(default)]
    pub levels: Vec<f64>,
    /// Whose classes the edges are ("EFFIS classes"): written in the subtitle, so nobody takes them for another
    /// agency's.
    #[serde(default)]
    pub class_standard: Option<String>,
    /// A name per class, lowest first: on the bar beside its edges where every name fits.
    #[serde(default)]
    pub class_names: Vec<String>,
    /// The quantity means nothing over open water: left blank there when the file carries a land mask.
    #[serde(default)]
    pub land_only: bool,
    /// Title the map with the product first, then the file's `source`.
    #[serde(default)]
    pub title_first: bool,
    pub names: Vec<String>,
    pub standard_names: Vec<String>,
    pub product: String,
    pub title: String,
    /// Prefix the table title with the selected record's accumulation duration when known.
    #[serde(default)]
    pub accumulation: bool,
    pub recipe: Option<String>,
    pub default_units: String,
    pub display_units: String,
    pub unit_factors: BTreeMap<String, f64>,
    pub contour_level: Option<f64>,
    pub observation_product: Option<String>,
    pub scale: Option<CfScale>,
    /// Optional symmetric half-range for diverging recipes (`-half_range .. +half_range`).
    /// When omitted on a diverging recipe, `scale_for_values` fits a clean symmetric range
    /// around zero from the field's finite values.
    #[serde(default)]
    pub half_range: Option<f64>,
}
/// Optional physical-unit ladder supplied by a CF product row.
#[derive(Clone, Debug, Deserialize)]
pub struct CfScale {
    pub levels: Vec<f64>,
    pub colors: Vec<[u8; 3]>,
    /// Values under this (display units) are left blank instead of clamped into the first colour. Without it a
    /// dry precipitation window (a field of zeros) painted the whole domain in the first band, which reads as
    /// rain (WOOF-NAM qpf_1h dry hours on gpuwm 2.9.11/2.9.12, 2026-11-05: the key was silently dropped).
    /// Absent = no mask, as before.
    #[serde(default)]
    pub mask_below: Option<f64>,
}
impl CfScale {
    fn color_scale(&self) -> Result<ColorScale, String> {
        if self.levels.len() < 2 || self.colors.len() + 1 != self.levels.len()
            || self.levels.iter().any(|v| !v.is_finite())
            || self.levels.windows(2).any(|v| v[0] >= v[1]) {
            return Err("CF scale needs increasing finite levels and one RGB color per interval".into());
        }
        if self.mask_below.is_some_and(|v| !v.is_finite()) {
            return Err("CF scale mask_below must be a finite value in display units".into());
        }
        Ok(ColorScale::Discrete(DiscreteColorScale {
            levels: self.levels.clone(),
            colors: self.colors.iter().map(|[r,g,b]| Color::rgba(*r,*g,*b,255)).collect(),
            extend: ExtendMode::Both,
            mask_below: self.mask_below,
        }))
    }
}

/// The colours of `classes` classes that bring none of their own: the nine-step blue to red ladder, as it is for nine
/// classes and sampled evenly end to end for any other number.
fn class_colors(classes: usize) -> Vec<Color> {
    const LADDER: [[u8; 3]; 9] = [[49,54,149],[69,117,180],[116,173,209],[171,217,233],
        [224,243,248],[254,224,144],[253,174,97],[244,109,67],[165,0,38]];
    let last = LADDER.len() - 1;
    (0..classes).map(|class| {
        let place = if classes == 1 { last as f64 / 2.0 } else { (class * last) as f64 / (classes - 1) as f64 };
        let (low, part) = ((place.floor() as usize).min(last - 1), place);
        let part = part - low as f64;
        let mix = |k: usize| (f64::from(LADDER[low][k]) * (1.0 - part) + f64::from(LADDER[low + 1][k]) * part).round() as u8;
        Color::rgba(mix(0), mix(1), mix(2), 255)
    }).collect()
}

impl ProductRow {
    pub(crate) fn label_window(&mut self, seconds: Option<u32>) {
        if self.accumulation && let Some(s) = seconds.filter(|&s| s > 0) {
            let duration = if s % 3600 == 0 {
                format!("{} h", s / 3600)
            } else if s % 60 == 0 {
                format!("{} min", s / 60)
            } else {
                format!("{s} s")
            };
            self.title = format!("{duration} {}", self.title.to_ascii_lowercase());
        }
    }

    pub fn factor(&self, units: &str) -> Result<f64, String> {
        self.unit_factors.get(units).copied().ok_or_else(|| {
            format!(
                "{}: units {units:?} have no conversion to {} in the CF product table",
                self.product, self.display_units
            )
        })
    }
    pub fn is_diverging(&self) -> bool {
        self.scale.is_none()
            && self.levels.is_empty()
            && self
                .recipe
                .as_deref()
                .and_then(crate::scales::diverging_recipe)
                .is_some()
    }

    /// Whether the row names its own class edges (`levels`, or a `scale` with its own colours).
    ///
    /// Such a row is drawn in those classes: one colour per class on the map, the same colours in equal bands on the
    /// bar, a label at every edge. Breakage this prevents: drawn as a smooth ramp, colour followed the value's place
    /// between the first and the last edge, and the edges between them did nothing. A Duff Moisture Code of 40, the
    /// third of six classes, was painted in the blue of the first.
    pub fn names_its_classes(&self) -> bool {
        self.scale.is_some() || !self.levels.is_empty()
    }

    /// The classes this row's edges make.
    fn class_count(&self) -> usize {
        self.scale.as_ref().map_or(&self.levels, |scale| &scale.levels).len().saturating_sub(1)
    }

    /// Give the renderer the row's class names. A list that does not name every class is refused.
    pub fn name_classes(&self) -> Result<(), String> {
        if !self.class_names.is_empty() && self.class_names.len() != self.class_count() {
            return Err(format!("CF row {:?}: {} class_names for {} classes",
                self.product, self.class_names.len(), self.class_count()));
        }
        rustwx_render::name_bands(&self.product, &self.class_names);
        Ok(())
    }

    /// Put a value that is exactly an edge in the class above it, where the bar's own rule puts it.
    ///
    /// The plane is FP32 and the edges FP64. 15.7 reads back as 15.69999981, under the edge it was meant to be, and the
    /// point was painted in the class below. Such a value is raised by one FP32 step; every other value is untouched.
    pub fn settle_on_edges(&self, values: &mut [f32]) {
        let edges = self.scale.as_ref().map_or(&self.levels, |scale| &scale.levels);
        values.par_iter_mut().for_each(|value| {
            let above = edges.partition_point(|edge| *edge <= f64::from(*value));
            if edges.get(above).is_some_and(|edge| *edge as f32 == *value) {
                *value = value.next_up();
            }
        });
    }

    pub fn scale(&self) -> Result<ColorScale, String> {
        self.scale_for_values(&[])
    }

    pub fn scale_for_values(&self, values: &[f32]) -> Result<ColorScale, String> {
        if let Some(scale) = &self.scale { return scale.color_scale(); }
        if !self.levels.is_empty() {
            if self.levels.len() < 2 || self.levels.iter().any(|v| !v.is_finite())
                || self.levels.windows(2).any(|p| p[0] >= p[1]) {
                return Err(format!(
                    "CF row {:?}: levels need two or more increasing finite edges", self.product));
            }
            return Ok(ColorScale::Discrete(rustwx_render::DiscreteColorScale {
                levels: self.levels.clone(),
                colors: class_colors(self.levels.len() - 1),
                extend: rustwx_render::ExtendMode::Both, mask_below: None,
            }));
        }
        match self.recipe.as_deref() {
            Some(slug) => {
                if let Some((palette, default_hr)) = crate::scales::diverging_recipe(slug) {
                    let hr = match self.half_range {
                        Some(h) if h.is_finite() && h > 0.0 => h,
                        Some(h) => {
                            return Err(format!(
                                "CF diverging row {:?} half_range must be positive and finite, got {h}",
                                self.product
                            ));
                        }
                        None if !values.is_empty() => {
                            crate::scales::diverging_half_range(values, default_hr)
                        }
                        None => default_hr,
                    };
                    return Ok(crate::scales::diverging_scale(palette, hr));
                }
                let recipe = rustwx_models::plot_recipe(slug)
                    .ok_or_else(|| format!("unknown production recipe {slug}"))?;
                let selector = recipe
                    .filled
                    .selector
                    .ok_or("recipe has no fill selector")?;
                // The ladder of the units the row's values are in: metric values (degrees C, mm) take the
                // renderer's metric ladder, as the engine's own maps of the same place do (render-anywhere item 62).
                let units = rustwx_products::direct::unit_system_of_fill_units(
                    recipe,
                    selector,
                    &self.display_units,
                );
                let _units = rustwx_products::plot_design::enter_unit_system(units);
                Ok(
                    rustwx_products::plot_design::operational_fill_scale_for_recipe(
                        recipe, selector,
                    ),
                )
            }
            None => Ok(crate::scales::smooth_probability_scale()),
        }
    }
}
pub fn product_rows(path: Option<&Path>) -> Result<Vec<ProductRow>, String> {
    let text = match path {
        Some(p) => std::fs::read_to_string(p).map_err(|e| e.to_string())?,
        None => include_str!("../data/cf-products.json").to_string(),
    };
    serde_json::from_str(&text).map_err(|e| format!("CF product table: {e}"))
}
pub fn resolve<'a>(
    rows: &'a [ProductRow],
    name: &str,
    standard: &str,
) -> Result<&'a ProductRow, String> {
    let named: Vec<_> = rows
        .iter()
        .filter(|r| r.names.iter().any(|n| n == name))
        .collect();
    let selected = if named.is_empty() {
        rows.iter()
            .filter(|r| r.standard_names.iter().any(|n| n == standard))
            .collect()
    } else {
        named
    };
    match selected.as_slice() {
        [row] => Ok(row),
        [] => Err(format!(
            "no CF product row for {name:?} / {standard:?}; add a table row"
        )),
        _ => Err(format!(
            "ambiguous CF product rows for {name:?} / {standard:?}"
        )),
    }
}
fn text(var: &Variable, key: &str) -> String {
    var.attribute(key)
        .and_then(|a| a.as_string())
        .unwrap_or("")
        .to_string()
}
pub fn moment(value: &str) -> Result<DateTime<Utc>, String> {
    if let Ok(t) = DateTime::parse_from_rfc3339(value) {
        return Ok(t.with_timezone(&Utc));
    }
    let value = value
        .trim()
        .trim_end_matches(" UTC")
        .trim_end_matches('Z')
        .replace(' ', "T");
    for fmt in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%dT%H:%M"] {
        if let Ok(t) = NaiveDateTime::parse_from_str(&value, fmt) {
            return Ok(t.and_utc());
        }
    }
    if let Ok(day) = chrono::NaiveDate::parse_from_str(&value, "%Y-%m-%d") {
        return Ok(day.and_hms_opt(0, 0, 0).unwrap().and_utc());
    }
    Err(format!("invalid UTC time {value:?}"))
}
fn unit_seconds(unit: &str) -> Option<f64> {
    Some(match unit {
        "seconds" | "second" | "s" => 1.0,
        "minutes" | "minute" | "min" => 60.0,
        "hours" | "hour" | "h" | "hr" | "hrs" => 3600.0,
        "days" | "day" | "d" => 86400.0,
        "milliseconds" => 0.001,
        "microseconds" => 0.000001,
        _ => return None,
    })
}

fn duration_seconds(seconds: f64) -> Option<u32> {
    let rounded = seconds.round();
    (rounded >= 1. && rounded <= u32::MAX as f64).then_some(rounded as u32)
}

// A time coordinate's origin and the sampling interval in cell_methods need not
// be the start or the duration of a total. Only use an explicit duration.
fn named_duration(name: &str) -> Option<u32> {
    let name = name.to_ascii_lowercase();
    let mut words = name.split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .filter(|word| !word.is_empty());
    let mut duration = None;
    while let Some(word) = words.next() {
        let index = word.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(word.len());
        let (number, suffix) = word.split_at(index);
        let Ok(value) = number.parse::<f64>() else { continue };
        // Ignore ambiguous labels such as "6-24 hour" and "1 day 6 hours".
        if duration.is_some() {
            return None;
        }
        let unit = if suffix.is_empty() { words.next()? } else { suffix };
        duration = Some(duration_seconds(value * unit_seconds(unit)?)?);
    }
    duration
}

fn cf_times(file: &File, var: &Variable) -> Result<Vec<DateTime<Utc>>, String> {
    let calendar = text(var, "calendar");
    if !["", "standard", "gregorian", "proleptic_gregorian"].contains(&calendar.as_str()) {
        return Err(format!(
            "calendar {calendar:?} cannot be matched to UTC observations"
        ));
    }
    let units = text(var, "units");
    let (unit, origin) = units
        .split_once(" since ")
        .ok_or("CF time requires '<unit> since <origin>'")?;
    let seconds = unit_seconds(unit)
        .ok_or_else(|| format!("unsupported CF time unit {unit}"))?;
    let origin = moment(origin)?;
    file.read_f64(var.name())
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|v| {
            // A valid reference may be thousands of years before the data.
            // Keep whole seconds separate so an i64 nanosecond span does not
            // impose an artificial 292-year limit on CF reference epochs.
            let offset = v * seconds;
            if !offset.is_finite() || offset.abs() >= i64::MAX as f64 {
                return Err("CF time offset exceeds UTC range".into());
            }
            let whole = Duration::try_seconds(offset.trunc() as i64)
                .ok_or("CF time offset exceeds UTC range")?;
            let fraction = Duration::nanoseconds((offset.fract() * 1e9).round() as i64);
            let delta = whole.checked_add(&fraction).ok_or("CF time overflow")?;
            origin.checked_add_signed(delta).ok_or("CF time overflow".into())
        })
        .collect()
}
fn coordinate(vars: &[Variable], standard: &str, aliases: &[&str]) -> Result<Variable, String> {
    vars.iter()
        .find(|v| text(v, "standard_name") == standard)
        .or_else(|| vars.iter().find(|v| aliases.contains(&v.name())))
        .cloned()
        .ok_or_else(|| format!("CF file has no {standard} coordinate"))
}

pub struct CfGrid {
    file: File,
    pub nx: usize,
    pub ny: usize,
    pub lat: Vec<f32>,
    pub lon: Vec<f32>,
    pub valid: DateTime<Utc>,
    pub source: String,
    time_var: Variable,
    time_index: usize,
    spatial_dims: [String; 2],
    /// Source index after row seam rotation. Applied to every plane.
    order: Vec<usize>,
    /// Whether each row is a cyclic longitude axis (1-D coordinates, or 2-D ones that repeat one axis on every
    /// row), which open() and recenter() may reverse and rotate at the seam. A curvilinear grid's column order is
    /// its mesh and is never changed (see `rectilinear`).
    cyclic: bool,
}
impl CfGrid {
    pub fn open(path: &Path, valid: Option<DateTime<Utc>>) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let vars = file.variables().map_err(|e| e.to_string())?;
        let latvar = coordinate(&vars, "latitude", &["lat", "latitude", "XLAT"])?;
        let lonvar = coordinate(&vars, "longitude", &["lon", "longitude", "XLONG"])?;
        let timevar = coordinate(&vars, "time", &["time", "valid_time"])?;
        if timevar.ndim() != 1 {
            return Err("CF time must have one dimension".into());
        }
        let times = cf_times(&file, &timevar)?;
        let ti = match valid {
            Some(t) => times
                .iter()
                .position(|v| *v == t)
                .ok_or_else(|| format!("{} has no valid time {t}", path.display()))?,
            None => 0,
        };
        let stamp = *times.get(ti).ok_or("empty CF time axis")?;
        let a = file
            .read_array_f64(latvar.name())
            .map_err(|e| e.to_string())?;
        let b = file
            .read_array_f64(lonvar.name())
            .map_err(|e| e.to_string())?;
        let (ny, nx, spatial_dims) = match (a.shape(), b.shape()) {
            ([ny], [nx]) => (
                *ny as usize,
                *nx as usize,
                [
                    latvar.dimensions()[0].name().into(),
                    lonvar.dimensions()[0].name().into(),
                ],
            ),
            ([ny, nx], [by, bx])
                if ny == by
                    && nx == bx
                    && latvar
                        .dimensions()
                        .iter()
                        .map(|d| d.name())
                        .eq(lonvar.dimensions().iter().map(|d| d.name())) =>
            {
                (
                    *ny as usize,
                    *nx as usize,
                    [
                        latvar.dimensions()[0].name().into(),
                        latvar.dimensions()[1].name().into(),
                    ],
                )
            }
            _ => {
                return Err("CF latitude/longitude must be 1-D axes or matching 2-D arrays".into());
            }
        };
        if ny < 2 || nx < 2 {
            return Err("a map needs at least two latitude rows and longitude columns".into());
        }
        let axes = a.ndim() == 1;
        let mut lat: Vec<f32> = (0..ny * nx)
            .into_par_iter()
            .map(|i| a.values()[if axes { i / nx } else { i }] as f32)
            .collect();
        let mut lon: Vec<f32> = (0..ny * nx)
            .into_par_iter()
            .map(|i| {
                ((b.values()[if axes { i % nx } else { i }] + 180.).rem_euclid(360.) - 180.) as f32
            })
            .collect();
        if lat.par_iter().any(|x| !x.is_finite() || x.abs() > 90.)
            || lon.par_iter().any(|x| !x.is_finite())
        {
            return Err("nonfinite or invalid CF grid coordinates".into());
        }
        let cyclic = axes || rectilinear(&lat, &lon, nx);
        let mut order: Vec<usize> = (0..ny * nx).into_par_iter().collect();
        lat.par_chunks_mut(nx)
            .zip(lon.par_chunks_mut(nx))
            .zip(order.par_chunks_mut(nx))
            .filter(|_| cyclic)
            .for_each(|((a, b), idx)| {
                // A westward axis must be reversed together with its values
                // before locating the cyclic seam.
                if b.windows(2)
                    .find(|p| (p[1] - p[0]).abs() < 180. && p[1] != p[0])
                    .is_some_and(|p| p[1] < p[0])
                {
                    a.reverse();
                    b.reverse();
                    idx.reverse();
                }
                if let Some(k) = b.windows(2).position(|p| p[1] - p[0] < -180.) {
                    a.rotate_left(k + 1);
                    b.rotate_left(k + 1);
                    idx.rotate_left(k + 1);
                }
            });
        let source = file
            .attribute("source")
            .and_then(|a| a.as_string().map(str::to_string))
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                format!(
                    "CF diagnostic {}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                )
            });
        Ok(Self {
            file,
            nx,
            ny,
            lat,
            lon,
            valid: stamp,
            source,
            time_var: timevar,
            time_index: ti,
            spatial_dims,
            order,
            cyclic,
        })
    }
    /// Keep coordinates and field indices together across a requested map seam.
    /// A curvilinear grid's longitudes are only rewrapped around `center`: its rows keep their order, so a row
    /// that crosses the requested seam or a pole keeps its neighbours (each cell is drawn in the map projection,
    /// where a longitude and itself plus 360 are one place).
    pub fn recenter(&mut self, center: f64) {
        let cyclic = self.cyclic;
        self.lat.par_chunks_mut(self.nx)
            .zip(self.lon.par_chunks_mut(self.nx))
            .zip(self.order.par_chunks_mut(self.nx))
            .for_each(|((lat, lon), order)| {
                for x in lon.iter_mut() {
                    *x = ((*x as f64 - center + 180.).rem_euclid(360.) - 180. + center) as f32;
                }
                if !cyclic {
                    return;
                }
                if let Some(k) = lon.windows(2).position(|p| p[1] - p[0] < -180.) {
                    lat.rotate_left(k + 1);
                    lon.rotate_left(k + 1);
                    order.rotate_left(k + 1);
                }
            });
    }
    fn accumulation_seconds(&self, var: &Variable) -> Option<u32> {
        let time = &self.time_var;
        let bounds = text(time, "bounds");
        let time_dim = time.dimensions()[0].name();
        if !bounds.is_empty() && var.dimensions().iter().any(|d| d.name() == time_dim) {
            let edges = self.file.variable(&bounds)?;
            let [axis, pair] = edges.dimensions() else { return None };
            if axis.name() != time_dim || pair.len() != 2 {
                return None;
            }
            let selection = NcSliceInfo { selections: vec![
                NcSliceInfoElem::Index(self.time_index as u64),
                NcSliceInfoElem::Slice { start: 0, end: 2, step: 1 },
            ] };
            let data = self.file.read_array_f64_slice(&bounds, &selection).ok()?;
            let [lo, hi] = data.values() else { return None };
            if ["_FillValue", "missing_value"].iter()
                .filter_map(|key| edges.attribute(key).and_then(|a| a.as_f64()))
                .any(|v| v == *lo || v == *hi)
            {
                return None;
            }
            // Bounds inherit the coordinate's units. A packed offset cancels in the difference.
            let units = text(time, "units");
            let scale = edges.attribute("scale_factor").and_then(|a| a.as_f64()).unwrap_or(1.);
            let seconds = unit_seconds(units.split_once(" since ")?.0)?;
            return duration_seconds(((hi - lo) * scale).abs() * seconds);
        }
        for (key, scale) in [("accumulation_seconds", 1.), ("accumulation_hours", 3600.)] {
            if let Some(attr) = var.attribute(key) {
                return duration_seconds(attr.as_f64()? * scale);
            }
        }
        named_duration(&text(var, "long_name"))
    }

    /// The accumulation window of variable `name` in seconds, when the file says it (time bounds, an attribute, or
    /// the long name); None for a variable that is not there or says no window.
    pub fn accumulation_window(&self, name: &str) -> Option<u32> {
        self.accumulation_seconds(&self.file.variable(name)?)
    }

    pub fn field(&self, name: &str, rows: &[ProductRow]) -> Result<(Vec<f32>, ProductRow), String> {
        let var = self
            .file
            .variable(name)
            .ok_or_else(|| format!("no CF variable {name}"))?;
        let mut row = resolve(rows, name, &text(&var, "standard_name"))?.clone();
        if row.accumulation {
            row.label_window(self.accumulation_seconds(&var));
        }
        let units = text(&var, "units");
        let factor = row.factor(if units.is_empty() {
            &row.default_units
        } else {
            &units
        })?;
        let dims: Vec<_> = var.dimensions().iter().map(|d| d.name()).collect();
        let spatial: Vec<_> = self.spatial_dims.iter().map(String::as_str).collect();
        let spatial_start = dims.len().checked_sub(spatial.len())
            .ok_or_else(|| format!("{name}: dimensions {dims:?} lack the CF spatial grid"))?;
        if dims[spatial_start..] != spatial {
            return Err(format!(
                "{name}: dimensions {dims:?} do not end in the CF spatial grid {spatial:?}"
            ));
        }
        let mut selections = Vec::with_capacity(dims.len());
        for (i, dimension) in var.dimensions().iter().enumerate() {
            let selection = if i >= spatial_start {
                NcSliceInfoElem::Slice { start: 0, end: u64::MAX, step: 1 }
            } else if dimension.name() == self.time_var.dimensions()[0].name() {
                NcSliceInfoElem::Index(self.time_index as u64)
            } else if dimension.len() == 1 {
                // Extra producer axes are unambiguous only when singleton.
                // Do not silently choose a member, level or forecast lead.
                NcSliceInfoElem::Index(0)
            } else {
                return Err(format!(
                    "{name}: nonspatial dimension {:?} has length {}; select one plane explicitly",
                    dimension.name(), dimension.len()
                ));
            };
            selections.push(selection);
        }
        let selection = NcSliceInfo { selections };
        let data = self
            .file
            .read_array_f64_slice(name, &selection)
            .map_err(|e| e.to_string())?;
        if data.len() != self.nx * self.ny {
            return Err(format!("{name}: coordinate and value shapes differ"));
        }
        // Promoted reads preserve stored words. Mask before CF unpacking.
        let scale = var
            .attribute("scale_factor")
            .and_then(|a| a.as_f64())
            .unwrap_or(1.);
        let offset = var
            .attribute("add_offset")
            .and_then(|a| a.as_f64())
            .unwrap_or(0.);
        let missing: Vec<_> = ["_FillValue", "missing_value"]
            .iter()
            .filter_map(|k| var.attribute(k))
            .flat_map(|a| a.value().as_f64_vec().unwrap_or_default())
            .collect();
        let values = self
            .order
            .par_iter()
            .map(|&i| {
                let v = data.values()[i];
                if !v.is_finite() || missing.contains(&v) {
                    f32::NAN
                } else {
                    ((v * scale + offset) * factor) as f32
                }
            })
            .collect();
        Ok((values, row))
    }
}

impl CfGrid {
    /// Blank a `land_only` row over water, by the file's own land mask: `land_binary_mask` or `land_area_fraction`, or
    /// a variable named as the models name theirs. Under half land is water. Says in one line when there is no mask.
    /// Returns whether any point was blanked.
    pub fn blank_water(&self, row: &ProductRow, values: &mut [f32]) -> Result<bool, String> {
        if !row.land_only {
            return Ok(false);
        }
        let vars = self.file.variables().map_err(|e| e.to_string())?;
        let mask = vars.iter()
            .find(|v| ["land_binary_mask", "land_area_fraction"].contains(&text(v, "standard_name").as_str()))
            .or_else(|| vars.iter().find(|v| ["LANDMASK", "land_sea_mask", "lsm"].contains(&v.name())));
        let Some(mask) = mask else {
            eprintln!("CF {}: the file has no land mask, so open water is coloured too", row.product);
            return Ok(false);
        };
        let name = mask.name().to_owned();
        let plain = ProductRow {
            names: vec![name.clone()], standard_names: Vec::new(), accumulation: false,
            unit_factors: [text(mask, "units"), row.default_units.clone()].into_iter().map(|unit| (unit, 1.0)).collect(),
            ..row.clone()
        };
        let (land, _) = self.field(&name, &[plain])?;
        values.par_iter_mut().zip(&land).for_each(|(value, land)| if *land < 0.5 { *value = f32::NAN; });
        Ok(land.par_iter().any(|land| *land < 0.5))
    }
}

/// Whether 2-D coordinates are one longitude axis repeated on every row, with one latitude along each row: a
/// regular grid written out in full, whose rows are cyclic longitude axes like 1-D coordinates. Any other 2-D grid
/// is curvilinear (a rotated or projected model grid), and its rows are not longitude axes: reversing a row that
/// runs west, or rotating one at the -180/180 seam, breaks its mesh. Breakage it prevents: a WOOF-NAM box holding
/// the North Pole drew every row past the pole reversed (they run west there) and the rows across the seam rotated,
/// so a quarter of the map was stripes and the rest of the far half mirrored, with a 10 to 15 hPa seam through the
/// pole (88.9N 0E, 2,000 km, gpuwm 2.9.13, 2026-11-13); a box across 180 lost the cells east of it the same way.
fn rectilinear(lat: &[f32], lon: &[f32], nx: usize) -> bool {
    let axis = &lon[..nx];
    lat.par_chunks(nx).zip(lon.par_chunks(nx)).all(|(a, b)| {
        a.iter().all(|v| (v - a[0]).abs() <= 1e-4) && b.iter().zip(axis).all(|(v, w)| (v - w).abs() <= 1e-4)
    })
}

/// A rectangle of source indices. The panel frame itself uses the exact requested bounds.
pub fn window(
    lat: &[f32],
    lon: &[f32],
    nx: usize,
    bounds: Option<(f64, f64, f64, f64)>,
) -> Result<Vec<usize>, String> {
    let Some((w, e, s, n)) = bounds else {
        return Ok((0..lat.len()).into_par_iter().collect());
    };
    let (mut j0, mut j1, mut i0, mut i1) = (0..lat.len())
        .into_par_iter()
        .filter(|&i| {
            let x = lon[i] as f64;
            x >= w && x <= e && lat[i] as f64 >= s && lat[i] as f64 <= n
        })
        .map(|k| (k / nx, k / nx, k % nx, k % nx))
        .reduce(
            || (usize::MAX, 0, usize::MAX, 0),
            |(a, b, c, d), (e, f, g, h)| (a.min(e), b.max(f), c.min(g), d.max(h)),
        );
    if j0 == usize::MAX {
        return Err("bounds do not intersect the diagnostic grid".into());
    }
    j0 = j0.saturating_sub(1);
    j1 = (j1 + 1).min(lat.len() / nx - 1);
    i0 = i0.saturating_sub(1);
    i1 = (i1 + 1).min(nx - 1);
    let width = i1 - i0 + 1;
    Ok((0..(j1 - j0 + 1) * width)
        .into_par_iter()
        .map(|k| (j0 + k / width) * nx + i0 + k % width)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn custom_fire_levels_are_valid_and_cover_physical_values() {
        let rows = product_rows(None).unwrap();
        for name in ["fwi_ffmc", "fwi_dmc", "fwi_dc", "fwi_isi", "fwi_bui", "fwi_fwi", "kbdi", "nfdrs_mc1", "nfdrs_mc10", "nfdrs_mc100", "nfdrs_mc1000", "nfdrs_live_herb", "nfdrs_live_wood", "nfdrs_gsi", "nfdrs_erc", "nfdrs_bi", "nfdrs_sc"] {
            let mut row = resolve(&rows, name, "").unwrap().clone();
            assert_eq!(row.factor(&row.default_units).unwrap(), 1.);
            assert!(row.scale().is_ok());
            if let Some(own) = row.scale.take() {
                row.levels = own.levels;
                row.class_names.clear();
            }
            assert!(row.levels.last().unwrap() > &0.);
            row.levels[1] = row.levels[0];
            assert!(row.scale().is_err());
            row.levels.clear();
            row.levels.push(f64::NAN);
            assert!(row.scale().is_err());
        }
    }
    /// Rows that name their own edges: the packaged fire rows, WOOF-NAM's updraft and rain tables (uneven, and all but
    /// the first step even), and counts other than ten. On the map every value takes its own class's colour.
    #[test]
    fn a_row_that_names_its_edges_gives_every_class_its_own_colour() {
        let rows = product_rows(None).unwrap();
        let packaged = resolve(&rows, "fwi_dmc", "").unwrap().clone();
        let base = ProductRow {
            levels: packaged.scale.as_ref().unwrap().levels.clone(), scale: None, class_names: Vec::new(), ..packaged.clone()
        };
        let mut cases = vec![packaged, base.clone(), resolve(&rows, "kbdi", "").unwrap().clone()];
        for levels in [
            vec![0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
            vec![0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0],
            vec![0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            vec![0.0, 5.0, 100.0],
            vec![0.0, 1.0],
            (0..31).map(|i| f64::from(i * i)).collect(),
        ] {
            cases.push(ProductRow { levels, ..base.clone() });
        }
        for row in cases {
            assert!(row.names_its_classes());
            let scale = row.scale().unwrap().resolved_discrete();
            assert_eq!(scale.levels, *row.scale.as_ref().map_or(&row.levels, |own| &own.levels));
            assert_eq!(scale.colors.len() + 1, scale.levels.len());
            for pair in scale.colors.windows(2) {
                assert_ne!(pair[0], pair[1], "{:?}: two classes read alike", row.levels);
            }
            let options = rustwx_render::ColormapBuildOptions {
                legend: rustwx_render::LegendControls {
                    mode: rustwx_render::LegendMode::Thresholds, ..Default::default() },
                ..Default::default()
            };
            let map = rustwx_render::build_colormap(&ColorScale::Discrete(scale.clone()), options);
            let bands = scale.colors.len() as f64;
            for (class, edges) in scale.levels.windows(2).enumerate() {
                let middle = (edges[0] + edges[1]) / 2.0;
                let want = scale.colors[class];
                let fill = map.map(middle);
                let bar = map.legend_colors_for_display()[class];
                // Exactly on the lower edge: this class, on the map (through FP32) and on the bar.
                let mut on_edge = [edges[0] as f32];
                row.settle_on_edges(&mut on_edge);
                let fill_on_edge = map.map(f64::from(on_edge[0]));
                assert_eq!((fill_on_edge.r, fill_on_edge.g, fill_on_edge.b), (want.r, want.g, want.b), "map at {}", edges[0]);
                assert!((f64::from(on_edge[0]) - edges[0]).abs() <= edges[0].abs() * 2.4e-7, "{edges:?}");
                let bar_on_edge = rustwx_render::legend_color_at_rel(
                    &map, rustwx_render::LegendMode::Thresholds, (class as f64 + 1e-9) / bands);
                assert_eq!((bar_on_edge.r, bar_on_edge.g, bar_on_edge.b), (want.r, want.g, want.b), "bar at {}", edges[0]);
                assert!((map.legend_fraction(edges[0]).unwrap() - class as f64 / bands).abs() < 1e-12, "bar of {edges:?}");
                assert_eq!((fill.r, fill.g, fill.b), (want.r, want.g, want.b), "fill of {edges:?}");
                assert_eq!((bar.r, bar.g, bar.b), (want.r, want.g, want.b), "bar of {edges:?}");
            }
        }
        // The edge that FP32 stores low is the one that fell into the class below.
        assert!(f64::from(15.7_f32) < 15.7);
        let mut values = [15.7_f32, 15.6, 15.8, f32::NAN, 0.0, 400.0];
        base.settle_on_edges(&mut values);
        assert!(f64::from(values[0]) > 15.7 && values[1] == 15.6 && values[2] == 15.8);
        assert!(values[3].is_nan() && values[4] == 0.0 && values[5] == 400.0);
        let ten = ProductRow { levels: (0..10).map(f64::from).collect(), ..base.clone() }.scale().unwrap().resolved_discrete();
        assert_eq!(ten.colors[0], Color::rgba(49, 54, 149, 255));
        assert_eq!(ten.colors[4], Color::rgba(224, 243, 248, 255));
        assert_eq!(ten.colors[8], Color::rgba(165, 0, 38, 255));
        let error = ProductRow { levels: vec![1.0], ..base }.scale().unwrap_err();
        assert!(error.contains("fwi_dmc") && error.contains("two or more"), "{error}");
        assert!(!resolve(&rows, "refc", "").unwrap().names_its_classes());
        // The published classes: EFFIS for the FWI family, the 200-point stages for KBDI.
        for (name, inner) in [
            ("fwi_ffmc", [82.7, 86.1, 89.2, 93.0, 96.0]), ("fwi_dmc", [15.7, 27.9, 53.1, 83.6, 160.7]),
            ("fwi_dc", [256.1, 334.1, 450.6, 600.0, 749.4]), ("fwi_isi", [3.2, 5.0, 7.5, 13.4, 26.8]),
            ("fwi_bui", [24.2, 40.7, 73.3, 133.1, 193.1]), ("fwi_fwi", [11.2, 21.3, 38.0, 50.0, 70.0]),
        ] {
            let scale = resolve(&rows, name, "").unwrap().scale().unwrap().resolved_discrete();
            assert_eq!(scale.levels[1..6], inner, "{name}");
            // Green, then yellow to near black, each class darker than the one before it: the order reads in grey.
            let light = |c: &Color| {
                let part = |v: u8| ((f64::from(v) / 255.0 + 0.055) / 1.055).powf(2.4);
                116.0 * (0.2126 * part(c.r) + 0.7152 * part(c.g) + 0.0722 * part(c.b)).cbrt() - 16.0
            };
            assert!(scale.colors[1..].windows(2).all(|pair| light(&pair[0]) > light(&pair[1]) + 15.0), "{name}");
            assert!((light(&scale.colors[0]) - light(&scale.colors[1])).abs() > 10.0
                && (light(&scale.colors[0]) - light(&scale.colors[2])).abs() > 10.0, "{name}: low reads as its own grey");
        }
        // Only the rows whose classes are published name them, and say whose they are.
        for row in &rows {
            let effis = row.product.starts_with("fwi_");
            assert_eq!(row.class_standard.as_deref(), effis.then_some("EFFIS classes"), "{}", row.product);
            assert_eq!(row.class_names.len(), if effis { 6 } else { 0 }, "{}", row.product);
            assert!(row.name_classes().is_ok(), "{}", row.product);
            let fire = effis || row.product.starts_with("nfdrs_") || row.product == "kbdi";
            assert_eq!((row.land_only, row.title_first), (fire, fire), "{}", row.product);
        }
        let mut short = resolve(&rows, "fwi_fwi", "").unwrap().clone();
        short.class_names.pop();
        let error = short.name_classes().unwrap_err();
        assert!(error.contains("fwi_fwi") && error.contains("5 class_names for 6 classes"), "{error}");
        // Fuel moisture: dry is the danger, so the low end is hot and the high end cool. Drawn the other way round, a
        // snowy range was deep red and the dry hills above Los Angeles blue on the day they burned.
        for name in ["nfdrs_mc1", "nfdrs_mc10", "nfdrs_mc100", "nfdrs_mc1000", "nfdrs_live_herb", "nfdrs_live_wood"] {
            let colors = resolve(&rows, name, "").unwrap().scale().unwrap().resolved_discrete().colors;
            let (dry, wet) = (colors[0], colors[colors.len() - 1]);
            assert!(colors.len() == 9 && dry.r > 150 && dry.b < 60 && wet.b > 140 && wet.r < 60, "{name}");
        }
        for stage in [200.0, 400.0, 600.0, 800.0] {
            assert!(resolve(&rows, "kbdi", "").unwrap().levels.contains(&stage));
        }
    }
    /// render-anywhere item 62 (Fiji, Sabah, Riau and the Cape, 22 Nov 2026): the map kit hands the CF door 2 m
    /// temperatures in degrees C under the renderer's own 2m_temperature recipe. The door coloured them on the US
    /// ladder (-60 to 120, read as F), so 25-30 C, the tropics' whole range, came out the pale blues of 25-30 F and
    /// the kit could not draw the engine's warm metric ladder. Now a row in degrees C takes the metric ladder (-50 to
    /// 50 C, red-orange at 27 C), a row in F keeps the US one, and a kit scale's mask_below leaves dry cells blank.
    #[test]
    fn a_recipe_row_in_degrees_c_takes_the_metric_ladder_and_a_scale_keeps_its_mask() {
        let row = |units: &str| ProductRow {
            levels: vec![],
            class_standard: None,
            class_names: vec![],
            land_only: false,
            title_first: false,
            accumulation: false,
            names: vec!["f".into()],
            standard_names: vec![],
            product: "t2m".into(),
            title: "2 m temperature".into(),
            recipe: Some("2m_temperature".into()),
            default_units: units.into(),
            display_units: units.into(),
            unit_factors: [(units.to_string(), 1.0)].into_iter().collect(),
            contour_level: None,
            observation_product: None,
            scale: None,
            half_range: None,
        };
        let colour_at = |scale: &ColorScale, v: f64| {
            let d = scale.resolved_discrete();
            let i = d.levels.windows(2).position(|w| w[0] <= v && v < w[1]).expect("inside the ladder");
            (d.levels[0], *d.levels.last().unwrap(), d.colors[i])
        };
        let (lo, hi, c) = colour_at(&row("\u{b0}C").scale().unwrap(), 27.25);
        assert!(lo >= -50.5 && hi <= 50.5, "a degrees C row: ladder {lo}..{hi} (want the metric -50..50 C)");
        assert!(c.r > 180 && c.g < 110 && c.b < 90, "27 C on the metric ladder is red-orange: {c:?}");
        let (lo, hi, _) = colour_at(&row("\u{b0}F").scale().unwrap(), 80.5);
        assert!(lo <= -59.5 && hi >= 119.5, "a degrees F row keeps the US ladder: {lo}..{hi}");
        let masked: CfScale = serde_json::from_str(r#"{"levels":[0,1,2],"colors":[[1,2,3],[4,5,6]],"mask_below":0.01}"#).unwrap();
        match masked.color_scale().unwrap() {
            ColorScale::Discrete(d) => assert_eq!(d.mask_below, Some(0.01), "a CF scale's mask_below is kept"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn cf_reader_rotates_north_to_south_classic_grid() {
        use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
        let path = std::env::temp_dir().join(format!("cf-reader-{}.nc", std::process::id()));
        let mut s = Schema::new(NcFormat::Offset64);
        let t = s.def_dim("time", 1, false).unwrap();
        let y = s.def_dim("lat", 2, false).unwrap();
        let x = s.def_dim("lon", 4, false).unwrap();
        let tv = s.def_var("time", NcType::Double, &[t]).unwrap();
        let la = s.def_var("lat", NcType::Float, &[y]).unwrap();
        let lo = s.def_var("lon", NcType::Float, &[x]).unwrap();
        let v = s.def_var("fg10m", NcType::Float, &[t, y, x]).unwrap();
        s.put_var_attr(
            tv,
            "units",
            AttrValue::Text("hours since 0001-01-01 00:00:00.0".into()),
        )
        .unwrap();
        s.put_var_attr(
            tv,
            "calendar",
            AttrValue::Text("proleptic_gregorian".into()),
        ).unwrap();
        s.put_global_attr("source", AttrValue::Text("diagnostic producer".into()))
            .unwrap();
        let mut wr = NcWriter::create(&path, s).unwrap();
        wr.write_var(tv, VarData::F64(&[17_739_672.])).unwrap();
        wr.write_var(la, VarData::F32(&[90., -90.])).unwrap();
        wr.write_var(lo, VarData::F32(&[0., 90., 180., 270.]))
            .unwrap();
        wr.write_var(v, VarData::F32(&[0., 1., 2., 3., 4., 5., 6., 7.]))
            .unwrap();
        wr.finish().unwrap();
        let mut grid = CfGrid::open(&path, Some(moment("2024-09-25T00:00:00Z").unwrap())).unwrap();
        assert_eq!(&grid.lon[..4], &[-180., -90., 0., 90.]);
        assert_eq!(&grid.lat[..4], &[90.; 4]);
        assert_eq!(grid.source, "diagnostic producer");
        let (values, _) = grid.field("fg10m", &product_rows(None).unwrap()).unwrap();
        assert!((values[0] - 2. * 1.9438445).abs() < 1e-5);
        assert!((values[4] - 6. * 1.9438445).abs() < 1e-5);
        grid.recenter(180.);
        assert_eq!(&grid.lon[..4], &[0., 90., 180., 270.]);
        let (values, _) = grid.field("fg10m", &product_rows(None).unwrap()).unwrap();
        for (i, value) in values.iter().enumerate() {
            assert!((*value - i as f32 * 1.9438445).abs() < 1e-5);
        }
        std::fs::remove_file(path).unwrap();
    }
    /// A fire row is blank where the file's own mask says water, with the mask put through the same seam rotation as
    /// the field; a row that is not `land_only`, and a file with no mask, keep every value.
    #[test]
    fn a_land_only_row_is_blank_over_water_by_the_files_own_mask() {
        use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
        for mask in [Some("LANDMASK"), Some("land_sea_mask"), None] {
            let path = std::env::temp_dir().join(format!("cf-mask-{}-{}.nc", std::process::id(), mask.unwrap_or("none")));
            let mut s = Schema::new(NcFormat::Offset64);
            let t = s.def_dim("time", 1, false).unwrap();
            let y = s.def_dim("lat", 2, false).unwrap();
            let x = s.def_dim("lon", 4, false).unwrap();
            let tv = s.def_var("time", NcType::Double, &[t]).unwrap();
            let la = s.def_var("lat", NcType::Float, &[y]).unwrap();
            let lo = s.def_var("lon", NcType::Float, &[x]).unwrap();
            let v = s.def_var("fwi_fwi", NcType::Float, &[t, y, x]).unwrap();
            let m = mask.map(|name| s.def_var(name, NcType::Float, &[y, x]).unwrap());
            s.put_var_attr(tv, "units", AttrValue::Text("hours since 2025-01-08 00:00:00".into())).unwrap();
            let mut wr = NcWriter::create(&path, s).unwrap();
            wr.write_var(tv, VarData::F64(&[20.])).unwrap();
            wr.write_var(la, VarData::F32(&[40., 30.])).unwrap();
            wr.write_var(lo, VarData::F32(&[0., 90., 180., 270.])).unwrap();
            wr.write_var(v, VarData::F32(&[10., 11., 12., 13., 14., 15., 16., 17.])).unwrap();
            if let Some(m) = m {
                wr.write_var(m, VarData::F32(&[1., 0., 0.49, 0.5, 0., 1., 1., 0.])).unwrap();
            }
            wr.finish().unwrap();
            let rows = product_rows(None).unwrap();
            let grid = CfGrid::open(&path, None).unwrap();
            let (mut values, row) = grid.field("fwi_fwi", &rows).unwrap();
            let blanked = grid.blank_water(&row, &mut values).unwrap();
            assert_eq!(blanked, mask.is_some(), "{mask:?}");
            let land = |value: f32| mask.is_none() || [10., 13., 15., 16.].contains(&value);
            for (value, drawn) in [12_f32, 13., 10., 11., 16., 17., 14., 15.].into_iter().zip(&values) {
                assert_eq!(drawn.is_nan(), !land(value), "{mask:?}: {value}");
                assert!(drawn.is_nan() || *drawn == value);
            }
            let (mut all, _) = grid.field("fwi_fwi", &rows).unwrap();
            assert!(!grid.blank_water(&ProductRow { land_only: false, ..row }, &mut all).unwrap());
            assert!(all.iter().all(|value| value.is_finite()));
            drop(grid);
            std::fs::remove_file(path).unwrap();
        }
    }
    /// A rotated lat-lon grid (NMMB's: woof-nam namgpu/grid.py rotated_to_geographic) of nx x ny points d degrees
    /// apart, centred on (lat0, lon0): geographic latitudes and longitudes (-180..180), row-major.
    fn rotated_grid(lat0: f64, lon0: f64, nx: usize, ny: usize, d: f64) -> (Vec<f32>, Vec<f32>) {
        let (s0, c0) = lat0.to_radians().sin_cos();
        let (mut lat, mut lon) = (Vec::new(), Vec::new());
        for j in 0..ny {
            for i in 0..nx {
                let tlm = (i as f64 - (nx - 1) as f64 / 2.) * d;
                let tph = (j as f64 - (ny - 1) as f64 / 2.) * d;
                let (st, ct) = tph.to_radians().sin_cos();
                let (sl, cl) = tlm.to_radians().sin_cos();
                let sphi = (s0 * ct * cl + c0 * st).clamp(-1., 1.);
                let dl = (ct * sl).atan2(c0 * ct * cl - s0 * st).to_degrees();
                lat.push(sphi.asin().to_degrees() as f32);
                lon.push(((lon0 + dl + 180.).rem_euclid(360.) - 180.) as f32);
            }
        }
        (lat, lon)
    }
    fn arc_deg(a: (f32, f32), b: (f32, f32)) -> f64 {
        let (la, lb) = ((a.0 as f64).to_radians(), (b.0 as f64).to_radians());
        let dl = (b.1 as f64 - a.1 as f64).to_radians();
        (la.sin() * lb.sin() + la.cos() * lb.cos() * dl.cos()).clamp(-1., 1.).acos().to_degrees()
    }
    #[test]
    fn curvilinear_grid_keeps_its_mesh_across_a_pole_and_the_dateline() {
        use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
        let (nx, ny, d) = (41usize, 37usize, 0.5);
        // (centre, the frame centre run() recentres on, if any): a box holding the North Pole (its frame is the
        // whole circle, recentred), the same box drawn without recentring, a box holding the South Pole, a box
        // centred right on the South Pole, and a box across 180 recentred on it.
        let cases = [((88.9, 0.), Some(3.278)), ((88.9, 0.), None), ((-88.0, 40.), Some(40.)),
                     ((-90.0, 0.), Some(0.5)), ((-37., 175.), Some(180.))];
        for (n, ((lat0, lon0), center)) in cases.into_iter().enumerate() {
            let (lat, lon) = rotated_grid(lat0, lon0, nx, ny, d);
            let path = std::env::temp_dir().join(format!("cf-curvilinear-{}-{n}.nc", std::process::id()));
            let mut s = Schema::new(NcFormat::Offset64);
            let t = s.def_dim("time", 1, false).unwrap();
            let y = s.def_dim("y", ny, false).unwrap();
            let x = s.def_dim("x", nx, false).unwrap();
            let tv = s.def_var("time", NcType::Double, &[t]).unwrap();
            let la = s.def_var("lat", NcType::Float, &[y, x]).unwrap();
            let lo = s.def_var("lon", NcType::Float, &[y, x]).unwrap();
            let v = s.def_var("fg10m", NcType::Float, &[t, y, x]).unwrap();
            s.put_var_attr(tv, "units", AttrValue::Text("hours since 2024-09-25 00:00:00".into())).unwrap();
            s.put_var_attr(la, "standard_name", AttrValue::Text("latitude".into())).unwrap();
            s.put_var_attr(lo, "standard_name", AttrValue::Text("longitude".into())).unwrap();
            let mut wr = NcWriter::create(&path, s).unwrap();
            wr.write_var(tv, VarData::F64(&[0.])).unwrap();
            wr.write_var(la, VarData::F32(&lat)).unwrap();
            wr.write_var(lo, VarData::F32(&lon)).unwrap();
            let index: Vec<f32> = (0..nx * ny).map(|k| k as f32).collect();
            wr.write_var(v, VarData::F32(&index)).unwrap();
            wr.finish().unwrap();
            let mut grid = CfGrid::open(&path, None).unwrap();
            if let Some(c) = center {
                grid.recenter(c);
            }
            let (values, _) = grid.field("fg10m", &product_rows(None).unwrap()).unwrap();
            std::fs::remove_file(&path).unwrap();
            // every point keeps its own value and its own place
            for k in 0..nx * ny {
                assert!((values[k] / 1.9438445 - k as f32).abs() < 0.01, "case {n}: point {k} drew {}", values[k]);
                assert_eq!(grid.lat[k], lat[k], "case {n}: point {k} moved");
                let dl = (grid.lon[k] as f64 - lon[k] as f64).rem_euclid(360.);
                assert!(dl.min(360. - dl) < 1e-3, "case {n}: point {k} moved");
            }
            // and the mesh joins only neighbours: no cell edge longer than two grid lengths
            for j in 0..ny {
                for i in 0..nx {
                    let k = j * nx + i;
                    let p = (grid.lat[k], grid.lon[k]);
                    for q in [(i + 1 < nx).then(|| k + 1), (j + 1 < ny).then(|| k + nx)].into_iter().flatten() {
                        let e = arc_deg(p, (grid.lat[q], grid.lon[q]));
                        assert!(e < 2. * d, "case {n}: edge {k}-{q} spans {e:.2} degrees");
                    }
                }
            }
            if let Some(c) = center {
                assert!(grid.lon.iter().all(|&x| (x as f64) >= c - 180. - 1e-3 && (x as f64) < c + 180. + 1e-3));
            }
        }
    }
    #[test]
    fn rectilinear_2d_coordinates_are_still_a_cyclic_axis() {
        // a regular grid written out in full: each row is the longitude axis (rotated at the seam as before)
        let lat = [10f32, 10., 10., 10., -10., -10., -10., -10.];
        let lon = [0f32, 90., -180., -90., 0., 90., -180., -90.];
        assert!(rectilinear(&lat, &lon, 4));
        let (rlat, rlon) = rotated_grid(88.9, 0., 6, 5, 0.5);
        assert!(!rectilinear(&rlat, &rlon, 6));
        let (rlat, rlon) = rotated_grid(-37., 175., 6, 5, 0.5);
        assert!(!rectilinear(&rlat, &rlon, 6));
    }
    #[test]
    fn cf_reader_selects_time_and_only_collapses_singleton_producer_axes() {
        use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
        for extra_len in [1, 2] {
            let path = std::env::temp_dir().join(format!(
                "cf-singleton-{}-{extra_len}.nc", std::process::id()
            ));
            let mut schema = Schema::new(NcFormat::Offset64);
            let t = schema.def_dim("time", 2, false).unwrap();
            let extra = schema.def_dim("arbitrary_producer_axis", extra_len, false).unwrap();
            let y = schema.def_dim("lat", 2, false).unwrap();
            let x = schema.def_dim("lon", 4, false).unwrap();
            let tv = schema.def_var("time", NcType::Double, &[t]).unwrap();
            let la = schema.def_var("lat", NcType::Float, &[y]).unwrap();
            let lo = schema.def_var("lon", NcType::Float, &[x]).unwrap();
            let v = schema.def_var("ws10m", NcType::Float, &[t, extra, y, x]).unwrap();
            schema.put_var_attr(tv, "units", AttrValue::Text(
                "hours since 0001-01-01 00:00:00.0".into())).unwrap();
            schema.put_var_attr(tv, "calendar", AttrValue::Text(
                "proleptic_gregorian".into())).unwrap();
            schema.put_var_attr(v, "units", AttrValue::Text("m s-1".into())).unwrap();
            let mut writer = NcWriter::create(&path, schema).unwrap();
            writer.write_var(tv, VarData::F64(&[17_739_660., 17_739_672.])).unwrap();
            writer.write_var(la, VarData::F32(&[90., -90.])).unwrap();
            writer.write_var(lo, VarData::F32(&[0., 90., 180., 270.])).unwrap();
            let values: Vec<f32> = (0..2 * extra_len * 8).map(|i| i as f32).collect();
            writer.write_var(v, VarData::F32(&values)).unwrap();
            writer.finish().unwrap();
            let grid = CfGrid::open(&path, Some(moment("2024-09-25T00:00:00Z").unwrap())).unwrap();
            let result = grid.field("ws10m", &product_rows(None).unwrap());
            if extra_len == 1 {
                let (values, _) = result.unwrap();
                assert!((values[0] - 10. * 1.9438445).abs() < 1e-5);
                assert!((values[4] - 14. * 1.9438445).abs() < 1e-5);
            } else {
                assert!(result.unwrap_err().contains("nonspatial dimension"));
            }
            std::fs::remove_file(path).unwrap();
        }
    }
    #[test]
    fn cf_rain_title_uses_the_accumulation_window_not_the_lead() {
        use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
        let rows = product_rows(None).unwrap();
        // The same f24 and f36 valid times can represent totals or shorter intervals.
        for bounded in [false, true] {
            let path = std::env::temp_dir().join(format!(
                "cf-rain-{}-{bounded}.nc", std::process::id()
            ));
            let mut schema = Schema::new(NcFormat::Offset64);
            let t = schema.def_dim("time", 2, false).unwrap();
            let y = schema.def_dim("y", 367, false).unwrap();
            let x = schema.def_dim("x", 500, false).unwrap();
            let time = schema.def_var("time", NcType::Double, &[t]).unwrap();
            schema.put_var_attr(time, "units", AttrValue::Text(
                "hours since 2026-11-18 06:00:00".into())).unwrap();
            let lat = schema.def_var("lat", NcType::Float, &[y, x]).unwrap();
            let lon = schema.def_var("lon", NcType::Float, &[y, x]).unwrap();
            let rain = schema.def_var("rain", NcType::Float, &[t, y, x]).unwrap();
            for (name, value) in [
                ("standard_name", "precipitation_amount"), ("long_name", "24 hour precipitation"),
                ("units", "mm"), ("coordinates", "lat lon"),
            ] {
                schema.put_var_attr(rain, name, AttrValue::Text(value.into())).unwrap();
            }
            let bounds = bounded.then(|| {
                let nv = schema.def_dim("nv", 2, false).unwrap();
                schema.put_var_attr(time, "bounds", AttrValue::Text("edges".into())).unwrap();
                schema.def_var("edges", NcType::Double, &[t, nv]).unwrap()
            });
            let mut writer = NcWriter::create(&path, schema).unwrap();
            writer.write_var(time, VarData::F64(&[24., 36.])).unwrap();
            let n = 367 * 500;
            let lats: Vec<_> = (0..n).map(|i| 24. + (i / 500) as f32 * 0.027).collect();
            let lons: Vec<_> = (0..n).map(|i| -87. + (i % 500) as f32 * 0.03).collect();
            writer.write_var(lat, VarData::F32(&lats)).unwrap();
            writer.write_var(lon, VarData::F32(&lons)).unwrap();
            writer.write_var(rain, VarData::F32(&vec![25.4; 2 * n])).unwrap();
            if let Some(b) = bounds {
                writer.write_var(b, VarData::F64(&[18., 24., 24., 36.])).unwrap();
            }
            writer.finish().unwrap();
            let title = |valid| {
                let grid = CfGrid::open(&path, valid).unwrap();
                let (values, row) = grid.field("rain", &rows).unwrap();
                assert_eq!(values.len(), n);
                assert_eq!(row.display_units, "in");
                row.title
            };
            let first = title(None);
            let second = title(Some(moment("2026-11-19T18:00:00Z").unwrap()));
            std::fs::remove_file(path).unwrap();
            if bounded {
                assert_eq!(first, "6 h total precipitation");
                assert_eq!(second, "12 h total precipitation");
            } else {
                assert_eq!(first, "24 h total precipitation");
                assert_eq!(second, first);
            }
        }
    }

    #[test]
    fn cf_accumulation_labels_need_an_explicit_duration() {
        let rows = product_rows(None).unwrap();
        let mut row = resolve(&rows, "tp", "").unwrap().clone();
        row.label_window(named_duration("Total precipitation"));
        assert_eq!(row.title, "Total precipitation");
        assert_eq!(named_duration("6-24 hour precipitation"), None);
        assert_eq!(named_duration("24 h forecast, 6 h rain"), None);
        assert_eq!(named_duration("0 hour precipitation"), None);
        assert_eq!(named_duration("36-hour rainfall"), Some(129600));
        assert_eq!(named_duration("Total precipitation (24H)"), Some(86400));
        row.label_window(named_duration("30 minute precipitation"));
        assert_eq!(row.title, "30 min total precipitation");
        let mut wind = resolve(&rows, "ws10m", "").unwrap().clone();
        wind.label_window(Some(86400));
        assert_eq!(wind.title, "10 m wind speed");
    }

    #[test]
    fn cf_table_resolves_names_and_arbitrary_standard_name() {
        let rows = product_rows(None).unwrap();
        let gust = resolve(&rows, "fg10m", "").unwrap();
        assert_eq!(gust.display_units, "kt");
        assert!(gust.scale().is_ok());
        let p = resolve(&rows, "another_producer_rain", "precipitation_amount").unwrap();
        assert_eq!(p.product, "qpf_6h");
        assert!((p.factor("m").unwrap() - 39.3700787).abs() < 1e-7);
        assert!(p.scale().is_ok());
        assert_eq!(
            resolve(&rows, "anything", "atmosphere_mass_content_of_water_vapor")
                .unwrap()
                .product,
            "precipitable_water"
        );
        assert_eq!(
            resolve(&rows, "climnet_ar", "").unwrap().contour_level,
            Some(0.5)
        );
    }
}

#[cfg(test)]
mod cf_physical_scale_tests {
    use super::*;
    #[test]
    fn signed_physical_ladder_validates_before_render() {
        let scale = CfScale { levels: vec![-1., 0., 1.], colors: vec![[0,0,255],[255,0,0]], mask_below: None };
        assert!(scale.color_scale().is_ok());
        for levels in [vec![0., 0., 1.], vec![0., f64::NAN, 1.], vec![0., 1.]] {
            assert!(CfScale { levels, colors: scale.colors.clone(), mask_below: None }.color_scale().is_err());
        }
        let bad = CfScale { mask_below: Some(f64::NAN), ..scale.clone() };
        assert!(bad.color_scale().is_err());
    }
    #[test]
    fn a_row_scale_mask_below_reaches_the_colour_scale() {
        // 2.9.11/2.9.12 dropped the key, so a field of zeros painted the whole domain in the first colour.
        let row: CfScale = serde_json::from_str(
            r#"{"levels": [0.01, 0.1, 1.0], "colors": [[150,230,150],[30,150,30]], "mask_below": 0.01}"#).unwrap();
        match row.color_scale().unwrap() {
            ColorScale::Discrete(scale) => assert_eq!(scale.mask_below, Some(0.01)),
            _ => panic!("a CF row scale is discrete"),
        }
        let plain: CfScale = serde_json::from_str(r#"{"levels": [0.0, 1.0], "colors": [[0,0,0]]}"#).unwrap();
        match plain.color_scale().unwrap() {
            ColorScale::Discrete(scale) => assert_eq!(scale.mask_below, None),
            _ => panic!("a CF row scale is discrete"),
        }
    }

    #[test]
    fn builtin_cf_table_carries_zero_centred_diverging_difference_rows() {
        let rows = product_rows(None).unwrap();
        for (name, unit) in [
            ("temperature_difference", "K"),
            ("humidity_difference", "g kg-1"),
            ("wind_difference", "m s-1"),
            ("pressure_difference", "hPa"),
        ] {
            let row = resolve(&rows, name, "").expect(name);
            assert!(row.is_diverging(), "{name} should resolve as diverging");
            assert_eq!(row.display_units, unit);
            let scale = row.scale_for_values(&[-0.6_f32, 0.0, 0.7]).unwrap();
            let d = scale.resolved_discrete();
            assert_eq!(d.levels[5], 0.0);
            assert!((d.levels[0] + d.levels[10]).abs() < 1e-12);
        }
        // Custom table row with explicit half_range pins exact symmetric bounds
        let custom: ProductRow = serde_json::from_str(
            r#"{"names":["f"],"standard_names":[],"product":"dt","title":"dT","recipe":"temperature_difference","default_units":"K","display_units":"K","unit_factors":{"K":1.0},"half_range":1.5}"#
        ).unwrap();
        let d = custom.scale_for_values(&[-0.2_f32, 0.2]).unwrap().resolved_discrete();
        assert!((d.levels[0] - (-1.5)).abs() < 1e-12);
        assert!((d.levels[10] - 1.5).abs() < 1e-12);
    }
}
