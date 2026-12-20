//! One frame as CF NetCDF-4: the same planes the GRIB2 file holds, unpacked
//! 32-bit values, with the projection, both coordinate kinds and the GRIB2
//! code of every variable.

use std::path::Path;

use netcdf_writer::{AttrValue, Nc4Options, Nc4Writer, NcFormat, NcType, Schema};
use rw_grib2export::grid::{Projection, WRF_EARTH_RADIUS_M};
use rw_mlexport::times;

use crate::catalog::{ptype_code, Row, Shape};
use crate::history::Meta;
use crate::levels::{Kind, Set};
use crate::{fail, refuse, Result};

const FILL: f32 = -9999.0;
const FILL_BYTE: i8 = -1;

/// Projection-plane coordinates of the grid, metres (degrees on a
/// latitude-longitude grid).
pub struct Axes {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Latitude the plane's y is measured from (Lambert).
    pub origin_lat: f64,
}

/// Position of one point on the projection plane of WRF's sphere.
fn forward(p: &Projection, lat: f64, lon: f64) -> Option<(f64, f64)> {
    let r = WRF_EARTH_RADIUS_M;
    let quarter = std::f64::consts::FRAC_PI_4;
    let (phi, t1) = (lat.to_radians(), p.truelat1.to_radians());
    let dlon = ((lon - p.stand_lon + 540.0).rem_euclid(360.0) - 180.0).to_radians();
    match p.map_proj {
        1 => {
            let t2 = if p.truelat2 == 0.0 { t1 } else { p.truelat2.to_radians() };
            let n = if (t1 - t2).abs() < 1e-10 { t1.sin() } else { (t1.cos() / t2.cos()).ln() / ((quarter + t2 / 2.0).tan() / (quarter + t1 / 2.0).tan()).ln() };
            let f = t1.cos() * (quarter + t1 / 2.0).tan().powf(n) / n;
            let rho = |a: f64| r * f / (quarter + a / 2.0).tan().powf(n);
            Some((rho(phi) * (n * dlon).sin(), rho(t1) - rho(phi) * (n * dlon).cos()))
        }
        2 => {
            let s = if p.truelat1 < 0.0 { -1.0 } else { 1.0 };
            let rho = r * (1.0 + (s * t1).sin()) * (quarter - s * phi / 2.0).tan();
            Some((rho * dlon.sin(), -s * rho * dlon.cos()))
        }
        3 => Some((r * t1.cos() * dlon, r * t1.cos() * (quarter + phi / 2.0).tan().ln())),
        _ => None,
    }
}

/// The grid's axes, checked against its own latitudes and longitudes.
///
/// WHAT THE CHECK PREVENTS: a file whose projection attributes do not describe
/// its XLAT/XLONG would put every storm in the wrong place beside live radar
/// while each number stayed right.
pub fn axes(m: &Meta) -> Result<Axes> {
    let p = &m.projection;
    let (nx, ny) = (m.nx, m.ny);
    if p.map_proj == 6 {
        return Ok(Axes { x: m.lon[..nx].to_vec(), y: (0..ny).map(|j| m.lat[j * nx]).collect(), origin_lat: 0.0 });
    }
    let at = |j: usize, i: usize| forward(p, m.lat[j * nx + i], m.lon[j * nx + i]);
    let Some((x0, y0)) = at(0, 0) else {
        return Err(refuse(format!(
            "MAP_PROJ {} has no projection this export writes (Lambert 1, polar stereographic 2, Mercator 3 and latitude-longitude 6 are written)",
            p.map_proj
        )));
    };
    for (j, i) in [(0, nx - 1), (ny - 1, 0), (ny - 1, nx - 1), (ny / 2, nx / 2)] {
        let (x, y) = at(j, i).expect("same projection");
        let off = ((x - x0 - i as f64 * p.dx) / p.dx).abs().max(((y - y0 - j as f64 * p.dy) / p.dy).abs());
        if !(off < 0.5) {
            return Err(refuse(format!(
                "grid point ({i}, {j}) lies {off:.2} cells from where MAP_PROJ, TRUELAT1, TRUELAT2, STAND_LON, DX and DY place it, so the file's projection would draw every echo in the wrong place"
            )));
        }
    }
    Ok(Axes {
        x: (0..nx).map(|i| x0 + i as f64 * p.dx).collect(),
        y: (0..ny).map(|j| y0 + j as f64 * p.dy).collect(),
        origin_lat: p.truelat1,
    })
}

pub struct Variable<'a> {
    pub row: &'static Row,
    /// The level set and its planes in level order, or `None` for one plane.
    pub set: Option<&'a Set>,
    pub planes: Vec<&'a [f32]>,
}

impl Variable<'_> {
    pub fn name(&self) -> String {
        format!("{}{}", self.row.id, self.set.map_or("", |s| s.kind.suffix()))
    }
}

pub struct Frame<'a> {
    pub meta: &'a Meta,
    pub axes: &'a Axes,
    pub sets: &'a [Set],
    pub variables: Vec<Variable<'a>>,
    /// Mass-level height above sea level, written with a native level set.
    pub native_height: Option<&'a [f64]>,
    pub terrain: &'a [f64],
    /// Start of the window of every since-the-previous-frame maximum.
    pub window_start: Option<i64>,
    pub globals: Vec<(&'static str, String)>,
}

fn flag(row: &Row) -> bool {
    row.decimal == 0
}

fn raw<T: Copy, const N: usize>(values: impl Iterator<Item = T>, bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    values.flat_map(bytes).collect()
}

pub fn write(path: &Path, f: &Frame) -> Result<u64> {
    let e = |e: netcdf_writer::NcWriteError| fail(format!("write {}: {e}", path.display()));
    let text = |s: &str| AttrValue::Text(s.to_owned());
    let m = f.meta;
    let p = &m.projection;
    let latlon = p.map_proj == 6;
    let mut s = Schema::new(NcFormat::Offset64);
    let time = s.def_dim("time", 0, true).map_err(e)?;
    let mut level_dims = Vec::new();
    for set in f.sets {
        level_dims.push(s.def_dim(set.kind.dimension(), set.values.len(), false).map_err(e)?);
    }
    let (yn, xn) = if latlon { ("latitude", "longitude") } else { ("y", "x") };
    let y = s.def_dim(yn, m.ny, false).map_err(e)?;
    let x = s.def_dim(xn, m.nx, false).map_err(e)?;
    let bounds = match f.window_start {
        Some(_) => Some(s.def_dim("bnds", 2, false).map_err(e)?),
        None => None,
    };
    s.put_global_attr("Conventions", text("CF-1.8")).map_err(e)?;
    for (name, value) in &f.globals {
        s.put_global_attr(name, AttrValue::Text(value.clone())).map_err(e)?;
    }

    let mut attrs: Vec<(usize, &str, AttrValue)> = Vec::new();
    let since = format!("seconds since {}", times::cf(m.start));
    let v_time = s.def_var("time", NcType::Double, &[time]).map_err(e)?;
    attrs.extend([
        (v_time, "standard_name", text("time")),
        (v_time, "long_name", text("valid time")),
        (v_time, "units", AttrValue::Text(since.clone())),
        (v_time, "calendar", text("standard")),
        (v_time, "axis", text("T")),
    ]);
    let v_bounds = match bounds {
        Some(b) => {
            attrs.push((v_time, "bounds", text("time_bnds")));
            Some(s.def_var("time_bnds", NcType::Double, &[time, b]).map_err(e)?)
        }
        None => None,
    };
    let v_ref = s.def_var("forecast_reference_time", NcType::Double, &[]).map_err(e)?;
    attrs.extend([
        (v_ref, "standard_name", text("forecast_reference_time")),
        (v_ref, "units", AttrValue::Text(since)),
        (v_ref, "calendar", text("standard")),
    ]);

    let mut v_levels = Vec::new();
    for (set, dim) in f.sets.iter().zip(&level_dims) {
        let v = s.def_var(set.kind.dimension(), NcType::Double, &[*dim]).map_err(e)?;
        let (standard, long, units) = match set.kind {
            Kind::Msl => ("altitude", "height above mean sea level", "m"),
            Kind::Agl => ("height", "height above ground", "m"),
            Kind::Isotherm => ("air_temperature", "highest level at this temperature", "K"),
            Kind::Native => ("model_level_number", "model mass level, 1 at the ground", "1"),
        };
        attrs.extend([(v, "standard_name", text(standard)), (v, "long_name", text(long)), (v, "units", text(units)), (v, "axis", text("Z"))]);
        // Which way the coordinate's values grow: a column warms downward.
        attrs.push((v, "positive", text(if set.kind == Kind::Isotherm { "down" } else { "up" })));
        v_levels.push(v);
    }
    let v_y = s.def_var(yn, NcType::Double, &[y]).map_err(e)?;
    let v_x = s.def_var(xn, NcType::Double, &[x]).map_err(e)?;
    let plane_names = if latlon {
        [("latitude", "latitude", "degrees_north"), ("longitude", "longitude", "degrees_east")]
    } else {
        [("projection_y_coordinate", "y on the projection plane", "m"), ("projection_x_coordinate", "x on the projection plane", "m")]
    };
    for ((v, axis), (standard, long, units)) in [(v_y, "Y"), (v_x, "X")].into_iter().zip(plane_names) {
        attrs.extend([(v, "standard_name", text(standard)), (v, "long_name", text(long)), (v, "units", text(units)), (v, "axis", text(axis))]);
    }
    let v_latlon = if latlon {
        None
    } else {
        let lat = s.def_var("lat", NcType::Double, &[y, x]).map_err(e)?;
        let lon = s.def_var("lon", NcType::Double, &[y, x]).map_err(e)?;
        attrs.extend([
            (lat, "standard_name", text("latitude")),
            (lat, "units", text("degrees_north")),
            (lon, "standard_name", text("longitude")),
            (lon, "units", text("degrees_east")),
        ]);
        Some((lat, lon))
    };
    let v_crs = s.def_var("crs", NcType::Int, &[]).map_err(e)?;
    let number = |v: f64| AttrValue::Doubles(vec![v]);
    attrs.push((v_crs, "earth_radius", number(WRF_EARTH_RADIUS_M)));
    match p.map_proj {
        1 => {
            let parallels = if p.truelat2 == 0.0 || p.truelat2 == p.truelat1 { vec![p.truelat1] } else { vec![p.truelat1, p.truelat2] };
            attrs.extend([
                (v_crs, "grid_mapping_name", text("lambert_conformal_conic")),
                (v_crs, "standard_parallel", AttrValue::Doubles(parallels)),
                (v_crs, "longitude_of_central_meridian", number(p.stand_lon)),
                (v_crs, "latitude_of_projection_origin", number(f.axes.origin_lat)),
            ]);
        }
        2 => attrs.extend([
            (v_crs, "grid_mapping_name", text("polar_stereographic")),
            (v_crs, "standard_parallel", number(p.truelat1)),
            (v_crs, "straight_vertical_longitude_from_pole", number(p.stand_lon)),
            (v_crs, "latitude_of_projection_origin", number(if p.truelat1 < 0.0 { -90.0 } else { 90.0 })),
        ]),
        3 => attrs.extend([
            (v_crs, "grid_mapping_name", text("mercator")),
            (v_crs, "standard_parallel", number(p.truelat1)),
            (v_crs, "longitude_of_projection_origin", number(p.stand_lon)),
        ]),
        _ => attrs.push((v_crs, "grid_mapping_name", text("latitude_longitude"))),
    }
    if !latlon {
        attrs.extend([(v_crs, "false_easting", number(0.0)), (v_crs, "false_northing", number(0.0))]);
    }
    let here = if latlon { "" } else { "lat lon" };
    let v_terrain = s.def_var("surface_altitude", NcType::Float, &[y, x]).map_err(e)?;
    attrs.extend([
        (v_terrain, "standard_name", text("surface_altitude")),
        (v_terrain, "long_name", text("terrain height")),
        (v_terrain, "units", text("m")),
        (v_terrain, "grid_mapping", text("crs")),
    ]);
    if !latlon {
        attrs.push((v_terrain, "coordinates", text(here)));
    }
    let native = f.sets.iter().position(|s| s.kind == Kind::Native);
    let v_height = match (native, f.native_height) {
        (Some(i), Some(_)) => {
            let v = s.def_var("height_of_model_level", NcType::Float, &[time, level_dims[i], y, x]).map_err(e)?;
            attrs.extend([
                (v, "standard_name", text("altitude")),
                (v, "long_name", text("height of the model mass level above mean sea level")),
                (v, "positive", text("up")),
                (v, "units", text("m")),
                (v, "_FillValue", AttrValue::Floats(vec![FILL])),
                (v, "grid_mapping", text("crs")),
            ]);
            if !latlon {
                attrs.push((v, "coordinates", text(here)));
            }
            Some(v)
        }
        _ => None,
    };
    let mut ids = Vec::new();
    for v in &f.variables {
        let row = v.row;
        let mut dims = vec![time];
        if let Some(set) = v.set {
            let i = f.sets.iter().position(|s| s.kind == set.kind).ok_or_else(|| fail("a variable names a level set the file does not define"))?;
            dims.push(level_dims[i]);
        }
        dims.extend([y, x]);
        let name = v.name();
        let id = s.def_var(&name, if flag(row) { NcType::Byte } else { NcType::Float }, &dims).map_err(e)?;
        attrs.push((id, "long_name", text(row.name)));
        if let Some(n) = row.standard_name {
            attrs.push((id, "standard_name", text(n)));
        }
        attrs.push((id, "units", text(row.units)));
        attrs.push((id, "_FillValue", if flag(row) { AttrValue::Bytes(vec![FILL_BYTE]) } else { AttrValue::Floats(vec![FILL]) }));
        if row.number == ptype_number() {
            attrs.push((id, "flag_values", AttrValue::Bytes(ptype_code::MEANINGS.iter().map(|(c, _)| *c as i8).collect())));
            attrs.push((id, "flag_meanings", AttrValue::Text(ptype_code::MEANINGS.iter().map(|(_, n)| *n).collect::<Vec<_>>().join(" "))));
        } else if flag(row) {
            attrs.push((id, "flag_values", AttrValue::Bytes(vec![0, 1])));
            attrs.push((id, "flag_meanings", text("no yes")));
        }
        attrs.push((id, "cell_methods", text(if row.window_maximum { "time: maximum" } else { "time: point" })));
        attrs.push((id, "grid_mapping", text("crs")));
        let mut coordinates = here.to_owned();
        if v.set.is_some_and(|s| s.kind == Kind::Native) && v_height.is_some() {
            coordinates = format!("height_of_model_level {here}").trim().to_owned();
        }
        if !coordinates.is_empty() {
            attrs.push((id, "coordinates", AttrValue::Text(coordinates)));
        }
        attrs.push((
            id,
            "grib2_parameter",
            AttrValue::Text(format!("{} ({})", row.code(), if row.local() { "WOOF local table 1, centre 255" } else { "WMO code table 4.2" })),
        ));
        if row.shape == Shape::Volume || v.set.is_none() {
            attrs.push((id, "comment", text(row.method)));
        }
        ids.push(id);
    }
    for (v, name, value) in attrs {
        s.put_var_attr(v, name, value).map_err(e)?;
    }

    let part = path.with_extension("nc.part");
    let mut w = Nc4Writer::create(&part, s, Nc4Options::default()).map_err(e)?;
    let doubles = |v: &[f64]| raw(v.iter().copied(), f64::to_ne_bytes);
    let floats = |v: &[f32]| raw(v.iter().map(|x| if x.is_finite() { *x } else { FILL }), f32::to_ne_bytes);
    w.write_record(0, v_time, NcType::Double, &doubles(&[(m.valid - m.start) as f64])).map_err(e)?;
    if let (Some(v), Some(start)) = (v_bounds, f.window_start) {
        w.write_record(0, v, NcType::Double, &doubles(&[(start - m.start) as f64, (m.valid - m.start) as f64])).map_err(e)?;
    }
    w.write_var(v_ref, NcType::Double, &doubles(&[0.0])).map_err(e)?;
    for (set, v) in f.sets.iter().zip(&v_levels) {
        w.write_var(*v, NcType::Double, &doubles(&set.values)).map_err(e)?;
    }
    w.write_var(v_y, NcType::Double, &doubles(&f.axes.y)).map_err(e)?;
    w.write_var(v_x, NcType::Double, &doubles(&f.axes.x)).map_err(e)?;
    if let Some((lat, lon)) = v_latlon {
        w.write_var(lat, NcType::Double, &doubles(&m.lat)).map_err(e)?;
        w.write_var(lon, NcType::Double, &doubles(&m.lon)).map_err(e)?;
    }
    w.write_var(v_crs, NcType::Int, &0i32.to_ne_bytes()).map_err(e)?;
    let narrow = |v: &[f64]| raw(v.iter().map(|x| if x.is_finite() { *x as f32 } else { FILL }), f32::to_ne_bytes);
    w.write_var(v_terrain, NcType::Float, &narrow(f.terrain)).map_err(e)?;
    if let (Some(v), Some(h)) = (v_height, f.native_height) {
        w.write_record(0, v, NcType::Float, &narrow(h)).map_err(e)?;
    }
    for (v, id) in f.variables.iter().zip(&ids) {
        if flag(v.row) {
            let bytes: Vec<u8> = v.planes.iter().flat_map(|p| p.iter().map(|x| if x.is_finite() { *x as i8 as u8 } else { FILL_BYTE as u8 })).collect();
            w.write_record(0, *id, NcType::Byte, &bytes).map_err(e)?;
        } else {
            let mut bytes = Vec::with_capacity(v.planes.len() * m.nx * m.ny * 4);
            for p in &v.planes {
                bytes.extend_from_slice(&floats(p));
            }
            w.write_record(0, *id, NcType::Float, &bytes).map_err(e)?;
        }
    }
    w.finish().map_err(e)?;
    std::fs::rename(&part, path).map_err(|e| fail(format!("rename {}: {e}", path.display())))?;
    Ok(std::fs::metadata(path)?.len())
}

fn ptype_number() -> u8 {
    crate::catalog::row_of("precipitation_type").number
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lambert() -> Projection {
        Projection { map_proj: 1, truelat1: 38.5, truelat2: 38.5, stand_lon: -97.5, pole_lat: 90.0, pole_lon: 0.0, dx: 3000.0, dy: 3000.0 }
    }

    /// Snyder (1987, USGS PP 1395) p. 296-297 sphere example: R = 1, standard
    /// parallels 33 and 45, origin 23 N 96 W, point 35 N 75 W: x = 0.2966785,
    /// y = 0.2462112.  y here is measured from the first standard parallel, so
    /// the difference of two points carries the check.
    #[test]
    fn lambert_matches_snyders_numerical_example() {
        let p = Projection { map_proj: 1, truelat1: 33.0, truelat2: 45.0, stand_lon: -96.0, ..lambert() };
        let (x, y) = forward(&p, 35.0, -75.0).unwrap();
        let (_, y0) = forward(&p, 23.0, -96.0).unwrap();
        assert!((x / WRF_EARTH_RADIUS_M - 0.296_678_5).abs() < 2e-6, "{}", x / WRF_EARTH_RADIUS_M);
        assert!(((y - y0) / WRF_EARTH_RADIUS_M - 0.246_211_2).abs() < 2e-6, "{}", (y - y0) / WRF_EARTH_RADIUS_M);
    }

    /// A grid whose attributes name another central meridian is refused, not
    /// drawn in the wrong county.
    #[test]
    fn a_grid_its_projection_does_not_describe_is_refused() {
        let p = lambert();
        // Invert nothing: build points from a tangent-cone grid by search.
        let inverse = |x: f64, y: f64| {
            let (mut lat, mut lon) = (38.5, -97.5);
            for _ in 0..60 {
                let (u, v) = forward(&p, lat, lon).unwrap();
                lat += (y - v) / 111_000.0;
                lon += (x - u) / (111_000.0 * f64::to_radians(lat).cos());
            }
            (lat, lon)
        };
        let (nx, ny) = (40usize, 30usize);
        let pts: Vec<(f64, f64)> = (0..ny).flat_map(|j| (0..nx).map(move |i| (i, j))).map(|(i, j)| inverse(3000.0 * i as f64, 3000.0 * j as f64)).collect();
        let mut m = Meta {
            domain: "d01".into(), valid: 0, start: 0, projection: p.clone(), nx, ny, nz: 1,
            lat: pts.iter().map(|p| p.0).collect(), lon: pts.iter().map(|p| p.1).collect(), scheme: 50, title: None,
        };
        let a = axes(&m).unwrap();
        assert!((a.x[1] - a.x[0] - 3000.0).abs() < 1e-6);
        m.projection.stand_lon = -90.0;
        let why = axes(&m).err().unwrap();
        assert!(why.is_refusal() && why.message().contains("wrong place"), "{why}");
    }
}
