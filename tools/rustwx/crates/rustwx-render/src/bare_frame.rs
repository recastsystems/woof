//! Bare equirectangular frames: a product's filled field and nothing else.
//!
//! A globe or a web map lays the weather over its own coasts, labels and legend, so it needs each product as a
//! plain picture of the field on a latitude-longitude box: pixel `(x, y)` is the cell of the box at longitude
//! `west + (x + 0.5) * (east - west) / width` and latitude `north - (y + 0.5) * (north - south) / height` (row 0 is
//! north), with no title, colour bar, frame line, coast, border or graticule, and real transparency where the
//! product's own colour table draws nothing (below its first level, under its mask, or no data).
//!
//! The colours are the product's own: every value goes through [`crate::build_colormap`] on the request's own scale
//! and density, the function the map render colours with, so a frame and a map of the same field agree colour for
//! colour. Only the filled field is drawn; contours, barbs and streamlines of a product are left out.
//!
//! THE BREAKAGE THIS PREVENTS: the renderer had no such picture. A globe's frames were drawn through the CF door on a
//! stand-in box that it happens to draw as plate carree (165 by 83 degrees), with the coasts switched off through the
//! theme, an 8-pixel margin cut off afterwards and the transparency recovered from two pictures on black and white
//! grounds; and they were drawn from a one-off Python regrid of the raw model files, not from the kept store, so the
//! frames of a run whose raw files were gone could not be made at all.
//!
//! The field must be on a regular latitude-longitude grid (the kept store of a hex run is: one per mesh tier); any
//! other grid is refused by name, because sampling a projected grid needs its inverse projection and none is drawn
//! here. A grid that wraps the globe is sampled across 180 degrees.
//!
//! Several grids into one frame (a mesh's tiers, finest over coarsest): each later draw names the part of the box
//! its grid holds (`inside`, W,E,S,N) and the folder of the frame drawn before it (`under`); a pixel whose centre is
//! inside takes this grid's colour, any other pixel the frame of the same name in `under`. The choice is by place,
//! never by colour, so a fine grid that draws nothing at a pixel (no echo) is not filled in from a coarse one.

use crate::colormap::ColormapBuildOptions;
use crate::presentation::StaticPlotStyle;
use crate::render::{PngWriteOptions, encode_rgba_png_profile_with_options};
use crate::request::{Color, MapRenderRequest, RasterSampleMode};
use crate::{RenderSaveTiming, RustwxRenderError, build_colormap};
use image::{Rgba as PixelRgba, RgbaImage};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

/// The box and size every product of this process is drawn as, when bare frames were asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct BareFrame {
    pub west_deg: f64,
    pub east_deg: f64,
    pub south_deg: f64,
    pub north_deg: f64,
    pub width: u32,
    pub height: u32,
    /// The part of the box this draw's grid holds (W,E,S,N degrees); `None`: all of it.
    pub inside: Option<[f64; 4]>,
    /// The folder of the frames drawn before this one, whose pixels outside `inside` are kept.
    pub under: Option<std::path::PathBuf>,
}

impl BareFrame {
    /// `W,E,S,N` degrees (the order of `--bounds`) and a size in pixels.
    pub fn parse(bounds: &str, width: u32, height: u32) -> Result<Self, String> {
        let parts: Vec<f64> = bounds.split(',').map(str::trim).filter_map(|p| p.parse::<f64>().ok()).collect();
        if parts.len() != 4 || parts.iter().any(|v| !v.is_finite()) {
            return Err(format!("--bare-frame '{bounds}' is not four finite degrees W,E,S,N"));
        }
        let (west, east, south, north) = (parts[0], parts[1], parts[2], parts[3]);
        if !(east > west) || east - west > 360.0 + 1e-9 {
            return Err(format!(
                "--bare-frame '{bounds}': east must be greater than west and the box at most 360 degrees wide \
                 (a box across 180 is written with east above 180, e.g. 170,200,...)"
            ));
        }
        if !(north > south) || south < -90.0 || north > 90.0 {
            return Err(format!("--bare-frame '{bounds}': needs -90 <= south < north <= 90"));
        }
        if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
            return Err(format!("--bare-frame size {width}x{height} is not 1-16384 pixels each way"));
        }
        Ok(Self {
            west_deg: west,
            east_deg: east,
            south_deg: south,
            north_deg: north,
            width,
            height,
            inside: None,
            under: None,
        })
    }

    /// The part of the box this draw's grid holds (`--bare-inside W,E,S,N`) and the folder of the frames drawn before
    /// it (`--bare-under DIR`); both or neither.
    pub fn with_layer(mut self, inside: Option<&str>, under: Option<&Path>) -> Result<Self, String> {
        match (inside, under) {
            (None, None) => Ok(self),
            (Some(text), Some(dir)) => {
                let parts: Vec<f64> =
                    text.split(',').map(str::trim).filter_map(|p| p.parse::<f64>().ok()).collect();
                if parts.len() != 4 || parts.iter().any(|v| !v.is_finite()) || parts[1] <= parts[0] || parts[3] <= parts[2]
                {
                    return Err(format!("--bare-inside '{text}' is not four finite degrees W,E,S,N with W < E, S < N"));
                }
                if !dir.is_dir() {
                    return Err(format!("--bare-under {} is not a folder of frames", dir.display()));
                }
                self.inside = Some([parts[0], parts[1], parts[2], parts[3]]);
                self.under = Some(dir.to_path_buf());
                Ok(self)
            }
            _ => Err("--bare-inside and --bare-under go together: the part of the box this grid holds, and the                       frames drawn before it that keep the rest"
                .to_string()),
        }
    }

    /// Whether the pixel centre at (`lon`, `lat`) is in the part of the box this draw's grid holds.
    fn holds(&self, lon: f64, lat: f64) -> bool {
        match self.inside {
            None => true,
            Some([w, e, s, n]) => {
                if lat < s || lat > n {
                    return false;
                }
                let lon = w + (lon - w).rem_euclid(360.0);
                lon <= e
            }
        }
    }
}

static SESSION: Mutex<Option<BareFrame>> = Mutex::new(None);

/// Draw every following product of this process as a bare frame (`Some`), or as a map again (`None`).
pub fn install(frame: Option<BareFrame>) {
    *SESSION.lock().unwrap_or_else(|poison| poison.into_inner()) = frame;
}

/// The bare frame this process draws, if one was installed.
pub fn installed() -> Option<BareFrame> {
    SESSION.lock().unwrap_or_else(|poison| poison.into_inner()).clone()
}

/// The save path's hook: `None` when no bare frame is installed (the map is drawn as always).
pub(crate) fn intercept(
    request: &MapRenderRequest,
    path: &Path,
    png_options: &PngWriteOptions,
    plot_style: StaticPlotStyle,
) -> Option<Result<RenderSaveTiming, RustwxRenderError>> {
    let frame = installed()?;
    Some(save(request, &frame, path, png_options, plot_style))
}

/// A composed canvas (several panels, a sheet) has no one field to lay on the globe.
pub(crate) fn refuse_composed(path: &Path) -> Option<RustwxRenderError> {
    installed().map(|_| {
        RustwxRenderError::Difference(format!(
            "{}: this product is a composed canvas of several panels, not one field, so it has no bare frame; \
             draw it without --bare-frame",
            path.display()
        ))
    })
}

/// The regular latitude-longitude axes of a field's grid: first latitude and longitude, steps, counts, and whether
/// the longitudes close round the globe.
#[derive(Debug, Clone, Copy)]
struct Axes {
    lat0: f64,
    dlat: f64,
    lon0: f64,
    dlon: f64,
    nx: usize,
    ny: usize,
    periodic: bool,
}

fn regular_axes(lat: &[f32], lon: &[f32], nx: usize, ny: usize) -> Result<Axes, String> {
    if nx < 2 || ny < 2 {
        return Err(format!("the field's grid is {nx} x {ny} points; a bare frame needs at least 2 x 2"));
    }
    let at = |j: usize, i: usize| (lat[j * nx + i] as f64, lon[j * nx + i] as f64);
    let (lat0, lon0) = at(0, 0);
    let dlat = (at(ny - 1, 0).0 - lat0) / (ny - 1) as f64;
    let mut dlon = (at(0, nx - 1).1 - lon0) / (nx - 1) as f64;
    if dlon <= 0.0 {
        // A row that crosses 180 is stored with its longitudes wrapped: unwrap by the step of its first pair.
        let step = (at(0, 1).1 - lon0).rem_euclid(360.0);
        dlon = step;
    }
    if !(dlat.abs() > 0.0) || !(dlon > 0.0) {
        return Err("the field's grid has no latitude or longitude step".to_string());
    }
    let tol_lat = 1e-3 * dlat.abs() + 2e-5;
    let tol_lon = 1e-3 * dlon + 2e-5;
    let rows = [0, ny / 3, ny / 2, (2 * ny) / 3, ny - 1];
    let cols = [0, nx / 3, nx / 2, (2 * nx) / 3, nx - 1];
    for &j in &rows {
        for &i in &cols {
            let (la, lo) = at(j, i);
            let want_lat = lat0 + j as f64 * dlat;
            let want_lon = lon0 + i as f64 * dlon;
            let lon_off = ((lo - want_lon + 540.0).rem_euclid(360.0)) - 180.0;
            if (la - want_lat).abs() > tol_lat || lon_off.abs() > tol_lon {
                return Err(format!(
                    "the field's grid is not a regular latitude-longitude grid (point {j},{i} is at {la:.4}, \
                     {lo:.4}; a regular grid would put it at {want_lat:.4}, {want_lon:.4}); a bare frame samples \
                     a latitude-longitude store only (the kept store of a hex run is one)"
                ));
            }
        }
    }
    let periodic = (nx as f64 * dlon - 360.0).abs() <= 0.5 * dlon;
    Ok(Axes { lat0, dlat, lon0, dlon, nx, ny, periodic })
}

/// Fractional grid index of a longitude, or `None` outside a grid that does not wrap.
fn column(axes: &Axes, lon_deg: f64) -> Option<f64> {
    let offset = (lon_deg - axes.lon0).rem_euclid(360.0);
    let fi = offset / axes.dlon;
    if axes.periodic {
        return Some(fi);
    }
    // The same longitude one turn earlier, for a point just west of the grid's first column.
    let fi_west = (offset - 360.0) / axes.dlon;
    let last = (axes.nx - 1) as f64;
    if fi <= last + 0.5 {
        Some(fi.min(last))
    } else if fi_west >= -0.5 {
        Some(fi_west.max(0.0))
    } else {
        None
    }
}

fn row(axes: &Axes, lat_deg: f64) -> Option<f64> {
    let fj = (lat_deg - axes.lat0) / axes.dlat;
    let last = (axes.ny - 1) as f64;
    // Half a step beyond the outer rows is still that row's cell; the poles too when the grid's outer row is
    // within one step of them (the globe's first and last rows).
    let edge_lat_lo = axes.lat0.min(axes.lat0 + last * axes.dlat);
    let edge_lat_hi = axes.lat0.max(axes.lat0 + last * axes.dlat);
    let pole_reach = axes.dlat.abs() * 1.0001;
    let beyond_ok = (lat_deg < edge_lat_lo && edge_lat_lo - (-90.0) <= pole_reach)
        || (lat_deg > edge_lat_hi && 90.0 - edge_lat_hi <= pole_reach);
    if (-0.5..=last + 0.5).contains(&fj) || beyond_ok {
        Some(fj.clamp(0.0, last))
    } else {
        None
    }
}

/// The value at fractional index `(fj, fi)`: bilinear over the corners that hold a number (a field written over
/// water only has none on land), or the nearest point's.
fn sample(values: &[f32], axes: &Axes, fj: f64, fi: f64, mode: RasterSampleMode) -> f64 {
    let nx = axes.nx;
    let wrap = |i: i64| -> Option<usize> {
        if axes.periodic {
            Some(i.rem_euclid(nx as i64) as usize)
        } else if (0..nx as i64).contains(&i) {
            Some(i as usize)
        } else {
            None
        }
    };
    if mode == RasterSampleMode::Nearest {
        let j = fj.round() as usize;
        return match wrap(fi.round() as i64) {
            Some(i) => values[j * nx + i] as f64,
            None => f64::NAN,
        };
    }
    let j0 = fj.floor() as usize;
    let j1 = (j0 + 1).min(axes.ny - 1);
    let ty = fj - j0 as f64;
    let i0f = fi.floor();
    let tx = fi - i0f;
    let (i0, i1) = (wrap(i0f as i64), wrap(i0f as i64 + 1).or(wrap(i0f as i64)));
    let mut sum = 0.0;
    let mut weight = 0.0;
    for (j, wy) in [(j0, 1.0 - ty), (j1, ty)] {
        for (i, wx) in [(i0, 1.0 - tx), (i1, tx)] {
            let w = wy * wx;
            if w <= 0.0 {
                continue;
            }
            if let Some(i) = i {
                let v = values[j * nx + i] as f64;
                if v.is_finite() {
                    sum += w * v;
                    weight += w;
                }
            }
        }
    }
    if weight > 0.0 { sum / weight } else { f64::NAN }
}

fn sample_rgba(pixels: &[Color], axes: &Axes, fj: f64, fi: f64) -> Color {
    let j = fj.round() as usize;
    let i = if axes.periodic {
        (fi.round() as i64).rem_euclid(axes.nx as i64) as usize
    } else {
        (fi.round() as usize).min(axes.nx - 1)
    };
    pixels[j * axes.nx + i]
}

/// The bare frame of `request`'s filled field on `frame`.
pub fn draw(
    request: &MapRenderRequest,
    frame: &BareFrame,
    plot_style: StaticPlotStyle,
) -> Result<RgbaImage, RustwxRenderError> {
    let field = &request.field;
    let shape = field.grid.shape;
    let product = field.product.as_named().unwrap_or("product").to_string();
    let refuse = |why: String| RustwxRenderError::Difference(format!("{product}: no bare frame: {why}"));
    let (grid, rgba) = match &request.rgba_grid {
        Some(rgba) => (&rgba.grid, Some(&rgba.pixels)),
        None => (&field.grid, None),
    };
    let axes = regular_axes(&grid.lat_deg, &grid.lon_deg, grid.shape.nx, grid.shape.ny).map_err(refuse)?;
    if rgba.is_none() && field.values.len() != shape.len() {
        return Err(refuse(format!("{} values for a {} x {} grid", field.values.len(), shape.nx, shape.ny)));
    }
    let cmap = build_colormap(
        &request.scale,
        ColormapBuildOptions {
            render_density: plot_style.render_density(request.render_density),
            legend: request.legend,
        },
    );
    let (w, h) = (frame.width as usize, frame.height as usize);
    let dlon = (frame.east_deg - frame.west_deg) / w as f64;
    let dlat = (frame.north_deg - frame.south_deg) / h as f64;
    let columns: Vec<Option<f64>> =
        (0..w).map(|x| column(&axes, frame.west_deg + (x as f64 + 0.5) * dlon)).collect();
    let mut image = RgbaImage::new(frame.width, frame.height);
    let rows: Vec<Vec<[u8; 4]>> = {
        use rayon::prelude::*;
        (0..h)
            .into_par_iter()
            .map(|y| {
                let lat = frame.north_deg - (y as f64 + 0.5) * dlat;
                let fj = row(&axes, lat);
                columns
                    .iter()
                    .map(|fi| match (fj, *fi) {
                        (Some(fj), Some(fi)) => match rgba {
                            Some(pixels) => {
                                let c = sample_rgba(pixels, &axes, fj, fi);
                                [c.r, c.g, c.b, c.a]
                            }
                            None => {
                                let v = sample(&field.values, &axes, fj, fi, request.raster_sample_mode);
                                let c = cmap.map(v);
                                [c.r, c.g, c.b, c.a]
                            }
                        },
                        _ => [0, 0, 0, 0],
                    })
                    .collect()
            })
            .collect()
    };
    for (y, row) in rows.into_iter().enumerate() {
        for (x, px) in row.into_iter().enumerate() {
            image.put_pixel(x as u32, y as u32, PixelRgba(px));
        }
    }
    Ok(image)
}

/// `image` (this draw) laid over the frame of the same name drawn before it: every pixel outside `frame.inside`
/// takes the earlier frame's pixel, or none when there is no earlier frame of that name.
fn layered(mut image: RgbaImage, frame: &BareFrame, path: &Path) -> Result<RgbaImage, RustwxRenderError> {
    let (Some(_), Some(under)) = (frame.inside, frame.under.as_ref()) else {
        return Ok(image);
    };
    let below = match path.file_name().map(|name| under.join(name)) {
        Some(file) if file.is_file() => {
            let decoded = image::open(&file)
                .map_err(|source| RustwxRenderError::DecodeRenderedPng { source })?
                .to_rgba8();
            if decoded.dimensions() != image.dimensions() {
                return Err(RustwxRenderError::Difference(format!(
                    "{}: the frame below is {}x{}, this one {}x{}; layers of one frame share its size",
                    file.display(),
                    decoded.width(),
                    decoded.height(),
                    image.width(),
                    image.height()
                )));
            }
            Some(decoded)
        }
        _ => None,
    };
    let (w, h) = (frame.width as f64, frame.height as f64);
    let dlon = (frame.east_deg - frame.west_deg) / w;
    let dlat = (frame.north_deg - frame.south_deg) / h;
    for y in 0..frame.height {
        let lat = frame.north_deg - (y as f64 + 0.5) * dlat;
        for x in 0..frame.width {
            let lon = frame.west_deg + (x as f64 + 0.5) * dlon;
            if !frame.holds(lon, lat) {
                let px = below.as_ref().map(|b| *b.get_pixel(x, y)).unwrap_or(PixelRgba([0, 0, 0, 0]));
                image.put_pixel(x, y, px);
            }
        }
    }
    Ok(image)
}

fn save(
    request: &MapRenderRequest,
    frame: &BareFrame,
    path: &Path,
    png_options: &PngWriteOptions,
    plot_style: StaticPlotStyle,
) -> Result<RenderSaveTiming, RustwxRenderError> {
    let started = Instant::now();
    let image = layered(draw(request, frame, plot_style)?, frame, path)?;
    let (bytes, png_encode_ms) = encode_rgba_png_profile_with_options(&image, png_options);
    let write_started = Instant::now();
    // Written beside itself and renamed, so a reader of the frame folder never sees half a picture.
    let temporary = path.with_extension(format!("png.{}.tmp", std::process::id()));
    std::fs::write(&temporary, &bytes)
        .and_then(|_| std::fs::rename(&temporary, path))
        .map_err(|source| RustwxRenderError::WriteFile { path: path.display().to_string(), source })?;
    let file_write_ms = write_started.elapsed().as_millis();
    let mut timing = RenderSaveTiming::default();
    timing.png_timing.png_encode_ms = png_encode_ms;
    timing.png_timing.png_write_ms = file_write_ms;
    timing.png_timing.total_ms = png_encode_ms + file_write_ms;
    timing.file_write_ms = file_write_ms;
    timing.total_ms = started.elapsed().as_millis();
    timing.georeference_absent_reason = Some(format!(
        "bare equirectangular frame: west {}, east {}, south {}, north {} degrees over {} x {} pixels, row 0 north, \
         pixel centres at half a pixel",
        frame.west_deg, frame.east_deg, frame.south_deg, frame.north_deg, frame.width, frame.height
    ));
    Ok(timing)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(lat0: f64, dlat: f64, ny: usize, lon0: f64, dlon: f64, nx: usize) -> (Vec<f32>, Vec<f32>) {
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                lat.push((lat0 + j as f64 * dlat) as f32);
                lon.push((((lon0 + i as f64 * dlon) + 180.0).rem_euclid(360.0) - 180.0) as f32);
            }
        }
        (lat, lon)
    }

    #[test]
    fn a_global_grid_wraps_and_a_box_does_not() {
        let (lat, lon) = grid(-90.0, 1.0, 181, -180.0, 1.0, 360);
        let axes = regular_axes(&lat, &lon, 360, 181).unwrap();
        assert!(axes.periodic);
        assert!((column(&axes, 179.9).unwrap() - 359.9).abs() < 1e-9);
        let (lat, lon) = grid(30.0, 0.5, 21, -130.0, 0.5, 41);
        let axes = regular_axes(&lat, &lon, 41, 21).unwrap();
        assert!(!axes.periodic);
        assert!(column(&axes, -140.0).is_none());
        assert!(row(&axes, 50.0).is_none());
        assert!((row(&axes, 30.1).unwrap() - 0.2).abs() < 1e-6);
    }

    #[test]
    fn a_box_across_180_is_read_as_one_axis() {
        let (lat, lon) = grid(-20.0, 1.0, 11, 170.0, 1.0, 21);
        let axes = regular_axes(&lat, &lon, 21, 11).unwrap();
        assert!((axes.dlon - 1.0).abs() < 1e-6);
        assert!((column(&axes, -175.0).unwrap() - 15.0).abs() < 1e-6);
    }

    #[test]
    fn a_projected_grid_is_refused_by_name() {
        let (mut lat, lon) = grid(30.0, 0.5, 21, -130.0, 0.5, 41);
        lat[10 * 41 + 20] += 0.3;
        let err = regular_axes(&lat, &lon, 41, 21).unwrap_err();
        assert!(err.contains("not a regular latitude-longitude grid"), "{err}");
    }

    #[test]
    fn bilinear_skips_missing_corners() {
        let (lat, lon) = grid(0.0, 1.0, 2, 0.0, 1.0, 2);
        let axes = regular_axes(&lat, &lon, 2, 2).unwrap();
        let values = [1.0f32, f32::NAN, 3.0, 5.0];
        let v = sample(&values, &axes, 0.5, 0.5, RasterSampleMode::Linear);
        assert!((v - 3.0).abs() < 1e-9, "{v}");
        assert!(sample(&[f32::NAN; 4], &axes, 0.5, 0.5, RasterSampleMode::Linear).is_nan());
    }

    #[test]
    fn bounds_are_checked() {
        assert!(BareFrame::parse("-180,180,-90,90", 2048, 1024).is_ok());
        assert!(BareFrame::parse("170,200,-10,10", 100, 100).is_ok());
        assert!(BareFrame::parse("10,0,-10,10", 100, 100).is_err());
        assert!(BareFrame::parse("0,10,-95,10", 100, 100).is_err());
        assert!(BareFrame::parse("0,10,0,10", 0, 100).is_err());
    }

    #[test]
    fn a_layer_holds_its_own_part_of_the_box_across_180() {
        let dir = std::env::temp_dir();
        let frame = BareFrame::parse("-180,180,-90,90", 360, 180).unwrap().with_layer(Some("170,200,-10,10"), Some(&dir)).unwrap();
        assert!(frame.holds(175.0, 0.0));
        assert!(frame.holds(-170.0, 0.0));
        assert!(!frame.holds(-150.0, 0.0));
        assert!(!frame.holds(175.0, 20.0));
        assert!(BareFrame::parse("-180,180,-90,90", 360, 180).unwrap().with_layer(Some("0,1,0,1"), None).is_err());
    }
}
