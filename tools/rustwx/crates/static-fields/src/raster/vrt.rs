//! A GDAL VRT mosaic read over a window, from partial replicas of its
//! source files.
//!
//! The SoilGrids 2.0 layers are published on ISRIC's file server as one
//! VRT per layer (about 13,000 `ComplexSource` entries) over GeoTIFF
//! tiles of at most 450 x 450 pixels on the 250 m Interrupted Goode
//! Homolosine grid.  This module reads the subset of the VRT format
//! those files use -- one band, `ComplexSource`/`SimpleSource` entries
//! with a source band, `SrcRect`, `DstRect` and an optional `NODATA` --
//! and refuses, by name, any element outside it rather than misread it.
//!
//! Semantics are GDAL's for that subset: the band starts as its
//! `NoDataValue` (0 without one); sources are painted in file order,
//! later over earlier; a source pixel equal to that source's `NODATA` is
//! not painted.  A source whose `DstRect` size differs from its
//! `SrcRect` size, or whose `DstRect` is fractional, is sampled nearest
//! neighbour at destination pixel centres (four tiny stub tiles in the
//! published SoilGrids VRTs are; see the receipt's `scaled_sources`).
//!
//! Network transport is not here: the Python driver moves the bytes the
//! planner asks for into partial replicas (`geotiff::ranged_missing`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::error::{Result, StaticError};
use crate::raster::geotiff::{self, SampleType, TiffReader};
use crate::raster::{Crs, Raster};

fn invalid(message: impl Into<String>) -> StaticError {
    StaticError::Invalid(message.into())
}

/// One source of the band.
#[derive(Debug, Clone, PartialEq)]
pub struct VrtSource {
    /// `SourceFilename` as written (relative to the VRT when
    /// `relative` is true).
    pub file: String,
    pub relative: bool,
    /// `SourceProperties` raster size, when declared.
    pub size: Option<(usize, usize)>,
    /// `SrcRect` (x, y, w, h) in source pixels.
    pub src: [f64; 4],
    /// `DstRect` (x, y, w, h) in VRT pixels.
    pub dst: [f64; 4],
    pub nodata: Option<f64>,
}

impl VrtSource {
    fn unscaled(&self) -> bool {
        self.src[2] == self.dst[2]
            && self.src[3] == self.dst[3]
            && self.dst.iter().chain(self.src.iter()).all(|v| v.fract() == 0.0)
    }

    /// VRT columns [lo, hi) whose pixel centres fall in the DstRect.
    fn dst_span(offset: f64, size: f64) -> (i64, i64) {
        // Pixel i is covered when its centre i + 0.5 lies in
        // [offset, offset + size).
        let lo = (offset - 0.5).ceil() as i64;
        let hi = (offset + size - 0.5).ceil() as i64;
        (lo, hi)
    }

    fn src_index(&self, axis: usize, dst_pixel: i64) -> i64 {
        let (src_off, src_len, dst_off, dst_len) = (
            self.src[axis],
            self.src[axis + 2],
            self.dst[axis],
            self.dst[axis + 2],
        );
        let at = ((dst_pixel as f64 + 0.5 - dst_off) * src_len / dst_len + src_off).floor() as i64;
        at.clamp(src_off as i64, (src_off + src_len).ceil() as i64 - 1)
    }
}

/// The parsed VRT (one band).
#[derive(Debug, Clone)]
pub struct Vrt {
    pub width: usize,
    pub height: usize,
    pub transform: [f64; 6],
    pub data_type: String,
    pub nodata: Option<f64>,
    pub sources: Vec<VrtSource>,
}

fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let key = format!("{name}=\"");
    let at = tag.find(&key)? + key.len();
    let end = tag[at..].find('"')? + at;
    Some(&tag[at..end])
}

fn unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// The text between `<name ...>` and `</name>` of the first element
/// `name` in `body`, and the opening tag itself.
fn element<'a>(body: &'a str, name: &str) -> Option<(&'a str, &'a str)> {
    let open = format!("<{name}");
    let mut from = 0;
    loop {
        let at = body[from..].find(&open)? + from;
        let after = at + open.len();
        let next = body[after..].chars().next()?;
        if next == '>' || next == ' ' || next == '/' || next == '\n' || next == '\t' || next == '\r' {
            let tag_end = body[after..].find('>')? + after;
            let tag = &body[at..=tag_end];
            if tag.ends_with("/>") {
                return Some((tag, ""));
            }
            let close = format!("</{name}>");
            let end = body[tag_end + 1..].find(&close)? + tag_end + 1;
            return Some((tag, &body[tag_end + 1..end]));
        }
        from = after;
    }
}

fn number(text: &str, what: &str) -> Result<f64> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("VRT {what} {text:?} is not a finite number")))
}

fn rect(tag: &str, what: &str) -> Result<[f64; 4]> {
    let mut out = [0.0; 4];
    for (slot, name) in out.iter_mut().zip(["xOff", "yOff", "xSize", "ySize"]) {
        let text = attr(tag, name)
            .ok_or_else(|| invalid(format!("VRT {what} lacks {name}: {tag}")))?;
        *slot = number(text, what)?;
    }
    if out[2] <= 0.0 || out[3] <= 0.0 {
        return Err(invalid(format!("VRT {what} has no area: {tag}")));
    }
    Ok(out)
}

/// The source elements this reader models, and the child elements a
/// modelled source may carry.  Anything else changes values in a way
/// this reader does not implement and is refused by name.
const SOURCE_KINDS: [&str; 2] = ["ComplexSource", "SimpleSource"];
const SOURCE_CHILDREN: [&str; 6] = [
    "SourceFilename",
    "SourceBand",
    "SourceProperties",
    "SrcRect",
    "DstRect",
    "NODATA",
];
const BAND_CHILDREN_IGNORED: [&str; 4] = ["Metadata", "MDI", "ColorInterp", "Description"];

/// Parse the one-band VRT subset described in the module notes.
pub fn parse_vrt(text: &str) -> Result<Vrt> {
    let (dataset, body) = element(text, "VRTDataset")
        .ok_or_else(|| invalid("not a VRT: no <VRTDataset> element"))?;
    let width = number(
        attr(dataset, "rasterXSize").ok_or_else(|| invalid("VRT lacks rasterXSize"))?,
        "rasterXSize",
    )? as usize;
    let height = number(
        attr(dataset, "rasterYSize").ok_or_else(|| invalid("VRT lacks rasterYSize"))?,
        "rasterYSize",
    )? as usize;
    let (_, geo) =
        element(body, "GeoTransform").ok_or_else(|| invalid("VRT lacks a GeoTransform"))?;
    let parts: Vec<f64> = geo
        .split(',')
        .map(|part| number(part, "GeoTransform"))
        .collect::<Result<_>>()?;
    if parts.len() != 6 || parts[2] != 0.0 || parts[4] != 0.0 || parts[1] <= 0.0 || parts[5] >= 0.0 {
        return Err(invalid(format!(
            "VRT GeoTransform {geo:?} is not a north-up grid"
        )));
    }
    // GDAL order (x0, dx, rx, y0, ry, dy) -> the crate's [a, b, c, d, e, f].
    let transform = [parts[1], parts[2], parts[0], parts[4], parts[5], parts[3]];
    if body.matches("<VRTRasterBand").count() != 1 {
        return Err(invalid(format!(
            "VRT declares {} bands; this reader reads one",
            body.matches("<VRTRasterBand").count()
        )));
    }
    let (band_tag, band) =
        element(body, "VRTRasterBand").ok_or_else(|| invalid("VRT lacks a band"))?;
    if let Some(sub) = attr(band_tag, "subClass") {
        return Err(invalid(format!(
            "VRT band subClass {sub:?} (derived or warped) is outside this reader"
        )));
    }
    let data_type = attr(band_tag, "dataType").unwrap_or("Byte").to_string();
    let nodata = match element(band, "NoDataValue") {
        Some((_, value)) => Some(number(value, "NoDataValue")?),
        None => None,
    };

    let mut sources = Vec::new();
    let mut rest = band;
    loop {
        let next = rest.find('<');
        let Some(at) = next else { break };
        rest = &rest[at..];
        if rest.starts_with("</") || rest.starts_with("<!--") || rest.starts_with("<?") {
            let skip = rest.find('>').map(|i| i + 1).unwrap_or(rest.len());
            rest = &rest[skip..];
            continue;
        }
        let name: String = rest[1..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if SOURCE_KINDS.contains(&name.as_str()) {
            let (_, inner) = element(rest, &name)
                .ok_or_else(|| invalid(format!("VRT <{name}> is not closed")))?;
            sources.push(parse_source(&name, inner)?);
            let close = format!("</{name}>");
            let end = rest.find(&close).map(|i| i + close.len()).unwrap_or(rest.len());
            rest = &rest[end..];
        } else if name == "NoDataValue" || BAND_CHILDREN_IGNORED.contains(&name.as_str()) {
            let close = format!("</{name}>");
            let end = match rest.find(&close) {
                Some(i) => i + close.len(),
                None => rest.find('>').map(|i| i + 1).unwrap_or(rest.len()),
            };
            rest = &rest[end..];
        } else {
            return Err(invalid(format!(
                "VRT band element <{name}> is outside this reader's subset \
                 (ComplexSource/SimpleSource mosaics)"
            )));
        }
    }
    if sources.is_empty() {
        return Err(invalid("VRT band has no sources"));
    }
    Ok(Vrt {
        width,
        height,
        transform,
        data_type,
        nodata,
        sources,
    })
}

fn parse_source(kind: &str, inner: &str) -> Result<VrtSource> {
    let mut rest = inner;
    while let Some(at) = rest.find('<') {
        rest = &rest[at..];
        if rest.starts_with("</") {
            let skip = rest.find('>').map(|i| i + 1).unwrap_or(rest.len());
            rest = &rest[skip..];
            continue;
        }
        let name: String = rest[1..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !SOURCE_CHILDREN.contains(&name.as_str()) {
            return Err(invalid(format!(
                "VRT <{kind}> child <{name}> (scaling, lookup or masking) is \
                 outside this reader's subset"
            )));
        }
        let skip = rest.find('>').map(|i| i + 1).unwrap_or(rest.len());
        rest = &rest[skip..];
    }
    let (file_tag, file) = element(inner, "SourceFilename")
        .ok_or_else(|| invalid(format!("VRT <{kind}> lacks SourceFilename")))?;
    let relative = attr(file_tag, "relativeToVRT") == Some("1");
    if let Some((_, band)) = element(inner, "SourceBand") {
        if band.trim() != "1" {
            return Err(invalid(format!(
                "VRT source {file:?} reads band {band}; this reader reads band 1"
            )));
        }
    }
    let size = match element(inner, "SourceProperties") {
        Some((tag, _)) => match (attr(tag, "RasterXSize"), attr(tag, "RasterYSize")) {
            (Some(x), Some(y)) => Some((
                number(x, "RasterXSize")? as usize,
                number(y, "RasterYSize")? as usize,
            )),
            _ => None,
        },
        None => None,
    };
    let src = match element(inner, "SrcRect") {
        Some((tag, _)) => rect(tag, "SrcRect")?,
        None => match size {
            Some((w, h)) => [0.0, 0.0, w as f64, h as f64],
            None => return Err(invalid(format!("VRT source {file:?} lacks SrcRect"))),
        },
    };
    let dst = match element(inner, "DstRect") {
        Some((tag, _)) => rect(tag, "DstRect")?,
        None => return Err(invalid(format!("VRT source {file:?} lacks DstRect"))),
    };
    let nodata = match element(inner, "NODATA") {
        Some((_, value)) => Some(number(value, "NODATA")?),
        None => None,
    };
    Ok(VrtSource {
        file: unescape(file.trim()),
        relative,
        size,
        src,
        dst,
        nodata,
    })
}

/// A window of whole VRT pixels: (col, row, width, height).
pub type PixelWindow = (i64, i64, usize, usize);

/// The VRT pixel window a projected-metre window [x0, x1) x [y0, y1)
/// covers.  The window must lie on the VRT's pixel lattice: the route
/// this reader replaces (a WCS subset at native resolution) returned
/// those exact pixels, never a resampled grid.
pub fn window_pixels(vrt: &Vrt, window_m: [f64; 4]) -> Result<PixelWindow> {
    let [x0, x1, y0, y1] = window_m;
    let t = vrt.transform;
    let col = (x0 - t[2]) / t[0];
    let row = (y1 - t[5]) / t[4];
    let width = (x1 - x0) / t[0];
    let height = (y1 - y0) / -t[4];
    let lattice = |v: f64| (v - v.round()).abs() < 1e-6;
    if !(lattice(col) && lattice(row) && lattice(width) && lattice(height)) || width < 1.0 || height < 1.0 {
        return Err(invalid(format!(
            "window {window_m:?} m is not a whole-pixel window of the VRT's \
             {} m lattice (origin {}, {})",
            t[0], t[2], t[5]
        )));
    }
    Ok((col.round() as i64, row.round() as i64, width.round() as usize, height.round() as usize))
}

/// One source's share of a window.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceRead {
    /// Index into `Vrt::sources`.
    pub index: usize,
    /// Destination pixels [col_lo, col_hi) x [row_lo, row_hi), VRT space.
    pub dst_cols: (i64, i64),
    pub dst_rows: (i64, i64),
    /// Source pixel window (col, row, w, h) to read.
    pub src_window: (usize, usize, usize, usize),
}

/// Every source that paints a pixel of `window`, in paint order.
pub fn plan(vrt: &Vrt, window: PixelWindow) -> Vec<SourceRead> {
    let (wc, wr, ww, wh) = window;
    let (wc1, wr1) = (wc + ww as i64, wr + wh as i64);
    let mut out = Vec::new();
    for (index, source) in vrt.sources.iter().enumerate() {
        let (c0, c1) = VrtSource::dst_span(source.dst[0], source.dst[2]);
        let (r0, r1) = VrtSource::dst_span(source.dst[1], source.dst[3]);
        let (c0, c1) = (c0.max(wc), c1.min(wc1));
        let (r0, r1) = (r0.max(wr), r1.min(wr1));
        if c0 >= c1 || r0 >= r1 {
            continue;
        }
        let sc0 = source.src_index(0, c0);
        let sc1 = source.src_index(0, c1 - 1) + 1;
        let sr0 = source.src_index(1, r0);
        let sr1 = source.src_index(1, r1 - 1) + 1;
        out.push(SourceRead {
            index,
            dst_cols: (c0, c1),
            dst_rows: (r0, r1),
            src_window: (sc0 as usize, sr0 as usize, (sc1 - sc0) as usize, (sr1 - sr0) as usize),
        });
    }
    out
}

/// What [`read_window`] did, for the receipt.
#[derive(Debug, Clone, serde::Serialize)]
pub struct WindowAudit {
    pub output_shape: [usize; 2],
    pub window_pixels: [i64; 4],
    pub sources: Vec<String>,
    pub scaled_sources: Vec<String>,
    pub painted_pixels: u64,
    pub nodata_pixels: u64,
}

/// Paint `window` of the VRT from local replicas of its sources
/// (`replicas`: `SourceFilename` as written -> local file) and return
/// the window's values as f64 with the band's nodata (or 0) where no
/// source painted.  Pixels outside the VRT extent read as nodata.
pub fn read_window(
    vrt: &Vrt,
    window: PixelWindow,
    replicas: &BTreeMap<String, PathBuf>,
) -> Result<(Vec<f64>, WindowAudit)> {
    let (wc, wr, ww, wh) = window;
    let fill = vrt.nodata.unwrap_or(0.0);
    let mut out = vec![fill; ww * wh];
    let mut painted = vec![false; ww * wh];
    let mut used = Vec::new();
    let mut scaled = Vec::new();
    for read in plan(vrt, window) {
        let source = &vrt.sources[read.index];
        let path = replicas.get(&source.file).ok_or_else(|| {
            invalid(format!(
                "VRT source {:?} paints the window and no local replica of it was given",
                source.file
            ))
        })?;
        let mut reader = TiffReader::open(path)?;
        if let Some((w, h)) = source.size {
            if (reader.width, reader.height) != (w, h) {
                return Err(invalid(format!(
                    "VRT source {:?} is declared {w}x{h} and the file is {}x{}",
                    source.file, reader.width, reader.height
                )));
            }
        }
        let (sc, sr, sw, sh) = read.src_window;
        let values = reader.read_window_raw(sc, sr, sw, sh)?;
        let unscaled = source.unscaled();
        if !unscaled {
            scaled.push(source.file.clone());
        }
        for row in read.dst_rows.0..read.dst_rows.1 {
            let src_row = if unscaled {
                (row - source.dst[1] as i64 + source.src[1] as i64) as usize
            } else {
                source.src_index(1, row) as usize
            };
            for col in read.dst_cols.0..read.dst_cols.1 {
                let src_col = if unscaled {
                    (col - source.dst[0] as i64 + source.src[0] as i64) as usize
                } else {
                    source.src_index(0, col) as usize
                };
                let value = values[(src_row - sr) * sw + (src_col - sc)];
                if source.nodata == Some(value) || value.is_nan() {
                    continue;
                }
                let at = ((row - wr) as usize) * ww + (col - wc) as usize;
                out[at] = value;
                painted[at] = true;
            }
        }
        used.push(source.file.clone());
    }
    let painted_pixels = painted.iter().filter(|p| **p).count() as u64;
    let nodata_pixels = out.iter().filter(|v| **v == fill).count() as u64;
    Ok((
        out,
        WindowAudit {
            output_shape: [wh, ww],
            window_pixels: [wc, wr, ww as i64, wh as i64],
            sources: used,
            scaled_sources: scaled,
            painted_pixels,
            nodata_pixels,
        },
    ))
}

/// Read a window of a VRT mosaic and write it as a single-band GeoTIFF
/// on the window's own grid (`sample`, no nodata tag, the window's
/// geotransform), with every nodata pixel written as `nodata_as`.
pub fn write_window(
    vrt: &Vrt,
    window: PixelWindow,
    replicas: &BTreeMap<String, PathBuf>,
    crs: &Crs,
    sample: SampleType,
    nodata_as: f64,
    out_path: &Path,
) -> Result<WindowAudit> {
    let (values, audit) = read_window(vrt, window, replicas)?;
    let fill = vrt.nodata.unwrap_or(0.0);
    let values: Vec<f64> = values
        .into_iter()
        .map(|v| if v == fill { nodata_as } else { v })
        .collect();
    let (wc, wr, ww, wh) = window;
    let t = vrt.transform;
    let raster = Raster {
        ny: wh,
        nx: ww,
        values,
        transform: [t[0], 0.0, t[2] + t[0] * wc as f64, 0.0, t[4], t[5] + t[4] * wr as f64],
        crs: crs.clone(),
    };
    geotiff::write_band1(out_path, &raster, sample, None)?;
    Ok(audit)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = r#"<VRTDataset rasterXSize="8" rasterYSize="6">
  <SRS>IGH</SRS>
  <GeoTransform> 1000, 250, 0, 9000, 0, -250</GeoTransform>
  <VRTRasterBand dataType="Int16" band="1">
    <Metadata><MDI key="a">b</MDI></Metadata>
    <NoDataValue>-32768</NoDataValue>
    <ColorInterp>Gray</ColorInterp>
"#;

    fn source(file: &str, src: [f64; 4], dst: [f64; 4]) -> String {
        format!(
            r#"    <ComplexSource>
      <SourceFilename relativeToVRT="1">{file}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SourceProperties RasterXSize="{}" RasterYSize="{}" DataType="Int16" BlockXSize="4" BlockYSize="1" />
      <SrcRect xOff="{}" yOff="{}" xSize="{}" ySize="{}" />
      <DstRect xOff="{}" yOff="{}" xSize="{}" ySize="{}" />
      <NODATA>-32768</NODATA>
    </ComplexSource>
"#,
            src[2], src[3], src[0], src[1], src[2], src[3], dst[0], dst[1], dst[2], dst[3]
        )
    }

    fn vrt(sources: &[String]) -> String {
        format!("{HEAD}{}  </VRTRasterBand>\n</VRTDataset>\n", sources.concat())
    }

    #[test]
    fn parses_the_published_subset() {
        let text = vrt(&[source("./a/t_1-1.tif", [0., 0., 4., 3.], [0., 0., 4., 3.])]);
        let parsed = parse_vrt(&text).unwrap();
        assert_eq!((parsed.width, parsed.height), (8, 6));
        assert_eq!(parsed.transform, [250.0, 0.0, 1000.0, 0.0, -250.0, 9000.0]);
        assert_eq!(parsed.nodata, Some(-32768.0));
        assert_eq!(parsed.sources.len(), 1);
        assert_eq!(parsed.sources[0].file, "./a/t_1-1.tif");
        assert!(parsed.sources[0].relative);
        assert_eq!(parsed.sources[0].size, Some((4, 3)));
    }

    #[test]
    fn refuses_what_it_does_not_model() {
        let scaled = vrt(&[source("x.tif", [0., 0., 4., 3.], [0., 0., 4., 3.])
            .replace("<NODATA>", "<ScaleRatio>2</ScaleRatio><NODATA>")]);
        let err = parse_vrt(&scaled).unwrap_err().to_string();
        assert!(err.contains("ScaleRatio"), "{err}");
        let kernel = vrt(&[source("x.tif", [0., 0., 4., 3.], [0., 0., 4., 3.])
            .replace("ComplexSource", "KernelFilteredSource")]);
        let err = parse_vrt(&kernel).unwrap_err().to_string();
        assert!(err.contains("KernelFilteredSource"), "{err}");
    }

    #[test]
    fn a_metre_window_must_sit_on_the_lattice() {
        let parsed = parse_vrt(&vrt(&[source("x.tif", [0., 0., 4., 3.], [0., 0., 4., 3.])])).unwrap();
        assert_eq!(window_pixels(&parsed, [1500.0, 2500.0, 8000.0, 8500.0]).unwrap(), (2, 2, 4, 2));
        assert!(window_pixels(&parsed, [1510.0, 2500.0, 8000.0, 8500.0]).is_err());
    }

    #[test]
    fn plans_only_sources_that_paint_the_window() {
        let parsed = parse_vrt(&vrt(&[
            source("left.tif", [0., 0., 4., 6.], [0., 0., 4., 6.]),
            source("right.tif", [0., 0., 4., 6.], [4., 0., 4., 6.]),
        ]))
        .unwrap();
        let reads = plan(&parsed, (5, 1, 2, 3));
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].index, 1);
        assert_eq!(reads[0].src_window, (1, 1, 2, 3));
        let both = plan(&parsed, (3, 4, 2, 2));
        assert_eq!(both.iter().map(|r| r.index).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(both[0].src_window, (3, 4, 1, 2));
        assert_eq!(both[1].src_window, (0, 4, 1, 2));
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vrt-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tile(path: &Path, nx: usize, ny: usize, value: impl Fn(usize, usize) -> f64) {
        let raster = Raster {
            ny,
            nx,
            values: (0..ny * nx).map(|at| value(at % nx, at / nx)).collect(),
            transform: [250.0, 0.0, 0.0, 0.0, -250.0, 0.0],
            crs: Crs::InterruptedGoodeHomolosine,
        };
        geotiff::write_band1(path, &raster, SampleType::I16, None).unwrap();
    }

    #[test]
    fn later_sources_paint_over_earlier_except_where_they_hold_nodata() {
        let dir = scratch("paint");
        tile(&dir.join("a.tif"), 4, 6, |_, _| 10.0);
        // b covers columns 2..6: its column 0 is nodata, so a shows through.
        tile(&dir.join("b.tif"), 4, 6, |c, _| if c == 0 { -32768.0 } else { 20.0 });
        let parsed = parse_vrt(&vrt(&[
            source("a.tif", [0., 0., 4., 6.], [0., 0., 4., 6.]),
            source("b.tif", [0., 0., 4., 6.], [2., 0., 4., 6.]),
        ]))
        .unwrap();
        let replicas: BTreeMap<String, PathBuf> = [("a.tif", "a.tif"), ("b.tif", "b.tif")]
            .into_iter()
            .map(|(k, v)| (k.to_string(), dir.join(v)))
            .collect();
        let (values, audit) = read_window(&parsed, (0, 0, 8, 1), &replicas).unwrap();
        assert_eq!(values, vec![10., 10., 10., 20., 20., 20., -32768., -32768.]);
        assert_eq!(audit.painted_pixels, 6);
        assert_eq!(audit.nodata_pixels, 2);
        let out = dir.join("window.tif");
        write_window(&parsed, (0, 0, 8, 1), &replicas, &Crs::InterruptedGoodeHomolosine, SampleType::I16, 0.0, &out)
            .unwrap();
        let mut reader = TiffReader::open(&out).unwrap();
        assert_eq!(reader.read_window_raw(0, 0, 8, 1).unwrap(), vec![10., 10., 10., 20., 20., 20., 0., 0.]);
        assert_eq!(reader.transform, [250.0, 0.0, 1000.0, 0.0, -250.0, 9000.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_ranged_replica_needs_the_header_and_only_the_window_blocks() {
        let dir = scratch("ranged");
        let full = dir.join("full.tif");
        // 600 x 600 Int16 in 256 x 256 tiles: nine blocks, IFD after them.
        // Scrambled values, so the deflated blocks stay near their raw
        // size and the window's one block is a small share of the file.
        tile(&full, 600, 600, |c, r| {
            let x = (c as u64 * 600 + r as u64).wrapping_mul(6364136223846793005).rotate_left(29);
            (x % 30000) as f64
        });
        let bytes = std::fs::read(&full).unwrap();
        let replica = dir.join("replica.tif");
        std::fs::write(&replica, vec![0u8; bytes.len()]).unwrap();
        let window = (300, 10, 20, 20);
        let mut present: Vec<(u64, u64)> = Vec::new();
        let mut rounds = 0;
        loop {
            let missing = geotiff::ranged_missing(&replica, bytes.len() as u64, &present, window).unwrap();
            if missing.is_empty() {
                break;
            }
            rounds += 1;
            assert!(rounds <= 5, "{missing:?}");
            let mut file = std::fs::OpenOptions::new().write(true).open(&replica).unwrap();
            for (offset, len) in missing {
                use std::io::{Seek, SeekFrom, Write};
                file.seek(SeekFrom::Start(offset)).unwrap();
                file.write_all(&bytes[offset as usize..(offset + len) as usize]).unwrap();
                present.push((offset, len));
            }
        }
        let held: u64 = present.iter().map(|(_, len)| len).sum();
        assert!(held < bytes.len() as u64 / 3, "{held} of {}", bytes.len());
        let mut partial = TiffReader::open(&replica).unwrap();
        let mut whole = TiffReader::open(&full).unwrap();
        assert_eq!(
            partial.read_window_raw(300, 10, 20, 20).unwrap(),
            whole.read_window_raw(300, 10, 20, 20).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stretched_source_samples_at_pixel_centres() {
        // A 1x2 source stretched over a 4x4 destination at a half-pixel
        // offset (the published VRTs carry four such stubs).
        let parsed = parse_vrt(&vrt(&[source("stub.tif", [0., 0., 1., 2.], [1.5, 0.5, 4., 4.])])).unwrap();
        let s = &parsed.sources[0];
        assert!(!s.unscaled());
        assert_eq!(VrtSource::dst_span(1.5, 4.0), (1, 5));
        assert_eq!(s.src_index(1, 0), 0);
        assert_eq!(s.src_index(1, 1), 0);
        assert_eq!(s.src_index(1, 2), 1);
        assert_eq!(s.src_index(1, 3), 1);
        assert_eq!(s.src_index(0, 4), 0);
    }
}
