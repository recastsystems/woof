//! LANE 3.  GeoTIFF decode/encode.
//!
//! Decode: classic and BigTIFF, striped and tiled, compression none /
//! deflate (8 and legacy 32946) / LZW (5), predictor none / horizontal
//! / floating-point, samples u8/i16/u16/i32/f32/f64, GeoTIFF
//! georeferencing (pixel scale + tiepoint or transform matrix), the
//! GDAL nodata tag, the CRS keys the closed [`super::Crs`] set covers,
//! plus an explicit override slot for sources whose files carry no
//! CRS.  Reads are windowed — only the strips/tiles a window touches
//! are fetched and inflated — so the multi-gigabyte CONUS land-cover
//! raster is read through the same seam as a one-degree tile.  Refuse
//! — by name — anything outside that envelope rather than misread it.
//!
//! Encode: the derived-window writer (`derive_terrain_window`,
//! `derive_global_terrain_window`, `derive_landcover_window`
//! replacements): single band, deflate, tiled 256x256, predictor 2
//! (integers) / 3 (floats), little-endian, fixed tag order —
//! byte-deterministic for identical inputs because the derivation
//! cache is keyed by content digest.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::{Result, StaticError};
use crate::raster::{Crs, Raster};

fn invalid(message: impl Into<String>) -> StaticError {
    StaticError::Invalid(message.into())
}

// ---------------------------------------------------------------------------
// Sample formats
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleType {
    U8,
    U16,
    I16,
    I32,
    F32,
    F64,
}

impl SampleType {
    fn bytes(self) -> usize {
        match self {
            SampleType::U8 => 1,
            SampleType::U16 | SampleType::I16 => 2,
            SampleType::I32 | SampleType::F32 => 4,
            SampleType::F64 => 8,
        }
    }

    fn from_tags(bits: u16, format: u16, path: &Path) -> Result<Self> {
        Ok(match (bits, format) {
            (8, 1) => SampleType::U8,
            (16, 1) => SampleType::U16,
            (16, 2) => SampleType::I16,
            (32, 2) => SampleType::I32,
            (32, 3) => SampleType::F32,
            (64, 3) => SampleType::F64,
            _ => {
                return Err(invalid(format!(
                    "GeoTIFF {path:?}: sample type ({bits} bits, \
                     SampleFormat {format}) is outside the substrate's \
                     decode envelope (u8/u16/i16/i32/f32/f64)"
                )));
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Low-level byte access
// ---------------------------------------------------------------------------

struct ByteReader {
    file: File,
    little_endian: bool,
}

impl ByteReader {
    fn read_at(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        self.file.seek(SeekFrom::Start(offset))?;
        let mut buffer = vec![0u8; len];
        self.file.read_exact(&mut buffer)?;
        Ok(buffer)
    }

    fn u16_from(&self, raw: &[u8]) -> u16 {
        let pair = [raw[0], raw[1]];
        if self.little_endian {
            u16::from_le_bytes(pair)
        } else {
            u16::from_be_bytes(pair)
        }
    }

    fn u32_from(&self, raw: &[u8]) -> u32 {
        let quad = [raw[0], raw[1], raw[2], raw[3]];
        if self.little_endian {
            u32::from_le_bytes(quad)
        } else {
            u32::from_be_bytes(quad)
        }
    }

    fn u64_from(&self, raw: &[u8]) -> u64 {
        let oct: [u8; 8] = raw[..8].try_into().unwrap();
        if self.little_endian {
            u64::from_le_bytes(oct)
        } else {
            u64::from_be_bytes(oct)
        }
    }

    fn f64_from(&self, raw: &[u8]) -> f64 {
        f64::from_bits(self.u64_from(raw))
    }
}

fn decode_lzw_bounded(compressed: &[u8], expected: usize) -> std::result::Result<Vec<u8>, String> {
    let mut decoder = weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
    let mut raw = vec![0u8; expected + 1];
    let (mut input, mut output) = (0usize, 0usize);
    loop {
        let step = decoder.decode_bytes(&compressed[input..], &mut raw[output..]);
        input += step.consumed_in;
        output += step.consumed_out;
        if output > expected {
            return Err(format!("decoded more than the declared {expected} bytes"));
        }
        match step.status.map_err(|err| err.to_string())? {
            weezl::LzwStatus::Done => {
                raw.truncate(output);
                return Ok(raw);
            }
            weezl::LzwStatus::NoProgress => return Err("truncated LZW stream".into()),
            weezl::LzwStatus::Ok => {}
        }
    }
}

/// One parsed IFD entry with its payload fully fetched.
#[derive(Debug, Clone)]
struct TagEntry {
    field_type: u16,
    count: u64,
    payload: Vec<u8>,
}

const TYPE_SIZES: [usize; 19] = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4, 0, 0, 8, 8, 8];

/// Bytes per value of an IFD field type.
///
/// `field_type` is a raw `u16` read straight off disk, so the lookup is
/// bounds-checked: a type outside TIFF 6.0 (1-12) and BigTIFF (13, 16-18) is
/// a malformed IFD, not an index into this table.  Types the table records as
/// zero-width (14, 15) get one byte here so the IFD scan and the tag reader
/// agree on every payload length; the per-type match in the reader is what
/// refuses them.
fn type_size(field_type: u16) -> usize {
    *TYPE_SIZES
        .get(field_type as usize)
        .filter(|size| **size > 0)
        .unwrap_or(&1)
}

// ---------------------------------------------------------------------------
// The reader
// ---------------------------------------------------------------------------

/// One open single-band GeoTIFF, first IFD (full resolution; COG
/// overviews in later IFDs are deliberately ignored).
pub struct TiffReader {
    bytes: ByteReader,
    path: std::path::PathBuf,
    pub width: usize,
    pub height: usize,
    sample: SampleType,
    compression: u16,
    predictor: u16,
    /// (tile_width, tile_height) for tiled files; strips are treated
    /// as width x rows_per_strip tiles in a single column.
    block_w: usize,
    block_h: usize,
    tiled: bool,
    offsets: Vec<u64>,
    byte_counts: Vec<u64>,
    pub nodata: Option<f64>,
    pub transform: [f64; 6],
    pub crs: Option<Crs>,
    /// Why the file's own GeoKeys were not read into `crs` (a CRS
    /// outside the closed inventory): raised at read time when no
    /// `crs_override` is declared, instead of at open.
    pub crs_refusal: Option<String>,
    cache: std::collections::VecDeque<(usize, Vec<u8>)>,
    cache_bytes: usize,
    cache_budget: usize,
}

impl TiffReader {
    pub fn open(path: &Path) -> Result<TiffReader> {
        let file = File::open(path).map_err(|err| {
            StaticError::Missing(format!("high-resolution raster missing: {path:?} ({err})"))
        })?;
        // Every byte length below this point is computed from a field read
        // off the disk.  `read_at` allocates `vec![0u8; len]` before it
        // reads, and Rust's allocation-failure path is `abort`, not an
        // error, so a hostile or truncated file's count has to be refused
        // BEFORE the allocation rather than after the read fails.  A
        // BigTIFF entry count is a full u64; `entry_size * count` overflows
        // usize outright at 2^60-ish, which is a debug panic and a silent
        // wrap in release.  The file's own length is the exact ceiling --
        // it cannot hold more IFD table or more tag payload than it has
        // bytes -- so a well-formed file is never refused by this bound.
        // Same shape as MAX_GRIB1_GRID_CELLS in
        // rw-wrfbatch/src/grib_import.rs.
        let file_len = file.metadata()?.len();
        let bounded_len = |what: &str, count: u64, unit: usize| -> Result<usize> {
            count
                .checked_mul(unit as u64)
                .filter(|total| *total <= file_len)
                .and_then(|total| usize::try_from(total).ok())
                .ok_or_else(|| {
                    invalid(format!(
                        "{path:?}: TIFF {what} declares {count} values of \
                         {unit} bytes, which the {file_len}-byte file \
                         cannot hold"
                    ))
                })
        };
        let mut bytes = ByteReader {
            file,
            little_endian: true,
        };
        let header = bytes.read_at(0, 8)?;
        let little_endian = match &header[0..2] {
            b"II" => true,
            b"MM" => false,
            other => {
                return Err(invalid(format!(
                    "{path:?} is not a TIFF (byte-order mark {other:?})"
                )));
            }
        };
        bytes.little_endian = little_endian;
        let magic = bytes.u16_from(&header[2..4]);
        let (big, first_ifd) = match magic {
            42 => (false, bytes.u32_from(&header[4..8]) as u64),
            43 => {
                let more = bytes.read_at(4, 12)?;
                let offset_size = bytes.u16_from(&more[0..2]);
                if offset_size != 8 {
                    return Err(invalid(format!(
                        "{path:?}: BigTIFF offset size {offset_size} \
                         is not 8"
                    )));
                }
                (true, bytes.u64_from(&more[4..12]))
            }
            other => return Err(invalid(format!("{path:?} is not a TIFF (magic {other})"))),
        };

        let mut tags: std::collections::BTreeMap<u16, TagEntry> = std::collections::BTreeMap::new();
        let (entry_size, count_len) = if big {
            (20usize, 8usize)
        } else {
            (12usize, 2usize)
        };
        let count_raw = bytes.read_at(first_ifd, count_len)?;
        let entry_count = if big {
            bytes.u64_from(&count_raw)
        } else {
            bytes.u16_from(&count_raw) as u64
        };
        let table = bytes.read_at(
            first_ifd + count_len as u64,
            bounded_len("IFD entry table", entry_count, entry_size)?,
        )?;
        for index in 0..entry_count as usize {
            let raw = &table[index * entry_size..(index + 1) * entry_size];
            let tag = bytes.u16_from(&raw[0..2]);
            let field_type = bytes.u16_from(&raw[2..4]);
            let count = if big {
                bytes.u64_from(&raw[4..12])
            } else {
                bytes.u32_from(&raw[4..8]) as u64
            };
            let value_raw = if big { &raw[12..20] } else { &raw[8..12] };
            let type_size = type_size(field_type);
            let total = bounded_len("tag payload", count, type_size)?;
            let inline_cap = if big { 8 } else { 4 };
            let entry = if total <= inline_cap {
                TagEntry {
                    field_type,
                    count,
                    payload: value_raw[..total.min(inline_cap)].to_vec(),
                }
            } else {
                let offset = if big {
                    bytes.u64_from(value_raw)
                } else {
                    bytes.u32_from(value_raw) as u64
                };
                TagEntry {
                    field_type,
                    count,
                    payload: bytes.read_at(offset, total)?,
                }
            };
            tags.insert(tag, entry);
        }

        let get_ints = |tag: u16| -> Option<Vec<u64>> {
            let entry = tags.get(&tag)?;
            let size = type_size(entry.field_type);
            let mut out = Vec::with_capacity(entry.count as usize);
            for index in 0..entry.count as usize {
                let raw = &entry.payload[index * size..(index + 1) * size];
                out.push(match entry.field_type {
                    1 | 2 | 6 | 7 => raw[0] as u64,
                    3 => bytes.u16_from(raw) as u64,
                    4 => bytes.u32_from(raw) as u64,
                    16 | 17 => bytes.u64_from(raw),
                    8 => bytes.u16_from(raw) as u64,
                    9 => bytes.u32_from(raw) as u64,
                    _ => return None,
                });
            }
            Some(out)
        };
        let get_doubles = |tag: u16| -> Option<Vec<f64>> {
            let entry = tags.get(&tag)?;
            if entry.field_type != 12 {
                return None;
            }
            Some(
                entry
                    .payload
                    .chunks_exact(8)
                    .map(|raw| bytes.f64_from(raw))
                    .collect(),
            )
        };
        let get_ascii = |tag: u16| -> Option<String> {
            let entry = tags.get(&tag)?;
            let text: Vec<u8> = entry
                .payload
                .iter()
                .copied()
                .take_while(|byte| *byte != 0)
                .collect();
            String::from_utf8(text).ok()
        };
        let first_int = |tag: u16| get_ints(tag).and_then(|v| v.first().copied());

        let width = first_int(256)
            .ok_or_else(|| invalid(format!("{path:?}: TIFF has no ImageWidth")))?
            as usize;
        let height = first_int(257)
            .ok_or_else(|| invalid(format!("{path:?}: TIFF has no ImageLength")))?
            as usize;
        if width == 0 || height == 0 {
            return Err(invalid(format!(
                "{path:?}: TIFF declares a {width}x{height} image; the \
                 substrate reads rasters with at least one pixel"
            )));
        }
        let samples_per_pixel = first_int(277).unwrap_or(1);
        if samples_per_pixel != 1 {
            return Err(invalid(format!(
                "{path:?}: {samples_per_pixel} samples per pixel; the \
                 substrate reads single-band rasters only"
            )));
        }
        let bits = first_int(258).unwrap_or(1) as u16;
        let format = first_int(339).unwrap_or(1) as u16;
        let sample = SampleType::from_tags(bits, format, path)?;
        let compression = first_int(259).unwrap_or(1) as u16;
        if !matches!(compression, 1 | 5 | 8 | 32946) {
            return Err(invalid(format!(
                "{path:?}: TIFF compression {compression} is outside \
                 the substrate's decode envelope (none, LZW, deflate)"
            )));
        }
        let predictor = first_int(317).unwrap_or(1) as u16;
        if !matches!(predictor, 1 | 2 | 3) {
            return Err(invalid(format!(
                "{path:?}: TIFF predictor {predictor} is not \
                 none/horizontal/floating-point"
            )));
        }
        let planar = first_int(284).unwrap_or(1);
        if planar != 1 {
            return Err(invalid(format!(
                "{path:?}: planar configuration {planar} is not chunky"
            )));
        }

        let (tiled, block_w, block_h, offsets, byte_counts) = if tags.contains_key(&324) {
            let tile_w = first_int(322)
                .ok_or_else(|| invalid(format!("{path:?}: tiled TIFF lacks TileWidth")))?
                as usize;
            let tile_h = first_int(323)
                .ok_or_else(|| invalid(format!("{path:?}: tiled TIFF lacks TileLength")))?
                as usize;
            (
                true,
                tile_w,
                tile_h,
                get_ints(324).unwrap_or_default(),
                get_ints(325).unwrap_or_default(),
            )
        } else {
            let rows = first_int(278).unwrap_or(height as u64) as usize;
            (
                false,
                width,
                rows,
                get_ints(273).unwrap_or_default(),
                get_ints(279).unwrap_or_default(),
            )
        };
        if block_w == 0 || block_h == 0 {
            // TileWidth/TileLength (322/323) and RowsPerStrip (278) come
            // straight off disk with no floor of their own.  A zero reaches
            // `read_window_raw`'s `row_off / self.block_h` as an integer
            // divide by zero -- a process abort, not a refusal -- and a
            // truncated download leaving a `00 00` RowsPerStrip word is how
            // it gets there.
            return Err(invalid(format!(
                "{path:?}: TIFF declares a {block_w}x{block_h} \
                 {} block; both extents must be positive",
                if tiled { "tile" } else { "strip" }
            )));
        }
        if offsets.is_empty() || offsets.len() != byte_counts.len() {
            return Err(invalid(format!(
                "{path:?}: TIFF block offsets/counts are inconsistent \
                 ({} offsets, {} counts)",
                offsets.len(),
                byte_counts.len()
            )));
        }

        // Georeferencing: pixel scale + tiepoint, or the full matrix.
        let transform = if let Some(matrix) = get_doubles(34264) {
            if matrix.len() < 8 {
                return Err(invalid(format!(
                    "{path:?}: ModelTransformation carries \
                     {} values, expected 16",
                    matrix.len()
                )));
            }
            [
                matrix[0], matrix[1], matrix[3], matrix[4], matrix[5], matrix[7],
            ]
        } else {
            let scale = get_doubles(33550).ok_or_else(|| {
                invalid(format!(
                    "{path:?}: GeoTIFF lacks both ModelPixelScale and \
                     ModelTransformation"
                ))
            })?;
            let tie = get_doubles(33922)
                .ok_or_else(|| invalid(format!("{path:?}: GeoTIFF lacks ModelTiepoint")))?;
            if scale.len() < 2 || tie.len() < 6 {
                return Err(invalid(format!(
                    "{path:?}: GeoTIFF pixel scale/tiepoint are too short"
                )));
            }
            let (i, j, x, y) = (tie[0], tie[1], tie[3], tie[4]);
            [
                scale[0],
                0.0,
                x - i * scale[0],
                0.0,
                -scale[1],
                y + j * scale[1],
            ]
        };

        // GTRasterTypeGeoKey = RasterPixelIsPoint: the tiepoint names a
        // pixel CENTRE, not the raster's upper-left corner, so the
        // origin is half a pixel north-west of it.  This is the
        // GeoTIFF spec's rule and what GDAL applies; skipping it
        // georeferences the whole raster half a pixel south-east.
        //
        // It is not a theoretical case.  Copernicus DEM GLO-30 -- the
        // near-global terrain source `terrain_source = "auto"` picks
        // outside the United States -- ships PixelIsPoint with a
        // tiepoint at (8.0, 47.0) for the N46/E008 tile.  Read without
        // the shift, the mosaic samples the wrong 30 m source pixel
        // wherever the half-pixel crosses a pixel boundary, and the
        // warp onto the model grid carries the bias through: MEASURED
        // on a real 500 m Alpine domain, max |delta| 62.2 m and mean
        // |delta| 8.05 m of terrain height against the rasterio path.
        //
        // The committed lane-3 goldens could not catch this: they were
        // written out of the source tiles BY RASTERIO, which emits
        // PixelIsArea with the shift already folded into the tiepoint,
        // so the fixtures never carried the tag under test.
        let transform = if raster_pixel_is_point(&tags, &bytes) {
            [
                transform[0],
                transform[1],
                transform[2] - 0.5 * transform[0] - 0.5 * transform[1],
                transform[3],
                transform[4],
                transform[5] - 0.5 * transform[3] - 0.5 * transform[4],
            ]
        } else {
            transform
        };

        let nodata = get_ascii(42113).and_then(|text| {
            let trimmed = text.trim().to_ascii_lowercase();
            if trimmed == "nan" {
                Some(f64::NAN)
            } else {
                trimmed.parse::<f64>().ok()
            }
        });

        // A file whose GeoKeys name a CRS the closed inventory does not
        // carry is still opened: an explicit `crs_override` (the caller's
        // declared CRS, e.g. the SoilGrids Interrupted Goode Homolosine
        // proj string) stands in for it at read time, and a read without
        // one is refused there with this same text. Origin: on 2026-10-15
        // ISRIC's WCS began writing GTModelType 32767 (user-defined) into
        // its IGH tiles, and every SoilGrids read died at open() before
        // the override was consulted (WOOF SF/NYC/Toronto, 10-15..10-19).
        let (crs, crs_refusal) = match parse_geokeys(path, &tags, &bytes) {
            Ok(crs) => (crs, None),
            Err(StaticError::Invalid(text)) => (None, Some(text)),
            Err(err) => return Err(err),
        };

        Ok(TiffReader {
            bytes,
            path: path.to_path_buf(),
            width,
            height,
            sample,
            compression,
            predictor,
            block_w,
            block_h,
            tiled,
            offsets,
            byte_counts,
            nodata,
            transform,
            crs,
            crs_refusal,
            cache: std::collections::VecDeque::new(),
            cache_bytes: 0,
            cache_budget: 0,
        })
    }

    /// Decode one block (tile or strip) into raw sample bytes.
    fn block_bytes(&mut self, index: usize, rows_in_block: usize) -> Result<Vec<u8>> {
        if let Some(position) = self.cache.iter().position(|(key, _)| *key == index) {
            let entry = self.cache.remove(position).unwrap();
            let raw = entry.1.clone();
            self.cache.push_back(entry);
            return Ok(raw);
        }
        let offset = self.offsets[index];
        let count = self.byte_counts[index] as usize;
        let expected = self
            .block_w
            .checked_mul(rows_in_block)
            .and_then(|n| n.checked_mul(self.sample.bytes()))
            .ok_or_else(|| invalid("GeoTIFF block sample count overflow"))?;
        // A single giant compressed strip cannot be window-decoded by this
        // tiled substrate. Refuse before either allocation, so a malformed or
        // whole-image strip cannot recreate the static-stage RSS failure.
        const MAX_DECODE_BLOCK_BYTES: usize = 64 * 1024 * 1024;
        if expected > MAX_DECODE_BLOCK_BYTES || count > MAX_DECODE_BLOCK_BYTES {
            return Err(invalid(format!(
                "{:?}: TIFF block {index} needs {expected} decoded bytes and {count} encoded bytes, exceeding the 64 MiB static decode budget",
                self.path
            )));
        }
        let compressed = self.bytes.read_at(offset, count)?;
        let mut raw = match self.compression {
            1 => compressed,
            8 | 32946 => {
                miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&compressed, expected)
                    .map_err(|err| {
                        invalid(format!(
                            "{:?}: deflate block {index} failed to inflate: {err}",
                            self.path
                        ))
                    })?
            }
            5 => decode_lzw_bounded(&compressed, expected).map_err(|err| {
                invalid(format!(
                    "{:?}: LZW block {index} failed to decode: {err}",
                    self.path
                ))
            })?,
            other => {
                return Err(invalid(format!(
                    "{:?}: unsupported compression {other}",
                    self.path
                )));
            }
        };
        if raw.len() < expected {
            return Err(invalid(format!(
                "{:?}: block {index} decoded to {} bytes, expected \
                 at least {expected}",
                self.path,
                raw.len()
            )));
        }
        raw.truncate(expected);
        self.undo_predictor(&mut raw, rows_in_block);
        if raw.len() <= self.cache_budget {
            while self.cache_bytes + raw.len() > self.cache_budget {
                if let Some((_, old)) = self.cache.pop_front() {
                    self.cache_bytes -= old.len();
                }
            }
            self.cache_bytes += raw.len();
            self.cache.push_back((index, raw.clone()));
        }
        Ok(raw)
    }

    fn undo_predictor(&self, raw: &mut [u8], rows: usize) {
        let sample_bytes = self.sample.bytes();
        let row_samples = self.block_w;
        let row_bytes = row_samples * sample_bytes;
        match self.predictor {
            1 => {}
            2 => {
                // Horizontal differencing is between SAMPLES, so the
                // accumulation has to read and write them in the file's
                // declared byte order -- the same `little_endian` predictor 3
                // and `sample_to_f64` consult.  Undone on byte-swapped words
                // the carries cross the wrong byte lanes, so the result is
                // arithmetic garbage rather than a byte-swapped answer.
                let le = self.bytes.little_endian;
                for row in 0..rows {
                    let start = row * row_bytes;
                    match self.sample {
                        SampleType::U8 => {
                            for i in 1..row_samples {
                                raw[start + i] = raw[start + i].wrapping_add(raw[start + i - 1]);
                            }
                        }
                        SampleType::U16 | SampleType::I16 => {
                            let load = |raw: &[u8], at: usize| {
                                let pair = [raw[at], raw[at + 1]];
                                if le {
                                    u16::from_le_bytes(pair)
                                } else {
                                    u16::from_be_bytes(pair)
                                }
                            };
                            let mut prev = load(raw, start);
                            for i in 1..row_samples {
                                let at = start + i * 2;
                                let cur = load(raw, at).wrapping_add(prev);
                                let stored = if le {
                                    cur.to_le_bytes()
                                } else {
                                    cur.to_be_bytes()
                                };
                                raw[at..at + 2].copy_from_slice(&stored);
                                prev = cur;
                            }
                        }
                        SampleType::I32 => {
                            let load = |raw: &[u8], at: usize| {
                                let word: [u8; 4] = raw[at..at + 4].try_into().unwrap();
                                if le {
                                    u32::from_le_bytes(word)
                                } else {
                                    u32::from_be_bytes(word)
                                }
                            };
                            let mut prev = load(raw, start);
                            for i in 1..row_samples {
                                let at = start + i * 4;
                                let cur = load(raw, at).wrapping_add(prev);
                                let stored = if le {
                                    cur.to_le_bytes()
                                } else {
                                    cur.to_be_bytes()
                                };
                                raw[at..at + 4].copy_from_slice(&stored);
                                prev = cur;
                            }
                        }
                        SampleType::F32 | SampleType::F64 => {}
                    }
                }
            }
            3 => {
                // Floating-point predictor: per row, cumulative byte
                // deltas, then byte planes (stored MSB-first)
                // reassembled into the file's declared byte order.
                let le = self.bytes.little_endian;
                let mut assembled = vec![0u8; row_bytes];
                for row in 0..rows {
                    let start = row * row_bytes;
                    let slice = &mut raw[start..start + row_bytes];
                    for i in 1..row_bytes {
                        slice[i] = slice[i].wrapping_add(slice[i - 1]);
                    }
                    for sample_index in 0..row_samples {
                        for byte_index in 0..sample_bytes {
                            let at = if le {
                                sample_bytes - 1 - byte_index
                            } else {
                                byte_index
                            };
                            assembled[sample_index * sample_bytes + at] =
                                slice[byte_index * row_samples + sample_index];
                        }
                    }
                    slice.copy_from_slice(&assembled);
                }
            }
            _ => {}
        }
    }

    fn sample_to_f64(&self, raw: &[u8], index: usize) -> f64 {
        let s = self.sample.bytes();
        let at = index * s;
        let le = self.bytes.little_endian;
        match self.sample {
            SampleType::U8 => raw[at] as f64,
            SampleType::U16 => {
                let pair = [raw[at], raw[at + 1]];
                (if le {
                    u16::from_le_bytes(pair)
                } else {
                    u16::from_be_bytes(pair)
                }) as f64
            }
            SampleType::I16 => {
                let pair = [raw[at], raw[at + 1]];
                (if le {
                    i16::from_le_bytes(pair)
                } else {
                    i16::from_be_bytes(pair)
                }) as f64
            }
            SampleType::I32 => {
                let quad: [u8; 4] = raw[at..at + 4].try_into().unwrap();
                (if le {
                    i32::from_le_bytes(quad)
                } else {
                    i32::from_be_bytes(quad)
                }) as f64
            }
            SampleType::F32 => {
                let quad: [u8; 4] = raw[at..at + 4].try_into().unwrap();
                (if le {
                    f32::from_le_bytes(quad)
                } else {
                    f32::from_be_bytes(quad)
                }) as f64
            }
            SampleType::F64 => {
                let oct: [u8; 8] = raw[at..at + 8].try_into().unwrap();
                if le {
                    f64::from_le_bytes(oct)
                } else {
                    f64::from_be_bytes(oct)
                }
            }
        }
    }

    /// Read a window `(col_off, row_off, width, height)` of band 1 as
    /// raw f64 (no masking, no scaling).  The window must lie inside
    /// the image.
    pub fn read_window_raw(
        &mut self,
        col_off: usize,
        row_off: usize,
        win_w: usize,
        win_h: usize,
    ) -> Result<Vec<f64>> {
        if col_off + win_w > self.width || row_off + win_h > self.height {
            return Err(invalid(format!(
                "{:?}: window {col_off},{row_off} {win_w}x{win_h} \
                 leaves the {}x{} image",
                self.path, self.width, self.height
            )));
        }
        let mut out = vec![f64::NAN; win_w * win_h];
        if win_w == 0 || win_h == 0 {
            // The block bounds below are inclusive and spell the last
            // covered row/column as `off + win - 1`, which underflows usize
            // for an empty window -- a debug panic, and in release a
            // `0..=usize::MAX` block loop.  An empty window is a legal
            // request with an empty answer, so answer it here.
            return Ok(out);
        }
        let blocks_across = if self.tiled {
            self.width.div_ceil(self.block_w)
        } else {
            1
        };
        let block_row_lo = row_off / self.block_h;
        let block_row_hi = (row_off + win_h - 1) / self.block_h;
        let block_col_lo = col_off / self.block_w;
        let block_col_hi = (col_off + win_w - 1) / self.block_w;
        for block_row in block_row_lo..=block_row_hi {
            let rows_in_block = if self.tiled {
                self.block_h
            } else {
                (self.height - block_row * self.block_h).min(self.block_h)
            };
            for block_col in block_col_lo..=block_col_hi {
                let index = block_row * blocks_across + block_col;
                if index >= self.offsets.len() {
                    return Err(invalid(format!(
                        "{:?}: block index {index} out of range",
                        self.path
                    )));
                }
                let raw = self.block_bytes(index, rows_in_block)?;
                let base_row = block_row * self.block_h;
                let base_col = block_col * self.block_w;
                let row_lo = row_off.max(base_row);
                let row_hi = (row_off + win_h)
                    .min(base_row + rows_in_block)
                    .min(self.height);
                let col_lo = col_off.max(base_col);
                let col_hi = (col_off + win_w)
                    .min(base_col + self.block_w)
                    .min(self.width);
                for row in row_lo..row_hi {
                    for col in col_lo..col_hi {
                        let value = self.sample_to_f64(
                            &raw,
                            (row - base_row) * self.block_w + (col - base_col),
                        );
                        out[(row - row_off) * win_w + (col - col_off)] = value;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Enable a fixed-size decoded-block cache for overlapping warp windows.
    pub fn set_cache_budget(&mut self, bytes: usize) {
        self.cache.clear();
        self.cache_bytes = 0;
        self.cache_budget = bytes;
    }

    /// The band's sample type.
    pub fn sample_type(&self) -> SampleType {
        self.sample
    }

    /// File byte extents `(offset, length)` of every block (strip or
    /// tile) a window `(col_off, row_off, width, height)` touches, in
    /// block order.  What a ranged reader must hold before
    /// [`Self::read_window_raw`] can read that window from a partial
    /// replica of the file.
    pub fn block_extents(
        &self,
        col_off: usize,
        row_off: usize,
        win_w: usize,
        win_h: usize,
    ) -> Result<Vec<(u64, u64)>> {
        if col_off + win_w > self.width || row_off + win_h > self.height {
            return Err(invalid(format!(
                "{:?}: window {col_off},{row_off} {win_w}x{win_h} \
                 leaves the {}x{} image",
                self.path, self.width, self.height
            )));
        }
        if win_w == 0 || win_h == 0 {
            return Ok(Vec::new());
        }
        let blocks_across = if self.tiled {
            self.width.div_ceil(self.block_w)
        } else {
            1
        };
        let mut out = Vec::new();
        for block_row in row_off / self.block_h..=(row_off + win_h - 1) / self.block_h {
            for block_col in col_off / self.block_w..=(col_off + win_w - 1) / self.block_w {
                let index = block_row * blocks_across + block_col;
                if index >= self.offsets.len() {
                    return Err(invalid(format!(
                        "{:?}: block index {index} out of range",
                        self.path
                    )));
                }
                out.push((self.offsets[index], self.byte_counts[index]));
            }
        }
        Ok(out)
    }

    /// Read a window `(col_off, row_off, width, height)` of an 8-bit
    /// band as its raw bytes, one per pixel.  A categorical raster read
    /// this way costs one byte per pixel instead of the eight
    /// [`Self::read_window_raw`] spends, which is what lets a 100 m
    /// global land-cover window of a large domain fit in memory.  The
    /// window must lie inside the image; a band of any other sample type
    /// is refused by name.
    pub fn read_window_u8(
        &mut self,
        col_off: usize,
        row_off: usize,
        win_w: usize,
        win_h: usize,
    ) -> Result<Vec<u8>> {
        if self.sample != SampleType::U8 {
            return Err(invalid(format!(
                "{:?}: an 8-bit read was asked of a {:?} band",
                self.path, self.sample
            )));
        }
        if col_off + win_w > self.width || row_off + win_h > self.height {
            return Err(invalid(format!(
                "{:?}: window {col_off},{row_off} {win_w}x{win_h} \
                 leaves the {}x{} image",
                self.path, self.width, self.height
            )));
        }
        let mut out = vec![0u8; win_w * win_h];
        if win_w == 0 || win_h == 0 {
            return Ok(out);
        }
        let blocks_across = if self.tiled {
            self.width.div_ceil(self.block_w)
        } else {
            1
        };
        let block_row_lo = row_off / self.block_h;
        let block_row_hi = (row_off + win_h - 1) / self.block_h;
        let block_col_lo = col_off / self.block_w;
        let block_col_hi = (col_off + win_w - 1) / self.block_w;
        for block_row in block_row_lo..=block_row_hi {
            let rows_in_block = if self.tiled {
                self.block_h
            } else {
                (self.height - block_row * self.block_h).min(self.block_h)
            };
            for block_col in block_col_lo..=block_col_hi {
                let index = block_row * blocks_across + block_col;
                if index >= self.offsets.len() {
                    return Err(invalid(format!(
                        "{:?}: block index {index} out of range",
                        self.path
                    )));
                }
                let raw = self.block_bytes(index, rows_in_block)?;
                let base_row = block_row * self.block_h;
                let base_col = block_col * self.block_w;
                let row_lo = row_off.max(base_row);
                let row_hi = (row_off + win_h)
                    .min(base_row + rows_in_block)
                    .min(self.height);
                let col_lo = col_off.max(base_col);
                let col_hi = (col_off + win_w)
                    .min(base_col + self.block_w)
                    .min(self.width);
                if col_lo >= col_hi {
                    continue;
                }
                for row in row_lo..row_hi {
                    let src = (row - base_row) * self.block_w + (col_lo - base_col);
                    let dst = (row - row_off) * win_w + (col_lo - col_off);
                    let len = col_hi - col_lo;
                    out[dst..dst + len].copy_from_slice(&raw[src..src + len]);
                }
            }
        }
        Ok(out)
    }

    /// Read a window as a masked, scaled [`Raster`]
    /// (`nodata_override` wins over the file tag; masking on RAW
    /// values before `scale_factor`, matching the Python readers).
    pub fn read_window(
        &mut self,
        col_off: usize,
        row_off: usize,
        win_w: usize,
        win_h: usize,
        crs_override: Option<Crs>,
        nodata_override: Option<f64>,
        scale_factor: f64,
    ) -> Result<Raster> {
        let mut values = self.read_window_raw(col_off, row_off, win_w, win_h)?;
        let nodata = nodata_override.or(self.nodata);
        for value in values.iter_mut() {
            let masked = match nodata {
                Some(sentinel) => *value == sentinel || !value.is_finite(),
                None => !value.is_finite(),
            };
            if masked {
                *value = f64::NAN;
            } else {
                *value *= scale_factor;
            }
        }
        let crs = match (&self.crs, crs_override) {
            (Some(own), _) => own.clone(),
            (None, Some(given)) => given,
            (None, None) => {
                return Err(invalid(match &self.crs_refusal {
                    Some(text) => format!(
                        "{text} (and no crs_override is declared)"
                    ),
                    None => format!(
                        "raster {:?} has no CRS and declares no crs_override",
                        self.path
                    ),
                }));
            }
        };
        let t = &self.transform;
        let transform = [
            t[0],
            t[1],
            t[2] + t[0] * col_off as f64 + t[1] * row_off as f64,
            t[3],
            t[4],
            t[5] + t[3] * col_off as f64 + t[4] * row_off as f64,
        ];
        Ok(Raster {
            ny: win_h,
            nx: win_w,
            values,
            transform,
            crs,
        })
    }
}

// ---------------------------------------------------------------------------
// GeoKeys
// ---------------------------------------------------------------------------

/// Is `GTRasterTypeGeoKey` (1025) `RasterPixelIsPoint` (2)?
///
/// Absent means `RasterPixelIsArea`, which is the GeoTIFF default and
/// the overwhelmingly common case; only a positive 2 shifts the origin.
/// Read out of the same key directory [`parse_geokeys`] walks, kept
/// separate because the transform is assembled before the CRS is.
fn raster_pixel_is_point(
    tags: &std::collections::BTreeMap<u16, TagEntry>,
    bytes: &ByteReader,
) -> bool {
    let Some(directory) = tags.get(&34735) else {
        return false;
    };
    let shorts: Vec<u16> = directory
        .payload
        .chunks_exact(2)
        .map(|raw| bytes.u16_from(raw))
        .collect();
    if shorts.len() < 4 {
        return false;
    }
    let key_count = shorts[3] as usize;
    for index in 0..key_count {
        let base = 4 + index * 4;
        if base + 3 >= shorts.len() {
            break;
        }
        // key, location, count, value; a short key lives in the
        // directory itself (location 0).
        if shorts[base] == 1025 && shorts[base + 1] == 0 {
            return shorts[base + 3] == 2;
        }
    }
    false
}

fn parse_geokeys(
    path: &Path,
    tags: &std::collections::BTreeMap<u16, TagEntry>,
    bytes: &ByteReader,
) -> Result<Option<Crs>> {
    let Some(directory) = tags.get(&34735) else {
        return Ok(None);
    };
    let shorts: Vec<u16> = directory
        .payload
        .chunks_exact(2)
        .map(|raw| bytes.u16_from(raw))
        .collect();
    if shorts.len() < 4 {
        return Ok(None);
    }
    let doubles: Vec<f64> = tags
        .get(&34736)
        .map(|entry| {
            entry
                .payload
                .chunks_exact(8)
                .map(|raw| bytes.f64_from(raw))
                .collect()
        })
        .unwrap_or_default();

    let key_count = shorts[3] as usize;
    let mut short_keys = std::collections::BTreeMap::new();
    let mut double_keys = std::collections::BTreeMap::new();
    for index in 0..key_count {
        let base = 4 + index * 4;
        if base + 3 >= shorts.len() {
            break;
        }
        let key = shorts[base];
        let location = shorts[base + 1];
        let count = shorts[base + 2] as usize;
        let value = shorts[base + 3];
        match location {
            0 => {
                short_keys.insert(key, value);
            }
            34736 => {
                if count >= 1 && (value as usize) < doubles.len() {
                    double_keys.insert(key, doubles[value as usize]);
                }
            }
            _ => {}
        }
    }

    let model = short_keys.get(&1024).copied().unwrap_or(0);
    match model {
        2 => Ok(Some(Crs::Geographic)),
        1 => {
            let pcs = short_keys.get(&3072).copied().unwrap_or(32767);
            if pcs != 32767 {
                if let Ok(crs)=Crs::parse_override(&format!("EPSG:{pcs}")) {return Ok(Some(crs));}
            }
            if pcs != 32767 {
                return Err(invalid(format!(
                    "GeoTIFF {path:?}: projected CRS EPSG:{pcs} is \
                     outside the substrate's closed CRS inventory"
                )));
            }
            let method = short_keys.get(&3075).copied().unwrap_or(0);
            if method != 11 {
                return Err(invalid(format!(
                    "GeoTIFF {path:?}: user-defined projection method \
                     {method} is outside the substrate's closed CRS \
                     inventory (Albers equal area = 11)"
                )));
            }
            let get = |candidates: &[u16]| -> Option<f64> {
                candidates
                    .iter()
                    .find_map(|key| double_keys.get(key).copied())
            };
            let lat_1 = get(&[3078]).ok_or_else(|| {
                invalid(format!("GeoTIFF {path:?}: Albers keys lack StdParallel1"))
            })?;
            let lat_2 = get(&[3079]).ok_or_else(|| {
                invalid(format!("GeoTIFF {path:?}: Albers keys lack StdParallel2"))
            })?;
            let lat_0 = get(&[3081, 3085, 3089]).ok_or_else(|| {
                invalid(format!(
                    "GeoTIFF {path:?}: Albers keys lack an origin \
                     latitude"
                ))
            })?;
            let lon_0 = get(&[3080, 3084, 3088]).ok_or_else(|| {
                invalid(format!(
                    "GeoTIFF {path:?}: Albers keys lack an origin \
                     longitude"
                ))
            })?;
            let false_easting = get(&[3082, 3086]).unwrap_or(0.0);
            let false_northing = get(&[3083, 3087]).unwrap_or(0.0);
            Ok(Some(Crs::AlbersConusNad83 {
                lat_1,
                lat_2,
                lat_0,
                lon_0,
                false_easting,
                false_northing,
            }))
        }
        0 => Ok(None),
        other => Err(invalid(format!(
            "GeoTIFF {path:?}: GTModelType {other} is outside the \
             substrate's closed CRS inventory"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Ranged reads: what a partial replica of a remote GeoTIFF still lacks
// ---------------------------------------------------------------------------

/// Bytes asked for when the next thing to read is a header or an IFD
/// whose length is not known yet.  A GDAL-written strip file keeps its
/// whole IFD and every tag payload inside the first few kilobytes.
pub const RANGED_HEADER_BYTES: u64 = 4 * 1024;

/// Adjacent extents closer than this are asked for as one range: a gap
/// this small costs less than another request.
pub const RANGED_MERGE_GAP: u64 = 16 * 1024;

fn covered(present: &[(u64, u64)], offset: u64, len: u64) -> bool {
    if len == 0 {
        return true;
    }
    // `present` is sorted and coalesced by `coalesce`.
    present
        .iter()
        .any(|&(start, length)| start <= offset && offset + len <= start + length)
}

/// Sort and merge extents; touching or overlapping extents become one.
pub fn coalesce(mut extents: Vec<(u64, u64)>, gap: u64) -> Vec<(u64, u64)> {
    extents.retain(|&(_, len)| len > 0);
    extents.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(extents.len());
    for (start, len) in extents {
        if let Some(last) = out.last_mut() {
            let end = last.0 + last.1;
            if start <= end + gap {
                last.1 = end.max(start + len) - last.0;
                continue;
            }
        }
        out.push((start, len));
    }
    out
}

/// The byte ranges a partial replica of a GeoTIFF still lacks before a
/// window of band 1 can be read from it.
///
/// `path` is a local file of the remote file's full length in which only
/// the `present` extents hold the remote bytes (the rest is whatever the
/// sparse file reads as).  The answer is, in order of need: the header,
/// the first IFD, every out-of-line tag payload, and then the blocks the
/// window `(col_off, row_off, width, height)` touches; an empty answer
/// means the window can be read.  A caller fetches what is asked, adds
/// it to `present` and asks again: at most four rounds for a classic
/// TIFF, two for a GDAL-written strip file (header, then strips).
pub fn ranged_missing(
    path: &Path,
    file_len: u64,
    present: &[(u64, u64)],
    window: (usize, usize, usize, usize),
) -> Result<Vec<(u64, u64)>> {
    let present = coalesce(present.to_vec(), 0);
    let clamp = |offset: u64, len: u64| -> (u64, u64) {
        let end = (offset + len).min(file_len);
        (offset, end.saturating_sub(offset))
    };
    let ask = |extents: Vec<(u64, u64)>| -> Vec<(u64, u64)> {
        coalesce(
            extents
                .into_iter()
                .map(|(o, l)| clamp(o, l))
                .filter(|&(o, l)| !covered(&present, o, l))
                .collect(),
            RANGED_MERGE_GAP,
        )
    };
    if !covered(&present, 0, 16.min(file_len)) {
        return Ok(ask(vec![(0, RANGED_HEADER_BYTES)]));
    }
    let file = File::open(path).map_err(|err| {
        StaticError::Missing(format!("ranged replica missing: {path:?} ({err})"))
    })?;
    let mut bytes = ByteReader {
        file,
        little_endian: true,
    };
    let header = bytes.read_at(0, 16.min(file_len as usize))?;
    if header.len() < 8 {
        return Err(invalid(format!("{path:?}: {file_len} bytes is not a TIFF")));
    }
    bytes.little_endian = match &header[0..2] {
        b"II" => true,
        b"MM" => false,
        other => {
            return Err(invalid(format!(
                "{path:?} is not a TIFF (byte-order mark {other:?})"
            )));
        }
    };
    let (big, first_ifd) = match bytes.u16_from(&header[2..4]) {
        42 => (false, bytes.u32_from(&header[4..8]) as u64),
        43 if header.len() >= 16 => (true, bytes.u64_from(&header[8..16])),
        other => return Err(invalid(format!("{path:?} is not a TIFF (magic {other})"))),
    };
    let (entry_size, count_len, inline_cap) = if big { (20u64, 8u64, 8u64) } else { (12, 2, 4) };
    if first_ifd >= file_len {
        return Err(invalid(format!(
            "{path:?}: first IFD at {first_ifd} lies past the {file_len}-byte file"
        )));
    }
    if !covered(&present, first_ifd, count_len) {
        return Ok(ask(vec![(first_ifd, RANGED_HEADER_BYTES)]));
    }
    let raw = bytes.read_at(first_ifd, count_len as usize)?;
    let entries = if big {
        bytes.u64_from(&raw)
    } else {
        bytes.u16_from(&raw) as u64
    };
    let table_len = entries
        .checked_mul(entry_size)
        .filter(|len| first_ifd + count_len + len <= file_len)
        .ok_or_else(|| {
            invalid(format!(
                "{path:?}: IFD declares {entries} entries, which the \
                 {file_len}-byte file cannot hold"
            ))
        })?;
    if !covered(&present, first_ifd + count_len, table_len) {
        return Ok(ask(vec![(first_ifd, count_len + table_len + 8)]));
    }
    let table = bytes.read_at(first_ifd + count_len, table_len as usize)?;
    let mut payloads = Vec::new();
    for index in 0..entries as usize {
        let raw = &table[index * entry_size as usize..(index + 1) * entry_size as usize];
        let field_type = bytes.u16_from(&raw[2..4]);
        let count = if big {
            bytes.u64_from(&raw[4..12])
        } else {
            bytes.u32_from(&raw[4..8]) as u64
        };
        let total = count.saturating_mul(type_size(field_type) as u64);
        if total > inline_cap {
            let value_raw = if big { &raw[12..20] } else { &raw[8..12] };
            let offset = if big {
                bytes.u64_from(value_raw)
            } else {
                bytes.u32_from(value_raw) as u64
            };
            if offset.checked_add(total).is_none_or(|end| end > file_len) {
                return Err(invalid(format!(
                    "{path:?}: a tag payload of {total} bytes at {offset} \
                     leaves the {file_len}-byte file"
                )));
            }
            payloads.push((offset, total));
        }
    }
    let lacking = ask(payloads);
    if !lacking.is_empty() {
        return Ok(lacking);
    }
    let reader = TiffReader::open(path)?;
    let (col, row, w, h) = window;
    Ok(ask(reader.block_extents(col, row, w, h)?))
}

/// Read band 1 whole, with masking applied (`nodata_override` wins over
/// the file tag; masking on RAW values before `scale_factor`).
pub fn read_band1(
    path: &Path,
    crs_override: Option<Crs>,
    nodata_override: Option<f64>,
    scale_factor: f64,
) -> Result<Raster> {
    let mut reader = TiffReader::open(path)?;
    let (w, h) = (reader.width, reader.height);
    reader.read_window(0, 0, w, h, crs_override, nodata_override, scale_factor)
}

/// Read band 1 whole, RAW (no masking, no scaling), returning the
/// raster plus the effective nodata (`nodata_override` wins over the
/// file tag) — the mapped-category path reads this way, exactly as
/// the Python reads `dataset.read(1)` next to `dataset.nodata`.
pub fn read_band1_raw(
    path: &Path,
    crs_override: Option<Crs>,
    nodata_override: Option<f64>,
) -> Result<(Raster, Option<f64>)> {
    let mut reader = TiffReader::open(path)?;
    let (w, h) = (reader.width, reader.height);
    let values = reader.read_window_raw(0, 0, w, h)?;
    let nodata = nodata_override.or(reader.nodata);
    let crs = match (&reader.crs, crs_override) {
        (Some(own), _) => own.clone(),
        (None, Some(given)) => given,
        (None, None) => {
            return Err(invalid(match &reader.crs_refusal {
                Some(text) => format!(
                    "{text} (and no crs_override is declared)"
                ),
                None => format!(
                    "raster {path:?} has no CRS and declares no crs_override"
                ),
            }));
        }
    };
    Ok((
        Raster {
            ny: h,
            nx: w,
            values,
            transform: reader.transform,
            crs,
        },
        nodata,
    ))
}

// ---------------------------------------------------------------------------
// The writer
// ---------------------------------------------------------------------------

const WRITE_TILE: usize = 256;

fn cast_sample(value: f64, sample: SampleType, out: &mut Vec<u8>) {
    match sample {
        SampleType::U8 => out.push(value as u8),
        SampleType::U16 => out.extend((value as u16).to_le_bytes()),
        SampleType::I16 => out.extend((value as i16).to_le_bytes()),
        SampleType::I32 => out.extend((value as i32).to_le_bytes()),
        SampleType::F32 => out.extend((value as f32).to_le_bytes()),
        SampleType::F64 => out.extend(value.to_le_bytes()),
    }
}

fn apply_predictor(block: &mut [u8], rows: usize, row_samples: usize, sample: SampleType) {
    let sample_bytes = sample.bytes();
    let row_bytes = row_samples * sample_bytes;
    match sample {
        SampleType::F32 | SampleType::F64 => {
            // Predictor 3: byte planes MSB-first, then byte deltas.
            let mut plane = vec![0u8; row_bytes];
            for row in 0..rows {
                let slice = &mut block[row * row_bytes..(row + 1) * row_bytes];
                for sample_index in 0..row_samples {
                    for byte_index in 0..sample_bytes {
                        plane[byte_index * row_samples + sample_index] =
                            slice[sample_index * sample_bytes + (sample_bytes - 1 - byte_index)];
                    }
                }
                for i in (1..row_bytes).rev() {
                    plane[i] = plane[i].wrapping_sub(plane[i - 1]);
                }
                slice.copy_from_slice(&plane);
            }
        }
        SampleType::U8 => {
            for row in 0..rows {
                let start = row * row_bytes;
                for i in (1..row_samples).rev() {
                    block[start + i] = block[start + i].wrapping_sub(block[start + i - 1]);
                }
            }
        }
        SampleType::U16 | SampleType::I16 => {
            for row in 0..rows {
                let start = row * row_bytes;
                for i in (1..row_samples).rev() {
                    let at = start + i * 2;
                    let prev = u16::from_le_bytes([block[at - 2], block[at - 1]]);
                    let cur = u16::from_le_bytes([block[at], block[at + 1]]).wrapping_sub(prev);
                    block[at..at + 2].copy_from_slice(&cur.to_le_bytes());
                }
            }
        }
        SampleType::I32 => {
            for row in 0..rows {
                let start = row * row_bytes;
                for i in (1..row_samples).rev() {
                    let at = start + i * 4;
                    let prev = u32::from_le_bytes(block[at - 4..at].try_into().unwrap());
                    let cur = u32::from_le_bytes(block[at..at + 4].try_into().unwrap())
                        .wrapping_sub(prev);
                    block[at..at + 4].copy_from_slice(&cur.to_le_bytes());
                }
            }
        }
    }
}

struct TagWrite {
    tag: u16,
    field_type: u16,
    count: u32,
    /// Inline payload (<= 4 bytes) or out-of-line data.
    data: Vec<u8>,
}

/// Write one band, deflate-compressed, tiled, predictor 2 (integers) /
/// 3 (floats).  `nodata` writes the GDAL nodata tag.  NaN values are
/// written as the nodata sentinel when one is given, else as NaN
/// (floats) / 0 (integers).
pub fn write_band1(
    path: &Path,
    raster: &Raster,
    sample: SampleType,
    nodata: Option<f64>,
) -> Result<()> {
    write_band1_from(
        path,
        raster.ny,
        raster.nx,
        raster.values.len(),
        &raster.transform,
        &raster.crs,
        sample,
        nodata,
        |at| raster.values[at],
    )
}

/// [`write_band1`] for an 8-bit band held as bytes: the same file, byte
/// for byte, as writing those values as an f64 [`Raster`] with
/// [`SampleType::U8`], without the eight-byte-per-pixel copy.
pub fn write_band1_u8(
    path: &Path,
    values: &[u8],
    ny: usize,
    nx: usize,
    transform: &[f64; 6],
    crs: &Crs,
    nodata: Option<f64>,
) -> Result<()> {
    write_band1_from(
        path,
        ny,
        nx,
        values.len(),
        transform,
        crs,
        SampleType::U8,
        nodata,
        |at| values[at] as f64,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_band1_from(
    path: &Path,
    ny: usize,
    nx: usize,
    count: usize,
    transform: &[f64; 6],
    crs: &Crs,
    sample: SampleType,
    nodata: Option<f64>,
    value_at: impl Fn(usize) -> f64,
) -> Result<()> {
    if ny == 0 || nx == 0 || count != ny * nx {
        return Err(invalid(format!(
            "cannot write {path:?}: raster is {ny}x{nx} with {count} values"
        )));
    }
    write_band1_tiles(
        path,
        ny,
        nx,
        transform,
        crs,
        sample,
        nodata,
        |col, row, w, h| {
            Ok((0..h)
                .flat_map(|j| (0..w).map(move |i| (j, i)))
                .map(|(j, i)| value_at((row + j) * nx + col + i))
                .collect())
        },
    )
}

/// The `(col0, row0, w, h)` of output tile `(tile_col, tile_row)`.
fn tile_window(tile_col: usize, tile_row: usize, nx: usize, ny: usize) -> (usize, usize, usize, usize) {
    let col0 = tile_col * WRITE_TILE;
    let row0 = tile_row * WRITE_TILE;
    (col0, row0, WRITE_TILE.min(nx - col0), WRITE_TILE.min(ny - row0))
}

/// One output tile's file payload: padded to 256 by 256, nodata applied,
/// predictor, deflate level 6.  A pure function of the tile's values, so
/// tiles encoded on any thread are the same bytes.
fn encode_tile(
    values: Vec<f64>,
    w: usize,
    h: usize,
    sample: SampleType,
    nodata: Option<f64>,
) -> Result<Vec<u8>> {
    if values.len() != w * h {
        return Err(invalid("tile callback returned the wrong sample count"));
    }
    let mut block = Vec::with_capacity(WRITE_TILE * WRITE_TILE * sample.bytes());
    for row in 0..WRITE_TILE {
        for col in 0..WRITE_TILE {
            let mut value = if row < h && col < w {
                values[row * w + col]
            } else {
                0.0
            };
            if value.is_nan() {
                value = match (nodata, sample) {
                    (Some(sentinel), _) => sentinel,
                    (None, SampleType::F32 | SampleType::F64) => f64::NAN,
                    (None, _) => 0.0,
                };
            }
            cast_sample(value, sample, &mut block);
        }
    }
    apply_predictor(&mut block, WRITE_TILE, WRITE_TILE, sample);
    Ok(miniz_oxide::deflate::compress_to_vec_zlib(&block, 6))
}

/// Deterministic tile writer. Only one decoded and compressed tile is resident.
/// The callback supplies the valid part of each 256 by 256 output tile.
#[allow(clippy::too_many_arguments)]
pub fn write_band1_tiles(
    path: &Path,
    ny: usize,
    nx: usize,
    transform: &[f64; 6],
    crs: &Crs,
    sample: SampleType,
    nodata: Option<f64>,
    mut tile_values: impl FnMut(usize, usize, usize, usize) -> Result<Vec<f64>>,
) -> Result<()> {
    let tiles_across = nx.div_ceil(WRITE_TILE);
    write_band1_tile_batches(path, ny, nx, transform, crs, sample, nodata, 1, |first, rows| {
        let mut payloads = Vec::with_capacity(rows * tiles_across);
        for tile_row in first..first + rows {
            for tile_col in 0..tiles_across {
                let (col0, row0, w, h) = tile_window(tile_col, tile_row, nx, ny);
                payloads.push(encode_tile(tile_values(col0, row0, w, h)?, w, h, sample, nodata)?);
            }
        }
        Ok(payloads)
    })
}

/// [`write_band1_tiles`] with output tiles read and encoded on `workers`
/// threads and written in order: the same file, byte for byte.
///
/// The unit of work is a GROUP of [`TILE_GROUP`] x [`TILE_GROUP`] output
/// tiles (1024 x 1024 pixels, the block size of a Copernicus GLO-30 COG),
/// so each source block a group touches is decoded once for the group
/// instead of once per output tile row.  A batch holds enough whole bands
/// of groups that every worker has about [`GROUPS_PER_WORKER`] to take, so
/// a slow stretch of land (or a fast one of ocean) cannot leave the other
/// workers idle.  Each run of groups shares one fresh `init()` state (its
/// own source readers), so no reader is shared between threads.  A writer
/// thread writes one batch while the workers encode the next.
///
/// Origin: the Copernicus GLO-30 mosaic of a 1 km CONUS footprint is
/// 17.15 billion source pixels; read, predicted and deflated on one thread
/// it ran about an hour inside "Prepare root static fields".  Then, with
/// one whole tile row per worker capped at eight workers, a TC phase-1
/// storm corridor (10.9 billion pixels, 2026-10-24) still built on 2-3
/// cores in 228-313 s: a batch waited for its slowest row, every row
/// decoded its source blocks again, and the write was serial.
#[allow(clippy::too_many_arguments)]
pub fn write_band1_tiles_parallel<S>(
    path: &Path,
    ny: usize,
    nx: usize,
    transform: &[f64; 6],
    crs: &Crs,
    sample: SampleType,
    nodata: Option<f64>,
    workers: usize,
    init: impl Fn() -> S + Sync + Send,
    tile_values: impl Fn(&mut S, usize, usize, usize, usize) -> Result<Vec<f64>> + Sync + Send,
) -> Result<()> {
    use rayon::prelude::*;
    let workers = workers.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|error| invalid(format!("tile writer pool: {error}")))?;
    let tiles_across = nx.div_ceil(WRITE_TILE);
    let tiles_down = ny.div_ceil(WRITE_TILE);
    let groups_across = tiles_across.div_ceil(TILE_GROUP).max(1);
    let bands = (workers * GROUPS_PER_WORKER)
        .div_ceil(groups_across)
        .clamp(1, MAX_BATCH_BANDS);
    let batch_rows = (bands * TILE_GROUP).min(tiles_down).max(1);
    write_band1_tile_batches(path, ny, nx, transform, crs, sample, nodata, batch_rows, |first, rows| {
        let groups = rows.div_ceil(TILE_GROUP) * groups_across;
        let encoded: Vec<Result<Vec<(usize, Vec<u8>)>>> = pool.install(|| {
            (0..groups)
                .into_par_iter()
                .map_init(&init, |state, group| {
                    let band_row = (group / groups_across) * TILE_GROUP;
                    let group_col = (group % groups_across) * TILE_GROUP;
                    let mut payloads = Vec::with_capacity(TILE_GROUP * TILE_GROUP);
                    for row in band_row..(band_row + TILE_GROUP).min(rows) {
                        for col in group_col..(group_col + TILE_GROUP).min(tiles_across) {
                            let (col0, row0, w, h) = tile_window(col, first + row, nx, ny);
                            let values = tile_values(state, col0, row0, w, h)?;
                            payloads.push((row * tiles_across + col, encode_tile(values, w, h, sample, nodata)?));
                        }
                    }
                    Ok(payloads)
                })
                .collect()
        });
        let mut payloads = vec![Vec::new(); rows * tiles_across];
        for group in encoded {
            for (at, payload) in group? {
                payloads[at] = payload;
            }
        }
        Ok(payloads)
    })
}

/// Output tiles on a side of one work group of
/// [`write_band1_tiles_parallel`]: 4 x 256 = 1024 pixels, one GLO-30 block.
pub const TILE_GROUP: usize = 4;

/// Groups each worker has to take in one batch of
/// [`write_band1_tiles_parallel`]: enough that the batch's tail is short.
pub const GROUPS_PER_WORKER: usize = 8;

/// At most this many bands of groups (4 tile rows each) in one batch, so a
/// very wide pool keeps a bounded number of encoded tiles resident.
pub const MAX_BATCH_BANDS: usize = 8;

/// The writer both tile writers share.  `produce(first_tile_row, rows)`
/// returns the payloads of those whole tile rows in row-major order.
#[allow(clippy::too_many_arguments)]
fn write_band1_tile_batches(
    path: &Path,
    ny: usize,
    nx: usize,
    transform: &[f64; 6],
    crs: &Crs,
    sample: SampleType,
    nodata: Option<f64>,
    batch_rows: usize,
    mut produce: impl FnMut(usize, usize) -> Result<Vec<Vec<u8>>>,
) -> Result<()> {
    if ny == 0 || nx == 0 {
        return Err(invalid(format!("cannot write {path:?}: empty raster")));
    }
    let sample_bytes = sample.bytes();
    let tiles_across = nx.div_ceil(WRITE_TILE);
    let tiles_down = ny.div_ceil(WRITE_TILE);
    let tile_count = tiles_across * tiles_down;
    // Small rasters retain their exact legacy layout. Large rasters need
    // BigTIFF because classic tile offsets cannot represent a full mosaic.
    let big = ny.saturating_mul(nx).saturating_mul(sample_bytes) > 3 * 1024 * 1024 * 1024;
    let inline_cap = if big { 8 } else { 4 };
    let entry_size = if big { 20 } else { 12 };

    let predictor: u16 = match sample {
        SampleType::F32 | SampleType::F64 => 3,
        _ => 2,
    };
    let sample_format: u16 = match sample {
        SampleType::U8 | SampleType::U16 => 1,
        SampleType::I16 | SampleType::I32 => 2,
        SampleType::F32 | SampleType::F64 => 3,
    };

    // Geo tags.
    let t = transform;
    if t[1] != 0.0 || t[3] != 0.0 || t[0] <= 0.0 || t[4] >= 0.0 {
        return Err(invalid(format!(
            "cannot write {path:?}: transform {t:?} is not north-up \
             rectilinear"
        )));
    }
    let pixel_scale = [t[0], -t[4], 0.0];
    let tiepoint = [0.0, 0.0, 0.0, t[2], t[5], 0.0];
    let mut geo_shorts: Vec<u16> = Vec::new();
    let mut geo_doubles: Vec<f64> = Vec::new();
    match crs {
        Crs::Geographic => {
            geo_shorts.extend([1, 1, 0, 3]);
            geo_shorts.extend([1024, 0, 1, 2]); // geographic
            geo_shorts.extend([1025, 0, 1, 1]); // RasterPixelIsArea
            geo_shorts.extend([2048, 0, 1, 4326]);
        }
        Crs::InterruptedGoodeHomolosine => {
            // The soil source's own convention: no CRS tag in the file;
            // the override travels in the sidecar/receipt.
        }
        Crs::AlbersConusNad83 {
            lat_1,
            lat_2,
            lat_0,
            lon_0,
            false_easting,
            false_northing,
        } => {
            let mut push_double = |key: u16, value: f64| {
                let index = geo_doubles.len() as u16;
                geo_doubles.push(value);
                [key, 34736, 1, index]
            };
            let d1 = push_double(3078, *lat_1);
            let d2 = push_double(3079, *lat_2);
            let d3 = push_double(3081, *lat_0);
            let d4 = push_double(3080, *lon_0);
            let d5 = push_double(3082, *false_easting);
            let d6 = push_double(3083, *false_northing);
            geo_shorts.extend([1, 1, 0, 10]);
            geo_shorts.extend([1024, 0, 1, 1]); // projected
            geo_shorts.extend([1025, 0, 1, 1]);
            geo_shorts.extend([2048, 0, 1, 4269]); // NAD83 geographic
            geo_shorts.extend([3072, 0, 1, 32767]);
            geo_shorts.extend([3075, 0, 1, 11]); // Albers
            geo_shorts.extend(d1);
            geo_shorts.extend(d2);
            geo_shorts.extend(d3);
            geo_shorts.extend(d4);
            geo_shorts.extend(d5);
            geo_shorts.extend(d6);
        }
        Crs::ModelSphere(_) => {
            return Err(invalid(format!(
                "cannot write {path:?}: model-grid CRS rasters are \
                 in-memory planes, never files"
            )));
        }
    }

    // Assemble tags in ascending order (TIFF requirement).
    let le16 =
        |values: &[u16]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let le32 =
        |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let le64f =
        |values: &[f64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let mut tags: Vec<TagWrite> = vec![
        TagWrite {
            tag: 256,
            field_type: 3,
            count: 1,
            data: le16(&[nx as u16]),
        },
        TagWrite {
            tag: 257,
            field_type: 3,
            count: 1,
            data: le16(&[ny as u16]),
        },
        TagWrite {
            tag: 258,
            field_type: 3,
            count: 1,
            data: le16(&[(sample_bytes * 8) as u16]),
        },
        TagWrite {
            tag: 259,
            field_type: 3,
            count: 1,
            data: le16(&[8]),
        },
        TagWrite {
            tag: 262,
            field_type: 3,
            count: 1,
            data: le16(&[1]),
        },
        TagWrite {
            tag: 277,
            field_type: 3,
            count: 1,
            data: le16(&[1]),
        },
        TagWrite {
            tag: 284,
            field_type: 3,
            count: 1,
            data: le16(&[1]),
        },
        TagWrite {
            tag: 317,
            field_type: 3,
            count: 1,
            data: le16(&[predictor]),
        },
        TagWrite {
            tag: 322,
            field_type: 3,
            count: 1,
            data: le16(&[WRITE_TILE as u16]),
        },
        TagWrite {
            tag: 323,
            field_type: 3,
            count: 1,
            data: le16(&[WRITE_TILE as u16]),
        },
        // 324/325 filled below once offsets are known.
        TagWrite {
            tag: 339,
            field_type: 3,
            count: 1,
            data: le16(&[sample_format]),
        },
        TagWrite {
            tag: 33550,
            field_type: 12,
            count: 3,
            data: le64f(&pixel_scale),
        },
        TagWrite {
            tag: 33922,
            field_type: 12,
            count: 6,
            data: le64f(&tiepoint),
        },
    ];
    if nx > u16::MAX as usize || ny > u16::MAX as usize {
        // LONG spellings for large derived windows.
        tags[0] = TagWrite {
            tag: 256,
            field_type: 4,
            count: 1,
            data: le32(&[nx as u32]),
        };
        tags[1] = TagWrite {
            tag: 257,
            field_type: 4,
            count: 1,
            data: le32(&[ny as u32]),
        };
    }
    if !geo_shorts.is_empty() {
        tags.push(TagWrite {
            tag: 34735,
            field_type: 3,
            count: geo_shorts.len() as u32,
            data: le16(&geo_shorts),
        });
        if !geo_doubles.is_empty() {
            tags.push(TagWrite {
                tag: 34736,
                field_type: 12,
                count: geo_doubles.len() as u32,
                data: le64f(&geo_doubles),
            });
        }
    }
    if let Some(sentinel) = nodata {
        let mut text = if sentinel.is_nan() {
            "nan".to_string()
        } else {
            format!("{sentinel}")
        };
        text.push('\0');
        tags.push(TagWrite {
            tag: 42113,
            field_type: 2,
            count: text.len() as u32,
            data: text.into_bytes(),
        });
    }

    // Layout: header(8) + IFD + out-of-line tag data + tile data.
    let mut tag_list = tags;
    tag_list.push(TagWrite {
        tag: 324,
        field_type: if big { 16 } else { 4 },
        count: tile_count as u32,
        data: vec![0; inline_cap * tile_count],
    });
    tag_list.push(TagWrite {
        tag: 325,
        field_type: 4,
        count: tile_count as u32,
        data: vec![0; 4 * tile_count],
    });
    tag_list.sort_by_key(|t| t.tag);

    let ifd_offset = if big { 16u64 } else { 8u64 };
    let entry_count = tag_list.len();
    let count_size = if big { 8 } else { 2 };
    let ifd_size = count_size + entry_count * entry_size + if big { 8 } else { 4 };
    let mut extra_offset = ifd_offset as usize + ifd_size;
    let mut extra: Vec<u8> = Vec::new();
    let mut entries: Vec<u8> = Vec::with_capacity(entry_count * 12);

    // First pass to place out-of-line payloads (tile offsets resolved
    // after data placement, so compute the data start now).
    let mut out_of_line_total = 0usize;
    for tag in &tag_list {
        if tag.data.len() > inline_cap {
            out_of_line_total += tag.data.len() + (tag.data.len() & 1);
        }
    }
    let data_start = extra_offset + out_of_line_total;
    for tag in &tag_list {
        entries.extend(tag.tag.to_le_bytes());
        entries.extend(tag.field_type.to_le_bytes());
        if big {
            entries.extend((tag.count as u64).to_le_bytes());
        } else {
            entries.extend(tag.count.to_le_bytes());
        }
        if tag.data.len() <= inline_cap {
            let mut inline = vec![0u8; inline_cap];
            inline[..tag.data.len()].copy_from_slice(&tag.data);
            entries.extend(inline);
        } else {
            if big {
                entries.extend((extra_offset as u64).to_le_bytes());
            } else {
                entries.extend((extra_offset as u32).to_le_bytes());
            }
            extra.extend(&tag.data);
            if tag.data.len() & 1 == 1 {
                extra.push(0);
            }
            extra_offset += tag.data.len() + (tag.data.len() & 1);
        }
    }

    // Reserve the exact legacy header layout, then stream tile payloads.
    // Rewriting offsets and byte counts after encoding preserves every byte
    // of the existing writer without retaining the compressed file in RAM.
    let mut handle = File::create(path)?;
    handle.write_all(b"II")?;
    if big {
        handle.write_all(&43u16.to_le_bytes())?;
        handle.write_all(&8u16.to_le_bytes())?;
        handle.write_all(&0u16.to_le_bytes())?;
        handle.write_all(&ifd_offset.to_le_bytes())?;
        handle.write_all(&(entry_count as u64).to_le_bytes())?;
    } else {
        handle.write_all(&42u16.to_le_bytes())?;
        handle.write_all(&(ifd_offset as u32).to_le_bytes())?;
        handle.write_all(&(entry_count as u16).to_le_bytes())?;
    }
    handle.write_all(&entries)?;
    if big {
        handle.write_all(&0u64.to_le_bytes())?;
    } else {
        handle.write_all(&0u32.to_le_bytes())?;
    }
    handle.write_all(&extra)?;
    // The producer encodes batch N+1 while this writer thread writes batch
    // N; the payloads, their order and so the file bytes are unchanged.
    let (tile_offsets, tile_counts, mut handle) = std::thread::scope(|scope| -> Result<_> {
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Vec<Vec<u8>>>(1);
        let writer = scope.spawn(move || -> Result<(Vec<u64>, Vec<u32>, File)> {
            // Tile payloads average ~30 KB; buffered into 8 MiB writes a
            // shared overlay disk takes them several times faster.
            let mut handle = std::io::BufWriter::with_capacity(8 << 20, handle);
            let mut tile_offsets = Vec::with_capacity(tile_count);
            let mut tile_counts = Vec::with_capacity(tile_count);
            let mut cursor = data_start as u64;
            for payloads in receiver {
                for payload in payloads {
                    if !big && cursor > u32::MAX as u64 {
                        return Err(invalid("derived GeoTIFF exceeds classic TIFF offsets"));
                    }
                    tile_offsets.push(cursor);
                    tile_counts.push(payload.len() as u32);
                    handle.write_all(&payload)?;
                    if payload.len() & 1 == 1 {
                        handle.write_all(&[0])?;
                    }
                    cursor += (payload.len() + (payload.len() & 1)) as u64;
                }
            }
            let handle = handle.into_inner().map_err(|error| StaticError::from(error.into_error()))?;
            Ok((tile_offsets, tile_counts, handle))
        });
        let mut produced: Result<()> = Ok(());
        let mut tile_row = 0;
        while tile_row < tiles_down {
            let rows = batch_rows.max(1).min(tiles_down - tile_row);
            match produce(tile_row, rows) {
                Ok(payloads) if payloads.len() == rows * tiles_across => {
                    if sender.send(payloads).is_err() {
                        break; // the writer stopped; its error is returned below
                    }
                }
                Ok(_) => {
                    produced = Err(invalid("tile producer returned the wrong tile count"));
                    break;
                }
                Err(error) => {
                    produced = Err(error);
                    break;
                }
            }
            tile_row += rows;
        }
        drop(sender);
        let written = writer
            .join()
            .map_err(|_| invalid("tile writer thread panicked"))??;
        produced?;
        Ok(written)
    })?;
    let mut extra_cursor = (ifd_offset as usize + ifd_size) as u64;
    for (index, tag) in tag_list.iter().enumerate() {
        if tag.tag == 324 || tag.tag == 325 {
            let data = if tag.tag == 324 {
                if big {
                    tile_offsets.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else {
                    le32(&tile_offsets.iter().map(|v| *v as u32).collect::<Vec<_>>())
                }
            } else {
                le32(&tile_counts)
            };
            let at = if tag.data.len() <= inline_cap {
                ifd_offset
                    + count_size as u64
                    + index as u64 * entry_size as u64
                    + if big { 12 } else { 8 }
            } else {
                extra_cursor
            };
            handle.seek(SeekFrom::Start(at))?;
            handle.write_all(&data)?;
        }
        if tag.data.len() > inline_cap {
            extra_cursor += (tag.data.len() + (tag.data.len() & 1)) as u64;
        }
    }
    handle.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod bounded_lzw_regression {
    use super::decode_lzw_bounded;
    #[test]
    fn declared_block_size_bounds_lzw_expansion() {
        let data = vec![42u8; 1024 * 1024];
        let encoded = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
            .encode(&data)
            .unwrap();
        let error = decode_lzw_bounded(&encoded, 65536).unwrap_err();
        assert_eq!(error, "decoded more than the declared 65536 bytes");
    }
    #[test]
    fn bounded_lzw_preserves_valid_block_bytes() {
        let data: Vec<u8> = (0..65536).map(|i| (i % 251) as u8).collect();
        let encoded = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
            .encode(&data)
            .unwrap();
        assert_eq!(decode_lzw_bounded(&encoded, data.len()).unwrap(), data);
    }
}
