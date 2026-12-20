//! Experimental, off by default: a small JPEG of every map, drawn in the same pass as its PNG
//! and written beside it (`<name>.thumb.jpg` next to `<name>.png`), for viewers that show many
//! maps at once (the WOOF map viewer's "hours of this product" sheet).  The PNG is untouched.
//!
//! One switch: `RUSTWX_THUMBS=1` (also `on`, `true`, `yes`).  Unset, nothing here runs and the
//! renderer writes exactly the files and bytes it always did.
//!
//! The thumbnail is the finished picture (header, map, colour bar, footer) scaled to
//! [`THUMB_WIDTH`] pixels wide with its aspect kept, flattened over white, as a baseline JPEG
//! at quality [`THUMB_QUALITY`].  It is written before the PNG, so a reader that sees the PNG
//! (the WOOF worker files a map once its PNG is whole) also finds its thumbnail.  A thumbnail
//! that cannot be written is reported on stderr and never fails the map.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use image::codecs::jpeg::JpegEncoder;
use image::imageops::{self, FilterType};
use image::{ExtendedColorType, ImageEncoder, RgbImage, RgbaImage};

/// The switch.  Experimental.
pub const THUMBS_ENV: &str = "RUSTWX_THUMBS";
/// Width of a thumbnail in pixels (a narrower picture keeps its own width).
pub const THUMB_WIDTH: u32 = 480;
/// JPEG quality, 1-100.
pub const THUMB_QUALITY: u8 = 80;
/// The thumbnail's name is the PNG's with `.png` replaced by this.
pub const THUMB_SUFFIX: &str = ".thumb.jpg";

thread_local! {
    static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether thumbnails are drawn: a [`force`] on this thread first, else `RUSTWX_THUMBS`.
pub fn enabled() -> bool {
    if let Some(forced) = FORCED.with(Cell::get) {
        return forced;
    }
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    *FROM_ENV.get_or_init(|| switch_on(std::env::var(THUMBS_ENV).ok().as_deref()))
}

/// Override the switch on the calling thread (`None` returns to the environment): tests and
/// tools that cannot set the process environment.
pub fn force(on: Option<bool>) {
    FORCED.with(|f| f.set(on));
}

fn switch_on(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// `<dir>/<name>.thumb.jpg` for `<dir>/<name>.png`; `None` for a file that is not a PNG.
pub fn thumb_path(png: &Path) -> Option<PathBuf> {
    let ext = png.extension()?.to_str()?;
    if !ext.eq_ignore_ascii_case("png") {
        return None;
    }
    let stem = png.file_stem()?.to_str()?;
    Some(png.with_file_name(format!("{stem}{THUMB_SUFFIX}")))
}

/// The thumbnail's size for a `width` x `height` picture.
pub fn thumb_size(width: u32, height: u32) -> (u32, u32) {
    if width <= THUMB_WIDTH || width == 0 {
        return (width.max(1), height.max(1));
    }
    let h = ((u64::from(height) * u64::from(THUMB_WIDTH) + u64::from(width) / 2) / u64::from(width)).max(1);
    (THUMB_WIDTH, h as u32)
}

/// One drawn thumbnail: its JPEG bytes and what it cost.
#[derive(Debug, Clone)]
pub struct Thumb {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub scale_ms: f64,
    pub encode_ms: f64,
}

/// Scale and encode `image` (the finished picture, as the PNG holds it).
pub fn draw(image: &RgbaImage) -> Result<Thumb, image::ImageError> {
    let start = Instant::now();
    let (w, h) = thumb_size(image.width(), image.height());
    let small = if (w, h) == image.dimensions() {
        image.clone()
    } else {
        imageops::resize(image, w, h, FilterType::Triangle)
    };
    // JPEG has no alpha: flatten over white (map pictures are opaque; this only matters at
    // transparent edges).
    let rgb = RgbImage::from_fn(w, h, |x, y| {
        let [r, g, b, a] = small.get_pixel(x, y).0;
        let a = u32::from(a);
        let over = |c: u8| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8;
        image::Rgb([over(r), over(g), over(b)])
    });
    let scale_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let mut jpeg = Vec::with_capacity((w * h / 4) as usize);
    JpegEncoder::new_with_quality(&mut jpeg, THUMB_QUALITY).write_image(rgb.as_raw(), w, h, ExtendedColorType::Rgb8)?;
    Ok(Thumb { jpeg, width: w, height: h, scale_ms, encode_ms: start.elapsed().as_secs_f64() * 1e3 })
}

/// With thumbnails on, draw `image`'s thumbnail and write it beside `png` (call it before the
/// PNG is written).  Off, or `png` not a PNG: nothing, no cost.  A failure is said on stderr and
/// the map goes on without its thumbnail.  `RUSTWX_TRACE_RENDER_TIMING` adds one
/// `RUSTWX_THUMB {json}` line per thumbnail: path, bytes and the milliseconds it added.
pub fn write_beside(image: &RgbaImage, png: &Path) {
    if !enabled() {
        return;
    }
    let Some(path) = thumb_path(png) else {
        return;
    };
    let start = Instant::now();
    let thumb = match draw(image) {
        Ok(thumb) => thumb,
        Err(err) => {
            eprintln!("rustwx-render: thumbnail for {} not drawn: {err}", png.display());
            return;
        }
    };
    let write = Instant::now();
    if let Err(err) = std::fs::write(&path, &thumb.jpeg) {
        eprintln!("rustwx-render: thumbnail {} not written: {err}", path.display());
        let _ = std::fs::remove_file(&path);
        return;
    }
    static TRACE: OnceLock<bool> = OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var_os("RUSTWX_TRACE_RENDER_TIMING").is_some()) {
        eprintln!(
            "RUSTWX_THUMB {}",
            serde_json::json!({
                "path": path, "bytes": thumb.jpeg.len(), "width": thumb.width, "height": thumb.height,
                "scale_ms": thumb.scale_ms, "encode_ms": thumb.encode_ms,
                "write_ms": write.elapsed().as_secs_f64() * 1e3, "total_ms": start.elapsed().as_secs_f64() * 1e3,
            })
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| image::Rgba([(x % 256) as u8, (y % 256) as u8, 128, 255]))
    }

    #[test]
    fn the_switch_reads_plain_words_and_is_off_unset() {
        assert!(!switch_on(None));
        assert!(!switch_on(Some("")));
        assert!(!switch_on(Some("0")));
        assert!(!switch_on(Some("off")));
        for on in ["1", "on", "TRUE", "yes", " 1 "] {
            assert!(switch_on(Some(on)), "{on}");
        }
    }

    #[test]
    fn a_thumbnail_sits_beside_its_png_and_only_a_png() {
        assert_eq!(
            thumb_path(Path::new("/out/d01/sbcape/2026-12-08/hex_sbcape_f003.png")),
            Some(PathBuf::from("/out/d01/sbcape/2026-12-08/hex_sbcape_f003.thumb.jpg"))
        );
        assert_eq!(thumb_path(Path::new("a.b.PNG")), Some(PathBuf::from("a.b.thumb.jpg")));
        assert_eq!(thumb_path(Path::new("columns/x.wcol")), None);
        assert_eq!(thumb_path(Path::new("noext")), None);
    }

    #[test]
    fn a_wide_map_scales_to_480_with_its_aspect_and_a_narrow_one_keeps_its_size() {
        assert_eq!(thumb_size(1400, 1000), (480, 343));
        assert_eq!(thumb_size(3616, 994), (480, 132));
        assert_eq!(thumb_size(320, 240), (320, 240));
        assert_eq!(thumb_size(100_000, 1), (480, 1));
    }

    #[test]
    fn the_thumbnail_is_a_jpeg_of_the_picture_at_its_size() {
        let thumb = draw(&picture(1400, 1000)).unwrap();
        assert!(thumb.jpeg.starts_with(&[0xFF, 0xD8, 0xFF]));
        let back = image::load_from_memory_with_format(&thumb.jpeg, image::ImageFormat::Jpeg).unwrap();
        assert_eq!((back.width(), back.height()), (480, 343));
    }

    #[test]
    fn off_writes_nothing_and_on_writes_the_thumbnail() {
        let dir = std::env::temp_dir().join(format!("rustwx-thumb-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("map_f001.png");
        force(Some(false));
        write_beside(&picture(900, 600), &png);
        assert!(!dir.join("map_f001.thumb.jpg").exists());
        force(Some(true));
        write_beside(&picture(900, 600), &png);
        let bytes = std::fs::read(dir.join("map_f001.thumb.jpg")).unwrap();
        assert!(bytes.starts_with(&[0xFF, 0xD8, 0xFF]));
        force(None);
        let _ = std::fs::remove_dir_all(dir);
    }
}
