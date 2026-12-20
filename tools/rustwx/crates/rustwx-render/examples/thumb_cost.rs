//! What the experimental thumbnails (src/thumb.rs, RUSTWX_THUMBS) add per map: for each PNG given, the same
//! scale + JPEG encode + write the render pass runs on its finished picture, timed, and the bytes.  The picture is
//! decoded from the PNG first (not timed): the render pass has it in memory already.
//!
//!   cargo run --release -p rustwx-render --example thumb_cost -- OUT_DIR MAP.png...
//! prints one TSV line per map: path, width, height, thumb bytes, scale ms, encode ms, write ms, total ms.
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().expect("OUT_DIR MAP.png..."));
    std::fs::create_dir_all(&out).expect("out dir");
    println!("path\twidth\theight\tthumb_bytes\tscale_ms\tencode_ms\twrite_ms\ttotal_ms");
    for (i, png) in args.enumerate() {
        let picture = image::open(&png).expect("png").to_rgba8();
        let start = Instant::now();
        let thumb = rustwx_render::thumb::draw(&picture).expect("thumb");
        let write = Instant::now();
        std::fs::write(out.join(format!("{i:04}.thumb.jpg")), &thumb.jpeg).expect("write");
        let write_ms = write.elapsed().as_secs_f64() * 1e3;
        println!(
            "{}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}",
            Path::new(&png).display(), picture.width(), picture.height(), thumb.jpeg.len(),
            thumb.scale_ms, thumb.encode_ms, write_ms, start.elapsed().as_secs_f64() * 1e3
        );
    }
}
