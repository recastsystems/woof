//! The renderer's 10 m gust plane of one wrfout time as raw little-endian float32 (ny * nx), so another
//! implementation can be compared with it cell for cell (the ensemble member gust, gpuwm.ensemble.gust):
//!
//!     cargo run --release -p rw-wrfbatch --example gust_plane -- WRFOUT OUT.f32 [TIMEIDX]
//!
//! It is `wrf_process::gust_10m_plane` itself, the plane the `10m_wind_gusts` map draws.

use rw_wrfbatch::wrf_process::{compute_var, gust_10m_plane};
use wrf_core::WrfFile;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, out) = (&args[0], &args[1]);
    let t: usize = args.get(2).map(|s| s.parse().expect("TIMEIDX")).unwrap_or(0);
    let file = WrfFile::open(path).expect("open the wrfout");
    let cells = compute_var(&file, "PSFC", t, None).expect("PSFC").data.len();
    let values = gust_10m_plane(&file, t, cells).expect("the gust plane");
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out, bytes).expect("write the plane");
    let finite = values.iter().filter(|v| v.is_finite()).count();
    println!("{path} t={t}: {cells} cells, {finite} finite");
}
