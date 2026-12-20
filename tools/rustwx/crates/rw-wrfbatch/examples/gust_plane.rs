//! The renderer's 10 m gust plane of one wrfout time as raw little-endian float32 (ny * nx), so another
//! implementation can be compared with it cell for cell (the ensemble member gust, gpuwm.ensemble.gust):
//!
//!     cargo run --release -p rw-wrfbatch --example gust_plane -- WRFOUT OUT.f32 [TIMEIDX]
//!
//! The same calls as `wrf_process::push_gust_10m`: compute_var height_agl, wspd, PBLH and wspd10, then
//! `rustwx_calc::surface::gust_10m`.

use rw_wrfbatch::wrf_process::compute_var;
use wrf_core::WrfFile;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, out) = (&args[0], &args[1]);
    let t: usize = args.get(2).map(|s| s.parse().expect("TIMEIDX")).unwrap_or(0);
    let file = WrfFile::open(path).expect("open the wrfout");
    let get = |name: &str| compute_var(&file, name, t, None).unwrap_or_else(|e| panic!("{name}: {e}"));
    let (hagl, wspd, pblh, w10) = (get("height_agl"), get("wspd"), get("PBLH"), get("wspd10"));
    let cells = pblh.data.len();
    let values = rustwx_calc::surface::gust_10m(&hagl.data, &wspd.data, &pblh.data, &w10.data, hagl.shape[0], cells);
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out, bytes).expect("write the plane");
    let finite = values.iter().filter(|v| v.is_finite()).count();
    println!("{path} t={t}: {cells} cells, {finite} finite, levels {}", hagl.shape[0]);
}
