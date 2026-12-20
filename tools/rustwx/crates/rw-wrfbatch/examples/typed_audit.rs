//! Typed-liquid audit of a run's snowfall (24 Nov 2026): per hour and cell, the renderer's own totals by type
//! (`ptype_series::member_field`, the single run's and an ensemble member's maps) against the run's precipitation.
//!
//!     cargo run --release -p rw-wrfbatch --example typed_audit -- FRAME_DIR [HOURS]
//!
//! For every hourly frame (`wrfout_d01_*_00_00`, or every frame when they are hourly) it reads the since-start totals of
//! snow liquid, sleet, freezing rain and rain, the 10:1, Kuchera, NBM-ratio and model snowfalls, and the type at the
//! hour's end; differences give each hour's amounts. Cell-hours with at least 0.1 mm of precipitation are put in the
//! zone of their type at the hour's end (snow, sleet, freezing rain, rain, rain-snow mix, none). Per zone it prints the
//! precipitation, the four typed liquids and their residual against it (share of the precipitation), and the snow the
//! snowfall maps add in that hour (mm of snow, summed, and the largest cell).
use rw_wrfbatch::ptype_series::member_field;
use rw_wrfbatch::wrf_process::compute_var;
use std::collections::BTreeMap;
use std::path::PathBuf;
use wrf_core::WrfFile;

fn precip(path: &PathBuf) -> Vec<f64> {
    let f = WrfFile::open(path).unwrap();
    let mut tot: Option<Vec<f64>> = None;
    for name in ["RAINNC", "RAINC", "RAINSH"] {
        if f.has_var(name) {
            let v = compute_var(&f, name, 0, None).unwrap().data;
            tot = Some(match tot { None => v, Some(t) => t.iter().zip(&v).map(|(a, b)| a + b).collect() });
        }
    }
    tot.unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let mut frames: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("wrfout_d01_") && n.len() == 30))
        .collect();
    frames.sort();
    let hourly: Vec<PathBuf> = frames.iter().filter(|p| {
        let n = p.file_name().unwrap().to_str().unwrap();
        n.ends_with("_00_00") || n.ends_with(":00:00")
    }).cloned().collect();
    // AUDIT_EVERY_FRAME=1: every saved interval (the maps' own intervals) instead of whole hours
    let frames: Vec<PathBuf> = if std::env::var("AUDIT_EVERY_FRAME").is_ok() { frames.into_iter().take(limit).collect() }
        else { hourly.into_iter().take(limit).collect() };
    let fields = ["snow_liquid_total", "ice_pellets_total", "freezing_rain_total", "rain_liquid_total",
                  "snow_10to1_total", "snow_kuchera_total", "snow_nbm_total", "snow_model_total"];
    let flags = ["ptype_rain", "ptype_freezing_rain", "ptype_ice_pellets", "ptype_snow"];
    // zone -> [cell-hours, precip, snow, sleet, fzra, rain, 10:1, kuchera, nbm, model, max 10:1, max kuchera, max nbm, max model]
    let mut zones: BTreeMap<&str, [f64; 14]> = BTreeMap::new();
    let mut prev: Option<(Vec<f64>, Vec<Option<Vec<f32>>>)> = None;
    for frame in &frames {
        let p = precip(frame);
        let tot: Vec<Option<Vec<f32>>> = fields.iter().map(|f| member_field(frame, f).ok().map(|m| m.values)).collect();
        let fl: Vec<Vec<f32>> = flags.iter().map(|f| member_field(frame, f).unwrap().values).collect();
        if let Some((pp, pt)) = &prev {
            for i in 0..p.len() {
                let dp = p[i] - pp[i];
                if !(dp >= 0.1) { continue; }
                let (ra, zr, ip, sn) = (fl[0][i] >= 0.5, fl[1][i] >= 0.5, fl[2][i] >= 0.5, fl[3][i] >= 0.5);
                let zone = if zr { "freezing rain" } else if ip { "sleet" } else if ra && sn { "rain-snow mix" }
                    else if ra { "rain" } else if sn { "snow" } else { "none" };
                let d = |k: usize| -> f64 {
                    match (&tot[k], &pt[k]) { (Some(a), Some(b)) => (a[i] - b[i]) as f64, _ => f64::NAN }
                };
                let z = zones.entry(zone).or_insert([0.0; 14]);
                z[0] += 1.0;
                z[1] += dp;
                for k in 0..8 {
                    let v = d(k);
                    if v.is_finite() { z[2 + k] += v; }
                    if k >= 4 && v.is_finite() && v > z[6 + k] { z[6 + k] = v; }
                }
            }
        }
        prev = Some((p, tot));
        eprintln!("read {}", frame.display());
    }
    println!("zone | cell-hours | precip mm | snow+sleet+fzra+rain mm | residual share | snow liq | sleet | fzra | rain | 10:1 mm snow (max) | Kuchera (max) | NBM (max) | model snow (max)");
    for (zone, z) in &zones {
        let typed = z[2] + z[3] + z[4] + z[5];
        println!("{zone} | {:.0} | {:.1} | {:.1} | {:+.3} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} ({:.1}) | {:.1} ({:.1}) | {:.1} ({:.1}) | {:.1} ({:.1})",
                 z[0], z[1], typed, (typed - z[1]) / z[1], z[2], z[3], z[4], z[5], z[6], z[10], z[7], z[11], z[8], z[12], z[9], z[13]);
    }
}
