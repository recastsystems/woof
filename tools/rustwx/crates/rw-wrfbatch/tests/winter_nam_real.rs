//! The NAM route's typed totals on a real run's map frames (ignored; run by hand, env-driven).
//!
//! WINTER_NAM_FRAMES  a folder holding the run's map frames from its start (`wrfout_d01_*`, each with the run's own
//!                    categorical type, the precipitation and snow counters and the 2 m temperature)
//! Run: WINTER_NAM_FRAMES=... cargo test --release --test winter_nam_real -- --ignored --nocapture
//!
//! THE BREAKAGE (the NAM route, GFS 24 Nov 2026 00Z +60 h, 36 h, grid 218, 262,792 cells): 84 cells of every typed amount
//! had no value at hour 36, because the frame's precipitation or snow counter had stepped down by float32 rounding in
//! some hour and the step was taken for a counter reset (rustwx_calc::snow::counter_step).
use std::path::PathBuf;

#[test]
#[ignore]
fn a_real_nam_route_run_has_no_hole_in_its_typed_totals() {
    let dir = PathBuf::from(std::env::var("WINTER_NAM_FRAMES").expect("WINTER_NAM_FRAMES is not set"));
    let mut frames: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("wrfout_d01_")))
        .collect();
    frames.sort();
    let last = frames.last().expect("no map frame in WINTER_NAM_FRAMES");
    let mut holes = Vec::new();
    let mut by_type = vec![0.0f64; 0];
    for field in ["rain_liquid_total", "freezing_rain_total", "ice_pellets_total", "snow_liquid_total",
                  "snow_sleet_liquid_total", "snow_10to1_total"] {
        let values = rw_wrfbatch::ptype_series::member_field(last, field).unwrap_or_else(|e| panic!("{field}: {e}")).values;
        let missing = values.iter().filter(|v| !v.is_finite()).count();
        let sum: f64 = values.iter().filter(|v| v.is_finite()).map(|v| f64::from(*v)).sum();
        println!("WINTER_NAM {field}: {missing} of {} cells without a value; {sum:.1} mm summed over the grid; {} frames",
                 values.len(), frames.len());
        if missing > 0 {
            holes.push(format!("{field} {missing}"));
        }
        if by_type.len() < 4 {
            by_type.push(sum);
        }
    }
    println!("WINTER_NAM rain + freezing rain + sleet + snow liquid: {:.1} mm summed over the grid", by_type.iter().sum::<f64>());
    assert!(holes.is_empty(), "typed totals with cells that have no value: {}", holes.join(", "));
}
