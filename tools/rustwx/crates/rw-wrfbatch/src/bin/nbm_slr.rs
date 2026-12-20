//! `rw_nbm_slr`: every NBM snow-to-liquid ratio plane a run will need,
//! fetched and put on its grid at once (`rw_wrfbatch::nbm_slr::prepare`).
//!
//! ```text
//! rw_nbm_slr --frame WRFOUT --hours H        (H: the run's length from its start)
//! ```
//!
//! Writes into `GPUWM_NBM_SNOW_RATIO_DIR`, else `nbm-slr/` beside the frame:
//! the run's choice (`choice-<grid>.json`), one `snowlr_*.f32` plane per NBM
//! step with its receipt, and `snowlr_index.json` (each step's period).  The
//! NBM-ratio snowfall map, the ensemble fields and the point columns read
//! them.  Prints the index as JSON; exit 0.  A run NBM does not serve (outside
//! CONUS and Alaska, before January 2023, past f264) prints one line,
//! `rw_nbm_slr: refused: <cause>`, and exits 3; a usage error exits 2; a
//! failed transfer exits 1.
use std::path::PathBuf;
use std::process::ExitCode;

pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str =
    concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

/// The contract marker `gpuwm.bridges.BRIDGE_ABI_MARKERS["rw_nbm_slr"]`
/// names: the command line and the outputs callers rely on.
pub static ABI_MARKER: &str = "gpuwm-rw-nbm-slr.v1 --frame --hours snowlr_index.json GPUWM_NBM_SNOW_RATIO_DIR";

const USAGE: &str = "usage: rw_nbm_slr --frame WRFOUT --hours H | --abi";

fn main() -> ExitCode {
    std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    std::hint::black_box(ABI_MARKER);
    let mut frame: Option<PathBuf> = None;
    let mut hours: Option<f64> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--frame" => frame = args.next().map(PathBuf::from),
            "--hours" => hours = args.next().and_then(|v| v.parse().ok()),
            "--abi" => {
                println!("{ABI_MARKER}");
                return ExitCode::SUCCESS;
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("rw_nbm_slr: unknown argument {other}; {USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    let (Some(frame), Some(hours)) = (frame, hours.filter(|h| h.is_finite() && *h > 0.0)) else {
        eprintln!("rw_nbm_slr: {USAGE}");
        return ExitCode::from(2);
    };
    let start = match wrf_core::WrfFile::open(&frame)
        .map_err(|e| e.to_string())
        .and_then(|f| f.global_attr_str("SIMULATION_START_DATE").map_err(|e| e.to_string()))
        .and_then(|s| {
            chrono::NaiveDateTime::parse_from_str(s.trim(), "%Y-%m-%d_%H:%M:%S").map_err(|e| e.to_string())
        }) {
        Ok(t) => t.and_utc().timestamp(),
        Err(e) => {
            eprintln!("rw_nbm_slr: {}: no run start time: {e}", frame.display());
            return ExitCode::from(2);
        }
    };
    match rw_wrfbatch::nbm_slr::prepare(&frame, start + (hours * 3600.0).round() as i64) {
        Ok(index) => {
            println!("{}", serde_json::to_string_pretty(&index).unwrap_or_default());
            ExitCode::SUCCESS
        }
        Err(e) if e.contains("rw_fetch failed") || e.contains("the shared fetch tool") => {
            eprintln!("rw_nbm_slr: {e}");
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("rw_nbm_slr: refused: {e}");
            ExitCode::from(3)
        }
    }
}
