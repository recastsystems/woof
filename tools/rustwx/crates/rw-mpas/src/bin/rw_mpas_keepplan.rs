//! A hex store's start-up, once per store, in Rust: the view plan, the drawing, the cell files and the store's maps.

use std::path::PathBuf;
use std::process::ExitCode;

use rw_mpas::keep::{maps::StoreMaps, plan, KeepError};

const USAGE: &str = "\
usage: rw_mpas_keepplan --mesh MESH --out STORE/maps [--init INIT] [--limited-area auto|yes|no]
                        [--plan VIEWS.json] [--cells-out DIR] [--keep-boundary-zone] [--no-maps]
                        [--threads N]
       rw_mpas_keepplan --help | --abi

Writes into --out:
  views.json    the store's view plan (hexcore.store_record.plan_views, value for value), or --plan's
                bytes as given when the plan was made elsewhere
  drawing.json  the place's units and the globe's central meridian (store_record._drawing)
  maps.json     the maps' record: the mesh (path, sha256, size, mtime), the plan's sha256, each view
  <view>.cells.u32 / .linear.bin / .xlat.f32 / .xlong.f32, cells.latlon.f64   (rw_mpas::keep::maps)
and into --cells-out (default --out):
  mesh-cells.bin  the cell centres and spacings (store_record.write_mesh_cells, byte for byte)
  cells.wcc       the cell-centre file the globe draws cells from (hexcore.mesh_centres, byte for byte)
stdout: KEEP_TIMING stage=<name> wall_s= cpu_s= rss_gb= lines, then PLANNED and FINISHED.
Exit 2 names a refusal a caller acts on (stale-maps); 1 any other.";

const ABI: &str = "gpuwm-rw-mpas-keepplan-v1\tKEEP_TIMING\tPLANNED\tFINISHED\t--plan FILE\t--cells-out DIR";

pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str =
    concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

struct Args {
    mesh: PathBuf,
    out: PathBuf,
    init: Option<PathBuf>,
    limited_area: Option<bool>,
    plan: Option<PathBuf>,
    cells_out: Option<PathBuf>,
    keep_boundary_zone: bool,
    maps: bool,
    threads: usize,
}

fn parse() -> Result<Args, String> {
    let mut mesh = None;
    let mut out = None;
    let mut args = Args {
        mesh: PathBuf::new(),
        out: PathBuf::new(),
        init: None,
        limited_area: None,
        plan: None,
        cells_out: None,
        keep_boundary_zone: false,
        maps: true,
        threads: 0,
    };
    let mut raw = std::env::args().skip(1);
    while let Some(flag) = raw.next() {
        let mut value = || raw.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--mesh" => mesh = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--init" => args.init = Some(PathBuf::from(value()?)),
            "--plan" => args.plan = Some(PathBuf::from(value()?)),
            "--cells-out" => args.cells_out = Some(PathBuf::from(value()?)),
            "--keep-boundary-zone" => args.keep_boundary_zone = true,
            "--no-maps" => args.maps = false,
            "--limited-area" => {
                args.limited_area = match value()?.as_str() {
                    "auto" => None,
                    "yes" => Some(true),
                    "no" => Some(false),
                    other => return Err(format!("--limited-area {other:?} is not auto, yes or no")),
                }
            }
            "--threads" => {
                args.threads = value()?.parse().map_err(|_| "--threads takes a whole number".to_string())?
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    args.mesh = mesh.ok_or("--mesh is required")?;
    args.out = out.ok_or("--out is required")?;
    Ok(args)
}

fn timing(stage: &str, wall_s: f64) {
    let (cpu_s, rss_gb) = usage();
    println!("KEEP_TIMING stage={stage} wall_s={wall_s:.3} cpu_s={cpu_s:.2} rss_gb={rss_gb:.3}");
}

#[cfg(unix)]
fn usage() -> (f64, f64) {
    let cpu = std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let fields: Vec<String> = s.rsplit_once(')')?.1.split_whitespace().map(str::to_string).collect();
            Some((fields.get(11)?.parse::<f64>().ok()? + fields.get(12)?.parse::<f64>().ok()?) / 100.0)
        })
        .unwrap_or(-1.0);
    let rss = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:"))?.split_whitespace().nth(1)?.parse::<f64>().ok())
        .map(|kb| kb / 1024.0 / 1024.0)
        .unwrap_or(-1.0);
    (cpu, rss)
}

#[cfg(not(unix))]
fn usage() -> (f64, f64) {
    (-1.0, -1.0)
}

fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<(), KeepError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id()
    ));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn run() -> Result<(), KeepError> {
    let args = parse().map_err(KeepError::Refusal)?;
    let started = std::time::Instant::now();
    let pool = rw_mpas::keep::pool_of(args.threads)?;
    pool.install(|| -> Result<(), KeepError> {
        let t = std::time::Instant::now();
        let mesh = plan::MeshArrays::read(&args.mesh)?;
        timing("mesh-arrays", t.elapsed().as_secs_f64());
        std::fs::create_dir_all(&args.out)?;
        let cells_out = args.cells_out.clone().unwrap_or_else(|| args.out.clone());

        // The plan: planned here, or the bytes a caller gives.
        let t = std::time::Instant::now();
        let plan_bytes = match &args.plan {
            Some(path) => std::fs::read(path)?,
            None => {
                let limited = args.limited_area.unwrap_or_else(|| mesh.limited_area());
                let planned = plan::plan_views(&mesh, limited)?;
                serde_json::to_vec_pretty(&planned)?
            }
        };
        timing("plan", t.elapsed().as_secs_f64());

        // The drawing, the two cell files and the maps need only the mesh and the plan: side by side.
        let t = std::time::Instant::now();
        let drawing_part = || -> Result<f64, KeepError> {
            let t = std::time::Instant::now();
            let drawing = plan::drawing(&mesh, &args.mesh);
            write_atomic(&args.out.join("drawing.json"), &serde_json::to_vec_pretty(&drawing)?)?;
            Ok(t.elapsed().as_secs_f64())
        };
        let cells_part = || -> Result<(f64, String), KeepError> {
            let t = std::time::Instant::now();
            write_atomic(&cells_out.join("mesh-cells.bin"), &mesh.mesh_cells_bytes())?;
            let line = match rw_mpas::keep::cells::centres_file(&args.mesh, &mesh) {
                Ok((bytes, summary)) => {
                    write_atomic(&cells_out.join("cells.wcc"), &bytes)?;
                    format!("CELLS\tcells.wcc\t{}", serde_json::to_string(&summary)?)
                }
                Err(e) => format!("CELLS\tcells.wcc not written: {e}"),
            };
            Ok((t.elapsed().as_secs_f64(), line))
        };
        let maps_part = || -> Result<(f64, Vec<String>), KeepError> {
            let t = std::time::Instant::now();
            let mut lines = Vec::new();
            if args.maps {
                let (maps, _) =
                    StoreMaps::build(&args.out, &args.mesh, &plan_bytes, args.keep_boundary_zone, args.threads)?;
                for view in maps.views() {
                    lines.push(format!("PLANNED\t{}\t{}x{}\t{}", view.name, view.ny, view.nx, view.frame_meta.window));
                }
            } else {
                write_atomic(&args.out.join(rw_mpas::keep::maps::VIEWS_FILE), &plan_bytes)?;
            }
            Ok((t.elapsed().as_secs_f64(), lines))
        };
        let ((drawing_s, cells), maps) = rayon::join(|| rayon::join(drawing_part, cells_part), maps_part);
        let (cells_s, cells_line) = cells?;
        let (maps_s, planned) = maps?;
        timing("drawing", drawing_s?);
        println!("{cells_line}");
        timing("cells", cells_s);
        timing("maps", maps_s);
        timing("after-plan", t.elapsed().as_secs_f64());
        for line in planned {
            println!("{line}");
        }
        Ok(())
    })?;
    timing("keepplan-total", started.elapsed().as_secs_f64());
    println!("FINISHED\telapsed_s={:.3}", started.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> ExitCode {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.iter().any(|a| a == "--help" || a == "-h") || argv.is_empty() {
        println!("{USAGE}");
        return if argv.is_empty() { ExitCode::FAILURE } else { ExitCode::SUCCESS };
    }
    if argv.iter().any(|a| a == "--abi") {
        println!("{ABI}");
        return ExitCode::SUCCESS;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rw_mpas_keepplan: {}: {e}", e.reason());
            ExitCode::from(e.exit_code())
        }
    }
}
