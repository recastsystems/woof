//! `rw_mpas_static albedo-place`: give a start the wanted form of its two
//! MODIS albedo fields and its drag statistics, in a small file read after it.
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use rw_mpas::static_builder::albedo_place::{make_table, place_albedo, AlbedoPlaceConfig};
use rw_mpas::static_builder::StaticGeogPaths;

const USAGE: &str = "usage: rw_mpas_static albedo-place --start STATIC_OR_INIT.nc --out SIDE.nc \
[--places centred|native] [--table FILE] [--geog DIR] [--keep-drag] [--supersample N] [--receipt JSON] [--clobber]\n\
       rw_mpas_static albedo-place --start STATIC.nc --make-table FILE [--geog DIR]\n\
  Makes albedo12m, snoalb and (in an init) sfc_albbck as a static built with the wanted places has them, from the\n\
  mesh and land mask the start carries. A cell is changed only where it holds the other form's value. No file is\n\
  written when the start already holds the wanted form. --table takes both forms from a packed file of the mesh, so\n\
  no geography is read; --make-table writes that file. The ten drag statistics (var2d to ol4) follow where the root\n\
  holds the 30-second terrain and land use, unless --keep-drag.";

pub fn main_with(argv: Vec<OsString>) -> ExitCode {
    let Ok(argv) = crate::utf8_arguments("rw_mpas_static albedo-place", argv) else { return ExitCode::from(2) };
    match run(&argv) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, text)) => { eprintln!("{text}"); ExitCode::from(code) }
    }
}

fn run(argv: &[String]) -> Result<(), (u8, String)> {
    let usage = |text: String| (2u8, format!("{text}\n{USAGE}"));
    let failed = |text: String| (1u8, text);
    if argv.iter().any(|a| a == "-h" || a == "--help") { println!("{USAGE}"); return Ok(()); }
    let value = |flag: &str| argv.iter().position(|a| a == flag).and_then(|i| argv.get(i + 1)).cloned();
    let start = value("--start").ok_or_else(|| usage("--start is required".into()))?;
    let packed = value("--make-table");
    let out = packed.clone().or_else(|| value("--out")).ok_or_else(|| usage("--out is required".into()))?;
    let centred = match value("--places").as_deref() {
        None | Some("centred") => true,
        Some("native") => false,
        Some(other) => return Err(usage(format!("--places {other}: centred or native"))),
    };
    let supersample = match value("--supersample") {
        Some(raw) => rw_mpas::static_namelist::sampling_factor(&raw).map_err(|e| usage(format!("--supersample: {e}")))?,
        None => 3, // native config_supersample_factor
    };
    let table = value("--table").map(PathBuf::from);
    let root = value("--geog").map(PathBuf::from).or_else(rw_mpas::staticfile::geog::default_geog_root);
    let drag = root.as_ref().map(|root| (root.join("topo_gmted2010_30s"), root.join("landuse_30s")))
        .filter(|(topo, landuse)| !argv.iter().any(|a| a == "--keep-drag") && topo.join("index").is_file() && landuse.join("index").is_file());
    let geography = root.map(|root| StaticGeogPaths::under(&root)).map(|paths| (paths.albedo, paths.snow_albedo))
        .filter(|(albedo, snow)| table.is_none() || (albedo.join("index").is_file() && snow.join("index").is_file()));
    if table.is_none() && geography.is_none() {
        return Err(usage("no geography root: pass --geog DIR or --table FILE, or run `woof fetch-geog`".into()));
    }
    let cfg = AlbedoPlaceConfig {
        start: PathBuf::from(start), out: PathBuf::from(&out), table, geography, drag,
        supersample, centred, host_memory_limit_bytes: None, tile_workers: None,
        clobber: argv.iter().any(|a| a == "--clobber"),
    };
    if packed.is_some() {
        let header = make_table(&cfg, &|line| println!("{line}")).map_err(|e| failed(e.to_string()))?;
        println!("TABLE\t{out}\t{}\t{}\t{}", header.n_cells, header.land_cells, header.grid_sha256.unwrap_or_default());
        return Ok(());
    }
    let receipt = place_albedo(&cfg, &|line| println!("{line}")).map_err(|e| failed(e.to_string()))?;
    let json = serde_json::to_string_pretty(&receipt).map_err(|e| failed(e.to_string()))?;
    if let Some(path) = value("--receipt") {
        std::fs::write(&path, &json).map_err(|e| failed(format!("cannot write {path}: {e}")))?;
    }
    match &receipt.sha256 {
        Some(sha) => println!("WROTE\t{out}\t{sha}"),
        None => println!("KEPT\tthe start holds the {} form", receipt.wanted),
    }
    println!("FINISHED\t{:.2}", receipt.elapsed_seconds);
    Ok(())
}
