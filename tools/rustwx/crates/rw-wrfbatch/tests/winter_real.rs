//! The winter amounts on a real ensemble's members (ignored; run by hand, env-driven): each member's single-run map
//! against the ensemble collector's member values, and every drawn map's cells against their own class.
//!
//! WINTER_REAL_AGG   the ensemble's aggregate file at the valid time (gpuwm-resident-ensemble-products.v1)
//! WINTER_REAL_M0/1  each member's history frame at that time (its folder holds its history from the start)
//! WINTER_REAL_OUT   where the maps and the report go
//! Run: cargo test --release --test winter_real -- --ignored --nocapture
use rusty_weather::render_all::StoreFieldSource;
use rustwx_core::{CanonicalField, FieldSelector};
use rw_wrfbatch::wrf_process::{WrfProcessMessage, WrfProcessOptions, spawn_process_paths};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set")))
}

/// (single-run slug, its canonical field, the ensemble field, recipe the ensemble's map takes)
const PAIRS: &[(&str, CanonicalField, &str)] = &[
    ("snow_10to1_window", CanonicalField::Snowfall10to1, "snow_10to1_total"),
    ("snow_kuchera_window", CanonicalField::SnowfallKuchera, "snow_kuchera_total"),
    ("snow_nbm_window", CanonicalField::SnowfallNbmRatio, "snow_nbm_total"),
    ("snowfall_window", CanonicalField::ModelSnowfall, "snow_model_total"),
    ("snow_liquid_accumulation", CanonicalField::SnowLiquidAccumulation, "snow_liquid_total"),
    ("ice_pellets_accumulation", CanonicalField::IcePelletsAccumulation, "ice_pellets_total"),
    ("freezing_rain_accumulation", CanonicalField::FreezingRainAccumulation, "freezing_rain_total"),
    ("rain_accumulation", CanonicalField::RainAccumulation, "rain_liquid_total"),
];

fn import(frame: &Path, store: &Path) -> (String, String, u16) {
    let task = spawn_process_paths(vec![frame.to_path_buf()], store.to_path_buf(), WrfProcessOptions::default());
    loop {
        match task.rx.recv().unwrap() {
            WrfProcessMessage::Progress(_) => {}
            WrfProcessMessage::Done(r) => {
                let r = r.unwrap();
                let hour = std::fs::read_dir(store.join(&r.model).join(&r.run)).unwrap()
                    .filter_map(|e| e.ok()?.file_name().to_str()?.strip_prefix('f')?.strip_suffix(".rws")?.parse::<u16>().ok())
                    .max().unwrap();
                return (r.model, r.run, hour);
            }
        }
    }
}

fn swatches(p: &rustwx_products::direct::AmountPresentation) -> (Vec<f64>, Vec<[u8; 3]>) {
    let cmap = rustwx_render::build_colormap(&p.scale, rustwx_render::ColormapBuildOptions {
        render_density: rustwx_render::RenderDensity::default(), legend: p.legend });
    let levels = p.scale.resolved_discrete().levels;
    let colours = levels.windows(2).map(|w| { let c = cmap.map((w[0] + w[1]) / 2.0); [c.r, c.g, c.b] }).collect();
    (levels, colours)
}

fn class_of(levels: &[f64], value: f64) -> Option<usize> {
    if !value.is_finite() || value < levels[0] { return None; }
    Some(levels.partition_point(|l| *l <= value).saturating_sub(1).min(levels.len() - 2))
}

/// Per class of the true values: (cells, cells painted in their own class, cells painted one class off).
fn class_table(png: &Path, geo: &rustwx_render::PanelGeoReference, lat: &[f32], lon: &[f32], inches: &[f32],
               levels: &[f64], colours: &[[u8; 3]]) -> BTreeMap<usize, (usize, usize, usize)> {
    let img = image::open(png).unwrap().to_rgba8();
    let mut table: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
    for i in 0..inches.len() {
        let Some(class) = class_of(levels, inches[i] as f64) else { continue };
        let Some((x, y)) = geo.lonlat_to_pixel(lat[i] as f64, lon[i] as f64) else { continue };
        if x < 0.0 || y < 0.0 || x >= img.width() as f64 || y >= img.height() as f64 { continue; }
        let p = img.get_pixel(x as u32, y as u32).0;
        let distance = |c: &[u8; 3]| -> i64 { (0..3).map(|k| (c[k] as i64 - p[k] as i64).pow(2)).sum() };
        let painted = (0..colours.len()).min_by_key(|k| distance(&colours[*k])).unwrap();
        let entry = table.entry(class).or_default();
        entry.0 += 1;
        if painted == class { entry.1 += 1 } else if painted.abs_diff(class) == 1 { entry.2 += 1 }
    }
    table
}

fn say_table(report: &mut String, name: &str, levels: &[f64], table: &BTreeMap<usize, (usize, usize, usize)>) {
    report.push_str(&format!("{name}\n"));
    for (class, (n, right, near)) in table {
        report.push_str(&format!("  {:>6}-{:<6} in  cells {:>6}  own class {:>5.1}%  one class off {:>5.1}%\n",
            levels[*class], levels[*class + 1], n, 100.0 * *right as f64 / *n as f64, 100.0 * *near as f64 / *n as f64));
    }
}

fn read_plane(file: &netcrust::File, name: &str) -> Option<Vec<f32>> {
    file.variable(name)?;
    Some(file.read_array_f64(name).ok()?.values().iter().map(|v| *v as f32).collect())
}

#[test]
#[ignore]
fn real_members_against_the_ensemble_and_every_cell_against_its_class() {
    let aggregate = env("WINTER_REAL_AGG");
    let out = env("WINTER_REAL_OUT");
    std::fs::create_dir_all(&out).unwrap();
    let agg = netcrust::open(&aggregate).unwrap();
    let mut report = String::new();
    let mut members: Vec<BTreeMap<&str, Vec<f32>>> = Vec::new();
    let mut grid: Option<(Vec<f32>, Vec<f32>)> = None;
    let slugs: Vec<&str> = PAIRS.iter().map(|p| p.0).collect();
    for (m, key) in ["WINTER_REAL_M0", "WINTER_REAL_M1"].iter().enumerate() {
        let frame = env(key);
        let store = out.join(format!("store-m{m}"));
        let (model, run, hour) = import(&frame, &store);
        let source = StoreFieldSource::open(&store, &model, &run, hour).unwrap();
        let mut planes = BTreeMap::new();
        for (slug, field, _) in PAIRS {
            if let Ok(f) = source.fetch(&FieldSelector::surface(*field)) {
                if grid.is_none() { grid = Some((f.grid.lat_deg.to_vec(), f.grid.lon_deg.to_vec())); }
                planes.insert(*slug, f.values);
            } else {
                report.push_str(&format!("member {m}: {slug} not stored\n"));
            }
        }
        members.push(planes);
        // The member's single-run maps, as a run draws them.
        let png = out.join(format!("single-m{m}"));
        let status = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
            .args(["--store-root", &out.join(format!("render-store-m{m}")).display().to_string(),
                   "--out-dir", &png.display().to_string(), "--products", &slugs.join(","), &frame.display().to_string()])
            .status().unwrap();
        assert!(status.success(), "member {m} single-run render");
    }
    let (lat, lon) = grid.expect("a stored plane");
    // 1. Each member's single-run map against the ensemble collector's member values (two members: min and max).
    report.push_str("\nSingle-run map of each member against the ensemble's member values (min and max of the two):\n");
    for (slug, _, field) in PAIRS {
        let (Some(a), Some(b)) = (members[0].get(slug), members[1].get(slug)) else { continue };
        let (Some(lo), Some(hi)) = (read_plane(&agg, &format!("{field}_min")), read_plane(&agg, &format!("{field}_max"))) else {
            report.push_str(&format!("  {field}: not in the aggregate\n"));
            continue;
        };
        let mut worst = 0.0f32;
        let mut exact = 0usize;
        let mut within = 0usize;
        let mut cells = 0usize;
        for i in 0..a.len() {
            let (s_lo, s_hi) = (a[i].min(b[i]), a[i].max(b[i]));
            if !(s_lo.is_finite() && lo[i].is_finite()) { continue; }
            cells += 1;
            let d = (s_lo - lo[i]).abs().max((s_hi - hi[i]).abs());
            worst = worst.max(d);
            if d == 0.0 { exact += 1; }
            if d <= 0.01 { within += 1; }
        }
        report.push_str(&format!("  {slug} vs {field}: {cells} cells, identical {:.2}%, within 0.01 mm {:.2}%, largest difference {worst:.4} mm\n",
            100.0 * exact as f64 / cells as f64, 100.0 * within as f64 / cells as f64));
    }
    // 2. The redrawn ensemble means, every cell against its own class (the amount check's cell test).
    let ens_out = out.join("ensemble");
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args(["--ensemble-products", &aggregate.display().to_string(), "--out-dir", &ens_out.display().to_string(),
               "--products", "mean", "--fields", "snow_10to1_total,snow_kuchera_total,snow_nbm_total,snow_model_total,snow_liquid_total,ice_pellets_total,freezing_rain_total,rain_liquid_total"])
        .output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(output.status.success(), "ensemble render: {}", String::from_utf8_lossy(&output.stderr));
    report.push_str("\nRedrawn ensemble means, each cell's painted class against the class of its own mean value:\n");
    for line in stdout.lines().filter(|l| l.starts_with("GEOREF\t")) {
        let mut parts = line.splitn(3, '\t');
        let (_, path, json) = (parts.next(), PathBuf::from(parts.next().unwrap()), parts.next().unwrap());
        let geo: rustwx_render::PanelGeoReference = serde_json::from_str(json).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let Some(field) = PAIRS.iter().map(|p| p.2).find(|f| name.starts_with(&format!("ens_mean_{f}_"))) else { continue };
        let p = rw_wrfbatch::ensemble_products::winter_amount_presentation(field).unwrap();
        let (levels, colours) = swatches(&p);
        let mean = read_plane(&agg, &format!("{field}_mean")).unwrap();
        let alat = read_plane(&agg, "XLAT").unwrap();
        let alon = read_plane(&agg, "XLONG").unwrap();
        let inches: Vec<f32> = mean.iter().map(|v| p.convert.apply(*v)).collect();
        let table = class_table(&path, &geo, &alat, &alon, &inches, &levels, &colours);
        say_table(&mut report, &format!("ensemble mean {field} ({})", path.display()), &levels, &table);
    }
    // 3. The single-run maps of member 0, every cell against its class.
    report.push_str("\nSingle-run maps of member 0, each cell's painted class against its stored value's class:\n");
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join("single-m0").join("render-georef.json")).unwrap()).unwrap();
    for (key, geo) in manifest["panels"].as_object().unwrap() {
        let Some((slug, _, _)) = PAIRS.iter().find(|p| key.contains(p.0)) else { continue };
        let Some(values) = members[0].get(slug) else { continue };
        let p = rustwx_products::direct::amount_presentation(slug).unwrap();
        let (levels, colours) = swatches(&p);
        let geo: rustwx_render::PanelGeoReference = serde_json::from_value(geo.clone()).unwrap();
        let inches: Vec<f32> = values.iter().map(|v| p.convert.apply(*v)).collect();
        let table = class_table(&out.join("single-m0").join(key), &geo, &lat, &lon, &inches, &levels, &colours);
        say_table(&mut report, &format!("single run m0 {slug}"), &levels, &table);
    }
    println!("{report}");
    std::fs::write(out.join("REPORT.txt"), &report).unwrap();
}
