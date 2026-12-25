//! The observation panel of a CF comparison sheet is titled for the observation: its own name and its own valid
//! time, never the model run's start or lead.
//!
//! The breakage it prevents: woof-nam titles its model panel with the run's start and lead through its CF table
//! ("Composite reflectivity  init 2024-05-21 00Z  valid 2024-05-21 12Z (+12h)"), and the MRMS panel beside it took
//! that title as its own, start and lead included (woof-nam 0.3.1 fresh-install check, 4 Dec 2026; 0.3.3 maps,
//! 15 Dec 2026). This runs the built binary on the woof-nam call (a CF table, a model file and an observation file)
//! and reads the titles the receipt records for the panels it drew.

use std::path::{Path, PathBuf};
use std::process::Command;

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rw-cf-observation-title-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A CF file with one composite reflectivity plane valid 2024-05-21 12Z on a 0.25 degree box over the Plains.
fn reflectivity(path: &Path, source: &str, offset: f32) {
    let lat: Vec<f32> = (0..41).map(|k| 35.0 + 0.25 * k as f32).collect();
    let lon: Vec<f32> = (0..61).map(|k| -105.0 + 0.25 * k as f32).collect();
    let mut schema = Schema::new(NcFormat::Classic);
    schema.put_global_attr("source", AttrValue::Text(source.into())).unwrap();
    let t = schema.def_dim("time", 1, false).unwrap();
    let y = schema.def_dim("lat", lat.len(), false).unwrap();
    let x = schema.def_dim("lon", lon.len(), false).unwrap();
    let time = schema.def_var("time", NcType::Double, &[t]).unwrap();
    schema.put_var_attr(time, "units", AttrValue::Text("hours since 2024-05-21 00:00:00".into())).unwrap();
    let latitude = schema.def_var("lat", NcType::Float, &[y]).unwrap();
    schema.put_var_attr(latitude, "units", AttrValue::Text("degrees_north".into())).unwrap();
    let longitude = schema.def_var("lon", NcType::Float, &[x]).unwrap();
    schema.put_var_attr(longitude, "units", AttrValue::Text("degrees_east".into())).unwrap();
    let refc = schema.def_var("refc", NcType::Float, &[t, y, x]).unwrap();
    schema.put_var_attr(refc, "units", AttrValue::Text("dBZ".into())).unwrap();
    schema.put_var_attr(refc, "standard_name", AttrValue::Text("equivalent_reflectivity_factor".into())).unwrap();
    let mut writer = NcWriter::create(path, schema).unwrap();
    writer.write_var(time, VarData::F64(&[12.0])).unwrap();
    writer.write_var(latitude, VarData::F32(&lat)).unwrap();
    writer.write_var(longitude, VarData::F32(&lon)).unwrap();
    let values: Vec<f32> = (0..lat.len() * lon.len())
        .map(|k| offset + 55.0 * ((k % lon.len()) as f32 / lon.len() as f32))
        .collect();
    writer.write_var(refc, VarData::F32(&values)).unwrap();
    writer.finish().unwrap();
}

#[test]
fn the_observation_panel_names_the_observation_and_its_own_time_not_the_run() {
    let dir = scratch("refc");
    let (model, observed) = (dir.join("model.nc"), dir.join("observed.nc"));
    reflectivity(&model, "WOOF-NAM 12 km", 5.0);
    reflectivity(&observed, "MRMS", 0.0);
    // woof-nam's table: the shipped composite reflectivity row titled with the run's start, valid time and lead.
    let run_line = "Composite reflectivity  init 2024-05-21 00Z  valid 2024-05-21 12Z (+12h)";
    let mut rows: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../data/cf-products.json")).unwrap();
    let row = rows.iter_mut().find(|r| r["product"] == "composite_reflectivity").unwrap();
    row["title"] = serde_json::Value::String(run_line.into());
    let table = dir.join("table.json");
    std::fs::write(&table, serde_json::to_string(&rows).unwrap()).unwrap();
    let receipt = dir.join("receipt.json");
    let path = |p: &Path| p.to_str().unwrap().to_string();
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args(["--cf", &path(&model), "--variable", "refc", "--out-dir", &path(&dir.join("out")),
               "--cf-table", &path(&table), "--observation", &path(&observed), "--receipt", &path(&receipt),
               "--width", "900", "--height", "700"])
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RUSTWX_RASTER_DEVICE", "cpu")
        .output()
        .unwrap();
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr));
    let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(&receipt).unwrap()).unwrap();
    let titles = &receipt["titles"];
    // The model panel keeps the caller's line, start and lead included.
    assert_eq!(titles["model"], format!("WOOF-NAM 12 km | {run_line}"));
    // The observation panel: the observation's source, the product's own name and the observation's valid time.
    assert_eq!(titles["observation"], "MRMS | Composite reflectivity  observed 2024-05-21 12:00Z");
    let observation = titles["observation"].as_str().unwrap();
    assert!(!observation.contains("init") && !observation.contains("(+"), "{observation}");
    assert_eq!(titles["observation_valid"], "2024-05-21T12:00:00+00:00");
    // The sheet is headed by the model's line; the same quantity is not named twice.
    assert_eq!(titles["sheet"], format!("{run_line} (dBZ) | diagnostic and observation"));
    // Three pictures: model, observation, sheet.
    assert_eq!(receipt["outputs"].as_array().unwrap().len(), 3, "{}", receipt["outputs"]);
    std::fs::remove_dir_all(&dir).unwrap();
}
