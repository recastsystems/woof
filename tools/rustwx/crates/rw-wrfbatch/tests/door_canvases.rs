//! The command doors that used to fix a 1200 x 900 canvas plan it from what they draw: a wide grid gets a wide picture
//! with the bar under the map, a tall one a tall picture, and a size on the command line is still that size.
//!
//! `tests/panel_canvas.rs` holds the planning itself. This file runs the built binaries with no size, as a user does,
//! so a door that goes back to naming pixels of its own fails here.

use std::path::{Path, PathBuf};
use std::process::Command;

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rw-door-canvases-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn axis(start: f64, step: f64, count: usize) -> Vec<f32> {
    (0..count).map(|k| (start + k as f64 * step) as f32).collect()
}

/// A latitude-longitude mesh with one probability plane, as `rw_probgrid` reads it.
fn probability_grid(path: &Path, lat: &[f32], lon: &[f32]) {
    let mut schema = Schema::new(NcFormat::Classic);
    schema.put_global_attr("valid_time", AttrValue::Text("2026-12-15T00:00:00Z".into())).unwrap();
    let y = schema.def_dim("south_north", lat.len(), false).unwrap();
    let x = schema.def_dim("west_east", lon.len(), false).unwrap();
    let ids: Vec<usize> =
        ["XLAT", "XLONG", "p_test"].iter().map(|name| schema.def_var(name, NcType::Float, &[y, x]).unwrap()).collect();
    let mut writer = NcWriter::create(path, schema).unwrap();
    let mesh = |pick: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
        (0..lat.len()).flat_map(|j| (0..lon.len()).map(move |i| (j, i))).map(|(j, i)| pick(j, i)).collect()
    };
    writer.write_var(ids[0], VarData::F32(&mesh(&|j, _| lat[j]))).unwrap();
    writer.write_var(ids[1], VarData::F32(&mesh(&|_, i| lon[i]))).unwrap();
    writer.write_var(ids[2], VarData::F32(&mesh(&|_, i| i as f32 / lon.len() as f32))).unwrap();
    writer.finish().unwrap();
}

/// A CF file with one field on 1-D axes, and the product table row that draws it.
fn cf_grid(dir: &Path, lat: &[f32], lon: &[f32]) -> (PathBuf, PathBuf) {
    let path = dir.join("field.nc");
    let mut schema = Schema::new(NcFormat::Classic);
    let t = schema.def_dim("time", 1, false).unwrap();
    let y = schema.def_dim("lat", lat.len(), false).unwrap();
    let x = schema.def_dim("lon", lon.len(), false).unwrap();
    let time = schema.def_var("time", NcType::Double, &[t]).unwrap();
    schema.put_var_attr(time, "units", AttrValue::Text("hours since 2026-12-15 00:00:00".into())).unwrap();
    let latitude = schema.def_var("lat", NcType::Float, &[y]).unwrap();
    schema.put_var_attr(latitude, "units", AttrValue::Text("degrees_north".into())).unwrap();
    let longitude = schema.def_var("lon", NcType::Float, &[x]).unwrap();
    schema.put_var_attr(longitude, "units", AttrValue::Text("degrees_east".into())).unwrap();
    let field = schema.def_var("field", NcType::Float, &[t, y, x]).unwrap();
    schema.put_var_attr(field, "units", AttrValue::Text("K".into())).unwrap();
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_var(time, VarData::F64(&[0.0])).unwrap();
    writer.write_var(latitude, VarData::F32(lat)).unwrap();
    writer.write_var(longitude, VarData::F32(lon)).unwrap();
    let values: Vec<f32> = (0..lat.len() * lon.len()).map(|k| (k % lon.len()) as f32 / lon.len() as f32).collect();
    writer.write_var(field, VarData::F32(&values)).unwrap();
    writer.finish().unwrap();
    let table = dir.join("table.json");
    std::fs::write(&table, serde_json::json!([{"names": ["field"], "standard_names": [], "product": "field",
        "title": "Field", "recipe": null, "default_units": "K", "display_units": "K", "unit_factors": {"K": 1.0},
        "contour_level": null, "observation_product": null}]).to_string()).unwrap();
    (path, table)
}

/// Run one door and measure the one picture it wrote.
fn picture(exe: &str, args: &[&str], out: &Path) -> (u32, u32) {
    let output = Command::new(exe)
        .args(args)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RUSTWX_RASTER_DEVICE", "cpu")
        .output()
        .unwrap();
    assert!(output.status.success(), "{args:?}\n{}\n{}", String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr));
    let mut folders = vec![out.to_path_buf()];
    let mut found = Vec::new();
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|kind| kind == "png") {
                found.push(path);
            }
        }
    }
    assert_eq!(found.len(), 1, "{found:?}");
    image::image_dimensions(&found[0]).unwrap()
}

#[test]
fn doors_given_no_size_draw_a_picture_of_the_grids_own_shape() {
    let dir = scratch("shapes");
    // 30 by 10 degrees near 35 N, and 8 by 24 degrees.
    for (name, lat, lon, wide) in [
        ("wide", axis(30.0, 0.25, 41), axis(-110.0, 0.25, 121), true),
        ("tall", axis(26.0, 0.25, 97), axis(-100.0, 0.25, 33), false),
    ] {
        let grid = dir.join(format!("{name}.nc"));
        probability_grid(&grid, &lat, &lon);
        let (cf, table) = cf_grid(&dir, &lat, &lon);
        let path = |path: &Path| path.to_str().unwrap().to_string();
        let doors: [(&str, &str, Vec<String>); 2] = [
            ("rw_probgrid", env!("CARGO_BIN_EXE_rw_probgrid"),
             vec!["--grid".into(), path(&grid), "--vars".into(), "p_test".into(), "--scale".into(), "probability".into()]),
            ("rw_wrfbatch --cf", env!("CARGO_BIN_EXE_rw_wrfbatch"),
             vec!["--cf".into(), path(&cf), "--variable".into(), "field".into(), "--cf-table".into(), path(&table)]),
        ];
        for (door, exe, args) in &doors {
            let draw = |tag: &str, size: &[&str]| {
                let out = dir.join(format!("{name}-{}-{tag}", door.replace(' ', "")));
                let out_text = path(&out);
                let mut all: Vec<&str> = args.iter().map(String::as_str).collect();
                all.extend(["--out-dir", &out_text]);
                all.extend(size);
                picture(exe, &all, &out)
            };
            let (width, height) = draw("planned", &[]);
            let shape = f64::from(width) / f64::from(height);
            assert!(if wide { shape > 1.6 } else { shape < 0.75 }, "{door}: a {name} grid drew {width} x {height}");
            assert_eq!(draw("sized", &["--width", "900", "--height", "700"]), (900, 700), "{door}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
