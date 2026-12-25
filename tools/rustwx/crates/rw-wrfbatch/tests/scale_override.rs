//! A product drawn on a user's value range or colour ladder, through the
//! renderer's command line, its environment spelling and a theme file.
//!
//! THE BREAKAGE THIS PREVENTS: a map could not be drawn to match a reference
//! figure.  `1km_reflectivity` stayed on the renderer's own 10-85 dBZ bar: no
//! flag set a range or a ladder, and a theme's `colormaps.levels` named
//! `1km_reflectivity` changed nothing, because the product's scale is keyed
//! by its field name (`radar_reflectivity_1km_agl`), not by the name a user
//! types.
use std::{fs, path::{Path, PathBuf}, process::Command};

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

mod support;
use support::Scratch;

const NX: usize = 48;
const NY: usize = 36;
const NZ: usize = 2;

/// A lat-lon frame carrying the model's own 1 km reflectivity, rising from
/// 0 dBZ in the south-west corner to 80 dBZ in the north-east.
fn frame(dir: &Path) -> PathBuf {
    let cells = NX * NY;
    let mut schema = Schema::new(NcFormat::Offset64);
    for name in ["START_DATE", "SIMULATION_START_DATE"] {
        schema.put_global_attr(name, AttrValue::Text("2012-03-02_12:00:00".into())).unwrap();
    }
    for (name, value) in [("MAP_PROJ", 6), ("GRID_ID", 1)] {
        schema.put_global_attr(name, AttrValue::Ints(vec![value])).unwrap();
    }
    for name in ["DX", "DY"] {
        schema.put_global_attr(name, AttrValue::Floats(vec![3000.0])).unwrap();
    }
    let time = schema.def_dim("Time", 0, true).unwrap();
    let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
    let z = schema.def_dim("bottom_top", NZ, false).unwrap();
    let y = schema.def_dim("south_north", NY, false).unwrap();
    let x = schema.def_dim("west_east", NX, false).unwrap();
    let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let theta = schema.def_var("T", NcType::Float, &[time, z, y, x]).unwrap();
    let lat = schema.def_var("XLAT", NcType::Float, &[time, y, x]).unwrap();
    let lon = schema.def_var("XLONG", NcType::Float, &[time, y, x]).unwrap();
    let refl = schema.def_var("MPAS_REFL10CM_1KM", NcType::Float, &[time, y, x]).unwrap();
    let rain = schema.def_var("RAINNC", NcType::Float, &[time, y, x]).unwrap();
    schema.put_var_attr(rain, "units", AttrValue::Text("mm".into())).unwrap();
    let path = dir.join("wrfout_d01_2012-03-02_22_00_00");
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_record(0, times, VarData::Char(b"2012-03-02_22:00:00")).unwrap();
    writer.write_record(0, theta, VarData::F32(&vec![0.0; NZ * cells])).unwrap();
    let lats: Vec<f32> = (0..cells).map(|i| 36.0 + (i / NX) as f32 * 0.05).collect();
    let lons: Vec<f32> = (0..cells).map(|i| -86.0 + (i % NX) as f32 * 0.05).collect();
    writer.write_record(0, lat, VarData::F32(&lats)).unwrap();
    writer.write_record(0, lon, VarData::F32(&lons)).unwrap();
    let values: Vec<f32> = (0..cells)
        .map(|i| 80.0 * ((i % NX) as f32 / (NX - 1) as f32 + (i / NX) as f32 / (NY - 1) as f32) / 2.0)
        .collect();
    writer.write_record(0, refl, VarData::F32(&values)).unwrap();
    // 5 mm in the west, 30 mm in the middle, 90 mm in the east.
    let fallen: Vec<f32> = (0..cells).map(|i| [5.0, 30.0, 90.0][(i % NX) * 3 / NX]).collect();
    writer.write_record(0, rain, VarData::F32(&fallen)).unwrap();
    writer.finish().unwrap();
    path
}

/// The PNG one render writes, as bytes.
fn render(root: &Path, arm: &str, input: &Path, args: &[&str], env: &[(&str, &str)]) -> Vec<u8> {
    let out = root.join(arm);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"));
    cmd.args(["--products", "1km_reflectivity", "--layout", "fixed", "--width", "900", "--height", "700"])
        .arg("--store-root")
        .arg(root.join(format!("store-{arm}")))
        .arg("--out-dir")
        .arg(&out)
        .args(args)
        .env_remove("RUSTWX_THEME")
        .env_remove("RUSTWX_RANGES")
        .env_remove("RUSTWX_LADDERS");
    for (name, value) in env {
        cmd.env(name, value);
    }
    let output = cmd.arg(input).output().unwrap();
    assert!(
        output.status.success(),
        "{arm}: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let mut pngs: Vec<PathBuf> = walk(&out).into_iter().filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
    pngs.sort();
    assert_eq!(pngs.len(), 1, "{arm}: one map, got {pngs:?}");
    if let Some(keep) = std::env::var_os("RW_SCALE_FIXTURE_DIR") {
        let keep = PathBuf::from(keep);
        fs::create_dir_all(&keep).unwrap();
        fs::copy(&pngs[0], keep.join(format!("{arm}.png"))).unwrap();
    }
    fs::read(&pngs[0]).unwrap()
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            out.push(path);
        }
    }
    out
}

#[test]
fn a_range_or_ladder_redraws_the_bar_from_every_door_and_nothing_else_moves() {
    let scratch = Scratch::new("scale-override", "");
    let root = scratch.0.clone();
    let input = frame(&root);
    let theme = root.join("theme.json");
    fs::write(&theme, r#"{"colormaps":{"levels":{"1km_reflectivity":[5,15,25,35,45,55,65,75]}}}"#).unwrap();
    let ladder = root.join("ladder.txt");
    fs::write(&ladder, "# two bands\n5 #202020\n40 #e0e0e0\n75\n").unwrap();

    let default = render(&root, "default", &input, &[], &[]);
    let again = render(&root, "default-again", &input, &[], &[]);
    assert_eq!(default, again, "a plain render is deterministic");

    let range = render(&root, "range", &input, &["--range", "1km_reflectivity=5:75:5"], &[]);
    assert_ne!(range, default, "--range moves the bar");
    let by_env = render(&root, "range-env", &input, &[], &[("RUSTWX_RANGES", "1km_reflectivity=5:75:5")]);
    assert_eq!(by_env, range, "the environment spelling draws the same map");
    let other = render(&root, "range-other-product", &input, &["--range", "composite_reflectivity=5:75"], &[]);
    assert_eq!(other, default, "a range for another product leaves this one alone");

    let nws = render(&root, "ladder-nws", &input, &["--ladder", "1km_reflectivity=nws-reflectivity"], &[]);
    assert_ne!(nws, default);
    assert_ne!(nws, range);
    let file = render(&root, "ladder-file", &input, &["--ladder", &format!("1km_reflectivity={}", ladder.display())], &[]);
    assert_ne!(file, nws);
    let both = render(
        &root,
        "ladder-and-range",
        &input,
        &["--ladder", "1km_reflectivity=nws-reflectivity", "--range", "1km_reflectivity=0:70"],
        &[],
    );
    assert_ne!(both, nws, "a range spreads a ladder over itself");

    let themed = render(&root, "theme-levels", &input, &["--theme", theme.to_str().unwrap()], &[]);
    assert_ne!(themed, default, "a theme keyed by the product's slug reaches the product");
}

/// The PNG a render of `product` writes.
fn render_product(root: &Path, arm: &str, input: &Path, product: &str, args: &[&str]) -> Vec<u8> {
    render_product_in(root, arm, input, product, args, "us")
}

/// [`render_product`] in the units `RUSTWX_UNITS` names.
fn render_product_in(root: &Path, arm: &str, input: &Path, product: &str, args: &[&str], units: &str) -> Vec<u8> {
    render_said(root, arm, input, product, args, units).0
}

/// [`render_product_in`], with what the program said on stderr.
fn render_said(root: &Path, arm: &str, input: &Path, product: &str, args: &[&str], units: &str) -> (Vec<u8>, String) {
    let out = root.join(arm);
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args(["--products", product, "--layout", "fixed", "--width", "900", "--height", "700"])
        .arg("--store-root")
        .arg(root.join(format!("store-{arm}")))
        .arg("--out-dir")
        .arg(&out)
        .args(args)
        .env_remove("RUSTWX_THEME")
        .env_remove("RUSTWX_RANGES")
        .env_remove("RUSTWX_LADDERS")
        .env("RUSTWX_UNITS", units)
        .arg(input)
        .output()
        .unwrap();
    assert!(output.status.success(), "{arm}: {}", String::from_utf8_lossy(&output.stderr));
    let pngs: Vec<PathBuf> = walk(&out).into_iter().filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
    assert_eq!(pngs.len(), 1, "{arm}: one map, got {pngs:?}\n{}", String::from_utf8_lossy(&output.stdout));
    (fs::read(&pngs[0]).unwrap(), String::from_utf8_lossy(&output.stderr).into_owned())
}

#[test]
fn a_range_reaches_a_generic_product_whose_name_is_spelled_with_escapes() {
    // `var:T@k1` (the lowest model level of T) is filed by the generic lane
    // as `var_-54-40k1`; a range named the way the user typed it must reach it.
    let scratch = Scratch::new("scale-override-var", "");
    let root = scratch.0.clone();
    let input = frame(&root);
    let plain = render_product(&root, "plain", &input, "var:T@k1", &[]);
    let ranged = render_product(&root, "ranged", &input, "var:T@k1", &["--range", "var:T@k1=-5:5"]);
    assert_ne!(plain, ranged, "the range reached var:T@k1");
}

/// THE BREAKAGE THIS PREVENTS (22 Dec 2026): a theme's rain steps in inches were the steps of a map in millimetres, so
/// a storm outside the United States was one patch of the last colour.
#[test]
fn a_themes_inch_steps_colour_a_metric_rain_map_as_they_colour_the_us_one() {
    let scratch = Scratch::new("scale-override-units", "");
    let root = scratch.0.clone();
    let input = frame(&root);
    let theme = root.join("theme.json");
    let steps = "[0.01,0.05,0.1,0.25,0.5,0.75,1.0,1.5,2.0,3.0,4.0,5.0,6.0,8.0]";
    fs::write(&theme, format!(r#"{{"extends":"woof-light","colormaps":{{"levels":{{"total_precipitation_surface":{steps}}}}}}}"#))
        .unwrap();
    let args = ["--theme", theme.to_str().unwrap()];
    let map = |arm: &str, units: &str| {
        let (png, said) = render_said(&root, arm, &input, "total_qpf", &args, units);
        (image::load_from_memory(&png).unwrap().to_rgb8(), said.matches("names no units").count())
    };
    let ((us, us_lines), (metric, metric_lines)) = (map("us", "us"), map("metric", "metric"));
    assert_eq!((us_lines, metric_lines), (0, 1), "one line, for the converted map alone");
    assert_eq!(us.dimensions(), metric.dimensions());
    assert_ne!(us, metric, "the title and the bar name another unit");
    // The middle of the map, clear of the title and the bar.
    let (width, height) = us.dimensions();
    let middle = |image: &image::RgbImage| {
        image::imageops::crop_imm(image, width / 5, height * 2 / 5, width * 2 / 5, height / 5).to_image()
    };
    let (us, metric) = (middle(&us), middle(&metric));
    let colours: std::collections::BTreeSet<[u8; 3]> = us.pixels().map(|pixel| pixel.0).collect();
    assert!(colours.len() > 2, "the map shows its rain: {colours:?}");
    let other = us.pixels().zip(metric.pixels()).filter(|(us, metric)| us != metric).count();
    assert!(other * 20 < us.pixels().len(), "{other} of {} pixels have another colour in mm", us.pixels().len());
}

#[test]
fn a_bad_range_or_ladder_is_refused_before_any_work() {
    let scratch = Scratch::new("scale-override-bad", "");
    for (flag, value, want) in [
        ("--range", "1km_reflectivity=75:5", "LOW must be below HIGH"),
        ("--range", "5:75", "PRODUCT=VALUE"),
        ("--ladder", "1km_reflectivity=no-such-ladder", "nws-reflectivity"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
            .args(["--products", "1km_reflectivity", "--store-root"])
            .arg(scratch.0.join("store"))
            .arg("--out-dir")
            .arg(scratch.0.join("out"))
            .args([flag, value, "frame.nc"])
            .env_remove("RUSTWX_RANGES")
            .env_remove("RUSTWX_LADDERS")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{flag} {value}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(want), "{flag} {value}: {stderr}");
    }
}
