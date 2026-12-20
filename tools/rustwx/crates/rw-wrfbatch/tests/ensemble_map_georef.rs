//! Every ensemble map's georef describes the map as it is drawn, and is the control map's georef for the same domain.
//!
//! THE BREAKAGE THIS CLOSES (a 10-member HRRR ensemble, 14 Dec 2026): each ensemble map's georef
//! claimed a 1087 x 818 px map box (1168 x 818 on a paintball) on a 1200 x 900 picture, with 675 x 508 km (d01) and
//! 585 x 440 km (d02) extents, which matched neither the frame drawn in the picture nor the domain. A map viewer places
//! a sounding click and its overlays through that georef (its plot_rect_px, extent and projection, with the formulas
//! of `PanelGeoReference::lonlat_to_pixel` and `pixel_to_lonlat`), so on an ensemble map a click landed in the wrong
//! place.
//!
//! Each case writes a wrfout-shaped file on a grid cut from HRRR's cone (true latitude 38.5, standard longitude
//! 97.5 W) and draws a control map from it with `rw_wrfbatch`, which reads the projection from MAP_PROJ. It then writes
//! an ensemble aggregate of the same grid with no MAP_PROJ, as the resident ensemble writes them, and draws it through
//! `rw_wrfbatch --ensemble-products` with no size (as run_ensemble_product_renderer calls it) in every product family:
//! mean, spread, probability, paintball (no colour bar), spaghetti, percentile and the postage page. Then:
//! - every map but the postage page carries a georef, and it is the control map's: the same picture size and map box,
//!   and the grid's corners and interior points land on the same pixels through both (within 0.5 px) and come back
//!   to the same place;
//! - its map box is the frame drawn in the picture: the frame outline measured in each PNG is where it is in the
//!   control map's PNG, on the edges of the box;
//! - a postage page (a sheet of stamps, each its own map) has no georef, so a viewer gives it no transform and a
//!   click on it opens the picture, never a sounding.

use std::path::{Path, PathBuf};
use std::process::Command;

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rustwx_render::{PanelGeoReference, ResolvedProjection};

mod support;
use support::Scratch;

const MEMBERS: usize = 10;

struct Case {
    name: &'static str,
    /// Projected south-west point on HRRR's cone, spacing (m), shape.
    south_west: (f64, f64),
    dx_m: f64,
    ny: usize,
    nx: usize,
}

fn hrrr() -> ResolvedProjection {
    ResolvedProjection::LambertConformal {
        standard_parallel_1_deg: 38.5,
        standard_parallel_2_deg: 38.5,
        central_meridian_deg: -97.5,
        reference_latitude_deg: 38.5,
    }
}

/// A 3 km 132 x 97 domain cut from HRRR's cone near 29.5 N 83 W, and its 1 km 196 x 151 nest (ratio 3).
fn cases() -> Vec<Case> {
    let centre = hrrr().project(29.5, -83.0);
    let parent_sw = (centre.0 - 65.5 * 3000.0, centre.1 - 48.0 * 3000.0);
    let nest_sw = (parent_sw.0 + 29.0 * 3000.0, parent_sw.1 + 19.0 * 3000.0);
    vec![
        Case { name: "d01", south_west: parent_sw, dx_m: 3000.0, ny: 97, nx: 132 },
        Case { name: "d02", south_west: nest_sw, dx_m: 1000.0, ny: 151, nx: 196 },
    ]
}

fn grid(case: &Case) -> (Vec<f32>, Vec<f32>) {
    let (mut lat, mut lon) = (Vec::new(), Vec::new());
    for j in 0..case.ny {
        for i in 0..case.nx {
            let (la, lo) = hrrr()
                .unproject(case.south_west.0 + i as f64 * case.dx_m, case.south_west.1 + j as f64 * case.dx_m)
                .expect("a point of the grid");
            lat.push(la as f32);
            lon.push(lo as f32);
        }
    }
    (lat, lon)
}

/// A wrfout-shaped file of the case's grid on HRRR's cone (MAP_PROJ 1), with one plane a control map draws.
fn wrfout(dir: &Path, case: &Case, lat: &[f32], lon: &[f32]) -> PathBuf {
    let (ny, nx) = (case.ny, case.nx);
    let path = dir.join("wrfout_d01_2026-12-14_18_00_00");
    let mut schema = Schema::new(NcFormat::Offset64);
    for (name, value) in [("TITLE", " OUTPUT FROM WRF V4.6.1 MODEL"), ("START_DATE", "2026-12-14_17:00:00"),
                          ("SIMULATION_START_DATE", "2026-12-14_17:00:00"), ("GRIDTYPE", "C")] {
        schema.put_global_attr(name, AttrValue::Text(value.into())).unwrap();
    }
    for (name, value) in [("MAP_PROJ", 1i32), ("GRID_ID", 1), ("PARENT_ID", 0)] {
        schema.put_global_attr(name, AttrValue::Ints(vec![value])).unwrap();
    }
    let centre = (ny / 2) * nx + nx / 2;
    for (name, value) in [("DX", case.dx_m as f32), ("DY", case.dx_m as f32), ("TRUELAT1", 38.5), ("TRUELAT2", 38.5),
                          ("STAND_LON", -97.5), ("CEN_LAT", lat[centre]), ("CEN_LON", lon[centre]),
                          ("MOAD_CEN_LAT", lat[centre]), ("POLE_LAT", 90.0), ("POLE_LON", 0.0)] {
        schema.put_global_attr(name, AttrValue::Floats(vec![value])).unwrap();
    }
    let time = schema.def_dim("Time", 0, true).unwrap();
    let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
    let bottom_top = schema.def_dim("bottom_top", 1, false).unwrap();
    let south_north = schema.def_dim("south_north", ny, false).unwrap();
    let west_east = schema.def_dim("west_east", nx, false).unwrap();
    let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let plane = |schema: &mut Schema, name: &str, units: &str| {
        let id = schema.def_var(name, NcType::Float, &[time, south_north, west_east]).unwrap();
        schema.put_var_attr(id, "units", AttrValue::Text(units.into())).unwrap();
        schema.put_var_attr(id, "description", AttrValue::Text(name.into())).unwrap();
        id
    };
    let xlat = plane(&mut schema, "XLAT", "degree_north");
    let xlong = plane(&mut schema, "XLONG", "degree_east");
    let check = plane(&mut schema, "MAP_CHECK", "dBZ");
    let t = schema.def_var("T", NcType::Float, &[time, bottom_top, south_north, west_east]).unwrap();
    schema.put_var_attr(t, "units", AttrValue::Text("K".into())).unwrap();
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_record(0, times, VarData::Char(b"2026-12-14_18:00:00")).unwrap();
    writer.write_record(0, xlat, VarData::F32(lat)).unwrap();
    writer.write_record(0, xlong, VarData::F32(lon)).unwrap();
    writer.write_record(0, check, VarData::F32(&vec![45.0; ny * nx])).unwrap();
    writer.write_record(0, t, VarData::F32(&vec![0.0; ny * nx])).unwrap();
    writer.finish().unwrap();
    path
}

/// A resident-ensemble aggregate of composite reflectivity on the case's grid with no MAP_PROJ: every statistic, a 35 dBZ
/// probability and paintball, member planes and three percentiles.
fn aggregate(path: &Path, case: &Case, lat: &[f32], lon: &[f32]) {
    let (ny, nx) = (case.ny, case.nx);
    let mut schema = Schema::new(NcFormat::Cdf5);
    schema.put_global_attr("ensemble_contract", AttrValue::Text("gpuwm-resident-ensemble-products.v1".into())).unwrap();
    schema.put_global_attr("probability_scale", AttrValue::Text("fraction".into())).unwrap();
    schema.put_global_attr("ensemble_members", AttrValue::Ints(vec![MEMBERS as i32])).unwrap();
    schema.put_global_attr("valid_time", AttrValue::Text("2026-12-14_18:00:00".into())).unwrap();
    let y = schema.def_dim("south_north", ny, false).unwrap();
    let x = schema.def_dim("west_east", nx, false).unwrap();
    let t = schema.def_dim("refl_threshold", 1, false).unwrap();
    let w = schema.def_dim("refl_member_word", 1, false).unwrap();
    let m = schema.def_dim("refl_member", MEMBERS, false).unwrap();
    let p = schema.def_dim("refl_percentile_level", 3, false).unwrap();
    let xlat = schema.def_var("XLAT", NcType::Float, &[y, x]).unwrap();
    let xlong = schema.def_var("XLONG", NcType::Float, &[y, x]).unwrap();
    let planes: Vec<usize> = ["mean", "spread", "min", "max", "finite_count"].iter().map(|kind| {
        let v = schema.def_var(&format!("refl_{kind}"), NcType::Float, &[y, x]).unwrap();
        let units = if *kind == "finite_count" { "members" } else { "dBZ" };
        schema.put_var_attr(v, "units", AttrValue::Text(units.into())).unwrap();
        v
    }).collect();
    let thresholds = schema.def_var("refl_thresholds", NcType::Float, &[t]).unwrap();
    schema.put_var_attr(thresholds, "units", AttrValue::Text("dBZ".into())).unwrap();
    let probability = schema.def_var("refl_probability", NcType::Float, &[t, y, x]).unwrap();
    schema.put_var_attr(probability, "units", AttrValue::Text("1".into())).unwrap();
    schema.put_var_attr(probability, "comparison", AttrValue::Text("ge".into())).unwrap();
    let paintball = schema.def_var("refl_paintball", NcType::UInt64, &[t, w, y, x]).unwrap();
    let members = schema.def_var("refl_members", NcType::Float, &[m, y, x]).unwrap();
    schema.put_var_attr(members, "units", AttrValue::Text("dBZ".into())).unwrap();
    let levels = schema.def_var("refl_percentiles", NcType::Float, &[p]).unwrap();
    let percentile = schema.def_var("refl_percentile", NcType::Float, &[p, y, x]).unwrap();
    schema.put_var_attr(percentile, "units", AttrValue::Text("dBZ".into())).unwrap();
    let mut writer = NcWriter::create(path, schema).unwrap();
    writer.write_var(xlat, VarData::F32(lat)).unwrap();
    writer.write_var(xlong, VarData::F32(lon)).unwrap();
    let cells = ny * nx;
    for (k, v) in planes.iter().enumerate() {
        let value = match k { 1 => 0.0, 4 => MEMBERS as f32, _ => 45.0 };
        writer.write_var(*v, VarData::F32(&vec![value; cells])).unwrap();
    }
    writer.write_var(thresholds, VarData::F32(&[35.0])).unwrap();
    writer.write_var(probability, VarData::F32(&vec![1.0; cells])).unwrap();
    writer.write_var(paintball, VarData::U64(&vec![(1u64 << MEMBERS) - 1; cells])).unwrap();
    writer.write_var(members, VarData::F32(&vec![45.0; MEMBERS * cells])).unwrap();
    writer.write_var(levels, VarData::F32(&[10.0, 50.0, 90.0])).unwrap();
    writer.write_var(percentile, VarData::F32(&vec![45.0; 3 * cells])).unwrap();
    writer.finish().unwrap();
}

/// The `GEOREF<TAB>path<TAB>json` lines of an ensemble drawing, and its RENDERED paths.
fn drawn(stdout: &str) -> Vec<(PathBuf, Option<PanelGeoReference>)> {
    stdout.lines().filter_map(|line| line.strip_prefix("RENDERED\t")).map(PathBuf::from).map(|path| {
        let geo = stdout.lines().filter_map(|line| line.strip_prefix("GEOREF\t"))
            .find_map(|rest| rest.split_once('\t').filter(|(p, _)| Path::new(p) == path).map(|(_, json)| json))
            .map(|json| serde_json::from_str::<PanelGeoReference>(json).unwrap());
        (path, geo)
    }).collect()
}

/// The control map of the case: its PNG and the georef `rw_wrfbatch` records for it in render-georef.json.
fn control(case: &Case, dir: &Path, lat: &[f32], lon: &[f32]) -> (PathBuf, PanelGeoReference) {
    let input = wrfout(dir, case, lat, lon);
    let out = dir.join("control");
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .arg("--store-root").arg(dir.join("store"))
        .arg("--out-dir").arg(&out)
        .args(["--products", "var:wrf_map_check"])
        .arg(&input)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RUSTWX_RASTER_DEVICE", "cpu")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(output.status.success(), "{}: control map: {stdout}\n{}", case.name, String::from_utf8_lossy(&output.stderr));
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.join("render-georef.json")).expect("the control's render-georef.json"))
            .unwrap();
    let (key, panel) = manifest["panels"].as_object().unwrap().iter().next()
        .unwrap_or_else(|| panic!("{}: the control map has no georef: {manifest}", case.name));
    (out.join(key), serde_json::from_value(panel.clone()).unwrap())
}

/// The frame outline drawn in a PNG near the georef's map box: for each edge, the outermost line within 3 px of it
/// that is dark along 90 % of the box.
fn frame(path: &Path, geo: &PanelGeoReference) -> Option<(u32, u32, u32, u32)> {
    let image = image::open(path).unwrap().to_rgba8();
    let dark = |x: u32, y: u32| image.get_pixel(x, y).0[..3].iter().all(|&c| c < 110);
    let r = geo.plot_rect_px;
    let (right, bottom) = (r.x + r.width - 1, r.y + r.height - 1);
    let column = |x: u32| (r.y + 5..bottom - 5).filter(|&y| dark(x, y)).count() * 10 >= 9 * (r.height as usize - 10);
    let row = |y: u32| (r.x + 5..right - 5).filter(|&x| dark(x, y)).count() * 10 >= 9 * (r.width as usize - 10);
    let near = |edge: u32, limit: u32| edge.saturating_sub(3)..=(edge + 3).min(limit - 1);
    Some((near(r.x, image.width()).find(|&x| column(x))?, near(r.y, image.height()).find(|&y| row(y))?,
          near(right, image.width()).filter(|&x| column(x)).last()?, near(bottom, image.height()).filter(|&y| row(y)).last()?))
}

#[test]
fn every_ensemble_map_georef_is_its_drawn_frame_and_the_control_maps_georef() {
    let scratch = Scratch::new("rw-ensemble-map-georef", "run");
    let mut failures = Vec::new();
    for case in cases() {
        let dir = scratch.path().join(case.name);
        std::fs::create_dir_all(&dir).unwrap();
        let (lat, lon) = grid(&case);
        let (control_png, control_geo) = control(&case, &dir, &lat, &lon);
        let control_frame = frame(&control_png, &control_geo);
        let input = dir.join("aggregate.nc");
        aggregate(&input, &case, &lat, &lon);
        let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
            .arg("--ensemble-products").arg(&input).arg("--out-dir").arg(dir.join("ensemble"))
            .args(["--domain", case.name, "--source-label", "test", "--fields", "refl", "--products",
                   "mean,spread,prob,paintball,spaghetti,percentile,postage"])
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("RUSTWX_RASTER_DEVICE", "cpu")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        assert!(output.status.success(), "{}: {}", case.name, String::from_utf8_lossy(&output.stderr));
        let maps = drawn(&stdout);
        for family in ["ens_mean_refl", "ens_spread_refl", "ens_prob_refl_ge_35", "ens_paintball_refl_ge_35",
                       "ens_spaghetti_refl_ge_35", "ens_pct10_refl", "ens_pct50_refl", "ens_pct90_refl",
                       "ens_postage_refl_page_1"] {
            if !maps.iter().any(|(path, _)| path.file_name().unwrap().to_string_lossy().starts_with(family)) {
                failures.push(format!("{}: no {family} map", case.name));
            }
        }
        let mut points: Vec<(f64, f64)> = [(0, 0), (0, case.nx - 1), (case.ny - 1, 0), (case.ny - 1, case.nx - 1)]
            .into_iter().map(|(j, i)| (lat[j * case.nx + i] as f64, lon[j * case.nx + i] as f64)).collect();
        points.extend((1..8).flat_map(|a| (1..8).map(move |b| (a, b)))
            .map(|(a, b)| (a * (case.ny - 1) / 8, b * (case.nx - 1) / 8))
            .map(|(j, i)| (lat[j * case.nx + i] as f64, lon[j * case.nx + i] as f64)));
        for (path, geo) in &maps {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            if name.starts_with("ens_postage") {
                if geo.is_some() {
                    failures.push(format!("{}: {name}: a page of stamps carries one georef", case.name));
                }
                continue;
            }
            let Some(geo) = geo else {
                failures.push(format!("{}: {name}: no georef", case.name));
                continue;
            };
            if (geo.image_width_px, geo.image_height_px) != (control_geo.image_width_px, control_geo.image_height_px)
                || geo.plot_rect_px != control_geo.plot_rect_px {
                failures.push(format!("{}: {name}: picture {}x{} box {:?}, the control map's {}x{} box {:?}", case.name,
                    geo.image_width_px, geo.image_height_px, geo.plot_rect_px,
                    control_geo.image_width_px, control_geo.image_height_px, control_geo.plot_rect_px));
            }
            for (n, &(la, lo)) in points.iter().enumerate() {
                let ours = geo.lonlat_to_pixel(la, lo);
                let theirs = control_geo.lonlat_to_pixel(la, lo);
                let close = matches!((ours, theirs), (Some(a), Some(b)) if (a.0 - b.0).hypot(a.1 - b.1) <= 0.5);
                if !close {
                    failures.push(format!("{}: {name}: ({la:.4}, {lo:.4}) at {ours:?}, on the control map at {theirs:?}",
                                          case.name));
                    continue;
                }
                if n < 4 {
                    continue; // a grid corner sits on the box's edge: the way back is checked inside it
                }
                let (px, py) = ours.unwrap();
                let back = geo.pixel_to_lonlat(px, py);
                if !back.is_some_and(|(blat, blon)| (blat - la).abs() < 1e-4 && (blon - lo).abs() < 1e-4) {
                    failures.push(format!("{}: {name}: ({la:.4}, {lo:.4}) comes back from ({px:.1}, {py:.1}) as {back:?}",
                                          case.name));
                }
            }
            let r = geo.plot_rect_px;
            let ours = frame(path, geo);
            let edges_on_box = ours.is_some_and(|(l, t, rt, b)| {
                l.abs_diff(r.x) <= 1 && t.abs_diff(r.y) <= 1
                    && rt.abs_diff(r.x + r.width - 1) <= 1 && b.abs_diff(r.y + r.height - 1) <= 1
            });
            if ours != control_frame || !edges_on_box {
                failures.push(format!("{}: {name}: drawn frame {ours:?}, the control map's {control_frame:?}, georef box {r:?}",
                                      case.name));
            }
        }
    }
    assert!(failures.is_empty(), "{} failure(s):\n{}", failures.len(), failures.join("\n"));
}
