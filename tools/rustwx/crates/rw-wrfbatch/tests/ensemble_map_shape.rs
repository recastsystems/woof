//! Ensemble maps of a domain cut from another frame's projection are drawn whole, at the domain's own shape, on
//! the canvas the domain's control maps get.
//!
//! THE BREAKAGE THIS CLOSES (a 10-member HRRR ensemble, 14 Dec 2026): its two domains (d01 3 km 172 x 142, d02 1 km
//! 456 x 366, near 81 W) are cut from HRRR's Lambert cone (true latitude 38.5, standard longitude 97.5 W). The
//! aggregate files carry no MAP_PROJ, every ensemble map was drawn with no projection, and the renderer's inferred
//! cone, centred on the domain, turned the grid ten degrees: the frame inscribed in that turned footprint held 42 % of
//! d01's points (a band across its north) and 70 % of d02's, the rest erased, on a fixed 1200 x 900 canvas, while the
//! control maps of the same domains were whole on 968 x 796 and 978 x 786.
//!
//! Each case here writes a resident-ensemble aggregate (constant 45 dBZ in every member, so the drawn field is one
//! colour), runs `rw_wrfbatch --ensemble-products` as the site calls it (no pixel size), and checks the mean,
//! probability, paintball and postage maps: the canvas is the control's plan for that grid on its true projection,
//! the grid's corners land on the map frame's corners, the field fills the frame, and a stamp keeps the grid's shape.

use std::path::{Path, PathBuf};
use std::process::Command;

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rustwx_core::GridProjection;
use rustwx_render::{PanelGeoReference, ResolvedProjection};

const MEMBERS: usize = 10;

struct Case {
    name: &'static str,
    projection: GridProjection,
    /// Projected south-west point (metres on `projection` pinned at its first standard parallel), spacing, shape.
    south_west: (f64, f64),
    dx_m: f64,
    ny: usize,
    nx: usize,
}

fn lambert(parallel: f64, meridian: f64) -> GridProjection {
    GridProjection::LambertConformal {
        standard_parallel_1_deg: parallel,
        standard_parallel_2_deg: parallel,
        central_meridian_deg: meridian,
    }
}

fn resolved(projection: &GridProjection) -> ResolvedProjection {
    let GridProjection::LambertConformal { standard_parallel_1_deg, standard_parallel_2_deg, central_meridian_deg } =
        *projection
    else {
        panic!("the cases are Lambert grids")
    };
    ResolvedProjection::LambertConformal {
        standard_parallel_1_deg,
        standard_parallel_2_deg,
        central_meridian_deg,
        reference_latitude_deg: standard_parallel_1_deg,
    }
}

/// The cases: a 3 km 132 x 97 parent cut from HRRR's cone near 83 W, its 1 km 196 x 151 nest (parent ratio 3,
/// starting at parent point (30, 20)), and a square 3 km domain on a cone centred on itself (drawn whole before too).
fn cases() -> Vec<Case> {
    let hrrr = lambert(38.5, -97.5);
    let centre = resolved(&hrrr).project(29.5, -83.0);
    let parent_sw = (centre.0 - 65.5 * 3000.0, centre.1 - 48.0 * 3000.0);
    let nest_sw = (parent_sw.0 + 29.0 * 3000.0, parent_sw.1 + 19.0 * 3000.0);
    let washington = lambert(47.0, -120.5);
    let square_centre = resolved(&washington).project(47.2, -120.5);
    vec![
        Case { name: "hrrr-cut-d01-3km", projection: hrrr.clone(), south_west: parent_sw, dx_m: 3000.0, ny: 97, nx: 132 },
        Case { name: "hrrr-cut-d02-1km", projection: hrrr, south_west: nest_sw, dx_m: 1000.0, ny: 151, nx: 196 },
        Case {
            name: "washington-square-3km",
            projection: washington,
            south_west: (square_centre.0 - 50.0 * 3000.0, square_centre.1 - 50.0 * 3000.0),
            dx_m: 3000.0,
            ny: 101,
            nx: 101,
        },
    ]
}

fn grid(case: &Case) -> (Vec<f32>, Vec<f32>) {
    let projection = resolved(&case.projection);
    let (mut lat, mut lon) = (Vec::new(), Vec::new());
    for j in 0..case.ny {
        for i in 0..case.nx {
            let x = case.south_west.0 + i as f64 * case.dx_m;
            let y = case.south_west.1 + j as f64 * case.dx_m;
            let (la, lo) = projection.unproject(x, y).expect("a point of the grid");
            lat.push(la as f32);
            lon.push(lo as f32);
        }
    }
    (lat, lon)
}

/// A resident-ensemble aggregate of composite reflectivity, 45 dBZ in every member at every point.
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
    writer.finish().unwrap();
}

/// The canvas `rw_wrfbatch` plans for a control map of this grid on its true projection.
fn control_canvas(case: &Case, lat: &[f32], lon: &[f32]) -> (u32, u32) {
    rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Auto {
        class: rustwx_render::SizeClass::Standard,
        scale: 1.0,
    });
    let bounds = rusty_weather::batch_render::native_grid_domain_from_coordinates(lat, lon).unwrap().bounds;
    let plan = rustwx_products::direct::plan_canvas_for_grid(lat, lon, Some(&case.projection), bounds)
        .unwrap()
        .expect("an auto layout plan");
    (plan.canvas_w, plan.canvas_h)
}

/// Draw the case's maps as the site does (no pixel size): each written map with its transform, when it has one.
fn draw(case: &Case, dir: &Path) -> Vec<(PathBuf, Option<PanelGeoReference>)> {
    let (lat, lon) = grid(case);
    let input = dir.join(format!("{}.nc", case.name));
    aggregate(&input, case, &lat, &lon);
    let out = dir.join(case.name);
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args(["--ensemble-products", &input.display().to_string(), "--out-dir", &out.display().to_string(),
               "--domain", "d01", "--source-label", "test", "--products", "mean,prob,paintball,postage",
               "--fields", "refl"])
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RUSTWX_RASTER_DEVICE", "cpu")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(output.status.success(), "{}: {}", case.name, String::from_utf8_lossy(&output.stderr));
    let rendered: Vec<PathBuf> = stdout.lines().filter_map(|line| line.strip_prefix("RENDERED\t")).map(PathBuf::from).collect();
    rendered.into_iter().map(|path| {
        let geo = stdout.lines()
            .filter_map(|line| line.strip_prefix("GEOREF\t"))
            .find_map(|rest| rest.split_once('\t').filter(|(p, _)| Path::new(p) == path).map(|(_, json)| json))
            .map(|json| serde_json::from_str::<PanelGeoReference>(json).unwrap());
        (path, geo)
    }).collect()
}

fn most_common(image: &image::RgbaImage, x0: u32, y0: u32, w: u32, h: u32) -> [u8; 4] {
    let mut counts = std::collections::HashMap::new();
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            *counts.entry(image.get_pixel(x, y).0).or_insert(0usize) += 1;
        }
    }
    counts.into_iter().max_by_key(|(_, n)| *n).unwrap().0
}

/// The box of the rows and columns that hold at least `min_run` pixels of `colour` inside the rectangle.
fn colour_box(image: &image::RgbaImage, colour: [u8; 4], (x0, y0, w, h): (u32, u32, u32, u32), min_run: usize)
    -> Option<(u32, u32, u32, u32)> {
    let hit = |x: u32, y: u32| image.get_pixel(x, y).0 == colour;
    let columns: Vec<u32> = (x0..x0 + w).filter(|&x| (y0..y0 + h).filter(|&y| hit(x, y)).count() >= min_run).collect();
    let rows: Vec<u32> = (y0..y0 + h).filter(|&y| (x0..x0 + w).filter(|&x| hit(x, y)).count() >= min_run).collect();
    Some((*columns.first()?, *rows.first()?, *columns.last()?, *rows.last()?))
}

#[test]
fn ensemble_maps_of_a_grid_cut_from_another_cone_are_whole_at_the_control_maps_shape() {
    let dir = std::env::temp_dir().join(format!("rw-ensemble-map-shape-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut failures = Vec::new();
    for case in cases() {
        let (lat, lon) = grid(&case);
        let canvas = control_canvas(&case, &lat, &lon);
        let maps = draw(&case, &dir);
        let kinds = ["ens_mean_refl", "ens_prob_refl_ge_35", "ens_paintball_refl_ge_35", "ens_postage_refl_page_1"];
        for kind in kinds {
            if !maps.iter().any(|(path, _)| path.file_name().unwrap().to_string_lossy().starts_with(kind)) {
                failures.push(format!("{}: no {kind} map", case.name));
            }
        }
        let grid_aspect = (case.nx - 1) as f64 / (case.ny - 1) as f64;
        for (path, geo) in &maps {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            let image = image::open(path).unwrap().to_rgba8();
            if name.starts_with("ens_postage") {
                // The first stamp (480 x 360 tile): the field's colour fills a box of the grid's own shape.
                let colour = most_common(&image, 40, 100, 280, 200);
                match colour_box(&image, colour, (0, 0, 480, 360), 20) {
                    Some((x0, y0, x1, y1)) => {
                        let aspect = (x1 - x0 + 1) as f64 / (y1 - y0 + 1) as f64;
                        if (aspect / grid_aspect - 1.0).abs() > 0.05 {
                            failures.push(format!("{}: {name}: stamp field box {}x{} (aspect {aspect:.3}), grid aspect {grid_aspect:.3}",
                                                  case.name, x1 - x0 + 1, y1 - y0 + 1));
                        }
                    }
                    None => failures.push(format!("{}: {name}: no field drawn on the first stamp", case.name)),
                }
                continue;
            }
            if image.dimensions() != canvas {
                failures.push(format!("{}: {name}: canvas {:?}, the control map's {canvas:?}", case.name, image.dimensions()));
            }
            let Some(geo) = geo else {
                failures.push(format!("{}: {name}: no transform", case.name));
                continue;
            };
            let rect = geo.plot_rect_px;
            // The grid's four corner points land on the frame's four corners: whole, upright, edge to edge.
            let (right, bottom) = (rect.x + rect.width - 1, rect.y + rect.height - 1);
            let corners = [(0, 0, rect.x, bottom), (0, case.nx - 1, right, bottom),
                           (case.ny - 1, 0, rect.x, rect.y), (case.ny - 1, case.nx - 1, right, rect.y)];
            for (j, i, px, py) in corners {
                let cell = j * case.nx + i;
                let (x, y) = geo.lonlat_to_pixel(lat[cell] as f64, lon[cell] as f64).unwrap_or((f64::NAN, f64::NAN));
                if !((x - px as f64).abs() <= 2.0 && (y - py as f64).abs() <= 2.0) {
                    failures.push(format!("{}: {name}: grid corner ({j}, {i}) at ({x:.1}, {y:.1}), frame corner ({px}, {py})",
                                          case.name));
                }
            }
            if name.starts_with("ens_paintball") {
                continue; // contours only: no fill to measure
            }
            // The field fills the frame: no part of the domain erased (basemap lines cross it).
            let colour = most_common(&image, rect.x, rect.y, rect.width, rect.height);
            let filled = (rect.y..rect.y + rect.height)
                .flat_map(|y| (rect.x..rect.x + rect.width).map(move |x| (x, y)))
                .filter(|&(x, y)| image.get_pixel(x, y).0 == colour)
                .count() as f64 / (rect.width * rect.height) as f64;
            if filled < 0.85 {
                failures.push(format!("{}: {name}: the field fills {:.0} % of the frame", case.name, 100.0 * filled));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{} failure(s):\n{}", failures.len(), failures.join("\n"));
}
