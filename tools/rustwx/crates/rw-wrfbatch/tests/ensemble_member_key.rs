//! A paintball or spaghetti map's member key is drawn beside the map, never over it, and every label is there,
//! apart from the others and readable.
//!
//! THE BREAKAGE THIS CLOSES (a 10-member HRRR ensemble, 14 Dec 2026): once the ensemble maps
//! were drawn on the control map's canvas (d01 968 x 796 with its map box at (16, 76), 854 x 704; d02 978 x 786, box
//! 864 x 694), the key "Member 1" .. "Member 10", each in its member colour, sat inside the map frame at its top
//! right, over the members' outlines, while the legend column beside the frame stood empty.
//!
//! Each label stands after a piece of its member's line, in that line's own colour (a science check, 23 Dec 2026: the
//! names were set in darkened colours, nearer to other members' lines than to their own).
//!
//! Each case writes an aggregate on a grid of the run's own shape cut from HRRR's cone (d01 172 x 142 at 3 km, d02
//! 456 x 366 at 1 km) with 10, 16 or 30 members, each outlining its own echoes, and draws its mean, paintball and
//! spaghetti maps with `rw_wrfbatch --ensemble-products` as the site does (no size given). One case is drawn at the
//! 1000 x 700 a family sheet names. Every case is drawn twice: labelled "Member 1" .. "Member N", then with each
//! digit of each label changed (1 to 0, any other to 1: "Member 0", "Member 01", "Member 00"). Digits are set in
//! cells of one width, so the two keys are laid out alike and differ only at each label's own digits, over their
//! whole height: one row of changed pixels per label, at that label's place. Then, on each paintball and spaghetti
//! map:
//! - no changed pixel is inside the map box (the georef's plot_rect), so no label covers the map;
//! - the changed pixels stand in exactly N separate rows, one per label, each at least 6 px tall (a digit of the
//!   smallest key type), and none touches the canvas's edge, so every label is there, apart and whole;
//! - the map box is the mean map's: the same box on the site's planned canvas, and the same size at a size a sheet
//!   names (where the fixed canvas's centring pass places each picture's inked columns, so a map can sit a few pixels
//!   apart from its neighbour across the canvas).
//!
//! Before the fix every label's digits changed pixels inside the map box, at its top right.
//! `ENSEMBLE_MEMBER_KEY_KEEP=<dir>` keeps the first drawing of each case there, to be looked at.

use std::path::{Path, PathBuf};
use std::process::Command;

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rustwx_render::{PanelGeoReference, ResolvedProjection};

mod support;
use support::Scratch;

struct Case {
    name: &'static str,
    centre: (f64, f64),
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

/// The run's two domains: d01 172 x 142 at 3 km and d02 456 x 366 at 1 km, cut from HRRR's cone over central Florida.
fn cases() -> Vec<Case> {
    vec![
        Case { name: "d01", centre: (28.3, -81.55), dx_m: 3000.0, ny: 142, nx: 172 },
        Case { name: "d02", centre: (28.3, -81.5), dx_m: 1000.0, ny: 366, nx: 456 },
    ]
}

fn grid(case: &Case) -> (Vec<f32>, Vec<f32>) {
    let centre = hrrr().project(case.centre.0, case.centre.1);
    let south_west = (centre.0 - (case.nx - 1) as f64 / 2.0 * case.dx_m, centre.1 - (case.ny - 1) as f64 / 2.0 * case.dx_m);
    let (mut lat, mut lon) = (Vec::new(), Vec::new());
    for j in 0..case.ny {
        for i in 0..case.nx {
            let (la, lo) = hrrr()
                .unproject(south_west.0 + i as f64 * case.dx_m, south_west.1 + j as f64 * case.dx_m)
                .expect("a point of the grid");
            lat.push(la as f32);
            lon.push(lo as f32);
        }
    }
    (lat, lon)
}

/// A resident-ensemble aggregate of composite reflectivity with no MAP_PROJ, `labels` as its member labels, and a
/// 35 dBZ paintball in which each member outlines two echoes of its own across the domain, with the members' own values,
/// which a spaghetti map draws its lines from.
fn aggregate(path: &Path, case: &Case, lat: &[f32], lon: &[f32], labels: &[String]) {
    let (ny, nx, members) = (case.ny, case.nx, labels.len());
    let mut schema = Schema::new(NcFormat::Cdf5);
    schema.put_global_attr("ensemble_contract", AttrValue::Text("gpuwm-resident-ensemble-products.v1".into())).unwrap();
    schema.put_global_attr("probability_scale", AttrValue::Text("fraction".into())).unwrap();
    schema.put_global_attr("ensemble_members", AttrValue::Ints(vec![members as i32])).unwrap();
    schema.put_global_attr("valid_time", AttrValue::Text("2026-12-14_18:00:00".into())).unwrap();
    schema.put_global_attr("member_labels", AttrValue::Text(serde_json::to_string(labels).unwrap())).unwrap();
    let y = schema.def_dim("south_north", ny, false).unwrap();
    let x = schema.def_dim("west_east", nx, false).unwrap();
    let t = schema.def_dim("refl_threshold", 1, false).unwrap();
    let w = schema.def_dim("refl_member_word", 1, false).unwrap();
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
    let m = schema.def_dim("refl_member", members, false).unwrap();
    let stack = schema.def_var("refl_members", NcType::Float, &[m, y, x]).unwrap();
    schema.put_var_attr(stack, "units", AttrValue::Text("dBZ".into())).unwrap();
    let mut writer = NcWriter::create(path, schema).unwrap();
    writer.write_var(xlat, VarData::F32(lat)).unwrap();
    writer.write_var(xlong, VarData::F32(lon)).unwrap();
    let cells = ny * nx;
    // Member m's echoes: two discs a tenth of the domain across, placed along the diagonals by member.
    let mut words = vec![0u64; cells];
    for m in 0..members {
        let f = (m as f64 + 0.5) / members as f64;
        for (cy, cx) in [(0.15 + 0.7 * f, 0.15 + 0.7 * f), (0.85 - 0.7 * f, 0.2 + 0.6 * f)] {
            let r = 0.06 * nx.min(ny) as f64 + 2.0;
            for j in 0..ny {
                for i in 0..nx {
                    if (j as f64 - cy * ny as f64).hypot(i as f64 - cx * nx as f64) <= r {
                        words[j * nx + i] |= 1u64 << m;
                    }
                }
            }
        }
    }
    let count = |word: u64| word.count_ones() as f32;
    for (k, v) in planes.iter().enumerate() {
        let values: Vec<f32> = match k {
            0 => words.iter().map(|&wd| 10.0 + 30.0 * count(wd) / members as f32).collect(),
            1 => vec![5.0; cells],
            2 => vec![10.0; cells],
            3 => words.iter().map(|&wd| if wd != 0 { 45.0 } else { 20.0 }).collect(),
            _ => vec![members as f32; cells],
        };
        writer.write_var(*v, VarData::F32(&values)).unwrap();
    }
    writer.write_var(thresholds, VarData::F32(&[35.0])).unwrap();
    let probability_values: Vec<f32> = words.iter().map(|&wd| count(wd) / members as f32).collect();
    writer.write_var(probability, VarData::F32(&probability_values)).unwrap();
    writer.write_var(paintball, VarData::U64(&words)).unwrap();
    let stacked: Vec<f32> = (0..members)
        .flat_map(|m| words.iter().map(move |&wd| if wd >> m & 1 == 1 { 45.0 } else { 20.0 })).collect();
    writer.write_var(stack, VarData::F32(&stacked)).unwrap();
    writer.finish().unwrap();
}

/// The `RENDERED` paths of a drawing and their georefs.
fn drawn(stdout: &str) -> Vec<(PathBuf, Option<PanelGeoReference>)> {
    stdout.lines().filter_map(|line| line.strip_prefix("RENDERED\t")).map(PathBuf::from).map(|path| {
        let geo = stdout.lines().filter_map(|line| line.strip_prefix("GEOREF\t"))
            .find_map(|rest| rest.split_once('\t').filter(|(p, _)| Path::new(p) == path).map(|(_, json)| json))
            .map(|json| serde_json::from_str::<PanelGeoReference>(json).unwrap());
        (path, geo)
    }).collect()
}

fn draw(input: &Path, out: &Path, domain: &str, size: Option<(u32, u32)>) -> Vec<(PathBuf, Option<PanelGeoReference>)> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"));
    command.arg("--ensemble-products").arg(input).arg("--out-dir").arg(out)
        .args(["--domain", domain, "--source-label", "test", "--fields", "refl", "--products", "mean,paintball,spaghetti"])
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RUSTWX_RASTER_DEVICE", "cpu");
    if let Some((width, height)) = size {
        command.args(["--width", &width.to_string(), "--height", &height.to_string()]);
    }
    let output = command.output().unwrap();
    assert!(output.status.success(), "{domain}: {}", String::from_utf8_lossy(&output.stderr));
    drawn(&String::from_utf8_lossy(&output.stdout))
}

fn map_named<'a>(maps: &'a [(PathBuf, Option<PanelGeoReference>)], family: &str) -> &'a (PathBuf, Option<PanelGeoReference>) {
    maps.iter().find(|(path, _)| path.file_name().unwrap().to_string_lossy().starts_with(family))
        .unwrap_or_else(|| panic!("no {family} map among {maps:?}"))
}

#[test]
fn every_member_key_label_is_beside_the_map_apart_and_whole() {
    let scratch = Scratch::new("rw-ensemble-member-key", "run");
    let keep = std::env::var_os("ENSEMBLE_MEMBER_KEY_KEEP").map(PathBuf::from);
    let mut failures = Vec::new();
    let mut runs: Vec<(&Case, usize, Option<(u32, u32)>)> = Vec::new();
    let all = cases();
    for case in &all {
        for members in [10, 16, 30] {
            runs.push((case, members, None));
        }
    }
    runs.push((&all[0], 16, Some((1000, 700))));
    let mut grids = std::collections::HashMap::new();
    for (case, members, size) in runs {
        let (lat, lon) = grids.entry(case.name).or_insert_with(|| grid(case)).clone();
        let tag = format!("{}-{members}m{}", case.name, size.map(|(w, h)| format!("-{w}x{h}")).unwrap_or_default());
        let dir = scratch.path().join(&tag);
        std::fs::create_dir_all(&dir).unwrap();
        let named: Vec<String> = (1..=members).map(|k| format!("Member {k}")).collect();
        let zeroed: Vec<String> = (1..=members)
            .map(|k| format!("Member {}", k.to_string().chars().map(|d| if d == '1' { '0' } else { '1' }).collect::<String>()))
            .collect();
        let mut drawings = Vec::new();
        for (which, labels) in [("named", &named), ("zeroed", &zeroed)] {
            let input = dir.join(format!("{which}.nc"));
            aggregate(&input, case, &lat, &lon, labels);
            drawings.push(draw(&input, &dir.join(which), case.name, size));
        }
        let mean_box = map_named(&drawings[0], "ens_mean_refl").1.as_ref().expect("the mean map's georef").plot_rect_px;
        for family in ["ens_paintball_refl_ge_35", "ens_spaghetti_refl_ge_35"] {
            let (named_png, named_geo) = map_named(&drawings[0], family);
            let (zeroed_png, _) = map_named(&drawings[1], family);
            if let Some(keep) = &keep {
                std::fs::create_dir_all(keep).unwrap();
                std::fs::copy(named_png, keep.join(format!("{tag}-{family}.png"))).unwrap();
            }
            let what = format!("{tag} {family}");
            let Some(geo) = named_geo else {
                failures.push(format!("{what}: no georef"));
                continue;
            };
            let r = geo.plot_rect_px;
            let same_box = if size.is_none() { r == mean_box }
                else { (r.y, r.width, r.height) == (mean_box.y, mean_box.width, mean_box.height) };
            if !same_box {
                failures.push(format!("{what}: map box {r:?}, the mean map's {mean_box:?}"));
            }
            let a = image::open(named_png).unwrap().to_rgba8();
            let b = image::open(zeroed_png).unwrap().to_rgba8();
            assert_eq!(a.dimensions(), b.dimensions(), "{what}");
            let (width, height) = a.dimensions();
            let changed = |x: u32, y: u32| {
                a.get_pixel(x, y).0.iter().zip(b.get_pixel(x, y).0.iter()).any(|(p, q)| p.abs_diff(*q) > 24)
            };
            let inside = |x: u32, y: u32| x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height;
            let (mut over_map, mut at_edge, mut rows) = (0usize, 0usize, Vec::new());
            let mut box_over: Option<(u32, u32, u32, u32)> = None;
            for y in 0..height {
                let mut row_changed = false;
                for x in 0..width {
                    if !changed(x, y) {
                        continue;
                    }
                    row_changed = true;
                    if inside(x, y) {
                        over_map += 1;
                        box_over = Some(box_over.map_or((x, y, x, y), |(l, t, rt, bt)| (l.min(x), t.min(y), rt.max(x), bt.max(y))));
                    }
                    if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
                        at_edge += 1;
                    }
                }
                rows.push(row_changed);
            }
            if over_map > 0 {
                failures.push(format!("{what}: {over_map} key pixel(s) inside the map box {r:?}, spanning {box_over:?}"));
            }
            // A piece of every member's own line stands in the key: a solid bar of its colour, which no outline two
            // pixels wide makes. (The recorded map box of a picture of a given size is wider than the drawn frame and
            // can hold the key, so it is not asked where the bar is.)
            for member in 1..=members {
                let line = rustwx_ensemble::member_color(member as u32);
                let wanted = [1, 3, 5].map(|at| u8::from_str_radix(&line[at..at + 2], 16).unwrap());
                let own = |x: u32, y: u32| a.get_pixel(x, y).0[..3] == wanted;
                let bar = (0..height - 2).any(|y| (0..width - 7)
                    .any(|x| own(x, y) && (y..y + 3).all(|v| (x..x + 8).all(|u| own(u, v)))));
                if !bar {
                    failures.push(format!("{what}: no piece of member {member}'s line, {line}, in the key"));
                }
            }
            if at_edge > 0 {
                failures.push(format!("{what}: {at_edge} key pixel(s) on the canvas's edge: a label is cut"));
            }
            // The labels' rows: runs of rows with a changed pixel, a gap of up to 2 rows (where two digits' strokes
            // happen to match) inside one run.
            let mut bands: Vec<(u32, u32)> = Vec::new();
            for (y, &on) in rows.iter().enumerate() {
                let y = y as u32;
                if !on {
                    continue;
                }
                match bands.last_mut() {
                    Some((_, end)) if *end + 3 >= y => *end = y,
                    _ => bands.push((y, y)),
                }
            }
            if bands.len() != members {
                failures.push(format!("{what}: the key's labels stand in {} separate row(s), not {members}: {bands:?}",
                                      bands.len()));
            }
            let short: Vec<_> = bands.iter().filter(|(top, bottom)| bottom - top + 1 < 6).collect();
            if !short.is_empty() {
                failures.push(format!("{what}: label row(s) under 6 px tall: {short:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{} failure(s):\n{}", failures.len(), failures.join("\n"));
}
