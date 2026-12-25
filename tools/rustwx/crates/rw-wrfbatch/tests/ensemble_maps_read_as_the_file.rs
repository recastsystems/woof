//! Chance, paintball and spaghetti maps say what their file holds: read off the finished pictures of
//! `rw_wrfbatch --ensemble-products`.
//!
//! THE BREAKAGES THESE CLOSE (science check of a finished 10-member 3 km run, 23 Dec 2026):
//! - a storm only one member had was missing from the chance map (112 of 228 separate 40 dBZ areas; 11 of 217 maps with
//!   a chance on them drawn empty), and one member of 12 or 16 was on no map at all;
//! - a chance in the upper half of a class wore the colour of the class above (3 of 8 read as 40 to 50 %), and 100 % a
//!   colour the bar did not have;
//! - the spaghetti map was the paintball map under another title, its lines on the cells' edges and not where the
//!   member's own values cross the limit;
//! - a paintball map with no line looked alike when no member reached the limit and when every member did;
//! - nothing showed where a set whose members do not cover the map alike has no value.
//!
//! The grids lie over the open Atlantic, so no coast or border is on the pictures. `ENSEMBLE_MAPS_PROGRAM=<rw_wrfbatch>`
//! reads another program's pictures: the 3.0.20 one fails every test here.

use std::path::{Path, PathBuf};
use std::process::Command;

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rustwx_render::{PanelGeoReference, ResolvedProjection};

mod support;
use support::Scratch;

const NY: usize = 90;
const NX: usize = 120;
const DX: f64 = 3000.0;

fn cone() -> ResolvedProjection {
    ResolvedProjection::LambertConformal {
        standard_parallel_1_deg: 32.0,
        standard_parallel_2_deg: 32.0,
        central_meridian_deg: -60.0,
        reference_latitude_deg: 32.0,
    }
}

/// Latitude and longitude at a place of the grid, in cells from the middle of its south-west one.
fn place(j: f64, i: f64) -> (f64, f64) {
    let centre = cone().project(32.0, -60.0);
    cone().unproject(centre.0 + (i - (NX - 1) as f64 / 2.0) * DX, centre.1 + (j - (NY - 1) as f64 / 2.0) * DX)
        .expect("a point of the grid")
}

/// An aggregate of composite reflectivity with one limit, 40 dBZ, from each member's value at each cell. `stacked`: with
/// the members' own values, as the file a run's maps are drawn from has them and the public one does not.
fn aggregate(path: &Path, members: usize, stacked: bool, value: impl Fn(usize, usize, usize) -> f32) {
    let mut schema = Schema::new(NcFormat::Cdf5);
    let text = |words: &str| AttrValue::Text(words.into());
    schema.put_global_attr("ensemble_contract", text("gpuwm-resident-ensemble-products.v1")).unwrap();
    schema.put_global_attr("probability_scale", text("fraction")).unwrap();
    schema.put_global_attr("ensemble_members", AttrValue::Ints(vec![members as i32])).unwrap();
    schema.put_global_attr("valid_time", text("2026-12-23_00:00:00")).unwrap();
    let y = schema.def_dim("south_north", NY, false).unwrap();
    let x = schema.def_dim("west_east", NX, false).unwrap();
    let t = schema.def_dim("refl_threshold", 1, false).unwrap();
    let w = schema.def_dim("refl_member_word", 1, false).unwrap();
    let m = schema.def_dim("refl_member", members, false).unwrap();
    let mut plane = |name: &str, units: &str, dims: &[usize], kind| {
        let v = schema.def_var(name, kind, dims).unwrap();
        if !units.is_empty() { schema.put_var_attr(v, "units", AttrValue::Text(units.into())).unwrap(); }
        v
    };
    let xlat = plane("XLAT", "", &[y, x], NcType::Float);
    let xlong = plane("XLONG", "", &[y, x], NcType::Float);
    let mean = plane("refl_mean", "dBZ", &[y, x], NcType::Float);
    let count = plane("refl_finite_count", "members", &[y, x], NcType::Float);
    let limits = plane("refl_thresholds", "dBZ", &[t], NcType::Float);
    let chance = plane("refl_probability", "1", &[t, y, x], NcType::Float);
    let paint = plane("refl_paintball", "", &[t, w, y, x], NcType::UInt64);
    let stack = stacked.then(|| plane("refl_members", "dBZ", &[m, y, x], NcType::Float));
    schema.put_var_attr(chance, "comparison", AttrValue::Text("ge".into())).unwrap();
    let cells: Vec<(usize, usize)> = (0..NY).flat_map(|j| (0..NX).map(move |i| (j, i))).collect();
    let values: Vec<f32> = (0..members).flat_map(|k| cells.iter().map(move |&(j, i)| (k, j, i)))
        .map(|(k, j, i)| value(k, j, i)).collect();
    let of = |k: usize, cell: usize| values[k * NY * NX + cell];
    let each = |f: &dyn Fn(usize) -> f32| (0..NY * NX).map(f).collect::<Vec<f32>>();
    let whole = |cell: usize| (0..members).all(|k| of(k, cell).is_finite());
    let hits = |cell: usize| (0..members).filter(|&k| of(k, cell) >= 40.0).count() as f32;
    let places: Vec<(f64, f64)> = cells.iter().map(|&(j, i)| place(j as f64, i as f64)).collect();
    let mut writer = NcWriter::create(path, schema).unwrap();
    let mut put = |var, data: &[f32]| writer.write_var(var, VarData::F32(data)).unwrap();
    put(xlat, &places.iter().map(|p| p.0 as f32).collect::<Vec<_>>());
    put(xlong, &places.iter().map(|p| p.1 as f32).collect::<Vec<_>>());
    put(mean, &each(&|cell| if whole(cell) { (0..members).map(|k| of(k, cell)).sum::<f32>() / members as f32 } else { f32::NAN }));
    put(count, &each(&|cell| (0..members).filter(|&k| of(k, cell).is_finite()).count() as f32));
    put(limits, &[40.0]);
    put(chance, &each(&|cell| if whole(cell) { hits(cell) / members as f32 } else { f32::NAN }));
    if let Some(stack) = stack { put(stack, &values); }
    let words: Vec<u64> = (0..NY * NX)
        .map(|cell| (0..members).filter(|&k| of(k, cell) >= 40.0).fold(0, |word, k| word | 1u64 << k)).collect();
    writer.write_var(paint, VarData::U64(&words)).unwrap();
    writer.finish().unwrap();
}

struct Picture {
    image: image::RgbaImage,
    geo: PanelGeoReference,
}

impl Picture {
    fn at(&self, x: u32, y: u32) -> [u8; 3] {
        let p = self.image.get_pixel(x, y).0;
        [p[0], p[1], p[2]]
    }
    /// The picture point of a place of the grid (cells from the middle of the south-west one).
    fn point(&self, j: f64, i: f64) -> (f64, f64) {
        let (lat, lon) = place(j, i);
        self.geo.lonlat_to_pixel(lat, lon).expect("a point of the map")
    }
    fn cell(&self, j: usize, i: usize) -> [u8; 3] {
        let (x, y) = self.point(j as f64, i as f64);
        self.at(x as u32, y as u32)
    }
    /// The colour the most of the map has: its ground.
    fn ground(&self) -> [u8; 3] {
        let r = self.geo.plot_rect_px;
        let mut counts = std::collections::HashMap::new();
        for y in r.y + 5..r.y + r.height - 5 {
            for x in r.x + 5..r.x + r.width - 5 { *counts.entry(self.at(x, y)).or_insert(0usize) += 1; }
        }
        counts.into_iter().max_by_key(|(_, n)| *n).unwrap().0
    }
    /// The colours of the bar's `classes` boxes, read in their middles: under a wide map, beside one that is not.
    fn bar(&self, classes: usize) -> Vec<[u8; 3]> {
        let r = self.geo.plot_rect_px;
        let dark = |x: u32, y: u32| self.at(x, y).iter().map(|&c| u32::from(c)).sum::<u32>() < 260;
        let part = |k: usize, length: u32| ((k as f64 + 0.5) / classes as f64 * f64::from(length)) as u32;
        let row = (r.y + r.height + 4..self.image.height() - 3)
            .find(|&y| (r.x..r.x + r.width).filter(|&x| dark(x, y)).count() * 10 > r.width as usize * 6);
        let column = (r.x + r.width + 4..self.image.width() - 3)
            .find(|&x| (r.y..r.y + r.height).filter(|&y| dark(x, y)).count() * 10 > r.height as usize * 6);
        match (row, column) {
            (Some(row), _) => (0..classes).map(|k| self.at(r.x + part(k, r.width), row + 7)).collect(),
            (None, Some(column)) => (0..classes).map(|k| self.at(column + 7, r.y + r.height - part(k, r.height))).collect(),
            (None, None) => panic!("no bar under the map or beside it"),
        }
    }
}

fn apart(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter().zip(b).map(|(p, q)| u32::from(p.abs_diff(q))).sum()
}

/// The maps of a file, by the first words of their names, and what the program said.
fn draw(input: &Path, products: &str) -> (Vec<(String, Picture)>, String) {
    let program = std::env::var_os("ENSEMBLE_MAPS_PROGRAM").map(PathBuf::from)
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_rw_wrfbatch").into());
    let output = Command::new(program).arg("--ensemble-products").arg(input)
        .arg("--out-dir").arg(input.with_extension("maps"))
        .args(["--domain", "d01", "--source-label", "test", "--fields", "refl", "--products", products])
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("RUSTWX_RASTER_DEVICE", "cpu")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let maps = said.lines().filter_map(|line| line.strip_prefix("GEOREF\t")).map(|rest| {
        let (path, geo) = rest.split_once('\t').unwrap();
        let name = Path::new(path).file_name().unwrap().to_string_lossy().to_string();
        (name, Picture { image: image::open(path).unwrap().to_rgba8(), geo: serde_json::from_str(geo).unwrap() })
    }).collect();
    (maps, said)
}

fn named<'a>(maps: &'a [(String, Picture)], start: &str) -> &'a Picture {
    &maps.iter().find(|(name, _)| name.starts_with(start)).unwrap_or_else(|| panic!("no {start} map")).1
}

#[test]
fn every_chance_is_on_the_map_in_the_colour_its_class_has_on_the_bar() {
    let scratch = Scratch::new("rw-ensemble-reads", "chance");
    for members in [8usize, 10, 12, 16] {
        // One patch of 5 x 5 cells for each count of members, in rows of eight, and one cell that one member alone has.
        let patch = |j: usize, i: usize| -> usize {
            if (j, i) == (80, 100) { return 1; }
            let (row, column) = (j / 14, i / 14);
            let k = row * 8 + column + 1;
            if column < 8 && k <= members && (4..9).contains(&(j % 14)) && (4..9).contains(&(i % 14)) { k } else { 0 }
        };
        let input = scratch.path().join(format!("chance-{members}.nc"));
        aggregate(&input, members, false, |k, j, i| if k < patch(j, i) { 45.0 } else { 5.0 });
        let (maps, _) = draw(&input, "prob");
        let map = named(&maps, "ens_prob_refl_ge_40");
        let (bar, ground) = (map.bar(10), map.ground());
        for k in 1..=members {
            let (row, column) = ((k - 1) / 8, (k - 1) % 8);
            let class = (10 * k / members).min(9);
            let colour = map.cell(row * 14 + 6, column * 14 + 6);
            assert!(apart(colour, bar[class]) <= 3,
                    "{k} of {members}: the map has {colour:?}, its class ({}0 %) {:?} on the bar {bar:?}", class, bar[class]);
        }
        // The one cell one member alone has: there, and in its class's colour out to its corners.
        assert!(apart(map.cell(80, 100), ground) > 60, "the one cell one member of {members} has is not on the map");
        for (dj, di) in [(0.0, 0.0), (-0.38, -0.38), (-0.38, 0.38), (0.38, -0.38), (0.38, 0.38)] {
            let (x, y) = map.point(80.0 + dj, 100.0 + di);
            let colour = map.at(x as u32, y as u32);
            assert!(apart(colour, bar[10 / members]) <= 3, "one of {members}, {dj}, {di} from the cell's middle: {colour:?}, its class {:?}", bar[10 / members]);
        }
    }
}

#[test]
fn a_spaghetti_line_lies_where_the_members_own_values_cross_the_limit() {
    let scratch = Scratch::new("rw-ensemble-reads", "spaghetti");
    // Member 1 crosses 40 dBZ going east at 30.05 cells, member 2 at 80.05: the cells' edges are at 30.5 and 80.5.
    let crossings = [30.05f64, 80.05];
    let value = |k: usize, _: usize, i: usize| (40.0 + 0.5 * (i as f64 - crossings[k])) as f32;
    let input = scratch.path().join("lines.nc");
    aggregate(&input, 2, true, value);
    let (maps, _) = draw(&input, "paintball,spaghetti");
    let map = named(&maps, "ens_spaghetti_refl_ge_40");
    let ground = map.ground();
    for (member, crossing) in crossings.into_iter().enumerate() {
        for row in [20.0, 45.0, 70.0] {
            let (x, y) = map.point(row, crossing);
            let inked: Vec<u32> = (x as u32 - 12..x as u32 + 12).filter(|&at| apart(map.at(at, y as u32), ground) > 90).collect();
            assert!(!inked.is_empty(), "member {} has no line at row {row}", member + 1);
            let middle = inked.iter().map(|&at| f64::from(at) + 0.5).sum::<f64>() / inked.len() as f64;
            assert!((middle - x).abs() <= 1.0, "member {}: the line is at {middle:.1}, its values cross at {x:.1}", member + 1);
        }
    }
    // Without the members' values (the public file) there is no such line to draw, and the program says so.
    let public = scratch.path().join("public.nc");
    aggregate(&public, 2, false, value);
    let (maps, said) = draw(&public, "paintball,spaghetti");
    assert!(maps.iter().all(|(name, _)| name.starts_with("ens_paintball")), "{said}");
    assert!(said.contains("NOT_DRAWN\tens_spaghetti_refl"), "{said}");
}

#[test]
fn a_paintball_with_no_line_says_whether_no_member_or_every_member_reaches_the_limit() {
    let scratch = Scratch::new("rw-ensemble-reads", "empty");
    let pictures: Vec<image::RgbaImage> = [("none", 5.0f32), ("all", 45.0)].into_iter().map(|(name, level)| {
        let input = scratch.path().join(format!("{name}.nc"));
        aggregate(&input, 10, true, |_, _, _| level);
        let (mut maps, _) = draw(&input, "paintball");
        maps.remove(0).1.image
    }).collect();
    let differ = pictures[0].pixels().zip(pictures[1].pixels()).filter(|(a, b)| a != b).count();
    assert!(differ > 200, "the two maps differ in {differ} points");
}

#[test]
fn a_spaghetti_map_without_a_line_says_why() {
    let scratch = Scratch::new("rw-ensemble-reads", "no-line");
    // The first 3 or 6 of 10 members over the limit everywhere, the others nowhere: no line crosses either map.
    let pictures: Vec<Picture> = [3usize, 6].into_iter().map(|over| {
        let input = scratch.path().join(format!("{over}.nc"));
        aggregate(&input, 10, true, |k, _, _| if k < over { 45.0 } else { 5.0 });
        let (mut maps, _) = draw(&input, "spaghetti");
        maps.remove(0).1
    }).collect();
    let r = pictures[0].geo.plot_rect_px;
    let differ = (r.y + 5..r.y + r.height - 5).flat_map(|y| (r.x + 5..r.x + r.width - 5).map(move |x| (x, y)))
        .filter(|&(x, y)| pictures[0].at(x, y) != pictures[1].at(x, y)).count();
    assert!(differ > 20, "the two maps differ in {differ} points: neither says how many members are over the limit");
}

#[test]
fn the_edge_of_the_area_every_member_covers_is_on_the_map() {
    let scratch = Scratch::new("rw-ensemble-reads", "mixed");
    let input = scratch.path().join("mixed.nc");
    // Member 3 has no value west of cell 40; one storm in the east.
    aggregate(&input, 10, true, |k, j, i| {
        if k == 2 && i < 40 { f32::NAN } else if (30..50).contains(&j) && (80..100).contains(&i) { 45.0 } else { 5.0 }
    });
    let (maps, _) = draw(&input, "prob,paintball");
    for name in ["ens_prob_refl_ge_40"] {
        let map = named(&maps, name);
        let ground = map.ground();
        for row in [15.0, 45.0, 75.0] {
            let (x, y) = map.point(row, 39.5);
            let inked = (x as u32 - 6..x as u32 + 6).filter(|&at| apart(map.at(at, y as u32), ground) > 90).count();
            assert!((1..=4).contains(&inked), "{name}: {inked} points of a line at the edge of the common area, row {row}");
            let (x, _) = map.point(row, 20.0);
            assert_eq!(map.at(x as u32, y as u32), ground, "{name}: a colour where member 3 has no value");
        }
    }
}
