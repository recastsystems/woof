//! The N-panel comparison sheet through the real `rw_compare` binary: any
//! number of labelled model panels beside the references in a caller-given
//! column order, the model panel identical to the panel the two-input sheet
//! draws for the same file, ensemble reductions, rows and refusals.

mod stored_plane_fixture;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use chrono::NaiveDate;
use serde_json::Value;
use wx_core::grib2::writer::{Grib2Writer, MessageBuilder, PackingMethod};
use wx_core::grib2::{GridDefinition, ProductDefinition};

mod support;
use support::Scratch;

const WIDTH: u32 = 480;
const HEIGHT: u32 = 360;

/// An instantaneous surface DSWRF message at `hour`.
fn flux_message(hour: u32, value: f64) -> MessageBuilder {
    let grid = GridDefinition {
        template: 0,
        nx: stored_plane_fixture::NX as u32,
        ny: stored_plane_fixture::NY as u32,
        lat1: 36.0,
        lon1: -98.0,
        lat2: 36.0 + 0.05 * (stored_plane_fixture::NY - 1) as f64,
        lon2: -98.0 + 0.05 * (stored_plane_fixture::NX - 1) as f64,
        dx: 0.05,
        dy: 0.05,
        scan_mode: 0x40,
        ..Default::default()
    };
    MessageBuilder::new(0, vec![value; stored_plane_fixture::NX * stored_plane_fixture::NY])
        .center(7, 0)
        .reference_time(NaiveDate::from_ymd_opt(2026, 8, 19).unwrap().and_hms_opt(0, 0, 0).unwrap())
        .grid(grid)
        .product(ProductDefinition {
            template: 0,
            parameter_category: 4,
            parameter_number: 7,
            time_range_unit: 1,
            forecast_time: hour,
            level_type: 1,
            level_value: 0.0,
            ..Default::default()
        })
        .packing(PackingMethod::Simple { bits_per_value: 20 })
}

/// A reference directory holding the 00Z cycle's f01 and f02 files.
fn reference_dir(root: &Path) -> PathBuf {
    let dir = root.join("reference");
    std::fs::create_dir_all(&dir).unwrap();
    for lead in [1u32, 2] {
        let bytes = Grib2Writer::new()
            .add_message(flux_message(1, 510.0))
            .add_message(flux_message(2, 480.0))
            .to_bytes()
            .unwrap();
        std::fs::write(dir.join(format!("hrrr.t00z.wrfsfcf{lead:02}.grib2")), bytes).unwrap();
    }
    dir
}

/// A shortwave frame at `lead_seconds` with a constant flux, in its own
/// directory so two members at one valid time keep their own file names.
fn frame(root: &Path, member: &str, lead_seconds: i64, flux: f32) -> PathBuf {
    let dir = root.join(member);
    std::fs::create_dir_all(&dir).unwrap();
    stored_plane_fixture::write_regular_shortwave_frame(&dir, lead_seconds, flux)
}

fn rw_compare(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rw_compare"))
        .args(args)
        .env("RAYON_NUM_THREADS", "2")
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap()
}

fn base(root: &Path, tag: &str) -> Vec<String> {
    [
        "--store-root", root.join(format!("store-{tag}")).to_str().unwrap(),
        "--out-dir", root.join(format!("png-{tag}")).to_str().unwrap(),
        "--products", "swdown", "--offline", "--layout", "flat",
        "--width", &WIDTH.to_string(), "--height", &HEIGHT.to_string(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

fn rendered(output: &Output) -> PathBuf {
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let line = stdout
        .lines()
        .find(|line| line.starts_with("RENDERED\tswdown\t"))
        .unwrap_or_else(|| panic!("no RENDERED line: {stdout}"));
    PathBuf::from(line.split('\t').last().unwrap())
}

/// The height of each panel cell of a sheet `height` rows tall with `rows` rows of panels.
///
/// Since 3.0.16 a panel whose header its rows would cut is drawn with the header laid out whole, on a canvas taller
/// than the WIDTH x HEIGHT asked for by the rows that takes, and every cell of its sheet is as tall as its tallest
/// panel, each panel standing at its cell's bottom (compare::compose_sheet_rows). The sheet is the header band, the
/// cells and the gutters exactly: the cell height divides what they leave, and it is never less than HEIGHT.
fn cell_height(height: u32, rows: u32) -> u32 {
    let metrics = rw_wrfbatch::compare::sheet_metrics(WIDTH);
    let cells = height - metrics.header_height - (rows - 1) * metrics.gap;
    assert_eq!(cells % rows, 0, "a sheet {height} rows tall does not hold {rows} rows of one cell height");
    assert!(cells / rows >= HEIGHT, "a cell {} rows tall is shorter than the panel asked for", cells / rows);
    cells / rows
}

/// Panel `(row, column)` of a sheet of `rows` rows of panels, its whole cell, cut at the composition's own origin.
fn panel(sheet: &image::RgbaImage, rows: u32, row: u32, column: u32) -> image::RgbaImage {
    let height = cell_height(sheet.height(), rows);
    let (x, y) = rw_wrfbatch::compare::sheet_panel_origin(row, column, WIDTH, height);
    image::imageops::crop_imm(sheet, x, y, WIDTH, height).to_image()
}

/// The bottom `rows` rows of a panel's cell: the panel stands at its cell's bottom, so these are its own rows
/// (and, over a shorter panel, its own background) whatever the cell height of the sheet it is in.
fn bottom(cell: &image::RgbaImage, rows: u32) -> image::RgbaImage {
    image::imageops::crop_imm(cell, 0, cell.height() - rows, cell.width(), rows).to_image()
}

#[test]
fn a_file_panel_is_the_panel_the_two_input_sheet_draws_for_that_file() {
    let scratch = Scratch::new("rw-compare-panels", "identity");
    let refs = reference_dir(&scratch.0);
    let a = frame(&scratch.0, "a", 3600, 535.0);
    let b = frame(&scratch.0, "b", 3600, 600.0);

    // The existing two-input invocation: run | HRRR | run minus HRRR.
    let mut old = base(&scratch.0, "old");
    old.extend(["--reference", "hrrr", "--reference-dir", refs.to_str().unwrap(), "--run-label", "Member A"].map(String::from));
    old.push(a.to_str().unwrap().to_string());
    let old_sheet = image::open(rendered(&rw_compare(&old))).unwrap().to_rgba8();

    // The N-panel sheet: HRRR first, then the two members.
    let mut new = base(&scratch.0, "new");
    new.extend(["--reference", "hrrr", "--reference-dir", refs.to_str().unwrap(), "--order", "hrrr,1,2", "--sheet-name", "three"].map(String::from));
    new.extend(["--panel".to_string(), format!("Member A={}", a.display())]);
    new.extend(["--panel".to_string(), format!("Member B={}", b.display())]);
    let path = rendered(&rw_compare(&new));
    assert_eq!(path.file_name().unwrap(), "three.png");
    let sheet = image::open(&path).unwrap().to_rgba8();
    let metrics = rw_wrfbatch::compare::sheet_metrics(WIDTH);
    assert_eq!(sheet.width(), 3 * WIDTH + 2 * metrics.gap);
    // The member A panel, as tall in both sheets, stands at the bottom of a cell as tall as each sheet's tallest.
    let shared = cell_height(sheet.height(), 1).min(cell_height(old_sheet.height(), 1));
    assert!(bottom(&panel(&sheet, 1, 0, 1), shared) == bottom(&panel(&old_sheet, 1, 0, 0), shared),
            "the member A panel is not the two-input sheet's run panel");
    assert!(panel(&sheet, 1, 0, 1) != panel(&sheet, 1, 0, 2), "two members with different planes drew alike");

    let receipt: Value = serde_json::from_slice(&std::fs::read(path.with_extension("json")).unwrap()).unwrap();
    assert_eq!(receipt["schema"], "gpuwm.compare-sheet.v3");
    assert_eq!(receipt["order"], serde_json::json!(["hrrr", "1", "2"]));
    let columns = receipt["rows"][0]["columns"].as_array().unwrap();
    assert_eq!(columns[0]["name"], "hrrr");
    assert_eq!(columns[1]["label"], "Member A");
    assert_eq!(columns[2]["label"], "Member B");
    assert_eq!(columns[1]["kind"], "model");
    assert_eq!(columns[2]["op"], "field");
}

#[test]
fn reductions_rows_and_model_only_sheets() {
    let scratch = Scratch::new("rw-compare-panels", "reductions");
    let refs = reference_dir(&scratch.0);
    let members: Vec<PathBuf> = [("m0", 500.0f32), ("m1", 600.0), ("m2", 700.0)]
        .iter()
        .map(|(name, flux)| frame(&scratch.0, name, 3600, *flux))
        .collect();
    let mean_file = frame(&scratch.0, "mean", 3600, 600.0);
    let list = members.iter().map(|m| m.display().to_string()).collect::<Vec<_>>().join(",");

    // An ensemble mean of 500, 600, 700 is the 600 member's map; only the
    // panel's left subtitle (which names the reduction) may differ.
    let mut args = base(&scratch.0, "mean");
    args.extend(["--sheet-name", "mean"].map(String::from));
    args.extend(["--panel".to_string(), format!("X=mean:{list}")]);
    args.extend(["--panel".to_string(), format!("X={}", mean_file.display())]);
    args.extend(["--panel".to_string(), format!("X=max:{list}")]);
    args.extend(["--panel".to_string(), format!("X=pmm:{list}")]);
    let sheet = image::open(rendered(&rw_compare(&args))).unwrap().to_rgba8();
    // The rows under the header: the bottom three quarters of the panel asked for, at its cell's bottom.
    let body = |cell: &image::RgbaImage| bottom(cell, HEIGHT - HEIGHT / 4);
    assert!(body(&panel(&sheet, 1, 0, 0)) == body(&panel(&sheet, 1, 0, 1)), "the mean of 500, 600, 700 is not drawn as 600");
    assert!(body(&panel(&sheet, 1, 0, 2)) != body(&panel(&sheet, 1, 0, 1)), "the maximum drew as the mean");

    // Two rows, one per valid time, each with its own reference lead.
    let late: Vec<PathBuf> = ["n0", "n1"].iter().map(|name| frame(&scratch.0, name, 7200, 650.0)).collect();
    let mut rows = base(&scratch.0, "rows");
    rows.extend(["--reference", "hrrr", "--reference-dir", refs.to_str().unwrap(), "--sheet-name", "rows"].map(String::from));
    rows.extend(["--panel".to_string(), format!("member={}", members[0].display())]);
    rows.extend(["--panel".to_string(), format!("mean=mean:{},{}", members[0].display(), members[1].display())]);
    rows.push("--row".to_string());
    rows.extend(["--panel".to_string(), format!("member={}", late[0].display())]);
    rows.extend(["--panel".to_string(), format!("mean=mean:{},{}", late[0].display(), late[1].display())]);
    let path = rendered(&rw_compare(&rows));
    let metrics = rw_wrfbatch::compare::sheet_metrics(WIDTH);
    let (width, height) = image::image_dimensions(&path).unwrap();
    assert_eq!(width, 3 * WIDTH + 2 * metrics.gap);
    cell_height(height, 2);
    let receipt: Value = serde_json::from_slice(&std::fs::read(path.with_extension("json")).unwrap()).unwrap();
    assert_eq!(receipt["rows"][0]["columns"][2]["forecast_hour"], 1);
    assert_eq!(receipt["rows"][1]["columns"][2]["forecast_hour"], 2);

    // No reference at all: model panels compared with each other.
    let mut only = base(&scratch.0, "only");
    only.extend(["--panel".to_string(), format!("one={}", members[0].display())]);
    only.extend(["--panel".to_string(), format!("two={}", members[1].display())]);
    let path = rendered(&rw_compare(&only));
    assert_eq!(image::image_dimensions(&path).unwrap().0, 2 * WIDTH + metrics.gap);
}

#[test]
fn an_order_that_drops_a_panel_or_a_row_of_another_valid_time_is_refused() {
    let scratch = Scratch::new("rw-compare-panels", "refusals");
    let refs = reference_dir(&scratch.0);
    let a = frame(&scratch.0, "a", 3600, 535.0);
    let late = frame(&scratch.0, "late", 7200, 535.0);
    let mut args = base(&scratch.0, "drop");
    args.extend(["--reference", "hrrr", "--reference-dir", refs.to_str().unwrap(), "--order", "hrrr,1"].map(String::from));
    args.extend(["--panel".to_string(), format!("A={}", a.display())]);
    args.extend(["--panel".to_string(), format!("B={}", a.display())]);
    let output = rw_compare(&args);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("leaves out 2"), "{}", String::from_utf8_lossy(&output.stderr));

    let mut mixed = base(&scratch.0, "mixed");
    mixed.extend(["--panel".to_string(), format!("A={}", a.display())]);
    mixed.extend(["--panel".to_string(), format!("B={}", late.display())]);
    let output = rw_compare(&mixed);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("one row of a sheet is one valid time"));

    let mut positional = base(&scratch.0, "positional");
    positional.extend(["--panel".to_string(), format!("A={}", a.display()), a.display().to_string()]);
    let output = rw_compare(&positional);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("a panel with no label"));
}

/// `--strip`: the references that carry the product, then the run, in one picture with one record, the reference
/// that does not carry it named and left out, and every option a strip cannot honour refused before any file is read.
#[test]
fn a_strip_is_one_picture_of_the_references_and_the_run() {
    let scratch = Scratch::new("rw-compare-panels", "strip");
    let refs = reference_dir(&scratch.0);
    let run = frame(&scratch.0, "a", 3600, 535.0);
    let strip = |tag: &str, more: &[&str]| {
        let mut args: Vec<String> = base(&scratch.0, tag).into_iter().collect();
        let sized = args.iter().position(|arg| arg == "--width").unwrap();
        args.drain(sized..sized + 4);
        args.extend(["--reference", "mrms,hrrr", "--reference-dir", refs.to_str().unwrap(), "--strip"].map(String::from));
        args.extend(more.iter().map(|arg| arg.to_string()));
        args.push(run.to_str().unwrap().to_string());
        rw_compare(&args)
    };
    let output = strip("strip", &[]);
    let path = rendered(&output);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(stdout.lines().any(|line| line.starts_with("LEFT_OUT\tswdown\tmrms\tMRMS has no ")), "{stdout}");
    let picture = image::open(&path).unwrap().to_rgba8();
    let receipt: Value = serde_json::from_slice(&std::fs::read(path.with_extension("json")).unwrap()).unwrap();
    assert_eq!(receipt["schema"], "gpuwm.compare-strip.v1");
    assert_eq!(receipt["left_out"][0]["name"], "mrms");
    assert_eq!(receipt["image_px"], serde_json::json!([picture.width(), picture.height()]));
    let maps = receipt["maps"].as_array().unwrap();
    let roles: Vec<&str> = maps.iter().map(|map| map["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["reference", "run"], "references first, the run last");
    assert!(receipt["map_fill"].as_f64().unwrap() > 0.7, "{}", receipt["map_fill"]);
    let cell = |index: usize| {
        let px: Vec<u32> = maps[index]["map_px"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(maps[index]["georeference"]["plot_rect_px"],
                   serde_json::json!({"x": px[0], "y": px[1], "width": px[2], "height": px[3]}));
        image::imageops::crop_imm(&picture, px[0], px[1], px[2], px[3]).to_image()
    };
    let (reference, own) = (cell(0), cell(1));
    assert_eq!(reference.dimensions(), own.dimensions(), "one size for every map");
    assert!(reference != own, "510 and 535 W m-2 drew alike");

    for (more, says) in [
        (&["--width", "480", "--height", "360"][..], "plans its canvas"),
        (&["--difference", "on"][..], "a difference has its own"),
        (&["--station-mode", "error"][..], "--station-mode error"),
        (&["--strip-shape", "grid"][..], "not auto, row or column"),
    ] {
        let refused = strip("refused", more);
        let stderr = String::from_utf8_lossy(&refused.stderr).to_string();
        assert_eq!(refused.status.code(), Some(2), "{more:?}: {stderr}");
        assert!(stderr.contains(says), "{more:?}: {stderr}");
    }
}

/// A strip's licence credit is on the picture whatever its length: two credits that differ in their last word alone
/// draw two different pictures.
///
/// THE BREAKAGE THIS CLOSES (3.0.16 fold check, 15 Dec 2026): a caption dropped the facts that did not fit its one
/// row, the source first, so both of these drew the same picture and neither carried the credit.
#[test]
fn a_strip_carries_a_long_licence_credit_to_its_last_word() {
    let scratch = Scratch::new("rw-compare-panels", "strip-credit");
    let refs = reference_dir(&scratch.0);
    let run = frame(&scratch.0, "a", 3600, 535.0);
    let strip = |tag: &str, year: &str| {
        let mut args: Vec<String> = base(&scratch.0, tag).into_iter().collect();
        for flag in ["--width", "--height", "--source-label"] {
            if let Some(at) = args.iter().position(|arg| arg == flag) {
                args.drain(at..at + 2);
            }
        }
        let credit = format!("WOOF 3.0.16 · Init ERA5 2024-07-15 18Z · Data Source: Environment and Climate \
                              Change Canada · Contains modified Copernicus C3S information {year}");
        args.extend(["--reference", "hrrr", "--reference-dir", refs.to_str().unwrap(), "--strip", "--strip-shape", "row",
                     "--source-label", &credit].map(String::from));
        args.push(run.to_str().unwrap().to_string());
        image::open(rendered(&rw_compare(&args))).unwrap().to_rgba8()
    };
    let (first, second) = (strip("credit-a", "2025"), strip("credit-b", "2026"));
    assert_eq!(first.dimensions(), second.dimensions());
    assert!(first != second, "the last word of the credit is not on the picture");
}
