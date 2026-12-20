//! A multi-panel product on a canvas of a named size (`woof render --size WxH`) is drawn on exactly that canvas,
//! every panel with a map in it and no text cut or drawn over another, or it is refused by name with the smallest
//! size that holds it.
//!
//! 3.0.15 scaled a 1600 x 900 table of panel sizes by the canvas's width and height separately, and drew each panel's
//! own title and colour bar at full size inside it: cloud cover levels came out 504 x 205 for 640x480 and 1260 x 384
//! for 1600x900, its maps at 640x480 were about 50 pixels wide, and at 320x240 the metadata line was cut at both edges
//! over panels with no map. On a canvas shorter than 900 rows the metadata line also ran over the panels' titles.
//!
//! Everything here is read off the pictures. A panel's map is where the picture changes when that panel's field alone
//! is inverted; the metadata line is where it changes when the line's text does.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use image::RgbaImage;
use rustwx_core::{CycleSpec, FieldSelector, GridShape, LatLonGrid, ModelId, SelectedField2D, SourceId};
use rustwx_models::{LatestRun, plot_recipe_store_plan};
use rustwx_products::direct::{DirectBatchRequest, render_direct_recipe_from_selected_fields};

const PRODUCTS: [&str; 2] = ["cloud_cover_levels", "precipitation_type"];
/// The least short side of a panel's map that still shows the weather (layouts/default.json, sheet.fixed).
const MAP_SHORT_MIN: u32 = 64;

/// The layout mode is the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

struct Domain {
    name: &'static str,
    bounds: (f64, f64, f64, f64),
    nx: usize,
    ny: usize,
}

/// A continent, a 3 km storm-scale square, a narrow north-south strip and a band nearly three times as wide as it is tall.
const CONUS: Domain = Domain { name: "conus", bounds: (-125.0, -67.0, 24.0, 50.0), nx: 64, ny: 40 };
const SQUARE: Domain = Domain { name: "square", bounds: (-87.0, -78.0, 37.0, 44.0), nx: 60, ny: 60 };
const BAND: Domain = Domain { name: "band", bounds: (-110.0, -80.0, 36.0, 44.0), nx: 90, ny: 32 };
const STRIP: Domain = Domain { name: "strip", bounds: (-76.0, -73.0, 37.0, 44.0), nx: 24, ny: 70 };

fn latest() -> LatestRun {
    LatestRun {
        model: ModelId::WrfGdex,
        cycle: CycleSpec::new("20191126", 12).unwrap(),
        source: SourceId::Gdex,
    }
}

/// `slug`'s member fields on `domain`; the one at `inverted` is drawn inverted, so every cell of its map changes.
fn fields(slug: &str, domain: &Domain, inverted: Option<usize>) -> HashMap<FieldSelector, SelectedField2D> {
    let (nx, ny) = (domain.nx, domain.ny);
    let (west, east, south, north) = domain.bounds;
    let (mut lat, mut lon) = (Vec::with_capacity(ny * nx), Vec::with_capacity(ny * nx));
    for j in 0..ny {
        for i in 0..nx {
            lat.push((south + (north - south) * j as f64 / (ny - 1) as f64) as f32);
            lon.push((west + (east - west) * i as f64 / (nx - 1) as f64) as f32);
        }
    }
    let grid = LatLonGrid::new(GridShape::new(nx, ny).unwrap(), lat, lon).unwrap();
    let yes_no = slug == "precipitation_type";
    plot_recipe_store_plan(slug, latest().model)
        .unwrap()
        .selectors()
        .into_iter()
        .enumerate()
        .map(|(k, selector)| {
            let values = (0..ny * nx)
                .map(|n| {
                    let on = ((n / nx) / 4 + (n % nx) / 4 + k) % 2 == 0;
                    let on = on != (inverted == Some(k));
                    match (yes_no, on) {
                        (true, on) => f32::from(u8::from(on)),
                        (false, true) => 95.0,
                        (false, false) => 45.0,
                    }
                })
                .collect();
            let units = if yes_no { "1" } else { "%" };
            (selector, SelectedField2D::new(selector, units, grid.clone(), values).unwrap())
        })
        .collect()
}

fn draw(
    slug: &str,
    domain: &Domain,
    (width, height): (u32, u32),
    inverted: Option<usize>,
    metadata: &str,
) -> Result<RgbaImage, String> {
    static DRAWN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let serial = DRAWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let root: PathBuf = std::env::temp_dir().join(format!("composite-size-{}-{serial}", std::process::id()));
    let (west, east, south, north) = domain.bounds;
    let latest = latest();
    let request: DirectBatchRequest = serde_json::from_value(serde_json::json!({
        "model": latest.model, "date_yyyymmdd": "20191126", "cycle_override_utc": 12, "forecast_hour": 12,
        "source": latest.source, "domain": {"slug": domain.name, "bounds": [west, east, south, north]},
        "out_dir": root, "cache_root": root.join("cache"), "use_cache": false, "recipe_slugs": [slug],
        "product_overrides": {}, "output_width": width, "output_height": height,
        "subtitle_left_override": metadata, "subtitle_right_override": "source: ArWen 3.0.16",
    }))
    .unwrap();
    let rendered = render_direct_recipe_from_selected_fields(
        &request, &latest, slug, &fields(slug, domain, inverted), "native_grid", "fixture", "fixture",
    );
    let picture = rendered
        .map(|rendered| image::open(&rendered.output_path).unwrap().to_rgba8())
        .map_err(|error| error.to_string());
    let _ = fs::remove_dir_all(&root);
    picture
}

const METADATA: &str = "Init 11/26 12Z | F012 | Valid 11/27 00Z | WRF | \u{0394}x 12 km";

/// The box of pixels where two pictures differ: `(left, top, right, bottom)`, the last two exclusive.
fn changed(a: &RgbaImage, b: &RgbaImage) -> Option<(u32, u32, u32, u32)> {
    let stride = a.width() as usize * 4;
    let mut found: Option<(u32, u32, u32, u32)> = None;
    for (y, (one, two)) in a.as_raw().chunks(stride).zip(b.as_raw().chunks(stride)).enumerate() {
        if one == two {
            continue;
        }
        let differs = |n: &usize| one[*n] != two[*n];
        let left = (0..stride).find(differs).unwrap() as u32 / 4;
        let right = (0..stride).rev().find(differs).unwrap() as u32 / 4 + 1;
        let at = found.get_or_insert((left, y as u32, right, y as u32 + 1));
        *at = (at.0.min(left), at.1, at.2.max(right), y as u32 + 1);
    }
    found
}

fn faults(slug: &str, domain: &Domain, size: (u32, u32), metadata: &str) -> Vec<String> {
    let at = format!("{slug} on {} at {}x{}", domain.name, size.0, size.1);
    let picture = match draw(slug, domain, size, None, metadata) {
        Ok(picture) => picture,
        Err(error) => return vec![format!("{at}: not drawn: {error}")],
    };
    let mut faults = Vec::new();
    if picture.dimensions() != size {
        faults.push(format!("{at}: drew {}x{}", picture.width(), picture.height()));
    }
    // The same line with its ones and twos exchanged: digits are set in one width, so nothing else moves.
    let exchanged: String = metadata
        .chars()
        .map(|c| match c {
            '1' => '2',
            '2' => '1',
            other => other,
        })
        .collect();
    let other = draw(slug, domain, size, None, &exchanged).unwrap();
    let Some((_, _, _, metadata_foot)) = (picture.dimensions() == other.dimensions())
        .then(|| changed(&picture, &other))
        .flatten()
    else {
        faults.push(format!("{at}: no metadata line was found"));
        return faults;
    };

    let panels = plot_recipe_store_plan(slug, latest().model).unwrap().selectors().len();
    let mut maps = Vec::new();
    for panel in 0..panels {
        let inverted = draw(slug, domain, size, Some(panel), metadata).unwrap();
        let Some(map) = changed(&picture, &inverted) else {
            faults.push(format!("{at}: panel {panel} draws no map"));
            continue;
        };
        let (w, h) = (map.2 - map.0, map.3 - map.1);
        // The map's frame and its antialiased edge do not change with the field.
        if w.min(h) + 4 < MAP_SHORT_MIN {
            faults.push(format!("{at}: panel {panel}'s map is {w}x{h} pixels"));
        }
        maps.push((panel, map));
    }
    for (index, (panel, a)) in maps.iter().enumerate() {
        // A panel's own label stands between the header and its map.
        if a.1 < metadata_foot + 8 {
            faults.push(format!(
                "{at}: the metadata line ends at row {metadata_foot} and panel {panel}'s map starts at row {}",
                a.1
            ));
        }
        for (other, b) in &maps[index + 1..] {
            if a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3 {
                faults.push(format!("{at}: panels {panel} and {other} share pixels"));
            }
        }
    }
    // Text cut at an edge leaves ink in the edge's own column.
    let background = *picture.get_pixel(0, 0);
    for x in [0, picture.width() - 1] {
        if (0..picture.height()).any(|y| *picture.get_pixel(x, y) != background) {
            faults.push(format!("{at}: something is drawn against the edge at column {x}"));
        }
    }
    faults
}

#[test]
fn a_composite_fills_exactly_the_canvas_named_with_a_map_in_every_panel() {
    let _turn = TURN.lock().unwrap_or_else(|held| held.into_inner());
    rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Fixed);
    let mut found = Vec::new();
    for slug in PRODUCTS {
        for size in [(320, 240), (640, 480), (800, 600), (1200, 900), (1600, 900)] {
            found.extend(faults(slug, &CONUS, size, METADATA));
        }
        for size in [(320, 240), (900, 1200)] {
            found.extend(faults(slug, &SQUARE, size, METADATA));
        }
        found.extend(faults(slug, &STRIP, (1200, 900), METADATA));
        found.extend(faults(slug, &BAND, (1200, 900), METADATA));
    }
    assert!(found.is_empty(), "{} faults:\n{}", found.len(), found.join("\n"));
}

#[test]
fn a_canvas_too_small_for_a_composite_is_refused_by_name_with_the_smallest_size_that_holds_it() {
    let _turn = TURN.lock().unwrap_or_else(|held| held.into_inner());
    rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Fixed);
    for slug in PRODUCTS {
        let refusal = match draw(slug, &BAND, (320, 240), None, METADATA) {
            Ok(picture) => panic!("{slug} on a band at 320x240 drew {:?}", picture.dimensions()),
            Err(error) => error,
        };
        assert!(refusal.contains(slug) && refusal.contains("320x240"), "{refusal}");
        let smallest = refusal.split(" holds it on this domain is ").nth(1).expect(&refusal);
        let size = smallest.split(|c: char| !c.is_ascii_digit() && c != 'x').next().unwrap();
        let (width, height) = size.split_once('x').expect(&refusal);
        let (width, height): (u32, u32) = (width.parse().unwrap(), height.parse().unwrap());
        assert!(width > 320 && height > 240 && width <= 800, "{refusal}");
        let found = faults(slug, &BAND, (width, height), METADATA);
        assert!(found.is_empty(), "the size the refusal names: {}", found.join("\n"));
        let smaller = (width - 10, ((width - 10) as f64 * 0.75).round() as u32);
        assert!(draw(slug, &BAND, smaller, None, METADATA).is_err(), "{refusal}: {smaller:?} holds it too");
    }
}

#[test]
fn a_long_metadata_line_is_wrapped_whole_inside_the_canvas_named() {
    let _turn = TURN.lock().unwrap_or_else(|held| held.into_inner());
    rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Fixed);
    let long = "Init 11/26 12Z | F012 | Valid 11/27 00Z | WRF | \u{0394}x 12 km | parameterised convection | \
                no isobars >1500 m | Data Source: Environment and Climate Change Canada";
    let mut found = Vec::new();
    for slug in PRODUCTS {
        found.extend(faults(slug, &CONUS, (640, 480), long));
    }
    assert!(found.is_empty(), "{} faults:\n{}", found.len(), found.join("\n"));
}

/// Composites and single maps drawn side by side on one pool of render workers are the pictures each makes alone. A
/// worker waiting on its own parallel raster picks up another product and draws it whole on the same thread: a layout
/// kept for the thread while a sheet is drawn also framed the single map drawn inside it (a 500 hPa map at 1600x900,
/// in a draft of this change), so a member's layout travels with the member.
#[test]
fn products_drawn_together_on_one_pool_are_the_pictures_each_makes_alone() {
    let _turn = TURN.lock().unwrap_or_else(|held| held.into_inner());
    rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Fixed);
    let slugs = ["cloud_cover_levels", "low_cloud_cover", "precipitation_type", "middle_cloud_cover"];
    let picture = |slug: &str| draw(slug, &CONUS, (640, 480), None, METADATA).unwrap();
    let alone: Vec<RgbaImage> = slugs.iter().map(|slug| picture(slug)).collect();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let wrong: Vec<String> = pool.install(|| {
        use rayon::prelude::*;
        (0..32usize)
            .into_par_iter()
            .with_max_len(1)
            .filter(|k| picture(slugs[k % slugs.len()]) != alone[k % slugs.len()])
            .map(|k| format!("drawing {k} ({})", slugs[k % slugs.len()]))
            .collect()
    });
    assert!(wrong.is_empty(), "not the picture each makes alone: {}", wrong.join(", "));
}
