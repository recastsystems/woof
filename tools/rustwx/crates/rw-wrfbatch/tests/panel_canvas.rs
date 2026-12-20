//! A map door that is given no pixel size draws its map on a canvas planned from the map itself.
//!
//! THE BREAKAGE THIS CLOSES (15 Dec 2026): the doors that draw through `rw_wrfbatch::panel` (comparison sheets, CF
//! grids, observation and probability grids, hub-height, solar, fire, ocean and the rest) drew on one fixed canvas,
//! 1200 x 900 for most. A square, wide or tall domain sat as a box inside it, and a grid with no projection record was
//! drawn on a cone guessed from its middle longitude, which turned a grid cut from another model's.
//!
//! Each case draws one constant field with `panel::PLANNED` and checks that the grid's corners land on the map frame's
//! corners, that the map fills most of the picture, and that the colour bar is under a wide map and beside any other.

use rustwx_core::GridProjection;
use rustwx_render::{
    Color, ColorScale, DiscreteColorScale, ExtendMode, LegendControls, PanelGeoReference, RenderDensity,
    ResolvedProjection, SizeClass, StripCaption, StripShape,
};
use rw_wrfbatch::annotate::{LabelSpec, MapOverlays};
use rw_wrfbatch::panel::{self, PanelRequest, PLANNED};

struct Grid {
    name: &'static str,
    ny: usize,
    nx: usize,
    lat: Vec<f32>,
    lon: Vec<f32>,
}

/// A 3 km grid of HRRR's cone centred on `(lat, lon)`.
fn hrrr_cut(name: &'static str, centre: (f64, f64), ny: usize, nx: usize) -> Grid {
    let cone = ResolvedProjection::LambertConformal {
        standard_parallel_1_deg: 38.5,
        standard_parallel_2_deg: 38.5,
        central_meridian_deg: -97.5,
        reference_latitude_deg: 38.5,
    };
    let (x0, y0) = cone.project(centre.0, centre.1);
    let (mut lat, mut lon) = (Vec::new(), Vec::new());
    for j in 0..ny {
        for i in 0..nx {
            let x = x0 + (i as f64 - (nx - 1) as f64 / 2.0) * 3000.0;
            let y = y0 + (j as f64 - (ny - 1) as f64 / 2.0) * 3000.0;
            let (a, b) = cone.unproject(x, y).unwrap();
            lat.push(a as f32);
            lon.push(b as f32);
        }
    }
    Grid { name, ny, nx, lat, lon }
}

/// A regular latitude-longitude grid over `(west, east, south, north)`.
fn degree_grid(name: &'static str, (w, e, s, n): (f64, f64, f64, f64), step: f64) -> Grid {
    let nx = ((e - w) / step).round() as usize + 1;
    let ny = ((n - s) / step).round() as usize + 1;
    let (mut lat, mut lon) = (Vec::new(), Vec::new());
    for j in 0..ny {
        for i in 0..nx {
            lat.push((s + j as f64 * step) as f32);
            lon.push((w + i as f64 * step) as f32);
        }
    }
    Grid { name, ny, nx, lat, lon }
}

fn scale() -> ColorScale {
    ColorScale::Discrete(DiscreteColorScale {
        levels: vec![0.0, 10.0, 20.0],
        colors: vec![Color::rgba(40, 90, 200, 255), Color::rgba(230, 120, 30, 255)],
        extend: ExtendMode::Neither,
        mask_below: None,
    })
}

fn request<'a>(
    grid: &'a Grid, projection: Option<&'a GridProjection>, value: f32, size: (u32, u32), out: std::path::PathBuf,
) -> PanelRequest<'a> {
    PanelRequest {
        lat_deg: &grid.lat,
        lon_deg: &grid.lon,
        projection,
        ny: grid.ny,
        nx: grid.nx,
        values: vec![value; grid.ny * grid.nx],
        product_slug: "canvas_test".into(),
        title: "A field".into(),
        display_units: "K".into(),
        scale: scale(),
        cbar_tick_step: None,
        legend: LegendControls::default(),
        render_density: RenderDensity::default(),
        subtitle_left: "Valid 2026-12-15 00Z".into(),
        subtitle_center: None,
        subtitle_right: "source: test".into(),
        width: size.0,
        height: size.1,
        contours: Vec::new(),
        colorbar: true,
        overlays: None,
        annotations: None,
        out_path: out,
    }
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rw-panel-canvas-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn draw(grid: &Grid, projection: Option<&GridProjection>, size: (u32, u32), bounds: Option<(f64, f64, f64, f64)>,
        out: std::path::PathBuf) -> (image::RgbaImage, PanelGeoReference) {
    let (path, geo) = panel::render_panel_bounds(request(grid, projection, 5.0, size, out), bounds).unwrap();
    (image::open(path).unwrap().to_rgba8(), geo.expect("a transform"))
}

fn fill(geo: &PanelGeoReference) -> f64 {
    let rect = geo.plot_rect_px;
    f64::from(rect.width) * f64::from(rect.height) / (f64::from(geo.image_width_px) * f64::from(geo.image_height_px))
}

/// The grid's four corner points against the frame's four corners, in pixels.
fn corner_miss(grid: &Grid, geo: &PanelGeoReference) -> f64 {
    let rect = geo.plot_rect_px;
    let (right, bottom) = (rect.x + rect.width - 1, rect.y + rect.height - 1);
    [(0, 0, rect.x, bottom), (0, grid.nx - 1, right, bottom), (grid.ny - 1, 0, rect.x, rect.y),
     (grid.ny - 1, grid.nx - 1, right, rect.y)]
        .iter()
        .map(|&(j, i, px, py)| {
            let cell = j * grid.nx + i;
            geo.lonlat_to_pixel(f64::from(grid.lat[cell]), f64::from(grid.lon[cell]))
                .map_or(f64::INFINITY, |(x, y)| (x - f64::from(px)).abs().max((y - f64::from(py)).abs()))
        })
        .fold(0.0, f64::max)
}

#[test]
fn a_map_with_no_size_fills_its_picture_whatever_the_domains_shape() {
    let dir = scratch("shapes");
    let hrrr = GridProjection::LambertConformal {
        standard_parallel_1_deg: 38.5, standard_parallel_2_deg: 38.5, central_meridian_deg: -97.5,
    };
    for grid in [
        hrrr_cut("square", (36.0, -97.5), 121, 121),
        hrrr_cut("wide", (42.0, -83.0), 81, 201),
        hrrr_cut("tall", (38.0, -120.0), 221, 101),
    ] {
        // With its projection, and with none: the observation and probability grids carry only coordinates.
        for projection in [Some(&hrrr), None] {
            let name = format!("{} {}", grid.name, if projection.is_some() { "projected" } else { "coordinates only" });
            let (image, geo) = draw(&grid, projection, (PLANNED, PLANNED), None, dir.join("map.png"));
            let rect = geo.plot_rect_px;
            assert_eq!(image.dimensions(), (geo.image_width_px, geo.image_height_px), "{name}");
            let miss = corner_miss(&grid, &geo);
            assert!(miss <= 2.0, "{name}: a grid corner is {miss:.1} px off the map frame's");
            assert!(fill(&geo) >= 0.70, "{name}: the map fills {:.3} of the picture", fill(&geo));
            let aspect = f64::from(rect.width) / f64::from(rect.height);
            let shape = (grid.nx - 1) as f64 / (grid.ny - 1) as f64;
            assert!((aspect / shape - 1.0).abs() < 0.02, "{name}: frame {aspect:.3}, grid {shape:.3}");
            let (under, beside) =
                (image.height() - rect.y - rect.height, image.width() - rect.x - rect.width);
            if grid.name == "wide" {
                assert!(under > 40 && beside <= 20, "{name}: the bar is under a wide map ({under}, {beside})");
            } else {
                assert!(beside > 60 && under <= 20, "{name}: the bar is beside the map ({under}, {beside})");
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_size_the_caller_names_is_drawn_as_it_was() {
    let dir = scratch("sized");
    let grid = hrrr_cut("wide", (42.0, -83.0), 81, 201);
    let (image, _) = draw(&grid, None, (1200, 900), None, dir.join("map.png"));
    assert_eq!(image.dimensions(), (1200, 900));
    assert_eq!(panel::canvas_size(None, None, (1200, 900)), (PLANNED, PLANNED));
    assert_eq!(panel::canvas_size(Some(800), None, (1200, 900)), (800, 900));
    assert_eq!(panel::canvas_size(None, Some(600), (1200, 900)), (1200, 600));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A requested box is the frame: a wide box gets a wide picture, a tall one a tall picture, and a whole globe the 2:1
/// globe picture, from one global latitude-longitude grid.
#[test]
fn a_requested_box_and_a_globe_get_pictures_of_their_own_shape() {
    let dir = scratch("boxes");
    let globe = degree_grid("globe", (-180.0, 179.0, -89.0, 89.0), 1.0);
    let geographic = GridProjection::Geographic;
    let shape = |bounds| {
        let (image, geo) = draw(&globe, Some(&geographic), (PLANNED, PLANNED), bounds, dir.join("map.png"));
        assert!(fill(&geo) >= 0.68, "{bounds:?}: the map fills {:.3}", fill(&geo));
        assert_eq!(image.dimensions(), (geo.image_width_px, geo.image_height_px));
        f64::from(geo.plot_rect_px.width) / f64::from(geo.plot_rect_px.height)
    };
    assert!(shape(Some((-130.0, -60.0, 25.0, 50.0))) > 1.6, "a wide box");
    assert!(shape(Some((-90.0, -70.0, 0.0, 45.0))) < 0.6, "a tall box");
    // A box 90 degrees across or more is drawn in plain longitude and latitude, where a frame planned square would be
    // widened to a square of degrees nobody asked for.
    assert!((shape(Some((20.0, 150.0, -10.0, 40.0))) - 2.6).abs() < 0.03, "a continental box");
    assert!((shape(None) - 2.0).abs() < 0.02, "a globe");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A strip writes nothing on a map: the same map with a place label, with contour labels and with nothing to draw
/// has the same pixels as the bare one, and each map's published transform puts the grid's corners on its own cell.
#[test]
fn a_strip_keeps_every_word_off_its_maps_and_publishes_where_each_one_is() {
    let dir = scratch("strip");
    for grid in [hrrr_cut("square", (36.0, -97.5), 121, 121), hrrr_cut("tall", (38.0, -120.0), 221, 101),
                 hrrr_cut("very wide", (42.0, -90.0), 81, 241)] {
        let aspect = panel::planned_aspect(&grid.lat, &grid.lon, None, grid.ny, grid.nx).unwrap();
        let plan = rustwx_render::LayoutTable::builtin().plan_strip(3, aspect, StripShape::Auto, SizeClass::Standard, 1.0);
        assert_eq!(plan.sheet.rows, if grid.name == "very wide" { 3 } else { 1 }, "{}", grid.name);
        let labels = MapOverlays {
            labels: vec![LabelSpec {
                lat: f64::from(grid.lat[grid.lat.len() / 2]),
                lon: f64::from(grid.lon[grid.lon.len() / 2]),
                text: "A PLACE NAME".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let member = |overlays| {
            let mut request = request(&grid, None, f32::NAN, (PLANNED, PLANNED), dir.join("unwritten.png"));
            request.overlays = overlays;
            panel::sheet_member(request, None, plan.sheet.member).unwrap()
        };
        let members = vec![member(None), member(Some(&labels)), member(None)];
        let captions = vec![StripCaption { name: "One".into(), facts: vec!["fact".into()] }; 3];
        let strip = rustwx_render::render_strip(&plan, members, &captions, rustwx_render::SheetHeader {
            title: Some("A field"), units: Some("K"), ..Default::default()
        }).unwrap();
        assert_eq!(strip.image.dimensions(), (plan.sheet.canvas_w, plan.sheet.canvas_h));
        let cut = |index: usize| {
            let cell = plan.sheet.cells[index];
            image::imageops::crop_imm(&strip.image, cell.x, cell.y, cell.w, cell.h).to_image()
        };
        assert!(cut(0) == cut(1), "{}: a label was written on a strip's map", grid.name);
        // "No values to plot" would be a box of header ink in the middle of the map.
        let middle = plan.sheet.cells[0];
        let ink = rustwx_render::chrome_plan::header_inks().0;
        let words = (0..40).flat_map(|dy| (0..120).map(move |dx| (dx, dy)))
            .filter(|(dx, dy)| {
                let pixel = strip.image.get_pixel(middle.x + middle.w / 2 - 60 + dx, middle.y + middle.h / 2 - 20 + dy).0;
                pixel[..3] == [ink.r, ink.g, ink.b]
            })
            .count();
        assert!(words < 60, "{}: {words} pixels of text ink in the middle of an empty map", grid.name);
        for (index, geo) in strip.georeferences.iter().enumerate() {
            let geo = geo.as_ref().expect("each map is georeferenced");
            let cell = plan.sheet.cells[index];
            assert_eq!((geo.plot_rect_px.x, geo.plot_rect_px.y, geo.plot_rect_px.width, geo.plot_rect_px.height),
                       (cell.x, cell.y, cell.w, cell.h));
            let miss = corner_miss(&grid, geo);
            assert!(miss <= 2.0, "{} map {index}: a grid corner is {miss:.1} px off its cell's", grid.name);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
