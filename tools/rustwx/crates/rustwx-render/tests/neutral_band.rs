//! Difference scales with a neutral band read alike on both sides of zero, on the map and on the colour bar
//! (`rustwx-render/src/neutral_band.rs`).

use rustwx_render::difference::{self, DifferenceLabels, DifferenceTable, difference_scale, nice_step};
use rustwx_render::{
    Color, ColorScale, ColormapBuildOptions, DiscreteColorScale, ExtendMode, Field2D, GridShape, LatLonGrid,
    LegendControls, LevelDensity, LeveledColormap, MapRenderRequest, ProductKey, RenderDensity, Rgba, RustRenderer,
    StaticPlotStyle, build_colormap,
};

const NEUTRAL: Rgba = Rgba::new(247, 247, 247);
const PALE_BLUE: [u8; 3] = [146, 197, 222];
const PALE_RED: [u8; 3] = [244, 165, 130];

/// One colour per band, as a run difference asks for.
const STEPPED: RenderDensity = RenderDensity {
    fill: LevelDensity { multiplier: 1, min_source_level_count: usize::MAX },
    palette_multiplier: 1,
};

fn options(density: RenderDensity) -> ColormapBuildOptions {
    ColormapBuildOptions { render_density: density, legend: LegendControls::default() }
}

/// The eleven bands of a comparison sheet's difference, one of them across zero.
fn eleven_bands(step: f64) -> DiscreteColorScale {
    let colors = [
        [5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [209, 229, 240], [247, 247, 247],
        [253, 219, 199], [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31],
    ];
    DiscreteColorScale {
        levels: (0..=colors.len()).map(|index| (index as f64 - 5.5) * step).collect(),
        colors: colors.iter().map(|[r, g, b]| Color::rgba(*r, *g, *b, 255)).collect(),
        extend: ExtendMode::Both,
        mask_below: None,
    }
}

/// Every 1, 2, 2.5 or 5 step a difference, increment, error or anomaly bar takes, over the decades fields are drawn in.
fn steps() -> Vec<f64> {
    (-7..=5)
        .flat_map(|decade| [1.0, 2.0, 2.5, 5.0].map(|nice| nice * 10f64.powi(decade)))
        .flat_map(|step| [step, nice_step(step)])
        .collect()
}

fn listed(scale: &DiscreteColorScale) -> Vec<Rgba> {
    scale.colors.iter().copied().map(Into::into).collect()
}

#[test]
fn a_run_differences_bands_are_the_tables_colours_at_every_step() {
    let table = DifferenceTable::builtin();
    for step in steps() {
        let scale = difference_scale(table, step * table.bands as f64 / 2.0);
        let colors = listed(&scale);
        let cmap = build_colormap(&ColorScale::Discrete(scale), options(STEPPED));
        assert_eq!(cmap.colors, colors, "the map at a band of {step}");
        assert_eq!(cmap.legend_colors_for_display(), colors, "the colour bar at a band of {step}");
        for part in [0.01, 0.4, 0.95] {
            assert_eq!(cmap.map(-step * part), NEUTRAL, "just below zero at a band of {step}");
            assert_eq!(cmap.map(step * part), NEUTRAL, "just above zero at a band of {step}");
        }
    }
}

/// `+edge` is in the band above it, as on every class scale, and `-edge` in that band's mirror image, with the edge
/// and the field both in 32 bits.
#[test]
fn a_value_on_an_edge_is_in_the_same_band_on_both_sides() {
    let table = DifferenceTable::builtin();
    let middle = table.bands / 2;
    for step in steps() {
        let scale = difference_scale(table, step * middle as f64);
        let (levels, colors) = (scale.levels.clone(), listed(&scale));
        let cmap = build_colormap(&ColorScale::Discrete(scale), options(STEPPED));
        for band in middle + 1..table.bands {
            let edge = levels[band] as f32;
            let inside = edge.next_down();
            assert_eq!(cmap.map(f64::from(edge)), colors[band], "+{edge}");
            assert_eq!(cmap.map(f64::from(-edge)), colors[table.bands - 1 - band], "-{edge}");
            assert_eq!(cmap.map(f64::from(inside)), colors[band - 1], "+{inside}");
            assert_eq!(cmap.map(f64::from(-inside)), colors[table.bands - band], "-{inside}");
        }
        assert_eq!(cmap.map(0.0), NEUTRAL);
        assert_eq!(cmap.map(f64::from(levels[0] as f32)), colors[0]);
    }
}

/// The doors that draw a smooth fill: comparison sheets, increments, anomalies, station errors, `--cf` differences.
#[test]
fn a_smooth_difference_fill_is_neutral_by_the_same_width_on_both_sides_and_its_bar_is_the_listed_bands() {
    let table = DifferenceTable::builtin();
    let parts = |cmap: &LeveledColormap| {
        let half = cmap.colors.len() / 2;
        let run = |colors: &mut dyn Iterator<Item = &Rgba>| colors.take_while(|color| **color == NEUTRAL).count();
        (run(&mut cmap.colors[..half].iter().rev()), run(&mut cmap.colors[half..].iter()))
    };
    for style in [StaticPlotStyle::OperationalFast, StaticPlotStyle::Default] {
        let density = style.render_density(RenderDensity::default());
        for step in steps() {
            for scale in [eleven_bands(step), difference_scale(table, step * 5.0)] {
                let colors = listed(&scale);
                let cmap = build_colormap(&ColorScale::Discrete(scale), options(density));
                let (below, above) = parts(&cmap);
                assert!(below > 0 && below == above, "{step}: neutral for {below} parts below zero and {above} above");
                assert_eq!(cmap.legend_colors_for_display(), colors, "the bar at a band of {step}");
            }
        }
    }
}

/// The rain case drawn whole: half the map 0.004 in lower in run A and half 0.004 in higher, with a few amounts of
/// 0.05 in either way, gives the +/-0.05 in bar. Both halves are neutral, and neither hue covers more than the other.
#[test]
fn tiny_rain_differences_draw_neither_drier_nor_wetter() {
    let (nx, ny) = (80usize, 60usize);
    let request = |run_a: bool| {
        let (mut lat, mut lon, mut rain) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..ny {
            for i in 0..nx {
                lat.push(35.0 + 0.03 * j as f32);
                lon.push(-100.0 + 0.03 * i as f32);
                let sign = if i < nx / 2 { -1.0f32 } else { 1.0 };
                let from_edge = i.min(nx - 1 - i);
                let difference = if from_edge % 10 == 5 && j % 6 == 3 { 0.05 } else { 0.004 };
                rain.push(if run_a { 0.5 + sign * difference } else { 0.5 });
            }
        }
        let grid = LatLonGrid::new(GridShape::new(nx, ny).unwrap(), lat, lon).unwrap();
        let field = Field2D::new(ProductKey::named("total_qpf"), "in", grid, rain).unwrap();
        let scale = DiscreteColorScale {
            levels: vec![0.01, 0.1, 0.5, 1.0],
            colors: vec![Color::rgba(0, 200, 0, 255), Color::rgba(0, 100, 0, 255), Color::rgba(0, 0, 200, 255)],
            extend: ExtendMode::Max,
            mask_below: Some(0.01),
        };
        let mut request = MapRenderRequest::new(field, ColorScale::Discrete(scale));
        request.title = Some("Total QPF (d01 3 km)".into());
        request
    };
    let dir = std::env::temp_dir().join(format!("rustwx-neutral-band-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rustwx_wrf_20250315_12z_f012_d01-3km_total_qpf.png");
    difference::begin_capture(DifferenceLabels::default(), None);
    RustRenderer.save_png(&request(false), &path).unwrap();
    difference::begin_subtract().unwrap();
    RustRenderer.save_png(&request(true), &path).unwrap();
    let (drawn, unmatched) = difference::finish();
    assert!(unmatched.is_empty());
    assert!((drawn[0].half_range - 0.05).abs() < 1.0e-12, "{:?}", drawn[0].rule);
    let picture = image::open(&path).unwrap().to_rgb8();
    std::fs::remove_dir_all(&dir).unwrap();
    let count = |color: [u8; 3]| picture.pixels().filter(|pixel| pixel.0 == color).count() as f64;
    let (neutral, blue, red) = (count([247, 247, 247]), count(PALE_BLUE), count(PALE_RED));
    let all = f64::from(picture.width() * picture.height());
    assert!(neutral > 0.4 * all, "{neutral} of {all} pixels are neutral; {blue} pale blue, {red} pale red");
    assert!((blue - red).abs() < 0.05 * blue.max(red), "{blue} pale blue pixels and {red} pale red");
}
