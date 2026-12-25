use rustwx_render::map_units::{round_centimetres, round_millimetres};
use rustwx_render::{
    Color, DiscreteColorScale, ExtendMode, LegendMode, Rgba,
};

/// A precipitation total that is zero at every point of the map, in the hourly and the windowed lane alike.
pub(crate) const NO_PRECIPITATION_NOTE: &str = "No precipitation in this period";

/// The precipitation scale, in inches: one listed colour per band.
///
/// THE BREAKAGE THIS PREVENTS (3.0.3 candidate check, 2026-11-15): the scale
/// handed the 0.01-15 in levels the whole precipitation palette, which is
/// laid out linearly in value (100 entries an inch), and drew a linear colour
/// bar with whole-inch ticks.  Every amount under 0.1 in was a pale grey and
/// every band under 1 in sat in the bottom fifteenth of the bar, so the 1 h and 3 h
/// rain of an ordinary forecast could not be read off its map.  The bands
/// keep the palette's families at the same amounts (green to 0.5 in, blue to
/// 1, purple to 2, red to 4, yellow and brown above), with green from the
/// first 0.01 in and no near-white band, and are drawn with
/// [`qpf_legend_mode`]: one colour per band and every band the same length
/// on the bar.
pub(crate) fn qpf_inches_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: qpf_inches_levels(),
        colors: qpf_band_colors(),
        extend: ExtendMode::Max,
        mask_below: Some(0.01),
    }
}

/// How every precipitation map draws [`qpf_inches_scale`]: one listed colour
/// per band, each band the same length on the colour bar with its edges
/// labelled, as WPC and Pivotal draw rain.  Under the default stepped legend
/// the listed colours would be resampled linearly in value, which is the
/// defect [`qpf_inches_scale`] names.
pub(crate) const fn qpf_legend_mode() -> LegendMode {
    LegendMode::Thresholds
}

/// The total precipitation scale (the `total_qpf` recipe, the run-total window
/// and the ensemble's rain totals): [`qpf_inches_scale`]'s bands with 15-20,
/// 20-25 and 25-30 in above them, each drawn and shown on the bar.
///
/// THE BREAKAGE THIS PREVENTS (a storm-scale ensemble, 10 Dec 2026): a flood
/// event of about 22 in drew its cores past the bar's 15 in top, in a colour
/// the legend did not show.  Every shorter window keeps [`qpf_inches_scale`].
pub(crate) fn qpf_total_inches_scale() -> DiscreteColorScale {
    let mut levels = qpf_inches_levels();
    levels.extend([20.00, 25.00, 30.00]);
    let mut colors = qpf_band_colors();
    // Above the dark browns: deep rose to pale pink, a family no lower band uses, so a core over 15 in cannot be read as the 1-2 in purples.
    colors.extend(["#d61f69", "#ff6fae", "#ffc2df"].iter().map(|hex| Color::from(Rgba::from_hex(hex))));
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Max,
        mask_below: Some(0.01),
    }
}

/// The recipes drawn on [`qpf_total_inches_scale`].
pub(crate) fn is_total_qpf_recipe(slug: &str) -> bool {
    slug == "total_qpf"
}

/// The top of a precipitation window's scale, in inches: 1 h at 3, 3 h at 6, 6 h at 8. Other windows have no cut:
/// 12 h keeps the whole 0.01-15 in, 24 h and longer take [`qpf_total_inches_scale`] ([`qpf_window_inches_scale`]).
pub(crate) fn qpf_window_top_inches(hours: u32) -> Option<f64> {
    match hours {
        1 => Some(3.0),
        3 => Some(6.0),
        6 => Some(8.0),
        _ => None,
    }
}

/// The one scale of a precipitation window of `hours`, on every map that window draws: a single run's window map and
/// every ensemble statistic, percentile and postage stamp of it, on every engine, view and run. [`qpf_inches_scale`]'s
/// classes and colours cut at the window's top ([`qpf_window_top_inches`]: an amount above it takes the top class's
/// colour under the bar's arrow); 24 h and longer on [`qpf_total_inches_scale`], as the run total. Drawn with
/// [`qpf_legend_mode`]. Nothing in it reads the field, so the bar of a window is the same on every run.
///
/// THE BREAKAGE THIS PREVENTS (WOOF, 14 Dec 2026): a single run's 1 h map ran to 15 in while the ensemble's 1 h maps ran
/// to 3 in, and the live ensemble maps ran to 15 in with the classes resampled linearly on a stepped bar, so 0.01-0.2 in
/// of western Washington rain in an hour was one flat light green; one window's rain read differently map to map.
pub(crate) fn qpf_window_inches_scale(hours: u32) -> DiscreteColorScale {
    if hours >= 24 {
        return qpf_total_inches_scale();
    }
    let scale = qpf_inches_scale();
    match qpf_window_top_inches(hours) {
        Some(top) => cut_classes_at(scale, top),
        None => scale,
    }
}

/// `scale`'s classes up to and including the first level at or above `top`, one colour per class.
pub(crate) fn cut_classes_at(mut scale: DiscreteColorScale, top: f64) -> DiscreteColorScale {
    if let Some(i) = scale.levels.iter().position(|&level| level >= top) {
        scale.levels.truncate(i + 1);
        scale.colors.truncate(i.max(1));
    }
    scale
}

/// An inch scale of water in millimetres: the same classes and colours at round levels, so an amount has one colour
/// whichever unit its map is in.
pub(crate) fn in_millimetres(mut scale: DiscreteColorScale) -> DiscreteColorScale {
    scale.levels.iter_mut().for_each(|level| *level = round_millimetres(*level));
    scale.mask_below = scale.mask_below.map(round_millimetres);
    scale
}

/// An inch scale of snow in centimetres: the same classes and colours at round levels, 2.5 cm to the inch (half an
/// inch is 1 cm).
pub(crate) fn in_centimetres(mut scale: DiscreteColorScale) -> DiscreteColorScale {
    scale.levels.iter_mut().for_each(|level| *level = round_centimetres(*level));
    scale.mask_below = scale.mask_below.map(round_centimetres);
    scale
}

pub(crate) fn qpf_inches_levels() -> Vec<f64> {
    vec![
        0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.20, 1.40, 1.60,
        1.80, 2.00, 2.50, 3.00, 3.50, 4.00, 5.00, 6.00, 8.00, 10.00, 15.00,
    ]
}

/// One colour per band of [`qpf_inches_levels`], family by family.
fn qpf_band_colors() -> Vec<Color> {
    // (anchors, bands): the bands each family covers, in level order.
    const FAMILIES: &[(&[&str], usize)] = &[
        // 0.01 to 0.50 in
        (&["#b8f0c1", "#156471"], 6),
        // 0.50 to 1.00 in
        (&["#164fba", "#a9d3ec"], 5),
        // 1.00 to 2.00 in
        (&["#cfbddd", "#a134b1"], 5),
        // 2.00 to 4.00 in
        (&["#a43c32", "#dd9c98"], 4),
        // 4.00 to 15.00 in
        (&["#f6f0a3", "#7e4b26", "#542f17"], 5),
    ];
    FAMILIES
        .iter()
        .flat_map(|(anchors, bands)| lerp(anchors, *bands))
        .map(Color::from)
        .collect()
}

fn lerp(anchors: &[&str], n: usize) -> Vec<Rgba> {
    let anchors: Vec<Rgba> = anchors.iter().map(|hex| Rgba::from_hex(hex)).collect();
    (0..n)
        .map(|i| {
            let t = if n <= 1 {
                0.0
            } else {
                i as f64 / (n - 1) as f64 * (anchors.len() - 1) as f64
            };
            let lo = (t as usize).min(anchors.len() - 1);
            let hi = (lo + 1).min(anchors.len() - 1);
            let f = t - lo as f64;
            let mix = |a: u8, b: u8| (a as f64 + f * (b as f64 - a as f64)).round() as u8;
            let (a, b) = (anchors[lo], anchors[hi]);
            Rgba::new(mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b))
        })
        .collect()
}

/// Fallen snow in inches, on every snowfall map of a single run and of an ensemble: one colour a class.
///
/// THE BREAKAGE THIS PREVENTS (science check, 23 Dec 2026): the first class, 0.1 to 0.5 in, was the rain palette's
/// first entry, pure white on a near-white ground (1.05 to 1): on a winter case 55 % of the area with a mean of 0.1 in
/// or more looked bare. It is a pale blue. The classes above it keep the colours they had.
pub(crate) fn snowfall_inches_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: vec![0.1,0.5,1.,2.,3.,4.,6.,8.,10.,12.,18.,24.,30.,36.,48.,60.],
        colors: ["#b4d2ec", "#ccb3da", "#a84339", "#c77670", "#f0e89d", "#d9c784", "#c1a76c", "#aa8754", "#92673b",
                 "#7d4a26", "#754523", "#6d3f20", "#643a1d", "#5c341a", "#542f17"]
            .iter().map(|hex| Color::from(Rgba::from_hex(hex))).collect(),
        extend: ExtendMode::Max, mask_below: Some(0.1),
    }
}

/// Snow lying on the ground, inches: greys for a trace and a dusting, blues to two feet, purples for a mountain pack
/// up to 15 ft.  It wore the rain table, whose yellows and reds read as a storm total and which ended at 5 ft, below
/// an ordinary winter pack in the Alps or the Cascades.
pub(crate) fn snow_depth_inches_scale() -> DiscreteColorScale {
    use rustwx_render::Color;
    DiscreteColorScale {
        levels: vec![0.1, 1., 2., 4., 6., 8., 12., 18., 24., 36., 48., 60., 84., 120., 180.],
        colors: [[214,216,219],[182,187,194],[205,228,245],[165,207,238],[118,180,226],[72,148,208],[36,113,184],
                 [18,79,152],[14,48,112],[88,60,150],[126,78,176],[164,100,198],[199,133,214],[232,180,232]]
            .iter().map(|c| Color::rgba(c[0],c[1],c[2],255)).collect(),
        extend: ExtendMode::Max, mask_below: Some(0.1),
    }
}

/// Sleet and freezing-rain liquid (and FRAM ice) in inches: the ice-accretion
/// ladder from a trace (0.01 in) to 2 in.  One definition for the single
/// run's recipes (RenderStyle::WeatherIceLiquid) and the ensemble's maps of
/// the same fields (rw-wrfbatch ensemble_products), so a member's map and the
/// single run's map carry the same colours.
pub(crate) fn ice_liquid_inches_scale() -> DiscreteColorScale {
    use rustwx_render::Color;
    DiscreteColorScale {
        levels: vec![0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0],
        colors: [[220,240,255],[150,210,245],[80,165,220],[45,105,180],
                 [95,60,170],[155,45,155],[210,45,115],[250,90,75]]
            .iter().map(|c| Color::rgba(c[0],c[1],c[2],255)).collect(),
        extend: ExtendMode::Max, mask_below: Some(0.01),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use rustwx_render::{ColorScale, ColormapBuildOptions, LegendControls, build_colormap};

    /// The first class of fallen snow shows on the map's ground, and every class above it has the colour it always had:
    /// the rain palette's, taken evenly for the 15 classes.
    #[test]
    fn a_dusting_of_snow_shows_and_the_other_classes_are_unchanged() {
        let scale = snowfall_inches_scale();
        let linear = |c: u8| { let c = f64::from(c) / 255.0; if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) } };
        let light = |r: u8, g: u8, b: u8| 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b) + 0.05;
        let first = scale.colors[0];
        let contrast = light(250, 250, 246) / light(first.r, first.g, first.b);
        assert!(contrast > 1.4, "a dusting against the ground: {contrast:.2} to 1");
        let drawn = |scale: DiscreteColorScale| build_colormap(&ColorScale::Discrete(scale), ColormapBuildOptions {
            legend: LegendControls { mode: LegendMode::Thresholds, ..LegendControls::default() }, ..Default::default() });
        let old = drawn(rustwx_render::palette_scale(rustwx_render::WeatherPalette::Precip, scale.levels.clone(),
                                                     ExtendMode::Max, Some(0.1)));
        assert_eq!(drawn(scale).colors[1..], old.colors[1..]);
    }

    /// Snow on the ground has its own table: no colour of the rain table, a trace is drawn, 15 ft still has a class.
    #[test]
    fn snow_depth_has_its_own_table() {
        let recipe = rustwx_models::plot_recipe("snow_depth_total").unwrap();
        assert_eq!((recipe.title, recipe.style), ("Snow Depth", rustwx_models::RenderStyle::WeatherSnowDepth));
        let scale = snow_depth_inches_scale();
        assert_eq!(scale.colors.len() + 1, scale.levels.len());
        assert_eq!((scale.levels[0], scale.mask_below, *scale.levels.last().unwrap()), (0.1, Some(0.1), 180.0));
        let rain = snowfall_inches_scale();
        assert!(scale.colors.iter().all(|c| !rain.colors.contains(c)));
        // Red never leads: nothing here reads as a warning of heavy rain.
        assert!(scale.colors.iter().all(|c| c.b >= c.r && c.b >= c.g));
    }

    #[test]
    fn qpf_inches_scale_keeps_standard_precip_family_breakpoints() {
        let scale = qpf_inches_scale();
        assert!(scale.levels.contains(&0.1));
        assert!(scale.levels.contains(&0.5));
        assert!(scale.levels.contains(&1.0));
        assert_eq!(scale.levels.last(), Some(&15.0));
        assert_eq!(scale.extend, ExtendMode::Max);
        assert_eq!(scale.mask_below, Some(0.01));
    }

    fn drawn(value: f64) -> Rgba {
        let cmap = build_colormap(
            &ColorScale::Discrete(qpf_inches_scale()),
            ColormapBuildOptions {
                legend: LegendControls { mode: qpf_legend_mode(), ..LegendControls::default() },
                ..ColormapBuildOptions::default()
            },
        );
        cmap.map(value)
    }

    /// HSV saturation and value of a drawn colour.
    fn saturation_value(colour: Rgba) -> (f64, f64) {
        let high = colour.r.max(colour.g).max(colour.b) as f64;
        let low = colour.r.min(colour.g).min(colour.b) as f64;
        (if high == 0.0 { 0.0 } else { (high - low) / high }, high / 255.0)
    }

    // THE BREAKAGE THIS PREVENTS (3.0.3 candidate check, 2026-11-15): light
    // rain drawn in a pale grey that read as no rain.
    #[test]
    fn light_rain_is_drawn_in_colour_not_grey() {
        for value in [0.01, 0.03, 0.07, 0.15, 0.25] {
            let (saturation, _) = saturation_value(drawn(value));
            assert!(saturation > 0.15, "{value} in drew {:?}", drawn(value));
        }
        assert_eq!(drawn(0.005).a, 0, "below 0.01 in stays clear");
    }

    #[test]
    fn every_band_has_its_own_colour_and_none_is_near_white() {
        let scale = qpf_inches_scale();
        assert_eq!(scale.colors.len(), scale.levels.len() - 1);
        let drawn_bands: Vec<Rgba> = scale
            .levels
            .windows(2)
            .map(|band| drawn(0.5 * (band[0] + band[1])))
            .collect();
        for (index, pair) in drawn_bands.windows(2).enumerate() {
            assert_ne!(pair[0], pair[1], "bands {index} and {} share a colour", index + 1);
        }
        for colour in &drawn_bands {
            let (saturation, value) = saturation_value(*colour);
            assert!(!(saturation < 0.12 && value > 0.85), "near-white band {colour:?}");
        }
    }

    #[test]
    fn the_families_sit_at_the_same_amounts() {
        let hue_family = |value: f64| {
            let c = drawn(value);
            (c.r as i32, c.g as i32, c.b as i32)
        };
        let (r, g, b) = hue_family(0.3);
        assert!(g > r && g > b - 40, "0.3 in is green: {:?}", (r, g, b));
        let (r, g, b) = hue_family(0.75);
        assert!(b > r && b > g, "0.75 in is blue: {:?}", (r, g, b));
        let (r, g, b) = hue_family(1.5);
        assert!(r > g && b > g, "1.5 in is purple: {:?}", (r, g, b));
        let (r, g, b) = hue_family(2.25);
        assert!(r > g && r > b, "2.25 in is red: {:?}", (r, g, b));
    }

    #[test]
    fn the_total_scale_reaches_30_in_with_its_own_bands() {
        let total = qpf_total_inches_scale();
        let short = qpf_inches_scale();
        assert_eq!(total.levels.last(), Some(&30.0));
        assert_eq!(total.colors.len(), total.levels.len() - 1);
        assert_eq!(&total.levels[..short.levels.len()], &short.levels[..]);
        assert_eq!(&total.colors[..short.colors.len()], &short.colors[..]);
        let cmap = build_colormap(
            &ColorScale::Discrete(total),
            ColormapBuildOptions {
                legend: LegendControls { mode: qpf_legend_mode(), ..LegendControls::default() },
                ..ColormapBuildOptions::default()
            },
        );
        let (c10, c17, c22, c27, c40) = (cmap.map(12.0), cmap.map(17.0), cmap.map(22.0), cmap.map(27.0), cmap.map(40.0));
        assert!(c10 != c17 && c17 != c22 && c22 != c27, "each band above 15 in has its own colour");
        assert_eq!(c40, c27, "above 30 in draws the top band's colour");
    }

    #[test]
    fn each_window_has_one_scale_cut_at_its_top_with_the_same_colours() {
        let whole = qpf_inches_scale();
        for (hours, top) in [(1, 3.0), (3, 6.0), (6, 8.0)] {
            let window = qpf_window_inches_scale(hours);
            assert_eq!(window.levels.last(), Some(&top), "{hours} h");
            assert_eq!(window.colors.len(), window.levels.len() - 1, "{hours} h: one colour per class");
            assert_eq!(&window.levels[..], &whole.levels[..window.levels.len()], "{hours} h");
            assert_eq!(&window.colors[..], &whole.colors[..window.colors.len()], "{hours} h");
            assert_eq!((window.extend, window.mask_below), (ExtendMode::Max, Some(0.01)), "{hours} h");
        }
        assert_eq!(qpf_window_inches_scale(12), whole);
        assert_eq!(qpf_window_inches_scale(24), qpf_total_inches_scale());
        assert_eq!(qpf_window_inches_scale(48), qpf_total_inches_scale());
        // Light rain keeps its own classes: 0.01, 0.05, 0.1 and 0.2 in each start a band of the 1 h scale.
        let one = qpf_window_inches_scale(1);
        for edge in [0.01, 0.05, 0.10, 0.20, 0.30] {
            assert!(one.levels.contains(&edge), "{edge} in");
        }
    }

    #[test]
    fn the_colour_bar_gives_every_band_the_same_length() {
        let cmap = build_colormap(
            &ColorScale::Discrete(qpf_inches_scale()),
            ColormapBuildOptions {
                legend: LegendControls { mode: qpf_legend_mode(), ..LegendControls::default() },
                ..ColormapBuildOptions::default()
            },
        );
        assert!(cmap.equal_bands);
    }
}
