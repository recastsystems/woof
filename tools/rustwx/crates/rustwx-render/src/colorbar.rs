use crate::color::Rgba;
use crate::colormap::{LegendMode, LeveledColormap};
use crate::presentation::ColorbarPresentation;
use image::RgbaImage;

/// Thin cool-gray frame for the colorbar — reads as a subtle divider rather
/// than a hard black rule. Matches the "modern" look where the colorbar's
/// color swatches are the main signal and chrome recedes.
const COLORBAR_FRAME: Rgba = Rgba {
    r: 90,
    g: 96,
    b: 108,
    a: 255,
};

/// Separator between adjacent color swatches. Dark enough to keep dense bars
/// visibly discrete instead of reading like a smooth gradient.
const COLORBAR_DIVIDER: Rgba = Rgba {
    r: 36,
    g: 40,
    b: 48,
    a: 190,
};

/// Draw a horizontal colorbar onto an existing image.
///
/// Fills the rectangle `(x, y, x+width, y+height)` with colour swatches
/// matching the levels in the colormap. Stepped intervals are sized by the
/// numeric level span so nonlinear scales keep their colors aligned with tick
/// labels.
pub fn draw_colorbar(
    img: &mut RgbaImage,
    cmap: &LeveledColormap,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    mode: LegendMode,
    presentation: ColorbarPresentation,
) {
    let legend_levels = cmap.legend_levels_for_display();

    let n_intervals = if legend_levels.len() > 1 {
        legend_levels.len() - 1
    } else {
        return;
    };

    for px in x..x.saturating_add(width).min(img.width()) {
        let rel = ((px - x) as f64 + 0.5) / width.max(1) as f64;
        let color = legend_color_at_rel(cmap, mode, rel);
        for py in y..y.saturating_add(height).min(img.height()) {
            img.put_pixel(px, py, color.to_image_rgba());
        }
    }

    let x_end = (x + width).min(img.width());
    let y_end = (y + height).min(img.height());

    // Hairline separators between swatches — light, partial alpha so they
    // only suggest boundaries instead of chopping the bar into stripes.
    let divider_color = if presentation.divider_color == Rgba::TRANSPARENT {
        COLORBAR_DIVIDER
    } else {
        presentation.divider_color
    };
    if matches!(mode, LegendMode::Stepped | LegendMode::Categories | LegendMode::Thresholds | LegendMode::FlatSteps) {
        for i in 1..n_intervals {
            let Some(frac) = cmap.legend_fraction(legend_levels[i]) else {
                continue;
            };
            let tick_x = x + (frac * width as f64).round() as u32;
            if tick_x < img.width() {
                for py in (y + 1)..y_end.saturating_sub(1) {
                    // Alpha-composite onto the existing swatch so dense bars keep
                    // visible bin edges without turning into a full black grid.
                    let dst = img.get_pixel(tick_x, py).0;
                    let a = divider_color.a as f64 / 255.0;
                    let inv = 1.0 - a;
                    let blended = image::Rgba([
                        (divider_color.r as f64 * a + dst[0] as f64 * inv).round() as u8,
                        (divider_color.g as f64 * a + dst[1] as f64 * inv).round() as u8,
                        (divider_color.b as f64 * a + dst[2] as f64 * inv).round() as u8,
                        255,
                    ]);
                    img.put_pixel(tick_x, py, blended);
                }
            }
        }
    }

    // Thin cool-gray outer frame — one pixel, muted slate instead of solid black.
    let frame = if presentation.frame_color == Rgba::TRANSPARENT {
        COLORBAR_FRAME
    } else {
        presentation.frame_color
    }
    .to_image_rgba();
    for px in x..x_end {
        img.put_pixel(px, y, frame);
        if y_end > 0 {
            img.put_pixel(px, y_end - 1, frame);
        }
    }
    for py in y..y_end {
        img.put_pixel(x, py, frame);
        if x_end > 0 {
            img.put_pixel(x_end - 1, py, frame);
        }
    }
}

/// Draw a vertical colorbar, with low values at the bottom and high values at
/// the top.
pub fn draw_vertical_colorbar(
    img: &mut RgbaImage,
    cmap: &LeveledColormap,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    mode: LegendMode,
    presentation: ColorbarPresentation,
) {
    let legend_levels = cmap.legend_levels_for_display();

    let n_intervals = if legend_levels.len() > 1 {
        legend_levels.len() - 1
    } else {
        return;
    };

    let x_end = x.saturating_add(width).min(img.width());
    let y_end = y.saturating_add(height).min(img.height());
    for py in y..y_end {
        let rel = 1.0 - ((py - y) as f64 + 0.5) / height.max(1) as f64;
        let color = legend_color_at_rel(cmap, mode, rel);
        for px in x..x_end {
            img.put_pixel(px, py, color.to_image_rgba());
        }
    }

    let divider_color = if presentation.divider_color == Rgba::TRANSPARENT {
        COLORBAR_DIVIDER
    } else {
        presentation.divider_color
    };
    if matches!(mode, LegendMode::Stepped | LegendMode::Categories | LegendMode::Thresholds | LegendMode::FlatSteps) {
        for i in 1..n_intervals {
            let Some(frac) = cmap.legend_fraction(legend_levels[i]) else {
                continue;
            };
            let tick_y = y + ((1.0 - frac) * height as f64).round() as u32;
            if tick_y < img.height() {
                for px in x.saturating_add(1)..x_end.saturating_sub(1) {
                    let dst = img.get_pixel(px, tick_y).0;
                    let a = divider_color.a as f64 / 255.0;
                    let inv = 1.0 - a;
                    let blended = image::Rgba([
                        (divider_color.r as f64 * a + dst[0] as f64 * inv).round() as u8,
                        (divider_color.g as f64 * a + dst[1] as f64 * inv).round() as u8,
                        (divider_color.b as f64 * a + dst[2] as f64 * inv).round() as u8,
                        255,
                    ]);
                    img.put_pixel(px, tick_y, blended);
                }
            }
        }
    }

    let frame = if presentation.frame_color == Rgba::TRANSPARENT {
        COLORBAR_FRAME
    } else {
        presentation.frame_color
    }
    .to_image_rgba();
    if y < img.height() {
        for px in x..x_end {
            img.put_pixel(px, y, frame);
        }
    }
    if y_end > 0 {
        let bottom = y_end - 1;
        for px in x..x_end {
            img.put_pixel(px, bottom, frame);
        }
    }
    if x < img.width() {
        for py in y..y_end {
            img.put_pixel(x, py, frame);
        }
    }
    if x_end > 0 {
        let right = x_end - 1;
        for py in y..y_end {
            img.put_pixel(right, py, frame);
        }
    }
}

/// A colour bar's rectangle, `(x, y, width, height)`.
type BarRect = (u32, u32, u32, u32);

/// `bar` with room cut off for the pointed ends `pointed` asks for (low,
/// high): the bar that is left, and the low and the high end's rectangle.
pub(crate) fn pointed_rects(
    bar: BarRect,
    vertical: bool,
    pointed: [bool; 2],
) -> (BarRect, Option<BarRect>, Option<BarRect>) {
    let (x, y, w, h) = bar;
    let (length, across) = if vertical { (h, w) } else { (w, h) };
    let point = across.min(length / 8);
    let [low, high] = pointed.map(|is_pointed| if is_pointed { point } else { 0 });
    let left = length - low - high;
    let (bar, low_end, high_end) = if vertical {
        ((x, y + high, w, left), (x, y + high + left, w, low), (x, y, w, high))
    } else {
        ((x + low, y, left, h), (x, y, low, h), (x + low + left, y, high, h))
    };
    (bar, (low > 0).then_some(low_end), (high > 0).then_some(high_end))
}

/// Draw the pointed ends `cmap` asks for, each in the colour a value past it
/// takes, and return the rectangle left for the bar and its ticks.
pub(crate) fn draw_pointed_ends(
    img: &mut RgbaImage,
    cmap: &LeveledColormap,
    bar: BarRect,
    vertical: bool,
    presentation: ColorbarPresentation,
) -> BarRect {
    let (bar, low_end, high_end) = pointed_rects(bar, vertical, cmap.pointed);
    let [under, over] = cmap.end_colors();
    for (end, high, color) in [(low_end, false, under), (high_end, true, over)] {
        if let Some((x, y, w, h)) = end {
            draw_pointed_end(img, x, y, w, h, vertical, high, color, presentation.frame_color);
        }
    }
    bar
}

/// A pointed end of a vertical (`vertical`) or horizontal bar: the triangle
/// that fills `(x, y, width, height)`, its point at the bar's high end
/// (`high`) or its low one, in `color` with `frame` along its two free sides.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_pointed_end(
    img: &mut RgbaImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    vertical: bool,
    high: bool,
    color: Rgba,
    frame: Rgba,
) {
    let (length, across) = if vertical { (height, width) } else { (width, height) };
    if length == 0 || across == 0 {
        return;
    }
    let frame = if frame == Rgba::TRANSPARENT { COLORBAR_FRAME } else { frame };
    let middle = (f64::from(across) - 1.0) / 2.0;
    for along in 0..length {
        // `along` counts from the point to the bar.
        let half = middle * (f64::from(along) + 1.0) / f64::from(length);
        let low = (middle - half).round() as u32;
        let top = ((middle + half).round() as u32).min(across - 1);
        for side in low..=top {
            let edge = side == low || side == top || along == 0;
            let color = if edge { frame } else { color };
            // The point is at the top of a vertical bar's high end and at
            // the right of a horizontal one's.
            let (px, py) = match (vertical, high) {
                (true, true) => (x + side, y + along),
                (true, false) => (x + side, y + height - 1 - along),
                (false, true) => (x + width - 1 - along, y + side),
                (false, false) => (x + along, y + side),
            };
            if px < img.width() && py < img.height() {
                img.put_pixel(px, py, color.to_image_rgba());
            }
        }
    }
}

/// The colorbar color at fractional position `rel` in `[0, 1]` (0 = the
/// lowest legend level, 1 = the highest) — exactly the per-pixel sampling
/// [`draw_colorbar`]/[`draw_vertical_colorbar`] paint, exposed so external
/// legend widgets reproduce the production colorbar's colors bit-for-bit.
///
/// A smooth ramp is drawn from the FILL's levels and colours, not from the
/// legend swatches. The swatches carry one colour per legend interval,
/// taken at the interval's lower edge, so a ramp through them stops one
/// interval short of the top of the palette: a generic nine-band ramp
/// topped out green while the map drew its maximum in yellow. The fill's
/// dense list is what the map is painted from, so the ramp through it
/// shows the map's own colour at every fill level, top included.
///
/// A stepped bar over a fill of more shades than the bar has classes is
/// painted from the fill too, its class edges still marked.
///
/// WHAT BREAKAGE THIS PREVENTS (gate law): a map read one class too high.
/// Each class of such a bar wore the colour of its lower edge while the map
/// ran on to the next class's: on a 2 m dewpoint map 293 of 645 places, on a
/// 2 m humidity map 43 of 95, were nearer to the class above their own
/// (measured 24 Dec 2026).
pub fn legend_color_at_rel(cmap: &LeveledColormap, mode: LegendMode, rel: f64) -> Rgba {
    let legend_levels = cmap.legend_levels_for_display();
    let legend_colors = cmap.legend_colors_for_display();
    match mode {
        LegendMode::Stepped if cmap.levels.len() > legend_levels.len() && !cmap.colors.is_empty() => {
            smooth_color_at_rel(&cmap.levels, &cmap.colors, rel)
        }
        LegendMode::Stepped | LegendMode::Categories | LegendMode::Thresholds | LegendMode::FlatSteps => {
            match cmap.legend_value_at(rel) {
                Some(value) => stepped_color_at_value(legend_levels, legend_colors, value),
                None => Rgba::TRANSPARENT,
            }
        }
        LegendMode::Cropped => cmap.legend_value_at(rel)
            .map(|value| cmap.map(value))
            .unwrap_or(Rgba::TRANSPARENT),
        LegendMode::SmoothRamp if cmap.levels.len() > 1 && !cmap.colors.is_empty() => {
            smooth_color_at_rel(&cmap.levels, &cmap.colors, rel)
        }
        LegendMode::SmoothRamp => smooth_color_at_rel(legend_levels, legend_colors, rel),
    }
}

/// Fractional position of `value` along the colorbar (0 = lowest legend
/// level, 1 = highest), the same linear-by-value placement the production
/// tick labels use. `None` when the legend level range is degenerate.
pub fn legend_tick_rel(cmap: &LeveledColormap, value: f64) -> Option<f64> {
    cmap.legend_fraction(value)
}

fn level_range(levels: &[f64]) -> Option<(f64, f64)> {
    let lo = *levels.first()?;
    let hi = *levels.last()?;
    (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
}

fn value_at_rel(levels: &[f64], rel: f64) -> Option<f64> {
    let (lo, hi) = level_range(levels)?;
    Some(lo + rel.clamp(0.0, 1.0) * (hi - lo))
}

fn stepped_color_at_value(levels: &[f64], colors: &[Rgba], value: f64) -> Rgba {
    if colors.is_empty() || levels.len() < 2 {
        return Rgba::TRANSPARENT;
    }
    if value < levels[0] {
        return colors[0];
    }
    let n_intervals = levels.len() - 1;
    let idx = levels.partition_point(|level| *level <= value);
    colors[idx
        .saturating_sub(1)
        .min(n_intervals - 1)
        .min(colors.len() - 1)]
}

fn smooth_color_at_rel(levels: &[f64], colors: &[Rgba], rel: f64) -> Rgba {
    let Some(value) = value_at_rel(levels, rel) else {
        return Rgba::TRANSPARENT;
    };
    if colors.is_empty() || levels.len() < 2 {
        return Rgba::TRANSPARENT;
    }
    if colors.len() == 1 || value <= levels[0] {
        return colors[0];
    }
    if value >= levels[levels.len() - 1] {
        return colors[colors.len() - 1];
    }
    let interval = levels
        .partition_point(|level| *level <= value)
        .saturating_sub(1)
        .min(levels.len() - 2);
    let lo_level = levels[interval];
    let hi_level = levels[interval + 1];
    let lo_color = colors[interval.min(colors.len() - 1)];
    let hi_color = colors[(interval + 1).min(colors.len() - 1)];
    let t = if hi_level > lo_level {
        ((value - lo_level) / (hi_level - lo_level)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Rgba {
        r: (lo_color.r as f64 + (hi_color.r as f64 - lo_color.r as f64) * t).round() as u8,
        g: (lo_color.g as f64 + (hi_color.g as f64 - lo_color.g as f64) * t).round() as u8,
        b: (lo_color.b as f64 + (hi_color.b as f64 - lo_color.b as f64) * t).round() as u8,
        a: (lo_color.a as f64 + (hi_color.a as f64 - lo_color.a as f64) * t).round() as u8,
    }
}

/// Draw short tick marks at specified relative positions (0..1) hanging above
/// the colorbar. Callers own the label placement; this just draws the line.
pub fn draw_colorbar_ticks(
    img: &mut RgbaImage,
    cbar_x: u32,
    cbar_y: u32,
    cbar_width: u32,
    positions: &[f64],
    tick_color: Rgba,
) {
    let frame = if tick_color == Rgba::TRANSPARENT {
        COLORBAR_FRAME
    } else {
        tick_color
    }
    .to_image_rgba();
    if cbar_y < 4 {
        return;
    }
    for &frac in positions {
        if !(0.0..=1.0).contains(&frac) {
            continue;
        }
        let px = cbar_x + (frac * cbar_width as f64).round() as u32;
        if px >= img.width() {
            continue;
        }
        for dy in 1..=3 {
            let py = cbar_y.saturating_sub(dy);
            if py < img.height() {
                img.put_pixel(px, py, frame);
            }
        }
    }
}

pub fn draw_vertical_colorbar_ticks(
    img: &mut RgbaImage,
    cbar_x: u32,
    cbar_y: u32,
    cbar_width: u32,
    cbar_height: u32,
    positions: &[f64],
    tick_color: Rgba,
) {
    let frame = if tick_color == Rgba::TRANSPARENT {
        COLORBAR_FRAME
    } else {
        tick_color
    }
    .to_image_rgba();
    let tick_x = cbar_x.saturating_add(cbar_width);
    if tick_x >= img.width() {
        return;
    }
    for &frac in positions {
        if !(0.0..=1.0).contains(&frac) {
            continue;
        }
        let py = cbar_y + ((1.0 - frac) * cbar_height as f64).round() as u32;
        if py >= img.height() {
            continue;
        }
        for dx in 0..=3 {
            let px = tick_x.saturating_add(dx);
            if px < img.width() {
                img.put_pixel(px, py, frame);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap::{Extend, LeveledColormap};
    use crate::presentation::ColorbarOrientation;

    fn color(r: u8, g: u8, b: u8) -> Rgba {
        Rgba { r, g, b, a: 255 }
    }

    fn test_presentation() -> ColorbarPresentation {
        ColorbarPresentation {
            orientation: ColorbarOrientation::HorizontalBottom,
            frame_color: Rgba::TRANSPARENT,
            divider_color: Rgba::TRANSPARENT,
            tick_color: Rgba::TRANSPARENT,
            label_color: Rgba::TRANSPARENT,
        }
    }

    #[test]
    fn stepped_colorbar_uses_numeric_level_widths() {
        let white = color(255, 255, 255);
        let green = color(0, 180, 0);
        let blue = color(0, 0, 220);
        let pink = color(220, 0, 180);
        let cmap = LeveledColormap {
            levels: vec![0.0, 0.1, 0.5, 1.0, 2.0],
            colors: vec![white, green, blue, pink],
            legend_levels: vec![0.0, 0.1, 0.5, 1.0, 2.0],
            legend_colors: vec![white, green, blue, pink],
            under_color: None,
            over_color: None,
            mask_below: None,
            categories: false,
            equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        };
        let mut img = RgbaImage::new(200, 8);

        draw_colorbar(
            &mut img,
            &cmap,
            0,
            0,
            200,
            8,
            LegendMode::Stepped,
            test_presentation(),
        );

        assert_eq!(img.get_pixel(4, 4).0, white.to_image_rgba().0);
        assert_eq!(img.get_pixel(15, 4).0, green.to_image_rgba().0);
        assert_eq!(img.get_pixel(55, 4).0, blue.to_image_rgba().0);
        assert_eq!(img.get_pixel(110, 4).0, pink.to_image_rgba().0);
    }

    #[test]
    fn vertical_colorbar_places_high_values_at_top() {
        let blue = color(0, 0, 220);
        let red = color(220, 0, 0);
        let cmap = LeveledColormap {
            levels: vec![0.0, 10.0, 20.0],
            colors: vec![blue, red],
            legend_levels: vec![0.0, 10.0, 20.0],
            legend_colors: vec![blue, red],
            under_color: None,
            over_color: None,
            mask_below: None,
            categories: false,
            equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        };
        let mut img = RgbaImage::new(12, 120);

        draw_vertical_colorbar(
            &mut img,
            &cmap,
            0,
            0,
            8,
            120,
            LegendMode::Stepped,
            test_presentation(),
        );

        assert_eq!(img.get_pixel(4, 4).0, red.to_image_rgba().0);
        assert_eq!(img.get_pixel(4, 114).0, blue.to_image_rgba().0);
    }

    #[test]
    fn listed_palette_qpf_breakpoints_land_on_expected_families() {
        let levels = vec![0.0, 0.1, 0.5, 1.0, 15.0];
        let palette = crate::weather::weather_palette(crate::weather::WeatherPalette::Precip)
            .into_iter()
            .map(Into::into)
            .collect::<Vec<_>>();
        let cmap = LeveledColormap::from_palette(&palette, &levels, Extend::Max, None);

        let trace = cmap.map(0.05);
        let green = cmap.map(0.11);
        let blue = cmap.map(0.51);
        let pink = cmap.map(1.01);

        assert!(green.g > green.r && green.g >= green.b);
        assert!(blue.b > blue.r && blue.b >= blue.g);
        assert!(pink.r > trace.r && pink.b > trace.b);
    }

    /// The generic nine-band ramp as the default plot style builds it: the
    /// fill densified sixteenfold, the legend left on its nine bands.
    fn densified_generic_ramp() -> LeveledColormap {
        use crate::colormap::{ColormapBuildOptions, LegendControls, LevelDensity};
        use crate::colormap::RenderDensity;
        let anchors = [
            color(68, 1, 84),
            color(72, 40, 120),
            color(62, 74, 137),
            color(49, 104, 142),
            color(38, 130, 142),
            color(31, 158, 137),
            color(53, 183, 121),
            color(109, 205, 89),
            color(253, 231, 37),
        ];
        let levels: Vec<f64> = (0..=9).map(|band| band as f64 / 9.0).collect();
        LeveledColormap::from_palette_with_options(
            &anchors,
            &levels,
            Extend::Neither,
            None,
            ColormapBuildOptions {
                render_density: RenderDensity {
                    fill: LevelDensity {
                        multiplier: 16,
                        min_source_level_count: 5,
                    },
                    palette_multiplier: 16,
                },
                legend: LegendControls {
                    density: LevelDensity::default(),
                    mode: LegendMode::SmoothRamp,
                },
            },
        )
    }

    #[test]
    fn smooth_ramp_shows_the_colour_the_fill_draws_at_every_fill_level() {
        let cmap = densified_generic_ramp();
        let top = cmap.map(1.0);
        // The field's maximum is drawn yellow; the bar must end there.
        assert!(top.r > 240 && top.g > 200 && top.b < 60, "{top:?}");
        assert_eq!(legend_color_at_rel(&cmap, LegendMode::SmoothRamp, 1.0), top);
        for &level in &cmap.levels[..cmap.levels.len() - 1] {
            assert_eq!(
                legend_color_at_rel(&cmap, LegendMode::SmoothRamp, level),
                cmap.map(level),
                "bar and fill disagree at {level}"
            );
        }
    }

    /// Asked to be stepped or not, the bar shows what the map draws where the map has more shades than the bar has
    /// classes; with one shade a class the steps stay.
    #[test]
    fn a_stepped_bar_shows_the_colour_the_fill_draws() {
        let dense = densified_generic_ramp();
        for &level in &dense.levels[..dense.levels.len() - 1] {
            assert_eq!(legend_color_at_rel(&dense, LegendMode::Stepped, level), dense.map(level), "at {level}");
        }
        let mut one_shade = dense.clone();
        one_shade.levels = dense.legend_levels.clone();
        one_shade.colors = dense.legend_colors.clone();
        for class in 0..9 {
            let middle = (class as f64 + 0.5) / 9.0;
            assert_eq!(legend_color_at_rel(&one_shade, LegendMode::Stepped, middle), one_shade.map(middle));
            assert_eq!(legend_color_at_rel(&one_shade, LegendMode::Stepped, middle), dense.legend_colors[class]);
        }
    }

    #[test]
    fn both_smooth_bar_orientations_end_on_the_fill_maximum_colour() {
        let cmap = densified_generic_ramp();
        let top = cmap.map(1.0).to_image_rgba().0;
        let mut horizontal = RgbaImage::new(1000, 10);
        let mut vertical = RgbaImage::new(10, 1000);
        draw_colorbar(
            &mut horizontal,
            &cmap,
            0,
            0,
            1000,
            10,
            LegendMode::SmoothRamp,
            test_presentation(),
        );
        draw_vertical_colorbar(
            &mut vertical,
            &cmap,
            0,
            0,
            10,
            1000,
            LegendMode::SmoothRamp,
            test_presentation(),
        );
        // One pixel inside the frame at the high end of each bar.
        assert_eq!(horizontal.get_pixel(998, 5).0, top);
        assert_eq!(vertical.get_pixel(5, 1).0, top);
    }
}
