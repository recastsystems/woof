//! Scales of a signed amount with a neutral band at zero: run differences,
//! comparison-sheet differences, increments, errors and anomalies.
//!
//! Such a scale makes one promise the others do not: what it says of `+x`
//! it says of `-x`, in the other hue.  The general way of colouring a scale
//! does not keep it.  It takes a band's colour at the band's LOWER edge, as
//! a fraction of the range rounded down to a palette entry, and that has two
//! faults here:
//!
//! * The fraction is computed from the level.  A step such as 0.01 is not
//!   exact in binary, so the lower edge of the fifth band of ten came out at
//!   0.39999999999999997 of the range and took the fourth band's colour.  On
//!   a bar of +/-0.05 in, -0.01 to 0 was pale blue beside a neutral 0 to
//!   0.01, and two runs whose rain differed by rounding read as one run
//!   drier than the other.
//! * A lower edge is the far side of a band below zero and the near side of
//!   a band above it, so a densified scale, and the bar beside it, leaned to
//!   the negative hue by a part of a band: the middle band of a comparison
//!   sheet's bar was pale blue.
//!
//! Here a band's colour is found by its number, at its middle, and the bands
//! below zero are the mirror image of the bands above it.
//!
//! An edge belongs to the band farther from zero on both sides, compared as
//! the fields are stored, in 32 bits: `+edge` as on every class scale (a
//! value on an edge is in the class above it) and `-edge` as its mirror.
//!
//! Scales drawn as listed classes (`LegendMode::Thresholds`,
//! `LegendMode::FlatSteps` and `LegendMode::Categories`) take one listed
//! colour per band already and are left as they are.

use crate::color::{Rgba, lerp_rgba};
use crate::colormap::LeveledColormap;

/// How far the red, green and blue of a neutral colour may lie apart, of 255.
const NEUTRAL_SPREAD: u8 = 8;

/// True for a scale centred on zero that lists one colour per band and is
/// neutral at zero: its levels are mirror images, and either the two bands
/// beside zero share one colour or the single band across zero is grey or
/// white.
///
/// A signed scale with no neutral band (the u and v wind components, radial
/// velocity) is coloured as it always was, and so is a map of an amount whose
/// range a user centred on zero: `--range 2m_temperature=-55:55:10` puts one
/// band across zero, and that band is a temperature's colour.
pub(crate) fn has_neutral_band(levels: &[f64], colors: &[Rgba]) -> bool {
    let bands = colors.len();
    if bands < 3 || levels.len() != bands + 1 {
        return false;
    }
    let span = levels[bands] - levels[0];
    if !(span.is_finite() && span > 0.0) {
        return false;
    }
    let mirrored = levels
        .iter()
        .zip(levels.iter().rev())
        .all(|(low, high)| (low + high).abs() <= span * 1.0e-9);
    let middle = colors[bands / 2];
    let neutral = if bands % 2 == 0 { colors[bands / 2 - 1] == middle } else { spread(middle) <= NEUTRAL_SPREAD };
    mirrored && neutral
}

fn spread(color: Rgba) -> u8 {
    color.r.max(color.g).max(color.b) - color.r.min(color.g).min(color.b)
}

/// Colour `cmap`, built from the one-colour-per-band `palette`, as the mirror
/// image about zero that a scale with a neutral band is.
pub(crate) fn settle(cmap: &mut LeveledColormap, palette: &[Rgba], palette_multiplier: usize) {
    let dense = lerp_rgba(palette, (palette.len() - 1) * palette_multiplier.max(1) + 1);
    let colors = |parts: usize| {
        if parts == palette.len() {
            palette.to_vec()
        } else {
            mirrored_colors(&dense, parts)
        }
    };
    cmap.colors = colors(cmap.levels.len().saturating_sub(1));
    cmap.legend_colors = colors(cmap.legend_levels.len().saturating_sub(1));
    mirror_edges(&mut cmap.levels);
}

/// The palette entry at the middle of each of `parts` equal parts of it,
/// counted in whole numbers, the lower half the mirror image of the upper.
fn mirrored_colors(palette: &[Rgba], parts: usize) -> Vec<Rgba> {
    let last = palette.len() - 1;
    let at = |part: usize| ((2 * part + 1) * palette.len() / (2 * parts)).min(last);
    (0..parts)
        .map(|part| {
            let mirror = parts - 1 - part;
            palette[if part >= mirror { at(part) } else { last - at(mirror) }]
        })
        .collect()
}

/// Move each edge to where the lookup (`edge <= value` is the band above)
/// puts a 32-bit value on `-edge` in the band below it, as it puts one on
/// `+edge` in the band above.  The first edge closes the scale: a value on
/// it is in the first band.
fn mirror_edges(levels: &mut [f64]) {
    for (index, level) in levels.iter_mut().enumerate() {
        let edge = *level as f32;
        *level = f64::from(if index > 0 && edge < 0.0 { edge.next_up() } else { edge });
    }
}

#[cfg(test)]
mod tests {
    use crate::colormap::{ColormapBuildOptions, LegendControls, LegendMode};
    use crate::request::{Color, ColorScale, DiscreteColorScale, ExtendMode};
    use crate::{LeveledColormap, Rgba, build_colormap};

    fn ladder(colors: &[u8], from: f64) -> DiscreteColorScale {
        DiscreteColorScale {
            levels: (0..=colors.len()).map(|index| from + 2.0 * index as f64).collect(),
            colors: colors.iter().map(|blue| Color::rgba(200, 200, *blue, 255)).collect(),
            extend: ExtendMode::Both,
            mask_below: None,
        }
    }

    /// A signed scale with no neutral band, a temperature scale centred on zero, with a colour of its own across zero,
    /// a scale that is not centred on zero, one that leaves values undrawn, and a difference scale drawn as listed
    /// classes are coloured as they were.  The scales on both sides of zero are in
    /// tests/neutral_band.rs.
    #[test]
    fn scales_with_no_neutral_band_and_class_scales_are_left_as_they_were() {
        let ramp = ColormapBuildOptions::default();
        let classes = ColormapBuildOptions {
            legend: LegendControls { mode: LegendMode::Thresholds, ..LegendControls::default() },
            ..ColormapBuildOptions::default()
        };
        let neutral = [10, 60, 200, 200, 140, 250];
        let mut masked = ladder(&neutral, -6.0);
        masked.mask_below = Some(-3.0);
        for (scale, options) in [
            (ladder(&[10, 60, 190, 200, 140, 250], -6.0), ramp),
            (ladder(&[10, 60, 140, 190, 250], -5.0), ramp),
            (ladder(&neutral, 0.0), ramp),
            (masked, ramp),
            (ladder(&neutral, -6.0), classes),
        ] {
            let palette: Vec<Rgba> = scale.colors.iter().copied().map(Into::into).collect();
            let old = LeveledColormap::from_palette_with_options(
                &palette, &scale.levels, scale.extend.into(), scale.mask_below, options);
            let new = build_colormap(&ColorScale::Discrete(scale), options);
            assert_eq!((old.levels, old.colors, old.legend_colors), (new.levels, new.colors, new.legend_colors));
        }
        // The same scales with a neutral band, in two bands beside zero and in one across it, are not.
        for scale in [ladder(&neutral, -6.0), ladder(&[10, 60, 200, 190, 250], -5.0)] {
            let palette: Vec<Rgba> = scale.colors.iter().copied().map(Into::into).collect();
            let old = LeveledColormap::from_palette_with_options(&palette, &scale.levels, scale.extend.into(), None, ramp);
            let new = build_colormap(&ColorScale::Discrete(scale), ramp);
            assert_ne!(old.colors, new.colors);
        }
    }
}
