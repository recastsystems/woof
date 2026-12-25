//! Colour scales for the products that are NOT a model field.
//!
//! An ensemble mean and an ensemble PMM are the field itself and must
//! therefore wear the field's own operational ladder -- reflectivity on the
//! NWS dBZ steps, precipitation on the QPF steps -- which
//! `rustwx_products::viewer::operational_style_for_store_variable` already
//! resolves from the stored variable's selector.  This module holds the
//! radar moment scales (reflectivity, radial velocity and the
//! dual-polarization moments, on `rustwx_render::RadarTable`), and the
//! scales for quantities the catalog has no ladder for, because they are
//! not weather variables:
//!
//! * **spread** -- a standard deviation.  Deliberately never the field's
//!   own ladder: a 6 dBZ spread painted on the NWS reflectivity table
//!   reads as "light rain", and a reader who glances at two panels drawn
//!   in the same colours will compare them as if they were the same
//!   quantity.
//! * **probability** -- a fraction in `[0, 1]`, on 10% steps with a chance
//!   of exactly zero left transparent, so the panel shows where the ensemble
//!   said something rather than where it did not.
//! * **counts** -- small integer tallies (radar overlap, observed levels
//!   per column), where a continuous ramp implies a precision the integers
//!   do not have.

use rustwx_render::{
    Color, ColorScale, DiscreteColorScale, ExtendMode, LegendControls, LegendMode, LevelDensity, RadarColorSet,
    RadarTable,
};

/// `magma`, 9 stops, dark for no spread through bright for a lot.
const SPREAD_COLORS: [[u8; 3]; 9] = [
    [0, 0, 4],
    [28, 16, 68],
    [79, 18, 123],
    [129, 37, 129],
    [181, 54, 122],
    [229, 80, 100],
    [251, 135, 97],
    [254, 194, 135],
    [252, 253, 191],
];

/// `plasma`-like, 10 stops for the 10 probability bins.
const PROBABILITY_COLORS: [[u8; 3]; 10] = [
    [13, 8, 135],
    [70, 3, 159],
    [114, 1, 168],
    [156, 23, 158],
    [189, 55, 134],
    [216, 87, 107],
    [237, 121, 83],
    [251, 159, 58],
    [253, 202, 38],
    [240, 249, 33],
];

/// The bar of the chance and spread maps: one listed colour a class, on the map and on the bar (LegendMode::FlatSteps).
pub const FLAT_STEPS: LegendControls = LegendControls {
    density: LevelDensity { multiplier: 1, min_source_level_count: usize::MAX },
    mode: LegendMode::FlatSteps,
};

/// What a chance map leaves clear: a chance of zero, and nothing above it.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): every chance under 10 % was left clear, so a storm only one
/// member had was missing: 112 of the 228 separate 40 dBZ areas of a 10-member map, 11 of 217 maps with a chance on
/// them drawn empty, and one member of 12 (8 %) or of 16 (6 %) on no map at all.
const ONLY_ZERO_CLEAR: f64 = 1e-12;

/// The chance of members: 10% steps, a chance of zero transparent.
///
/// `mask_below` is what keeps an all-zero region out of the picture: a
/// solid dark wash over every point no member reached would say the
/// ensemble had an opinion there. Draw it cell by cell
/// ([`crate::panel::render_panel_chance`]) under [`FLAT_STEPS`].
///
/// The class edges are the 32-bit numbers a map holds. THE BREAKAGE THIS CLOSES (24 Dec 2026): 7 of 10 and 9 of 10
/// members are 0.69999999 and 0.89999998 in 32 bits, a hair under edges written as 0.7 and 0.9 in 64, and wore the
/// colour of 60 to 70 % and of 80 to 90 %.
pub fn probability_scale() -> ColorScale {
    let levels: Vec<f64> = (0u8..=10).map(|step| f64::from(f32::from(step) / 10.0)).collect();
    ColorScale::Discrete(DiscreteColorScale {
        levels,
        colors: PROBABILITY_COLORS
            .iter()
            .map(|[r, g, b]| Color::rgba(*r, *g, *b, 255))
            .collect(),
        extend: ExtendMode::Neither,
        mask_below: Some(ONLY_ZERO_CLEAR),
    })
}

/// The same ladder for a probability that is not a count of members (a smoothed or calibrated grid, positive almost
/// everywhere): its lowest class stays clear, or the whole map would be washed in it.
pub fn smooth_probability_scale() -> ColorScale {
    let mut scale = probability_scale();
    if let ColorScale::Discrete(ladder) = &mut scale {
        ladder.mask_below = Some(0.1);
    }
    scale
}

/// The same ladder in percent (0, 10, ... 100): for maps whose title and bar speak in percent, as the site does
/// (the ensemble neighbourhood probabilities). The colours and the transparent zero are the fraction
/// ladder's, so a percent map and a fraction map of one value look the same.
pub fn probability_percent_scale() -> ColorScale {
    let levels: Vec<f64> = (0..=10).map(|step| f64::from(step) * 10.0).collect();
    ColorScale::Discrete(DiscreteColorScale {
        levels,
        colors: PROBABILITY_COLORS
            .iter()
            .map(|[r, g, b]| Color::rgba(*r, *g, *b, 255))
            .collect(),
        extend: ExtendMode::Neither,
        mask_below: Some(ONLY_ZERO_CLEAR),
    })
}

/// An ensemble map's spread: `0 .. top` in classes of `class`, dark for little spread through bright for a lot; the
/// top class also stands for everything above it. Drawn under [`FLAT_STEPS`] with a tick on every second class edge.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): [`spread_scale`]'s nine classes over a round top put the
/// bar's numbers (1, 2, 3 ...) beside no class edge (1.11, 2.22, 3.33 ...).
pub fn spread_ladder(top: f64, class: f64) -> ColorScale {
    let classes = ((top / class).round() as usize).max(2);
    ColorScale::Discrete(DiscreteColorScale {
        levels: (0..=classes).map(|index| top * index as f64 / classes as f64).collect(),
        colors: (0..classes).map(|index| ramp(&SPREAD_COLORS, index as f64 / (classes - 1) as f64)).collect(),
        extend: ExtendMode::Max,
        mask_below: None,
    })
}

/// A spread, `0 .. upper` in nine steps.
///
/// `upper` is the caller's, not the data's: an auto-ranged spread panel
/// cannot be compared with the next valid time's, and the point of a
/// spread sequence is exactly that comparison.
pub fn spread_scale(upper: f64) -> ColorScale {
    let upper = if upper.is_finite() && upper > 0.0 {
        upper
    } else {
        1.0
    };
    let steps = SPREAD_COLORS.len();
    let levels: Vec<f64> = (0..=steps)
        .map(|index| upper * index as f64 / steps as f64)
        .collect();
    ColorScale::Discrete(DiscreteColorScale {
        levels,
        colors: SPREAD_COLORS
            .iter()
            .map(|[r, g, b]| Color::rgba(*r, *g, *b, 255))
            .collect(),
        extend: ExtendMode::Max,
        mask_below: None,
    })
}

/// A discrete count ladder `1, 2, ... n, n+` with zero transparent.
///
/// Used for the observation grids whose value IS a tally -- how many
/// radars see a cell, how many levels a column has -- where a smooth ramp
/// would invite reading 2.5 radars off the colourbar.
pub fn count_scale(max_count: usize) -> ColorScale {
    let max_count = max_count.clamp(1, 12);
    let levels: Vec<f64> = (0..=max_count + 1).map(|step| step as f64).collect();
    let colors: Vec<Color> = (0..=max_count)
        .map(|index| {
            let fraction = if max_count == 0 {
                0.0
            } else {
                index as f64 / max_count as f64
            };
            ramp(&SPREAD_COLORS, fraction)
        })
        .collect();
    ColorScale::Discrete(DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Max,
        mask_below: Some(1.0),
    })
}

/// Radial velocity, m/s: a symmetric scale about zero on the radar velocity
/// table (`RadarTable::RadialVelocity`, transcribed from BowEcho): greens
/// toward the radar, reds away, a narrow dark grey band either side of
/// zero. 240 bins over `-half_range..half_range`, so zero is always a bin
/// edge.
///
/// Symmetric on purpose -- an inbound/outbound couplet is the signal, and
/// a scale whose zero is not the colour break hides it.
///
/// The `classic` radar colour set (`rw_wrfbatch --radar-colors classic`,
/// `RUSTWX_RADAR_COLORS`, `[simulated_radar] color_tables`) selects
/// [`classic_radial_velocity_scale`] instead.
pub fn radial_velocity_scale(half_range: f64) -> ColorScale {
    radial_velocity_scale_for(rustwx_render::active_radar_color_set(), half_range)
}

/// The radial velocity scale of one radar colour set.
pub fn radial_velocity_scale_for(set: RadarColorSet, half_range: f64) -> ColorScale {
    match set {
        RadarColorSet::Standard => {
            let half_range = sane_half_range(half_range);
            ColorScale::Discrete(RadarTable::RadialVelocity.scale(
                -half_range,
                half_range,
                half_range / 120.0,
                ExtendMode::Both,
                None,
            ))
        }
        RadarColorSet::Classic => classic_radial_velocity_scale(half_range),
    }
}

/// The blue-red velocity scale radial velocity wore before the radar
/// velocity table, kept selectable by name (`radial_velocity_classic`).
pub fn classic_radial_velocity_scale(half_range: f64) -> ColorScale {
    const COLORS: [[u8; 3]; 10] = [
        [5, 48, 97],
        [33, 102, 172],
        [67, 147, 195],
        [146, 197, 222],
        [209, 229, 240],
        [253, 219, 199],
        [244, 165, 130],
        [214, 96, 77],
        [178, 24, 43],
        [103, 0, 31],
    ];
    let half_range = sane_half_range(half_range);
    let steps = COLORS.len();
    let levels: Vec<f64> = (0..=steps)
        .map(|index| -half_range + 2.0 * half_range * index as f64 / steps as f64)
        .collect();
    ColorScale::Discrete(DiscreteColorScale {
        levels,
        colors: COLORS
            .iter()
            .map(|[r, g, b]| Color::rgba(*r, *g, *b, 255))
            .collect(),
        extend: ExtendMode::Both,
        mask_below: None,
    })
}

/// The shared production composite-reflectivity scale, also used by forecasts.
/// Observations have the same physical quantity even without a model identity.
pub fn reflectivity_scale() -> ColorScale {
    let recipe = rustwx_models::plot_recipe("composite_reflectivity")
        .expect("the production composite-reflectivity recipe is registered");
    rustwx_products::plot_design::operational_fill_scale_for_recipe(
        recipe,
        rustwx_core::FieldSelector::entire_atmosphere(
            rustwx_core::CanonicalField::CompositeReflectivity),
    )
}

/// Differential reflectivity (ZDR), dB, -4..8 in 0.1 dB bins.
pub fn differential_reflectivity_scale() -> ColorScale {
    ColorScale::Discrete(RadarTable::DifferentialReflectivity.scale(
        -4.0,
        8.0,
        0.1,
        ExtendMode::Both,
        None,
    ))
}

/// Correlation coefficient (CC, rhoHV), unitless, 0.2..1.05 in 0.005 bins.
pub fn correlation_coefficient_scale() -> ColorScale {
    ColorScale::Discrete(RadarTable::CorrelationCoefficient.scale(
        0.2,
        1.05,
        0.005,
        ExtendMode::Both,
        None,
    ))
}

/// Specific differential phase (KDP), deg/km, -1..7 in 0.05 bins.
pub fn specific_differential_phase_scale() -> ColorScale {
    ColorScale::Discrete(RadarTable::SpecificDifferentialPhase.scale(
        -1.0,
        7.0,
        0.05,
        ExtendMode::Both,
        None,
    ))
}

/// Differential phase (PHIDP), degrees, 0..360 in 1 degree bins.
pub fn differential_phase_scale() -> ColorScale {
    ColorScale::Discrete(RadarTable::DifferentialPhase.scale(
        0.0,
        360.0,
        1.0,
        ExtendMode::Max,
        None,
    ))
}

/// Every radar moment scale by name. `reflectivity` and `velocity` are the
/// product names and follow the active radar colour set; the table names
/// (`radar_reflectivity`, `reflectivity_classic`, `radar_velocity`,
/// `radial_velocity_classic`) always mean that table. `half_range` sizes the
/// velocity scales.
pub fn radar_scale_named(name: &str, half_range: f64) -> Option<ColorScale> {
    use rustwx_products::plot_design::reflectivity_dbz_scale_for;
    Some(match name {
        "reflectivity" => reflectivity_scale(),
        "radar_reflectivity" => {
            ColorScale::Discrete(reflectivity_dbz_scale_for(RadarColorSet::Standard))
        }
        "reflectivity_classic" => {
            ColorScale::Discrete(reflectivity_dbz_scale_for(RadarColorSet::Classic))
        }
        "velocity" => radial_velocity_scale(half_range),
        "radar_velocity" => radial_velocity_scale_for(RadarColorSet::Standard, half_range),
        "radial_velocity_classic" => radial_velocity_scale_for(RadarColorSet::Classic, half_range),
        "zdr" | "differential_reflectivity" => differential_reflectivity_scale(),
        "rhohv" | "correlation_coefficient" => correlation_coefficient_scale(),
        "kdp" | "specific_differential_phase" => specific_differential_phase_scale(),
        "phidp" | "differential_phase" => differential_phase_scale(),
        _ => return None,
    })
}

fn sane_half_range(half_range: f64) -> f64 {
    if half_range.is_finite() && half_range > 0.0 {
        half_range
    } else {
        30.0
    }
}

fn ramp(stops: &[[u8; 3]], fraction: f64) -> Color {
    if stops.is_empty() {
        return Color::BLACK;
    }
    let position = fraction.clamp(0.0, 1.0) * (stops.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(stops.len() - 1);
    let weight = position - lower as f64;
    let blend = |a: u8, b: u8| (f64::from(a) + (f64::from(b) - f64::from(a)) * weight).round() as u8;
    Color::rgba(
        blend(stops[lower][0], stops[upper][0]),
        blend(stops[lower][1], stops[upper][1]),
        blend(stops[lower][2], stops[upper][2]),
        255,
    )
}


/// Zero-centred diverging palettes for signed differences and anomalies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DivergingPalette {
    /// ColorBrewer RdBu (10 bands, neutral off-white straddling zero):
    /// temperature, wind and pressure differences.
    BlueWhiteRed,
    /// ColorBrewer BrBG (10 bands, neutral off-white straddling zero):
    /// humidity and moisture differences (brown dry, teal moist).
    BrownWhiteGreen,
}

/// 10-band ColorBrewer RdBu with two neutral off-white bands straddling zero.
const DIVERGING_BWR_COLORS: [[u8; 3]; 10] = [
    [5, 48, 97],
    [33, 102, 172],
    [67, 147, 195],
    [146, 197, 222],
    [247, 247, 247],
    [247, 247, 247],
    [244, 165, 130],
    [214, 96, 77],
    [178, 24, 43],
    [103, 0, 31],
];

/// 10-band ColorBrewer BrBG with two neutral off-white bands straddling zero.
const DIVERGING_BRBG_COLORS: [[u8; 3]; 10] = [
    [84, 48, 5],
    [140, 81, 10],
    [191, 129, 45],
    [223, 194, 125],
    [247, 247, 247],
    [247, 247, 247],
    [128, 205, 193],
    [53, 151, 143],
    [1, 102, 94],
    [0, 60, 48],
];

/// Symmetric zero-centred diverging ladder `-half_range .. +half_range` in 10
/// equal bands, with the two inner neutral bands meeting at exact `0.0`.
pub fn diverging_scale(palette: DivergingPalette, half_range: f64) -> ColorScale {
    let half = if half_range.is_finite() && half_range > 0.0 {
        half_range
    } else {
        1.0
    };
    let palette_rgb = match palette {
        DivergingPalette::BlueWhiteRed => &DIVERGING_BWR_COLORS,
        DivergingPalette::BrownWhiteGreen => &DIVERGING_BRBG_COLORS,
    };
    let n = palette_rgb.len(); // 10
    let half_bands = (n / 2) as i32; // 5
    let levels: Vec<f64> = (-half_bands..=half_bands)
        .map(|k| if k == 0 { 0.0 } else { half * (k as f64) / (half_bands as f64) })
        .collect();
    let colors = palette_rgb
        .iter()
        .map(|[r, g, b]| Color::rgba(*r, *g, *b, 255))
        .collect();
    ColorScale::Discrete(DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Both,
        mask_below: None,
    })
}

/// Round a positive band step up to a clean `1, 2, 2.5, 5 x 10^k` tick value.
fn nice_band_step(raw_step: f64) -> f64 {
    if !raw_step.is_finite() || raw_step <= 0.0 {
        return 0.2;
    }
    let exp = raw_step.log10().floor();
    let base = 10.0_f64.powf(exp);
    let norm = raw_step / base;
    let nice = if norm <= 1.0 {
        1.0
    } else if norm <= 2.0 {
        2.0
    } else if norm <= 2.5 {
        2.5
    } else if norm <= 5.0 {
        5.0
    } else {
        10.0
    };
    nice * base
}

/// Choose a clean symmetric `half_range` for a signed field's finite values so
/// zero stays centred and each of the five half-bands has a readable 1/2/2.5/5
/// step. Uses the 99.5th percentile of `|v|` (falling back to max `|v|` if zero)
/// so isolated outliers do not wash out the map.
pub fn diverging_half_range(values: &[f32], fallback: f64) -> f64 {
    let mut abs_vals: Vec<f64> = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| f64::from(v).abs())
        .collect();
    if abs_vals.is_empty() {
        return if fallback.is_finite() && fallback > 0.0 { fallback } else { 1.0 };
    }
    abs_vals.sort_by(|a, b| a.total_cmp(b));
    let idx = (((abs_vals.len() - 1) as f64) * 0.995).round() as usize;
    let p = abs_vals[idx.min(abs_vals.len() - 1)];
    let target = if p > 0.0 {
        p
    } else {
        *abs_vals.last().unwrap_or(&0.0)
    };
    if target <= 0.0 || !target.is_finite() {
        return if fallback.is_finite() && fallback > 0.0 { fallback } else { 1.0 };
    }
    let step = nice_band_step(target / 5.0);
    step * 5.0
}

/// Resolve a named diverging recipe slug to `(palette, default_half_range)`.
pub fn diverging_recipe(slug: &str) -> Option<(DivergingPalette, f64)> {
    match slug.trim().to_ascii_lowercase().as_str() {
        "div_bwr" | "diverging_bwr" | "difference" => Some((DivergingPalette::BlueWhiteRed, 1.0)),
        "temperature_difference"
        | "2m_temperature_difference"
        | "temperature_change"
        | "anomaly" => Some((DivergingPalette::BlueWhiteRed, 2.0)),
        "wind_difference" => Some((DivergingPalette::BlueWhiteRed, 5.0)),
        "pressure_difference" => Some((DivergingPalette::BlueWhiteRed, 2.0)),
        "div_brbg" | "diverging_brbg" => Some((DivergingPalette::BrownWhiteGreen, 1.0)),
        "humidity_difference"
        | "moisture_difference"
        | "dewpoint_difference" => Some((DivergingPalette::BrownWhiteGreen, 1.0)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn discrete(scale: &ColorScale) -> DiscreteColorScale {
        match scale {
            ColorScale::Discrete(scale) => scale.clone(),
            ColorScale::Weather(preset) => preset.scale(),
        }
    }

    /// Every discrete scale must have exactly one colour per interval, or
    /// the renderer silently drops the top bin.
    fn levels_and_colors_agree(scale: &ColorScale, what: &str) {
        let scale = discrete(scale);
        assert_eq!(
            scale.levels.len(),
            scale.colors.len() + 1,
            "{what}: {} level(s) do not bound {} colour(s)",
            scale.levels.len(),
            scale.colors.len()
        );
        assert!(
            scale.levels.windows(2).all(|pair| pair[1] > pair[0]),
            "{what}: levels are not strictly ascending"
        );
    }

    #[test]
    fn every_scale_is_well_formed() {
        levels_and_colors_agree(&probability_scale(), "probability");
        levels_and_colors_agree(&smooth_probability_scale(), "smooth probability");
        levels_and_colors_agree(&spread_scale(12.0), "spread");
        levels_and_colors_agree(&count_scale(4), "count");
        levels_and_colors_agree(&radial_velocity_scale(30.0), "radial velocity");
        levels_and_colors_agree(&reflectivity_scale(), "reflectivity");
        for name in [
            "reflectivity",
            "radar_reflectivity",
            "reflectivity_classic",
            "velocity",
            "radar_velocity",
            "radial_velocity_classic",
            "zdr",
            "rhohv",
            "kdp",
            "phidp",
        ] {
            let scale = radar_scale_named(name, 60.0).expect(name);
            levels_and_colors_agree(&scale, name);
        }
        assert!(radar_scale_named("unknown", 60.0).is_none());
    }

    #[test]
    fn the_radar_tables_are_the_defaults_and_the_old_ones_stay_selectable() {
        let velocity = discrete(&radial_velocity_scale_for(RadarColorSet::Standard, 60.0));
        let classic = discrete(&radial_velocity_scale_for(RadarColorSet::Classic, 60.0));
        assert_ne!(velocity.colors, classic.colors);
        assert_eq!(classic.colors.len(), 10, "the classic blue-red scale is unchanged");
        let inbound = velocity.colors[velocity.levels.iter().position(|l| *l == -20.0).unwrap()];
        let outbound = velocity.colors[velocity.levels.iter().position(|l| *l == 20.0).unwrap()];
        assert!(inbound.g > inbound.r && outbound.r > outbound.g);
        let reflectivity = discrete(&radar_scale_named("radar_reflectivity", 60.0).unwrap());
        let classic = discrete(&radar_scale_named("reflectivity_classic", 60.0).unwrap());
        assert_eq!(classic.levels.last().copied(), Some(70.0));
        assert_eq!(classic.colors.len(), 12, "the classic ladder is unchanged");
        assert_eq!(reflectivity.levels.last().copied(), Some(85.0));
        // With no set selected the product names draw the standard tables.
        assert_eq!(
            discrete(&radar_scale_named("velocity", 60.0).unwrap()).colors,
            velocity.colors
        );
        assert_eq!(discrete(&reflectivity_scale()).colors, reflectivity.colors);
    }

    #[test]
    fn only_a_chance_of_exactly_zero_is_clear() {
        let options = |scale: &ColorScale| rustwx_render::build_colormap(scale, rustwx_render::ColormapBuildOptions {
            render_density: rustwx_render::StaticPlotStyle::OperationalFast
                .render_density(rustwx_render::RenderDensity::default()),
            legend: FLAT_STEPS,
        });
        for (scale, whole) in [(probability_scale(), 1.0), (probability_percent_scale(), 100.0)] {
            let cmap = options(&scale);
            assert_eq!(cmap.map(0.0).a, 0, "a chance of zero is no dark wash");
            for members in [2u32, 8, 10, 12, 16, 40, 1000] {
                assert_eq!(cmap.map(whole * f64::from(1.0f32 / members as f32)).a, 255, "one member of {members}");
            }
        }
        // k of N as a share and in percent, in a map's 32 bits: one class, the count's own.
        for members in [2u32, 5, 8, 10, 12, 16, 20, 40, 50] {
            for k in 1..=members {
                let share = k as f32 / members as f32;
                let own = discrete(&probability_scale()).colors[(10 * k / members).min(9) as usize];
                for (scale, value) in [(probability_scale(), share), (probability_percent_scale(), share * 100.0)] {
                    let map = options(&scale).map(f64::from(value));
                    assert_eq!([map.r, map.g, map.b], [own.r, own.g, own.b], "{k} of {members} drawn as {value}");
                }
            }
        }
        // A smoothed or calibrated grid is positive almost everywhere: its lowest class stays clear.
        assert_eq!(options(&smooth_probability_scale()).map(0.05).a, 0);
        assert_eq!(options(&smooth_probability_scale()).map(0.25), options(&probability_scale()).map(0.25));
    }

    /// Every chance k of N wears the colour its class has on the bar, 100 % included. Before, 3 of 8, 7 of 8, 2, 7 and
    /// 8 of 12 and 3, 6, 9, 11 and 14 of 16 wore the colour of the class above, and 100 % one the bar did not have.
    #[test]
    fn a_chance_wears_its_classs_own_colour_on_the_map_and_on_the_bar() {
        let scale = probability_percent_scale();
        let levels = discrete(&scale).levels;
        for style in [rustwx_render::StaticPlotStyle::OperationalFast, rustwx_render::StaticPlotStyle::Default] {
            let cmap = rustwx_render::build_colormap(&scale, rustwx_render::ColormapBuildOptions {
                render_density: style.render_density(rustwx_render::RenderDensity::default()), legend: FLAT_STEPS });
            let bar = |percent: f64| {
                let class = levels.iter().rposition(|edge| *edge <= percent).unwrap().min(levels.len() - 2);
                let middle = 0.5 * (levels[class] + levels[class + 1]) / 100.0;
                rustwx_render::legend_color_at_rel(&cmap, FLAT_STEPS.mode, middle)
            };
            for members in 1..=40u32 {
                for k in 1..=members {
                    let percent = f64::from(k as f32 / members as f32 * 100.0);
                    assert_eq!(cmap.map(percent), bar(percent), "{k} of {members}, {style:?}");
                }
            }
        }
    }

    #[test]
    fn a_spread_ladders_ticks_stand_on_its_class_edges() {
        for (top, class) in [(3.0, 0.25), (5.0, 0.5), (20.0, 2.0), (30.0, 2.5), (150.0, 15.0), (60.0, 5.0)] {
            let scale = spread_ladder(top, class);
            levels_and_colors_agree(&scale, "spread ladder");
            let scale = discrete(&scale);
            assert_eq!(*scale.levels.last().unwrap(), top);
            let cmap = rustwx_render::build_colormap(&ColorScale::Discrete(scale.clone()),
                rustwx_render::ColormapBuildOptions { render_density: Default::default(), legend: FLAT_STEPS });
            for tick in rustwx_render::colorbar_ticks(&cmap, Some(2.0 * class)) {
                assert!(scale.levels.iter().any(|edge| (edge - tick).abs() < 1e-9 * top), "{tick} of {:?}", scale.levels);
            }
        }
    }

    #[test]
    fn observation_reflectivity_matches_the_forecast_scale() {
        let scale = discrete(&reflectivity_scale());
        let expected = rustwx_products::viewer::operational_style_for_store_variable(
            "composite_reflectivity",
            &serde_json::to_value(rustwx_core::FieldSelector::entire_atmosphere(
                rustwx_core::CanonicalField::CompositeReflectivity)).unwrap(),
            "dBZ",
            rustwx_core::ModelId::Hrrr,
        ).expect("forecast reflectivity style").scale.resolved_discrete();
        assert_eq!(scale.levels, expected.levels);
        assert_eq!(scale.colors, expected.colors);
        assert_eq!(scale.mask_below, expected.mask_below);
        assert_eq!(scale.extend, expected.extend);
    }

    #[test]
    fn a_degenerate_upper_bound_does_not_produce_a_collapsed_scale() {
        for upper in [0.0, -3.0, f64::NAN, f64::INFINITY] {
            levels_and_colors_agree(&spread_scale(upper), "spread");
        }
        for half in [0.0, -1.0, f64::NAN] {
            levels_and_colors_agree(&radial_velocity_scale(half), "vr");
        }
    }

    #[test]
    fn radial_velocity_breaks_exactly_at_zero() {
        let scale = discrete(&radial_velocity_scale(30.0));
        assert!(scale.levels.iter().any(|level| level.abs() < 1.0e-9));
    }

    #[test]
    fn a_count_ladder_is_one_bin_per_integer() {
        let scale = discrete(&count_scale(4));
        assert_eq!(scale.levels, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(scale.mask_below, Some(1.0), "zero radars is not a colour");
        // A request for more bins than the ladder has is clamped, never
        // silently truncated into a mismatched pair.
        levels_and_colors_agree(&count_scale(50), "count");
    }

    #[test]
    fn diverging_scales_are_symmetric_about_exact_zero_with_neutral_center() {
        for (slug, expected_palette) in [
            ("div_bwr", DivergingPalette::BlueWhiteRed),
            ("temperature_difference", DivergingPalette::BlueWhiteRed),
            ("wind_difference", DivergingPalette::BlueWhiteRed),
            ("pressure_difference", DivergingPalette::BlueWhiteRed),
            ("div_brbg", DivergingPalette::BrownWhiteGreen),
            ("humidity_difference", DivergingPalette::BrownWhiteGreen),
            ("dewpoint_difference", DivergingPalette::BrownWhiteGreen),
        ] {
            let (pal, hr) = diverging_recipe(slug).expect(slug);
            assert_eq!(pal, expected_palette, "{slug}");
            let scale = diverging_scale(pal, hr);
            levels_and_colors_agree(&scale, slug);
            let d = discrete(&scale);
            assert_eq!(d.levels.len(), 11);
            assert_eq!(d.colors.len(), 10);
            assert_eq!(d.levels[5], 0.0, "{slug} midpoint must be exact 0.0");
            assert!((d.levels[0] + d.levels[10]).abs() < 1e-12, "{slug} must be symmetric");
            // Neutral center bands straddling zero are off-white
            assert_eq!(d.colors[4], d.colors[5]);
            assert!(d.colors[4].r >= 240 && d.colors[4].g >= 240 && d.colors[4].b >= 240);
            // Ends have opposite dominant hues
            match pal {
                DivergingPalette::BlueWhiteRed => {
                    assert!(d.colors[0].b > d.colors[0].r, "negative end must be blue");
                    assert!(d.colors[9].r > d.colors[9].b, "positive end must be red");
                }
                DivergingPalette::BrownWhiteGreen => {
                    assert!(d.colors[0].r > d.colors[0].b, "negative end must be brown");
                    assert!(d.colors[9].g > d.colors[9].r, "positive end must be teal/green");
                }
            }
        }
        assert!(diverging_recipe("2m_temperature").is_none());
        // Auto half-range picks clean symmetric limits for small differences
        let hr = diverging_half_range(&[-0.65_f32, -0.2, 0.0, 0.3, 0.62], 2.0);
        assert!((hr - 1.0).abs() < 1e-9, "got {hr}");
        let hr_small = diverging_half_range(&[-0.35_f32, 0.0, 0.32], 1.0);
        assert!((hr_small - 0.5).abs() < 1e-9, "got {hr_small}");
        // Degenerate half-range stays well formed
        for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            levels_and_colors_agree(&diverging_scale(DivergingPalette::BlueWhiteRed, bad), "bad-div");
        }
    }
}
