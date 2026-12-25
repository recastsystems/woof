use crate::color::{Rgba, lerp_rgba};
use crate::request::DiscreteColorScale;
use serde::{Deserialize, Serialize};

const PALETTE_RESOLUTION_MULTIPLIER: usize = 8;
const LEVEL_RESOLUTION_MULTIPLIER: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelDensity {
    pub multiplier: usize,
    pub min_source_level_count: usize,
}

impl Default for LevelDensity {
    fn default() -> Self {
        Self {
            multiplier: 1,
            min_source_level_count: usize::MAX,
        }
    }
}

impl LevelDensity {
    pub const fn fill_default() -> Self {
        Self {
            multiplier: LEVEL_RESOLUTION_MULTIPLIER,
            min_source_level_count: 5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderDensity {
    pub fill: LevelDensity,
    pub palette_multiplier: usize,
}

impl Default for RenderDensity {
    fn default() -> Self {
        Self {
            fill: LevelDensity::fill_default(),
            palette_multiplier: PALETTE_RESOLUTION_MULTIPLIER,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LegendMode {
    #[default]
    Stepped,
    SmoothRamp,
    /// A window onto the fill scale, sampled by value without band dividers.
    Cropped,
    /// One band per category code. The field's values are identities (a
    /// land-use class, a soil class, a mask value), so a value between two
    /// codes means nothing: the map samples the nearest grid value, every
    /// band's fill colour is exactly its legend colour whatever the plot
    /// style's densification, and each band is labelled with the code it
    /// stands for rather than with its edges.
    Categories,
    /// Unequal concentration intervals keep one listed colour per interval.
    /// Numeric boundary ticks remain visible, unlike category-code legends.
    Thresholds,
    /// One listed colour a class, on the map and on the bar, whatever the
    /// plot style's densification; the bar is [`Self::Stepped`]'s, placed by
    /// value and ticked at the asked step.
    ///
    /// WHAT BREAKAGE THIS PREVENTS (gate law): a map read one class too high.
    /// A stepped bar paints each class in the colour of its lower edge while
    /// the dense plot styles paint the map sixteen shades a class, running to
    /// the next class's colour: a chance of 3 in 8 (37.5 %) wore the colour
    /// of 40-50 %, and 100 % a yellow the bar did not have (science check,
    /// 23 Dec 2026).
    FlatSteps,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegendControls {
    pub density: LevelDensity,
    pub mode: LegendMode,
}

impl Default for LegendControls {
    fn default() -> Self {
        Self {
            density: LevelDensity::default(),
            mode: LegendMode::Stepped,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColormapBuildOptions {
    pub render_density: RenderDensity,
    pub legend: LegendControls,
}

impl Default for ColormapBuildOptions {
    fn default() -> Self {
        Self {
            render_density: RenderDensity::default(),
            legend: LegendControls::default(),
        }
    }
}

fn densify_palette_with_multiplier(palette: &[Rgba], multiplier: usize) -> Vec<Rgba> {
    if palette.len() <= 1 || multiplier <= 1 {
        return palette.to_vec();
    }
    let dense_len = (palette.len() - 1) * multiplier + 1;
    lerp_rgba(palette, dense_len)
}

fn densify_levels_with_density(levels: &[f64], density: LevelDensity) -> Vec<f64> {
    if levels.len() < 2 || density.multiplier <= 1 || levels.len() < density.min_source_level_count
    {
        return levels.to_vec();
    }

    let mut dense = Vec::with_capacity((levels.len() - 1) * density.multiplier + 1);
    dense.push(levels[0]);
    for window in levels.windows(2) {
        let lo = window[0];
        let hi = window[1];
        let step = (hi - lo) / density.multiplier as f64;
        if !step.is_finite() || step <= 0.0 {
            continue;
        }
        for i in 1..=density.multiplier {
            dense.push(lo + step * i as f64);
        }
    }
    dense
}

fn sample_listed_palette(palette: &[Rgba], t: f64) -> Rgba {
    if palette.is_empty() {
        return Rgba::TRANSPARENT;
    }
    if palette.len() == 1 {
        return palette[0];
    }
    if !t.is_finite() || t <= 0.0 {
        return palette[0];
    }
    if t >= 1.0 {
        return palette[palette.len() - 1];
    }
    let idx = (t * palette.len() as f64).floor() as usize;
    palette[idx.min(palette.len() - 1)]
}

fn sample_palette_for_levels(palette: &[Rgba], levels: &[f64]) -> Vec<Rgba> {
    if palette.is_empty() || levels.len() < 2 {
        return vec![];
    }

    let min_level = levels[0];
    let max_level = levels[levels.len() - 1];
    let level_span = max_level - min_level;

    levels[..levels.len() - 1]
        .iter()
        .map(|level| {
            let t = if !level_span.is_finite() || level_span <= 0.0 {
                0.0
            } else {
                (*level - min_level) / level_span
            };
            sample_listed_palette(palette, t)
        })
        .collect()
}

/// How to handle values outside the level range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extend {
    Neither,
    Min,
    Max,
    Both,
}

/// A discrete colormap mapping value intervals to colours.
///
/// Given N+1 level boundaries, there are N intervals.
/// `colors` has exactly N entries (one per interval).
/// Optional `under_color` / `over_color` handle values outside the range.
#[derive(Clone, Debug)]
pub struct LeveledColormap {
    pub levels: Vec<f64>,
    pub colors: Vec<Rgba>,
    pub legend_levels: Vec<f64>,
    pub legend_colors: Vec<Rgba>,
    pub under_color: Option<Rgba>,
    pub over_color: Option<Rgba>,
    pub mask_below: Option<f64>,
    /// Built for [`LegendMode::Categories`]: each interval is one category
    /// code, the fill and legend share one level and colour list, and the
    /// colorbar labels band centres (see [`Self::category_codes`]).
    pub categories: bool,
    /// Built for [`LegendMode::Thresholds`]: every legend interval gets the
    /// same length on the colour bar and each boundary is labelled, the way
    /// precipitation and snowfall bars are drawn in operational practice
    /// (WPC, Pivotal). See [`Self::legend_fraction`].
    ///
    /// WHAT BREAKAGE THIS PREVENTS (gate law): a threshold bar placed
    /// linearly by value squeezes its low intervals into a few pixels. The
    /// 0.01-15 in snowfall liquid-equivalent bar drew every band its map used
    /// in the bottom ~40 px with no tick below 1 in, and the 0.1-60 in
    /// snowfall bars did the same below 5 in (R10 look, 2.9.4).
    pub equal_bands: bool,
    /// A name for each band, bottom up ([`name_bands`]): drawn between the edge labels of a planned bar when every one
    /// fits, else not at all. Empty for a product that names none.
    pub band_names: Vec<String>,
    /// The colour bar's low and high end are drawn pointed, in the colour a
    /// value past that end takes: something on the map lies past it.
    pub pointed: [bool; 2],
}

static BAND_NAMES: std::sync::RwLock<std::collections::BTreeMap<String, Vec<String>>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// Name the bands of `product`'s colour bar, bottom up, for every later map of it in this process. An empty list
/// clears them.
pub fn name_bands(product: &str, names: &[String]) {
    let mut table = BAND_NAMES.write().unwrap_or_else(|poison| poison.into_inner());
    if names.is_empty() { table.remove(product); } else { table.insert(product.to_owned(), names.to_vec()); }
}

/// The names [`name_bands`] gave `product`, when there is one for each of `bands` bands.
pub(crate) fn band_names(product: &str, bands: usize) -> Vec<String> {
    let table = BAND_NAMES.read().unwrap_or_else(|poison| poison.into_inner());
    table.get(product).filter(|names| names.len() == bands).cloned().unwrap_or_default()
}

impl LeveledColormap {
    /// One colour a band, the fill and the legend the same list: what a map
    /// whose cells are read against the bar one by one is painted with.
    ///
    /// WHAT BREAKAGE THIS PREVENTS (gate law): a colour on the map that the
    /// bar does not have. The dense plot styles cut each band of a stepped
    /// scale in sixteen for the fill and leave the bar its own bands, each in
    /// the colour of its lower edge. A cell was then painted between two of
    /// the bar's colours, and the colour of a value past the top was nowhere
    /// on the bar.
    pub(crate) fn listed(
        palette: &[Rgba],
        levels: &[f64],
        extend: Extend,
        mask_below: Option<f64>,
    ) -> Self {
        let mut cmap = Self::categories(palette, levels, extend, mask_below);
        cmap.categories = false;
        cmap
    }

    /// The colours values past the low and the high end of the bar take.
    pub fn end_colors(&self) -> [Rgba; 2] {
        let first = self.colors.first().copied().unwrap_or(Rgba::TRANSPARENT);
        let last = self.colors.last().copied().unwrap_or(Rgba::TRANSPARENT);
        [self.under_color.unwrap_or(first), self.over_color.unwrap_or(last)]
    }

    /// A category colormap: one interval per code, one colour per interval,
    /// and nothing densified. `levels` are the band edges, so for integer
    /// codes they sit halfway between codes. The palette is spread across
    /// the bands end to end, so two codes never share a colour while there
    /// are at least as many palette steps as codes; the legend is the fill,
    /// field for field, so a band's colour on the bar is the colour its code
    /// takes on the map under every plot style.
    fn categories(
        palette: &[Rgba],
        levels: &[f64],
        extend: Extend,
        mask_below: Option<f64>,
    ) -> Self {
        let n_intervals = levels.len().saturating_sub(1);
        let colors = if n_intervals == 0 || palette.is_empty() {
            vec![]
        } else if palette.len() == n_intervals {
            palette.to_vec()
        } else {
            lerp_rgba(palette, n_intervals)
        };
        let under_color = match extend {
            Extend::Min | Extend::Both => colors.first().copied(),
            Extend::Neither | Extend::Max => None,
        };
        let over_color = match extend {
            Extend::Max | Extend::Both => colors.last().copied(),
            Extend::Neither | Extend::Min => None,
        };
        Self {
            levels: levels.to_vec(),
            colors: colors.clone(),
            legend_levels: levels.to_vec(),
            legend_colors: colors,
            under_color,
            over_color,
            mask_below,
            categories: true,
            equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        }
    }

    /// The value each legend band stands for when this is a category
    /// colormap: the centre of every band, which for integer codes is the
    /// code itself. `None` for any other colormap, whose ticks label edges.
    pub fn category_codes(&self) -> Option<Vec<f64>> {
        if !self.categories {
            return None;
        }
        let levels = self.legend_levels_for_display();
        Some(
            levels
                .windows(2)
                .map(|band| (band[0] + band[1]) * 0.5)
                .collect(),
        )
    }

    /// Map a data value to a colour.
    pub fn map(&self, value: f64) -> Rgba {
        if value.is_nan() {
            return Rgba::TRANSPARENT;
        }
        if let Some(mb) = self.mask_below {
            if value < mb {
                return Rgba::TRANSPARENT;
            }
        }
        if self.levels.is_empty() || self.colors.is_empty() {
            return Rgba::TRANSPARENT;
        }
        // Below first level
        if value < self.levels[0] {
            return self.under_color.unwrap_or(Rgba::TRANSPARENT);
        }
        let n_intervals = self.levels.len() - 1;
        let idx = self.levels.partition_point(|level| *level <= value);
        if idx <= n_intervals {
            return self.colors[idx.saturating_sub(1).min(self.colors.len() - 1)];
        }
        // Value == last level or above
        if value >= self.levels[n_intervals] {
            return self
                .over_color
                .unwrap_or(self.colors[self.colors.len() - 1]);
        }
        // Exact match on last boundary → last interval
        self.colors[self.colors.len() - 1]
    }

    /// Build from a palette (list of colours) and levels.
    ///
    /// Samples `palette` to produce one colour per interval, matching
    /// matplotlib's behaviour with `contourf(levels=..., cmap=cmap)`.
    pub fn from_palette_with_options(
        palette: &[Rgba],
        levels: &[f64],
        extend: Extend,
        mask_below: Option<f64>,
        options: ColormapBuildOptions,
    ) -> Self {
        if matches!(options.legend.mode, LegendMode::Categories | LegendMode::Thresholds | LegendMode::FlatSteps) {
            let mut cmap = Self::categories(palette, levels, extend, mask_below);
            cmap.categories = options.legend.mode == LegendMode::Categories;
            cmap.equal_bands = options.legend.mode == LegendMode::Thresholds;
            return cmap;
        }
        let dense_levels = densify_levels_with_density(levels, options.render_density.fill);
        let legend_levels = densify_levels_with_density(levels, options.legend.density);
        let n_intervals = if dense_levels.len() > 1 {
            dense_levels.len() - 1
        } else {
            0
        };
        if n_intervals == 0 || palette.is_empty() {
            return Self {
                levels: dense_levels,
                colors: vec![],
                legend_levels,
                legend_colors: vec![],
                under_color: None,
                over_color: None,
                mask_below,
                categories: false,
                equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
            };
        }

        // Matplotlib's ListedColormap samples discrete bins by numeric boundary
        // position, not by interval index. That matters for nonlinear level
        // arrays like EHI where low-end bins are intentionally narrower.
        let dense_palette =
            densify_palette_with_multiplier(palette, options.render_density.palette_multiplier);

        let sampled = sample_palette_for_levels(&dense_palette, &dense_levels);
        let legend_colors = sample_palette_for_levels(&dense_palette, &legend_levels);

        let under_color = match extend {
            Extend::Min | Extend::Both => Some(sample_listed_palette(&dense_palette, 0.0)),
            Extend::Neither | Extend::Max => None,
        };
        let over_color = match extend {
            Extend::Max | Extend::Both => Some(sample_listed_palette(&dense_palette, 1.0)),
            Extend::Neither | Extend::Min => None,
        };

        Self {
            levels: dense_levels,
            colors: sampled,
            legend_levels,
            legend_colors,
            under_color,
            over_color,
            mask_below,
            categories: false,
            equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        }
    }

    pub fn from_palette(
        palette: &[Rgba],
        levels: &[f64],
        extend: Extend,
        mask_below: Option<f64>,
    ) -> Self {
        Self::from_palette_with_options(
            palette,
            levels,
            extend,
            mask_below,
            ColormapBuildOptions::default(),
        )
    }

    pub fn legend_levels_for_display(&self) -> &[f64] {
        if self.legend_levels.len() > 1 {
            &self.legend_levels
        } else {
            &self.levels
        }
    }

    /// Where `value` sits along the colour bar: 0 at the lowest legend level,
    /// 1 at the highest, clamped. Linear in value, except for an
    /// [`Self::equal_bands`] colormap, where each legend interval takes the
    /// same share of the bar and a value is placed linearly inside its own
    /// interval. `None` when the legend range is degenerate.
    pub fn legend_fraction(&self, value: f64) -> Option<f64> {
        let levels = self.legend_levels_for_display();
        let lo = *levels.first()?;
        let hi = *levels.last()?;
        if !(lo.is_finite() && hi.is_finite() && hi > lo) {
            return None;
        }
        if !self.equal_bands || levels.len() < 3 {
            return Some(((value - lo) / (hi - lo)).clamp(0.0, 1.0));
        }
        if value <= lo {
            return Some(0.0);
        }
        if value >= hi {
            return Some(1.0);
        }
        let last = levels.len() - 2;
        let band = levels
            .partition_point(|level| *level <= value)
            .saturating_sub(1)
            .min(last);
        let (a, b) = (levels[band], levels[band + 1]);
        let within = if b > a { ((value - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
        Some((band as f64 + within) / (last + 1) as f64)
    }

    /// The legend value at fraction `rel` along the colour bar, the inverse
    /// of [`Self::legend_fraction`]. `None` when the legend range is
    /// degenerate.
    pub fn legend_value_at(&self, rel: f64) -> Option<f64> {
        let levels = self.legend_levels_for_display();
        let lo = *levels.first()?;
        let hi = *levels.last()?;
        if !(lo.is_finite() && hi.is_finite() && hi > lo) {
            return None;
        }
        let rel = rel.clamp(0.0, 1.0);
        if !self.equal_bands || levels.len() < 3 {
            return Some(lo + rel * (hi - lo));
        }
        let bands = levels.len() - 1;
        let position = rel * bands as f64;
        let band = (position.floor() as usize).min(bands - 1);
        let within = position - band as f64;
        Some(levels[band] + within * (levels[band + 1] - levels[band]))
    }

    pub fn legend_colors_for_display(&self) -> &[Rgba] {
        if !self.legend_colors.is_empty() {
            &self.legend_colors
        } else {
            &self.colors
        }
    }
}

pub fn densify_discrete_scale(
    scale: &DiscreteColorScale,
    density: LevelDensity,
) -> DiscreteColorScale {
    let dense_levels = densify_levels_with_density(&scale.levels, density);
    if dense_levels == scale.levels {
        return scale.clone();
    }

    let palette = scale
        .colors
        .iter()
        .copied()
        .map(Into::into)
        .collect::<Vec<Rgba>>();
    let dense_palette = densify_palette_with_multiplier(&palette, PALETTE_RESOLUTION_MULTIPLIER);

    DiscreteColorScale {
        levels: dense_levels,
        colors: dense_palette.into_iter().map(Into::into).collect(),
        extend: scale.extend,
        mask_below: scale.mask_below,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ColormapBuildOptions, LEVEL_RESOLUTION_MULTIPLIER, LevelDensity, LeveledColormap,
        PALETTE_RESOLUTION_MULTIPLIER, densify_discrete_scale, densify_levels_with_density,
        densify_palette_with_multiplier,
    };
    use crate::{Color, DiscreteColorScale, ExtendMode, color::Rgba};

    #[test]
    fn palette_densification_increases_internal_resolution_eightfold() {
        let palette = vec![Rgba::new(0, 0, 0), Rgba::new(255, 255, 255)];
        let dense = densify_palette_with_multiplier(&palette, PALETTE_RESOLUTION_MULTIPLIER);
        assert_eq!(
            dense.len(),
            (palette.len() - 1) * PALETTE_RESOLUTION_MULTIPLIER + 1
        );
        assert_eq!(dense.first().copied(), Some(Rgba::new(0, 0, 0)));
        assert_eq!(dense.last().copied(), Some(Rgba::new(255, 255, 255)));
    }

    #[test]
    fn from_palette_uses_interpolated_midtones_not_just_anchor_colors() {
        let palette = vec![Rgba::new(0, 0, 0), Rgba::new(255, 255, 255)];
        let levels = vec![0.0, 1.0, 2.0];
        let cmap = LeveledColormap::from_palette(&palette, &levels, super::Extend::Neither, None);
        assert_eq!(cmap.colors.len(), 2);
        assert_eq!(cmap.colors[0], Rgba::new(0, 0, 0));
        assert!(cmap.colors[1].r > 0 && cmap.colors[1].r < 255);

        let more_levels = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let smoother = LeveledColormap::from_palette_with_options(
            &palette,
            &more_levels,
            super::Extend::Neither,
            None,
            ColormapBuildOptions {
                render_density: super::RenderDensity {
                    fill: LevelDensity::default(),
                    palette_multiplier: PALETTE_RESOLUTION_MULTIPLIER,
                },
                legend: super::LegendControls::default(),
            },
        );
        assert_eq!(smoother.colors.len(), 4);
        assert!(smoother.colors[1].r > 0 && smoother.colors[1].r < 255);
        assert!(smoother.colors[2].r > 0 && smoother.colors[2].r < 255);
    }

    #[test]
    fn level_densification_increases_visible_fill_intervals() {
        let levels = vec![0.0, 10.0, 20.0];
        assert_eq!(
            densify_levels_with_density(&levels, LevelDensity::fill_default()),
            levels
        );

        let more_levels = vec![0.0, 10.0, 20.0, 30.0, 40.0];
        let dense = densify_levels_with_density(&more_levels, LevelDensity::fill_default());
        assert_eq!(dense.first().copied(), Some(0.0));
        assert_eq!(dense.last().copied(), Some(40.0));
        assert_eq!(
            dense.len(),
            (more_levels.len() - 1) * LEVEL_RESOLUTION_MULTIPLIER + 1
        );
    }

    #[test]
    fn legend_density_defaults_to_original_levels() {
        let palette = vec![Rgba::new(0, 0, 0), Rgba::new(255, 255, 255)];
        let levels = vec![0.0, 10.0, 20.0, 30.0, 40.0];
        let cmap = LeveledColormap::from_palette_with_options(
            &palette,
            &levels,
            super::Extend::Neither,
            None,
            ColormapBuildOptions::default(),
        );
        assert_eq!(cmap.legend_levels, levels);
        assert_eq!(cmap.legend_colors.len(), levels.len() - 1);
        assert!(cmap.levels.len() > cmap.legend_levels.len());
    }

    #[test]
    fn nonlinear_levels_sample_palette_by_numeric_position() {
        let palette = vec![
            Rgba::new(0, 0, 0),
            Rgba::new(10, 10, 10),
            Rgba::new(20, 20, 20),
            Rgba::new(30, 30, 30),
            Rgba::new(40, 40, 40),
            Rgba::new(50, 50, 50),
            Rgba::new(60, 60, 60),
            Rgba::new(70, 70, 70),
        ];
        let levels = vec![0.0, 1.0, 2.0, 4.0, 8.0];

        let cmap = LeveledColormap::from_palette_with_options(
            &palette,
            &levels,
            super::Extend::Both,
            None,
            ColormapBuildOptions {
                render_density: super::RenderDensity {
                    fill: LevelDensity::default(),
                    palette_multiplier: 1,
                },
                legend: super::LegendControls::default(),
            },
        );

        assert_eq!(
            cmap.colors,
            vec![
                Rgba::new(0, 0, 0),
                Rgba::new(10, 10, 10),
                Rgba::new(20, 20, 20),
                Rgba::new(40, 40, 40),
            ]
        );
        assert_eq!(cmap.under_color, Some(Rgba::new(0, 0, 0)));
        assert_eq!(cmap.over_color, Some(Rgba::new(70, 70, 70)));
    }

    #[test]
    fn densify_discrete_scale_inserts_intermediate_intervals() {
        let scale = DiscreteColorScale {
            levels: vec![0.0, 2.0, 4.0],
            colors: vec![Color::rgba(0, 0, 0, 255), Color::rgba(255, 255, 255, 255)],
            extend: ExtendMode::Neither,
            mask_below: None,
        };
        let dense = densify_discrete_scale(
            &scale,
            LevelDensity {
                multiplier: 2,
                min_source_level_count: 2,
            },
        );
        assert_eq!(dense.levels, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        assert!(dense.colors.len() >= dense.levels.len() - 1);
    }

    /// The snowfall bar (0.1 .. 60 in): a threshold legend gives every band
    /// the same share of the bar, so the 0.1-0.5 in band is as tall as the
    /// 48-60 in band instead of 0.7 % of the bar.
    #[test]
    fn threshold_legend_gives_every_band_the_same_length() {
        use super::{LegendControls, LegendMode};
        let levels = vec![0.1, 0.5, 1., 2., 3., 4., 6., 8., 10., 12., 18., 24., 30., 36., 48., 60.];
        let palette = vec![Rgba::new(0, 0, 0), Rgba::new(255, 255, 255)];
        let options = ColormapBuildOptions {
            legend: LegendControls { mode: LegendMode::Thresholds, ..LegendControls::default() },
            ..ColormapBuildOptions::default()
        };
        let cmap = LeveledColormap::from_palette_with_options(
            &palette, &levels, super::Extend::Max, Some(0.1), options);
        assert!(cmap.equal_bands);
        let bands = (levels.len() - 1) as f64;
        for (i, level) in levels.iter().enumerate() {
            let frac = cmap.legend_fraction(*level).unwrap();
            assert!((frac - i as f64 / bands).abs() < 1e-12, "{level}: {frac}");
            let back = cmap.legend_value_at(frac).unwrap();
            assert!((back - level).abs() < 1e-9, "{level} -> {back}");
        }
        // Inside a band the place is linear in value.
        assert!((cmap.legend_fraction(0.3).unwrap() - 0.5 / bands).abs() < 1e-12);
        // A stepped legend keeps its linear-by-value placement.
        let stepped = LeveledColormap::from_palette(&palette, &levels, super::Extend::Max, None);
        assert!(!stepped.equal_bands);
        assert!((stepped.legend_fraction(30.05).unwrap() - 0.5).abs() < 1e-9);
    }
}
