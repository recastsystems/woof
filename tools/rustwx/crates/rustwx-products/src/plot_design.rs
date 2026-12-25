use rayon::prelude::*;
use rustwx_core::{CanonicalField, FieldSelector, VerticalSelector};
use rustwx_models::{PlotRecipe, RenderStyle};
use rustwx_render::{
    Color, ColorScale, ContourFillLayer, ContourLayer, ContourLinePattern, DiscreteColorScale,
    DomainFrame,
    DomainFrameSource, ExtendMode, LegendControls, LegendMode, LevelDensity, MapRenderRequest,
    ProductVisualMode, RenderDensity, WindStreamlineStyle,
    weather::{
        WeatherPalette, dewpoint_palette_celsius_for_levels, temperature_palette_cropped_f,
        weather_palette, winds_palette_segments,
    },
};

#[derive(Debug, Clone, Copy)]
pub struct StaticPlotDesign {
    pub bounds: (f64, f64, f64, f64),
    pub visual_mode: ProductVisualMode,
    pub overlay_only: bool,
}

impl StaticPlotDesign {
    pub fn new(bounds: (f64, f64, f64, f64), visual_mode: ProductVisualMode) -> Self {
        Self {
            bounds,
            visual_mode,
            overlay_only: false,
        }
    }

    pub fn overlay_only(mut self, overlay_only: bool) -> Self {
        self.overlay_only = overlay_only;
        self
    }

    pub fn apply_to_request(self, request: &mut MapRenderRequest) {
        apply_static_map_design(request, self.bounds, self.visual_mode, self.overlay_only);
    }
}

pub fn longitude_bounds_span_deg(bounds: (f64, f64, f64, f64)) -> f64 {
    let raw_span = (bounds.1 - bounds.0).abs();
    if raw_span >= 359.0 {
        return raw_span.min(360.0);
    }

    let west = normalize_longitude_for_bounds(bounds.0);
    let east = normalize_longitude_for_bounds(bounds.1);
    if west <= east {
        east - west
    } else {
        east + 360.0 - west
    }
}

pub fn is_global_scale_domain(bounds: (f64, f64, f64, f64)) -> bool {
    let lat_span = (bounds.3 - bounds.2).abs();
    lat_span >= 100.0 && longitude_bounds_span_deg(bounds) >= 300.0
}

pub fn static_domain_frame_for_bounds(bounds: (f64, f64, f64, f64)) -> Option<DomainFrame> {
    if is_global_scale_domain(bounds) {
        None
    } else if straight_western_domain_frame_enabled(bounds) {
        Some(static_map_viewport_domain_frame())
    } else {
        Some(static_model_data_domain_frame())
    }
}

fn static_map_viewport_domain_frame() -> DomainFrame {
    DomainFrame {
        inset_px: 2,
        outline_width: 2,
        source: DomainFrameSource::MapViewport,
        ..DomainFrame::map_viewport_default()
    }
}

fn static_model_data_domain_frame() -> DomainFrame {
    DomainFrame {
        inset_px: 2,
        outline_width: 2,
        source: DomainFrameSource::ProjectedGrid,
        ..DomainFrame::map_viewport_default()
    }
}

/// The map-viewport frame (and with it the whitespace crop) for western
/// domains, only under the explicit `RUSTWX_STRAIGHT_WEST_PROJECTION`
/// opt-in.  It used to be the default inside a hard-coded western lat/lon
/// box, so the same domain shape came out cropped in one place and
/// letterboxed in another; the canvas is now sized from the grid.
fn straight_western_domain_frame_enabled(bounds: (f64, f64, f64, f64)) -> bool {
    let opted_in = std::env::var("RUSTWX_STRAIGHT_WEST_PROJECTION")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "mercator" | "straight" | "northup"
            )
        })
        .unwrap_or(false);
    opted_in && is_straight_western_domain_frame_candidate(bounds)
}

fn is_straight_western_domain_frame_candidate(bounds: (f64, f64, f64, f64)) -> bool {
    let west = normalize_longitude_for_bounds(bounds.0);
    let east = normalize_longitude_for_bounds(bounds.1);
    if west > east {
        return false;
    }
    let lat_span = (bounds.3 - bounds.2).abs();
    let lon_span = longitude_bounds_span_deg(bounds);
    bounds.2 >= 25.0
        && bounds.3 <= 55.0
        && west >= -130.0
        && west <= -115.0
        && east >= -123.0
        && east <= -104.0
        && lat_span >= 4.0
        && lon_span <= 28.0
}

pub fn apply_static_map_design(
    request: &mut MapRenderRequest,
    bounds: (f64, f64, f64, f64),
    visual_mode: ProductVisualMode,
    overlay_only: bool,
) {
    let rustwx_render::ProductKey::Named(name) = &request.field.product;
    request.units = map_units(name, &request.field.units);
    request.visual_mode = visual_mode;
    request.render_density = RenderDensity {
        fill: high_detail_fill_density(),
        palette_multiplier: 4,
    };
    request.legend = LegendControls {
        density: LevelDensity::default(),
        mode: LegendMode::SmoothRamp,
    };
    if is_global_scale_domain(bounds) && !overlay_only {
        request.render_density = RenderDensity::default();
        request.legend = LegendControls {
            density: LevelDensity::default(),
            mode: LegendMode::SmoothRamp,
        };
    }
    request.domain_frame = static_domain_frame_for_bounds(bounds);
}

fn high_detail_fill_density() -> LevelDensity {
    LevelDensity {
        multiplier: 4,
        min_source_level_count: 2,
    }
}

/// Which hemisphere's sign convention a plot should be drawn in.
///
/// Only vorticity needs this today.  Absolute vorticity is dominated by
/// the planetary term `f = 2*omega*sin(lat)`, which changes sign at the
/// equator, so CYCLONIC rotation is positive in the north and negative
/// in the south.  A single fixed ramp can only give its structured
/// colours to one of those.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hemisphere {
    Northern,
    Southern,
}

impl Hemisphere {
    /// The hemisphere a domain sits in, from its (W, E, S, N) bounds.
    ///
    /// The midpoint of the latitude span, so a domain straddling the
    /// equator takes the side it mostly occupies rather than flipping on
    /// one row of cells.
    pub fn for_bounds(bounds: (f64, f64, f64, f64)) -> Self {
        if 0.5 * (bounds.2 + bounds.3) < 0.0 {
            Self::Southern
        } else {
            Self::Northern
        }
    }
}

/// The units a map's fill is drawn in (render-anywhere item 11, 22 Nov 2026).
///
/// THE BREAKAGE THIS PREVENTS: every map of a run over Singapore, Fiji, the
/// Cape, Svalbard or Lhasa was drawn in degrees Fahrenheit and inches, with
/// no way to ask for anything else, for users who read Celsius and
/// millimetres.
///
/// The rule: `RUSTWX_UNITS=us` or `RUSTWX_UNITS=metric` is obeyed as said.
/// Unset (or `auto`), a map is drawn in US units when its place lies in the
/// United States or a US territory and in metric units everywhere else.  The
/// place is `RUSTWX_UNITS_PLACE=<lat>,<lon>` when the caller names one (a
/// run's main region, so every view of one run shares one unit system), else
/// the map's own centre.  A whole-globe map with no named place keeps US
/// units, as before.  Metric means temperature and dewpoint in degrees C,
/// precipitable water and precipitation in mm, snow in cm.  Wind stays in
/// knots on every map, because barbs are drawn in knots by WMO convention and
/// a fill in another unit beside them would be read against them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitSystem {
    Us,
    Metric,
}

/// The renderer's unit switch: `us`, `metric` or `auto` (the default).
pub const UNITS_ENV: &str = "RUSTWX_UNITS";
/// The place `auto` judges by: `<lat>,<lon>` in degrees.
pub const UNITS_PLACE_ENV: &str = "RUSTWX_UNITS_PLACE";

thread_local! {
    static ACTIVE_UNIT_SYSTEM: std::cell::Cell<Option<UnitSystem>> = const { std::cell::Cell::new(None) };
}

/// The unit system of a program whose every picture is of one place ([`draw_every_map_in`]).
static PROCESS_UNIT_SYSTEM: std::sync::OnceLock<UnitSystem> = std::sync::OnceLock::new();

/// The unit system of the map this thread is building: the map's own ([`enter_unit_system`]), else the program's
/// ([`draw_every_map_in`]), else US, so the store viewer and every other caller read what they read before.
pub fn active_unit_system() -> UnitSystem {
    ACTIVE_UNIT_SYSTEM
        .with(|cell| cell.get())
        .or_else(|| PROCESS_UNIT_SYSTEM.get().copied())
        .unwrap_or(UnitSystem::Us)
}

/// Draw every picture of this program in `units`, on every thread: a program that compares, scores or pools runs over
/// one domain. The first call counts.
pub fn draw_every_map_in(units: UnitSystem) {
    let _ = PROCESS_UNIT_SYSTEM.set(units);
}

/// Restores the previous unit system when dropped.
pub struct UnitSystemGuard(Option<UnitSystem>);

impl Drop for UnitSystemGuard {
    fn drop(&mut self) {
        let previous = self.0;
        ACTIVE_UNIT_SYSTEM.with(|cell| cell.set(previous));
    }
}

/// Draw this thread's next map in `units` until the guard drops.
pub fn enter_unit_system(units: UnitSystem) -> UnitSystemGuard {
    UnitSystemGuard(ACTIVE_UNIT_SYSTEM.with(|cell| cell.replace(Some(units))))
}

impl UnitSystem {
    /// The unit system of a grid of points, by the rule on [`UnitSystem`]: its box is that of its finite points.
    pub fn for_points(lat: &[f32], lon: &[f32]) -> Self {
        let mut b = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for (&lat, &lon) in lat.iter().zip(lon).filter(|(lat, lon)| lat.is_finite() && lon.is_finite()) {
            let (lat, lon) = (f64::from(lat), f64::from(lon));
            b = (b.0.min(lon), b.1.max(lon), b.2.min(lat), b.3.max(lat));
        }
        if b.0 > b.1 {
            b = (-180.0, 180.0, -90.0, 90.0);
        }
        // A regional grid over the date line has points on both sides of 180 and none between: its box runs across it.
        let mid = lon.iter().filter(|lon| lon.abs() < 90.0).count();
        if b.1 - b.0 > 180.0 && mid == 0 && b.0 < 0.0 {
            let east = lon.iter().filter(|lon| **lon < 0.0).fold(f32::NEG_INFINITY, |a, b| a.max(*b));
            let west = lon.iter().filter(|lon| **lon > 0.0).fold(f32::INFINITY, |a, b| a.min(*b));
            b = (f64::from(west), f64::from(east), b.2, b.3);
        }
        Self::for_bounds(b)
    }

    /// The unit system for a map with (W, E, S, N) `bounds`, by the rule
    /// on [`UnitSystem`].
    pub fn for_bounds(bounds: (f64, f64, f64, f64)) -> Self {
        let named = std::env::var(UNITS_ENV).ok();
        let place = std::env::var(UNITS_PLACE_ENV).ok().and_then(|text| parse_lat_lon(&text));
        Self::resolve(named.as_deref(), place, bounds)
    }

    /// [`UnitSystem::for_bounds`] with the environment passed in.
    pub fn resolve(
        named: Option<&str>,
        place: Option<(f64, f64)>,
        bounds: (f64, f64, f64, f64),
    ) -> Self {
        match named.map(|text| text.trim().to_ascii_lowercase()).as_deref() {
            Some("us") | Some("imperial") => return Self::Us,
            Some("metric") | Some("si") => return Self::Metric,
            _ => {}
        }
        let (lat, lon) = match place {
            Some(place) => place,
            None if is_global_scale_domain(bounds) => return Self::Us,
            None => {
                let (west, east, south, north) = bounds;
                let mut east = east;
                if east < west {
                    east += 360.0;
                }
                (0.5 * (south + north), 0.5 * (west + east))
            }
        };
        if place_is_in_united_states(lat, lon) {
            Self::Us
        } else {
            Self::Metric
        }
    }
}

pub use rustwx_calc::places::place_is_in_united_states;
use rustwx_calc::places::parse_lat_lon;

/// Absolute-vorticity fill, in the sign convention of the hemisphere the
/// domain is in.
///
/// The northern ramp is `-40..60` with the RelVort palette, whose
/// structured half (orange -> red -> purple -> cyan) sits above zero
/// because that is where northern cyclonic vorticity is.  Rendered over
/// South America that produced a nearly uniform grey chart: the whole
/// synoptic cyclonic signal was negative, i.e. in the flat end of the
/// ramp, and the only coloured features were minor positive streaks --
/// the least significant signal on the plot (B-07).
///
/// The southern form is the northern one mirrored: the range reflects
/// about zero and the palette is reversed, so cyclonic rotation gets the
/// same colours, in the same order, that a northern forecaster reads.
/// The northern scale is returned unchanged, byte for byte.
fn vorticity_scale_for_hemisphere(hemisphere: Hemisphere) -> DiscreteColorScale {
    match hemisphere {
        Hemisphere::Northern => DiscreteColorScale {
            levels: range_step(-40.0, 60.1, 1.0),
            colors: weather_palette(WeatherPalette::RelVort),
            extend: ExtendMode::Both,
            mask_below: None,
        },
        Hemisphere::Southern => {
            let mut colors = weather_palette(WeatherPalette::RelVort);
            colors.reverse();
            DiscreteColorScale {
                levels: range_step(-60.0, 40.1, 1.0),
                colors,
                extend: ExtendMode::Both,
                mask_below: None,
            }
        }
    }
}

/// Signed wind component (kt), symmetric about zero: dark green at
/// `-max`, white across zero, dark red at `+max`.  Zero sits on a bin
/// boundary so calm is the two palest bins, never a coloured one.
fn wind_component_scale((max_kt, step_kt): (f64, f64)) -> DiscreteColorScale {
    let levels = range_step(-max_kt, max_kt + step_kt * 0.5, step_kt);
    let bins = levels.len().saturating_sub(1).max(1);
    let lerp = |a: u8, b: u8, t: f64| (a as f64 + (b as f64 - a as f64) * t).round() as u8;
    let colors = (0..bins)
        .map(|i| {
            let centre = (levels[i] + levels[(i + 1).min(levels.len() - 1)]) * 0.5;
            let t = (centre.abs() / max_kt).clamp(0.0, 1.0);
            if centre < 0.0 {
                Color::rgba(lerp(240, 0, t), lerp(250, 90, t), lerp(240, 30, t), 255)
            } else {
                Color::rgba(lerp(252, 120, t), lerp(240, 0, t), lerp(240, 10, t), 255)
            }
        })
        .collect();
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Both,
        mask_below: None,
    }
}

/// A fill on one smooth ladder from a fixed start, the same for every frame, view and run (never fitted to a
/// frame): every band is a colour of the ramp, none is clear, and the first is not white. The rows a whole globe
/// draws (27 Nov 2026): at globe scale the older `mslp_10m_winds` and `NNNmb_height_winds` fills, clear below 10 or
/// 20 kt with a white first band, read as a ragged mottle, and the absolute-vorticity table colours only the
/// northern hemisphere's cyclonic sign.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothFillRow {
    pub slug: &'static str,
    /// What the fill draws.
    pub fill: SmoothFill,
    /// First edge, last edge and step, in the fill's display units (kt, 10^-5 s^-1).
    pub ladder: (f64, f64, f64),
    /// `(value, [r, g, b])` anchors, linear in RGB between them; each band takes the colour at its middle, and a
    /// value past the last edge the top band's colour.
    pub anchors: &'static [(f64, [u8; 3])],
    /// The legend's tick step.
    pub tick_step: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothFill {
    /// The speed of the row's barb wind, kt (the row's filled field is the analysis it contours).
    CompanionWindSpeed,
    /// The filled field times the sign of the latitude, so cyclonic rotation is positive in both hemispheres
    /// (absolute vorticity is negative where the southern hemisphere's cyclones are). On the equator itself the
    /// field is drawn as it is.
    CyclonicSigned,
}

/// Mid-tone throughout, so black contours and white barbs both read over it: calm slate, then steel blue, teal,
/// green, yellow, orange, red, magenta, and a pale violet for the top.
const SURFACE_WIND_ANCHORS_KT: &[(f64, [u8; 3])] = &[
    (0.0, [92, 106, 124]),
    (10.0, [76, 128, 166]),
    (20.0, [58, 160, 166]),
    (30.0, [100, 184, 96]),
    (40.0, [226, 206, 70]),
    (50.0, [240, 140, 44]),
    (60.0, [212, 52, 46]),
    (70.0, [166, 34, 128]),
    (80.0, [212, 160, 230]),
];
/// 500 hPa: the same ramp over 0 to 160 kt; the jet core (over 90 kt) is red into magenta.
const WIND_500_ANCHORS_KT: &[(f64, [u8; 3])] = &[
    (0.0, [92, 106, 124]),
    (15.0, [76, 128, 166]),
    (30.0, [58, 160, 166]),
    (45.0, [100, 184, 96]),
    (60.0, [226, 206, 70]),
    (75.0, [240, 140, 44]),
    (90.0, [212, 52, 46]),
    (115.0, [166, 34, 128]),
    (160.0, [212, 160, 230]),
];
/// 300 and 250 hPa: the same ramp over 0 to 200 kt; the jet core (over 120 kt) is red into magenta.
const JET_ANCHORS_KT: &[(f64, [u8; 3])] = &[
    (0.0, [92, 106, 124]),
    (20.0, [76, 128, 166]),
    (40.0, [58, 160, 166]),
    (60.0, [100, 184, 96]),
    (80.0, [226, 206, 70]),
    (100.0, [240, 140, 44]),
    (120.0, [212, 52, 46]),
    (150.0, [166, 34, 128]),
    (200.0, [212, 160, 230]),
];
/// Cyclonic-positive absolute vorticity, 10^-5 s^-1. Below zero (anticyclonic beyond the planet's own spin) blue;
/// 0 to 14, the planet's own spin from the equator to the pole and weak relative vorticity, a neutral slate that
/// lightens poleward; from 16, net cyclonic spin anywhere on the globe (the pole's own is 14.6), the conventional
/// yellow, orange, red, magenta, purple of a 500 hPa vorticity chart.
const CYCLONIC_VORTICITY_ANCHORS: &[(f64, [u8; 3])] = &[
    (-20.0, [36, 66, 146]),
    (-8.0, [88, 128, 192]),
    (0.0, [108, 116, 128]),
    (8.0, [136, 140, 146]),
    (14.0, [172, 170, 162]),
    (17.0, [236, 212, 96]),
    (24.0, [244, 156, 48]),
    (32.0, [220, 66, 42]),
    (42.0, [170, 32, 122]),
    (52.0, [112, 42, 164]),
    (60.0, [212, 180, 238]),
];

/// The smooth-fill rows: each names its recipe row (rustwx-models), what its fill draws and its ladder.
pub const SMOOTH_FILL_ROWS: &[SmoothFillRow] = &[
    SmoothFillRow {
        slug: "mslp_10m_wind_speed",
        fill: SmoothFill::CompanionWindSpeed,
        ladder: (0.0, 80.0, 1.0),
        anchors: SURFACE_WIND_ANCHORS_KT,
        tick_step: 10.0,
    },
    SmoothFillRow {
        slug: "500mb_height_wind_speed",
        fill: SmoothFill::CompanionWindSpeed,
        ladder: (0.0, 160.0, 2.0),
        anchors: WIND_500_ANCHORS_KT,
        tick_step: 20.0,
    },
    SmoothFillRow {
        slug: "300mb_height_wind_speed",
        fill: SmoothFill::CompanionWindSpeed,
        ladder: (0.0, 200.0, 2.0),
        anchors: JET_ANCHORS_KT,
        tick_step: 20.0,
    },
    SmoothFillRow {
        slug: "250mb_height_wind_speed",
        fill: SmoothFill::CompanionWindSpeed,
        ladder: (0.0, 200.0, 2.0),
        anchors: JET_ANCHORS_KT,
        tick_step: 20.0,
    },
    SmoothFillRow {
        slug: "500mb_cyclonic_vorticity_height_winds",
        fill: SmoothFill::CyclonicSigned,
        ladder: (-20.0, 60.0, 1.0),
        anchors: CYCLONIC_VORTICITY_ANCHORS,
        tick_step: 10.0,
    },
];

/// The smooth-fill row of a recipe, if it has one.
pub fn smooth_fill_row(slug: &str) -> Option<&'static SmoothFillRow> {
    SMOOTH_FILL_ROWS.iter().find(|row| row.slug == slug)
}

/// A smooth-fill row's colour at `value`: linear in RGB between its anchors, held at the ends.
pub fn smooth_fill_color(row: &SmoothFillRow, value: f64) -> Color {
    let anchors = row.anchors;
    let (first, last) = (anchors[0], anchors[anchors.len() - 1]);
    let rgb = if value <= first.0 {
        first.1
    } else if value >= last.0 {
        last.1
    } else {
        let i = anchors.windows(2).position(|w| value >= w[0].0 && value <= w[1].0).unwrap_or(0);
        let ((a, ca), (b, cb)) = (anchors[i], anchors[i + 1]);
        let t = (value - a) / (b - a);
        let mix = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * t).round() as u8;
        [mix(ca[0], cb[0]), mix(ca[1], cb[1]), mix(ca[2], cb[2])]
    };
    Color::rgba(rgb[0], rgb[1], rgb[2], 255)
}

/// A smooth-fill row's ladder: its fixed edges, a colour per band, nothing masked. A wind (from 0) extends past
/// its top only; a signed fill both ways.
pub fn smooth_fill_scale(row: &SmoothFillRow) -> DiscreteColorScale {
    let (start, stop, step) = row.ladder;
    let levels = range_step(start, stop, step);
    let colors = levels.windows(2).map(|band| smooth_fill_color(row, 0.5 * (band[0] + band[1]))).collect();
    DiscreteColorScale {
        levels,
        colors,
        extend: match row.fill {
            SmoothFill::CompanionWindSpeed => ExtendMode::Max,
            SmoothFill::CyclonicSigned => ExtendMode::Both,
        },
        mask_below: None,
    }
}

/// The rows drawn only when named: never by `all` (`--products all`, the store catalog's `all`, the hex table
/// listing), always when asked for by slug on any run and any view. New capabilities ship opt-in; these rows are
/// the globe chart rows of 27 Nov 2026 (the smooth fills above, and isobars over 2 m temperature).
pub const NAMED_ONLY_ROWS: &[&str] = &[
    "mslp_10m_wind_speed",
    "500mb_height_wind_speed",
    "300mb_height_wind_speed",
    "250mb_height_wind_speed",
    "500mb_cyclonic_vorticity_height_winds",
    "2m_temperature_mslp_isobars",
];

/// The experimental rows (3.0.15, opt-in): the single run's winter maps by precipitation type, the 24 h snowfalls and
/// the NBM-ratio snowfall. Drawn only when named ([`row_is_named_only`]) or with the `experimental` product keyword
/// ([`EXPERIMENTAL_KEYWORD`]); `all` draws what 3.0.14 drew.
/// WHAT BREAKAGE THIS PREVENTS: a new capability on by default. With these rows in `all`, `woof render --products
/// all` drew 170 maps where 3.0.14 drew 165, and the event recipes priced with the larger picture count wrote their
/// histories at a coarser interval (13 of 84 rows).
pub const EXPERIMENTAL_ROWS: &[&str] = &[
    "snow_nbm_window",
    "snowfall_10to1_24h",
    "snowfall_kuchera_24h",
    "snowfall_explicit_24h",
    "snowfall_nbm_24h",
    "snow_liquid_accumulation",
    "ice_pellets_accumulation",
    "freezing_rain_accumulation",
    "rain_accumulation",
];

/// The product keyword that draws [`EXPERIMENTAL_ROWS`] (`--products experimental`, or `--products all,experimental`
/// for everything `all` draws and the experimental rows).
pub const EXPERIMENTAL_KEYWORD: &str = "experimental";

/// Whether a row is one of the experimental rows ([`EXPERIMENTAL_ROWS`]).
pub fn row_is_experimental(slug: &str) -> bool {
    EXPERIMENTAL_ROWS.contains(&slug)
}

/// Whether a row is drawn only when named ([`NAMED_ONLY_ROWS`], [`EXPERIMENTAL_ROWS`]).
pub fn row_is_named_only(slug: &str) -> bool {
    NAMED_ONLY_ROWS.contains(&slug) || row_is_experimental(slug)
}

/// A row's own contour drawing, where it differs from the field's operational one
/// ([`operational_contour_layer_for_values`], which keeps drawing every older row byte for byte): its levels, which
/// of them are labelled, and how the field is prepared before it is contoured. The colour, width, labels and highs
/// and lows stay the field's operational ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowContours {
    pub slug: &'static str,
    /// First level, last level and interval, in the contour's display units (hPa, dam); both ends drawn.
    pub levels: (f64, f64, f64),
    /// Every n-th level from the first is labelled (and drawn heavier); `None` labels every level.
    pub major_every: Option<usize>,
    /// The field is smoothed with a Gaussian of this standard deviation (km) before it is contoured. A hex mesh kept
    /// cell by cell holds one value over each cell's grid points, and a contour of it steps along the cell edges:
    /// a sawtooth wherever the grid is finer than the cells (poleward of about 50 degrees on a 0.125 degree view).
    pub smooth_km: f64,
    /// Sea-level pressure over high ground (`None`: the field is contoured everywhere it has a value).
    pub high_ground: Option<HighGround>,
}

/// How a row's isobars treat high ground. Sea-level pressure there is the surface pressure carried down through
/// ground that is not there; reduced cell by cell it is a field of small closed lows and highs that are not
/// weather (the black scribble over the Rockies, Greenland, Tibet and Antarctica at globe scale). Between the ramp's
/// two heights the smoothing grows to `smooth_km`; above `hide_above_m` no isobar is drawn (and no high or low is
/// marked), as on the operational charts that leave the high plateaus blank. Heights are of the model terrain
/// smoothed with a Gaussian of `terrain_smooth_km`, so the edge follows the plateau, not single peaks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HighGround {
    pub ramp_m: (f64, f64),
    pub smooth_km: f64,
    pub hide_above_m: f64,
    pub terrain_smooth_km: f64,
}

/// Isobars of the globe chart rows: 900 to 1084 hPa every 4 hPa, each labelled, as on a surface analysis (the
/// operational set, 960-1044 hPa every 2, left the deepest lows of a whole globe hollow: 936 to 946 hPa storms with
/// no isobar inside 960; and at 2 hPa a whole globe's isobars ran together).
const GLOBE_ISOBARS: RowContours = RowContours {
    slug: "",
    levels: (900.0, 1084.0, 4.0),
    major_every: None,
    smooth_km: 15.0,
    high_ground: Some(HighGround { ramp_m: (500.0, 1500.0), smooth_km: 60.0, hide_above_m: 2500.0, terrain_smooth_km: 60.0 }),
};
/// 500 hPa heights every 6 dam, the labelled lines on multiples of 12 dam (540, 552, 564, 576: the lines US charts
/// label), 444 to 648 dam.
const HEIGHTS_500: RowContours =
    RowContours { slug: "", levels: (444.0, 648.0, 6.0), major_every: Some(2), smooth_km: 15.0, high_ground: None };

/// The rows that draw their contours their own way: each names its recipe row.
pub const ROW_CONTOURS: &[RowContours] = &[
    RowContours { slug: "mslp_10m_wind_speed", ..GLOBE_ISOBARS },
    RowContours { slug: "2m_temperature_mslp_isobars", ..GLOBE_ISOBARS },
    RowContours { slug: "500mb_height_wind_speed", ..HEIGHTS_500 },
    RowContours { slug: "500mb_cyclonic_vorticity_height_winds", ..HEIGHTS_500 },
    // 300 and 250 hPa every 12 dam, every line labelled: at 6 dam the lines of a jet merge into a black band at
    // globe scale.
    RowContours { slug: "300mb_height_wind_speed", levels: (768.0, 1008.0, 12.0), major_every: None, smooth_km: 15.0, high_ground: None },
    RowContours { slug: "250mb_height_wind_speed", levels: (852.0, 1128.0, 12.0), major_every: None, smooth_km: 15.0, high_ground: None },
];

/// A row's own contour drawing, if it has one.
pub fn row_contours(slug: &str) -> Option<&'static RowContours> {
    ROW_CONTOURS.iter().find(|row| row.slug == slug)
}

/// A row's contour layer for `values` (stored units) of `selector` on `grid`: the field's operational layer (colour,
/// width, labels, highs and lows, display units) with the row's levels and labelled levels, drawn from the field
/// prepared as the row says. `terrain` (m, the grid's) is read only by a row with a [`HighGround`]; without it the
/// row draws as over low ground everywhere.
pub fn row_contour_layer(
    row: &RowContours,
    selector: FieldSelector,
    values: &[f32],
    grid: &rustwx_core::LatLonGrid,
    terrain: Option<&[f32]>,
) -> Option<rustwx_render::ContourLayer> {
    let mut layer = operational_contour_layer_for_values(selector, values)?;
    let (nx, ny) = (grid.shape.nx, grid.shape.ny);
    let (lat, lon) = (&grid.lat_deg, &grid.lon_deg);
    layer.levels = range_step(row.levels.0, row.levels.1, row.levels.2);
    layer.major_every = row.major_every;
    // The row is a whole-globe chart's own: which levels it draws and labels does not depend on the map's scale.
    if let Some(rules) = layer.rules.as_mut() {
        rules.label_all_up_to = 0;
        rules.halve_below_km = [0, 0];
        rules.wide_every = 1;
    }
    if layer.data.len() != nx * ny || lat.len() != nx * ny || lon.len() != nx * ny {
        return Some(layer);
    }
    let fine = smooth_on_grid_km(&layer.data, lat, lon, nx, ny, row.smooth_km);
    layer.data = match (row.high_ground, terrain) {
        (Some(high), Some(terrain)) if terrain.len() == nx * ny => {
            let ground = smooth_on_grid_km(terrain, lat, lon, nx, ny, high.terrain_smooth_km);
            let (z0, z1) = high.ramp_m;
            let weight = |z: f32| (((z as f64) - z0) / (z1 - z0)).clamp(0.0, 1.0) as f32;
            let coarse = ground
                .iter()
                .any(|z| weight(*z) > 0.0)
                .then(|| smooth_on_grid_km(&layer.data, lat, lon, nx, ny, high.smooth_km));
            fine.iter()
                .enumerate()
                .map(|(k, &v)| {
                    let z = ground[k];
                    if z.is_finite() && (z as f64) > high.hide_above_m {
                        return f32::NAN;
                    }
                    match &coarse {
                        Some(c) if z.is_finite() => {
                            let w = weight(z);
                            v * (1.0 - w) + c[k] * w
                        }
                        _ => v,
                    }
                })
                .collect()
        }
        _ => fine,
    };
    Some(layer)
}

/// `values` on a structured grid (row-major, `nx` by `ny`, with each point's latitude and longitude) smoothed with
/// a Gaussian of standard deviation `sigma_km` on the ground: one pass along the rows and one along the columns,
/// each row's (column's) spacing in km taken from its points' own coordinates, so a latitude-longitude grid is
/// smoothed by the same distance at every latitude. A point without a value stays without one, and points without
/// a value take no part in their neighbours' averages. Each pass reaches at most 3 standard deviations (and 400
/// points) each side, and stops at the grid's edge.
pub fn smooth_on_grid_km(values: &[f32], lat: &[f32], lon: &[f32], nx: usize, ny: usize, sigma_km: f64) -> Vec<f32> {
    if !(sigma_km > 0.0) || nx < 2 || ny < 2 || values.len() != nx * ny || lat.len() != nx * ny || lon.len() != nx * ny {
        return values.to_vec();
    }
    let km = |a: usize, b: usize| -> f64 {
        let (p1, p2) = ((lat[a] as f64).to_radians(), (lat[b] as f64).to_radians());
        let dl = ((lon[b] as f64 - lon[a] as f64 + 540.0).rem_euclid(360.0) - 180.0).to_radians();
        let h = ((p2 - p1) * 0.5).sin().powi(2) + p1.cos() * p2.cos() * (dl * 0.5).sin().powi(2);
        2.0 * 6371.229 * h.sqrt().min(1.0).asin()
    };
    // One line's spacing: the median of its neighbour distances.
    let median = |mut d: Vec<f64>| -> f64 {
        d.retain(|x| x.is_finite() && *x > 0.0);
        if d.is_empty() {
            return f64::NAN;
        }
        d.sort_by(f64::total_cmp);
        d[d.len() / 2]
    };
    let weights = |spacing: f64| -> Vec<f32> {
        if !(spacing > 0.0) {
            return vec![1.0];
        }
        let s = sigma_km / spacing;
        let half = ((3.0 * s).ceil() as usize).min(400);
        (0..=half).map(|k| (-0.5 * (k as f64 / s).powi(2)).exp() as f32).collect()
    };
    let pass = |src: &[f32], line_len: usize, lines: usize, at: &(dyn Fn(usize, usize) -> usize + Sync), w: &[Vec<f32>]| -> Vec<f32> {
        let mut out = src.to_vec();
        let rows: Vec<Vec<(usize, f32)>> = (0..lines)
            .into_par_iter()
            .map(|line| {
                let w = &w[line];
                (0..line_len)
                    .map(|i| {
                        let centre = src[at(line, i)];
                        if !centre.is_finite() {
                            return (at(line, i), centre);
                        }
                        let (mut sum, mut weight) = (0.0f64, 0.0f64);
                        let half = w.len() - 1;
                        let lo = i.saturating_sub(half);
                        let hi = (i + half).min(line_len - 1);
                        for j in lo..=hi {
                            let v = src[at(line, j)];
                            if v.is_finite() {
                                let k = w[i.abs_diff(j)] as f64;
                                sum += k * v as f64;
                                weight += k;
                            }
                        }
                        (at(line, i), (sum / weight) as f32)
                    })
                    .collect()
            })
            .collect();
        for row in rows {
            for (k, v) in row {
                out[k] = v;
            }
        }
        out
    };
    let along_rows: Vec<Vec<f32>> = (0..ny)
        .map(|j| weights(median((0..nx - 1).map(|i| km(j * nx + i, j * nx + i + 1)).collect())))
        .collect();
    let along_cols: Vec<Vec<f32>> = (0..nx)
        .map(|i| weights(median((0..ny - 1).map(|j| km(j * nx + i, (j + 1) * nx + i)).collect())))
        .collect();
    let x = pass(values, nx, ny, &|line, i| line * nx + i, &along_rows);
    pass(&x, ny, nx, &|line, j| j * nx + line, &along_cols)
}

pub fn operational_fill_scale_for_recipe(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
) -> ColorScale {
    operational_fill_scale_for_recipe_in(
        recipe, filled_selector, Hemisphere::Northern)
}

pub fn operational_fill_scale_for_recipe_in(
    recipe: &PlotRecipe,
    filled_selector: FieldSelector,
    hemisphere: Hemisphere,
) -> ColorScale {
    // A smooth-fill row's one ladder, whatever the hemisphere or frame.
    if let Some(row) = smooth_fill_row(recipe.slug) {
        return ColorScale::Discrete(smooth_fill_scale(row));
    }
    let moisture_levels = match filled_selector.field {
        CanonicalField::IvtMagnitude | CanonicalField::FullColumnIvtMagnitude => Some(vec![0.,100.,250.,500.,750.,1000.,1250.,1500.,2000.]),
        CanonicalField::IvtEastward | CanonicalField::IvtNorthward | CanonicalField::FullColumnIvtEastward | CanonicalField::FullColumnIvtNorthward
            | CanonicalField::IntegratedVaporTransportU | CanonicalField::IntegratedVaporTransportV => Some(vec![-2000.,-1500.,-1000.,-750.,-500.,-250.,0.,250.,500.,750.,1000.,1500.,2000.]),
        CanonicalField::IntegratedWaterVapour => Some(vec![0.,5.,10.,15.,20.,25.,30.,35.,40.,50.,60.,70.]),
        _ if recipe.slug == "freezing_level" => Some(vec![0.,500.,1000.,1500.,2000.,2500.,3000.,3500.,4000.,5000.,6000.]),
        _ => None,
    };
    if let Some(levels)=moisture_levels {
        let signed=matches!(filled_selector.field,CanonicalField::IvtEastward|CanonicalField::IvtNorthward|CanonicalField::FullColumnIvtEastward|CanonicalField::FullColumnIvtNorthward|CanonicalField::IntegratedVaporTransportU|CanonicalField::IntegratedVaporTransportV);
        return ColorScale::Discrete(DiscreteColorScale {levels,colors:weather_palette(if signed {WeatherPalette::Advection} else if recipe.slug=="freezing_level" {WeatherPalette::IsothermHeight} else {WeatherPalette::Rh}),extend:ExtendMode::Both,mask_below:None});
    }

    if recipe.slug == "mslp_10m_winds" || recipe.slug == "gefs_avg_mslp_10m_winds" {
        return ColorScale::Discrete(ten_meter_wind_speed_scale());
    }

    if recipe.slug == "10m_wind_gusts" {
        return ColorScale::Discrete(strong_wind_scale());
    }

    if recipe.slug == "10m_wind_speed_and_direction" {
        return ColorScale::Discrete(standalone_ten_meter_wind_speed_scale());
    }

    if filled_selector.field == CanonicalField::SmokeMassDensity {
        return ColorScale::Discrete(DiscreteColorScale {
            levels: vec![10.0, 20.0, 35.0, 55.0, 100.0, 150.0, 250.0, 500.0],
            colors: smoke_scale_colors(),
            extend: ExtendMode::Max,
            mask_below: Some(10.0),
        });
    }
    if filled_selector.field == CanonicalField::ColumnIntegratedSmoke {
        return ColorScale::Discrete(DiscreteColorScale {
            levels: vec![20.0, 40.0, 80.0, 160.0, 320.0],
            colors: smoke_scale_colors(),
            extend: ExtendMode::Max,
            mask_below: Some(20.0),
        });
    }

    let chem_scale = match recipe.style {
        RenderStyle::AirQualityPm25 => Some(rustwx_render::theme::air_quality_scale(false)),
        RenderStyle::AirQualityOzone => Some(rustwx_render::theme::air_quality_scale(true)),
        RenderStyle::AerosolOpticalDepth => Some(rustwx_render::theme::aerosol_sequential_scale(true)),
        RenderStyle::DustConcentration => Some(rustwx_render::theme::aerosol_sequential_scale(false)),
        _ => None,
    };
    if let Some(scale) = chem_scale { return ColorScale::Discrete(scale); }

    let discrete = match recipe.style {
        RenderStyle::WeatherTemperature => temperature_ladder(filled_selector.vertical).scale(),
        RenderStyle::WeatherReflectivity | RenderStyle::WeatherRadarReflectivity => {
            reflectivity_dbz_scale()
        }
        RenderStyle::WeatherSpecificHumidity => DiscreteColorScale {
            levels: range_step(0.0, 20.1, 1.0),
            colors: weather_palette(WeatherPalette::Rh),
            extend: ExtendMode::Max, mask_below: None,
        },
        RenderStyle::WeatherOmega => DiscreteColorScale {
            levels: range_step(-2.0, 2.01, 0.1),
            colors: weather_palette(WeatherPalette::Advection),
            extend: ExtendMode::Both, mask_below: None,
        },
        RenderStyle::WeatherRh => relative_humidity_scale_for_selector(filled_selector),
        RenderStyle::WeatherProbability => DiscreteColorScale {
            levels: range_step(0.0, 101.0, 1.0),
            colors: weather_palette(WeatherPalette::Rh),
            extend: ExtendMode::Both,
            mask_below: None,
        },
        RenderStyle::WeatherVorticity => vorticity_scale_for_hemisphere(hemisphere),
        RenderStyle::WeatherDewpoint => dewpoint_scale_for_selector(filled_selector),
        RenderStyle::WeatherPressure => mslp_pressure_fill_scale(),
        RenderStyle::WeatherHeight => DiscreteColorScale {
            levels: match filled_selector.vertical {
                VerticalSelector::IsobaricHpa(200) | VerticalSelector::IsobaricHpa(250) => {
                    range_step(50.0, 170.0, 5.0)
                }
                VerticalSelector::IsobaricHpa(300) => range_step(20.0, 160.0, 5.0),
                VerticalSelector::IsobaricHpa(500) => range_step(20.0, 140.0, 5.0),
                VerticalSelector::IsobaricHpa(700) => range_step(20.0, 80.0, 5.0),
                VerticalSelector::IsobaricHpa(850) | VerticalSelector::IsobaricHpa(925) => {
                    range_step(20.0, 80.0, 5.0)
                }
                _ => range_step(10.0, 71.0, 1.0),
            },
            colors: match filled_selector.vertical {
                VerticalSelector::IsobaricHpa(200) | VerticalSelector::IsobaricHpa(250) => {
                    winds_palette_segments(120)
                }
                VerticalSelector::IsobaricHpa(300) => winds_palette_segments(100),
                VerticalSelector::IsobaricHpa(500) => winds_palette_segments(100),
                VerticalSelector::IsobaricHpa(700)
                | VerticalSelector::IsobaricHpa(850)
                | VerticalSelector::IsobaricHpa(925) => winds_palette_segments(70),
                _ => winds_palette_segments(60),
            },
            extend: ExtendMode::Both,
            mask_below: Some(match filled_selector.vertical {
                VerticalSelector::IsobaricHpa(200) | VerticalSelector::IsobaricHpa(250) => 50.0,
                VerticalSelector::IsobaricHpa(300)
                | VerticalSelector::IsobaricHpa(500)
                | VerticalSelector::IsobaricHpa(700)
                | VerticalSelector::IsobaricHpa(850)
                | VerticalSelector::IsobaricHpa(925) => 20.0,
                _ => 10.0,
            }),
        },
        RenderStyle::WeatherWindGust | RenderStyle::WeatherWinds => {
            wind_speed_scale_for_selector(filled_selector)
        }
        // One signed m/s scale for both heights and every frame. Blue is
        // descent, near-zero is neutral, orange/red is ascent.
        RenderStyle::WeatherVerticalVelocity => DiscreteColorScale {
            levels: vec![-20.0, -10.0, -5.0, -2.0, -1.0, -0.5, -0.1,
                         0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            colors: vec![
                Color::rgba(8, 48, 107, 255), Color::rgba(8, 81, 156, 255),
                Color::rgba(33, 113, 181, 255), Color::rgba(66, 146, 198, 255),
                Color::rgba(107, 174, 214, 255), Color::rgba(158, 202, 225, 255),
                Color::rgba(198, 219, 239, 255), Color::rgba(245, 245, 245, 255),
                Color::rgba(254, 224, 182, 255), Color::rgba(253, 184, 99, 255),
                Color::rgba(244, 109, 67, 255), Color::rgba(215, 48, 39, 255),
                Color::rgba(178, 24, 43, 255), Color::rgba(128, 0, 38, 255),
                Color::rgba(77, 0, 25, 255),
            ],
            extend: ExtendMode::Both,
            mask_below: None,
        },
        RenderStyle::WeatherUh => DiscreteColorScale {
            // The low-level layers (WOOF uh-layers, 2026-11-02) run far weaker
            // than 2-5 km UH: on the 2024-05-06 outbreak 0-1 km peaked near 20
            // and 0-2 km near 135 m2/s2, so on the 0-400 bar their swaths were
            // near-white. 0-1 km takes the same palette over 0-100, 0-2 km over
            // 0-200; 0-3 km and 2-5 km keep 0-400.
            levels: match filled_selector.vertical {
                VerticalSelector::HeightAboveGroundLayerMeters { bottom_m: 0, top_m: 1000 } => {
                    let mut levels = range_step(0.0, 50.0, 1.25);
                    levels.extend(range_step(50.0, 100.25, 2.5).into_iter().skip(1));
                    levels
                }
                VerticalSelector::HeightAboveGroundLayerMeters { bottom_m: 0, top_m: 2000 } => {
                    let mut levels = range_step(0.0, 100.0, 2.5);
                    levels.extend(range_step(100.0, 200.5, 5.0).into_iter().skip(1));
                    levels
                }
                _ => {
                    let mut levels = range_step(0.0, 200.0, 5.0);
                    levels.extend(range_step(200.0, 401.0, 10.0).into_iter().skip(1));
                    levels
                }
            },
            colors: weather_palette(WeatherPalette::Uh),
            extend: ExtendMode::Both,
            mask_below: Some(0.0),
        },
        RenderStyle::WeatherTerrain => terrain_elevation_scale(),
        RenderStyle::WeatherWindComponent => wind_component_scale(match filled_selector.vertical {
            VerticalSelector::IsobaricHpa(level) if level <= 300 => (120.0, 10.0),
            VerticalSelector::IsobaricHpa(level) if level <= 500 => (90.0, 10.0),
            VerticalSelector::IsobaricHpa(_) => (60.0, 5.0),
            _ => (40.0, 4.0),
        }),
        RenderStyle::WeatherIsothermHeight => isotherm_height_scale(),
        RenderStyle::WeatherSupercooledWaterPath => supercooled_water_path_scale(),
        RenderStyle::WeatherHydrometeorMixingRatio => hydrometeor_mixing_ratio_scale(),
        RenderStyle::WeatherCloudCover => cloud_cover_scale(),
        RenderStyle::WeatherPrecipitableWater => precipitable_water_inches_scale(),
        RenderStyle::WeatherIvt => DiscreteColorScale {
            levels: vec![0., 100., 250., 500., 750., 1000., 1250., 1500., 2000.],
            colors: vec![Color::rgba(245,245,245,255), Color::rgba(202,233,246,255),
                Color::rgba(105,194,165,255), Color::rgba(55,150,65,255),
                Color::rgba(242,220,62,255), Color::rgba(244,151,40,255),
                Color::rgba(220,62,42,255), Color::rgba(142,45,144,255)],
            extend: ExtendMode::Max, mask_below: None,
        },
        RenderStyle::WeatherQpf if crate::qpf::is_total_qpf_recipe(recipe.slug) => crate::qpf::qpf_total_inches_scale(),
        // A window total takes its window's one scale (crate::qpf::qpf_window_inches_scale), as its windowed map and its
        // ensemble maps do.
        RenderStyle::WeatherQpf if recipe.slug == "1h_qpf" => crate::qpf::qpf_window_inches_scale(1),
        RenderStyle::WeatherQpf if recipe.slug == "gefs_avg_6h_qpf" => crate::qpf::qpf_window_inches_scale(6),
        RenderStyle::WeatherQpf => crate::qpf::qpf_inches_scale(),
        RenderStyle::WeatherSnowfall => crate::qpf::snowfall_inches_scale(),
        RenderStyle::WeatherIceLiquid => crate::qpf::ice_liquid_inches_scale(),
        RenderStyle::WeatherSnowDepth => crate::qpf::snow_depth_inches_scale(),
        RenderStyle::WeatherSnowDepthChange => {
            let mut scale = rustwx_render::difference::difference_scale(rustwx_render::difference::DifferenceTable::builtin(), 24.0);
            // Preserve sub-inch melt/settling without losing the storm-depth tails.
            scale.levels = vec![-24., -8., -2., -0.5, -0.1, 0., 0.1, 0.5, 2., 8., 24.];
            scale
        },
        RenderStyle::WeatherHail => DiscreteColorScale {
            levels: vec![0.0, 5.0, 10.0, 20.0, 25.4, 38.1, 50.8, 76.2, 101.6, 127.0, 152.4, 203.2],
            colors: weather_palette(WeatherPalette::Uh),
            extend: ExtendMode::Max,
            mask_below: Some(5.0),
        },
        // Binary flags (fog flag, categorical rain/snow/freezing rain/ice
        // pellets): one band per code, 0 and 1, drawn with the category
        // legend (`direct_recipe_render_controls`). The old 0-1 ramp
        // (levels 0, 0.5, 1) was densified like a continuous field, so the
        // bar read 0.1 .. 0.9 and the map blended pink fringes at every
        // 0/1 edge (R10 look, 2.9.4). The fog flag draws its 0 band; the
        // categorical precipitation flags keep masking false flags, so the
        // map shows only where the type is diagnosed.
        RenderStyle::WeatherCategorical => DiscreteColorScale {
            levels: vec![-0.5, 0.5, 1.5],
            colors: vec![
                Color::rgba(242, 242, 242, 255),
                Color::rgba(216, 34, 34, 255),
            ],
            extend: ExtendMode::Neither,
            mask_below: (filled_selector.field != CanonicalField::FogFlag).then_some(0.5),
        },
        // The aviation limits, in the metres a report gives them in: 200, 400 (1/4 mi), 800 (1/2), 1600 (1), 3200 (2),
        // 4800 (3), 8000 (5) and 16000 (10).  Reds are under a mile, orange and yellow under 3, greens under 5, blue
        // under 10, and clear air is near white.  THE BREAKAGE THIS PREVENTS (Great Lakes, 15 Feb 2014 06Z): the bar
        // stopped at 2 km, so 5.5 % of the map, snow between 1 and 3 miles, was drawn in clear air's own teal.
        RenderStyle::WeatherVisibility => DiscreteColorScale {
            levels: vec![0.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 4800.0, 8000.0, 16000.0],
            colors: vec![
                Color::rgba(103, 0, 31, 255), Color::rgba(165, 15, 21, 255),
                Color::rgba(222, 45, 38, 255), Color::rgba(251, 106, 74, 255),
                Color::rgba(253, 164, 60, 255), Color::rgba(254, 217, 118, 255),
                Color::rgba(161, 217, 155, 255), Color::rgba(158, 202, 225, 255),
                Color::rgba(241, 246, 250, 255),
            ],
            extend: ExtendMode::Max,
            mask_below: None,
        },
        RenderStyle::WeatherSatellite => DiscreteColorScale {
            levels: range_step(170.0, 321.0, 2.0),
            colors: weather_palette(WeatherPalette::SimIr),
            extend: ExtendMode::Both,
            mask_below: None,
        },
        RenderStyle::WeatherOlr => olr_scale(),
        // The model's own CAPE and CIN wear the tables the parcel CAPE and CIN charts wear.
        RenderStyle::WeatherCape => rustwx_render::weather::WeatherPreset::Cape.scale(),
        RenderStyle::WeatherCin => rustwx_render::weather::WeatherPreset::Cin.scale(),
        RenderStyle::WeatherWbgt => DiscreteColorScale {
            // Degrees F, 10 to 45 C in the steps the C ladder had.
            levels: range_step(50.0, 113.9, 1.8), colors: weather_palette(WeatherPalette::Temperature),
            extend: ExtendMode::Both, mask_below: None,
        },
        RenderStyle::WeatherHdw => DiscreteColorScale {
            levels: vec![0.0,10.0,25.0,50.0,100.0,150.0,200.0,300.0,400.0,600.0,800.0,1200.0], colors: weather_palette(WeatherPalette::Uh),
            extend: ExtendMode::Max, mask_below: None,
        },
        RenderStyle::WeatherHaines => DiscreteColorScale {
            levels: vec![1.5,2.5,3.5,4.5,5.5,6.5],
            colors: vec![Color::rgba(80,180,95,255), Color::rgba(245,220,70,255), Color::rgba(245,145,40,255), Color::rgba(220,55,40,255), Color::rgba(130,25,60,255)],
            extend: ExtendMode::Neither, mask_below: None,
        },
        RenderStyle::WeatherLightningThreat => DiscreteColorScale {
            // Threshold legend preserves weak, spatially sparse signals.
            levels: vec![0.0,0.001,0.01,0.05,0.1,0.25,0.5,1.0,2.0,5.0,10.0,20.0],
            colors: vec![Color::rgba(255,255,255,255), Color::rgba(170,220,245,255), Color::rgba(50,190,230,255), Color::rgba(40,100,210,255), Color::rgba(40,180,100,255), Color::rgba(245,220,50,255), Color::rgba(245,150,35,255), Color::rgba(225,55,40,255), Color::rgba(160,45,170,255), Color::rgba(230,100,190,255), Color::rgba(100,20,110,255)],
            extend: ExtendMode::Max, mask_below: None,
        },
        RenderStyle::WeatherFlashRate => DiscreteColorScale {
            // Domain-distributed PR92 rates can be much smaller than 1e-4.
            levels: vec![0.0,1e-7,1e-6,1e-5,1e-4,0.001,0.01,0.1,1.0],
            colors: vec![Color::rgba(255,255,255,255), Color::rgba(50,190,230,255), Color::rgba(40,100,210,255), Color::rgba(40,180,100,255), Color::rgba(245,150,35,255), Color::rgba(225,55,40,255), Color::rgba(160,45,170,255), Color::rgba(230,100,190,255)],
            extend: ExtendMode::Max, mask_below: None,
        },
        RenderStyle::WeatherLightning => DiscreteColorScale {
            levels: range_step(0.0, 20.5, 0.5),
            colors: weather_palette(WeatherPalette::Uh),
            extend: ExtendMode::Max,
            mask_below: Some(0.5),
        },
        _ => DiscreteColorScale {
            levels: range_step(-50.0, 5.0, 1.0),
            colors: weather_palette(WeatherPalette::Temperature),
            extend: ExtendMode::Both,
            mask_below: None,
        },
    };
    ColorScale::Discrete(if active_unit_system() == UnitSystem::Metric {
        metric_fill_scale(recipe, filled_selector, discrete)
    } else {
        discrete
    })
}

/// The metric map's scale of a recipe whose US scale is `us`. The US map's own unit says what changes: degrees F take
/// the Celsius ladders, inches their millimetre or centimetre classes under the same colours, and a map drawn in any
/// other unit (kt, dBZ, J/kg, a spread in K) is the same map in both systems.
fn metric_fill_scale(recipe: &PlotRecipe, selector: FieldSelector, us: DiscreteColorScale) -> DiscreteColorScale {
    match crate::direct::us_fill_units(recipe, selector) {
        Some("degF") => match recipe.style {
            RenderStyle::WeatherDewpoint => surface_dewpoint_celsius_scale(),
            RenderStyle::WeatherWbgt => {
                let mut scale = us;
                scale.levels.iter_mut().for_each(|f| *f = ((*f - 32.0) / 1.8 * 10.0).round() / 10.0);
                scale
            }
            _ => surface_temperature_celsius_scale(),
        },
        Some("in") if recipe.style == RenderStyle::WeatherPrecipitableWater => precipitable_water_mm_scale(),
        Some("in") if snow_is_measured_in_centimetres(recipe.style) => crate::qpf::in_centimetres(us),
        Some("in") => crate::qpf::in_millimetres(us),
        _ => us,
    }
}

/// The two units the product `name` (a recipe's slug, or the field name its scale is keyed by) is drawn in, when the
/// map in hand is drawn in `shown`: what a theme's colour steps are converted by. `None` for a product with one unit
/// everywhere, and for a name or a unit this crate does not draw. The difference of two maps goes by the name with
/// `_difference` after it.
pub fn map_units(name: &str, shown: &str) -> Option<rustwx_render::map_units::MapUnits> {
    if let Some(product) = name.strip_suffix("_difference") {
        return map_units(product, shown).map(rustwx_render::map_units::MapUnits::of_a_difference);
    }
    use rustwx_render::map_units::{MapUnits, UnitPair};
    let shown = unit_of_a_pair(shown)?;
    let metric = !matches!(shown, "in" | "degF");
    let window = crate::windowed::HrrrWindowedProduct::from_slug(name);
    let pair = if let Some((_, range)) = window.and_then(crate::windowed_decoder::surface_window_degrees) {
        if range { UnitPair::DegreesOfRange } else { UnitPair::Degrees }
    } else if window.is_some_and(|window| window.is_qpf()) {
        UnitPair::InchMillimetre
    } else if crate::derived::drawn_on_the_surface_temperature_ladder(name) {
        UnitPair::Degrees
    } else {
        recipe_unit_pair(name).or_else(|| NAMED_UNIT_PAIRS.read().ok()?.get(name).copied())?
    };
    let units = match pair {
        UnitPair::InchMillimetre => ["in", "mm"],
        UnitPair::InchCentimetre => ["in", "cm"],
        UnitPair::Degrees | UnitPair::DegreesOfRange => ["degF", "degC"],
    };
    (units[usize::from(metric)] == shown).then_some(MapUnits { pair, metric })
}

/// `text` as one of the units that come in pairs, whichever way it is spelled.
fn unit_of_a_pair(text: &str) -> Option<&'static str> {
    ["in", "mm", "cm", "degF", "degC"].into_iter().find(|unit| crate::direct::same_units(unit, text))
}

/// The pairs of the products a program names itself ([`name_unit_pair`]).
static NAMED_UNIT_PAIRS: std::sync::RwLock<std::collections::BTreeMap<String, rustwx_render::map_units::UnitPair>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// Say what two units the product `name` is drawn in, for a map this crate has no recipe of under that name: a stored
/// field (`var:NAME`), an ensemble's statistic, a comparison's panel. Before its request is designed.
///
/// THE BREAKAGE THIS PREVENTS: a stored field is drawn in mm or degrees C as a product is, but a theme's steps for it
/// stayed in inches or degrees F, so the map was one patch.
pub fn name_unit_pair(name: &str, pair: Option<rustwx_render::map_units::UnitPair>) {
    if let (Some(pair), Ok(mut pairs)) = (pair, NAMED_UNIT_PAIRS.write()) {
        pairs.insert(name.to_string(), pair);
    }
}

/// The unit pair of a map whose unit is `unit_of_map`, asked under each unit system. `None` when it is one unit in both.
pub fn unit_pair_drawn(unit_of_map: impl Fn() -> Option<String>) -> Option<rustwx_render::map_units::UnitPair> {
    use rustwx_render::map_units::UnitPair;
    let drawn = |units| {
        let _units = enter_unit_system(units);
        unit_of_a_pair(&unit_of_map()?)
    };
    match (drawn(UnitSystem::Us)?, drawn(UnitSystem::Metric)?) {
        ("in", "mm") => Some(UnitPair::InchMillimetre),
        ("in", "cm") => Some(UnitPair::InchCentimetre),
        ("degF", "degC") => Some(UnitPair::Degrees),
        _ => None,
    }
}

/// The unit pair of the direct recipe `name` is the slug of, else of the one that fills the field `name`.
fn recipe_unit_pair(name: &str) -> Option<rustwx_render::map_units::UnitPair> {
    use rustwx_render::map_units::UnitPair;
    let pair = |recipe: &PlotRecipe| match crate::direct::us_fill_units(recipe, recipe.filled.selector?) {
        Some("degF") => Some(UnitPair::Degrees),
        Some("in") if snow_is_measured_in_centimetres(recipe.style) => Some(UnitPair::InchCentimetre),
        Some("in") => Some(UnitPair::InchMillimetre),
        _ => None,
    };
    if let Some(recipe) = rustwx_models::plot_recipe(name) {
        return pair(recipe);
    }
    rustwx_models::built_in_plot_recipes()
        .iter()
        .filter(|recipe| recipe.filled.key == name || recipe.filled.selector.is_some_and(|s| s.key() == name))
        .find_map(pair)
}

/// Snow on the ground or fallen, a depth of snow: centimetres on a metric map. Every other amount is water: millimetres.
pub(crate) fn snow_is_measured_in_centimetres(style: RenderStyle) -> bool {
    matches!(style, RenderStyle::WeatherSnowfall | RenderStyle::WeatherSnowDepth | RenderStyle::WeatherSnowDepthChange)
}

/// The environment switch for the UH overlay shading: `0`, `off`, `false` or
/// `no` drops it and leaves the black contours alone, as every release up to
/// 2.9.13 drew them; `bright` shades with a light magenta-to-white ladder
/// instead of the default dark one; anything else (or unset) is the default.
pub const UH_FILL_ENV: &str = "RUSTWX_UH_FILL";

/// The translucent shading under an updraft-helicity overlay's contours
/// (shading inside the UH contours, the way most sites
/// draw UH tracks over reflectivity).  The ladder starts at the layer's
/// lowest contour, so the shading sits inside the outline, and darkens in
/// two more steps; the black outlines still draw on top.  2-5 km: 75, 150
/// and 250 m2/s2 (outline at 75); 0-1 km: 10, 20 and 40; 0-2 and 0-3 km:
/// 25, 50 and 75 (the outlines of [`operational_contour_layer_for_values`]).
/// `None` for every other field, and for UH when [`UH_FILL_ENV`] is off.
pub fn operational_contour_fill_for_values(
    selector: FieldSelector,
    values: &[f32],
) -> Option<ContourFillLayer> {
    if selector.field != CanonicalField::UpdraftHelicity {
        return None;
    }
    let colors = match uh_fill_style() {
        UhFillStyle::Off => return None,
        UhFillStyle::Dark => uh_fill_colors(),
        UhFillStyle::Bright => uh_fill_colors_bright(),
    };
    let levels = match selector.vertical {
        VerticalSelector::HeightAboveGroundLayerMeters {
            bottom_m: 2000,
            top_m: 5000,
        } => vec![75.0, 150.0, 250.0],
        VerticalSelector::HeightAboveGroundLayerMeters {
            bottom_m: 0,
            top_m: 1000,
        } => vec![10.0, 20.0, 40.0],
        VerticalSelector::HeightAboveGroundLayerMeters {
            bottom_m: 0,
            top_m: 2000 | 3000,
        } => vec![25.0, 50.0, 75.0],
        _ => return None,
    };
    Some(ContourFillLayer {
        data: values.to_vec(),
        levels,
        colors,
    })
}

/// Black at 35, 42 and 50 percent opacity: a shadow over the radar colours
/// that never reads as a reflectivity colour of its own.
fn uh_fill_colors() -> Vec<Color> {
    vec![
        Color::rgba(0, 0, 0, 89),
        Color::rgba(0, 0, 0, 107),
        Color::rgba(0, 0, 0, 128),
    ]
}

/// Light magenta to white at 45 percent opacity (`RUSTWX_UH_FILL=bright`):
/// a highlight that lifts the tracks off dark radar colours.
fn uh_fill_colors_bright() -> Vec<Color> {
    vec![
        Color::rgba(255, 150, 255, 115),
        Color::rgba(255, 200, 255, 115),
        Color::rgba(255, 255, 255, 115),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UhFillStyle {
    Off,
    Dark,
    Bright,
}

fn uh_fill_style() -> UhFillStyle {
    uh_fill_style_from(std::env::var(UH_FILL_ENV).ok().as_deref())
}

fn uh_fill_style_from(value: Option<&str>) -> UhFillStyle {
    match value.map(|value| value.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => UhFillStyle::Off,
        Some("bright") => UhFillStyle::Bright,
        _ => UhFillStyle::Dark,
    }
}

/// Below this a UH swath is not drawn, m2/s2: the weak-rotation haze that
/// filled every 2.9.13 swath map with grey streaks (25 is the lowest UH
/// threshold the operational ensembles chart).
pub const UH_TRACK_FLOOR: f64 = 25.0;

/// The UH tracks (2026-11-10, the companion of the shaded UH
/// overlays of 2026-11-05): a 2-5 km UH maximum over 1 h, 3 h or the
/// whole run (`uh_2to5km_1h_max`, `uh_2to5km_3h_max`, `uh_2to5km_run_max`)
/// keeps the UH colour ramp, drops the haze below [`UH_TRACK_FLOOR`] and is
/// outlined in black at 75 m2/s2, the line the shaded 2-5 km overlays draw
/// round their shading, so a track reads the same on both maps.
///
/// Looked at on a 3 km Arkansas run (2023-03-31 18Z, F006): the overlays'
/// translucent ladder on the swath maps' white ground gave three near-equal
/// greys and threw the swath's intensity away, so the ramp stays.
///
/// Leaves `request` alone with [`UH_FILL_ENV`] off: the 2.9.13 look, byte for
/// byte, as for the overlays.
pub fn apply_uh_track_style(request: &mut MapRenderRequest, values: &[f32]) {
    if uh_fill_style() == UhFillStyle::Off {
        return;
    }
    let mut scale = request.scale.resolved_discrete();
    scale.mask_below = Some(UH_TRACK_FLOOR);
    request.scale = ColorScale::Discrete(scale);
    request.contours = operational_contour_layer_for_values(
        FieldSelector::height_layer_agl(CanonicalField::UpdraftHelicity, 2000, 5000),
        values,
    )
    .into_iter()
    .collect();
}

/// The scale a contour layer's values are drawn at (times the stored units) and the units that gives: heights in
/// decametres, sea-level pressure in hectopascals, anything else as stored. One place, so the contour levels and a
/// second output's readout (the data tiles) cannot disagree.
pub fn operational_contour_units(selector: FieldSelector) -> (f32, String) {
    if selector.field == CanonicalField::GeopotentialHeight {
        (0.1, "dam".to_string())
    } else if selector.field == CanonicalField::PressureReducedToMeanSeaLevel {
        (0.01, "hPa".to_string())
    } else {
        (1.0, selector.native_units().to_string())
    }
}

/// One pressure level's height contours, in dam.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightContours {
    pub level_hpa: u16,
    /// First level, last level and interval; both ends drawn.
    pub levels: (f64, f64, f64),
    /// Every n-th level from the first is a heavier line, and the one labelled where the map shows many lines.
    pub major_every: usize,
    /// Half the interval on a map whose shorter side shows less ground than the first, in kilometres, a quarter below the
    /// second.
    pub halve_below_km: [u32; 2],
    /// On a wide map, the whole globe above all, every n-th level is drawn; 1 keeps the interval there.
    pub wide_every: usize,
    /// The width of the lines and of the heavier lines on a wide map, in pixels.
    pub wide_widths: (u32, u32),
}

/// The height contours of every pressure level a map draws them on: one row a level.
///
/// 700, 850 and 925 hPa every 3 dam, as on US analyses, 1.5 dam on a map under 800 km across (3 dam draws one line
/// there on a flat day, and 1.5 clutters a wider storm map) and 0.75 dam on a small area; 600 hPa and above every
/// 6 dam, which draws several on a region. The level and the view decide the interval and the hour's heights never do,
/// so a loop has one interval whichever worker draws which hour. On a wide map every row is 6 dam: at 3 dam the deep
/// lows of a global map are solid black, and lines heavier than 1 and 2 pixels blacken the jets at 500 hPa and above.
/// Each first level puts a 3 dam row's heavier lines on multiples of 6 dam, 12 when wide.
pub const HEIGHT_CONTOURS: &[HeightContours] = &[
    HeightContours { level_hpa: 200, levels: (1020.0, 1320.0, 6.0), major_every: 2, halve_below_km: [400, 150], wide_every: 1, wide_widths: (1, 2) },
    HeightContours { level_hpa: 250, levels: (900.0, 1200.0, 6.0), major_every: 2, halve_below_km: [400, 150], wide_every: 1, wide_widths: (1, 2) },
    HeightContours { level_hpa: 300, levels: (700.0, 1096.0, 6.0), major_every: 2, halve_below_km: [400, 150], wide_every: 1, wide_widths: (1, 2) },
    HeightContours { level_hpa: 500, levels: (450.0, 648.0, 6.0), major_every: 2, halve_below_km: [400, 150], wide_every: 1, wide_widths: (1, 2) },
    // 600 hPa stands near 4,200 m: 330-510 dam covers the polar winter to the tropics.
    HeightContours { level_hpa: 600, levels: (330.0, 510.0, 6.0), major_every: 2, halve_below_km: [400, 150], wide_every: 1, wide_widths: (1, 2) },
    HeightContours { level_hpa: 700, levels: (96.0, 402.0, 3.0), major_every: 2, halve_below_km: [800, 350], wide_every: 2, wide_widths: (2, 2) },
    HeightContours { level_hpa: 850, levels: (0.0, 201.0, 3.0), major_every: 2, halve_below_km: [800, 350], wide_every: 2, wide_widths: (2, 2) },
    // 925 hPa stands near 750 m, and below sea level in the deepest lows: from -36 dam.
    HeightContours { level_hpa: 925, levels: (-36.0, 120.0, 3.0), major_every: 2, halve_below_km: [800, 350], wide_every: 2, wide_widths: (2, 2) },
];

/// How every pressure level's height lines are drawn: heavier than the 1 px coast and border lines, cased (but on a
/// wide map, where casings hide a jet's colours), and never without a label.
const HEIGHT_LINE_WIDTH: u32 = 2;
const HEIGHT_MAJOR_LINE_WIDTH: u32 = 3;
const HEIGHT_LINE_RULES: rustwx_render::ContourRules = rustwx_render::ContourRules {
    casing_px: 1,
    halve_below_km: [0, 0],
    // A heavier line, its casings and a pixel of clear map.
    min_gap_px: 6,
    label_all_up_to: 8,
    always_label: true,
    min_ring_px: 12,
    // A 3 km map of the contiguous US is 3,200 km on its shorter side, the globe 20,000.
    wide_from_km: 4500,
    wide_every: 1,
    wide_widths: (1, 2),
    wide_marks: None,
};

/// How the isobars of every sea-level pressure map are drawn.
///
/// THE BREAKAGE THIS PREVENTS (hex whole-globe maps, 20 Dec 2026): isobars every 2 hPa, every second one heavy, ran
/// into solid black over the Southern Ocean and about every deep low.  A map of a continent or the globe draws every
/// 4 hPa in thin lines; on any other, lines closer than a few pixels are thinned as the height lines are.
const PRESSURE_LINE_RULES: rustwx_render::ContourRules = rustwx_render::ContourRules {
    casing_px: 0,
    halve_below_km: [0, 0],
    min_gap_px: 4,
    label_all_up_to: 8,
    always_label: true,
    min_ring_px: 12,
    wide_from_km: 4500,
    wide_every: 2,
    wide_widths: (1, 1),
    // Either side of the normal 1013 hPa.
    wide_marks: Some((1010, 1016)),
};

/// The speed of the key wind arrow, in knots, by the wind's level: the first row whose pressure is at or under the
/// wind's. A fixed speed a level, so that one length of arrow is one speed on every hour of a loop, whichever worker
/// draws it, and on every run of the level.
pub const WIND_ARROW_KEYS_KT: &[(u16, f64)] = &[(800, 30.0), (550, 50.0), (400, 75.0), (0, 100.0)];
/// The key for the wind at 10 m and every other height over the ground.
pub const SURFACE_WIND_ARROW_KEY_KT: f64 = 20.0;

/// The key wind arrow's speed for a wind at `vertical`, in knots.
pub fn wind_arrow_key_kt(vertical: rustwx_core::VerticalSelector) -> f64 {
    match vertical {
        rustwx_core::VerticalSelector::IsobaricHpa(level) => WIND_ARROW_KEYS_KT
            .iter()
            .find(|(from, _)| level >= *from)
            .map_or(SURFACE_WIND_ARROW_KEY_KT, |(_, kt)| *kt),
        _ => SURFACE_WIND_ARROW_KEY_KT,
    }
}

/// A pressure level's height contours, if maps draw them on it.
pub fn height_contours(selector: FieldSelector) -> Option<&'static HeightContours> {
    let FieldSelector { field: CanonicalField::GeopotentialHeight, vertical: rustwx_core::VerticalSelector::IsobaricHpa(level), .. } =
        selector
    else {
        return None;
    };
    HEIGHT_CONTOURS.iter().find(|row| row.level_hpa == level)
}

pub fn operational_contour_layer_for_values(
    selector: FieldSelector,
    values: &[f32],
) -> Option<ContourLayer> {
    let (scale, _) = operational_contour_units(selector);
    let data = if scale == 1.0 {
        values.to_vec()
    } else {
        values.iter().map(|value| value * scale).collect()
    };
    if let Some(row) = height_contours(selector) {
        return Some(ContourLayer {
            data,
            levels: range_step(row.levels.0, row.levels.1, row.levels.2),
            color: Color::rgba(0, 0, 0, 220),
            width: HEIGHT_LINE_WIDTH,
            labels: true,
            show_extrema: false,
            pattern: ContourLinePattern::Solid,
            major_every: Some(row.major_every),
            major_width: Some(HEIGHT_MAJOR_LINE_WIDTH),
            rules: Some(rustwx_render::ContourRules {
                halve_below_km: row.halve_below_km,
                wide_every: row.wide_every,
                wide_widths: row.wide_widths,
                ..HEIGHT_LINE_RULES
            }),
        });
    }
    let (levels, color, width, labels, major_every, major_width, show_extrema) = match selector {
        FieldSelector { field: CanonicalField::IvtMagnitude, .. } => (vec![250.0], Color::BLACK, 2, true, None, None, false),
        FieldSelector {
            field: CanonicalField::PressureReducedToMeanSeaLevel,
            ..
        } => {
            // A theme may name its own isobar set (the `tc` sheet: every
            // 4 hPa from 880 hPa); absent one, the operational 960-1045 hPa.
            let theme = rustwx_render::theme::active_theme();
            match theme.contour_levels("mslp") {
                Some(levels) => {
                    let (_, color, width, labels, major_every, major_width, show_extrema) =
                        operational_pressure_contour_policy(Vec::new());
                    (
                        levels.to_vec(),
                        color,
                        width,
                        labels,
                        theme.contour_label_every("mslp").or(major_every),
                        major_width,
                        show_extrema,
                    )
                }
                // From the deepest typhoon on record to the strongest winter high: a ladder that stopped at 960 hPa left
                // the middle of every deep low without a line.
                None => operational_pressure_contour_policy(range_step(864.0, 1086.0, 2.0)),
            }
        }
        FieldSelector {
            field: CanonicalField::UpdraftHelicity,
            vertical:
                rustwx_core::VerticalSelector::HeightAboveGroundLayerMeters {
                    bottom_m: 2000,
                    top_m: 5000,
                },
            ..
        } => (vec![75.0], Color::BLACK, 1, false, None, None, false),
        // The low-level layers (WOOF uh-layers, 2026-11-02) run weaker than
        // 2-5 km UH. 0-1 km: 10, 20 and 40 m2/s2 (a 3 km severe-day run,
        // 2024-05-06 00Z, peaked at 20 there against 276 at 2-5 km); 0-2 and
        // 0-3 km: 25, 50 and 75, the ensemble probability thresholds.
        FieldSelector {
            field: CanonicalField::UpdraftHelicity,
            vertical:
                rustwx_core::VerticalSelector::HeightAboveGroundLayerMeters {
                    bottom_m: 0,
                    top_m: 1000,
                },
            ..
        } => (vec![10.0, 20.0, 40.0], Color::BLACK, 1, false, None, None, false),
        FieldSelector {
            field: CanonicalField::UpdraftHelicity,
            vertical:
                rustwx_core::VerticalSelector::HeightAboveGroundLayerMeters {
                    bottom_m: 0,
                    top_m: 2000 | 3000,
                },
            ..
        } => (vec![25.0, 50.0, 75.0], Color::BLACK, 1, false, None, None, false),
        _ => (
            range_step(0.0, 200.0, 10.0),
            Color::BLACK,
            1,
            true,
            Some(2),
            Some(2),
            false,
        ),
    };

    Some(ContourLayer {
        data,
        levels,
        color,
        width,
        labels,
        show_extrema,
        pattern: ContourLinePattern::Solid,
        major_every,
        major_width,
        rules: (selector.field == CanonicalField::PressureReducedToMeanSeaLevel).then(|| rustwx_render::ContourRules {
            // A theme's own isobars are drawn as it names them.
            wide_every: if rustwx_render::theme::active_theme().contour_levels("mslp").is_some() { 1 } else { PRESSURE_LINE_RULES.wide_every },
            ..PRESSURE_LINE_RULES
        }),
    })
}

pub fn operational_wind_streamline_style(stride_x: usize, stride_y: usize) -> WindStreamlineStyle {
    WindStreamlineStyle {
        stride_x: stride_x.max(1),
        stride_y: stride_y.max(1),
        color: Color::rgba(18, 24, 32, 72),
        width: 1,
        max_steps: 14,
        step_cells: 0.80,
        min_speed: 2.5,
    }
}

fn operational_pressure_contour_policy(
    levels: Vec<f64>,
) -> (Vec<f64>, Color, u32, bool, Option<usize>, Option<u32>, bool) {
    (levels, Color::BLACK, 1, true, Some(2), Some(2), true)
}

/// The catalog fill scale for MSLP values in hPa (the `WeatherPressure`
/// recipe arm, e.g. the HREF MSLP mean fill). NOTE: the production
/// `mslp_10m_winds` plot fills the companion 10 m wind speed and only
/// CONTOURS mslp at 2 hPa — no single-model production colorbar shows
/// these pressure values, which is why the store viewer resolver keeps the
/// generic ramp for the stored `mslp` plane instead of this scale.
pub(crate) fn mslp_pressure_fill_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: range_step(960.0, 1045.0, 2.0),
        colors: weather_palette(WeatherPalette::Winds),
        extend: ExtendMode::Both,
        mask_below: None,
    }
}

/// The reflectivity products' ladder: composite reflectivity, composite
/// reflectivity with UH, 1 km reflectivity, and through
/// `rw_wrfbatch::scales::reflectivity_scale` the radar PPIs and the
/// observed reflectivity grids. It is the radar reflectivity table
/// (`rustwx_render::RadarTable::Reflectivity`, the AWIPS-style table
/// transcribed from BowEcho) in 1 dBZ bins from the 10 dBZ display floor
/// to 85 dBZ, its top row held above. The ladder it replaced,
/// [`classic_reflectivity_dbz_scale`], is what the `classic` radar colour
/// set selects (`rw_wrfbatch --radar-colors classic`, `RUSTWX_RADAR_COLORS`,
/// `[simulated_radar] color_tables`).
fn reflectivity_dbz_scale() -> DiscreteColorScale {
    reflectivity_dbz_scale_for(rustwx_render::active_radar_color_set())
}

/// The reflectivity ladder of one radar colour set.
pub fn reflectivity_dbz_scale_for(set: rustwx_render::RadarColorSet) -> DiscreteColorScale {
    match set {
        rustwx_render::RadarColorSet::Standard => rustwx_render::RadarTable::Reflectivity
            .scale(10.0, 85.0, 1.0, ExtendMode::Max, Some(10.0)),
        rustwx_render::RadarColorSet::Classic => classic_reflectivity_dbz_scale(),
    }
}

/// The twelve-step reflectivity ladder the reflectivity products wore
/// before the radar reflectivity table: the `classic` radar colour set's
/// reflectivity, and `reflectivity_classic` by table name.
pub fn classic_reflectivity_dbz_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: vec![
            10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0,
        ],
        colors: vec![
            Color::rgba(242, 246, 252, 255),
            Color::rgba(150, 183, 232, 255),
            Color::rgba(55, 105, 195, 255),
            Color::rgba(20, 94, 133, 255),
            Color::rgba(45, 126, 76, 255),
            Color::rgba(132, 169, 80, 255),
            Color::rgba(246, 226, 82, 255),
            Color::rgba(237, 143, 42, 255),
            Color::rgba(211, 32, 28, 255),
            Color::rgba(147, 5, 21, 255),
            Color::rgba(132, 34, 157, 255),
            Color::rgba(178, 178, 178, 255),
        ],
        extend: ExtendMode::Max,
        mask_below: Some(10.0),
    }
}

fn wind_speed_scale_for_selector(selector: FieldSelector) -> DiscreteColorScale {
    let levels = match selector.vertical {
        VerticalSelector::IsobaricHpa(200) | VerticalSelector::IsobaricHpa(250) => {
            range_step(50.0, 170.0, 5.0)
        }
        VerticalSelector::IsobaricHpa(500) => range_step(20.0, 140.0, 5.0),
        VerticalSelector::IsobaricHpa(700)
        | VerticalSelector::IsobaricHpa(850)
        | VerticalSelector::IsobaricHpa(925) => range_step(20.0, 80.0, 5.0),
        VerticalSelector::HeightAboveGroundMeters(10) => range_step(10.0, 60.0, 5.0),
        _ => range_step(10.0, 80.0, 5.0),
    };
    DiscreteColorScale {
        levels,
        colors: winds_palette_segments(90),
        extend: ExtendMode::Max,
        mask_below: Some(match selector.vertical {
            VerticalSelector::IsobaricHpa(200) | VerticalSelector::IsobaricHpa(250) => 50.0,
            VerticalSelector::IsobaricHpa(500)
            | VerticalSelector::IsobaricHpa(700)
            | VerticalSelector::IsobaricHpa(850)
            | VerticalSelector::IsobaricHpa(925) => 20.0,
            VerticalSelector::HeightAboveGroundMeters(10) => 10.0,
            _ => 10.0,
        }),
    }
}

fn ten_meter_wind_speed_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: range_step(10.0, 60.0, 5.0),
        colors: winds_palette_segments(60),
        extend: ExtendMode::Max,
        mask_below: Some(10.0),
    }
}

/// The top of the gust and maximum 10 m wind bars, in knots.
pub const STRONG_WIND_TOP_KT: f64 = 120.0;

/// The colours of a wind bar from `lo` to [`STRONG_WIND_TOP_KT`]: the wind palette over `lo` to 60 kt, exactly as the
/// 60 kt bar had it, then dark brown, greens from 75 kt and greys from 105 kt, hues the palette below does not use.
fn wind_colors_to_strong(lo: f64) -> Vec<Color> {
    const LOW_STEPS: usize = 60;
    let step = (60.0 - lo) / LOW_STEPS as f64;
    let mut colors = winds_palette_segments(LOW_STEPS + 1);
    let above: [(f64, [u8; 3]); 9] = [
        (60.0, [160, 90, 10]), (70.0, [74, 38, 4]), (75.0, [0, 68, 27]), (85.0, [31, 154, 74]), (95.0, [161, 227, 154]),
        (100.0, [222, 247, 214]), (105.0, [189, 189, 189]), (115.0, [77, 77, 77]), (STRONG_WIND_TOP_KT, [17, 17, 17]),
    ];
    let count = ((STRONG_WIND_TOP_KT - 60.0) / step).round() as usize;
    for index in 1..=count {
        let speed = 60.0 + (STRONG_WIND_TOP_KT - 60.0) * index as f64 / count as f64;
        let at = above.windows(2).position(|pair| speed <= pair[1].0 + 1e-9).unwrap_or(above.len() - 2);
        let ((from, a), (to, b)) = (above[at], above[at + 1]);
        let part = ((speed - from) / (to - from)).clamp(0.0, 1.0);
        let mix = |channel: usize| {
            (f64::from(a[channel]) + (f64::from(b[channel]) - f64::from(a[channel])) * part).round() as u8
        };
        colors.push(Color::rgba(mix(0), mix(1), mix(2), 255));
    }
    colors
}

/// The gust map's bar, and the hourly and run maximum 10 m wind's: 10 to 120 kt in 5 kt steps.
///
/// THE BREAKAGE THIS PREVENTS (Iowa derecho, 15 Jul 2024): the gust bar stopped at 60 kt and the maxima's at 70 kt, so
/// a core of 86 kt was one flat brown patch and a 65 kt gust read the same as the storm's peak.
pub fn strong_wind_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: range_step(10.0, STRONG_WIND_TOP_KT, 5.0),
        colors: wind_colors_to_strong(10.0),
        extend: ExtendMode::Max,
        mask_below: Some(10.0),
    }
}

/// Fill scale for the STANDALONE 10 m wind chart (knots).
///
/// Deliberately NOT [`ten_meter_wind_speed_scale`].  That one masks
/// everything below 10 kt because it is an OVERLAY on an MSLP analysis:
/// the pressure pattern is the subject and the colour only marks where
/// the wind is strong enough to matter, so blanking the calm half of the
/// map is the right call there.
///
/// On a chart whose whole subject IS the wind, the same mask draws an
/// empty map on exactly the day a forecaster most needs to see the
/// field -- a light-wind morning, or the calm side of a wind shift.  So
/// this scale starts at zero, masks nothing, and steps at 2.5 kt so the
/// low end is resolved rather than lumped.  It still extends past the
/// top of the ramp rather than clipping.
fn standalone_ten_meter_wind_speed_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: range_step(0.0, STRONG_WIND_TOP_KT, 2.5),
        colors: wind_colors_to_strong(0.0),
        extend: ExtendMode::Max,
        mask_below: None,
    }
}

fn dewpoint_scale_for_selector(selector: FieldSelector) -> DiscreteColorScale {
    match selector.vertical {
        VerticalSelector::HeightAboveGroundMeters(2) => {
            let levels = range_step(-40.0, 90.0, 1.0);
            DiscreteColorScale {
                colors: surface_dewpoint_colors(),
                levels,
                extend: ExtendMode::Both,
                mask_below: None,
            }
        }
        VerticalSelector::IsobaricHpa(_) => {
            let levels = range_step(-40.0, 31.0, 1.0);
            DiscreteColorScale {
                colors: dewpoint_palette_celsius_for_levels(&levels),
                levels,
                extend: ExtendMode::Both,
                mask_below: None,
            }
        }
        _ => {
            let levels = range_step(-40.0, 90.0, 1.0);
            DiscreteColorScale {
                colors: surface_dewpoint_colors(),
                levels,
                extend: ExtendMode::Both,
                mask_below: None,
            }
        }
    }
}

fn relative_humidity_scale_for_selector(selector: FieldSelector) -> DiscreteColorScale {
    match selector.vertical {
        VerticalSelector::HeightAboveGroundMeters(2) => DiscreteColorScale {
            levels: range_step(0.0, 100.0, 5.0),
            colors: surface_relative_humidity_colors(),
            extend: ExtendMode::Max,
            mask_below: None,
        },
        _ => DiscreteColorScale {
            levels: range_step(0.0, 101.0, 1.0),
            colors: weather_palette(WeatherPalette::Rh),
            extend: ExtendMode::Both,
            mask_below: None,
        },
    }
}

fn surface_dewpoint_colors() -> Vec<Color> {
    let mut colors = weather_palette(WeatherPalette::Dewpoint);
    if colors.len() <= 1 {
        return colors;
    }

    colors.remove(0);
    if let Some(last) = colors.last().copied() {
        colors.push(last);
    }
    // Below 0 F (render-anywhere item 26, 22 Nov 2026).  THE BREAKAGE THIS
    // PREVENTS: the dry ramp ran brown to dark brown from -40 to 0 F, so the
    // Arctic view's 2 m dewpoint (about -30 to 0 F over the ice) was one brown
    // wash and the moisture a forecaster reads for snow could not be seen.
    // The 40 one-degree bands under 0 F take a cold ramp of their own, pale
    // violet at -40 F to slate blue at 0 F; every band from 0 F up keeps its
    // colour, so a map warmer than 0 F is drawn as before.
    const COLD: [(u8, u8, u8); 5] = [
        (244, 238, 250),
        (205, 190, 228),
        (160, 142, 201),
        (112, 106, 163),
        (70, 82, 118),
    ];
    let cold: Vec<Color> = COLD.iter().map(|&(r, g, b)| Color::rgba(r, g, b, 255)).collect();
    for (band, color) in resampled_palette(&cold, 40).into_iter().enumerate() {
        if band < colors.len() {
            colors[band] = color;
        }
    }
    colors
}

fn surface_relative_humidity_colors() -> Vec<Color> {
    vec![
        Color::rgba(140, 45, 4, 255),
        Color::rgba(204, 76, 2, 255),
        Color::rgba(236, 112, 20, 255),
        Color::rgba(254, 153, 41, 255),
        Color::rgba(254, 196, 79, 255),
        Color::rgba(255, 247, 188, 255),
        Color::rgba(224, 243, 219, 255),
        Color::rgba(168, 221, 181, 255),
        Color::rgba(67, 162, 202, 255),
        Color::rgba(8, 104, 172, 255),
    ]
}

/// Cloud cover in percent.  Under the first level (10 %) the sky is clear
/// and nothing is drawn, so the basemap shows through as it does under the
/// reflectivity and QPF ladders.  Before, clear sky took the ladder's
/// first colour: a clear 750 m afternoon drew as one white sheet, which on
/// a dark theme is a glaring slab and on a light one hides land and water,
/// and white is the colour a reader takes for cloud.
fn cloud_cover_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: range_step(10.0, 100.0, 10.0),
        colors: vec![
            Color::rgba(255, 255, 255, 255),
            Color::rgba(222, 222, 222, 255),
            Color::rgba(178, 178, 178, 255),
            Color::rgba(128, 128, 128, 255),
            Color::rgba(70, 80, 100, 255),
            Color::rgba(35, 68, 122, 255),
            Color::rgba(38, 111, 166, 255),
            Color::rgba(103, 177, 209, 255),
            Color::rgba(189, 232, 241, 255),
        ],
        extend: ExtendMode::Max,
        mask_below: Some(10.0),
    }
}

/// The bands below a quarter inch of precipitable water (render-anywhere
/// item 26, 22 Nov 2026).
///
/// THE BREAKAGE THIS PREVENTS: the ladder started at 0.25 in, so an Arctic
/// map holding 2 to 8 mm (0.08 to 0.32 in) at NW Spitsbergen was one solid
/// dark-brown panel.  The ladder now starts at zero, one fixed physical
/// ladder for the planet: 0, 0.05, 0.10, 0.15, 0.20 in (about 1, 2.5, 4 and
/// 5 mm), then the old quarter-inch bands with their old colours, so a map
/// whose air holds more than a quarter inch is drawn as before.
const PRECIPITABLE_WATER_DRY_COLORS: [(u8, u8, u8); 5] = [
    (236, 233, 242),
    (203, 196, 218),
    (168, 154, 186),
    (136, 116, 140),
    (104, 84, 92),
];

fn precipitable_water_inches_scale() -> DiscreteColorScale {
    let mut scale = precipitable_water_quarter_inch_scale();
    let mut levels = vec![0.0, 0.05, 0.10, 0.15, 0.20];
    levels.extend(scale.levels);
    let mut colors: Vec<Color> = PRECIPITABLE_WATER_DRY_COLORS
        .iter()
        .map(|&(r, g, b)| Color::rgba(r, g, b, 255))
        .collect();
    colors.extend(scale.colors);
    scale.levels = levels;
    scale.colors = colors;
    scale.extend = ExtendMode::Max;
    scale
}

/// Precipitable water in millimetres (metric maps): the same colours at
/// round millimetre levels, 0 to 75 mm.
fn precipitable_water_mm_scale() -> DiscreteColorScale {
    let wet = precipitable_water_quarter_inch_scale();
    let mut levels = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    levels.extend(range_step(10.0, 75.1, 5.0));
    let mut colors: Vec<Color> = PRECIPITABLE_WATER_DRY_COLORS
        .iter()
        .map(|&(r, g, b)| Color::rgba(r, g, b, 255))
        .collect();
    // 5..75 mm in 5 mm bands over the quarter-inch colours (6.35..76.2 mm).
    colors.extend(resampled_palette(&wet.colors, levels.len() - 1 - colors.len()));
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Max,
        mask_below: None,
    }
}

/// The 2 m temperature or dewpoint ladder of the unit system being drawn, the one the hourly 2 m maps take.
pub(crate) fn surface_degrees_scale(quantity: CanonicalField) -> ColorScale {
    let metric = active_unit_system() == UnitSystem::Metric;
    let selector = FieldSelector::height_agl(quantity, 2);
    if quantity == CanonicalField::Dewpoint {
        return ColorScale::Discrete(if metric {
            surface_dewpoint_celsius_scale()
        } else {
            dewpoint_scale_for_selector(selector)
        });
    }
    if metric {
        return ColorScale::Discrete(surface_temperature_celsius_scale());
    }
    let recipe = rustwx_models::plot_recipe("2m_temperature").expect("the 2 m temperature is a catalog row");
    operational_fill_scale_for_recipe(recipe, selector)
}

/// The warm half of the metric 2 m temperature ladder: (degrees C, colour), from 10 C (where it meets the
/// Fahrenheit ladder's 50 F anchor) to 50 C, a new hue every 3 to 4 degrees: pale yellow, gold, amber, orange,
/// red-orange, red, crimson, magenta, purple, orchid.
///
/// THE BREAKAGE THIS PREVENTS (render-anywhere item 52, Fiji, Sabah and Riau, 22 Nov 2026): on the Fahrenheit ladder
/// 70 to 90 F (21 to 32 C) runs dark red to dull pink in two shades, so a tropical 2 m temperature map was one
/// maroon field where only dashed isotherms carried the contrast between sea, coast and hills. Most people outside
/// the United States live in that range half the year. The ladder stays FIXED (one colour for one temperature on
/// every map, never stretched to a map's own range); below 10 C it is the Fahrenheit ladder's, band for band, and US
/// maps keep their ladder byte for byte.
const METRIC_WARM_TEMPERATURE: &[(f64, [u8; 3])] = &[
    (10.0, [0xf8, 0xee, 0xa2]),
    (14.0, [0xf7, 0xd6, 0x6e]),
    (18.0, [0xf5, 0xc0, 0x3f]),
    (22.0, [0xef, 0x8f, 0x2a]),
    (25.0, [0xe0, 0x60, 0x2a]),
    (28.0, [0xc9, 0x3a, 0x2c]),
    (31.0, [0xa3, 0x19, 0x2f]),
    (34.0, [0x7c, 0x14, 0x62]),
    (37.0, [0x8a, 0x3a, 0xa0]),
    (40.0, [0xb6, 0x5c, 0xbc]),
    (45.0, [0xe0, 0xa0, 0xe6]),
    (50.0, [0xf6, 0xdc, 0xf8]),
];

/// The metric warm ladder's colour at `celsius` (at or above 10 C), linear between its anchors.
fn metric_warm_temperature_color(celsius: f64) -> Color {
    let anchors = METRIC_WARM_TEMPERATURE;
    let last = anchors.len() - 1;
    let mut i = 0;
    while i + 1 < last && celsius > anchors[i + 1].0 {
        i += 1;
    }
    let (c0, a) = anchors[i];
    let (c1, b) = anchors[i + 1];
    let t = ((celsius - c0) / (c1 - c0)).clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * t).round() as u8;
    Color::rgba(mix(a[0], b[0]), mix(a[1], b[1]), mix(a[2], b[2]), 255)
}

/// 2 m temperature in degrees C (metric maps), -50..50 C in half-degree
/// bands.  Below 10 C each band wears the colour the Fahrenheit ladder gives
/// the same temperature; from 10 C up it takes METRIC_WARM_TEMPERATURE.
fn surface_temperature_celsius_scale() -> DiscreteColorScale {
    let fahrenheit = temperature_palette_cropped_f(Some((-60.0, 120.0)), 180);
    let levels = range_step(-50.0, 50.1, 0.5);
    let colors = levels
        .windows(2)
        .map(|band| {
            let mid = (band[0] + band[1]) * 0.5;
            if mid >= METRIC_WARM_TEMPERATURE[0].0 {
                return metric_warm_temperature_color(mid);
            }
            let f = mid * 9.0 / 5.0 + 32.0;
            fahrenheit[((f + 60.0).floor().max(0.0) as usize).min(fahrenheit.len() - 1)]
        })
        .collect();
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Both,
        mask_below: None,
    }
}

/// 2 m dewpoint in degrees C (metric maps), -40..32 C in half-degree bands,
/// each band in the colour the Fahrenheit ladder gives that dewpoint.
fn surface_dewpoint_celsius_scale() -> DiscreteColorScale {
    let fahrenheit = surface_dewpoint_colors();
    let levels = range_step(-40.0, 32.1, 0.5);
    let colors = levels
        .windows(2)
        .map(|band| {
            let f = (band[0] + band[1]) * 0.5 * 9.0 / 5.0 + 32.0;
            fahrenheit[((f + 40.0).floor().max(0.0) as usize).min(fahrenheit.len() - 1)]
        })
        .collect();
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Both,
        mask_below: None,
    }
}

fn precipitable_water_quarter_inch_scale() -> DiscreteColorScale {
    DiscreteColorScale {
        levels: vec![
            0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00,
        ],
        colors: vec![
            Color::rgba(70, 55, 44, 255),
            Color::rgba(118, 108, 94, 255),
            Color::rgba(213, 211, 189, 255),
            Color::rgba(183, 224, 175, 255),
            Color::rgba(105, 191, 105, 255),
            Color::rgba(32, 137, 67, 255),
            Color::rgba(16, 111, 101, 255),
            Color::rgba(39, 124, 158, 255),
            Color::rgba(63, 95, 168, 255),
            Color::rgba(116, 74, 165, 255),
            Color::rgba(191, 127, 177, 255),
        ],
        extend: ExtendMode::Both,
        mask_below: None,
    }
}

/// The height of an isotherm, metres above sea level, 0 to 9 km in
/// 500 m bands: a -20 C surface reaches 8 km over summer ground and a
/// 0 C surface sits on the ground in winter.  Fixed, like every other
/// operational scale here, so two frames of one run compare.
fn isotherm_height_scale() -> DiscreteColorScale {
    let levels = range_step(0.0, 9001.0, 500.0);
    let colors = resampled_palette(
        &weather_palette(WeatherPalette::IsothermHeight),
        levels.len().saturating_sub(1),
    );
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Max,
        mask_below: None,
    }
}

/// A supercooled liquid water path, g m-2, 0 to 1000 in 50 g m-2 bands.
/// Ten g m-2 is the floor an icing reader cares about and is masked
/// below.  The bands are even because the bar is drawn linear in value
/// and the fill is sampled along it: bands that widened upward left the
/// last one a quarter of the bar, drawn purple on the map and navy on the
/// bar.
fn supercooled_water_path_scale() -> DiscreteColorScale {
    let levels = range_step(0.0, 1000.0, 50.0);
    let colors = resampled_palette(
        &weather_palette(WeatherPalette::SupercooledWater),
        levels.len().saturating_sub(1),
    );
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Max,
        mask_below: Some(10.0),
    }
}

/// A hydrometeor mixing ratio, g kg-1, 0 to 5 in quarter-gram bands,
/// masked below a hundredth of a gram: the range a column maximum of
/// cloud water, rain, ice, snow or graupel spans in a resolved storm.
/// Even bands for the reason the water path has them.
fn hydrometeor_mixing_ratio_scale() -> DiscreteColorScale {
    let levels = range_step(0.0, 5.0, 0.25);
    let colors = resampled_palette(
        &weather_palette(WeatherPalette::Hydrometeor),
        levels.len().saturating_sub(1),
    );
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Max,
        mask_below: Some(0.01),
    }
}

/// `n` bands linearly interpolated through `anchors`, so a level set has
/// exactly one colour per interval whatever its length.
/// A temperature fill's fixed ladder: its ends, its band, and the stretch of the temperature palette (degrees F on the
/// 2 m map's own ladder) its bands run through.
#[derive(Clone, Copy)]
struct TemperatureLadder {
    low: f64,
    high: f64,
    step: f64,
    palette_f: (f64, f64),
}

const fn ladder_row(low: f64, high: f64, step: f64, palette_f: (f64, f64)) -> TemperatureLadder {
    TemperatureLadder { low, high, step, palette_f }
}

/// The fixed temperature ladders: 2 m in degrees F, 300 hPa and above, 500, 600, 700 and 850 hPa, any other level, all
/// in degrees C.
const TEMPERATURE_LADDERS: [TemperatureLadder; 7] = [
    ladder_row(-60.0, 120.0, 1.0, (-60.0, 120.0)),
    ladder_row(-70.0, -29.0, 1.0, (-40.0, 70.0)),
    ladder_row(-50.0, 6.0, 1.0, (-40.0, 70.0)),
    ladder_row(-45.0, 16.0, 1.0, (-40.0, 80.0)),
    ladder_row(-40.0, 26.0, 1.0, (-40.0, 90.0)),
    ladder_row(-40.0, 40.0, 5.0, (-40.0, 110.0)),
    ladder_row(-50.0, 50.5, 0.5, (-40.0, 120.0)),
];

fn temperature_ladder(vertical: VerticalSelector) -> TemperatureLadder {
    TEMPERATURE_LADDERS[match vertical {
        VerticalSelector::HeightAboveGroundMeters(2) => 0,
        VerticalSelector::IsobaricHpa(200 | 250 | 300) => 1,
        VerticalSelector::IsobaricHpa(500) => 2,
        VerticalSelector::IsobaricHpa(600) => 3,
        VerticalSelector::IsobaricHpa(700) => 4,
        VerticalSelector::IsobaricHpa(850) => 5,
        _ => 6,
    }]
}

impl TemperatureLadder {
    fn bands(&self) -> usize {
        (((self.high - self.low) / self.step).round() as usize).max(2)
    }

    fn scale(&self) -> DiscreteColorScale {
        DiscreteColorScale {
            levels: range_step(self.low, self.high, self.step),
            colors: temperature_palette_cropped_f(Some(self.palette_f), self.bands()),
            extend: ExtendMode::Both,
            mask_below: None,
        }
    }

    /// The colour of band `i` counted from the ladder's bottom, on past either end at the ladder's own rate through the
    /// palette; None where the palette ends.
    fn band_color(&self, i: f64) -> Option<Color> {
        let (from, to) = self.palette_f;
        color_beyond_f(from + (to - from) * i / (self.bands() - 1) as f64)
    }
}

/// The 2 m temperature ladder's colour at `f` degrees F, from -100 to 130 F: past -60 F navy, then greys the rest of the
/// ladder does not use; past 120 F near black. None further out.
fn color_beyond_f(f: f64) -> Option<Color> {
    const COLD: &[(f64, [u8; 3])] = &[
        (-100.0, [0xd4, 0xd6, 0xd8]),
        (-90.0, [0x93, 0x97, 0x9b]),
        (-80.0, [0x55, 0x5b, 0x61]),
        (-70.0, [0x1c, 0x2e, 0x40]),
        (-60.0, [0x2b, 0x5d, 0x7e]),
    ];
    const HOT: &[(f64, [u8; 3])] = &[(120.0, [0x5c, 0x00, 0x66]), (130.0, [0x1e, 0x00, 0x22])];
    if !(-101.0..=131.0).contains(&f) {
        return None;
    }
    if f < -60.0 {
        return Some(color_between(COLD, f));
    }
    if f > 120.0 {
        return Some(color_between(HOT, f));
    }
    let palette = temperature_palette_cropped_f(Some((-60.0, 120.0)), 1801);
    palette.get(((f + 60.0) * 10.0).round() as usize).copied()
}

/// The 2 m dewpoint ladder's colour at `f` degrees F past its ends: under -40 F on from pale violet through pale and
/// deep blue to -100 F, over 90 F paler to 100 F.
fn dewpoint_beyond_f(f: f64) -> Option<Color> {
    const COLD: &[(f64, [u8; 3])] = &[
        (-100.0, [0x1c, 0x3c, 0x5c]),
        (-80.0, [0x4e, 0x8c, 0xb0]),
        (-60.0, [0xa9, 0xcd, 0xde]),
        (-40.0, [0xf4, 0xee, 0xfa]),
    ];
    const MOIST: &[(f64, [u8; 3])] = &[(90.0, [0xa2, 0x73, 0x82]), (100.0, [0xdc, 0xc6, 0xcd])];
    match f {
        f if (-101.0..-40.0).contains(&f) => Some(color_between(COLD, f)),
        f if (90.0..=101.0).contains(&f) => Some(color_between(MOIST, f)),
        _ => None,
    }
}

/// The colour at `x` on `anchors` (ascending), linear between them, the end anchor's past either end.
fn color_between(anchors: &[(f64, [u8; 3])], x: f64) -> Color {
    let i = anchors.iter().rposition(|(at, _)| *at <= x).unwrap_or(0).min(anchors.len().saturating_sub(2));
    let ((from, a), (to, b)) = (anchors[i], anchors[i + 1]);
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    let mix = |k: usize| (f64::from(a[k]) + (f64::from(b[k]) - f64::from(a[k])) * t).round() as u8;
    Color::rgba(mix(0), mix(1), mix(2), 255)
}

/// The colour of a band past the end of `scale`: band `i` counted from its bottom, `middle` in its units. Known by the
/// ladder's own ends and band; None where the ladder has no colours further out.
fn band_beyond(scale: &DiscreteColorScale, i: f64, middle: f64) -> Option<Color> {
    let (first, last) = (*scale.levels.first()?, *scale.levels.last()?);
    let step = scale.levels.get(1)? - first;
    let is = |low: f64, high: f64, band: f64| (first - low).abs() + (last - high).abs() + (step - band).abs() < 1e-6;
    if is(-40.0, 90.0, 1.0) {
        return dewpoint_beyond_f(middle);
    }
    TEMPERATURE_LADDERS.iter().find(|row| is(row.low, row.high, row.step)).and_then(|row| row.band_color(i))
}

/// `scale` with its ends moved out to take in `low` and `high`, as far as the ladder has colours: the bands it had keep
/// their values and their colours, and new bands are added past them.
pub fn widened(scale: DiscreteColorScale, low: f64, high: f64) -> DiscreteColorScale {
    let count = scale.levels.len();
    if count < 3 || scale.colors.len() + 1 != count {
        return scale;
    }
    let (first, last) = (scale.levels[0], scale.levels[count - 1]);
    let step = scale.levels[1] - first;
    if !(step > 0.0) {
        return scale;
    }
    let bands = |gap: f64| if gap.is_finite() { (gap / step - 1e-6).ceil().clamp(0.0, 400.0) as usize } else { 0 };
    let below: Vec<Color> = (1..=bands(first - low))
        .map_while(|k| band_beyond(&scale, -(k as f64), first - (k as f64 - 0.5) * step))
        .collect();
    let above: Vec<Color> = (0..bands(high - last))
        .map_while(|k| band_beyond(&scale, (count - 1 + k) as f64, last + (k as f64 + 0.5) * step))
        .collect();
    if below.is_empty() && above.is_empty() {
        return scale;
    }
    let mut levels: Vec<f64> = (1..=below.len()).rev().map(|k| first - k as f64 * step).collect();
    levels.extend(&scale.levels);
    levels.extend((1..=above.len()).map(|k| last + k as f64 * step));
    let mut colors: Vec<Color> = below.into_iter().rev().collect();
    colors.extend(&scale.colors);
    colors.extend(above);
    DiscreteColorScale { levels, colors, ..scale }
}

/// A fixed temperature or dewpoint ladder on the field it colours: unchanged, byte for byte, when all but the coldest
/// and warmest half percent of the field lies inside it, otherwise widened past the field to the next multiple of 5
/// beyond a margin of 5 (in its units), so a run held on its first frame's ladder has room.
///
/// THE BREAKAGE THIS PREVENTS (21 Dec 2026): the ladder was moved over such a field with its colours. A whole-globe 2 m
/// temperature map ran from -84 to 96 F: white at -14 F where every other map has it at 10 F, 0 F the colour of 24 F,
/// and the Sahara, Arabia and India one flat purple above 95 F. A tropical 300 hPa map gave its -30 C the colour -60 C
/// has on a mid-latitude one.
pub fn fit_ladder_to_field(scale: DiscreteColorScale, values: &[f32]) -> DiscreteColorScale {
    let (Some(&first), Some(&last)) = (scale.levels.first(), scale.levels.last()) else {
        return scale;
    };
    let Some((low, high)) = field_quantiles(values, 0.005) else {
        return scale;
    };
    let low = if low < first { ((low - 5.0) / 5.0).floor() * 5.0 } else { first };
    let high = if high > last { ((high + 5.0) / 5.0).ceil() * 5.0 } else { last };
    widened(scale, low, high)
}

/// The fitted-scale table (data/fitted-scales.json): which fixed ladders are
/// fitted to the field they colour, and how.
const FITTED_SCALES_JSON: &str = include_str!("../data/fitted-scales.json");

/// One row of the fitted-scale table: a filled field, and the fewest of its
/// ladder's bands the field must span before the ladder is fitted to it
/// (`min_bands` 0: fitted only when the field lies outside the ladder).
///
/// `small_grid_km`: a grid whose longer side is no more than this is drawn on
/// its own narrow ladder at every frame, whatever its field spans, so the
/// choice is made by the grid (fixed for the whole run) and never by one
/// frame's field.  `full_bands`: on a larger grid the ladder widens smoothly
/// from the narrow one at `min_bands` to the fixed one at `full_bands`, so a
/// field whose spread wanders across `min_bands` from frame to frame never
/// jumps between a narrow ladder and the whole fixed one.  Without either the
/// row is the old per-frame switch at `min_bands`.  `range_snap`: the narrow
/// range's ends are whole multiples of this (in the ladder's units), so the
/// range holds still while the field drifts (narrow_window).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct FittedScaleRow {
    pub field: String,
    pub vertical: String,
    #[serde(default)]
    pub height_m: Option<u16>,
    #[serde(default)]
    pub min_bands: f64,
    #[serde(default)]
    pub min_step: Option<f64>,
    #[serde(default)]
    pub small_grid_km: Option<f64>,
    #[serde(default)]
    pub full_bands: Option<f64>,
    #[serde(default)]
    pub range_snap: Option<f64>,
    /// The margin, in the ladder's units, the run's held narrow range keeps beyond the 2nd and 98th percentiles of
    /// the first frame that sets it ([`held_fill_scale`]), so the later frames of the run fall inside it.
    #[serde(default)]
    pub hold_pad: Option<f64>,
    /// `hold_pad` on a metric map, whose ladder is in degrees C.
    #[serde(default)]
    pub hold_pad_celsius: Option<f64>,
    /// On the globe's tiles ([`styles_fixed_for_the_run`]), the range this row's fixed ladder is widened to, for every view
    /// and hour of every run: by the pressure level in hPa, or by the unit system (`us`, `metric`) at 2 m. Without an
    /// entry the fixed ladder is kept as it is.
    #[serde(default)]
    pub tile_range: std::collections::BTreeMap<String, (f64, f64)>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct FittedScaleTable {
    rows: Vec<FittedScaleRow>,
}

impl FittedScaleRow {
    /// Whether this row names the filled field `selector`.
    pub fn names(&self, selector: FieldSelector) -> bool {
        let field = match self.field.as_str() {
            "temperature" => CanonicalField::Temperature,
            "dewpoint" => CanonicalField::Dewpoint,
            _ => return false,
        };
        if selector.field != field {
            return false;
        }
        match (self.vertical.as_str(), selector.vertical) {
            ("isobaric", VerticalSelector::IsobaricHpa(_)) => true,
            ("height_agl", VerticalSelector::HeightAboveGroundMeters(height)) => self.height_m == Some(height),
            _ => false,
        }
    }
}

/// Every row of the fitted-scale table, parsed once.
pub fn fitted_scale_rows() -> &'static [FittedScaleRow] {
    static ROWS: std::sync::OnceLock<Vec<FittedScaleRow>> = std::sync::OnceLock::new();
    ROWS.get_or_init(|| {
        serde_json::from_str::<FittedScaleTable>(FITTED_SCALES_JSON)
            .expect("data/fitted-scales.json is compiled in and parsed by a unit test")
            .rows
    })
}

/// The fitted-scale row for a filled field, if the table has one.
pub fn fitted_scale_row(selector: FieldSelector) -> Option<&'static FittedScaleRow> {
    static METRIC_ROWS: std::sync::OnceLock<Vec<FittedScaleRow>> = std::sync::OnceLock::new();
    let rows = if active_unit_system() == UnitSystem::Metric {
        METRIC_ROWS.get_or_init(|| {
            let metric = |row: &FittedScaleRow| FittedScaleRow {
                hold_pad: row.hold_pad_celsius.or(row.hold_pad),
                ..row.clone()
            };
            fitted_scale_rows().iter().map(metric).collect()
        })
    } else {
        fitted_scale_rows()
    };
    rows.iter().find(|row| row.names(selector))
}

/// The ladder a fitted fill is coded on for the globe's tiles: its fixed ladder, widened to the row's `tile_range` where
/// the table gives one. Fixed by the table, not by a frame, so every view and hour of a run share it, and every value has
/// the colour it has on a single map.
pub fn tile_ladder(scale: DiscreteColorScale, selector: FieldSelector, row: &FittedScaleRow) -> DiscreteColorScale {
    let key = match selector.vertical {
        VerticalSelector::IsobaricHpa(level) => level.to_string(),
        _ => active_unit_name().to_string(),
    };
    match row.tile_range.get(&key) {
        Some((low, high)) => widened(scale, *low, *high),
        None => scale,
    }
}

/// The key of a surface row's `tile_range`: `us` or `metric`.
fn active_unit_name() -> &'static str {
    match active_unit_system() {
        UnitSystem::Us => "us",
        UnitSystem::Metric => "metric",
    }
}

/// A fixed ladder fitted to the field it colours, by its table row, on a grid
/// of unknown size: [`fit_scale_to_field_on`] with no grid.
pub fn fit_scale_to_field(scale: DiscreteColorScale, values: &[f32], row: &FittedScaleRow) -> DiscreteColorScale {
    fit_scale_to_field_on(scale, values, row, None)
}

/// A fixed ladder fitted to the field it colours, by its table row, on a grid
/// whose longer side is `grid_km` (None: unknown, drawn as a large grid).
///
/// - A row with `min_bands` 0 keeps the fixed ladder, widened when the field lies outside it (fit_ladder_to_field).
/// - A grid no longer than the row's `small_grid_km` is drawn on the narrow ladder cut for its field at every frame
///   (unless the field needs the whole fixed ladder anyway).  The narrow range is narrow_window's: with the row's
///   `range_snap` its ends are whole multiples of it about the field's 2nd and 98th percentiles, so it holds still
///   from frame to frame while the field drifts within them.
/// - On a larger grid a field that spans fewer than `min_bands` bands gets the same narrow ladder; one that spans
///   `full_bands` or more keeps the fixed ladder byte for byte; in between, each end of the ladder slides smoothly
///   from the narrow ladder's to the fixed ladder's (a smoothstep in the spread), on the fixed ladder's step.
///
/// WHAT BREAKAGE THIS PREVENTS (WOOF 26 Nov 2026, canary regional-follow-sea-333m, the recorded run): the
/// choice between the narrow and the fixed ladder was made frame by frame at `min_bands` (6 F of spread), and a 1 km
/// moving grid whose spread wandered from 5.9 to 7.3 F drew 05:30 on a 64-77 F ladder and 05:15, 05:45 and 06:00 on
/// the whole -60..120 F ladder, flat dark red, in production on both 2 m temperature maps.
pub fn fit_scale_to_field_on(
    scale: DiscreteColorScale,
    values: &[f32],
    row: &FittedScaleRow,
    grid_km: Option<f64>,
) -> DiscreteColorScale {
    if !(row.min_bands > 0.0) {
        return fit_ladder_to_field(scale, values);
    }
    let levels = &scale.levels;
    if levels.len() < 3 {
        return scale;
    }
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 16 {
        return scale;
    }
    let mut quantile = |q: f64| {
        let index = ((finite.len() - 1) as f64 * q).round() as usize;
        let (_, value, _) = finite.select_nth_unstable_by(index, |a, b| a.total_cmp(b));
        f64::from(*value)
    };
    let (low, high) = (quantile(0.02), quantile(0.98));
    let step = levels[1] - levels[0];
    if !(step > 0.0) {
        return fit_ladder_to_field(scale, values);
    }
    let (first, last) = (levels[0], levels[levels.len() - 1]);
    let spread = high - low;
    let small_grid = match (grid_km, row.small_grid_km) {
        (Some(km), Some(limit)) => km.is_finite() && km > 0.0 && km <= limit,
        _ => false,
    };
    let (narrow_low, narrow_high, fine) = narrow_window(low, high, row, step);
    let whole = widened(scale.clone(), narrow_low, narrow_high);
    if small_grid {
        if narrow_high - narrow_low >= last - first {
            // The field needs the whole fixed ladder (or more) anyway.
            return fit_ladder_to_field(scale, values);
        }
        return cut_ladder(whole, steps_down(narrow_low, fine), steps_up(narrow_high, fine), fine);
    }
    let narrow_below = row.min_bands * step;
    if spread < narrow_below {
        return cut_ladder(whole, steps_down(narrow_low, fine), steps_up(narrow_high, fine), fine);
    }
    let fixed_from = row
        .full_bands
        .filter(|bands| *bands > row.min_bands)
        .map_or(narrow_below, |bands| bands * step);
    if spread >= fixed_from {
        // Wide enough for the fixed ladder, widened when the field lies
        // outside it.
        return fit_ladder_to_field(scale, values);
    }
    // Between the two: each end slides from the narrow ladder's (as
    // narrow_window cuts it at this spread) to the fixed ladder's, widened to
    // the field if it pokes out.
    let x = (spread - narrow_below) / (fixed_from - narrow_below);
    let t = x * x * (3.0 - 2.0 * x);
    let (to_low, to_high) = (first.min(low), last.max(high));
    let whole = widened(whole, to_low, to_high);
    let lo = narrow_low + (to_low - narrow_low) * t;
    let hi = narrow_high + (to_high - narrow_high) * t;
    cut_ladder(whole, (lo / step).floor(), (hi / step).ceil(), step)
}

/// The narrow range of a field whose 2nd and 98th percentiles are `low` and
/// `high`, as (bottom, top, band step).
///
/// With the row's `range_snap` (S): the bottom is the field's `low` rounded
/// down, and the top its `high` rounded up, to whole multiples of S (at least
/// S apart), cut in about 20 bands on a 1-2-5 step no finer than `min_step`
/// and no coarser than the fixed ladder's.  The ends are fixed numbers, not
/// the field's middle, so a field that drifts or breathes a few degrees from
/// frame to frame keeps the same range until it crosses a whole multiple of S.
/// WHAT BREAKAGE THIS PREVENTS (WOOF live gate7, 26 Nov 2026, canary
/// a moving 333 m grid): the range was cut at 1.6
/// times the spread about the field's middle every frame, so it re-centred
/// every frame (d02 1 km among 66-79 F, d03 333 m from 71-74 to 68-72.5 to
/// 69-70.8 F) and a 72 F patch was white in one frame and purple or teal in
/// the next.  On that run's ten gate frames the snapped range changes once on
/// d02 and once on d03.
///
/// Without `range_snap`: 1.6 times the spread about the middle, on a 1-2-5
/// step so the field spans at least `min_bands` bands (the first narrow rule).
fn narrow_window(low: f64, high: f64, row: &FittedScaleRow, step: f64) -> (f64, f64, f64) {
    let min_step = row.min_step.filter(|s| *s > 0.0).unwrap_or(step);
    if let Some(snap) = row.range_snap.filter(|s| *s > 0.0 && s.is_finite()) {
        let bottom = (low / snap).floor() * snap;
        let top = ((high / snap).ceil() * snap).max(bottom + snap);
        let fine = nice_step_at_most((top - bottom) / 20.0).max(min_step).min(step);
        return (bottom, top, fine);
    }
    let fine = nice_step_at_most((high - low) / row.min_bands).max(min_step).min(step);
    let fitted = ((high - low) * 1.6).max(row.min_bands * 1.6 * fine);
    let middle = (low + high) * 0.5;
    (middle - fitted * 0.5, middle + fitted * 0.5, fine)
}

/// How many whole `step`s below `x` the ladder starts (a value a hair under a
/// whole multiple from float division counts as that multiple).
fn steps_down(x: f64, step: f64) -> f64 {
    (x / step + 1e-9).floor()
}

/// How many whole `step`s above `x` the ladder stops (see steps_down).
fn steps_up(x: f64, step: f64) -> f64 {
    (x / step - 1e-9).ceil()
}

/// A new ladder from `start * step` to `stop * step` (whole multiples of `step`, written without float dust) on
/// which every value keeps the colour it has on `scale`: the bar is cropped to the field, the palette never stretched.
///
/// WHAT BREAKAGE THIS PREVENTS (20 Dec 2026): the whole palette was squeezed into the new range, so 70 F was icy white
/// on a small or flat grid's map and the darkest red on the next run's, and no two maps could be compared.
fn cut_ladder(scale: DiscreteColorScale, start: f64, stop: f64, step: f64) -> DiscreteColorScale {
    let count = (stop - start).max(1.0) as usize;
    let decimals = (-step.log10()).ceil().max(0.0) as i32;
    let unit = 10f64.powi(decimals);
    let levels: Vec<f64> = (0..=count).map(|i| ((start + i as f64) * step * unit).round() / unit).collect();
    let colors = levels.windows(2).map(|band| color_on_ladder(&scale, 0.5 * (band[0] + band[1]))).collect();
    DiscreteColorScale { levels, colors, ..scale }
}

/// The colour `value` has on `scale`, mixed between the two bands whose middles enclose it; past the ladder's ends,
/// the end band's.
fn color_on_ladder(scale: &DiscreteColorScale, value: f64) -> Color {
    let bands = scale.levels.len().saturating_sub(1).min(scale.colors.len());
    if bands == 0 {
        return scale.colors.first().copied().unwrap_or(Color::rgba(0, 0, 0, 0));
    }
    let middle = |i: usize| 0.5 * (scale.levels[i] + scale.levels[i + 1]);
    let above = (0..bands).find(|i| middle(*i) >= value).unwrap_or(bands - 1);
    if above == 0 || middle(above) <= value {
        return scale.colors[above];
    }
    let below = above - 1;
    let t = (value - middle(below)) / (middle(above) - middle(below));
    let (a, b) = (scale.colors[below], scale.colors[above]);
    let mix = |x: u8, y: u8| (f64::from(x) + (f64::from(y) - f64::from(x)) * t).round() as u8;
    Color::rgba(mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b), mix(a.a, b.a))
}

/// The longer side, in km, of a grid given by its cell-centre latitudes and
/// longitudes (row-major, `nx` by `ny`): the larger of the north-south and
/// east-west spans of its finite cells (east-west measured at their middle
/// latitude, across the date line when the grid straddles it).  Every
/// finite cell counts, not only the corners: a moving grid's frame drawn on
/// its previous position's view has cells without a position at its edges
/// (a recorded run d02 05:45).  None for a grid without two cells
/// a side or without two finite cells.
pub fn grid_longer_side_km(lat_deg: &[f32], lon_deg: &[f32], nx: usize, ny: usize) -> Option<f64> {
    if nx < 2 || ny < 2 || lat_deg.len() < nx * ny || lon_deg.len() < nx * ny {
        return None;
    }
    let mut reference: Option<f64> = None;
    let (mut lat_lo, mut lat_hi, mut east_lo, mut east_hi) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    let mut count = 0usize;
    for (lat, lon) in lat_deg[..nx * ny].iter().zip(&lon_deg[..nx * ny]) {
        let (lat, lon) = (f64::from(*lat), f64::from(*lon));
        if !lat.is_finite() || !lon.is_finite() {
            continue;
        }
        let lon0 = *reference.get_or_insert(lon);
        // Degrees east of the first finite cell, in -180..180.
        let east = (lon - lon0 + 540.0).rem_euclid(360.0) - 180.0;
        lat_lo = lat_lo.min(lat);
        lat_hi = lat_hi.max(lat);
        east_lo = east_lo.min(east);
        east_hi = east_hi.max(east);
        count += 1;
    }
    if count < 2 {
        return None;
    }
    const KM_PER_DEGREE: f64 = 6371.0 * std::f64::consts::PI / 180.0;
    let north_south = (lat_hi - lat_lo) * KM_PER_DEGREE;
    let east_west = (east_hi - east_lo) * KM_PER_DEGREE * ((lat_lo + lat_hi) * 0.5).to_radians().cos().abs();
    let side = north_south.max(east_west);
    side.is_finite().then_some(side)
}

/// The largest 1, 2 or 5 times a power of ten that is no more than `x`.
fn nice_step_at_most(x: f64) -> f64 {
    if !(x > 0.0) || !x.is_finite() {
        return 0.0;
    }
    let base = 10f64.powf(x.log10().floor());
    [5.0, 2.0, 1.0]
        .into_iter()
        .map(|m| m * base)
        .find(|v| *v <= x * (1.0 + 1e-9))
        .unwrap_or(base)
}

// ---------------------------------------------------------------------------
// One colour scale per product and grid for a whole run.
// ---------------------------------------------------------------------------

/// The folder a run keeps its held colour scales in, by environment: one JSON file per product and grid, written
/// by the first frame that draws it and read by every later frame, in this process or any other (the frames a
/// forecast draws as they land, the first-frame render, the end-of-run batch, a retry). `woof render` sets it to
/// `<run folder>/colour-scales`. Unset, the scales are held for this process only.
pub const SCALE_HOLD_ENV: &str = "RUSTWX_SCALE_HOLD";

/// Scales a user sets, by environment: `product=MIN:MAX[:STEP]` or `product=standard`, separated by `;`
/// (`woof render --scale`, `woof go --scale`, `woof downscale --scale`). `all=standard` asks every product for
/// its standard ladder. Units are the ones the map's colour bar shows.
pub const SCALES_ENV: &str = "RUSTWX_SCALES";

/// Grids whose longer side is no more than this share one held scale per product for the whole run: the nests and
/// moving grids a reader loops and compares side by side (and a moving grid, whose corners move every frame, has no
/// other identity). The 2 m temperature row's `small_grid_km` (a unit test holds them equal).
pub const SHARED_HOLD_GRID_KM: f64 = 250.0;

/// The scales a run holds, one per key ([`hold_key`]), first frame first.
///
/// THE BREAKAGE THIS PREVENTS (a reporter's nested run of the 1 Feb 2026 Florida freeze, 3.0.4, and the 3.0.8
/// candidate): every frame chose its own 2 m temperature range from its own field, so a loop of a narrow-range
/// nest switched between the whole -60..120 F ladder and a narrow one (3.0.2 to 3.0.7), or between narrow ranges
/// (the candidate's 5 F snapping), and one temperature changed colour from frame to frame. A held scale is chosen
/// once, from the first frame drawn, and every later frame of the run is drawn on it.
pub struct ScaleHold {
    dir: Option<std::path::PathBuf>,
    held: std::sync::Mutex<std::collections::HashMap<String, DiscreteColorScale>>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct HeldScaleFile {
    key: String,
    scale: DiscreteColorScale,
}

impl ScaleHold {
    /// A hold kept in `dir` (shared with every process that names the same folder), or in this process only.
    pub fn new(dir: Option<std::path::PathBuf>) -> Self {
        Self { dir, held: std::sync::Mutex::new(std::collections::HashMap::new()) }
    }

    /// The hold of this process's run: [`SCALE_HOLD_ENV`]'s folder, or this process alone when it is unset.
    pub fn for_the_run() -> &'static ScaleHold {
        static HOLD: std::sync::OnceLock<ScaleHold> = std::sync::OnceLock::new();
        HOLD.get_or_init(|| {
            ScaleHold::new(
                std::env::var_os(SCALE_HOLD_ENV)
                    .filter(|value| !value.is_empty())
                    .map(std::path::PathBuf::from),
            )
        })
    }

    /// The scale held under `key`, if any frame of the run has set it.
    pub fn get(&self, key: &str) -> Option<DiscreteColorScale> {
        let mut held = self.held.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(scale) = held.get(key) {
            return Some(scale.clone());
        }
        let scale = self.dir.as_deref().and_then(|dir| read_held_scale(&held_scale_path(dir, key)))?;
        held.insert(key.to_string(), scale.clone());
        Some(scale)
    }

    /// The scale held under `key`; the first frame to ask sets it with `first`. Another process that set it first
    /// wins: its file is read and this frame is drawn on its scale.
    pub fn hold(&self, key: &str, first: impl FnOnce() -> DiscreteColorScale) -> DiscreteColorScale {
        let mut held = self.held.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(scale) = held.get(key) {
            return scale.clone();
        }
        let scale = match self.dir.as_deref() {
            Some(dir) => read_or_publish_held_scale(dir, key, first),
            None => first(),
        };
        held.insert(key.to_string(), scale.clone());
        scale
    }
}

/// The file a key is held in: the key with every character outside `[A-Za-z0-9._-]` written as `_`.
fn held_scale_path(dir: &std::path::Path, key: &str) -> std::path::PathBuf {
    dir.join(format!("{}.json", file_safe(key)))
}

fn file_safe(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .collect()
}

fn read_held_scale(path: &std::path::Path) -> Option<DiscreteColorScale> {
    let text = std::fs::read_to_string(path).ok()?;
    let file: HeldScaleFile = serde_json::from_str(&text).ok()?;
    (file.scale.levels.len() >= 2 && !file.scale.colors.is_empty()).then_some(file.scale)
}

/// Read the held scale, or set it: written whole to a private file, then linked to its name, which fails if
/// another process linked first (then that one is read). A reader therefore never sees half a file.
fn read_or_publish_held_scale(
    dir: &std::path::Path,
    key: &str,
    first: impl FnOnce() -> DiscreteColorScale,
) -> DiscreteColorScale {
    let path = held_scale_path(dir, key);
    if let Some(scale) = read_held_scale(&path) {
        return scale;
    }
    let scale = first();
    let text = match serde_json::to_string_pretty(&HeldScaleFile { key: key.to_string(), scale: scale.clone() }) {
        Ok(text) => text,
        Err(_) => return scale,
    };
    let private = dir.join(format!(
        ".{}.{}-{}.part",
        file_safe(key),
        std::process::id(),
        file_safe(&format!("{:?}", std::thread::current().id()))
    ));
    let written = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&private, text.as_bytes()));
    if let Err(err) = written {
        eprintln!("rustwx: colour scale {key} is held for this process only: cannot write {}: {err}", dir.display());
        let _ = std::fs::remove_file(&private);
        return scale;
    }
    let linked = std::fs::hard_link(&private, &path);
    let _ = std::fs::remove_file(&private);
    match linked {
        Ok(()) => scale,
        Err(_) => read_held_scale(&path).unwrap_or_else(|| {
            // No link on this file system and no file: claim the name by creating it (a reader that meets it
            // half-written fails to parse it and computes its own frame's scale).
            if let Ok(mut file) = std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                use std::io::Write;
                let _ = file.write_all(text.as_bytes());
            }
            read_held_scale(&path).unwrap_or(scale)
        }),
    }
}

/// The hold key of a product on a grid: `<product>.small-grids` for every grid no longer than
/// [`SHARED_HOLD_GRID_KM`] (one scale for all of them, so the nests' loops compare), otherwise
/// `<product>.grid-<nx>x<ny>-<lat>-<lon>` from the grid's shape and its first cell with a position.
pub fn hold_key(slug: &str, lat_deg: &[f32], lon_deg: &[f32], nx: usize, ny: usize, grid_km: Option<f64>) -> String {
    if grid_km.is_some_and(|km| km.is_finite() && km > 0.0 && km <= SHARED_HOLD_GRID_KM) {
        return narrow_key(slug);
    }
    let corner = lat_deg
        .iter()
        .zip(lon_deg)
        .find(|(lat, lon)| lat.is_finite() && lon.is_finite())
        .map(|(lat, lon)| format!("{lat:.2}-{lon:.2}"))
        .unwrap_or_else(|| "unplaced".to_string());
    format!("{slug}.grid-{nx}x{ny}-{corner}{}", held_units())
}

/// What a held scale's key says of its units: a run drawn again in degrees C must not take the scale it held in
/// degrees F.
fn held_units() -> &'static str {
    match active_unit_system() {
        UnitSystem::Us => "",
        UnitSystem::Metric => ".metric",
    }
}

/// The shared key a grid's product takes when its held scale is the narrow one.
fn narrow_key(slug: &str) -> String {
    format!("{slug}{}.small-grids", held_units())
}

/// A fitted fill's scale held for the whole run (the fitted-scale table's rows: 2 m temperature and the isobaric
/// temperatures), chosen once from the first frame drawn:
///
/// - isobaric and dewpoint (`min_bands` 0): the fixed ladder, widened past the first frame's field when that lies outside it
///   ([`fit_ladder_to_field`]), held per grid;
/// - 2 m temperature on a grid no longer than `small_grid_km`, or on a larger grid whose first frame spans fewer
///   than `full_bands` bands: one narrow range shared by every such grid of the run ([`run_narrow_scale`]);
/// - otherwise the fixed ladder (widened when the field lies outside it), held per grid.
///
/// A later frame whose field leaves the held range takes the end colours under the colour bar's arrows; the colour
/// bar states the range. Nothing here reads a later frame, so frames drawn as they land need nothing more.
pub fn held_fill_scale(
    hold: &ScaleHold,
    key: &str,
    slug: &str,
    scale: DiscreteColorScale,
    values: &[f32],
    row: &FittedScaleRow,
    grid_km: Option<f64>,
) -> DiscreteColorScale {
    if !(row.min_bands > 0.0) {
        return hold.hold(key, || fit_ladder_to_field(scale, values));
    }
    let small_grid = match (grid_km, row.small_grid_km) {
        (Some(km), Some(limit)) => km.is_finite() && km > 0.0 && km <= limit,
        _ => false,
    };
    if small_grid {
        return hold.hold(&narrow_key(slug), || run_narrow_scale(scale, values, row));
    }
    if let Some(held) = hold.get(key) {
        return held;
    }
    let narrow = field_spread(values).is_some_and(|spread| {
        let step = scale.levels.get(1).zip(scale.levels.first()).map_or(0.0, |(b, a)| b - a);
        let full = row.full_bands.filter(|bands| *bands > row.min_bands).unwrap_or(row.min_bands);
        step > 0.0 && spread < full * step
    });
    let first = if narrow {
        hold.hold(&narrow_key(slug), || run_narrow_scale(scale, values, row))
    } else {
        fit_ladder_to_field(scale, values)
    };
    hold.hold(key, || first)
}

/// The 2nd to 98th percentile spread of a field (None under 16 finite values).
fn field_spread(values: &[f32]) -> Option<f64> {
    let (low, high) = field_percentiles(values)?;
    Some(high - low)
}

fn field_percentiles(values: &[f32]) -> Option<(f64, f64)> {
    field_quantiles(values, 0.02)
}

/// The values `tail` in from either end of a field's order (None under 16 finite values).
fn field_quantiles(values: &[f32], tail: f64) -> Option<(f64, f64)> {
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 16 {
        return None;
    }
    let mut quantile = |q: f64| {
        let index = ((finite.len() - 1) as f64 * q).round() as usize;
        let (_, value, _) = finite.select_nth_unstable_by(index, |a, b| a.total_cmp(b));
        f64::from(*value)
    };
    Some((quantile(tail), quantile(1.0 - tail)))
}

/// The narrow range a run holds, from its first frame: the 2nd percentile less the row's `hold_pad`, rounded down,
/// to the 98th plus the pad, rounded up, to whole `range_snap`s; cut in bands of about a 60th of it on a 1-2-5 step
/// no finer than `min_step` and no coarser than the fixed ladder's (1 F bands for 2 m temperature); arrows at both
/// ends. The pad is what the run may cool or warm by without the map leaving the range, since nothing later is
/// known when the first frame is drawn: with 30 F a first frame spanning 8 F gets a range of about 75 F, 2.4 times
/// the fixed ladder's colour per degree, and the 1 Feb 2026 Florida freeze's 1 km nest (52.7-61.5 F at the start,
/// 21.2-43.0 F at dawn, a 45 F fall through the night) stays inside it. A 10 F pad (the first build of this rule)
/// put most of that night under the range's cold end. A range as wide as the fixed ladder is the fixed ladder.
pub fn run_narrow_scale(scale: DiscreteColorScale, values: &[f32], row: &FittedScaleRow) -> DiscreteColorScale {
    let levels = &scale.levels;
    if levels.len() < 3 {
        return scale;
    }
    let Some((low, high)) = field_percentiles(values) else {
        return scale;
    };
    let step = levels[1] - levels[0];
    if !(step > 0.0) {
        return scale;
    }
    let (first, last) = (levels[0], levels[levels.len() - 1]);
    let pad = row.hold_pad.filter(|p| *p >= 0.0 && p.is_finite()).unwrap_or(0.0);
    let snap = row.range_snap.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(step);
    let bottom = ((low - pad) / snap).floor() * snap;
    let top = (((high + pad) / snap).ceil() * snap).max(bottom + snap);
    if top - bottom >= last - first {
        return fit_ladder_to_field(scale, values);
    }
    let min_step = row.min_step.filter(|s| *s > 0.0).unwrap_or(step);
    let fine = nice_step_at_most((top - bottom) / 60.0).max(min_step).min(step);
    let mut narrow = cut_ladder(widened(scale, bottom, top), steps_down(bottom, fine), steps_up(top, fine), fine);
    narrow.extend = ExtendMode::Both;
    narrow
}

/// A scale a user set for one product (`--scale product=...`).
#[derive(Debug, Clone, PartialEq)]
pub enum UserScale {
    /// The product's standard ladder: nothing fitted to a frame, nothing held.
    Standard,
    /// A fixed range in the colour bar's units, cut in bands of `step` (None: about 20 bands on a 1-2-5 step).
    Range { min: f64, max: f64, step: Option<f64> },
}

/// Parse [`SCALES_ENV`]'s value: `product=MIN:MAX[:STEP]` or `product=standard`, separated by `;`. A malformed term
/// is refused by name.
pub fn parse_user_scales(text: &str) -> Result<Vec<(String, UserScale)>, String> {
    let mut scales: Vec<(String, UserScale)> = Vec::new();
    for term in text.split(';').map(str::trim).filter(|term| !term.is_empty()) {
        let Some((product, value)) = term.split_once('=') else {
            return Err(format!("{term:?} is not product=MIN:MAX[:STEP] or product=standard"));
        };
        let (product, value) = (product.trim(), value.trim());
        if product.is_empty()
            || !product.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':' | '/'))
        {
            return Err(format!("{term:?}: {product:?} is not a product name"));
        }
        let scale = if value.eq_ignore_ascii_case("standard") {
            UserScale::Standard
        } else {
            if product == "all" {
                return Err(format!("{term:?}: all takes only `standard` (products have different units)"));
            }
            let parts: Vec<&str> = value.split(':').map(str::trim).collect();
            if !(2..=3).contains(&parts.len()) {
                return Err(format!("{term:?}: {value:?} is not MIN:MAX, MIN:MAX:STEP or standard"));
            }
            let number = |text: &str, what: &str| -> Result<f64, String> {
                text.parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("{term:?}: the {what} {text:?} is not a number"))
            };
            let (min, max) = (number(parts[0], "minimum")?, number(parts[1], "maximum")?);
            if !(max > min) {
                return Err(format!("{term:?}: the maximum {max} is not above the minimum {min}"));
            }
            let step = match parts.get(2) {
                Some(text) => {
                    let step = number(text, "step")?;
                    if !(step > 0.0) {
                        return Err(format!("{term:?}: the step {step} is not positive"));
                    }
                    let bands = (max - min) / step;
                    if bands > 1000.0 + 1e-9 {
                        return Err(format!("{term:?}: a step of {step} cuts {bands:.0} bands; at most 1000"));
                    }
                    if bands < 1.0 - 1e-9 {
                        return Err(format!("{term:?}: the step {step} is wider than the range {min}..{max}"));
                    }
                    Some(step)
                }
                None => None,
            };
            UserScale::Range { min, max, step }
        };
        if scales.iter().any(|(name, _)| name == product) {
            return Err(format!("{product:?} is given more than one scale"));
        }
        scales.push((product.to_string(), scale));
    }
    Ok(scales)
}

fn user_scales_from_env() -> &'static Result<Vec<(String, UserScale)>, String> {
    static SCALES: std::sync::OnceLock<Result<Vec<(String, UserScale)>, String>> = std::sync::OnceLock::new();
    SCALES.get_or_init(|| match std::env::var(SCALES_ENV) {
        Ok(text) => parse_user_scales(&text),
        Err(std::env::VarError::NotPresent) => Ok(Vec::new()),
        Err(std::env::VarError::NotUnicode(_)) => Err("the value is not UTF-8".to_string()),
    })
}

/// [`SCALES_ENV`]'s refusal, if its value is malformed (a door checks this before it draws anything).
pub fn user_scales_error() -> Option<String> {
    user_scales_from_env().as_ref().err().map(|err| format!("{SCALES_ENV}: {err}"))
}

/// The scale the user set for `slug` (its own term, else `all=standard`), if any.
pub fn user_scale_for(slug: &str) -> Option<UserScale> {
    let scales = user_scales_from_env().as_ref().ok()?;
    scales
        .iter()
        .find(|(name, _)| name == slug)
        .or_else(|| scales.iter().find(|(name, _)| name == "all"))
        .map(|(_, scale)| scale.clone())
}

/// `scale`'s colours over the user's range: `min..=max` in bands of the step (or about 20 on a 1-2-5 step), the
/// colours resampled from the ladder's own, cold end to warm end, arrows at both ends; a mask below the range's
/// bottom is dropped.
pub fn user_range_scale(scale: DiscreteColorScale, min: f64, max: f64, step: Option<f64>) -> DiscreteColorScale {
    let step = step.unwrap_or_else(|| {
        let nice = nice_step_at_most((max - min) / 20.0);
        if nice > 0.0 { nice } else { max - min }
    });
    let count = ((max - min) / step - 1e-9).ceil().max(1.0) as usize;
    let decimals = (-step.log10()).ceil().clamp(0.0, 12.0) as i32;
    let unit = 10f64.powi(decimals);
    let levels: Vec<f64> = (0..=count)
        .map(|i| (((min + i as f64 * step).min(max)) * unit).round() / unit)
        .collect();
    let extra = scale.colors.len().saturating_sub(scale.levels.len().saturating_sub(1));
    let colors = resampled_palette(&scale.colors, levels.len() - 1 + extra);
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Both,
        mask_below: scale.mask_below.filter(|mask| *mask > min),
    }
}

/// The one scale of a precipitation window of `hours` on every map of that window (a single run's window map, every
/// ensemble statistic, percentile and postage stamp): the precipitation classes cut at the window's top (1 h at 3 in,
/// 3 h at 6, 6 h at 8; 12 h the whole 0.01-15 in; 24 h and longer the run total's scale). Drawn with
/// [`qpf_window_legend_mode`]. See `crate::qpf::qpf_window_inches_scale` for the breakage it prevents.
pub fn qpf_window_scale(hours: u32) -> DiscreteColorScale {
    let inches = crate::qpf::qpf_window_inches_scale(hours);
    if active_unit_system() == UnitSystem::Metric { crate::qpf::in_millimetres(inches) } else { inches }
}

/// How every precipitation amount map draws its classes: one listed colour per class, every class the same length on
/// the colour bar, its edges labelled (`crate::qpf::qpf_legend_mode`).
pub fn qpf_window_legend_mode() -> LegendMode {
    crate::qpf::qpf_legend_mode()
}

/// Apply the user's scale for `slug` to a request about to be drawn (nothing when none is set). Every map door
/// calls this before it saves, so the option reaches every product.
pub fn apply_user_scale(slug: &str, request: &mut MapRenderRequest) {
    if let Some(UserScale::Range { min, max, step }) = user_scale_for(slug) {
        let scale = request.scale.resolved_discrete();
        request.scale = ColorScale::Discrete(user_range_scale(scale, min, max, step));
        request.cbar_tick_step = None;
    }
}

fn resampled_palette(anchors: &[Color], n: usize) -> Vec<Color> {
    if n == 0 || anchors.is_empty() {
        return Vec::new();
    }
    if anchors.len() == 1 || n == 1 {
        return vec![anchors[0]; n];
    }
    (0..n)
        .map(|index| {
            let t = index as f64 / (n - 1) as f64;
            let position = t * (anchors.len() - 1) as f64;
            let lower = (position.floor() as usize).min(anchors.len() - 2);
            let fraction = position - lower as f64;
            let a = anchors[lower];
            let b = anchors[lower + 1];
            let mix = |x: u8, y: u8| (f64::from(x) + (f64::from(y) - f64::from(x)) * fraction).round() as u8;
            Color::rgba(mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b), mix(a.a, b.a))
        })
        .collect()
}

/// Surface elevation in metres, on a hypsometric ramp.
///
/// The level set is deliberately non-uniform -- 25 m near sea level,
/// 250 m above 2 km -- because a linear ramp sized for the Rockies
/// renders a coastal or plains domain as one flat colour, and the whole
/// point of the product is to show a viewer the relief that is steering
/// the wind.  Fixed levels (not per-frame autoscaling) match every other
/// operational scale in this module: two domains stay comparable.
fn terrain_elevation_scale() -> DiscreteColorScale {
    let levels = terrain_elevation_levels_m();
    // The ramp to 4,500 m keeps its colours; the bands above it (render-anywhere
    // item 31, 22 Nov 2026) run from the old top's near-white through cool
    // greys into violet, so the highest terrain on Earth (8,849 m) is resolved.
    // THE BREAKAGE THIS PREVENTS: the ladder stopped at 4,500 m, so every peak
    // and the whole Tibetan Plateau were one flat white on the Everest map.
    let mut colors = terrain_palette(30);
    let high: Vec<Color> = [
        (226, 226, 234),
        (196, 198, 220),
        (160, 158, 204),
        (126, 112, 182),
        (96, 70, 152),
        (66, 36, 110),
    ]
    .iter()
    .map(|&(r, g, b)| Color::rgba(r, g, b, 255))
    .collect();
    colors.extend(resampled_palette(&high, levels.len().saturating_sub(1) - 30));
    DiscreteColorScale {
        levels,
        colors,
        extend: ExtendMode::Both,
        mask_below: None,
    }
}

fn terrain_elevation_levels_m() -> Vec<f64> {
    vec![
        0.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 700.0,
        800.0, 900.0, 1000.0, 1200.0, 1400.0, 1600.0, 1800.0, 2000.0, 2250.0, 2500.0, 2750.0,
        3000.0, 3250.0, 3500.0, 3750.0, 4000.0, 4250.0, 4500.0, 4750.0, 5000.0, 5250.0,
        5500.0, 5750.0, 6000.0, 6250.0, 6500.0, 6750.0, 7000.0, 7250.0, 7500.0, 7750.0,
        8000.0, 8250.0, 8500.0, 8750.0, 9000.0,
    ]
}

/// `n` interpolated bands across the hypsometric control points, so the
/// palette always has exactly one colour per level interval rather than
/// relying on the colormap's coarse index sampling.
fn terrain_palette(n: usize) -> Vec<Color> {
    const CONTROL: &[(u8, u8, u8)] = &[
        (63, 122, 90),
        (104, 155, 92),
        (150, 179, 97),
        (196, 199, 114),
        (222, 205, 140),
        (217, 184, 138),
        (198, 152, 112),
        (171, 122, 92),
        (146, 104, 88),
        (170, 155, 150),
        (216, 214, 216),
        (247, 247, 250),
    ];
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let (r, g, b) = CONTROL[0];
        return vec![Color::rgba(r, g, b, 255)];
    }
    (0..n)
        .map(|index| {
            let t = index as f64 / (n - 1) as f64;
            let scaled = t * (CONTROL.len() - 1) as f64;
            let lower = scaled.floor() as usize;
            let upper = (lower + 1).min(CONTROL.len() - 1);
            let frac = scaled - lower as f64;
            let mix = |a: u8, b: u8| -> u8 {
                (f64::from(a) + (f64::from(b) - f64::from(a)) * frac).round() as u8
            };
            let (ar, ag, ab) = CONTROL[lower];
            let (br, bg, bb) = CONTROL[upper];
            Color::rgba(mix(ar, br), mix(ag, bg), mix(ab, bb), 255)
        })
        .collect()
}

/// The tracer ramp the map families paint a carried scalar with: cool blue
/// through green and yellow into red and violet, with the alpha ramping up
/// so a thin plume lets the map through underneath it.
pub fn tracer_scale_colors() -> Vec<Color> {
    vec![
        Color::rgba(82, 185, 226, 42),
        Color::rgba(84, 210, 238, 78),
        Color::rgba(116, 230, 140, 116),
        Color::rgba(247, 232, 65, 160),
        Color::rgba(255, 169, 42, 200),
        Color::rgba(244, 76, 31, 226),
        Color::rgba(218, 10, 36, 238),
        Color::rgba(135, 0, 150, 246),
        Color::rgba(78, 0, 138, 252),
        Color::rgba(48, 0, 112, 255),
    ]
}

/// The same ramp at FULL saturation: identical hues, every stop opaque.
///
/// A map overlays its tracer on basemap and fields and needs the alpha
/// ramp; a cross-section's fill is the subject of the panel and has
/// nothing underneath it worth showing through, so the same plume drawn
/// with the map's alphas came out as a pale wash.  One ramp, two
/// exposures.
pub fn tracer_scale_colors_saturated() -> Vec<Color> {
    tracer_scale_colors()
        .into_iter()
        .map(|color| Color::rgba(color.r, color.g, color.b, 255))
        .collect()
}

fn smoke_scale_colors() -> Vec<Color> {
    tracer_scale_colors()
}

#[cfg(test)]
mod isobaric_temperature_fit_tests {
    use super::*;

    fn ladder_300() -> DiscreteColorScale {
        let recipe = rustwx_models::plot_recipe("300mb_temperature_height_winds").unwrap();
        let selector = FieldSelector::isobaric(CanonicalField::Temperature, 300);
        match operational_fill_scale_for_recipe(recipe, selector) {
            ColorScale::Discrete(scale) => scale,
            _ => panic!("discrete"),
        }
    }

    #[test]
    fn a_midlatitude_field_keeps_the_fixed_ladder_byte_for_byte() {
        let fixed = ladder_300();
        let values: Vec<f32> = (0..1000).map(|i| -60.0 + 25.0 * i as f32 / 999.0).collect();
        let fitted = fit_ladder_to_field(fixed.clone(), &values);
        assert_eq!(fitted.levels, fixed.levels);
        assert_eq!(fitted.colors, fixed.colors);
    }

    #[test]
    fn a_tropical_field_widens_the_ladder_and_moves_no_colour() {
        // Milton-like 300 hPa air: -33..-24 C, above the fixed -29 C top.
        let fixed = ladder_300();
        let values: Vec<f32> = (0..1000).map(|i| -33.0 + 9.0 * i as f32 / 999.0).collect();
        let fitted = fit_ladder_to_field(fixed.clone(), &values);
        let (lo, hi) = (fitted.levels[0], *fitted.levels.last().unwrap());
        assert!(lo <= -33.0 && hi >= -24.0, "ladder {lo}..{hi} misses the field");
        assert_eq!((lo, hi), (-70.0, -15.0));
        assert_eq!(fitted.levels.len() - fitted.colors.len(), fixed.levels.len() - fixed.colors.len());
        assert_eq!(fitted.levels[1] - fitted.levels[0], fixed.levels[1] - fixed.levels[0]);
        assert_eq!(fitted.colors[..fixed.colors.len()], fixed.colors[..], "every band it had keeps its colour");
        let past = &fitted.colors[fixed.colors.len() - 1..];
        assert!(past.windows(2).all(|pair| pair[0] != pair[1]), "and every new one its own: {past:?}");
    }

    /// The colour of 14 F, 32 F and 100 F is one colour on a region's map and on a whole globe's, and the globe's bar holds
    /// the Antarctic plateau and the Sahara. Fails before: the globe's ladder ran -84..96 F with the palette moved 24 F.
    #[test]
    fn a_whole_globe_keeps_the_colours_of_a_region() {
        let row = |field| fitted_scale_row(FieldSelector::height_agl(field, 2)).expect("a 2 m row");
        let ladder = |slug: &str, field| {
            let recipe = rustwx_models::plot_recipe(slug).unwrap();
            operational_fill_scale_for_recipe(recipe, FieldSelector::height_agl(field, 2)).resolved_discrete()
        };
        let ramp = |lo: f32, hi: f32| (0..4000).map(|i| lo + (hi - lo) * i as f32 / 3999.0).collect::<Vec<f32>>();
        let fixed = ladder("2m_temperature", CanonicalField::Temperature);
        let globe = fit_scale_to_field_on(fixed.clone(), &ramp(-88.0, 124.0), row(CanonicalField::Temperature), Some(20015.0));
        assert_eq!((globe.levels[0], *globe.levels.last().unwrap()), (-95.0, 130.0));
        for f in [-59.5, 10.5, 14.5, 32.5, 70.5, 100.5, 119.5] {
            assert_eq!(color_on_ladder(&globe, f), color_on_ladder(&fixed, f), "{f} F");
        }
        assert!(globe.colors.windows(2).all(|pair| pair[0] != pair[1]), "no two bands beside each other are one colour");
        let dew = ladder("2m_dewpoint", CanonicalField::Dewpoint);
        let polar = fit_scale_to_field_on(dew.clone(), &ramp(-92.0, 78.0), row(CanonicalField::Dewpoint), Some(20015.0));
        assert_eq!((polar.levels[0], *polar.levels.last().unwrap()), (-100.0, 90.0));
        assert_eq!(color_on_ladder(&polar, 60.5), color_on_ladder(&dew, 60.5));
        assert_eq!(polar.colors[60..], dew.colors[..]);
    }

    /// The map over Kuwait on its own 200 km grid: 118 to 126 F are drawn apart, not all as 120 F.
    #[test]
    fn a_small_hot_grid_is_cut_from_the_widened_ladder() {
        let recipe = rustwx_models::plot_recipe("2m_temperature").unwrap();
        let selector = FieldSelector::height_agl(CanonicalField::Temperature, 2);
        let fixed = operational_fill_scale_for_recipe(recipe, selector).resolved_discrete();
        let values: Vec<f32> = (0..1000).map(|i| 118.0 + 8.0 * i as f32 / 999.0).collect();
        let cut = fit_scale_to_field_on(fixed, &values, fitted_scale_row(selector).unwrap(), Some(200.0));
        assert_ne!(color_on_ladder(&cut, 121.0), color_on_ladder(&cut, 126.0));
    }
}

#[cfg(test)]
mod fitted_scale_table_tests {
    use super::*;

    fn ladder_2m() -> DiscreteColorScale {
        let recipe = rustwx_models::plot_recipe("2m_temperature").unwrap();
        let selector = FieldSelector::height_agl(CanonicalField::Temperature, 2);
        match operational_fill_scale_for_recipe(recipe, selector) {
            ColorScale::Discrete(scale) => scale,
            _ => panic!("discrete"),
        }
    }

    fn row_2m() -> &'static FittedScaleRow {
        fitted_scale_row(FieldSelector::height_agl(CanonicalField::Temperature, 2)).expect("a 2 m row")
    }

    /// 70 F has one colour: on a 60 km nest that spans 4 F, on a flat 500 km grid and on a continental map.
    #[test]
    fn a_temperature_keeps_its_colour_on_every_grid() {
        let row = row_2m();
        let full = ladder_2m();
        assert_eq!(full.colors.len(), full.levels.len() - 1, "one colour a band");
        let ramp = |lo: f32, hi: f32| (0..400).map(|i| lo + (hi - lo) * i as f32 / 399.0).collect::<Vec<f32>>();
        for (values, km) in [(ramp(68.0, 72.0), Some(60.0)), (ramp(66.0, 73.5), Some(500.0)), (ramp(66.0, 71.5), None)] {
            let cut = fit_scale_to_field_on(full.clone(), &values, row, km);
            assert!(cut.levels.len() < full.levels.len(), "the bar is cropped to the field");
            for f in [68.5, 70.0, 71.0] {
                let (a, b) = (color_on_ladder(&full, f), color_on_ladder(&cut, f));
                let gap = [(a.r, b.r), (a.g, b.g), (a.b, b.b)].iter().map(|(x, y)| x.abs_diff(*y)).max().unwrap();
                assert!(gap <= 4, "{f} F is {a:?} on the full ladder and {b:?} on this one");
            }
        }
    }

    #[test]
    fn every_row_parses_and_names_a_filled_field() {
        assert!(!fitted_scale_rows().is_empty());
        assert!(fitted_scale_row(FieldSelector::isobaric(CanonicalField::Temperature, 300)).is_some());
        assert!(fitted_scale_row(FieldSelector::height_agl(CanonicalField::Temperature, 2)).is_some());
        assert!(fitted_scale_row(FieldSelector::height_agl(CanonicalField::Temperature, 10)).is_none());
        assert!(fitted_scale_row(FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 500)).is_none());
    }

    #[test]
    fn an_isobaric_row_only_widens_its_ladder() {
        let recipe = rustwx_models::plot_recipe("300mb_temperature_height_winds").unwrap();
        let selector = FieldSelector::isobaric(CanonicalField::Temperature, 300);
        let fixed = match operational_fill_scale_for_recipe(recipe, selector) {
            ColorScale::Discrete(scale) => scale,
            _ => panic!("discrete"),
        };
        let row = fitted_scale_row(selector).unwrap();
        for values in [
            (0..1000).map(|i| -60.0 + 25.0 * i as f32 / 999.0).collect::<Vec<f32>>(),
            (0..1000).map(|i| -33.0 + 9.0 * i as f32 / 999.0).collect(),
            (0..1000).map(|i| -45.0 + 0.5 * i as f32 / 999.0).collect(),
        ] {
            let by_row = fit_scale_to_field(fixed.clone(), &values, row);
            let by_rule = fit_ladder_to_field(fixed.clone(), &values);
            assert_eq!(by_row.levels, by_rule.levels);
            assert_eq!(by_row.colors, by_rule.colors);
        }
    }

    #[test]
    fn a_wide_2m_field_keeps_the_fixed_ladder_byte_for_byte() {
        let fixed = ladder_2m();
        let values: Vec<f32> = (0..1000).map(|i| 40.0 + 30.0 * i as f32 / 999.0).collect();
        let fitted = fit_scale_to_field(fixed.clone(), &values, row_2m());
        assert_eq!(fitted.levels, fixed.levels);
        assert_eq!(fitted.colors, fixed.colors);
    }

    #[test]
    fn a_fine_grids_2m_field_spans_many_bands_not_one_colour() {
        // A 15 km box at 111 m: 61.2..62.6 F, under two bands of the fixed 1 F ladder.
        let fixed = ladder_2m();
        let values: Vec<f32> = (0..18225).map(|i| 61.2 + 1.4 * (i % 135) as f32 / 134.0).collect();
        let fitted = fit_scale_to_field(fixed.clone(), &values, row_2m());
        let (lo, hi) = (fitted.levels[0], *fitted.levels.last().unwrap());
        assert!(lo <= 61.2 && hi >= 62.6, "ladder {lo}..{hi} misses the field");
        let step = fitted.levels[1] - fitted.levels[0];
        assert!(step < 1.0 && step >= 0.1 - 1e-9, "step {step}");
        assert!(1.4 / step >= 6.0, "the field spans {} bands", 1.4 / step);
        assert_eq!(fitted.levels.len() - fitted.colors.len(), fixed.levels.len() - fixed.colors.len());
        // Finer bands, the same colours: 62 F here is 62 F on the full ladder.
        for (i, color) in fitted.colors.iter().enumerate() {
            assert_eq!(*color, color_on_ladder(&fixed, fitted.levels[i] + 0.5 * step));
        }
        // Levels are whole multiples of the step, written without float dust.
        assert!(fitted.levels.iter().all(|v| ((v / step).round() * step - v).abs() < 1e-9));
    }

    #[test]
    fn a_uniform_2m_field_gets_the_finest_ladder_and_no_division_by_zero() {
        let fixed = ladder_2m();
        let values = vec![55.0f32; 400];
        let fitted = fit_scale_to_field(fixed.clone(), &values, row_2m());
        let step = fitted.levels[1] - fitted.levels[0];
        // The 5 F range from 55 F, in 20-odd bands of 0.2 F.
        assert!((step - 0.2).abs() < 1e-9, "step {step}");
        assert!(fitted.levels[0] <= 55.0 && *fitted.levels.last().unwrap() >= 55.0);
        assert!(fitted.levels.len() >= 20);
    }

    /// 1001 values whose 2nd to 98th percentile spread is `spread`, about `middle`.
    fn field(middle: f32, spread: f32) -> Vec<f32> {
        let full = spread / 0.96;
        (0..=1000).map(|i| middle - full * 0.5 + full * i as f32 / 1000.0).collect()
    }

    fn width(scale: &DiscreteColorScale) -> f64 {
        scale.levels.last().unwrap() - scale.levels[0]
    }

    /// The canary's d02 (1 km moving grid, the recorded run) 05:00-06:00:
    /// 2nd-98th percentile spreads of its 2 m temperature, F, about 72.7 F.
    const D02_SPREADS: [f32; 5] = [6.51, 6.29, 5.94, 7.27, 7.17];

    #[test]
    fn consecutive_frames_either_side_of_six_f_never_jump_to_the_whole_ladder() {
        // Before: 5.94 F drew on a 9.6 F ladder and 6.29 F on the whole 180 F one.
        let fixed = ladder_2m();
        let mut previous: Option<(f64, f64)> = None;
        let mut spread = 4.0f32;
        while spread <= 14.0 {
            let values = field(72.7, spread);
            let fitted = fit_scale_to_field(fixed.clone(), &values, row_2m());
            let (lo, hi) = (fitted.levels[0], *fitted.levels.last().unwrap());
            // (1e-3: the field's own percentiles are float32.)
            assert!(lo <= f64::from(72.7 - spread * 0.5) + 1e-3 && hi >= f64::from(72.7 + spread * 0.5) - 1e-3,
                "spread {spread}: ladder {lo}..{hi} misses the field");
            assert_eq!(fitted.levels.len() - fitted.colors.len(), fixed.levels.len() - fixed.colors.len());
            if spread < 11.0 {
                // (Within a fraction of a degree of 12 F the sliding ends reach the fixed ladder's own.)
                assert!(fitted.levels != fixed.levels, "spread {spread} F drew on the whole fixed ladder");
            }
            if let Some((before_lo, before_hi)) = previous {
                // Each end moves by at most one 5 F snap (a whole number of F where the ends slide), never to the
                // other side of the scale.
                assert!((lo - before_lo).abs() <= 5.0 + 1e-6 && (hi - before_hi).abs() <= 5.0 + 1e-6,
                    "spread {spread}: ladder {lo}..{hi} after {before_lo}..{before_hi}");
            }
            previous = Some((lo, hi));
            spread += 0.05;
        }
        // From 12 F up the fixed ladder is kept byte for byte.
        let wide = fit_scale_to_field(fixed.clone(), &field(72.7, 12.5), row_2m());
        assert_eq!(wide.levels, fixed.levels);
        assert_eq!(wide.colors, fixed.colors);
    }

    #[test]
    fn a_small_grid_keeps_its_narrow_ladder_at_every_frame() {
        let fixed = ladder_2m();
        let row = row_2m();
        for spread in D02_SPREADS.into_iter().chain([2.0, 9.0, 16.0, 30.0]) {
            let values = field(72.7, spread);
            let fitted = fit_scale_to_field_on(fixed.clone(), &values, row, Some(120.0));
            let (lo, hi) = (fitted.levels[0], *fitted.levels.last().unwrap());
            // (1e-3: the field's own percentiles are float32.)
            assert!(lo <= f64::from(72.7 - spread * 0.5) + 1e-3 && hi >= f64::from(72.7 + spread * 0.5) - 1e-3,
                "spread {spread}: ladder {lo}..{hi} misses the field");
            // The narrow range: ends on whole 5 F, the field at least 30 % of it.
            assert!(lo % 5.0 == 0.0 && hi % 5.0 == 0.0, "spread {spread}: ladder {lo}..{hi}");
            assert!(f64::from(spread) / width(&fitted) >= 0.3, "spread {spread}: ladder {lo}..{hi} is too wide");
        }
        // A grid over the row's size, or of unknown size, is a large grid.
        for spread in D02_SPREADS {
            let values = field(72.7, spread);
            let large = fit_scale_to_field_on(fixed.clone(), &values, row, Some(612.0));
            let unknown = fit_scale_to_field(fixed.clone(), &values, row);
            assert_eq!(large.levels, unknown.levels);
            assert_eq!(large.colors, unknown.colors);
        }
    }

    #[test]
    fn a_narrow_field_under_six_f_is_cut_the_same_on_any_grid() {
        // d03 (333 m, 1.6-2.1 F) and d02 at 05:30 (5.94 F) draw on the narrow range on a small grid and a large one alike.
        let fixed = ladder_2m();
        for spread in [1.62f32, 2.10, 5.94] {
            let values = field(72.2, spread);
            let large = fit_scale_to_field(fixed.clone(), &values, row_2m());
            let small = fit_scale_to_field_on(fixed.clone(), &values, row_2m(), Some(32.0));
            assert_eq!(large.levels, small.levels);
            assert_eq!(large.colors, small.colors);
            assert!(width(&large) <= 15.0);
        }
    }

    #[test]
    fn a_large_grids_ordinary_field_keeps_the_fixed_ladder_byte_for_byte() {
        // The canary's 612 km 3 km parent spans 16.3-16.6 F; an ICON-EU 3 km box over Morocco 27.5 F.
        let fixed = ladder_2m();
        for (middle, spread) in [(70.5f32, 16.28f32), (55.7, 27.45)] {
            let fitted = fit_scale_to_field_on(fixed.clone(), &field(middle, spread), row_2m(), Some(612.0));
            assert_eq!(fitted.levels, fixed.levels);
            assert_eq!(fitted.colors, fixed.colors);
        }
    }

    #[test]
    fn a_grids_longer_side_is_measured_on_the_sphere() {
        // 120 x 120 cells 1 km apart near 28 N (the canary's d02), as lat/lon.
        let (nx, ny) = (120usize, 120usize);
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let y = 27.45 + j as f32 * (1.0 / 111.19);
                lat.push(y);
                lon.push(-81.36 + i as f32 * (1.0 / (111.19 * 28.0f32.to_radians().cos())));
            }
        }
        let km = grid_longer_side_km(&lat, &lon, nx, ny).unwrap();
        assert!((km - 119.0).abs() < 1.5, "{km}");
        // The same grid with its edge cells unplaced (a frame drawn on its previous position's view) is still small.
        let (mut lat_holed, mut lon_holed) = (lat.clone(), lon.clone());
        for j in 0..ny {
            for i in 0..nx {
                if i < 3 || j < 3 || i + 3 >= nx || j + 3 >= ny {
                    lat_holed[j * nx + i] = f32::NAN;
                    lon_holed[j * nx + i] = f32::NAN;
                }
            }
        }
        let km = grid_longer_side_km(&lat_holed, &lon_holed, nx, ny).unwrap();
        assert!(km > 100.0 && km < 119.0, "{km}");
        // A grid across the date line is not 360 degrees wide.
        let lat = vec![10.0f32, 10.0, 11.0, 11.0];
        let lon = vec![179.5f32, -179.5, 179.5, -179.5];
        let km = grid_longer_side_km(&lat, &lon, 2, 2).unwrap();
        assert!(km < 120.0, "{km}");
        assert_eq!(grid_longer_side_km(&[1.0], &[1.0], 1, 1), None);
        assert_eq!(grid_longer_side_km(&[f32::NAN; 4], &[0.0; 4], 2, 2), None);
    }

    #[test]
    fn the_2m_row_names_its_grid_size_and_full_band() {
        let row = row_2m();
        assert_eq!(row.small_grid_km, Some(250.0));
        assert_eq!(row.full_bands, Some(12.0));
        assert_eq!(row.range_snap, Some(5.0));
    }

    /// 2nd and 98th percentiles of 2 m temperature, F, of the ten frames (05:00-07:15 UTC) the live gate7 drew for the
    /// canary regional-follow-sea-333m (the recorded run: d02 1 km, d03 333 m) and regional-follow-low
    /// (the recorded run: its 1 km moving grid), read from each run's own stored frames.
    const GATE7_SEA_D02: [(f32, f32); 10] = [(69.47, 75.98), (69.53, 75.82), (69.61, 75.55), (69.33, 76.60), (69.31, 76.49),
        (69.02, 76.33), (68.90, 75.87), (68.53, 74.07), (68.41, 73.79), (68.32, 73.37)];
    const GATE7_SEA_D03: [(f32, f32); 10] = [(71.71, 73.42), (71.37, 72.99), (71.24, 73.16), (71.05, 72.98), (71.51, 73.60),
        (71.27, 73.17), (71.49, 73.24), (69.00, 71.74), (69.12, 72.11), (69.27, 70.40)];
    const GATE7_LOW_1KM: [(f32, f32); 10] = [(28.04, 30.13), (28.64, 30.47), (29.19, 31.46), (29.09, 30.53), (28.61, 30.19),
        (29.24, 30.99), (29.50, 30.89), (28.85, 30.61), (28.92, 31.13), (29.28, 31.43)];

    #[test]
    fn the_live_gates_moving_grids_keep_one_range_or_change_it_once() {
        // Before (live c692a77d / f72b2cff): the range re-centred every frame, d02 among 66-79 F, d03 from 71-74 to
        // 68-72.5 to 69-70.8 F, so one temperature took a different colour from frame to frame.
        let fixed = ladder_2m();
        for (name, km, frames) in [("sea d02", 137.0, GATE7_SEA_D02), ("sea d03", 36.5, GATE7_SEA_D03),
                                   ("low 1 km", 122.1, GATE7_LOW_1KM)] {
            let ranges: Vec<(f64, f64)> = frames.iter().map(|&(p2, p98)| {
                let fitted = fit_scale_to_field_on(fixed.clone(), &field((p2 + p98) * 0.5, p98 - p2), row_2m(), Some(km));
                let (lo, hi) = (fitted.levels[0], *fitted.levels.last().unwrap());
                assert!(lo <= f64::from(p2) && hi >= f64::from(p98), "{name}: {lo}..{hi} misses {p2}..{p98}");
                (lo, hi)
            }).collect();
            let changes = ranges.windows(2).filter(|w| w[0] != w[1]).count();
            assert!(changes <= 1, "{name}: the range changed {changes} times over ten frames: {ranges:?}");
        }
    }

    #[test]
    fn nice_steps_are_one_two_five() {
        assert_eq!(nice_step_at_most(0.25), 0.2);
        assert_eq!(nice_step_at_most(0.83), 0.5);
        assert_eq!(nice_step_at_most(1.0), 1.0);
        assert_eq!(nice_step_at_most(0.0), 0.0);
    }
}

/// Outgoing longwave radiation, W/m^2, 80 to 340 in 5s, in the simulated IR chart's colours: each band takes the
/// colour that chart (`RenderStyle::WeatherSatellite`) gives the brightness temperature of a black body emitting the
/// band's middle flux, T = (OLR / sigma)^(1/4). Deep cold cloud tops (under about 120 W/m^2, colder than 215 K) are
/// bright, warm clear ground dark, as on the IR chart. Not a palette of its own: the IR chart's, read through the
/// Stefan-Boltzmann law.
/// Whether a cloud-cover plane is a yes/no mask, not a fraction: the import stored it in
/// [`rustwx_models::CLOUD_YES_NO_UNITS`] (a frame with no cloud fraction of its own, rw-wrfbatch
/// `cloud_cover_units`). Never by its values: a fraction run's analysis hour is 0 everywhere and a small view can be
/// all clear or all overcast, so a value rule gives one hour or view of a run another style than the rest.
pub fn cloud_plane_is_yes_no(stored_units: &str) -> bool {
    stored_units == rustwx_models::CLOUD_YES_NO_UNITS
}

/// The one presentation rule of a cloud-cover map: a plane stored yes/no is drawn as one
/// ([`present_cloud_yes_no`]); any other is drawn on the fixed cloud-cover table (0 to 100 %, the recipe's scale),
/// whatever its values. So every hour and every view of a run take one style. True when it drew yes/no.
pub fn present_cloud_plane(request: &mut MapRenderRequest, slug: &str, stored_units: &str) -> bool {
    let yes_no = cloud_plane_is_yes_no(stored_units);
    if yes_no {
        present_cloud_yes_no(request, slug);
    }
    yes_no
}

/// Whether this process draws for the globe's data tiles (a tile sink is installed: `RW_OUTPUTS` names `tiles`).
/// The tile folder serves one style per plane for every hour and every view of a run, so on this path no ladder is
/// fitted to a frame's field: a fill the fitted-scale table names (data/fitted-scales.json) takes its table ladder
/// ([`tile_ladder`]: the fixed ladder, widened where the table says for the whole globe, 2 m to -100..130 F), and the
/// surface wind keeps its fixed ladder. A ladder fixed by the run, not by a frame (an explicit `RUSTWX_WIND_MAX_KT`),
/// still applies. A single PNG keeps the fitting.
/// THE BREAKAGE THIS PREVENTS (store replay, variable mesh F003, 27 Nov 2026): the 300 hPa temperature fill was coded on
/// four ladders across seven views (starting -65, -64, -63 and -70 C) and the page read every view on whichever style
/// was written first, up to 7 C off.
pub fn styles_fixed_for_the_run() -> bool {
    rustwx_render::sink::installed()
}

/// Draw a yes/no cloud plane as what it is: two classes, clear (not drawn, as clear sky on the cloud-cover map) and
/// cloud (the cloud-cover table's top colour), values 0 and 1 with no units, under the product's
/// [`rustwx_models::cloud_yes_no_title`].
/// THE BREAKAGE THIS PREVENTS (globe, fresh 6 h hex run, 26 Nov 2026): a mask was drawn as "Cloud Cover (%)" under a
/// 10-100 % legend.
pub fn present_cloud_yes_no(request: &mut MapRenderRequest, slug: &str) {
    for v in request.field.values.iter_mut() {
        if v.is_finite() {
            *v = if *v >= 50.0 { 1.0 } else { 0.0 };
        }
    }
    request.field.units = String::new();
    let top = *cloud_cover_scale().colors.last().expect("the cloud table has colours");
    request.scale = ColorScale::Discrete(DiscreteColorScale {
        levels: vec![-0.5, 0.5, 1.5],
        colors: vec![Color::rgba(255, 255, 255, 255), top],
        extend: ExtendMode::Neither,
        mask_below: Some(0.5),
    });
    request.legend.mode = LegendMode::Categories;
    request.cbar_tick_step = None;
    request.title = Some(crate::shared_context::static_title_with_suffix(rustwx_models::cloud_yes_no_title(slug)));
}

pub(crate) fn olr_scale() -> DiscreteColorScale {
    const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
    let ir_palette: Vec<rustwx_render::Rgba> =
        weather_palette(WeatherPalette::SimIr).into_iter().map(rustwx_render::Rgba::from).collect();
    let ir = rustwx_render::LeveledColormap::from_palette(
        &ir_palette,
        &range_step(170.0, 321.0, 2.0),
        ExtendMode::Both.into(),
        None,
    );
    let levels = range_step(80.0, 341.0, 5.0);
    let colors = levels
        .windows(2)
        .map(|band| Color::from(ir.map((0.5 * (band[0] + band[1]) / STEFAN_BOLTZMANN).powf(0.25))))
        .collect();
    DiscreteColorScale { levels, colors, extend: ExtendMode::Both, mask_below: None }
}

fn range_step(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut value = start;
    while value <= stop + 1e-9 {
        out.push(value);
        value += step;
    }
    out
}

fn normalize_longitude_for_bounds(lon: f64) -> f64 {
    let mut lon = lon % 360.0;
    if lon > 180.0 {
        lon -= 360.0;
    } else if lon <= -180.0 {
        lon += 360.0;
    }
    lon
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustwx_core::{CanonicalField, Field2D, FieldSelector, GridShape, LatLonGrid, ProductKey};
    use rustwx_render::{ColorScale, DiscreteColorScale, ExtendMode};

    /// The demo rows' ladders have no hard edge: no band is clear, the first is not white, and neighbouring bands
    /// differ by at most 24 in any channel (the older wind fill went from clear to white to blue). Fails before: no
    /// such table.
    #[test]
    fn the_smooth_ladders_have_no_hard_edge_and_no_white_start() {
        assert_eq!(SMOOTH_FILL_ROWS.len(), 5);
        for row in SMOOTH_FILL_ROWS {
            let scale = smooth_fill_scale(row);
            assert_eq!(scale.colors.len() + 1, scale.levels.len(), "{}", row.slug);
            let first = scale.colors[0];
            assert!(first.r < 200 || first.g < 200 || first.b < 200, "{}: the first band is not white", row.slug);
            for c in &scale.colors {
                assert_eq!(c.a, 255, "{}: every band is drawn", row.slug);
            }
            for pair in scale.colors.windows(2) {
                let d = |a: u8, b: u8| (a as i32 - b as i32).abs();
                let step = d(pair[0].r, pair[1].r).max(d(pair[0].g, pair[1].g)).max(d(pair[0].b, pair[1].b));
                assert!(step <= 24, "{}: a step of {step} between bands", row.slug);
            }
            for pair in row.anchors.windows(2) {
                assert!(pair[0].0 < pair[1].0, "{}: anchors in order", row.slug);
            }
            let fill = rustwx_models::plot_recipe(row.slug).expect("a recipe row");
            assert_eq!(fill.slug, row.slug);
        }
    }

    /// The globe chart rows' contour levels: isobars 900-1084 hPa every 4 hPa, each labelled; 500 hPa every 6 dam with the
    /// labelled lines on multiples of 12 dam (540, 552, 564, 576); 300 and 250 hPa every 12 dam, every line labelled.
    /// The older rows keep the operational sets. Fails before: no row had its own levels.
    #[test]
    fn the_globe_chart_rows_contour_their_own_levels() {
        let labelled = |slug: &str| {
            let row = row_contours(slug).unwrap();
            let levels = range_step(row.levels.0, row.levels.1, row.levels.2);
            levels.iter().enumerate().filter(|(k, _)| row.major_every.is_none_or(|e| k % e == 0)).map(|(_, v)| *v).collect::<Vec<f64>>()
        };
        for slug in ["mslp_10m_wind_speed", "2m_temperature_mslp_isobars"] {
            let l = labelled(slug);
            assert_eq!((l[0], *l.last().unwrap()), (900.0, 1084.0), "{slug}");
            assert!(l.iter().all(|v| v % 4.0 == 0.0) && l.contains(&936.0) && l.contains(&1052.0), "{slug}");
            assert_eq!(row_contours(slug).unwrap().levels.2, 4.0, "{slug}: every 4 hPa");
        }
        for slug in ["500mb_height_wind_speed", "500mb_cyclonic_vorticity_height_winds"] {
            let l = labelled(slug);
            assert!(l.iter().all(|v| v % 12.0 == 0.0), "{slug}: {l:?}");
            for v in [540.0, 552.0, 564.0, 576.0] {
                assert!(l.contains(&v), "{slug}: {v}");
            }
            assert_eq!(row_contours(slug).unwrap().levels.2, 6.0);
        }
        for slug in ["300mb_height_wind_speed", "250mb_height_wind_speed"] {
            let row = row_contours(slug).unwrap();
            assert_eq!((row.levels.2, row.major_every), (12.0, None), "{slug}");
            assert!(labelled(slug).iter().all(|v| v % 12.0 == 0.0));
        }
        for row in ROW_CONTOURS {
            assert!(rustwx_models::plot_recipe(row.slug).is_some(), "{}", row.slug);
            assert!(row_is_named_only(row.slug), "{}: a new row is drawn only when named", row.slug);
        }
        // The older rows: the operational sets, untouched.
        let mslp = operational_contour_layer_for_values(FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel), &[101_000.0]).unwrap();
        assert_eq!((mslp.levels[0], *mslp.levels.last().unwrap()), (864.0, 1086.0));
        let z500 = operational_contour_layer_for_values(FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 500), &[5600.0]).unwrap();
        assert_eq!((z500.levels[0], z500.major_every), (450.0, Some(2)));
        assert!(row_contours("mslp_10m_winds").is_none() && row_contours("500mb_height_winds").is_none());
    }

    /// The smoother works in km on the ground: a field stepped in blocks of four points along a row of a 0.125 degree
    /// grid at 65 N (a mesh's cells on a finer grid) comes out within a fraction of its step of the ramp it steps
    /// along, at every latitude alike; a point without a value stays without one and lends nothing to its
    /// neighbours. Fails before: no such smoother.
    #[test]
    fn the_smoother_takes_out_a_cell_staircase_by_distance_on_the_ground() {
        for lat0 in [0.0f32, 65.0] {
            let (nx, ny) = (64usize, 24usize);
            let mut lat = Vec::new();
            let mut lon = Vec::new();
            let mut v = Vec::new();
            for j in 0..ny {
                for i in 0..nx {
                    lat.push(lat0 + 0.125 * j as f32);
                    lon.push(0.125 * i as f32);
                    v.push(((i / 4) * 4) as f32);
                }
            }
            v[10 * nx + 30] = f32::NAN;
            let s = smooth_on_grid_km(&v, &lat, &lon, nx, ny, 15.0);
            assert!(s[10 * nx + 30].is_nan());
            assert!(s.iter().enumerate().all(|(k, x)| k == 10 * nx + 30 || x.is_finite()));
            // Inside (away from the edges), the smoothed field follows the ramp i - 1.5 more closely than the steps do.
            let worst = (12..ny - 12).flat_map(|j| (16..nx - 16).map(move |i| (i, j))).map(|(i, j)| (s[j * nx + i] - (i as f32 - 1.5)).abs()).fold(0.0f32, f32::max);
            let steps = (16..nx - 16).map(|i| (v[i] - (i as f32 - 1.5)).abs()).fold(0.0f32, f32::max);
            assert!(steps >= 1.5);
            if lat0 == 65.0 {
                assert!(worst < 0.25 * steps, "at {lat0} N: {worst} against the steps' {steps}");
            }
        }
        // Nothing to smooth: as it was.
        assert_eq!(smooth_on_grid_km(&[1.0, 2.0, 3.0, 4.0], &[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 0.0, 1.0], 2, 2, 0.0), vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// The vorticity ladder is centred where the chart reads it: 0 is the neutral slate, net cyclonic spin anywhere
    /// on the globe (past the pole's own 14.6) is warm, anticyclonic beyond the planet's own spin is blue.
    #[test]
    fn the_cyclonic_vorticity_ladder_reads_cyclones_warm_in_both_hemispheres() {
        let row = smooth_fill_row("500mb_cyclonic_vorticity_height_winds").unwrap();
        assert_eq!(row.fill, SmoothFill::CyclonicSigned);
        let at = |v: f64| smooth_fill_color(row, v);
        let warm = |c: Color| c.r as i32 > c.b as i32 + 60;
        let cool = |c: Color| (c.b as i32) > c.r as i32 + 40;
        for v in [18.0, 25.0, 33.0, 40.0] {
            assert!(warm(at(v)), "{v}: {:?}", at(v));
        }
        for v in [-20.0, -12.0] {
            assert!(cool(at(v)), "{v}: {:?}", at(v));
        }
        let zero = at(0.0);
        assert!(!warm(zero) && (zero.b as i32 - zero.r as i32) < 30, "0 is neutral: {zero:?}");
    }

    fn sample_request() -> MapRenderRequest {
        let shape = GridShape::new(2, 2).unwrap();
        let grid = LatLonGrid::new(
            shape,
            vec![35.0, 35.0, 36.0, 36.0],
            vec![-100.0, -99.0, -100.0, -99.0],
        )
        .unwrap();
        let field = Field2D::new(
            ProductKey::named("sample"),
            "unit",
            grid,
            vec![0.0, 1.0, 2.0, 3.0],
        )
        .unwrap();
        MapRenderRequest::new(
            field.into(),
            ColorScale::Discrete(DiscreteColorScale {
                levels: vec![0.0, 1.0, 2.0, 3.0],
                colors: vec![
                    rustwx_render::Color::rgba(0, 0, 255, 255),
                    rustwx_render::Color::rgba(255, 0, 0, 255),
                ],
                extend: ExtendMode::Neither,
                mask_below: None,
            }),
        )
    }


    // 2.9.4 rolling test (GFS 24 h, f012): the model-column IVT components ivt_column_eastward/northward drew a
    // signed transport on the 0-100 RH ladder, so every value below 0 or above 100 kg m-1 s-1 clipped to one colour.
    #[test]
    fn model_column_ivt_components_draw_on_the_signed_transport_scale() {
        for slug in ["ivt_column_eastward", "ivt_column_northward", "ivt_eastward_full_column", "ivt_northward_full_column"] {
            let recipe = rustwx_models::plot_recipe(slug).unwrap_or_else(|| panic!("recipe {slug}"));
            let selector = recipe.filled.selector.unwrap_or_else(|| panic!("selector {slug}"));
            match operational_fill_scale_for_recipe_in(recipe, selector, Hemisphere::Northern) {
                ColorScale::Discrete(scale) => {
                    assert_eq!(scale.levels.first().copied(), Some(-2000.0), "{slug}");
                    assert_eq!(scale.levels.last().copied(), Some(2000.0), "{slug}");
                }
                other => panic!("{slug}: {other:?}"),
            }
        }
    }
    #[test]
    fn clear_sky_under_the_first_cloud_level_draws_nothing() {
        let scale = cloud_cover_scale();
        assert_eq!(scale.mask_below, Some(10.0));
        assert_eq!(scale.levels.first().copied(), Some(10.0));
        assert!(matches!(scale.extend, ExtendMode::Max));
    }

    #[test]
    fn clear_sky_pixels_are_the_uncovered_basemap_and_ten_percent_draws_cloud() {
        let mut request = sample_request();
        request.width = 320;
        request.height = 240;
        request.colorbar = false;
        request.background = Color::rgba(21, 37, 58, 255);
        request.scale = ColorScale::Discrete(cloud_cover_scale());
        request.field.values.fill(f32::NAN);
        let uncovered = rustwx_render::render_image(&request).unwrap();
        let evidence = std::env::var_os("RUSTWX_CLOUD_MASK_EVIDENCE").map(std::path::PathBuf::from);
        if let Some(folder) = &evidence {
            std::fs::create_dir_all(folder).unwrap();
            uncovered.save(folder.join("cloud-uncovered.png")).unwrap();
        }
        let mut clear_images = Vec::new();
        for value in [0.0, 5.0, 9.999, 10.0, 95.0] {
            request.field.values.fill(value);
            let image = rustwx_render::render_image(&request).unwrap();
            if let Some(folder) = &evidence {
                image.save(folder.join(format!("cloud-{value}-percent.png"))).unwrap();
            }
            if value < 10.0 {
                clear_images.push((value, image));
            }
        }
        for (value, clear) in clear_images {
            assert_eq!(clear, uncovered, "{value}% cloud painted a basemap pixel");
        }
        request.field.values.fill(10.0);
        let cloudy = rustwx_render::render_image(&request).unwrap();
        let mut old_scale = cloud_cover_scale();
        old_scale.mask_below = None;
        old_scale.extend = ExtendMode::Both;
        request.scale = ColorScale::Discrete(old_scale);
        let first_level_control = rustwx_render::render_image(&request).unwrap();
        assert_eq!(cloudy, first_level_control,
                   "the clear-sky mask changed a pixel at the first drawn cloud level");
        let painted = cloudy.pixels().zip(uncovered.pixels())
            .filter(|(cloud, base)| cloud != base).count();
        assert!(painted > 100, "the first drawn cloud level painted {painted} pixels");
    }

    #[test]
    fn regional_static_design_uses_projected_grid_frame_and_smooth_legend() {
        let mut request = sample_request();

        StaticPlotDesign::new(
            (-125.0, -66.0, 24.0, 50.0),
            ProductVisualMode::FilledMeteorology,
        )
        .apply_to_request(&mut request);

        assert_eq!(request.visual_mode, ProductVisualMode::FilledMeteorology);
        assert_eq!(
            request.domain_frame.map(|frame| frame.source),
            Some(DomainFrameSource::ProjectedGrid)
        );
        assert_eq!(request.legend.mode, LegendMode::SmoothRamp);
        assert_eq!(request.render_density.fill, high_detail_fill_density());
        assert_eq!(request.render_density.palette_multiplier, 4);
    }

    /// A western domain gets the same grid frame as every other domain:
    /// the viewport frame (and the whitespace crop it brought) is only the
    /// explicit opt-in now, never a default chosen by location.
    #[test]
    fn a_western_domain_uses_the_grid_frame_like_any_other() {
        for bounds in [(-124.9, -113.8, 31.9, 42.5), (-125.7, -110.5, 30.5, 49.0)] {
            assert!(is_straight_western_domain_frame_candidate(bounds));
            let mut request = sample_request();
            StaticPlotDesign::new(bounds, ProductVisualMode::FilledMeteorology)
                .apply_to_request(&mut request);
            assert_eq!(
                request.domain_frame.map(|frame| frame.source),
                Some(DomainFrameSource::ProjectedGrid),
                "{bounds:?}"
            );
        }
    }

    #[test]
    fn rockies_static_design_keeps_projected_grid_frame() {
        let mut request = sample_request();

        StaticPlotDesign::new(
            (-112.0, -96.0, 37.0, 49.5),
            ProductVisualMode::FilledMeteorology,
        )
        .apply_to_request(&mut request);

        assert_eq!(
            request.domain_frame.map(|frame| frame.source),
            Some(DomainFrameSource::ProjectedGrid)
        );
    }

    #[test]
    fn global_filled_static_design_uses_smooth_legend_without_viewport_frame() {
        let mut request = sample_request();

        apply_static_map_design(
            &mut request,
            (-180.0, 179.999, -90.0, 90.0),
            ProductVisualMode::FilledMeteorology,
            false,
        );

        assert!(request.domain_frame.is_none());
        assert_eq!(request.legend.mode, LegendMode::SmoothRamp);
        assert_eq!(request.render_density, RenderDensity::default());
    }

    #[test]
    fn global_overlay_static_design_keeps_stepped_legend_policy() {
        let mut request = sample_request();

        apply_static_map_design(
            &mut request,
            (-180.0, 179.999, -90.0, 90.0),
            ProductVisualMode::OverlayAnalysis,
            true,
        );

        assert!(request.domain_frame.is_none());
        assert_eq!(request.legend.mode, LegendMode::SmoothRamp);
        assert_eq!(request.render_density.fill, high_detail_fill_density());
        assert_eq!(request.render_density.palette_multiplier, 4);
    }

    #[test]
    fn operational_pressure_contours_convert_units_and_mark_extrema() {
        let layer = operational_contour_layer_for_values(
            FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel),
            &[100000.0, 100200.0, 100400.0, 100600.0],
        )
        .expect("pressure contour layer");

        assert_eq!(layer.data[0], 1000.0);
        assert_eq!((layer.levels.first().copied(), layer.levels.last().copied()), (Some(864.0), Some(1086.0)));
        assert_eq!(layer.width, 1);
        assert_eq!(layer.major_every, Some(2));
        assert_eq!(layer.major_width, Some(2));
        assert_eq!(layer.pattern, ContourLinePattern::Solid);
        assert!(layer.labels);
        assert!(layer.show_extrema);
    }

    #[test]
    fn operational_height_contours_convert_to_decameters_without_extrema() {
        let layer = operational_contour_layer_for_values(
            FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 500),
            &[5400.0, 5460.0, 5520.0, 5580.0],
        )
        .expect("height contour layer");

        assert_eq!(layer.data[0], 540.0);
        assert_eq!(layer.levels.first().copied(), Some(450.0));
        assert_eq!(layer.levels.get(1).copied(), Some(456.0));
        assert_eq!(layer.color, Color::rgba(0, 0, 0, 220));
        assert_eq!(layer.major_every, Some(2));
        assert_eq!((layer.width, layer.major_width), (2, Some(3)));
        assert!(layer.labels);
        assert!(!layer.show_extrema);
    }

    /// The key arrow of a level is one speed, whatever the hour's winds. Fails before: each map took a round speed near
    /// its own 90th percentile, so one length was two speeds in one loop.
    #[test]
    fn every_wind_level_has_one_arrow_key() {
        use rustwx_core::VerticalSelector::{HeightAboveGroundMeters, IsobaricHpa};
        let keys = [1000, 925, 850, 700, 600, 500, 300, 250, 200].map(|hpa| wind_arrow_key_kt(IsobaricHpa(hpa)));
        assert_eq!(keys, [30.0, 30.0, 30.0, 50.0, 50.0, 75.0, 100.0, 100.0, 100.0]);
        assert_eq!(wind_arrow_key_kt(HeightAboveGroundMeters(10)), 20.0);
    }

    /// 700, 850 and 925 hPa heights every 3 dam with the heavier lines on multiples of 6 dam; 600 hPa and above at the
    /// 6 dam levels they had. Every level a map contours heights on has its row. Fails before: 850 and 700 hPa at 6
    /// dam, and 925 hPa, with no arm of its own, at the 10 dam levels of a field the table does not know.
    #[test]
    fn every_contoured_pressure_level_has_its_height_row() {
        let layer = |hpa| operational_contour_layer_for_values(FieldSelector::isobaric(CanonicalField::GeopotentialHeight, hpa), &[1500.0]).unwrap();
        for hpa in [700, 850, 925] {
            let l = layer(hpa);
            assert!(l.levels.windows(2).all(|w| w[1] - w[0] == 3.0), "{hpa} hPa");
            assert!(l.levels.iter().step_by(2).all(|v| v % 6.0 == 0.0), "{hpa} hPa heavier lines");
        }
        for (hpa, first, last) in [(200, 1020.0, 1320.0), (250, 900.0, 1200.0), (300, 700.0, 1096.0), (500, 450.0, 648.0), (600, 330.0, 510.0)] {
            let l = layer(hpa);
            assert!(l.levels.windows(2).all(|w| w[1] - w[0] == 6.0), "{hpa} hPa");
            assert_eq!((l.levels[0], *l.levels.last().unwrap()), (first, last), "{hpa} hPa keeps its levels");
        }
        for row in HEIGHT_CONTOURS {
            let l = layer(row.level_hpa);
            let rules = rustwx_render::ContourRules {
                halve_below_km: row.halve_below_km,
                wide_every: row.wide_every,
                wide_widths: row.wide_widths,
                ..HEIGHT_LINE_RULES
            };
            assert_eq!((l.width, l.major_width, l.rules), (2, Some(3), Some(rules)), "{}", row.level_hpa);
            assert_eq!(row.levels.2 * row.wide_every as f64, 6.0, "{} hPa on a wide map", row.level_hpa);
            assert!(row.halve_below_km[1] < row.halve_below_km[0] && row.halve_below_km[0] < HEIGHT_LINE_RULES.wide_from_km);
        }
        let mut seen = 0;
        for recipe in rustwx_models::built_in_plot_recipes() {
            let Some(selector) = recipe.contours.as_ref().and_then(|c| c.selector) else { continue };
            if selector.field == CanonicalField::GeopotentialHeight && matches!(selector.vertical, rustwx_core::VerticalSelector::IsobaricHpa(_)) {
                assert!(height_contours(selector).is_some(), "{}: no height row", recipe.slug);
                seen += 1;
            }
        }
        assert!(seen > 20, "{seen} height maps");
    }

    #[test]
    fn uh_overlays_shade_inside_their_lowest_contour_and_nothing_else_is_shaded() {
        let uh = |bottom_m, top_m| {
            FieldSelector::height_layer_agl(CanonicalField::UpdraftHelicity, bottom_m, top_m)
        };
        for (selector, lowest) in [(uh(2000, 5000), 75.0), (uh(0, 1000), 10.0),
                                   (uh(0, 2000), 25.0), (uh(0, 3000), 25.0)] {
            let outline = operational_contour_layer_for_values(selector, &[0.0; 4])
                .expect("UH outline");
            let fill = operational_contour_fill_for_values(selector, &[0.0, 80.0, 160.0, 300.0])
                .expect("UH shading");
            // The shading starts at the outline, so it sits inside it.
            assert_eq!(fill.levels[0], lowest);
            assert_eq!(outline.levels[0], lowest);
            assert_eq!(fill.levels.len(), 3);
            assert_eq!(fill.colors.len(), 3);
            assert_eq!(fill.data, vec![0.0, 80.0, 160.0, 300.0]);
            assert!(fill.levels.windows(2).all(|pair| pair[0] < pair[1]));
            // Translucent (about 35 to 50 percent), darkening up the ladder.
            assert!(fill.colors.iter().all(|c| (80..=130).contains(&c.a)));
            assert!(fill.colors.windows(2).all(|pair| pair[0].a < pair[1].a));
        }
        assert!(operational_contour_fill_for_values(
            FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel),
            &[100000.0; 4],
        )
        .is_none());
    }

    #[test]
    fn uh_fill_switch_reads_off_bright_and_defaults_to_dark() {
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert_eq!(uh_fill_style_from(Some(off)), UhFillStyle::Off);
        }
        assert_eq!(uh_fill_style_from(Some("bright")), UhFillStyle::Bright);
        assert_eq!(uh_fill_style_from(None), UhFillStyle::Dark);
        assert_eq!(uh_fill_style_from(Some("dark")), UhFillStyle::Dark);
        let bright = uh_fill_colors_bright();
        assert_eq!(bright.len(), uh_fill_colors().len());
        assert!(bright.iter().all(|c| c.a == 115 && c.r == 255));
    }

    #[test]
    fn uh_tracks_keep_the_ramp_drop_the_haze_and_outline_the_track_line() {
        use rustwx_core::{Field2D, GridShape, LatLonGrid, ProductKey};
        // The test environment leaves RUSTWX_UH_FILL unset (the default, dark).
        let shape = GridShape::new(2, 2).expect("shape");
        let grid = LatLonGrid::new(shape, vec![35.0, 35.0, 36.0, 36.0], vec![-91.0, -90.0, -91.0, -90.0])
            .expect("grid");
        let values = vec![0.0, 80.0, 300.0, 10.0];
        let field = Field2D::new(ProductKey::named("uh"), "m^2/s^2", grid, values.clone()).expect("field");
        let mut request = MapRenderRequest::for_core_weather_product(field, rustwx_render::WeatherProduct::Uh);
        let ramp = request.scale.resolved_discrete();
        apply_uh_track_style(&mut request, &values);
        let tracks = request.scale.resolved_discrete();
        assert_eq!(tracks.mask_below, Some(UH_TRACK_FLOOR));
        assert_eq!((tracks.levels, tracks.colors), (ramp.levels, ramp.colors));
        assert_eq!(request.contours.len(), 1);
        assert_eq!(request.contours[0].levels, vec![75.0]);
        assert_eq!(request.contours[0].color, Color::BLACK);
    }

    #[test]
    fn operational_wind_streamlines_are_subtle_dense_flow_texture() {
        let style = operational_wind_streamline_style(9, 7);

        assert_eq!(style.stride_x, 9);
        assert_eq!(style.stride_y, 7);
        assert_eq!(style.width, 1);
        assert!(style.color.a < 160);
        assert!(style.max_steps >= 12);
        assert!(style.step_cells > 0.0);
    }

    #[test]
    fn operational_fill_scale_masks_sparse_signal_products() {
        let reflectivity = rustwx_models::plot_recipe("composite_reflectivity").unwrap();
        let ColorScale::Discrete(reflectivity_scale) = operational_fill_scale_for_recipe(
            reflectivity,
            FieldSelector::surface(CanonicalField::CompositeReflectivity),
        ) else {
            panic!("expected reflectivity discrete scale");
        };
        assert_eq!(reflectivity_scale.levels.first().copied(), Some(10.0));
        // Re-recorded 2026-10-03: the reflectivity products moved to the
        // radar reflectivity table, which runs to 85 dBZ (was 70).
        assert_eq!(reflectivity_scale.levels.last().copied(), Some(85.0));
        assert_eq!(reflectivity_scale.extend, ExtendMode::Max);
        assert_eq!(reflectivity_scale.mask_below, Some(10.0));

        let mslp_winds = rustwx_models::plot_recipe("mslp_10m_winds").unwrap();
        let ColorScale::Discrete(mslp_wind_scale) = operational_fill_scale_for_recipe(
            mslp_winds,
            FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel),
        ) else {
            panic!("expected MSLP/10m wind discrete scale");
        };
        assert_eq!(mslp_wind_scale.levels.first().copied(), Some(10.0));
        assert_eq!(mslp_wind_scale.mask_below, Some(10.0));

        let qpf = rustwx_models::plot_recipe("1h_qpf").unwrap();
        let ColorScale::Discrete(qpf_scale) = operational_fill_scale_for_recipe(
            qpf,
            FieldSelector::surface(CanonicalField::TotalPrecipitation),
        ) else {
            panic!("expected QPF discrete scale");
        };
        assert_eq!(qpf_scale.mask_below, Some(0.01));

        let categorical = rustwx_models::plot_recipe("categorical_snow").unwrap();
        let ColorScale::Discrete(categorical_scale) = operational_fill_scale_for_recipe(
            categorical,
            FieldSelector::surface(CanonicalField::CategoricalSnow),
        ) else {
            panic!("expected categorical discrete scale");
        };
        assert_eq!(categorical_scale.extend, ExtendMode::Neither);
        assert_eq!(categorical_scale.mask_below, Some(0.5));

        let surface_smoke = rustwx_models::plot_recipe("smoke_pm25_native").unwrap();
        let ColorScale::Discrete(surface_smoke_scale) = operational_fill_scale_for_recipe(
            surface_smoke,
            FieldSelector::height_agl(CanonicalField::SmokeMassDensity, 8),
        ) else {
            panic!("expected surface smoke discrete scale");
        };
        assert_eq!(surface_smoke_scale.levels.first().copied(), Some(10.0));
        assert_eq!(surface_smoke_scale.mask_below, Some(10.0));
        assert!(surface_smoke_scale.colors[0].a < 80);

        let column_smoke = rustwx_models::plot_recipe("smoke_column").unwrap();
        let ColorScale::Discrete(column_smoke_scale) = operational_fill_scale_for_recipe(
            column_smoke,
            FieldSelector::entire_atmosphere(CanonicalField::ColumnIntegratedSmoke),
        ) else {
            panic!("expected column smoke discrete scale");
        };
        assert_eq!(column_smoke_scale.levels.first().copied(), Some(20.0));
        assert_eq!(column_smoke_scale.mask_below, Some(20.0));
        assert!(column_smoke_scale.colors[0].a < 80);
    }

    #[test]
    fn the_southern_vorticity_scale_is_the_northern_one_mirrored() {
        // B-07.  Absolute vorticity is dominated by the planetary term,
        // which changes sign at the equator, so cyclonic rotation is
        // POSITIVE in the north and NEGATIVE in the south.  The single
        // fixed -40..60 ramp gave its structured colours (orange, red,
        // purple, cyan) to the positive half, so a South American domain
        // rendered as a near-uniform grey sheet: the whole synoptic
        // cyclonic signal sat in the flat end of the ramp.
        let north = vorticity_scale_for_hemisphere(Hemisphere::Northern);
        let south = vorticity_scale_for_hemisphere(Hemisphere::Southern);

        // The northern scale is the one that shipped, unchanged.
        assert_eq!(north.levels.first().copied(), Some(-40.0));
        assert_eq!(north.levels.last().copied(), Some(60.0));

        // The southern range is the northern one reflected about zero.
        assert_eq!(south.levels.first().copied(), Some(-60.0));
        assert_eq!(south.levels.last().copied(), Some(40.0));
        assert_eq!(south.levels.len(), north.levels.len());

        // ... and so is the palette, so cyclonic rotation gets the same
        // colours in the same order a northern forecaster reads.
        assert_eq!(south.colors.len(), north.colors.len());
        let mut reversed = north.colors.clone();
        reversed.reverse();
        assert_eq!(south.colors, reversed);
        assert_ne!(south.colors, north.colors, "the palette must actually move");
    }

    #[test]
    fn the_hemisphere_comes_from_the_middle_of_the_domain() {
        // (west, east, south, north)
        assert_eq!(Hemisphere::for_bounds((-80.0, -60.0, -40.0, -20.0)),
                   Hemisphere::Southern);
        assert_eq!(Hemisphere::for_bounds((-100.0, -80.0, 25.0, 50.0)),
                   Hemisphere::Northern);
        // Straddling the equator takes the side it mostly occupies,
        // rather than flipping on a single row of cells.
        assert_eq!(Hemisphere::for_bounds((-10.0, 10.0, -30.0, 5.0)),
                   Hemisphere::Southern);
        assert_eq!(Hemisphere::for_bounds((-10.0, 10.0, -5.0, 30.0)),
                   Hemisphere::Northern);
        // Exactly symmetric about the equator is northern by convention,
        // and pinned so the tie does not drift silently.
        assert_eq!(Hemisphere::for_bounds((-10.0, 10.0, -20.0, 20.0)),
                   Hemisphere::Northern);
    }

    #[test]
    fn only_vorticity_is_hemisphere_dependent() {
        // The negative control for the threading: every other product
        // must be identical in both hemispheres, so this fails if a
        // future scale starts keying on latitude without a test.
        let cases: [(&str, FieldSelector); 3] = [
            (
                "composite_reflectivity",
                FieldSelector::surface(CanonicalField::CompositeReflectivity),
            ),
            (
                "2m_temperature",
                FieldSelector::height_agl(CanonicalField::Temperature, 2),
            ),
            (
                "mslp_10m_winds",
                FieldSelector::height_agl(CanonicalField::WindSpeed, 10),
            ),
        ];
        for (slug, selector) in cases {
            let recipe = rustwx_models::plot_recipe(slug)
                .unwrap_or_else(|| panic!("recipe {slug} should exist"));
            let north = operational_fill_scale_for_recipe_in(
                recipe, selector, Hemisphere::Northern);
            let south = operational_fill_scale_for_recipe_in(
                recipe, selector, Hemisphere::Southern);
            assert_eq!(format!("{north:?}"), format!("{south:?}"), "{slug}");
        }
    }

    /// Every value a column-plane map draws is drawn in the colour its bar
    /// shows for that value, the over-range colour at the bar's top end
    /// included.  The map lanes fill a scale densely and read it against a
    /// smooth ramp through the colours sampled at each declared level, so a
    /// sparse level set whose last band spans a quarter of the bar sampled
    /// that band at its lower edge: the supercooled water path drew its
    /// heaviest columns purple beside a bar whose top was navy, and the
    /// hydrometeor maps drew 4 g kg-1 darker than any colour on theirs.
    #[test]
    fn column_plane_maps_are_drawn_in_the_colours_their_bar_shows() {
        let mut request = sample_request();
        StaticPlotDesign::new(
            (-10.0, 10.0, 30.0, 45.0),
            ProductVisualMode::FilledMeteorology,
        )
        .apply_to_request(&mut request);
        let options = rustwx_render::ColormapBuildOptions {
            render_density: request.render_density,
            legend: request.legend,
        };
        let slugs = [
            "isotherm_height_0c",
            "isotherm_height_minus10c",
            "isotherm_height_minus20c",
            "supercooled_water_path",
            "supercooled_water_path_0_3km",
            "supercooled_water_path_3_6km",
            "cloud_water_column_max",
            "rain_water_column_max",
            "cloud_ice_column_max",
            "snow_column_max",
            "graupel_column_max",
        ];
        for slug in slugs {
            let recipe = rustwx_models::plot_recipe(slug)
                .unwrap_or_else(|| panic!("recipe {slug} should exist"));
            let selector = recipe
                .filled
                .selector
                .unwrap_or_else(|| panic!("{slug} names its stored selector"));
            let scale = operational_fill_scale_for_recipe(recipe, selector);
            let cmap = rustwx_render::build_colormap(&scale, options);
            let levels = cmap.legend_levels_for_display();
            let (low, high) = (levels[0], levels[levels.len() - 1]);
            let mut worst = (0u32, low);
            for step in 0..=2200 {
                let value = low + (high - low) * step as f64 / 2000.0;
                let fill = cmap.map(value);
                if fill.a == 0 {
                    continue;
                }
                let rel = rustwx_render::legend_tick_rel(&cmap, value).unwrap();
                let bar = rustwx_render::legend_color_at_rel(&cmap, request.legend.mode, rel);
                let distance = u32::from(fill.r.abs_diff(bar.r))
                    + u32::from(fill.g.abs_diff(bar.g))
                    + u32::from(fill.b.abs_diff(bar.b));
                if distance > worst.0 {
                    worst = (distance, value);
                }
            }
            assert!(
                worst.0 <= 60,
                "{slug}: the map draws {} in a colour {} RGB steps from the bar's colour for it",
                worst.1,
                worst.0
            );
        }
    }
}

#[cfg(test)]
mod olr_scale_tests {
    use super::*;

    /// OLR has a table of its own reading (80 to 340 W/m^2, one colour a band), and its colours are the IR chart's at
    /// the band's black-body temperature: deep cloud (100 W/m^2, about 205 K) is not the colour of warm ground
    /// (300 W/m^2, about 270 K). Fails before: OLR had no named product and drew in the generic ramp's colours.
    #[test]
    fn olr_reads_the_ir_table_through_stefan_boltzmann() {
        let scale = olr_scale();
        assert_eq!(scale.levels.first().copied(), Some(80.0));
        assert_eq!(scale.levels.last().copied(), Some(340.0));
        assert_eq!(scale.colors.len(), scale.levels.len() - 1);
        let band = |w: f64| scale.levels.windows(2).position(|b| b[0] <= w && w < b[1]).unwrap();
        let ir_palette: Vec<rustwx_render::Rgba> =
            weather_palette(WeatherPalette::SimIr).into_iter().map(rustwx_render::Rgba::from).collect();
        let ir = rustwx_render::LeveledColormap::from_palette(
            &ir_palette, &range_step(170.0, 321.0, 2.0), ExtendMode::Both.into(), None);
        let t = |w: f64| (w / 5.670_374_419e-8_f64).powf(0.25);
        assert_eq!(scale.colors[band(102.5)], Color::from(ir.map(t(102.5))));
        assert_eq!(scale.colors[band(302.5)], Color::from(ir.map(t(302.5))));
        assert_ne!(scale.colors[band(102.5)], scale.colors[band(302.5)]);
        let recipe = rustwx_models::plot_recipe("olr").expect("olr is a named product");
        assert_eq!(recipe.style, RenderStyle::WeatherOlr);
    }

    /// A cloud plane stored yes/no is drawn as one; a plane stored as a fraction keeps the cloud-cover table, whatever
    /// its values (all 0, or only 0 and 100). Fails before: a mask was drawn as "Cloud Cover (%)" on the 10-100 % table.
    #[test]
    fn a_cloud_mask_is_drawn_yes_no_and_a_fraction_as_cover() {
        assert!(cloud_plane_is_yes_no(rustwx_models::CLOUD_YES_NO_UNITS));
        assert!(!cloud_plane_is_yes_no("%"));
        assert!(!cloud_plane_is_yes_no(""));
        let grid = rustwx_render::LatLonGrid::new(
            rustwx_render::GridShape::new(2, 2).unwrap(),
            vec![10.0, 10.0, 11.0, 11.0],
            vec![20.0, 21.0, 20.0, 21.0],
        )
        .unwrap();
        let field = rustwx_render::Field2D::new(rustwx_render::ProductKey::Named("cloud_cover".into()), "%", grid, vec![0.0, 100.0, 100.0, f32::NAN]).unwrap();
        let mut request = MapRenderRequest::new(field, ColorScale::Discrete(cloud_cover_scale()));
        present_cloud_yes_no(&mut request, "cloud_cover");
        assert_eq!(request.field.values[..3], [0.0, 1.0, 1.0]);
        assert!(request.field.values[3].is_nan());
        assert_eq!(request.field.units, "");
        assert!(request.title.as_deref().unwrap().starts_with(rustwx_models::CLOUD_YES_NO_TITLE));
        // One name a layer.
        let names: std::collections::HashSet<&str> = ["cloud_cover", "low_cloud_cover", "middle_cloud_cover", "high_cloud_cover"]
            .into_iter()
            .map(rustwx_models::cloud_yes_no_title)
            .collect();
        assert_eq!(names.len(), 4);
        assert!(names.iter().all(|n| n.contains(rustwx_models::CLOUD_YES_NO_MARK)));
        let ColorScale::Discrete(scale) = &request.scale else { panic!() };
        assert_eq!(scale.levels, [-0.5, 0.5, 1.5]);
        assert_eq!(scale.colors[1], *cloud_cover_scale().colors.last().unwrap());
        assert_eq!(request.legend.mode, LegendMode::Categories);
    }

    /// The model's own grid-scale snow since the run began, in mm on the snowfall table, under a name that says so; its
    /// old name `nc` asks for the same map.
    #[test]
    fn snow_accumulation_liquid_is_the_models_grid_scale_snow_on_the_snowfall_table() {
        let recipe = rustwx_models::plot_recipe("nc").expect("the old name still asks for it");
        assert_eq!(recipe.slug, "snow_accumulation_liquid");
        let selector = recipe.filled.selector.expect("a selector");
        assert_eq!(selector, FieldSelector::surface(CanonicalField::GridScaleSnowAccumulation));
        assert_eq!(selector.key(), "grid_scale_snow_accumulation_surface");
        assert_eq!(selector.native_units(), "mm");
        assert_eq!(recipe.style, RenderStyle::WeatherSnowfall);
        let ColorScale::Discrete(scale) = operational_fill_scale_for_recipe(recipe, selector) else { panic!("nc") };
        assert_eq!(scale.levels, crate::qpf::snowfall_inches_scale().levels);
    }

    /// The model's own CAPE and CIN wear the parcel CAPE and CIN tables, not the default temperature ramp.
    #[test]
    fn the_models_cape_and_cin_wear_the_cape_and_cin_tables() {
        for (slug, preset) in [
            ("cape", rustwx_render::weather::WeatherPreset::Cape),
            ("cin", rustwx_render::weather::WeatherPreset::Cin),
        ] {
            let recipe = rustwx_models::plot_recipe(slug).expect("a named product");
            let selector = recipe.filled.selector.expect("a selector");
            let ColorScale::Discrete(scale) = operational_fill_scale_for_recipe(recipe, selector) else { panic!("{slug}") };
            assert_eq!(scale.levels, preset.scale().levels, "{slug}");
        }
    }
}

#[cfg(test)]
mod held_scale_tests {
    use super::*;

    fn ladder(slug: &str, selector: FieldSelector) -> DiscreteColorScale {
        let recipe = rustwx_models::plot_recipe(slug).unwrap();
        match operational_fill_scale_for_recipe(recipe, selector) {
            ColorScale::Discrete(scale) => scale,
            _ => panic!("discrete"),
        }
    }

    fn ladder_2m() -> DiscreteColorScale {
        ladder("2m_temperature", FieldSelector::height_agl(CanonicalField::Temperature, 2))
    }

    fn row_2m() -> &'static FittedScaleRow {
        fitted_scale_row(FieldSelector::height_agl(CanonicalField::Temperature, 2)).expect("a 2 m row")
    }

    /// 1001 values whose 2nd and 98th percentiles are `p2` and `p98`.
    fn frame(p2: f32, p98: f32) -> Vec<f32> {
        let (middle, spread) = ((p2 + p98) * 0.5, p98 - p2);
        let full = spread / 0.96;
        (0..=1000).map(|i| middle - full * 0.5 + full * i as f32 / 1000.0).collect()
    }

    fn ends(scale: &DiscreteColorScale) -> (f64, f64) {
        (scale.levels[0], *scale.levels.last().unwrap())
    }

    fn private_folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rustwx-held-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// A 333 m nest's 2 m temperature through a freeze night and the next morning, F (2nd, 98th percentile): the
    /// spread narrows under 6 F overnight and the field cools 20 F, then warms; the shape of the reporter's loop.
    const FREEZE_333M: [(f32, f32); 16] = [(47.0, 55.0), (45.5, 52.5), (43.0, 50.0), (41.0, 47.5), (39.0, 44.5),
        (37.5, 42.0), (36.0, 40.5), (35.0, 39.5), (34.0, 38.6), (33.2, 37.9), (33.0, 37.4), (33.5, 38.2), (34.8, 39.6),
        (35.4, 40.6), (36.1, 41.0), (37.0, 41.4)];

    #[test]
    fn the_frame_by_frame_rule_changes_the_freeze_loops_scale() {
        // The defect: the per-frame rule (3.0.2 to the 3.0.8 candidate, fit_scale_to_field_on) changes the scale
        // of this loop frame after frame.
        let fixed = ladder_2m();
        let ranges: Vec<(f64, f64)> = FREEZE_333M.iter()
            .map(|&(p2, p98)| ends(&fit_scale_to_field_on(fixed.clone(), &frame(p2, p98), row_2m(), Some(40.0))))
            .collect();
        let changes = ranges.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(changes >= 5, "the per-frame rule changed {changes} times: {ranges:?}");
    }

    #[test]
    fn a_runs_freeze_loop_keeps_one_2m_scale() {
        let fixed = ladder_2m();
        let hold = ScaleHold::new(None);
        let scales: Vec<DiscreteColorScale> = FREEZE_333M.iter()
            .map(|&(p2, p98)| held_fill_scale(&hold, "2m_temperature.small-grids", "2m_temperature", fixed.clone(),
                                              &frame(p2, p98), row_2m(), Some(40.0)))
            .collect();
        assert!(scales.windows(2).all(|w| w[0] == w[1]), "the held scale changed");
        // Chosen from the first frame (47-55 F) with 30 F beyond each end, on whole 5 F: 15..85 F in 1 F bands,
        // arrows at both ends; every later frame lies inside it.
        assert_eq!(ends(&scales[0]), (15.0, 85.0));
        assert_eq!(scales[0].levels[1] - scales[0].levels[0], 1.0);
        assert_eq!(scales[0].extend, ExtendMode::Both);
        // Every band the colour it has on the full ladder, so 32 F looks the same on every run.
        assert_eq!(scales[0].colors.first().copied(), Some(color_on_ladder(&fixed, 15.5)));
        assert_eq!(scales[0].colors.last().copied(), Some(color_on_ladder(&fixed, 84.5)));
    }

    /// The 1 km nest (222 x 174 km) of a 12-3-1 km run of the 1 Feb 2026 Florida freeze from HRRR's 31 Jan 18Z
    /// cycle: 2 m temperature (2nd, 98th percentile, F) every hour from 18Z to 18Z, read from the run's own frames.
    const FLORIDA_FREEZE_D03: [(f32, f32); 25] = [(52.67, 61.45), (53.08, 61.71), (52.05, 61.68), (49.01, 61.39),
        (46.16, 60.16), (41.45, 58.9), (37.79, 56.39), (35.03, 53.76), (32.55, 50.87), (30.59, 47.51), (28.79, 45.31),
        (27.38, 43.94), (26.33, 43.11), (25.14, 43.07), (23.99, 43.48), (23.03, 43.34), (22.32, 43.1), (21.74, 42.96),
        (21.16, 43.0), (23.11, 43.35), (25.91, 43.63), (28.52, 43.87), (31.7, 43.98), (34.69, 43.9), (36.93, 43.97)];

    #[test]
    fn the_florida_freeze_nest_keeps_one_scale_that_holds_its_whole_night() {
        let fixed = ladder_2m();
        // The per-frame rule (3.0.8 candidate) changed this loop's range at most hours.
        let ranges: Vec<(f64, f64)> = FLORIDA_FREEZE_D03.iter()
            .map(|&(p2, p98)| ends(&fit_scale_to_field_on(fixed.clone(), &frame(p2, p98), row_2m(), Some(222.0))))
            .collect();
        assert!(ranges.windows(2).filter(|w| w[0] != w[1]).count() >= 10, "{ranges:?}");
        let hold = ScaleHold::new(None);
        let held: Vec<DiscreteColorScale> = FLORIDA_FREEZE_D03.iter()
            .map(|&(p2, p98)| held_fill_scale(&hold, "k", "2m_temperature", fixed.clone(), &frame(p2, p98), row_2m(), Some(222.0)))
            .collect();
        assert!(held.windows(2).all(|w| w[0] == w[1]));
        let (lo, hi) = ends(&held[0]);
        assert_eq!((lo, hi), (20.0, 95.0));
        for (p2, p98) in FLORIDA_FREEZE_D03 {
            assert!(f64::from(p2) >= lo && f64::from(p98) <= hi, "{p2}..{p98} leaves {lo}..{hi}");
        }
    }

    #[test]
    fn the_live_gates_grids_keep_one_scale() {
        // Frames of the loops the candidate's own test allowed one change on.
        const D02: [(f32, f32); 3] = [(69.47, 75.98), (68.53, 74.07), (68.32, 73.37)];
        const D03: [(f32, f32); 3] = [(71.71, 73.42), (69.00, 71.74), (69.27, 70.40)];
        let fixed = ladder_2m();
        let hold = ScaleHold::new(None);
        let mut seen = Vec::new();
        for (km, frames) in [(137.0, D02), (36.5, D03)] {
            for (p2, p98) in frames {
                seen.push(held_fill_scale(&hold, "k", "2m_temperature", fixed.clone(), &frame(p2, p98), row_2m(), Some(km)));
            }
        }
        // Both nests share the one narrow range the first frame set, so their loops compare colour for colour.
        assert!(seen.windows(2).all(|w| w[0] == w[1]));
        assert_eq!(ends(&seen[0]), (35.0, 110.0));
    }

    #[test]
    fn a_large_grid_with_a_wide_field_keeps_the_fixed_ladder_byte_for_byte_all_run() {
        let fixed = ladder_2m();
        let hold = ScaleHold::new(None);
        for (p2, p98) in [(40.0, 70.0), (50.0, 56.0), (30.0, 33.0)] {
            let held = held_fill_scale(&hold, "2m_temperature.grid-a", "2m_temperature", fixed.clone(),
                                       &frame(p2, p98), row_2m(), Some(612.0));
            assert_eq!(held, fixed, "a later narrow frame left the fixed ladder");
        }
    }

    #[test]
    fn a_large_grid_whose_first_frame_is_narrow_takes_the_runs_narrow_range() {
        let fixed = ladder_2m();
        let hold = ScaleHold::new(None);
        let nest = held_fill_scale(&hold, "x.small-grids", "2m_temperature", fixed.clone(), &frame(80.0, 84.0), row_2m(), Some(40.0));
        let ocean = held_fill_scale(&hold, "2m_temperature.grid-b", "2m_temperature", fixed.clone(), &frame(79.0, 85.0), row_2m(), Some(900.0));
        let later = held_fill_scale(&hold, "2m_temperature.grid-b", "2m_temperature", fixed.clone(), &frame(60.0, 90.0), row_2m(), Some(900.0));
        assert_eq!(ocean, nest);
        assert_eq!(later, nest);
    }

    /// What a theme's steps are converted by is what the map itself is converted by: every recipe, under its slug and
    /// under the field name its scale is keyed by.
    #[test]
    fn every_recipes_unit_pair_is_the_one_its_maps_are_drawn_in() {
        use rustwx_render::map_units::UnitPair;
        let mut two_units = 0;
        for recipe in rustwx_models::built_in_plot_recipes() {
            let Some(selector) = recipe.filled.selector else { continue };
            let shown = |units| {
                let _units = enter_unit_system(units);
                crate::direct::direct_fill_unit_conversion(recipe, selector).1
            };
            let (us, metric) = (shown(UnitSystem::Us), shown(UnitSystem::Metric));
            let differ = us != metric;
            two_units += usize::from(differ);
            for name in [recipe.slug.to_string(), selector.key()] {
                for (units, is_metric) in [(us, false), (metric, true)] {
                    let found = map_units(&name, units.unwrap_or(""));
                    assert_eq!(found.is_some(), differ, "{name} in {units:?}");
                    assert!(found.is_none_or(|found| found.metric == is_metric), "{name} in {units:?}");
                }
            }
        }
        assert!(two_units > 10, "{two_units}");
        let pair = |name, shown| map_units(name, shown).map(|units| units.pair);
        assert_eq!(pair("qpf_6h", "mm"), Some(UnitPair::InchMillimetre));
        assert_eq!(pair("total_precipitation_surface", "mm"), Some(UnitPair::InchMillimetre));
        assert_eq!(pair("heat_index_2m", "degC"), Some(UnitPair::Degrees));
        assert_eq!(pair("2m_temp_0_24h_max", "degC"), Some(UnitPair::Degrees));
        assert_eq!(pair("2m_temp_0_24h_range", "degC"), Some(UnitPair::DegreesOfRange));
        assert_eq!(pair("1km_reflectivity", "dBZ"), None);
        assert_eq!(pair("2m_temperature", "\u{b0}C"), Some(UnitPair::Degrees));
        assert_eq!(pair("2m_temperature_difference", "degC"), Some(UnitPair::DegreesOfRange));
        // A stored field: by the unit its own style has in each system.
        let stored = |variable: &str, selector: rustwx_core::FieldSelector, units: &str| {
            let selector = serde_json::to_value(selector).unwrap();
            crate::viewer::store_variable_unit_pair(variable, &selector, units, rustwx_core::ModelId::WrfGdex)
        };
        use rustwx_core::{CanonicalField, FieldSelector};
        let t2 = stored("wrf_t2", FieldSelector::height_agl(CanonicalField::Temperature, 2), "K");
        assert_eq!(t2, Some(UnitPair::Degrees));
        assert_eq!(stored("wrf_refl", FieldSelector::entire_atmosphere(CanonicalField::CompositeReflectivity), "dBZ"), None);
        assert_eq!(pair("var_test_of_a_stored_t2", "degC"), None);
        name_unit_pair("var_test_of_a_stored_t2", t2);
        assert_eq!(pair("var_test_of_a_stored_t2", "degC"), Some(UnitPair::Degrees));
        assert_eq!(pair("var_test_of_a_stored_t2", "K"), None);
    }

    #[test]
    fn an_isobaric_temperature_is_held_per_grid() {
        let selector = FieldSelector::isobaric(CanonicalField::Temperature, 300);
        let fixed = ladder("300mb_temperature_height_winds", selector);
        let row = fitted_scale_row(selector).unwrap();
        let hold = ScaleHold::new(None);
        let tropical: Vec<f32> = (0..1000).map(|i| -33.0 + 9.0 * i as f32 / 999.0).collect();
        let first = held_fill_scale(&hold, "300.grid", "300mb_temperature_height_winds", fixed.clone(), &tropical, row, Some(900.0));
        assert_ne!(first, fixed);
        let midlatitude: Vec<f32> = (0..1000).map(|i| -55.0 + 10.0 * i as f32 / 999.0).collect();
        let later = held_fill_scale(&hold, "300.grid", "300mb_temperature_height_winds", fixed, &midlatitude, row, Some(900.0));
        assert_eq!(later, first);
    }

    #[test]
    fn a_hold_folder_gives_every_process_the_first_frames_scale() {
        let dir = private_folder("shared");
        let fixed = ladder_2m();
        let first = ScaleHold::new(Some(dir.clone()));
        let set = first.hold("2m_temperature.small-grids", || run_narrow_scale(fixed.clone(), &frame(47.0, 55.0), row_2m()));
        // A second process (a later frame drawn as it lands, the end-of-run batch) reads it, whatever its frame.
        let later = ScaleHold::new(Some(dir.clone()));
        let read = later.hold("2m_temperature.small-grids", || run_narrow_scale(fixed.clone(), &frame(33.0, 37.0), row_2m()));
        assert_eq!(read, set);
        assert!(dir.join("2m_temperature.small-grids.json").is_file());
        // Concurrent first frames agree on one scale and leave no private files behind.
        let race = private_folder("race");
        let scales: Vec<DiscreteColorScale> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8).map(|i| {
                let (race, fixed) = (race.clone(), fixed.clone());
                rustwx_render::threads::spawn_scoped(scope, move || ScaleHold::new(Some(race)).hold("k", || {
                    run_narrow_scale(fixed, &frame(30.0 + 3.0 * i as f32, 36.0 + 3.0 * i as f32), row_2m())
                }))
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(scales.windows(2).all(|w| w[0] == w[1]));
        let left: Vec<String> = std::fs::read_dir(&race).unwrap().filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, vec!["k.json".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&race);
    }

    #[test]
    fn hold_keys_share_small_grids_and_separate_large_ones() {
        // A metric map holds a scale of its own; the small-grid file keeps the suffix a downscaled child seeds from.
        {
            let _metric = enter_unit_system(UnitSystem::Metric);
            assert_eq!(hold_key("2m_temperature", &[10.0], &[20.0], 1, 1, Some(36.0)), "2m_temperature.metric.small-grids");
            assert!(hold_key("2m_temperature", &[10.0], &[20.0], 1, 1, Some(900.0)).ends_with(".metric"));
            let row = fitted_scale_row(FieldSelector::height_agl(CanonicalField::Temperature, 2)).unwrap();
            assert_eq!(row.hold_pad, Some(17.0), "30 F of margin is 17 C");
        }
        let lat = [27.5f32, 27.6, 27.5, 27.6];
        let lon = [-80.9f32, -80.9, -80.8, -80.8];
        assert_eq!(hold_key("2m_temperature", &lat, &lon, 2, 2, Some(36.0)), "2m_temperature.small-grids");
        assert_eq!(hold_key("2m_temperature", &lat, &lon, 2, 2, Some(612.0)), "2m_temperature.grid-2x2-27.50--80.90");
        assert_eq!(SHARED_HOLD_GRID_KM, row_2m().small_grid_km.unwrap());
        assert_eq!(row_2m().hold_pad, Some(30.0));
    }

    #[test]
    fn user_scales_parse_and_refuse_by_name() {
        assert_eq!(parse_user_scales("2m_temperature=30:60").unwrap(),
                   vec![("2m_temperature".to_string(), UserScale::Range { min: 30.0, max: 60.0, step: None })]);
        assert_eq!(parse_user_scales(" 2m_temperature=-10:20:2 ; 2m_dewpoint=standard ;all=standard").unwrap().len(), 3);
        for (bad, says) in [("2m_temperature", "is not product="), ("2m_temperature=30", "is not MIN:MAX"),
                            ("2m_temperature=60:30", "is not above"), ("2m_temperature=a:30", "the minimum \"a\""),
                            ("2m_temperature=30:60:0", "is not positive"), ("2m_temperature=30:60:50", "wider than"),
                            ("2m_temperature=0:100:0.01", "at most 1000"), ("all=0:10", "all takes only"),
                            ("=0:10", "is not a product name"), ("t=1:2;t=standard", "more than one")] {
            let err = parse_user_scales(bad).unwrap_err();
            assert!(err.contains(says), "{bad}: {err}");
        }
    }

    #[test]
    fn a_user_range_recolours_the_ladder_over_it() {
        let fixed = ladder_2m();
        let user = user_range_scale(fixed.clone(), 30.0, 60.0, None);
        assert_eq!(ends(&user), (30.0, 60.0));
        assert_eq!(user.levels.len(), 31);
        assert_eq!(user.colors.len(), 30);
        assert_eq!(user.extend, ExtendMode::Both);
        assert_eq!(user.colors.first(), fixed.colors.first());
        assert_eq!(user.colors.last(), fixed.colors.last());
        let stepped = user_range_scale(fixed, 35.0, 41.0, Some(0.5));
        assert_eq!(stepped.levels.len(), 13);
        assert_eq!(stepped.levels[1], 35.5);
    }
}

/// Render-anywhere round 2 (22 Nov 2026): fixed physical ladders wide enough
/// for the planet, and units by place.
#[cfg(test)]
mod render_anywhere_tests {
    use super::*;
    use rustwx_render::DiscreteColorScale;

    fn band_of(scale: &DiscreteColorScale, value: f64) -> Option<usize> {
        scale.levels.windows(2).position(|band| value >= band[0] && value < band[1])
    }

    fn distinct_bands(scale: &DiscreteColorScale, values: &[f64]) -> usize {
        let mut colors: Vec<Color> = values
            .iter()
            .filter_map(|value| band_of(scale, *value).map(|band| scale.colors[band]))
            .collect();
        colors.dedup();
        colors.len()
    }

    fn recipe(slug: &str) -> &'static PlotRecipe {
        rustwx_models::plot_recipe(slug).expect("recipe is registered")
    }

    fn scale_for(slug: &str, units: UnitSystem) -> DiscreteColorScale {
        let recipe = recipe(slug);
        let _guard = enter_unit_system(units);
        // A window's recipe names no stored field of its own; its fill is precipitation.
        let selector = recipe.filled.selector.unwrap_or(FieldSelector::surface(CanonicalField::TotalPrecipitation));
        operational_fill_scale_for_recipe(recipe, selector).resolved_discrete()
    }

    /// Item 26: NW Spitsbergen held 2 to 8 mm of precipitable water and rendered
    /// one colour.  The values must fall in several bands, and nothing at or
    /// above a quarter inch may change colour.
    #[test]
    fn arctic_precipitable_water_is_resolved_and_the_wet_bands_are_unchanged() {
        let scale = scale_for("precipitable_water", UnitSystem::Us);
        let arctic_inches: Vec<f64> = [2.0, 3.0, 4.0, 5.0, 6.5, 8.0].iter().map(|mm| mm / 25.4).collect();
        assert!(distinct_bands(&scale, &arctic_inches) >= 4, "{:?}", scale.levels);
        assert_eq!(scale.levels[0], 0.0);
        let old = precipitable_water_quarter_inch_scale();
        for (index, level) in old.levels.iter().enumerate().take(old.colors.len()) {
            let band = band_of(&scale, level + 0.01).unwrap();
            assert_eq!(scale.colors[band], old.colors[index], "band from {level} in");
        }
        let metric = scale_for("precipitable_water", UnitSystem::Metric);
        assert!(distinct_bands(&metric, &[2.0, 3.0, 4.0, 5.0, 6.5, 8.0]) >= 4);
        assert_eq!(metric.colors.len(), metric.levels.len() - 1);
    }

    /// Item 26: the Arctic 2 m dewpoint (-30 to 0 F) rendered one brown wash.
    #[test]
    fn arctic_surface_dewpoint_is_resolved_below_zero_f_and_unchanged_above() {
        let scale = scale_for("2m_dewpoint_10m_winds", UnitSystem::Us);
        assert!(distinct_bands(&scale, &[-35.0, -25.0, -15.0, -5.0]) == 4);
        let colors = surface_dewpoint_colors();
        let mut stock = weather_palette(WeatherPalette::Dewpoint);
        stock.remove(0);
        stock.push(*stock.last().unwrap());
        assert_eq!(colors[40..], stock[40..], "0 F and up keep their colours");
        let luminance = |c: Color| 0.3 * c.r as f64 + 0.59 * c.g as f64 + 0.11 * c.b as f64;
        assert!(luminance(colors[0]) - luminance(colors[39]) > 120.0, "the cold ramp has range");
    }

    /// Item 31: terrain above 4,500 m was one white; Everest is 8,849 m.
    #[test]
    fn terrain_ladder_reaches_the_highest_ground_and_keeps_its_low_colours() {
        let scale = scale_for("terrain_height", UnitSystem::Us);
        assert!(*scale.levels.last().unwrap() >= 8900.0);
        assert!(distinct_bands(&scale, &[4600.0, 5200.0, 5800.0, 6500.0, 7200.0, 8000.0, 8800.0]) == 7);
        assert_eq!(scale.colors[..30], terrain_palette(30)[..]);
    }

    /// Item 11: units by place.
    #[test]
    fn units_follow_the_place_and_an_explicit_choice_wins() {
        let at = |lat: f64, lon: f64| UnitSystem::resolve(None, Some((lat, lon)), (0.0, 1.0, 0.0, 1.0));
        for (name, lat, lon) in [
            ("Seattle", 47.6, -122.3), ("Chicago", 41.9, -87.6), ("Cleveland", 41.5, -81.7),
            ("Rochester", 43.16, -77.6), ("Boston", 42.36, -71.06), ("Miami", 25.8, -80.2),
            ("Key West", 24.56, -81.78), ("Brownsville", 25.9, -97.5), ("El Paso", 31.76, -106.45),
            ("San Diego", 32.72, -117.16), ("Duluth", 46.79, -92.1), ("Bangor", 44.8, -68.77),
            ("Anchorage", 61.2, -149.9), ("Honolulu", 21.3, -157.86), ("San Juan", 18.47, -66.1),
            ("Guam", 13.45, 144.79), ("Pago Pago", -14.28, -170.7), ("Denver", 39.74, -104.99),
        ] {
            assert_eq!(at(lat, lon), UnitSystem::Us, "{name}");
        }
        for (name, lat, lon) in [
            ("Vancouver", 49.28, -123.12), ("Toronto", 43.65, -79.38), ("Montreal", 45.5, -73.57),
            ("Winnipeg", 49.9, -97.1), ("Tijuana", 32.45, -117.0), ("Monterrey", 25.67, -100.3),
            ("Havana", 23.1, -82.4), ("Nassau", 25.05, -77.35), ("Singapore", 1.35, 103.82),
            ("Suva", -18.14, 178.44), ("Longyearbyen", 78.22, 15.65), ("Cape Town", -33.92, 18.42),
            ("Lhasa", 29.65, 91.13), ("Kota Kinabalu", 5.98, 116.07), ("Apia", -13.83, -171.76),
        ] {
            assert_eq!(at(lat, lon), UnitSystem::Metric, "{name}");
        }
        // The map's own centre when no place is named; a whole globe stays US.
        assert_eq!(UnitSystem::resolve(None, None, (102.0, 105.0, -1.0, 2.0)), UnitSystem::Metric);
        assert_eq!(UnitSystem::resolve(None, None, (-123.0, -121.0, 37.0, 39.0)), UnitSystem::Us);
        assert_eq!(UnitSystem::resolve(None, None, (-180.0, 180.0, -90.0, 90.0)), UnitSystem::Us);
        // A box written across 180 (Fiji).
        assert_eq!(UnitSystem::resolve(None, None, (176.0, -178.0, -20.0, -15.0)), UnitSystem::Metric);
        assert_eq!(UnitSystem::resolve(Some("us"), Some((1.35, 103.82)), (0.0, 1.0, 0.0, 1.0)), UnitSystem::Us);
        assert_eq!(UnitSystem::resolve(Some("metric"), None, (-123.0, -121.0, 37.0, 39.0)), UnitSystem::Metric);
    }

    /// render-anywhere item 52 (Fiji, Sabah and Riau, 22 Nov 2026): a tropical 2 m temperature map was one maroon
    /// field. From 20 to 36 C the metric ladder now passes through at least five hues (30-degree hue sectors), where
    /// the Fahrenheit ladder's 68 to 97 F spends two; it stays fixed, and joins the Fahrenheit ladder at 10 C.
    #[test]
    fn a_warm_metric_temperature_map_spreads_over_distinct_hues() {
        fn hue_sector(color: &Color) -> Option<i32> {
            let (r, g, b) = (color.r as f64 / 255.0, color.g as f64 / 255.0, color.b as f64 / 255.0);
            let (max, min) = (r.max(g).max(b), r.min(g).min(b));
            if max - min < 0.12 {
                return None; // greyish: no hue
            }
            let h = if max == r {
                60.0 * (((g - b) / (max - min)).rem_euclid(6.0))
            } else if max == g {
                60.0 * ((b - r) / (max - min) + 2.0)
            } else {
                60.0 * ((r - g) / (max - min) + 4.0)
            };
            Some((h / 30.0).floor() as i32)
        }
        let sectors = |scale: &DiscreteColorScale, lo: f64, hi: f64, step: f64| {
            let mut seen = std::collections::BTreeSet::new();
            let mut v = lo;
            while v <= hi {
                if let Some(s) = hue_sector(&scale.colors[band_of(scale, v).unwrap()]) {
                    seen.insert(s);
                }
                v += step;
            }
            seen.len()
        };
        let c = scale_for("2m_temperature_10m_winds", UnitSystem::Metric);
        let f = scale_for("2m_temperature_10m_winds", UnitSystem::Us);
        let metric = sectors(&c, 20.25, 36.0, 0.5);
        let us = sectors(&f, 68.5, 96.5, 1.0);
        assert!(metric >= 5, "metric 20-36 C: {metric} hue sectors");
        assert!(us <= 3, "the US ladder is unchanged: {us} hue sectors");
        // Neighbouring whole degrees from 20 to 36 C never share a colour.
        for whole in 20..36 {
            let a = c.colors[band_of(&c, whole as f64 + 0.25).unwrap()];
            let b = c.colors[band_of(&c, whole as f64 + 1.25).unwrap()];
            assert_ne!(a, b, "{whole} C");
        }
        // It meets the Fahrenheit ladder's 50 F anchor at 10 C.
        let joined = c.colors[band_of(&c, 10.25).unwrap()];
        assert!((joined.r as i32 - 0xf8).abs() <= 2 && (joined.g as i32 - 0xee).abs() <= 6, "{joined:?}");
    }

    /// Metric ladders wear the US ladder's colour for the same physical value,
    /// so two maps of one field compare whichever units they are in.
    #[test]
    fn metric_temperature_and_dewpoint_match_the_fahrenheit_colours() {
        let f = scale_for("2m_temperature_10m_winds", UnitSystem::Us);
        let c = scale_for("2m_temperature_10m_winds", UnitSystem::Metric);
        assert_eq!(c.colors.len(), c.levels.len() - 1);
        // Band midpoints, so the Fahrenheit value is the one the band was coloured by.
        // Below 10 C; from 10 C up the metric ladder has its own warm half (item 52, its own test).
        for celsius in [-39.75, -12.25, 0.25, 4.75, 9.25] {
            let fahrenheit = celsius * 9.0 / 5.0 + 32.0;
            assert_eq!(
                c.colors[band_of(&c, celsius).unwrap()],
                f.colors[band_of(&f, fahrenheit).unwrap()],
                "{celsius} C"
            );
        }
        let fd = scale_for("2m_dewpoint_10m_winds", UnitSystem::Us);
        let cd = scale_for("2m_dewpoint_10m_winds", UnitSystem::Metric);
        for celsius in [-34.75, -19.75, -4.75, 10.25, 24.25] {
            let fahrenheit = celsius * 9.0 / 5.0 + 32.0;
            assert_eq!(
                cd.colors[band_of(&cd, celsius).unwrap()],
                fd.colors[band_of(&fd, fahrenheit).unwrap()],
                "{celsius} C"
            );
        }
        // Precipitation and snow in metric keep the inch ladders' colours.
        for (slug, last) in [("total_qpf", 750.0), ("1h_qpf", 75.0), ("snow_10to1_window", 150.0), ("snow_depth_total", 450.0),
                             ("freezing_rain_accumulation", 50.0)] {
            let (us, metric) = (scale_for(slug, UnitSystem::Us), scale_for(slug, UnitSystem::Metric));
            assert_eq!(metric.colors, us.colors, "{slug}: one amount, one colour");
            assert_eq!(metric.levels.len(), us.levels.len(), "{slug}");
            assert_eq!(metric.levels.last(), Some(&last), "{slug}");
            assert!(metric.levels.windows(2).all(|pair| pair[1] > pair[0]), "{slug}: {:?}", metric.levels);
        }
        // Outdoor heat stress keeps its colours; a spread in K, wind and reflectivity are one map in both systems.
        let (us, metric) = (scale_for("wbgt_2m", UnitSystem::Us), scale_for("wbgt_2m", UnitSystem::Metric));
        assert_eq!((metric.levels[0], &metric.colors), (10.0, &us.colors));
        for slug in ["href_sprd_2m_temperature", "10m_wind_gusts", "composite_reflectivity", "850mb_temperature_height_winds"] {
            assert_eq!(scale_for(slug, UnitSystem::Us), scale_for(slug, UnitSystem::Metric), "{slug}");
        }
    }
}
