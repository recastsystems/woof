//! Native model levels for the globe: every 3-D field of a hex history on every model level, one per-cell plane a
//! field, level and hour (`levels/<field>/<LLL>/<HHH>.wcp`), in `cells.wcc` file order.
//!
//! The product table's row for levels is [`LEVEL_FIELDS`]: a new field is one new row. Off by default: only
//! `gpuwm-hex levels` and `--levels` on `gpuwm-hex globe`/`tiles` write these planes.
//!
//! A plane (`WCP1`, little-endian): `'WCP1'`, a u32 header length `H`, `H` bytes of JSON (field, grid, level, hour,
//! cells, order, units, coding, min, max, p005, p995, nan, clear), then one zlib stream of `2N` bytes: the `N` high
//! bytes, then the `N` low bytes, of `N` 16-bit codes in the cell file's order. Fill planes take zigzag differences of
//! whole codes (wrapping, from 0: `rw_wxtiles::codec` `Delta::Word` along one row of `N`), the packed wind plane takes
//! byte-wise differences (`Delta::Bytes`).
//!
//! Codes: 0 no value (NaN); 1 clear (at or under a log field's floor); 2..=65535 a value, `lo + (code - 2) * step`
//! (linear) or `10^(lo + (code - 2) * step)` (log10). The step is the row's fixed physical step, or, where a plane's
//! range over 65,533 codes is coarser, that coarser step; either way the header gives it, so a value read back is
//! within half the header's step of the frame's own (in log10 space for a log field).
//!
//! The wind plane is `Coder::encode_wind` of the cell's (u, v) in knots (`rw_wxtiles::coding`, the globe's one wind
//! curve), held to it by a test in `rw_wxtiles::levels`.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::KeepError;

/// The table's name and version, recorded in every marker and the index.
pub const TABLE_VERSION: &str = "LEVEL_FIELDS v2";
pub const WCP_MAGIC: &[u8; 4] = b"WCP1";
pub const INDEX_SCHEMA: &str = "woof-wxlevels/1";
/// Knots in a metre per second (the renderer's `m/s * 1.9438445`, rustwx-products viewer.rs).
pub const KT_PER_MS: f64 = 1.9438445;
/// Rd / cp of the hex column tools (`points.rs`: RGAS 287, CP = 3.5 RGAS).
pub const KAPPA: f64 = crate::points::RGAS / crate::points::CP;
/// The deflate level the sizes in the design were measured at.
pub const DEFLATE_LEVEL: u32 = 6;
/// The wind curve's bend (`rw_wxtiles::coding::WIND_K`): code offset 127 stands for 300 kt.
pub const WIND_K: f64 = 93.0;
/// The highest code a value takes, and the number of value codes (2..=65535).
pub const VALUE_CODES: f64 = 65533.0;

/// The vertical grid a field lives on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Grid {
    /// The model's full levels (`nVertLevels`, 127 here).
    Full,
    /// The interfaces between them (`nVertLevelsP1`, where `w` lives).
    Interface,
    /// The land model's soil layers (`nSoilLevels`).
    Soil,
}

impl Grid {
    pub fn name(self) -> &'static str {
        match self {
            Grid::Full => "full",
            Grid::Interface => "interface",
            Grid::Soil => "soil",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Grid::Full => "level",
            Grid::Interface => "interface",
            Grid::Soil => "soil layer",
        }
    }
}

/// What a field is made from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The frame's own variable on the cells, word for word (times the row's scale).
    Direct(&'static str),
    /// `theta * (pressure / 1e5)^(Rd/cp)`.
    Temperature,
    /// `hypot(u_zonal, v_meridional)`.
    WindSpeed,
    /// `u_zonal`, `v_meridional` packed on the globe's wind curve (the barbs).
    Wind,
    /// Relative humidity over water: `100 e / es(T)`, `e = p qv / (0.622 + qv)`, `es` Bolton's
    /// `6.112 exp(17.67 Tc / (Tc + 243.5))` hPa (the renderer's own, rustwx-products windowed_decoder.rs), floored
    /// at 0.
    Rh,
}

impl Source {
    /// The frame variables a field reads.
    pub fn inputs(self) -> &'static [&'static str] {
        match self {
            Source::Direct(name) => match name {
                "theta" => &["theta"],
                "pressure" => &["pressure"],
                "rho" => &["rho"],
                "qv" => &["qv"],
                "u_zonal" => &["u_zonal"],
                "v_meridional" => &["v_meridional"],
                "w" => &["w"],
                _ => &[],
            },
            Source::Temperature => &["theta", "pressure"],
            Source::WindSpeed | Source::Wind => &["u_zonal", "v_meridional"],
            Source::Rh => &["theta", "pressure", "qv"],
        }
    }

    /// The one variable a direct field reads (for variables outside the shared input list).
    pub fn direct(self) -> Option<&'static str> {
        match self {
            Source::Direct(name) => Some(name),
            _ => None,
        }
    }
}

/// How a field's values become codes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Coding {
    /// `value = lo + (code - 2) * step`.
    Linear { step: f64 },
    /// `value = 10^(lo + (code - 2) * step)`; values at or under `floor` (in the shown units) are clear (code 1).
    Log10 { step: f64, floor: f64 },
    /// The globe's wind curve, u high byte, v low byte, 128 calm.
    Wind,
}

/// A fixed style, the same for every level and hour (from the renderer's own product table).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedStyle {
    /// 0 to 100 % by 1 % on the renderer's RH palette (its upper-air RH scale).
    Rh,
    /// The renderer's reflectivity table, with its clear-below mask (10 dBZ).
    Reflectivity,
    /// One log ladder for the five water fields: 1e-3 to 10 g/kg, 1-2-5 a decade, clear under 1e-3 g/kg.
    WaterLadder,
    /// 230 to 330 K by 5 K.
    SoilTemperature,
    /// 0 to 0.5 m3/m3 by 0.025.
    SoilMoisture,
    /// One isotach ladder for every level, 0 to 200 kt by 5 kt on the renderer's wind palette, so a colour is one
    /// speed at every height. THE BREAKAGE THIS PREVENTS: a per-level range gave 40 kt at the ground the colour of
    /// 160 kt in the jet, and a climb read the jet as no stronger than the surface wind.
    WindSpeed,
    /// A log ladder from 0.3 to 30 m2/s2, clear under 0.3. THE BREAKAGE THIS PREVENTS: above the boundary layer the
    /// scheme holds its 0.2 m2/s2 start value everywhere; a per-level range put that value at the top of its legend
    /// and painted the whole globe the top colour.
    Tke,
}

/// How a field's colour table is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StyleRule {
    /// One style for every level and hour.
    Fixed(FixedStyle),
    /// A range made once per run and level from every hour's p0.5 and p99.5, widened to nice steps (symmetric about
    /// zero where the field changes sign; 1-2-5 a decade where it is a log field), then widened again to the widest
    /// of the levels within two of it.
    PerLevel { symmetric: bool, log: bool },
    /// No style (the hidden wind plane).
    None,
}

/// The renderer palettes a level style is drawn with (`rustwx_render::WeatherPalette`, mapped in rw-wxtiles).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Palette {
    Temperature,
    Winds,
    Rh,
    Reflectivity,
    Hydrometeor,
    /// `WeatherPalette::Advection`: the renderer's blue-white-red diverging palette (its omega and advection).
    Diverging,
    /// `WeatherPalette::IsothermHeight`: purple through green and yellow to red, sequential.
    Sequential,
    /// `WeatherPalette::SupercooledWater`: sequential blues into purple.
    Blues,
}

/// One row of the level table.
#[derive(Debug, Clone, Copy)]
pub struct LevelField {
    pub id: &'static str,
    pub name: &'static str,
    pub units: &'static str,
    pub family: &'static str,
    pub source: Source,
    pub source_text: &'static str,
    pub grid: Grid,
    /// Frame units to shown units (qv kg/kg to g/kg is 1000, Pa to hPa 0.01).
    pub scale: f64,
    pub coding: Coding,
    pub style: StyleRule,
    pub palette: Palette,
    /// The error a value read back carries at the row's step.
    pub error: &'static str,
    /// The wind plane a fill draws barbs from.
    pub barbs: Option<&'static str>,
    /// Not in the picker (the packed wind plane).
    pub hidden: bool,
    /// In the carry-away demo set.
    pub demo: bool,
    /// Offered only when some hour holds a value other than zero (the four GWD/PBL tendencies F004 left at zero
    /// everywhere: written by name and never filled).
    pub only_if_nonzero: bool,
    /// Drawn over land only: "no value" where the run's land mask says water. THE BREAKAGE THIS PREVENTS: the land
    /// model's soil arrays hold fill values over the sea (273 K over the open Pacific), and the soil layers painted
    /// the oceans.
    pub land_only: bool,
}

const fn row(
    id: &'static str,
    name: &'static str,
    units: &'static str,
    family: &'static str,
    source: Source,
    source_text: &'static str,
    grid: Grid,
    scale: f64,
    coding: Coding,
    style: StyleRule,
    palette: Palette,
    error: &'static str,
) -> LevelField {
    LevelField {
        id,
        name,
        units,
        family,
        source,
        source_text,
        grid,
        scale,
        coding,
        style,
        palette,
        error,
        barbs: None,
        hidden: false,
        demo: false,
        only_if_nonzero: false,
        land_only: false,
    }
}

const LIN05: Coding = Coding::Linear { step: 0.05 };
const PER: StyleRule = StyleRule::PerLevel { symmetric: false, log: false };
const SYM: StyleRule = StyleRule::PerLevel { symmetric: true, log: false };
const LOG: StyleRule = StyleRule::PerLevel { symmetric: false, log: true };
const WATER: Coding = Coding::Log10 { step: 1e-3, floor: 1e-6 };
/// Number concentrations in millions per kg (the legend reads 200, not 200000000); clear under 1 per kg.
const NUMBER: Coding = Coding::Log10 { step: 1e-3, floor: 1e-6 };

/// The level table. Order is the picker's order.
pub static LEVEL_FIELDS: &[LevelField] = &[
    // Temperature and potential temperature take the renderer's one-way cold-to-warm palette (purple, blue, green,
    // yellow, red): its NWS surface palette, stretched over each level's range, cycled hues (teal at 207 K and again
    // at 223 K on level 64) and a climb through the levels flashed red, yellow, white and purple.
    LevelField { demo: true, ..row("temperature", "Temperature", "K", "Temperature", Source::Temperature,
        "derived from potential temperature and pressure", Grid::Full, 1.0, LIN05, PER, Palette::Sequential, "±0.025 K") },
    row("theta", "Potential temperature", "K", "Temperature", Source::Direct("theta"), "the model's potential temperature",
        Grid::Full, 1.0, LIN05, PER, Palette::Sequential, "±0.025 K"),
    LevelField { demo: true, barbs: Some("wind"), ..row("wind_speed", "Wind speed", "kt", "Wind", Source::WindSpeed,
        "derived from the model's cell-centre winds", Grid::Full, KT_PER_MS, LIN05, StyleRule::Fixed(FixedStyle::WindSpeed),
        Palette::Winds, "±0.025 kt") },
    LevelField { hidden: true, ..row("wind", "Wind", "kt", "Wind", Source::Wind, "the model's cell-centre winds",
        Grid::Full, KT_PER_MS, Coding::Wind, StyleRule::None, Palette::Winds, "1 kt near calm, a few % aloft") },
    row("u", "Zonal wind", "m/s", "Wind", Source::Direct("u_zonal"), "the model's cell-centre zonal wind", Grid::Full, 1.0,
        LIN05, SYM, Palette::Diverging, "±0.025 m/s"),
    row("v", "Meridional wind", "m/s", "Wind", Source::Direct("v_meridional"), "the model's cell-centre meridional wind",
        Grid::Full, 1.0, LIN05, SYM, Palette::Diverging, "±0.025 m/s"),
    row("w", "Vertical velocity", "m/s", "Wind", Source::Direct("w"), "the model's vertical velocity, on the level interfaces",
        Grid::Interface, 1.0, Coding::Linear { step: 0.001 }, SYM, Palette::Diverging, "±0.0005 m/s"),
    LevelField { demo: true, ..row("rh", "Relative humidity over water", "%", "Moisture", Source::Rh,
        "derived from water vapour, pressure and temperature (over water)", Grid::Full, 1.0, Coding::Linear { step: 0.1 },
        StyleRule::Fixed(FixedStyle::Rh), Palette::Rh, "±0.05 %") },
    row("qv", "Water vapour", "g/kg", "Moisture", Source::Direct("qv"), "the model's water vapour mixing ratio", Grid::Full,
        1000.0, Coding::Log10 { step: 2e-4, floor: 1e-9 }, LOG, Palette::Rh, "±0.023 %"),
    row("pressure", "Pressure", "hPa", "Air", Source::Direct("pressure"), "the model's pressure", Grid::Full, 0.01,
        Coding::Log10 { step: 5e-5, floor: 1e-3 }, LOG, Palette::Sequential, "±0.006 %"),
    row("rho", "Air density", "kg/m³", "Air", Source::Direct("rho"), "the model's dry air density", Grid::Full, 1.0,
        Coding::Log10 { step: 5e-5, floor: 1e-9 }, LOG, Palette::Sequential, "±0.006 %"),
    row("qc", "Cloud water", "g/kg", "Water", Source::Direct("qc"), "the model's cloud water mixing ratio", Grid::Full,
        1000.0, WATER, StyleRule::Fixed(FixedStyle::WaterLadder), Palette::Hydrometeor, "±0.12 %"),
    row("qi", "Cloud ice", "g/kg", "Water", Source::Direct("qi"), "the model's cloud ice mixing ratio", Grid::Full, 1000.0,
        WATER, StyleRule::Fixed(FixedStyle::WaterLadder), Palette::Hydrometeor, "±0.12 %"),
    row("qs", "Snow", "g/kg", "Water", Source::Direct("qs"), "the model's snow mixing ratio", Grid::Full, 1000.0, WATER,
        StyleRule::Fixed(FixedStyle::WaterLadder), Palette::Hydrometeor, "±0.12 %"),
    row("qr", "Rain", "g/kg", "Water", Source::Direct("qr"), "the model's rain mixing ratio", Grid::Full, 1000.0, WATER,
        StyleRule::Fixed(FixedStyle::WaterLadder), Palette::Hydrometeor, "±0.12 %"),
    row("qg", "Graupel", "g/kg", "Water", Source::Direct("qg"), "the model's graupel mixing ratio", Grid::Full, 1000.0,
        WATER, StyleRule::Fixed(FixedStyle::WaterLadder), Palette::Hydrometeor, "±0.12 %"),
    row("reflectivity", "Reflectivity", "dBZ", "Water", Source::Direct("refl10cm"),
        "the model's own 10 cm reflectivity", Grid::Full, 1.0, Coding::Linear { step: 0.1 },
        StyleRule::Fixed(FixedStyle::Reflectivity), Palette::Reflectivity, "±0.05 dBZ"),
    row("nc", "Cloud droplet number", "million per kg", "Particles", Source::Direct("nc"), "the model's cloud droplet number",
        Grid::Full, 1e-6, NUMBER, LOG, Palette::Blues, "±0.12 %"),
    row("ni", "Ice number", "million per kg", "Particles", Source::Direct("ni"), "the model's ice number", Grid::Full, 1e-6, NUMBER,
        LOG, Palette::Blues, "±0.12 %"),
    row("nr", "Rain number", "million per kg", "Particles", Source::Direct("nr"), "the model's rain number", Grid::Full, 1e-6, NUMBER,
        LOG, Palette::Blues, "±0.12 %"),
    row("ng", "Graupel number", "million per kg", "Particles", Source::Direct("ng"), "the model's graupel number", Grid::Full, 1e-6,
        NUMBER, LOG, Palette::Blues, "±0.12 %"),
    row("nwfa", "Water-friendly aerosol", "million per kg", "Particles", Source::Direct("nwfa"),
        "the model's water-friendly aerosol number", Grid::Full, 1e-6, NUMBER, LOG, Palette::Sequential, "±0.12 %"),
    row("nifa", "Ice-friendly aerosol", "million per kg", "Particles", Source::Direct("nifa"),
        "the model's ice-friendly aerosol number", Grid::Full, 1e-6, NUMBER, LOG, Palette::Sequential, "±0.12 %"),
    row("volg", "Graupel volume", "cm³/kg", "Particles", Source::Direct("volg"), "the model's graupel volume", Grid::Full,
        1e6, Coding::Log10 { step: 1e-3, floor: 1e-6 }, LOG, Palette::Hydrometeor, "±0.12 %"),
    row("tke", "Turbulent kinetic energy", "m²/s²", "Air", Source::Direct("tke_edmf"),
        "the EDMF scheme's turbulent kinetic energy", Grid::Full, 1.0, Coding::Log10 { step: 1e-3, floor: 1e-6 },
        StyleRule::Fixed(FixedStyle::Tke), Palette::Sequential, "±0.12 %"),
    LevelField { land_only: true, ..row("soil_temperature", "Soil temperature", "K", "Soil", Source::Direct("tslb"),
        "the land model's soil temperature, over land", Grid::Soil, 1.0, LIN05, StyleRule::Fixed(FixedStyle::SoilTemperature),
        Palette::Temperature, "±0.025 K") },
    LevelField { land_only: true, ..row("soil_moisture", "Soil moisture", "m³/m³", "Soil", Source::Direct("smois"),
        "the land model's soil moisture, over land", Grid::Soil, 1.0, Coding::Linear { step: 1e-4 },
        StyleRule::Fixed(FixedStyle::SoilMoisture), Palette::Hydrometeor, "±0.00005 m³/m³") },
    LevelField { only_if_nonzero: true, ..row("gwd_u_tendency", "Gravity-wave drag, zonal tendency", "m/s²", "Tendencies",
        Source::Direct("dtaux3d"), "the model's gravity-wave drag zonal wind tendency", Grid::Full, 1.0,
        Coding::Linear { step: 1e-7 }, SYM, Palette::Diverging, "±5e-8 m/s²") },
    LevelField { only_if_nonzero: true, ..row("gwd_v_tendency", "Gravity-wave drag, meridional tendency", "m/s²",
        "Tendencies", Source::Direct("dtauy3d"), "the model's gravity-wave drag meridional wind tendency", Grid::Full, 1.0,
        Coding::Linear { step: 1e-7 }, SYM, Palette::Diverging, "±5e-8 m/s²") },
    LevelField { only_if_nonzero: true, ..row("pbl_u_tendency", "Boundary-layer zonal tendency", "m/s²", "Tendencies",
        Source::Direct("rubldiff"), "the boundary layer's zonal wind tendency", Grid::Full, 1.0,
        Coding::Linear { step: 1e-7 }, SYM, Palette::Diverging, "±5e-8 m/s²") },
    LevelField { only_if_nonzero: true, ..row("pbl_v_tendency", "Boundary-layer meridional tendency", "m/s²", "Tendencies",
        Source::Direct("rvbldiff"), "the boundary layer's meridional wind tendency", Grid::Full, 1.0,
        Coding::Linear { step: 1e-7 }, SYM, Palette::Diverging, "±5e-8 m/s²") },
];

/// A row of the table by id.
pub fn field(id: &str) -> Option<&'static LevelField> {
    LEVEL_FIELDS.iter().find(|f| f.id == id)
}

/// The named set `all`, or a comma list of ids (an unknown id is refused by name).
pub fn select_fields(spec: &str) -> Result<Vec<&'static LevelField>, KeepError> {
    let spec = spec.trim();
    if spec.is_empty() || spec == "all" {
        return Ok(LEVEL_FIELDS.iter().collect());
    }
    if spec == "demo" {
        let mut out: Vec<&'static LevelField> = LEVEL_FIELDS.iter().filter(|f| f.demo).collect();
        // A fill with barbs brings its wind plane.
        out.extend(LEVEL_FIELDS.iter().filter(|f| f.hidden));
        return Ok(out);
    }
    let mut out: Vec<&'static LevelField> = Vec::new();
    for id in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let f = field(id).ok_or_else(|| {
            KeepError::Refusal(format!(
                "no level field {id:?}; the table has {}",
                LEVEL_FIELDS.iter().map(|f| f.id).collect::<Vec<_>>().join(", ")
            ))
        })?;
        if !out.iter().any(|g| g.id == f.id) {
            out.push(f);
        }
        if let Some(barbs) = f.barbs {
            let w = field(barbs).expect("a barb row names a row of the table");
            if !out.iter().any(|g| g.id == w.id) {
                out.push(w);
            }
        }
    }
    // Table order, whatever order they were asked in.
    out.sort_by_key(|f| LEVEL_FIELDS.iter().position(|g| g.id == f.id));
    Ok(out)
}

// ------------------------------------------------------------------------------------------------- the codes

/// The coding header of one plane: the formula a page decodes with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlaneCoding {
    Linear { lo: f64, step: f64 },
    Log10 { lo: f64, step: f64, floor: f64 },
    Wind,
}

impl PlaneCoding {
    pub fn to_json(&self) -> Value {
        match *self {
            PlaneCoding::Linear { lo, step } => json!({"type": "linear", "lo": lo, "step": step}),
            PlaneCoding::Log10 { lo, step, floor } => json!({"type": "log10", "lo": lo, "step": step, "floor": floor}),
            PlaneCoding::Wind => json!({"type": "wind", "curve": "q(1+|q|/k)", "k": WIND_K}),
        }
    }

    pub fn from_json(v: &Value) -> Option<PlaneCoding> {
        match v.get("type")?.as_str()? {
            "linear" => Some(PlaneCoding::Linear { lo: v.get("lo")?.as_f64()?, step: v.get("step")?.as_f64()? }),
            "log10" => Some(PlaneCoding::Log10 {
                lo: v.get("lo")?.as_f64()?,
                step: v.get("step")?.as_f64()?,
                floor: v.get("floor")?.as_f64()?,
            }),
            "wind" => Some(PlaneCoding::Wind),
            _ => None,
        }
    }

    /// The value a fill code stands for: NaN for "no value", the floor's side (0) for "clear".
    pub fn decode(&self, code: u16) -> f64 {
        match (*self, code) {
            (_, 0) => f64::NAN,
            (PlaneCoding::Log10 { .. }, 1) => 0.0,
            (PlaneCoding::Linear { .. }, 1) => f64::NAN,
            (PlaneCoding::Linear { lo, step }, c) => lo + f64::from(c - 2) * step,
            (PlaneCoding::Log10 { lo, step, .. }, c) => 10f64.powf(lo + f64::from(c - 2) * step),
            (PlaneCoding::Wind, _) => f64::NAN,
        }
    }

    /// The largest error a value read back may carry: half the step (in log10 space for a log field).
    pub fn half_step(&self) -> f64 {
        match *self {
            PlaneCoding::Linear { step, .. } | PlaneCoding::Log10 { step, .. } => 0.5 * step,
            PlaneCoding::Wind => f64::NAN,
        }
    }
}

/// Knots a wind code offset stands for (`rw_wxtiles::coding::wind_of`).
pub fn wind_of(q: f64) -> f64 {
    q * (1.0 + q.abs() / WIND_K)
}

/// The wind code offset nearest a component in knots (`rw_wxtiles::coding::wind_step`, line for line).
pub fn wind_step(v: f64) -> i32 {
    let a = 0.5 * WIND_K * ((1.0 + 4.0 * v.abs() / WIND_K).sqrt() - 1.0);
    let (lo, hi) = (a.floor(), a.floor() + 1.0);
    let q = if (wind_of(hi) - v.abs()).abs() < (v.abs() - wind_of(lo)).abs() { hi } else { lo };
    (q.min(127.0) as i32) * if v < 0.0 { -1 } else { 1 }
}

/// `Coder::encode_wind` (u high byte, v low byte, 128 calm, 0 no value).
pub fn encode_wind(u: f32, v: f32) -> u16 {
    if !u.is_finite() || !v.is_finite() {
        return 0;
    }
    let q = |x: f32| (wind_step(f64::from(x)) + 128) as u16;
    (q(u) << 8) | q(v)
}

/// What a plane's values were: in the shown units, from the values before coding (min, max exact; the
/// percentiles from the codes, so to the plane's step).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlaneStats {
    pub min: f64,
    pub max: f64,
    pub p005: f64,
    pub p05: f64,
    pub p50: f64,
    pub p95: f64,
    pub p995: f64,
    pub nan: u64,
    pub clear: u64,
    pub valued: u64,
    /// Every valued cell holds exactly zero.
    pub zero: bool,
}

impl PlaneStats {
    pub fn to_json(&self) -> Value {
        let f = |x: f64| if x.is_finite() { json!(x) } else { Value::Null };
        json!({"min": f(self.min), "max": f(self.max), "p005": f(self.p005), "p05": f(self.p05), "p50": f(self.p50),
               "p95": f(self.p95), "p995": f(self.p995), "nan": self.nan, "clear": self.clear,
               "valued": self.valued, "zero": self.zero})
    }
}

/// A plane's values (shown units) to codes, by the row's coding.
pub fn quantise(values: &[f64], coding: Coding) -> (Vec<u16>, PlaneCoding, PlaneStats) {
    let mut stats = PlaneStats { min: f64::INFINITY, max: f64::NEG_INFINITY, zero: true, ..Default::default() };
    let (coded, floor) = match coding {
        Coding::Linear { .. } => (false, f64::NEG_INFINITY),
        Coding::Log10 { floor, .. } => (true, floor),
        Coding::Wind => panic!("the wind plane is coded by encode_wind"),
    };
    // The range of what will be coded: linear values, or log10 of the values over the floor.
    let (mut lo_v, mut hi_v) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in values {
        if !v.is_finite() {
            stats.nan += 1;
            continue;
        }
        if coded && v <= floor {
            stats.clear += 1;
            continue;
        }
        stats.valued += 1;
        stats.min = stats.min.min(v);
        stats.max = stats.max.max(v);
        if v != 0.0 {
            stats.zero = false;
        }
        let x = if coded { v.log10() } else { v };
        lo_v = lo_v.min(x);
        hi_v = hi_v.max(x);
    }
    let base_step = match coding {
        Coding::Linear { step } | Coding::Log10 { step, .. } => step,
        Coding::Wind => unreachable!(),
    };
    let (lo, step) = if stats.valued == 0 {
        (0.0, base_step)
    } else {
        let lo = (lo_v / base_step).floor() * base_step;
        let lo = if lo > lo_v { lo_v } else { lo };
        let span = hi_v - lo;
        let step = if span / base_step > VALUE_CODES { span / VALUE_CODES } else { base_step };
        (lo, step)
    };
    let plane = if coded { PlaneCoding::Log10 { lo, step, floor } } else { PlaneCoding::Linear { lo, step } };
    let mut hist = vec![0u32; 65536];
    let codes: Vec<u16> = values
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                return 0u16;
            }
            if coded && v <= floor {
                return 1u16;
            }
            let x = if coded { v.log10() } else { v };
            let c = (2.0 + ((x - lo) / step).round()).clamp(2.0, 65535.0) as u16;
            hist[c as usize] += 1;
            c
        })
        .collect();
    if stats.valued == 0 {
        stats.min = f64::NAN;
        stats.max = f64::NAN;
        stats.zero = false;
    }
    let pick = |q: f64| -> f64 {
        if stats.valued == 0 {
            return f64::NAN;
        }
        let want = ((q * stats.valued as f64).ceil() as u64).max(1);
        let mut seen = 0u64;
        for (c, &n) in hist.iter().enumerate().skip(2) {
            seen += u64::from(n);
            if seen >= want {
                return plane.decode(c as u16);
            }
        }
        plane.decode(65535)
    };
    stats.p005 = pick(0.005);
    stats.p05 = pick(0.05);
    stats.p50 = pick(0.5);
    stats.p95 = pick(0.95);
    stats.p995 = pick(0.995);
    (codes, plane, stats)
}

/// How a plane's codes are differenced (`rw_wxtiles::codec::Delta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delta {
    Word,
    Bytes,
}

/// The codes to the deflated `2N` bytes (high bytes, then low bytes) of a WCP1 plane.
pub fn encode_codes(codes: &[u16], delta: Delta, level: u32) -> Vec<u8> {
    let n = codes.len();
    let mut planes = vec![0u8; 2 * n];
    let (hi, lo) = planes.split_at_mut(n);
    match delta {
        Delta::Word => {
            let mut prev = 0u16;
            for (i, &c) in codes.iter().enumerate() {
                let d = c.wrapping_sub(prev) as i16;
                prev = c;
                let z = ((d << 1) ^ (d >> 15)) as u16;
                hi[i] = (z >> 8) as u8;
                lo[i] = z as u8;
            }
        }
        Delta::Bytes => {
            let (mut ph, mut pl) = (0u8, 0u8);
            for (i, &c) in codes.iter().enumerate() {
                let (h, l) = ((c >> 8) as u8, c as u8);
                hi[i] = h.wrapping_sub(ph);
                lo[i] = l.wrapping_sub(pl);
                ph = h;
                pl = l;
            }
        }
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::with_capacity(n / 2), flate2::Compression::new(level));
    z.write_all(&planes).expect("deflate into memory");
    z.finish().expect("deflate into memory")
}

/// The deflated bytes of a plane back to its `n` codes.
pub fn decode_codes(blob: &[u8], n: usize, delta: Delta) -> Result<Vec<u16>, KeepError> {
    let mut planes = Vec::with_capacity(2 * n);
    flate2::read::ZlibDecoder::new(blob)
        .read_to_end(&mut planes)
        .map_err(|e| KeepError::Refusal(format!("inflate a plane: {e}")))?;
    if planes.len() != 2 * n {
        return Err(KeepError::Refusal(format!("a plane inflated to {} bytes, not {}", planes.len(), 2 * n)));
    }
    let (hi, lo) = planes.split_at(n);
    let mut out = vec![0u16; n];
    match delta {
        Delta::Word => {
            let mut prev = 0u16;
            for i in 0..n {
                let z = (u16::from(hi[i]) << 8) | u16::from(lo[i]);
                let d = ((z >> 1) as i16) ^ -((z & 1) as i16);
                prev = prev.wrapping_add(d as u16);
                out[i] = prev;
            }
        }
        Delta::Bytes => {
            let (mut ph, mut pl) = (0u8, 0u8);
            for i in 0..n {
                ph = ph.wrapping_add(hi[i]);
                pl = pl.wrapping_add(lo[i]);
                out[i] = (u16::from(ph) << 8) | u16::from(pl);
            }
        }
    }
    Ok(out)
}

/// A whole WCP1 file: magic, header length, header JSON, the deflated codes.
pub fn wcp_bytes(header: &Value, blob: &[u8]) -> Vec<u8> {
    let text = serde_json::to_vec(header).expect("a header is JSON");
    let mut out = Vec::with_capacity(8 + text.len() + blob.len());
    out.extend_from_slice(WCP_MAGIC);
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(&text);
    out.extend_from_slice(blob);
    out
}

/// A WCP1 file back to its header and codes.
pub fn read_wcp(bytes: &[u8]) -> Result<(Value, Vec<u16>), KeepError> {
    if bytes.len() < 8 || &bytes[..4] != WCP_MAGIC {
        return Err(KeepError::Refusal("not a WCP1 plane".to_string()));
    }
    let h = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if bytes.len() < 8 + h {
        return Err(KeepError::Refusal("a WCP1 plane cut short in its header".to_string()));
    }
    let header: Value = serde_json::from_slice(&bytes[8..8 + h])?;
    let n = header.get("cells").and_then(Value::as_u64).ok_or_else(|| KeepError::Refusal("WCP1 header has no cells".into()))?
        as usize;
    let delta = if header.pointer("/coding/type").and_then(Value::as_str) == Some("wind") { Delta::Bytes } else { Delta::Word };
    let codes = decode_codes(&bytes[8 + h..], n, delta)?;
    Ok((header, codes))
}

// ------------------------------------------------------------------------------------------------ the cell order

/// The mesh cell ids of `cells.wcc` in file order (tile by tile, as the file lists them), and the file's cell count.
pub fn wcc_ids(wcc: &[u8]) -> Result<Vec<u32>, KeepError> {
    if wcc.len() < 64 || &wcc[..4] != b"WCC1" {
        return Err(KeepError::Refusal("not a cells.wcc file (no WCC1)".to_string()));
    }
    let u32_at = |o: usize| u32::from_le_bytes(wcc[o..o + 4].try_into().unwrap());
    let n = u32_at(8) as usize;
    let tiles = u32_at(12) as usize;
    let rows = 64;
    let blocks = rows + tiles * 20;
    if wcc.len() < blocks + n * 10 {
        return Err(KeepError::Refusal(format!("cells.wcc is cut short: {} bytes for {n} cells", wcc.len())));
    }
    let mut ids = Vec::with_capacity(n);
    let mut at = blocks;
    for t in 0..tiles {
        let row = rows + t * 20;
        let start = u32_at(row + 8) as usize;
        let count = u32_at(row + 12) as usize;
        if start != ids.len() {
            return Err(KeepError::Refusal(format!("cells.wcc tile {t} starts at {start}, not {}", ids.len())));
        }
        at += count * 6;
        for i in 0..count {
            ids.push(u32_at(at + 4 * i));
        }
        at += count * 4;
    }
    if ids.len() != n {
        return Err(KeepError::Refusal(format!("cells.wcc lists {} cells in its tiles and {n} in its header", ids.len())));
    }
    Ok(ids)
}

/// For each position of the cell file, the history's cell index there. THE BREAKAGE THIS PREVENTS: a plane written
/// in the history's own order (or another mesh's) puts every value at another cell, and the page cannot tell.
pub fn cell_order(wcc: &[u8], history_ids: &[i64]) -> Result<Vec<u32>, KeepError> {
    let ids = wcc_ids(wcc)?;
    if ids.len() != history_ids.len() {
        return Err(KeepError::StaleMaps(format!(
            "cells.wcc has {} cells and the history {}",
            ids.len(),
            history_ids.len()
        )));
    }
    let max = history_ids.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mut at = vec![u32::MAX; max + 1];
    for (i, &id) in history_ids.iter().enumerate() {
        if id < 0 || id as usize > max {
            return Err(KeepError::Refusal(format!("history cell {i} has id {id}")));
        }
        at[id as usize] = i as u32;
    }
    ids.iter()
        .map(|&id| {
            at.get(id as usize).copied().filter(|&i| i != u32::MAX).ok_or_else(|| {
                KeepError::StaleMaps(format!("cells.wcc names cell id {id}, which the history does not hold"))
            })
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ the frame

/// One history frame's variables on the cells, read by their MPAS names, NaN kept (code 0).
pub struct Frame {
    file: netcrust::File,
    pub path: PathBuf,
    pub n_cells: usize,
    pub n_levels: usize,
    pub n_soil: usize,
}

impl Frame {
    pub fn open(path: &Path) -> Result<Frame, KeepError> {
        let file = netcrust::File::open(path).map_err(|e| KeepError::Refusal(format!("{}: {e}", path.display())))?;
        let dim = |name: &str| file.dimension(name).map(|d| d.len());
        let n_cells = dim("nCells").ok_or_else(|| KeepError::Refusal("history has no nCells".into()))?;
        // A mesh file may carry no levels (the contact sheet reads its corners through this too).
        let n_levels = dim("nVertLevels").unwrap_or(0);
        let n_soil = dim("nSoilLevels").unwrap_or(0);
        Ok(Frame { file, path: path.to_path_buf(), n_cells, n_levels, n_soil })
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.variable(name).is_some()
    }

    /// `(values, levels)`, each cell's column contiguous (`values[cell * levels + k]`), the first time record.
    pub fn read(&self, name: &str) -> Result<(Vec<f32>, usize), KeepError> {
        let variable = self
            .file
            .variable(name)
            .ok_or_else(|| KeepError::MissingField(format!("the history holds no {name}")))?;
        let shape = variable.shape();
        let has_time = variable.dimensions().first().map(|d| d.name() == "Time").unwrap_or(false);
        let trailing: usize = if has_time { shape[1..].iter().product() } else { shape.iter().product() };
        let values: Vec<f32> = match self.file.read_f32_stored(name).map_err(|e| KeepError::Refusal(format!("{name}: {e}")))? {
            Some(words) => words,
            None => self
                .file
                .read_array_f64(name)
                .map_err(|e| KeepError::Refusal(format!("{name}: {e}")))?
                .into_values()
                .into_iter()
                .map(|v| v as f32)
                .collect(),
        };
        if values.len() < trailing || trailing % self.n_cells != 0 {
            return Err(KeepError::Refusal(format!("{name}: {} values for shape {shape:?}", values.len())));
        }
        let levels = trailing / self.n_cells;
        let mut values = values;
        values.truncate(trailing);
        Ok((values, levels))
    }

    pub fn read_ids(&self) -> Result<Vec<i64>, KeepError> {
        if self.has("indexToCellID") {
            Ok(self
                .file
                .read_f64("indexToCellID")
                .map_err(|e| KeepError::Refusal(format!("indexToCellID: {e}")))?
                .into_iter()
                .map(|v| v as i64)
                .collect())
        } else {
            Ok((1..=self.n_cells as i64).collect())
        }
    }

    pub fn read_f64(&self, name: &str) -> Result<Vec<f64>, KeepError> {
        self.file.read_f64(name).map_err(|e| KeepError::Refusal(format!("{name}: {e}")))
    }

    /// The frame's own clock, its first `xtime` record, when it carries one.
    pub fn xtime(&self) -> Option<String> {
        if !self.has("xtime") {
            return None;
        }
        self.file.read_strings("xtime").ok().and_then(|v| v.into_iter().next())
    }
}

/// The frame variables a field set reads, each once.
pub fn inputs_for(fields: &[&LevelField]) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for f in fields {
        let names: Vec<&'static str> = match f.source {
            Source::Direct(n) => vec![n],
            s => s.inputs().to_vec(),
        };
        for n in names {
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out
}

/// The variables a field reads, held for its planes.
pub struct Inputs<'a> {
    pub vars: BTreeMap<&'static str, (&'a [f32], usize)>,
}

impl<'a> Inputs<'a> {
    fn get(&self, name: &str) -> (&'a [f32], usize) {
        *self.vars.get(name).unwrap_or_else(|| panic!("input {name} was read"))
    }
}

/// One plane's values (shown units), in `order` (the cell file's), on level index `k` (0-based) of the field's grid.
pub fn plane_values(field: &LevelField, inputs: &Inputs<'_>, order: &[u32], k: usize) -> Vec<f64> {
    let scale = field.scale;
    match field.source {
        Source::Direct(name) => {
            let (a, l) = inputs.get(name);
            if field.land_only {
                // The caller holds the mask (`LAND_MASK`, 1 land, 0 water, in the frame's cell order) for a land row.
                let (m, _) = inputs.get(LAND_MASK);
                return order
                    .iter()
                    .map(|&c| if m[c as usize] >= 0.5 { f64::from(a[c as usize * l + k]) * scale } else { f64::NAN })
                    .collect();
            }
            order.iter().map(|&c| f64::from(a[c as usize * l + k]) * scale).collect()
        }
        Source::Temperature => {
            let (th, l) = inputs.get("theta");
            let (p, _) = inputs.get("pressure");
            order
                .iter()
                .map(|&c| {
                    let i = c as usize * l + k;
                    temperature(f64::from(th[i]), f64::from(p[i])) * scale
                })
                .collect()
        }
        Source::WindSpeed => {
            let (u, l) = inputs.get("u_zonal");
            let (v, _) = inputs.get("v_meridional");
            order
                .iter()
                .map(|&c| {
                    let i = c as usize * l + k;
                    f64::from(u[i]).hypot(f64::from(v[i])) * scale
                })
                .collect()
        }
        Source::Rh => {
            let (th, l) = inputs.get("theta");
            let (p, _) = inputs.get("pressure");
            let (q, _) = inputs.get("qv");
            order
                .iter()
                .map(|&c| {
                    let i = c as usize * l + k;
                    let pp = f64::from(p[i]);
                    relative_humidity(temperature(f64::from(th[i]), pp), pp, f64::from(q[i])) * scale
                })
                .collect()
        }
        Source::Wind => panic!("the wind plane is made by wind_codes"),
    }
}

/// The name the land mask is held under in [`Inputs`] (1 land, 0 water, one value a cell in the frame's order).
pub const LAND_MASK: &str = "@landmask";

/// A run's land mask, 1 land and 0 water, one value a cell in `frame`'s cell order, and where it came from: the
/// frame's own `landmask` (1 land) or `xland` (1 land, 2 water), else the same from `extra` (the run's static or init
/// file), matched to the frame's cells by `indexToCellID`. None when neither holds one.
pub fn land_mask(frame: &Frame, extra: Option<&Frame>) -> Result<Option<(Vec<f32>, String)>, KeepError> {
    for (file, what) in [(Some(frame), "the history"), (extra, "the static file")] {
        let Some(file) = file else { continue };
        for name in ["landmask", "xland"] {
            if !file.has(name) {
                continue;
            }
            let raw = file.read_f64(name)?;
            if raw.len() < file.n_cells {
                continue;
            }
            // landmask: 1 land, 0 water; xland: 1 land, 2 water. Either way 1 is land.
            let own: Vec<f32> = raw[..file.n_cells].iter().map(|&v| if (v - 1.0).abs() < 0.5 { 1.0 } else { 0.0 }).collect();
            let mask = if std::ptr::eq(file, frame) {
                own
            } else {
                let (theirs, ours) = (file.read_ids()?, frame.read_ids()?);
                if theirs == ours {
                    own
                } else {
                    let mut at: BTreeMap<i64, f32> = BTreeMap::new();
                    for (id, v) in theirs.iter().zip(&own) {
                        at.insert(*id, *v);
                    }
                    ours.iter()
                        .map(|id| {
                            at.get(id).copied().ok_or_else(|| {
                                KeepError::StaleMaps(format!("{}: no cell id {id} of the history", file.path.display()))
                            })
                        })
                        .collect::<Result<Vec<f32>, KeepError>>()?
                }
            };
            let file_name = file.path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
            return Ok(Some((mask, format!("{name} of {what} ({file_name})"))));
        }
    }
    Ok(None)
}

/// The soil layers' thicknesses (metres, top down) and where they came from: `dzs` of the history or the static/init
/// file, else, for four layers, the Noah layers every MPAS init writes (`init::soil::NOAH_LAYER_THICKNESS`: MPAS
/// refuses any other count).
pub fn soil_thickness(frame: &Frame, extra: Option<&Frame>, n_soil: usize) -> Result<Option<(Vec<f64>, String)>, KeepError> {
    if n_soil == 0 {
        return Ok(None);
    }
    for (file, what) in [(Some(frame), "dzs of the history"), (extra, "dzs of the static file")] {
        let Some(file) = file.filter(|f| f.has("dzs")) else { continue };
        let (dz, l) = file.read("dzs")?;
        if l == n_soil && dz.len() >= l {
            return Ok(Some((dz[..l].iter().map(|&v| f64::from(v)).collect(), what.to_string())));
        }
    }
    if n_soil == crate::init::soil::NOAH_LAYER_THICKNESS.len() {
        return Ok(Some((
            crate::init::soil::NOAH_LAYER_THICKNESS.iter().map(|&v| (f64::from(v) * 1000.0).round() / 1000.0).collect(),
            "the four Noah layers every MPAS init writes (0.1, 0.3, 0.6 and 1.0 m)".to_string(),
        )));
    }
    Ok(None)
}

/// Whether a frame's own clock (`xtime`) agrees with the time its name gives: `Ok("xtime")` when it does, `Ok("the
/// file name")` when the frame carries none. THE BREAKAGE THIS PREVENTS: a frame copied under another hour's name
/// would be drawn as that hour, and nothing in the planes could show it.
pub fn valid_time_from(by_name_iso: &str, xtime: Option<&str>) -> Result<&'static str, String> {
    let Some(x) = xtime.map(str::trim).filter(|s| !s.is_empty()) else { return Ok("the file name") };
    let own = crate::history::Timestamp::parse(x).map_err(|e| format!("its xtime {x:?} does not parse: {e}"))?;
    if own.iso() != by_name_iso {
        return Err(format!("its name says it is valid at {by_name_iso}, its own xtime says {}", own.iso()));
    }
    Ok("xtime")
}

/// The packed wind plane's codes, in `order`, on level index `k`.
pub fn wind_codes(field: &LevelField, inputs: &Inputs<'_>, order: &[u32], k: usize) -> Vec<u16> {
    let (u, l) = inputs.get("u_zonal");
    let (v, _) = inputs.get("v_meridional");
    order
        .iter()
        .map(|&c| {
            let i = c as usize * l + k;
            encode_wind((f64::from(u[i]) * field.scale) as f32, (f64::from(v[i]) * field.scale) as f32)
        })
        .collect()
}

pub fn temperature(theta: f64, pressure_pa: f64) -> f64 {
    theta * (pressure_pa / 1.0e5).powf(KAPPA)
}

pub fn relative_humidity(t_k: f64, pressure_pa: f64, qv: f64) -> f64 {
    let tc = t_k - 273.15;
    let es = 6.112 * ((17.67 * tc) / (tc + 243.5)).exp();
    let q = qv.max(0.0);
    let e = pressure_pa / 100.0 * q / (0.622 + q);
    (100.0 * e / es).max(0.0)
}

/// One plane, coded and framed: the file's bytes and its stats.
pub fn make_plane(
    field: &LevelField,
    inputs: &Inputs<'_>,
    order: &[u32],
    k: usize,
    hour: u32,
    deflate: u32,
) -> (Vec<u8>, Option<PlaneStats>) {
    let n = order.len();
    let level = k + 1;
    let (codes, coding, stats, delta) = match field.coding {
        Coding::Wind => (wind_codes(field, inputs, order, k), PlaneCoding::Wind, None, Delta::Bytes),
        c => {
            let values = plane_values(field, inputs, order, k);
            let (codes, coding, stats) = quantise(&values, c);
            (codes, coding, Some(stats), Delta::Word)
        }
    };
    let mut header = json!({
        "field": field.id, "grid": field.grid.name(), "level": level, "hour": hour, "cells": n, "order": "cells.wcc",
        "units": field.units, "coding": coding.to_json(),
    });
    if let Some(s) = &stats {
        let f = |x: f64| if x.is_finite() { json!(x) } else { Value::Null };
        for (k, v) in [("min", s.min), ("max", s.max), ("p005", s.p005), ("p995", s.p995)] {
            header[k] = f(v);
        }
        header["nan"] = json!(s.nan);
        header["clear"] = json!(s.clear);
    }
    let blob = encode_codes(&codes, delta, deflate);
    (wcp_bytes(&header, &blob), stats)
}

/// `<LLL>/<HHH>.wcp` of a plane, under `levels/<field>/`.
pub fn plane_path(root: &Path, field: &str, level: usize, hour: u32) -> PathBuf {
    root.join("levels").join(field).join(format!("{level:03}")).join(format!("{hour:03}.wcp"))
}

/// Levels on `grid` of a frame.
pub fn grid_count(grid: Grid, frame: &Frame) -> usize {
    match grid {
        Grid::Full => frame.n_levels,
        Grid::Interface => frame.n_levels + 1,
        Grid::Soil => frame.n_soil,
    }
}

// ------------------------------------------------------------------------------------------------ level heights

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    let m = v.len() / 2;
    let (_, x, _) = v.select_nth_unstable_by(m, |a, b| a.partial_cmp(b).unwrap());
    *x
}

fn percentile(mut v: Vec<f64>, q: f64) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    let m = ((q * (v.len() - 1) as f64).round() as usize).min(v.len() - 1);
    let (_, x, _) = v.select_nth_unstable_by(m, |a, b| a.partial_cmp(b).unwrap());
    *x
}

/// Each level's pressure over all cells (hPa): median, 5th and 95th percentiles.
pub fn level_pressures(pressure: &[f32], levels: usize) -> Vec<(f64, f64, f64)> {
    use rayon::prelude::*;
    let n = pressure.len() / levels;
    (0..levels)
        .into_par_iter()
        .map(|k| {
            let v: Vec<f64> = (0..n).map(|c| f64::from(pressure[c * levels + k]) / 100.0).collect();
            (median(v.clone()), percentile(v.clone(), 0.05), percentile(v, 0.95))
        })
        .collect()
}

/// Each surface's height: (median over sea cells, median above the ground over land cells, median above sea level
/// over land cells).
pub type Heights = Vec<(f64, f64, f64)>;

/// Heights from the run's zgrid (`(cells, levels + 1)`, m) and terrain: the full levels at the mean of the two
/// interfaces, the interfaces as they are. Sea cells are those under 1 m of terrain.
pub fn heights_from_zgrid(zgrid: &[f32], ter: &[f64], interfaces: usize) -> (Heights, Heights) {
    use rayon::prelude::*;
    let n = ter.len();
    let one = |at: &(dyn Fn(usize) -> f64 + Sync)| -> (f64, f64, f64) {
        let sea: Vec<f64> = (0..n).filter(|&c| ter[c] < 1.0).map(at).collect();
        let land: Vec<f64> = (0..n).filter(|&c| ter[c] >= 1.0).map(|c| at(c) - ter[c]).collect();
        let asl: Vec<f64> = (0..n).filter(|&c| ter[c] >= 1.0).map(at).collect();
        (median(sea), median(land), median(asl))
    };
    let full: Heights = (0..interfaces - 1)
        .into_par_iter()
        .map(|k| {
            one(&|c: usize| 0.5 * (f64::from(zgrid[c * interfaces + k]) + f64::from(zgrid[c * interfaces + k + 1])))
        })
        .collect();
    let half: Heights = (0..interfaces).into_par_iter().map(|k| one(&|c: usize| f64::from(zgrid[c * interfaces + k]))).collect();
    (full, half)
}

/// Heights worked out hydrostatically from the frame, when no zgrid is at hand:
/// `z1 = ter + (psfc - p1) / (g rho_m1)`, `z(k+1) = z(k) + (p(k) - p(k+1)) / (g mean(rho_m))`, `rho_m = rho (1 + qv)`;
/// interfaces `zi(1) = ter`, `zi(k+1) = 2 z(k) - zi(k)`.
pub fn heights_hydrostatic(
    psfc: &[f32],
    ter: &[f64],
    pressure: &[f32],
    rho: &[f32],
    qv: &[f32],
    levels: usize,
) -> (Heights, Heights) {
    use rayon::prelude::*;
    const G: f64 = 9.80616;
    let n = ter.len();
    let columns: Vec<(Vec<f64>, Vec<f64>)> = (0..n)
        .into_par_iter()
        .map(|c| {
            let rm = |k: usize| f64::from(rho[c * levels + k]) * (1.0 + f64::from(qv[c * levels + k]));
            let p = |k: usize| f64::from(pressure[c * levels + k]);
            let mut z = vec![0.0; levels];
            z[0] = ter[c] + (f64::from(psfc[c]) - p(0)) / (G * rm(0));
            for k in 1..levels {
                z[k] = z[k - 1] + (p(k - 1) - p(k)) / (G * 0.5 * (rm(k - 1) + rm(k)));
            }
            let mut zi = vec![0.0; levels + 1];
            zi[0] = ter[c];
            for k in 0..levels {
                zi[k + 1] = 2.0 * z[k] - zi[k];
            }
            (z, zi)
        })
        .collect();
    let one = |k: usize, half: bool| -> (f64, f64, f64) {
        let at = |c: usize| if half { columns[c].1[k] } else { columns[c].0[k] };
        let sea: Vec<f64> = (0..n).filter(|&c| ter[c] < 1.0).map(at).collect();
        let land: Vec<f64> = (0..n).filter(|&c| ter[c] >= 1.0).map(|c| at(c) - ter[c]).collect();
        let asl: Vec<f64> = (0..n).filter(|&c| ter[c] >= 1.0).map(at).collect();
        (median(sea), median(land), median(asl))
    };
    let full = (0..levels).into_par_iter().map(|k| one(k, false)).collect();
    let half = (0..=levels).into_par_iter().map(|k| one(k, true)).collect();
    (full, half)
}

// ------------------------------------------------------------------------------------------------ claims

/// Whether process `pid` is alive on this host: `/proc/<pid>` on Linux, the process table on Windows. THE BREAKAGE
/// (3.0.8): Windows has no `/proc`, so every claim read as dead and a second worker took over a live worker's hour.
pub fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        windows_pid_alive(pid)
    }
    #[cfg(not(windows))]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
}

/// Windows: the process table. `OpenProcess` with the least access, then `GetExitCodeProcess` still reporting
/// `STILL_ACTIVE`; a process this user may not open (access denied) exists, so it is alive. A process that exited
/// with code 259 reads as alive: such a claim waits, it is never taken from a live worker.
#[cfg(windows)]
fn windows_pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: plain Win32 calls on a handle this function opens and closes; `code` outlives the call writing it.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut code: u32 = 0;
        let read = GetExitCodeProcess(handle, &mut code);
        CloseHandle(handle);
        read != 0 && code == STILL_ACTIVE as u32
    }
}

/// Claim hour `hour` for this process: `levels/.lanes/levels-HHH.claim`, made exclusively, holding the pid. A claim
/// whose process has died is taken over. THE BREAKAGE THIS PREVENTS: two workers drawing one hour into one lane, and
/// one moving in planes the other is still writing.
pub fn claim_hour(root: &Path, hour: u32) -> Result<Option<PathBuf>, KeepError> {
    let lanes = root.join("levels").join(".lanes");
    std::fs::create_dir_all(&lanes)?;
    let claim = lanes.join(format!("levels-{hour:03}.claim"));
    for _ in 0..2 {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&claim) {
            Ok(mut f) => {
                writeln!(f, "{}", std::process::id())?;
                return Ok(Some(claim));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let holder = std::fs::read_to_string(&claim).ok().and_then(|s| s.trim().parse::<u32>().ok());
                match holder {
                    Some(pid) if pid_alive(pid) => return Ok(None),
                    _ => {
                        // A dead worker's claim (or one cut short before its pid was written): taken over.
                        let _ = std::fs::remove_file(&claim);
                    }
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A worker that exited: this test binary run with `--list`, waited for.
    fn exited_pid() -> u32 {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id();
        child.wait().unwrap();
        pid
    }

    #[test]
    fn a_live_workers_claim_is_kept_and_a_dead_workers_is_taken_over() {
        // Windows before 3.0.8 had no rule but /proc, so this process's own live claim was taken over.
        let root = std::env::temp_dir().join(format!("rw-mpas-claims-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        assert!(pid_alive(std::process::id()));
        let claim = claim_hour(&root, 0).unwrap().expect("a free hour is claimed");
        assert!(claim_hour(&root, 0).unwrap().is_none(), "a live worker's claim is kept");
        let dead = exited_pid();
        assert!(!pid_alive(dead));
        std::fs::write(&claim, format!("{dead}\n")).unwrap();
        assert!(claim_hour(&root, 0).unwrap().is_some(), "a dead worker's claim is taken over");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn wcp_round_trip_codes_zero_one_linear_log_and_wind() {
        let n = 5000;
        let mut values: Vec<f64> = (0..n).map(|i| 200.0 + (i as f64 * 0.731).sin() * 40.0).collect();
        values[3] = f64::NAN;
        let (codes, coding, stats) = quantise(&values, Coding::Linear { step: 0.05 });
        assert_eq!(codes[3], 0);
        assert_eq!(stats.nan, 1);
        let blob = encode_codes(&codes, Delta::Word, 6);
        let file = wcp_bytes(&json!({"cells": n, "coding": coding.to_json()}), &blob);
        let (header, back) = read_wcp(&file).unwrap();
        assert_eq!(back, codes);
        let coding2 = PlaneCoding::from_json(&header["coding"]).unwrap();
        assert_eq!(coding2, coding);
        for (i, &v) in values.iter().enumerate() {
            let d = coding2.decode(back[i]);
            if v.is_nan() {
                assert!(d.is_nan());
            } else {
                assert!((d - v).abs() <= 0.025 + 1e-9, "{v} -> {d}");
            }
        }
        // log10 with a clear floor
        let lv: Vec<f64> = (0..n).map(|i| if i % 7 == 0 { 0.0 } else { 10f64.powf(-5.0 + (i % 900) as f64 / 100.0) }).collect();
        let (codes, coding, stats) = quantise(&lv, Coding::Log10 { step: 1e-3, floor: 1e-6 });
        assert_eq!(stats.clear as usize, (0..n).filter(|i| i % 7 == 0).count());
        let file = wcp_bytes(&json!({"cells": n, "coding": coding.to_json()}), &encode_codes(&codes, Delta::Word, 6));
        let (_, back) = read_wcp(&file).unwrap();
        for (i, &v) in lv.iter().enumerate() {
            if v <= 1e-6 {
                assert_eq!(back[i], 1);
            } else {
                let d = coding.decode(back[i]);
                assert!((d.log10() - v.log10()).abs() <= 0.5e-3 + 1e-12, "{v} -> {d}");
            }
        }
        // wind: byte deltas round trip
        let w: Vec<u16> = (0..n).map(|i| encode_wind((i % 300) as f32 - 150.0, ((i * 7) % 200) as f32 - 100.0)).collect();
        let file = wcp_bytes(&json!({"cells": n, "coding": PlaneCoding::Wind.to_json()}), &encode_codes(&w, Delta::Bytes, 6));
        assert_eq!(read_wcp(&file).unwrap().1, w);
        assert_eq!(encode_wind(f32::NAN, 0.0), 0);
        assert_eq!(encode_wind(0.0, 0.0), (128 << 8) | 128);
    }

    #[test]
    fn a_wide_plane_takes_a_coarser_step_and_says_so() {
        let values: Vec<f64> = (0..1000).map(|i| i as f64 * 10.0).collect();
        let (codes, coding, _) = quantise(&values, Coding::Linear { step: 0.05 });
        let PlaneCoding::Linear { step, .. } = coding else { panic!() };
        assert!(step > 0.05);
        assert!(codes.iter().all(|&c| c >= 2));
        assert_eq!(*codes.iter().max().unwrap(), 65535);
        for (i, &v) in values.iter().enumerate() {
            assert!((coding.decode(codes[i]) - v).abs() <= 0.5 * step + 1e-9);
        }
    }

    #[test]
    fn derivations_match_an_independent_formula_at_known_points() {
        // 300 K potential temperature at 500 hPa: T = 300 * 0.5^(2/7) = 246.10 K.
        assert!((temperature(300.0, 50_000.0) - 246.1006).abs() < 1e-3);
        assert!((temperature(287.0, 100_000.0) - 287.0).abs() < 1e-12);
        // Saturated air: e = es, so RH = 100. At 20 C, es = 23.37 hPa (Bolton); qv = 0.622 e / (p - e).
        let es = 6.112 * ((17.67 * 20.0) / (20.0 + 243.5f64)).exp();
        let qv = 0.622 * es / (1000.0 - es);
        assert!((relative_humidity(293.15, 100_000.0, qv) - 100.0).abs() < 1e-9);
        assert!((relative_humidity(293.15, 100_000.0, qv * 0.5) - 100.0 * (0.5 * qv / (0.622 + 0.5 * qv)) / (qv / (0.622 + qv))).abs() < 1e-9);
        assert_eq!(relative_humidity(250.0, 50_000.0, -1e-6), 0.0);
    }

    #[test]
    fn the_table_has_no_heavy_row_and_every_row_is_whole() {
        for f in LEVEL_FIELDS {
            let id = f.id.to_ascii_lowercase();
            assert!(!id.contains("ecape") && !id.contains("heavy"), "{}", f.id);
            assert!(!f.name.is_empty() && !f.units.is_empty() && f.name != f.id || f.hidden, "{}", f.id);
            if let Some(b) = f.barbs {
                assert!(field(b).is_some_and(|w| w.hidden && w.coding == Coding::Wind));
            }
        }
        let ids: Vec<&str> = LEVEL_FIELDS.iter().map(|f| f.id).collect();
        let mut d = ids.clone();
        d.sort();
        d.dedup();
        assert_eq!(d.len(), ids.len(), "ids are unique");
        // A barb field asked by name brings its wind plane.
        let s = select_fields("wind_speed").unwrap();
        assert!(s.iter().any(|f| f.id == "wind"));
        assert!(select_fields("nope").is_err());
    }

    #[test]
    fn rh_says_it_is_over_water_and_soil_is_over_land_only() {
        // The legend title is the row's name: RH over water reads far drier than over ice where it is colder than
        // -40 C, so the title must say which it is.
        assert!(field("rh").unwrap().name.contains("over water"));
        for id in ["soil_temperature", "soil_moisture"] {
            assert!(field(id).unwrap().land_only, "{id}");
        }
        // A land row writes no value over water.
        let f = field("soil_temperature").unwrap();
        let tslb = [280.0f32, 281.0, 273.0, 274.0, 290.0, 291.0];
        let mask = [1.0f32, 0.0, 1.0];
        let mut vars = BTreeMap::new();
        vars.insert("tslb", (&tslb[..], 2usize));
        vars.insert(LAND_MASK, (&mask[..], 1usize));
        let v = plane_values(f, &Inputs { vars }, &[0, 1, 2], 1);
        assert_eq!(v[0], 281.0);
        assert!(v[1].is_nan());
        assert_eq!(v[2], 291.0);
    }

    #[test]
    fn a_frame_whose_clock_disagrees_with_its_name_is_refused() {
        assert_eq!(valid_time_from("2026-11-26T00:00:00", None), Ok("the file name"));
        assert_eq!(valid_time_from("2026-11-26T00:00:00", Some("2026-11-26_00:00:00   ")), Ok("xtime"));
        let e = valid_time_from("2026-11-26T00:00:00", Some("2026-11-26_01:00:00")).unwrap_err();
        assert!(e.contains("2026-11-26T01:00:00"), "{e}");
    }

    #[test]
    fn plane_order_is_the_cell_files() {
        // A cell file of two tiles listing ids 3, 1 | 2 (in that order); the history holds ids 1, 2, 3.
        let mut wcc = Vec::new();
        wcc.extend_from_slice(b"WCC1");
        wcc.extend_from_slice(&3u32.to_le_bytes());
        wcc.extend_from_slice(&3u32.to_le_bytes());
        wcc.extend_from_slice(&2u32.to_le_bytes());
        wcc.extend_from_slice(&[0u8; 48]);
        for (start, count) in [(0u32, 2u32), (2, 1)] {
            wcc.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);
            wcc.extend_from_slice(&start.to_le_bytes());
            wcc.extend_from_slice(&count.to_le_bytes());
            wcc.extend_from_slice(&1f32.to_le_bytes());
        }
        wcc.extend_from_slice(&[0u8; 12]);
        wcc.extend_from_slice(&3u32.to_le_bytes());
        wcc.extend_from_slice(&1u32.to_le_bytes());
        wcc.extend_from_slice(&[0u8; 6]);
        wcc.extend_from_slice(&2u32.to_le_bytes());
        let order = cell_order(&wcc, &[1, 2, 3]).unwrap();
        assert_eq!(order, vec![2, 0, 1]);
        // A history whose cells are listed in another order follows its ids, not its positions.
        assert_eq!(cell_order(&wcc, &[3, 2, 1]).unwrap(), vec![0, 2, 1]);
        assert!(cell_order(&wcc, &[1, 2]).is_err());
        // And a plane's values come out in that order.
        let f = field("theta").unwrap();
        let theta = [301.0f32, 302.0, 303.0];
        let mut vars = BTreeMap::new();
        vars.insert("theta", (&theta[..], 1usize));
        let v = plane_values(f, &Inputs { vars }, &order, 0);
        assert_eq!(v, vec![303.0, 301.0, 302.0]);
    }
}
