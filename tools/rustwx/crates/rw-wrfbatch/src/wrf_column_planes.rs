//! Derived 2-D planes read straight off a wrfout's native columns, for
//! catalog rows no `getvar` diagnostic writes:
//!
//! * the height of a named isotherm (0, -10 and -20 C), the lowest
//!   crossing above the ground and NaN where the column never crosses;
//! * the supercooled liquid water path, whole column and in two layers,
//!   integrated with the model's own dry-air mass per level;
//! * the column maximum of each hydrometeor mixing ratio, so a
//!   condensate map is one row a user can name instead of a stored
//!   plane spelled `var:`;
//! * a simulated infrared brightness temperature: the cloud-top
//!   temperature of the WRF-Python / NCL `wrfcttcalc` routine, the
//!   temperature at the pressure where the cloud optical depth integrated
//!   down from the model top reaches one, and the lowest model level's
//!   temperature where it never does.
//!
//! Every plane goes to the store under a canonical selector, so the
//! catalog rows in `rustwx-models` resolve it the way they resolve every
//! other stored field, and the import's planned-field preview lists it.
//! The arithmetic is on plain slices so it can be pinned on a synthetic
//! column without a file.

use rustwx_core::{CanonicalField, FieldSelector, GridProjection, LatLonGrid};
use rayon::prelude::*;
use wrf_core::WrfFile;

use crate::wrf_process::{WrfHourFields, WrfProcessOptions, WrfProductGroup, push_canonical_values};

/// Gravity, the constant the model's own column-mass measure uses, and
/// the one `wrfcttcalc` divides its pressure thicknesses by.
const G: f64 = 9.81;
/// Kelvin at 0 C.
const T_FREEZE_K: f64 = 273.15;
/// Window (10.3 um) absorption, m2 per GRAM of condensate: cloud water, cloud ice, snow, graupel and rain.  Water is
/// `wrfcttcalc`'s and the GRIB2 file's; ice and snow were set against GOES-16 band 13 over the derecho of 15 July 2024
/// (four hours, 420 x 340 cells at 3 km), inside the range large crystals give (about 1.5 over ice density times
/// effective diameter).
const IR_LIQUID_M2_PER_G: f64 = 0.145;
const IR_ICE_M2_PER_G: f64 = 0.10;
const IR_SNOW_M2_PER_G: f64 = 0.05;
const IR_GRAUPEL_M2_PER_G: f64 = 0.02;
const IR_RAIN_M2_PER_G: f64 = 0.01;
/// The water vapour continuum at 968 cm-1 (Roberts, Selby and Biberman, Appl. Opt. 15 (1976) 2085): m2 kg-1 per
/// atmosphere of vapour pressure at 296 K, and its exponential temperature constant, K.
const IR_CONTINUUM_M2_PER_KG_ATM: f64 = 0.697;
const IR_CONTINUUM_K: f64 = 1800.0;
/// Radiation constants for one wavelength: hc / (k lambda), K, at 10.33 um.
const IR_PLANCK_K: f64 = 1.438_776_9e-2 / 10.33e-6;
/// Land and water emit about this share of a black body's radiance in the window.
const IR_SURFACE_EMISSIVITY: f64 = 0.98;
/// A geostationary satellite's distance from the earth's centre, earth radii, and the least cosine of its viewing
/// angle this map uses, so a polar domain still draws.
const IR_SATELLITE_RADII: f64 = 6.6107;
const IR_LEAST_VIEW_COSINE: f64 = 0.35;

/// One catalog row this module writes: the store name a product resolves,
/// the filter key `--only` and `--skip` match beside it, and the row's
/// canonical selector and units.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColumnPlane {
    pub filter_key: &'static str,
    pub store_name: &'static str,
    pub units: &'static str,
    pub kind: ColumnPlaneKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnPlaneKind {
    IsothermHeight { celsius: i16 },
    SupercooledWaterPath { bottom_m: Option<u16>, top_m: Option<u16> },
    ColumnMaximum { variable: &'static str, field: CanonicalField },
    SimulatedInfrared,
    VapourIntegral { field: CanonicalField },
    VaporTransport { component: usize },
    IceWaterPath,
}

impl ColumnPlane {
    pub(crate) fn selector(&self) -> FieldSelector {
        match self.kind {
            ColumnPlaneKind::VapourIntegral { field } => FieldSelector::entire_atmosphere(field),
            ColumnPlaneKind::VaporTransport { component } => FieldSelector::entire_atmosphere(
                [CanonicalField::IntegratedVaporTransport, CanonicalField::IntegratedVaporTransportU,
                 CanonicalField::IntegratedVaporTransportV][component]),
            ColumnPlaneKind::IsothermHeight { celsius } => {
                FieldSelector::isotherm_celsius(CanonicalField::GeopotentialHeight, celsius)
            }
            ColumnPlaneKind::SupercooledWaterPath {
                bottom_m: Some(bottom_m),
                top_m: Some(top_m),
            } => FieldSelector::height_layer_agl(
                CanonicalField::SupercooledLiquidWaterPath,
                bottom_m,
                top_m,
            ),
            ColumnPlaneKind::SupercooledWaterPath { .. } => {
                FieldSelector::entire_atmosphere(CanonicalField::SupercooledLiquidWaterPath)
            }
            ColumnPlaneKind::ColumnMaximum { field, .. } => FieldSelector::column_maximum(field),
            ColumnPlaneKind::IceWaterPath => FieldSelector::entire_atmosphere(CanonicalField::IceWaterPath),
            ColumnPlaneKind::SimulatedInfrared => FieldSelector::nominal_top(
                CanonicalField::SimulatedInfraredBrightnessTemperature,
            ),
        }
    }
}

/// The rows, in the order they are written.  A table, so a new layer or a
/// new hydrometeor is a row here and a recipe row in `rustwx-models`.
pub(crate) const COLUMN_PLANE_CATALOG: &[ColumnPlane] = &[
    ColumnPlane { filter_key: "ivt", store_name: "integrated_vapor_transport", units: "kg m-1 s-1",
        kind: ColumnPlaneKind::VaporTransport { component: 0 } },
    ColumnPlane { filter_key: "ivt", store_name: "integrated_vapor_transport_u", units: "kg m-1 s-1",
        kind: ColumnPlaneKind::VaporTransport { component: 1 } },
    ColumnPlane { filter_key: "ivt", store_name: "integrated_vapor_transport_v", units: "kg m-1 s-1",
        kind: ColumnPlaneKind::VaporTransport { component: 2 } },

    // The native radiation fraction, not a diagnosed total-cloud plane.
    ColumnPlane {
        filter_key: "cldfra_max",
        store_name: "cloud_fraction_column_maximum",
        units: "%",
        kind: ColumnPlaneKind::ColumnMaximum {
            variable: "CLDFRA",
            field: CanonicalField::TotalCloudCover,
        },
    },
    ColumnPlane { filter_key: "ice_water_path", store_name: "ice_water_path", units: "g m-2", kind: ColumnPlaneKind::IceWaterPath },
    ColumnPlane {
        filter_key: "isotherm",
        store_name: "isotherm_height_0c",
        units: "m",
        kind: ColumnPlaneKind::IsothermHeight { celsius: 0 },
    },
    ColumnPlane {
        filter_key: "isotherm",
        store_name: "isotherm_height_minus10c",
        units: "m",
        kind: ColumnPlaneKind::IsothermHeight { celsius: -10 },
    },
    ColumnPlane {
        filter_key: "isotherm",
        store_name: "isotherm_height_minus20c",
        units: "m",
        kind: ColumnPlaneKind::IsothermHeight { celsius: -20 },
    },
    ColumnPlane {
        filter_key: "supercooled",
        store_name: "supercooled_water_path",
        units: "g m-2",
        kind: ColumnPlaneKind::SupercooledWaterPath {
            bottom_m: None,
            top_m: None,
        },
    },
    ColumnPlane {
        filter_key: "supercooled",
        store_name: "supercooled_water_path_0_3km",
        units: "g m-2",
        kind: ColumnPlaneKind::SupercooledWaterPath {
            bottom_m: Some(0),
            top_m: Some(3000),
        },
    },
    ColumnPlane {
        filter_key: "supercooled",
        store_name: "supercooled_water_path_3_6km",
        units: "g m-2",
        kind: ColumnPlaneKind::SupercooledWaterPath {
            bottom_m: Some(3000),
            top_m: Some(6000),
        },
    },
    ColumnPlane {
        filter_key: "QCLOUD",
        store_name: "cloud_water_column_max",
        units: "kg kg-1",
        kind: ColumnPlaneKind::ColumnMaximum {
            variable: "QCLOUD",
            field: CanonicalField::CloudWaterMixingRatio,
        },
    },
    ColumnPlane {
        filter_key: "QRAIN",
        store_name: "rain_water_column_max",
        units: "kg kg-1",
        kind: ColumnPlaneKind::ColumnMaximum {
            variable: "QRAIN",
            field: CanonicalField::RainWaterMixingRatio,
        },
    },
    ColumnPlane {
        filter_key: "QICE",
        store_name: "cloud_ice_column_max",
        units: "kg kg-1",
        kind: ColumnPlaneKind::ColumnMaximum {
            variable: "QICE",
            field: CanonicalField::CloudIceMixingRatio,
        },
    },
    ColumnPlane {
        filter_key: "QSNOW",
        store_name: "snow_column_max",
        units: "kg kg-1",
        kind: ColumnPlaneKind::ColumnMaximum {
            variable: "QSNOW",
            field: CanonicalField::SnowMixingRatio,
        },
    },
    ColumnPlane {
        filter_key: "QGRAUP",
        store_name: "graupel_column_max",
        units: "kg kg-1",
        kind: ColumnPlaneKind::ColumnMaximum {
            variable: "QGRAUP",
            field: CanonicalField::GraupelMixingRatio,
        },
    },
    ColumnPlane {
        filter_key: "simulated_ir",
        store_name: "simulated_ir_brightness_temperature",
        units: "K",
        kind: ColumnPlaneKind::SimulatedInfrared,
    },
    ColumnPlane { filter_key: "ivt", store_name: "ivt_1000_300", units: "kg m-1 s-1", kind: ColumnPlaneKind::VapourIntegral { field: CanonicalField::IvtMagnitude } },
    ColumnPlane { filter_key: "ivt", store_name: "ivt_eastward_1000_300", units: "kg m-1 s-1", kind: ColumnPlaneKind::VapourIntegral { field: CanonicalField::IvtEastward } },
    ColumnPlane { filter_key: "ivt", store_name: "ivt_northward_1000_300", units: "kg m-1 s-1", kind: ColumnPlaneKind::VapourIntegral { field: CanonicalField::IvtNorthward } },
    ColumnPlane { filter_key: "ivt", store_name: "integrated_water_vapour", units: "kg m-2", kind: ColumnPlaneKind::VapourIntegral { field: CanonicalField::IntegratedWaterVapour } },
    ColumnPlane { filter_key: "ivt", store_name: "ivt_eastward_full_column", units: "kg m-1 s-1", kind: ColumnPlaneKind::VapourIntegral { field: CanonicalField::FullColumnIvtEastward } },
    ColumnPlane { filter_key: "ivt", store_name: "ivt_northward_full_column", units: "kg m-1 s-1", kind: ColumnPlaneKind::VapourIntegral { field: CanonicalField::FullColumnIvtNorthward } },
    ColumnPlane { filter_key: "ivt", store_name: "ivt_full_column", units: "kg m-1 s-1", kind: ColumnPlaneKind::VapourIntegral { field: CanonicalField::FullColumnIvtMagnitude } },
];

/// The store names the current selection would write, for the planned
/// field preview.  Static: a hydrometeor the file does not carry is
/// skipped at process time with a note, like every other planned field.
pub(crate) fn planned_store_fields(options: &WrfProcessOptions) -> Vec<String> {
    COLUMN_PLANE_CATALOG
        .iter()
        .filter(|plane| {
            options.should_process(
                plane.filter_key,
                Some(plane.store_name),
                WrfProductGroup::Diagnostic,
            )
        })
        .map(|plane| plane.store_name.to_string())
        .collect()
}

/// The same rows as [`planned_store_fields`], as the canonical selectors
/// they are written under: the vocabulary a product recipe asks in.
pub(crate) fn planned_store_selectors(options: &WrfProcessOptions) -> Vec<FieldSelector> {
    COLUMN_PLANE_CATALOG
        .iter()
        .filter(|plane| {
            options.should_process(
                plane.filter_key,
                Some(plane.store_name),
                WrfProductGroup::Diagnostic,
            )
        })
        .map(ColumnPlane::selector)
        .collect()
}

/// A column's native fields for one frame, read once and shared by every
/// plane that needs them.
struct Columns {
    nz: usize,
    cells: usize,
    /// Temperature, K, `[nz, cells]`.
    temperature_k: Vec<f64>,
    /// Height above mean sea level, m, `[nz, cells]`.
    height_msl_m: Vec<f64>,
    /// Terrain height, m, `[cells]`.
    terrain_m: Vec<f64>,
}

impl Columns {
    fn read(file: &WrfFile, timeidx: usize) -> Result<Self, String> {
        let nz = file.nz;
        let cells = file.ny * file.nx;
        let temperature_k = file
            .temperature(timeidx)
            .map_err(|err| format!("read temperature: {err}"))?;
        let height_msl_m = file
            .height_msl(timeidx)
            .map_err(|err| format!("read height: {err}"))?;
        let terrain_m = file
            .terrain(timeidx)
            .map_err(|err| format!("read terrain: {err}"))?;
        if temperature_k.len() != nz * cells
            || height_msl_m.len() != nz * cells
            || terrain_m.len() != cells
        {
            return Err(format!(
                "column fields are not {nz}x{cells}: temperature {}, height {}, terrain {}",
                temperature_k.len(),
                height_msl_m.len(),
                terrain_m.len()
            ));
        }
        Ok(Self {
            nz,
            cells,
            temperature_k: temperature_k.to_vec(),
            height_msl_m: height_msl_m.to_vec(),
            terrain_m: terrain_m.to_vec(),
        })
    }

    /// Height above ground, m, `[nz, cells]`.
    fn height_agl_m(&self) -> Vec<f64> {
        self.height_msl_m
            .iter()
            .enumerate()
            .map(|(index, height)| height - self.terrain_m[index % self.cells])
            .collect()
    }
}

/// The dry-air mass per unit area of every model layer, kg m-2,
/// `[nz, cells]`: `(C1H[k] * MU + C2H[k]) * (-DNW[k]) / g`, the model's own
/// eta-coordinate column mass, exact in the discretisation, with MU the
/// total dry column mass (MU + MUB).  A file without the hybrid
/// coefficients is on the terrain-following coordinate, where C1H is one
/// and C2H is zero.  A file without `DNW` but with the full eta levels
/// `ZNW` (this tree's own history stream writes the levels and not the
/// thicknesses) takes each thickness as the difference of the two full
/// levels its layer sits between; a file with neither has no layer mass,
/// and the note names the two variables either of which would give it one.
fn layer_dry_mass(file: &WrfFile, timeidx: usize, nz: usize, cells: usize) -> Result<Vec<f64>, String> {
    let read = |name: &str| {
        file.read_var(name, timeidx)
            .map_err(|err| format!("read {name}: {err}"))
    };
    let mu = read("MU")?;
    let mub = read("MUB")?;
    let dnw = if file.has_var("DNW") {
        read("DNW")?
    } else if file.has_var("ZNW") {
        eta_layer_thickness(&read("ZNW")?)
    } else {
        return Err(String::from(
            "neither DNW nor ZNW is in the file, so no layer has a dry-air mass; write the eta levels (ZNW) or the layer thicknesses (DNW) into the history stream",
        ));
    };
    if mu.len() != cells || mub.len() != cells || dnw.len() != nz {
        return Err(format!(
            "column mass fields are not {nz} levels over {cells} cells: MU {}, MUB {}, DNW {}",
            mu.len(),
            mub.len(),
            dnw.len()
        ));
    }
    let (c1h, c2h) = if file.has_var("C1H") && file.has_var("C2H") {
        let c1h = read("C1H")?;
        let c2h = read("C2H")?;
        if c1h.len() != nz || c2h.len() != nz {
            return Err(format!(
                "hybrid coefficients are not {nz} levels: C1H {}, C2H {}",
                c1h.len(),
                c2h.len()
            ));
        }
        (c1h, c2h)
    } else {
        (vec![1.0; nz], vec![0.0; nz])
    };
    Ok(layer_dry_mass_from(&mu, &mub, &dnw, &c1h, &c2h, nz, cells))
}

/// WRF's `DNW` from its full eta levels `ZNW`: `ZNW[k+1] - ZNW[k]`, one
/// value per mass layer, negative because eta falls with height.
pub(crate) fn eta_layer_thickness(znw: &[f64]) -> Vec<f64> {
    znw.windows(2).map(|pair| pair[1] - pair[0]).collect()
}

/// See [`layer_dry_mass`]; the arithmetic on slices.
pub(crate) fn layer_dry_mass_from(
    mu: &[f64],
    mub: &[f64],
    dnw: &[f64],
    c1h: &[f64],
    c2h: &[f64],
    nz: usize,
    cells: usize,
) -> Vec<f64> {
    let mut mass = vec![0.0; nz * cells];
    for k in 0..nz {
        for cell in 0..cells {
            let column = mu[cell] + mub[cell];
            mass[k * cells + cell] = (c1h[k] * column + c2h[k]) * (-dnw[k]) / G;
        }
    }
    mass
}

/// The height of the isotherm `isotherm_k` in every column: the LOWEST
/// crossing above the ground, in either direction, interpolated linearly
/// in height between the two levels that bracket it, in the units of
/// `height` (MSL or AGL, the caller's choice).  A column whose
/// temperature never reaches the isotherm is NaN, which is what a map
/// paints as nothing rather than as a height of zero.  A level exactly on
/// the isotherm is the crossing.
pub(crate) fn isotherm_height(
    temperature_k: &[f64],
    height: &[f64],
    nz: usize,
    cells: usize,
    isotherm_k: f64,
) -> Vec<f32> {
    let mut out = vec![f32::NAN; cells];
    if nz == 0 {
        return out;
    }
    out.par_iter_mut().enumerate().for_each(|(cell, slot)| {
        let excess = |k: usize| temperature_k[k * cells + cell] - isotherm_k;
        if excess(0) == 0.0 {
            *slot = height[cell] as f32;
            return;
        }
        for k in 0..nz.saturating_sub(1) {
            let below = excess(k);
            let above = excess(k + 1);
            if !(below.is_finite() && above.is_finite()) {
                continue;
            }
            if above == 0.0 {
                *slot = height[(k + 1) * cells + cell] as f32;
                break;
            }
            if (below < 0.0) != (above < 0.0) {
                let fraction = below / (below - above);
                let z0 = height[k * cells + cell];
                let z1 = height[(k + 1) * cells + cell];
                *slot = (z0 + fraction * (z1 - z0)) as f32;
                break;
            }
        }
    });
    out
}

/// The largest value in each column, NaN where no level is finite.
pub(crate) fn column_maximum(field: &[f64], nz: usize, cells: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; cells];
    out.par_iter_mut().enumerate().for_each(|(cell, slot)| {
        let mut best = f64::NEG_INFINITY;
        for k in 0..nz {
            let value = field[k * cells + cell];
            if value.is_finite() && value > best {
                best = value;
            }
        }
        if best.is_finite() {
            *slot = best as f32;
        }
    });
    out
}

/// The path of `mixing_ratio` (kg kg-1) through every column, g m-2:
/// the sum over levels of the ratio times the layer's dry-air mass, taken
/// only on levels colder than 0 C and, when bounds are given, only on
/// levels whose height above ground lies in `[bottom_m, top_m)`.  A level
/// is counted whole or not at all: the layer bounds fall on the model's
/// own levels, which is the resolution the answer has.
pub(crate) fn supercooled_water_path(
    mixing_ratio: &[f64],
    temperature_k: &[f64],
    layer_mass: &[f64],
    height_agl_m: &[f64],
    nz: usize,
    cells: usize,
    bounds_m: Option<(f64, f64)>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; cells];
    out.par_iter_mut().enumerate().for_each(|(cell, slot)| {
        let mut path = 0.0f64;
        for k in 0..nz {
            let index = k * cells + cell;
            if !(temperature_k[index] < T_FREEZE_K) {
                continue;
            }
            if let Some((bottom, top)) = bounds_m {
                let z = height_agl_m[index];
                if !(z >= bottom && z < top) {
                    continue;
                }
            }
            let q = mixing_ratio[index];
            if q.is_finite() && q > 0.0 {
                path += q * layer_mass[index];
            }
        }
        *slot = (path * 1000.0) as f32;
    });
    out
}

/// What the infrared picture reads, `[nz, cells]` bottom to top, mixing ratios in kg kg-1.  An absent species is
/// `None` and counts as none.
pub(crate) struct InfraredInputs<'a> {
    pub nz: usize,
    pub cells: usize,
    pub pressure_pa: &'a [f64],
    pub temperature_k: &'a [f64],
    pub water_vapour: &'a [f64],
    pub cloud_water: &'a [f64],
    pub cloud_ice: Option<&'a [f64]>,
    pub snow: Option<&'a [f64]>,
    /// Graupel and hail, whichever the file carries.
    pub graupel: Vec<&'a [f64]>,
    pub rain: Option<&'a [f64]>,
    /// The boundary-layer scheme's own cloud: the water inside it, and the share of the cell it covers.
    pub subgrid: Option<(&'a [f64], &'a [f64])>,
    pub surface_pa: Option<&'a [f64]>,
    pub model_top_pa: f64,
    /// Ground or sea skin temperature, K; the lowest level's air where the file has none.
    pub skin_k: Option<&'a [f64]>,
    pub latitude_deg: &'a [f32],
}

/// Radiance and temperature in the window channel, in units of the leading Planck constant.
fn window_radiance(temperature_k: f64) -> f64 {
    1.0 / ((IR_PLANCK_K / temperature_k).exp() - 1.0)
}

fn window_temperature(radiance: f64) -> f64 {
    IR_PLANCK_K / (1.0 / radiance + 1.0).ln()
}

/// The infrared window brightness temperature a geostationary satellite on the domain's meridian would read, K.
///
/// Every layer absorbs by its cloud water, ice, snow, graupel, rain and vapour, lets the rest through and emits at its
/// own temperature; the ground emits below them all.  Thin cloud therefore cools the picture in part and thick cloud
/// hides what is under it.  The boundary-layer scheme's own cloud counts where the grid's is absent, as the radiation
/// scheme counts it (water above 269 K, ice below 254 K, a mix between), its layers overlapping as much as they can.
///
/// WHAT BREAKAGE THIS PREVENTS (20 Dec 2026): the map took the temperature where cloud water and ice reached one
/// optical depth, and the ground's anywhere else.  It left out snow, graupel and the boundary-layer cloud, so a solid
/// overcast drew as clear sky and an anvil drew at half its size.
pub(crate) fn simulated_infrared_brightness_temperature(inputs: &InfraredInputs<'_>) -> Vec<f32> {
    let (nz, cells) = (inputs.nz, inputs.cells);
    let mut out = vec![f32::NAN; cells];
    if nz < 2 {
        return out;
    }
    out.par_iter_mut().enumerate().for_each_init(
        || vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); nz],
        |layers, (cell, slot)| {
            let at = |field: &[f64], k: usize| field[k * cells + cell];
            let species = |field: Option<&[f64]>, k: usize| field.map_or(0.0, |f| at(f, k).max(0.0));
            let (sin, cos) = f64::from(inputs.latitude_deg[cell]).to_radians().sin_cos();
            let (along, across) = (IR_SATELLITE_RADII * cos - 1.0, IR_SATELLITE_RADII * sin);
            let slant = 1.0 / (along / along.hypot(across)).max(IR_LEAST_VIEW_COSINE);
            // Per layer: transmission outside the boundary-layer cloud, that cloud's depth and cover, emission.
            let mut cover = 0.0f64;
            for k in 0..nz {
                let (p, t) = (at(inputs.pressure_pa, k), at(inputs.temperature_k, k));
                let below = match (k, inputs.surface_pa) {
                    (0, Some(surface)) => surface[cell],
                    (0, None) => p + 0.5 * (p - at(inputs.pressure_pa, 1)),
                    _ => 0.5 * (p + at(inputs.pressure_pa, k - 1)),
                };
                let above = if k + 1 == nz { inputs.model_top_pa.min(p) } else { 0.5 * (p + at(inputs.pressure_pa, k + 1)) };
                let mass = (below - above).max(0.0) / G * slant;
                let vapour = at(inputs.water_vapour, k).max(0.0);
                let (water, ice) = (at(inputs.cloud_water, k).max(0.0), species(inputs.cloud_ice, k));
                let graupel: f64 = inputs.graupel.iter().map(|f| at(f, k).max(0.0)).sum();
                let condensate = IR_LIQUID_M2_PER_G * water
                    + IR_ICE_M2_PER_G * ice
                    + IR_SNOW_M2_PER_G * species(inputs.snow, k)
                    + IR_GRAUPEL_M2_PER_G * graupel
                    + IR_RAIN_M2_PER_G * species(inputs.rain, k);
                let vapour_atm = vapour * p / (0.622 + vapour) / 101_325.0;
                let continuum = IR_CONTINUUM_M2_PER_KG_ATM * vapour_atm * (IR_CONTINUUM_K * (1.0 / t - 1.0 / 296.0)).exp() * vapour;
                let mut part = (0.0, 0.0);
                if let Some((cloud, share)) = inputs.subgrid {
                    let (cloud, share) = (at(cloud, k).max(0.0), at(share, k).clamp(0.0, 1.0));
                    if water + ice < 1.0e-6 && cloud > 0.0 && share > 0.0 {
                        let liquid = ((t - 254.0) / 15.0).clamp(0.0, 1.0);
                        part = (1000.0 * cloud * mass * (IR_LIQUID_M2_PER_G * liquid + IR_ICE_M2_PER_G * (1.0 - liquid)), share);
                        cover = cover.max(share);
                    }
                }
                layers[k] = ((-(1000.0 * condensate + continuum) * mass).exp(), part.0, part.1, window_radiance(t));
            }
            let ground = window_radiance(inputs.skin_k.map_or(at(inputs.temperature_k, 0), |skin| skin[cell]));
            // The radiance leaving the top of a column whose cells hold the boundary-layer cloud, or do not.
            let leaving = |cloudy: bool| {
                let (mut up, mut through, mut down) = (0.0f64, 1.0f64, 0.0f64);
                for &(clear, depth, share, emission) in layers.iter().rev() {
                    let passes = if cloudy && share > 0.0 {
                        let within = share / cover;
                        clear * (1.0 - within + within * (-depth).exp())
                    } else {
                        clear
                    };
                    let emitted = (1.0 - passes) * emission;
                    up += through * emitted;
                    through *= passes;
                    down = down * passes + emitted;
                }
                up + through * (IR_SURFACE_EMISSIVITY * ground + (1.0 - IR_SURFACE_EMISSIVITY) * down)
            };
            let mut radiance = leaving(false);
            if cover > 0.0 {
                radiance = (1.0 - cover) * radiance + cover * leaving(true);
            }
            *slot = window_temperature(radiance) as f32;
        },
    );
    out
}

/// Write every selected column plane for one frame.  A plane whose inputs
/// the file does not carry (a scheme without graupel, a file without
/// QVAPOR) is a note, never a failed import.
pub(crate) fn push_column_planes(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    options: &WrfProcessOptions,
    progress: &mut dyn FnMut(String),
) {
    let selected: Vec<&ColumnPlane> = COLUMN_PLANE_CATALOG
        .iter()
        .filter(|plane| {
            options.should_process(
                plane.filter_key,
                Some(plane.store_name),
                WrfProductGroup::Diagnostic,
            )
        })
        .collect();
    if selected.is_empty() {
        return;
    }
    progress("Reading native columns for the isotherm, water path and hydrometeor planes".into());
    let columns = match Columns::read(file, timeidx) {
        Ok(columns) => columns,
        Err(err) => {
            fields.notes.push(format!("column planes skipped: {err}"));
            return;
        }
    };
    if columns.cells != grid.shape.len() {
        fields.notes.push(format!(
            "column planes skipped: {} cells in the file, {} in the grid",
            columns.cells,
            grid.shape.len()
        ));
        return;
    }
    let (nz, cells) = (columns.nz, columns.cells);
    let mut layer_mass: Option<Vec<f64>> = None;
    let mut height_agl: Option<Vec<f64>> = None;
    let mut hydrometeor: std::collections::BTreeMap<&'static str, Option<std::rc::Rc<Vec<f64>>>> =
        std::collections::BTreeMap::new();
    let mut read_volume = |name: &'static str| -> Option<std::rc::Rc<Vec<f64>>> {
        hydrometeor
            .entry(name)
            .or_insert_with(|| {
                if !file.has_var(name) {
                    return None;
                }
                match file.read_var(name, timeidx) {
                    Ok(values) if values.len() == nz * cells => Some(std::rc::Rc::new(values)),
                    _ => None,
                }
            })
            .clone()
    };
    let mut vapour: Option<Result<rustwx_calc::ivt::IvtFields, String>> = None;
    let mut ivt = None;
    for plane in selected {
        let values = match plane.kind {
            ColumnPlaneKind::VapourIntegral { field } => {
                let result = vapour.get_or_insert_with(|| read_vapour_integrals(file, timeidx));
                match result {
                    Ok(v) => match field {
                        CanonicalField::IvtMagnitude => v.magnitude.clone(),
                        CanonicalField::IvtEastward => v.eastward.clone(),
                        CanonicalField::IvtNorthward => v.northward.clone(),
                        CanonicalField::IntegratedWaterVapour => v.iwv.clone(),
                        CanonicalField::FullColumnIvtEastward => v.full_eastward.clone(),
                        CanonicalField::FullColumnIvtNorthward => v.full_northward.clone(),
                        CanonicalField::FullColumnIvtMagnitude => v.full_magnitude.clone(),
                        _ => unreachable!("vapour catalogue field"),
                    },
                    Err(err) => { fields.notes.push(format!("{} skipped: {err}", plane.store_name)); continue; }
                }
            },
            ColumnPlaneKind::VaporTransport { component } => {
                let result = ivt.get_or_insert_with(|| crate::ivt::read(file, timeidx));
                match result {
                    Ok(planes) => planes[component].clone(),
                    Err(error) => { fields.notes.push(format!("{} skipped: {error}", plane.store_name)); continue; }
                }
            }
            ColumnPlaneKind::IsothermHeight { celsius } => isotherm_height(
                &columns.temperature_k,
                &columns.height_msl_m,
                nz,
                cells,
                T_FREEZE_K + f64::from(celsius),
            ),
            ColumnPlaneKind::ColumnMaximum { variable, .. } => match read_volume(variable) {
                Some(field) => {
                    let mut maximum = column_maximum(&field, nz, cells);
                    // Radiation CLDFRA is stored as a fraction. The cloud
                    // map's existing color scale and canonical unit are percent.
                    if plane.units == "%" {
                        for value in &mut maximum { *value *= 100.0; }
                    }
                    maximum
                },
                None => {
                    fields
                        .notes
                        .push(format!("{} skipped: {variable} not in the file", plane.store_name));
                    continue;
                }
            },
            ColumnPlaneKind::SupercooledWaterPath { bottom_m, top_m } => {
                let Some(cloud_water) = read_volume("QCLOUD") else {
                    fields
                        .notes
                        .push(format!("{} skipped: QCLOUD not in the file", plane.store_name));
                    continue;
                };
                if layer_mass.is_none() {
                    match layer_dry_mass(file, timeidx, nz, cells) {
                        Ok(mass) => layer_mass = Some(mass),
                        Err(err) => {
                            fields.notes.push(format!("{} skipped: {err}", plane.store_name));
                            continue;
                        }
                    }
                }
                let height_agl = height_agl.get_or_insert_with(|| columns.height_agl_m());
                supercooled_water_path(
                    &cloud_water,
                    &columns.temperature_k,
                    layer_mass.as_deref().expect("set above"),
                    height_agl,
                    nz,
                    cells,
                    match (bottom_m, top_m) {
                        (Some(bottom), Some(top)) => Some((f64::from(bottom), f64::from(top))),
                        _ => None,
                    },
                )
            }
            ColumnPlaneKind::IceWaterPath => {
                let ice: Vec<_> = ["QICE", "QICE2", "QICE3", "QSNOW", "QGRAUP", "QHAIL"]
                    .iter().filter_map(|name| read_volume(name)).collect();
                if ice.is_empty() {
                    fields.notes.push(format!("{} skipped: no frozen-water mass fields", plane.store_name));
                    continue;
                }
                if layer_mass.is_none() {
                    match layer_dry_mass(file, timeidx, nz, cells) {
                        Ok(mass) => layer_mass = Some(mass),
                        Err(err) => { fields.notes.push(format!("{} skipped: {err}", plane.store_name)); continue; }
                    }
                }
                let slices: Vec<&[f64]> = ice.iter().map(|q| q.as_slice()).collect();
                ice_water_path(&slices, layer_mass.as_deref().expect("set above"), nz, cells)
            }
            ColumnPlaneKind::SimulatedInfrared => {
                let (Some(cloud_water), Some(water_vapour)) =
                    (read_volume("QCLOUD"), read_volume("QVAPOR"))
                else {
                    fields.notes.push(format!(
                        "{} skipped: QCLOUD and QVAPOR are both needed",
                        plane.store_name
                    ));
                    continue;
                };
                let pressure_pa = match file.full_pressure(timeidx) {
                    Ok(values) if values.len() == nz * cells => values,
                    _ => {
                        fields.notes.push(format!(
                            "{} skipped: the full pressure P + PB is not in the file",
                            plane.store_name
                        ));
                        continue;
                    }
                };
                let surface = |name: &'static str| {
                    file.has_var(name)
                        .then(|| file.read_var(name, timeidx).ok())
                        .flatten()
                        .filter(|values| values.len() == cells)
                };
                let (ice, snow, rain) = (read_volume("QICE"), read_volume("QSNOW"), read_volume("QRAIN"));
                let graupel: Vec<_> = ["QGRAUP", "QHAIL"].iter().filter_map(|name| read_volume(name)).collect();
                let (subgrid_cloud, subgrid_cover) = (read_volume("QC_BL"), read_volume("CLDFRA_BL"));
                let (surface_pa, skin_k) = (surface("PSFC"), surface("TSK"));
                let model_top_pa = if file.has_var("P_TOP") {
                    file.read_var("P_TOP", timeidx).ok().and_then(|v| v.first().copied())
                } else {
                    None
                };
                simulated_infrared_brightness_temperature(&InfraredInputs {
                    nz,
                    cells,
                    pressure_pa: &pressure_pa,
                    temperature_k: &columns.temperature_k,
                    water_vapour: &water_vapour,
                    cloud_water: &cloud_water,
                    cloud_ice: ice.as_ref().map(|q| q.as_slice()),
                    snow: snow.as_ref().map(|q| q.as_slice()),
                    graupel: graupel.iter().map(|q| q.as_slice()).collect(),
                    rain: rain.as_ref().map(|q| q.as_slice()),
                    subgrid: subgrid_cloud.as_ref().zip(subgrid_cover.as_ref()).map(|(q, c)| (q.as_slice(), c.as_slice())),
                    surface_pa: surface_pa.as_deref(),
                    model_top_pa: model_top_pa.unwrap_or(0.0),
                    skin_k: skin_k.as_deref(),
                    latitude_deg: &grid.lat_deg,
                })
            }
        };
        progress(format!("Computing {}", plane.store_name));
        push_canonical_values(
            fields,
            grid,
            projection.clone(),
            plane.store_name,
            plane.selector(),
            plane.units,
            values,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One column per test, levels bottom to top.
    fn column(values: &[f64]) -> Vec<f64> {
        values.to_vec()
    }

    #[test]
    fn the_isotherm_is_the_lowest_crossing_and_nan_where_the_column_never_crosses() {
        let height = column(&[100.0, 600.0, 1100.0, 1600.0, 2100.0]);
        // 5 C at the ground, cooling 4 K per level: 0 C between levels 1
        // and 2, a quarter of the way up.
        let warm = column(&[278.15, 274.15, 270.15, 266.15, 262.15]);
        let z0 = isotherm_height(&warm, &height, 5, 1, 273.15)[0];
        assert!((z0 - 725.0).abs() < 1e-3, "{z0}");
        // -10 C is crossed between levels 3 and 4.
        let z10 = isotherm_height(&warm, &height, 5, 1, 263.15)[0];
        assert!((z10 - 1975.0).abs() < 1e-3, "{z10}");
        // -20 C is never reached.
        assert!(isotherm_height(&warm, &height, 5, 1, 253.15)[0].is_nan());
        // An inversion: cold ground, warm aloft, then cold again.  The
        // lowest crossing is the one going warm, not the one going cold.
        let inverted = column(&[271.15, 275.15, 274.15, 270.15, 262.15]);
        let z = isotherm_height(&inverted, &height, 5, 1, 273.15)[0];
        assert!((z - 350.0).abs() < 1e-3, "{z}");
        // A level exactly on the isotherm is the crossing.
        let exact = column(&[280.15, 273.15, 260.15]);
        let z = isotherm_height(&exact, &column(&[0.0, 500.0, 1000.0]), 3, 1, 273.15)[0];
        assert!((z - 500.0).abs() < 1e-9, "{z}");
        // Two cells share the level loop: the second is the cold one.
        let two = vec![278.15, 262.15, 274.15, 261.15, 270.15, 260.15];
        let heights = vec![0.0, 0.0, 500.0, 500.0, 1000.0, 1000.0];
        let out = isotherm_height(&two, &heights, 3, 2, 273.15);
        assert!((out[0] - 625.0).abs() < 1e-3, "{}", out[0]);
        assert!(out[1].is_nan());
    }

    #[test]
    fn the_column_maximum_ignores_holes_and_is_nan_on_an_empty_column() {
        let field = vec![1.0, f64::NAN, 3.0, f64::NAN, 2.0, f64::NAN];
        let out = column_maximum(&field, 3, 2);
        assert_eq!(out[0], 3.0);
        assert!(out[1].is_nan());
    }

    #[test]
    fn the_supercooled_path_counts_only_cold_levels_inside_the_layer() {
        // Four levels, one cell: 1 kg m-2 of dry air per level, 1 g kg-1 of
        // cloud water on every level, the two upper levels below freezing.
        let q = column(&[1e-3, 1e-3, 1e-3, 1e-3]);
        let t = column(&[280.0, 275.0, 270.0, 265.0]);
        let mass = column(&[1.0, 1.0, 1.0, 1.0]);
        let z = column(&[500.0, 1500.0, 2500.0, 3500.0]);
        let whole = supercooled_water_path(&q, &t, &mass, &z, 4, 1, None)[0];
        assert!((whole - 2.0).abs() < 1e-6, "{whole} g m-2");
        let low = supercooled_water_path(&q, &t, &mass, &z, 4, 1, Some((0.0, 3000.0)))[0];
        assert!((low - 1.0).abs() < 1e-6, "{low} g m-2");
        let high = supercooled_water_path(&q, &t, &mass, &z, 4, 1, Some((3000.0, 6000.0)))[0];
        assert!((high - 1.0).abs() < 1e-6, "{high} g m-2");
        // A warm column has none, and a negative ratio is not water.
        let warm = column(&[290.0, 285.0, 280.0, 275.0]);
        assert_eq!(supercooled_water_path(&q, &warm, &mass, &z, 4, 1, None)[0], 0.0);
        let negative = column(&[-1e-3, 1e-3, -1e-3, 1e-3]);
        let out = supercooled_water_path(&negative, &t, &mass, &z, 4, 1, None)[0];
        assert!((out - 1.0).abs() < 1e-6, "{out}");
    }

    #[test]
    fn the_layer_mass_is_the_models_own_measure() {
        // Terrain-following coordinate: mass = mu * (-dnw) / g.
        let mass = layer_dry_mass_from(&[500.0], &[80_000.0], &[-0.02, -0.03], &[1.0, 1.0], &[0.0, 0.0], 2, 1);
        assert!((mass[0] - 80_500.0 * 0.02 / G).abs() < 1e-9);
        assert!((mass[1] - 80_500.0 * 0.03 / G).abs() < 1e-9);
        // Hybrid: the c2h term is mass the column does not scale.
        let hybrid = layer_dry_mass_from(&[500.0], &[80_000.0], &[-0.02], &[0.5], &[1000.0], 1, 1);
        assert!((hybrid[0] - (0.5 * 80_500.0 + 1000.0) * 0.02 / G).abs() < 1e-9);
    }

    #[test]
    fn the_layer_thickness_is_the_difference_of_the_full_levels() {
        assert_eq!(eta_layer_thickness(&[1.0, 0.75, 0.5, 0.0]), vec![-0.25, -0.25, -0.5]);
        assert!(eta_layer_thickness(&[1.0]).is_empty());
        // The mass it gives is the mass DNW gives.
        let from_levels = layer_dry_mass_from(
            &[500.0],
            &[80_000.0],
            &eta_layer_thickness(&[1.0, 0.98, 0.95]),
            &[1.0, 1.0],
            &[0.0, 0.0],
            2,
            1,
        );
        assert!((from_levels[0] - 80_500.0 * 0.02 / G).abs() < 1e-6);
        assert!((from_levels[1] - 80_500.0 * 0.03 / G).abs() < 1e-6);
    }

    /// A summer sounding, bottom to top: hPa, K and kg kg-1.
    const IR_PRESSURE_HPA: [f64; 12] =
        [1000.0, 975.0, 925.0, 850.0, 750.0, 650.0, 550.0, 450.0, 350.0, 275.0, 200.0, 150.0];
    const IR_TEMPERATURE_K: [f64; 12] =
        [293.0, 291.5, 288.0, 283.0, 276.0, 268.0, 259.0, 248.0, 234.0, 224.0, 217.0, 215.0];
    const IR_VAPOUR: [f64; 12] =
        [0.012, 0.011, 0.009, 0.007, 0.005, 0.003, 0.0015, 0.0006, 0.0002, 5.0e-5, 2.0e-5, 1.0e-5];

    /// The picture over that sounding at 42 N with 295 K ground, each species given as `(level, kg kg-1)`.
    #[derive(Default)]
    struct Sky {
        water: Vec<(usize, f64)>,
        ice: Vec<(usize, f64)>,
        snow: Vec<(usize, f64)>,
        subgrid: Vec<(usize, f64, f64)>,
    }

    fn picture(sky: &Sky) -> f64 {
        let nz = IR_PRESSURE_HPA.len();
        let fill = |rows: &[(usize, f64)]| {
            let mut out = vec![0.0; nz];
            rows.iter().for_each(|&(k, q)| out[k] = q);
            out
        };
        let pressure: Vec<f64> = IR_PRESSURE_HPA.iter().map(|p| p * 100.0).collect();
        let (water, ice, snow) = (fill(&sky.water), fill(&sky.ice), fill(&sky.snow));
        let cloud = fill(&sky.subgrid.iter().map(|&(k, q, _)| (k, q)).collect::<Vec<_>>());
        let share = fill(&sky.subgrid.iter().map(|&(k, _, c)| (k, c)).collect::<Vec<_>>());
        f64::from(
            simulated_infrared_brightness_temperature(&InfraredInputs {
                nz,
                cells: 1,
                pressure_pa: &pressure,
                temperature_k: &IR_TEMPERATURE_K,
                water_vapour: &IR_VAPOUR,
                cloud_water: &water,
                cloud_ice: Some(&ice),
                snow: Some(&snow),
                graupel: Vec::new(),
                rain: None,
                subgrid: Some((&cloud, &share)),
                surface_pa: Some(&[101_000.0]),
                model_top_pa: 5_000.0,
                skin_k: Some(&[295.0]),
                latitude_deg: &[42.0],
            })[0],
        )
    }

    /// Clear ground reads a little under its own temperature; a snow overcast reads its top, where the map drew the
    /// ground (finding 439: 99.8 % of a France case's thick high cloud); a thin veil reads between the two (225).
    #[test]
    fn the_satellite_picture_sees_snow_and_thin_cloud() {
        let clear = picture(&Sky::default());
        assert!((286.0..294.5).contains(&clear), "clear sky reads {clear} K");
        let overcast = picture(&Sky { snow: vec![(7, 3.0e-4), (8, 3.0e-4), (9, 2.0e-4)], ..Sky::default() });
        assert!(overcast < 240.0, "a snow overcast topping at 224 K reads {overcast} K");
        let veil = picture(&Sky { ice: vec![(9, 6.0e-6)], ..Sky::default() });
        assert!(veil < clear - 5.0 && veil > overcast + 15.0, "a thin veil reads {veil} K");
        let thicker = picture(&Sky { ice: vec![(9, 2.0e-5)], ..Sky::default() });
        assert!(thicker < veil - 5.0, "more ice is colder: {thicker} K under {veil} K");
        let low = picture(&Sky { water: vec![(3, 3.0e-4)], ..Sky::default() });
        assert!((low - 283.0).abs() < 2.0, "stratocumulus at 283 K reads {low} K");
    }

    /// The boundary-layer scheme's cloud covers the share of the cell it says, once, however many layers hold it.
    #[test]
    fn the_satellite_picture_sees_the_boundary_layer_cloud() {
        let clear = picture(&Sky::default());
        let full = picture(&Sky { subgrid: vec![(4, 3.0e-4, 1.0)], ..Sky::default() });
        assert!((full - 276.0).abs() < 2.0, "a full deck at 276 K reads {full} K");
        let half = picture(&Sky { subgrid: vec![(4, 3.0e-4, 0.5)], ..Sky::default() });
        assert!(half > full + 3.0 && half < clear - 3.0, "half a deck reads {half} K");
        let two = picture(&Sky { subgrid: vec![(3, 3.0e-4, 0.5), (4, 3.0e-4, 0.5)], ..Sky::default() });
        assert!((two - half).abs() < 1.0, "a second layer under the same half reads {two} K, not {half} K");
    }

    #[test]
    fn a_column_with_one_level_has_no_layer_and_is_nan() {
        let out = simulated_infrared_brightness_temperature(&InfraredInputs {
            nz: 1,
            cells: 1,
            pressure_pa: &[100_000.0],
            temperature_k: &[290.0],
            water_vapour: &[0.01],
            cloud_water: &[1.0e-3],
            cloud_ice: None,
            snow: None,
            graupel: Vec::new(),
            rain: None,
            subgrid: None,
            surface_pa: None,
            model_top_pa: 5_000.0,
            skin_k: None,
            latitude_deg: &[42.0],
        });
        assert!(out[0].is_nan(), "{}", out[0]);
    }

    #[test]
    fn every_catalog_row_has_a_selector_the_recipe_catalog_can_resolve() {
        for plane in COLUMN_PLANE_CATALOG {
            let selector = plane.selector();
            let slug = rustwx_models::built_in_plot_recipes()
                .iter()
                .find(|recipe| recipe.filled.selector == Some(selector))
                .map(|recipe| recipe.slug);
            assert!(
                slug.is_some(),
                "{} ({}) has no catalog row asking for it",
                plane.store_name,
                selector.key()
            );
        }
        let planned = planned_store_fields(&WrfProcessOptions::default());
        assert_eq!(planned.len(), COLUMN_PLANE_CATALOG.len());
        let skipped = planned_store_fields(&WrfProcessOptions {
            skip: vec!["supercooled".to_string()],
            ..WrfProcessOptions::default()
        });
        assert_eq!(planned.len() - skipped.len(), 3);
    }
}

#[cfg(test)]
mod radiation_fraction_tests {
    use super::*;

    #[test]
    fn native_radiation_fraction_keeps_fractional_and_binary_column_maxima() {
        let row = COLUMN_PLANE_CATALOG.iter().find(|p| p.filter_key == "cldfra_max").unwrap();
        assert_eq!(row.units, "%");
        assert!(rustwx_models::selector_supported_for_model(
            row.selector(), rustwx_core::ModelId::WrfGdex));
        assert!(matches!(row.kind, ColumnPlaneKind::ColumnMaximum { variable: "CLDFRA", .. }));
        // Two columns share a lower clear layer; only the native upper
        // fraction makes one partial and the other binary overcast.
        let cf = [0.0, 0.0, 0.125, 1.0, 0.75, 0.0];
        assert_eq!(column_maximum(&cf, 3, 2), vec![0.75, 1.0]);
    }
}

/// Shared by the production publisher and native observation verification.
pub(crate) fn read_vapour_integrals(file: &WrfFile, timeidx: usize) -> Result<rustwx_calc::ivt::IvtFields,String> {
    let pressure=file.full_pressure(timeidx).map_err(|e|e.to_string())?;
    let ratio=file.read_var("QVAPOR",timeidx).map_err(|e|e.to_string())?;
    let psfc=file.read_var("PSFC",timeidx).map_err(|e|e.to_string())?;
    let top=file.read_var("P_TOP",timeidx).map_err(|e|format!("P_TOP required to bound native vapour integrals: {e}"))?;
    let model_top_pa=*top.first().ok_or("P_TOP is empty")?;
    let wind=wrf_core::getvar(file,"uvmet",Some(timeidx),&wrf_core::ComputeOpts::default()).map_err(|e|e.to_string())?;
    let count=file.nz*file.ny*file.nx;
    let wind=crate::wrf_volumes::validate_earth_relative_uvmet(wind,file.nz,file.ny,file.nx,count)?;
    rustwx_calc::ivt::compute_ivt(rustwx_calc::ivt::IvtInputs{cells:file.ny*file.nx,levels:file.nz,
        pressure_pa:&pressure,mixing_ratio:&ratio,eastward_ms:&wind[..count],northward_ms:&wind[count..],
        surface_pressure_pa:&psfc,model_top_pa}).map_err(|e|e.to_string())
}

/// Frozen-water mass integrated with the native dry-air layer mass.
/// Categories are separate inputs, so volume and number never enter the sum.
fn ice_water_path(ice: &[&[f64]], mass: &[f64], nz: usize, cells: usize) -> Vec<f32> {
    assert_eq!(mass.len(), nz*cells);
    assert!(ice.iter().all(|q| q.len() == nz*cells));
    let mut out = vec![0.0; cells];
    for k in 0..nz {
        for (c, value) in out.iter_mut().enumerate() {
            let i = k*cells+c;
            let mut frozen = 0.0;
            for q in ice {
                if !q[i].is_finite() { frozen = f64::NAN; break; }
                frozen += q[i].max(0.0);
            }
            *value += frozen * mass[i] * 1000.0;
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}

#[cfg(test)]
mod ice_path_tests {
    use super::ice_water_path;
    #[test]
    fn every_ice_category_contributes_in_native_layer_units() {
        let one = [0.001,0.002,0.003,0.004];
        let two = [0.002,0.0,0.001,0.0];
        let three = [0.003,0.001,0.0,0.002];
        let mass = [10.0,20.0,30.0,40.0];
        assert_eq!(ice_water_path(&[&one,&two,&three],&mass,2,2),vec![180.0,300.0]);
        assert_eq!(ice_water_path(&[&one],&mass,2,2),vec![100.0,200.0]);
    }
    #[test]
    fn missing_or_invalid_ice_cannot_manufacture_path() {
        assert_eq!(ice_water_path(&[&[-0.001]],&[10.0],1,1),vec![0.0]);
        assert!(ice_water_path(&[&[f64::NAN]],&[10.0],1,1)[0].is_nan());
    }
}
