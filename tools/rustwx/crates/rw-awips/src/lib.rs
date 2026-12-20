//
// Copyright 2026 the WOOF authors.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not
// use this file except in compliance with the License.  You may obtain a copy
// of the License at https://www.apache.org/licenses/LICENSE-2.0.  Unless
// required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied.

//! Forecast output a forecast office can load beside live radar (EXPERIMENTAL,
//! opt-in: `gpuwm export-awips`).
//!
//! One history frame becomes one CF NetCDF file and one WMO GRIB2 file holding
//! reflectivity, differential reflectivity, specific differential phase,
//! co-polar correlation coefficient, hail size and precipitation type, on
//! heights above sea level, heights above ground, isotherms or the model's own
//! levels.  Every array operation is here; Python carries arguments only.
//!
//! * [`history`] reads one frame of a WRF-shaped history (a regional run's
//!   own, or a hex run's conversion to a Lambert or latitude-longitude grid).
//! * [`scatter`] evaluates the radar simulator's scattering at each model cell.
//! * [`levels`] interpolates the additive moments, never the ratios.
//! * [`hail`] and [`ptype`] diagnose hail size and precipitation type.
//! * [`grib`], [`netcdf`] and [`localization`] write the files.
//!
//! What it is not: a radar.  There is no beam, no attenuation, no noise and no
//! clutter; every value is the intrinsic one at horizontal incidence.

pub mod catalog;
pub mod export;
pub mod grib;
pub mod hail;
pub mod history;
pub mod levels;
pub mod localization;
pub mod netcdf;
pub mod p3shape;
pub mod ptype;
pub mod request;
pub mod scatter;

pub use rw_mlexport::error::{fail, refuse, ExportError, Result};

/// The contract line `rw_simradar --awips-abi` prints and the Python door
/// requires, so an older `rw_simradar` is refused by name.
pub const ABI: &str = "rw_simradar --awips-request REQUEST.json schema=awips-export.request/v1 \
manifest=awips-export.manifest/v1 formats=grib2,netcdf bands=S,C,X levels=msl,agl,isotherm,native";
pub const REQUEST_SCHEMA: &str = "awips-export.request/v1";
pub const MANIFEST_SCHEMA: &str = "awips-export.manifest/v1";
