//! The export request (`awips-export.request/v1`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{catalog, refuse, Result, REQUEST_SCHEMA};

/// The 33 heights above sea level (m) of NSSL's merged radar volumes (MRMS
/// product table v12.2, "33 CAPPIs (500-19000m)"), so a model volume pages
/// level for level beside the observed one.
pub const MRMS_HEIGHTS_M: [f64; 33] = [
    500.0, 750.0, 1000.0, 1250.0, 1500.0, 1750.0, 2000.0, 2250.0, 2500.0, 2750.0, 3000.0, 3500.0, 4000.0, 4500.0,
    5000.0, 5500.0, 6000.0, 6500.0, 7000.0, 7500.0, 8000.0, 8500.0, 9000.0, 10000.0, 11000.0, 12000.0, 13000.0,
    14000.0, 15000.0, 16000.0, 17000.0, 18000.0, 19000.0,
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Levels {
    /// Heights above mean sea level, m.
    pub msl_m: Vec<f64>,
    /// Heights above ground, m.
    pub agl_m: Vec<f64>,
    /// Isotherms, degrees Celsius.
    pub isotherm_c: Vec<f64>,
    /// The model's own mass levels.
    pub native: bool,
}

impl Default for Levels {
    fn default() -> Self {
        Self { msl_m: MRMS_HEIGHTS_M.to_vec(), agl_m: vec![1000.0, 4000.0], isotherm_c: vec![0.0, -10.0, -20.0], native: false }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub inputs: Vec<PathBuf>,
    pub out: PathBuf,
    #[serde(default)]
    pub domains: Vec<String>,
    #[serde(default)]
    pub times: Vec<String>,
    #[serde(default)]
    pub start: Option<String>,
    #[serde(default)]
    pub end: Option<String>,
    #[serde(default = "both")]
    pub formats: Vec<String>,
    /// Catalog ids; empty means every field this history's scheme can give.
    #[serde(default)]
    pub fields: Vec<String>,
    #[serde(default)]
    pub levels: Levels,
    /// MP_PHYSICS of a history that does not declare one, as a converted hex
    /// history does not.  P3 is known from its rime fields without it.
    #[serde(default)]
    pub microphysics: Option<i32>,
    #[serde(default = "s_band")]
    pub band: String,
    /// auto, finite-particle or bulk.
    #[serde(default = "auto")]
    pub operator: String,
    /// model (REFL_10CM) or operator (the scattering operator's Zh).
    #[serde(default = "model")]
    pub reflectivity: String,
    /// Dual-polarisation values are written where reflectivity reaches this.
    #[serde(default)]
    pub min_dbz: f64,
    /// Name of the model entry in the AWIPS II localisation files.
    #[serde(default = "woof")]
    pub model_name: String,
    #[serde(default = "yes")]
    pub localization: bool,
    /// Write only the frames the folder does not hold yet.
    #[serde(default)]
    pub append: bool,
    #[serde(default)]
    pub threads: Option<usize>,
}

fn both() -> Vec<String> {
    vec!["grib2".into(), "netcdf".into()]
}
fn s_band() -> String {
    "S".into()
}
fn auto() -> String {
    "auto".into()
}
fn model() -> String {
    "model".into()
}
fn woof() -> String {
    "WOOF".into()
}
fn yes() -> bool {
    true
}

impl Request {
    pub fn validate(&self) -> Result<()> {
        if self.schema != REQUEST_SCHEMA {
            return Err(refuse(format!("request schema {:?} is not {REQUEST_SCHEMA}", self.schema)));
        }
        if self.inputs.is_empty() {
            return Err(refuse("the request names no history input, so there is nothing to export"));
        }
        if self.formats.is_empty() {
            return Err(refuse("the request names no output format (grib2, netcdf)"));
        }
        for f in &self.formats {
            if f != "grib2" && f != "netcdf" {
                return Err(refuse(format!("format {f:?} is not grib2 or netcdf")));
            }
        }
        for f in &self.fields {
            if catalog::row(f).is_none() {
                let ids: Vec<&str> = catalog::ROWS.iter().map(|r| r.id).collect();
                return Err(refuse(format!("field {f:?} is not in this export's catalog ({})", ids.join(", "))));
            }
        }
        if !matches!(self.band.as_str(), "S" | "C" | "X") {
            return Err(refuse(format!("band {:?} is not S, C or X", self.band)));
        }
        if !matches!(self.operator.as_str(), "auto" | "finite-particle" | "bulk") {
            return Err(refuse(format!("operator {:?} is not auto, finite-particle or bulk", self.operator)));
        }
        if !matches!(self.reflectivity.as_str(), "model" | "operator") {
            return Err(refuse(format!("reflectivity {:?} is not model or operator", self.reflectivity)));
        }
        if self.band != "S" && self.operator == "bulk" {
            return Err(refuse("the bulk operator is S band only; C and X need the finite-particle tables"));
        }
        if !self.min_dbz.is_finite() || !(-35.0..=40.0).contains(&self.min_dbz) {
            return Err(refuse("min_dbz must lie between -35 and 40 dBZ"));
        }
        let name = &self.model_name;
        if name.is_empty() || name.len() > 40 || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            return Err(refuse("model_name takes 1 to 40 letters, digits, - or _: AWIPS II uses it as a dataset name and a folder name"));
        }
        let l = &self.levels;
        for (what, values, low, high) in [
            ("msl_m", &l.msl_m, -500.0, 40_000.0),
            ("agl_m", &l.agl_m, 0.0, 40_000.0),
            ("isotherm_c", &l.isotherm_c, -90.0, 40.0),
        ] {
            for (i, v) in values.iter().enumerate() {
                if !v.is_finite() || *v < low || *v > high {
                    return Err(refuse(format!("{what} level {v} lies outside {low} to {high}")));
                }
                if values[..i].contains(v) {
                    return Err(refuse(format!("{what} level {v} is named twice; two messages with one level cannot be told apart")));
                }
            }
        }
        if self.threads == Some(0) {
            return Err(refuse("threads must be positive"));
        }
        Ok(())
    }

    /// The options that decide what a written file holds.  Which frames, how
    /// many threads and the inputs do not.
    pub fn content(&self) -> serde_json::Value {
        serde_json::json!({
            "formats": self.formats, "fields": self.fields, "levels": self.levels, "band": self.band, "operator": self.operator,
            "reflectivity": self.reflectivity, "min_dbz": self.min_dbz, "model_name": self.model_name, "localization": self.localization,
            "microphysics": self.microphysics,
        })
    }

    pub fn wants(&self, id: &str) -> bool {
        self.fields.is_empty() || self.fields.iter().any(|f| f == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Request {
        serde_json::from_value(serde_json::json!({"schema": REQUEST_SCHEMA, "inputs": ["a"], "out": "b"})).unwrap()
    }

    #[test]
    fn the_default_request_is_s_band_on_the_mrms_heights() {
        let r = base();
        r.validate().unwrap();
        assert_eq!(r.band, "S");
        assert_eq!(r.levels.msl_m.len(), 33);
        assert_eq!((r.levels.msl_m[0], r.levels.msl_m[10], r.levels.msl_m[22], r.levels.msl_m[32]), (500.0, 3000.0, 9000.0, 19000.0));
        assert!(!r.levels.native);
    }

    #[test]
    fn an_unknown_field_band_or_repeated_level_is_refused_by_name() {
        let mut r = base();
        r.fields = vec!["zdr2".into()];
        assert!(r.validate().unwrap_err().message().contains("zdr2"));
        let mut r = base();
        r.band = "K".into();
        assert!(r.validate().unwrap_err().message().contains("\"K\""));
        let mut r = base();
        r.levels.msl_m.push(500.0);
        assert!(r.validate().unwrap_err().message().contains("named twice"));
        let mut r = base();
        (r.band, r.operator) = ("C".into(), "bulk".into());
        assert!(r.validate().unwrap_err().is_refusal());
    }
}
