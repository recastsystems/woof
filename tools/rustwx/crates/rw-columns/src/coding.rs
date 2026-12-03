//! A level's code to its value: the WCP1 plane header's `coding`, which a WCX1 header carries one a level.
//! The arithmetic is the level planes' own (`rw_mpas::keep::levels::PlaneCoding::decode`), held to it by a test.

use serde_json::{json, Value};

/// How a level's codes stand for values. Codes: 0 no value, 1 clear (a log field at or under its floor), 2.. a value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Coding {
    /// `lo + (code - 2) * step`.
    Linear { lo: f64, step: f64 },
    /// `10^(lo + (code - 2) * step)`; clear reads 0.
    Log10 { lo: f64, step: f64, floor: f64 },
    /// The packed wind plane (not a column field): no value is read from it here.
    Wind,
}

impl Coding {
    pub fn from_json(v: &Value) -> Option<Coding> {
        match v.get("type")?.as_str()? {
            "linear" => Some(Coding::Linear { lo: v.get("lo")?.as_f64()?, step: v.get("step")?.as_f64()? }),
            "log10" => Some(Coding::Log10 {
                lo: v.get("lo")?.as_f64()?,
                step: v.get("step")?.as_f64()?,
                floor: v.get("floor")?.as_f64()?,
            }),
            "wind" => Some(Coding::Wind),
            _ => None,
        }
    }

    pub fn to_json(&self) -> Value {
        match *self {
            Coding::Linear { lo, step } => json!({"type": "linear", "lo": lo, "step": step}),
            Coding::Log10 { lo, step, floor } => json!({"type": "log10", "lo": lo, "step": step, "floor": floor}),
            Coding::Wind => json!({"type": "wind"}),
        }
    }

    /// The value a code stands for, in the field's shown units: NaN for "no value"; 0 for a log field's "clear".
    #[inline]
    pub fn decode(&self, code: u16) -> f64 {
        match (*self, code) {
            (_, 0) => f64::NAN,
            (Coding::Log10 { .. }, 1) => 0.0,
            (Coding::Linear { .. }, 1) => f64::NAN,
            (Coding::Linear { lo, step }, c) => lo + f64::from(c - 2) * step,
            (Coding::Log10 { lo, step, .. }, c) => 10f64.powf(lo + f64::from(c - 2) * step),
            (Coding::Wind, _) => f64::NAN,
        }
    }

    /// Half the step: the most a value read back is off the model's own (in log10 space for a log field).
    pub fn half_step(&self) -> f64 {
        match *self {
            Coding::Linear { step, .. } | Coding::Log10 { step, .. } => 0.5 * step,
            Coding::Wind => f64::NAN,
        }
    }

    /// The code nearest a value (linear only: the interface heights are written with it).
    pub fn encode_linear(&self, v: f64) -> u16 {
        match *self {
            Coding::Linear { lo, step } if v.is_finite() => (((v - lo) / step).round() + 2.0).clamp(2.0, 65535.0) as u16,
            _ => 0,
        }
    }
}

/// A block's codes (cell-major, `levels` a cell) to values, one coding a level.
pub fn decode_values(codes: &[u16], coding: &[Coding], out: &mut [f32]) {
    let levels = coding.len();
    for (j, &c) in codes.iter().enumerate() {
        out[j] = coding[j % levels].decode(c) as f32;
    }
}
