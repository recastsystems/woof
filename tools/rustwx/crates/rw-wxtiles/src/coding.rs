//! Value codes: every tile texel is a 16-bit code, 0 meaning "no value here" (off the domain, NaN, masked).
//!
//! * **Band space** for any plane with a colour table: the renderer's own densified band list gives the
//!   codes. Band `i` owns `s` codes from `B + i*s`, so the colour of a code is `colors[(code - B) / s]`, the
//!   PNG's band for every edge whatever its spacing, and a readout keeps `s` steps inside each band. Values
//!   below the table take a linear tail in `[1, B)`, values above it a linear tail in `[C, 65535]`, so a
//!   952 hPa low still reads 952.
//! * **Linear** over a fixed range for a contour-only plane (MSLP, heights).
//! * **Wind**: u in the high byte, v in the low byte, 128 meaning calm, on one fixed curve for every wind plane:
//!   code offset `q` stands for `q (1 + |q| / WIND_K)` knots, 1 kt a step near calm and 300 kt at the end. One curve
//!   for every window and hour of every plane: the step was chosen per window from its own strongest wind, and the
//!   style kept the first window's (check 3, defect 3: aloft, the whole-Earth window's jet chose 2 kt a step and the
//!   regional windows, written at 1 kt, read twice their wind).
//!
//! `wx/coding.ts` in the site holds the same three functions backwards.

use serde_json::{Value, json};

pub const BELOW_CODES: u16 = 2048;

/// A texel on the grid with no value (NaN, such as a pressure level under the ground) in a band-coded plane: the
/// clear code, which draws nothing and stops the browser from reading a coarser window there.
pub const VOID_BAND: u16 = 1;
/// The same in a linear (contour) plane, whose codes run 1..=8191: the top code, never written by a value.
pub const VOID_LINEAR: u16 = 65535;

/// Steps of a linear (contour) plane: 13 bits, 0.02 hPa over the MSLP ladder.
pub const LINEAR_STEPS: f64 = 8190.0;

#[derive(Debug, Clone)]
pub enum Coder {
    /// `mask`: values under it draw nothing on the PNG (reflectivity under 10 dBZ); they all take code 1, so a
    /// clear sky costs nothing to send and reads "clear".
    Band { edges: Vec<f64>, s: u32, below: (f64, f64), above: (f64, f64), mask: Option<f64> },
    Linear { lo: f64, hi: f64 },
    Wind,
}

/// The wind curve's bend: the 127th step stands for 127 (1 + 127 / K) = 300 kt.
pub const WIND_K: f64 = 93.0;

/// Knots a wind code offset stands for (offset -127..=127 from calm).
pub fn wind_of(q: f64) -> f64 {
    q * (1.0 + q.abs() / WIND_K)
}

/// The wind code offset nearest a speed component in knots.
pub fn wind_step(v: f64) -> i32 {
    let a = 0.5 * WIND_K * ((1.0 + 4.0 * v.abs() / WIND_K).sqrt() - 1.0);
    // The nearest of the two codes around it, by the knots they stand for.
    let (lo, hi) = (a.floor(), a.floor() + 1.0);
    let q = if (wind_of(hi) - v.abs()).abs() < (v.abs() - wind_of(lo)).abs() { hi } else { lo };
    (q.min(127.0) as i32) * if v < 0.0 { -1 } else { 1 }
}

impl Coder {
    /// Band space over the densified edges `edges` (N + 1 of them for N bands).
    pub fn band(edges: &[f64]) -> Coder {
        Self::band_masked(edges, None)
    }
    pub fn band_masked(edges: &[f64], mask: Option<f64>) -> Coder {
        let n = edges.len().saturating_sub(1).max(1);
        // About 2,000 readout steps over the table: one code a band for the 16x-split temperature table, a few
        // inside each band for a coarse table. Finer steps would only add noise the deflate has to carry.
        let s = (2_048 / n as u32).clamp(1, 64);
        let (e0, en) = (edges[0], *edges.last().unwrap());
        let span = (en - e0).abs().max(1e-6);
        Coder::Band { edges: edges.to_vec(), s, below: (e0 - span, e0), above: (en, en + 2.0 * span), mask }
    }

    pub fn first_band_code(&self) -> u32 {
        BELOW_CODES as u32
    }

    pub fn encode(&self, v: f32) -> u16 {
        if !v.is_finite() {
            return 0;
        }
        let v = v as f64;
        match self {
            Coder::Band { edges, s, below, above, mask } => {
                if mask.is_some_and(|m| v < m) {
                    return 1;
                }
                let b = BELOW_CODES as f64;
                let n = edges.len() - 1;
                let c = b + (n as u32 * *s) as f64; // first code above the table
                if v < edges[0] {
                    let t = ((v - below.0) / (below.1 - below.0)).clamp(0.0, 1.0);
                    return (2.0 + t * (b - 3.0)).floor().clamp(2.0, b - 1.0) as u16;
                }
                if v >= edges[n] {
                    let t = ((v - above.0) / (above.1 - above.0)).clamp(0.0, 1.0);
                    return (c + t * (65535.0 - c)).floor().clamp(c, 65535.0) as u16;
                }
                let i = edges.partition_point(|e| *e <= v).saturating_sub(1).min(n - 1);
                let w = edges[i + 1] - edges[i];
                let k = if w > 0.0 { (((v - edges[i]) / w) * *s as f64).floor().clamp(0.0, (*s - 1) as f64) } else { 0.0 };
                (b + (i as u32 * *s) as f64 + k) as u16
            }
            Coder::Linear { lo, hi } => (1.0 + (((v - lo) / (hi - lo)).clamp(0.0, 1.0) * LINEAR_STEPS).round()) as u16,
            Coder::Wind => 0,
        }
    }

    /// The value a code stands for (the middle of its step).
    pub fn decode(&self, code: u16) -> f64 {
        if code == 0 {
            return f64::NAN;
        }
        let c = code as f64;
        match self {
            Coder::Band { edges, s, below, above, .. } => {
                let b = BELOW_CODES as f64;
                let n = edges.len() - 1;
                let top = b + (n as u32 * *s) as f64;
                if c < b {
                    return below.0 + (c - 2.0 + 0.5) / (b - 3.0) * (below.1 - below.0);
                }
                if c >= top {
                    return above.0 + (c - top + 0.5) / (65535.0 - top) * (above.1 - above.0);
                }
                let i = ((c - b) / *s as f64).floor() as usize;
                let k = (c - b) - (i as u32 * *s) as f64;
                edges[i] + (k + 0.5) / *s as f64 * (edges[i + 1] - edges[i])
            }
            Coder::Linear { lo, hi } => lo + (c - 1.0) / LINEAR_STEPS * (hi - lo),
            Coder::Wind => f64::NAN,
        }
    }

    pub fn encode_wind(u: f32, v: f32) -> u16 {
        if !u.is_finite() || !v.is_finite() {
            return 0;
        }
        let q = |x: f32| (wind_step(x as f64) + 128) as u16;
        (q(u) << 8) | q(v)
    }

    /// The (u, v) knots a wind code stands for; None for "no value here".
    pub fn decode_wind(code: u16) -> Option<(f64, f64)> {
        if code == 0 {
            return None;
        }
        Some((wind_of((code >> 8) as f64 - 128.0), wind_of((code & 255) as f64 - 128.0)))
    }

    pub fn to_json(&self) -> Value {
        match self {
            Coder::Band { edges, s, below, above, mask } => json!({
                "type": "band", "B": BELOW_CODES, "s": s, "n": edges.len() - 1,
                "below": [below.0, below.1], "above": [above.0, above.1], "clearCode": mask.map(|_| 1),
            }),
            Coder::Linear { lo, hi } => json!({"type": "linear", "lo": lo, "hi": hi, "steps": LINEAR_STEPS}),
            Coder::Wind => json!({"type": "wind", "curve": "q(1+|q|/k)", "k": WIND_K}),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn band_codes_keep_the_band() {
        let edges: Vec<f64> = (0..=2880).map(|i| -60.0 + i as f64 * 0.0625).collect();
        let c = Coder::band(&edges);
        for v in [-59.99f32, -10.03, 0.0, 33.3, 104.2, 119.99] {
            let code = c.encode(v);
            let back = c.decode(code);
            let band = |x: f64| edges.partition_point(|e| *e <= x) - 1;
            assert_eq!(band(v as f64), band(back), "{v} -> {code} -> {back}");
        }
        assert!((c.decode(c.encode(-75.0)) + 75.0).abs() < 0.2);
        assert!((c.decode(c.encode(150.0)) - 150.0).abs() < 0.2);
        let l = Coder::Linear { lo: 940.0, hi: 1064.0 };
        assert!((l.decode(l.encode(952.37)) - 952.37).abs() < 0.02);
    }

    /// One wind curve for calm air and a 250 hPa jet alike: 1 kt a step near calm, a few per cent aloft, 300 kt at
    /// the end, and every window of a plane reads the same (check 3, defect 3).
    #[test]
    fn the_wind_curve_reads_back_within_half_a_step() {
        // Within half the step on either side of the value (the larger of the two steps around it).
        let within = |x: f64, back: f64| {
            let a = 0.5 * WIND_K * ((1.0 + 4.0 * x.abs() / WIND_K).sqrt() - 1.0);
            let step = wind_of(a.floor() + 1.0) - wind_of(a.floor());
            (back - x).abs() <= 0.5 * step + 1e-9
        };
        for v in [0.0f32, 0.4, 3.0, -7.6, 15.2, 31.5, -33.7, 73.7, 146.0, -210.0, 299.0] {
            let c = Coder::encode_wind(v, -v * 0.5);
            let (u, w) = Coder::decode_wind(c).unwrap();
            assert!(within(v as f64, u), "{v} -> {u}");
            assert!(within(-v as f64 * 0.5, w), "{} -> {w}", -v * 0.5);
        }
        // Near calm a step is a knot.
        assert!((Coder::decode_wind(Coder::encode_wind(5.0, 0.0)).unwrap().0 - 5.0).abs() < 0.5);
        assert!((wind_of(127.0) - 300.0).abs() < 2.0);
        assert!((wind_of(1.0) - 1.0).abs() < 0.02);
        assert_eq!(Coder::decode_wind(Coder::encode_wind(400.0, 0.0)).unwrap().0, wind_of(127.0));
    }
}
