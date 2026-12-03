//! One cell's sounding column on the model's own levels, from its column values: the sounding renderer's column
//! frame (`rw_soundings` json-columns, `RawColumn`: hPa, m MSL, C, m/s, Pa/s, lowest level first).
//!
//! - **Height** of full level k: the mean of its two interfaces (the MPAS rule `levels.rs` uses).
//! - **Dewpoint** from water vapour and pressure: `e = p q / (0.622 + q)`, then the inverse of the Magnus form
//!   `6.112 exp(17.67 Td / (Td + 243.5))`, the same form the level table's relative humidity uses. A cell whose water
//!   vapour reads "clear" (under the coding's floor) takes the floor, so the level is kept, at a very low dewpoint.
//! - **Omega** `= -rho g w`: w moved to full level k as the mean of its two interfaces (full levels sit midway between
//!   them in the model's height coordinate), rho from pressure and the virtual temperature (`rho = p / (Rd Tv)`,
//!   `Tv = T (1 + q / 0.622) / (1 + q)`).
//! - **The lowest anchor**: the columns hold model levels only, so the renderer's surface block is level 1 itself
//!   (its pressure, height, temperature, dewpoint and wind). The sounding starts at level 1; the 2 m and 10 m values
//!   are not invented. The renderer's lowest parcel is then the lowest-level parcel.

use serde_json::{json, Value};

/// Gas constant of dry air, J/(kg K) (`rw_mpas::points::RGAS`, the hex column tools').
pub const RD: f64 = 287.0;
/// Gravity, m/s2 (MPAS `gravity`).
pub const G: f64 = 9.80616;
/// Rd / Rv.
pub const EPS: f64 = 0.622;
/// The water vapour floor of the level table's coding, g/kg: what "clear" stands for here.
pub const QV_FLOOR_GKG: f64 = 1e-9;

/// The inputs of one cell's column, in the level table's units.
#[derive(Debug, Clone, Default)]
pub struct CellInputs {
    /// Pressure, hPa (full levels).
    pub p_hpa: Vec<f64>,
    /// Temperature, K (full levels).
    pub t_k: Vec<f64>,
    /// Water vapour, g/kg (full levels).
    pub qv_gkg: Vec<f64>,
    /// Zonal and meridional wind, m/s (full levels).
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    /// Vertical velocity, m/s (interfaces).
    pub w: Vec<f64>,
    /// Interface heights, m MSL (interfaces; the first is the ground).
    pub zi: Vec<f64>,
}

/// A column in the renderer's bridge units, lowest level first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SoundingColumn {
    pub p: Vec<f64>,
    pub z: Vec<f64>,
    pub t: Vec<f64>,
    pub td: Vec<f64>,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub omega: Vec<f64>,
    /// The ground under the cell, m MSL (interface 1).
    pub ground_m: f64,
}

/// Dewpoint, C, from water vapour (g/kg) and pressure (hPa).
pub fn dewpoint_c(qv_gkg: f64, p_hpa: f64) -> f64 {
    let q = qv_gkg.max(QV_FLOOR_GKG) / 1000.0;
    let e = p_hpa * q / (EPS + q);
    let x = (e / 6.112).ln();
    243.5 * x / (17.67 - x)
}

/// Air density, kg/m3, from pressure (hPa), temperature (K) and water vapour (g/kg).
pub fn density(p_hpa: f64, t_k: f64, qv_gkg: f64) -> f64 {
    let q = qv_gkg.max(0.0) / 1000.0;
    let tv = t_k * (1.0 + q / EPS) / (1.0 + q);
    p_hpa * 100.0 / (RD * tv)
}

/// Omega, Pa/s.
pub fn omega(p_hpa: f64, t_k: f64, qv_gkg: f64, w_full: f64) -> f64 {
    -density(p_hpa, t_k, qv_gkg) * G * w_full
}

/// Full-level heights from interface heights.
pub fn full_heights(zi: &[f64]) -> Vec<f64> {
    zi.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect()
}

/// The column of one cell.
pub fn sounding_column(c: &CellInputs) -> SoundingColumn {
    let n = c.p_hpa.len();
    let z = full_heights(&c.zi);
    let mut out = SoundingColumn { ground_m: c.zi.first().copied().unwrap_or(f64::NAN), ..Default::default() };
    for k in 0..n {
        let (p, t, q) = (c.p_hpa[k], c.t_k[k], c.qv_gkg[k]);
        let wf = match (c.w.get(k), c.w.get(k + 1)) {
            (Some(a), Some(b)) => 0.5 * (a + b),
            _ => f64::NAN,
        };
        out.p.push(p);
        out.z.push(z.get(k).copied().unwrap_or(f64::NAN));
        out.t.push(t - 273.15);
        out.td.push(dewpoint_c(q, p));
        out.u.push(c.u[k]);
        out.v.push(c.v[k]);
        out.omega.push(omega(p, t, q, wf));
    }
    out
}

fn num(x: f64) -> Value {
    if x.is_finite() { json!(x) } else { Value::Null }
}

fn nums(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|&x| num(x)).collect())
}

impl SoundingColumn {
    pub fn len(&self) -> usize {
        self.p.len()
    }

    pub fn is_empty(&self) -> bool {
        self.p.is_empty()
    }

    /// The renderer's column (`RawColumn` JSON, `sfc` = level 1), with the cell's place.
    pub fn to_json(&self, lat: f64, lon: f64) -> Value {
        json!({
            "p": nums(&self.p), "z": nums(&self.z), "t": nums(&self.t), "td": nums(&self.td),
            "u": nums(&self.u), "v": nums(&self.v), "omega": nums(&self.omega),
            "sfc": {
                "psfc_hpa": num(self.p[0]), "orog_m": num(self.z[0]), "t2_c": num(self.t[0]),
                "td2_c": num(self.td[0].min(self.t[0])), "u10": num(self.u[0]), "v10": num(self.v[0]),
            },
            "grid": {"lat": lat, "lon": lon},
            "groundM": num(self.ground_m),
            "anchor": "level 1",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dewpoint_inverts_the_magnus_form() {
        // An independent statement: at Td the saturation vapour pressure equals the vapour pressure.
        for (q, p) in [(12.0, 1000.0), (4.0, 700.0), (0.05, 300.0), (0.003, 50.0)] {
            let td = dewpoint_c(q, p);
            let es = 6.112 * (17.67 * td / (td + 243.5)).exp();
            let e = p * (q / 1000.0) / (0.622 + q / 1000.0);
            assert!((es - e).abs() / e < 1e-12, "{q} {p}: {es} {e}");
        }
        // Saturated air at 20 C, 1000 hPa: the dewpoint is 20 C.
        let es20 = 6.112 * (17.67 * 20.0 / (20.0 + 243.5f64)).exp();
        let qs = 1000.0 * 0.622 * es20 / (1000.0 - es20);
        assert!((dewpoint_c(qs, 1000.0) - 20.0).abs() < 1e-9);
    }

    #[test]
    fn omega_is_minus_rho_g_w() {
        // 1 m/s up in dry air at 500 hPa, 250 K: rho = 50000 / (287 * 250) = 0.69686 kg/m3, omega = -6.8335 Pa/s.
        let o = omega(500.0, 250.0, 0.0, 1.0);
        assert!((o - (-50000.0 / (287.0 * 250.0) * 9.80616)).abs() < 1e-12, "{o}");
        assert!(o < 0.0);
        // Moist air is lighter: |omega| falls.
        assert!(omega(500.0, 250.0, 10.0, 1.0).abs() < o.abs());
    }

    #[test]
    fn a_column_takes_full_levels_between_interfaces() {
        let c = CellInputs {
            p_hpa: vec![1000.0, 900.0],
            t_k: vec![290.0, 280.0],
            qv_gkg: vec![10.0, 0.0],
            u: vec![1.0, 2.0],
            v: vec![3.0, 4.0],
            w: vec![0.0, 0.2, 0.4],
            zi: vec![100.0, 140.0, 300.0],
        };
        let s = sounding_column(&c);
        assert_eq!(s.z, vec![120.0, 220.0]);
        assert!((s.t[0] - 16.85).abs() < 1e-12);
        assert!((s.omega[1] - omega(900.0, 280.0, 0.0, 0.3)).abs() < 1e-12);
        assert!(s.td[1] < -100.0, "a clear level takes the floor's dewpoint, not NaN");
        assert_eq!(s.ground_m, 100.0);
    }
}
