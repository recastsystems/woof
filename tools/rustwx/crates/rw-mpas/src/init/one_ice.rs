//! A start for a scheme with one ice category (P3): the analysis's snow and graupel become its ice.
//!
//! THE BREAKAGE THIS PREVENTS.  HRRR, RRFS, GFS and ICON publish cloud ice, snow and graupel.  P3 carries one ice
//! category with a rime mass and a rime volume and reads `qi` alone, so the start's `qs` and `qg` reached nothing:
//! on the 6 May 2024 21Z HRRR start over Oklahoma that was 99.5 percent of the frozen water (snow 9.31 and graupel
//! 1.04 beside cloud ice 0.05, summed over the cells), and the storms had to make all of it again.
//!
//! THE RULE, in mass the engine's own entry to P3 (`gpuwm.core.microphysics_transition.p3_edge_entry_reference`):
//! `qi += qs + qg`, rime mass `qir = qs + qg`, rime volume `qib = qs/100 + qg/400` (kg per m3).  In number the
//! engine's closures for a mass handed over without one (`gpuwm.ingest.handover_numbers`): snow and graupel as
//! exponentials with the Gunn-Marshall intercept 3e6 m-4 at 100 kg m-3 and Lin's 4e6 m-4 at 400 kg m-3, added to
//! the cloud ice's own number; cloud ice with no number of its own takes the Cooper curve.  A cell with neither
//! snow nor graupel keeps its words.  `qs` and `qg` are zeroed: their water is in `qi` now.
use std::collections::BTreeMap;

use super::emit::Computed;
use crate::error::{MpasError, MpasResult};

const SNOW_DENSITY: f32 = 100.0;
const GRAUPEL_DENSITY: f32 = 400.0;
const SNOW_INTERCEPT: f32 = 3.0e6;
const GRAUPEL_INTERCEPT: f32 = 4.0e6;

/// One cell's P3 ice: `(qi, ni, qir, qib)`.  `rho` is the moist density (kg m-3), `t` the temperature (K).
pub fn merge(qi: f32, ni: f32, qs: f32, qg: f32, rho: f32, t: f32) -> (f32, f32, f32, f32) {
    let (qs, qg) = (qs.max(0.0), qg.max(0.0));
    if qs + qg <= 0.0 { return (qi, ni, 0.0, 0.0); }
    // N = N0^(3/4) (q rho / (pi density))^(1/4) per m3, an exponential's number at its mass.
    let exponential = |q: f32, intercept: f32, density: f32| {
        if q > 0.0 { intercept.powf(0.75) * (q * rho / (std::f32::consts::PI * density)).powf(0.25) / rho } else { 0.0 }
    };
    let cloud = if ni > 0.0 || qi <= 0.0 { ni.max(0.0) } else {
        (5.0 * (0.304 * (273.15 - t)).exp()).min(5.0e5) / rho
    };
    let number = cloud + exponential(qs, SNOW_INTERCEPT, SNOW_DENSITY) + exponential(qg, GRAUPEL_INTERCEPT, GRAUPEL_DENSITY);
    (qi + qs + qg, number, qs + qg, qs / SNOW_DENSITY + qg / GRAUPEL_DENSITY)
}

/// Whether a start created for `scalar_names` owes the merge: the row carries the rime pair and no snow or graupel,
/// the file holds one of them, and the pair is being created now (a start augmented twice is merged once).
pub fn owed(scalar_names: &[String], created: &[String], held: impl Fn(&str) -> bool) -> bool {
    let named = |name: &str| scalar_names.iter().any(|n| n == name);
    let new = |name: &str| created.iter().any(|n| n == name);
    named("qi") && named("ni") && new("qir") && new("qib") && !named("qs") && !named("qg") && (held("qs") || held("qg"))
}

/// Merge the file's snow and graupel into `computed`'s ice; returns `(cells merged, frozen mass before, after)`,
/// each mass the sum of mixing ratios over the cells.
pub fn fold(file: &netcrust::File, held: impl Fn(&str) -> bool, values: usize,
            computed: &mut BTreeMap<String, Computed>) -> MpasResult<(usize, f64, f64)> {
    use super::dynamics::constants::{CP, CV, P0, RGAS, RVORD};
    let read = |name: &str| -> MpasResult<Vec<f32>> {
        if !held(name) { return Ok(vec![0.0; values]); }
        let plane: Vec<f32> = file.read_array_f64(name)?.into_values().into_iter().map(|x| x as f32).collect();
        if plane.len() != values || plane.iter().any(|x| !x.is_finite()) {
            return Err(MpasError::Refusal(format!("start field {name} is not one finite value a cell and level")));
        }
        Ok(plane)
    };
    let (qi, ni, qs, qg) = (read("qi")?, read("ni")?, read("qs")?, read("qg")?);
    let (rho, theta, qv) = (read("rho")?, read("theta")?, read("qv")?);
    let mut out = [vec![0.0f32; values], vec![0.0; values], vec![0.0; values], vec![0.0; values]];
    let (mut cells, mut before, mut after) = (0usize, 0.0f64, 0.0f64);
    for i in 0..values {
        let pressure = P0 * (RGAS * rho[i] * theta[i] * (1.0 + RVORD * qv[i]) / P0).powf(CP / CV);
        let t = theta[i] * (pressure / P0).powf(RGAS / CP);
        let (mass, number, rime, volume) = merge(qi[i], ni[i], qs[i], qg[i], rho[i] * (1.0 + qv[i]), t);
        cells += usize::from(rime > 0.0);
        before += f64::from(qi[i]) + f64::from(qs[i].max(0.0)) + f64::from(qg[i].max(0.0));
        after += f64::from(mass);
        for (plane, value) in out.iter_mut().zip([mass, number, rime, volume]) { plane[i] = value; }
    }
    let [mass, number, rime, volume] = out;
    for (name, plane) in [("qi", mass), ("ni", number), ("qir", rime), ("qib", volume)] {
        computed.insert(name.into(), Computed::Floats(plane));
    }
    for name in ["qs", "qg"] {
        if held(name) { computed.insert(name.into(), Computed::Floats(vec![0.0; values])); }
    }
    Ok((cells, before, after))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snow_and_graupel_become_ice_of_their_own_size_and_density() {
        // 0.5 g/kg of snow at 258 K and 2 g/kg of graupel at 268 K, beside 0.02 g/kg of cloud ice.
        let (q, n, rime, volume) = merge(2.0e-5, 4.0e4, 5.0e-4, 0.0, 0.7, 258.0);
        assert_eq!(q, 2.0e-5 + 5.0e-4);
        assert_eq!(rime, 5.0e-4);
        assert!((rime / volume - 100.0).abs() < 0.01);
        let mean = q / n;
        assert!(n > 4.0e4 && mean > 1.0e-9 && mean < 1.0e-7, "{mean}");
        let (q, n, rime, volume) = merge(0.0, 0.0, 0.0, 2.0e-3, 0.8, 268.0);
        assert_eq!((q, rime), (2.0e-3, 2.0e-3));
        assert!((rime / volume - 400.0).abs() < 0.01);
        let mean = q / n;
        assert!(mean > 1.0e-7 && mean < 5.0e-6, "{mean}"); // a 1 to 3 mm graupel, far under P3's 48.8 mg ceiling
    }

    #[test]
    fn a_cell_with_neither_keeps_its_words() {
        assert_eq!(merge(3.0e-5, 1.5e5, 0.0, 0.0, 0.6, 230.0), (3.0e-5, 1.5e5, 0.0, 0.0));
        assert_eq!(merge(3.0e-5, 0.0, 0.0, -1.0e-9, 0.6, 230.0), (3.0e-5, 0.0, 0.0, 0.0));
    }

    #[test]
    fn only_a_new_one_ice_start_owes_the_merge() {
        let names = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let p3 = names(&["qv", "qc", "qr", "qi", "ni", "nr", "qir", "qib"]);
        let held = |name: &str| ["qi", "ni", "qs", "qg"].contains(&name);
        assert!(owed(&p3, &names(&["qir", "qib"]), held));
        assert!(!owed(&p3, &[], held), "augmented twice");
        assert!(!owed(&p3, &names(&["qir", "qib"]), |name| name == "qi"), "no snow or graupel in the analysis");
        let thompson = names(&["qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr"]);
        assert!(!owed(&thompson, &names(&["nr"]), held));
    }
}
