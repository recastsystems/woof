//! Dual-polarisation moments and hail size at every model cell, from the radar
//! simulator's own operators.
//!
//! Two operators exist and the scheme decides which can run:
//!
//! * finite-particle: T-matrix tables integrated over the scheme's own size
//!   distributions (`wrf_band_scattering::integrate_observed`).  It is the
//!   simulator's C and X band operator; its S-band table at horizontal
//!   incidence is `horizon_table_s`.
//! * bulk: the simulator's S-band Rayleigh closure (`wrf_radar_physics`), for
//!   every scheme whose species it can represent.
//!
//! A value is the additive five: Zh, Zv, Re and Im covariance, Kdp.  Ratios are
//! formed only after interpolation (`levels`).

use bowecho_simradar::wrf_band_scattering as finite;
use bowecho_simradar::wrf_radar_physics as bulk;
use rayon::prelude::*;

use crate::hail::{HailScan, HAIL_MIN_RIME};
use crate::history::{Columns, Meta};
use crate::{fail, p3shape, refuse, Result};

/// `MP_PHYSICS` and the finite-particle closure that holds its distributions.
/// 28 is option 8 with prognostic aerosol: one rain, snow, ice and graupel
/// distribution.  51 to 53 are the P3 variants of 50.
const CLOSURES: &[(i32, i32)] = &[(8, 8), (28, 8), (9, 9), (18, 18), (50, 50), (51, 50), (52, 50), (53, 50)];

/// Linear moments of one cell: Zh, Zv (mm6 m-3), covariance (re, im), Kdp.
pub type Moments = [f32; 5];

pub struct Volume {
    pub moments: Vec<Moments>,
    /// Maximum hail diameter, m; `None` with the reason when the operator's
    /// distributions hold no hail.
    pub hail: std::result::Result<Vec<f32>, String>,
    /// Why `moments` holds nothing, where no operator could run.
    pub refused: Option<String>,
    pub operator: &'static str,
    /// One sentence for the manifest and the file's global attributes.
    pub description: String,
    pub wavelength_mm: f32,
    /// Largest mass-closure error of the size distributions and largest
    /// share of a cell's mass in ice lighter than the table's lightest row
    /// (finite-particle only).
    pub mass_error: f32,
    pub light_mass_fraction: f32,
    pub microphysics: String,
}

/// The operator's name for a scheme; it knows TEMPO (900) only by its fields.
fn scheme_name(scheme: i32, present: &[String]) -> String {
    if scheme == 900 { "TEMPO".into() } else { bulk::detect_scheme(Some(scheme), present).name }
}

/// Why a scheme gives no dual-polarisation fields at all, or which operator
/// gives them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    Finite { closure: i32 },
    Bulk,
    Refused(String),
}

pub fn choose(scheme: i32, band: &str, operator: &str, present: &[String]) -> Choice {
    let closure = CLOSURES.iter().find(|(mp, _)| *mp == scheme).map(|(_, c)| *c);
    let profile = bulk::detect_scheme(Some(scheme), present);
    let name = &scheme_name(scheme, present);
    if let (Some(closure), true) = (closure, operator != "bulk") {
        return Choice::Finite { closure };
    }
    if operator == "finite-particle" || band != "S" {
        return Choice::Refused(format!(
            "microphysics {scheme} ({name}) has no finite-particle size-distribution closure (8, 9, 18, 28 and P3 50 to 53 have), \
             and the {band}-band moments of another scheme's particles would not be this forecast's"
        ));
    }
    if profile.capability == bulk::MicrophysicsCapability::Unsupported {
        return Choice::Refused(format!(
            "microphysics {scheme} ({name}) has categories the S-band bulk operator cannot represent"
        ));
    }
    Choice::Bulk
}

/// The table, or the reason no table can be read.
fn table(band: &str) -> Result<&'static finite::Table> {
    if band == "S" { finite::horizon_table_s() } else { finite::table(band) }.map_err(fail)
}

pub fn volume(m: &Meta, c: &Columns, choice: &Choice, band: &str) -> Result<Volume> {
    let microphysics = scheme_name(m.scheme, &c.present);
    match choice {
        Choice::Refused(why) => Err(refuse(why.clone())),
        Choice::Finite { closure } => finite_volume(m, c, *closure, band, microphysics),
        Choice::Bulk => bulk_volume(m, c, microphysics),
    }
}

const SPECIES: [&str; 5] = ["rain (QNRAIN)", "snow (QNSNOW)", "cloud ice (QNICE)", "graupel (QNGRAUPEL)", "hail (QNHAIL)"];

fn finite_volume(m: &Meta, c: &Columns, closure: i32, band: &str, microphysics: String) -> Result<Volume> {
    let table = table(band)?;
    let n = c.pressure.len();
    // A population whose number the history dropped has no size: refuse it by
    // name rather than scatter an invented one.
    for s in 0..5 {
        let Some(mass) = &c.mass[s] else { continue };
        let diagnosed = closure == 8 && (s == 1 || s == 3);
        if c.number[s].is_none() && !diagnosed && mass.par_iter().any(|q| *q > 1.0e-12) {
            return Err(refuse(format!(
                "the history carries no number concentration for {} while microphysics {} predicts one; keep the scheme's number moments in the history",
                SPECIES[s], m.scheme
            )));
        }
    }
    if closure == 50 && c.p3.is_none() {
        return Err(refuse(
            "the history carries no QIR and QIB; P3's rime mass and volume set the density and shape of its ice, so its scattering cannot be formed without them (the full history preset keeps them, severe does not)",
        ));
    }
    let three_moment = m.scheme == 53;
    if three_moment && c.p3.as_ref().is_some_and(|p| p.moment6.is_none()) {
        return Err(refuse("the history carries no QZI; three-moment P3 (53) sets the width of its ice distribution with it"));
    }
    if m.scheme == 52 && c.p3.as_ref().is_some_and(|p| p.second.is_none()) {
        return Err(refuse("the history carries no second ice category (QICE2, QNICE2, QIR2, QIB2), which two-category P3 (52) splits its ice into"));
    }
    let p3: &[f32] = if closure == 50 { finite::p3_table() } else { &[] };
    let at = |v: &Option<Vec<f32>>, i: usize| v.as_ref().map_or(0.0, |v| v[i]);
    let hail_species = match closure {
        50 => Some(2),
        9 | 18 => Some(4),
        _ => None,
    };
    let cell = |i: usize| -> std::result::Result<(Moments, f32, f32, f32), String> {
        let (p, t) = (c.pressure[i], c.temperature[i] as f32);
        let density = match (closure, &c.specific_volume) {
            (50, _) => p / (287.15 * t),
            (18, Some(alt)) => 1.0 / alt[i],
            _ => p / (287.04 * t * (1.0 + c.vapor[i] / 0.622)),
        };
        if !density.is_finite() || density <= 0.0 || !t.is_finite() {
            // Off a hex mesh, or a cell the history marks missing.
            return Ok(([f32::NAN; 5], f32::NAN, 0.0, 0.0));
        }
        let mut one = finite::Cell {
            mass: std::array::from_fn(|s| at(&c.mass[s], i)),
            number: std::array::from_fn(|s| at(&c.number[s], i)),
            volume: std::array::from_fn(|s| at(&c.volume[s], i)),
            rime: c.p3.as_ref().map_or(0.0, |p| p.rime[i]),
            rime_volume: c.p3.as_ref().map_or(0.0, |p| p.rime_volume[i]),
            density,
            temperature: t,
        };
        if one.mass.iter().all(|q| *q * density < 1.0e-14) && c.p3.as_ref().and_then(|p| p.second.as_ref()).is_none_or(|s| s[0][i] * density < 1.0e-14) {
            return Ok(([0.0; 5], 0.0, 0.0, 0.0));
        }
        if closure == 8 {
            one.number[3] = finite::thompson_graupel_number(one.mass[3], density);
        }
        let mut scan = HailScan::new();
        let run = |one: finite::Cell, shape: Option<[f32; 2]>, scan: &mut HailScan| -> std::result::Result<finite::Scattering, String> {
            scan.begin();
            // P3's one ice holds snow too.  A population that is mostly
            // unrimed is aggregates, however large: no hail is sought in it.
            let hail_species = hail_species.filter(|_| closure != 50 || one.rime >= HAIL_MIN_RIME * one.mass[2]);
            let out = finite::integrate_observed(table, one, closure, p3, shape, &mut |s, d, number, density| {
                if Some(s) == hail_species {
                    scan.bin(d, number, density)
                }
            })?;
            scan.end();
            Ok(out)
        };
        let mut sum = [0f32; 5];
        let (mut error, mut light) = (0f32, 0f32);
        let mut add = |s: finite::Scattering| {
            let b = s.moments[0];
            for (a, v) in sum.iter_mut().zip([b.zh, b.zv, b.cov_re, b.cov_im, b.kdp_deg_km]) {
                *a += v;
            }
            error = error.max(s.mass_error);
            light = light.max(s.light_mass_fraction);
        };
        let second = c.p3.as_ref().and_then(|p| p.second.as_ref()).filter(|_| m.scheme == 52);
        if let Some(b) = second {
            // Two ice categories scatter independently.  Rain is shared out by
            // ice mass, which leaves the melting fraction of each category
            // what the whole cell's would be.
            let (qa, qb) = (one.mass[2].max(0.0), b[0][i].max(0.0));
            let share = if qa + qb > 0.0 { qa / (qa + qb) } else { 1.0 };
            let mut other = one;
            (other.mass[2], other.number[2], other.rime, other.rime_volume) = (qb, b[1][i], b[2][i], b[3][i]);
            for (cell, part) in [(&mut one, share), (&mut other, 1.0 - share)] {
                cell.mass[0] *= part;
                cell.number[0] *= part;
            }
            add(run(one, None, &mut scan)?);
            if other.mass.iter().any(|q| *q > 0.0) {
                add(run(other, None, &mut scan)?);
            }
        } else {
            let shape = if three_moment && one.mass[2] * density > 1.0e-14 && one.number[2] > 0.0 {
                let p = c.p3.as_ref().expect("checked");
                let moment = p.moment6.as_ref().expect("checked")[i] / one.number[2];
                let rime = (one.rime / one.mass[2]).clamp(0.0, 1.0);
                let rime_density = (one.rime / one.rime_volume.max(1.0e-30)).clamp(50.0, 900.0);
                p3shape::solve(finite::IceLaw::new(rime, rime_density), one.mass[2] / one.number[2], moment * moment)
            } else {
                None
            };
            add(run(one, shape, &mut scan)?);
        }
        Ok((sum, scan.diameter(), error, light))
    };
    let cells: Vec<_> = (0..n).into_par_iter().with_min_len(256).map(cell).collect::<std::result::Result<_, String>>().map_err(fail)?;
    let mass_error = cells.par_iter().map(|c| c.2).reduce(|| 0.0, f32::max);
    let light = cells.par_iter().map(|c| c.3).reduce(|| 0.0, f32::max);
    let hail = match hail_species {
        Some(_) => Ok(cells.par_iter().map(|c| c.1).collect()),
        None => Err(no_hail(m.scheme, &microphysics)),
    };
    Ok(Volume {
        moments: cells.into_par_iter().map(|c| c.0).collect(),
        hail,
        refused: None,
        operator: "finite-particle",
        description: format!(
            "finite-particle T-matrix moments ({}) at {} mm, horizontal incidence, over the size distributions of microphysics {} ({microphysics}){}",
            finite::MODEL_ID,
            table.wavelength_mm,
            m.scheme,
            if three_moment { "; ice distribution width from the predicted sixth moment" } else { "" }
        ),
        wavelength_mm: table.wavelength_mm,
        mass_error,
        light_mass_fraction: light,
        microphysics,
    })
}

/// No scattering at all, and why: the caller has the model's own reflectivity.
pub fn none(c: &Columns, scheme: i32, why: &str) -> Volume {
    Volume {
        moments: vec![[f32::NAN; 5]; c.pressure.len()],
        hail: Err(why.to_owned()),
        refused: Some(why.to_owned()),
        operator: "none",
        description: format!("none: {why}"),
        // REFL_10CM's.
        wavelength_mm: 100.0,
        mass_error: 0.0,
        light_mass_fraction: 0.0,
        microphysics: scheme_name(scheme, &c.present),
    }
}

/// Whether the file's species say which ice is snow, graupel or hail.  P3's
/// ice needs the rime of every category; ISHMAEL's three are none of them.
pub fn species(c: &Columns, scheme: i32) -> std::result::Result<(), String> {
    let profile = bulk::detect_scheme(Some(scheme), &c.present);
    let rimed = (50..=53).contains(&scheme) && c.p3.as_ref().is_some_and(|p| scheme != 52 || p.second.is_some());
    if rimed || profile.capability != bulk::MicrophysicsCapability::Unsupported {
        return Ok(());
    }
    Err(format!(
        "nothing in this history tells snow, graupel and hail apart in the ice of microphysics {scheme} ({})",
        scheme_name(scheme, &c.present)
    ))
}

fn no_hail(scheme: i32, name: &str) -> String {
    format!(
        "microphysics {scheme} ({name}) has no predicted hail size distribution this operator reads (Milbrandt-Yau 9, NSSL 18 and P3 50 to 53 have), so a hail diameter on model levels would be invented"
    )
}

fn bulk_volume(m: &Meta, c: &Columns, microphysics: String) -> Result<Volume> {
    use bulk::HydrometeorKind as Kind;
    let profile = bulk::detect_scheme(Some(m.scheme), &c.present);
    let kinds = [Kind::Rain, Kind::Snow, Kind::CloudIce, Kind::Graupel, Kind::Hail];
    let moments: Vec<Moments> = (0..c.pressure.len())
        .into_par_iter()
        .with_min_len(1024)
        .map(|i| {
            let density = bulk::air_density(c.pressure[i], c.temperature[i] as f32, c.vapor[i]);
            if !c.temperature[i].is_finite() || density <= 0.0 {
                return [f32::NAN; 5];
            }
            let mut sum = bulk::PolarAccumulator::default();
            let mut add = |kind, q: f32, number: Option<f32>, volume: Option<f32>| {
                if q.is_finite() && q > 0.0 {
                    let input = bulk::BulkSpeciesInput {
                        kind,
                        q_kgkg: q,
                        number_per_kg: number,
                        volume_m3_per_kg: volume,
                        temperature_k: c.temperature[i] as f32,
                        air_density_kgm3: density,
                    };
                    sum.add(1.0, bulk::bulk_sband_contribution(input, &profile));
                }
            };
            if let Some(q) = &c.cloud {
                add(Kind::CloudWater, q[i], None, None);
            }
            for s in 0..5 {
                if let Some(q) = &c.mass[s] {
                    let volume = if s >= 3 { c.volume[s - 3].as_ref().map(|v| v[i]) } else { None };
                    add(kinds[s], q[i], c.number[s].as_ref().map(|v| v[i]), volume);
                }
            }
            let s = sum.finalize();
            [s.zh, s.zv, s.cov_re, s.cov_im, s.kdp_deg_km]
        })
        .collect();
    Ok(Volume {
        moments,
        hail: Err(no_hail(m.scheme, &microphysics)),
        refused: None,
        operator: "bulk",
        description: format!(
            "bulk S-band Rayleigh moments ({}) of microphysics {} ({microphysics}, {:?}); an approximation of particle shape and melting, not a T-matrix solution",
            bulk::bulk_sband_model_id(),
            m.scheme,
            profile.capability
        ),
        wavelength_mm: 107.068_735,
        mass_error: 0.0,
        light_mass_fraction: 0.0,
        microphysics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn present(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn each_scheme_gets_its_operator_or_a_refusal_that_names_it() {
        let full = present(&["QRAIN", "QNRAIN", "QSNOW", "QNSNOW", "QGRAUP", "QNGRAUPEL", "QICE", "QNICE"]);
        for mp in [8, 9, 18, 28, 50, 51, 52, 53] {
            assert!(matches!(choose(mp, "S", "auto", &full), Choice::Finite { .. }), "{mp}");
        }
        for mp in [2, 6, 10, 16, 38] {
            assert_eq!(choose(mp, "S", "auto", &full), Choice::Bulk, "{mp}");
            let Choice::Refused(why) = choose(mp, "C", "auto", &full) else { panic!("{mp}") };
            assert!(why.contains(&format!("microphysics {mp} ")), "{why}");
        }
        // ISHMAEL's free-shape ice fits neither operator.
        let Choice::Refused(why) = choose(55, "S", "auto", &full) else { panic!() };
        assert!(why.contains("ISHMAEL"), "{why}");
        // P3 must never be relabelled into bulk species.
        assert!(matches!(choose(50, "S", "bulk", &full), Choice::Refused(_)));
        assert_eq!(choose(8, "S", "bulk", &full), Choice::Bulk);
    }

    /// The operator's own crate cannot run its tests inside this workspace, so
    /// its P3 shape rule is held here: a dry, fully rimed core is hail to a
    /// radar (ZDR near 0 dB) and unrimed ice keeps its crystals' positive ZDR.
    #[test]
    fn rimed_p3_ice_has_the_zdr_of_hail_and_unrimed_ice_of_crystals() {
        let hail = finite::Cell { mass: [0.0, 0.0, 0.004, 0.0, 0.0], number: [0.0, 0.0, 100.0, 0.0, 0.0], rime: 0.004, rime_volume: 4.5e-6, density: 0.6, temperature: 255.0, ..Default::default() };
        let crystals = finite::Cell { mass: [0.0, 0.0, 5.0e-4, 0.0, 0.0], number: [0.0, 0.0, 2.0e5, 0.0, 0.0], rime: 0.0, rime_volume: 0.0, ..hail };
        for table in [finite::horizon_table_s().unwrap(), finite::table("C").unwrap(), finite::table("X").unwrap()] {
            let zdr = |cell| {
                let m = finite::integrate(table, cell, 50, finite::p3_table()).unwrap().moments[0];
                10.0 * (m.zh / m.zv).log10()
            };
            assert!(zdr(hail).abs() < 0.5, "{} mm: {}", table.wavelength_mm, zdr(hail));
            assert!(zdr(crystals) > 0.1, "{} mm: {}", table.wavelength_mm, zdr(crystals));
        }
    }

    /// The narrow distributions P3 gives its largest stones keep their mass:
    /// D^mu underflows in float32 unless it is taken about its peak.
    #[test]
    fn a_narrow_p3_distribution_keeps_its_mass() {
        let cell = finite::Cell { mass: [0.0, 0.0, 2.354e-6, 0.0, 0.0], number: [0.0, 0.0, 7.839e-4, 0.0, 0.0], rime: 2.3536e-6, rime_volume: 2.615e-9, density: 1.05, temperature: 265.0, ..Default::default() };
        let mut scan = HailScan::new();
        let s = finite::integrate_observed(finite::horizon_table_s().unwrap(), cell, 50, finite::p3_table(), None, &mut |_, d, n, r| scan.bin(d, n, r)).unwrap();
        scan.end();
        assert!(s.mass_error < 1.0e-3, "{}", s.mass_error);
        assert!((0.015..0.02).contains(&scan.diameter()), "{}", scan.diameter());
    }

    /// Centimetre flakes of a few kg m-3 scatter by their mass: within 1.5 dB
    /// of the Rayleigh sum over the same bins, where the table's lightest row
    /// (25 kg m-3) read more than 10 dB above it.
    #[test]
    fn flakes_lighter_than_the_tables_scatter_by_their_mass() {
        let cell = finite::Cell { mass: [0.0, 0.0, 1.0e-4, 0.0, 0.0], number: [0.0, 0.0, 300.0, 0.0, 0.0], rime: 0.0, rime_volume: 0.0, density: 0.7, temperature: 255.0, ..Default::default() };
        let mut rayleigh = 0.0f64;
        let s = finite::integrate_observed(finite::horizon_table_s().unwrap(), cell, 50, finite::p3_table(), None, &mut |_, d, n, r| {
            let d = f64::from(d);
            rayleigh += 0.176 / 0.93 * f64::from(n) * (f64::from(r) / 917.0 * d * d * d).powi(2) * 1.0e18;
        })
        .unwrap();
        let excess = 10.0 * (f64::from(s.moments[0].zh) / rayleigh).log10();
        assert!(excess.abs() < 1.5, "{excess} dB from {rayleigh}");
        assert_eq!(s.light_mass_fraction, 0.0);
    }

    /// Rain sits on the tables' heaviest row and is not light ice; Thompson's
    /// centimetre flakes (m = 0.069 D^2) are.
    #[test]
    fn the_share_of_light_ice_counts_light_ice_alone() {
        let light = |mass, temperature| {
            let cell = finite::Cell { mass, number: [4000.0, 0.0, 0.0, 0.0, 0.0], density: 1.1, temperature, ..Default::default() };
            finite::integrate(finite::horizon_table_s().unwrap(), cell, 8, &[]).unwrap().light_mass_fraction
        };
        assert_eq!(light([0.004, 0.0, 0.0, 0.0, 0.0], 295.0), 0.0);
        let snow = light([0.0, 0.002, 0.0, 0.0, 0.0], 270.0);
        assert!((0.01..1.0).contains(&snow), "{snow}");
    }

    /// The horizon table gives what the full operator gives at 0 degrees for
    /// the bands that carry both, and the S table behaves as S band does.
    #[test]
    fn heavy_rain_at_s_band_has_the_published_signature() {
        let cell = finite::Cell { mass: [0.004, 0.0, 0.0, 0.0, 0.0], number: [4000.0, 0.0, 0.0, 0.0, 0.0], density: 1.1, temperature: 295.0, ..Default::default() };
        let s = finite::integrate_observed(finite::horizon_table_s().unwrap(), cell, 8, &[], None, &mut |_, _, _, _| {}).unwrap().moments[0];
        let x = finite::integrate(finite::table("X").unwrap(), cell, 8, &[]).unwrap().moments[0];
        let zdr = 10.0 * (s.zh / s.zv).log10();
        let rho = s.cov_re.hypot(s.cov_im) / (s.zh * s.zv).sqrt();
        assert!((45.0..60.0).contains(&(10.0 * s.zh.log10())), "{}", 10.0 * s.zh.log10());
        assert!((1.0..4.5).contains(&zdr), "{zdr}");
        assert!((0.96..=1.0).contains(&rho), "{rho}");
        assert!(s.kdp_deg_km > 0.5);
        // Kdp goes as 1/wavelength: X band is about three times S band.
        let ratio = x.kdp_deg_km / s.kdp_deg_km;
        assert!((2.0..4.5).contains(&ratio), "{ratio}");
    }
}
