//! The air of a start or an edge file from a source with few levels.
//!
//! ECMWF's AIFS and IFS files and DWD's ICON files give the lowest three kilometres on 4 to 7 pressure levels, and the
//! 2 m temperature, 2 m vapour, 10 m wind and ground pressure beside them. Case 7 and case 9 read those ground values
//! and drop them, and draw straight lines in height from level to level. Three things go wrong (23 Dec 2026):
//!
//! * the air at the ground comes from a level under it: western valleys start 6 to 11 C too warm on winter dawns,
//!   summer afternoons 1.3 to 1.6 g/kg too dry, and the lowest layer 2 to 3 m/s too windy at night;
//! * vapour falls off with height as a curve and the line lies above it: 7 % too much at 2 to 3 km, and 6 to 9 % of the
//!   cold layers start above 105 % over ice;
//! * the logarithm of pressure bends too: 0.3 to 0.7 hPa too low over ground at 1,600 to 2,700 m, where 850 and 700 hPa
//!   are the nearest levels. The temperature the program draws between them says how much; the source's own ground
//!   pressure says whether the air beside its ground follows that. It is never a point of the profile: PSFC and SOILHGT
//!   of some hourly files belong to two grounds up to 60 m apart, and as a point they put 6 hPa of noise into a start.
//!
//! With 25 hPa between levels (GFS, ERA5, HRRR's own layers) none of this shows and nothing here runs
//! ([`few_levels`]). The steps are rows of [`crate::corrections`]; the start and its edge files take the same ones.

use crate::corrections::Corrections;
use crate::init::vinterp::{vertical_interp, Extrap, SURFACE_LEVEL_TAG};

/// The lowest three kilometres, by pressure (Pa), and the most levels a source with "few" has there:
/// AIFS and IFS 4, ICON-D2 5, ICON 7; GFS and GEFS 9, ICON-EU 11, ERA5 12.
const LOW_AIR: f32 = 70_000.0;
const MOST_LEVELS: usize = 7;

/// How far up the ground's own value reaches, in m for a factor e: colder than the levels say, warmer, vapour, wind.
const COLDER: f32 = 60.0;
const WARMER: f32 = 40.0;
const VAPOUR: f32 = 60.0;
const WIND: f32 = 60.0;
/// The part of the 2 m departure that is laid on: the lowest layer's middle is at 9 m, and part of the step between
/// 2 m and 9 m is in the real air too (HRRR's points on six hours: 60 to 80 % is nearest).
const SHARE: f32 = 0.8;
/// Ground above the source's stands out of its cold pool: colder air and wind fade by e in this many m of hill.
const HILL: f32 = 400.0;
/// The 10 m wind is used where the two grounds are close: in full up to 100 m apart, not at all from 200 m.
const SAME_GROUND: (f32, f32) = (100.0, 200.0);
/// Above this many times the reach nothing is touched.
const REACH: f32 = 10.0;
/// Vapour and pressure keep the straight line where the upper of two levels is above this pressure (Pa).
const DRY_AIR: f32 = 10_000.0;

/// Whether the file is on pressure levels and has few of them near the ground.
pub fn few_levels(levels: &[f32], isobaric: bool) -> bool {
    isobaric && levels.iter().filter(|&&p| p != SURFACE_LEVEL_TAG && p >= LOW_AIR).count() <= MOST_LEVELS
}

/// ECMWF's saturation vapour pressure (Pa; IFS documentation, part IV, chapter 12): over water from 273.16 K, over ice
/// to 250.16 K, both between.
fn saturation(t: f32) -> f32 {
    let share = ((t - 250.16) / 23.0).clamp(0.0, 1.0);
    let water = 611.21 * (17.502 * (t - 273.16) / (t - 32.19)).exp();
    let ice = 611.21 * (22.587 * (t - 273.16) / (t + 0.7)).exp();
    share * share * water + (1.0 - share * share) * ice
}

/// The mixing ratio (kg per kg of dry air) of vapour at the pressure `e` in air of the pressure `p`.
fn mixing(e: f32, p: f32) -> f32 {
    const EPS: f32 = 287.0597 / 461.525;
    let e = e.min(0.5 * p);
    EPS * e / (p - e)
}

/// The saturation mixing ratio at `t` and `p`, over ice where it is cold.
fn saturated(t: f32, p: f32) -> f32 {
    mixing(saturation(t), p)
}

/// The specific humidity of air saturated over water, which is what a 2 m dew point is measured against.
fn full_of_vapour(t: f32, p: f32) -> f32 {
    let r = mixing(611.21 * (17.502 * (t - 273.16) / (t - 32.19)).exp(), p);
    r / (1.0 + r)
}

/// One column of the source, sorted upward, without its ground entry. `q` is specific humidity, `lnp` ln(Pa).
pub struct Levels<'a> {
    pub z: &'a [f32],
    pub t: &'a [f32],
    pub q: &'a [f32],
    pub lnp: &'a [f32],
}

/// What the source says at its own ground: the ground's height (m), its pressure (ln Pa), the air at 2 m.
#[derive(Clone, Copy, Debug)]
pub struct Ground {
    pub height: f32,
    pub lnp: f32,
    pub t2: f32,
    pub q2: f32,
}

fn at(target: f32, z: &[f32], values: &[f32], below: Extrap) -> f32 {
    // Above the top the original refuses under `lapse-rate`; its own temperature step has refused before this runs.
    vertical_interp(target, z, values, below).unwrap_or(values[values.len() - 1])
}

impl Levels<'_> {
    /// Specific humidity at `target`, where the air has the temperature `t`: relative humidity runs straight between
    /// two levels, and vapour is what that air then holds. Outside the levels the end value is held, as in the original.
    pub fn humidity(&self, target: f32, t: f32) -> f32 {
        let (z, n) = (self.z, self.z.len());
        let q = |k: usize| self.q[k].max(0.0);
        if target < z[0] {
            return q(0);
        }
        let Some(k) = (0..n - 1).find(|&k| target >= z[k] && target < z[k + 1]) else {
            return q(n - 1);
        };
        let up = (target - z[k]) / (z[k + 1] - z[k]);
        let p = |k: usize| self.lnp[k].exp();
        if p(k + 1) < DRY_AIR {
            return (1.0 - up) * q(k) + up * q(k + 1);
        }
        let part = |k: usize| q(k) / (1.0 - q(k)) / saturated(self.t[k], p(k));
        let here = ((1.0 - up) * self.lnp[k] + up * self.lnp[k + 1]).exp();
        let r = ((1.0 - up) * part(k) + up * part(k + 1)) * saturated(t, here);
        r / (1.0 + r)
    }

    /// How far ln(p) at `target` lies from the line between the levels `k` and `k + 1`, by the weight of air whose
    /// virtual temperature runs straight between them.
    fn bend(&self, k: usize, target: f32) -> f32 {
        let warm = |k: usize| self.t[k] * (1.0 + 0.608 * self.q[k].max(0.0));
        let up = (target - self.z[k]) / (self.z[k + 1] - self.z[k]);
        let whole = (warm(k + 1) - warm(k)) / warm(k);
        if whole.abs() < 1.0e-3 {
            return 0.0;
        }
        (self.lnp[k + 1] - self.lnp[k]) * ((whole * up).ln_1p() / whole.ln_1p() - up)
    }

    /// What `target` gains in ln(p) over the straight line. In the layer that holds the source's ground the ground's own
    /// pressure decides how much of the bend is there, from none to all of it (hot dry air over high ground has none).
    pub fn pressure_step(&self, target: f32, ground: &Ground) -> f32 {
        let layer = |z: f32| (0..self.z.len() - 1).find(|&k| z >= self.z[k] && z < self.z[k + 1]);
        let Some(k) = layer(target).filter(|&k| self.lnp[k + 1] >= DRY_AIR.ln()) else {
            return 0.0;
        };
        let mut share = 1.0;
        if layer(ground.height) == Some(k) {
            let whole = self.bend(k, ground.height);
            if whole.abs() > 1.0e-5 {
                share = ((ground.lnp - at(ground.height, self.z, self.lnp, Extrap::Linear)) / whole).clamp(0.0, 1.0);
            }
        }
        share * self.bend(k, target)
    }
}

/// One model column: the heights of its level faces and the air case 7 or case 9 has given its layers. `q` is specific
/// humidity, `p` in Pa.
pub struct Layers<'a> {
    pub faces: &'a [f32],
    pub t: &'a mut [f32],
    pub q: &'a mut [f32],
    pub p: &'a mut [f32],
}

/// Give a model column the steps `wanted` asks for. `below` is the program's own rule for temperature under the levels.
pub fn repair(wanted: &Corrections, levels: &Levels, ground: &Ground, below: Extrap, air: &mut Layers) {
    let middle = |k: usize| 0.5 * (air.faces[k] + air.faces[k + 1]);
    if wanted.ground_pressure {
        for k in 0..air.p.len() {
            air.p[k] *= levels.pressure_step(middle(k), ground).exp();
        }
    }
    if wanted.level_humidity {
        for k in 0..air.q.len() {
            air.q[k] = levels.humidity(middle(k), air.t[k]);
        }
    }
    if !wanted.ground_air {
        return;
    }
    let (two, foot) = (ground.height + 2.0, air.faces[0]);
    let t_there = at(two, levels.z, levels.t, below);
    let q_there = if wanted.level_humidity { levels.humidity(two, t_there) }
        else { at(two, levels.z, levels.q, Extrap::Constant).max(0.0) };
    let (mut warmth, vapour) = (SHARE * (ground.t2 - t_there), SHARE * (ground.q2 - q_there));
    if warmth < 0.0 {
        warmth *= fade(foot - ground.height);
    }
    let reach = if warmth < 0.0 { COLDER } else { WARMER };
    for k in 0..air.t.len() {
        let height = (middle(k) - foot).max(0.0);
        if height > REACH * VAPOUR {
            break;
        }
        // The step fills no layer beyond saturation; one the levels have beyond it keeps what they give.
        let (t, q, p) = (air.t[k], air.q[k], air.p[k]);
        air.t[k] = t + warmth * (-height / reach).exp();
        let most = if q <= full_of_vapour(t, p) { full_of_vapour(air.t[k], p) } else { q };
        air.q[k] = (q + vapour * (-height / VAPOUR).exp()).min(most).max(1.0e-7);
    }
}

fn fade(hill: f32) -> f32 {
    (-hill.max(0.0) / HILL).exp()
}

/// Lay the source's 10 m wind across an edge (`wind`) along the model's ground. `z` and `across` are the source's levels
/// at the edge, sorted upward without the ground entry; `middles` the heights of the edge's layers; `foot` and `ground`
/// the model's and the source's ground there.
pub fn lay_wind(wind: f32, z: &[f32], across: &[f32], ground: f32, foot: f32, middles: &[f32], u: &mut [f32]) {
    let apart = (foot - ground).abs();
    let near = ((SAME_GROUND.1 - apart) / (SAME_GROUND.1 - SAME_GROUND.0)).clamp(0.0, 1.0);
    if near == 0.0 {
        return;
    }
    let step = near * fade(foot - ground) * (wind - at(ground + 10.0, z, across, Extrap::Constant));
    for (u, &middle) in u.iter_mut().zip(middles) {
        let height = (middle - foot - 10.0).max(0.0);
        if height > REACH * WIND {
            break;
        }
        *u += step * (-height / WIND).exp();
    }
}

/// The receipt of the three steps for one file.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Receipt {
    pub applied: bool,
    /// Why nothing ran, or empty.
    pub reason: String,
    pub levels_to_700_hpa: usize,
    /// `specific` or `relative`: what the file gives its vapour as.
    pub humidity: String,
    /// Mean change of the lowest layer: K, g/kg, hPa.
    pub lowest_layer_mean_change: [f32; 3],
}

/// The source's columns under the model's cells, `[cell][slot]`, a slot for each entry of `levels` (Pa; the ground has
/// the tag 200100), and its ground there. `t2`, `q2` in the ground's slot are the 2 m values.
pub struct Source<'a> {
    pub levels: &'a [f32],
    pub isobaric: bool,
    pub z: &'a [Vec<f32>],
    pub t: &'a [Vec<f32>],
    pub sh: &'a [Vec<f32>],
    pub rh: &'a [Vec<f32>],
    pub p: &'a [Vec<f32>],
    pub ground_height: &'a [f32],
    pub ground_pressure: &'a [f32],
    /// The file has the height of the ground (`SOILHGT`) and the pressure there (`PSFC`).
    pub ground: bool,
}

impl Source<'_> {
    /// Why the steps do not run on this file, or None.
    pub fn refusal(&self) -> Option<&'static str> {
        if !few_levels(self.levels, self.isobaric) {
            Some("the source has levels enough near the ground")
        } else if !self.levels.contains(&SURFACE_LEVEL_TAG) {
            Some("the file has no 2 m values")
        } else if !self.ground {
            Some("the file lacks the source's ground height or its surface pressure")
        } else {
            None
        }
    }

    /// The slots of the levels, lowest first, at one cell.
    fn upward(&self, z: impl Fn(usize) -> f32) -> Vec<usize> {
        let mut slots: Vec<usize> = (0..self.levels.len()).filter(|&k| self.levels[k] != SURFACE_LEVEL_TAG).collect();
        slots.sort_by(|&a, &b| z(a).total_cmp(&z(b)));
        slots
    }
}

/// Whether an intermediate file has the ground's height and pressure.
pub fn has_ground<'a>(fields: impl Iterator<Item = &'a str> + Clone) -> bool {
    ["SOILHGT", "PSFC"].iter().all(|name| fields.clone().any(|field| field == *name))
}

/// The three steps on every cell of a start or an edge file, after the program's own interpolation has filled the model's
/// layers. `specific`: the program makes vapour from specific humidity, else from relative humidity over water.
#[allow(clippy::too_many_arguments)]
pub fn repair_cells(wanted: &Corrections, source: &Source, specific: bool, below: Extrap, zgrid: &[Vec<f32>],
    t: &mut [Vec<f32>], rh: &mut [Vec<f32>], sh: &mut [Vec<f32>], p: &mut [Vec<f32>]) -> Receipt
{
    use crate::init::dynamics::{diagnose_q2, rslf};
    use rayon::prelude::*;
    let low = source.levels.iter().filter(|&&p| p != SURFACE_LEVEL_TAG && p >= LOW_AIR).count();
    let mut receipt = Receipt { levels_to_700_hpa: low, ..Default::default() };
    if let Some(reason) = source.refusal() {
        receipt.reason = reason.to_string();
        return receipt;
    }
    let two = source.levels.iter().position(|&level| level == SURFACE_LEVEL_TAG).expect("refusal() looked for it");
    let of = |r: f32| r / (1.0 + r);
    // Relative humidity already runs straight between the levels of a file that gives it.
    let wanted = Corrections { level_humidity: wanted.level_humidity && specific, ..*wanted };
    let changes = (t, rh, sh, p).into_par_iter().enumerate().map(|(c, (t, rh, sh, p))| {
        let slots = source.upward(|k| source.z[c][k]);
        let pick = |field: &[Vec<f32>]| -> Vec<f32> { slots.iter().map(|&k| field[c][k]).collect() };
        let (z, levels_t, pressure) = (pick(source.z), pick(source.t), pick(source.p));
        let q = if specific { pick(source.sh) } else {
            pick(source.rh).iter().zip(&levels_t).zip(&pressure).map(|((&rh, &t), &p)| of(0.01 * rslf(p, t) * rh)).collect()
        };
        let lnp: Vec<f32> = pressure.iter().map(|p| p.ln()).collect();
        let ground = Ground {
            height: source.ground_height[c],
            lnp: source.ground_pressure[c].ln(),
            t2: source.t[c][two],
            q2: if specific && source.sh[c][two] > 0.0 { source.sh[c][two] }
                else { of(diagnose_q2(source.t[c][two], source.ground_pressure[c], source.rh[c][two])) },
        };
        let mut humid = if specific { std::mem::take(sh) } else {
            rh.iter().zip(t.iter()).zip(p.iter()).map(|((&rh, &t), &p)| of(0.01 * rslf(p, t) * rh)).collect()
        };
        let before = (t[0], humid[0], p[0], humid.clone());
        let levels = Levels { z: &z, t: &levels_t, q: &q, lnp: &lnp };
        repair(&wanted, &levels, &ground, below, &mut Layers { faces: &zgrid[c], t, q: &mut humid, p });
        let change = [t[0] - before.0, 1000.0 * (humid[0] - before.1), 0.01 * (p[0] - before.2)];
        // A file can carry both; the one the program does not read follows where it is there at all.
        for k in 0..humid.len() {
            if humid[k] == before.3[k] || (specific && rh[k] == 0.0) { continue; }
            rh[k] = 100.0 * humid[k] / (1.0 - humid[k]) / rslf(p[k], t[k]);
        }
        if specific {
            *sh = humid;
        }
        change
    }).reduce(|| [0.0f32; 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    receipt.applied = true;
    receipt.humidity = if specific { "specific" } else { "relative" }.to_string();
    receipt.lowest_layer_mean_change = changes.map(|sum| sum / zgrid.len().max(1) as f32);
    receipt
}

/// Whether an intermediate file has the 10 m wind: `(field, level)` of its slabs.
pub fn has_ten_metre_wind<'a>(slabs: impl Iterator<Item = (&'a str, f32)> + Clone) -> bool {
    ["UU", "VV"].iter().all(|name| slabs.clone().any(|(field, level)| field == *name && level == SURFACE_LEVEL_TAG))
}

/// The 10 m wind across an edge from the cells beside it. A start has it at the cells alone (`u10`, `v10`): the edge's own
/// column holds nothing in the ground's slot.
pub fn ten_metre_across(angle: f32, owners: &[usize; 2], u10: &[f32], v10: &[f32]) -> f32 {
    let cells = owners.iter().filter(|&&c| c >= 1 && c <= u10.len()).map(|c| c - 1);
    let (sum, n) = cells.fold((0.0f32, 0.0f32), |(sum, n), c| (sum + u10[c] * angle.cos() + v10[c] * angle.sin(), n + 1.0));
    sum / n.max(1.0)
}

/// The 10 m wind on every edge, after the program's own interpolation has filled the edge's layers (`u`). `across` is the
/// source's wind across an edge by slot, `ten` its 10 m wind across it.
pub fn lay_winds(source: &Source, across: impl Fn(usize, usize) -> f32 + Sync, ten: impl Fn(usize) -> f32 + Sync,
    owners: &[[usize; 2]], zgrid: &[Vec<f32>], u: &mut [Vec<f32>])
{
    use rayon::prelude::*;
    if source.refusal().is_some() {
        return;
    }
    u.par_iter_mut().enumerate().for_each(|(e, u)| {
        // An edge on the rim of a region has one cell, and its heights are that cell's.
        let cells: Vec<usize> = owners[e].iter().filter(|&&c| c >= 1 && c <= zgrid.len()).map(|c| c - 1).collect();
        let Some(share) = (!cells.is_empty()).then(|| 1.0 / cells.len() as f32) else { return };
        let mean = |value: &dyn Fn(usize) -> f32| share * cells.iter().map(|&c| value(c)).sum::<f32>();
        let slots = source.upward(|k| mean(&|c| source.z[c][k]));
        let z: Vec<f32> = slots.iter().map(|&k| mean(&|c| source.z[c][k])).collect();
        let wind: Vec<f32> = slots.iter().map(|&k| across(e, k)).collect();
        let middles: Vec<f32> = (0..u.len()).map(|k| mean(&|c| 0.5 * (zgrid[c][k] + zgrid[c][k + 1]))).collect();
        lay_wind(ten(e), &z, &wind, mean(&|c| source.ground_height[c]), mean(&|c| zgrid[c][0]), &middles, u);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The levels of an ECMWF file (hPa) and the ground.
    const TABLE: [f32; 6] = [100_000.0, 92_500.0, 85_000.0, 70_000.0, 50_000.0, SURFACE_LEVEL_TAG];

    /// Real air: 25 C at sea level, 6.5 K/km, relative humidity 70 per cent, pressure by the hydrostatic law.
    fn temperature(z: f32) -> f32 { 298.0 - 0.0065 * z }
    fn pressure(z: f32) -> f32 { 101_325.0 * (temperature(z) / 298.0).powf(9.80616 / (287.0 * 0.0065)) }
    fn vapour(z: f32) -> f32 { let r = 0.7 * saturated(temperature(z), pressure(z)); r / (1.0 + r) }
    fn height(p: f32) -> f32 { (298.0 / 0.0065) * (1.0 - (p / 101_325.0).powf(287.0 * 0.0065 / 9.80616)) }

    /// One model column on ground `foot`, filled as the program fills it (straight lines), over a source whose ground is
    /// `ground` with its 2 m air changed by `(dt, dq)` and a 10 m wind.
    struct Case { zgrid: Vec<Vec<f32>>, t: Vec<Vec<f32>>, sh: Vec<Vec<f32>>, rh: Vec<Vec<f32>>, p: Vec<Vec<f32>> }

    fn filled(foot: f32) -> Case {
        let faces: Vec<f32> = [0.0f32, 18.0, 45.0, 90.0, 160.0, 260.0, 400.0, 600.0, 900.0, 1300.0, 1900.0, 2700.0]
            .iter().map(|h| foot + h).collect();
        let z: Vec<f32> = TABLE[..5].iter().map(|&p| height(p)).collect();
        let line = |values: Vec<f32>, extrap: Extrap| -> Vec<f32> {
            faces.windows(2).map(|f| vertical_interp(0.5 * (f[0] + f[1]), &z, &values, extrap).unwrap()).collect()
        };
        let t = line(z.iter().map(|&z| temperature(z)).collect(), Extrap::LapseRate);
        let sh = line(z.iter().map(|&z| vapour(z)).collect(), Extrap::Constant);
        let p = line(TABLE[..5].iter().map(|p| p.ln()).collect(), Extrap::Linear).iter().map(|v| v.exp()).collect();
        Case { zgrid: vec![faces.clone()], rh: vec![vec![0.0; t.len()]], t: vec![t], sh: vec![sh], p: vec![p] }
    }

    fn run(names: &str, foot: f32, ground: f32, (dt, dq): (f32, f32), levels: &[f32]) -> (Case, Case, Receipt) {
        let at = |of: &dyn Fn(f32) -> f32, two: f32| -> Vec<Vec<f32>> {
            vec![levels.iter().map(|&p| if p == SURFACE_LEVEL_TAG { two } else { of(height(p)) }).collect()]
        };
        let (z, t) = (at(&|z| z, 0.0), at(&temperature, temperature(ground + 2.0) + dt));
        let (sh, rh) = (at(&vapour, vapour(ground + 2.0) + dq), at(&|_| 0.0, 70.0));
        let p = vec![levels.iter().map(|&p| if p == SURFACE_LEVEL_TAG { pressure(ground) } else { p }).collect::<Vec<f32>>()];
        let source = Source { levels, isobaric: true, z: &z, t: &t, sh: &sh, rh: &rh, p: &p,
            ground_height: &[ground], ground_pressure: &[pressure(ground)], ground: true };
        let (before, mut after) = (filled(foot), filled(foot));
        let receipt = repair_cells(&Corrections::parse(names).unwrap(), &source, true, Extrap::LapseRate, &after.zgrid.clone(),
            &mut after.t, &mut after.rh, &mut after.sh, &mut after.p);
        (before, after, receipt)
    }

    fn middle(case: &Case, k: usize) -> f32 { 0.5 * (case.zgrid[0][k] + case.zgrid[0][k + 1]) }

    /// Over ground at 2,100 m, between 850 and 700 hPa, the straight line in ln p is 0.6 hPa under the air's pressure.
    #[test]
    fn the_sources_own_ground_holds_the_pressure_over_hills() {
        let (before, after, _) = run("ground_pressure", 2100.0, 2130.0, (0.0, 0.0), &TABLE);
        let right = pressure(middle(&before, 0));
        assert!(before.p[0][0] < right - 40.0, "{} for {right}", before.p[0][0]);
        assert!((after.p[0][0] - right).abs() < 6.0, "{} for {right}", after.p[0][0]);
        assert_eq!((after.t, after.sh), (before.t, before.sh));
    }

    /// Vapour between 850 and 700 hPa: the line has 5 per cent too much, relative humidity kept straight is right.
    #[test]
    fn the_air_between_two_levels_is_not_too_moist() {
        let (before, after, _) = run("level_humidity", 0.0, 0.0, (0.0, 0.0), &TABLE);
        let k = (0..11).find(|&k| (middle(&before, k) - 2300.0).abs() < 20.0).unwrap();
        let right = vapour(middle(&before, k));
        assert!(before.sh[0][k] > 1.02 * right, "{} for {right}", before.sh[0][k]);
        assert!((after.sh[0][k] / right - 1.0).abs() < 0.01, "{} for {right}", after.sh[0][k]);
        assert_eq!((after.t, after.p), (before.t, before.p));
    }

    #[test]
    fn a_cold_night_at_the_ground_reaches_the_valley_and_not_the_ridge_or_the_air_aloft() {
        let change = |foot: f32| {
            let (before, after, receipt) = run("ground_air", foot, 300.0, (-8.0, 0.0), &TABLE);
            assert!(receipt.applied && receipt.humidity == "specific", "{receipt:?}");
            let change: Vec<f32> = after.t[0].iter().zip(&before.t[0]).map(|(a, b)| a - b).collect();
            assert_eq!(&change[8..], [0.0; 3], "above 600 m not one bit moves");
            change
        };
        let (valley, level, ridge) = (change(100.0), change(300.0), change(1100.0));
        assert!((level[0] + 8.0 * 0.8 * (-9.0f32 / 60.0).exp()).abs() < 0.05, "{level:?}");
        assert!((valley[0] - level[0]).abs() < 0.3, "lower ground is as cold: {valley:?}");
        assert!(ridge[0] > 0.2 * level[0], "800 m higher little is left: {ridge:?}");
        assert!(level.windows(2).all(|p| p[0] <= p[1]), "the cold thins out upward: {level:?}");
    }

    #[test]
    fn a_moist_afternoon_at_the_ground_adds_vapour_and_never_fog() {
        let (before, after, _) = run("ground_air", 0.0, 0.0, (1.0, 0.0015), &TABLE);
        let gained = 1000.0 * (after.sh[0][0] - before.sh[0][0]);
        // The levels hold the vapour of 1000 hPa, 115 m up, down to the ground; the source's own 2 m air has 1.92 g/kg more.
        let more = 1.5 + 1000.0 * (vapour(2.0) - vapour(height(100_000.0)));
        assert!((gained - more * SHARE * (-9.0f32 / VAPOUR).exp()).abs() < 0.01, "{gained} g/kg");
        let (_, wet, _) = run("ground_air", 0.0, 0.0, (-6.0, 0.02), &TABLE);
        for k in 0..wet.t[0].len() {
            assert!(wet.sh[0][k] <= 1.0001 * full_of_vapour(wet.t[0][k], wet.p[0][k]).max(before.sh[0][k]), "layer {k}");
        }
    }

    /// The ground's pressure is asked how much of the bend is there, and no more: a file whose PSFC belongs to a ground 26 m
    /// away moved a start by 3 hPa when it was taken as a point of the profile. Under the lowest level nothing moves.
    #[test]
    fn a_pressure_from_another_ground_moves_a_start_by_no_more_than_the_bend() {
        let levels = |f: &dyn Fn(f32) -> f32| TABLE[..5].iter().map(|&p| f(p)).collect::<Vec<f32>>();
        let (z, t, q, lnp) = (levels(&height), levels(&|p| temperature(height(p))), vec![0.0; 5], levels(&f32::ln));
        let air = Levels { z: &z, t: &t, q: &q, lnp: &lnp };
        let step = |target: f32, off: f32| air.pressure_step(target, &Ground { height: 2130.0, lnp: pressure(2130.0 + off).ln(), t2: 280.0, q2: 0.0 });
        let line = |target: f32| at(target, &z, &lnp, Extrap::Linear);
        let right = pressure(2100.0).ln() - line(2100.0);
        assert!(right > 5.0e-4 && (step(2100.0, 0.0) / right - 1.0).abs() < 0.03, "{} for {right}", step(2100.0, 0.0));
        assert!(step(2100.0, 26.0) == 0.0 && step(2100.0, -26.0) < 1.03 * right, "{} {}", step(2100.0, 26.0), step(2100.0, -26.0));
        assert!((step(700.0, 26.0) / (pressure(700.0).ln() - line(700.0)) - 1.0).abs() < 0.05, "another layer asks nothing of the ground");
        assert_eq!((step(z[0] - 80.0, 0.0), step(z[1], 0.0)), (0.0, 0.0));
    }

    #[test]
    fn a_source_with_many_levels_or_without_its_ground_is_left_alone() {
        let fine: Vec<f32> = (0..13).map(|k| 100_000.0 - 2500.0 * k as f32).chain([50_000.0, SURFACE_LEVEL_TAG]).collect();
        let (before, after, receipt) = run("ground_pressure,level_humidity,ground_air", 2100.0, 2130.0, (-5.0, 0.001), &fine);
        assert!(!receipt.applied && !receipt.reason.is_empty());
        assert_eq!((after.t, after.sh, after.p), (before.t, before.sh, before.p));
        assert!(few_levels(&TABLE, true) && !few_levels(&TABLE, false));
        assert!(!has_ground(["TT", "SOILHGT"].into_iter()) && has_ground(["PSFC", "TT", "SOILHGT"].into_iter()));
    }

    /// THE BREAKAGE THIS PREVENTS: a start keeps the 10 m wind at its cells, and read from the edges it was 0: every start
    /// over West Virginia began with 0.2 m/s in its lowest layer where the source has 1.3.
    #[test]
    fn a_start_takes_the_ten_metre_wind_from_its_cells() {
        let (u10, v10) = ([3.0f32, 5.0], [1.0f32, -1.0]);
        assert_eq!(ten_metre_across(0.0, &[1, 2], &u10, &v10), 4.0);
        assert!((ten_metre_across(std::f32::consts::FRAC_PI_2, &[1, 2], &u10, &v10)).abs() < 1.0e-6);
        assert_eq!(ten_metre_across(0.0, &[2, 0], &u10, &v10), 5.0, "the rim has one cell");
        let slabs = [("UU", SURFACE_LEVEL_TAG), ("VV", 85_000.0), ("VV", SURFACE_LEVEL_TAG)];
        assert!(has_ten_metre_wind(slabs.into_iter()) && !has_ten_metre_wind(slabs[..2].iter().copied()));
        let levels = [100_000.0f32, 85_000.0, SURFACE_LEVEL_TAG];
        let (z, t, none) = (vec![vec![120.0f32, 1500.0, 0.0]; 2], vec![vec![290.0f32, 282.0, 288.0]; 2], vec![vec![0.0f32; 3]; 2]);
        let source = Source { levels: &levels, isobaric: true, z: &z, t: &t, sh: &none, rh: &none, p: &none,
            ground_height: &[100.0, 100.0], ground_pressure: &[1.0e5, 1.0e5], ground: true };
        let zgrid = vec![vec![100.0f32, 118.0, 145.0, 900.0]; 2];
        let mut u = vec![vec![9.0f32, 9.0, 9.0]];
        lay_winds(&source, |_, k| if levels[k] == SURFACE_LEVEL_TAG { 0.0 } else { 9.0 },
            |e| ten_metre_across(0.0, &[[1usize, 2]][e], &u10, &v10), &[[1, 2]], &zgrid, &mut u);
        assert!((u[0][0] - 4.0).abs() < 0.01 && u[0][1] > u[0][0] && u[0][2] < 9.0, "{u:?}");
    }

    #[test]
    fn the_ten_metre_wind_is_laid_on_where_the_two_grounds_are_close() {
        let (z, across) = ([120.0f32, 800.0, 1500.0], [9.0f32, 12.0, 15.0]);
        let middles = [109.0f32, 135.0, 180.0, 300.0, 900.0];
        let laid = |foot: f32| {
            let mut u = [9.0f32, 9.1, 9.4, 9.9, 12.0];
            lay_wind(2.0, &z, &across, 100.0, foot, &middles.map(|m| m + foot - 100.0), &mut u);
            u
        };
        let u = laid(100.0);
        assert!((u[0] - 2.0).abs() < 0.01 && u[1] > u[0] && u[4] == 12.0, "{u:?}");
        assert_eq!(laid(350.0), [9.0, 9.1, 9.4, 9.9, 12.0], "another ground, another wind");
    }
}
