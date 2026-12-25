//! Cloud and rain of a source that publishes them for the whole column only (ECMWF's open data), put on a boundary
//! time's own layers.
//!
//! Without it such a source's regions had zero cloud and rain on every boundary time, while their start carried cloud.
//! The rule is the start's (gpuwm-hex `column_cloud.py`): a cell gets cloud where the source's cover is at least a
//! half, in its moistest layers, each at least 80 % saturated and within 15 % of the column's moistest one, the more the
//! moister and the more vapour they hold at saturation (by its square root), and those layers are brought to saturation,
//! without which the cloud evaporates in the first steps. With cover by height published, each height band is taken by
//! itself. Rain goes at one mixing ratio into the layers above 0 C from the top of the column's cloud down, snow into
//! the ones below 0 C.

use rayon::prelude::*;
use std::collections::BTreeMap;

/// The first-guess records read here: the column's amounts in kg/m2 and its covers, in part or in per cent.
pub const FIELDS: [&str; 10] = ["TCW", "TCWV", "TCLW", "TCIW", "TCRW", "TCSW", "TCC", "LCC", "MCC", "HCC"];
/// A cell gets cloud where the cover is at least this; with no cover published, where its cloud is at least the
/// second number, kg/m2.
const COVERED: f64 = 0.5;
const COVERED_AMOUNT: f64 = 0.05;
const SATURATED: f64 = 0.8;
const WITHIN: f64 = 0.15;
/// ECMWF's height bands by pressure over surface pressure: low above the first number, high below the second.
const BANDS: [f64; 2] = [0.8, 0.45];
/// Layers looked at: above the lowest 200 m, below the 150 hPa surface.
const LOWEST_M: f64 = 200.0;
const TOP_PA: f64 = 15000.0;
/// kg/kg. A layer takes no more cloud than MOST and no more rain or snow than MOST_FALLING.
const MOST: f64 = 5.0e-4;
const LEAST: f64 = 1.0e-5;
const MOST_FALLING: f64 = 5.0e-3;
const LEAST_FALLING: f64 = 1.0e-6;
const RD: f64 = 287.0;
const RV_OVER_RD: f64 = 1.61;
const GRAVITY: f64 = 9.80616;

/// What one boundary time took from its column amounts.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Receipt {
    pub read: Vec<String>,
    pub cells: usize,
    pub cells_given_cloud: usize,
    /// Mean over the cells, g/m2: the source's cloud, and what the layers could take of it.
    pub mean_cloud_source: f64,
    pub mean_cloud_placed: f64,
    pub mean_vapour_added: f64,
}

/// Mixing ratios flat `[cell][layer]`.
pub struct Placed {
    pub masses: BTreeMap<&'static str, Vec<f32>>,
    pub receipt: Receipt,
}

/// (saturation mixing ratio, liquid share): over water above 0 C, over ice below -20 C, shared between.
fn saturation(t: f64, p: f64) -> (f64, f64) {
    let liquid = ((t - 253.15) / 20.0).clamp(0.0, 1.0);
    let water = 611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp();
    let ice = 611.2 * (21.8745584 * (t - 273.16) / (t - 7.66)).exp();
    let vapour = (liquid * water + (1.0 - liquid) * ice).min(0.5 * p);
    (0.622 * vapour / (p - vapour), liquid)
}

/// One column's layers, the first at the ground.
struct Column<'a> {
    t: &'a [f64],
    p: &'a [f64],
    qv: &'a [f64],
    mass: &'a [f64],
    height: &'a [f64],
    surface: f64,
}

/// (cloud water, cloud ice, vapour) by layer. `amount` is water and ice together, or each; `cover` that of the whole
/// column, or of the low, middle and high band.
fn cloud(column: &Column, amount: &[f64], cover: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nz = column.t.len();
    let (held, liquid): (Vec<f64>, Vec<f64>) =
        column.t.iter().zip(column.p).map(|(&t, &p)| saturation(t, p)).unzip();
    let moist: Vec<f64> = (0..nz)
        .map(|k| {
            if column.height[k] > LOWEST_M && column.p[k] > TOP_PA { column.qv[k] / held[k] } else { 0.0 }
        })
        .collect();
    let band_of = |k: usize| {
        let level = column.p[k] / column.surface;
        if cover.len() == 1 || level > BANDS[0] {
            0
        } else if level > BANDS[1] {
            1
        } else {
            2
        }
    };
    let mut weight = vec![0.0f64; nz];
    let mut share = COVERED;
    for (band, &part) in cover.iter().enumerate() {
        share = share.max(part);
        if part < COVERED {
            continue;
        }
        let here = |k: usize| if band_of(k) == band && moist[k] >= SATURATED { moist[k] } else { 0.0 };
        let least = ((0..nz).map(here).fold(0.0, f64::max) - WITHIN).max(0.0);
        for (k, slot) in weight.iter_mut().enumerate() {
            if here(k) > least {
                // A layer at -45 C holds a fortieth of the vapour of one at 0 C, and its cloud is as much thinner. By
                // humidity alone a region's edges carried most of the column's water above 450 hPa as fine ice: a ring
                // of 162 W/m2 of outgoing longwave around a region of 198 (IFS over Iceland, 10 February 2026).
                *slot += (here(k) - least).powi(2) * held[k].sqrt() * column.mass[k];
            }
        }
    }
    let spread = |part: &[f64], total: f64| -> Vec<f64> {
        let sum = part.iter().sum::<f64>().max(1.0e-30);
        part.iter().zip(column.mass).map(|(w, m)| total / share * w / sum / m).collect()
    };
    let (water, ice): (Vec<f64>, Vec<f64>) = if let [together] = amount {
        spread(&weight, *together).iter().zip(&liquid).map(|(q, l)| (l * q, (1.0 - l) * q)).unzip()
    } else {
        let part = |wet: bool| -> Vec<f64> {
            weight.iter().zip(&liquid).map(|(w, l)| w * if wet { *l } else { 1.0 - l }).collect()
        };
        (spread(&part(true), amount[0]), spread(&part(false), amount[1]))
    };
    let keep: Vec<f64> = water
        .iter()
        .zip(&ice)
        .map(|(w, i)| if w + i > LEAST { (MOST / (w + i)).min(1.0) } else { 0.0 })
        .collect();
    let scaled = |part: &[f64]| part.iter().zip(&keep).map(|(q, k)| q * k).collect::<Vec<f64>>();
    let vapour =
        (0..nz).map(|k| if keep[k] > 0.0 { column.qv[k].max(held[k]) } else { column.qv[k] }).collect();
    (scaled(&water), scaled(&ice), vapour)
}

/// Rain or snow at one mixing ratio in the layers of its side of 0 C from the top of the cloud down, or in all of
/// them where the column could hold no cloud.
fn falling(column: &Column, path: f64, cloudy: &[bool], warm: bool) -> Vec<f64> {
    let nz = column.t.len();
    let side = |k: usize| (column.t[k] > 273.15) == warm;
    let top = cloudy.iter().rposition(|&c| c);
    let below = |k: usize| side(k) && top.is_some_and(|top| k <= top);
    let any = (0..nz).any(below);
    let chosen = |k: usize| if any { below(k) } else { side(k) };
    let mass: f64 = (0..nz).filter(|&k| chosen(k)).map(|k| column.mass[k]).sum();
    let ratio = path.max(0.0) / mass.max(1.0e-30);
    (0..nz).map(|k| if chosen(k) && ratio > LEAST_FALLING { ratio.min(MOST_FALLING) } else { 0.0 }).collect()
}

/// The column records `fields` (a value for every cell) as mixing ratios by layer, `qv` brought to saturation where
/// cloud was put. `None` when the source has no column amount. `t` in K, `p` in Pa and `qv` in kg/kg are the boundary
/// time's own columns, `[cell][layer]`, and `zgrid` their interfaces in m.
pub fn place(
    fields: &BTreeMap<&'static str, Vec<f32>>,
    zgrid: &[Vec<f32>],
    t: &[Vec<f32>],
    p: &[Vec<f32>],
    qv: &mut [Vec<f32>],
) -> Option<Placed> {
    let has = |names: &[&str]| names.iter().all(|name| fields.contains_key(name));
    let amount: &[&'static str] = if has(&["TCLW", "TCIW"]) {
        &["TCLW", "TCIW"]
    } else if has(&["TCW", "TCWV"]) {
        &["TCW", "TCWV"]
    } else {
        &[]
    };
    let cover: &[&'static str] = if has(&["LCC", "MCC", "HCC"]) {
        &["LCC", "MCC", "HCC"]
    } else if has(&["TCC"]) {
        &["TCC"]
    } else {
        &[]
    };
    let drops: Vec<(&'static str, &'static str, bool)> =
        [("TCRW", "qr", true), ("TCSW", "qs", false)].into_iter().filter(|(name, _, _)| has(&[*name])).collect();
    if amount.is_empty() && drops.is_empty() {
        return None;
    }
    // GRIB covers come in part (ECMWF) or in per cent (DWD, NCEP).
    let scale = if cover.iter().any(|name| fields[name].iter().any(|&v| v > 1.5)) { 0.01 } else { 1.0 };
    let nz = t.first().map_or(0, Vec::len);
    let names: Vec<&'static str> = (if amount.is_empty() { vec![] } else { vec!["qc", "qi"] })
        .into_iter()
        .chain(drops.iter().map(|(_, mass, _)| *mass))
        .collect();
    struct Cell {
        masses: Vec<Vec<f64>>,
        sums: [f64; 3],
    }
    let cells: Vec<Cell> = qv
        .par_iter_mut()
        .enumerate()
        .map(|(c, qv)| {
            let wide = |values: &[f32]| values.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>();
            let (t, p, q) = (wide(&t[c]), wide(&p[c]), wide(qv));
            let faces = &zgrid[c];
            let thick: Vec<f64> = (0..nz).map(|k| f64::from(faces[k + 1] - faces[k])).collect();
            let height: Vec<f64> =
                (0..nz).map(|k| 0.5 * f64::from(faces[k + 1] + faces[k]) - f64::from(faces[0])).collect();
            let mass: Vec<f64> =
                (0..nz).map(|k| p[k] / (RD * t[k] * (1.0 + RV_OVER_RD * q[k])) * thick[k]).collect();
            let surface = p[0] + 0.5 * mass[0] * GRAVITY;
            let column = Column { t: &t, p: &p, qv: &q, mass: &mass, height: &height, surface };
            // A point the source has no value at reads as the interpolator's missing value, far below zero.
            let read = |name: &str| f64::from(fields[name][c]).max(0.0);
            let mut masses: Vec<Vec<f64>> = Vec::with_capacity(names.len());
            let mut sums = [0.0f64; 3];
            let mut cloudy = vec![false; nz];
            if !amount.is_empty() {
                let parts: Vec<f64> = if amount[0] == "TCLW" {
                    amount.iter().map(|name| read(name)).collect()
                } else {
                    vec![(read(amount[0]) - read(amount[1])).max(0.0)]
                };
                let total: f64 = parts.iter().sum();
                let covers: Vec<f64> = if cover.is_empty() {
                    vec![f64::from(u8::from(total >= COVERED_AMOUNT))]
                } else {
                    cover.iter().map(|name| read(name) * scale).collect()
                };
                sums[0] = total;
                let (water, ice, vapour) = if total > 0.0 {
                    cloud(&column, &parts, &covers)
                } else {
                    (vec![0.0; nz], vec![0.0; nz], q.clone())
                };
                for k in 0..nz {
                    cloudy[k] = water[k] + ice[k] > 0.0;
                    sums[1] += (water[k] + ice[k]) * mass[k];
                    if vapour[k] > q[k] {
                        sums[2] += (vapour[k] - q[k]) * mass[k];
                        qv[k] = vapour[k] as f32;
                    }
                }
                masses.push(water);
                masses.push(ice);
            }
            for (name, _, warm) in &drops {
                masses.push(falling(&column, read(name), &cloudy, *warm));
            }
            Cell { masses, sums }
        })
        .collect();
    let masses = names
        .iter()
        .enumerate()
        .map(|(slot, name)| {
            (*name, cells.iter().flat_map(|cell| cell.masses[slot].iter().map(|&q| q as f32)).collect::<Vec<f32>>())
        })
        .collect();
    let mean = |slot: usize| {
        (1.0e5 * cells.iter().map(|cell| cell.sums[slot]).sum::<f64>() / cells.len().max(1) as f64).round() / 100.0
    };
    let receipt = Receipt {
        read: amount.iter().chain(cover).copied().chain(drops.iter().map(|d| d.0)).map(str::to_string).collect(),
        cells: cells.len(),
        cells_given_cloud: cells.iter().filter(|cell| cell.sums[1] > 0.005).count(),
        mean_cloud_source: mean(0),
        mean_cloud_placed: mean(1),
        mean_vapour_added: mean(2),
    };
    Some(Placed { masses, receipt })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Six layers to 6 km: moist at 1.5 and 4.5 km, dry between, 20 C at the ground.
    fn column() -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let zgrid = vec![(0..7).map(|k| 1000.0 * k as f32).collect::<Vec<f32>>()];
        let t: Vec<f32> = (0..6).map(|k| 293.15 - 6.5 * (k as f32 + 0.5)).collect();
        let p: Vec<f32> = (0..6).map(|k| 100000.0 * (-(k as f32 + 0.5) * 1000.0 / 8000.0).exp()).collect();
        let humid = [0.7, 0.95, 0.5, 0.4, 0.9, 0.3];
        let qv = (0..6).map(|k| (humid[k] * saturation(t[k].into(), p[k].into()).0) as f32).collect();
        (zgrid, vec![t], vec![p], vec![qv])
    }

    fn fields(values: &[(&'static str, f32)]) -> BTreeMap<&'static str, Vec<f32>> {
        values.iter().map(|(name, value)| (*name, vec![*value])).collect()
    }

    fn path(q: &[f32], zgrid: &[f32], t: &[f32], p: &[f32], qv: &[f32]) -> f64 {
        (0..q.len())
            .map(|k| {
                let rho = f64::from(p[k]) / (RD * f64::from(t[k]) * (1.0 + RV_OVER_RD * f64::from(qv[k])));
                f64::from(q[k]) * rho * f64::from(zgrid[k + 1] - zgrid[k])
            })
            .sum()
    }

    #[test]
    fn the_column_amount_lands_in_the_moist_layers_of_the_covered_bands() {
        let (z, t, p, mut qv) = column();
        let before = qv.clone();
        let guess = fields(&[("TCLW", 0.2), ("TCIW", 0.0), ("LCC", 0.9), ("MCC", 0.1), ("HCC", 0.0), ("TCC", 0.9)]);
        let placed = place(&guess, &z, &t, &p, &mut qv).unwrap();
        let qc = &placed.masses["qc"];
        assert!(qc[1] > 1.0e-5 && qc[4] == 0.0, "{qc:?}");
        let held = path(qc, &z[0], &t[0], &p[0], &before[0]);
        assert!((held - 0.2 / 0.9).abs() < 1.0e-3 * 0.2, "{held}");
        assert!(qv[0][1] > before[0][1] && qv[0][4] == before[0][4]);
        assert_eq!(placed.receipt.cells_given_cloud, 1);
    }

    #[test]
    fn a_cold_layer_takes_less_than_a_warm_one_of_the_same_humidity() {
        let t: Vec<f64> = vec![286.8, 235.0];
        let p: Vec<f64> = vec![80000.0, 30000.0];
        let held: Vec<f64> = t.iter().zip(&p).map(|(&t, &p)| saturation(t, p).0).collect();
        let qv: Vec<f64> = held.iter().map(|h| 0.95 * h).collect();
        let column =
            Column { t: &t, p: &p, qv: &qv, mass: &[500.0, 200.0], height: &[1750.0, 9750.0], surface: 100000.0 };
        let (water, ice, _) = cloud(&column, &[0.1], &[1.0]);
        assert!((ice[1] / water[0] - (held[1] / held[0]).sqrt()).abs() < 1.0e-9, "{water:?} {ice:?}");
        assert!((500.0 * (water[0] + ice[0]) + 200.0 * (water[1] + ice[1]) - 0.1).abs() < 1.0e-9);
    }

    #[test]
    fn no_cloud_where_the_source_has_little_cover_and_none_without_a_column_amount() {
        let (z, t, p, mut qv) = column();
        let before = qv.clone();
        let guess = fields(&[("TCLW", 0.2), ("TCIW", 0.1), ("TCC", 0.3)]);
        let placed = place(&guess, &z, &t, &p, &mut qv).unwrap();
        assert!(placed.masses.values().all(|q| q.iter().all(|&v| v == 0.0)));
        assert_eq!(qv, before);
        assert!(place(&fields(&[("TCC", 1.0)]), &z, &t, &p, &mut qv).is_none());
    }

    #[test]
    fn a_cover_in_per_cent_and_one_in_parts_give_the_same_cloud() {
        let (z, t, p, qv) = column();
        let run = |cover: f32| {
            let mut qv = qv.clone();
            place(&fields(&[("TCW", 20.3), ("TCWV", 20.0), ("TCC", cover)]), &z, &t, &p, &mut qv).unwrap().masses
        };
        let (part, per_cent) = (run(0.75), run(75.0));
        assert!(part["qc"].iter().any(|&q| q > 0.0));
        assert_eq!(part["qc"], per_cent["qc"]);
    }

    #[test]
    fn rain_fills_the_warm_layers_below_the_cloud_and_snow_the_cold_ones() {
        let (z, t, p, mut qv) = column();
        let before = qv.clone();
        let guess =
            fields(&[("TCLW", 0.3), ("TCIW", 0.0), ("TCC", 1.0), ("TCRW", 0.5), ("TCSW", 0.2)]);
        let placed = place(&guess, &z, &t, &p, &mut qv).unwrap();
        let (qr, qs) = (&placed.masses["qr"], &placed.masses["qs"]);
        assert!((path(qr, &z[0], &t[0], &p[0], &before[0]) - 0.5).abs() < 1.0e-3);
        assert!((path(qs, &z[0], &t[0], &p[0], &before[0]) - 0.2).abs() < 1.0e-3);
        for k in 0..6 {
            assert!(qr[k] == 0.0 || t[0][k] > 273.15);
            assert!(qs[k] == 0.0 || t[0][k] <= 273.15);
        }
    }
}
