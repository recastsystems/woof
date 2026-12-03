//! Paths chosen from an hour's data, `columns/presets/HHH.json`: a JSON array of the site's `PathPreset`
//! (`{id, name, why, points: [[lat, lon], ...], level}`, plus the chosen cell and its value).
//!
//! - **Across the strongest jet:** the cell of the hour's strongest wind on the full level whose median pressure is
//!   nearest 250 hPa, a path through it across the wind's direction, 1,500 km each way. It runs from the left of the
//!   wind to its right, so the jet blows into the page of a section drawn with its start on the left.
//! - **Across the sharpest front:** the cell of the largest potential-temperature gradient 1.5 km above the sea
//!   (about 850 hPa; the level nearest 850 hPa is recorded), between 25 and 70 degrees of latitude (either
//!   hemisphere), a path through it along the gradient, from the cold side to the warm, 1,200 km each way. Theta is
//!   read at that fixed height from each cell's own column (linear between its full levels), not on a model level:
//!   THE BREAKAGE THIS PREVENTS is a "front" that is the level itself rising over the ground (level 22 follows the
//!   ground, and under a winter inversion its theta then changes with the ground's height, not with the air mass;
//!   on hour 0 that put the sharpest "front" on a Siberian coast at 17 K per 100 km). The gradient is the
//!   least-squares fit over the cell's five rings of neighbours (about 100 km each way). Cells whose ground, or any
//!   neighbour's within the five rings, is 1,000 m or more above the sea are passed over, so the height is at least
//!   500 m above the ground.
//!
//! - **Through the strongest storm:** the cell of the hour's largest column-maximum reflectivity over land (ground
//!   above 5 m, the lowest interface of the run's own heights) between 25 and 55 degrees of latitude, either
//!   hemisphere, a path through it west to east, 1,300 km each way, offered as cloud and precipitation with the
//!   reflectivity outline, theta lines and the ground (`field`, `overlays`: the page opens the picture it is for).
//!   An hour with no echo of 30 dBZ or more there has no storm row (hour 0 holds no reflectivity at all).
//!
//! Each `why` is one plain sentence with the number from the hour's own plane.

use std::path::Path;

use serde_json::{json, Value};

use crate::cells::{destination, lat_lon, Cells, EARTH_KM};
use crate::coding::Coding;
use crate::write::{levels_index, read_json, write_atomic};
use crate::{fail, Result};

/// A level plane's values (shown units, NaN where none), read through the level planes' decoder.
pub fn plane_values(root: &Path, field: &str, level: usize, hour: u32) -> Result<Vec<f64>> {
    let path = rw_mpas::keep::levels::plane_path(root, field, level, hour);
    let bytes = std::fs::read(&path).map_err(|e| crate::ColumnsError(format!("{}: {e}", path.display())))?;
    let (head, codes) = rw_mpas::keep::levels::read_wcp(&bytes).map_err(|e| crate::ColumnsError(e.to_string()))?;
    let coding = head.get("coding").and_then(Coding::from_json).ok_or_else(|| crate::ColumnsError("no coding".into()))?;
    Ok(codes.iter().map(|&c| coding.decode(c)).collect())
}

/// The full level whose median pressure is nearest `hpa`, with that pressure.
pub fn level_near(levels: &Value, hpa: f64) -> Option<(usize, f64)> {
    levels
        .pointer("/grids/full/levels")?
        .as_array()?
        .iter()
        .filter_map(|l| Some((l.get("k")?.as_u64()? as usize, l.get("pHPa")?.as_f64()?)))
        .min_by(|a, b| (a.1.ln() - hpa.ln()).abs().partial_cmp(&(b.1.ln() - hpa.ln()).abs()).unwrap())
}

/// The position of the largest finite value.
pub fn argmax(v: &[f64]) -> Option<usize> {
    v.iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
}

/// Each position's neighbours (positions), from the mesh's `cellsOnCell` / `nEdgesOnCell` and the cell file's ids.
pub fn neighbours(mesh: &Path, cells: &Cells) -> Result<Vec<Vec<u32>>> {
    let f = rw_mpas::keep::levels::Frame::open(mesh).map_err(|e| crate::ColumnsError(e.to_string()))?;
    let (coc, max_edges) = f.read("cellsOnCell").map_err(|e| crate::ColumnsError(e.to_string()))?;
    let ne = f.read_f64("nEdgesOnCell").map_err(|e| crate::ColumnsError(e.to_string()))?;
    let ids = f.read_ids().map_err(|e| crate::ColumnsError(e.to_string()))?;
    let n = cells.len();
    if ids.len() != n {
        return fail(format!("the mesh holds {} cells and cells.wcc {n}", ids.len()));
    }
    let max_id = ids.iter().copied().max().unwrap_or(0) as usize;
    let mut pos_of_id = vec![u32::MAX; max_id + 1];
    for (p, &id) in cells.ids.iter().enumerate() {
        if (id as usize) <= max_id {
            pos_of_id[id as usize] = p as u32;
        }
    }
    let mut out = vec![Vec::new(); n];
    for i in 0..n {
        let p = pos_of_id[ids[i] as usize];
        if p == u32::MAX {
            return fail(format!("mesh cell id {} is not in cells.wcc", ids[i]));
        }
        let m = ne[i] as usize;
        // cellsOnCell holds mesh ids (1-based).
        out[p as usize] = (0..m.min(max_edges))
            .filter_map(|j| {
                let id = coc[i * max_edges + j] as usize;
                pos_of_id.get(id).copied().filter(|&q| q != u32::MAX)
            })
            .collect();
    }
    Ok(out)
}

fn tangent(p: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let (lat, lon) = lat_lon(p);
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    let east = [lo.cos(), 0.0, -lo.sin()];
    let north = [-la.sin() * lo.sin(), la.cos(), -la.sin() * lo.cos()];
    (east, north)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The cells within `depth` steps of `c` along the mesh's neighbours (`c` itself left out).
pub fn rings(nb: &[Vec<u32>], c: usize, depth: usize) -> Vec<usize> {
    let mut set: Vec<usize> = vec![c];
    let mut edge: Vec<usize> = vec![c];
    for _ in 0..depth {
        let mut next = Vec::new();
        for &q in &edge {
            for &r in &nb[q] {
                let r = r as usize;
                if !set.contains(&r) && !next.contains(&r) {
                    next.push(r);
                }
            }
        }
        set.extend(&next);
        edge = next;
    }
    set.retain(|&q| q != c);
    set
}

/// The two rings of neighbours of `c`.
pub fn two_rings(nb: &[Vec<u32>], c: usize) -> Vec<usize> {
    rings(nb, c, 2)
}

/// The least-squares gradient of `v` at `c` over `ring`: (east, north), units of `v` per km.
pub fn gradient(cells: &Cells, v: &[f64], c: usize, ring: &[usize]) -> Option<(f64, f64)> {
    let (e, n) = tangent(cells.xyz[c]);
    let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &q in ring {
        if !v[q].is_finite() {
            return None;
        }
        let d = [cells.xyz[q][0] - cells.xyz[c][0], cells.xyz[q][1] - cells.xyz[c][1], cells.xyz[q][2] - cells.xyz[c][2]];
        let (x, y) = (dot(d, e) * EARTH_KM, dot(d, n) * EARTH_KM);
        let dv = v[q] - v[c];
        a11 += x * x;
        a12 += x * y;
        a22 += y * y;
        b1 += x * dv;
        b2 += y * dv;
    }
    let det = a11 * a22 - a12 * a12;
    if ring.len() < 3 || det.abs() < 1e-12 {
        return None;
    }
    Some(((a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det))
}

/// Ground of the lowest-ground gate, from the run's interface heights (interface 1 of `columns/static/zgrid.wcx`).
pub fn ground(root: &Path) -> Result<Vec<f64>> {
    let mut f = crate::read::ColumnFile::open(&root.join(crate::ZGRID_FILE))?;
    let (n, l) = (f.header.cells, f.header.levels);
    let mut out = vec![f64::NAN; n];
    for b in 0..f.header.blocks() {
        let (first, m) = f.header.cells_of(b);
        let codes = f.block(b)?;
        for i in 0..m {
            out[first + i] = f.header.coding[0].decode(codes[i * l]);
        }
    }
    Ok(out)
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn point(lat: f64, lon: f64) -> Value {
    json!([(lat * 1000.0).round() / 1000.0, (lon * 1000.0).round() / 1000.0])
}

/// The height the front preset reads potential temperature at, m above the sea (about 850 hPa).
pub const FRONT_HEIGHT_M: f64 = 1500.0;
/// The second height it reads it at, m above the sea (about 700 hPa): a front leans up through the lower troposphere,
/// while a coast's cold pool (north-east Siberia and the Sea of Okhotsk at 14 of the 25 hours) is a shallow contrast
/// under flat theta lines, which a section does not show as a front.
pub const FRONT_UPPER_M: f64 = 3000.0;

/// A front's strength for the preset: the weaker of its gradients at the two heights, K per 100 km, so only a contrast
/// that is there at both is chosen.
pub fn front_score(low_k_per_100km: f64, high_k_per_100km: f64) -> f64 {
    low_k_per_100km.min(high_k_per_100km)
}
/// The front preset passes over cells whose ground, or any neighbour's within the five rings, is this high or higher, m.
pub const FRONT_GROUND_M: f64 = 1000.0;
/// Rings of neighbours the front's gradient is fitted over: 5 rings, about 100 km each way, the scale of a front
/// rather than of one cell's neighbours.
pub const FRONT_RINGS: usize = 5;

/// One number a cell from a whole column file, every block decoded in parallel: `f(codes of the cell, codings)`.
pub fn per_cell<F>(path: &Path, f: F) -> Result<Vec<f64>>
where
    F: Fn(&[u16], &[Coding]) -> f64 + Sync,
{
    use rayon::prelude::*;
    let bytes = std::fs::read(path).map_err(|e| crate::ColumnsError(format!("{}: {e}", path.display())))?;
    let h = crate::wcx::parse_header(&bytes)?;
    let l = h.levels;
    let parts: Vec<Result<Vec<f64>>> = (0..h.blocks())
        .into_par_iter()
        .map(|b| {
            let (s, e) = h.range(b);
            let (_, m) = h.cells_of(b);
            let codes = crate::wcx::decode_block(&bytes[s as usize..e as usize], m, l)?;
            Ok((0..m).map(|i| f(&codes[i * l..(i + 1) * l], &h.coding)).collect())
        })
        .collect();
    let mut out = Vec::with_capacity(h.cells);
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// Potential temperature at a height above the sea, each cell: linear in height between its full levels (whose
/// heights are the means of their interfaces); NaN under the lowest level or where the cell has no value.
pub fn theta_at(root: &Path, hour: u32, z_m: f64) -> Result<Vec<f64>> {
    let zfull = per_cell(&root.join(crate::ZGRID_FILE), |c, cod| {
        // The two full levels around z_m, packed as k + fraction (NaN when below the lowest).
        let zi: Vec<f64> = c.iter().zip(cod).map(|(&x, k)| k.decode(x)).collect();
        let zf: Vec<f64> = zi.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
        if !(z_m >= zf[0]) {
            return f64::NAN;
        }
        let i = zf.partition_point(|&z| z <= z_m);
        if i >= zf.len() {
            return f64::NAN;
        }
        (i - 1) as f64 + (z_m - zf[i - 1]) / (zf[i] - zf[i - 1])
    })?;
    let file = root.join(crate::column_file("theta", hour));
    // Then theta read at each cell's fractional level.
    let bytes = std::fs::read(&file).map_err(|e| crate::ColumnsError(format!("{}: {e}", file.display())))?;
    let h = crate::wcx::parse_header(&bytes)?;
    let l = h.levels;
    use rayon::prelude::*;
    let parts: Vec<Result<Vec<f64>>> = (0..h.blocks())
        .into_par_iter()
        .map(|b| {
            let (s, e) = h.range(b);
            let (first, m) = h.cells_of(b);
            let codes = crate::wcx::decode_block(&bytes[s as usize..e as usize], m, l)?;
            Ok((0..m)
                .map(|i| {
                    let x = zfull[first + i];
                    if !x.is_finite() {
                        return f64::NAN;
                    }
                    let k = x.floor() as usize;
                    let t = x - k as f64;
                    let a = h.coding[k].decode(codes[i * l + k]);
                    let b = h.coding[(k + 1).min(l - 1)].decode(codes[i * l + (k + 1).min(l - 1)]);
                    a + t * (b - a)
                })
                .collect())
        })
        .collect();
    let mut out = Vec::with_capacity(h.cells);
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// The jet preset of an hour.
pub fn jet(root: &Path, hour: u32, levels: &Value, cells: &Cells) -> Result<Value> {
    let (k, p) = level_near(levels, 250.0).ok_or_else(|| crate::ColumnsError("the levels index gives no pressures".into()))?;
    let speed = plane_values(root, "wind_speed", k, hour)?;
    let c = argmax(&speed).ok_or_else(|| crate::ColumnsError("the wind plane holds no value".into()))?;
    let u = plane_values(root, "u", k, hour)?[c];
    let v = plane_values(root, "v", k, hour)?[c];
    let toward = u.atan2(v).to_degrees();
    let (lat, lon) = cells.lat_lon(c);
    let a = destination(lat, lon, toward - 90.0, 1500.0);
    let b = destination(lat, lon, toward + 90.0, 1500.0);
    Ok(json!({
        "id": "jet", "name": "Across the strongest jet",
        "why": format!("Strongest wind at level {k} (about {:.0} hPa) this hour: {:.0} kt", p, speed[c]),
        "points": [point(a.0, a.1), point(b.0, b.1)], "level": k,
        "cell": c, "through": point(lat, lon), "value": r1(speed[c]), "units": "kt",
        "windFromDeg": ((toward + 180.0).rem_euclid(360.0)).round(),
    }))
}

/// The front preset of an hour.
pub fn front(root: &Path, hour: u32, levels: &Value, cells: &Cells, nb: &[Vec<u32>], ground: &[f64]) -> Result<Value> {
    use rayon::prelude::*;
    let (k, p) = level_near(levels, 850.0).ok_or_else(|| crate::ColumnsError("the levels index gives no pressures".into()))?;
    let theta = theta_at(root, hour, FRONT_HEIGHT_M)?;
    let theta_hi = theta_at(root, hour, FRONT_UPPER_M)?;
    let best = (0..cells.len())
        .into_par_iter()
        .filter_map(|c| {
            let (lat, _) = cells.lat_lon(c);
            if !(25.0..=70.0).contains(&lat.abs()) || !(ground[c] < FRONT_GROUND_M) {
                return None;
            }
            let ring = rings(nb, c, FRONT_RINGS);
            if ring.iter().any(|&q| !(ground[q] < FRONT_GROUND_M)) {
                return None;
            }
            let (ge, gn) = gradient(cells, &theta, c, &ring)?;
            let (he, hn) = gradient(cells, &theta_hi, c, &ring)?;
            let score = front_score(ge.hypot(gn) * 100.0, he.hypot(hn) * 100.0);
            score.is_finite().then_some((c, score, ge, gn))
        })
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let Some((c, g100, ge, gn)) = best else { return fail("no cell passed the front preset's gates") };
    let warm = ge.atan2(gn).to_degrees();
    let (lat, lon) = cells.lat_lon(c);
    let a = destination(lat, lon, warm + 180.0, 1200.0);
    let b = destination(lat, lon, warm, 1200.0);
    Ok(json!({
        "id": "front", "name": "Across the sharpest front",
        "why": format!(
            "Sharpest change of potential temperature both 1.5 and 3 km up (about {:.0} and 700 hPa) this hour, between 25 and 70 degrees of latitude: {:.1} K per 100 km",
            p, g100),
        "points": [point(a.0, a.1), point(b.0, b.1)], "level": k, "heightM": FRONT_HEIGHT_M, "upperM": FRONT_UPPER_M,
        "field": "temperature", "overlays": ["theta", "terrain"],
        "cell": c, "through": point(lat, lon), "value": (g100 * 100.0).round() / 100.0, "units": "K per 100 km",
    }))
}

/// The weakest column-maximum reflectivity the storm preset is offered for, dBZ.
pub const STORM_LEAST_DBZ: f64 = 30.0;
/// The storm preset looks over land at least this high, m (the lowest interface of the run's heights).
pub const STORM_GROUND_M: f64 = 5.0;

/// The storm preset of an hour, or None where no storm is there to show.
pub fn storm(root: &Path, hour: u32, cells: &Cells, ground: &[f64]) -> Result<Option<Value>> {
    let file = root.join(crate::column_file("reflectivity", hour));
    if !file.exists() {
        return Ok(None);
    }
    let colmax = per_cell(&file, |c, cod| {
        c.iter().zip(cod).map(|(&x, k)| k.decode(x)).filter(|v| v.is_finite()).fold(f64::NAN, f64::max)
    })?;
    let best = storm_cell(&colmax, ground, |c| cells.lat_lon(c).0);
    let Some((c, dbz)) = best else { return Ok(None) };
    let (lat, lon) = cells.lat_lon(c);
    let a = destination(lat, lon, 270.0, 1300.0);
    let b = destination(lat, lon, 90.0, 1300.0);
    Ok(Some(json!({
        "id": "storm", "name": "Through the strongest storm",
        "why": format!("Strongest reflectivity over land this hour, between 25 and 55 degrees of latitude: {dbz:.0} dBZ"),
        "points": [point(a.0, a.1), point(b.0, b.1)], "level": 22,
        "cell": c, "through": point(lat, lon), "value": r1(dbz), "units": "dBZ",
        "field": "condensate", "overlays": ["theta", "refl", "terrain"],
    })))
}

/// The storm preset's cell: the largest column maximum over land between 25 and 55 degrees, if it reaches
/// `STORM_LEAST_DBZ`.
pub fn storm_cell(colmax: &[f64], ground: &[f64], lat_of: impl Fn(usize) -> f64) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (c, &v) in colmax.iter().enumerate() {
        if !v.is_finite() || !(ground[c] > STORM_GROUND_M) || !(25.0..=55.0).contains(&lat_of(c).abs()) {
            continue;
        }
        if best.map_or(true, |(_, b)| v > b) {
            best = Some((c, v));
        }
    }
    best.filter(|&(_, v)| v >= STORM_LEAST_DBZ)
}

/// Write `columns/presets/HHH.json`.
pub fn write_presets(root: &Path, hour: u32, mesh: &Path) -> Result<Value> {
    if read_json(&root.join("levels").join("hours").join(format!("{hour:03}.json"))).is_none() {
        return fail(format!("hour {hour} of the level planes is not whole yet"));
    }
    let levels = levels_index(root)?;
    let bytes = std::fs::read(root.join("cells.wcc"))?;
    crate::write::cells_sha(root, &levels)?;
    let cells = crate::cells::read(&bytes)?;
    let nb = neighbours(mesh, &cells)?;
    let ground = ground(root)?;
    let mut rows = vec![jet(root, hour, &levels, &cells)?, front(root, hour, &levels, &cells, &nb, &ground)?];
    if let Some(s) = storm(root, hour, &cells, &ground)? {
        rows.push(s);
    }
    let out = Value::Array(rows);
    write_atomic(&root.join("columns").join("presets").join(format!("{hour:03}.json")), &serde_json::to_vec_pretty(&out)?)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_storm_is_over_land_in_the_middle_latitudes_and_strong_enough() {
        // cell 0: strongest, but over the sea; cell 1: over land at 60 N; cell 2: over land at 38 N, 52 dBZ; cell 3: 40 dBZ
        let colmax = [65.0, 60.0, 52.0, 40.0];
        let ground = [0.0, 300.0, 150.0, 200.0];
        let lats = [38.0, 60.0, 38.0, -30.0];
        assert_eq!(storm_cell(&colmax, &ground, |c| lats[c]), Some((2, 52.0)));
        // no echo of 30 dBZ over land: no storm row
        assert_eq!(storm_cell(&[65.0, 60.0, 20.0, 10.0], &ground, |c| lats[c]), None);
    }

    /// A coast's shallow cold pool (sharp at 1.5 km, gone by 3 km) scores under a front that leans up through both.
    #[test]
    fn a_front_is_sharp_at_both_heights() {
        let coast = front_score(17.0, 1.5);
        let front = front_score(8.0, 6.0);
        assert!(front > coast, "{front} {coast}");
        assert_eq!(front_score(f64::NAN, 3.0), 3.0);
    }

    #[test]
    fn argmax_skips_no_value() {
        assert_eq!(argmax(&[1.0, f64::NAN, 7.0, 3.0]), Some(2));
        assert_eq!(argmax(&[f64::NAN]), None);
    }

    #[test]
    fn a_linear_field_has_its_own_gradient() {
        // Cells on a small patch near 45 N; theta rising 3 K per 100 km to the east and 1 K per 100 km to the north.
        let mut xyz = Vec::new();
        for i in -2..=2 {
            for j in -2..=2 {
                xyz.push(crate::cells::unit(45.0 + 0.18 * f64::from(j), 10.0 + 0.25 * f64::from(i)));
            }
        }
        let n = xyz.len();
        let cells = Cells { version: 3, ids: (1..=n as u32).collect(), xyz, radius_km: vec![10.0; n] };
        let c = 12;
        let (e, nn) = tangent(cells.xyz[c]);
        let theta: Vec<f64> = (0..n)
            .map(|q| {
                let d = [cells.xyz[q][0] - cells.xyz[c][0], cells.xyz[q][1] - cells.xyz[c][1], cells.xyz[q][2] - cells.xyz[c][2]];
                300.0 + 0.03 * dot(d, e) * EARTH_KM + 0.01 * dot(d, nn) * EARTH_KM
            })
            .collect();
        let ring: Vec<usize> = (0..n).filter(|&q| q != c).collect();
        let (ge, gn) = gradient(&cells, &theta, c, &ring).unwrap();
        assert!((ge - 0.03).abs() < 1e-9 && (gn - 0.01).abs() < 1e-9, "{ge} {gn}");
    }

    #[test]
    fn the_level_nearest_a_pressure_is_by_log_pressure() {
        let levels = json!({"grids": {"full": {"levels": [{"k": 60, "pHPa": 297.0}, {"k": 63, "pHPa": 256.0}, {"k": 64, "pHPa": 243.3}]}}});
        // ln(256 / 250) = 0.024 < ln(250 / 243.3) = 0.027: level 63, as the design names it.
        assert_eq!(level_near(&levels, 250.0).unwrap().0, 63);
        assert_eq!(level_near(&levels, 245.0).unwrap().0, 64);
        assert_eq!(level_near(&levels, 290.0).unwrap().0, 60);
    }
}
