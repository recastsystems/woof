//! Contour labels and highs and lows as data, so a globe draws them as crisp text at any zoom.
//!
//! For each contour plane of a grid, the renderer's own marks are written where it would draw them on this grid:
//! * **labels**: every labelled level (the renderer labels a level when `level % major_every == 0`) offers anchors
//!   at the middle of its contour segments (the renderer centres a label on a segment it crosses), the longest
//!   segment in each block of the grid, with the renderer's own text for that level (`format_tick`);
//! * **highs and lows**: the candidates of the renderer's own extrema pass on this grid
//!   (`rustwx_render::contour_extrema_candidates`: the same smoothing, window, edge and percentile tests), with the
//!   value text it prints under the letter and its score, strongest first.
//!
//! The renderer keeps a few of these per picture by spacing them on its canvas
//! (`rustwx_render::mark_rules`); a globe has a new canvas at every zoom, so the candidates go out with those
//! rules and the browser applies them to its own screen (more marks appear as the reader closes in, as they would
//! on a smaller picture).

use serde_json::{Value, json};

/// A place on the grid at a fractional (column, row), from the grid's own latitudes and longitudes.
pub(crate) fn place(lat: &[f32], lon: &[f32], nx: usize, ny: usize, fi: f64, fj: f64) -> (f64, f64) {
    let i0 = (fi.floor().max(0.0) as usize).min(nx.saturating_sub(2));
    let j0 = (fj.floor().max(0.0) as usize).min(ny.saturating_sub(2));
    let (x, y) = ((fi - i0 as f64).clamp(0.0, 1.0), (fj - j0 as f64).clamp(0.0, 1.0));
    let at = |j: usize, i: usize| (lat[j * nx + i] as f64, lon[j * nx + i] as f64);
    let (a00, o00) = at(j0, i0);
    let (a10, o10) = at(j0, i0 + 1);
    let (a01, o01) = at(j0 + 1, i0);
    let (a11, o11) = at(j0 + 1, i0 + 1);
    // Longitudes taken next to the first corner's, so a cell across the dateline does not average to the far side.
    let un = |o: f64| o00 + ((o - o00 + 540.0).rem_euclid(360.0) - 180.0);
    let a = (a00 * (1.0 - x) + a10 * x) * (1.0 - y) + (a01 * (1.0 - x) + a11 * x) * y;
    let o = (o00 * (1.0 - x) + un(o10) * x) * (1.0 - y) + (un(o01) * (1.0 - x) + un(o11) * x) * y;
    (a, (o + 540.0).rem_euclid(360.0) - 180.0)
}

pub(crate) fn r4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// The grid's footprint, south, north, west, east (west may exceed east across the dateline; a global grid gives
/// -180..180).
pub fn footprint(lat: &[f32], lon: &[f32]) -> [f64; 4] {
    let (mut s, mut n) = (90.0f64, -90.0f64);
    for &a in lat.iter().filter(|a| a.is_finite()) {
        s = s.min(a as f64);
        n = n.max(a as f64);
    }
    // Longitude span: the smallest arc holding every column, found from the sorted longitudes' largest gap.
    let mut os: Vec<f64> = lon.iter().filter(|o| o.is_finite()).step_by(((lon.len() / 20_000).max(1)) as usize).map(|&o| (o as f64 + 540.0).rem_euclid(360.0) - 180.0).collect();
    os.sort_by(f64::total_cmp);
    os.dedup();
    if os.len() < 2 {
        return [r4(s), r4(n), -180.0, 180.0];
    }
    let mut gap = (os[0] + 360.0 - os[os.len() - 1], os.len() - 1);
    for k in 1..os.len() {
        let g = os[k] - os[k - 1];
        if g > gap.0 {
            gap = (g, k - 1);
        }
    }
    if gap.0 < 2.0 {
        return [r4(s), r4(n), -180.0, 180.0];
    }
    let (w, e) = (os[(gap.1 + 1) % os.len()], os[gap.1]);
    [r4(s), r4(n), r4(w), r4(e)]
}

/// The marks of one contour plane on one grid. `levels` are the plane's contour levels; `major_every` the
/// renderer's labelled-level spacing; `labels` and `extrema` whether the row asks for them.
#[allow(clippy::too_many_arguments)]
pub fn marks_for(data: &[f32], nx: usize, ny: usize, lat: &[f32], lon: &[f32], levels: &[f64], major_every: Option<usize>, labels: bool, extrema: bool) -> Value {
    let mut out_labels: Vec<Value> = Vec::new();
    if labels && nx >= 3 && ny >= 3 {
        // Blocks of about a fortieth of the grid's longer side: one anchor per level and block at most, the
        // longest segment there (a long segment is a smooth stretch of line, where the renderer prefers a label).
        let b = (nx.max(ny) / 40).max(3);
        let (bx, by) = (nx.div_ceil(b), ny.div_ceil(b));
        for (li, &lv) in levels.iter().enumerate() {
            if major_every.filter(|e| *e > 0).is_some_and(|e| li % e != 0) {
                continue;
            }
            let mut best: Vec<Option<(f64, f64, f64)>> = vec![None; bx * by];
            for j in 0..ny - 1 {
                for i in 0..nx - 1 {
                    let v = [data[j * nx + i], data[j * nx + i + 1], data[(j + 1) * nx + i + 1], data[(j + 1) * nx + i]];
                    if v.iter().any(|x| !x.is_finite()) {
                        continue;
                    }
                    let v: [f64; 4] = v.map(|x| x as f64);
                    // Marching squares: where the level crosses each of the cell's four edges.
                    let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
                    let mut hits: Vec<(f64, f64)> = Vec::with_capacity(4);
                    for e in 0..4 {
                        let (a, c) = (v[e], v[(e + 1) % 4]);
                        if (a < lv) != (c < lv) && (c - a).abs() > 1e-12 {
                            let t = (lv - a) / (c - a);
                            let (p, q) = (corners[e], corners[(e + 1) % 4]);
                            hits.push((p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t));
                        }
                    }
                    if hits.len() != 2 {
                        continue;
                    }
                    let len = (hits[1].0 - hits[0].0).hypot(hits[1].1 - hits[0].1);
                    let (mx, my) = (i as f64 + (hits[0].0 + hits[1].0) * 0.5, j as f64 + (hits[0].1 + hits[1].1) * 0.5);
                    let slot = (j / b) * bx + i / b;
                    if best[slot].is_none_or(|(l, _, _)| len > l) {
                        best[slot] = Some((len, mx, my));
                    }
                }
            }
            for (len, mx, my) in best.into_iter().flatten() {
                if len < 0.5 {
                    continue;
                }
                let (a, o) = place(lat, lon, nx, ny, mx, my);
                out_labels.push(json!([r4(a), r4(o), li, (len * 100.0).round() / 100.0]));
            }
        }
    }
    let (mut highs, mut lows) = (Vec::new(), Vec::new());
    if extrema && nx >= 20 && ny >= 20 {
        let d64: Vec<f64> = data.iter().map(|&x| x as f64).collect();
        if let Some((h, l)) = rustwx_render::contour_extrema_candidates(&d64, nx, ny) {
            let mut h = h;
            let mut l = l;
            h.sort_by(|a, b| b.3.total_cmp(&a.3));
            l.sort_by(|a, b| a.3.total_cmp(&b.3));
            for (dst, src) in [(&mut highs, h), (&mut lows, l)] {
                for (j, i, value, score) in src.into_iter().take(400) {
                    let (a, o) = place(lat, lon, nx, ny, i as f64, j as f64);
                    dst.push(json!([r4(a), r4(o), rustwx_render::format_tick(value), r4(score)]));
                }
            }
        }
    }
    json!({
        "levelText": levels.iter().map(|l| rustwx_render::format_tick(*l)).collect::<Vec<_>>(),
        "labels": out_labels,
        "highs": highs,
        "lows": lows,
    })
}

/// What the renderer does with these marks on a picture, as numbers a browser applies to its own screen.
pub fn rules() -> Value {
    let r = rustwx_render::mark_rules();
    json!({
        "label": {"spacingDiv": r.label_spacing_div, "spacingMin": r.label_spacing_min, "spacingMax": r.label_spacing_max,
                  "areaPer": r.label_area_per, "maxMin": r.label_max_min, "maxMax": r.label_max_max, "pad": r.label_pad_px},
        "extrema": {"spacingFrac": r.extrema_spacing_frac, "spacingMin": r.extrema_spacing_min, "spacingMax": r.extrema_spacing_max,
                    "areaPer": r.extrema_area_per, "maxMin": r.extrema_max_min, "maxMax": r.extrema_max_max,
                    "high": format!("{:02x}{:02x}{:02x}ff", r.high.r, r.high.g, r.high.b),
                    "low": format!("{:02x}{:02x}{:02x}ff", r.low.r, r.low.g, r.low.b)},
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_ring_of_labels_and_one_high() {
        // A dome on a 1-degree grid: its contours are rings; the top is the one high.
        let (nx, ny) = (60usize, 50usize);
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        let mut d = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                lat.push(20.0 + j as f32);
                lon.push(-140.0 + i as f32);
                let r2 = ((i as f32 - 30.0).powi(2) + (j as f32 - 25.0).powi(2)) / 100.0;
                d.push(1000.0 + 30.0 * (-r2).exp());
            }
        }
        let levels: Vec<f64> = (0..10).map(|k| 1000.0 + 4.0 * k as f64).collect();
        let m = marks_for(&d, nx, ny, &lat, &lon, &levels, Some(2), true, true);
        let labels = m["labels"].as_array().unwrap();
        assert!(!labels.is_empty());
        for l in labels {
            assert_eq!(l[2].as_u64().unwrap() % 2, 0, "only labelled levels: {l}");
        }
        let highs = m["highs"].as_array().unwrap();
        assert!(!highs.is_empty(), "{m}");
        let (a, o) = (highs[0][0].as_f64().unwrap(), highs[0][1].as_f64().unwrap());
        assert!((a - 45.0).abs() < 2.0 && (o + 110.0).abs() < 2.0, "high at {a},{o}");
        assert_eq!(m["levelText"][1], "1004");
        let fp = footprint(&lat, &lon);
        assert_eq!(fp, [20.0, 69.0, -140.0, -81.0]);
    }
}
