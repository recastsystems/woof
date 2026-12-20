//! `rw_mpas_meshq`: the quality numbers of any MPAS grid file, read from the
//! file itself, so a generated mesh and a published one are measured by the
//! same arithmetic. A referee tool: it is on no run path and writes no mesh.
//!
//! usage: rw_mpas_meshq --grid GRID.nc --centre LAT LON [--core-km R]
//!            [--label NAME] [--out QUALITY.json] [--profile PROFILE.tsv]
//!            [--bin-km W]
//!        rw_mpas_meshq --wind-test --grid GRID.nc [--grid GRID2.nc ...]
//!            --centre LAT LON [--wind-dt SECONDS] [--edge-ratio-floor X]
//!            [--wind-sites-from OTHER.nc] [--out WIND.json]
//!
//! `--wind-test` runs the grid file's own TRiSK operators on winds whose every
//! derivative is known (`rw_mpas::mesh::windtest`) and prints the errors of
//! each grid given. Grids given coarse to fine, each at half the spacing of
//! the one before, also get the observed order of accuracy. `--wind-dt` is the
//! time step the anticipated-vorticity term holds fixed over the family
//! (default: the finest grid's 6 s per km). `--wind-sites-from` measures as
//! well the places where another grid of the same request had its edges under
//! the floor: what a repair did at the pinches it opened.
//!
//! Spacing of a cell is the across-flats width of the regular hexagon of its
//! area, `sqrt(2 A / sqrt 3)`, the convention the generator uses. Distances
//! are great-circle kilometres from `--centre`. On a limited-area file the
//! cells of the boundary rings (`bdyMaskCell > 0`) are counted but kept out
//! of the spacing, growth and centroid statistics.
//!
//! The profile is one row per distance bin: columns, spacing percentiles,
//! the largest spacing ratio between two neighbouring cells, and the cells
//! with other than six sides.

use std::process::ExitCode;

type V3 = [f64; 3];
const EARTH_KM: f64 = 6371.229;

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V3) -> V3 {
    let n = norm(a);
    [a[0] / n, a[1] / n, a[2] / n]
}
fn arc(a: V3, b: V3) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}
fn lat_lon_deg(p: V3) -> (f64, f64) {
    (p[2].clamp(-1.0, 1.0).asin().to_degrees(), p[1].atan2(p[0]).to_degrees())
}
fn pct(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}
fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(|a, b| a.total_cmp(b));
    v
}
fn angle_deg(a: V3, b: V3, c: V3) -> f64 {
    let u = sub(b, a);
    let v = sub(c, a);
    (dot(u, v) / (norm(u) * norm(v))).clamp(-1.0, 1.0).acos().to_degrees()
}
fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rw_mpas_meshq: {e}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--wind-test") {
        return wind_test(&args);
    }
    let (mut grid, mut out, mut profile, mut label) = (None, None, None, String::new());
    let mut centre: Option<(f64, f64)> = None;
    let mut core_km = 0.0f64;
    let mut bin_km = 50.0f64;
    let mut i = 0;
    let need = |i: usize, n: usize| -> Result<(), String> {
        if i + n < args.len() { Ok(()) } else { Err(format!("{} needs {n} value(s)", args[i])) }
    };
    while i < args.len() {
        match args[i].as_str() {
            "--grid" => { need(i, 1)?; grid = Some(args[i + 1].clone()); i += 2; }
            "--out" => { need(i, 1)?; out = Some(args[i + 1].clone()); i += 2; }
            "--profile" => { need(i, 1)?; profile = Some(args[i + 1].clone()); i += 2; }
            "--label" => { need(i, 1)?; label = args[i + 1].clone(); i += 2; }
            "--core-km" => { need(i, 1)?; core_km = args[i + 1].parse().map_err(|e| format!("--core-km: {e}"))?; i += 2; }
            "--bin-km" => { need(i, 1)?; bin_km = args[i + 1].parse().map_err(|e| format!("--bin-km: {e}"))?; i += 2; }
            "--centre" => {
                need(i, 2)?;
                let la: f64 = args[i + 1].parse().map_err(|e| format!("--centre: {e}"))?;
                let lo: f64 = args[i + 2].parse().map_err(|e| format!("--centre: {e}"))?;
                centre = Some((la, lo));
                i += 3;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let grid = grid.ok_or("--grid is required")?;
    let (clat, clon) = centre.ok_or("--centre LAT LON is required")?;
    let t0 = std::time::Instant::now();
    let file = netcrust::File::open(&grid).map_err(|e| format!("{grid}: {e}"))?;
    let rd = |n: &str| file.read_f64(n).map_err(|e| format!("{grid}: {n}: {e}"));
    let sphere_radius = file.attribute("sphere_radius").and_then(|a| a.as_f64()).unwrap_or(1.0);
    // one factor for both conventions: a unit-sphere file and a file in metres
    let len_km = EARTH_KM / sphere_radius;
    let (x, y, z) = (rd("xCell")?, rd("yCell")?, rd("zCell")?);
    let (xv, yv, zv) = (rd("xVertex")?, rd("yVertex")?, rd("zVertex")?);
    let area = rd("areaCell")?;
    let dc = rd("dcEdge")?;
    let dv = rd("dvEdge")?;
    let ne: Vec<usize> = rd("nEdgesOnCell")?.iter().map(|&v| v as usize).collect();
    let coe: Vec<i64> = rd("cellsOnEdge")?.iter().map(|&v| v as i64).collect();
    let cov: Vec<i64> = rd("cellsOnVertex")?.iter().map(|&v| v as i64).collect();
    let voc: Vec<i64> = rd("verticesOnCell")?.iter().map(|&v| v as i64).collect();
    let eoc: Vec<i64> = rd("edgesOnCell")?.iter().map(|&v| v as i64).collect();
    let n_cells = ne.len();
    let n_edges = dc.len();
    let n_vert = xv.len();
    let max_edges = voc.len() / n_cells;
    let bdy: Vec<i64> = match file.read_f64("bdyMaskCell") {
        Ok(v) if v.len() == n_cells => v.iter().map(|&b| b as i64).collect(),
        _ => vec![0; n_cells],
    };
    let limited_area = bdy.iter().any(|&b| b > 0);
    let pts: Vec<V3> = (0..n_cells).map(|c| unit([x[c], y[c], z[c]])).collect();
    let vts: Vec<V3> = (0..n_vert).map(|v| unit([xv[v], yv[v], zv[v]])).collect();
    let h: Vec<f64> = area.iter().map(|&a| (2.0 * a / 3f64.sqrt()).sqrt() * len_km).collect();
    let interior: Vec<bool> = bdy.iter().map(|&b| b == 0).collect();
    let (la, lo) = (clat.to_radians(), clon.to_radians());
    let c0: V3 = [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()];
    let dist: Vec<f64> = pts.iter().map(|&p| arc(c0, p) * EARTH_KM).collect();
    let in_core: Vec<bool> = (0..n_cells).map(|c| interior[c] && core_km > 0.0 && dist[c] <= core_km).collect();

    // mean dcEdge of a cell: a spacing that does not depend on the number of sides
    let hd: Vec<f64> = (0..n_cells)
        .map(|c| {
            let mut s = 0.0;
            let mut n = 0.0;
            for k in 0..ne[c] {
                let e = eoc[c * max_edges + k];
                if e > 0 {
                    s += dc[(e - 1) as usize];
                    n += 1.0;
                }
            }
            if n > 0.0 { s / n * len_km } else { f64::NAN }
        })
        .collect();

    let hi = sorted((0..n_cells).filter(|&c| interior[c]).map(|c| h[c]).collect());
    let hc = sorted((0..n_cells).filter(|&c| in_core[c]).map(|c| h[c]).collect());

    // profile bins
    let dmax = dist.iter().cloned().fold(0.0, f64::max);
    let n_bins = (dmax / bin_km).floor() as usize + 1;
    let bin_of = |d: f64| ((d / bin_km).floor() as usize).min(n_bins - 1);
    let mut bin_h: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    let mut bin_growth = vec![0.0f64; n_bins];
    let mut bin_5 = vec![0usize; n_bins];
    let mut bin_7 = vec![0usize; n_bins];
    let mut bin_other = vec![0usize; n_bins];
    let mut bin_obtuse = vec![0usize; n_bins];
    for c in 0..n_cells {
        if !interior[c] {
            continue;
        }
        let b = bin_of(dist[c]);
        bin_h[b].push(h[c]);
        match ne[c] {
            5 => bin_5[b] += 1,
            6 => {}
            7 => bin_7[b] += 1,
            _ => bin_other[b] += 1,
        }
    }

    // edges with an interior cell on both sides
    let (mut dcmin, mut dcmin_at) = (f64::INFINITY, 0usize);
    let (mut qmin, mut qmin_at) = (f64::INFINITY, 0usize);
    let mut below01 = 0usize;
    let mut below_floor = 0usize;
    let mut growth: Vec<f64> = Vec::with_capacity(n_edges);
    let mut growth_d: Vec<f64> = Vec::with_capacity(n_edges);
    let mut gmax = (0.0f64, 0usize, 0usize);
    let mut gdmax = (0.0f64, 0usize, 0usize);
    let mut growth_core_max = 0.0f64;
    for e in 0..n_edges {
        let (a, b) = (coe[2 * e], coe[2 * e + 1]);
        if a <= 0 || b <= 0 {
            continue;
        }
        let (a, b) = ((a - 1) as usize, (b - 1) as usize);
        let d = dc[e] * len_km;
        if d < dcmin {
            dcmin = d;
            dcmin_at = e;
        }
        let q = dv[e] / dc[e];
        if q < qmin {
            qmin = q;
            qmin_at = e;
        }
        if q < 0.1 {
            below01 += 1;
        }
        if q < rw_mpas::mesh::pinch::DEFAULT_EDGE_RATIO_FLOOR {
            below_floor += 1;
        }
        if interior[a] && interior[b] {
            let g = h[a].max(h[b]) / h[a].min(h[b]);
            growth.push(g);
            if g > gmax.0 {
                gmax = (g, a, b);
            }
            let gd = hd[a].max(hd[b]) / hd[a].min(hd[b]);
            growth_d.push(gd);
            if gd > gdmax.0 {
                gdmax = (gd, a, b);
            }
            if in_core[a] && in_core[b] && g > growth_core_max {
                growth_core_max = g;
            }
            let bb = bin_of(0.5 * (dist[a] + dist[b]));
            if g > bin_growth[bb] {
                bin_growth[bb] = g;
            }
        }
    }
    let growth = sorted(growth);
    let growth_d = sorted(growth_d);

    // a cell's own edges: longest over shortest distance to a neighbour
    let mut stretch: Vec<f64> = Vec::with_capacity(n_cells);
    for c in 0..n_cells {
        if !interior[c] {
            continue;
        }
        let (mut mn, mut mx) = (f64::INFINITY, 0.0f64);
        for k in 0..ne[c] {
            let e = eoc[c * max_edges + k];
            if e > 0 {
                let d = dc[(e - 1) as usize];
                mn = mn.min(d);
                mx = mx.max(d);
            }
        }
        if mn.is_finite() && mn > 0.0 {
            stretch.push(mx / mn);
        }
    }
    let stretch = sorted(stretch);

    // sides
    let mut sides_all = std::collections::BTreeMap::<usize, usize>::new();
    let mut sides_int = std::collections::BTreeMap::<usize, usize>::new();
    let mut sides_core = std::collections::BTreeMap::<usize, usize>::new();
    for c in 0..n_cells {
        *sides_all.entry(ne[c]).or_default() += 1;
        if interior[c] {
            *sides_int.entry(ne[c]).or_default() += 1;
        }
        if in_core[c] {
            *sides_core.entry(ne[c]).or_default() += 1;
        }
    }

    // triangles of the dual (three cell centres about one vertex)
    let (mut obtuse, mut tris, mut amax, mut amin) = (0usize, 0usize, 0.0f64, 180.0f64);
    let mut obtuse_core = 0usize;
    for v in 0..n_vert {
        let (a, b, c) = (cov[3 * v], cov[3 * v + 1], cov[3 * v + 2]);
        if a <= 0 || b <= 0 || c <= 0 {
            continue;
        }
        let (ia, ib, ic) = ((a - 1) as usize, (b - 1) as usize, (c - 1) as usize);
        let (pa, pb, pc) = (pts[ia], pts[ib], pts[ic]);
        let an = [angle_deg(pa, pb, pc), angle_deg(pb, pc, pa), angle_deg(pc, pa, pb)];
        let mx = an.iter().cloned().fold(0.0, f64::max);
        let mn = an.iter().cloned().fold(180.0, f64::min);
        tris += 1;
        if mx > 90.0 {
            obtuse += 1;
            bin_obtuse[bin_of((dist[ia] + dist[ib] + dist[ic]) / 3.0)] += 1;
            if in_core[ia] && in_core[ib] && in_core[ic] {
                obtuse_core += 1;
            }
        }
        amax = amax.max(mx);
        amin = amin.min(mn);
    }

    // how far a cell centre sits from the centroid of its own Voronoi cell (no density weight), over its spacing
    let mut off: Vec<f64> = Vec::with_capacity(n_cells);
    let mut off_core: Vec<f64> = Vec::new();
    let mut off_max = (0.0f64, 0usize);
    for c in 0..n_cells {
        if !interior[c] {
            continue;
        }
        let n = ne[c];
        let mut ring: Vec<V3> = Vec::with_capacity(n);
        let mut whole = true;
        for k in 0..n {
            let v = voc[c * max_edges + k];
            if v <= 0 {
                whole = false;
                break;
            }
            ring.push(vts[(v - 1) as usize]);
        }
        if !whole || n < 3 {
            continue;
        }
        let p = pts[c];
        let mut acc = [0.0f64; 3];
        let mut wsum = 0.0;
        for k in 0..n {
            let (a, b) = (ring[k], ring[(k + 1) % n]);
            let w = 0.5 * norm(cross(sub(a, p), sub(b, p)));
            let g = [(p[0] + a[0] + b[0]) / 3.0, (p[1] + a[1] + b[1]) / 3.0, (p[2] + a[2] + b[2]) / 3.0];
            acc = [acc[0] + w * g[0], acc[1] + w * g[1], acc[2] + w * g[2]];
            wsum += w;
        }
        if wsum <= 0.0 {
            continue;
        }
        let cen = unit(acc);
        let o = arc(p, cen) * EARTH_KM / h[c];
        off.push(o);
        if in_core[c] {
            off_core.push(o);
        }
        if o > off_max.0 {
            off_max = (o, c);
        }
    }
    let off_mean = if off.is_empty() { f64::NAN } else { off.iter().sum::<f64>() / off.len() as f64 };
    let off = sorted(off);
    let off_core = sorted(off_core);

    // where the median spacing of a distance bin first passes a multiple of the finest plateau
    let fine = pct(&hi, 0.05);
    let passes: Vec<serde_json::Value> = [1.05, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0]
        .iter()
        .map(|&m| {
            let mut at = None;
            for b in 0..n_bins {
                if bin_h[b].len() >= 5 {
                    let s = sorted(bin_h[b].clone());
                    if pct(&s, 0.5) > m * fine {
                        at = Some(b as f64 * bin_km);
                        break;
                    }
                }
            }
            serde_json::json!({"times_the_fine_spacing": m, "spacing_km": r3(m * fine), "first_bin_from_km": at})
        })
        .collect();

    if let Some(p) = &profile {
        let mut text = String::from("from_km\tto_km\tcolumns\th_p05_km\th_p50_km\th_p95_km\tmax_neighbour_ratio\tfive_sided\tseven_sided\tother_sided\tobtuse_triangles\n");
        for b in 0..n_bins {
            if bin_h[b].is_empty() {
                continue;
            }
            let s = sorted(bin_h[b].clone());
            text.push_str(&format!(
                "{:.0}\t{:.0}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.4}\t{}\t{}\t{}\t{}\n",
                b as f64 * bin_km, (b + 1) as f64 * bin_km, s.len(), pct(&s, 0.05), pct(&s, 0.5), pct(&s, 0.95),
                bin_growth[b], bin_5[b], bin_7[b], bin_other[b], bin_obtuse[b]
            ));
        }
        std::fs::write(p, text).map_err(|e| format!("{p}: {e}"))?;
    }

    let where_of = |c: usize| {
        let (la, lo) = lat_lon_deg(pts[c]);
        serde_json::json!({"lat": r3(la), "lon": r3(lo), "km_from_centre": dist[c].round(), "spacing_km": r3(h[c]), "sides": ne[c]})
    };
    let edge_cell = |e: usize| (coe[2 * e].max(1) - 1) as usize;
    let rim = if limited_area {
        let ring1 = sorted((0..n_cells).filter(|&c| bdy[c] == 1).map(|c| dist[c]).collect());
        let ring1h = sorted((0..n_cells).filter(|&c| bdy[c] == 1).map(|c| h[c]).collect());
        Some(serde_json::json!({
            "boundary_ring_columns": bdy.iter().filter(|&&b| b > 0).count(),
            "rings": bdy.iter().cloned().max().unwrap_or(0),
            "innermost_ring_km_from_centre_min_p50_max": [pct(&ring1, 0.0).round(), pct(&ring1, 0.5).round(), pct(&ring1, 1.0).round()],
            "innermost_ring_spacing_km_min_p50_max": [r3(pct(&ring1h, 0.0)), r3(pct(&ring1h, 0.5)), r3(pct(&ring1h, 1.0))]}))
    } else {
        None
    };
    let report = serde_json::json!({
        "label": label,
        "grid": grid,
        "centre_deg": [clat, clon],
        "core_km": core_km,
        "limited_area": limited_area,
        "columns": n_cells,
        "interior_columns": interior.iter().filter(|&&b| b).count(),
        "columns_inside_core": in_core.iter().filter(|&&b| b).count(),
        "edges": n_edges,
        "vertices": n_vert,
        "area_km2": (area.iter().sum::<f64>() * len_km * len_km).round(),
        "spacing_km_min_p01_p05_p25_p50_p75_p95_p99_max": [r3(pct(&hi, 0.0)), r3(pct(&hi, 0.01)), r3(pct(&hi, 0.05)), r3(pct(&hi, 0.25)), r3(pct(&hi, 0.5)), r3(pct(&hi, 0.75)), r3(pct(&hi, 0.95)), r3(pct(&hi, 0.99)), r3(pct(&hi, 1.0))],
        "core_spacing_km_min_p01_p50_p99_max": [r3(pct(&hc, 0.0)), r3(pct(&hc, 0.01)), r3(pct(&hc, 0.5)), r3(pct(&hc, 0.99)), r3(pct(&hc, 1.0))],
        "median_spacing_first_passes": passes,
        "neighbour_spacing_ratio_by_area_p50_p99_p999_max": [pct(&growth, 0.5), pct(&growth, 0.99), pct(&growth, 0.999), gmax.0],
        "largest_ratio_by_area_pair": [where_of(gmax.1), where_of(gmax.2)],
        "largest_ratio_by_area_inside_core": growth_core_max,
        "neighbour_spacing_ratio_by_mean_dcEdge_p50_p99_p999_max": [pct(&growth_d, 0.5), pct(&growth_d, 0.99), pct(&growth_d, 0.999), gdmax.0],
        "largest_ratio_by_mean_dcEdge_pair": [where_of(gdmax.1), where_of(gdmax.2)],
        "cell_longest_over_shortest_dcEdge_p50_p99_max": [pct(&stretch, 0.5), pct(&stretch, 0.99), pct(&stretch, 1.0)],
        "sides_all_columns": sides_all,
        "sides_interior_columns": sides_int,
        "sides_core_columns": sides_core,
        "triangles": tris,
        "obtuse_triangles": obtuse,
        "obtuse_triangles_inside_core": obtuse_core,
        "triangle_angle_deg_min_max": [r3(amin), r3(amax)],
        "centre_to_voronoi_centroid_over_spacing_mean_p50_p99_max": [off_mean, pct(&off, 0.5), pct(&off, 0.99), off_max.0],
        "centre_to_voronoi_centroid_over_spacing_core_p50_p99_max": [pct(&off_core, 0.5), pct(&off_core, 0.99), pct(&off_core, 1.0)],
        "largest_centroid_offset_at": where_of(off_max.1),
        "smallest_dcEdge_m": (dcmin * 1000.0 * 10.0).round() / 10.0,
        "smallest_dcEdge_at": where_of(edge_cell(dcmin_at)),
        "smallest_dvEdge_over_dcEdge": qmin,
        "smallest_dvEdge_over_dcEdge_at": where_of(edge_cell(qmin_at)),
        "edges_dvEdge_over_dcEdge_below_0.1": below01,
        "edges_dvEdge_over_dcEdge_below_0.15": below_floor,
        "rim": rim,
        "seconds": t0.elapsed().as_secs_f64(),
    });
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{text}");
    if let Some(o) = out {
        std::fs::write(&o, &text).map_err(|e| format!("{o}: {e}"))?;
    }
    Ok(())
}

/// `--wind-test`: see the head of this file.
fn wind_test(args: &[String]) -> Result<(), String> {
    use rw_mpas::mesh::windtest::{ErrorNorms, FlowErrors, OperatorMesh, WindTest, run};
    let mut grids: Vec<String> = Vec::new();
    let (mut out, mut sites_from, mut dt, mut centre) = (None, None, None, None);
    let mut floor = rw_mpas::mesh::pinch::DEFAULT_EDGE_RATIO_FLOOR;
    let mut i = 0;
    while i < args.len() {
        let word = args[i].as_str();
        let value = |k: usize| {
            args.get(i + k).cloned().ok_or_else(|| format!("{word} needs {k} value(s)"))
        };
        let number = |k: usize| -> Result<f64, String> {
            value(k)?.parse().map_err(|_| format!("{word}: \"{}\" is not a number", args[i + k]))
        };
        match word {
            "--wind-test" => i += 1,
            "--grid" => { grids.push(value(1)?); i += 2; }
            "--out" => { out = Some(value(1)?); i += 2; }
            "--wind-sites-from" => { sites_from = Some(value(1)?); i += 2; }
            "--wind-dt" => { dt = Some(number(1)?); i += 2; }
            "--edge-ratio-floor" => { floor = number(1)?; i += 2; }
            "--centre" => { centre = Some((number(1)?, number(2)?)); i += 3; }
            other => return Err(format!("unknown argument {other} beside --wind-test")),
        }
    }
    if grids.is_empty() {
        return Err("--wind-test needs at least one --grid".to_string());
    }
    let (la, lo) = centre.ok_or("--centre LAT LON is required")?;
    let centre: V3 = {
        let (la, lo) = (la.to_radians(), lo.to_radians());
        [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()]
    };
    let sites: Vec<V3> = match &sites_from {
        Some(p) => {
            let m = OperatorMesh::read(std::path::Path::new(p))?;
            (0..m.dc.len()).filter(|&e| m.dv[e] / m.dc[e] < floor).map(|e| m.edge_xyz[e]).collect()
        }
        None => Vec::new(),
    };
    // One time step for the family is the finest grid's, so it is read first.
    let dt = match dt {
        Some(v) => v,
        None => {
            let mut shortest = f64::INFINITY;
            for g in &grids {
                let m = OperatorMesh::read(std::path::Path::new(g))?;
                shortest = shortest.min(m.dc.iter().cloned().fold(f64::INFINITY, f64::min));
            }
            6.0 * shortest / 1000.0
        }
    };
    let mut results: Vec<WindTest> = Vec::new();
    for g in &grids {
        let m = OperatorMesh::read(std::path::Path::new(g))?;
        let t = run(&m, centre, floor, dt, &sites);
        println!(
            "{g}: {} columns, smallest dvEdge/dcEdge {:.4}, {} edges under {floor}",
            t.columns, t.min_dv_over_dc, t.edges_under_floor
        );
        for (name, rows) in [("all edges", &t.all), ("at the pinches", &t.at_pinches), ("at the named places", &t.at_named_sites)] {
            for r in rows.iter() {
                let p = |e: &ErrorNorms| format!("{:.3e}/{:.3e}", e.l2, e.max);
                println!(
                    "  {name}, degree {:2}: wind {}  vorticity {}  its gradient {} (32-bit {})  rotational term {} apvm {} apvm dt~h {}",
                    r.harmonic_degree,
                    p(&r.tangential_wind),
                    p(&r.corner_vorticity),
                    p(&r.vorticity_gradient_along_edge),
                    p(&r.vorticity_gradient_along_edge_f32),
                    p(&r.rotational_term_no_apvm),
                    p(&r.rotational_term_apvm_one_dt),
                    p(&r.rotational_term_apvm_dt_with_spacing)
                );
            }
        }
        results.push(t);
    }
    let order = |a: f64, b: f64| ((a / b).log2() * 1000.0).round() / 1000.0;
    let fields: [(&str, fn(&FlowErrors) -> ErrorNorms); 6] = [
        ("tangential_wind", |r| r.tangential_wind),
        ("corner_vorticity", |r| r.corner_vorticity),
        ("vorticity_gradient_along_edge", |r| r.vorticity_gradient_along_edge),
        ("rotational_term_no_apvm", |r| r.rotational_term_no_apvm),
        ("rotational_term_apvm_one_dt", |r| r.rotational_term_apvm_one_dt),
        ("rotational_term_apvm_dt_with_spacing", |r| r.rotational_term_apvm_dt_with_spacing),
    ];
    let mut orders = Vec::new();
    for pair in results.windows(2) {
        for (a, b) in pair[0].all.iter().zip(&pair[1].all) {
            let mut row = serde_json::Map::new();
            row.insert("from_columns".into(), pair[0].columns.into());
            row.insert("to_columns".into(), pair[1].columns.into());
            row.insert("harmonic_degree".into(), a.harmonic_degree.into());
            for (name, get) in &fields {
                let (x, y) = (get(a), get(b));
                row.insert((*name).into(), serde_json::json!({"l2": order(x.l2, y.l2), "max": order(x.max, y.max)}));
            }
            orders.push(serde_json::Value::Object(row));
        }
    }
    let report = serde_json::json!({
        "grids": grids, "centre_deg": [la, lo], "edge_ratio_floor": floor, "sites_from": sites_from,
        "errors_are": "area-weighted root mean square and largest absolute error, over the largest exact value",
        "results": results, "observed_order_halving_the_spacing": orders,
    });
    if let Some(o) = out {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(&o, text).map_err(|e| format!("{o}: {e}"))?;
    }
    Ok(())
}
