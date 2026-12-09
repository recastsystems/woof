//! Geometry version 2: the finishing relaxation and the triangle census.
//!
//! THE DEFECT THIS EXISTS FOR (measured 2026-11-18 on the 96-to-3 km globe with
//! a 1,000 km core): the ladder shipped 1,080 obtuse Delaunay triangles, a
//! worst interior angle of 104 degrees and a centre-to-centroid distance of
//! 2 % of a cell at the 99th percentile in the core, against 0 triangles,
//! 88 degrees and 0.08 % in the published 60-to-3 km mesh. Each level's anneal
//! stops on the MEAN residual, which the perfect crystal dominates, so the few
//! thousand cells around each defect are left far from their centroids; and
//! the surgery that follows moves points again and is followed only by a local
//! polish. An obtuse triangle puts a cell's vertex outside the triangle that
//! owns it, which is what the C-grid's vorticity and kinetic-energy averages
//! assume does not happen.
//!
//! What this stage does: plain centroidal sweeps of the WHOLE mesh under the
//! spec's own density, with the Delaunay repaired after every sweep, until no
//! obtuse triangle is left and the worst angle has stopped improving. The
//! point count never changes here.

use rayon::prelude::*;
use serde::Serialize;

use crate::error::{MpasError, MpasResult};
use crate::mesh::density::DensityField;
use crate::mesh::derive::Rings;
use crate::mesh::geom::{V3, add, cross, dot, scale, sub, unit};
use crate::mesh::hull::{delaunay_triangulation, repair_or_rebuild};

/// Which geometry the generator builds.
///
/// `V1` is the ladder every attested mesh was made on, and it is the default:
/// its bytes do not move. `V2` adds this module's stages. The word goes in the
/// receipt only when it is not `V1`, so a `V1` file is the same file it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Geometry {
    #[default]
    V1,
    V2,
}

impl Geometry {
    pub fn parse(s: &str) -> Result<Geometry, String> {
        match s {
            "1" | "v1" => Ok(Geometry::V1),
            "2" | "v2" => Ok(Geometry::V2),
            other => Err(format!(
                "--geometry takes 1 or 2, not \"{other}\". 1 is the ladder every attested mesh was built on (the default); 2 adds the finishing relaxation that leaves no obtuse triangle"
            )),
        }
    }
    pub fn number(self) -> u32 {
        match self {
            Geometry::V1 => 1,
            Geometry::V2 => 2,
        }
    }
}

/// The triangles of a point set, counted.
#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct TriangleCensus {
    /// Delaunay triangles with an interior angle over 90 degrees.
    pub obtuse_triangles: usize,
    /// The largest interior angle anywhere, in degrees.
    pub max_angle_deg: f64,
}

fn tangent_towards(p: V3, q: V3) -> Option<V3> {
    let d = dot(p, q);
    unit(sub(q, [p[0] * d, p[1] * d, p[2] * d]))
}

fn angle_at(p: V3, q: V3, r: V3) -> f64 {
    match (tangent_towards(p, q), tangent_towards(p, r)) {
        (Some(u), Some(w)) => {
            let s = cross(u, w);
            (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().atan2(dot(u, w))
        }
        _ => 0.0,
    }
}

/// The largest interior angle of the spherical triangle `(a, b, c)`, radians.
/// The same arithmetic as `validate::well_centredness`, so the generator and
/// the gate count the same triangles.
pub fn largest_angle(a: V3, b: V3, c: V3) -> f64 {
    angle_at(a, b, c).max(angle_at(b, c, a)).max(angle_at(c, a, b))
}

/// Count the obtuse triangles of a triangulation given as rings. Each triangle
/// is visited once, from its smallest cell index.
pub fn triangle_census(points: &[V3], rings: &Rings) -> TriangleCensus {
    let right = std::f64::consts::FRAC_PI_2;
    let per_cell: Vec<(usize, f64)> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            let ring = rings.ring(i);
            let deg = ring.len();
            let mut n = 0usize;
            let mut worst = 0.0f64;
            for k in 0..deg {
                let a = ring[k] as usize;
                let b = ring[(k + 1) % deg] as usize;
                if a < i || b < i {
                    continue;
                }
                let g = largest_angle(points[i], points[a], points[b]);
                if g > right {
                    n += 1;
                }
                worst = worst.max(g);
            }
            (n, worst)
        })
        .collect();
    let mut obtuse = 0usize;
    let mut worst = 0.0f64;
    for (n, w) in per_cell {
        obtuse += n;
        worst = worst.max(w);
    }
    TriangleCensus {
        obtuse_triangles: obtuse,
        max_angle_deg: worst.to_degrees(),
    }
}

/// How the local finish is driven.
#[derive(Debug, Clone, Copy)]
pub struct LocalOptions {
    /// Ring distance from an irregular cell that is relaxed with it.
    pub radius: usize,
    /// Sweeps between two looks at where the irregular cells are.
    pub sweeps_per_round: usize,
    /// Rounds at most.
    pub max_rounds: usize,
    /// A round whose largest move, over spacing, is under this has settled.
    pub settled: f64,
    /// The smallest cell-edge ratio the finish works towards.
    pub q_target: f64,
}

impl Default for LocalOptions {
    fn default() -> Self {
        LocalOptions {
            radius: 6,
            sweeps_per_round: 25,
            max_rounds: 24,
            settled: 2e-4,
            q_target: 0.08,
        }
    }
}

/// What a local finish did.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct LocalReport {
    pub rounds: usize,
    pub sweeps: usize,
    pub active_cells: usize,
    pub census: TriangleCensus,
    pub min_dv_over_dc: f64,
    pub largest_move_over_h: f64,
}

/// The cells within `radius` ring steps of any seed.
fn neighbourhood(rings: &Rings, seeds: &[usize], radius: usize) -> Vec<bool> {
    let mut active = vec![false; rings.n_cells()];
    let mut frontier: Vec<usize> = Vec::with_capacity(seeds.len());
    for &s in seeds {
        if !active[s] {
            active[s] = true;
            frontier.push(s);
        }
    }
    for _ in 0..radius {
        let mut next = Vec::with_capacity(frontier.len() * 2);
        for &c in &frontier {
            for &n in rings.ring(c) {
                let n = n as usize;
                if !active[n] {
                    active[n] = true;
                    next.push(n);
                }
            }
        }
        frontier = next;
    }
    active
}

/// The cells a local finish starts from: every cell that is not a hexagon,
/// every corner of an obtuse triangle, both ends of every edge whose cell-edge
/// ratio is under `q_target`.
fn irregular_sites(points: &[V3], rings: &Rings, q_target: f64) -> Vec<usize> {
    let right = std::f64::consts::FRAC_PI_2;
    let mut seeds: Vec<usize> = (0..points.len())
        .into_par_iter()
        .filter(|&i| {
            let ring = rings.ring(i);
            let deg = ring.len();
            if deg != 6 {
                return true;
            }
            (0..deg).any(|k| {
                let a = ring[k] as usize;
                let b = ring[(k + 1) % deg] as usize;
                largest_angle(points[i], points[a], points[b]) > right
            })
        })
        .collect();
    for r in crate::mesh::surgery::quads_below(points, rings, q_target) {
        seeds.push(r.i as usize);
        seeds.push(r.j as usize);
    }
    seeds.sort_unstable();
    seeds.dedup();
    seeds
}

/// THE LOCAL FINISH: centroidal sweeps of the cells around every irregular
/// cell only, until they stop moving.
///
/// WHY IT EXISTS. A doubling leaves the regular crystal converged (its cells
/// were centroidal and stay nearly so) and leaves each 5-7 pair far from rest:
/// the pair it inherits is twice as strong in the new cells' units and has to
/// come apart into two. MEASURED on the 96-to-3 km globe: the levels relaxed
/// all the way (2,516 to 40,226 cells, 590 to 1,500 whole-mesh sweeps) end
/// with 0 to 3 obtuse triangles and a smallest cell-edge ratio over 0.11; the
/// last two levels, which can afford 250 and 20 whole-mesh sweeps, end with 4
/// and 17 obtuse triangles and ratios of 0.008 and 0.0006. The sweeps those
/// levels are short of are needed by about one cell in fifty.
pub fn finish_local<F: DensityField + Sync>(
    points: &mut Vec<V3>,
    field: &F,
    opts: &LocalOptions,
) -> MpasResult<(Rings, LocalReport)> {
    let mut tri = delaunay_triangulation(points)?;
    let mut rings = tri.rings()?;
    let mut rounds = 0usize;
    let mut sweeps = 0usize;
    let mut active_cells = 0usize;
    let mut largest = 0.0f64;
    for round in 0..opts.max_rounds {
        let seeds = irregular_sites(points, &rings, opts.q_target);
        let active = neighbourhood(&rings, &seeds, opts.radius);
        let list: Vec<usize> = (0..points.len()).filter(|&i| active[i]).collect();
        active_cells = list.len();
        if list.is_empty() {
            break;
        }
        rounds = round + 1;
        largest = 0.0;
        for _ in 0..opts.sweeps_per_round {
            let step: Vec<(V3, f64)> = list
                .par_iter()
                .map(|&i| crate::mesh::lloyd::cell_step(points, &rings, field, i))
                .collect();
            let worst = step.iter().map(|(_, r)| *r).fold(0.0f64, f64::max);
            for (&i, (c, _)) in list.iter().zip(step.iter()) {
                points[i] = *c;
            }
            repair_or_rebuild(points, &mut tri)?;
            rings = tri.rings()?;
            sweeps += 1;
            largest = worst;
        }
        if largest < opts.settled {
            break;
        }
    }
    let census = triangle_census(points, &rings);
    let (q, _) = crate::mesh::surgery::min_dv_over_dc(points, &rings);
    Ok((
        rings,
        LocalReport {
            rounds,
            sweeps,
            active_cells,
            census,
            min_dv_over_dc: q,
            largest_move_over_h: largest,
        },
    ))
}

/// How the acute finish is driven.
#[derive(Debug, Clone, Copy)]
pub struct AcuteOptions {
    /// A triangle whose largest angle is over this many degrees is worked on.
    pub flag_deg: f64,
    /// A triangle worked on is brought to this many degrees.
    pub goal_deg: f64,
    /// Looks at the whole triangulation, at most.
    pub max_rounds: usize,
    /// Passes over one look's triangles before the triangulation is repaired.
    pub passes_per_round: usize,
    /// No two neighbouring cell centres are left closer than this share of
    /// the spacing asked between them; 0 turns it off. WHAT IT IS FOR: the
    /// model's step limit is set by the one shortest edge of the mesh, and the
    /// cells round a 5-sided cell sit closer than the spacing (2,269 to
    /// 2,415 m in a 3 km core over six builds measured 2026-11-18, where
    /// hrrrv5's 20 s deck needs 2,160 m). 0.79 holds 2,370 m, a 10 % margin.
    pub edge_floor: f64,
}

impl Default for AcuteOptions {
    fn default() -> Self {
        AcuteOptions {
            flag_deg: 87.0,
            goal_deg: 85.0,
            max_rounds: 400,
            passes_per_round: 6,
            edge_floor: 0.79,
        }
    }
}

/// What the acute finish did, for the receipt.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct AcuteReport {
    pub flag_deg: f64,
    pub goal_deg: f64,
    pub rounds: usize,
    /// Triangles over the flag angle before any point moved.
    pub triangles_flagged: usize,
    /// Triangle corrections applied in all.
    pub corrections: usize,
    pub edge_floor: f64,
    /// Neighbour pairs closer than the floor before any point moved, and
    /// pair corrections applied in all.
    pub short_edges_flagged: usize,
    pub edge_corrections: usize,
    /// The smallest centre-to-centre distance over the spacing asked there.
    pub smallest_edge_over_spacing_after: f64,
    pub cells_moved: usize,
    /// The largest distance any cell centre was moved, over its mean distance
    /// to its neighbours.
    pub largest_move_over_spacing: f64,
    pub before: TriangleCensus,
    pub after: TriangleCensus,
    pub min_dv_over_dc_after: f64,
    pub acute_seconds: f64,
}

/// The largest interior angle of the flat triangle `(a, b, c)` and the corner
/// it is at (0, 1 or 2).
fn largest_flat_angle(p: [V3; 3]) -> (f64, usize) {
    let mut best = (0.0f64, 0usize);
    for k in 0..3 {
        let u = sub(p[(k + 1) % 3], p[k]);
        let w = sub(p[(k + 2) % 3], p[k]);
        let s = cross(u, w);
        let g = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().atan2(dot(u, w));
        if g > best.0 {
            best = (g, k);
        }
    }
    best
}

/// Bring the largest angle of one triangle down to `goal` by the smallest
/// movement of its three corners that does it (to first order): the corner
/// with the large angle steps back from the opposite edge, and the two ends of
/// that edge step towards each other around it. Returns whether it moved them.
fn close_angle(points: &mut [V3], t: [u32; 3], over: f64, goal: f64) -> bool {
    let idx = [t[0] as usize, t[1] as usize, t[2] as usize];
    let p = [points[idx[0]], points[idx[1]], points[idx[2]]];
    let (theta, k) = largest_flat_angle(p);
    if theta <= over {
        return false;
    }
    let (ia, ib, ic) = (k, (k + 1) % 3, (k + 2) % 3);
    let u = sub(p[ib], p[ia]);
    let w = sub(p[ic], p[ia]);
    let (lu, lw) = (dot(u, u).sqrt(), dot(w, w).sqrt());
    if !(lu > 0.0 && lw > 0.0) {
        return false;
    }
    let (uh, wh) = (scale(u, 1.0 / lu), scale(w, 1.0 / lw));
    let (sin, cos) = theta.sin_cos();
    if sin < 1e-6 {
        return false;
    }
    // d(theta)/dB and d(theta)/dC; d(theta)/dA is minus their sum.
    let gb = scale(sub(wh, scale(uh, cos)), -1.0 / (sin * lu));
    let gc = scale(sub(uh, scale(wh, cos)), -1.0 / (sin * lw));
    let ga = scale(add(gb, gc), -1.0);
    let g2 = dot(ga, ga) + dot(gb, gb) + dot(gc, gc);
    if !(g2 > 0.0) {
        return false;
    }
    let step = -(theta - goal) / g2;
    for (i, g) in [(ia, ga), (ib, gb), (ic, gc)] {
        if let Some(q) = unit(add(p[i], scale(g, step))) {
            points[idx[i]] = q;
        }
    }
    true
}

/// Every triangle whose largest angle is over `flag`, each once, in cell
/// order.
fn triangles_over(points: &[V3], rings: &Rings, flag: f64) -> Vec<[u32; 3]> {
    (0..points.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let ring = rings.ring(i);
            let deg = ring.len();
            (0..deg).filter_map(move |k| {
                let a = ring[k] as usize;
                let b = ring[(k + 1) % deg] as usize;
                if a < i || b < i {
                    return None;
                }
                if largest_angle(points[i], points[a], points[b]) > flag {
                    Some([i as u32, a as u32, b as u32])
                } else {
                    None
                }
            })
        })
        .collect()
}

/// Every neighbour pair closer than `floor` times the spacing asked at its
/// middle, each once, with the distance it should have (radians).
fn edges_under<F: DensityField + Sync>(
    points: &[V3],
    rings: &Rings,
    field: &F,
    floor: f64,
) -> Vec<(u32, u32, f64)> {
    let r = crate::mesh::geom::EARTH_RADIUS_M;
    (0..points.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            rings.ring(i).iter().filter_map(move |&j| {
                let j = j as usize;
                if j < i {
                    return None;
                }
                let mid = unit(add(points[i], points[j]))?;
                let want = floor * field.spacing_m(mid) / r;
                if crate::mesh::geom::arc(points[i], points[j]) < want {
                    Some((i as u32, j as u32, want))
                } else {
                    None
                }
            })
        })
        .collect()
}

/// The smallest neighbour distance over the spacing asked at its middle.
fn smallest_edge_over_spacing<F: DensityField + Sync>(points: &[V3], rings: &Rings, field: &F) -> f64 {
    let r = crate::mesh::geom::EARTH_RADIUS_M;
    (0..points.len())
        .into_par_iter()
        .map(|i| {
            rings
                .ring(i)
                .iter()
                .filter(|&&j| (j as usize) > i)
                .filter_map(|&j| {
                    let j = j as usize;
                    let mid = unit(add(points[i], points[j]))?;
                    Some(crate::mesh::geom::arc(points[i], points[j]) * r / field.spacing_m(mid))
                })
                .fold(f64::INFINITY, f64::min)
        })
        .reduce(|| f64::INFINITY, f64::min)
}

/// THE ACUTE FINISH: the last obtuse triangles are closed directly.
///
/// WHY IT EXISTS. A centroidal mesh is not promised acute triangles. MEASURED
/// on the 96-to-3 km globe (2026-11-18): the small globes relaxed all the way
/// (2,516 and 10,058 cells, over 1,000 sweeps each) still held 3 and 1 obtuse
/// triangles, and the finished 643,587 cells held 11 to 33 however the levels
/// were relaxed, every one beside a 5- or 7-sided cell and the worst at 94 to
/// 104 degrees. No amount of centroidal relaxation takes those to zero, and
/// the count-changing surgery that follows only looks at short edges.
///
/// WHAT IT DOES. Each triangle with an angle over `flag_deg` has its three
/// corners moved by the smallest amount that brings the angle to `goal_deg`;
/// the Delaunay triangulation is repaired and the mesh is looked at again,
/// until no triangle is over the flag. It moves a few hundred cell centres of
/// the mesh by a few percent of a cell, and leaves every other cell where the
/// relaxation put it. Because an edge's cell-edge ratio is half the sum of the
/// cotangents of the two angles facing it, a mesh with no angle over
/// `flag_deg` also has no ratio under `cot(flag_deg)` (0.052 at 87 degrees):
/// the same finish clears the short edges.
pub fn finish_acute<F: DensityField + Sync>(
    points: &mut Vec<V3>,
    field: &F,
    opts: &AcuteOptions,
    mut progress: impl FnMut(&str),
) -> MpasResult<(Rings, AcuteReport)> {
    let started = std::time::Instant::now();
    let original = points.clone();
    let mut tri = delaunay_triangulation(points)?;
    let mut rings = tri.rings()?;
    let before = triangle_census(points, &rings);
    let flag = opts.flag_deg.to_radians();
    let goal = opts.goal_deg.to_radians();
    let over = 0.5 * (flag + goal);
    let mut rounds = 0usize;
    let mut flagged_first = 0usize;
    let mut corrections = 0usize;
    let mut short_first = 0usize;
    let mut edge_corrections = 0usize;
    for round in 0..opts.max_rounds {
        let list = triangles_over(points, &rings, flag);
        let short = if opts.edge_floor > 0.0 {
            edges_under(points, &rings, field, opts.edge_floor)
        } else {
            Vec::new()
        };
        if round == 0 {
            flagged_first = list.len();
            short_first = short.len();
        }
        if list.is_empty() && short.is_empty() {
            break;
        }
        rounds = round + 1;
        for pass in 0..opts.passes_per_round {
            let mut moved = 0usize;
            for t in &list {
                // The first pass corrects every listed triangle; later passes
                // only those the corrections beside them pushed back up.
                let bar = if pass == 0 { goal } else { over };
                if close_angle(points, *t, bar, goal) {
                    moved += 1;
                }
            }
            corrections += moved;
            if moved == 0 {
                break;
            }
        }
        // Each close pair steps apart along its own line, half each, to a
        // hair over the floor.
        for &(i, j, want) in &short {
            let (pi, pj) = (points[i as usize], points[j as usize]);
            let d = crate::mesh::geom::arc(pi, pj);
            if d >= want {
                continue;
            }
            if let Some(u) = unit(sub(pj, pi)) {
                let half = 0.5 * (want * 1.004 - d);
                if let (Some(a), Some(b)) = (unit(sub(pi, scale(u, half))), unit(add(pj, scale(u, half)))) {
                    points[i as usize] = a;
                    points[j as usize] = b;
                    edge_corrections += 1;
                }
            }
        }
        repair_or_rebuild(points, &mut tri)?;
        rings = tri.rings()?;
        if round < 5 || (round + 1) % 20 == 0 {
            let c = triangle_census(points, &rings);
            progress(&format!(
                "ACUTE\t{}\t{}\t{}\t{}\t{:.3}",
                round + 1,
                list.len(),
                short.len(),
                c.obtuse_triangles,
                c.max_angle_deg
            ));
        }
    }
    let after = triangle_census(points, &rings);
    let (q, _) = crate::mesh::surgery::min_dv_over_dc(points, &rings);
    let moves: Vec<f64> = (0..points.len())
        .into_par_iter()
        .filter(|&i| points[i] != original[i])
        .map(|i| {
            let ring = rings.ring(i);
            let mean = ring.iter().map(|&j| crate::mesh::geom::arc(points[i], points[j as usize])).sum::<f64>()
                / ring.len().max(1) as f64;
            if mean > 0.0 { crate::mesh::geom::arc(points[i], original[i]) / mean } else { 0.0 }
        })
        .collect();
    let report = AcuteReport {
        flag_deg: opts.flag_deg,
        goal_deg: opts.goal_deg,
        rounds,
        triangles_flagged: flagged_first,
        corrections,
        edge_floor: opts.edge_floor,
        short_edges_flagged: short_first,
        edge_corrections,
        smallest_edge_over_spacing_after: smallest_edge_over_spacing(points, &rings, field),
        cells_moved: moves.len(),
        largest_move_over_spacing: moves.iter().cloned().fold(0.0f64, f64::max),
        before,
        after,
        min_dv_over_dc_after: q,
        acute_seconds: started.elapsed().as_secs_f64(),
    };
    progress(&format!(
        "ACUTED\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{:.4}\t{}\t{:.3}\t{}\t{:.3}\t{:.4e}\t{:.2}",
        report.rounds,
        report.triangles_flagged,
        report.corrections,
        report.short_edges_flagged,
        report.edge_corrections,
        report.smallest_edge_over_spacing_after,
        report.cells_moved,
        report.largest_move_over_spacing,
        before.obtuse_triangles,
        before.max_angle_deg,
        after.obtuse_triangles,
        after.max_angle_deg,
        q,
        report.acute_seconds
    ));
    Ok((rings, report))
}

/// How long the finishing relaxation may run.
#[derive(Debug, Clone, Copy)]
pub struct PolishOptions {
    /// Hard sweep budget.
    pub max_sweeps: usize,
    /// Sweeps to keep going after the last obtuse triangle went, so the mesh
    /// is not left one flip away from having one again.
    pub settle_sweeps: usize,
    /// Over-relaxation; 1.0 is plain Lloyd.
    pub omega: f64,
    /// Stop early once the worst angle is under this many degrees and the mean
    /// residual is under `tolerance`.
    pub target_angle_deg: f64,
    pub tolerance: f64,
}

impl Default for PolishOptions {
    fn default() -> Self {
        PolishOptions {
            max_sweeps: 400,
            settle_sweeps: 20,
            omega: 1.0,
            target_angle_deg: 89.0,
            tolerance: 2e-4,
        }
    }
}

/// What the finishing relaxation measured, for the receipt.
#[derive(Debug, Clone, Serialize)]
pub struct PolishReport {
    pub geometry: u32,
    pub sweeps: usize,
    pub before: TriangleCensus,
    pub after: TriangleCensus,
    pub mean_delta_over_h_before: f64,
    pub mean_delta_over_h_after: f64,
    pub max_delta_over_h_after: f64,
    pub min_dv_over_dc_before: f64,
    pub min_dv_over_dc_after: f64,
    pub polish_seconds: f64,
    /// The acute finish, where it ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acute: Option<AcuteReport>,
    /// The ramp the field was built as, where there was one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ramp: Option<crate::mesh::ramp::RampReport>,
}

/// Relax the whole mesh under `field` until no obtuse triangle is left.
///
/// Returns the rings of the returned points. The best iterate is kept: fewest
/// obtuse triangles first, then the smallest worst angle.
pub fn polish<F: DensityField + Sync>(
    points: &mut Vec<V3>,
    field: &F,
    opts: &PolishOptions,
    mut progress: impl FnMut(&str),
) -> MpasResult<(Rings, PolishReport)> {
    let started = std::time::Instant::now();
    let mut tri = delaunay_triangulation(points)?;
    let mut rings = tri.rings()?;
    let before = triangle_census(points, &rings);
    let (q_before, _) = crate::mesh::surgery::min_dv_over_dc(points, &rings);

    let mut best_points = points.clone();
    let mut best = before;
    let mut best_sweep = 0usize;
    let mut mean_before = f64::NAN;
    let mut mean_last = f64::NAN;
    let mut worst_last = f64::NAN;
    let mut sweeps = 0usize;
    let mut clean_run = 0usize;

    for sweep in 1..=opts.max_sweeps {
        let step: Vec<(V3, f64)> = (0..points.len())
            .into_par_iter()
            .map(|i| crate::mesh::lloyd::cell_step(points, &rings, field, i))
            .collect();
        let mean = step.iter().map(|(_, r)| *r).sum::<f64>() / step.len() as f64;
        let worst = step.iter().map(|(_, r)| *r).fold(0.0f64, f64::max);
        if sweep == 1 {
            mean_before = mean;
        }
        mean_last = mean;
        worst_last = worst;
        points
            .par_iter_mut()
            .zip(step.par_iter())
            .for_each(|(p, (c, _))| {
                *p = if opts.omega == 1.0 {
                    *c
                } else {
                    let d = sub(*c, *p);
                    unit(add(*p, scale(d, opts.omega))).unwrap_or(*c)
                };
            });
        repair_or_rebuild(points, &mut tri)?;
        rings = tri.rings()?;
        let census = triangle_census(points, &rings);
        sweeps = sweep;
        let better = census.obtuse_triangles < best.obtuse_triangles
            || (census.obtuse_triangles == best.obtuse_triangles
                && census.max_angle_deg < best.max_angle_deg);
        if better {
            best = census;
            best_points.clone_from(points);
            best_sweep = sweep;
        }
        if sweep <= 5 || sweep % 10 == 0 || census.obtuse_triangles == 0 {
            progress(&format!(
                "POLISH\t{sweep}\t{}\t{:.3}\t{:.4e}\t{:.4e}",
                census.obtuse_triangles, census.max_angle_deg, mean, worst
            ));
        }
        if census.obtuse_triangles == 0 {
            clean_run += 1;
        } else {
            clean_run = 0;
        }
        if clean_run >= opts.settle_sweeps
            && (census.max_angle_deg <= opts.target_angle_deg || mean < opts.tolerance)
        {
            break;
        }
    }

    // Hand back the best iterate, with the triangulation that belongs to it.
    if best_sweep != sweeps {
        points.clone_from(&best_points);
        rings = crate::mesh::hull::delaunay_rings(points)?;
    }
    let after = triangle_census(points, &rings);
    if after != best && best_sweep != 0 {
        return Err(MpasError::Refusal(format!(
            "the finishing relaxation's best iterate read {} obtuse triangles and {:.3} degrees when it was taken and {} and {:.3} when its triangulation was rebuilt: the two triangulations of one point set disagree, so the census cannot be trusted",
            best.obtuse_triangles, best.max_angle_deg, after.obtuse_triangles, after.max_angle_deg
        )));
    }
    let (q_after, _) = crate::mesh::surgery::min_dv_over_dc(points, &rings);
    let report = PolishReport {
        geometry: Geometry::V2.number(),
        sweeps,
        before,
        after,
        mean_delta_over_h_before: mean_before,
        mean_delta_over_h_after: mean_last,
        max_delta_over_h_after: worst_last,
        min_dv_over_dc_before: q_before,
        min_dv_over_dc_after: q_after,
        polish_seconds: started.elapsed().as_secs_f64(),
        acute: None,
        ramp: None,
    };
    progress(&format!(
        "POLISHED\t{}\t{}\t{:.3}\t{}\t{:.3}\t{:.4e}\t{:.2}",
        sweeps,
        before.obtuse_triangles,
        before.max_angle_deg,
        after.obtuse_triangles,
        after.max_angle_deg,
        q_after,
        report.polish_seconds
    ));
    Ok((rings, report))
}
