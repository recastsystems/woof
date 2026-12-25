//! Geometry version 2's construction: a small graded globe, doubled whole.
//!
//! WHY VERSION 1 IS ROUGH (measured 2026-11-18, the 96-to-3 km globe with a
//! 1,000 km core: 14,627 cells that are not hexagons and 1,080 obtuse
//! triangles, against 284 and 0 in the published 60-to-3 km mesh):
//!
//! * The ladder refines by splitting edges only where the field asks, so each
//!   halving joins a crystal of spacing `h` to one of `2h` along a line, and
//!   that line is one 5-7 pair per coarse cell (about 2,500 pairs here). No
//!   relaxation removes a wall of pairs.
//! * The level-0 globe is a subdivided icosahedron projected radially, whose
//!   cells differ in area by a factor of two; the ladder then makes up the
//!   cells a core is short with loose points dropped into its crystal
//!   (1,069 on this mesh), each a knot of 5- and 7-sided cells. 9,469 of the
//!   14,627 are inside the core for that reason, and at a 24 km background
//!   the same thing at 8 % of the core's cells is what the generator refuses.
//!
//! WHAT THIS DOES INSTEAD. Splitting EVERY edge of a triangulation gives every
//! old point the neighbours it had and every new point six: doubling the whole
//! globe adds no 5- or 7-sided cell at all. So the mesh is built as the same
//! request at `1/4^K` of the cells, relaxed all the way (cheap at that size),
//! then doubled whole `K` times with a short relaxation after each doubling.
//! The finished mesh carries only the irregular cells the small globe had, the
//! spacing follows the field continuously (no halving steps, so no ratio has
//! to be a power of two), and each level only has to relax the scales the
//! level before could not see.

use rayon::prelude::*;
use serde::Serialize;

use crate::error::{MpasError, MpasResult};
use crate::mesh::density::{Coverage, DensityField, fibonacci_point, predicted_cells_of};
use crate::mesh::derive::Rings;
use crate::mesh::geom::{V3, add, cross, dot, scale, sub, unit};
use crate::mesh::hull::{SplitMix, delaunay_rings, delaunay_triangulation, repair_rings};
use crate::mesh::icosa;
use crate::mesh::polish::{TriangleCensus, triangle_census};

/// How the construction is driven.
#[derive(Debug, Clone, Copy)]
pub struct MultigridOptions {
    /// The small globe is the largest power-of-four reduction that still has
    /// at least this many cells.
    pub base_cells: usize,
    /// Mean centre-to-centroid distance over spacing at which a level is done.
    pub tolerance: f64,
    /// Sweep cap of the small globe.
    pub base_sweeps: usize,
    /// Cell-sweeps one level may spend (sweeps times cells).
    pub level_work: u64,
    /// Fewest sweeps any level gets.
    pub min_sweeps: usize,
    /// Over-relaxation of the level sweeps; the last sweeps of each level are
    /// plain.
    pub omega: f64,
    /// Finish each level locally around its irregular cells. OFF: measured on
    /// the 96-to-3 km globe it left 652 cells that are not hexagons against
    /// 434 without it and doubled the build time; the acute finish does what
    /// it was for.
    pub local_finish: bool,
    pub local: crate::mesh::polish::LocalOptions,
}

impl Default for MultigridOptions {
    fn default() -> Self {
        MultigridOptions {
            base_cells: 1500,
            tolerance: 2e-5,
            base_sweeps: 20_000,
            level_work: 40_000_000,
            min_sweeps: 40,
            omega: 1.4,
            local_finish: false,
            local: crate::mesh::polish::LocalOptions::default(),
        }
    }
}

/// One level, for the receipt.
#[derive(Debug, Clone, Serialize)]
pub struct MultigridLevel {
    pub level: usize,
    pub cells: usize,
    pub sweeps: usize,
    pub mean_delta_over_h: f64,
    pub non_hexagons: usize,
    pub census: TriangleCensus,
    pub min_dv_over_dc: f64,
    pub level_seconds: f64,
}

impl MultigridLevel {
    fn progress_line(&self) -> String {
        format!(
            "LEVEL\t{}\t{}\t{}\t{:.4e}\t{}\t{}\t{:.3}\t{:.4e}\t{:.2}",
            self.level,
            self.cells,
            self.sweeps,
            self.mean_delta_over_h,
            self.non_hexagons,
            self.census.obtuse_triangles,
            self.census.max_angle_deg,
            self.min_dv_over_dc,
            self.level_seconds
        )
    }
}

/// What the construction did, for the receipt.
#[derive(Debug, Clone, Serialize)]
pub struct MultigridReport {
    pub doublings: usize,
    pub base_cells: usize,
    pub requested_cells: usize,
    pub delivered_cells: usize,
    pub levels: Vec<MultigridLevel>,
}

/// Cells with other than six neighbours.
pub fn non_hexagons(rings: &Rings) -> usize {
    (0..rings.n_cells()).filter(|&i| rings.degree(i) != 6).count()
}

/// `n` generators whose number density already follows the field: a
/// golden-ratio lattice thinned in proportion to `1/h^2`, the acceptance level
/// bisected so the count is exact. The same construction as
/// [`crate::mesh::lloyd::seed_points`], over any field.
pub fn seed_for_field<F: DensityField + Sync>(field: &F, n: usize) -> MpasResult<Vec<V3>> {
    if n < 12 {
        return Err(MpasError::Refusal(format!(
            "{n} cells cannot carry the twelve pentagons every triangulated sphere must have"
        )));
    }
    let probe = 200_000usize;
    let weights: Vec<f64> = (0..probe)
        .into_par_iter()
        .map(|k| {
            let h = field.spacing_m(fibonacci_point(probe, k));
            1.0 / (h * h)
        })
        .collect();
    let wmax_probe = weights.iter().cloned().fold(0.0f64, f64::max);
    let mean_w = weights.iter().sum::<f64>() / probe as f64;
    if !(mean_w > 0.0 && wmax_probe > 0.0) {
        return Err(MpasError::Refusal(
            "the resolution field has no positive density anywhere; there is nothing to place cells in proportion to".to_string(),
        ));
    }
    let mut lattice = ((n as f64 * wmax_probe / mean_w) * 1.5).ceil() as usize;
    for _attempt in 0..8 {
        let pts: Vec<V3> = (0..lattice).into_par_iter().map(|k| fibonacci_point(lattice, k)).collect();
        let w: Vec<f64> = pts
            .par_iter()
            .map(|&p| {
                let h = field.spacing_m(p);
                1.0 / (h * h)
            })
            .collect();
        let wmax = w.iter().cloned().fold(0.0f64, f64::max);
        let mut rng = SplitMix(0x5EED_0002_0000_0000 ^ lattice as u64);
        let u: Vec<f64> = (0..lattice).map(|_| rng.unit()).collect();
        let count = |s: f64| -> usize { (0..lattice).filter(|&k| u[k] * wmax < w[k] * s).count() };
        if count(1.0) < n {
            lattice = (lattice as f64 * 1.6).ceil() as usize;
            continue;
        }
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if count(mid) < n { lo = mid } else { hi = mid }
        }
        let mut kept: Vec<usize> = (0..lattice).filter(|&k| u[k] * wmax < w[k] * hi).collect();
        kept.truncate(n);
        if kept.len() == n {
            return Ok(kept.into_iter().map(|k| pts[k]).collect());
        }
        lattice = (lattice as f64 * 1.6).ceil() as usize;
    }
    Err(MpasError::Refusal(format!(
        "could not place {n} cells in proportion to this field after eight attempts: its finest region is too small a share of the sphere for a lattice of that size to find"
    )))
}

/// Where the finest cells are, and how fine: what the crystal seed is laid
/// about.
#[derive(Debug, Clone, Copy)]
pub struct Anchor {
    /// A point inside the finest region.
    pub centre: V3,
    /// The finest spacing the field asks for, in metres.
    pub finest_m: f64,
}

fn mix(i: i64, j: i64) -> f64 {
    let mut z = ((i as u64) << 32 ^ (j as u64 & 0xFFFF_FFFF)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// THE CRYSTAL SEED: one flat hexagon lattice at the finest spacing, laid on
/// the sphere about the finest region by the azimuthal equal-area map, and
/// thinned where the field is coarser.
///
/// WHY NOT THE THINNED GOLDEN-RATIO LATTICE ([`seed_for_field`]): MEASURED on
/// the 96-to-3 km globe, that seed relaxes to a polycrystal -- 314 cells of
/// the 2,516-cell small globe were not hexagons, most of them the walls
/// between grains INSIDE the uniform core, and every wall doubles its pairs at
/// each doubling (558 non-hexagons inside the finished core). Here every point
/// of the lattice is kept wherever the field asks for the finest spacing, so
/// each finest region starts as ONE crystal with no wall in it; only the ramp
/// and the background, where the lattice is thinned, are left to the
/// relaxation to order. The map is equal-area, so the core starts at its own
/// count, and it is conformal at the centre, so the core starts as hexagons.
pub fn crystal_seed<F: DensityField + Sync>(
    field: &F,
    anchor: Anchor,
    factor: f64,
    n: usize,
) -> MpasResult<Vec<V3>> {
    use crate::mesh::geom::{EARTH_RADIUS_M, cross, east_north};
    let h_fine = anchor.finest_m * factor;
    let a = h_fine / EARTH_RADIUS_M;
    if !(a > 0.0 && a < 1.0) {
        return Err(MpasError::Refusal(format!(
            "the small globe's finest spacing would be {:.0} km, which no lattice on a sphere can carry; fewer doublings are needed",
            h_fine / 1000.0
        )));
    }
    let c = anchor.centre;
    let (e, nrth) = east_north(c).unwrap_or_else(|| {
        let e = unit(cross([0.0, 1.0, 0.0], c)).unwrap_or([1.0, 0.0, 0.0]);
        (e, cross(c, e))
    });
    // Rows of the lattice, each a parallel job; within the disc of radius 2
    // that the equal-area map takes the whole sphere to.
    let row_h = a * 3f64.sqrt() / 2.0;
    let jmax = (2.0 / row_h).floor() as i64;
    let rows: Vec<Vec<(V3, f64, f64)>> = (-jmax..=jmax)
        .into_par_iter()
        .map(|j| {
            let y = j as f64 * row_h;
            let half = (4.0 - y * y).max(0.0).sqrt();
            let off = 0.5 * (j.rem_euclid(2)) as f64;
            let i0 = ((-half) / a - off).ceil() as i64;
            let i1 = (half / a - off).floor() as i64;
            let mut out = Vec::new();
            for i in i0..=i1 {
                let x = (i as f64 + off) * a;
                let rho = (x * x + y * y).sqrt();
                if rho >= 1.999 {
                    continue;
                }
                let p = if rho == 0.0 {
                    c
                } else {
                    let ang = 2.0 * (rho / 2.0).asin();
                    let (s, co) = ang.sin_cos();
                    let dir = add(scale(e, x / rho), scale(nrth, y / rho));
                    match unit(add(scale(c, co), scale(dir, s))) {
                        Some(p) => p,
                        None => continue,
                    }
                };
                let h = field.spacing_m(p) * factor;
                let keep = (h_fine / h).powi(2);
                out.push((p, keep, mix(i, j)));
            }
            out
        })
        .collect();
    let all: Vec<(V3, f64, f64)> = rows.into_iter().flatten().collect();
    // Every point of a finest region is kept; the rest are kept in proportion
    // to the cell density asked, with one multiplier bisected to the count.
    let kept_at = |s: f64| -> usize {
        all.iter().filter(|(_, keep, u)| *keep >= 0.999 || *u < keep * s).count()
    };
    let (mut lo, mut hi) = (0.0f64, 4.0f64);
    if kept_at(lo) > n {
        return Err(MpasError::Refusal(format!(
            "the finest regions alone hold {} cells of the small globe against the {n} the whole of it is given; the request's count and its field disagree",
            kept_at(lo)
        )));
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if kept_at(mid) < n { lo = mid } else { hi = mid }
    }
    Ok(all
        .iter()
        .filter(|(_, keep, u)| *keep >= 0.999 || *u < keep * hi)
        .map(|(p, _, _)| *p)
        .collect())
}

struct Relaxed {
    rings: Rings,
    sweeps: usize,
    mean: f64,
}

/// Centroidal sweeps under `field` until the mean residual is under
/// `tolerance` or the budget is spent. Over-relaxed, with the last tenth plain.
fn relax_level<F: DensityField + Sync>(
    points: &mut Vec<V3>,
    field: &F,
    max_sweeps: usize,
    tolerance: f64,
    omega: f64,
) -> MpasResult<Relaxed> {
    let mut tri = delaunay_triangulation(points)?;
    let mut rings = tri.rings()?;
    let mut mean = f64::NAN;
    let mut sweeps = 0usize;
    let plain_from = max_sweeps - (max_sweeps / 10).max(5).min(max_sweeps);
    for sweep in 1..=max_sweeps {
        let step: Vec<(V3, f64)> = (0..points.len())
            .into_par_iter()
            .map(|i| crate::mesh::lloyd::cell_step(points, &rings, field, i))
            .collect();
        mean = step.iter().map(|(_, r)| *r).sum::<f64>() / step.len() as f64;
        let w = if sweep > plain_from { 1.0 } else { omega };
        points
            .par_iter_mut()
            .zip(step.par_iter())
            .for_each(|(p, (c, _))| {
                *p = if w == 1.0 {
                    *c
                } else {
                    unit(add(*p, scale(sub(*c, *p), w))).unwrap_or(*c)
                };
            });
        repair_rings(points, &mut tri, &mut rings)?;
        sweeps = sweep;
        if mean < tolerance {
            break;
        }
    }
    Ok(Relaxed { rings, sweeps, mean })
}

/// Split every edge: the points, then one new point at the middle of each
/// Delaunay edge, in canonical edge order.
fn double_whole(points: &[V3], rings: &Rings) -> Vec<V3> {
    let per_cell: Vec<Vec<V3>> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            rings
                .ring(i)
                .iter()
                .filter(|&&j| (j as usize) > i)
                .filter_map(|&j| unit(add(points[i], points[j as usize])))
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(points.len() * 4);
    out.extend_from_slice(points);
    for v in per_cell {
        out.extend(v);
    }
    out
}

/// A field with every spacing multiplied by one factor. Ratios of density are
/// unchanged, so a relaxation under it is a relaxation under the field itself
/// at fewer cells.
pub struct Scaled<'a, F> {
    pub inner: &'a F,
    pub factor: f64,
}

impl<F: DensityField> DensityField for Scaled<'_, F> {
    fn spacing_m(&self, p: V3) -> f64 {
        self.inner.spacing_m(p) * self.factor
    }
    fn density(&self, p: V3) -> f64 {
        self.inner.density(p)
    }
    fn variation_probes(&self, budget: usize, out: &mut Vec<V3>) -> Coverage {
        self.inner.variation_probes(budget, out)
    }
}

/// Build the mesh of `field` with about `target_cells` cells.
pub fn generate<F: DensityField + Sync>(
    field: &F,
    anchor: Option<Anchor>,
    target_cells: usize,
    opts: &MultigridOptions,
    mut progress: impl FnMut(&str),
) -> MpasResult<(Vec<V3>, Rings, MultigridReport)> {
    // How many whole doublings: the most that leave the small globe at least
    // `base_cells`. A doubling takes V cells to 4V - 6.
    let mut doublings = 0usize;
    while (target_cells as f64 / 4f64.powi(doublings as i32 + 1)) >= opts.base_cells as f64 {
        doublings += 1;
    }
    let four_k = 4f64.powi(doublings as i32);
    let base = ((target_cells as f64 + 2.0 * (four_k - 1.0)) / four_k).round().max(12.0) as usize;
    progress(&format!("MULTIGRID\t{doublings}\t{base}\t{target_cells}"));

    let mut points = match anchor {
        Some(anchor) => crystal_seed(field, anchor, 2f64.powi(doublings as i32), base)?,
        None => seed_for_field(field, base)?,
    };
    let base = points.len();
    let mut levels: Vec<MultigridLevel> = Vec::with_capacity(doublings + 1);
    let mut rings = Rings::default();
    for level in 0..=doublings {
        let t = std::time::Instant::now();
        if level > 0 {
            points = double_whole(&points, &rings);
        }
        let cap = if level == 0 {
            opts.base_sweeps
        } else {
            ((opts.level_work / points.len() as u64) as usize).clamp(opts.min_sweeps, opts.base_sweeps)
        };
        let relaxed = relax_level(&mut points, field, cap, opts.tolerance, opts.omega)?;
        rings = relaxed.rings;
        let mut census = triangle_census(&points, &rings);
        let (mut q, _) = crate::mesh::surgery::min_dv_over_dc(&points, &rings);
        // The cells around each irregular cell get the sweeps the whole level
        // could not afford.
        if opts.local_finish && (census.obtuse_triangles > 0 || q < opts.local.q_target) {
            let (r, local) = crate::mesh::polish::finish_local(&mut points, field, &opts.local)?;
            rings = r;
            census = local.census;
            q = local.min_dv_over_dc;
            progress(&format!(
                "LOCAL\t{level}\t{}\t{}\t{}\t{}\t{:.3}\t{:.4e}\t{:.4e}",
                local.rounds,
                local.sweeps,
                local.active_cells,
                local.census.obtuse_triangles,
                local.census.max_angle_deg,
                local.min_dv_over_dc,
                local.largest_move_over_h
            ));
        }
        let row = MultigridLevel {
            level,
            cells: points.len(),
            sweeps: relaxed.sweeps,
            mean_delta_over_h: relaxed.mean,
            non_hexagons: non_hexagons(&rings),
            census,
            min_dv_over_dc: q,
            level_seconds: t.elapsed().as_secs_f64(),
        };
        progress(&row.progress_line());
        levels.push(row);
    }
    // The pair handed back is the Delaunay of the points handed back.
    let rings = delaunay_rings(&points)?;
    let report = MultigridReport {
        doublings,
        base_cells: base,
        requested_cells: target_cells,
        delivered_cells: points.len(),
        levels,
    };
    Ok((points, rings, report))
}

/// Where the map that takes each `from` generator to its `to` place takes
/// `p`: linear on the triangle of `rings` (the Delaunay of `from`) that holds
/// it. `hint` is a cell to start the walk at; the cell nearest `p` comes back.
fn carry(p: V3, from: &[V3], to: &[V3], rings: &Rings, hint: usize) -> (V3, usize) {
    let mut near = hint;
    let mut best = dot(p, from[near]);
    loop {
        let here = near;
        for &j in rings.ring(here) {
            let d = dot(p, from[j as usize]);
            if d > best {
                best = d;
                near = j as usize;
            }
        }
        if near == here {
            break;
        }
    }
    // The nearest cell's Voronoi polygon lies inside the triangles round it
    // where none is obtuse (every seed here), so one of them holds `p`; the
    // one whose smallest weight is largest is that triangle.
    let ring = rings.ring(near);
    let mut held = (f64::NEG_INFINITY, to[near]);
    for k in 0..ring.len() {
        let (i, a, b) = (near, ring[k] as usize, ring[(k + 1) % ring.len()] as usize);
        let volume = |x: V3, y: V3, z: V3| dot(x, cross(y, z));
        let w = [
            volume(p, from[a], from[b]),
            volume(from[i], p, from[b]),
            volume(from[i], from[a], p),
        ];
        let total = w[0] + w[1] + w[2];
        let least = w[0].min(w[1]).min(w[2]) / total;
        if total != 0.0 && least > held.0 {
            let moved = add(
                add(scale(to[i], w[0] / total), scale(to[a], w[1] / total)),
                scale(to[b], w[2] / total),
            );
            held = (least, unit(moved).unwrap_or(p));
        }
    }
    (held.1, near)
}

/// The seed of an even globe GP(m, n) with the long-wave part of its
/// relaxation already done.
///
/// A sweep moves a cell by its neighbours' unevenness, so unevenness `L` cells
/// wide takes about `L^2` sweeps to leave. The subdivided icosahedron's is as
/// wide as its faces, `m` cells, and its cells differ in area by a factor of
/// two; a relaxation that stops on the mean residual stops with most of that
/// still there, and with more of it the finer the globe. MEASURED (2026-12-21,
/// spacing against the globe's mean, tolerance 1e-3): 240 km 199 to 247 km
/// (2.9 % rms), 120 km 93 to 126 (4.2 %), 60 km 42.7 to 65.3 (6.3 %), 20 km
/// 14.4 to 22.0 (6.9 %). The published even globes are 1.8 % at every size.
///
/// So the same globe is relaxed all the way at a quarter of the cells, and at
/// a quarter of those, down to about `base_cells`, and each level's movement
/// from its own seed is carried onto the next level's seed. The count, the
/// numbering of the seed and the twelve pentagons are GP(m, n)'s own.
pub fn even_seed<F: DensityField + Sync>(
    field: &F,
    m: u32,
    n: u32,
    opts: &MultigridOptions,
    mut progress: impl FnMut(&str),
) -> MpasResult<(Vec<V3>, Vec<MultigridLevel>)> {
    let coarser = |k: u32| {
        let part = |v: u32| (v as f64 / 2f64.powi(k as i32)).round() as u32;
        (part(m).max(1), part(n))
    };
    let mut depth = 0u32;
    while icosa::goldberg_cells(coarser(depth + 1).0, coarser(depth + 1).1) >= opts.base_cells {
        depth += 1;
    }
    let mut levels = Vec::with_capacity(depth as usize);
    // The level before: its seed, that seed's Delaunay, and where it relaxed to.
    let mut before: Option<(Vec<V3>, Rings, Vec<V3>)> = None;
    for k in (0..=depth).rev() {
        let t = std::time::Instant::now();
        let (mk, nk) = coarser(k);
        let seed = icosa::seed(mk, nk)?;
        let mut points = match &before {
            None => seed.clone(),
            Some((from, rings, to)) => seed
                .par_chunks(1024)
                .flat_map_iter(|chunk| {
                    let mut hint = 0usize;
                    chunk
                        .iter()
                        .map(|&p| {
                            let (moved, near) = carry(p, from, to, rings, hint);
                            hint = near;
                            moved
                        })
                        .collect::<Vec<V3>>()
                })
                .collect(),
        };
        if k == 0 {
            return Ok((points, levels));
        }
        let cap = if before.is_none() {
            opts.base_sweeps
        } else {
            ((opts.level_work / points.len() as u64) as usize).clamp(opts.min_sweeps, opts.base_sweeps)
        };
        let relaxed = relax_level(&mut points, field, cap, opts.tolerance, opts.omega)?;
        let (q, _) = crate::mesh::surgery::min_dv_over_dc(&points, &relaxed.rings);
        let row = MultigridLevel {
            level: (depth - k) as usize,
            cells: points.len(),
            sweeps: relaxed.sweeps,
            mean_delta_over_h: relaxed.mean,
            non_hexagons: non_hexagons(&relaxed.rings),
            census: triangle_census(&points, &relaxed.rings),
            min_dv_over_dc: q,
            level_seconds: t.elapsed().as_secs_f64(),
        };
        progress(&row.progress_line());
        levels.push(row);
        let rings = delaunay_rings(&seed)?;
        before = Some((seed, rings, points));
    }
    unreachable!("level 0 returns")
}

/// The count the field asks for.
pub fn predicted<F: DensityField + Sync>(field: &F, samples: usize) -> usize {
    predicted_cells_of(field, samples).round() as usize
}
