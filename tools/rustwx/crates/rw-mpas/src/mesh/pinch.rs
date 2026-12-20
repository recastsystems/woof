//! The edge-ratio finish: no pinched cell edge leaves the generator.
//!
//! THE DEFECT (reproduced 2026-12-15 on a 24-to-3 km CONUS globe of 2.39
//! million cells): both geometries could hand out a mesh whose smallest
//! `dvEdge / dcEdge` was 0.04. A cell edge that short between two cells a full
//! spacing apart is four cell centres lying almost on one circle beside a
//! 5- or 7-sided cell. The model divides the vorticity difference between the
//! edge's two ends by `dvEdge`, so whatever noise the corners carry reaches
//! the wind tendency `dcEdge / dvEdge` times larger: 25 times at 0.04.
//!
//! WHY RELAXATION DOES NOT REMOVE IT. A centroidal mesh is at rest with such a
//! quad in it: the defect sits halfway between two equally good places, which
//! is where the four centres share a circle. More sweeps move it along and
//! leave another one. The count-changing surgery stops at 0.04 because below
//! that it can drain a quad, and above it an insertion makes as many as it
//! cures.
//!
//! WHAT THIS DOES. The ratio of an edge is half the sum of the cotangents of
//! the two angles facing it, so it has a gradient in the four cell centres of
//! its quad. Each edge under the floor has those four centres moved by the
//! smallest amount that brings its ratio to the goal, the Delaunay
//! triangulation is repaired, and the mesh is looked at again until no edge is
//! under the floor. The same passes hold two things the model also depends on:
//! neighbouring centres are not brought closer than the shortest pair may be
//! (the model's step limit is set by the one shortest `dcEdge`), and where the
//! geometry promises acute triangles, none is opened past its flag angle.
//!
//! While the edges open, the cells within two rings of one take a few
//! centroidal steps, so they settle round the opened edge: without that the
//! pinch was gone and the mean error of the model's tangential wind had gone
//! up by 1 to 4 % (see [`PinchOptions::settle_rounds`]).
//!
//! An edge that has not opened in place after `patience` rounds is one whose
//! quad wants its OTHER diagonal, so it is pushed through to it. The cell count
//! never changes here: measured 2026-12-15, every floor from 0.15 to 0.3 was
//! reached on both geometries at 153,000 to 613,000 cells, and 0.15 at 2.45
//! and 4.43 million.
//!
//! A mesh with no edge under the floor is returned untouched, to the bit.

use rayon::prelude::*;
use serde::Serialize;

use crate::error::{MpasError, MpasResult};
use crate::mesh::density::{Coverage, DensityField};
use crate::mesh::derive::Rings;
use crate::mesh::geom::{EARTH_RADIUS_M, V3, add, arc, cross, dot, lat_lon, scale, sub, unit};
use crate::mesh::hull::{delaunay_triangulation, repair_rings};
use crate::mesh::polish::{TriangleCensus, close_angle, neighbourhood, triangle_census, triangles_over};
use crate::mesh::surgery::{QuadReading, min_dv_over_dc, quads_below};

/// The smallest `dvEdge / dcEdge` a generated mesh is finished to.
///
/// WHY NOT HIGHER, measured by the analytic wind test on three CONUS globes
/// (two of geometry 1, one of geometry 2), mean error over the unfinished
/// mesh's: the tangential wind reads 0.96 at 0.15, 0.95 to 0.96 at 0.2, 1.00 to
/// 1.07 at 0.25 and 1.22 to 1.52 at 0.3. The largest vorticity-gradient error
/// keeps falling, but past 0.2 the cells are pushed off their centroids to buy
/// it.
pub const DEFAULT_EDGE_RATIO_FLOOR: f64 = 0.15;

/// The largest floor the finish accepts. A perfect hexagon reads 0.577 and the
/// cells round the twelve pentagons of the published uniform mesh read 0.394,
/// so a floor near either asks for a mesh no sphere has.
pub const MAX_EDGE_RATIO_FLOOR: f64 = 0.30;

/// How the finish is driven.
#[derive(Debug, Clone, Copy)]
pub struct PinchOptions {
    /// No edge is left with `dvEdge / dcEdge` under this. 0 turns the stage off.
    pub floor: f64,
    /// Looks at the whole triangulation, at most.
    pub max_rounds: usize,
    /// Passes over one look's edges before the triangulation is repaired.
    pub passes_per_round: usize,
    /// Rounds one edge may stay under the floor before its quad is pushed to
    /// the other diagonal.
    pub patience: usize,
    /// Rounds in which the cells within `settle_radius` rings of a pinch also
    /// take a centroidal step before the edges are opened, so they come to
    /// rest round the opened edge instead of being left where it pushed them.
    ///
    /// MEASURED by the analytic wind test ([`crate::mesh::windtest`]) on the
    /// 96-to-12 and 48-to-6 km CONUS globes, error over the unfinished mesh's,
    /// five flows: with no settling the mean error of the tangential wind ROSE
    /// 1 and 4 %; at 6 rounds over 2 rings it falls 4 and 4 %, the rotational
    /// term's falls 4 and 4 %, and the largest vorticity-gradient error falls
    /// 74 and 77 %. From 20 rounds on the 5-7 pairs start to travel (a third
    /// of a cell) and the largest wind error goes back up. On the 24-to-3 km
    /// globe of 2.45 million cells the same choice reads 5 and 4 % lower in the
    /// means and 76 % in the largest gradient error; the single largest wind
    /// error, over 7.4 million edges, is 5 % higher there (4 and 14 % lower on
    /// the smaller two).
    pub settle_rounds: usize,
    pub settle_radius: usize,
    /// No two neighbouring centres the finish touches are left closer than
    /// this share of the spacing asked between them, or of the distance they
    /// came with where the mesh was already finer than asked.
    pub edge_floor: f64,
    /// Where the geometry promises acute triangles: `(flag, goal)` degrees.
    pub acute: Option<(f64, f64)>,
    /// The centres given are the rest state: a settling cell returns to its
    /// place relative to its own centroid, as it came, not to the centroid.
    ///
    /// For a mesh read from a file, whose request nobody knows. THE BREAKAGE
    /// it prevents: the settling steps went to the centroid under a density
    /// read off the cells' own spacings, which jumps at every cell edge and is
    /// not the one the mesh was relaxed under. The repaired file had no pinch
    /// and its mean wind error had risen 59 % at 153,000 cells and 82 % at 2.45
    /// million; held to their own places the same repairs lower it 3 and 4 %.
    pub hold_rest: bool,
}

impl Default for PinchOptions {
    fn default() -> Self {
        PinchOptions {
            floor: DEFAULT_EDGE_RATIO_FLOOR,
            max_rounds: 400,
            passes_per_round: 6,
            patience: 40,
            settle_rounds: 6,
            settle_radius: 2,
            edge_floor: 0.75,
            acute: None,
            hold_rest: false,
        }
    }
}

impl PinchOptions {
    /// An edge is worked on below this, a hair over the floor, so a repaired
    /// edge its neighbours push back down does not stop on the floor itself.
    fn flag(&self) -> f64 {
        self.floor * 1.03
    }
    /// An edge worked on is brought to this.
    fn goal(&self) -> f64 {
        self.floor * 1.12
    }
}

/// Where an edge is, for a message or a map.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct EdgeSite {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub dv_over_dc: f64,
}

/// What the finish measured and did, for the receipt.
#[derive(Debug, Clone, Serialize)]
pub struct PinchReport {
    pub floor: f64,
    pub edges_below_floor_before: usize,
    pub min_dv_over_dc_before: f64,
    pub worst_before: Option<EdgeSite>,
    pub rounds: usize,
    /// Edge corrections applied in all.
    pub corrections: usize,
    /// Quads pushed through to their other diagonal.
    pub diagonals_swapped: usize,
    pub cells_moved: usize,
    /// The largest distance any cell centre was moved, over its mean distance
    /// to its neighbours.
    pub largest_move_over_spacing: f64,
    pub edges_below_floor_after: usize,
    pub min_dv_over_dc_after: f64,
    pub worst_after: Option<EdgeSite>,
    pub triangles_before: TriangleCensus,
    pub triangles_after: TriangleCensus,
    pub min_dc_edge_m_before: f64,
    pub min_dc_edge_m_after: f64,
    pub edge_ratio_seconds: f64,
}

impl PinchReport {
    /// The generator's own quality line: the smallest ratio before and after,
    /// the floor, the edges under it before and after, the cells moved.
    pub fn progress_line(&self) -> String {
        format!(
            "EDGERATIO\t{:.4}\t{:.4}\t{:.3}\t{}\t{}\t{}\t{:.4}\t{:.2}",
            self.min_dv_over_dc_before,
            self.min_dv_over_dc_after,
            self.floor,
            self.edges_below_floor_before,
            self.edges_below_floor_after,
            self.cells_moved,
            self.largest_move_over_spacing,
            self.edge_ratio_seconds
        )
    }

    /// The refusal of a mesh that still has an edge under the floor the caller
    /// named.
    pub fn refuse_if_short(&self) -> MpasResult<()> {
        if self.edges_below_floor_after == 0 {
            return Ok(());
        }
        let at = self
            .worst_after
            .map_or(String::new(), |s| format!(", the worst at {:.3}, {:.3} (lat, lon)", s.lat_deg, s.lon_deg));
        Err(MpasError::Refusal(format!(
            "{} edge(s) still have dvEdge/dcEdge under the {} asked after {} rounds{at}: {:.4}. Nothing was written. The model multiplies the noise in the corner vorticities by dcEdge/dvEdge there, {:.0} times. A gentler transition or a lower --edge-ratio-floor builds",
            self.edges_below_floor_after,
            self.floor,
            self.rounds,
            self.min_dv_over_dc_after,
            1.0 / self.min_dv_over_dc_after.max(1e-300)
        )))
    }
}

/// The spacing a set of centres already has: at any point, the mean distance
/// from the nearest centre to its neighbours. The field a mesh read from a
/// file is finished under.
pub struct OwnSpacing {
    points: Vec<V3>,
    rings: Rings,
    spacing_m: Vec<f64>,
    cells: std::collections::HashMap<[i32; 3], Vec<u32>>,
    width: f64,
}

impl OwnSpacing {
    pub fn of(points: &[V3], rings: &Rings) -> OwnSpacing {
        let spacing_m: Vec<f64> = (0..points.len())
            .into_par_iter()
            .map(|i| {
                let ring = rings.ring(i);
                ring.iter().map(|&j| arc(points[i], points[j as usize])).sum::<f64>()
                    / ring.len().max(1) as f64
                    * EARTH_RADIUS_M
            })
            .collect();
        // Buckets a few of the coarsest cells wide hold a start for the walk;
        // the walk over the rings then finds the nearest centre exactly.
        let coarsest = spacing_m.iter().cloned().fold(0.0f64, f64::max) / EARTH_RADIUS_M;
        let width = (2.0 * coarsest).clamp(1e-3, 1.0);
        let mut cells: std::collections::HashMap<[i32; 3], Vec<u32>> = std::collections::HashMap::new();
        for (i, p) in points.iter().enumerate() {
            let list = cells.entry(Self::key(*p, width)).or_default();
            if list.len() < 8 {
                list.push(i as u32);
            }
        }
        OwnSpacing { points: points.to_vec(), rings: rings.clone(), spacing_m, cells, width }
    }

    fn key(p: V3, width: f64) -> [i32; 3] {
        [(p[0] / width).floor() as i32, (p[1] / width).floor() as i32, (p[2] / width).floor() as i32]
    }

    /// The centre nearest `p`: a walk down the distance over the Delaunay
    /// graph, which has no false minimum.
    fn nearest(&self, p: V3) -> usize {
        let k = Self::key(p, self.width);
        let mut start = 0usize;
        let mut best = f64::NEG_INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = self.cells.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        for &c in list {
                            let d = dot(self.points[c as usize], p);
                            if d > best {
                                best = d;
                                start = c as usize;
                            }
                        }
                    }
                }
            }
        }
        let mut at = start;
        let mut d = arc(self.points[at], p);
        loop {
            let mut next = at;
            for &j in self.rings.ring(at) {
                let e = arc(self.points[j as usize], p);
                if e < d {
                    d = e;
                    next = j as usize;
                }
            }
            if next == at {
                return at;
            }
            at = next;
        }
    }
}

impl DensityField for OwnSpacing {
    fn spacing_m(&self, p: V3) -> f64 {
        self.spacing_m[self.nearest(p)]
    }
    /// Even: a file carries no request, so its cells are read against their own
    /// places ([`PinchOptions::hold_rest`]), not against a density guessed from
    /// them.
    fn density(&self, _: V3) -> f64 {
        1.0
    }
    /// It varies from centre to centre, so the centres are the places to look.
    fn variation_probes(&self, budget: usize, out: &mut Vec<V3>) -> Coverage {
        out.extend(self.points.iter().take(budget));
        if self.points.len() <= budget {
            Coverage::Complete
        } else {
            Coverage::Partial(vec![format!("{} of {} centres", budget, self.points.len())])
        }
    }
}

fn site_of(points: &[V3], i: u32, j: u32, q: f64) -> EdgeSite {
    let mid = unit(add(points[i as usize], points[j as usize])).unwrap_or(points[i as usize]);
    let (la, lo) = lat_lon(mid);
    let lon = lo.to_degrees();
    EdgeSite {
        lat_deg: la.to_degrees(),
        lon_deg: if lon > 180.0 { lon - 360.0 } else { lon },
        dv_over_dc: q,
    }
}

fn min_dc_m(points: &[V3], rings: &Rings) -> f64 {
    (0..points.len())
        .into_par_iter()
        .map(|i| {
            rings
                .ring(i)
                .iter()
                .filter(|&&j| (j as usize) > i)
                .map(|&j| arc(points[i], points[j as usize]))
                .fold(f64::INFINITY, f64::min)
        })
        .reduce(|| f64::INFINITY, f64::min)
        * EARTH_RADIUS_M
}

/// Every neighbour pair the finish has touched that now sits closer than it
/// may: than `share` of the spacing asked between them, or than the closest
/// pair of the whole mesh was before the finish. THE BREAKAGE the second half
/// prevents: the model's time step is set by the one shortest `dcEdge`, and
/// the first cut of this stage opened a pinch on a 96-to-12 km globe by taking
/// it from 9,320 m to 9,155 m, a 1.8 % shorter step for the whole forecast.
///
/// A pair that came closer than it was asked to be is held to `share` of its
/// OWN distance. THE BREAKAGE that prevents: geometry 1's halving rings
/// deliver cells finer than asked, and pushing those apart to the asked
/// spacing pushed their neighbours, and theirs. On a 120-to-15 km globe with an
/// 1,800 km transition the finish never came to rest: it ran to its last
/// round, moved cells 15 rings and more from any pinch, and the largest wind
/// error at degree 16 rose from 4.6 to 11.8 % of the fastest wind.
fn too_close<F: DensityField + Sync>(
    points: &[V3],
    original: &[V3],
    rings: &Rings,
    field: &F,
    share: f64,
    shortest_rad: f64,
    touched: &[bool],
) -> Vec<(u32, u32, f64)> {
    (0..points.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            rings.ring(i).iter().filter_map(move |&j| {
                let j = j as usize;
                if j < i || !(touched[i] || touched[j]) {
                    return None;
                }
                let mid = unit(add(points[i], points[j]))?;
                let came = arc(original[i], original[j]);
                let want = (share * (field.spacing_m(mid) / EARTH_RADIUS_M).min(came)).max(shortest_rad);
                (arc(points[i], points[j]) < want).then_some((i as u32, j as u32, want))
            })
        })
        .collect()
}

/// The cotangent of the angle at `apex` facing the edge `(p, r)`, and its
/// gradient in `p` and in `r`; the gradient in `apex` is minus their sum.
#[inline]
fn cotangent(apex: V3, p: V3, r: V3) -> Option<(f64, V3, V3)> {
    let u = sub(p, apex);
    let w = sub(r, apex);
    let n = cross(u, w);
    let s = dot(n, n).sqrt();
    if !(s > 0.0) {
        return None;
    }
    let nh = scale(n, 1.0 / s);
    let c = dot(u, w);
    let k = c / (s * s);
    let gp = sub(scale(w, 1.0 / s), scale(cross(w, nh), k));
    let gr = sub(scale(u, 1.0 / s), scale(cross(nh, u), k));
    Some((c / s, gp, gr))
}

/// `dvEdge / dcEdge` of the edge `(i, j)` whose two triangles close at `a` and
/// `b`, read in the flat quad; negative once the other diagonal is the
/// Delaunay one, which is what lets a correction carry an edge back.
#[inline]
pub fn flat_ratio(points: &[V3], i: u32, j: u32, a: u32, b: u32) -> Option<f64> {
    let (ca, _, _) = cotangent(points[a as usize], points[i as usize], points[j as usize])?;
    let (cb, _, _) = cotangent(points[b as usize], points[i as usize], points[j as usize])?;
    Some(0.5 * (ca + cb))
}

/// Bring the ratio of the edge `(i, j)` up to `goal` by the smallest movement
/// of its four centres that does it (to first order). Returns whether it moved
/// them.
fn open_edge(points: &mut [V3], i: u32, j: u32, a: u32, b: u32, over: f64, goal: f64) -> bool {
    let idx = [i as usize, j as usize, a as usize, b as usize];
    let p = [points[idx[0]], points[idx[1]], points[idx[2]], points[idx[3]]];
    let (Some((ca, gai, gaj)), Some((cb, gbi, gbj))) =
        (cotangent(p[2], p[0], p[1]), cotangent(p[3], p[0], p[1]))
    else {
        return false;
    };
    let q = 0.5 * (ca + cb);
    if q >= over {
        return false;
    }
    let g = [
        scale(add(gai, gbi), 0.5),
        scale(add(gaj, gbj), 0.5),
        scale(add(gai, gaj), -0.5),
        scale(add(gbi, gbj), -0.5),
    ];
    let g2: f64 = g.iter().map(|v| dot(*v, *v)).sum();
    if !(g2 > 0.0) {
        return false;
    }
    let mut step = (goal - q) / g2;
    // One correction never carries a centre further than a tenth of the edge:
    // beyond that the first-order step is not the geometry any more.
    let reach = g.iter().map(|v| dot(*v, *v).sqrt()).fold(0.0f64, f64::max) * step;
    let cap = 0.1 * arc(p[0], p[1]).max(arc(p[2], p[3]));
    if reach > cap {
        step *= cap / reach;
    }
    for k in 0..4 {
        if let Some(x) = unit(add(p[k], scale(g[k], step))) {
            points[idx[k]] = x;
        }
    }
    true
}

/// How long an edge has been on the list, by its two cells.
#[derive(Default)]
struct Persistence {
    seen: std::collections::BTreeMap<(u32, u32), usize>,
}

impl Persistence {
    /// Count this look's edges; the ones that left the list are forgotten.
    fn count(&mut self, list: &[QuadReading]) {
        let mut next = std::collections::BTreeMap::new();
        for r in list {
            let n = self.seen.get(&(r.i, r.j)).copied().unwrap_or(0) + 1;
            next.insert((r.i, r.j), n);
        }
        self.seen = next;
    }
}

/// Finish the mesh so no edge reads `dvEdge / dcEdge` under `opts.floor`.
///
/// `rings` is the Delaunay of `points`. `None` in place of the new rings means
/// no edge was under the floor and not one point was touched.
pub fn finish_edge_ratio<F: DensityField + Sync>(
    points: &mut Vec<V3>,
    rings: &Rings,
    field: &F,
    opts: &PinchOptions,
    mut progress: impl FnMut(&str),
) -> MpasResult<(Option<Rings>, PinchReport)> {
    let started = std::time::Instant::now();
    if !(opts.floor >= 0.0 && opts.floor <= MAX_EDGE_RATIO_FLOOR) {
        return Err(MpasError::Refusal(format!(
            "an edge-ratio floor of {} is outside 0 (off) to {MAX_EDGE_RATIO_FLOOR}: a regular hexagon reads 0.577 and the cells round the twelve pentagons every sphere has read 0.394, so a higher floor asks for a mesh that does not exist",
            opts.floor
        )));
    }
    let (q0, e0) = min_dv_over_dc(points, rings);
    let below0 = quads_below(points, rings, opts.floor).len();
    let census0 = triangle_census(points, rings);
    let dc0 = min_dc_m(points, rings);
    let mut report = PinchReport {
        floor: opts.floor,
        edges_below_floor_before: below0,
        min_dv_over_dc_before: q0,
        worst_before: Some(site_of(points, e0.0, e0.1, q0)),
        rounds: 0,
        corrections: 0,
        diagonals_swapped: 0,
        cells_moved: 0,
        largest_move_over_spacing: 0.0,
        edges_below_floor_after: below0,
        min_dv_over_dc_after: q0,
        worst_after: Some(site_of(points, e0.0, e0.1, q0)),
        triangles_before: census0,
        triangles_after: census0,
        min_dc_edge_m_before: dc0,
        min_dc_edge_m_after: dc0,
        edge_ratio_seconds: 0.0,
    };
    if below0 == 0 {
        report.edge_ratio_seconds = started.elapsed().as_secs_f64();
        return Ok((None, report));
    }

    let original = points.clone();
    let mut tri = delaunay_triangulation(points)?;
    let mut rings = tri.rings()?;
    let mut touched = vec![false; points.len()];
    let mut persistence = Persistence::default();
    let mut swapping: Vec<[u32; 4]> = Vec::new();
    let mut swap_this: Vec<bool> = Vec::new();
    let (flag, goal) = (opts.flag(), opts.goal());
    let over = 0.5 * (flag + goal);
    let settling: Vec<usize> = if opts.settle_rounds > 0 {
        let mut seeds: Vec<usize> = quads_below(points, &rings, opts.floor)
            .iter()
            .flat_map(|r| [r.i as usize, r.j as usize, r.a as usize, r.b as usize])
            .collect();
        seeds.sort_unstable();
        seeds.dedup();
        let near = neighbourhood(&rings, &seeds, opts.settle_radius);
        (0..points.len()).filter(|&i| near[i]).collect()
    } else {
        Vec::new()
    };

    // Where each settling cell sat beside its centroid when it came.
    let rest: Vec<V3> = settling
        .par_iter()
        .map(|&i| match opts.hold_rest {
            true => sub(points[i], crate::mesh::lloyd::cell_step(points, &rings, field, i).0),
            false => [0.0; 3],
        })
        .collect();

    for round in 0..opts.max_rounds {
        if round < opts.settle_rounds {
            let step: Vec<V3> = settling
                .par_iter()
                .zip(&rest)
                .map(|(&i, r)| {
                    let c = crate::mesh::lloyd::cell_step(points, &rings, field, i).0;
                    if opts.hold_rest { unit(add(c, *r)).unwrap_or(c) } else { c }
                })
                .collect();
            for (&i, c) in settling.iter().zip(step) {
                points[i] = c;
                touched[i] = true;
            }
            repair_rings(points, &mut tri, &mut rings)?;
        }
        let list = quads_below(points, &rings, flag);
        let short = too_close(points, &original, &rings, field, opts.edge_floor, dc0 / EARTH_RADIUS_M, &touched);
        let wide: Vec<[u32; 3]> = match opts.acute {
            Some((flag_deg, _)) => triangles_over(points, &rings, flag_deg.to_radians()),
            None => Vec::new(),
        };
        if list.is_empty() && short.is_empty() && wide.is_empty() {
            if round >= opts.settle_rounds {
                break;
            }
            continue;
        }
        report.rounds = round + 1;
        persistence.count(&list);

        // Quads that have not opened in place are sent to their other
        // diagonal: the edge (a, b) of the same four centres is the one opened.
        swapping.clear();
        swap_this.clear();
        for r in &list {
            let n = persistence.seen.get(&(r.i, r.j)).copied().unwrap_or(0);
            let swap = n >= opts.patience && n % opts.patience == 0;
            if swap {
                swapping.push([r.a, r.b, r.i, r.j]);
            }
            swap_this.push(swap);
        }
        report.diagonals_swapped += swapping.len();

        for pass in 0..opts.passes_per_round {
            let mut moved = 0usize;
            let bar = if pass == 0 { goal } else { over };
            for (r, &swap) in list.iter().zip(&swap_this) {
                if swap {
                    continue;
                }
                if open_edge(points, r.i, r.j, r.a, r.b, bar, goal) {
                    moved += 1;
                    for c in [r.i, r.j, r.a, r.b] {
                        touched[c as usize] = true;
                    }
                }
            }
            for s in &swapping {
                if open_edge(points, s[0], s[1], s[2], s[3], bar, goal) {
                    moved += 1;
                    for c in s {
                        touched[*c as usize] = true;
                    }
                }
            }
            if let Some((flag_deg, goal_deg)) = opts.acute {
                let (f, g) = (flag_deg.to_radians(), goal_deg.to_radians());
                let bar = if pass == 0 { g } else { 0.5 * (f + g) };
                for t in &wide {
                    if close_angle(points, *t, bar, g) {
                        moved += 1;
                        for c in t {
                            touched[*c as usize] = true;
                        }
                    }
                }
            }
            report.corrections += moved;
            if moved == 0 {
                break;
            }
        }
        for &(i, j, want) in &short {
            let (pi, pj) = (points[i as usize], points[j as usize]);
            let d = arc(pi, pj);
            if d >= want {
                continue;
            }
            if let Some(u) = unit(sub(pj, pi)) {
                let half = 0.5 * (want * 1.004 - d);
                if let (Some(a), Some(b)) = (unit(sub(pi, scale(u, half))), unit(add(pj, scale(u, half)))) {
                    points[i as usize] = a;
                    points[j as usize] = b;
                    touched[i as usize] = true;
                    touched[j as usize] = true;
                    report.corrections += 1;
                }
            }
        }
        repair_rings(points, &mut tri, &mut rings)?;
        if round < 5 || (round + 1) % 20 == 0 {
            let (q, _) = min_dv_over_dc(points, &rings);
            progress(&format!(
                "PINCH\t{}\t{}\t{}\t{}\t{}\t{:.4e}",
                round + 1,
                list.len(),
                short.len(),
                wide.len(),
                swapping.len(),
                q
            ));
        }
    }

    let (q1, e1) = min_dv_over_dc(points, &rings);
    report.edges_below_floor_after = quads_below(points, &rings, opts.floor).len();
    report.min_dv_over_dc_after = q1;
    report.worst_after = Some(site_of(points, e1.0, e1.1, q1));
    report.triangles_after = triangle_census(points, &rings);
    report.min_dc_edge_m_after = min_dc_m(points, &rings);
    let moves: Vec<f64> = (0..points.len())
        .into_par_iter()
        .filter(|&i| points[i] != original[i])
        .map(|i| {
            let ring = rings.ring(i);
            let mean = ring.iter().map(|&j| arc(points[i], points[j as usize])).sum::<f64>()
                / ring.len().max(1) as f64;
            if mean > 0.0 { arc(points[i], original[i]) / mean } else { 0.0 }
        })
        .collect();
    report.cells_moved = moves.len();
    report.largest_move_over_spacing = moves.iter().cloned().fold(0.0f64, f64::max);
    report.edge_ratio_seconds = started.elapsed().as_secs_f64();
    Ok((Some(rings), report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::density::{MeshSpec, Region, Shape, TransitionField};
    use crate::mesh::hull::delaunay_rings;

    /// A relaxed uniform globe with one quad's corner slid almost onto the
    /// circle of the other three: one pinched edge, made by hand.
    fn pinched_globe() -> (Vec<V3>, MeshSpec) {
        let mut pts = crate::mesh::icosa::seed(10, 0).unwrap();
        let n = pts.len();
        let spec = MeshSpec::uniform((4.0 * std::f64::consts::PI / n as f64).sqrt() * EARTH_RADIUS_M / 1000.0);
        crate::mesh::lloyd::relax(&mut pts, &spec, &Default::default()).unwrap();
        let rings = delaunay_rings(&pts).unwrap();
        let r = quads_below(&pts, &rings, 1.0)
            .into_iter()
            .find(|r| r.i > 200 && [r.i, r.j, r.a, r.b].iter().all(|&c| rings.degree(c as usize) == 6))
            .unwrap();
        let u = crate::mesh::geom::circumcenter(pts[r.i as usize], pts[r.a as usize], pts[r.j as usize]).unwrap();
        let radius = arc(u, pts[r.i as usize]);
        let b = pts[r.b as usize];
        let dir = unit(crate::mesh::geom::tangent_at(u, sub(b, u))).unwrap();
        let target = radius * 1.01;
        pts[r.b as usize] = unit(add(scale(u, target.cos()), scale(dir, target.sin()))).unwrap();
        (pts, spec)
    }

    fn finish(pts: &mut Vec<V3>, spec: &MeshSpec, opts: &PinchOptions) -> (Option<Rings>, PinchReport) {
        let rings = delaunay_rings(pts).unwrap();
        finish_edge_ratio(pts, &rings, spec, opts, |_| {}).unwrap()
    }

    /// THE DEFECT, made by hand, and its repair: the edge opens past the
    /// floor, only cells beside it move, the closest pair gets no closer, and
    /// the rings handed back are the Delaunay of the points handed back.
    #[test]
    fn a_pinched_edge_is_opened_and_nothing_else_is_touched() {
        let (mut pts, spec) = pinched_globe();
        let before = pts.clone();
        let (rings, r) = finish(&mut pts, &spec, &PinchOptions::default());
        assert!(r.min_dv_over_dc_before < 0.04, "the fixture reads {:.3}", r.min_dv_over_dc_before);
        assert!(r.min_dv_over_dc_after >= DEFAULT_EDGE_RATIO_FLOOR, "{:?}", r);
        assert_eq!(r.edges_below_floor_after, 0);
        assert!(r.cells_moved >= 4 && r.cells_moved < 60, "{} cells moved", r.cells_moved);
        assert_eq!(r.cells_moved, (0..pts.len()).filter(|&i| pts[i] != before[i]).count());
        assert!(r.min_dc_edge_m_after >= r.min_dc_edge_m_before * (1.0 - 1e-9));
        let fresh = delaunay_rings(&pts).unwrap();
        let rings = rings.expect("the finish moved cells, so it hands back rings");
        assert_eq!(rings.offsets, fresh.offsets);
        assert_eq!(rings.values, fresh.values);
        // Twice is the same mesh, and a finished mesh is left alone.
        let (mut again, _) = pinched_globe();
        finish(&mut again, &spec, &PinchOptions::default());
        assert_eq!(again, pts);
        let (none, r) = finish(&mut again, &spec, &PinchOptions::default());
        assert!(none.is_none() && r.cells_moved == 0 && again == pts);
    }

    /// The gradient the corrections step along is the ratio's own: compared
    /// with differences of the flat ratio, corner by corner.
    #[test]
    fn the_ratio_gradient_agrees_with_differences() {
        let p = [[1.0, 0.0, 0.0], [1.0, 0.02, 0.001], [1.0, 0.011, 0.016], [1.0, 0.008, -0.019]]
            .map(|v| unit(v).unwrap());
        let (_, gai, gaj) = cotangent(p[2], p[0], p[1]).unwrap();
        let (_, gbi, gbj) = cotangent(p[3], p[0], p[1]).unwrap();
        let g = [
            scale(add(gai, gbi), 0.5),
            scale(add(gaj, gbj), 0.5),
            scale(add(gai, gaj), -0.5),
            scale(add(gbi, gbj), -0.5),
        ];
        for (corner, g) in g.iter().enumerate() {
            for axis in 0..3 {
                let h = 1e-7;
                let at = |s: f64| {
                    let mut q = p.to_vec();
                    q[corner][axis] += s * h;
                    flat_ratio(&q, 0, 1, 2, 3).unwrap()
                };
                let want = (at(1.0) - at(-1.0)) / (2.0 * h);
                assert!((want - g[axis]).abs() < 1e-4 * (1.0 + want.abs()), "corner {corner} axis {axis}: {want} {}", g[axis]);
            }
        }
    }

    /// THE DEFECT, as the generator makes it: a graded globe comes out of the
    /// ladder at 0.04, the old repair loop's stopping point, and leaves the
    /// generator at the floor. Turned off, the stage changes nothing.
    #[test]
    fn a_graded_globe_leaves_the_generator_at_the_floor() {
        let spec = MeshSpec {
            background_km: 480.0,
            regions: vec![Region {
                shape: Shape::Cap { center_deg: [38.5, -97.5], radius_km: 2050.0 },
                spacing_km: 60.0,
                transition: TransitionField::Km(1800.0),
            }],
            name: None,
        };
        let build = |floor: f64| {
            let mut req = crate::mesh::GenerateRequest { spec: spec.clone(), sizing_samples: 50_000, ..Default::default() };
            req.edge_ratio.floor = floor;
            crate::mesh::generate(&req, |_| {}).unwrap()
        };
        let (off, on) = (build(0.0), build(DEFAULT_EDGE_RATIO_FLOOR));
        assert!(off.receipt.mesh.min_dv_over_dc < 0.08, "{:.4}", off.receipt.mesh.min_dv_over_dc);
        assert!(off.receipt.edge_ratio.is_none());
        assert!(on.receipt.mesh.min_dv_over_dc >= DEFAULT_EDGE_RATIO_FLOOR, "{:.4}", on.receipt.mesh.min_dv_over_dc);
        assert_eq!(on.mesh.n_cells, off.mesh.n_cells);
        let r = on.receipt.edge_ratio.as_ref().unwrap();
        assert!(r.cells_moved > 0 && r.cells_moved * 4 < on.mesh.n_cells, "{} of {}", r.cells_moved, on.mesh.n_cells);
        assert!(on.receipt.mesh.min_dc_edge_m >= off.receipt.mesh.min_dc_edge_m * (1.0 - 1e-9));
        // It moved cells, so the file says so.
        assert!(crate::mesh::provenance_json(&on.receipt).unwrap().contains("\"edge_ratio\""));
    }

    /// THE BREAKAGE: a transition over several halving rings holds cells finer
    /// than asked, the finish pushed them apart to the asked spacing, and the
    /// push travelled: it ran to its last round and moved 1,711 cells further
    /// than two rings from any pinch, up to a fifth of a cell. The finish comes
    /// to rest; past two rings it moves a cell only where an opened edge
    /// pinches the next one, a few dozen of them by a hundredth of a cell.
    #[test]
    fn the_finish_comes_to_rest_where_the_mesh_is_finer_than_asked() {
        let spec = MeshSpec {
            background_km: 120.0,
            regions: vec![Region {
                shape: Shape::Cap { center_deg: [39.0, -98.0], radius_km: 1200.0 },
                spacing_km: 15.0,
                transition: TransitionField::Km(1800.0),
            }],
            name: None,
        };
        let mut req = crate::mesh::GenerateRequest { spec: spec.clone(), sizing_samples: 50_000, ..Default::default() };
        req.edge_ratio.floor = 0.0;
        let off = crate::mesh::generate(&req, |_| {}).unwrap();
        let before = off.mesh.cell_xyz.clone();
        let mut pts = before.clone();
        let rings = delaunay_rings(&pts).unwrap();
        let (_, r) = finish_edge_ratio(&mut pts, &rings, &spec, &PinchOptions::default(), |_| {}).unwrap();
        assert!(r.edges_below_floor_before > 100 && r.edges_below_floor_after == 0, "{r:?}");
        assert!(r.rounds < 60, "{} rounds", r.rounds);
        let seeds: Vec<usize> = quads_below(&before, &rings, DEFAULT_EDGE_RATIO_FLOOR)
            .iter()
            .flat_map(|q| [q.i as usize, q.j as usize, q.a as usize, q.b as usize])
            .collect();
        let near = neighbourhood(&rings, &seeds, 2);
        let far: Vec<f64> = (0..pts.len())
            .filter(|&i| !near[i] && pts[i] != before[i])
            .map(|i| arc(pts[i], before[i]) / arc(before[i], before[rings.ring(i)[0] as usize]))
            .collect();
        let largest = far.iter().cloned().fold(0.0f64, f64::max);
        assert!(far.len() * 20 < r.cells_moved && largest < 0.05, "{} of {} cells, up to {largest:.3}", far.len(), r.cells_moved);
    }

    /// THE BREAKAGE: the repair of an existing grid opened its edges and raised
    /// the mean wind error by more than half, because its cells settled under a
    /// density guessed from their own spacings. The analytic winds read the
    /// repaired grid no worse than the one that came.
    #[test]
    fn repairing_an_existing_grid_does_not_raise_its_wind_error() {
        let spec = MeshSpec {
            background_km: 240.0,
            regions: vec![Region {
                shape: Shape::Cap { center_deg: [38.5, -97.5], radius_km: 2050.0 },
                spacing_km: 30.0,
                transition: TransitionField::Km(900.0),
            }],
            name: None,
        };
        let mut req = crate::mesh::GenerateRequest { spec, sizing_samples: 50_000, ..Default::default() };
        req.edge_ratio.floor = 0.0;
        let old = crate::mesh::generate(&req, |_| {}).unwrap().mesh;
        let options = PinchOptions::default();
        let new = crate::mesh::rebuild_finished(
            old.cell_xyz.clone(),
            old.mesh_density.clone(),
            old.nominal_min_dc,
            crate::mesh::Limits::default(),
            Some(options),
            |_| {},
        )
        .unwrap();
        let report = new.receipt.edge_ratio.as_ref().unwrap();
        assert!(report.edges_below_floor_before > 20 && report.edges_below_floor_after == 0, "{report:?}");
        let centre = crate::mesh::geom::from_lat_lon(38.5f64.to_radians(), (-97.5f64).to_radians());
        let wind = |m: &crate::mesh::derive::MpasMesh| {
            crate::mesh::windtest::run(&crate::mesh::windtest::OperatorMesh::of(m), centre, 0.15, 180.0, &[]).all
        };
        for (a, b) in wind(&old).iter().zip(&wind(&new.mesh)) {
            let r = b.tangential_wind.l2 / a.tangential_wind.l2;
            assert!(r < 1.02, "degree {}: the mean wind error is {r:.3} of the grid's that came", a.harmonic_degree);
        }
    }

    /// A MESH THAT MEETS THE FLOOR IS THE FILE IT WAS: the uniform globe,
    /// built with the stage on and off, is the same mesh under the same stamp.
    #[test]
    fn a_mesh_that_meets_the_floor_does_not_change() {
        let build = |floor: f64| {
            let mut req = crate::mesh::GenerateRequest {
                spec: MeshSpec::uniform(480.0),
                sizing_samples: 50_000,
                ..Default::default()
            };
            req.edge_ratio.floor = floor;
            crate::mesh::generate(&req, |_| {}).unwrap()
        };
        let (off, on) = (build(0.0), build(DEFAULT_EDGE_RATIO_FLOOR));
        assert!(on.mesh.cell_xyz == off.mesh.cell_xyz && on.mesh.weights_on_edge == off.mesh.weights_on_edge);
        let (a, b) = (
            crate::mesh::provenance_json(&off.receipt).unwrap(),
            crate::mesh::provenance_json(&on.receipt).unwrap(),
        );
        assert_eq!(a, b, "the stage stamped a file it did not change");
        // The reading is still in the side receipt.
        assert!(on.receipt.edge_ratio.unwrap().min_dv_over_dc_after > 0.3);
    }

    #[test]
    fn the_own_spacing_of_a_mesh_is_read_at_its_nearest_centre() {
        let pts = crate::mesh::icosa::seed(7, 3).unwrap();
        let rings = delaunay_rings(&pts).unwrap();
        let own = OwnSpacing::of(&pts, &rings);
        for k in 0..300 {
            let p = crate::mesh::density::fibonacci_point(300, k);
            let want = (0..pts.len()).min_by(|&a, &b| arc(pts[a], p).total_cmp(&arc(pts[b], p))).unwrap();
            assert_eq!(own.nearest(p), want);
        }
    }

    #[test]
    fn a_floor_no_sphere_can_have_is_refused() {
        let (mut pts, spec) = pinched_globe();
        let rings = delaunay_rings(&pts).unwrap();
        let before = pts.clone();
        let opts = PinchOptions { floor: 0.5, ..Default::default() };
        let e = finish_edge_ratio(&mut pts, &rings, &spec, &opts, |_| {}).unwrap_err().to_string();
        assert!(e.contains("twelve pentagons"), "{e}");
        assert_eq!(pts, before);
    }
}
