//! The analytic wind test: what a grid file's own TRiSK operators do to winds
//! whose every derivative is known.
//!
//! A mesh passes the emit gate on identities (sphere closure, orthogonality,
//! weight antisymmetry) that hold exactly for a Voronoi tessellation whatever
//! its shape. They say nothing about accuracy. This test does: it puts the
//! exact normal component of a smooth wind on every edge, runs the operators
//! the model runs, and compares with the exact answer at the same place.
//!
//! * tangential wind: `v_e = sum w_ee' u_e'`;
//! * vorticity at the cell corners: the circulation over the triangle's area;
//! * the vorticity gradient along the cell edge, `(q_v1 - q_v0) / dvEdge`,
//!   which is where a pinched edge shows: the error the corner vorticities
//!   carry is divided by `dvEdge`;
//! * the rotational term of the momentum equation, `sum w u' (q + q') / 2`,
//!   with the anticipated potential vorticity step of MPAS
//!   (`config_apvm_upwinding = 0.5`) off, on with one time step for every
//!   mesh of a family, and on with a time step in proportion to the mesh's
//!   finest spacing.
//!
//! The winds are a solid-body rotation and the rotational flow of a spherical
//! harmonic of degree 2, 4, 8 and 16, turned so the refined region sits where
//! each is strongest. On a family of meshes at spacings h, h/2, h/4 the
//! observed order is `log2(E(h) / E(h/2))`.
//!
//! A referee's tool ([`rw_mpas_meshq --wind-test`]): it is on no run path.

use rayon::prelude::*;
use serde::Serialize;

use crate::mesh::derive::MpasMesh;
use crate::mesh::geom::{EARTH_RADIUS_M, V3, add, cross, dot, norm, scale, sub, tangent_at, unit};

const OMEGA: f64 = 7.292_115e-5;
/// Largest wind of every test flow, m/s.
const SPEED: f64 = 40.0;
/// MPAS-A's `config_apvm_upwinding`.
const APVM: f64 = 0.5;

/// The arrays the test reads, zero-based, lengths in metres, positions on the
/// unit sphere. Every one is the grid file's own.
pub struct OperatorMesh {
    pub cell_xyz: Vec<V3>,
    pub edge_xyz: Vec<V3>,
    pub vertex_xyz: Vec<V3>,
    pub cells_on_edge: Vec<i32>,
    pub vertices_on_edge: Vec<i32>,
    pub cells_on_vertex: Vec<i32>,
    pub edges_on_vertex: Vec<i32>,
    pub n_edges_on_edge: Vec<i32>,
    pub edges_on_edge: Vec<i32>,
    pub weights_on_edge: Vec<f64>,
    pub max_edges2: usize,
    pub dc: Vec<f64>,
    pub dv: Vec<f64>,
    pub area_cell: Vec<f64>,
    pub area_triangle: Vec<f64>,
    pub kite: Vec<f64>,
}

impl OperatorMesh {
    /// The operators of a mesh in memory.
    pub fn of(m: &MpasMesh) -> OperatorMesh {
        let r = EARTH_RADIUS_M;
        let len = |v: &[f64]| v.iter().map(|x| x * r).collect();
        let area = |v: &[f64]| v.iter().map(|x| x * r * r).collect();
        OperatorMesh {
            cell_xyz: m.cell_xyz.clone(),
            edge_xyz: m.edge_xyz.clone(),
            vertex_xyz: m.vertex_xyz.clone(),
            cells_on_edge: m.cells_on_edge.clone(),
            vertices_on_edge: m.vertices_on_edge.clone(),
            cells_on_vertex: m.cells_on_vertex.clone(),
            edges_on_vertex: m.edges_on_vertex.clone(),
            n_edges_on_edge: m.n_edges_on_edge.clone(),
            edges_on_edge: m.edges_on_edge.clone(),
            weights_on_edge: m.weights_on_edge.clone(),
            max_edges2: m.max_edges2,
            dc: len(&m.dc_edge),
            dv: len(&m.dv_edge),
            area_cell: area(&m.area_cell),
            area_triangle: area(&m.area_triangle),
            kite: area(&m.kite_areas_on_vertex),
        }
    }

    /// The operators of a grid file, as the model reads them.
    pub fn read(path: &std::path::Path) -> Result<OperatorMesh, String> {
        let name = path.display().to_string();
        let f = netcrust::File::open(path).map_err(|e| format!("{name}: {e}"))?;
        let rd = |n: &str| f.read_f64(n).map_err(|e| format!("{name}: {n}: {e}"));
        let ix = |n: &str| -> Result<Vec<i32>, String> {
            Ok(rd(n)?.par_iter().map(|&v| v as i32 - 1).collect())
        };
        let radius = f.attribute("sphere_radius").and_then(|a| a.as_f64()).unwrap_or(1.0);
        let k = EARTH_RADIUS_M / radius;
        let xyz = |p: &str| -> Result<Vec<V3>, String> {
            let (x, y, z) = (rd(&format!("x{p}"))?, rd(&format!("y{p}"))?, rd(&format!("z{p}"))?);
            (0..x.len())
                .map(|i| unit([x[i], y[i], z[i]]).ok_or_else(|| format!("{name}: {p} {i} is at the centre of the sphere")))
                .collect()
        };
        let len = |n: &str| -> Result<Vec<f64>, String> { Ok(rd(n)?.iter().map(|v| v * k).collect()) };
        let area = |n: &str| -> Result<Vec<f64>, String> { Ok(rd(n)?.iter().map(|v| v * k * k).collect()) };
        let dc = len("dcEdge")?;
        let weights_on_edge = rd("weightsOnEdge")?;
        Ok(OperatorMesh {
            cell_xyz: xyz("Cell")?,
            edge_xyz: xyz("Edge")?,
            vertex_xyz: xyz("Vertex")?,
            cells_on_edge: ix("cellsOnEdge")?,
            vertices_on_edge: ix("verticesOnEdge")?,
            cells_on_vertex: ix("cellsOnVertex")?,
            edges_on_vertex: ix("edgesOnVertex")?,
            n_edges_on_edge: rd("nEdgesOnEdge")?.iter().map(|&v| v as i32).collect(),
            edges_on_edge: ix("edgesOnEdge")?,
            max_edges2: weights_on_edge.len() / dc.len().max(1),
            weights_on_edge,
            dv: len("dvEdge")?,
            dc,
            area_cell: area("areaCell")?,
            area_triangle: area("areaTriangle")?,
            kite: area("kiteAreasOnVertex")?,
        })
    }

    fn n_edges(&self) -> usize {
        self.dc.len()
    }
    fn normal(&self, e: usize) -> V3 {
        let (a, b) = (self.cells_on_edge[2 * e] as usize, self.cells_on_edge[2 * e + 1] as usize);
        unit(tangent_at(self.edge_xyz[e], sub(self.cell_xyz[b], self.cell_xyz[a]))).unwrap_or([0.0; 3])
    }
}

/// A test flow: solid-body rotation (`degree` 1) or the rotational flow of the
/// sectoral harmonic `Re((x + iy)^degree)` in a turned frame.
pub struct Flow {
    pub degree: i32,
    /// The frame's axes; the harmonic is strongest at `ex`.
    ex: V3,
    ey: V3,
    /// Streamfunction amplitude, m2/s.
    amplitude: f64,
}

impl Flow {
    /// A flow of `degree` strongest at `centre`, its lobes crossing the
    /// meridian there at 35 degrees so no mesh direction is favoured.
    pub fn at(degree: i32, centre: V3) -> Flow {
        let (e, n) = crate::mesh::geom::east_north(centre).unwrap_or(([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
        let (s, c) = 35f64.to_radians().sin_cos();
        let ey = add(scale(e, c), scale(n, s));
        // |surface gradient of Re(z^l)| is at most l on the unit sphere.
        Flow { degree, ex: centre, ey, amplitude: SPEED * EARTH_RADIUS_M / degree as f64 }
    }

    /// `(x + iy)^k` in the frame.
    fn power(&self, p: V3, k: i32) -> (f64, f64) {
        let (x, y) = (dot(p, self.ex), dot(p, self.ey));
        let (mut re, mut im) = (1.0, 0.0);
        for _ in 0..k {
            (re, im) = (re * x - im * y, re * y + im * x);
        }
        (re, im)
    }

    /// The surface gradient of `amplitude * harmonic`, per metre.
    fn gradient(&self, p: V3) -> V3 {
        let l = self.degree;
        let (re, im) = self.power(p, l - 1);
        let g = add(scale(self.ex, l as f64 * re), scale(self.ey, -(l as f64) * im));
        scale(tangent_at(p, g), self.amplitude / EARTH_RADIUS_M)
    }

    /// The wind, `k x grad psi`.
    pub fn wind(&self, p: V3) -> V3 {
        cross(p, self.gradient(p))
    }

    /// Absolute vorticity, `f + laplacian psi`.
    pub fn absolute_vorticity(&self, p: V3) -> f64 {
        let l = self.degree as f64;
        let psi = self.amplitude * self.power(p, self.degree).0;
        2.0 * OMEGA * p[2] - l * (l + 1.0) * psi / (EARTH_RADIUS_M * EARTH_RADIUS_M)
    }

    /// The surface gradient of the absolute vorticity, per metre.
    pub fn vorticity_gradient(&self, p: V3) -> V3 {
        let l = self.degree as f64;
        let planetary = scale(tangent_at(p, [0.0, 0.0, 1.0]), 2.0 * OMEGA / EARTH_RADIUS_M);
        sub(planetary, scale(self.gradient(p), l * (l + 1.0) / (EARTH_RADIUS_M * EARTH_RADIUS_M)))
    }
}

/// Root mean square (by `dcEdge * dvEdge`) and largest error, over the largest
/// exact value.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ErrorNorms {
    pub l2: f64,
    pub max: f64,
}

/// One flow on one mesh.
#[derive(Debug, Clone, Serialize)]
pub struct FlowErrors {
    pub harmonic_degree: i32,
    pub tangential_wind: ErrorNorms,
    pub corner_vorticity: ErrorNorms,
    pub vorticity_gradient_along_edge: ErrorNorms,
    /// The same gradient with the winds and corner vorticities in 32-bit, as
    /// the model carries them.
    pub vorticity_gradient_along_edge_f32: ErrorNorms,
    pub rotational_term_no_apvm: ErrorNorms,
    pub rotational_term_apvm_one_dt: ErrorNorms,
    pub rotational_term_apvm_dt_with_spacing: ErrorNorms,
}

/// The mesh's own numbers beside the errors.
#[derive(Debug, Clone, Serialize)]
pub struct WindTest {
    pub columns: usize,
    pub min_dv_over_dc: f64,
    pub largest_dc_over_dv: f64,
    pub edges_under_floor: usize,
    pub floor: f64,
    pub min_dc_edge_m: f64,
    pub dt_one_s: f64,
    pub dt_with_spacing_s: f64,
    /// Every edge.
    pub all: Vec<FlowErrors>,
    /// Only the edges under the floor and the edges of their four cells: what
    /// the pinches themselves do, which a global norm hides.
    pub at_pinches: Vec<FlowErrors>,
    /// The same test at the places named by the caller (the pinches of the
    /// unfinished mesh, measured on the finished one).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub at_named_sites: Vec<FlowErrors>,
    pub named_sites: usize,
}

fn norms(err: &[f64], weight: &[f64], keep: Option<&[bool]>, scale_by: f64) -> ErrorNorms {
    let take = |i: usize| keep.is_none_or(|k| k[i]);
    let (s, w, m) = (0..err.len())
        .into_par_iter()
        .fold(
            || (0.0f64, 0.0f64, 0.0f64),
            |(s, w, m), i| if take(i) { (s + weight[i] * err[i] * err[i], w + weight[i], m.max(err[i].abs())) } else { (s, w, m) },
        )
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2.max(b.2)));
    if w == 0.0 || scale_by == 0.0 {
        return ErrorNorms { l2: f64::NAN, max: f64::NAN };
    }
    ErrorNorms { l2: (s / w).sqrt() / scale_by, max: m / scale_by }
}

/// The edges of the four cells round every edge `pick` names.
fn neighbourhood_edges(m: &OperatorMesh, picked: &[usize]) -> Vec<bool> {
    let mut keep = vec![false; m.n_edges()];
    for &e in picked {
        keep[e] = true;
        let n = m.n_edges_on_edge[e] as usize;
        for k in 0..n {
            keep[m.edges_on_edge[e * m.max_edges2 + k] as usize] = true;
        }
    }
    keep
}

/// Run the test. `centre` is where the flows are strongest; `dt_one` the time
/// step held fixed over a family; `sites` unit vectors whose nearest edges are
/// measured as well.
pub fn run(m: &OperatorMesh, centre: V3, floor: f64, dt_one: f64, sites: &[V3]) -> WindTest {
    let ne = m.n_edges();
    let nv = m.vertex_xyz.len();
    let nc = m.cell_xyz.len();
    let ratio: Vec<f64> = (0..ne).map(|e| m.dv[e] / m.dc[e]).collect();
    let q_min = ratio.iter().cloned().fold(f64::INFINITY, f64::min);
    let dc_min = m.dc.iter().cloned().fold(f64::INFINITY, f64::min);
    let pinched: Vec<usize> = (0..ne).filter(|&e| ratio[e] < floor).collect();
    let at_pinch = neighbourhood_edges(m, &pinched);
    let named: Vec<usize> = sites
        .iter()
        .filter_map(|&s| {
            (0..ne)
                .into_par_iter()
                .map(|e| (dot(m.edge_xyz[e], s), e))
                .reduce_with(|a, b| if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) { b } else { a })
                .map(|x| x.1)
        })
        .collect();
    let at_named = neighbourhood_edges(m, &named);
    // 6 s of time step per km of the finest spacing, the model's usual rule.
    let dt_spacing = 6.0 * dc_min / 1000.0;
    let edge_area: Vec<f64> = (0..ne).map(|e| m.dc[e] * m.dv[e]).collect();
    let normals: Vec<V3> = (0..ne).into_par_iter().map(|e| m.normal(e)).collect();

    let (mut all, mut pinches, mut at_sites) = (Vec::new(), Vec::new(), Vec::new());
    for degree in [1, 2, 4, 8, 16] {
        let flow = Flow::at(degree, centre);
        let exact_wind: Vec<V3> = (0..ne).into_par_iter().map(|e| flow.wind(m.edge_xyz[e])).collect();
        let u: Vec<f64> = (0..ne).into_par_iter().map(|e| dot(exact_wind[e], normals[e])).collect();
        let tangents = |e: usize| cross(m.edge_xyz[e], normals[e]);
        let v_exact: Vec<f64> = (0..ne).into_par_iter().map(|e| dot(exact_wind[e], tangents(e))).collect();
        let fastest = exact_wind.par_iter().map(|w| norm(*w)).reduce(|| 0.0, f64::max);

        let weighted = |e: usize, f: &(dyn Fn(usize) -> f64 + Sync)| -> f64 {
            let n = m.n_edges_on_edge[e] as usize;
            (0..n)
                .map(|k| {
                    let j = m.edges_on_edge[e * m.max_edges2 + k] as usize;
                    m.weights_on_edge[e * m.max_edges2 + k] * f(j)
                })
                .sum()
        };
        let v: Vec<f64> = (0..ne).into_par_iter().map(|e| weighted(e, &|j| u[j])).collect();

        // Absolute vorticity at the corners, by the circulation.
        let circulation = |vx: usize| -> f64 {
            (0..3)
                .map(|s| {
                    let e = m.edges_on_vertex[3 * vx + s] as usize;
                    let sign = if m.vertices_on_edge[2 * e + 1] == vx as i32 { 1.0 } else { -1.0 };
                    sign * m.dc[e] * u[e]
                })
                .sum::<f64>()
        };
        let pv_v: Vec<f64> = (0..nv)
            .into_par_iter()
            .map(|x| circulation(x) / m.area_triangle[x] + 2.0 * OMEGA * m.vertex_xyz[x][2])
            .collect();
        let pv_v_exact: Vec<f64> =
            (0..nv).into_par_iter().map(|x| flow.absolute_vorticity(m.vertex_xyz[x])).collect();
        let pv_v32: Vec<f32> = (0..nv)
            .into_par_iter()
            .map(|x| {
                let mut c = 0.0f32;
                for s in 0..3 {
                    let e = m.edges_on_vertex[3 * x + s] as usize;
                    let sign = if m.vertices_on_edge[2 * e + 1] == x as i32 { 1.0f32 } else { -1.0 };
                    c += sign * m.dc[e] as f32 * u[e] as f32;
                }
                c / m.area_triangle[x] as f32 + (2.0 * OMEGA * m.vertex_xyz[x][2]) as f32
            })
            .collect();
        let largest_pv = pv_v_exact.par_iter().map(|x| x.abs()).reduce(|| 0.0, f64::max);

        let ends = |e: usize| (m.vertices_on_edge[2 * e] as usize, m.vertices_on_edge[2 * e + 1] as usize);
        let grad_t: Vec<f64> = (0..ne)
            .into_par_iter()
            .map(|e| {
                let (a, b) = ends(e);
                (pv_v[b] - pv_v[a]) / m.dv[e]
            })
            .collect();
        let grad_t32: Vec<f64> = (0..ne)
            .into_par_iter()
            .map(|e| {
                let (a, b) = ends(e);
                ((pv_v32[b] - pv_v32[a]) * (1.0 / m.dv[e]) as f32) as f64
            })
            .collect();
        let grad_exact: Vec<V3> =
            (0..ne).into_par_iter().map(|e| flow.vorticity_gradient(m.edge_xyz[e])).collect();
        let steepest = grad_exact.par_iter().map(|g| norm(*g)).reduce(|| 0.0, f64::max);

        // Vorticity at the cells by the kites, for the gradient across the edge.
        let mut pv_c = vec![0.0f64; nc];
        for x in 0..nv {
            for s in 0..3 {
                pv_c[m.cells_on_vertex[3 * x + s] as usize] += m.kite[3 * x + s] * pv_v[x];
            }
        }
        pv_c.par_iter_mut().zip(m.area_cell.par_iter()).for_each(|(p, a)| *p /= a);
        let pv_edge = |dt: f64| -> Vec<f64> {
            (0..ne)
                .into_par_iter()
                .map(|e| {
                    let (a, b) = ends(e);
                    let (c0, c1) = (m.cells_on_edge[2 * e] as usize, m.cells_on_edge[2 * e + 1] as usize);
                    0.5 * (pv_v[a] + pv_v[b])
                        - APVM * dt * (v[e] * grad_t[e] + u[e] * (pv_c[c1] - pv_c[c0]) / m.dc[e])
                })
                .collect()
        };
        let term_exact: Vec<f64> =
            (0..ne).into_par_iter().map(|e| flow.absolute_vorticity(m.edge_xyz[e]) * v_exact[e]).collect();
        let strongest = largest_pv * fastest;
        let term_error = |dt: f64| -> Vec<f64> {
            let pv = pv_edge(dt);
            (0..ne)
                .into_par_iter()
                .map(|e| weighted(e, &|j| u[j] * 0.5 * (pv[e] + pv[j])) - term_exact[e])
                .collect()
        };

        let diff = |a: &[f64], b: &(dyn Fn(usize) -> f64 + Sync)| -> Vec<f64> {
            (0..a.len()).into_par_iter().map(|i| a[i] - b(i)).collect()
        };
        let e_v = diff(&v, &|e| v_exact[e]);
        let e_z = diff(&pv_v, &|x| pv_v_exact[x]);
        // The corner's error is read on the edges it ends, so one mask serves.
        let e_z_edge: Vec<f64> = (0..ne)
            .into_par_iter()
            .map(|e| {
                let (a, b) = ends(e);
                if e_z[a].abs() > e_z[b].abs() { e_z[a] } else { e_z[b] }
            })
            .collect();
        let along = |e: usize| dot(grad_exact[e], tangents(e));
        let e_g = diff(&grad_t, &along);
        let e_g32 = diff(&grad_t32, &along);
        let (t_off, t_one, t_sp) = (term_error(0.0), term_error(dt_one), term_error(dt_spacing));
        let row = |keep: Option<&[bool]>| FlowErrors {
            harmonic_degree: degree,
            tangential_wind: norms(&e_v, &edge_area, keep, fastest),
            corner_vorticity: norms(&e_z_edge, &edge_area, keep, largest_pv),
            vorticity_gradient_along_edge: norms(&e_g, &edge_area, keep, steepest),
            vorticity_gradient_along_edge_f32: norms(&e_g32, &edge_area, keep, steepest),
            rotational_term_no_apvm: norms(&t_off, &edge_area, keep, strongest),
            rotational_term_apvm_one_dt: norms(&t_one, &edge_area, keep, strongest),
            rotational_term_apvm_dt_with_spacing: norms(&t_sp, &edge_area, keep, strongest),
        };
        all.push(row(None));
        if !pinched.is_empty() {
            pinches.push(row(Some(&at_pinch)));
        }
        if !named.is_empty() {
            at_sites.push(row(Some(&at_named)));
        }
    }
    WindTest {
        columns: nc,
        min_dv_over_dc: q_min,
        largest_dc_over_dv: 1.0 / q_min,
        edges_under_floor: pinched.len(),
        floor,
        min_dc_edge_m: dc_min,
        dt_one_s: dt_one,
        dt_with_spacing_s: dt_spacing,
        all,
        at_pinches: pinches,
        at_named_sites: at_sites,
        named_sites: named.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::density::MeshSpec;
    use crate::mesh::hull::delaunay_rings;

    fn uniform(m: u32) -> OperatorMesh {
        let mut pts = crate::mesh::icosa::seed(m, 0).unwrap();
        let n = pts.len();
        let spec = MeshSpec::uniform((4.0 * std::f64::consts::PI / n as f64).sqrt() * EARTH_RADIUS_M / 1000.0);
        crate::mesh::lloyd::relax(&mut pts, &spec, &Default::default()).unwrap();
        let rings = delaunay_rings(&pts).unwrap();
        OperatorMesh::of(&MpasMesh::derive(pts, vec![1.0; n], &rings, 0.01).unwrap())
    }

    fn centre() -> V3 {
        crate::mesh::geom::from_lat_lon(38f64.to_radians(), (-97f64).to_radians())
    }

    /// The flow's own derivatives are right: the wind is the gradient turned a
    /// quarter, and the vorticity gradient is the difference of the vorticity.
    #[test]
    fn the_exact_flow_agrees_with_its_own_differences() {
        for degree in [1, 2, 8, 16] {
            let f = Flow::at(degree, centre());
            let p = unit([0.3, -0.7, 0.4]).unwrap();
            let d = unit(tangent_at(p, [0.2, 0.5, -0.1])).unwrap();
            let h = 1e-5;
            let at = |s: f64| unit(add(p, scale(d, s * h))).unwrap();
            let want = (f.absolute_vorticity(at(1.0)) - f.absolute_vorticity(at(-1.0))) / (2.0 * h * EARTH_RADIUS_M);
            let got = dot(f.vorticity_gradient(p), d);
            assert!((want - got).abs() <= 1e-6 * norm(f.vorticity_gradient(p)), "degree {degree}: {want:e} {got:e}");
            assert!(dot(f.wind(p), p).abs() < 1e-9, "the wind leaves the sphere");
        }
    }

    /// The published operators converge on a uniform family; weights set to
    /// nothing pass every identity on padding and finiteness and fail here.
    #[test]
    fn the_tangential_wind_converges_and_zero_weights_do_not() {
        let coarse = run(&uniform(8), centre(), 0.15, 600.0, &[]);
        let fine = run(&uniform(16), centre(), 0.15, 600.0, &[]);
        let (a, b) = (coarse.all[1].tangential_wind.l2, fine.all[1].tangential_wind.l2);
        assert!(b < 0.6 * a, "halving the spacing took the error from {a:.3e} to {b:.3e}");
        assert!(b < 0.02, "{b:.3e}");
        assert!(fine.edges_under_floor == 0 && fine.at_pinches.is_empty());
        let mut dead = uniform(8);
        dead.weights_on_edge.iter_mut().for_each(|w| *w = 0.0);
        let dead = run(&dead, centre(), 0.15, 600.0, &[]);
        assert!(dead.all[1].tangential_wind.l2 > 0.1, "a mesh with no reconstruction at all passed");
    }
}
