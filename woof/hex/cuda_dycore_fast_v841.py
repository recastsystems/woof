"""Opt-in fast MPAS-A v8.4.1 dycore kernels: hoisted horizontal mixing, fused slow
tendencies, coalesced terrain metrics, and pure-FP32 fused recovery+validation.

Activated ONLY under ``WOOF_HEX_FAST_DYCORE=1`` (default OFF).

"""

from __future__ import annotations

import re
import threading
import weakref
from typing import Any
import numpy as np

from .cuda_fp32 import CUDA_FTZ_HELPERS
from . import cuda_transport_v841 as _tr_base


_FAST_DYCORE_SOURCE = CUDA_FTZ_HELPERS + r"""
#ifndef HEX_HOIST_CELL
#define HEX_HOIST_CELL 10
#endif
#ifndef HEX_HOIST_EOE
#define HEX_HOIST_EOE 10
#endif
#ifndef HEX_HOIST_ADV
#define HEX_HOIST_ADV 15
#endif

#define C2(k,c,nc) ((k)*(nc) + (c))
#define E2(k,e,ne) ((k)*(ne) + (e))
#define V2(k,v,nv) ((k)*(nv) + (v))

__constant__ float mpas_third_order_denominator = 12.0f;

static __device__ __forceinline__ float cell_sign_f(const int cell, const int edge, const int * __restrict__ coe) {
    return (coe[2 * edge] == cell) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ float vertex_sign_f(const int vertex, const int edge, const int * __restrict__ voe) {
    return (voe[2 * edge + 1] == vertex) ? 1.0f : -1.0f;
}

/* ============================================================================
 * 1. FUSED SOLVE_DIAGNOSTICS + HOISTED 2D SMAGORINSKY MIXING & PRESSURE GRAD
 * ============================================================================ */

/* Coalesced lpt-hoisted tangential_velocity using pre-transposed (eoe_sm, woe_sm) */
extern "C" __global__ void tangential_velocity_fast_v841(
    const float * __restrict__ normal_velocity,
    const int * __restrict__ eoe_sm,
    const int * __restrict__ n_edges_on_edge,
    const float * __restrict__ woe_sm,
    const int nlev, const int nedges,
    float * __restrict__ tangential_velocity,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = __ldg(&n_edges_on_edge[edge]);
    const bool hoisted = count <= HEX_HOIST_EOE;
    int nb[HEX_HOIST_EOE];
    float wt[HEX_HOIST_EOE];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_EOE; ++slot) {
        const bool live = hoisted && slot < count;
        nb[slot] = live ? __ldg(&eoe_sm[slot * nedges + edge]) : edge;
        wt[slot] = live ? __ldg(&woe_sm[slot * nedges + edge]) : 0.0f;
    }
    for (int k = k0; k < k1; ++k) {
        float val = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_EOE; ++slot) {
                if (slot < count) {
                    val = mpas_add(val, mpas_mul(wt[slot], normal_velocity[E2(k, nb[slot], nedges)]));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int ni = eoe_sm[slot * nedges + edge];
                val = mpas_add(val, mpas_mul(woe_sm[slot * nedges + edge], normal_velocity[E2(k, ni, nedges)]));
            }
        }
        tangential_velocity[E2(k, edge, nedges)] = val;
    }
}

/* Fused density_tendency pair: writes tend_rho_dynamics AND optional tend_rho_saved in 1 pass! */
extern "C" __global__ void density_tendency_pair_fast_v841(
    const float * __restrict__ mass_divergence,
    const float * __restrict__ rho_w,
    const float * __restrict__ rdzw,
    const float * __restrict__ physics_tendency,
    const int has_physics,
    const int write_saved,
    const int nlev, const int ncells,
    float * __restrict__ tend_dyn,
    float * __restrict__ tend_saved,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    float rw_lo = rho_w[C2(k0, cell, ncells)];
    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        const float rw_hi = rho_w[C2(k + 1, cell, ncells)];
        const float dyn = mpas_sub(mpas_sub(0.0f, mass_divergence[ci]),
            mpas_mul(rdzw[k], mpas_sub(rw_hi, rw_lo)));
        tend_dyn[ci] = dyn;
        if (write_saved) {
            tend_saved[ci] = has_physics ? mpas_add(dyn, physics_tendency[ci]) : dyn;
        }
        rw_lo = rw_hi;
    }
}

/* Rho-edge only (no 108 MB ke_edge write, no 108 MB u read!) */
extern "C" __global__ void rho_edge_fast_v841(
    const float * __restrict__ rho,
    const int * __restrict__ cells_on_edge,
    const int nlev, const int ncells, const int nedges,
    float * __restrict__ rho_edge,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    for (int k = k0; k < k1; ++k) {
        rho_edge[E2(k, edge, nedges)] = mpas_mul(0.5f, mpas_add(rho[C2(k, c0, ncells)], rho[C2(k, c1, ncells)]));
    }
}

/* Precompute static (vx_sm, ka_sm) for cell_diag + pv_cell (eliminates kite_slot search!) */
extern "C" __global__ void build_kite_cell_sm_v841(
    const int ncells, const int max_edges, const int vertex_degree,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ vertices_on_cell,
    const int * __restrict__ cells_on_vertex,
    const float * __restrict__ kite_areas,
    int * __restrict__ vx_sm,
    float * __restrict__ ka_sm)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    const int count = n_edges_on_cell[cell];
    for (int slot = 0; slot < max_edges; ++slot) {
        int vx = 0;
        float ka = 0.0f;
        if (slot < count) {
            vx = vertices_on_cell[cell * max_edges + slot];
            for (int k = 0; k < vertex_degree; ++k) {
                if (cells_on_vertex[vx * vertex_degree + k] == cell) {
                    ka = kite_areas[vx * vertex_degree + k];
                    break;
                }
            }
        }
        vx_sm[slot * ncells + cell] = vx;
        ka_sm[slot * ncells + cell] = ka;
    }
}

/* Vertex diagnostics: coalesced eov_sm + ke_edge in-register + float2(ke_vertex, pv_vertex)! */
extern "C" __global__ void vertex_diagnostics_hoist_fast_v841(
    const float * __restrict__ normal_velocity,
    const int * __restrict__ eov_sm,
    const int * __restrict__ vertices_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ dv_edge,
    const float * __restrict__ inv_area_triangle,
    const float * __restrict__ f_vertex,
    const int nlev, const int nedges, const int nvertices, const int vertex_degree,
    float * __restrict__ vorticity,
    float2 * __restrict__ kv_pv_vertex,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nvertices * nchunks) return;
    const int vertex = idx % nvertices;
    const int k0 = (idx / nvertices) * lpt;
    const int k1 = min(nlev, k0 + lpt);

    int ed[3];
    float sdc[3], efac[3];
    const bool deg3 = (vertex_degree == 3);
    if (deg3) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int e = eov_sm[s * nvertices + vertex];
            ed[s] = e;
            if (e >= 0) {
                const float dc = dc_edge[e];
                sdc[s] = mpas_mul(vertex_sign_f(vertex, e, vertices_on_edge), dc);
                efac[s] = mpas_mul(dc, dv_edge[e]);
            } else {
                sdc[s] = 0.0f;
                efac[s] = 0.0f;
            }
        }
    }
    const float inv_at = inv_area_triangle[vertex];
    const float r = mpas_mul(0.25f, inv_at);
    const float fv = f_vertex[vertex];

    for (int k = k0; k < k1; ++k) {
        float vort = 0.0f;
        float ke = 0.0f;
        if (deg3) {
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int e = ed[s];
                if (e >= 0) {
                    const float u = normal_velocity[E2(k, e, nedges)];
                    vort = mpas_add(vort, mpas_mul(sdc[s], u));
                    ke = mpas_add(ke, mpas_mul(efac[s], mpas_mul(u, u)));
                }
            }
        } else {
            for (int s = 0; s < vertex_degree; ++s) {
                const int e = eov_sm[s * nvertices + vertex];
                if (e < 0) continue;
                const float u = normal_velocity[E2(k, e, nedges)];
                const float dc = dc_edge[e];
                vort = mpas_add(vort, mpas_mul(mpas_mul(vertex_sign_f(vertex, e, vertices_on_edge), dc), u));
                ke = mpas_add(ke, mpas_mul(mpas_mul(dc, dv_edge[e]), mpas_mul(u, u)));
            }
        }
        vort = mpas_mul(vort, inv_at);
        ke = mpas_mul(ke, r);
        const int vi = V2(k, vertex, nvertices);
        vorticity[vi] = vort;
        kv_pv_vertex[vi] = make_float2(ke, mpas_add(fv, vort));
    }
}

extern "C" __global__ void vorticity_only_fast_v841(
    const float * __restrict__ normal_velocity,
    const int * __restrict__ eov_sm,
    const int * __restrict__ vertices_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ inv_area_triangle,
    const int nlev, const int nedges, const int nvertices, const int vertex_degree,
    float * __restrict__ vorticity,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nvertices * nchunks) return;
    const int vertex = idx % nvertices;
    const int k0 = (idx / nvertices) * lpt;
    const int k1 = min(nlev, k0 + lpt);

    int ed[3];
    float sdc[3];
    const bool deg3 = (vertex_degree == 3);
    if (deg3) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int e = eov_sm[s * nvertices + vertex];
            ed[s] = e;
            sdc[s] = (e >= 0) ? mpas_mul(((vertices_on_edge[2 * e] == vertex) ? -1.0f : 1.0f), dc_edge[e]) : 0.0f;
        }
    }
    const float inv_at = inv_area_triangle[vertex];
    for (int k = k0; k < k1; ++k) {
        float vort = 0.0f;
        if (deg3) {
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int e = ed[s];
                if (e >= 0) {
                    vort = mpas_add(vort, mpas_mul(sdc[s], normal_velocity[E2(k, e, nedges)]));
                }
            }
        } else {
            for (int s = 0; s < vertex_degree; ++s) {
                const int e = eov_sm[s * nvertices + vertex];
                if (e < 0) continue;
                vort = mpas_add(vort, mpas_mul(
                    mpas_mul(((vertices_on_edge[2 * e] == vertex) ? -1.0f : 1.0f), dc_edge[e]),
                    normal_velocity[E2(k, e, nedges)]));
            }
        }
        vorticity[V2(k, vertex, nvertices)] = mpas_mul(vort, inv_at);
    }
}

/* FUSED cell_diagnostics + pv_cell + mass_flux_divergence!
   Reads edges_sm, vx_sm, ka_sm, kv_pv_vertex (LDG.64), normal_velocity, rho_u ONCE! */
extern "C" __global__ void cell_diag_pv_massdiv_fast_v841(
    const float * __restrict__ normal_velocity,
    const float * __restrict__ rho_u,
    const float2 * __restrict__ kv_pv_vertex,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_sm,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ dv_edge,
    const float * __restrict__ inv_area_cell,
    const int * __restrict__ vx_sm,
    const float * __restrict__ ka_sm,
    const int write_pv_cell,
    const int write_mass_div,
    const int nlev, const int ncells, const int nedges, const int nvertices,
    float * __restrict__ divergence,
    float * __restrict__ kinetic_energy,
    float * __restrict__ pv_cell,
    float * __restrict__ mass_divergence,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = inv_area_cell[cell];
    const float ke_fact = 0.625f;
    const float one_minus_ke = mpas_sub(1.0f, ke_fact);

    int ed[HEX_HOIST_CELL], vx[HEX_HOIST_CELL];
    float sdv[HEX_HOIST_CELL], efac[HEX_HOIST_CELL], ka[HEX_HOIST_CELL], kc[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? edges_sm[slot * ncells + cell] : 0;
        ed[slot] = e;
        if (live) {
            const float dv = dv_edge[e];
            sdv[slot] = mpas_mul(cell_sign_f(cell, e, cells_on_edge), dv);
            efac[slot] = mpas_mul(dc_edge[e], dv);
            vx[slot] = vx_sm[slot * ncells + cell];
            const float k_area = ka_sm[slot * ncells + cell];
            ka[slot] = k_area;
            kc[slot] = mpas_mul(one_minus_ke, k_area);
        } else {
            sdv[slot] = 0.0f; efac[slot] = 0.0f; vx[slot] = 0; ka[slot] = 0.0f; kc[slot] = 0.0f;
        }
    }

    for (int k = k0; k < k1; ++k) {
        float div = 0.0f, ke = 0.0f, mdiv = 0.0f, pvc = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const int ei = E2(k, ed[slot], nedges);
                    const float u = normal_velocity[ei];
                    div = mpas_add(div, mpas_mul(sdv[slot], u));
                    ke = mpas_add(ke, mpas_mul(0.25f, mpas_mul(efac[slot], mpas_mul(u, u))));
                    if (write_mass_div) {
                        mdiv = mpas_add(mdiv, mpas_mul(sdv[slot], rho_u[ei]));
                    }
                }
            }
            div = mpas_mul(div, inv_area);
            ke = mpas_mul(mpas_mul(ke, inv_area), ke_fact);
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count && ka[slot] != 0.0f) {
                    const float2 kvpv = kv_pv_vertex[V2(k, vx[slot], nvertices)];
                    ke = mpas_add(ke, mpas_mul(mpas_mul(kc[slot], kvpv.x), inv_area));
                    if (write_pv_cell) {
                        pvc = mpas_add(pvc, mpas_mul(mpas_mul(ka[slot], kvpv.y), inv_area));
                    }
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                const int ei = E2(k, e, nedges);
                const float u = normal_velocity[ei];
                const float dv = dv_edge[e];
                const float s = mpas_mul(cell_sign_f(cell, e, cells_on_edge), dv);
                div = mpas_add(div, mpas_mul(s, u));
                ke = mpas_add(ke, mpas_mul(0.25f, mpas_mul(mpas_mul(dc_edge[e], dv), mpas_mul(u, u))));
                if (write_mass_div) mdiv = mpas_add(mdiv, mpas_mul(s, rho_u[ei]));
            }
            div = mpas_mul(div, inv_area);
            ke = mpas_mul(mpas_mul(ke, inv_area), ke_fact);
            for (int slot = 0; slot < count; ++slot) {
                const float k_area = ka_sm[slot * ncells + cell];
                if (k_area != 0.0f) {
                    const float2 kvpv = kv_pv_vertex[V2(k, vx_sm[slot * ncells + cell], nvertices)];
                    ke = mpas_add(ke, mpas_mul(mpas_mul(mpas_mul(one_minus_ke, k_area), kvpv.x), inv_area));
                    if (write_pv_cell) pvc = mpas_add(pvc, mpas_mul(mpas_mul(k_area, kvpv.y), inv_area));
                }
            }
        }
        const int ci = C2(k, cell, ncells);
        divergence[ci] = div;
        kinetic_energy[ci] = ke;
        if (write_pv_cell) pv_cell[ci] = pvc;
        if (write_mass_div) mass_divergence[ci] = mpas_mul(mdiv, inv_area);
    }
}

/* FUSED pv_edge_base + pv_apvm (kills pv_edge_base_f32 + dummy grad writes!) */
extern "C" __global__ void pv_edge_apvm_fast_v841(
    const float * __restrict__ normal_velocity,
    const float * __restrict__ tangential_velocity,
    const float2 * __restrict__ kv_pv_vertex,
    const float * __restrict__ pv_cell,
    const int * __restrict__ vertices_on_edge,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ inv_dc_edge,
    const float * __restrict__ inv_dv_edge,
    const float scale, const int has_apvm,
    const int nlev, const int ncells, const int nedges, const int nvertices,
    float * __restrict__ pv_edge,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int v0 = vertices_on_edge[2 * edge];
    const int v1 = vertices_on_edge[2 * edge + 1];
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    const float idc = inv_dc_edge[edge];
    const float idv = inv_dv_edge[edge];
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const float p0 = kv_pv_vertex[V2(k, v0, nvertices)].y;
        const float p1 = kv_pv_vertex[V2(k, v1, nvertices)].y;
        float val = mpas_mul(0.5f, mpas_add(p0, p1));
        if (has_apvm) {
            const float grad_t = mpas_mul(mpas_sub(p1, p0), idv);
            const float grad_n = mpas_mul(mpas_sub(pv_cell[C2(k, c1, ncells)], pv_cell[C2(k, c0, ncells)]), idc);
            val = mpas_sub(val, mpas_mul(scale, mpas_add(
                mpas_mul(tangential_velocity[ei], grad_t),
                mpas_mul(normal_velocity[ei], grad_n))));
        }
        pv_edge[ei] = val;
    }
}

/* Hoisted pressure_gradient_v841 (lpt chunked!) */
extern "C" __global__ void pressure_gradient_fast_v841(
    const float * __restrict__ pressure_p,
    const float * __restrict__ dpdz,
    const float * __restrict__ cqu,
    const float * __restrict__ zz,
    const float * __restrict__ zxu,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ inv_dc_edge,
    const int nlev, const int ncells, const int nedges,
    float * __restrict__ tendency,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    const float idc = inv_dc_edge[edge];
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells), ic1 = C2(k, c1, ncells);
        float normal = mpas_mul(mpas_sub(pressure_p[ic1], pressure_p[ic0]), idc);
        normal = mpas_div(normal, mpas_mul(0.5f, mpas_add(zz[ic1], zz[ic0])));
        const float terrain = mpas_mul(mpas_mul(0.5f, zxu[ei]), mpas_add(dpdz[ic0], dpdz[ic1]));
        tendency[ei] = mpas_mul(mpas_sub(0.0f, cqu[ei]), mpas_sub(normal, terrain));
    }
}

/* Hoisted momentum_filter_seed (read-only seed_u kills clone; optional delsq_u write) + lap4 */
extern "C" __global__ void momentum_filter_seed_fast_v841(
    const float * __restrict__ rho_edge,
    const float * __restrict__ divergence,
    const float * __restrict__ vorticity,
    const float * __restrict__ kdiff,
    const float * __restrict__ del2,
    const int * __restrict__ cells_on_edge,
    const int * __restrict__ vertices_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ dv_edge,
    const int seeded,
    const int write_delsq,
    const float * __restrict__ seed_u,
    const int nlev, const int ncells, const int nedges, const int nvertices,
    float * __restrict__ delsq_u,
    float * __restrict__ tendency,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = __ldg(&cells_on_edge[2 * edge]), c1 = __ldg(&cells_on_edge[2 * edge + 1]);
    const int v0 = __ldg(&vertices_on_edge[2 * edge]), v1 = __ldg(&vertices_on_edge[2 * edge + 1]);
    const float inv_dc = mpas_div(1.0f, __ldg(&dc_edge[edge]));
    const float inv_dv = mpas_min(mpas_div(1.0f, __ldg(&dv_edge[edge])), mpas_mul(4.0f, inv_dc));
    const float d2 = __ldg(&del2[edge]);
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells), ic1 = C2(k, c1, ncells);
        const float lap = mpas_sub(
            mpas_mul(mpas_sub(divergence[ic1], divergence[ic0]), inv_dc),
            mpas_mul(mpas_sub(vorticity[V2(k, v1, nvertices)], vorticity[V2(k, v0, nvertices)]), inv_dv));
        const float kedge = mpas_mul(0.5f, mpas_add(kdiff[ic0], kdiff[ic1]));
        if (write_delsq) delsq_u[ei] = lap;
        const float diff = mpas_mul(mpas_mul(mpas_mul(rho_edge[ei], kedge), lap), d2);
        tendency[ei] = seeded ? mpas_add(seed_u[ei], diff) : diff;
    }
}

extern "C" __global__ void momentum_filter_lap4_fast_v841(
    const float * __restrict__ rho_edge,
    const float * __restrict__ delsq_divergence,
    const float * __restrict__ delsq_vorticity,
    const float * __restrict__ del4,
    const int * __restrict__ cells_on_edge,
    const int * __restrict__ vertices_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ dv_edge,
    const float h4, const float div_factor,
    const int nlev, const int ncells, const int nedges, const int nvertices,
    float * __restrict__ tendency,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = cells_on_edge[2 * edge], c1 = cells_on_edge[2 * edge + 1];
    const int v0 = vertices_on_edge[2 * edge], v1 = vertices_on_edge[2 * edge + 1];
    const float inv_dc = mpas_div(1.0f, dc_edge[edge]);
    const float inv_dv = mpas_min(mpas_div(1.0f, dv_edge[edge]), mpas_mul(4.0f, inv_dc));
    const float scale = mpas_mul(del4[edge], h4);
    const float r_dc = mpas_mul(mpas_mul(scale, div_factor), inv_dc);
    const float r_dv = mpas_mul(scale, inv_dv);
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const float diffusion = mpas_mul(rho_edge[ei], mpas_sub(
            mpas_mul(mpas_sub(delsq_divergence[C2(k, c1, ncells)], delsq_divergence[C2(k, c0, ncells)]), r_dc),
            mpas_mul(mpas_sub(delsq_vorticity[V2(k, v1, nvertices)], delsq_vorticity[V2(k, v0, nvertices)]), r_dv)));
        tendency[ei] = mpas_sub(tendency[ei], diffusion);
    }
}

extern "C" __global__ void smagorinsky_hoist_fast_v841(
    const float * __restrict__ normal_velocity,
    const float * __restrict__ tangential_velocity,
    const int * __restrict__ edges_sm,
    const int * __restrict__ n_edges_on_cell,
    const float * __restrict__ c2_sm,
    const float * __restrict__ s2_sm,
    const float * __restrict__ cs_sm,
    const float strain_scale, const float ceiling,
    const int nlev, const int ncells, const int nedges,
    float * __restrict__ kdiff,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    int ed[HEX_HOIST_CELL];
    float c2[HEX_HOIST_CELL], s2[HEX_HOIST_CELL], cs[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int off = slot * ncells + cell;
        ed[slot] = live ? edges_sm[off] : 0;
        c2[slot] = live ? c2_sm[off] : 0.0f;
        s2[slot] = live ? s2_sm[off] : 0.0f;
        cs[slot] = live ? cs_sm[off] : 0.0f;
    }
    for (int k = k0; k < k1; ++k) {
        float dudx = 0.0f, dudy = 0.0f, dvdx = 0.0f, dvdy = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const int ei = E2(k, ed[slot], nedges);
                    const float u = normal_velocity[ei];
                    const float v = tangential_velocity[ei];
                    dudx = mpas_sub(mpas_add(dudx, mpas_mul(c2[slot], u)), mpas_mul(cs[slot], v));
                    dudy = mpas_sub(mpas_add(dudy, mpas_mul(cs[slot], u)), mpas_mul(s2[slot], v));
                    dvdx = mpas_add(mpas_add(dvdx, mpas_mul(cs[slot], u)), mpas_mul(c2[slot], v));
                    dvdy = mpas_add(mpas_add(dvdy, mpas_mul(s2[slot], u)), mpas_mul(cs[slot], v));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int off = slot * ncells + cell;
                const int ei = E2(k, edges_sm[off], nedges);
                const float u = normal_velocity[ei];
                const float v = tangential_velocity[ei];
                const float cc2 = c2_sm[off], ss2 = s2_sm[off], ccs = cs_sm[off];
                dudx = mpas_sub(mpas_add(dudx, mpas_mul(cc2, u)), mpas_mul(ccs, v));
                dudy = mpas_sub(mpas_add(dudy, mpas_mul(ccs, u)), mpas_mul(ss2, v));
                dvdx = mpas_add(mpas_add(dvdx, mpas_mul(ccs, u)), mpas_mul(cc2, v));
                dvdy = mpas_add(mpas_add(dvdy, mpas_mul(ss2, u)), mpas_mul(ccs, v));
            }
        }
        const float d11 = mpas_mul(2.0f, dudx);
        const float d22 = mpas_mul(2.0f, dvdy);
        const float d12 = mpas_add(dudy, dvdx);
        const float diff = mpas_sub(d11, d22);
        const float strain = mpas_sqrt(mpas_add(mpas_mul(0.25f, mpas_mul(diff, diff)), mpas_mul(d12, d12)));
        kdiff[C2(k, cell, ncells)] = mpas_min(mpas_mul(strain_scale, strain), ceiling);
    }
}

extern "C" __global__ void laplacian_divergence_hoist_fast_v841(
    const float * __restrict__ delsq_u,
    const int * __restrict__ edges_sm,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ dv_edge,
    const float * __restrict__ area_cell,
    const int nlev, const int ncells, const int nedges,
    float * __restrict__ delsq_divergence,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = mpas_div(1.0f, area_cell[cell]);
    int ed[HEX_HOIST_CELL];
    float fac[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? edges_sm[slot * ncells + cell] : 0;
        ed[slot] = e;
        fac[slot] = live ? mpas_mul(mpas_mul(inv_area, dv_edge[e]), cell_sign_f(cell, e, cells_on_edge)) : 0.0f;
    }
    for (int k = k0; k < k1; ++k) {
        float val = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) val = mpas_add(val, mpas_mul(fac[slot], delsq_u[E2(k, ed[slot], nedges)]));
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                const float f = mpas_mul(mpas_mul(inv_area, dv_edge[e]), cell_sign_f(cell, e, cells_on_edge));
                val = mpas_add(val, mpas_mul(f, delsq_u[E2(k, e, nedges)]));
            }
        }
        delsq_divergence[C2(k, cell, ncells)] = val;
    }
}

extern "C" __global__ void laplacian_vorticity_hoist_fast_v841(
    const float * __restrict__ delsq_u,
    const int * __restrict__ eov_sm,
    const int * __restrict__ vertices_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ area_triangle,
    const int nlev, const int nedges, const int nvertices, const int vertex_degree,
    float * __restrict__ delsq_vorticity,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nvertices * nchunks) return;
    const int vertex = idx % nvertices;
    const int k0 = (idx / nvertices) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const float inv_at = mpas_div(1.0f, __ldg(&area_triangle[vertex]));
    int ed[3];
    float fac[3];
    const bool deg3 = (vertex_degree == 3);
    if (deg3) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int e = __ldg(&eov_sm[s * nvertices + vertex]);
            ed[s] = e;
            fac[s] = (e >= 0) ? mpas_mul(mpas_mul(inv_at, __ldg(&dc_edge[e])), vertex_sign_f(vertex, e, vertices_on_edge)) : 0.0f;
        }
    }
    for (int k = k0; k < k1; ++k) {
        float val = 0.0f;
        if (deg3) {
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (ed[s] >= 0) val = mpas_add(val, mpas_mul(fac[s], delsq_u[E2(k, ed[s], nedges)]));
            }
        } else {
            for (int s = 0; s < vertex_degree; ++s) {
                const int e = eov_sm[s * nvertices + vertex];
                if (e < 0) continue;
                const float f = mpas_mul(mpas_mul(inv_at, dc_edge[e]), vertex_sign_f(vertex, e, vertices_on_edge));
                val = mpas_add(val, mpas_mul(f, delsq_u[E2(k, e, nedges)]));
            }
        }
        delsq_vorticity[V2(k, vertex, nvertices)] = val;
    }
}

/* FUSED theta_filter_lap2 + w_filter_lap2: optional packed float2 delsq_tw & dead-store suppression! */
extern "C" __global__ void theta_w_filter_lap2_hoist_fast_v841(
    const float * __restrict__ theta_m,
    const float * __restrict__ vertical_velocity,
    const float * __restrict__ rho_edge,
    const float * __restrict__ kdiff,
    const float * __restrict__ del2,
    const int * __restrict__ edges_sm,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ dv_edge,
    const float * __restrict__ area_cell,
    const int delsq_mode, /* 0=skip, 1=separate delsq_theta/w, 2=packed float2 delsq_tw */
    const int nlev, const int ncells, const int nedges,
    float * __restrict__ delsq_theta,
    float * __restrict__ tend_theta,
    float * __restrict__ delsq_w,
    float2 * __restrict__ delsq_tw,
    float * __restrict__ tend_w,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = mpas_div(1.0f, __ldg(&area_cell[cell]));

    int ed[HEX_HOIST_CELL], c0a[HEX_HOIST_CELL], c1a[HEX_HOIST_CELL];
    float f_th[HEX_HOIST_CELL], f_w[HEX_HOIST_CELL], d2[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? __ldg(&edges_sm[slot * ncells + cell]) : 0;
        ed[slot] = e;
        c0a[slot] = live ? __ldg(&cells_on_edge[2 * e]) : 0;
        c1a[slot] = live ? __ldg(&cells_on_edge[2 * e + 1]) : 0;
        if (live) {
            const float sgn = cell_sign_f(cell, e, cells_on_edge);
            const float inv_dc = mpas_div(1.0f, __ldg(&dc_edge[e]));
            const float dv = __ldg(&dv_edge[e]);
            f_th[slot] = mpas_mul(mpas_mul(mpas_mul(inv_area, sgn), dv), inv_dc);
            f_w[slot]  = mpas_mul(mpas_mul(mpas_mul(mpas_mul(0.5f, inv_area), sgn), dv), inv_dc);
            d2[slot]   = __ldg(&del2[e]);
        } else {
            f_th[slot] = 0.0f; f_w[slot] = 0.0f; d2[slot] = 0.0f;
        }
    }

    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        float lap_th = 0.0f, t_th = 0.0f;
        float lap_w  = 0.0f, t_w  = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const int e = ed[slot];
                    const int c0 = c0a[slot], c1 = c1a[slot];
                    const int ic0 = C2(k, c0, ncells), ic1 = C2(k, c1, ncells);
                    const float re_k = rho_edge[E2(k, e, nedges)];
                    const float ksum_k = mpas_add(kdiff[ic0], kdiff[ic1]);
                    const float fl_th = mpas_mul(mpas_mul(f_th[slot],
                        mpas_sub(theta_m[ic1], theta_m[ic0])), re_k);
                    lap_th = mpas_add(lap_th, fl_th);
                    t_th = mpas_add(t_th, mpas_mul(mpas_mul(mpas_mul(fl_th, d2[slot]), 0.5f), ksum_k));
                    if (k > 0) {
                        const int ic0m = C2(k - 1, c0, ncells), ic1m = C2(k - 1, c1, ncells);
                        const float fl_w = mpas_mul(mpas_mul(f_w[slot],
                            mpas_add(re_k, rho_edge[E2(k - 1, e, nedges)])),
                            mpas_sub(vertical_velocity[ic1], vertical_velocity[ic0]));
                        lap_w = mpas_add(lap_w, fl_w);
                        const float sum_kw = mpas_add(mpas_add(ksum_k, kdiff[ic0m]), kdiff[ic1m]);
                        t_w = mpas_add(t_w, mpas_mul(mpas_mul(mpas_mul(fl_w, d2[slot]), 0.25f), sum_kw));
                    }
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                const int c0 = cells_on_edge[2 * e], c1 = cells_on_edge[2 * e + 1];
                const int ic0 = C2(k, c0, ncells), ic1 = C2(k, c1, ncells);
                const float sgn = cell_sign_f(cell, e, cells_on_edge);
                const float inv_dc = mpas_div(1.0f, dc_edge[e]);
                const float ft = mpas_mul(mpas_mul(mpas_mul(inv_area, sgn), dv_edge[e]), inv_dc);
                const float fw = mpas_mul(mpas_mul(mpas_mul(mpas_mul(0.5f, inv_area), sgn), dv_edge[e]), inv_dc);
                const float re_k = rho_edge[E2(k, e, nedges)];
                const float ksum_k = mpas_add(kdiff[ic0], kdiff[ic1]);
                const float fl_th = mpas_mul(mpas_mul(ft, mpas_sub(theta_m[ic1], theta_m[ic0])), re_k);
                lap_th = mpas_add(lap_th, fl_th);
                t_th = mpas_add(t_th, mpas_mul(mpas_mul(mpas_mul(fl_th, del2[e]), 0.5f), ksum_k));
                if (k > 0) {
                    const int ic0m = C2(k - 1, c0, ncells), ic1m = C2(k - 1, c1, ncells);
                    const float fl_w = mpas_mul(mpas_mul(fw,
                        mpas_add(re_k, rho_edge[E2(k - 1, e, nedges)])),
                        mpas_sub(vertical_velocity[ic1], vertical_velocity[ic0]));
                    lap_w = mpas_add(lap_w, fl_w);
                    const float sum_kw = mpas_add(mpas_add(ksum_k, kdiff[ic0m]), kdiff[ic1m]);
                    t_w = mpas_add(t_w, mpas_mul(mpas_mul(mpas_mul(fl_w, del2[e]), 0.25f), sum_kw));
                }
            }
        }
        const float lw = (k == 0) ? 0.0f : lap_w;
        if (delsq_mode == 2) {
            delsq_tw[ci] = make_float2(lap_th, lw);
        } else if (delsq_mode == 1) {
            delsq_theta[ci] = lap_th;
            delsq_w[ci] = lw;
        }
        tend_theta[ci] = t_th;
        tend_w[ci] = (k == 0) ? 0.0f : t_w;
    }
    if (k1 == nlev) {
        tend_w[C2(nlev, cell, ncells)] = 0.0f;
    }
}

/* FUSED theta_filter_lap4 + w_filter_lap4 reading packed float2 delsq_tw (single LDG.64 per neighbor!) */
extern "C" __global__ void theta_w_filter_lap4_packed_hoist_fast_v841(
    const float2 * __restrict__ delsq_tw,
    const float * __restrict__ del4,
    const int * __restrict__ edges_sm,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ dv_edge,
    const float * __restrict__ area_cell,
    const float h4,
    const int nlev, const int ncells,
    float * __restrict__ tend_theta,
    float * __restrict__ tend_w,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float h4_inv_area = mpas_mul(h4, mpas_div(1.0f, __ldg(&area_cell[cell])));

    int c0a[HEX_HOIST_CELL], c1a[HEX_HOIST_CELL];
    float fac[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? __ldg(&edges_sm[slot * ncells + cell]) : 0;
        c0a[slot] = live ? __ldg(&cells_on_edge[2 * e]) : 0;
        c1a[slot] = live ? __ldg(&cells_on_edge[2 * e + 1]) : 0;
        fac[slot] = live ? mpas_mul(mpas_mul(mpas_mul(mpas_mul(__ldg(&del4[e]), h4_inv_area), __ldg(&dv_edge[e])),
            cell_sign_f(cell, e, cells_on_edge)), mpas_div(1.0f, __ldg(&dc_edge[e]))) : 0.0f;
    }
    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        float t_th = tend_theta[ci];
        float t_w  = (k > 0) ? tend_w[ci] : 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const float2 d0 = delsq_tw[C2(k, c0a[slot], ncells)];
                    const float2 d1 = delsq_tw[C2(k, c1a[slot], ncells)];
                    t_th = mpas_sub(t_th, mpas_mul(fac[slot], mpas_sub(d1.x, d0.x)));
                    if (k > 0) {
                        t_w = mpas_sub(t_w, mpas_mul(fac[slot], mpas_sub(d1.y, d0.y)));
                    }
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                const int c0 = cells_on_edge[2 * e], c1 = cells_on_edge[2 * e + 1];
                const float f = mpas_mul(mpas_mul(mpas_mul(mpas_mul(del4[e], h4_inv_area), dv_edge[e]),
                    cell_sign_f(cell, e, cells_on_edge)), mpas_div(1.0f, dc_edge[e]));
                const float2 d0 = delsq_tw[C2(k, c0, ncells)];
                const float2 d1 = delsq_tw[C2(k, c1, ncells)];
                t_th = mpas_sub(t_th, mpas_mul(f, mpas_sub(d1.x, d0.x)));
                if (k > 0) t_w = mpas_sub(t_w, mpas_mul(f, mpas_sub(d1.y, d0.y)));
            }
        }
        tend_theta[ci] = t_th;
        if (k > 0) tend_w[ci] = t_w;
    }
}

/* FUSED theta_filter_lap4 + w_filter_lap4 with hoisted topology & ZERO divisions inside k loop! */
extern "C" __global__ void theta_w_filter_lap4_hoist_fast_v841(
    const float * __restrict__ delsq_theta,
    const float * __restrict__ delsq_w,
    const float * __restrict__ del4,
    const int * __restrict__ edges_sm,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ dc_edge,
    const float * __restrict__ dv_edge,
    const float * __restrict__ area_cell,
    const float h4,
    const int nlev, const int ncells,
    float * __restrict__ tend_theta,
    float * __restrict__ tend_w,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float h4_inv_area = mpas_mul(h4, mpas_div(1.0f, area_cell[cell]));

    int c0a[HEX_HOIST_CELL], c1a[HEX_HOIST_CELL];
    float fac[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? edges_sm[slot * ncells + cell] : 0;
        c0a[slot] = live ? cells_on_edge[2 * e] : 0;
        c1a[slot] = live ? cells_on_edge[2 * e + 1] : 0;
        fac[slot] = live ? mpas_mul(mpas_mul(mpas_mul(mpas_mul(del4[e], h4_inv_area), dv_edge[e]),
            cell_sign_f(cell, e, cells_on_edge)), mpas_div(1.0f, dc_edge[e])) : 0.0f;
    }
    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        float t_th = tend_theta[ci];
        float t_w  = (k > 0) ? tend_w[ci] : 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const int ic0 = C2(k, c0a[slot], ncells);
                    const int ic1 = C2(k, c1a[slot], ncells);
                    t_th = mpas_sub(t_th, mpas_mul(fac[slot], mpas_sub(delsq_theta[ic1], delsq_theta[ic0])));
                    if (k > 0) {
                        t_w = mpas_sub(t_w, mpas_mul(fac[slot], mpas_sub(delsq_w[ic1], delsq_w[ic0])));
                    }
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                const int c0 = cells_on_edge[2 * e], c1 = cells_on_edge[2 * e + 1];
                const float f = mpas_mul(mpas_mul(mpas_mul(mpas_mul(del4[e], h4_inv_area), dv_edge[e]),
                    cell_sign_f(cell, e, cells_on_edge)), mpas_div(1.0f, dc_edge[e]));
                const int ic0 = C2(k, c0, ncells), ic1 = C2(k, c1, ncells);
                t_th = mpas_sub(t_th, mpas_mul(f, mpas_sub(delsq_theta[ic1], delsq_theta[ic0])));
                if (k > 0) t_w = mpas_sub(t_w, mpas_mul(f, mpas_sub(delsq_w[ic1], delsq_w[ic0])));
            }
        }
        tend_theta[ci] = t_th;
        if (k > 0) tend_w[ci] = t_w;
    }
}

/* ============================================================================
 * 2. FAST VECTOR MOMENTUM (STATIC REF_CORIOLIS + FUSED VERTICAL_U + EULER ADD)
 * ============================================================================ */

extern "C" __global__ void precompute_ref_coriolis_v841(
    const int nlev, const int nedges, const int max_edges2,
    const int * __restrict__ edges_on_edge,
    const int * __restrict__ n_edges_on_edge,
    const float * __restrict__ weights_on_edge,
    const float * __restrict__ reference_u,
    const float * __restrict__ f_edge,
    float * __restrict__ ref_coriolis)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    const int edge = idx % nedges;
    const int k = idx / nedges;
    const int count = n_edges_on_edge[edge];
    const float fe = f_edge[edge];
    float acc = 0.0f;
    for (int slot = 0; slot < count; ++slot) {
        const int off = edge * max_edges2 + slot;
        const int nb = edges_on_edge[off];
        acc = mpas_add(acc, mpas_mul(mpas_mul(weights_on_edge[off], reference_u[E2(k, nb, nedges)]), fe));
    }
    ref_coriolis[idx] = acc;
}

/* FUSED vertical_u + vector_momentum (eliminates 1.94 GB/step vu_tend HBM + 9 launches!) */
extern "C" __global__ void vector_momentum_fast_v841(
    const int nlev, const int ncells, const int nedges,
    const float * __restrict__ u,
    const float * __restrict__ rw,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    const float * __restrict__ rho_edge,
    const float * __restrict__ pv_edge,
    const float * __restrict__ kinetic,
    const float * __restrict__ mass_divergence,
    const int * __restrict__ cells_on_edge,
    const int * __restrict__ eoe_sm,
    const int * __restrict__ n_edges_on_edge,
    const float * __restrict__ woe_sm,
    const float * __restrict__ inv_dc_edge,
    const int has_ref_coriolis,
    const float * __restrict__ ref_coriolis,
    const int add_mode, /* 0=none, 1=+euler, 2=+euler+phys */
    const float * __restrict__ saved_euler_ru,
    const float * __restrict__ phys_ru,
    float * __restrict__ result,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_edges_on_edge[edge];
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    const float inv_dc = inv_dc_edge[edge];
    const bool hoisted = count <= HEX_HOIST_EOE;
    int nb[HEX_HOIST_EOE];
    float wt[HEX_HOIST_EOE];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_EOE; ++slot) {
        const bool live = hoisted && slot < count;
        nb[slot] = live ? eoe_sm[slot * nedges + edge] : edge;
        wt[slot] = live ? woe_sm[slot * nedges + edge] : 0.0f;
    }

    auto calc_vflux = [&](int kf) -> float {
        if (kf <= 0 || kf >= nlev) return 0.0f;
        const float vel = mpas_mul(0.5f, mpas_add(rw[C2(kf, c0, ncells)], rw[C2(kf, c1, ncells)]));
        if (kf == 1 || kf == nlev - 1) {
            return mpas_mul(vel, mpas_add(mpas_mul(fzm[kf], u[E2(kf, edge, nedges)]),
                                          mpas_mul(fzp[kf], u[E2(kf - 1, edge, nedges)])));
        }
        const float qm2 = u[E2(kf - 2, edge, nedges)];
        const float qm1 = u[E2(kf - 1, edge, nedges)];
        const float qi  = u[E2(kf,     edge, nedges)];
        const float qp1 = u[E2(kf + 1, edge, nedges)];
        return mpas_add(
            mpas_div(mpas_mul(vel, mpas_sub(mpas_mul(7.0f, mpas_add(qi, qm1)), mpas_add(qp1, qm2))), mpas_third_order_denominator),
            mpas_div(mpas_mul(mpas_abs(vel), mpas_sub(mpas_sub(qp1, qm2), mpas_mul(3.0f, mpas_sub(qi, qm1)))), mpas_third_order_denominator));
    };

    float vf_lo = calc_vflux(k0);
    for (int k = k0; k < k1; ++k) {
        const float vf_hi = calc_vflux(k + 1);
        const float vu_init = mpas_sub(0.0f, mpas_mul(rdzw[k], mpas_sub(vf_hi, vf_lo)));
        vf_lo = vf_hi;

        const int ei = E2(k, edge, nedges);
        const float pv_self = pv_edge[ei];
        float q = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_EOE; ++slot) {
                if (slot < count) {
                    const int ni = E2(k, nb[slot], nedges);
                    const float wpv = mpas_mul(0.5f, mpas_add(pv_self, pv_edge[ni]));
                    q = mpas_add(q, mpas_mul(mpas_mul(wt[slot], u[ni]), wpv));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int ni = E2(k, eoe_sm[slot * nedges + edge], nedges);
                const float wpv = mpas_mul(0.5f, mpas_add(pv_self, pv_edge[ni]));
                q = mpas_add(q, mpas_mul(mpas_mul(woe_sm[slot * nedges + edge], u[ni]), wpv));
            }
        }
        if (has_ref_coriolis) {
            q = mpas_sub(q, ref_coriolis[ei]);
        }
        const int ic0 = C2(k, c0, ncells), ic1 = C2(k, c1, ncells);
        const float grad = mpas_mul(mpas_sub(kinetic[ic1], kinetic[ic0]), inv_dc);
        const float horiz = mpas_mul(rho_edge[ei], mpas_sub(q, grad));
        float val = mpas_sub(mpas_add(vu_init, horiz),
            mpas_mul(mpas_mul(u[ei], 0.5f), mpas_add(mass_divergence[ic0], mass_divergence[ic1])));
        if (add_mode >= 1) val = mpas_add(val, saved_euler_ru[ei]);
        if (add_mode == 2) val = mpas_add(val, phys_ru[ei]);
        result[ei] = val;
    }
}

/* ============================================================================
 * 3. FUSED THETA + W EDGE FLUX, FUSED VFLUX+FINISH, COALESCED TERRAIN W/OMEGA
 * ============================================================================ */

/* Pack (theta, w) -> float2 (nlev, ncells) so 15-cell gather does ONE LDG.64! */
extern "C" __global__ void pack_theta_w_v841(
    const int total,
    const float * __restrict__ theta,
    const float * __restrict__ w,
    float2 * __restrict__ tw_pack)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    tw_pack[idx] = make_float2(theta[idx], w[idx]);
}

/* Pack (adv_sm, adv3_sm) -> float2 adv_pair_sm (max_adv, nedges) ONCE per mesh! */
extern "C" __global__ void pack_adv_pair_sm_v841(
    const int total,
    const float * __restrict__ adv_sm,
    const float * __restrict__ adv3_sm,
    float2 * __restrict__ adv_pair_sm)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    adv_pair_sm[idx] = make_float2(adv_sm[idx], adv3_sm[idx]);
}

/* FUSED theta_edge_flux + w_edge_flux: single LDG.64 tw_pack gather + float2 adv_pair_sm + lpt=nlev! */
extern "C" __global__ void theta_w_edge_flux_fast_v841(
    const int nlev, const int ncells, const int nedges,
    const float coefficient,
    const float2 * __restrict__ tw_pack,
    const float * __restrict__ ru,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float2 * __restrict__ adv_pair_sm,
    const int * __restrict__ n_adv,
    const int * __restrict__ adv_cells_sm,
    float * __restrict__ theta_flux,
    float * __restrict__ w_flux,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_adv[edge];
    const bool hoisted = count <= HEX_HOIST_ADV;
    int cl[HEX_HOIST_ADV];
    float2 ap[HEX_HOIST_ADV];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_ADV; ++slot) {
        const bool live = hoisted && slot < count;
        cl[slot] = live ? adv_cells_sm[slot * nedges + edge] : 0;
        ap[slot] = live ? adv_pair_sm[slot * nedges + edge] : make_float2(0.0f, 0.0f);
    }
    if (k0 == 0) w_flux[E2(0, edge, nedges)] = 0.0f;
    if (k1 == nlev) w_flux[E2(nlev, edge, nedges)] = 0.0f;

    float ru_prev = (k0 > 0) ? ru[E2(k0 - 1, edge, nedges)] : 0.0f;
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const float ru_k = ru[ei];
        const float cs_th = mpas_mul(coefficient, mpas_copysign(1.0f, ru_k));
        float eth = 0.0f;
        float ew = 0.0f;
        float ru_int = 0.0f, cs_w = 0.0f;
        const bool do_w = (k > 0);
        if (do_w) {
            ru_int = mpas_add(mpas_mul(fzm[k], ru_k), mpas_mul(fzp[k], ru_prev));
            cs_w = mpas_mul(coefficient, mpas_copysign(1.0f, ru_int));
        }
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_ADV; ++slot) {
                if (slot < count) {
                    const float2 tw = tw_pack[C2(k, cl[slot], ncells)];
                    eth = mpas_add(eth, mpas_mul(mpas_add(ap[slot].x, mpas_mul(cs_th, ap[slot].y)), tw.x));
                    if (do_w) {
                        ew = mpas_add(ew, mpas_mul(mpas_add(ap[slot].x, mpas_mul(cs_w, ap[slot].y)), tw.y));
                    }
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const float2 tw = tw_pack[C2(k, adv_cells_sm[slot * nedges + edge], ncells)];
                const float2 b = adv_pair_sm[slot * nedges + edge];
                eth = mpas_add(eth, mpas_mul(mpas_add(b.x, mpas_mul(cs_th, b.y)), tw.x));
                if (do_w) ew = mpas_add(ew, mpas_mul(mpas_add(b.x, mpas_mul(cs_w, b.y)), tw.y));
            }
        }
        theta_flux[ei] = mpas_mul(ru_k, eth);
        if (do_w) w_flux[ei] = mpas_mul(ru_int, ew);
        ru_prev = ru_k;
    }
}

/* FUSED theta_vertical_flux + theta_finish[_corrected] + optional euler/phys add! */
extern "C" __global__ void theta_finish_vflux_fast_v841(
    const int nlev, const int ncells, const int nedges,
    const int corrected, const float coefficient,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_sm,
    const float * __restrict__ signs_sm,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ rdzw,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ edge_flux,
    const float * __restrict__ theta,
    const float * __restrict__ theta_saved,
    const float * __restrict__ rw,
    const float * __restrict__ rw_saved,
    const float * __restrict__ ru,
    const float * __restrict__ ru_saved,
    const float * __restrict__ dv_edge,
    const int * __restrict__ cells_on_edge,
    const int add_mode, /* 0=none, 1=+euler, 2=+euler+phys, 3=+phys */
    const float * __restrict__ saved_euler_theta,
    const float * __restrict__ phys_theta,
    const int has_diab,
    const float * __restrict__ rho_diab,
    const float * __restrict__ diab_theta,
    float * __restrict__ result,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = inv_area_cell[cell];
    int ed[HEX_HOIST_CELL], c0a[HEX_HOIST_CELL], c1a[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL], sdv[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? edges_sm[slot * ncells + cell] : 0;
        const float s = live ? signs_sm[slot * ncells + cell] : 0.0f;
        ed[slot] = e;
        sg[slot] = s;
        if (corrected && live) {
            c0a[slot] = cells_on_edge[2 * e];
            c1a[slot] = cells_on_edge[2 * e + 1];
            sdv[slot] = mpas_mul(s, dv_edge[e]);
        } else {
            c0a[slot] = 0; c1a[slot] = 0; sdv[slot] = 0.0f;
        }
    }

    auto calc_th_vflux = [&](int kf) -> float {
        if (kf <= 0 || kf >= nlev) return 0.0f;
        const int ki = C2(kf, cell, ncells);
        float val;
        if (kf == 1) {
            val = mpas_mul(rw[ki], mpas_add(mpas_mul(fzm[kf], theta[ki]), mpas_mul(fzp[kf], theta[C2(kf - 1, cell, ncells)])));
        } else if (kf == nlev - 1) {
            val = mpas_mul(rw_saved[ki], mpas_add(mpas_mul(fzm[kf], theta[ki]), mpas_mul(fzp[kf], theta[C2(kf - 1, cell, ncells)])));
        } else {
            const float qm2 = theta[C2(kf - 2, cell, ncells)];
            const float qm1 = theta[C2(kf - 1, cell, ncells)];
            const float qi  = theta[ki];
            const float qp1 = theta[C2(kf + 1, cell, ncells)];
            const float vel = rw[ki];
            val = mpas_add(
                mpas_div(mpas_mul(vel, mpas_sub(mpas_mul(7.0f, mpas_add(qi, qm1)), mpas_add(qp1, qm2))), mpas_third_order_denominator),
                mpas_div(mpas_mul(mpas_mul(coefficient, mpas_abs(vel)), mpas_sub(mpas_sub(qp1, qm2), mpas_mul(3.0f, mpas_sub(qi, qm1)))), mpas_third_order_denominator));
        }
        if (kf < nlev - 1) {
            val = mpas_add(val, mpas_mul(mpas_sub(rw_saved[ki], rw[ki]),
                mpas_add(mpas_mul(fzm[kf], theta_saved[ki]), mpas_mul(fzp[kf], theta_saved[C2(kf - 1, cell, ncells)]))));
        }
        return val;
    };

    float vf_lo = calc_th_vflux(k0);
    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        float val = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) val = mpas_sub(val, mpas_mul(sg[slot], edge_flux[E2(k, ed[slot], nedges)]));
            }
            if (corrected) {
#pragma unroll
                for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                    if (slot < count) {
                        const int ei = E2(k, ed[slot], nedges);
                        const float fl = mpas_mul(mpas_mul(mpas_mul(sdv[slot], mpas_sub(ru_saved[ei], ru[ei])), 0.5f),
                            mpas_add(theta_saved[C2(k, c1a[slot], ncells)], theta_saved[C2(k, c0a[slot], ncells)]));
                        val = mpas_sub(val, fl);
                    }
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                val = mpas_sub(val, mpas_mul(signs_sm[slot * ncells + cell], edge_flux[E2(k, e, nedges)]));
            }
            if (corrected) {
                for (int slot = 0; slot < count; ++slot) {
                    const int e = edges_sm[slot * ncells + cell];
                    const int ei = E2(k, e, nedges);
                    const int c0 = cells_on_edge[2 * e], c1 = cells_on_edge[2 * e + 1];
                    const float fl = mpas_mul(mpas_mul(mpas_mul(mpas_mul(signs_sm[slot * ncells + cell], dv_edge[e]),
                        mpas_sub(ru_saved[ei], ru[ei])), 0.5f),
                        mpas_add(theta_saved[C2(k, c1, ncells)], theta_saved[C2(k, c0, ncells)]));
                    val = mpas_sub(val, fl);
                }
            }
        }
        const float vf_hi = calc_th_vflux(k + 1);
        val = mpas_sub(mpas_mul(val, inv_area), mpas_mul(rdzw[k], mpas_sub(vf_hi, vf_lo)));
        if (has_diab) val = mpas_add(val, mpas_mul(rho_diab[ci], diab_theta[ci]));
        if (add_mode == 1) val = mpas_add(val, saved_euler_theta[ci]);
        else if (add_mode == 2) val = mpas_add(mpas_add(val, saved_euler_theta[ci]), phys_theta[ci]);
        else if (add_mode == 3) val = mpas_add(val, phys_theta[ci]);
        result[ci] = val;
        vf_lo = vf_hi;
    }
}

extern "C" __global__ void add_diabatic_and_pair_f32(
    const int total, const int add_mode,
    const float * __restrict__ rho,
    const float * __restrict__ diab,
    const float * __restrict__ saved_euler,
    const float * __restrict__ phys_theta,
    float * __restrict__ tend_rt)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= total) return;
    float v = mpas_add(tend_rt[i], mpas_mul(rho[i], diab[i]));
    if (add_mode == 1) v = mpas_add(v, saved_euler[i]);
    else if (add_mode == 2) v = mpas_add(mpas_add(v, saved_euler[i]), phys_theta[i]);
    else if (add_mode == 3) v = mpas_add(v, phys_theta[i]);
    tend_rt[i] = v;
}

/* Pack (zb_cell, zb3_cell) (nlev+1, ncells, max_edges) -> coalesced float2 (nlev+1, max_used, ncells) (int64-safe)! */
extern "C" __global__ void pack_zb_pair_sm_v841(
    const int nlev, const int ncells, const int max_edges, const int max_used,
    const float * __restrict__ zb, const float * __restrict__ zb3,
    float2 * __restrict__ zb_pair_sm)
{
    const long long total = (long long)(nlev + 1) * max_used * ncells;
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    const int cell = (int)(idx % ncells);
    const long long rest = idx / ncells;
    const int slot = (int)(rest % max_used);
    const int k = (int)(rest / max_used);
    const long long src_i = ((long long)k * ncells + cell) * max_edges + slot;
    zb_pair_sm[idx] = make_float2(zb[src_i], zb3[src_i]);
}

/* FUSED w_vertical_flux + w_finish + saved_euler_rw + tendency_w_to_omega!
   Register-slides u_tendency across k (cuts u_tendency edge reads in half!), int64-safe zb index. */
extern "C" __global__ void w_tend_and_omega_fast_v841(
    const int nlev, const int ncells, const int nedges, const int max_used,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_sm,
    const float * __restrict__ signs_sm,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ rdzu,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ zz,
    const float * __restrict__ w_edge_flux,
    const float * __restrict__ w,
    const float * __restrict__ rw,
    const float * __restrict__ saved_euler_rw,
    const float * __restrict__ u_tendency,
    const float2 * __restrict__ zb_pair_sm,
    float * __restrict__ omega_tendency,
    const int lpt)
{
    const int nchunks = (nlev + 1 + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev + 1, k0 + lpt);
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = __ldg(&inv_area_cell[cell]);
    int ed[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
    float ut_prev[HEX_HOIST_CELL];
    const int k_ut_init = (k0 > 0) ? (k0 - 1) : 0;
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? __ldg(&edges_sm[slot * ncells + cell]) : 0;
        ed[slot] = e;
        sg[slot] = live ? __ldg(&signs_sm[slot * ncells + cell]) : 0.0f;
        ut_prev[slot] = (live && k_ut_init < nlev) ? u_tendency[E2(k_ut_init, e, nedges)] : 0.0f;
    }

    auto calc_w_vflux = [&](int kf) -> float {
        if (kf <= 0 || kf >= nlev) return 0.0f;
        const int ki = C2(kf, cell, ncells);
        const float vel = mpas_mul(0.5f, mpas_add(rw[ki], rw[C2(kf - 1, cell, ncells)]));
        if (kf == 1 || kf == nlev - 1) {
            return mpas_mul(mpas_mul(0.5f, vel), mpas_add(w[ki], w[C2(kf - 1, cell, ncells)]));
        }
        const float qm2 = w[C2(kf - 2, cell, ncells)];
        const float qm1 = w[C2(kf - 1, cell, ncells)];
        const float qi  = w[ki];
        const float qp1 = w[C2(kf + 1, cell, ncells)];
        return mpas_add(
            mpas_div(mpas_mul(vel, mpas_sub(mpas_mul(7.0f, mpas_add(qi, qm1)), mpas_add(qp1, qm2))), mpas_third_order_denominator),
            mpas_div(mpas_mul(mpas_abs(vel), mpas_sub(mpas_sub(qp1, qm2), mpas_mul(3.0f, mpas_sub(qi, qm1)))), mpas_third_order_denominator));
    };

    float vf_lo = (k0 > 0 && k0 < nlev) ? calc_w_vflux(k0) : 0.0f;
    float zz_prev = (k0 > 0 && k0 - 1 < nlev) ? zz[C2(k0 - 1, cell, ncells)] : zz[C2(0, cell, ncells)];
    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        if (k == 0 || k == nlev) {
            omega_tendency[ci] = 0.0f;
            if (k == 0 && k + 1 < k1) vf_lo = calc_w_vflux(1);
            continue;
        }
        const float vf_hi = calc_w_vflux(k + 1);
        float w_horiz = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) w_horiz = mpas_sub(w_horiz, mpas_mul(sg[slot], w_edge_flux[E2(k, ed[slot], nedges)]));
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                w_horiz = mpas_sub(w_horiz, mpas_mul(signs_sm[slot * ncells + cell], w_edge_flux[E2(k, e, nedges)]));
            }
        }
        float omega = mpas_add(
            mpas_sub(mpas_mul(w_horiz, inv_area), mpas_mul(rdzu[k], mpas_sub(vf_hi, vf_lo))),
            saved_euler_rw[ci]);

        const float fzm_k = fzm[k], fzp_k = fzp[k];
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const float ut = u_tendency[E2(k, ed[slot], nedges)];
                    const float flux = mpas_mul(sg[slot], mpas_add(mpas_mul(fzm_k, ut),
                        mpas_mul(fzp_k, ut_prev[slot])));
                    ut_prev[slot] = ut;
                    const float2 zb = zb_pair_sm[((long long)k * max_used + slot) * ncells + cell];
                    omega = mpas_sub(omega, mpas_mul(mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, ut), zb.y)), flux));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                const float ut = u_tendency[E2(k, e, nedges)];
                const float flux = mpas_mul(signs_sm[slot * ncells + cell], mpas_add(mpas_mul(fzm_k, ut),
                    mpas_mul(fzp_k, u_tendency[E2(k - 1, e, nedges)])));
                const float2 zb = zb_pair_sm[((long long)k * max_used + slot) * ncells + cell];
                omega = mpas_sub(omega, mpas_mul(mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, ut), zb.y)), flux));
            }
        }
        const float zz_k = zz[ci];
        omega_tendency[ci] = mpas_mul(omega, mpas_add(mpas_mul(fzm_k, zz_k), mpas_mul(fzp_k, zz_prev)));
        zz_prev = zz_k;
        vf_lo = vf_hi;
    }
}

/* ============================================================================
 * 4. PURE-FP32 FUSED RECOVERY + VALIDATION (0 .f64 OPS!)
 * ============================================================================ */

extern "C" __global__ void recover_cells_fast_v841(
    const int nlev, const int ncells, const int stage,
    const int owned_cells, const int check_valid,
    const float rgas, const float cp, const float p0,
    const float * __restrict__ rho_p_saved,
    const float * __restrict__ rtheta_p_saved,
    const float * rho_pp,
    const float * rtheta_pp,
    const int has_diabatic, const float dt,
    const float * __restrict__ diabatic_theta,
    const float * __restrict__ rho_base,
    const float * __restrict__ rtheta_base,
    const float * __restrict__ exner_base,
    const float * __restrict__ zz,
    float * rho,
    float * rtheta,
    float * __restrict__ rho_p,
    float * __restrict__ rtheta_p,
    float * __restrict__ theta,
    float * __restrict__ exner,
    float * __restrict__ pressure_p,
    int * __restrict__ invalid_flag)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= nlev * ncells) return;
    const int cell = index % ncells;
    const float density_p = mpas_add(rho_p_saved[index], rho_pp[index]);
    float theta_p = mpas_add(rtheta_p_saved[index], rtheta_pp[index]);
    const float full_rho = mpas_add(density_p, rho_base[index]);
    if (stage == 3 && has_diabatic) {
        theta_p = mpas_sub(theta_p, mpas_mul(mpas_mul(dt, full_rho), diabatic_theta[index]));
    }
    const float full_rtheta = mpas_add(theta_p, rtheta_base[index]);
    const float th = mpas_div(full_rtheta, full_rho);
    rho_p[index] = density_p;
    rtheta_p[index] = theta_p;
    rho[index] = full_rho;
    rtheta[index] = full_rtheta;
    theta[index] = th;
    int bad = 0;
    if (check_valid && cell < owned_cells) {
        bad = !(isfinite(full_rho) && full_rho > 0.0f && isfinite(full_rtheta) && full_rtheta > 0.0f
                && isfinite(th) && th > 0.0f && isfinite(density_p) && isfinite(theta_p));
    }
    if (stage == 3) {
        const float arg = mpas_mul(mpas_mul(zz[index], mpas_div(rgas, p0)), full_rtheta);
        const float rcv = mpas_div(rgas, mpas_sub(cp, rgas));
        const float val = powf(arg, rcv);
        const float pp = mpas_mul(mpas_mul(zz[index], rgas),
            mpas_add(mpas_mul(val, theta_p), mpas_mul(rtheta_base[index], mpas_sub(val, exner_base[index]))));
        exner[index] = val;
        pressure_p[index] = pp;
        if (check_valid && cell < owned_cells && !(isfinite(val) && val > 0.0f && isfinite(pp))) bad = 1;
    } else if (check_valid && cell < owned_cells) {
        const float val = exner[index];
        const float pp = pressure_p[index];
        if (!(isfinite(val) && val > 0.0f && isfinite(pp))) bad = 1;
    }
    if (bad) atomicOr(invalid_flag, 1);
}

/* FUSED final_damp + recover_edges + recover_edge_velocity + optional rho_edge + validation! */
extern "C" __global__ void recover_edges_and_u_fast_v841(
    const int nlev, const int ncells, const int nedges,
    const int owned_edges, const int check_valid,
    const float inv_acoustic_steps, const int write_flux,
    const int has_final_damp, const int damp_old_zero, const int write_ru_p_back,
    const float damp_coeff,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ rho,
    const float * __restrict__ ru_saved,
    float * __restrict__ ru_p,
    const float * ru_avg_p,
    const float * __restrict__ inv_theta_sum,
    const float * __restrict__ rtheta_pp,
    const float * __restrict__ rtheta_pp_old,
    float * __restrict__ ru,
    float * flux_u,
    float * __restrict__ normal_velocity,
    int * __restrict__ invalid_flag,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    const int validate_edge = (check_valid && edge < owned_edges) ? 1 : 0;
    int bad = 0;
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells), ic1 = C2(k, c1, ncells);
        float rp = ru_p[ei];
        if (has_final_damp) {
            const float d0 = damp_old_zero ? rtheta_pp[ic0] : mpas_sub(rtheta_pp[ic0], rtheta_pp_old[ic0]);
            const float d1 = damp_old_zero ? rtheta_pp[ic1] : mpas_sub(rtheta_pp[ic1], rtheta_pp_old[ic1]);
            rp = mpas_add(rp, mpas_mul(mpas_mul(damp_coeff, mpas_sub(d0, d1)), inv_theta_sum[ei]));
            if (write_ru_p_back) ru_p[ei] = rp;
        }
        const float rs = ru_saved[ei];
        const float r_new = mpas_add(rs, rp);
        ru[ei] = r_new;
        if (write_flux) {
            flux_u[ei] = mpas_add(rs, mpas_mul(ru_avg_p[ei], inv_acoustic_steps));
        }
        const float rho_e = mpas_mul(0.5f, mpas_add(rho[ic0], rho[ic1]));
        const float u_new = mpas_div(r_new, rho_e);
        normal_velocity[ei] = u_new;
        if (validate_edge && !(isfinite(r_new) && isfinite(u_new))) bad = 1;
    }
    if (bad) atomicOr(invalid_flag, 1);
}

/* FUSED recover_interfaces + enforce_rw_endpoints + recover_terrain_w + validation!
   Register-slides ru/rho/zz across k (cuts ru edge reads in half!), int64-safe zb index. */
extern "C" __global__ __launch_bounds__(256, 2) void recover_interfaces_and_w_fast_v841(
    const int nlev, const int ncells, const int nedges, const int max_used,
    const int owned_cells, const int check_valid,
    const float inv_acoustic_steps, const int write_flux,
    const float cf1, const float cf2, const float cf3,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_sm,
    const float * __restrict__ signs_sm,
    const float * __restrict__ rho,
    const float * __restrict__ ru,
    const float * __restrict__ rw_saved,
    const float * __restrict__ rw_p,
    const float * ww_avg_p,
    const float * __restrict__ zz,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float2 * __restrict__ zb_pair_sm,
    float * __restrict__ rw,
    float * flux_w,
    float * __restrict__ w,
    int * __restrict__ invalid_flag,
    const int lpt)
{
    const int nchunks = (nlev + 1 + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev + 1, k0 + lpt);
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const int validate_cell = (check_valid && cell < owned_cells) ? 1 : 0;
    int ed[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
    float ru_prev[HEX_HOIST_CELL];
    const int k_ru_init = (k0 > 0) ? (k0 - 1) : 0;
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? __ldg(&edges_sm[slot * ncells + cell]) : 0;
        ed[slot] = e;
        sg[slot] = live ? __ldg(&signs_sm[slot * ncells + cell]) : 0.0f;
        ru_prev[slot] = (live && k_ru_init < nlev) ? ru[E2(k_ru_init, e, nedges)] : 0.0f;
    }
    float rho_prev = (k0 > 0 && k0 - 1 < nlev) ? rho[C2(k0 - 1, cell, ncells)] : rho[C2(0, cell, ncells)];
    float zz_prev  = (k0 > 0 && k0 - 1 < nlev) ? zz[C2(k0 - 1, cell, ncells)]  : zz[C2(0, cell, ncells)];
    int bad = 0;
    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        const float rws = rw_saved[ci];
        const float rw_new = (k == 0 || k == nlev) ? 0.0f : mpas_add(rws, rw_p[ci]);
        rw[ci] = rw_new;
        if (write_flux) {
            flux_w[ci] = mpas_add(rws, mpas_mul(ww_avg_p[ci], inv_acoustic_steps));
        }
        float w_new = 0.0f;
        if (k == 0) {
            const int k1_s = (nlev > 1) ? 1 : 0;
            const int k2_s = (nlev > 2) ? 2 : k1_s;
            float val = 0.0f;
            if (hoisted) {
#pragma unroll
                for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                    if (slot < count) {
                        const int e = ed[slot];
                        const float fl = mpas_add(mpas_add(mpas_mul(cf1, ru_prev[slot]), mpas_mul(cf2, ru[E2(k1_s, e, nedges)])),
                                                  mpas_mul(cf3, ru[E2(k2_s, e, nedges)]));
                        const float2 zb = zb_pair_sm[(long long)slot * ncells + cell];
                        val = mpas_add(val, mpas_mul(mpas_mul(sg[slot], mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, fl), zb.y))), fl));
                    }
                }
            } else {
                for (int slot = 0; slot < count; ++slot) {
                    const int e = edges_sm[slot * ncells + cell];
                    const float fl = mpas_add(mpas_add(mpas_mul(cf1, ru[e]), mpas_mul(cf2, ru[E2(k1_s, e, nedges)])),
                                              mpas_mul(cf3, ru[E2(k2_s, e, nedges)]));
                    const float2 zb = zb_pair_sm[(long long)slot * ncells + cell];
                    val = mpas_add(val, mpas_mul(mpas_mul(signs_sm[slot * ncells + cell], mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, fl), zb.y))), fl));
                }
            }
            const float bdens = mpas_add(mpas_add(mpas_mul(cf1, rho_prev), mpas_mul(cf2, rho[C2(k1_s, cell, ncells)])),
                                         mpas_mul(cf3, rho[C2(k2_s, cell, ncells)]));
            w_new = mpas_div(val, bdens);
        } else if (k < nlev) {
            const float fzm_k = fzm[k], fzp_k = fzp[k];
            const float zz_k = zz[ci];
            const float metric = mpas_add(mpas_mul(fzm_k, zz_k), mpas_mul(fzp_k, zz_prev));
            zz_prev = zz_k;
            float val = mpas_div(rw_new, metric);
            if (hoisted) {
#pragma unroll
                for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                    if (slot < count) {
                        const float ru_k = ru[E2(k, ed[slot], nedges)];
                        const float fl = mpas_add(mpas_mul(fzm_k, ru_k), mpas_mul(fzp_k, ru_prev[slot]));
                        ru_prev[slot] = ru_k;
                        const float2 zb = zb_pair_sm[((long long)k * max_used + slot) * ncells + cell];
                        val = mpas_add(val, mpas_mul(mpas_mul(sg[slot], mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, fl), zb.y))), fl));
                    }
                }
            } else {
                for (int slot = 0; slot < count; ++slot) {
                    const int e = edges_sm[slot * ncells + cell];
                    const float fl = mpas_add(mpas_mul(fzm_k, ru[E2(k, e, nedges)]), mpas_mul(fzp_k, ru[E2(k - 1, e, nedges)]));
                    const float2 zb = zb_pair_sm[((long long)k * max_used + slot) * ncells + cell];
                    val = mpas_add(val, mpas_mul(mpas_mul(signs_sm[slot * ncells + cell], mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, fl), zb.y))), fl));
                }
            }
            const float rho_k = rho[ci];
            const float dens = mpas_add(mpas_mul(fzm_k, rho_k), mpas_mul(fzp_k, rho_prev));
            rho_prev = rho_k;
            w_new = mpas_div(val, dens);
        }
        w[ci] = w_new;
        if (validate_cell && !(isfinite(rw_new) && isfinite(w_new))) bad = 1;
    }
    if (bad) atomicOr(invalid_flag, 1);
}

/* Precomputed FP32 wind_trig float4(cosf(lat), sinf(lat), cosf(lon), sinf(lon)) eliminates
   libdevice FP64 sinf/cosf ops and 160-byte local stack frame on sm_120/sm_103! */
extern "C" __global__ void reconstruct_winds_fast_v841_f32(
    const int nlev, const int ncells, const int nedges, const int maxedges,
    const float * __restrict__ normal_velocity,
    const int * __restrict__ edges_on_cell,
    const int * __restrict__ n_edges_on_cell,
    const float * __restrict__ coeffs_reconstruct,
    const float4 * __restrict__ wind_trig,
    float * __restrict__ u_p,
    float * __restrict__ v_p,
    int * __restrict__ invalid,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = __ldg(&n_edges_on_cell[cell]);
    const float4 tr = __ldg(&wind_trig[cell]);
    const float clat = tr.x;
    const float slat = tr.y;
    const float clon = tr.z;
    const float slon = tr.w;
    const int base = cell * maxedges;
    int ed[10];
    float cx[10], cy[10], cz[10];
    const bool hoisted = (count <= 10);
    if (hoisted) {
#pragma unroll
        for (int s = 0; s < 10; ++s) {
            const bool live = s < count;
            ed[s] = live ? __ldg(&edges_on_cell[base + s]) : 0;
            const int ci = (base + s) * 3;
            cx[s] = live ? __ldg(&coeffs_reconstruct[ci]) : 0.0f;
            cy[s] = live ? __ldg(&coeffs_reconstruct[ci + 1]) : 0.0f;
            cz[s] = live ? __ldg(&coeffs_reconstruct[ci + 2]) : 0.0f;
        }
    }
    int bad = 0;
    for (int k = k0; k < k1; ++k) {
        float rx = 0.0f, ry = 0.0f, rz = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int s = 0; s < 10; ++s) {
                if (s < count) {
                    const float val = normal_velocity[k * nedges + ed[s]];
                    if (!isfinite(val)) bad = 1;
                    rx = mpas_add(rx, mpas_mul(cx[s], val));
                    ry = mpas_add(ry, mpas_mul(cy[s], val));
                    rz = mpas_add(rz, mpas_mul(cz[s], val));
                }
            }
        } else {
            for (int s = 0; s < count; ++s) {
                const int e = edges_on_cell[base + s];
                const int ci = (base + s) * 3;
                const float val = normal_velocity[k * nedges + e];
                if (!isfinite(val)) bad = 1;
                rx = mpas_add(rx, mpas_mul(coeffs_reconstruct[ci], val));
                ry = mpas_add(ry, mpas_mul(coeffs_reconstruct[ci + 1], val));
                rz = mpas_add(rz, mpas_mul(coeffs_reconstruct[ci + 2], val));
            }
        }
        const int i = k * ncells + cell;
        u_p[i] = mpas_add(mpas_mul(mpas_sub(0.0f, rx), slon), mpas_mul(ry, clon));
        const float horiz = mpas_add(mpas_mul(rx, clon), mpas_mul(ry, slon));
        v_p[i] = mpas_add(mpas_mul(mpas_sub(0.0f, horiz), slat), mpas_mul(rz, clat));
    }
    if (bad) atomicExch(invalid, 1);
}

"""



# --------------------------------------------------------------------------------------------------
# Wave 5 (experimental opt-in WOOF_HEX_FAST_WAVE5=1 inside the fast path; turbo_controls.fast_wave5_enabled).
# With the switch unset nothing below is compiled or launched: every kernel comes from _FAST_DYCORE_SOURCE under
# the 0.7.1 module key.  With it set, every kernel of this module comes from _FAST_DYCORE_SOURCE_W5:
#   * cells are hoisted into 6 register slots instead of 10 (cells with 7+ edges take the unhoisted loop);
#   * the six third-order vertical fluxes multiply by 1/12 instead of dividing by 12;
#   * rho_edge is formed inside the PV edge kernel (one launch and one rho gather less), which also writes the
#     packed (u, pv) edge pair that the momentum kernel reads with one 8-byte load per neighbour edge.
# --------------------------------------------------------------------------------------------------

def _w5_replace(source: str, old: str, new: str, count: int = 1) -> str:
    """Replace ``old`` exactly ``count`` times, or refuse by name (the Wave-5 source is derived from 0.7.1's)."""
    found = source.count(old)
    if found != count:
        raise RuntimeError(f"Wave-5 dycore source derivation: expected {count} of {old[:60]!r}, found {found}")
    return source.replace(old, new)


def _w5_kernel_text(source: str, name: str) -> str:
    head = f'extern "C" __global__ void {name}('
    start = source.find(head)
    end = source.find("\n}\n", start)
    if start < 0 or end < 0 or source.count(head) != 1:
        raise RuntimeError(f"Wave-5 dycore source derivation: kernel {name} not found once")
    return source[start:end + 3]


def _w5_dycore_source() -> str:
    src = _w5_replace(_FAST_DYCORE_SOURCE, "#ifndef HEX_HOIST_CELL\n#define HEX_HOIST_CELL 10\n",
                      "#ifndef HEX_HOIST_CELL\n#define HEX_HOIST_CELL 6\n")
    src = _w5_replace(src, "__constant__ float mpas_third_order_denominator = 12.0f;",
                      "static __device__ constexpr float mpas_inv_12 = 1.0f / 12.0f;")
    src = _w5_replace(
        src,
        "mpas_div(mpas_mul(vel, mpas_sub(mpas_mul(7.0f, mpas_add(qi, qm1)), mpas_add(qp1, qm2))), "
        "mpas_third_order_denominator)",
        "mpas_mul(mpas_mul(vel, mpas_sub(mpas_mul(7.0f, mpas_add(qi, qm1)), mpas_add(qp1, qm2))), mpas_inv_12)",
        count=3,
    )
    src = _w5_replace(
        src,
        "mpas_div(mpas_mul(mpas_abs(vel), mpas_sub(mpas_sub(qp1, qm2), mpas_mul(3.0f, mpas_sub(qi, qm1)))), "
        "mpas_third_order_denominator)",
        "mpas_mul(mpas_mul(mpas_abs(vel), mpas_sub(mpas_sub(qp1, qm2), mpas_mul(3.0f, mpas_sub(qi, qm1)))), "
        "mpas_inv_12)",
        count=2,
    )
    src = _w5_replace(
        src,
        "mpas_div(mpas_mul(mpas_mul(coefficient, mpas_abs(vel)), mpas_sub(mpas_sub(qp1, qm2), "
        "mpas_mul(3.0f, mpas_sub(qi, qm1)))), mpas_third_order_denominator)",
        "mpas_mul(mpas_mul(mpas_mul(coefficient, mpas_abs(vel)), mpas_sub(mpas_sub(qp1, qm2), "
        "mpas_mul(3.0f, mpas_sub(qi, qm1)))), mpas_inv_12)",
    )
    if "mpas_third_order_denominator" in src:
        raise RuntimeError("Wave-5 dycore source derivation: a division by the third-order denominator is left")

    pv = _w5_kernel_text(_FAST_DYCORE_SOURCE, "pv_edge_apvm_fast_v841")
    pv = _w5_replace(pv, "pv_edge_apvm_fast_v841(", "pv_edge_upv_rho_w5_v841(")
    pv = _w5_replace(pv, "    const float * __restrict__ pv_cell,\n",
                     "    const float * __restrict__ pv_cell,\n    const float * __restrict__ rho,\n")
    pv = _w5_replace(pv, "    float * __restrict__ pv_edge,\n",
                     "    float * __restrict__ pv_edge,\n    float2 * __restrict__ u_pv_edge,\n"
                     "    float * __restrict__ rho_edge,\n")
    pv = _w5_replace(pv, "        pv_edge[ei] = val;\n",
                     "        pv_edge[ei] = val;\n"
                     "        u_pv_edge[ei] = make_float2(normal_velocity[ei], val);\n"
                     "        rho_edge[ei] = mpas_mul(0.5f, mpas_add(rho[C2(k, c0, ncells)], rho[C2(k, c1, ncells)]));\n")

    vm = _w5_kernel_text(_FAST_DYCORE_SOURCE, "vector_momentum_fast_v841")
    vm = _w5_replace(vm, "vector_momentum_fast_v841(", "vector_momentum_upv_w5_v841(")
    vm = _w5_replace(vm, "    const float * __restrict__ pv_edge,\n", "    const float2 * __restrict__ u_pv_edge,\n")
    vm = _w5_replace(vm, "        const float pv_self = pv_edge[ei];\n",
                     "        const float2 self_upv = u_pv_edge[ei];\n        const float pv_self = self_upv.y;\n")
    vm = _w5_replace(
        vm,
        "                    const int ni = E2(k, nb[slot], nedges);\n"
        "                    const float wpv = mpas_mul(0.5f, mpas_add(pv_self, pv_edge[ni]));\n"
        "                    q = mpas_add(q, mpas_mul(mpas_mul(wt[slot], u[ni]), wpv));\n",
        "                    const float2 nb_upv = u_pv_edge[E2(k, nb[slot], nedges)];\n"
        "                    const float wpv = mpas_mul(0.5f, mpas_add(pv_self, nb_upv.y));\n"
        "                    q = mpas_add(q, mpas_mul(mpas_mul(wt[slot], nb_upv.x), wpv));\n",
    )
    vm = _w5_replace(
        vm,
        "                const int ni = E2(k, eoe_sm[slot * nedges + edge], nedges);\n"
        "                const float wpv = mpas_mul(0.5f, mpas_add(pv_self, pv_edge[ni]));\n"
        "                q = mpas_add(q, mpas_mul(mpas_mul(woe_sm[slot * nedges + edge], u[ni]), wpv));\n",
        "                const float2 nb_upv = u_pv_edge[E2(k, eoe_sm[slot * nedges + edge], nedges)];\n"
        "                const float wpv = mpas_mul(0.5f, mpas_add(pv_self, nb_upv.y));\n"
        "                q = mpas_add(q, mpas_mul(mpas_mul(woe_sm[slot * nedges + edge], nb_upv.x), wpv));\n",
    )
    vm = _w5_replace(vm, "            mpas_mul(mpas_mul(u[ei], 0.5f),", "            mpas_mul(mpas_mul(self_upv.x, 0.5f),")
    if re.search(r"(?<!u_)pv_edge\[|\bu\[(ni|ei)\]", vm):
        raise RuntimeError("Wave-5 dycore source derivation: a scalar pv_edge read is left in the momentum kernel")
    # The two new kernels carry the derived arithmetic too (they are appended after the replacements).
    extra = "\n/* Wave 5: fused PV edge + rho_edge + packed (u, pv) edge pair, and the momentum kernel that reads it */\n" + pv + "\n" + vm
    extra = _w5_replace(
        extra,
        "mpas_div(mpas_mul(vel, mpas_sub(mpas_mul(7.0f, mpas_add(qi, qm1)), mpas_add(qp1, qm2))), "
        "mpas_third_order_denominator)",
        "mpas_mul(mpas_mul(vel, mpas_sub(mpas_mul(7.0f, mpas_add(qi, qm1)), mpas_add(qp1, qm2))), mpas_inv_12)",
    )
    extra = _w5_replace(
        extra,
        "mpas_div(mpas_mul(mpas_abs(vel), mpas_sub(mpas_sub(qp1, qm2), mpas_mul(3.0f, mpas_sub(qi, qm1)))), "
        "mpas_third_order_denominator)",
        "mpas_mul(mpas_mul(mpas_abs(vel), mpas_sub(mpas_sub(qp1, qm2), mpas_mul(3.0f, mpas_sub(qi, qm1)))), "
        "mpas_inv_12)",
    )
    return src + extra


_FAST_DYCORE_SOURCE_W5 = _w5_dycore_source()
DYCORE_MODULE_KEY = "hexcore.cuda_dycore_fast_v841.v6"
DYCORE_W5_MODULE_KEY = "hexcore.cuda_dycore_fast_v841.w5"
_W5_ONLY_KERNELS = frozenset(("pv_edge_upv_rho_w5_v841", "vector_momentum_upv_w5_v841"))
#: One (normal velocity, pv_edge, packed (u, pv) pair) per (horizontal operator, stream): the pair the Wave-5
#: diagnostics wrote, handed to the momentum kernel only when it is called with those very arrays.  Replaced on
#: every diagnostics call, so it holds at most one pair per operator and stream.
_UPV_EDGE_CACHE: dict[tuple[int, int], tuple[Any, Any, Any]] = {}
_W5_SWITCH_MEMO: list[Any] = [None, False]
#: How often the momentum kernel found the diagnostics' packed pair (hit) or packed one itself (packed).
W5_UPV_STATS: dict[str, int] = {"hit": 0, "packed": 0}


def _wave5() -> bool:
    import os
    raw = tuple(os.environ.get(n) for n in ("WOOF_HEX_FAST_WAVE5", "GPUWM_FWD_SPEED", "WOOF_HEX_FAST_DYCORE"))
    if _W5_SWITCH_MEMO[0] != raw:
        from .turbo_controls import fast_wave5_enabled
        _W5_SWITCH_MEMO[1] = bool(fast_wave5_enabled())
        _W5_SWITCH_MEMO[0] = raw
    return bool(_W5_SWITCH_MEMO[1])

_KERNELS: dict[tuple[Any, str], Any] = {}
_COMPILE_LOCK = threading.Lock()
_CACHE_LOCK = threading.RLock()
_ZB_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any, int, Any, int]] = {}
_REF_CORIOLIS_CACHE: dict[tuple[Any, ...], tuple[Any, Any | None, Any | None, int]] = {}
_KITE_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any, Any, int]] = {}
_ADV_PAIR_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any, Any, int]] = {}
_MASS_DIV_CACHE: dict[tuple[int, int], tuple[Any, Any]] = {}
_STENCIL_SM_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any, int]] = {}
_WARMED_WIND_TRIG_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any, Any, int]] = {}
_DUMMY_F32_CACHE: dict[int, Any] = {}


def _is_capturing(cp: Any) -> bool:
    try:
        stream = cp.cuda.get_current_stream()
        return bool(getattr(stream, "is_capturing", lambda: False)())
    except Exception:
        return False


def _record_stream_ready(cp: Any) -> tuple[Any, int]:
    """Fence one-time static cache fill on its producing stream before publication.

    Called only once per mesh/device outside capture; guarantees every subsequent
    eager or cross-stream CUDA-Graph capture hit reads completed HBM with zero
    cross-stream ``wait_event`` or ``cudaEventQuery`` calls during capture.
    """
    stream = cp.cuda.get_current_stream()
    ev = cp.cuda.Event(disable_timing=True)
    ev.record(stream)
    ev.synchronize()
    return None, int(stream.ptr)


def _wait_stream_ready(cp: Any, ev: Any | None, src_stream_ptr: int) -> None:
    if ev is None:
        return
    stream = cp.cuda.get_current_stream()
    if int(stream.ptr) != int(src_stream_ptr) or int(stream.ptr) in (0, 1, 2):
        stream.wait_event(ev)


def _get_dummy_f32(cp: Any) -> Any:
    dev = int(cp.cuda.Device().id)
    arr = _DUMMY_F32_CACHE.get(dev)
    if arr is None:
        arr = cp.zeros((1,), dtype=cp.float32)
        _DUMMY_F32_CACHE[dev] = arr
    return arr


def get_wind_trig(
    lat_cell: Any,
    lon_cell: Any,
    *,
    mesh: Any | None = None,
    ncells: int | None = None,
) -> Any:
    """Compute per-cell FP32 float4(cosf(lat), sinf(lat), cosf(lon), sinf(lon)).

    Caches ONLY on an explicit immutable ``mesh`` owner outside active stream capture
    (with a cross-stream producer event). Standalone calls compute live so in-place
    coordinate mutations and cold graph captures can never observe stale or uninitialized data.
    """
    cp = _tr_base._cupy()
    if lat_cell.ndim != 1 or lon_cell.ndim != 1 or int(lat_cell.size) != int(lon_cell.size):
        raise ValueError(
            f"lat_cell and lon_cell must be 1-D with matching length, got {lat_cell.shape} and {lon_cell.shape}"
        )
    n = int(lat_cell.size)
    if ncells is not None and n != int(ncells):
        raise ValueError(f"lat_cell/lon_cell length {n} != expected ncells {int(ncells)}")
    dev = int(cp.cuda.Device().id)
    capturing = _is_capturing(cp)
    wkey = (dev, id(lat_cell), id(lon_cell), int(lat_cell.data.ptr), int(lon_cell.data.ptr), n)
    if mesh is not None:
        cached = getattr(mesh, "_fast_wind_trig_cache", None)
        if cached is not None and cached[0] == dev and cached[1] is lat_cell and cached[2] is lon_cell:
            _wait_stream_ready(cp, cached[4], cached[5])
            return cached[3]
    else:
        with _CACHE_LOCK:
            hit = _WARMED_WIND_TRIG_CACHE.get(wkey)
        if hit is not None and hit[0] is lat_cell and hit[1] is lon_cell:
            _wait_stream_ready(cp, hit[3], hit[4])
            return hit[2]
    lat32 = lat_cell.astype(cp.float32, copy=False)
    lon32 = lon_cell.astype(cp.float32, copy=False)
    out = cp.empty((n, 4), dtype=cp.float32)
    out[:, 0] = cp.cos(lat32)
    out[:, 1] = cp.sin(lat32)
    out[:, 2] = cp.cos(lon32)
    out[:, 3] = cp.sin(lon32)
    if mesh is not None and not capturing:
        ev, sptr = _record_stream_ready(cp)
        try:
            mesh._fast_wind_trig_cache = (dev, lat_cell, lon_cell, out, ev, sptr)
        except Exception:
            pass
        with _CACHE_LOCK:
            if len(_WARMED_WIND_TRIG_CACHE) >= 8:
                _WARMED_WIND_TRIG_CACHE.clear()
            _WARMED_WIND_TRIG_CACHE[wkey] = (lat_cell, lon_cell, out, ev, sptr)
    return out


def fast_stencil_layout(arrays: tuple[Any, ...], extent: int) -> tuple[Any, ...]:
    """Stream-safe, capture-safe static mesh stencil transpose cache."""
    cp = _tr_base._cupy()
    dev = int(cp.cuda.Device().id)
    capturing = _is_capturing(cp)
    out = []
    for arr in arrays:
        key = (dev, int(arr.data.ptr), tuple(arr.shape), int(extent))
        with _CACHE_LOCK:
            hit = _STENCIL_SM_CACHE.get(key)
        if hit is not None and hit[0] is arr:
            _wait_stream_ready(cp, hit[2], hit[3])
            out.append(hit[1])
            continue
        if arr.shape[0] == extent:
            t = arr.T.copy(order="C")
        elif arr.shape[0] == extent - 1:
            t = cp.zeros((arr.shape[1], extent), dtype=arr.dtype)
            t[:, :-1] = arr.T
        else:
            raise ValueError("native stencil extent differs from physical plus dummy")
        if not capturing:
            ev, sptr = _record_stream_ready(cp)
            with _CACHE_LOCK:
                if len(_STENCIL_SM_CACHE) >= 32:
                    _STENCIL_SM_CACHE.clear()
                _STENCIL_SM_CACHE[key] = (arr, t, ev, sptr)
        out.append(t)
    return tuple(out)


def get_cached_mass_divergence(horiz: Any, rho_u: Any) -> Any | None:
    cp = getattr(horiz, "cp", None)
    sptr = int(cp.cuda.get_current_stream().ptr) if cp is not None else 0
    hit = _MASS_DIV_CACHE.get((id(horiz), sptr))
    if hit is not None and hit[0] is rho_u:
        return hit[1]
    return None


def invalidate_mass_divergence_cache(horiz: Any) -> None:
    dead = [k for k in _MASS_DIV_CACHE if k[0] == id(horiz)]
    for k in dead:
        _MASS_DIV_CACHE.pop(k, None)


def _get_kernel(name: str, kernel_cache: Any | None) -> Any:
    cache = _tr_base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _tr_base._CACHE = KernelCache()
    w5 = _wave5()
    if name in _W5_ONLY_KERNELS and not w5:
        raise ValueError(f"{name} is a Wave-5 kernel (WOOF_HEX_FAST_WAVE5=1 only)")
    key = (id(cache), ("w5:" + name) if w5 else name)
    k = _KERNELS.get(key)
    if k is None:
        with _COMPILE_LOCK:
            k = _KERNELS.get(key)
            if k is None:
                if w5:
                    k = cache.raw_kernel(name, _FAST_DYCORE_SOURCE_W5, module_key=DYCORE_W5_MODULE_KEY)
                else:
                    k = cache.raw_kernel(name, _FAST_DYCORE_SOURCE, module_key=DYCORE_MODULE_KEY)
                _KERNELS[key] = k
    return k


def _launch_1d(k: Any, count: int, args: tuple[Any, ...], block: int = 256) -> None:
    if count <= 0:
        return
    blocks = (int(count) + block - 1) // block
    k((blocks,), (block,), args)


def _full_lpt(nlev: int) -> int:
    return 7 if nlev >= 7 else nlev


def _edge_hoist_lpt(nlev: int, nedges: int) -> int:
    if nedges >= 100_000 and nlev >= 28:
        return 28
    if nedges >= 50_000 and nlev >= 14:
        return 14
    return _full_lpt(nlev)


def get_zb_pair_sm(zb: Any, zb3: Any, n_edges_on_cell: Any, kernel_cache: Any | None) -> tuple[Any, int]:
    """Return cached coalesced float2 (nlev+1, max_used, ncells) terrain metric table."""
    cp = _tr_base._cupy()
    key = (int(cp.cuda.Device().id), int(zb.data.ptr), int(zb3.data.ptr), tuple(zb.shape))
    with _CACHE_LOCK:
        hit = _ZB_CACHE.get(key)
    if hit is not None and hit[0] is zb and hit[1] is zb3:
        _wait_stream_ready(cp, hit[4], hit[5])
        return hit[2], hit[3]
    capturing = _is_capturing(cp)
    nlev_p1, ncells, max_edges = map(int, zb.shape)
    max_used = max_edges if capturing else min(max_edges, max(1, int(cp.max(n_edges_on_cell).item())))
    out = cp.empty((nlev_p1, max_used, ncells, 2), dtype=cp.float32)
    _launch_1d(
        _get_kernel("pack_zb_pair_sm_v841", kernel_cache),
        nlev_p1 * max_used * ncells,
        (np.int32(nlev_p1 - 1), np.int32(ncells), np.int32(max_edges), np.int32(max_used), zb, zb3, out),
    )
    if not capturing:
        ev, sptr = _record_stream_ready(cp)
        with _CACHE_LOCK:
            if len(_ZB_CACHE) >= 4:
                _ZB_CACHE.clear()
            _ZB_CACHE[key] = (zb, zb3, out, max_used, ev, sptr)
    return out, max_used


def get_kite_cell_sm(mesh: Any, kernel_cache: Any | None) -> tuple[Any, Any]:
    """Return cached slot-major (vx_sm, ka_sm) for cell_diag + pv_cell (zero kite_slot search!)."""
    cp = _tr_base._cupy()
    voc = mesh.vertices_on_cell
    key = (int(cp.cuda.Device().id), int(voc.data.ptr))
    with _CACHE_LOCK:
        hit = _KITE_CACHE.get(key)
    if hit is not None and hit[0] is voc:
        _wait_stream_ready(cp, hit[3], hit[4])
        return hit[1], hit[2]
    capturing = _is_capturing(cp)
    ncells, max_edges = map(int, voc.shape)
    vdeg = int(mesh.cells_on_vertex.shape[1])
    vx_sm = cp.empty((max_edges, ncells), dtype=cp.int32)
    ka_sm = cp.empty((max_edges, ncells), dtype=cp.float32)
    _launch_1d(
        _get_kernel("build_kite_cell_sm_v841", kernel_cache),
        ncells,
        (
            np.int32(ncells), np.int32(max_edges), np.int32(vdeg),
            mesh.n_edges_on_cell, voc, mesh.cells_on_vertex, mesh.kite_areas_on_vertex,
            vx_sm, ka_sm,
        ),
    )
    if not capturing:
        ev, sptr = _record_stream_ready(cp)
        with _CACHE_LOCK:
            if len(_KITE_CACHE) >= 4:
                _KITE_CACHE.clear()
            _KITE_CACHE[key] = (voc, vx_sm, ka_sm, ev, sptr)
    return vx_sm, ka_sm


def get_adv_pair_sm(adv_sm: Any, adv3_sm: Any, kernel_cache: Any | None) -> Any:
    """Return cached float2 (max_adv, nedges) packed advection weights."""
    cp = _tr_base._cupy()
    key = (int(cp.cuda.Device().id), int(adv_sm.data.ptr), int(adv3_sm.data.ptr))
    with _CACHE_LOCK:
        hit = _ADV_PAIR_CACHE.get(key)
    if hit is not None and hit[0] is adv_sm and hit[1] is adv3_sm:
        _wait_stream_ready(cp, hit[3], hit[4])
        return hit[2]
    capturing = _is_capturing(cp)
    out = cp.empty(adv_sm.shape + (2,), dtype=cp.float32)
    _launch_1d(
        _get_kernel("pack_adv_pair_sm_v841", kernel_cache),
        int(adv_sm.size),
        (np.int32(adv_sm.size), adv_sm, adv3_sm, out),
    )
    if not capturing:
        ev, sptr = _record_stream_ready(cp)
        with _CACHE_LOCK:
            if len(_ADV_PAIR_CACHE) >= 4:
                _ADV_PAIR_CACHE.clear()
            _ADV_PAIR_CACHE[key] = (adv_sm, adv3_sm, out, ev, sptr)
    return out


def get_ref_coriolis(
    mesh: Any, context: Any, nlev: int, kernel_cache: Any | None
) -> Any | None:
    """Return None if u_init==v_init==0 (real forecasts), else cached static ref_coriolis[k, edge]."""
    cp = _tr_base._cupy()
    key = (int(cp.cuda.Device().id), int(context.u_init.data.ptr), int(context.v_init.data.ptr), int(nlev))
    with _CACHE_LOCK:
        hit = _REF_CORIOLIS_CACHE.get(key)
    if hit is not None and hit[0] is context.u_init:
        _wait_stream_ready(cp, hit[2], hit[3])
        return hit[1]
    capturing = _is_capturing(cp)
    if capturing:
        # Never call .item() (D2H sync fails under stream capture) and never leave a capture-only
        # buffer published in cuda_dynamics_v841._REFERENCE_WIND (which would corrupt eager fallback
        # if the capture is later invalidated/aborted before replay).
        from . import cuda_dynamics_v841 as _dyn_v841
        ref_cache = getattr(_dyn_v841, "_REFERENCE_WIND", None)
        prev_keys = set(ref_cache.keys()) if isinstance(ref_cache, dict) else None
        try:
            reference_u = _dyn_v841.reference_wind_edge_cuda_v841(
                mesh, context, n_vert_levels=nlev, kernel_cache=kernel_cache
            )
        finally:
            if isinstance(ref_cache, dict) and prev_keys is not None:
                for k in list(ref_cache.keys()):
                    if k not in prev_keys:
                        ref_cache.pop(k, None)
        nlev_r, nedges = map(int, reference_u.shape)
        val = cp.empty((nlev_r, nedges), dtype=cp.float32)
        _launch_1d(
            _get_kernel("precompute_ref_coriolis_v841", kernel_cache),
            nlev_r * nedges,
            (
                np.int32(nlev_r), np.int32(nedges), np.int32(mesh.edges_on_edge.shape[1]),
                mesh.edges_on_edge, mesh.n_edges_on_edge, mesh.weights_on_edge,
                reference_u, mesh.f_edge, val,
            ),
        )
        return val
    u0 = float(cp.max(cp.abs(context.u_init)).item())
    v0 = float(cp.max(cp.abs(context.v_init)).item())
    if u0 == 0.0 and v0 == 0.0:
        val = None
        ev, sptr = None, 0
    else:
        from .cuda_dynamics_v841 import reference_wind_edge_cuda_v841
        reference_u = reference_wind_edge_cuda_v841(
            mesh, context, n_vert_levels=nlev, kernel_cache=kernel_cache
        )
        nlev_r, nedges = map(int, reference_u.shape)
        val = cp.empty((nlev_r, nedges), dtype=cp.float32)
        _launch_1d(
            _get_kernel("precompute_ref_coriolis_v841", kernel_cache),
            nlev_r * nedges,
            (
                np.int32(nlev_r), np.int32(nedges), np.int32(mesh.edges_on_edge.shape[1]),
                mesh.edges_on_edge, mesh.n_edges_on_edge, mesh.weights_on_edge,
                reference_u, mesh.f_edge, val,
            ),
        )
        ev, sptr = _record_stream_ready(cp) if not capturing else (None, 0)
    if not capturing:
        with _CACHE_LOCK:
            if len(_REF_CORIOLIS_CACHE) >= 4:
                _REF_CORIOLIS_CACHE.clear()
            _REF_CORIOLIS_CACHE[key] = (context.u_init, val, ev, sptr)
    return val


def launch_solve_diagnostics_fast(
    horiz: Any,
    rho: Any,
    rho_u: Any,
    *,
    dt: float,
    apvm_upwinding: float,
    normal_velocity: Any,
    cached_tangential_velocity: Any | None,
    rk_step: int,
    compute_mass_divergence: bool = True,
) -> Any:
    """Fused solve_diagnostics: kills ke_edge (3.9 GB/step), fuses cell_diag+pv_cell+mass_div
    and pv_edge_base+pv_apvm, uses coalesced eov_sm + cached kite tables + lpt=nlev!"""
    from .cuda_horizontal import CudaSolveDiagnostics
    from . import cuda_edge_hoist

    cp = horiz.cp
    nlev, ncells, nedges, nvertices = horiz.nlev, horiz.ncells, horiz.nedges, horiz.nvertices
    kc = horiz.kernel_cache
    normal = horiz._edge_field("normal_velocity", normal_velocity)
    rho_c = horiz._cell_field("rho", rho)
    ru_e = horiz._edge_field("rho_u", rho_u)

    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt
    w5 = _wave5()

    # 1. rho_edge ONLY (no 108 MB ke_edge!); Wave 5 forms it inside the PV edge kernel (step 5)
    rho_edge = cp.empty((nlev, nedges), dtype=cp.float32)
    if not w5:
        _launch_1d(
            _get_kernel("rho_edge_fast_v841", kc),
            nedges * nchunks,
            (rho_c, horiz.mesh.cells_on_edge, np.int32(nlev), np.int32(ncells), np.int32(nedges), rho_edge, np.int32(lpt)),
        )

    # 2. tangential velocity (subcycle start / RK3; RK1/RK2 reuse cached!)
    if rk_step is None or rk_step == 3:
        (eoe_sm, woe_sm) = fast_stencil_layout((horiz.mesh.edges_on_edge, horiz.mesh.weights_on_edge), nedges)
        tangential = cp.empty_like(normal)
        _launch_1d(
            _get_kernel("tangential_velocity_fast_v841", kc),
            nedges * nchunks,
            (
                normal, eoe_sm, horiz.mesh.n_edges_on_edge, woe_sm,
                np.int32(nlev), np.int32(nedges), tangential, np.int32(lpt),
            ),
        )
    else:
        tangential = horiz._edge_field("cached_tangential_velocity", cached_tangential_velocity)

    # 3. vertex_diagnostics (coalesced eov_sm + ke_edge in-register + float2 kv_pv_vertex!)
    (eov_sm,) = fast_stencil_layout((horiz.mesh.edges_on_vertex,), nvertices)
    vorticity = cp.empty((nlev, nvertices), dtype=cp.float32)
    kv_pv_vertex = cp.empty((nlev, nvertices, 2), dtype=cp.float32)
    _launch_1d(
        _get_kernel("vertex_diagnostics_hoist_fast_v841", kc),
        nvertices * nchunks,
        (
            normal, eov_sm, horiz.mesh.vertices_on_edge,
            horiz.mesh.dc_edge, horiz.mesh.dv_edge,
            horiz.v841.inv_area_triangle, horiz.mesh.f_vertex,
            np.int32(nlev), np.int32(nedges), np.int32(nvertices), np.int32(horiz.vertex_degree),
            vorticity, kv_pv_vertex, np.int32(lpt),
        ),
    )

    # 4. FUSED cell_diagnostics + pv_cell + mass_flux_divergence!
    (edges_sm,) = fast_stencil_layout((horiz.mesh.edges_on_cell,), ncells)
    vx_sm, ka_sm = get_kite_cell_sm(horiz.mesh, kc)
    has_apvm = 1 if apvm_upwinding > 0.0 else 0
    dummy_f32 = _get_dummy_f32(cp)
    divergence = cp.empty((nlev, ncells), dtype=cp.float32)
    kinetic_energy = cp.empty((nlev, ncells), dtype=cp.float32)
    pv_cell = cp.empty((nlev, ncells), dtype=cp.float32) if has_apvm else dummy_f32
    mass_div = cp.empty((nlev, ncells), dtype=cp.float32) if compute_mass_divergence else dummy_f32
    _launch_1d(
        _get_kernel("cell_diag_pv_massdiv_fast_v841", kc),
        ncells * nchunks,
        (
            normal, ru_e, kv_pv_vertex,
            horiz.mesh.n_edges_on_cell, edges_sm, horiz.mesh.cells_on_edge,
            horiz.mesh.dc_edge, horiz.mesh.dv_edge, horiz.v841.inv_area_cell,
            vx_sm, ka_sm,
            np.int32(has_apvm), np.int32(1 if compute_mass_divergence else 0),
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nvertices),
            divergence, kinetic_energy, pv_cell, mass_div, np.int32(lpt),
        ),
    )

    # 5. FUSED pv_edge_base + pv_apvm!
    pv_edge = cp.empty((nlev, nedges), dtype=cp.float32)
    scale = np.float32(apvm_upwinding) * np.float32(dt)
    sptr = int(cp.cuda.get_current_stream().ptr)
    if w5:
        # Wave 5: the same pv_edge words, plus rho_edge and the packed (u, pv) pair, in one launch.
        u_pv_edge = cp.empty((nlev, nedges, 2), dtype=cp.float32)
        _launch_1d(
            _get_kernel("pv_edge_upv_rho_w5_v841", kc),
            nedges * nchunks,
            (
                normal, tangential, kv_pv_vertex, pv_cell, rho_c,
                horiz.mesh.vertices_on_edge, horiz.mesh.cells_on_edge,
                horiz.v841.inv_dc_edge, horiz.v841.inv_dv_edge,
                scale, np.int32(has_apvm),
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nvertices),
                pv_edge, u_pv_edge, rho_edge, np.int32(lpt),
            ),
        )
        _UPV_EDGE_CACHE[(id(horiz), sptr)] = (normal, pv_edge, u_pv_edge)
        del u_pv_edge
    else:
        _launch_1d(
            _get_kernel("pv_edge_apvm_fast_v841", kc),
            nedges * nchunks,
            (
                normal, tangential, kv_pv_vertex, pv_cell,
                horiz.mesh.vertices_on_edge, horiz.mesh.cells_on_edge,
                horiz.v841.inv_dc_edge, horiz.v841.inv_dv_edge,
                scale, np.int32(has_apvm),
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nvertices),
                pv_edge, np.int32(lpt),
            ),
        )
    del kv_pv_vertex, pv_cell

    diag = CudaSolveDiagnostics(
        h_edge=rho_edge,
        normal_velocity=normal,
        tangential_velocity=tangential,
        vorticity=vorticity,
        divergence=divergence,
        kinetic_energy=kinetic_energy,
        pv_edge=pv_edge,
        pv_vertex=None,
        pv_cell=None,
        grad_pv_normal=None,
        grad_pv_tangential=None,
    )
    if compute_mass_divergence and bool(getattr(horiz, "_fast_mdiv_scope_active", False)):
        _MASS_DIV_CACHE[(id(horiz), sptr)] = (rho_u, mass_div)
    else:
        _MASS_DIV_CACHE.pop((id(horiz), sptr), None)
    return diag


def launch_density_tendency_pair_fast(
    horiz: Any,
    rho_u: Any,
    rho_w: Any,
    rdzw: Any,
    *,
    physics_tendency: Any | None = None,
    separate_saved: bool = False,
) -> tuple[Any, Any]:
    """Compute tend_rho_dynamics and optional tend_rho_saved in ONE lpt-hoisted pass!"""
    cp = horiz.cp
    nlev, ncells = horiz.nlev, horiz.ncells
    kc = horiz.kernel_cache
    mass_div = horiz.mass_flux_divergence(rho_u)
    rw = horiz._interface_field("rho_w", rho_w)
    rdzw_f = horiz._field("rdzw", rdzw, (nlev,))
    has_phys = 1 if physics_tendency is not None else 0
    phys_arr = horiz._cell_field("physics_tendency", physics_tendency) if has_phys else _get_dummy_f32(cp)
    write_saved = 1 if (has_phys or separate_saved) else 0
    tend_dyn = cp.empty((nlev, ncells), dtype=cp.float32)
    tend_saved = cp.empty((nlev, ncells), dtype=cp.float32) if write_saved else tend_dyn
    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt
    _launch_1d(
        _get_kernel("density_tendency_pair_fast_v841", kc),
        ncells * nchunks,
        (
            mass_div, rw, rdzw_f, phys_arr,
            np.int32(has_phys), np.int32(write_saved),
            np.int32(nlev), np.int32(ncells),
            tend_dyn, tend_saved, np.int32(lpt),
        ),
    )
    return tend_dyn, tend_saved


def launch_pressure_gradient_fast(
    horiz: Any, pressure_p: Any, dpdz: Any, cqu: Any, zz: Any, zxu: Any
) -> Any:
    cp = horiz.cp
    nlev, ncells, nedges = horiz.nlev, horiz.ncells, horiz.nedges
    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt
    out = cp.empty((nlev, nedges), dtype=cp.float32)
    _launch_1d(
        _get_kernel("pressure_gradient_fast_v841", horiz.kernel_cache),
        nedges * nchunks,
        (
            pressure_p, dpdz, cqu, zz, zxu,
            horiz.mesh.cells_on_edge, horiz.v841.inv_dc_edge,
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            out, np.int32(lpt),
        ),
    )
    return out


def launch_dry_mixing_fast(
    horiz: Any,
    normal: Any, tangential: Any, vertical: Any, theta: Any,
    edge_rho: Any, div: Any, vort: Any,
    *,
    deformation: dict[str, Any],
    del2: Any, del4: Any,
    strain_scale: Any, ceiling: Any, h4: Any,
    cfg: Any, cam_damping_levels: int, n_cells_solve: int | None,
    initial_u_tendency: Any | None,
    retain_scratch: bool,
) -> Any:
    """Fast hoisted 2D Smagorinsky + hoisted momentum lap2/lap4 + fused theta/w lap2/lap4."""
    from .cuda_horizontal import CudaDryMixingTendencies

    cp = _tr_base._cupy()
    nlev, ncells, nedges, nvertices = horiz.nlev, horiz.ncells, horiz.nedges, horiz.nvertices
    kc = horiz.kernel_cache

    (edges_sm, c2_sm, s2_sm, cs_sm) = fast_stencil_layout(
        (horiz.mesh.edges_on_cell, deformation["coef_c2"], deformation["coef_s2"], deformation["coef_cs"]),
        ncells,
    )

    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt

    kdiff = cp.empty((nlev, ncells), dtype=cp.float32)
    _launch_1d(
        _get_kernel("smagorinsky_hoist_fast_v841", kc),
        ncells * nchunks,
        (
            normal, tangential, edges_sm, horiz.mesh.n_edges_on_cell,
            c2_sm, s2_sm, cs_sm, strain_scale, ceiling,
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            kdiff, np.int32(lpt),
        ),
    )
    if cfg.config_mpas_cam_coef > 0:
        from .cuda_upper_damping_v841 import apply_cam_floor_cuda
        apply_cam_floor_cuda(
            kdiff, length=float(horiz.mesh.nominal_min_dc) if cfg.config_len_disp == 0.0 else float(cfg.config_len_disp),
            coefficient=cfg.config_mpas_cam_coef, levels=cam_damping_levels,
            solved=n_cells_solve, cache=kc,
        )

    dummy_f32 = _get_dummy_f32(cp)
    need_h4 = bool(h4 > np.float32(0.0))
    need_delsq_u = need_h4 or retain_scratch
    delsq_u = cp.empty_like(normal) if need_delsq_u else None
    seeded = 1 if initial_u_tendency is not None else 0
    seed_u = horiz._edge_field("initial_u_tendency", initial_u_tendency) if seeded else dummy_f32
    tend_u = cp.empty_like(normal)
    _launch_1d(
        _get_kernel("momentum_filter_seed_fast_v841", kc),
        nedges * nchunks,
        (
            edge_rho, div, vort, kdiff, del2,
            horiz.mesh.cells_on_edge, horiz.mesh.vertices_on_edge,
            horiz.mesh.dc_edge, horiz.mesh.dv_edge,
            np.int32(seeded), np.int32(1 if need_delsq_u else 0), seed_u,
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nvertices),
            delsq_u if need_delsq_u else dummy_f32, tend_u, np.int32(lpt),
        ),
    )

    delsq_div = delsq_vort = None
    if need_h4:
        (eov_sm,) = fast_stencil_layout((horiz.mesh.edges_on_vertex,), nvertices)
        delsq_div = cp.empty((nlev, ncells), dtype=cp.float32)
        delsq_vort = cp.empty((nlev, nvertices), dtype=cp.float32)
        _launch_1d(
            _get_kernel("laplacian_divergence_hoist_fast_v841", kc),
            ncells * nchunks,
            (
                delsq_u, edges_sm, horiz.mesh.n_edges_on_cell,
                horiz.mesh.cells_on_edge, horiz.mesh.dv_edge, horiz.mesh.area_cell,
                np.int32(nlev), np.int32(ncells), np.int32(nedges),
                delsq_div, np.int32(lpt),
            ),
        )
        _launch_1d(
            _get_kernel("laplacian_vorticity_hoist_fast_v841", kc),
            nvertices * nchunks,
            (
                delsq_u, eov_sm, horiz.mesh.vertices_on_edge,
                horiz.mesh.dc_edge, horiz.mesh.area_triangle,
                np.int32(nlev), np.int32(nedges), np.int32(nvertices),
                np.int32(horiz.vertex_degree),
                delsq_vort, np.int32(lpt),
            ),
        )
        _launch_1d(
            _get_kernel("momentum_filter_lap4_fast_v841", kc),
            nedges * nchunks,
            (
                edge_rho, delsq_div, delsq_vort, del4,
                horiz.mesh.cells_on_edge, horiz.mesh.vertices_on_edge,
                horiz.mesh.dc_edge, horiz.mesh.dv_edge,
                h4, np.float32(cfg.config_del4u_div_factor),
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nvertices),
                tend_u, np.int32(lpt),
            ),
        )
    elif retain_scratch:
        delsq_div = cp.zeros((nlev, ncells), dtype=cp.float32)
        delsq_vort = cp.zeros((nlev, nvertices), dtype=cp.float32)
    if not retain_scratch:
        delsq_u = delsq_div = delsq_vort = None

    tend_theta = cp.empty_like(theta)
    tend_w = cp.empty((nlev + 1, ncells), dtype=cp.float32)
    if need_h4 and not retain_scratch:
        delsq_mode = 2
        delsq_theta = delsq_w = None
        delsq_tw = cp.empty((nlev, ncells, 2), dtype=cp.float32)
    elif retain_scratch:
        delsq_mode = 1
        delsq_theta = cp.empty_like(theta)
        delsq_w = cp.empty((nlev, ncells), dtype=cp.float32)
        delsq_tw = None
    else:
        delsq_mode = 0
        delsq_theta = delsq_w = delsq_tw = None

    _launch_1d(
        _get_kernel("theta_w_filter_lap2_hoist_fast_v841", kc),
        ncells * nchunks,
        (
            theta, vertical, edge_rho, kdiff, del2,
            edges_sm, horiz.mesh.n_edges_on_cell,
            horiz.mesh.cells_on_edge, horiz.mesh.dc_edge, horiz.mesh.dv_edge, horiz.mesh.area_cell,
            np.int32(delsq_mode),
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            delsq_theta if delsq_theta is not None else dummy_f32,
            tend_theta,
            delsq_w if delsq_w is not None else dummy_f32,
            delsq_tw if delsq_tw is not None else dummy_f32,
            tend_w, np.int32(lpt),
        ),
    )
    if need_h4:
        if delsq_mode == 2:
            _launch_1d(
                _get_kernel("theta_w_filter_lap4_packed_hoist_fast_v841", kc),
                ncells * nchunks,
                (
                    delsq_tw, del4,
                    edges_sm, horiz.mesh.n_edges_on_cell,
                    horiz.mesh.cells_on_edge, horiz.mesh.dc_edge, horiz.mesh.dv_edge, horiz.mesh.area_cell,
                    h4, np.int32(nlev), np.int32(ncells),
                    tend_theta, tend_w, np.int32(lpt),
                ),
            )
            del delsq_tw
        else:
            _launch_1d(
                _get_kernel("theta_w_filter_lap4_hoist_fast_v841", kc),
                ncells * nchunks,
                (
                    delsq_theta, delsq_w, del4,
                    edges_sm, horiz.mesh.n_edges_on_cell,
                    horiz.mesh.cells_on_edge, horiz.mesh.dc_edge, horiz.mesh.dv_edge, horiz.mesh.area_cell,
                    h4, np.int32(nlev), np.int32(ncells),
                    tend_theta, tend_w, np.int32(lpt),
                ),
            )
    if not retain_scratch:
        delsq_theta = delsq_w = None

    return CudaDryMixingTendencies(
        kdiff=kdiff,
        h_mom_eddy_visc4=h4,
        h_theta_eddy_visc4=h4,
        tend_u_euler=tend_u,
        tend_w_euler=tend_w,
        tend_theta_euler=tend_theta,
        delsq_u=delsq_u,
        delsq_divergence=delsq_div,
        delsq_vorticity=delsq_vort,
        delsq_w=delsq_w,
        delsq_theta=delsq_theta,
    )


def launch_vertical_u_and_momentum_fast(
    driver: Any,
    u: Any, rw: Any, rho_edge: Any, pv_edge: Any, kinetic: Any, mass_div: Any,
    *,
    saved_euler_ru: Any | None = None,
    phys_ru: Any | None = None,
) -> Any:
    """Fused vertical_u + fast vector_momentum (lpt=nlev, static ref_coriolis, fused euler/phys add)."""
    cp = driver.cp
    mesh = driver.atmosphere.mesh
    nlev, ncells, nedges = driver.nlev, driver.ncells, driver.nedges
    kc = driver.cache

    lpt = _edge_hoist_lpt(nlev, nedges)
    nchunks = (nlev + lpt - 1) // lpt
    (eoe_sm, woe_sm) = fast_stencil_layout((mesh.edges_on_edge, mesh.weights_on_edge), nedges)
    ref_cor = get_ref_coriolis(mesh, driver.v841_context, nlev, kc)
    dummy_f32 = _get_dummy_f32(cp)
    if saved_euler_ru is not None and phys_ru is not None:
        add_mode = 2
        e_arg, p_arg = saved_euler_ru, phys_ru
    elif saved_euler_ru is not None:
        add_mode = 1
        e_arg, p_arg = saved_euler_ru, dummy_f32
    else:
        add_mode = 0
        e_arg, p_arg = dummy_f32, dummy_f32

    momentum_name = "vector_momentum_fast_v841"
    pv_arg = pv_edge
    if _wave5():
        # Wave 5: the packed (u, pv) pair the diagnostics wrote, used only on one rank (no halo exchange can have
        # rewritten u's halo edges since the diagnostics) and only when this call's u and pv_edge are the very arrays
        # it was formed from; otherwise it is packed here from them, as they are now.
        # WOOF_HEX_FAST_WAVE5_UPV_REUSE=0 always packs here (the identity check of the reuse).
        hit = _UPV_EDGE_CACHE.pop((id(driver.horizontal), int(cp.cuda.get_current_stream().ptr)), None)
        import os as _os
        reuse = (getattr(driver, "halo_exchanger_v841", None) is None
                 and _os.environ.get("WOOF_HEX_FAST_WAVE5_UPV_REUSE", "1").strip() != "0")
        if reuse and hit is not None and hit[0] is u and hit[1] is pv_edge:
            pv_arg = hit[2]
            W5_UPV_STATS["hit"] += 1
        else:
            W5_UPV_STATS["packed"] += 1
            pv_arg = cp.empty((nlev, nedges, 2), dtype=cp.float32)
            _launch_1d(_get_kernel("pack_theta_w_v841", kc), nlev * nedges,
                       (np.int32(nlev * nedges), u, pv_edge, pv_arg))
        del hit
        momentum_name = "vector_momentum_upv_w5_v841"
    out = cp.empty((nlev, nedges), dtype=cp.float32)
    _launch_1d(
        _get_kernel(momentum_name, kc),
        nedges * nchunks,
        (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            u, rw,
            driver.atmosphere.vertical.fzm, driver.atmosphere.vertical.fzp,
            driver.atmosphere.vertical.rdzw,
            rho_edge, pv_arg, kinetic, mass_div,
            mesh.cells_on_edge, eoe_sm, mesh.n_edges_on_edge, woe_sm,
            driver.v841_context.inv_dc_edge,
            np.int32(0 if ref_cor is None else 1),
            dummy_f32 if ref_cor is None else ref_cor,
            np.int32(add_mode), e_arg, p_arg,
            out, np.int32(lpt),
        ),
    )
    return out


def launch_theta_w_and_omega_fast(
    driver: Any,
    current_state: Any, current_diag: Any, saved_state: Any, saved_diag: Any,
    *,
    stage: int,
    tend_ru: Any,
    saved_euler_theta: Any | None,
    phys_theta: Any | None,
    saved_euler_rw: Any,
    fuse_theta_add: bool,
    diabatic_theta: Any | None = None,
) -> tuple[Any, Any]:
    """Packed float2 (theta,w) + float2 adv_pair + lpt=nlev theta/w edge flux, finish & omega!"""
    cp = driver.cp
    mesh = driver.atmosphere.mesh
    nlev, ncells, nedges = driver.nlev, driver.ncells, driver.nedges
    kc = driver.cache
    coeff = driver.coefficients
    c3 = np.float32(driver.config.config_coef_3rd_order)

    (adv_sm, adv3_sm, adv_cells_sm) = fast_stencil_layout(
        (coeff.adv_coefs, coeff.adv_coefs_3rd, coeff.adv_cells_for_edge), nedges
    )
    adv_pair_sm = get_adv_pair_sm(adv_sm, adv3_sm, kc)
    (edges_sm, signs_sm) = fast_stencil_layout(
        (mesh.edges_on_cell, mesh.edge_sign_on_cell), ncells
    )
    zb_pair_sm, max_used = get_zb_pair_sm(
        driver.atmosphere.terrain.zb_cell, driver.atmosphere.terrain.zb3_cell,
        mesh.n_edges_on_cell, kc,
    )

    tw_pack = cp.empty((nlev, ncells, 2), dtype=cp.float32)
    _launch_1d(
        _get_kernel("pack_theta_w_v841", kc),
        nlev * ncells,
        (np.int32(nlev * ncells), current_diag.theta_m, current_diag.vertical_velocity, tw_pack),
    )

    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt
    th_eflux = cp.empty((nlev, nedges), dtype=cp.float32)
    w_eflux = cp.empty((nlev + 1, nedges), dtype=cp.float32)
    _launch_1d(
        _get_kernel("theta_w_edge_flux_fast_v841", kc),
        nedges * nchunks,
        (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), c3,
            tw_pack, current_state.rho_u,
            driver.atmosphere.vertical.fzm, driver.atmosphere.vertical.fzp,
            adv_pair_sm, coeff.n_adv_cells_for_edge, adv_cells_sm,
            th_eflux, w_eflux, np.int32(lpt),
        ),
    )
    del tw_pack

    dummy_f32 = _get_dummy_f32(cp)
    if fuse_theta_add:
        if saved_euler_theta is not None and phys_theta is not None:
            th_add_mode, th_e, th_p = 2, saved_euler_theta, phys_theta
        elif saved_euler_theta is not None:
            th_add_mode, th_e, th_p = 1, saved_euler_theta, dummy_f32
        elif phys_theta is not None:
            th_add_mode, th_e, th_p = 3, dummy_f32, phys_theta
        else:
            th_add_mode, th_e, th_p = 0, dummy_f32, dummy_f32
    else:
        th_add_mode, th_e, th_p = 0, dummy_f32, dummy_f32

    tend_rt = cp.empty((nlev, ncells), dtype=cp.float32)
    _launch_1d(
        _get_kernel("theta_finish_vflux_fast_v841", kc),
        ncells * nchunks,
        (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            np.int32(1 if stage > 1 else 0), c3,
            mesh.n_edges_on_cell, edges_sm, signs_sm, driver.v841_context.inv_area_cell,
            driver.atmosphere.vertical.rdzw, driver.atmosphere.vertical.fzm, driver.atmosphere.vertical.fzp,
            th_eflux, current_diag.theta_m, saved_diag.theta_m,
            current_state.rho_w, saved_state.rho_w,
            current_state.rho_u, saved_state.rho_u,
            mesh.dv_edge, mesh.cells_on_edge,
            np.int32(th_add_mode), th_e, th_p,
            np.int32(1 if (fuse_theta_add and diabatic_theta is not None) else 0),
            current_state.rho if (fuse_theta_add and diabatic_theta is not None) else dummy_f32,
            diabatic_theta if (fuse_theta_add and diabatic_theta is not None) else dummy_f32,
            tend_rt, np.int32(lpt),
        ),
    )
    del th_eflux

    nchunks_w = (nlev + 1 + lpt - 1) // lpt
    tend_omega = cp.empty((nlev + 1, ncells), dtype=cp.float32)
    _launch_1d(
        _get_kernel("w_tend_and_omega_fast_v841", kc),
        ncells * nchunks_w,
        (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_used),
            mesh.n_edges_on_cell, edges_sm, signs_sm, driver.v841_context.inv_area_cell,
            driver.atmosphere.vertical.rdzu, driver.atmosphere.vertical.fzm, driver.atmosphere.vertical.fzp,
            driver.atmosphere.vertical.zz, w_eflux,
            current_diag.vertical_velocity, current_state.rho_w,
            saved_euler_rw, tend_ru, zb_pair_sm,
            tend_omega, np.int32(lpt),
        ),
    )
    del w_eflux
    return tend_rt, tend_omega


def recover_candidate_fast(
    driver: Any,
    saved_state: Any, saved_diag: Any, acoustic: Any,
    stage: int, acoustic_steps: int, scalars: Any,
    validation_flag: Any,
    *,
    diabatic_theta: Any | None = None,
    large_timestep: float = 0.0,
    consume_acoustic: bool = False,
    pending_final_damp: tuple[Any, ...] | None = None,
    write_ru_p_back: bool = False,
    owned_cells: int | None = None,
    owned_edges: int | None = None,
    check_valid: bool = True,
    copy_unchanged_diag: bool = False,
    listed: Any | None = None,
    rest: list[Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Pure-FP32 (0 .f64 ops!) fused recovery + deferred final damp + owned-only validation.

    With ``listed`` (woof.hex.cuda_listed_columns_v841) the edge winds and w are formed only where the neighbours wait
    for them, and the call that forms the others is appended to ``rest``: the caller runs it inside its exchange."""
    cp = driver.cp
    mesh = driver.atmosphere.mesh
    nlev, ncells, nedges = driver.nlev, driver.ncells, driver.nedges
    if nlev < 3:
        raise ValueError(f"recover_candidate_fast requires nlev >= 3, got {nlev}")
    kc = driver.cache
    own_c = ncells if owned_cells is None else int(owned_cells)
    own_e = nedges if owned_edges is None else int(owned_edges)
    chk = 1 if check_valid else 0

    regional = getattr(driver, "regional_v841", None)
    if regional is not None:
        own_c = min(own_c, int(regional.n_cells_solve))
        own_e = min(own_e, int(regional.n_edges_solve))
        consume_acoustic = False
    rho = acoustic.rho_pp if consume_acoustic else cp.empty_like(saved_state.rho)
    # Do NOT overwrite acoustic.rtheta_pp in-place when pending_final_damp still needs it!
    rtheta = (
        acoustic.rtheta_pp
        if (consume_acoustic and pending_final_damp is None)
        else cp.empty_like(saved_state.rho_theta)
    )
    if consume_acoustic and pending_final_damp is None:
        acoustic.rtheta_pp_old = None
    rho_p = cp.empty_like(saved_state.rho)
    rtheta_p = cp.empty_like(saved_state.rho_theta)
    theta = cp.empty_like(saved_state.rho)
    if stage == 3:
        exner = cp.empty_like(saved_diag.exner)
        pressure_p = cp.empty_like(saved_diag.pressure_perturbation)
    elif copy_unchanged_diag:
        # Multi-card Round B scatters into candidate exner and pressure_perturbation;
        # never alias bound start-level storage (start_levels_read_only = True).
        exner = cp.array(saved_diag.exner, copy=True)
        pressure_p = cp.array(saved_diag.pressure_perturbation, copy=True)
    else:
        exner = saved_diag.exner
        pressure_p = saved_diag.pressure_perturbation

    _launch_1d(
        _get_kernel("recover_cells_fast_v841", kc),
        nlev * ncells,
        (
            np.int32(nlev), np.int32(ncells), np.int32(stage),
            np.int32(own_c), np.int32(chk),
            np.float32(287.0), np.float32(1004.5), np.float32(100_000.0),
            saved_diag.density_perturbation, saved_diag.rho_theta_perturbation,
            acoustic.rho_pp, acoustic.rtheta_pp,
            np.int32(diabatic_theta is not None), np.float32(large_timestep),
            saved_diag.density_perturbation if diabatic_theta is None else diabatic_theta,
            driver.atmosphere.reference.rho_base, driver.atmosphere.reference.rho_theta_base,
            driver.atmosphere.reference.exner_base, driver.atmosphere.vertical.zz,
            rho, rtheta, rho_p, rtheta_p, theta, exner, pressure_p,
            validation_flag,
        ),
    )
    if regional is not None:
        regional.bind_state_rho(rho)

    dummy_f32 = _get_dummy_f32(cp)
    write_flux = 1 if stage == 3 else 0
    inv_ac = np.float32(1.0) / np.float32(acoustic_steps)
    ru = cp.empty_like(saved_state.rho_u)
    flux_u = (acoustic.ru_avg if consume_acoustic else cp.empty_like(saved_state.rho_u)) if write_flux else dummy_f32
    u = cp.empty_like(saved_state.rho_u)
    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt
    if pending_final_damp is not None:
        dc_f, d_old_zero, inv_tm, rt_cur, rt_prev = pending_final_damp
        has_fd = 1
    else:
        dc_f, d_old_zero, inv_tm, rt_cur, rt_prev = np.float32(0.0), 0, dummy_f32, dummy_f32, dummy_f32
        has_fd = 0

    edge_arguments = (
        np.int32(nlev), np.int32(ncells), np.int32(nedges),
        np.int32(own_e), np.int32(chk),
        np.float32(inv_ac), np.int32(write_flux),
        np.int32(has_fd), np.int32(d_old_zero), np.int32(1 if write_ru_p_back else 0),
        np.float32(dc_f),
        mesh.cells_on_edge, rho, saved_state.rho_u, acoustic.ru_p, acoustic.ru_avg,
        inv_tm, rt_cur, rt_prev,
        ru, flux_u, u, validation_flag, np.int32(lpt),
    )
    if listed is None:
        _launch_1d(_get_kernel("recover_edges_and_u_fast_v841", kc), nedges * nchunks, edge_arguments)
    else:
        from . import cuda_listed_columns_v841 as columns
        edge_kernel = columns.kernel(columns.EDGES, kc)
        columns.launch(edge_kernel, nchunks, listed.edges_first, edge_arguments)
    if regional is not None:
        regional_u_overwrite = regional.overwrite_speczone_rho_u(ru, stage)
        regional.overwrite_speczone_u(u, regional_u_overwrite)

    (edges_sm, signs_sm) = fast_stencil_layout((mesh.edges_on_cell, mesh.edge_sign_on_cell), ncells)
    zb_pair_sm, max_used = get_zb_pair_sm(
        driver.atmosphere.terrain.zb_cell, driver.atmosphere.terrain.zb3_cell,
        mesh.n_edges_on_cell, kc,
    )
    rw = cp.empty_like(saved_state.rho_w)
    flux_w = (acoustic.ww_avg if consume_acoustic else cp.empty_like(saved_state.rho_w)) if write_flux else dummy_f32
    w = cp.empty_like(saved_state.rho_w)
    vert = driver.atmosphere.vertical
    cf1, cf2, cf3 = float(vert.cf1), float(vert.cf2), float(vert.cf3)
    nchunks_w = (nlev + 1 + lpt - 1) // lpt
    cell_arguments = (
        np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_used),
        np.int32(own_c), np.int32(chk),
        np.float32(inv_ac), np.int32(write_flux),
        np.float32(cf1), np.float32(cf2), np.float32(cf3),
        mesh.n_edges_on_cell, edges_sm, signs_sm,
        rho, ru, saved_state.rho_w, acoustic.rw_p, acoustic.ww_avg,
        driver.atmosphere.vertical.zz, driver.atmosphere.vertical.fzm, driver.atmosphere.vertical.fzp,
        zb_pair_sm, rw, flux_w, w, validation_flag, np.int32(lpt),
    )
    if listed is None:
        _launch_1d(_get_kernel("recover_interfaces_and_w_fast_v841", kc), ncells * nchunks_w, cell_arguments)
    else:
        cell_kernel = columns.kernel(columns.INTERFACES, kc)
        columns.launch(cell_kernel, nchunks_w, listed.cells_first, cell_arguments)

        def form_the_rest() -> None:
            # The specified zone is in the first lists, so its overwrites below and above are done once.
            columns.launch(edge_kernel, nchunks, listed.edges_rest, edge_arguments)
            columns.launch(cell_kernel, nchunks_w, listed.cells_rest, cell_arguments)

        rest.append(form_the_rest)
    if regional is not None:
        regional.zero_speczone_w(w)

    state = driver._device_state(rho, rtheta, ru, rw, scalars)
    diagnostics = driver._device_saved(theta, exner, rho_p, rtheta_p, pressure_p, u, w)
    return state, diagnostics, flux_u, flux_w


def warm_fast_dycore_caches(driver: Any) -> None:
    """Pre-populate all immutable mesh/terrain/damping caches before CUDA Graph recording."""
    if getattr(driver, "v841_context", None) is None:
        return
    mesh = driver.atmosphere.mesh
    kc = driver.cache
    ncells, nedges, nvertices = driver.ncells, driver.nedges, int(mesh.n_vertices)
    fast_stencil_layout((mesh.edges_on_vertex,), nvertices)
    fast_stencil_layout((mesh.edges_on_cell, mesh.edge_sign_on_cell, mesh.cells_on_cell), ncells)
    fast_stencil_layout((mesh.edges_on_edge, mesh.weights_on_edge), nedges)
    coeff = driver.coefficients
    (adv_sm, adv3_sm, _) = fast_stencil_layout(
        (coeff.adv_coefs, coeff.adv_coefs_3rd, coeff.adv_cells_for_edge), nedges
    )
    get_adv_pair_sm(adv_sm, adv3_sm, kc)
    get_kite_cell_sm(mesh, kc)
    get_zb_pair_sm(
        driver.atmosphere.terrain.zb_cell, driver.atmosphere.terrain.zb3_cell,
        mesh.n_edges_on_cell, kc,
    )
    get_ref_coriolis(mesh, driver.v841_context, driver.nlev, kc)
    deform = getattr(driver.horizontal, "_deformation_v841", None)
    if deform is not None:
        fast_stencil_layout(
            (mesh.edges_on_cell, deform["coef_c2"], deform["coef_s2"], deform["coef_cs"]),
            ncells,
        )
    if getattr(mesh, "lat_cell", None) is not None and getattr(mesh, "lon_cell", None) is not None:
        get_wind_trig(mesh.lat_cell, mesh.lon_cell, mesh=mesh, ncells=ncells)
    if getattr(driver, "horizontal", None) is not None:
        from .cuda_horizontal_fast_v841 import warm_del2_del4_cache
        warm_del2_del4_cache(driver.horizontal)
    from .cuda_acoustic_fast_v841 import _get_verified_edge_partition, warm_k_dss_min
    warm_k_dss_min(driver.atmosphere.vertical.dss, driver.nlev)
    hx = getattr(driver, "halo_exchanger_v841", None)
    if hx is not None:
        try:
            hx._fast_edge_part_warmed = True
        except Exception:
            pass
        _get_verified_edge_partition(hx, mesh, nedges)
    driver.cp.cuda.runtime.deviceSynchronize()



WIND_FP32_MODULE_KEY = "hexcore.cuda_dycore_fast_v841.wind_fp32.v1"

_FAST_WIND_FP32_SOURCE = CUDA_FTZ_HELPERS + r"""
extern "C" __global__ void reconstruct_winds_fast_fp32_v841_f32(
    const int nlev, const int ncells, const int nedges, const int maxedges,
    const float * __restrict__ normal_velocity,
    const int * __restrict__ edges_on_cell,
    const int * __restrict__ n_edges_on_cell,
    const float * __restrict__ coeffs_reconstruct,
    const float * __restrict__ lat_cell,
    const float * __restrict__ lon_cell,
    float * __restrict__ u_p,
    float * __restrict__ v_p,
    int * __restrict__ invalid,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_edges_on_cell[cell];
    const float clat = __cosf(lat_cell[cell]);
    const float slat = __sinf(lat_cell[cell]);
    const float clon = __cosf(lon_cell[cell]);
    const float slon = __sinf(lon_cell[cell]);
    const int base = cell * maxedges;
    int ed[10];
    float cx[10], cy[10], cz[10];
    const bool hoisted = (count <= 10);
    if (hoisted) {
        for (int s = 0; s < count; ++s) {
            ed[s] = edges_on_cell[base + s];
            const int ci = (base + s) * 3;
            cx[s] = coeffs_reconstruct[ci];
            cy[s] = coeffs_reconstruct[ci + 1];
            cz[s] = coeffs_reconstruct[ci + 2];
        }
    }
    int bad = 0;
    for (int k = k0; k < k1; ++k) {
        float rx = 0.0f, ry = 0.0f, rz = 0.0f;
        if (hoisted) {
            for (int s = 0; s < count; ++s) {
                const float val = normal_velocity[k * nedges + ed[s]];
                if (!isfinite(val)) bad = 1;
                rx = mpas_add(rx, mpas_mul(cx[s], val));
                ry = mpas_add(ry, mpas_mul(cy[s], val));
                rz = mpas_add(rz, mpas_mul(cz[s], val));
            }
        } else {
            for (int s = 0; s < count; ++s) {
                const int e = edges_on_cell[base + s];
                const int ci = (base + s) * 3;
                const float val = normal_velocity[k * nedges + e];
                if (!isfinite(val)) bad = 1;
                rx = mpas_add(rx, mpas_mul(coeffs_reconstruct[ci], val));
                ry = mpas_add(ry, mpas_mul(coeffs_reconstruct[ci + 1], val));
                rz = mpas_add(rz, mpas_mul(coeffs_reconstruct[ci + 2], val));
            }
        }
        const int i = k * ncells + cell;
        u_p[i] = mpas_add(mpas_mul(mpas_sub(0.0f, rx), slon), mpas_mul(ry, clon));
        const float horiz = mpas_add(mpas_mul(rx, clon), mpas_mul(ry, slon));
        v_p[i] = mpas_add(mpas_mul(mpas_sub(0.0f, horiz), slat), mpas_mul(rz, clat));
    }
    if (bad) atomicExch(invalid, 1);
}
"""


def _get_wind_fp32_kernel(kernel_cache: Any) -> Any:
    key = (id(kernel_cache), WIND_FP32_MODULE_KEY, "reconstruct_winds_fast_fp32_v841_f32")
    k = _KERNELS.get(key)
    if k is None:
        k = kernel_cache.raw_kernel(
            "reconstruct_winds_fast_fp32_v841_f32",
            _FAST_WIND_FP32_SOURCE,
            module_key=WIND_FP32_MODULE_KEY,
        )
        _KERNELS[key] = k
    return k


def launch_reconstruct_winds_fast(
    kernel_cache: Any,
    nlev: int, ncells: int, nedges: int, maxedges: int,
    normal_velocity: Any,
    edges_on_cell: Any, n_edges_on_cell: Any, coeffs_reconstruct: Any,
    lat_cell: Any, lon_cell: Any,
    u_p: Any, v_p: Any, invalid: Any,
    *,
    mesh: Any | None = None,
) -> None:
    from .turbo_controls import fwd_speed_enabled as _fwd_wind_fp32
    lpt = (nlev if nlev <= 64 else 32) if _fwd_wind_fp32() else (16 if nlev >= 16 else nlev)
    kern = _get_kernel("reconstruct_winds_fast_v841_f32", kernel_cache)
    nchunks = (nlev + lpt - 1) // lpt
    wind_trig = get_wind_trig(lat_cell, lon_cell, mesh=mesh, ncells=ncells)
    _launch_1d(
        kern,
        ncells * nchunks,
        (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(maxedges),
            normal_velocity, edges_on_cell, n_edges_on_cell, coeffs_reconstruct,
            wind_trig, u_p, v_p, invalid, np.int32(lpt),
        ),
    )


def launch_add_diabatic_and_pair_fast(
    driver: Any, rho: Any, diabatic_theta: Any,
    saved_euler_theta: Any | None, phys_theta: Any | None, tend_rt: Any,
) -> None:
    cp = driver.cp
    shape = tuple(tend_rt.shape)
    for nm, arr in (
        ("rho", rho),
        ("diabatic_theta", diabatic_theta),
        ("saved_euler_theta", saved_euler_theta),
        ("phys_theta", phys_theta),
    ):
        if arr is not None and tuple(arr.shape) != shape:
            raise ValueError(f"launch_add_diabatic_and_pair_fast: {nm} shape {tuple(arr.shape)} != tend_rt {shape}")
    fast_ok = (
        tend_rt.dtype == cp.float32 and tend_rt.flags.c_contiguous
        and rho.dtype == cp.float32 and rho.flags.c_contiguous
        and diabatic_theta.dtype == cp.float32 and diabatic_theta.flags.c_contiguous
        and (saved_euler_theta is None or (saved_euler_theta.dtype == cp.float32 and saved_euler_theta.flags.c_contiguous))
        and (phys_theta is None or (phys_theta.dtype == cp.float32 and phys_theta.flags.c_contiguous))
    )
    if not fast_ok:
        tend_rt[...] = tend_rt + rho * diabatic_theta
        if saved_euler_theta is not None:
            tend_rt[...] = tend_rt + saved_euler_theta
        if phys_theta is not None:
            tend_rt[...] = tend_rt + phys_theta
        return
    dummy = cp.empty((1,), dtype=cp.float32)
    if saved_euler_theta is not None and phys_theta is not None:
        mode, se, pt = 2, saved_euler_theta, phys_theta
    elif saved_euler_theta is not None:
        mode, se, pt = 1, saved_euler_theta, dummy
    elif phys_theta is not None:
        mode, se, pt = 3, dummy, phys_theta
    else:
        mode, se, pt = 0, dummy, dummy
    total = int(tend_rt.size)
    _launch_1d(
        _get_kernel("add_diabatic_and_pair_f32", driver.cache),
        total,
        (np.int32(total), np.int32(mode), rho, diabatic_theta, se, pt, tend_rt),
    )


def launch_vorticity_only_fast(
    horizontal: Any,
    normal_velocity: Any,
) -> Any:
    """Fast hoisted vertex vorticity without ke_edge / ke_vertex / pv_vertex."""
    cp = horizontal.cp
    nlev = int(horizontal.nlev)
    nedges = int(horizontal.nedges)
    nvertices = int(horizontal.nvertices)
    (eov_sm,) = fast_stencil_layout((horizontal.mesh.edges_on_vertex,), nvertices)
    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt
    vorticity = cp.empty((nlev, nvertices), dtype=cp.float32)
    _launch_1d(
        _get_kernel("vorticity_only_fast_v841", horizontal.kernel_cache),
        nvertices * nchunks,
        (
            normal_velocity,
            eov_sm,
            horizontal.mesh.vertices_on_edge,
            horizontal.mesh.dc_edge,
            horizontal.v841.inv_area_triangle,
            np.int32(nlev),
            np.int32(nedges),
            np.int32(nvertices),
            np.int32(horizontal.vertex_degree),
            vorticity,
            np.int32(lpt),
        ),
    )
    return vorticity


def pack_modules() -> list[tuple[str, str]]:
    """(module key, source) of every module a fast run asks the kernel cache for: woof.hex.cuda_backend.aot_build puts
    them in the prebuilt packs. The Wave-5 source is left out: it runs only when WOOF_HEX_FAST_WAVE5=1 names it."""
    return [(DYCORE_MODULE_KEY, _FAST_DYCORE_SOURCE), (WIND_FP32_MODULE_KEY, _FAST_WIND_FP32_SOURCE)]
