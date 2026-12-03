"""Opt-in fast MPAS-A v8.4.1 dycore kernels: hoisted horizontal mixing, fused slow
tendencies, coalesced terrain metrics, and pure-FP32 fused recovery+validation.

Activated ONLY under ``WOOF_HEX_FAST_DYCORE=1`` (default OFF).

"""

from __future__ import annotations

AOT_FIRST_USE_ONLY = "opt-in WOOF_FWD_SPEED=1 fast dycore kernels compiled on first use for width-specialized launches"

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

/* Hoisted momentum_filter_seed + momentum_filter_lap4 (lpt chunked!) */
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
    const int c0 = cells_on_edge[2 * edge], c1 = cells_on_edge[2 * edge + 1];
    const int v0 = vertices_on_edge[2 * edge], v1 = vertices_on_edge[2 * edge + 1];
    const float inv_dc = mpas_div(1.0f, dc_edge[edge]);
    const float inv_dv = mpas_min(mpas_div(1.0f, dv_edge[edge]), mpas_mul(4.0f, inv_dc));
    const float d2 = del2[edge];
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells), ic1 = C2(k, c1, ncells);
        const float lap = mpas_sub(
            mpas_mul(mpas_sub(divergence[ic1], divergence[ic0]), inv_dc),
            mpas_mul(mpas_sub(vorticity[V2(k, v1, nvertices)], vorticity[V2(k, v0, nvertices)]), inv_dv));
        const float kedge = mpas_mul(0.5f, mpas_add(kdiff[ic0], kdiff[ic1]));
        delsq_u[ei] = lap;
        const float diff = mpas_mul(mpas_mul(mpas_mul(rho_edge[ei], kedge), lap), d2);
        tendency[ei] = seeded ? mpas_add(tendency[ei], diff) : diff;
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
    const int * __restrict__ edges_on_vertex,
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
    const float inv_at = mpas_div(1.0f, area_triangle[vertex]);
    int ed[3];
    float fac[3];
    const bool deg3 = (vertex_degree == 3);
    if (deg3) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int e = edges_on_vertex[vertex * 3 + s];
            ed[s] = e;
            fac[s] = (e >= 0) ? mpas_mul(mpas_mul(inv_at, dc_edge[e]), vertex_sign_f(vertex, e, vertices_on_edge)) : 0.0f;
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
                const int e = edges_on_vertex[vertex * vertex_degree + s];
                if (e < 0) continue;
                const float f = mpas_mul(mpas_mul(inv_at, dc_edge[e]), vertex_sign_f(vertex, e, vertices_on_edge));
                val = mpas_add(val, mpas_mul(f, delsq_u[E2(k, e, nedges)]));
            }
        }
        delsq_vorticity[V2(k, vertex, nvertices)] = val;
    }
}

/* FUSED theta_filter_lap2 + w_filter_lap2 with hoisted topology & ZERO divisions inside k loop! */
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
    const int nlev, const int ncells, const int nedges,
    float * __restrict__ delsq_theta,
    float * __restrict__ tend_theta,
    float * __restrict__ delsq_w,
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
    const float inv_area = mpas_div(1.0f, area_cell[cell]);

    int ed[HEX_HOIST_CELL], c0a[HEX_HOIST_CELL], c1a[HEX_HOIST_CELL];
    float f_th[HEX_HOIST_CELL], f_w[HEX_HOIST_CELL], d2[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? edges_sm[slot * ncells + cell] : 0;
        ed[slot] = e;
        c0a[slot] = live ? cells_on_edge[2 * e] : 0;
        c1a[slot] = live ? cells_on_edge[2 * e + 1] : 0;
        if (live) {
            const float sgn = cell_sign_f(cell, e, cells_on_edge);
            const float inv_dc = mpas_div(1.0f, dc_edge[e]);
            f_th[slot] = mpas_mul(mpas_mul(mpas_mul(inv_area, sgn), dv_edge[e]), inv_dc);
            f_w[slot]  = mpas_mul(mpas_mul(mpas_mul(mpas_mul(0.5f, inv_area), sgn), dv_edge[e]), inv_dc);
            d2[slot]   = del2[e];
        } else {
            f_th[slot] = 0.0f; f_w[slot] = 0.0f; d2[slot] = 0.0f;
        }
    }

    if (k1 == nlev) {
        tend_w[C2(nlev, cell, ncells)] = 0.0f;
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
        delsq_theta[ci] = lap_th;
        tend_theta[ci] = t_th;
        delsq_w[ci] = (k == 0) ? 0.0f : lap_w;
        tend_w[ci] = (k == 0) ? 0.0f : t_w;
    }
    if (k1 == nlev) {
        tend_w[C2(nlev, cell, ncells)] = 0.0f;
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
        if (add_mode == 1) val = mpas_add(val, saved_euler_theta[ci]);
        else if (add_mode == 2) val = mpas_add(mpas_add(val, saved_euler_theta[ci]), phys_theta[ci]);
        else if (add_mode == 3) val = mpas_add(val, phys_theta[ci]);
        result[ci] = val;
        vf_lo = vf_hi;
    }
}

/* Pack (zb_cell, zb3_cell) (nlev+1, ncells, max_edges) -> coalesced float2 (nlev+1, max_used, ncells)! */
extern "C" __global__ void pack_zb_pair_sm_v841(
    const int nlev, const int ncells, const int max_edges, const int max_used,
    const float * __restrict__ zb, const float * __restrict__ zb3,
    float2 * __restrict__ zb_pair_sm)
{
    const int total = (nlev + 1) * max_used * ncells;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    const int cell = idx % ncells;
    const int rest = idx / ncells;
    const int slot = rest % max_used;
    const int k = rest / max_used;
    const int src_i = (k * ncells + cell) * max_edges + slot;
    zb_pair_sm[idx] = make_float2(zb[src_i], zb3[src_i]);
}

/* FUSED w_vertical_flux + w_finish + saved_euler_rw + tendency_w_to_omega!
   Eliminates w_vertical_flux (36 MB), tend_rw (36 MB), add_inplace, AND 10x uncoalesced zb/zb3! */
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
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = inv_area_cell[cell];
    int ed[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        ed[slot] = live ? edges_sm[slot * ncells + cell] : 0;
        sg[slot] = live ? signs_sm[slot * ncells + cell] : 0.0f;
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
                    const int e = ed[slot];
                    const float ut = u_tendency[E2(k, e, nedges)];
                    const float flux = mpas_mul(sg[slot], mpas_add(mpas_mul(fzm_k, ut),
                        mpas_mul(fzp_k, u_tendency[E2(k - 1, e, nedges)])));
                    const float2 zb = zb_pair_sm[(k * max_used + slot) * ncells + cell];
                    omega = mpas_sub(omega, mpas_mul(mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, ut), zb.y)), flux));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_sm[slot * ncells + cell];
                const float ut = u_tendency[E2(k, e, nedges)];
                const float flux = mpas_mul(signs_sm[slot * ncells + cell], mpas_add(mpas_mul(fzm_k, ut),
                    mpas_mul(fzp_k, u_tendency[E2(k - 1, e, nedges)])));
                const float2 zb = zb_pair_sm[(k * max_used + slot) * ncells + cell];
                omega = mpas_sub(omega, mpas_mul(mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, ut), zb.y)), flux));
            }
        }
        omega_tendency[ci] = mpas_mul(omega, mpas_add(mpas_mul(fzm_k, zz[ci]), mpas_mul(fzp_k, zz[C2(k - 1, cell, ncells)])));
        vf_lo = vf_hi;
    }
}

/* ============================================================================
 * 4. PURE-FP32 FUSED RECOVERY + VALIDATION (0 .f64 OPS!)
 * ============================================================================ */

extern "C" __global__ void recover_cells_fast_v841(
    const int nlev, const int ncells, const int n_cells_solve, const int stage,
    const float rgas, const float cp, const float p0,
    const float * __restrict__ rho_p_saved,
    const float * __restrict__ rtheta_p_saved,
    const float * __restrict__ rho_pp,
    const float * __restrict__ rtheta_pp,
    const int has_diabatic, const float dt,
    const float * __restrict__ diabatic_theta,
    const float * __restrict__ rho_base,
    const float * __restrict__ rtheta_base,
    const float * __restrict__ exner_base,
    const float * __restrict__ zz,
    float * __restrict__ rho,
    float * __restrict__ rtheta,
    float * __restrict__ rho_p,
    float * __restrict__ rtheta_p,
    float * __restrict__ theta,
    float * __restrict__ exner,
    float * __restrict__ pressure_p,
    int * __restrict__ invalid_flag)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= nlev * ncells) return;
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
    int bad = !(isfinite(full_rho) && full_rho > 0.0f && isfinite(full_rtheta) && full_rtheta > 0.0f && isfinite(th) && th > 0.0f);
    if (stage == 3) {
        const float arg = mpas_mul(mpas_mul(zz[index], mpas_div(rgas, p0)), full_rtheta);
        const float rcv = mpas_div(rgas, mpas_sub(cp, rgas));
        const float val = powf(arg, rcv);
        const float pp = mpas_mul(mpas_mul(zz[index], rgas),
            mpas_add(mpas_mul(val, theta_p), mpas_mul(rtheta_base[index], mpas_sub(val, exner_base[index]))));
        exner[index] = val;
        pressure_p[index] = pp;
        if (!(isfinite(val) && val > 0.0f && isfinite(pp))) bad = 1;
    }
    if (bad && (index % ncells) < n_cells_solve) atomicOr(invalid_flag, 1);
}

/* FUSED final_damp + recover_edges + recover_edge_velocity + optional rho_edge + validation! */
extern "C" __global__ void recover_edges_and_u_fast_v841(
    const int nlev, const int ncells, const int nedges, const int n_edges_solve,
    const float inv_acoustic_steps, const int write_flux,
    const int has_final_damp, const int damp_old_zero, const int write_ru_p_back,
    const float damp_coeff,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ rho,
    const float * __restrict__ ru_saved,
    float * __restrict__ ru_p,
    const float * __restrict__ ru_avg_p,
    const float * __restrict__ inv_theta_sum,
    const float * __restrict__ rtheta_pp,
    const float * __restrict__ rtheta_pp_old,
    float * __restrict__ ru,
    float * __restrict__ flux_u,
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
        if (!(isfinite(r_new) && isfinite(u_new))) bad = 1;
    }
    if (bad && edge < n_edges_solve) atomicOr(invalid_flag, 1);
}

/* FUSED recover_interfaces + enforce_rw_endpoints + recover_terrain_w + validation! */
extern "C" __global__ void recover_interfaces_and_w_fast_v841(
    const int nlev, const int ncells, const int n_cells_solve, const int nedges, const int max_used,
    const float inv_acoustic_steps, const int write_flux,
    const float cf1, const float cf2, const float cf3,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_sm,
    const float * __restrict__ signs_sm,
    const float * __restrict__ rho,
    const float * __restrict__ ru,
    const float * __restrict__ rw_saved,
    const float * __restrict__ rw_p,
    const float * __restrict__ ww_avg_p,
    const float * __restrict__ zz,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float2 * __restrict__ zb_pair_sm,
    float * __restrict__ rw,
    float * __restrict__ flux_w,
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
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    int ed[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        ed[slot] = live ? edges_sm[slot * ncells + cell] : 0;
        sg[slot] = live ? signs_sm[slot * ncells + cell] : 0.0f;
    }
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
            float val = 0.0f;
            if (hoisted) {
#pragma unroll
                for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                    if (slot < count) {
                        const int e = ed[slot];
                        const float fl = mpas_add(mpas_add(mpas_mul(cf1, ru[e]), mpas_mul(cf2, ru[nedges + e])),
                                                  mpas_mul(cf3, ru[2 * nedges + e]));
                        const float2 zb = zb_pair_sm[slot * ncells + cell];
                        val = mpas_add(val, mpas_mul(mpas_mul(sg[slot], mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, fl), zb.y))), fl));
                    }
                }
            } else {
                for (int slot = 0; slot < count; ++slot) {
                    const int e = edges_sm[slot * ncells + cell];
                    const float fl = mpas_add(mpas_add(mpas_mul(cf1, ru[e]), mpas_mul(cf2, ru[nedges + e])),
                                              mpas_mul(cf3, ru[2 * nedges + e]));
                    const float2 zb = zb_pair_sm[slot * ncells + cell];
                    val = mpas_add(val, mpas_mul(mpas_mul(signs_sm[slot * ncells + cell], mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, fl), zb.y))), fl));
                }
            }
            const float bdens = mpas_add(mpas_add(mpas_mul(cf1, rho[cell]), mpas_mul(cf2, rho[ncells + cell])),
                                         mpas_mul(cf3, rho[2 * ncells + cell]));
            w_new = mpas_div(val, bdens);
        } else if (k < nlev) {
            const float fzm_k = fzm[k], fzp_k = fzp[k];
            const float metric = mpas_add(mpas_mul(fzm_k, zz[ci]), mpas_mul(fzp_k, zz[C2(k - 1, cell, ncells)]));
            float val = mpas_div(rw_new, metric);
            if (hoisted) {
#pragma unroll
                for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                    if (slot < count) {
                        const int e = ed[slot];
                        const float fl = mpas_add(mpas_mul(fzm_k, ru[E2(k, e, nedges)]), mpas_mul(fzp_k, ru[E2(k - 1, e, nedges)]));
                        const float2 zb = zb_pair_sm[(k * max_used + slot) * ncells + cell];
                        val = mpas_add(val, mpas_mul(mpas_mul(sg[slot], mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, fl), zb.y))), fl));
                    }
                }
            } else {
                for (int slot = 0; slot < count; ++slot) {
                    const int e = edges_sm[slot * ncells + cell];
                    const float fl = mpas_add(mpas_mul(fzm_k, ru[E2(k, e, nedges)]), mpas_mul(fzp_k, ru[E2(k - 1, e, nedges)]));
                    const float2 zb = zb_pair_sm[(k * max_used + slot) * ncells + cell];
                    val = mpas_add(val, mpas_mul(mpas_mul(signs_sm[slot * ncells + cell], mpas_add(zb.x, mpas_mul(mpas_copysign(1.0f, fl), zb.y))), fl));
                }
            }
            const float dens = mpas_add(mpas_mul(fzm_k, rho[ci]), mpas_mul(fzp_k, rho[C2(k - 1, cell, ncells)]));
            w_new = mpas_div(val, dens);
        }
        w[ci] = w_new;
        if (!(isfinite(rw_new) && isfinite(w_new))) bad = 1;
    }
    if (bad && cell < n_cells_solve) atomicOr(invalid_flag, 1);
}

extern "C" __global__ void reconstruct_winds_fast_v841_f32(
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
    const float clat = cosf(lat_cell[cell]);
    const float slat = sinf(lat_cell[cell]);
    const float clon = cosf(lon_cell[cell]);
    const float slon = sinf(lon_cell[cell]);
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


_KERNELS: dict[tuple[Any, str], Any] = {}
_ZB_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any, int]] = {}
_REF_CORIOLIS_CACHE: dict[tuple[Any, ...], tuple[Any, Any | None]] = {}
_KITE_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
_ADV_PAIR_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
_MASS_DIV_CACHE: dict[int, tuple[Any, Any]] = {}
_STENCIL_SM_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def fast_stencil_layout(arrays: tuple[Any, ...], extent: int) -> tuple[Any, ...]:
    """Stream-independent static mesh stencil transpose cache (CUDA-Graph capture safe!)."""
    cp = _tr_base._cupy()
    dev = int(cp.cuda.Device().id)
    out = []
    for arr in arrays:
        key = (dev, int(arr.data.ptr), tuple(arr.shape), int(extent))
        hit = _STENCIL_SM_CACHE.get(key)
        if hit is not None and hit[0] is arr:
            out.append(hit[1])
            continue
        if len(_STENCIL_SM_CACHE) >= 32:
            _STENCIL_SM_CACHE.clear()
        if arr.shape[0] == extent:
            t = arr.T.copy(order="C")
        elif arr.shape[0] == extent - 1:
            t = cp.zeros((arr.shape[1], extent), dtype=arr.dtype)
            t[:, :-1] = arr.T
        else:
            raise ValueError("native stencil extent differs from physical plus dummy")
        _STENCIL_SM_CACHE[key] = (arr, t)
        out.append(t)
    return tuple(out)


def get_cached_mass_divergence(horiz: Any, rho_u: Any) -> Any | None:
    hit = _MASS_DIV_CACHE.get(id(horiz))
    if hit is not None and hit[0] is rho_u:
        return hit[1]
    return None


def _get_kernel(name: str, kernel_cache: Any | None) -> Any:
    cache = _tr_base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _tr_base._CACHE = KernelCache()
    key = (id(cache), name)
    k = _KERNELS.get(key)
    if k is None:
        k = cache.raw_kernel(name, _FAST_DYCORE_SOURCE, module_key="hexcore.cuda_dycore_fast_v841.v4")
        _KERNELS[key] = k
    return k


def _launch_1d(k: Any, count: int, args: tuple[Any, ...], block: int = 256) -> None:
    if count <= 0:
        return
    blocks = (int(count) + block - 1) // block
    k((blocks,), (block,), args)


def _full_lpt(nlev: int) -> int:
    return 7 if nlev >= 7 else nlev


def get_zb_pair_sm(zb: Any, zb3: Any, n_edges_on_cell: Any, kernel_cache: Any | None) -> tuple[Any, int]:
    """Return cached coalesced float2 (nlev+1, max_used, ncells) terrain metric table."""
    cp = _tr_base._cupy()
    key = (int(cp.cuda.Device().id), int(zb.data.ptr), int(zb3.data.ptr), tuple(zb.shape))
    hit = _ZB_CACHE.get(key)
    if hit is not None and hit[0] is zb and hit[1] is zb3:
        return hit[2], hit[3]
    if len(_ZB_CACHE) >= 4:
        _ZB_CACHE.clear()
    nlev_p1, ncells, max_edges = map(int, zb.shape)
    max_used = min(max_edges, max(1, int(cp.max(n_edges_on_cell).item())))
    out = cp.empty((nlev_p1, max_used, ncells, 2), dtype=cp.float32)
    _launch_1d(
        _get_kernel("pack_zb_pair_sm_v841", kernel_cache),
        nlev_p1 * max_used * ncells,
        (np.int32(nlev_p1 - 1), np.int32(ncells), np.int32(max_edges), np.int32(max_used), zb, zb3, out),
    )
    _ZB_CACHE[key] = (zb, zb3, out, max_used)
    return out, max_used


def get_kite_cell_sm(mesh: Any, kernel_cache: Any | None) -> tuple[Any, Any]:
    """Return cached slot-major (vx_sm, ka_sm) for cell_diag + pv_cell (zero kite_slot search!)."""
    cp = _tr_base._cupy()
    voc = mesh.vertices_on_cell
    key = (int(cp.cuda.Device().id), int(voc.data.ptr))
    hit = _KITE_CACHE.get(key)
    if hit is not None and hit[0] is voc:
        return hit[1], hit[2]
    if len(_KITE_CACHE) >= 4:
        _KITE_CACHE.clear()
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
    _KITE_CACHE[key] = (voc, vx_sm, ka_sm)
    return vx_sm, ka_sm


def get_adv_pair_sm(adv_sm: Any, adv3_sm: Any, kernel_cache: Any | None) -> Any:
    """Return cached float2 (max_adv, nedges) packed advection weights."""
    cp = _tr_base._cupy()
    key = (int(cp.cuda.Device().id), int(adv_sm.data.ptr), int(adv3_sm.data.ptr))
    hit = _ADV_PAIR_CACHE.get(key)
    if hit is not None and hit[0] is adv_sm and hit[1] is adv3_sm:
        return hit[2]
    if len(_ADV_PAIR_CACHE) >= 4:
        _ADV_PAIR_CACHE.clear()
    out = cp.empty(adv_sm.shape + (2,), dtype=cp.float32)
    _launch_1d(
        _get_kernel("pack_adv_pair_sm_v841", kernel_cache),
        int(adv_sm.size),
        (np.int32(adv_sm.size), adv_sm, adv3_sm, out),
    )
    _ADV_PAIR_CACHE[key] = (adv_sm, adv3_sm, out)
    return out


def get_ref_coriolis(
    mesh: Any, context: Any, nlev: int, kernel_cache: Any | None
) -> Any | None:
    """Return None if u_init==v_init==0 (real forecasts), else cached static ref_coriolis[k, edge]."""
    cp = _tr_base._cupy()
    key = (int(cp.cuda.Device().id), int(context.u_init.data.ptr), int(context.v_init.data.ptr), int(nlev))
    hit = _REF_CORIOLIS_CACHE.get(key)
    if hit is not None and hit[0] is context.u_init:
        return hit[1]
    if len(_REF_CORIOLIS_CACHE) >= 4:
        _REF_CORIOLIS_CACHE.clear()
    u0 = float(cp.max(cp.abs(context.u_init)).item())
    v0 = float(cp.max(cp.abs(context.v_init)).item())
    if u0 == 0.0 and v0 == 0.0:
        val = None
    else:
        from .cuda_v841 import reference_wind_edge_cuda_v841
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
    _REF_CORIOLIS_CACHE[key] = (context.u_init, val)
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

    # 1. rho_edge ONLY (no 108 MB ke_edge!)
    rho_edge = cp.empty((nlev, nedges), dtype=cp.float32)
    _launch_1d(
        _get_kernel("rho_edge_fast_v841", kc),
        nedges * nchunks,
        (rho_c, horiz.mesh.cells_on_edge, np.int32(nlev), np.int32(ncells), np.int32(nedges), rho_edge, np.int32(lpt)),
    )

    # 2. tangential velocity (subcycle start / RK3; RK1/RK2 reuse cached!)
    if rk_step is None or rk_step == 3:
        tangential = cp.empty_like(normal)
        tang_args = (
            normal, horiz.mesh.edges_on_edge, horiz.mesh.n_edges_on_edge,
            horiz.mesh.weights_on_edge, np.int32(nlev), np.int32(nedges), np.int32(horiz.max_edges2),
        )
        if cuda_edge_hoist.enabled(nedges):
            tlpt = cuda_edge_hoist.levels_per_thread(
                "tangential_velocity_hoist_v841_f32", nedges, nlev,
                lambda value: horiz._launch_v841(
                    "tangential_velocity_hoist_v841_f32",
                    nedges * cuda_edge_hoist.chunks(nlev, value),
                    (*tang_args, tangential, np.int32(value)),
                ),
                cp,
            )
            horiz._launch_v841(
                "tangential_velocity_hoist_v841_f32",
                nedges * cuda_edge_hoist.chunks(nlev, tlpt),
                (*tang_args, tangential, np.int32(tlpt)),
            )
        else:
            horiz._launch("tangential_velocity_f32", nedges, (*tang_args, tangential))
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
    divergence = cp.empty((nlev, ncells), dtype=cp.float32)
    kinetic_energy = cp.empty((nlev, ncells), dtype=cp.float32)
    pv_cell = cp.empty((nlev, ncells), dtype=cp.float32) if has_apvm else cp.empty((1,), dtype=cp.float32)
    mass_div = cp.empty((nlev, ncells), dtype=cp.float32) if compute_mass_divergence else cp.empty((1,), dtype=cp.float32)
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
    if compute_mass_divergence:
        _MASS_DIV_CACHE[id(horiz)] = (rho_u, mass_div)
    return diag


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

    delsq_u = cp.empty_like(normal)
    seeded = 1 if initial_u_tendency is not None else 0
    tend_u = cp.empty_like(normal) if initial_u_tendency is None else cp.array(
        horiz._edge_field("initial_u_tendency", initial_u_tendency), copy=True
    )
    _launch_1d(
        _get_kernel("momentum_filter_seed_fast_v841", kc),
        nedges * nchunks,
        (
            edge_rho, div, vort, kdiff, del2,
            horiz.mesh.cells_on_edge, horiz.mesh.vertices_on_edge,
            horiz.mesh.dc_edge, horiz.mesh.dv_edge,
            np.int32(seeded),
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nvertices),
            delsq_u, tend_u, np.int32(lpt),
        ),
    )

    delsq_div = delsq_vort = None
    if h4 > np.float32(0.0):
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
                delsq_u, horiz.mesh.edges_on_vertex, horiz.mesh.vertices_on_edge,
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

    delsq_theta = cp.empty_like(theta)
    tend_theta = cp.empty_like(theta)
    delsq_w = cp.empty((nlev, ncells), dtype=cp.float32)
    tend_w = cp.empty((nlev + 1, ncells), dtype=cp.float32)
    _launch_1d(
        _get_kernel("theta_w_filter_lap2_hoist_fast_v841", kc),
        ncells * nchunks,
        (
            theta, vertical, edge_rho, kdiff, del2,
            edges_sm, horiz.mesh.n_edges_on_cell,
            horiz.mesh.cells_on_edge, horiz.mesh.dc_edge, horiz.mesh.dv_edge, horiz.mesh.area_cell,
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            delsq_theta, tend_theta, delsq_w, tend_w, np.int32(lpt),
        ),
    )
    if h4 > np.float32(0.0):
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

    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt
    (eoe_sm, woe_sm) = fast_stencil_layout((mesh.edges_on_edge, mesh.weights_on_edge), nedges)
    ref_cor = get_ref_coriolis(mesh, driver.v841_context, nlev, kc)
    dummy_f32 = cp.empty((1,), dtype=cp.float32)
    if saved_euler_ru is not None and phys_ru is not None:
        add_mode = 2
        e_arg, p_arg = saved_euler_ru, phys_ru
    elif saved_euler_ru is not None:
        add_mode = 1
        e_arg, p_arg = saved_euler_ru, dummy_f32
    else:
        add_mode = 0
        e_arg, p_arg = dummy_f32, dummy_f32

    out = cp.empty((nlev, nedges), dtype=cp.float32)
    _launch_1d(
        _get_kernel("vector_momentum_fast_v841", kc),
        nedges * nchunks,
        (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            u, rw,
            driver.atmosphere.vertical.fzm, driver.atmosphere.vertical.fzp,
            driver.atmosphere.vertical.rdzw,
            rho_edge, pv_edge, kinetic, mass_div,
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

    dummy_f32 = cp.empty((1,), dtype=cp.float32)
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
) -> tuple[Any, Any, Any, Any]:
    """Pure-FP32 (0 .f64 ops!) fused recovery + deferred final damp + validation."""
    cp = driver.cp
    mesh = driver.atmosphere.mesh
    nlev, ncells, nedges = driver.nlev, driver.ncells, driver.nedges
    kc = driver.cache

    regional = getattr(driver, "regional_v841", None)
    n_cells_solve = ncells if regional is None else int(regional.n_cells_solve)
    n_edges_solve = nedges if regional is None else int(regional.n_edges_solve)
    if regional is not None:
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
    else:
        exner = saved_diag.exner
        pressure_p = saved_diag.pressure_perturbation

    _launch_1d(
        _get_kernel("recover_cells_fast_v841", kc),
        nlev * ncells,
        (
            np.int32(nlev), np.int32(ncells), np.int32(n_cells_solve), np.int32(stage),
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

    write_flux = 1 if stage == 3 else 0
    inv_ac = np.float32(1.0) / np.float32(acoustic_steps)
    ru = cp.empty_like(saved_state.rho_u)
    flux_u = (acoustic.ru_avg if consume_acoustic else cp.empty_like(saved_state.rho_u)) if write_flux else cp.empty((1,), dtype=cp.float32)
    u = cp.empty_like(saved_state.rho_u)
    lpt = _full_lpt(nlev)
    nchunks = (nlev + lpt - 1) // lpt
    dummy_f32 = cp.empty((1,), dtype=cp.float32)
    if pending_final_damp is not None:
        dc_f, d_old_zero, inv_tm, rt_cur, rt_prev = pending_final_damp
        has_fd = 1
    else:
        dc_f, d_old_zero, inv_tm, rt_cur, rt_prev = np.float32(0.0), 0, dummy_f32, dummy_f32, dummy_f32
        has_fd = 0

    _launch_1d(
        _get_kernel("recover_edges_and_u_fast_v841", kc),
        nedges * nchunks,
        (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(n_edges_solve),
            np.float32(inv_ac), np.int32(write_flux),
            np.int32(has_fd), np.int32(d_old_zero), np.int32(1 if write_ru_p_back else 0),
            np.float32(dc_f),
            mesh.cells_on_edge, rho, saved_state.rho_u, acoustic.ru_p, acoustic.ru_avg,
            inv_tm, rt_cur, rt_prev,
            ru, flux_u, u, validation_flag, np.int32(lpt),
        ),
    )
    if regional is not None:
        regional_u_overwrite = regional.overwrite_speczone_rho_u(ru, stage)
        regional.overwrite_speczone_u(u, regional_u_overwrite)

    (edges_sm, signs_sm) = fast_stencil_layout((mesh.edges_on_cell, mesh.edge_sign_on_cell), ncells)
    zb_pair_sm, max_used = get_zb_pair_sm(
        driver.atmosphere.terrain.zb_cell, driver.atmosphere.terrain.zb3_cell,
        mesh.n_edges_on_cell, kc,
    )
    rw = cp.empty_like(saved_state.rho_w)
    flux_w = (acoustic.ww_avg if consume_acoustic else cp.empty_like(saved_state.rho_w)) if write_flux else cp.empty((1,), dtype=cp.float32)
    w = cp.empty_like(saved_state.rho_w)
    vert = driver.atmosphere.vertical
    cf1, cf2, cf3 = float(vert.cf1), float(vert.cf2), float(vert.cf3)
    nchunks_w = (nlev + 1 + lpt - 1) // lpt
    _launch_1d(
        _get_kernel("recover_interfaces_and_w_fast_v841", kc),
        ncells * nchunks_w,
        (
            np.int32(nlev), np.int32(ncells), np.int32(n_cells_solve), np.int32(nedges), np.int32(max_used),
            np.float32(inv_ac), np.int32(write_flux),
            np.float32(cf1), np.float32(cf2), np.float32(cf3),
            mesh.n_edges_on_cell, edges_sm, signs_sm,
            rho, ru, saved_state.rho_w, acoustic.rw_p, acoustic.ww_avg,
            driver.atmosphere.vertical.zz, driver.atmosphere.vertical.fzm, driver.atmosphere.vertical.fzp,
            zb_pair_sm, rw, flux_w, w, validation_flag, np.int32(lpt),
        ),
    )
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
    fast_stencil_layout((mesh.edges_on_cell, mesh.edge_sign_on_cell), ncells)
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
    from .cuda_acoustic_fast_v841 import _get_k_dss_min
    _get_k_dss_min(driver.atmosphere.vertical.dss, driver.nlev)
    driver.cp.cuda.runtime.deviceSynchronize()


def launch_reconstruct_winds_fast(
    kernel_cache: Any,
    nlev: int, ncells: int, nedges: int, maxedges: int,
    normal_velocity: Any,
    edges_on_cell: Any, n_edges_on_cell: Any, coeffs_reconstruct: Any,
    lat_cell: Any, lon_cell: Any,
    u_p: Any, v_p: Any, invalid: Any,
) -> None:
    lpt = 16 if nlev >= 16 else nlev
    nchunks = (nlev + lpt - 1) // lpt
    _launch_1d(
        _get_kernel("reconstruct_winds_fast_v841_f32", kernel_cache),
        ncells * nchunks,
        (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(maxedges),
            normal_velocity, edges_on_cell, n_edges_on_cell, coeffs_reconstruct,
            lat_cell, lon_cell, u_p, v_p, invalid, np.int32(lpt),
        ),
    )
