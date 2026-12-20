"""The physics wind reconstruction with its sealed-geometry check made once per cell.

``reconstruct_winds_cell_v841_f32`` is ``cuda_physics_prep_v841.reconstruct_winds_v841_f32`` (one lane per level and
cell, mpas_vector_reconstruction.F:303-323) with one change: the comparison of the cell's geometry (edge count, edges,
reconstruction coefficients, latitude, longitude) with its sealed copy runs in the cell's level-0 lane, not in all 59
of its levels' lanes.  The rest of the body is the pinned kernel's text, statement for statement (the slot sums keep
their read-modify-write through x, y and z: held in registers, the compiler fused the u_p tail differently and moved
u_p by one unit in the last place at 2.27 million of 7.6 million words in fast numerics).  The module compiles exactly
as the preparation module does (the common carrier maths and the same physics compiler options, keyed on
``MODULE_KEY`` in compile_v842 and driver_rrfs), so x, y, z, u_p and v_p hold the same words.  A changed geometry
still raises the invalid word, from the level-0 lane, and its refusal (runtime_v842.wind_reconstruction_refusal) is
unchanged; the other lanes of that cell then write their sums, which the refusal discards.

THE COST THIS REMOVES (3 h hrrrv5 forecast, 129,042-cell 3 km limited area, 32 GB RTX 50-series card, Nsight Systems
at 163ecf5a6, 17 Dec 2026): 2.7 ms a call, two calls a step, 2.97 s of card time in the forecast, most of it the
per-level geometry comparison.  ``WOOF_HEX_WINDS_CELL_CHECK=0`` launches the per-level kernel as before.

The kernel lives here, not beside the original, because cuda_physics_prep_v841.py is pinned word for word by the
adjoint ports (ad/gfs_v17/PINS.json, the coupling-prep AD pins).  tests/test_winds_cell_v841.py checks that this text
is the pinned kernel's with only the check moved.
"""
from __future__ import annotations

import os
from typing import Any

from .cuda_fp32 import CUDA_FTZ_HELPERS

MODULE_KEY = "hexcore.cuda_winds_cell_v841"
KERNEL = "reconstruct_winds_cell_v841_f32"

_CUDA_SOURCE = CUDA_FTZ_HELPERS + r"""
extern "C" __global__ void reconstruct_winds_cell_v841_f32(
    const int nlev, const int ncells, const int nedges, const int maxedges,
    const float *normal_velocity, const int *edges_on_cell,
    const int *n_edges_on_cell, const float *coeffs_reconstruct,
    const float *lat_cell, const float *lon_cell,
    const int *sealed_edges_on_cell, const int *sealed_n_edges_on_cell,
    const float *sealed_coeffs_reconstruct,
    const float *sealed_lat_cell, const float *sealed_lon_cell,
    float *x, float *y, float *z, float *u_p, float *v_p, int *invalid)
{
    // One lane per level/cell; each lane retains the original slot reduction.
    // The sealed-geometry comparison runs in the cell's level-0 lane only.
    const int element = blockDim.x * blockIdx.x + threadIdx.x;
    if (element >= nlev * ncells) return;
    const int cell = element % ncells;
    const int k = element / ncells;
    if (k == 0) {
        bool geometry_changed =
            n_edges_on_cell[cell] != sealed_n_edges_on_cell[cell]
            || __float_as_uint(lat_cell[cell])
                != __float_as_uint(sealed_lat_cell[cell])
            || __float_as_uint(lon_cell[cell])
                != __float_as_uint(sealed_lon_cell[cell]);
        for (int slot = 0; slot < maxedges; ++slot) {
            const int edge_index = cell * maxedges + slot;
            const int coeff_index = edge_index * 3;
            geometry_changed = geometry_changed
                || edges_on_cell[edge_index] != sealed_edges_on_cell[edge_index]
                || __float_as_uint(coeffs_reconstruct[coeff_index])
                    != __float_as_uint(sealed_coeffs_reconstruct[coeff_index])
                || __float_as_uint(coeffs_reconstruct[coeff_index + 1])
                    != __float_as_uint(sealed_coeffs_reconstruct[coeff_index + 1])
                || __float_as_uint(coeffs_reconstruct[coeff_index + 2])
                    != __float_as_uint(sealed_coeffs_reconstruct[coeff_index + 2]);
        }
        if (geometry_changed) {
            atomicExch(invalid, 1);
            return;
        }
    }
    {
        const int i = k * ncells + cell;
        x[i] = 0.0f;
        y[i] = 0.0f;
        z[i] = 0.0f;
    }
    const int count = n_edges_on_cell[cell];
    if (count < 0 || count > maxedges) {
        atomicExch(invalid, 1);
        return;
    }
    for (int slot = 0; slot < count; ++slot) {
        const int edge = edges_on_cell[cell * maxedges + slot];
        if (edge < 0 || edge >= nedges) {
            atomicExch(invalid, 1);
            continue;
        }
        const int ci = (cell * maxedges + slot) * 3;
        const float cx = coeffs_reconstruct[ci];
        const float cy = coeffs_reconstruct[ci + 1];
        const float cz = coeffs_reconstruct[ci + 2];
        if (!isfinite(cx) || !isfinite(cy) || !isfinite(cz))
            atomicExch(invalid, 1);
        {
            const int i = k * ncells + cell;
            const float value = normal_velocity[k * nedges + edge];
            if (!isfinite(value)) atomicExch(invalid, 1);
            x[i] = mpas_add(x[i], mpas_mul(cx, value));
            y[i] = mpas_add(y[i], mpas_mul(cy, value));
            z[i] = mpas_add(z[i], mpas_mul(cz, value));
        }
    }
    const float clat = cosf(lat_cell[cell]);
    const float slat = sinf(lat_cell[cell]);
    const float clon = cosf(lon_cell[cell]);
    const float slon = sinf(lon_cell[cell]);
    if (!isfinite(clat) || !isfinite(slat) || !isfinite(clon) || !isfinite(slon))
        atomicExch(invalid, 1);
    {
        const int i = k * ncells + cell;
        u_p[i] = mpas_add(
            mpas_mul(mpas_sub(0.0f, x[i]), slon), mpas_mul(y[i], clon));
        const float horizontal = mpas_add(
            mpas_mul(x[i], clon), mpas_mul(y[i], slon));
        v_p[i] = mpas_add(
            mpas_mul(mpas_sub(0.0f, horizontal), slat), mpas_mul(z[i], clat));
    }
}

"""


def winds_cell_check_on() -> bool:
    return os.environ.get("WOOF_HEX_WINDS_CELL_CHECK", "1").strip().lower() not in ("0", "off", "false", "no")


_KERNELS: dict[int, Any] = {}


def launch_reconstruct_winds_cell(cache: Any, args: tuple[Any, ...]) -> None:
    """Launch with reconstruct_winds_v841_f32's arguments, one lane per level and cell (128-thread blocks)."""
    kernel = _KERNELS.get(id(cache))
    if kernel is None:
        from .cuda_physics_prep_v841 import _validate_kernel_cache
        _validate_kernel_cache(cache)
        # The options are written in the call, as the preparation module writes them: the wheel's kernel inventory
        # (cuda_backend.aot_build.inventory) evaluates each raw_kernel declaration in this module's namespace.
        kernel = _KERNELS[id(cache)] = cache.raw_kernel(
            KERNEL, _CUDA_SOURCE, module_key=MODULE_KEY,
            options=(("-DGPUWM_PREPARATION_IDENTITY=1", "--fmad=false")
                     if __import__("woof.hip_backend", fromlist=["active"]).active() else ()),
        )
    count = int(args[0]) * int(args[1])
    threads = 128
    kernel(((count + threads - 1) // threads,), (threads,), args)
