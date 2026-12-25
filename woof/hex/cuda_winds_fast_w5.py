"""Wave-5 wind reconstruction for the MPAS-to-physics preparation (experimental opt-in WOOF_HEX_FAST_WAVE5=1).

``cuda_physics_prep_v841.reconstruct_winds_v841_f32`` runs one lane per (level, cell) and, in every lane, compares
the live reconstruction geometry with its sealed device copy (``maxedges`` edge ids and coefficient triples, the
cell's edge count, latitude and longitude), forms the cell's cosf/sinf, then accumulates the cell's sums through
global memory.  With the switch set, the comparison is made once per geometry (one lane per cell, a separate flag word
read on the host once), which also keeps the four cosf/sinf words of each cell, and the reconstruction then runs one
lane per (cell, 8 levels) with the edge ids and coefficients held in registers: the same words in the same order of
the same operations, written to the same x, y, z, u and v arrays.  The per-step kernel has no binary64 instruction;
the one-time check keeps the accurate cosf/sinf, whose large-argument reduction path (never taken for radians)
carries the same binary64 instructions as the 0.7.1 kernel.

The preparation module is pinned byte for byte by the engine's dynamics adjoint (``hexfile:cuda_physics_prep_v841.py``
in ``woof/ad/gfs_v17/PINS.json``), so it is not edited: :func:`install` wraps that module's ``_launch`` and the
wrapper takes only the ``reconstruct_winds_v841_f32`` launch, only while the switch is set; every other launch and
every launch with the switch unset goes to the original function unchanged.

Geometry identity is keyed on the device pointers of the live and sealed buffers.  The sealed-copy check exists to
catch a live geometry buffer rewritten after preparation started; with the switch set that check runs once per
buffer set (as the resident-physics winds of 0.7.1 already do under GPUWM_FWD_SPEED=1), so an in-place rewrite of the
same buffers later in the run is not seen.  A geometry whose one-time check fails sets the caller's invalid word and
is never added, so every later call checks it again and fails again.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .cuda_fp32 import CUDA_FTZ_HELPERS

from .mpasphys.binary32_source import default_text

WINDS_W5_MODULE_KEY = "hexcore.cuda_winds_fast_w5.v1"
WINDS_W5_HOIST = 6
WINDS_W5_LEVELS_PER_THREAD = 8

_WINDS_W5_SOURCE = CUDA_FTZ_HELPERS + r"""
#define W5_HOIST 6

extern "C" __global__ void verify_wind_geom_w5_v841_f32(
    const int ncells, const int nedges, const int maxedges,
    const int * __restrict__ edges_on_cell,
    const int * __restrict__ n_edges_on_cell,
    const float * __restrict__ coeffs_reconstruct,
    const float * __restrict__ lat_cell,
    const float * __restrict__ lon_cell,
    const int * __restrict__ sealed_edges_on_cell,
    const int * __restrict__ sealed_n_edges_on_cell,
    const float * __restrict__ sealed_coeffs_reconstruct,
    const float * __restrict__ sealed_lat_cell,
    const float * __restrict__ sealed_lon_cell,
    float4 * __restrict__ trig,
    int * __restrict__ bad_geometry)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    const int count = n_edges_on_cell[cell];
    const float lat = lat_cell[cell];
    const float lon = lon_cell[cell];
    bool bad = (count != sealed_n_edges_on_cell[cell])
        || (count < 0 || count > maxedges)
        || (__float_as_uint(lat) != __float_as_uint(sealed_lat_cell[cell]))
        || (__float_as_uint(lon) != __float_as_uint(sealed_lon_cell[cell]))
        || !isfinite(cosf(lat)) || !isfinite(sinf(lat))
        || !isfinite(cosf(lon)) || !isfinite(sinf(lon));
    for (int slot = 0; slot < maxedges; ++slot) {
        const int ei = cell * maxedges + slot;
        const int ci = ei * 3;
        const int e = edges_on_cell[ei];
        const float cx = coeffs_reconstruct[ci];
        const float cy = coeffs_reconstruct[ci + 1];
        const float cz = coeffs_reconstruct[ci + 2];
        bad = bad
            || (e != sealed_edges_on_cell[ei])
            || (__float_as_uint(cx) != __float_as_uint(sealed_coeffs_reconstruct[ci]))
            || (__float_as_uint(cy) != __float_as_uint(sealed_coeffs_reconstruct[ci + 1]))
            || (__float_as_uint(cz) != __float_as_uint(sealed_coeffs_reconstruct[ci + 2]));
        if (slot < count) {
            bad = bad || (e < 0 || e >= nedges) || !isfinite(cx) || !isfinite(cy) || !isfinite(cz);
        }
    }
    /* The same cosf/sinf words the per-lane kernel forms, kept once per cell (cos lat, sin lat, cos lon, sin lon). */
    trig[cell] = make_float4(cosf(lat), sinf(lat), cosf(lon), sinf(lon));
    if (bad) atomicExch(bad_geometry, 1);
}

extern "C" __global__ void reconstruct_winds_lpt_w5_v841_f32(
    const int nlev, const int ncells, const int nedges, const int maxedges,
    const float * __restrict__ normal_velocity,
    const int * __restrict__ edges_on_cell,
    const int * __restrict__ n_edges_on_cell,
    const float * __restrict__ coeffs_reconstruct,
    const float4 * __restrict__ trig,
    float * __restrict__ x, float * __restrict__ y, float * __restrict__ z,
    float * __restrict__ u_p, float * __restrict__ v_p,
    int * __restrict__ invalid,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= ncells * nchunks) return;
    const int cell = elem % ncells;
    const int k0 = (elem / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);

    const int count = __ldg(&n_edges_on_cell[cell]);
    const float4 cs = trig[cell];
    const float clat = cs.x;
    const float slat = cs.y;
    const float clon = cs.z;
    const float slon = cs.w;

    int ed[W5_HOIST];
    float cx[W5_HOIST], cy[W5_HOIST], cz[W5_HOIST];
    const bool hoisted = (count <= W5_HOIST);
#pragma unroll
    for (int slot = 0; slot < W5_HOIST; ++slot) {
        const bool live = hoisted && slot < count;
        const int ei = cell * maxedges + slot;
        ed[slot] = live ? __ldg(&edges_on_cell[ei]) : 0;
        cx[slot] = live ? __ldg(&coeffs_reconstruct[ei * 3]) : 0.0f;
        cy[slot] = live ? __ldg(&coeffs_reconstruct[ei * 3 + 1]) : 0.0f;
        cz[slot] = live ? __ldg(&coeffs_reconstruct[ei * 3 + 2]) : 0.0f;
    }

    int bad = 0;
    for (int k = k0; k < k1; ++k) {
        float rx = 0.0f, ry = 0.0f, rz = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < W5_HOIST; ++slot) {
                if (slot < count) {
                    const float val = normal_velocity[k * nedges + ed[slot]];
                    if (!isfinite(val)) bad = 1;
                    rx = mpas_add(rx, mpas_mul(cx[slot], val));
                    ry = mpas_add(ry, mpas_mul(cy[slot], val));
                    rz = mpas_add(rz, mpas_mul(cz[slot], val));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int ei = cell * maxedges + slot;
                const int e = edges_on_cell[ei];
                const float val = normal_velocity[k * nedges + e];
                if (!isfinite(val)) bad = 1;
                rx = mpas_add(rx, mpas_mul(coeffs_reconstruct[ei * 3], val));
                ry = mpas_add(ry, mpas_mul(coeffs_reconstruct[ei * 3 + 1], val));
                rz = mpas_add(rz, mpas_mul(coeffs_reconstruct[ei * 3 + 2], val));
            }
        }
        const int i = k * ncells + cell;
        x[i] = rx;
        y[i] = ry;
        z[i] = rz;
        u_p[i] = mpas_add(mpas_mul(mpas_sub(0.0f, rx), slon), mpas_mul(ry, clon));
        const float horizontal = mpas_add(mpas_mul(rx, clon), mpas_mul(ry, slon));
        v_p[i] = mpas_add(mpas_mul(mpas_sub(0.0f, horizontal), slat), mpas_mul(rz, clat));
    }
    if (bad) atomicExch(invalid, 1);
}

extern "C" __global__ void mark_invalid_w5_v841(int * __restrict__ invalid)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicExch(invalid, 1);
}
"""

_KERNELS: dict[tuple[int, str], Any] = {}
#: Geometry buffer sets whose one-time sealed comparison passed (device pointers, live then sealed).  The geometry
#: objects are frozen dataclasses, so the mark cannot be kept on them.
_VERIFIED: dict[tuple[int, ...], Any] = {}
_ORIGINAL_LAUNCH: list[Any] = []
STATS: dict[str, int] = {"verified": 0, "fast": 0, "fallback": 0}


def _kernel(cache: Any, name: str) -> Any:
    key = (id(cache), name)
    k = _KERNELS.get(key)
    if k is None:
        k = cache.raw_kernel(name, default_text(_WINDS_W5_SOURCE), module_key=WINDS_W5_MODULE_KEY)
        _KERNELS[key] = k
    return k


def _capturing() -> bool:
    import cupy as cp
    stream = cp.cuda.get_current_stream()
    return bool(getattr(stream, "is_capturing", lambda: False)())


def reconstruct_winds_w5(cache: Any, args: tuple[Any, ...]) -> bool:
    """Launch the Wave-5 reconstruction for one ``reconstruct_winds_v841_f32`` argument tuple.

    Returns False (the caller then launches the original kernel) while a CUDA graph is being captured and this
    geometry has not been checked yet: the one-time check reads a word on the host.
    """
    import cupy as cp

    nlev, ncells, nedges, maxedges = (int(args[0]), int(args[1]), int(args[2]), int(args[3]))
    (normal_velocity, eoc, neoc, coeffs, lat, lon,
     s_eoc, s_neoc, s_coeffs, s_lat, s_lon,
     x, y, z, u_p, v_p, invalid) = args[4:]
    key = (id(cache), ncells, nedges, maxedges,
           *(int(a.data.ptr) for a in (eoc, neoc, coeffs, lat, lon, s_eoc, s_neoc, s_coeffs, s_lat, s_lon)))
    trig = _VERIFIED.get(key)
    if trig is None:
        if _capturing():
            STATS["fallback"] += 1
            return False
        flag = cp.zeros((1,), dtype=cp.int32)
        trig = cp.empty((max(ncells, 1), 4), dtype=cp.float32)
        threads = 256
        _kernel(cache, "verify_wind_geom_w5_v841_f32")(
            ((ncells + threads - 1) // threads,), (threads,),
            (np.int32(ncells), np.int32(nedges), np.int32(maxedges),
             eoc, neoc, coeffs, lat, lon, s_eoc, s_neoc, s_coeffs, s_lat, s_lon, trig, flag),
        )
        if int(flag.get()[0]) != 0:
            # The same word the original kernel raises for a changed or malformed geometry; nothing is written.
            _kernel(cache, "mark_invalid_w5_v841")((1,), (1,), (invalid,))
            return True
        _VERIFIED[key] = trig
        STATS["verified"] += 1
    lpt = WINDS_W5_LEVELS_PER_THREAD if nlev >= WINDS_W5_LEVELS_PER_THREAD else nlev
    total = ncells * ((nlev + lpt - 1) // lpt)
    if total > 0:
        threads = 256
        _kernel(cache, "reconstruct_winds_lpt_w5_v841_f32")(
            ((total + threads - 1) // threads,), (threads,),
            (np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(maxedges),
             normal_velocity, eoc, neoc, coeffs, trig, x, y, z, u_p, v_p, invalid, np.int32(lpt)),
        )
    STATS["fast"] += 1
    return True


def _wave5() -> bool:
    from .cuda_dycore_fast_v841 import _wave5 as dycore_wave5
    return dycore_wave5()


def install() -> None:
    """Route the preparation's wind launches through :func:`reconstruct_winds_w5` while the switch is set.

    Idempotent.  With WOOF_HEX_FAST_WAVE5 unset nothing is replaced.
    """
    from . import cuda_physics_prep_v841 as prep

    if _ORIGINAL_LAUNCH or not _wave5():
        return
    original = prep._launch

    def _launch(cache: Any, name: str, count: int, args: tuple[Any, ...]) -> None:
        if name == "reconstruct_winds_v841_f32" and _wave5():
            if reconstruct_winds_w5(cache, args):
                return
        original(cache, name, count, args)

    _launch.__wrapped__ = original  # type: ignore[attr-defined]
    _ORIGINAL_LAUNCH.append(original)
    prep._launch = _launch


def uninstall() -> None:
    """Put the preparation's own ``_launch`` back (tests)."""
    from . import cuda_physics_prep_v841 as prep

    if _ORIGINAL_LAUNCH:
        prep._launch = _ORIGINAL_LAUNCH.pop()
    _VERIFIED.clear()


__all__ = ["install", "uninstall", "reconstruct_winds_w5", "WINDS_W5_MODULE_KEY", "STATS"]
