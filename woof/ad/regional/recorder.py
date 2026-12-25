# SPDX-License-Identifier: Apache-2.0
"""The regional engine's step recorder: every kernel launch and named seam of a window.

The forward that is recorded is the engine's own: each kernel runs as the
engine launched it, and the recorder only reads its arguments before and
after (through ``woof.core.launch_observer``) and the arrays the named seams
move (through ``woof.core.ad_seams``).  For each launch it keeps a float64
gradient buffer per array and a closure that runs the kernel's adjoint; the
reverse sweep runs the closures last in, first out.

Adjoint kernels run in float64 over the float32 forward (``AD_REAL=double``),
so they linearise a float64 evaluation of each float32 kernel at the inputs
the engine really used.  With ``precision="f32"`` (``woof.ad.regional.precision``;
experimental, opt-in) the gradient buffers and the adjoint kernels are float32
instead, except the kernels that module names.

A kernel with no adjoint handler stops the window, naming the kernel
(:class:`RefusedKernel`): nothing is run forward without its derivative.
"""
from __future__ import annotations

import functools
import os
import sys
import types
from typing import Callable

import numpy as np

from woof.ad.regional import precision as _precision
from woof.ad.regional.suite import RADIATION_CALL_PREFIX, no_handler_message

try:  # the recorder runs on a card; its tables are read without one
    import cupy as cp
except ImportError:  # pragma: no cover - CPU-only installs
    cp = None

__all__ = ["Recorder", "RefusedKernel", "det_sum_axis", "POINTER_TABLE_KERNELS",
           "DEFAULT_OUT_INDICES", "PASSIVE_KERNELS"]


class RefusedKernel(RuntimeError):
    """A kernel or option the regional adjoint does not differentiate."""


class _TapeCopy:
    """One recorded launch input: on the card while a later launch may share it, then on the host.

    The reverse sweep reads it back (:meth:`device`) only when its launch's
    adjoint runs, so the card holds one launch's recorded inputs at a time
    instead of the whole window's.  The bytes are moved, never converted: a
    copy brought back is the copy that was taken, with its shape, dtype and
    strides, so the gradient is the same to the byte with or without spilling.
    """

    __slots__ = ("dev", "host", "shape", "dtype", "strides", "nbytes")

    def __init__(self, dev):
        self.dev = dev
        self.host = None
        self.shape, self.dtype, self.strides = dev.shape, dev.dtype, dev.strides
        self.nbytes = int(dev.nbytes)

    def spillable(self) -> bool:
        d = self.dev
        return (d is not None and d.base is None and d.size > 0
                and (d.flags.c_contiguous or d.flags.f_contiguous))

    def spill(self, pinned: bool) -> int:
        """Move the bytes to host memory; the number of bytes moved (0 if kept on the card)."""
        if not self.spillable():
            return 0
        if pinned:
            import cupyx
            host = cupyx.empty_pinned((self.nbytes,), dtype=np.uint8)
        else:
            host = np.empty(self.nbytes, dtype=np.uint8)
        cp.cuda.runtime.memcpy(int(host.ctypes.data), int(self.dev.data.ptr), self.nbytes,
                               cp.cuda.runtime.memcpyDeviceToHost)
        self.host, self.dev = host, None
        return self.nbytes

    def device(self):
        """The recorded array on the card (read back from the host if it was spilled)."""
        if self.dev is not None:
            return self.dev
        mem = cp.cuda.alloc(self.nbytes)
        cp.cuda.runtime.memcpy(int(mem.ptr), int(self.host.ctypes.data), self.nbytes,
                               cp.cuda.runtime.memcpyHostToDevice)
        return cp.ndarray(self.shape, dtype=self.dtype, memptr=mem, strides=self.strides)


class _Ref:
    """A recorded float array: its buffer id, shape, strides and element offset (no device memory)."""

    __slots__ = ("bid", "shape", "strides", "itemsize", "elem_off", "full", "c_contig")

    def __init__(self, bid, shape, strides, itemsize, elem_off, full, c_contig=False):
        self.bid, self.shape, self.strides = bid, tuple(shape), tuple(strides)
        self.itemsize, self.elem_off, self.full = int(itemsize), int(elem_off), bool(full)
        self.c_contig = bool(c_contig)

    def key(self):
        return (self.bid, self.elem_off, self.shape, self.strides)


class _ShapeOnly:
    """An argument whose old bytes no handler reads: its shape, dtype and size only."""

    __slots__ = ("shape", "dtype", "size", "ndim", "nbytes")

    def __init__(self, a):
        self.shape, self.dtype = a.shape, a.dtype
        self.size, self.ndim, self.nbytes = int(a.size), int(a.ndim), int(a.nbytes)


def _materialize(saved, memo: dict):
    """The launch arguments a handler reads, with every recorded copy on the card."""
    out = []
    for x in saved:
        if isinstance(x, _TapeCopy):
            d = memo.get(id(x))
            if d is None:
                d = memo[id(x)] = x.device()
            out.append(d)
        else:
            out.append(x)
    return tuple(out)


# Kernels that move words through a device table of pointers.
POINTER_TABLE_KERNELS = frozenset({"rk_copy_words", "rk_zero_words", "glue_add_arrays", "mp_ring_copy"})

# Output argument indices of every kernel of the suite that writes its outputs.
# Each is listed so that a write of the bytes a buffer already held still counts
# as a write: otherwise the buffer's old cotangent would be carried past the
# kernel to whatever wrote it before (pooled scratch buffers often hold equal
# bytes, for example zero fluxes of an absent species).  Kernels whose outputs
# depend on their arguments are in _argument_outputs.
DEFAULT_OUT_INDICES: dict[str, set[int]] = {
    "add_held_heating": {0},
    "average_mass_faces": {1},
    "calc_coefs": {3, 4, 5, 6},
    "calc_cq": {7, 8, 9},
    "calc_p_alpha": {29, 30, 31},
    "coriolis_curvature": {19, 20, 21},
    "couple_faces": {4, 5},
    "diff6": {1},
    "diff6_seam_u": {1},
    "diff6_seam_v": {1},
    "finalize_state_field": {0},
    "glue_total_theta": {2},
    "install_mu_boundary": {0, 1},
    "noah_rain_clear": {0, 1},
    "set_surface_w": {4},
    "slow_buoyancy": {0},
    "slow_geopotential": {0},
    "slow_pgf": {0, 1},
    "small_step_finish_column": {0, 1, 2, 3},
    "small_step_finish_uv": {0, 1},
    "small_step_init_column": {0, 1, 2, 3, 4, 5, 6},
    "small_step_init_uv": {0, 1},
    "state_specified_relaxation": {0},
    "w_damp": {0},
    "wrf_smag2d_km": {27, 28},
    "wrf_smag_deform": {22, 23, 24},
    "wrf_smag_flux_s": {27, 28},
    "wrf_smag_hd_s": {24},
    "wrf_smag_hd_u": {25},
    "wrf_smag_hd_v": {25},
    "wrf_smag_hd_w": {23},
    "wrf_smag_km_bc": {0, 1},
    "zero_sumflux": {0, 1, 2},
    "flux_div_scalar": {4},
    "flux_div_u": {4},
    "flux_div_v": {4},
    "flux_div_w": {4},
    "acoustic_uv_substep": {0, 1, 4},
    "advance_mu_th": {5, 6, 8, 12, 13, 15, 17},
    "advance_mu_th_msf": {5, 6, 8, 12, 13, 15, 17},
    "advance_w_phi": {0, 1, 34, 35},
    "advance_w_phi_msf": {0, 1, 35, 36},
    "advance_frame_phi_w_ring": {0, 1, 2, 3},
    "accumulate_sumflux": {0, 1, 2},
    "finish_sumflux": {0, 1, 2},
    "pd_fluxes": {15, 16, 17, 18, 19, 20},
    "pd_renorm_apply": {15},
    "rrtmgp_append_lw_profile": {10, 11, 12, 13, 14},
    "rrtmgp_append_profile_fp32": {10, 11, 12, 13, 14},
    "rrtmgp_clear_upper_layers": {5, 6, 7, 8, 9},
    "rrtmgp_solver_temperatures": {2, 3},
    "rrtmgp_interpolation_prepass": {8, 9},
    "rrtmgp_gas_vmr_fill": {4},
    "rrtmgp_cloud_optics": {10, 11, 12},
    "rrtmgp_lw_noscat_pair": {6, 7, 8, 9},
    "rrtmgp_store_model_flux_pair": {3, 4},
    "rrtmgp_prepare_sw_inputs": {3, 4, 5},
    "rrtmgp_prepare_sw_inputs_fp64": {3, 4, 5},
    "rrtmgp_sw_2stream_pair": {6, 7, 8, 9, 10},
    "sfclay_column": set(range(12, 46)),
    "noah_forcing": {10, 11, 12, 13, 14, 15, 16},
    "noah_column": {14} | set(range(24, 56)),
    "noah_sfcdiags": {8, 9, 10},
    "ysu_column": {23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 36, 37},
    "thompson_adapter_prepare": {4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19},
    # micro_columns (9) is a 0/1 flag the kernel sets: listed so that the adjoint always takes
    # its write as a write (the derivative of a flag is zero), whatever bytes it held before.
    "thompson_adapter_entry": {8, 9},
    "thompson_frozen_vapor_cloud_network": {0, 1, 2, 3, 4, 5, 6, 8, 9, 37, 38},
    "thompson_warm_frozen_source_network": {0, 1, 2, 3, 4, 5, 6, 7, 8, 10},
    "thompson_cloud_saturation_adjust_with_presence": {0, 2, 3, 4, 5, 6, 7},
    "thompson_rain_evaporation_with_density_history_and_presence": {0, 1, 2, 4, 5},
    "thompson_cloud_sediment_levels_64_with_density_and_masks": {0},
    "thompson_ice_sediment_levels_64_with_density": {0, 1, 7, 8, 9, 10},
    "thompson_snow_sediment_levels_64_with_rain_profile_and_presence": {0, 12, 13, 14, 15},
    "thompson_graupel_sediment_levels_64_with_density_and_column_mask_and_shadow": {0, 6, 7, 8, 9, 11},
    "thompson_rain_sediment_levels_64_with_presence": {0, 1, 7, 8},
    "thompson_final_phase_cleanup_with_columns": {0, 1, 2, 3, 5},
    "thompson_classic_graupel_number_finalize": {0, 4},
    "thompson_effective_radius": {7, 8, 9},
    "thompson_negative_vapour_fill": {0},
    "thompson_adapter_finish": {2, 3, 4, 8},
    "edge_outflow_weight": {13},
    "edge_outflow_columns": {9, 10, 11, 12, 13, 14, 15, 16},
    "edge_wind_shape": {14},
    "edge_outflow_wind": {6, 7},
    "edge_outflow_scalar": {6, 7},
    "edge_outflow_corner": {0, 1, 2, 3, 4, 5, 6, 7},
}

# Kernels with no float derivative: checks, integer masks and geometry, the
# McICA overlap draw (held at the forward's draw), solar geometry, and the
# hail diagnostics (no prognostic output).  ``noah_seaice_column`` is passive
# only where no point is sea ice: a case with sea ice is refused before the
# window starts (``woof.ad.regional.suite``).
PASSIVE_KERNELS = frozenset({
    "rrtmgp_validate_call",
    "ysu_validate_outputs",
    "microphysics_validate_outputs",
    "thompson_adapter_masks",
    "thompson_hydrometeor_column_mask",
    "rls_radconst",
    "rls_calc_coszen_hrang",
    "rrtmgp_mcica_maxran",
    "noah_seaice_column",
    "hail_prepare",
    "hail_duration",
    "hail_psd",
    "hail_psd_moments",
    "hailcast_columns_wrf39",
})

#: The float outputs each passive kernel writes.  Outside a per-kernel capture a passive launch is
#: not recorded at all (no copies, no byte comparison): it only counts as a write of these
#: buffers, so that no later launch shares an input copy taken before it (``_input_copy``).
_PASSIVE_KERNEL_OUTS: dict[str, frozenset[int]] = {
    "rrtmgp_validate_call": frozenset(),
    "ysu_validate_outputs": frozenset(),
    "microphysics_validate_outputs": frozenset(),
    "thompson_adapter_masks": frozenset({3, 4}),
    "thompson_hydrometeor_column_mask": frozenset({1}),
    "rls_radconst": frozenset(),
    "rls_calc_coszen_hrang": frozenset({2, 3}),
    "rrtmgp_mcica_maxran": frozenset({2}),
    "noah_seaice_column": frozenset(range(12, 34)),
    "hail_prepare": frozenset({7, 8, 9, 10}),
    "hail_duration": frozenset({3}),
    "hail_psd": frozenset({7, 8, 9, 10}),
    "hail_psd_moments": frozenset({8, 9, 10, 11}),
    # 13-21: the five embryos, maximum, mean, sd and run maximum it writes (11-12, terrain and
    # duration, are read only and stay listed); 25: the stone model's column workspace
    # (woof.core.hail), scratch it overwrites.  The set read 11-15 alone, so a later launch could
    # share a copy of HAILCAST_DHAIL4..RUNMAX taken before HAILCAST wrote them.
    "hailcast_columns_wrf39": frozenset({11, 12, *range(13, 22), 25}),
}

#: Kernels whose outputs _argument_outputs gives in full: their outputs are not looked for by
#: comparing bytes after the launch (a device synchronisation per argument).
_KNOWN_ARG_OUT_KERNELS = frozenset({"flow_dependent_batch", "couple_mass_rates", "rrtmgp_gas_optics"})

#: Handler modules whose adjoints are given plain zero-filled ``grads_in`` buffers (added into the
#: registry after the handler) instead of the registry's own gradient views (``_DirectGradMap``):
#: the large-eddy family's stabiliser wrappers pop and replace entries of ``grads_in``.
_PLAIN_GRADS_MODULES = ("woof.ad.regional.families.les",)


def _argument_outputs(func_name: str, kargs) -> set[int]:
    """Outputs that depend on a launch's own arguments (written whatever their old bytes)."""
    if func_name == "flow_dependent_batch" and len(kargs) > 11:
        return set(range(int(kargs[11])))
    if func_name == "couple_mass_rates" and len(kargs) > 24:
        nslot, wanted, momentum = int(kargs[18]), int(kargs[17]), int(kargs[24])
        out = {10 + s for s in range(nslot) if (wanted >> s) & 1}
        if momentum:
            out |= {22, 23}
        return out
    if func_name == "rrtmgp_gas_optics" and len(kargs) > 45:
        return {32, 33} if int(kargs[45]) else {32}
    if func_name == "wrf_smag_surface_heat_const" and len(kargs) > 24:
        # hfx (23) is written only with write_hfx (24); without a surface scheme the engine passes another
        # state array there (mup0) as a placeholder, whose cotangent must not be taken
        return {23} if int(kargs[24]) else set()
    return set()


#: Outputs whose bytes before the launch no adjoint handler reads (the handler takes only the
#: inputs, the output's cotangent and its shape), so the recorder takes no copy of them.  They
#: are all listed in DEFAULT_OUT_INDICES or _argument_outputs, so the write is still taken as a
#: write; ysu_column's workspace (43) is scratch whose size alone the handler reads.  The gas
#: optics cubes are the largest arrays a radiation step records; the advection, diffusion,
#: boundary and YSU outputs are the commonest launches of a step.
_UNREAD_OUTPUTS: dict[str, frozenset[int]] = {
    "rrtmgp_cloud_optics": frozenset({10, 11, 12}),
    "rrtmgp_lw_noscat_pair": frozenset({6, 7, 8, 9}),
    "rrtmgp_sw_2stream_pair": frozenset({6, 7, 8, 9, 10}),
    "flux_div_scalar": frozenset({4}),
    "flux_div_u": frozenset({4}),
    "flux_div_v": frozenset({4}),
    "flux_div_w": frozenset({4}),
    "pd_fluxes": frozenset({15, 16, 17, 18, 19, 20}),
    "pd_renorm_apply": frozenset({15}),
    "wrf_smag_flux_s": frozenset({27, 28}),
    "wrf_smag_hd_s": frozenset({24}),
    "wrf_smag_hd_u": frozenset({25}),
    "wrf_smag_hd_v": frozenset({25}),
    "wrf_smag_hd_w": frozenset({23}),
    "wrf_smag_deform": frozenset({22, 23, 24}),
    "wrf_smag2d_km": frozenset({27, 28}),
    "diff6": frozenset({1}),
    "diff6_seam_u": frozenset({1}),
    "diff6_seam_v": frozenset({1}),
    "state_specified_relaxation": frozenset({0}),
    "ysu_column": frozenset({23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 36, 37, 43}),
    "edge_outflow_weight": frozenset({13}),
    "edge_outflow_columns": frozenset({9, 10, 11, 12, 13, 14, 15, 16}),
    "edge_wind_shape": frozenset({14}),
    "edge_outflow_wind": frozenset({6, 7}),
    "edge_outflow_scalar": frozenset({6, 7}),
    "edge_outflow_corner": frozenset(range(8)),            # linear in the tables: the sizes alone are read
    # HAILCAST's column workspace (25) is scratch its pass-through adjoint never reads.
    "hailcast_columns_wrf39": frozenset({25}),
}

#: Elementwise kernels whose outputs' old bytes their adjoint does not read (no copy taken).
_UNREAD_ELEMENTWISE_OUTPUTS: frozenset[str] = frozenset({
    "gpuwm_update_scalar",
    "gpuwm_couple_momentum",
    "gpuwm_pd_fold_sources_1",
    "gpuwm_pd_fold_sources_2",
    "gpuwm_pd_fold_sources_3",
    "gpuwm_phy_prep_mass_qv_qc_qr_qi_qs_qg",
    "gpuwm_phy_prep_column",
    "gpuwm_omega_column_scan",
    "gpuwm_compose_pbl_radiation_cumulus",
})


def _unread_outputs(func_name: str, kargs) -> frozenset:
    if func_name == "rrtmgp_gas_optics" and len(kargs) > 45:
        return frozenset({32, 33}) if int(kargs[45]) else frozenset({32})
    return _UNREAD_OUTPUTS.get(func_name, frozenset())


def _c_contig_strides(shape, itemsize: int) -> tuple:
    out, acc = [], int(itemsize)
    for s in reversed(tuple(shape)):
        out.append(acc)
        acc *= max(int(s), 1)
    return tuple(reversed(out))


class _DirectGradMap(dict):
    """A launch adjoint's ``grads_in``: each input's own gradient buffer, written in place.

    An input whose buffer no other argument of the launch shares, and whose gradient view is
    C-contiguous, is handed the registry's own view of its buffer (``Recorder._gview``)
    the first time the handler asks for it, so the handler's ``+=`` lands in the registry
    directly, with no zero-filled temporary and no add after the handler.  Any other input,
    and any entry the handler replaces, gets a zero-filled buffer added in by :meth:`flush`.
    Every handler of the families it serves accumulates into ``grads_in`` (none assigns to
    an entry it was handed); the large-eddy family's handlers get a plain dict instead
    (``_PLAIN_GRADS_MODULES``).  Inputs whose buffers are static grid arrays
    (``Recorder.set_const_roots``) are left out: their gradients reach nothing.
    """

    __slots__ = ("_rec", "_live", "_direct_ok", "_direct_used", "_fallback")

    def __init__(self, rec, live: dict):
        super().__init__()
        self._rec = rec
        const = rec._const_bids
        if const:
            live = {idx: r for idx, r in live.items() if r.bid not in const}
        self._live = live
        count: dict[int, int] = {}
        for r in live.values():
            count[r.bid] = count.get(r.bid, 0) + 1
        self._direct_ok = {idx for idx, r in live.items() if count[r.bid] == 1 and r.c_contig}
        self._direct_used: dict = {}
        self._fallback: dict = {}

    def __contains__(self, idx):
        return idx in self._live or idx in self._fallback

    def _resolve(self, idx):
        g = self._fallback.get(idx)
        if g is not None:
            return g
        g = self._direct_used.get(idx)
        if g is not None:
            return g
        r = self._live.get(idx)
        if r is None:
            return None
        if idx in self._direct_ok:
            g = self._direct_used[idx] = self._rec._gview(r)
            return g
        g = self._fallback[idx] = cp.zeros(r.shape, dtype=self._rec.grad_dtype)
        return g

    def __getitem__(self, idx):
        val = self._resolve(idx)
        if val is None:
            raise KeyError(idx)
        return val

    def get(self, idx, default=None):
        val = self._resolve(idx)
        return default if val is None else val

    def __setitem__(self, idx, val):
        if idx in self._direct_used and val is self._direct_used[idx]:
            return
        if idx in self._direct_used:
            raise RuntimeError("an adjoint handler replaced the gradient buffer it was handed "
                               f"(argument {idx}); its family must take plain grads_in (_PLAIN_GRADS_MODULES)")
        self._fallback[idx] = val

    def flush(self):
        for idx, g in self._fallback.items():
            if g is not None and idx in self._live:
                self._rec.add_grad(self._live[idx], g)


class _Buffers:
    """The two things :class:`_DirectGradMap` asks of a recorder, over buffers that are already there."""

    _const_bids = frozenset()

    def __init__(self, buffers: dict):
        self._buffers = buffers
        self.grad_dtype = next(iter(buffers.values())).dtype if buffers else None

    def _gview(self, r):
        return self._buffers[r.bid]


def gradient_map(handler, buffers: dict):
    """What a window hands ``handler`` as ``grads_in``, over ``buffers`` (argument index -> its zero-filled gradient).

    THE BREAKAGE THIS PREVENTS: the per-kernel dot test handed every handler a plain dict that held all its entries, and a
    window hands a map whose entries appear when they are asked for.  A handler that copied the map (``--trace-ice`` as first
    written) lost the gradient of every other input in a window, 0.05 for the forecast's 15.4, and passed the dot test.
    """
    if getattr(handler, "__module__", "").startswith(_PLAIN_GRADS_MODULES):
        return buffers
    live = {i: types.SimpleNamespace(bid=i, c_contig=True, shape=b.shape) for i, b in buffers.items()}
    return _DirectGradMap(_Buffers(buffers), live)


_DET_SUM_SRC = r"""
extern "C" __global__ void det_sum_f64(const double* __restrict__ inp, double* __restrict__ out,
                                       int outer, int reduce_n, int inner)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outer * inner;
    if (idx >= total) return;
    int o = idx / inner;
    int i = idx - o * inner;
    const double* base = inp + (long long)o * reduce_n * inner + i;
    double acc = 0.0;
    for (int r = 0; r < reduce_n; ++r) acc += base[(long long)r * inner];
    out[idx] = acc;
}
"""

#: The float32 sum: the same fixed order, each addition's rounding error carried in a second word
#: (Knuth's two-sum, no fused multiply-add), so a long sum loses no more than its last rounding.
_DET_SUM_F32_SRC = r"""
extern "C" __global__ void det_sum_f32(const float* __restrict__ inp, float* __restrict__ out,
                                       int outer, int reduce_n, int inner)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outer * inner;
    if (idx >= total) return;
    int o = idx / inner;
    int i = idx - o * inner;
    const float* base = inp + (long long)o * reduce_n * inner + i;
    float acc = 0.0f, err = 0.0f;
    for (int r = 0; r < reduce_n; ++r) {
        float x = base[(long long)r * inner];
        float s = __fadd_rn(acc, x);
        float bb = __fsub_rn(s, acc);
        err = __fadd_rn(err, __fadd_rn(__fsub_rn(acc, __fsub_rn(s, bb)), __fsub_rn(x, bb)));
        acc = s;
    }
    out[idx] = __fadd_rn(acc, err);
}
"""


_DET_SUM_KERNELS: dict = {}


def _det_sum_kernel(single: bool):
    name = "det_sum_f32" if single else "det_sum_f64"
    fn = _DET_SUM_KERNELS.get(name)
    if fn is None:
        from woof.certify.kernel_manifest import record_module
        src = _DET_SUM_F32_SRC if single else _DET_SUM_SRC
        mod = cp.RawModule(code=src, options=())
        mod.compile()
        record_module("woof.ad.regional:det_sum" + (":f32" if single else ""), source=src, options=(), module=mod)
        fn = _DET_SUM_KERNELS[name] = mod.get_function(name)
    return fn


def det_sum_axis(arr: cp.ndarray, axis: int, keepdims: bool = False) -> cp.ndarray:
    """Sum along one axis in a fixed order (one thread per output, no atomics).

    The sum is float64, or float32 of a float32 array while the derivative runs
    in single precision (``woof.ad.regional.precision``).
    """
    dtype = _precision.W.dtype
    a = cp.ascontiguousarray(arr.astype(dtype, copy=False))
    ax = axis if axis >= 0 else a.ndim + axis
    outer = 1
    for s in a.shape[:ax]:
        outer *= s
    reduce_n = a.shape[ax]
    inner = 1
    for s in a.shape[ax + 1:]:
        inner *= s
    out_shape = (tuple(1 if i == ax else s for i, s in enumerate(a.shape)) if keepdims
                 else a.shape[:ax] + a.shape[ax + 1:])
    if outer * inner == 0:
        return cp.zeros(out_shape, dtype=dtype)
    out = cp.empty(outer * inner, dtype=dtype)
    total = outer * inner
    _det_sum_kernel(dtype == np.float32)(((total + 255) // 256,), (256,),
                                         (a, out, np.int32(outer), np.int32(reduce_n), np.int32(inner)))
    return out.reshape(out_shape)


def _root_array(a: cp.ndarray) -> cp.ndarray:
    r = a
    while isinstance(r.base, cp.ndarray):
        r = r.base
    return r


def _module_name(module_key: str) -> str:
    """'woof.core.kernels:acoustic' -> 'acoustic'; 'woof.core.noah_forcing' -> 'noah_forcing'."""
    key = module_key.split(":", 1)[1] if ":" in module_key else module_key.rsplit(".", 1)[-1]
    return key.split("+", 1)[0]


# Module-qualified output-only launches.  Keep the arity and every writable
# pointer together.  A new signature or a live output must fail closed.
DIAGNOSTIC_OUTPUTS = {
    "gsd_diagnostics::gsd_prepare": (22, (13, 14, 15, 16, 17)),
    "gsd_diagnostics::gsd_columns": (58, tuple(range(28, 51))),
    "gsd_diagnostics::gsd_lightning3": (6, (2,)),
    "gsd_diagnostics::gsd_reflectivity": (12, (0, 5, 6, 7)),
    "gsd_diagnostics::gsd_hail_probe": (3, (1,)),
    "gsd_helicity::gsd_vorticity": (20, (16,)),
    "gsd_helicity::gsd_uh_columns": (13, (6, 7)),
    "gsd_helicity::gsd_uh_fold": (8, (2, 3)),
    "gsd_helicity::gsd_vorticity_fold": (12, (5, 6, 7)),
    "uh_diag::uh_columns": (23, (18, 19)),
    "uh_diag::uh_smooth_max": (7, (2,)),
    "output_diagnostics::precipitation_buckets": (11, (5, 6, 7, 8)),
    "output_diagnostics::native_precipitation_buckets": (14, (5, 6, 7, 8)),
    "refl::refl10cm_morrison_column": (20, (16,)),
    "refl::refl10cm_thompson_column": (18, (14,)),
    "refl::refl10cm_kessler_cell": (6, (4,)),
    "refl::refl10cm_wsm6_column": (18, (14,)),
    "nssl2_diagnostics::nssl2_radardd02": (17, (14,)),
    "nssl2_diagnostics_default::nssl2_radardd02": (17, (14,)),
    "lin_refl::refl10cm_lin_column": (18, (14,)),
    "gsfcgce_refl::gsfcgce_refl_column": (30, (26,)),
    "wdm6_refl::refl10cm_wdm6_column": (14, (10,)),
    "morrison_aero_refl::refl10cm_morrison_aero_column": (20, (16,)),
    "nwp_windows::nwp_windows": (20, (10,)),
    "nwp_windows::nwp_window_resident": (31, tuple(range(12, 21))),
    "nwp_windows::nwp_prepare": (13, (7, 8, 9)),
    "nwp_windows::nwp_prepare_resident": (15, (9, 10, 11)),
    "nwp_hail::nwp_hail": (28, (8, 9)),
    "lightning::lightning_levels": (10, (9,)),
    "lightning::lightning_patch": (15, (14,)),
    "lightning::lightning_columns": (43, (37, 38, 39, 40, 41, 42)),
}


class Recorder:
    """Records a window of engine steps and runs its adjoint.

    ``active`` is set by the session for the steps being recorded.  The
    recorder is the launch observer (``__call__``) and holds the gradient
    registry the seam handlers and kernel handlers write into.
    """

    def __init__(self, handlers: dict[str, Callable], out_indices: dict[str, set[int]] | None = None):
        self.handlers = handlers
        #: the arithmetic of this window's gradients ("f64", or "f32": woof.ad.regional.precision), set by the
        #: session before it records; every gradient buffer has it
        self.precision = "f64"
        self.out_indices = dict(DEFAULT_OUT_INDICES)
        if out_indices:
            self.out_indices.update(out_indices)
        self._root_by_ptr: dict[int, cp.ndarray] = {}
        self._aliases: dict[int, list] = {}
        self._bid_by_ptr: dict[int, int] = {}
        self._size_by_bid: dict[int, int] = {}
        self._f32_by_bid: dict[int, bool] = {}
        self._state_bids: set[int] = set()
        self._grad_by_id: dict[int, cp.ndarray] = {}
        self._ptr_ranges: list[tuple[int, int, int, int]] = []
        self._next_bid = 1
        self._origin: dict[int, str] = {}
        self._cur_func = "state"
        self.reverse_profile: dict = {}
        #: with ``precision="f32"``: launches whose adjoint ran in double (precision.DOUBLE_ONLY), by kernel
        self.double_launches: dict[str, int] = {}
        self._sweep_blocked = False
        self.swept_roots = 0
        self.table_ptrs_deferred = 0
        self._recorded_launches = 0
        self._ops: list[tuple[str, Callable[[], None]]] = []
        self._pending: list = []
        self.kernel_counts: dict[str, int] = {}
        #: launches of radiation-call kernels seen, recorded or not (``suite.RADIATION_CALL_PREFIX``)
        self.radiation_launches = 0
        self.active = False
        self._in_hook = False
        self.whole_transpose_depth = 0
        self.covered_launches: dict[str, int] = {}
        #: when True, the first launch of each kernel is kept (inputs before the
        #: launch, the output indices) for the per-kernel dot test (G2)
        self.capture = False
        self.captures: dict[str, dict] = {}
        #: keep the captured arguments in host memory (``gates.on_card`` brings a kernel's back when it is checked):
        #: all of a 192 x 192 x 50 step's kernels at once took 24 GB of the card
        self.capture_on_host = False
        self._launched: dict[str, object] = {}
        #: a launch input whose bytes equal the copy kept for the same buffer at an earlier
        #: launch of this recording shares that copy instead of taking another.  Read-only
        #: fields (base state, coefficients, reference momenta, map factors) are otherwise
        #: copied at every acoustic substep: on a real 200 x 200 x 49 step the recording held
        #: 22.1 GB with a copy per launch and 11.3 GB shared, and the gradient was the same to
        #: the byte.  WOOF_AD_REGIONAL_SHARE_INPUTS=0 takes a copy per launch.
        import os
        self.share_unchanged_inputs = os.environ.get("WOOF_AD_REGIONAL_SHARE_INPUTS", "1") != "0"
        self._kept: dict[tuple, _TapeCopy] = {}
        #: Whether a buffer changed since its copy was kept is known without reading it: every write
        #: the recorder sees (a recorded or held launch's outputs, a passive kernel's, a pointer-table
        #: row's target, a seam's copies, and every array a seam is handed or returns, since a seam
        #: may write those with array operations no launch observer sees, ``mark_reachable``) counts
        #: one more version of the buffer's id, and a copy is shared only while
        #: its buffer is at the version it was copied at.  No device synchronisation per input.
        #: WOOF_AD_REGIONAL_RECORD_VERIFY=1 also compares the bytes of every share, and of every
        #: argument of a launch with listed outputs, and counts what the versions or the lists missed
        #: (``tape_info``: ``verify_stale_shares``, ``verify_unlisted_writes``; the recording then
        #: takes the bytes' answer).
        self._write_ver: dict[int, int] = {}
        self._kept_ver: dict[tuple, int] = {}
        self.record_verify = os.environ.get("WOOF_AD_REGIONAL_RECORD_VERIFY", "0") == "1"
        self.verify_stale_shares: dict[str, int] = {}
        self.verify_unlisted_writes: dict[str, int] = {}
        #: (verify only) copies taken after a counted write whose bytes equal the kept copy: shares a
        #: byte comparison would have made and the version count does not
        self.verify_repeated_copies: dict[str, int] = {}
        #: buffer ids of the static grid arrays (map factors, base state, vertical coordinate): no
        #: launch adjoint is handed a gradient for them (``set_const_roots``)
        self._const_bids: set[int] = set()
        self.shared_input_bytes = 0
        #: kernel-name prefixes held by the session (``Adjoint(microphysics="held")``, ...).  A held
        #: launch is recorded as a hold: in the reverse sweep the gradient of each output it writes is
        #: set to zero (that output is held at its value), except an output that is a model-state field
        #: (``state_roots``), whose gradient passes unchanged (the launch's change to it is held, so its
        #: tangent is the identity).  Nothing of the launch's inputs is kept.
        self.held_prefixes: tuple[str, ...] = ()
        self.state_roots: set[int] = set()
        self.held_launches: dict[str, int] = {}
        #: inside a held call (``Adjoint(radiation="held")``: the radiation call, set by its seam) every
        #: launch, elementwise ones included, is recorded as a hold
        self.hold_radiation_calls = False
        self.held_block = 0
        #: Recorded inputs go to host memory once no later launch can share them (a newer copy
        #: of the same buffer was taken, or the card's budget for shareable copies,
        #: WOOF_AD_REGIONAL_TAPE_CARD_GB, is full), and come back one launch at a time in the
        #: reverse sweep.  The bytes are the same either way.  On a 400 x 400 x 49 radiation
        #: step the copies kept on the card ran the recording out of a 96 GB card at 99.0 GB.
        #: WOOF_AD_REGIONAL_SPILL=0 keeps every copy on the card (the earlier behaviour);
        #: WOOF_AD_REGIONAL_SPILL_PINNED=0 spills to pageable instead of pinned host memory.
        self.spill = os.environ.get("WOOF_AD_REGIONAL_SPILL", "1") != "0"
        self.spill_pinned = os.environ.get("WOOF_AD_REGIONAL_SPILL_PINNED", "1") != "0"
        self.tape_card_budget = int(float(os.environ.get("WOOF_AD_REGIONAL_TAPE_CARD_GB", "2")) * 1e9)
        self.spill_min_bytes = 1 << 16
        self.sweep_dead = os.environ.get("WOOF_AD_REGIONAL_SWEEP", "1") != "0"
        self.free_taken = self.sweep_dead
        self._kept_card_bytes = 0
        self._loose: list[_TapeCopy] = []
        self._reset_tape_counters()

    def _reset_tape_counters(self):
        #: bytes of input copies taken, by kernel (what the recording would hold with no spill)
        self.tape_bytes_by_kernel: dict[str, int] = {}
        self.tape_bytes = 0
        self.spilled_bytes = 0
        self.spilled_copies = 0
        #: largest card footprint seen at the end of a recording: buffers the recorder pins (the
        #: model state and every temporary a launch or seam named) and copies still on the card
        self.peak_pinned_bytes = 0
        self.peak_card_copy_bytes = 0
        self.swept_roots = 0
        self.table_ptrs_deferred = 0
        self.verify_stale_shares = {}
        self.verify_unlisted_writes = {}
        self.verify_repeated_copies = {}

    def note_recorded(self) -> None:
        """At the end of a recording: what the recorder holds on the card (for ``tape_info``)."""
        self.sweep()
        pinned = sum(int(r.nbytes) for r in self._root_by_ptr.values())
        card = self.tape_bytes - self.spilled_bytes
        self.peak_pinned_bytes = max(self.peak_pinned_bytes, pinned)
        self.peak_card_copy_bytes = max(self.peak_card_copy_bytes, card)

    def tape_info(self) -> dict:
        top = sorted(self.tape_bytes_by_kernel.items(), key=lambda kv: -kv[1])[:12]
        return {"tape_copy_bytes": int(self.tape_bytes), "tape_spilled_bytes": int(self.spilled_bytes),
                "pinned_buffer_bytes": int(self.peak_pinned_bytes), "swept_roots": int(self.swept_roots),
                "table_ptrs_deferred": int(self.table_ptrs_deferred),
                "tape_spilled_copies": int(self.spilled_copies), "shared_input_bytes": int(self.shared_input_bytes),
                "tape_bytes_by_kernel": {k: int(v) for k, v in top},
                **({"verify_stale_shares": dict(self.verify_stale_shares),
                    "verify_unlisted_writes": dict(self.verify_unlisted_writes),
                    "verify_repeated_copies": dict(self.verify_repeated_copies)} if self.record_verify else {})}

    @property
    def op_count(self) -> int:
        return len(self._ops)

    def close(self):
        self._kept.clear()
        self._kept_ver.clear()
        self._write_ver.clear()
        self._const_bids.clear()
        self.__dict__.pop("_inv_msf_cache", None)
        self._kept_card_bytes = 0
        self._loose.clear()
        self.shared_input_bytes = 0
        self._root_by_ptr.clear()
        self._aliases.clear()
        self._bid_by_ptr.clear()
        self._size_by_bid.clear()
        self._f32_by_bid.clear()
        self._state_bids.clear()
        self._grad_by_id.clear()
        self._origin.clear()
        self._cur_func = "state"
        self._ptr_ranges.clear()
        self._ops.clear()
        self._pending.clear()
        self._sweep_blocked = False

    # ------------------------------------------------------------------
    # gradient registry (one buffer per root array in the window's precision, views follow strides)
    #
    # Every root array a launch or seam names gets a buffer id the first time it is seen, and
    # its gradient is kept under that id.  The recorder holds the root itself only until the
    # engine lets go of it: a temporary that no one else references any more (by CPython's
    # reference count) is dropped from the table, so the card can reuse its memory, and a later
    # array at the same address gets a new id.  Recorded launches refer to buffers by id
    # (_Ref), never by address.  On a real 400 x 400 x 49 radiation step the temporaries the
    # recorder pinned held 46 GB of a 96 GB card.
    # WOOF_AD_REGIONAL_SWEEP=0 keeps every array alive to the end (the earlier behaviour).
    # ------------------------------------------------------------------
    def pin(self, arr):
        """Give the root of ``arr`` a buffer id (and keep it while the engine still holds it)."""
        if not isinstance(arr, cp.ndarray):
            return arr
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        bid = self._bid_by_ptr.get(rptr)
        if bid is None:
            bid = self._next_bid
            self._next_bid += 1
            self._origin[bid] = f"{self._cur_func}:{root.dtype.str}:{tuple(root.shape)}"
            self._bid_by_ptr[rptr] = bid
            self._root_by_ptr[rptr] = root
            self._size_by_bid[bid] = int(root.size)
            self._f32_by_bid[bid] = root.dtype == cp.float32
            if root.dtype in (cp.float32, cp.float64):
                self._ptr_ranges.append((rptr, rptr + int(root.nbytes), rptr, bid))
            return arr
        existing = self._root_by_ptr[rptr]
        if root is not existing:
            # another array object over the same address: kept too, so the id lives while either does
            if int(root.nbytes) > int(existing.nbytes):
                self._aliases.setdefault(rptr, []).append(existing)
                self._root_by_ptr[rptr] = root
                self._size_by_bid[bid] = int(root.size)
                self._f32_by_bid[bid] = root.dtype == cp.float32
                if root.dtype in (cp.float32, cp.float64):
                    self._ptr_ranges.append((rptr, rptr + int(root.nbytes), rptr, bid))
            else:
                al = self._aliases.setdefault(rptr, [])
                if not any(x is root for x in al):
                    al.append(root)
        return arr

    def sweep(self) -> int:
        """Drop the roots no one but the recorder holds (their ids stay with the recorded launches)."""
        if not self.sweep_dead or self._sweep_blocked:
            return 0
        dead = []
        for rptr in list(self._root_by_ptr):
            if self._bid_by_ptr[rptr] in self._state_bids:
                continue
            if sys.getrefcount(self._root_by_ptr[rptr]) > 2:
                continue
            al = self._aliases.get(rptr)
            if al and any(sys.getrefcount(al[i]) > 2 for i in range(len(al))):
                continue
            dead.append(rptr)
        if dead:
            gone = set()
            for rptr in dead:
                gone.add(self._bid_by_ptr.pop(rptr))
                self._root_by_ptr.pop(rptr)
                self._aliases.pop(rptr, None)
            self._ptr_ranges = [r for r in self._ptr_ranges if r[3] not in gone]
            self.swept_roots += len(dead)
        return len(dead)

    def register_state(self, state):
        """Pin every array of a DomainState, its scratch, and its physics driver."""
        def pin_state(a):
            self.pin(a)
            self._state_bids.add(self._bid_by_ptr[int(_root_array(a).data.ptr)])

        for val in vars(state).values():
            if isinstance(val, cp.ndarray):
                pin_state(val)
        if isinstance(getattr(state, "_scratch", None), dict):
            for val in state._scratch.values():
                if isinstance(val, cp.ndarray):
                    pin_state(val)
        if getattr(state, "physics", None) is not None:
            for val in vars(state.physics).values():
                if isinstance(val, cp.ndarray):
                    pin_state(val)
                elif isinstance(val, dict):
                    for v in val.values():
                        if isinstance(v, cp.ndarray):
                            pin_state(v)
                elif hasattr(val, "__dict__"):
                    for v in vars(val).values():
                        if isinstance(v, cp.ndarray):
                            pin_state(v)

    def ref(self, arr):
        """The buffer id, shape, strides and offset of float array ``arr`` (None otherwise)."""
        if isinstance(arr, _Ref):
            return arr
        if not isinstance(arr, cp.ndarray) or arr.dtype not in (cp.float32, cp.float64):
            return None
        self.pin(arr)
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        bid = self._bid_by_ptr[rptr]
        itemsize = arr.dtype.itemsize
        byte_off = int(arr.data.ptr) - rptr
        if byte_off % itemsize != 0:
            raise RuntimeError(f"unaligned float view offset {byte_off} for itemsize {itemsize}")
        elem_off = byte_off // itemsize
        canon = self._root_by_ptr[rptr]
        full = (elem_off == 0 and arr.flags.c_contiguous and arr.dtype == canon.dtype
                and int(arr.size) == self._size_by_bid[bid])
        c_contig = tuple(arr.strides) == _c_contig_strides(arr.shape, itemsize)
        return _Ref(bid, arr.shape, arr.strides, itemsize, elem_off, full, c_contig)

    # -- writes, for the version count of input sharing (``_input_copy``) ---------------------
    def mark_written(self, arr) -> None:
        """Count a write of ``arr``'s buffer (a buffer the recorder has not seen needs none)."""
        if not isinstance(arr, cp.ndarray):
            return
        bid = self._bid_by_ptr.get(int(_root_array(arr).data.ptr))
        if bid is not None:
            self._write_ver[bid] = self._write_ver.get(bid, 0) + 1

    def _mark_seam_arg(self, arr) -> None:
        # a static grid array (set_const_roots) handed to a seam is read, never written, within a window
        bid = self._bid_by_ptr.get(int(_root_array(arr).data.ptr))
        if bid is not None and bid not in self._const_bids:
            self._write_ver[bid] = self._write_ver.get(bid, 0) + 1

    def _mark_written_ptr(self, ptr: int) -> None:
        if ptr == 0:
            return
        for lo, hi, _rptr, bid in self._ptr_ranges:
            if lo <= ptr < hi:
                self._write_ver[bid] = self._write_ver.get(bid, 0) + 1
                return

    def mark_reachable(self, *objs) -> None:
        """Count a write of every array in ``objs``, and in the lists, tuples and dicts among them
        (one level): the arrays a seam was handed or returned, which it may have written (the static
        grid arrays excepted)."""
        if not self._kept:
            return
        for o in objs:
            if isinstance(o, cp.ndarray):
                self._mark_seam_arg(o)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    if isinstance(v, cp.ndarray):
                        self._mark_seam_arg(v)
            elif isinstance(o, dict):
                for v in o.values():
                    if isinstance(v, cp.ndarray):
                        self._mark_seam_arg(v)

    def has_dirty_grad(self, arr) -> bool:
        """Whether ``arr``'s buffer holds a gradient (one that holds none holds zero)."""
        if not isinstance(arr, cp.ndarray):
            return False
        bid = self._bid_by_ptr.get(int(_root_array(arr).data.ptr))
        return bid is not None and bid in self._grad_by_id

    def set_const_roots(self, ptrs) -> None:
        """The static grid arrays (by root address) whose gradients no launch adjoint is handed."""
        self._const_bids = {self._bid_by_ptr[p] for p in ptrs if p in self._bid_by_ptr}

    @property
    def grad_dtype(self) -> np.dtype:
        """The type of every gradient buffer of this window: float64, or float32 with ``precision="f32"``."""
        return np.dtype(np.float32) if self.precision == "f32" else np.dtype(np.float64)

    def _gview(self, r, create: bool = True):
        g_flat = self._grad_by_id.get(r.bid)
        if g_flat is None:
            if not create:
                return None
            g_flat = cp.zeros(self._size_by_bid[r.bid], dtype=self.grad_dtype)
            self._grad_by_id[r.bid] = g_flat
        size = g_flat.dtype.itemsize
        g_strides = tuple((st // r.itemsize) * size for st in r.strides)
        return cp.ndarray(shape=r.shape, dtype=g_flat.dtype, memptr=g_flat.data + r.elem_off * size,
                          strides=g_strides)

    def grad_view(self, arr):
        """The gradient of ``arr`` (``grad_dtype``), a view with the shape, strides and offset of ``arr``."""
        r = self.ref(arr)
        return None if r is None else self._gview(r)

    def grad_flat(self, root):
        """The flat gradient of a live root array, or None if it has none."""
        bid = self._bid_by_ptr.get(int(_root_array(root).data.ptr))
        return None if bid is None else self._grad_by_id.get(bid)

    def adopt_grad(self, root, g) -> bool:
        """Make flat ``g`` (``grad_dtype``) the gradient of live root array ``root`` without a copy, if
        ``root``'s buffer holds none yet (True) -- the gradient a checkpointed step carries back."""
        if g.dtype != self.grad_dtype or not g.flags.c_contiguous:
            return False
        r = self.ref(root)
        if r is None or r.bid in self._grad_by_id or int(g.size) != self._size_by_bid[r.bid] or not r.full:
            return False
        self._grad_by_id[r.bid] = g.reshape(-1)
        return True

    def _resolve_ptr(self, ptr: int, n_floats: int):
        if ptr == 0:
            return None
        for lo, hi, _rptr, bid in self._ptr_ranges:
            if lo <= ptr < hi:
                if not self._f32_by_bid.get(bid, False):
                    return None
                return (bid, (ptr - lo) // 4, n_floats)
        return None

    def _slice(self, info):
        bid, elem_off, n_floats = info
        g_flat = self._grad_by_id.get(bid)
        if g_flat is None:
            g_flat = cp.zeros(self._size_by_bid[bid], dtype=self.grad_dtype)
            self._grad_by_id[bid] = g_flat
        return g_flat[elem_off:elem_off + n_floats]

    def grad_slice_by_ptr(self, ptr: int, n_floats: int):
        """The gradient words of a float32 device pointer (pointer-table kernels)."""
        info = self._resolve_ptr(ptr, n_floats)
        return None if info is None else self._slice(info)

    def add_grad(self, arr, delta):
        """Add ``delta`` into the gradient of ``arr`` in a fixed order (broadcast views summed first)."""
        if delta is None:
            return
        r = self.ref(arr)
        if r is None:
            return
        d = delta.astype(self.grad_dtype, copy=False)
        if (self.free_taken and r.bid not in self._grad_by_id and r.bid not in self._state_bids
                and not bool(cp.any(d != 0.0).item())):
            # adding zeros (of either sign) to a buffer that holds none: +0.0 + 0 is +0.0, so
            # the buffer would come out as the +0.0 words a later read creates anyway
            return
        if any(st == 0 and sh > 1 for sh, st in zip(r.shape, r.strides)):
            while d.ndim > len(r.shape):
                d = det_sum_axis(d, axis=0, keepdims=False)
            shape = []
            for ax, (sh, st) in enumerate(zip(r.shape, r.strides)):
                if st == 0 and sh > 1:
                    if d.shape[ax] > 1:
                        d = det_sum_axis(d, axis=ax, keepdims=True)
                    shape.append(1)
                else:
                    shape.append(sh)
            r = _Ref(r.bid, tuple(shape), r.strides, r.itemsize, r.elem_off, False)
        gv = self._gview(r)
        if d.shape != gv.shape:
            while d.ndim > gv.ndim:
                d = det_sum_axis(d, axis=0, keepdims=False)
            for ax, (ds, gs) in enumerate(zip(d.shape, gv.shape)):
                if gs == 1 and ds > 1:
                    d = det_sum_axis(d, axis=ax, keepdims=True)
        gv += d

    def take_and_zero_grad(self, arr):
        """The current gradient of ``arr`` (a copy), leaving zero in its place.

        When ``arr`` is a whole buffer that is not model state, its gradient buffer is handed
        over instead of copied and zeroed, and a later read finds zeros again (a new buffer):
        the same numbers, and the card frees it as soon as the caller is done with it.
        """
        r = self.ref(arr)
        if r is None:
            return None
        if r.bid not in self._grad_by_id:
            # a buffer that holds no gradient holds zero: None says so without a buffer of zeros
            return None
        if r.full and self.free_taken and r.bid not in self._state_bids:
            return self._grad_by_id.pop(r.bid).reshape(r.shape)
        gv = self._gview(r)
        cot = cp.ascontiguousarray(gv.copy())
        gv[...] = 0.0
        if self.free_taken and r.bid not in self._state_bids:
            # a view taken out of a temporary: once every word of the whole buffer is +0.0 it is
            # released too (a later read finds the same +0.0 words in a new buffer)
            g_flat = self._grad_by_id.get(r.bid)
            if g_flat is not None and not bool(cp.any(
                    g_flat.view(cp.uint64 if g_flat.dtype.itemsize == 8 else cp.uint32) != 0).item()):
                del self._grad_by_id[r.bid]
        return cot

    # ------------------------------------------------------------------
    # the tape: reverse closures, last in, first out
    # ------------------------------------------------------------------
    def record_custom_op(self, name: str, bwd_fn: Callable[[], None]):
        self._ops.append((name, bwd_fn))

    def reverse(self, mark=None):
        """Pull the recorded window back.  ``mark`` is (a number of operations, a function called once after so many)."""
        # No launch is recorded after this: each copy now lives only as long as its launch's
        # reverse closure, so the card frees it once that closure has run.
        self._kept.clear()
        self._kept_card_bytes = 0
        self._loose.clear()
        prof = os.environ.get("WOOF_AD_REGIONAL_REVERSE_PROFILE", "0") == "1"
        n = 0
        self.reverse_profile = {"peak_grad_bytes": 0, "peak_at": None, "top": []}
        while self._ops:
            name, fn = self._ops.pop()
            try:
                fn()
            except BaseException:
                self._profile_grads(name, force=True)
                raise
            n += 1
            if mark is not None and n == mark[0]:
                mark[1]()
            if prof and n % 50 == 0:
                self._profile_grads(name)
        cp.cuda.Stream.null.synchronize()

    def _profile_grads(self, at: str, force: bool = False) -> None:
        """The gradient buffers alive in the reverse sweep: total, and the largest by origin."""
        total = sum(int(g.nbytes) for g in self._grad_by_id.values())
        rp = self.reverse_profile
        if total > rp["peak_grad_bytes"] or force:
            rp["peak_grad_bytes"] = max(total, rp["peak_grad_bytes"])
            rp["peak_at"] = at
            rp["grad_buffers"] = len(self._grad_by_id)
            rp["pool_used_bytes"] = int(cp.get_default_memory_pool().used_bytes())
            by_origin = {}
            for bid, g in self._grad_by_id.items():
                k = self._origin.get(bid, "?")
                by_origin[k] = by_origin.get(k, 0) + int(g.nbytes)
            rp["top"] = sorted(by_origin.items(), key=lambda kv: -kv[1])[:15]

    # ------------------------------------------------------------------
    # launch observer (woof.core.launch_observer)
    # ------------------------------------------------------------------
    def __call__(self, phase, kernel, args, kwargs):
        if phase == "before":
            if not self._in_hook and getattr(kernel, "name", "").startswith(RADIATION_CALL_PREFIX):
                self.radiation_launches += 1   # recorded or not: the session reads which steps called radiation
            if not self.active or self._in_hook:
                self._pending.append(None)
                return
            self._in_hook = True
            try:
                module = _module_name(getattr(kernel, "module_key", ""))
                name = f"{module}::{kernel.name}"
                if name in DIAGNOSTIC_OUTPUTS and name not in self.handlers and kernel.name not in self.handlers:
                    launch = args[2] if len(args) > 2 else kwargs.get("args", ())
                    pending = self._diagnostic(kernel.name, name, launch)
                else:
                    pending = self._before(kernel, args, kwargs)
                self._pending.append(pending)
            except BaseException:
                self._in_hook = False
                raise
            return
        pending = self._pending.pop()
        if pending is None:
            return
        try:
            if pending[0] == "diagnostic":
                _, name, outputs, guard = pending
                for output in outputs:
                    self.mark_written(output)
                self.record_custom_op(name, guard)
            else:
                self._after(pending)
        finally:
            self._in_hook = False

    def _diagnostic(self, func, name, launch):
        arity, indices = DIAGNOSTIC_OUTPUTS[name]
        if len(launch) != arity:
            raise RefusedKernel(f"{name} expected {arity} arguments, got {len(launch)}")
        self._cur_func = func
        self.kernel_counts[func] = self.kernel_counts.get(func, 0) + 1
        outputs = [launch[i] for i in indices]
        refs = {i: self.ref(launch[i]) for i in indices}
        # Integer health status and the optional packed pressure mask
        # have no real-valued tangent. Keep invalidating their write versions.
        for key, idx, dtype in (("lightning::lightning_columns", 42, cp.int32),
                                ("nwp_windows::nwp_prepare_resident", 10, cp.uint32)):
            if name == key and isinstance(launch[idx], cp.ndarray) and launch[idx].dtype == dtype:
                del refs[idx]
        if None in refs.values():
            raise RefusedKernel(f"{name} requires floating point output arrays")

        def guard():
            # No input snapshots or gradient allocations. Check the specific
            # view, including aliases and the in-place reflectivity update.
            for i, ref in refs.items():
                gradient = self._gview(ref, create=False)
                if gradient is not None and bool(gradient.any()):
                    raise RefusedKernel(
                        f"{name} output {i} has a live derivative. "
                        "A cost or state update using this diagnostic needs an adjoint."
                    )

        return ("diagnostic", name, outputs, guard)

    def _before(self, kernel, args, kwargs):
        func_name = kernel.name
        self._cur_func = func_name
        self.kernel_counts[func_name] = self.kernel_counts.get(func_name, 0) + 1
        if self.held_block and func_name not in POINTER_TABLE_KERNELS and func_name not in PASSIVE_KERNELS:
            if getattr(kernel, "module_key", "") == "elementwise":
                args_list = list(args)
                n_out = int(kernel.nout)
                outs = set(range(len(args_list) - n_out, len(args_list))) if len(args_list) > n_out else set()
                return ("held", func_name, args_list, outs, {})
            return self._before_held(func_name, _module_name(kernel.module_key), args, kwargs)
        if getattr(kernel, "module_key", "") == "elementwise":
            return self._before_elementwise(kernel, args, kwargs)
        mod_name = _module_name(kernel.module_key)
        if self.held_prefixes and func_name.startswith(self.held_prefixes) and func_name not in PASSIVE_KERNELS:
            return self._before_held(func_name, mod_name, args, kwargs)
        if self.whole_transpose_depth and kernel.module_key == "woof.core.ieee_module":
            self.covered_launches[func_name] = self.covered_launches.get(func_name, 0) + 1
            return ("passive",)
        if len(args) >= 3:
            grid, block, kargs = args[0], args[1], args[2]
        else:
            grid = kwargs.get("grid", args[0] if len(args) > 0 else None)
            block = kwargs.get("block", args[1] if len(args) > 1 else None)
            kargs = kwargs.get("args", args[2] if len(args) > 2 else ())
        kargs_list = list(kargs) if kargs is not None else []
        if func_name in POINTER_TABLE_KERNELS:
            return ("table", func_name, kargs_list)
        for a in kargs_list:
            if isinstance(a, cp.ndarray):
                self.pin(a)
        if func_name in PASSIVE_KERNELS and not self.capture:
            return ("passive_writes", kargs_list, _PASSIVE_KERNEL_OUTS.get(func_name, frozenset()))
        handler = self.handlers.get(f"{mod_name}::{func_name}") or self.handlers.get(func_name)
        if handler is None:
            if func_name in PASSIVE_KERNELS:
                return ("passive",)
            raise RefusedKernel(no_handler_message(mod_name, func_name))
        pre_copies = {}
        unread = () if self.capture else _unread_outputs(func_name, kargs_list)
        for idx, a in enumerate(kargs_list):
            if idx in unread:
                continue
            if isinstance(a, cp.ndarray) and a.dtype in (cp.float32, cp.float64):
                # Fortran-order float64 lookup tables keep their layout and are never written.
                if a.dtype == cp.float64 and a.flags.f_contiguous and not a.flags.c_contiguous:
                    continue
                pre_copies[idx] = self._input_copy(a, func_name, idx=idx)
        meta = {"module_name": mod_name, "func_name": func_name, "grid": grid, "block": block,
                "shared_mem": int(kwargs.get("shared_mem", 0))}
        if self.capture:
            self._launched[func_name] = kernel      # for the per-kernel checks, which launch it again
        return ("kernel", func_name, mod_name, handler, kargs_list, pre_copies, meta)

    def _before_held(self, func_name, mod_name, args, kwargs):
        kargs = args[2] if len(args) >= 3 else kwargs.get("args", args[2] if len(args) > 2 else ())
        kargs_list = list(kargs) if kargs is not None else []
        explicit = self.out_indices.get(f"{mod_name}::{func_name}") or self.out_indices.get(func_name)
        pre = {}
        if explicit is None:
            # no listed outputs: find them by comparing bytes (the copies are dropped after the launch).
            # Only a buffer a recorded operation has seen can need its gradient zeroed or its write
            # counted (_record_held): unseen temporaries and Fortran-order float64 tables need no copy.
            seen = self._bid_by_ptr
            pre = {idx: a.copy(order="K") for idx, a in enumerate(kargs_list)
                   if isinstance(a, cp.ndarray) and a.dtype in (cp.float32, cp.float64)
                   and not (a.dtype == cp.float64 and a.flags.f_contiguous and not a.flags.c_contiguous)
                   and int(_root_array(a).data.ptr) in seen}
        return ("held", func_name, kargs_list, set(explicit or ()), pre)

    def _record_held(self, func_name, kargs_list, outs, pre):
        outs = set(outs) | _argument_outputs(func_name, kargs_list)
        for idx, c in pre.items():
            a = kargs_list[idx]
            if bool(cp.any(cp.ascontiguousarray(c).view(cp.uint8) != cp.ascontiguousarray(a).view(cp.uint8)).item()):
                outs.add(idx)
        pre.clear()
        for idx in outs:
            if idx < len(kargs_list):
                self.mark_written(kargs_list[idx])
        targets = []
        for idx in sorted(outs):
            a = kargs_list[idx] if idx < len(kargs_list) else None
            if not isinstance(a, cp.ndarray) or a.dtype not in (cp.float32, cp.float64):
                continue
            rptr = int(_root_array(a).data.ptr)
            if rptr in self.state_roots:
                continue
            # A buffer no recorded operation has seen yet cannot pass a gradient to anything recorded
            # before this launch (a seen buffer is pinned, so its address is never reused): it needs
            # no zeroing, and it is not pinned, so the call's temporaries are freed as they would be.
            if rptr not in self._root_by_ptr:
                continue
            # by buffer id, taken now: the recorder may sweep and reuse this address before the reverse sweep
            r = self.ref(a)
            if r is not None:
                targets.append(r)
        self.held_launches[func_name] = self.held_launches.get(func_name, 0) + 1
        if not targets:
            return

        def _bwd():
            for r in targets:
                self._zero_grad(r)

        self.record_custom_op(f"held::{func_name}", _bwd)

    def _zero_grad(self, r) -> None:
        """Set the gradient of a recorded array to zero (a whole temporary's buffer is let go)."""
        if r.bid not in self._grad_by_id:
            return
        if r.full and self.free_taken and r.bid not in self._state_bids:
            del self._grad_by_id[r.bid]
            return
        self._gview(r)[...] = 0.0

    def _new_copy(self, a, func_name: str, order: str = "K") -> _TapeCopy:
        c = _TapeCopy(a.copy(order=order))
        self.tape_bytes += c.nbytes
        self.tape_bytes_by_kernel[func_name] = self.tape_bytes_by_kernel.get(func_name, 0) + c.nbytes
        return c

    def _spill(self, c: _TapeCopy) -> None:
        if self.spill and c.nbytes >= self.spill_min_bytes:
            n = c.spill(self.spill_pinned)
            if n:
                self.spilled_bytes += n
                self.spilled_copies += 1

    #: launches whose inputs some engine code writes between launches without a seam: their
    #: shares are always compared by bytes
    _BYTE_CHECKED_INPUTS = frozenset({"thompson_adapter_prepare"})

    def _input_copy(self, a, func_name: str = "", order: str = "K", idx=None) -> _TapeCopy:
        """A copy of launch input ``a`` as it is now (shared with an equal earlier copy when enabled)."""
        if not self.share_unchanged_inputs or not a.flags.c_contiguous or a.size == 0:
            c = self._new_copy(a, func_name, order=order)
            self._loose.append(c)
            return c
        bid = self._bid_by_ptr[int(_root_array(a).data.ptr)]
        stamp = self._write_ver.get(bid, 0)
        key = (bid, int(a.data.ptr), a.shape, a.strides, a.dtype.str)
        prev = self._kept.get(key)
        if prev is not None and prev.dev is not None:
            fresh = self._kept_ver.get(key) == stamp
            byte_checked = func_name in self._BYTE_CHECKED_INPUTS
            if fresh and not byte_checked and not self.record_verify:
                self.shared_input_bytes += int(a.nbytes)
                return prev
            if fresh or byte_checked:
                # a byte-checked launch, or verifying: the bytes say whether it changed
                word = {2: cp.uint16, 4: cp.uint32, 8: cp.uint64}.get(a.dtype.itemsize, cp.uint8)
                equal = bool(cp.array_equal(prev.dev.view(word), a.view(word)))
                if self.record_verify and fresh and not byte_checked and not equal:
                    # the version count said unchanged and the bytes say changed: counted, bytes taken
                    k_ = f"{func_name}:{idx}"
                    self.verify_stale_shares[k_] = self.verify_stale_shares.get(k_, 0) + 1
                if equal:
                    self._kept_ver[key] = stamp
                    self.shared_input_bytes += int(a.nbytes)
                    return prev
            elif self.record_verify:
                # a write was counted: the bytes say whether the copy taken now repeats the kept one
                word = {2: cp.uint16, 4: cp.uint32, 8: cp.uint64}.get(a.dtype.itemsize, cp.uint8)
                if bool(cp.array_equal(prev.dev.view(word), a.view(word))):
                    k_ = f"{func_name}:{idx}"
                    self.verify_repeated_copies[k_] = self.verify_repeated_copies.get(k_, 0) + 1
        if prev is not None:
            # A newer copy of this buffer replaces it: no later launch can share the old one.
            del self._kept[key]
            self._kept_ver.pop(key, None)
            self._kept_card_bytes -= prev.nbytes
            self._spill(prev)
        c = self._new_copy(a, func_name, order=order)
        self._kept[key] = c
        self._kept_ver[key] = stamp
        self._kept_card_bytes += c.nbytes
        return c

    def _hold_tape_budget(self) -> None:
        """After a launch is recorded: spill copies no later launch shares, then the oldest over budget."""
        if not self.spill:
            self._loose.clear()
            return
        for c in self._loose:
            self._spill(c)
        self._loose.clear()
        while self._kept and self._kept_card_bytes > self.tape_card_budget:
            key = next(iter(self._kept))
            c = self._kept.pop(key)
            self._kept_card_bytes -= c.nbytes
            self._spill(c)

    def _before_elementwise(self, kernel, args, kwargs):
        name = kernel.name
        handler = self.handlers.get(name)
        if handler is None:
            raise RefusedKernel(no_handler_message("elementwise", name))
        args_list = list(args)
        function = kernel.function
        in_params = ", ".join(p.name for p in function.in_params)
        out_params = ", ".join(p.name for p in function.out_params)
        n_out = int(kernel.nout)
        out_idxs = list(range(len(args_list) - n_out, len(args_list))) if len(args_list) > n_out else []
        unread = set(out_idxs) if (not self.capture and name in _UNREAD_ELEMENTWISE_OUTPUTS) else ()
        pre_copies = {}
        for idx, a in enumerate(args_list):
            if isinstance(a, cp.ndarray):
                self.pin(a)
                if idx in unread:
                    continue
                if a.dtype in (cp.float32, cp.float64):
                    pre_copies[idx] = self._input_copy(a, name, order="C", idx=idx)
        meta = {"module_name": "elementwise", "func_name": name, "in_params": in_params,
                "out_params": out_params}
        if self.capture:
            self._launched[name] = functools.partial(kernel, **kwargs)      # its size, where no array says it
        return ("elementwise", name, handler, args_list, pre_copies, out_idxs, meta)

    def _after(self, pending):
        kind = pending[0]
        if kind == "passive":
            return
        if kind == "passive_writes":
            kargs_list, outs = pending[1], pending[2]
            for idx in outs:
                if idx < len(kargs_list):
                    self.mark_written(kargs_list[idx])
            return
        if kind == "table":
            self._record_pointer_table(pending[1], pending[2])
            return
        if kind == "elementwise":
            self._record_elementwise(*pending[1:])
            return
        if kind == "held":
            self._record_held(*pending[1:])
            return
        _, func_name, mod_name, handler, kargs_list, pre_copies, meta = pending
        explicit = self.out_indices.get(f"{mod_name}::{func_name}") or self.out_indices.get(func_name)
        mut_idxs = set(explicit) if explicit is not None else set()
        mut_idxs |= _argument_outputs(func_name, kargs_list)
        # A kernel with listed outputs (or outputs its arguments give) is not searched for others by
        # comparing bytes, a device synchronisation per argument; WOOF_AD_REGIONAL_RECORD_VERIFY=1
        # searches it anyway and counts what the list missed.
        by_bytes = explicit is None and func_name not in _KNOWN_ARG_OUT_KERNELS
        if not by_bytes and mut_idxs:
            # an argument that is the same view of the same buffer as a listed output is written with it
            # (the engine passes an output again as a placeholder: state_specified_relaxation's held,
            # finalize_state_field's scalar), as the byte comparison found it
            okeys = set()
            for i in mut_idxs:
                a = kargs_list[i] if i < len(kargs_list) else None
                if isinstance(a, cp.ndarray):
                    okeys.add((int(a.data.ptr), a.shape, a.strides, a.dtype.str))
            for i, a in enumerate(kargs_list):
                if (i not in mut_idxs and isinstance(a, cp.ndarray) and a.dtype in (cp.float32, cp.float64)
                        and (int(a.data.ptr), a.shape, a.strides, a.dtype.str) in okeys):
                    mut_idxs.add(i)
        if by_bytes or self.record_verify:
            for idx, held in pre_copies.items():
                if not by_bytes and idx in mut_idxs:
                    continue
                a = kargs_list[idx]
                pre = held.dev
                b_pre = pre.view(cp.uint8) if pre.flags.c_contiguous else cp.ascontiguousarray(pre).view(cp.uint8)
                b_post = a.view(cp.uint8) if a.flags.c_contiguous else cp.ascontiguousarray(a).view(cp.uint8)
                if bool(cp.any(b_pre != b_post).item()):
                    if not by_bytes:
                        k_ = f"{func_name}:{idx}"
                        self.verify_unlisted_writes[k_] = self.verify_unlisted_writes.get(k_, 0) + 1
                    mut_idxs.add(idx)
        unread = _unread_outputs(func_name, kargs_list) if not self.capture else ()
        for idx in mut_idxs | set(unread):
            if idx < len(kargs_list):
                self.mark_written(kargs_list[idx])
        saved_pre_args = tuple(pre_copies[idx] if idx in pre_copies else a for idx, a in enumerate(kargs_list))
        live_arrays = {idx: a for idx, a in enumerate(kargs_list)
                       if isinstance(a, cp.ndarray) and a.dtype in (cp.float32, cp.float64)}
        mut_sorted = sorted(mut_idxs)
        if self.capture and func_name not in self.captures:
            self.captures[func_name] = {
                "kind": "kernel", "launch": self._launched.get(func_name), "module": mod_name, "meta": dict(meta), "outputs": mut_sorted,
                "floats": sorted(live_arrays), "handler": handler,
                "keys": {i: (int(a.data.ptr), a.shape, a.strides) for i, a in live_arrays.items()},
                "pre_args": tuple(self._captured(a) if isinstance(a, cp.ndarray) else a
                                  for a in _materialize(saved_pre_args, {}))}
        live = {idx: self.ref(a) for idx, a in live_arrays.items()}
        if unread:
            saved_pre_args = tuple(_ShapeOnly(a) if (i in unread and isinstance(a, cp.ndarray)) else a
                                   for i, a in enumerate(saved_pre_args))
        del live_arrays, kargs_list, pre_copies
        self._hold_tape_budget()
        self._launch_recorded()
        plain = getattr(handler, "__module__", "").startswith(_PLAIN_GRADS_MODULES)

        def _bwd():
            if not mut_sorted:
                return
            cot_out = self._take_cotangents(live, mut_sorted)
            if cot_out is None:
                return
            pre_args = _materialize(saved_pre_args, {})
            self._run_handler(handler, meta, pre_args, cot_out, live, plain)
            del pre_args

        self.record_custom_op(f"{mod_name}::{func_name}", _bwd)

    def _captured(self, a):
        """A copy of a launch's argument for the per-kernel checks, in its own memory order."""
        if not self.capture_on_host:
            return a.copy(order="K")
        return a.get(order="F" if a.flags.f_contiguous and not a.flags.c_contiguous else "C")

    def _take_cotangents(self, live: dict, outs) -> dict | None:
        """The cotangents of a launch's outputs, each taken (left zero), or None if none holds one.

        An output whose buffer holds no gradient holds zero and is left out of the dict
        (handlers read a missing cotangent as zero); when none holds one the launch's adjoint
        adds nothing and is not run.  Whether a buffer holds one is the registry's own record,
        so no device synchronisation is needed to decide.
        """
        cot_out = {}
        seen = {}
        for oi in outs:
            r = live.get(oi)
            if r is None:
                continue
            key = r.key()
            if key in seen:
                cot = seen[key]
            else:
                cot = seen[key] = self.take_and_zero_grad(r)
            if cot is not None:
                cot_out[oi] = cot
        return cot_out or None

    def _run_handler(self, handler, meta, pre_args, cot_out, live: dict, plain: bool) -> None:
        if self.precision == "f32" and _precision.uses_double(meta["func_name"]):
            # a kernel precision.DOUBLE_ONLY names: run in double, its cotangents and gradients converted here
            with _precision.use("f64"):
                grads64 = {idx: cp.zeros(r.shape, dtype=cp.float64) for idx, r in live.items()
                           if r.bid not in self._const_bids}
                handler(meta, pre_args, {i: c.astype(cp.float64) for i, c in cot_out.items()}, grads64)
            self.double_launches[meta["func_name"]] = self.double_launches.get(meta["func_name"], 0) + 1
            for idx, g in grads64.items():
                if g is not None:
                    self.add_grad(live[idx], g)
            return
        if plain:
            grads_in = {idx: cp.zeros(r.shape, dtype=self.grad_dtype) for idx, r in live.items()}
            handler(meta, pre_args, cot_out, grads_in)
            for idx, g in grads_in.items():
                if g is not None:
                    self.add_grad(live[idx], g)
            return
        grads_in = _DirectGradMap(self, live)
        handler(meta, pre_args, cot_out, grads_in)
        grads_in.flush()

    def _record_elementwise(self, name, handler, args_list, pre_copies, out_idxs, meta):
        for idx in out_idxs:
            if idx < len(args_list):
                self.mark_written(args_list[idx])
        saved_pre_args = tuple(pre_copies[idx] if idx in pre_copies else a for idx, a in enumerate(args_list))
        live_arrays = {idx: a for idx, a in enumerate(args_list)
                       if isinstance(a, cp.ndarray) and a.dtype in (cp.float32, cp.float64)}
        if self.capture and name not in self.captures:
            self.captures[name] = {
                "kind": "elementwise", "launch": self._launched.get(name), "module": "elementwise", "meta": dict(meta), "outputs": list(out_idxs),
                "floats": sorted(live_arrays), "handler": handler,
                "pre_args": tuple(self._captured(a) if isinstance(a, cp.ndarray) else a
                                  for a in _materialize(saved_pre_args, {}))}
        live = {idx: self.ref(a) for idx, a in live_arrays.items()}
        if not self.capture and name in _UNREAD_ELEMENTWISE_OUTPUTS:
            unread = set(out_idxs)
            saved_pre_args = tuple(_ShapeOnly(a) if (i in unread and isinstance(a, cp.ndarray)) else a
                                   for i, a in enumerate(saved_pre_args))
        del live_arrays, args_list, pre_copies
        self._hold_tape_budget()
        self._launch_recorded()
        plain = getattr(handler, "__module__", "").startswith(_PLAIN_GRADS_MODULES)

        def _bwd():
            cot_out = self._take_cotangents(live, out_idxs)
            if cot_out is None:
                return
            pre_args = _materialize(saved_pre_args, {})
            self._run_handler(handler, meta, pre_args, cot_out, live, plain)
            del pre_args

        self.record_custom_op(f"elementwise::{name}", _bwd)

    def _launch_recorded(self) -> None:
        self._recorded_launches += 1
        if self._recorded_launches % 16 == 0:
            self.sweep()

    def _table_ptr(self, ptr: int, n_floats: int):
        """A pointer-table word range, resolved to its buffer id now (or, if no buffer the
        recorder knows holds it, by address at reverse time, with sweeping stopped from here
        on so that the address keeps its owner)."""
        if ptr == 0:
            return None
        if any(lo <= ptr < hi for lo, hi, _r, _b in self._ptr_ranges):
            info = self._resolve_ptr(ptr, n_floats)
            return None if info is None else ("id", info)
        self.table_ptrs_deferred += 1
        self._sweep_blocked = True
        return ("ptr", ptr, n_floats)

    def _table_slice(self, t):
        if t is None:
            return None
        if t[0] == "id":
            return self._slice(t[1])
        return self.grad_slice_by_ptr(t[1], t[2])

    def _record_pointer_table(self, func_name, kargs_list):
        if func_name in ("rk_copy_words", "rk_zero_words", "glue_add_arrays"):
            raw = np.asarray(kargs_list[0]).view(np.uint64).reshape(-1, 3)
            for r in raw:
                if int(r[2]) > 0:
                    self._mark_written_ptr(int(r[1]))
            rows = [(self._table_ptr(int(r[0]), int(r[2])), self._table_ptr(int(r[1]), int(r[2])))
                    for r in raw if int(r[2]) > 0]
            if func_name == "rk_copy_words":
                def _bwd():
                    for src, dst in rows:
                        g_dst = self._table_slice(dst)
                        if g_dst is None:
                            continue
                        g_src = self._table_slice(src)
                        if g_src is not None:
                            g_src += g_dst
                        g_dst[...] = 0.0
            elif func_name == "rk_zero_words":
                def _bwd():
                    for _src, dst in rows:
                        g_dst = self._table_slice(dst)
                        if g_dst is not None:
                            g_dst[...] = 0.0
            else:
                def _bwd():
                    for src, dst in rows:
                        g_dst = self._table_slice(dst)
                        g_src = self._table_slice(src)
                        if g_dst is not None and g_src is not None:
                            g_src += g_dst
            self.record_custom_op(f"pointer_table::{func_name}", _bwd)
            return
        # mp_ring_copy(table_dev_i64, nrows, direction)
        table_np = cp.asnumpy(kargs_list[0]).reshape(-1, 9)
        nrows = int(kargs_list[1])
        direction = int(kargs_list[2])
        rows = []
        for r in range(nrows):
            arr_ptr, buf_ptr, nlev, j0, nj, i0, ni, nx, plane = (int(x) for x in table_np[r])
            self._mark_written_ptr(buf_ptr if direction == 0 else arr_ptr)
            rows.append((self._table_ptr(arr_ptr, nlev * plane),
                         self._table_ptr(buf_ptr, nlev * nj * ni) if buf_ptr != 0 else None,
                         nlev, j0, nj, i0, ni, nx, plane))

        def _bwd():
            for arr_s, buf_s, nlev, j0, nj, i0, ni, nx, plane in rows:
                ny = plane // nx
                g_arr_flat = self._table_slice(arr_s)
                if g_arr_flat is None:
                    continue
                g_arr = g_arr_flat.reshape(nlev, ny, nx)
                g_buf_flat = self._table_slice(buf_s) if buf_s is not None else None
                g_buf = g_buf_flat.reshape(nlev, nj, ni) if g_buf_flat is not None else None
                if direction == 0:      # buf = arr[:, j0:j0+nj, i0:i0+ni]
                    if g_buf is not None:
                        g_arr[:, j0:j0 + nj, i0:i0 + ni] += g_buf
                        g_buf[...] = 0.0
                else:                   # arr[:, j0:j0+nj, i0:i0+ni] = buf (or 0)
                    if g_buf is not None:
                        g_buf += g_arr[:, j0:j0 + nj, i0:i0 + ni]
                    g_arr[:, j0:j0 + nj, i0:i0 + ni] = 0.0

        self.record_custom_op("pointer_table::mp_ring_copy", _bwd)

    # ------------------------------------------------------------------
    # recorders for the named seams (woof.ad.regional.seams)
    # ------------------------------------------------------------------
    def record_copy(self, src, dst, name: str = "copy"):
        self.pin(src)
        self.pin(dst)
        self.mark_written(dst)

        def _bwd():
            cot = self.take_and_zero_grad(dst)
            if cot is not None:
                self.add_grad(src, cot)
        self.record_custom_op(name, _bwd)

    def record_add_inplace(self, src, dst, name: str = "add_inplace"):
        self.pin(src)
        self.pin(dst)
        self.mark_written(dst)

        def _bwd():
            if not self.has_dirty_grad(dst):
                return
            gv = self.grad_view(dst)
            if gv is not None:
                self.add_grad(src, gv)
        self.record_custom_op(name, _bwd)

    def record_zero(self, dst, name: str = "zero"):
        self.pin(dst)
        self.mark_written(dst)

        def _bwd():
            r = self.ref(dst)
            if r is not None:
                self._zero_grad(r)
        self.record_custom_op(name, _bwd)

    def record_linear(self, srcs_scales, dst, name: str = "linear"):
        for s, _ in srcs_scales:
            self.pin(s)
        self.pin(dst)
        self.mark_written(dst)

        def _bwd():
            cot = self.take_and_zero_grad(dst)
            if cot is None:
                return
            for s, sc in srcs_scales:
                self.add_grad(s, cot * sc if sc != 1.0 else cot)
        self.record_custom_op(name, _bwd)
