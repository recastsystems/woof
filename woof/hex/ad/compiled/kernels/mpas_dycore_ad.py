"""Adjoint & Tangent-Linear Registry for Hex (derived from woof hex MPAS-A v8.4.2; carries upstream MPAS BSD-3-Clause notice).

Covers ALL 73 CUDA kernels across:
  - `mpas_prep`   (3 active differentiable + 1 read-only validator)
  - `mpas_couple` (4 active differentiable + 1 read-only validator)
  - `mpas_dycore` (61 active differentiable + 3 read-only validators)

Every adjoint kernel is 100% bitwise deterministic (Gate 4: 0 repeat diff bytes)
via disjoint direct-write (`_ad_use_atomic=0`), chunked all-GPU parallel
deterministic scatter (`_ad_use_atomic=2` + `det_scatter_parallel.parallel_deterministic_scatter`),
or exact analytical reverse sweeps (`mpas_special_ad.cu`).
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import threading
from dataclasses import dataclass
from typing import Any, Callable

import cupy as cp
import numpy as np

from . import include_dir as find_rust_cuda_inc
from . import det_scatter_parallel as _det_scatter
from .det_scatter_parallel import parallel_deterministic_scatter

FAST_ATOMIC_SCATTER = False
PARALLEL_SCATTER_CALLS = 0

AD_DIR = pathlib.Path(__file__).resolve().parent
GEN_DIR = AD_DIR / "generated"

COMPILE_OPTIONS = (
    "--std=c++17",
    "--fmad=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    f"-I{find_rust_cuda_inc()}",
    f"-I{AD_DIR}",
    "-DAD_REAL=float",
)

COMPILE_OPTIONS_F64 = (
    "--std=c++17",
    "--fmad=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    f"-I{find_rust_cuda_inc()}",
    f"-I{AD_DIR}",
    "-DAD_REAL=double",
)

# Read-only validation kernels (no float outputs; only atomicExch(invalid, 1)).
NON_DIFF_KERNELS: set[str] = {
    "validate_prep_v841_f32",
    "validate_wsm6_surface_v841_f32",
    "validate_density_v841",
    "validate_finite_array_v841_f32",
    "validate_recovered_v841_f32",
}

# One-time static initialization kernel (also differentiated and in the registry).
STATIC_INIT_KERNELS: set[str] = {
    "reference_wind_edge_v841_f32",
}

# Strictly element-disjoint kernels where every thread reads only indices unique
# to that thread -> _ad_use_atomic=0 is exact and bitwise deterministic.
DISJOINT_DIRECT_KERNELS: set[str] = {
    "commit_wsm6_state_v841_f32",
    "acoustic_cofrz_v841",
    "add_inplace_f32",
    "add_pair_inplace_f32",
    "recover_cells_f32",
    "recover_edges_f32",
    "recover_interfaces_f32",
    "recover_pressure_f32",
    "moist_cell_coefficients_v841_f32",
    "moist_dpdz_v841_f32",
    "modified_theta_dynamics_rate_v841_f32",
    "gf_dry_theta_dynamics_rate_v841_f32",
    "split_flux_first_v841_f32",
    "split_flux_add_v841_f32",
    "split_flux_finish_v841_f32",
    "transport_interpolate_target_v841",
    "fct_scale",
    "fct_limit_vertical",
    "acoustic_column_sweep_v841",
    "prep_interfaces_v841_f32",
    "external_tendency_f32",
}

# Kernels with partial-write inout buffers whose boundary slices (k=0, k=nlev)
# are untouched and therefore act as identity pass-through on those slices.
PARTIAL_INOUT_IDENTITY: dict[str, list[tuple[int, str]]] = {
    "tendency_w_to_omega": [(13, "axis0_endpoints")],
    "fct_limit_vertical": [(5, "axis1_endpoints")],
    "fct_limit_vertical_elem_v841": [(5, "axis1_endpoints")],
    "acoustic_column_pre_v841": [(13, "axis0_endpoints"), (16, "axis0_endpoints")],
    "acoustic_column_post_w_v841": [(12, "axis0_endpoints"), (13, "axis0_endpoints")],
    # adds to rows 1 .. nlev-1 of the vertical-velocity mixing tendency (nlev+1 rows) and leaves its two end rows
    "w_filter_lap4_v841_f32": [(12, "axis0_endpoints")],
    # writes the first n words of tend (argument 0) and leaves the rest
    "external_tendency_f32": [(2, "flat_from_arg0")],
    # returns before writing rho_u_perturbation (argument 10) on an edge whose two cells are both outside
    # n_cells_solve (a halo-only edge of a partitioned or limited-area launch): the tangent keeps the incoming value
    # there, so the reverse passes the incoming gradient through on exactly those edges. THE BREAKAGE THIS PREVENTS:
    # a unit direction and a unit seed on such an edge read tangent 1, adjoint 0 (the taped reverse returned zero).
    "divergence_damping_f32": [(10, "halo_only_edges")],
}

def _halo_only_edges_pass_through(name: str, inputs_dev: dict, arg_specs: list, gx: "cp.ndarray",
                                   gy: "cp.ndarray") -> None:
    """divergence_damping_f32's untouched edges: add the incoming gradient of rho_u_perturbation to its outgoing
    gradient at every level of each valid edge whose two cells are both at or past n_cells_solve (the forward
    returns there before writing). Arguments: cells_on_edge 3, n_cells_solve 6, nlev 7, nedges 9; the array is
    (nlev, nedges) in level-major order (lidx(k, edge, nedges))."""
    if name != "divergence_damping_f32":
        raise ValueError(f"halo_only_edges pass-through is defined for divergence_damping_f32, not {name}")
    n_solve = int(_scalar_val(arg_specs[6]))
    nlev, nedges = int(_scalar_val(arg_specs[7])), int(_scalar_val(arg_specs[9]))
    coe = inputs_dev[3].reshape(-1)[: 2 * nedges].reshape(nedges, 2)
    skipped = cp.flatnonzero((coe[:, 0] >= n_solve) & (coe[:, 1] >= n_solve))
    if int(skipped.size) == 0:
        return
    gxv = gx.reshape(-1)[: nlev * nedges].reshape(nlev, nedges)
    gyv = gy.reshape(-1)[: nlev * nedges].reshape(nlev, nedges)
    gxv[:, skipped] += gyv[:, skipped]


# Initial per-thread Wengert-tape node budgets (auto-expands on overflow).
DEFAULT_MAX_NODES: dict[str, int] = {
    "acoustic_coefficients_v841": 512,
    "acoustic_column_solve_v841": 512,
    "acoustic_column_pre_v841": 64,
    "acoustic_column_sweep_v841": 512,
    "acoustic_column_post_w_v841": 64,
    "acoustic_column_post_rt_v841": 64,
    "acoustic_rs_ts_v841": 512,
    "acoustic_rs_ts_chunk_v841": 512,
    "acoustic_ru_v841": 512,
    "prep_interfaces_v841_f32": 512,
    "project_edges_v841_f32": 256,
    "density_tendency_f32": 256,
    "divergence_damping_f32": 256,
    "edge_fields_from_saved_u_f32": 256,
    # 596 nodes a thread at 55 levels (measured): one launch at the default level count, expanded for more
    "recover_edge_f32": 640,
    "pv_edge_base_f32": 256,
    "tangential_velocity_f32": 512,
    "tangential_velocity_hoist_v841_f32": 64,
    "cell_diagnostics_chunk_v841_f32": 64,
    "pv_cell_chunk_v841_f32": 64,
    "mass_flux_divergence_chunk_v841_f32": 64,
    "pressure_gradient_v841_f32": 128,
    "vector_momentum_hoist_v841_f32": 64,
    "finish_chunk_v841_f32": 64,
    "theta_finish_corrected_chunk_v841_f32": 64,
    "theta_edge_flux_hoist_f32": 64,
    "w_edge_flux_hoist_f32": 64,
    "moist_cell_coefficients_v841_f32": 128,
    "moist_edge_coefficients_v841_f32": 128,
    "moist_dpdz_v841_f32": 64,
    "euler_w_moist_v841_f32": 128,
    "modified_theta_dynamics_rate_v841_f32": 64,
    "gf_dry_theta_dynamics_rate_v841_f32": 64,
    "transport_edge_values": 256,
    "transport_edge_values_hoist_v841": 64,
    "transport_edge_values_mono_v841": 256,
    "transport_edge_values_mono_hoist_v841": 64,
    "transport_vertical_flux": 128,
    "transport_standard_finish_v841": 128,
    "transport_standard_finish_elem_v841": 64,
    "transport_target_density_v841": 128,
    "transport_target_density_elem_v841": 32,
    "fct_minmax_source": 128,
    "fct_minmax_source_elem_v841": 32,
    "fct_scale": 128,
    "fct_limit_horizontal": 128,
    "fct_limit_horizontal_elem_v841": 24,
    "fct_limit_vertical": 128,
    "fct_limit_vertical_elem_v841": 24,
    "fct_vertical_low_order_v841": 128,
    "fct_edge_residual_v841": 128,
    "fct_edge_residual_elem_v841": 24,
    "fct_horizontal_low_order_v841": 128,
    "fct_horizontal_low_order_scale_elem_v841": 48,
    "fct_finish_v841": 128,
    "fct_finish_elem_v841": 32,
    # the filters of the horizontal mixing, launched one thread a cell (or an edge) that walks every level: nodes a
    # thread at 55 levels on the 120 km mesh (measured 725, 7,590, 5,335, 6,804 and 5,238): one launch at the default
    # level count, expanded for more.  Without a row each rule's first reverse relaunched 7 to 17 times from 32 nodes
    # and settled on a tape a fifth larger than it needs.
    "momentum_filter_lap4_v841_f32": 736,
    "theta_filter_lap2_v841_f32": 7600,
    "theta_filter_lap4_v841_f32": 5344,
    "w_filter_lap2_v841_f32": 6816,
    "w_filter_lap4_v841_f32": 5248,
}

# Module compilation caches
_MOD_CACHE: dict[str, cp.RawModule] = {}
_SCATTER_FN: cp.RawKernel | None = None
_SPECIAL_MOD: cp.RawModule | None = None
_MANIFEST_CACHE: dict[str, Any] | None = None

# Each rank worker writes the tape, including when device IDs repeat.
_TAPES = threading.local()
_TAPE_KEYS = ("nodes", "adj", "n_nodes", "overflow", "peak")


def _tape_pool() -> dict[str, Any]:
    if not hasattr(_TAPES, "pools"):
        _TAPES.pools = {}
    device = cp.cuda.runtime.getDevice()
    if device not in _TAPES.pools:
        _TAPES.pools[device] = dict.fromkeys(_TAPE_KEYS)
    return _TAPES.pools[device]


def _get_manifest() -> dict[str, Any]:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        _MANIFEST_CACHE = json.loads((GEN_DIR / "manifest.json").read_text(encoding="utf-8"))
    return _MANIFEST_CACHE


def _get_raw_module(key: str, path: pathlib.Path, precision: str = "f32") -> cp.RawModule:
    ck = f"{precision}::{key}" if precision != "f32" else key
    if ck not in _MOD_CACHE:
        opts = COMPILE_OPTIONS_F64 if precision == "f64" else COMPILE_OPTIONS
        _MOD_CACHE[ck] = cp.RawModule(
            code=path.read_text(encoding="utf-8"),
            options=opts,
            backend="nvrtc",
        )
    return _MOD_CACHE[ck]


def _get_scatter_fn() -> cp.RawKernel:
    global _SCATTER_FN
    if _SCATTER_FN is None:
        mod = cp.RawModule(
            code='#include "mpas_ad_helpers.cuh"\n',
            options=COMPILE_OPTIONS,
            backend="nvrtc",
        )
        _SCATTER_FN = mod.get_function("ad_deterministic_scatter_f32")
    return _SCATTER_FN


def _get_special_mod() -> cp.RawModule:
    global _SPECIAL_MOD
    if _SPECIAL_MOD is None:
        _SPECIAL_MOD = cp.RawModule(
            code=(AD_DIR / "mpas_special_ad.cu").read_text(encoding="utf-8"),
            options=COMPILE_OPTIONS,
            backend="nvrtc",
        )
    return _SPECIAL_MOD


def clear_tape_pool() -> None:
    """Release the calling worker's tape on the active device."""
    _tape_pool().update(dict.fromkeys(_TAPE_KEYS))
    cp.get_default_memory_pool().free_all_blocks()


def _ensure_tape(n_threads: int, max_nodes: int, *, is_fp64: bool = False):
    # RevNode<float> is 16 bytes; RevNode<double> is 24 bytes
    node_bytes = 24 if is_fp64 else 16
    adj_dtype = cp.float64 if is_fp64 else cp.float32
    total_nodes = int(n_threads) * int(max_nodes)
    need_nodes_bytes = total_nodes * node_bytes
    # Release oversized cached buffers (> 2 GiB) before allocating smaller/larger ones
    pool = _tape_pool()
    cur_nodes = pool["nodes"]
    if cur_nodes is not None and cur_nodes.nbytes > 2 * 1024**3 and cur_nodes.nbytes > 2 * need_nodes_bytes:
        clear_tape_pool()
    if pool["nodes"] is None or pool["nodes"].nbytes < need_nodes_bytes:
        pool["nodes"] = None
        pool["adj"] = None
        cp.get_default_memory_pool().free_all_blocks()
        pool["nodes"] = cp.empty(need_nodes_bytes, dtype=cp.uint8)
    if pool["adj"] is None or pool["adj"].dtype != adj_dtype or pool["adj"].size < total_nodes:
        pool["adj"] = cp.empty(total_nodes, dtype=adj_dtype)
    if pool["n_nodes"] is None or pool["n_nodes"].size < n_threads:
        pool["n_nodes"] = cp.empty(n_threads, dtype=cp.uint32)
    if pool["overflow"] is None:
        pool["overflow"] = cp.zeros(1, dtype=cp.int32)
    else:
        pool["overflow"].fill(0)
    if pool["peak"] is None:
        pool["peak"] = cp.zeros(1, dtype=cp.uint32)
    else:
        pool["peak"].fill(0)
    return (
        pool["nodes"],
        pool["adj"],
        pool["n_nodes"],
        pool["overflow"],
        pool["peak"],
    )


def _scalar_val(spec: dict[str, Any], precision: str = "f32"):
    dt = spec.get("dtype", "int32")
    if dt in ("int", "int32", "int64", "uint32", "uint64", "bool", "bool_"):
        cls = getattr(np, dt, np.int32) if dt != "int" else np.int32
        return cls(spec["value"])
    if precision == "f64":
        return np.float64(np.float32(spec["value"]))
    cls = getattr(np, dt, np.float32) if dt != "float" else np.float32
    return cls(spec["value"])


#: The element width of a passive pointer in a generated kernel.  The generator writes a passive pointer's type as the
#: forward declares it (``const float *lat_cell`` stays ``const float *``), while the active arrays and the passive
#: scalars of the kernel's scalar type take ``AD_REAL``.  THE BREAKAGE THIS PREVENTS: the binary64 form of a rule
#: handed every floating-point array over as binary64, passive pointers too, so a ``const float *`` read each binary64
#: word as two binary32 words: ``reconstruct_winds_v841_f32`` read a wrong latitude and longitude for all 40,962 cells
#: of the 120 km mesh and wrong reconstruction coefficients, and its binary64 tangent, reverse and forward were of
#: another geometry (tests/test_ad_passive_pointer_width.py).
_PASSIVE_WIDTH = {"float": np.float32, "double": np.float64}


def passive_dtype(arg_meta: dict[str, Any]):
    """The dtype a generated kernel's passive pointer argument reads (None: an integer pointer, passed as it is)."""
    return _PASSIVE_WIDTH.get(arg_meta.get("type"))


def _passive_array(a: cp.ndarray, arg_meta: dict[str, Any]) -> cp.ndarray:
    want = passive_dtype(arg_meta)
    if want is None or a.dtype == want:
        return a
    return a.astype(want)


def _grid_block(meta: dict[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    grid = tuple(int(x) for x in meta["grid"])
    block = tuple(int(x) for x in meta["block"])
    return grid, block


def _n_threads(grid: tuple[int, ...], block: tuple[int, ...]) -> int:
    return math.prod(grid) * math.prod(block)


@dataclass
class AdKernelEntry:
    name: str
    family: str
    active_in_indices: list[int]
    active_out_indices: list[int]
    inout_indices: list[int]
    fwd: Callable[[dict[int, cp.ndarray], dict[str, Any]], dict[int, cp.ndarray]]
    jvp: Callable[[dict[int, cp.ndarray], dict[int, cp.ndarray], dict[str, Any]], dict[int, cp.ndarray]]
    bwd: Callable[[dict[int, cp.ndarray], dict[int, cp.ndarray], dict[str, Any]], dict[int, cp.ndarray]]
    use_deterministic_scatter: bool = True
    is_special: bool = False


def _make_generated_entry(name: str, family: str, stem: str, kmeta: dict[str, Any]) -> AdKernelEntry:
    args_meta = kmeta["args"]
    active_in = [i for i, a in enumerate(args_meta) if a["role"] in ("in", "inout")]
    active_out = [i for i, a in enumerate(args_meta) if a["role"] in ("out", "inout")]
    inout_idxs = [i for i, a in enumerate(args_meta) if a["role"] == "inout"]
    use_scatter = name not in DISJOINT_DIRECT_KERNELS
    max_nodes_box = [DEFAULT_MAX_NODES.get(name, 32)]

    def _run_tl_impl(
        inputs_dev: dict[int, cp.ndarray],
        tangents_dev: dict[int, cp.ndarray] | None,
        meta: dict[str, Any],
        precision: str = "f32",
        fwd_outputs: dict[int, cp.ndarray] | None = None,
    ):
        is_f64 = (precision == "f64")
        rdt = cp.float64 if is_f64 else cp.float32
        mod = _get_raw_module(f"{stem}_tl", GEN_DIR / f"{stem}_tl.cu", precision=precision)
        fn = mod.get_function(kmeta["tl_name"])
        grid, block = _grid_block(meta)
        arg_specs = meta["arg_specs"]

        call_args = []
        v_outs: dict[int, cp.ndarray] = {}
        d_outs: dict[int, cp.ndarray] = {}

        def _cast_v(a: cp.ndarray) -> cp.ndarray:
            if is_f64 and a.dtype in (cp.float32, cp.float64):
                return a.astype(cp.float64, copy=False)
            return a

        for i, am in enumerate(args_meta):
            role = am["role"]
            sp = arg_specs[i]
            if role == "passive_scalar":
                call_args.append(_scalar_val(sp, precision=precision))
            elif role == "passive_ptr":
                if sp["kind"] == "ndarray":
                    call_args.append(_passive_array(inputs_dev[i], am))
                else:
                    call_args.append(_scalar_val(sp, precision=precision))
            elif role == "in":
                vin = _cast_v(inputs_dev[i])
                din = (
                    tangents_dev[i].astype(rdt, copy=False)
                    if (tangents_dev is not None and i in tangents_dev)
                    else cp.zeros(vin.shape, dtype=rdt)
                )
                call_args.extend([vin, din])
            elif role == "out":
                if sp["kind"] != "ndarray":
                    call_args.extend([np.uint64(0), np.uint64(0)])
                else:
                    vout = _cast_v(inputs_dev[i]).copy()
                    dout = cp.zeros(vout.shape, dtype=rdt)
                    v_outs[i] = vout
                    d_outs[i] = dout
                    call_args.extend([vout, dout])
            elif role == "inout":
                vin = _cast_v(inputs_dev[i])
                din = (
                    tangents_dev[i].astype(rdt, copy=False)
                    if (tangents_dev is not None and i in tangents_dev)
                    else cp.zeros(vin.shape, dtype=rdt)
                )
                vout = vin.copy()
                dout = din.copy()
                v_outs[i] = vout
                d_outs[i] = dout
                call_args.extend([vin, din, vout, dout])
            else:
                raise ValueError(f"Unexpected role {role} for {name} arg {i}")

        if name == "fct_vertical_low_order_v841":
            fwd_vr = fwd_outputs[10].astype(cp.float32, copy=False) if (fwd_outputs and 10 in fwd_outputs) else np.uint64(0)
            call_args.append(fwd_vr)
        elif name == "fct_horizontal_low_order_scale_elem_v841":
            fwd_si = fwd_outputs[12].astype(cp.float32, copy=False) if (fwd_outputs and 12 in fwd_outputs) else np.uint64(0)
            fwd_so = fwd_outputs[13].astype(cp.float32, copy=False) if (fwd_outputs and 13 in fwd_outputs) else np.uint64(0)
            call_args.extend([fwd_si, fwd_so])
        elif name == "fct_finish_elem_v841":
            fwd_out = fwd_outputs[14].astype(cp.float32, copy=False) if (fwd_outputs and 14 in fwd_outputs) else np.uint64(0)
            call_args.append(fwd_out)

        fn(grid, block, tuple(call_args))
        return v_outs, d_outs

    def fwd_fn(inputs_dev: dict[int, cp.ndarray], meta: dict[str, Any], precision: str = "f32") -> dict[int, cp.ndarray]:
        v_outs, _ = _run_tl_impl(inputs_dev, None, meta, precision=precision)
        return v_outs

    def jvp_fn(
        inputs_dev: dict[int, cp.ndarray],
        tangents_dev: dict[int, cp.ndarray],
        meta: dict[str, Any],
        precision: str = "f32",
        fwd_outputs: dict[int, cp.ndarray] | None = None,
    ) -> dict[int, cp.ndarray]:
        _, d_outs = _run_tl_impl(inputs_dev, tangents_dev, meta, precision=precision, fwd_outputs=fwd_outputs)
        return d_outs

    def bwd_fn(inputs_dev: dict[int, cp.ndarray], cotangents_dev: dict[int, cp.ndarray], meta: dict[str, Any], precision: str = "f32", fwd_outputs: dict[int, cp.ndarray] | None = None) -> dict[int, cp.ndarray]:
        is_f64 = (precision == "f64")
        rdt = cp.float64 if is_f64 else cp.float32
        mod = _get_raw_module(f"{stem}_ad", GEN_DIR / f"{stem}_ad.cu", precision=precision)
        fn = mod.get_function(kmeta["ad_name"])
        grid, block = _grid_block(meta)
        n_threads = _n_threads(grid, block)
        arg_specs = meta["arg_specs"]

        def _cast_v(a: cp.ndarray) -> cp.ndarray:
            if is_f64 and a.dtype in (cp.float32, cp.float64):
                return a.astype(cp.float64, copy=False)
            return a

        while True:
            max_nodes = max_nodes_box[0]
            nodes_buf, adj_buf, n_nodes_buf, overflow_buf, peak_buf = _ensure_tape(n_threads, max_nodes, is_fp64=is_f64)
            if use_scatter:
                n_nodes_buf[:n_threads].fill(0)

            call_args = []
            grads: dict[int, cp.ndarray] = {}
            grad_by_arr_id: dict[int, cp.ndarray] = {}

            for i, am in enumerate(args_meta):
                role = am["role"]
                sp = arg_specs[i]
                if role == "passive_scalar":
                    call_args.append(_scalar_val(sp, precision=precision))
                elif role == "passive_ptr":
                    if sp["kind"] == "ndarray":
                        call_args.append(_passive_array(inputs_dev[i], am))
                    else:
                        call_args.append(_scalar_val(sp, precision=precision))
                elif role == "in":
                    vin = _cast_v(inputs_dev[i])
                    gx = cp.zeros(vin.shape, dtype=rdt)
                    grads[i] = gx
                    grad_by_arr_id[int(am["array_id"])] = gx
                    call_args.extend([vin, gx])
                elif role == "out":
                    if sp["kind"] != "ndarray":
                        call_args.extend([np.uint64(0), np.uint64(0)])
                    else:
                        gy = (
                            cotangents_dev[i].astype(rdt, copy=False)
                            if i in cotangents_dev
                            else cp.zeros(inputs_dev[i].shape, dtype=rdt)
                        )
                        call_args.extend([np.uint64(0), gy])
                elif role == "inout":
                    vin = _cast_v(inputs_dev[i])
                    gy = (
                        cotangents_dev[i].astype(rdt, copy=False)
                        if i in cotangents_dev
                        else cp.zeros(vin.shape, dtype=rdt)
                    )
                    gx = cp.zeros(vin.shape, dtype=rdt)
                    grads[i] = gx
                    grad_by_arr_id[int(am["array_id"])] = gx
                    call_args.extend([vin, np.uint64(0), gy, gx])
                else:
                    raise ValueError(f"Unexpected role {role} for {name} arg {i}")

            do_det_scatter = bool(use_scatter and not FAST_ATOMIC_SCATTER)
            use_atomic_mode = np.int32((2 if do_det_scatter else 1) if use_scatter else 0)
            call_args.extend([
                nodes_buf,
                adj_buf,
                np.uint64(n_threads),
                np.uint32(max_nodes),
                overflow_buf,
                use_atomic_mode,
                n_nodes_buf if do_det_scatter else np.uint64(0),
                peak_buf,
            ])
            # the taped rules of the branch kernels take the forward's float outputs, as their tangents do
            if name == "fct_vertical_low_order_v841":
                fwd_vres = fwd_outputs[10].astype(cp.float32, copy=False) if (fwd_outputs and 10 in fwd_outputs) else np.uint64(0)
                call_args.append(fwd_vres)
            elif name == "fct_horizontal_low_order_scale_elem_v841":
                fwd_si = fwd_outputs[12].astype(cp.float32, copy=False) if (fwd_outputs and 12 in fwd_outputs) else np.uint64(0)
                fwd_so = fwd_outputs[13].astype(cp.float32, copy=False) if (fwd_outputs and 13 in fwd_outputs) else np.uint64(0)
                call_args.extend([fwd_si, fwd_so])
            elif name == "fct_finish_elem_v841":
                fwd_out = fwd_outputs[14].astype(cp.float32, copy=False) if (fwd_outputs and 14 in fwd_outputs) else np.uint64(0)
                call_args.append(fwd_out)

            fn(grid, block, tuple(call_args))
            if int(overflow_buf[0].item()) != 0:
                pk_val = int(peak_buf[0].item())
                if pk_val > max_nodes:
                    max_nodes_box[0] = pk_val + 8
                elif max_nodes < 1024:
                    max_nodes_box[0] = max(max_nodes + 64, int(math.ceil(max_nodes * 1.5)))
                else:
                    max_nodes_box[0] = max(max_nodes + 128, int(math.ceil(max_nodes * 1.25)))
                if max_nodes_box[0] > 262144:
                    raise RuntimeError(f"AD tape overflow for {name} even at max_nodes={max_nodes}")
                del nodes_buf, adj_buf, n_nodes_buf, overflow_buf, peak_buf, call_args, grads, grad_by_arr_id
                clear_tape_pool()
                continue

            if do_det_scatter and grad_by_arr_id:
                global PARALLEL_SCATTER_CALLS
                n_arr = max(grad_by_arr_id.keys()) + 1
                ptrs = np.zeros(n_arr, dtype=np.uint64)
                for aid, garr in grad_by_arr_id.items():
                    ptrs[aid] = np.uint64(garr.data.ptr)
                ptrs_dev = cp.asarray(ptrs)
                parallel_deterministic_scatter(
                    nodes_buf,
                    adj_buf,
                    n_nodes_buf,
                    max_nodes,
                    n_threads,
                    ptrs_dev,
                    n_arr,
                    is_fp64=is_f64,
                )
                PARALLEL_SCATTER_CALLS += 1
            if nodes_buf.nbytes > 256 * 1024**2:
                del nodes_buf, adj_buf, n_nodes_buf, overflow_buf, peak_buf, call_args
                clear_tape_pool()

            # Identity pass-through on untouched boundary slices for partial-write inout
            if name in PARTIAL_INOUT_IDENTITY:
                for idx_io, mode in PARTIAL_INOUT_IDENTITY[name]:
                    gy = cotangents_dev.get(idx_io)
                    if gy is not None:
                        gy_c = gy.astype(rdt, copy=False)
                        if mode == "axis0_endpoints":
                            grads[idx_io][0] = gy_c[0]
                            grads[idx_io][-1] = gy_c[-1]
                        elif mode == "axis1_endpoints":
                            grads[idx_io][:, 0] = gy_c[:, 0]
                            grads[idx_io][:, -1] = gy_c[:, -1]
                        elif mode == "flat_from_arg0":
                            n0 = max(0, int(_scalar_val(arg_specs[0])))
                            grads[idx_io].reshape(-1)[n0:] = gy_c.reshape(-1)[n0:]
                        elif mode == "halo_only_edges":
                            _halo_only_edges_pass_through(name, inputs_dev, arg_specs, grads[idx_io], gy_c)

            return grads

    return AdKernelEntry(
        name=name,
        family=family,
        active_in_indices=active_in,
        active_out_indices=active_out,
        inout_indices=inout_idxs,
        fwd=fwd_fn,
        jvp=jvp_fn,
        bwd=bwd_fn,
        use_deterministic_scatter=use_scatter,
        is_special=False,
    )


# ---------------------------------------------------------------------------
# Special pointer-table & endpoint-projection kernels (mpas_special_ad.cu)
# ---------------------------------------------------------------------------

def _ptr_table_from_stacked(arr: cp.ndarray) -> cp.ndarray:
    """Build a uint64 device pointer table pointing to each leading slice arr[s]."""
    n = arr.shape[0]
    row_bytes = arr[0].nbytes
    base = int(arr.data.ptr)
    return cp.asarray(np.array([base + s * row_bytes for s in range(n)], dtype=np.uint64))


def _make_prep_mass_entry() -> AdKernelEntry:
    # Active inputs: 4..11 (rho_zz, theta_m, scalars, exner, pbase, pp, zgrid, zz)
    # Active outputs: 12 (stacked qout buffer if passed as float32 ndarray, else uint64 ptr table)
    #                 and 13..21 (zz_p, rho_dry, rho_p, th_p, t_p, pi_p, pres_p, zmid_p, dz_p)
    active_in = [4, 5, 6, 7, 8, 9, 10, 11]
    active_out = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

    def _prep_qout_ptr(arr_or_table: cp.ndarray):
        if arr_or_table.dtype == cp.uint64:
            return arr_or_table, None
        buf = arr_or_table.copy()
        return _ptr_table_from_stacked(buf), buf

    def _run_tl(inputs_dev, tangents_dev, meta):
        mod = _get_special_mod()
        fn = mod.get_function("prep_mass_v841_f32_tl")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        nlev, ncells, nspecies = _scalar_val(sp[0]), _scalar_val(sp[1]), _scalar_val(sp[2])
        rvord = _scalar_val(sp[3])
        d_in = {i: (tangents_dev[i] if (tangents_dev and i in tangents_dev) else cp.zeros_like(inputs_dev[i])) for i in active_in}
        v_qout_tbl, v_qout_buf = _prep_qout_ptr(inputs_dev[12])
        if v_qout_buf is not None:
            d_qout_buf = cp.zeros_like(v_qout_buf)
            d_qout_tbl = _ptr_table_from_stacked(d_qout_buf)
        else:
            d_qout_buf = None
            d_qout_tbl = np.uint64(0)
        v_out = {i: inputs_dev[i].copy() for i in range(13, 22)}
        d_out = {i: cp.zeros_like(inputs_dev[i]) for i in range(13, 22)}
        if v_qout_buf is not None:
            v_out[12] = v_qout_buf
            d_out[12] = d_qout_buf
        call = [nlev, ncells, nspecies, rvord]
        for i in active_in:
            call.extend([inputs_dev[i], d_in[i]])
        call.extend([v_qout_tbl, d_qout_tbl])
        for i in range(13, 22):
            call.extend([v_out[i], d_out[i]])
        call.append(inputs_dev[22])
        fn(grid, block, tuple(call))
        return v_out, d_out

    def fwd_fn(inputs_dev, meta):
        return _run_tl(inputs_dev, None, meta)[0]

    def jvp_fn(inputs_dev, tangents_dev, meta):
        return _run_tl(inputs_dev, tangents_dev, meta)[1]

    def bwd_fn(inputs_dev, cotangents_dev, meta):
        mod = _get_special_mod()
        fn = mod.get_function("prep_mass_v841_f32_ad")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        nlev, ncells, nspecies = _scalar_val(sp[0]), _scalar_val(sp[1]), _scalar_val(sp[2])
        rvord = _scalar_val(sp[3])
        grads = {i: cp.zeros_like(inputs_dev[i]) for i in active_in}
        if 12 in cotangents_dev:
            gy12 = cotangents_dev[12]
            gy_qout_tbl = gy12 if gy12.dtype == cp.uint64 else _ptr_table_from_stacked(gy12)
        else:
            gy_qout_tbl = np.uint64(0)
        call = [nlev, ncells, nspecies, rvord]
        for i in active_in:
            call.extend([inputs_dev[i], grads[i]])
        call.extend([np.uint64(0), gy_qout_tbl])
        for i in range(13, 22):
            gy = cotangents_dev[i] if i in cotangents_dev else cp.zeros_like(inputs_dev[i])
            call.extend([np.uint64(0), gy])
        call.append(inputs_dev[22])
        fn(grid, block, tuple(call))
        return grads

    return AdKernelEntry("prep_mass_v841_f32", "mpas_prep", active_in, active_out, [], fwd_fn, jvp_fn, bwd_fn, False, True)


def _make_couple_cells_entry() -> AdKernelEntry:
    # Active inputs: 4 (rho), 5 (rho_theta), 6 (q), 7 (dtheta), 8 (rates stacked float32 or uint64 ptr table)
    # Active outputs: 9 (out_rho), 10 (out_rtheta), 11 (out_q)
    active_in = [4, 5, 6, 7, 8]
    active_out = [9, 10, 11]

    def _run_tl(inputs_dev, tangents_dev, meta):
        mod = _get_special_mod()
        fn = mod.get_function("couple_cells_v841_f32_tl")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        nlev, ncells, nspecies = _scalar_val(sp[0]), _scalar_val(sp[1]), _scalar_val(sp[2])
        rvord = _scalar_val(sp[3])
        d_in = {i: (tangents_dev[i] if (tangents_dev and i in tangents_dev) else cp.zeros_like(inputs_dev[i])) for i in [4, 5, 6, 7]}
        r_in = inputs_dev[8]
        v_rates_tbl = r_in if r_in.dtype == cp.uint64 else _ptr_table_from_stacked(r_in)
        if tangents_dev and 8 in tangents_dev:
            dr = tangents_dev[8]
            d_rates_tbl = dr if dr.dtype == cp.uint64 else _ptr_table_from_stacked(dr)
        else:
            d_rates_tbl = np.uint64(0)
        v_out = {i: inputs_dev[i].copy() for i in active_out}
        d_out = {i: cp.zeros_like(inputs_dev[i]) for i in active_out}
        call = [
            nlev, ncells, nspecies, rvord,
            inputs_dev[4], d_in[4],
            inputs_dev[5], d_in[5],
            inputs_dev[6], d_in[6],
            inputs_dev[7], d_in[7],
            v_rates_tbl, d_rates_tbl,
            v_out[9], d_out[9],
            v_out[10], d_out[10],
            v_out[11], d_out[11],
            inputs_dev[12],
        ]
        fn(grid, block, tuple(call))
        return v_out, d_out

    def fwd_fn(inputs_dev, meta):
        return _run_tl(inputs_dev, None, meta)[0]

    def jvp_fn(inputs_dev, tangents_dev, meta):
        return _run_tl(inputs_dev, tangents_dev, meta)[1]

    def bwd_fn(inputs_dev, cotangents_dev, meta):
        mod = _get_special_mod()
        fn = mod.get_function("couple_cells_v841_f32_ad")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        nlev, ncells, nspecies = _scalar_val(sp[0]), _scalar_val(sp[1]), _scalar_val(sp[2])
        rvord = _scalar_val(sp[3])
        grads = {i: cp.zeros_like(inputs_dev[i]) for i in [4, 5, 6, 7]}
        r_in = inputs_dev[8]
        if r_in.dtype == cp.uint64:
            v_rates_tbl = r_in
            g_rates_buf = cp.zeros((int(nspecies), int(nlev), int(ncells)), dtype=cp.float32)
            grads[8] = g_rates_buf
            g_rates_tbl = _ptr_table_from_stacked(g_rates_buf)
        else:
            v_rates_tbl = _ptr_table_from_stacked(r_in)
            g_rates_buf = cp.zeros_like(r_in)
            grads[8] = g_rates_buf
            g_rates_tbl = _ptr_table_from_stacked(g_rates_buf)
        gy = {i: (cotangents_dev[i] if i in cotangents_dev else cp.zeros_like(inputs_dev[i])) for i in active_out}
        call = [
            nlev, ncells, nspecies, rvord,
            inputs_dev[4], grads[4],
            inputs_dev[5], grads[5],
            inputs_dev[6], grads[6],
            inputs_dev[7], grads[7],
            v_rates_tbl, g_rates_tbl,
            np.uint64(0), gy[9],
            np.uint64(0), gy[10],
            np.uint64(0), gy[11],
            inputs_dev[12],
        ]
        fn(grid, block, tuple(call))
        return grads

    return AdKernelEntry("couple_cells_v841_f32", "mpas_couple", active_in, active_out, [], fwd_fn, jvp_fn, bwd_fn, False, True)


def _make_recover_wsm6_entry() -> AdKernelEntry:
    # Active inputs: 4 (rho), 5 (theta), 6 (water stacked float32 or uint64 ptr table)
    # Passive ptr: 7 (radius)
    # Active outputs: 8 (rho_theta), 9 (scalars)
    active_in = [4, 5, 6]
    active_out = [8, 9]

    def _run_tl(inputs_dev, tangents_dev, meta):
        mod = _get_special_mod()
        fn = mod.get_function("recover_wsm6_v841_f32_tl")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        count, nspecies, nradius = _scalar_val(sp[0]), _scalar_val(sp[1]), _scalar_val(sp[2])
        rvord = _scalar_val(sp[3])
        d_rho = tangents_dev[4] if (tangents_dev and 4 in tangents_dev) else cp.zeros_like(inputs_dev[4])
        d_th = tangents_dev[5] if (tangents_dev and 5 in tangents_dev) else cp.zeros_like(inputs_dev[5])
        w_in = inputs_dev[6]
        v_w_tbl = w_in if w_in.dtype == cp.uint64 else _ptr_table_from_stacked(w_in)
        if tangents_dev and 6 in tangents_dev:
            dw = tangents_dev[6]
            d_w_tbl = dw if dw.dtype == cp.uint64 else _ptr_table_from_stacked(dw)
        else:
            d_w_tbl = np.uint64(0)
        r_in = inputs_dev[7]
        v_r_tbl = r_in if r_in.dtype == cp.uint64 else _ptr_table_from_stacked(r_in)
        v_out = {8: inputs_dev[8].copy(), 9: inputs_dev[9].copy()}
        d_out = {8: cp.zeros_like(inputs_dev[8]), 9: cp.zeros_like(inputs_dev[9])}
        call = (
            count, nspecies, nradius, rvord,
            inputs_dev[4], d_rho,
            inputs_dev[5], d_th,
            v_w_tbl, d_w_tbl,
            v_r_tbl,
            v_out[8], d_out[8],
            v_out[9], d_out[9],
            inputs_dev[10],
        )
        fn(grid, block, call)
        return v_out, d_out

    def fwd_fn(inputs_dev, meta):
        return _run_tl(inputs_dev, None, meta)[0]

    def jvp_fn(inputs_dev, tangents_dev, meta):
        return _run_tl(inputs_dev, tangents_dev, meta)[1]

    def bwd_fn(inputs_dev, cotangents_dev, meta):
        mod = _get_special_mod()
        fn = mod.get_function("recover_wsm6_v841_f32_ad")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        count, nspecies, nradius = _scalar_val(sp[0]), _scalar_val(sp[1]), _scalar_val(sp[2])
        rvord = _scalar_val(sp[3])
        grads = {4: cp.zeros_like(inputs_dev[4]), 5: cp.zeros_like(inputs_dev[5])}
        w_in = inputs_dev[6]
        if w_in.dtype == cp.uint64:
            v_w_tbl = w_in
            g_w_buf = cp.zeros((int(nspecies), int(count)), dtype=cp.float32)
            grads[6] = g_w_buf
            g_w_tbl = _ptr_table_from_stacked(g_w_buf)
        else:
            v_w_tbl = _ptr_table_from_stacked(w_in)
            g_w_buf = cp.zeros_like(w_in)
            grads[6] = g_w_buf
            g_w_tbl = _ptr_table_from_stacked(g_w_buf)
        r_in = inputs_dev[7]
        v_r_tbl = r_in if r_in.dtype == cp.uint64 else _ptr_table_from_stacked(r_in)
        gy8 = cotangents_dev[8] if 8 in cotangents_dev else cp.zeros_like(inputs_dev[8])
        gy9 = cotangents_dev[9] if 9 in cotangents_dev else cp.zeros_like(inputs_dev[9])
        call = (
            count, nspecies, nradius, rvord,
            inputs_dev[4], grads[4],
            inputs_dev[5], grads[5],
            v_w_tbl, g_w_tbl,
            v_r_tbl,
            np.uint64(0), gy8,
            np.uint64(0), gy9,
            inputs_dev[10],
        )
        fn(grid, block, call)
        return grads

    return AdKernelEntry("recover_wsm6_v841_f32", "mpas_couple", active_in, active_out, [], fwd_fn, jvp_fn, bwd_fn, False, True)


def _make_enforce_rw_endpoints_entry() -> AdKernelEntry:
    def _run_tl(inputs_dev, tangents_dev, meta):
        mod = _get_special_mod()
        fn = mod.get_function("enforce_rw_endpoints_v841_f32_tl")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        vin = inputs_dev[2]
        din = tangents_dev[2] if (tangents_dev and 2 in tangents_dev) else cp.zeros_like(vin)
        vout = cp.empty_like(vin)
        dout = cp.empty_like(vin)
        fn(grid, block, (_scalar_val(sp[0]), _scalar_val(sp[1]), vin, din, vout, dout))
        return {2: vout}, {2: dout}

    def fwd_fn(inputs_dev, meta, precision: str = "f32"):
        return _run_tl(inputs_dev, None, meta)[0]

    def jvp_fn(inputs_dev, tangents_dev, meta, precision: str = "f32"):
        if precision == "f64":
            din = tangents_dev[2].astype(cp.float64, copy=True) if (tangents_dev and 2 in tangents_dev) else cp.zeros(inputs_dev[2].shape, dtype=cp.float64)
            nlev = int(_scalar_val(meta["arg_specs"][0]))
            din[0, :] = 0.0
            din[nlev, :] = 0.0
            return {2: din}
        return _run_tl(inputs_dev, tangents_dev, meta)[1]

    def bwd_fn(inputs_dev, cotangents_dev, meta, precision: str = "f32"):
        if precision == "f64":
            gy = cotangents_dev[2].astype(cp.float64, copy=True) if 2 in cotangents_dev else cp.zeros(inputs_dev[2].shape, dtype=cp.float64)
            nlev = int(_scalar_val(meta["arg_specs"][0]))
            gy[0, :] = 0.0
            gy[nlev, :] = 0.0
            return {2: gy}
        mod = _get_special_mod()
        fn = mod.get_function("enforce_rw_endpoints_v841_f32_ad")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        vin = inputs_dev[2]
        gy = cotangents_dev[2] if 2 in cotangents_dev else cp.zeros_like(vin)
        gx = cp.empty_like(vin)
        fn(grid, block, (_scalar_val(sp[0]), _scalar_val(sp[1]), vin, np.uint64(0), gy, gx))
        return {2: gx}

    return AdKernelEntry("enforce_rw_endpoints_v841_f32", "mpas_dycore", [2], [2], [2], fwd_fn, jvp_fn, bwd_fn, False, True)


def _make_acoustic_prepare_entry() -> AdKernelEntry:
    # Args: 0:nlev, 1:ncells, 2:small_step, 3:rw_p, 4:rtheta_pp, 5:rtheta_pp_old, 6:rho_pp, 7:ww_avg
    idxs = [3, 4, 5, 6, 7]

    def _run_tl(inputs_dev, tangents_dev, meta):
        mod = _get_special_mod()
        fn = mod.get_function("acoustic_prepare_v841_tl")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        call = [_scalar_val(sp[0]), _scalar_val(sp[1]), _scalar_val(sp[2])]
        v_out = {}
        d_out = {}
        for i in idxs:
            vin = inputs_dev[i]
            din = tangents_dev[i] if (tangents_dev and i in tangents_dev) else cp.zeros_like(vin)
            vo = cp.empty_like(vin)
            do = cp.empty_like(vin)
            v_out[i] = vo
            d_out[i] = do
            call.extend([vin, din, vo, do])
        fn(grid, block, tuple(call))
        return v_out, d_out

    def fwd_fn(inputs_dev, meta, precision: str = "f32"):
        return _run_tl(inputs_dev, None, meta)[0]

    def jvp_fn(inputs_dev, tangents_dev, meta, precision: str = "f32"):
        if precision == "f64":
            sstep = int(_scalar_val(meta["arg_specs"][2]))
            if sstep == 1:
                return {i: cp.zeros(inputs_dev[i].shape, dtype=cp.float64) for i in idxs}
            d4 = tangents_dev[4].astype(cp.float64, copy=True) if (tangents_dev and 4 in tangents_dev) else cp.zeros(inputs_dev[4].shape, dtype=cp.float64)
            out = {
                i: (tangents_dev[i].astype(cp.float64, copy=True) if (tangents_dev and i in tangents_dev) else cp.zeros(inputs_dev[i].shape, dtype=cp.float64))
                for i in (3, 4, 6, 7)
            }
            out[5] = d4.copy()
            return out
        return _run_tl(inputs_dev, tangents_dev, meta)[1]

    def bwd_fn(inputs_dev, cotangents_dev, meta, precision: str = "f32"):
        if precision == "f64":
            sstep = int(_scalar_val(meta["arg_specs"][2]))
            if sstep == 1:
                return {i: cp.zeros(inputs_dev[i].shape, dtype=cp.float64) for i in idxs}
            grads = {i: cp.zeros(inputs_dev[i].shape, dtype=cp.float64) for i in idxs}
            for i in (3, 4, 6, 7):
                if i in cotangents_dev:
                    grads[i] += cotangents_dev[i].astype(cp.float64, copy=False)
            if 5 in cotangents_dev:
                grads[4] += cotangents_dev[5].astype(cp.float64, copy=False)
            return grads
        mod = _get_special_mod()
        fn = mod.get_function("acoustic_prepare_v841_ad")
        grid, block = _grid_block(meta)
        sp = meta["arg_specs"]
        call = [_scalar_val(sp[0]), _scalar_val(sp[1]), _scalar_val(sp[2])]
        grads = {}
        for i in idxs:
            vin = inputs_dev[i]
            gy = cotangents_dev[i] if i in cotangents_dev else cp.zeros_like(vin)
            gx = cp.empty_like(vin)
            grads[i] = gx
            call.extend([vin, np.uint64(0), gy, gx])
        fn(grid, block, tuple(call))
        return grads

    return AdKernelEntry("acoustic_prepare_v841", "mpas_dycore", idxs, idxs, idxs, fwd_fn, jvp_fn, bwd_fn, False, True)




def _make_clamp_wsm6_entry() -> AdKernelEntry:
    """``clamp_wsm6_v841_f32(count, apply_clamp, values, invalid)``, in place: with ``apply_clamp`` a value whose sign
    bit is set becomes +0 (the native post-transport clamp before phase two); without it the launch only validates.
    The derivative is the identity where the value is kept and zero where it is replaced: the branch the trajectory
    took, read from the sign bit of the value before the launch (a non-finite value is refused by the forward).

    THE BREAKAGE THIS PREVENTS: with no rule the engine ran the clamp as an unhandled kernel and carried the tangent
    of every clamped (negative) carrier through unchanged, so the coupled gfs_v17 step's phase two would have
    differentiated a clamp that the forward applies as a constant."""
    active_in = [2]
    active_out = [2]
    in_place = [2]

    def _clamped(inputs_dev, meta):
        n = int(_scalar_val(meta["arg_specs"][0]))
        apply = int(_scalar_val(meta["arg_specs"][1]))
        if not apply or n <= 0:
            return None, n
        return cp.signbit(inputs_dev[2].reshape(-1)[:n]), n

    def fwd_fn(inputs_dev, meta, precision: str = "f32"):
        out = inputs_dev[2].copy()
        m, n = _clamped(inputs_dev, meta)
        if m is not None:
            flat = out.reshape(-1)
            flat[:n] = cp.where(m, cp.zeros((), dtype=out.dtype), flat[:n])
        return {2: out}

    def jvp_fn(inputs_dev, tangents_dev, meta, precision: str = "f32"):
        dt = cp.float64 if precision == "f64" else cp.float32
        d = (tangents_dev[2].astype(dt, copy=True) if (tangents_dev and 2 in tangents_dev)
             else cp.zeros(inputs_dev[2].shape, dtype=dt))
        m, n = _clamped(inputs_dev, meta)
        if m is not None:
            flat = d.reshape(-1)
            flat[:n] = cp.where(m, 0.0, flat[:n])
        return {2: d}

    def bwd_fn(inputs_dev, cotangents_dev, meta, precision: str = "f32"):
        g = (cotangents_dev[2].astype(cp.float64, copy=True) if 2 in cotangents_dev
             else cp.zeros(inputs_dev[2].shape, dtype=cp.float64))
        m, n = _clamped(inputs_dev, meta)
        if m is not None:
            flat = g.reshape(-1)
            flat[:n] = cp.where(m, 0.0, flat[:n])
        return {2: g}

    return AdKernelEntry("clamp_wsm6_v841_f32", "mpas_couple", active_in, active_out, in_place, fwd_fn, jvp_fn,
                         bwd_fn, False, True)


def _make_add_lagged_diabatic_entry() -> AdKernelEntry:
    """``add_lagged_diabatic_theta_v842_f32(nlev, ncells, rho, diabatic_theta, tend_rt)``: every RK stage's theta
    tendency gains ``rho * diabatic_theta`` (the previous step's microphysics heating, MPAS rt_diabatic_tend), in
    place.  Linear in the heating, bilinear in rho: d tend += d rho * heating + rho * d heating.

    THE BREAKAGE THIS PREVENTS: with no rule the compiled engine ran the carry as an unhandled kernel, so the coupled
    gfs_v17 step's derivative lost the lagged heating's whole effect on the next step (and rho's share in it)
    while the forward carried it."""
    active_in = [2, 3, 4]
    active_out = [4]
    in_place = [4]

    def _n(meta):
        sp = meta["arg_specs"]
        return int(_scalar_val(sp[0])) * int(_scalar_val(sp[1]))

    def fwd_fn(inputs_dev, meta, precision: str = "f32"):
        n = _n(meta)
        out = inputs_dev[4].copy()
        f = out.reshape(-1)
        f[:n] = f[:n] + inputs_dev[2].reshape(-1)[:n] * inputs_dev[3].reshape(-1)[:n]
        return {4: out}

    def jvp_fn(inputs_dev, tangents_dev, meta, precision: str = "f32"):
        n = _n(meta)
        dt = cp.float64 if precision == "f64" else cp.float32
        tangents_dev = tangents_dev or {}
        d = (tangents_dev[4].astype(dt, copy=True) if 4 in tangents_dev
             else cp.zeros(inputs_dev[4].shape, dtype=dt))
        f = d.reshape(-1)
        rho = inputs_dev[2].reshape(-1)[:n].astype(dt)
        heat = inputs_dev[3].reshape(-1)[:n].astype(dt)
        if 2 in tangents_dev:
            f[:n] += tangents_dev[2].reshape(-1)[:n].astype(dt) * heat
        if 3 in tangents_dev:
            f[:n] += rho * tangents_dev[3].reshape(-1)[:n].astype(dt)
        return {4: d}

    def bwd_fn(inputs_dev, cotangents_dev, meta, precision: str = "f32"):
        n = _n(meta)
        g = (cotangents_dev[4].astype(cp.float64, copy=True) if 4 in cotangents_dev
             else cp.zeros(inputs_dev[4].shape, dtype=cp.float64))
        g_rho = cp.zeros(inputs_dev[2].shape, dtype=cp.float64)
        g_heat = cp.zeros(inputs_dev[3].shape, dtype=cp.float64)
        gf = g.reshape(-1)[:n]
        g_rho.reshape(-1)[:n] = gf * inputs_dev[3].reshape(-1)[:n].astype(cp.float64)
        g_heat.reshape(-1)[:n] = gf * inputs_dev[2].reshape(-1)[:n].astype(cp.float64)
        return {2: g_rho, 3: g_heat, 4: g}

    return AdKernelEntry("add_lagged_diabatic_theta_v842_f32", "mpas_dycore", active_in, active_out, in_place,
                         fwd_fn, jvp_fn, bwd_fn, False, True)


def _build_registry() -> dict[str, AdKernelEntry]:
    reg: dict[str, AdKernelEntry] = {}
    # 5 special analytical entries
    for entry in (
        _make_prep_mass_entry(),
        _make_couple_cells_entry(),
        _make_recover_wsm6_entry(),
        _make_enforce_rw_endpoints_entry(),
        _make_acoustic_prepare_entry(),
        _make_clamp_wsm6_entry(),
        _make_add_lagged_diabatic_entry(),
    ):
        reg[entry.name] = entry

    # 63 cuda-ad-gen generated entries
    manifest = _get_manifest()
    family_map = {
        "mpas_prep_gen": "mpas_prep",
        "mpas_couple_gen": "mpas_couple",
        # the physics' tendencies on their way to the coupling (tools/ad/gen_external_tendency_rule.py)
        "mpas_external_tendency": "mpas_couple",
    }
    for kname, info in manifest.items():
        stem = info["stem"]
        fam = family_map.get(stem, "mpas_dycore")
        reg[kname] = _make_generated_entry(kname, fam, stem, info["meta"])
    return reg


def load_registry() -> dict[str, AdKernelEntry]:
    """A fresh registry of the compiled derivative rules (closures only; nothing is compiled until a rule runs).

    The engine holds the registry it was given; nothing here keeps one alive after the engine closes."""
    return _build_registry()


def release_module_state() -> None:
    """Drop every compiled module, kernel and scratch buffer this module holds (called when the engine closes).

    The forward forecast never launches a kernel from these modules; this keeps the adjoint's NVRTC modules and its
    tape scratch from outliving the adjoint object."""
    global _SCATTER_FN, _SPECIAL_MOD, _MANIFEST_CACHE, PARALLEL_SCATTER_CALLS
    _MOD_CACHE.clear()
    _SCATTER_FN = None
    _SPECIAL_MOD = None
    _MANIFEST_CACHE = None
    PARALLEL_SCATTER_CALLS = 0
    _TAPES.pools = {}
    _det_scatter.release_module_state()


__all__ = [
    "release_module_state",
    "load_registry",
    "AdKernelEntry",
    "NON_DIFF_KERNELS",
    "STATIC_INIT_KERNELS",
]
