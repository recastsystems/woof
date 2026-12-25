# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's Thompson microphysics kernels (thompson.cu).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""Reverse-Mode (VJP) and Forward-Mode (JVP) Adjoint Module
for WOOF-ArWen Regional (woof) Thompson MP8, ALL 18 Kernels.

Exports:
    HANDLERS: dict[str, Callable]
        func_name -> bwd_handler(meta_launch, pre_args, cotangents_out, grads_in)
    JVP_HANDLERS: dict[str, Callable]
        func_name -> jvp_handler(meta_launch, pre_args, tangents_in) -> dict[int, cp.ndarray]
"""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Callable

import cupy as cp
import numpy as np

from woof.ad.regional.precision import AD_SINGLE_PREAMBLE, W, single_source

_HERE = pathlib.Path(__file__).resolve().parent
#: The limiter the forward compiled (woof.core.thompson_closed) -> its generated derivative and manifest
#: (tools/ad/regional/gen_thompson.py writes both forms).
_FORMS = {
    "wrf": (_HERE / "generated" / "thompson_ad_generated.cu", _HERE / "generated" / "thompson_ad_manifest.json"),
    "closed": (_HERE / "generated" / "thompson_ad_generated_closed.cu",
               _HERE / "generated" / "thompson_ad_manifest_closed.json"),
}
_CU_PATH, _MANIFEST_PATH = _FORMS["wrf"]
_RUST_AD_CUDA_DIR = _HERE.parents[2] / "headers"

# Reusable scratch tape pool: 16M nodes, 32 B a node in double (512 MB), 20 B in single
_TOTAL_NODE_BUDGET = 16 * 1024 * 1024
#: The same in single precision: 64M nodes (1.3 GB).  A sedimentation column's tape is up to 16,384 nodes, so the
#: smaller pool ran 1,024 columns a launch, under a hundredth of the threads the card holds.
_TOTAL_NODE_BUDGET_SINGLE = 64 * 1024 * 1024


def _node_budget() -> int:
    return _TOTAL_NODE_BUDGET if W.name == "f64" else _TOTAL_NODE_BUDGET_SINGLE

_MODULE: dict = {}
_MANIFEST: dict[str, dict[str, dict[str, Any]]] = {}
_TAPE_POOL: dict[str, Any] = {}
_LAST_PEAK_NODES: dict[str, int] = {}


def _form() -> str:
    """The limiter Thompson's forward compiles in this process, whose derivative the handlers take: ``closed``
    (the default of fast numerics at WOOF-ArWen's doors) or ``wrf`` (strict numerics, ``WOOF_THOMPSON_CLOSED=0``,
    a process outside the doors).  woof.core.thompson_closed decides it for the forward and the tape alike.

    THE BREAKAGE THIS PREVENTS (3.0.16 cut): the tape kept WRF's limiter while the forecast ran the closed
    one, so the adjoint's forward was not the user's (G1 failed for every Thompson case).  Now the forward
    runs the same limiter with and without the tape, and the derivative is of the limiter it ran.
    ``WOOF_MICRO_W30=1`` (experimental) rewrites Thompson further and has no derivative: refused by name."""
    from woof.core import micro_w30, thompson_closed
    if micro_w30.enabled():
        raise RuntimeError(f"{micro_w30.ENV}=1 (experimental) rewrites Thompson's limiting beyond the closed "
                           "limiter, and the regional adjoint has no derivative of it: unset it to record")
    return "closed" if thompson_closed.enabled() else "wrf"


def _load_manifest() -> dict[str, dict[str, Any]]:
    form = _form()
    man = _MANIFEST.get(form)
    if man is None:
        man = _MANIFEST[form] = json.loads(_FORMS[form][1].read_text(encoding="utf-8"))
    return man


#: What becomes single precision in the single build of the generated source: the derivative types and the
#: arrays of values, tangents and cotangents (their names start ``_ad_``).  The scheme's own double-precision
#: lookup tables and the double-precision decade index of the rain intercept stay as the forward has them.
_ACTIVE_DOUBLE = re.compile(r"(?<=ad::Dual<)double(?=>)|(?<=ad::RevVar<)double(?=>)|(?<=ad::RevNode<)double(?=>)"
                            r"|(?<=ad::RevTape<)double(?=>)|(?<=ad::RevSweepGuard<)double(?=>)"
                            r"|\bdouble(?=\s*\*\s*(?:__restrict__\s+)?_ad_)")
_SUPPORT_INCLUDE = '#include "thompson_ad_support.cuh"'


def _unit_text(form: str = "wrf") -> str:
    """The generated source of ``form`` for the arithmetic in force (in single, with its support header built in
    single too)."""
    code = _FORMS[form][0].read_text(encoding="utf-8")
    if W.name == "f64":
        return code
    if code.count(_SUPPORT_INCLUDE) != 1:
        raise RuntimeError("the generated Thompson adjoint no longer includes thompson_ad_support.cuh once")
    header = single_source((_HERE / "thompson_ad_support.cuh").read_text(encoding="utf-8"),
                           name="thompson_ad_support.cuh").replace("#pragma once", "")
    return AD_SINGLE_PREAMBLE + _ACTIVE_DOUBLE.sub("float", code).replace(_SUPPORT_INCLUDE, header)


def _get_module() -> cp.RawModule:
    form = _form()
    mod = _MODULE.get((W.name, form))
    if mod is None:
        from woof.certify.kernel_manifest import record_module
        code = _unit_text(form)
        opts = (
            "-std=c++17",
            f"-I{_RUST_AD_CUDA_DIR}",
            f"-I{_HERE}",
            "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1", *W.ad_options,
        )
        mod = cp.RawModule(code=code, options=opts, backend="nvrtc")
        # Trigger compilation eagerly for clean error reporting
        mod.compile()
        record_module("woof.ad.regional:thompson_ad_generated" + ("_closed" if form == "closed" else "") + W.suffix,
                      source=code, options=opts, module=mod)
        _MODULE[(W.name, form)] = mod
    return mod


def _get_tape_pool(max_threads: int) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    if _TAPE_POOL.get("real") != W.name:
        # one pool for the arithmetic in force: the other's is let go first
        _TAPE_POOL.clear()
        _TAPE_POOL["nodes"] = cp.empty(_node_budget() * W.node_bytes, dtype=cp.uint8)
        _TAPE_POOL["adj"] = cp.empty(_node_budget(), dtype=W.dtype)
        _TAPE_POOL["overflow"] = cp.zeros(1, dtype=cp.int32)
        _TAPE_POOL["peak"] = cp.zeros(1, dtype=cp.uint32)
        _TAPE_POOL["thread_n"] = cp.empty(max(max_threads, 65536), dtype=cp.uint32)
        _TAPE_POOL["real"] = W.name
    if _TAPE_POOL["thread_n"].size < max_threads:
        _TAPE_POOL["thread_n"] = cp.empty(max_threads, dtype=cp.uint32)
    return (
        _TAPE_POOL["nodes"],
        _TAPE_POOL["adj"],
        _TAPE_POOL["overflow"],
        _TAPE_POOL["thread_n"],
        _TAPE_POOL["peak"],
    )


def _total_threads(entry: dict[str, Any], pre_args: tuple) -> int:
    mode = entry["mode"]
    if mode == "point":
        return int(pre_args[entry["size_arg_idx"]])
    if mode == "col":
        if entry.get("ncol_arg_idx") is not None:
            return int(pre_args[entry["ncol_arg_idx"]])
        return int(pre_args[entry["ny_arg_idx"]]) * int(pre_args[entry["nx_arg_idx"]])
    return 0


#: Kernels whose only inputs two threads both read are read by threads of different levels of one column: kernel ->
#: the argument that holds the points of a level.  Run one level at a time their leaf adjoints are added directly,
#: in the order the serial scatter adds them (a level's words before the next level's), so the bytes are the same
#: and the launch takes a millisecond instead of the half second the scatter's one thread per array takes.
_LEVEL_AT_A_TIME = {"thompson_adapter_prepare": 22}


def _level_size(func_name: str, entry: dict, pre_args: tuple, grads_in) -> int:
    """The points of one level where the launch can go level by level, else 0 (a 1-D input shared by a whole
    level has its gradient asked for)."""
    idx = _LEVEL_AT_A_TIME.get(func_name)
    if idx is None or any(a["role"] == "in_1d" and pre_args[a["orig_idx"]].ndim == 1
                          and a["orig_idx"] in grads_in and grads_in[a["orig_idx"]] is not None
                          for a in entry["args"]):
        return 0
    return int(pre_args[idx])


def _as_f32_contig(arr: cp.ndarray) -> cp.ndarray:
    if arr.dtype == cp.float32 and arr.flags.c_contiguous:
        return arr
    return cp.ascontiguousarray(arr, dtype=cp.float32)


def _as_f64_contig(arr: cp.ndarray) -> cp.ndarray:
    if arr.dtype == W.dtype and arr.flags.c_contiguous:
        return arr
    return cp.ascontiguousarray(arr, dtype=W.dtype)


def _as_f64_table(arr: cp.ndarray) -> cp.ndarray:
    # Thompson lookup tables in live woof are Fortran-contiguous (order='F');
    # preserving exact memory layout avoids transposing table indices!
    # THE BREAKAGE THIS PREVENTS: a binary32 Fortran-order table was converted to C order, so the kernel's flat
    # offsets read other coefficients than the forward's.  The conversion keeps the table's own order.
    if arr.dtype == cp.float64 and (arr.flags.c_contiguous or arr.flags.f_contiguous):
        return arr
    if arr.flags.f_contiguous and not arr.flags.c_contiguous:
        return cp.asfortranarray(arr, dtype=cp.float64)
    return cp.ascontiguousarray(arr, dtype=cp.float64)


def _make_noop_bwd(func_name: str) -> Callable:
    def _bwd(meta_launch, pre_args, cotangents_out, grads_in):
        # Exact zero derivative for integer/binary mask-only kernels.
        return
    _bwd.__name__ = f"{func_name}_bwd"
    return _bwd


def _make_noop_jvp(func_name: str) -> Callable:
    def _jvp(meta_launch, pre_args, tangents_in):
        out = {}
        # Return zeros for mutated mask outputs if present in meta_launch
        if func_name == "thompson_adapter_masks":
            for oi in (3, 4):
                out[oi] = cp.zeros(pre_args[oi].shape, dtype=W.dtype)
        elif func_name == "thompson_hydrometeor_column_mask":
            out[1] = cp.zeros(pre_args[1].shape, dtype=W.dtype)
        return out
    _jvp.__name__ = f"{func_name}_jvp"
    return _jvp


def _make_bwd_handler(func_name: str) -> Callable:
    def _bwd(meta_launch, pre_args, cotangents_out: dict[int, cp.ndarray], grads_in: dict[int, cp.ndarray]):
        manifest = _load_manifest()
        entry = manifest[func_name]
        mod = _get_module()
        ad_kern = mod.get_function(entry["ad_name"])
        scatter_kern = mod.get_function("thompson_ad_deterministic_scatter_f64")

        total_n = _total_threads(entry, pre_args)
        if total_n <= 0:
            return

        null_ptr = np.uint64(0)
        # Prepare f64 cotangent buffers and fresh f64 temp gradient accumulators
        # (accumulating into fresh temps guarantees retry safety if tape overflows!)
        gy_map: dict[int, cp.ndarray] = {}
        for k, v in cotangents_out.items():
            if v is not None:
                gy_map[k] = _as_f64_contig(v)

        gx_temps: dict[int, cp.ndarray] = {}
        grad_array_ptrs: list[int] = []
        keepalive: list[Any] = []

        # Build base argument list (everything before chunk_offset)
        base_args: list[Any] = []
        for a in entry["args"]:
            oidx = a["orig_idx"]
            role = a["role"]
            val = pre_args[oidx]
            if role in ("in_3d", "in_2d", "in_1d"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
                if oidx in grads_in and grads_in[oidx] is not None:
                    gx = cp.zeros(val.shape, dtype=W.dtype)
                    gx_temps[oidx] = gx
                    base_args.append(gx)
                    grad_array_ptrs.append(int(gx.data.ptr))
                else:
                    base_args.append(null_ptr)
                    grad_array_ptrs.append(0)
            elif role in ("inout_3d", "inout_2d"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
                gy = gy_map.get(oidx)
                base_args.append(gy if gy is not None else null_ptr)
                if oidx in grads_in and grads_in[oidx] is not None:
                    gx = cp.zeros(val.shape, dtype=W.dtype)
                    gx_temps[oidx] = gx
                    base_args.append(gx)
                    grad_array_ptrs.append(int(gx.data.ptr))
                else:
                    base_args.append(null_ptr)
                    grad_array_ptrs.append(0)
            elif role in ("out_3d", "out_2d", "out_2d_sub"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
                gy = gy_map.get(oidx)
                base_args.append(gy if gy is not None else null_ptr)
            elif role in ("passive_in", "passive_out"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
            elif role == "table_f64":
                tbl = _as_f64_table(val)
                keepalive.append(tbl)
                base_args.append(tbl)
            elif role == "scalar_f32":
                base_args.append(np.float32(val))
            elif role == "scalar_i32":
                base_args.append(np.int32(val))
            elif role == "scalar_i64":
                base_args.append(np.int64(val))
            else:
                raise ValueError(f"Unknown role {role}")

        level = _level_size(func_name, entry, pre_args, grads_in)
        shared_reads = bool(entry["shared_reads"]) and not level
        use_atomic = np.int32(2 if shared_reads else 0)
        grad_ptrs_dev = (
            cp.asarray(grad_array_ptrs, dtype=cp.uint64) if shared_reads and grad_array_ptrs else None
        )

        max_nodes = int(entry.get("default_max_nodes", 2048))
        if W.name == "f32" and func_name in _LAST_PEAK_NODES:
            # sized by what this kernel's longest tape last held, with room: more threads fit the pool, and a longer
            # tape than that sets the overflow flag and the launch is repeated below, as a first one's would be
            max_nodes = min(max_nodes, max(64, (_LAST_PEAK_NODES[func_name] * 5 // 4 + 63) // 64 * 64))
        block_x = 128 if entry["mode"] == "col" else 256

        while True:
            chunk_cap = max(1, min(total_n, _node_budget() // max_nodes))
            nodes_buf, adj_buf, overflow_flag, thread_n_buf, peak_buf = _get_tape_pool(chunk_cap)
            overflow_flag.fill(0)
            peak_buf.fill(0)
            for gx in gx_temps.values():
                gx.fill(0.0)

            offset = 0
            while offset < total_n:
                cur = min(chunk_cap, total_n - offset)
                if level:
                    cur = min(cur, level - offset % level)
                grid_x = (cur + block_x - 1) // block_x
                launch_args = tuple(base_args) + (
                    np.int32(offset),
                    np.int32(cur),
                    nodes_buf,
                    adj_buf,
                    np.uint64(cur),
                    np.uint32(max_nodes),
                    overflow_flag,
                    use_atomic,
                    thread_n_buf,
                    peak_buf,
                )
                ad_kern((grid_x,), (block_x,), launch_args)
                if shared_reads and grad_ptrs_dev is not None and len(grad_array_ptrs) > 0:
                    n_arr = len(grad_array_ptrs)
                    scatter_kern(
                        (n_arr,),
                        (1,),
                        (
                            nodes_buf,
                            adj_buf,
                            thread_n_buf,
                            np.uint32(max_nodes),
                            np.uint64(cur),
                            grad_ptrs_dev,
                            np.int32(n_arr),
                        ),
                    )
                offset += cur

            if int(overflow_flag[0].item()) == 0:
                _LAST_PEAK_NODES[func_name] = int(peak_buf[0].item())
                break
            max_nodes *= 2
            if max_nodes > _node_budget():
                raise RuntimeError(f"Tape overflow in {func_name} even at max_nodes={max_nodes}")

        # Accumulate into caller's grads_in
        for oidx, gx in gx_temps.items():
            target = grads_in[oidx]
            if target.dtype == W.dtype:
                target += gx
            else:
                target += gx.astype(target.dtype)

    _bwd.__name__ = f"{func_name}_bwd"
    return _bwd


def _make_jvp_handler(func_name: str) -> Callable:
    def _jvp(meta_launch, pre_args, tangents_in: dict[int, cp.ndarray]) -> dict[int, cp.ndarray]:
        manifest = _load_manifest()
        entry = manifest[func_name]
        mod = _get_module()
        tl_kern = mod.get_function(entry["tl_name"])

        total_n = _total_threads(entry, pre_args)
        null_ptr = np.uint64(0)
        din_map: dict[int, cp.ndarray] = {
            k: _as_f64_contig(v) for k, v in tangents_in.items() if v is not None
        }
        dout_map: dict[int, cp.ndarray] = {}
        keepalive: list[Any] = []
        base_args: list[Any] = []

        for a in entry["args"]:
            oidx = a["orig_idx"]
            role = a["role"]
            val = pre_args[oidx]
            if role in ("in_3d", "in_2d", "in_1d"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
                din = din_map.get(oidx)
                base_args.append(din if din is not None else null_ptr)
            elif role in ("inout_3d", "inout_2d"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
                din = din_map.get(oidx)
                base_args.append(din if din is not None else null_ptr)
                dout = din.copy() if din is not None else cp.zeros(val.shape, dtype=W.dtype)
                dout_map[oidx] = dout
                base_args.append(dout)
            elif role in ("out_3d", "out_2d", "out_2d_sub"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
                dout = cp.zeros(val.shape, dtype=W.dtype)
                dout_map[oidx] = dout
                base_args.append(dout)
            elif role in ("passive_in", "passive_out"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
            elif role == "table_f64":
                tbl = _as_f64_table(val)
                keepalive.append(tbl)
                base_args.append(tbl)
            elif role == "scalar_f32":
                base_args.append(np.float32(val))
            elif role == "scalar_i32":
                base_args.append(np.int32(val))
            elif role == "scalar_i64":
                base_args.append(np.int64(val))

        if total_n > 0:
            block_x = 128 if entry["mode"] == "col" else 256
            grid_x = (total_n + block_x - 1) // block_x
            tl_kern((grid_x,), (block_x,), tuple(base_args) + (np.int32(0), np.int32(total_n)))
        return dout_map

    _jvp.__name__ = f"{func_name}_jvp"
    return _jvp


#: The kernel that gives ice arriving without a number its 5-micron crystals, and its cloud-ice argument
_TRACE_KERNEL, _TRACE_ARG = "thompson_frozen_vapor_cloud_network", 0


def _trace_split(pre_args):
    """``(small, raised)`` for the option ``trace_ice`` = Q > 0: the cells whose cloud ice is below Q, and the arguments
    with Q in them; None when the option is off."""
    from woof.ad.regional.options import current
    amount = np.float32(current().trace_ice)
    if not amount > 0.0:
        return None
    ice = pre_args[_TRACE_ARG]
    small = ice < amount
    raised = list(pre_args)
    raised[_TRACE_ARG] = cp.where(small, amount, ice)
    return small, tuple(raised)


def _trace_ice_bwd(base: Callable) -> Callable:
    """``base`` with the derivative to a trace of cloud ice taken at the amount asked for (options.trace_ice)."""
    def _bwd(meta_launch, pre_args, cotangents_out, grads_in):
        split = _trace_split(pre_args) if grads_in.get(_TRACE_ARG) is not None else None
        if split is None:
            return base(meta_launch, pre_args, cotangents_out, grads_in)
        small, raised = split
        target = grads_in[_TRACE_ARG]
        held, above = target.copy(), cp.zeros_like(target)
        # The recorder's map makes its entries when they are asked for, so it is handed on whole: a copy of it is empty,
        # and the derivative to temperature, vapour and every other input would be lost.
        base(meta_launch, pre_args, cotangents_out, grads_in)
        base(meta_launch, raised, cotangents_out, {_TRACE_ARG: above})
        target[...] = cp.where(small, held + above, target)
    _bwd.__name__ = base.__name__
    return _bwd


def _trace_ice_jvp(base: Callable) -> Callable:
    """The tangent-linear of :func:`_trace_ice_bwd`: the same two points, so the pair stays a transpose."""
    def _jvp(meta_launch, pre_args, tangents_in):
        split = _trace_split(pre_args) if tangents_in.get(_TRACE_ARG) is not None else None
        if split is None:
            return base(meta_launch, pre_args, tangents_in)
        small, raised = split
        d = tangents_in[_TRACE_ARG]
        zero = d.dtype.type(0)
        out = base(meta_launch, pre_args, {**tangents_in, _TRACE_ARG: cp.where(small, zero, d)})
        above = base(meta_launch, raised, {_TRACE_ARG: cp.where(small, d, zero)})
        return {k: v + above[k] for k, v in out.items()}
    _jvp.__name__ = base.__name__
    return _jvp


HANDLERS: dict[str, Callable] = {}
JVP_HANDLERS: dict[str, Callable] = {}

_ALL_18_FUNCS = [
    "thompson_adapter_prepare",
    "thompson_adapter_entry",
    "thompson_frozen_vapor_cloud_network",
    "thompson_warm_frozen_source_network",
    "thompson_adapter_masks",
    "thompson_cloud_saturation_adjust_with_presence",
    "thompson_hydrometeor_column_mask",
    "thompson_rain_evaporation_with_density_history_and_presence",
    "thompson_cloud_sediment_levels_64_with_density_and_masks",
    "thompson_ice_sediment_levels_64_with_density",
    "thompson_snow_sediment_levels_64_with_rain_profile_and_presence",
    "thompson_graupel_sediment_levels_64_with_density_and_column_mask_and_shadow",
    "thompson_rain_sediment_levels_64_with_presence",
    "thompson_final_phase_cleanup_with_columns",
    "thompson_classic_graupel_number_finalize",
    "thompson_effective_radius",
    "thompson_negative_vapour_fill",
    "thompson_adapter_finish",
]

#: The two launches of the closed fall (kernels/thompson_fall.cu), whose derivative is written out below.
OUT_INDICES = {"thompson_layer_air": {3}, "thompson_fall_air": {2, 3, 4}}


def _add(grads_in, index, value) -> None:
    target = grads_in.get(index)
    if target is not None:
        target += value.astype(target.dtype)


def _layer_air_parts(pre_args):
    """(air, d ln air / dT, d ln air / dp, d ln air / dqv) of thompson_layer_air."""
    t, p, qv = (pre_args[i].astype(W.dtype) for i in range(3))
    moist = 1.0 + qv * (461.6 / 287.0)
    return p / (287.0 * t * moist), -1.0 / t, 1.0 / p, -(461.6 / 287.0) / moist


def _layer_air_bwd(meta_launch, pre_args, cotangents_out, grads_in):
    ct = cotangents_out.get(3)
    if ct is None:
        return
    air, dt, dp, dq = _layer_air_parts(pre_args)
    ct = ct.astype(W.dtype) * air
    for index, part in enumerate((dt, dp, dq)):
        _add(grads_in, index, ct * part)


def _layer_air_jvp(meta_launch, pre_args, tangents_in):
    air, *parts = _layer_air_parts(pre_args)
    out = cp.zeros(air.shape, dtype=W.dtype)
    for index, part in enumerate(parts):
        if tangents_in.get(index) is not None:
            out += tangents_in[index].astype(W.dtype) * part * air
    return {3: out}


def _fall_air_parts(pre_args):
    """(layer air, rain's sign, factor, d factor / dT, d factor / dqv) of thompson_fall_air."""
    t, qv, own, rain = (pre_args[i].astype(W.dtype) for i in (0, 1, 2, 4))
    wet, sign = cp.maximum(qv, 1.0e-10) + 0.622, cp.sign(rain)
    slope = 287.04 / 0.622
    return own, sign, slope * t * wet, slope * wet, slope * t * (qv > 1.0e-10)


def _fall_air_bwd(meta_launch, pre_args, cotangents_out, grads_in):
    own, sign, factor, by_t, by_q = _fall_air_parts(pre_args)
    pressure, frozen, rain = (cotangents_out.get(i) for i in (2, 3, 4))
    back = cp.zeros(own.shape, dtype=W.dtype)
    if pressure is not None:
        pressure = pressure.astype(W.dtype)
        _add(grads_in, 0, pressure * own * by_t)
        _add(grads_in, 1, pressure * own * by_q)
        back += pressure * factor
    if frozen is not None:
        back += frozen.astype(W.dtype)
    if rain is not None:
        rain = rain.astype(W.dtype)
        back += rain * sign
        _add(grads_in, 4, rain * (sign == 0))       # a level without rain keeps what it held
    _add(grads_in, 2, back)


def _fall_air_jvp(meta_launch, pre_args, tangents_in):
    own, sign, factor, by_t, by_q = _fall_air_parts(pre_args)
    zero = cp.zeros(own.shape, dtype=W.dtype)
    t, qv, air, rain = ((zero if tangents_in.get(i) is None else tangents_in[i].astype(W.dtype)) for i in (0, 1, 2, 4))
    return {2: air * factor + own * (by_t * t + by_q * qv), 3: air.copy(), 4: air * sign + rain * (sign == 0)}


HANDLERS.update(thompson_layer_air=_layer_air_bwd, thompson_fall_air=_fall_air_bwd)
JVP_HANDLERS.update(thompson_layer_air=_layer_air_jvp, thompson_fall_air=_fall_air_jvp)

for _fn in _ALL_18_FUNCS:
    if _fn in ("thompson_adapter_masks", "thompson_hydrometeor_column_mask"):
        HANDLERS[_fn] = _make_noop_bwd(_fn)
        JVP_HANDLERS[_fn] = _make_noop_jvp(_fn)
    else:
        HANDLERS[_fn] = _make_bwd_handler(_fn)
        JVP_HANDLERS[_fn] = _make_jvp_handler(_fn)
HANDLERS[_TRACE_KERNEL] = _trace_ice_bwd(HANDLERS[_TRACE_KERNEL])
JVP_HANDLERS[_TRACE_KERNEL] = _trace_ice_jvp(JVP_HANDLERS[_TRACE_KERNEL])
