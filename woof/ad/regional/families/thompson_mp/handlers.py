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
from typing import Any, Callable

import cupy as cp
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_CU_PATH = _HERE / "generated" / "thompson_ad_generated.cu"
_MANIFEST_PATH = _HERE / "generated" / "thompson_ad_manifest.json"
_RUST_AD_CUDA_DIR = _HERE.parents[2] / "headers"

# Reusable 512 MB scratch tape pool (16M nodes * 32 B/node = 512 MB, well below 10 GB)
_TOTAL_NODE_BUDGET = 16 * 1024 * 1024
_REV_NODE_F64_BYTES = 24  # sizeof(ad::RevNode<double>)

_MODULE: cp.RawModule | None = None
_MANIFEST: dict[str, dict[str, Any]] | None = None
_TAPE_POOL: dict[str, Any] = {}
_LAST_PEAK_NODES: dict[str, int] = {}


def _load_manifest() -> dict[str, dict[str, Any]]:
    global _MANIFEST
    if _MANIFEST is None:
        _MANIFEST = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    return _MANIFEST


def _get_module() -> cp.RawModule:
    global _MODULE
    if _MODULE is None:
        code = _CU_PATH.read_text(encoding="utf-8")
        opts = (
            "-std=c++17",
            f"-I{_RUST_AD_CUDA_DIR}",
            f"-I{_HERE}",
            "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1",
        )
        _MODULE = cp.RawModule(code=code, options=opts, backend="nvrtc")
        # Trigger compilation eagerly for clean error reporting
        _MODULE.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.ad.regional:thompson_ad_generated", source=code, options=opts, module=_MODULE)
    return _MODULE


def _get_tape_pool(max_threads: int) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    if "nodes" not in _TAPE_POOL:
        _TAPE_POOL["nodes"] = cp.empty(_TOTAL_NODE_BUDGET * _REV_NODE_F64_BYTES, dtype=cp.uint8)
        _TAPE_POOL["adj"] = cp.empty(_TOTAL_NODE_BUDGET, dtype=cp.float64)
        _TAPE_POOL["overflow"] = cp.zeros(1, dtype=cp.int32)
        _TAPE_POOL["peak"] = cp.zeros(1, dtype=cp.uint32)
        _TAPE_POOL["thread_n"] = cp.empty(max(max_threads, 65536), dtype=cp.uint32)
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


def _as_f32_contig(arr: cp.ndarray) -> cp.ndarray:
    if arr.dtype == cp.float32 and arr.flags.c_contiguous:
        return arr
    return cp.ascontiguousarray(arr, dtype=cp.float32)


def _as_f64_contig(arr: cp.ndarray) -> cp.ndarray:
    if arr.dtype == cp.float64 and arr.flags.c_contiguous:
        return arr
    return cp.ascontiguousarray(arr, dtype=cp.float64)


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
                out[oi] = cp.zeros(pre_args[oi].shape, dtype=cp.float64)
        elif func_name == "thompson_hydrometeor_column_mask":
            out[1] = cp.zeros(pre_args[1].shape, dtype=cp.float64)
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
                    gx = cp.zeros(val.shape, dtype=cp.float64)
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
                    gx = cp.zeros(val.shape, dtype=cp.float64)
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

        shared_reads = bool(entry["shared_reads"])
        use_atomic = np.int32(2 if shared_reads else 0)
        grad_ptrs_dev = (
            cp.asarray(grad_array_ptrs, dtype=cp.uint64) if shared_reads and grad_array_ptrs else None
        )

        max_nodes = int(entry.get("default_max_nodes", 2048))
        block_x = 128 if entry["mode"] == "col" else 256

        while True:
            chunk_cap = max(1, min(total_n, _TOTAL_NODE_BUDGET // max_nodes))
            nodes_buf, adj_buf, overflow_flag, thread_n_buf, peak_buf = _get_tape_pool(chunk_cap)
            overflow_flag.fill(0)
            peak_buf.fill(0)
            for gx in gx_temps.values():
                gx.fill(0.0)

            offset = 0
            while offset < total_n:
                cur = min(chunk_cap, total_n - offset)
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
            if max_nodes > _TOTAL_NODE_BUDGET:
                raise RuntimeError(f"Tape overflow in {func_name} even at max_nodes={max_nodes}")

        # Accumulate into caller's grads_in
        for oidx, gx in gx_temps.items():
            target = grads_in[oidx]
            if target.dtype == cp.float64:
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
                dout = din.copy() if din is not None else cp.zeros(val.shape, dtype=cp.float64)
                dout_map[oidx] = dout
                base_args.append(dout)
            elif role in ("out_3d", "out_2d", "out_2d_sub"):
                vin = _as_f32_contig(val)
                keepalive.append(vin)
                base_args.append(vin)
                dout = cp.zeros(val.shape, dtype=cp.float64)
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

for _fn in _ALL_18_FUNCS:
    if _fn in ("thompson_adapter_masks", "thompson_hydrometeor_column_mask"):
        HANDLERS[_fn] = _make_noop_bwd(_fn)
        JVP_HANDLERS[_fn] = _make_noop_jvp(_fn)
    else:
        HANDLERS[_fn] = _make_bwd_handler(_fn)
        JVP_HANDLERS[_fn] = _make_jvp_handler(_fn)
