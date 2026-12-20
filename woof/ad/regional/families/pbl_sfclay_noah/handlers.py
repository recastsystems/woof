# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's YSU, revised MM5 surface-layer and Noah kernels.
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""Reverse-Mode Adjoint & Tangent-Linear Handlers for
WOOF-ArWen Regional (woof) Family 5: pbl_sfclay_noah.

Differentiates the 8 woof kernels :
  1. sfclay::sfclay_column
  2. rawmodule::noah_forcing
  3. noah::noah_column
  4. noah::noah_seaice_column
  5. rawmodule::noah_rain_clear
  6. rawmodule::noah_sfcdiags
  7. ysu_480::ysu_column
  8. ysu_validation::ysu_validate_outputs

Exports:
  HANDLERS: dict[str, Callable] mapping func_name -> bwd_handler(meta_launch, pre_args, cotangents_out, grads_in)
  JVP_HANDLERS: dict[str, Callable] mapping func_name -> jvp_handler(meta_launch, pre_args, tangents_in) -> jvp_out
  LAST_TAPE_STATS: dict[str, dict] recording peak_nodes & overflow from the most recent backward run.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import cupy as cp
import numpy as np

from woof.ad.regional.precision import AD_SINGLE_PREAMBLE, W, load_unit

LOCAL_DIR = Path(__file__).resolve().parent
GEN_DIR = LOCAL_DIR / "generated"
RUST_AD_CUDA = Path(__file__).resolve().parents[3] / "headers"


def _nvrtc_opts() -> tuple[str, ...]:
    """The generated kernels' options: one source, its arithmetic set by ``AD_REAL``."""
    return ("-std=c++17", f"-DAD_REAL={W.ctype}", f"-I{RUST_AD_CUDA}", f"-I{LOCAL_DIR}",
            "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1", *W.ad_options)

# Shared lookup table indices in noah_column that are read by all threads (constant physics tables)
CONSTANT_ARGUMENTS = _SHARED_READONLY_TABLES = {
    "noah_column": {57, 58, 59, 60},  # vegtbl, soiltbl, genp, dzs
}

# Diagnostic/output scratch int buffers that must not mutate pre_args during backward/JVP
_SCRATCH_PASSIVE_PTRS = {
    "noah_column": {56},          # ebal_a
    "noah_seaice_column": {34},   # fatal
    "ysu_column": {30, 38},       # kpbl_out, cloudflg_out
}

# Per-kernel workspace arg index (allocated as array of ad_t structs in AD/TL)
_AD_WORKSPACE_ARG = {
    "ysu_column": 43,  # ws
}

# Kernels that take a first-column offset (col = blockDim.x * blockIdx.x + threadIdx.x + col0):
# their adjoint runs in column chunks, so the tape holds one chunk, not the whole domain.  YSU's
# tape is about 16k nodes (32 B each) per column at 49 levels: 21 GB for 200 x 200 columns at
# once, 84 GB for 400 x 400.
_COL0_ARG = {
    "ysu_column": 45,  # col0
}
#: nodes the tape of one chunk may hold (2**27 nodes = 4.3 GB).  WOOF_AD_REGIONAL_TAPE_CHUNK_GB sets
#: it for a smaller card: each column's reverse is its own, so the chunking changes no byte.
_CHUNK_TAPE_NODES = (int(float(__import__("os").environ["WOOF_AD_REGIONAL_TAPE_CHUNK_GB"]) * 1e9) // 32
                     if __import__("os").environ.get("WOOF_AD_REGIONAL_TAPE_CHUNK_GB") else 1 << 27)

LAST_TAPE_STATS: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Reusable GPU Wengert tape pool (keeps peak VRAM well under 3 GB)
# ---------------------------------------------------------------------------
class _TapePool:
    """One tape for whichever generated adjoint runs, sized by threads x nodes of that launch.

    The buffers grow to the largest product any launch has needed (not to
    the largest thread count times the largest node count seen separately:
    surface-layer and land kernels run one thread per column of the whole
    domain with short tapes, the boundary layer fewer threads with long
    ones).  Each kernel starts from the tape length that last sufficed for
    it, so a short column does not reserve a long one.
    """

    def __init__(self) -> None:
        self.capacity = 0            # bytes of tape (nodes and their adjoints)
        self.max_threads = 0
        self.nodes: cp.ndarray | None = None
        self.adj: cp.ndarray | None = None
        self.overflow: cp.ndarray | None = None
        self.thread_n_nodes: cp.ndarray | None = None
        self.peak_nodes: cp.ndarray | None = None

    def ensure(self, n_threads: int, max_nodes: int) -> None:
        # 32 B a node in double (RevNode<double> 24 B and its adjoint 8 B), 20 B in single (16 B and 4 B)
        count = int(n_threads) * int(max_nodes)
        need = (count * W.node_bytes, count * W.itemsize)
        if self.nodes is None or need[0] > self.nodes.nbytes or need[1] > self.adj.nbytes:
            self.nodes = self.adj = None
            self.capacity = 0
            # Record the size only once both buffers exist: if the second allocation fails, the
            # next launch must not be told the first (or none) holds `need` nodes.
            nodes = cp.empty(need[0], dtype=cp.uint8)
            adj = cp.empty((need[1] + 7) // 8, dtype=cp.float64)        # double words in either arithmetic
            self.nodes, self.adj, self.capacity = nodes, adj, sum(need)
        if self.overflow is None:
            self.overflow = cp.zeros(1, dtype=cp.int32)
            self.peak_nodes = cp.zeros(1, dtype=cp.uint32)
        else:
            self.overflow.fill(0)
            self.peak_nodes.fill(0)
        if self.thread_n_nodes is None or n_threads > self.max_threads:
            threads = max(self.max_threads, int(n_threads))
            self.thread_n_nodes = cp.zeros(threads, dtype=cp.uint32)
            self.max_threads = threads


#: per kernel, the tape length (nodes per thread) that last sufficed
_TAPE_NODES_THAT_SUFFICED: dict = {}


_TAPE_POOL = _TapePool()
_MODULE_CACHE: dict[tuple[str, str], tuple[cp.RawKernel, dict]] = {}
_WS_CACHE: dict[tuple[str, int], cp.ndarray] = {}


def _get_generated_kernel(stem: str, kernel_name: str, mode: str,
                          held: tuple[str, ...] = ()) -> tuple[cp.RawKernel, dict]:
    key = (stem, mode, W.name) if not held else (stem, mode, W.name, held)
    cached = _MODULE_CACHE.get(key)
    if cached is not None:
        return cached
    cu_path = GEN_DIR / f"{stem}_{mode}.cu"
    meta_path = GEN_DIR / f"{stem}_ad_meta.json"
    if not cu_path.exists():
        raise FileNotFoundError(
            f"Generated CUDA file missing: {cu_path}. Run build_ad_kernels.py first."
        )
    meta = json.loads(meta_path.read_text())
    kmeta = next(k for k in meta["kernels"] if k["name"] == kernel_name)
    code = cu_path.read_text()
    if held:
        code = ysu_held_source(code, held)
    if W.name == "f32":
        code = AD_SINGLE_PREAMBLE + code
    opts = _nvrtc_opts()
    mod = cp.RawModule(code=code, options=opts)
    mod.compile()
    from woof.certify.kernel_manifest import record_module
    name = f"woof.ad.regional:{stem}_{mode}" + ("" if not held else "+held:" + ",".join(held))
    record_module(name + W.suffix, source=code, options=opts, module=mod)
    fn = mod.get_function(f"{kernel_name}_{mode}")
    _MODULE_CACHE[key] = (fn, kmeta)
    return fn, kmeta


def _get_ws_buf(tag: str, n_elems: int, elem_bytes: int) -> cp.ndarray:
    key = (tag, n_elems * elem_bytes)
    buf = _WS_CACHE.get(key)
    if buf is None:
        buf = cp.empty(n_elems * elem_bytes, dtype=cp.uint8)
        _WS_CACHE[key] = buf
    return buf


def _to_f64_contig(arr: cp.ndarray) -> cp.ndarray:
    if arr.dtype == W.dtype and arr.flags.c_contiguous:
        return arr
    return cp.ascontiguousarray(arr, dtype=W.dtype)


def _null_ptr() -> np.uint64:
    return np.uint64(0)


def _grid_block_threads(meta_launch: dict) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    grid = tuple(int(x) for x in meta_launch["grid"])
    block = tuple(int(x) for x in meta_launch["block"])
    n_threads = math.prod(grid) * math.prod(block)
    return grid, block, n_threads


def _make_generated_bwd(stem: str, kernel_name: str, init_max_nodes: int = 32768,
                        held: tuple[str, ...] = ()) -> Callable:
    shared_tables = _SHARED_READONLY_TABLES.get(kernel_name, set())
    scratch_ptrs = _SCRATCH_PASSIVE_PTRS.get(kernel_name, set())
    ws_idx = _AD_WORKSPACE_ARG.get(kernel_name, None)

    def bwd_handler(meta_launch, pre_args, cotangents_out, grads_in):
        fn, kmeta = _get_generated_kernel(stem, kernel_name, "ad", held)
        grid, block, n_threads = _grid_block_threads(meta_launch)
        args_spec = kmeta["args"]
        assert len(args_spec) == len(pre_args), (
            f"{kernel_name}: meta args len {len(args_spec)} != pre_args len {len(pre_args)}"
        )

        # Prepare FP64 views for inputs/cotangents and FP64 accumulators for grads_in
        f64_in: dict[int, cp.ndarray] = {}
        f64_gy: dict[int, cp.ndarray] = {}
        tmp_grads: dict[int, cp.ndarray] = {}
        keepalive: list = []

        for idx, spec in enumerate(args_spec):
            role = spec["role"]
            if role in ("in", "inout"):
                f64_in[idx] = _to_f64_contig(pre_args[idx])
                if idx in grads_in and idx not in shared_tables:
                    # always a separate accumulator: a launch whose tape overflows has already
                    # added the columns that finished before the flag was set, so it is
                    # discarded whole and the launch repeated with a longer tape
                    tmp_grads[idx] = cp.zeros(grads_in[idx].shape, dtype=W.dtype)
            if role in ("out", "inout"):
                if idx in cotangents_out and cotangents_out[idx] is not None:
                    f64_gy[idx] = _to_f64_contig(cotangents_out[idx])

        max_nodes = _TAPE_NODES_THAT_SUFFICED.get(kernel_name if W.name == "f64" else (kernel_name, "f32"),
                                                  min(init_max_nodes, 2048))
        col0_idx = _COL0_ARG.get(kernel_name)
        bx = int(block[0]) if block else 1
        while True:
            # one launch over the whole grid, or (a col0 kernel) one launch per column chunk
            if col0_idx is None or len(grid) != 1:
                chunks = [(grid, n_threads, None)]
            else:
                per = max(bx, (_CHUNK_TAPE_NODES // max_nodes) // bx * bx)
                col0 = int(pre_args[col0_idx])
                chunks = []
                for c0 in range(0, n_threads, per):
                    nthr = min(per, n_threads - c0)
                    nblk = (nthr + bx - 1) // bx
                    chunks.append(((nblk,), nblk * bx, np.int32(col0 + c0)))
            launch_args: list = []
            col0_pos = None
            for idx, spec in enumerate(args_spec):
                role = spec["role"]
                if role == "in":
                    launch_args.append(f64_in[idx])
                    launch_args.append(tmp_grads[idx] if idx in tmp_grads else _null_ptr())
                elif role == "inout":
                    launch_args.append(f64_in[idx])
                    launch_args.append(_null_ptr())  # vout not needed in backward
                    launch_args.append(f64_gy[idx] if idx in f64_gy else _null_ptr())
                    launch_args.append(tmp_grads[idx] if idx in tmp_grads else _null_ptr())
                elif role == "out":
                    launch_args.append(_null_ptr())  # vout not needed in backward
                    launch_args.append(f64_gy[idx] if idx in f64_gy else _null_ptr())
                elif role == "passive_ptr":
                    if idx == ws_idx:
                        # sizeof(RevVar<double>) == 24 bytes (allocate 32B/elem for alignment margin)
                        ws_buf = _get_ws_buf(f"{kernel_name}_ad_ws", int(pre_args[idx].size), 32)
                        launch_args.append(ws_buf)
                    elif idx in scratch_ptrs:
                        scr = cp.empty_like(pre_args[idx])
                        keepalive.append(scr)
                        launch_args.append(scr)
                    else:
                        launch_args.append(pre_args[idx])
                elif role == "passive_scalar":
                    if idx == col0_idx:
                        col0_pos = len(launch_args)
                    val = pre_args[idx]
                    if spec["type"] == "real":
                        launch_args.append(W.scalar(val))
                    else:
                        launch_args.append(val)
                else:
                    raise ValueError(f"Unknown role {role} at idx {idx}")

            ovf = peak = 0
            tape_threads = max(t for _, t, _ in chunks)
            for cgrid, cthreads, ccol0 in chunks:
                _TAPE_POOL.ensure(tape_threads, max_nodes)
                # RevTape::reverse_sweep returns before writing leaf adjoints once the overflow flag
                # is set, but columns that finished earlier have already written theirs: an
                # overflow therefore discards the whole attempt (tmp_grads) below.
                if ccol0 is not None:
                    launch_args[col0_pos] = ccol0
                # Trailing 8 RevTape arguments (_ad_use_atomic = 0: strictly column-disjoint!)
                fn(cgrid, block, tuple(launch_args) + (
                    _TAPE_POOL.nodes,
                    _TAPE_POOL.adj,
                    np.uint64(tape_threads),
                    np.uint32(max_nodes),
                    _TAPE_POOL.overflow,
                    np.int32(0),
                    _TAPE_POOL.thread_n_nodes,
                    _TAPE_POOL.peak_nodes,
                ))
                ovf = int(_TAPE_POOL.overflow.item())
                peak = max(peak, int(_TAPE_POOL.peak_nodes.item()))
                if ovf:
                    break
            if ovf == 0:
                LAST_TAPE_STATS[kernel_name] = {
                    "overflow": ovf,
                    "peak_nodes": peak,
                    "max_nodes": max_nodes,
                    "n_threads": n_threads,
                    "chunks": len(chunks),
                    "tape_bytes": tape_threads * max_nodes * (W.node_bytes + W.itemsize),
                }
                if W.name == "f32":
                    # what the longest column held, with room, where that is less than the power of two it ran with:
                    # more columns a launch.  A longer column overflows and the launch is repeated, as a first one's is.
                    _TAPE_NODES_THAT_SUFFICED[(kernel_name, "f32")] = min(
                        max_nodes, max(256, (peak * 5 // 4 + 63) // 64 * 64))
                else:
                    _TAPE_NODES_THAT_SUFFICED[kernel_name] = max_nodes
                break
            if max_nodes >= 262144:
                raise RuntimeError(
                    f"{kernel_name}_ad tape overflow even at max_nodes={max_nodes} (peak={peak})"
                )
            max_nodes *= 2
            for buf in tmp_grads.values():
                buf.fill(0.0)

        for idx, buf in tmp_grads.items():
            grads_in[idx][...] += buf.astype(grads_in[idx].dtype, copy=False)

    return bwd_handler


def _make_generated_jvp(stem: str, kernel_name: str, held: tuple[str, ...] = ()) -> Callable:
    scratch_ptrs = _SCRATCH_PASSIVE_PTRS.get(kernel_name, set())
    ws_idx = _AD_WORKSPACE_ARG.get(kernel_name, None)
    # the constant tables carry no tangent, as the reverse gives them no gradient (THE BREAKAGE THIS PREVENTS: a
    # tangent supplied for vegtbl/soiltbl/genp/dzs moved the outputs while the reverse never returned one)
    shared_tables = _SHARED_READONLY_TABLES.get(kernel_name, set())

    def jvp_handler(meta_launch, pre_args, tangents_in):
        fn, kmeta = _get_generated_kernel(stem, kernel_name, "tl", held)
        grid, block, _ = _grid_block_threads(meta_launch)
        args_spec = kmeta["args"]
        assert len(args_spec) == len(pre_args)

        f64_in: dict[int, cp.ndarray] = {}
        f64_din: dict[int, cp.ndarray] = {}
        jvp_out: dict[int, cp.ndarray] = {}
        keepalive: list = []

        for idx, spec in enumerate(args_spec):
            role = spec["role"]
            if role in ("in", "inout"):
                f64_in[idx] = _to_f64_contig(pre_args[idx])
                if idx in tangents_in and tangents_in[idx] is not None and idx not in shared_tables:
                    f64_din[idx] = _to_f64_contig(tangents_in[idx])
            if role == "inout":
                jvp_out[idx] = (f64_din[idx].copy() if idx in f64_din
                                else cp.zeros(pre_args[idx].shape, dtype=W.dtype))
            elif role == "out":
                jvp_out[idx] = cp.zeros(pre_args[idx].shape, dtype=W.dtype)

        launch_args: list = []
        for idx, spec in enumerate(args_spec):
            role = spec["role"]
            if role == "in":
                launch_args.append(f64_in[idx])
                launch_args.append(f64_din[idx] if idx in f64_din else _null_ptr())
            elif role == "inout":
                launch_args.append(f64_in[idx])
                launch_args.append(f64_din[idx] if idx in f64_din else _null_ptr())
                launch_args.append(_null_ptr())  # vout not needed
                launch_args.append(jvp_out[idx])
            elif role == "out":
                launch_args.append(_null_ptr())  # vout not needed
                launch_args.append(jvp_out[idx])
            elif role == "passive_ptr":
                if idx == ws_idx:
                    ws_buf = _get_ws_buf(f"{kernel_name}_tl_ws", int(pre_args[idx].size), 24)
                    launch_args.append(ws_buf)
                elif idx in scratch_ptrs:
                    scr = cp.empty_like(pre_args[idx])
                    keepalive.append(scr)
                    launch_args.append(scr)
                else:
                    launch_args.append(pre_args[idx])
            elif role == "passive_scalar":
                val = pre_args[idx]
                if spec["type"] == "real":
                    launch_args.append(W.scalar(val))
                else:
                    launch_args.append(val)
            else:
                raise ValueError(f"Unknown role {role} at idx {idx}")

        fn(grid, block, tuple(launch_args))
        return jvp_out

    return jvp_handler


# ---------------------------------------------------------------------------
# Exact FP64 AD & JVP handlers for small rawmodule / validation kernels
# ---------------------------------------------------------------------------
def _noah_forcing_bwd(meta_launch, pre_args, cotangents_out, grads_in):
    """Exact reverse-mode adjoint of woof/core/noah_forcing.py::noah_forcing.
    Forward:
      [10] sfcprs = 0.5 * (p_if0[0] + p_if1[1])
      [11] sfctmp = temperature0[2]
      [12] qv1    = qv0[3]
      [13] dz8w1  = dz0[4]
      [14] rib    = br[5]
      [15] sr     = use_scheme_sr[7] ? sr_scheme[6] : (t <= freezing ? 1 : 0)
      [16] rainbl = rainbl_in[16] + pending[9]
    """
    use_scheme_sr = int(pre_args[7])
    if 10 in cotangents_out:
        dy10 = _to_f64_contig(cotangents_out[10])
        if 0 in grads_in:
            grads_in[0][...] += 0.5 * dy10
        if 1 in grads_in:
            grads_in[1][...] += 0.5 * dy10
    for out_i, in_i in ((11, 2), (12, 3), (13, 4), (14, 5)):
        if out_i in cotangents_out and in_i in grads_in:
            grads_in[in_i][...] += _to_f64_contig(cotangents_out[out_i])
    if use_scheme_sr != 0 and 15 in cotangents_out and 6 in grads_in:
        grads_in[6][...] += _to_f64_contig(cotangents_out[15])
    if 16 in cotangents_out:
        dy16 = _to_f64_contig(cotangents_out[16])
        if 9 in grads_in:
            grads_in[9][...] += dy16
        if 16 in grads_in:
            grads_in[16][...] += dy16


def _noah_forcing_jvp(meta_launch, pre_args, tangents_in):
    use_scheme_sr = int(pre_args[7])
    shape = pre_args[0].shape
    z = lambda: cp.zeros(shape, dtype=W.dtype)
    g = lambda idx: _to_f64_contig(tangents_in[idx]) if idx in tangents_in else z()
    return {
        10: 0.5 * (g(0) + g(1)),
        11: g(2),
        12: g(3),
        13: g(4),
        14: g(5),
        15: g(6) if use_scheme_sr != 0 else z(),
        16: g(16) + g(9),
    }


def _noah_rain_clear_bwd(meta_launch, pre_args, cotangents_out, grads_in):
    """Exact reverse-mode adjoint of noah_rain_clear (rainbl=0, pending=0 -> zero derivative)."""
    return


def _noah_rain_clear_jvp(meta_launch, pre_args, tangents_in):
    return {
        0: cp.zeros(pre_args[0].shape, dtype=W.dtype),
        1: cp.zeros(pre_args[1].shape, dtype=W.dtype),
    }


def _ysu_validate_outputs_bwd(meta_launch, pre_args, cotangents_out, grads_in):
    """Exact no-op adjoint of read-only finiteness check ysu_validate_outputs."""
    return


def _ysu_validate_outputs_jvp(meta_launch, pre_args, tangents_in):
    return {}


_SFCDIAGS_AD_SRC = r"""
extern "C" __global__
void noah_sfcdiags_ad(
    const float* __restrict__ psfc, const float* __restrict__ tsk,
    const float* __restrict__ cqs2, const float* __restrict__ chs2,
    const float* __restrict__ qsfc, const float* __restrict__ qfx,
    const float* __restrict__ hfx, const float* __restrict__ qv1,
    const double* __restrict__ gy_q2, const double* __restrict__ gy_t2,
    const double* __restrict__ gy_th2,
    double* __restrict__ gx_psfc, double* __restrict__ gx_tsk,
    double* __restrict__ gx_cqs2, double* __restrict__ gx_chs2,
    double* __restrict__ gx_qsfc, double* __restrict__ gx_qfx,
    double* __restrict__ gx_hfx, double* __restrict__ gx_qv1,
    const float rd_f, const float cp_air_f, const float p0_f,
    const float rcp_f, const float active_floor_f,
    const long long ncol)
{
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;

    // Exact FP32 predicates matching gpuwm/core/noah_sfcdiags.py
    const float ps_f = psfc[c], ts_f = tsk[c];
    const float rho_f = __fdiv_rn(ps_f, __fmul_rn(rd_f, ts_f));
    const float cq_f = cqs2[c], ch_f = chs2[c];
    const bool q_active = cq_f >= active_floor_f;
    const bool t_active = ch_f >= active_floor_f;
    const float safe_cq_f = q_active ? cq_f : 1.0f;
    const float qs_f = qsfc[c];
    const float inv_f = __fsub_rn(qs_f, __fdiv_rn(qfx[c], __fmul_rn(rho_f, safe_cq_f)));
    const float diag_f = q_active ? inv_f : qs_f;
    const bool use_diag = (diag_f > 0.0f);

    // FP64 values & exact reverse sweep
    const double ps = (double)ps_f, ts = (double)ts_f;
    const double cq = (double)cq_f, ch = (double)ch_f;
    const double qs = (double)qs_f, qf = (double)qfx[c], hf = (double)hfx[c];
    const double rd = (double)rd_f, cp_air = (double)cp_air_f;
    const double p0 = (double)p0_f, rcp = (double)rcp_f;

    const double rho = ps / (rd * ts);
    const double temp = t_active ? (ts - hf / (rho * cp_air * ch)) : ts;
    const double exner_fac = pow(p0 / ps, rcp);

    const double g_q2 = gy_q2 ? gy_q2[c] : 0.0;
    const double g_t2 = gy_t2 ? gy_t2[c] : 0.0;
    const double g_th2 = gy_th2 ? gy_th2[c] : 0.0;

    // th2 = temp * (p0 / ps)^rcp
    const double g_temp = g_t2 + g_th2 * exner_fac;
    double g_ps = g_th2 * temp * (-rcp * exner_fac / ps);
    double g_ts = 0.0, g_cq = 0.0, g_ch = 0.0, g_qs = 0.0, g_qf = 0.0, g_hf = 0.0, g_qv1 = 0.0;
    double g_rho = 0.0;

    // t2 = t_active ? (ts - hf / (rho * cp_air * ch)) : ts
    g_ts += g_temp;
    if (t_active) {
        const double denom = rho * cp_air * ch;
        const double term = hf / denom;
        g_hf += g_temp * (-1.0 / denom);
        g_rho += g_temp * (term / rho);
        g_ch += g_temp * (term / ch);
    }

    // q2 = use_diag ? (q_active ? qs - qf / (rho * cq) : qs) : qv1
    if (use_diag) {
        g_qs += g_q2;
        if (q_active) {
            const double denom = rho * cq;
            const double term = qf / denom;
            g_qf += g_q2 * (-1.0 / denom);
            g_rho += g_q2 * (term / rho);
            g_cq += g_q2 * (term / cq);
        }
    } else {
        g_qv1 += g_q2;
    }

    // rho = ps / (rd * ts)
    g_ps += g_rho / (rd * ts);
    g_ts += g_rho * (-rho / ts);

    if (gx_psfc) gx_psfc[c] += g_ps;
    if (gx_tsk)  gx_tsk[c]  += g_ts;
    if (gx_cqs2) gx_cqs2[c] += g_cq;
    if (gx_chs2) gx_chs2[c] += g_ch;
    if (gx_qsfc) gx_qsfc[c] += g_qs;
    if (gx_qfx)  gx_qfx[c]  += g_qf;
    if (gx_hfx)  gx_hfx[c]  += g_hf;
    if (gx_qv1)  gx_qv1[c]  += g_qv1;
}

extern "C" __global__
void noah_sfcdiags_tl(
    const float* __restrict__ psfc, const float* __restrict__ tsk,
    const float* __restrict__ cqs2, const float* __restrict__ chs2,
    const float* __restrict__ qsfc, const float* __restrict__ qfx,
    const float* __restrict__ hfx, const float* __restrict__ qv1,
    const double* __restrict__ d_psfc, const double* __restrict__ d_tsk,
    const double* __restrict__ d_cqs2, const double* __restrict__ d_chs2,
    const double* __restrict__ d_qsfc, const double* __restrict__ d_qfx,
    const double* __restrict__ d_hfx, const double* __restrict__ d_qv1,
    double* __restrict__ d_q2, double* __restrict__ d_t2, double* __restrict__ d_th2,
    const float rd_f, const float cp_air_f, const float p0_f,
    const float rcp_f, const float active_floor_f,
    const long long ncol)
{
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;

    const float ps_f = psfc[c], ts_f = tsk[c];
    const float rho_f = __fdiv_rn(ps_f, __fmul_rn(rd_f, ts_f));
    const float cq_f = cqs2[c], ch_f = chs2[c];
    const bool q_active = cq_f >= active_floor_f;
    const bool t_active = ch_f >= active_floor_f;
    const float safe_cq_f = q_active ? cq_f : 1.0f;
    const float qs_f = qsfc[c];
    const float inv_f = __fsub_rn(qs_f, __fdiv_rn(qfx[c], __fmul_rn(rho_f, safe_cq_f)));
    const float diag_f = q_active ? inv_f : qs_f;
    const bool use_diag = (diag_f > 0.0f);

    const double ps = (double)ps_f, ts = (double)ts_f;
    const double cq = (double)cq_f, ch = (double)ch_f;
    const double qf = (double)qfx[c], hf = (double)hfx[c];
    const double rd = (double)rd_f, cp_air = (double)cp_air_f;
    const double p0 = (double)p0_f, rcp = (double)rcp_f;

    const double dps = d_psfc ? d_psfc[c] : 0.0;
    const double dts = d_tsk ? d_tsk[c] : 0.0;
    const double dcq = d_cqs2 ? d_cqs2[c] : 0.0;
    const double dch = d_chs2 ? d_chs2[c] : 0.0;
    const double dqs = d_qsfc ? d_qsfc[c] : 0.0;
    const double dqf = d_qfx ? d_qfx[c] : 0.0;
    const double dhf = d_hfx ? d_hfx[c] : 0.0;
    const double dqv = d_qv1 ? d_qv1[c] : 0.0;

    const double rho = ps / (rd * ts);
    const double drho = dps / (rd * ts) - (rho / ts) * dts;

    double dq2 = 0.0;
    if (use_diag) {
        dq2 = dqs;
        if (q_active) {
            const double denom = rho * cq;
            const double term = qf / denom;
            dq2 += -dqf / denom + term * (drho / rho + dcq / cq);
        }
    } else {
        dq2 = dqv;
    }

    const double temp = t_active ? (ts - hf / (rho * cp_air * ch)) : ts;
    double dt2 = dts;
    if (t_active) {
        const double denom = rho * cp_air * ch;
        const double term = hf / denom;
        dt2 += -dhf / denom + term * (drho / rho + dch / ch);
    }

    const double exner_fac = pow(p0 / ps, rcp);
    const double dth2 = dt2 * exner_fac + temp * (-rcp * exner_fac / ps) * dps;

    d_q2[c] = dq2;
    d_t2[c] = dt2;
    d_th2[c] = dth2;
}
"""

_SFCDIAGS_MOD: dict = {}


def _sfcdiags_fn(name: str):
    return load_unit(_SFCDIAGS_MOD, "noah_sfcdiags", _SFCDIAGS_AD_SRC,
                     ("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"),
                     "woof.ad.regional:noah_sfcdiags_ad").get_function(name)


def _noah_sfcdiags_bwd(meta_launch, pre_args, cotangents_out, grads_in):
    fn = _sfcdiags_fn("noah_sfcdiags_ad")
    grid, block, _ = _grid_block_threads(meta_launch)
    gy = [
        _to_f64_contig(cotangents_out[i]) if (i in cotangents_out and cotangents_out[i] is not None) else _null_ptr()
        for i in (8, 9, 10)
    ]
    tmp_g: dict[int, cp.ndarray] = {}
    gx = []
    for i in range(8):
        if i in grads_in:
            g = grads_in[i]
            if g.dtype == W.dtype and g.flags.c_contiguous:
                tmp_g[i] = g
            else:
                tmp_g[i] = cp.zeros(g.shape, dtype=W.dtype)
            gx.append(tmp_g[i])
        else:
            gx.append(_null_ptr())
    fn(
        grid, block,
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[4], pre_args[5], pre_args[6], pre_args[7],
            gy[0], gy[1], gy[2],
            gx[0], gx[1], gx[2], gx[3], gx[4], gx[5], gx[6], gx[7],
            np.float32(pre_args[11]), np.float32(pre_args[12]), np.float32(pre_args[13]),
            np.float32(pre_args[14]), np.float32(pre_args[15]), np.int64(pre_args[16]),
        ),
    )
    for i, buf in tmp_g.items():
        if buf is not grads_in[i]:
            grads_in[i][...] += buf.astype(grads_in[i].dtype)


def _noah_sfcdiags_jvp(meta_launch, pre_args, tangents_in):
    fn = _sfcdiags_fn("noah_sfcdiags_tl")
    grid, block, _ = _grid_block_threads(meta_launch)
    shape = pre_args[0].shape
    dx = [
        _to_f64_contig(tangents_in[i]) if (i in tangents_in and tangents_in[i] is not None) else _null_ptr()
        for i in range(8)
    ]
    dq2 = cp.zeros(shape, dtype=W.dtype)
    dt2 = cp.zeros(shape, dtype=W.dtype)
    dth2 = cp.zeros(shape, dtype=W.dtype)
    fn(
        grid, block,
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[4], pre_args[5], pre_args[6], pre_args[7],
            dx[0], dx[1], dx[2], dx[3], dx[4], dx[5], dx[6], dx[7],
            dq2, dt2, dth2,
            np.float32(pre_args[11]), np.float32(pre_args[12]), np.float32(pre_args[13]),
            np.float32(pre_args[14]), np.float32(pre_args[15]), np.int64(pre_args[16]),
        ),
    )
    return {8: dq2, 9: dt2, 10: dth2}


# ---------------------------------------------------------------------------
# Exported Handler Registries
# ---------------------------------------------------------------------------
HANDLERS: dict[str, Callable] = {
    "sfclay_column": _make_generated_bwd("sfclay", "sfclay_column", init_max_nodes=1024),
    "noah_column": _make_generated_bwd("noah_column", "noah_column", init_max_nodes=32768),
    "noah_seaice_column": _make_generated_bwd("noah_seaice", "noah_seaice_column", init_max_nodes=16384),
    "ysu_column": _make_generated_bwd("ysu_480", "ysu_column", init_max_nodes=32768),
    "noah_forcing": _noah_forcing_bwd,
    "noah_rain_clear": _noah_rain_clear_bwd,
    "noah_sfcdiags": _noah_sfcdiags_bwd,
    "ysu_validate_outputs": _ysu_validate_outputs_bwd,
}

JVP_HANDLERS: dict[str, Callable] = {
    "sfclay_column": _make_generated_jvp("sfclay", "sfclay_column"),
    "noah_column": _make_generated_jvp("noah_column", "noah_column"),
    "noah_seaice_column": _make_generated_jvp("noah_seaice", "noah_seaice_column"),
    "ysu_column": _make_generated_jvp("ysu_480", "ysu_column"),
    "noah_forcing": _noah_forcing_jvp,
    "noah_rain_clear": _noah_rain_clear_jvp,
    "noah_sfcdiags": _noah_sfcdiags_jvp,
    "ysu_validate_outputs": _ysu_validate_outputs_jvp,
}


# ---------------------------------------------------------------------------
# Held YSU switches (Adjoint(pbl_top="held"), Adjoint(cloud_top_mixing="held"))
# ---------------------------------------------------------------------------
# The generated YSU tangent and adjoint are edited at load time, never on disk
# (tools/ad/regional/regen.py --check keeps the files on disk equal to the
# generator's output).  Each edit replaces the derivative of the named
# quantities by zero (``ad_t(ad::ad_val(x))`` keeps the value, drops the
# derivative) at one anchor; an anchor that is not found exactly once stops,
# by name, rather than compile a kernel that holds less than it says.
_YSU_HOLDS = {
    # switch -> [(anchor lines, indent of the inserted lines, scalars held, column arrays held)]
    "cloud_top_mixing": [(
        ["            hgamt = ysu_max(hgamt, 0.0f) + ysu_max(hgamt2, 0.0f);",
         "            ad_t cg = -15.9f * us * us / ysu_pos(wspd[col], 1.0e-9f)",
         "                    * (wstar3 + wstar3_2)",
         "                    / ysu_pos(gfk_pow(wscale, 4.0f), 1.0e-20f);",
         "            hgamu = cg * u0;",
         "            hgamv = cg * v0;"],
        "            ",
        ("topdown_radsum", "wstar3_2", "wm2", "we", "wscale", "hgamt", "hgamq", "hgamu", "hgamv"), ())],
    "pbl_top": [(
        ["            hfxpbl /= courant;",
         "            qfxpbl /= courant;",
         "        }",
         "    }"],
        "    ",
        ("hpbl", "hfxpbl", "qfxpbl", "ufxpbl", "vfxpbl", "hgamt", "hgamq", "hgamu", "hgamv", "we", "wstar",
         "delta"),
        ("xkzm", "xkzh", "xkzq", "xkzml", "xkzhl", "zfacent", "entfac")), (
        ["        ad_t vconvlim = ysu_min(vconvnew, 1.0f);"], "        ", ("vconvlim",), ())],
}


def ysu_held_source(code: str, held: tuple[str, ...]) -> str:
    """The generated YSU source with the derivative of each held switch's quantities set to zero."""
    nl = chr(10)
    for switch in held:
        for anchor_lines, ind, scalars, columns in _YSU_HOLDS[switch]:
            anchor = nl.join(anchor_lines) + nl
            n = code.count(anchor)
            if n != 1:
                raise RuntimeError(f"YSU {switch}='held': its anchor is found {n} times in the generated "
                                   "source (expected once); the generated YSU changed and the hold must be "
                                   "placed again")
            lines = [f"{ind}{v} = ad_t(ad::ad_val({v}));" for v in scalars]
            if columns:
                lines.append(f"{ind}for (int _hk = 0; _hk < nz; ++_hk) {{")
                lines += [f"{ind}    {c}[_hk] = ad_t(ad::ad_val({c}[_hk]));" for c in columns]
                lines.append(f"{ind}}}")
            code = code.replace(anchor, anchor + nl.join(lines) + nl, 1)
    return code


_YSU_HELD_AD_CACHE: dict = {}
_YSU_HELD_ACTIVE_IN = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 15, 16)
_YSU_HELD_TILE_COLS = 65536
_YSU_HELD_LANES = 32
_YSU_HELD_SLOTS = 21


def _get_ysu_held_ad_kernel() -> cp.RawKernel:
    from woof.cuda_subnormals import MARKER, install
    install()
    cu_path = LOCAL_DIR / "ysu_held_ad.cu"
    code = MARKER + cu_path.read_text(encoding="utf-8")
    opts = ("-std=c++17", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1")
    return load_unit(_YSU_HELD_AD_CACHE, "ysu_held_ad", code, opts,
                     "woof.ad.regional:ysu_held_ad").get_function("ysu_column_held_ad")


def _ysu_held_both_bwd(meta_launch, pre_args, cotangents_out, grads_in):
    """Analytical FP64 reverse-mode adjoint of ysu_column under pbl_top='held', cloud_top_mixing='held'."""
    fn = _get_ysu_held_ad_kernel()
    grid, block, n_threads = _grid_block_threads(meta_launch)
    nz = int(pre_args[40])
    ny = int(pre_args[41])
    nx = int(pre_args[42])
    col0_base = int(pre_args[45])
    st = ny * nx
    n_cols = min(n_threads, max(0, st - col0_base))
    if n_cols <= 0:
        return

    active_out_indices = (23, 24, 25, 26, 27, 28, 31, 32)
    gy = {}
    for oi in active_out_indices:
        c = cotangents_out.get(oi)
        if c is not None:
            gy[oi] = _to_f64_contig(c)
    if not gy:
        return

    f64_in = [_to_f64_contig(pre_args[i]) for i in range(23)]
    direct_g = {}
    tmp_g = {}
    for idx in _YSU_HELD_ACTIVE_IN:
        if idx in grads_in:
            g = grads_in[idx]
            if g.dtype == W.dtype and g.flags.c_contiguous:
                direct_g[idx] = g
            else:
                buf = cp.zeros(g.shape, dtype=W.dtype)
                direct_g[idx] = buf
                tmp_g[idx] = buf

    wskp = nz + 1
    tile_cols = min(n_cols, _YSU_HELD_TILE_COLS)
    tile_blocks = (tile_cols + _YSU_HELD_LANES - 1) // _YSU_HELD_LANES
    ws_elems = tile_blocks * _YSU_HELD_SLOTS * wskp * _YSU_HELD_LANES
    ws_buf = _get_ws_buf("ysu_held_ad_ws", ws_elems, 8)

    dt = W.scalar(pre_args[35])
    topdown = np.int32(pre_args[39])
    nz32, ny32, nx32, wskp32 = np.int32(nz), np.int32(ny), np.int32(nx), np.int32(wskp)

    def _gptr(idx: int):
        return direct_g[idx] if idx in direct_g else _null_ptr()

    def _gyptr(idx: int):
        return gy[idx] if idx in gy else _null_ptr()

    base_args = [
        f64_in[0], _gptr(0),
        f64_in[1], _gptr(1),
        f64_in[2], _gptr(2),
        f64_in[3], _gptr(3),
        f64_in[4], _gptr(4),
        f64_in[5], _gptr(5),
        f64_in[6], _gptr(6),
        f64_in[7], _gptr(7),
        f64_in[8], _gptr(8),
        f64_in[9], _gptr(9),
        f64_in[10],
        f64_in[11], _gptr(11),
        f64_in[12],
        f64_in[13], _gptr(13),
        f64_in[14], _gptr(14),
        f64_in[15], _gptr(15),
        f64_in[16], _gptr(16),
        f64_in[17], f64_in[18], f64_in[19], f64_in[20], f64_in[21], f64_in[22],
        _gyptr(23), _gyptr(24), _gyptr(25), _gyptr(26),
        _gyptr(27), _gyptr(28), _gyptr(31), _gyptr(32),
        dt, topdown, nz32, ny32, nx32, ws_buf, wskp32,
        np.int32(0),
    ]

    for c0 in range(0, n_cols, tile_cols):
        cnt = min(tile_cols, n_cols - c0)
        nblk = (cnt + _YSU_HELD_LANES - 1) // _YSU_HELD_LANES
        base_args[-1] = np.int32(col0_base + c0)
        fn((nblk,), (_YSU_HELD_LANES,), tuple(base_args))

    for idx, buf in tmp_g.items():
        grads_in[idx][...] += buf.astype(grads_in[idx].dtype, copy=False)


def held_handlers(held: tuple[str, ...]) -> tuple[dict, dict]:
    """(adjoint, tangent-linear) handlers of ysu_column with the YSU switches in ``held`` held."""
    held = tuple(h for h in ("pbl_top", "cloud_top_mixing") if h in held)
    if not held:
        return {}, {}
    if "pbl_top" in held and "cloud_top_mixing" in held:
        bwd = _ysu_held_both_bwd
    else:
        bwd = _make_generated_bwd("ysu_480", "ysu_column", init_max_nodes=32768, held=held)
    return ({"ysu_column": bwd},
            {"ysu_column": _make_generated_jvp("ysu_480", "ysu_column", held=held)})
