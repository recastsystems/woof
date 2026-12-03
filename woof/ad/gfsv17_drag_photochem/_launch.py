# SPDX-License-Identifier: Apache-2.0
"""Loading and launching the generated GFS v17 derivative kernels (woof/ad/gfsv17_drag_photochem/generated).

Calling convention of tools/ad/cuda-ad-gen (as woof.ad.regional's generated families use it):
tangent-linear ``in``/``out`` -> (value, tangent); adjoint ``in`` -> (value, gradient accumulator), ``out`` ->
(value or null, output cotangent); ``workspace`` -> an array of the derivative scalar type (Dual in the tangent,
RevVar in the adjoint) of the forward scratch's length; the adjoint takes the eight per-thread tape arguments last.
Every column is one thread with its own tape (no atomics: columns are disjoint).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

GEN = Path(__file__).resolve().parent / "generated"
PKG = Path(__file__).resolve().parent
HEADERS = Path(__file__).resolve().parents[1] / "headers"
OPTIONS = (
    "-std=c++17",
    "-DAD_REAL=double",
    "-DAD_TAPE_SOA",
    "-DAD_NOINLINE_PUSH",
    f"-I{HEADERS}",
    f"-I{PKG}",
    "--fmad=false",
    "-DGPUWM_AD_NO_CONTRACTION=1",
)
#: sizeof(Dual<double>) and sizeof(RevVar<double>), bytes per workspace element
DUAL_BYTES, REV_BYTES = 16, 24
#: sizeof(RevNode<double>) + its adjoint slot
NODE_BYTES = 32
OPTIONS_F32 = (
    "-std=c++17",
    "-DAD_REAL=float",
    "-DAD_PURE_FP32=1",
    "-DAD_TAPE_SOA",
    "-DAD_NOINLINE_PUSH",
    f"-I{HEADERS}",
    f"-I{PKG}",
    "--fmad=true",
    "-DGPUWM_AD_NO_CONTRACTION=1",
)


def meta(stem: str) -> dict:
    return json.loads((GEN / f"{stem}_ad_meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def module(stem: str, mode: str, device: int, precision: str = "float64"):
    import cupy as cp
    opts = OPTIONS_F32 if precision == "float32" else OPTIONS
    code = (GEN / f"{stem}_{mode}.cu").read_text(encoding="utf-8")
    with cp.cuda.Device(device):
        mod = cp.RawModule(code=code, options=opts)
        mod.compile()
    try:
        from woof.certify.kernel_manifest import record_module
        record_module(f"woof.ad.gfsv17_drag_photochem:{stem}_{mode}:{precision}", source=code, options=opts, module=mod)
    except Exception:  # noqa: BLE001 - the manifest is a record, never a gate on the launch
        pass
    return mod


def function(stem: str, kernel: str, mode: str, precision: str = "float64"):
    import cupy as cp
    return module(stem, mode, cp.cuda.Device().id, precision=precision).get_function(f"{kernel}_{mode}")


class Tape:
    """Per-thread Wengert tape for one adjoint launch, grown on overflow (the launch is then repeated)."""

    def __init__(self, precision: str = "float64"):
        self.precision = str(precision)
        self.node_bytes = 16 if self.precision == "float32" else 24
        self.total_node_bytes = 20 if self.precision == "float32" else 32
        self.nodes = self.adj = None
        self.capacity = 0
        self.threads = 0
        self.thread_n = None
        self.overflow = None
        self.peak = None
        self.max_nodes = {}

    def ensure(self, threads: int, max_nodes: int):
        import cupy as cp
        need = int(threads) * int(max_nodes)
        if self.nodes is None or need > self.capacity:
            self.nodes = self.adj = None
            self.nodes = cp.empty(need * self.node_bytes, dtype=cp.uint8)
            self.adj = cp.empty(need, dtype=(cp.float32 if self.precision == "float32" else cp.float64))
            self.capacity = need
        if self.thread_n is None or threads > self.threads:
            self.thread_n = cp.zeros(int(threads), dtype=cp.uint32)
            self.threads = int(threads)
        if self.overflow is None:
            self.overflow = cp.zeros(1, dtype=cp.int32)
            self.peak = cp.zeros(1, dtype=cp.uint32)
        self.overflow.fill(0)
        self.peak.fill(0)

    def launch(self, fn, key: str, grid, block, args: tuple, threads: int, zero_before=(), start: int = 4096,
               limit: int = 1 << 24):
        """Run ``fn`` until its tape fits; ``zero_before`` are the accumulators to clear before each try."""
        n = self.max_nodes.get(key, start)
        while True:
            for a in zero_before:
                a.fill(0)
            self.ensure(threads, n)
            fn(grid, block, tuple(args) + (self.nodes, self.adj, np.uint64(threads), np.uint32(n), self.overflow,
                                           np.int32(0), self.thread_n, self.peak))
            if int(self.overflow.item()) == 0:
                self.max_nodes[key] = n
                return {"max_nodes": n, "peak_nodes": int(self.peak.item()), "tape_bytes": threads * n * self.total_node_bytes}
            if n >= limit:
                raise RuntimeError(f"{key}: adjoint tape overflow at {n} nodes per column")
            n = min(limit, ((max(n + 1024, (n * 3) // 2) + 255) // 256) * 256)


TAPE = Tape("float64")
TAPE_F32 = Tape("float32")
