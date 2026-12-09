#!/usr/bin/env python3
"""Hold the device's correctly rounded atan2f (cm_atan2f) to this host's glibc atan2f, word for word.

THE BREAKAGE THIS CATCHES: strict hex's YSU orographic drag (bl_gwdo.F90:338) picks one of eight wind sectors
from atan2(ubar, vbar) with NINT.  The pinned MPAS-A v8.4.2 reference runs on glibc 2.43, whose atan2f is
CORE-MATH's correctly rounded one.  A device atan2f one ULP away from it picks the other sector on a boundary
and every drag word of that column changes (the step-172 seed of the 60 km mesoscale_reference case).

usage: atan2f_cr_probe.py OUT.json [--pairs N] [--seed S]
Needs a GPU (CuPy) and a C compiler; run it on the reference host (glibc 2.43) through the card pool.
The host side is a two-line C program linked against the system libm, so the words are glibc's own.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

import numpy as np

HOST_C = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); FILE *g = fopen(argv[2], "wb");
    long n = atol(argv[3]);
    float *yx = malloc(sizeof(float) * 2 * n); float *r = malloc(sizeof(float) * n);
    if (fread(yx, sizeof(float), 2 * n, f) != (size_t)(2 * n)) return 2;
    for (long i = 0; i < n; ++i) r[i] = atan2f(yx[2 * i], yx[2 * i + 1]);
    fwrite(r, sizeof(float), n, g); fclose(f); fclose(g); return 0;
}
"""

DEVICE = r"""
extern "C" __global__ void probe(const float *yx, float *cm, float *td, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cm[i] = cm_atan2f(yx[2 * i], yx[2 * i + 1]);
    td[i] = td_atan2f(yx[2 * i], yx[2 * i + 1]);
}
"""


def pairs(n: int, seed: int) -> np.ndarray:
    """(y, x) pairs: random bit patterns, wind-like pairs, sector-boundary neighbours and special values."""
    rng = np.random.default_rng(seed)
    q = n // 4
    bits = rng.integers(0, 2**32, size=(q, 2), dtype=np.uint64).astype(np.uint32).view(np.float32)
    wind = rng.uniform(-80, 80, size=(q, 2)).astype(np.float32)
    small = (rng.uniform(-1, 1, size=(q, 2)) * np.float32(10.0) ** rng.integers(-8, 2, size=(q, 1))).astype(np.float32)
    # Sector boundaries of bl_gwdo.F90:338: wdir = atan2(u, v) + pi lands on (k + 1/2) * pi / 4.
    m = n - 3 * q
    angle = (-np.pi + (rng.integers(0, 8, m) + 0.5) * np.pi / 4).astype(np.float64)
    speed = rng.uniform(0.1, 60, m)
    u = (speed * np.sin(angle)).astype(np.float32)
    v = (speed * np.cos(angle)).astype(np.float32)
    jitter = rng.integers(-64, 65, size=(m, 2)).astype(np.int32)
    u = (u.view(np.int32) + jitter[:, 0]).view(np.float32)
    v = (v.view(np.int32) + jitter[:, 1]).view(np.float32)
    boundary = np.stack([u, v], axis=1)
    special = np.array([[0.0, 0.0], [-0.0, 0.0], [0.0, -0.0], [-0.0, -0.0], [np.inf, np.inf], [-np.inf, np.inf],
                        [np.inf, -np.inf], [1.0, np.inf], [1.0, -np.inf], [np.inf, 1.0], [np.nan, 1.0],
                        [1.0, np.nan], [1e-45, 3e38], [-1e-45, -3e38], [3e38, 1e-45], [1.0, 1.0]], np.float32)
    out = np.concatenate([bits, wind, small, boundary, special]).astype(np.float32)
    return np.ascontiguousarray(out)


def host_atan2f(yx: np.ndarray, work: Path) -> np.ndarray:
    src, exe = work / "host_atan2f.c", work / "host_atan2f"
    src.write_text(HOST_C)
    subprocess.run(["cc", "-O2", "-ffp-contract=off", "-fno-builtin", str(src), "-o", str(exe), "-lm"], check=True)
    yx.tofile(work / "in.bin")
    subprocess.run([str(exe), str(work / "in.bin"), str(work / "out.bin"), str(len(yx))], check=True)
    return np.fromfile(work / "out.bin", dtype=np.float32)


def device_source() -> str:
    from woof.hex.mpasphys import ysu_gwdo_v842 as ysu
    return ysu.cm_atan2f_source() + "\n" + ysu._device_math() + "\n" + DEVICE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out")
    parser.add_argument("--pairs", type=int, default=40_000_000)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    import cupy as cp
    from cupy.cuda.compiler import compile_using_nvrtc
    yx = pairs(args.pairs, args.seed)
    n = len(yx)
    with tempfile.TemporaryDirectory() as tmp:
        host = host_atan2f(yx, Path(tmp))
    result = {"pairs": n, "seed": args.seed, "glibc": platform.libc_ver(), "cpu": platform.processor(),
              "input_sha256": hashlib.sha256(yx.tobytes()).hexdigest(), "by_fmad": {}}
    for fmad in ("false", "true"):
        binary, _ = compile_using_nvrtc(device_source(), ("--std=c++17", f"--fmad={fmad}"), filename="probe.cu",
                                        cache_in_memory=True)
        module = cp.cuda.function.Module()
        module.load(binary.encode() if isinstance(binary, str) else binary)
        kernel = module.get_function("probe")
        d_yx = cp.asarray(yx)
        cm, td = cp.empty(n, cp.float32), cp.empty(n, cp.float32)
        kernel(((n + 255) // 256,), (256,), (d_yx, cm, td, np.int64(n)))
        cm, td = cm.get(), td.get()
        hw, cw, tw = host.view(np.uint32), cm.view(np.uint32), td.view(np.uint32)
        # NaN payloads are compared as NaN (glibc returns x + y; both sides keep a quiet NaN)
        nan = np.isnan(host)
        bad_cm = np.flatnonzero((cw != hw) & ~(nan & np.isnan(cm)))
        bad_td = np.flatnonzero((tw != hw) & ~(nan & np.isnan(td)))
        result["by_fmad"][fmad] = {
            "cm_atan2f_differ": int(bad_cm.size), "td_atan2f_differ": int(bad_td.size),
            "cm_examples": [[float(yx[i, 0]), float(yx[i, 1]), hex(int(hw[i])), hex(int(cw[i]))] for i in bad_cm[:8]],
            "td_examples": [[float(yx[i, 0]), float(yx[i, 1]), hex(int(hw[i])), hex(int(tw[i]))] for i in bad_td[:8]]}
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "by_fmad"} |
                     {f: {k: v for k, v in r.items() if not k.endswith("examples")} for f, r in result["by_fmad"].items()}))
    return 0 if all(r["cm_atan2f_differ"] == 0 for r in result["by_fmad"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
