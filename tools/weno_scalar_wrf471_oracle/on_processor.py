"""The transport kernels' strict text (``GPUWM_WRF_EXACT=1``) compiled by the host's C++ compiler.

A strict kernel uses IEEE binary32 and binary64 operations without contraction, so the host gives the
card's words.  No card and no CuPy.
"""
from __future__ import annotations

import ctypes
import functools
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

PRELUDE = """#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#define __device__
#define __global__
#define __forceinline__ inline
#define __noinline__
#define __restrict__ __restrict
#define __constant__ static const
#define __shared__ static thread_local
struct Place { int x, y, z; };
static thread_local Place blockIdx{0, 0, 0};
static const Place threadIdx{0, 0, 0}, blockDim{1, 1, 1};
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fma_rn(float a, float b, float c) { return fmaf(a, b, c); }
static inline double __ddiv_rn(double a, double b) { return a / b; }
static inline double __dmul_rn(double a, double b) { return a * b; }
static inline double __dadd_rn(double a, double b) { return a + b; }
static inline unsigned __ballot_sync(unsigned, bool) { return 1u; }
template <class T> static inline T __shfl_down_sync(unsigned, T v, int) { return v; }
template <class T> static inline T __shfl_up_sync(unsigned, T v, int) { return v; }
static inline void __syncthreads() {}
template <class T> static inline T min(T a, T b) { return b < a ? b : a; }
template <class T> static inline T max(T a, T b) { return a < b ? b : a; }
"""

STRICT = ("-DGPUWM_WRF_EXACT=1", "-DGPUWM_WRF_EXACT_C_ADVECTION=1", "-ffp-contract=off", "-O2", "-fno-tree-vectorize")


def _loop(text, name):
    found = re.search(r"void %s\((.*?)\)\s*\{" % name, text, re.S)
    arguments = re.sub(r"//[^\n]*", "", found[1])
    # The strict arm of a conditional argument list.
    arguments = re.sub(r"#if GPUWM_WRF_EXACT_C_ADVECTION\s*\n(.*?)#endif", r"\1", arguments, flags=re.S)
    names = [re.search(r"(\w+)\s*$", a)[1] for a in arguments.split(",")]
    return (f'extern "C" void over_{name}(int ni, int nj, int nk, {arguments}) {{\n'
            f"  for (int k = 0; k < nk; ++k) for (int j = 0; j < nj; ++j) for (int i = 0; i < ni; ++i) {{\n"
            f"    blockIdx.x = i; blockIdx.y = j; blockIdx.z = k; {name}({', '.join(names)}); }} }}\n")


@functools.lru_cache(maxsize=None)
def library(text, *kernels):
    """``text`` as a shared library with one loop a kernel, or None without a host compiler."""
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        return None
    folder = Path(tempfile.mkdtemp(prefix="weno-scalar-"))
    try:
        (folder / "unit.cc").write_text(PRELUDE + text + "".join(_loop(text, k) for k in kernels), encoding="utf-8")
        subprocess.run([compiler, *STRICT, "-shared", "-fPIC", "-w", "-std=c++17",
                        str(folder / "unit.cc"), "-o", str(folder / "unit.so")], check=True)
        return ctypes.CDLL(str(folder / "unit.so"))
    finally:
        shutil.rmtree(folder)


def run(lib, name, grid, *arguments):
    """Call kernel ``name`` over ``grid = (ni, nj, nk)``: arrays by pointer, float and int by value."""
    given = [ctypes.c_int(int(n)) for n in grid]
    for value in arguments:
        if isinstance(value, np.ndarray):
            if not value.flags.c_contiguous:
                raise ValueError("arrays must be contiguous")
            given.append(value.ctypes.data_as(ctypes.c_void_p))
        elif isinstance(value, (float, np.floating)):
            given.append(ctypes.c_float(value))
        else:
            given.append(ctypes.c_int(int(value)))
    getattr(lib, "over_" + name)(*given)
