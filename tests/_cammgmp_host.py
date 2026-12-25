"""CAMMGMP's kernel text run on the processor: g++ builds the text a card compiles, for one column.

For checks of the arithmetic that must not wait for a card.  The strict text gives native WRF's words here as it does on
a card; the default text is the binary32 form :mod:`woof.fp32_source` makes of it.
"""
from __future__ import annotations

import shutil
import subprocess

import numpy as np

SHIM = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __global__
#define __constant__
#define __restrict__
struct Dim3 { int x, y, z; };
static Dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, blockDim{1, 1, 1};
#define OP(T, name, expr) static inline T name(T a, T b) { return expr; }
OP(double, __dadd_rn, a + b) OP(double, __dsub_rn, a - b) OP(double, __dmul_rn, a * b) OP(double, __ddiv_rn, a / b)
OP(float, __fadd_rn, a + b) OP(float, __fsub_rn, a - b) OP(float, __fmul_rn, a * b) OP(float, __fdiv_rn, a / b)
static inline double __dsqrt_rn(double a) { return std::sqrt(a); }
static inline float __fsqrt_rn(float a) { return std::sqrt(a); }
static inline double __fma_rn(double a, double b, double c) { return std::fma(a, b, c); }
static inline float __fma_rn(float a, float b, float c) { return std::fma(a, b, c); }
static inline float __double2float_rn(double a) { return (float)a; }
template <class To, class From> static inline To bits(From a) { To r; memcpy(&r, &a, sizeof r); return r; }
static inline long long __double_as_longlong(double a) { return bits<long long>(a); }
static inline double __longlong_as_double(long long a) { return bits<double>(a); }
static inline int __float_as_int(float a) { return bits<int>(a); }
static inline float __int_as_float(int a) { return bits<float>(a); }
static inline unsigned __float_as_uint(float a) { return bits<unsigned>(a); }
static inline float __uint_as_float(unsigned a) { return bits<float>(a); }
static inline int __double2hiint(double a) { return (int)(bits<long long>(a) >> 32); }
static inline int __double2loint(double a) { return (int)bits<long long>(a); }
static inline double __hiloint2double(int h, int l) { return bits<double>(((long long)h << 32) | (unsigned)l); }
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
    return (unsigned long long)(((unsigned __int128)a * b) >> 64); }
static inline int __clzll(long long a) { return a ? __builtin_clzll(a) : 64; }
static inline int __clz(int a) { return a ? __builtin_clz(a) : 32; }
static inline int atomicMax(int* p, int v) { int old = *p; if (v > old) *p = v; return old; }
static inline unsigned long long atomicCAS(unsigned long long* p, unsigned long long was, unsigned long long v) {
    unsigned long long old = *p; if (old == was) *p = v; return old; }
"""

MAIN = r"""
int main(int argc, char** argv) {
    using Table = std::remove_const<std::remove_reference<decltype(UW_ESTBL[0])>::type>::type;
    static const double estbl[] = {@TABLE@};
    for (size_t i = 0; i < sizeof estbl / sizeof *estbl; ++i) ((Table*)UW_ESTBL)[i] = Table(estbl[i]);
    FILE* f = fopen(argv[1], "rb"); int head[2]; float real[4];
    if (fread(head, 4, 2, f) != 2 || fread(real, 4, 4, f) != 4) return 2;
    const int nz = head[0]; std::vector<std::vector<float>> a;
    for (int n : {@SIZES@}) { a.emplace_back(n); if (fread(a.back().data(), 4, n, f) != (size_t)n) return 3; }
    std::vector<@WORD@> pool(@SLOTS@ * (nz + 1)); int err = 0;
    cammgmp_columns(@ARGS@, 1, 0, 1, 1, nz, real[0], head[1], 0, 0, real[1], real[2], real[3],
                    pool.data(), @SLOTS@ * (nz + 1), &err);
    FILE* g = fopen(argv[2], "wb");
    for (size_t i = @FIRST_OUT@; i < a.size(); ++i) fwrite(a[i].data(), 4, a[i].size(), g);
    fclose(g); return err ? 10 + err : 0;
}
"""


def compiler():
    return shutil.which("g++")


def run_column(folder, inputs, inout, *, dt, itimestep, default_numerics,
               accum_mode=1.0e9, aitken_mode=3.0e8, coarse_mode=2.0e5):
    """One column through the kernel text of strict or default numerics; the in-out fields after the call."""
    from woof import fp32_source
    from woof.core.cam5_memory import (
        CAMMGMP_INOUT_2D, CAMMGMP_INOUT_3D, CAMMGMP_INPUTS, CAMMGMP_R8_SLOTS_PER_LEVEL)
    from woof.core.kernels import module_source
    from woof.core.uwpbl_constants import ESTBL

    # the kernel's own argument order: the interface pressure first, then the mass, interface and surface inputs
    order = ("p8w", "p_hyd", "t_phy", "pi_phy", "z", "tke", "kvh", "alt", "icwmrsh", "icwmrdp", "shfrc", "cmfmc",
             "cmfmc2", "ht", "xland", "snowh")
    assert set(order) == set(CAMMGMP_INPUTS)
    outs = (*CAMMGMP_INOUT_3D, *CAMMGMP_INOUT_2D)
    fields = [np.asarray(inputs[n], "<f4").ravel() for n in order] + [np.asarray(inout[n], "<f4").ravel() for n in outs]
    text = module_source("cammgmp")
    if default_numerics:
        text = fp32_source.rewrite(text, ("-std=c++17", "--ftz=false", "-DGPUWM_CAM_FAST=1"))
    main = MAIN
    for name, value in {"TABLE": ",".join(float(x).hex() for x in ESTBL), "SIZES": ",".join(str(f.size) for f in fields),
                        "ARGS": ", ".join(f"a[{i}].data()" for i in range(len(fields))), "FIRST_OUT": str(len(order)),
                        "WORD": "gpuwm_w64" if default_numerics else "double",
                        "SLOTS": str(CAMMGMP_R8_SLOTS_PER_LEVEL)}.items():
        main = main.replace(f"@{name}@", value)
    (folder / "column.cpp").write_text(SHIM + text + main)
    subprocess.run([compiler(), "-std=c++17", "-O1", "-ffp-contract=off", "-w",
                    *(("-DGPUWM_CAM_FAST=1",) if default_numerics else ()),
                    "-o", str(folder / "column"), str(folder / "column.cpp")], check=True, timeout=300)
    with open(folder / "in.bin", "wb") as f:
        f.write(np.array([inout["th"].size, itimestep], "<i4").tobytes())
        f.write(np.array([dt, accum_mode, aitken_mode, coarse_mode], "<f4").tobytes())
        for field in fields:
            f.write(field.tobytes())
    subprocess.run([str(folder / "column"), str(folder / "in.bin"), str(folder / "out.bin")], check=True, timeout=60)
    words, at, result = np.fromfile(folder / "out.bin", "<f4"), 0, {}
    for name in outs:
        size = np.asarray(inout[name]).size
        result[name] = words[at:at + size]
        at += size
    return result
