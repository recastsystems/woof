"""The shipped RUC land step on a processor: the text a card compiles, compiled by the host's C++ compiler.

``Columns`` holds the fields of ``n`` columns under LSMRUC's names and runs the six kernels of
``woof.core.ruc_fused.step`` over them, with the same tables, pointers and order.  No card and no CuPy.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np

PRELUDE = """#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
using std::isfinite; using std::isnan;
#define __device__
#define __global__
#define __constant__ static const
#define __forceinline__ inline
#define __noinline__
#define __restrict__ __restrict
#define __location__(x)
struct Place { unsigned x, y, z; };
static thread_local Place blockIdx{0, 0, 0}, threadIdx{0, 0, 0};
static const Place blockDim{1, 1, 1}, gridDim{1, 1, 1};
template <class T, class F> static inline T as_bits(F f) { T t; static_assert(sizeof(T) == sizeof(F), ""); memcpy(&t, &f, sizeof t); return t; }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fsqrt_rn(float a) { return sqrtf(a); }
static inline float __fma_rn(float a, float b, float c) { return fmaf(a, b, c); }
static inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
static inline double __dadd_rn(double a, double b) { return a + b; }
static inline double __dsub_rn(double a, double b) { return a - b; }
static inline double __dmul_rn(double a, double b) { return a * b; }
static inline double __ddiv_rn(double a, double b) { return a / b; }
static inline double __dsqrt_rn(double a) { return sqrt(a); }
static inline double __fma_rn(double a, double b, double c) { return fma(a, b, c); }
static inline float __double2float_rn(double a) { return (float)a; }
static inline long long __double2ll_rn(double a) { return llrint(a); }
static inline int __float2int_rz(float a) { return (int)a; }
static inline float __int2float_rn(int a) { return (float)a; }
static inline float __int_as_float(int a) { return as_bits<float>(a); }
static inline float __uint_as_float(unsigned a) { return as_bits<float>(a); }
static inline int __float_as_int(float a) { return as_bits<int>(a); }
static inline unsigned __float_as_uint(float a) { return as_bits<unsigned>(a); }
static inline long long __double_as_longlong(double a) { return as_bits<long long>(a); }
static inline double __longlong_as_double(long long a) { return as_bits<double>(a); }
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) { return (unsigned long long)(((unsigned __int128)a * b) >> 64); }
template <class T, class U> static inline T atomicOr(T* p, U v) { return __atomic_fetch_or(p, (T)v, __ATOMIC_RELAXED); }
template <class T, class U> static inline T atomicAdd(T* p, U v) { return __atomic_fetch_add(p, (T)v, __ATOMIC_RELAXED); }
template <class T, class U> static inline T atomicMin(T* p, U v) { T o = *p; if ((T)v < o) *p = (T)v; return o; }
template <class T> static inline T min(T a, T b) { return std::min(a, b); }
template <class T> static inline T max(T a, T b) { return std::max(a, b); }
extern "C" void set_column(unsigned i) { blockIdx.x = i; }
"""

#: The land step's arguments that LSMRUC calls otherwise (woof.core.ruc_fused).
OTHER_NAMES = {"ts1d": "tso1d", "tabs": "t3d", "alb_snow": "snoalb", "alb_snow_free": "albbck", "cst": "canwatr",
               "emiss": "emissl", "qvatm": "qv3d", "qcatm": "qc3d", "rho": "rho3d", "mavail": "lmavail"}

#: One loop a kernel, so that a call crosses into C once: the argument list is the kernel's own.
KERNELS = ("ruc_driver_prologue", "ruc_sfctmp_stage0", "ruc_sfctmp_stage1", "ruc_sfctmp_stage2", "ruc_driver_epilogue",
           "ruc_driver_commit")


def _loops(text):
    import re
    out = []
    for name in KERNELS:
        found = re.search(r"void %s\((.*?)\)\s*\{" % name, text, re.S)
        arguments = [a.strip() for a in found[1].replace("\n", " ").split(",")]
        names = [re.search(r"(\w+)$", a)[1] for a in arguments]
        out.append('extern "C" void over_%s(int first, int last, %s) { for (int c = first; c < last; ++c) { blockIdx.x = c; %s(%s); } }\n'
                   % (name, ", ".join(arguments), name, ", ".join(names)))
    return "".join(out)


def library(folder, text, options=("-O2",)):
    """``text`` (``ruc_tier.ruc_fused_source``) as a shared library, or None without a host compiler."""
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        return None
    folder = Path(folder)
    (folder / "ruc.cc").write_text(PRELUDE + text + _loops(text), encoding="utf-8")
    subprocess.run([compiler, *options, "-ffp-contract=off", "-fno-strict-aliasing", "-shared", "-fPIC", "-w",
                    str(folder / "ruc.cc"), "-o", str(folder / "ruc.so")], check=True)
    made = ctypes.CDLL(str(folder / "ruc.so"))
    made.takes_snow_mass = "double* mass" in text       # the closed snow step's one argument more (woof.core.ruc_gpu)
    return made


def _pointer(array):
    return ctypes.c_void_p(array.ctypes.data)


class Columns:
    """``n`` columns of the driver's inputs, each a float32 array of ``n`` words (profiles ``(levels, n)``)."""

    def __init__(self, lib, n, levels=9, *, dataset="MODIFIED_IGBP_MODIS_NOAH", workers=1):
        from woof.core import ruc, ruc_memory as layout
        from woof.core.ruc_runtime import RucRuntimeParameters
        from woof.core.ruc_sfctmp_layout import _SFCTMP_ARRAYS, _SFCTMP_OUTPUTS
        self.lib, self.n, self.levels, self.layout, self.workers = lib, n, levels, layout, workers
        self.params = RucRuntimeParameters(num_soil_layers=levels, dataset_identifier=dataset)
        zs, _ = ruc.ruc_soil_geometry(levels)
        self.depth = np.asarray(zs, np.float32)
        self.half = np.asarray(ruc.ruc_zshalf(zs), np.float32)
        self.tbq = np.asarray(ruc.ruc_saturation_table(), np.float32)
        bundle, vegetation = self.params.bundle, self.params.vegetation
        rows, soil = vegetation.rows, np.asarray([row.values for row in bundle.soil.rows], np.float32)
        self.tables = {"ifortbl": np.asarray([r.ifor for r in rows], np.int32)}
        for name, key in (("z0tbl", "z0"), ("lemitbl", "lemi"), ("pctbl", "pc"), ("laitbl", "lai"), ("rstbl", "rs"),
                          ("rgltbl", "rgl")):
            self.tables[name] = np.asarray([getattr(r, key) for r in rows], np.float32)
        for name, k in (("bb", 0), ("drysmc", 1), ("hc", 2), ("maxsmc", 3), ("refsmc", 4), ("satpsi", 5), ("satdk", 6),
                        ("wltsmc", 8), ("qtz", 9)):
            self.tables[name] = np.ascontiguousarray(soil[:, k])
        self.tables.update(tbq=self.tbq, zshalf=self.half)
        self.nv, self.ns = len(rows), len(bundle.soil.rows)
        self.water = 16 if vegetation.name == "USGS-RUC" else 17
        self.ice = 24 if vegetation.name == "USGS-RUC" else 15
        profiles = set(layout.DRIVER_PROFILES)
        self.field = {name: np.zeros((levels, n) if name in profiles else n, np.float32)
                      for name in layout.DRIVER_INPUT_NAMES}
        self.category = {"ivgtyp": np.ones(n, np.int32), "isltyp": np.ones(n, np.int32)}
        for name in ("infiltr", "smelt", "runoff1", "runoff2", "t2", "th2", "q2"):
            self.field[name] = np.zeros(n, np.float32)
        work = profiles | set(layout.DRIVER_WORK_PROFILES)
        self.at, row = {}, 0
        self.storage = np.zeros((sum(levels if name in work else 1 for name in layout.DRIVER_SCRATCH_NAMES), n), np.float32)
        for name in layout.DRIVER_SCRATCH_NAMES:
            count = levels if name in work else 1
            self.at[name] = self.storage[row:row + count] if name in work else self.storage[row]
            row += count
        self.integer, self.run = np.zeros((5, n), np.int32), np.zeros(n, np.bool_)
        self.flags = np.zeros(40, np.uint32)
        self.sflags = np.zeros(layout.SFCTMP_FLAGS_SIZE, np.uint64)
        self.alive = np.zeros(n, np.bool_)
        offsets, units = layout.sfctmp_scratch_layout(n, levels)
        self.scratch = np.zeros(units, np.float32)
        self.out = {name: np.zeros((levels, n) if _SFCTMP_ARRAYS[index][2] else n, _SFCTMP_ARRAYS[index][1])
                    for name, index in _SFCTMP_OUTPUTS.items()}
        owned = {index: self.out[name] for name, index in _SFCTMP_OUTPUTS.items()}
        self.slots = np.zeros(len(_SFCTMP_ARRAYS), np.uint64)
        given = {binding: self.at[OTHER_NAMES.get(binding[6:], binding[6:])] for binding, *_ in _SFCTMP_ARRAYS
                 if (binding or "").startswith("value:")}
        given.update(conflx=self.at["conflx"], ivgtyp=self.integer[0], iland=self.integer[2], nroot=self.integer[3],
                     ilnb=self.integer[4], **{k: self.tables[k] for k in ("rstbl", "rgltbl", "z0tbl", "lemitbl", "tbq", "zshalf")})
        self.keep = given
        for index, (binding, _, _, location) in enumerate(_SFCTMP_ARRAYS):
            if index in owned:
                self.slots[index] = owned[index].ctypes.data
            elif binding:
                self.slots[index] = given[binding].ctypes.data
            else:
                self.slots[index] = self.scratch.ctypes.data + 4 * offsets[location]

    def _call(self, name, *arguments):
        run = getattr(self.lib, "over_" + name)
        run.restype = None
        given = [_pointer(a) if isinstance(a, np.ndarray) else a for a in arguments]
        if self.workers == 1:
            run(ctypes.c_int(0), ctypes.c_int(self.n), *given)
            return
        from concurrent.futures import ThreadPoolExecutor
        edges = np.linspace(0, self.n, 4 * self.workers + 1).astype(int)
        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(lambda pair: run(ctypes.c_int(int(pair[0])), ctypes.c_int(int(pair[1])), *given),
                          zip(edges[:-1], edges[1:])))

    def start(self):
        """``ruclsminit`` (woof.core.ruc_runtime.ruc_cold_start): liquid water, ice, evaporation share, roughness."""
        from woof.core.ruc import ruc_initialize_cold_start
        f, one = self.field, (1, self.n)
        cold = ruc_initialize_cold_start(
            f["tso"].reshape(self.levels, *one), f["soilmois"].reshape(self.levels, *one), self.category["isltyp"].reshape(one),
            self.category["ivgtyp"].reshape(one), f["xice"].reshape(one), mminlu=self.params.dataset_identifier,
            parameters=self.params.bundle)
        f["sh2o"][...] = np.asarray(cold.sh2o).reshape(self.levels, self.n)
        f["smfr3d"][...] = np.asarray(cold.smfr3d).reshape(self.levels, self.n)
        f["mavail"][...] = np.asarray(cold.mavail).reshape(self.n)
        f["znt"][...] = np.asarray(cold.znt).reshape(self.n)

    def step(self, dt, number, *, irrigation=0, log_profile=1, qvg_air=1, landusef=None, mosaic_lu=0, spp=None):
        """One call of the land step, as woof.core.ruc_fused.step makes it.  Raises where the kernels set a flag.

        ``spp`` is the (pattern, diagnostic) of a text composed with ``spp=True``."""
        i, f32, layout, t = ctypes.c_int, ctypes.c_float, self.layout, self.tables
        n, nothing = self.n, np.zeros(1, np.float32)
        scalars = self.params.vegetation.scalars
        inputs = np.asarray([self.field[name].ctypes.data for name in layout.DRIVER_INPUT_NAMES]
                            + [self.category[name].ctypes.data for name in ("ivgtyp", "isltyp")], np.uint64)
        storage = np.asarray([self.storage.ctypes.data], np.uint64)
        self.flags[:] = 0
        shares = nothing if landusef is None else np.ascontiguousarray(landusef, np.float32)
        count = 0 if landusef is None else shares.shape[0]
        self._call("ruc_driver_prologue", inputs, storage, self.integer, self.run, self.flags,
                   *(t[name] for name in ("ifortbl", "z0tbl", "lemitbl", "pctbl", "laitbl", "bb", "drysmc", "hc", "maxsmc",
                                          "refsmc", "satpsi", "satdk", "wltsmc", "qtz", "tbq")),
                   i(n), i(number), f32(dt), i(self.water), i(self.ice), i(self.nv), i(self.ns),
                   f32(self.params.seaice_albedo_default), f32(scalars["CFACTR_DATA"]), shares, nothing, i(count), i(0),
                   i(mosaic_lu), i(0), i(0), i(qvg_air), i(0), f32(self.params.xice_threshold), i(self.params.fractional_seaice))
        words = layout.SFCTMP_FLAG_WORDS
        self.sflags[:words], self.sflags[words:] = 0, np.iinfo(np.uint64).max
        for stage in range(3):
            self._call(f"ruc_sfctmp_stage{stage}", self.slots, self.run, self.sflags, self.alive, *(spp or ()), f32(dt), f32(0.026),
                       f32(21.0), f32(scalars["RSMAX_DATA"]), i(self.ice), i(int(scalars["URBAN"])), i(self.nv),
                       i(10 ** 6), i(n), *((ctypes.c_void_p(),) if stage == 1 and self.lib.takes_snow_mass else ()))
        outputs = np.asarray([self.out[name].ctypes.data for name in layout.SFCTMP_OUTPUT_NAMES], np.uint64)
        from woof.core.ruc_runtime import sfcdiags_exner_powers
        self.at["scale"][:], self.at["inverse"][:] = sfcdiags_exner_powers(self.field["psfc"])
        self._call("ruc_driver_epilogue", storage, outputs, self.integer, self.run, self.flags, self.tbq, t["lemitbl"], self.half,
                   f32(dt), i(n), shares, i(count), i(mosaic_lu), i(int(scalars["CROP"])), i(int(scalars["NATURAL"])),
                   i(irrigation), i(log_profile), f32(self.params.xice_threshold), i(self.params.fractional_seaice))
        if self.flags[:36].any() or self.sflags[:words].any():
            raise FloatingPointError(f"RUC refused a column: {self.refusals()}")
        targets = np.asarray([self.field[name].ctypes.data for name in layout.DRIVER_TARGET_NAMES], np.uint64)
        self._call("ruc_driver_commit", storage, targets, self.flags, self.sflags, i(words), i(n))

    def refusals(self):
        """The names of the checks that failed."""
        from woof.core.ruc_sfctmp_layout import _SFCTMP_CHECKS
        named = [f"driver {bit}" for bit in range(36 * 32) if int(self.flags[bit // 32]) >> (bit % 32) & 1]
        named += [str(check) for bit, check in enumerate(_SFCTMP_CHECKS) if int(self.sflags[bit // 64]) >> (bit % 64) & 1]
        return named
