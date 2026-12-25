# SPDX-License-Identifier: Apache-2.0
"""The fast scalar step of a region (cuda_transport_fast_v841.advance_scalars_rk3_regional_fast_v841), its kernel text word for word,
built for the processor and run on a small strip of cells. Host checks of what the step does; no card."""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np

import woof.hex.cuda_dycore_fast_v841 as dycore
import woof.hex.cuda_transport_fast_v841 as fast
import woof.hex.cuda_transport_v841 as base

SHIM = r"""
#include <cmath>
#include <cfloat>
#include <cstring>
#include <algorithm>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __ldg(p) (*(p))
#define __fadd_rn(a,b) ((float)((float)(a)+(float)(b)))
#define __fsub_rn(a,b) ((float)((float)(a)-(float)(b)))
#define __fmul_rn(a,b) ((float)((float)(a)*(float)(b)))
#define __fdiv_rn(a,b) ((float)((float)(a)/(float)(b)))
struct float2 { float x, y; };
static inline float2 make_float2(float x, float y) { float2 r; r.x = x; r.y = y; return r; }
struct dim3s { int x, y, z; };
static thread_local dim3s blockDim, blockIdx, threadIdx;
using std::isfinite; using std::min; using std::max;
static inline int atomicOr(int *p, int v) { return __sync_fetch_and_or(p, v); }
static inline int atomicExch(int *p, int v) { return __sync_lock_test_and_set(p, v); }
"""


class _Library:
    def __init__(self, folder):
        self.folder, self.held = folder, {}

    def get(self, name, species):
        if name in ("transport_target_density_fast_v841", "check_scalars_finite_v841"):
            key, text = "target", fast._TARGET_DENSITY_SOURCE
        elif name in fast._RK12_KERNEL_NAMES:
            key, text = f"rk12_{species}", f"#define HEX_PACK_NT {species}\n" + fast._FAST_TRANSPORT_RK12_SOURCE
        else:
            key, text = f"fct_{species}", f"#define HEX_PACK_NT {species}\n" + fast._FAST_TRANSPORT_FCT_SOURCE
        if key not in self.held:
            self.held[key] = self.build(key, text)
        return self.held[key]

    def build(self, key, text):
        text = re.sub(r'extern "C" __global__ void transport_pack_skc_to_kcs_v841.*?\n}\n', "", text, flags=re.S)
        text = "\n".join(line for line in text.split("\n") if not line.strip().startswith("#pragma unroll"))
        run = ""
        for name, arguments in re.findall(r'extern "C" __global__ void (\w+)\((.*?)\)\s*\{', text, flags=re.S):
            arguments = re.sub(r"\s+", " ", arguments)
            names = [re.search(r"(\w+)$", part.strip()).group(1) for part in arguments.split(",")]
            run += (f'extern "C" void run_{name}(const long count_, {arguments}) {{ for (long i_ = 0; i_ < count_; ++i_) '
                    f'{{ blockDim.x = 1; threadIdx.x = 0; blockIdx.x = (int)i_; {name}({", ".join(names)}); }} }}\n')
        source, library = self.folder / f"{key}.cpp", self.folder / f"{key}.so"
        source.write_text(SHIM + text + run)
        subprocess.run([shutil.which("g++"), "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-w", str(source), "-o", str(library)], check=True)
        return ctypes.CDLL(str(library))


def _call(library, name, count, args):
    given = [ctypes.c_long(int(count))]
    for value in args:
        if isinstance(value, np.ndarray):
            assert value.flags.c_contiguous, name
            given.append(value.ctypes.data_as(ctypes.c_void_p))
        else:
            given.append(ctypes.c_float(float(value)) if isinstance(value, np.floating) else ctypes.c_int(int(value)))
    function = getattr(library, "run_" + name)
    function.restype = None
    function(*given)


def install(monkeypatch, folder):
    """Point the fast step's launches at the processor build."""
    held = _Library(folder)
    xp = SimpleNamespace(**{name: getattr(np, name) for name in ("empty", "empty_like", "zeros", "array", "asarray", "float32", "int32")},
                         cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0), get_current_stream=lambda: SimpleNamespace()))
    monkeypatch.setattr(base, "_cupy", lambda: xp)
    monkeypatch.setattr(dycore, "fast_stencil_layout",
                        lambda arrays, extent: tuple(np.ascontiguousarray(a.T) for a in arrays))
    monkeypatch.setattr(dycore, "get_adv_pair_sm", lambda a, b, cache: np.ascontiguousarray(np.stack([a, b], -1).astype("f4")))
    monkeypatch.setattr(fast, "_launch", lambda name, species, count, args, cache, **words: _call(held.get(name, species), name, count, args))

    def pack(species, nlev, ncells, offset, source, out, cache, **words):
        out[...] = np.moveaxis(source[offset:offset + species], 0, -1)
    monkeypatch.setattr(fast, "_launch_pack", pack)
    monkeypatch.setattr(fast, "_get_target_unit_kernel", lambda name, cache, **words: (
        lambda blocks, threads, args: _call(held.get(name, 0), name, blocks[0] * threads[0], args)))
    monkeypatch.setattr(fast, "_check_scalars_finite", lambda *a: None)


class Strip:
    """A strip of ``interior`` cells between two boundary zones of seven rings, cells 1 m across and 1 m deep."""

    def __init__(self, interior=9, levels=2):
        self.rings = np.concatenate([np.arange(7, 0, -1), np.zeros(interior, int), np.arange(1, 8), [7]]).astype("i4")
        self.cells = self.rings.size - 1                # one garbage cell at the end, one garbage edge
        n, k = self.cells, levels
        self.levels, self.edges = k, n - 1
        on_edge = np.stack([np.arange(n - 1), np.arange(1, n)], 1).astype("i4")
        self.on_edge = np.concatenate([on_edge, [[n, n]]]).astype("i4")
        left, right = np.arange(n) - 1, np.arange(n)
        counts = np.full(n, 2, "i4"); counts[0] = counts[-1] = 1
        edges = np.stack([left, right], 1); signs = np.tile(np.array([-1., 1.], "f4"), (n, 1))
        edges[0], signs[0] = [0, n - 1], [1., 0.]
        edges[-1], signs[-1] = [n - 2, n - 1], [-1., 0.]
        beside = np.stack([np.where(left < 0, right + 1, left), np.where(right > n - 2, n, right + 1)], 1)
        row = lambda a, last: np.ascontiguousarray(np.concatenate([a, last]))
        self.mesh = SimpleNamespace(
            n_edges_on_cell=np.append(counts, 0).astype("i4"), edges_on_cell=row(edges, [[n - 1, n - 1]]).astype("i4"),
            cells_on_cell=row(beside, [[n, n]]).astype("i4"), cells_on_edge=self.on_edge,
            edge_sign_on_cell=row(signs, [[0., 0.]]).astype("f4"), dv_edge=np.append(np.ones(n - 1), 0).astype("f4"))
        self.context = SimpleNamespace(inv_area_cell=np.append(np.ones(n), 0).astype("f4"))
        weights = np.concatenate([np.full((n - 1, 2), .5), np.zeros((1, 2))]).astype("f4")
        self.coefficients = SimpleNamespace(adv_coefs=weights, adv_coefs_3rd=np.zeros_like(weights), adv_cells_for_edge=self.on_edge,
                                            n_adv_cells_for_edge=np.append(np.full(n - 1, 2), 0).astype("i4"))
        self.edge_rings = np.append(np.maximum(self.rings[on_edge[:, 0]], self.rings[on_edge[:, 1]]), 7).astype("i4")
        self.even = np.full(k, .5, "f4"), np.full(k, .5, "f4"), np.ones(k, "f4")

    def flow(self, speed):
        """(mass flux through the edges, the vertical flux that keeps the air even) of a wind of ``speed`` cells a step."""
        uh = np.zeros((self.levels, self.edges + 1), "f4"); uh[:, :-1] = speed
        return uh, np.zeros((self.levels + 1, self.cells + 1), "f4")

    def step(self, old, uh, ww, *, dt=1., source=None, pull=lambda scalars, stage: None, rho=(None, None)):
        region = SimpleNamespace(n_cells_solve=self.cells, bdy_mask_edge=self.edge_rings, bdy_mask_cell=self.rings,
                                 padded=SimpleNamespace(garbage_cell=self.cells), validate_density=lambda *a: None,
                                 bdy_adjust_scalars=pull, bind_state_rho=lambda *a: None)

        def shared(name, count, args):
            _, weight, a, b, out = args
            out[...] = (np.float32(1) - weight) * a + weight * b
        region.shared_transport_v841_launch = shared
        rho0, rho1 = (np.ones((self.levels, self.cells + 1), "f4") if r is None else r for r in rho)
        stages = [SimpleNamespace(stage=s, large_timestep=np.float32(d)) for s, d in ((1, dt / 3), (2, dt / 2), (3, dt))]
        fzm, fzp, rdzw = self.even
        return fast.advance_scalars_rk3_regional_fast_v841(
            region, self.mesh, self.context, old.copy(), rho0, rho1, uh, ww, stages, coefficients=self.coefficients,
            fzm=fzm, fzp=fzp, rdzw=rdzw, scalar_tendency=source, validation_flag=np.zeros(1, "i4"))
