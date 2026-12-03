# SPDX-License-Identifier: Apache-2.0
"""Kernel-level tests 1-4 of the map-factor acoustic handlers on a captured launch.

  python tools/ad/regional/msf_kernel_check.py CASE OUT.json [--extra-steps N] [--no-t2]

CASE is a built-in case of woof.ad.regional.cases (storm32-msf: the projected box) or a real case
loaded by a module ``lw.case`` on PYTHONPATH (not part of woof: it builds a real domain through the
WRF-input door and spins it up; storm, quiet, storm200, quiet200, t0 fingerprint checked).
The state is built with a launch observer attached, then the first launch of advance_mu_th_msf and
advance_w_phi_msf in the next engine step is captured (inputs before, outputs after).
Per kernel:
  T1k  the engine's own compiled kernel rerun on the captured inputs gives the captured output bytes
  T2   Taylor test per input: double build of the SAME acoustic.cu (dbl.to_double) against the
       double tangent-linear handler, sizes 1e-1..1e-9 of each input's spread, switching columns counted
  T2s  the single-precision tangent and adjoint against the double ones (direct comparison)
  T3   dot test <TL dx, dy> vs <dx, AD dy>, double and single
  T4   adjoint repeat bytes, zero cotangent -> zero, zero tangent -> zero
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("out")
ap.add_argument("--extra-steps", type=int, default=0)
ap.add_argument("--no-t2", action="store_true")
A = ap.parse_args()

import numpy as np  # noqa: E402
import cupy as cp  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import double_build as dbl  # noqa: E402

from woof.ad import observer  # noqa: E402

TARGETS = ("advance_mu_th_msf", "advance_w_phi_msf")
T_START = time.time()


class Cap:
    def __init__(self):
        self.armed = False
        self.caps = {}
        self._pend = None
        self.counts = {}

    def __call__(self, phase, kernel, args, kwargs):
        if not self.armed:
            return
        name = kernel.name
        if phase == "before":
            self.counts[name] = self.counts.get(name, 0) + 1
            if name in TARGETS and name not in self.caps:
                grid, block, kargs = observer._launch_parts(args, kwargs)
                self._pend = (name, tuple(grid), tuple(block), list(kargs),
                              [a.copy(order="K") if isinstance(a, cp.ndarray) else a for a in kargs])
            return
        if self._pend is not None and self._pend[0] == name:
            nm, grid, block, kargs, pre = self._pend
            self._pend = None
            post = [a.copy(order="K") if isinstance(a, cp.ndarray) else None for a in kargs]
            keys = [(int(a.data.ptr), a.shape, a.strides) if isinstance(a, cp.ndarray) else None for a in kargs]
            self.caps[nm] = {"grid": grid, "block": block, "pre": pre, "post": post, "keys": keys}


CAP = Cap()
observer.attach(CAP)

from woof.ad.regional.cases import CASES as BUILTIN  # noqa: E402

FP = {"storm": "61deb22054d23029", "quiet": "367de1fbe053546f",
      "storm200": "d2bca235d6820d73", "quiet200": "a756de2f1adb29e6"}
PROG = ("u", "v", "w", "thp", "mup", "php", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr",
        "tslb", "smois", "tsk")


class _Builtin:
    @staticmethod
    def step(state, cfg, n):
        from woof.core import dycore
        for _ in range(int(n)):
            dycore.step(state, cfg)


def fingerprint(state):
    import hashlib
    h = hashlib.sha256()
    for f in PROG:
        a = getattr(state, f) if hasattr(state, f) and f not in ("tslb", "smois", "tsk") else state.physics.fields[f]
        h.update(np.ascontiguousarray(a.get()).tobytes())
    return h.hexdigest()[:16]


if A.case in BUILTIN:
    from woof.ad.regional.cases import build_case
    case = _Builtin
    state, cfg = build_case(A.case)
else:
    from lw import case  # noqa: E402  (the real-case loader, not part of woof; imports woof lazily)
    state, cfg = case.load_t0(A.case)
fp = fingerprint(state)
receipt = {"case": A.case, "kernels": {}, "t0_fingerprint": fp, "harness_t0_fingerprint": FP.get(A.case),
           "fingerprint_match": fp == FP.get(A.case), "gpuwm_file": __import__("woof").__file__,
           "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "extra_steps": A.extra_steps}
print("t0 fingerprint", fp, "harness", FP.get(A.case), flush=True)
case.step(state, cfg, A.extra_steps)
CAP.armed = True
case.step(state, cfg, 1)
cp.cuda.Stream.null.synchronize()
CAP.armed = False
observer.detach()
receipt["launches_in_step"] = {k: CAP.counts.get(k, 0) for k in TARGETS}
nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
del state
cp.get_default_memory_pool().free_all_blocks()

def kernel_signature(source: str, name: str) -> tuple:
    """(names, writable) of a kernel's default-build parameters, read from its CUDA source.

    The ``#if GPUWM_WRF_EXACT`` parameters are left out (the default build has none).
    ``writable`` holds the names declared ``real*`` without ``const``.
    """
    import re
    m = re.search(r"\bvoid\s+" + name + r"\s*\(", source)
    if m is None:
        raise KeyError(name)
    depth, k = 1, m.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(source[k], 0)
        k += 1
    params = re.sub(r"//[^\n]*", "", source[m.end():k - 1])
    params = re.sub(r"#if GPUWM_WRF_EXACT\b.*?#endif", "", params, flags=re.S)
    names, writable = [], set()
    for p in (x.strip() for x in params.split(",")):
        if not p:
            continue
        nm = re.findall(r"[A-Za-z_]\w*", p)[-1]
        names.append(nm)
        if "*" in p and "const" not in p.split("*")[0]:
            writable.add(nm)
    return tuple(names), frozenset(writable)


# the handlers the regional recorder runs (woof.ad.regional.session.load_handlers)
from woof.ad.regional import session  # noqa: E402
from woof.ad.regional.recorder import DEFAULT_OUT_INDICES  # noqa: E402

_BWD, _JVP, _OUTIDX = session.load_handlers()
import woof.core.kernels as _kmod  # noqa: E402
_SRC = (pathlib.Path(_kmod.__file__).parent / "acoustic.cu").read_text(encoding="utf-8")
#: constants of the window: the map factors (geometry) and the vertical coordinate; the handlers take
#: no derivative with respect to them, so the Taylor test holds them fixed
HELD_NAMES = ("msft", "msfu", "msfv", "dnw", "rdnw", "fnm", "fnp", "c1h", "c2h", "c1f", "c2f", "rdn")
SPEC, CONST = {}, {}
for _n in TARGETS:
    _names, _writable = kernel_signature(_SRC, _n)
    _outs = set(_OUTIDX.get(_n) or DEFAULT_OUT_INDICES.get(_n) or ())
    SPEC[_n] = (_names, _outs, _BWD[_n], (lambda pa, ti, _f=_JVP[_n]: _f(None, pa, ti)))
    CONST[_n] = {i for i, x in enumerate(_names) if x in HELD_NAMES}
    receipt["kernels"][_n] = {"outputs_registered": sorted(_names[i] for i in _outs),
                              "outputs_in_signature": sorted(_writable),
                              "outputs_match_signature": {_names[i] for i in _outs} == set(_writable),
                              "handler": f"{_BWD[_n].__module__}.{_BWD[_n].__name__}"}


def forward_handle(name):
    from woof.core import kernels, acoustic
    if name == "advance_w_phi_msf":
        return acoustic._w_phi_kernel(name, nz, ny, nx)
    return kernels.get_kernel("acoustic", name, (nz, ny, nx))


_DBL = {}


def double_handle(name):
    if name not in _DBL:
        from woof.core.kernels import module_source
        src, replaced, unmapped, left = dbl.to_double(module_source("acoustic"))
        m = cp.RawModule(code=src, options=("-std=c++17",))
        _DBL[name] = (m.get_function(name), {"helpers_replaced": replaced, "unmapped": unmapped,
                                             "bits_left": left})
    return _DBL[name]


def alias_groups(keys):
    groups = {}
    for i, k in enumerate(keys):
        if k is not None:
            groups.setdefault(k, []).append(i)
    return {i: g for g in groups.values() for i in g}


def fresh(pre, keys, to64=False):
    """Copies of the captured arguments, identical views kept identical."""
    out, made = list(pre), {}
    for i, a in enumerate(pre):
        if not isinstance(a, cp.ndarray):
            if to64 and isinstance(a, np.float32):
                out[i] = np.float64(a)
            continue
        k = keys[i]
        if k in made:
            out[i] = made[k]
            continue
        b = a.astype(cp.float64) if (to64 and a.dtype == cp.float32) else a.copy(order="K")
        made[k] = b
        out[i] = b
    return out


def nbytes_diff(a, b):
    return int(cp.count_nonzero(cp.ascontiguousarray(a).view(cp.uint8) != cp.ascontiguousarray(b).view(cp.uint8)).item())


def dot(a, b):
    return float(cp.sum(a.astype(cp.float64) * b.astype(cp.float64)).item())


def spread(a):
    s = float(cp.std(a.astype(cp.float64)).item())
    if not math.isfinite(s) or s < 1e-30:
        s = float(cp.max(cp.abs(a)).item())
    return s if (math.isfinite(s) and s > 1e-30) else 1.0


def colnorm2(d):
    """Per-column squared norms over a dict of outputs (columns = the last two axes, by size)."""
    acc = {}
    for a in d.values():
        a = a.astype(cp.float64)
        v = cp.sum(a.reshape(-1, a.shape[-2] * a.shape[-1]) ** 2, axis=0)
        acc[v.size] = acc.get(v.size, 0) + v
    return acc


def test_kernel(name):
    t0 = time.time()
    names, outs_set, bwd, jvp = SPEC[name]
    c = CAP.caps[name]
    pre, post, keys = c["pre"], c["post"], c["keys"]
    assert len(pre) == len(names), (len(pre), len(names))
    al = alias_groups(keys)
    r = {"grid": list(c["grid"]), "block": list(c["block"]), "shape": [nz, ny, nx]}
    idx = {n: i for i, n in enumerate(names)}
    msf = {n: pre[idx[n]] for n in ("msft", "msfu", "msfv") if n in idx}
    r["map_factors"] = {n: {"min": float(a.min()), "max": float(a.max()),
                            "fraction_not_1": float(cp.mean((a != 1.0).astype(cp.float64)).item())}
                        for n, a in msf.items()}
    r["aliased_args"] = sorted({tuple(g) for g in al.values() if len(g) > 1})
    # ---- T1k: the engine's kernel rerun on the captured inputs ----
    args = fresh(pre, keys)
    forward_handle(name)(c["grid"], c["block"], tuple(args))
    cp.cuda.Stream.null.synchronize()
    outs = sorted(outs_set)
    r["T1k_bytes_differing"] = sum(nbytes_diff(args[o], post[o]) for o in outs)
    del args
    floats = [i for i, a in enumerate(pre) if isinstance(a, cp.ndarray) and a.dtype == cp.float32]
    held = set(CONST[name])
    if int(pre[idx["base3d"]]) == 0:      # 1-D base profiles: constants of the scheme, as in the handlers
        held |= {idx[n] for n in ("thb", "phb") if n in idx}
    write_mudf = int(pre[idx["write_mudf"]]) if "write_mudf" in idx else None
    overwritten = {idx[n] for n in ("mu_pp_old", "th_pp_old", "p_pp_old") if n in idx}
    if write_mudf == 1:
        overwritten.add(idx["mudf"])
    inputs = [i for i in floats if i not in held and i not in overwritten]
    # one representative per aliasing group
    seen, reps = set(), []
    for i in inputs:
        k = keys[i]
        if k in seen:
            continue
        seen.add(k)
        reps.append(i)
    r["inputs"] = [names[i] for i in reps]
    r["held_constant"] = [names[i] for i in sorted(held)]
    r["base3d"] = int(pre[idx["base3d"]])
    rng = np.random.default_rng(20261125)
    dx = {}
    for i in reps:
        d = cp.asarray(rng.standard_normal(pre[i].shape)) * spread(pre[i])
        for k in al.get(i, [i]):
            dx[k] = d
    dy = {o: cp.asarray(rng.standard_normal(post[o].shape)) / spread(post[o]) for o in outs}

    def run_tl(tans, dt=cp.float64):
        d = jvp(tuple(pre), {i: t.astype(dt) for i, t in tans.items()})
        return {o: d[o] for o in outs}

    def run_ad(cots, dt=cp.float64):
        g = {i: cp.zeros(pre[i].shape, dtype=dt) for i in floats}
        bwd({}, tuple(pre), {o: v.astype(dt) for o, v in cots.items()}, g)
        return g

    out = {}
    probe = run_tl(dict(list(dx.items())[:1]), cp.float32)
    single = all(v.dtype == cp.float32 for v in probe.values())
    del probe
    r["single_precision_build"] = single
    for tag, dt, tol in (("double", cp.float64, 1e-12), ("single", cp.float32, 1e-5)):
        if tag == "single" and not single:
            out[tag] = {"T3": {"holds": None, "reason": "the handler has no single-precision build: it computes "
                               "in float64 whatever precision it is given"},
                        "T4": {"holds": None}}
            continue
        tl = run_tl(dx, dt)
        g = run_ad(dy, dt)
        lhs = sum(dot(tl[o], dy[o].astype(dt)) for o in outs)
        # every input index (aliases each carry their own gradient slot)
        rhs = sum(dot(dx[i].astype(dt), g[i]) for i in dx)
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
        g2 = run_ad(dy, dt)
        rep = sum(nbytes_diff(g[i], g2[i]) for i in floats)
        gz = run_ad({o: cp.zeros_like(v) for o, v in dy.items()}, dt)
        zmax = max(float(cp.max(cp.abs(gz[i])).item()) for i in floats)
        tz = run_tl({i: cp.zeros_like(v) for i, v in dx.items()}, dt)
        tzmax = max(float(cp.max(cp.abs(tz[o])).item()) for o in outs)
        out[tag] = {"T3": {"tl_side": lhs, "adjoint_side": rhs, "relative": rel, "tolerance": tol,
                           "both_nonzero": bool(lhs != 0 and rhs != 0), "holds": bool(rel <= tol and lhs != 0 and rhs != 0)},
                    "T4": {"repeat_bytes_differing": rep, "zero_cotangent_max_out": zmax,
                           "zero_tangent_max_out": tzmax,
                           "holds": rep == 0 and zmax == 0.0 and tzmax == 0.0}}
        if tag == "double":
            tl64, g64 = tl, g
        else:
            num = math.sqrt(sum(float(cp.sum((tl[o].astype(cp.float64) - tl64[o]) ** 2).item()) for o in outs))
            den = math.sqrt(sum(float(cp.sum(tl64[o] ** 2).item()) for o in outs))
            gnum = math.sqrt(sum(float(cp.sum((g[i].astype(cp.float64) - g64[i]) ** 2).item()) for i in dx))
            gden = math.sqrt(sum(float(cp.sum(g64[i] ** 2).item()) for i in dx))
            out[tag]["vs_double"] = {"tangent_relative_l2": num / max(den, 1e-300),
                                     "adjoint_relative_l2": gnum / max(gden, 1e-300)}
        del tl, g, g2, gz, tz
        cp.get_default_memory_pool().free_all_blocks()
    r.update(out)
    # ---- T2: Taylor test against the double build of the same source ----
    if not A.no_t2:
        f64, info = double_handle(name)
        r["double_build"] = info
        base = fresh(pre, keys, to64=True)
        writes = set(outs)

        def F(pert):
            a = list(base)
            made = {}
            for i in range(len(a)):
                if i in pert:
                    a[i] = pert[i]
                elif i in writes and isinstance(a[i], cp.ndarray):
                    k = keys[i]
                    if k not in made:
                        made[k] = base[i].copy(order="K")
                    a[i] = made[k]
            f64(c["grid"], c["block"], tuple(a))
            return {o: a[o] for o in outs}

        F0 = F({})
        num = math.sqrt(sum(float(cp.sum((F0[o] - post[o].astype(cp.float64)) ** 2).item()) for o in outs))
        den = math.sqrt(sum(float(cp.sum(post[o].astype(cp.float64) ** 2).item()) for o in outs))
        r["double_build_vs_float32_forward_relative_l2"] = num / max(den, 1e-300)
        hs = [10.0 ** (-k) for k in range(1, 10)]
        per = {}
        for i in reps:
            grp = al.get(i, [i])
            tli = run_tl({k: dx[k] for k in grp})
            lin = math.sqrt(sum(float(cp.sum(tli[o] ** 2).item()) for o in outs))
            rows, cds = [], []
            for h in hs:
                p = base[i] + h * dx[i]
                m = base[i] - h * dx[i]
                Fp = F({k: p for k in grp})
                Fp = {o: v.copy() for o, v in Fp.items()}
                Fm = F({k: m for k in grp})
                rem = {o: Fp[o] - F0[o] - h * tli[o] for o in outs}
                cd = {o: (Fp[o] - Fm[o]) / (2 * h) for o in outs}
                rows.append({"h": h, "rem": colnorm2(rem), "cderr": colnorm2({o: cd[o] - tli[o] for o in outs})})
                cds.append(colnorm2(cd))
                cds[-1] = (cds[-1], cd)
                del Fp, Fm, p, m, rem
            # switching columns: central differences at h and h/10 disagree by more than 1e-3 of the column
            flags_all = []
            for k in range(len(hs) - 1):
                cda, cdb = cds[k][1], cds[k + 1][1]
                dif = colnorm2({o: cda[o] - cdb[o] for o in outs})
                nxt = cds[k + 1][0]
                fl = {q: cp.sqrt(dif[q]) > (1e-3 * cp.sqrt(nxt[q]) + 1e-12 * float(cp.sqrt(cp.mean(nxt[q])).item()) + 1e-300)
                      for q in dif}
                flags_all.append(fl)
            stable = {}
            for fl in flags_all[:6]:       # sizes 1e-1 .. 1e-7: a column flagged there is excluded
                for q, f in fl.items():
                    stable[q] = (~f) if q not in stable else (stable[q] & ~f)
            tl_c = colnorm2(tli)
            ll = math.sqrt(sum(float(cp.sum(tl_c[q] * stable[q]).item()) for q in tl_c))
            out_rows = []
            for k, row in enumerate(rows):
                rr = math.sqrt(sum(float(cp.sum(row["rem"][q] * stable[q]).item()) for q in row["rem"]))
                ce = math.sqrt(sum(float(cp.sum(row["cderr"][q] * stable[q]).item()) for q in row["cderr"]))
                out_rows.append({"h": row["h"], "remainder_over_h_lin": rr / max(row["h"] * ll, 1e-300),
                                 "remainder": rr, "central_rel_err": ce / max(ll, 1e-300),
                                 "switching_columns": (int(sum(int(cp.count_nonzero(f).item()) for f in flags_all[k].values()))
                                                       if k < len(flags_all) else None)})
            slopes = []
            for k in range(len(out_rows) - 1):
                a_, b_ = out_rows[k]["remainder"], out_rows[k + 1]["remainder"]
                slopes.append(math.log10(a_ / b_) if a_ > 0 and b_ > 0 else None)
            ncols = sum(int(v.size) for v in stable.values())
            nstable = sum(int(cp.count_nonzero(v).item()) for v in stable.values())
            best = min(rw["central_rel_err"] for rw in out_rows)
            # slope 2 over two decades: two consecutive slopes within [1.8, 2.2]
            slope2 = any(s1 is not None and s2 is not None and 1.8 <= s1 <= 2.2 and 1.8 <= s2 <= 2.2
                         for s1, s2 in zip(slopes, slopes[1:]))
            fd_small = math.sqrt(sum(float(cp.sum(v).item()) for v in cds[-3][0].values()))
            # a wrong derivative leaves a first-order remainder well above rounding: slope 1 over two
            # decades with remainder / (h |TL dx|) above 1e-6 (rounding of the linear term itself also
            # scales with h, at about 1e-16)
            slope1 = (any(s1 is not None and s2 is not None and 0.8 <= s1 <= 1.2 and 0.8 <= s2 <= 1.2
                          for s1, s2 in zip(slopes, slopes[1:]))
                      and min(rw["remainder_over_h_lin"] for rw in out_rows) > 1e-6)
            per[names[i]] = {"aliases": [names[k] for k in grp], "lin_norm": lin, "fd_norm": fd_small,
                             "columns": ncols, "stable_columns": nstable, "rows": out_rows, "slopes": slopes,
                             "slope2_two_decades": slope2, "slope1_two_decades": slope1,
                             "best_central_rel_err": best,
                             "verdict": ("zero derivative on both sides" if lin == 0.0 and fd_small == 0.0 else
                                         "FAIL: tangent zero, finite difference not" if lin == 0.0 else
                                         "pass: slope 2" if slope2 else
                                         "pass: linear in this input, central difference agrees to "
                                         f"{best:.1e}" if (best < 1e-6 and not slope1) else
                                         "FAIL")}
            print(f"  {name} T2 {names[i]}: {per[names[i]]['verdict']}; slopes "
                  + " ".join("-" if s is None else f"{s:.2f}" for s in slopes)
                  + f"; best central rel err {best:.2e}; stable {nstable}/{ncols}", flush=True)
            del tli
            cp.get_default_memory_pool().free_all_blocks()
        r["T2"] = per
        r["T2_holds"] = all(not v["verdict"].startswith("FAIL") for v in per.values())
        del base
    r["seconds"] = time.time() - t0
    return r


for name in TARGETS:
    if name not in CAP.caps:
        receipt["kernels"][name] = {"error": "not launched in this step"}
        continue
    print(f"[{A.case}] {name}", flush=True)
    res = test_kernel(name)
    receipt["kernels"][name].update(res)
    res = receipt["kernels"][name]
    print(json.dumps({k: res.get(k) for k in ("T1k_bytes_differing", "map_factors")}), flush=True)
    for tag in ("double", "single"):
        print(f"  {tag}: T3 {res[tag]['T3']}; T4 {res[tag]['T4']}; {res[tag].get('vs_double', '')}", flush=True)
    del CAP.caps[name]
    cp.get_default_memory_pool().free_all_blocks()
    pathlib.Path(A.out).write_text(json.dumps(receipt, indent=1, default=str))
receipt["seconds"] = time.time() - T_START
pathlib.Path(A.out).write_text(json.dumps(receipt, indent=1, default=str))
print("done", time.time() - T_START, flush=True)
