"""woof's own kernels, differentiated by one tool: experimental, opt-in.

The generator (``tools/ad/cuda-ad-gen``) was run over every kernel module
woof ships, and every kernel it generated and NVRTC compiled was checked on
the card.  ``kernels/reach/REACH.json`` is the result, kernel by kernel:

* ``offered``: the generated tangent-linear and adjoint kernels are in
  ``kernels/reach/`` and :func:`load` returns them.  Each passed, in its own
  process: the dot test in float64 (<= 1e-12), the same-source double-precision
  Taylor test (the forward source evaluated in double, 15 sizes, the
  ``woof.ad.gates`` rules), two adjoint runs giving the same bytes, and a zero
  direction and seed giving exactly zero.  The record names the inputs the
  check used (synthetic, or captured from a forecast through the launch
  observer) and its numbers.
* ``refused``: everything else, with its reason: what the generator refused
  (the construct and line), what did not compile (the first error), what a
  check found wrong, what the inputs did not exercise or could not test.

Scope.  The checks are of each kernel alone, at one point, on the inputs
named.  A kernel's derivative holds where the forward does not switch branch;
nothing here says how a gradient through many calls of a whole model behaves.
Window length, skill and comparisons with other models are outside it.

Nothing in a forecast imports this module, and the default forecast is the
same byte for byte with woof.ad installed, imported or unused.  It is opt-in:
``woof adjoint-test --kernels --reach`` runs the checks again on one offered
kernel of each physics family; :func:`load` and :func:`check` reach the rest.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from woof.ad import gates
from woof.ad.kernels import (DerivativeKernels, RefusedKernel, UnprovenArchitecture, forward_options,
                              require_proven)

REACH_DIR = Path(__file__).resolve().parent / "kernels" / "reach"
TABLE = REACH_DIR / "REACH.json"

__all__ = ["REACH_DIR", "table", "offered", "refusal", "load", "check", "run_selftest"]


@lru_cache(maxsize=1)
def table() -> dict:
    """The whole reach record (``kernels/reach/REACH.json``)."""
    return json.loads(TABLE.read_text(encoding="utf-8"))


def _entry(module: str, kernel: str) -> dict | None:
    for e in table()["kernels"]:
        if e["module"] == module and e["kernel"] == kernel:
            return e
    return None


def offered() -> list[tuple[str, str]]:
    """(module, kernel) of every kernel whose derivative kernels are offered."""
    return [(e["module"], e["kernel"]) for e in table()["kernels"] if e["status"] == "offered"]


def refusal(module: str, kernel: str) -> str | None:
    """Why ``module:kernel`` is not offered, or None when it is."""
    e = _entry(module, kernel)
    if e is None:
        return f"{module}:{kernel} is not a kernel of woof's released modules"
    return None if e["status"] == "offered" else e["reason"]


def proven_on(module: str, kernel: str) -> list[str]:
    """The card architectures an offered kernel's checks passed on (REACH.json "proven_on")."""
    e = _entry(module, kernel)
    return list((e or {}).get("proven_on", []))


def _card_present() -> bool:
    try:
        from woof.ad.kernels import card_arch
        card_arch()
        return True
    except Exception:       # no CuPy or no card: nothing can launch, so there is nothing to refuse
        return False


def load(module: str, kernel: str, precision: str = "float32", *,
         allow_unproven_arch: bool = False) -> DerivativeKernels:
    """The generated tangent-linear and adjoint kernels of an offered kernel.

    Raises :class:`woof.ad.kernels.RefusedKernel` with the recorded reason for
    a kernel that is not offered, and :class:`woof.ad.kernels.UnprovenArchitecture`
    when this card's architecture is not among the kernel's "proven_on" (unless
    ``allow_unproven_arch``).
    """
    why = refusal(module, kernel)
    if why is not None:
        raise RefusedKernel(f"{module}:{kernel}: {why}")
    if _card_present():
        require_proven(f"{module}:{kernel}", proven_on(module, kernel), allow_unproven_arch=allow_unproven_arch)
    return DerivativeKernels(module, options=forward_options(module), precision=precision,
                             generated_dir=REACH_DIR)


# ------------------------------------------------------------------ checks
N_ELEM = 1 << 17
_INT = {"int": np.int32, "unsigned": np.uint32, "uint32_t": np.uint32, "int32_t": np.int32,
        "long": np.int64, "int64_t": np.int64, "size_t": np.uint64, "uint64_t": np.uint64,
        "bool": np.bool_, "short": np.int16, "char": np.int8, "int8_t": np.int8, "uint8_t": np.uint8}


def _int_scalar(name: str) -> int:
    n = name.lower()
    if len(n) >= 3 and n[0] in "ijk" and n[1] in "tmdp" and n[2] == "s":
        return 0
    if len(n) >= 3 and n[0] in "ijk" and n[1] in "tmdp" and n[2] == "e":
        return 7
    return 8


def _float_scalar(name: str) -> float:
    n = name.lower()
    if "dt" in n:
        return 10.0
    if n.startswith("rdx") or n.startswith("rdy"):
        return 1e-3
    if n in ("dx", "dy", "dz") or n.startswith("dx") or n.startswith("dy"):
        return 1000.0
    return 1.0


def synthetic_inputs(dk: DerivativeKernels, kernel: str, seed: int = 7, lo: float = 0.5, hi: float = 1.5):
    """Values for every argument: active and passive floats uniform(lo, hi), passive
    integers in [0, 4), integer scalars 8 (start indices 0, end indices 7), float
    scalars 1 (dt-like 10, dx-like 1000)."""
    import cupy as cp
    rng = np.random.default_rng(seed)
    values, scalars = {}, {}
    st = dk.meta.get("scalar_type")
    for a in dk.args(kernel):
        n, r, t = a["name"], a["role"], a["type"]
        if r in ("in", "out", "inout", "accum", "workspace"):
            values[n] = rng.uniform(lo, hi, N_ELEM)
        elif r == "passive_ptr":
            if t in ("float", "double", "real") or t == st:
                values[n] = cp.asarray(rng.uniform(lo, hi, N_ELEM).astype(np.float64 if t == "double" else np.float32))
            elif t in _INT:
                values[n] = cp.asarray(rng.integers(0, 4, N_ELEM).astype(_INT[t]))
            else:
                values[n] = cp.zeros(N_ELEM * 16, np.uint8)
        else:
            scalars[n] = _float_scalar(n) if (t in ("real", "float", "double") or t == st) else _int_scalar(n)
    return values, scalars


def launch_shape(dk: DerivativeKernels, kernel: str):
    """A launch with no two threads on the same indices: only the dimensions the
    kernel's own body reads are larger than one."""
    code = (dk.generated_dir / f"{dk.stem}_ad.cu").read_text(encoding="utf-8")
    i = code.find(f"void {kernel}_ad(")
    body = code[i:]
    j = body.find('extern "C" __global__', 10)
    body = body[:j] if j > 0 else body
    uses = lambda s: s in body  # noqa: E731
    return ((2 if uses("blockIdx.x") else 1, 8 if uses("blockIdx.y") else 1, 4 if uses("blockIdx.z") else 1),
            (16 if uses("threadIdx.x") else 1, 4 if uses("threadIdx.y") else 1, 2 if uses("threadIdx.z") else 1))


def _dot(a: dict, b: dict) -> float:
    import cupy as cp
    return float(sum(float(cp.sum(cp.asarray(a[k], cp.float64) * cp.asarray(b[k], cp.float64)))
                     for k in a if k in b))


def check(module: str, kernel: str, *, seed: int = 7, values=None, scalars=None, grid=None, block=None,
          max_nodes: int = 1 << 12, allow_unproven_arch: bool = False) -> dict:
    """The derivative and transpose checks of one offered kernel.

    Synthetic inputs unless ``values``/``scalars``/``grid``/``block`` are given
    (for example from :class:`woof.ad.observer.Capture`).  Returns a receipt with
    G1 (the float32 tangent-linear primal against the engine's own kernel), G2
    (float64 and float32), G3 (same-source double Taylor), the float32-to-float64
    tie, G4 and ``passed`` (G1, G2 float64, G3 and G4 all hold).
    """
    import cupy as cp
    d64 = load(module, kernel, "float64", allow_unproven_arch=allow_unproven_arch)
    d32 = load(module, kernel, "float32", allow_unproven_arch=allow_unproven_arch)
    if values is None:
        values, scalars = synthetic_inputs(d64, kernel, seed)
        grid, block = launch_shape(d64, kernel)
        rec_checks = (_entry(module, kernel) or {}).get("checks", {}).get("synthetic") or {}
        if rec_checks.get("grid") and rec_checks.get("block"):
            grid, block = tuple(rec_checks["grid"]), tuple(rec_checks["block"])   # the launch the record used
        peak = rec_checks.get("tape_peak_nodes") or 0
        while max_nodes < 2 * peak:
            max_nodes *= 2
    rng = np.random.default_rng(seed + 1)
    ins, outs = d64.active_inputs(kernel), d64.active_outputs(kernel)
    passive = [a["name"] for a in d64.args(kernel) if a["role"] == "passive_ptr"]
    base = values

    def fresh(v=None):
        # a kernel may write a passive array (a flag, a counter): every launch starts from the same
        v = dict(base if v is None else v)
        for n in passive:
            v[n] = base[n].copy()
        return v

    y0, _ = d64.tangent(kernel, grid, block, fresh(), {}, scalars)
    dx = {}
    for n in ins:
        x = cp.asnumpy(cp.asarray(values[n], cp.float64))
        dx[n] = cp.asarray(rng.uniform(-1, 1, x.shape) * (np.abs(x) + 1e-3 * (np.abs(x).mean() + 1e-30)))
    w = {}
    for n in outs:
        y = cp.asnumpy(y0[n])
        rms = float(np.sqrt(np.mean(y * y))) or 1.0
        w[n] = cp.asarray(rng.uniform(-1, 1, y.shape) / rms)
    _, dy64 = d64.tangent(kernel, grid, block, fresh(), dx, scalars)
    _, g64, info = d64.adjoint(kernel, grid, block, fresh(), w, scalars, scatter="deterministic", max_nodes=max_nodes)
    _, dy32 = d32.tangent(kernel, grid, block, fresh(), dx, scalars)
    _, g32, _ = d32.adjoint(kernel, grid, block, fresh(), w, scalars, scatter="deterministic", max_nodes=max_nodes)
    rec = {"kernel": f"{module}:{kernel}", "grid": list(grid), "block": list(block),
           "tape_peak_nodes": info["peak_nodes"],
           "G2": {"float64": gates.dot_test(_dot(dy64, w), _dot(dx, g64), "float64"),
                  "float32": gates.dot_test(_dot(dy32, w), _dot(dx, g32), "float32")}}
    # G1: the float32 tangent-linear kernel's primal against the engine's own kernel
    from woof.core.kernels import get_kernel
    y32, _ = d32.tangent(kernel, grid, block, fresh(), {}, scalars)
    eng_args, eng_out = [], {}
    v = fresh()
    for a in d32.args(kernel):
        n, r = a["name"], a["role"]
        if r == "in":
            eng_args.append(cp.ascontiguousarray(cp.asarray(v[n], cp.float32)))
        elif r == "out":
            eng_out[n] = cp.zeros(np.shape(v[n]), cp.float32)
            eng_args.append(eng_out[n])
        elif r in ("inout", "accum"):
            eng_out[n] = cp.asarray(v[n], cp.float32).copy()
            eng_args.append(eng_out[n])
        elif r == "workspace":
            eng_args.append(cp.zeros(int(np.size(v[n])), cp.float32))
        elif r == "passive_ptr":
            eng_args.append(v[n])
        else:
            eng_args.append(d32._scalar(a, scalars[n]))
    get_kernel(module, kernel)(tuple(grid), tuple(block), tuple(eng_args))
    g1 = [gates.forward_identity(eng_out[n], y32[n]) for n in outs]
    rec["G1"] = {"words_differing": sum(x["words_differing"] for x in g1),
                 "max_relative": max(x["max_relative"] for x in g1), "holds": all(x["holds"] for x in g1)}
    num = sum(float(cp.sum((cp.asarray(dy32[k], cp.float64) - dy64[k]) ** 2)) for k in dy64)
    den = sum(float(cp.sum(cp.asarray(dy64[k]) ** 2)) for k in dy64)
    rec["tie_float32_float64"] = (num / den) ** 0.5 if den > 0 else None
    # G3: J(x + e dx) from the float64 tangent-linear kernel's own primal: the same source in double.
    sizes = gates.DEFAULT_SIZES
    j0 = _dot(y0, w)
    terms = np.concatenate([cp.asnumpy(cp.asarray(y0[k], cp.float64) * w[k]).ravel() for k in w])
    jp, jm = [], []
    for e in sizes:
        vp, vm = dict(values), dict(values)
        for n in ins:
            x = cp.asarray(values[n], cp.float64)
            vp[n], vm[n] = x + e * dx[n], x - e * dx[n]
        jp.append(_dot(d64.tangent(kernel, grid, block, fresh(vp), {}, scalars)[0], w))
        jm.append(_dot(d64.tangent(kernel, grid, block, fresh(vm), {}, scalars)[0], w))
    tr = gates.taylor_test(j0, jp, jm, sizes, _dot(dx, g64), floor=gates.noise_floor(terms, np.float64))
    rec["G3"] = {k: v for k, v in tr.as_dict().items() if k in ("outcome", "passed", "reason", "window")}
    # G4
    _, g32b, _ = d32.adjoint(kernel, grid, block, fresh(), w, scalars, scatter="deterministic", max_nodes=max_nodes)
    rep = [gates.repeatable(g32[k], g32b[k]) for k in g32]
    _, gz, _ = d32.adjoint(kernel, grid, block, fresh(), {k: cp.zeros_like(v) for k, v in w.items()}, scalars,
                           scatter="deterministic", max_nodes=max_nodes)
    _, dz = d32.tangent(kernel, grid, block, fresh(), {k: cp.zeros_like(v) for k, v in dx.items()}, scalars)
    z = gates.zero_in_zero_out(*gz.values(), *dz.values())
    rec["G4"] = {"bytes_differing": sum(r["bytes_differing"] or 0 for r in rep),
                 "zero_nonzero_words": z["nonzero_words"],
                 "holds": all(r["holds"] for r in rep) and z["holds"]}
    rec["passed"] = bool(rec["G1"]["holds"] and rec["G2"]["float64"]["holds"] and tr.passed and rec["G4"]["holds"])
    return rec


def run_selftest(*, allow_unproven_arch: bool = False) -> dict:
    """``woof adjoint-test --kernels --reach``: the checks again on one offered kernel of each
    physics family the generator reaches (``REACH.json`` "selftest").  Every kernel not proven
    on this card's architecture is refused by name, before any runs, unless
    ``allow_unproven_arch``."""
    import time
    t0 = time.time()
    from woof.ad import kernels as _kernels
    arch = _kernels.card_arch()
    picks = table().get("selftest", [])
    unproven = [f"{e['module']}:{e['kernel']} (proven on {', '.join(proven_on(e['module'], e['kernel'])) or 'none'})"
                for e in picks if arch not in proven_on(e["module"], e["kernel"])]
    if unproven and not allow_unproven_arch:
        raise UnprovenArchitecture(
            f"this card is {arch}; not proven on it: {'; '.join(unproven)}. Pass --allow-unproven-arch "
            "to run their checks here anyway")
    cases = []
    for e in picks:
        cases.append(dict(check(e["module"], e["kernel"], allow_unproven_arch=allow_unproven_arch),
                          family=e["family"], proven_on=proven_on(e["module"], e["kernel"])))
    fails = [f"{c['kernel']} ({c['family']}): G1 {'holds' if c['G1']['holds'] else 'FAILS'}, "
             f"G2 float64 {c['G2']['float64']['relative']:.2e}, "
             f"G3 {c['G3']['outcome']}, G4 {'holds' if c['G4']['holds'] else 'FAILS'}"
             for c in cases if not c["passed"]]
    return {"schema": "gpuwm.ad.reach.selftest.v1", "arch": arch, "allow_unproven_arch": bool(allow_unproven_arch),
            "unproven": unproven, "cases": cases, "passed": not fails, "failures": fails,
            "seconds": round(time.time() - t0, 1)}


def summary_lines(receipt: dict) -> list[str]:
    out = [f"woof.ad reach (experimental): one offered kernel per physics family, synthetic inputs, "
           f"card {receipt.get('arch', '?')}"]
    for c in receipt["cases"]:
        out.append(f"  {c['family']:<22} {c['kernel']:<48} G1 {c['G1']['max_relative']:.1e}  "
                   f"dot f64 {c['G2']['float64']['relative']:.1e}  "
                   f"f32 {c['G2']['float32']['relative']:.1e}  G3 {c['G3']['outcome']:<12} "
                   f"G4 {'holds' if c['G4']['holds'] else 'FAILS'}  proven on {', '.join(c.get('proven_on') or []) or 'none'}")
    out.append(("PASS" if receipt["passed"] else "FAIL") + f" in {receipt['seconds']} s")
    if receipt.get("unproven"):
        out.append(f"  run with --allow-unproven-arch on {receipt.get('arch')}: " + "; ".join(receipt["unproven"]))
    out += [f"  - {f}" for f in receipt["failures"]]
    return out
