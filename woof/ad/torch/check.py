# SPDX-License-Identifier: Apache-2.0
"""The checks on the PyTorch front, on a built-in regional case.

    python -m woof.ad.torch.check --case storm32-radstep --steps 1,6 --reference-python PY --json r.json

For each window of N steps:

G1      The front's forward (PyTorch imported, the front and the adjoint
        recorder loaded, nothing recorded) ends in the same bytes as the engine
        run in a separate process that imports nothing of the adjoint or of
        PyTorch: this installation, and with ``--reference-python`` the
        interpreter of an environment holding the released wheel.
parity  ``x.grad`` after ``loss.backward()`` through the front equals the native
        adjoint's gradient (``woof.ad.regional.Adjoint``) for the same seeds,
        byte for byte, recorded whole and through the checkpoint schedule.
linear  The backward pass is linear in its seeds: B(a w1 + b w2) against
        a B(w1) + b B(w2), relative to their size (the adjoint's own rounding only: 1e-12 in float64, 1e-4 in
        float32).
G4      Two backward passes give the same bytes; a zero seed gives exactly zero.
G3      Finite differences of the engine in the separate process against the
        directional derivative <x.grad, dx> from the front, at 9 fixed sizes
        over four decades, by the rule of ``woof.ad.gates.taylor_test``.
        Directions: white noise on the dynamics fields for one step, a smooth
        pattern on them for several (docs/adjoint.md says why).

The transpose itself (dot test) is the native adjoint's, kernel by kernel:
``woof adjoint-test CASE`` runs it.  The front adds no linear operator of its
own: what it adds is checked by ``parity`` (it hands the native adjoint the
seeds and returns its gradient unchanged) and by ``linear``.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tempfile
import time

import numpy as np

__all__ = ["check", "adapter_check", "front_extras", "summary_lines", "main"]

#: the three sizes of the front's own finite-difference ratio (``front_extras``), times the direction
FD_SIZES = (1e-1, 1e-2, 1e-3)


def _np(t):
    return t.detach().cpu().numpy()


def _smooth(rng, shape, keep: int = 4):
    """A random large-scale pattern of ``shape``: Fourier modes below ``keep`` on the last two axes, unit spread."""
    a = rng.standard_normal(shape)
    if len(shape) >= 2:
        c = np.fft.rfft2(a)
        mask = np.zeros(c.shape[-2:], dtype=bool)
        mask[:keep, :keep] = True
        mask[-keep:, :keep] = True
        a = np.fft.irfft2(np.where(mask, c, 0), s=shape[-2:])
    sd = float(np.std(a))
    return a / sd if sd > 0 else a


def front_extras(model, n: int, seeds: dict, *, seed: int = 21, fd_fields=None, log=print) -> dict:
    """What the front itself adds, measured on one window of ``n`` steps of ``model``.

    pointer   every tensor crossing the front lies at the same card address on both sides: the input
              tensors as the CuPy arrays the adapter's ``put_field`` receives, and the output tensors as the
              CuPy arrays they are made from (DLPack, no copy at the crossing).
    in_place  a PyTorch in-place write cannot reach the engine: the engine reads an input's values into its
              own buffer and an output is a new array, so writing into an input or an output after the call
              leaves the module's base state and the next forward's bytes unchanged; writing into an input
              between the forward and ``backward()`` is refused by PyTorch by name (the input is saved for the
              backward pass), so the gradient cannot be of other values than the forward's.
    memory    peak card memory of the native gradient alone and of the same gradient through the front
              (forward + ``backward()``), each from an emptied CuPy pool: CuPy's pool keeps every block it
              took, so its size after the call is its high-water mark; PyTorch's peak is added for the front.
    fd        the front's own finite-difference ratio: central differences of ``J = sum <seeds, y>`` through
              the front's forward (the engine's own steps) along a large-scale direction on ``fd_fields``, over
              ``<x.grad, dx>``, at the three sizes ``FD_SIZES``.  ``fd_fields`` defaults to the adapter's
              ``fd_fields`` (the fields an engine can be perturbed in by a tenth of their spread and still run:
              ArWen Global refuses such a change of spectral log surface pressure), else every input.
    """
    import torch
    import cupy as cp
    from woof.ad.torch import bridge

    ad = model.adapter
    out = {}
    # ---- pointer ------------------------------------------------------------------------------------
    seen = []
    orig_put = ad.put_field

    def put_field(state, name, values):
        seen.append((name, int(values.data.ptr)))
        return orig_put(state, name, values)

    x = model.initial(dtype=torch.float32)
    model.adapter = dataclasses_replace(ad, put_field=put_field)
    try:
        with torch.no_grad():
            y = model(x, steps=n)
    finally:
        model.adapter = ad
    ins = [{"field": f, "torch_ptr": hex(x[f].data_ptr()), "cupy_ptr": hex(p), "same": x[f].data_ptr() == p}
           for (f, p) in seen if f in x]
    outs = []
    for f, t in y.items():
        a = bridge.to_cupy(t)
        back = bridge.to_torch(a)
        outs.append({"field": f, "torch_ptr": hex(t.data_ptr()), "cupy_ptr": hex(int(a.data.ptr)),
                     "same": t.data_ptr() == int(a.data.ptr) == back.data_ptr()})
    out["pointer"] = {"inputs": ins, "outputs": outs,
                      "holds": bool(ins) and all(r["same"] for r in ins + outs)}
    # ---- in place -----------------------------------------------------------------------------------
    def base_bytes():
        return {f: ad.get_field(model._base, f).get().tobytes() for f in model.inputs}

    before_base = base_bytes()
    y_bytes = {f: _np(t).tobytes() for f, t in y.items()}
    with torch.no_grad():
        for f in model.inputs:
            x[f].add_(1.0)
        for f in y:
            y[f].mul_(2.0)
    base_same = base_bytes() == before_base
    with torch.no_grad():
        y2 = model(model.initial(dtype=torch.float32), steps=n)
    forward_same = {f: _np(t).tobytes() for f, t in y2.items()} == y_bytes
    xg = model.initial(dtype=torch.float64, requires_grad=True)
    yg = model(xg, steps=n)
    loss = sum((yg[f] * torch.as_tensor(seeds[f], dtype=torch.float64, device=model.device)).sum()
               for f in model.outputs if f in seeds)
    f0 = model.inputs[0]
    with torch.no_grad():
        xg[f0].add_(1.0)
    try:
        loss.backward()
        refused = None
    except RuntimeError as exc:
        refused = str(exc).splitlines()[0]
    out["in_place"] = {"base_state_unchanged_after_writes": base_same,
                       "next_forward_bytes_unchanged": forward_same,
                       "write_between_forward_and_backward": refused or "NOT REFUSED",
                       "holds": bool(base_same and forward_same and refused)}
    del x, y, y2, xg, yg, loss
    # ---- memory -------------------------------------------------------------------------------------
    pool = cp.get_default_memory_pool()
    cseeds = {f: cp.asarray(seeds[f]) for f in model.outputs if f in seeds}

    def emptied():
        cp.cuda.Device().synchronize()
        torch.cuda.synchronize()
        pool.free_all_blocks()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    emptied()
    held0 = pool.total_bytes()
    g = ad.gradient(ad.copy_state(model._base), model.cfg, n, cseeds, model.slots)
    cp.cuda.Device().synchronize()
    native = pool.total_bytes() - held0
    del g
    emptied()
    held0 = pool.total_bytes()
    xm = model.initial(dtype=torch.float64, requires_grad=True)
    ym = model(xm, steps=n)
    lm = sum((ym[f] * torch.as_tensor(seeds[f], dtype=torch.float64, device=model.device)).sum()
             for f in model.outputs if f in seeds)
    lm.backward()
    cp.cuda.Device().synchronize()
    front = pool.total_bytes() - held0 + torch.cuda.max_memory_allocated()
    grad_mem = {f: xm[f].grad.detach().clone() for f in model.inputs}
    del xm, ym, lm
    emptied()
    out["memory"] = {"native_peak_bytes": int(native), "front_peak_bytes": int(front),
                     "overhead_bytes": int(front - native),
                     "overhead_fraction": (float(front - native) / native) if native else None}
    # ---- finite differences through the front ---------------------------------------------------------
    rng = np.random.default_rng(seed)
    fd_fields = tuple(fd_fields or getattr(ad, "fd_fields", ()) or model.inputs)
    base64 = model.initial(dtype=torch.float64)
    dx = {}
    for f in model.inputs:
        v = _np(base64[f])
        sd = float(np.std(v)) or 1.0
        dx[f] = (1e-1 * sd * _smooth(rng, v.shape)) if f in fd_fields else np.zeros_like(v)
    wt = {f: torch.as_tensor(seeds[f], dtype=torch.float64, device=model.device)
          for f in model.outputs if f in seeds}

    def J(e):
        xe = {f: base64[f] + e * torch.as_tensor(dx[f], device=model.device) for f in model.inputs}
        with torch.no_grad():
            ye = model(xe, steps=n)
        return float(sum((ye[f].double() * wt[f]).sum() for f in wt))

    deriv = float(sum(np.sum(_np(grad_mem[f]) * dx[f]) for f in model.inputs))
    rows = []
    for e in FD_SIZES:
        c = (J(e) - J(-e)) / (2 * e)
        rows.append({"size": e, "central": c, "ratio": c / deriv if deriv else float("nan")})
    out["fd"] = {"fields": list(fd_fields), "derivative": deriv, "rows": rows,
                 "direction": "large-scale (Fourier modes < 4 on the last two axes), 0.1 of each field's spread"}
    log(f"  front: pointer {'same' if out['pointer']['holds'] else 'DIFFERENT'} "
        f"({len(ins)} in, {len(outs)} out); in-place {'cannot reach the engine' if out['in_place']['holds'] else 'FAILED'}"
        f" (between forward and backward: {out['in_place']['write_between_forward_and_backward'][:80]}); "
        f"memory native {native / 2**20:.1f} MiB, front {front / 2**20:.1f} MiB; "
        f"FD/AD " + ", ".join(f"{r['ratio']:.4f} at {r['size']:g}" for r in rows))
    return out


def dataclasses_replace(obj, **kw):
    import dataclasses
    return dataclasses.replace(obj, **kw)


def check(case: str = "storm32-radstep", steps=(1, 6), *, slots: int = 3, reference_python: str | None = None,
          directions: dict | None = None, workdir=None, log=print) -> dict:
    """Run the checks on ``case``; returns the receipt (``passed`` is the verdict)."""
    import torch
    from woof.ad.regional import gates as RG, session
    from woof.ad.regional.cases import CASES, snapshot
    from woof.ad import gates as G
    from woof.ad.torch.bridge import EngineModel
    import cupy as cp
    import woof

    t0 = time.time()
    steps = [int(n) for n in steps]
    directions = directions or {1: ("white-dyn",)}
    work = pathlib.Path(workdir or tempfile.mkdtemp(prefix="gpuwm-ad-torch-check-")).resolve()
    work.mkdir(parents=True, exist_ok=True)   # absolute: the reference process runs in another folder
    fields = RG.FIELDS
    model = EngineModel.from_case("arwen-regional", case, inputs=fields, outputs=fields)
    start, cfg = model._base, model.cfg
    x0 = {f: session.get_field(start, f).get().copy() for f in fields}
    receipt = {"case": case, "case_note": CASES[case].note, "steps": steps, "slots": slots,
               "sizes": list(RG.SIZES), "woof": woof.__version__, "torch": torch.__version__,
               "cupy": cp.__version__, "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               "reference_python": reference_python, "compiler": model.compiler, "windows": {}}
    log(_compiler_line(model.compiler))

    def front_grad(n, seeds, s=None, dtype=torch.float64):
        x = model.initial(dtype=dtype, requires_grad=True)
        y = model(x, steps=n, slots=s)
        w = {f: torch.as_tensor(seeds[f], dtype=dtype, device=model.device) for f in fields}
        loss = sum((y[f] * w[f]).sum() for f in fields)
        loss.backward()
        timing = dict(model.last)
        return {f: _np(x[f].grad) for f in fields}, timing

    def native_grad(n, seeds, s=None):
        t = time.perf_counter()
        g = session.Adjoint(snapshot(start), cfg).gradient(n, {f: seeds[f] for f in fields}, slots=s)
        cp.cuda.Stream.null.synchronize()
        native_grad.seconds = time.perf_counter() - t
        return {f: v.get() for f, v in g.items()}

    for n in steps:
        win = {}
        receipt["windows"][str(n)] = win
        log(f"[{case}] window of {n} step(s)")
        # ---- G1 ----------------------------------------------------------------------------------
        refs = {"same_install": sys.executable}
        if reference_python:
            refs["reference"] = reference_python
        with torch.no_grad():
            y = model(model.initial(dtype=torch.float32), steps=n)
        front_end = {f: _np(y[f]) for f in fields}
        g1 = {}
        for tag, py in refs.items():
            path = work / f"forward_{tag}_{n}.npz"
            RG._reference(py, ["forward", case, str(n), str(path)], log)
            z = np.load(path)
            meta = json.loads(str(z["__meta__"]))
            d = RG._bytes_differing({f: z[f] for f in fields}, front_end)
            g1[tag] = {"bytes_differing": sum(d.values()), "per_field": d,
                       "reference": {k: meta.get(k) for k in ("woof", "gpuwm_file", "adjoint_imported", "record")}}
            log(f"  G1 front forward vs {tag}: {g1[tag]['bytes_differing']} bytes differing")
        win["g1"] = g1
        # ---- parity, G4, linearity ---------------------------------------------------------------
        _, w1 = RG._directions(x0, fields, fields, "white", seed=11)
        _, w2 = RG._directions(x0, fields, fields, "white", seed=12)
        gf, timing = front_grad(n, w1)
        win["timing_whole"] = timing
        gn = native_grad(n, w1)
        win["timing_native_whole_s"] = native_grad.seconds
        d = RG._bytes_differing(gn, gf)
        par = {"whole": {"bytes_differing": sum(d.values()), "per_field": d}}
        if n > 1:
            gfs, timing_s = front_grad(n, w1, s=slots)
            gns = native_grad(n, w1, s=slots)
            d1 = RG._bytes_differing(gns, gfs)
            d2 = RG._bytes_differing(gn, gfs)
            par[f"slots_{slots}"] = {"bytes_differing": sum(d1.values()), "per_field": d1,
                                     "against_whole_recording": sum(d2.values())}
            win["timing_slots"] = timing_s
        win["parity"] = par
        log(f"  parity with the native adjoint: " + ", ".join(f"{k} {v['bytes_differing']} B" for k, v in par.items()))
        gf2, _ = front_grad(n, w1)
        gz, _ = front_grad(n, {f: np.zeros_like(w1[f]) for f in fields})
        flat = lambda g: np.concatenate([g[f].ravel() for f in fields])
        win["g4"] = {"repeat": G.repeatable(flat(gf), flat(gf2)), "zero_seed": G.zero_in_zero_out(flat(gz))}
        a, b = 0.7, -1.3
        gw2, _ = front_grad(n, w2)
        gmix, _ = front_grad(n, {f: a * w1[f] + b * w2[f] for f in fields})
        lhs, rhs = flat(gmix), a * flat(gf) + b * flat(gw2)
        rel = float(np.linalg.norm(lhs - rhs) / max(np.linalg.norm(rhs), 1e-300))
        tol = 1e-12 if session.gradient_precision() == "f64" else 1e-4      # the adjoint's own rounding
        win["linear"] = {"relative": rel, "tolerance": tol, "holds": bool(rel <= tol)}
        log(f"  G4 repeat {win['g4']['repeat']['bytes_differing']} B, zero seed "
            f"{win['g4']['zero_seed']['nonzero_words']} nonzero words; linear {rel:.2e}")
        win["front"] = front_extras(model, n, w1, fd_fields=("thp",), log=log)
        # ---- G3 ----------------------------------------------------------------------------------
        g3 = {}
        for dname in directions.get(n, ("smooth-dyn",)):
            pert, meas, pattern = RG.direction_spec(dname)
            dx, dy = RG._directions(x0, pert, meas, pattern)
            gd, _ = front_grad(n, dy)
            dirs_path, grads_path, fd_path = (work / f"dirs_{dname}_{n}.npz", work / f"grads_{dname}_{n}.npz",
                                              work / f"fd_{dname}_{n}.json")
            np.savez(dirs_path, **{"dx_" + f: dx[f] for f in fields}, **{"dy_" + f: dy[f] for f in fields})
            np.savez(grads_path, **{"g_" + f: gd[f] for f in fields})
            py = reference_python or sys.executable
            RG._reference(py, ["fd", case, str(n), str(dirs_path), str(grads_path),
                               ",".join(repr(float(e)) for e in RG.SIZES), str(fd_path)], log)
            fd = json.loads(fd_path.read_text(encoding="utf-8"))
            rows = fd["rows"]
            derivative = float(sum(np.sum(gd[f] * dx[f]) for f in fields))
            floor = float(8.0 * np.finfo(np.float32).eps * fd["weighted_terms_l2"])
            switches = [{"plus": r["switches_plus"], "minus": r["switches_minus"]} for r in rows]
            res = G.taylor_test(fd["J0"], [r["J_plus"] for r in rows], [r["J_minus"] for r in rows],
                                list(RG.SIZES), derivative, floor=floor, switches=switches,
                                plus_derivatives=[r["lin_plus"] / r["size"] for r in rows],
                                central_derivatives=[(r["lin_plus"] - r["lin_minus"]) / (2 * r["size"])
                                                     for r in rows])
            # The rule of `woof adjoint-test`. Breakage it prevents: over 6 steps of storm32-radstep the 6th-order
            # filter's limiter decides otherwise on 83,000 faces and more at every size, and the two doors gave the
            # same gradient, byte for byte, "not-judgeable" there and "fail" here.
            res = RG._limiter_kink(res, switches)
            g3[dname] = {**res.as_dict(), "perturbed": list(pert), "measured": list(meas), "pattern": pattern,
                         "scoped_out": RG._scoped_out(n, pattern, cfg),
                         "reference": {k: fd[k] for k in ("woof", "gpuwm_file", "adjoint_imported", "record")}}
            log(f"  G3 {dname}: {res.outcome} ({res.reason})")
        win["g3"] = g3
    receipt["seconds"] = time.time() - t0
    receipt["passed"] = _verdict(receipt)
    return receipt


def _verdict(r: dict) -> bool:
    ok = True
    for win in r["windows"].values():
        ok &= all(v["bytes_differing"] == 0 for v in win["g1"].values())
        ok &= all(v["bytes_differing"] == 0 for v in win["parity"].values())
        ok &= all(v.get("against_whole_recording", 0) == 0 for v in win["parity"].values())
        ok &= win["g4"]["repeat"]["holds"] and win["g4"]["zero_seed"]["holds"] and win["linear"]["holds"]
        ok &= all(v["outcome"] != "fail" for v in win["g3"].values() if not v.get("scoped_out"))
        if "front" in win:
            ok &= win["front"]["pointer"]["holds"] and win["front"]["in_place"]["holds"]
    return bool(ok)


def adapter_check(engine: str, case: str, steps=(1,), *, slots: int | None = None, seed: int = 11,
                  model=None, fd_fields=None, log=print) -> dict:
    """The front's own checks for any registered engine, on one of its built-in cases.

    G1 here is in one process: the front's forward against the adapter's own
    steps from the same start (the engine's package compares its forward with
    its released wheel).  Parity, linearity and G4 are as in :func:`check`.
    """
    import torch
    import cupy as cp
    from woof.ad import gates as G
    from woof.ad.torch.bridge import EngineModel

    t0 = time.time()
    if model is None:
        model = EngineModel.from_case(engine, case)
    ad, fields, outs, cfg = model.adapter, model.inputs, model.outputs, model.cfg
    x0 = {f: ad.get_field(model._base, f).get().copy() for f in (*fields, *outs)}
    rng = np.random.default_rng(seed)

    def white():   # seeds on the outputs (an engine may refuse some outputs: build the model with the allowed ones)
        out = {}
        for f in outs:
            sd = float(np.std(x0[f].astype(np.float64))) or 1.0
            out[f] = rng.standard_normal(x0[f].shape) / sd
        return out

    def front_grad(n, seeds, s=None):
        x = model.initial(dtype=torch.float64, requires_grad=True)
        y = model(x, steps=n, slots=s)
        loss = sum((y[f] * torch.as_tensor(seeds[f], device=model.device)).sum() for f in outs)
        loss.backward()
        return {f: _np(x[f].grad) for f in fields}, dict(model.last)

    def native_grad(n, seeds, s=None):
        t = time.perf_counter()
        g = ad.gradient(ad.copy_state(model._base), cfg, n, {f: cp.asarray(seeds[f]) for f in outs}, s)
        cp.cuda.Stream.null.synchronize()
        return {f: cp.asnumpy(g[f]) for f in fields}, time.perf_counter() - t

    def differing(a, b, names=None):
        return {f: int(np.count_nonzero(np.ascontiguousarray(a[f]).view(np.uint8)
                                        != np.ascontiguousarray(b[f]).view(np.uint8))) for f in (names or fields)}

    flat = lambda g: np.concatenate([g[f].ravel() for f in fields])
    receipt = {"engine": engine, "case": case, "steps": [int(n) for n in steps], "slots": slots,
               "torch": torch.__version__, "cupy": cp.__version__,
               "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "compiler": model.compiler,
               "windows": {}}
    log(_compiler_line(model.compiler))
    for n in receipt["steps"]:
        win = receipt["windows"][str(n)] = {}
        log(f"[{engine} {case}] window of {n} step(s)")
        st = ad.advance(ad.copy_state(model._base), cfg, n)
        plain = {f: ad.get_field(st, f).get() for f in outs}
        del st
        with torch.no_grad():
            y = model(model.initial(dtype=torch.float32), steps=n)
        d = differing(plain, {f: _np(y[f]) for f in outs}, outs)
        win["g1_in_process"] = {"bytes_differing": sum(d.values()), "per_field": d}
        w1, w2 = white(), white()
        gf, timing = front_grad(n, w1, slots)
        gn, tn = native_grad(n, w1, slots)
        d = differing(gn, gf)
        win["parity"] = {"bytes_differing": sum(d.values()), "per_field": d}
        win["timing"] = {**timing, "native_alone_s": tn}
        gf2, _ = front_grad(n, w1, slots)
        gz, _ = front_grad(n, {f: np.zeros_like(w1[f]) for f in outs}, slots)
        win["g4"] = {"repeat": G.repeatable(flat(gf), flat(gf2)), "zero_seed": G.zero_in_zero_out(flat(gz))}
        a, b = 0.7, -1.3
        gw2, _ = front_grad(n, w2, slots)
        gmix, _ = front_grad(n, {f: a * w1[f] + b * w2[f] for f in outs}, slots)
        lhs, rhs = flat(gmix), a * flat(gf) + b * flat(gw2)
        rel = float(np.linalg.norm(lhs - rhs) / max(np.linalg.norm(rhs), 1e-300))
        # what it prevents: a front that drops, doubles or mixes seeds is wrong at order 1; the adjoint's own
        # rounding is 1e-12 for a float64 adjoint and about 1e-5 for a float32 one (ArWen Global, T127: 9.8e-6)
        tol = 1e-12 if getattr(ad, "adjoint_precision", "float64") == "float64" else 1e-4
        win["linear"] = {"relative": rel, "tolerance": tol, "holds": bool(rel <= tol)}
        log(f"  G1 in process {win['g1_in_process']['bytes_differing']} B; parity {win['parity']['bytes_differing']} B; "
            f"repeat {win['g4']['repeat']['bytes_differing']} B; zero seed {win['g4']['zero_seed']['nonzero_words']} "
            f"nonzero words; linear {rel:.2e}; forward {timing.get('forward_s', 0):.3f} s, backward "
            f"{timing.get('backward_s', 0):.3f} s (native alone {tn:.3f} s)")
        win["front"] = front_extras(model, n, w1, fd_fields=fd_fields, log=log)
    ok = all(w["g1_in_process"]["bytes_differing"] == 0 and w["parity"]["bytes_differing"] == 0
             and w["g4"]["repeat"]["holds"] and w["g4"]["zero_seed"]["holds"] and w["linear"]["holds"]
             and w["front"]["pointer"]["holds"] and w["front"]["in_place"]["holds"]
             for w in receipt["windows"].values())
    receipt["seconds"] = time.time() - t0
    receipt["passed"] = bool(ok)
    log(f"verdict: {'PASS' if ok else 'FAIL'} ({receipt['seconds']:.0f} s)")
    return receipt


def _compiler_line(c: dict) -> str:
    """One line: which NVRTC built the kernels (a forecast's bytes follow it)."""
    pk = ", ".join(c.get("nvrtc_packages") or []) or "no NVRTC package"
    return (f"kernels built by NVRTC {c.get('nvrtc')} ({pk}; {c.get('nvrtc_library') or 'path unknown'}); "
            f"{c.get('cupy')}; torch {c.get('torch')} (CUDA {c.get('torch_cuda')})")


def summary_lines(r: dict) -> list[str]:
    lines = [f"case {r['case']} ({r['case_note']}); woof {r['woof']}, torch {r['torch']}, {r['card']}"]
    if r.get("compiler"):
        lines.append(_compiler_line(r["compiler"]))
    for n, win in r["windows"].items():
        g1 = ", ".join(f"{k} {v['bytes_differing']} B" for k, v in win["g1"].items())
        par = ", ".join(f"{k} {v['bytes_differing']} B" for k, v in win["parity"].items())
        lines.append(f"{n} step(s): G1 front forward vs engine alone: {g1}")
        lines.append(f"  parity with the native adjoint: {par}")
        lines.append(f"  G4 repeat {win['g4']['repeat']['bytes_differing']} B; zero seed "
                     f"{win['g4']['zero_seed']['nonzero_words']} nonzero words; linear {win['linear']['relative']:.1e}")
        t = win.get("timing_whole", {})
        if t:
            lines.append(f"  time: forward {t.get('forward_s', 0):.3f} s, backward {t.get('backward_s', 0):.3f} s "
                         f"(native adjoint alone {win.get('timing_native_whole_s', 0):.3f} s)")
        for d, v in win["g3"].items():
            ratios = ", ".join("nan" if not math.isfinite(x) else f"{x:.4f}" for x in v["ratios"])
            lines.append(f"  G3 {d}: {v['outcome']} - central/derivative by size: {ratios}")
    lines.append(f"verdict: {'PASS' if r['passed'] else 'FAIL'} ({r['seconds']:.0f} s)")
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m woof.ad.torch.check", description=__doc__.split("\n\n")[0])
    p.add_argument("--engine", default="arwen-regional",
                   help="engine name (woof.ad.torch.registry); engines other than arwen-regional run "
                        "adapter_check: G1 in one process, parity, linearity, G4")
    p.add_argument("--case", default=None, help="a built-in case of the engine (default storm32-radstep for arwen-regional: storm32's window starts on a radiation call, so a window of more than one step there is refused as held radiation)")
    p.add_argument("--steps", default="1,6", help="windows, comma separated (default 1,6)")
    p.add_argument("--slots", type=int, default=3,
                   help="checkpoint slots for the parity check (default 3; 0 records the whole window)")
    p.add_argument("--reference-python", default=None,
                   help="interpreter of an environment with the released wheel, for G1 and G3")
    p.add_argument("--json", default=None, help="write the receipt here")
    p.add_argument("--workdir", default=None)
    a = p.parse_args(argv)
    if a.engine != "arwen-regional":
        from woof.ad.torch.registry import get
        case = a.case or (get(a.engine).cases[:1] or ("",))[0]
        r = adapter_check(a.engine, case, [int(s) for s in a.steps.split(",")],
                          slots=None if a.slots <= 0 else a.slots)
        if a.json:
            pathlib.Path(a.json).write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
        return 0 if r["passed"] else 1
    r = check(a.case or "storm32-radstep", [int(s) for s in a.steps.split(",")], slots=a.slots, reference_python=a.reference_python,
              workdir=a.workdir)
    for ln in summary_lines(r):
        print(ln)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
