# SPDX-License-Identifier: Apache-2.0
"""The 6th-order filter's tangent-linear handlers against the engine's own float32 kernels, on a real launch.

    python tools/ad/regional/diff6_kernel_check.py CASE OUT.json

CASE is a case of ``woof.ad.regional.cases`` (a real one needs ``WOOF_AD_REAL_CASES``).  The case is built,
then every ``diff6``, ``diff6_seam_u`` and ``diff6_seam_v`` launch of the next engine step on u or v is
captured (inputs before the launch).  For each launch, the field and then the column mass are perturbed by
white noise at 1e-2 and 1e-3 of their spread, and the central difference of the engine's own kernel (rerun on
the captured inputs) is compared with the registered tangent-linear handler along the step the float32 inputs
really took.  Faces whose monotonic limiter (``diff_6th_opt=2``) decides otherwise in either signed run than
at the captured state are counted, and the points beside them (one point of halo) are reported apart:
``kept`` is where the kernel is linear in the step, ``all`` includes the flips.

Breakage it measures: storm48calm-real's white v direction read a steady -3.1 % in the one-step gate on a
96 GB card; ``kept`` shows whether the filter's derivative for v is right, ``faces_flipped`` how far a white
step moves the limiter (docs/adjoint.md, "The white v direction on storm48calm-real").
"""
from __future__ import annotations

import json
import sys

import numpy as np

NAMES = ("diff6", "diff6_seam_u", "diff6_seam_v")


def main(argv) -> int:
    case_name, out = argv[1], argv[2]
    import cupy as cp
    from woof.ad import observer
    caps = []

    class Cap:
        armed = False

        def __call__(self, phase, kernel, args, kwargs):
            if not self.armed or phase != "before" or kernel.name not in NAMES:
                return
            grid, block, kargs = observer._launch_parts(args, kwargs)
            caps.append((kernel.name, kernel.function, tuple(grid), tuple(block),
                         [a.copy(order="K") if isinstance(a, cp.ndarray) else a for a in kargs]))

    cap = Cap()
    observer.attach(cap)
    from woof.ad.regional.cases import build_case
    from woof.core import dycore
    state, cfg = build_case(case_name)
    cap.armed = True
    dycore.step(state, cfg)
    cp.cuda.Stream.null.synchronize()
    cap.armed = False
    observer.detach()
    ny, nx = int(cfg.ny), int(cfg.nx)
    del state
    cp.get_default_memory_pool().free_all_blocks()

    from woof.ad.regional import session
    from woof.ad.regional.reference import _LIMITER_SRC
    _, jvps, _ = session.load_handlers()
    lim = cp.RawModule(code=_LIMITER_SRC, options=("--fmad=false",)).get_function("diff6_limiter_state")

    def faces(f):
        nlev, nys, nxs = f.shape
        mx = cp.empty(f.shape, cp.uint8)
        my = cp.empty_like(mx)
        lim(((nxs + 31) // 32, (nys + 7) // 8, nlev), (32, 8, 1),
            (f, mx, my, np.int32(nlev), np.int32(ny), np.int32(nys), np.int32(nx), np.int32(nxs)))
        return mx, my

    def beside(fx, fy):
        # x face i lies between points i - 1 and i, y face j between rows j - 1 and j; one point of halo
        m = fx | cp.roll(fx, -1, axis=2) | fy | cp.roll(fy, -1, axis=1)
        for ax in (1, 2):
            m = m | cp.roll(m, 1, axis=ax) | cp.roll(m, -1, axis=ax)
        return m

    def run(fn, grid, block, pre, f=None, mut=None):
        a = [x.copy(order="K") if isinstance(x, cp.ndarray) else x for x in pre]
        if f is not None:
            a[0] = f
        if mut is not None:
            a[2] = mut
        fn(grid, block, tuple(a))
        cp.cuda.Stream.null.synchronize()
        return a[1].astype(cp.float64)

    def stats(fd, tl, m):
        a, b = fd[m], tl[m]
        nb = float(cp.sqrt(cp.sum(b * b)))
        return {"points": int(m.sum()),
                "ratio": float(cp.sum(a * b) / cp.sum(b * b)) if nb else None,
                "rel_l2": float(cp.sqrt(cp.sum((a - b) ** 2)) / nb) if nb else None}

    rng = np.random.default_rng(20261130)
    rows = []
    for idx, (name, fn, grid, block, pre) in enumerate(caps):
        f, mut = pre[0], pre[2]
        if name == "diff6":
            fld = {1: "u", 2: "v"}.get(int(pre[19]))
        else:
            fld = "u" if name.endswith("_u") else "v"
        if fld is None:
            continue
        base = run(fn, grid, block, pre)
        jvp = jvps[name]
        for which in ("f", "mut"):
            for rel in (1e-2, 1e-3):
                x = (f if which == "f" else mut).astype(cp.float64)
                s = float(cp.std(x)) or 1.0
                d = cp.asarray(rng.standard_normal(x.shape)) * s * rel
                xp, xm = (x + d).astype(cp.float32), (x - d).astype(cp.float32)
                half = (xp.astype(cp.float64) - xm.astype(cp.float64)) / 2.0
                if which == "f":
                    tp, tm = run(fn, grid, block, pre, f=xp), run(fn, grid, block, pre, f=xm)
                    tl = jvp(None, pre, {0: half})[1]
                    bx, by = faces(f)
                    px, py = faces(xp)
                    mx, my = faces(xm)
                    fx, fy = (px != bx) | (mx != bx), (py != by) | (my != by)
                    flipped, keep = int(fx.sum() + fy.sum()), ~beside(fx, fy)
                else:
                    tp, tm = run(fn, grid, block, pre, mut=xp), run(fn, grid, block, pre, mut=xm)
                    tl = jvp(None, pre, {2: half})[1]
                    flipped, keep = 0, cp.ones(tl.shape, bool)
                fd = (tp - tm) / 2.0
                moved = (tp != base) | (tm != base) | (tl != 0)
                r = {"launch": idx, "kernel": name, "field": fld, "perturbed": which, "rel_size": rel,
                     "faces_flipped": flipped, "all": stats(fd, tl, moved), "kept": stats(fd, tl, moved & keep)}
                rows.append(r)
                print(json.dumps(r), flush=True)
    import woof
    receipt = {"case": case_name, "woof": woof.__version__, "gpuwm_file": woof.__file__,
               "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "rows": rows}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=1)
    print("diff6 kernel check:", len(rows), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
