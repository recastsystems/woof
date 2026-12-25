"""Run on the regional mesh. CPU source promotion or native FP32 on a leased GPU."""

import hashlib
import json
import sys
from tempfile import TemporaryDirectory

import numpy as np
from check_fast_flux import compile_host, read


def check(path, gpu, directory):
    if gpu:
        import cupy as xp
        from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import (
            MpasGpuGeometry,
            Mpas4DVarTrajectory,
        )

        g = MpasGpuGeometry.from_mpas_nc(path)
        n, k = g.nCells, g.nVert
        m = Mpas4DVarTrajectory(g, dt=12.0)
        print(xp.cuda.runtime.getDeviceProperties(0)["name"], xp.__version__)
        dtype = np.float32
    else:
        xp = np
        dtype = np.float64
        n, k, width, coc, ne, x, y, a, w = read(path)
        call = compile_host(directory, dtype)
    shape = (n, k)

    def fl(t):
        return xp.full(shape, np.float32(t), dtype=dtype)

    th, dth, dqv = fl(290), fl(0.003), fl(-1.0e-7)
    if not gpu:
        fixed = (0, n * k, n, k, width, coc, ne, -x.astype(dtype), -y.astype(dtype))
        bg = (
            fl(1.0 / 450),
            w.astype(dtype),
            np.full(n, 1.0e-4, dtype=dtype),
            th,
            dth,
            dqv,
            12.0,
            4.5,
            1.0,
            5.5,
            float(np.float32(1.0 / 90)),
        )

    def run(op, state, others=()):
        if gpu:
            args = (state,) + ((others,) if others else ()) + (th, dth, dqv)
            return getattr(m, "step_" + op)(*args)
        out = [np.empty_like(state[0]) for _ in state]
        area = (a.astype(dtype),) if op == "adj" else ()
        call("4d_step_" + op, *fixed, *area, *bg, *state, *others, *out)
        return out

    rng = np.random.default_rng(849)

    def rand(lo, hi):
        return xp.asarray(rng.uniform(lo, hi, shape).astype("f"), dtype=dtype)

    st = [
        rand(1, 9),
        rand(-7, 4),
        rand(0.18, 0.45),
        rand(-2, 3),
        rand(0, 0.002),
        rand(6.0e-5, 3.0e-4),
        rand(1.5e-5, 6.0e-5),
        rand(4.0e-6, 8.0e-5),
    ]
    # Keep horizontal upwind decisions fixed while changing both winds.
    d = [
        st[0] * 0.125,
        st[1] * 0.125,
        rand(0.01, 0.15),
        rand(-0.3, 0.6),
        rand(-0.0001, 0.0002),
        rand(-1.0e-5, 3.0e-5),
        rand(-1.0e-5, 1.5e-5),
        rand(-3.0e-6, 3.0e-6),
    ]
    z = [rand(-0.35, 1.1) for _ in st]

    def dot(a, b):
        return sum(
            float(xp.sum(xp.multiply(aa, bb, dtype="d"), dtype="d"))
            for aa, bb in zip(a, b, strict=True)
        )

    p = run("tl", st, d)
    g0 = run("adj", st, z)
    lhs, rhs = dot(p, z), dot(d, g0)
    err = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
    del g0, z
    y0 = run("fwd", st)
    norm = dot(y0, y0) ** 0.5
    steps = np.logspace(0, -4, 9)
    res = []
    for e in steps:
        yh = run("fwd", [v + dtype(e) * dv for v, dv in zip(st, d, strict=True)])

        def sq(a, b, t):
            r = a.astype("d") - b - e * t.astype("d")
            return float((r * r).sum(dtype="d"))

        res.append(sum(sq(*q) for q in zip(yh, y0, p, strict=True)) ** 0.5)
        del yh
    slope = float(np.polyfit(np.log(steps), np.log(res), 1)[0])
    print(
        json.dumps(
            dict(
                shape=shape,
                precision=np.dtype(dtype).name,
                device="gpu" if gpu else "cpu",
                lhs=lhs,
                rhs=rhs,
                dot=err,
                eps=steps.tolist(),
                residual=res,
                slope=slope,
                relative_min=min(res) / norm,
                base_norm=norm,
                tl_norm=dot(p, p) ** 0.5,
                hashes=[
                    hashlib.sha256((v.get() if gpu else v).tobytes()).hexdigest()
                    for v in y0
                ],
            )
        )
    )
    if gpu:
        assert err < 1.0e-5 and res[2] < res[0] * 0.02
    else:
        assert err < 1.0e-13 and 1.97 < slope < 2.03


if __name__ == "__main__":
    with TemporaryDirectory() as wd:
        check(sys.argv[1], "gpu" in sys.argv[2:], wd)
