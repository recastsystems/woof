"""The regional adjoint differentiates the edge the forecast has.

Breakage this prevents: a specified domain's edge passes the model's own air out where the wind leaves
(``lbc_outflow = "model"``, woof/ingest/lateral_outflow.py), and the state the sensitivity door steps took
WRF's zone there instead: its forecast was another one along the sides, and the derivative of the outermost
row with respect to the air inside it was exactly 0 where the forecast's own is close to 1.

The differences are of the plain engine in a process with nothing attached; the gradient is of the recorded one.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from conftest import requires_gpu

COMMON = textwrap.dedent('''
    import json, sys, numpy as np
    mode, path = sys.argv[1:3]
    if mode == "adjoint":
        from woof.ad import regional
        regional.attach()
    import cupy as cp
    from woof.core import dycore
    from woof.ad.regional.cases import build_case, snapshot
    start, cfg = build_case("storm32", spinup=0)
    F = ("u", "v", "thp", "mup", "php", "qv")
    SIZE = {"u": .2, "v": .2, "thp": .1, "mup": 2., "php": 2., "qv": 1e-5}
    def smooth(shape):
        g = np.meshgrid(*[np.linspace(0, 1, m) for m in shape], indexing="ij")
        r = 1.0 + 0.3*np.sin(5*g[-1] + 1)*np.cos(4*g[-2])
        return cp.asarray(r*(1 + 0.3*np.cos(3*g[0])) if len(shape) > 2 else r)
    def outermost(a):
        m = cp.zeros(a.shape[-2:], bool); m[0] = m[-1] = True; m[:, 0] = m[:, -1] = True
        return m
''')
PLAIN = COMMON + textwrap.dedent('''
    x0 = {f: getattr(start, f).astype(cp.float64) for f in F}
    out, rows = {}, {}
    for given in ("thp", "qv", "u"):
        ends = []
        for sign in (1, -1):
            st = snapshot(start); x = getattr(st, given)
            x[...] = (x0[given] + sign*SIZE[given]*smooth(x.shape)).astype(x.dtype)
            moved = x.astype(cp.float64) - x0[given]
            dycore.step(st, cfg)
            ends.append((moved, {f: getattr(st, f).astype(cp.float64) for f in F}))
        out["dx/" + given] = (ends[0][0] - ends[1][0]).get()
        for f in F:
            d = ends[0][1][f] - ends[1][1][f]
            w = d*outermost(d)/2
            norm = float(cp.sqrt((w*w).sum()))
            if norm > 0:
                w = w/norm
                out[f"seed/{given}/{f}"] = w.get(); rows[f"{given}->{f}"] = float((w*d).sum())
    np.savez(path + ".npz", **out); json.dump(rows, open(path + ".json", "w"))
''')
ADJOINT = COMMON + textwrap.dedent('''
    z = np.load(path + ".npz"); rows = json.load(open(path + ".json")); res = {}
    from woof.ad.regional.session import Adjoint
    for key, fd in rows.items():
        given, f = key.split("->")
        g = Adjoint(snapshot(start), cfg).gradient(1, {f: cp.asarray(z[f"seed/{given}/{f}"])})
        res[key] = (fd, float((g[given].astype(cp.float64)*cp.asarray(z["dx/" + given])).sum()))
    print("RESULT " + json.dumps(res))
''')


def _run(script, *args):
    # A plain run's numerics: strict ones, the suite's own default, keep WRF's zone along the sides.
    env = {**os.environ, "GPUWM_NUMERICS": "fast"}
    proc = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, timeout=1800, env=env)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


@requires_gpu
def test_the_outermost_row_follows_the_model_s_air_in_the_gradient_as_in_the_forecast(tmp_path):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    path = str(tmp_path / "edge")
    _run(PLAIN, "plain", path)
    rows = json.loads(_run(ADJOINT, "adjoint", path).split("RESULT ", 1)[1])
    print({k: (f"{a:.4e}", f"{b:.4e}") for k, (a, b) in rows.items()})
    assert {"thp->thp", "qv->qv"} <= set(rows)               # the row does move with the air inside it
    for key in ("thp->thp", "qv->qv", "u->u"):
        moved, gradient = rows[key]
        assert gradient == pytest.approx(moved, rel=0.02), (key, moved, gradient)


@pytest.mark.parametrize("east,north", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_the_corner_square_has_its_derivative(east, north):
    """Named breakage: a specified domain's step launches ``edge_outflow_corner``, and the regional adjoint had no
    derivative of it, so every such gradient stopped at the first step.  The kernel is linear in the tables: the
    tangent must be the kernel itself, and the adjoint its transpose."""
    import cupy as cp
    import numpy as np
    from woof.ad.regional.families.lbc_outflow import handlers
    from woof.core.kernels import get_kernel
    nz, ny, nx, width, donor, zone = 4, 21, 26, 5, 4, 1
    rng = np.random.default_rng(3)
    xs, ys = (lambda n: (nz, n, width)), (lambda n: (nz, width, n))
    shapes = [xs(ny)]*2 + [ys(nx + 1)]*2 + [ys(nx)]*2 + [xs(ny + 1)]*2
    draw = lambda: [cp.asarray(rng.standard_normal(s), cp.float32) for s in shapes]
    numbers = (np.float32(12.0), *(np.int32(v) for v in (east, north, donor, zone, width, nz, ny, nx)))
    tables, bar = draw(), draw()
    after = [a.copy() for a in tables]
    get_kernel("lbc_outflow", "edge_outflow_corner")((2,), (128,), (*after, *numbers))
    tangent = handlers.JVP_HANDLERS["edge_outflow_corner"]({}, (*tables, *numbers), dict(enumerate(tables)))
    assert any(bool((a != b).any()) for a, b in zip(after, tables))
    for i in range(8):
        assert float(cp.abs(tangent[i] - after[i]).max()) < 2e-6, i
    grads = {}
    handlers.HANDLERS["edge_outflow_corner"]({}, (*tables, *numbers), dict(enumerate(bar)), grads)
    dot = lambda a, b: sum(float((a[i].astype(cp.float64)*b[i]).sum()) for i in range(8))
    assert dot(tangent, bar) == pytest.approx(dot(tables, grads), rel=1e-6)
