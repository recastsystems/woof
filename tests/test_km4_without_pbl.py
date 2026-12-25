"""km_opt = 4 is a horizontal closure: with no PBL scheme it leaves the wind's vertical profile alone.

WRF's smag2d_km copies the horizontal coefficient into xkmv for the horizontal diffusion of w
(module_diffusion_em.F:2020) and sets xkhv to 0, but with bl_pbl_physics = 0 vertical_diffusion_2 also reads that
xkmv.  c_s^2 * area * deformation is hundreds to thousands of m2/s at 3 km; over a 20 to 50 m layer the explicit step
allows about 0.5 dz^2/dt, some tens.  A real 3 km start (Washington Cascades, 16 Dec 2026 18Z, 27 s steps) went from
32 to 216 m/s in one step and was not finite in the next.  Strict numerics, and physics.mode = "exact", keep WRF's rows.
"""
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

from woof.config import RunConfig


def _setup(**kw):
    import cupy as cp
    from woof.core.diagnostics import update_diagnostics
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest
    cfg = RunConfig(nx=24, ny=24, nz=30, dx=3000.0, dy=3000.0, ztop=6000.0, dt=18.0, run_seconds=0.0,
                    km_opt=4, diff_opt=2, c_s=0.25, **kw)
    coord = make_vertical_coord(cfg.nz, stretch=2.5)
    base = make_base_state(coord, lambda z: 300.0 + 0.004*np.asarray(z), p_surf=cfg.p_surf, ztop=cfg.ztop)
    s = init_at_rest(cfg, coord, base)
    x = 2*np.pi*np.arange(cfg.nx)/cfg.nx
    k = np.arange(cfg.nz)[:, None, None]
    # a 20 m/s jet of deforming flow whose speed alternates from layer to layer
    u = 10.0 + 2.0*(-1.0)**k + 10.0*np.sin(x)[None, :, None]*np.ones((1, 1, cfg.nx+1))
    v = 10.0*np.sin(x)[None, None, :]*np.ones((cfg.nz, cfg.ny+1, 1))
    s.u[...] = cp.asarray(np.broadcast_to(u, s.u.shape), dtype=cp.float32)
    s.v[...] = cp.asarray(np.broadcast_to(v, s.v.shape), dtype=cp.float32)
    update_diagnostics(s, cfg.hypsometric_opt)
    s.u0[...] = s.u
    s.v0[...] = s.v
    return cfg, s


def _rows(cfg, s):
    import cupy as cp
    from woof.core import dycore as dy
    km, kh = s.scratch(s.p.shape, "smag_km"), s.scratch(s.p.shape, "smag_kh")
    specs = dy._smag2d_specs(s, km, kh)
    dy._compute_wrf_smag_tendencies(s, cfg, km, kh, specs, time_t=False)
    return {q: cp.asnumpy(s.scratch(f.shape, q)).astype(float) for f, *_r, q, _g in specs[:3]}, cp.asnumpy(km).astype(float)


def _check(**kw):
    """The held rows of the wind without a PBL scheme minus those with one, above the lowest level."""
    cfg, s = _setup(bl_pbl_physics=0, **kw)
    off, km = _rows(cfg, s)
    on, _ = _rows(dataclasses.replace(cfg, bl_pbl_physics=1), s)
    dz = np.diff(np.asarray(s.height_half())).min()
    mass = float(s.mub2d.max())
    return {q: float(np.abs(off[q][1:] - on[q][1:]).max())/mass for q in off}, km.max()*cfg.dt/dz**2


LAYER = dict(damp_opt=1, zdamp=1500.0, dampcoef=0.05)


def _check_the_layer():
    """What the lack of a PBL scheme adds to u below WRF's diffusive damping layer (its top 1500 m) and inside it.  A flux between two
    levels takes the mean of their coefficients, so the first level under the layer (half levels 540 to 590 m apart here) still feels it."""
    cfg, s = _setup(bl_pbl_physics=0, **LAYER)
    off, _ = _rows(cfg, s)
    on, _ = _rows(dataclasses.replace(cfg, bl_pbl_physics=1), s)
    extra = np.abs(off["smag_ru"] - on["smag_ru"]).max(axis=(1, 2)) / float(s.mub2d.max())
    height = np.asarray(s.height_half())
    print(np.array2string(np.stack([height, extra]).T[-8:], precision=3))
    return extra[1:][height[1:] < cfg.ztop - cfg.zdamp - 700.0].max(), extra[height > cfg.ztop - 700.0].max()


def _ten_steps(**kw):
    import cupy as cp
    from woof.core.dycore import step
    cfg, s = _setup(bl_pbl_physics=0, **kw)
    for n in range(10):
        step(s, cfg)
        top = float(cp.abs(s.u).max())
        assert top < 40.0, f"step {n + 1}: {top} m/s from a start of 22 m/s"


def _child(numerics, body):
    """Run ``body`` in a process of its own: one process has one numerics mode, and the battery's is strict."""
    root = Path(__file__).resolve().parents[1]
    code = "import sys\nsys.path[:0] = ['tests', '.']\nimport test_km4_without_pbl as t\n" + body
    env = {k: v for k, v in os.environ.items() if k != "GPUWM_WRF_EXACT"}
    r = subprocess.run([sys.executable, "-c", code], cwd=root, env={**env, "GPUWM_NUMERICS": numerics},
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    print(r.stdout)


@requires_gpu
def test_no_interior_vertical_mixing_with_the_horizontal_coefficient():
    _child("fast", "extra, number = t._check()\nassert number > 0.5, number\nassert not any(extra.values()), extra\n"
           "from woof import correct_mode\nextra, _ = t._check(**correct_mode.resolve('exact').settings)\n"
           "assert extra['smag_ru'] > 1e-4, extra")


@requires_gpu
def test_strict_numerics_keep_wrfs_rows():
    _child("strict", "extra, _ = t._check()\nassert extra['smag_ru'] > 1e-4, extra")


@requires_gpu
def test_a_sheared_deforming_flow_stays_bounded():
    _child("fast", "t._ten_steps()")


@requires_gpu
def test_the_damping_layer_mixes_up_the_column_inside_itself_alone():
    """damp_opt = 1 raises a vertical pair of its own.  Started from the horizontal coefficient, as WRF's is, it brought that
    coefficient back into the whole column; default numerics take what the layer alone gives."""
    _child("fast", "below, inside = t._check_the_layer()\nassert inside > 1e-6 and below < 1e-9, (below, inside)\n"
           "t._ten_steps(**t.LAYER)")
