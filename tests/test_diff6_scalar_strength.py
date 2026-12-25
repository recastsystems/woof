"""The sixth-order filter takes the same share of a two-grid-length wave out of water as out of heat.

``diff_6th_factor`` is the share of a 2dx wave removed in one time step (WRF README.namelist: "max value 1.0
corresponds to complete removal of 2dx wave in one timestep").  sixth_order_diffusion builds its coefficient as
factor/64/(2*dt) from the dt it is handed.  WRF's rk_tendency hands it the time step for u, v, w and theta;
rk_scalar_tend hands it the first Runge-Kutta stage's, a third of the step, and then applies the tendency over the
whole step (solve_em.F, module_em.F:1378), so vapour, cloud, rain, number and TKE rows are filtered three times as
hard as the namelist asks.  NOAA's WRF 3.9 fork (RAP, HRRR) rebuilds the whole step there.
``diff_6th_form = "wrf_461_whole_step"`` (experimental, off by default) does so with WRF 4.6.1's factor and edges.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

from woof.config import RunConfig

FACTOR = 0.12


def shares(**kw):
    """The share of a checkerboard one held tendency row takes out in a step: vapour, rain, theta."""
    import cupy as cp
    from woof.core import dycore as dy
    from woof.core.diagnostics import update_diagnostics
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    n = 24
    cfg = RunConfig(nx=n, ny=n, nz=6, dx=3000.0, dy=3000.0, ztop=9000.0, dt=18.0, run_seconds=0.0, moist=True,
                    mp_physics=1, moist_adv_opt=1, km_opt=4, diff_6th_opt=2, diff_6th_factor=FACTOR, bl_pbl_physics=0, **kw)
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 300.0 + 0.004*np.asarray(z), p_surf=cfg.p_surf, ztop=cfg.ztop)
    s = init_moist_balanced(cfg, coord, base, lambda z: 2e-3 + 0.0*np.asarray(z))
    j, i = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    wave = cp.asarray((-1.0)**(i+j), cp.float32)[None]
    s.qv[...] = 2e-3 + 1e-3*wave
    s.qr[...] = 2e-3 + 1e-3*wave
    s.thp[...] += 0.5*wave
    update_diagnostics(s, cfg.hypsometric_opt)
    for q in ("qv", "qr", "thp"):
        getattr(s, q + "0")[...] = getattr(s, q)
    dy.prepare_fixed_tendencies(s, cfg)
    mass = float(s.mub2d.max())
    return [float(cp.abs(s.scratch(s.p.shape, slot)).max())*cfg.dt/mass/amp
            for slot, amp in (("smag_rqv", 1e-3), ("smag_rqr", 1e-3), ("smag_rth", 0.5))]


def _child(numerics, body):
    """Run ``body`` in a process of its own: one process has one numerics mode, and the battery's is strict."""
    root = Path(__file__).resolve().parents[1]
    code = "import sys\nsys.path[:0] = ['tests', '.']\nimport test_diff6_scalar_strength as t\n" + body
    env = {k: v for k, v in os.environ.items() if k != "GPUWM_WRF_EXACT"}
    r = subprocess.run([sys.executable, "-c", code], cwd=root, env={**env, "GPUWM_NUMERICS": numerics},
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr


SAME = "assert all(abs(g - t.FACTOR) < 0.002 for g in got), got\n"
WRFS = "assert abs(got[0]/got[2] - 3) < 0.05 and abs(got[1]/got[2] - 3) < 0.05, got\n"


@requires_gpu
def test_the_whole_step_form_filters_water_as_hard_as_heat():
    _child("fast", "got = t.shares(diff_6th_form='wrf_461_whole_step')\nprint(got)\n" + SAME)


@requires_gpu
def test_the_default_form_keeps_wrfs_strength():
    _child("fast", "got = t.shares()\n" + WRFS)
    _child("strict", "got = t.shares()\n" + WRFS)


@pytest.mark.parametrize("rk_ord", (2, 3))
def test_the_step_the_scalar_rows_are_built_on(rk_ord):
    from woof.core.dycore import _diff6_dt
    base = dict(nx=24, ny=24, nz=6, dx=3000.0, dy=3000.0, ztop=9000.0, dt=18.0, run_seconds=0.0, rk_ord=rk_ord)
    whole = RunConfig(**base, diff_6th_form="wrf_461_whole_step")
    assert [_diff6_dt(whole, q) for q in ("smag_ru", "smag_rth", "smag_rqv", "smag_rqc", "smag_rtke")] == [18.0]*5
    assert [_diff6_dt(RunConfig(**base), q) for q in ("smag_rth", "smag_rqv")] == [18.0, 18.0/rk_ord]


def test_the_form_is_admitted_and_an_unknown_one_is_not():
    from woof.config import _DYNAMICS_CHOICES
    from woof.core.dycore import DIFF6_FORMS
    assert _DYNAMICS_CHOICES["diff_6th_form"][0] == DIFF6_FORMS and "wrf_461_whole_step" in DIFF6_FORMS
