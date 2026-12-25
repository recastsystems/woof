"""Strict mode keeps physics and lateral relaxation when no mixing and no filter is chosen.

The defect: strict numerics fold the physics' dry and vapour rates and the stage-1 lateral relaxation of
u, v and theta into the held forward tendencies, and the two readers of those slots returned early
unless a mixing package, the sixth-order filter or nudging was on.  With ``km_opt = 1``, zero constant
K and ``diff_6th_opt = 0`` the run had no PBL, cumulus or radiation tendency and no relaxation of u, v
and theta, and said nothing.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

from conftest import requires_gpu

ROOT = pathlib.Path(__file__).resolve().parents[1]

PROBE = """
import sys
sys.path.insert(0, "tests")
import cupy as cp, numpy as np
from types import SimpleNamespace
from woof.wrf_exact import ENABLED
assert ENABLED
from woof.core import dycore
from woof.core.physics import PhysicsTendencies
import test_relaxed_mass_heat_gpu as T

def edge(diff6):
    state, cfg = T._isentropic(diff_6th_opt=diff6, moist=True)
    state.u[:, :, 1:-1] += 2.0
    before = state.u.get()
    dycore.step(state, cfg)
    return (state.u.get() - before)[5, 14, 2:5]

with_filter, without = edge(2), edge(0)
print("RELAX", *with_filter, *without)
assert np.abs(with_filter - without).max() < 0.02, (with_filter, without)

state, cfg = T._isentropic(diff_6th_opt=0, moist=True, specified=False)
rates = PhysicsTendencies.zeros(state)
for name, value in dict(ru=3.0, rv=-2.0, rtheta=5.0, rqv=0.25).items():
    getattr(rates, name)[...] = value
for name in dycore._TENDENCIES:
    getattr(state, name)[...] = 0
dycore._save_time_t(state)
dycore.prepare_fixed_tendencies(state, cfg, rates)
held = dycore.fixed_scalar_tendencies(state, cfg)
dycore.add_fixed_dry_tendencies(state, cfg)
print("PHYSICS", float(state.ru_t[5, 5, 5]), float(state.rth_t[5, 5, 5]), None if held is None else float(held["qv"][5, 5, 5]))
assert float(state.ru_t[5, 5, 5]) == 3.0 and float(state.rv_t[5, 5, 5]) == -2.0
assert float(state.rth_t[5, 5, 5]) == 5.0 and held is not None and float(held["qv"][5, 5, 5]) == 0.25
"""


@requires_gpu
def test_strict_run_without_mixing_keeps_physics_and_relaxation():
    env = {name: value for name, value in os.environ.items() if not name.startswith(("GPUWM_", "WOOF_", "ARWEN_"))}
    env = {**env, "GPUWM_WRF_EXACT": "1", "GPUWM_NUMERICS": "strict", "WOOF_FAST_DEFAULTS": "0", "ARWEN_PLUS": "0",
           "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run([sys.executable, "-c", PROBE], cwd=ROOT, env=env, capture_output=True, text=True, timeout=500)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-2500:]
