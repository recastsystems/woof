"""CAM's longwave in a plain run against the strict one (3.1).

THE BREAKAGE THIS PREVENTS.  WRF ends the axes of the water-vapour table one part in 10 million before the last entry; in
REAL32 those ends are the entry itself, the weight of the last cell became zero, and air near the ground at more than
1013 hPa took the absorption of the entry before, 0.46 atmospheres: up to 0.3 W/m2 at the ground on real columns, 0.5 on
built ones.  WRF's own literals do that on every axis but the pressure's (humidity from 120 % up), and a strict run keeps it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
#: axis: (its name in the state, cells), module_ra_cam_support.F radaeini
AXES = {"p": ("lp", 9), "tp": ("tp", 9), "te": ("te", 20), "rh": ("rh", 6), "u": ("lu", 24), "uc": ("lu", 24)}


def _ends():
    """axis: (first entry, WRF's end of it, spacing), the words the state of a run holds."""
    held = json.loads((ROOT / "woof/data/cam3/state-defaults.json").read_text(encoding="utf-8"))["fields"]
    word = {f["name"]: struct.unpack("<d", bytes.fromhex(f["hex"]))[0] for f in held if f["name"].endswith("_h2o") and len(f["hex"]) == 16}
    return {axis: (word.get(f"min_{name}_h2o", 0.0), word[f"max_{name}_h2o"], word[f"d{name}_h2o"]) for axis, (name, _) in AXES.items()}


def _weights(strict, monkeypatch):
    """Per axis, the statement that weighs the table's cell, from the text the card compiles."""
    from woof import numerics
    from woof.core.kernels import module_source_int_defines
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    text = module_source_int_defines(
        "cam3_emissivity", (("CAM_LEVELS", 36), ("CAM_LONGWAVE_MODE", 1), ("CAM_SHORTWAVE_MODE", 1)))
    return {axis: set(re.findall(rf"\bw{axis} = (dvar - [^;]+);", text)) for axis in AXES}


@pytest.mark.parametrize("strict", [False, True])
def test_a_value_past_the_end_takes_the_last_entry(monkeypatch, strict):
    kind, ends = np.float64 if strict else np.float32, _ends()
    for axis, forms in _weights(strict, monkeypatch).items():
        (first, end, step), cells = ends[axis], AXES[axis][1]
        dvar = (kind(end) - kind(first)) / kind(step)
        index = min(max(int(dvar) + 1, 1), cells)
        assert len(forms) == 1
        form = forms.pop().replace("cam_floor__(&dvar)", "floor(dvar)")
        weight = eval(form, {"floor": np.floor, "dvar": dvar, f"i{axis}": index})
        assert index == cells, (axis, index)
        if strict and axis != "p":
            assert weight < 1e-6, (axis, form, weight)                 # WRF's own end: the entry before the last
        else:
            assert abs(weight - 1.0) < 1e-6, (axis, form, weight)


CHILD = r"""
import datetime, json, os, sys
from types import SimpleNamespace as NS
import numpy as np, cupy as cp
from woof.config import RunConfig
import woof.core.cam3 as cam
from woof.core.cam3_memory import CAM_FIELDS_2D, CAM_FIELDS_3D
z = np.load("tests/data/cloud_budget_columns.npz"); g = lambda k: z[k].astype(float)
p, t, qv, zf = g("p"), g("t"), np.maximum(g("qv"), 1e-8), g("zf") - g("zf")[0]; nz, n = p.shape
dz, lp = np.diff(zf, axis=0), np.log(p); face = np.empty((nz + 1, n)); face[1:-1] = np.exp(.5 * (lp[1:] + lp[:-1]))
face[0], face[-1] = p[0] * np.exp(9.81 * .5 * dz[0] / (287 * t[0])), np.exp(1.5 * lp[-1] - .5 * lp[-2])
f = lambda a: cp.asarray(np.ascontiguousarray(np.asarray(a, np.float32)).reshape(-1, 1, n)); two = lambda v: cp.full((1, n), np.float32(v))
cfg = RunConfig(nx=n, ny=1, nz=nz, dx=3000., dy=3000., ztop=float(zf[-1].mean()), dt=18., run_seconds=3600., moist=True, mp_physics=8, ra_lw_physics=3, ra_sw_physics=3)
air = dict(temperature=f(t), pressure=f(p), p_interface=f(face), exner=f((p / 1e5) ** (287. / 1004.5)), rho=f(p / (287 * t * (1 + .608 * qv))), dz=f(dz), z_interface=f(zf), qv=f(qv))
state = NS(elapsed_seconds=0., p_top=float(face[-1].mean()), znu=cp.asarray(((p - face[-1]) / (face[0] - face[-1])).mean(1).astype(np.float32)), p=air["pressure"], f_ice_phy=None, **{k: f(g(k)) for k in ("qc", "qr", "qi", "qs", "qg")})
fields = dict(tsk=f(t[0] + 1).reshape(1, n), emiss=two(.98), albedo=two(.18), xland=two(1.), xice=two(0.), snow=two(0.), **{k: two(0) for k in CAM_FIELDS_2D}, **{k: cp.zeros((nz, 1, n), cp.float32) for k in CAM_FIELDS_3D})
cam._absorption_clock = lambda state, cfg: 0.
out = cam.Cam3Radiation(datetime.datetime(2024, 5, 21, 19), np.full((1, n), 41., np.float32), np.full((1, n), -93., np.float32))(atmosphere=air, fields=fields, state=state, cfg=cfg)
np.savez(sys.argv[1], glw=cp.asnumpy(out.glw), olr=cp.asnumpy(out.olr), clear=cp.asnumpy(out.boundary_fluxes["lwdnbc"]), heating=cp.asnumpy(out.rthratenlw) * 86400)
"""


@requires_gpu
@pytest.mark.gpu
def test_a_plain_run_has_the_strict_runs_longwave(tmp_path):
    """200 real 3 km columns.  Before: 0.28 W/m2 at the ground and 0.29 to space in single columns, 0.57 K/day at the ground."""
    root = Path(os.environ.get("WOOF_CAM_TABLE_ROOT", Path.home() / ".woof/tables/cam3"))
    if not (root / "CAM_ABS_DATA").is_file():
        pytest.skip("the CAM tables are not on this machine")
    seen = {}
    for mode in ("fast", "strict"):
        env = {k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
        env.update(GPUWM_NUMERICS=mode, PYTHONPATH=os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]))
        done = subprocess.run([sys.executable, "-c", CHILD, str(tmp_path / f"{mode}.npz")], env=env, cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert done.returncode == 0, done.stderr[-2000:]
        seen[mode] = np.load(tmp_path / f"{mode}.npz")
    apart = {k: float(np.abs(seen["fast"][k].astype(float) - seen["strict"][k]).max()) for k in ("glw", "clear", "olr", "heating")}
    print(json.dumps(apart))
    assert seen["strict"]["glw"].min() > 100
    assert apart["glw"] < 0.02 and apart["clear"] < 0.005 and apart["olr"] < 0.15 and apart["heating"] < 0.2
