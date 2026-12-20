# SPDX-License-Identifier: Apache-2.0
"""The compiled reverse's experimental options together on --compiled-model regional-moist, on a card with a real
regional case (WOOF_HEX_REGIONAL_GRID, WOOF_HEX_REGIONAL_INIT, WOOF_HEX_REGIONAL_CASE; WOOF_HEX_REGIONAL_START
optional): --compiled-dycore-kernels hoisted gives the stock reverse's gradient to binary32 rounding on the regional
model's step engine and its hoisted reverses run there; and the door with every option on (hoisted, --compiled-tempo
zero-tape, --compiled-tempo-smooth, --inner-physics simplified) passes its finite-difference check over a short
window and says in its receipt what ran."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)

_GRID = os.environ.get("WOOF_HEX_REGIONAL_GRID")
_INIT = os.environ.get("WOOF_HEX_REGIONAL_INIT")
_CASE = os.environ.get("WOOF_HEX_REGIONAL_CASE")
_START = os.environ.get("WOOF_HEX_REGIONAL_START")
real = pytest.mark.skipif(not (_GRID and _INIT and _CASE),
                          reason="needs WOOF_HEX_REGIONAL_GRID, WOOF_HEX_REGIONAL_INIT and WOOF_HEX_REGIONAL_CASE")

#: hoisted against stock, relative L2 by block over 3 steps: both accumulate in binary32 with atomics, so they part at
#: rounding (the compiled route's binary32 dot bar). THE BREAKAGE IT CATCHES: a hoisted reverse reading a pruned or
#: stale input, or a dropped hoisted launch, parts the two far above rounding.
HOISTED_BAR = 1e-4


@real
def test_every_option_on_through_the_door_passes_and_says_what_ran(tmp_path):
    # runs first: the door is a second process on the same card (see test_ad_compiled_regional_gpu.py)
    cp.get_default_memory_pool().free_all_blocks()
    words = [sys.executable, "-m", "woof.hex", "adjoint-test", "--reverse", "compiled", "--compiled-model",
             "regional-moist", "--grid", _GRID, "--init", _INIT, "--case", _CASE, "--steps", "5",
             "--levels", "1-20", "--compiled-dycore-kernels", "hoisted", "--compiled-tempo", "zero-tape",
             "--compiled-tempo-smooth", "--inner-physics", "simplified", "--out", str(tmp_path / "o")]
    if _START:
        words += ["--compiled-start", _START]
    r = subprocess.run(words, capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rec = json.loads((tmp_path / "o" / "receipt.json").read_text())
    assert rec["verdict"] == "PASS" and rec["zero_in_max_abs"] == 0.0 and rec["n_nan"] == 0
    assert rec["dycore_kernels"] == "hoisted" and rec["model_metrics"]["hoisted_hits"] > 0
    assert rec["compiled_tempo_phase2"] == "SmoothedTempoPhase2" and rec["compiled_tempo"] == "zero-tape"
    assert rec["compiled_tempo_smooth_q"] == 5e-6 and "not TEMPO" in rec["compiled_tempo_gradient_of"]
    assert rec["inner_physics"]["name"] == "simplified"


#: hoisted against stock on the regional model, in a child process under the door's default (fast) numerics. The
#: battery runs under strict numerics; there the regional model's binary32-accumulated reverse is not the same from
#: one reverse to the next in a process (8 Dec 2026, 30,120-cell case, 3 steps, a random rho_theta seed: rho 1.06e-3,
#: rho_theta 6.5e-4 between two reverses of one trajectory with the stock kernels; 2e-6 under fast numerics), which
#: would hide or fake a hoisted difference. That is the model's (docs/differentiable/COMPILED-REVERSE.md), not this
#: option's: under strict numerics the hoisted reverse matched one of the two stock reverses to 2e-6.
_COMPARE = r"""
import json, sys
from pathlib import Path
import numpy as np, cupy as cp
from woof.hex.ad.compiled import regional_moist_door as rd
from woof.hex.ad.compiled.regional import PROG_KEYS, RegionalMoistCompiledModel
grid, init, case, start = (Path(a) for a in sys.argv[1:5])
dt = rd.default_dt(grid, case)
steps = 3
series = rd.boundary_series(case, rd._file_time(start), steps * dt)
grads, hits = {}, {}
for kernels in ("stock", "hoisted"):
    cp.get_default_memory_pool().free_all_blocks()
    model = RegionalMoistCompiledModel(grid, init, start, dt=dt, boundary_series=series,
                                       max_vram_bytes=int(cp.cuda.runtime.memGetInfo()[0] * 0.92),
                                       dycore_kernels=kernels)
    try:
        x0 = model.initial_state()
        traj = model.forward_trajectory(x0, steps)
        seed = {"rho_theta": cp.asarray(cp.random.default_rng(7).standard_normal(x0["rho_theta"].shape),
                                        dtype=cp.float32)}
        g = model.adjoint_trajectory(traj, {steps: seed})
        grads[kernels] = {k: cp.asnumpy(g[k]).astype(np.float64) for k in PROG_KEYS}
        hits[kernels] = model.metrics.get("hoisted_hits")
        missing = list(model.metrics["kernels_without_rule"])
        del x0, traj, seed, g
    finally:
        model.close()
rel = {k: float(np.linalg.norm(grads["hoisted"][k] - grads["stock"][k]) / max(np.linalg.norm(grads["stock"][k]), 1e-300))
       for k in PROG_KEYS}
finite = all(bool(np.isfinite(grads["hoisted"][k]).all()) for k in PROG_KEYS)
print(json.dumps({"rel": rel, "hits": hits, "finite": finite, "kernels_without_rule": missing}))
"""


@real
def test_hoisted_gives_the_stock_gradient_on_the_regional_step_engine():
    env = dict(os.environ, WOOF_HEX_NUMERICS="fast", GPUWM_NUMERICS="fast")
    r = subprocess.run([sys.executable, "-c", _COMPARE, _GRID, _INIT, _CASE, _START or _INIT], env=env,
                       capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["hits"]["stock"] is None and out["hits"]["hoisted"] > 0 and out["finite"]
    assert out["kernels_without_rule"] == []
    assert max(out["rel"].values()) <= HOISTED_BAR, out["rel"]
