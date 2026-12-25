"""The first forecast of a process is every later one, word for word.

THE BREAKAGE THIS PREVENTS (22 Dec 2026): something a forecast sets up on its way (a launch route, a table) and an earlier
part of the next one reads.  Thompson's start sizes came from the ordinary unit in the first forecast of a process and
from the binary32 unit after it, so the first member of an ensemble run in one process parted from the same member run second.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]
ROOT = Path(__file__).resolve().parents[1]

TWICE = """
import dataclasses, sys
import cupy as cp, numpy as np
from woof.core import dycore, streaming
from woof.ingest.lateral_bc import bind_lateral_boundary_clock
from tilestream.ranks_gate import _clock, config, fixture
mp, seen = int(sys.argv[1]), []
cfg = dataclasses.replace(config(nx=48, ny=40, nz=12, rung="mynn"), mp_physics=mp, bl_mynn_version="gsd_41",
                          bl_mynn_mixscalars=0, ra_physics=0, ra_lw_physics=4, ra_sw_physics=4)
for _ in range(2):
    state, _bundle = fixture(cfg); clock = _clock(cfg); bind_lateral_boundary_clock(state, clock)
    for _step in range(2):
        clock.step_ticks = int(round(cfg.dt * clock.tick_den)); clock.dt_fp32 = np.float32(cfg.dt)
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step(); dycore.step(state, cfg); clock.advance()
    seen.append({k: cp.asnumpy(v) for k, v in streaming.streamed_store_inventory()(state).items()})
print("DIFFER", sorted(k for k in seen[0] if seen[0][k].tobytes() != seen[1][k].tobytes()), len(seen[0]))
"""


@pytest.mark.parametrize("mp", (8, 28, 6, 18, 10))
def test_the_first_forecast_of_a_process_is_the_second(mp, tmp_path):
    env = dict(os.environ, GPUWM_NUMERICS="fast", ARWEN_PLUS="1", PYTHONPATH=str(ROOT), CUPY_CACHE_DIR=os.environ.get(
        "CUPY_CACHE_DIR", os.path.expanduser("~/.cupy/kernel_cache")))
    run = subprocess.run([sys.executable, "-c", TWICE, str(mp)], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert run.returncode == 0, run.stderr[-3000:]
    line = [x for x in run.stdout.splitlines() if x.startswith("DIFFER")][-1]
    assert line.startswith("DIFFER [] "), line[:600]
