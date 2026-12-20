"""New Goddard radiation (ra_lw/ra_sw_physics = 5) graded on the card against WRF 4.6.1.

tools/goddard_wrf461_oracle/run_driver_gpu.py runs the port's four device
kernels (column preparation, cloud optics, both bands, driver publication)
over the 64-column, 32-layer WRF 4.6.1 driver fixture and compares 5,056
output words in 17 fields: zero ULP under GPUWM_WRF_EXACT=1, the README's
flux and heating limits in default arithmetic.  On the strict leg the two
planted one-bit band mutations must be caught.

Breakage this prevents: the port joined on no battery leg.  The CPU files
(test_goddard_column_check.py, test_goddard_driver.py) check the checker and
the registry/driver wiring without a device, so a Goddard kernel change that
moved its words against compiled WRF would have passed every leg.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tools" / "goddard_wrf461_oracle" / "run_driver_gpu.py"


def _run(tmp_path, mutate_band=None):
    import cupy as cp

    assert cp.cuda.runtime.getDeviceCount() > 0
    # The runner is a second CUDA process on the same card.  Inside a GPU
    # shard this process's CuPy pools still hold every earlier test's blocks,
    # and on a 16 GB card (test host D's RTX 5070 Ti, 2.9.0 round 2) the runner's
    # band kernel then could not reserve its local memory at launch
    # (CUDA_ERROR_OUT_OF_MEMORY).  Hand the cached blocks back first.
    cp.cuda.Device().synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    receipt = tmp_path / f"driver-{mutate_band or 'clean'}.json"
    command = [sys.executable, str(RUNNER), "--receipt", str(receipt)]
    if mutate_band:
        command += ["--mutate-band", str(mutate_band)]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), environment.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    process = subprocess.run(command, cwd=ROOT, env=environment,
                             capture_output=True, text=True, timeout=1200)
    assert receipt.is_file(), process.stdout[-2000:] + process.stderr[-4000:]
    return process.returncode, json.loads(receipt.read_text())


def test_the_driver_matches_wrf461_in_this_process_arithmetic(tmp_path):
    from woof.wrf_exact import ENABLED

    code, receipt = _run(tmp_path)
    failed = {name: row for name, row in receipt["fields"].items() if not row["pass"]}
    assert code == 0 and receipt["full_driver_pass"] and not failed, failed
    assert receipt["strict"] == ENABLED and receipt["columns"] == 64
    assert sum(row["words"] for row in receipt["fields"].values()) == 5056
    if ENABLED:
        assert all(row["different_words"] == 0 for row in receipt["fields"].values())


@pytest.mark.parametrize("band", [1, 2], ids=["sw", "lw"])
def test_a_one_bit_band_mutation_is_caught(tmp_path, band):
    from woof.wrf_exact import ENABLED

    if not ENABLED:
        pytest.skip("a one-bit flip sits inside the default arithmetic limits; "
                    "the strict leg (zero ULP) is the one that must catch it")
    code, receipt = _run(tmp_path, band)
    assert code == 0, "the runner did not detect its planted mutation"
    assert receipt["mutation_band"] == band and not receipt["full_driver_pass"]


def test_a_low_model_top_still_gets_the_sun():
    """A top layer nearest 400 hPa put the high cloud border at 1 and the ground in the
    dark at midday: SWDOWN was 0 under every model top at about 380 hPa or lower down."""
    from datetime import datetime
    from types import SimpleNamespace
    import cupy as cp
    import numpy as np
    from woof.core.radiation_composition import ColumnTableRadiation

    cp.cuda.Device().synchronize()
    cp.get_default_memory_pool().free_all_blocks()      # room for the band kernel's local memory

    def sunlight(top, nz=30):
        pi = np.linspace(1e5, top, nz + 1)
        p = 0.5 * (pi[1:] + pi[:-1])
        exner = (p / 1e5) ** 0.2857
        t = np.maximum(300.0 * exner, 210.0)
        rho = p / (287.0 * t)
        dz = -np.diff(pi) / (rho * 9.81)

        def grid(a):
            return cp.asarray(np.broadcast_to(np.asarray(a, np.float32)[:, None, None], (len(a), 2, 2)).copy())

        def flat(value):
            return cp.full((2, 2), value, cp.float32)

        half = np.full(nz, 0.5, np.float32)
        atmosphere = dict(pressure=grid(p), temperature=grid(t), p_interface=grid(pi), exner=grid(exner), rho=grid(rho),
                          dz=grid(dz), z_interface=grid(np.concatenate([[0.0], np.cumsum(dz)])))
        state = SimpleNamespace(qv=grid(0.012 * (p / 1e5) ** 3), fnm=half, fnp=half, elapsed_seconds=0.0)
        cfg = SimpleNamespace(mp_physics=1, icloud=1, cu_physics=0, radt=10.0, radt_minutes=10.0, bl_pbl_physics=0,
                              icloud_bl=0, use_mp_re=0, shcu_physics=0, dt=15.0)
        scheme = ColumnTableRadiation(datetime(2026, 6, 21, 18), flat(37.0), flat(-90.0))
        result = scheme(atmosphere=atmosphere, state=state, cfg=cfg,
                        fields=dict(tsk=flat(302.0), emiss=flat(0.98), albedo=flat(0.2)))
        return float(result.swdown[0, 0])

    reference = sunlight(30000.0)
    assert reference > 800.0
    for top in (80000.0, 70000.0, 50000.0, 40000.0):
        assert abs(sunlight(top) / reference - 1.0) < 0.05, top
