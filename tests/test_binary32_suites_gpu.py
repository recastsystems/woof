"""The plain suites give the same weather with their kernels in binary32 (woof.fp32) as in the words they are written in.

THE BREAKAGE THIS PREVENTS (3.0.20 before its cut): binary32 kernels grew ice on open water, drew other random clouds and
lost a scheme's convection, and each kernel compiled, ran and passed its own test.  Here two processes step the same
columns through whole suites, one with each width, and every field a map shows is held to a stated physical size.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
ROOT = Path(__file__).resolve().parents[1]
STEPS = 20

RUC = dict(sf_surface_physics=3, num_soil_layers=9)
NOAH = dict(sf_surface_physics=2, num_soil_layers=4)
MYNN = dict(sf_sfclay_physics=5, bl_pbl_physics=5)
YSU = dict(sf_sfclay_physics=91, bl_pbl_physics=1)
RTE = dict(ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rte-rrtmgp")
LEGACY = dict(ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rrtmg_legacy")
SUITES = {
    "mp28-mynn-ruc-legacy": dict(mp_physics=28, **MYNN, **RUC, **LEGACY),
    "mp8-mynn-ruc-rte": dict(mp_physics=8, **MYNN, **RUC, **RTE),
    "mp8-ysu-noah-rte": dict(mp_physics=8, **YSU, **NOAH, **RTE),
    "mp10-ysu-noah-rte": dict(mp_physics=10, **YSU, **NOAH, **RTE),
    "mp6-ysu-noah-legacy": dict(mp_physics=6, **YSU, **NOAH, **LEGACY),
    "mp18-ysu-noah-rte": dict(mp_physics=18, **YSU, **NOAH, **RTE),
}
#: The largest difference allowed on average over the columns (root mean square), by the carrier's name.
LIMITS = {"thp": 0.02, "qv": 2e-5, "u": 0.05, "v": 0.05, "qc": 5e-6, "qr": 5e-6, "qi": 2e-6, "qs": 5e-6, "qg": 5e-6}


def _step_the_suites(out: str) -> None:
    import cupy as cp
    from woof.core import regional_speed
    from woof.core.streaming import prime_lazy_carriers
    from tilestream import harness, physics_inventory
    from tilestream.test_gate import hold_the_run_doors_workspace
    regional_speed.arwen_door_scope()
    for name, options in SUITES.items():
        cfg = harness.make_config(40, 36, 40, moist=True, ztop=20000.0, km_opt=4, **options)
        state, _ = physics_inventory.default_builder(cfg, 7)
        hold_the_run_doors_workspace(state, cfg)
        prime_lazy_carriers(state, cfg)
        harness.run_steps(state, cfg, STEPS)
        np.savez(os.path.join(out, name + ".npz"),
                 **{k: cp.asnumpy(v) for k, v in physics_inventory.carrier_inventory(state).items()
                    if v.dtype.kind == "f"})
        del state
        cp.get_default_memory_pool().free_all_blocks()
    from woof import fp32
    Path(out, "record.json").write_text(json.dumps(fp32.record()), encoding="utf-8")


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    folders = {}
    for width, word in (("written", "0"), ("binary32", "1")):
        folder = folders[width] = tmp_path_factory.mktemp(width)
        env = {k: v for k, v in os.environ.items() if not k.startswith("WOOF_FAST")}
        env.update(GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1", WOOF_BINARY32=word, WOOF_KERNEL_IMAGES_FETCH="0",
                   PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests"), env.get("PYTHONPATH", "")]))
        done = subprocess.run([sys.executable, __file__, str(folder)], env=env, cwd=ROOT, capture_output=True, text=True,
                              timeout=1500)
        assert done.returncode == 0, done.stderr[-3000:]
    assert json.loads((folders["binary32"] / "record.json").read_text(encoding="utf-8"))["units_rewritten"] > 20
    return folders


@pytest.mark.parametrize("suite", sorted(SUITES))
def test_a_plain_suite_gives_the_same_weather_in_both_widths(both, suite):
    with np.load(both["written"] / f"{suite}.npz") as a, np.load(both["binary32"] / f"{suite}.npz") as b:
        far = {}
        for name, limit in LIMITS.items():
            if name in a.files:
                assert np.isfinite(b[name]).all(), name
                rms = float(np.sqrt(np.mean((b[name].astype("f8") - a[name]) ** 2)))
                if rms > limit:
                    far[name] = (rms, limit)
        assert not far, far


if __name__ == "__main__":
    _step_the_suites(sys.argv[1])
