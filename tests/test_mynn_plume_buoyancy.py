"""The cloud of a MYNN plume is as buoyant as its potential temperature makes it (woof.correct_mode MY10).

THE BREAKAGE THIS PREVENTS (3.0.20): MYNN of WRF 4.6.1, of NOAA's 3.9 fork (the HRRR suite's) and of WRF 4.7.1 weighed the cloud a
plume carries with thl + Lv/cp qc, one exner short of its potential temperature, so a plume with 1.3 g/kg at 850 hPa was 0.16 K too
heavy and one with 2.4 g/kg at 700 hPa 0.64 K.  WRF 4.8.0 has the exner (NCAR/MYNN-EDMF 97a1392)."""
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_thompson_real_column_host_parity import _run_tool

ROOT = Path(__file__).resolve().parents[1]
GENERATIONS = ("wrf_461", "gsd_41", "wrf_471")


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return _run_tool(tmp_path_factory.mktemp("plume_buoyancy"), "../mynn_wrf471_port/plume_buoyancy_check.py")


@pytest.mark.parametrize("generation", GENERATIONS)
def test_a_plume_is_as_buoyant_as_its_cloud_makes_it(result, generation):
    for level, was_short in (("900 hPa", 0.05), ("850 hPa", 0.14), ("700 hPa", 0.6)):
        plain, wrf = result[generation]["plain"][level], result[generation]["wrf"][level]
        assert plain["thv"] == pytest.approx(plain["right"], abs=1.5e-3), (level, plain)
        assert wrf["thv"] < wrf["right"] - was_short, (level, wrf)                 # the fault, with WRF's words back in the text
        assert plain["cloud"] == wrf["cloud"], "only the buoyancy moves, not the cloud"
        if generation == "wrf_471":
            assert plain["down"] == pytest.approx(plain["right down"], abs=1.5e-3) and wrf["down"] < wrf["right down"] - was_short


CODE = r'''
import json, types
from woof.core import kernels as K, mynn_plume_heat as H
from woof import correct_mode as M
old, new = H.REPAIRS["mynn_pbl"][0]
units = ("mynn_pbl", "mynn_pbl_v61", "mynn_dmp_sibling")
found = {n: [K.module_source(n).count(old), K.module_source(n).count(new)] for n in units}
rows = {v: M.text_corrections(dict(bl_pbl_physics=5, bl_mynn_version=v)) for v in ("wrf_461", "gsd_41", "wrf_471", "wrf_480")}
rows["unnamed"], rows["ysu"] = M.text_corrections(dict(bl_pbl_physics=5)), M.text_corrections(dict(bl_pbl_physics=1))
print(json.dumps([found, rows]))
'''


@pytest.mark.parametrize("env,repaired", [(dict(GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1"), True),
                                          (dict(GPUWM_NUMERICS="fast"), True),
                                          (dict(GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1", WOOF_MYNN_W30="1"), None),
                                          (dict(GPUWM_WRF_EXACT="1", WOOF_FAST_DEFAULTS="1"), False)])
def test_every_mynn_unit_of_a_plain_run_has_it_and_a_strict_one_keeps_wrfs_words(env, repaired):
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_NUMERICS", "GPUWM_WRF_EXACT", "WOOF_FAST", "WOOF_MYNN",
                                                                     "GPUWM_REGIONAL", "ARWEN_"))}
    done = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, env={**keep, **env}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    found, rows = json.loads(done.stdout.splitlines()[-1])
    if repaired is None:                                   # the experimental form has a condensation of its own
        assert set(map(tuple, found.values())) == {(0, 0)}, found
        assert rows == {"wrf_461": [], "gsd_41": [], "wrf_471": ["MY10"], "wrf_480": ["MY7"], "unnamed": [], "ysu": []}, rows
        return
    assert set(map(tuple, found.values())) == {(0, 1) if repaired else (1, 0)}, found
    ours = ["MY10"] * repaired
    assert rows == {"wrf_461": ours, "gsd_41": ours, "wrf_471": ours, "wrf_480": ["MY7"] * repaired, "unnamed": ours, "ysu": []}, rows


def test_a_text_whose_words_moved_is_refused(monkeypatch):
    from woof import numerics
    from woof.core import mynn471_gpu, mynn_plume_heat
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    text = mynn471_gpu.source(49)
    once = mynn_plume_heat.repaired("mynn471", text)
    assert sum(a != b for a, b in zip(text.splitlines(), once.splitlines())) == 2
    with pytest.raises(RuntimeError, match="MY10.*0 of"):
        mynn_plume_heat.repaired("mynn471", once)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert mynn_plume_heat.repaired("mynn471", text) == text
    assert "text=repaired('mynn471',text)" in inspect.getsource(mynn471_gpu.image)
