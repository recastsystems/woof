"""Every cloud scheme gives the ground and the air the water and the heat it takes, in a plain run.

THE BREAKAGE THIS PREVENTS: rain that came from nowhere or went nowhere, by options of the default build.  NTU lost 1.2 % of
the rain of real storm columns, RCON made 5 % on built ones, WSM6 and WDM6 deleted what lay in the two layers under the lid,
UDM took hail's shed water out of nothing, the bin scheme stopped, the CAM scheme gave values that are not numbers, and
melting under the cloud base left the air 2 to 3 K too warm in a minute.  WRF's own text has these errors, and strict
numerics keeps it.

``tests/cloud_budget_probe.py`` runs ``microphysics.apply`` on 200 real 3 km columns and 24 built ones, in a process of its
own because the numerics mode is fixed at the first compile.
"""
import functools
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [pytest.mark.gpu, requires_gpu]
SCHEMES = ("5", "6", "7", "8", "11", "14", "16", "18", "18,nssl_alphah=0.5", "26", "27", "28", "29", "30", "38", "55", "56", "95")


@functools.lru_cache(maxsize=None)
def _rows(spec, mode="fast", sets="storms,edge,warm,box", dts="20,60"):
    env = {k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, str(ROOT / "tests/cloud_budget_probe.py"), mode, spec, sets, dts],
                         env=env, cwd=ROOT, capture_output=True, text=True, timeout=900)
    rows = [json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("PROBE ")]
    assert out.returncode == 0 and rows, out.stderr[-2000:]
    return rows


@pytest.mark.parametrize("spec", SCHEMES)
def test_the_column_loses_what_the_ground_gets(spec):
    # The bin scheme stops where a drop needs 1e10 s for a layer (WRF's own stop); the box's layers are 1e8 m deep.
    for row in _rows(spec, sets="storms,edge,warm") if spec == "30" else _rows(spec):
        assert row["bad"] == 0, (row["set"], row["dt"])                      # every value is a number
        if row["set"] == "box":
            continue
        assert row["rain"] > 0.02
        assert row["abspercent"] < 0.1, (row["set"], row["dt"], row["abspercent"])


@pytest.mark.parametrize("spec", ("50", "51", "52", "53", "9"))
def test_the_ground_gets_all_of_it_with_the_models_own_air(spec):
    """P3 weighed the falling water with 287.15 for the gas constant and Milbrandt with 287.05, the model's layers with 287.0:
    0.05 and 0.02 % of the rain were lost in every column."""
    for row in _rows(spec, sets="storms,edge"):
        assert row["bad"] == 0 and row["rain"] > 0.02
        assert row["abspercent"] < 0.008, (row["set"], row["dt"], row["abspercent"])


@pytest.mark.parametrize("spec", ("50", "51", "52", "53"))
def test_a_step_that_takes_all_the_rain_leaves_none(spec):
    """P3 kept the rounding of the subtraction, 4e-12 kg/kg with a drop per kg in one cell of many, as rain."""
    row = _rows(spec, sets="usedup", dts="60")[0]
    assert row["rain_left"] == 0 and row["drops_left"] == 0.0


@pytest.mark.parametrize("spec", [s for s in SCHEMES if s not in ("11", "30")])      # 11 has no closed cell, 30's heat sits in its bins
def test_the_air_pays_for_what_melts_freezes_and_evaporates(spec):
    """The heat of each cell against its own changes of vapour and ice; the largest misfit in one 60 s call."""
    row = next(r for r in _rows(spec) if r["set"] == "box" and r["dt"] == 60.0)
    assert row["heat"]["cells"] > 1000 and row["heat"]["worstK"] < 0.3


@pytest.mark.parametrize("spec,water,heat", [("6", 10.0, 1.0), ("7", 0.0, 1.0), ("16", 10.0, 1.0), ("29", 10.0, 0.0), ("56", 3.0, 0.5)])
def test_wrf_text_does_not(spec, water, heat):
    rows = _rows(spec, "strict", "storms,edge,box", "60")
    assert max(r["abspercent"] for r in rows if r["set"] != "box") >= water
    assert next(r for r in rows if r["set"] == "box")["heat"]["worstK"] >= heat
