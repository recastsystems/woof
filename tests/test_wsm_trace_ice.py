"""A trace of ice leaves the snow beside it alone (WSM5, WSM6, WSM7, WDM5, WDM6, WDM7, UDM).

THE BREAKAGE THIS PREVENTS.  The size of 1e-36 kg/kg of cloud ice rounds to zero, and with it the rate at which it
sublimates.  These schemes take a rate that is not below zero for growth: in dry air the trace then "grew" by the whole
saturation deficit, and snow in the same cell did not sublimate that step: up to 5e-5 kg/kg of snow kept and 0.14 K of
cooling left out.  In UDM any ice up to 1e-9 kg/kg did it.  Strict numerics keeps WRF's words, which do the same.
The kernels are compiled for the host from the text a plain run compiles; no GPU is needed.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_CHECK = _ROOT / "tools/thompson_real_column_parity/trace_check.py"
SCHEMES = {"wsm5": 4, "wsm6": 6, "wsm7": 24, "wdm5": 14, "wdm6": 16, "wdm7": 26, "udm": 27, "sbu_ylin": 13}
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host C++ compiler")


def _apart(scheme, species, **env):
    env = {**os.environ, "PYTHONPATH": str(_ROOT), "CUDA_VISIBLE_DEVICES": "", **env}
    done = subprocess.run([sys.executable, str(_CHECK), str(SCHEMES[scheme]), species], env=env, cwd=_ROOT,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


def _nothing_moved(apart):
    assert apart["t"] < 1e-4 and max(apart["qv"], apart["qs"]) < 1e-8, apart


@pytest.mark.parametrize("scheme", list(SCHEMES)[:7])
def test_a_trace_of_ice_does_not_keep_snow_from_sublimating(scheme):
    _nothing_moved(_apart(scheme, "qi"))


def test_the_fused_wsm6_has_it_too():
    _nothing_moved(_apart("wsm6", "qi", TRACE_FUSED="1"))


@pytest.mark.parametrize("scheme", ["wsm6", "udm"])
def test_strict_numerics_keeps_wrfs_words(scheme):
    """Also shows that these columns reach the branch."""
    apart = _apart(scheme, "qi", TRACE_NUMERICS="strict")
    assert apart["kept"] > 1e-5 and apart["cells"] > 1000, apart


def test_ice_of_any_real_amount_is_untouched_by_the_correction():
    assert _apart("wsm6", "ordinary ice") == _apart("wsm6", "ordinary ice", TRACE_WITHOUT="WSM_TRACE_ICE_SUBLIMES")


@pytest.mark.parametrize("scheme", ["wdm5", "wdm6", "wdm7", "udm"])
def test_a_trace_of_rain_without_drops_grows_no_ice(scheme):
    """THE BREAKAGE: rain with a mass and no drops has a rate of minus zero, which WDM5 and WDM7 took for growth.  In dry
    air it then "gave" half the deficit, ice grew on that vapour (up to 1.3e-4 kg/kg a step) and the air warmed by up to
    0.38 K, for any rain from 3e-45 to 1e-20 kg/kg."""
    _nothing_moved(_apart(scheme, "qr"))


@pytest.mark.parametrize("scheme", ["wdm5", "wdm7"])
def test_strict_numerics_keeps_wrfs_words_for_rain_without_drops(scheme):
    assert _apart(scheme, "qr", TRACE_NUMERICS="strict")["t"] > 0.1


def test_snow_melting_below_a_cloud_cools_as_without_the_cloud():
    """THE BREAKAGE: UDM multiplies the heat of melting and freezing by the cloud fraction, also where it is zero and
    nothing was divided by it.  Below any cloud melting snow then took no heat from the air: 0.24 K in one 18 s step."""
    _nothing_moved(_apart("udm", "melt"))
    assert _apart("udm", "melt", TRACE_NUMERICS="strict")["t"] > 0.1


def test_a_trace_of_snow_does_not_take_the_whole_excess_of_vapour():
    """THE BREAKAGE: SBU-YLin gives snow no size up to 1e-8 kg/kg, takes its rate of zero for sublimation, and the bound of
    sublimation in air above ice saturation is the whole excess: any trace of snow grew by up to 1.6e-4 kg/kg in a step."""
    _nothing_moved(_apart("sbu_ylin", "qs"))
    assert _apart("sbu_ylin", "qs", TRACE_NUMERICS="strict")["qs"] > 1e-5
