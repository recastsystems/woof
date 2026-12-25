"""What falls out of the cloud is what the column loses (fast numerics).

THE BREAKAGE THIS PREVENTS.  Several cloud schemes, as WRF writes them, do not
close the water budget of the model that calls them: the rain at the ground and
the water the column gave up differ by 1 to 20 % of the rain, by an amount no
output shows.  Strict numerics keeps WRF's statement word for word; the fast
default carries the correction, one macro or branch per scheme.

``tests/micro_budget_probe.py`` runs the production entry
``microphysics.apply`` on four storm columns with nothing moving, so the column
change of total water plus the rain at the ground must be zero.  Each case runs
in its own process, because the numerics mode is fixed at the first compile and
the test battery's own process is strict.
"""

import functools
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from conftest import requires_gpu

_ROOT = Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=None)
def _probe(mp, dt, steps, mode="fast", *options):
    env = dict(os.environ, GPUWM_NUMERICS=mode, WOOF_FAST_DEFAULTS="1")
    env.pop("GPUWM_WRF_EXACT", None)
    env["PYTHONPATH"] = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, str(_ROOT / "tests/micro_budget_probe.py"), str(mp), str(dt), str(steps), *options],
                         env=env, cwd=_ROOT, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("PROBE ")]
    assert lines, out.stderr[-2000:]
    return json.loads(lines[-1][6:])


def _assert_closed(mp, dt, steps, part=2.0e-3):
    row = _probe(mp, dt, steps)
    for rain, gap in zip(row["rain"], row["gap"]):
        assert rain > 0.5
        assert abs(gap) < part * rain, (mp, dt, rain, gap)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [10, 40])
@pytest.mark.parametrize("dt, steps", [(15.0, 80), (60.0, 20)])
def test_morrison_falls_with_the_dry_air_density(mp, dt, steps):
    """WRF's RHO = PRES/(R*T3D) leaves 0.9 to 1.2 % of this rain unaccounted for."""
    _assert_closed(mp, dt, steps)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("dt, steps", [(15.0, 80), (60.0, 20)])
def test_milbrandt_yau_falls_through_the_models_layers(dt, steps):
    """WRF's thicknesses leave 5.1 % of this rain unaccounted for."""
    _assert_closed(9, dt, steps)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [16, 26])
def test_wdm_nuclei_do_not_multiply_with_the_steps(mp):
    """The air starts with 1e8 nuclei per kg and nothing brings more.  WRF's floor on the unactivated ones alone
    makes 3.4e9 of them here in 80 calls."""
    assert _probe(mp, 15.0, 80)["nuclei"] <= 1.01e8


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [14, 16, 26])
def test_a_warm_cloud_rains_with_the_wdm_schemes(mp):
    """WRF makes a new raindrop 81.7 micrometres wide and hands every drop of 82 or less back to the cloud in the same
    step: 20 minutes of 1 to 3 g/kg of warm cloud gave no rain at all."""
    rain = _probe(mp, 15.0, 80, "fast", "_warm=1")["rain"]
    assert rain[3] > 0.5 and rain[3] > rain[2] > rain[1]


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [14, 16, 26])
def test_heavy_rain_that_loses_its_last_drop_stays_rain(mp):
    """3.6 g/kg of rain on 3.25e4 drops per kg in air at 56 %: one 60 s step uses the drops up.  Read as the smallest
    size there is, the rain was handed whole to the cloud and evaporated there: 0.87 g/kg of cloud, 3.2 K of cooling."""
    row = _probe(mp, 60.0, 1, "fast", "_lifted=1")
    assert max(row["cloud"]) < 1.0e-5 and row["rain_left"][3] > 1.5e-3, row


@pytest.mark.gpu
@requires_gpu
def test_udm_falls_with_the_density_it_is_given():
    """WRF takes the vapour off a dry density once more: 3.7 % more rain than the column gave up."""
    _assert_closed(27, 15.0, 80)


@pytest.mark.gpu
@requires_gpu
def test_kessler_fallout_uses_the_layer_depth_and_reports_the_whole_call():
    """WRF's level spacing leaves 2.5 % of this rain unaccounted for, and its RAINNCV, which wets the land
    surface, held one split step's rain: 6.6 of 19.6 mm."""
    _assert_closed(1, 15.0, 80, part=1.0e-4)
    row = _probe(1, 15.0, 80)
    assert row["per_call"] == pytest.approx(row["rain"], rel=1.0e-5)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [14, 26])
def test_wdm_rain_keeps_its_water_at_long_steps(mp):
    """WRF sizes the rain's sub-steps from its speed before the fall; at 60 s rain then leaves a thin layer more than
    once a sub-step and the clip at zero makes water: 0.4 to 0.6 % of this rain with WDM5, 0.17 % with WDM7."""
    _assert_closed(mp, 60.0, 20, part=1.0e-4)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [50, 55])
def test_p3_and_ishmael_fall_with_the_dry_air_density(mp):
    """The same density as Morrison's: WRF's leaves 1.6 % of this rain unaccounted for."""
    _assert_closed(mp, 15.0, 80)


@pytest.mark.gpu
@requires_gpu
def test_p3s_radar_operator_takes_the_density_of_the_step():
    """With the moist density in the operator alone the two differ by 0.1 dB at 15 g/kg of vapour."""
    cells, median, _ = _probe(52, 15.0, 4)["echo_gap"]
    assert cells > 50 and median < 0.01


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [14, 16, 26, 27])
def test_the_echo_of_rain_is_that_of_the_schemes_own_drops(mp):
    """These schemes count drops per cubic metre, with a slope of (4 pi rho_w N / (rho q))^(1/3).  WRF's radar
    routines multiply the count by the air density again, and take another drop spectrum with WDM5 (3.6 dB too much
    echo) and UDM (1.9 dB too little)."""
    cells, low, _, high = _probe(mp, 15.0, 24)["echo_off"]
    assert cells > 20
    assert -0.05 < low and high < 0.05


@pytest.mark.gpu
@requires_gpu
def test_udm_makes_the_same_rain_in_the_default_form_as_in_binary64():
    """The rate at which UDM's cloud drops become rain squares n / (nu!/lambda^(nu+1)), 1e23 and more: beyond
    binary32 once squared.  The 32-bit form kept 0.11 mm of the first column's 0.41."""
    # Strict numerics also keeps WRF's density with the vapour taken off twice, which holds 3 to 5 % of this rain.
    default, words = _probe(27, 15.0, 24), _probe(27, 15.0, 24, "strict")
    assert default["rain"] == pytest.approx(words["rain"], rel=0.06)
