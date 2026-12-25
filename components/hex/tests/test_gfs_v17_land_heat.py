# SPDX-License-Identifier: Apache-2.0
"""gfs_v17 land in full sun: what woof hex holds of the engine's land heat corrections (gpuwm 3.0.16).

THE BREAKAGE THIS PREVENTS: gpuwm 3.0.16 turns the corrections on in every fast-numerics run and off under strict
numerics or WOOF_GFS_V17_LAND_HEAT=0. A hex run receipt that did not record the switch could not say which land code
its numbers came from, and a hex strict run must reach the engine as strict, or its proof would run corrected land.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from woof.hex import engine_pin, turbo_controls

ROOT = Path(__file__).resolve().parents[1]


def test_a_run_receipt_records_the_land_switch():
    assert turbo_controls.speed_switches_in_force({"WOOF_GFS_V17_LAND_HEAT": "0"}) == {"WOOF_GFS_V17_LAND_HEAT": "0"}
    assert "WOOF_GFS_V17_LAND_HEAT" not in turbo_controls.speed_switches_in_force({})


def test_a_run_receipt_records_the_radiation_and_cloud_switches():
    """The breakage: a receipt that left one out could not say why its sky was darker than the default's."""
    off = {"WOOF_GFS_V17_RAD_LID_LAYERS": "0", "WOOF_GFS_V17_SEA_DROPLETS": "0", "WOOF_GFS_RRTMGP_W30": "0"}
    assert turbo_controls.speed_switches_in_force(off) == off


def test_the_guide_names_the_switch_and_the_engine_that_carries_it():
    guide = " ".join((ROOT / "docs" / "gfs-v17.md").read_text(encoding="utf-8").split())
    assert "WOOF_GFS_V17_LAND_HEAT=0" in guide
    assert f"gpuwm {engine_pin.feature_needs('gfs-v17-land-heat')}" in guide


def _engine_land():
    try:
        from woof.core import noahmp_gfs
    except Exception as error:  # noqa: BLE001 - an engine whose land module does not import on this host
        pytest.skip(f"woof.core.noahmp_gfs does not import here: {error}")
    if not hasattr(noahmp_gfs, "land_heat"):
        pytest.skip("the installed woof has no land heat corrections (before woof 3.0.16)")
    return noahmp_gfs


@pytest.mark.parametrize("value, on", [("fast", True), ("strict", False)])
def test_hex_numerics_reach_the_engine_land(monkeypatch, value, on):
    noahmp_gfs = _engine_land()
    from woof.hex import numerics

    for name in ("WOOF_HEX_NUMERICS", "GPUWM_NUMERICS", "GPUWM_WRF_EXACT", "WOOF_GFS_V17_LAND_HEAT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(numerics, "_bound", False)
    numerics.set_mode(value)
    assert noahmp_gfs.land_heat() is on
    assert (noahmp_gfs.suite_options()["HEAT"] == 1) is on


def test_the_switch_at_zero_runs_the_land_as_written(monkeypatch):
    noahmp_gfs = _engine_land()
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setenv("WOOF_GFS_V17_LAND_HEAT", "0")
    assert noahmp_gfs.land_heat() is False and noahmp_gfs.suite_options()["HEAT"] == 0
