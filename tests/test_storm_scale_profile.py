"""``WOOF_STORM_SCALE_FAST=1`` composes the long step and multi-rate physics, not sparse radiation.

THE BREAKAGE (3.0.19): the profile turned on sparse radiation, which bought no wall time on either case it was
timed on (a 3 km 200 x 160 x 49 case over 6 h, and a steep 3 km 300 x 240 x 49 case over 12 h, where it recomputed
55 to 96 percent of columns per call) and changed the forecast; the guide told users it saved the most time.
"""
from __future__ import annotations

import os

import pytest

import woof.wrf_exact as exact
from woof import numerics
from woof.core import storm_scale_fast as ssf


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", None)
    for key in list(os.environ):
        if key.startswith(("WOOF_STORM_SCALE_FAST", "WOOF_IEVA_LONG_STEP", "GPUWM_MULTIRATE",
                           "WOOF_SPARSE_RADIATION", "GPUWM_WRF_EXACT", "GPUWM_NUMERICS")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(exact, "ENABLED", False)
    return monkeypatch


def test_the_profile_leaves_sparse_radiation_off(clean):
    clean.setenv("WOOF_STORM_SCALE_FAST", "1")
    assert dict(ssf.any_requested()) == {"WOOF_IEVA_LONG_STEP": "WOOF_STORM_SCALE_FAST",
                                          "WOOF_MULTIRATE_PHYSICS": "WOOF_STORM_SCALE_FAST"}
    assert ssf.requested_by("WOOF_SPARSE_RADIATION") is None


def test_sparse_radiation_is_still_its_own_switch(clean):
    clean.setenv("WOOF_STORM_SCALE_FAST", "1")
    clean.setenv("WOOF_SPARSE_RADIATION", "1")
    assert ssf.requested_by("WOOF_SPARSE_RADIATION") == "WOOF_SPARSE_RADIATION"
    clean.delenv("WOOF_STORM_SCALE_FAST")
    assert dict(ssf.any_requested()) == {"WOOF_SPARSE_RADIATION": "WOOF_SPARSE_RADIATION"}


def test_the_guide_gives_the_measured_times_and_no_unported_scheme():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "docs" / "storm-scale-fast.md").read_text(encoding="utf-8")
    assert "ra_lw_physics = 14" not in text          # refused by ArWen: WRF RRTMG-K is not ported
    assert "saves the most wall time" not in text
    assert "55 to 96 percent" in text and "1.5 times" in text
