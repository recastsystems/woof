# SPDX-License-Identifier: Apache-2.0
"""The stabilisation policy decides which TEMPO column twin a gfs_v17 derivative builds (CPU, no card).

THE BREAKAGE THIS PREVENTS: up to gpuwm 3.0.13, WOOF_GFS_V17_ANALYTICAL_AD=1 made both TEMPO derivative entry points
(woof.ad.tempo_gfs.phase2.TempoPhase2, the coupled step's phase two, and woof.ad.tempo_gfs.slots.MpTempo, the step
twin's mp_tempo slot) build the unregularized binary32 analytical twin whatever the AdStabilizationPolicy said, so
WOOF_AD_STABILIZE=1's held precipitation was dropped for TEMPO alone and the reverse pass went through the tiny-rain
power-law poles the held form keeps out (a 60 km global reverse grew a rain adjoint by orders of magnitude in one call).
"""
from __future__ import annotations

import pytest

from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
from woof.ad.tempo_gfs import runtime as R

HELD = {"WOOF_AD_STABILIZE": "1"}                                         # held precipitation on (the default)
NOT_HELD = {"WOOF_AD_STABILIZE": "1", "WOOF_AD_STAB_TEMPO_HELD_PRECIP": "0"}


class _Runtime:
    """Stands in for the binary64 TempoRuntime (the twins read only its blob)."""
    tiled = False
    mixed = False


class _TiledRuntime(_Runtime):
    tiled = True


class _GeneratedTwin:
    def __init__(self, rt, nz, *, regularized=False, held_precip=False):
        self.kind = "generated"
        self.rt, self.nz = rt, nz
        self.regularized = bool(regularized or held_precip)


class _AnalyticalTwin:
    def __init__(self, rt, nz, **kw):
        self.kind = "analytical"
        self.rt, self.nz = rt, nz
        self.regularized = False


@pytest.fixture
def fake_twins(monkeypatch):
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast
    monkeypatch.setattr(R, "TempoGfsTwin", _GeneratedTwin)
    monkeypatch.setattr(tempo325_ad_fast, "Tempo325AnalyticalF32Twin", _AnalyticalTwin)
    monkeypatch.setattr(R, "ctx_for", lambda rt, cfg, dt, first_call=False: None)
    monkeypatch.setattr(R, "gfs_v17_config", lambda limiter=None: None)
    getattr(R, "_TWIN_CHOICE_SAID", set()).clear()


def _phase2_twin(policy, rt=None):
    from woof.ad.tempo_gfs.phase2 import TempoPhase2
    return TempoPhase2(55, 360.0, runtime=rt or _Runtime(), stabilize_policy=policy)


def _slot_twin(policy, rt=None):
    from woof.ad.tempo_gfs.slots import MpTempo
    return MpTempo(runtime=rt or _Runtime(), stabilize_policy=policy)._get_twin(55)


@pytest.mark.parametrize("entry", ["phase2", "slot"])
def test_held_precipitation_takes_the_regularized_twin_under_the_analytical_switch(monkeypatch, fake_twins, entry):
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    pol = AdStabilizationPolicy.from_env(HELD)
    assert pol.tempo_held_precip
    if entry == "phase2":
        p2 = _phase2_twin(pol)
        tw = p2.tw
        assert p2.tile == 512, "the generated twin keeps its own tile, not the analytical whole-mesh tile"
    else:
        tw = _slot_twin(pol)
    assert tw.kind == "generated" and tw.regularized, \
        f"{entry}: WOOF_AD_STABILIZE=1 holds precipitation, yet the twin built was {tw.kind} regularized={tw.regularized}"


@pytest.mark.parametrize("entry", ["phase2", "slot"])
def test_analytical_twin_when_the_policy_does_not_hold_precipitation(monkeypatch, fake_twins, entry):
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    for pol in (AdStabilizationPolicy.from_env({}), AdStabilizationPolicy.from_env(NOT_HELD)):
        assert not pol.tempo_held_precip
        tw = _phase2_twin(pol).tw if entry == "phase2" else _slot_twin(pol)
        assert tw.kind == "analytical"


@pytest.mark.parametrize("entry", ["phase2", "slot"])
def test_without_the_switch_the_policy_decides_as_before(monkeypatch, fake_twins, entry):
    monkeypatch.delenv("WOOF_GFS_V17_ANALYTICAL_AD", raising=False)
    for env, regularized in ((HELD, True), (NOT_HELD, False), ({}, False)):
        pol = AdStabilizationPolicy.from_env(env)
        tw = _phase2_twin(pol).tw if entry == "phase2" else _slot_twin(pol)
        assert tw.kind == "generated" and tw.regularized is regularized


def test_one_line_says_which_twin_and_why(monkeypatch, fake_twins):
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    said = []
    pol = AdStabilizationPolicy.from_env(HELD)
    for _ in range(3):
        R.build_twin(_Runtime(), 55, pol, log=said.append)
    assert len(said) == 1 and "regularized binary64 twin" in said[0] and "holds precipitation" in said[0]


def test_held_precipitation_on_a_binary32_runtime_is_refused_with_the_way_on(monkeypatch, fake_twins):
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    with pytest.raises(ValueError, match="WOOF_AD_STAB_TEMPO_HELD_PRECIP=0"):
        R.build_twin(_TiledRuntime(), 55, AdStabilizationPolicy.from_env(HELD))
