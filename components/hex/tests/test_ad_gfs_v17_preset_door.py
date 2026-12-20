# SPDX-License-Identifier: Apache-2.0
"""--ad-preset on the gfs_v17 derivative doors (experimental, off by default): the four doors take the word, it writes
the engine's stabilisation preset into the environment the restarted window reads, a setting that would run another
model under its name is refused before any card, and without it nothing is written."""
from __future__ import annotations

import argparse

import pytest

from woof.hex import ad_doors
from woof.hex.ad import gfs_v17_door as g

S = pytest.importorskip("woof.ad.gfs_v17.stabilize")
HAS_6H = "6h" in getattr(S, "STAB_PRESETS", {})
needs_6h = pytest.mark.skipif(not HAS_6H, reason="the installed woof has no 6h stabilisation preset")


def test_an_engine_without_the_preset_refuses_the_word_by_name_before_any_card(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: on gpuwm 3.0.14 to 3.0.18 the preset does not exist; the twins would build the plain
    policy under a receipt naming 6h. The word is refused by name and nothing is written."""
    if HAS_6H:
        monkeypatch.setattr(S, "STAB_PRESETS", {"default": S.STAB_PRESETS["default"]})
    env = {}
    with pytest.raises(g.GfsV17DoorError, match="has no stabilisation preset 6h.*Nothing ran on a card"):
        g.apply_ad_preset(argparse.Namespace(ad_preset="6h"), "adjoint-test", env)
    assert env == {}


def _parser():
    p = argparse.ArgumentParser(prog="woof hex")
    ad_doors.add_ad_parsers(p.add_subparsers(dest="command"))
    return p


@pytest.mark.parametrize("door", g.DOORS)
def test_every_gfs_v17_door_takes_the_preset_word(door):
    p = _parser()
    base = [door, "--out", "out"]
    assert p.parse_args(base).ad_preset is None
    assert p.parse_args(base + ["--ad-preset", "6h"]).ad_preset == "6h"
    with pytest.raises(SystemExit):
        p.parse_args(base + ["--ad-preset", "12h"])


@needs_6h
def test_preset_writes_the_engine_setting_the_twins_read():
    env = {}
    assert g.apply_ad_preset(argparse.Namespace(ad_preset="6h"), "adjoint-test", env) == "6h"
    assert env == {"WOOF_AD_STAB_PRESET": "6h"}
    pol = S.AdStabilizationPolicy.from_env(env)
    assert pol.preset == "6h" and pol.enabled
    assert pol.noahmp_held_phase_change and pol.drag_held_orographic
    # the restarted process sees the same word and the same setting: nothing conflicts
    env[g.REEXEC_ENV] = "1"
    assert g.apply_ad_preset(argparse.Namespace(ad_preset="6h"), "adjoint-test", env) == "6h"


def test_no_preset_writes_nothing():
    env = {"WOOF_AD_STABILIZE": "1"}
    assert g.apply_ad_preset(argparse.Namespace(ad_preset=None), "adjoint-test", env) is None
    assert g.apply_ad_preset(argparse.Namespace(), "tangent", env) is None
    assert env == {"WOOF_AD_STABILIZE": "1"}


@needs_6h
@pytest.mark.parametrize("env,word", [({"WOOF_AD_STAB_PRESET": "default"}, "WOOF_AD_STAB_PRESET=default"),
                                      ({"WOOF_AD_STABILIZE": "0"}, "WOOF_AD_STABILIZE")])
def test_a_setting_that_would_run_another_model_is_refused_before_any_card(env, word):
    before = dict(env)
    with pytest.raises(g.GfsV17DoorError, match=f"{word}.*Nothing ran on a card"):
        g.apply_ad_preset(argparse.Namespace(ad_preset="6h"), "sensitivity", env)
    assert env == before


def test_preset_off_the_gfs_v17_route_is_refused():
    args = argparse.Namespace(suite="hrrrv5", ad_backend="plan", reverse=None, ad_preset="6h")
    with pytest.raises(ad_doors.AdDoorError, match="--ad-preset is a word of the gfs_v17 window"):
        ad_doors.gfs_v17_window(args, "adjoint-test")
