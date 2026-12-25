"""mesh-plan prices gfs_v17 in the state the run will hold, as the forecast and global doors do, and names the host
memory measured runs held.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.11 + gpuwm 3.0.17, an RTX 5090 host, 18 Dec 2026): `mesh-plan --global-mesh
--spec custom.json --card 32gb --generate --run --source gfs --physics-suite gfs_v17` (a 60 km globe with a 30 km CONUS
box, 184,939 cells) refused with "whole global mesh requires 52,289.9 MiB per card on 1 card(s) ... It fits 3 cards":
the binary64 state's price, though the run takes the binary32 state, the gfs_v17 default since 0.7.6, and
GPUWM_FWD_SPEED=1 or WOOF_GFS_V17_FP32_POOL=1 did not move it. The door priced binary32 for the same physics (the
global door's 60 km run on that card class: "ADMISSION ... predicted=29,843.2 MiB margin=1,756.8 MiB", 31,600 MiB).
And the plan named no host memory: the same command with the door's default suite held 52,840 MiB of host memory.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof.hex import card_fit, device_admission as A, host_fit, mesh_plan_door, mesh_point, numerics
from woof.hex.cli import build_parser
from woof.hex.errors import MpasPortError
from woof.hex.mpasphys.rank_ledger import largest_rank
from woof.hex.turbo_controls import apply_gfs_v17_fast_default

MIB = A.MIB
CONUS30 = 184_939          # g60-conus30, geometry 2: the generator's dry run in the refused plan
X60 = 163_842              # x1.163842, the global door's 60 km mesh
STATE_WORDS = ("GPUWM_FWD_SPEED", "WOOF_GFS_V17_FP32_POOL", "WOOF_HEX_GFS_V17_FAST_DEFAULT", "GPUWM_WRF_EXACT",
               "WOOF_SATMEDMF_FAST_FLOAT", "WOOF_SATMEDMF_SCALAR_PROMOTE", "WOOF_SAS_FAST_FLOAT", "WOOF_BINARY32",
               "WOOF_FAST_DEFAULTS")


@pytest.fixture(autouse=True)
def _measured_rows_alone(monkeypatch):
    """The measured rows' own prices: gpuwm 3.0.18 reads the drag coordinate without the step-1 copy gpuwm 3.0.14 to
    3.0.17 make, which test_gfs_v17_step_one_copy_price.py prices."""
    monkeypatch.setattr("woof.hex.gfs_v17_drag_coordinate.installed_gpuwm", lambda: "3.0.18")


@pytest.fixture
def fast(monkeypatch):
    """A plain run's process: fast numerics (the door default), none of gfs_v17's state words set."""
    for name in STATE_WORDS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    return monkeypatch


def _card(key="rtx-5090"):
    card = mesh_point.resolve_card(key)
    return card, mesh_point.admission_profile(card["admission_card"])


def _door_key(environ):
    """What the global and forecast doors price gfs_v17 under: the default applied to their own process first."""
    env = dict(environ)
    apply_gfs_v17_fast_default("gfs_v17", env)
    return A.admission_suite("gfs_v17", env)


def _plan(cells, cards=1, card="rtx-5090", **kwargs):
    return card_fit.predict(cells, card=_card(card)[0], levels=55, dt_seconds=180, hours=24, cards=cards,
                            suite="gfs_v17", **kwargs)


def test_a_plain_gfs_v17_plan_asks_what_the_door_asks_for_the_binary32_default(fast):
    import os

    before = dict(os.environ)
    profile = _card()[1]
    assert _door_key(os.environ) == "gfs_v17:binary32"
    for cells in (CONUS30, X60, 164_118):
        fit = _plan(cells)
        door = A.arwen_suite_floor_bytes(cells, 55, "gfs_v17:binary32", card=profile, numerics="fast") / MIB
        assert fit["required_free_mib"] == pytest.approx(door, abs=0.01), (cells, fit["required_free_mib"], door)
        assert fit["physics_state"]["priced_as"] == "gfs_v17:binary32"
        assert "binary32" in fit["physics_state"]["state"] and "default" in fit["physics_state"]["why"]
    # The refused plan: 34,020.7 MiB (37,403.0 in 0.7.12's first fold, before the price above the 60 km shape lost
    # its step), not the binary64 state's 52,289.9; two 32 GB cards, not three.
    fit = _plan(CONUS30)
    fit.update(card_fit.by_card_count(CONUS30, card=_card()[0], levels=55, dt_seconds=180, hours=24,
                                      suite="gfs_v17"))
    # With the compact physics scratch (0.7.15) that shape asks 2,723 MiB less and one idle 32 GB card holds it.
    assert fit["required_free_mib"] == pytest.approx(34_020.7 - 2_723.0, abs=0.1)
    assert fit["fits"] and fit["fewest_cards_that_fit"] == 1
    # 60 km on one 32 GB card: the door's own ask in its run of 17 Dec 2026 (29,843.2 + 1,756.8 MiB) less the same.
    sixty = _plan(X60)
    assert sixty["required_free_mib"] == pytest.approx(29_843.2 + 1_756.8 - 2_723.0, abs=0.1) and sixty["fits"]
    assert dict(os.environ) == before, "the plan never sets the door's words in its own process"


def test_a_several_card_plan_prices_each_rank_in_the_same_state(fast):
    profile = _card()[1]
    for cards in (2, 4):
        fit = _plan(CONUS30, cards=cards)
        local = largest_rank(CONUS30, cards)["local_cells"]
        door = A.arwen_shared_card_floor_bytes([local], 55, "gfs_v17:binary32", card=profile, numerics="fast") / MIB
        plain = A.arwen_shared_card_floor_bytes([local], 55, "gfs_v17", card=profile, numerics="fast") / MIB
        assert door - 1e-3 <= fit["required_free_mib"] < plain, (cards, fit["required_free_mib"], door, plain)


@pytest.mark.parametrize("word, value, why", [
    ("WOOF_HEX_GFS_V17_FAST_DEFAULT", "0", "WOOF_HEX_GFS_V17_FAST_DEFAULT=0"),
    ("GPUWM_FWD_SPEED", "0", "GPUWM_FWD_SPEED=0"),
    ("WOOF_GFS_V17_FP32_POOL", "0", "WOOF_GFS_V17_FP32_POOL=0"),
    ("GPUWM_WRF_EXACT", "1", "GPUWM_WRF_EXACT=1"),
])
def test_a_run_that_holds_the_binary64_state_is_priced_in_it(fast, word, value, why):
    import os

    fast.setenv(word, value)
    profile = _card()[1]
    mode = "strict" if word == "GPUWM_WRF_EXACT" else "fast"
    if word != "GPUWM_WRF_EXACT":
        assert _door_key(os.environ) == "gfs_v17"
    fit = _plan(CONUS30)
    door = A.arwen_suite_floor_bytes(CONUS30, 55, "gfs_v17", card=profile, numerics=mode) / MIB
    assert fit["required_free_mib"] == pytest.approx(door, abs=0.01)
    assert fit["physics_state"]["priced_as"] == "gfs_v17" and "binary64" in fit["physics_state"]["state"]
    assert why in fit["physics_state"]["why"]


def test_strict_numerics_named_for_the_plan_or_its_forecast_prices_binary64_with_the_strict_radiation(fast):
    profile = _card()[1]
    strict = A.arwen_suite_floor_bytes(CONUS30, 55, "gfs_v17", card=profile, numerics="strict") / MIB
    assert strict > A.arwen_suite_floor_bytes(CONUS30, 55, "gfs_v17", card=profile, numerics="fast") / MIB
    fit = _plan(CONUS30, numerics="strict")
    assert fit["required_free_mib"] == pytest.approx(strict, abs=0.01)
    assert fit["physics_state"]["why"] == "strict numerics"
    assert card_fit.forecast_numerics(["--hours=3", "--numerics=strict"]) == "strict"
    assert card_fit.forecast_numerics(["--numerics", "fast"]) == "fast"
    assert card_fit.forecast_numerics(["--physics-suite=gfs_v17"]) is None


@pytest.mark.parametrize("word", ["GPUWM_FWD_SPEED", "WOOF_GFS_V17_FP32_POOL"])
def test_the_speed_words_keep_the_binary32_price_and_say_so(fast, word):
    fast.setenv(word, "1")
    fit = _plan(CONUS30)
    assert fit["required_free_mib"] == pytest.approx(34_020.7 - 2_723.0, abs=0.1)
    assert fit["physics_state"]["why"].startswith(f"{word}=1")


def test_a_suite_with_no_state_switch_has_no_state_line(fast):
    fit = card_fit.predict(CONUS30, card=_card()[0], levels=55, dt_seconds=180, hours=24, suite="arwen_mpas_column")
    assert "physics_state" not in fit
    assert A.planned_admission_suite("arwen_mpas_column") == "arwen_mpas_column"
    assert A.planned_state_words("convection_permitting") is None


def test_the_host_memory_rows_are_the_pools_own_figures():
    for row in host_fit.HOST_RUN_PEAKS:
        assert f"host_mib={row.host_mib:.0f}" in row.receipt and f"vram_mib={row.card_mib:.0f}" in row.receipt
        assert row.command in host_fit.COVERS


def test_the_plan_names_the_measured_host_memory_and_what_it_covers():
    whole = host_fit.plan_host_memory(CONUS30, route="mpas", suite="convection_permitting",
                                      profile="hrrr-like-aerosol")
    assert whole["figure_mib"] == 52_840.0 and whole["measured"] and whole["covers"].startswith("the whole command")
    # The whole gfs_v17 command at 164,098 cells held 26,331 MiB; the forecast stage alone held up to 28,364 MiB at
    # 163,842 in another run: a whole command holds its forecast stage, so the figure is the larger.
    forecast = host_fit.plan_host_memory(X60, route="arwen", suite="gfs_v17:binary32")
    assert forecast["figure_mib"] == 28_364.0 and forecast["measured"]
    assert forecast["covers"].startswith("the whole command")
    assert "held 26,331 MiB (woof hex mesh-plan --global-mesh --generate --run)" in forecast["basis"]
    assert "raised to 28,364 MiB" in forecast["basis"]
    stage_only = host_fit.plan_host_memory(X60, route="arwen", suite="gfs_v17:binary32",
                                           command=host_fit.GLOBAL_FORECAST_STAGE)
    assert stage_only["covers"].startswith("the forecast stage alone") and stage_only["figure_mib"] == 28_364.0
    larger = host_fit.plan_host_memory(CONUS30, route="arwen", suite="gfs_v17:binary32")
    assert larger["figure_mib"] == pytest.approx(28_364.0 * CONUS30 / X60, abs=0.1) and not larger["measured"]
    assert larger["basis"].startswith("derived")
    none = host_fit.plan_host_memory(X60, route="arwen", suite="gfs_v17")
    assert "held 52,840 MiB" in none["basis"]   # the plan command's largest run, named, never the figure
    for suite, cards in (("gfs_v17", 1), ("gfs_v17:binary32", 2)):
        none = host_fit.plan_host_memory(X60, route="arwen", suite=suite, cards=cards)
        assert none["figure_mib"] is None and none["basis"].startswith(f"no run of {suite} on {cards} card")


def test_every_plan_carries_its_host_memory(fast):
    plain = card_fit.predict(CONUS30, card=_card()[0], levels=55, dt_seconds=180, hours=24, route="mpas",
                             suite="convection_permitting", profile="hrrr-like-aerosol")
    assert plain["host_memory"]["figure_mib"] == 52_840.0
    assert _plan(X60)["host_memory"]["figure_mib"] == 28_364.0
    split = card_fit.predict(CONUS30, card=_card()[0], levels=55, dt_seconds=180, hours=24, cards=2, route="mpas",
                             suite="convection_permitting")
    assert split["host_memory"]["figure_mib"] is None


def test_the_door_prints_the_state_and_the_host_memory(fast, tmp_path, capsys):
    from woof.hex.swath import sizing

    fast.setattr("woof.hex.engines.resolve", lambda *a: Path("/engine"))
    fast.setattr(sizing, "dry_run", lambda *a, **k: {"predicted_cells": CONUS30})
    fast.setattr(card_fit, "run_stage", lambda *a, **k: pytest.fail("must not start"))
    out = tmp_path / "plan.json"

    def request(*extra):
        return build_parser().parse_args(["mesh-plan", "--global-mesh", "--point", "38,-96", "--background-km", "60",
                                          "--fine-dx-m", "30000", "--radius-km", "2000", "--card", "32gb",
                                          "--physics-suite", "gfs_v17", "--out-dir", str(tmp_path / "run"),
                                          "--out", str(out), *extra])

    assert mesh_plan_door.run_global_mesh(request()) == 0
    printed = capsys.readouterr().out
    plan = json.loads(out.read_text())["prediction_before_generation"]
    assert plan["physics_state"]["priced_as"] == "gfs_v17:binary32"
    assert plan["required_free_mib"] == pytest.approx(34_020.7 - 2_723.0, abs=0.1)
    assert plan["fewest_cards_that_fit"] == 1
    # The plan a forecaster reads gives the computer's memory in GB; the state it is priced in is in the receipt.
    assert "computer    about 31 GB of the computer's own memory" in printed and "binary32" not in printed
    assert json.loads(out.read_text())["prediction_before_generation"]["host_memory"]["figure_mib"] == pytest.approx(
        32_016, abs=1)
    with pytest.raises(MpasPortError, match=r"needs \d\d,\d{3} MiB free on the card.* It fits \d cards"):
        mesh_plan_door.run_global_mesh(request("--generate", "--forecast-arg=--numerics=strict"))
    assert mesh_plan_door.run_global_mesh(request("--forecast-arg=--numerics=strict")) == 0
    strict = json.loads(out.read_text())["prediction_before_generation"]
    assert strict["physics_state"]["priced_as"] == "gfs_v17" and strict["physics_state"]["why"] == "strict numerics"
    assert strict["host_memory"]["figure_mib"] is None and "computer " not in capsys.readouterr().out
