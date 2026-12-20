"""gfs_v17 and tempo_edmf minutes come from those suites' own whole runs; runtime rows never enter a memory curve."""
from __future__ import annotations

import json

import pytest

from woof.hex import card_fit, mesh_point
from woof.hex.global_door import load_table

CARD_NAME = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
CARD = "96gib-188sm"


def _estimate(observations, suite, cells, dt, cards, levels=55, hours=24):
    rows = card_fit.runtime_rows(observations, load_table(), card=CARD, card_name=CARD_NAME)
    return card_fit.runtime_estimate(rows, cells=cells, levels=levels, dt_seconds=dt, hours=hours, route="arwen",
                                     suite=suite, profile=None, card=CARD, cards=cards)


def _runtime(suite):
    return [row for row in card_fit.shipped_observations() if row.get("suite") == suite and row["status"] == "runtime"]


@pytest.mark.parametrize("cells, dt, cards, levels, rate", [
    (163842, 360, 1, 55, 3.28), (163842, 360, 8, 55, 1.682), (163842, 360, 8, 127, 3.436),
    (655362, 180, 8, 55, 4.636), (655362, 180, 8, 127, 9.282),
    (1024002, 144, 8, 55, 7.120), (1024002, 144, 8, 127, 15.898)])
def test_gfs_v17_minutes_are_its_own_default_runs(cells, dt, cards, levels, rate):
    shipped = card_fit.shipped_observations()
    quote = _estimate(shipped, "gfs_v17", cells, dt, cards, levels)
    assert quote["reference"]["suite"] == "gfs_v17", quote["basis"]
    assert quote["cell_step_factor"] == pytest.approx(1.0)
    assert quote["stepping_seconds"] == pytest.approx(24 * rate, abs=1e-3)
    assert "(gfs_v17)" in quote["basis"] and "other suites" not in quote["basis"]
    assert quote["reference"]["startup_note"] in quote["basis"]
    # The failing-first half: without the rows the same plan borrows another ArWen suite's rate.
    without = [row for row in shipped if row["status"] != "runtime"]
    before = _estimate(without, "gfs_v17", cells, dt, cards, levels)
    assert before["reference"]["suite"] == "arwen_mpas_column" and "no run of gfs_v17 here" in before["basis"]


def test_the_60_km_default_row_is_not_the_binary64_rate():
    """The default has been the binary32 fast path since 0.7.6: 3.28 s a forecast hour, where 0.7.5's binary64 ran 7.3."""
    quote = _estimate(card_fit.shipped_observations(), "gfs_v17", 163842, 360, 1, hours=6)
    assert quote["seconds"] == pytest.approx(73.0, abs=0.01)
    assert "a first run adds about 6 minutes of kernel compile" in quote["basis"]


def test_a_card_or_count_gfs_v17_was_not_timed_on_says_so():
    shipped = card_fit.shipped_observations()
    two = _estimate(shipped, "gfs_v17", 655362, 180, 2)
    assert "no run of gfs_v17 here: the arwen route's other suites" in two["basis"]
    four = _estimate(shipped, "gfs_v17", 655362, 180, 4)
    assert four["seconds"] is None and "no measured rate for this route/card" in four["basis"]


def test_tempo_edmf_minutes_name_a_tempo_edmf_run():
    shipped = card_fit.shipped_observations()
    assert [row["id"] for row in _runtime("tempo_edmf")] == ["tempo-edmf-163842-55l-188sm-1card-default-3h"]
    quote = _estimate(shipped, "tempo_edmf", 163842, 150, 1, hours=3)
    assert quote["reference"]["suite"] == "tempo_edmf", quote["basis"]
    assert quote["seconds"] == pytest.approx(92.0, abs=0.01)
    without = [row for row in shipped if row["status"] != "runtime"]
    assert _estimate(without, "tempo_edmf", 163842, 150, 1)["reference"]["suite"] != "tempo_edmf"


@pytest.mark.parametrize("suite", ["arwen_mpas_column", "morrison", "rrfs_v2_dev", "hrrrv5"])
@pytest.mark.parametrize("cards", [1, 2, 8])
@pytest.mark.parametrize("cells, dt", [(40962, 720), (163842, 360), (216187, 90), (655362, 180)])
def test_a_suite_without_timed_runs_is_never_quoted_at_these_rates(suite, cards, cells, dt):
    """gfs_v17's binary32 rate is a sixth of the rate the other WOOF-ArWen suites are quoted at: their quotes do not move."""
    shipped = card_fit.shipped_observations()
    without = [row for row in shipped if row["status"] != "runtime"]
    assert _estimate(shipped, suite, cells, dt, cards) == _estimate(without, suite, cells, dt, cards)


@pytest.mark.parametrize("suite", ["arwen_mpas_column", "gfs_v17", "tempo_edmf"])
@pytest.mark.parametrize("cards", [1, 2, 8])
def test_runtime_rows_never_enter_a_memory_curve(suite, cards):
    shipped = card_fit.shipped_observations()
    without = [row for row in shipped if row["status"] != "runtime"]
    assert len(without) < len(shipped)
    card = mesh_point.resolve_card("rtx-pro-6000")
    for cells in (52618, 163842, 655362):
        common = dict(card=card, levels=55, dt_seconds=360, hours=1, cards=cards, suite=suite)
        with_rows = card_fit.predict(cells, observations=shipped, **common)
        alone = card_fit.predict(cells, observations=without, **common)
        assert with_rows["predicted_peak_mib"] == alone["predicted_peak_mib"], (suite, cells, cards)
        assert with_rows["required_free_mib"] == alone["required_free_mib"], (suite, cells, cards)


def test_every_runtime_row_states_its_card_mesh_length_and_version():
    rows = _runtime("gfs_v17") + _runtime("tempo_edmf")
    assert len(rows) >= 8
    for row in rows:
        assert {"card", "cells", "levels", "cards", "hours", "dt_seconds", "engine_version"} <= set(row), row["id"]
        assert row["engine_version"].startswith("gpuwm-hex 0.7."), row["id"]
        assert row["runtime"]["hours"] == row["hours"] and row["runtime"]["whole_run_seconds"] > 0, row["id"]
        for word in ("/home/", "/work/", "node-", "branch"):
            assert word not in json.dumps(row), (row["id"], word)
