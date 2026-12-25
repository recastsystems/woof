"""An rrfs_v2_dev zoom globe is priced from rrfs_v2_dev's own measured runs: by the forecast door, by mesh-plan and by
the ensemble door alike, and never under a run (device_admission.ARWEN_RRFS_V2_DEV_RUN_PEAKS).

THE BREAKAGE IT PREVENTS (woof hex 0.7.7, the site's zoom order, 12 Dec 2026). With no rows of its own the suite was
priced three ways. The forecast door used the footprint row alone: it admitted the 400 km core (163,522 cells) on a
32 GB card at 13,984 MiB, and the run held 21,164 MiB. mesh-plan used the card's WOOF-ArWen runs of another suite: on a
32 GB card that was one arwen_mpas_column run of hex 0.4.4 (128,942 cells, 13,036 MiB), carried cell-linear through
zero cells, while the door asked 20,146 MiB for the same 650 km core (284,384 cells). The ensemble door priced
WOOF-ArWen members with no suite, so it packed 4 members of the 650 km core on a 96 GB card at 21,960 MiB each, where one
member alone held 35,933 MiB of such a card in production.
"""
from __future__ import annotations

import pytest

from woof.hex import card_fit, device_admission as A, forecast_door as fd, global_ensemble as ge
from woof.hex.mesh_point import admission_profile, resolve_card

MIB = A.MIB
SUITE = "rrfs_v2_dev"
ZOOM_650 = 284_384            # 96 -> 3 km, 650 km core at the site's point -35.58, -65.92
ZOOM_400 = 163_522            # 96 -> 3 km, 400 km core
ZOOM_200 = 81_215             # 120 -> 3 km, 200 km core
#: Whole-card peaks of one rrfs_v2_dev member alone on one card (fast numerics, gpuwm 3.0.14), each run's own reading.
MEASURED = (
    (ZOOM_200, 16_172.0, "l40s"),        # 0.7.7, 48 GB card, every 2 s
    (ZOOM_200, 10_237.0, "rtx-5070-ti"),  # 0.7.8 candidate, 16 GB card, every 0.5 s
    (ZOOM_400, 21_164.0, "rtx-5090"),     # 0.7.6, 32 GB card, the forecast stage every 1 s
    (284_354, 35_933.0, "rtx-pro-6000"),  # 0.7.6, 96 GB production card, the whole card every 10 s (4 runs)
)
CLASSES = ("rtx-5090", "l40s", "rtx-pro-6000")     # 32, 48 and 96 GB


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    # tests/conftest.py sets strict numerics; every run above was made with the default (fast) numerics
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")


def _plan(cells, card):
    return card_fit.predict(cells, card=resolve_card(card), levels=55, dt_seconds=18.0, hours=3.0, suite=SUITE)


def _door(cells, card, free_mib=None):
    spec = resolve_card(card)
    profile = admission_profile(spec["admission_card"], requested=card)
    model = A.model_for_run(profile, configuration="global", levels=55, route="arwen", suite=SUITE, cells=cells)
    free = int((spec["nameplate_mib"] if free_mib is None else free_mib) * MIB)
    return fd.admission_verdict(mesh="zoom", cells=cells, free_bytes=free, total_bytes=int(spec["nameplate_mib"] * MIB),
                                headroom_bytes=None, registry={}, model=model, suite=SUITE)


@pytest.mark.parametrize("card", CLASSES)
@pytest.mark.parametrize("cells, peak, measured_on", MEASURED)
def test_no_card_class_is_asked_under_a_measured_run(card, cells, peak, measured_on):
    plan = _plan(cells, card)
    door = _door(cells, card)
    assert plan["required_free_mib"] >= peak, (card, cells, measured_on)
    assert door.required_bytes / MIB >= peak, (card, cells, measured_on)


@pytest.mark.parametrize("card", CLASSES)
@pytest.mark.parametrize("cells", (ZOOM_200, ZOOM_400, ZOOM_650))
def test_the_plan_asks_what_the_door_asks_from_the_suites_own_runs(card, cells):
    plan = _plan(cells, card)
    door = _door(cells, card)
    assert plan["required_free_mib"] == pytest.approx(door.required_bytes / MIB, abs=0.5)
    floor = plan.get("whole_run_floor") or {}
    # never the 0.4.4 arwen_mpas_column row (or any other suite's) carried to this suite
    assert "global-vr-128942-55l-170sm-whole-3h" not in (floor.get("observations") or [])


def test_the_650km_core_is_refused_one_32gb_card_by_its_own_run():
    """A 96 GB card held 35,933 MiB of one member: more than a 32 GB card has free. 0.7.7 also planned two cards,
    but from another suite's row; the door admitted the member on any card with 20,146 MiB free."""
    plan = _plan(ZOOM_650, "rtx-5090")
    door = _door(ZOOM_650, "rtx-5090", free_mib=31_642.6)
    assert not plan["fits"] and not door.admitted
    assert door.required_bytes / MIB >= 35_933.0


def _value(cells):
    return {"commands": {"forecast": ["forecast", "--physics-suite", SUITE]}, "mesh": {"cells": cells},
            "vertical": {"n_vert_levels": 55}, "members": [{} for _ in range(8)]}


_PRO6000 = {"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "sms": 188, "threads": 1536,
            "total": int(97_887 * MIB), "free": int(96_691.6 * MIB)}


@pytest.mark.parametrize("suite, most", [(SUITE, 3), ("tempo_edmf", 3), ("gfs_v17", 2)])
def test_ensemble_members_are_priced_as_the_door_prices_one_alone(monkeypatch, suite, most):
    """The 60 km globe on a 96 GB card: 0.7.7 planned 4 members of each suite at the footprint row's 15,815 MiB; one
    gfs_v17 member alone held 37,713 MiB there (device_admission.ARWEN_GFS_V17_RUN_PEAKS)."""
    import argparse

    monkeypatch.setattr(ge, "_probe_cards", lambda devices: [dict(_PRO6000)])
    value = _value(163_842)
    value["commands"]["forecast"] = ["forecast", "--physics-suite", suite]
    assert ge.member_priced_suite(value["commands"]["forecast"], "arwen") == suite
    limit = ge.memory_group_limit(value, argparse.Namespace(devices=None), "global")
    solo = A.route_required_free_bytes(163_842, None, None, route="arwen", suite=suite) / MIB
    assert limit == most and limit * solo <= 96_691.6


def test_zoom_ensemble_members_pack_by_their_own_measured_price(monkeypatch):
    """A 650 km core held 35,933 MiB of a 96 GB card: two members fit it, never the four a card of that size may take."""
    import argparse

    from woof.hex import global_door

    monkeypatch.setattr(ge, "_probe_cards", lambda devices: [dict(_PRO6000)])
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [int(97_887 * MIB)])
    assert ge.group_limit(_value(284_354), argparse.Namespace(devices=None, members_per_card="auto"),
                          ge.ZOOM_MESH_KIND) == 2
