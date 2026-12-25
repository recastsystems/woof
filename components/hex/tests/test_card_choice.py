"""How many cards a run takes when nobody names them (woof.hex.card_choice)."""
import pytest

from woof.hex import card_choice as cc
from woof.hex.device_admission import select_card_count

GIB = 1024**3


def test_the_measured_splits_say_where_a_card_stops_paying():
    """A card with 80,000 columns or more does most of what it does alone; one with 20,000 about a quarter."""
    rows = {(row.mesh, row.cards): cc.split_efficiency(row) for row in cc.SPLIT_SPEED_ROWS if row.mesh != "30 km globe"}
    assert rows["60 km globe", 8] == pytest.approx(0.242, abs=0.001)
    assert rows["3 km region", 2] == pytest.approx(0.962, abs=0.001)
    assert rows["3 km region", 8] == pytest.approx(0.70, abs=0.005)


@pytest.mark.parametrize("cells,visible,expected", [
    (40_962, 8, 1),                       # 120 km
    (163_842, 8, 2), (163_842, 1, 1),     # 60 km: it took all eight for 1.9 times the speed of one
    (655_362, 8, 8), (655_362, 5, 5), (655_362, 3, 3),    # 30 km
    (558_999, 8, 8), (120_315, 8, 1),     # a 3 km region of 1,100 km radius; one of 480 km
])
def test_a_run_takes_the_cards_that_pay(cells, visible, expected):
    assert cc.useful_cards(cells, visible) == expected
    assert select_card_count(cells, 96 * GIB, visible)["selected_cards"] == expected


def test_a_taller_column_is_more_work():
    assert cc.useful_cards(163_842, 8, levels=127) == 5


def test_memory_takes_more_cards_than_speed_would():
    choice = cc.choose(163_842, 8, fits={4, 8}.__contains__)
    assert (choice["selected_cards"], choice["reason"]) == (4, "memory")
    assert "the fewest that hold it" in cc.words(choice, cells=163_842)
    none = cc.choose(163_842, 2, fits=lambda count: False)
    assert (none["selected_cards"], none["reason"]) == (2, "no count holds it")


def test_a_host_without_one_process_per_card_stays_on_one_card():
    """Windows and WSL2 run several cards as threads of one process, slower than one card."""
    several = (False, "WSL2 has no pinned registration of shared host memory for CUDA")
    choice = cc.choose(163_842, 2, fits=lambda count: True, several=several)
    assert choice["selected_cards"] == 1
    assert "slower than one card; fast runs on several cards need Linux" in cc.words(choice, cells=163_842)
    forced = cc.choose(655_362, 2, fits={2}.__contains__, several=several)
    assert forced["selected_cards"] == 2 and "need Linux" in cc.words(forced, cells=655_362)


def test_a_card_somebody_else_uses_is_left_alone():
    memory = {0: (20 * GIB, 32 * GIB), 1: (31 * GIB, 32 * GIB), 2: (31 * GIB, 32 * GIB)}
    assert cc.free_cards(memory) == [1, 2]
    assert cc.free_cards({0: (2 * GIB, 32 * GIB), 1: (9 * GIB, 32 * GIB)}) == [1]


@pytest.mark.parametrize("argv, word", [
    (["--host-memory=on"], "--host-memory"), (["--dt", "18", "--host-memory", "on"], "--host-memory"),
    (["--host-memory=off"], None), (["--host-memory", "off", "--waves", "off"], None), (["--stochastic=on"], "--stochastic")])
def test_a_run_that_keeps_its_rest_in_the_machine_stays_on_one_card(argv, word):
    """473: --forecast-arg=--host-memory=on on a region over its card was refused before the mesh."""
    assert cc.one_card_word(argv) == word


def test_a_region_over_an_idle_card_that_could_never_hold_it_is_left_to_the_forecast_door(monkeypatch):
    """556: --host-memory auto runs it with its rest in the machine's memory, so it is not refused before the mesh."""
    from woof.hex import host_memory, regional_door
    monkeypatch.setattr(host_memory, "offered", lambda: True)
    monkeypatch.setattr(host_memory, "host_free_bytes", lambda meminfo="": 64 << 30)
    choice = {"fits": False, "required_mib": 30_000, "free_mib": [23_500], "total_mib": [24_000], "selected_cards": 1,
              "cells": 200_000, "levels": 59, "suite": "hrrrv5"}
    assert regional_door.early_card_refusal(choice) is None
    assert regional_door.early_card_refusal(choice, switch="on") is None
    monkeypatch.setattr(cc, "cards_that_would_do", lambda *a, **k: None)
    off = regional_door.early_card_refusal(choice, switch="off")
    busy = regional_door.early_card_refusal({**choice, "free_mib": [16_000]})
    assert off and busy and "--forecast-arg=--host-memory=on" in busy and "Nothing was built" in busy


def test_a_region_takes_the_idle_cards_and_names_them():
    memory = {card: (95 * GIB, 96 * GIB) for card in range(8)}
    choice = cc.door_cards(558_999, 59, "hrrrv5", regional=True, memory=memory, several=(True, ""))
    assert choice["devices"] == "0,1,2,3,4,5,6,7" and choice["fits"]
    small = cc.door_cards(59_419, 59, "hrrrv5", regional=True, memory=memory, several=(True, ""))
    assert small["selected_cards"] == 1 and small["devices"] is None


def test_a_four_card_15_km_globe_beside_working_cards_is_warned_about():
    """Three such runs restarted the whole machine, and nothing a user reads said so."""
    def card(index, percent=0, used=500):
        return {"index": str(index), "uuid": f"GPU-{index}aaaa", "percent": percent, "used": used, "total": 97_887}

    busy = [card(i) for i in range(4)] + [card(4, percent=97, used=40_000), card(5), card(6, used=60_000), card(7)]
    said = cc.restart_warning(2_621_442, [0, 1, 2, 3], machine=busy, visible="")
    assert "cards 4, 6 of this machine are at work" in said and "the cause is not known" in said
    # The run's own cards are never named, hidden ones included.
    hidden = cc.restart_warning(2_621_442, [0, 1, 2, 3], machine=busy, visible="4,5,6,7")
    assert hidden is None
    assert cc.restart_warning(2_621_442, [0, 1, 2, 3], machine=busy, visible="GPU-4aaaa,1,2,6") is None
    assert cc.restart_warning(2_621_442, [0, 1, 2, 3], machine=[card(i) for i in range(8)], visible="") is None
    assert cc.restart_warning(655_362, [0, 1, 2, 3], machine=busy, visible="") is None
    assert cc.restart_warning(2_621_442, [0, 1], machine=busy, visible="") is None
