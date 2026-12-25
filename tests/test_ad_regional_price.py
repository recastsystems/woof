# SPDX-License-Identifier: Apache-2.0
"""A sensitivity window is priced before it runs, and stored states are chosen when the whole window cannot fit.

A window asked for without ``--slots`` recorded every step: on a 400 x 400 x 49 domain six ran out of memory after
minutes, with nothing said first.  And the price charged every recorded step to the card, where its inputs go to host
memory, and left out the host's own work: 100 steps of 112,896 cells were priced at 16 s and 62 GB of the card, and took
819 s and 11 GB.  No card is used here.
"""
from __future__ import annotations

import pytest

from woof.ad.regional import door

STORM192 = 192 * 192 * 50
STORM400 = 400 * 400 * 49
STORM48 = 48 * 48 * 49


def test_the_price_reproduces_the_recorded_domains():
    assert abs(door.price(STORM192, 1, "f64", None)["card_bytes"] / 1e9 - 31.4) < 0.5
    assert abs(door.price(STORM192, 1, "f32", None)["card_bytes"] / 1e9 - 22.3) < 0.5
    assert abs(door.price(STORM400, 1, "f64", None)["card_bytes"] / 1e9 - 66.9) < 0.5
    assert abs(door.price(STORM192, 6, "f64", 2)["seconds"] - 45.2) < 0.5


def test_a_hundred_steps_of_a_small_domain_are_priced_as_they_ran():
    # 15 s steps, radiation every 5 minutes: 16 GB of the card at most and not 62; the host's own work of 100 steps in the time
    calls = door.radiation_calls(100, 15.0, 5.0)
    p = door.price(STORM48, 100, "f32", None, calls)
    assert calls == 5 and p["card_bytes"] < 16e9 and p["host_bytes"] / 1e9 == pytest.approx(36.0, abs=1.5)
    assert 50.0 < p["seconds"] < 100.0


def test_a_further_recorded_step_costs_host_memory_and_not_the_card():
    # storm32 recorded whole held 1.69 GB of the card at one step and 1.79 GB at eight, and 103 MB more of host memory a step,
    # once the inputs that may stay on the card are there
    cells = 32 * 32 * 35
    one, eight = (door.price(cells, n, "f32", None, 1) for n in (33, 40))
    assert (eight["card_bytes"] - one["card_bytes"]) / 7 == pytest.approx(14e6, rel=0.2)
    assert (eight["host_bytes"] - one["host_bytes"]) / 7 == pytest.approx(103e6, rel=0.1)


def test_a_window_that_cannot_be_recorded_whole_keeps_stored_states():
    slots, line, _ = door.choose_slots(STORM400, 60, "f64", None, 96 * 10 ** 9)
    assert slots == 7 and "--slots 7" in line and "recording all 60 steps" in line and "of the card" in line
    # six steps fit the card, and their recorded inputs do not fit the host
    assert door.choose_slots(STORM400, 6, "f64", None, 96 * 10 ** 9, host_bytes=500 * 10 ** 9, radiation=1)[0] is None
    slots, line, _ = door.choose_slots(STORM400, 6, "f64", None, 96 * 10 ** 9, host_bytes=160 * 10 ** 9, radiation=1)
    assert slots == 4 and "GB of host memory, of which 160 GB are free" in line


def test_a_host_that_cannot_hold_the_window_is_named_before_it_runs():
    _, line, _ = door.choose_slots(STORM400, 6, "f64", 4, 96 * 10 ** 9, host_bytes=64 * 10 ** 9, radiation=1)
    assert "more host memory than the 64 GB free here" in line


def test_a_card_with_other_work_on_it_is_named_and_a_free_one_is_not():
    # the same window on a card shared with ten others: a launch came back after 1 to 6 ms, on a free card after 0.01 ms
    _, line, _ = door.choose_slots(STORM48, 6, "f32", None, 96 * 10 ** 9, wait=4.0e-3)
    assert "other work is on this one" in line and "4.0 ms" in line
    assert "other work" not in door.choose_slots(STORM48, 6, "f32", None, 96 * 10 ** 9, wait=1.0e-5)[1]


def test_a_window_slower_than_priced_says_how_long_it_will_take():
    assert door.pace_line(819.0, 60.0).endswith("takes about 14 minutes")
    assert door.pace_line(100.0, 60.0).endswith("takes about 100 s")
    assert door.pace_line(80.0, 60.0) is None


def test_a_window_that_fits_or_names_its_slots_is_left_alone():
    assert door.choose_slots(STORM192, 3, "f32", None, 96 * 10 ** 9)[0] is None
    assert door.choose_slots(STORM400, 6, "f64", 2, 96 * 10 ** 9)[0] == 2
    assert door.choose_slots(STORM400, 1, "f64", None, 96 * 10 ** 9)[0] is None


def test_a_step_larger_than_the_card_is_said_before_it_runs():
    _, line, _ = door.choose_slots(STORM400, 1, "f64", None, 32 * 10 ** 9)
    assert "does not fit" in line and "32 GB" in line


def test_a_shared_host_is_named_in_the_price():
    # 172: on the four-card machine at a load of 177 to 289 of 96 a six-step storm192 window priced at 15 s took
    # 856 s and 1,658 s, and the price said nothing of the load
    _, line, _ = door.choose_slots(STORM192, 6, "f32", 2, 96 * 10 ** 9, load=(240.0, 96))
    assert "load 240 of 96" in line and "2.5 times" in line
    _, free, _ = door.choose_slots(STORM192, 6, "f32", 2, 96 * 10 ** 9, load=(30.0, 96))
    assert "load" not in free and "compiled" in free
    # the probe's share names the slowdown, and a host under its processor count whose share is low is still shared
    _, probed, _ = door.choose_slots(STORM192, 6, "f32", 2, 96 * 10 ** 9, load=(80.0, 96, 0.25))
    assert "load 80 of 96" in probed and "25% of a processor" in probed and "4.0 times" in probed
    _, free, _ = door.choose_slots(STORM192, 6, "f32", 2, 96 * 10 ** 9, load=(30.0, 96, 0.98))
    assert "load" not in free


def test_the_host_load_counts_the_host_s_processors_not_the_job_s(monkeypatch):
    # 172: the four-card machine's runner sets PYTHON_CPU_COUNT to the job's share, so os.cpu_count() read 16 and
    # the price called a load of 224 of 96 "224 of 16, up to about 14.0 times"
    import os
    from woof.ad.regional import warm
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setattr(os, "sysconf", lambda name: 96 if name == "SC_NPROCESSORS_ONLN" else 0)
    monkeypatch.setattr(os, "getloadavg", lambda: (224.0, 200.0, 190.0))
    monkeypatch.setattr(warm, "cpu_share", lambda seconds=0.25: 1.0)
    assert warm.host_load() == (224.0, 96, 1.0)


def test_the_compile_line_says_what_compiling_took_and_nothing_when_cached():
    # 172: a cold kernel cache cost a storm32 window 280 s of compiling, inside its first step, with nothing said
    warmed = {"compiled": 15, "units": 18, "seconds": 97.6, "workers": 16, "serial_seconds": 298.9}
    line = door.compile_line(warmed)
    assert "18 derivative kernel units (15 new" in line and "98 s" in line and "299 s" in line
    assert "16 at a time" in line
    assert door.compile_line({**warmed, "compiled": 0}) is None
