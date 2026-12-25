"""A limit on CuPy's pool is the memory a run has: the admissions priced against the card's free memory alone."""
from types import SimpleNamespace
import pytest

MIB = 1024 ** 2


@pytest.fixture
def card(monkeypatch):
    """One card with 30,000 of 32,000 MiB free."""
    import cupy
    from woof.hex import forecast_door, samehost_admission
    monkeypatch.setattr(cupy.cuda.runtime, "getDeviceCount", lambda: 1)
    monkeypatch.setattr(cupy.cuda.runtime, "memGetInfo", lambda: (30_000 * MIB, 32_000 * MIB))
    for name in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU", "CUPY_GPU_MEMORY_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    getattr(samehost_admission, "_SAID", set()).clear()
    return forecast_door


@pytest.mark.parametrize("words,free", [(None, 30_000), ("0", 30_000), (str(12_000 * MIB), 12_573), ("50%", 16_573),
                                        (str(31_000 * MIB), 30_000), ("many", 30_000)])
def test_the_free_memory_of_a_run_ends_at_its_pool_limit(card, monkeypatch, capsys, words, free):
    if words is not None:
        monkeypatch.setenv("CUPY_GPU_MEMORY_LIMIT", words)
    assert card.measure_device_memory() == (free * MIB, 32_000 * MIB)
    card.measure_device_memory()
    assert capsys.readouterr().out.count("CUPY_GPU_MEMORY_LIMIT") == (free < 30_000)      # said once, where it counts


def test_a_continuing_process_counts_what_it_holds_inside_its_limit(card, monkeypatch):
    """After a move the process holds a part of the next segment's memory: the limit is on all of it, not on the rest."""
    import sys
    held = SimpleNamespace(held_card_bytes=lambda: 4_000 * MIB)
    monkeypatch.setitem(sys.modules, "woof.hex.mpasphys.moving_resident_v842", held)
    monkeypatch.setenv("CUPY_GPU_MEMORY_LIMIT", str(12_000 * MIB))
    assert card.measure_device_memory()[0] == 12_573 * MIB


def test_a_moving_run_under_a_limit_takes_the_small_work_areas_and_a_smaller_one_is_refused(card, monkeypatch):
    """35,778 cells of moving hrrrv5: 15,598 MiB with the full work areas, 14,664 with the small ones."""
    from woof.hex.device_admission import FWD_SPEED_MEMORY_ROWS, RATE_CLASSES, ROUTE_RUN_MARGIN
    row = next(r for r in FWD_SPEED_MEMORY_ROWS if (r.suite, r.configuration, r.profile) == ("hrrrv5", "global", RATE_CLASSES))
    full, small = ((1 + ROUTE_RUN_MARGIN) * r.held_mib(35_778) * MIB for r in (row, row.small()))
    assert small < full
    monkeypatch.setenv("CUPY_GPU_MEMORY_LIMIT", str(int((small + full) / 2) - 573 * MIB))
    free = card.measure_device_memory()[0]
    assert small <= free < full
    monkeypatch.setenv("CUPY_GPU_MEMORY_LIMIT", str(int(small) - 574 * MIB))
    assert card.measure_device_memory()[0] < small


def test_each_rank_process_on_a_card_has_the_limit_to_itself(monkeypatch):
    from woof.hex.samehost_admission import within_pool_limit
    monkeypatch.setenv("CUPY_GPU_MEMORY_LIMIT", str(5_000 * MIB))
    assert within_pool_limit(30_000 * MIB, 32_000 * MIB, 2) == 2 * 5_573 * MIB
    from woof.hex.samehost_admission import within_pool_limits
    cards = {0: (30_000 * MIB, 32_000 * MIB), 1: (4_000 * MIB, 32_000 * MIB)}
    assert within_pool_limits(cards, [0, 0, 1]) == {0: (2 * 5_573 * MIB, 32_000 * MIB), 1: cards[1]}
    assert within_pool_limits(cards)[0][0] == 5_573 * MIB


def test_a_price_past_the_measured_runs_says_it_is_an_estimate():
    from woof.hex.device_admission import FWD_SPEED_MEMORY_ROWS, RATE_CLASSES
    row = next(r for r in FWD_SPEED_MEMORY_ROWS if (r.suite, r.configuration, r.profile) == ("hrrrv5", "global", RATE_CLASSES))
    assert "an estimate past the largest measured run of 111,362 columns" in row.small().words(290_562, 59)
    assert "estimate" not in row.words(290_562, 59) and "estimate" not in row.small().words(111_362, 59)
