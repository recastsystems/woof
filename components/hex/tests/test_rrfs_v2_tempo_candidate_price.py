"""rrfs_v2_tempo_candidate is priced from its own measured runs: by the one-card door, by the plan, and for a rank alone
on its card by the same-host gate (device_admission.ARWEN_RRFS_V2_TEMPO_RUN_PEAKS).

THE BREAKAGE IT PREVENTS (woof hex 0.7.10, 17 Dec 2026). With no rows of its own the suite was priced from the
footprint row alone, whose slope (58,267 B a local column) was measured on lighter physics. On an 8-card 32 GB box a
610,089-cell 48 km to 3 km globe split over two 32 GB cards was priced by the DERIVED process-rank row at 28,107.9 MiB a
rank plus a 3,203.2 MiB margin: the card with 30,949 MiB free refused it, but an idle card (32,145.9 MiB free) would have
admitted it, and one context of 305,412 columns, a twin of that rank, ran out of a whole 32 GB card at its second step.
On eight cards the row asked 15,362.5 MiB for rank processes that held 17.2 to 17.7 GB. The one-card door admitted the
79,052-column twin at 10,010.6 MiB and it held 16,806 MiB.
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from woof.hex import card_fit, device_admission as da, forecast_door as fd
from woof.hex.mesh_point import admission_profile, resolve_card

MIB = da.MIB
SUITE = "rrfs_v2_tempo_candidate"
MESH = 610_089                       # the 48 km to 3 km globe (rw_mpas_mesh, 3 km cap of 1050 km at 37N 91W)
#: Twins of that globe's ranks, one context alone on one RTX 5090 (170 SM): the forecast process's peak, 1 s samples.
MEASURED = ((79_052, 16_806.0), (157_560, 22_086.0), (230_005, 28_196.0))
OUT_OF_MEMORY = (305_412, 31_384.0)  # held at step 2 when the twin of the 2-card rank ran out of the card
#: That box's largest ranks (local columns, halo included): the DERIVED row priced them at 28,107.9 and 15,362.5 MiB.
RANK_2, RANK_4, RANK_8 = 307_878, 157_556, 79_063
BOX_8_CARD_MIB = 17.7 * 1024         # 17.7 GB a rank process on that box, read as GiB (the larger reading)
BOX_FREE, IDLE_FREE = 30_949.0, 32_145.9    # that box's card 0; an idle RTX 5090 (the twins' ADMISSION lines)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    # tests/conftest.py sets strict numerics; every run above was made with fast numerics
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")


def _door(cells, free_mib=IDLE_FREE):
    spec = resolve_card("rtx-5090")
    profile = admission_profile(spec["admission_card"], requested="rtx-5090")
    model = da.model_for_run(profile, configuration="global", levels=55, route="arwen", suite=SUITE, cells=cells)
    return fd.admission_verdict(mesh="twin", cells=cells, free_bytes=int(free_mib * MIB),
                                total_bytes=int(spec["nameplate_mib"] * MIB), headroom_bytes=None, registry={},
                                model=model, suite=SUITE)


def _plan(cells, cards=1):
    return card_fit.predict(cells, card=resolve_card("rtx-5090"), levels=55, dt_seconds=18.0, hours=1.0, suite=SUITE,
                            cards=cards)


@pytest.mark.parametrize("cells, peak", MEASURED)
def test_one_member_alone_is_asked_at_least_its_run_and_the_margin(cells, peak):
    door = _door(cells)
    assert door.admitted
    assert door.required_bytes >= peak * (1.0 + da.ROUTE_RUN_MARGIN) * MIB
    assert _plan(cells)["required_free_mib"] == pytest.approx(door.required_bytes / MIB, abs=0.5)


def test_the_twin_of_the_two_card_rank_is_refused_on_a_32gb_card():
    cells, held = OUT_OF_MEMORY
    door = _door(cells)
    assert not door.admitted and door.required_bytes > held * MIB
    # 0.7.10 asked 22,619.6 MiB (20,862.8 + 1,756.8) and the run died at step 2


def test_a_rank_alone_on_its_card_is_priced_from_the_suites_runs():
    two, four, eight = (da.arwen_shared_card_floor_bytes([rank], 55, SUITE) for rank in (RANK_2, RANK_4, RANK_8))
    assert two > IDLE_FREE * MIB                                  # no 32 GB card holds a 2-card rank
    assert 22_086.0 * 1.10 * MIB <= four <= BOX_FREE * MIB       # four cards fit that box's 32 GB cards
    assert eight >= max(BOX_8_CARD_MIB, 16_806.0 * 1.10) * MIB   # never under what that box's 8-card ranks held


def test_the_plan_puts_the_610k_globe_on_four_32gb_cards_not_two():
    assert not _plan(MESH, cards=2)["fits"]
    four = _plan(MESH, cards=4)
    assert four["fits"] and four["required_free_mib"] >= 22_086.0 * 1.10


def test_the_rows_price_this_suite_only():
    rows = [peak for peak in da.ARWEN_ROUTE_RUN_PEAKS if peak.suite == SUITE]
    assert sorted((peak.cells, peak.peak_mib, peak.lower_bound) for peak in rows) == sorted(
        [(cells, peak, False) for cells, peak in MEASURED] + [(*OUT_OF_MEMORY, True)])
    for other in (None, "rrfs_v2_dev", "tempo_edmf", "gfs_v17"):
        assert all(peak.suite != SUITE for peak in da.route_peak_rows("arwen", other))


# ------------------------------------------------------------------ the same-host gate that box's floor came from
def _fake_cards(monkeypatch, free_mib):
    free = int(free_mib * MIB)
    cp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda device: nullcontext(),
        runtime=SimpleNamespace(getDeviceCount=lambda: 8,
            memGetInfo=lambda: (free, 32_607 * MIB),
            cudaDevAttrMaxThreadsPerMultiProcessor=39,
            deviceGetAttribute=lambda attribute, device: 1536,
            getDeviceProperties=lambda device: {"major": 12, "minor": 0, "name": b"capacity fixture",
                                                "multiProcessorCount": 170, "totalGlobalMem": 32_607 * MIB})))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr("woof.hex.samehost_admission.cuda_card_memory",
                        lambda cp, devices: {device: (free, 32_607 * MIB) for device in devices})
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.delenv("WOOF_HEX_NO_LOCAL_GPU", raising=False)


def _admit(monkeypatch, tmp_path, cards, rank, free_mib):
    from woof.hex.drivers import samehost_forecast_v841 as samehost
    from woof.hex.drivers import samehost_rank_group_v841 as group
    monkeypatch.setattr(group, "executor_choice", lambda requested, devices: ("processes", "requested"))
    monkeypatch.setattr(fd, "request_configuration", lambda request: "global")
    monkeypatch.setattr("woof.hex.mesh_rows._dimensions", lambda path: {"nVertLevels": 55, "nCells": MESH})
    _fake_cards(monkeypatch, free_mib)
    request = SimpleNamespace(cells=MESH, mesh="demo", model=None, headroom_bytes=None, regional=False,
                              init=tmp_path / "init.nc", physics_backend="no-such-row", physics_suite=SUITE,
                              memory_margin=None, stochastic=None, physics_resolution=None)
    layouts = [SimpleNamespace(n_local_cells=rank, n_local_edges=3 * rank) for _ in range(cards)]
    options = {"devices": tuple(range(cards)), "layouts": layouts}
    return samehost.admit_request(request, {}, options, fd), options


@pytest.mark.parametrize("free_mib", (BOX_FREE, IDLE_FREE))
def test_the_same_host_gate_refuses_two_32gb_cards_even_idle(monkeypatch, tmp_path, free_mib):
    with pytest.raises(ValueError):
        _admit(monkeypatch, tmp_path, 2, RANK_2, free_mib)


def test_the_same_host_gate_admits_four_and_eight_cards_above_what_ranks_hold(monkeypatch, tmp_path):
    verdict, options = _admit(monkeypatch, tmp_path, 4, RANK_4, BOX_FREE)
    assert verdict.admitted
    for record in options["admission_records"]:
        assert record["required_free_bytes"] == record["suite_runs_floor_bytes"] >= 22_086.0 * 1.10 * MIB
    verdict, options = _admit(monkeypatch, tmp_path, 8, RANK_8, BOX_FREE)
    assert verdict.admitted
    assert all(record["required_free_bytes"] >= BOX_8_CARD_MIB * MIB for record in options["admission_records"])
