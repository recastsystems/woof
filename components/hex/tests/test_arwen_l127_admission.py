"""The ArWen-route tempo_edmf price at 127 levels covers the measured runs, one card and same-host ranks, drag off and on.

THE BREAKAGE THIS PREVENTS (hex 0.7.0, 28 Nov 2026): with one mesh size a level count, the one-card door scaled the
60 km rows through zero columns, so 120 km L127 tempo_edmf was priced by the footprint row, 14,044 MiB required with
the drag off against card peaks of 19,428 to 19,560 MiB (l127-v2 and l127-v3), and 21,040 MiB with it on against
26,614. A card with room between the price and the peak admitted a run that then ran out of memory. Two 127-level ranks on one card
were priced from the 55-level rank row the same way. The price is now the larger of the measured curve and the line
``fixed + slope * levels * columns`` through the completed runs (device_admission.arwen_column_level_line).
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from woof.hex import arwen_ngw
from woof.hex import device_admission as da
from woof.hex import forecast_door as fd
from woof.hex.vertical_spec import VerticalSpec, resolve_spec_path

MIB = 1024 * 1024
C120, C60 = 40_962, 163_842
FREE, TOTAL = int(31_642.6 * MIB), int(32_149.8 * MIB)   # the 32 GB card's reading in the 127-level runs' ADMISSION lines
CARD = da.CardProfile("RTX 5090 (32,607 MiB, sm_120)", 170, 1536)
ON = {"overrides": {"config_ngw_scheme": True}}
PEAK_OFF, PEAK_ON = 19_560.0, 26_614.0   # the largest 120 km L127 card peaks, drag off and on (ARWEN_ROUTE_RUN_PEAKS)


class _Request:
    def __init__(self, levels, cells):
        self.levels, self.cells = levels, cells
        self.init = "init.nc"
        self.model = None
        self.stop_on_refusal = False
        self.physics_overrides = ()
        self.physics_backend = "wsm6_column"
        self.local_timestep = False
        self.fullstep_local_timestep = False
        self.physics_suite = "tempo_edmf"
        self.lbc_dir = None


@pytest.fixture(autouse=True)
def _card(monkeypatch):
    monkeypatch.setattr(fd, "read_card_profile", lambda device=0: CARD)
    monkeypatch.setattr(fd, "_vertical_interfaces", lambda init: _Request.current + 1)


def _verdict(levels, cells=C120, *, free=FREE, ngw=False, suite="tempo_edmf", run_margin=None):
    _Request.current = levels
    model = fd.resolve_admission_model(_Request(levels, cells))
    store = arwen_ngw.admission_bytes(ON, levels, CARD) if ngw else 0
    return fd.admission_verdict(mesh="x1.40962" if cells == C120 else "x1.163842", cells=cells, free_bytes=free,
                                total_bytes=TOTAL, headroom_bytes=None, registry={}, model=model, suite=suite,
                                run_margin=run_margin, diagnostic_bytes=store, **({"ngw_bytes": store} if ngw else {}))


@pytest.mark.parametrize("spec", ["l127-v2", "l127-v3"])
def test_120km_l127_covers_its_measured_peak_plus_the_margin_drag_off_and_on(spec):
    levels = VerticalSpec.from_file(resolve_spec_path(spec)).n_vert_levels
    assert levels == 127
    off, on = _verdict(levels), _verdict(levels, ngw=True)
    assert off.required_bytes >= PEAK_OFF * 1.10 * MIB - MIB
    assert on.required_bytes >= PEAK_ON * 1.10 * MIB - MIB
    assert off.admitted and on.admitted   # both ran on the 32 GB card, and both still fit it with the margin
    assert off.suite_runs["levels"] == 127 and "19,560 MiB" in off.suite_runs["runs"]


def test_a_card_with_room_between_the_old_price_and_the_peak_is_refused_by_name():
    """The old price admitted these cards (the door's footprint row bound: 14,044 MiB required off, 21,040 with the
    drag's store); the runs held 19,560 and 26,614 MiB."""
    off = _verdict(127, free=int(19_000 * MIB))
    assert off.suite_runs["footprint_required_bytes"] < 15_000 * MIB < off.required_bytes   # the row that bound before
    assert _verdict(127, free=int(26_000 * MIB), ngw=True).suite_runs["footprint_required_bytes"] < 22_000 * MIB
    assert not off.admitted
    assert not _verdict(127, free=int(26_000 * MIB), ngw=True).admitted
    with pytest.raises(fd.ForecastDoorRefusal) as refused:
        fd.require_admitted(off)
    words = str(refused.value)
    assert "40,962 columns at 127 levels held 19,560 MiB" in words and "163,842 columns at 127 levels held 45,256" in words
    assert "--samehost-devices" in words and "larger card" in words and "--memory-margin" in words
    assert "Forecast has not started" in words


def test_60km_l127_between_the_rows_is_priced_from_the_column_level_line():
    """Its measured run (45,256 MiB, 3 h) lies under the line, which binds: a 48 GB card is not handed it."""
    fixed, slope = da.arwen_column_level_line("tempo_edmf")
    verdict = _verdict(127, C60, free=int(96_693 * MIB))
    assert verdict.required_bytes >= (fixed + slope * 127 * C60) * 1.10 * MIB - MIB
    assert verdict.required_bytes > 45_256 * 1.10 * MIB
    assert verdict.admitted                                   # an empty 96 GB card
    assert not _verdict(127, C60, free=int(47_000 * MIB)).admitted


def test_the_line_lies_on_or_over_every_completed_run_and_only_raises_the_curve():
    fixed, slope = da.arwen_column_level_line("tempo_edmf")
    assert fixed > 0 and slope > 0
    for peak in da.ARWEN_ROUTE_RUN_PEAKS:
        if peak.suite != "tempo_edmf":
            continue
        if peak.ngw:
            assert da.arwen_suite_curve_mib(peak.cells, peak.levels, "tempo_edmf", ngw=True) >= peak.peak_mib - 1e-6
            continue
        curve = da.arwen_suite_curve_mib(peak.cells, peak.levels, "tempo_edmf")
        assert curve >= peak.peak_mib - 1e-6
        assert curve >= da._curve_at_levels(peak.cells, "arwen", peak.levels, "tempo_edmf") - 1e-6
        if not peak.lower_bound:
            assert fixed + slope * peak.levels * peak.cells >= peak.peak_mib - 1e-6


@pytest.mark.parametrize("cells", [10_242, C120, C60, 655_362])
def test_the_price_never_falls_with_more_levels_or_columns(cells):
    curve = [da.arwen_suite_curve_mib(cells, levels, "tempo_edmf") for levels in range(55, 140)]
    assert all(b >= a - 1e-6 for a, b in zip(curve, curve[1:]))
    for levels in (55, 59, 80, 127):
        assert da.arwen_suite_curve_mib(2 * cells, levels, "tempo_edmf") >= da.arwen_suite_curve_mib(
            cells, levels, "tempo_edmf")


def test_55_and_59_levels_cover_their_runs_and_still_fit_the_32gb_card():
    for levels, cells, peak in ((55, C60, 27_181.0), (59, C60, 23_392.0)):
        verdict = _verdict(levels, cells)
        assert verdict.required_bytes >= peak * 1.10 * MIB - MIB and verdict.admitted
    # 120 km at 55 levels: no completed run with the drag off; the run with it on held 14,370 MiB
    assert _verdict(55, C120, ngw=True).required_bytes >= 14_370 * 1.10 * MIB - MIB


def test_suites_without_runs_keep_the_footprint_row():
    assert da.arwen_suite_floor_bytes(C120, 127, "convection_permitting") is None
    assert da.arwen_shared_card_floor_bytes([21_449, 21_445], 127, None) is None
    assert _verdict(127, suite=None).suite_runs is None


def test_two_ranks_on_one_card_cover_the_measured_pairs_drag_off_and_on():
    store55 = arwen_ngw.admission_bytes(ON, 55, CARD)
    off = da.arwen_shared_card_floor_bytes([21_449, 21_445], 55, "tempo_edmf")
    on = da.arwen_shared_card_floor_bytes([21_449, 21_445], 55, "tempo_edmf", ngw_store_bytes=store55)
    assert off >= 18_338 * 1.10 * MIB and on >= 23_251 * 1.10 * MIB
    assert on < FREE and off < FREE   # both pairs ran on the 32 GB card


def test_two_127_level_ranks_are_never_under_the_member_alone_and_with_the_drag_do_not_fit_32gb():
    store = arwen_ngw.admission_bytes(ON, 127, CARD)
    off = da.arwen_shared_card_floor_bytes([21_449, 21_445], 127, "tempo_edmf")
    on = da.arwen_shared_card_floor_bytes([21_449, 21_445], 127, "tempo_edmf", ngw_store_bytes=store)
    assert off > PEAK_OFF * 1.10 * MIB
    assert on > TOTAL                 # ran out of card memory in the first step when admitted at 24,002 MiB
    alone = da.arwen_shared_card_floor_bytes([21_449], 127, "tempo_edmf")
    assert alone == da.arwen_suite_floor_bytes(21_449, 127, "tempo_edmf")


def _fake_card(monkeypatch, free):
    cp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda device: nullcontext(),
        runtime=SimpleNamespace(getDeviceCount=lambda: 1,
            memGetInfo=lambda: (free, 32_607 * MIB),
            cudaDevAttrMaxThreadsPerMultiProcessor=39,
            deviceGetAttribute=lambda attribute, device: 1536,
            getDeviceProperties=lambda device: {"major": 12, "minor": 0, "name": b"capacity fixture",
                                                "multiProcessorCount": 170, "totalGlobalMem": 32_607 * MIB})))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    # Named cards are read through NVML before any CUDA context (samehost_admission); fake that reading too.
    monkeypatch.setattr("woof.hex.samehost_admission.cuda_card_memory",
                        lambda cp, devices: {device: (free, 32_607 * MIB) for device in devices})
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.delenv("WOOF_HEX_NO_LOCAL_GPU", raising=False)


def _admit_two_ranks(monkeypatch, tmp_path, levels, free, ngw=False):
    from woof.hex.drivers import samehost_forecast_v841 as samehost
    from woof.hex.drivers import samehost_rank_group_v841 as group
    monkeypatch.setattr(group, "executor_choice", lambda requested, devices: ("processes", "requested"))
    monkeypatch.setattr(fd, "request_configuration", lambda request: "global")
    monkeypatch.setattr("woof.hex.mesh_rows._dimensions", lambda path: {"nVertLevels": levels, "nCells": C120})
    _fake_card(monkeypatch, free)
    request = SimpleNamespace(cells=C120, mesh="x1.40962", model=None, headroom_bytes=None, regional=False,
                              init=tmp_path / "init.nc", physics_backend="no-such-row", physics_suite="tempo_edmf",
                              memory_margin=None, stochastic=None, physics_resolution=ON if ngw else None)
    layouts = [SimpleNamespace(n_local_cells=21_449, n_local_edges=3 * 21_449),
               SimpleNamespace(n_local_cells=21_445, n_local_edges=3 * 21_445)]
    options = {"devices": (0, 0), "layouts": layouts}
    return samehost.admit_request(request, {}, options, fd), options


def test_the_same_host_gate_refuses_two_127_level_ranks_a_card_cannot_hold_and_names_the_runs(monkeypatch, tmp_path):
    with pytest.raises(ValueError) as refused:
        _admit_two_ranks(monkeypatch, tmp_path, 127, int(24_000 * MIB))
    words = str(refused.value)
    assert "arwen_shared_card_floor_bytes" in words and "held 18,338 MiB" in words
    assert "give each rank its own card" in words and "--memory-margin" in words
    verdict, options = _admit_two_ranks(monkeypatch, tmp_path, 127, FREE)
    assert verdict.admitted
    record = options["admission_records"][0]
    assert record["required_free_bytes"] == record["suite_runs_floor_bytes"] >= PEAK_OFF * 1.10 * MIB


def test_the_same_host_gate_still_admits_two_55_level_ranks_that_ran(monkeypatch, tmp_path):
    verdict, _ = _admit_two_ranks(monkeypatch, tmp_path, 55, FREE)
    assert verdict.admitted
    verdict, _ = _admit_two_ranks(monkeypatch, tmp_path, 55, FREE, ngw=True)
    assert verdict.admitted


# ------------------------------------------------------------------ the 60 km L127 runs measured on a 96 GB card
CARD96 = da.CardProfile("96 GB card (97,887 MiB, 188 SM)", 188, 1536)
FREE96, TOTAL96 = int(96_681.9 * MIB), int(97_241.1 * MIB)   # that card's ADMISSION line in the 30 km L127 refusal


def test_the_60km_l127_rows_are_measured_runs_not_an_out_of_memory_floor():
    """THE BREAKAGE: the 60 km L127 row was the floor of a run that ran out of a 32 GB card (31,990 MiB), so the door
    priced the shape from a number below what the run holds. Measured on a 96 GB card (30 Nov 2026, 3 h, rc 0):
    45,256 MiB with the drag off and 53,140 with --ngw. Each is priced at or above its run plus the one 10 % margin."""
    rows = [p for p in da.ARWEN_ROUTE_RUN_PEAKS if p.suite == "tempo_edmf" and p.levels == 127 and p.cells == C60]
    assert not any(p.lower_bound for p in da.ARWEN_ROUTE_RUN_PEAKS if p.suite == "tempo_edmf")
    assert {(p.ngw, p.peak_mib, p.multiprocessors) for p in rows} == {(False, 45_256.0, 188), (True, 53_140.0, 188)}
    off = da.arwen_suite_floor_bytes(C60, 127, "tempo_edmf")
    assert off >= 45_256 * 1.10 * MIB
    fixed, slope = da.arwen_column_level_line("tempo_edmf")
    assert off == pytest.approx(max(45_256.0, fixed + slope * 127 * C60) * 1.10 * MIB, abs=MIB)   # the line binds
    store = arwen_ngw.admission_bytes(ON, 127, CARD)
    on = da.arwen_suite_floor_bytes(C60, 127, "tempo_edmf", ngw_store_bytes=store) + store
    assert on >= 53_140 * 1.10 * MIB


def test_60km_l127_on_the_96_gb_card_it_ran_on_is_admitted_drag_off_and_on(monkeypatch):
    monkeypatch.setattr(fd, "read_card_profile", lambda device=0: CARD96)
    for ngw, peak in ((False, 45_256), (True, 53_140)):
        _Request.current = 127
        model = fd.resolve_admission_model(_Request(127, C60))
        store = arwen_ngw.admission_bytes(ON, 127, CARD96) if ngw else 0
        verdict = fd.admission_verdict(mesh="x1.163842", cells=C60, free_bytes=FREE96, total_bytes=TOTAL96,
                                       headroom_bytes=None, registry={}, model=model, suite="tempo_edmf",
                                       diagnostic_bytes=store, **({"ngw_bytes": store} if ngw else {}))
        assert verdict.admitted and verdict.required_bytes >= peak * 1.10 * MIB, (ngw, verdict.required_bytes / MIB)
