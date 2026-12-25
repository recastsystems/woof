"""This computer's own memory is checked before any download. THE BREAKAGE IT PREVENTS: a 31 GB computer stopped a 120 km
forecast part way, twice, and nothing had said how much a run takes."""
from types import SimpleNamespace

import pytest

from woof.hex import host_need


def test_the_measured_forecast_processes_are_covered_and_not_by_much():
    """Whole-run high-water marks of the forecast process: 4.22 GB at 40,962 cells, 8.46 GB at 99,898, and 21.7 GB (16 GB
    and 5.7 GB shared) for a 256,130-cell zoom globe."""
    for cells, held_gb in ((40_962, 4.22), (99_898, 8.46), (256_130, 21.7)):
        need = host_need.forecast_mib(cells, route="mpas") * host_need.MIB / 1e9
        assert 0.97 * held_gb <= need <= 1.35 * held_gb
    # the default globe's own route: 11,274 MiB at 40,962 cells, 4,448 MiB asked before
    for cells, held_mib in host_need.ARWEN_HELD:
        assert abs(host_need.forecast_mib(cells, route="arwen") - held_mib) <= 1
        assert abs(host_need.largest_cells(held_mib) - cells) <= 25
    assert 45 * 1024 <= host_need.forecast_mib(655_362, route="arwen") <= 46 * 1024
    assert host_need.largest_cells(3_000) == 0
    assert 16_000 < host_need.forecast_mib(10_242, route="arwen", ranks=2) < 18_929
    cells_part = host_need.forecast_mib(163_842, route="arwen") - host_need.forecast_mib(0, route="arwen")
    assert host_need.forecast_mib(163_842, route="arwen", levels=127) > host_need.forecast_mib(0, route="arwen") + 2 * cells_part
    assert host_need.forecast_mib(163_842, route="mpas", ranks=2) > host_need.forecast_mib(163_842, route="mpas")


def test_short_is_said_and_too_little_is_refused():
    need = host_need.forecast_mib(163_842, route="arwen")
    roomy = host_need.check(163_842, route="arwen", available=64 * 1024, swap=0)
    assert "refusal" not in roomy and "note" not in roomy
    short = host_need.check(163_842, route="arwen", available=need + 1024, swap=0)
    assert "refusal" not in short and "kernels compile and maps are drawn fewer at a time" in short["note"]
    none = host_need.check(163_842, route="arwen", available=need - 1024, swap=0)
    assert none["refusal"].startswith("Not enough memory on this computer (not the card)")
    assert "refusal" not in host_need.check(163_842, route="arwen", available=need - 1024, swap=2048)


def test_the_global_door_refuses_before_the_mesh(tmp_path, monkeypatch):
    from woof.hex import global_door
    from woof.hex.cli import build_parser

    monkeypatch.setattr(global_door, "forecast_memory_refusal", lambda value: None)
    monkeypatch.setattr(host_need, "available_mib", lambda: 3_000)
    monkeypatch.setattr(host_need, "swap_mib", lambda: 0)
    ran = []
    monkeypatch.setattr(global_door, "_stage_mesh", lambda *a, **k: ran.append("mesh"), raising=False)
    args = build_parser().parse_args(["global", "--row", "global-120km", "--cycle", "2026-10-11T12", "--work-dir",
                                      str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache")])
    with pytest.raises(Exception, match="Not enough memory on this computer.*Nothing was built or downloaded"):
        global_door.run_global(args)
    assert not ran


def test_the_forecast_door_keeps_the_runs_memory_from_the_compiles(monkeypatch):
    from woof.hex import compile_memory, forecast_door

    monkeypatch.setattr(host_need, "available_mib", lambda: 28_000)
    monkeypatch.setattr(host_need, "swap_mib", lambda: 0)
    monkeypatch.setattr(compile_memory, "_held_for_run", {"mib": 0})
    forecast_door._host_memory(SimpleNamespace(samehost_devices=None), 256_130, 55, route="mpas")
    need = host_need.forecast_mib(256_130, route="mpas")
    assert compile_memory.budget_mib(28_000) == 28_000 - need - compile_memory.MARGIN_MIB < 14_000
    monkeypatch.setattr(host_need, "available_mib", lambda: 9_000)
    with pytest.raises(Exception, match="Forecast has not started"):
        forecast_door._host_memory(SimpleNamespace(samehost_devices=None), 256_130, 55, route="mpas")


def test_doctor_names_it(monkeypatch):
    from woof.hex import doctor

    monkeypatch.setattr(host_need, "available_mib", lambda: 28_000)
    found = doctor.check_host_memory()[0]
    assert "27 GB is free" in found.detail and "60 km" in found.detail and not found.required
    monkeypatch.setattr(host_need, "available_mib", lambda: 3_000)
    assert "less than the smallest forecast globe holds" in doctor.check_host_memory()[0].detail
