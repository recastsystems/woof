"""A preflight on a host with no card still reads the start (and, with --no-card, passes on the start alone).

THE BREAKAGE THIS PREVENTS (SINGLE-THREAD-FIXES, 30 Nov 2026, section 4 item 3): asked to read the conus3km start
on a host with no card, as the proof kit's step 4 does, the door's preflight stopped at the footprint row ("no
CUDA-capable device") and never handed the start to the driver's own preflight, so a kit could not check a start
before its card was rented. Host-only: the driver and the bind are stand-ins; no card is opened."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from woof.hex import forecast_door as door

from test_forecast_door import _namespace, _registry  # noqa: E402  (the door tests' own argument vector)


def _request(arguments):
    """The door's request, its input problems cleared: the argument vector's engine checkout is an empty folder,
    which these tests are not about (the start read is)."""
    return dataclasses.replace(door.resolve_request(arguments, registry=_registry()), input_problems=())


def _no_card():
    raise door._refuse("no CUDA-capable device is detected")


@pytest.fixture
def host_without_card(monkeypatch):
    monkeypatch.setattr(door, "measure_device_memory", _no_card)
    monkeypatch.setattr(door, "read_device_compute", _no_card)
    monkeypatch.setattr(door, "read_card_profile", lambda device=0: _no_card())
    called = []
    monkeypatch.setattr(door, "_load_drivers",
                        lambda repo: (object(), SimpleNamespace(main=lambda argv: called.append(list(argv)) or 0)))
    monkeypatch.setattr(door, "_bind", lambda binding, driver, request: {
        "rebound": True, "timestep_admission": {"requested_dt_seconds": 300}})
    return called


def test_a_preflight_with_no_card_still_hands_the_start_to_the_driver(tmp_path, host_without_card):
    arguments = _namespace(tmp_path, preflight=True, receipt=tmp_path / "receipt.json")
    request = _request(arguments)
    rc = door._run_preflight(request, _registry(), started=0.0)
    assert host_without_card and "--preflight-only" in host_without_card[0]
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["preflight_start_read"] == "read"
    # The card's own questions are still answered, and refused, on a host with no card.
    assert rc != 0 and any("CUDA" in problem for problem in receipt["preflight_problems"])


def test_no_card_reads_the_start_and_passes_on_it_alone(tmp_path, host_without_card, capsys):
    arguments = _namespace(tmp_path, preflight=True, no_card=True, receipt=tmp_path / "receipt.json")
    request = _request(arguments)
    assert door._run_preflight(request, _registry(), started=0.0) == 0
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["preflight_problems"] == [] and receipt["preflight_no_card"] is True
    assert receipt["preflight_start_read"] == "read"
    assert "ADMISSION NOT ASKED --no-card" in capsys.readouterr().out


def test_no_card_without_preflight_is_refused_by_name(tmp_path):
    with pytest.raises(door.ForecastDoorRefusal, match="only with --preflight"):
        door.resolve_request(_namespace(tmp_path, no_card=True), registry=_registry())


@pytest.mark.parametrize("devices", ["0,0", "0,1"])
def test_split_no_card_checks_the_layout_and_start_without_opening_cards(
        tmp_path, host_without_card, monkeypatch, devices):
    from woof.hex import engine_per_card
    from woof.hex.drivers import samehost_forecast_v841 as samehost

    path = tmp_path / "receipt.json"
    args = _namespace(tmp_path, preflight=True, no_card=True, receipt=path,
                      physics_suite="arwen_mpas_column", samehost_devices=devices)
    request = _request(args)
    layouts = []

    def options(arguments, req):
        layouts.append(req)
        return dict(devices=list(map(int, arguments.samehost_devices.split(","))))

    monkeypatch.setattr(door, "resolve_request", lambda arguments: request)
    monkeypatch.setattr(door, "load_registry", lambda repo: _registry())
    monkeypatch.setattr(samehost, "request_options", options)
    monkeypatch.setattr(samehost, "admit_request", lambda *a: pytest.fail("card memory queried"))
    monkeypatch.setattr(engine_per_card, "bind_engine_modules_per_card", lambda *a: pytest.fail("card binding"))
    assert door._run_forecast(args) == 0
    assert layouts == [request]
    assert host_without_card and "--preflight-only" in host_without_card[0]
    receipt = json.loads(path.read_text())
    assert receipt["preflight_no_card"] and receipt["preflight_start_read"] == "read"


@pytest.mark.parametrize("no_card", [False, True])
def test_a_preflight_asks_for_the_analysis_a_gfs_v17_start_is_made_from(
        tmp_path, host_without_card, capsys, no_card):
    """Fails before: the preflight had no problem with a start the run refuses once it has its card."""
    base = _request(_namespace(tmp_path, preflight=True, no_card=no_card, receipt=tmp_path / "receipt.json"))

    def preflight(suite):
        request = dataclasses.replace(base, physics_resolution={"suite": suite})
        door._run_preflight(request, _registry(), started=0.0)
        problems = json.loads((tmp_path / "receipt.json").read_text())["preflight_problems"]
        return [p for p in problems if "init-source-receipt.json" in p], capsys.readouterr().out

    problems, printed = preflight("gfs_v17")
    assert len(problems) == (0 if no_card else 1)
    assert ("START NOTE" if no_card else "START REFUSED") in printed and "init-source-receipt.json" in printed
    problems, printed = preflight("convection_permitting")
    assert not problems and "init-source-receipt.json" not in printed

    pgrb, sfcanl = tmp_path / "gfs.t12z.pgrb2.0p25.f000", tmp_path / "gfs.t12z.sfcanl.nc"
    for path in (pgrb, sfcanl):
        path.write_bytes(b"x")
    (tmp_path / "init-source-receipt.json").write_text(json.dumps(
        {"source": "gfs", "cycle": "2026-12-19T12", "products": [{"file": str(pgrb)}, {"file": str(sfcanl)}]}))
    problems, printed = preflight("gfs_v17")
    assert not problems and "START REFUSED" not in printed and "START NOTE" not in printed
