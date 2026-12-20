"""``woof.fire_danger_state spinup`` fetches ERA5's land mask once, beside the weather, so fire maps leave open water
blank. Forcing that is already on disk is used as it is: only the mask is fetched for it."""
from __future__ import annotations

import json

import pytest

from woof import fire_danger_state, rustwx, zarr_bridge

DAYS = 14
WEATHER = ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
           "total_precipitation", "surface_solar_radiation_downwards"]


@pytest.fixture
def spinup(monkeypatch, tmp_path):
    """Run the real spinup against a stand-in store; ``store.asked`` lists what each call fetched."""

    class Store:
        asked: list = []
        runs: list = []
        offline = False
        mask_offline = False

    store = Store()
    store.asked, store.runs = [], []

    def extract(request, *, request_path, output, progress=print):
        fields = [row["source"] for row in request["fields"]]
        request_path.write_text(json.dumps(request, sort_keys=True) + "\n", encoding="utf-8")
        report = request_path.with_suffix(".result.json")
        report.write_text("", encoding="utf-8")
        if store.offline or (store.mask_offline and fields == ["land_sea_mask"]):
            raise ValueError("Native Zarr acquisition failed: rw_zarr: retry 4/5 in 16 s\nrw_zarr: no route to host")
        assert not output.exists(), "the reader never writes over a file"
        store.asked.append(request)
        output.write_bytes(json.dumps(request["times"]).encode())
        report.write_text(json.dumps({"schema": "arwen.regular-forcing.v1"}), encoding="utf-8")
        return {"schema": "arwen.regular-forcing.v1"}

    monkeypatch.setattr(zarr_bridge, "extract_regular_zarr", extract)
    monkeypatch.setattr(fire_danger_state, "run",
                        lambda request, **options: store.runs.append((request.read_bytes(), options)) or {})
    out = tmp_path / "spin"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "research_era5_license": "CC-BY-4.0", "start": "2024-11-25T21:00:00Z", "days": DAYS,
        "area": [30.0, -125.0, 42.0, -102.0], "out": str(out), "member": "era5", "utc_offset_hours": -8,
        "initial_kbdi": 300.0, "annual_rain_mm": 400.0, "annual_rain_source": "test"}), encoding="utf-8")

    def go():
        store.asked.clear()
        store.runs.clear()
        fire_danger_state.spinup(config)
        (request, options), = store.runs
        return request, options.get("land_mask")

    store.go, store.out = go, out
    return store


def test_a_new_spinup_fetches_the_mask_once_as_its_own_small_request(spinup):
    request, mask = spinup.go()
    assert mask == spinup.out / "land-mask.nc" and mask.is_file()
    *weather, land = spinup.asked
    # Each day's request is the one 3.0.15 made, so a kept download still matches it.
    assert len(weather) == DAYS
    assert all([row["source"] for row in day["fields"]] == WEATHER and len(day["times"]) == 24 for day in weather)
    assert land["times"] == weather[0]["times"][:1] == ["2024-11-25T21:00:00Z"]
    assert land["fields"] == [{"source": "land_sea_mask", "output": "land_sea_mask", "units": "1", "pressure": False}]
    assert (land["area"], land["store"]) == (weather[0]["area"], weather[0]["store"])
    # run.json is what it was, so the receipt of a run finished before still matches it.
    assert "land_mask" not in json.loads(request)
    assert spinup.go()[1] == mask
    assert spinup.asked == []


def test_kept_forcing_is_used_as_it_is_and_only_the_mask_is_fetched(spinup):
    spinup.go()
    for kept in spinup.out.glob("*land-mask*"):
        kept.unlink()
    before = {path.name: path.read_bytes() for path in spinup.out.iterdir()}
    request, mask = spinup.go()
    assert [[row["source"] for row in asked["fields"]] for asked in spinup.asked] == [["land_sea_mask"]]
    assert mask is not None and request == before["run.json"]
    assert {name: (spinup.out / name).read_bytes() for name in before} == before


def test_without_a_network_kept_forcing_still_runs_and_one_line_says_so(spinup, capsys):
    spinup.mask_offline = True
    spinup.go()
    capsys.readouterr()
    spinup.offline = True
    assert spinup.go()[1] is None
    said = capsys.readouterr().out.splitlines()
    assert len(said) == 1
    assert "land mask was not fetched" in said[0] and "no route to host" in said[0]
    spinup.offline = spinup.mask_offline = False
    assert spinup.go()[1] == spinup.out / "land-mask.nc"
    assert len(spinup.asked) == 1


def test_an_interrupted_mask_is_fetched_again(spinup):
    spinup.go()
    (spinup.out / "land-mask.nc").write_bytes(b"half")
    assert spinup.go()[1] is not None
    assert len(spinup.asked) == 1


def test_run_hands_the_native_tool_a_named_mask(monkeypatch, tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"daily": [], "products": []}', encoding="utf-8")
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"receipt": str(receipt), "output": "x"}), encoding="utf-8")
    monkeypatch.setattr(fire_danger_state, "binary", lambda: tmp_path / "rw_fire_indices")
    monkeypatch.setattr(rustwx, "renderer_env", dict)
    calls = []
    monkeypatch.setattr(fire_danger_state.subprocess, "run", lambda command, **_: calls.append(command))
    fire_danger_state.run(request, land_mask=tmp_path / "mask.nc")
    fire_danger_state.run(request)
    native = [str(tmp_path / "rw_fire_indices"), str(request)]
    assert calls == [[*native, "--land-mask", str(tmp_path / "mask.nc")], native]
