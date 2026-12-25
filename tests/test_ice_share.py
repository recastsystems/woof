"""A start whose source says only that there is ice takes the share and the thickness of the ice from an analysis."""
from datetime import datetime
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

from woof import numerics
from woof.ingest import ice_share
from woof.ingest.horiz import HorizontalSnapshot

START = datetime(2025, 2, 15, 13)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")


def analysis():
    """Ice of 0.8 and 0.5 m north of 47 N, open water south of it, on a one degree globe."""
    share, thick = np.zeros((181, 360)), np.zeros((181, 360))
    share[:44], thick[:44] = 0.8, 0.5
    return share, thick


def start():
    """Six cells in a row at 60 W: sea ice at 50 and 48 N, a lake with ice, land, open sea, and sea ice far from any."""
    lat = np.array([[50.0, 48.0, 48.0, 48.0, 48.0, 30.0]])
    grid = SimpleNamespace(latlon_mass=lambda: (lat, np.full(lat.shape, -60.0)))
    met = HorizontalSnapshot(valid_time=START, levels_hpa=np.array([1000.0]), fields={
        "XICE": np.array([[1, 1, 1, 0, 0, 1]], dtype=np.float32),
        "SKINTEMP": np.full(lat.shape, 251.4, dtype=np.float32)})
    lake, land = np.zeros(lat.shape, bool), np.zeros(lat.shape, bool)
    lake[0, 2] = land[0, 3] = True
    return met, grid, lake, land


def run(monkeypatch, scheme=3, fractional=1, reader=None, receipt=None):
    met, grid, lake, land = start()
    monkeypatch.setattr(ice_share, "read", reader or (lambda row, when, root: analysis()))
    cfg = SimpleNamespace(fractional_seaice=fractional, sf_surface_physics=scheme)
    return met, ice_share.given(met, grid, cfg, source=ice_share.HRRR_NATIVE, lake=lake, land=land, receipt=receipt)


def test_sea_ice_starts_with_the_water_between_the_floes(monkeypatch):
    receipt = {}
    met, new = run(monkeypatch, receipt=receipt)
    np.testing.assert_allclose(new.fields["XICE"], [[0.8, 0.8, 1, 0, 0, 1]], rtol=1e-6)
    np.testing.assert_allclose(new.fields["ICETK"], [[0.5, 0.5, 0, 0, 0, 0]], rtol=1e-6)
    np.testing.assert_array_equal(new.fields["SKINTEMP"], met.fields["SKINTEMP"])    # RUC's start mixes the two itself
    assert receipt["sea_ice_share"]["valid_time"] == "2025-02-15T12:00:00Z"
    assert receipt["sea_ice_share"]["cells_with_ice_in_the_analysis"] == 2
    assert receipt["sea_ice_share"]["mean_share"] == 0.8                             # of the cells that took one


def test_the_note_counts_only_the_cells_that_took_the_analysis(monkeypatch, capsys):
    """15 March 2025, Chignecto Bay: 37 of 262 sea cells kept HRRR's whole cover, and the note said that all took GFS's."""
    monkeypatch.setattr(ice_share, "_SAID", set())
    run(monkeypatch)
    said = capsys.readouterr().err
    assert "2 of 3 sea cells take the GFS analysis of 2025-02-15 12Z: ice on 80 % of a cell on average, 0.50 m thick" in said
    assert "1 with no ice near them there keep the source's whole cover" in said


def test_the_ice_under_a_mixed_skin_keeps_its_own_temperature(monkeypatch):
    met, new = run(monkeypatch, scheme=4)
    part, skin = new.fields["XICE"][0, 0], new.fields["SKINTEMP"][0, 0]
    assert (skin - (1 - part) * 271.4) / part == pytest.approx(251.4, abs=1e-3)      # as the surface physics parts them
    np.testing.assert_array_equal(new.fields["SKINTEMP"][0, 2:], met.fields["SKINTEMP"][0, 2:])


def test_without_the_share_only_the_thickness_is_taken(monkeypatch):
    met, new = run(monkeypatch, fractional=0)
    np.testing.assert_array_equal(new.fields["XICE"], met.fields["XICE"])
    assert new.fields["ICETK"][0, 0] == pytest.approx(0.5)


def test_the_edge_of_the_ice_is_the_sources(monkeypatch):
    share, thick = analysis()
    part, depth, near = ice_share.onto(share, thick, np.array([47.0, 46.4, 45.4, 44.9]), np.full(4, -60.3))
    np.testing.assert_allclose(part[:3], 0.8)       # water beside the ice does not thin it
    np.testing.assert_allclose(depth[:3], 0.5)
    np.testing.assert_array_equal(near, [True, True, True, False])


def test_no_analysis_keeps_the_sources_ice_and_says_so(monkeypatch, capsys):
    tried = []

    def broken(row, when, root):
        tried.append(when.hour)
        raise OSError("no network")
    met, new = run(monkeypatch, reader=broken)
    assert new is met and tried == [12, 6, 0, 18, 12]
    assert "their share of ice was not read" in capsys.readouterr().err


@pytest.mark.parametrize("older", [False, True])
def test_without_a_network_the_start_waits_once(monkeypatch, tmp_path, older):
    """A refused connection costs the download's 30 s of retries: five analyses held a start two and a half minutes."""
    tried = []

    def refused(row, when, root):
        tried.append(when.hour)
        if when.hour == 0:                                      # the one that is kept from an earlier start
            return analysis()
        raise URLError("connection refused")
    if older:
        folder = tmp_path / ice_share.row_for(ice_share.HRRR_NATIVE)["id"] / "2025021500"
        folder.mkdir(parents=True)
        (folder / "ice.grib2").write_bytes(b"GRIB....7777")
    monkeypatch.setenv("WOOF_LAND_STATE_CACHE", str(tmp_path))
    met, new = run(monkeypatch, reader=refused)
    assert tried == ([12, 0] if older else [12])
    assert (new is met) is not older


def test_an_analysis_the_server_does_not_hold_gives_way_to_the_one_before(monkeypatch, tmp_path):
    tried = []

    def missing(row, when, root):
        tried.append(when.hour)
        if when.hour == 6:
            return analysis()
        raise HTTPError("https://example.invalid", 404, "Not Found", None, None)
    monkeypatch.setenv("WOOF_LAND_STATE_CACHE", str(tmp_path))
    met, new = run(monkeypatch, reader=missing)
    assert tried == [12, 6] and new is not met


@pytest.mark.parametrize("change", ["strict", "wrf_compat", "gfs", "no sea ice"])
def test_what_keeps_its_own_ice(monkeypatch, change):
    met, grid, lake, land = start()
    monkeypatch.setattr(ice_share, "read", lambda *_: pytest.fail("fetched"))
    if change == "strict":
        monkeypatch.setattr(numerics, "_mode", "strict")
    lake = np.ones(lake.shape, bool) if change == "no sea ice" else lake
    cfg = SimpleNamespace(fractional_seaice=1, sf_surface_physics=3)
    assert ice_share.given(met, grid, cfg, source="ncep-gfs" if change == "gfs" else ice_share.HRRR_NATIVE, lake=lake, land=land,
                           policy="wrf_compat" if change == "wrf_compat" else None) is met


def test_the_table_names_mappings_that_exist():
    """HRRR's native, pressure and Alaska files all hold 0 and 1; a renamed mapping would lose its share silently."""
    import json
    from importlib.resources import files
    names = {json.loads(path.read_text(encoding="utf-8"))["name"] for path in (files("woof") / "authorities").iterdir()
             if path.name.endswith(".mapping.json")}
    for row in ice_share.load_rows():
        assert set(row["for_sources"]) <= names
        assert all(ice_share.row_for(name) is row or ice_share.row_for(name)["id"] == row["id"] for name in row["for_sources"])
