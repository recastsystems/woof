"""``woof domain --cycle latest`` with no source runs on current weather.

2026-12-20: it read ERA5, whose newest cycle was 2026-12-15T00Z, on a 12 km
grid 6000 km wide, with no word that the weather was six days old.
"""
from datetime import datetime
import json
import tomllib

import pytest

from woof import fetch
from woof.cli import main as cli_main

ERA5_NEWEST = datetime(2026, 12, 14, 12)
NOW = {"hrrr": datetime(2026, 12, 20, 12), "gfs": datetime(2026, 12, 20, 12), "era5": ERA5_NEWEST}


@pytest.fixture(params=["key", "no key"], autouse=True)
def cds_key(request, tmp_path, monkeypatch):
    """The answer is the same with a Copernicus key and without one."""
    for name in ("CDSAPI_KEY", "CDSAPI_URL", "CDSAPI_RC"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    if request.param == "key":
        (home / fetch.CDSAPIRC_NAME).write_text("url: x\nkey: y\n")
    monkeypatch.setattr(fetch.Path, "home", staticmethod(lambda: home))
    asked = []

    def resolve(source, last_hour, **selection):
        asked.append((source, last_hour))
        return NOW[source]

    monkeypatch.setattr(fetch, "resolve_latest_cycle", resolve)
    return asked


def _bare(tmp_path, capsys, *flags, place="--point=39.0,-96.0", cycle="latest"):
    out = tmp_path / "area.toml"
    rc = cli_main(["domain", place, "--card", "24gb", "--cycle", cycle, "--out", str(out), *flags])
    said = capsys.readouterr()
    config = tomllib.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return rc, config, said.out + said.err


def _root_km(config):
    return config["domain"][0]["dx"] / 1000.0


@pytest.mark.parametrize("point, source", [
    ("39.0,-96.0", "hrrr"), ("47.6,-122.3", "hrrr"),
    ("51.5,-0.1", "gfs"), ("14.6,121.0", "gfs"), ("61.2,-149.9", "gfs"), ("-33.9,151.2", "gfs")])
def test_latest_runs_on_hrrr_inside_its_area_and_gfs_elsewhere_at_3_km(tmp_path, capsys, point, source):
    rc, config, said = _bare(tmp_path, capsys, place=f"--point={point}")
    assert rc == 0, said
    assert config["fetch"]["source"] == source and config["fetch"]["cycle"] == "2026-12-20T12"
    assert _root_km(config) == 3.0 and len(config["domain"]) == 1
    assert f"source: {source.upper()}, because --cycle latest asks for current weather" in said


def test_a_window_past_hrrrs_two_days_runs_on_gfs(tmp_path, capsys):
    rc, config, said = _bare(tmp_path, capsys, "--hours", "72")
    assert rc == 0, said
    assert config["fetch"]["source"] == "gfs"


def test_a_date_era5_has_not_published_runs_on_a_forecast_and_a_held_one_on_era5(tmp_path, capsys):
    rc, config, said = _bare(tmp_path, capsys, cycle="2026-12-19T12")
    assert rc == 0 and config["fetch"]["source"] == "hrrr"
    assert "ERA5 for 2026-12-19T12Z" in said and "2026-12-14T12Z" in said
    # 15Z HRRR reaches 18 h: a longer window is not offered on it.
    from woof.domain_wizard import current_forecast_source
    from types import SimpleNamespace
    ask = dict(point="39.0,-96.0", polygon=None, point_extent_km=None, forecast_start_hour=None)
    assert current_forecast_source(SimpleNamespace(cycle="2026-12-19T15", hours=18, **ask)) == "hrrr"
    assert current_forecast_source(SimpleNamespace(cycle="2026-12-19T15", hours=24, **ask)) == "gfs"
    rc, config, said = _bare(tmp_path, capsys, cycle="1999-05-03T12")
    assert rc == 0 and config["fetch"]["source"] == "era5" and _root_km(config) == 12.0
    assert "asks for current weather" not in said and "not published yet" not in said


def test_naming_era5_or_one_of_its_own_arguments_keeps_it(tmp_path, capsys):
    rc, config, _ = _bare(tmp_path, capsys, "--source", "era5")
    assert rc == 0 and config["fetch"]["source"] == "era5" and _root_km(config) == 12.0
    rc, config, _ = _bare(tmp_path, capsys, "--era5-provider", "arco")
    assert rc == 0 and config["fetch"]["source"] == "era5"


def test_a_named_grid_is_kept(tmp_path, capsys):
    rc, config, _ = _bare(tmp_path, capsys, "--ladder", "12-3")
    assert rc == 0 and config["fetch"]["source"] == "hrrr"
    assert _root_km(config) == 12.0 and len(config["domain"]) == 2


def _box(tmp_path, west, south, east, north):
    path = tmp_path / "box.geojson"
    path.write_text(json.dumps({"type": "Polygon", "coordinates": [[
        [west, south], [east, south], [east, north], [west, north], [west, south]]]}))
    return ["--polygon", str(path)]


def test_a_drawing_too_big_for_3_km_on_the_card_runs_at_12_km(tmp_path, capsys):
    out = tmp_path / "drawn.toml"
    for corners, km in (((-99, 37, -96, 39), 3.0), ((-118, 29, -80, 46), 12.0)):
        rc = cli_main(["domain", *_box(tmp_path, *corners), "--card", "24gb",
                       "--cycle", "latest", "--out", str(out)])
        said = capsys.readouterr().out
        assert rc == 0, said
        config = tomllib.loads(out.read_text(encoding="utf-8"))
        assert config["fetch"]["source"] == "hrrr" and _root_km(config) == km
        assert ("grid: 12 km, because this polygon at 3 km does not fit the card" in said) == (km == 12.0)


def test_a_drawing_that_leaves_hrrrs_area_runs_on_gfs(tmp_path, capsys):
    out = tmp_path / "drawn.toml"
    rc = cli_main(["domain", *_box(tmp_path, -90, 45, -75, 58), "--card", "24gb",
                   "--cycle", "latest", "--out", str(out)])
    assert rc == 0, capsys.readouterr().out
    assert tomllib.loads(out.read_text(encoding="utf-8"))["fetch"]["source"] == "gfs"
