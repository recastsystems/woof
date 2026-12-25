"""Row 750 of the 20 Dec 2026 list: the products page was titled by its folder (``x1.40962-2026121612``) and listed
about 50 buttons by the renderer's names (``var_wrf_sst``) in one column. It is headed by place, spacing and start, and
each map is called by what it shows, its button in a group."""
from __future__ import annotations

import json
import re

from woof.hex import map_titles
from woof.hex import products_door as pd

START = "2026-12-16_12:00:00"


def tree(case, view, products):
    for product in products:
        for lead in ("f000", "f003"):
            png = case / view / product / "2026-12-16" / f"hex121km_{view}_{product}_{lead}.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            png.write_bytes(b"png")


def test_maps_are_called_by_what_they_show():
    assert map_titles.title("var_wrf_sst") == "Sea surface temperature"
    assert map_titles.title("500mb_absolute_vorticity_height_winds") == "500 hPa absolute vorticity, height and wind"
    assert map_titles.title("250mb_height_winds") == "250 hPa height and wind"
    assert map_titles.title("2m_temp_0_24h_max") == "2 m temperature, highest over hours 0-24"
    assert map_titles.title("10m_wind_1h_max") == "10 m wind, highest over 1 h"
    assert map_titles.title("uh_2to5km_run_max") == "2-5 km updraft helicity, highest of the run"
    assert map_titles.title("qpf_6h") == "6 h precipitation"
    assert map_titles.title("composite_reflectivity_uh0to1km") == "Composite reflectivity and 0-1 km updraft helicity"
    assert map_titles.title("total_qpf/west") == "Total precipitation (west)"
    assert map_titles.group("var_wrf_sst") == "Surface" and map_titles.group("sbcape") == "Storms"
    assert map_titles.group("500mb_height_winds") == "Upper air"
    assert map_titles.group("qpf_1h") == "Highs, lows and run totals"


def test_every_map_the_door_draws_has_words_and_a_group():
    slugs = set(pd.REGIONAL_PRODUCTS) | set(pd.WINDOWED_PRODUCTS) | set(pd.SNOWFALL_TOTALS) | set(pd.REPLACED_PRODUCTS)
    for slug in slugs:
        text = map_titles.title(slug.replace(":", "_"))
        assert "_" not in text and "mb" not in text.split() and not text[:1].islower(), (slug, text)
        assert map_titles.group(slug) in map_titles.group_order()


def test_the_page_is_headed_by_place_spacing_and_start(tmp_path, monkeypatch):
    case = tmp_path / "x1.40962-2026121612"
    tree(case, "global", ("var_wrf_sst", "2m_temperature_10m_winds", "500mb_absolute_vorticity_height_winds"))
    tree(case, "refined-core", ("sbcape",))
    monkeypatch.setattr(pd, "mesh_cell_spacing_km", lambda mesh: [3.0] * 50 + [40.0] * 900 + [96.0] * 50)
    views = [{"view": "global", "refusal": None},
             {"view": "refined-core", "refusal": None,
              "window_spec": {"kind": "lambert", "centre_lat": 35.47, "centre_lon": -97.52, "dx_metres": 3000,
                              "nx": 200, "ny": 200}}]
    title = pd.index_title("mesh.nc", views, START)
    assert title == "Oklahoma City, Oklahoma \u00b7 3-96 km \u00b7 run start 2026-12-16 12:00 UTC"
    assert pd.index_title("mesh.nc", views, START, requested=(48.0, 7.85)).startswith("Freiburg")
    page = pd.write_index(case, case.name, START, title=title).read_text(encoding="utf-8")
    assert f"<title>{title}</title>" in page and "<h1>x1.40962" not in page
    titles = json.loads(re.search(r"const TITLES = (.*);\n", page).group(1))
    assert titles["var_wrf_sst"] == ["Sea surface temperature", "Surface"]
    views_named = json.loads(re.search(r"const VIEWS = (.*);\n", page).group(1))
    assert views_named == {"global": "Whole globe", "refined-core": "Core zoom"}
    # the buttons show the words; the renderer's name is only the tooltip
    assert "b.textContent = named(name)" in page and "b.title = name" in page


def test_a_uniform_globe_is_one_spacing_and_the_whole_globe(monkeypatch):
    monkeypatch.setattr(pd, "mesh_cell_spacing_km", lambda mesh: [118.0] * 500 + [128.0] * 500)
    assert pd.index_title("mesh.nc", [{"view": "global"}], START) == (
        "Whole globe \u00b7 123 km \u00b7 run start 2026-12-16 12:00 UTC")
