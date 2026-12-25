"""The lists that say which maps a forecast file can draw agree with the renderer.

The manual, the terminal app's record and every preset said a gust, visibility, precipitation type or heat index could
not be mapped while ``woof render`` drew all four.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from woof import rustwx, tui_products
from tools.battery import record_lane_products as lane

ROOT = Path(__file__).resolve().parents[1]
DRAWN = ("10m_wind_gusts", "visibility", "precipitation_type", "heat_index_2m")


def _renderer_ready() -> bool:
    from woof.render import renderer_refusal

    renderer = rustwx.find_renderer()
    return renderer is not None and renderer_refusal(renderer) is None


@pytest.mark.skipif(not _renderer_ready(), reason="this checkout's renderer is not built")
def test_every_list_agrees_with_the_renderer():
    local = lane.renderer_list()
    names = {row["name"] for row in local["products"]}
    assert set(DRAWN) <= names
    record = tui_products.lane_capabilities()
    assert lane.problems(local, record, tui_products.presets()["presets"]) == []
    text = (ROOT / lane.MANUAL).read_text(encoding="utf-8")
    assert lane.split_manual(text)[1] == lane.manual_block(local, record), (
        "run python -m tools.battery.record_lane_products")


def test_no_list_says_a_drawn_map_cannot_be_drawn():
    unavailable = tui_products.lane_capabilities()["unavailable"]
    assert not set(DRAWN) & set(unavailable)
    for page in ("CLI-USER-MANUAL.md", "TUI-USER-MANUAL.md", "RESEARCH-WORKSPACES.md"):
        text = (ROOT / "docs/public" / page).read_text(encoding="utf-8")
        for stale in ("Gusts, visibility, precipitation-type categories, DCAPE", "does not provide gust magnitude",
                      "It is not a gust diagnostic", "Precipitation-type categories are not supplied",
                      "Heat index is not calculated"):
            assert stale not in text, (page, stale)


def test_the_check_names_each_disagreement():
    local = {"products": [{"name": "10m_wind_gusts", "minimum_hour": 0}, {"name": "qpf_6h", "minimum_hour": 6}],
             "unavailable": {}}
    record = {"unavailable": {"10m_wind_gusts": "no", "dcape": "no"}, "products": {"qpf_6h": {}, "gone": {}}}
    found = lane.problems(local, record, [{"id": "wind", "products": ["10m_wind_gusts", "var:wrf_snow", "lost"]}])
    assert found == ["10m_wind_gusts is recorded as not drawn, and the renderer draws it",
                     "gone is recorded as drawn, and the renderer does not draw it",
                     "the wind preset asks for lost, and the renderer does not draw it"]


@pytest.mark.parametrize("preset", ["general", "tornado", "hurricane", "snow", "wind", "fire", "coastal"])
def test_the_presets_that_are_about_wind_ask_for_gusts(preset):
    row = next(row for row in tui_products.presets()["presets"] if row["id"] == preset)
    assert "10m_wind_gusts" in row["products"]
