"""Row 854 of the 20 Dec 2026 list: a regional map's headline never said where the map was, only ``Region`` or ``Core
zoom`` and a spacing such as ``6.8-3 km``. A regional or zoom view is headlined by its place, a limited-area mesh's
spacing plain and finest first."""
from __future__ import annotations

from woof.hex import places
from woof.hex import products_door as pd


def test_a_headline_names_a_town_a_near_town_a_country_or_the_coordinates():
    assert places.short_name(35.47, -97.52) == "Oklahoma City"
    assert places.short_name(35.9, -97.0).startswith("near ")
    assert places.short_name(25.0, -40.0) == "25N 40W"


def test_core_region_and_context_views_carry_the_place():
    assert pd.place_view_title("refined-core", "Oklahoma City") == "Oklahoma City {spacing}"
    assert pd.place_view_title("refined-context", "Oklahoma City") == "Around Oklahoma City {spacing}"
    assert pd.place_view_title("region", "Freiburg", "3-6.8 km") == "Freiburg 3-6.8 km"
    # the whole globe, a named region and a storm-following core keep their own names
    assert pd.place_view_title("global", "Freiburg") is None
    assert pd.place_view_title("europe", "Freiburg") is None
    assert pd.place_view_title("refined-core", "Freiburg", moving=True) is None
    assert pd.place_view_title("refined-core", None) is None


def test_a_long_place_is_cut_to_whole_words_and_keeps_its_spacing():
    label = pd.place_view_title("refined-context", "near Llanfairpwllgwyngyll Gogledd")
    assert label.endswith("{spacing}") and len(label.replace("{spacing}", "12.5-128 km")) <= 32


def test_the_spacing_is_plain_and_finest_first():
    assert pd.spacing_words(3.0, 6.8) == "3-6.8 km"
    assert pd.spacing_words(3.0, 3.2) == "3.1 km"


def test_a_zoom_run_asked_for_a_place_headlines_its_core_and_context_by_it(monkeypatch, tmp_path):
    """The whole products pass: the converter is asked for the place's headline on the core and context views, and
    the whole globe keeps its own."""
    from test_products_door import _arguments, _histories, _points_stand_in, _stand_in_engines

    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    histories = _histories(tmp_path)
    assert pd.run_products(_arguments(tmp_path, histories, case="placed", requested_point="35.47,-97.52")) == 0
    converts = {c[c.index("--window") + 1].split(":")[0]: c for stage, c in seen if stage == "CONVERT"}
    asked = {window: c[c.index("--grid-label") + 1] for window, c in converts.items() if "--grid-label" in c}
    assert asked == {"mesh": "Oklahoma City {spacing}", "region": "Around Oklahoma City {spacing}",
                     "global-mesh": "Whole globe {spacing}"}


def test_each_separate_fine_region_is_headlined_by_its_own_place():
    fine = [{"lat": 27.8, "lon": -82.7}, {"lat": 49.5, "lon": 5.0, "name": "Lorraine"}]
    labels = pd.region_captions(fine)
    assert labels["refined-core"].startswith("St. Petersburg") and labels["refined-core"].endswith("{spacing}")
    assert labels["refined-core-2"] == "Lorraine {spacing}"
