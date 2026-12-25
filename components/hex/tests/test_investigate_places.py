"""A question about a place is planned on that place, or not at all.

THE BREAKAGE THIS PREVENTS (0.7.13): "why was the storm in Oklahoma too weak?" was planned on whichever low of the globe had the
largest pressure error, with no word that the place was not known.  A question about a track, a front or the timing of something was
answered with a central pressure.
"""
from __future__ import annotations

import pytest

from woof.hex.hillclimb import investigate_plan as P

CASE = {"cycle": "2026-12-15T00"}


@pytest.mark.parametrize("text,name,lat,lon", [
    ("Why was the storm in Oklahoma too weak at 48 h?", "oklahoma", 35.6, -97.5),
    ("why was the low over chicago too deep by day 2?", "chicago", 41.9, -87.6),
    ("why was it too wet in Oklahoma City, Oklahoma at 24 h?", "oklahoma city", 35.5, -97.5),
    ("why did it rain too much in New Mexico by day 1?", "new mexico", 34.4, -106.1),
    ("why did it rain too much in southeast Texas by day 1?", "texas", 31.0, -99.5),
    ("why did it rain too much in northeast Oklahoma by day 1?", "oklahoma", 35.6, -97.5),
    ("why was it so wet in West Virginia at 24 h?", "west virginia", 38.6, -80.6),
    ("why was the low near Warsaw, Poland too deep at 48 h?", "warsaw", 52.2, 21.0),
])
def test_a_named_place_is_where_the_question_is_planned(text, name, lat, lon):
    q = P.parse_question(text, case=CASE)
    assert q["region"]["name"] == name
    assert (q["region"]["circle"]["lat"], q["region"]["circle"]["lon"]) == (lat, lon)
    assert "unknown_place" not in q


@pytest.mark.parametrize("text,name", [
    ("Why was the storm in Springfield too weak at 48 h?", "Springfield"),
    ("why was the low over Lake Baikal too deep by day 3?", "Lake Baikal"),
    ("why was the storm near waco too weak at 48 h?", "waco"),
])
def test_a_place_the_table_does_not_hold_asks_for_a_point(text, name):
    q = P.parse_question(text, case=CASE)
    with pytest.raises(P.PlanError, match=rf"'{name}' is not in the table of places.*--at LAT,LON"):
        P.refuse_a_question_it_would_misread(q)
    placed = P.parse_question(text, {"at": "37.2,-93.3"}, case=CASE)
    P.refuse_a_question_it_would_misread(placed)
    assert placed["region"]["circle"]["lat"] == 37.2


@pytest.mark.parametrize("text", [
    "why did the 60 km run deepen this low 8 hPa too much by day 3?",
    "would an IFS start have caught this?",
    "why was the low in the analysis deeper than in the forecast at 48 h?",
    "why is the deepest low of the run from Monday too deep at hour 72?",
    "what made the pressure fall over the last six hours in the GFS run?",
])
def test_ordinary_words_are_not_taken_for_places(text):
    q = P.parse_question(text, case=CASE)
    assert "unknown_place" not in q and "unmeasured" not in q
    P.refuse_a_question_it_would_misread(q)


@pytest.mark.parametrize("text,asks", [
    ("why did the low track too far north by day 3?", "a storm's track"),
    ("why did the hurricane track miss Florida?", "a storm's track"),
    ("why was the cold front over Texas in the wrong place at 24 h?", "a front"),
    ("why did the storm reach Boston too early at 48 h?", "when something happens"),
    ("why did the rain arrive six hours late in Kansas?", "when something happens"),
])
def test_a_track_a_front_or_a_timing_question_is_refused_by_name(text, asks):
    q = P.parse_question(text, case=CASE)
    assert q["unmeasured"]["asks"] == asks
    with pytest.raises(P.PlanError, match="no measure of this release describes that"):
        P.refuse_a_question_it_would_misread(q)
    # A measure given by name is the asker's own choice.
    P.refuse_a_question_it_would_misread(P.parse_question(text, {"measure": "low_depth", "at": "40,-90"}, case=CASE))


def test_the_command_refuses_before_it_plans(tmp_path):
    from woof.hex.hillclimb import investigate as I
    session = I.Session(tmp_path)
    for text in ("Why was the storm in Springfield too weak at 48 h?", "why did the low track too far north by day 3?"):
        with pytest.raises(P.PlanError, match="Not planned"):
            I.plan_question(session, text)
    assert not list(tmp_path.rglob("plan.json"))


def test_every_place_is_on_the_globe_and_named_once():
    names = [name for row in P.places() for name in row["names"]]
    assert len(names) == len(set(names)) and all(name == name.lower() for name in names)
    for row in P.places():
        assert -90 <= row["lat"] <= 90 and -180 <= row["lon"] <= 180 and 200 <= row["radius_km"] <= 3000, row
    states = {"oklahoma", "kansas", "ohio", "georgia", "maine", "wyoming", "hawaii", "west virginia", "new jersey"}
    assert states <= set(names) and {"chicago", "miami", "seattle", "denver"} <= set(names)
