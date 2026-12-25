"""woof soundings --point KOUN draws at Norman instead of refusing the code.

--station knew no stations: an airport or sounding-site code was refused unless the user wrote a station file.
"""
from __future__ import annotations

import json

import pytest

from woof.soundings import STATION_TABLE, known_site, point


def test_an_airport_code_a_sounding_site_and_a_second_name_resolve():
    norman = point("KOUN")
    assert norman["label"] == "KOUN"
    assert (round(norman["lat"], 2), round(norman["lon"], 2)) == (35.25, -97.47)
    assert point("oun")["lat"] == norman["lat"]  # the IATA code, any case
    sonde = point("72357")
    assert (round(sonde["lat"], 1), round(sonde["lon"], 1)) == (35.2, -97.4)
    assert known_site("EGLL") is not None and known_site("LHR") == known_site("EGLL")


def test_the_users_catalogue_comes_first_and_coordinates_are_untouched(tmp_path):
    assert point("KOUN", {"KOUN": [10.0, 20.0]})["lat"] == 10.0
    assert point("NAME=1,2")["lat"] == 1.0
    assert point("35.2,-97.4")["lon"] == -97.4


def test_an_unknown_code_is_refused_with_what_is_accepted():
    with pytest.raises(ValueError, match="ICAO or IATA code"):
        point("QQQQ")


def test_the_table_says_where_it_came_from():
    table = json.loads(STATION_TABLE.read_text(encoding="utf-8"))
    assert {row["terms"] for row in table["sources"]} == {"public domain", "US government data, public domain"}
    assert len(table["stations"]) > 10000
