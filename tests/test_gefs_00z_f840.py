"""A 00Z GEFS start reaches f840; the 06, 12 and 18Z cycles still stop at f384 (woof.domain_wizard).

The breakage this holds shut (10 Dec 2026, gpuwm 3.0.14): NCEP runs the 00Z GEFS cycle on to f840 (6-hourly past
f240, posted on AWS noaa-gefs-pds about a day after the cycle), and 3.0.14's GEFS row stopped every cycle at f384,
so a 00Z window past f384 was refused by the domain wizard and --recipe before any download.
"""
from __future__ import annotations

from woof import domain_wizard as wizard
from woof.source_adapters import get_source_adapter


def test_the_gefs_row_declares_the_00z_reach():
    assert get_source_adapter("gefs").max_forecast_hour == 840


def test_a_00z_window_past_f384_is_accepted_and_a_06z_one_refused_naming_f384():
    assert wizard.forecast_start_hour_refusal("gefs", 480, 48, cycle="2026-12-08T00") is None
    refusal = wizard.forecast_start_hour_refusal("gefs", 360, 48, cycle="2026-12-08T06")
    assert refusal is not None and "384" in refusal
    assert wizard.forecast_start_hour_refusal("gefs", 336, 48, cycle="2026-12-08T06") is None
