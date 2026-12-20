"""The gfs_v17 rows for the generated earth2-* sources (woof.hex.gfs_v17_rows.earth2), on a CPU.

THE BREAKAGE THESE PREVENT: through 0.7.12 a gfs_v17 run from any earth2-* source stopped with "the gfs_v17 start has
no row for source earth2-..."; the row now builds the start from the generated init's own file (ERA5's surface and
soil at the inference cycle), and reads ERA5's extra fields at that hour, not at the valid time.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

import test_gfs_v17_row_era5 as era5_case
from woof.hex import gfs_v17_builder as B
from woof.hex.gfs_v17_rows import earth2 as E2

INFERENCE = era5_case.VALID - timedelta(hours=6)
RECEIPT = {"products": [], "generation": {"hex_binding": {"inference_cycle": INFERENCE.replace(tzinfo=None).isoformat(),
                                                          "forecast_lead_hours": 6}}}


def _provide(tmp_path, receipt=RECEIPT):
    met = era5_case.write_met(tmp_path / "MET:2026-11-27_00", era5_case.surface())
    donor = era5_case.write_donor(tmp_path / "gfs.t00z.sfcanl.nc")
    hours, asked = [], []
    fetch = era5_case.fake_extras(asked)

    def fetch_at(valid, names, out):
        hours.append(("extras", valid))
        return fetch(valid, names, out)

    def soil_at(valid):
        hours.append(("soil", valid))
        return era5_case.LAT, era5_case.LON, np.full(era5_case.SHAPE, 2.0)

    ctx = B.Context("earth2-fcn3", receipt, tmp_path / "init.nc", met, era5_case.VALID, tmp_path)
    sf = E2.provide(ctx, fetch_extras=fetch_at, soil_type=soil_at, remap=era5_case.cpu_remap, donor=(donor, 0.0, ""))
    return sf, hours, asked


def test_every_runnable_generated_source_has_the_row_and_era5s_rules():
    table = B.table_rows()
    generated = [sid for sid, entry in table.items() if (entry.get("generation") or {}).get("ic_source") == "era5"]
    assert {"earth2-fcn3", "earth2-sfno", "earth2-aurora"} <= set(generated)
    for sid in generated:
        row = B.row_for(sid, table)
        assert row.provide is E2.provide and row.substitutes == {"tisfc": "skin-over-ice", "icetk": "gfs-donor",
                                                                 "sfcr": "gfs-donor", "soil_liquid": "koren-ck0"}
        assert row.soil_below == "refuse" and row.moisture_scaling == "knots"


def test_a_generated_source_on_another_surface_stops_by_name():
    """WeatherNext 2 starts from ECMWF open data, not ERA5's surface: this file does not serve it."""
    table = B.table_rows()
    others = [sid for sid, entry in table.items() if (entry.get("generation") or {}).get("ic_source", "era5") != "era5"]
    assert "earth2-weathernext2" in others
    for sid in others:
        assert "gfs_v17_start" not in table[sid] and sid not in E2.ROWS
        with pytest.raises(B.SourceRowMissing, match=sid):
            B.row_for(sid, table)


def test_the_extra_fields_come_from_the_surfaces_hour_not_the_valid_time(tmp_path):
    sf, hours, asked = _provide(tmp_path)
    assert hours == [("extras", INFERENCE), ("soil", INFERENCE)]
    assert asked == [["ozone_mass_mixing_ratio", "snow_density", "skin_reservoir_content"]]
    assert sf.soil_bounds_m == E2.era5.ERA5_SOIL_BOUNDS_M
    assert sf.notes[0].startswith("atmosphere: earth2-fcn3's forecast; surface and soil: ERA5's analysis of 2026-11-26 18Z")
    assert not any("same hour" in note for note in sf.notes)
    # the era5 rules hold: the glacier store is left out, sea ice gets GFS's snow, the inland water ERA5's skin
    assert sf.fields["weasd"][0, 0] != 10000.0 and sf.fields["weasd"][3, 0] == pytest.approx(55.0)
    assert sf.fields["tref"][2, 7] == 276.0


def test_a_receipt_without_the_inference_cycle_stops_by_name(tmp_path):
    with pytest.raises(ValueError, match="inference cycle"):
        _provide(tmp_path, receipt={"products": []})
    assert E2.surface_hour(RECEIPT) == INFERENCE


def test_a_plain_global_run_from_a_generated_source_keeps_its_default_and_names_the_way_in():
    from woof.hex.global_door import generated_source, global_default_suite

    assert generated_source("earth2-fcn3") and not generated_source("era5") and not generated_source("gfs")
    args = SimpleNamespace(command="global", forecast_arg=[], physics_row=None, source="earth2-fcn3")
    lines = []
    import builtins
    real_print = builtins.print
    builtins.print = lambda *a, **k: lines.append(" ".join(str(x) for x in a))
    try:
        suite = global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 60000.0})
    finally:
        builtins.print = real_print
    assert suite is None and args.forecast_arg == []
    assert any("generated (earth2) source" in line and "--physics-suite gfs_v17" in line for line in lines)
