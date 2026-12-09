"""The gfs_v17 start from DWD ICON global (woof/hex/gfs_v17_rows/icon.py): one test per mapping rule, on a CPU."""
from datetime import datetime, timezone

import numpy as np
import pytest

from woof.hex import gfs_v17_builder as B
from woof.hex.gfs_v17_rows import icon as I
from test_gfs_v17_builder import cpu_remap, write_donor

TERRA_LAYERS = ((0.0, 0.01), (0.01, 0.03), (0.03, 0.09), (0.09, 0.27), (0.27, 0.81), (0.81, 2.43), (2.43, 7.29),
                (7.29, 21.87))
SUFFIXES = ("001", "002", "006", "018", "054", "162", "486", "999")


def test_a_start_from_icon_reaches_the_builder_instead_of_stopping():
    # before this row, a gfs_v17 start from icon stopped with "no row for source 'icon' yet"
    row = B.row_for("icon")
    assert not row.passthrough and row.provide is I.provide
    assert row.moisture_scaling == "knots" and row.soil_below == "refuse"
    assert row.substitutes == {"tref": "skin-over-water", "tisfc": "skin-over-ice", "icetk": "gfs-donor",
                               "cnwat": "gfs-donor", "sfcr": "gfs-donor", "soil_liquid": "koren-ck0",
                               "ozone": "ozone-climatology"}


def test_terra_layers_come_from_the_icon_object_and_name_the_decoded_records():
    assert I.soil_layers() == TERRA_LAYERS
    assert tuple(I.layer_suffix(a, b) for a, b in TERRA_LAYERS) == SUFFIXES
    # TERRA reaches 21.87 m, so GFS's 1-2 m layer is covered without any rule for depth below the source
    w, donor = B.soil_layer_weights(TERRA_LAYERS, below="refuse")
    assert np.allclose(w.sum(axis=1), 1.0) and not donor.any()
    assert np.isclose(w[3, 5], 1.0)          # GFS 1.0-2.0 m sits wholly in TERRA's 0.81-2.43 m layer


def test_the_icon_object_fetches_and_decodes_icons_own_soil_type():
    row = B.table_rows()["icon"]
    soiltyp = [p for p in row["products"] if p.get("id") == "soiltyp"]
    assert len(soiltyp) == 1 and soiltyp[0]["remap"] == {"selector": "2,3,196,1,0,255,0", "method": "nearest"}
    assert "/p/SOILTYP/" in soiltyp[0]["url"]
    from woof.hex.init_sources import resolve_vtable
    lines = [line for line in resolve_vtable(row).read_text().splitlines() if f"| {I.SOIL_TYPE_FIELD} " in line]
    assert len(lines) == 1 and [c.strip() for c in lines[0].split("|")[7:11]] == ["2", "3", "196", "1"]


def test_two_metre_humidity_from_relative_humidity_temperature_and_pressure():
    q = I.specific_humidity(100.0, 293.15, 100000.0)
    assert np.isclose(q, 0.622 * 2337.0 / (100000.0 - 0.378 * 2337.0), rtol=2e-3)   # es(20 C) = 23.37 hPa
    assert np.isclose(I.specific_humidity(50.0, 293.15, 100000.0), q / 2, rtol=1e-2)
    assert I.specific_humidity(0.0, 250.0, 70000.0) == 0.0


def test_soil_knots_follow_terra_soil_type_and_ice_and_rock_have_none():
    knots = I.soil_knots(np.array([[5.0, 8.0, 1.0, 2.0, 9.0]]))
    assert np.allclose(knots[0, 0], [0.0, 0.110, 0.340, 0.455]) and np.allclose(knots[0, 1], [0.0, 0.265, 0.763, 0.863])
    assert np.isnan(knots[0, 2:]).all()
    for values in I.TERRA_KNOTS.values():
        assert values[0] == 0.0 and np.all(np.diff(values) > 0) and values[3] <= 1.0


def _icon_met(tmp_path, soil_type, land, water=0.3, seaice=None, receipt=None, snow=None, dlon=90.0, skin=None):
    """A decoded ICON file as the init writes it: surface records, 2 m TT/RH/PSFC, TERRA soil, ICONSOIL."""
    shape = land.shape
    records = [("LANDSEA", land), ("SKINTEMP", np.full(shape, 271.0) if skin is None else skin),
               ("SEAICE", np.zeros(shape) if seaice is None else seaice),
               ("SNOW", np.full(shape, 20.0) if snow is None else snow),
               ("SNOWH", np.full(shape, 0.1) if snow is None else snow / 200.0), ("SOILHGT", np.full(shape, 150.0)),
               ("TT", np.full(shape, 274.0)), ("RH", np.full(shape, 80.0)), ("PSFC", np.full(shape, 98000.0)),
               (I.SOIL_TYPE_FIELD, soil_type)]
    for k, suffix in enumerate(SUFFIXES):
        # decoded soil is 0 over water, and ICON's ice and rock hold no water
        records.append((f"SOILT{suffix}", np.where(land >= 0.5, 270.0 + k, 0.0)))
        records.append((f"SOILM{suffix}", np.where((land >= 0.5) & (soil_type > 2), water, 0.0)))
    path = tmp_path / "MET"
    with open(path, "wb") as out:
        for i, (name, slab) in enumerate(records):
            one = B.write_met(tmp_path / f"r{i}", name, "x", "x", "2026-12-04_00:00:00", [200100.0],
                              60.0, -60.0, 0.0, dlon, np.asarray(slab, float)[None])   # lat0, dlat, lon0, dlon
            out.write(one.read_bytes())
    return B.Context("icon", receipt or {}, tmp_path / "init.nc", path, datetime(2026, 12, 4, tzinfo=timezone.utc),
                     tmp_path)


def test_provide_hands_over_icon_state_with_water_and_soilless_points_missing(tmp_path):
    land = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0]])
    soil_type = np.array([[5.0, 1.0, 9.0, 9.0], [7.0, 9.0, 9.0, 10.0], [2.0, 8.0, 9.0, 3.0]])
    sf = I.provide(_icon_met(tmp_path, soil_type, land))
    sf.check()
    assert sorted(sf.fields) == ["icec", "orog", "snod", "spfh2m", "tmp2m", "tmpsfc", "weasd"]
    assert np.allclose(sf.fields["tmp2m"], 274.0)
    # W_SNOW as published on land, except on ICON's glacier (type 1), whose snow is the ice sheet; open water has none
    assert np.isnan(sf.fields["weasd"][0, 1]) and np.isclose(np.nansum(sf.fields["weasd"]), 20.0 * 5)
    assert sf.soil_bounds_m == TERRA_LAYERS and sf.ozone is None
    assert np.isnan(sf.soil_temperature[:, 0, 2]).all() and np.isnan(sf.soil_moisture[:, 1, 1]).all()   # water
    # ice (type 1) and rock (type 2) keep their temperature but hand over no moisture and no knots
    assert np.isclose(sf.soil_temperature[0, 0, 1], 270.0) and np.isnan(sf.soil_moisture[:, 0, 1]).all()
    assert np.isnan(sf.soil_moisture[:, 2, 0]).all() and np.isnan(sf.soil_knots[2, 0]).all()
    assert np.allclose(sf.soil_moisture[:, 0, 0], 0.3) and np.allclose(sf.soil_knots[1, 0], I.TERRA_KNOTS[7])
    assert any("ice and rock" in note for note in sf.notes)


def test_glacier_snow_is_left_out_so_nearby_land_takes_seasonal_snow(tmp_path):
    land = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0]])
    soil_type = np.array([[1.0, 5.0, 9.0, 9.0], [5.0, 9.0, 9.0, 9.0], [5.0, 5.0, 9.0, 5.0]])
    sf = I.provide(_icon_met(tmp_path, soil_type, land))
    # ICON's glacier (soil type 1) holds the ice sheet as snow: missing, so the remap uses real seasonal snow
    assert np.isnan(sf.fields["weasd"][0, 0]) and np.isnan(sf.fields["snod"][0, 0])
    assert np.isclose(sf.fields["weasd"][0, 1], 20.0) and any("glacier snow" in note for note in sf.notes)


def test_ice_sheet_snow_beside_ice_type_land_is_left_out_but_seasonal_snow_is_kept(tmp_path):
    # a 60 degree grid: 1 degree of margin reaches one step, in longitude across the date line but not over a pole
    land = np.ones((3, 6))
    soil_type = np.full((3, 6), 5.0)
    soil_type[0, 0] = 1.0                                  # ICON ice at 60 N, 0 E
    snow = np.full((3, 6), 100.0)
    snow[0, 1] = snow[0, 5] = snow[1, 0] = 800.0           # beside the ice (east, west across 360, south): the store
    snow[1, 1] = 500.0                                     # beside the ice but under GFS's land ceiling: seasonal
    snow[0, 3] = snow[2, 0] = 800.0                        # deep, but away from ice: kept
    sf = I.provide(_icon_met(tmp_path, soil_type, land, snow=snow, dlon=60.0))
    w = sf.fields["weasd"]
    for j, i in ((0, 1), (0, 5), (1, 0)):
        assert np.isnan(w[j, i]) and np.isnan(sf.fields["snod"][j, i])
    assert np.isclose(w[1, 1], 500.0) and np.isclose(w[0, 3], 800.0) and np.isclose(w[2, 0], 800.0)
    assert np.isclose(w[1, 2], 100.0) and np.isnan(w[0, 0])
    assert any("at the margin" in note and "on 3 source land points" in note for note in sf.notes)


def test_snow_on_land_with_its_skin_above_freezing_comes_from_the_nearest_gfs_land_point(tmp_path):
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    gland = np.ones((3, 4), np.float32)
    donor = tmp_path / "gfs.t00z.sfcanl.nc"
    gsnow = np.arange(12, dtype=float).reshape(3, 4)          # GFS's own snow, different at every point
    write_donor(donor, lat, lon, gland, {"weasd": gsnow, "snod": gsnow / 250.0})
    land = np.ones((3, 4))
    snow = np.full((3, 4), 6.0)
    snow[1, 1] = 0.0
    skin = np.full((3, 4), 271.0)
    skin[2, 1] = 288.0          # thin snow beside warm bare soil (the summer Andes): part snow-covered
    skin[1, 1] = 288.0          # warm and snow-free: nothing to replace
    skin[0, 3] = 273.15         # a melting snowpack at freezing is whole: kept
    ctx = _icon_met(tmp_path, np.full((3, 4), 5.0), land, snow=snow, skin=skin,
                    receipt={"products": [{"file": str(donor)}]})
    sf = I.provide(ctx)
    w = sf.fields["weasd"]
    assert np.isclose(w[2, 1], gsnow[2, 1]) and np.isclose(sf.fields["snod"][2, 1], gsnow[2, 1] / 250.0)
    assert w[1, 1] == 0.0 and np.isclose(w[0, 3], 6.0) and np.isclose(w[0, 0], 6.0)
    assert any("skin above freezing" in note and "1 source land points" in note for note in sf.notes)


def test_open_water_holds_no_snow(tmp_path):
    land = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0]])
    soil_type = np.where(land >= 0.5, 5.0, 9.0)
    snow = np.full((3, 4), 900.0)            # ICON's coastal water points carry their land tile's (glacier) snow
    snow[:, 0] = 30.0
    sf = I.provide(_icon_met(tmp_path, soil_type, land, snow=snow))
    water = land < 0.5
    assert (sf.fields["weasd"][water] == 0.0).all() and (sf.fields["snod"][water] == 0.0).all()
    assert np.isclose(sf.fields["weasd"][0, 0], 30.0) and np.isclose(sf.fields["weasd"][2, 1], 900.0)
    assert any("open water holds no snow" in note and "on 7 open-water points" in note for note in sf.notes)


def test_snow_on_sea_ice_comes_from_the_nearest_gfs_ice_point(tmp_path):
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    gland = np.array([[1, 2, 2, 0], [1, 0, 0, 0], [1, 0, 0, 0]], np.float32)
    donor = tmp_path / "gfs.t00z.sfcanl.nc"
    write_donor(donor, lat, lon, gland, {"weasd": np.where(gland == 2, np.array([[0, 30.0, 50.0, 0]] * 3), 0.0),
                                         "snod": np.where(gland == 2, 0.3, 0.0)})
    land = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    soil_type = np.where(land >= 0.5, 5.0, 9.0)
    # ICON's ice at 60 N, 180 E and 270 E, with the near-zero snow of a model whose sea ice carries none
    seaice = np.array([[0.0, 0.0, 0.9, 0.9], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    ctx = _icon_met(tmp_path, soil_type, land, seaice=seaice, receipt={"products": [{"file": str(donor)}]})
    sf = I.provide(ctx)
    assert np.isclose(sf.fields["weasd"][0, 2], 50.0) and np.isclose(sf.fields["weasd"][0, 3], 50.0)
    assert np.isclose(sf.fields["snod"][0, 2], 0.3) and sf.fields["weasd"][1, 2] == 0.0   # open water
    assert any("snow on sea ice <- gfs-donor" in note for note in sf.notes)


def test_the_donor_scales_terra_moisture_to_noahmp_and_skips_rock(tmp_path):
    from netCDF4 import Dataset
    # one GFS land row, then water: GFS point 0 sits on ICON loam, point 1 on ICON rock
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    gland = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], np.float32)
    donor = tmp_path / "gfs.t00z.sfcanl.nc"
    write_donor(donor, lat, lon, gland, {"sotyp": np.where(gland == 1, 1.0, 0.0), "tref": np.full(gland.shape, 280.0),
                                          "tisfc": np.full(gland.shape, 260.0)})
    land = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    soil_type = np.array([[5.0, 2.0, 9.0, 9.0], [9.0, 9.0, 9.0, 9.0], [9.0, 9.0, 9.0, 9.0]])
    # 0.225 is halfway between loam's wilting point 0.110 and field capacity 0.340
    sf = I.provide(_icon_met(tmp_path, soil_type, land, water=0.225))
    table = {"knots": np.array([[0.0, 0.10, 0.30, 0.45]]), "bexp": np.array([5.0]), "psisat": np.array([0.3])}
    out = tmp_path / "donor.nc"
    rep = B.build_donor(B.row_for("icon"), sf, donor, out, remap=cpu_remap, soil_table=table)
    with Dataset(out) as d:
        # halfway between the target's wilting point 0.10 and reference 0.30, on both points: the rock point takes
        # the nearest real soil, not 0
        assert np.allclose(d["soilw1"][0][0, :2], 0.20, atol=1e-6)
        assert np.allclose(d["soilt4"][0][0, 0], 275.0)           # GFS 1-2 m layer from TERRA's 81-243 cm node
        assert np.isclose(d["tmp2m"][0][0, 0], 274.0)
    assert rep["soil"]["moisture_scaling"] == "knots" and rep["soil"]["moisture_scaled_points"] == 2
    assert rep["substitutes"]["ozone"] == "ozone-climatology"
