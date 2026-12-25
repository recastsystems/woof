"""The gfs_v17 start from ECMWF open data (woof.hex.gfs_v17_rows.ecmwf): one test per mapping rule, on a CPU.

The card kernel the builder remaps with is replaced by the builder tests' nearest-of-type stand-in.
"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from woof.hex import gfs_v17_builder as B
from woof.hex.gfs_v17_rows import ecmwf as E

SOURCES = ("ifs", "ifs-0p1", "ifs-gfs-top", "ifs-ens", "aifs", "aifs-ifs-soil", "aifs-ens", "aifs-ens-ifs-soil")
VALID = datetime(2026, 12, 3, tzinfo=timezone.utc)


def _met_file(path, records):
    """A WPS intermediate of several records: (field, level, slab, (lat0, lon0, dlat, dlon))."""
    with open(path, "wb") as out:
        for i, (name, level, slab, (lat0, lon0, dlat, dlon)) in enumerate(records):
            one = B.write_met(path.with_name(f"{path.name}.r{i}"), name, "x", "x", "2026-12-03_00:00:00", [level],
                              lat0, dlat, lon0, dlon, np.asarray(slab, np.float64)[None])
            out.write(one.read_bytes())
            one.unlink()
    return path


# ECMWF's grid: north first, longitudes from 180 E; GFS's: north first, from 0 E (4 x 4, 90-degree steps)
EC = (67.5, 180.0, -45.0, 90.0)
GF = (67.5, 0.0, -45.0, 90.0)


def _ctx(tmp_path, source, met, sfc=None):
    receipt = {"decode": {"met": str(met)}}
    if sfc is not None:
        receipt["surface_input"] = {"met": str(sfc)}
    return B.Context(source, receipt, tmp_path / "init.nc", met, VALID, tmp_path)


def _ifs_records(snow=None, soil_layers=("000007", "007028", "028100", "100289")):
    land = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]], float)
    full = lambda v: np.full((4, 4), v)
    recs = [("LANDSEA", 200100.0, land, EC), ("SKINTEMP", 200100.0, full(270.0), EC),
            ("SNOW", 200100.0, full(20.0) if snow is None else snow, EC), ("SOILHGT", 200100.0, full(100.0), EC),
            ("TT", 200100.0, full(271.0), EC), ("DEWPT", 200100.0, full(273.15), EC),
            ("PSFC", 200100.0, full(1.0e5), EC), ("TT", 85000.0, full(260.0), EC)]
    for k, layer in enumerate(soil_layers):
        recs += [(f"ST{layer}", 200100.0, full(275.0 + k), EC), (f"SM{layer}", 200100.0, full(0.3), EC)]
    return recs


@pytest.fixture
def no_extras(monkeypatch):
    """No GRIB2 product beside the init (the IFS snow density and ice thickness are then not offered), the static
    soil texture all medium, and no GFS glacier."""
    monkeypatch.setattr(E, "decode_extra", lambda ctx: None)
    monkeypatch.setattr(E, "soil_texture", lambda lat, lon, fetch=None: np.full((lat.size, lon.size), 2.0))
    monkeypatch.setattr(B, "gfs_surface_donor", lambda valid, receipt: (Path("donor.nc"), 0.0, ""))
    monkeypatch.setattr(E, "gfs_glacier_snow", lambda donor, lat, lon: (np.zeros((lat.size, lon.size), bool),
                                                                       np.full((lat.size, lon.size), np.nan),
                                                                       np.full((lat.size, lon.size), np.nan)))


# ------------------------------------------------------------------------------------------------ the table
def test_every_ecmwf_source_has_its_row_and_starts_instead_of_stopping():
    """The refusal this row removes: before it, a gfs_v17 start from these sources stopped with 'no row for source X
    yet'.  Now each one resolves to a row with a provide()."""
    table = B.table_rows()
    for sid in SOURCES:
        row = B.row_for(sid, table)
        assert not row.passthrough and row.provide is E.provide and row.moisture_scaling == "knots", sid


def test_the_ifs_rows_select_snow_density_and_ice_thickness():
    table = B.table_rows()
    for sid in ("ifs", "ifs-0p1", "ifs-gfs-top"):
        selects = [s for p in table[sid]["products"] if p["role"] == "primary"
                   for s in p["index"]["select"] if s.get("levtype") == "sfc"]
        assert selects and all({"rsn", "sithick"} <= set(s["param"]) for s in selects), sid
    assert {"rsn", "sithick"} <= set(table["ifs-ens"]["members"]["perturbed"]["index_select"]["param"])


def test_aifs_soil_ends_at_28_cm_and_is_held_down_ifs_soil_reaches_2_m():
    assert ROWS_BELOW() == {"ifs": "refuse", "ifs-0p1": "refuse", "ifs-gfs-top": "refuse", "ifs-ens": "refuse",
                            "aifs": "hold-deepest", "aifs-ifs-soil": "refuse", "aifs-ens": "hold-deepest",
                            "aifs-ens-ifs-soil": "refuse"}
    w, _ = B.soil_layer_weights(((0, .07), (.07, .28)), below="hold-deepest")
    assert np.allclose(w[2:], [[0, 1], [0, 1]])


def ROWS_BELOW():
    return {sid: E.ROWS[sid].soil_below for sid in SOURCES}


# ------------------------------------------------------------------------------------------------ mapping rules
def test_a_field_on_another_grid_is_put_on_the_source_grid():
    """AIFS's snow and the GFS sea ice sit on GFS's grid (from 0 E); the source's grid starts at 180 E."""
    lat, lon = E.B.met_grid(B.MetRecord("X", 0, "", 4, 4, 0, GF, 0, ">"))
    data = np.arange(16.0).reshape(4, 4)
    out = E.regrid(lat, lon, data, lat, (lon + 180.0) % 360.0)
    assert np.allclose(out, np.roll(data, -2, axis=1))
    # a missing corner is left out of the mean, and no value at all stays missing
    holed = data.copy(); holed[:, 1] = np.nan
    half = E.regrid(lat, lon, holed, lat, np.array([45.0, 135.0]))
    assert np.allclose(half[:, 0], data[:, 0]) and np.allclose(half[:, 1], data[:, 2])
    assert np.isnan(E.regrid(lat, lon, np.full((4, 4), np.nan), lat, lon)).all()


def test_2m_humidity_from_the_2m_dewpoint_and_surface_pressure():
    # Bolton: 611.2 Pa at 0 C; q = 0.622 e / (p - 0.378 e)
    assert np.isclose(E.specific_humidity(273.15, 1.0e5), 0.622 * 611.2 / (1.0e5 - 0.378 * 611.2))
    assert E.specific_humidity(300.0, 1.0e5) > E.specific_humidity(280.0, 1.0e5)


def test_snow_depth_is_snow_water_over_the_ifs_density():
    depth = E.snow_depth(np.array([0.0, 30.0, 30.0, 30.0]), np.array([300.0, 300.0, 0.0, np.nan]))
    # no snow water is no depth; snow water with no density takes the documented 100 kg m-3, never a missing depth
    # (a missing depth was filled from a snow-free neighbour: snow water with zero depth)
    assert depth[0] == 0.0 and np.isclose(depth[1], 0.1) and np.allclose(depth[2:], 30.0 / E._DENSITY)


def test_aifs_snow_depth_is_its_snow_water_over_gfs_own_density():
    """The 3 Dec 2026 00Z aifs start took GFS's depth as it stood beside a regridded snow water: at a snow edge a
    cell got 26 mm of snow and no snow water, and the first physics step there was NaN.  Depth is now the snow
    water over GFS's own density, so the two agree at every point."""
    rho = E.gfs_snow_density(np.array([30.0, 0.0, 5.0, np.nan]), np.array([0.1, 0.02, 0.0, np.nan]))
    assert np.isclose(rho[0], 300.0) and np.isnan(rho[1:]).all()
    weasd = np.array([0.0, 30.0, 3.0, 3.0])
    depth = E.snow_depth(weasd, np.array([300.0, 300.0, np.nan, 250.0]))
    assert depth[0] == 0.0 and np.isclose(depth[1], 0.1) and np.isclose(depth[2], 0.03) and np.isclose(depth[3], 0.012)
    assert ((weasd > 0) == (depth > 0)).all()


def test_ice_thickness_is_ifs_own_and_never_zero_at_ice():
    assert np.isclose(E.ice_thickness(np.array([1.5]))[0], 1.5)
    assert np.isnan(E.ice_thickness(np.array([0.0, np.nan]))).all()


def test_soil_knots_follow_the_htessel_texture():
    knots = E.soil_knots_from_texture(np.array([[1.0, 4.0], [0.0, 9.0]]))
    assert np.allclose(knots[0, 0], [0, 0.059, 0.244, 0.403]) and np.allclose(knots[0, 1], [0, 0.279, 0.448, 0.520])
    assert np.isnan(knots[1]).all()            # water and unknown texture: the nearest land point's knots
    good = E.HTESSEL_KNOTS[1:]
    assert (good[:, 0] == 0).all() and (np.diff(good, axis=1) > 0).all() and (good[:, 3] <= 1).all()


def test_ifs_glacier_store_and_its_spread_are_left_out(tmp_path, no_extras):
    """IFS's 10 m of water on glaciers and its spread onto the land beside are left out (GFS's glaciers keep GFS's
    own snow in the builder).  Before, the row put GFS's snow only on source points GFS calls glacier and passed the
    rest of the store on: 8 cells of the 27 Nov 2026 00Z 60 km run held up to 2,087 kg m-2 above the gfs start."""
    snow = np.full((4, 4), 20.0); snow[0, 0] = 10000.0; snow[0, 1] = 800.0; snow[2, 2] = 3000.0
    snow[2, 3] = 20.0
    met = _met_file(tmp_path / "MET", _ifs_records(snow=snow))
    sf = E.provide(_ctx(tmp_path, "ifs", met))
    assert np.isnan(sf.fields["weasd"][0, 0]) and np.isnan(sf.fields["weasd"][0, 1])
    assert np.isnan(sf.fields["weasd"][2, 2]) and sf.fields["weasd"][1, 0] == 20.0 and sf.fields["weasd"][2, 3] == 20.0
    assert any("left out at 2 land points and its spread at 1 land points" in n for n in sf.notes)


def test_aifs_snow_is_gfs_and_has_no_glacier_store_to_leave_out(tmp_path, no_extras):
    snow = np.full((4, 4), 20.0); snow[0, 0] = 10000.0
    met = _met_file(tmp_path / "MET", _ifs_records(snow=snow, soil_layers=("000007", "007028")))
    sf = E.provide(_ctx(tmp_path, "aifs", met))
    assert sf.fields["weasd"][0, 0] == 10000.0 and not any("glaciers" in n for n in sf.notes)


# ------------------------------------------------------------------------------------------------ provide()
def test_ifs_provides_its_surface_soil_and_gfs_sea_ice(tmp_path, no_extras):
    met = _met_file(tmp_path / "MET", _ifs_records())
    gfs_land = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]], float)
    ice = np.full((4, 4), 0.6)
    sfc = _met_file(tmp_path / "SFC", [("SEAICE", 200100.0, ice, GF), ("LANDSEA", 200100.0, gfs_land, GF)])
    sf = E.provide(_ctx(tmp_path, "ifs", met, sfc))
    sf.check()
    assert sorted(sf.fields) == ["icec", "orog", "spfh2m", "tmp2m", "tmpsfc", "weasd"]
    assert sf.soil_bounds_m == ((0.0, 0.07), (0.07, 0.28), (0.28, 1.0), (1.0, 2.89))
    assert np.allclose(sf.soil_temperature[3], 278.0) and np.allclose(sf.soil_knots[..., 3], 0.439)
    assert np.allclose(sf.fields["tmp2m"], 271.0)          # 2 m, not the 850 hPa record of the same name
    # GFS water values regridded; the two GFS land points are left out (no value: the builder takes the nearest)
    icec = sf.fields["icec"]
    assert np.allclose(icec[np.isfinite(icec)], 0.6) and np.isnan(icec).sum() == 2
    used = B.check_substitutes(E.ROWS["ifs"], sf)
    assert used == {"tref": "skin-over-water", "tisfc": "skin-over-ice", "icetk": "gfs-donor",
                    "snod": "snow-density", "cnwat": "gfs-donor", "sfcr": "gfs-donor", "soil_liquid": "koren-ck0",
                    "ozone": "ozone-climatology"}


def test_ifs_with_rsn_and_sithick_needs_no_snow_or_ice_substitute(tmp_path, monkeypatch, no_extras):
    met = _met_file(tmp_path / "MET", _ifs_records())
    extra = _met_file(tmp_path / "EXTRA", [("SNOWDENS", 200100.0, np.full((4, 4), 200.0), EC),
                                           ("SITHICK", 200100.0, np.full((4, 4), 1.2), EC)])
    monkeypatch.setattr(E, "decode_extra", lambda ctx: extra)
    sf = E.provide(_ctx(tmp_path, "ifs", met))
    assert np.allclose(sf.fields["snod"], 0.1) and np.allclose(sf.fields["icetk"], 1.2)
    used = B.check_substitutes(E.ROWS["ifs"], sf)
    assert "snod" not in used and "icetk" not in used


def test_aifs_takes_gfs_snow_on_gfs_grid_and_two_soil_layers(tmp_path, no_extras):
    recs = [r for r in _ifs_records(soil_layers=("000007", "007028")) if r[0] != "SNOW"]
    snow = np.arange(16.0).reshape(4, 4)
    recs.append(("SNOW", 200100.0, snow, GF))
    met = _met_file(tmp_path / "MET", recs)
    sf = E.provide(_ctx(tmp_path, "aifs", met))
    sf.check()
    assert np.allclose(sf.fields["weasd"], np.roll(snow, -2, axis=1))
    assert sf.soil_bounds_m == ((0.0, 0.07), (0.07, 0.28))
    used = B.check_substitutes(E.ROWS["aifs"], sf)
    assert "snod" not in used and used["icetk"] == "gfs-donor"
    # no GFS snow anywhere in this stand-in: every snow point takes the documented 100 kg m-3
    assert np.allclose(sf.fields["snod"], sf.fields["weasd"] / E._DENSITY)
    assert any("GFS analysis WEASD" in n for n in sf.notes) and any("snow density" in n for n in sf.notes)


def test_aifs_snow_depth_takes_gfs_density_where_gfs_has_snow(tmp_path, monkeypatch, no_extras):
    recs = [r for r in _ifs_records(soil_layers=("000007", "007028")) if r[0] != "SNOW"]
    snow = np.zeros((4, 4)); snow[0, :2] = 40.0
    recs.append(("SNOW", 200100.0, snow, EC))
    met = _met_file(tmp_path / "MET", recs)
    g_weasd = np.zeros((4, 4)); g_weasd[0, 0] = 30.0               # GFS: 30 kg m-2 over 0.1 m at one point only
    g_snod = np.zeros((4, 4)); g_snod[0, 0] = 0.1
    g_snod[1, 1] = 0.05                                              # GFS depth with no GFS snow water: not used
    monkeypatch.setattr(E, "gfs_glacier_snow", lambda donor, lat, lon: (np.zeros((4, 4), bool), g_weasd, g_snod))
    sf = E.provide(_ctx(tmp_path, "aifs", met))
    d = sf.fields["snod"]
    assert np.isclose(d[0, 0], 40.0 / 300.0) and np.isclose(d[0, 1], 40.0 / E._DENSITY)
    assert d[1, 1] == 0.0 and ((sf.fields["weasd"] > 0) == (d > 0)).all()


def test_the_ifs_extra_records_are_decoded_by_the_inits_own_decoder(tmp_path):
    """The row's own two-line Vtable goes to the init's decoder with the init's GRIB2 product."""
    grib = tmp_path / "x.grib2"; grib.write_bytes(b"")
    seen = {}
    decoder = tmp_path / "met_intermediate"
    decoder.write_text("#!/bin/sh\n" 'while [ "$1" != "--out" ]; do shift; done; echo x > "$2"\n')
    decoder.chmod(0o755)
    ctx = B.Context("ifs", {"decode": {"argv": [str(decoder), "--vtable", "V", "--out", "M", str(grib)]}},
                    tmp_path / "init.nc", None, VALID, tmp_path)
    out = E.decode_extra(ctx)
    assert out is not None and out.read_text().strip() == "x"
    vt = (tmp_path / "Vtable.ECMWF-gfs_v17-extra").read_text()
    assert "SNOWDENS" in vt and "| 61  |" in vt and "SITHICK" in vt and "| 10  |  2  |  1  |" in vt


def test_an_init_from_another_machine_uses_the_engines_own_decoder(tmp_path, monkeypatch):
    """The init's decoder path is not on this machine (the 3 Dec 2026 proof init was made on one machine and started on
    the rented box): the engine's own decoder reads the same product, so the IFS snow density is not skipped."""
    import woof.hex.gfs_v17_start as S
    grib = tmp_path / "x.grib2"; grib.write_bytes(b"")
    decoder = tmp_path / "engine_met_intermediate"
    decoder.write_text("#!/bin/sh\n" 'while [ "$1" != "--out" ]; do shift; done; echo y > "$2"\n')
    decoder.chmod(0o755)
    monkeypatch.setattr(S, "engine_met_intermediate", lambda: decoder)
    ctx = B.Context("ifs", {"decode": {"argv": [str(tmp_path / "gone" / "met_intermediate"), str(grib)]}},
                    tmp_path / "init.nc", None, VALID, tmp_path)
    out = E.decode_extra(ctx)
    assert out is not None and out.read_text().strip() == "y"


def test_the_ifs_start_builds_a_donor_end_to_end(tmp_path, no_extras):
    """provide() -> the shared builder -> a donor, on the builder tests' CPU stand-in for the card kernel."""
    from netCDF4 import Dataset
    import test_gfs_v17_builder as T
    met = _met_file(tmp_path / "MET", _ifs_records())
    sf = E.provide(_ctx(tmp_path, "ifs", met))
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    land = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]], np.float32)
    donor = tmp_path / "gfs.t00z.sfcanl.nc"
    T.write_donor(donor, lat, lon, land, {"sotyp": np.where(land == 1, 1.0, 0.0)})
    rep = B.build_donor(E.ROWS["ifs"], sf, donor, tmp_path / "donor.nc", remap=T.cpu_remap,
                        soil_table=T.soil_table())
    with Dataset(tmp_path / "donor.nc") as d:
        assert np.allclose(d["tmpsfc"][0], 270.0) and np.allclose(d["snod"][0], 0.2)   # 20 kg m-2 / 100 kg m-3
        assert np.allclose(d["soilt4"][0][land == 1], 278.0)     # GFS 1-2 m lies inside IFS's 1-2.89 m layer
    assert rep["soil"]["moisture_scaling"] == "knots" and rep["substitutes"]["ozone"] == "ozone-climatology"
