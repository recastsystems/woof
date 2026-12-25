"""The gfs_v17 start from any init source: one test per rule of the shared builder (woof.hex.gfs_v17_builder).

The card kernel the builder remaps with is the engine's own (tested there); here a brute-force nearest-of-type
stand-in keeps every rule testable on a CPU.
"""
import json
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from woof.hex import gfs_v17_builder as B
from woof.hex import gfs_v17_start


# ------------------------------------------------------------------------------------------------ helpers
def cpu_remap(dst_lat, dst_lon, dst_want, src_lat, src_lon, src_type, src_values):
    """Nearest source point whose type bit is in the destination's want (stand-in for the card kernel)."""
    src_values = np.asarray(src_values, np.float64)
    la, lo = np.meshgrid(np.radians(src_lat), np.radians(src_lon), indexing="ij")
    st = np.where(np.isfinite(src_values), np.asarray(src_type, np.uint8), 0)
    out, how = np.full(np.size(dst_lat), np.nan), np.full(np.size(dst_lat), 2, np.int32)
    for i, (a, b, w) in enumerate(zip(np.radians(dst_lat), np.radians(dst_lon), dst_want)):
        ok = (st & w) != 0
        if not ok.any():
            continue
        d = np.where(ok, np.arccos(np.clip(np.sin(a) * np.sin(la) + np.cos(a) * np.cos(la) * np.cos(lo - b), -1, 1)),
                     np.inf)
        j = np.unravel_index(np.argmin(d), d.shape)
        out[i], how[i] = src_values[j], 1
    return out, how


SFC_VARS = ["tmpsfc", "icec", "tref", "tisfc", "icetk", "weasd", "snod", "cnwat", "orog", "tmp2m", "spfh2m", "sfcr",
            "sotyp", *B.DONOR_FIELDS] + [f"{p}{i}" for p in ("soilt", "soilw", "soill") for i in range(1, 5)]


def write_donor(path, lat, lon, land, values=None):
    """A tiny GFS-sfcanl-shaped file: grid_yt/grid_xt, 2-D lat/lon, land and every variable the builder touches."""
    from netCDF4 import Dataset
    with Dataset(path, "w", format="NETCDF4_CLASSIC") as d:
        d.createDimension("grid_xt", lon.size); d.createDimension("grid_yt", lat.size); d.createDimension("time", 1)
        d.createVariable("grid_xt", "f8", ("grid_xt",))[:] = lon
        d.createVariable("grid_yt", "f8", ("grid_yt",))[:] = lat
        d.createVariable("lon", "f8", ("grid_yt", "grid_xt"))[:] = np.tile(lon, (lat.size, 1))
        d.createVariable("lat", "f8", ("grid_yt", "grid_xt"))[:] = np.repeat(lat[:, None], lon.size, 1)
        v = d.createVariable("land", "f4", ("time", "grid_yt", "grid_xt")); v[0] = land
        for name in sorted(set(SFC_VARS)):
            v = d.createVariable(name, "f4", ("time", "grid_yt", "grid_xt"))
            v[0] = (values or {}).get(name, np.full(land.shape, 1.0))


def soil_table():
    knots = np.array([[0.0, 0.05, 0.25, 0.40], [0.0, 0.10, 0.30, 0.45]])
    return {"knots": knots, "bexp": np.array([4.0, 5.0]), "psisat": np.array([0.2, 0.3])}


def era5_like(lat, lon, land_fraction, **fields):
    shape = (lat.size, lon.size)
    sf = B.SourceFields(lat=lat, lon=lon, land_fraction=land_fraction,
                        fields={"tmpsfc": np.full(shape, 280.0), "weasd": np.zeros(shape), **fields},
                        soil_bounds_m=((0, .07), (.07, .28), (.28, 1.0), (1.0, 2.89)),
                        soil_temperature=np.full((4,) + shape, 285.0), soil_moisture=np.full((4,) + shape, 0.3),
                        soil_knots=np.broadcast_to(np.array([0.0, 0.05, 0.25, 0.40]), shape + (4,)).copy())
    return sf


ALL_SUBS = {"icec": "gfs-donor", "tref": "skin-over-water", "tisfc": "skin-over-ice", "icetk": "gfs-donor",
            "snod": "gfs-donor", "cnwat": "gfs-donor", "orog": "gfs-donor", "tmp2m": "gfs-donor",
            "spfh2m": "gfs-donor", "sfcr": "gfs-donor", "soil_liquid": "koren-ck0", "ozone": "ozone-climatology"}


# ------------------------------------------------------------------------------------------------ the table
def test_every_global_source_names_a_row_file_and_gfs_is_passthrough():
    table = B.table_rows()
    for sid in ("gfs", "gfs-rrfs"):
        assert table[sid]["gfs_v17_start"] == {"row": "gfs", "passthrough": True}
        assert B.row_for(sid, table).passthrough
    expected = {"era5": "era5", "era5-cds": "era5", "ifs": "ecmwf", "ifs-0p1": "ecmwf", "ifs-gfs-top": "ecmwf",
                "ifs-ens": "ecmwf", "aifs": "ecmwf", "aifs-ifs-soil": "ecmwf", "aifs-ens": "ecmwf",
                "aifs-ens-ifs-soil": "ecmwf", "gefs": "gefs",
                "icon": "icon", "cfs": "cfs_gdex", "gfs-gdex": "cfs_gdex"}
    for sid, module in expected.items():
        assert table[sid]["gfs_v17_start"]["row"] == module, sid
    for sid, entry in table.items():
        if (entry.get("generation") or {}).get("ic_source") == "era5":
            # the generated (earth2) rows on ERA5's surface: their own row file (woof.hex.gfs_v17_rows.earth2)
            assert entry["gfs_v17_start"] == {"row": "earth2"}, sid
            assert B.row_for(sid, table).provide is not None
        elif sid not in expected and sid not in ("gfs", "gfs-rrfs"):
            # regional rows say why and stop by name
            column = entry.get("gfs_v17_start")
            assert column is None or (column["row"] is None and column["why"]), sid
            with pytest.raises(B.SourceRowMissing):
                B.row_for(sid, table)


def test_a_source_without_its_row_file_stops_by_name(monkeypatch):
    table = {"x": {"id": "x", "gfs_v17_start": {"row": "no_such_row_file"}},
             "r": {"id": "r", "gfs_v17_start": {"row": None, "why": "a regional source: it starts no global run"}}}
    with pytest.raises(B.SourceRowMissing, match="no_such_row_file.py is not in this build"):
        B.row_for("x", table)
    with pytest.raises(B.SourceRowMissing, match="regional source"):
        B.row_for("r", table)


def test_the_table_refuses_a_misspelt_column_key():
    from woof.hex.init_sources import InitSourceRefusal, validate_row
    row = dict(B.table_rows()["era5"])
    row["gfs_v17_start"] = {"rows": "era5"}
    with pytest.raises(InitSourceRefusal, match="gfs_v17_start.rows"):
        validate_row(row)


# ------------------------------------------------------------------------------------------------ the row format
def test_a_row_may_name_only_offered_substitutes():
    with pytest.raises(ValueError, match="not offered"):
        B.Row(provide=lambda ctx: None, substitutes={"tmpsfc": "gfs-donor"})
    with pytest.raises(ValueError, match="not offered"):
        B.Row(provide=lambda ctx: None, substitutes={"weasd": "zero"})
    with pytest.raises(ValueError, match="snow_density"):
        B.Row(provide=lambda ctx: None, substitutes={"snod": "snow-density"})
    B.Row(provide=lambda ctx: None, substitutes={"snod": "snow-density"}, snow_density=250.0,
          snow_density_reference="a published reference")


def test_a_missing_field_without_a_substitute_stops_naming_it():
    lat, lon = np.array([10.0, -10.0]), np.array([0.0, 180.0])
    sf = era5_like(lat, lon, np.ones((2, 2)))
    subs = dict(ALL_SUBS); subs.pop("cnwat"); subs.pop("ozone")
    with pytest.raises(ValueError, match="cnwat, ozone"):
        B.check_substitutes(B.Row(provide=lambda c: sf, substitutes=subs), sf)
    assert B.check_substitutes(B.Row(provide=lambda c: sf, substitutes=ALL_SUBS), sf)["cnwat"] == "gfs-donor"


def test_source_fields_must_be_global_regular_lat_lon():
    lat = np.array([10.0, -10.0])
    sf = era5_like(lat, np.array([0.0, 90.0]), np.ones((2, 2)))
    with pytest.raises(ValueError, match="regular and global"):
        sf.check()


# ------------------------------------------------------------------------------------------------ soil
def test_soil_layers_go_to_gfs_layers_by_depth_overlap():
    era5 = ((0, .07), (.07, .28), (.28, 1.0), (1.0, 2.89))
    w, donor = B.soil_layer_weights(era5)
    assert np.allclose(w.sum(axis=1), 1.0) and not donor.any()
    assert np.allclose(w[0], [0.7, 0.3, 0, 0]) and np.allclose(w[1], [0, 0.6, 0.4, 0])
    assert np.allclose(w[2], [0, 0, 1, 0]) and np.allclose(w[3], [0, 0, 0, 1])
    same = B.soil_layer_weights(B.GFS_SOIL_BOUNDS_M)[0]
    assert np.allclose(same, np.eye(4))


def test_soil_below_the_source_is_refused_held_or_given_to_the_donor():
    aifs = ((0, .07), (.07, .28))
    with pytest.raises(ValueError, match="soil ends at 0.28 m"):
        B.soil_layer_weights(aifs)
    w, donor = B.soil_layer_weights(aifs, below="hold-deepest")
    assert np.allclose(w.sum(axis=1), 1.0) and np.allclose(w[3], [0, 1])
    w, donor = B.soil_layer_weights(aifs, below="gfs-donor")
    assert np.allclose(w.sum(axis=1) + donor, 1.0) and donor[3] == 1.0 and np.isclose(donor[1], 0.12 / 0.3)


def test_frozen_soil_keeps_only_its_supercooled_liquid():
    smc = np.array([0.3, 0.3, 0.3])
    liq = B.koren_liquid(smc, np.array([280.0, 272.0, 250.0]), 4.0, 0.4, 0.2)
    assert liq[0] == 0.3 and 0.02 <= liq[2] < liq[1] < 0.3


def test_the_noahmp_soil_table_gives_wilt_reference_saturation(tmp_path):
    tbl = tmp_path / "noahmptable.tbl"
    tbl.write_text("&noahmp_soil_stas_parameters\n BB = 2.79, 4.26\n MAXSMC = 0.339, 0.421\n"
                   " REFSMC = 0.192, 0.283\n WLTSMC = 0.010, 0.028\n SATPSI = 0.069, 0.036\n/\n")
    t = B.noahmp_soil_table(tbl)
    assert np.allclose(t["knots"][1], [0, 0.028, 0.283, 0.421]) and np.allclose(t["bexp"], [2.79, 4.26])


# ------------------------------------------------------------------------------------------------ WPS files
def test_a_written_wps_file_reads_back_here_and_in_the_engine(tmp_path):
    from woof.gfs_v17_start import read_wps_intermediate
    slabs = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4) * 1e-6
    path = B.write_met(tmp_path / "O3", "O3MR", "kg kg-1", "test", "2026-12-03_00:00:00", [1000.0, 50000.0],
                       -90.0, 90.0, 0.0, 90.0, slabs)
    plev, got, geo = read_wps_intermediate(path, "O3MR")
    assert list(plev) == [50000.0, 1000.0] and np.allclose(got[1], slabs[0]) and geo == (-90.0, 90.0, 0.0, 90.0, 4, 3)
    recs = B.met_records(path)
    assert [(r.field, r.level) for r in recs] == [("O3MR", 1000.0), ("O3MR", 50000.0)]
    assert np.allclose(B.read_met_slab(path, recs[1]), slabs[1])


def _met_file(tmp_path, records):
    """Concatenate one-record WPS files: (field, level, slab)."""
    path = tmp_path / "MET"
    with open(path, "wb") as out:
        for i, (name, level, slab) in enumerate(records):
            one = B.write_met(tmp_path / f"r{i}", name, "x", "x", "2026-12-03_00:00:00", [level],
                              10.0, -20.0, 0.0, 180.0, slab[None])
            out.write(one.read_bytes())
    return path


def test_met_fields_reads_standard_wps_names_and_soil_pairs(tmp_path):
    shape = (2, 2)
    met = _met_file(tmp_path, [("LANDSEA", 200100.0, np.array([[1.0, 0.0], [1.0, 0.0]])),
                               ("SKINTEMP", 200100.0, np.full(shape, 281.0)),
                               ("SNOW", 200100.0, np.full(shape, 5.0)),
                               ("ST000007", 200100.0, np.full(shape, 280.0)),
                               ("ST007028", 200100.0, np.full(shape, 279.0)),
                               ("SM000007", 200100.0, np.full(shape, 0.2)),
                               ("SM007028", 200100.0, np.full(shape, 0.25)),
                               ("O3MR", 5000.0, np.full(shape, 1e-6))])
    ctx = B.Context("era5", {}, tmp_path / "init.nc", met, datetime(2026, 12, 3, tzinfo=timezone.utc), tmp_path)
    sf = B.met_fields(ctx)
    assert sorted(sf.fields) == ["tmpsfc", "weasd"] and sf.soil_bounds_m == ((0.0, 0.07), (0.07, 0.28))
    assert np.allclose(sf.lat, [10.0, -10.0]) and np.allclose(sf.lon, [0.0, 180.0])
    assert np.allclose(sf.soil_moisture[1], 0.25) and sf.ozone == B.Ozone("met", met)
    # the ncep-gfs decode rule writes SNOW as twice the snow water equivalent: such a row passes snow_scale=0.5
    assert np.allclose(sf.fields["weasd"], 5.0) and np.allclose(B.met_fields(ctx, snow_scale=0.5).fields["weasd"], 2.5)


# ------------------------------------------------------------------------------------------------ the donor
def _donor_case(tmp_path, **source_fields):
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    land = np.array([[0, 0, 2, 2], [1, 1, 0, 0], [1, 0, 0, 0]], np.float32)
    values = {"sotyp": np.where(land == 1, 1.0, 0.0), "tref": np.full(land.shape, 290.0),
              "tisfc": np.full(land.shape, 255.0), "icetk": np.where(land == 2, 1.5, 0.0),
              "soilt1": np.where(land == 2, 260.0, 270.0),
              "sfcr": np.where(land == 2, 0.01, np.where(land == 1, 0.1, 0.002))}
    donor = tmp_path / "gfs.t00z.sfcanl.nc"
    write_donor(donor, lat, lon, land, values)
    slat, slon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    sf = era5_like(slat, slon, (land == 1).astype(float), **source_fields)
    return donor, sf


def test_the_donor_takes_the_source_state_and_names_its_substitutes(tmp_path):
    from netCDF4 import Dataset
    icec = np.array([[0.9, 0.9, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    donor, sf = _donor_case(tmp_path, icec=icec)
    sf.fields["tmpsfc"] = np.array([[250.0, 251.0, 275.0, 276.0], [290.0, 291.0, 300.0, 301.0],
                                    [280.0, 281.0, 282.0, 283.0]])
    subs = dict(ALL_SUBS); subs.pop("icec")
    row = B.Row(provide=lambda c: sf, substitutes=subs)
    out = tmp_path / "donor.nc"
    rep = B.build_donor(row, sf, donor, out, remap=cpu_remap, soil_table=soil_table())
    with Dataset(out) as d:
        land, ice = d["land"][0], d["icec"][0]
        # GFS land stays land; ice follows the source's concentration (the GFS ice at 180/270 E is gone)
        assert land.tolist() == [[2, 2, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]]
        assert np.allclose(ice[0], [0.9, 0.9, 0, 0])
        # skin-over-water: open water takes the source skin; skin-over-ice: ice takes it too
        assert np.isclose(d["tref"][0][1, 2], 300.0) and np.isclose(d["tisfc"][0][0, 0], 250.0)
        # a point that became ice takes the nearest GFS ice point's thickness and ice-layer temperature
        assert np.isclose(d["icetk"][0][0, 0], 1.5) and np.isclose(d["soilt1"][0][0, 1], 260.0)
        # soil: the same knots on both sides keep the moisture; unfrozen soil is all liquid
        assert np.isclose(d["soilw1"][0][1, 0], 0.3) and np.isclose(d["soill1"][0][1, 0], 0.3)
        assert np.isclose(d["soilt4"][0][2, 0], 285.0)
        # water whose type changed takes the roughness of the nearest GFS point of its new type
        assert np.isclose(d["sfcr"][0][0, 2], 0.002) and np.isclose(d["sfcr"][0][0, 0], 0.01)
    assert rep["substitutes"]["tref"] == "skin-over-water" and rep["donor_points"]["ice_not_ice_in_gfs"] == 2
    assert rep["donor_points"]["water_type_changed"] == 4


def test_moisture_keeps_its_place_between_the_source_and_target_knots(tmp_path):
    from netCDF4 import Dataset
    donor, sf = _donor_case(tmp_path)
    sf.soil_moisture[:] = 0.15          # halfway between wilt 0.05 and reference 0.25 of the source knots
    sf.soil_knots[...] = [0.0, 0.05, 0.25, 0.40]
    table = soil_table()
    table["knots"][0] = [0.0, 0.10, 0.30, 0.45]
    out = tmp_path / "donor.nc"
    B.build_donor(B.Row(provide=lambda c: sf, substitutes=ALL_SUBS), sf, donor, out, remap=cpu_remap,
                  soil_table=table)
    with Dataset(out) as d:
        assert np.isclose(d["soilw2"][0][1, 0], 0.20, atol=1e-6)   # halfway between 0.10 and 0.30


def test_snow_depth_from_a_named_density(tmp_path):
    from netCDF4 import Dataset
    donor, sf = _donor_case(tmp_path)
    sf.fields["weasd"] = np.full((3, 4), 30.0)
    subs = dict(ALL_SUBS, snod="snow-density")
    row = B.Row(provide=lambda c: sf, substitutes=subs, snow_density=300.0, snow_density_reference="test")
    out = tmp_path / "donor.nc"
    B.build_donor(row, sf, donor, out, remap=cpu_remap, soil_table=soil_table())
    with Dataset(out) as d:
        assert np.allclose(d["snod"][0], 0.1)


def test_snow_depth_always_agrees_with_snow_water(tmp_path):
    """A depth with no snow water, or snow water with no depth, made a snow layer with no ice and a NaN first step."""
    from netCDF4 import Dataset
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    land = np.array([[0, 0, 2, 2], [1, 1, 0, 0], [1, 0, 0, 0]], np.float32)
    snod = np.ones(land.shape); snod[1, 1] = 0.0
    donor = tmp_path / "gfs.t00z.sfcanl.nc"
    write_donor(donor, lat, lon, land, {"sotyp": np.where(land == 1, 1.0, 0.0), "snod": snod})
    weasd = np.zeros(land.shape); weasd[1, 0] = weasd[1, 1] = 20.0
    sf = era5_like(lat, lon, (land == 1).astype(float), weasd=weasd)
    out = tmp_path / "donor.nc"
    rep = B.build_donor(B.Row(provide=lambda c: sf, substitutes=ALL_SUBS), sf, donor, out, remap=cpu_remap,
                        soil_table=soil_table())
    with Dataset(out) as d:
        got = np.asarray(d["snod"][0], np.float64)
    assert np.isclose(got[1, 0], 1.0) and np.isclose(got[1, 1], 0.2) and got[2, 0] == 0.0 and got[0, 0] == 0.0
    assert rep["snow_depth_made_to_agree"] == {"depth_without_snow_water_set_to_0": 10,
                                               "snow_water_without_depth_at_100_kg_m3": 1}
    rep.update(source="aifs", gfs_donor={"file": str(donor), "hours_before_start": 0.0},
               ozone={"from": "ozone-climatology", "file": "O3CLIM", "months": [11, 12]})
    assert "snow depth made to agree with snow water: 10 points" in "\n".join(B.first_lines(rep))


def test_gfs_glaciers_keep_gfs_snow_and_other_land_never_takes_the_sources_ice_store(tmp_path):
    """THE BREAKAGE THIS PREVENTS (27 Nov 2026 00Z, 60 km, 6 h): sources that store their land ice as snow water put
    up to 4,984 kg m-2 more snow than the gfs start on 126 cells (era5), 8 (ifs), 2 (icon).  A GFS glacier point
    (vegetation type 15) keeps GFS's own snow water and depth, as in a gfs start; GFS land that is not glacier takes
    the nearest seasonal snow, never the source's glacier store or its spread."""
    from netCDF4 import Dataset
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    land = np.array([[1, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0]], np.float32)
    vtype = np.where(land == 1, 7.0, 0.0); vtype[0, 0] = 15.0               # GFS glacier at 60 N, 0 E
    gfs_weasd = np.where(land == 1, 30.0, 0.0); gfs_weasd[0, 0] = 600.0
    gfs_snod = np.where(land == 1, 0.3, 0.0); gfs_snod[0, 0] = 2.0
    donor = tmp_path / "gfs.t00z.sfcanl.nc"
    write_donor(donor, lat, lon, land, {"sotyp": np.where(land == 1, 1.0, 0.0), "vtype": vtype,
                                        "weasd": gfs_weasd, "snod": gfs_snod})
    # the source: 10 m of water on its glacier (60 N 0 E and 90 E), the decode's spread beside it, seasonal snow
    weasd = np.zeros(land.shape); weasd[0, 0] = weasd[0, 1] = 10000.0; weasd[0, 2] = 4000.0
    weasd[1, 0] = 40.0; weasd[2, 0] = 70.0
    snod = weasd / 250.0
    sf = era5_like(lat, lon, (land == 1).astype(float), weasd=weasd, snod=snod)
    is_land = land == 1
    margin = B.leave_out_glacier_store(sf, is_land, is_land & (weasd >= 9999.0))
    assert margin.sum() == 1 and np.isnan(sf.fields["weasd"][0, 2]) and np.isnan(sf.fields["snod"][0, 0])
    out = tmp_path / "donor.nc"
    rep = B.build_donor(B.Row(provide=lambda c: sf, substitutes=ALL_SUBS), sf, donor, out, remap=cpu_remap,
                        soil_table=soil_table())
    with Dataset(out) as d:
        w, h = np.asarray(d["weasd"][0], np.float64), np.asarray(d["snod"][0], np.float64)
    assert w[0, 0] == 600.0 and h[0, 0] == 2.0                              # GFS's glacier: GFS's own
    assert np.isclose(w[0, 1], 40.0) and np.isclose(w[0, 2], 40.0)          # not glacier in GFS: seasonal snow
    assert np.isclose(h[0, 1], 0.16) and np.isclose(w[1, 0], 40.0) and np.isclose(w[2, 0], 70.0)
    assert np.nanmax(w[land == 1]) == 600.0
    assert rep["donor_points"]["glacier_keeps_gfs_snow"] == 1
    rep.update(source="era5", gfs_donor={"file": str(donor), "hours_before_start": 0.0},
               ozone={"from": "ozone-climatology", "file": "O3CLIM", "months": [11, 12]})
    assert "snow water and depth on GFS's 1 glacier points are GFS's own" in "\n".join(B.first_lines(rep))


def test_a_named_snow_density_leaves_gfs_glacier_depth_alone(tmp_path):
    from netCDF4 import Dataset
    donor, sf = _donor_case(tmp_path)
    with Dataset(donor, "a") as d:
        v = d["vtype"][0]; v[1, 0] = 15.0; d["vtype"][0] = v
        d["weasd"][0] = np.full((3, 4), 600.0); d["snod"][0] = np.full((3, 4), 2.0)
    sf.fields["weasd"] = np.full((3, 4), 30.0)
    row = B.Row(provide=lambda c: sf, substitutes=dict(ALL_SUBS, snod="snow-density"), snow_density=300.0,
                snow_density_reference="test")
    out = tmp_path / "donor.nc"
    B.build_donor(row, sf, donor, out, remap=cpu_remap, soil_table=soil_table())
    with Dataset(out) as d:
        assert np.isclose(d["snod"][0][1, 0], 2.0) and np.isclose(d["weasd"][0][1, 0], 600.0)
        assert np.isclose(d["snod"][0][1, 1], 0.1) and np.isclose(d["snod"][0][2, 0], 0.1)


def test_soil_below_from_the_gfs_donor_is_not_scaled_again(tmp_path):
    """soil_below="gfs-donor": only the source's part is scaled by soil type; GFS's own moisture is mixed in as it is."""
    from netCDF4 import Dataset
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    land = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]], np.float32)
    donor = tmp_path / "gfs.t00z.sfcanl.nc"
    write_donor(donor, lat, lon, land, {"sotyp": np.where(land == 1, 1.0, 0.0), "soilw2": np.full(land.shape, 0.35),
                                        "soilw4": np.full(land.shape, 0.33), "soilt4": np.full(land.shape, 281.0)})
    shape = land.shape
    sf = B.SourceFields(lat=lat, lon=lon, land_fraction=(land == 1).astype(float),
                        fields={"tmpsfc": np.full(shape, 290.0), "weasd": np.zeros(shape)},
                        soil_bounds_m=((0, .07), (.07, .28)), soil_temperature=np.full((2,) + shape, 290.0),
                        soil_moisture=np.full((2,) + shape, 0.15),
                        soil_knots=np.broadcast_to(np.array([0.0, 0.05, 0.25, 0.40]), shape + (4,)).copy())
    table = soil_table()
    table["knots"][0] = [0.0, 0.10, 0.30, 0.45]
    out = tmp_path / "donor.nc"
    B.build_donor(B.Row(provide=lambda c: sf, substitutes=ALL_SUBS, soil_below="gfs-donor"), sf, donor, out,
                  remap=cpu_remap, soil_table=table)
    with Dataset(out) as d:
        # layer 2 (0.1-0.4 m): 0.18 m from the source (0.15 -> 0.20 on the target's knots), 0.12 m GFS's own 0.35
        assert np.isclose(d["soilw2"][0][1, 0], 0.6 * 0.20 + 0.4 * 0.35, atol=1e-6)
        # layer 4 (1-2 m) is all GFS: its moisture and temperature are GFS's own, untouched
        assert np.isclose(d["soilw4"][0][1, 0], 0.33, atol=1e-6) and np.isclose(d["soilt4"][0][1, 0], 281.0)


def test_the_first_lines_name_every_substitute_and_the_donor(tmp_path):
    donor, sf = _donor_case(tmp_path)
    rep = B.build_donor(B.Row(provide=lambda c: sf, substitutes=ALL_SUBS), sf, donor, tmp_path / "d.nc",
                        remap=cpu_remap, soil_table=soil_table())
    rep.update(source="era5", gfs_donor={"file": str(donor), "hours_before_start": 0.0},
               ozone={"from": "ozone-climatology", "file": "O3CLIM", "months": [11, 12]})
    text = "\n".join(B.first_lines(rep))
    for name, rule in ALL_SUBS.items():
        assert f"{name} <- {rule}" in text
    assert text.startswith("gfs_v17 start from era5:") and "gfs.t00z.sfcanl.nc (0 h before the start)" in text
    assert "climatology" in text


# ------------------------------------------------------------------------------------------------ donor file and ozone
def test_the_gfs_donor_is_the_inits_own_then_the_newest_cycle_within_six_hours(tmp_path, monkeypatch):
    own = tmp_path / "gfs.t00z.sfcanl.nc"; own.write_bytes(b"x")
    valid = datetime(2026, 12, 3, 3, tzinfo=timezone.utc)
    assert B.gfs_surface_donor(valid, {"products": [{"file": str(own)}]})[0] == own
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv("WOOF_OFFLINE", raising=False)
    fetched = []

    def fetch(url, out):
        fetched.append(url)
        out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(b"y")
        return out
    path, offset, url = B.gfs_surface_donor(valid, {}, fetch=fetch)
    assert offset == 3.0 and url.endswith("gfs.20261203/00/atmos/gfs.t00z.sfcanl.nc") and path.read_bytes() == b"y"
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="2025-01-01 00Z"):
        B.gfs_surface_donor(datetime(2025, 1, 1, tzinfo=timezone.utc), {})


def _forcing(path, ntime=12):
    """A tiny ozprdlos-shaped forcing (6 coefficients, 3 latitudes, 2 levels), big-endian Fortran records."""
    lat, pres = np.array([-90.0, 0.0, 90.0]), np.array([1.0, 100.0])
    time = np.linspace(15.0, 345.0, ntime + 1)
    head = struct.pack(">4i", 6, 3, 2, ntime) + np.concatenate([lat, pres, time]).astype(">f4").tobytes()
    recs = [head]
    for t in range(ntime):
        for c in range(6):
            for k in range(2):
                recs.append(np.full(3, (c + 1) * 1e-6 + t * 1e-8 + k * 1e-9, ">f4").tobytes())
    with open(path, "wb") as fh:
        for r in recs:
            fh.write(struct.pack(">i", len(r)) + r + struct.pack(">i", len(r)))
    return path


def test_ozone_climatology_is_the_forcings_sixth_coefficient(tmp_path, monkeypatch):
    from woof.core import gfs_radiation_fix
    from woof.gfs_v17_start import read_wps_intermediate
    f = _forcing(tmp_path / "ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77")
    monkeypatch.setattr(gfs_radiation_fix, "resolve_photochem_file", lambda name, **k: f)
    out, info = B.ozone_climatology_met(datetime(2026, 1, 15, tzinfo=timezone.utc), tmp_path / "O3CLIM")
    plev, slabs, geo = read_wps_intermediate(out, "O3MR")
    assert list(plev) == [10000.0, 100.0] and geo[4:] == (360, 181)
    # coefficient 6 is (6 * 1e-6 + t * 1e-8 + k * 1e-9); at the first month's centre the weight is all on month 1
    assert np.allclose(slabs[1], 6e-6, rtol=1e-5) and info["months"][0] == 1


# ------------------------------------------------------------------------------------------------ the gfs path
def test_a_gfs_start_hands_the_engine_the_same_command_as_before(tmp_path, monkeypatch):
    """The gfs row is passthrough: same sfcanl, same pgrb ozone, same argv order (the byte-identical start)."""
    pgrb = tmp_path / "products" / "gfs.t00z.pgrb2.0p25.f000"; sfc = tmp_path / "products" / "gfs.t00z.sfcanl.nc"
    pgrb.parent.mkdir(); pgrb.write_bytes(b"x"); sfc.write_bytes(b"x")
    (tmp_path / "init.nc").write_bytes(b"i")
    (tmp_path / "init-source-receipt.json").write_text(json.dumps({
        "source": "gfs", "cycle": "2026-12-03_00:00:00", "init_argv": ["--grid", str(tmp_path / "g.grid.nc")],
        "products": [{"file": str(pgrb), "url": "u", "index_url": "i"}, {"file": str(sfc)}]}))
    monkeypatch.setattr(gfs_v17_start, "fetch_o3mr", lambda s, out: out)
    monkeypatch.setattr(gfs_v17_start, "orography_files", lambda g, m: [])
    monkeypatch.setattr(gfs_v17_start, "soil_color_tiles", lambda: [])
    monkeypatch.setattr(gfs_v17_start, "stage_gfs_v17_fix_files", lambda d: [])
    monkeypatch.setattr(gfs_v17_start, "engine_met_intermediate", lambda: Path("/m"))
    monkeypatch.setenv("WOOF_HEX_GFS_V17_CACHE", "0")
    # the fake engine writes no start file: the water-table balance (test_gfs_v17_water_table.py) is not this test's
    from woof.hex import gfs_v17_water_table
    monkeypatch.setattr(gfs_v17_water_table, "balance_start", lambda start, table: {"rule": "ufs-cold-start"})
    seen = {}

    class Done:
        returncode, stdout, stderr = 0, "", ""

    def run(argv, **k):
        seen["argv"] = argv
        Path(argv[argv.index("--receipt") + 1]).write_text("{}")
        return Done()
    monkeypatch.setattr(gfs_v17_start.subprocess, "run", run)
    dest = tmp_path / "f.physics-init.nc"
    gfs_v17_start.prepare_gfs_v17_init(tmp_path / "init.nc", dest, None, None)
    a = seen["argv"]
    assert a[a.index("--sfcanl") + 1] == str(sfc)
    assert a[a.index("--sfcanl") + 2:a.index("--sfcanl") + 4] == ["--pgrb", str(pgrb) + ".o3mr.grib2"]
    assert "--ozone-met" not in a
    prov = json.loads(dest.with_name(dest.name + ".provenance.json").read_text())
    assert prov["gfs_v17_sources"] == {"source": "gfs", "passthrough": True, "substitutes": {}}


def test_a_reused_product_keeps_the_index_its_records_came_from(tmp_path):
    """An init re-run over its own products records the index URL, so the gfs start can still fetch its ozone."""
    from woof.hex import init_sources as src
    (tmp_path / "gfs.t00z.pgrb2.0p25.f000").write_bytes(b"GRIB")
    (tmp_path / "gfs.t00z.sfcanl.nc").write_bytes(b"CDF")
    plans = [src.ProductPlan("primary", "https", "gfs.t00z.pgrb2.0p25.f000", "https://x/p", "https://x/p.idx"),
             src.ProductPlan("cold-soil-donor", "https", "gfs.t00z.sfcanl.nc", "https://x/s", None)]
    pgrb, sfc = src.acquire(plans, tmp_path, cycle=None, jobs=1)
    assert pgrb["reused"] and pgrb["index_url"] == "https://x/p.idx" and pgrb["url"] == "https://x/p"
    assert sfc["reused"] and sfc.get("index_url") is None   # 0.7.4 (9d8c6c85) records the key, empty


def test_a_whole_pgrb2_on_disk_gives_the_o3mr_without_an_index(tmp_path, monkeypatch):
    """gfs-rrfs fetches the whole pgrb2 (no index recorded): its O3MR is read from the local file, nothing is fetched."""
    import urllib.request
    whole = tmp_path / "gfs.t00z.pgrb2.0p25.f000"
    whole.write_bytes(b"GRIB whole analysis")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("fetched"))
    sources = {"pgrb": whole, "pgrb_url": "https://example.invalid/gfs.t00z.pgrb2.0p25.f000", "pgrb_index_url": None}
    assert gfs_v17_start.fetch_o3mr(sources, tmp_path / "o3.grib2") == whole
    # with neither an index nor the file, the start still stops by name
    with pytest.raises(ValueError, match="names no pgrb2 URL"):
        gfs_v17_start.fetch_o3mr({"pgrb_url": None, "pgrb_index_url": None}, tmp_path / "o3b.grib2")


def test_the_remap_kernel_is_asked_for_with_the_packs_in_force(monkeypatch):
    import types
    import woof.gfs_v17_start as start
    from woof.hex import gfs_v17_builder as builder
    from woof.hex.cuda_backend import aot
    order = []

    class Asked(Exception):
        pass

    def kernel(precision):
        order.append(precision)
        raise Asked

    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace())
    monkeypatch.setattr(aot, "install", lambda cupy: order.append("packs"))
    monkeypatch.setattr(start, "_module", kernel)
    builder._packs_in_force.cache_clear()
    try:
        for _ in range(2):
            with pytest.raises(Asked):
                builder.remap_masked([0.0], [0.0], [1], [0.0], [0.0], [[1]], [[1.0]])
    finally:
        builder._packs_in_force.cache_clear()
    assert order == ["packs", "double", "double"]
