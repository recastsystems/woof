"""The gfs_v17 rows of cfs and gfs-gdex (woof/hex/gfs_v17_rows/cfs_gdex.py): one test per mapping rule, on a CPU."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from woof.hex import gfs_v17_builder as B
from woof.hex.gfs_v17_rows import cfs_gdex as R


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


STATSGO = np.array([[0.0, 0.010, 0.192, 0.339], [0.0, 0.028, 0.283, 0.421], [0.0, 0.047, 0.312, 0.434]]
                   + [[0.0, 0.066, 0.329, 0.439]] * 12 + [[0.0, 0.028, 0.283, 0.421]] * 4)    # 19 types, 16 = land ice
SFC_VARS = ["tmpsfc", "icec", "tref", "tisfc", "icetk", "weasd", "snod", "cnwat", "orog", "tmp2m", "spfh2m", "sfcr",
            "sotyp", "vtype", *B.DONOR_FIELDS] + [f"{p}{i}" for p in ("soilt", "soilw", "soill") for i in range(1, 5)]


def write_sfcanl(path, lat, lon, land, values):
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
            v[0] = values.get(name, np.full(land.shape, 1.0))


def met_file(path, records, lat0=10.0, dlat=-20.0, lon0=0.0, dlon=180.0):
    """Concatenated one-record WPS files: (field, level, slab)."""
    with open(path, "wb") as out:
        for i, (name, level, slab) in enumerate(records):
            one = B.write_met(path.with_name(f"{path.name}.r{i}"), name, "x", "x", "2026-12-02_18:00:00", [level],
                              lat0, dlat, lon0, dlon, np.asarray(slab, float)[None])
            out.write(one.read_bytes())
            one.unlink()
    return path


def ctx_for(tmp_path, source, met, receipt):
    return B.Context(source, receipt, tmp_path / "init.nc", met, datetime(2026, 12, 2, 18, tzinfo=timezone.utc),
                     tmp_path)


# ------------------------------------------------------------------------------------------------ the rows exist
def test_cfs_and_gfs_gdex_start_gfs_v17_through_the_shared_builder():
    """The refusal ("no row for source X yet") is gone: both sources have a row, through the builder."""
    table = B.table_rows()
    for sid in ("cfs", "gfs-gdex"):
        row = B.row_for(sid, table)
        assert not row.passthrough and row.moisture_scaling == "knots" and row.about
        assert row.substitutes["tref"] == "skin-over-water" and row.substitutes["sfcr"] == "gfs-donor"


def test_cfs_is_fetched_from_noaas_bucket_first_with_the_records_the_start_reads():
    """NCEI holds CFS days late and names its index .grib2.inv (the row said .inv: HTTP 404 for every cycle)."""
    row = B.table_rows()["cfs"]
    product = row["products"][0]
    assert product["url"][0].startswith("https://noaa-cfs-pds.s3.amazonaws.com/cdas.{yyyymmdd}/")
    assert product["index"]["url"][0].endswith("pgrbh00.grib2.idx")
    assert product["index"]["url"][1].endswith("pgrbh00.grib2.inv")
    select = json.dumps(product["index"]["select"])
    for name in ("O3MR", "SOILL", "ICETK", "CNWAT", "SOTYP"):
        assert name in select
    series = row["surface_series"]["products"][0]
    assert series["index"]["url"][1].endswith(".grib2.inv")


def test_cfs_reaches_every_era_of_nceis_archive():
    """NCEI names CFS's index .grib2.inv on recent days, .inv on older ones (2019 and 2023 checked) and has none on
    the oldest (2011): each NCEI address is tried with each name, then read whole.  Before: a 2019 start stopped
    with HTTP 404 though NCEI holds the file."""
    from woof.hex import init_sources as src
    for product in (B.table_rows()["cfs"]["products"][0], B.table_rows()["cfs"]["surface_series"]["products"][0]):
        urls, indexes = product["url"], product["index"]["url"]
        assert len(urls) == len(indexes) + 1 and len(set(urls[1:])) == 1
        assert [i.rsplit(".pgrbh00", 1)[1] for i in indexes] == [".grib2.idx", ".grib2.inv", ".inv"]
    plan = src.plan_products(B.table_rows()["cfs"], src.Cycle.parse("2011-04-02T18"), None)[0]
    assert plan.url_mirrors[-1].endswith("/2011/201104/20110402/cdas1.t18z.pgrbh00.grib2")
    assert len(plan.url_mirrors) == len(plan.index_mirrors) + 1          # the last NCEI address is read whole


def test_gdex_is_read_through_osdf_first():
    """data.gdex.ucar.edu's certificate chain did not verify on the hosts tested; the OSDF route verifies."""
    row = B.table_rows()["gfs-gdex"]
    for product in (row["products"][0], row["surface_series"]["products"][0]):
        assert product["url"][0].startswith("https://osdf-director.osg-htc.org/ncar/gdex/d084001/")
        assert product["url"][1].startswith("https://data.gdex.ucar.edu/d084001/")


# ------------------------------------------------------------------------------------------------ soil
def test_zobler_knots_are_noahs_wilting_and_reference_points():
    """Noah's formulas on Zobler's parameters give the reference values the CCPP table lists beside them."""
    k = R.zobler_knots()
    assert k.shape == (9, 4) and np.all(k[:, 0] == 0) and np.all(np.diff(k, axis=1) > 0)
    assert np.allclose(k[:, 2], [0.248, 0.368, 0.398, 0.281, 0.321, 0.361, 0.293, 0.301, 0.248], atol=1.5e-3)
    assert np.allclose(k[:, 1], [0.029, 0.119, 0.139, 0.047, 0.100, 0.103, 0.069, 0.066, 0.029], atol=1.5e-3)
    assert np.allclose(k[:, 3], R.ZOBLER["maxsmc"])


def test_the_soil_type_system_is_read_from_the_file():
    land = np.ones((1, 3), bool)
    assert R.soil_system(np.array([[1.0, 9.0, 4.4]]), land) == "zobler"           # CFSv2, GFS before v16
    assert R.soil_system(np.array([[1.0, 16.0, 12.0]]), land) == "statsgo"        # GFS v16 on
    with pytest.raises(ValueError, match="no value on land"):
        R.soil_system(np.array([[3.0, 3.0, 3.0]]), np.zeros((1, 3), bool))


def test_each_point_takes_its_own_types_knots_and_water_or_land_ice_none():
    sotyp = np.array([[2.0, 9.0, 3.4, 0.0]])
    land = np.array([[True, True, True, False]])
    knots, usable = R.soil_knots_for(sotyp, land, "zobler")
    assert usable.tolist() == [[True, False, True, False]]
    assert np.allclose(knots[0, 0], R.zobler_knots()[1]) and np.allclose(knots[0, 2], R.zobler_knots()[2])
    assert np.isnan(knots[0, 1]).all() and np.isnan(knots[0, 3]).all()
    knots, usable = R.soil_knots_for(np.array([[1.0, 16.0]]), np.ones((1, 2), bool), "statsgo", statsgo=STATSGO)
    assert usable.tolist() == [[True, False]] and np.allclose(knots[0, 0], STATSGO[0])


def test_land_ice_gives_no_soil_moisture_and_keeps_its_temperature():
    sf = B.SourceFields(lat=np.array([0.0]), lon=np.array([0.0, 120.0, 240.0]), land_fraction=np.ones((1, 3)),
                        soil_bounds_m=((0, .1),), soil_temperature=np.full((1, 1, 3), 260.0),
                        soil_moisture=np.array([[[0.3, 1.0, 0.7]]]), soil_liquid=np.array([[[0.3, 0.0, 0.7]]]),
                        soil_knots=np.tile([0.0, 0.1, 0.3, 0.45], (1, 3, 1)))
    usable = np.array([[True, False, True]])          # point 2 is land ice by type; point 3 is a blend (0.7 > 0.468)
    assert R.drop_land_ice(sf, usable, 0.468) == 2
    assert np.isfinite(sf.soil_moisture[0, 0, 0]) and np.isnan(sf.soil_moisture[0, 0, 1:]).all()
    assert np.isnan(sf.soil_liquid[0, 0, 1:]).all() and np.isnan(sf.soil_knots[0, 1:]).all()
    assert np.all(sf.soil_temperature == 260.0)


def test_soil_layers_that_do_not_stack_from_the_surface_are_left_out():
    sf = B.SourceFields(lat=np.array([0.0]), lon=np.array([0.0]), land_fraction=np.ones((1, 1)),
                        soil_bounds_m=((0, .1), (.1, .4), (.1, 2.0), (.4, 1.0), (1.0, 2.0)),
                        soil_temperature=np.arange(5.0).reshape(5, 1, 1), soil_moisture=np.arange(5.0).reshape(5, 1, 1))
    R._contiguous_soil(sf)
    assert sf.soil_bounds_m == ((0, .1), (.1, .4), (.4, 1.0), (1.0, 2.0))
    assert sf.soil_temperature[:, 0, 0].tolist() == [0.0, 1.0, 3.0, 4.0]


# ------------------------------------------------------------------------------------------------ the GRIB2 file
def test_the_extra_records_are_decoded_by_the_engine_decoder_with_the_inits_label(tmp_path, monkeypatch):
    import woof.hex.gfs_v17_start as S
    monkeypatch.setattr(S, "engine_met_intermediate", lambda: Path("/engine/met_intermediate"))
    seen = {}

    def decode(exe, vtable, date, map_source, out, grib):
        seen.update(exe=exe, vtable=Path(vtable).read_text(), date=date, map_source=map_source, grib=grib)
        Path(out).write_bytes(b"x")
    monkeypatch.setattr(R, "_decode", decode)
    receipt = {"decode": {"argv": ["met_intermediate", "--map-source", "ncep-cdas-cfsv2", "--out", "M"]}}
    out = R.decode_extra(ctx_for(tmp_path, "cfs", None, receipt), tmp_path / "cdas1.t18z.pgrbh00.grib2")
    assert out.name == "EXTRA:2026-12-02_18" and out.read_bytes() == b"x"
    assert seen["map_source"] == "ncep-cdas-cfsv2" and seen["date"] == "2026-12-02_18:00:00"
    for name in ("WEASD", "SNOD", "CNWAT", "ICETK", "ICETMP", "SOTYP", "T2", "Q2", "SL000010", "O3MR"):
        assert f"| {name} " in seen["vtable"]
    assert not list(tmp_path.glob("Vtable.*")) and not list(tmp_path.glob(".EXTRA*"))


def _grib_case(tmp_path, *, sotyp, snow_doubled=True):
    shape = (2, 2)
    met = met_file(tmp_path / "MET", [
        ("LANDSEA", 200100.0, [[1.0, 0.0], [1.0, 1.0]]), ("SKINTEMP", 200100.0, np.full(shape, 280.0)),
        ("SEAICE", 200100.0, np.zeros(shape)), ("SOILHGT", 200100.0, np.full(shape, 100.0)),
        ("SNOW", 200100.0, np.full(shape, 20.0 if snow_doubled else 10.0)), ("SNOWH", 200100.0, np.full(shape, 0.3)),
        *[(f"ST{a:03d}{b:03d}", 200100.0, np.full(shape, 275.0)) for a, b in ((0, 10), (10, 40), (40, 100), (100, 200))],
        *[(f"SM{a:03d}{b:03d}", 200100.0, [[0.3, np.nan], [1.0, 0.25]]) for a, b in ((0, 10), (10, 40), (40, 100),
                                                                                    (100, 200))]])
    extra = met_file(tmp_path / "EXTRA", [
        ("WEASD", 200100.0, np.full(shape, 10.0)), ("SNOD", 200100.0, np.full(shape, 0.1)),
        ("CNWAT", 200100.0, np.full(shape, 0.2)), ("ICETK", 200100.0, np.zeros(shape)),
        ("T2", 200100.0, np.full(shape, 279.0)), ("Q2", 200100.0, np.full(shape, 0.004)),
        ("SOTYP", 200100.0, sotyp),
        *[(f"SL{a:03d}{b:03d}", 200100.0, np.full(shape, 0.2)) for a, b in ((0, 10), (10, 40), (40, 100), (100, 200))],
        ("O3MR", 5000.0, np.full(shape, 1e-6))])
    return met, extra


def test_snow_water_is_the_published_record_not_the_doubled_snow(tmp_path):
    """The ncep-gfs decode doubles SNOW (measured: 2.000 on GDEX 2 Dec 18Z); the row reads WEASD as published."""
    met, extra = _grib_case(tmp_path, sotyp=[[2.0, 0.0], [9.0, 3.0]])
    sf = R.from_grib_file(ctx_for(tmp_path, "cfs", met, {}), extra)
    assert np.allclose(sf.fields["weasd"], 10.0) and np.allclose(sf.fields["snod"], 0.1)
    assert np.allclose(sf.fields["tmp2m"], 279.0) and np.allclose(sf.fields["cnwat"], 0.2)
    assert "tisfc" not in sf.fields          # CFS has no ice temperature: skin-over-ice, named in the first lines


def test_snow_on_water_and_ice_where_cfs_publishes_no_depth_takes_gfs_v17s_own_depth(tmp_path):
    """CFS publishes SNOD over land only (a bitmap masks every water and sea-ice point; 2 Dec 2026 18Z: 171,920 of
    259,920) while WEASD covers the sea ice.  Before the fix those points reached the builder with no depth and took
    its 100 kg m-3 fallback (559,823 donor points).  Now: sea ice and water at GFS v17's sea-ice density (330 kg m-3),
    land with zero depth at its Noah-MP cold-start rule (weasd / 1000 m), published land depth as published."""
    met, _ = _grib_case(tmp_path, sotyp=[[2.0, 0.0], [9.0, 3.0]])
    shape = (2, 2)
    masked = 1.0e20                                   # how the engine decoder writes a bitmapped point
    extra = met_file(tmp_path / "EXTRA-MASKED", [
        ("WEASD", 200100.0, [[10.0, 66.0], [33.0, 0.0]]),           # land, sea ice, land, land
        ("SNOD", 200100.0, [[0.1, masked], [0.0, 0.0]]),
        ("CNWAT", 200100.0, np.full(shape, 0.2)), ("ICETK", 200100.0, np.zeros(shape)),
        ("T2", 200100.0, np.full(shape, 279.0)), ("Q2", 200100.0, np.full(shape, 0.004)),
        ("SOTYP", 200100.0, [[2.0, 0.0], [9.0, 3.0]]),
        *[(f"SL{a:03d}{b:03d}", 200100.0, np.full(shape, 0.2)) for a, b in ((0, 10), (10, 40), (40, 100), (100, 200))],
        ("O3MR", 5000.0, np.full(shape, 1e-6))])
    sf = R.from_grib_file(ctx_for(tmp_path, "cfs", met, {}), extra)
    snod = sf.fields["snod"]
    assert snod[0, 0] == pytest.approx(0.1)                     # published land depth, as published
    assert snod[0, 1] == pytest.approx(66.0 / 330.0)            # sea ice: GFS v17 sfc_sice's 330 kg m-3
    assert snod[1, 0] == pytest.approx(33.0 / 1000.0)           # land, zero depth: Noah-MP cold start weasd / 1000
    assert snod[1, 1] == 0.0                                    # no snow water, no depth
    assert "1 water and sea-ice points at 330 kg m-3" in sf.notes[0] and "1 land points at 1000 kg m-3" in sf.notes[0]
    got, made = R.snow_depth_where_unpublished(np.array([5.0, 0.0, np.nan]), np.array([np.nan, np.nan, np.nan]),
                                               np.array([False, False, True]))
    assert got[0] == pytest.approx(5.0 / 330.0) and got[1] == 0.0 and np.isnan(got[2])
    assert made == {"water_and_ice": 1, "land": 0}


def test_the_grib_file_hands_over_soil_with_its_own_types_knots_and_its_ozone(tmp_path):
    met, extra = _grib_case(tmp_path, sotyp=[[2.0, 0.0], [9.0, 3.0]])
    sf = R.from_grib_file(ctx_for(tmp_path, "cfs", met, {}), extra)
    assert sf.soil_bounds_m == ((0.0, 0.1), (0.1, 0.4), (0.4, 1.0), (1.0, 2.0))
    assert np.allclose(sf.soil_knots[0, 0], R.zobler_knots()[1])         # type 2
    assert np.isnan(sf.soil_moisture[:, 1, 0]).all()                     # land ice (type 9, moisture 1.0)
    assert np.allclose(sf.soil_liquid[:, 0, 0], 0.2) and sf.ozone == B.Ozone("met", extra)
    assert "Zobler" in sf.notes[0]


def test_gfs_gdex_at_a_forecast_lead_or_without_its_sfcanl_reads_the_grib_file(tmp_path):
    sfc = tmp_path / "gfs.t18z.sfcanl.nc"
    sfc.write_bytes(b"CDF")
    ctx = ctx_for(tmp_path, "gfs-gdex", None, {"lead_hours": 0, "products": [{"file": str(sfc)}]})
    assert R.same_cycle_sfcanl(ctx) == sfc
    ctx.receipt["lead_hours"] = 6
    assert R.same_cycle_sfcanl(ctx) is None
    assert R.same_cycle_sfcanl(ctx_for(tmp_path, "gfs-gdex", None, {"products": []})) is None


def test_gfs_gdex_with_its_cycles_sfcanl_starts_from_that_analysis_unchanged(tmp_path, monkeypatch):
    """The surface analysis on its own grid, with knots of its own types from the target's table: through the
    builder, every soil and surface value at a GFS point comes back as it was (the gfs start, from the GDEX copy)."""
    from netCDF4 import Dataset
    monkeypatch.setattr(R, "statsgo_knots", lambda: STATSGO)
    lat, lon = np.array([60.0, 0.0, -60.0]), np.array([0.0, 90.0, 180.0, 270.0])
    land = np.array([[2, 0, 1, 1], [1, 1, 0, 0], [1, 0, 0, 1]], np.float32)
    rng = np.random.default_rng(3)
    values = {"sotyp": np.where(land == 1, [[0, 0, 2, 16], [1, 3, 0, 0], [2, 0, 0, 1]], 0).astype(float),
              "icec": np.where(land == 2, 0.9, 0.0), "tmpsfc": 250 + 40 * rng.random(land.shape)}
    values["vtype"] = np.where(values["sotyp"] == 16, 15.0, 7.0)
    for i in range(1, 5):
        values[f"soilw{i}"] = np.where(values["sotyp"] == 16, 1.0, 0.1 + 0.2 * rng.random(land.shape))
        values[f"soill{i}"] = values[f"soilw{i}"] * 0.9
        values[f"soilt{i}"] = 260 + 20 * rng.random(land.shape)
    sfc = tmp_path / "gfs.t18z.sfcanl.nc"
    write_sfcanl(sfc, lat, lon, land, values)
    extra = met_file(tmp_path / "EXTRA", [("O3MR", 5000.0, np.full((2, 2), 1e-6))])
    sf = R.from_sfcanl(ctx_for(tmp_path, "gfs-gdex", None, {}), sfc, extra)
    row = B.row_for("gfs-gdex")
    table = {"knots": STATSGO, "bexp": np.full(19, 4.0), "psisat": np.full(19, 0.2)}
    out = tmp_path / "donor.nc"
    rep = B.build_donor(row, sf, sfc, out, remap=cpu_remap, soil_table=table)
    assert rep["substitutes"] == {} and sf.ozone == B.Ozone("met", extra)
    soil = (land == 1) & (values["sotyp"] != 16)
    with Dataset(out) as d:
        for name in ("tmpsfc", "icec", "land"):
            assert np.allclose(d[name][0], np.asarray(values.get(name, land), np.float32)), name
        for i in range(1, 5):
            for p in ("soilw", "soill", "soilt"):
                assert np.allclose(np.asarray(d[f"{p}{i}"][0])[soil], np.float32(values[f"{p}{i}"])[soil]), (p, i)


def test_a_file_older_than_gfs_v16_with_no_soil_type_takes_zoblers_map(tmp_path, monkeypatch):
    """GDEX's 0.25 degree GFS of 2015-2018 carries no SOTYP (seen on 2 Dec 2018 18Z: the start stopped). GFS before
    v16 ran Noah on Zobler's types, so the row reads them from NOAA's map; after v16 a missing type still stops."""
    met, extra = _grib_case(tmp_path, sotyp=[[2.0, 0.0], [9.0, 3.0]])
    no_type = met_file(tmp_path / "EXTRA2", [r for r in [
        ("WEASD", 200100.0, np.full((2, 2), 10.0)), ("O3MR", 5000.0, np.full((2, 2), 1e-6))]])
    seen = {}

    def zmap(ctx, lat, lon, fetch=None):
        seen["grid"] = (tuple(lat), tuple(lon))
        return np.array([[5.0, 0.0], [5.0, 4.0]])
    monkeypatch.setattr(R, "zobler_map", zmap)
    ctx = ctx_for(tmp_path, "gfs-gdex", met, {})
    ctx.valid = datetime(2018, 12, 2, 18, tzinfo=timezone.utc)
    sf = R.from_grib_file(ctx, no_type)
    assert seen["grid"] == ((10.0, -10.0), (0.0, 180.0))
    assert np.allclose(sf.soil_knots[0, 0], R.zobler_knots()[4]) and np.allclose(sf.soil_knots[1, 1], R.zobler_knots()[3])
    assert "global_soiltype.1x1.grb" in sf.notes[0]
    ctx.valid = datetime(2021, 6, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="no soil type"):
        R.from_grib_file(ctx, no_type)


def test_zoblers_map_is_sampled_at_the_nearest_point_with_water_filled_from_land():
    ring = np.zeros((5, 5)); ring[2, 2] = 3.0
    filled = R.fill_water(ring, passes=1)                  # one ring a pass: the next ring stays water
    assert (filled[1:4, 1:4] == 3).all() and filled[0, 0] == 0 and filled[4, 2] == 0
    assert (R.fill_water(ring, passes=2) == 3).all()
    types = np.array([[0, 0, 0, 0], [0, 3, 0, 0], [0, 0, 0, 7]], float)
    map_lat, map_lon = np.array([1.0, 0.0, -1.0]), np.array([-1.5, -0.5, 0.5, 1.5])
    got = R.sample_map(map_lat, map_lon, types, np.array([0.9, -0.8]), np.array([359.4, 1.4]))
    assert got.tolist() == [[0.0, 0.0], [0.0, 7.0]] and R.sample_map(map_lat, map_lon, types, [0.1], [-0.6])[0, 0] == 3


def test_zoblers_map_is_fetched_once_and_decoded_by_the_engine_decoder(tmp_path, monkeypatch):
    import woof.hex.gfs_v17_start as S
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv("WOOF_OFFLINE", raising=False)
    monkeypatch.setattr(S, "engine_met_intermediate", lambda: Path("/engine/met_intermediate"))
    fetched, decoded = [], {}

    def fetch(url, out):
        fetched.append(url); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(b"GRIB")

    def decode(exe, vtable, date, map_source, out, grib):
        decoded.update(vtable=Path(vtable).read_text(), grib=grib)
        met_file(Path(out), [("SOTYP", 200100.0, [[2.0, 2.0], [9.0, 0.0]])], lat0=45.0, dlat=-90.0, lon0=0.0, dlon=180.0)
    monkeypatch.setattr(R, "_decode", decode)
    ctx = ctx_for(tmp_path, "gfs-gdex", None, {})
    got = R.zobler_map(ctx, np.array([40.0, -40.0]), np.array([10.0, 170.0]), fetch=fetch)
    assert fetched == [R.ZOBLER_MAP_URL] and Path(decoded["grib"]).name == "global_soiltype.1x1.grb"
    assert "| SOTYP " in decoded["vtable"] and "| WEASD " not in decoded["vtable"]
    assert got[0].tolist() == [2.0, 2.0] and got[1, 0] == 9.0 and got[1, 1] in (2.0, 9.0)   # water took land's
    R.zobler_map(ctx, np.array([0.0]), np.array([0.0]), fetch=fetch)
    assert len(fetched) == 1
