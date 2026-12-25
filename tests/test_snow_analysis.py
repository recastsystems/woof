"""Observed snow analysis at the start (woof/ingest/snow_analysis.py)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import gzip
import io
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ingest import snow_analysis as sa

DATE = datetime(2023, 4, 27, 6, tzinfo=timezone.utc)
X0, Y0, RES = -110.0, 40.0, 0.01


def _header(code: str) -> str:
    return "\n".join([
        f"Description: synthetic {code}",
        "Data units: Meters / 1000.000000",
        "Data bytes per pixel: 2",
        "Data intercept: 0.0",
        "Data slope: 1.0",
        "No data value: -9999.0",
        "Number of columns: 40",
        "Number of rows: 30",
        f"Benchmark x-axis coordinate: {X0}",
        f"Benchmark y-axis coordinate: {Y0}",
        f"X-axis resolution: {RES}",
        f"Y-axis resolution: {RES}",
    ]) + "\n"


def _tar(path, swe_mm, depth_mm):
    row = sa.load_rules()["analyses"][0]
    with tarfile.open(path, "w") as archive:
        for key, values in (("snow_water", swe_mm), ("snow_depth", depth_mm)):
            stem = sa._fill(row["members"][key], DATE)
            for suffix, payload in ((".txt.gz", _header(key).encode()),
                                    (".dat.gz", values.astype(">i2").tobytes())):
                data = gzip.compress(payload)
                info = tarfile.TarInfo(stem + suffix)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


@pytest.fixture
def cached(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_SNOW_ANALYSIS_CACHE", str(tmp_path))
    monkeypatch.delenv("WOOF_SNOW_ANALYSIS", raising=False)
    swe = np.full((30, 40), 500, np.int16)
    swe[:, 20:] = 100
    swe[0:5, 0:5] = -9999
    depth = (swe.astype(np.int32) * 2).astype(np.int16)
    depth[swe < 0] = -9999
    (tmp_path / "snodas-conus").mkdir()
    _tar(tmp_path / "snodas-conus" / "SNODAS_20230427.tar", swe, depth)
    return tmp_path


def _context(lat, lon, hour=12):
    grid = SimpleNamespace(latlon_mass=lambda: (lat, lon))
    return SimpleNamespace(valid_time=datetime(2023, 4, 27, hour), latitude=lat, longitude=lon,
                           grid=grid)


def _grid(ny=4, nx=6, lat0=39.85, lon0=-109.95, step=0.03):
    lat = lat0 - step * np.arange(ny)[:, None] + 0 * np.arange(nx)[None, :]
    lon = lon0 + step * np.arange(nx)[None, :] + 0 * np.arange(ny)[:, None]
    return lat, lon


def test_analysis_time_is_the_newest_06z_at_or_before_the_start():
    row = sa.load_rules()["analyses"][0]
    assert sa.analysis_time(row, datetime(2023, 4, 27, 12)) == DATE
    assert sa.analysis_time(row, datetime(2023, 4, 27, 3)) == datetime(2023, 4, 26, 6, tzinfo=timezone.utc)
    assert sa.analysis_time(row, datetime(2003, 1, 1, 12)) is None


def test_archive_url_uses_english_month_folders():
    row = sa.load_rules()["analyses"][0]
    assert sa._fill(row["transport"]["url"], DATE).endswith("/2023/04_Apr/SNODAS_20230427.tar")


def test_covered_land_takes_the_footprint_mean_and_density(cached):
    lat, lon = _grid()
    snow = np.full(lat.shape, 7.0, np.float32)
    fields = {"SNOW": snow, "SNOWH": snow * np.float32(0.005)}
    out, receipt = sa.apply_snow_analysis(fields, context=_context(lat, lon),
                                          landmask=np.ones(lat.shape))
    assert receipt["analysis"] == "snodas-conus"
    assert receipt["analysis_time"] == "2023-04-27T06Z"
    # 0.03 deg cells over 0.01 deg pixels: a 3 x 3 (lat) footprint.
    assert np.allclose(out["SNOW"][:, 0], 500.0)
    assert np.allclose(out["SNOWH"][:, 0], 1.0)  # depth 2x SWE in mm: 500 kg m-3
    # The last column sits on the 500/100 edge (pixel 20): one 500 and two
    # 100 pixels across its footprint.
    assert np.allclose(out["SNOW"][:, -1], 700.0 / 3.0)


def test_water_and_land_far_from_the_analysis_keep_the_forcing_exactly(cached):
    lat, lon = _grid()
    lat[0, 0], lon[0, 0] = 39.98, -109.98      # inside the no-data corner
    lat[1, 1], lon[1, 1] = 45.0, -100.0        # off the analysis grid
    snow = np.linspace(1, 24, lat.size).reshape(lat.shape).astype(np.float32)
    land = np.ones(lat.shape)
    land[2, 2] = 0.0
    out, receipt = sa.apply_snow_analysis({"SNOW": snow, "SNOWH": snow * np.float32(0.004)},
                                          context=_context(lat, lon), landmask=land)
    for j, i in ((1, 1), (2, 2)):
        assert out["SNOW"][j, i] == np.float64(snow[j, i])
        assert out["SNOWH"][j, i] == np.float64(snow[j, i] * np.float32(0.004))
    assert receipt["land_cells_not_covered"] == 2
    # Beside the analysis the source's snow takes its correction, five times the source's own at most.
    assert receipt["cells_eased_beyond_the_edge"] == 1
    assert out["SNOW"][0, 0] == 5.0 * np.float64(snow[0, 0])


def test_era5_snow_ec_gets_the_forcing_depth_rule_where_not_covered(cached):
    lat, lon = _grid()
    lat[0, 0], lon[0, 0] = 45.0, -100.0
    ec = np.full(lat.shape, 0.2, np.float32)
    out, receipt = sa.apply_snow_analysis({"SNOW_EC": ec}, context=_context(lat, lon),
                                          landmask=np.ones(lat.shape))
    assert receipt["replaced"] == "SNOW_EC"
    expected = 1000.0 * np.float64(ec[0, 0])
    assert out["SNOW"][0, 0] == expected
    assert out["SNOWH"][0, 0] == expected / 1000.0 * 5.0


def test_opt_out_returns_the_input_mapping_untouched(cached, monkeypatch):
    monkeypatch.setenv("WOOF_SNOW_ANALYSIS", "off")
    lat, lon = _grid()
    fields = {"SNOW": np.ones(lat.shape)}
    out, receipt = sa.apply_snow_analysis(fields, context=_context(lat, lon))
    assert out is fields
    assert receipt["analysis"].startswith("off")


def test_domain_outside_coverage_is_not_fetched(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_SNOW_ANALYSIS_CACHE", str(tmp_path))
    monkeypatch.delenv("WOOF_SNOW_ANALYSIS", raising=False)
    lat, lon = _grid(lat0=50.0, lon0=10.0)  # Europe
    fields = {"SNOW": np.ones(lat.shape)}
    out, receipt = sa.apply_snow_analysis(fields, context=_context(lat, lon))
    assert out is fields
    assert "outside its coverage" in receipt["analysis"]
    assert not any(tmp_path.iterdir())


def test_unpublished_newest_analysis_falls_back_to_the_previous_one(cached, monkeypatch):
    # NSIDC posts the 06Z analysis at ~14:00Z: a 12Z start's same-day file
    # is a 404, so the run takes the previous day's 06Z (30 h old), not the
    # forcing's snow.
    real_fetch = sa._fetch

    def fetch(row, date, root):
        if date.day == 28:
            raise OSError("HTTP Error 404: Not Found")
        return real_fetch(row, date, root)

    monkeypatch.setattr(sa, "_fetch", fetch)
    row = sa.load_rules()["analyses"][0]
    start = datetime(2023, 4, 28, 13)
    assert sa.analysis_times(row, start)[:2] == [
        datetime(2023, 4, 28, 6, tzinfo=timezone.utc), DATE]
    lat, lon = _grid()
    fields = {"SNOW": np.ones(lat.shape)}
    context = SimpleNamespace(valid_time=start, latitude=lat, longitude=lon,
                              grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)))
    out, receipt = sa.apply_snow_analysis(fields, context=context)
    assert receipt["analysis_time"] == "2023-04-27T06Z"
    assert "404" in receipt["newer_analyses_unreadable"][0]
    assert out["SNOW"].max() == pytest.approx(500.0)


# The 3 km cell over Mount Rainier's summit glaciers that refused every GFS
# start of the HRRR recipe's US region (2026-11-27 and 2026-11-29 12Z):
# SNODAS's 2026-11-27 06Z rasters around it, recorded raw (int16 mm, 11
# pixels at the 2-byte store's 32 767 maximum), with the 13 x 13 block of
# the region's own mass points and the snow it carried before and after the
# analysis (tests/fixtures/snodas_rainier_20261127.README.md).
RAINIER = Path(__file__).resolve().parent / "fixtures" / "snodas_rainier_20261127.npz"
RAINIER_DATE = datetime(2026, 11, 27, 6, tzinfo=timezone.utc)


def _rainier_cache(root, swe_mm=None):
    case = np.load(RAINIER)
    swe = case["snodas_swe_mm"] if swe_mm is None else swe_mm
    depth = case["snodas_depth_mm"]
    ny, nx = swe.shape
    row = sa.load_rules()["analyses"][0]
    head = "\n".join([
        "Data units: Meters / 1000.000000", "Data bytes per pixel: 2",
        "Data intercept: 0.0", "Data slope: 1.0", "No data value: -9999.0",
        "Maximum data value: 32767.0000000000",
        f"Number of columns: {nx}", f"Number of rows: {ny}",
        f"Benchmark x-axis coordinate: {float(case['snodas_x0'])!r}",
        f"Benchmark y-axis coordinate: {float(case['snodas_y0'])!r}",
        f"X-axis resolution: {float(case['snodas_res_x'])!r}",
        f"Y-axis resolution: {float(case['snodas_res_y'])!r}"]) + "\n"
    (root / "snodas-conus").mkdir()
    with tarfile.open(root / "snodas-conus" / "SNODAS_20261127.tar", "w") as archive:
        for key, values in (("snow_water", swe), ("snow_depth", depth)):
            stem = sa._fill(row["members"][key], RAINIER_DATE)
            for suffix, payload in ((".txt.gz", head.encode()),
                                    (".dat.gz", np.asarray(values).astype(">i2").tobytes())):
                data = gzip.compress(payload)
                info = tarfile.TarInfo(stem + suffix)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return case


def _rainier_start(case):
    lat, lon = case["lat"], case["lon"]
    context = SimpleNamespace(valid_time=datetime(2026, 11, 27, 12), latitude=lat,
                              longitude=lon, grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)))
    fields = {"SNOW": case["gfs_snow"], "SNOWH": case["gfs_snowh"]}
    return sa.apply_snow_analysis(fields, context=context, landmask=case["landmask"])


def _soil_fields(snow_fields):
    shape = np.shape(next(iter(snow_fields.values())))
    fields = {"LANDSEA": np.ones(shape), "SKINTEMP": np.full(shape, 265.0),
              "TMN": np.full(shape, 272.0), **snow_fields}
    for name in ("ST000007", "ST007028", "ST028100", "ST100289"):
        fields[name] = np.full(shape, 268.0)
    for name in ("SM000007", "SM007028", "SM028100", "SM100289"):
        fields[name] = np.full(shape, 0.3)
    return fields, np.full(shape, 6.0)


def test_rainier_glacier_store_is_admitted_as_the_analysis_gives_it(tmp_path, monkeypatch):
    """SNODAS's store on permanent ice is a value, not a unit error.

    Before, the snow-water ceiling (20 000 kg m-2) refused this one cell of
    1 446 412 and with it every GFS start of the HRRR recipe's US region.
    real.exe bounds SNOW nowhere (module_initialize_real.F v4.6.1 :517-543),
    so the start carries the analysis's value as it gives it.
    """
    from woof.ingest.soil import preprocess_noah_soil

    monkeypatch.setenv("WOOF_SNOW_ANALYSIS_CACHE", str(tmp_path))
    monkeypatch.delenv("WOOF_SNOW_ANALYSIS", raising=False)
    case = _rainier_cache(tmp_path)
    out, receipt = _rainier_start(case)
    assert receipt["analysis_time"] == "2026-11-27T06Z"
    # The footprint mean the region's run itself carried into the gate.
    assert out["SNOW"][6, 6] == pytest.approx(25358.066666666666, abs=1e-9)
    np.testing.assert_allclose(out["SNOW"], case["run_snow"], rtol=0, atol=1e-9)
    fields, soil_type = _soil_fields({"SNOW": out["SNOW"], "SNOWH": out["SNOWH"]})
    soil = preprocess_noah_soil(fields, soil_type=soil_type)
    np.testing.assert_array_equal(soil.snow_water, out["SNOW"])
    np.testing.assert_array_equal(soil.snow_depth, out["SNOWH"])


def test_a_footprint_wholly_at_the_store_maximum_is_admitted(tmp_path, monkeypatch):
    """The ceiling sits one past the largest value the analysis can store.

    A footprint of nothing but 32 767 mm pixels maps to 32 767 kg m-2 give
    or take a rounding, and the depth real.exe's 5:1 rule derives from it
    (163.835 m) is inside the depth bound, the same column at 200 kg m-3.
    """
    from woof.ingest.soil import preprocess_noah_soil

    monkeypatch.setenv("WOOF_SNOW_ANALYSIS_CACHE", str(tmp_path))
    monkeypatch.delenv("WOOF_SNOW_ANALYSIS", raising=False)
    shape = np.load(RAINIER)["snodas_swe_mm"].shape
    case = _rainier_cache(tmp_path, swe_mm=np.full(shape, 32767, np.int16))
    out, _ = _rainier_start(case)
    assert out["SNOW"].max() == pytest.approx(32767.0)
    fields, soil_type = _soil_fields({"SNOW": out["SNOW"]})
    soil = preprocess_noah_soil(fields, soil_type=soil_type)
    np.testing.assert_array_equal(soil.snow_water, out["SNOW"])
    assert soil.snow_depth.max() == pytest.approx(163.835)


def test_rainier_snow_read_as_metres_is_still_refused(tmp_path, monkeypatch):
    """Watched firing on the real field: the gate still names a factor of 1000.

    The same start's snow water handed on under a name that means metres
    (ERA5's SNOW_EC) is the unit error the ceiling exists for, and it is
    refused with its numbers.
    """
    from woof.ingest.soil import preprocess_noah_soil

    case = np.load(RAINIER)
    fields, soil_type = _soil_fields({"SNOW_EC": case["run_snow"]})
    with pytest.raises(ValueError, match="plausibility ceiling of 32768 kg m-2"):
        preprocess_noah_soil(fields, soil_type=soil_type)


def _ims(monkeypatch, bare, covered, *, asked=None, sea=0, ice=0):
    """The daily snow map with ``bare``/``covered`` (and ``sea``/``ice``) pixel counts for every cell asked about."""

    from woof.ingest import lake_ice

    seen = SimpleNamespace(path="map", valid_time=datetime(2026, 12, 19), identity=lambda: {"provider": "ims-1km"},
                           source=SimpleNamespace(pixel_m=1000.0))
    monkeypatch.delenv("WOOF_SNOW_ANALYSIS", raising=False)
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", lambda *_a, **_k: (seen, []))

    def codes(path, lat, lon, *, radius):
        if asked is not None:
            asked.append((lat.size, radius))
        counts = np.zeros((lat.size, 5), np.uint32)
        counts[:, 1], counts[:, 2], counts[:, 3], counts[:, 4] = sea, bare, ice, covered
        return counts, None, {}

    monkeypatch.setattr(lake_ice, "sample_ims_codes", codes)


def _tibet(name="SNOW_EC"):
    lat, lon = _grid(lat0=33.0, lon0=90.0, step=0.1)
    fields = {name: np.full(lat.shape, 0.006 if name == "SNOW_EC" else 6.0), "SNOWH": np.full(lat.shape, 0.03),
              "SKINTEMP": np.full(lat.shape, 262.0), "LANDSEA": np.ones(lat.shape),
              "SOURCE_OROGRAPHY": np.full(lat.shape, 4800.0)}
    fields["SOURCE_OROGRAPHY"][0] = 900.0           # ECMWF's analysis has read the map there
    fields[name][1] *= 20.0                         # a real pack
    return fields, SimpleNamespace(valid_time=datetime(2026, 11, 27, 0), latitude=lat, longitude=lon)


@pytest.mark.parametrize("covered,left", [(0, 0.0), (15, 0.3), (50, 1.0), (90, 1.0)])
def test_era5_thin_snow_on_high_ground_is_kept_as_far_as_the_map_sees_it(monkeypatch, covered, left):
    """A few millimetres over most of Tibet, where the map has bare ground, started 2 m air up to 12 C too cold."""

    asked = []
    _ims(monkeypatch, 100 - covered, covered, asked=asked)
    fields, context = _tibet()
    out, receipt = sa.apply_snow_analysis(fields, context=context)
    np.testing.assert_allclose(out["SNOW_EC"][2:], 0.006 * left)
    np.testing.assert_allclose(out["SNOWH"][2:], 0.03 * left)
    np.testing.assert_array_equal(out["SNOW_EC"][:2], fields["SNOW_EC"][:2])
    assert asked == [(12, 14)]                      # 28 km of the 1 km map round each of the thin, high cells
    assert receipt["high_ground"]["cells_lowered"] == (12 if left < 1.0 else 0)


def test_another_source_keeps_its_snow_on_high_ground(monkeypatch):
    _ims(monkeypatch, 100, 0)
    fields, context = _tibet("SNOW")
    out, receipt = sa.apply_snow_analysis(fields, context=context)
    assert out is fields and "high_ground" not in receipt


def _norway():
    lat, lon = _grid(lat0=61.6, lon0=5.03, step=0.03)
    fields = {"SNOW": np.full(lat.shape, 19.5), "SNOWH": np.full(lat.shape, 0.1),
              "SKINTEMP": np.full(lat.shape, 279.0), "LANDSEA": np.ones(lat.shape)}
    fields["SKINTEMP"][0] = 272.0      # may have snowed since the map
    fields["LANDSEA"][1] = 0.0
    return fields, SimpleNamespace(valid_time=datetime(2026, 12, 19, 12), latitude=lat, longitude=lon)


def test_snow_on_warm_coast_the_map_sees_as_sea_is_taken_away(monkeypatch):
    """ECMWF's mountain snow lay on 47 F Floro, whose map pixels are all sea, and the station ran 8 F too cold."""

    asked = []
    _ims(monkeypatch, 0, 0, sea=9, asked=asked)
    fields, context = _norway()
    out, receipt = sa.apply_snow_analysis(fields, context=context)
    assert (out["SNOW"][2:] == 0.0).all() and (out["SNOWH"][2:] == 0.0).all()
    assert (out["SNOW"][:2] == 19.5).all() and (out["SNOWH"][:2] == 0.1).all()
    assert receipt["coast"]["cells_cleared"] == 12 == asked[0][0]
    assert (fields["SNOW"] == 19.5).all()


@pytest.mark.parametrize("bare,covered,ice", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (9, 0, 0)])
def test_snow_stays_where_the_map_sees_land_or_ice(monkeypatch, bare, covered, ice):
    """Bare land on the map is not enough: taking snow off it made a March day's stations worse."""

    _ims(monkeypatch, bare, covered, sea=9 - bare - covered - ice, ice=ice)
    fields, context = _norway()
    out, receipt = sa.apply_snow_analysis(fields, context=context)
    assert out is fields and receipt["coast"]["cells_cleared"] == 0


def test_an_unreadable_snow_map_keeps_the_coastal_snow_and_says_so(monkeypatch, capsys):
    from woof.ingest import lake_ice

    _ims(monkeypatch, 0, 0, sea=9)
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", lambda *_a, **_k: (None, ["HTTP 404"]))
    fields, context = _norway()
    out, receipt = sa.apply_snow_analysis(fields, context=context)
    assert out is fields and "HTTP 404" in receipt["coast"]["map"]
    assert "HTTP 404" in capsys.readouterr().err


def test_the_opt_out_leaves_the_coastal_snow(monkeypatch):
    _ims(monkeypatch, 0, 0, sea=9)
    monkeypatch.setenv("WOOF_SNOW_ANALYSIS", "off")
    fields, context = _norway()
    assert sa.apply_snow_analysis(fields, context=context)[0] is fields


# --- The analysis carried to the hour of the start -------------------------------------------------------------------

HRRR = dict(template=30, nx=60, ny=60, lat1=39.0, lon1=-111.0, dlat=3000.0, dlon=3000.0, latin1=38.5, latin2=38.5,
            lov=-110.0, scan_mode=64)


@pytest.fixture(autouse=True)
def _no_hourly_analysis_from_the_network(monkeypatch):
    """A test of this file reads no hourly analysis from the network; :func:`_hourly` gives one."""

    def refuse(carry, hour, names, root):
        raise OSError("no network in this test")
    monkeypatch.setattr(sa, "_carry_file", refuse)


def _hourly(monkeypatch, hours):
    """Hourly analyses by hour: {hour: {air, dew (C), water (kg m-2), depth (m)}}; the hours asked for are returned."""

    asked = []

    def file(carry, hour, names, root):
        asked.append(hour)
        if hour not in hours:
            raise OSError("404")
        return SimpleNamespace(hour=hour, name=str(hour), unlink=lambda missing_ok: None)

    def decode(path, names):
        row = {"air": -5.0, "dew": -8.0, "water": 0.0, "depth": 0.0, **hours[path.hour]}
        flat = {name: np.full((60, 60), row[name] + (273.15 if name in ("air", "dew") else 0.0))
                for name in names if name != "land"}
        return {**flat, **({"land": np.ones((60, 60))} if "land" in names else {})}, HRRR
    monkeypatch.setattr(sa, "_carry_file", file)
    monkeypatch.setattr(sa, "_carry_decode", decode)
    return asked


def _carry(water, depth, start, lat=39.8, lon=-109.8):
    shape = np.shape(water)
    return sa.carry_to_start(sa.load_rules()["analyses"][0], DATE, start, np.full(shape, lat), np.full(shape, lon),
                             np.asarray(water, float), np.asarray(depth, float))


def test_a_thaw_melts_the_analysis_before_the_start(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (22 December 2026 21Z, lower Michigan): snow gone by the start was laid down."""

    from datetime import timedelta
    hours = {DATE + timedelta(hours=3 * k): {"air": 10.0, "dew": 6.0} for k in range(6)}
    asked = _hourly(monkeypatch, hours)
    water, depth, receipt = _carry([[9.7, 60.0, np.nan]], [[0.054, 0.30, np.nan]], DATE + timedelta(hours=15))
    melt = (4.0 * 10.0 + 2.0 * 6.0) * 15.0 / 24.0
    assert sorted(set(asked)) == sorted(hours)
    np.testing.assert_allclose(water[0, :2], [0.0, 60.0 - melt], atol=1e-6)
    np.testing.assert_allclose(depth[0, :2], [0.0, 0.30 * (60.0 - melt) / 60.0], atol=1e-9)   # its own density
    assert np.isnan(water[0, 2]) and receipt["cells_melted_bare"] == 1 and receipt["cells_with_new_snow"] == 0


def test_snow_that_fell_after_the_analysis_is_added(monkeypatch):
    from datetime import timedelta
    start = DATE + timedelta(hours=6)
    _hourly(monkeypatch, {DATE: {"water": 5.0, "depth": 0.05}, DATE + timedelta(hours=3): {},
                          start: {"water": 17.0, "depth": 0.20}})
    water, depth, receipt = _carry([[0.0, 100.0]], [[0.0, 0.40]], start)
    np.testing.assert_allclose(water, [[12.0, 112.0]], atol=1e-4)
    np.testing.assert_allclose(depth, [[0.15, 0.55]], atol=1e-6)
    assert receipt["cells_with_new_snow"] == 2 and receipt["mean_melted_kg_m2"] == 0.0


def test_a_cold_day_without_snowfall_changes_nothing(monkeypatch):
    from datetime import timedelta
    start = DATE + timedelta(hours=4)
    _hourly(monkeypatch, {DATE: {"water": 30.0, "depth": 0.2}, DATE + timedelta(hours=3): {}, start: {"water": 28.0, "depth": 0.1}})
    water, depth, _ = _carry([[7.0, 500.0]], [[0.05, 1.3]], start)
    np.testing.assert_array_equal(water, [[7.0, 500.0]])
    np.testing.assert_array_equal(depth, [[0.05, 1.3]])


def test_a_start_ahead_of_the_newest_hour_takes_what_there_is(monkeypatch):
    from datetime import timedelta
    hours = {DATE + timedelta(hours=k): {"air": 12.0} for k in (0, 3, 6, 7)}
    _hourly(monkeypatch, hours)
    water, _, receipt = _carry([[60.0]], [[0.3]], DATE + timedelta(hours=9))
    assert receipt["last_hour"] == "2023-04-27T13Z"
    np.testing.assert_allclose(water, [[60.0 - 4.0 * 12.0 * 9.0 / 24.0]], atol=1e-6)


def test_no_hourly_analysis_leaves_the_snow_as_it_was_and_says_so(capsys):
    from datetime import timedelta
    water, depth, receipt = _carry([[9.7]], [[0.05]], DATE + timedelta(hours=15))
    assert water[0, 0] == 9.7 and depth[0, 0] == 0.05 and "no network" in receipt["not_carried"]
    assert "could not be carried to the start" in capsys.readouterr().err


def test_a_start_before_the_analysis_hour_carries_the_day_before(cached, monkeypatch):
    """05Z on 28 April reads the 06Z analysis of 27 April and carries it 23 hours."""

    from datetime import timedelta
    start = DATE + timedelta(hours=23)
    _hourly(monkeypatch, {DATE + timedelta(hours=h): {"air": 6.0} for h in (*range(0, 23, 3), 23)})
    lat, lon = np.full((2, 2), Y0 - 0.15), np.array([[X0 + 0.10, X0 + 0.11], [X0 + 0.30, X0 + 0.31]])
    fields = {"SNOW": np.zeros((2, 2)), "SNOWH": np.zeros((2, 2)), "LANDMASK": np.ones((2, 2))}
    out, receipt = sa.apply_snow_analysis(fields, context=SimpleNamespace(latitude=lat, longitude=lon, valid_time=start))
    assert receipt["analysis_time"] == "2023-04-27T06Z" and receipt["carried_to_start"]["hours"] == 23.0
    np.testing.assert_allclose(out["SNOW"], np.array([[500.0] * 2, [100.0] * 2]) - 4.0 * 6.0 * 23.0 / 24.0, atol=1e-6)
    np.testing.assert_allclose(out["SNOWH"], out["SNOW"] / 500.0, atol=1e-9)


def test_the_correction_fades_out_beyond_the_edge():
    """No step in the snow along the border of the analysis; ground the source has bare stays bare."""

    row = sa.load_rules()["analyses"][0]
    lat = np.broadcast_to(np.linspace(48.0, 52.0, 149)[:, None], (149, 40)).copy()
    lon = np.broadcast_to(np.linspace(-100.0, -98.4, 40)[None, :], (149, 40)).copy()
    covered = lat <= 49.0
    old = (np.full(lat.shape, 20.0), np.full(lat.shape, 0.1))
    old[0][:, 30:], old[1][:, 30:] = 0.0, 0.0
    new = tuple(np.where(covered, value, before) for value, before in zip((60.0, 0.3), old))
    water, depth, moved = sa._ease_edge(row, lat, lon, covered, ~covered, old, new)
    line = water[:, 10]
    first = int(np.argmax(~covered[:, 10]))
    assert line[first - 1] == 60.0 and line[first] > 58.0
    assert np.all(np.diff(line[first:]) <= 1e-9) and np.max(-np.diff(line)) < 1.5
    np.testing.assert_allclose(line[lat[:, 10] > 51.0], 20.0)
    assert not water[~covered[:, 0], 35].any() and moved > 0
    np.testing.assert_allclose(depth[first:, 10] / water[first:, 10], 0.005, atol=1e-6)


def test_a_mesh_takes_the_same_snow_as_a_grid(cached, monkeypatch):
    """woof hex's cells: the grid's own cells in one row, with their neighbours and one spacing each."""

    from datetime import timedelta
    start = DATE + timedelta(hours=6)
    _hourly(monkeypatch, {DATE: {"air": 8.0}, DATE + timedelta(hours=3): {"air": 8.0}, start: {"air": 8.0, "water": 3.0, "depth": 0.03}})
    lat, lon = _grid(ny=14, nx=16, step=0.03)
    ny, nx = lat.shape
    snow = np.linspace(1.0, 24.0, lat.size).reshape(lat.shape)
    land = np.ones(lat.shape)
    land[3, 3] = 0.0
    grid, receipt = sa.apply_snow_analysis({"SNOW": snow, "SNOWH": snow * 0.004, "LANDMASK": land}, context=SimpleNamespace(
        latitude=lat, longitude=lon, valid_time=start), landmask=land)
    j, i = np.indices(lat.shape)
    rounds = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if abs(a) + abs(b) == 1]
    near = np.stack([np.where((j + a >= 0) & (j + a < ny) & (i + b >= 0) & (i + b < nx), (j + a) * nx + i + b, -1).reshape(-1)
                     for a, b in rounds], axis=1)
    water, depth, mesh = sa.snow_on_a_mesh(
        lat.reshape(-1), lon.reshape(-1) + 360.0, start, spacing_m=np.full(lat.size, sa._cell_spacing_m(lat, lon)),
        land=land.reshape(-1) > 0.5, neighbours=near, water=snow.reshape(-1), depth=snow.reshape(-1) * 0.004)
    assert receipt["cells_eased_beyond_the_edge"] == mesh["cells_eased_beyond_the_edge"] > 0
    assert mesh["carried_to_start"]["cells_with_new_snow"] == mesh["land_cells_covered"]
    np.testing.assert_allclose(water.reshape(lat.shape), grid["SNOW"], rtol=1e-12)
    np.testing.assert_allclose(depth.reshape(lat.shape), grid["SNOWH"], rtol=1e-12)


def test_each_cell_of_a_mesh_has_its_own_footprint():
    raster = np.arange(200.0 * 200.0).reshape(200, 200) ** 1.5
    head = {"Benchmark x-axis coordinate": -110.0, "Benchmark y-axis coordinate": 40.0,
            "X-axis resolution": 0.01, "Y-axis resolution": 0.01}
    lat, lon, spacing = np.full(3, 39.0), np.full(3, -109.0), np.array([3000.0, 15000.0, 60000.0])
    mean, found = sa._sample(raster, head, lat, lon, spacing)
    for k in range(3):
        one, _ = sa.sample_footprint(raster, head, lat[k:k + 1], lon[k:k + 1], float(spacing[k]))
        assert mean[k] == one[0]
    assert found.all() and len(set(mean)) == 3
