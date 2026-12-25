"""The gfs_v17 rows for ERA5 (era5, era5-cds): one test per mapping rule, on a CPU.

THE BREAKAGE THESE PREVENT: before these rows a gfs_v17 start from ERA5 stopped with "no row for source era5 yet";
and an ERA5 start made naively would put 10 m of water on every glacier (GFS land next to it under 22 to 33 m of
snow), leave every sea-ice point bare (ERA5's sea ice carries no snow; GFS's holds a median 55 kg m-2 on
27 Nov 2026), and give inland waters with no ERA5 sst the temperature of the nearest ocean point.
"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from woof.hex import gfs_v17_builder as B
from woof.hex.gfs_v17_rows import era5 as E

VALID = datetime(2026, 11, 27, tzinfo=timezone.utc)
# a tiny global grid, north to south like the ERA5 decode (lat0 60, dlat -40; lon0 0, dlon 45)
LAT = np.array([60.0, 20.0, -20.0, -60.0])
LON = np.arange(8) * 45.0
SHAPE = (LAT.size, LON.size)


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


def surface(**values):
    """The decoded ERA5 surface fields on the tiny grid; row 0 land (a glacier at column 0), row 1 land, row 2 sea
    (column 7 has no sst: an inland water), row 3 sea ice."""
    land = np.zeros(SHAPE); land[:2] = 1.0
    f = {"LANDSEA": land, "SKINTEMP": np.full(SHAPE, 280.0), "TT": np.full(SHAPE, 279.0),
         "SPECHUMD": np.full(SHAPE, 0.004), "SOILHGT": np.full(SHAPE, 100.0),
         "SEAICE": np.where(land == 1, np.nan, 0.0), "SST": np.where(land == 1, np.nan, 285.0),
         "SNOW": np.zeros(SHAPE)}
    f["SEAICE"][3] = 0.9
    f["SST"][3] = 271.4
    f["SST"][2, 7] = np.nan            # small inland water: ERA5 gives no sst there
    f["SKINTEMP"][2, 7] = 276.0
    f["SNOW"][0, 0] = 10000.0          # ERA5's glacier stand-in
    f["SNOW"][1, 1] = 50.0             # ordinary snow
    f["SNOW"][3, 2] = 300.0            # snow ERA5 leaks onto a sea-ice point from a glacier coast
    f.update(values)
    return f


def write_met(path, fields, soil=True, extra=()):
    """A WPS intermediate holding the surface records (and the four ERA5 soil layers), as the init's decode does."""
    parts = []
    for i, (name, data) in enumerate(list(fields.items()) + list(extra)):
        part = path.with_name(f"{path.name}.{i}")
        B.write_met(part, name, "-", "", "2026-11-27_00:00:00", [200100.0], 60.0, -40.0, 0.0, 45.0,
                    np.nan_to_num(np.asarray(data, np.float64)[None], nan=-1e30))
        parts.append(part)
    if soil:
        for k, (top, bottom) in enumerate(((0, 7), (7, 28), (28, 100), (100, 289))):
            for p, val in (("ST", 285.0 - k), ("SM", 0.30)):
                part = path.with_name(f"{path.name}.{p}{k}")
                B.write_met(part, f"{p}{top:03d}{bottom:03d}", "-", "", "2026-11-27_00:00:00", [200100.0], 60.0,
                            -40.0, 0.0, 45.0, np.full((1,) + SHAPE, val))
                parts.append(part)
    path.write_bytes(b"".join(p.read_bytes() for p in parts))
    for p in parts:
        p.unlink()
    return path


def fake_extras(asked):
    """A stand-in for the Rust Zarr reader: the extras on the same points, south to north from -45 E (another
    order and origin than the decode, as the reader's output can be)."""
    def fetch(valid, names, out):
        from netCDF4 import Dataset
        asked.append(list(names))
        lat = LAT[::-1]
        lon = np.concatenate([[-45.0], LON[:-1]])
        def reorder(a):     # a on (LAT, LON) -> (lat, lon)
            return np.roll(a[..., ::-1, :], 1, axis=-1)
        with Dataset(out, "w") as d:
            d.createDimension("time", 1); d.createDimension("level", 3)
            d.createDimension("latitude", lat.size); d.createDimension("longitude", lon.size)
            d.createVariable("latitude", "f8", ("latitude",))[:] = lat
            d.createVariable("longitude", "f8", ("longitude",))[:] = lon
            d.createVariable("level", "f8", ("level",))[:] = [1000.0, 100.0, 1.0]
            fields = {"O3MR": np.stack([np.full(SHAPE, v) for v in (5e-8, 5e-7, 5e-6)]),
                      "SNOW_DEN": np.full(SHAPE, 250.0), "SKINRES": np.full(SHAPE, 2e-4)}
            for name in names:
                out_name = E.ARCO_EXTRAS[name][0]
                data = reorder(fields[out_name])
                dims = ("time", "level", "latitude", "longitude") if data.ndim == 3 else ("time", "latitude", "longitude")
                d.createVariable(out_name, "f8", dims)[:] = data[None]
                d.createVariable(f"missing__{out_name}", "i1", dims)[:] = np.zeros((1,) + data.shape, np.int8)
        return out
    return fetch


def fake_soil_type(slt):
    return lambda valid: (LAT, LON, slt)


def write_donor(path):
    """A GFS-surface-analysis-shaped file whose only ice is the south row, holding 55 kg m-2 of snow, 0.55 m deep."""
    from netCDF4 import Dataset
    lat, lon = np.array([60.0, 0.0, -60.0]), np.arange(4) * 90.0
    with Dataset(path, "w") as d:
        d.createDimension("grid_xt", lon.size); d.createDimension("grid_yt", lat.size); d.createDimension("time", 1)
        d.createVariable("grid_xt", "f8", ("grid_xt",))[:] = lon
        d.createVariable("grid_yt", "f8", ("grid_yt",))[:] = lat
        d.createVariable("lon", "f8", ("grid_yt", "grid_xt"))[:] = np.tile(lon, (lat.size, 1))
        d.createVariable("lat", "f8", ("grid_yt", "grid_xt"))[:] = np.repeat(lat[:, None], lon.size, 1)
        land = np.array([[1.0] * 4, [0.0] * 4, [2.0] * 4])
        d.createVariable("land", "f4", ("time", "grid_yt", "grid_xt"))[0] = land
        d.createVariable("weasd", "f4", ("time", "grid_yt", "grid_xt"))[0] = np.where(land == 2, 55.0, 0.0)
        d.createVariable("snod", "f4", ("time", "grid_yt", "grid_xt"))[0] = np.where(land == 2, 0.55, 0.0)
    return path


def context(tmp_path, met):
    return B.Context("era5", {"products": []}, tmp_path / "init.nc", met, VALID, tmp_path)


def provide(tmp_path, fields=None, slt=None, extra=(), asked=None):
    met = write_met(tmp_path / "MET:2026-11-27_00", fields or surface(), extra=extra)
    donor = write_donor(tmp_path / "gfs.t00z.sfcanl.nc")
    slt = np.full(SHAPE, 2.0) if slt is None else slt
    asked = [] if asked is None else asked
    return E.provide(context(tmp_path, met), fetch_extras=fake_extras(asked), soil_type=fake_soil_type(slt),
                     remap=cpu_remap, donor=(donor, 0.0, "")), asked


# ------------------------------------------------------------------------------------------------ the rows
def test_era5_and_era5_cds_start_gfs_v17_instead_of_stopping():
    """The refusal ("no row for source era5 yet") is gone: both sources have a row in era5.py."""
    for source in ("era5", "era5-cds"):
        row = B.row_for(source)
        assert not row.passthrough and row.provide is E.provide
        assert row.substitutes == {"tisfc": "skin-over-ice", "icetk": "gfs-donor", "sfcr": "gfs-donor",
                                   "soil_liquid": "koren-ck0"}
        assert row.moisture_scaling == "knots" and row.soil_below == "refuse"


def test_the_source_provides_every_other_field_itself(tmp_path):
    sf, _ = provide(tmp_path)
    sf.check()
    assert B.check_substitutes(B.row_for("era5"), sf) == B.row_for("era5").substitutes
    assert sf.soil_bounds_m == E.ERA5_SOIL_BOUNDS_M
    assert sf.ozone is not None and sf.ozone.kind == "met"


# ------------------------------------------------------------------------------------------------ one per rule
def test_2m_temperature_and_humidity_are_eras_own(tmp_path):
    sf, _ = provide(tmp_path)
    assert np.all(sf.fields["tmp2m"] == 279.0) and np.allclose(sf.fields["spfh2m"], 0.004)


def test_sst_gap_at_an_inland_water_takes_the_skin_temperature(tmp_path):
    sf, _ = provide(tmp_path)
    assert sf.fields["tref"][2, 7] == pytest.approx(276.0)
    assert sf.fields["tref"][2, 0] == pytest.approx(285.0)
    assert np.all(np.isnan(sf.fields["tref"][:2]))          # land keeps no sst


def test_snow_depth_is_snow_water_over_eras_own_density(tmp_path):
    sf, _ = provide(tmp_path)
    assert sf.fields["snod"][1, 1] == pytest.approx(50.0 / 250.0)
    assert sf.fields["snod"][1, 0] == 0.0


def test_a_cds_init_uses_its_own_decoded_snow_density(tmp_path):
    asked = []
    sf, _ = provide(tmp_path, extra=[("SNOW_DEN", np.full(SHAPE, 125.0))], asked=asked)
    assert "snow_density" not in asked[0]
    assert sf.fields["snod"][1, 1] == pytest.approx(50.0 / 125.0)


def test_eras_glacier_store_and_its_spread_are_left_out(tmp_path):
    """ERA5's 10 m of water on glaciers, and the part of it the 0.25 degree decode spreads onto the land beside, is
    the ice's store, not snow: left out, so GFS land that is not glacier takes the nearest seasonal snow and GFS's
    glaciers keep GFS's own (the builder).  Before, the row put 600 kg m-2 there and passed the spread on: 126 cells
    of the 27 Nov 2026 00Z 60 km run held more than 500 kg m-2 above the gfs start at 6 h, up to 4,984."""
    snow = surface()["SNOW"]
    snow[0, 1] = 800.0                 # the decode's spread beside the glacier, above GFS's land ceiling
    snow[0, 4] = 4000.0                # a point partly glacier, away from the full ones: part of the store
    snow[1, 6] = 700.0                 # deep snow away from any glacier: kept
    sf, _ = provide(tmp_path, fields=surface(SNOW=snow))
    for j, i in ((0, 0), (0, 1), (0, 4)):
        assert np.isnan(sf.fields["weasd"][j, i]) and np.isnan(sf.fields["snod"][j, i])
    assert sf.fields["weasd"][1, 1] == 50.0 and sf.fields["weasd"][1, 6] == 700.0
    assert np.nanmax(sf.fields["weasd"][:2]) < E.ERA5_GLACIER_SWE
    assert any("left out at 2 land points and its spread at 1" in n for n in sf.notes)


def test_sea_ice_takes_gfs_snow_on_ice_and_open_water_none(tmp_path):
    sf, _ = provide(tmp_path)
    assert np.allclose(sf.fields["weasd"][3], 55.0) and np.allclose(sf.fields["snod"][3], 0.55, atol=1e-6)
    assert np.all(sf.fields["weasd"][2] == 0.0) and np.all(sf.fields["snod"][2] == 0.0)
    assert any("snow on sea ice: GFS's own" in n for n in sf.notes)


def test_canopy_water_is_the_skin_reservoir_in_kg_per_m2(tmp_path):
    sf, _ = provide(tmp_path)
    assert np.allclose(sf.fields["cnwat"], 0.2)


def test_ozone_is_eras_own_written_south_to_north_from_0e(tmp_path):
    sf, _ = provide(tmp_path)
    recs = B.met_records(sf.ozone.path)
    assert [r.field for r in recs] == ["O3MR"] * 3 and [r.level for r in recs] == [100000.0, 10000.0, 100.0]
    lat, lon = B.met_grid(recs[0])
    assert lat[0] == -60.0 and lat[1] > lat[0] and lon[0] == 0.0
    assert np.allclose(B.read_met_slab(sf.ozone.path, recs[2]), 5e-6)


def test_ozone_with_a_hole_stops_the_start(tmp_path):
    with pytest.raises(ValueError, match="ozone has missing or non-positive"):
        E.write_ozone(tmp_path / "o3", VALID, LAT, LON, [1000.0], np.zeros((1,) + SHAPE))


def test_soil_knots_are_htessels_by_texture_with_the_tables_fallback(tmp_path):
    table, fallback, _ = E.htessel_knots()
    slt = np.full(SHAPE, 1.0); slt[1] = 7.0               # class 7 has no row in the table
    sf, _ = provide(tmp_path, slt=slt)
    pwp, cap, sat = table[1]
    assert np.allclose(sf.soil_knots[0], [0.0, pwp, cap, sat])
    assert np.allclose(sf.soil_knots[1], [0.0, *table[fallback]])
    assert np.all(np.isnan(sf.soil_knots[2:]))            # water carries no knots
    assert any(f"{LON.size} of {2 * LON.size} land points have no texture class" in n for n in sf.notes)


def test_extras_on_another_grid_are_refused():
    with pytest.raises(ValueError, match="another grid"):
        E.on_grid(np.array([0.0, 0.5]), np.arange(720) * 0.5, np.zeros((2, 720)), LAT, LON)


def test_soil_layers_other_than_eras_are_refused(tmp_path):
    met = write_met(tmp_path / "MET:2026-11-27_00", surface(), soil=False,
                    extra=[("ST000010", np.full(SHAPE, 280.0)), ("SM000010", np.full(SHAPE, 0.3))])
    with pytest.raises(ValueError, match="decoded soil layers"):
        E.provide(context(tmp_path, met), fetch_extras=fake_extras([]), soil_type=fake_soil_type(np.ones(SHAPE)),
                  remap=cpu_remap, donor=(write_donor(tmp_path / "d.nc"), 0.0, ""))


def test_offline_names_the_store_instead_of_fetching(monkeypatch, tmp_path):
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="ARCO store"):
        E.fetch_arco_extras(VALID, ["snow_density"], tmp_path / "x.nc")
    with pytest.raises(FileNotFoundError, match="ARCO store"):
        E.arco_soil_type(VALID, get=lambda url: pytest.fail("fetched while offline"))


def test_soil_type_reads_one_chunk_of_the_store():
    import json
    import numcodecs
    codec = {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0}
    meta = {"metadata": {f"{n}/.zarray": {"chunks": c, "compressor": codec, "dtype": "<f4"} for n, c in
                         (("latitude", [4]), ("longitude", [8]), ("soil_type", [1, 4, 8]))}}
    blobs = {"latitude/0": LAT, "longitude/0": LON, "soil_type": np.arange(32.0).reshape(1, 4, 8)}
    hour = int((VALID - E.ARCO_EPOCH).total_seconds() // 3600)
    seen = []

    def get(url):
        seen.append(url.rsplit("/", 2)[-2:])
        if url.endswith(".zmetadata"):
            return json.dumps(meta).encode()
        key = "soil_type" if "soil_type" in url else "/".join(url.rsplit("/", 2)[-2:])
        return numcodecs.get_codec(codec).encode(np.asarray(blobs[key], "<f4").tobytes())
    lat, lon, slt = E.arco_soil_type(VALID, get=get)
    assert ["soil_type", f"{hour}.0.0"] in seen
    assert np.allclose(lat, LAT) and np.allclose(lon, LON) and slt.shape == SHAPE and slt[1, 2] == 10.0


def test_the_builder_takes_the_row_end_to_end(tmp_path):
    """provide -> build_donor on a small GFS-shaped donor (CPU remap): every land point gets soil, scaled by soil type."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_gfs_v17_builder import soil_table, write_donor as write_full_donor
    sf, _ = provide(tmp_path)
    dlat, dlon = np.array([50.0, 10.0, -50.0]), np.arange(6) * 60.0
    land = np.array([[1.0] * 6, [0.0] * 6, [2.0] * 6])
    full = tmp_path / "full.nc"
    write_full_donor(full, dlat, dlon, land, {"sotyp": np.where(land == 1, 1.0, 0.0)})
    report = B.build_donor(B.row_for("era5"), sf, full, tmp_path / "out.nc", remap=cpu_remap, soil_table=soil_table())
    assert report["substitutes"] == B.row_for("era5").substitutes
    assert report["soil"]["moisture_scaled_points"] == 6 and report["soil"]["moisture_unscaled_points"] == 0


def test_a_start_made_again_in_the_same_folder_reads_the_store_again(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from woof import zarr_bridge
    from woof.hex.gfs_v17_rows import era5

    def extract(request, *, request_path, output, progress):
        if output.exists():
            raise RuntimeError(f"rw_zarr: output already exists: {output}")
        output.write_bytes(b"density")
    monkeypatch.setattr(zarr_bridge, "extract_regular_zarr", extract)
    monkeypatch.delenv("WOOF_OFFLINE", raising=False)
    for _ in range(2):
        path = era5.fetch_arco_extras(datetime(2026, 11, 27, tzinfo=timezone.utc), ["snow_density"], tmp_path / "snow-density.nc")
        assert path.read_bytes() == b"density"
