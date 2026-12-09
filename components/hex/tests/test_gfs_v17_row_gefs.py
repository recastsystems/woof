"""The gfs_v17 start from a GEFS member (woof/hex/gfs_v17_rows/gefs.py): one test per mapping rule, on a CPU.

The card remap is replaced by the builder tests' nearest-of-type stand-in; the engine's GRIB decoder and the network
are replaced by small WPS intermediate files written here.
"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from woof.hex import gfs_v17_builder as B
from woof.hex.gfs_v17_rows import gefs as G

from test_gfs_v17_builder import cpu_remap, write_donor

SURFACE = 200100.0


def write_fields(path: Path, lat, lon, fields: dict, levels=None):
    """A WPS intermediate holding each {name: (ny, nx) or (nlev, ny, nx)} on lat/lon (lat0 = lat[0])."""
    dlat, dlon = float(lat[1] - lat[0]), float(lon[1] - lon[0])
    parts = []
    for name, data in fields.items():
        data = np.asarray(data, np.float64)
        lv = (levels or {}).get(name, [SURFACE])
        slabs = data if data.ndim == 3 else data[None]
        tmp = path.with_name(path.name + f".{name}")
        B.write_met(tmp, name, "", name, "2026-12-03_00:00:00", lv, float(lat[0]), dlat, float(lon[0]), dlon, slabs)
        parts.append(tmp.read_bytes())
        tmp.unlink()
    path.write_bytes(b"".join(parts))
    return path


IDX_A = """1:0:d=2026120300:HGT:1000 mb:anl:ENS=low-res ctl
2:100:d=2026120300:TSOIL:0-0.1 m below ground:anl:ENS=low-res ctl
3:250:d=2026120300:SOILW:0-0.1 m below ground:anl:ENS=low-res ctl
4:400:d=2026120300:WEASD:surface:anl:ENS=low-res ctl
5:480:d=2026120300:SNOD:surface:anl:ENS=low-res ctl
6:560:d=2026120300:ICETK:surface:anl:ENS=low-res ctl
7:600:d=2026120300:TMP:2 m above ground:anl:ENS=low-res ctl
"""
IDX_B = """1:0:d=2026120300:O3MR:1 mb:anl:ENS=low-res ctl
2:70:d=2026120300:O3MR:400 mb:anl:ENS=low-res ctl
3:130:d=2026120300:TMP:surface:anl:ENS=low-res ctl
4:200:d=2026120300:SOILL:0-0.1 m below ground:anl:ENS=low-res ctl
5:260:d=2026120300:SOILL:1-2 m below ground:anl:ENS=low-res ctl
6:330:d=2026120300:CNWAT:surface:anl:ENS=low-res ctl
7:390:d=2026120300:SFCR:surface:anl:ENS=low-res ctl
8:450:d=2026120300:SPFH:2 m above ground:anl:ENS=low-res ctl
9:520:d=2026120300:TOZNE:entire atmosphere (considered as a single layer):anl:ENS=low-res ctl
"""
RECEIPT = {"source": "gefs", "member": 3, "products": [
    {"file": "/x/gep03.t00z.pgrb2a.0p50.f000", "url": "https://h/a/gep03.t00z.pgrb2a.0p50.f000",
     "index_url": "https://h/a/gep03.t00z.pgrb2a.0p50.f000.idx"},
    {"file": "/x/gep03.t00z.pgrb2b.0p50.f000", "url": "https://h/b/gep03.t00z.pgrb2b.0p50.f000"}]}


# ------------------------------------------------------------------------------------------------ the row
def test_gefs_starts_gfs_v17_instead_of_stopping():
    """Before this row a gfs_v17 start from gefs stopped with 'no row for source gefs yet'; now it is a row."""
    row = B.row_for("gefs")
    assert row is G.ROWS["gefs"] and not row.passthrough
    assert row.substitutes == {"tref": "skin-over-water", "tisfc": "skin-over-ice", "sfcr": "gfs-donor"}
    assert row.moisture_scaling == "knots" and row.soil_below == "refuse"


# ------------------------------------------------------------------------------------------------ reading raw records
def test_the_raw_records_are_chosen_by_name_and_level_from_both_halves():
    a = G.select_ranges(IDX_A)
    assert a == [(400, 479), (480, 559), (560, 599), (600, "")]      # snow water, depth, ice thickness, 2 m T
    b = G.select_ranges(IDX_B)
    # both O3MR levels, both soil-liquid layers, canopy water, 2 m humidity; not TMP surface, not TOZNE, not SFCR
    # (roughness is the GFS analysis's: the member's packed SFCR is 0 over the sea)
    assert b == [(0, 69), (70, 129), (200, 259), (260, 329), (330, 389), (450, 519)]


def test_the_raw_vtable_names_every_record_once_with_its_grib2_code():
    lines = [l for l in G.raw_vtable().splitlines() if l.count("|") >= 10 and not l.startswith(("GRIB1", "Param", "-"))]
    assert len(lines) == len(G.RAW_RECORDS)
    cols = [[c.strip() for c in l.split("|")] for l in lines]
    by_name = {c[4]: c for c in cols}
    assert by_name["SL000010"][1:4] == ["112", "0", "10"] and by_name["SL000010"][7:11] == ["2", "3", "192", "106"]
    assert by_name["GVWEASD"][7:11] == ["0", "1", "13", "1"]
    assert by_name["O3MR"][2] == "*" and by_name["O3MR"][7:11] == ["0", "14", "192", "100"]
    assert by_name["GVQ2"][1:3] == ["105", "2"] and by_name["GVQ2"][10] == "103"
    assert set(G.RAW_FIELDS.values()) <= set(by_name)


def test_the_pair_must_be_whole():
    with pytest.raises(ValueError, match="pgrb2a and pgrb2b"):
        G.member_pair({"products": RECEIPT["products"][:1]})


def test_raw_records_are_fetched_by_range_from_both_halves_in_order(tmp_path):
    asked = []

    def get(url, span=None):
        asked.append((url, span))
        if url.endswith("pgrb2a.0p50.f000.idx"):
            return IDX_A.encode()
        if url.endswith("pgrb2b.0p50.f000.idx"):     # no index_url in the receipt: url + .idx
            return IDX_B.encode()
        return f"<{Path(url).name[11:18]}{span[0]}>".encode()
    out = G.fetch_raw(RECEIPT, tmp_path / "raw.grib2", get=get)
    assert out.read_bytes().startswith(b"<pgrb2a.400><pgrb2a.480>") and out.read_bytes().endswith(b"<pgrb2b.450>")
    assert ("https://h/b/gep03.t00z.pgrb2b.0p50.f000.idx", None) in asked


def test_offline_names_what_it_would_read(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="gep03.t00z.pgrb2a.0p50.f000"):
        G.fetch_raw(RECEIPT, tmp_path / "raw.grib2", get=lambda *a: pytest.fail("fetched offline"))


# ------------------------------------------------------------------------------------------------ grids
def test_raw_records_with_latitude_reversed_are_flipped_and_another_grid_stops(tmp_path):
    lat, lon = np.array([45.0, 0.0, -45.0]), np.arange(0.0, 360.0, 90.0)
    data = np.arange(12.0).reshape(3, 4)
    write_fields(tmp_path / "m", lat[::-1], lon, {"X": data[::-1]})
    rec = B.met_records(tmp_path / "m")[0]
    np.testing.assert_array_equal(G.on_grid(rec, B.read_met_slab(tmp_path / "m", rec), lat, lon), data)
    with pytest.raises(ValueError, match="another grid"):
        G.on_grid(rec, data, np.array([60.0, 0.0, -60.0]), lon)


# ------------------------------------------------------------------------------------------------ ozone
def test_ozone_keeps_every_member_level_and_takes_gfs_only_outside_them(tmp_path):
    lat, lon = np.array([90.0, 0.0, -90.0]), np.arange(0.0, 360.0, 90.0)          # member 90 degree grid
    glat, glon = np.array([90.0, 45.0, 0.0, -45.0, -90.0]), np.arange(0.0, 360.0, 45.0)
    mem = np.stack([np.full((3, 4), 1e-5), np.full((3, 4), 2e-7)])                 # 1 and 400 hPa
    gfs_levels = [1.0, 50.0, 100.0, 40000.0, 50000.0, 100000.0]                     # 0.01, 0.5, 1, 400, 500, 1000 hPa
    gfs = np.stack([np.full((5, 8), v) for v in (9e-6, 8e-6, 7e-6, 7e-7, 6e-8, 3e-8)])
    gfs[4, 2, :] = np.arange(8) * 1e-8                                             # 500 hPa: varies along the equator
    write_fields(tmp_path / "mem", lat, lon, {"O3MR": mem}, levels={"O3MR": [100.0, 40000.0]})
    write_fields(tmp_path / "gfs", glat, glon, {"O3MR": gfs}, levels={"O3MR": gfs_levels})
    out, info = G.merge_ozone(tmp_path / "mem", tmp_path / "gfs", tmp_path / "O3", "2026-12-03_00:00:00")
    assert info == {"member_levels_hpa": [1.0, 400.0], "gfs_levels_hpa": [0.01, 0.5, 500.0, 1000.0]}
    recs = {r.level: B.read_met_slab(out, r) for r in B.met_records(out)}
    assert sorted(recs) == [1.0, 50.0, 100.0, 40000.0, 50000.0, 100000.0]
    assert np.all(recs[100.0] == np.float32(1e-5)) and np.all(recs[40000.0] == np.float32(2e-7))   # member's own
    np.testing.assert_allclose(recs[50000.0][1], [0.0, 2e-8, 4e-8, 6e-8], rtol=1e-6)               # GFS, on its grid


def test_bilinear_is_exact_where_the_grids_share_points():
    glat, glon = np.arange(90.0, -90.1, -0.25), np.arange(0.0, 360.0, 0.25)
    field = np.sin(np.radians(glat))[:, None] * np.cos(np.radians(glon))[None, :]
    lat, lon = np.arange(90.0, -90.1, -0.5), np.arange(0.0, 360.0, 0.5)
    np.testing.assert_allclose(G.bilinear_latlon(field, glat, glon, lat, lon), field[::2, ::2], atol=1e-12)


# ------------------------------------------------------------------------------------------------ soil knots
def test_soil_knots_are_statsgo_of_the_nearest_gfs_soil_type(tmp_path):
    glat, glon = np.array([30.0, 10.0, -10.0, -30.0]), np.arange(0.0, 360.0, 90.0)
    sotyp = np.array([[1, 1, 2, 0], [2, 2, 1, 0], [0, 0, 0, 0], [1, 2, 1, 2]], float)
    write_donor(tmp_path / "d.nc", glat, glon, (sotyp > 0).astype(float), {"sotyp": sotyp})
    table = {"knots": np.array([[0.0, .01, .19, .34], [0.0, .03, .24, .42]])}
    knots = G.statsgo_knots(np.array([28.0, -9.0]), np.array([1.0, 92.0, 270.0]), tmp_path / "d.nc", table)
    np.testing.assert_array_equal(knots[0, 0], table["knots"][0])          # nearest (30, 0): type 1
    np.testing.assert_array_equal(knots[0, 1], table["knots"][0])          # (30, 90): type 1
    assert np.all(np.isnan(knots[0, 2]))                                   # (30, 270): water, no knots
    assert np.all(np.isnan(knots[1, 0]))                                   # (-10, 0): water


# ------------------------------------------------------------------------------------------------ the whole row
def test_a_member_start_takes_its_own_state_and_says_so(tmp_path, monkeypatch):
    lat, lon = np.array([20.0, 0.0, -20.0]), np.arange(0.0, 360.0, 90.0)
    land = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
    ice = np.array([[0, 0, 0, 0.9], [0, 0, 0, 0], [0, 0, 0, 0]], float)
    skin = np.full((3, 4), 290.0); skin[0, 3] = 260.0
    snow = np.zeros((3, 4)); snow[0, 0] = 30.0
    init_met = write_fields(tmp_path / "FILE:2026-12-03_00", lat, lon, {
        "LANDSEA": land, "SEAICE": ice, "SKINTEMP": skin, "SOILHGT": np.full((3, 4), 100.0),
        "SNOW": 2 * snow, "SNOWH": 10 * snow / 1000.0,                    # the decode's SNOW (doubled by its rule)
        **{f"ST{a:03d}{b:03d}": np.full((3, 4), 280.0 + i) for i, (a, b) in enumerate(((0, 10), (10, 40), (40, 100), (100, 200)))},
        **{f"SM{a:03d}{b:03d}": np.full((3, 4), 0.2) for a, b in ((0, 10), (10, 40), (40, 100), (100, 200))}})
    raw_met = write_fields(tmp_path / "RAW", lat, lon, {
        "GVWEASD": snow, "GVSNOD": snow / 200.0, "GVICETK": np.where(ice > 0, 1.5, np.nan),
        "GVCNWAT": np.full((3, 4), 0.4), "GVQ2": np.full((3, 4), 0.008),
        "GVT2": np.full((3, 4), 288.0),
        **{f"SL{a:03d}{b:03d}": np.full((3, 4), 0.1) for a, b in ((0, 10), (10, 40), (40, 100), (100, 200))},
        "O3MR": np.stack([np.full((3, 4), 1e-5), np.full((3, 4), 2e-7)])}, levels={"O3MR": [100.0, 40000.0]})
    gfs_o3 = write_fields(tmp_path / "GFSO3", lat, lon, {"O3MR": np.stack([np.full((3, 4), 3e-8)])},
                          levels={"O3MR": [100000.0]})
    glat, glon = np.array([20.0, 0.0, -20.0]), np.arange(0.0, 360.0, 90.0)
    gland = np.where(land > 0, 1.0, np.where(ice > 0.5, 2.0, 0.0))
    write_donor(tmp_path / "donor.nc", glat, glon, gland, {"sotyp": np.where(land > 0, 1.0, 0.0),
                                                           "weasd": np.full((3, 4), 99.0)})
    table = {"knots": np.array([[0.0, 0.05, 0.25, 0.40], [0.0, 0.1, 0.3, 0.45]]), "bexp": np.array([4.0, 5.0]),
             "psisat": np.array([0.2, 0.3])}
    monkeypatch.setattr(G, "fetch_raw", lambda receipt, out: out)
    monkeypatch.setattr(G, "decode_raw", lambda grib, out, date: raw_met)
    monkeypatch.setattr(G, "gfs_o3mr_met", lambda valid, workdir, date: (gfs_o3, "https://h/gfs.t00z.pgrb2.0p25.f000"))
    monkeypatch.setattr(G, "gfs_surface_donor", lambda valid, receipt: (tmp_path / "donor.nc", 0.0, ""))
    monkeypatch.setattr(B, "noahmp_soil_table", lambda path: table)
    ctx = B.Context(source="gefs", receipt=RECEIPT, init=tmp_path / "init.nc", met=init_met,
                    valid=datetime(2026, 12, 3, tzinfo=timezone.utc), workdir=tmp_path)
    row = G.ROWS["gefs"]
    sf = row.provide(ctx)
    assert sf.fields["weasd"][0, 0] == 30.0                    # the member's own WEASD, not the doubled SNOW
    assert sf.fields["tmp2m"][0, 0] == 288.0 and sf.fields["spfh2m"][0, 0] == np.float32(0.008)
    assert sf.soil_liquid.shape == (4, 3, 4) and sf.soil_bounds_m == ((0.0, 0.1), (0.1, 0.4), (0.4, 1.0), (1.0, 2.0))
    assert sf.ozone.kind == "met" and "member 3's own O3MR at 2 levels (1 to 400 hPa)" in " ".join(sf.notes)
    report = B.build_donor(row, sf, tmp_path / "donor.nc", tmp_path / "out.nc", remap=cpu_remap, soil_table=table)
    assert report["substitutes"] == {"tref": "skin-over-water", "tisfc": "skin-over-ice", "sfcr": "gfs-donor"}
    from netCDF4 import Dataset
    with Dataset(tmp_path / "out.nc") as d:
        d.set_auto_mask(False)
        assert d["weasd"][0, 0, 0] == 30.0                    # snow from the member, not the GFS donor's 99
        assert d["tref"][0, 1, 1] == 290.0                    # open water: the member's skin
        assert d["tisfc"][0, 0, 3] == 260.0 and d["icetk"][0, 0, 3] == np.float32(1.5)    # ice: skin and thickness
        assert d["soill1"][0, 0, 0] == pytest.approx(0.1, abs=1e-6)                         # liquid fraction 0.5 kept
        assert d["soilw1"][0, 0, 0] == pytest.approx(0.2, abs=1e-6)                         # same type: unchanged
        assert d["soilt4"][0, 0, 0] == pytest.approx(283.0)


def test_open_water_skin_is_held_at_the_freezing_point_of_sea_water():
    lat, lon = np.array([10.0, 0.0]), np.array([0.0, 90.0, 180.0])
    sf = B.SourceFields(lat=lat, lon=lon, land_fraction=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                        fields={"tmpsfc": np.array([[250.0, 255.0, 290.0], [260.0, 271.0, 271.5]]),
                                "icec": np.array([[0.0, 0.0, 0.0], [0.9, 0.1, 0.0]])},
                        soil_bounds_m=((0.0, 0.1),), soil_temperature=None, soil_moisture=None)
    assert G.hold_open_water_skin(sf) == 2
    np.testing.assert_array_equal(sf.fields["tmpsfc"], [[250.0, 271.2, 290.0], [260.0, 271.2, 271.5]])
    # land (250 K) and ice (260 K at icec 0.9) keep their own skin; warm water is untouched


def test_roughness_is_the_gfs_analysis_not_the_members_packed_sfcr():
    assert "SFCR" not in {r[0] for r in G.RAW_RECORDS} and "sfcr" not in G.RAW_FIELDS
    assert G.ROWS["gefs"].substitutes["sfcr"] == "gfs-donor"
