"""ENGINE-GAPS 10a: the decoded first guess is read before the init (heights, fields, the column top), and
pressure-level geopotential z reads as ECMWF's gh = z / 9.80665 when a file carries no gh."""
import json
from pathlib import Path

import numpy as np
import pytest

from woof.hex import hrrr_intermediate as hi
from woof.hex import init_sources as isrc
from woof.hex.wps_intermediate import WpsIntermediateReader

LEVELS_HPA = (1000, 850, 500, 250, 100, 50, 10)
# A standard-atmosphere-like height for each level (m).
HEIGHT_M = {1000: 110.0, 850: 1460.0, 500: 5570.0, 250: 10360.0, 100: 16180.0, 50: 20580.0, 10: 31060.0}
TARGET = hi.LatLonTarget(south=-90.0, west=0.0, dlat=45.0, dlon=90.0, nx=4, ny=5)


def _record(name, level_pa, values, units="-"):
    return hi.wps_record_bytes(hdate="2026-12-10_00:00:00", xfcst=0.0, map_source="ECMWF", field_name=name,
                               units=units, description="first-guess check fixture", level=float(level_pa),
                               target=TARGET, values=np.asarray(values, dtype=np.float32))


def write_met(path, *, top_hpa=10, heights=True, humidity=("RH",), height_of=None):
    records = []
    for hpa in [h for h in LEVELS_HPA if h >= top_hpa]:
        field = np.full((TARGET.ny, TARGET.nx), 250.0)
        records += [_record("TT", hpa * 100, field, "K"), _record("UU", hpa * 100, field * 0, "m s-1"),
                    _record("VV", hpa * 100, field * 0, "m s-1")]
        for name in humidity:
            records.append(_record(name, hpa * 100, field * 0 + 1e-3, "kg kg-1"))
        if heights:
            values = height_of(hpa) if height_of else np.full((TARGET.ny, TARGET.nx), HEIGHT_M[hpa])
            records.append(_record("HGT", hpa * 100, values, "m"))
    records.append(_record("PSFC", 200100, np.full((TARGET.ny, TARGET.nx), 1.0e5), "Pa"))
    records.append(_record("SOILHGT", 200100, np.zeros((TARGET.ny, TARGET.nx)), "m"))
    path.write_bytes(b"".join(records))
    return path


ROW = {"id": "aifs-ifs-soil", "decode": {"vtable": "vtables/Vtable.ECMWF-OD.rw", "map_source": "ecmwf",
                                          "geopotential_gravity": 9.80665},
       "first_guess": {"nfglevels": 15, "nfgsoillevels": 2, "use_spechumd": "no"}}


def test_no_height_is_refused_by_name(tmp_path):
    met = write_met(tmp_path / "MET", heights=False)
    with pytest.raises(isrc.InitSourceRefusal, match=r"no height \(gh, or geopotential z, on pressure levels\)"):
        isrc.check_first_guess(ROW, met, suite="hrrrv5")
    with pytest.raises(isrc.InitSourceRefusal, match="no height"):
        isrc.check_first_guess(ROW, met, suite=None)  # every init interpolates heights: not only the producer's


def test_no_humidity_is_refused_by_name(tmp_path):
    met = write_met(tmp_path / "MET", humidity=())
    with pytest.raises(isrc.InitSourceRefusal, match=r"no humidity \(r or q\)"):
        isrc.check_first_guess(ROW, met)


def test_a_first_guess_cut_at_50_hpa_is_refused_naming_the_top_for_hrrrv5(tmp_path):
    met = write_met(tmp_path / "MET", top_hpa=50)
    with pytest.raises(isrc.InitSourceRefusal) as refused:
        isrc.check_first_guess(ROW, met, suite="hrrrv5")
    words = str(refused.value)
    assert "tops at 50 hPa, at most 20,580 m on every column" in words
    assert "model levels 54-58 (20,707-25,226 m)" in words  # the level case 7 stopped at (ENGINE-GAPS 10b)
    assert "\n" not in words


def test_the_same_cut_is_not_refused_for_an_init_that_extrapolates(tmp_path):
    met = write_met(tmp_path / "MET", top_hpa=50)
    report = isrc.check_first_guess(ROW, met, suite=None)
    assert "column_top" not in report and report["pressure_levels"] == 6


def test_a_column_to_10_hpa_passes_for_hrrrv5(tmp_path):
    met = write_met(tmp_path / "MET", top_hpa=10)
    report = isrc.check_first_guess(ROW, met, suite="hrrrv5")
    assert report["column_top"]["lowest_top_m"] == pytest.approx(31060.0)
    assert report["column_top"]["top_level_hpa"] == 10


def _grid(path, lat_deg, lon_deg):
    from netCDF4 import Dataset
    with Dataset(str(path), "w") as data:
        data.createDimension("nCells", len(lat_deg))
        data.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lat_deg)
        data.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lon_deg)
    return path


def test_the_top_is_read_over_the_mesh_cells(tmp_path):
    # The 10 hPa height is 31 km on the equator and 24 km at the poles (rows j = 0 and 4 are the poles).
    def height_of(hpa):
        values = np.full((TARGET.ny, TARGET.nx), HEIGHT_M[hpa])
        if hpa == 10:
            values[0, :] = values[-1, :] = 24000.0
        return values
    met = write_met(tmp_path / "MET", top_hpa=10, height_of=height_of)
    tropical = _grid(tmp_path / "tropical.nc", [0.0, 5.0, -5.0], [10.0, 20.0, 350.0])
    assert isrc.check_first_guess(ROW, met, suite="hrrrv5", grid=tropical)["column_top"]["lowest_top_m"] == 31060.0
    polar = _grid(tmp_path / "polar.nc", [0.0, 80.0], [10.0, 200.0])
    with pytest.raises(isrc.InitSourceRefusal, match="as low as 24,000 m over the mesh's 2 cells"):
        isrc.check_first_guess(ROW, met, suite="hrrrv5", grid=polar)
    # Beside the mesh (no grid): some column reaches the top, so the decode is not refused there.
    assert isrc.check_first_guess(ROW, met, suite="hrrrv5", grid=None)["column_top"]["highest_top_m"] == 31060.0


def _decoded_from_z(tmp_path, z_levels):
    """A met as the writer leaves it from a file with z and no gh: HGT = GEOPT / 9.81, its rule in stdout."""
    met = tmp_path / "MET:2026-12-10_00"
    records = []
    for hpa, z in z_levels.items():
        field = np.full((TARGET.ny, TARGET.nx), 250.0)
        records += [_record("TT", hpa * 100, field, "K"),
                    _record("HGT", hpa * 100, np.float32(np.full_like(field, z) / 9.81), "m")]
    records.append(_record("HGT", 200100, np.full((TARGET.ny, TARGET.nx), 300.0), "m"))
    met.write_bytes(b"".join(records))
    points = len(z_levels) * TARGET.nx * TARGET.ny
    (tmp_path / "met_intermediate.stdout.json").write_text(json.dumps({"rules": [
        {"rule": "hgt_from_geopt", "applied": True, "points": points, "detail": f"HGT = GEOPT / 9.81 on {len(z_levels)} levels"}]}))
    return met


def _heights(met):
    with WpsIntermediateReader(met) as reader:
        return {f.level: f.values for f in reader.iter_fields(include={"GHT"})}


def test_z_reads_as_ecmwf_gh(tmp_path):
    z = {500: 54600.0, 10: 304600.0}
    met = _decoded_from_z(tmp_path, z)
    done = isrc.heights_from_geopotential(ROW, met)
    assert done["applied"] and done["levels"] == 2 and done["gravity"] == 9.80665
    heights = _heights(met)
    for hpa, value in z.items():
        np.testing.assert_allclose(heights[hpa * 100], np.float32(value / 9.80665), rtol=2e-7)
    np.testing.assert_array_equal(heights[200100], 300.0)  # the surface height is not a pressure-level height


def test_a_row_without_the_declaration_keeps_the_writer_heights(tmp_path):
    met = _decoded_from_z(tmp_path, {500: 54600.0})
    before = met.read_bytes()
    row = {**ROW, "decode": {k: v for k, v in ROW["decode"].items() if k != "geopotential_gravity"}}
    assert isrc.heights_from_geopotential(row, met) is None
    assert met.read_bytes() == before


def test_a_file_with_gh_is_left_alone(tmp_path):
    met = write_met(tmp_path / "MET")
    (tmp_path / "met_intermediate.stdout.json").write_text(json.dumps({"rules": [
        {"rule": "hgt_from_geopt", "applied": False, "points": 0}]}))
    before = met.read_bytes()
    assert isrc.heights_from_geopotential(ROW, met) is None
    assert met.read_bytes() == before


def test_q_without_r_reads_as_specific_humidity(tmp_path):
    met = write_met(tmp_path / "MET", humidity=("SPECHUMD",))
    assert isrc.humidity_from_decode(ROW, met)["first_guess"]["use_spechumd"] == "yes"
    both = write_met(tmp_path / "MET2", humidity=("RH", "SPECHUMD"))
    assert isrc.humidity_from_decode(ROW, both) is ROW


def test_the_ecmwf_vtable_reads_pressure_level_geopotential():
    text = (isrc.VTABLE_ROOT / "vtables/Vtable.ECMWF-OD.rw").read_text()
    rows = [line.split("|") for line in text.splitlines() if line.count("|") >= 11]
    geopt = [r for r in rows if r[4].strip() == "GEOPT"]
    assert len(geopt) == 1
    assert [c.strip() for c in geopt[0][7:11]] == ["0", "3", "4", "100"]
    assert geopt[0][6].strip() == ""  # scratch: the writer consumes it and writes HGT


def test_every_ecmwf_open_data_row_declares_gh_gravity_and_a_wrong_value_is_refused():
    table = isrc.load_table()
    rows = [r for r in table["sources"] if r.get("decode", {}).get("vtable") == "vtables/Vtable.ECMWF-OD.rw"]
    assert rows and all(r["decode"]["geopotential_gravity"] == 9.80665 for r in rows)
    bad = json.loads(json.dumps(rows[0]))
    bad["decode"]["geopotential_gravity"] = 98.0665
    with pytest.raises(isrc.InitSourceRefusal, match="geopotential_gravity"):
        isrc.validate_row(bad)
