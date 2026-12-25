"""A blended start keeps the inside source's snow, graupel and ice where the outside source posts none."""
import numpy as np
import pytest
from netCDF4 import Dataset

import test_blend_classic_route as parts
from woof.hex import blend_start as blend


@pytest.mark.parametrize("route", ["classic", "netcdf4"])
@pytest.mark.parametrize("lid", [None, (6000.0, 12000.0)])
def test_snow_only_the_inside_half_holds_is_blended_against_none(tmp_path, monkeypatch, route, lid):
    # THE BREAKAGE (HRRR inside GEFS, 3 km over Oklahoma and Arkansas, 2026-12-23 06Z): the start held no snow, graupel
    # or ice at all; 1.7 of 11.9 mm of cloud and rain were left in the storms.
    outside, inside = parts._case(tmp_path, monkeypatch)
    cell3 = ("Time", "nCells", "nVertLevels")
    with Dataset(outside, "r+") as f:
        f.createVariable("qc", "f4", cell3)[:] = 1e-4
    with Dataset(inside, "r+") as f:
        f.createVariable("qc", "f4", cell3)[:] = 3e-4
        f.createVariable("qs", "f4", cell3)[:] = 5e-3
        f["qs"].units = "kg kg^{-1}"
        f.createVariable("ni", "f4", cell3)[:] = 2e4
    out = tmp_path / "out.nc"
    result = blend.blend_inits(outside, inside, out, parent_grid=tmp_path / "grid", cut_grid=tmp_path / "cut",
                               taper_km=4000.0, lid_m=lid, route=route)
    with Dataset(out) as f:
        # qc is in both halves: its own share of the way from outside to inside is the weight.
        share = (np.asarray(f["qc"][0], dtype=np.float64) - 1e-4) / 2e-4
        assert 0.0 < share.max() <= 1.0 + 1e-5 and share.min() < 1e-5
        assert np.allclose(f["qs"][0], 5e-3 * share, atol=5e-8)
        assert np.allclose(f["ni"][0], 2e4 * share, atol=0.3)
        assert f["qs"].units == "kg kg^{-1}" and "only_inside" not in f.variables
        assert len(f.dimensions["Time"]) == 1
    assert set(result["cloud_only_inside"]) == {"qs", "ni"} and result["fields_only_inside"] == ["only_inside"]


def test_a_start_whose_halves_hold_the_same_fields_is_not_opened_again(tmp_path, monkeypatch):
    outside, inside = parts._case(tmp_path, monkeypatch)
    result = blend.blend_inits(outside, inside, tmp_path / "out.nc", parent_grid=tmp_path / "grid",
                               cut_grid=tmp_path / "cut", taper_km=4000.0)
    assert result["cloud_only_inside"] == {}


def test_rain_of_both_halves_keeps_drops_of_a_sound_size_in_the_taper(tmp_path, monkeypatch):
    # The outside half has rain without a drop number. The inside's few drops alone would make the mixed rain too large.
    outside, inside = parts._case(tmp_path, monkeypatch)
    cell3 = ("Time", "nCells", "nVertLevels")
    for path, rain in ((outside, 1e-3), (inside, 2e-3)):
        with Dataset(path, "r+") as f:
            f.createVariable("qr", "f4", cell3)[:] = rain
            if path == inside:
                f.createVariable("nr", "f4", cell3)[:] = 2e-3 * 1.576e7       # 1 mm drops here too
    blend.blend_inits(outside, inside, tmp_path / "out.nc", parent_grid=tmp_path / "grid", cut_grid=tmp_path / "cut",
                      taper_km=4000.0)
    with Dataset(tmp_path / "out.nc") as f:
        rain, drops = np.asarray(f["qr"][0], dtype=np.float64), np.asarray(f["nr"][0], dtype=np.float64)
    mixed = rain > 1e-3 * (1 + 1e-6)
    assert mixed.any() and np.allclose(drops[mixed], rain[mixed] * 1.576e7, rtol=1e-4)
    assert not drops[rain < 1e-3 * (1 - 1e-6)].any()
