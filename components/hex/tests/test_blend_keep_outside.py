"""A blend row may keep named fields from its outside init: hrrr-gfs-gfssoil keeps GFS's soil under HRRR's air.

THE BREAKAGE (hex-t2-night, zoom 96 to 3 km over Oklahoma, 2026-12-08 06Z, convection_permitting): hrrr-gfs
gave the zoom core HRRR's RUC soil on Noah's layers, 6.5 K under the Oklahoma Mesonet at 5 cm and 6.1 K at 10 cm under
sod (118 sites; GFS 2.6 and 2.0 K under), while its air took the start's 2 m temperature from +3.0 K to +0.2 K at 186
ASOS.  There was no way to take HRRR's air without HRRR's soil.
"""
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import blend_start as blend, init_sources

from test_blend_classic_route import _case


def test_gfssoil_row_is_hrrr_gfs_with_the_outside_soil_kept():
    table = init_sources.load_table()
    row = init_sources.resolve_source(table, "hrrr-gfs-gfssoil")
    base = init_sources.resolve_source(table, "hrrr-gfs")
    block, plain = blend.blend_block(row), blend.blend_block(base)
    assert block["keep_outside"] == ["tslb", "smois", "sh2o"]
    assert "keep_outside" not in plain
    for key in ("inside", "outside", "taper_km", "lid_taper_m"):
        assert block[key] == plain[key], key
    assert init_sources.resolve_source(table, "hrrr-gfs-soil-gfs")["id"] == "hrrr-gfs-gfssoil"
    # opt-in by name: the zoom door's automatic choice meets hrrr-gfs (same inside, same taper) first
    blends = [r["id"] for r in table["sources"] if r.get("blend")]
    assert blends.index("hrrr-gfs") < blends.index("hrrr-gfs-gfssoil")


@pytest.mark.parametrize("bad", [[], "tslb", [""], [3]])
def test_keep_outside_must_name_fields(bad):
    row = {"id": "x", "blend": {"inside": "hrrr", "outside": "gfs", "taper_km": 100, "keep_outside": bad}}
    with pytest.raises(blend.BlendRefusal):
        blend.blend_block(row)


@pytest.mark.parametrize("route", ["netcdf4", "auto"])
def test_kept_field_is_the_outside_inits_and_the_rest_still_blends(tmp_path, monkeypatch, route):
    outside, inside = _case(tmp_path, monkeypatch)
    kwargs = dict(taper_km=4000.0, parent_grid=Path("grid"), cut_grid=Path("cut"), lid_m=None, workers=2, route=route)
    plain = blend.blend_inits(outside, inside, tmp_path / "plain.nc", **kwargs)
    kept = blend.blend_inits(outside, inside, tmp_path / "kept.nc", keep_outside=["skintemp"], **kwargs)
    assert "skintemp" in plain["fields_blended"] and plain["fields_kept_outside"] == []
    assert "skintemp" not in kept["fields_blended"] and kept["fields_kept_outside"] == ["skintemp"]
    with Dataset(str(outside)) as o, Dataset(str(tmp_path / "kept.nc")) as k, Dataset(str(tmp_path / "plain.nc")) as p:
        assert np.array_equal(np.asarray(k["skintemp"][:]), np.asarray(o["skintemp"][:]))
        assert not np.array_equal(np.asarray(p["skintemp"][:]), np.asarray(o["skintemp"][:]))
        for name in ("theta", "u", "vorticity_like"):
            assert np.array_equal(np.asarray(k[name][:]), np.asarray(p[name][:])), name
