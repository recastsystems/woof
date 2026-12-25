"""A blended start's open water takes the outside init's water surface, not HRRR's lake model or its search.

THE BREAKAGE (hex-t2-night, zoom 96 to 3 km over Oklahoma, hrrr-gfs 2026-12-08 06Z, convection_permitting):
the blend carried HRRR's lake surfaces into the core, up to 293.9 K (Tawakoni, Richland-Chambers), +4.2 K at the USGS
Hubbard Creek gauge, +2.3 at Cheney, +1.2 at Maumelle, where the fixed door's outside init stood -1.0, -0.9, -0.3 K.
"""
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import blend_start as blend, init_sources

from test_blend_classic_route import _case


def _add_surface(path, cells, *, water, sst, ice=None):
    with Dataset(str(path), "r+") as f:
        f.createDimension("nSoilLevels", 4)
        f.createVariable("landmask", "i4", ("nCells",))[:] = np.where(water, 0, 1)
        f.createVariable("xice", "f4", ("Time", "nCells"))[:] = (np.zeros(cells) if ice is None else ice)[None]
        land = 275.0 + 0.01 * np.arange(cells)
        for name in ("sst", "tmn"):
            f.createVariable(name, "f4", ("Time", "nCells"))[:] = np.where(water, sst, land)[None]
        f.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[:] = \
            np.repeat(np.where(water, sst, land)[None, :, None], 4, axis=2)
        f["skintemp"][0, :] = np.where(water, sst, np.asarray(f["skintemp"][0, :]))


def _pair(tmp_path, monkeypatch):
    outside, inside = _case(tmp_path, monkeypatch)
    keep = blend._element_index  # the cut's cells are a subset of the parent's: find them by coordinates
    with Dataset(str(outside)) as o, Dataset(str(inside)) as i:
        n_out, n_in = len(o.dimensions["nCells"]), len(i.dimensions["nCells"])
    water_out = np.arange(n_out) % 3 == 0
    parent = blend._grid_geometry(Path("grid"))["Cell"]
    cut = blend._grid_geometry(Path("cut"))["Cell"]
    where = keep(cut, parent, "Cell")
    ice = np.zeros(n_out)
    ice[np.flatnonzero(water_out)[:2]] = 0.7                    # two ice-covered water cells keep the blend
    _add_surface(outside, n_out, water=water_out, sst=284.0, ice=ice)
    _add_surface(inside, n_in, water=water_out[where], sst=293.9, ice=ice[where])
    return outside, inside, water_out, ice, where


@pytest.mark.parametrize("route", ["netcdf4", "auto"])
def test_open_water_takes_the_outside_surface_and_land_still_blends(tmp_path, monkeypatch, route):
    outside, inside, water, ice, where = _pair(tmp_path, monkeypatch)
    kwargs = dict(taper_km=4000.0, parent_grid=Path("grid"), cut_grid=Path("cut"), lid_m=None, workers=2, route=route)
    old = blend.blend_inits(outside, inside, tmp_path / "old.nc", **kwargs)
    # outside_all: every open-water cell (this case's random mesh has no ocean to keep; the default "outside" keeps
    # the ocean blended, tests/test_blend_ocean_keeps_blend.py)
    new = blend.blend_inits(outside, inside, tmp_path / "new.nc", water_from="outside_all", **kwargs)
    assert old["water"] == {"water_from": "inside"}
    assert new["water"]["applied"] and new["water"]["fields_moved"]["sst"]["cells"] > 0, new["water"]
    open_water = water & (ice <= 0)
    blended_water = np.zeros_like(water)
    blended_water[where] = True
    with Dataset(str(outside)) as o, Dataset(str(tmp_path / "old.nc")) as a, Dataset(str(tmp_path / "new.nc")) as b:
        for name in ("sst", "skintemp", "tmn", "tslb"):
            ov, av, bv = (np.asarray(d[name][:]) for d in (o, a, b))
            assert np.array_equal(bv[0, open_water], ov[0, open_water]), name          # outside's water
            assert np.any(av[0, open_water & blended_water] != ov[0, open_water & blended_water]), name  # was HRRR's
            assert np.array_equal(bv[0, ~open_water], av[0, ~open_water]), name        # land and ice: the blend
        for name in ("theta", "u", "vorticity_like"):
            assert np.array_equal(np.asarray(a[name][:]), np.asarray(b[name][:])), name


def test_rows_default_to_outside_water_and_may_keep_the_inside():
    table = init_sources.load_table()
    for row_id in ("hrrr-gfs", "hrrr-gfs-gfssoil"):
        block = blend.blend_block(init_sources.resolve_source(table, row_id))
        assert block.get("water_from", "outside") == "outside"
    row = {"id": "x", "blend": {"inside": "hrrr", "outside": "gfs", "taper_km": 100, "water_from": "inside"}}
    assert blend.blend_block(row)["water_from"] == "inside"
    row["blend"]["water_from"] = "hrrr"
    with pytest.raises(blend.BlendRefusal):
        blend.blend_block(row)


def test_the_door_passes_the_rows_water_choice():
    import inspect
    assert 'water_from=block.get("water_from", "outside")' in inspect.getsource(blend)


@pytest.mark.parametrize("ice_in", ["inside", "outside"])
@pytest.mark.parametrize("route", ["netcdf4", "auto"])
def test_a_cell_with_ice_in_one_half_takes_its_ground_from_one_half(tmp_path, monkeypatch, route, ice_in):
    """hrrr-gfs, 12 km, 20 Dec 2026 18Z: HRRR's ice on Lake Winnebago at a weight under one half left an ice fraction of
    0.05 under a water flag; ice at a weight over one half kept the water's vegetation type. The forecast refuses both."""
    from woof.hex.surface_signature import classify_native_surface

    outside, inside, water, _, where = _pair(tmp_path, monkeypatch)
    kinds = {"xland": (1.0, 2.0), "ivgtyp": (15, 17), "isltyp": (16, 14), "xice": (0.6, 0.0), "ice_thickness": (0.4, 0.0),
             "skintemp": (268.0, 284.0)}                        # on ice, on open water
    for path, lakes, iced in ((outside, water, ice_in == "outside"), (inside, water[where], ice_in == "inside")):
        with Dataset(str(path), "r+") as f:
            for name, kind, dims, land in (("xland", "f4", ("Time", "nCells"), 1), ("ivgtyp", "i4", ("nCells",), 7),
                                           ("ice_thickness", "f4", ("Time", "nCells"), 0), ("isltyp", "i4", ("nCells",), 7)):
                variable = f[name] if name in f.variables else f.createVariable(name, kind, dims)
                variable[:] = np.full(variable.shape[:-1] + (len(f.dimensions["nCells"]),), land)
            for name, (ice, open_water) in kinds.items():
                values = np.asarray(f[name][:])
                values[..., lakes] = ice if iced else open_water
                f[name][:] = values
    result = blend.blend_inits(outside, inside, tmp_path / "out.nc", taper_km=4000.0, parent_grid=Path("grid"),
                               cut_grid=Path("cut"), lid_m=None, workers=2, route=route)
    weight = result["_cell_weights"]
    mixed = where[water[where]]
    mixed = mixed[weight[mixed] > 0]
    assert result["ice_from_one_half"]["cells"] == mixed.size > 1
    heavy = weight[mixed] >= 0.5
    assert heavy.any() and not heavy.all()
    on_ice = heavy if ice_in == "inside" else ~heavy
    with Dataset(str(tmp_path / "out.nc")) as f:
        ground = {name: np.asarray(f[name][:]).reshape(-1) for name in (*kinds, "landmask")}
    for name, (ice, open_water) in kinds.items():
        assert np.array_equal(ground[name][mixed], np.where(on_ice, ice, open_water).astype(ground[name].dtype)), name
    counts, _ = classify_native_surface(xice_threshold=0.02, **{k: ground[k] for k in ("xland", "xice", "ivgtyp", "landmask")})
    assert counts["sea_ice_columns"] == int((ground["xice"] >= 0.02).sum()) >= int(on_ice.sum())


@pytest.mark.parametrize("route", ["netcdf4", "auto"])
def test_ice_in_both_halves_keeps_the_thickness_that_one_half_knows(tmp_path, monkeypatch, route):
    """0 on ice means the source has no thickness (HRRR): averaged in, GFS's 0.5 m became 0.1 m at HRRR weight 0.8."""
    outside, inside, water, _, where = _pair(tmp_path, monkeypatch)
    for path, lakes, thickness in ((outside, water, 0.5), (inside, water[where], 0.0)):
        with Dataset(str(path), "r+") as f:
            f["xice"][0, :] = np.where(lakes, 0.6, 0.0)
            f.createVariable("ice_thickness", "f4", ("Time", "nCells"))[0, :] = np.where(lakes, thickness, 0.0)
    result = blend.blend_inits(outside, inside, tmp_path / "out.nc", taper_km=4000.0, parent_grid=Path("grid"),
                               cut_grid=Path("cut"), lid_m=None, workers=2, route=route)
    both = where[water[where]]
    assert result["ice_from_one_half"]["thickness_cells"] == int((result["_cell_weights"][both] > 0).sum()) > 1
    with Dataset(str(tmp_path / "out.nc")) as f:
        assert np.array_equal(np.asarray(f["ice_thickness"][0]), np.where(water, 0.5, 0.0).astype("f4"))
