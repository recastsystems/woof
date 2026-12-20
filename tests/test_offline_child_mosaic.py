"""``woof downscale`` with Noah mosaic: the parts that need no card.

The offline child builds its land-use tiles with the door every route
shares (woof/core/noah_mosaic_door.py), from the LANDUSEF of the source its
dominant category came from.  These hold which source that is, what is
still refused and why, the shared file reader and the tiles built from
each source. The CLI and GPU tests live in test_offline_child_mosaic_execution.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.offline_child import (OfflineChildContractError,
                                 OfflineChildPlacement, child_mosaic_landuse,
                                 child_mosaic_refusal, read_child_surface_state)

NY, NX = 6, 9          # child mass grid
PNY, PNX = 12, 14      # parent mass grid
NCAT = 21              # MODIFIED_IGBP_MODIS_NOAH


def _cfg(mosaic=1, **extra):
    values = dict(sf_surface_mosaic=mosaic, mosaic_cat=3, ny=NY, nx=NX,
                  sf_surface_physics=2, sf_urban_physics=0,
                  mosaic_urban_canopy="dominant", fractional_seaice=0)
    values.update(extra)
    return SimpleNamespace(**values)


def _fractions(ny, nx, seed=7):
    rng = np.random.default_rng(seed)
    raw = rng.random((NCAT, ny, nx)).astype(np.float32) ** 4
    return (raw / raw.sum(axis=0, keepdims=True)).astype(np.float32)


def _wrf_file(path: Path, *, ny, nx, landusef=None, axes="land_cat_stag",
              isurban=13, geogrid=False) -> Path:
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("south_north", ny)
        ds.createDimension("west_east", nx)
        ds.setncattr("MMINLU", "MODIFIED_IGBP_MODIS_NOAH")
        ds.setncattr("ISWATER", np.int32(17))
        ds.setncattr("ISLAKE", np.int32(21))
        ds.setncattr("ISICE", np.int32(15))
        if isurban is not None:
            ds.setncattr("ISURBAN", np.int32(isurban))
        lu = ds.createVariable("LU_INDEX", "f4", ("Time", "south_north",
                                                  "west_east"))
        lu[0] = np.ones((ny, nx), np.float32)
        dims = ("Time", "south_north", "west_east")
        if geogrid:
            ds.createDimension("month", 12)
            ds.createVariable("GREENFRAC", "f4", ("Time", "month", *dims[1:]))[0] = 0.5
            names = ("SCT_DOM", "SOILTEMP", "HGT_M", "XLAT_M", "XLONG_M")
        else:
            ds.createDimension("soil_layers_stag", 4)
            for name in ("TSLB", "SMOIS"):
                ds.createVariable(name, "f4", ("Time", "soil_layers_stag", *dims[1:]))[0] = 1
            names = ("TSK", "ISLTYP", "SNOW", "VEGFRA", "TMN")
        for name in ("LANDMASK", *names):
            ds.createVariable(name, "f4", dims)[0] = 1
        if landusef is not None:
            ds.createDimension(axes, landusef.shape[0])
            var = ds.createVariable("LANDUSEF", "f4",
                                    ("Time", axes, "south_north", "west_east"))
            var[0] = landusef
    return path


def _surface(identity=None):
    return SimpleNamespace(identity=identity or {
        "MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17, "ISLAKE": 21,
        "ISICE": 15, "ISOILWATER": 14})


def _geography(landusef, landmask):
    return SimpleNamespace(
        fields={"LANDUSEF": landusef, "LANDMASK": landmask},
        landuse_attrs={"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17,
                       "ISLAKE": 21, "ISICE": 15, "ISURBAN": 13,
                       "NUM_LAND_CAT": NCAT})


# -- what is refused, and what is not --------------------------------------

def test_mosaic_off_is_never_refused_and_builds_nothing(tmp_path):
    bare = _wrf_file(tmp_path / "bare.nc", ny=PNY, nx=PNX)
    cfg = _cfg(mosaic=0)
    for own in (True, False):
        assert child_mosaic_refusal(cfg, own_geography=own, parent_frame=bare) is None
    assert child_mosaic_landuse(cfg, surface=_surface()) is None


def test_own_geography_child_is_admitted():
    assert child_mosaic_refusal(_cfg(), own_geography=True) is None


def test_surface_file_with_landusef_is_admitted(tmp_path):
    path = _wrf_file(tmp_path / "wrfinput_d02", ny=NY, nx=NX,
                     landusef=_fractions(NY, NX))
    assert child_mosaic_refusal(_cfg(), own_geography=True,
                                surface_from=path) is None


def test_surface_file_without_landusef_is_refused_by_name(tmp_path):
    path = _wrf_file(tmp_path / "history_d02", ny=NY, nx=NX)
    why = child_mosaic_refusal(_cfg(), own_geography=True, surface_from=path)
    assert why is not None
    assert str(path) in why and "carries no LANDUSEF" in why
    assert "sf_surface_mosaic = 0" in why


def test_gpuwm_parent_history_without_landusef_is_refused_by_name(tmp_path):
    parent = _wrf_file(tmp_path / "wrfout_d01", ny=PNY, nx=PNX)
    why = child_mosaic_refusal(_cfg(), own_geography=False,
                               parent_frame=parent)
    assert why is not None
    assert "--parent-terrain" in why and "woof history never does" in why
    # The remedy names the route that does build the tiles.
    assert "own geography" in why


def test_wrf_parent_history_with_landusef_is_admitted(tmp_path):
    parent = _wrf_file(tmp_path / "wrfout_d01", ny=PNY, nx=PNX,
                       landusef=_fractions(PNY, PNX))
    assert child_mosaic_refusal(_cfg(), own_geography=False,
                                parent_frame=parent) is None


def _parent_checkpoint(path: Path, *, mosaic_cat=3, tiles=True, seed=5):
    """A woof checkpoint of a mosaic parent: the door's own tiles on it."""
    from woof.core.noah_mosaic import lsm_mosaic_init

    luf = _fractions(PNY, PNX, seed=seed)
    landmask = np.ones((PNY, PNX), np.float32)
    landmask[0, :4] = 0.0
    luf[:, 0, :4] = 0.0
    luf[16, 0, :4] = 1.0                    # ISWATER 17: open water
    ivgtyp = (np.argmax(luf, axis=0) + 1).astype(np.int32)
    z = np.zeros((PNY, PNX), np.float32)
    soil = np.zeros((4, PNY, PNX), np.float32)
    built = lsm_mosaic_init(
        luf, ivgtyp=ivgtyp, xland=np.where(landmask > 0.5, 1, 2).astype(
            np.float32), xice=z, mosaic_cat=mosaic_cat, iswater=17, isice=15,
        fractional_seaice=False, tsk=z, tslb=soil, smois=soil, sh2o=soil,
        snow=z, snowc=z, snowh=z, canwat=z, albedo=z, albbck=z, emiss=z,
        embck=z, znt=z)
    arrays = {"fields/tsk": z}
    if tiles:
        arrays["fields/landusef2"] = built["landusef2"]
        arrays["fields/mosaic_cat_index"] = built["mosaic_cat_index"]
    np.savez(path, **arrays)
    return path, built, landmask, ivgtyp


def test_gpuwm_parent_with_mosaic_checkpoint_is_admitted(tmp_path):
    parent = _wrf_file(tmp_path / "wrfout_d01", ny=PNY, nx=PNX)
    ckpt, *_ = _parent_checkpoint(tmp_path / "rst.npz")
    assert child_mosaic_refusal(_cfg(), own_geography=False,
                                parent_frame=parent,
                                parent_restart=ckpt) is None


def test_gpuwm_parent_without_tiles_or_with_fewer_is_refused(tmp_path):
    parent = _wrf_file(tmp_path / "wrfout_d01", ny=PNY, nx=PNX)
    bare, *_ = _parent_checkpoint(tmp_path / "bare.npz", tiles=False)
    why = child_mosaic_refusal(_cfg(), own_geography=False,
                               parent_frame=parent, parent_restart=bare)
    assert why is not None and "did not run mosaic" in why
    two, *_ = _parent_checkpoint(tmp_path / "two.npz", mosaic_cat=2)
    why = child_mosaic_refusal(_cfg(), own_geography=False,
                               parent_frame=parent, parent_restart=two)
    assert why is not None and "2 Noah mosaic tiles" in why


def test_child_of_a_gpuwm_mosaic_parent_runs_its_donor_cells_tiles(tmp_path):
    """Rebuilt by the shared door, each child cell gets its donor cell's tiles."""
    from woof.core.nest_interp import mask_donor_index
    from woof.core.noah_mosaic_door import attach_noah_mosaic_to_driver

    parent = _wrf_file(tmp_path / "wrfout_d01", ny=PNY, nx=PNX)
    ckpt, built, landmask, ivgtyp = _parent_checkpoint(tmp_path / "rst.npz")
    placement = OfflineChildPlacement(
        parent_nx=PNX, parent_ny=PNY, child_nx=NX, child_ny=NY,
        parent_grid_ratio=3, i_parent_start=4, j_parent_start=4)
    got = child_mosaic_landuse(_cfg(), surface=_surface(), parent_frame=parent,
                               parent_restart=ckpt, placement=placement)
    assert got["processed"] is True and "checkpoint" in got["source"]
    assert got["landusef"].shape == (NCAT, NY, NX)
    ci, _ = mask_donor_index(NX, 3, 4)
    cj, _ = mask_donor_index(NY, 3, 4)
    child = _Driver(landmask[np.ix_(cj, ci)], ivgtyp[np.ix_(cj, ci)])
    attach_noah_mosaic_to_driver(
        child, _cfg(), landusef=got["landusef"], processed=True,
        landuse_attrs=got["landuse_attrs"], landmask=None,
        fractional_seaice=False)
    want_index = built["mosaic_cat_index"][:, cj][:, :, ci]
    want_weight = built["landusef2"][:, cj][:, :, ci]
    weighted = want_weight > 0
    assert np.array_equal(child.fields["mosaic_cat_index"][weighted],
                          want_index[weighted])
    np.testing.assert_allclose(child.fields["landusef2"], want_weight,
                               rtol=0, atol=2e-7)


def test_warm_mosaic_carries_only_the_overlap(tmp_path, monkeypatch):
    from woof import offline_child_warm as warm
    from woof.core.noah_mosaic import mosaic_array_shapes
    from woof.core import diagnostics
    from woof.ingest import nest_init

    cfg = _cfg(grid_id=2, nz=8, dx=320, dy=320)
    fields = {key: np.zeros(shape, dtype=dtype)
              for key, (shape, dtype) in mosaic_array_shapes(3, NY, NX).items()}
    stored = {f"fields/{key}": arr + np.arange(NX, dtype=arr.dtype)
              for key, arr in fields.items()}
    monkeypatch.setattr(warm, "_load", lambda path: ({}, stored))
    monkeypatch.setattr(diagnostics, "update_diagnostics", lambda *args: None)
    monkeypatch.setattr(nest_init, "seed_rk_time_t_copies", lambda child: [])
    driver = SimpleNamespace(fields=fields)
    args = dict(checkpoint=tmp_path / "previous.npz", shift=(2, 0))
    warm.apply_warm_start(SimpleNamespace(), cfg, driver, **args)
    for key, arr in fields.items():
        np.testing.assert_array_equal(arr[..., :-2], stored[f"fields/{key}"][..., 2:])
        assert not arr[..., -2:].any()
    del stored["fields/landusef2"]
    with pytest.raises(warm.WarmStartRefusal, match="landusef2"):
        warm.apply_warm_start(SimpleNamespace(), cfg, driver, **args)


def test_own_geography_takes_the_static_build_raw_like_the_nest_door():
    luf = _fractions(NY, NX)
    mask = np.ones((NY, NX), np.float32)
    got = child_mosaic_landuse(_cfg(), surface=_surface(),
                               geography=_geography(luf, mask))
    assert got["processed"] is False       # real.exe's edits run in the door
    assert np.array_equal(got["landusef"], luf)
    assert got["landmask"] is mask or np.array_equal(got["landmask"], mask)
    assert got["landuse_attrs"]["ISURBAN"] == 13


def test_surface_file_takes_the_files_landusef_as_real_exe_left_it(tmp_path):
    luf = _fractions(NY, NX)
    path = _wrf_file(tmp_path / "wrfinput_d02", ny=NY, nx=NX, landusef=luf,
                     isurban=13)
    # The file wins over the own geography, as it does for LU_INDEX.
    got = child_mosaic_landuse(
        _cfg(), surface=read_child_surface_state(
            path, child_ny=NY, child_nx=NX, num_soil_layers=4, mosaic=True),
        surface_from=path,
        geography=_geography(np.zeros_like(luf), np.zeros((NY, NX))))
    assert got["processed"] is True
    assert np.array_equal(got["landusef"], luf)
    assert got["landuse_attrs"]["ISURBAN"] == 13


def test_parent_history_landusef_is_copied_from_the_donor_cell(tmp_path):
    from woof.core.nest_interp import mask_donor_index

    parent_luf = _fractions(PNY, PNX, seed=3)
    parent = _wrf_file(tmp_path / "wrfout_d01", ny=PNY, nx=PNX,
                       landusef=parent_luf)
    placement = OfflineChildPlacement(
        parent_nx=PNX, parent_ny=PNY, child_nx=NX, child_ny=NY,
        parent_grid_ratio=3, i_parent_start=4, j_parent_start=4)
    got = child_mosaic_landuse(_cfg(), surface=_surface(),
                               parent_frame=parent, placement=placement)
    ci, _ = mask_donor_index(NX, 3, 4)
    cj, _ = mask_donor_index(NY, 3, 4)
    assert got["processed"] is True
    for j in range(NY):
        for i in range(NX):
            assert np.array_equal(got["landusef"][:, j, i],
                                  parent_luf[:, cj[j], ci[i]])


def test_parent_history_without_landusef_raises_the_refusal(tmp_path):
    parent = _wrf_file(tmp_path / "wrfout_d01", ny=PNY, nx=PNX)
    placement = OfflineChildPlacement(
        parent_nx=PNX, parent_ny=PNY, child_nx=NX, child_ny=NY,
        parent_grid_ratio=3, i_parent_start=4, j_parent_start=4)
    with pytest.raises(OfflineChildContractError, match="woof history"):
        child_mosaic_landuse(_cfg(), surface=_surface(), parent_frame=parent,
                             placement=placement)


def test_landusef_on_another_grid_is_refused(tmp_path):
    path = _wrf_file(tmp_path / "wrfinput_d02", ny=NY + 1, nx=NX,
                     landusef=_fractions(NY + 1, NX))
    with pytest.raises(OfflineChildContractError, match="EXACT child grid"):
        read_child_surface_state(path, child_ny=NY, child_nx=NX,
                                 num_soil_layers=4, mosaic=True)


# -- the shared reader (the wrfinput door reads files with it too) ----------

@pytest.mark.parametrize("axes", ["land_cat_stag", "land_cat"])
def test_read_file_landusef_reads_wrf_and_geogrid_axes(tmp_path, axes):
    from woof.core.noah_mosaic_door import read_file_landusef

    luf = _fractions(NY, NX)
    path = _wrf_file(tmp_path / "f.nc", ny=NY, nx=NX, landusef=luf, axes=axes)
    got = read_file_landusef(path)
    assert got.shape == (NCAT, NY, NX) and np.array_equal(got, luf)


def test_read_file_landusef_refuses_other_axes_and_says_absent(tmp_path):
    from woof.core.noah_mosaic_door import read_file_landusef

    wrong = _wrf_file(tmp_path / "w.nc", ny=NY, nx=NX,
                      landusef=_fractions(NY, NX), axes="z")
    with pytest.raises(ValueError, match="wrong axes"):
        read_file_landusef(wrong)
    assert read_file_landusef(_wrf_file(tmp_path / "n.nc", ny=NY,
                                        nx=NX)) is None


# -- the tiles the shared door builds from the child's source ---------------

class _Driver:
    def __init__(self, landmask, ivgtyp):
        ny, nx = landmask.shape
        z = np.zeros((ny, nx), np.float32)
        self.fields = {
            "ivgtyp": ivgtyp.astype(np.int32), "xice": z.copy(),
            "xland": np.where(landmask > 0.5, 1.0, 2.0).astype(np.float32),
            "tsk": z + 285.0, "tslb": np.zeros((4, ny, nx), np.float32) + 283,
            "smois": np.zeros((4, ny, nx), np.float32) + 0.3,
            "sh2o": np.zeros((4, ny, nx), np.float32) + 0.3,
            **{n: z.copy() for n in ("snow", "snowc", "snowh", "canwat")},
            "albedo": z + 0.2, "albbck": z + 0.2, "emiss": z + 0.95,
            "embck": z + 0.95, "znt": z + 0.1}
        self.noah_params = SimpleNamespace(lucats=NCAT)


@pytest.mark.parametrize("geo", [False, True])
def test_child_tiles_match_in_tree_initialization(tmp_path, geo):
    from woof.core.noah_mosaic_door import (
        attach_noah_mosaic_to_driver, attach_wrfinput_noah_mosaic)
    from woof.offline_child_run import _attach_child_mosaic

    fractions = _fractions(NY, NX)
    path = _wrf_file(tmp_path / ("geo_em.d02.nc" if geo else "wrfinput_d02"),
                     ny=NY, nx=NX, landusef=fractions, geogrid=geo,
                     axes="land_cat" if geo else "land_cat_stag")
    surface = read_child_surface_state(path, child_ny=NY, child_nx=NX,
                                       num_soil_layers=4, mosaic=True)
    cfg = _cfg()
    data = child_mosaic_landuse(cfg, surface=surface, surface_from=path)
    assert data["processed"] is not geo
    mask, lu = surface.fields["LANDMASK"], surface.fields["LU_INDEX"]
    nest, child = _Driver(mask, lu), _Driver(mask, lu)
    if geo:
        assert "TSLB" not in surface.fields and "TMN" in surface.fields
        attach_noah_mosaic_to_driver(
            nest, cfg, landusef=fractions, landmask=mask, processed=False,
            landuse_attrs=_geography(fractions, mask).landuse_attrs,
            fractional_seaice=False)
    else:
        restored = SimpleNamespace(path=path, raw={}, global_attributes=dict(surface.identity))
        attach_wrfinput_noah_mosaic(nest, cfg, restored, fractional_seaice=False)
    _attach_child_mosaic(child, cfg, data)
    assert child.noah_mosaic == nest.noah_mosaic
    assert child.fields["landusef2"].shape == (3, NY, NX)
    assert set(child.fields) == set(nest.fields)
    for key, expected in nest.fields.items():
        assert child.fields[key].tobytes() == expected.tobytes(), key


def test_own_geography_tiles_equal_the_nest_doors_on_the_same_static():
    """The child hands the door exactly what prepare_child_case hands it."""
    from woof.core.noah_mosaic_door import attach_noah_mosaic_to_driver

    luf = _fractions(NY, NX)
    landmask = np.ones((NY, NX), np.float32)
    landmask[0, :3] = 0.0
    ivgtyp = np.argmax(luf, axis=0) + 1
    ivgtyp[0, :3] = 17
    geography = _geography(luf, landmask)
    cfg = _cfg()

    nest = _Driver(landmask, ivgtyp)
    attach_noah_mosaic_to_driver(
        nest, cfg, landusef=geography.fields["LANDUSEF"], processed=False,
        landuse_attrs=geography.landuse_attrs, landmask=landmask,
        fractional_seaice=False)

    child = _Driver(landmask, ivgtyp)
    got = child_mosaic_landuse(cfg, surface=_surface(), geography=geography)
    attach_noah_mosaic_to_driver(
        child, cfg, landusef=got["landusef"], processed=got["processed"],
        landuse_attrs=got["landuse_attrs"], landmask=got["landmask"],
        fractional_seaice=False)

    assert child.noah_mosaic == nest.noah_mosaic
    for name in ("landusef2", "mosaic_cat_index", "tsk_mosaic",
                 "tslb_mosaic", "smois_mosaic"):
        assert child.fields[name].tobytes() == nest.fields[name].tobytes()
    assert child.fields["landusef2"].shape == (3, NY, NX)
