"""The lake analysis's ice is what the surface physics runs.

The defect: ``initialize_physics`` fixed the land, water and ice categories
from the input's sea ice and only then wrote the analysis's fraction into XICE.
A lake the analysis had 72 % frozen kept XLAND 2, its water land use and its
water column, so it ran as open water under a 273.05 K skin while SEAICE said
0.72.  A 3 km Great Lakes start of 2014-02-15 held 15,886 such cells.

The referee is this package's own preparation of the same cells with the ice in
the input (``preprocess_land_surface_soil``, ``initialize_landuse``), which
follows real.exe's adjust_for_seaice_pre and _post.
"""
from __future__ import annotations

import inspect
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from test_soil_node_contract import _node_contract

START = datetime(2014, 2, 15, tzinfo=timezone.utc)
NAN = np.nan
SHAPE = (2, 7)
#: Every land model a source prepares soil for.
LAYERS = {1: 5, 2: 4, 3: 9, 4: 4, 7: 2, 8: 3}
ATTRS = dict(mminlu="MODIFIED_IGBP_MODIS_NOAH", iswater=17, islake=21, isice=15)


def row(*values):
    return np.broadcast_to(np.asarray(values, np.float64), SHAPE).copy()


#: open lake | lake under the binary threshold | frozen lake | fully frozen lake
#: | lake the analysis does not reach | forest | sea
LU = row(21, 21, 21, 21, 21, 5, 17)
SOIL = row(14, 14, 14, 14, 14, 6, 14)
LAND = row(0, 0, 0, 0, 0, 1, 0)
LAKE = LU == 21
FRACTION = row(0.0, 0.3, 0.72, 1.0, NAN, NAN, NAN)
WATER = row(276.0, 274.5, 273.05, 273.15, NAN, NAN, NAN)
SKIN = row(262.0, 261.0, 260.0, 259.0, 277.0, 270.0, 278.0)
SST = row(276.0, 274.5, 273.05, 273.15, 277.0, 270.0, 278.0)


def config(**settings):
    values = dict(lake_state_source="auto", fractional_seaice=0, sf_lake_physics=0,
                  sf_surface_physics=3)
    values.update(settings)
    return SimpleNamespace(**values)


def prepare(scheme, fractional, xice, *, sst=SST, snow=0.0, seaice_threshold=100.0):
    """The soil state and land use a preparation gives these cells under ``xice``."""
    from woof.core.landuse import initialize_landuse
    from woof.ingest.ruc_soil import preprocess_land_surface_soil
    from woof.ingest.soil_contract import (MAPPED_SOIL_MOISTURE,
                                            MAPPED_SOIL_TEMPERATURE)
    fields = {"SKINTEMP": SKIN.copy(), "LANDSEA": LAND.copy(), "SEAICE": np.array(xice, np.float64),
              "SST": np.array(sst), "SNOW": np.full(SHAPE, snow), "SNOWH": np.full(SHAPE, snow / 100),
              MAPPED_SOIL_TEMPERATURE: np.full((9, *SHAPE), 280.0),
              MAPPED_SOIL_MOISTURE: np.full((9, *SHAPE), 0.3)}
    soil = preprocess_land_surface_soil(
        fields, sf_surface_physics=scheme, num_soil_layers=LAYERS[scheme], soil_type=SOIL,
        deep_soil_temperature=np.full(SHAPE, 280.0), soil_layer_contract=_node_contract(),
        landmask=LAND, water_temperature_policy="wrf_compat", fractional_seaice=bool(fractional),
        seaice_threshold=seaice_threshold)
    landuse = initialize_landuse(
        LU, soil_type=SOIL, landmask=LAND, snow=soil.snow_water, xice=soil.xice, valid_time=START,
        cen_lat=45.0, fractional_seaice=bool(fractional), soil_temperature=soil.soil_temperature,
        sst=sst, sea_ice_cells=soil.sea_ice_cells, **ATTRS)
    return soil, landuse


def placed(soil, landuse, *, sst=SST):
    """The driver fields as ``initialize_physics`` holds them when the analysis is bound."""
    f32 = np.float32
    return dict(
        landmask=landuse.landmask.copy(), xland=landuse.xland.copy(),
        ivgtyp=landuse.ivgtyp.copy(), isltyp=landuse.isltyp.copy(), mavail=landuse.mavail.copy(),
        lakemask=landuse.lakemask.copy(), snow=np.array(soil.snow_water, f32),
        snowh=np.array(soil.snow_depth, f32), tsk=np.array(soil.tsk, f32), sst=np.array(sst, f32),
        xice=np.array(soil.xice, f32), xicem=np.array(soil.xice, f32), vegfra=np.full(SHAPE, 50., f32),
        tmn=np.array(soil.deep_soil_temperature, f32), tslb=np.array(soil.soil_temperature, f32),
        smois=np.array(soil.soil_moisture, f32), sh2o=np.array(soil.liquid_moisture, f32))


def bind(fields, cfg, *, water=WATER, fraction=FRACTION, input_skin=SKIN, carried=False, **more):
    from woof.ingest import lake_ice_surface
    mask = fields["lakemask"] == 1
    mapped = {name: np.where(mask, value, NAN).astype(np.float32)
              for name, value in dict(water_temperature=water, ice_fraction=fraction, **more).items()
              if value is not None}
    receipt = {}
    ice = lake_ice_surface.bind(fields, cfg, xp=np, mask=mask, mapped=mapped, receipt=receipt,
                                input_skin=input_skin, carried=carried)
    return ice, receipt


def run_as_bound(scheme, fractional, xice=None, **how):
    """The fields, land use and receipt after the analysis is bound over an input with ``xice``."""
    cfg = config(sf_surface_physics=scheme, fractional_seaice=fractional)
    soil, landuse = prepare(scheme, fractional, np.zeros(SHAPE) if xice is None else xice)
    fields = placed(soil, landuse)
    ice, receipt = bind(fields, cfg, **how)
    if ice is not None:
        landuse, *_ = ice.reclassify(fields, landuse, landuse_dataset=ATTRS["mminlu"])
        ice.start_columns(fields, cfg)
    return fields, landuse, receipt


CASES = [(s, f) for s in LAYERS for f in (0, 1) if (s, f) not in ((1, 1), (8, 0))]


@pytest.mark.parametrize("scheme, fractional", CASES)
def test_a_lake_the_analysis_freezes_starts_as_the_same_ice_in_the_input_would(scheme, fractional):
    from dataclasses import fields as names
    threshold = 0.02 if fractional else 0.5
    ice_in_input = np.where(np.nan_to_num(FRACTION) >= threshold, np.nan_to_num(FRACTION), 0.0)
    soil, wanted_use = prepare(scheme, fractional, ice_in_input)
    wanted = placed(soil, wanted_use)
    got, landuse, receipt = run_as_bound(scheme, fractional)
    ice = LAKE & (ice_in_input > 0)
    assert receipt["ice_run_cells"] == ice.sum() and ice.sum() == (6 if fractional else 4)
    for name in ("landmask", "xland", "ivgtyp", "isltyp", "mavail", "xice"):
        np.testing.assert_array_equal(got[name], wanted[name], err_msg=name)
    for field in names(landuse):
        if field.name in ("season", "with_sea_ice"):
            continue
        np.testing.assert_array_equal(getattr(landuse, field.name), getattr(wanted_use, field.name),
                                      err_msg=field.name)
    assert (got["xland"][ice] == 1).all() and (got["ivgtyp"][ice] == 15).all()
    assert (got["isltyp"][ice] == 16).all() and (got["landmask"][ice] == 1).all()
    assert (got["tmn"][ice] == np.float32(271.4)).all() and (got["vegfra"][ice] == 0).all()
    if scheme == 3 or not fractional:
        np.testing.assert_array_equal(got["tsk"][ice], wanted["tsk"][ice])
        np.testing.assert_allclose(got["tslb"][:, ice], wanted["tslb"][:, ice], atol=4e-5, rtol=0)
    else:
        # A grid-mean skin over part ice, part water; real.exe's Noah arm keeps
        # the input skin as that mean.
        part = np.float32(FRACTION)[ice]
        np.testing.assert_allclose(
            got["tsk"][ice], part * SKIN[ice] + (1 - part) * WATER[ice], atol=4e-5)
    np.testing.assert_array_equal(got["smois"][:, ice], wanted["smois"][:, ice])
    np.testing.assert_array_equal(got["sh2o"][:, ice], 0.0)
    # Everything that is not a lake the analysis reaches is the input's, bit for bit.
    soil, use = prepare(scheme, fractional, np.zeros(SHAPE))
    before = placed(soil, use)
    rest = ~LAKE | ~np.isfinite(FRACTION)
    for name in before:
        np.testing.assert_array_equal(got[name][..., rest], before[name][..., rest], err_msg=name)


def test_open_water_keeps_the_analysis_water_temperature_and_shows_no_ice():
    got, _, receipt = run_as_bound(3, 0)
    open_water = LAKE & (FRACTION < 0.5)
    np.testing.assert_array_equal(got["tsk"][open_water], np.float32(WATER)[open_water])
    np.testing.assert_array_equal(got["sst"][LAKE & np.isfinite(WATER)],
                                  np.float32(WATER)[LAKE & np.isfinite(WATER)])
    assert (got["xice"][open_water] == 0).all() and (got["xicem"][open_water] == 0).all()
    assert (got["xland"][open_water] == 2).all()
    assert receipt["ice_below_threshold_cells"] == 2


@pytest.mark.parametrize("fractional", [0, 1])
def test_seaice_and_xland_agree_on_every_lake_cell(fractional):
    got, _, _ = run_as_bound(3, fractional)
    np.testing.assert_array_equal((got["xice"] > 0)[LAKE], (got["xland"] < 1.5)[LAKE])
    ice = LAKE & (np.nan_to_num(FRACTION) >= (0.02 if fractional else 0.5))
    np.testing.assert_array_equal(
        got["xice"][ice], np.float32(FRACTION)[ice] if fractional else np.float32(1))


@pytest.mark.parametrize("scheme", sorted(LAYERS))
def test_a_lake_the_analysis_opens_runs_as_water_where_the_input_had_ice(scheme):
    fractional = int(scheme == 8)
    got, landuse, receipt = run_as_bound(scheme, fractional, xice=np.where(LAKE, 1.0, 0.0))
    opened = LAKE & (FRACTION < (0.02 if fractional else 0.5))
    soil, use = prepare(scheme, fractional, np.zeros(SHAPE))
    water = placed(soil, use)
    assert receipt["input_ice_opened_cells"] == opened.sum() > 0
    for name in ("landmask", "xland", "ivgtyp", "isltyp", "mavail", "xice"):
        np.testing.assert_array_equal(got[name][opened], water[name][opened], err_msg=name)
    for name in ("z0", "albedo", "emiss"):
        np.testing.assert_array_equal(getattr(landuse, name)[opened], getattr(use, name)[opened])
    for name in ("tsk", "tmn"):
        np.testing.assert_array_equal(got[name][opened], np.float32(WATER)[opened], err_msg=name)
    for name in ("tslb", "smois", "sh2o"):
        np.testing.assert_allclose(got[name][:, opened], water[name][:, opened], atol=1e-5, err_msg=name)
    # The lake the analysis does not reach keeps the input's ice.
    unseen = LAKE & ~np.isfinite(FRACTION)
    assert (got["xland"][unseen] == 1).all() and (got["xice"][unseen] == 1).all()


def test_snow_goes_with_the_ice_the_analysis_opens():
    soil, use = prepare(3, 0, np.where(LAKE, 1.0, 0.0), snow=20.0)
    fields = placed(soil, use)
    assert (fields["snow"][LAKE] == 20).all() and (use.snowc[LAKE] == 1).all()
    ice, _ = bind(fields, config())
    landuse, *_ = ice.reclassify(fields, use, landuse_dataset=ATTRS["mminlu"])
    opened = LAKE & (FRACTION < 0.5)
    for value in (fields["snow"], fields["snowh"], landuse.snowc):
        assert (value[opened] == 0).all()
    assert (fields["snow"][~opened] == 20).all() and (landuse.snowc[~opened] == 1).all()


def test_input_ice_the_analysis_confirms_is_left_as_prepared():
    soil, use = prepare(3, 0, np.where(LAKE, 1.0, 0.0))
    before = placed(soil, use)
    got, _, _ = run_as_bound(3, 0, xice=np.where(LAKE, 1.0, 0.0))
    kept = LAKE & (np.nan_to_num(FRACTION) >= 0.5)
    for name in before:
        if name != "sst":
            np.testing.assert_array_equal(got[name][..., kept], before[name][..., kept], err_msg=name)


def test_no_lake_ice_changes_nothing_but_the_water_temperature():
    cfg = config()
    soil, use = prepare(3, 0, np.zeros(SHAPE))
    fields, before = placed(soil, use), placed(soil, use)
    ice, _ = bind(fields, cfg, fraction=np.where(LAKE, 0.0, NAN))
    assert ice is None
    for name in before:
        if name not in ("tsk", "sst"):
            np.testing.assert_array_equal(fields[name], before[name], err_msg=name)


def test_a_temperature_only_analysis_leaves_ice_the_input_runs():
    cfg = config()
    soil, use = prepare(3, 0, np.where(LAKE, 1.0, 0.0))
    fields, before = placed(soil, use), placed(soil, use)
    ice, _ = bind(fields, cfg, fraction=None)
    assert ice is None
    np.testing.assert_array_equal(fields["tsk"], before["tsk"])
    np.testing.assert_array_equal(fields["xice"], before["xice"])
    assert fields["sst"][0, 0] == np.float32(276.0)


def test_a_running_land_state_keeps_the_ice_surface_it_had_reached():
    """A moved nest and a downscaled child bind again over ice that has been cooling."""
    cfg = config(sf_surface_physics=2)
    soil, use = prepare(2, 0, np.where(np.nan_to_num(FRACTION) >= 0.5, 1.0, 0.0))
    fields = placed(soil, use)
    ice_cells = LAKE & (np.nan_to_num(FRACTION) >= 0.5)
    fields["tsk"][ice_cells] = 244.0
    fields["tslb"][:, ice_cells] = 250.0
    fields["tmn"][...] = 280.0
    ice, _ = bind(fields, cfg, input_skin=None, carried=True)
    ice.reclassify(fields, use, landuse_dataset=ATTRS["mminlu"])
    ice.start_columns(fields, cfg)
    assert (fields["tsk"][ice_cells] == 244.0).all() and (fields["tslb"][:, ice_cells] == 250.0).all()
    assert (fields["tmn"][ice_cells] == np.float32(271.4)).all()


@pytest.mark.parametrize("fractional, held, shown", [(0, 0.3, 0.0), (0, 0.67, 1.0), (1, 0.3, 0.3), (1, 0.01, 0.0)])
def test_a_lake_the_analysis_does_not_reach_shows_the_ice_it_runs(fractional, held, shown):
    """A 1 km child of 2014-02-15 over Lake Erie kept interpolated parent ice of 0.1 to 0.5 on 61 lake cells that
    ran as open water, in the 153 cells GLSEA did not cover."""
    soil, landuse = prepare(3, fractional, row(0, 0, 0, 0, held, 0, 0))
    fields = placed(soil, landuse)
    beyond = LAKE & np.isnan(FRACTION)
    for name in ("xice", "xicem"):  # as interpolated from a parent, which no preparation settles
        fields[name][beyond] = held
    before = fields["tsk"].copy()
    bind(fields, config(fractional_seaice=fractional), carried=True)
    for name in ("xice", "xicem"):
        np.testing.assert_array_equal(fields[name][beyond], np.float32(shown))
    assert ((fields["xland"] < 1.5) == (fields["xice"] > 0))[beyond].all()
    np.testing.assert_array_equal(fields["tsk"][beyond], before[beyond])


def test_the_analysis_ice_temperature_is_the_ice_skin():
    """ERA5-Land's LICT: never warmer than melting, and blended with the water under a fraction."""
    skin = np.where(LAKE, 255.0, NAN)
    cold, _, _ = run_as_bound(2, 0, ice_temperature=skin)
    frozen = LAKE & (np.nan_to_num(FRACTION) >= 0.5)
    np.testing.assert_array_equal(cold["tsk"][frozen], np.float32(255.0))
    warm, _, _ = run_as_bound(2, 0, input_skin=np.full(SHAPE, 279.0))
    np.testing.assert_array_equal(warm["tsk"][frozen], np.float32(273.15))


def test_with_the_lake_model_on_the_ice_is_handed_over_once():
    """The fraction and the skin seed the lake columns; only a lake the analysis opened changes category."""
    cfg = config(sf_lake_physics=1)
    soil, use = prepare(3, 0, np.where(LAKE, 1.0, 0.0))
    fields = placed(soil, use)
    ice, receipt = bind(fields, cfg)
    frozen = LAKE & (np.nan_to_num(FRACTION) > 0.5)
    np.testing.assert_array_equal(fields["xice"][frozen], np.float32(FRACTION)[frozen])
    assert not ice.ice.any() and not ice.frozen_columns.any()
    opened = LAKE & (FRACTION < 0.5)
    np.testing.assert_array_equal(ice.opened_columns, opened)
    np.testing.assert_array_equal(fields["tsk"][opened], np.float32(WATER)[opened])
    ice.reclassify(fields, use, landuse_dataset=ATTRS["mminlu"])
    assert (fields["xland"][opened] == 2).all() and (fields["isltyp"][opened] == 14).all()
    assert "ice_run_cells" not in receipt


def test_a_cold_skin_with_no_ice_share_is_the_lake_columns_water(monkeypatch):
    """NOAA's threshold gives such a lake the ice class; lakeini reads the share alone and left it there."""
    from woof.core import lake
    soil, use = prepare(3, 1, np.zeros(SHAPE), seaice_threshold=271.4)
    fields = placed(soil, use)
    cold = LAKE & (SKIN < 271.4)
    np.testing.assert_array_equal(LAKE & (fields["xland"] < 1.5), cold)
    assert cold.any() and (fields["xice"][cold] == 0).all()
    cells = np.flatnonzero(LAKE)
    share = fields["xice"].reshape(-1)[cells]
    monkeypatch.setattr(lake, "WRF_EXACT", False)
    np.testing.assert_array_equal(lake.runs_as_ice(fields, cells, share, 0.02), cold.reshape(-1)[cells])
    monkeypatch.setattr(lake, "WRF_EXACT", True)
    assert not lake.runs_as_ice(fields, cells, share, 0.02).any()


def test_category_fractions_follow_the_cell():
    cfg = config()
    soil, use = prepare(3, 0, np.where(LAKE, 1.0, 0.0) * (FRACTION == 0.0))
    fields = placed(soil, use)
    ice, _ = bind(fields, cfg)
    land = np.full((21, *SHAPE), 1 / 21, np.float32)
    top = np.full((16, *SHAPE), 1 / 16, np.float32)
    _, landusef, soilctop = ice.reclassify(
        fields, use, landuse_dataset=ATTRS["mminlu"], landusef=land, soilctop=top)
    assert (landusef[14][:, 2:4] == 1).all() and (landusef[:, :, 2:4].sum(0) == 1).all()
    assert (landusef[16][:, 0] == 1).all() and (soilctop[13][:, 0] == 1).all()
    assert (soilctop[15][:, 2:4] == 1).all()
    untouched = [1, 4, 5, 6]
    np.testing.assert_array_equal(landusef[:, :, untouched], land[:, :, untouched])


def test_the_run_line_counts_the_lake_cells_that_run_as_ice():
    from woof.ingest.lake_state import describe
    receipt = dict(status="bound", source="glsea", requested="auto", target_cells=10,
                   temperature_bound_cells=8, ice_run_cells=5,
                   records=[dict(field="ice_fraction", valid_time="2014-02-14T12:00:00+00:00", age_hours=12.)])
    assert "in 8 of 10 lake cells, 5 of them run as ice" in describe(receipt)


# ---- the doors ---------------------------------------------------------------

def test_downscale_takes_the_lake_state_choice(tmp_path):
    from woof.config import RunConfig
    import argparse
    from woof.downscale import _lake_state_settings, register_cli
    from woof.offline_child import OfflineChildContractError, child_lake_config
    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers())
    args = parser.parse_args(["downscale", "x", "--out", "y", "--lake-state", "forcing"])
    assert _lake_state_settings(args) == dict(lake_state_source="forcing", lake_state_path=None)
    parent = RunConfig(nx=8, ny=8, nz=10, dx=1e3, dy=1e3, ztop=1e4, dt=1., run_seconds=1.,
                       lake_state_source="era5-land", lake_state_path="/parent.nc")
    child = child_lake_config(parent, lake_state="forcing")
    assert (child.lake_state_source, child.lake_state_path) == ("forcing", "")
    assert child_lake_config(parent) is parent
    with pytest.raises(OfflineChildContractError, match="--lake-state-path names the file"):
        child_lake_config(parent, lake_state_path="/x.nc")
    with pytest.raises(OfflineChildContractError, match="has no download address"):
        child_lake_config(parent, lake_state="era5-land")
    table = tmp_path / "lakes.nc"
    table.write_bytes(b"")
    child = child_lake_config(parent, lake_state="era5-land", lake_state_path=table)
    assert child.lake_state_path == str(table.resolve())


def test_the_downscale_review_says_where_the_lakes_start_from(monkeypatch):
    from woof.config import RunConfig
    from woof.downscale import _lake_state_line
    import woof.offline_child_geography as geography
    def line(source="auto", *, latitude=45.0, restart=None):
        grid = SimpleNamespace(latlon_mass=lambda: (np.full((4, 4), latitude), np.full((4, 4), -85.0)))
        monkeypatch.setattr(geography, "child_projected_grid", lambda frame, placement: (grid, {}))
        cfg = RunConfig(nx=8, ny=8, nz=10, dx=1e3, dy=1e3, ztop=1e4, dt=1., run_seconds=1.,
                        lake_state_source=source)
        return _lake_state_line(cfg, "frame", None, start_time=START, restart=restart)
    assert "no lake analysis is requested" in line("forcing")
    assert "its checkpoint; no lake analysis is fetched" in line(restart="latest")
    assert "asks glsea" in line() and "no automatic lake analysis reaches this domain" in line(latitude=30.0)

    def unconfirmed(frame, placement):
        raise geography.ChildGeographyError("the projection disagrees with its own XLAT/XLONG")
    monkeypatch.setattr(geography, "child_projected_grid", unconfirmed)
    cfg = RunConfig(nx=8, ny=8, nz=10, dx=1e3, dy=1e3, ztop=1e4, dt=1., run_seconds=1., lake_state_source="auto")
    assert "glsea" in _lake_state_line(cfg, "frame", None, start_time=START, restart=None)  # a line, never a refusal


def test_a_warm_child_keeps_its_own_start_where_a_lake_froze_since():
    from woof.offline_child_warm import _lakes_of_another_ice
    plan = SimpleNamespace(window=lambda shape: ((slice(0, 2), slice(0, 2)), (slice(0, 7), slice(0, 7))))
    soil, use = prepare(3, 0, np.where(np.nan_to_num(FRACTION) >= 0.5, 1.0, 0.0))
    fields = placed(soil, use)
    same = {"fields/xice": fields["xice"].copy()}
    assert _lakes_of_another_ice(fields, same, plan, config()) is None
    earlier = {"fields/xice": np.zeros(SHAPE, np.float32)}
    differ = _lakes_of_another_ice(fields, earlier, plan, config())
    np.testing.assert_array_equal(differ, LAKE & (np.nan_to_num(FRACTION) >= 0.5))


# ---- the whole driver, on the card -------------------------------------------

SUITES = {1: dict(sf_sfclay_physics=1, bl_pbl_physics=1, num_soil_layers=5),
          2: dict(sf_sfclay_physics=1, bl_pbl_physics=1),
          3: dict(sf_sfclay_physics=5, bl_pbl_physics=5, num_soil_layers=9),
          4: dict(sf_sfclay_physics=1, bl_pbl_physics=1),
          7: dict(sf_sfclay_physics=7, bl_pbl_physics=7, num_soil_layers=2),
          8: dict(sf_sfclay_physics=1, bl_pbl_physics=1, num_soil_layers=3,
                  ra_lw_physics=1, ra_sw_physics=1)}


def fractions():
    land = np.zeros((21, *SHAPE), np.float32)
    top = np.zeros((16, *SHAPE), np.float32)
    for j, i in np.ndindex(SHAPE):
        land[int(17 if LAKE[j, i] else LU[j, i]) - 1, j, i] = 1
        top[int(SOIL[j, i]) - 1, j, i] = 1
    return dict(landusef=land, soilctop=top)


def build(scheme, fractional, xice, *, monkeypatch, tmp_path, analysis=None, dataset=None, landuse=None,
          state=None, **more):
    """A driver whose input held ``xice`` and whose lake analysis gives ``analysis``."""
    import woof.ingest.lake_state as lake_state
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import initialize_physics
    from woof.config import RunConfig
    values = dict(nx=SHAPE[1], ny=SHAPE[0], nz=16, dx=3000., dy=3000., ztop=8000., dt=10.,
                  run_seconds=0., time_step_sound=4, moist=True, sf_surface_physics=scheme,
                  fractional_seaice=fractional)
    values.update(SUITES[scheme])
    values.update(more.pop("settings", {}))
    cfg = RunConfig(lake_state_source="forcing" if analysis is None else "glsea", **values)
    if state is None:
        coord = make_vertical_coord(cfg.nz)
        base = make_base_state(coord, lambda z: 268.0 + 0.004 * np.asarray(z), p_surf=cfg.p_surf, ztop=cfg.ztop)
        state = init_moist_balanced(cfg, coord, base, lambda z: 0.001 * np.exp(-np.asarray(z) / 2400.0))
        state.u[...] = 6.0
        state.v[...] = 0.5
    monkeypatch.setenv("WOOF_LAKE_RECEIPT_DIR", str(tmp_path))

    def load(source, when, lat, lon, **kw):
        cells = {name: np.asarray(value)[LAKE] for name, value in analysis.items()}
        return cells, dict(schema="gpuwm.lake-init.v1", status="bound", source="glsea", requested=source)
    monkeypatch.setattr(lake_state, "load_state", load)
    soil, use = prepare(scheme, fractional, xice, seaice_threshold=cfg.seaice_threshold)
    if scheme in (3, 7):
        more = {**fractions(), **more}
    if scheme == 7:
        more.setdefault("soilcbot", more["soilctop"])
    mean = np.full(SHAPE, 45.0)
    if "lake_input_skin" in inspect.signature(initialize_physics).parameters:
        more["lake_input_skin"] = SKIN
    driver = initialize_physics(
        state, cfg, landuse=use, tsk=soil.tsk, soil_temperature=soil.soil_temperature,
        soil_moisture=soil.soil_moisture, liquid_moisture=soil.liquid_moisture, ivgtyp=LU, isltyp=SOIL,
        vegfra=np.where(LAND == 1, 50.0, 0.0), tmn=soil.deep_soil_temperature, xice=soil.xice, sst=SST,
        swdown=150.0, glw=240.0, radiation_start_time=START,
        radiation_latitude=mean, radiation_longitude=np.full(SHAPE, -85.0), noahmp_start_time=START,
        noahmp_latitude=mean, noahmp_longitude=np.full(SHAPE, -85.0),
        **({"radiation": lambda **kw: None} if scheme == 8 else {}),
        **({"landuse_dataset": dataset} if dataset else {}), **more)
    return state, cfg, driver


ANALYSIS = dict(water_temperature=WATER, ice_fraction=FRACTION)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("scheme, fractional", [c for c in CASES if c[0] != 8])
def test_every_driver_field_matches_a_start_whose_input_held_the_ice(monkeypatch, tmp_path, scheme, fractional):
    import cupy as cp
    threshold = 0.02 if fractional else 0.5
    ice = np.where(np.nan_to_num(FRACTION) >= threshold, np.nan_to_num(FRACTION), 0.0)
    _, _, wanted = build(scheme, fractional, ice, monkeypatch=monkeypatch, tmp_path=tmp_path)
    _, _, got = build(scheme, fractional, np.zeros(SHAPE), monkeypatch=monkeypatch, tmp_path=tmp_path,
                      analysis=ANALYSIS)
    assert set(got.fields) == set(wanted.fields)
    blended = fractional and scheme != 3
    for name in sorted(wanted.fields):
        a, b = cp.asnumpy(got.fields[name]), cp.asnumpy(wanted.fields[name])
        if name == "landusef" or name.startswith("soilc") or a.shape[-2:] != SHAPE:
            continue
        if name == "vegfra" or blended and name in ("tsk", "tslb", "tsk_save", "tsk_sea", "qsfc", "tv", "tg",
                                                    "tah", "tsurf", "stc", "tsno", "soilt", "soilt1", "tvxy",
                                                    "tgxy", "tahxy", "sh2o",
                                                    # Noah-MP starts these two from TVXY and TGXY.
                                                    "t2mvxy", "t2mbxy"):
            continue
        close = np.allclose(a, b, atol=4e-5, rtol=1e-6, equal_nan=True)
        assert close, (name, a[..., 0, :], b[..., 0, :])
    for name in ("landusef", "soilctop"):
        if name in got.fields:
            fraction = cp.asnumpy(got.fields[name])[:, :, 2:4]
            assert (fraction[14 if name == "landusef" else 15] == 1).all() and (fraction.sum(0) == 1).all()
    assert got.surface_classification["xland_land_columns"] == wanted.surface_classification["xland_land_columns"]


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("scheme, fractional", [c for c in CASES if c[0] != 8])
def test_seaice_and_xland_agree_in_the_driver(monkeypatch, tmp_path, scheme, fractional):
    """The report's own count: lake cells that show ice and run as water.  It was every frozen lake cell."""
    import cupy as cp
    _, _, driver = build(scheme, fractional, np.zeros(SHAPE), monkeypatch=monkeypatch, tmp_path=tmp_path,
                         analysis=ANALYSIS)
    xice, xland = (cp.asnumpy(driver.fields[name])[LAKE] for name in ("xice", "xland"))
    assert ((xice > 0) != (xland < 1.5)).sum() == 0
    assert (xice > 0).sum() == (6 if fractional else 4)


@pytest.mark.gpu
@requires_gpu
def test_the_lake_model_holds_the_ice_and_the_land_model_none(monkeypatch, tmp_path):
    import cupy as cp
    _, _, driver = build(3, 0, np.where(LAKE, 1.0, 0.0), monkeypatch=monkeypatch, tmp_path=tmp_path,
                         analysis=ANALYSIS, settings=dict(sf_lake_physics=1, use_lakedepth=0),
                         lakemask=LAKE.astype(np.float32))
    xland, xice = (cp.asnumpy(driver.fields[name]) for name in ("xland", "xice"))
    assert (xland[LAKE] == 2).all() and (xice[LAKE] == 0).all()
    assert (cp.asnumpy(driver.fields["ivgtyp"])[LAKE] == 17).all()
    # lakeini freezes the lakes the analysis freezes and no other; a fraction
    # alone has no thickness, so the column's own ice is lakeini's.
    top = cp.asnumpy(driver.lake.columns)[15].reshape(2, -1)
    np.testing.assert_array_equal(top > 0, [[False, False, True, True, True]] * 2)


@pytest.mark.gpu
@requires_gpu
def test_a_lake_under_a_cold_skin_runs_as_water(monkeypatch, tmp_path):
    """The plain 3 km suite's start: skin under 271.4 K, no ice share, lake model on."""
    import cupy as cp
    from woof.wrf_exact import ENABLED
    _, _, driver = build(3, 1, np.zeros(SHAPE), monkeypatch=monkeypatch, tmp_path=tmp_path,
                         settings=dict(sf_lake_physics=1, use_lakedepth=0, seaice_threshold=271.4),
                         lakemask=LAKE.astype(np.float32))
    cold = LAKE & (SKIN < 271.4)
    for name, water in (("xland", 2), ("ivgtyp", 17)):
        assert (cp.asnumpy(driver.fields[name])[cold] == water).all() != ENABLED, name


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("scheme, fractional", [(1, 0), (2, 0), (3, 0), (3, 1), (4, 0), (4, 1)])
def test_a_resumed_run_restores_the_lake_ice(monkeypatch, tmp_path, scheme, fractional):
    import cupy as cp
    from woof.core.dycore import step
    from woof.ingest.lake_state import lakes_restored_from, mark_restored
    from woof.io.restart import restore_restart, write_restart
    first, cfg, driver = build(scheme, fractional, np.zeros(SHAPE), monkeypatch=monkeypatch,
                               tmp_path=tmp_path, analysis=ANALYSIS)
    if "gsw" in driver.fields:
        driver.set_forcing(gsw=120.0)
    path = write_restart(tmp_path / "lake.npz", first, cfg)
    with lakes_restored_from("the checkpoint"):
        second, again_cfg, again = build(scheme, fractional, np.zeros(SHAPE), monkeypatch=monkeypatch,
                                         tmp_path=tmp_path, analysis=ANALYSIS)
    assert again.lake_initialization_receipt["status"] == "restore_pending"
    assert float(again.fields["xland"][0, 2]) == 2.0
    restore_restart(path, second, again_cfg)
    mark_restored([again], checkpoint=path)
    for name in driver.fields:
        np.testing.assert_array_equal(cp.asnumpy(driver.fields[name]), cp.asnumpy(again.fields[name]),
                                      err_msg=name)
    for state in (first, second):
        for _ in range(2):
            step(state, cfg)
    for name in ("tsk", "hfx", "lh", "tslb", "xice", "xland"):
        np.testing.assert_array_equal(cp.asnumpy(driver.fields[name]), cp.asnumpy(again.fields[name]),
                                      err_msg=name)
    assert np.isfinite(cp.asnumpy(driver.fields["hfx"])).all()


@pytest.mark.gpu
@requires_gpu
def test_the_warm_child_rule_holds_on_device_fields():
    import cupy as cp
    from woof.offline_child_warm import _lakes_of_another_ice
    plan = SimpleNamespace(window=lambda shape: ((slice(0, 2), slice(0, 2)), (slice(0, 7), slice(0, 7))))
    soil, use = prepare(3, 0, np.where(np.nan_to_num(FRACTION) >= 0.5, 1.0, 0.0))
    fields = {name: cp.asarray(value) for name, value in placed(soil, use).items()}
    differ = _lakes_of_another_ice(fields, {"fields/xice": np.zeros(SHAPE, np.float32)}, plan, config())
    np.testing.assert_array_equal(cp.asnumpy(differ), LAKE & (np.nan_to_num(FRACTION) >= 0.5))
    column = fields["tslb"]
    kept = column[..., differ].copy()
    column[...] = 0
    column[..., differ] = kept
    assert (cp.asnumpy(column)[:, 0, 2] > 200).all() and (cp.asnumpy(column)[:, 0, 0] == 0).all()


@pytest.mark.gpu
@requires_gpu
def test_ssib_runs_the_land_use_its_fields_hold(monkeypatch, tmp_path):
    """SSiB read XLAND and IVGTYP from a copy made at the build, which a restored lake never reached."""
    import cupy as cp
    _, cfg, driver = build(8, 1, np.zeros(SHAPE), monkeypatch=monkeypatch, tmp_path=tmp_path,
                           analysis=ANALYSIS, dataset="SSIB")
    owner = driver.column_surface_params
    driver.fields["xland"][...] = 2.0
    driver.fields["ivgtyp"][...] = 16
    seen = {}
    monkeypatch.setattr(owner.module, "step_fields",
                        lambda owner, *a, **k: seen.update(static=cp.asnumpy(owner.static[:2])))
    owner.records = SimpleNamespace(pack=lambda *a, **k: None)
    driver._run_column_land_surface({}, cfg, 1)
    assert (seen["static"][0] == 2).all() and (seen["static"][1] == 16).all()


@pytest.mark.gpu
@requires_gpu
def test_a_frozen_lake_in_a_wrf_input_is_the_lake_models_alone():
    """The input door restores the file's XLAND and SEAICE after lakeini handed the lake back to water."""
    import cupy as cp
    from woof.core.lake import hand_frozen_lakes_to_water
    fields = dict(xland=cp.asarray([[1., 1., 2.]], cp.float32), xice=cp.asarray([[1., 1., 0.]], cp.float32),
                  ivgtyp=cp.asarray([[15, 15, 17]], cp.int32))
    lakes = cp.asarray([0, 2], cp.int32)
    hand_frozen_lakes_to_water(fields, lakes, fields["xice"].reshape(-1)[lakes] > 0.5, 17)
    assert cp.asnumpy(fields["xland"]).tolist() == [[2., 1., 2.]]
    assert cp.asnumpy(fields["xice"]).tolist() == [[0., 1., 0.]]
    assert cp.asnumpy(fields["ivgtyp"]).tolist() == [[17, 15, 17]]
