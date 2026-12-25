"""Pleim-Xiu land starts from a forcing source, a met_em file or a parent.

``sf_surface_physics = 7`` ran only from a WRF input file: woof had no soil
start for its two layers, and every other door refused it.  real.exe builds
them in ``init_soil_7_real`` (share/module_soil_pre.F): the skin over the
source's soil temperature nearest 30 cm, and the source's moisture read at
0.5 and 50.5 cm.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.ingest.ruc_soil import preprocess_land_surface_soil
from woof.ingest.soil_contract import (MAPPED_SOIL_MOISTURE,
                                        MAPPED_SOIL_TEMPERATURE)
from test_ruc_soil_wiring import _SOURCES, _era5_fields, _soil_type
from test_soil_node_contract import _node_contract

LAND, WATER, ICE = (1, 1), (1, 3), (0, 3)


def start(fields, **settings):
    shape = fields["LANDSEA"].shape
    kw = dict(sf_surface_physics=7, num_soil_layers=2, soil_type=_soil_type(shape),
              water_temperature_policy="wrf_compat")
    return preprocess_land_surface_soil(fields, **{**kw, **settings})


#: The source levels WRF reads (integer centimetres) and the profile there.
#: nearest 30 cm: ERA5's 28-100 cm layer sits at 64, its 7-28 cm one at 17.
@pytest.mark.parametrize("source,levels,temperature,moisture", [
    ("era5", (3, 17, 64, 194), (289.0, 287.5, 285.0, 282.0), (0.12, 0.18, 0.24, 0.30)),
    ("gfs", (5, 25, 70, 150), (289.0, 287.0, 285.0, 283.0), (0.13, 0.19, 0.25, 0.31)),
    ("hrrr", (0, 1, 4, 10, 30, 60, 100, 160, 300),
     tuple(290.0 - 2.0 * k for k in range(9)), tuple(0.10 + 0.02 * k for k in range(9)))])
def test_two_layers_as_real_exe_builds_them(source, levels, temperature, moisture):
    state = start(_SOURCES[source]())
    assert state.soil_temperature.shape == state.soil_moisture.shape == (2, 3, 4)
    nearest = temperature[int(np.argmin(np.abs(np.array(levels) - 30)))]
    assert state.deep_soil_temperature[LAND] == np.float32(nearest)
    # TSLB(1) = TSK, TSLB(2) = TMN: init_soil_7_real's last word on land.
    assert tuple(state.soil_temperature[(slice(None), *LAND)]) == (288.0, np.float32(nearest))
    depths = np.concatenate(([0.0], levels, [300.0])) if levels[0] else np.array(levels, float)
    water = (np.concatenate(([moisture[0]], moisture, [moisture[-1]])) if levels[0]
             else np.array(moisture))
    np.testing.assert_allclose(state.soil_moisture[(slice(None), *LAND)],
                               np.interp([0.5, 50.5], depths, water), rtol=2e-6)
    assert (state.liquid_moisture[(slice(None), *LAND)]
            == state.soil_moisture[(slice(None), *LAND)]).all()  # above freezing
    assert tuple(state.soil_temperature[(slice(None), *WATER)]) == (286.0, 286.0)
    assert tuple(state.soil_moisture[(slice(None), *WATER)]) == (1.0, 1.0)


def test_a_met_em_or_mapped_source_starts_the_same_column():
    shape = (3, 4)
    fields = {k: v for k, v in _SOURCES["hrrr"]().items() if k not in ("SOILT", "SOILW")}
    native = _SOURCES["hrrr"]()
    fields[MAPPED_SOIL_TEMPERATURE] = native["SOILT"]
    fields[MAPPED_SOIL_MOISTURE] = native["SOILW"]
    mapped, direct = start(fields, soil_layer_contract=_node_contract()), start(native)
    for name in ("soil_temperature", "soil_moisture", "deep_soil_temperature"):
        np.testing.assert_allclose(getattr(mapped, name), getattr(direct, name), rtol=1e-6)
    assert mapped.soil_temperature.shape == (2, *shape)


def test_frozen_ground_keeps_part_of_its_water_as_ice():
    fields = _era5_fields()
    for name in ("SKINTEMP", "SST", "ST000007", "ST007028", "ST028100", "ST100289", "TMN"):
        fields[name] = fields[name] - 25.0
    state = start(fields)
    column = (slice(None), *LAND)
    assert (state.soil_temperature[column] < 273.15).all()
    assert (state.liquid_moisture[column] < state.soil_moisture[column]).all()


def test_the_lower_layer_takes_the_terrain_lapse_the_skin_takes(monkeypatch):
    """real.exe shifts TMN by the terrain only for the slab (adjust_soil_temp_new)."""
    import woof.wrf_exact as exact
    ridge = np.zeros((3, 4))
    ridge[LAND] = 1000.0
    how = dict(landmask=_era5_fields()["LANDSEA"], terrain=ridge,
               source_orography=np.zeros((3, 4)))
    monkeypatch.setattr(exact, "ENABLED", False)
    state = start(_era5_fields(), **how)
    np.testing.assert_allclose(state.soil_temperature[(slice(None), *LAND)],
                               [288.0 - 6.5, 287.5 - 6.5], atol=1e-4)
    monkeypatch.setattr(exact, "ENABLED", True)
    wrf = start(_era5_fields(), **how)
    np.testing.assert_allclose(wrf.soil_temperature[(slice(None), *LAND)],
                               [288.0 - 6.5, 287.5], atol=1e-4)


def test_sea_ice_starts_on_the_ice_bottom(monkeypatch):
    import woof.wrf_exact as exact
    monkeypatch.setattr(exact, "ENABLED", False)
    state = start(_era5_fields())
    assert tuple(state.soil_temperature[(slice(None), *ICE)]) == (288.0, np.float32(271.4))
    assert tuple(state.liquid_moisture[(slice(None), *ICE)]) == (0.0, 0.0)
    monkeypatch.setattr(exact, "ENABLED", True)
    assert tuple(start(_era5_fields()).soil_temperature[(slice(None), *ICE)]) == (286.0, 286.0)


def test_another_layer_count_is_named():
    with pytest.raises(ValueError, match="two soil layers"):
        start(_era5_fields(), num_soil_layers=4)


def _static(**extra):
    use = np.zeros((21, 2, 2), np.float32)
    use[4, :, 0], use[16, :, 1], use[20, :, 1] = 1.0, 0.25, 0.75
    soil = np.zeros((16, 2, 2), np.float32)
    soil[5] = 1.0
    return {"LANDUSEF": use, "SOILCTOP": soil, "SOILCBOT": soil,
            "LANDMASK": np.array([[1, 0], [1, 0]], np.float32), **extra}


ATTRS = {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17, "ISLAKE": 21, "ISICE": 15}


def test_every_start_hands_over_the_category_fractions():
    """The scheme weights its tables by them; no start but the WRF input's passed any."""
    from woof.ingest.ruc_mosaic import ruc_mosaic_physics_inputs
    cfg = SimpleNamespace(sf_surface_physics=7)
    given = ruc_mosaic_physics_inputs(cfg, _static(IMPERV=np.ones((2, 2))),
                                      landuse_attrs=ATTRS, xice=np.ones((2, 2)))
    assert given["landusef"][16, 0, 1] == 1.0 and given["landusef"][20, 0, 1] == 0.0
    assert given["landusef"][4, 0, 0] == 1.0
    assert given["soilcbot"].shape == (16, 2, 2) and "imperv" in given and "canfra" not in given
    bare = _static()
    del bare["SOILCBOT"]
    with pytest.raises(ValueError, match="SOILCBOT.*category fractions"):
        ruc_mosaic_physics_inputs(cfg, bare, landuse_attrs=ATTRS)


def test_the_source_menu_and_the_direct_export_take_it():
    from woof.physics_menu import source_soil_blocker
    from woof.wrf_direct import _direct_export_soil_geometry
    assert source_soil_blocker({"sf_surface_physics": 7}, "hrrr") is None
    depths, thickness = _direct_export_soil_geometry(7, 2)
    assert tuple(depths) == (0.005, 0.505) and tuple(thickness) == (0.01, 0.99)


def test_snow_albedo_from_the_table_without_a_noah_run():
    """rdmaxalb = .false. read a table only a Noah run held, and stopped."""
    from woof.core.landuse import surface_snow_albedo
    static = {"SNOALB": np.full((1, 2), 70.0), "LU_INDEX": np.array([[5, 10]])}
    cfg = SimpleNamespace(sf_surface_physics=7, rdmaxalb=False)
    value = surface_snow_albedo(cfg, static, None, mminlu=ATTRS["MMINLU"])
    assert value.shape == (1, 2) and (0.0 < value).all() and (value < 1.0).all()
    assert value[0, 0] != value[0, 1]
