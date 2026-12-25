"""Pleim-Xiu's deep soil temperature is the met_em file's mean surface temperature.

real.exe makes TMN the time-averaged surface temperature metgrid writes
(``TAVGSFC``, WPS avg_tsfc, ``FLAG_TAVGSFC = 1``) for the Pleim-Xiu land
model (share/module_soil_pre.F, process_soil_real, fix_bottom_level_for_temp,
PXLSMSCHEME arm), and the soil temperature nearest 30 cm only without it.
WOOF-ArWen read TAVGSFC only from a met_em file without SOILHGT, for the surface
pressure, so a Pleim-Xiu run from met_em started its lower layer on the
30 cm level whatever the file carried.
"""
from __future__ import annotations

import numpy as np
import pytest

from test_px_soil_start import LAND, WATER, start
from test_ruc_soil_wiring import _era5_fields


def test_the_mean_surface_temperature_is_the_lower_layer(monkeypatch):
    import woof.wrf_exact as exact
    for strict in (False, True):
        monkeypatch.setattr(exact, "ENABLED", strict)
        fields = _era5_fields()
        fields["TAVGSFC"] = np.full((3, 4), 283.25)
        state = start(fields)
        assert state.deep_soil_temperature[LAND] == np.float32(283.25)
        assert tuple(state.soil_temperature[(slice(None), *LAND)]) == (288.0, np.float32(283.25))
        # Water keeps the skin: real.exe resets TMN to TSK off land.
        assert tuple(state.soil_temperature[(slice(None), *WATER)]) == (286.0, 286.0)
        without = start(_era5_fields())
        assert without.deep_soil_temperature[LAND] == np.float32(287.5)  # the 7-28 cm layer


def test_a_mean_out_of_range_takes_the_skin():
    fields = _era5_fields()
    fields["TAVGSFC"] = np.full((3, 4), 283.25)
    fields["TAVGSFC"][LAND] = -1.0e30
    state = start(fields)
    assert state.deep_soil_temperature[LAND] == np.float32(288.0)
    assert state.deep_soil_temperature[0, 0] == np.float32(283.25)


def test_the_mean_takes_the_lapse_the_30_cm_level_takes(monkeypatch):
    import woof.wrf_exact as exact
    ridge = np.zeros((3, 4))
    ridge[LAND] = 1000.0
    fields = _era5_fields()
    fields["TAVGSFC"] = np.full((3, 4), 283.25)
    how = dict(landmask=fields["LANDSEA"], terrain=ridge, source_orography=np.zeros((3, 4)))
    monkeypatch.setattr(exact, "ENABLED", False)
    np.testing.assert_allclose(start(dict(fields), **how).deep_soil_temperature[LAND],
                               283.25 - 6.5, atol=1e-4)
    monkeypatch.setattr(exact, "ENABLED", True)
    np.testing.assert_allclose(start(dict(fields), **how).deep_soil_temperature[LAND],
                               283.25, atol=1e-4)


def test_the_met_em_reader_keeps_tavgsfc_beside_soilhgt(tmp_path):
    pytest.importorskip("netCDF4")
    from test_metem_ingest import write_case
    from woof.ingest.metem import read_met_em
    from woof.netcdf_bridge import open_dataset

    def mean(ds):
        v = ds.createVariable("TAVGSFC", "f4", ("Time", "south_north", "west_east"))
        v[0] = np.full((5, 5), 281.5)
        v.units = "K"

    path = tmp_path / "met_em.d01.2021-06-01_00_00_00.nc"
    try:
        write_case(path, mutate=mean,
                   global_override={"FLAG_PSFC": 1, "FLAG_SOILHGT": 1, "FLAG_TAVGSFC": 1})
        with open_dataset(path):
            pass
    except Exception as error:  # a bridge too old to read the fixture
        pytest.skip(f"netCDF bridge unavailable: {error}")
    case = read_met_em(path)
    assert case.source_orography is not None
    np.testing.assert_array_equal(case.snapshot.fields["TAVGSFC"], np.full((5, 5), 281.5))
