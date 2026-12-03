"""The forecast door refuses an init whose soil column is another land model's than the suite's, by name.

The defect (published hex 0.5.0 and the 0.6.0 candidate, 2026-11-11): a plain forecast, default suite
convection_permitting (Noah, four soil layers), on the 120 km hrrrv5 start file (RUC, nine soil levels) stopped at
physics start with "could not broadcast input array from shape (4,1) into shape (9,40962)" and rc 2.
"""
import site_support
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys.forecast_v842 import native_route


def _init(tmp_path, levels, name=None):
    import netCDF4
    path = tmp_path / (name or f'init{levels}.nc')
    with netCDF4.Dataset(path, 'w', format='NETCDF3_64BIT_OFFSET') as dataset:
        dataset.createDimension('Time', None)
        dataset.createDimension('nCells', 12)
        dataset.createDimension('nSoilLevels', levels)
        dataset.createVariable('dzs', 'f4', ('Time', 'nSoilLevels', 'nCells'))[0] = np.zeros((levels, 12), 'f4')
    return path


def _arguments(suite, init):
    return SimpleNamespace(physics_namelist=None, physics_suite=suite, physics=None, physics_backend='mpasphys',
                           init=init)


def test_default_suite_refuses_a_nine_level_ruc_init_by_name(tmp_path):
    init = _init(tmp_path, 9)
    with pytest.raises(ValueError) as refusal:
        native_route(_arguments('convection_permitting', init), default_mode='correct')
    text = str(refusal.value)
    assert 'broadcast' not in text
    assert f'{init} carries 9 soil levels (the soil column of sf_ruc)' in text
    assert "suite 'convection_permitting', whose land surface sf_noah integrates 4" in text
    assert 'Run it with --physics-suite hrrrv5' in text
    assert 'woof hex init --land-surface noah (4 levels)' in text


def test_hrrrv5_refuses_a_four_level_noah_init_by_name(tmp_path):
    init = _init(tmp_path, 4)
    with pytest.raises(ValueError) as refusal:
        native_route(_arguments('hrrrv5', init), default_mode='correct')
    text = str(refusal.value)
    assert 'carries 4 soil levels (the soil column of sf_noah or sf_noahmp)' in text
    assert "suite 'hrrrv5', whose land surface sf_ruc integrates 9" in text
    assert '--physics-suite convection_permitting or mesoscale_reference' in text
    # hrrrv5 starts from its own producer's state: hex's own init with --land-surface ruc writes nine levels but no
    # land categories, and the RRFS route then stopped on KeyError 'nscat' (test_a_start_without_the_producer_...).
    assert 'woof hex init --physics-suite hrrrv5 --geog' in text
    assert '--land-surface ruc' not in text


@pytest.mark.parametrize('suite,levels', [('convection_permitting', 4), ('mesoscale_reference', 4), ('hrrrv5', 9)])
def test_a_suite_takes_its_own_soil_column(tmp_path, suite, levels):
    config, _ = native_route(_arguments(suite, _init(tmp_path, levels)), default_mode='correct')
    assert config is not None and config.selectors['land_surface'] in ('sf_noah', 'sf_ruc')


def test_an_init_the_check_cannot_read_is_not_judged_here(tmp_path):
    bare = tmp_path / 'bare.nc'
    bare.write_bytes(b'')
    for init in (None, bare, tmp_path / 'missing.nc'):
        config, _ = native_route(_arguments('convection_permitting', init), default_mode='correct')
        assert config is not None


def _start(tmp_path, name, categories):
    """A nine-level start with the mesh dimensions the Registry lays out, with or without RUC's land categories."""
    import netCDF4
    path = tmp_path / name
    with netCDF4.Dataset(path, 'w', format='NETCDF3_64BIT_OFFSET') as dataset:
        for dim, size in (('Time', None), ('nCells', 12), ('nEdges', 36), ('nVertices', 24), ('maxEdges', 6),
                          ('maxEdges2', 12), ('vertexDegree', 3), ('nVertLevels', 5), ('nSoilLevels', 9),
                          *((('nlcat', 20), ('nscat', 16)) if categories else ())):
            dataset.createDimension(dim, size)
        dataset.createVariable('dzs', 'f4', ('Time', 'nSoilLevels', 'nCells'))[0] = np.zeros((9, 12), 'f4')
    return path


def test_a_start_without_the_producer_land_categories_is_refused_before_any_card(tmp_path):
    # The defect (0.7.0 candidate, 2026-11-30, x1.40962): hex's own init with --land-surface ruc wrote nine soil
    # levels and no nlcat/nscat; the hrrrv5 forecast took the card and the RRFS tables, then stopped in the pool
    # layout on a bare KeyError 'nscat'.  The old door raised nothing here.
    init = _start(tmp_path, 'hex-ruc.nc', categories=False)
    with pytest.raises(ValueError) as refusal:
        native_route(_arguments('hrrrv5', init), default_mode='correct')
    text = str(refusal.value)
    assert not isinstance(refusal.value, KeyError)
    assert 'nlcat (read by sfc_input.landusef)' in text and 'nscat (read by sfc_input.soilf)' in text
    assert str(init) in text and 'woof hex init --physics-suite hrrrv5 --geog' in text


def test_the_producer_start_and_a_land_surface_named_over_the_suite_run_on(tmp_path):
    config, _ = native_route(_arguments('hrrrv5', _start(tmp_path, 'producer.nc', categories=True)),
                             default_mode='correct')
    assert config.selectors['land_surface'] == 'sf_ruc'
    # Noah named over hrrrv5 reads no RUC land categories (lsm_ruc_in is off): not judged by the category check.
    arguments = _arguments('hrrrv5', _init(tmp_path, 4))
    arguments.physics = ['config_lsm_scheme=sf_noah']
    config, _ = native_route(arguments, default_mode='correct')
    assert config.selectors['land_surface'] == 'sf_noah'


def test_the_layout_names_an_absent_dimension_instead_of_a_bare_key_error(tmp_path):
    from pathlib import Path
    from woof.hex.mpasphys.pool_v842 import MissingInputDimensions, RegistryLayout
    from woof.hex.mpasphys.route_table import framework_entry
    config, text = native_route(_arguments('hrrrv5', _start(tmp_path, 'producer.nc', categories=True)),
                                default_mode='correct')
    dims = dict(nCells=12, nEdges=36, nVertices=24, maxEdges=6, maxEdges2=12, vertexDegree=3, nVertLevels=5,
                nSoilLevels=9)
    with pytest.raises(MissingInputDimensions) as gap:
        RegistryLayout(Path(framework_entry(config, 'registry_source')()), config, text, dims)
    assert set(gap.value.missing) == {'nlcat', 'nscat'}
    assert 'invariant' in gap.value.read_by['sfc_input', 'soilf']
    assert "carry no Registry dimension nlcat (needed by sfc_input.landusef); nscat" in str(gap.value)


def test_a_land_surface_named_over_the_suite_decides_the_column(tmp_path):
    # hrrrv5 with Noah named takes Noah's four layers; the nine-level init is then refused, the four-level one runs on.
    arguments = _arguments('hrrrv5', _init(tmp_path, 9))
    arguments.physics = ['config_lsm_scheme=sf_noah']
    with pytest.raises(ValueError, match='land surface sf_noah integrates 4'):
        native_route(arguments, default_mode='correct')
    arguments.init = _init(tmp_path, 4)
    config, _ = native_route(arguments, default_mode='correct')
    assert config.selectors['land_surface'] == 'sf_noah'
