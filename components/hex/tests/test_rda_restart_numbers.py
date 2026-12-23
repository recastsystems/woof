"""A restart takes the particle numbers a WOOF-RDA analysis says it brings; a JEDI analysis leaves the carried ones."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

netCDF4 = pytest.importorskip('netCDF4')
from woof.hex.mpasphys import cycling_v842 as cycling  # noqa: E402

NAMES = ('qv', 'qc', 'qr', 'qi', 'qs', 'qg', 'qke_adv', 'nc', 'ni', 'nr', 'ng', 'volg')
LEVELS, CELLS = 3, 4


def _restart(tmp_path, monkeypatch, attribute, without=()):
    path = tmp_path / 'an.nc'
    with netCDF4.Dataset(str(path), 'w', format='NETCDF3_64BIT_DATA') as ds:
        ds.createDimension('Time', 1); ds.createDimension('nCells', CELLS); ds.createDimension('nVertLevels', LEVELS)
        for name in NAMES:
            if name != 'qke_adv' and name not in without:
                ds.createVariable(name, 'f4', ('Time', 'nCells', 'nVertLevels'))[0] = 2.0
        if attribute is not None:
            ds.analysed_numbers = attribute
    taken = {}

    def recouple(analysis, *, scalar_names, **rest):
        taken['names'] = tuple(scalar_names)
        with netCDF4.Dataset(str(analysis)) as ds:
            return NS(scalars=np.stack([np.asarray(ds[n][0]).T for n in scalar_names])), NS(), {}
    monkeypatch.setattr(cycling.contract, 'recouple_da_cycling', recouple)
    carried = NS(scalars=np.ones((len(NAMES), LEVELS, CELLS), np.float32), time_seconds=3600.0)
    layout = NS(configs=dict(config_do_DAcycling=True, config_do_restart=True, config_start_time='2026-12-22_04:00:00'),
                dimensions=dict(nCells=CELLS, nEdges=5, nVertLevels=LEVELS))
    grid = NS(vertical_grid=None, terrain_metrics=None)
    inputs, receipt = cycling.recouple_analysis(NS(da_analysis=path, init=tmp_path / 'init.nc'), layout,
                                                (NS(), grid, None, carried, None, None, NAMES), work_dir=tmp_path)
    return dict(zip(NAMES, inputs[3].scalars[:, 0, 0])), receipt


def test_the_analysis_brings_its_numbers(tmp_path, monkeypatch):
    got, receipt = _restart(tmp_path, monkeypatch, 'nc ni nr ng volg')
    assert receipt['native_species_retained'] == ['qke_adv']
    assert got.pop('qke_adv') == 1.0 and set(got.values()) == {2.0}


def test_a_jedi_analysis_leaves_the_carried_numbers(tmp_path, monkeypatch):
    got, receipt = _restart(tmp_path, monkeypatch, None)
    assert all(got[n] == 2.0 for n in ('qv', 'qc', 'qr', 'qi', 'qs', 'qg'))
    assert all(got[n] == 1.0 for n in ('qke_adv', 'nc', 'ni', 'nr', 'ng', 'volg'))
    assert receipt['native_species_retained'] == ['qke_adv', 'nc', 'ni', 'nr', 'ng', 'volg']


@pytest.mark.parametrize('attribute, without', [('nr volg', ('volg',)), ('nr theta', ())])
def test_a_named_number_that_is_not_there_is_refused(tmp_path, monkeypatch, attribute, without):
    with pytest.raises(ValueError, match='names numbers'):
        _restart(tmp_path, monkeypatch, attribute, without)
