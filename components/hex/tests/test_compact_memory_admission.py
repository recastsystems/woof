"""Measured policy rows and the previously missing MPAS launch gate."""
from argparse import Namespace
import json
import pytest
from woof.hex import device_admission as memory, forecast_door as door
from woof.hex.compact_memory import CompactFootprintModel


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setenv('WOOF_HEX_MEMBER_MEMORY', 'compact')
    from woof.hex import numerics
    monkeypatch.setattr(numerics, '_mode', 'fast')
    return memory.KNOWN_CARDS['16gib-70sm']


@pytest.mark.parametrize('route,suite', [('mpas', 'convection_permitting'), ('arwen', 'arwen_mpas_column')])
def test_route_rows_and_all_admission_surfaces_agree(card, route, suite):
    model = memory.model_for_run(card, route=route, suite=suite, cells=40962)
    assert isinstance(model, CompactFootprintModel)
    for cells, peak in model.peak_knots:
        assert model.predict_bytes(cells) == peak
        required = model.required_bytes(cells)
        assert required == memory.route_required_free_bytes(cells, model, route=route)
        for free, admitted in [(required, True), (required-1, False)]:
            verdict = door.admission_verdict(mesh='test', cells=cells,
                free_bytes=free, total_bytes=16<<30, headroom_bytes=None, registry={}, model=model)
            assert verdict.admitted is admitted
            assert verdict.required_bytes == required
        assert model.max_cells(required) >= cells
    assert model.required_bytes(163842) > 12<<30
    assert model.max_cells(1<<40) == model.peak_knots[-1][0]
    assert not isinstance(memory.model_for_run(card, route=route, suite=suite,
        cells=model.peak_knots[-1][0]+1), CompactFootprintModel)


def test_a_card_nobody_measured_is_priced_from_the_measured_ones(card):
    """A 10 GB card (9,097 MiB free) was asked 10,078 MiB for the 120 km run a 16 GB card was asked 5,876 MiB for."""
    def ask(sm, cells=40962, **kwargs):
        other = memory.CardProfile(name=f'a {sm}-SM card', multiprocessors=sm, max_threads_per_sm=1536)
        model = memory.model_for_run(other, route='mpas', suite='convection_permitting', cells=cells, **kwargs)
        return memory.route_required_free_bytes(cells, model, route='mpas', suite='convection_permitting') / memory.MIB

    assert ask(68) == ask(28) == pytest.approx(5620 * 1.1, abs=1)   # never under the measured card, margin on top
    assert ask(68) < 9097.0
    assert ask(68) < ask(84) < ask(128) < ask(169) < 8602 * 1.1
    assert ask(128) == pytest.approx((5620 + (8602 - 5620) * 58 / 100) * 1.1, abs=1)
    assert 6586 * 1.1 < ask(128) < 10078   # over what a 24 GB card held with narrow radiation, under the price it had
    assert ask(188) > 8602 * 1.1   # larger than every measured card: the older price
    fewer_threads = memory.CardProfile(name='another kind', multiprocessors=68, max_threads_per_sm=2048)
    assert not isinstance(memory.model_for_run(fewer_threads, route='mpas', suite='convection_permitting', cells=40962),
                          CompactFootprintModel)


def test_a_card_with_the_price_and_no_more_takes_narrow_radiation_batches(monkeypatch):
    """The rows are runs of 1,024 columns a batch; since 0.7.10 a batch took up to 4,096, 836 to 2,364 MiB more."""
    from woof.hex.compact_memory import RADIATION_WIDE, WIDE_RADIATION_MIB, settle_radiation
    from woof.hex.mpasphys.rrtmg_lw_v842 import radiation_wide_on
    need = 5876 << 20
    room = need + (WIDE_RADIATION_MIB << 20)
    env = {}
    assert '1,024 columns at a time' in settle_radiation(required_bytes=need, free_bytes=room - 1, environ=env)
    assert env == {RADIATION_WIDE: '0'}
    monkeypatch.setenv(RADIATION_WIDE, env[RADIATION_WIDE])
    assert not radiation_wide_on()
    for free, environ in ((room, {}), (need, {RADIATION_WIDE: '1'})):
        before = dict(environ)
        assert settle_radiation(required_bytes=need, free_bytes=free, environ=environ) is None
        assert environ == before


def test_rows_do_not_leak_to_other_extents_suites_or_policies(card, monkeypatch):
    cases = [dict(levels=59),
        dict(configuration='limited-area'), dict(suite='hrrrv5')]
    for change in cases:
        kwargs = dict(card=card, route='mpas', suite='convection_permitting', cells=40962)
        kwargs.update(change)
        assert not isinstance(memory.model_for_run(**kwargs), CompactFootprintModel)
    monkeypatch.setenv('WOOF_HEX_MEMBER_MEMORY', 'single')
    assert not isinstance(memory.model_for_run(card, route='mpas'), CompactFootprintModel)


def test_mpas_gate_reads_input_extent_and_records_refusal_before_prewarm(tmp_path, card, monkeypatch):
    from netCDF4 import Dataset
    init = tmp_path/'init.nc'
    with Dataset(init, 'w') as dataset:
        dataset.createDimension('nCells', 163842)
        dataset.createDimension('nVertLevels', 55)
    arguments = Namespace(init=init, out=tmp_path/'forecast', mesh='x1.163842')
    monkeypatch.setattr(door, 'read_card_profile', lambda: card)
    monkeypatch.setattr(door, 'measure_device_memory', lambda: (11<<30, 16<<30))
    with pytest.raises(Exception, match='Not enough GPU memory.*Forecast has not started'):
        door.admit_native_device(arguments, Namespace(suite='convection_permitting'))
    record = json.loads((arguments.out/'device-memory-admission.json').read_text())
    assert record['admitted'] is False
    assert record['before_kernel_prewarm'] is True
    assert record['cells'] == 163842
    assert record['measured_free_bytes'] == 11<<30
    monkeypatch.setattr(door, 'measure_device_memory', lambda: (16<<30, 16<<30))
    assert door.admit_native_device(arguments, Namespace(suite='convection_permitting')).admitted


def test_qualification_does_not_hide_workspace_numerics_or_physics_overrides(card, monkeypatch):
    args = dict(card=card, route='mpas', suite='convection_permitting', cells=40962)
    assert isinstance(memory.model_for_run(**args), CompactFootprintModel)
    assert not isinstance(memory.model_for_run(**args, qualified_defaults=False), CompactFootprintModel)
    monkeypatch.setenv('WOOF_HEX_THOMPSON_WORKSPACE_MIB', '1536')
    assert not isinstance(memory.model_for_run(**args), CompactFootprintModel)
    monkeypatch.delenv('WOOF_HEX_THOMPSON_WORKSPACE_MIB')
    from woof.hex import numerics
    monkeypatch.setattr(numerics, '_mode', 'strict')
    assert isinstance(memory.model_for_run(**args), CompactFootprintModel)
    assert not isinstance(memory.model_for_run(**{**args, 'cells': 163842}), CompactFootprintModel)


def test_installed_regional_peak_is_refused_before_prewarm(tmp_path, card, monkeypatch):
    from netCDF4 import Dataset
    init = tmp_path / 'init.nc'
    with Dataset(init, 'w') as dataset:
        dataset.createDimension('nCells', 4499)
        dataset.createDimension('nVertLevels', 59)
    args = Namespace(init=init, out=tmp_path / 'forecast', mesh='regional', lbc_dir=tmp_path)
    model = memory.model_for_run(card, configuration='limited-area', levels=59,
                                route='mpas', suite='hrrrv5', cells=4499)
    assert model.predict_bytes(4499) == 3914 * memory.MIB
    required = model.required_bytes(4499)
    assert required == 4170 * memory.MIB
    monkeypatch.setattr(door, 'read_card_profile', lambda: card)
    monkeypatch.setattr(door, 'measure_device_memory', lambda: (required - 1, 16 << 30))
    with pytest.raises(Exception, match='Not enough GPU memory.*Forecast has not started'):
        door.admit_native_device(args, Namespace(suite='hrrrv5'))
    record = json.loads((args.out / 'device-memory-admission.json').read_text())
    assert record['before_kernel_prewarm'] is True
    assert record['admitted'] is False
    monkeypatch.setattr(door, 'measure_device_memory', lambda: (required, 16 << 30))
    assert door.admit_native_device(args, Namespace(suite='hrrrv5')).admitted


# 149,322: the 96 -> 3 km zoom globe, whose restarts the uniform-globe curve priced at 26,037 MiB against a
# measured 17,632 MiB peak and refused (IFS-9KM-DEFAULT-2026-11-04).
@pytest.mark.parametrize('cells,peak_mib', [(40962, 8602), (149322, 17632), (163842, 18566)])
def test_measured_5090_peak_admits_the_freed_capacity_before_prewarm(tmp_path, monkeypatch, cells, peak_mib):
    from netCDF4 import Dataset
    monkeypatch.setenv('WOOF_HEX_MEMBER_MEMORY', 'compact')
    from woof.hex import numerics
    monkeypatch.setattr(numerics, '_mode', 'fast')
    card = memory.KNOWN_CARDS['32gib-170sm']
    model = memory.model_for_run(card, route='mpas', suite='convection_permitting', cells=cells)
    assert isinstance(model, CompactFootprintModel)
    assert model.predict_bytes(cells) == peak_mib * memory.MIB
    init = tmp_path/'init.nc'
    with Dataset(init, 'w') as dataset:
        dataset.createDimension('nCells', cells)
        dataset.createDimension('nVertLevels', 55)
    args = Namespace(init=init, out=tmp_path/'forecast', mesh=f'x1.{cells}')
    monkeypatch.setattr(door, 'read_card_profile', lambda: card)
    required = model.required_bytes(cells)
    assert required < 19 << 30
    monkeypatch.setattr(door, 'measure_device_memory', lambda: (required-1, 32<<30))
    with pytest.raises(Exception, match='Not enough GPU memory.*Forecast has not started'):
        door.admit_native_device(args, Namespace(suite='convection_permitting'))
    record = json.loads((args.out/'device-memory-admission.json').read_text())
    assert record['before_kernel_prewarm'] is True
    assert record['admitted'] is False
    monkeypatch.setattr(door, 'measure_device_memory', lambda: (required, 32<<30))
    assert door.admit_native_device(args, Namespace(suite='convection_permitting')).admitted
    # The measured extents do not qualify a mesh outside them, another
    # vertical grid, arithmetic mode or allocation policy.
    for change in (dict(cells=40961), dict(cells=163843), dict(levels=59), dict(suite='hrrrv5')):
        kwargs = dict(card=card, route='mpas', suite='convection_permitting', cells=cells)
        kwargs.update(change)
        assert not isinstance(memory.model_for_run(**kwargs), CompactFootprintModel)
    monkeypatch.setattr(numerics, '_mode', 'strict')
    assert not isinstance(memory.model_for_run(card, route='mpas', cells=cells), CompactFootprintModel)
