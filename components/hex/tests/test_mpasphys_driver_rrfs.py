"""Fork physics driver order, restart and routing checks; no forecast identity is inferred from these."""
from dataclasses import asdict
from fractions import Fraction
from itertools import product
import json

import pytest

from woof.hex.mpasphys.rrfs.driver_rrfs import (
    MYNN_CADENCE, Backend, PhysicsDriver, PhysicsManager, SlotRegistry, package_selection,
    resolve_namelist, route_namelist, scalar_registry, specification,
)


def deck(suite='none', **options):
    def value(v):
        return '.true.' if v is True else '.false.' if v is False else repr(v)
    return '&physics\n' + '\n'.join(f'{k}={value(v)}' for k,v in
            {'config_physics_suite': suite, **options}.items()) + '\n/'


class TraceHooks:
    """Operation trace only; the unchanged native driver is the branch referee."""
    def invoke(self,operation,call):
        return operation
    def restart_state(self):
        return {'sentinel': [7,11]}
    def restore_restart_state(self,payload):
        assert payload == self.restart_state()


def driver(config, dt=60, streams=None, hooks=None, run_slot=None):
    from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS
    registry = SlotRegistry()
    for slot,scheme in config.selectors.items():
        if config.active(slot) and not config.native_embedded(slot):
            registry.register(slot,scheme,config.backends[slot],run_slot or (lambda call: None),
                              corrections=[c for c in config.corrections if scheme in FORK_CORRECTIONS[c].get('schemes', (scheme,))])
    instance = PhysicsDriver(config,PhysicsManager(config,dt,streams=streams),registry,hooks or TraceHooks())
    instance.initialize({})
    return instance


def test_mynn_cadence_preserves_held_rates_and_alarm(monkeypatch):
    from woof.hex.mpasphys.checkpoint_v842 import persistent_names

    class ResidentHooks(TraceHooks):
        resident_operations = {'MPAS_to_physics'}

        def invoke(self, operation, call):
            if operation == 'physics_get_tend':
                return call.pools['pools']['wind_rate']
            return super().invoke(operation, call)

    def run_slot(call):
        if call.slot == 'pbl':
            call.pools['wind_rate'] = call.itimestep
        elif call.slot == 'gwdo':
            call.pools['wind_rate'] += 1
        if call.slot in ('pbl', 'gwdo'):
            assert call.dt == 5
        if call.slot in ('land_surface', 'surface_layer', 'seaice', 'microphysics'):
            assert call.dt == 1

    monkeypatch.delenv(MYNN_CADENCE, raising=False)
    text = deck('hrrrv5', config_radtlw_interval='00:00:03', config_radtsw_interval='00:00:03')
    default = route_namelist(text, physics_mode='correct')
    monkeypatch.setenv(MYNN_CADENCE, '5')
    config = route_namelist(text, physics_mode='correct')
    assert config.receipt() == {**default.receipt(), 'mynn_cadence_seconds': '5'}
    assert ('tend_physics', 'rublten') in persistent_names(config) - persistent_names(default)
    instance = driver(config, dt=1, hooks=ResidentHooks(), run_slot=run_slot)
    fields = {}
    schedules = {}
    for step in range(1, 13):
        instance.begin_step(itimestep=step, time_seconds=step - 1, pools=fields)
        tendency = instance.physics_get_tend(rk_step=1, dynamics_substep=1, pools=fields)
        assert tendency == ((step - 1) // 5) * 5 + 2
        instance.finish_step(pools=fields)
        for row in instance.calls:
            schedules.setdefault(row['operation'], []).append(step)
        if step == 3:
            restored = driver(config, dt=1, hooks=ResidentHooks(), run_slot=run_slot)
            restored.restore_restart_state(instance.restart_state())
            assert restored.manager.alarms['mynn'].next_ring == Fraction(5)
            instance = restored
    for operation in ('pbl', 'gwdo'):
        assert schedules[operation] == [1, 6, 11]
    for operation in ('surface_layer', 'land_surface', 'seaice', 'microphysics'):
        assert schedules[operation] == list(range(1, 13))
    for operation in ('radiation_lw', 'radiation_sw'):
        assert schedules[operation] == [1, 4, 7, 10]


def test_mynn_cadence_rejects_incompatible_controls(monkeypatch):
    monkeypatch.setenv(MYNN_CADENCE, '5')
    config = route_namelist(deck('hrrrv5'), physics_mode='correct')
    PhysicsManager(config, 1.25)
    with pytest.raises(ValueError, match='whole number'):
        PhysicsManager(config, 2)
    with pytest.raises(ValueError, match='config_pbl_interval'):
        route_namelist(deck('hrrrv5', config_pbl_interval='00:00:05'), physics_mode='correct')
    with pytest.raises(ValueError, match='correct-mode hrrrv5'):
        route_namelist(deck('hrrrv5'), physics_mode='exact')
    with pytest.raises(ValueError, match='resident CUDA'):
        driver(config, dt=1).begin_step(itimestep=1, time_seconds=0, pools={})
    monkeypatch.setenv(MYNN_CADENCE, '0')
    with pytest.raises(ValueError, match='positive seconds'):
        route_namelist(deck('hrrrv5'))


def test_tendency_is_held_reset_follows_output_and_restart_keeps_phase():
    instance = driver(resolve_namelist(deck('hrrrv5')))
    instance.begin_step(itimestep=1,time_seconds=0,pools={})
    first = instance.physics_get_tend(rk_step=1,dynamics_substep=1,pools={})
    assert first == instance.physics_get_tend(rk_step=3,dynamics_substep=2,pools={})
    assert sum(c['operation']=='physics_get_tend' for c in instance.calls)==1
    with pytest.raises(RuntimeError,match='completed timestep'):
        instance.after_output(pools={},diagnostics_alarm=True,itimestep=1,time_seconds=60)
    instance.finish_step(pools={})
    instance.after_output(pools={},diagnostics_alarm=False,itimestep=1,time_seconds=60)
    assert instance.calls[-1]['operation']=='microphysics'
    instance.after_output(pools={},diagnostics_alarm=True,itimestep=1,time_seconds=60)
    assert instance.calls[-1]['operation']=='atm_reset_diagnostics'
    state=json.loads(json.dumps(instance.restart_state()))
    restored=driver(instance.config)
    restored.restore_restart_state(state)
    assert restored.restart_state()==state
    assert asdict(restored.manager.advance(60))==asdict(instance.manager.advance(60))


@pytest.mark.parametrize('pbl,convection,used', [
    ('off', 'off', {'rthratenlw'}),
    ('bl_mynn', 'off', {'rthratenlw', 'rthblten', 'rqvblten', 'rqcblten', 'rqiblten',
                       'rqsblten', 'rniblten', 'rublten', 'rvblten'}),
    ('off', 'cu_ntiedtke', {'rthratenlw', 'rthcuten', 'rqvcuten', 'rqccuten', 'rqicuten',
                          'rucuten', 'rvcuten'}),
])
def test_resident_assembler_uploads_only_the_rates_it_reads(monkeypatch, pbl, convection, used):
    from types import SimpleNamespace

    import numpy as np

    from woof.hex.mpasphys.rrfs import driver_rrfs, glue_plan

    class Array(np.ndarray):
        @property
        def data(self):
            return SimpleNamespace(ptr=self.ctypes.data)

    def array(shape):
        return np.zeros(shape, dtype=np.float32).view(Array)

    def asarray(value):
        return np.asarray(value).view(Array)

    names = ('qv', 'qc', 'qi', 'qs', 'ni')
    accessed = []

    def field(pool, name):
        if pool == 'tend_physics':
            accessed.append(name)
        return array((len(names), 2, 3) if name in ('scalars', 'scalars_tend')
                     else (2, 4) if name == 'rho_edge' else (2, 3))

    # The CPU test observes Registry bindings and table arguments. CUDA plan
    # execution and arithmetic are covered by forecast replay.
    plan = SimpleNamespace(fill=lambda *args: None, build=lambda: None)
    monkeypatch.setattr(glue_plan, 'CopyPlan', lambda name: plan)
    monkeypatch.setattr('woof.hex.cuda_backend.containers._cp',
                        lambda: SimpleNamespace(ndarray=Array, dtype=np.dtype))
    monkeypatch.setattr('woof.hex.ad.external_tendency.slot_for', lambda **kwargs: None)
    selectors = dict(config_pbl_scheme=pbl, config_convection_scheme=convection,
                     config_microp_scheme='mp_tempo', config_radt_lw_scheme='rrtmg',
                     config_radt_sw_scheme='off')
    geometry = SimpleNamespace(n_cells=3, n_edges=4, cells_on_edge=None, east_cell=None,
                               north_cell=None, edge_normal_vectors=None)
    assembler = SimpleNamespace(selectors=selectors, scalar_names=names, geometry=geometry,
                                regional_garbage=False, pbl_edge=array((2, 4)),
                                convection_edge=array((2, 4)), tend_u_phys=array((2, 4)))
    fields = [dict(pool='tend_physics', pool_name=name)
              for name in sorted(used | {'rthmpten', 'rncmpten', 'rqvdynten', 'rthratensw'})]
    session = SimpleNamespace(layout=SimpleNamespace(fields=fields))
    glue = SimpleNamespace(
        provider=SimpleNamespace(field=field, commit=lambda: None),
        cp=SimpleNamespace(asarray=asarray, empty_like=np.empty_like, zeros_like=np.zeros_like,
                           ones_like=np.ones_like), assembler=assembler,
        local_rates={}, session=session, cache=None, invalid=None,
        ncells=3, dimensions={'nEdgesSolve': 4}, padded_dynamics_sources=False)
    binding = driver_rrfs.ResidentDriverTendencies(glue)
    assert set(accessed) == used
    assert len(binding.table_arrays) == 17


@pytest.mark.parametrize('aerosol,hail',list(product([False,True],repeat=2)))
def test_tempo_registry_flags_follow_native_packages(aerosol,hail):
    c=resolve_namelist(deck('hrrrv5')+f"\n&physics_mp_tempo config_tempo_aerosolaware={'.true.' if aerosol else '.false.'}, config_tempo_hailaware={'.true.' if hail else '.false.'} /")
    names={r['name'] for r in scalar_registry(c)}
    assert {'nc','nifa','nwfa'}.issubset(names)==aerosol
    assert {'ng','volg'}.issubset(names)==hail
    assert 'qb' not in names
    assert package_selection(c)['mp_tempo_in']


def test_the_door_runs_every_ported_slot_on_the_gpu():
    # Breakage prevented: the RRFS stage ran all of its physics native-cpu although
    # the fork's GPU ports were registered (table cuda_entries), because the row's
    # default backend applied to every slot.
    from woof.hex.mpasphys.driver_v842 import gpu_port_absence
    c=route_namelist(deck('hrrrv5'))
    for slot,scheme in c.selectors.items():
        if scheme=='off':
            continue
        ported=gpu_port_absence('mpasphys_rrfs',slot,scheme) is None
        assert str(c.backends[slot])==('hex-cuda' if ported else 'native-cpu'),(slot,scheme)
    assert {s for s,b in c.backends.items() if str(b)=='hex-cuda'}>={
        'microphysics','pbl','surface_layer','land_surface','seaice','radiation_lw','radiation_sw','cloudiness'}
    # Library callers keep the explicit all-native default; a namelist selection still wins.
    assert {str(b) for b in resolve_namelist(deck('hrrrv5')).backends.values()}=={'native-cpu'}
    c=route_namelist(deck('hrrrv5')+"\n&hex_mpasphys config_microp_backend='native-cpu' /")
    assert str(c.backends['microphysics'])=='native-cpu' and str(c.backends['pbl'])=='hex-cuda'


def test_routes_preserve_existing_unqualified_suites():
    assert route_namelist(deck('hrrrv5')).suite=='hrrrv5'
    assert route_namelist(deck('mesoscale_reference')) is None
    assert route_namelist(deck('convection_permitting')) is None
    c=route_namelist(deck('rrfs_mesoscale_reference'))
    assert c.options['config_physics_suite']=='mesoscale_reference'
    assert c.receipt()['dycore_path']=='v8.3.1-noaa'


def test_ngw_native_call_is_embedded_and_source_gated():
    c=resolve_namelist(deck('hrrrv5',config_ngw_scheme=True))
    assert c.native_embedded('ngw')
    d=driver(c)
    d.begin_step(itimestep=1,time_seconds=0,pools={})
    assert 'ngw' not in [r['operation'] for r in d.calls]
    assert not resolve_namelist(deck('none',config_ngw_scheme=True)).active('ngw')


@pytest.mark.parametrize('parent,child',[('native-cpu','hex-cuda'),('hex-cuda','native-cpu'),
                                         ('hex-cuda','hex-cuda')])
def test_mixed_ngw_retains_native_allocation_until_both_callbacks(parent,child):
    config=resolve_namelist(deck('hrrrv5',config_ngw_scheme=True),
                            backends={'gwdo':parent,'ngw':child})
    assert config.execution_options['config_ngw_scheme'] is True
    instance=driver(config);instance.begin_step(itimestep=1,time_seconds=0,pools={})
    operations=[c['operation'] for c in instance.calls]
    start=operations.index('allocate_gwdo')
    assert operations[start:start+5]==['allocate_gwdo','snapshot_gwdo_tendencies',
                                      'gwdo','ngw','deallocate_gwdo']
