"""Chemistry admission, thermodynamic exclusion and process-safe identity."""
import json
import pytest
from woof.hex.chem_transport import ChemistrySpecies, configure, history_units, load_config
from woof.hex.species_row import species_row_for_names, AEROSOL_MASS, WSM6_SPECIES_ROW

def config(tmp_path, species=None):
    path = tmp_path / "chemistry.json"
    path.write_text(json.dumps({"schema": "gpuwm-hex.chemistry/v1", "species": species or [
        {"name": "smoke", "dry_deposition_m_s": 0.001, "settling_m_s": 0.0001,
         "mass_extinction_m2_kg": 4500.0},
        {"name": "dust_1", "dry_deposition_m_s": 0.002, "settling_m_s": 0.01,
         "mass_extinction_m2_kg": 800.0}]}))
    return path

def test_arbitrary_species_append_transport_without_moisture_loading(tmp_path):
    row = configure(config(tmp_path))
    assert configure(config(tmp_path)) == row
    names = WSM6_SPECIES_ROW.names() + ("smoke", "dust_1")
    declared = species_row_for_names(names)
    assert declared.names() == names
    assert declared.n_mass_loading == 6
    assert declared.declaration("smoke").species_class == AEROSOL_MASS
    assert declared.declaration("smoke").transported
    assert declared.declaration("smoke").units == "kg kg^{-1}"
    assert row.appended_scalar_names == ("smoke", "dust_1")

@pytest.mark.parametrize("field", ["dry_deposition_m_s", "settling_m_s", "mass_extinction_m2_kg"])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, 1e300, "bad"])
def test_bad_physics_parameters_refused(field, value):
    args = dict(name="smoke", dry_deposition_m_s=0., settling_m_s=0., mass_extinction_m2_kg=0.)
    args[field] = value
    with pytest.raises(ValueError):
        ChemistrySpecies(**args)

def test_atmospheric_overlap_refused(tmp_path):
    path = config(tmp_path, [{"name": "qv", "dry_deposition_m_s":0.,
                             "settling_m_s":0., "mass_extinction_m2_kg":0.}])
    with pytest.raises(ValueError, match="overlap"):
        configure(path)

def test_duplicate_species_refused(tmp_path):
    path = config(tmp_path)
    raw = json.loads(path.read_text())
    raw["species"].append(raw["species"][0])
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="unique"):
        load_config(path)

def test_product_units_are_physical():
    assert history_units("smoke_surface_concentration") == "ug m-3"
    assert history_units("dust_1_column_mass") == "kg m-2"
    assert history_units("sea_salt_3_settled_mass") == "kg m-2"
    assert history_units("aod550") == "1"

def test_complete_initialized_ice_preserved_before_aerosol_storage(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from woof.hex.drivers import run_cuda_v841_forecast as forecast
    configure(config(tmp_path))
    atmospheric = WSM6_SPECIES_ROW.names()
    names = atmospheric + ('smoke','dust_1')
    assert forecast.select_initial_scalar_names(dict.fromkeys(atmospheric), names) == atmospheric
    monkeypatch.setattr(forecast.proof, 'N_LEVELS', 3)
    monkeypatch.setattr(forecast.proof, 'N_CELLS', 2)
    values = np.arange(36,dtype=np.float32).reshape(6,3,2)
    before = values.tobytes()
    state=SimpleNamespace(scalars=values)
    receipt=forecast.prepare_initial_scalar_block(state,source_names=atmospheric,model_names=names,negative_qv={})
    assert state.scalars[:6].tobytes() == before
    assert not state.scalars[6:].any()
    assert receipt['source_present'] == list(atmospheric)

@pytest.mark.parametrize('name',['rho','aod550','smoke_column_mass'])
def test_output_name_collisions_refused(tmp_path,name):
    rows=[dict(name='smoke',dry_deposition_m_s=0.,settling_m_s=0.,mass_extinction_m2_kg=0.),
          dict(name=name,dry_deposition_m_s=0.,settling_m_s=0.,mass_extinction_m2_kg=0.)]
    with pytest.raises(ValueError,match='overlap'):
        load_config(config(tmp_path,rows))

def test_named_physics_not_silently_replaced():
    from argparse import Namespace
    from woof.hex.chem_transport import admit_arguments
    with pytest.raises(ValueError,match='is not carried by mynn_column'):
        admit_arguments(Namespace(chemistry_config='x',physics_backend='mynn_column',physics=None,physics_suite=None))

def test_forecast_refuses_unpopulated_chemistry():
    from types import SimpleNamespace
    from woof.hex.chem_transport import attach
    backend = SimpleNamespace(chemistry=SimpleNamespace(raw={}))
    with pytest.raises(ValueError,match='dated initial composition'):
        attach(backend,{},object())

def test_global_door_forwards_chemistry_config(tmp_path,monkeypatch):
    from woof.hex.cli import build_parser
    from woof.hex import global_door
    monkeypatch.setattr(global_door,'_visible_cards',lambda: [])
    path=config(tmp_path)
    args=build_parser().parse_args(['global','--row','global-120km','--cycle','2026-10-19T00',
          '--work-dir',str(tmp_path/'run'),'--chemistry-config',str(path),
          '--forecast-arg=--physics-suite=arwen_mpas_column'])
    plan=global_door.plan(args)
    argv=plan['commands']['forecast']
    assert argv[argv.index('--chemistry-config')+1] == str(path)

def test_column_coupling_uses_endpoint_density(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from woof.hex import chem_transport as chem
    from woof.hex import cuda_arwen_physics_v841 as base
    from woof.hex import cuda_physics_prep_v841 as prep
    endpoint = SimpleNamespace(rho_dry=object(), z_p=object())
    calls = []
    class Base:
        def __init__(self, **kwargs):
            self._prep_geometry = object()
            self._kernel_cache = object()
            self._les_columns = SimpleNamespace(rho_dry=object(), z_p=object())
            self._seam = SimpleNamespace(_driver=SimpleNamespace(
                fields={'exch_h':np.array([[0.,0.],[5.,6.],[7.,8.]])}))
        def finish_step(self, **kwargs):
            calls.append(('base',kwargs))
            return 'update'
    def prepare(atmosphere, **kwargs):
        calls.append(('prepare',kwargs))
        return endpoint
    def runtime(*args, **kwargs):
        return SimpleNamespace(nlev=3,ncells=2,step=lambda a,**kw:calls.append(('chem',kw)))
    monkeypatch.setattr(base,'PersistentTwoPhaseCudaPhysicsBackendV841',Base)
    monkeypatch.setattr(prep,'prepare_mpas_to_phys_cuda_v841',prepare)
    monkeypatch.setattr(chem,'ChemistryTransport',runtime)
    row = configure(config(tmp_path))
    backend = chem.build_column_backend(row, constructor=SimpleNamespace(n_levels=3,n_columns=2),
                 prep_geometry=object(),kernel_cache=object(),cell_area_m2=np.ones(2))
    assert backend.finish_step(atmosphere=object(),scalar_names=WSM6_SPECIES_ROW.names(),
                               dt=30.,refl_10cm_due=True) == 'update'
    assert [c[0] for c in calls] == ['base','prepare','chem']
    assert calls[1][1]['post_rk_wsm6'] and calls[1][1]['phase2_only']
    assert calls[2][1]['rho'] is endpoint.rho_dry
    assert calls[2][1]['z'] is endpoint.z_p
    # YSU publishes the interface below each layer; the operator reads the one above, so the lowest layer mixes too.
    assert calls[2][1]['kh'].tolist() == [[5.,6.],[7.,8.],[0.,0.]]

def gfs_v17():
    """A resolved gfs_v17 as woof.hex.physics_suites hands it over, without the engine: its plan's own species."""
    from types import MappingProxyType
    from woof.hex import species_row as sr
    from woof.hex.cuda_suite_physics_v841 import register_profile
    from woof.hex.physics_suites import ResolvedPhysics, _register_backend_row
    row = sr.registered_species_rows()['mp_tempo']
    profile = register_profile(dict(id='engine-test617', backend_row='engine_test617', microphysics=row.scheme_name,
        engine_batch={'module':'woof.core.mpas_column_suite','entrypoint':'run_mpas_column_physics'},
        selection={}, physics={'physics_order':'gfs_v17_group'}, species=tuple(row.names()), n_soil_levels=4,
        soil_level_depths_m=None, fractional_seaice=None, generic=True,
        mpas_selectors={'config_microp_scheme':row.scheme_name}))
    _register_backend_row(profile)
    return row, ResolvedPhysics(suite='gfs_v17', suite_kind='arwen', mesh=None, selectors={'config_microp_scheme':'mp_tempo'},
        origins={}, overrides={}, generation={}, frac_seaice=False, convection='auto', seam='engine',
        backend_row='engine_test617', column_profile=profile, differences=())

def test_gfs_v17_carries_the_tracers_after_its_own_species(tmp_path):
    """The suite's physics is handed its own species; the dycore transports the aerosols after them."""
    from woof.hex.chem_transport import carry
    from woof.hex.cuda_suite_physics_v841 import _suite_for_row, scheme_alias_for
    from woof.hex.physics_backend_admission import resolve_backend
    from woof.hex.species_row import species_row_for_names, species_row_for_scheme
    base, physics = gfs_v17()
    carried = carry(physics, config(tmp_path))
    assert carry(carried, config(tmp_path)) is carried
    assert carried.backend_row != physics.backend_row and physics.column_profile.get('chemistry') is None
    row = species_row_for_scheme(scheme_alias_for(carried.backend_row))
    assert row.names() == base.names() + ('smoke','dust_1') == species_row_for_names(row.names()).names()
    assert row.n_mass_loading == base.n_mass_loading and row.radius_names == base.radius_names
    assert row.engine_scheme == base.engine_scheme and row.surface_accumulators == base.surface_accumulators
    backend = resolve_backend(carried.backend_row)
    assert backend.adapter_module == 'woof.hex.cuda_suite_physics_v841'
    assert backend.appended_scalar_names[-2:] == ('smoke','dust_1')
    assert _suite_for_row(carried.backend_row)['chemistry']['base_microphysics'] == base.scheme_name

def test_gfs_v17_without_its_own_boundary_layer_is_refused(tmp_path):
    from dataclasses import replace
    from woof.hex.chem_transport import carry
    _, physics = gfs_v17()
    other = {**physics.column_profile, 'physics': {'bl_pbl_physics': 1}}
    with pytest.raises(ValueError, match='not carried by gfs_v17 with these --physics'):
        carry(replace(physics, column_profile=other), config(tmp_path))

def test_gfs_v17_mixes_with_its_own_heat_diffusivity(tmp_path, monkeypatch):
    """gfs_v17's diffusivity already sits at the interface above each layer: handed over as it is published."""
    import numpy as np
    from types import SimpleNamespace
    from woof.hex import chem_transport as chem, cuda_physics_prep_v841 as prep, cuda_suite_physics_v841 as suite
    calls = []
    kh = np.arange(6.).reshape(3,2)
    class Base:
        def __init__(self, **kwargs):
            calls.append(('built',kwargs['profile_id']))
            self._prep_geometry = self._kernel_cache = None
            self._seam = SimpleNamespace(_gfs_host=SimpleNamespace(f={'atmosphere_heat_diffusivity':kh}))
        def finish_step(self, *, scalar_names, **kwargs):
            calls.append(('physics',tuple(self._species_row(scalar_names).names())))
    monkeypatch.setattr(suite,'PersistentSuiteCudaPhysicsBackendV841',Base)
    monkeypatch.setattr(prep,'prepare_mpas_to_phys_cuda_v841',lambda *a,**k:SimpleNamespace(rho_dry=1,z_p=2))
    monkeypatch.setattr(chem,'ChemistryTransport',
        lambda *a,**k:SimpleNamespace(nlev=3,ncells=2,step=lambda a,**kw:calls.append(('chem',kw['kh']))))
    from woof.hex.physics_backend_admission import resolve_backend
    base, physics = gfs_v17()
    carried = chem.carry(physics, config(tmp_path))
    backend = suite.build_column_backend(resolve_backend(carried.backend_row), prep_geometry=None, kernel_cache=None,
        constructor=SimpleNamespace(n_levels=3,n_columns=2), cell_area_m2=np.ones(2))
    backend.finish_step(atmosphere=None, scalar_names=base.names()+('smoke','dust_1'), dt=30.)
    assert calls[0] == ('built',carried.column_profile['id']) and calls[1] == ('physics',base.names())
    assert calls[2][1] is kh
    with pytest.raises(ValueError, match='publishes no atmosphere_heat_diffusivity'):
        backend._seam._gfs_host.f.clear()
        backend.finish_step(atmosphere=None, scalar_names=base.names(), dt=30.)

@pytest.mark.parametrize('suite',['gfs_v17','arwen_mpas_column'])
@pytest.mark.parametrize('words,said',[(dict(samehost_devices='0,1'),'one card'),
                                       (dict(fullstep_local_timestep=True),'one time step'),
                                       (dict(local_timestep=True),'one time step')])
def test_runs_that_would_leave_the_tracers_at_zero_are_refused(suite, words, said):
    """Several cards and local time steps never attached the inputs: the smoke of such a run stayed zero."""
    from argparse import Namespace
    from woof.hex.chem_transport import admit_arguments
    plain = dict(chemistry_config='x',physics_backend=None,physics=None,physics_suite=suite)
    admit_arguments(Namespace(**plain, samehost_devices='1'))
    with pytest.raises(ValueError, match=said):
        admit_arguments(Namespace(**plain, **words))

def test_interface_above_moves_every_level_down_one():
    import numpy as np
    from woof.hex.chem_transport import interface_above
    assert interface_above(np.array([[0.],[1.],[2.]],np.float32)).tolist() == [[1.],[2.],[0.]]
