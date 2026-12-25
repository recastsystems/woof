"""Table-selected admission of the RRFS-MPAS route (item B, rrfs/nf-glue): framework, resident glue, services.

The native-free RRFS route is chosen from the mpasphys_rrfs table row (route_table), never by row key: these
checks hold whether or not the fork's ported framework (item A) is in the distribution yet.
"""
import importlib.util

import numpy as np
import pytest

from woof.hex.mpasphys import route_table
from woof.hex.mpasphys.resident_v842 import TARGET, ported_route_refusal, resident_requested
from woof.hex.mpasphys.rrfs.driver_rrfs import Backend, resolve_namelist, specification
from woof.hex.mpasphys.runtime_v842 import framework_only
from woof.hex.physics_suites import load_table


def deck(suite, extra='', **options):
    lines = [f"config_physics_suite='{suite}'"] + [f'{k}={v}' for k, v in options.items()]
    return '&physics\n' + '\n'.join(lines) + '\n/\n' + extra


def _present(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def test_v842_row_declares_the_framework_and_glue_it_always_had():
    row = load_table()['mpasphys_v842']
    assert row['framework']['backend'] == 'woof.hex.mpasphys.framework_backend_v842:FrameworkPhysics'
    assert [dict(t) for t in row['resident']['targets']] == [TARGET]
    v842 = type('C', (), {'table_key': 'mpasphys_v842'})()
    assert route_table.framework_absence(v842) is None
    assert route_table.resident_scope(v842) == 'exact global convection_permitting'


def test_rrfs_framework_admission_follows_the_table_row_not_the_row_key():
    config = resolve_namelist(deck('hrrrv5'), default_backend='hex-cuda')
    absence = route_table.framework_absence(config)
    framework = specification()['framework']
    modules = {ref.split(':', 1)[0] for ref in framework.values()}
    assert (absence is None) == all(_present(m) for m in modules)
    if absence is not None:
        assert 'woof.hex.mpasphys.rrfs.framework_rrfs' in absence or 'framework_init_rrfs' in absence
        assert not framework_only(config)
    else:
        native_cpu = [s for s, b in config.backends.items() if config.active(s) and b == Backend.NATIVE_CPU]
        assert framework_only(config) == (not native_cpu)


def test_rrfs_drag_and_ocean_rows_reuse_the_source_identical_v842_slots():
    slots = specification()['slots']
    assert slots['gwdo']['cuda_entries']['bl_ugwp_gwdo']['module'] == 'ugwp_oro_v842'
    assert slots['gwdo']['cuda_entries']['bl_ysu_gwdo']['module'] == 'ysu_gwdo_v842'
    assert slots['oml']['cuda_entries']['on']['module'] == 'oml_v842'
    config = resolve_namelist(deck('hrrrv5'), default_backend='hex-cuda')
    # UGWP ships (2026-10-14, US Government code): hrrrv5's drag runs on the GPU, not the
    # native library (the stale UGWP hold sent it to native-cpu with 'not in this distribution').
    assert _present('woof.hex.mpasphys.ugwp_oro_v842')
    assert config.backends['gwdo'] == Backend.HEX_CUDA
    assert 'gwdo' not in {row.slot for row in config.cpu_slots}
    oml = resolve_namelist(deck('hrrrv5', config_oml1d='.true.'), default_backend='hex-cuda')
    assert oml.backends['oml'] == Backend.HEX_CUDA


def test_a_named_native_library_runs_what_the_ported_framework_cannot(monkeypatch):
    """hrrrv5 with every slot on the GPU (UGWP shipped) was refused although the run named its RRFS library."""
    from types import SimpleNamespace
    from woof.hex.mpasphys import forecast_v842, resident_v842
    config = resolve_namelist(deck('hrrrv5'), default_backend='hex-cuda')
    named = SimpleNamespace(native_physics_library='/site/libmpasphys_native_rrfs.so')
    bare = SimpleNamespace(native_physics_library=None)
    monkeypatch.delenv('MPAS_NATIVE_LIBRARY', raising=False)
    monkeypatch.setattr(resident_v842, 'ported_route_refusal', lambda config: 'resident glue absent')
    assert forecast_v842.named_library_route(named, config)
    assert not forecast_v842.named_library_route(bare, config)
    monkeypatch.setenv('MPAS_NATIVE_LIBRARY', '/site/libmpasphys_native_rrfs.so')
    assert forecast_v842.named_library_route(bare, config)
    # once the ported framework runs the selection, it is taken even when a library is named
    monkeypatch.setattr(resident_v842, 'ported_route_refusal', lambda config: None)
    assert not forecast_v842.named_library_route(named, config)


def test_rrfs_surface_service_is_a_fork_row_with_a_backend_option():
    config = resolve_namelist(deck('hrrrv5', "&hex_mpasphys\nconfig_surface_update_backend='hex-cuda'\n/"),
                              default_backend='hex-cuda')
    assert config.service_backends['surface_update'] == Backend.HEX_CUDA
    # A GPU route takes the fork service on the GPU by default; the referee and module replays stay native.
    assert resolve_namelist(deck('hrrrv5'), default_backend='hex-cuda').service_backends['surface_update'] \
        == Backend.HEX_CUDA
    assert resolve_namelist(deck('hrrrv5'), default_backend='native-cpu').service_backends['surface_update'] \
        == Backend.NATIVE_CPU
    assert resolve_namelist(deck('hrrrv5')).service_backends['surface_update'] == Backend.NATIVE_CPU
    service = route_table.service_type(config, 'surface_update', 'unused:unused')
    from woof.hex.mpasphys.rrfs.surface_rrfs import ForkSurfaceService
    assert service is ForkSurfaceService
    with pytest.raises(ValueError, match='unsupported fork surface_update'):
        resolve_namelist(deck('hrrrv5', "&hex_mpasphys\nconfig_surface_update_backend='off'\n/"))


def test_rrfs_resident_admission_needs_its_glue_and_every_active_slot_on_cuda(monkeypatch):
    config = resolve_namelist(deck('hrrrv5'), default_backend='hex-cuda',
                              backends={s: 'hex-cuda' for s in ('microphysics', 'pbl', 'surface_layer',
                                                                'land_surface', 'gwdo', 'radiation_lw',
                                                                'radiation_sw', 'cloudiness', 'seaice')})
    dims = dict(nCells=3, nCellsSolve=3, nEdges=6, nEdgesSolve=6)
    monkeypatch.setenv('WOOF_HEX_MPAS_RESIDENT', 'auto')
    assert resident_requested(config, dims) == route_table.resident_glue_present(config)
    monkeypatch.setenv('WOOF_HEX_MPAS_RESIDENT', '1')
    if not route_table.resident_glue_present(config):
        with pytest.raises(ValueError, match='table row admits'):
            resident_requested(config, dims)
    monkeypatch.setenv('WOOF_HEX_MPAS_RESIDENT', 'auto')
    for suite in ('rrfs_mesoscale_reference', 'rrfs_convection_permitting'):
        alias = resolve_namelist(deck(suite), default_backend='hex-cuda')
        assert framework_only(alias)
        assert resident_requested(alias, dims)
        assert ported_route_refusal(alias) is None
        mixed = resolve_namelist(deck(suite), default_backend='hex-cuda',
                                 backends={'microphysics': 'native-cpu'})
        assert not resident_requested(mixed, dims)


def _monthly_oracle(field, m1, m2, w1, w2, span):
    """mpas_atmphys_date_time.F monthly_interp_to_date in RKIND=4 with no contraction (numpy float32 is IEEE RN)."""
    f = np.asarray(field, dtype=np.float32)
    return (f[m2] * np.float32(w2) + f[m1] * np.float32(w1)) / np.float32(span)


@pytest.mark.parametrize('gvf,dust,lai', [(True, False, True), (False, False, True), (True, True, False)])
def test_fork_update_surface_matches_the_fork_routine_word_for_word(gvf, dust, lai):
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.Device(0).compute_capability
    except Exception:
        pytest.skip('no CUDA device')
    from woof.hex.mpasphys.rrfs.surface_rrfs import physics_update_surface
    from woof.hex.mpasphys.surface_update_v842 import MonthlyCalendar
    rng = np.random.default_rng(7)
    n, cap = 517, 518
    months = lambda scale: np.asfortranarray(rng.uniform(0, scale, (12, cap)).astype(np.float32))
    host = dict(albedo12m=months(40), greenfrac=months(1), lai12m=months(8))
    land = rng.integers(0, 2, cap).astype(np.int32)
    sfc = {k: cp.asfortranarray(cp.asarray(v)) for k, v in host.items()}
    sfc['landmask'] = cp.asarray(land)
    for k in ('sfc_albbck', 'vegfra', 'shdmin', 'shdmax'):
        sfc[k] = cp.full(cap, -1, dtype=cp.float32)
    diag = {'lai': cp.full(cap, -1, dtype=cp.float32), 'feff': cp.full(cap, -1, dtype=cp.float32),
            'albedo_drag': cp.full(cap, -1, dtype=cp.float32),
            'feff_m_in': cp.asfortranarray(cp.asarray(months(1))),
            'albedo_drag_m_in': cp.asfortranarray(cp.asarray(months(1)))}
    calendar = MonthlyCalendar()
    date = '2023-03-31_12:00:00'
    m1, m2, w1, w2, span = MonthlyCalendar().weights(date)
    changed = physics_update_surface(date, config_sfc_albedo=True, config_gvf_update=gvf,
                                     config_dust_scheme='on' if dust else 'off',
                                     mesh={'nCellsSolve': n, 'nCells': cap}, sfc_input=sfc, diag_physics=diag,
                                     calendar=calendar, lai_allocated=lai)
    words = lambda a: np.asarray(a, dtype=np.float32).view(np.uint32)
    albedo = _monthly_oracle(host['albedo12m'][:, :n], m1, m2, w1, w2, span) / np.float32(100)
    albedo = np.where(land[:n] == 0, np.float32(0.08), albedo)
    assert np.array_equal(words(sfc['sfc_albbck'].get()[:n]), words(albedo))
    if gvf:
        assert np.array_equal(words(sfc['vegfra'].get()[:n]),
                              words(_monthly_oracle(host['greenfrac'][:, :n], m1, m2, w1, w2, span)))
        assert np.array_equal(sfc['shdmin'].get()[:n], host['greenfrac'][:, :n].min(axis=0))
        assert np.array_equal(sfc['shdmax'].get()[:n], host['greenfrac'][:, :n].max(axis=0))
    else:
        assert (sfc['vegfra'].get() == -1).all() and ('sfc_input', 'vegfra') not in changed
    if lai:
        assert np.array_equal(words(diag['lai'].get()[:n]),
                              words(_monthly_oracle(host['lai12m'][:, :n], m1, m2, w1, w2, span)))
    else:
        assert (diag['lai'].get() == -1).all()
    assert ((diag['feff'].get()[:n] != -1).all()) == dust
    # Owned cells only: the dummy/halo column keeps its words.
    assert sfc['sfc_albbck'].get()[n] == -1


def _door_arguments(**values):
    from types import SimpleNamespace
    base = dict(physics_suite=None, physics_namelist=None, physics=None, physics_mode=None,
                physics_correct_skip=None, physics_default_backend=None)
    base.update(values)
    return SimpleNamespace(**base)


def test_door_hrrrv5_takes_the_workflow_nine_soil_layers_unless_the_run_names_them(tmp_path):
    from woof.hex.mpasphys.forecast_v842 import native_route
    config, text = native_route(_door_arguments(physics_suite='hrrrv5'))
    assert config.selectors['land_surface'] == 'sf_ruc' and config.options['num_soil_layers'] == 9
    named, _ = native_route(_door_arguments(physics_suite='hrrrv5', physics=['num_soil_layers=6']))
    assert named.options['num_soil_layers'] == 6
    noah, _ = native_route(_door_arguments(physics_suite='hrrrv5', physics=['config_lsm_scheme=sf_noah']))
    assert noah.options['num_soil_layers'] == 4
    # A run that brings its own native namelist keeps the fork Registry's default.
    deck_file = tmp_path / 'namelist.atmosphere'
    deck_file.write_text("&physics\nconfig_physics_suite='hrrrv5'\n/\n")
    own, _ = native_route(_door_arguments(physics_namelist=deck_file))
    assert own.options['num_soil_layers'] == 4
    v842, _ = native_route(_door_arguments(physics_suite='convection_permitting'))
    assert v842.options['num_soil_layers'] == 4


def test_rrfs_row_writes_its_streams_with_the_fork_contract():
    """THE BREAKAGE: the writer bound v8.4.2's Registry, so hrrrv5 refused its own history fields and ran
    with history off. The row now names the fork's Registry, writer, per-file attributes and git_version."""
    from woof.hex.mpasphys.streams_output_v842 import output_definitions
    hrrrv5 = resolve_namelist(deck('hrrrv5'), default_backend='hex-cuda')
    rrfs = route_table.stream_contract(hrrrv5)
    assert (rrfs.registry.__name__, rrfs.writer.__name__, rrfs.git_version) == (
        'woof.hex.streams_rrfs', 'woof.hex.restart_rrfs', 'unknown')
    for name, dims in (('ng', ['nVertLevels', 'nCells', 'Time']), ('zs', ['nSoilLevels', 'nCells', 'Time']),
                       ('defc_a', ['maxEdges', 'nCells'])):
        assert rrfs.registry.field_definition(name)['dimensions'] == dims
    stream = type('S', (), dict(name='output', fields=('ng', 'zs'), options={'output_interval': '01:00:00'},
                                directions=('output',), filename='history.$Y.nc', input_interval='none',
                                output_interval='01:00:00', filename_interval='01:00:00'))()
    layout = type('L', (), dict(fields=[]))()
    written = output_definitions([stream], layout, {}, stream_type=rrfs.registry.Stream)['output']
    packages = {p for gate in rrfs.registry.field_definition('ng')['gates'] for p in gate.split(';')}
    assert isinstance(written, rrfs.registry.Stream) and written.fields(packages) == ('ng', 'zs')
    assert rrfs.stream_file_attributes(written) == {'output_interval': 60}
    v842 = route_table.stream_contract(type('C', (), {'table_key': 'mpasphys_v842'})())
    assert (v842.registry.__name__, v842.writer.__name__) == ('woof.hex.streams_v842', 'woof.hex.restart_v842')
    assert v842.stream_file_attributes(written) == {}
    assert route_table.stream_contract(None).registry is v842.registry
    assert load_table()['mpasphys_rrfs']['streams_parser'] == 'woof.hex.mpasphys.rrfs.stream_xml_rrfs:stream_tree'
    assert route_table.output_diagnostics_type(hrrrv5).__name__ == 'ForkOutputDiagnostics'


@pytest.mark.parametrize("changes", [
    ("config_gwdo_scheme=off",),
    ("config_microp_scheme=mp_nssl2m", "config_convection_scheme=cu_ntiedtke"),
    ("config_microp_scheme=mp_nssl2m", "config_convection_scheme=cu_grell_freitas_li"),
    ("config_microp_scheme=mp_nssl2m", "config_convection_scheme=cu_grell_freitas"),
    ("config_microp_scheme=mp_thompson",),
    ("config_microp_scheme=mp_thompson", "config_convection_scheme=cu_grell_freitas"),
    ("config_microp_scheme=mp_wsm6",), ("config_lsm_scheme=sf_noah",),
    ("config_convection_scheme=cu_kain_fritsch",), ("config_convection_scheme=cu_tiedtke",),
    ("config_microp_scheme=mp_kessler",),
    ("config_microp_scheme=mp_thompson_aerosols", "config_convection_scheme=cu_kain_fritsch"),
    ("config_pbl_scheme=bl_ysu",), ("config_pbl_scheme=bl_myj",),
    ("config_pbl_scheme=bl_ysu", "config_microp_scheme=mp_thompson", "config_convection_scheme=cu_kain_fritsch"),
    ("config_gwdo_scheme=bl_ysu_gwdo",), ("config_pbl_scheme=bl_ysu", "config_gwdo_scheme=bl_ysu_gwdo"),
    ("config_pbl_scheme=bl_mynn",), ("config_pbl_scheme=bl_ysu", "config_sfclayer_scheme=sf_monin_obukhov"),
    ("config_gwdo_scheme=bl_kim_gwdo",), ("config_pbl_scheme=bl_ysu", "config_gwdo_scheme=bl_kim_gwdo"),
    ("config_pbl_scheme=bl_mynn", "config_microp_scheme=mp_thompson", "config_convection_scheme=cu_grell_freitas")])
def test_hrrrv5_takes_one_scheme_at_a_time(changes):
    # Until 0.7.16 the row admitted whole selections only, so each of these was sent to a native MPAS library.
    from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal
    assert forecast_args_slot_refusal(["--physics-suite=hrrrv5", *(f"--physics={item}" for item in changes)],
                                      nominal_dx_m=3000.0) is None


@pytest.mark.parametrize("change", ["config_lsm_scheme=sf_noahmp"])
def test_hrrrv5_still_refuses_what_is_not_connected_by_name(change, monkeypatch):
    from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal
    monkeypatch.delenv("MPAS_NATIVE_LIBRARY", raising=False)     # a named native library takes the slot on the processor
    said = forecast_args_slot_refusal(["--physics-suite=hrrrv5", f"--physics={change}"], nominal_dx_m=3000.0)
    assert change.partition("=")[2] in said and "--physics config_" in said


def test_a_target_that_lists_schemes_admits_each_with_each(monkeypatch):
    monkeypatch.setattr(route_table, "resident_row", lambda config: {"targets": [
        {"microphysics": "a", "gwdo": "off"}, {"microphysics": ["a", "b"], "gwdo": ["off", "on"]}]})
    assert route_table.resident_targets(None) == (
        {"microphysics": "a", "gwdo": "off"}, {"microphysics": "a", "gwdo": "on"},
        {"microphysics": "b", "gwdo": "off"}, {"microphysics": "b", "gwdo": "on"})


@pytest.mark.parametrize("table_key", ["mpasphys_rrfs", "mpasphys_rrfs_44c0849"])
def test_another_boundary_layer_on_hrrrv5_takes_the_cloud_and_surface_layer_it_runs_with(table_key):
    # hrrrv5's cloud fraction and surface layer are MYNN's.  With YSU or MYJ the fork stops on them unless the namelist
    # names others, so --physics config_pbl_scheme=bl_ysu stopped on "fork cld_fraction_mynn requires a MYNN PBL".
    ysu = resolve_namelist(deck('hrrrv5', config_pbl_scheme="'bl_ysu'"), default_backend='hex-cuda', table_key=table_key)
    assert (ysu.selectors['cloudiness'], ysu.selectors['surface_layer']) == ('cld_fraction', 'sf_monin_obukhov_rev')
    myj = resolve_namelist(deck('hrrrv5', config_pbl_scheme="'bl_myj'"), default_backend='hex-cuda', table_key=table_key)
    assert (myj.selectors['cloudiness'], myj.selectors['surface_layer']) == ('cld_fraction', 'sf_myj')
    named = resolve_namelist(deck('hrrrv5', config_pbl_scheme="'bl_ysu'", config_radt_cld_scheme="'cld_incidence'",
                                  config_sfclayer_scheme="'sf_monin_obukhov'"), table_key=table_key)
    assert (named.selectors['cloudiness'], named.selectors['surface_layer']) == ('cld_incidence', 'sf_monin_obukhov')
    with pytest.raises(ValueError, match="name another cloud fraction"):
        resolve_namelist(deck('hrrrv5', config_pbl_scheme="'bl_ysu'", config_radt_cld_scheme="'cld_fraction_mynn'"),
                         table_key=table_key)
    with pytest.raises(ValueError, match="name config_sfclayer_scheme=sf_monin_obukhov_rev"):
        resolve_namelist(deck('hrrrv5', config_pbl_scheme="'bl_ysu'", config_sfclayer_scheme="'sf_mynnsfclay'"),
                         table_key=table_key)


def test_the_wind_maxima_under_an_echo_run_with_a_microphysics_that_makes_no_echo(monkeypatch):
    # Kessler has no radar reflectivity: hrrrv5 with mp_kessler stopped at its first diagnostics update.
    import sys
    from types import SimpleNamespace
    from woof.hex.mpasdiag import convective_rrfs as cr
    monkeypatch.setitem(sys.modules, "cupy", np)
    module = object.__new__(cr.ConvectiveDiagnosticsModule)
    m, d, p = {"zgrid": np.zeros((4, 3))}, {"uReconstructZonal": np.ones((3, 2)), "uReconstructMeridional": np.ones((3, 2)),
                                            "pressure_p": np.zeros((3, 2), np.float32)}, {}
    module.mesh, module.diag, module.physics = m, d, p
    module.pools = {"mesh": m, "diag": d, "diag_physics": p, "state": {}}
    module.driver = SimpleNamespace(update_mask=1 << cr.FIELDS.index("wind02_max"), n_solve=2)
    arrays = module._arrays()
    assert arrays["refl10cm"].shape == (3, 2) and (arrays["refl10cm"] == -35.0).all()
    assert arrays["uReconstructZonal"] is d["uReconstructZonal"]


def test_kain_fritsch_on_hrrrv5_ends_its_clouds_as_the_fork_does():
    # The fork's update_convection_step1 is MPAS-A's word for word.  The RRFS glue had no operation for it, so
    # Kain-Fritsch was refused on hrrrv5 (a column would have kept its tendencies and rain after its cloud ended).
    from types import SimpleNamespace
    from woof.hex.mpasphys.rrfs.resident_rrfs import ResidentPhysicsGlue
    words = {}

    class Pools(dict):
        def field(self, pool, name):
            return words.setdefault((pool, name), np.zeros(3, np.float32))

        def commit(self):
            words["committed"] = True

    glue = object.__new__(ResidentPhysicsGlue)
    glue.provider, glue.nlev, glue.ncells = Pools(scalar_state={"dt_dyn": 18.0}), 2, 3
    launched = []
    glue._launch = lambda name, source, args: launched.append((name, args))
    glue.convection_step1(SimpleNamespace(options={"config_convection_scheme": "cu_kain_fritsch"}))
    assert [name for name, _ in launched] == ["resident_kf_step1"] and words["committed"]
    assert launched[0][1][:3] == (2, 3, np.float32(18.0))
    assert launched[0][1][3] is words["tend_physics", "rthcuten"] and launched[0][1][-1] is words["diag_physics", "cutop"]
    launched.clear()
    glue.convection_step1(SimpleNamespace(options={"config_convection_scheme": "cu_ntiedtke"}))
    assert launched == []


@pytest.mark.parametrize("scheme", ["mp_thompson_aerosols", "mp_kessler"])
def test_hrrrv5_starts_kessler_and_aerosol_aware_thompson_as_the_fork_does(scheme):
    # Fork init_microphysics: Thompson's droplet numbers and, for the aerosol-aware form, its aerosol profiles;
    # nothing for Kessler.  Both reached the route's gap before.
    from types import SimpleNamespace
    from woof.hex.mpasphys.rrfs.framework_init_rrfs import FrameworkInitializationRRFS
    calls, written = [], {}
    target = SimpleNamespace(
        configs={"config_microp_scheme": scheme, "config_do_restart": False},
        session=SimpleNamespace(config=SimpleNamespace(table_key="mpasphys_rrfs_44c0849"), device_pools=None),
        dimensions={"nCellsSolve": 2},
        field=lambda pool, name: np.array([1, 0]) if name == "landmask" else np.zeros(2, np.float32),
        write=lambda pool, name, value, count: written.setdefault(name, value),
        initialize_thompson_aerosols=lambda: calls.append("aerosols"),
        _gap=calls.append)
    FrameworkInitializationRRFS.initialize_microphysics(target)
    if scheme == "mp_kessler":
        assert calls == [] and written == {}
    else:
        assert calls == ["aerosols"] and written["nt_c"].tolist() == [300e6, 100e6]


def test_myj_on_hrrrv5_starts_its_lowest_layer_as_the_fork_does():
    # MYJSFCINIT writes lowlyr = 1; the route left the Registry's 0, and hrrrv5 with bl_myj went unstable at step 1.
    from types import SimpleNamespace
    from woof.hex.mpasphys.rrfs.framework_init_rrfs import FrameworkInitializationRRFS
    for scheme, expected in (("sf_myj", {"lowlyr": (1, 5)}), ("sf_monin_obukhov_rev", {}), ("sf_mynnsfclay", {})):
        written = {}
        target = SimpleNamespace(configs={"config_sfclayer_scheme": scheme}, dimensions={"nCells": 5},
                                 write=lambda pool, name, value, count: written.setdefault(name, (int(value), count)))
        FrameworkInitializationRRFS.initialize_surface_layer(target)
        assert written == expected, scheme


def test_tempo_on_hrrrv5_reads_no_boundary_layer_cloud_under_ysu_or_myj():
    # qc_bl and cldfrac_bl are MYNN's alone; hrrrv5 with bl_ysu stopped at its first TEMPO call (KeyError).
    from types import SimpleNamespace
    from woof.hex.mpasphys.rrfs.tempo_v303 import _pbl_carriers

    class Pool(dict):
        def __getitem__(self, name):
            if name not in self:
                raise KeyError(f"diag_physics.{name}")
            return dict.__getitem__(self, name)

    mynn = Pool(qc_bl=np.full((2, 3), 1e-4, np.float32), cldfrac_bl=np.full((2, 3), 0.5, np.float32))
    stacked = _pbl_carriers(_Provider(np, mynn), {}, (2, 3))
    assert stacked.shape == (2, 2, 3) and stacked[0, 0, 0] == np.float32(1e-4) and stacked[1, 0, 0] == 0.5
    resource = {}
    none = _pbl_carriers(_Provider(np, Pool()), resource, (2, 3))
    assert none.shape == (2, 2, 3) and none.dtype == np.float32 and not none.any()
    assert _pbl_carriers(_Provider(np, Pool()), resource, (2, 3)) is none


class _Provider(dict):
    def __init__(self, cp, diag_physics):
        super().__init__(diag_physics=diag_physics)
        self.cp = cp


def test_kessler_on_hrrrv5_reads_graupel_as_the_fork_does(monkeypatch):
    # qg has index -1 under mp_kessler with MYNN; the fork reads it anyway, and the preparation stopped on it.
    from types import SimpleNamespace
    import woof.hex.cuda_physics_prep_v841 as prep
    from woof.hex.mpasphys.rrfs import glue_plan
    from woof.hex.mpasphys.rrfs.driver_rrfs import ResidentDriverPreparation
    from woof.hex.mpasphys.resident_v842 import _ABSENT_SPECIES

    class Plan:
        def __init__(self, name):
            self.copies = []
        def copy(self, dst, src):
            self.copies.append((dst, src))
        def fill(self, dst, value):
            pass
        def build(self):
            pass
        def __call__(self):
            for dst, src in self.copies:
                dst[...] = src

    monkeypatch.setattr(glue_plan, "CopyPlan", Plan)
    monkeypatch.setattr(prep, "_device_pointer_table", lambda cp, arrays: None)
    names = ("qv", "qc", "qr", "qi", "qs", "qnr")
    nz, nc = 2, 3
    scalars = np.arange(len(names) * nz * nc, dtype=np.float32).reshape(len(names), nz, nc)
    arrays = {}

    class Pools(dict):
        level = 0
        def field(self, pool, name):
            return scalars if name == "scalars" else arrays.setdefault((pool, name), np.zeros((nz + 1, nc), np.float32))
        def prepared(self, name):
            return arrays.setdefault(("prepared", name), np.zeros((nz + 1, nc), np.float32))
        def commit(self):
            pass

    glue = SimpleNamespace(provider=Pools(scalar_state={f"f_{n}": 0 for n in ("nc", "ni", "nifa", "nwfa")}),
                           cp=np, nlev=nz, ncells=nc, names=names,
                           cache=SimpleNamespace(raw_kernel=lambda *a, **k: None))
    launched = []
    glue._launch = lambda name, source, args: launched.append((name, source, args))
    call = SimpleNamespace(options={"config_microp_scheme": "mp_kessler", "config_pbl_scheme": "bl_mynnedmf"})
    prepared = ResidentDriverPreparation(glue, call)
    assert prepared.absent == [(5, "qg")]
    prepared.kernels, prepared.plan = [], lambda: None
    prepared._run_eager()
    assert [(name, source) for name, source, _ in launched] == [("resident_absent_species", _ABSENT_SPECIES)]
    args = launched[0][2]
    assert args[:3] == (nz, nc, len(names)) and args[3] is scalars
    mass = prepared.mass_args[6]
    assert np.shares_memory(args[4], mass[5]) and args[4].shape == (nz, nc) and (mass[:3] == scalars[:3]).all() and (mass[3:5] == scalars[3:5]).all()


def test_the_v842_thompson_and_wsm6_slots_run_the_forks_own_files():
    slot = load_table()["mpasphys_rrfs_44c0849"]["slots"]["microphysics"]
    assert slot["cuda_entries"]["mp_thompson"]["module"] == "thompson_v842"
    assert slot["cuda_entries"]["mp_wsm6"]["module"] == "wsm6_v842"
    assert slot["cuda_entries"]["mp_thompson_aerosols"]["module"] == "thompson_aero_v842"
    assert "byte-identical" in slot["source_identity"] and "mp_kessler runs MPAS-Model v8.4.2's" in slot["source_identity"]
    convection = load_table()["mpasphys_rrfs_44c0849"]["slots"]["convection"]
    assert {convection["cuda_entries"][name]["module"] for name in ("cu_kain_fritsch", "cu_tiedtke")} == {
        "kain_fritsch_v842", "tiedtke_v842"}


def test_every_scheme_of_the_row_declares_only_corrections_its_driver_takes():
    # The driver refuses the others when it registers the slot, which is after the start has been read.
    from woof.hex.mpasphys.rrfs.driver_rrfs import FORK_CORRECTIONS
    for name, slot in load_table()["mpasphys_rrfs_44c0849"]["slots"].items():
        for scheme, entry in (slot.get("cuda_entries") or {}).items():
            assert set(entry.get("corrections", ())) <= set(FORK_CORRECTIONS), (name, scheme)


def test_the_start_of_noah_on_hrrrv5_has_noahs_four_layers():
    from woof.hex.init_physics import init_selection
    ruc = init_selection("hrrrv5", None)
    noah = init_selection("hrrrv5", None, overrides=["config_lsm_scheme=sf_noah"])
    assert (ruc["land_surface"], ruc["producer"][1]["soil"]["n_soil_layers"]) == ("ruc", 9)
    assert (noah["land_surface"], noah["producer"][1]["soil"]["n_soil_layers"]) == ("noah", 4)
    assert init_selection("hrrrv5", "noah")["producer"][1]["soil"] == noah["producer"][1]["soil"]
    assert noah["producer"][1]["vertical"] == ruc["producer"][1]["vertical"]


@pytest.mark.parametrize("levels, land", [(9, "ruc"), (4, "noah"), (None, "ruc")])
def test_the_boundaries_read_the_soil_their_start_was_written_with(tmp_path, levels, land):
    import netCDF4
    from woof.hex.mpasphys.rrfs.cold_start_rrfs import producer_for_suite, producer_of_start
    path = tmp_path / "init.nc"
    with netCDF4.Dataset(path, "w") as data:
        data.createDimension("nCells", 2)
        if levels:
            data.createDimension("nSoilLevels", levels)
    assert producer_of_start(producer_for_suite("hrrrv5"), path)[1]["soil"]["land_surface"] == land
