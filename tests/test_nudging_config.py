"""Configuration and namelist semantics without importing a CUDA runtime."""
import pytest
from woof.spectral_nudging.config import NudgingConfig, from_mapping
from woof.spectral_nudging.namelist import translate
from woof.namelist_import import _Section


def test_selection_is_root_only_unless_explicit():
    options = from_mapping({'mode':'spectral'}, (1,2,3))
    assert options.for_domain(1).mode == 'spectral'
    assert options.for_domain(2) is None
    assert from_mapping({'enabled':False}) is None
    with pytest.raises(ValueError,match='does not exist'):
        from_mapping({'domain':{'4':{'mode':'grid'}}}, (1,2))


def test_namelist_keeps_unspecified_nests_off_and_field_controls():
    section = _Section('fdda', {
        'grid_fdda':[2], 'guv':[.0003], 'gt':[.0001], 'gph':[.0002], 'gq':[0.],
        'xwavenum':[3], 'ywavenum':[2], 'gfdda_interval_m':[360], 'gfdda_end_h':[120],
        'if_no_pbl_nudging_uv':[1], 'if_zfac_t':[1], 'k_zfac_t':[8],
        'fgdt':[5.], 'fgdtzero':[1], 'if_ramping':[1], 'dtramp_min':[-60.],
    }, 'test')
    row = translate(section,(1,2),lambda *args:None)
    assert set(row['domain']) == {'1'}
    config = from_mapping(row,(1,2)).for_domain(1)
    assert config.convention == 'wrf'
    assert config.coefficient('geopotential') == .0002
    assert config.k_zfac_t == 8 and config.if_no_pbl_nudging_t == 0
    assert config.cadence_steps(45.) == 7
    assert config.dtramp_min == -60.


def test_grid_nudging_and_independent_domain_selection():
    row = translate(_Section('fdda',{'grid_fdda':[0,1], 'guv':[0.,.0003],
        'gfdda_interval_m':[360,60], 'gfdda_end_h':[24,24]}, 'test'),(1,2),lambda *args:None)
    options = from_mapping(row,(1,2))
    assert options.for_domain(1) is None
    assert options.for_domain(2).mode == 'grid'
    assert options.for_domain(2).coefficient('geopotential') == 0.


@pytest.mark.parametrize('row', [{'guv':-1.}, {'gq':float('nan')}, {'fgdt':-1.},
    {'fgdtzero':2}, {'gfdda_interval_m':0.}, {'dk_zfac_t':0}])
def test_invalid_science_controls_refuse(row):
    with pytest.raises(ValueError):
        NudgingConfig(**row)


@pytest.mark.parametrize('row', [
    dict(mode='grid', convention='wrf', guv=.05, gt=.05, gq=.05),            # 2.25 per step (NaN at step 13)
    dict(mode='grid', convention='wrf', guv=.03, gt=.03, gq=.03),            # 1.35 per step (NaN at step 572)
    dict(mode='grid', convention='wrf', guv=6e-4, gt=6e-4, gq=6e-4, fgdt=60.),  # 80 steps held: 2.16 (NaN at step 956)
    dict(mode='spectral', convention='wrf', gt=3e-4, gph=6e-4, fgdt=60.),
    dict(mode='grid', convention='wrf', guv=5e-4, gt=5e-4, gq=5e-4, fgdt=60.),  # 1.8 held: shredded 10 m wind
    dict(mode='grid', convention='wrf', guv=3e-4, gt=3e-4, fgdt=60.),        # 1.08 held: overshoots
    dict(mode='spectral', relaxation_seconds=30.),                           # 1.5 per step
    dict(mode='grid', convention='wrf', guv=0., gt=0., gq=0., grid_sfdda=1, sgfdda_interval_m=180.,
         rinblw=250., gt_sfc=.05),
])
def test_step_strength_refuses_settings_that_cannot_be_stable(row):
    config = NudgingConfig(enabled=True, **row)
    with pytest.raises(ValueError, match='NUDGING_STEP_STRENGTH.*safe range.*<= 1'):
        config.check_step(45., where='d01')


@pytest.mark.parametrize('row', [dict(mode='spectral'), dict(mode='grid', convention='wrf', guv=3e-4, gt=3e-4, gq=3e-4),
                                 dict(mode='grid', convention='wrf', guv=.02, gt=.02),
                                 dict(mode='spectral', relaxation_seconds=45.),
                                 dict(mode='grid', convention='wrf', guv=3e-4, gt=3e-4, fgdt=30.)])  # 0.54 held
def test_step_strength_admits_settings_that_do_not_overshoot(row):
    NudgingConfig(enabled=True, **row).check_step(45., where='d01')


def test_step_strength_counts_fgdtzero_hold_as_kernel_applies_it():
    # fgdtzero=1 clears the held tendency after each regular refresh; only the
    # step-1 call is held, until step N, so N - 1 steps (kernels.cu relax).
    row = dict(mode='grid', convention='wrf', guv=3e-4, gt=3e-4, fgdt=60.)
    assert NudgingConfig(enabled=True, **row).held_steps(45.) == 80
    zeroed = NudgingConfig(enabled=True, fgdtzero=1, **row)
    assert zeroed.held_steps(45.) == 79
    assert zeroed.step_strength(45.)[0] == pytest.approx(3e-4 * 45. * 79)
    assert NudgingConfig(enabled=True, fgdtzero=1, mode='spectral').held_steps(45.) == 1


def test_every_door_refuses_overshooting_coefficients_at_load(tmp_path):
    from tests.test_namelist_import import _import_with
    with pytest.raises(Exception, match='NUDGING_STEP_STRENGTH'):
        _import_with(tmp_path, extra_input='''&fdda
 grid_fdda = 1, 0,
 gfdda_interval_m = 360,
 gfdda_end_h = 24,
 guv = 0.05,
 gt = 0.05,
/
''')


def test_off_does_not_read_fields_or_import_cuda():
    from woof.spectral_nudging import build_nudger
    assert build_nudger(NudgingConfig(), None) is None


@pytest.mark.parametrize('mode',[1,2])
def test_complete_namelist_import_retains_controls(tmp_path,mode):
    import tomllib
    from tests.test_namelist_import import _import_with
    from woof.experiment import build_experiment
    text,report = _import_with(tmp_path,extra_input=f'''&fdda
 grid_fdda = {mode}, 0,
 gfdda_interval_m = 360,
 gfdda_end_h = 24,
 guv = 0.0003,
 gt = 0.0003,
 gph = 0.0003,
 xwavenum = 1,
 ywavenum = 1,
/
''')
    exp = build_experiment(tomllib.loads(text),'nudging test')
    assert exp.nudging.for_domain(1).mode == ('grid' if mode == 1 else 'spectral')
    assert exp.nudging.for_domain(2) is None
    assert ('fdda','guv') in {(r.section,r.key) for r in report.translated}


def test_default_source_preparation_is_inert():
    from woof.spectral_nudging.cli import source_preparation
    from types import SimpleNamespace
    assert source_preparation(SimpleNamespace(),None,{}) is None


def test_source_preparation_keeps_suite_opt_in():
    from woof.source_cli import _parser, _era5_command
    base = _parser().parse_args(['--source','era5'])
    assert '--experiment-config-suite' not in _era5_command(base)
    selected = _parser().parse_args(['--source','era5','--experiment-config-suite'])
    assert '--experiment-config-suite' in _era5_command(selected)


def test_changed_request_gets_an_owned_download_directory(tmp_path):
    from types import SimpleNamespace
    from woof.spectral_nudging.cli import preparation_data_directory
    args=SimpleNamespace(data_dir=None)
    raw={'fetch':{'source':'era5','cycle':'2023-07-01T00','hours':24,
        'area':'30,-105,40,-95','out':'data','era5_provider':'arco','cadence':6}}
    first=preparation_data_directory(args,raw,tmp_path)
    first.mkdir(parents=True);(first/'prior-data').write_bytes(b'preserve me')
    raw['fetch']['hours']=48
    second=preparation_data_directory(args,raw,tmp_path)
    assert first!=second and first.parent==second.parent
    assert (first/'prior-data').read_bytes()==b'preserve me'
    args.data_dir=tmp_path/'explicit'
    assert preparation_data_directory(args,raw,tmp_path)==args.data_dir


def test_local_forcing_preparation_keeps_inputs_and_cadence(monkeypatch,tmp_path):
    from copy import deepcopy
    from types import SimpleNamespace
    from woof import case_data,era5_preparation
    source=tmp_path/'source'/'experiment.toml'
    forcing=tmp_path/'analysis.nc'
    monkeypatch.setattr(case_data,'load_case_data',lambda path: (
        SimpleNamespace(forcing=(forcing,)) if path==source else None))
    raw={'case_data':{'forcing':['../analysis.nc'],'vtable':'Vtable',
        'forcing_interval_s':3600.,'sfcp_to_sfcp':False}}
    before=deepcopy(raw)
    target=tmp_path/'prepared'/'source.toml'
    era5_preparation.configure_member(raw,target=target,original=source)
    assert raw['case_data']['forcing']==[str(forcing)]
    assert raw['case_data']['forcing_interval_s']==before['case_data']['forcing_interval_s']
    assert raw['case_data']['sfcp_to_sfcp'] is False
    assert raw['case_data']['vtable']==str(source.parent/'Vtable')
    assert raw['case_data']['wps_namelist']==str(target.with_suffix('.namelist.wps'))
    assert 'fetch' not in raw


def test_local_analysis_preparation_needs_no_download_request(tmp_path):
    from types import SimpleNamespace
    from woof.spectral_nudging.cli import preparation_data_directory
    args=SimpleNamespace(data_dir=None)
    raw={'case_data':{'forcing':['analysis.nc']},'nudging':{'mode':'grid'}}
    assert preparation_data_directory(args,raw,tmp_path)==tmp_path/'source-inputs'


def test_prepared_root_selection_preserves_explicit_nest_override(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from woof import experiment,go_cli
    from woof.spectral_nudging.cli import at_flag
    options=from_mapping({'mode':'spectral','domain':{'2':{'mode':'grid'}}},(1,2))
    monkeypatch.setattr(experiment,'load_experiment',lambda _:SimpleNamespace(nudging=options,root=SimpleNamespace(grid_id=1)))
    monkeypatch.setattr(go_cli,'_prepared_launch',lambda _:True)
    config=tmp_path/'experiment.toml';payload={}
    assert at_flag(SimpleNamespace(nudging='spectral'),config,payload)==(config,payload)


def test_native_root_authority_keeps_only_its_domain_nudging(tmp_path):
    import copy
    from tests.test_hrrr_configured_physics import _native_tables
    from woof.experiment import build_experiment
    from woof.experiment_document import render_experiment_document
    from woof.hrrr_configuration import resolve_root_experiment
    from woof.hrrr_route_inputs import render_namelist_input
    from woof.hrrr_prepared_bundle import render_wps_namelist
    from tools.prepare_hrrr_wrf import _chains
    from types import SimpleNamespace
    raw,target=_native_tables();child=copy.deepcopy(raw['domain'][0])
    child.update(grid_id=2,parent_id=1,i_parent_start=12,j_parent_start=12,
        parent_grid_ratio=3,parent_time_step_ratio=3,nx=30,ny=30,
        dx=target.dx_m/3,dy=target.dx_m/3,specified=False,nested=True)
    child.pop('time_step',None)
    child.pop('time_step_fract_num',None)
    child.pop('time_step_fract_den',None)
    child.pop('clock_dt',None)
    child.pop('dt',None)
    raw['domain'].append(child)
    raw['nudging']={'mode':'spectral','domain':{'2':{'mode':'grid','convention':'wrf'}}}
    full=build_experiment(raw,'native nudging authority')
    config=tmp_path/'experiment.toml';config.write_text(render_experiment_document(raw))
    namelist=tmp_path/'namelist.input';namelist.write_text(render_namelist_input(full))
    wps=tmp_path/'namelist.wps';wps.write_text(render_wps_namelist(full))
    root,table=resolve_root_experiment(target=target,vertical=full.vertical,
        namelist_input=namelist,start_time=full.start_time,run_seconds=full.run_seconds,
        experiment_config=config,wps_namelist=wps)
    assert len(root.domains)==1
    assert root.nudging.for_domain(1).mode=='spectral'
    assert root.nudging.for_domain(2) is None
    assert not _chains(SimpleNamespace(experiment_config=config))


def _ranked_era5_config(tmp_path):
    """A two-domain ERA5 tree split across two cards, as woof domain writes it."""
    from tests.test_streaming import _raw_nested_experiment
    from woof.toml_document import emit_experiment_toml
    raw = _raw_nested_experiment()
    # The fixture's four levels hold no column physics, and a real-data file that names none runs the default
    # suite (998c6f4587), which needs 12.  0 is a choice: the plan, not the physics, is what these tests read.
    raw['shared'].update(mp_physics=0, ra_lw_physics=0, ra_sw_physics=0, sf_sfclay_physics=0,
                         sf_surface_physics=0, bl_pbl_physics=0, cu_physics=0)
    raw['fetch'] = {'source': 'era5', 'cycle': '2025-07-15T12', 'hours': 3,
                    'area': '30,-95,45,-75', 'out': 'data',
                    'era5_provider': 'arco', 'cadence': 1}
    raw['devices'] = {'count': 2, 'ids': [0, 1], 'domains': [2]}
    config = tmp_path / 'ranked.toml'
    config.write_text(emit_experiment_toml(raw))
    return config, raw


def test_dry_run_of_a_source_prepared_launch_fetches_and_writes_nothing(
        monkeypatch, tmp_path, capsys):
    """``woof go CONFIG --dry-run`` on a ranked or nudged config.

    Such a config takes the source owner's preparation before go's own
    dry-run branch, so the dry run fetched and prepared: 2,777.1 MB of
    ERA5 on a two-card Kentucky tree.  Now it prints the plan and stops.
    """
    import socket
    from types import SimpleNamespace
    from woof import era5_preparation, go_cli
    from woof.spectral_nudging.cli import source_preparation

    def no_network(*_args, **_kwargs):
        raise AssertionError('a dry run opened a network connection')

    def no_preparation(*_args, **_kwargs):
        raise AssertionError('a dry run prepared the source')

    gates = []
    monkeypatch.setattr(socket.socket, 'connect', no_network)
    monkeypatch.setattr(era5_preparation, 'prepare', no_preparation)
    monkeypatch.setattr(go_cli, 'geography_refusal', lambda *_a, **_k: None)
    monkeypatch.setattr(go_cli, 'memory_gate', lambda plan, **_k: gates.append(plan) or {
        'verdict': 'go: memory -- ADMITTED (test)', 'refuse': False})
    config, payload = _ranked_era5_config(tmp_path)
    outdir = tmp_path / 'out'
    args = SimpleNamespace(dry_run=True, outdir=outdir, geog_root=tmp_path,
                           data_dir=None, nudging=None, prepare_only=False,
                           prepared_root=None, restart=None,
                           render_products=None, no_memory_gate=False)
    assert source_preparation(args, config, payload) == 0
    printed = capsys.readouterr().out
    assert 'era5, 2 domain(s); fetch -> prepare source analyses -> forecast' in printed
    assert 'nothing was fetched, prepared or written' in printed
    assert 'ADMITTED (test)' in printed and len(gates) == 1
    assert not outdir.exists()
    assert args.prepared_root is None


def test_dry_run_of_a_source_prepared_launch_keeps_the_memory_refusal(
        monkeypatch, tmp_path):
    """A split the card cannot hold is refused by the dry run, as go's own is."""
    import socket
    from types import SimpleNamespace
    from woof import era5_preparation, go_cli
    from woof.spectral_nudging.cli import source_preparation

    def no_network(*_args, **_kwargs):
        raise AssertionError('a dry run opened a network connection')

    def no_preparation(*_args, **_kwargs):
        raise AssertionError('a dry run prepared the source')

    monkeypatch.setattr(socket.socket, 'connect', no_network)
    monkeypatch.setattr(era5_preparation, 'prepare', no_preparation)
    monkeypatch.setattr(go_cli, 'geography_refusal', lambda *_a, **_k: None)
    monkeypatch.setattr(go_cli, 'memory_gate', lambda plan, **_k: {
        'verdict': 'go: memory -- REFUSED (test)', 'refuse': True})
    monkeypatch.setattr(go_cli, 'memory_refusal_text', lambda gate: 'refused (test)')
    config, payload = _ranked_era5_config(tmp_path)
    args = SimpleNamespace(dry_run=True, outdir=tmp_path / 'out', geog_root=tmp_path,
                           data_dir=None, nudging=None, prepare_only=False,
                           prepared_root=None, restart=None,
                           render_products='none', no_memory_gate=False)
    with pytest.raises(go_cli.GoRefusal, match='refused \\(test\\)'):
        source_preparation(args, config, payload)
    assert not (tmp_path / 'out').exists()


def test_wrf_spellings_in_a_nudging_table_are_read_not_a_traceback():
    # Breakage: `[nudging] grid_fdda = 1` (WRF's own name) stopped `woof check`
    # with "TypeError: NudgingConfig.__init__() got an unexpected keyword argument".
    grid = from_mapping({'grid_fdda': 1, 'guv': 3e-4, 'gt': 3e-4, 'gq': 0.}).for_domain(1)
    assert (grid.mode, grid.convention, grid.enabled) == ('grid', 'wrf', True)
    spectral = from_mapping({'grid_fdda': 2, 'xwavenum': 4, 'ywavenum': 3}).for_domain(1)
    assert (spectral.mode, spectral.convention, spectral.cutoff_x, spectral.cutoff_y) == ('spectral', 'wrf', 4, 3)
    assert from_mapping({'grid_fdda': 0, 'guv': 3e-4}) is None
    nest = from_mapping({'enabled': False, 'domain': {'2': {'grid_fdda': 1}}}, (1, 2))
    assert nest.for_domain(1) is None and nest.for_domain(2).mode == 'grid'


@pytest.mark.parametrize('row,named', [
    ({'gird_fdda': 1}, "'gird_fdda' (did you mean 'grid_fdda'?)"),
    ({'mode': 'grid', 'relaxation_second': 50.}, "'relaxation_second' (did you mean 'relaxation_seconds'?)"),
    ({'domain': {'1': {'guvv': 1e-4}}}, "[nudging.domain.1] does not have a key 'guvv'"),
])
def test_an_unknown_nudging_key_is_a_sentence_naming_it(row, named):
    with pytest.raises(ValueError) as caught:
        from_mapping(row, (1,))
    assert 'does not have a key' in str(caught.value) and named in str(caught.value)


@pytest.mark.parametrize('row', [{'grid_fdda': 1, 'mode': 'spectral'}, {'grid_fdda': 3},
                                 {'grid_fdda': 0, 'enabled': True}, {'xwavenum': 3, 'cutoff_x': 4}])
def test_contradictory_wrf_spellings_refuse(row):
    with pytest.raises(ValueError):
        from_mapping(row)
