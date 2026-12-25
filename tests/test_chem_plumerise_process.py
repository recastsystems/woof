"""Process declarations and table-driven frame bindings, with no device use."""
from types import SimpleNamespace
import numpy as np
import pytest
from woof.core import chem_plumerise as plume
from woof.core.chem_plumerise_cache import PlumeParameters


def context():
    row=SimpleNamespace(emissions=({'source':'reference-source','vertical':'plumerise'},))
    source=SimpleNamespace(variables={'power':{'process':plume.KEY,'input':'frp_inst'}})
    table=SimpleNamespace(rows_for=lambda key:(row,),sources={'reference-source':source})
    return SimpleNamespace(table=table,cfg=SimpleNamespace(),diag={},frames=None,clock=SimpleNamespace(curr_secs=36.))


def test_contract():
    assert plume.KEY=='plumerise.freitas'; assert plume.LEDGER=='emitted'
    assert {'rho','qv','z_at_w'}<=set(plume.REQUIRES)
    assert all(a.restart=='serialize' for a in plume.ALLOCATES)
    output=next(a for a in plume.ALLOCATES if a.output_name=='PLUME_TOP')
    assert output.shape=='2d' and output.units=='m'
    assert next(a for a in plume.ALLOCATES if a.name=='plume_k_min').dtype=='int32'
    assert len(plume.fire_group_properties())==4


def test_frame_roles_come_from_rows():
    ctx=context(); calls=[]; data=np.ones((2,3),dtype=np.float32)
    def at(source,field,time): calls.append((source,field,time)); return data
    ctx.frames=SimpleNamespace(at=at)
    assert plume.frame_inputs(ctx,'valid-hour')=={'frp_inst':data}
    assert calls==[('reference-source','power','valid-hour')]


def test_duplicate_frame_refusal():
    ctx=context();ctx.frames=SimpleNamespace(at=lambda *args:np.zeros((1,1),dtype=np.float32))
    ctx.table.sources['reference-source'].variables['duplicate']={'process':plume.KEY,'input':'frp_inst'}
    with pytest.raises(ValueError,match='double fire heating'): plume.frame_inputs(ctx,0)


def test_clock_gate_preserves_fields_without_device_use():
    ctx=context(); sentinel=object(); ctx.diag['plume_top']=sentinel
    plume.step(ctx,36.,3)
    assert ctx.diag['plume_top'] is sentinel


def test_a_partial_fresh_strip_needs_plumes_before_the_regular_cadence():
    written = np.array([[5, 5, 0], [5, 5, 0]], np.int32)
    assert plume.rebuilt_mid_run(written, ktau=200)
    assert not plume.rebuilt_mid_run(written, ktau=2)
    assert not plume.rebuilt_mid_run(np.full((2, 3), 5, np.int32), ktau=200)


def test_frp_uses_wrapper_end_step_clock(monkeypatch):
    # ktau*dt = 3600 s makes the call due on GSL's end-of-step clock while
    # the start-of-step curr_secs (3564 s) would not; with no fire inputs
    # the due call is refused by name rather than skipped.
    from woof.core import chem_fire
    monkeypatch.setattr(chem_fire, 'plume_inputs', lambda ctx, ktau, *dt: None)
    ctx=context();ctx.clock.curr_secs=3564.
    with pytest.raises(ValueError,match='fire_plume_inputs is not produced'):
        plume.step(ctx,36.,100)


class _Called(Exception):
    pass


def _numerics(monkeypatch, mode):
    from woof.core import regional_speed
    monkeypatch.setattr(regional_speed,'strict_requested',lambda environ=None: mode=='strict')


def _plume_calls(monkeypatch, steps, configured_dt, hours=6):
    """Elapsed seconds at the end of every step the plume ran on."""
    from woof.core import chem_fire

    def inputs(ctx, ktau, *dt):
        raise _Called
    monkeypatch.setattr(chem_fire, 'plume_inputs', inputs)
    ctx=context(); ctx.cfg.plumerisefire_frq=60
    elapsed=0.0; ends=[]
    for dt in steps:
        ctx.clock.curr_secs=elapsed
        ktau=int(round(elapsed/configured_dt))+1       # woof/core/chem_driver.py
        try:
            plume.step(ctx,dt,ktau)
        except _Called:
            ends.append(elapsed+dt)
        elapsed+=dt
        if elapsed>=hours*3600.0:
            break
    return ends


@pytest.mark.parametrize('dt',[20.0,15.0,12.0,14.0,54.0,22.0,100.0/3.0,20.0/9.0,17.3])
def test_the_plume_is_recomputed_every_hour_whatever_the_step(monkeypatch,dt):
    _numerics(monkeypatch,'fast')
    ends=_plume_calls(monkeypatch,iter(lambda:dt,None),dt)
    assert abs(ends[0]-2*dt)<1e-9                       # the run's second step
    for hour,end in enumerate(ends[1:],start=1):
        assert hour*3600.0-1e-3<=end<hour*3600.0+dt
    assert len(ends)==7


def test_the_plume_is_recomputed_every_hour_on_an_adaptive_step(monkeypatch):
    _numerics(monkeypatch,'fast')
    rng=np.random.default_rng(3)
    steps=np.concatenate([[12.0,12.6],rng.uniform(15.0,24.0,3000)])
    ends=_plume_calls(monkeypatch,(float(np.float32(x)) for x in steps),15.0)
    assert [int(e//3600) for e in ends]==[0,1,2,3,4,5,6]


def test_strict_numerics_keeps_gsls_own_plume_clock(monkeypatch):
    # rrfs_smoke_wrapper.F90:326: mod(int(ktau*dt), 3600) == 0.
    _numerics(monkeypatch,'strict')
    assert _plume_calls(monkeypatch,iter(lambda:20.0,None),20.0)==[40.0,*(3600.0*h for h in range(1,7))]
    assert _plume_calls(monkeypatch,iter(lambda:54.0,None),54.0)==[108.0,10800.0,21600.0]


@pytest.mark.parametrize('numerics,hour',[('fast',19),('strict',18)])
def test_the_plume_reads_the_fire_of_the_hour_it_serves(monkeypatch,numerics,hour):
    pytest.importorskip('cupy')
    from datetime import datetime, timezone
    from woof.core import chem_fire
    from woof import chem_emission_frames
    _numerics(monkeypatch,numerics)
    read=[]

    def planes(ctx,frames,source,field,frp,valid):
        read.append(valid); raise _Called
    monkeypatch.setattr(chem_fire,'trailing_planes',planes)
    monkeypatch.setattr(chem_fire,'start_carry',lambda ctx,ktau:False)
    frames=SimpleNamespace(reference_time=datetime(2025,7,30,12,tzinfo=timezone.utc))
    monkeypatch.setattr(chem_emission_frames,'frames_for_context',lambda ctx:frames)
    row=SimpleNamespace(emissions=({'source':'rave-3km','field':'PM25','vertical':'plumerise'},))
    source=SimpleNamespace(name='rave-3km',variables={'PM25':{'fire':{'frp':'FRP_MEAN'}}})
    ctx=SimpleNamespace(table=SimpleNamespace(rows_for=lambda key:(row,),sources={'rave-3km':source}),
                        cfg=SimpleNamespace(),diag={},state=SimpleNamespace(chem=SimpleNamespace()),
                        clock=SimpleNamespace(curr_secs=7*3600.0-20.0,ktau=1260))
    # The step from 18:59:40 to 19:00:00 is the plume call for 19 to 20 UTC.
    with pytest.raises(_Called):
        plume.step(ctx,20.0,1260)
    assert read[0].hour==hour


@pytest.mark.parametrize('posted,hour',[((18,19),19),((17,18),18),((16,17),None)])
def test_a_run_that_ends_with_the_newest_fire_hour_finishes(monkeypatch,posted,hour):
    pytest.importorskip('cupy')
    from datetime import datetime, timezone
    from woof.core import chem_fire
    from woof import chem_emission_frames
    _numerics(monkeypatch,'fast')
    monkeypatch.setattr(chem_fire,'start_carry',lambda ctx,ktau:False)

    def at(name,field,when):
        raise _Called(when.hour)
    frames=SimpleNamespace(reference_time=datetime(2025,7,30,12,tzinfo=timezone.utc),at=at,available_hours=lambda name,field:
                           tuple(datetime(2025,7,30,h,tzinfo=timezone.utc) for h in posted))
    monkeypatch.setattr(chem_emission_frames,'frames_for_context',lambda ctx:frames)
    row=SimpleNamespace(emissions=({'source':'rave-3km','field':'PM25','vertical':'plumerise'},))
    source=SimpleNamespace(name='rave-3km',variables={'PM25':{'fire':{'frp':'FRP_MEAN'}}})
    ctx=SimpleNamespace(table=SimpleNamespace(rows_for=lambda key:(row,),sources={'rave-3km':source}),
                        cfg=SimpleNamespace(fire_emission_mode='observed_hourly'),diag={},
                        state=SimpleNamespace(chem=SimpleNamespace()),clock=SimpleNamespace(curr_secs=7*3600.0-20.0,ktau=1260))
    # The step from 18:59:40 to 19:00:00 asks for 19 UTC, and takes 18 UTC where 19 is not posted yet.
    with pytest.raises(FileNotFoundError if hour is None else _Called) as caught:
        plume.step(ctx,20.0,1260)
    assert hour is None or caught.value.args==(hour,)


def test_landuse_arm_is_refused_without_its_fire_inputs():
    ctx=context();ctx.cfg.plume_fire_properties='landuse';ctx.cfg.stepfirepl=1
    with pytest.raises(ValueError,match='mean_fct, firesize'):
        plume.step(ctx,36.,1)


def test_mechanism_refusal():
    ctx=context();ctx.cfg.scale_fire_emiss=True
    with pytest.raises(ValueError,match='MOZART mechanism'): plume.init(ctx)


def test_parameter_refusals():
    with pytest.raises(ValueError,match='divide by zero'): PlumeParameters(alpha=0.)
    with pytest.raises(ValueError,match='suppress real fires'): PlumeParameters(frp_min=float('nan'))
