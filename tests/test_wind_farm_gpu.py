"""Fitch conservation and sparse GPU equivalence; run inside a GPU lease."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
import cupy as cp
from woof.core.wind_farm import WindFarm

def demo_table():
    return dict(schema="gpuwm-wind-farm.v1", types={"example":dict(curve=[[0,.8,.4],[30,.8,.4]])},
        turbines=[dict(id="first",type="example",grid_x=8.,grid_y=8.,hub_height_m=100.,rotor_diameter_m=120.),
                  dict(id="second",type="example",grid_x=14.,grid_y=8.,hub_height_m=100.,rotor_diameter_m=120.)])

def setup(tmp_path, scheme='fitch', *, turbines=1, dz=10, km=2):
    data=demo_table();data['turbines']=data['turbines'][:turbines]
    # Constant coefficients make the integrated energy budget independent of interpolation.
    data['types']['example']['curve']=[[0,.8,.4,12,0],[30,.8,.4,12,0]]
    path=tmp_path/'turbines.json';path.write_text(json.dumps(data))
    cfg=SimpleNamespace(wind_farm_table=path,wind_farm_scheme=scheme,dx=100.,dy=100.,dt=.1)
    shape=(40,24,24);farm=WindFarm(cfg,shape)
    zi=cp.broadcast_to(cp.arange(41,dtype=cp.float32)[:,None,None]*dz,(41,24,24)).copy()
    atmosphere=dict(z_interface=zi,u=cp.full(shape,8,cp.float32),v=cp.zeros(shape,cp.float32),rho=cp.full(shape,1.2,cp.float32))
    fields=dict(qke=cp.ones(shape,cp.float32),qke_adv=cp.ones(shape,cp.float32),exch_m=cp.full(shape,km,cp.float32))
    rates=dict(du=cp.zeros(shape,cp.float32),dv=cp.zeros(shape,cp.float32))
    return farm,cfg,atmosphere,fields,rates

def test_integrated_fitch_energy_and_retained_tke(tmp_path):
    farm,cfg,a,f,r=setup(tmp_path)
    farm.apply_mynn(a,f,r)
    force=float(cp.sum(r['du']).get())*100**2*10
    expected=-.5*.8*8**2*np.pi*60**2
    assert force==pytest.approx(expected,rel=2e-6)
    assert float(cp.sum(farm.tke_rate).get())*100**2*10==pytest.approx(.5*.25*(.8-.4)*8**3*np.pi*60**2,rel=2e-6)
    cp.testing.assert_array_equal(f['qke'],f['qke_adv'])
    cp.testing.assert_allclose(f['qke']-1,2*cfg.dt*farm.tke_rate,atol=6e-8,rtol=1e-5)
    cp.testing.assert_array_equal(r['dv'],0)

def test_parked_turbine_inert(tmp_path):
    farm,cfg,a,f,r=setup(tmp_path)
    farm.turbines[:,4]=0
    farm.apply_mynn(a,f,r)
    cp.testing.assert_array_equal(r['du'],0)
    cp.testing.assert_array_equal(f['qke'],1)


def test_changed_step_integrates_tke_for_actual_elapsed_time(tmp_path):
    farm,cfg,a,f,r=setup(tmp_path)
    farm.apply_mynn(a,f,r,step_seconds=.1)
    farm.apply_mynn(a,f,r,step_seconds=.2)
    cp.testing.assert_allclose(f['qke']-1, 2*.3*farm.tke_rate, rtol=1e-5, atol=1e-7)
    cp.testing.assert_array_equal(f['qke'],f['qke_adv'])


def test_voronoi_area_sets_turbine_density(tmp_path):
    from woof.core.wind_farm import attach_voronoi_wind_farm
    data=demo_table()
    for row,lon in zip(data['turbines'],(-.01,.01)):
        row.pop('grid_x');row.pop('grid_y')
        row.update(latitude=0.,longitude=lon)
    path=tmp_path/'cells.json';path.write_text(json.dumps(data))
    cfg=SimpleNamespace(wind_farm_table=str(path),dt=.1)
    zi=cp.broadcast_to(cp.arange(41,dtype=cp.float32)[:,None]*10,(41,3)).copy()
    farm=attach_voronoi_wind_farm(cfg,latitude=cp.zeros(3,cp.float32),
        longitude=cp.deg2rad(cp.asarray([-.01,.01,120.],dtype=cp.float32)),
        area=cp.asarray([10000.,20000.,10000.],dtype=cp.float32),z_interface=zi)
    atmosphere=dict(z_interface=zi,u=cp.full((40,3),8,cp.float32),
                    v=cp.zeros((40,3),cp.float32),rho=cp.full((40,3),1.2,cp.float32))
    fields=dict(qke=cp.ones((40,3),cp.float32),qke_adv=cp.ones((40,3),cp.float32))
    rates=dict(du=cp.zeros((40,3),cp.float32),dv=cp.zeros((40,3),cp.float32))
    farm.apply_mynn(atmosphere,fields,rates)
    cp.testing.assert_allclose(rates['du'][:,0],2*rates['du'][:,1],rtol=2e-6)
    cp.testing.assert_array_equal(rates['du'][:,2],0)
    outputs=farm.history_fields()
    cp.testing.assert_allclose(outputs['FARM_POWER'].sum(),outputs['TURBINE_POWER'].sum())

def test_sparse_matches_original_with_shear_and_shared_column(tmp_path):
    farm,cfg,a,f,r=setup(tmp_path,turbines=2)
    # Two turbines share a grid cell: exercise block accumulation, with veer.
    data=farm.data
    data['turbines'][1].update(grid_x=8.,grid_y=8.)
    cfg.wind_farm_table.write_text(json.dumps(data))
    farm=WindFarm(cfg,farm.shape)
    z=cp.arange(40,dtype=cp.float32)[:,None,None]
    a['u'][:]=3+.2*z
    a['v'][:]=1+.04*z
    legacy=WindFarm(cfg,farm.shape);legacy.sparse=False
    f2={k:v.copy() for k,v in f.items()};r2={k:v.copy() for k,v in r.items()}
    farm.apply_mynn(a,f,r);legacy.apply_mynn(a,f2,r2)
    for name in r:cp.testing.assert_allclose(r[name],r2[name],rtol=3e-6,atol=1e-9)
    for name in ('qke','qke_adv'):cp.testing.assert_allclose(f[name],f2[name],rtol=3e-6)
    cp.testing.assert_allclose(farm.tke_rate,legacy.tke_rate,rtol=3e-6,atol=1e-9)

def test_geographic_inventory_accepts_host_grid_arrays(tmp_path):
    from woof.core.wind_farm import attach_wind_farm
    data=demo_table();data['turbines']=data['turbines'][:1]
    row=data['turbines'][0]
    row.pop('grid_x');row.pop('grid_y')
    row.update(latitude=35.08,longitude=-97.92)
    path=tmp_path/'geographic.json';path.write_text(json.dumps(data))
    cfg=SimpleNamespace(wind_farm_table=str(path),wind_farm_scheme='auto',
        wind_farm_max_dx_m=3000.,dx=1000.,dy=1000.,dt=5.,
        bl_pbl_physics=5,bl_mynn_tkeadvect=True,bldt=0)
    lat=np.broadcast_to((35.+np.arange(24)*.01)[:,None],(24,24)).copy()
    lon=np.broadcast_to((-98.+np.arange(24)*.01)[None,:],(24,24)).copy()
    farm,receipt=attach_wind_farm(cfg,(40,24,24),latitude=lat,longitude=lon,
        msf=np.ones((24,24),np.float32))
    assert receipt['enabled'] and receipt['turbine_count']==1
    assert int(farm.col[0].get())==8*24+8


@pytest.mark.parametrize("advect", [False, True])
def test_whole_mynn_sparse_coupling(tmp_path, monkeypatch, advect):
    from test_mynn_mixscalars_inert_gpu import _config, _run
    import woof.core.physics as physics
    from woof.netcdf_bridge import open_dataset
    data=demo_table();data['turbines']=data['turbines'][:1]
    data['turbines'][0].update(grid_x=3.,grid_y=3.)
    path=tmp_path/'table.json';path.write_text(json.dumps(data))
    captured=[]
    original=physics.initialize_physics
    def initialize(*a,**kw):
        driver=original(*a,**kw)
        assert bool(cp.all(driver.wind_farm.hub[:,2] > 0))
        assert float(driver.wind_farm.hub[:,7].sum().get()) > 0
        cp.testing.assert_array_equal(driver.wind_farm.tke_rate, 0)
        captured.append(driver)
        return driver
    monkeypatch.setattr(physics,'initialize_physics',initialize)
    arrays,_=_run(_config(wind_farm_scheme='fitch',wind_farm_table=str(path),bl_mynn_tkeadvect=advect))
    farm=captured[0].wind_farm
    assert farm.cost.calls==0
    assert farm.sparse
    assert farm.receipt()['cost'] is None
    assert np.isfinite(arrays['u']).all()
    if advect:
        assert np.isfinite(arrays['qke_adv']).all()
    else:
        assert 'qke_adv' not in arrays
        assert bool(cp.all(cp.isfinite(captured[0].fields['qke'])))
    assert float(farm.tke_rate.sum().get())>0
    assert farm.replay is None


def test_pitching_toward_feather_unloads_the_actuator_disk(tmp_path):
    """THE BREAKAGE THIS PREVENTS: pitch was added to the angle of attack, so a machine above its rated wind pushed on the
    air harder with every degree of pitch: the NREL 5 MW rotor (Jonkman et al. 2009, NREL/TP-500-38060) took 1,028 kN at
    15 m/s and 1,114 kN at 25 m/s.  Blade element momentum theory with this blade and polar gives 416 and 251 kN, and the
    rotor's rated 5.3 MW at each pitch below, which it does only when pitch lowers the angle of attack."""
    stations = [(2.8667, 13.308, 3.542), (8.3333, 13.308, 4.167), (15.85, 11.48, 4.652), (24.05, 9.011, 4.249), (32.25, 6.544, 3.748),
                (40.45, 4.188, 3.256), (48.65, 2.319, 2.764), (56.1667, .863, 2.313), (61.6333, .106, 1.419)]
    angle = np.arange(-180., 181.)
    lift = np.where(abs(angle) < 25, np.clip(.11*(angle+4), -1., 1.4), 1.1*np.sin(2*np.deg2rad(angle)))
    drag = np.where(abs(angle) < 12, .008+2.5e-5*angle**2, 1.3*np.sin(np.deg2rad(angle))**2+.02)
    def thrust(wind, pitch):
        data = demo_table(); data['turbines'] = [dict(data['turbines'][0], grid_x=12., grid_y=12., hub_height_m=90., rotor_diameter_m=126.)]
        data['types']['example'] = dict(curve=[[0, .8, .4, 12.1, pitch], [30, .8, .4, 12.1, pitch]], blades=3,
            blade=[[x/63, chord, twist, 0] for x, twist, chord in stations], polars=[np.stack((angle, lift, drag), 1).tolist()])
        path = tmp_path/'disk.json'; path.write_text(json.dumps(data)); shape = (40, 24, 24)
        farm = WindFarm(SimpleNamespace(wind_farm_table=path, wind_farm_scheme='gad', dx=15., dy=15., dt=.1), shape)
        zi = cp.broadcast_to(cp.arange(41, dtype=cp.float32)[:, None, None]*5, (41, 24, 24)).copy()
        a = dict(z_interface=zi, u=cp.full(shape, wind, cp.float32), v=cp.zeros(shape, cp.float32), rho=cp.ones(shape, cp.float32))
        farm.sample(a, {}); i32, f32 = np.int32, np.float32
        farm.launch('wind_gad', 40*576, (i32(576), i32(40), i32(24), farm.dx, farm.dy, f32(15.), farm.ptr, farm.members, farm.turbines,
            farm.meta, farm.curves, farm.blades, farm.polars, farm.pm, farm.hub, zi, a['u'], a['v'], f32(1e-6), i32(100),
            farm.du, farm.dv, farm.dw, farm.failures))
        assert int(farm.failures.sum()) == 0
        return -float(cp.sum(farm.du, dtype=cp.float64))*15*15*5*1.225e-3
    # wind, the rotor's own pitch there, thrust by blade element momentum theory (kN)
    for wind, pitch, expected in ((15., 10.45, 416.), (20., 17.47, 318.), (25., 23.47, 251.)):
        held = thrust(wind, pitch)
        assert held == pytest.approx(expected, rel=.25) and held < .6*thrust(wind, 0.)


def test_a_waked_jensen_rotor_takes_the_thrust_of_its_own_wind(tmp_path):
    """THE BREAKAGE THIS PREVENTS: the drag of a machine in a wake scaled the wind speed to the wake but not the wind
    vector, so a rotor at 0.82 of the free wind took 1.21 times its thrust and 1.47 times the energy its power and
    turbulence account for."""
    data = demo_table(); data['types']['example']['curve'] = [[0, .8, .45, 12, 0], [30, .8, .45, 12, 0]]
    data['options'] = dict(direction_std_deg=0., jensen_superposition='m2', tke_factor=1.)
    data['turbines'][1].update(grid_x=9.); path = tmp_path/'wake.json'; path.write_text(json.dumps(data)); shape = (40, 24, 24)
    farm = WindFarm(SimpleNamespace(wind_farm_table=path, wind_farm_scheme='jensen', dx=600., dy=600., dt=.1), shape)
    _, _, a, f, r = setup(tmp_path); farm.apply_mynn(a, f, r)
    waked = 8*(1-(1-np.sqrt(.2))/(1+.05*600/60)**2)
    assert float(farm.hub[1, 2]) == 8 and float(farm.wake[1, 3]) == pytest.approx(waked, rel=1e-5)
    force = -cp.asnumpy(r['du'].astype(cp.float64).sum((0, 1)))*600**2*10
    for x, wind in ((8, 8.), (9, waked)):
        assert force[x] == pytest.approx(.5*.8*wind**2*np.pi*60**2, rel=1e-5)
        # The energy that leaves the rotor's own wind is its power and its turbulence.
        turbulence = float(farm.tke_rate[:, :, x].sum())*600**2*10
        assert force[x]*wind == pytest.approx(.5*.45*wind**3*np.pi*60**2+turbulence, rel=1e-5)


@pytest.mark.parametrize('version,induction', [('wrf_480', 1), ('wrf_480', 0), ('wrf_471', 1)])
def test_native_table_farm_writes_the_turbulence_it_adds(tmp_path, version, induction):
    """THE BREAKAGE THIS PREVENTS: with native turbine tables (--wind-farms, windfarm_opt = 1) WIND_TKE_SOURCE,
    WIND_TKE_SOURCE_MAX and TKE_WINDFARM held the increment of QKE, twice the TKE their names and units say."""
    from woof.core.wind_fitch480 import Fitch480Farm
    from woof.core.wind_induction import InductionFarm
    area = np.pi*60**2; dx = 1000.; shape = (40, 24, 24)
    rows = [[wind, .8, .5*1.23*wind**3*area*.4/1000] for wind in np.arange(3., 25.5, .5).tolist()]
    data = demo_table(); data['turbines'] = data['turbines'][:1]
    data['types']['example'] = dict(wrf_curve=True, reference_density_kg_m3=1.23, standing_ct=.1, cutout_ct=.05,
                                    curve=[[wind, ct, .4] for wind, ct, _ in rows], native_curve=rows)
    path = tmp_path/'native.json'; path.write_text(json.dumps(data))
    cfg = SimpleNamespace(wind_farm_table=path, wind_farm_scheme='fitch', dx=dx, dy=dx, dt=2.)
    farm = Fitch480Farm(cfg, shape, induction=induction) if version == 'wrf_480' else InductionFarm(cfg, shape)
    _, _, a, f, r = setup(tmp_path); a.update(dz=cp.full(shape, 10, cp.float32), v=cp.full(shape, 1e-3, cp.float32))
    farm.apply_mynn(a, f, r)
    # The wind before the rotor slows it, over the width of the cell.
    wind = 8/(1-induction*.5*(1-np.sqrt(.2))*area/(120*dx))
    added = .25*.5*(.8-.4)*area*wind**3
    volume = dx*dx*10; total = lambda x: float(cp.sum(x, dtype=cp.float64))*volume
    out = farm.history_fields()
    assert total(f['qke']-1)/2/cfg.dt == pytest.approx(added, rel=2e-3)
    assert total(out['WIND_TKE_SOURCE']) == pytest.approx(added, rel=2e-5)
    assert total(out['TKE_WINDFARM']) == pytest.approx(added*cfg.dt, rel=2e-5)
    cp.testing.assert_array_equal(out['WIND_TKE_SOURCE_MAX'], out['WIND_TKE_SOURCE'].max(axis=0))


@pytest.mark.parametrize('density', [1., 1.35])
def test_a_turbine_above_its_rated_wind_makes_its_rated_power(tmp_path, density):
    """THE BREAKAGE THIS PREVENTS: the curves of --wind-farms uswtdb are drawn at 1.225 kg/m3 and were read at the wind
    itself, so farm power above the rated wind followed the density: 82% of the farm's capacity on high ground
    (1.0 kg/m3), 110% on a cold day (1.35 kg/m3).  Turbines hold their rated power (IEC 61400-12-1, equal-power wind)."""
    area, rated = np.pi*60**2, 2.5e6
    def power(wind):
        winds = np.arange(3., 25.25, .25)
        coefficient = np.minimum(.45, rated/(.5*1.225*area*winds**3)); coefficient[-1] = 0
        data = demo_table(); data['turbines'] = data['turbines'][:1]
        data['types']['example'] = dict(reference_density_kg_m3=1.225, curve=[[w, min(.95, 1.7*c), c] for w, c in zip(winds.tolist(), coefficient.tolist())])
        path = tmp_path/'inventory.json'; path.write_text(json.dumps(data))
        _, cfg, a, f, r = setup(tmp_path); cfg.wind_farm_table = path
        a.update(u=cp.full((40, 24, 24), wind, cp.float32), rho=cp.full((40, 24, 24), density, cp.float32))
        farm = WindFarm(cfg, (40, 24, 24)); farm.apply_mynn(a, f, r)
        taken = -float(cp.sum(r['du'], dtype=cp.float64))*wind*100**2*10
        made = float(cp.sum(farm.tke_rate, dtype=cp.float64))*100**2*10
        # What leaves the wind is the power and four times the turbulence, whatever the density.
        assert taken == pytest.approx(float(farm.hub[0, 7])/density+4*made, rel=1e-4)
        return float(farm.history_fields()['FARM_POWER'][0])
    assert power(16.) == pytest.approx(rated, rel=2e-3) and power(24.6) == pytest.approx(rated, rel=5e-3)
    assert power(7.) == pytest.approx(.5*density*.45*area*7**3, rel=1e-4)
    assert power(26.) == 0


@pytest.mark.parametrize('induction', [1, 0])
@pytest.mark.parametrize('density', [1., 1.35])
def test_native_table_power_follows_the_models_air(tmp_path, monkeypatch, density, induction):
    """THE BREAKAGE THIS PREVENTS: with native turbine tables a farm made the power of 1.225 kg/m3 air anywhere: 22% too
    much below the rated wind where the air is 1.0 kg/m3.  Strict numerics keep that, WRF's own."""
    from woof import correct_mode, numerics
    from woof.core.wind_fitch480 import Fitch480Farm
    area, rated, dx = np.pi*60**2, 2500., 3000.
    rows = [[wind, .8 if wind < 11 else .8*(11/wind)**2, min(rated, .5*1.225*wind**3*area*.45/1000)] for wind in np.arange(3., 25.25, .25).tolist()]
    def farm_at(wind):
        data = demo_table(); data['turbines'] = data['turbines'][:1]
        data['types']['example'] = dict(wrf_curve=True, reference_density_kg_m3=1.23, standing_ct=.1, cutout_ct=.05,
                                        curve=[[w, .8, .4] for w, _, _ in rows], native_curve=rows)
        path = tmp_path/'native.json'; path.write_text(json.dumps(data))
        cfg = SimpleNamespace(wind_farm_table=path, wind_farm_scheme='fitch', dx=dx, dy=dx, dt=2., **correct_mode.resolve('correct').settings)
        farm = Fitch480Farm(cfg, (40, 24, 24), induction=induction)
        _, _, a, f, r = setup(tmp_path)
        full = lambda value: cp.full((40, 24, 24), value, cp.float32)
        a.update(dz=full(10), u=full(wind), v=full(1e-3), rho=full(density))
        farm.apply_mynn(a, f, r)
        out = farm.history_fields()
        return tuple(float(out[name].max()) for name in ('FARM_POWER', 'TURBINE_HUB_WIND', 'THRUST'))
    table = lambda wind: 1000*float(np.interp(wind, [row[0] for row in rows], [row[2] for row in rows]))
    monkeypatch.setattr(numerics, '_mode', None)
    for name in ('GPUWM_WRF_EXACT', 'WOOF_WIND_AIR_DENSITY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('GPUWM_NUMERICS', 'fast')
    monkeypatch.setenv('WOOF_FAST_DEFAULTS', '1')
    power, hub, thrust = farm_at(7.)
    assert power == pytest.approx(.5*density*.45*area*hub**3, rel=1e-3)
    assert thrust == pytest.approx(.5*density*.8*area*hub**2, rel=5e-3)
    # The coefficient is linear between rows 0.25 m/s apart: at most 12/16**2*.25**2/8 = 3.7e-4 above the rated power.
    assert farm_at(16.)[0] == pytest.approx(1000*rated, rel=4e-4) and farm_at(24.6)[0] == pytest.approx(1000*rated, rel=4e-4)
    monkeypatch.setenv('WOOF_WIND_AIR_DENSITY', '0')
    power, hub, _ = farm_at(7.)
    assert power == pytest.approx(table(hub), rel=1e-3)
