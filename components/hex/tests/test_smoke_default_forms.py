# SPDX-License-Identifier: Apache-2.0
"""The default smoke scheme: what the rain takes, which hour's fires burn, and the deposition fluxes."""
import shutil
import subprocess

import numpy as np
import pytest


def graph(numerics):
    from woof.hex.mpasphys.rrfs import smoke_5d2c71e2 as smoke
    return smoke.cuda_source('', columns=True, numerics=numerics)


def test_strict_runs_noaas_words():
    from woof.hex.mpasphys.rrfs import smoke_5d2c71e2 as smoke, smoke_default
    text = graph('strict')
    assert 'smoke_plume_due' not in text and smoke.CUDA_SOURCE.count(smoke_default.CLOCK) == 1
    assert text.count(smoke_default.PHASE_CLOCK) == 5
    text = graph('fast')
    assert smoke_default.PHASE_CLOCK not in text and smoke_default.CLOCK not in text
    assert text.count(smoke_default.NEW_CLOCK) == 7                 # the wrapper, its copy in a phase, five phases


@pytest.mark.parametrize('dt', [18.0, 20.0, 20.0 / 3.0, 14.0, 22.0, 7.0])
def test_every_hour_burns_its_own_fires(tmp_path, dt):
    """The step that spreads an hour's emission is the first that starts in the hour, when that hour's fires are in."""
    from woof.hex.mpasphys.rrfs import smoke_default
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ compiler unavailable')
    program = tmp_path / 'clock.cpp'
    program.write_text('#include <cmath>\n#include <cstdio>\n#include <cstdlib>\nusing std::floor;\n#define SDDEV\n' + smoke_default.DUE + '''
int main(int n,char**a){float dt=atof(a[1]);for(int k=1;k*double(dt)<=12*3600.;k++)if(smoke_plume_due(k,dt,60))printf("%d ",k);}''')
    subprocess.run([compiler, '-O2', str(program), '-o', str(tmp_path / 'clock')], check=True)
    calls = [int(k) for k in subprocess.run([str(tmp_path / 'clock'), repr(dt)], check=True, capture_output=True,
                                            text=True).stdout.split()]
    starts = [(k - 1) * dt for k in calls]
    assert starts[0] == dt
    # One call for each hour that begins before the run ends, within its first step.
    hours = [round(h * 3600 / dt - .5 + 1e-9) if (h * 3600 / dt) % 1 > 1e-6 else h * 3600 / dt for h in range(1, 12)]
    assert len(starts) == 12
    for hour, start in enumerate(starts[1:], 1):
        assert -1e-2 <= start - 3600 * hour < dt, (hour, start, hours[hour - 1])


@pytest.mark.gpu
@pytest.mark.parametrize('dt', [18.0, 3.0])
def test_washout_takes_the_share_of_cloud_water_that_became_rain(monkeypatch, dt):
    cp = pytest.importorskip('cupy')
    from woof.hex import numerics
    monkeypatch.setattr(numerics, 'mode', lambda: 'fast')
    from woof.hex.mpasphys.rrfs import smoke_5d2c71e2 as smoke, smoke_resident
    state = smoke.SmokeState(math_source=smoke_resident.math_source(smoke))
    nz = 20
    f = lambda a: cp.asfortranarray(cp.asarray(np.asarray(a, np.float32).reshape(1, nz, 1)))
    dz = np.full(nz, 250.0); rho = 1.1 * np.exp(-np.arange(nz) * 250 / 8000); w = np.full(nz, .25)
    qc = np.zeros(nz); qc[6:14] = 4e-4
    rain = 2.0 / 3600                                            # 2 mm/h
    chem = cp.asfortranarray(cp.full((1, nz, 1, 1), 50.0, cp.float32))
    flux = cp.asfortranarray(cp.full((1, 1, 1), 777.0, cp.float32))
    before = chem.get().ravel()
    b = dict(ids=1, ide=1, jds=1, jde=1, kds=1, kde=nz, ims=1, ime=1, jms=1, jme=1, kms=1, kme=nz, its=1, ite=1, jts=1,
             jte=1, kts=1, kte=nz)
    state.call('wetdep_ls', dict(dt=dt, gravity=9.81, var=chem, rain=cp.full((1, 1), rain * dt, cp.float32, order='F'),
               moist=f(qc), rho=f(rho), nchem=1, dz8w=f(dz), vvel=f(w), p_phy=f(1e5 * np.exp(-np.arange(nz) * 250 / 8000)),
               alpha=1.0, wetdep_resolved=flux, **b))
    lost = 1 - chem.get().ravel() / before
    share = rain / (w * rho * qc * dz).sum() * w * dt            # of the cloud water, in this step
    np.testing.assert_allclose(lost[6:14], share[6:14] / (1 + share[6:14]), rtol=2e-3)
    assert (lost[:6] == 0).all() and (lost[14:] == 0).all()
    # The cloud water the shares stand for is the rain; the flux is what the column lost, per second.
    assert np.isclose((share * rho * qc * dz).sum(), rain * dt, rtol=1e-6)
    assert np.isclose(float(flux.get().ravel()[0]), (lost * before * rho * dz).sum() / dt, rtol=2e-3)


@pytest.mark.gpu
def test_the_dry_deposition_flux_is_the_flux(monkeypatch):
    """ug m-2 s-1, as the Registry declares it: air density times mixing ratio times deposition speed, whatever came before."""
    cp = pytest.importorskip('cupy')
    from woof.hex import numerics
    monkeypatch.setattr(numerics, 'mode', lambda: 'fast')
    from woof.hex.mpasphys.rrfs import smoke_5d2c71e2 as smoke, smoke_resident
    state = smoke.SmokeState(math_source=smoke_resident.math_source(smoke))
    nz, name = 8, 'dry_dep_driver_emerson'
    bounds = dict(ids=1, ide=1, jds=1, jde=1, kds=1, kde=nz, ims=1, ime=1, jms=1, jme=1, kms=1, kme=nz, its=1, ite=1, jts=1,
                  jte=1, kts=1, kte=nz, num_chem=1, ndvel=1)
    held = dict(rmol=-.01, ust=.4, ustar=.4, znt=.1, chem=50., dz8w=50., delz=50., snowh=0., t_phy=290., p_phy=9e4, rho_phy=1.08,
                ivgtyp=7, drydep_flux=777., g=9.81, gravity=9.81, dt=18., settling_opt=0)
    args = {}
    for arg in smoke.ROUTINES[name]['args']:
        spec = smoke.ROUTINES[name]['symbols'][arg]
        if arg in bounds:
            args[arg] = bounds[arg]
        elif not spec['dim']:
            args[arg] = held.get(arg, False if spec['type'] == 'bool' else 1 if spec['type'] == 'int' else 0.)
        else:
            shape = [eval(d.split(':')[1], {}, bounds) - eval(d.split(':')[0], {}, bounds) + 1 if ':' in d else eval(d, {}, bounds)
                     for d in spec['dim']]
            args[arg] = cp.full(shape, held.get(arg, 0), cp.float32 if spec['type'] == 'float' else cp.int32, order='F')
    state.call('set_scalar_indices', {a: {'chemistry_start': 1, 'index_smoke_fine': 1}.get(a, -1)
                                      for a in smoke.ROUTINES['set_scalar_indices']['args']})
    state.call('aero_dry_dep_init', {})
    for _ in range(3):
        state.call(name, args)
    speed = float(args['ddvel'].get().ravel()[0])
    assert 1e-5 < speed < .05
    assert np.isclose(float(args['drydep_flux'].get().ravel()[0]), 50. * 1.08 * speed, rtol=1e-5)
