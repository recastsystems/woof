"""Three hourly RUC canopy and soil balances with a fixed forcing schedule.

Read the prepared nine-level soil and vegetation on the model grid. Test
the emitted canopy block, its soil input and the implicit water column.
Prescribe a 1 mm water-equivalent snowpack, wet foliage and homogeneous
unfrozen soil hydraulics. Suppress snow melt and energy exchange. The
last hour switches vegetation cover off to check release of the store.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from check_ruc_soil import Soil, Z, build

SCHEDULE = [(4., 2.), (4., 0.), (0., 0.)]  # rain and snow in mm/h


def check(args, lib):
    dt = args.dt
    assert dt > 0 and 3600 % dt == 0
    if args.domain.suffix == '.npz':
        file = np.load(args.domain)
    else:
        import netCDF4
        file = netCDF4.Dataset(args.domain)
        file.set_auto_mask(False)
    with file as f:
        land = f['xland'][0] == 1
        area = f['areaCell'][:].astype('d')
        lai = f['lai12m'][:,args.month-1][land]
        cover = f['vegfra'][0][land]*.01
        assert (f['zs'][0][land] == Z.astype('f')).all()
        soil = Soil(f['smois'][0][land].T)
    w = area[land]/area.sum()
    n = len(w)
    assert np.isfinite(soil.p).all() and np.min(soil.p[4]) >= 0
    a = np.empty((n,8), dtype='f')
    b = np.empty_like(a)
    a[:,0] = cover
    a[:,1] = lai
    a[:,3] = 2e-4
    a[:,4] = np.where(a[:,0] > .01, a[:,3], 0.)
    a[:,5] = .001
    a[:,7] = 1.     # The pack remains in the mosaic regime.
    failures = 0
    for hour,(rain,snow) in enumerate(SCHEDULE,1):
        if hour == 3:
            a[:,0] = 0
        a[:,2] = rain/3.6e6
        a[:,6] = snow*dt/3.6e6
        initial = soil.stored()
        cover_start = a[:,4:6].astype('d')*1000
        sinks = {}
        bound = np.zeros(n, dtype='d')
        steps = 3600//dt
        for _ in range(steps):
            lib.run(n,dt,a.ctypes.data,b.ctypes.data)
            budget = soil.advance(lib,dt,b,a[:,0])
            for key,value in budget.items():
                if key not in sinks:
                    sinks[key] = value
                else:
                    sinks[key] += value
            a[:,4:6] = b[:,:2]
            bound += abs(soil.stored())
        canopy,snowpack = (a[:,4:6].astype('d')*1000-cover_start).T
        assert np.max(a[:,5]) < .016
        ground = soil.stored()-initial
        handoff = sinks.pop('soil_input')
        supply = (a[:,2].astype('d')*dt + a[:,6]) * (steps*1000)
        out = sum(value for key,value in sinks.items()
                  if key != 'drain' or not args.omit_drain)
        records = [
            ('canopy', canopy+snowpack, supply-handoff,
             (cover_start.sum(1)+abs(snowpack)+abs(canopy)+supply+handoff) * steps),
            ('soil', ground, handoff-out, bound),
            ('combined', ground+canopy+snowpack, supply-out, bound),
        ]
        def mean(x):
            return float(w @ x)
        for part,delta,net,scale in records:
            error = delta-net
            screen = (scale+abs(delta)+abs(net))*2**-23
            count = int((abs(error)>screen).sum())
            failures += count
            print(json.dumps(dict(grid=args.domain.name, shape=list(land.shape),
                                  hour=hour, dt=dt, steps=steps, land=n, component=part,
                                  reference=args.reference, omit_drain=args.omit_drain,
                                  rain_mm=rain*w.sum(), snow_mm=snow*w.sum(),
                                  canopy_change=mean(canopy), pack_change=mean(snowpack),
                                  soil_change=mean(ground), soil_input=mean(handoff),
                                  **{k:mean(v) for k,v in sinks.items()},
                                  delta_mm=mean(delta), source_mm=mean(net),
                                  residual_mm=mean(error), screen_mm=mean(screen),
                                  equivalent_W_m2=mean(error)*2.5e6/3600,
                                  absolute_mm=mean(abs(error)),
                                  max_mm=float(np.max(abs(error))),
                                  violations=count), allow_nan=False), flush=True)
    if failures:
        raise AssertionError(f'{failures} water checks above the column screen')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', type=Path)
    parser.add_argument('--dt', type=int, required=True)
    parser.add_argument('--month', type=int, default=11, choices=range(1,13))
    parser.add_argument('--omit-drain', action='store_true')
    parser.add_argument('--reference', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args,build(Path(tmp),args.reference))
