"""Run WSM6 alone for three hours on every column of an initialization.

Hold dry density, thickness and the pressure implied by the initial EOS.
Use the same host kernel as check_wsm6_columns. Track water stocks and
the instantaneous precipitation increments independently of counters.
No pressure work or heat exchange with the other schemes is represented.
"""
import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import tempfile

import netCDF4
import numpy as np

from check_wsm6_columns import kernel, CONSTANTS, wsm


def profiles(d, lo, hi):
    def read(k):
        return d[k][0, lo:hi].T.astype('f')

    theta, vapor, density = (read(k) for k in ('theta','qv','rho'))
    depth = np.diff(d['zgrid'][lo:hi].astype('d'), axis=1).T.astype('f')
    cp, rd, rv = map(float, CONSTANTS[[1, 3, 4]])
    if 'pressure' in d.variables:
        pressure = read('pressure')
    else:
        gas = rd + rv*vapor.astype('d')
        pressure = (1.e5*(gas*density*theta/1.e5)**(cp/(cp-rd))).astype('f')
    v = np.stack([theta, vapor, *[read(k) for k in wsm.VOLUME_NAMES[2:7]],
                  density, pressure, depth])
    assert np.isfinite(v).all() and v[7:].min() > 0
    return np.ascontiguousarray(v), np.ascontiguousarray((pressure/1.e5)**(rd/cp), 'f')


def window(job):
    args, lib, lo, hi = job
    with netCDF4.Dataset(args.init) as d:
        d.set_auto_mask(False)
        all_area = d['areaCell'][:].astype('d')
        a = all_area[lo:hi]/all_area.sum()
        v, pi = profiles(d, lo, hi)
    fn = ctypes.CDLL(lib).batch
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p]*6
    fn.restype = None
    _, nz, n = v.shape
    s, rad, status = np.zeros((7,n),'f'), np.zeros((3,nz,n),'f'), np.full(n,-1,'i')
    args_host = [x.ctypes.data for x in (CONSTANTS, v, s, rad, pi, status)]
    base = v[7:].copy()
    m = base[0].astype('d')*base[2]
    steps = 3600//args.dt
    records = []
    for hour in range(1, args.hours+1):
        old = v[:7].astype('d')
        before = s[::2][:3].astype('d')
        ground = np.zeros_like(before)
        for _ in range(steps):
            fn(nz, n, args.dt, *args_host)
            assert not status.any()
            ground += s[1:6:2]
        assert np.array_equal(base,v[7:]) and np.isfinite(v).all() and np.isfinite(s).all()
        delta = v[:7]-old
        stocks = (old[1:]*m).sum(axis=1)
        change = (delta[1:]*m).sum(axis=1)
        sensible = (delta[0]*m*pi).sum(axis=0)*float(CONSTANTS[1])
        water = change.sum(axis=0)
        error = water + (0 if args.omit_ground else ground[0])
        discrepancy = (s[::2][:3]-before)-ground
        scale = steps*2**-23
        limit = scale*(np.abs(stocks).sum(axis=0)+abs(water)+abs(ground[0]))
        counters = scale*(abs(before)+abs(ground))
        records.append(dict(stock=stocks@a, change=change@a, ground=ground@a,
            sensible=sensible@a, delta=water@a, residual=error@a,
            absolute=abs(error)@a, screen=limit@a, counter_abs=abs(discrepancy)@a,
            counter_limit=counters@a, peak=abs(error).max(),
            cells_above=int(np.count_nonzero(abs(error)>limit))))
    return records


def run(args, tmp):
    if args.dt <= 0 or 3600%args.dt or min(args.jobs,args.hours) < 1:
        raise ValueError("positive integer hours, workers and an integer divisor of 3600 required")
    with netCDF4.Dataset(args.init) as d:
        n, nz = d['rho'].shape[1:]
        pressure = 'supplied' if 'pressure' in d.variables else 'initial EOS'
    kernel(tmp, nz, 'correct')
    lib = str(Path(tmp)/f'wsm{nz}correct.so')
    jobs = [(args,lib,i,min(i+4096,n)) for i in range(0,n,4096)]
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(window, jobs))
    failures = 0
    for hour, parts in enumerate(zip(*results, strict=True),1):
        merged = {k:sum(p[k] for p in parts) for k in parts[0] if k!='peak'}
        merged['peak'] = max(p['peak'] for p in parts)
        for k in ('stock','change'):
            merged[k] = dict(zip(wsm.VOLUME_NAMES[1:7],merged[k],strict=True))
        for k in ('ground','counter_abs','counter_limit'):
            merged[k] = dict(zip(('rain','snow','graupel'),merged[k],strict=True))
        g, q = merged['ground'], merged['change']
        residual = merged['residual']
        frozen = q['qi']+q['qs']+q['qg']+g['snow']+g['graupel']
        heat = (merged['sensible']+2.5e6*q['qv']-3.5e5*frozen)/3600.
        failed = (max(abs(residual),merged['absolute'])>merged['screen']
                  or any(merged['counter_abs'][k]>merged['counter_limit'][k] for k in g))
        failures += int(failed)
        print(json.dumps(dict(n=n,levels=nz,dt=args.dt,steps=3600//args.dt,hour=hour,
            pressure=pressure, omitted=args.omit_ground, **merged,
            liquid=g['rain']-g['snow']-g['graupel'], equivalent_W_m2=residual*2.5e6/3600,
            enthalpy_proxy_W_m2=heat, failed=bool(failed)),allow_nan=False),flush=True)
    assert not failures, f'{failures} hourly budgets above screen'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('init', type=Path)
    parser.add_argument('--dt', required=True, type=int)
    parser.add_argument('--hours', type=int, default=3)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--omit-ground', action='store_true')
    with tempfile.TemporaryDirectory() as tmp:
        run(parser.parse_args(), tmp)
