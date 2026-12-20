"""Isolated Held-Suarez hourly heat, edge momentum and work on a closed mesh.

Keep the initial pressure, dry density and grid fixed. Update the thermal
and momentum states from the two kernel tendencies, with no other forcing.
Integrate the analytic sources separately in double precision. The normal
momentum integral uses the oriented edge basis and diamond areas.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile

import woof
import netCDF4
import numpy as np

from check_wsm6_window import profiles


HOST = """
#include <cmath>
#define __global__
#define __fadd_rn(x,y) ((x)+(y))
#define __fsub_rn(x,y) ((x)-(y))
#define __fmul_rn(x,y) ((x)*(y))
#define __fdiv_rn(x,y) ((x)/(y))
#define glibc_sinf sinf
#define glibc_cosf cosf
#define gfk_pow powf
#define gfk_log logf
struct I {int x;};
static I blockDim{1},blockIdx{0},threadIdx{0};
"""
DRIVER = """
extern "C" void heat(int nz,int nc,float dt,float* lat,float* p,
                     float* pi,float* theta,float* temp,float* rate) {
    for (int i=0; i<nz*nc; ++i) {
        threadIdx.x=i;
        rate[i]=0;
        temp[i]=pi[i]*theta[i];
        relax_temperature(nc,1,nz,lat,p,p,pi,temp,0.017453292519943295f,
                          287.f,1004.5f,rate);
        theta[i] += dt*rate[i];
    }
}
extern "C" void drag(int nz,int nc,int ne,float dt,int* cells,float* p,
                     float* base,float* momentum,float* rate) {
    for(int i=0; i<nz*ne; ++i) {
        threadIdx.x=i;
        rate[i]=0;
        held_suarez_edge_momentum(nz,nc,ne,ne,cells,p,base,momentum,rate);
        momentum[i] += dt*rate[i];
    }
}
"""


def build(tmp):
    root = Path(woof.__file__).parent/'core'/'kernels'
    heating = (root/'idealized_forcing.cu').read_text().split('// Pack the pressure halo')[0]
    drag = (root/'held_suarez_mesh.cu').read_text()
    so = Path(tmp)/'held.so'
    subprocess.run(['c++','-O3','-std=c++17','-x','c++','-ffp-contract=off',
                    '-fPIC','-shared','-o',so,'-'],input=HOST+heating+drag+DRIVER,
                    text=True,check=True)
    lib = ct.CDLL(str(so))
    lib.heat.argtypes = [ct.c_int]*2+[ct.c_float]+[ct.c_void_p]*6
    lib.drag.argtypes = [ct.c_int]*3+[ct.c_float]+[ct.c_void_p]*5
    lib.heat.restype = lib.drag.restype = None
    return lib


def pointers(*args):
    for a in args:
        assert a.dtype in (np.float32,np.int32) and a.flags.c_contiguous
        yield a.ctypes.data


def check(args, lib):
    with netCDF4.Dataset(args.init) as d:
        d.set_auto_mask(False)
        n,nz = d['rho'].shape[1:]
        a = d['areaCell'][:].astype('d')
        lat = np.rad2deg(d['latCell'][:].astype('d')).astype('f')
        v,pi = profiles(d,0,n)
        theta, rho, p, dz = v[0], v[7], v[8], v[9]
        edges = d['cellsOnEdge'][:].astype('i')-1
        dual = .5*d['dvEdge'][:].astype('d')*d['dcEdge'][:]
        wind = np.ascontiguousarray(d['u'][0].T,'f')
    ne = len(edges)
    assert edges.shape==(ne,2) and edges.min()>=0 and edges.max()<n
    assert wind.shape==(nz,ne) and (dual>0).all()
    dt = 360
    mass = (a/a.sum())*rho*dz
    i,j = edges.T
    face_mass = (dual/a.sum())*.5*(rho[:,i].astype('d')*dz[:,i]+rho[:,j].astype('d')*dz[:,j])
    mom = np.ascontiguousarray(wind*face_mass,'f')
    rate, temp, base = (np.zeros_like(theta) for _ in range(3))
    friction = np.zeros_like(mom)
    z = np.deg2rad(lat.astype('d'))
    ratio = p.astype('d')/1.e5
    eq = np.maximum(200., (315.-60.*np.sin(z)**2-10.*np.log(ratio)*np.cos(z)**2)
                    *ratio**(287./1004.5))
    therm = (.025+.225*np.maximum(0., (p.astype('d')/p[0]-.7)/.3)*np.cos(z)**4)/86400.
    pres = p[:,i].astype('d')+p[:,j]
    drag = np.maximum(0., (pres/pres[0]-.7)/.3)/86400.
    scale = 2**-23
    failed = 0
    for hour in range(1,4):
        stats = {k:np.zeros(5,'d') for k in ('heat','normal','kinetic')}
        def accumulate(name, delta, expected, old):
            stats[name] += [delta.sum(),expected.sum(),abs(delta-expected).sum(),
                            abs(old).sum()*scale, (abs(delta).sum()+abs(expected).sum())*scale]

        for _ in range(3600//dt):
            t0 = theta.astype('d')*pi
            lib.heat(nz,n,dt,*pointers(lat,p,pi,theta,temp,rate))
            given = (0 if args.omit=='heat' else 1)*dt*therm*(eq-t0)
            accumulate('heat',1004.5*mass*(theta.astype('d')*pi-t0),
                       1004.5*mass*given,1004.5*mass*t0)
            m0 = mom.astype('d')
            lib.drag(nz,n,ne,dt,*pointers(edges,p,base,mom,friction))
            impulse = (0 if args.omit=='drag' else -dt)*drag*m0
            accumulate('normal',mom-m0,impulse,m0)
            ke = .5*m0*m0/face_mass
            new = mom.astype('d')
            work = impulse*(m0 if args.omit=='midpoint' else .5*(new+m0))/face_mass
            accumulate('kinetic',.5*new*new/face_mass-ke,work,ke)

        for name,(delta,net,absolute,stock,flux) in stats.items():
            # Rounding the updated state enters twice in a quadratic stock.
            limit = (stock+flux)*(2 if name=='kinetic' else 1)
            residual = delta-net
            failed += int(max(abs(residual),absolute)>limit)
            print(json.dumps(dict(hour=hour,n=n,levels=nz,e=ne,dt=dt,steps=3600//dt,
                field=name,unit='kg/(m s)' if name=='normal' else 'J/m2',omit=args.omit,
                delta=delta,net=net,residual=residual,absolute=absolute,screen=limit,
                W_m2=None if name=='normal' else residual/3600),allow_nan=False),flush=True)
    assert not failed, f'{failed} hourly checks above screen'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('init',type=Path)
    parser.add_argument('--omit', choices=['heat','drag','midpoint'])
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(),build(tmp))
