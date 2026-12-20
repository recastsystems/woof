"""Native radiative flux divergence and thermal handoff on a whole mesh.

Give both postprocessors controlled interface fluxes, including one
extension layer. The model gets the first nz heating rates. Compare
the pressure integral of the returned tendencies with a separate
two-face calculation. This test does not exercise the optical solver.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile

import netCDF4
import numpy as np

from woof.hex.mpasphys import rrtmg_lw_v842 as lw, rrtmg_sw_v842 as sw
from check_wsm6_window import profiles

PREFIX = """
#define __global__
#define __device__
#define SU(a,b) ((a)-(b))
#define MU(a,b) ((a)*(b))
#define DV(a,b) ((a)/(b))
#define RLW_SU SU
#define RLW_MU MU
#define RLW_DV DV
#define FSUB SU
#define FDIV DV
#define M(f,k) m[(f)*nm+(k)]
#define A(f,k) a[(f)*nl+(k)]
using real=float;
struct I {int x;};
static I blockDim{1},blockIdx{0},threadIdx{0};
"""
CALLS = """
extern "C" void run(int solar,int n,int nz,float hf,float ff,float *pressure,
    float *pi,float *up,float *down,float *tend) {
    const int nl=nz+1;
    float p[256],u[256],d[256],cu[256],cd[256],f[256],fc[256],hr[256],clr[256];
    float col[12*256]={},r[3*256],flux[14],cosine[1]={.5f};
    for (int c=0;c<n;c++) {
        for (int k=0;k<=nl;++k){
            u[k]=cu[k]=up[c*(nl+1)+k]/ff;
            d[k]=cd[k]=down[c*(nl+1)+k]/ff;
        }
        float* z=pressure+c*(nl+1);
        float* ex=pi+c*nz;
        float* t=tend+c*nz;
        if(solar) {
            for(int k=0;k<nl;++k){
                p[k]=z[k]-z[k+1];
                rsw_post_body(k,nl,hf,p,u,d,cu,cd,hr,clr);
            }
            mpas_sw_outputs(1,nz,cosine,ex,u,d,cu,cd,d,hr,flux,t);
        } else {
            rlw_rtrn_final(1,nl,z,ff,hf,u,d,cu,cd,f,fc,hr,clr);
            for (int k=0;k<nz;++k) col[11*nz+k]=ex[k];
            mpas_lw_outputs_one(nz,nl,0,col,col,u,d,cu,cd,hr,t,r,flux);
        }
    }
}
"""


def kernel(tmp):
    def extract(s, start):
        i = s.index(start)
        return s[i:s.index('\n}',i)+2]+'\n'
    source = (PREFIX+extract(sw.CUDA_SOURCE,'__device__ void rsw_post_body(')
              +extract(sw.CUDA_SOURCE,'extern "C" __global__ void mpas_sw_outputs(')
              +extract(lw._solver_source(),'extern "C" __global__ void rlw_rtrn_final(')
              +extract(lw._DRIVER_SOURCE,'__device__ void mpas_lw_outputs_one(')+CALLS)
    so = Path(tmp)/'radiation.so'
    subprocess.run(['c++','-x','c++','-std=c++17','-shared','-fPIC','-ffp-contract=off',
                    '-O3','-o',so,'-'],input=source,text=True,check=True)
    fn = ct.CDLL(str(so)).run
    fn.argtypes = [ct.c_int]*3+[ct.c_float]*2+[ct.c_void_p]*5
    fn.restype = None
    return fn


def run(args, fn):
    with netCDF4.Dataset(args.init) as d:
        d.set_auto_mask(False)
        area = d['areaCell'][:].astype('d')
        a = area/area.sum()
        n, nz = d['rho'].shape[1:]
        v, ex = profiles(d,0,n)
        lat, lon = [d[k][:].astype('d') for k in ('latCell','lonCell')]
    assert nz+2 <= 256
    # Hydrostatic thickness from the supplied dry column. Keep a
    # positive top pressure of 4 hPa below the extension layer.
    dp0 = (v[7].astype('d')*v[9]*9.80616/100).T
    z = np.empty((n,nz+2),'f')
    z[:,nz:] = [4.,.01]
    z[:,:nz] = 4.+np.cumsum(dp0[:,::-1],axis=1)[:,::-1]
    dp = z[:,:nz].astype('d')-z[:,1:nz+1]
    assert dp.min()>0
    pi = np.ascontiguousarray(ex.T)
    sigma = z.astype('d')/z[:,0,None]
    temp = (v[0,0].astype('d')*ex[0])
    failures = 0
    for hour in range(1,4):
        for solar in (True, False):
            # Three one-hour holds. Keep a nonzero shortwave test
            # profile in every column so even dark columns are exercised.
            if solar:
                wave = np.cos(lat)*np.cos(lon+hour*np.pi/12)
                down = (650.+400.*wave[:,None])*(1.-.32*sigma)
                up = .15*down[:,0,None]+65.*(1.-sigma)
                hf = np.uint32(sw.SCALAR_BITS['con/heatfac']).view('f').item()
                ff = 1.
            else:
                emission = 5.670374419e-8*(temp+.25*hour)**4
                down = .8*emission[:,None]*sigma
                up = emission[:,None]*(.65+.35*sigma)
                hf,ff = [float(lw._STATIC_SCALARS[k]) for k in ('heatfac','fluxfac')]
            u,d = up.astype('f'), down.astype('f')
            t = np.full_like(pi,np.nan)
            assert all(x.flags.c_contiguous for x in (z,pi,u,d,t))
            fn(int(solar),n,nz,hf,ff,*(x.ctypes.data for x in (z,pi,u,d,t)))
            assert np.isfinite(t).all()
            heat = t.astype('d')*pi*dp*(86400./hf)
            column = heat.sum(axis=1)
            net = d.astype('d')-u
            model = net[:,nz]-net[:,0]
            cap = net[:,nz+1]-net[:,nz]
            source = model+cap if args.include_cap else model
            diff = column-source
            # Two subtractions, multiply/divide through heating and
            # Exner conversion, plus LW flux rescaling. Include absolute
            # layer heat and both pairs of end fluxes.
            gross = abs(heat).sum(axis=1)+u[:,0]+u[:,nz]+d[:,0]+d[:,nz]
            limit = 8.*2**-23*(gross@a)
            signed, absolute = diff@a, abs(diff)@a
            failures += int(max(abs(signed),absolute)>limit)
            print(json.dumps(dict(n=n,levels=nz,hour=hour,scheme='SW' if solar else 'LW',
                cap_in_source=args.include_cap,heatfac=hf,fluxfac=ff,
                lower=net[:,0]@a,upper=net[:,nz]@a,extension=cap@a,delta=column@a,
                source=source@a,residual=signed,absolute=absolute,screen=limit,
                unit='W/m2'),allow_nan=False),flush=True)
    assert not failures, f'{failures} radiative checks above screen'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('init',type=Path)
    p.add_argument('--include-cap',action='store_true')
    with tempfile.TemporaryDirectory() as tmp:
        run(p.parse_args(),kernel(tmp))
