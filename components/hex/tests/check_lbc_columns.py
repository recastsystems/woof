"""Three hourly balances for the regional scalar boundary adjustment.

Use a real pair of six-hour driving records. Repeat the final RK-stage
adjustment at the outer time step on fixed initial dry mass, without any
other tendency. Check relaxation against an independent FP64 calculation
from cellsOnCell and check direct replacement and the final clamp separately.
"""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import netCDF4
import numpy as np

from woof.hex.cuda_regional_v841 import _CUDA_SOURCE

NAMES = ('qv','qc','qr')
HEAD = """
#include <cmath>
#define __global__
#define mpas_add(a,b) ((a)+(b))
#define mpas_sub(a,b) ((a)-(b))
#define mpas_mul(a,b) ((a)*(b))
#define mpas_div(a,b) ((a)/(b))
#define mpas_f32_to_f64_ieee(a) ((double)(a))
#define REGIONAL_ELEMENT_LOOP(n) for(int element=0;element<(n);++element)
struct Dim {int x;};
const Dim blockDim{1}, blockIdx{0};
"""

TAIL = """
extern "C" void apply(int n, int z, int e, int m, int nr, int ns, float dt,
                      int sec, int** a, float** p, double* mass, double* ledger){
    int fields=3, length=fields*z*n;
    float *q=p[0], *driving=p[3], *update=p[4];
    regional_lbc_state_at_v841(length,21600.f-sec,p[1],p[2],driving);
    regional_bdy_adjust_scalars_compute_v841(fields,z,n,e,m,nr,ns,10.f*dt,dt,5.f,
          a[0],a[1],a[2],p[5],a[3],a[4],a[5],p[6],p[7],p[8],q,driving,update);
    // The phase above reads the two edge endpoints in native order.
    // Independently use an unoriented neighbour-minus-centre Laplacian.
    for(int t=0;t<fields;++t) for(int k=0;k<z;++k){
      for(int j=0;j<nr+ns;++j){
        bool specified=j>=nr;
        double* b=ledger+8*(t*2+specified);
        int cell=specified?a[1][j-nr]:a[0][j];
        int i=(t*z+k)*n+cell;
        double w=mass[k*n+cell], before=q[i], after=update[i];
        double diff=before-driving[i];
        double replace=0.,ray=0.,filter=0.;
        if(specified) replace=-diff;
        else{
          double coef=(a[2][cell]-1)/(50.*p[5][cell]);
          for(int s=0;s<a[3][cell];++s){
            int slot=cell*m+s, edge=a[4][slot];
            int neighbor=(t*z+k)*n+a[7][slot];
            double d=(double)q[neighbor]-driving[neighbor]-diff;
            filter+=coef*p[7][edge]/p[9][edge]*d;
          }
          ray=-coef*diff/5.;
        }
        double clip=after<0.?-after:0.;
        double change=after+clip-before, source=replace+ray+filter+clip;
        b[0]+=change*w;
        b[1]+=replace*w;
        b[2]+=ray*w;
        b[3]+=filter*w;
        b[4]+=clip*w;
        b[5]+=fabs(change-source)*w;
        b[6]+=(fabs(before)+fabs(after)+fabs(replace)+fabs(ray)+fabs(filter)+clip)*w;
        b[7]+=fabs(change-replace-filter-clip)*w;
      }
    }
    regional_bdy_adjust_scalars_copyback_v841(fields,z,n,nr+ns,a[6],update,q);
    regional_clamp_negative_scalars_v841(length,q);
}
"""


def build(tmp):
    src=HEAD+_CUDA_SOURCE[_CUDA_SOURCE.index('#define RC2('):_CUDA_SOURCE.index('/* Every level-independent')]
    for name in ('lbc_state_at','bdy_adjust_scalars_compute','bdy_adjust_scalars_copyback',
                 'clamp_negative_scalars'):
        first=_CUDA_SOURCE.index('extern "C" __global__ void regional_'+name+'_v841(')
        function=_CUDA_SOURCE[first:_CUDA_SOURCE.index('\n}',first)+2]
        if 'nvalues' in function:
            function=function.replace('{','{\nfor(Dim threadIdx{0};threadIdx.x<nvalues;++threadIdx.x){',1)+'}'
        src+=function+'\n'
    lib=tmp/'regional.so'
    subprocess.run(['c++','-std=c++17','-ffp-contract=off','-x','c++','-O3','-fPIC',
                    '-shared','-o',lib,'-'],input=src+TAIL,text=True,check=True)
    call=ctypes.CDLL(str(lib)).apply
    call.restype=None
    call.argtypes=[ctypes.c_int]*6+[ctypes.c_float,ctypes.c_int]+[ctypes.c_void_p]*4
    return call


def run(args,call):
    with netCDF4.Dataset(args.init) as file:
        file.set_auto_mask(False)
        def read(k):
            return file[k][:]
        area=read('areaCell').astype('d')
        zz=read('zz').astype('d')
        dz=np.diff(read('zgrid').astype('d'),axis=1)
        mass=np.ascontiguousarray((area[:,None]/area.sum()*dz*read('rho')[0]).T)
        assert (mass>0).all() and zz.shape==dz.shape
        q=np.stack([read(k)[0].T for k in NAMES])
        mask=read('bdyMaskCell').astype('i')
        relax=np.flatnonzero((mask>1)&(mask<=5))
        spec=np.flatnonzero(mask>5)
        nudged=np.flatnonzero(mask>1)
        scaling=(read('meshDensity')**(-.25)).astype('f')
        edges=read('edgesOnCell').astype('i')-1
        cells=read('cellsOnEdge').astype('i')-1
        neighbor=read('cellsOnCell').astype('i')-1
        count=read('nEdgesOnCell')
        dv=read('dvEdge')
        dc=read('dcEdge')
    n,m=edges.shape
    z=len(mass)
    valid=(np.arange(m)<count[:,None]) & ((mask>1)&(mask<=5))[:,None]
    assert len(nudged)==len(relax)+len(spec) and min(len(relax),len(spec))>0
    assert (neighbor[valid]>=0).all() and (edges[valid]>=0).all()
    assert (cells[edges[valid]]>=0).all() and (dc[edges[valid]]>0).all()
    sign=np.where(cells[edges,0]==np.arange(n)[:,None],1,-1)
    if args.pulse:
        q[1,0,nudged]=.0005
        q[2,0,nudged]=.00025
    assert np.isfinite(q).all() and q.min()>=0
    def drive(p):
        with netCDF4.Dataset(p) as d:
            d.set_auto_mask(False)
            return np.stack([d['lbc_'+k][0].T for k in NAMES]).astype('f')
    end=drive(args.end)
    trend=(end-drive(args.start))*np.float32(1./21600.)
    ints=[np.ascontiguousarray(a,'i') for a in
          (relax,spec,mask,count,edges,cells,nudged,neighbor)]
    floats=[np.ascontiguousarray(a,'f') for a in
            (q,end,trend,np.empty_like(q),np.empty_like(q),scaling,sign,dv,1/dc,dc)]
    def ptr(arrays):
        return np.array([a.ctypes.data for a in arrays],np.uintp)
    a,p=ptr(ints),ptr(floats)
    q=floats[0]
    fixed=q[:,:,mask<=1].copy()
    failures=0
    dt=18
    for hour in range(1,4):
        old=q.copy()
        ledger=np.zeros((3,2,8),'d')
        for sec in range((hour-1)*3600+dt,hour*3600+1,dt):
            call(n,z,len(dc),m,len(relax),len(spec),dt,sec,a.ctypes.data,p.ctypes.data,
                 mass.ctypes.data,ledger.ctypes.data)
        assert np.array_equal(q[:,:,mask<=1],fixed)
        for i,k in enumerate(NAMES):
            for j,group in enumerate(('relax','specified')):
                sel=(relax,spec)[j]
                delta=((q[i][:,sel].astype('d')-old[i][:,sel])*mass[:,sel]).sum()
                change,reset,ray,filt,clip,absolute,gross,no_ray=ledger[i,j]
                source=reset+filt+clip+(0. if args.omit_rayleigh else ray)
                screen=2**-23*gross
                error=delta-source
                local=(no_ray if args.omit_rayleigh else absolute)
                if max(abs(error),local,abs(change-delta))>screen:
                    failures+=1
                print(json.dumps(dict(hour=hour,n=n,levels=z,dt=dt,steps=3600//dt,
                    group=group,cells=len(sel),species=k,pulse=args.pulse,
                    omit_rayleigh=args.omit_rayleigh,delta=delta,reset=reset,rayleigh=ray,
                    filter=filt,clamp=clip,net=source,residual=error,absolute=local,
                    screen=screen,copyback_error=change-delta,equivalent_W_m2=error*2.5e6/3600),
                    allow_nan=False),flush=True)
    if failures:
        raise AssertionError(f'{failures} regional adjustments above screen')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for f in ('init','start','end'):
        parser.add_argument(f,type=Path)
    parser.add_argument('--pulse',action='store_true')
    parser.add_argument('--omit-rayleigh',action='store_true')
    with tempfile.TemporaryDirectory() as tmp:
        run(parser.parse_args(),build(Path(tmp)))
