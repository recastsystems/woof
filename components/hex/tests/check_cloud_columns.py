"""Replay just the cloud settling operation on native 55-level forecast snapshots.

Input qc is the saved state, not the unknown state inside a driver call.
Host libm evaluates fall speed. Compare the two emitted serial loops on
identical inputs and check all tendency and updated column words.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import re
import subprocess
import tempfile

import netCDF4 as nc
import numpy as np

from woof.hex.mpasphys import thompson_v842 as model


def cpp(corrections):
    text = model.cuda_source(device_math_source="// host", max_levels=55,
                             workspace=False, numerics="strict", corrections=corrections)
    def segment(first, after):
        marker="// MPAS module_mp_thompson.F:"
        return text.split(marker+str(first)+"\n",1)[1].split(marker+str(after)+"\n",1)[0]
    tables = re.findall(r"__device__ __constant__ float tc_(?:ccg|ocg1|ocg2)\[.*?;",text)
    constants = re.findall(r"static constexpr float (?:am_r|av_c|bv_c|obmr|r1|r2|rho_not) = .*?;",text)
    assert len(tables)==3 and len(constants)==7
    arrays = "\n".join(tables).replace("__device__ __constant__ float tc_", "static const float ")
    return """
#include <cmath>
#include <algorithm>
#define tc_add(a,b) ((a)+(b))
#define tc_mul(a,b) ((a)*(b))
#define tc_sub(a,b) ((a)-(b))
#define tc_div(a,b) ((a)/(b))
#define tc_max(a,b) std::max((a),(b))
#define tc_min(a,b) std::min((a),(b))
#define tc_any(...) true
#define tc_pow(a,b) std::pow((a),(b))
""" + arrays + "\n" + "\n".join(constants) + """
extern "C" void replay(int n,float dt,const float *r,const float *q,const float *w,
                       const float *dz,const float *nt,float *out){
 for(int i=0;i<n;++i) {
  constexpr int kts=1, kte=55;
  int k, ksed1[5]={}, nu_c;
  float hgt_agl, vtc, odzq, orho;
  double lamc, ilamc;
  float rho[55], dzq[55], w1d[55], rc[55], rhof[55], nc[55];
  float vtck[55]={}, vtnck[55]={}, qcten[55]={}, ncten[55]={}, sed_c[56]={}, sed_n[56]={};
  float settled=0.f,*cloudncv=&settled,pptrain=.25f;
  for(k=0;k<kte;++k) {
   int p=i*kte+k;
   rho[k]=r[p]; dzq[k]=dz[p]; w1d[k]=w[p];
   rc[k]=std::max(r1,q[p]*rho[k]); nc[k]=nt[i]; rhof[k]=std::sqrt(rho_not/rho[k]);
  }
""" + segment(3278,3303) + segment(3443,3460) + """
  float* row=out+i*(4*kte+2);
  for(k=0;k<kte;++k) {
   row[k]=qcten[k]; row[kte+k]=ncten[k]; row[2*kte+k]=rc[k]; row[3*kte+k]=nc[k];
  }
  row[4*kte]=pptrain;row[4*kte+1]=settled;
 }
}
"""


def compile_loop(work, keys):
    so=work/("loop"+"".join(keys)+".so")
    subprocess.run(["c++","-std=c++17","-ffp-contract=off","-O2","-shared","-fPIC",
                    "-x","c++","-","-o",str(so)],input=cpp(keys),text=True,check=True)
    f=ct.CDLL(str(so)).replay
    f.restype=None
    f.argtypes=[ct.c_int,ct.c_float]+[np.ctypeslib.ndpointer('f', flags="C_CONTIGUOUS")]*6
    return f


def observe(path, dt, baseline, corrected):
    with nc.Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        def read(k):
            field=ds[k]
            return np.ascontiguousarray(field[0] if field.dimensions[0]=="Time" else field[:],dtype='f')
        weights=read("areaCell").astype("d")
        rho, qc=read("rho"),read("qc")
        dz=np.diff(read("zgrid"),axis=1)
        w=read("w")
        w=np.ascontiguousarray(.5*(w[:,1:]+w[:,:-1]) if w.shape[1]==56 else w)
        nt=np.where(read("xland")==1, 300.e6,100.e6).astype('f')
    n=len(weights)
    assert rho.shape==qc.shape==w.shape==dz.shape==(n,55)
    assert rho.min()>0 and dz.min()>0 and nt.shape==(n,)
    weights/=weights.sum()
    count=mismatches=0
    mass=ground=max_error=max_mm=0.
    for start in range(0,n,4096):
        s=slice(start,start+4096)
        a=np.empty((len(rho[s]),222),'f')
        b=np.empty_like(a)
        for kernel, dest in ((baseline,a),(corrected,b)):
            kernel(len(a),dt,rho[s],qc[s],w[s],dz[s],nt[s],dest)
        assert np.isfinite(b).all() and not a[:,-1].any()
        mismatches+=int((a[:,:-1].view("u4")!=b[:,:-1].view("u4")).sum())
        loss=-(b[:,:55].astype("d")*rho[s]*dz[s]).sum(axis=1)*dt
        mass+=(weights[s]*loss).sum()
        ground+=(weights[s]*b[:,-1]).sum()
        count+=int((b[:,-1]>0).sum())
        max_error=max(max_error,float(abs(loss-b[:,-1]).max()))
        max_mm=max(max_mm,float(b[:,-1].max()))
    screen=2.**-23*float(((rho.astype("d")*dz*qc).sum(axis=1)*weights).sum())
    return dict(file=path.name, cells=n, levels=55, dt=dt, affected=count, changed_other_words=mismatches,
                compared_words=n*221, max_mm=max_mm, max_abs_column_error=max_error,
                stock_loss_mm=mass, corrected_cloud_mm=ground, residual_before_mm=-mass,
                residual_after_mm=ground-mass, before_Lv_W_m2=-mass*2.5e6/dt,
                after_Lv_W_m2=(ground-mass)*2.5e6/dt, screen_mm=screen)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dt",required=True,type=float)
    parser.add_argument("snapshots",type=Path,nargs="+")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        base=compile_loop(Path(d),())
        fixed=compile_loop(Path(d),("WB1",) if "WB1" in model.CORRECT_MODE_SOURCE else ())
        for path in sorted(args.snapshots):
            row=observe(path,args.dt,base,fixed)
            print(json.dumps(row,allow_nan=False),flush=True)
            assert row["changed_other_words"]==0
            assert abs(row["residual_after_mm"])<=row["screen_mm"]
