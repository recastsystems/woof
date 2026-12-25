"""HAILCAST with one stone a thread, over the columns that integrate one.

THE COST THIS REMOVES (3.0.20).  Only columns whose updraft lasted 15 minutes integrate stones, and each integrates five,
one after another, for up to 7,200 s in 5 s steps.  Launched over every column, a warp waited for its longest column
through all five stones: HAILCAST was the largest single kernel of a 3 km forecast (31 to 40 ms a call, 11 to 15 ms a
step on average, 300 x 300 x 49, compute capability 12.0).

Here a first kernel lists the active columns, the stones run one to a thread, neighbouring columns' stones of one kind in
a warp, and a last kernel takes the column statistics.  The stone model's text is the ordinary unit's, with two changes:
its loop over the five stones is given its bounds, and a stone looks for its level first where it was a step ago
(3.1).  Every step looks the level up five times, from the ground, and that search was most of the call: 90,000 columns of
50 levels, 6,000 of them with stones, took 15.4 ms and take 2.5 (RTX 5090).  Pressure falls with height, so one level only
holds the stone's pressure, the level found is the same, and so is every word.  A column with a stone that is not finite is marked in
all its statistics, as in the ordinary launch.

Taken where the run's kernels are binary32 (:func:`woof.fp32.active`, the default of fast numerics); strict numerics,
``WOOF_BINARY32=0`` and the adjoint run the ordinary launch.
"""
from __future__ import annotations

import re
import threading

import cupy as cp
import numpy as np

_MODULES: dict[tuple[int, bool], "cp.RawModule"] = {}
_LOCK = threading.Lock()

_KERNELS = r"""
// gpuwm.core.hail_fast: the columns that integrate stones, one stone a thread
extern "C" __global__ void hailcast_active(const float* dur,int* list,int* count,int n) {
    int c=blockDim.x*blockIdx.x+threadIdx.x;
    if(c<n && !(dur[c]<=900.f)) list[atomicAdd(count,1)]=c;
}
template<class Column> __device__ void hailcast_stones(
    float* t,float* z,float* p,float* rho,float* qv,
    float* qi,float* qc,float* qr,float* qs,float* qg,float* w,
    const float* ht,const float* dur,float* e1,float* e2,float* e3,float* e4,float* e5,const float* runmax,
    const int* list,const int* count,int n,int nz,float* workspace) {
    int active=*count,groups=(active+blockDim.x-1)/blockDim.x,threads=gridDim.x*blockDim.x;
    float* embryos[5]={e1,e2,e3,e4,e5};
    for(int b=blockIdx.x;b<5*groups;b+=gridDim.x) {
        int stone=b/groups,at=(b%groups)*blockDim.x+threadIdx.x;
        if(at>=active) continue;
        int c=list[at];
        if(!isfinite(runmax[c])) continue;
        HailArray<float> ta{t+c,n},za{z+c,n},pa{p+c,n},ra{rho+c,n},va{qv+c,n},ia{qi+c,n},ca{qc+c,n},raina{qr+c,n},
            sa{qs+c,n},ga{qg+c,n},wa{w+c,n};
        float h=ht[c],duration=dur[c],d[5]={0,0,0,0,0};
        Column column;
        column.first_stone=column.last_stone=stone+1;
        column.column_workspace_base=workspace+(blockDim.x*blockIdx.x+threadIdx.x);
        column.column_workspace_stride=threads;
        column.column_workspace_levels=nz;
        column.hailstone_driver(ta,za,h,pa,ra,va,ia,ca,raina,sa,ga,wa,duration,nz,d[0],d[1],d[2],d[3],d[4]);
        float* plane=embryos[stone];
        plane[c]=isfinite(d[stone])?fmaxf(plane[c],fmaxf(d[stone],0.f)):nanf("");
    }
}
#define HAILCAST_STONES(NAME,COLUMN) extern "C" __global__ void NAME( \
    float* t,float* z,float* p,float* rho,float* qv,float* qi,float* qc,float* qr,float* qs,float* qg,float* w, \
    const float* ht,const float* dur,float* e1,float* e2,float* e3,float* e4,float* e5,const float* runmax, \
    const int* list,const int* count,int n,int nz,float* workspace) { \
    hailcast_stones<COLUMN>(t,z,p,rho,qv,qi,qc,qr,qs,qg,w,ht,dur,e1,e2,e3,e4,e5,runmax,list,count,n,nz,workspace); }
HAILCAST_STONES(hailcast_stones_wrf461,HailColumn)
HAILCAST_STONES(hailcast_stones_wrf39,HailColumnWrf39)
extern "C" __global__ void hailcast_statistics(const float* e1,const float* e2,const float* e3,const float* e4,
    const float* e5,float* maximum,float* mean,float* sd,float* runmax,const int* list,const int* count) {
    int threads=gridDim.x*blockDim.x;
    const float* embryos[5]={e1,e2,e3,e4,e5};
    for(int q=blockDim.x*blockIdx.x+threadIdx.x;q<*count;q+=threads) {
        int c=list[q];
        if(!isfinite(runmax[c])) continue;
        float m=0,mx=0,s=0; bool good=true;
        for(int j=0;j<5;j++) { float e=embryos[j][c]; good=good&&isfinite(e); m+=e*.2f; mx=fmaxf(mx,e); }
        if(!good) { maximum[c]=mean[c]=sd[c]=runmax[c]=nanf(""); continue; }
        for(int j=0;j<5;j++) { float e=embryos[j][c]-m; s+=e*e; }
        maximum[c]=mx; mean[c]=m; sd[c]=sqrtf(s*.25f); runmax[c]=fmaxf(runmax[c],mx);
    }
}
"""
STONES = {"wrf_39_noaa": "hailcast_stones_wrf39", "wrf_461": "hailcast_stones_wrf461"}


_SEEK = r"""int held=1;
// Where the search for the level of pressure p begins: the level of the last search, the one above it or the one below if
// it holds p, else the ground.
__device__ int seek(float p,const HailArray<float>& pa,int itel) const {
    for(int q=0;q<3;q++) { const int i=held+(q==2?-1:q); if(i>=1&&i<itel&&p<=pa(i)&&p>pa(i+1)) return i; }
    return 1;
}
"""


def level_remembered(source: str) -> str:
    """``source`` with the level search of both stone models (``interp``) begun where the last one ended."""
    head = "__device__ void interp(const HailArray<float>& aa"
    first, *models = source.split(head)
    done, moved = [first], len(models) != 2
    for text in models:
        text, loops = re.subn(r"for\(i=1; i<=\(itel-1\) && ifout==1; i\+=1\)",
                              "for(i=seek(p,pa,itel); i<=(itel-1) && ifout==1; i+=1)", text, count=1)
        text, ends = re.subn(r"ifout = 0;", "ifout = 0; held = i;", text, count=1)
        moved = moved or (loops, ends) != (1, 1)
        done.append(_SEEK + head + text)
    if moved:
        raise RuntimeError("the level search of kernels/hailcast_wrf.cuh or hailcast_wrf39.cuh moved")
    return "".join(done)


def one_stone_source(source: str) -> str:
    """``source`` (hail.cu composed) with the stone loop's bounds as members of the column, the level search begun where
    the last one ended, and the three kernels."""
    source, loops = re.subn(r"for\(i=1; i<=5; i\+=1\) \{(\s*//[^\n]*\n)switch\(i\)",
                            r"for(i=first_stone; i<=last_stone; i+=1) {\1switch(i)", source)
    source, members = re.subn(r"(__device__ HailArray<float> column_workspace\(int slot\) const)",
                              r"int first_stone=1,last_stone=5;\n\1", source)
    if (loops, members) != (2, 2):
        raise RuntimeError("the stone loop of kernels/hailcast_wrf.cuh or hailcast_wrf39.cuh moved: "
                           f"{loops} loops and {members} columns found, 2 and 2 expected")
    return level_remembered(source) + _KERNELS


def _kernel(name: str):
    """The kernel, from the text and the compile options of the ordinary launch this process would make."""
    from woof.core import arwen_plus
    plus = arwen_plus.on("ARWEN_PLUS_RADIATION")
    key = (int(cp.cuda.Device().id), plus)
    with _LOCK:
        module = _MODULES.get(key)
        if module is None:
            if plus:
                from woof.core.arwen_plus_acoustic import hail_f32_source
                text, options = one_stone_source(hail_f32_source()), ("-std=c++17",)
            else:
                from woof.core.kernels import module_options, module_source
                text, options = one_stone_source(module_source("hail")), tuple(module_options("hail"))
            module = cp.RawModule(code=text, options=options)
            module.compile()
            from woof.certify.kernel_manifest import record_module
            record_module("woof.core.hail_fast", source=text, options=options, module=module)
            _MODULES[key] = module
    return module.get_function(name)


def active() -> bool:
    from woof import fp32
    return fp32.active()


def launch(version, profiles, ht, dur, outputs, listing, ncol, nz, threads, block, workspace):
    """The three launches.  ``listing`` is a float32 plane this step no longer reads: it holds the active columns'
    indices.  ``outputs`` are the nine planes of :func:`woof.core.hail.launch_hailcast`."""
    # This call's own word, from the pool of the stream that runs it.  THE BREAKAGE THIS PREVENTS (3.0.20 rehearsal,
    # 21 Dec 2026): held once a card, the members of an ensemble on that card counted into one word, and a kernel took
    # list entries past its own columns as column numbers: an 8-member run stopped on an illegal address.
    count = cp.zeros(1, cp.int32)
    n, columns = np.int32(ncol), listing.view(cp.int32)
    embryos, (maximum, mean, sd, runmax) = outputs[:5], outputs[5:]
    _kernel("hailcast_active")(((ncol + 127) // 128,), (128,), (dur, columns, count, n))
    _kernel(STONES[version])((threads // block,), (block,),
                             (*profiles, ht, dur, *embryos, runmax, columns, count, n, np.int32(nz), workspace))
    _kernel("hailcast_statistics")(((ncol + 127) // 128,), (128,), (*embryos, maximum, mean, sd, runmax, columns, count))
