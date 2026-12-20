"""CUDA visibility diagnostic; equations and contract match rustwx-calc visibility.

Only orchestration lives here. A column thread computes all thermodynamics,
extinction and RH, borrowing up to three lowest mass levels of each carrier.
"""
from __future__ import annotations
import numpy as np
from woof.certify.kernel_manifest import record_module

SOURCE = r'''
__device__ bool good(double x) { return isfinite(x) && fabs(x)<1.e30; }
__device__ double rh(double p,double t,double r) {
    const double a[10]={.99999683,-.0090826951,.000078736169,-.00000061117958,
      4.3884187e-9,-2.9883885e-11,2.1874425e-13,-1.7892321e-15,1.1112018e-17,-3.0994571e-20};
    double x=t-273.15,pol=0.; for(int j=9;j>=0;--j) pol=pol*x+a[j];
    double es=6.1078/pow(pol,8.);
    return fmin(100.,fmax(0.,100.*(p/100.*r/(.62197+r))/es));
}
extern "C" __global__ void visibility_column(
    const float *p,const float *pb,const float *theta,const float *base,
    const float *qv,const float *qc,const float *qr,const float *qi,
    const float *qs,const float *qg,float *vis,float *flag,
    unsigned long long cells,int nz,int mode,int base_profile,int mask) {
    unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cells) return;
    const float *species[5]={qc,qr,qi,qs,qg};
    double mq[5]={0.,0.,0.,0.,0.},maxrh=0.,p0=0.,t0=0.,r0=0.;
    bool ok=true;
    for(int k=0;k<nz;++k) {
        unsigned long long j=k*cells+i;
        double pr=p[j]+(mode==0 ? pb[j] : 0.);
        double th=theta[j]+(mode==0 || mode==2 ? 300. : base[base_profile ? k : j]);
        double t=th*pow(pr/100000.,0.2857142857),r=qv[j];
        if(!good(pr)||!good(t)||!good(r)||pr<=0.||t<150.||t>350.||r<0.) ok=false;
        if(k==0) {p0=pr;t0=t;r0=r;}
        if(k<2) maxrh=fmax(maxrh,rh(pr,t,r));
        for(int s=0;s<5;++s) if(mask&(1<<s)) {
            double q=species[s][j]; if(!good(q)) ok=false;
            mq[s]=fmax(mq[s],fmax(0.,q));
        }
    }
    if(!ok) {vis[i]=__int_as_float(0x7fc00000);flag[i]=__int_as_float(0x7fc00000);return;}
    double tv=t0*(1.+r0/.62197)/(1.+r0),rho=p0/(287.*tv);
    double volume=(1.+r0)/rho+(mq[0]+mq[1])/1000.+(mq[2]+mq[3]+mq[4])/917.;
    double c[5];for(int s=0;s<5;++s)c[s]=1000.*mq[s]/volume;
    double beta=144.7*pow(c[0],.88)+2.24*pow(c[1],.75)+327.8*c[2]
      +10.36*pow(c[3],.7776)+8.*pow(c[4],.75)+1.e-10;
    double haze=90000.*exp(-2.5*fmin(.8,fmax(0.,maxrh/100.-.15)));
    double v=fmin(90000.,fmin(1000.*3.912023005428146/beta,haze));
    vis[i]=(float)v;flag[i]=v<1000. ? 1.f : 0.f;
}
'''
_KERNELS = {}


INPUT_NAMES = ("p", "pb", "theta", "qv", "qc", "qr", "qi", "qs", "qg")

#: Mass levels the column reads, from the ground up.
LEVELS = 3


def _resident_frame_inputs(state, levels, xp):
    """``(P, PB, T)`` of a resident state's lowest levels, as its history frame writes them.

    The same three words :func:`woof.io.wrfout._device_state_frame` writes and a
    streamed member's frame carries: the kernel adds the two halves of the
    pressure and 300 K back itself.  A resident member used to hand over its
    full pressure and its theta in two parts instead, so a whole-card and a
    tiled run of one member disagreed in the last bits of the start frame's
    visibility, and with them the ensemble's minimum and spread.
    """
    from woof.core import constants
    from woof.io import wrfout

    lowest = lambda array: array[:levels]
    base = state.pb if state.pb.ndim == 3 else state.pb[:, None, None]
    if wrfout.DIAGNOSTICS_ENABLED and getattr(state, "p_perturbation", None) is not None:
        p = lowest(state.p_perturbation)
    else:
        p = lowest(state.p) - lowest(base)
    moist = getattr(state, "use_theta_m", 0)
    start = wrfout._wrf_start_history_t(state)
    if start is not None:
        theta = xp.asarray(lowest(start))
    elif wrfout._WRF_EXACT and not moist:
        theta = lowest(state.thp)
    else:
        thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
        theta = lowest(thb) + lowest(state.thp)
        if moist and state.qv is not None:
            theta = theta / (np.float32(1.0) + np.float32(constants.RVOVRD) * lowest(state.qv))
        theta = theta - np.float32(300.0)
    return p, xp.broadcast_to(lowest(base), p.shape), theta


def diagnose(*, state, fields, streamed, visibility, fog_flag, workspace, array_module):
    """Fill preallocated surfaces. Missing required carriers return False.

    A streamed member's frame and a resident member's state hand over the same
    words, WRF's P, PB and T. No volume math or reduction takes place in
    Python beyond the three levels the column reads. Absent optional species
    are zero.
    """
    xp = array_module
    if streamed:
        names = ("P", "PB", "T", "QVAPOR", "QCLOUD")
        if any(name not in fields for name in names):
            return False
        p, pb, theta, vapor, cloud = (fields[name] for name in names)
        species = [cloud] + [fields.get(name) for name in ("QRAIN", "QICE", "QSNOW", "QGRAUP")]
        full = p.shape
    else:
        vapor, cloud = getattr(state, "qv", None), getattr(state, "qc", None)
        if vapor is None or cloud is None or any(
                getattr(state, name, None) is None for name in ("p", "pb", "thp", "thb")):
            return False
        species = [cloud] + [getattr(state, name, None) for name in ("qr", "qi", "qs", "qg")]
        full = state.p.shape
    shape = tuple(visibility.shape)
    if len(full) != 3 or tuple(full[1:]) != shape or full[0] < 1:
        raise ValueError("visibility needs mass-level pressure on the output grid")
    nz = min(LEVELS, full[0])
    if not streamed:
        p, pb, theta = _resident_frame_inputs(state, nz, xp)
    def volume(a, name):
        if tuple(a.shape) not in (tuple(full), (nz,) + shape):
            raise ValueError("visibility mass-level carriers must share one grid")
        target = workspace[f"headline:visibility:{name}"][:nz]
        source = a[:nz]
        if isinstance(source, np.ndarray):
            target.set(np.ascontiguousarray(source, dtype=np.float32))
        else:
            xp.copyto(target, source)
        return target
    pressure, perturb, temperature, water = [volume(a, name) for a, name in
        zip((p, pb, theta, vapor), ("p", "pb", "theta", "qv"))]
    mask = sum(1 << s for s, a in enumerate(species) if a is not None)
    hydro = [volume(a, name) if a is not None else water for a, name in
             zip(species, ("qc", "qr", "qi", "qs", "qg"))]
    device = int(xp.cuda.runtime.getDevice())
    if device not in _KERNELS:
        options = ("--std=c++17", "--fmad=false")
        module = xp.RawModule(code=SOURCE, options=options)
        _KERNELS[device] = module.get_function("visibility_column")
        record_module("woof.ensemble.visibility", source=SOURCE, options=options, module=module)
    cells = int(visibility.size)
    _KERNELS[device](((cells + 255) // 256,), (256,),
        (pressure, perturb, temperature, temperature, water, *hydro, visibility, fog_flag,
         np.uint64(cells), np.int32(nz), np.int32(0), np.int32(0), np.int32(mask)))
    return True
