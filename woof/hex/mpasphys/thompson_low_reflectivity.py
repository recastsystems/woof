"""Thompson's reflectivity at 1 km above ground, formed on every step from the two levels that bracket it.

``refl10cm_1km_max`` is the largest 1 km reflectivity of the output window, and the fork's 0-2 km wind maxima read the
reflectivity at 1 km, so it has to be sampled on every step, and the scheme forms reflectivity only on the steps an output stream reads.  Forming the whole column on every step cost
27 percent of a 3 km Thompson run (59,327 columns, 18 s steps: 22.1 to 28.0 s of stepping per forecast hour).  This
forms the two levels alone: a column with no rain, snow or graupel there leaves at once, and the melting-layer sum over
the particle sizes, which is nearly all of the column's cost, runs for at most those two levels.

The statements are calc_refl10cm's (module_mp_thompson.F:4924-5189) for one level, on the same constants, tables and
functions (the kernel is composed with thompson_v842's own support and column text), without a per-level array.  What a
level takes from the column above it is kept: the graupel intercept is the smallest from the model top down, and the
melting level is the highest rain level above freezing with snow or graupel over it.  In strict numerics the two values
are the column's to the bit; in fast numerics they agree to rounding.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Mapping

import numpy as np

KERNEL = 'mpas_thompson_radar_1km'
_END = '// End of the 1 km reflectivity kernel.\n'
SOURCE = r'''
struct ThompsonLevels : ThompsonColumn {
const float *a_qv,*a_qr,*a_nr,*a_qs,*a_qg,*a_th,*a_pii,*a_p;int stride,column;
__device__ __forceinline__ float at(const float* a,int k) const {return a[k*stride+column];}
__device__ __forceinline__ float temperature(int k) const {return tc_mul(at(a_th,k),at(a_pii,k));}
__device__ __forceinline__ float density(int k) const {
    float qv=tc_max(1.e-10f,at(a_qv,k));
    return tc_div(tc_mul(0.622f,at(a_p,k)),(tc_mul(tc_mul(r,temperature(k)),(tc_add(qv,0.622f)))));
}
__device__ __forceinline__ bool rain(int k) const {return at(a_qr,k)>r1;}
__device__ __forceinline__ bool snow(int k) const {return at(a_qs,k)>r2;}
__device__ __forceinline__ bool graupel(int k) const {return at(a_qg,k)>r2;}
// MPAS module_mp_thompson.F:4976-4982
__device__ __forceinline__ void rain_slope(int k,double& ilamr,double& n0_r,float& mvd_r) const {
    float rho=density(k);
    float rr=tc_mul(at(a_qr,k),rho);
    float nr=tc_max(r2,tc_mul(at(a_nr,k),rho));
    double lamr=tc_pow((tc_div(tc_mul(tc_mul(tc_mul(am_r,crg[2]),org2),nr),rr)),obmr);
    ilamr=tc_div(1.f,lamr);
    n0_r=tc_mul(tc_mul(nr,org2),tc_pow(lamr,cre[1]));
    mvd_r=tc_mul((tc_add(tc_add(3.0f,mu_r),0.672f)),ilamr);
}
// MPAS module_mp_thompson.F:5041-5064: the snow moment of order n from the second moment.
__device__ __forceinline__ float snow_moment(float smo2,float tc0,float n) const {
    float loga_=tc_add(tc_add(tc_add(tc_add(tc_add(tc_add(tc_add(tc_add(tc_add(sa[0],tc_mul(sa[1],tc0)),tc_mul(sa[2],n)),tc_mul(tc_mul(sa[3],tc0),n)),tc_mul(tc_mul(sa[4],tc0),tc0)),tc_mul(tc_mul(sa[5],n),n)),tc_mul(tc_mul(tc_mul(sa[6],tc0),tc0),n)),tc_mul(tc_mul(tc_mul(sa[7],tc0),n),n)),tc_mul(tc_mul(tc_mul(sa[8],tc0),tc0),tc0)),tc_mul(tc_mul(tc_mul(sa[9],n),n),n));
    float a_=tc_pow(10.0f,loga_);
    float b_=tc_add(tc_add(tc_add(tc_add(tc_add(tc_add(tc_add(tc_add(tc_add(sb[0],tc_mul(sb[1],tc0)),tc_mul(sb[2],n)),tc_mul(tc_mul(sb[3],tc0),n)),tc_mul(tc_mul(sb[4],tc0),tc0)),tc_mul(tc_mul(sb[5],n),n)),tc_mul(tc_mul(tc_mul(sb[6],tc0),tc0),n)),tc_mul(tc_mul(tc_mul(sb[7],tc0),n),n)),tc_mul(tc_mul(tc_mul(sb[8],tc0),tc0),tc0)),tc_mul(tc_mul(tc_mul(sb[9],n),n),n));
    return tc_mul(a_,tc_pow(smo2,b_));
}
// Reflectivity of the levels low and low+1 (dBZ, before the -35 floor).  bm_s is 2, so the second moment is smob.
__device__ void two_levels(int low,int nz,float* dbz) {
    static_assert(bm_s==2.0f,"the snow mass exponent is 2");
    const bool ice=graupel(low)||graupel(low+1);
    double ilamg[2]={0.,0.},n0_g[2]={0.,0.};
    int melt=0;
    if(ice||snow(low)||snow(low+1)) {
        bool warm=false;
        double n0_min=gonv_max;
        for(int k=nz-1;k>=low&&(ice||!melt);k--) {   // ends by its own test (one_way_out)
            const float temp=temperature(k);
            // MPAS module_mp_thompson.F:5102-5109: the highest melting level.
            if(!melt&&k<nz-1&&temp>273.15f&&rain(k)&&(snow(k+1)||graupel(k+1))) melt=k+1;
            if(!ice) continue;
            // MPAS module_mp_thompson.F:5072-5095: the graupel intercept, smallest from the top down.
            if(temp>=270.65f) warm=true;
            float xslw1=0.01f;
            if(!warm&&k>0&&rain(k)) {
                double ilamr,n0_r;float mvd_r;
                rain_slope(k,ilamr,n0_r,mvd_r);
                if(mvd_r>100.e-6f) xslw1=tc_add(4.01f,tc_log10(mvd_r));
            }
            const float rg=graupel(k)?tc_mul(at(a_qg,k),density(k)):r1;
            float ygra1=tc_add(4.31f,tc_log10(tc_max(5.e-5f,rg)));
            float zans1=tc_add(3.1f,(tc_div(100.f,(tc_add(tc_add(tc_div(tc_mul(tc_mul(300.f,xslw1),ygra1),(tc_add(tc_add(tc_div(10.f,xslw1),1.f),tc_mul(0.25f,ygra1)))),30.f),tc_mul(10.f,ygra1))))));
            double n0_exp=tc_pow(10.f,(zans1));
            n0_exp=tc_max(((double)(gonv_min)),tc_min(n0_exp,((double)(gonv_max))));
            n0_min=tc_min(n0_exp,n0_min);
            if(k>low+1) continue;
            n0_exp=n0_min;
            double lam_exp=tc_pow((tc_div(tc_mul(tc_mul(n0_exp,am_g),cgg[0]),rg)),oge1);
            double lamg=tc_mul(lam_exp,tc_pow((tc_mul(tc_mul(cgg[2],ogg2),ogg1)),obmg));
            ilamg[k-low]=tc_div(1.f,lamg);
            n0_g[k-low]=tc_mul(tc_div(n0_exp,(tc_mul(cgg[1],lam_exp))),tc_pow(lamg,cge[1]));
        }
    }
    for(int j=0;j<2;j++) {
        const int k=low+j;
        float ze_rain=1.e-22f,ze_snow=1.e-22f,ze_graupel=1.e-22f;
        float rs=r1,smob=0.f,smoc=0.f;
        // MPAS module_mp_thompson.F:5118-5128
        if(rain(k)) {
            double ilamr,n0_r;float mvd_r;
            rain_slope(k,ilamr,n0_r,mvd_r);
            ze_rain=tc_mul(tc_mul(n0_r,crg[3]),tc_pow(ilamr,cre[3]));
        }
        if(snow(k)) {
            rs=tc_mul(at(a_qs,k),density(k));
            const float tc0=tc_min((-0.1f),tc_sub(temperature(k),273.15f));
            smob=tc_mul(rs,oams);
            smoc=snow_moment(smob,tc0,cse[0]);
            const float smoz=snow_moment(smob,tc0,cse[2]);
            ze_snow=tc_mul(tc_mul(tc_mul(tc_mul(tc_mul((tc_div(0.176f,0.93f)),(tc_div(6.0f,pi))),(tc_div(6.0f,pi))),(tc_div(am_s,900.0f))),(tc_div(am_s,900.0f))),smoz);
        }
        if(graupel(k)) ze_graupel=tc_mul(tc_mul(tc_mul(tc_mul(tc_mul(tc_mul(tc_mul((tc_div(0.176f,0.93f)),(tc_div(6.0f,pi))),(tc_div(6.0f,pi))),(tc_div(am_g,900.0f))),(tc_div(am_g,900.0f))),n0_g[j]),cgg[3]),tc_pow(ilamg[j],cge[3]));
        // MPAS module_mp_thompson.F:5138-5184: melting particles below the melting level.
        if(k<melt) {
            double cback,x,eta,f_d;
            if(snow(k)&&snow(melt)) {
                double fmelt_s=tc_max(0.05e0,tc_min(tc_sub(1.0e0,tc_div(rs,tc_mul(at(a_qs,melt),density(melt)))),0.99e0));
                eta=0.e0;
                float om3=tc_div(1.f,smoc);
                float m0=(tc_mul(smob,om3));
                float mrat=tc_mul(tc_mul(tc_mul(smob,m0),m0),m0);
                float slam1=tc_mul(m0,lam0);
                float slam2=tc_mul(m0,lam1);
                for(int n=0;n<nrbins;n++) {
                    x=tc_mul(am_s,tc_pow(xxds[n],bm_s));
                    rayleigh_soak_wetgraupel(x,((double)(ocms)),((double)(obms)),fmelt_s,melt_outside_s,m_w_0,m_i_0,lamda_radar,cback,mixingrulestring_s,matrixstring_s,inclusionstring_s,hoststring_s,hostmatrixstring_s,hostinclusionstring_s);
                    f_d=tc_mul(mrat,(tc_add(tc_mul(kap0,tc_exp(tc_mul((-slam1),xxds[n]))),tc_mul(tc_mul(kap1,tc_pow((tc_mul(m0,xxds[n])),mu_s)),tc_exp(tc_mul((-slam2),xxds[n]))))));
                    eta=tc_add(eta,tc_mul(tc_mul(tc_mul(f_d,cback),simpson[n]),xdts[n]));
                }
                ze_snow=tc_sngl(tc_mul(tc_div(lamda4,(tc_mul(pi5,k_w))),eta));
            }
            if(graupel(k)&&graupel(melt)) {
                const float rg=tc_mul(at(a_qg,k),density(k));
                double fmelt_g=tc_max(0.05e0,tc_min(tc_sub(1.0e0,tc_div(rg,tc_mul(at(a_qg,melt),density(melt)))),0.99e0));
                eta=0.e0;
                double lamg=tc_div(1.f,ilamg[j]);
                for(int n=0;n<nrbins;n++) {
                    x=tc_mul(am_g,tc_pow(xxdg[n],bm_g));
                    rayleigh_soak_wetgraupel(x,((double)(ocmg)),((double)(obmg)),fmelt_g,melt_outside_g,m_w_0,m_i_0,lamda_radar,cback,mixingrulestring_g,matrixstring_g,inclusionstring_g,hoststring_g,hostmatrixstring_g,hostinclusionstring_g);
                    f_d=tc_mul(tc_mul(n0_g[j],tc_pow(xxdg[n],mu_g)),tc_exp(tc_mul((-lamg),xxdg[n])));
                    eta=tc_add(eta,tc_mul(tc_mul(tc_mul(f_d,cback),simpson[n]),xdtg[n]));
                }
                ze_graupel=tc_sngl(tc_mul(tc_div(lamda4,(tc_mul(pi5,k_w))),eta));
            }
        }
        dbz[j]=tc_mul(10.f,tc_log10(tc_mul((tc_add(tc_add(ze_rain,ze_snow),ze_graupel)),1.e18)));
    }
}
};
// MPAS mpas_atmphys_driver_microphysics.F:738-792: the 1 km reflectivity and its running maximum.
extern "C" __global__ void mpas_thompson_radar_1km(
    const float* qv,const float* qr,const float* nr,const float* qs,const float* qg,
    const float* th,const float* pii,const float* p,const float* z,const float* dz,
    float* refl_1km,float* refl_1km_max,float* refl,int nz,int columns)
{
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=columns)return;
    // The last level centre below 1 km and the one over it; centres rise with the level.
    int kp=0;float z1=tc_mul(0.5f,dz[col]),z2=z1;
    bool below=true;
    for(int k=1;k<nz&&below;k++) {
        z2=tc_add(tc_sub(z[k*columns+col],z[col]),tc_mul(0.5f,dz[k*columns+col]));
        below=z2<1000.0f;
        if(below&&k<nz-1) {kp=k;z1=z2;}
    }
    ThompsonLevels m;
    m.a_qv=qv;m.a_qr=qr;m.a_nr=nr;m.a_qs=qs;m.a_qg=qg;m.a_th=th;m.a_pii=pii;m.a_p=p;m.stride=columns;m.column=col;
    // Without rain, snow or graupel a level is 10*log10(3.e-4), under the floor.
    float dbz[2]={-35.0f,-35.0f};
    if(m.rain(kp)||m.snow(kp)||m.graupel(kp)||m.rain(kp+1)||m.snow(kp+1)||m.graupel(kp+1)) {
        m.two_levels(kp,nz,dbz);
        for(int j=0;j<2;j++) dbz[j]=tc_max(-35.0f,dbz[j]);
    }
    float w1=tc_div((tc_sub(z2,1000.0f)),(tc_sub(z2,z1)));float w2=tc_sub(1.0f,w1);
    refl_1km[col]=tc_add(tc_mul(w1,dbz[0]),tc_mul(w2,dbz[1]));
    refl_1km_max[col]=tc_max(refl_1km_max[col],refl_1km[col]);
    // Between files the other levels hold the last formed column, which nothing reads.
    refl[kp*columns+col]=dbz[0];refl[(kp+1)*columns+col]=dbz[1];
}
''' + _END

FIELDS = ('qv', 'qr', 'nr', 'qs', 'qg', 'th', 'pii', 'p', 'z', 'dz')
OUTPUTS = ('refl10cm_1km', 'refl10cm_1km_max')


def cuda_source(device_math_source: str, numerics: str | None = None) -> str:
    """The kernel's translation unit: thompson_v842's text up to this kernel, which stands in the step driver's place."""
    from . import thompson_v842 as thompson
    text = thompson.cuda_source(device_math_source=device_math_source, max_levels=1, driver=SOURCE, numerics=numerics)
    if text.count(_END) != 1:
        raise ValueError('the 1 km reflectivity kernel is not in the composed Thompson text exactly once')
    return text[:text.index(_END) + len(_END)]


@lru_cache(maxsize=None)
def _module(device: int, device_math_source: str):
    import cupy as cp
    from . import thompson_v842 as thompson
    with cp.cuda.Device(device):
        return thompson.compile_module(cuda_source(device_math_source))


def launch(fields: Mapping, diagnostics: Mapping, *, device_math_source: str) -> None:
    """Form ``refl10cm_1km`` of this step, and ``refl10cm`` at the two levels it is interpolated from; raise
    ``refl10cm_1km_max`` with it."""
    import cupy as cp
    nz, columns = fields['qv'].shape
    if nz < 2:
        raise ValueError('MPAS radar interpolation needs at least two levels')
    device = fields['qv'].device.id
    arrays = [(name, fields[name], (nz, columns)) for name in FIELDS]
    arrays += [(name, diagnostics[name], (columns,)) for name in OUTPUTS]
    arrays += [('refl10cm', diagnostics['refl10cm'], (nz, columns))]
    for name, a, shape in arrays:
        if a.shape != shape or a.dtype != cp.float32 or not a.flags.c_contiguous or a.device.id != device:
            raise ValueError(f'{name}: the 1 km reflectivity needs level-first float32 arrays on one device')
    _module(device, device_math_source).get_function(KERNEL)(
        ((columns + 127) // 128,), (128,), (*(a for _, a, _ in arrays), np.int32(nz), np.int32(columns)))
