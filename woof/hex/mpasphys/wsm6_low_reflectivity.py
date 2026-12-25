"""WSM6's reflectivity at 1 km above ground, formed on every step from the two levels that bracket it.

The running maxima ``refl10cm_1km_max``, ``wind02_max`` and ``wind02_integral_max`` sample the reflectivity around 1 km on
every step (streams_output_v842 REFLECTIVITY_MAXIMA), and the scheme forms it only on the steps an output stream reads.
Forming WSM6's whole column on every step more than doubled a 3 km run (59,327 columns, 18 s steps: 18.8 to 40.8 s of
stepping per forecast hour).  This forms the two levels alone, as thompson_low_reflectivity does for Thompson: a column
with no rain, snow or graupel there leaves at once.

The statements are refl10cm_wsm6's (mp_wsm6.F90:2304-2441) for one level, on wsm6_v842's own support, functions and
initialized scheme state, without a per-level array.  Only the melting level comes from the column above: the highest
rain level above freezing with snow or graupel over it.  In strict numerics the values are the column's to the bit.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

KERNEL = 'wsm6_radar_1km'
SOURCE = r'''
// The initialized scheme state (mp_wsm6.F90:73-189), once per constants; every column reads it.
__device__ __align__(16) unsigned char wsm6_low_state_bytes[sizeof(Wsm6State)];
extern "C" __global__ void wsm6_low_state(const float *c,int hail,int *status) {
 if(blockIdx.x || threadIdx.x)return;
 Wsm6State S{};state_parameters(S);int err=0;
 mp_wsm6_init(S,c[15],c[16],100.f,c[17],c[2],hail,err);
 S.workspace=nullptr;*(Wsm6State*)wsm6_low_state_bytes=S;*status=err;
}
struct Wsm6Levels {
 const float *v,*pi;int nz,nc,i;
 __device__ __forceinline__ float at(int n,int k) const {return v[((long long)n*nz+k)*nc+i];}
 __device__ __forceinline__ float temperature(int k) const {return mul(at(0,k),pi[(long long)k*nc+i]);}
 __device__ __forceinline__ float density(int k) const {
  float qv=mp_max(at(1,k),1.e-10f);
  return div(mul(0.622f,at(8,k)),mul(mul(287.f,temperature(k)),add(qv,0.622f)));
 }
 __device__ __forceinline__ bool rain(int k) const {return at(4,k)>1.e-9f;}
 __device__ __forceinline__ bool snow(int k) const {return at(5,k)>1.e-9f;}
 __device__ __forceinline__ bool graupel(int k) const {return at(6,k)>1.e-9f;}
};
// Reflectivity of one level (dBZ, before the -35 floor); melt is the melting level, or 0.
__device__ float wsm6_level_dbz(Wsm6State &S,const Wsm6Levels &m,int k,int melt) {
 double cback,x,eta,f_d;
 float ze_rain=1.e-22f,ze_snow=1.e-22f,ze_graupel=1.e-22f;
 const float rho=m.density(k);
 if(m.rain(k)) {
  float rr=mul(m.at(4,k),rho);
  double n0_r=S.n0r;
  double lamr=mp_pow(div(mul(mul(S.xam_r,S.xcrg[2]),n0_r),rr),div(1.f,S.xcre[0]));
  double ilamr=div(1.f,lamr);
  ze_rain=mul(mul(n0_r,S.xcrg[3]),mp_pow(ilamr,S.xcre[3]));
 }
 if(m.snow(k)) {
  float temp_c=mp_min(sub(m.temperature(k),273.15f),(-0.001f));
  float rs=mul(m.at(5,k),rho);
  double n0_s=mp_min(S.n0smax,mul(S.n0s,mp_exp(mul((-S.alpha),temp_c))));
  double lams=mp_pow(div(mul(mul(S.xam_s,S.xcsg[2]),n0_s),rs),div(1.f,S.xcse[0]));
  double ilams=div(1.f,lams);
  ze_snow=mul(mul(mul(mul(mul(mul(mul(div(0.176f,0.93f),div(6.0f,S.pi)),div(6.0f,S.pi)),div(S.xam_s,900.0f)),div(S.xam_s,900.0f)),n0_s),S.xcsg[3]),mp_pow(ilams,S.xcse[3]));
  if(k<melt && m.snow(melt)) {
   double fmelt_s=mp_max(mp_min(sub(1.0e0,div(rs,mul(m.at(5,melt),m.density(melt)))),0.99e0),0.005e0);
   eta=0.e0;
   lams=div(1.f,ilams);
   for(int n=0;n<S.nrbins;++n) {
    x=mul(S.xam_s,mp_pow(S.xxds[n],S.xbm_s));
    rayleigh_soak_wetgraupel(S,x,(double)(S.xocms),(double)(S.xobms),fmelt_s,S.melt_outside_s,S.m_w_0,S.m_i_0,S.lamda_radar,cback,S.mixingrulestring_s,S.matrixstring_s,S.inclusionstring_s,S.hoststring_s,S.hostmatrixstring_s,S.hostinclusionstring_s);
    f_d=mul(mul(n0_s,mp_pow(S.xxds[n],S.xmu_s)),mp_exp(mul((-lams),S.xxds[n])));
    eta=add(eta,mul(mul(mul(f_d,cback),S.simpson[n]),S.xdts[n]));
   }
   ze_snow=(float)(mul(div(S.lamda4,mul(S.pi5,S.k_w)),eta));
  }
 }
 if(m.graupel(k)) {
  float rg=mul(m.at(6,k),rho);
  double n0_g=S.n0g;
  double lamg=mp_pow(div(mul(mul(S.xam_g,S.xcgg[2]),n0_g),rg),div(1.f,S.xcge[0]));
  double ilamg=div(1.f,lamg);
  ze_graupel=mul(mul(mul(mul(mul(mul(mul(div(0.176f,0.93f),div(6.0f,S.pi)),div(6.0f,S.pi)),div(S.xam_g,900.0f)),div(S.xam_g,900.0f)),n0_g),S.xcgg[3]),mp_pow(ilamg,S.xcge[3]));
  if(k<melt && m.graupel(melt)) {
   double fmelt_g=mp_max(mp_min(sub(1.0e0,div(rg,mul(m.at(6,melt),m.density(melt)))),0.99e0),0.005e0);
   eta=0.e0;
   lamg=div(1.f,ilamg);
   for(int n=0;n<S.nrbins;++n) {
    x=mul(S.xam_g,mp_pow(S.xxdg[n],S.xbm_g));
    rayleigh_soak_wetgraupel(S,x,(double)(S.xocmg),(double)(S.xobmg),fmelt_g,S.melt_outside_g,S.m_w_0,S.m_i_0,S.lamda_radar,cback,S.mixingrulestring_g,S.matrixstring_g,S.inclusionstring_g,S.hoststring_g,S.hostmatrixstring_g,S.hostinclusionstring_g);
    f_d=mul(mul(n0_g,mp_pow(S.xxdg[n],S.xmu_g)),mp_exp(mul((-lamg),S.xxdg[n])));
    eta=add(eta,mul(mul(mul(f_d,cback),S.simpson[n]),S.xdtg[n]));
   }
   ze_graupel=(float)(mul(div(S.lamda4,mul(S.pi5,S.k_w)),eta));
  }
 }
 return mul(10.f,mp_log10(mul(add(add(ze_rain,ze_snow),ze_graupel),1.e18)));
}
// mpas_atmphys_driver_microphysics.F:690-740 at 1 km.  refl is written at the two levels alone: between files its other
// levels hold the last formed column, which nothing reads.
extern "C" __global__ void wsm6_radar_1km(int nz,int nc,int ns,const float *v,const float *pi,const float *zgrid,
 float *refl,float *refl_1km) {
 const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ns)return;
 // The last level centre below 1 km and the one over it; centres rise with the level.
 int kp=0;float z1=0.f,z2=0.f;
 bool below=true;   // the loops here end by their own test (one_way_out)
 for(int k=0;k<nz&&below;++k) {
  float low=zgrid[(long long)k*nc+i],top=zgrid[(long long)(k+1)*nc+i];
  z2=add(sub(low,zgrid[i]),mul(.5f,sub(top,low)));
  if(k==0) {z1=z2;continue;}
  below=z2<1000.f;
  if(below&&k<nz-1) {kp=k;z1=z2;}
 }
 const Wsm6Levels m{v,pi,nz,nc,i};
 // Without rain, snow or graupel a level is 10*log10(3.e-4), under the floor.
 float dbz[2]={-35.f,-35.f};
 const bool ice=m.snow(kp)||m.graupel(kp)||m.snow(kp+1)||m.graupel(kp+1);
 if(ice||m.rain(kp)||m.rain(kp+1)) {
  Wsm6State &S=*(Wsm6State*)wsm6_low_state_bytes;
  int melt=0;   // mp_wsm6.F90:2355-2364
  if(ice) for(int k=nz-2;k>=kp&&!melt;--k)
   if(m.rain(k)&&(m.snow(k+1)||m.graupel(k+1))&&m.temperature(k)>273.15f) melt=k+1;
  for(int j=0;j<2;++j) dbz[j]=mp_max(wsm6_level_dbz(S,m,kp+j,melt),-35.f);
 }
 float w1=div(sub(z2,1000.f),sub(z2,z1)),w2=sub(1.f,w1);
 refl[(long long)kp*nc+i]=dbz[0];refl[(long long)(kp+1)*nc+i]=dbz[1];
 refl_1km[i]=add(mul(w1,dbz[0]),mul(w2,dbz[1]));
}
'''


def cuda_source(device_math_header: str, numerics: str | None = None) -> str:
    """The kernels' translation unit: the start frame's own (wsm6_refl_start_v842) with these entries in place of its."""
    from . import wsm6_refl_start_v842 as start
    text = start.source(device_math_header, 2, numerics=numerics)
    if not text.endswith(start.START_RADAR_SOURCE):
        raise ValueError('the WSM6 start reflectivity unit no longer ends with its own entries')
    return text[:-len(start.START_RADAR_SOURCE)] + SOURCE


@lru_cache(maxsize=None)
def _kernels(device: int, device_math_header: str):
    from . import wsm6_v842 as wsm6
    return wsm6._compile_cuda(cuda_source(device_math_header), ('wsm6_low_state', KERNEL))


#: Constants the state on a card was initialized from (one state per loaded module).
_READY: dict = {}


def launch(v, pi, fields, constants, *, solve_cells, hail_opt, device_math_header, host_constants=None):
    """Form ``refl10cm_1km``, and ``refl10cm`` at the two levels it is interpolated from, after the scheme."""
    import cupy as cp
    _, nz, nc = v.shape
    if nz < 2:
        raise ValueError('MPAS radar interpolation needs at least two levels')
    device = v.device.id
    state, kernel = _kernels(device, device_math_header)
    host = np.asarray(cp.asnumpy(constants) if host_constants is None else host_constants, dtype=np.float32)
    key = (host.tobytes(), int(hail_opt))
    if _READY.get(kernel.ptr) != key:
        status = cp.zeros(1, cp.int32)
        state((1,), (1,), (constants, np.int32(hail_opt), status))
        if int(status.get()[0]):
            raise RuntimeError(f'MPAS WSM6 status {int(status.get()[0])}')
        _READY[kernel.ptr] = key
    kernel(((int(solve_cells) + 127) // 128,), (128,), (
        np.int32(nz), np.int32(nc), np.int32(solve_cells), v, pi, fields['zgrid'], fields['refl10cm'], fields['refl10cm_1km']))
