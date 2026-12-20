"""RUC water test helpers for the native nine-level implicit moisture solve.

Use the model's FP32 elimination and evaluate the two boundary fluxes
independently in FP64. Water may leave through the fixed deepest level.
The interior face flux is the diffusion term plus the arithmetic mean
of the two hydraulic fluxes. Positive means downward.
"""
import ctypes
import subprocess

import numpy as np

from check_ruc_canopy import HEAD, TAIL, sources
from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc

Z = np.array([0., .01, .04, .10, .30, .60, 1., 1.60, 3.], dtype='f').astype('d')
DZ = np.diff(np.r_[0., (Z[:-1]+Z[1:])*.5, Z[-1]])


def build(folder, reference):
    text = ruc.forecast_source() if hasattr(ruc, "forecast_source") else ruc.CUDA_SOURCE
    part = text[text.rindex("RUCDEV void land_soilmoist("):].split("\nRUCDEV ",1)[0]
    soil = """
#define RUCDEV
#define gfk_pow powf
template<typename T> T ruc_min(T x,T y){return fminf(x,y);}
struct Tables { int targetcell = -1; };
template<class T> struct FArray {
  T *p;
  int stride = 1;
  T& operator()(int i) { return p[(i-1)*stride]; }
};
struct Arena {
  float data[24];
  int used = 0;
  template<class T> FArray<T> alloc(int lo,int n){
    auto p=data+used; used+=n; return {p};
  }
};
struct ArenaScope { ArenaScope(Arena&, int){} };
""" + part + """
extern "C" void step(float** p,float dt,int n) {
  Tables tb;
  float Z[]={0.f,.01f,.04f,.10f,.30f,.60f,1.f,1.60f,3.f};
  float zh[9]={}, d[14], d2[7];
  for(int k=1;k<9;++k) zh[k]=(Z[k-1]+Z[k])*.5f;
  for(int k=1;k<8;++k){
    float x=(dt*.5f)/(zh[k+1]-zh[k]);
    d[2*k-2]=x/(Z[k]-Z[k-1]);
    d[2*k-1]=x/(Z[k+1]-Z[k]);
    d2[k-1]=x;
  }
  for(int i=0;i<n;++i){
    Arena arena;
    for(int k=i;k<9*n;k+=n) p[17][k]=p[18][k]=p[4][k];
    land_soilmoist(tb,arena,dt,9,14,{d},{d2},.917f,{Z},{zh},{p[0]+i,n},{p[1]+i,n},
        p[5][i],p[5][i],0,0,p[7][i],p[8][i],p[9][i],{p[2]+i,n},p[10][i],0,0,
        {p[3]+i,n},p[11][i],0,1,i,p[13][i],0,p[14][i],p[15][i],p[16][i],p[23][i],
        {p[17]+i,n},{p[18]+i,n},p[19][i],p[20][i],p[21][i],p[22][i]);
  }
}
"""
    library = folder/'ruc.so'
    subprocess.run(['c++', '-x', 'c++', '-std=c++17', '-ffp-contract=off',
                    '-O3', '-fPIC', '-shared', '-o', library, '-'],
                   input=HEAD+sources()[int(reference)]+TAIL+soil, text=True, check=True)
    lib = ctypes.CDLL(str(library))
    lib.run.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
    lib.step.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int]
    lib.run.restype = lib.step.restype = None
    return lib


class Soil:
    """Use a homogeneous unfrozen soil and prescribed atmospheric forcing."""
    def __init__(self, initial):
        _, n = initial.shape
        p = np.zeros((24, 9, n), dtype='f')
        p[0] = 1.e-7       # diffusivity, m2/s
        p[1] = 1.5e-7      # hydraulic coefficient, m/s
        p[4] = initial
        p[5, 0] = .010     # saturated humidity
        p[7, 0] = .008     # air humidity
        p[9, 0] = .007     # exchange speed
        p[12, 0] = 1.      # resistance multiplier
        p[13, 0] = .49     # porosity
        p[14, 0] = .32     # reference water
        p[15, 0] = 3.4341e-6
        p[16, 0] = .001    # density ratio
        self.p = p
        self.ptr = np.array([a.ctypes.data for a in p], dtype=np.uintp)

    def stored(self):
        return DZ @ self.p[4].astype('d') * 1000

    def advance(self, lib, dt, canopy, cover):
        p = self.p
        n = p.shape[2]
        p[2, 1:5] = -1.e-8 * cover
        p[8, 0] = -canopy[:, 2]
        p[10, 0] = np.where(canopy[:, 1] > 0, 0., canopy[:, 3])
        p[11, 0] = cover
        lib.step(self.ptr.ctypes.data, dt, n)
        p[4] = p[17]
        q = p[4].astype('d')
        # The top equation uses a moisture-limited evaporation rate.
        evap = ((1.-cover.astype('d'))*float(p[9,0,0])*float(p[16,0,0]) *
                float(p[5,0,0]-p[7,0,0])*q[0]/float(p[14,0,0]))
        # Row 8 of the tridiagonal system uses the deepest value as a
        # fixed boundary condition. There is no ninth prognostic row.
        drainage = (float(p[0,7,0]) * (q[7]-q[8]) / (Z[8]-Z[7]) +
                    .5 * float(p[1,7,0]) * (q[7]+q[8]))
        return {
            'evap': evap * (dt*1000),
            'root': -p[2].sum(0,dtype='d') * (dt*1000),
            'drain': drainage * (dt*1000),
            'surface_runoff': p[20,0].astype('d') * (dt*1000),
            'subsurface_runoff': p[21,0].astype('d') * (dt*1000),
            'soil_input': (-p[8,0].astype('d')*dt + p[10,0]) * 1000,
        }
