"""Rain on cold, patchy snow warms the ground to 0 C and no further (the MPAS suites' Noah land surface).

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13, `regional --point 47,11 --source ifs`, Tyrol, 20 Dec 2026): Noah froze all the
rain that fell on ground below freezing and gave its latent heat to the surface, so spots of the 2 m map stood 10 to 20 K
over their surroundings in the rain. The kernel's own text is compiled for the CPU here and stepped on one column.
"""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex import numerics
from woof.hex.mpasphys import noah_v842 as noah

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ to compile the kernel text for the CPU")

HEAD = """#include <cmath>
#define __device__
#define __global__
#define AD(a,b) ((float)((a)+(b)))
#define SU(a,b) ((float)((a)-(b)))
#define MU(a,b) ((float)((a)*(b)))
#define DV(a,b) ((float)((a)/(b)))
#define __fsqrt_rn sqrtf
#define r_pow powf
#define r_log logf
#define r_log10 log10f
#define r_exp expf
#define r_atan atanf
"""
CALL = """
extern "C" void step(float* x) {
  static NoahTables t; t.RD=287.04f; t.SIGMA=5.67e-8f; t.CPH2O=4.218e3f; t.CPICE=2.106e3f; t.LSUBF=3.335e5f; t.error=0;
  float rain=x[0], air=x[1], T1=x[2], ESD=x[3], cover=x[4], dt=x[5], FDOWN=x[6];
  float P=90000.f, CH=0.01f, Q2=0.0042f, T2V=air*(1.f+0.61f*Q2), TH2=air+0.1f, T24, SSOIL=0.f, Q2SAT=0.0048f, ETP, RCH, EPSCA, RR;
  bool SNOWNG=false, FRZ=(T1<=273.15f)&&rain>0.f, UA=false;
  float DQS=0.00035f, FLX2, EM=0.98f, AO=1.f, ALB=0.3f, SOL=50.f, FVB=0, GAMA=0, STC[4]={273.f,274.f,276.f,279.f}, ETPN=0, FLX4=0;
  float SNOWH=ESD*5.f;
  if (FRZ) { ESD += rain*dt*0.001f; SNOWH += rain*dt*0.001f*5.f; }
  float PRCPF = FRZ ? 0.f : rain;
  float start=ESD;
  noah_penman(t,air,P,CH,T2V,TH2,rain,FDOWN,T24,SSOIL,Q2,Q2SAT,ETP,RCH,EPSCA,RR,SNOWNG,FRZ,DQS,FLX2,EM,ESD,T1,cover,AO,ALB,SOL,FVB,GAMA,STC[0],ETPN,FLX4,UA);
  float ETA=0,SMC[4]={.3f,.3f,.3f,.3f},SMAX=.45f,SWLT=.08f,SREF=.3f,SDRY=.08f,CMC=0,CMAX=5e-4f,SB=-2.f,DF1=0.6f,F1=0,BEXP=5.f,PC=0.3f,CF=0.5f,DENS=0.2f;
  float H2O[4]={.28f,.28f,.3f,.3f},SLOPE=.1f,KDT=2.f,FZ=.15f,PSI=.3f,Z[4]={-.1f,-.4f,-1.f,-2.f},DW=1e-5f,DK=5e-6f,TB=280.f,ZB=-8.f,SHD=.5f;
  float R1=0,R2=0,R3=0,ED=0,EC=0,ET[4]={0,0,0,0},ETT=0,MELT=0,RT[4]={.1f,.3f,.6f,0},QZ=.4f,FX=2.f,CS=2e6f,BETA=0,DRIP=0,DEW=0,FLX1=0,FLX3=0,ESN=0,ETNS=0,RIB=0;
  float SF=0,INF=0,EP=0,QP=0,HC=0; int N=4,ROOT=3,URB=13,VEG=5,SOIL=6,OPT=1,FAS=0;
  noah_snopac(t,ETP,ETA,rain,PRCPF,SNOWNG,SMC,SMAX,SWLT,SREF,SDRY,CMC,CMAX,N,dt,SB,DF1,Q2,T1,air,T24,TH2,FDOWN,F1,SSOIL,STC,EPSCA,P,BEXP,PC,RCH,RR,CF,cover,ESD,DENS,SNOWH,H2O,SLOPE,KDT,FZ,PSI,Z,DW,DK,TB,ZB,SHD,R1,R2,R3,ED,EC,ET,ETT,ROOT,MELT,RT,QZ,FX,CS,BETA,DRIP,DEW,FLX1,FLX2,FLX3,ESN,ETNS,EM,RIB,SOL,URB,VEG,ETPN,FLX4,UA,SF,INF,EP,SOIL,OPT,QP,FAS,HC);
  x[7]=T1; x[8]=FLX2; x[9]=ESD; x[10]=SNOWH; x[11]=start;
  x[12]=((SMC[0]-.3f)*.1f+(SMC[1]-.3f)*.3f+(SMC[2]-.3f)*.6f+(SMC[3]-.3f)*1.f)*1000.f+(R1+R2+R3)*1000.f*dt+CMC*1000.f; x[13]=t.error; x[14]=ESN*dt; x[15]=MELT;
}
"""


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    def build(mode):
        core = noah._CORE_CUDA if mode == "strict" else noah._rain_freezing_source(noah._CORE_CUDA, "fast")
        where = tmp_path_factory.mktemp(mode)
        (where / "column.cpp").write_text(HEAD + core + CALL)
        subprocess.run(["g++", "-O1", "-w", "-fPIC", "-shared", "-o", str(where / "column.so"), str(where / "column.cpp")], check=True)
        call = ctypes.CDLL(str(where / "column.so")).step

        def run(*, rain_mm_h, air=276.0, ground=272.5, snow_mm=1.0, cover=0.05, dt=18.0, down=330.0):
            x = np.zeros(16, np.float32)
            x[:7] = rain_mm_h / 3600.0, air, ground, snow_mm / 1000.0, cover, dt, down
            call(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            assert x[13] == 0
            return dict(zip(("t1", "flx2", "esd", "snowh", "esd_with_rain", "into_ground_mm"), map(float, x[7:13])),
                        water_mm=rain_mm_h / 3600.0 * dt)
        return run
    return build("strict"), build("fast")


@pytest.mark.parametrize("rain", [2.0, 10.0, 25.0])
def test_rain_on_cold_patchy_snow_stops_at_freezing(step, rain):
    native, fixed = (run(rain_mm_h=rain, air=273.6, down=290.0) for run in step)
    # The heaviest rain is itself warmer than the ground and brings it a little above, never over the air.
    assert 273.10 <= fixed["t1"] <= 273.62 and native["t1"] > 273.15 + 0.7 * rain, (native, fixed)
    assert -3.335e5 * rain / 3600.0 - 1 < fixed["flx2"] <= 0.0
    # The rain that did not freeze left the snow for the ground: the water is all there.
    frozen = fixed["flx2"] / -3.335e5 * 18.0
    assert fixed["esd"] * 1000.0 <= 1.0 + frozen + 1e-3
    assert fixed["into_ground_mm"] >= 0.9 * (fixed["water_mm"] - frozen) - 0.01


def test_ground_that_stays_frozen_keeps_its_bytes(step):
    native, fixed = (run(rain_mm_h=0.5, air=270.0, ground=262.0, snow_mm=40.0, cover=1.0, down=220.0) for run in step)
    assert native["t1"] < 273.15 and native["flx2"] == fixed["flx2"]
    assert native["t1"] == pytest.approx(fixed["t1"], abs=0.05) and native["esd"] == pytest.approx(fixed["esd"], rel=1e-4)


def test_no_rain_keeps_every_byte(step):
    for ground in (262.0, 272.5, 274.0):
        native, fixed = (run(rain_mm_h=0.0, ground=ground) for run in step)
        assert native == fixed


def test_strict_numerics_keeps_the_native_text(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert noah._rain_freezing_source(noah._CORE_CUDA) == noah._CORE_CUDA
    monkeypatch.setattr(numerics, "_mode", "fast")
    changed = noah._rain_freezing_source(noah._CORE_CUDA)
    assert changed != noah._CORE_CUDA and changed == noah._rain_freezing_source(noah._CORE_CUDA, "fast")
    assert noah._rain_freezing_source(noah._CORE_CUDA, "strict") == noah._CORE_CUDA
