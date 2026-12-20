"""The state carries m^3 per kg of dry air. TEMPO uses litres per kg."""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import (tempo_phase_v303, tempo_phase_v325, tempo_refl_v303,
                                   tempo_v303, tempo_v325)
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist

DECK = "&physics\nconfig_physics_suite='hrrrv5'\n/"


def _adapters(source):
    def extract(name):
        start = source.index('extern "C" __global__ void ' + name + '(')
        return source[start:source.index("\n}", start) + 2]
    return extract("tempo_from") + "\n" + extract("tempo_to")


def _replay(source, path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler needed for scalar replay")
    program = """
    #include <cmath>
    #define __global__
    struct {int x;} blockIdx{0},blockDim{1},threadIdx{0};
    float tmax(float a, float b){return fmaxf(a,b);}
    #define mpas_powf powf
    #define tempo_pow powf
    """ + _adapters(source) + """
    extern "C" void run(float *state, float *work, int hail) {
        float *m[16], *f[20], *t[12], *d[10], *mesh[2];
        for(int j=0;j<16;j++) m[j]=state+2*j;
        for(int j=0;j<20;j++) f[j]=work+2*j;
        for(int j=0;j<12;j++) t[j]=work+40+2*j;
        for(int j=0;j<10;j++) d[j]=work+64+2*j;
        float z[]={0,100,300}, zz[]={1,1};
        mesh[0]=zz;mesh[1]=z;
        for(int k=0;k<2;k++){
            threadIdx.x=k;
            tempo_from(m,mesh,d,t,f,2,1,1,hail,461,287);
        }
        threadIdx.x=0;
        // Stand in for a change of volume in the second layer only.
        f[16][1]=0.015625f;
        tempo_to(m,mesh,d,t,f,2,1,1,hail,20,461,287,461.f/287.f,100000,.4f,9.81f,
                 2,nullptr,nullptr);
    }
    """
    subprocess.run([compiler, "-shared", "-fPIC", "-O2", "-ffp-contract=off", "-std=c++17",
                    "-x", "c++", "-", "-o", path], input=program, text=True, check=True)
    run = ctypes.CDLL(str(path)).run
    run.argtypes = [np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")] * 2 + [ctypes.c_int]
    run.restype = None
    return run


@pytest.mark.parametrize("numerics", ["strict", "fast"])
def test_volume_at_both_boundaries(tmp_path, numerics):
    active = route_namelist(DECK, physics_mode="correct").corrections
    run = _replay(tempo_v325.warp_source("// header\n", corrections=active, numerics=numerics), tmp_path / "new.so")
    pinned = _replay(tempo_v303._MPAS, tmp_path / "old.so")
    inputs = np.ones((16, 2), np.float32)
    inputs[12] = 1.e-5
    for hail in (0, 1):
        m, old = inputs.copy(), inputs.copy()
        work, ref = np.zeros((42, 2), np.float32), np.zeros((42, 2), np.float32)
        run(m, work, hail)
        pinned(old, ref, hail)
        if hail:
            assert work[16, 0] == inputs[12, 0] * np.float32(1000)
            np.testing.assert_array_equal(m[12], work[16] * np.float32(.001))
            old[12] = m[12]
            ref[16] = work[16]
        assert m.tobytes() == old.tobytes()
        assert work.tobytes() == ref.tobytes()


@pytest.mark.parametrize("mod,phase", [(tempo_v303, tempo_phase_v303), (tempo_v325, tempo_phase_v325)])
def test_volume_selection(mod, phase):
    active = route_namelist(DECK, physics_mode="correct").corrections
    assert "TP9" in active
    skip = route_namelist(DECK, physics_mode="correct", correct_skip=("TP9",)).corrections
    for fn in (mod.cuda_source, mod.warp_source, phase.tail_source):
        assert _adapters(fn("// header\n", max_levels=59, corrections=skip)) == _adapters(
            fn("// header\n", max_levels=59, corrections=()))
        adapter = _adapters(fn("// header\n", max_levels=59, corrections=active))
        assert "f[16][x]*=1000.0f" in adapter
        assert "m[12][x]*=0.001f" in adapter
    version = 'v3.0.3' if mod is tempo_v303 else 'v3.2.5'
    before = tempo_refl_v303.module_source(59, version, skip)
    after = tempo_refl_v303.module_source(59, version, active)
    assert after != before
    assert after == before.replace('graupel_moments ? qb[x]', 'graupel_moments ? qb[x]*1000.0f')
