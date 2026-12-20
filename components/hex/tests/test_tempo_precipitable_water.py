"""After TEMPO, precipitable water integrates a mixing ratio on *dry* mass."""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import (tempo_phase_v303, tempo_phase_v325,
                                   tempo_v303, tempo_v325)
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist

DECK = "&physics\nconfig_physics_suite='hrrrv5'\n/"


def _kernel(source):
    start = source.index('extern "C" __global__ void tempo_precip(')
    return source[start:source.index("\n}", start) + 2]


def _runner(source, path):
    """Run the generated CUDA column body as scalar C++ with the same float operations."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler needed for scalar replay")
    program = """
    #include <algorithm>
    #define __global__
    struct {int x;} blockIdx{0},blockDim{1},threadIdx{0};
    float tmax(float a, float b){return std::max(a,b);}
    """ + _kernel(source) + """
    extern "C" void run(int nz,int nc,float *q,float *dry,float *dz,float *diag){
        float *f[20]={}, *s[10], *d[13];
        f[4]=q; f[18]=dry; f[3]=dz;
        for(int i=0;i<13;i++) d[i]=diag+i*nc;
        for(int i=0;i<10;i++) s[i]=diag+(13+i)*nc;
        for(int i=0;i<nc;i++){
            threadIdx.x=i;
            tempo_precip(f,s,d,nullptr,nz,nc,1,0,0.f);
        }
    }
    """
    subprocess.run([compiler, "-shared", "-fPIC", "-O2", "-ffp-contract=off", "-std=c++17",
                    "-x", "c++", "-", "-o", path], input=program, text=True, check=True)
    run = ctypes.CDLL(str(path)).run
    run.argtypes = [ctypes.c_int, ctypes.c_int] + [np.ctypeslib.ndpointer(
        dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")] * 4
    run.restype = None
    return run


def test_tempo_dry_column(tmp_path):
    # tempo_from has already recovered dry density from the vertical coordinate.
    assert "f[18][x]=mesh[0][x]*m[14][x];" in tempo_v303._MPAS
    corr = route_namelist(DECK, physics_mode="correct").corrections
    run = _runner(tempo_v325.warp_source("// header\n", corrections=corr), tmp_path / "p.so")
    qv = np.array([[.018, .01], [.012, 0]], np.float32)
    dry = np.array([[1, 1], [.5, 1]], np.float32)
    dz = np.full_like(dry, 1024)
    diag = np.zeros((23, 2), np.float32)
    run(2, 2, qv, dry, dz, diag)
    np.testing.assert_array_equal(diag[0], (qv * dry * dz).sum(axis=0))


@pytest.mark.parametrize("mod,phase", [(tempo_v303, tempo_phase_v303), (tempo_v325, tempo_phase_v325)])
def test_tempo_dry_column_only_in_correct_mode(mod, phase):
    active = route_namelist(DECK, physics_mode="correct").corrections
    assert "TP8" in active
    skip = route_namelist(DECK, physics_mode="correct", correct_skip=("TP8",)).corrections
    assert skip == active - {"TP8"}
    old = _kernel(tempo_v303._MPAS)
    new = old.replace("f[18][x]/(1.0f+f[4][x])", "f[18][x]")
    assert new != old
    for fn in (mod.cuda_source, mod.warp_source, phase.tail_source):
        for ids, expected in (((), old), (skip, old), (active, new)):
            assert _kernel(fn("// header\n", max_levels=59, corrections=ids)) == expected
