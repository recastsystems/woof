"""Check RUC canopy interception and transfer to the snowpack and soil.

Replay emitted FP32 arithmetic on the host with prescribed precipitation,
canopy load and snow depth. The bare soil call consumes drip as a depth.
With snow, both tile calls consume infwater as a rate and neither gets
the original drip. This tests the handoff, before any soil fluxes.
"""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc


def sources():
    def part(code):
        return ('float intwratio;\n' +
                code[code.index('drip = 0.f; // L1610'):code.index('if ((snhei > 0.0f)) { // L1657')])
    return part(ruc.forecast_source() if hasattr(ruc, "forecast_source") else ruc.CUDA_SOURCE), part(ruc.CUDA_SOURCE)


def grid(path, month):
    if path.suffix == '.npz':
        with np.load(path) as f:
            return (f['areaCell'], f['xland'][0] == 1, f['greenfrac'][:, month]*.01,
                    f['lai12m'][:, month], path.name)
    import netCDF4
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        return (f['areaCell'][:], f['xland'][0] == 1, f['greenfrac'][:, month]*.01,
                f['lai12m'][:, month], path.name)


HEAD = """
#include <cmath>
using real=float;
#define __fadd_rn(a,b) ((a)+(b))
#define __fsub_rn(a,b) ((a)-(b))
#define __fmul_rn(a,b) ((a)*(b))
#define __fdiv_rn(a,b) ((a)/(b))
#define ruc_expf_glibc expf
#define gfk_exp_fma expf
#define GPUWM_SNOW_WRF461
template<typename T> T ruc_max(T x,T y){return fmaxf(x,y);}
extern "C" void run(int n,float delt,const float *inputs,float *out){
 for (int i=0;i<n;++i){
    const float *a=inputs+8*i;
    const float vegfrac=a[0],lai=a[1],prcpms=a[2],sat=a[3];
    float cst=a[4],snwe=a[5],newsn=a[6],snow_mosaic=a[7];
    float zero=0.f,one=1.f,seaice=0.f,rhowater=1000.f,rhosn=200.f,rhonewsn=100.f;
    float snhei=snwe*5.f, dripliq=0,dripsn=0,dd1=0,interw=0,intersn=0,drip=0,infwater=0;
"""
TAIL = """
    float *b=out+8*i;
    b[0]=cst; b[1]=snwe; b[2]=infwater; b[3]=drip;
    b[4]=interw; b[5]=intersn; b[6]=dripliq; b[7]=dripsn;
 }
}
"""


def run_block(block, dt, inputs):
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp)/'check.so'
        subprocess.run(['c++', '-x', 'c++', '-std=c++17', '-ffp-contract=off',
                        '-O2', '-fPIC', '-shared', '-o', library, '-'],
                       input=(HEAD+block+TAIL).encode(), check=True)
        call = ctypes.CDLL(str(library)).run
        call.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
        call.restype = None
        out = np.empty_like(inputs)
        call(len(inputs), dt, inputs.ctypes.data, out.ctypes.data)
        assert np.isfinite(out).all()
        return out


def check(dt, area, land, veg, lai, label, *, reference=False):
    area = area.ravel().astype('d')
    weight = area * land.ravel() / area.sum()
    assert np.isfinite(weight).all() and weight.sum() > 0
    rows = []
    cases = (
        # name, rain, snow (mm/hour), pack (mm), mosaic, wet, loss of cover
        ('mixed', 4., 2., 1., 1, True, False),
        ('rain_on_snow', 4., 0., 1., 1, True, False),
        ('lost_cover', 0., 0., 0., 1, True, True),
        ('bare', 4., 0., 0., 1, True, False),
        ('dry_canopy', 4., 2., 1., 1, False, False),
        ('solid', 0., 2., 1., 1, True, False),
        ('deep_mixed', 4., 2., 80., 0, True, False),
    )
    for name, rain, snow, pack, mosaic, wet, lost in cases:
        v = veg.ravel()
        a = np.empty((len(v), 8), dtype='f')
        a[:, 0] = v * (0 if lost else 1)
        a[:, 1] = lai.ravel()
        a[:, 2] = rain / 3.6e6
        a[:, 3] = 2e-4
        a[:, 4] = np.where((v > .01) & wet, a[:, 3], 0)
        a[:, 5] = pack / 1000.
        a[:, 6] = snow * dt / 3.6e6
        a[:, 7] = mosaic
        rows.append(a)
    inputs = np.concatenate(rows)
    current, original = sources()
    control = run_block(original, dt, inputs)
    result = control if reference else run_block(current, dt, inputs)
    failures = 0
    for index, (name, *_) in enumerate(cases):
        sl = slice(index*len(area), (index+1)*len(area))
        a = inputs[sl].astype('d')
        b = result[sl].astype('d')
        cst = (b[:, 0]-a[:, 4])*1000
        frozen = (b[:, 1]-a[:, 5])*1000
        to_soil = (b[:, 2]*dt + np.where(b[:, 1] > 0, 0., b[:, 3]))*1000
        falling = (a[:, 2]*dt+a[:, 6])*1000
        delta = cst+frozen+to_soil
        error = delta-falling
        scale = 2**-23 * (1000*(a[:, 4]+a[:, 5]+b[:, 0]+b[:, 1]) +
                          abs(to_soil)+abs(falling))
        bad = int(np.count_nonzero((abs(error) > scale) & (weight > 0)))
        changed = (result[sl].view('u4') != control[sl].view('u4'))
        unrelated = int(changed[:, [0, 1, 3, 4, 5, 6, 7]].sum())
        if index >= 3:
            unrelated += int(changed[:, 2].sum())
        def avg(x):
            return float(weight @ x)
        print(json.dumps(dict(grid=label, cells=len(area), land=int((weight > 0).sum()),
                              area_m2=float(area.sum()), dt=dt, case=name,
                              mode='native' if reference else 'default',
                              canopy_mm=avg(cst), snow_mm=avg(frozen), soil_mm=avg(to_soil),
                              delta_mm=avg(delta), source_mm=avg(falling),
                              residual_mm=avg(error), equivalent_W_m2=avg(error)*2.5e6/dt,
                              screen_mm=avg(scale), violations=bad,
                              changed_rate=int(changed[:, 2].sum()),
                              unrelated_words=unrelated), allow_nan=False))
        failures += bad + unrelated
    if failures:
        raise AssertionError(f'{failures} RUC handoff violations or unrelated changes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--dt', type=float, required=True)
    parser.add_argument('--month', type=int, default=11, choices=range(1, 13))
    parser.add_argument('--reference', action='store_true')
    args = parser.parse_args()
    check(args.dt, *grid(args.path, args.month-1), reference=args.reference)
