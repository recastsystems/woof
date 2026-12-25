"""Thompson's rain-snow table made with the snow moment the scheme steps with (woof.table_kernels.rain_snow).

THE BREAKAGE THIS PREVENTS (3.0.20): WRF's qr_acr_qs works snow's second moment out from its mass through a fit meant for
another mass law; the column takes it straight, rs / am_s.  Between 0 and -2.5 C rain and snow collected each other 14 per
cent too fast and made 24 per cent too much graupel."""
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof import table_kernels

HOST = r'''
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#define GL_TABLE static const
#define GL_FN static inline
#define GL_FMA(a, b, c) std::fma(a, b, c)
GL_FN unsigned long long gl_u(double x) { unsigned long long u; memcpy(&u, &x, 8); return u; }
GL_FN double gl_d(unsigned long long u) { double x; memcpy(&x, &u, 8); return x; }
GL_FN unsigned gl_uf(float x) { unsigned u; memcpy(&u, &x, 4); return u; }
GL_FN float gl_f(unsigned u) { float x; memcpy(&x, &u, 4); return x; }
#include "glibc_libm64.cuh"
#define TT_EXP gl_exp
#define TT_LOG gl_log
#define TT_POW gl_pow
#define TT_POWF gl_powf
#define TT_EXPF gl_expf
#define TT_LOGF gl_logf
#define TT_ATAN atan
#define TT_SQRT sqrt
#define TT_FABS fabs
#define TT_FABSF fabsf
GL_FN double tt_round(double x) { return floor(x + 0.5); }
#define TT_ROUND tt_round
#include "thompson_tables.cuh"
int main(int, char **v) {      // the table, then the snow in the bins for every content and temperature, the bins' sizes and widths
  static TtConst c; tt_setup(&c);
  const long cells = 9 * TT_NS, pairs = 1369;
  std::vector<double> nr(100 * pairs), ns(100 * cells), out(12 * pairs * cells);
  for (long t = 0; t < pairs; ++t) tt_rain(&c, (int)(t % 37), (int)(t / 37), &nr[100 * t]);
  for (long t = 0; t < cells; ++t) tt_snow(&c, (int)(t % TT_NS), (int)(t / TT_NS), &ns[100 * t]);
#pragma omp parallel for schedule(dynamic, 8)
  for (long p = 0; p < pairs; ++p) for (long k = 0; k < cells; ++k) {
    double o[12]; tt_qs_cell(&c, &ns[100 * k], &nr[100 * p], tt_r[p / 37], o);
    for (int q = 0; q < 12; ++q) out[q * pairs * cells + p * cells + k] = o[q];
  }
  FILE *f = fopen(v[1], "wb"); fwrite(out.data(), 8, out.size(), f); fwrite(ns.data(), 8, ns.size(), f);
  fwrite(c.Ds, 8, 100, f); fwrite(c.dts, 8, 100, f); fclose(f); return 0;
}
'''


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """{(axis, moment put right): (sha256, table, size of the snow in the bins)}, built with the host compiler."""
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    if cxx is None:
        pytest.skip("no C++ compiler")
    folder, out = tmp_path_factory.mktemp("rain_snow"), {}
    (folder / "table.cpp").write_text(HOST, encoding="utf-8")
    for axis, (switch, _) in table_kernels.SNOW_MOMENT_SETS.items():
        for own in (False, True):
            exe, data = folder / f"t{axis}{own:d}", folder / f"t{axis}{own:d}.bin"
            subprocess.run([cxx, "-std=c++17", "-O2", "-mfma", "-ffp-contract=off", "-fopenmp", f"-I{table_kernels.FOLDER}",
                            f"-D{switch}=1", *(["-DTT_SNOW_MOMENT=1"] if own else []), str(folder / "table.cpp"), "-o", str(exe)],
                           check=True, capture_output=True)
            subprocess.run([str(exe), str(data)], check=True, env=dict(os.environ, OMP_NUM_THREADS="4"))
            words = np.fromfile(data)
            table, snow, size, width = np.split(words, np.cumsum([12 * 1369 * 9 * axis, 900 * axis, 100]))
            out[axis, own] = (hashlib.sha256(table.tobytes()).hexdigest(), table.reshape(12, 1369, 9, axis),
                              _size(snow.reshape(9, axis, 100), size, width))
    return out


def _size(snow, size, width):
    """Third over second moment of the distribution in the bins, from its tail N ~ D^0.6357 exp(-3.29 D M2/M3)."""
    last = (snow > 1e-250).sum(axis=-1) - 1
    first = last * 9 // 10
    value = lambda n: np.log(np.take_along_axis(snow, n[..., None], -1)[..., 0] / width[n]) - np.float32(0.6357) * np.log(size[n])
    return np.float32(3.29) * (size[last] - size[first]) / (value(first) - value(last))


def _column_size(axis):
    """smoc / smob as the scheme forms it: Field et al. (2005)'s third moment from the second, which is rs / am_s."""
    content = np.array([m * 10.0 ** e for e in range(-6, -2) for m in range(1, 10)] + [1e-2])[-axis:]
    sa = (5.065339, -0.062659, -3.032362, 0.029469, -0.000285, 0.31255, 0.000204, 0.003199, 0.0, -0.015952)
    sb = (0.476221, -0.015896, 0.165977, 0.007468, -0.000141, 0.060366, 0.000079, 0.000594, 0.0, -0.003577)
    t = np.array([-0.01, -5, -10, -15, -20, -25, -30, -35, -40.0])[:, None]
    fit = lambda s: (s[0] + s[1] * t + s[2] * 3 + s[3] * t * 3 + s[4] * t * t + s[5] * 9 + s[6] * t * t * 3 + s[7] * t * 9
                     + s[8] * t ** 3 + s[9] * 27)
    second = content / 0.069
    return 10.0 ** fit(sa) * second ** fit(sb) / second


@pytest.mark.parametrize("axis", [37, 28])
def test_the_pinned_table_holds_the_snow_the_column_has(made, axis):
    digest, table, size = made[axis, True]
    assert digest == table_kernels.SNOW_MOMENT_SETS[axis][1]
    column = _column_size(axis)
    np.testing.assert_allclose(size, column, rtol=1e-3)
    wrf = made[axis, False]                                   # WRF's own words: another size of snow than the column has
    assert wrf[0] != digest and np.abs(wrf[2] / column - 1.0).max() > 0.1
    assert np.isfinite(table).all()


def test_only_a_default_run_reads_it(monkeypatch):
    from woof.core import thompson_closed, thompson_runtime
    for on in (True, False):
        monkeypatch.setattr(thompson_closed, "enabled", lambda on=on: on)
        said = thompson_runtime.snow_moment_table(37)
        assert (said is not None) == on
    monkeypatch.undo()
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    monkeypatch.delenv(thompson_closed.ENV, raising=False)
    monkeypatch.setattr("woof.core.regional_speed._mode_now", lambda: "strict")
    assert thompson_runtime.snow_moment_table(37) is None


@pytest.mark.gpu
@pytest.mark.parametrize("axis", [37, 28])
def test_the_card_makes_the_same_bytes(made, axis):
    """rain_snow holds its own digest; here also the order of the axes it hands on."""
    pytest.importorskip("cupy")
    arrays = table_kernels.rain_snow(axis)
    want = made[axis, True][1]
    for q, array in enumerate(arrays):
        assert array.shape == (axis, 9, 37, 37) and array.flags.f_contiguous
        assert np.array_equal(array.get().ravel(order="F"), want[q].ravel()), q
