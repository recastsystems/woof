# SPDX-License-Identifier: Apache-2.0
"""Correct-mode TP14, TP15 and TP16 of TEMPO: graupel's volume follows its mass, and the melting balance is in one unit.

THE BREAKAGE THIS PREVENTS: drops that froze onto graupel brought their mass and a thousandth of their volume (TP14), graupel
that lost vapour gave up volume at 50 kg/m3 whatever it weighed (TP15), so both turned denser each step and more of it was
called hail; and ice in dry air above 0 C melted too slowly, because the vapour term of the balance was a mixing ratio (TP16).

sum_tendencies and thermo_vars of the column's own text, strict and fast, run on the processor through cuda_on_host.h."""
import ctypes as ct
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys.resources_build import _vendored_maths, tempo_maths
from woof.hex.mpasphys.rrfs import tempo_v303 as t303, tempo_v325 as t325
from test_tempo_limit_order import LEVEL, NZ, RHO_G, _harness, _level, _run

OWN = RHO_G[4]                                       # the harness gives every level density class 5: 400 kg/m3
DROP = RHO_G[-1]                                     # drops freeze at the densest class


def tendencies(mod, corrections, numerics, rates, work, temp=263.15):
    """d(graupel mass)/dt, d(graupel volume in litres)/dt per kg of air with ``rates`` at every level of one column."""
    source = mod.cuda_source(tempo_maths(_vendored_maths()), max_levels=NZ, numerics=numerics, corrections=corrections)
    code, fields = _harness(source, mod is t325)
    zero = np.zeros((1, NZ))
    v = {"rho": zero + 0.8, "temp": zero + temp, "qvsi": zero + 2e-3, "qv": zero + 1e-3, "rc": zero + 1e-3, "ri": zero + 1e-12,
         "rr": zero + 2e-3, "rs": zero + 1e-12, "rg": zero + 2e-3, "rh": zero + 1e-12}
    level, dt = _level(v, np.array([20.0]))
    given = np.stack([zero + rates.get(f, 0.0) for f in fields], axis=1)
    ten, _ = _run(source + code, fields, np.stack([level[k] for k in LEVEL], axis=1), given, dt, work)
    return ten["qgten"][0, 0], ten["qbten"][0, 0]


@pytest.mark.parametrize("numerics", ["strict", "fast"])
def test_frozen_drops_bring_their_volume(numerics, tmp_path):
    m = 1e-5                                          # kg/m3/s of drops freezing, 5e-7 of rime at 200 kg/m3
    frozen = {"prg_rfz": m, "pbg_rfz": 1000.0 * m / DROP, "pnr_rfz": 1.0, "png_rfz": 1.0}
    rimed = {**frozen, "prg_gcw": 0.05 * m, "pbg_gcw": 1000.0 * 0.05 * m / 200.0}
    every = tuple(t325.CORRECTIONS)
    for rates, density in ((frozen, DROP), (rimed, (DROP * 1.0 + 200.0 * 0.05) / 1.05)):
        mass, litres = tendencies(t325, every, numerics, rates, tmp_path)
        assert 1000.0 * mass / litres == pytest.approx(density, rel=2e-3)
        mass, litres = tendencies(t325, tuple(c for c in every if c != "TP14"), numerics, rates, tmp_path)
        assert 1000.0 * mass / litres > 100.0 * DROP   # the pinned text: a thousandth of the volume


@pytest.mark.parametrize("numerics", ["strict", "fast"])
def test_graupel_that_loses_vapour_keeps_its_density(numerics, tmp_path):
    gone = {"prg_gde": -2e-6, "png_gde": -20.0}
    every = tuple(t325.CORRECTIONS)
    mass, litres = tendencies(t325, every, numerics, gone, tmp_path)
    assert mass < 0.0 and 1000.0 * mass / litres == pytest.approx(OWN, rel=1e-4)
    mass, litres = tendencies(t325, tuple(c for c in every if c != "TP15"), numerics, gone, tmp_path)
    assert 1000.0 * mass / litres == pytest.approx(RHO_G[0], rel=1e-4)
    mass, litres = tendencies(t303, (), numerics, gone, tmp_path)      # v3.0.3's own text has it right
    assert 1000.0 * mass / litres == pytest.approx(OWN, rel=1e-4)


THERMO = """
extern "C" void vapour_term(const TempoBlob* blob, float t, float p, float qv, float rho, float* out) {
  blockIdx.x = 0;
  TempoParams P={blob};
  static float a[20][TEMPO_NZP]; static bool wet; bool* s = &wet;
  float qv_[TEMPO_NZP], t_[TEMPO_NZP], p_[TEMPO_NZP], r_[TEMPO_NZP];
  for (int k = 0; k < TEMPO_NZP; ++k) { qv_[k] = qv; t_[k] = t; p_[k] = p; r_[k] = rho; }
  thermo_vars(P, %d, qv_, t_, p_, r_, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13],
              a[14], a[15], s);
  out[0] = a[3][1]; out[1] = calc_rslf(p, 273.15f); out[2] = a[9][1]; out[3] = a[14][1];
}
extern "C" long blob_bytes() { return sizeof(TempoBlob); }
extern "C" void set_t0(TempoBlob* L) { %s }
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")
@pytest.mark.parametrize("numerics", ["strict", "fast"])
@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_the_vapour_term_of_melting_is_a_density(mod, numerics, tmp_path):
    temp, pressure, qv, rho = 276.15, 65000.0, 2.0e-3, 0.815
    terms = {}
    for corrections in ((), tuple(mod.CORRECTIONS)):
        source = mod.cuda_source(tempo_maths(_vendored_maths()), max_levels=NZ, numerics=numerics, corrections=corrections)
        bank = "__constant__ TempoScalarsF tempo_k" in source
        put = "tempo_k.t0 = 273.15f;" if bank else "L->t0[0] = 273.15;"
        text = tmp_path / f"t{len(terms)}.cu"
        text.write_text(source + THERMO % (NZ, put))
        library = text.with_suffix(".so")
        subprocess.run(["c++", "-std=c++17", "-O0", "-fPIC", "-shared", "-w", "-include",
                        str(Path(__file__).with_name("cuda_on_host.h")), "-x", "c++", str(text), "-o", str(library)], check=True)
        loaded = ct.CDLL(str(library))
        loaded.blob_bytes.restype = ct.c_long
        blob = np.zeros(loaded.blob_bytes() // 8 + 1)
        at = blob.ctypes.data_as(ct.c_void_p)
        loaded.set_t0(at)
        out = np.zeros(4, np.float32)
        loaded.vapour_term(at, *(ct.c_float(x) for x in (temp, pressure, qv, rho)), out.ctypes.data_as(ct.c_void_p))
        terms[bool(corrections)] = out
    saturation = terms[True][1]
    assert terms[False][0] == pytest.approx(saturation - qv, rel=1e-5)                  # kg/kg: the pinned text
    assert terms[True][0] == pytest.approx((saturation - qv) * rho, rel=1e-5)            # kg/m3


def test_the_forecast_and_its_first_map_take_them():
    from woof.hex.mpasphys.rrfs import tempo_refl_v303 as refl
    assert {"TP14", "TP15", "TP16"} <= set(t325.CORRECTIONS)
    assert t325._column_source("strict", ()) == t325._COLUMN and t303._column_source("strict", ()) == t303._COLUMN
    assert "* rho[k];  // Correct mode TP16" in refl.module_source(8, "v3.2.5", ("TP16",))
