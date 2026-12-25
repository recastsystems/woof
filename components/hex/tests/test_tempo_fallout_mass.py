"""Correct-mode TP13: what falls out of TEMPO reaches the ground (tempo_v303.keep_dry_air).

THE BREAKAGE THIS PREVENTS: TEMPO recomputes the density of dry air from the step's new temperature and vapour before anything
falls, while the model keeps the dry air of a layer.  Rain leaves layers that condensation warms and enters layers that its
evaporation cools, so the column lost more water than the ground received: 0.06 per cent of the rain in every step of a 3 km
hrrrv5 run (1,621 to 2,150 of its 4,368 raining columns). A quarter of that was TEMPO's gas constant, 287.04 for the model's 287.0.
"""
import ctypes as ct
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import tempo_phase_v303 as p303, tempo_phase_v325 as p325, tempo_v303 as t303, tempo_v325 as t325

DENSITY = re.compile(r"W\.rho\[k\] = [^;]*W\.pres\[k\] / [^;]*W\.temp\[k\][^;]*;")


@pytest.mark.parametrize("numerics", ["strict", "fast"])
@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_the_column_keeps_the_dry_air_it_starts_with(mod, numerics):
    before, after = (mod._column_source(numerics, c) for c in ((), ("TP13",)))
    assert len(DENSITY.findall(before)) == 5 and len(DENSITY.findall(after)) == 1
    # Nothing else changes, and the density that stays is worked out before any process.
    rest = [[line for line in text.splitlines() if not DENSITY.search(line)] for text in (before, after)]
    assert rest[0] == rest[1]
    first = DENSITY.search(after).start()
    assert first < after.index("sum_tendencies(P, nz, W.rho") and first < after.index("sedimentation(P, C, nz, W.rr")


@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_the_density_is_the_one_the_models_pressure_was_made_from(mod):
    text = DENSITY.search(mod._column_source("fast", ("TP13",))).group()
    formula = re.sub(r"(\d)f\b", r"\1", text.split(" = ")[1].rstrip(";")).replace("W.", "").replace("[k]", "")
    dry, temp, qv = 0.9, 281.0, 0.012
    pres = dry * 287.0 * temp * (1.0 + qv * 461.6 / 287.0)          # MPAS: p = rho_d rgas theta_m exner
    assert abs(eval(formula, {"pres": pres, "temp": temp, "qv": qv}) / dry - 1.0) < 1e-12


@pytest.mark.parametrize("mod", [p303, p325], ids=["v303", "v325"])
def test_the_phase_kernels_keep_it_too(mod):
    before, after = (mod._tp6_phases(mod._PHASES, c) for c in ((), ("TP13",)))
    assert len(DENSITY.findall(before)) == 5 and len(DENSITY.findall(after)) == 1
    assert DENSITY.search(after).start() == DENSITY.search(before).start()


def test_exact_mode_keeps_the_native_text_and_correct_mode_names_it():
    assert t303._column_source("strict") == t303._COLUMN and t325._column_source("strict") == t325._COLUMN
    assert "TP13" in t303.CORRECTIONS and "TP13" in t325.CORRECTIONS


def test_a_text_that_moved_is_refused():
    with pytest.raises(ValueError, match="TP13"):
        t303.keep_dry_air(t303._COLUMN.replace("W.rho[k] = PS(roverrv)", "W.rho[k] = 1.0f * PS(roverrv)", 1))


FOG = """
extern "C" long blob_bytes() { return sizeof(TempoBlob); }
extern "C" void fog(TempoBlob* L, float dt, float speed, const float* dz1d, float* rc, float* ground) {
  blockIdx.x = 0;
  for (int i = 0; i < 75; ++i) L->ccg[i] = 1.0f;
  for (int i = 0; i < 15; ++i) L->ocg1[i] = L->ocg2[i] = 1.0f;
  %s
  TempoParams P={L}; TempoCtx C{}; C.global_dt = dt; C.global_inverse_dt = 1.0f / dt;
  float one[TEMPO_NZP], w[TEMPO_NZP], nc[TEMPO_NZP], vt[TEMPO_NZP], vn[TEMPO_NZP], ten[TEMPO_NZP], flux[TEMPO_NZP];
  static TempoReal ilamc[TEMPO_NZP]; bool wet[TEMPO_NZP]; int ktop = 1;
  for (int k = 0; k < TEMPO_NZP; ++k) { one[k] = 1.0f; w[k] = vt[k] = vn[k] = ten[k] = flux[k] = 0.0f; nc[k] = 1e8f; ilamc[k] = 1.0f; wet[k] = true; }
  cloud_fallspeed(P, C, %d, one, w, wet, rc, nc, ilamc, dz1d, vt, vn, &ktop);
  sedimentation(P, C, %d, rc, vt, dz1d, one, ten, 1e-12f, 1, ktop, ground, flux);
}
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")
@pytest.mark.parametrize("numerics", ["strict", "fast"])
@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_a_thin_layer_passes_on_no_more_cloud_water_than_it_holds(mod, numerics, tmp_path):
    """TP17: cloud water falls in one pass, so at a 300 s step drops of 0.1 m/s left the 18 m layers one and a half times."""
    from woof.hex.mpasphys.resources_build import _vendored_maths, tempo_maths
    nz = 12
    words = {"av_c": "speed", "bv_c": "0.0f", "r1": "1e-12f", "r2": "1e-6f", "nu_c_max": "15.0f", "nu_c_min": "2.0f",
             "nu_c_scale": "1.0e9f", "low_limit_mass_for_precip": "1e-9f"}
    made = {}
    for ids in (tuple(c for c in mod.CORRECTIONS if c != "TP17"), tuple(mod.CORRECTIONS)):
        source = mod.cuda_source(tempo_maths(_vendored_maths()), max_levels=nz, numerics=numerics, corrections=ids)
        bank = "__constant__ TempoScalarsF tempo_k" in source
        put = " ".join(f"tempo_k.{n} = {v};" if bank else f"L->{n}[0] = {v};" for n, v in words.items())
        text = tmp_path / f"fog{len(made)}.cu"
        text.write_text(source + (FOG % (put, nz, nz)).replace("TempoReal", "float" if bank else "double"))
        library = text.with_suffix(".so")
        subprocess.run(["c++", "-std=c++17", "-O0", "-fPIC", "-shared", "-w", "-include",
                        str(Path(__file__).with_name("cuda_on_host.h")), "-x", "c++", str(text), "-o", str(library)], check=True)
        host = ct.CDLL(str(library))
        host.blob_bytes.restype = ct.c_long
        blob = np.zeros(host.blob_bytes() // 8 + 1)
        at = lambda a: a.ctypes.data_as(ct.c_void_p)
        for dt in (18.0, 120.0, 300.0):
            dz = np.zeros(nz + 3, np.float32)
            dz[1:nz + 1] = 18.0 * 1.13 ** np.arange(nz)
            rc = np.zeros(nz + 3, np.float32)
            rc[1:3] = 5e-4                          # ground fog, 40 m deep
            start, ground = float((rc * dz).sum()), np.zeros(1, np.float32)
            host.fog(at(blob), ct.c_float(dt), ct.c_float(0.1), at(dz), at(rc), at(ground))
            made["TP17" in ids, dt] = (float((rc * dz).sum()) + float(ground[0]) - start, rc.copy(), float(ground[0]))
    for dt in (18.0, 120.0):                     # nothing changes while no layer empties: 0.1 m/s takes 12 m in 120 s
        assert (made[True, dt][1] == made[False, dt][1]).all() and made[True, dt][2] == made[False, dt][2] > 0.0
        assert abs(made[True, dt][0]) < 1e-8
    assert made[False, 300.0][0] > 1e-3 and abs(made[True, 300.0][0]) < 1e-8, (made[False, 300.0][0], made[True, 300.0][0])
