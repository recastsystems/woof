"""Correct-mode TP10 and TP11: TEMPO's heat at the melting level and its hail particles.

TP10, THE BREAKAGE IT PREVENTS: at or above 0 C cloud water collected by snow, graupel and hail became ice with no heat
of fusion, so a layer where snow took 2.0 g/kg of cloud water at 3 C came out of one 20 s call 0.7 K cold.
TP11, THE BREAKAGE IT PREVENTS: hail joined to graupel at the end of a call lost its particles when the graupel number
had fallen by as little as a rounding error; its mass stayed, on far too few and too large graupel particles.

The column's own text (check_over_depletion, sum_tendencies, both generations, strict and fast) runs on the CPU through
cuda_on_host.h, on the levels of test_tempo_closed_collection_gpu moved to 0 C and above.
"""
import ctypes as ct
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys.resources_build import _vendored_maths, tempo_maths
from woof.hex.mpasphys.rrfs import tempo_phase_v325 as phase, tempo_v303 as t303, tempo_v325 as t325

collection = pytest.importorskip("test_tempo_closed_collection_gpu")
NZ, SCALARS, TEN = collection.NZ, collection.SCALARS, collection.TEN


def _warm(rates, v325):
    """Levels at 0 C and above: rain-snow collection is a pair, nothing freezes, no vapour goes to ice crystals."""
    g = np.random.default_rng(21)
    lev, rate_arr, dt = collection._cases(rates, 1024, 20261126, v325)
    lev[:, 1] = g.uniform(273.15, 285.0, lev[:, 1].shape)
    lev[:, 10] = 2.5e6 + (2106.0 - 4218.0) * (lev[:, 1] - 273.15)
    at = {name: i for i, name in enumerate(rates)}
    for name in ("pri_inu", "pri_ide", "prs_ide", "pri_iha", "pri_wfz", "prs_iau", "prs_sci", "pri_rci", "prr_rci",
                 "prg_rci", "prg_rfz", "pri_rfz", "prg_rcs", "prs_ihm", "prg_ihm", "prh_rch", "prr_rch"):
        if name in at:
            rate_arr[:, at[name]] = 0.0
    rate_arr[:, at["prr_rcs"]] = -rate_arr[:, at["prs_rcs"]]
    return lev, rate_arr, dt


def _run(code, rates, lev, rate_arr, dt, work):
    compiler = shutil.which("c++") or pytest.skip("host C++ compiler unavailable")
    const = "__constant__ TempoScalarsF tempo_k" in code
    if const:
        code += '\nextern "C" void tp_const(const char* d,long long at,long long n){memcpy((char*)&tempo_k+at,d,n);}\n'
    source, library = work / "tempo.cu", work / f"tempo{len(list(work.iterdir()))}.so"
    source.write_text(code)
    subprocess.run([compiler, "-std=c++17", "-O1", "-fPIC", "-shared", "-w", "-include",
                    str(Path(__file__).with_name("cuda_on_host.h")), "-x", "c++", str(source), "-o", str(library)], check=True)
    loaded = ct.CDLL(str(library))
    p = lambda a: a.ctypes.data_as(ct.c_void_p)
    names = list(SCALARS) + ["rho_g"]
    lay = np.zeros(3 * len(names) + 1, np.int64)
    loaded.tp7_layout(None, p(lay))
    blob = np.zeros(int(lay[-1]) // 8 + 1)
    for i, name in enumerate(names):
        is_const, at, size = (int(x) for x in lay[3 * i:3 * i + 3])
        data = np.asarray(collection.RHO_G if name == "rho_g" else [SCALARS[name]],
                          dtype=np.float64 if size == 8 else np.float32)
        if is_const:
            loaded.tp_const(p(data), ct.c_longlong(at), ct.c_longlong(data.nbytes))
        else:
            blob.view(np.uint8)[at:at + data.nbytes] = data.view(np.uint8)
    lev, rate_arr = np.ascontiguousarray(lev), np.ascontiguousarray(rate_arr)
    out = np.zeros((len(lev), len(TEN), NZ), np.float32)
    for i in range(len(lev)):
        loaded.hostcol(i)
        loaded.tp7_case(p(blob), ct.c_float(dt), ct.c_int(len(lev)), p(lev), p(rate_arr), p(out))
    return out.astype(np.float64)


@pytest.mark.parametrize("numerics", ["strict", "fast"])
@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_tp10_collected_cloud_water_gives_its_fusion_heat_above_freezing(mod, numerics, tmp_path):
    off = {}
    for corrections in (("TP7",), ("TP7", "TP10")):
        src = mod.cuda_source(tempo_maths(_vendored_maths()), max_levels=NZ, numerics=numerics, corrections=corrections)
        code, rates = collection._harness(src, mod is t325)
        lev, rate_arr, dt = _warm(rates, mod is t325)
        ten = _run(src + code, rates, lev, rate_arr, dt, tmp_path)
        qv, qi, qs, qg, qh, tt = (ten[:, TEN.index(n)] for n in ("qvten", "qiten", "qsten", "qgten", "qhten", "tten"))
        # vapour that became ice gives lsub; every other gain of ice was liquid and gives lfus
        latent = SCALARS["lsub"] * -qv + SCALARS["lfus"] * (qi + qs + qg + qh + qv)
        off[corrections] = np.abs(tt / lev[:, 11] - latent) / (SCALARS["lsub"] * (np.abs(ten[:, :7]).sum(axis=1) + 1e-30))
        print("HEAT", mod.__name__[-4:], numerics, corrections, "worst share of the latent heat %.2e" % off[corrections].max())
    assert (off[("TP7",)] > 1e-3).sum() > 100, off[("TP7",)].max()
    assert off[("TP7", "TP10")].max() < 1e-5, off[("TP7", "TP10")].max()


@pytest.mark.parametrize("numerics", ["strict", "fast"])
def test_tp11_hail_particles_return_with_the_hail_mass(numerics, tmp_path):
    """The statement the column and the phase kernels compile, on a level whose graupel number fell by one part in
    ten million: 30 hail particles per m3 at 0.5 kg/m3 join 40 graupel particles per kg."""
    compiler = shutil.which("c++") or pytest.skip("host C++ compiler unavailable")

    def total(text):
        found = re.findall(r"^ *if \(ng1d != nullptr[^\n]*\+ W\.nh\[k\] / W\.rho\[k\];[^\n]*$", text, re.M)
        assert len(found) == 1, found
        code = tmp_path / "hail.cpp"
        code.write_text("#include <cstdio>\nstruct{float ngten[1]={-1e-4f},nh[1]={30.f},rho[1]={0.5f};}W;\n"
                        "int main(){int k=0;float v[1]={40.f},*ng1d=v;" + found[0].split("//")[0]
                        + "printf(\"%g\",v[0]);}")
        subprocess.run([compiler, str(code), "-o", str(tmp_path / "hail")], check=True)
        return float(subprocess.check_output([str(tmp_path / "hail")]))
    texts = {fixed: (t325._column_source(numerics, fixed), phase._tp6_phases(phase._PHASES, fixed))
             for fixed in ((), ("TP11",))}
    assert [total(t) for t in texts[()]] == [40.0, 40.0]
    assert [total(t) for t in texts[("TP11",)]] == [100.0, 100.0]
