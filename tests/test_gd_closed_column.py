"""Grell-Devenyi (cu_physics = 93) closes the heat and water of its column under ``gf_closed_column``.

The breakage this prevents: WRF v4.6.1's module_cu_gd.F, word for word, divides the change of layer k by the air of layer
k - 1 (cup_dellas, :2187), starts the downdraft at saturation with heat that no layer loses (:2195), takes zu times the rain
it reports out of the updraft (cup_up_moisture, :4040), and lowers the mass flux on the way up the column after the layers
beneath were written with the larger one (cup_output_ens, :3645-3660). On the 72 real 12 km columns of the native
Grell-Freitas-Li capture five rain: their heat is open by 4 to 16 % of the heating and their water by 2 to 58 % of the rain.

The kernel is built for the CPU through the scheme's own oracle harness; its default text stays WRF's words
(tests/test_gd_cu93.py).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/gd_wrf461_oracle"), str(ROOT / "tools/gfl_873b414")]


def _columns():
    """The captured real columns as one Grell-Devenyi input."""
    import gd_cases
    from replay_gfl import read_pre
    d, a, (ncol, _, _) = read_pre(ROOT / "tests/data/oracles/gfl_wrf480_strict239/pre.bin")
    nz = d["kte"]
    names = {k: k for k in gd_cases.LEVEL_INPUTS}
    step = {k: np.asarray(a[v])[0][:nz].reshape(1, nz, ncol).astype("f4") for k, v in names.items()}
    step.update({k: np.asarray(a[k])[0].reshape(1, ncol).astype("f4") for k in ("ht", "xland", "gsw")})
    fx = gd_cases.Fixture("real", ncol, 1, nz, 1, 1, True, True, 60.0, 12000.0)
    fx.steps = [step]
    fx.accum = {k: np.zeros((1, ncol), "f4") for k in gd_cases.ACCUMULATORS}
    fx.accum["hbot"][:] = nz + 1
    return fx


def _open(tmp_path, *defines):
    """Per raining column: heat + Lv dq over the heating, and water made over the rain, on the scheme's layers."""
    import gd_cases
    fx = _columns()
    binary, source, result = tmp_path / ("gd" + "".join(defines)), tmp_path / "in", tmp_path / "out"
    subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-w", *defines, f"-I{ROOT / 'woof/core/kernels'}",
                    "-o", str(binary), str(ROOT / "tools/gd_wrf461_oracle/gd_host_harness.cpp")], check=True)
    gd_cases.write_input(fx, source, True)
    subprocess.run([str(binary), str(source), str(result), "1"], check=True)
    out = gd_cases.read_output(result, fx.nx, 1, fx.nz, 1)[0]
    p, pi, p8w = (fx.steps[0][k][0].astype(float) for k in ("p", "pi", "p8w"))
    edges = np.concatenate([0.5 * (p8w[:1] + p[:1]), 0.5 * (p[1:] + p[:-1]), p[-1:]])
    mass = (edges[:-1] - edges[1:]) / 9.81
    total = lambda name, w=1.0: (out[name][0].astype(float) * w * mass).sum(0)
    heat, rain = total("rthcuten", 1004.5 * pi), out["pratec"][0].astype(float)
    water = total("rqvcuten") + total("rqccuten") + total("rqicuten") + rain
    on = rain > 0
    assert on.sum() >= 5
    return (heat + 2.5e6 * total("rqvcuten"))[on] / heat[on], water[on] / rain[on]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
def test_the_closed_column_makes_no_heat_and_no_water(tmp_path):
    heat, water = _open(tmp_path)
    assert np.abs(heat).max() > 0.05 and np.median(np.abs(water)) > 0.03      # WRF's words
    heat, water = _open(tmp_path, "-DGD_CLOSED_BUDGET")
    print(np.round(heat, 4), np.round(water, 4))
    assert np.abs(heat).max() < 1e-4 and np.abs(water).max() < 0.005
