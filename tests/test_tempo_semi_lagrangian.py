"""TEMPO's semi-Lagrangian sedimentation on the card (woof.core.tempo_substep; kernels tempo325 and tempo).

THE BREAKAGES THIS PREVENTS:

* One explicit TEMPO call over a long step held its fall speeds for the whole call, and rain that fell into a
  level holding drizzle could not leave it (120 km globe at 720 s, 1 Dec 2026: 0.20 -> 20.95 g/kg in one level
  of one column in one call).  The semi-Lagrangian call must not pile water up beyond what five short explicit
  calls give.
* TEMPO's own semi-Lagrangian scheme created water: its positivity test (qpi > 0) kept exactly the linear
  profiles whose upper edge went negative, and the floor then lifted the negative remap to zero (5 % of one
  column's rain in one 150 s call on the 120 km globe; 16 % in a synthetic column).  The column budget must
  close: water lost from the column equals the surface precipitation, to rounding.
* No mixing ratio may go negative.

The budget is weighted by TEMPO's own density of the output state (rho = roverrv p / (rdry T (qv + roverrv))),
the density its sedimentation moves water with.  Needs a CUDA card.

Every call names the closed depletion limiters (``rain_snow_limiter="closed"``), the fast-numerics default these
fixes ship under.  The battery runs in strict numerics (tests/conftest.py), where "auto" is TEMPO's upstream
limiters, and those create water in these columns on any path, the explicit 150 s call included (fold check,
1 Dec 2026: 0.59 kg/m2 in columns 6 and 7; tests/test_tempo_closed_limiter_gpu.py covers that defect).  The binary32
column is a fast-numerics process's; in a strict process the binary32 cases skip, as in test_tempo_closed_limiter_gpu,
and the last test runs them in a fast child process, so the battery still grades the column a default run uses.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.gpu

NZ = 55
RD, RV = 287.04, 461.6
EPS = RD / RV
#: (call length in s, tempo_sedi_semi) of the budget cases
CASES = [(720.0, 2), (720.0, 1), (360.0, 2), (150.0, 2), (150.0, 0)]
NONNEGATIVE = ("qc", "qr", "qi", "qs", "qg", "nr", "ni", "nc", "ng", "qb")


def _columns():
    """Eight columns on (NZ, 1, 8): heavy rain aloft over drizzle, graupel, snow and ice, mixtures."""
    dz = np.linspace(47.0, 900.0, NZ)
    z = np.concatenate([[0.0], np.cumsum(dz)])[:-1] + 0.5 * dz
    t = np.maximum(300.0 - 6.5e-3 * z, 210.0)
    p = 100000.0 * np.exp(-z / 8000.0)
    qvs = 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / p
    nx = 8
    f = {name: np.zeros((NZ, 1, nx)) for name in ("t", "p", "w", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni",
                                                    "nr", "nc", "nwfa", "nifa", "ng", "qb")}
    for c in range(nx):
        f["t"][:, 0, c] = t
        f["p"][:, 0, c] = p
        f["dz"][:, 0, c] = dz
        f["qv"][:, 0, c] = 0.7 * qvs
        f["nwfa"][:, 0, c] = 1.0e9
        f["nifa"][:, 0, c] = 1.0e6
    warm = t > 278.0
    cold = (t < 265.0) & (t > 220.0)
    # 0, 1: rain 3 g/kg aloft (levels 15-24) over drizzle 0.01 g/kg (levels 0-14); 1 also has a gap
    for c in (0, 1):
        f["qr"][15:25, 0, c] = 3.0e-3
        f["qr"][:15, 0, c] = 1.0e-5
        f["nr"][:, 0, c] = np.where(f["qr"][:, 0, c] > 1e-4, 3.0e3, 3.0e4) * (f["qr"][:, 0, c] > 0)
    f["qr"][5:9, 0, 1] = 0.0
    f["nr"][5:9, 0, 1] = 0.0
    # 2, 3: graupel 4 g/kg aloft, a few rain drops below
    for c in (2, 3):
        f["qg"][22:30, 0, c] = 4.0e-3
        f["ng"][22:30, 0, c] = 5.0e3
        f["qb"][22:30, 0, c] = 4.0e-3 / 500.0
        f["qr"][:10, 0, c] = 1.0e-4
        f["nr"][:10, 0, c] = 1.0e4
    # 4, 5: snow 1 g/kg and cloud ice 0.2 g/kg where it is cold
    for c in (4, 5):
        f["qs"][cold, 0, c] = 1.0e-3
        f["qi"][cold, 0, c] = 2.0e-4
        f["ni"][cold, 0, c] = 1.0e5
    # 6, 7: everything at once, and cloud water where it is warm
    for c in (6, 7):
        f["qr"][15:25, 0, c] = 2.0e-3
        f["nr"][15:25, 0, c] = 3.0e3
        f["qg"][25:30, 0, c] = 2.0e-3
        f["ng"][25:30, 0, c] = 5.0e3
        f["qb"][25:30, 0, c] = 2.0e-3 / 500.0
        f["qs"][cold, 0, c] = 5.0e-4
        f["qi"][cold, 0, c] = 1.0e-4
        f["ni"][cold, 0, c] = 1.0e5
        f["qc"][warm, 0, c] = 5.0e-4
        f["nc"][warm, 0, c] = 1.0e8
    f["w"][:] = 0.0
    return f


def _runtime(monkeypatch, fast):
    from woof.core.tempo_runtime import TempoRuntime
    from woof.tempo_assets import ensure_tempo_tables
    monkeypatch.setenv("WOOF_TEMPO_FAST_FLOAT", "1" if fast else "0")
    rt = TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=NZ, max_work_bytes=1 << 28, version="v3.2.5")
    if fast and not rt.fast_float:
        pytest.skip("fast binary32 column not selected in this process (strict numerics)")
    return rt


def _run(rt, host, dt, calls, semi):
    """``calls`` TEMPO calls of ``dt`` seconds through the column route's float32 theta interface (as
    woof.core.tempo.apply calls it); the state (temperature in K, float64) and the surface water."""
    from woof.core.tempo_runtime import TempoConfig
    exner = (host["p"] / 1.0e5) ** (RD / 1004.5)
    fields = {k: cp.asarray(v / exner if k == "t" else v, dtype=cp.float32) for k, v in host.items()}
    ex = cp.asarray(exner, dtype=cp.float32)
    eff = tuple(cp.zeros_like(fields["qc"]) for _ in range(3))
    precip = 0.0
    for c in range(calls):
        rt.first_call = c == 0
        out = rt.step(fields, dt, TempoConfig(semi_sedi=semi, refl10cm=False, rain_snow_limiter="closed"),
                      exner=ex, eff_out=eff,
                      skip_coldiag=True)
        s = out["surface"]
        precip = precip + cp.asnumpy(s["rain_precip"] + s["ice_liquid_equiv_precip"]
                                     + s["snow_liquid_equiv_precip"] + s["graupel_liquid_equiv_precip"])
    state = {k: cp.asnumpy(v).astype(np.float64) for k, v in fields.items()}
    state["t"] = state["t"] * cp.asnumpy(ex).astype(np.float64)
    return state, precip.reshape(-1)


def _budget(host, out, precip):
    host = {k: v.astype(np.float32).astype(np.float64) for k, v in host.items()}
    # The layer's dry air as the state handed in has it, with the model's gas constants: no microphysics call changes it.
    rho = host["p"] / (287.0 * host["t"] * (1.0 + host["qv"] * 461.6 / 287.0))
    water = lambda s: (s["qv"] + s["qc"] + s["qr"] + s["qi"] + s["qs"] + s["qg"])
    lost = ((water(host) - water(out)) * rho * host["dz"]).sum(axis=0).reshape(-1)
    condensate = ((host["qc"] + host["qr"] + host["qi"] + host["qs"] + host["qg"]) * rho * host["dz"]
                  ).sum(axis=0).reshape(-1)
    return lost - precip, condensate


# Measured 1 Dec 2026 (a 16 GB desktop card): at most 1.1e-5 kg/m2 against 11.7 kg/m2 of condensate in either precision.
@pytest.mark.parametrize("fast,tol", [(False, 1.0e-5), (True, 1.0e-5)])
@pytest.mark.parametrize("dt,semi", CASES)
def test_column_budget_closes_and_nothing_goes_negative(monkeypatch, fast, tol, dt, semi):
    rt = _runtime(monkeypatch, fast)
    host = _columns()
    out, precip = _run(rt, host, dt, 1, semi)
    residual, condensate = _budget(host, out, precip)
    assert np.all(precip >= 0.0)
    assert np.abs(residual).max() <= tol * condensate.max() + 2.0e-5, (residual, condensate)
    for name in NONNEGATIVE:
        assert out[name].min() >= 0.0, name


@pytest.mark.parametrize("fast", [False, True])
def test_one_semi_lagrangian_call_does_not_pile_water_up(monkeypatch, fast):
    rt = _runtime(monkeypatch, fast)
    host = _columns()
    one, _ = _run(rt, host, 720.0, 1, 2)
    five, _ = _run(rt, host, 144.0, 5, 0)
    for name in ("qr", "qg", "qs"):
        assert one[name].max() <= 1.5 * max(five[name].max(), host[name].max()), name


# The binary32 cases of the two tests above, in a process that builds the binary32 column.
_FAST_CHILD = r"""
import importlib.util, json, os, sys
import numpy as np
spec = importlib.util.spec_from_file_location("tempo_sl_cases", sys.argv[1])
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


class Env:
    def setenv(self, key, value):
        os.environ[key] = value


rt = cases._runtime(Env(), True)
rows = []
for dt, semi in cases.CASES:
    host = cases._columns()
    out, precip = cases._run(rt, host, dt, 1, semi)
    residual, condensate = cases._budget(host, out, precip)
    rows.append(dict(dt=dt, semi=semi, precip_min=float(precip.min()), residual=float(np.abs(residual).max()),
                     condensate=float(condensate.max()),
                     negative=[n for n in cases.NONNEGATIVE if out[n].min() < 0.0]))
host = cases._columns()
one, _ = cases._run(rt, host, 720.0, 1, 2)
five, _ = cases._run(rt, host, 144.0, 5, 0)
pile = {n: float(one[n].max() / max(five[n].max(), host[n].max())) for n in ("qr", "qg", "qs")}
print("ROWS " + json.dumps(dict(fast_float=bool(rt.fast_float), rows=rows, pile=pile)))
"""


def test_binary32_column_closes_its_budget_in_a_fast_process():
    """Breakage this prevents: the battery's process is strict, where the binary32 column (what a default,
    fast-numerics run computes with) is not built, so its six cases above skip and a budget leak in that column
    alone would pass the battery.  Measured 1 Dec 2026 on a 32 GB sm_120 card: at most 9.2e-6 kg/m2."""
    from woof import numerics
    if numerics.mode() != "strict":
        pytest.skip("this process is fast: the parametrised cases above ran the binary32 column")
    # hand the card back before the child takes its own: the cases above leave their blocks in CuPy's pool
    import gc
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    env = dict(os.environ, GPUWM_NUMERICS="fast")
    for name in ("GPUWM_WRF_EXACT", "WOOF_TEMPO_FAST_FLOAT"):
        env.pop(name, None)
    r = subprocess.run([sys.executable, "-c", _FAST_CHILD, __file__], env=env, capture_output=True, text=True,
                       cwd=str(Path(__file__).resolve().parents[1]))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    data = json.loads([line for line in r.stdout.splitlines() if line.startswith("ROWS ")][-1][5:])
    assert data["fast_float"], "the fast child did not build the binary32 column"
    assert [(row["dt"], row["semi"]) for row in data["rows"]] == CASES
    for row in data["rows"]:
        assert row["precip_min"] >= 0.0, row
        assert row["residual"] <= 1.0e-5 * row["condensate"] + 2.0e-5, row
        assert not row["negative"], row
    for name, ratio in data["pile"].items():
        assert ratio <= 1.5, (name, ratio)
