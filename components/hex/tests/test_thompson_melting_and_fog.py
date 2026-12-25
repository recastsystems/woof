# SPDX-License-Identifier: Apache-2.0
"""Correct-mode WB14 and WB15 of Thompson: the melting balance is in one unit, and a layer hands down what it holds.

THE BREAKAGE THIS PREVENTS.  Snow and graupel melt by the heat the air brings less the heat their drying takes.  MPAS's
Thompson has that second term as a mixing ratio where it needs vapour per volume: a third too large at 600 hPa, where ice in
dry air above 0 C melted too slowly or not at all, and a fifth too small at sea level (WB14).  And cloud water falls in one pass however long the step
is, so ground fog in thin layers handed on more than it held, and the floor at zero made water of it (WB15).

The kernel's own text runs one step on the processor (cuda_on_host.h), or on the card where there is one.
"""
import numpy as np
import pytest

import test_thompson_closed_collection as harness
from woof.hex import numerics as hexnum
from woof.hex.mpasphys import resources_build as resources, thompson_aero_v842 as aero, thompson_v842 as core
from woof.hex.mpasphys.driver_v842 import resolve_namelist

NZ, N = 12, 4
BEFORE = ("WB1", "WB3", "WB8", "WB9", "WB10", "WB11")
RUNS = pytest.mark.parametrize("where", ["host", pytest.param("card", marks=pytest.mark.gpu)])


def _step(where, numerics, corrections, work, fields, dt, monkeypatch):
    """The fields after one step, the mm of water the ground got and the mm of water each column made."""
    monkeypatch.setattr(hexnum, "mode", lambda: numerics)
    monkeypatch.setattr(harness, "NZ", NZ)
    monkeypatch.setattr(harness, "N", N)
    f = {k: np.zeros((NZ, N), np.float32) for k in (*harness.WATER, "nr", "ni", "nc", "nwfa", "nifa", "w", "th", "p", "pii", "dz",
                                                     "rainprod", "evapprod", "re_cloud", "re_ice", "re_snow")}
    f["nwfa"][...], f["nifa"][...] = 1e9, 1e6
    for name, value in fields.items():
        f[name][...] = np.asarray(value, np.float32).reshape(NZ, -1) if np.ndim(value) else value
    f["pii"][...] = (f["p"] / 1e5) ** (287.0 / 1004.5)
    f["th"][...] = f["th"] / f["pii"]                # given as a temperature
    f = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in f.items()}
    before = {k: v.astype(np.float64) for k, v in f.items()}
    surface = {k: np.zeros(N, np.float32) for k in (*core.SURFACE_ARGUMENTS, "nifa2d", "nwfa2d", "cloudncv")}
    surface["ntc"][...], surface["muc"][...] = 1.0e8, 12.0
    work.mkdir(exist_ok=True)
    getattr(harness, f"_{where}")(f, surface, numerics, corrections, work, dt=dt)
    dry = before["p"] / (287.0 * before["th"] * before["pii"] * (1.0 + before["qv"] * 461.6 / 287.0)) * before["dz"]
    ground = surface["rainncv"].astype(np.float64) + surface["cloudncv"]
    return f, ground, (dry * sum(f[k].astype(np.float64) - before[k] for k in harness.WATER)).sum(0) + ground


@RUNS
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_snow_and_graupel_melt_where_the_air_brings_more_heat_than_drying_takes(where, numerics, monkeypatch, tmp_path):
    """600 hPa, 2 C.  The balance is  Tc k = L D (rho_v at 0 C - rho_v): ice melts above it and stays dry below it."""
    p, tc = 6.0e4, 2.0
    air = p / (287.0 * (273.15 + tc))                                      # 0.76 kg/m3
    k = (5.69 + 0.0168 * tc) * 1.0e-5 * 418.936                            # W/m/K, the scheme's own fits
    d = 2.11e-5 * ((273.15 + tc) / 273.15) ** 1.94 * (101325.0 / p)
    dryness = tc * k / (2.5e6 * d)                                         # kg of vapour per m3 at which nothing melts
    saturated = 0.622 * 611.2 / (p - 611.2)
    for ice, number in (("qs", None), ("qg", None)):
        for share, melts in ((0.88, True), (1.12, False)):                 # just moister and just drier than the balance
            column = {"p": p, "th": 273.15 + tc, "qv": saturated - share * dryness / air, ice: 1e-3, "dz": 1.0e7}
            rain = [_step(where, numerics, c, tmp_path, column, 20.0, monkeypatch)[0]["nr"].max()
                    for c in (BEFORE, (*BEFORE, "WB14"))]
            print("MELT", where, numerics, ice, share, "drops per kg from melting: %.3g before, %.3g now" % tuple(rain))
            assert rain[0] == 0.0, (ice, share, rain)                      # MPAS's text: a third too much drying, nothing melts
            assert (rain[1] > 0.0) == melts, (ice, share, rain)


@RUNS
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_a_thin_layer_passes_on_no_more_cloud_water_than_it_holds(where, numerics, monkeypatch, tmp_path):
    dz = 18.0 * 1.13 ** np.arange(NZ)
    p = 1.0e5 - 12.0 * (np.cumsum(dz) - dz / 2)
    fog = np.where(np.arange(NZ) < 2, 5e-4, 0.0)                           # ground fog, 40 m deep
    qv = 0.622 * 611.2 * np.exp(17.67 * 5.0 / (278.15 - 29.65)) / p * np.where(fog > 0, 1.0, 0.9)
    column = {"p": p, "th": 278.15, "qv": qv, "qc": fog, "nc": np.where(fog > 0, 5e7, 0.0), "dz": dz}
    for dt in (18.0, 300.0):
        old, new = (_step(where, numerics, c, tmp_path, column, dt, monkeypatch) for c in (BEFORE, (*BEFORE, "WB15")))
        print("FOG", where, numerics, dt, "s: %.5f mm made before, %.6f now; %.4f and %.4f mm at the ground"
              % (old[2].max(), new[2].max(), old[1].max(), new[1].max()))
        assert old[1].min() > 0.0 and np.abs(new[2]).max() < 2e-5
        if dt == 18.0:                                                     # no layer empties: the same words
            assert all((old[0][name] == new[0][name]).all() for name in old[0]) and (old[1] == new[1]).all()
        else:
            assert old[2].min() > 0.05, old[2]


@pytest.mark.parametrize("numerics", ["fast", "strict"])
@pytest.mark.parametrize("module", [core, aero])
def test_every_form_of_the_text_carries_them(module, numerics):
    maths = resources.thompson_maths(resources._vendored_maths())
    for workspace in (False, True):
        exact, correct = (module.cuda_source(device_math_source=maths, max_levels=55, numerics=numerics, workspace=workspace,
                                             corrections=c) for c in ((), ("WB14", "WB15")))
        for name, count in (("WB14", 1), ("WB15", 2)):
            assert name not in exact and correct.count(f"// Correct mode {name}") == count


def test_a_plain_run_takes_them():
    deck = "&physics\nconfig_physics_suite='convection_permitting'\n/"
    assert {"WB14", "WB15"} <= set(resolve_namelist(deck, physics_mode="correct", default_backend="hex-cuda").corrections)
    assert not resolve_namelist(deck, physics_mode="exact", default_backend="hex-cuda").corrections
