# SPDX-License-Identifier: Apache-2.0
"""TP18: ice that melts takes from the air the heat that freezing the same water at the same temperature would give back.

THE BREAKAGE THIS PREVENTS: above 0 C TEMPO melted with the heat of fusion of 0 C and froze with Ls - Lv(T), so a kilogram of
graupel melting at 8 C cooled the air 5 percent too little."""
import numpy as np
import pytest

from woof.hex.mpasphys.resources_build import _vendored_maths, tempo_maths
from woof.hex.mpasphys.rrfs import tempo_v303 as t303, tempo_v325 as t325
from test_tempo_limit_order import LEVEL, NZ, SCALARS, _harness, _level, _run

LVAP = lambda t: 2.5e6 + (2106.0 - 4218.0) * (t - 273.15)


def heating(mod, corrections, numerics, rates, temp, work):
    source = mod.cuda_source(tempo_maths(_vendored_maths()), max_levels=NZ, numerics=numerics, corrections=corrections)
    code, fields = _harness(source, mod is t325)
    zero = np.zeros((1, NZ))
    v = {"rho": zero + 1.0, "temp": zero + temp, "qvsi": zero + 2e-3, "qv": zero + 1e-3, "rc": zero + 1e-3, "ri": zero + 1e-12,
         "rr": zero + 2e-3, "rs": zero + 2e-3, "rg": zero + 2e-3, "rh": zero + 1e-12}
    level, dt = _level(v, np.array([20.0]))
    level["lvap"], level["ocp"] = zero + LVAP(temp), zero + 1.0 / 1004.5
    given = np.stack([zero + rates.get(f, 0.0) for f in fields], axis=1)
    ten, _ = _run(source + code, fields, np.stack([level[k] for k in LEVEL], axis=1), given, dt, work)
    return ten["tten"][0, 0] * 1004.5


@pytest.mark.parametrize("numerics", ["strict", "fast"])
@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_melting_takes_the_heat_of_fusion_of_its_own_temperature(mod, numerics, tmp_path):
    every = tuple(mod.CORRECTIONS)
    for temp in (274.15, 281.15):
        for name in ("prr_sml", "prr_gml"):
            taken = heating(mod, every, numerics, {name: 1e-5}, temp, tmp_path)
            assert taken == pytest.approx(-1e-5 * (SCALARS["lsub"] - LVAP(temp)), rel=1e-5)
    left_out = tuple(c for c in every if c != "TP18")
    assert heating(mod, left_out, numerics, {"prr_gml": 1e-5}, 281.15, tmp_path) == pytest.approx(-1e-5 * SCALARS["lfus"], rel=1e-5)


def test_cloud_ice_melts_with_it_too_and_exact_mode_keeps_noaas_text():
    for mod in (t303, t325):
        text = mod._column_source("strict", tuple(mod.CORRECTIONS))
        assert "PS(lfus)" not in text and "- (PS(lsub) - lvap[k]) * ocp[k] * xri" in text
        assert mod._column_source("strict", ()) == mod._COLUMN and "PS(lfus) * ocp[k] * xri" in mod._COLUMN
