# SPDX-License-Identifier: Apache-2.0
"""CU2: the cloud Grell-Freitas leaves as ice brings its heat of fusion (woof.hex.mpasphys.gf_plume_budget).

Forty columns of a real start (GFS 2024-05-21 12 UTC on a 60 to 240 km globe, second physics step: 16 with deep, 18 with
shallow convection, 6 with none), run through the scheme's own column entry on the host.  Counted on the scheme's layers
dp/g, the water and heat of a column must close: with WB7 the rain is what the column lost, and with CU2 its heat is the
condensation of that rain and of the cloud left, and the freezing of the cloud left as ice."""
import ctypes
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys import driver_v842 as driver, gf_mpas_v842 as gf

COLUMNS = Path(__file__).parent / "mpas_gf_v842" / "budget_columns.npz"
G, XLV, XLF, CP = 9.80616, 2500000.0, 334000.0, 1004.5


@pytest.fixture(scope="module", params=["fast", "strict"])
def columns(request, tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("the host column entry needs g++")
    where, deck = tmp_path_factory.mktemp("gf_ice"), np.load(COLUMNS)

    def run(corrections):
        source = where / f"gf_{''.join(corrections)}.cpp"
        source.write_text("#define GF_HOST_WITNESS\n" + ("#define HEX_NUMERICS_FAST 1\n" if request.param == "fast" else "")
                          + gf._lowered_source(corrections))
        subprocess.run([compiler, "-std=c++17", "-O1", "-shared", "-fPIC", "-ffp-contract=off", str(source), "-o",
                        str(source.with_suffix(".so"))], check=True, capture_output=True, text=True, timeout=300)
        entry = ctypes.CDLL(str(source.with_suffix(".so"))).gf_port_host
        levels, surface = deck["levels"], deck["surface"]
        n, _, nz = levels.shape
        out, rain = np.zeros((n, 6, nz), np.float32), np.zeros((n, 6), np.float32)
        integer, kpbl = np.zeros((n, 3), np.int32), deck["kpbl"].copy()
        control, constants = deck["control"].astype(np.int32), deck["constants"].astype(np.float32)
        at = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        for i in range(n):
            entry(ctypes.c_int(nz), at(levels[i]), at(surface[i]), at(kpbl[i:]), at(out[i]), at(rain[i]), at(integer[i]),
                  at(control), at(constants))
        field = {name: levels[:, k].astype(float) for k, name in enumerate(gf.LEVEL_INPUTS)}
        ground = surface[:, gf.SURFACE_INPUTS.index("p8w")].astype(float) if "p8w" in gf.SURFACE_INPUTS else field["p8w"][:, 0]
        faces = np.concatenate([ground[:, None], 0.5 * (field["p"][:, 1:] + field["p"][:, :-1])], 1)
        mass = np.zeros_like(field["p"])
        mass[:, :-1] = (faces[:, :-1] - faces[:, 1:]) / G
        heating, vapour, water, ice = (out[:, k].astype(float) for k in range(4))
        fallen, cloud = rain[:, 5].astype(float), (mass * (water + ice)).sum(1)
        return dict(made=(mass * vapour).sum(1) + cloud + fallen, rain=fallen, heating=heating, ice=(mass * ice).sum(1),
                    heat=(mass * CP * field["pi"] * heating).sum(1) - XLV * (fallen + cloud),
                    moved=(mass * np.abs(vapour)).sum(1))

    return run(()), run(("WB7",)), run(("WB7", "CU2"))


def test_the_column_closes_and_the_ice_brings_its_heat(columns):
    native, closed, frozen = columns
    active, cold = closed["moved"] > 0, closed["ice"] > 0
    assert active.sum() >= 34 and cold.sum() >= 5
    # MPAS's text makes 0.5 to 20 mm a day of water in every shallow column; the plumes' faces make none
    shallow = (native["rain"] == 0) & (native["moved"] > 0)
    assert shallow.sum() == 18 and (native["made"][shallow] * 86400 > 0.5).all()
    assert (np.abs(closed["made"][active]) < 1e-3 * closed["moved"][active]).all()
    # the freezing of the ice is missing from the heat without CU2, and there with it
    np.testing.assert_array_equal(frozen["ice"], closed["ice"])
    np.testing.assert_array_equal(frozen["made"], closed["made"])
    np.testing.assert_allclose((frozen["heat"] - closed["heat"])[cold], XLF * closed["ice"][cold], rtol=1e-3)
    assert (np.abs(frozen["heat"] - XLF * frozen["ice"])[active] < 1e-3 * XLV * frozen["moved"][active]).all()
    np.testing.assert_array_equal(frozen["heating"][~cold], closed["heating"][~cold])


def test_a_plain_run_carries_it_and_exact_mode_does_not():
    deck = "&physics\nconfig_physics_suite='convection_permitting'\n/"
    assert "CU2" in driver.resolve_namelist(deck, physics_mode="correct", default_backend="hex-cuda").corrections
    assert not driver.resolve_namelist(deck, physics_mode="exact", default_backend="hex-cuda").corrections
    assert gf._lowered_source(()) == gf._lowered_source() and "3.34e+5f" not in gf._lowered_source(("WB7",))
