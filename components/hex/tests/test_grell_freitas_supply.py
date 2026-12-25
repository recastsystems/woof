# SPDX-License-Identifier: Apache-2.0
"""WB6 on the way in: Grell-Freitas's plumes take from under cloud base what the boundary layer brought there and no more.

THE BREAKAGE THIS PREVENTS: a unit of the closure's supply is M (cp dT + Lv dr), with M the moist layer mass dp/g, while the
boundary layer moved Md dr = M dr / (1 + r) of vapour, so the plume is 1 to 2 % too strong on the vapour's share.  Both
generations' texts are built for the processor, run on columns, and the sum their closure uses is compared with the hand
formula in double precision (woof.hex.mpasphys.convection_water has the derivation)."""
import ctypes as ct
import re
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys import convection_water as water, gf_mpas_v842 as gf
from woof.hex.mpasphys.rrfs import cu_gfl_bf6a4b0 as gfl, gfl_closed_column as closed
from test_gf_ice_fusion import COLUMNS
import test_gfl_closed_column as gfl_columns

G, XLV, CP = 9.80616, 2.5e6, 1004.5
TOLD = "static double gf_told[4096][2]; static int gf_tells = 0;\n"
READ = """extern "C" int told(double* out) { int n = gf_tells; for (int i = 0; i < n; ++i) { out[2*i] = gf_told[i][0]; out[2*i+1] = gf_told[i][1]; }
 gf_tells = 0; return n; }
"""


def _telling(text):
    """``text`` that also keeps the supply of each cloud it closes this way and the level it was summed to."""
    uses = [m.start() for m in re.finditer(r"D_\d+ = blqe / trash;", text)]
    for use in reversed(uses):
        top = re.findall(r"D_\d+ = ((?:kbcon|kpbl)\[[^\]]*\](?: \+ -1)?);", text[text.rindex("blqe = 0.0f;", 0, use):use])[0]
        text = text[:use] + f"gf_told[gf_tells][0] = (double)(float)blqe; gf_told[gf_tells++][1] = {top};\n" + text[use:]
    return text


def _by_hand(p, ground, exner, warming, moistening, humidity, top, cp_air, gravity, moist):
    """Sum of (cp dT + Lv dq) dp/g over the scheme's layers under ``top``; its faces are the middles between pressures."""
    faces = np.concatenate([[ground], 0.5 * (p[1:] + p[:-1])]).astype(float)
    vapour = moistening / (1.0 + humidity) if moist else moistening
    mass = (faces[:-1] - faces[1:]) / gravity
    k = slice(0, int(top))
    return (mass[k] * (cp_air * exner[:-1] * warming[:-1] + XLV * vapour[:-1])[k]).sum()


def _older(work, corrections):
    compiler = shutil.which("g++") or pytest.skip("the host column entry needs g++")
    name = work / ("gf" + "".join(corrections))
    name.with_suffix(".cpp").write_text("#define GF_HOST_WITNESS\n" + TOLD + _telling(gf._lowered_source(corrections)) + READ)
    subprocess.run([compiler, "-std=c++17", "-O1", "-shared", "-fPIC", "-ffp-contract=off", str(name.with_suffix(".cpp")), "-o",
                    str(name.with_suffix(".so"))], check=True, capture_output=True, text=True, timeout=300)
    library, deck = ct.CDLL(str(name.with_suffix(".so"))), np.load(COLUMNS)
    levels, surface, kpbl = deck["levels"], deck["surface"], deck["kpbl"].copy()
    control, constants = deck["control"].astype(np.int32), deck["constants"].astype(np.float32)
    n, _, nz = levels.shape
    at, rows, strength = (lambda a: a.ctypes.data_as(ct.c_void_p)), [], []
    for i in range(n):
        out, rain, integer, said = (np.zeros((6, nz), np.float32), np.zeros(6, np.float32), np.zeros(3, np.int32),
                                    np.zeros((4096, 2)))
        library.gf_port_host(ct.c_int(nz), at(levels[i]), at(surface[i]), at(kpbl[i:]), at(out), at(rain), at(integer),
                             at(control), at(constants))
        f = {name: levels[i, k].astype(float) for k, name in enumerate(gf.LEVEL_INPUTS)}
        for supply, top in said[:library.told(at(said))]:
            hand = [_by_hand(f["p"], f["p8w"][0], f["pi"], f["rthblten"], f["rqvblten"], np.maximum(f["q"], 1e-8), top, CP, G, m)
                    for m in (False, True)]
            rows.append((supply, *hand))
            strength.append(rain[gf.SURFACE_OUTPUTS.index("xmb_shallow")])
    return np.array(rows), np.array(strength)


def _newer(work, corrections):
    c = gfl_columns._columns()
    f = gfl_columns._fields(c)
    scheme = closed.close_column_heat(gfl._SCHEME_SOURCE)
    scheme = water.plume_supply_per_moist_air(scheme, "test") if corrections else scheme
    assert scheme.count("ishallow = 0;") == 1                   # bl_mynnedmf's own plumes stand in for the shallow cloud
    scheme = scheme.replace("ishallow = 0;", ";")
    told = {}
    entry = gfl._ENTRY
    gfl._ENTRY = entry + READ
    load = ct.CDLL
    try:
        ct.CDLL = lambda name: told.setdefault("library", load(name))
        gfl_columns._run(TOLD + _telling(scheme), work, "gfl" + "".join(corrections), c, f)
    finally:
        gfl._ENTRY, ct.CDLL = entry, load
    said = np.zeros((4096, 2))
    count = told["library"].told(said.ctypes.data_as(ct.c_void_p))
    return said[:count], c, f


def test_the_older_scheme_is_supplied_with_what_the_boundary_layer_brought(tmp_path):
    exact, _ = _older(tmp_path, ("WB7", "CU2"))
    right, _ = _older(tmp_path, ("WB6", "WB7", "CU2"))
    for rows, column in ((exact, 1), (right, 2)):
        some = np.abs(rows[:, 1]) > 1.0
        assert some.sum() > 10
        np.testing.assert_allclose(rows[some, 0], rows[some, column], rtol=2e-4)
    excess = (exact[:, 1] - exact[:, 2])[some] / np.abs(exact[some, 2])
    assert excess.max() > 2e-3


def test_the_newer_scheme_is_supplied_with_what_the_boundary_layer_brought(tmp_path):
    for corrections, moist in (((), False), (("WB6",), True)):
        said, c, f = _newer(tmp_path, corrections)
        assert len(said) > 50 and len(np.unique(said[:, 1])) > 3     # the mid-level cloud (to kpbl) and the shallow one
        sums = np.array([[_by_hand(c["p"][:, i].astype(float), float(c["p8"][0, i]), c["pi"][:, i].astype(float),
                                   f["rthblten"][i, :-1].astype(float), f["rqvblten"][i, :-1].astype(float),
                                   c["qv"][:, i].astype(float), top, CP, 9.81, moist) for i in range(c["p"].shape[1])]
                         for top in np.unique(said[:, 1])])
        level = {top: k for k, top in enumerate(np.unique(said[:, 1]))}
        # the columns are told in no order: each supply is that of a column of the built set, to rounding
        gap = np.array([np.abs(sums[level[top]] / supply - 1.0).min() for supply, top in said])
        assert gap.max() < 3e-5


def test_only_the_boundary_layer_heat_changes_and_exact_mode_keeps_the_text():
    for module, base in ((gf, ()), (gfl, ())):
        plain, right = module.cuda_source(base).splitlines(), module.cuda_source((*base, "WB6")).splitlines()
        changed = [(a, b) for a, b in zip(plain, right) if a != b]
        assert len(plain) == len(right) and len(changed) == 1 and changed[0][0].strip().startswith("dhdt[")
    with pytest.raises(RuntimeError, match="WB6"):
        water.plume_supply_per_moist_air("dhdt[0] = 0.0f;", "test")


def test_a_plain_run_asks_for_it():
    from types import SimpleNamespace
    assert closed.requested(SimpleNamespace(corrections=("CF1", "GL1", "GL2", "WB6"))) == ("GL2", "WB6")
    assert closed.requested(SimpleNamespace(corrections=())) == ()
