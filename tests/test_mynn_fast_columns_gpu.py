"""The MYNN boundary layer's fast forms against the ordinary kernels on 3,072 built columns (fast_form_columns.py).

THE BREAKAGE THIS PREVENTS (3.0.20): the fused plume kernel left out two pieces of WRF's code, a boundary layer 4 to 11 m
deeper after an hour, and passed a test of 16 columns that all had one surface flux.  These run from a calm polar night
to a desert afternoon and a storm at sea, over land and water, with and without cloud, at 1, 3 and 9 km."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from fast_form_columns import NX, NY, NZ, columns, faults, ground, nudge

pytestmark = [requires_gpu, pytest.mark.gpu]

CARRIED = ("qke", "tsq", "qsq", "cov", "el_pbl", "sh3d", "sm3d", "qc_bl", "qi_bl", "cldfra_bl", "exch_h", "exch_m")
HRRR = {"bl_mynn_version": "gsd_41", "bl_mynn_mixlength": 2, "bl_mynn_cloud_tendency_form": "wrf_461",
        "bl_mynn_gsd41_unsquared_qtke": False, "mynn_boulac_down_sign": True, "mynn_column_mass": True,
        "mynn_fill_heat_once": True}
FORMS = {"wrf_461": {"bl_mynn_version": "wrf_461", "bl_mynn_mixlength": 1},
         "wrf_461 with the 6.1 fixes": {"bl_mynn_version": "wrf_461", "bl_mynn_mixlength": 1, "mynn_fixes_v61": True},
         "gsd_41": HRRR}


def _switch(monkeypatch, fast, plus):
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1" if fast else "0")
    monkeypatch.setenv("WOOF_REGIONAL_FAST_LIBM", "1" if fast else "0")
    monkeypatch.setenv("ARWEN_PLUS", "1" if fast and plus else "0")


def start(options, dx):
    """The atmosphere, and the scheme's own fields after four ordinary calls on it."""
    import cupy as cp
    from woof.core.mynn_pbl_runtime import MYNN_PBL_DIAGNOSTICS_2D, MYNN_PBL_DIAGNOSTICS_INT_2D
    made = columns(near_ground=True)
    under = ground(made)
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a), cp.float32)
    exner = (made["p"] / 1e5) ** (287.0 / 1004.5)
    qv = np.minimum(made["qv"], 0.03)
    atmosphere = {"dz": np.diff(made["z_interface"], axis=0), "u": under.pop("u"), "v": under.pop("v"),
                  "theta": made["t"] / exner, "pressure": made["p"], "exner": exner, "temperature": made["t"],
                  "rho": made["p"] * (1 + qv) / (287.0 * made["t"] * (1 + 1.608 * qv)), "qv": qv,
                  "qc": made["qc"], "qi": made["qi"], "qs": made["qs"]}
    atmosphere = {name: f32(a) for name, a in atmosphere.items()}
    fields = {name: f32(a) for name, a in under.items()}
    for name in CARRIED:
        fields[name] = cp.zeros((NZ, NY, NX), cp.float32)
    fields["kpbl"] = cp.ones((NY, NX), cp.int32)
    for name in MYNN_PBL_DIAGNOSTICS_2D:
        fields.setdefault(name, cp.zeros((NY, NX), cp.float32))
    for name in MYNN_PBL_DIAGNOSTICS_INT_2D:
        fields.setdefault(name, cp.zeros((NY, NX), cp.int32))
    lift = f32(made["w"][:-1] * 0.1)
    for number in range(1, 5):
        call(atmosphere, fields, lift, options, dx, number)
    return atmosphere, fields, lift


def call(atmosphere, fields, lift, options, dx, number):
    """One call: the rates it returns, and its own fields as it leaves them."""
    import cupy as cp
    from woof.core.mynn_pbl_runtime import mynn_pbl_step
    out = mynn_pbl_step(atmosphere, fields, w=lift, dx=dx, delt=18.0, itimestep=number, mp_physics=28, closure=2.6,
                        bl_mynn_cloudpdf=2, **options)
    result = {name: a for name, a in out.items() if isinstance(a, cp.ndarray)}
    result.update({name: a for name, a in fields.items() if name not in result})
    return {name: cp.asnumpy(a).astype(np.float64) for name, a in result.items() if a.shape[-2:] == (NY, NX)}


@pytest.mark.parametrize("dx", [1000.0, 3000.0, 9000.0])
@pytest.mark.parametrize("form", FORMS)
def test_the_fast_form_is_the_ordinary_scheme(monkeypatch, form, dx):
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    options = FORMS[form]
    _switch(monkeypatch, False, False)
    atmosphere, fields, lift = start(options, dx)
    copy = lambda values: {name: a.copy() for name, a in values.items()}
    ordinary = call(copy(atmosphere), copy(fields), lift, options, dx, 5)
    moved, rng = (copy(atmosphere), copy(fields)), np.random.default_rng(11)
    for values in moved:
        for array in values.values():
            if array.dtype == np.float32:
                nudge(array, rng)
    nudged = call(*moved, lift, options, dx, 5)
    _switch(monkeypatch, True, form == "gsd_41")
    fast = call(copy(atmosphere), copy(fields), lift, options, dx, 5)
    plumes = ordinary["maxmf"]
    assert (plumes > 0).mean() > 0.1 and (plumes < 0).mean() > 0.1, "dry and cloudy plumes: " + str(
        ((plumes > 0).mean(), (plumes < 0).mean()))
    assert ordinary["qke"].max() > 1 and (ordinary["hfx"] < 0).mean() > 0.2
    assert (fast["dtheta"] != ordinary["dtheta"]).any(), "both runs were one form"
    # The mean may shift by 1e-5 of the field: on compute capability 12.0 the cloud cover of wrf_461 at 1 km shifts by 5e-6 of
    # itself, the elementary functions' last places, and the fault above moved the layer's depth by a thousand times that.
    said = faults(ordinary, fast, nudged, shift=1e-5)
    assert not said, "; ".join(said)
