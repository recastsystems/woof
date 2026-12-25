"""A plain run's saturation pressure in the cold.

Breakage: MPAS's saturation fits are eighth-degree polynomials about 0 C whose terms of up to 4,000 Pa cancel to less than 0.1 Pa
near the tropopause. In binary32 saturation over ice came out 2.0 percent high on average at 190-195 K and 0.75 at 195-200 K,
always the same way, so ice there took up too little vapour. The default run writes the same polynomials about -60 C.
"""
import re

import numpy as np
import pytest

from woof.hex import numerics
from woof.hex.mpasphys import binary32_source as b32
from test_default_is_binary32 import default_run  # noqa: F401 - the fixture

WATER = [.611583699E03, .444606896E02, .143177157E01, .264224321E-1, .299291081E-3, .203154182E-5, .702620698E-8, .379534310E-11,
         -.321582393E-13]
ICE = [.609868993E03, .499320233E02, .184672631E01, .402737184E-1, .565392987E-3, .521693933E-5, .307839583E-7, .105785160E-9,
       .161444444E-12]
OLD = re.compile(r"499320233|444606896")


def _texts():
    """Every column text a default run compiles that holds a saturation fit, as the compiler gets it."""
    from woof.hex.cuda_backend.aot_build import OWN_FORM_FAMILIES, physics_inventory
    from woof.hex.mpasphys import (bl_mynn_v842 as mynn, resources_build as resources, rrtmg_sw_v842 as sw,
                                  thompson_aero_v842 as aerosol, thompson_low_reflectivity as low, thompson_v842 as thompson)
    from test_default_is_binary32 import ENGINE_KERNELS
    maths = resources.thompson_maths(resources._vendored_maths())
    yield "rrtmg_sw", sw.module_source("", ENGINE_KERNELS, "fast")
    yield "bl_mynn", mynn.module_source(resources.mynn_maths(resources._vendored_maths()), numerics="fast")
    for name, module, workspace in (("thompson", thompson, True), ("thompson", thompson, False), ("thompson_aero", aerosol, True)):
        yield name, module.cuda_source(device_math_source=maths, max_levels=55, workspace=workspace, numerics="fast")
    yield "thompson_low_reflectivity", low.cuda_source(maths)
    # The pack holds these in the form of WOOF_HEX_FAST_PHYSICS=0 too; a default run composes the ones above.
    named = ("rrtmg_sw", "bl_mynn", "thompson", "thompson_workspace", "thompson_aero_workspace", "thompson_low_reflectivity")
    for row in physics_inventory("fast"):
        if row.get("physics_family") not in named:
            own = row.get("physics_family") in OWN_FORM_FAMILIES
            yield row.get("physics_family"), row["source"] if own else b32.default_text(row["source"], "fast")


def test_no_text_of_a_default_run_keeps_the_fit_about_0_c(default_run):
    held, moved = set(), set()
    for name, text in _texts():
        if OLD.search(text):
            held.add(name)
        if "1.465748162e-01f" in text or "2.450211" in text:
            moved.add(name)
    assert not held
    assert {"rrtmg_sw", "bl_mynn", "thompson", "thompson_aero", "rrfs_ruc_lsm", "bl_mynnedmf", "rrfs_mynnedmf_fast"} <= moved
    assert len([name for name in moved if name.startswith("tempo_rrfs")]) >= 4


def _fit(text, ice, t):
    """The fit in ``text`` at the temperatures ``t``, one binary32 operation at a time."""
    f = np.float32
    rows = [[float(c) for c in re.findall(r"-?\.?\d[\d.]*e[+-]?\d+(?=f)", body, re.I)] for body in re.findall(r"\{([^{}]*)\}", text)]
    c = [f(v) for v in rows[ice]]
    floor, zero = re.search(r"-(\d+\.0?)f,\s*S\(t,(.*?)\)\),", text).groups()
    zero = eval(re.sub(r"(\d)f|(\.)f", r"\1\2", zero), {})
    x = np.maximum(-f(float(floor)), t - f(zero))
    e = np.full_like(t, c[8])
    for k in range(7, -1, -1):
        e = f(c[k] + f(x * e))
    return e


@pytest.mark.parametrize("ice, exact, before", [(0, WATER, 2e-4), (1, ICE, 5e-3)])
def test_the_fit_is_right_in_the_cold(ice, exact, before):
    numbers = "".join("const float c[9]={" + ",".join(f"{v:.9e}f".replace("e", "E") for v in fit) + "};" for fit in (WATER, ICE))
    # The spelling the schemes share: .609868993E03f, not 6.09868993e+02f.
    for fit, digits in ((WATER, b32._SATURATION["liquid"]), (ICE, b32._SATURATION["ice"])):
        numbers = numbers.replace(",".join(f"{v:.9e}f".replace("e", "E") for v in fit),
                                  ",".join((("-." + c[1:]) if c[0] == "-" else "." + c) + "f" for c in digits))
    text = numbers + " float x=MAX(-80.0f,S(t,273.16f)), es=c[8];"
    new = b32.cold_saturation(text)
    assert b32.cold_saturation(new) == new
    for low, high in ((193.2, 200.0), (200.0, 210.0), (210.0, 240.0), (240.0, 320.0)):
        t = np.linspace(low, high, 20001, dtype=np.float32)
        x = np.maximum(-80.0, t.astype(np.float64) - np.float64(np.float32(273.16)))
        true = np.polyval(exact[::-1], x)
        error = _fit(new, ice, t) / true - 1
        assert abs(error.mean()) < 2e-6 and np.abs(error).max() < 1e-5, (low, error.mean(), np.abs(error).max())
        if low < 200.0:
            assert abs((_fit(text, ice, t) / true - 1).mean()) > before


def test_a_fit_written_another_way_is_refused():
    with pytest.raises(ValueError, match="saturation fit"):
        b32.cold_saturation("float a1=.499320233e02f; float y = t - 273.16f;")


def test_strict_numerics_keeps_the_native_fit(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "strict")
    numerics._reset_for_tests()
    try:
        from woof.hex.mpasphys import kessler_v842 as kessler
        text = next(value for value in vars(kessler).values() if isinstance(value, str) and "499320233" in value)
        assert b32.default_text(text) == text
    finally:
        monkeypatch.undo()
        numerics._reset_for_tests()
