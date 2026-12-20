"""Fast CAM shortwave gives a cloud the optics native WRF gives it in every solar band (3.0.18).

THE BREAKAGE.  ``radcswmx`` (WRF module_ra_cam.F) picks the cloud optics
of a band by testing ``wavmin(ns) == 0.700_r8``, ``0.701_r8`` and ``0.702_r8``, but fills ``wavmin`` from
default-real literals.  Widened to eight bytes those are not the eight-byte numbers, so a standard WRF
build finds none of them and bands 10 to 16 keep the visible optics.  The fast image compared in REAL32,
found all seven, and gave them the near-infrared optics: on a 9 km frame of southern Brazil the ground
under cloud got 12 W m-2 less sunlight on average than native arithmetic gives, 80 at most.
"""
from __future__ import annotations

import re

import numpy as np

# module_ra_cam.F, data wavmin / wavmax: default-real literals in REAL(R8) variables.
WAVMIN = np.float32([.200, .245, .265, .275, .285, .295, .305, .350, .640, .700, .701, .701, .701, .701, .702,
                     .702, 2.630, 4.160, 4.160])
WAVMAX = np.float32([.245, .265, .275, .285, .295, .305, .350, .640, .700] + [5.] * 7 + [2.860, 4.550, 4.550])


def _chain(strict, monkeypatch):
    """The band choice of one image, as (left, operator, literal, index) tests in order."""
    from woof import numerics
    from woof.core.kernels import module_source_int_defines
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    source = module_source_int_defines(
        "cam3_emissivity", (("CAM_LEVELS", 36), ("CAM_LONGWAVE_MODE", 1), ("CAM_SHORTWAVE_MODE", 1)))
    start = source.index("indxsl = 1;")
    text = source[source.rindex("if (", 0, start):source.index("abarli =", start)]
    index, tests = iter((1, 2, 3, 4, 4)), []
    for wide, name, op, literal, single in re.findall(
            r"(\(double\))?state->cg_(wav\w+?)__\[ns - 1\]\s*(<=|==|>)\s*([\d.]+)(f?)", text):
        tests.append((bool(wide), name, op, float(literal), bool(single), next(index)))
    assert len(tests) == 5, text
    return tests


def _bands(tests, real8):
    """indxsl of the 19 bands: a band no test matches keeps the one before it."""
    out, index = [], 0
    for low, high in zip(WAVMIN, WAVMAX):
        for wide, name, op, literal, single, value in tests:
            kind = np.float64 if real8 or wide or not single else np.float32
            left, right = kind({"wavmin": low, "wavmax": high}[name]), kind(literal)
            if {"<=": left <= right, "==": left == right, ">": left > right}[op]:
                index = value
                break
        out.append(index)
    return out


def test_the_fast_image_chooses_native_wrfs_cloud_optics_in_every_band(monkeypatch):
    """Fails on 3.0.17, whose fast image chose 2, 3, 3, 3, 3, 4, 4 in bands 10 to 16."""
    native = _bands(_chain(True, monkeypatch), real8=True)
    assert native == [1] * 16 + [4] * 3
    assert _bands(_chain(False, monkeypatch), real8=False) == native
