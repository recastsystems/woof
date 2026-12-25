# SPDX-License-Identifier: Apache-2.0
"""Saturation in the cold, in every kernel a plain run compiles.

Breakage this prevents (22 Dec 2026): WRF's saturation fits are eighth-degree polynomials about 0 C whose terms of up to 4,000
Pa cancel to less than 0.1 Pa near the tropopause.  In binary32 saturation over ice came out 0.94 % too high on average at 193
to 200 K, always the same way, so ice there took up too little vapour.  A plain run writes the same polynomials about -60 C
(woof.cold_saturation); strict numerics keeps WRF's words.
"""
import re

import numpy as np
import pytest

from woof import cold_saturation as cold, fp32

PLAIN = {"WOOF_FAST_DEFAULTS": "1", "ARWEN_PLUS": "1"}
#: One unit of every scheme that has a fit, by a word of its name.
SCHEMES = ("thompson", "thompson_classic", "thompson_fork", "mynn_pbl", "cldfra3", "ruc", "sbu_ylin", "rcon", "morrison", "morrison_aero",
           "milbrandt2", "p3", "ishmael", "ntu", "madwrf", "dfi_reset", "rrtmg_aer3")


def _mode(monkeypatch, strict=False):
    from woof import numerics
    for name in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT", "WOOF_BINARY32"):
        monkeypatch.delenv(name, raising=False)
    for name, word in PLAIN.items():
        monkeypatch.setenv(name, word)
    monkeypatch.setattr(numerics, "_mode", "strict" if strict else "fast")


def _units():
    from tools import binary32_check
    return binary32_check.units()


def test_no_kernel_of_a_plain_run_keeps_the_fit_about_0c(monkeypatch):
    _mode(monkeypatch)
    held, moved = [], set()
    for key, source, options in _units():
        text = fp32.source_for(source, options)
        if cold.holds_the_fit_about_0c(text):
            held.append(key)
        elif cold.holds_the_fit_about_0c(source):
            moved.add(key.split(":", 1)[-1])
    assert not held, f"{held}: a saturation fit about 0 C, up to 5 % wrong in binary32 below 200 K (woof/cold_saturation.py)"
    missing = [name for name in SCHEMES if not any(key.startswith(name) for key in moved)]
    assert not missing, f"{missing}: no unit of these was moved: {sorted(moved)}"


def test_the_shipped_mynn_images_are_asked_for_by_the_words_the_run_takes(monkeypatch):
    """The WRF 4.7.1 and 4.8.0 models are compiled by nvcc and shipped as images, past every other compile route."""
    from woof.core import mynn471_gpu, mynn480_gpu
    for module in (mynn471_gpu, mynn480_gpu):
        for strict in (True, False):
            _mode(monkeypatch, strict=strict)
            assert cold.holds_the_fit_about_0c(fp32.cold_fits(module.source(49))) is strict
        assert "text=cold_fits(source(nz))" in __import__("inspect").getsource(module.image)


@pytest.mark.parametrize("how", ["strict", "exact", "adjoint"])
def test_strict_exact_and_the_adjoint_keep_the_native_words(monkeypatch, how):
    from woof.core import kernels, regional_speed
    _mode(monkeypatch, strict=how == "strict")
    if how == "exact":
        monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda *a: True)
    if how == "adjoint":
        monkeypatch.setattr(fp32, "_HELD", ["the regional adjoint"])
    text = (kernels._KDIR / "thompson.cu").read_text(encoding="utf-8")
    # Every run asks a search's whole condition in one test (woof.loop_exits); no other word may move.
    assert cold.holds_the_fit_about_0c(text) and fp32.source_for(text) == fp32.one_test(text)


def _written(numbers):
    """The fit as a scheme spells it, in binary32."""
    return ("__device__ float sat(float t) {\n const float c[9]={" + ",".join(n + "f" for n in numbers)
            + "};\n const float x=fmaxf(-80.0f, t - 273.16f); float e=c[8];\n for(int i=7;i>=0;--i) e=c[i]+x*e;\n return e;\n}\n")


def _value(text, t):
    """What such a text gives at the temperatures ``t``, one binary32 operation at a time."""
    f = np.float32
    c = [f(v[:-1]) for v in re.search(r"c\[9\]=\{(.*?)\}", text).group(1).split(",")]
    x = np.maximum(f(-80.0), t - f(273.16)) + f(60.0 if "+ 60.0f" in text else 0.0)
    e = np.full_like(t, c[8])
    for k in range(7, -1, -1):
        e = f(c[k] + f(x * e))
    return e


@pytest.mark.parametrize("fit", cold.FITS)
def test_the_fit_is_right_at_every_temperature(fit):
    numbers = cold.FITS[fit]
    text = _written(numbers)
    new = cold.cold_saturation(text)
    assert new != text and cold.cold_saturation(new) == new
    for low, high in ((193.2, 200.0), (200.0, 210.0), (210.0, 240.0), (240.0, 320.0)):
        t = np.linspace(low, high, 20001, dtype=np.float32)
        x = np.maximum(-80.0, t.astype(np.float64) - np.float64(np.float32(273.16)))
        true = np.polyval([float(n) for n in numbers][::-1], x)
        error = _value(new, t) / true - 1
        assert abs(error.mean()) < 2e-6 and np.abs(error).max() < 1e-5, (low, error.mean(), np.abs(error).max())
        if low < 200.0:
            before = _value(text, t) / true - 1
            print(f"{fit}: {low} to {high} K about 0 C {100 * before.mean():+.3f} % ({100 * np.abs(before).max():.2f} at most), "
                  f"about -60 C {100 * error.mean():+.5f} %")
            assert abs(before.mean()) > 1e-4


def test_a_fit_that_takes_its_temperature_another_way_is_refused():
    with pytest.raises(ValueError, match="saturation fit|temperature"):
        cold.cold_saturation("__device__ float sat(float t, float p) {\n float y = t * 1.0f; return .609868993e3f + y * .499320233e2f;\n}")
