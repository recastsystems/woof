"""Strict mode holds the radiation driver's own RTHRATEN on dry theta.

WRF's driver forms RTHRATEN as LW plus the SW wrapper's heating, then
publishes RTHRATENSW as the rounded residual (module_radiation_driver.F
2690-2696, 2870).  LW plus that residual need not give the total back.
The words are from the 21 May 2024 3 km case, level 49 of column (23, 113)
at the 19:36 radiation call: total 0x38000000, LW 0xb73b000a, published SW
0x382ec002, and LW + published SW = 0x37ffffff.  Rebuilding the total from
the split held the wrong word, which the per-step couple and decouple of
RTHRATEN carried to 19:39:30 and into W three steps later.
"""
from types import SimpleNamespace

import numpy as np
import pytest

W = lambda x: np.array([x], np.uint32).view(np.float32)
TOTAL, LW, SW_PUBLISHED = W(0x38000000), W(0xb73b000a), W(0x382ec002)


def test_the_published_split_loses_the_total_word():
    assert np.float32(TOTAL[0] - LW[0]).view(np.uint32) == 0x382ec002
    assert np.float32(LW[0] + SW_PUBLISHED[0]).view(np.uint32) == 0x37ffffff


@pytest.mark.parametrize("strict", [False, True])
def test_driver_total_on_dry_theta(monkeypatch, strict):
    from woof.core import physics
    monkeypatch.setattr(physics, "WRF_EXACT", strict)
    monkeypatch.setattr(physics, "_checked_array",
                        lambda value, shape, name: np.array(value, np.float32))
    cfg = SimpleNamespace(use_theta_m=0)
    total = physics._radiation_driver_total(
        cfg, TOTAL.copy(), LW.copy(), SW_PUBLISHED.copy(), (1,))
    expected = 0x38000000 if strict else 0x37ffffff
    assert total.view(np.uint32)[0] == expected


def test_strict_driver_without_a_kept_total_re_forms_it(monkeypatch):
    from woof.core import physics
    monkeypatch.setattr(physics, "WRF_EXACT", True)
    cfg = SimpleNamespace(use_theta_m=0)
    total = physics._radiation_driver_total(
        cfg, None, LW.copy(), SW_PUBLISHED.copy(), (1,))
    assert total.view(np.uint32)[0] == 0x37ffffff


@pytest.mark.parametrize("strict", [False, True])
def test_legacy_rrtmg_keeps_the_total_in_strict_mode(monkeypatch, strict):
    from woof.core import rrtmg_legacy
    monkeypatch.setattr(rrtmg_legacy, "WRF_EXACT", strict)
    sw_wrapper = TOTAL - LW
    kept = rrtmg_legacy._driver_rthraten_total(
        SimpleNamespace(use_theta_m=0), LW, sw_wrapper)
    if strict:
        assert kept.view(np.uint32)[0] == np.float32(LW[0] + sw_wrapper[0]).view(np.uint32)
    else:
        assert kept is None
    theta_m = rrtmg_legacy._driver_rthraten_total(
        SimpleNamespace(use_theta_m=1), LW, sw_wrapper)
    assert theta_m is not None
