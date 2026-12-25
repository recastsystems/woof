"""RUC's plants transpire by their leaf area (ruc_tier.leaf_transpiration).

THE BREAKAGE THIS PREVENTS: maize and soybeans of leaf area 2 to 3 transpired at half the rate of a closed canopy, as if they
had just come up, and summer days ended too dry and too warm at 2 m.  The kernel's own text is compiled for the CPU here.
"""
import ctypes

import numpy as np
import pytest

from woof.core import regional_speed, ruc_tier
from test_ruc_drainage import compiled, launch, needs_compiler

LEAF = np.array([0.3, 1.0, 1.5, 2.3, 3.0, 4.0, 4.1, 6.0], np.float32)


def _transpiration(tmp_path, on, *, plant, wet):
    """The kernel's root total for one crop of each leaf area, warm air, full sun."""
    n, nzs = LEAF.size, 9
    folder = tmp_path / f"{on}-{plant}-{wet}"
    folder.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ruc_tier, "leaf_transpiration", lambda: on)
        library = compiled(folder, ruc_tier.ruc_kernel_source(nzs))
    whole = lambda value: np.full(n, value, np.float32)
    zshalf = np.array([0.0, 0.005, 0.025, 0.07, 0.2, 0.45, 0.8, 1.3, 2.3, 3.0], np.float32)
    roots, total = np.zeros((nzs, n), np.float32), np.zeros(n, np.float32)
    launch(library, "ruc_transpiration", n, np.full((nzs, n), wet - 0.03, np.float32), whole(298.0), LEAF, whole(700.0),
           whole(0.4), whole(0.03), whole(0.35), whole(0.17), whole(plant), np.ones(n, np.int32), np.array([40.0], np.float32),
           np.array([100.0], np.float32), zshalf, np.full(n, 5, np.int32), ctypes.c_float(5000.0), roots, total, ctypes.c_int(n))
    return total.astype(float)


@needs_compiler
def test_a_crop_transpires_by_its_leaf_area(tmp_path):
    wrf, leaf = (_transpiration(tmp_path, on, plant=0.4, wet=0.36) for on in (False, True))
    ratio = leaf / wrf
    assert ratio[LEAF <= 1.0] == pytest.approx(1.0, abs=1e-6) and ratio[LEAF > 4.0] == pytest.approx(1.0, abs=1e-6)
    expect = np.minimum(0.8, 0.4 * LEAF[2:6]) / 0.4                      # 1.5, then 2 from a leaf area of 2 on
    assert ratio[2:6] == pytest.approx(expect, rel=0.02)
    assert leaf[5] == pytest.approx(leaf[6], rel=0.02) and wrf[6] > 1.9 * wrf[5]        # WRF's step at a leaf area of 4


@needs_compiler
def test_dry_soil_stops_every_plant(tmp_path):
    wet, dry = (_transpiration(tmp_path, True, plant=0.4, wet=water) for water in (0.36, 0.15))
    assert (dry < 0.03 * wet).all()


def test_the_leaf_form_is_the_default_and_wrfs_where_a_run_is_wrfs(monkeypatch):
    name = ruc_tier.LEAF_TRANSPIRATION_ENV
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(regional_speed.FAST_DEFAULTS_ENV, raising=False)
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    said = "The plant coefficient by leaf area"
    assert (name, 1) not in ruc_tier.ruc_module_defines(9) and said not in ruc_tier.ruc_fused_source(9, fast_libm=False)
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    assert (name, 1) in ruc_tier.ruc_module_defines(9) and said in ruc_tier.ruc_fused_source(9, fast_libm=False)
    monkeypatch.setenv(name, "0")
    assert (name, 1) not in ruc_tier.ruc_module_defines(9) and said not in ruc_tier.ruc_fused_source(9, fast_libm=False)
    monkeypatch.delenv(name)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert (name, 1) not in ruc_tier.ruc_module_defines(9)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    assert (name, 1) not in ruc_tier.ruc_module_defines(9)
    assert name in regional_speed.FIXES_ON_BY_DEFAULT_ENVS
