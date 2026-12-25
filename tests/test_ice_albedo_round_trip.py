"""A cell part ice holds the ice's albedo mixed with open water's: every land model that takes it apart gets the ice's back.

The prognostic sea ice (woof/ocean/seaice) mixed with water at 0.06, RUC, Noah and SSiB take apart with 0.08: the ice came
out 0.02 x (1 - share) / share too dark, 0.18 at a share of 0.1 and below zero under 0.025.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import woof
from conftest import requires_gpu
from woof.core.landuse import WATER_ALBEDO

KERNELS = Path(woof.__file__).parent / "core" / "kernels"
SHARES = np.float32([0.02, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.98, 1.0])
#: The land models whose kernels hold the number themselves: taking apart, and mixing again after the land step.
IN_KERNELS = {
    "RUC": ("ruc_fused_driver.cuh", r"D_F\(alb\)=Q\(B\(D_F\(alb\),M\(B\(1\.0f,D_F\(xice\)\),([\d.]+)f", r"REBLEND\(alb,([\d.]+)f\)"),
    "SSiB": ("ssib.cu", r"CV\(ALBEDO\) - \(1\.f - xice\) \* ([\d.]+)f", r"CV\(ALBEDO\) \* xice\) \+ \(\(1\.0f - xice\) \* ([\d.]+)f"),
}


@pytest.mark.parametrize("scheme", sorted(IN_KERNELS))
def test_the_land_kernels_hold_the_same_water_albedo(scheme):
    name, *patterns = IN_KERNELS[scheme]
    text = (KERNELS / name).read_text(encoding="utf-8")
    for pattern in patterns:
        assert [float(value) for value in re.findall(pattern, text)] == [WATER_ALBEDO]


def _mixed_by_the_ice_model(snow):
    """The grid-cell albedo and share after one step of the prognostic ice, one column for each share."""
    import cupy as cp
    from test_prognostic_seaice import config, fields
    from woof.ocean.seaice import initialize, step
    driver, atmosphere = fields(cp, size=(1, SHARES.size), snow=snow, sw=100.0)
    planes = {k: v for k, v in driver.fields.items() if not k.startswith("ice_")}
    planes["xice"] = cp.asarray(SHARES[None])
    initialize(planes, config())
    driver.fields, driver.bldt_seconds = planes, 1.0
    step(driver, atmosphere, config())
    return driver.fields


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("snow,ice", ((0.0, 0.65), (50.0, 0.80)))
def test_every_land_model_gets_the_ices_albedo_back(snow, ice):
    import cupy as cp
    from woof.core.noah_fractional_seaice import before_lsm
    from woof.core.ruc_runtime import _ruc_fractional_deblend
    f = _mixed_by_the_ice_model(snow)
    share = cp.asnumpy(f["xice"])
    np.testing.assert_allclose(share, SHARES[None], rtol=1e-3)
    mixed = cp.asnumpy(f["albedo"])
    got = {"RUC, whole arrays": cp.asnumpy(_ruc_fractional_deblend(
        f["albedo"], WATER_ALBEDO, f["xice"], cp.ones(share.shape, dtype=bool), arrays=cp))}
    for scheme, (name, apart, _) in IN_KERNELS.items():
        water = np.float32(re.search(apart, (KERNELS / name).read_text(encoding="utf-8"))[1])
        got[scheme] = (mixed - (1 - share) * water) / share
    before_lsm(f, 10)
    got["Noah"] = cp.asnumpy(f["albedo"])
    for scheme, albedo in got.items():
        np.testing.assert_allclose(albedo, ice, atol=2e-5, err_msg=scheme)
