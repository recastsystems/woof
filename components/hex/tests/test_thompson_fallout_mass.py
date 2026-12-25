"""Correct-mode WB10: what falls out of hex's Thompson reaches the ground (thompson_v842._WB10).

THE BREAKAGE THIS PREVENTS: MPAS's Thompson lets rain, snow and ice fall by the density of dry air it recomputes from the
step's new temperature, while the model keeps the dry air of a layer.  Rain leaves layers that condensation warms and
enters layers that its evaporation cools, so the column loses more than the ground receives: 0.1 per cent of the rain of a
3 km region (HRRR start, 21 May 2024 12Z), up to 3.5 per cent in a column under a strong updraft.

Forty-eight columns of that region in its 45th minute (24 that lost most, 24 other wet ones) take one step of the kernel's
own text, compiled for the host (cuda_on_host.h).  On the dry air the model keeps, the column's water and the fallout must balance.
"""
from pathlib import Path

import numpy as np
import pytest

import test_thompson_closed_collection as harness
from woof.hex import numerics as hexnum
from woof.hex.mpasphys import thompson_aero_v842 as aero, thompson_v842 as core
from woof.hex.mpasphys import resources_build as resources
from woof.hex.mpasphys.driver_v842 import resolve_namelist

COLUMNS = Path(__file__).with_name("thompson_fallout_columns.npz")


def _made(corrections, numerics, work):
    """mm of water each column makes in the step, on the dry air it started with."""
    deck = np.load(COLUMNS)
    f = {k: deck[k].copy() for k in deck.files}
    nz, n = f["qv"].shape
    for name in ("rainprod", "evapprod", "re_cloud", "re_ice", "re_snow", "w"):
        f[name] = np.zeros((nz, n), np.float32)
    surface = {k: np.zeros(n, np.float32) for k in (*core.SURFACE_ARGUMENTS, "nifa2d", "nwfa2d", "cloudncv")}
    surface["ntc"][...], surface["muc"][...] = 1.0e8, 12.0
    before = {k: v.astype(np.float64) for k, v in f.items()}
    work.mkdir()
    harness._host(f, surface, numerics, corrections, work)
    dry = before["p"] / (287.0 * before["th"] * before["pii"] * (1.0 + before["qv"] * 461.6 / 287.0)) * before["dz"]
    return (dry * sum(f[k].astype(np.float64) - before[k] for k in harness.WATER)).sum(0) \
        + surface["rainncv"].astype(np.float64) + surface["cloudncv"]


@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_the_ground_receives_what_the_column_loses(numerics, monkeypatch, tmp_path):
    nz, n = np.load(COLUMNS)["qv"].shape
    monkeypatch.setattr(hexnum, "mode", lambda: numerics)
    monkeypatch.setattr(harness, "NZ", nz)
    monkeypatch.setattr(harness, "N", n)
    lost = _made(("WB1", "WB8"), numerics, tmp_path / "before")
    kept = _made(("WB1", "WB8", "WB10"), numerics, tmp_path / "after")
    assert lost.min() < -2e-3 and lost.mean() < -5e-4 and lost.max() < 1e-4      # one-sided
    # with Thompson's gas constants (287.04 and 0.622) every column still lost 0.014 per cent of its rain
    assert np.abs(kept).max() < 1e-5 and abs(kept.sum()) < 2e-5 * np.abs(lost).sum() + 1e-5


@pytest.mark.parametrize("numerics", ["fast", "strict"])
@pytest.mark.parametrize("module", [core, aero])
def test_every_form_of_the_text_carries_it_and_the_native_text_does_not(module, numerics):
    maths = resources.thompson_maths(resources._vendored_maths())
    for workspace in (False, True):
        texts = [module.cuda_source(device_math_source=maths, max_levels=55, numerics=numerics, workspace=workspace, corrections=c)
                 for c in (("WB1", "WB3", "WB8"), ("WB1", "WB3", "WB8", "WB10"))]
        assert texts[0].count("= tc_div(tc_mul(0.622f,pres") - texts[1].count("= tc_div(tc_mul(0.622f,pres") == 4


def test_a_plain_run_carries_it():
    deck = "&physics\nconfig_physics_suite='convection_permitting'\n/"
    assert "WB10" in resolve_namelist(deck, physics_mode="correct", default_backend="hex-cuda").corrections
    assert not resolve_namelist(deck, physics_mode="exact", default_backend="hex-cuda").corrections
