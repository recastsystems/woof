"""The gfs_v17 start splits the analysis's soil water by Noah-MP's own frozen-soil rule.

THE BREAKAGE THIS PREVENTS (gfs_v17 at 60 km from GFS 16 Dec 2026 12Z, gpuwm 3.0.16): the start kept GFS v16's
(Noah's) liquid soil water, more than Noah-MP's supercooled limit in frozen soil, so the first land step froze the
excess and its latent heat warmed the soil toward 0 C: 5,676 snow-covered cells' top layer warmed 5 K or more in the
first hour (mean 261.5 to 267.8 K).  Ice the analysis kept in soil above freezing melted the same way and cooled the
soil.  These tests run Noah-MP's own PHASECHANGE (core/noahmp_thermal.py) on a started column: with the analysis's
split it moves the soil by kelvins, with the start's split it moves nothing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import woof
from woof import gfs_v17_start as start
from woof.core import noahmp_thermal as thermal

TABLE = start.read_noahmp_table(Path(woof.__file__).resolve().parent / "data" / "gfs_v17" / "noahmptable.tbl")
DZS = np.array(start.DZS)
CWAT, CICE, CSOIL, CPAIR = 4.188e6, 2.094e6, 2.00e6, 1004.64 * 1.2
LOAM = 6          # STATSGO loam
GRASS = 10        # IGBP grassland


def _limit(t, stype, vtype=GRASS):
    i = stype - 1
    smcmax = 0.45 if vtype == TABLE["isurban"] else TABLE["smcmax"][i]
    smp = start.NOAHMP_HFUS * (start.NOAHMP_TFRZ - t) / (start.NOAHMP_GRAV * t)
    return smcmax * (smp / TABLE["psisat"][i]) ** (-1.0 / TABLE["bexp"][i])


def _first_phasechange(stc4, smc4, slc4, stype=LOAM, dt=720.0):
    """Noah-MP's PHASECHANGE on one snow-free soil column: (new soil temperatures, water frozen per layer)."""
    i = stype - 1
    smcmax = np.full(4, TABLE["smcmax"][i])
    psisat = np.full(4, TABLE["psisat"][i])
    bexp = np.full(4, TABLE["bexp"][i])
    hcpct = slc4 * CWAT + (1 - smcmax) * CSOIL + (smcmax - smc4) * CPAIR + (smc4 - slc4) * CICE
    nsnow = thermal.NSNOW
    dzsnso = np.concatenate([np.zeros(nsnow), DZS])
    fact = np.concatenate([np.ones(nsnow), dt / (hcpct * DZS)])
    stc = np.concatenate([np.zeros(nsnow), stc4])
    out = thermal.phasechange(0, 1, dt, fact, dzsnso, stc, np.zeros(nsnow), np.zeros(nsnow), 0.0, 0.0,
                              smc4, slc4, smcmax, psisat, bexp)
    return np.asarray(out[0][nsnow:], float), np.asarray(out[6], float) - slc4


def test_frozen_soil_keeps_no_more_liquid_than_noahmp_allows():
    t = np.array([[262.0, 262.0, 278.0, 262.0, 262.0, 262.0]] * 4)
    smc = np.full((4, 6), 0.30)
    slc = np.full((4, 6), 0.20)
    slc[:, 1] = 0.01                                     # under the limit: kept
    vtype = np.array([GRASS, GRASS, GRASS, TABLE["isice"], GRASS, TABLE["isurban"]])
    stype = np.full(6, LOAM)
    land = np.array([True, True, True, True, False, True])
    out, counts = start.partition_soil_water(t, smc, slc, vtype, stype, land, TABLE)
    limit = _limit(262.0, LOAM)
    assert 0.01 < limit < 0.20
    np.testing.assert_allclose(out[:, 0], limit, rtol=1e-12)
    np.testing.assert_array_equal(out[:, 1], 0.01)
    np.testing.assert_array_equal(out[:, 2], 0.30)        # above freezing: no ice
    np.testing.assert_array_equal(out[:, 3], 0.20)        # glacier: left as the cold start made it
    np.testing.assert_array_equal(out[:, 4], 0.20)        # not land
    np.testing.assert_allclose(out[:, 5], _limit(262.0, LOAM, TABLE["isurban"]), rtol=1e-12)
    assert counts == {"frozen_cells": 2, "thawed_cells": 1, "layers_changed": 12}


@pytest.mark.parametrize("temps", [(261.5, 267.0, 268.4, 270.0), (255.0, 262.0, 266.0, 269.5)])
def test_the_first_land_step_no_longer_freezes_the_start(temps):
    stc = np.array(temps)
    smc = np.array([0.32, 0.30, 0.29, 0.28])
    analysis = 0.42 * smc                                  # the analysis's under-snow liquid share (GFS, 16 Dec)
    before, frozen_before = _first_phasechange(stc, smc, analysis)
    assert (before - stc)[0] > 2.0, before - stc           # the defect: the start freezes, the soil jumps
    assert (frozen_before < 0).all()
    started, _ = start.partition_soil_water(stc[:, None], smc[:, None], analysis[:, None], np.array([GRASS]),
                                            np.array([LOAM]), np.array([True]), TABLE)
    after, frozen_after = _first_phasechange(stc, smc, started[:, 0])
    assert np.abs(after - stc).max() < 0.01, after - stc
    assert np.abs(frozen_after).max() < 1e-6


def test_thawed_soil_starts_with_no_ice():
    stc = np.array([276.0, 275.0, 274.0, 273.5])
    smc = np.array([0.30, 0.30, 0.30, 0.30])
    analysis = smc - 0.04
    before, _ = _first_phasechange(stc, smc, analysis)
    assert (before - stc).min() < -2.0                     # the analysis's ice melts and cools the soil
    started, _ = start.partition_soil_water(stc[:, None], smc[:, None], analysis[:, None], np.array([GRASS]),
                                            np.array([LOAM]), np.array([True]), TABLE)
    after, _ = _first_phasechange(stc, smc, started[:, 0])
    np.testing.assert_allclose(after, stc, atol=1e-4)


def test_the_word_that_keeps_the_analysis_split(monkeypatch):
    from woof.core import regional_speed
    monkeypatch.setattr(regional_speed, "strict_requested", lambda environ=None: False)
    monkeypatch.delenv(start.SOIL_LIQUID_ENV, raising=False)
    assert start.soil_liquid_mode() == "noahmp"
    monkeypatch.setattr(regional_speed, "strict_requested", lambda environ=None: True)
    assert start.soil_liquid_mode() == "source"          # strict numerics: NOAA's cold start as written
    monkeypatch.setenv(start.SOIL_LIQUID_ENV, "noahmp")
    assert start.soil_liquid_mode() == "noahmp"
    monkeypatch.setattr(regional_speed, "strict_requested", lambda environ=None: False)
    monkeypatch.setenv(start.SOIL_LIQUID_ENV, "source")
    assert start.soil_liquid_mode() == "source"
    monkeypatch.setenv(start.SOIL_LIQUID_ENV, "maybe")
    with pytest.raises(ValueError, match="noahmp"):
        start.soil_liquid_mode()


def test_the_koren_option_keeps_the_analysis_liquid_in_frozen_soil():
    # WOOF_GFS_V17_NOAHMP_OPTIONS=FRZ=2 runs Noah-MP's Koren form, the analysis's own: frozen soil keeps its liquid,
    # and ice above freezing still melts at the start.
    stc = np.array([[265.0], [276.0]])
    smc = np.array([[0.30], [0.30]])
    analysis = np.array([[0.20], [0.26]])
    out, counts = start.partition_soil_water(stc, smc, analysis, np.array([GRASS]), np.array([LOAM]),
                                             np.array([True]), TABLE, frz=2)
    assert out[0, 0] == pytest.approx(0.20) and out[1, 0] == pytest.approx(0.30)
    assert counts == {"frozen_cells": 0, "thawed_cells": 1, "layers_changed": 1}
    out1, _ = start.partition_soil_water(stc, smc, analysis, np.array([GRASS]), np.array([LOAM]),
                                         np.array([True]), TABLE)
    assert out1[0, 0] == pytest.approx(_limit(265.0, LOAM))
