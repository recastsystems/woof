"""The ``log_profile`` 2 m diagnostic reproduces HRRR's own 2 m temperature.

WHAT BREAKAGE THIS PREVENTS: ``ruc_2m_diagnostic = "log_profile"`` is the
block the operational RAP/HRRR branch adds to SFCDIAGS_RUCLSM, and the
HRRR recipes and the operational namelist select it to reproduce HRRR's 2 m
fields.  Until 3.0.16 nothing tied the ported block to HRRR's own output: a
recorded note even read the operational files as matching public WRF's flux
form.  A change to the block (its stability factor, the half-layer height it
is fed, or the warm-air branch) that no longer reproduces HRRR's own TMP:2 m
fails here, from 24 stable columns of HRRR's own file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COLUMNS = Path(__file__).resolve().parent / "data" / "hrrr_2m_log_profile_20261214T15_f01.json"


def test_hrrrs_own_2m_temperature_is_the_branch_block_log_profile_runs():
    """24 stable columns of HRRR's own 14 Dec 2026 15Z f01 native file (12 sea
    off Washington, 12 land in Washington and Oregon).  The branch block, as
    woof runs it under ``log_profile``, rebuilds HRRR's own 2 m temperature from
    HRRR's own skin, lowest-level temperature and lowest mass level height to
    within the files' packing; over the sea that is about a third of the way
    from the skin to the lowest level, where the flux form, fed HRRR's own
    state, sits at or next to the lowest level's temperature."""
    from woof.core.ruc_runtime import _sfcdiags_log_profile
    doc = json.loads(COLUMNS.read_text(encoding="utf-8"))
    cols = doc["columns"]
    assert {c["kind"] for c in cols} == {"sea", "land"} and len(cols) == 24
    f32 = np.float32
    tsk = np.array([c["tsk"] for c in cols], f32)
    t1 = np.array([c["t1"] for c in cols], f32)
    half = np.array([c["half_layer_m"] for c in cols], f32)
    hrrr = np.array([c["t2_hrrr"] for c in cols], "f8")
    assert np.all(t1 > tsk)
    one = np.ones_like(tsk)
    t2, _, _ = _sfcdiags_log_profile(tsk=tsk, t1=t1, qlev1=one, qsfcmr=one, half_layer=half,
                                     scale=one, t2=t1.copy(), th2=t1.copy(), q2=one.copy())
    miss = np.abs(t2.astype("f8") - hrrr)
    # The files pack each temperature in steps of 1/16 K (every skin-to-2 m
    # and skin-to-lowest-level difference below is a multiple of 0.0625 K),
    # so three packed inputs carry up to about 0.1 K between them.
    steps = (hrrr - tsk.astype("f8")) / 0.0625
    assert np.allclose(steps - np.round(steps), steps[0] - np.round(steps[0]), atol=1e-3)
    assert miss.max() < 0.1, miss
    assert np.median(miss) < 0.025, miss
    sea = np.array([c["kind"] == "sea" for c in cols])
    share = ((hrrr - tsk) / (t1 - tsk))[sea & (t1 - tsk > 0.3)]
    assert share.size >= 6 and np.all(share < 0.5), share
