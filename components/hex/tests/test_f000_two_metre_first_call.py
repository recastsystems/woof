"""f000's 2 m temperature and humidity are the model's own first diagnosis of the start state (render-anywhere item 7).

Breakage: the f000 frame carried the start file's 2 m fields (the source's surface), held within 2 K of the lowest
model level, while every later hour is the model's surface layer. On the Everest cell (7,418 m, GFS 2026-11-22 12Z,
hrrrv5) f000 read 253.55 K and f001 241.65 K, though the model's own diagnosis of that same start state at step 1 was
246.91 K and its skin did not move (235.79 K at f000, 235.82 at step 1). Numbers below are that cell's, a lowland
cell's and a cell the first call leaves without a value.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from woof.hex import f000_first_call as first

KAPPA = 287.04 / 1004.5
MISSING = np.float32(-1.0e30)


def _column(t1, p1):
    """(cells, levels) theta and pressure whose lowest level is at t1 K, p1 Pa."""
    t1 = np.asarray(t1, float)
    p1 = np.asarray(p1, float)
    pressure = np.stack([p1, p1 - 1000.0], axis=1)
    theta = np.stack([t1 / (p1 / 1e5) ** KAPPA, t1 / (p1 / 1e5) ** KAPPA + 2.0], axis=1)
    return theta, pressure


# Everest cell at night, a lowland cell, a cell with no first-call value (the hold stands there).
START_T2 = np.array([254.74, 294.10, 262.00], np.float32)
START_Q2 = np.array([0.000499, 0.0140, 0.0020], np.float32)
LOWEST = np.array([251.55, 295.20, 268.00])
P1 = np.array([39000.0, 100500.0, 60000.0])
OWN_T2 = np.array([246.91, 294.40, MISSING], np.float32)
OWN_Q2 = np.array([0.000271, 0.0138, MISSING], np.float32)


def test_f000_two_metre_is_the_first_calls_own_diagnosis_at_any_height():
    theta, pressure = _column(LOWEST, P1)
    arrays = {"t2m": START_T2.copy(), "q2": START_Q2.copy()}
    record = first.two_metre_from_first_call(
        arrays, {"t2m": OWN_T2, "q2": OWN_Q2}, temperature="t2m", humidity="q2",
        theta=theta[None], pressure=pressure[None], surface_pressure=P1)
    assert record["applied"] and record["cells_from_first_call"] == 2
    assert arrays["t2m"].dtype == np.float32 and arrays["q2"].dtype == np.float32
    assert arrays["t2m"][0] == pytest.approx(246.91, abs=1e-3)          # the model's own, not 253.55 (held)
    assert arrays["t2m"][1] == pytest.approx(294.40, abs=1e-3)
    assert arrays["q2"][:2] == pytest.approx([0.000271, 0.0138], rel=1e-5)
    assert arrays["t2m"][2] == pytest.approx(266.0, abs=1e-3)           # no first-call value: the 2 K hold stands
    assert arrays["q2"][2] > START_Q2[2]                                # ... keeping its relative humidity


def test_no_first_call_keeps_the_lowest_level_hold():
    theta, pressure = _column(LOWEST, P1)
    arrays = {"t2m": START_T2.copy(), "q2": START_Q2.copy()}
    record = first.two_metre_from_first_call(arrays, None, temperature="t2m", humidity="q2",
                                             theta=theta[None], pressure=pressure[None], surface_pressure=P1)
    assert not record["applied"]
    assert np.allclose(arrays["t2m"], [253.55, 294.10, 266.0], atol=1e-3)


def test_the_mpas_writers_f000_frame_takes_the_first_calls_two_metre():
    """The writer every MPAS-route forecast uses (one card, LTS class split, same-host ranks): its held f000 frame,
    completed after step 1, carries the first call's 2 m temperature and humidity."""
    from woof.hex.mpasphys.streams_output_v842 import PhysicsStreams
    from woof.hex.output import HistoryField

    theta, pressure = _column(LOWEST, P1)
    n = LOWEST.size
    snapshot = {
        "t2m": HistoryField(START_T2.copy(), ("nCells",), {}),
        "q2": HistoryField(START_Q2.copy(), ("nCells",), {}),
        "th2m": HistoryField(np.zeros(n, np.float32), ("nCells",), {}),
        "u10": HistoryField(np.ones(n, np.float32), ("nCells",), {}),
        "theta": HistoryField(theta.astype(np.float32), ("nCells", "nVertLevels"), {}),
        "pressure": HistoryField(pressure.astype(np.float32), ("nCells", "nVertLevels"), {}),
        "surface_pressure": HistoryField(P1.astype(np.float32), ("nCells",), {}),
    }
    call = {"t2m": OWN_T2, "q2": OWN_Q2, "th2m": np.full(n, 300.0, np.float32), "u10": np.ones(n, np.float32)}
    writer = PhysicsStreams.__new__(PhysicsStreams)
    receipt: dict = {}
    writer._held_first = ([], snapshot, None, 0, receipt, None, 0)
    writer._first_frame_from_first_call = True
    writer._f000_reflectivity = None
    writer._inflight = deque()
    writer._read_first_call = lambda names: {name: call[name] for name in names if name in call}
    writer._submit_encode = lambda *args, **kwargs: None
    writer._encode = None
    record = writer.complete_first_frame()
    t2m = np.asarray(snapshot["t2m"].values)
    assert t2m[0] == pytest.approx(246.91, abs=1e-3) and t2m[1] == pytest.approx(294.40, abs=1e-3)
    assert t2m[2] == pytest.approx(266.0, abs=1e-3)
    assert np.asarray(snapshot["q2"].values)[0] == pytest.approx(0.000271, rel=1e-5)
    assert record["two_metre_from_first_call"]["cells_from_first_call"] == 2
    assert receipt["f000_first_call_diagnostics"] is record


def test_the_arwen_drivers_f000_frame_takes_the_first_calls_two_metre():
    pytest.importorskip("netCDF4")
    from woof.hex.drivers import run_cuda_v841_forecast as forecast

    theta, pressure = _column(LOWEST, P1)
    arrays = {"t2": START_T2.copy(), "q2": START_Q2.copy(), "u10": np.ones(3, np.float32),
              "v10": np.ones(3, np.float32), "theta": theta.T.copy(), "pressure": pressure.T.copy(),
              "surface_pressure": P1.astype(np.float32)}
    snapshot = {"arrays": arrays, "receipt": {"step": 0, "arrays": {name: {} for name in arrays},
                                              "f000_completed_surface_diagnostics": {"q2": {"source": "start file q2"}}}}
    record = forecast.complete_f000_from_first_call(snapshot, {"t2": OWN_T2, "q2": OWN_Q2})
    assert np.asarray(arrays["t2"])[:2] == pytest.approx([246.91, 294.40], abs=1e-3)
    assert np.asarray(arrays["t2"])[2] == pytest.approx(266.0, abs=1e-3)
    assert record["two_metre_from_first_call"]["applied"]
    assert snapshot["receipt"]["arrays"]["t2"]["minimum"] == pytest.approx(246.91, abs=1e-3)


def test_f000_two_metre_humidity_outside_the_start_surface_layer_keeps_the_start():
    """hex-t2-night (10 Dec 2026): from the hrrr-gfs blended start of the Oklahoma zoom (convection_permitting, 2026-12-08
    06Z) the first call's 2 m humidity was 2.29 g/kg in a core whose lowest level held 3.05 g/kg over a 272.4 K skin:
    f000 dewpoint -4.57 K against ASOS, f001 -1.14 K. Such a value is below both the lowest level and saturation at the
    skin, so f000 keeps the start's 2 m humidity there; a first-call value inside the band is still taken."""
    p1 = np.array([97000.0, 97000.0, 97000.0])
    lowest = np.array([273.30, 273.30, 296.0])
    theta, pressure = _column(lowest, p1)
    qv = np.stack([[0.00305, 0.00305, 0.0150], [0.0028, 0.0028, 0.0140]], axis=1)   # (cells, levels)
    skin = np.array([272.40, 272.40, 300.0])
    start_t2 = np.array([273.27, 273.27, 297.0], np.float32)
    start_q2 = np.array([0.00289, 0.00289, 0.0148], np.float32)
    own_t2 = np.array([272.47, 272.47, 297.2], np.float32)
    own_q2 = np.array([0.00229, 0.00300, 0.0153], np.float32)     # below the band / inside it / inside (daytime)
    arrays = {"t2m": start_t2.copy(), "q2": start_q2.copy()}
    record = first.two_metre_from_first_call(
        arrays, {"t2m": own_t2, "q2": own_q2}, temperature="t2m", humidity="q2",
        theta=theta[None], pressure=pressure[None], surface_pressure=p1, skin=skin, vapour=qv[None])
    assert record["humidity_cells_outside_start_surface_layer"] == 1
    assert arrays["q2"][0] == pytest.approx(0.00289, rel=1e-5)          # the start's (HRRR's), not 2.29 g/kg
    assert arrays["q2"][1] == pytest.approx(0.00300, rel=1e-5)          # the model's own where it is in the band
    assert arrays["q2"][2] == pytest.approx(0.0153, rel=1e-5)
    assert arrays["t2m"] == pytest.approx(own_t2, abs=1e-3)             # temperature as before


def test_f000_two_metre_humidity_band_reads_the_frames_own_qv():
    p1 = np.array([97000.0])
    theta, pressure = _column(np.array([273.30]), p1)
    arrays = {"t2m": np.array([273.27], np.float32), "q2": np.array([0.00289], np.float32),
              "qv": np.array([[[0.00305, 0.0028]]], np.float32), "skintemp": np.array([272.40], np.float32)}
    first.two_metre_from_first_call(
        arrays, {"t2m": np.array([272.47], np.float32), "q2": np.array([0.00229], np.float32)},
        temperature="t2m", humidity="q2", theta=theta[None], pressure=pressure[None], surface_pressure=p1)
    assert arrays["q2"][0] == pytest.approx(0.00289, rel=1e-5)
