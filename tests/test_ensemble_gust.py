"""The ensemble member gust (woof.ensemble.gust) is the single-run map's gust (rustwx_calc::surface::gust_10m).

Breakage these prevent: a member gust that picks a different boundary-layer-top level, damps differently, drops the
floor at the 10 m wind, or treats a missing PBLH as zero would draw ensemble gust maps that disagree with the
single-run gust map of the same member.
"""
import inspect

import numpy as np
import pytest

from woof.ensemble import gust
from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector


def test_switch_is_off_by_default_and_reserves_nothing_when_off(tmp_path, monkeypatch):
    # Unsaid (None), the gust follows the percentile switch, which is off unless asked.
    assert inspect.signature(HeadlineDiagnosticCollector).parameters["gust"].default is None
    from datetime import datetime
    monkeypatch.delenv("WOOF_ENSEMBLE_PERCENTILES", raising=False)
    plain = HeadlineDiagnosticCollector(tmp_path, members=2, renderer=tmp_path / "r", start_time=datetime(2026, 12, 13),
                                        array_module=np)
    assert plain.gust is False and plain.gust_unavailable is None
    collector = object.__new__(HeadlineDiagnosticCollector)
    collector.requests, collector.events = (), {}
    collector.gust = False
    assert not any(spec.name.startswith("gust:") for spec in collector.memory_plan((40, 50)).arrays)
    collector.gust = True
    names = {spec.name for spec in collector.memory_plan((40, 50)).arrays}
    assert {"gust:out", "gust:u", "gust:v", "gust:status"} <= names


def test_numpy_reference_hand_columns():
    # mass heights 50, 200, 450, 800, 1250 m; level winds 6, 8, 12, 15, 20 m/s; 10 m wind 5 m/s unless noted.
    height = np.array([50.0, 200.0, 450.0, 800.0, 1250.0])[:, None].repeat(5, 1)
    wspd = np.array([6.0, 8.0, 12.0, 15.0, 20.0])[:, None].repeat(5, 1)
    pblh = np.array([300.0, 0.0, np.nan, 300.0, 5000.0])
    w10 = np.array([5.0, 5.0, 5.0, 30.0, 5.0])
    got = gust.reference(height, wspd, pblh, w10)
    np.testing.assert_allclose(got[[0, 1, 3, 4]], [5 + 7 * 0.85, 6.0, 30.0, 5 + 15 * 0.5], rtol=1e-6)
    assert np.isnan(got[2])


cp = None


def _cupy():
    global cp
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    return cp


def _workspace(xp, shape):
    return {spec.name: xp.zeros(spec.shape, dtype=spec.dtype) for spec in gust.memory_plan(shape).arrays}


def _hand_frame():
    """Eight columns on a 2 x 4 grid, one case each (see the expected values in the test below)."""
    ny, nx, nz = 2, 4, 5
    zstag = np.array([0.0, 100.0, 300.0, 600.0, 1000.0, 1500.0])
    winds = np.array([6.0, 8.0, 12.0, 15.0, 20.0], np.float32)
    u = np.broadcast_to(winds[:, None, None], (nz, ny, nx + 1)).astype(np.float32).copy()
    u[2, 1, 0] = np.nan                     # column (1, 0): its boundary-layer-top wind is missing
    v = np.zeros((nz, ny + 1, nx), np.float32)
    ph = np.zeros((nz + 1, ny, nx), np.float32)
    phb = np.broadcast_to((zstag * gust.GRAVITY).astype(np.float32)[:, None, None], (nz + 1, ny, nx)).copy()
    hgt = np.zeros((ny, nx), np.float32)
    # row 0: PBLH between levels 1 and 2; PBLH 0; PBLH NaN; top wind (12) below a 30 m/s 10 m wind
    # row 1: NaN top wind; PBLH above every level; PBLH just below level 1's height; PBLH negative
    pblh = np.array([[300.0, 0.0, np.nan, 300.0], [300.0, 5000.0, 199.0, -10.0]], np.float32)
    u10 = np.array([[3.0, 3.0, 3.0, 30.0], [3.0, 3.0, 3.0, 3.0]], np.float32)
    v10 = np.array([[4.0, 4.0, 4.0, 0.0], [4.0, 4.0, 4.0, 4.0]], np.float32)
    return dict(U=u, V=v, PH=ph, PHB=phb, HGT=hgt, PBLH=pblh, U10=u10, V10=v10)


def _reference(frame):
    height, wspd, w10 = gust.frame_columns(frame["U"], frame["V"], frame["PH"], frame["PHB"], frame["HGT"],
                                           frame["U10"], frame["V10"])
    return gust.reference(height, wspd, frame["PBLH"], w10).reshape(frame["HGT"].shape)


@pytest.mark.gpu
def test_gpu_gust_hand_columns_and_reference():
    xp = _cupy()
    frame = _hand_frame()
    workspace = _workspace(xp, (2, 4))
    got = xp.asnumpy(gust.diagnose(frame, workspace=workspace, array_module=xp))
    expected = np.array([[5 + 7 * 0.85, 6.0, np.nan, 30.0],
                         [np.nan, 5 + 15 * 0.5, 5 + 3 * (1 - 199.0 / 2000.0), 6.0]], np.float32)
    np.testing.assert_allclose(got, expected, rtol=2e-6, equal_nan=True)
    np.testing.assert_array_equal(got.view(np.uint32), _reference(frame).view(np.uint32))


@pytest.mark.gpu
def test_gpu_gust_equals_reference_bit_for_bit_and_resident_equals_streamed():
    xp = _cupy()
    rng = np.random.default_rng(7)
    ny, nx, nz = 23, 31, 18
    hgt = rng.uniform(0, 2500, (ny, nx)).astype(np.float32)
    dz = rng.uniform(20, 400, (nz + 1, ny, nx))
    dz[0] = 0
    zstag = np.cumsum(dz, axis=0) + hgt[None].astype(np.float64)
    base = np.linspace(0, 20000, nz + 1) * gust.GRAVITY
    phb_level = base.astype(np.float32)
    ph = (zstag * gust.GRAVITY - base[:, None, None]).astype(np.float32)
    u = rng.normal(0, 15, (nz, ny, nx + 1)).astype(np.float32)
    v = rng.normal(0, 15, (nz, ny + 1, nx)).astype(np.float32)
    pblh = rng.uniform(-50, 4000, (ny, nx)).astype(np.float32)
    pblh[0, :5] = 0
    pblh[1, 3] = np.nan
    u10 = rng.normal(0, 10, (ny, nx)).astype(np.float32)
    v10 = rng.normal(0, 10, (ny, nx)).astype(np.float32)
    shift = (np.float32(2.5), np.float32(-1.25))
    # The history frame of a moving domain: ground-relative winds, PHB written per cell.
    frame = dict(U=u + shift[0], V=v + shift[1], PH=ph,
                 PHB=np.broadcast_to(phb_level[:, None, None], (nz + 1, ny, nx)).copy(),
                 HGT=hgt, PBLH=pblh, U10=u10, V10=v10)
    expected = _reference(frame)
    workspace = _workspace(xp, (ny, nx))
    streamed = xp.asnumpy(gust.diagnose(frame, workspace=workspace, array_module=xp)).copy()
    np.testing.assert_array_equal(streamed.view(np.uint32), expected.view(np.uint32))
    # A resident member: device state, frame-relative winds plus the shift, PHB one value per level.
    from types import SimpleNamespace
    state = SimpleNamespace(u=xp.asarray(u), v=xp.asarray(v), php=xp.asarray(ph), phb=xp.asarray(phb_level),
                            ht=xp.asarray(hgt), _moving_frame_velocity=(float(shift[0]), float(shift[1])))
    inputs, moved = gust.member_inputs(state=state, streamed=False,
                                       fields={"PBLH": xp.asarray(pblh), "U10": xp.asarray(u10), "V10": xp.asarray(v10)})
    resident = xp.asnumpy(gust.diagnose(inputs, workspace=_workspace(xp, (ny, nx)), array_module=xp, shift=moved))
    np.testing.assert_array_equal(resident.view(np.uint32), expected.view(np.uint32))
    assert np.isnan(resident[1, 3]) and np.isfinite(resident[0, :5]).all()


def test_member_without_its_rows_has_no_gust():
    assert gust.member_inputs(state=None, fields={"U10": 1, "V10": 1}, streamed=True) is None
