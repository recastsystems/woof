"""Post-LSM Q2 on the MPAS route takes MYNN's own bound in correct mode (woof hex 0.7.6 convection_permitting zoom:
Q2 30.7 g/kg against 20.5 at the lowest level over tropical land, 120 g/kg at f000)."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import sfclay_mm5_v842 as sfc


def test_applies_only_for_mynn_with_noah_in_correct_mode():
    opts = {'config_sfclayer_scheme': 'sf_mynn', 'config_lsm_scheme': 'sf_noah'}
    assert sfc.mynn_q2_bound_applies(opts, SimpleNamespace(mode='correct'))
    assert not sfc.mynn_q2_bound_applies(opts, SimpleNamespace(mode='exact'))
    assert not sfc.mynn_q2_bound_applies(dict(opts, config_sfclayer_scheme='sf_monin_obukhov'),
                                         SimpleNamespace(mode='correct'))
    assert not sfc.mynn_q2_bound_applies(dict(opts, config_lsm_scheme='sf_ruc'), SimpleNamespace(mode='correct'))


def test_bound_on_the_zoom_cells():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    q2 = cp.asarray([0.03066, 0.120, 0.0010, 0.0180], cp.float32)
    qsfc = cp.asarray([0.0353, 0.0400, 0.0008, 0.0150], cp.float32)
    qv = cp.asarray([[0.0205, 0.019], [0.0170, 0.016], [0.0012, 0.0011], [0.0190, 0.018]], cp.float32)
    sfc.bound_q2_as_mynn(q2, qsfc, qv)
    assert np.allclose(cp.asnumpy(q2), [1.05 * 0.0205, 1.05 * 0.0170, 0.0010, 0.0180], rtol=1e-6)


def saturation_over_ice(kelvin, pascal):
    vapour = 610.78 * np.exp(21.8745584 * (kelvin - 273.16) / (kelvin - 7.66))
    return 0.622 * vapour / (pascal - vapour)


def test_a_surface_humidity_below_zero_becomes_saturation_at_the_skin_or_the_air_above():
    """Calm air over snow and sea ice: frost over a near-zero exchange put q2 and qsfc below zero."""
    pytest.importorskip("cupy")
    skin = np.array([233.0, 233.0, 300.0, 250.0], np.float32)
    pressure = np.array([1.0e5, 1.0e5, 9.0e4, 6.0e4], np.float32)
    qv = np.array([[0.0004, 0.0004], [0.00005, 0.0001], [0.012, 0.011], [0.0005, 0.0005]], np.float32)
    q2 = np.array([-0.0002, 0.0001, 0.013, 0.0003], np.float32)
    qsfc = np.array([-0.001, -0.002, 0.016, 0.0004], np.float32)
    kept = q2[1:].copy(), qsfc[2:].copy()
    sfc.humidity_above_zero(q2, qsfc, qv, skin, pressure)
    assert np.isclose(q2[0], saturation_over_ice(233.0, 1.0e5), rtol=1e-4) and np.isclose(qsfc[0], q2[0])
    assert np.isclose(qsfc[1], 0.00005)                                      # no wetter than the air above it
    assert np.array_equal(q2[1:], kept[0]) and np.array_equal(qsfc[2:], kept[1])
    assert q2.min() > 0.0 and qsfc.min() > 0.0 and q2.dtype == np.float32


@pytest.mark.parametrize("scheme, mode, floored", [("sf_monin_obukhov", "correct", True), ("sf_mynn", "correct", True),
                                                   ("sf_monin_obukhov", "exact", False), ("sf_mynn", "exact", False)])
def test_the_post_land_diagnostic_keeps_humidity_above_zero_in_correct_mode_only(monkeypatch, scheme, mode, floored):
    cp = pytest.importorskip("cupy")
    diag = {"q2": np.array([-0.0002, 0.0003], np.float32), "qsfc": np.array([-0.001, 0.0004], np.float32)}

    class Provider(dict):
        native = SimpleNamespace(get_constant=lambda name: 1.0)
        session = SimpleNamespace(config=SimpleNamespace(mode=mode),
                                  layout=SimpleNamespace(indices={("state", "index_qv"): 1}))

        def begin(self, call, arguments): pass
        def commit(self): self.committed = True
        def field(self, pool, name): return self[pool][name]

    Provider.cp = SimpleNamespace(asarray=lambda values, dtype: np.asarray(values, dtype), float32=np.float32)
    provider = Provider(
        diag={"surface_pressure": np.array([1.0e5, 1.0e5], np.float32)}, diag_physics=diag,
        sfc_input={"skintemp": np.array([233.0, 250.0], np.float32), "xland": np.array([1.0, 2.0], np.float32),    # the bound is for land and ice
                   "xice": np.zeros(2, np.float32)}, scalar_state={"xice_threshold": 0.5},
        state={"scalars": np.array([[[0.0004, 0.0004], [0.0004, 0.0004]]], np.float32)})
    monkeypatch.setattr(sfc, "run_surface_diagnostics", lambda **arguments: None)
    sfc.run_native_diagnostics(provider, SimpleNamespace(
        options={"config_lsm_scheme": "sf_noah", "config_sfclayer_scheme": scheme}))
    assert provider.committed and (diag["q2"][0] > 0.0) is np.bool_(floored) and (diag["qsfc"][0] > 0.0) is np.bool_(floored)
    assert np.isclose(diag["q2"][1], 0.0003) and np.isclose(diag["qsfc"][1], 0.0004)


def test_the_bound_leaves_open_sea_to_the_surface_layer(monkeypatch):
    """Dry air over warm sea, 120 km globe, convection_permitting, GFS of 21 May 2024 12Z, one hour in: the Persian Gulf
    (two cells) and the sea off Libya. Their q2 is MPAS's diagnostic, near GFS's 2 m analysis there (10.9, 15.1 and 13.0
    g/kg); the bound gave 8.0, 9.8 and 7.0. The land cell and the cell under ice keep the bound."""
    cp = pytest.importorskip("cupy")
    level = np.array([0.00765, 0.00933, 0.00667, 0.0205, 0.0009], np.float32)
    native = np.array([0.01585, 0.01613, 0.01121, 0.03066, 0.0014], np.float32)
    diag = {"q2": native.copy(), "qsfc": np.array([0.0267, 0.0240, 0.0170, 0.0353, 0.0030], np.float32)}

    class Provider(dict):
        native = SimpleNamespace(get_constant=lambda name: 1.0)
        session = SimpleNamespace(config=SimpleNamespace(mode="correct"),
                                  layout=SimpleNamespace(indices={("state", "index_qv"): 1}))

        def begin(self, call, arguments): pass
        def commit(self): pass
        def field(self, pool, name): return self[pool][name]

    Provider.cp = SimpleNamespace(asarray=lambda values, dtype: np.asarray(values, dtype), float32=np.float32)
    provider = Provider(
        diag={"surface_pressure": np.full(5, 1.0e5, np.float32)}, diag_physics=diag,
        sfc_input={"skintemp": np.array([303.3, 301.5, 295.7, 305.0, 262.0], np.float32),
                   "xland": np.array([2, 2, 2, 1, 1], np.float32), "xice": np.array([0, 0, 0.01, 0, 1], np.float32)},
        scalar_state={"xice_threshold": 0.02}, state={"scalars": np.stack([level, level], axis=1)[None]})
    monkeypatch.setattr(sfc, "run_surface_diagnostics", lambda **arguments: None)
    sfc.run_native_diagnostics(provider, SimpleNamespace(
        options={"config_lsm_scheme": "sf_noah", "config_sfclayer_scheme": "sf_mynn"}))
    np.testing.assert_array_equal(diag["q2"][:3], native[:3])
    np.testing.assert_allclose(diag["q2"][3:], 1.05 * level[3:], rtol=1e-6)
