"""The CUDA column door must preserve absent and unknown species semantics."""
from types import SimpleNamespace
import numpy as np
import pytest

pytestmark = pytest.mark.gpu
cp = pytest.importorskip("cupy")
from woof.ensemble.visibility import diagnose, INPUT_NAMES


def test_resident_and_streamed_visibility_use_same_columns_and_mask_bad_present_species():
    shape = (128, 160)
    volume = (4,) + shape
    p = cp.full(volume, 100000, cp.float32)
    theta = cp.full(volume, 280, cp.float32)
    qv = cp.full(volume, .01, cp.float32)
    qc = cp.zeros(volume, cp.float32)
    qc[1, :, :80] = .0001
    qc[3, :, 80:] = .1  # Above the three sampled levels, no surface attenuation.
    state = SimpleNamespace(p=p, pb=cp.zeros(4, cp.float32), thp=theta, thb=cp.zeros(4, cp.float32), qv=qv, qc=qc)
    vis = cp.empty(shape, cp.float32)
    flag = cp.empty_like(vis)
    workspace = {f"headline:visibility:{name}": cp.empty((3,) + shape, cp.float32) for name in INPUT_NAMES}
    assert diagnose(state=state, fields={}, streamed=False, visibility=vis,
                    fog_flag=flag, workspace=workspace, array_module=cp)
    resident = vis.copy()
    assert bool(cp.all(vis[:, :80] < 400))
    assert bool(cp.all(flag[:, :80] == 1))
    cp.testing.assert_allclose(vis[:, 80:], np.float32(12180.17549129514), rtol=1.e-6)
    fields = {"P": cp.asnumpy(p), "PB": np.zeros(volume, np.float32),
              "T": cp.asnumpy(theta - 300), "QVAPOR": cp.asnumpy(qv), "QCLOUD": cp.asnumpy(qc)}
    assert diagnose(state=None, fields=fields, streamed=True, visibility=vis,
                    fog_flag=flag, workspace=workspace, array_module=cp)
    cp.testing.assert_array_equal(vis, resident)
    fields["QRAIN"] = np.zeros(volume, np.float32)
    fields["QRAIN"][2, 4, 5] = np.nan
    assert diagnose(state=None, fields=fields, streamed=True, visibility=vis,
                    fog_flag=flag, workspace=workspace, array_module=cp)
    assert bool(cp.isnan(vis[4, 5])) and bool(cp.isnan(flag[4, 5]))
    del fields["QCLOUD"]
    assert not diagnose(state=None, fields=fields, streamed=True, visibility=vis,
                        fog_flag=flag, workspace=workspace, array_module=cp)


def _clear_moist_state(use_theta_m):
    """A resident state of ordinary magnitudes: the clear-air haze limit reads every bit of T and P."""
    from woof.config import RunConfig
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import DomainState

    cfg = RunConfig(nx=96, ny=64, nz=8, dx=3000.0, dy=3000.0, ztop=8000.0, dt=10.0, run_seconds=20.0,
                    moist=True, mp_physics=6, use_theta_m=use_theta_m)
    coord = make_vertical_coord(cfg.nz, hybrid_opt=cfg.hybrid_opt, etac=cfg.etac)
    state = DomainState(cfg)
    state.load_base(coord, make_base_state(coord, lambda z: 300.0 + 0.003 * np.asarray(z, float),
                                           cfg.p_surf, cfg.ztop))
    rng = np.random.default_rng(3018)
    volume = tuple(state.p.shape)
    state.thp[...] = cp.asarray(rng.normal(-6.0, 4.0, volume), cp.float32)
    state.qv[...] = cp.asarray(rng.uniform(2.0e-3, 1.1e-2, volume), cp.float32)
    noise = cp.asarray(rng.normal(0.0, 400.0, volume), cp.float32)
    state.p[...] = (state.pb if state.pb.ndim == 3 else state.pb[:, None, None]) + noise
    if getattr(state, "p_perturbation", None) is not None:
        state.p_perturbation[...] = noise
    return state


@pytest.mark.parametrize("use_theta_m", [0, 1])
def test_a_resident_state_and_its_own_history_frame_give_the_same_words(use_theta_m):
    """A tiled member's visibility comes from its frame, a whole-card member's from its state."""
    from woof.io.wrfout import _device_state_frame

    state = _clear_moist_state(use_theta_m)
    shape = tuple(state.p.shape[1:])
    workspace = {f"headline:visibility:{name}": cp.empty((3,) + shape, cp.float32) for name in INPUT_NAMES}
    frame = {name: cp.asnumpy(value) for name, value in _device_state_frame(state).items()}
    seen = []
    for streamed in (False, True):
        vis, flag = cp.empty(shape, cp.float32), cp.empty(shape, cp.float32)
        assert diagnose(state=None if streamed else state, fields=frame if streamed else {}, streamed=streamed,
                        visibility=vis, fog_flag=flag, workspace=workspace, array_module=cp)
        seen.append(cp.asnumpy(vis))
    assert np.isfinite(seen[0]).all() and seen[0].std() > 100.0
    assert seen[0].tobytes() == seen[1].tobytes()
