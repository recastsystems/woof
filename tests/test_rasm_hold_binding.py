"""The fast mean must retain the time-t producer while the solve advances."""
from types import SimpleNamespace
import numpy as np
import pytest
from woof.core import rasm


@pytest.mark.parametrize('moist', [0, 1])
@pytest.mark.parametrize('nest_hold', [False, True])
def test_rasm_hold_is_dry_theta_less_300_and_survives_the_solve(monkeypatch, nest_hold, moist):
    """rasm_pmsl adds 300 K to this word: it held thp, theta less the run's own base (290 K at the ground of a met_em
    start) and moist under use_theta_m = 1."""
    monkeypatch.setattr(rasm, 'WRF_EXACT', False)
    theta,qv=np.float32(297.5),np.full((3,2,2),.01,np.float32)
    factor=np.float32(1)+np.float32(461.6/287.)*qv if moist else np.float32(1)
    thb=np.array([290.,295.,301.],np.float32)
    current=np.ascontiguousarray(theta*factor-thb[:,None,None]).astype(np.float32)*np.ones((3,2,2),np.float32)
    saved=current.copy();slot=np.zeros((2,2),np.float32)
    state=SimpleNamespace(thp=current,thp0=saved,thb=thb,qv=qv,use_theta_m=moist,existing_scratch=lambda _:slot)
    if nest_hold:state._wrf_th_phy_m_t0=np.full_like(current,3)
    cfg=SimpleNamespace(mean_diag=1,diurnal_diag=0,dt=12.)
    rasm.prepare(state,cfg)
    current.fill(11)
    if nest_hold:
        assert np.shares_memory(state._rasm_theta_bound,state._wrf_th_phy_m_t0)
        np.testing.assert_array_equal(state._rasm_theta_bound,3)
    else:np.testing.assert_allclose(state._rasm_theta_bound,-2.5,atol=1e-4)
    # A completed solve must checkpoint its owner without serializing the view.
    from woof.io.restart import state_manifest
    carried=SimpleNamespace(thp=current,thp0=saved,
                            _rasm_theta_bound=state._rasm_theta_bound,
                            _rasm_bound_calls=(saved,current))
    manifest=state_manifest(carried)
    assert set(manifest)=={'state/thp'}
    assert manifest['state/thp'] is current


def test_fractional_diurnal_keeps_native_finish_check(monkeypatch):
    monkeypatch.setattr(rasm,'WRF_EXACT',False)
    assert not rasm._bound_clock(SimpleNamespace(diurnal_diag=1,dt=12.5))
    assert not rasm._bound_clock(SimpleNamespace(diurnal_diag=1,dt=13.))
    assert rasm._bound_clock(SimpleNamespace(diurnal_diag=1,dt=12.))
