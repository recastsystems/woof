"""The strict publishing boundary preserves every active word."""
from types import SimpleNamespace
import numpy as np
import pytest

from woof.core.gf import _mask_output_support
from woof import wrf_exact


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("boundary", ["specified", "nested", "open_x", "open_y", "periodic"])
@pytest.mark.parametrize("shape", [(2,12,13), (12,13), (2,5,6)])
def test_publication_words(monkeypatch, strict, boundary, shape):
    from woof import numerics
    monkeypatch.setattr(wrf_exact, "ENABLED", strict)
    monkeypatch.setattr(numerics, "peek", lambda: "strict" if strict else "fast")
    cfg=SimpleNamespace(**{k:k==boundary for k in ("specified","nested","open_x","open_y")})
    a=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)+np.float32(1)
    before=a.copy(); active=np.ones(shape[-2:],bool)
    if strict and boundary in ("specified","nested","open_x"):
        active[:,:4]=active[:,-4:]=False
    if strict and boundary in ("specified","nested","open_y"):
        active[:4,:]=active[-4:,:]=False
    assert _mask_output_support(a,cfg) is a
    np.testing.assert_array_equal(a[...,active].view(np.uint32),before[...,active].view(np.uint32))
    assert np.count_nonzero(a[...,~active].view(np.uint32))==0


@pytest.mark.parametrize("boundary", ["specified", "nested"])
def test_strict_numerics_publishes_as_wrf_does(monkeypatch, boundary):
    """GPUWM_NUMERICS=strict computes what wrf.exe computes: GFDRV writes nothing in the four outer cells
    (phys/module_cu_gf_wrfdrv.F:268, ibegc = max(its,ids+4)) and drops RQICUTEN without prognostic ice.
    Breakage this prevents: a strict run's Grell-Freitas published tendencies and rain there, and folded the
    cold condensate into cloud water, where a strict WRF process and wrf.exe do neither."""
    from woof import numerics
    from woof.core import gf
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    assert gf.wrf_publication()
    cfg = SimpleNamespace(**{k: k == boundary for k in ("specified", "nested", "open_x", "open_y")})
    a = np.ones((12, 13), np.float32)
    gf._mask_output_support(a, cfg)
    assert np.count_nonzero(a) == (12 - 8) * (13 - 8)
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    assert not gf.wrf_publication()
