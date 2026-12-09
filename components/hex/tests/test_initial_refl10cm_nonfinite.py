"""Hour-0 refl10cm: a non-finite between-steps reflectivity gives the allocated default, never a refused frame.

The global-120km-morrison row from GFS starts ns and ng at zero under carried snow and graupel mass; the engine's
between-steps operator returns non-finite values there, and the snapshot gate refused the first history write.
"""
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from woof.hex import cuda_arwen_physics_v841 as m


def _backend(monkeypatch, refl):
    monkeypatch.setitem(sys.modules, "cupy", np)
    refl_mod = ModuleType("woof.core.refl")
    refl_mod.refl_melting_for = lambda state: False
    obsop = ModuleType("woof.da.obsop")
    obsop.simulated_reflectivity = lambda view, cfg: refl
    monkeypatch.setitem(sys.modules, "woof.core.refl", refl_mod)
    monkeypatch.setitem(sys.modules, "woof.da.obsop", obsop)
    nz, ncol = refl.shape
    prepared = SimpleNamespace(th_p=np.ones((nz, ncol)), pres_p=np.ones((nz, ncol)), rho_dry=np.ones((nz, ncol)))
    monkeypatch.setattr(m, "prepare_mpas_to_phys_cuda_v841", lambda *a, **k: prepared)
    monkeypatch.setattr(m, "InitialReflectivityViewV841", lambda **k: SimpleNamespace(**k))
    backend = object.__new__(m.PersistentTwoPhaseCudaPhysicsBackendV841)
    backend._prep_geometry = None
    backend._kernel_cache = None
    backend._seam = SimpleNamespace(_state=None, _cfg=SimpleNamespace(mp_physics=10))
    monkeypatch.setattr(type(backend), "computes_reflectivity", lambda self: True)
    atmosphere = SimpleNamespace(state=SimpleNamespace(scalars=[np.zeros((nz, ncol))] * 2))
    return backend, atmosphere


def test_non_finite_hour0_reflectivity_falls_back_to_the_allocated_default(monkeypatch):
    refl = np.full((3, 4), -35.0, dtype=np.float32)
    refl[1, 2] = np.nan
    refl[2, 0] = -np.inf
    backend, atmosphere = _backend(monkeypatch, refl)
    value, reason = backend.initial_refl10cm(atmosphere=atmosphere, scalar_names=("qv", "qs"))
    assert value is None
    assert "non-finite in 2 of 12 values" in reason


def test_finite_hour0_reflectivity_is_kept(monkeypatch):
    refl = np.linspace(-35.0, 40.0, 12, dtype=np.float32).reshape(3, 4)
    backend, atmosphere = _backend(monkeypatch, refl)
    value, reason = backend.initial_refl10cm(atmosphere=atmosphere, scalar_names=("qv", "qs"))
    assert value is not None and np.array_equal(value, refl)
    assert reason.startswith("hour 0: the scheme's own")
