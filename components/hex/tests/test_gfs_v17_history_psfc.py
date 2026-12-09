"""A gfs_v17 step gives the seam's psfc the surface pressure its phase one read (0.7.7).

THE BREAKAGE THIS PREVENTS (published 0.7.0 to 0.7.5): the GFS v17 group never wrote the seam's ``psfc``, so every
gfs_v17 history frame after the start frame carried ``psfc`` = 100,000 Pa in every cell while ``surface_pressure``
held the model's field (120 km, GFS 6 Dec 2026 18Z, hour 1: psfc minimum = maximum = 100000.0, surface_pressure
51,616 to 104,215 Pa). On every other suite the engine's surface driver writes ``psfc`` itself and this hook leaves
it alone.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np

from woof.hex import cuda_arwen_physics_v841 as arwen

BACKEND = arwen.PersistentTwoPhaseCudaPhysicsBackendV841


def _backend(*, gfs_group: bool, psfc_shape=(1, 4)):
    fields = {"psfc": np.full(psfc_shape, 100000.0, dtype=np.float32)}
    seam = SimpleNamespace(gfs_physics_group=gfs_group, _driver=SimpleNamespace(fields=fields))
    return SimpleNamespace(_seam=seam), fields


def _interface_pressure():
    # (levels + 1, columns): the bottom interface is the surface
    return np.array([[101325.0, 85000.5, 69000.25, 52000.0],
                     [100000.0, 84000.0, 68000.0, 51000.0]], dtype=np.float32)


def test_a_gfs_v17_step_writes_the_surface_pressure_its_phase_one_read():
    backend, fields = _backend(gfs_group=True)
    pi = _interface_pressure()
    BACKEND._publish_gfs_v17_surface_pressure(backend, pi)
    assert fields["psfc"].shape == (1, 4) and fields["psfc"].dtype == np.float32
    assert fields["psfc"].reshape(-1).view(np.uint32).tolist() == pi[0].view(np.uint32).tolist()
    assert not np.any(fields["psfc"] == np.float32(100000.0))


def test_every_other_suite_keeps_the_value_its_own_surface_driver_wrote():
    backend, fields = _backend(gfs_group=False)
    BACKEND._publish_gfs_v17_surface_pressure(backend, _interface_pressure())
    assert np.all(fields["psfc"] == np.float32(100000.0))


def test_the_hook_runs_after_phase_one_on_every_step():
    # begin_step is the one place phase one runs; the hook follows the seam's run_phase1 there
    source = inspect.getsource(BACKEND.begin_step)
    call = source.index("self._seam.run_phase1(")
    hook = source.index("self._publish_gfs_v17_surface_pressure(prepared.pres2_hyd_p)")
    assert hook > call
