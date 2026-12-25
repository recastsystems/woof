"""The window's main memory is asked for before the start: 48 GiB on a 480 km area at 3 km, 108 GiB at 2.25 km."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof_rda import hostmem
from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import InsufficientHostMemoryError

FLAGS = {"window_minutes": 15, "enable_pbl": True, "enable_lsm": True, "enable_rad": True}
G = 1 << 30


def test_the_need_is_that_of_the_arrays_the_model_makes(monkeypatch):
    pytest.importorskip("cupy")
    from woof_rda.engines.fourdvar import fast_compiled_hrrrv5_model as F, inner_physics_model as M

    made = []
    pinned = NS(empty_pinned=lambda shape, dtype=None: made.append(4 * int(np.prod(shape))))
    monkeypatch.setattr(F, "cupyx", pinned)
    monkeypatch.setattr(M, "cupyx", pinned)
    c, e, nz, n = 1000, 3100, 59, 45
    of = lambda *s: NS(shape=s)
    state = NS(rho=of(nz, c + 1), rho_theta=of(nz, c + 1), rho_u=of(nz, e + 1), rho_w=of(nz + 1, c + 1), scalars=of(8, nz, c + 1))
    cls = M.InnerPhysicsCompiledHrrrv5Model
    m = NS(use_pinned_snaps=True, _pinned_n_steps=0, _pinned_phys_n=0, enable_rad=True, rad_step_interval=1, _k_pbl=28, nz=nz, n_cells_pad=c + 1,
           n_edges_pad=e + 1, dycore=NS(atmosphere=NS(state=state)))
    m._alloc_phys_pbl_pinned, m._alloc_phys_rad_pinned = lambda: cls._alloc_phys_pbl_pinned(m), lambda: cls._alloc_phys_rad_pinned(m)
    F.FastCompiledHrrrv5Model._ensure_pinned_ring(m, n)
    cls._ensure_phys_pinned_ring(m, n)
    assert sum(made) == R.window_host_bytes(c, nz, n, FLAGS, e)


def test_a_machine_too_small_is_told_before_the_start(monkeypatch):
    assert R.window_host_bytes(120427, 59, 45, FLAGS) / G == pytest.approx(48.2, abs=0.5)
    monkeypatch.setattr(hostmem, "host_bytes_left", lambda: 100 * G)
    assert R.check_window_host_memory(120427, 59, 20.0, FLAGS) < 50 * G
    with pytest.raises(InsufficientHostMemoryError, match="keeps 10[78] GiB in main memory, and this machine has 100 GiB"):
        R.check_window_host_memory(202121, 59, 15.0, FLAGS)
    monkeypatch.setattr(hostmem, "host_bytes_left", lambda: None)
    R.check_window_host_memory(202121, 59, 15.0, FLAGS)
