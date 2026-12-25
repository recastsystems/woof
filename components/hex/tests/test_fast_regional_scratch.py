"""Fast mode (GPUWM_FWD_SPEED=1) on the limited-area route: CPU checks.

1. The scalar boundary stage's scratch buffers are kept one per (stream, shape, dtype), at most four. Before, a new
   buffer was allocated at every shape change and every superseded one was kept for the rest of the run (20 calls
   alternating two shapes held 20 buffers).
2. The per-thread default stream has one handle (2) but is a different stream in every host thread, so two threads
   on it get different scratch buffers. Before, both threads shared one buffer.
3. The acoustic column-solve choice: the unfused pair is the default for a limited-area run on one card, the fused
   kernel everywhere else, and the variable decides when set; the 59-level split solve takes over the unfused
   column solve at 59 levels only.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest


# ---- 1 and 2. bounded, stream- and thread-keyed boundary scratch ------------------------------------------------

class _Stream:
    def __init__(self, ptr):
        self.ptr = ptr

    def is_capturing(self):
        return False


class _FakeCp:
    def __init__(self, ptr=7):
        self.allocations = 0
        self._local = threading.local()
        self._default = ptr
        self.cuda = SimpleNamespace(get_current_stream=lambda: _Stream(getattr(self._local, "ptr", self._default)))

    def use(self, ptr):
        self._local.ptr = ptr

    def empty(self, shape, dtype=np.float32):
        self.allocations += 1
        return np.empty(shape, dtype=dtype)

    def empty_like(self, template):
        self.allocations += 1
        return np.empty_like(template)


def test_boundary_scratch_alternating_shapes_reuses_two_buffers():
    from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
    cp = _FakeCp()
    owner = SimpleNamespace()
    a = np.zeros((3, 59, 100), np.float32)
    b = np.zeros((3, 59, 120), np.float32)
    seen_ids = set()
    for i in range(20):
        buf = reg_fast._reuse_buffer(owner, "_fast_ring_updates", cp, a if i % 2 == 0 else b)
        seen_ids.add(id(buf))
    assert cp.allocations == 2
    assert len(seen_ids) == 2
    assert not getattr(owner, "_fast_retained_scratch", None)


def test_boundary_scratch_is_bounded():
    from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
    cp = _FakeCp()
    owner = SimpleNamespace()
    for n in range(1, 30):
        reg_fast._reuse_shaped_buffer(owner, "_fast_ring_local", cp, (2, 4, n), np.float32)
    assert len(owner._fast_ring_local) <= reg_fast._SCRATCH_SLOTS
    assert not getattr(owner, "_fast_retained_scratch", None)
    assert not getattr(owner, "_fast_capture_kept_scratch", None)


def test_boundary_scratch_per_thread_default_stream_is_per_thread():
    from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
    cp = _FakeCp(ptr=2)
    owner = SimpleNamespace()
    template = np.zeros((1, 2, 3), np.float32)
    got = {}
    # both threads live at once: a thread that has ended gives its id to the next one, which then takes its buffer (seen on 4 processors)
    both = threading.Barrier(2, timeout=60)

    def worker(name):
        both.wait()
        got[name] = reg_fast._reuse_buffer(owner, "_fast_scalar_updates", cp, template)
        both.wait()

    threads = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got["a"] is not got["b"]
    # An ordinary stream handle is one stream in every thread: one buffer.
    cp2 = _FakeCp(ptr=9)
    owner2 = SimpleNamespace()
    got.clear()
    threads = [threading.Thread(target=lambda n=n: got.__setitem__(
        n, reg_fast._reuse_buffer(owner2, "_fast_scalar_updates", cp2, template))) for n in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got["a"] is got["b"]


# ---- 3. acoustic column-solve selection -------------------------------------------------------------------------

def test_acoustic_column_choice(monkeypatch):
    from woof.hex import cuda_acoustic_fast_v841 as ac
    monkeypatch.delenv("WOOF_HEX_FAST_AC_FUSED_COL", raising=False)
    monkeypatch.delenv("WOOF_HEX_ACOUSTIC_L59_SPLIT", raising=False)
    assert ac._fused_column_enabled() is True                       # global, any card count
    assert ac._fused_column_enabled(one_card_regional=False) is True  # regional on several cards
    assert ac._fused_column_enabled(one_card_regional=True) is False  # regional on one card
    monkeypatch.setenv("WOOF_HEX_FAST_AC_FUSED_COL", "1")
    assert ac._fused_column_enabled(one_card_regional=True) is True
    monkeypatch.setenv("WOOF_HEX_FAST_AC_FUSED_COL", "0")
    assert ac._fused_column_enabled() is False
    assert ac._l59_split_enabled(59, False) is True
    assert ac._l59_split_enabled(55, False) is False
    assert ac._l59_split_enabled(59, True) is False
    monkeypatch.setenv("WOOF_HEX_ACOUSTIC_L59_SPLIT", "0")
    assert ac._l59_split_enabled(59, False) is False
    assert ac.L59_SPLIT_MODULE_KEY == "hexcore.cuda_acoustic_fast_v841.l59_split.v2"


def test_l59_split_kernel_is_on_the_regional_scrub_skip_list(monkeypatch):
    from woof.hex import cuda_acoustic_fast_v841 as ac
    from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
    assert ac.L59_SPLIT_MODULE_KEY in reg_fast._FAST_SKIP_SCRUB_MODULES
    src = ac._FAST_ACOUSTIC_L59_SPLIT_SOURCE
    for name in ("acoustic_column_solve_l59_s1_noavg", "acoustic_column_solve_l59_s1_avg",
                 "acoustic_column_solve_l59_sn_noavg", "acoustic_column_solve_l59_sn_avg"):
        assert f"void {name}(" in src
    assert "constexpr int NLEV = 59;" in src and f"constexpr int K_SPLIT = {ac.L59_K_SPLIT};" in src
