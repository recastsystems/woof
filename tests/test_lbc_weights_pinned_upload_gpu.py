"""Davies weights are rebuilt on the card by one pinned asynchronous copy.

Under an adaptive clock dt moves almost every step, and
``woof.ingest.lateral_bc._resident_weights`` rebuilds both Davies rows on
each move, on every rank.  The rebuild was two ``cp.asarray`` uploads (a
pinned staging allocation, a copy and an event each) and two row-copy
kernels; it is now one copy from a pinned buffer the resident keeps
(``_upload_weights_pinned``).

THE BREAKAGES THESE PIN: rows that differ from the stock upload by one bit;
a pinned buffer rewritten while the copy out of it is still queued -- the host
runs ahead of the card, so a step would read the NEXT dt's weights; a pinned
buffer dropped on a boundary-width change while a copy out of it is queued;
and the
pinned copy taken where it must not be (a CUDA graph capture, which would
replay a buffer later dts rewrite, or the CPU shims of the boundary tests).
"""
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

_SPIN = r"""
extern "C" __global__ void spin(long long cycles) {
    long long start = clock64();
    while (clock64() - start < cycles) { }
}
"""


def _hold(stream, cycles=400_000_000):
    """Keep ``stream`` busy (about 0.15 to 0.4 s of one SM's clock) so the
    host runs ahead of it, as it does in a forecast."""
    import cupy as cp

    kernel = cp.RawKernel(_SPIN, "spin")
    kernel((1,), (1,), (np.int64(cycles),), stream=stream)


def _stock(fcx, gcx):
    import cupy as cp

    packed = cp.zeros((2, fcx.size), cp.float32)
    packed[0] = cp.asarray(fcx, dtype=cp.float32)
    packed[1] = cp.asarray(gcx, dtype=cp.float32)
    return packed


@pytest.mark.parametrize("wrf_real", [False, True])
def test_the_pinned_upload_writes_the_stock_rows(wrf_real):
    import cupy as cp
    from woof.ingest.lateral_bc import _upload_weights_pinned, _weights

    resident = SimpleNamespace()
    for dt in (12.0, 13.7, 27.46, 36.0, 64.64, 72.0):
        fcx, gcx = _weights(5, 1, 4, np.float32(dt) if wrf_real else dt, 0.0,
                            wrf_real=wrf_real)
        packed = cp.full((2, 5), np.nan, cp.float32)
        assert _upload_weights_pinned(resident, packed, fcx, gcx)
        reference = _stock(fcx, gcx)
        cp.cuda.Device().synchronize()
        assert packed.get().tobytes() == reference.get().tobytes(), dt


def test_a_queued_copy_is_never_handed_a_later_dt():
    """Three dts in a row while the card is still busy: each copy lands its
    own rows.  One pinned buffer rewritten without waiting would land the
    third dt's rows in all three."""
    import cupy as cp
    from woof.ingest.lateral_bc import _upload_weights_pinned, _weights

    resident = SimpleNamespace()
    stream = cp.cuda.Stream(non_blocking=True)
    targets = [cp.zeros((2, 5), cp.float32) for _ in range(3)]
    rows = [_weights(5, 1, 4, dt, 0.0) for dt in (20.0, 21.0, 22.05)]
    cp.cuda.Device().synchronize()
    with stream:
        _hold(stream)
        for target, (fcx, gcx) in zip(targets, rows):
            assert _upload_weights_pinned(resident, target, fcx, gcx)
    stream.synchronize()
    for target, (fcx, gcx) in zip(targets, rows):
        assert target.get().tobytes() == np.stack([fcx, gcx]).tobytes()


def _flip_plan():
    from woof.ingest.lateral_bc import _weights

    plan = [(5, 20.0), (7, 21.0), (5, 22.05), (7, 23.0), (5, 24.4)]
    return plan, [_weights(w, 1, w - 1, dt, 0.0) for w, dt in plan]


def test_a_width_change_does_not_hand_a_queued_copy_other_rows():
    """One resident serves every boundary width; five uploads alternate widths
    5 and 7 while the card is busy.  Each copy lands its own rows.  Staging
    dropped on a width change, with copies out of it still queued, lets the
    pinned pool hand that memory to the next allocation: copies 0, 1 and 2
    then landed rows that were not their own (3 runs out of 3, one 24 GB
    card of compute capability 8.9)."""
    import cupy as cp
    from woof.ingest.lateral_bc import _upload_weights_pinned

    resident = SimpleNamespace()
    stream = cp.cuda.Stream(non_blocking=True)
    plan, rows = _flip_plan()
    targets = [cp.zeros((2, w), cp.float32) for w, _ in plan]
    cp.cuda.Device().synchronize()
    with stream:
        _hold(stream)
        for target, (fcx, gcx) in zip(targets, rows):
            assert _upload_weights_pinned(resident, target, fcx, gcx)
    stream.synchronize()
    bad = [k for k, (target, (fcx, gcx)) in enumerate(zip(targets, rows))
           if target.get().tobytes() != np.stack([fcx, gcx]).astype(np.float32).tobytes()]
    assert bad == [], f"copies {bad} landed rows that were not their own"
    assert sorted(resident._weight_staging) == [5, 7]


def test_control_the_stock_uploads_pass_the_width_flip_plan():
    """The same plan through the stock ``cp.asarray`` uploads: the control that
    shows the plan itself is sound."""
    import cupy as cp

    stream = cp.cuda.Stream(non_blocking=True)
    plan, rows = _flip_plan()
    targets = [cp.zeros((2, w), cp.float32) for w, _ in plan]
    cp.cuda.Device().synchronize()
    with stream:
        _hold(stream)
        for target, (fcx, gcx) in zip(targets, rows):
            target[0] = cp.asarray(fcx, dtype=cp.float32)
            target[1] = cp.asarray(gcx, dtype=cp.float32)
    stream.synchronize()
    for target, (fcx, gcx) in zip(targets, rows):
        assert target.get().tobytes() == np.stack([fcx, gcx]).astype(np.float32).tobytes()


def test_an_adaptive_run_reads_each_steps_own_weights():
    """``_resident_weights`` under a dt that moves every step, the host ahead of
    the card: a copy queued behind each rebuild (as a boundary kernel reads
    the weights) sees that step's rows, through the bounded single slot."""
    import cupy as cp
    from woof.ingest import lateral_bc

    scratch = {}

    def take(shape, slot):
        if slot not in scratch:
            scratch[slot] = cp.zeros(shape, cp.float32)
        return scratch[slot]

    resident = SimpleNamespace(weights={}, scratch_slots=set(), device_nbytes=0,
                               next_weight_slot=0)
    state = SimpleNamespace(_lateral_boundary_device=resident, scratch=take)
    stream = cp.cuda.Stream(non_blocking=True)
    dts = [36.0 + 0.37 * k for k in range(12)]
    seen = cp.zeros((len(dts), 2, 5), cp.float32)
    cp.cuda.Device().synchronize()
    with stream:
        _hold(stream)
        for k, dt in enumerate(dts):
            fcx, gcx = lateral_bc._resident_weights(state, 5, 1, 4, np.float32(dt), 0.0,
                                                    wrf_real=True)
            seen[k, 0] = fcx
            seen[k, 1] = gcx
    stream.synchronize()
    assert resident.scratch_slots == {"lbc_weights_0"}
    for k, dt in enumerate(dts):
        fcx, gcx = lateral_bc._weights(5, 1, 4, np.float32(dt), 0.0, wrf_real=True)
        assert seen[k].get().tobytes() == np.stack([fcx, gcx]).tobytes(), dt


def test_shims_and_graph_captures_keep_the_stock_uploads():
    import cupy as cp
    from woof.ingest.lateral_bc import _upload_weights_pinned, _weights

    fcx, gcx = _weights(5, 1, 4, 30.0, 0.0)
    resident = SimpleNamespace()
    assert not _upload_weights_pinned(resident, np.zeros((2, 5), np.float32), fcx, gcx)
    assert not _upload_weights_pinned(resident, cp.zeros((2, 5), cp.float64), fcx, gcx)
    stream = cp.cuda.Stream(non_blocking=True)
    target = cp.zeros((2, 5), cp.float32)
    cp.cuda.Device().synchronize()
    with stream:
        stream.begin_capture()
        try:
            taken = _upload_weights_pinned(resident, target, fcx, gcx)
        finally:
            stream.end_capture()
    assert not taken
    assert not hasattr(resident, "_weight_staging")
