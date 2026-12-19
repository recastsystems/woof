"""The tape arena is sized beside the step scratch and the reverse's kernel stack (WOOF-RDA 1.2.8).

THE BREAKAGE: at a card budget of 64 GiB or more the adjoint engine took a tape arena of min(52, 0.65 x budget) GiB and an
unpack scratch of up to 4 GiB whatever was on the card already. On the 15 km globe (8 x 96 GB RTX PRO 6000 cards,
334,665 cells a rank) at --max-vram-gib 92 every rank, and at 84 three of them, ran out of card memory launching TEMPO's
rain-sedimentation reverse in the first adjoint, about 4 GiB short (17 Dec 2026). The figures below are that card's.
"""
from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")

from woof_rda.engines.fourdvar import hbm_adjoint_engine as H  # noqa: E402

GiB = 1 << 30
MiB = 1 << 20
# RTX PRO 6000 Blackwell Server Edition: 97,887 MiB, 188 SMs x 1,536 threads
CARD = 97_887 * MiB
THREADS = 188 * 1536
# the largest frame the TEMPO reverse launches (rain sedimentation, compiled for sm_120 by the engine's rule; the
# kernel that ran out of memory on the box) and the forward's (stage b)
FRAME_REV, FRAME_FWD = 19_952, 11_592
CELLS = 334_665                                     # rank 0's local cells at 15 km
SCRATCH = int(H.HbmFirstCompiledAdjointEngine.STEP_SCRATCH_GIB_PER_100K_CELLS * CELLS / 1e5 * GiB)
# in use on each card just before the first adjoint at --max-vram-gib 92 (smi: 24,245 MiB), the forward's stack in it
IN_USE_FWD = 24_245 * MiB
STACK_MORE = H.local_memory_bytes(FRAME_REV - FRAME_FWD, 188, 1536)


def _old_arena(budget_gib: float) -> int:
    return int(min(52.0, 0.65 * budget_gib) * GiB) + int(min(4.0, 0.12 * budget_gib) * GiB)


def test_the_old_arena_left_the_reverse_short_at_92_and_84():
    for budget in (92.0, 84.0):
        need = IN_USE_FWD + _old_arena(budget) + STACK_MORE + SCRATCH
        assert need > CARD, budget   # what ran out of memory on the box


@pytest.mark.parametrize("budget_gib", [92.0, 84.0, 94.6, 64.0])
def test_the_arena_fits_beside_scratch_and_stack(budget_gib):
    budget = int(budget_gib * GiB)
    unpack = int(min(4.0, 0.12 * budget_gib) * GiB)
    asked = int(min(52.0, 0.65 * budget_gib) * GiB)
    # the stack is reserved before the arena is sized: it is in use, outside the pool
    in_use = IN_USE_FWD + STACK_MORE
    n = H.plan_tape_arena(asked=asked, budget=budget, card_total=CARD, card_free=CARD - in_use, pool_cached=0,
                          step_scratch=SCRATCH, unpack=unpack)
    assert n >= H.ARENA_MIN_BYTES, n
    assert in_use + n + unpack + SCRATCH + H.ARENA_MARGIN_BYTES <= min(budget, CARD)
    assert n <= asked


def test_an_arena_the_card_cannot_hold_is_not_made():
    n = H.plan_tape_arena(asked=52 * GiB, budget=92 * GiB, card_total=CARD, card_free=20 * GiB, pool_cached=0,
                          step_scratch=SCRATCH, unpack=4 * GiB)
    assert n == 0


def test_the_stack_not_yet_reserved_is_kept_free():
    free = CARD - IN_USE_FWD
    a = H.plan_tape_arena(asked=CARD, budget=CARD, card_total=CARD, card_free=free, pool_cached=0,
                          step_scratch=SCRATCH, unpack=4 * GiB)
    b = H.plan_tape_arena(asked=CARD, budget=CARD, card_total=CARD, card_free=free, pool_cached=0,
                          step_scratch=SCRATCH, unpack=4 * GiB, stack_still_needed=STACK_MORE)
    assert a - b == STACK_MORE


def test_a_budget_above_the_card_is_the_card():
    card = 32_607 * MiB                                 # RTX 5090
    n = H.plan_tape_arena(asked=int(41.6 * GiB), budget=64 * GiB, card_total=card, card_free=card - 12 * GiB,
                          pool_cached=0, step_scratch=2 * GiB, unpack=4 * GiB)
    assert 0 < n and 12 * GiB + n + 4 * GiB + 2 * GiB + H.ARENA_MARGIN_BYTES <= card


def test_the_pool_cache_counts_as_free():
    kw = dict(asked=52 * GiB, budget=92 * GiB, card_total=CARD, step_scratch=SCRATCH, unpack=4 * GiB)
    a = H.plan_tape_arena(card_free=CARD - 40 * GiB, pool_cached=0, **kw)
    b = H.plan_tape_arena(card_free=CARD - 40 * GiB, pool_cached=10 * GiB, **kw)
    assert b - a == 10 * GiB


def test_other_ranks_on_the_card_keep_their_room():
    other = SCRATCH + 4 * GiB + H.local_memory_bytes(FRAME_REV, 188, 1536) + H.ARENA_MARGIN_BYTES
    kw = dict(asked=52 * GiB, budget=CARD, card_total=CARD, card_free=CARD - 30 * GiB, pool_cached=0,
              step_scratch=SCRATCH, unpack=4 * GiB, other_rank_need=other)
    one = H.plan_tape_arena(card_ranks=1, **kw)
    two = H.plan_tape_arena(card_ranks=2, **kw)
    assert two < one
    assert two == 0 or 30 * GiB + two + SCRATCH + 4 * GiB + H.ARENA_MARGIN_BYTES + other <= CARD


def test_the_stack_reservation_matches_the_card():
    # RTX 5070 Ti (70 SMs x 1,536), 17 Dec 2026: memory taken past the default 1,024-byte stack
    for frame, measured in ((32_768, 3_412_066_304), (19_952, 2_036_334_592), (8_192, 769_654_784)):
        est = H.local_memory_bytes(frame - 1024, 70, 1536)
        assert abs(est - measured) / measured < 2e-3, (frame, est, measured)


# ---- on the card ------------------------------------------------------------------------------------------------

def _card():
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _twin():
    pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")
    from types import SimpleNamespace
    from woof_rda.engines.fourdvar import fast_tempo_ad as F
    return F.ZeroTapeTempoTwin(SimpleNamespace(blob=cp.zeros(1, cp.float32)), 59)


class _Holder:
    """Stands for a model: the twin two levels down, as phase2.phase2.tw."""


_Holder.__module__ = "woof_rda.engines.fourdvar.inner_loop_model"


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_the_largest_frame_is_found_through_the_wrappers():
    tw = _twin()
    outer, inner = _Holder(), _Holder()
    inner.tw = tw
    outer.phase2 = inner
    got = H.largest_local_frame(outer)
    frames = {n: int(getattr(tw, n).local_size_bytes) for n in vars(tw) if n.startswith("_k_")}
    reverse = [f for n, f in frames.items() if not n.endswith("_tl")]
    assert got == max(reverse) == frames["_k_rsl_ad"] and got > 16_384
    assert max(frames.values()) > got          # the tangent-linear stage b, never launched by the reverse


def _engine(budget_bytes, cells, frame):
    eng = object.__new__(H.HbmFirstCompiledAdjointEngine)
    eng.max_vram_bytes = int(budget_bytes)
    g = budget_bytes / GiB
    eng._arena_bytes = int(min(52.0, 0.65 * g) * GiB) if g >= 64.0 else 0
    eng._unpack_bytes = int(min(4.0, 0.12 * g) * GiB) if eng._arena_bytes else 0
    eng._arena_buf = eng._unpack_buf = None
    eng._arena_off = eng._unpack_off = eng._arena_peak_off = 0
    eng._arena_alloc_failed = False
    eng.strict_hbm = False
    eng.step_scratch_override_bytes = None
    eng._scratch_cells = int(cells)
    eng.local_frame_bytes = int(frame)
    eng.card_ranks = 1
    eng.reverse_steps_done = 1          # (1.2.9) the arena is made after the first reverse step; these stand after it
    return eng


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_on_the_card_the_reverse_runs_beside_the_arena():
    """A budget of 64 GiB on a smaller card, as --max-vram-gib 64 asks: the arena is made, and then the reverse's own
    needs (its kernel stack, the step scratch, the unpack scratch) are taken and its kernel launched, as the first
    adjoint does. Before 1.2.8 the arena took the card and the launch ran out of memory."""
    tw = _twin()
    frame = H.largest_local_frame(tw)
    rt = cp.cuda.runtime
    lim = rt.cudaLimitStackSize
    rt.deviceSetLimit(lim, 1024)
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    resident = cp.empty((2 * GiB,), dtype=cp.uint8)        # the model, held through the run
    eng = _engine(64 * GiB, 40_000, frame)
    scratch = eng._step_scratch_bytes()
    try:
        assert eng._ensure_tape_arena(), eng.arena_plan
        assert eng._arena_bytes >= H.ARENA_MIN_BYTES
        unpack = cp.empty((eng._unpack_bytes,), dtype=cp.uint8)
        work = cp.empty((scratch,), dtype=cp.uint8)
        d32, du32, di = cp.zeros(1, cp.float32), cp.zeros(1, cp.uint32), cp.zeros(1, cp.int32)
        z = cp.int32(0)
        tw._k_rsl_ad((1,), (128,), (tw.blob_f32, d32, cp.int32(59), z, di, z, z, d32, d32, du32,
                                    d32, d32, d32, d32, d32, du32, d32, d32,
                                    cp.int32(1), cp.int32(1), cp.int32(1), cp.int32(1), di, di))
        cp.cuda.Device().synchronize()
        assert int(rt.deviceGetLimit(lim)) >= frame
        free, total = rt.memGetInfo()
        assert free >= H.ARENA_MARGIN_BYTES // 2, (free, eng.arena_plan)
        del unpack, work
    finally:
        eng._arena_buf = None
        del resident
        pool.free_all_blocks()
        rt.deviceSetLimit(lim, 1024)


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_room_is_made_for_the_stack_from_the_pool_cache():
    """The pool's cached blocks fill the card; the stack the reverse's largest kernel needs is given room before its
    launch, on the first adjoint too (no release has measured it yet)."""
    rt = cp.cuda.runtime
    lim = rt.cudaLimitStackSize
    pool = cp.get_default_memory_pool()
    rt.deviceSetLimit(lim, 1024)
    pool.free_all_blocks()
    frame = 32_768
    eng = _engine(16 * GiB, 1000, frame)
    sms, tpsm = eng._card_threads()
    need = H.local_memory_bytes(frame - 1024, sms, tpsm)
    free, _ = rt.memGetInfo()
    blk = cp.empty((int(free) - need // 2,), dtype=cp.uint8)   # leaves half the stack's room
    del blk                                                   # now cached in the pool, not free on the card
    try:
        assert rt.memGetInfo()[0] < need
        eng.make_room_for_local_memory()
        assert rt.memGetInfo()[0] >= need
        rt.deviceSetLimit(lim, frame)                         # what the kernel's launch asks of the driver
        assert int(rt.deviceGetLimit(lim)) >= frame
    finally:
        pool.free_all_blocks()
        rt.deviceSetLimit(lim, 1024)


def test_a_budget_above_the_card_holds_to_the_card():
    assert H.budget_on_card(64 * GiB, 16 * GiB) == 16 * GiB
    assert H.budget_on_card(60 * GiB, CARD) == 60 * GiB
    assert H.budget_on_card(0, CARD) == 0          # none given: unbounded, as before


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_ranks_sharing_a_card_keep_each_scratch_free():
    eng = _engine(16 * GiB, 100_000, 0)
    eng._outside_tick = 0
    one = eng._snapshot_fits
    pool = cp.get_default_memory_pool()
    eng.hbm_snap_cap_bytes = 1 << 62
    free, total = cp.cuda.runtime.memGetInfo()
    eng.max_vram_bytes = int(total)
    used_out = int(total) - int(free)
    scratch = eng._step_scratch_bytes()
    nb = int(total) - used_out - scratch - (64 << 20)            # fits beside one scratch, not two
    eng._outside_tick = 0
    assert one(nb)
    eng.card_ranks = 2
    eng._outside_tick = 0
    assert not eng._snapshot_fits(nb)
