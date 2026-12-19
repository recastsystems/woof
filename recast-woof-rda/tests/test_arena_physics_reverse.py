"""The tape arena keeps room for the physics reverse it measured (WOOF-RDA 1.2.9).

THE BREAKAGE: the arena's plan (1.2.8) kept free the dynamics step's scratch, 4.2 GiB per 100,000 cells. TEMPO's reverse
takes 6.4 GiB per 100,000 cells at 55 levels (120 km globe at dt 90 s, measured 18 Dec 2026), and the live state grows by
1.1 GiB per 100,000 cells after the first reverse step (the dynamics reverse's tables). On the 15 km globe (334,665
cells a rank, one rank on each 96 GB card) at a budget of 94 GiB a 52 GiB arena left 21.5 GiB: the first steps' TEMPO
reverse fitted and a later one ran out of card memory (1.2.8 release box, 17-18 Dec 2026). The arena is now made after
the first reverse step, sized beside that step's measured physics reverse and the live state it leaves. The global
driver asks for it; the regional 4dvar engine keeps 1.2.8's arena.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from woof_rda.engines.fourdvar import hbm_adjoint_engine as H  # noqa: E402
from woof_rda.engines.fourdvar import pool_peak as PP  # noqa: E402

GiB = 1 << 30
MiB = 1 << 20
CARD = 97_887 * MiB                                 # the 96 GB card's total
CELLS = 334_665                                     # rank 0's local cells at 15 km
PER_100K = CELLS / 1e5
SCRATCH = int(H.HbmFirstCompiledAdjointEngine.STEP_SCRATCH_GIB_PER_100K_CELLS * PER_100K * GiB)
TEMPO = int(6.36 * PER_100K * GiB)                  # the TEMPO reverse's measured need at 55 levels (dt 90 s)
GROWTH = int(1.1 * PER_100K * GiB)                  # live state added by the first reverse step
IN_USE = 24_245 * MiB                               # on each card before the first adjoint at a budget of 92 GiB
UNPACK = 4 * GiB


def _room_for_work(budget, in_use, arena):
    """What is left for a stage's own work beside the arena, the unpack scratch and the margin."""
    return min(budget, CARD) - in_use - arena - UNPACK - H.ARENA_MARGIN_BYTES


def test_the_1_2_8_plan_left_the_tempo_reverse_short_at_15km():
    for budget_gib in (92.0, 94.0):
        budget = int(budget_gib * GiB)
        asked = int(min(52.0, 0.65 * budget_gib) * GiB)
        old = H.plan_tape_arena(asked=asked, budget=budget, card_total=CARD, card_free=CARD - IN_USE, pool_cached=0,
                                step_scratch=SCRATCH, unpack=UNPACK)
        assert old >= 40 * GiB, old / GiB
        # after the first reverse step the state has grown; the room left is short of the TEMPO reverse
        assert _room_for_work(budget, IN_USE + GROWTH, old) < TEMPO, budget_gib


@pytest.mark.parametrize("budget_gib", [92.0, 84.0, 64.0])
def test_the_arena_made_after_a_reverse_step_leaves_the_tempo_reverse_its_room(budget_gib):
    budget = int(budget_gib * GiB)
    asked = int(min(52.0, 0.65 * budget_gib) * GiB)
    in_use = IN_USE + GROWTH                        # the arena is sized after the first reverse step
    n = H.plan_tape_arena(asked=asked, budget=budget, card_total=CARD, card_free=CARD - in_use, pool_cached=0,
                          step_scratch=SCRATCH, unpack=UNPACK, physics_reverse=TEMPO)
    assert n >= H.ARENA_MIN_BYTES, n
    assert _room_for_work(budget, in_use, n) >= H.PHYSICS_REVERSE_HEADROOM * TEMPO - 1
    if budget_gib == 92.0:
        assert 30 * GiB < n < 40 * GiB, n / GiB    # the tape still mostly on the card


def test_a_physics_reverse_within_the_step_scratch_leaves_the_plan_as_it_was():
    kw = dict(asked=52 * GiB, budget=92 * GiB, card_total=CARD, card_free=CARD - IN_USE, pool_cached=0,
              step_scratch=SCRATCH, unpack=UNPACK)
    base = H.plan_tape_arena(**kw)
    assert H.plan_tape_arena(**kw, physics_reverse=0) == base
    assert H.plan_tape_arena(**kw, physics_reverse=int(SCRATCH / H.PHYSICS_REVERSE_HEADROOM)) == base


def _stub(waits=True, steps=0, arena=52 * GiB):
    eng = object.__new__(H.HbmFirstCompiledAdjointEngine)
    eng._arena_bytes = int(arena)
    eng._arena_buf = None
    eng._arena_alloc_failed = False
    eng.arena_waits_for_reverse_step = waits
    eng.reverse_steps_done = steps
    eng.physics_reverse_bytes = 0
    return eng


def test_the_arena_waits_for_the_first_reverse_step():
    eng = _stub()
    assert eng._ensure_tape_arena() is False
    assert eng._arena_buf is None and not eng._arena_alloc_failed and eng._arena_bytes == 52 * GiB


def test_the_first_reverse_step_makes_the_waiting_arena_once():
    eng = _stub()
    made = []
    eng._ensure_tape_arena = lambda: made.append(eng.reverse_steps_done) or True
    eng._arena_made_in_stage = 7          # made outside any stage: not taken from the next stage's measure
    eng.note_reverse_step()
    eng.note_reverse_step()
    assert made == [1] and eng.reverse_steps_done == 2
    assert "_arena_made_in_stage" not in eng.__dict__


def test_an_engine_that_does_not_wait_is_as_in_1_2_8():
    eng = _stub(waits=False)
    made = []
    eng._ensure_tape_arena = lambda: made.append(1) or True
    eng.note_reverse_step()
    assert made == []
    assert H.HbmFirstCompiledAdjointEngine.arena_waits_for_reverse_step is False


def test_only_the_global_driver_waits_and_measures(monkeypatch):
    from woof_rda.engines.fourdvar import tuned_compiled_model as T

    assert T.TunedCompiledHrrrv5Model.arena_waits_for_reverse_step is False
    driver = (Path(H.__file__).resolve().parents[1] / "global_4dvar/native_15km_8gpu_4dvar.py").read_text()
    assert "model.arena_waits_for_reverse_step = True" in driver
    measured = []

    class _Peak:
        delta = 3 * GiB

        def __enter__(self):
            measured.append(1)
            return self

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr(T, "PoolPeak", _Peak)
    for waits in (False, True):
        m = object.__new__(T.TunedCompiledHrrrv5Model)
        m._phase2_ad_step_run = lambda *a: "xbar"
        m._ad_engine = None
        if waits:
            m.arena_waits_for_reverse_step = True
        assert m._phase2_ad_step({}, {}, None) == "xbar"
        assert bool(measured) is waits
        assert int(getattr(m, "_physics_reverse_bytes", 0)) == (3 * GiB if waits else 0)


def test_an_arena_made_inside_a_stage_is_not_its_need():
    eng = _stub(waits=False)
    eng._arena_made_in_stage = 30 * GiB
    assert eng.note_physics_reverse(32 * GiB) == 2 * GiB
    assert eng.physics_reverse_bytes == 2 * GiB
    assert eng.note_physics_reverse(1 * GiB) == 1 * GiB
    assert eng.physics_reverse_bytes == 2 * GiB          # the most seen is kept


def test_the_model_keeps_the_most_and_hands_it_to_its_engine():
    class _Model:
        pass

    m = _Model()
    PP.note_physics_reverse(m, 3 * GiB)                  # before the engine is made
    assert m._physics_reverse_bytes == 3 * GiB
    m._ad_engine = _stub()
    PP.note_physics_reverse(m, 2 * GiB)
    assert m._physics_reverse_bytes == 3 * GiB and m._ad_engine.physics_reverse_bytes == 2 * GiB
    PP.note_physics_reverse(m, 5 * GiB)
    assert m._physics_reverse_bytes == 5 * GiB == m._ad_engine.physics_reverse_bytes


# ---- on the card ------------------------------------------------------------------------------------------------

def _card():
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_the_pool_peak_is_the_stage_s_transient_above_its_entry():
    pool = cp.get_default_memory_pool()
    held = cp.empty((64 * MiB,), dtype=cp.uint8)        # there before the stage: not its need
    with PP.PoolPeak() as pk:
        a = cp.empty((256 * MiB,), dtype=cp.uint8)
        b = cp.empty((128 * MiB,), dtype=cp.uint8)
        del a, b
        c = cp.empty((32 * MiB,), dtype=cp.uint8)
    assert 384 * MiB <= pk.delta < 400 * MiB, pk.delta
    with PP.PoolPeak() as pk2:
        pass
    assert pk2.delta == 0
    del held, c
    pool.free_all_blocks()


def _tempo(nz, monkeypatch):
    pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")
    from woof_rda.engines.fourdvar.fast_tempo_ad import ZeroTapeTempoPhase2
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")     # as the model sets it (compiled_hrrrv5_model)
    try:
        return ZeroTapeTempoPhase2(nz, 90.0)
    except (FileNotFoundError, OSError) as e:          # the TEMPO tables cannot be fetched here
        pytest.skip(f"TEMPO tables: {e}")


def _columns(nz, ncol, seed=7):
    """A moist column (cloud and rain below 3 km, ice above 5 km), varied a little from column to column."""
    rng = np.random.default_rng(seed)
    zi = np.linspace(0.0, 25_000.0, nz + 1)[:, None] * np.ones((1, ncol))
    zc = 0.5 * (zi[1:] + zi[:-1])
    jit = 1.0 + 0.1 * rng.standard_normal((1, ncol))
    p = 100_000.0 * np.exp(-zc / 7_500.0)
    t = np.maximum(288.0 * (1.0 + 0.003 * (jit - 1.0)) - 0.0065 * zc, 216.0)
    theta = t * (100_000.0 / p) ** 0.2857
    low, mid, high = (zc > 500.0) & (zc < 3_000.0), zc < 3_000.0, (zc > 5_000.0) & (zc < 11_000.0)
    sp = {"qv": 0.012 * np.exp(-zc / 2_500.0) * jit, "qc": np.where(low, 4e-4 * jit, 0.0),
          "qr": np.where(mid, 2e-4 * jit, 0.0), "qi": np.where(high, 5e-5 * jit, 0.0),
          "qs": np.where(high, 1e-4 * jit, 0.0), "qg": np.where(high, 2e-5 * jit, 0.0),
          "ni": np.where(high, 2e5, 0.0), "nr": np.where(mid, 5e3, 0.0)}
    f = lambda a: cp.asarray(a, dtype=cp.float32)  # noqa: E731
    return f(theta), f(p), f(zi), f(np.zeros_like(zi)), {k: f(v) for k, v in sp.items()}


def _reverse(ph, cols):
    """The TEMPO reverse of one step as the reverse runs it: the forward recorded, then its adjoint."""
    theta, p, zi, wi, sp = cols
    rec = ph.forward(theta, p, zi, wi, sp, keep_for_ad=True)
    back = ph.ad(rec, cp.ones_like(theta), {k: cp.ones_like(v) for k, v in sp.items()})
    cp.cuda.Device().synchronize()
    return back


def _engine(budget, cells, frame, phys):
    eng = object.__new__(H.HbmFirstCompiledAdjointEngine)
    eng.max_vram_bytes = int(budget)
    eng._arena_bytes = int(budget)                   # asked: as much as the plan gives
    eng._unpack_bytes = 0
    eng._arena_buf = eng._unpack_buf = None
    eng._arena_off = eng._unpack_off = eng._arena_peak_off = 0
    eng._arena_alloc_failed = False
    eng.strict_hbm = False
    eng.step_scratch_override_bytes = None
    eng._scratch_cells = int(cells)
    eng.local_frame_bytes = int(frame)
    eng.card_ranks = 1
    eng.reverse_steps_done = 1
    eng.physics_reverse_bytes = int(phys)
    return eng


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_on_the_card_the_tempo_reverse_takes_more_than_the_step_scratch(monkeypatch):
    """The real TEMPO reverse at 55 levels (its forward recorded, then its adjoint), measured as the engine measures
    it, takes more per column than the step scratch 1.2.8 kept. In the global driver the whole stage (with the
    preparation the engine records and the gradients it holds) took 6.4 GiB per 100,000 cells (120 km, dt 90 s)."""
    nz = 55
    rt = cp.cuda.runtime
    lim = rt.cudaLimitStackSize
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    ph = _tempo(nz, monkeypatch)
    try:
        _reverse(ph, _columns(nz, 1_000))              # compiles the kernels and takes their stack outside the measure
        pool.free_all_blocks()

        def measure(m):
            cols = _columns(nz, m)
            with PP.PoolPeak() as pk:
                _reverse(ph, cols)
            del cols
            pool.free_all_blocks()
            return pk.delta

        d0, d1 = measure(20_000), measure(40_000)
        per_col = (d1 - d0) / 20_000
        scratch_per_col = H.HbmFirstCompiledAdjointEngine.STEP_SCRATCH_GIB_PER_100K_CELLS * GiB / 1e5
        print(f"TEMPO reverse at {nz} levels: {per_col * 1e5 / GiB:.2f} GiB per 100,000 columns and "
              f"{max(0.0, d0 - per_col * 20_000) / GiB:.2f} GiB fixed; the step scratch 1.2.8 kept "
              f"{scratch_per_col * 1e5 / GiB:.2f}")
        assert per_col > scratch_per_col
    finally:
        pool.free_all_blocks()
        rt.deviceSetLimit(lim, 1024)


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_on_the_card_an_engine_that_does_not_wait_plans_as_in_1_2_8():
    rt = cp.cuda.runtime
    lim = rt.cudaLimitStackSize
    pool = cp.get_default_memory_pool()
    rt.deviceSetLimit(lim, 1024)
    pool.free_all_blocks()
    free, total = rt.memGetInfo()
    cells = int(0.05 * free / (H.HbmFirstCompiledAdjointEngine.STEP_SCRATCH_GIB_PER_100K_CELLS * GiB / 1e5))
    phys = int(0.3 * free)
    plans = {}
    for waits, need in ((False, 0), (False, phys), (True, phys)):
        eng = _engine(total, cells, 0, need)
        eng.arena_waits_for_reverse_step = waits
        eng.size_tape_arena(int(total))
        plans[waits, need] = eng.arena_plan["work_bytes"]
    assert plans[False, 0] == plans[False, phys] < phys <= plans[True, phys]


def _stage(nbytes, chunks=8):
    """A physics reverse stage: takes nbytes on the card in pieces, as the TEMPO stage's work arrays do, then gives
    them back."""
    held = [cp.empty((int(nbytes) // chunks,), dtype=cp.uint8) for _ in range(chunks)]
    for h in held:
        h.fill(1)
    cp.cuda.Device().synchronize()
    del held


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_on_the_card_a_physics_reverse_beyond_the_scratch_runs_beside_the_arena_made_after_it():
    """The driver's order on the card. The first reverse step runs with no arena and its physics reverse is measured;
    the arena is made after it. The stage takes 1.5 x the step scratch (the TEMPO stage's ratio in the driver, 6.4 to
    4.2 GiB per 100,000 cells). Beside an arena sized as 1.2.8 sized it the stage runs out of card memory; beside the
    arena made after the measured step it runs."""
    rt = cp.cuda.runtime
    lim = rt.cudaLimitStackSize
    pool = cp.get_default_memory_pool()
    rt.deviceSetLimit(lim, 1024)
    pool.free_all_blocks()
    free, total = rt.memGetInfo()
    scratch_per_col = H.HbmFirstCompiledAdjointEngine.STEP_SCRATCH_GIB_PER_100K_CELLS * GiB / 1e5
    cells = int(0.25 * free / scratch_per_col)
    need = int(1.5 * 0.25 * free)
    eng = _engine(total, cells, 0, 0)
    eng.reverse_steps_done, eng.arena_waits_for_reverse_step = 0, True
    try:
        assert eng._ensure_tape_arena() is False        # the first reverse step: no arena yet
        with PP.PoolPeak() as pk:
            _stage(need)
        eng.note_physics_reverse(pk.delta)
        assert eng.physics_reverse_bytes >= need

        old = _engine(total, cells, 0, 0)               # 1.2.8: the step scratch kept, nothing measured
        assert old._ensure_tape_arena(), getattr(old, "arena_plan", None)
        ran_out = None
        try:
            _stage(need)
        except cp.cuda.memory.OutOfMemoryError as e:
            ran_out = f"{type(e).__name__}: {str(e)[:120]}"
        print(f"stage {need / GiB:.2f} GiB, step scratch {eng._step_scratch_bytes() / GiB:.2f}: beside the 1.2.8 arena "
              f"of {old._arena_bytes / GiB:.2f} GiB {ran_out or 'ran'}")
        assert ran_out, old.arena_plan
        old._arena_buf = None
        gc.collect()                                     # the failed attempt's arrays, held by its frames
        pool.free_all_blocks()

        eng.note_reverse_step()                          # the first reverse step done: the arena is made now
        assert eng._arena_buf is not None and eng._arena_bytes >= H.ARENA_MIN_BYTES, eng.arena_plan
        assert eng.arena_plan["work_bytes"] >= need and eng.arena_plan["reverse_steps_before"] == 1
        _stage(need)
        print(f"beside the arena of {eng._arena_bytes / GiB:.2f} GiB made after the first reverse step: ran")
    finally:
        eng._arena_buf = None
        pool.free_all_blocks()
        rt.deviceSetLimit(lim, 1024)
