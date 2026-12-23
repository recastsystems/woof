"""--max-vram-gib bounds what the process takes of the card: the pool is held to what the budget leaves beside the memory
outside it and the kernel stack to come, and only memory in use may pass that."""
import ast
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "woof_rda" / "engines" / "fourdvar" / "hbm_adjoint_engine.py"
MIB = 1 << 20


class OOM(Exception):
    pass


class Pool:
    """CuPy's pool in numbers: at its limit it gives freed blocks back and asks once more (cupy 14.2)."""

    def __init__(self, used=0, cached=0):
        self.used, self.cached, self.limit, self.frees = used, cached, 0, 0

    def total_bytes(self):
        return self.used + self.cached

    def used_bytes(self):
        return self.used

    def get_limit(self):
        return self.limit

    def set_limit(self, size):
        self.limit = size

    def free_all_blocks(self):
        self.cached = 0
        self.frees += 1

    def malloc(self, size):
        if self.limit and self.total_bytes() + size > self.limit:
            self.free_all_blocks()
            if self.total_bytes() + size > self.limit:
                raise OOM
        self.used += size
        return size


def _engine(pool, driver_outside, *, budget, others=0, ranks=1, also=()):
    """The engine's own functions on a card described by numbers."""
    names = {"pool_room", "BudgetPool", "outside_beside_others", "_outside_of", "hold_to_budget", "release_budget_pool", *also}
    fns = [n for n in ast.walk(ast.parse(SRC.read_text(encoding="utf-8")))
           if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in fns} == names
    total = 32_000 * MIB
    cuda = types.SimpleNamespace(
        runtime=types.SimpleNamespace(memGetInfo=lambda: (total - (others[0] if isinstance(others, list) else others) - driver_outside[0] - pool.total_bytes(), total),
                                      deviceGetLimit=lambda lim: 1024),
        memory=types.SimpleNamespace(OutOfMemoryError=OOM), set_allocator=lambda f: ns.__setitem__("allocator", f))
    clock = types.SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    ns = {"cp": types.SimpleNamespace(cuda=cuda, get_default_memory_pool=lambda: pool), "Any": object, "time": clock, "_NVML": {},
          "card_bytes_of_this_process": lambda: driver_outside[0] + pool.total_bytes()}
    exec(compile(ast.fix_missing_locations(ast.Module([ast.ImportFrom("__future__", [ast.alias("annotations")], 0), *fns], [])),
                 "engine", "exec"), ns)
    e = types.SimpleNamespace(max_vram_bytes=budget, card_ranks=ranks, _outside_bytes=0)
    for n in ("_outside_of", "hold_to_budget", "release_budget_pool", *also):
        setattr(e, n, types.MethodType(ns[n], e))
    return e, ns


def test_freed_blocks_do_not_stand_beside_the_kernel_stack():
    # 14,336 of budget, 600 of context, 9,900 of stack to come: 3,836 for the pool, which holds 3,000 in use and 5,000 freed
    pool = Pool(3000 * MIB, 5000 * MIB)
    e, ns = _engine(pool, [600 * MIB], budget=14_336 * MIB, others=15_000 * MIB)
    e.hold_to_budget(9_900 * MIB)
    assert pool.total_bytes() == 3000 * MIB
    pool.cached = 800 * MIB
    ns["allocator"](500 * MIB)
    assert 600 * MIB + 9_900 * MIB + pool.total_bytes() <= 14_336 * MIB


def test_the_stack_another_kernel_left_is_counted():
    # the forward's rain kernel left 1,082 of its own stack since the last reading
    outside = [224 * MIB]
    pool = Pool(1000 * MIB, 900 * MIB)
    e, _ = _engine(pool, outside, budget=2_362 * MIB)
    e.hold_to_budget(0)
    outside[0] = 1_306 * MIB
    e.hold_to_budget(0)
    assert outside[0] + pool.total_bytes() <= 2_362 * MIB


def test_the_room_kept_for_a_stack_that_no_kernel_took_is_given_back():
    # a window whose rain reverse never runs: make_room keeps room for its stack, and the release finds none to give back
    pool = Pool(1000 * MIB, 0)
    e, ns = _engine(pool, [600 * MIB], budget=13_619 * MIB, also=("release_local_memory",))
    e.LOCAL_MEMORY_STACK_BYTES = 1024
    e.hold_to_budget(9_900 * MIB)
    assert pool.get_limit() == 3_119 * MIB
    assert e.release_local_memory() == 0
    assert pool.get_limit() == (13_619 - 600) * MIB


def test_memory_in_use_passes_the_room_and_is_told():
    pool = Pool(3000 * MIB, 0)
    e, ns = _engine(pool, [600 * MIB], budget=13_619 * MIB)
    e.hold_to_budget(9_900 * MIB)                         # room 3,119
    ns["allocator"](1000 * MIB)
    k = e._budget_pool
    assert pool.used == 4000 * MIB and k.raised == 1 and k.over == (4000 - 3119) * MIB
    assert pool.get_limit() == (4000 + 128) * MIB         # and the pool is held again, just above that
    e.hold_to_budget(0)
    assert pool.get_limit() == k.room == (13_619 - 600) * MIB


@pytest.mark.parametrize("others", [0, 6_000, 9_000, 15_000])
def test_no_limit_where_the_driver_does_not_say_whose_memory_it_is_and_the_run_says_so(others, capsys):
    # a container: 3,000 in use; the room comes out as nothing (15,000 of others), as a little more than is in use
    # (9,000), or as enough; the run cannot tell these apart
    pool = Pool(3000 * MIB, 2000 * MIB)
    e, ns = _engine(pool, [600 * MIB], budget=14_336 * MIB, others=others * MIB)
    tells = ns["card_bytes_of_this_process"]
    ns["card_bytes_of_this_process"] = lambda: None
    ns["_NVML"]["why"] = "NVML does not count this process"
    for stack in (4_900, 0, 4_900):
        e.hold_to_budget(stack * MIB)
        assert pool.get_limit() == 0 and "allocator" not in ns and pool.frees == 0
    said = capsys.readouterr().out
    assert said.count("--max-vram-gib) is not held on this machine") == 1 and "does not count this process" in said
    # it answers after all: held from then on, and said
    ns["card_bytes_of_this_process"] = tells
    e.hold_to_budget(0)
    assert pool.get_limit() > 0 and "held from here on" in capsys.readouterr().out


def test_one_question_without_an_answer_leaves_the_budget_on():
    pool = Pool(3000 * MIB, 2000 * MIB)
    e, ns = _engine(pool, [600 * MIB], budget=14_336 * MIB, others=15_000 * MIB)
    e.hold_to_budget(0)
    held = pool.get_limit()
    asked = []
    tells = ns["card_bytes_of_this_process"]
    ns["card_bytes_of_this_process"] = lambda: asked.append(1)
    ns["time"].now += 6.0                                 # the driver is asked again after 5 s
    e.hold_to_budget(0)
    assert asked == [1] and pool.get_limit() == held == (14_336 - 600) * MIB
    ns["card_bytes_of_this_process"] = lambda: asked.append(1) or tells()
    e.hold_to_budget(0)                                   # and at the next step, not 5 s later
    assert asked == [1, 1] and pool.get_limit() == held


def _question(monkeypatch, answers):
    """card_bytes_of_this_process with a driver that answers with the numbers given (None: it fails)."""
    import ctypes
    import os

    def rows_of(card, n, rows):
        got = answers.pop(0)
        if got is None:
            return 999
        n._obj.value, rows[0].pid, rows[0].used = 1, os.getpid(), got
        return 0
    lib = types.SimpleNamespace(nvmlInit_v2=lambda: 0, nvmlDeviceGetHandleByPciBusId_v2=lambda bus, card: 0,
                                nvmlDeviceGetComputeRunningProcesses_v3=rows_of)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: lib)
    fn = next(n for n in ast.walk(ast.parse(SRC.read_text(encoding="utf-8")))
              if isinstance(n, ast.FunctionDef) and n.name == "card_bytes_of_this_process")
    clock = types.SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now
    ns = {"_NVML": {}, "time": clock, "os": os, "Any": object,
          "cp": types.SimpleNamespace(cuda=types.SimpleNamespace(Device=lambda: types.SimpleNamespace(pci_bus_id="0")))}
    exec(compile(ast.fix_missing_locations(ast.Module([ast.ImportFrom("__future__", [ast.alias("annotations")], 0), fn], [])),
                 "question", "exec"), ns)
    return ns["card_bytes_of_this_process"], clock, ns["_NVML"]


def test_a_failed_question_is_asked_again(monkeypatch):
    answers = [7 * MIB, None, 8 * MIB]
    ask, _, _ = _question(monkeypatch, answers)
    assert [ask(), ask(), ask()] == [7 * MIB, None, 8 * MIB]


def test_a_driver_that_never_answered_is_asked_every_five_seconds(monkeypatch):
    answers = [None, None, 9 * MIB]
    ask, clock, nvml = _question(monkeypatch, answers)
    assert ask() is None and ask() is None and len(answers) == 2 and "does not list" in nvml["why"]
    clock.now += 5.1
    assert ask() is None and len(answers) == 1
    clock.now += 5.1
    assert ask() == 9 * MIB


def test_a_full_card_still_raises():
    class Full(Pool):
        def malloc(self, size):
            raise OOM
    e, ns = _engine(Full(), [0], budget=1000 * MIB)
    e.hold_to_budget(0)
    with pytest.raises(OOM):
        ns["allocator"](MIB)
    with pytest.raises(OOM):
        ns["allocator"](MIB)


def test_no_limit_without_a_budget_or_with_ranks_on_one_card_and_none_left_behind():
    for kw in ({"budget": 0}, {"budget": 1000 * MIB, "ranks": 2}):
        pool = Pool()
        e, ns = _engine(pool, [0], **kw)
        e.hold_to_budget(0)
        assert pool.get_limit() == 0 and "allocator" not in ns
    pool = Pool()
    e, ns = _engine(pool, [0], budget=1000 * MIB)
    e.hold_to_budget(0)
    assert pool.get_limit() == 1000 * MIB
    e.release_budget_pool()
    assert pool.get_limit() == 0 and ns["allocator"] == pool.malloc


class _Holes:
    """A pool at its limit whose largest free block is ``hole`` bytes."""

    def __init__(self, hole, limit=1):
        self.hole, self.limit, self.asked = hole, limit, []

    def get_limit(self):
        return self.limit

    def malloc(self, size):
        self.asked.append(size)
        if size > self.hole:
            raise self.oom(size, 0, 0)
        return size


@pytest.mark.parametrize("hole,limit,want", [(1 << 40, 1, 32768), (300 << 20, 1, 8192), (1 << 20, 1, 2048), (0, 0, 32768)])
def test_the_sedimentation_records_take_a_free_block_before_new_memory(monkeypatch, hole, limit, want):
    pytest.importorskip("cupy")
    F = pytest.importorskip("woof_rda.engines.fourdvar.fast_tempo_ad")
    pool, real = _Holes(hole, limit), F.cp
    twin = next(c for c in vars(F).values() if isinstance(c, type) and "_sedi_scratch" in vars(c))
    me = types.SimpleNamespace(SEDI_CHUNK=twin.SEDI_CHUNK, SEDI_CHUNK_LEAST=twin.SEDI_CHUNK_LEAST, _sedi_record_bytes=30240)
    pool.oom = real.cuda.memory.OutOfMemoryError
    monkeypatch.setattr(F, "cp", types.SimpleNamespace(
        get_default_memory_pool=lambda: pool, cuda=real.cuda, uint8=None,
        ndarray=lambda shape, dtype, memptr: ("block", shape[0]), empty=lambda size, dtype: ("new", size)))
    (kind, size), chunk = twin._sedi_scratch(me, 35879)
    assert chunk == want and size == 30240 * want
    assert kind == ("block" if limit and want > 2048 else "new")
    assert len(pool.asked) == 0 if not limit else pool.asked[0] == 30240 * 32768


def test_memory_another_program_gives_back_is_not_taken_for_ours():
    """Two analyses on one 96 GB card, 22 Dec 2026: the other gave memory back, ours outside the pool then read as nothing."""
    pool, outside, others = Pool(3000 * MIB, 0), [2300 * MIB], [15_000 * MIB]
    e, _ = _engine(pool, outside, budget=13_619 * MIB, others=others)
    e.hold_to_budget(3_870 * MIB)
    assert pool.limit == (13_619 - 2300 - 3870) * MIB
    outside[0] += 1570 * MIB
    others[0] -= 4_000 * MIB            # within the 5 s for which the other's share is kept
    e.hold_to_budget(2_300 * MIB)
    assert pool.limit == (13_619 - 3870 - 2300) * MIB
