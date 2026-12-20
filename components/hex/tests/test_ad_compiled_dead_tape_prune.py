# SPDX-License-Identifier: Apache-2.0
"""Dead-tape pruning and the card tape arena of the compiled reverse (EXPERIMENTAL, both off by default).

CPU only: the engine and the gather dispatch run against a NumPy stand-in for CuPy. What it holds:
  1. Both switches are off by default (no environment: no pruning, no arena), and the plain recording keeps every
     dynamic input as before.
  2. The read-index table has a row for each of the 77 gather kernels and no other; the rows the review checked by
     hand (cofrz, the acoustic column, the FCT finish, couple_cells rates).
  3. With pruning on, a kernel with no row stops the recording with its name; a row that leaves out an input its
     reverse reads stops the reverse with the kernel's name (never a null pointer or a wrong gradient).
  4. The arena: 256-byte alignment, O(1) reset, the host as before when it is full, and a line saying why it is off.
The card checks (gradient words against the default reverse on real cases) are in the CHANGELOG entry."""
from __future__ import annotations

import ast
import inspect
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("cpu_adjoint_imports")




class _CpuDataPtr:
    __slots__ = ("ptr",)

    def __init__(self, arr: np.ndarray) -> None:
        self.ptr = int(arr.__array_interface__["data"][0])


class _CpuDevice:
    __slots__ = ("id",)

    def __init__(self, dev_id: int = 0) -> None:
        self.id = dev_id


class _CpuArray(np.ndarray):
    """NumPy ndarray subclass exposing ``.data.ptr`` and ``.device.id`` like a CuPy ndarray."""

    @property
    def data(self) -> _CpuDataPtr:
        return _CpuDataPtr(self)

    @property
    def device(self) -> _CpuDevice:
        return _CpuDevice(0)


def _arr(x: np.ndarray) -> _CpuArray:
    return np.ascontiguousarray(x).view(_CpuArray)


class _CpuMemoryPool:
    def free_all_blocks(self) -> None:
        pass

    def total_bytes(self) -> int:
        return 0


class _FakeOomError(MemoryError):
    pass


class _CudaRuntimeShim:
    cudaDevAttrSingleToDoublePrecisionPerfRatio = 87

    def __init__(self, free_bytes: int = 12 * 1024**3, total_bytes: int = 16 * 1024**3) -> None:
        self._free = free_bytes
        self._total = total_bytes

    def memGetInfo(self) -> tuple[int, int]:
        return (self._free, self._total)

    def getDevice(self) -> int:
        return 0

    def deviceGetAttribute(self, attr: int, dev: int) -> int:
        return 2


class _CudaMemoryShim:
    OutOfMemoryError = _FakeOomError


class _CudaNSShim:
    def __init__(self) -> None:
        self.runtime = _CudaRuntimeShim()
        self.memory = _CudaMemoryShim()

    @staticmethod
    def Device(dev_id: int = 0) -> _CpuDevice:
        return _CpuDevice(dev_id)


class _CpuCupyShim:
    ndarray = _CpuArray
    float32 = np.float32
    float64 = np.float64
    int32 = np.int32
    uint8 = np.uint8
    uint64 = np.uint64
    bool_ = np.bool_
    dtype = staticmethod(np.dtype)

    cuda = _CudaNSShim()
    _pool = _CpuMemoryPool()
    alloc_count = 0
    force_oom = False

    @classmethod
    def reset_stats(cls) -> None:
        cls.alloc_count = 0
        cls.force_oom = False

    @classmethod
    def set_mem_info(cls, free_bytes: int, total_bytes: int) -> None:
        cls.cuda.runtime = _CudaRuntimeShim(free_bytes, total_bytes)

    @classmethod
    def zeros(cls, shape, dtype=np.float64) -> _CpuArray:
        return _arr(np.zeros(shape, dtype=dtype))

    @classmethod
    def empty(cls, shape, dtype=np.float64) -> _CpuArray:
        if cls.force_oom:
            raise _FakeOomError("simulated OOM")
        cls.alloc_count += 1
        return _arr(np.empty(shape, dtype=dtype))

    @classmethod
    def ascontiguousarray(cls, a, dtype=None) -> _CpuArray:
        return _arr(np.ascontiguousarray(a, dtype=dtype))

    @classmethod
    def asarray(cls, a, dtype=None) -> _CpuArray:
        return _arr(np.asarray(a, dtype=dtype))

    @staticmethod
    def asnumpy(a) -> np.ndarray:
        return np.array(a, copy=True)

    @classmethod
    def get_default_memory_pool(cls) -> _CpuMemoryPool:
        return cls._pool


class _DummyEntry:
    def __init__(self, active_in: tuple[int, ...], active_out: tuple[int, ...]) -> None:
        self.active_in_indices = active_in
        self.active_out_indices = active_out
        self.inout_indices = tuple(set(active_in) & set(active_out))


class _FakeMeshCache:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def get_transpose_csr(self, *args, **kwargs):
        self.calls.append((args[1:], kwargs))
        return (
            _arr(np.zeros(2, dtype=np.int32)),
            _arr(np.zeros(2, dtype=np.int32)),
            _arr(np.zeros(2, dtype=np.int32)),
        )


class _GradStore:
    def __init__(self) -> None:
        self.grads: dict[int, np.ndarray] = {}
        self.add_calls: list[tuple[int, np.ndarray]] = []

    def _key(self, target: Any) -> int:
        if hasattr(target, "bid"):
            return int(target.bid)
        return int(target.data.ptr)

    def add_grad(self, target: Any, delta: np.ndarray) -> None:
        key = self._key(target)
        arr = np.asarray(delta).copy()
        self.add_calls.append((key, arr))
        if key in self.grads:
            self.grads[key] = self.grads[key] + arr
        else:
            self.grads[key] = arr

    def grad_view(self, target: Any, create: bool = True) -> _CpuArray | None:
        key = self._key(target)
        if key not in self.grads:
            if not create:
                return None
            self.grads[key] = np.zeros(target.shape, dtype=np.float32)
        return _arr(self.grads[key])


def _load_modules():
    """The installed ``engine`` and ``mpas_v841_fast_gather`` (each test swaps in the CPU stand-in for CuPy)."""
    from woof.hex.ad.compiled import engine as eng_mod
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg_mod
    return eng_mod, fg_mod


@pytest.fixture(scope="module")
def patched_mods():
    return _load_modules()


def test_all_77_fast_gather_kernels_audited_in_primal_read_indices(patched_mods):
    _eng, fg = patched_mods
    src = Path(fg.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    disp = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "dispatch_fast_gather_bwd"][0]

    dispatched: set[str] = set()
    lines = src.splitlines()
    branches: dict[str, str] = {}
    for stmt in disp.body:
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare):
            if isinstance(stmt.test.left, ast.Name) and stmt.test.left.id == "kname":
                op = stmt.test.ops[0]
                comp = stmt.test.comparators[0]
                if isinstance(op, ast.Eq) and isinstance(comp, ast.Constant):
                    dispatched.add(comp.value)
                    branches[comp.value] = "\n".join(lines[stmt.lineno - 1 : stmt.end_lineno])

    pr = fg.PRIMAL_READ_INDICES
    assert len(dispatched) == 77, f"expected 77 gather kernels, found {len(dispatched)}"
    assert set(pr.keys()) == dispatched, (
        f"missing={sorted(dispatched - set(pr))}, extra={sorted(set(pr) - dispatched)}"
    )

    linear_kernels = [k for k, v in pr.items() if len(v) == 0]
    partial_kernels = [k for k, v in pr.items() if len(v) > 0]
    assert len(linear_kernels) == 27
    assert len(partial_kernels) == 50

    # Explicit cofrz and acoustic column dynamic-read invariants
    assert 7 in pr["acoustic_column_post_rt_v841"]
    assert pr["acoustic_column_post_rt_v841"] == frozenset({6, 7, 9})
    assert 25 in pr["acoustic_coefficients_v841"]
    assert pr["acoustic_coefficients_v841"] == frozenset({7, 8, 9, 13, 14, 25})
    assert 13 in pr["acoustic_rs_ts_chunk_v841"]
    assert pr["acoustic_column_pre_v841"] == frozenset({5, 6, 7, 8, 9, 14, 15})
    assert pr["fct_finish_elem_v841"] == frozenset({10, 11, 12, 13})

    # Verify zero unguarded isinstance(kargs[i], cp.ndarray) on pruned optional gradient inputs
    for kname, bsrc in branches.items():
        for m in re.finditer(r"isinstance\(kargs\[(\d+)\],\s*cp\.ndarray\)", bsrc):
            idx = int(m.group(1))
            if kname == "couple_cells_v841_f32" and idx == 8:
                continue  # pointer-table row fallback checked only when ptr_rows is absent
            assert idx in pr[kname], f"{kname}: unguarded isinstance(kargs[{idx}], cp.ndarray) on pruned arg"

    # Verify linear mixing kernels use _req_out_f32 (token-safe) on kargs[0]
    for kname in (
        "laplacian_divergence_v841_f32",
        "laplacian_vorticity_v841_f32",
        "theta_filter_lap4_v841_f32",
        "w_filter_lap4_v841_f32",
    ):
        assert "_req_f32(kargs[0]" not in branches[kname]
        assert "_req_out_f32(kargs[0]" in branches[kname]


def test_acoustic_ru_small_step_1_and_frozen_fct_primal_overrides(patched_mods):
    _eng, fg = patched_mods

    # acoustic_ru_v841: small_step == 1 is purely linear; small_step > 1 keeps {11, 12, 13, 16}
    assert fg.resolve_primal_read_indices("acoustic_ru_v841", [4, 8, 6, 1]) == frozenset()
    assert fg.resolve_primal_read_indices("acoustic_ru_v841", [4, 8, 6, 2]) == frozenset({11, 12, 13, 16})

    # Frozen FCT overrides drop dead limiter primals when freeze_fct_limiter_ad=True
    assert fg.resolve_primal_read_indices(
        "fct_horizontal_low_order_scale_elem_v841", [], freeze_fct_limiter_ad=False
    ) == frozenset({9, 10, 11, 12, 13, 14, 15, 16})
    assert fg.resolve_primal_read_indices(
        "fct_horizontal_low_order_scale_elem_v841", [], freeze_fct_limiter_ad=True
    ) == frozenset()

    assert fg.resolve_primal_read_indices(
        "fct_vertical_low_order_v841", [], freeze_fct_limiter_ad=False
    ) == frozenset({4, 5, 6, 8})
    assert fg.resolve_primal_read_indices(
        "fct_vertical_low_order_v841", [], freeze_fct_limiter_ad=True
    ) == frozenset({4, 5, 6})

    assert fg.resolve_primal_read_indices(
        "fct_minmax_source_elem_v841", [], freeze_fct_limiter_ad=False
    ) == frozenset({7, 8, 9})
    assert fg.resolve_primal_read_indices(
        "fct_minmax_source_elem_v841", [], freeze_fct_limiter_ad=True
    ) == frozenset({8, 9})

    assert fg.FROZEN_FCT_SKIP_BRANCH_OUTS == frozenset({
        "fct_horizontal_low_order_scale_elem_v841",
        "fct_vertical_low_order_v841",
    })


def test_env_toggles_default_off_and_safe_arena_auto_sizing(patched_mods, monkeypatch):
    eng, _fg = patched_mods

    # Plain defaults: BOTH WOOF_HEX_AD_DEAD_TAPE_PRUNE and WOOF_HEX_AD_TAPE_ARENA_GIB default OFF (0)
    monkeypatch.delenv("WOOF_HEX_AD_DEAD_TAPE_PRUNE", raising=False)
    monkeypatch.delenv("WOOF_HEX_AD_TAPE_ARENA_GIB", raising=False)
    monkeypatch.setattr(eng, "cp", _CpuCupyShim)
    _CpuCupyShim.set_mem_info(80 * 1024**3, 96 * 1024**3)
    assert eng.resolve_dead_tape_prune(None) is False
    assert eng.resolve_tape_arena_bytes(None, max_vram_bytes=48 * 1024**3, offload_intermediates=True) == 0

    # Explicit WOOF_HEX_AD_DEAD_TAPE_PRUNE opt-in / validation
    monkeypatch.setenv("WOOF_HEX_AD_DEAD_TAPE_PRUNE", "1")
    assert eng.resolve_dead_tape_prune(None) is True
    assert eng.resolve_dead_tape_prune(False) is False
    monkeypatch.setenv("WOOF_HEX_AD_DEAD_TAPE_PRUNE", "0")
    assert eng.resolve_dead_tape_prune(None) is False
    assert eng.resolve_dead_tape_prune(True) is True
    monkeypatch.setenv("WOOF_HEX_AD_DEAD_TAPE_PRUNE", "bogus")
    with pytest.raises(ValueError, match="WOOF_HEX_AD_DEAD_TAPE_PRUNE"):
        eng.resolve_dead_tape_prune(None)
    monkeypatch.delenv("WOOF_HEX_AD_DEAD_TAPE_PRUNE", raising=False)

    # Small cards (8-32 GB) auto-size to 0 even when 'auto' is opted in, so they never OOM
    for total_gb, free_gb in ((8, 6), (16, 12), (24, 20), (32, 28)):
        _CpuCupyShim.set_mem_info(free_gb * 1024**3, total_gb * 1024**3)
        assert eng.resolve_tape_arena_bytes("auto", max_vram_bytes=16 * 1024**3, offload_intermediates=True) == 0

    # Large card (96 GB total, 80 GB free) with 'auto' opt-in sizes safely within max_vram_bytes & 256B alignment
    _CpuCupyShim.set_mem_info(80 * 1024**3, 96 * 1024**3)
    auto_b = eng.resolve_tape_arena_bytes("auto", max_vram_bytes=48 * 1024**3, offload_intermediates=True)
    assert auto_b == ((int(80 * 1024**3 * 0.55)) // 256) * 256
    assert auto_b % 256 == 0
    monkeypatch.setenv("WOOF_HEX_AD_TAPE_ARENA_GIB", "auto")
    assert eng.resolve_tape_arena_bytes(None, max_vram_bytes=48 * 1024**3, offload_intermediates=True) == auto_b
    # Respects tighter caller max_vram_bytes
    capped_b = eng.resolve_tape_arena_bytes("auto", max_vram_bytes=12 * 1024**3, offload_intermediates=True)
    assert capped_b == 12 * 1024**3
    # Non-offload mode disables arena
    assert eng.resolve_tape_arena_bytes(16.0, max_vram_bytes=48 * 1024**3, offload_intermediates=False) == 0

    # Explicit numeric env override
    monkeypatch.setenv("WOOF_HEX_AD_TAPE_ARENA_GIB", "0")
    assert eng.resolve_tape_arena_bytes(None, max_vram_bytes=48 * 1024**3, offload_intermediates=True) == 0
    monkeypatch.setenv("WOOF_HEX_AD_TAPE_ARENA_GIB", "2.5")
    env_b = eng.resolve_tape_arena_bytes(None, max_vram_bytes=48 * 1024**3, offload_intermediates=True)
    assert env_b == (int(2.5 * 1024**3) // 256) * 256


def test_plain_default_keeps_every_input_and_pruning_stops_on_a_gather_kernel_with_no_row(patched_mods, monkeypatch):
    eng, _fg = patched_mods
    monkeypatch.setattr(eng, "cp", _CpuCupyShim)
    monkeypatch.delenv("WOOF_HEX_AD_DEAD_TAPE_PRUNE", raising=False)
    monkeypatch.delenv("WOOF_HEX_AD_TAPE_ARENA_GIB", raising=False)
    _CpuCupyShim.set_mem_info(80 * 1024**3, 96 * 1024**3)

    a = _arr(np.arange(8, dtype=np.float32))
    b = _arr(np.arange(8, dtype=np.float32) + 1.0)
    reg = {
        "add_pair_inplace_f32": _DummyEntry(active_in=(0, 1), active_out=(0,)),
        "unaudited_custom_kernel_v999": _DummyEntry(active_in=(0, 1), active_out=(0,)),
    }

    # (a) Plain default: dead_tape_prune=False, _tape_arena=None -> captures EVERY dynamic input like 0.7.6
    e_plain = eng.NativeCompiledAdjointEngine(
        registry=reg,
        use_fast_gather=True,
        offload_intermediates=True,
        offload_inputs=True,
        allow_multi_rank=True,
        mesh_cache=_FakeMeshCache(),
    )
    assert e_plain.dead_tape_prune is False
    assert e_plain._tape_arena is None
    e_plain.protect_state({"a": a, "b": b})
    e_plain.active = True
    e_plain.record_cuda_launch(lambda g, b_, args, **kw: None, "add_pair_inplace_f32", (1,), (1,), (a, b), {})
    # Even an un-audited kernel succeeds identically to 0.7.6 when pruning is OFF
    e_plain.record_cuda_launch(lambda g, b_, args, **kw: None, "unaudited_custom_kernel_v999", (1,), (1,), (a, b), {})
    e_plain.active = False
    # Plain 0.7.6 host offload snapshots both dynamic inputs on each launch (with cache hit on unchanged b)
    assert e_plain.hbm_snap_hits == 0
    assert e_plain.host_snap_spills == 3
    e_plain.reverse_all()
    e_plain.close()

    # (b) With WOOF_HEX_AD_DEAD_TAPE_PRUNE=1: a gather kernel with no row stops by name; a kernel with no gather reverse
    # (its taped rule reads every input) is kept whole, said once and listed
    monkeypatch.setenv("WOOF_HEX_AD_DEAD_TAPE_PRUNE", "1")
    reg["divergence_damping_f32"] = _DummyEntry(active_in=(0, 1, 2), active_out=(10,))
    e_strict = eng.NativeCompiledAdjointEngine(
        registry=reg,
        use_fast_gather=True,
        offload_intermediates=True,
        offload_inputs=True,
        allow_multi_rank=True,
        mesh_cache=_FakeMeshCache(),
    )
    assert e_strict.dead_tape_prune is True
    e_strict.protect_state({"a": a, "b": b})
    e_strict.active = True
    # a listed kernel keeps no snapshot
    e_strict.record_cuda_launch(lambda g, b_, args, **kw: None, "add_pair_inplace_f32", (1,), (1,), (a, b), {})
    assert e_strict.host_snap_spills == 0
    # a kernel with no gather reverse: every input kept, and listed
    e_strict.record_cuda_launch(lambda g, b_, args, **kw: None, "unaudited_custom_kernel_v999", (1,), (1,), (a, b), {})
    assert e_strict.dead_tape_unlisted == {"unaudited_custom_kernel_v999"}
    assert e_strict.host_snap_spills >= 1
    # a gather kernel whose row is missing stops naming it
    monkeypatch.delitem(_fg.PRIMAL_READ_INDICES, "divergence_damping_f32")
    with pytest.raises(RuntimeError, match="divergence_damping_f32"):
        e_strict.record_cuda_launch(lambda g, b_, args, **kw: None, "divergence_damping_f32", (1,), (1,),
                                    (a, b, a) + (0,) * 7 + (b,), {})
    e_strict.active = False
    e_strict._offload_ops.clear()
    e_strict.close()

    # The environment switch leaves an engine without the gather reverses (the tangent's) as it was
    assert eng.NativeCompiledAdjointEngine(registry=reg, use_fast_gather=False, allow_multi_rank=True).dead_tape_prune         is False
    # Also rejects dead_tape_prune=True when use_fast_gather=False
    with pytest.raises(ValueError, match="dead_tape_prune=True requires use_fast_gather=True"):
        eng.NativeCompiledAdjointEngine(
            registry=reg,
            use_fast_gather=False,
            dead_tape_prune=True,
            allow_multi_rank=True,
        )


def test_bump_arena_alignment_reset_step_and_spill_fallback(patched_mods, monkeypatch):
    eng, _fg = patched_mods
    monkeypatch.setattr(eng, "cp", _CpuCupyShim)
    _CpuCupyShim.reset_stats()

    # Capacity = 1024 bytes (4 x 256-byte aligned slots)
    arena = eng._TapeBumpArena(1024)
    assert arena.capacity_bytes == 1024
    assert arena._buf is None  # lazy allocation

    a1 = _arr(np.arange(5, dtype=np.float32))        # 20 bytes -> aligned_off 0, end 20
    a2 = _arr(np.arange(13, dtype=np.float32) + 10)  # 52 bytes -> aligned_off 256, end 308
    a3 = _arr(np.arange(100, dtype=np.float32) + 50) # 400 bytes -> aligned_off 512, end 912

    c1 = arena.alloc_copy(a1)
    assert _CpuCupyShim.alloc_count == 1  # single slab allocation
    slab_id = id(arena._buf)
    assert c1 is not None and np.array_equal(c1, a1)
    assert arena._arena_off == 20

    c2 = arena.alloc_copy(a2)
    assert c2 is not None and np.array_equal(c2, a2)
    assert arena._arena_off == 256 + 52
    assert (int(c2.data.ptr) - int(arena._buf.data.ptr)) == 256  # strictly 256-byte aligned offset

    c3 = arena.alloc_copy(a3)
    assert c3 is not None and np.array_equal(c3, a3)
    assert arena._arena_off == 512 + 400
    assert (int(c3.data.ptr) - int(arena._buf.data.ptr)) == 512
    assert _CpuCupyShim.alloc_count == 1  # ZERO extra allocations

    # Next allocation overflows 1024 bytes -> graceful spill return None
    a4 = _arr(np.arange(10, dtype=np.float32))  # aligned_off=1024, end=1064 > 1024
    assert arena.alloc_copy(a4) is None
    assert arena.fallback_spills == 1

    # reset() resets _arena_off to 0 without freeing or reallocating slab
    arena.reset()
    assert arena._arena_off == 0
    assert id(arena._buf) == slab_id
    c1_again = arena.alloc_copy(a1)
    assert c1_again is not None and np.array_equal(c1_again, a1)
    assert _CpuCupyShim.alloc_count == 1  # STILL single allocation across step reset

    # Graceful OOM disablement
    arena_oom = eng._TapeBumpArena(1024)
    _CpuCupyShim.force_oom = True
    try:
        assert arena_oom.alloc_copy(a1) is None
        assert arena_oom.oom_disabled is True
        assert arena_oom.capacity_bytes == 0
    finally:
        _CpuCupyShim.force_oom = False


def test_engine_dead_tape_prune_frozen_fct_and_arena_end_to_end(patched_mods, monkeypatch):
    eng, fg = patched_mods
    monkeypatch.setattr(eng, "cp", _CpuCupyShim)
    monkeypatch.setattr(fg, "cp", _CpuCupyShim)
    monkeypatch.setattr(fg, "_get_mod", lambda gdtype, max_nlev: object())
    monkeypatch.setattr(fg, "_get_mod2", lambda gdtype, max_nlev: object())
    monkeypatch.setattr(fg, "_active_dev_id", lambda: 0)
    _CpuCupyShim.reset_stats()

    # Verify API signatures carry new optional keywords
    for fn in (
        eng.NativeCompiledAdjointEngine.__init__,
        eng.run_dycore_uncheckpointed_adjoint,
        eng.run_dycore_revolve_adjoint,
    ):
        sig = inspect.signature(fn)
        assert "dead_tape_prune" in sig.parameters and sig.parameters["dead_tape_prune"].default is None
        assert "tape_arena_gib" in sig.parameters and sig.parameters["tape_arena_gib"].default is None

    # Build a synthetic FCT horizontal low-order launch to compare freeze_fct_limiter_ad=False vs True
    ntr, nlev, ncells, nedges, max_edges = 2, 3, 4, 6, 3
    rng = np.random.default_rng(20261208)
    n_eoc = _arr(np.full((ncells,), max_edges, dtype=np.int32))
    eoc_t = _arr(rng.integers(0, nedges, size=(max_edges, ncells), dtype=np.int32))
    ac_sign_t = _arr(rng.choice([-1.0, 1.0], size=(max_edges, ncells)).astype(np.float32))
    inv_area = _arr(rng.uniform(1e-8, 2e-8, size=(ncells,)).astype(np.float32))
    upwind = _arr(rng.normal(size=(ntr, nlev, nedges)).astype(np.float32))
    h_res = _arr(rng.normal(size=(ntr, nlev, nedges)).astype(np.float32))
    mass = _arr(rng.uniform(0.5, 2.0, size=(ntr, nlev, ncells)).astype(np.float32))
    scale_in = _arr(rng.uniform(0.1, 0.9, size=(ntr, nlev, ncells)).astype(np.float32))
    scale_out = _arr(rng.uniform(0.1, 0.9, size=(ntr, nlev, ncells)).astype(np.float32))
    q_min = _arr(rng.uniform(0.0, 0.2, size=(ntr, nlev, ncells)).astype(np.float32))
    q_max = _arr(rng.uniform(0.5, 1.0, size=(ntr, nlev, ncells)).astype(np.float32))
    target_dens = _arr(rng.uniform(0.8, 1.2, size=(nlev, ncells)).astype(np.float32))

    fct_args = (
        ntr, nlev, ncells, nedges, max_edges,
        n_eoc, eoc_t, ac_sign_t, inv_area,
        upwind, h_res, mass, scale_in, scale_out, q_min, q_max, target_dens,
    )
    registry = {
        "fct_horizontal_low_order_scale_elem_v841": _DummyEntry(
            active_in=(9, 10, 11, 12, 13, 14, 15, 16),
            active_out=(11, 12, 13),
        ),
        "add_pair_inplace_f32": _DummyEntry(active_in=(0, 1), active_out=(0,)),
    }

    def _run_capture(freeze_fct: bool, prune: bool, arena_gib: float):
        e = eng.NativeCompiledAdjointEngine(
            registry=registry,
            use_fast_gather=True,
            offload_intermediates=True,
            offload_inputs=True,
            allow_multi_rank=True,
            freeze_fct_limiter_ad=freeze_fct,
            dead_tape_prune=prune,
            tape_arena_gib=arena_gib,
            mesh_cache=_FakeMeshCache(),
        )
        for s_arr in (n_eoc, eoc_t, ac_sign_t, inv_area):
            e.mark_static(s_arr)
        # Mark all 8 dynamic arrays as protected so they are dynamic
        e.protect_state({
            f"d{i}": fct_args[i] for i in (9, 10, 11, 12, 13, 14, 15, 16)
        })
        e.active = True
        e.record_cuda_launch(lambda g, b, a, **kw: None, "fct_horizontal_low_order_scale_elem_v841", (1,), (1,), fct_args, {})
        e.record_cuda_launch(lambda g, b, a, **kw: None, "add_pair_inplace_f32", (1,), (1,), (mass, scale_in), {})
        e.active = False
        stats = (e.hbm_snap_hits, e.hbm_snap_bytes_total, e.host_snap_spills, e._tape_arena._arena_off if e._tape_arena else 0)
        e.reverse_all()
        assert e._tape_arena is None or e._tape_arena._arena_off == 0
        slab_before = id(e._tape_arena._buf) if (e._tape_arena and e._tape_arena._buf is not None) else None
        e.reset_step()
        if slab_before is not None:
            assert id(e._tape_arena._buf) == slab_before
        e.close()
        return stats

    # 1. freeze_fct_limiter_ad=False, prune=True: captures 8 primals + 2 branch outs = 10 HBM snaps, 0 spills
    hits_unfrozen, bytes_unfrozen, spills_unfrozen, _ = _run_capture(False, True, 0.01)
    assert hits_unfrozen == 10
    assert spills_unfrozen == 0

    # 2. freeze_fct_limiter_ad=True, prune=True: skips ALL 8 FCT primals + BOTH branch outs + add_pair_inplace -> 0 snaps
    hits_frozen, bytes_frozen, spills_frozen, _ = _run_capture(True, True, 0.01)
    assert hits_frozen == 0
    assert bytes_frozen == 0
    assert spills_frozen == 0

    # 3. Tiny arena (256 bytes) triggers graceful fallback spill without crashing
    hits_tiny, _bt, spills_tiny, _ = _run_capture(False, True, 256 / (1024**3))
    assert hits_tiny >= 1
    assert spills_tiny >= 1

    # 4. Pruned frozen-FCT dispatch of fct_horizontal_low_order_scale_elem_v841 uses linear-only edge gather
    launches: list[tuple[str, tuple[Any, ...]]] = []
    monkeypatch.setattr(fg, "_fn1_for", lambda name, gdtype, max_nlev=128: (lambda g, b, a: launches.append((name, a))))
    tok_pruned = eng._BufToken(bid=101, elem_off=0, shape=mass.shape, dtype=mass.dtype, strides=mass.strides, root_size=mass.size, size=mass.size)
    tok_upw = eng._BufToken(bid=102, elem_off=0, shape=upwind.shape, dtype=upwind.dtype, strides=upwind.strides, root_size=upwind.size, size=upwind.size)
    pruned_kargs = list(fct_args)
    pruned_kargs[9] = tok_upw
    for idx in (10, 11, 12, 13, 14, 15, 16):
        pruned_kargs[idx] = tok_pruned
    gs = _GradStore()
    gy_m = _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32))
    ok = fg.dispatch_fast_gather_bwd(
        "fct_horizontal_low_order_scale_elem_v841",
        pruned_kargs,
        {11: gy_m},
        gs.add_grad,
        gs.grad_view,
        mesh_cache=_FakeMeshCache(),
        grad_dtype=np.float32,
        freeze_fct_limiter_ad=True,
    )
    assert ok is True
    assert [x[0] for x in launches] == ["fast_fct_finish_edge_ad"]
    assert np.array_equal(gs.grads[tok_pruned.bid], gy_m)


def test_no_environment_means_no_pruning_and_no_arena(patched_mods, monkeypatch):
    """The plain default: no switch set, so the recording is the 0.7.6 one (every dynamic input kept, no arena)."""
    eng, _fg = patched_mods
    monkeypatch.setattr(eng, "cp", _CpuCupyShim)
    monkeypatch.delenv("WOOF_HEX_AD_DEAD_TAPE_PRUNE", raising=False)
    monkeypatch.delenv("WOOF_HEX_AD_TAPE_ARENA_GIB", raising=False)
    _CpuCupyShim.set_mem_info(80 * 1024**3, 96 * 1024**3)   # a large card: still no arena unless asked for
    e = eng.NativeCompiledAdjointEngine(registry={}, use_fast_gather=True, offload_intermediates=True,
                                        allow_multi_rank=True, mesh_cache=_FakeMeshCache())
    try:
        assert e.dead_tape_prune is False
        assert e._tape_arena is None
        assert "WOOF_HEX_AD_TAPE_ARENA_GIB is not set" in e.tape_arena_note
        assert e._primal_reads("add_pair_inplace_f32", []) is None   # a listed kernel keeps every input
        assert e._primal_reads("no_such_kernel", []) is None         # and no kernel stops the recording
    finally:
        e.close()


def test_arena_says_why_it_is_off_on_a_small_card(patched_mods, monkeypatch):
    eng, _fg = patched_mods
    monkeypatch.setattr(eng, "cp", _CpuCupyShim)
    _CpuCupyShim.set_mem_info(28 * 1024**3, 32 * 1024**3)
    nb, note = eng.resolve_tape_arena("auto", offload_intermediates=True)
    assert nb == 0 and "40 GiB or more" in note and "32.0 GiB" in note
    nb, note = eng.resolve_tape_arena(4, offload_intermediates=True)   # a size asked for is used on any card
    assert nb == 4 * 1024**3 and "asked for" in note
    nb, note = eng.resolve_tape_arena(4, offload_intermediates=False)
    assert nb == 0 and "card tape" in note


def test_null_pointer_sites_refuse_a_pruned_input_the_kernel_reads(patched_mods):
    eng, fg = patched_mods
    tok = eng._BufToken(bid=7, elem_off=0, shape=(4,), dtype=np.float32, strides=(4,), root_size=4, size=4)
    assert int(fg._dev_ptr_or_null(tok, True)) == 0       # the kernel does not read it in this launch
    assert int(fg._dev_ptr_or_null(None, False)) == 0     # an absent optional input, as before
    with pytest.raises(TypeError, match="pruned primal input"):
        fg._dev_ptr_or_null(tok, False)
    # every null site says when its input is unread (two arguments), so none can pass a pruned input unasked
    calls = [n for n in ast.walk(ast.parse(Path(fg.__file__).read_text(encoding="utf-8")))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_dev_ptr_or_null"]
    assert len(calls) >= 9
    assert all(len(c.args) == 2 for c in calls), [c.lineno for c in calls if len(c.args) != 2]
    assert not hasattr(tok, "ptr") and not hasattr(tok, "device")   # an identity is never taken for a pointer


def test_a_row_missing_an_input_the_reverse_reads_stops_with_the_kernel_name(patched_mods, monkeypatch):
    """Remove one index from one row: the reverse that reads that input stops, naming the kernel and the inputs it
    was handed as identity only, instead of running on a token or a null pointer."""
    eng, fg = patched_mods
    monkeypatch.setattr(eng, "cp", _CpuCupyShim)
    monkeypatch.setattr(fg, "cp", _CpuCupyShim)
    kname = "divergence_damping_f32"
    assert fg.PRIMAL_READ_INDICES[kname] == frozenset({0, 1, 2})
    monkeypatch.setitem(fg.PRIMAL_READ_INDICES, kname, frozenset({1, 2}))   # the row loses input 0

    def reverse_reading_input_0(kname_, kargs, cots, add_grad_fn, grad_view_fn, **kw):
        fg._req_f32(kargs[0], 1, "input 0", 0)   # what a reverse does with an input it reads
        return True

    monkeypatch.setattr(fg, "dispatch_fast_gather_bwd", reverse_reading_input_0)
    a = _arr(np.arange(8, dtype=np.float32))
    b = _arr(np.arange(8, dtype=np.float32) + 1.0)
    c = _arr(np.arange(8, dtype=np.float32) + 2.0)
    out = _arr(np.zeros(8, dtype=np.float32))
    e = eng.NativeCompiledAdjointEngine(registry={kname: _DummyEntry(active_in=(0, 1, 2), active_out=(3,))},
                                        use_fast_gather=True, offload_intermediates=True, allow_multi_rank=True,
                                        dead_tape_prune=True, mesh_cache=_FakeMeshCache())
    try:
        e.protect_state({"a": a, "b": b, "c": c})
        e.active = True
        e.record_cuda_launch(lambda g, b_, args, **kw: None, kname, (1,), (1,), (a, b, c, out), {})
        e.active = False
        assert e.pruned_inputs == 2   # input 0, and the output (its reverse reads only the output's gradient)
        monkeypatch.setattr(e, "take_and_zero_grad", lambda tok: _arr(np.ones(8, dtype=np.float32)))
        with pytest.raises(RuntimeError, match=rf"{kname}: its reverse read a primal input .*\[0, 3\]"):
            e.reverse_all()
    finally:
        e._offload_ops.clear()
        e.close()
