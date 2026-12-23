#!/usr/bin/env python3
"""Binomial prognostic checkpoints and a one-step HBM-first compiled gather tape.

Part of WOOF-RDA's compiled-adjoint 4D-Var.
Includes:
  - Optimal Revolve binomial checkpointing (_CheckpointWindow)
  - 100% HBM-resident single-step tape (HbmFirstCompiledAdjointEngine, strict_hbm=True)
  - Strided-view snapshot safety (contiguous check before a subview is reused)
  - Blackwell tuned B300 (sm_103) / RTX 5090 (sm_120) FP32 guard notice
"""
from __future__ import annotations

import inspect
import os
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fast_gather
from woof_rda.hostmem import HOST_CHECK_EVERY_BYTES, host_bytes_left, host_room_problem
try:
    from woof.hex.ad.compiled.engine import LINEAR_NO_PRIMAL_KERNELS
except ImportError:
    LINEAR_NO_PRIMAL_KERNELS = frozenset()
from woof.hex.ad.compiled.engine import (
    NOOP_KERNELS,
    NativeCompiledAdjointEngine,
    _BufToken,
    _DiskSnap,
    _FWD_BRANCH_OUT_INDICES,
)

# _BufToken is a memory-free identity token passed through dispatch_fast_gather_bwd -> dg.buf(),
# which checks `int(gv.device.id) == int(arr.device.id)` to allow zero-copy direct gradient reuse.
if not hasattr(_BufToken, "device"):
    _BufToken.device = property(lambda self: cp.cuda.Device())

try:
    from woof.hex.ad.compiled.engine import _gather_kernels
except ImportError:
    _gather_kernels = None

try:
    from woof.hex.ad.compiled.engine import canonical_kernel
except ImportError:
    def canonical_kernel(name: str) -> str:
        return name


_FG_BWD_PARAMS: frozenset[str] | None = None


def _fast_gather_bwd_params() -> frozenset[str]:
    """Cache accepted keyword parameters of ``fast_gather.dispatch_fast_gather_bwd``."""
    global _FG_BWD_PARAMS
    if _FG_BWD_PARAMS is None:
        try:
            sig = inspect.signature(fast_gather.dispatch_fast_gather_bwd)
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            _FG_BWD_PARAMS = (
                frozenset({"grad_dtype", "ptr_rows", "primal_precision", "assume_geometry_static"})
                if has_varkw
                else frozenset(sig.parameters.keys())
            )
        except Exception:
            _FG_BWD_PARAMS = frozenset()
    return _FG_BWD_PARAMS


State = dict[str, Any]
Advance = Callable[[int, State], State]

LOW_FP64_SM_ARCHS = frozenset({(10, 3), (12, 0)})  # sm_103 (B300), sm_120 (RTX 5090): 1/64 FP64:FP32
_CUDA_DEV_ATTR_SINGLE_TO_DOUBLE_PERF_RATIO = 87


def detect_gpu_fp64_profile(device_id: int | None = None) -> tuple[tuple[int, int] | None, int | None]:
    """Return ((cc_major, cc_minor), fp32_to_fp64_perf_ratio) for the active CUDA device."""
    try:
        dev = cp.cuda.Device() if device_id is None else cp.cuda.Device(device_id)
        cc_str = str(dev.compute_capability)
        if len(cc_str) >= 2:
            major, minor = int(cc_str[:-1]), int(cc_str[-1])
            cc: tuple[int, int] | None = (major, minor)
        else:
            cc = None
        try:
            ratio = int(cp.cuda.runtime.deviceGetAttribute(
                _CUDA_DEV_ATTR_SINGLE_TO_DOUBLE_PERF_RATIO, dev.id
            ))
        except Exception:
            ratio = 64 if cc in LOW_FP64_SM_ARCHS else None
        return cc, ratio
    except Exception:
        return None, None


def check_low_fp64_arch_guard(
    precision: str,
    *,
    grad_precision: str | None = None,
    enforce_fp32_on_low_fp64: bool = False,
    device_id: int | None = None,
) -> tuple[tuple[int, int] | None, int | None]:
    """Emit an explicit FP32 guard notice on sm_103 (B300) / sm_120 (RTX 5090 / RTX PRO 6000) when FP64 is active."""
    cc, ratio = detect_gpu_fp64_profile(device_id=device_id)
    is_low_fp64 = (cc in LOW_FP64_SM_ARCHS) or (ratio is not None and ratio >= 32)
    prec_l = str(precision).lower()
    gprec_l = str(grad_precision).lower() if grad_precision is not None else None
    if is_low_fp64 and prec_l in ("f64", "fp64", "float64"):
        sm_label = f"sm_{cc[0]}{cc[1]}" if cc is not None else "unknown-sm"
        ratio_label = f"1/{ratio}" if ratio else "1/64"
        msg = (
            f"[WOOF-RDA FP32 GUARD] Active GPU {sm_label} executes FP64 at {ratio_label} FP32 throughput "
            f"(32x slower FP64 than B200 sm_100). HbmFirstCompiledAdjointEngine was instantiated with "
            f"precision='{precision}'. For production 4D-Var/AD runs on sm_103/sm_120, switch to "
            f"precision='f32' (--prec f32, --ad-grad-prec f32/auto, FP32 fast-gather AD kernels, wengert_hits==0); "
            f"retain 'f64' only for isolated TL/AD dot-product verification."
        )
        if enforce_fp32_on_low_fp64:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        print(msg, file=sys.stderr, flush=True)
    elif is_low_fp64 and gprec_l in ("f64", "fp64", "float64"):
        sm_label = f"sm_{cc[0]}{cc[1]}" if cc is not None else "unknown-sm"
        ratio_label = f"1/{ratio}" if ratio else "1/64"
        msg = (
            f"[WOOF-RDA FP32 GUARD] Active GPU {sm_label} executes FP64 at {ratio_label} FP32 throughput, "
            f"but grad_precision='{grad_precision}' is active with precision='{precision}'. "
            f"Pass grad_precision='f32' (or --ad-grad-prec auto) to run fast-gather AD kernels in pure FP32."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        print(msg, file=sys.stderr, flush=True)
    return cc, ratio


def _binomial_stride(length: int, free_slots: int) -> int:
    """Length of the left interval with its left endpoint already stored."""
    if free_slots == 0:
        return length - 1
    slots = free_slots + 1
    reps = 1
    while comb(slots + reps, slots) < length:
        reps += 1
    if reps == 1:
        return 1
    left_hi = comb(slots + reps - 1, slots)
    right_lo = comb(slots + reps - 2, slots - 1)
    return max(1, min(length - 1, left_hi, length - right_lo))


def outside_beside_others(whole: int, others: int, total: int, budget: int) -> int:
    """Memory outside the pool that is this program's, raised where the others leave less of the card than the budget."""
    return max(0, whole - others) + (max(0, others + budget - total) if budget > 0 else 0)


def pool_room(budget: int, outside: int, stack: int) -> int:
    """What CuPy's pool may hold, in use and freed together, beside what is outside it and the kernel stack to come."""
    return max(0, int(budget) - int(outside) - int(stack))


class BudgetPool:
    """CuPy's default pool held to a limit that yields only to memory in use.

    At its limit the pool gives its freed blocks back to the driver and asks again; a request that does not fit even
    then is needed now, so the limit is raised for it (``raised`` counts these, ``over`` is the most it went past the
    room) instead of ending the analysis.

    THE BREAKAGE THIS PREVENTS: the budget was asked only before a snapshot was placed and at a few points between, and
    the pool grew freely elsewhere. With --max-vram-gib 14 beside a live forecast the process held 15,742 MiB
    (22 Dec 2026), memory the forecast may need."""

    STEP = 128 << 20

    def __init__(self) -> None:
        self.pool = cp.get_default_memory_pool()
        self.room = 0
        self.raised = 0
        self.over = 0

    def hold(self, room: int) -> None:
        """At most ``room`` bytes from here on (0: no limit); freed blocks past it go back now."""
        self.room = int(room)
        if self.room <= 0:
            self.pool.set_limit(size=0)
            return
        if self.pool.total_bytes() > self.room:
            self.pool.free_all_blocks()
        self.pool.set_limit(size=max(self.room, int(self.pool.total_bytes())))

    def malloc(self, size: int) -> Any:
        try:
            return self.pool.malloc(size)
        except cp.cuda.memory.OutOfMemoryError:
            if self.pool.get_limit() == 0:
                raise
            self.pool.set_limit(size=0)
            try:
                mem = self.pool.malloc(size)
            finally:
                total = int(self.pool.total_bytes())
                self.pool.set_limit(size=max(self.room, total + self.STEP))
            self.raised += 1
            self.over = max(self.over, total - self.room)
            return mem


_NVML: dict[str, Any] = {}


def card_bytes_of_this_process() -> int | None:
    """This process's memory on the current card as the driver counts it (NVML), or None when it does not tell. A question
    that failed is asked again: the next time where the driver has answered before, after 5 s where it never has."""
    if not _NVML.get("told") and time.monotonic() < _NVML.get("again", 0.0):
        return None
    import ctypes

    class Entry(ctypes.Structure):
        _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gi", ctypes.c_uint), ("ci", ctypes.c_uint)]

    try:
        lib = _NVML.get("lib")
        if lib is None:                                  # opened once; the driver closes it with the process
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() != 0:
                raise OSError("NVML does not start")
            _NVML["lib"] = lib
        bus = str(cp.cuda.Device().pci_bus_id).encode()
        card = _NVML.get(bus)
        if card is None:
            card = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByPciBusId_v2(bus, ctypes.byref(card)) != 0:
                raise OSError("NVML does not know this card")
            _NVML[bus] = card
        n = ctypes.c_uint(256)
        rows = (Entry * 256)()
        if lib.nvmlDeviceGetComputeRunningProcesses_v3(card, ctypes.byref(n), rows) != 0:
            raise OSError("NVML does not list this card's programs")
        mine = [int(r.used) for r in rows[: n.value] if r.pid == os.getpid()]
        if not mine or not 0 < mine[0] < 1 << 62:        # not listed (a container), or all ones: the driver does not say
            raise OSError("NVML does not count this process")
        _NVML["told"] = True
        return mine[0]
    except (OSError, AttributeError) as exc:
        _NVML["why"] = str(exc)
        _NVML["again"] = time.monotonic() + 5.0
        return None


class _CheckpointWindow:
    """One slot's nonlinear trajectory. Every state returned by advance is detached.

    The caller owns the driver, its halo synchronization, and one taped step.
    clone makes a stable, detached boundary checkpoint. advance and the TL/AD
    callbacks treat their input as read-only. Reversing consumes checkpoints
    above X0, and a second reverse regenerates them within the same capacity.
    """

    def __init__(self, initial: State, steps: int, slots: int, advance: Advance,
                 clone: Callable[[State], State]) -> None:
        if steps < 1 or slots < 1:
            raise ValueError("steps and checkpoint slots must be positive")
        self.steps = steps
        self.slots = min(steps, slots)
        self._clone = clone
        self._states = {0: clone(initial)}
        self.state_bytes = sum(int(getattr(a, "nbytes", 0)) for a in self._states[0].values())
        self.reverse_replay_steps = 0

        # Save the right-hand spine of the binomial tree during SET_TRAJ.
        planned = [0]
        while len(planned) < self.slots and planned[-1] < steps - 1:
            last = planned[-1]
            planned.append(last + _binomial_stride(steps - last, self.slots - len(planned)))
        self.checkpoint_steps = tuple(planned)
        self.checkpoint_count = len(planned)
        self.peak_checkpoint_count = self.checkpoint_count
        self.checkpoint_bytes = self.checkpoint_count * self.state_bytes
        inputs = set(planned[1:])
        state = self._states[0]
        for k in range(steps):
            state = advance(k, state)
            if k + 1 in inputs:
                self._states[k + 1] = clone(state)
        self.endpoint = state

    def forward_inputs(self, advance: Advance) -> Iterator[tuple[int, State]]:
        state = self._states[0]
        for k in range(self.steps):
            yield k, state
            if k + 1 < self.steps:
                state = self._states[k + 1] if k + 1 in self._states else advance(k, state)

    def forward_dx(self, initial_dx: State,
                   tl_step: Callable[[int, State, State], tuple[State, State]]) -> State:
        # Restore the SET_TRAJ bank during a later inner iteration's tangent-linear pass.
        # Its forward launches already compute these primal outputs.
        planned = set(self.checkpoint_steps)
        for k in self._states.keys() - planned:
            del self._states[k]
        state = self._states[0]
        dx = initial_dx
        for k in range(self.steps):
            state, dx = tl_step(k, self._states.get(k, state), dx)
            if k + 1 in planned and k + 1 not in self._states:
                self._states[k + 1] = self._clone(state)
        return dx

    def reverse_inputs(self, advance: Advance) -> Iterator[tuple[int, State]]:
        self.reverse_replay_steps = 0
        for target in reversed(range(self.steps)):
            cursor = max(k for k in self._states if k <= target)
            state = self._states[cursor]
            while cursor < target:
                free = self.slots - len(self._states)
                end = cursor + _binomial_stride(target + 1 - cursor, free)
                for k in range(cursor, end):
                    state = advance(k, state)
                    self.reverse_replay_steps += 1
                cursor = end
                if cursor < target:
                    self._states[cursor] = self._clone(state)
                    self.peak_checkpoint_count = max(self.peak_checkpoint_count, len(self._states))
            yield target, state
            if target and self.slots < self.steps:
                self._states.pop(target, None)
            del state


_ARENA_PACK_CU = r"""
// Pure FP32 / bit-exact BF16 / U16[0,1] / 2-bit-sign HBM arena pack/unpack kernels (0 .f64 PTX, sm_120/sm_103 safe).
extern "C" __global__ void arena_f32_to_bf16(
    const long long n, const float* __restrict__ src, unsigned short* __restrict__ dst)
{
    long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (; i < n; i += stride) {
        unsigned int u = __float_as_uint(src[i]);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = (unsigned short)0x7FC0u;
        } else {
            unsigned int rb = ((u >> 16) & 1u) + 0x7FFFu;
            dst[i] = (unsigned short)((u + rb) >> 16);
        }
    }
}

extern "C" __global__ void arena_bf16_to_f32(
    const long long n, const unsigned short* __restrict__ src, float* __restrict__ dst)
{
    long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (; i < n; i += stride) {
        unsigned int u = ((unsigned int)src[i]) << 16;
        dst[i] = __uint_as_float(u);
    }
}

extern "C" __global__ void arena_f32_to_u16_unit(
    const long long n, const float* __restrict__ src, unsigned short* __restrict__ dst)
{
    long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (; i < n; i += stride) {
        float v = fminf(1.0f, fmaxf(0.0f, src[i]));
        dst[i] = (unsigned short)__float2uint_rn(v * 65535.0f);
    }
}

extern "C" __global__ void arena_u16_unit_to_f32(
    const long long n, const unsigned short* __restrict__ src, float* __restrict__ dst)
{
    long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (; i < n; i += stride) {
        dst[i] = (float)src[i] * (1.0f / 65535.0f);
    }
}

extern "C" __global__ void arena_f32_to_sign2(
    const long long n, const float* __restrict__ src, unsigned char* __restrict__ dst)
{
    long long nb = (n + 3ll) >> 2;
    long long b = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (; b < nb; b += stride) {
        long long base = b << 2;
        unsigned char packed = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            long long idx = base + j;
            if (idx < n) {
                float v = src[idx];
                unsigned char code = (v > 0.0f) ? 1u : ((v < 0.0f) ? 2u : 0u);
                packed |= (unsigned char)(code << (2 * j));
            }
        }
        dst[b] = packed;
    }
}

extern "C" __global__ void arena_sign2_to_f32(
    const long long n, const unsigned char* __restrict__ src, float* __restrict__ dst)
{
    long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (; i < n; i += stride) {
        unsigned char byte = src[i >> 2];
        unsigned char code = (byte >> (2 * (int)(i & 3ll))) & 3u;
        dst[i] = (code == 1u) ? 1.0f : ((code == 2u) ? -1.0f : 0.0f);
    }
}
"""

_ARENA_PACK_MOD: dict[int, cp.RawModule] = {}
_ARENA_PACK_FNS: dict[tuple[int, str], Any] = {}


def _arena_pack_fn(name: str):
    dev_id = int(cp.cuda.Device().id)
    key = (dev_id, name)
    fn = _ARENA_PACK_FNS.get(key)
    if fn is None:
        mod = _ARENA_PACK_MOD.get(dev_id)
        if mod is None:
            mod = cp.RawModule(code=_ARENA_PACK_CU, options=("--std=c++17",), backend="nvrtc")
            _ARENA_PACK_MOD[dev_id] = mod
        fn = mod.get_function(name)
        _ARENA_PACK_FNS[key] = fn
    return fn


def _arena_grid(n: int, block: int = 256) -> tuple[tuple[int], tuple[int]]:
    blocks = max(1, min(65535, (int(n) + block - 1) // block))
    return (blocks,), (block,)


@dataclass(slots=True)
class _HbmSnap:
    arr: cp.ndarray
    shape: tuple[int, ...]
    token: _BufToken
    flat_root: bool
    mode: str = "f32"
    orig_dtype: Any = None


_ArenaSnap = _HbmSnap


_AS_STORED = [0]


class tape_as_stored:
    """Inside it, a step is taped as stored, every word copied (tape_dedup_on and tape_recompute_on are False): a
    measuring run inside it sizes the tape a step keeps without its words taped once and its outputs recomputed."""

    def __enter__(self) -> "tape_as_stored":
        _AS_STORED[0] += 1
        return self

    def __exit__(self, *exc: Any) -> None:
        _AS_STORED[0] -= 1


def tape_dedup_on() -> bool:
    """Snapshots of words the tape already holds are taken once (exact: the tape keeps the same words). On unless
    WOOF_RDA_TAPE_DEDUP or WOOF_RDA_DYN_EXACT is 0, or inside tape_as_stored. Read at each use."""
    if _AS_STORED[0]:
        return False
    for name in ("WOOF_RDA_DYN_EXACT", "WOOF_RDA_TAPE_DEDUP"):
        if str(os.environ.get(name, "1")).strip().lower() in ("0", "false", "no", "off", ""):
            return False
    return True


def zero_snapshot(tok: _BufToken) -> _HbmSnap:
    """The snapshot of a float32 buffer the step has just set to zero everywhere: no copy; the reverse gets zeros."""
    return _HbmSnap(None, tok.shape, tok, True, mode="zero", orig_dtype=tok.dtype)


def _slice_key(tok: _BufToken) -> tuple:
    return (tok.elem_off, tok.shape, tok.strides, str(tok.dtype))


def tape_recompute_on() -> bool:
    """Outputs of the launches a step's reverse can run again are kept as their recipe, not copied (exact: the same
    kernel on the same words gives the same words). On unless WOOF_RDA_TAPE_RECOMPUTE or WOOF_RDA_DYN_EXACT is 0."""
    return tape_dedup_on() and str(os.environ.get("WOOF_RDA_TAPE_RECOMPUTE", "1")).strip().lower() not in (
        "0", "false", "no", "off", "")


class _Recompute:
    """A forward launch the reverse runs again to have its outputs' words back: its kernel and launch shape, and its
    arguments with each array argument a snapshot of the words it read (fresh: the outputs, made at the run, an output
    written in place starting from a copy of its input words). Run once; its outputs are kept while a snapshot of
    them is."""

    __slots__ = ("fn", "grid", "block", "kwargs", "args", "fresh", "done")

    def __init__(self, fn: Any, grid: Any, block: Any, kwargs: dict, args: list, fresh: dict) -> None:
        self.fn, self.grid, self.block, self.kwargs, self.args, self.fresh = fn, grid, block, kwargs, args, fresh
        self.done: dict | None = None

    def outputs(self, eng: "HbmFirstCompiledAdjointEngine") -> dict:
        if self.done is None:
            call: list = []
            for j, a in enumerate(self.args):
                f = self.fresh.get(j)
                if f is not None:
                    shape, dtype, base = f
                    call.append(cp.empty(shape, dtype=dtype) if base is None else eng.snapshot_words(base).copy())
                else:
                    call.append(eng.snapshot_words(a))
            self.fn(self.grid, self.block, tuple(call), **self.kwargs)
            self.done = {j: call[j] for j in self.fresh}
            self.args = self.fresh = None     # the inputs' snapshots go with the last reference to them
        return self.done


class _RecomputedSnap:
    """The snapshot of a buffer's words that a _Recompute gives back (argument j of its launch)."""

    __slots__ = ("rc", "j", "token", "shape")
    mode = "recompute"
    flat_root = True

    def __init__(self, rc: _Recompute, j: int, token: _BufToken) -> None:
        self.rc, self.j, self.token, self.shape = rc, j, token, token.shape

    def words(self, eng: "HbmFirstCompiledAdjointEngine") -> cp.ndarray:
        root = self.rc.outputs(eng)[self.j]
        t = self.token
        if t.elem_off == 0 and t.size == root.size and tuple(t.shape) == tuple(root.shape):
            return root
        return cp.ndarray(t.shape, dtype=t.dtype, memptr=root.data + t.elem_off * root.itemsize, strides=t.strides)


class _SnapCache(dict):
    """The snapshot cache (buffer -> snapshot of its current words), and which buffers hold the same words as each
    other: a copy and its source while neither has been written since (record_copy_edge). Every write of a buffer pops
    it here, and so ends its pairings."""

    def __init__(self) -> None:
        super().__init__()
        self.twins: dict[int, set[int]] = {}

    def _untwin(self, bid: int) -> None:
        for p in self.twins.pop(bid, ()):
            ps = self.twins.get(p)
            if ps is not None:
                ps.discard(bid)
                if not ps:
                    del self.twins[p]

    def pop(self, bid: Any, *default: Any) -> Any:
        self._untwin(bid)
        return super().pop(bid, *default)

    def __delitem__(self, bid: Any) -> None:
        self._untwin(bid)
        super().__delitem__(bid)

    def clear(self) -> None:
        self.twins.clear()
        super().clear()

    def twin(self, a: int, b: int) -> None:
        if a != b:
            self.twins.setdefault(a, set()).add(b)
            self.twins.setdefault(b, set()).add(a)


class _SliceSnaps:
    """Snapshots of several parts of one buffer at its current words (one per part), in place of the one part the
    cache held. THE BREAKAGE THIS PREVENTS: the cache kept the first part of a buffer it was asked for; every other part
    (one tracer of the scalars, say) was copied to the tape again each time an operation read it, though unchanged."""

    __slots__ = ("by_key",)

    def __init__(self, *snaps: _HbmSnap) -> None:
        self.by_key = {_slice_key(sn.token): sn for sn in snaps}

    def get(self, tok: _BufToken, mode: str) -> Any:
        sn = self.by_key.get(_slice_key(tok))
        if sn is None:
            return None
        m = getattr(sn, "mode", "f32")
        return sn if (m == mode or (m == "f32" and mode in ("bf16", "u16_unit"))) else None


#: Card memory left free beside the tape arena past the step scratch and the unpack scratch: the driver's rounding of
#: its local-memory reservation (2 MiB pages), cuBLAS and cuFFT work space, allocator slack.
ARENA_MARGIN_BYTES = 1 << 30
#: A tape arena smaller than this is not made; the tape then goes to the pool and host memory, as below the threshold.
ARENA_MIN_BYTES = 1 << 30


def local_memory_bytes(frame_bytes: int, sms: int, threads_per_sm: int) -> int:
    """Card memory the driver reserves for a per-thread stack of frame_bytes: one frame for each thread the card can
    hold at once. Measured on an RTX 5070 Ti (70 SMs x 1,536 threads, 17 Dec 2026): a stack limit of 32,768 bytes took
    3,412,066,304 bytes more than the default 1,024, and the first launch of TEMPO's rain-sedimentation reverse (a
    19,952-byte frame) 2,036,334,592 more; (frame - 1,024) x threads is within 0.1 % of both."""
    return max(0, int(frame_bytes)) * int(sms) * int(threads_per_sm)


def budget_on_card(budget: int, card_total: int) -> int:
    """The card budget the engine holds to: the one given, or the card when the budget is larger (0: none given).

    THE BREAKAGE THIS PREVENTS: a budget above the card (--max-vram-gib 64 for two ranks of the 120 km globe on one
    16 GB card, home check of 17 Dec 2026) let the tape fill the card, since every snapshot was within the budget; the
    TEMPO reverse then could not take its kernel stack and ran out of memory at its launch."""
    b, c = int(budget), int(card_total)
    return c if (b > c > 0) else b


#: The arena keeps this much more than the physics reverse's measured need: what a step's need varied by from step to
#: step (0.5 to 3 % on the 120 km globe, 18 Dec 2026) and the pool's fragmentation.
PHYSICS_REVERSE_HEADROOM = 1.15


def plan_tape_arena(*, asked: int, budget: int, card_total: int, card_free: int, pool_cached: int,
                    step_scratch: int, unpack: int, stack_still_needed: int = 0, card_ranks: int = 1,
                    other_rank_need: int = 0, margin: int = ARENA_MARGIN_BYTES,
                    min_bytes: int = ARENA_MIN_BYTES, physics_reverse: int = 0) -> int:
    """Bytes of the tape arena: what was asked for, cut to what both the budget and the card leave free.

    Counted as taken: everything on the card now (the pool in use; outside the pool the CUDA context, compiled modules
    and the per-thread stack already reserved for the reverse's largest kernel), the step's scratch above the tape, the
    unpack scratch, the part of that stack the driver has not reserved yet (stack_still_needed), and a margin. With
    card_ranks > 1 (ranks of the run sharing the card) the card also keeps other_rank_need for each other rank, which
    may not have taken its own yet. 0 when less than min_bytes would be left: no arena.

    THE BREAKAGE THIS PREVENTS: the arena took min(52, 0.65 x budget) GiB plus an unpack scratch of up to 4 GiB
    whatever was on the card already, so nothing was left for the step scratch or for the stack of TEMPO's reverse. On
    the 15 km globe (8 x 96 GB cards, 334,665 cells a rank) at --max-vram-gib 92 every rank, and at 84 three, ran out
    of card memory launching the rain-sedimentation reverse in the first adjoint, about 4 GiB short (17 Dec 2026).

    physics_reverse (1.2.9): the most the reverse's physics stage (TEMPO's above all) took above its entry, measured on
    the first reverse step; the arena waits for it (HbmFirstCompiledAdjointEngine.arena_waits_for_reverse_step).
    THE BREAKAGE THIS PREVENTS: the plan kept only the dynamics step's scratch (4.2 GiB per 100,000 cells). TEMPO's
    reverse takes 6.4 GiB per 100,000 cells at 55 levels (120 km globe at dt 90 s, 18 Dec 2026), 21.3 GiB at the 15 km
    globe's 334,665 cells a rank, and the live state grows by 1.1 GiB per 100,000 cells after the first reverse step
    (the dynamics reverse's tables): at 94 GiB a 52 GiB arena left 21.5 GiB, enough for the first step's TEMPO reverse
    and not the second's (1.2.8 release box).
    """
    in_use = int(card_total) - int(card_free) - int(pool_cached)
    cap = int(card_total) if int(budget) <= 0 else min(int(budget), int(card_total))
    # the dynamics step's scratch and the physics reverse never run at once: the larger of the two is kept
    work = max(int(step_scratch), int(PHYSICS_REVERSE_HEADROOM * int(physics_reverse)))
    keep = work + int(unpack) + int(stack_still_needed) + int(margin)
    by_budget = cap - in_use - keep
    by_card = int(card_free) + int(pool_cached) - keep - max(0, int(card_ranks) - 1) * int(other_rank_need)
    n = min(int(asked), by_budget, by_card)
    return n if n >= int(min_bytes) else 0


#: Kernels held under names ending so are tangent-linear ones, which a reverse never launches (TEMPO's stage-b tangent
#: has the largest frame of the twin, 34,688 bytes against 19,952 for the rain-sedimentation reverse; counted, the stack
#: kept for the reverse on a 96 GB card would be 9.3 GiB where it takes 5.4).
TANGENT_KERNEL_SUFFIX = "_tl"


def keeps_kernel_stack(card_ranks: int, arena_planned: bool) -> bool:
    """Whether the kernel stack reserved for the reverse stays reserved through the dynamics tape: for ranks sharing a
    card (given back, the other rank's tape could take its room) and wherever a tape arena is made, which is sized
    beside that stack.

    THE BREAKAGE THIS PREVENTS: a rank alone on its 96 GB card (the 15 km globe, eight ranks) sized its 52 GiB arena
    with the 5 GiB stack kept ("stack still to take 0.0"), gave the stack back during the dynamics tape, and could not
    take it again at the TEMPO reverse's launch: every rank out of card memory in the first adjoint (1.2.8 release box,
    18 Dec 2026, as on the 1.2.7 box)."""
    return int(card_ranks or 1) > 1 or bool(arena_planned)


def largest_local_frame(*roots: Any, depth: int = 4) -> int:
    """The largest per-thread local frame (bytes) among the compiled CuPy kernels that roots hold, directly or through
    woof's own objects and the dicts, lists and tuples they hold, depth levels down; tangent-linear kernels (held under
    names ending TANGENT_KERNEL_SUFFIX) left out."""
    best = 0
    seen: set[int] = set()
    todo = [(r, 0) for r in roots if r is not None]

    def _ours(v: Any) -> bool:
        return isinstance(v, (cp.RawKernel, dict, list, tuple)) or type(v).__module__.split(".")[0] in ("woof", "woof_rda")

    while todo:
        obj, d = todo.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, cp.RawKernel):
            try:
                best = max(best, int(obj.local_size_bytes))
            except Exception:
                pass
            continue
        if d >= depth:
            continue
        if isinstance(obj, dict):
            kids = list(obj.items())
        elif isinstance(obj, (list, tuple)):
            kids = [("", v) for v in obj]
        elif type(obj).__module__.split(".")[0] in ("woof", "woof_rda") and hasattr(obj, "__dict__"):
            kids = list(vars(obj).items())
        else:
            continue
        todo.extend((v, d + 1) for k, v in kids
                    if _ours(v) and not (isinstance(k, str) and k.endswith(TANGENT_KERNEL_SUFFIX)
                                         and isinstance(v, cp.RawKernel)))
    return best


class TapeWindowMismatch(RuntimeError):
    """A re-run of a step for one tape window did not repeat the run its windows were planned on (other operations, or
    other buffers in another order), so the cotangents handed between windows could reach the wrong buffers."""


#: What a snapshot outside the recorded window is: the operation that asked for it is not kept.
_TW_SKIPPED = object()


class TapeWindowStop(Exception):
    """Raised at the last operation of a window when the step need not run further: the operations after the window
    are not taped in this run, and the next run starts again from the step's saved start."""


class HbmFirstCompiledAdjointEngine(NativeCompiledAdjointEngine):
    """Use logical-buffer gathers with one HBM-resident reverse tape per step."""

    #: (lo, hi) while a step is run for one tape window: operations lo <= i < hi are recorded, the others only run.
    _tw: tuple[int, int] | None = None
    #: A measuring run (tape windows): every snapshot is sized as it would be taken, and nothing is kept.
    _tw_measure: bool = False
    #: Largest pool use seen while a window was recorded and reversed.
    _tw_peak: int = 0
    #: Card bytes kept free beside a snapshot for the step's later scratch; None: STEP_SCRATCH_GIB_PER_100K_CELLS.
    step_scratch_override_bytes: int | None = None
    #: Largest per-thread stack (bytes) of the kernels the reverse launches, set by the model (largest_local_frame).
    #: The driver reserves it before the tape arena is sized, so the arena leaves it room.
    local_frame_bytes: int = 0
    #: Ranks of the run on this card (two ranks on one card: 2): the arena keeps room for the others' own need.
    card_ranks: int = 1

    checkpoint_window = staticmethod(_CheckpointWindow)

    def __init__(self, *args: Any, hbm_cache_frac: float = 0.90,
                 strict_hbm: bool = False,
                 enforce_fp32_on_low_fp64: bool = False,
                 tape_arena_gib: float | None = None,
                 unpack_arena_gib: float = 4.0,
                 mixed_precision_tape: bool = False,
                 **kwargs: Any) -> None:
        if not 0 < hbm_cache_frac <= 1:
            raise ValueError("hbm_cache_frac must be in (0, 1]")
        if strict_hbm and (not kwargs.get("offload_intermediates") or kwargs.get("offload_dir")):
            raise ValueError("strict_hbm requires the slim gather tape and no offload directory")
        super().__init__(*args, **kwargs)
        self.gpu_sm_arch, self.gpu_fp32_to_fp64_ratio = check_low_fp64_arch_guard(
            getattr(self, "precision", kwargs.get("precision", "f64")),
            grad_precision=getattr(self, "grad_precision", kwargs.get("grad_precision", None)),
            enforce_fp32_on_low_fp64=enforce_fp32_on_low_fp64,
        )
        self.strict_hbm = strict_hbm
        self.mixed_precision_tape = bool(mixed_precision_tape)
        if not hasattr(self, "max_vram_bytes"):
            self.max_vram_bytes = kwargs.get("max_vram_bytes", 12 * 1024**3)
        self.max_vram_bytes = budget_on_card(int(self.max_vram_bytes), int(cp.cuda.runtime.memGetInfo()[1]))
        self._budget_check_counter = 0
        edges = kwargs.get("n_edges_on_cell")
        self._scratch_cells = int(edges.shape[0]) if edges is not None else 0   # sizes one step's scratch
        self.hbm_snap_cap_bytes: int = (
            int(self.max_vram_bytes * float(hbm_cache_frac))
            if (self.offload_intermediates and self.max_vram_bytes > 0)
            else 0
        )
        # Preallocated bump-pointer HBM tape arena + reusable reverse unpack scratch (0 per-step cudaMalloc/cudaFree!)
        max_vram_gib = float(self.max_vram_bytes) / float(1024 ** 3)
        env_arena = os.environ.get("WOOF_TAPE_ARENA_GIB", "").strip()
        if tape_arena_gib is not None:
            eff_arena_gib = max(0.0, float(tape_arena_gib))
        elif env_arena:
            eff_arena_gib = max(0.0, float(env_arena))
        elif self.offload_intermediates and max_vram_gib >= 64.0:
            eff_arena_gib = 36.0 if self.mixed_precision_tape else 52.0
            eff_arena_gib = min(eff_arena_gib, max(0.0, max_vram_gib * (0.55 if self.mixed_precision_tape else 0.65)))
        else:
            eff_arena_gib = 0.0
        eff_unpack_gib = min(max(0.0, float(unpack_arena_gib)), max(0.0, max_vram_gib * 0.12)) if eff_arena_gib > 0.0 else 0.0
        self._arena_bytes: int = int(eff_arena_gib * (1024 ** 3))
        #: The physics reverse's measured need (note_physics_reverse) and the reverse steps finished (note_reverse_step).
        #: The global driver's model sets arena_waits_for_reverse_step (tuned_compiled_model): the arena is
        #: then made only after one whole reverse step, so its plan sees that need and the live state the first step
        #: leaves (the dynamics reverse's tables). Off, the arena is made at its first use, as in 1.2.8.
        self.physics_reverse_bytes: int = 0
        self.reverse_steps_done: int = 0
        self.arena_waits_for_reverse_step: bool = False
        self._arena_buf: cp.ndarray | None = None
        self._arena_off: int = 0
        self._arena_peak_off: int = 0
        self._arena_alloc_failed: bool = False
        self._unpack_bytes: int = int(eff_unpack_gib * (1024 ** 3))
        self._unpack_buf: cp.ndarray | None = None
        self._unpack_off: int = 0
        self._host_val_by_bid = _SnapCache()
        self.hbm_snap_hits: int = 0
        self.hbm_snap_bytes_total: int = 0
        self.host_snap_spills: int = 0
        self.host_snap_bytes_total: int = 0
        self.arena_snap_hits: int = 0

    #: Card memory one reverse step's working arrays take above the last tape snapshot placed on the card, per 100,000
    #: cells at 59 levels: at 125,667 cells the recomputed dynamics step took 2.1 GiB and the microphysics reverse,
    #: which asks for 28 fields at once, 4.7 GiB (RTX 5090, 16 Dec 2026), rounded up.
    STEP_SCRATCH_GIB_PER_100K_CELLS = 4.2
    #: Placements between two readings of the card's memory outside CuPy's pool.
    OUTSIDE_REFRESH = 16

    def _outside_pool_bytes(self) -> int:
        """This program's card memory outside CuPy's default pool: the CUDA context, compiled modules and the driver's
        per-thread kernel stack (9.7 GiB on an RTX 5090 once the microphysics reverse has run). Never lowered."""
        n = getattr(self, "_outside_tick", 0)
        self._outside_tick = n + 1
        if n % self.OUTSIDE_REFRESH == 0:
            free, total = cp.cuda.runtime.memGetInfo()
            self._outside_bytes = max(getattr(self, "_outside_bytes", 0), self._outside_of(int(free), int(total)))
        return getattr(self, "_outside_bytes", 0)

    def _outside_of(self, free: int, total: int) -> int:
        """What the budget must leave out, from one reading of the card.

        THE BREAKAGE THIS PREVENTS: other programs' memory was counted as this program's. Beside a program that held
        15 GiB of a 32 GB card, a run with a budget of 14 GiB planned with -5.8 GiB of room, cut every step's tape into
        8 windows and took 683 s in place of 228 s (22 Dec 2026). The driver tells which part is this process's; where
        it cannot (a container with process numbers of its own) or where several ranks share the card, everything
        counts as before.  The question takes some milliseconds, so the others' share is kept, and asked for again when
        it is 5 s old or when this program would seem to have grown or shrunk. Only growth was looked at before: beside
        a program that gave 1.6 GiB back, this one's memory outside the pool read as nothing for up to 5 s, and the
        process went 1.6 GiB over its budget (two 4D-Vars on one 96 GB card, 22 Dec 2026)."""
        whole = total - free - int(cp.get_default_memory_pool().total_bytes())
        if int(self.card_ranks or 1) > 1:
            return max(0, whole)
        others, asked = getattr(self, "_others_bytes", (None, 0.0))
        now = time.monotonic()
        if others is None or now - asked > 5.0 or abs(whole - others - getattr(self, "_own_outside", 0)) > (64 << 20):
            mine = card_bytes_of_this_process()
            if mine is None and others is None:
                self._others_bytes = (None, 0.0)
                return max(0, whole)
            if mine is not None:            # else the last answer stands, and the next reading asks again
                others = max(0, total - free - mine)
                self._others_bytes = (others, now)
                self._own_outside = whole - others
        return outside_beside_others(whole, others, total, int(self.max_vram_bytes or 0))

    def _step_scratch_bytes(self) -> int:
        if self.step_scratch_override_bytes is not None:
            return int(self.step_scratch_override_bytes)
        n = int(getattr(self, "_scratch_cells", 0) or 0)
        return int(self.STEP_SCRATCH_GIB_PER_100K_CELLS * (n / 1.0e5) * (1024 ** 3))

    #: Per-thread stack the driver is set back to before a step's tape is recorded (CUDA's own default).
    LOCAL_MEMORY_STACK_BYTES = 1024

    # the arena's measured plan (see __init__); class defaults for engines made without it
    physics_reverse_bytes = 0
    reverse_steps_done = 0
    arena_waits_for_reverse_step = False

    def keeps_local_memory(self) -> bool:
        """keeps_kernel_stack for this engine: ranks on its card, and whether it has made or will make a tape arena."""
        planned = self._arena_buf is not None or (int(self._arena_bytes) > 0 and not self._arena_alloc_failed)
        return keeps_kernel_stack(int(self.card_ranks or 1), planned)

    def release_local_memory(self) -> int:
        """Give back the local memory the driver keeps for the largest per-thread stack any kernel has asked for, and
        let the tape budget use the room. Returns the bytes given back.

        THE BREAKAGE THIS PREVENTS: the microphysics reverse keeps its columns in per-thread arrays, and the driver
        reserves that much for every thread the card can hold and keeps it for the rest of the process: 9.7 GiB of a
        32 GB card outside CuPy's pool. The dynamics tape recorded after it then had a few GiB left, and the rest of
        it went to host memory and back each step (247,139 snapshots in one storm stage at 129,042 cells). The
        driver grows the reservation again when the next such kernel starts (``make_room_for_local_memory``).
        """
        rt = cp.cuda.runtime
        lim = getattr(rt, "cudaLimitStackSize", 0)
        cur = int(rt.deviceGetLimit(lim))
        if cur <= self.LOCAL_MEMORY_STACK_BYTES:
            self.hold_to_budget(0)      # no stack was taken: the room kept for one is the pool's again
            return 0
        free0, _ = rt.memGetInfo()
        rt.deviceSetLimit(lim, self.LOCAL_MEMORY_STACK_BYTES)
        free1, total = rt.memGetInfo()
        given = max(0, int(free1) - int(free0))
        self._local_memory_bytes = max(int(getattr(self, "_local_memory_bytes", 0)), given)
        self.local_memory_releases = int(getattr(self, "local_memory_releases", 0)) + 1
        # the budget's reading of memory outside the pool is taken again, and holds from here until the next release
        self._outside_bytes = self._outside_of(int(free1), int(total))
        self._outside_tick = 1
        self.hold_to_budget(0)
        return given

    def hold_to_budget(self, stack: int) -> None:
        """Hold the pool to what the budget leaves beside a fresh reading of the memory outside it and ``stack``, the
        part of the kernel stack the driver has still to reserve. Ranks that share a card, whose memory the reading does
        not tell apart, are left as they are.

        No limit either where the driver does not say whose memory it is (a container with process numbers of its own):
        the reading may hold another program's memory. THE BREAKAGE THIS PREVENTS: held to a room far too small, the pool
        gave its blocks back at every request (5,720 times in seven gradients), and a gradient took 54 to 128 s
        (22 Dec 2026)."""
        if int(self.max_vram_bytes or 0) <= 0 or int(self.card_ranks or 1) > 1:
            return
        free, total = cp.cuda.runtime.memGetInfo()
        outside = self._outside_of(int(free), int(total))
        if getattr(self, "_others_bytes", (None, 0.0))[0] is None:      # what _outside_of was told, asked every 5 s
            self.release_budget_pool()
            if not getattr(self, "_unheld_said", False):
                self._unheld_said = True
                print("[woof-rda] the card budget (--max-vram-gib) is not held on this machine: the driver does not say how "
                      f"much of the card is this run's own ({_NVML.get('why', 'no answer')}). The run may take more than "
                      "its budget", flush=True)
            return
        if getattr(self, "_unheld_said", False):
            self._unheld_said = False
            print("[woof-rda] the driver answers now: the card budget is held from here on", flush=True)
        keeper = getattr(self, "_budget_pool", None)
        if keeper is None:
            keeper = self._budget_pool = BudgetPool()
            cp.cuda.set_allocator(keeper.malloc)
        keeper.hold(max(1, pool_room(self.max_vram_bytes, outside, stack)))

    def release_budget_pool(self) -> None:
        """The pool without a limit again, for whatever runs after this engine."""
        keeper = self.__dict__.pop("_budget_pool", None)
        if keeper is not None:
            keeper.hold(0)
            cp.cuda.set_allocator(keeper.pool.malloc)

    def _card_threads(self) -> tuple[int, int]:
        got = getattr(self, "_sms_tpsm", None)
        if got is None:
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            got = self._sms_tpsm = (int(props["multiProcessorCount"]), int(props["maxThreadsPerMultiProcessor"]))
        return got

    def make_room_for_local_memory(self) -> None:
        """Before a kernel that asks the driver for the local memory released above: return the pool's cached blocks
        when the card could not hold that reservation beside them. With the reverse's largest frame known
        (local_frame_bytes) the reservation still to come is reckoned from it and the stack limit in force, so this
        holds on the first adjoint too, before any release has measured it."""
        need = int(getattr(self, "_local_memory_bytes", 0))
        frame = int(getattr(self, "local_frame_bytes", 0) or 0)
        if frame > 0:
            rt = cp.cuda.runtime
            cur = int(rt.deviceGetLimit(getattr(rt, "cudaLimitStackSize", 0)))
            need = local_memory_bytes(max(0, frame - cur), *self._card_threads())
        self.hold_to_budget(max(0, need))
        if need <= 0:
            return
        free, _ = cp.cuda.runtime.memGetInfo()
        if int(free) < need + (512 << 20):
            cp.get_default_memory_pool().free_all_blocks()

    # ---- Tape windows: one step's tape recorded and reversed in pieces ----------------------------------------------
    # THE BREAKAGE THIS PREVENTS: one dynamics step's tape at 129,042 cells did not fit beside the model on a 32 GB card;
    # what did not fit went to host memory and back, and the reverse sweep took 60 s against 6 s for the forward (32 GB
    # card, 16 Dec 2026). With windows the step is run once per window, from the last window to the first. Each run records
    # only its window's operations; the others run and are followed (which buffers they write) but keep nothing. After
    # a window is reversed, the cotangents of the buffers the step had already seen when the window began are handed to
    # the run of the window before it. A buffer is known across runs by the order in which the step first saw it, which
    # a deterministic step repeats; every run checks that it did. Same operations reversed in the same order on the same
    # values: the same arithmetic as one tape.

    def tape_window_begin(self, lo: int, hi: int, *, stop_at_hi: bool = False, measure: bool = False) -> None:
        """The next taped run of the step records operations lo <= i < hi only. With stop_at_hi the run stops with
        TapeWindowStop once operation hi - 1 has been launched and recorded. With measure the run keeps nothing: each
        snapshot is sized as the record would take it (the same reuse of earlier snapshots), so the step's tape is known
        per operation before any of it is placed."""
        self._tw = (int(lo), int(hi))
        self._tw_stop = bool(stop_at_hi)
        self._tw_measure = bool(measure)
        self._tw_peak = int(cp.get_default_memory_pool().used_bytes())
        self._tw_ops = 0
        self._tw_sight: dict[int, tuple[int, int]] = {}     # bid -> (order first seen, operation index then)
        self._tw_by_sight: dict[int, int] = {}              # order first seen -> bid
        self._tw_names: list[str] = []
        self._tw_marks: list[int] = []
        self._tw_bytes: list[int] = []
        self._tw_bytes_seen = int(self.hbm_snap_bytes_total) + int(self.host_snap_bytes_total)

    def tape_window_end(self) -> None:
        self._tw = None
        self._tw_measure = False

    def tape_window_peak(self) -> int:
        """Largest pool use seen since tape_window_begin, recording and reversing."""
        return int(self._tw_peak)

    def tape_window_signature(self) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """The run's operations and, at each, how many buffers it had seen: what the next run must repeat."""
        return tuple(self._tw_names), tuple(self._tw_marks)

    def tape_window_bytes(self) -> list[int]:
        """Snapshot bytes each operation of the run kept (0 outside the window)."""
        return list(self._tw_bytes)

    def _tok(self, arr: Any) -> _BufToken:
        tok = super()._tok(arr)
        # seen while the step is taped or set up (inputs), not inside a reverse operation
        if self._tw is not None and (self.active or not self._in_hook) and not isinstance(arr, _BufToken):
            if tok.bid not in self._tw_sight:
                n = len(self._tw_sight)
                self._tw_sight[tok.bid] = (n, self._tw_ops, tok.root_size)
                self._tw_by_sight[n] = tok.bid
        return tok

    def record_custom_op(self, name: str, fn: Callable[[], None],
                         snapshot_ids: tuple[int, ...] = (), auto_restore: bool = True) -> None:
        tw = self._tw
        if tw is None or not self.offload_intermediates:
            return super().record_custom_op(name, fn, snapshot_ids, auto_restore)
        i = self._tw_ops
        self._tw_ops = i + 1
        self._tw_names.append(name)
        self._tw_marks.append(len(self._tw_sight))
        seen = int(self.hbm_snap_bytes_total) + int(self.host_snap_bytes_total)
        self._tw_bytes.append(seen - self._tw_bytes_seen)
        self._tw_bytes_seen = seen
        pool = cp.get_default_memory_pool()
        u = int(pool.used_bytes())
        if u > self._tw_peak:
            self._tw_peak = u
        if self._tw_measure:
            return None
        if tw[0] <= i < tw[1]:
            def _sampled(fn=fn, pool=pool):
                fn()
                u = int(pool.used_bytes())
                if u > self._tw_peak:
                    self._tw_peak = u
            super().record_custom_op(name, _sampled, snapshot_ids, auto_restore)
            if i + 1 == tw[1] and self._tw_stop:
                raise TapeWindowStop()
            return None
        return None   # outside the window: run and followed, nothing kept

    def tape_window_take(self, lo: int) -> dict[int, cp.ndarray]:
        """After reverse_all: the cotangents of the buffers the step had seen before operation lo, by the order it
        first saw them; the engine keeps none of them. A cotangent on a buffer the run never saw stops the step."""
        out: dict[int, cp.ndarray] = {}
        for bid in list(self._grad_by_root):
            if bid in self._static_bids:
                continue
            seen = self._tw_sight.get(bid)
            if seen is None:
                continue   # a buffer made inside a reverse operation: the forward of earlier windows never had it
            if seen[1] < lo:
                out[seen[0]] = self._grad_by_root.pop(bid)
        return out

    def tape_window_give(self, carried: dict[int, cp.ndarray]) -> None:
        """Before reverse_all: the cotangents the later window handed on, onto this run's buffers."""
        for n, g in carried.items():
            bid = self._tw_by_sight.get(n)
            if bid is None:
                raise TapeWindowMismatch(f"this run saw fewer buffers than the run of the later window ({n})")
            if bid in self._static_bids:
                continue
            if self._tw_sight[bid][2] != g.size:
                raise TapeWindowMismatch(
                    f"buffer seen {n}th has {self._tw_sight[bid][2]} elements here and {g.size} in the later run")
            cur = self._grad_by_root.get(bid)
            if cur is None:
                self._grad_by_root[bid] = g
            elif cur.size != g.size:
                raise TapeWindowMismatch(f"buffer seen {n}th has {cur.size} elements here and {g.size} in the later run")
            else:
                cur += g

    def _snapshot_fits(self, nb: int) -> bool:
        """Whether a tape snapshot of nb bytes may stay on the card; otherwise it goes to pinned host memory.

        THE BREAKAGE THIS PREVENTS: the budget bounded CuPy's pool only. On a 32 GB card the analysis held 9.7 GiB
        outside the pool, so a budget of 29 (and of 22) GiB filled the card with tape and the first adjoint sweep
        ran out of memory (125,667 cells, 16 Dec 2026). The budget now bounds the card.
        """
        used = int(cp.get_default_memory_pool().used_bytes()) + int(nb)
        if used > self.hbm_snap_cap_bytes:
            return False
        if self.max_vram_bytes <= 0:
            return True
        # ranks sharing the card each keep their step's scratch free (their tapes fill one card's memory)
        scratch = self._step_scratch_bytes() * max(1, int(self.card_ranks or 1))
        return used + self._outside_pool_bytes() + scratch <= self.max_vram_bytes

    def _over_budget(self) -> bool:
        """The card is over the budget and the pool holds at least 512 MiB of freed blocks to give back."""
        pool = cp.get_default_memory_pool()
        total, used = int(pool.total_bytes()), int(pool.used_bytes())
        return total + getattr(self, "_outside_bytes", 0) > self.max_vram_bytes and total - used > (512 << 20)

    def _enforce_vram_budget(self, *args: Any, **kwargs: Any) -> None:
        native_enforce = getattr(super(), "_enforce_vram_budget", None)
        if not self.strict_hbm and native_enforce is not None:
            return native_enforce(*args, **kwargs)
        pool = cp.get_default_memory_pool()
        if pool.total_bytes() > self.max_vram_bytes or self._over_budget():
            pool.free_all_blocks()
        if self.strict_hbm and pool.used_bytes() > self.max_vram_bytes:
            raise MemoryError(f"one-step live CuPy allocation {pool.used_bytes()} exceeds "
                              f"the worker budget {self.max_vram_bytes} bytes")

    def _to_host(self, src: cp.ndarray) -> np.ndarray:
        """src in new pinned host memory, copied in the stream's order without stopping the CPU.

        The copy is complete once reverse_all has waited for the stream, and nothing reads a snapshot before that. With
        an offload folder the snapshot is written to a file at once, so that route still waits here.
        """
        if self._offload_dir is None:
            self._check_host_room(int(src.nbytes))
        mem = cp.cuda.alloc_pinned_memory(int(src.nbytes))
        host = np.frombuffer(mem, dtype=src.dtype, count=int(src.size)).reshape(src.shape)
        src.get(out=host, blocking=self._offload_dir is not None)
        return host

    def _check_host_room(self, nb: int) -> None:
        """Stop by name before the tape takes the host's last memory.

        THE BREAKAGE THIS PREVENTS: the multi-rank global driver keeps whatever of the tape leaves the card in pinned
        host memory. On a 62 GB host the 60 km fit at its start needed 77,298 MiB of host memory beside 24,994 MiB on
        the card (two ranks on one 32 GB card, 2025-02-15 00Z), more than that host has, and nothing stopped it by name
        before the host ran out. Checked
        once per GiB spilled: memory the machine (and the process's memory cgroup) has left, less a floor kept free.
        """
        self._host_since_check = int(getattr(self, "_host_since_check", 1 << 62)) + int(nb)
        if self._host_since_check < HOST_CHECK_EVERY_BYTES:
            return
        self._host_since_check = 0
        left = host_bytes_left()
        problem = host_room_problem(left, int(nb), int(self.host_snap_bytes_total))
        if problem:
            from woof_rda.errors import InsufficientHostMemoryError

            raise InsufficientHostMemoryError(problem)

    def _from_host(self, host: np.ndarray) -> cp.ndarray:
        """A host snapshot back on the card, copied straight from its pinned memory in the stream's order.

        ``cp.asarray`` first copies it on the CPU into a second pinned buffer. The snapshot is held in
        ``_in_flight`` until the next reverse step has waited for the stream, so its memory is not handed out again
        while the card still reads it.
        """
        if host.ndim == 0 or host.nbytes == 0 or not host.flags.c_contiguous:
            return cp.asarray(host)
        out = cp.empty(host.shape, dtype=host.dtype)
        out.data.copy_from_host_async(int(host.ctypes.data), int(host.nbytes), cp.cuda.get_current_stream())
        self.__dict__.setdefault("_in_flight", []).append(host)
        return out

    def note_physics_reverse(self, nbytes: int) -> int:
        """The physics reverse of a step took nbytes above its entry (pool_peak.PoolPeak); returns the stage's own need.
        An arena made during the stage is not part of it (an engine that does not wait for a reverse step makes its
        arena at first use, in the TEMPO reverse's preparation). With an arena already made, a need beyond what its
        plan kept is said once: the next arena plan (a new engine) keeps it."""
        nb = max(0, int(nbytes) - int(self.__dict__.pop("_arena_made_in_stage", 0) or 0))
        if nb > self.physics_reverse_bytes:
            self.physics_reverse_bytes = nb
            kept = int((getattr(self, "arena_plan", None) or {}).get("work_bytes", 0) or 0)
            if self.arena_waits_for_reverse_step and self._arena_buf is not None and kept \
                    and PHYSICS_REVERSE_HEADROOM * nb > kept \
                    and not getattr(self, "_said_reverse_over", False):
                self._said_reverse_over = True
                g = float(1 << 30)
                print(f"[HbmAdjointEngine] the physics reverse took {nb / g:.1f} GiB beside an arena planned for "
                      f"{kept / g:.1f} GiB of work room", flush=True)
        return nb

    def note_reverse_step(self) -> None:
        """One whole reverse step (physics and dynamics) has run and its tape is given back (reset_step). An arena that
        waited for it is made now, before the next step's physics reverse, so that stage's measure never holds it."""
        self.reverse_steps_done += 1
        if self.arena_waits_for_reverse_step and self.reverse_steps_done == 1:
            self._ensure_tape_arena()
            self.__dict__.pop("_arena_made_in_stage", None)

    def _ensure_tape_arena(self) -> bool:
        if self._arena_buf is not None:
            return True
        if self._arena_bytes <= 0 or self._arena_alloc_failed:
            return False
        if self.arena_waits_for_reverse_step and self.reverse_steps_done < 1:
            return False    # the first reverse step measures; its tape goes to the pool and host memory
        if self.arena_waits_for_reverse_step:
            cp.get_default_memory_pool().free_all_blocks()    # the first step's tape, given back, is the arena's room
        target = self.size_tape_arena(int(self._arena_bytes))
        while target >= ARENA_MIN_BYTES:
            try:
                self._arena_buf = cp.empty((target,), dtype=cp.uint8)
                self._arena_bytes = target
                self._arena_made_in_stage = int(target)
                return True
            except cp.cuda.memory.OutOfMemoryError:
                cp.get_default_memory_pool().free_all_blocks()
                if self.strict_hbm:
                    raise
                target -= ARENA_MIN_BYTES
        self._arena_alloc_failed = True
        self._arena_bytes = 0
        self._unpack_bytes = 0
        return False

    def reserve_local_memory(self) -> int:
        """Have the driver reserve now the per-thread stack of the reverse's largest kernel (local_frame_bytes), which
        it would otherwise take at that kernel's first launch. Returns the stack limit in force afterwards (lower than
        local_frame_bytes when the card could not hold it)."""
        rt = cp.cuda.runtime
        lim = getattr(rt, "cudaLimitStackSize", 0)
        cur = int(rt.deviceGetLimit(lim))
        want = int(self.local_frame_bytes or 0)
        if want <= cur:
            return cur
        for _ in range(2):
            try:
                rt.deviceSetLimit(lim, want)
                return int(rt.deviceGetLimit(lim))
            except rt.CUDARuntimeError:
                cp.get_default_memory_pool().free_all_blocks()
        return cur

    def size_tape_arena(self, asked: int) -> int:
        """Bytes of the tape arena to make now (plan_tape_arena), after the reverse's kernel stack is reserved. Prints
        one line with the figures."""
        rt = cp.cuda.runtime
        sms, tpsm = self._card_threads()
        limit = self.reserve_local_memory()
        frame = int(self.local_frame_bytes or 0)
        still = local_memory_bytes(max(0, frame - limit), sms, tpsm)
        stack = max(local_memory_bytes(max(frame, limit), sms, tpsm), int(getattr(self, "_local_memory_bytes", 0)))
        pool = cp.get_default_memory_pool()
        free, total = (int(x) for x in rt.memGetInfo())
        used, cached = int(pool.used_bytes()), int(pool.total_bytes()) - int(pool.used_bytes())
        scratch = int(self._step_scratch_bytes())
        waits = bool(self.arena_waits_for_reverse_step)
        phys = int(self.physics_reverse_bytes) if waits else 0
        work = max(scratch, int(PHYSICS_REVERSE_HEADROOM * phys))
        # an unpack scratch made already (in a first reverse step the arena waited out) is in use, not still to take
        unpack = 0 if waits and getattr(self, "_unpack_buf", None) is not None else int(self._unpack_bytes)
        ranks = max(1, int(self.card_ranks or 1))
        n = plan_tape_arena(asked=asked, budget=int(self.max_vram_bytes), card_total=total, card_free=free,
                            pool_cached=cached, step_scratch=scratch, unpack=unpack, stack_still_needed=still,
                            card_ranks=ranks, other_rank_need=work + unpack + stack + ARENA_MARGIN_BYTES,
                            physics_reverse=phys)
        g = float(1 << 30)
        outside = total - free - used - cached
        print(f"[HbmAdjointEngine] tape arena {n / g:.1f} GiB (asked {asked / g:.1f}): card {total / g:.1f} GiB, "
              f"budget {self.max_vram_bytes / g:.1f}, in use {(used + outside) / g:.1f} (pool {used / g:.1f}, outside "
              f"the pool {outside / g:.1f} with a {max(frame, limit):,}-byte stack of {stack / g:.1f}), kept free: "
              f"work {work / g:.1f} (step scratch {scratch / g:.1f}, physics reverse {phys / g:.1f} measured x "
              f"{PHYSICS_REVERSE_HEADROOM:g}), unpack {unpack / g:.1f}, stack still to take {still / g:.1f}, margin "
              f"{ARENA_MARGIN_BYTES / g:.1f}" + (f", {ranks - 1} other rank(s) on the card" if ranks > 1 else "")
              + f"; after {self.reverse_steps_done} reverse step(s)", flush=True)
        self.arena_plan = {"asked_bytes": int(asked), "arena_bytes": int(n), "card_total_bytes": total,
                           "budget_bytes": int(self.max_vram_bytes), "pool_used_bytes": used,
                           "outside_pool_bytes": outside, "stack_frame_bytes": max(frame, limit),
                           "stack_bytes": stack, "step_scratch_bytes": scratch, "unpack_bytes": unpack,
                           "physics_reverse_bytes": phys, "work_bytes": work,
                           "reverse_steps_before": int(self.reverse_steps_done), "card_ranks": ranks}
        return n

    def _arena_alloc(self, shape: tuple[int, ...], dtype: Any) -> cp.ndarray | None:
        """Bump-allocate a 256-byte-aligned contiguous view from the preallocated HBM tape arena."""
        if not self._ensure_tape_arena():
            return None
        dt = cp.dtype(dtype)
        n_elems = 1
        for d in shape:
            n_elems *= int(d)
        nbytes = int(n_elems) * int(dt.itemsize)
        aligned = (self._arena_off + 255) & ~255
        if aligned + nbytes <= self._arena_bytes:
            memptr = self._arena_buf.data + aligned
            self._arena_off = aligned + nbytes
            if self._arena_off > self._arena_peak_off:
                self._arena_peak_off = self._arena_off
            return cp.ndarray(shape, dtype=dt, memptr=memptr)
        return None

    def _unpack_alloc(self, shape: tuple[int, ...], dtype: Any = cp.float32) -> cp.ndarray:
        """Bump-allocate a 256-byte-aligned temporary FP32 unpack view from the 4 GiB unpack scratch arena."""
        dt = cp.dtype(dtype)
        n_elems = 1
        for d in shape:
            n_elems *= int(d)
        nbytes = int(n_elems) * int(dt.itemsize)
        if self._unpack_bytes > 0 and self._unpack_buf is None:
            try:
                self._unpack_buf = cp.empty((self._unpack_bytes,), dtype=cp.uint8)
            except cp.cuda.memory.OutOfMemoryError:
                self._unpack_bytes = 0
        if self._unpack_buf is not None:
            aligned = (self._unpack_off + 255) & ~255
            if aligned + nbytes <= self._unpack_bytes:
                memptr = self._unpack_buf.data + aligned
                self._unpack_off = aligned + nbytes
                return cp.ndarray(shape, dtype=dt, memptr=memptr)
        return cp.empty(shape, dtype=dt)

    def reset_unpack_arena(self) -> None:
        """Reset the reverse-unpack scratch cursor to 0 (called after every reverse kernel)."""
        self._unpack_off = 0

    def unpack_arena_snapshot(self, snap: _HbmSnap) -> cp.ndarray:
        """Materialize an FP32 view of an _ArenaSnap/_HbmSnap (zero-copy for mode=='f32')."""
        mode = getattr(snap, "mode", "f32")
        if mode == "f32":
            return snap.arr
        if mode == "zero":
            out = self._unpack_alloc(snap.shape, cp.float32)
            out.fill(0)
            return out
        n = 1
        for d in snap.shape:
            n *= int(d)
        out = self._unpack_alloc(snap.shape, cp.float32)
        if n == 0:
            return out
        g, b = _arena_grid(n)
        if mode == "bf16":
            _arena_pack_fn("arena_bf16_to_f32")(g, b, (np.int64(n), snap.arr, out))
        elif mode == "u16_unit":
            _arena_pack_fn("arena_u16_unit_to_f32")(g, b, (np.int64(n), snap.arr, out))
        elif mode == "sign2":
            _arena_pack_fn("arena_sign2_to_f32")(g, b, (np.int64(n), snap.arr, out))
        else:
            raise ValueError(f"Unsupported arena snapshot mode={mode!r}")
        return out

    def snapshot_words(self, sa: Any) -> Any:
        """The words a tape entry holds, as an array of the reverse's own (never the unpack scratch, which the next
        reverse kernel reuses): snapshots, recomputed outputs, host copies; anything else as it is."""
        if isinstance(sa, _RecomputedSnap):
            return sa.words(self)
        if isinstance(sa, _HbmSnap):
            mode = getattr(sa, "mode", "f32")
            if mode == "f32":
                return sa.arr
            if mode == "zero":
                return cp.zeros(sa.shape, dtype=cp.float32)
            return self.unpack_arena_snapshot(sa).copy()
        if isinstance(sa, np.ndarray) and sa.ndim > 0:
            return self._from_host(sa)
        return sa

    def _copy_to_hbm(self, arr: cp.ndarray) -> cp.ndarray | None:
        nb = int(arr.nbytes)
        if self._tw_measure:
            # sized, not taken: the measuring run is never reversed, so the buffer itself stands in
            self.hbm_snap_bytes_total += nb
            return arr
        src = arr if arr.flags.c_contiguous else cp.ascontiguousarray(arr)
        dst = self._arena_alloc(tuple(src.shape), src.dtype)
        if dst is not None:
            if nb > 0:
                cp.cuda.runtime.memcpyAsync(
                    int(dst.data.ptr),
                    int(src.data.ptr),
                    nb,
                    cp.cuda.runtime.memcpyDeviceToDevice,
                    int(cp.cuda.get_current_stream().ptr),
                )
            self.hbm_snap_hits += 1
            self.arena_snap_hits += 1
            self.hbm_snap_bytes_total += nb
            return dst
        pool = cp.get_default_memory_pool()
        if self._snapshot_fits(nb):
            try:
                copy = src.copy()
            except cp.cuda.memory.OutOfMemoryError:
                if self.strict_hbm:
                    raise
                pool.free_all_blocks()
            else:
                self.hbm_snap_hits += 1
                self.hbm_snap_bytes_total += nb
                return copy
        if self.strict_hbm:
            raise MemoryError(
                f"one-step HBM snapshot needs {nb} bytes (arena_off={self._arena_off}/{self._arena_bytes}, "
                f"pool_used={pool.used_bytes()}, cap={self.hbm_snap_cap_bytes})"
            )
        return None

    def capture_arena_snapshot(self, arr: cp.ndarray, tok: _BufToken, *, mode: str = "f32") -> Any:
        """Capture a primal tensor snapshot into the bump-pointer HBM arena (modes: f32, bf16, u16_unit, sign2)."""
        if tok.bid in self._static_bids:
            return arr
        tw = self._tw
        if tw is not None and not (tw[0] <= self._tw_ops < tw[1]):
            return _TW_SKIPPED
        eff_mode = mode if (arr.dtype == cp.float32 and mode in ("bf16", "u16_unit", "sign2")) else "f32"
        cached = self._host_val_by_bid.get(tok.bid)
        if isinstance(cached, _SliceSnaps):
            hit = cached.get(tok, eff_mode)
            if hit is not None:
                return hit
            cached = None
        if isinstance(cached, _RecomputedSnap):
            if tok == cached.token:
                return cached
            if tok.dtype == cached.token.dtype and tok.size:
                return _RecomputedSnap(cached.rc, cached.j, tok)    # a part of the recomputed buffer
            cached = None
        if isinstance(cached, _HbmSnap) and getattr(cached, "mode", "f32") == "zero":
            if tok.dtype == cached.token.dtype:
                return cached if tok == cached.token else zero_snapshot(tok)
            cached = None
        if isinstance(cached, _HbmSnap):
            c_mode = getattr(cached, "mode", "f32")
            mode_compat = (c_mode == eff_mode) or (c_mode == "f32" and eff_mode in ("bf16", "u16_unit"))
            if mode_compat and tok == cached.token:
                return cached
            if (
                c_mode == "f32"
                and eff_mode in ("f32", "bf16", "u16_unit")
                and cached.flat_root
                and tok.dtype == cached.token.dtype
                and tok.size
                and arr.flags.c_contiguous
            ):
                offset = tok.elem_off * arr.itemsize
                if 0 <= offset and offset + arr.nbytes <= cached.arr.nbytes:
                    ptr = cached.arr.data + offset
                    view = cp.ndarray(tok.shape, dtype=tok.dtype, memptr=ptr, strides=tok.strides)
                    return _HbmSnap(view, tok.shape, tok, False, mode="f32", orig_dtype=tok.dtype)
        elif (
            eff_mode == "f32"
            and cached is not None
            and tok.elem_off == 0
            and tok.shape == cached.shape
            and tok.dtype == cached.dtype
            and arr.flags.c_contiguous
        ):
            return cached

        if eff_mode == "f32":
            twin = self._twin_snapshot(arr, tok)
            if twin is not None:
                return twin

        src = arr if arr.flags.c_contiguous else cp.ascontiguousarray(arr)
        full_root = (tok.elem_off == 0 and tok.size == tok.root_size and arr.flags.c_contiguous)

        if eff_mode == "f32":
            copy = self._copy_to_hbm(src)
            if copy is not None:
                val: Any = _HbmSnap(copy, tok.shape, tok, full_root, mode="f32", orig_dtype=tok.dtype)
                self._remember_snapshot(tok, val, full_root, cached)
                return val
        else:
            n = int(src.size)
            if eff_mode in ("bf16", "u16_unit"):
                packed_shape = tuple(src.shape)
                packed_dtype = cp.uint16
            else:  # sign2
                packed_shape = ((n + 3) // 4,)
                packed_dtype = cp.uint8
            packed_nb = int(np.prod(packed_shape)) * int(cp.dtype(packed_dtype).itemsize)
            dst = src if self._tw_measure else self._arena_alloc(packed_shape, packed_dtype)
            from_arena = (dst is not None) and not self._tw_measure
            if dst is None:
                pool = cp.get_default_memory_pool()
                if self._snapshot_fits(packed_nb):
                    try:
                        dst = cp.empty(packed_shape, dtype=packed_dtype)
                    except cp.cuda.memory.OutOfMemoryError:
                        if self.strict_hbm:
                            raise
                        pool.free_all_blocks()
                        dst = None
            if dst is not None:
                if n > 0 and not self._tw_measure:
                    if eff_mode == "bf16":
                        g, b = _arena_grid(n)
                        _arena_pack_fn("arena_f32_to_bf16")(g, b, (np.int64(n), src, dst))
                    elif eff_mode == "u16_unit":
                        g, b = _arena_grid(n)
                        _arena_pack_fn("arena_f32_to_u16_unit")(g, b, (np.int64(n), src, dst))
                    else:
                        g, b = _arena_grid((n + 3) // 4)
                        _arena_pack_fn("arena_f32_to_sign2")(g, b, (np.int64(n), src, dst))
                self.hbm_snap_hits += 1
                if from_arena:
                    self.arena_snap_hits += 1
                self.hbm_snap_bytes_total += packed_nb
                val = _HbmSnap(
                    dst,
                    tok.shape,
                    tok,
                    (full_root and eff_mode != "sign2"),
                    mode=eff_mode,
                    orig_dtype=tok.dtype,
                )
                if eff_mode != "sign2" and (
                    cached is None or (full_root and (not isinstance(cached, _HbmSnap) or getattr(cached, "mode", "f32") != "f32"))
                ):
                    self._host_val_by_bid[tok.bid] = val
                return val
            if self.strict_hbm:
                pool = cp.get_default_memory_pool()
                raise MemoryError(
                    f"one-step packed HBM snapshot ({eff_mode}) needs {packed_nb} bytes "
                    f"(arena_off={self._arena_off}/{self._arena_bytes}, pool_used={pool.used_bytes()}, cap={self.hbm_snap_cap_bytes})"
                )

        # Fallback: Pinned host memory spill via CuPy PinnedMemoryPool (zero page faults, ~50 GB/s PCIe DMA)
        nb = int(src.nbytes)
        snap = self._to_host(src)
        spill = getattr(super(), "_spill_numpy", None)
        if self._offload_dir is not None and snap.nbytes >= 4 * 1024**2:
            # a folder on disk: the snapshot is written there and read back through a read-only memory map, an array
            # every reverse path reads as it reads a host snapshot. THE BREAKAGE THIS PREVENTS: a _DiskSnap record
            # reached the tuned reverse's saved outputs, which call .astype on them (60 km, --tape-spill-dir, 18 Dec)
            self._spill_seq += 1
            path = Path(self._offload_dir) / f"s{self._spill_seq:06d}.bin"
            np.ascontiguousarray(snap).tofile(path)
            val = np.memmap(path, dtype=snap.dtype, mode="r", shape=tuple(snap.shape))
        elif spill is not None:
            val = spill(snap)
        else:
            val = snap
        self.host_snap_spills += 1
        self.host_snap_bytes_total += nb
        if full_root and eff_mode == "f32":
            self._host_val_by_bid[tok.bid] = val
        return val

    def _twin_snapshot(self, arr: cp.ndarray, tok: _BufToken) -> Any:
        """A snapshot of these words the tape holds already under a buffer that holds the same words (a copy of this
        one, or its source, neither written since), or None."""
        twins = getattr(self._host_val_by_bid, "twins", None)
        if not twins or tok.bid not in twins or not tape_dedup_on():
            return None
        for p in tuple(twins[tok.bid]):
            pc = self._host_val_by_bid.get(p)
            if isinstance(pc, _RecomputedSnap):
                if pc.token.dtype == tok.dtype and tok.size:
                    return _RecomputedSnap(pc.rc, pc.j, tok)
            elif isinstance(pc, _SliceSnaps):
                hit = pc.get(tok, "f32")          # twins have one layout: a part is the same part of the other
                if hit is not None:
                    return _HbmSnap(hit.arr, tok.shape, tok, False, mode="f32", orig_dtype=tok.dtype)
            elif isinstance(pc, _HbmSnap) and pc.token.dtype == tok.dtype:
                m = getattr(pc, "mode", "f32")
                if m == "zero":
                    return zero_snapshot(tok)
                if m == "f32" and pc.flat_root and tok.size and arr.flags.c_contiguous:
                    off = tok.elem_off * arr.itemsize
                    if 0 <= off and off + arr.nbytes <= pc.arr.nbytes:
                        view = cp.ndarray(tok.shape, dtype=tok.dtype, memptr=pc.arr.data + off, strides=tok.strides)
                        return _HbmSnap(view, tok.shape, tok, False, mode="f32", orig_dtype=tok.dtype)
        return None

    def record_copy_edge(self, src: Any, dst: Any) -> None:
        """The engine's copy edge; the copy then holds its source's words, so one snapshot of them serves both."""
        super().record_copy_edge(src, dst)
        if not (self.offload_intermediates and tape_dedup_on()):
            return
        cache = self._host_val_by_bid
        if not isinstance(cache, _SnapCache):
            return
        prev = self._in_hook
        self._in_hook = True
        try:
            st, dt_ = self._tok(src), self._tok(dst)
        finally:
            self._in_hook = prev
        if not (
            st.elem_off == 0 and dt_.elem_off == 0 and st.size == st.root_size and dt_.size == dt_.root_size
            and st.shape == dt_.shape and st.strides == dt_.strides and st.dtype == dt_.dtype
            and st.bid not in self._static_bids
        ):
            return
        sv = cache.get(st.bid)
        if isinstance(sv, _HbmSnap) and sv.flat_root and getattr(sv, "mode", "f32") in ("f32", "zero"):
            cache[dt_.bid] = sv
        else:
            cache.twin(st.bid, dt_.bid)

    def _remember_snapshot(self, tok: _BufToken, val: Any, full_root: bool, cached: Any) -> None:
        """Keep a new f32 snapshot as the buffer's current words: the whole buffer replaces what was kept; a part is
        kept beside the other parts already kept (_SliceSnaps)."""
        cur = self._host_val_by_bid.get(tok.bid)
        if full_root or cur is None:
            self._host_val_by_bid[tok.bid] = val
            return
        if not tape_dedup_on():
            if cached is None:
                self._host_val_by_bid[tok.bid] = val
            return
        if isinstance(cur, _SliceSnaps):
            cur.by_key[_slice_key(tok)] = val
        elif isinstance(cur, _HbmSnap) and not cur.flat_root and getattr(cur, "mode", "f32") == "f32":
            self._host_val_by_bid[tok.bid] = _SliceSnaps(cur, val)

    def _capture_host_snapshot(self, arr: cp.ndarray, tok: _BufToken) -> Any:
        return self.capture_arena_snapshot(arr, tok, mode="f32")

    _capture_snapshot = capture_arena_snapshot

    def record_putmask_edge(self, arr: cp.ndarray, keep_mask: cp.ndarray) -> None:
        if not self.strict_hbm:
            return super().record_putmask_edge(arr, keep_mask)
        tok = self._tok(arr)
        self._host_val_by_bid.pop(tok.bid, None)
        mask = self._copy_to_hbm(keep_mask)

        def reverse_mask():
            grad = self.grad_view(tok, create=False)
            if grad is not None:
                grad *= mask

        self.record_custom_op("cp::putmask", reverse_mask, snapshot_ids=(), auto_restore=False)

    def reverse_all(self) -> None:
        if not self.offload_intermediates or getattr(self, "_keep_offload_descriptors", False):
            return super().reverse_all()
        self.active = False
        self._host_val_by_bid.clear()
        # The forward's snapshots are all in host memory, and the last reverse step's read-backs are done with theirs.
        cp.cuda.get_current_stream().synchronize()
        self.__dict__.setdefault("_in_flight", []).clear()
        # Pop, so mask, pointer-table, and halo closures release HBM captures immediately
        # as each reverse launch returns. The worker uses the same CUDA stream.
        while self._offload_ops:
            self._offload_ops.pop()()

    def reset_step(self) -> None:
        """Release a completed strict-HBM step, keeping registry, mesh CSR and pool."""
        if self.active or self.tl_active or self._offload_ops:
            raise RuntimeError("reset_step requires a completed step")
        # the step's tape files on disk (an offload folder) are read; a step's tape is never read again
        if self._offload_dir is not None:
            for ent in os.scandir(self._offload_dir):
                if ent.name.startswith("s") and ent.name.endswith(".bin"):
                    try:
                        os.remove(ent.path)
                    except OSError:
                        pass
        self._tw = None
        self._tw_measure = False
        for finalizer in self._finalizers:
            finalizer.detach()
        self._finalizers.clear()
        self._keepalive.clear()
        self._root_by_ptr.clear()
        self._grad_by_root.clear()
        self._tl_by_root.clear()
        self._protected_grad_roots.clear()
        self._ptr_ranges.clear()
        self._written_ptrs.clear()
        self._last_2d_written.clear()
        self._live_ptr_to_bid.clear()
        self._static_bids.clear()
        self._static_gpu_by_bid.clear()
        self._host_val_by_bid.clear()
        self._temp_arr_to_tok.clear()
        self._next_bid = 1
        self.recorded_kernels.clear()
        self.unhandled_kernels.clear()
        self.kernel_bwd_ms.clear()
        self.kernel_bwd_calls.clear()
        self.fast_gather_hits = self.wengert_hits = 0
        self.hbm_snap_hits = self.hbm_snap_bytes_total = 0
        self.host_snap_spills = self.host_snap_bytes_total = 0
        self.arena_snap_hits = 0
        self._arena_off = 0
        self._unpack_off = 0
        self._budget_check_counter = 0
        if hasattr(self, "_kept_on_card"):
            self._kept_on_card.clear()
        if hasattr(self, "unfollowed_pointer_tables"):
            self.unfollowed_pointer_tables.clear()

    def close(self) -> None:
        self._arena_buf = None
        self._unpack_buf = None
        self._arena_off = 0
        self._unpack_off = 0
        self.release_budget_pool()
        super().close()

    def _capture_ptr_table_rows(self, kname: str, kargs_list: list[Any]) -> dict[int, tuple[Any, list[Any]]]:
        """HBM-first pointer-table row capture (mirrors NativeCompiledAdjointEngine._pointer_table_rows).

        Keeps stacked row values in HBM whenever within ``hbm_snap_cap_bytes`` instead of
        unconditionally spilling to host RAM over PCIe, while preserving exact row ``_BufToken``
        gradient routing for coupled physics kernels (e.g. ``couple_cells_v841_f32``).
        """
        if not getattr(self, "pointer_tables", False) or not hasattr(self, "_pointer_tables_of"):
            return {}
        tw = self._tw
        if tw is not None and not (tw[0] <= self._tw_ops < tw[1]):
            return {}
        tables = self._pointer_tables_of(kname, kargs_list)
        if not tables:
            return {}
        if self._tw_measure:
            for _ii, ptrs, shape in tables:
                self.hbm_snap_bytes_total += 4 * len(ptrs) * int(np.prod(shape))
            return {}
        out: dict[int, tuple[Any, list[Any]]] = {}
        pool = cp.get_default_memory_pool()
        for ii, ptrs, shape in tables:
            n = int(np.prod(shape))
            strides = tuple(4 * int(np.prod(shape[d + 1:])) for d in range(len(shape)))
            vals = cp.empty((len(ptrs),) + shape, dtype=cp.float32)
            targets: list[Any] = []
            for s, p in enumerate(ptrs):
                mem = cp.cuda.UnownedMemory(p, 4 * n, kargs_list[ii])
                vals[s] = cp.ndarray(shape, dtype=cp.float32, memptr=cp.cuda.MemoryPointer(mem, 0))
                bid = self._live_ptr_to_bid.get(p)
                targets.append(
                    None
                    if bid is None or bid in self._static_bids
                    else _BufToken(
                        bid=bid,
                        elem_off=0,
                        shape=shape,
                        dtype=np.dtype(np.float32),
                        strides=strides,
                        root_size=n,
                        size=n,
                    )
                )
            nb = int(vals.nbytes)
            if self._snapshot_fits(0):
                self.hbm_snap_hits += 1
                self.hbm_snap_bytes_total += nb
                out[ii] = (vals, targets)
            elif self.strict_hbm:
                del vals
                raise MemoryError(
                    f"one-step HBM pointer-table snapshot needs {nb} bytes with {pool.used_bytes()} "
                    f"live and a {self.hbm_snap_cap_bytes}-byte capture limit"
                )
            else:
                host_vals = self._to_host(vals)
                del vals
                self.host_snap_spills += 1
                self.host_snap_bytes_total += nb
                out[ii] = (host_vals, targets)
        return out

    def record_cuda_launch(self, kernel_fn, kname: str, grid, block, kargs, kwargs: dict[str, Any]):
        # The native solve-region validator reads prognostics and only sets an
        # integer error flag. Execute it in the primal on all three passes.
        if kname == "solve_region_validate_v841":
            return kernel_fn(grid, block, kargs, **kwargs)
        if not self.offload_intermediates:
            return super().record_cuda_launch(kernel_fn, kname, grid, block, kargs, kwargs)
        if self.tl_active and not self._in_hook:
            return self.run_cuda_tl_launch(kernel_fn, kname, grid, block, kargs, kwargs)
        if not self.active or self._in_hook:
            return kernel_fn(grid, block, kargs, **kwargs)
        self._in_hook = True
        try:
            if kname in NOOP_KERNELS:
                return kernel_fn(grid, block, kargs, **kwargs)
            kname = canonical_kernel(kname)

            entry = self.registry.get(kname)
            if entry is None:
                self.unhandled_kernels.append(kname)
                return kernel_fn(grid, block, kargs, **kwargs)

            kargs_list = list(kargs)
            if kname == "tendency_w_to_omega" and len(kargs_list) > 13 and isinstance(kargs_list[13], cp.ndarray):
                out_tok = self._tok(kargs_list[13])
                if out_tok.bid not in self._written_ptrs:
                    src_tok = self._last_2d_written.get(out_tok.shape)
                    if isinstance(src_tok, _BufToken) and src_tok.bid != out_tok.bid:
                        self.record_copy_edge(src_tok, out_tok)

            in_set = set(entry.active_in_indices)
            out_idxs = list(entry.active_out_indices)
            out_set = set(out_idxs)
            skip_dynamic_primal = self.use_fast_gather and (kname in LINEAR_NO_PRIMAL_KERNELS)
            g_kernels = _gather_kernels() if _gather_kernels is not None else None
            taped = (kname in fast_gather.GATHER_OFF) or (g_kernels is not None and kname not in g_kernels)
            toks: dict[int, _BufToken] = {}
            saved_args: list[Any] = []
            array_args = frozenset(i for i, a in enumerate(kargs_list) if isinstance(a, cp.ndarray))
            for i, a in enumerate(kargs_list):
                if isinstance(a, cp.ndarray):
                    tk = self._tok(a)
                    toks[i] = tk
                    is_dynamic = (tk.bid in self._written_ptrs) or (tk.bid in self._protected_grad_roots)
                    if tk.bid in self._static_bids:
                        saved_args.append(a)
                    elif (not is_dynamic) and (i not in out_set):
                        saved_args.append(self._capture_host_snapshot(a, tk))
                    elif (taped or (i in in_set)) and not skip_dynamic_primal:
                        saved_args.append(self._capture_host_snapshot(a, tk))
                    else:
                        saved_args.append(tk)
                else:
                    saved_args.append(a)

            ptr_rows_off = self._capture_ptr_table_rows(kname, kargs_list)
            out_rows_off = (
                [(ii, ptrs, shape) for ii, ptrs, shape, _t in self._pointer_out_tables_of(kname, kargs_list)]
                if (getattr(self, "pointer_tables", False) and hasattr(self, "_pointer_out_tables_of"))
                else []
            )

            res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
            for oi in out_idxs:
                if oi in toks:
                    tk = toks[oi]
                    self._written_ptrs.add(tk.bid)
                    self._host_val_by_bid.pop(tk.bid, None)
                    if len(tk.shape) == 2:
                        self._last_2d_written[tk.shape] = tk

            branch_outs_off = _FWD_BRANCH_OUT_INDICES.get(kname)
            fwd_out_snaps_off: dict[int, Any] = {}
            if branch_outs_off is not None:
                for oi in branch_outs_off:
                    if oi in toks:
                        fwd_out_snaps_off[oi] = self._capture_host_snapshot(kargs_list[oi], toks[oi])

            meta = self._build_meta(grid, block, kargs_list, kwargs)
            self.recorded_kernels.append(kname)
            self._budget_check_counter += 1
            if (self._budget_check_counter & 3) == 0 and self._over_budget():
                self._enforce_vram_budget()

            def _rev_offload():
                cots: dict[int, cp.ndarray] = {}
                for oi in out_idxs:
                    if oi in toks:
                        c_arr = self.take_and_zero_grad(toks[oi])
                        if c_arr is not None:
                            cots[oi] = c_arr
                for ii, ptrs, shape in out_rows_off:
                    stacked = self._take_row_grads(ptrs, shape)
                    if stacked is not None:
                        cots[ii] = stacked
                if not cots:
                    saved_args.clear()
                    fwd_out_snaps_off.clear()
                    ptr_rows_off.clear()
                    return
                t_k0 = time.perf_counter() if self.profile_kernels else 0.0
                tmp_refs: list[cp.ndarray] = []
                rev_args: list[Any] = []
                fwd_outs_dev: dict[int, cp.ndarray] | None = None
                try:
                    for i, sa in enumerate(saved_args):
                        if isinstance(sa, _HbmSnap):
                            tmp = self.unpack_arena_snapshot(sa)
                            self._temp_arr_to_tok[id(tmp)] = toks[i]
                            rev_args.append(tmp)
                        elif isinstance(sa, _DiskSnap):
                            tmp = cp.asarray(np.fromfile(sa.path, dtype=sa.dtype).reshape(sa.shape))
                            self._temp_arr_to_tok[id(tmp)] = toks[i]
                            tmp_refs.append(tmp)
                            rev_args.append(tmp)
                        elif isinstance(sa, np.ndarray):
                            tmp = self._from_host(sa)
                            self._temp_arr_to_tok[id(tmp)] = toks[i]
                            tmp_refs.append(tmp)
                            rev_args.append(tmp)
                        else:
                            rev_args.append(sa)
                    for ii, (vals, _targets) in ptr_rows_off.items():
                        if isinstance(vals, cp.ndarray):
                            rev_args[ii] = vals
                        else:
                            tmp = self._from_host(vals)
                            tmp_refs.append(tmp)
                            rev_args[ii] = tmp
                    if fwd_out_snaps_off:
                        fwd_outs_dev = {}
                        for oi, fsa in fwd_out_snaps_off.items():
                            if isinstance(fsa, _HbmSnap):
                                fwd_outs_dev[oi] = self.unpack_arena_snapshot(fsa)
                            elif isinstance(fsa, _DiskSnap):
                                ftmp = cp.asarray(np.fromfile(fsa.path, dtype=fsa.dtype).reshape(fsa.shape))
                                tmp_refs.append(ftmp)
                                fwd_outs_dev[oi] = ftmp
                            elif isinstance(fsa, np.ndarray):
                                ftmp = self._from_host(fsa)
                                tmp_refs.append(ftmp)
                                fwd_outs_dev[oi] = ftmp
                            else:
                                fwd_outs_dev[oi] = fsa
                    fg_kwargs: dict[str, Any] = {
                        "fwd_outputs": fwd_outs_dev,
                        "mesh_cache": self.mesh_cache,
                    }
                    supported_fg = _fast_gather_bwd_params()
                    if "grad_dtype" in supported_fg:
                        fg_kwargs["grad_dtype"] = getattr(
                            self,
                            "_grad_dtype",
                            cp.float32 if getattr(self, "grad_precision", "f64") == "f32" else cp.float64,
                        )
                    if "ptr_rows" in supported_fg:
                        fg_kwargs["ptr_rows"] = (
                            {ii: (rev_args[ii], tgts) for ii, (_v, tgts) in ptr_rows_off.items()}
                            if ptr_rows_off
                            else None
                        )
                    if "primal_precision" in supported_fg:
                        fg_kwargs["primal_precision"] = getattr(self, "precision", "f32")
                    if "assume_geometry_static" in supported_fg:
                        fg_kwargs["assume_geometry_static"] = True

                    if self.use_fast_gather and fast_gather.dispatch_fast_gather_bwd(
                        kname, rev_args, cots, self.add_grad, self.grad_view, **fg_kwargs
                    ):
                        self.fast_gather_hits += 1
                        if self.profile_kernels:
                            cp.cuda.Stream.null.synchronize()
                            self.kernel_bwd_ms[f"fast::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                            self.kernel_bwd_calls[f"fast::{kname}"] += 1
                        return
                    self.wengert_hits += 1
                    inputs_dev = {i: a for i, a in enumerate(rev_args) if isinstance(a, cp.ndarray)}
                    if kname in LINEAR_NO_PRIMAL_KERNELS:
                        # Linear kernels' taped rules read shapes, never values (e.g. external_tendency_f32).
                        for i in entry.active_in_indices:
                            if i < len(rev_args) and isinstance(rev_args[i], _BufToken):
                                tmp = cp.zeros(rev_args[i].shape, dtype=rev_args[i].dtype)
                                self._temp_arr_to_tok[id(tmp)] = rev_args[i]
                                tmp_refs.append(tmp)
                                inputs_dev[i] = tmp
                    missing = [
                        i
                        for i in entry.active_in_indices
                        if i < len(rev_args) and i not in inputs_dev and i in array_args
                    ]
                    if missing:
                        raise RuntimeError(
                            f"{kname}: no gather rule, and its taped rule needs saved inputs "
                            f"{missing} that host offload did not keep"
                        )
                    bwd_extra = {"fwd_outputs": fwd_outs_dev} if fwd_outs_dev is not None else {}
                    if self.precision == "f64":
                        grads_dev = entry.bwd(inputs_dev, cots, meta, precision="f64", **bwd_extra)
                    else:
                        cot_f32 = {oi: c.astype(cp.float32, copy=False) for oi, c in cots.items()}
                        grads_dev = entry.bwd(inputs_dev, cot_f32, meta, **bwd_extra)
                    for ii, g_val in grads_dev.items():
                        if ii in ptr_rows_off and g_val is not None:
                            for s, tok in enumerate(ptr_rows_off[ii][1]):
                                if tok is not None:
                                    self.add_grad(tok, g_val[s])
                        elif ii in toks and g_val is not None:
                            self.add_grad(toks[ii], g_val)
                    if self.profile_kernels:
                        cp.cuda.Stream.null.synchronize()
                        self.kernel_bwd_ms[f"tape::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                        self.kernel_bwd_calls[f"tape::{kname}"] += 1
                finally:
                    self.reset_unpack_arena()
                    self._temp_arr_to_tok.clear()
                    tmp_refs.clear()
                    saved_args.clear()
                    fwd_out_snaps_off.clear()
                    ptr_rows_off.clear()
                    self._budget_check_counter += 1
                    if self._over_budget():
                        self._enforce_vram_budget(keep_bids={t.bid for t in toks.values()})

            self.record_custom_op(f"cuda::{kname}", _rev_offload, snapshot_ids=(), auto_restore=False)
            return res
        finally:
            self._in_hook = False
