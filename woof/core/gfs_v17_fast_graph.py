"""Persistent CUDA Graph capture & replay for GFS v17 fast-forward non-radiation phase_one().

Opt-in companion module ONLY: activated strictly when ``GPUWM_FWD_SPEED=1`` (or
``WOOF_GFS_V17_FAST_FORWARD=1``) in fast numerics mode AND ``WOOF_GFS_V17_CUDA_GRAPH`` is not
explicitly set to ``0/false/no/off``. Leaves full OFF mode (default ``GfsV17Host``), strict
numerics, and every AD-pinned / frozen forward file 100% byte-for-byte untouched. Legacy
``WOOF_GFS_V17_FP32_POOL=1``-only mode keeps byte-identical generated host/NSST kernel sources,
with documented bug-fix exceptions for the pre-existing ``gfs_generic_post_f32`` ``double dtf``
ABI defect, non-midnight UTC photochemistry start decoding, and ``flag_for_diagnostics=False``.

Design:
  1. All per-step time-varying scalars (``kdt``, ``solhr``, ``julian``, ``itime``, ``slag``,
     ``sdec``, ``cdec``, ``fhswr``, ``clstp``, photochem time indices/weights, ``date_us[8]``) and
     all 19 dynamic atmosphere input pointers (``u, v, theta, exner, p, pi, zi, w, rho_dry,
     sp0..sp9``) live in one 280-byte 8-byte-aligned device struct ``GfsStepParamsF32``.
  2. Before each replayed plain step, the host acquires a pinned staging ring slot (waiting on BOTH
     its previous H2D upload event AND its previous graph-completion event so retained input array
     owners are NEVER freed before the physics stream finishes reading them!), packs 280 bytes,
     issues one async H2D copy into the persistent device box, and launches the captured CUDA Graph.
  3. The graph key captures device ID, ``(ncol, nlev, ntrac)``, all timesteps (``host_dt``,
     ``dt_phys``, ``dt_dyn``), pool/surface/arena base pointers and full pool pointer hash, arena
     generation, mask generation, active land/ice counts, scheme toggles, and invariant step flags.
"""
from __future__ import annotations

from collections import deque
import os
from typing import Any

import numpy as np

_OFF_VALS = ("0", "false", "no", "off")
_ON_VALS = ("1", "true", "yes", "on")

ATM_SPECIES_ORDER: tuple[str, ...] = (
    "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "tke_edmf", "o3mr",
)

# Exact 280-byte 8-byte-aligned C struct mirrored by STEP_PARAMS_DTYPE below.
STEP_PARAMS_CUH = r"""
#ifndef GPUWM_GFS_STEP_PARAMS_F32_CUH
#define GPUWM_GFS_STEP_PARAMS_F32_CUH
struct __align__(8) GfsStepParamsF32 {
    unsigned long long atm_ptrs[19];  // 0:u 1:v 2:theta 3:exner 4:p 5:pi 6:zi 7:w 8:rho 9..18:sp0..9
    float dt_phys;    // offset 152
    float dt_dyn;     // offset 156
    float rdt;        // offset 160 (1.0f / host_dt)
    float solhr;      // offset 164
    float julian;     // offset 168
    float slag;       // offset 172
    float sdec;       // offset 176
    float cdec;       // offset 180
    float fhswr;      // offset 184
    float clstp;      // offset 188
    float oz_tx1;     // offset 192
    float oz_tx2;     // offset 196
    float h_tx1;      // offset 200
    float h_tx2;      // offset 204
    int kdt;          // offset 208
    int itime;        // offset 212
    int first_ts;     // offset 216
    int restart;      // offset 220
    int do_diag;      // offset 224
    int oz_n1;        // offset 228
    int oz_n2;        // offset 232
    int h_n1;         // offset 236
    int h_n2;         // offset 240
    int _pad0;        // offset 244
    int date_us[8];   // offset 248..279
};
static_assert(sizeof(GfsStepParamsF32) == 280, "GfsStepParamsF32 size must be 280 bytes");
#endif
"""

STEP_PARAMS_DTYPE = np.dtype(
    [
        ("atm_ptrs", np.uint64, (19,)),
        ("dt_phys", np.float32),
        ("dt_dyn", np.float32),
        ("rdt", np.float32),
        ("solhr", np.float32),
        ("julian", np.float32),
        ("slag", np.float32),
        ("sdec", np.float32),
        ("cdec", np.float32),
        ("fhswr", np.float32),
        ("clstp", np.float32),
        ("oz_tx1", np.float32),
        ("oz_tx2", np.float32),
        ("h_tx1", np.float32),
        ("h_tx2", np.float32),
        ("kdt", np.int32),
        ("itime", np.int32),
        ("first_ts", np.int32),
        ("restart", np.int32),
        ("do_diag", np.int32),
        ("oz_n1", np.int32),
        ("oz_n2", np.int32),
        ("h_n1", np.int32),
        ("h_n2", np.int32),
        ("_pad0", np.int32),
        ("date_us", np.int32, (8,)),
    ],
    align=True,
)
assert STEP_PARAMS_DTYPE.itemsize == 280, f"Unexpected STEP_PARAMS_DTYPE size {STEP_PARAMS_DTYPE.itemsize}"

STEP_PARAMS_OFFSETS: dict[str, int] = {
    name: int(STEP_PARAMS_DTYPE.fields[name][1]) for name in STEP_PARAMS_DTYPE.names
}


def cuda_graph_enabled(fast_fwd: bool, numerics_mode: str = "fast") -> bool:
    """Return True iff persistent CUDA Graph replay is explicitly opted in for GFS v17 fast-forward physics.

    Default is OFF (opt-in via WOOF_GFS_V17_CUDA_GRAPH=1) because nsys profiling at 60 km
    showed ring-slot cudaMemcpyAsync overhead (+1.56 ms/step) vs direct eager fast-forward.
    """
    if numerics_mode == "strict" or not fast_fwd:
        return False
    raw = os.environ.get("WOOF_GFS_V17_CUDA_GRAPH", "").strip().lower()
    return raw in _ON_VALS


def pack_step_params(
    out_rec: np.ndarray,
    *,
    atm_ptrs: tuple[int, ...] | list[int],
    dt_phys: float,
    dt_dyn: float,
    host_dt: float | None = None,
    solhr: float,
    julian: float,
    slag: float,
    sdec: float,
    cdec: float,
    fhswr: float,
    clstp: float,
    oz_n1: int,
    oz_n2: int,
    oz_tx1: float,
    oz_tx2: float,
    h_n1: int,
    h_n2: int,
    h_tx1: float,
    h_tx2: float,
    kdt: int,
    itime: int,
    first_ts: bool,
    restart: bool,
    do_diag: bool,
    date_us: tuple[int, ...] | list[int],
) -> None:
    """Populate a length-1 ``STEP_PARAMS_DTYPE`` host record in place (zero device sync)."""
    if len(atm_ptrs) != 19:
        raise ValueError(f"pack_step_params expects 19 atm_ptrs, got {len(atm_ptrs)}")
    if len(date_us) != 8:
        raise ValueError(f"pack_step_params expects 8 date_us ints, got {len(date_us)}")
    rdt_denom = float(dt_phys if host_dt is None else host_dt)
    r = out_rec[0]
    r["atm_ptrs"][:] = atm_ptrs
    r["dt_phys"] = np.float32(dt_phys)
    r["dt_dyn"] = np.float32(dt_dyn)
    r["rdt"] = np.float32(1.0 / rdt_denom)
    r["solhr"] = np.float32(solhr)
    r["julian"] = np.float32(julian)
    r["slag"] = np.float32(slag)
    r["sdec"] = np.float32(sdec)
    r["cdec"] = np.float32(cdec)
    r["fhswr"] = np.float32(fhswr)
    r["clstp"] = np.float32(clstp)
    r["oz_tx1"] = np.float32(oz_tx1)
    r["oz_tx2"] = np.float32(oz_tx2)
    r["h_tx1"] = np.float32(h_tx1)
    r["h_tx2"] = np.float32(h_tx2)
    r["kdt"] = np.int32(kdt)
    r["itime"] = np.int32(itime)
    r["first_ts"] = np.int32(1 if first_ts else 0)
    r["restart"] = np.int32(1 if restart else 0)
    r["do_diag"] = np.int32(1 if do_diag else 0)
    r["oz_n1"] = np.int32(oz_n1)
    r["oz_n2"] = np.int32(oz_n2)
    r["h_n1"] = np.int32(h_n1)
    r["h_n2"] = np.int32(h_n2)
    r["_pad0"] = np.int32(0)
    r["date_us"][:] = date_us


def build_phase_one_graph_key(
    *,
    device_id: int,
    ncol: int,
    nlev: int,
    ntrac: int,
    dt_phys: float,
    dt_dyn: float,
    host_dt: float | None = None,
    first_ts: bool,
    restart: bool,
    do_diag: bool,
    plan_generation: int,
    arena_generation: int,
    mask_generation: int = 0,
    arena_ptr: int,
    sfc_ptr: int,
    pool_ptrs: tuple[int, ...],
    out_ptrs: tuple[int, ...],
    n_land: int,
    n_ice: int,
    do_ugwp_v1: bool,
    oz_on: bool,
    h2o_on: bool,
    has_sp_mask: int,
) -> tuple[Any, ...]:
    """Deterministic structural graph key (excludes dynamic step scalar values and atm_ptrs values)."""
    return (
        int(device_id),
        int(ncol),
        int(nlev),
        int(ntrac),
        float(dt_phys),
        float(dt_dyn),
        float(dt_phys if host_dt is None else host_dt),
        bool(first_ts),
        bool(restart),
        bool(do_diag),
        int(plan_generation),
        int(arena_generation),
        int(mask_generation),
        int(arena_ptr),
        int(sfc_ptr),
        tuple(int(p) for p in pool_ptrs),
        tuple(int(p) for p in out_ptrs),
        int(n_land),
        int(n_ice),
        bool(do_ugwp_v1),
        bool(oz_on),
        bool(h2o_on),
        int(has_sp_mask),
    )


class GfsPhaseOneGraphRunner:
    """Manages pinned step-param uploads, per-launch input ownership, CUDA Graph capture/replay, and invalidation."""

    def __init__(self, *, ring_size: int = 2, max_invalidation_history: int = 32):
        self._ring_size = max(2, int(ring_size))
        self._d_params = None
        self._host_slots: list[np.ndarray] = []
        self._pinned_mems: list[Any] = []
        self._slot_h2d_events: list[Any] = []
        self._slot_graph_events: list[Any] = []
        self._slot_recorded: list[bool] = []
        self._slot_retained_refs: list[Any] = []
        self._slot_idx = 0
        self._stream = None
        self._caller_ready = None
        self._graph_done = None
        self._graph = None
        self._graph_key = None
        self._plan_generation = 0
        self._capture_count = 0
        self._replay_count = 0
        self._invalidation_count = 0
        self._invalidations: deque[str] = deque(maxlen=max(1, int(max_invalidation_history)))
        self._disabled_reason: str | None = None
        self._last_capture_exc: Exception | None = None

    @property
    def available(self) -> bool:
        return self._disabled_reason is None

    @property
    def disabled_reason(self) -> str | None:
        return self._disabled_reason

    @property
    def last_capture_exception(self) -> Exception | None:
        return self._last_capture_exc

    @property
    def plan_generation(self) -> int:
        return self._plan_generation

    @property
    def capture_count(self) -> int:
        return self._capture_count

    @property
    def replay_count(self) -> int:
        return self._replay_count

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    @property
    def is_captured(self) -> bool:
        return self._graph is not None

    @property
    def device_params(self):
        self._ensure_resources()
        return self._d_params

    def synchronize_pending(self) -> None:
        """Wait for all pending H2D uploads and graph launches on the physics stream and drop retained refs."""
        for idx in range(len(self._slot_recorded)):
            if self._slot_recorded[idx]:
                try:
                    self._slot_h2d_events[idx].synchronize()
                finally:
                    self._slot_graph_events[idx].synchronize()
                self._slot_recorded[idx] = False
                self._slot_retained_refs[idx] = None

    def close(self) -> None:
        """Synchronize all pending graph work before releasing retained inputs and captured graph."""
        self.synchronize_pending()
        self._graph = None
        self._graph_key = None

    def __del__(self) -> None:
        try:
            self.synchronize_pending()
        except Exception:
            pass

    def invalidate(self, reason: str = "explicit") -> None:
        """Drop any captured graph and bump plan_generation so stale pointers can never replay."""
        had_graph = self._graph is not None
        self._graph = None
        self._graph_key = None
        self._plan_generation += 1
        self._invalidation_count += 1
        if had_graph or not self._invalidations or self._invalidations[-1] != str(reason):
            self._invalidations.append(str(reason))

    def _ensure_resources(self) -> None:
        if self._d_params is not None:
            return
        import cupy as cp
        nbytes = STEP_PARAMS_DTYPE.itemsize
        self._d_params = cp.zeros(nbytes, dtype=cp.uint8)
        self._host_slots = []
        self._pinned_mems = []
        self._slot_h2d_events = []
        self._slot_graph_events = []
        self._slot_recorded = []
        self._slot_retained_refs = []
        for _ in range(self._ring_size):
            pmem = cp.cuda.alloc_pinned_memory(nbytes)
            arr = np.frombuffer(pmem, dtype=STEP_PARAMS_DTYPE, count=1)
            arr[:] = 0
            self._pinned_mems.append(pmem)
            self._host_slots.append(arr)
            self._slot_h2d_events.append(cp.cuda.Event(disable_timing=True))
            self._slot_graph_events.append(cp.cuda.Event(disable_timing=True))
            self._slot_recorded.append(False)
            self._slot_retained_refs.append(None)
        self._stream = cp.cuda.Stream(non_blocking=True)
        self._caller_ready = cp.cuda.Event(disable_timing=True)
        self._graph_done = cp.cuda.Event(disable_timing=True)

    def acquire_host_slot(self) -> tuple[np.ndarray, int]:
        """Return the next pinned staging slot after its previous H2D AND graph-launch complete.

        Synchronizing the slot's graph-completion event before dropping ``_slot_retained_refs[idx]``
        guarantees that any input CuPy array referenced by ``atm_ptrs`` stays owned until the
        physics stream has finished reading it, even across different CUDA streams.
        """
        self._ensure_resources()
        idx = self._slot_idx
        self._slot_idx = (self._slot_idx + 1) % self._ring_size
        if self._slot_recorded[idx]:
            self._slot_h2d_events[idx].synchronize()
            self._slot_graph_events[idx].synchronize()
            self._slot_retained_refs[idx] = None
        return self._host_slots[idx], idx

    def upload_params_async(self, host_rec: np.ndarray, slot_idx: int, stream: Any) -> None:
        """Asynchronously copy the 280-byte step-parameter record to device memory."""
        import cupy as cp
        cp.cuda.runtime.memcpyAsync(
            int(self._d_params.data.ptr),
            int(host_rec.ctypes.data),
            int(STEP_PARAMS_DTYPE.itemsize),
            cp.cuda.runtime.memcpyHostToDevice,
            int(stream.ptr),
        )
        self._slot_h2d_events[slot_idx].record(stream)

    def run_or_capture(
        self,
        key: tuple[Any, ...],
        host_rec: np.ndarray,
        slot_idx: int,
        emit_fn,
        *,
        retained_refs: Any = None,
    ) -> bool:
        """Upload step params and replay (or capture + replay) the non-radiation phase_one graph.

        ``retained_refs`` keeps strong Python references to every input array whose device pointer
        was packed into ``host_rec`` until this slot's ``_slot_graph_events[slot_idx]`` completes.
        Returns True if executed via CUDA Graph, or False if capture is unavailable/failed.
        """
        if self._disabled_reason is not None:
            return False
        import cupy as cp
        self._ensure_resources()
        caller_stream = cp.cuda.get_current_stream()
        phys_stream = self._stream

        # Order physics stream after any prior work on caller's stream (e.g. dycore outputs).
        self._caller_ready.record(caller_stream)
        phys_stream.wait_event(self._caller_ready)

        if self._graph is None or self._graph_key != key:
            if not hasattr(phys_stream, "begin_capture") or not hasattr(phys_stream, "end_capture"):
                self._disabled_reason = "cupy_stream_capture_unavailable"
                return False
            self._graph = None
            self._graph_key = None
            self.upload_params_async(host_rec, slot_idx, phys_stream)
            captured = None
            try:
                with phys_stream:
                    phys_stream.begin_capture()
                    try:
                        emit_fn(self._d_params)
                    except Exception:
                        try:
                            phys_stream.end_capture()
                        except Exception:
                            pass
                        raise
                    captured = phys_stream.end_capture()
                    # Capture records nodes without executing them; launch inside the same guarded block
                    # so a first-launch error cleanly rolls back and disables without leaking refs.
                    captured.launch(stream=phys_stream)
                self._graph = captured
                self._graph_key = key
                self._capture_count += 1
                self._replay_count += 1
            except Exception as exc:
                self._graph = None
                self._graph_key = None
                # Store a traceback-free exception summary so frame locals (GPU input refs) are NOT retained.
                try:
                    self._last_capture_exc = type(exc)(str(exc))
                except Exception:
                    self._last_capture_exc = RuntimeError(f"{type(exc).__name__}: {exc}")
                self._disabled_reason = f"capture_failed:{type(exc).__name__}"
                # Wait for the H2D upload (and any prior launches) to finish, then release ALL retained refs
                # immediately so a permanently disabled runner never pins GPU memory for its lifetime.
                try:
                    self._slot_h2d_events[slot_idx].synchronize()
                except Exception:
                    pass
                try:
                    self.synchronize_pending()
                except Exception:
                    pass
                self._slot_recorded[slot_idx] = False
                self._slot_retained_refs[slot_idx] = None
                return False
        else:
            self.upload_params_async(host_rec, slot_idx, phys_stream)
            try:
                with phys_stream:
                    self._graph.launch(stream=phys_stream)
            except BaseException:
                # Fence the just-submitted pinned H2D parameter upload so close()/reuse
                # never observes an unfenced DMA if cached replay launch fails.
                try:
                    self._slot_h2d_events[slot_idx].synchronize()
                except Exception:
                    pass
                try:
                    self._slot_graph_events[slot_idx].record(phys_stream)
                    self._slot_recorded[slot_idx] = True
                except Exception:
                    pass
                raise
            self._replay_count += 1

        # Retain input array owners until this launch's completion event fires on phys_stream!
        self._slot_retained_refs[slot_idx] = retained_refs
        self._slot_graph_events[slot_idx].record(phys_stream)
        self._slot_recorded[slot_idx] = True

        # Order caller's stream after graph completion so downstream dycore reads fresh tendencies.
        self._graph_done.record(phys_stream)
        caller_stream.wait_event(self._graph_done)
        return True
