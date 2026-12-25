"""Non-orographic gravity-wave drag on the ArWen physics route (EXPERIMENTAL, opt-in, off by default).

WHAT IT IS.  UGWP v1's non-stationary gravity-wave drag, the MPAS form the RRFS (hrrrv5) route runs as its ``ngw``
slot: hex's CUDA port :mod:`woof.hex.mpasphys.ugwp_ngw_v842` (NOAA-GSL/UGWP c1c893e, Apache-2.0), word for word the
native Fortran on its replay decks (tests/ugwp_ngw_native).  Nothing here re-implements the scheme; this module
only hands the WOOF-ArWen route's own phase-one columns to that port and adds its rates to the phase-one tendencies.

THE SWITCH.  ``config_ngw_scheme`` (MPAS's own key for this scheme, logical), given as ``--physics
config_ngw_scheme=true`` or by the forecast option ``--ngw``; the launch flux is ``config_knob_ugwp_tauamp`` (Pa),
MPAS's key, default :data:`DEFAULT_TAUAMP`.  Off (the key absent or false) the backend carries no drag object and
the forecast is byte-identical to a run without this module.

WHY IT EXISTS (hex 0.7.0, 27-28 Nov 2026).  On the 127-level, 45 km-top grid the ``tempo_edmf`` route's top-level
winds ran fast against the GFS analyses even with the l127-v2 sponge (+1.14 m/s at 1.5 hPa at +6 h, +1.71 at
+12 h, 120 km, GFS 2026-11-25 12Z), because the suite had no momentum sink for the upper-stratospheric jet: only
the GSL orographic drag ran.  GFS carries a non-stationary drag there.

HOW IT COUPLES (mpas_atmphys_driver_gwdo.F:474-514,648-683 at MPAS f34984b, the port's own pins).
  * Inputs: the phase-one preparation of the step (``prepare_mpas_to_phys_cuda_v841``): cell u and v, temperature,
    qv, the dry hydrostatic pressures at mid levels and interfaces, Exner, mid-level and interface heights; latCell
    (the preparation geometry's float32 radians); the dycore's nominal ``rdzw`` and ``dzu``; MPAS's fractional
    Julian day of the step start, formed as MPAS forms it; the run's physics step as ``dtp``.
  * Rain: MPAS hands the scheme ``raincv`` and ``rainncv`` (mm in the last cumulus and microphysics calls); here it
    is the surface rain the seam accumulated over the previous step (RAINC + RAINNC at this step's boundary minus
    the same at the previous one).  The first step after a start has none, as MPAS's first call.  A checkpoint
    carries the last boundary (its time and the accumulated rain there, :func:`rain_boundary`), so the first step
    after a restart sees the same rain as the continuous run's step.
  * Output: the scheme's u, v and dry-theta rates added to the step's phase-one ``du``, ``dv`` and ``dtheta``,
    after the orographic drag, as MPAS adds them to RUBLTEN/RVBLTEN/RTHBLTEN.
  * The limb climatology ``ugwp_limb_tau.nc`` is read (pinned by SHA-256 from the RRFS fork, the file the RRFS
    route reads); in the MPAS form its weight is 0 (``tau_3dt = tau*1 + 0*tau_amf``), as in MPAS.

KNOWN DIFFERENCES from MPAS's NGW call: the rain is the step's surface accumulation, not the schemes' own per-call
rates; MPAS's ``rubldiff``/``rvbldiff`` and the ``diag_ugwp`` diagnostics are not written.  The scheme's
coefficients are MPAS's (RRFS's regional settings); nothing here has been tuned for a global 45 km lid beyond the
amplitude key.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .errors import ConfigurationRefusal

#: MPAS's own keys (Registry.xml of the RRFS fork 1d6e370e, &physics).
SCHEME_KEY = "config_ngw_scheme"
TAUAMP_KEY = "config_knob_ugwp_tauamp"
KEYS = (SCHEME_KEY, TAUAMP_KEY)
#: config_knob_ugwp_tauamp's Registry default (Pa): "non-stationary gravity wave drag absolute momentum flux at
#: launch level".
DEFAULT_TAUAMP = 0.13e-3
#: The limb climatology the port's interface takes (its MPAS weight is 0, see the module text).
LIMB_TABLE = "ugwp_limb_tau.nc"
LIMB_MANIFEST = "mpas-source-rrfs"
RECEIPT_SCHEMA = "gpuwm-hex.arwen-ngw/v1"


def _truth(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().strip(".").casefold()
    if text in ("true", "t", "1", "yes", "on"):
        return True
    if text in ("false", "f", "0", "no", "off"):
        return False
    raise ConfigurationRefusal(SCHEME_KEY, value, "the MPAS Registry type is logical", f"{SCHEME_KEY}=true or false")


def typed_value(key: str, value: Any) -> Any:
    """One of :data:`KEYS`, typed as MPAS types it, or a refusal by name."""

    if key == SCHEME_KEY:
        return _truth(value)
    if key == TAUAMP_KEY:
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        if not np.isfinite(number) or number < 0.0:
            raise ConfigurationRefusal(TAUAMP_KEY, value, "the Registry admits a non-negative real",
                                       f"{TAUAMP_KEY}=0.13e-3 (Pa)")
        return number
    raise KeyError(key)


@dataclass(frozen=True)
class NgwRequest:
    enabled: bool
    tauamp: float

    def receipt(self) -> dict[str, Any]:
        return {"enabled": self.enabled, SCHEME_KEY: self.enabled, TAUAMP_KEY: self.tauamp,
                "experimental": True}


def request_from(overrides: Mapping[str, Any] | None) -> NgwRequest:
    """The request in a physics resolution's overrides (``ResolvedPhysics.overrides``)."""

    overrides = dict(overrides or {})
    enabled = typed_value(SCHEME_KEY, overrides[SCHEME_KEY]) if SCHEME_KEY in overrides else False
    tauamp = typed_value(TAUAMP_KEY, overrides[TAUAMP_KEY]) if TAUAMP_KEY in overrides else DEFAULT_TAUAMP
    if TAUAMP_KEY in overrides and not enabled:
        raise ConfigurationRefusal(
            TAUAMP_KEY, overrides[TAUAMP_KEY],
            f"it sets the non-stationary drag's launch flux and {SCHEME_KEY} is off, so it would be recorded "
            "and never read", f"{SCHEME_KEY}=true with it, or leave it out")
    return NgwRequest(enabled=enabled, tauamp=tauamp)


def host_request(host: Mapping[str, Any]) -> NgwRequest:
    resolution = host.get("physics_resolution") or {}
    return request_from(resolution.get("overrides"))


#: The per-thread local frame (CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) of the widest UGWP kernel entry (``ngw_run``) by
#: level count, as the driver loads :mod:`woof.hex.mpasphys.ugwp_ngw_v842` (default numerics; compute capability
#: 12.0, 170 SM).  The kernel's column scratch is ``float[NL+2]`` arrays plus wave-by-azimuth tables, so the frame is
#: affine in the level count (about 264 B a level); between and past these points it is read off the straight line
#: through the two outermost, rounded up, which lies on or above every point measured (8 B above it at 80 levels).
#: Measured 2026-11-28 on a fresh context at 55, 59, 80 and 127 levels; 127 is also the forecast's own device-memory
#: receipt (``widest_stack_bytes``).
LOCAL_FRAME_BYTES: Mapping[int, int] = {55: 16_304, 59: 17_360, 80: 22_896, 127: 35_312}


def local_frame_bytes(levels: int) -> int:
    """The drag kernel's per-thread local frame at ``levels`` (:data:`LOCAL_FRAME_BYTES`)."""

    levels = int(levels)
    if levels in LOCAL_FRAME_BYTES:
        return int(LOCAL_FRAME_BYTES[levels])
    (n0, f0), (n1, f1) = min(LOCAL_FRAME_BYTES.items()), max(LOCAL_FRAME_BYTES.items())
    slope = (f1 - f0) / (n1 - n0)
    return int(np.ceil(max(f0, f0 + slope * (levels - n0))))


def admission_bytes(physics_resolution: Mapping[str, Any] | None, levels: int, card: Any, *, ranks: int = 1) -> int:
    """Device bytes the drag adds to a run's admission on ``card``: 0 when the switch is off.

    THE BREAKAGE IT PREVENTS (hex 0.7.0, the non-orographic drag, 28 Nov 2026).  CUDA reserves one per-context local-memory store
    of the widest launched frame times the card's resident threads, at first launch, and keeps it.  Every admission
    sum prices that frame at :data:`woof.hex.device_admission.WIDEST_LAUNCHED_LOCAL_FRAME_BYTES` (7,216 B); the drag's
    kernel carries 35,312 B at 127 levels, so its store is about 8.5 GB on a 32 GB card (measured 8,542 MiB on a
    fresh context; in two paired 120 km 127-level runs the card peak rose by 4,344 and 7,058 MiB with it;
    woof.hex.device_memory_release keeps the store only while the card has room).  Without this term
    two same-host ranks of that run were admitted on one 32 GB card at the bare price, both completed step 1, and
    the main rank then sat in the store-regrow wait (up to 1,800 s) instead of being refused by name.  Each rank
    process on a card holds its own store, so ``ranks`` multiplies it (and :func:`shared_card_floor_bytes` floors a
    card holding several, which this term alone did not refuse at 127 levels)."""

    overrides = (physics_resolution or {}).get("overrides") if isinstance(physics_resolution, Mapping) else None
    if not request_from(overrides).enabled:
        return 0
    from .device_admission import WIDEST_LAUNCHED_LOCAL_FRAME_BYTES

    extra = max(0, local_frame_bytes(levels) - WIDEST_LAUNCHED_LOCAL_FRAME_BYTES)
    return int(ranks) * extra * int(card.resident_threads)


#: Whole-card peaks (MiB, nvidia-smi every 2 s) of ONE ``tempo_edmf`` member alone on one card with the drag on at
#: the default amplitude, by (levels, cells): x1.40962 at 55 and 127 levels and x1.163842 at 55, GFS 2026-11-25 12Z,
#: 2026-11-28 (the drag's fold check, 2 h and 6 h, and its fix, 1 h; 170 SM card, 261,120 resident threads).
ONE_CARD_PEAKS_MIB: Mapping[tuple[int, int], float] = {
    (55, 40_962): 14_370.0, (55, 163_842): 23_630.0, (127, 40_962): 26_614.0}
_PEAK_RESIDENT_THREADS = 170 * 1536


def shared_card_floor_bytes(physics_resolution: Mapping[str, Any] | None, levels: int, cells: int, card: Any,
                            *, ranks: int) -> int:
    """A floor for a card that holds ``ranks`` (two or more) rank processes of one member with the drag on: 0 when
    the switch is off, for one rank, or at a level count with no measured run.

    THE BREAKAGE IT PREVENTS (the drag's fix, 28 Nov 2026).  Charging each rank process its own store
    (:func:`admission_bytes`) is not enough at 127 levels: the same-host rank row prices the 127-level rank far under
    what it holds, so two ranks of the 120 km 127-level run with the drag were still admitted on a 32 GB card (priced
    24,002 MiB plus a 3,962 MiB margin against 31,643 MiB free) and the second rank ran out of card memory in the
    first step.  The ranks of one member on one card hold at least what the whole member holds alone on that card
    (its measured peak here; a larger mesh at least that, a smaller one scaled by its columns) plus one more drag
    store for every further process.  Both terms are lower bounds, so this refuses only runs that cannot fit."""

    if int(ranks) < 2:
        return 0
    one = admission_bytes(physics_resolution, levels, card)
    if not one:
        return 0
    rows = sorted((c, p) for (n, c), p in ONE_CARD_PEAKS_MIB.items() if n == int(levels))
    if not rows:
        return 0
    below = [p for c, p in rows if c <= int(cells)]
    peak_mib = max(below) if below else rows[0][1] * int(cells) / rows[0][0]
    # The measured peak carries the 170 SM card's store; move it to this card's.
    per_thread = one / int(card.resident_threads)
    whole = peak_mib * 2**20 + per_thread * (int(card.resident_threads) - _PEAK_RESIDENT_THREADS)
    return int(whole) + (int(ranks) - 1) * one


def limb_table_path(*, cache: Path | None = None) -> Path:
    """``ugwp_limb_tau.nc`` by its pinned SHA-256: the RRFS route's own copy when present, else fetched (5 KB)."""

    from .mpasphys import resources_build as rb
    from .mpasphys.native_library_build import source_manifest

    manifest = source_manifest("rrfs")
    row = dict(manifest["tables"][LIMB_TABLE])
    root = Path(cache if cache is not None else rb.default_cache())
    target = root / "rrfs-tables" / row["sha256"] / LIMB_TABLE
    if target.is_file() and rb.sha256_file(target) == row["sha256"]:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    rb.fetch_pinned([{"name": LIMB_TABLE, "origin": row["origin"], "path": row["path"], "sha256": row["sha256"],
                      "bytes": row.get("bytes"), "target": target}])
    return target


def read_limb_table(path: Path) -> dict[str, np.ndarray]:
    """LATS (lat), DAYS (days), ABSMF C [day, latitude], float32, as the port's kernel takes them."""

    from .classic_netcdf import extents, read_variables

    found = extents(path)
    if found is None:
        raise ValueError(f"{path} is not a classic netCDF file")
    table, _ = found
    arrays = read_variables(path, ("LATS", "DAYS", "ABSMF"), table, workers=1)
    out = {name: np.ascontiguousarray(np.asarray(value, dtype=np.float32)) for name, value in arrays.items()}
    if out["ABSMF"].shape != (out["DAYS"].size, out["LATS"].size):
        raise ValueError(f"{path}: ABSMF {out['ABSMF'].shape} is not (days, lat)")
    return out


def mpas_julian_day(start: datetime, seconds: float) -> np.float32:
    """MPAS's ``curr_julday`` at ``start + seconds``: (day of year - 1) + UTC hours / 24 in single precision
    (mpas_atmphys_manager.F; woof.hex.mpasphys.framework_calendar_v842.PhysicsClock.calendar_words)."""

    t = start + timedelta(seconds=float(seconds))
    f = np.float32
    h, rem = divmod(t.hour * 3600 + t.minute * 60 + t.second, 3600)
    minute, s = divmod(rem, 60)
    utc_h = f(f(f(h) + f(f(minute) / f(60))) + f(f(s) / f(3600)))
    return f(f(t.timetuple().tm_yday - 1) + f(utc_h / f(24)))


@dataclass
class ArwenNgwDrag:
    """One backend's drag: the request, the climatology on the card, the rain boundaries and the call count."""

    request: NgwRequest
    start_time: datetime
    limb: Mapping[str, np.ndarray]
    limb_path: str
    calls: int = 0
    _climate: dict[str, Any] | None = field(default=None, repr=False)
    _boundary: tuple[float, Any] | None = field(default=None, repr=False)
    _previous: tuple[float, Any] | None = field(default=None, repr=False)
    _rain_seconds: float | None = None
    #: The drag's own card time: CUDA events around each call, read once they have completed (never a wait in
    #: the step), so a run's log says what the switch costs on the card.
    gpu_seconds: float = 0.0
    timed_calls: int = 0
    first_call_seconds: float | None = None
    columns_count: int | None = None
    _pending: list = field(default_factory=list, repr=False)

    @staticmethod
    def _cumulative_rain(seam: Any) -> Any:
        buckets = seam.accumulated_precipitation()
        total = None
        for name in ("RAINC", "RAINNC"):
            value = buckets.get(name)
            if value is not None:
                total = value if total is None else total + value
        return total

    def before_phase1(self, seam: Any, start_seconds: float) -> None:
        """Sample the seam's accumulated rain at this step's boundary (before its cumulus runs).

        A repeated boundary (a step rolled back and taken again) keeps the boundary pair it already has."""

        start_seconds = float(start_seconds)
        if self._boundary is not None and self._boundary[0] == start_seconds:
            return
        total = self._cumulative_rain(seam)
        if self._boundary is not None and self._boundary[0] < start_seconds:
            self._previous = self._boundary
        else:
            self._previous = None
        self._boundary = (start_seconds, None if total is None else total.copy())

    def _step_rain(self, ncol: int, cp: Any) -> Any:
        if self._previous is None or self._boundary is None or self._previous[1] is None or self._boundary[1] is None:
            self._rain_seconds = None
            return cp.zeros(ncol, dtype=cp.float32)
        self._rain_seconds = self._boundary[0] - self._previous[0]
        rain = cp.maximum(self._boundary[1] - self._previous[1], 0.0)
        return cp.ascontiguousarray(rain.reshape(ncol), dtype=cp.float32)

    def _climate_for(self, vertical: Any, nlev: int, cp: Any) -> dict[str, Any]:
        if self._climate is None:
            self._climate = {
                "rdzw": cp.ascontiguousarray(cp.asarray(vertical.rdzw)[:nlev], dtype=cp.float32),
                "dzu": cp.ascontiguousarray(cp.asarray(vertical.dzu)[:nlev], dtype=cp.float32),
                **{name: cp.asarray(self.limb[name]) for name in ("LATS", "DAYS", "ABSMF")},
            }
        return self._climate

    def columns(self, prepared: Any, *, du: Any, dv: Any, dtheta: Any, lat_cell: Any, cp: Any) -> dict[str, Any]:
        """The port's column arguments from the WOOF-ArWen phase-one preparation (its PREPARED_ALIASES, by meaning)."""

        nlev, ncol = (int(n) for n in du.shape)

        def mass(array):
            return cp.ascontiguousarray(cp.asarray(array)[:nlev, :ncol], dtype=cp.float32)

        def interface(array):
            return cp.ascontiguousarray(cp.asarray(array)[:nlev + 1, :ncol], dtype=cp.float32)

        rain = self._step_rain(ncol, cp)
        return {
            "um": mass(prepared.u_p), "vm": mass(prepared.v_p), "tm": mass(prepared.t_p),
            "qm": mass(prepared.species_p["qv"]), "prsl": mass(prepared.pres_hydd_p),
            "prslk": mass(prepared.pi_p), "zmet": mass(prepared.zmid_p),
            "prsi": interface(prepared.pres2_hydd_p), "zmeti": interface(prepared.z_p),
            "lat_r": cp.ascontiguousarray(cp.asarray(lat_cell)[:ncol], dtype=cp.float32),
            # The whole step's surface rain goes in one slot; the kernel reads only the sum.
            "raincv": rain, "rainncv": cp.zeros(ncol, dtype=cp.float32),
            "rublten": cp.ascontiguousarray(du, dtype=cp.float32),
            "rvblten": cp.ascontiguousarray(dv, dtype=cp.float32),
            "rthblten": cp.ascontiguousarray(dtheta, dtype=cp.float32),
        }

    def apply(self, prepared: Any, *, du: Any, dv: Any, dtheta: Any, dt: float, start_seconds: float,
              vertical: Any, lat_cell: Any):
        """``(du, dv, dtheta)`` with UGWP's non-stationary rates added (new arrays; the inputs are not written)."""

        import time
        import cupy as cp
        from .mpasphys import ugwp_ngw_v842 as port

        started = time.perf_counter()
        self._harvest(cp, wait=False)
        nlev = int(du.shape[0])
        self.columns_count = int(du.shape[1])
        begin, end = cp.cuda.Event(), cp.cuda.Event()
        begin.record()
        columns = self.columns(prepared, du=du, dv=dv, dtheta=dtheta, lat_cell=lat_cell, cp=cp)
        result = port.run(columns, self._climate_for(vertical, nlev, cp), dtp=float(dt),
                          amplitude=float(self.request.tauamp),
                          day=float(mpas_julian_day(self.start_time, start_seconds)))
        end.record()
        if self.calls == 0:
            # The first call compiles the kernel for this depth (or reads it from the warm store).
            end.synchronize()
            self.first_call_seconds = time.perf_counter() - started
        else:
            self._pending.append((begin, end))
        self.calls += 1
        return result.rublten, result.rvblten, result.rthblten

    def _harvest(self, cp: Any, *, wait: bool) -> None:
        while self._pending and (wait or self._pending[0][1].done):
            begin, end = self._pending.pop(0)
            end.synchronize()
            self.gpu_seconds += cp.cuda.get_elapsed_time(begin, end) / 1000.0
            self.timed_calls += 1

    def final_receipt(self) -> dict[str, Any]:
        """The receipt with every timed call read (waits on the last events); for the end of a run."""

        if self._pending:
            import cupy as cp
            self._harvest(cp, wait=True)
        receipt = self.receipt()
        receipt["gpu_seconds_per_call"] = (self.gpu_seconds / self.timed_calls) if self.timed_calls else None
        return receipt

    def receipt(self) -> dict[str, Any]:
        return {
            "schema": RECEIPT_SCHEMA,
            **self.request.receipt(),
            "scheme": "UGWP v1 non-stationary drag, MPAS form (woof.hex.mpasphys.ugwp_ngw_v842)",
            "where": "WOOF-ArWen phase one, after the orographic drag, added to du/dv/dtheta",
            "limb_table": self.limb_path,
            "calls": self.calls,
            "columns": self.columns_count,
            "rain_window_seconds": self._rain_seconds,
            "first_call_seconds": self.first_call_seconds,
            "gpu_seconds_after_first_call": self.gpu_seconds,
            "timed_calls": self.timed_calls,
        }


#: The backend restart key (``cuda_arwen_physics_v841`` ``restart_state``) that carries each opt-in drag's last rain
#: boundary, by the drag's backend attribute: this module's ``_ngw_drag`` and ``woof.hex.arwen_gfs_drag``'s
#: ``_gfs_v17_drag``, which samples its rain the same way.  Present only when a drag is attached.
RESTART_KEY = "drag_rain_boundary"
RAIN_DRAGS = (("ngw", "_ngw_drag"), ("gfs_v17_drag", "_gfs_v17_drag"))


def rain_boundary(drag: Any) -> dict[str, Any] | None:
    """A drag's last sampled rain boundary, for a checkpoint: its time (s from the start) and the seam's accumulated
    surface rain there (mm, a host copy); None before the drag's first step.

    THE BREAKAGE THIS PREVENTS (hex 0.7.15): a checkpoint did not carry it, so the first drag call after a restart had
    no previous boundary and saw no rain, and a restarted run with ``--ngw`` (or ``gfs_v17_drag``) differed from the
    continuous one from that step on, in its raining (mostly tropical) columns."""

    boundary = getattr(drag, "_boundary", None)
    if boundary is None:
        return None
    seconds, total = boundary
    if total is not None:
        total = np.ascontiguousarray(total.get() if hasattr(total, "__cuda_array_interface__") else total)
    return {"seconds": float(seconds), "rain_mm": total}


def restore_rain_boundary(drag: Any, state: Mapping[str, Any] | None, *, seam: Any, cp: Any) -> None:
    """Give a drag on a restored seam the boundary :func:`rain_boundary` wrote, so its first step after the restart
    differences the same two boundaries as the continuous run's step.  ``None`` (a checkpoint written before the drag's
    first step, or one that predates the key) leaves it with no boundary, as at a start."""

    drag._previous = None
    if state is None:
        drag._boundary = None
        return
    if not isinstance(state, Mapping) or set(state) != {"seconds", "rain_mm"}:
        raise ValueError(f"restart {RESTART_KEY} must hold seconds and rain_mm")
    rain = state["rain_mm"]
    if rain is not None:
        rain = np.asarray(rain)
        now = drag._cumulative_rain(seam)
        if now is None or tuple(now.shape) != tuple(rain.shape):
            raise ValueError(f"restart {RESTART_KEY}: rain of shape {rain.shape} does not match this run's "
                             f"{None if now is None else tuple(now.shape)}; it would be differenced against other columns")
        rain = cp.asarray(np.ascontiguousarray(rain)).astype(now.dtype, copy=False)
    seconds = float(state["seconds"])
    elapsed = float(getattr(seam, "elapsed_seconds", seconds))
    if seconds > elapsed:
        raise ValueError(f"restart {RESTART_KEY}: a boundary at {seconds:g} s lies after the checkpoint's "
                         f"{elapsed:g} s")
    drag._boundary = (seconds, rain)


def restart_payload(backend: Any) -> dict[str, Any]:
    """``{RESTART_KEY: {name: boundary}}`` for each drag attached to ``backend``; ``{}`` when none is."""

    drags = {name: getattr(backend, attribute, None) for name, attribute in RAIN_DRAGS}
    held = {name: rain_boundary(drag) for name, drag in drags.items() if drag is not None}
    return {RESTART_KEY: held} if held else {}


def restore_payload(backend: Any, payload: Mapping[str, Any], *, cp: Any) -> None:
    """Restore each attached drag's boundary from a backend restart ``payload`` (:func:`restart_payload`)."""

    held = payload.get(RESTART_KEY) or {}
    if not isinstance(held, Mapping):
        raise ValueError(f"restart {RESTART_KEY} must be a mapping of drags")
    for name, attribute in RAIN_DRAGS:
        drag = getattr(backend, attribute, None)
        if drag is not None:
            restore_rain_boundary(drag, held.get(name), seam=backend._seam, cp=cp)


def attach(backend: Any, host: Mapping[str, Any]) -> dict[str, Any] | None:
    """Give ``backend`` the drag when the run asks for it; ``None`` (nothing bound) otherwise."""

    request = host_request(host)
    if not request.enabled:
        return None
    from .cuda_arwen_physics_v841 import PersistentTwoPhaseCudaPhysicsBackendV841

    if not isinstance(backend, PersistentTwoPhaseCudaPhysicsBackendV841):
        raise ConfigurationRefusal(SCHEME_KEY, True, "this backend has no WOOF-ArWen phase one to add the drag to",
                                   "a WOOF-ArWen-route suite (tempo_edmf)")
    constructor = backend._constructor
    start = constructor._values["start_time"]
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    path = limb_table_path()
    drag = ArwenNgwDrag(request=request, start_time=start, limb=read_limb_table(path), limb_path=str(path))
    backend._ngw_drag = drag

    def report() -> None:
        # One line at the end of the process: how many calls ran and the drag's own card seconds.
        try:
            print(json.dumps({"ngw_final": drag.final_receipt()}), flush=True)
        except Exception as error:  # noqa: BLE001 - a report must never replace the run's outcome
            print(f"ngw_final not read: {type(error).__name__}: {error}", flush=True)

    atexit.register(report)
    return drag.receipt()
