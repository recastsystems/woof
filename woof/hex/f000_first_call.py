"""F000: the start state's surface diagnostics, from the forecast's own first physics call.

THE BREAKAGE THIS PREVENTS.  A start frame is written before any physics has run, so
every surface-layer and boundary-layer diagnostic in it is the init's value or the
seam's pre-first-call placeholder.  A start file that carries no 10 m wind (the HRRR
specific-humidity road writes ``u10``/``v10`` as the -1e30 missing value in every
cell) therefore published f000 with no 10 m wind: every f000 point sounding showed
"0-6 km shear NaN kt" and n/a helicity, the meteogram had no f000 barb, and the f000
10 m wind maps were empty (graded-plateau 1 km region, 2026-10-24, also on stock
0.4.4).  The fluxes and the boundary-layer depth (``hfx``, ``qfx``, ``lh``, ``pblh``)
were exact zero at f000 on every start.

THE FIX.  The forecast's first physics call runs at the start of step 1 on the start
state (MPAS-A's physics_driver order: surface layer, land surface and PBL before the
dynamics).  Its surface-layer output IS the scheme's diagnosis of the start state, by
the same scheme the forecast runs.  The drivers hold the f000 frame until step 1 has
run, read those fields once, and complete the frame:

* 10 m wind: the start file's own value where it carries one; the first call's
  diagnosis in every cell where it does not (non-finite, or a missing-value magnitude);
* 2 m temperature: the start's own, moved from the source's ground to the model's
  (:func:`two_metre_of_the_start`). A start without one takes the first call's;
* 2 m humidity: the first call's own diagnosis in every cell it gives one
  (:func:`two_metre_from_first_call`, render-anywhere item 7), at most saturation at the 2 m
  temperature; a cell without one keeps the start's, held within 2 K of the lowest model level;
* fluxes, friction velocity, PBL depth and the land surface's own fields: the first call's, replacing the value the
  field was allocated with.
* radiation and cloud fraction: the first call's. Radiation runs in the first physics call, before any dynamics, so its
  cloud cover, outgoing longwave and surface sunshine are the start state's own. THE BREAKAGE THIS FIXES (Dec 2026,
  0.7.15): f000 showed outgoing longwave as 0 W m-2 in every cell and every cloud cover map as "No values to plot" over a
  tornado outbreak under solid overcast, where an hour later the same maps read 168 W m-2 and a full deck.

The model state is untouched; only the f000 history frame changes.  A run with no
step (``--hours 0``), a refused first step or a resumed start keeps the old frame and
says so in its receipt.  The MPAS suite route applies this in correct mode only:
exact mode writes native MPAS-A's f000 bit for bit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import threading
from typing import Any

import numpy as np

#: A value at or above this magnitude is MPAS's missing value (-1e30), not a wind or a
#: temperature.
MISSING_MAGNITUDE = 1.0e20


def missing_cells(value: Any) -> np.ndarray:
    """Cells that carry no value: non-finite or a missing-value magnitude."""

    array = np.asarray(value)
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(array) | (np.abs(array) >= MISSING_MAGNITUDE)


def _exact_zero(value: Any) -> bool:
    array = np.ascontiguousarray(np.asarray(value))
    if array.dtype.itemsize == 4:
        return bool(np.all(array.view(np.uint32) == np.uint32(0)))
    return bool(np.all(array == 0))


#: Fields allocated with values that are not zero, one a surface: a leaf area of 2 on land and 0 on water, a roughness of
#: 0.1 m on land and 0.0001 m on water. So few values over a whole mesh are the allocation's; no scheme leaves them.
_FILLED = frozenset(("ust", "znt", "lai", "glw"))
_FILLED_VALUES = 3    # land, water, ice


def _placeholder(name: str, value: Any) -> bool:
    """Whether the field still holds what it was allocated with, before any physics call."""
    array = np.asarray(value)
    if _exact_zero(array):
        return True
    if name not in _FILLED:
        return False
    flat = array.reshape(-1)
    # A sample settles a computed field without sorting a mesh of millions of cells.
    return all(np.unique(cells).size <= _FILLED_VALUES for cells in (flat[::max(1, flat.size // 4096)], flat))


def complete_start_frame(
    arrays: dict[str, Any],
    first_call: Mapping[str, Any] | None,
    *,
    analysis: Sequence[str],
    placeholders: Sequence[str],
    humidity: str | None = None,
    humidity_carried: bool | None = None,
) -> dict[str, Any]:
    """Complete one f000 frame in place from the first call's fields; return the record.

    ``analysis``: replaced cell by cell where the frame carries no value.
    ``placeholders``: replaced when the frame holds the value the field was allocated with (:func:`_placeholder`),
    and added when the frame has no such field and the first call wrote it.
    ``humidity``: replaced when ``humidity_carried`` is False (None: when the frame's
    field is exact zero everywhere).
    """

    if first_call is None:
        return {"applied": False,
                "reason": "no first physics call ran before the frame was written "
                          "(no step, a refused first step, or a resumed start)"}
    record: dict[str, Any] = {
        "applied": True,
        "source": "the forecast's first physics call (step 1, on the start state)",
        "scope": "f000 history frame only; the model state is unchanged",
        "fields": {},
    }

    def take(name: str, how: str, mask: np.ndarray | None) -> None:
        value = np.asarray(first_call[name])
        start = np.asarray(arrays.get(name, value))
        if value.shape != start.shape:
            raise ValueError(f"f000 {name}: first call {value.shape} != frame {start.shape}")
        value = value.astype(start.dtype, copy=False)
        if mask is None:
            out = np.array(value, copy=True, order="C")
            cells = int(start.size)
        else:
            out = np.ascontiguousarray(np.where(mask, value, start), dtype=start.dtype)
            cells = int(np.count_nonzero(mask))
        left = int(np.count_nonzero(missing_cells(out)))
        arrays[name] = out
        record["fields"][name] = {
            "how": how, "cells_replaced": cells, "cells_without_value_after": left,
            "minimum": float(np.nanmin(out)) if out.size else None,
            "maximum": float(np.nanmax(out)) if out.size else None,
        }

    for name in analysis:
        if name not in arrays or name not in first_call:
            continue
        if _exact_zero(arrays[name]):
            # Exact zero in every cell is the init's placeholder, not an analysis (an IFS start
            # writes t2m = 0 K everywhere; the recorded run's f000 2 m temperature was 0 K).
            take(name, "the start file carries only the exact-zero placeholder", None)
            continue
        mask = missing_cells(arrays[name])
        if mask.any():
            take(name, "the start file carries no value in these cells", mask)
    if humidity is not None and humidity in arrays and humidity in first_call:
        carried = humidity_carried
        if carried is None:
            carried = not _exact_zero(arrays[humidity])
        if not carried:
            take(humidity, "the start file carries no 2 m humidity", None)
        else:
            # A start file can carry q2 as non-finite or the missing value in some or all cells
            # (an IFS start writes q2 as NaN in every cell). Those cells take the first call's
            # diagnosis, as the analysis fields do. Breakage it prevents: hex global ensemble
            # the recorded run (IFS 2026-10-26 00Z, MPAS physics) published an all-NaN f000
            # q2, so the products pass refused the member ("history q2 is not finite").
            mask = missing_cells(arrays[humidity])
            if mask.any():
                take(humidity, "the start file carries no 2 m humidity in these cells", mask)
    for name in placeholders:
        if name not in first_call:
            continue
        if name not in arrays:
            take(name, "the start frame has no such field", None)
        elif _placeholder(name, arrays[name]):
            take(name, "pre-first-call placeholder", None)
    record["unchanged"] = sorted(
        name for name in (*analysis, *placeholders, *((humidity,) if humidity else ()))
        if name in arrays and name not in record["fields"])
    return record


class FirstCallHandoff:
    """One-shot hand-off of the first call's fields to the thread finishing the f000 frame.

    ``put`` is called once by the step loop (with the fields, or None when no first call
    will come); ``take`` blocks until then.  The loop's ``finally`` calls ``put(None)``
    so a waiting writer never hangs on a run that ended early.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._value: Mapping[str, Any] | None = None

    @property
    def done(self) -> bool:
        return self._event.is_set()

    def put(self, value: Mapping[str, Any] | None) -> None:
        if self._event.is_set():
            return
        self._value = value
        self._event.set()

    def take(self) -> Mapping[str, Any] | None:
        self._event.wait()
        return self._value


# ---------------------------------------------------------------------------
# ArWen route (the frozen v2 seam): fields and reader
# ---------------------------------------------------------------------------
#: Seam diagnostics the first call computes from the start state.
ARWEN_ANALYSIS = ("u10", "v10", "t2")
ARWEN_HUMIDITY = "q2"
#: The first radiation call's fields, zero in the frame until it has run (at night the sunshine stays zero).
ARWEN_RADIATION = ("swdown", "glw", "olr", "cldfrac", "cldfrac_bl")
ARWEN_PLACEHOLDERS = ("hfx", "qfx", "lh", "pblh", "ust", "znt", "snowc", "lai", "canwat", "grdflx", *ARWEN_RADIATION)
ARWEN_FIELDS = (*ARWEN_ANALYSIS, ARWEN_HUMIDITY, *ARWEN_PLACEHOLDERS)


def read_arwen_first_call(backend: Any, cp: Any, *, solve_cells: int | None = None,
                          names: Sequence[str] = ARWEN_FIELDS) -> dict[str, np.ndarray]:
    """The seam's surface diagnostics at the committed boundary after step 1, on the host.

    One device synchronisation and a few nCells-sized copies, once per run.  A
    limited-area seam is one column wider than its domain; the extra column is
    stripped as the history capture strips it.
    """

    snapshot_of = getattr(backend, "history_diagnostic_snapshot", None) or backend.diagnostic_snapshot
    snapshot = snapshot_of()
    if not isinstance(snapshot, Mapping):
        snapshot = {group: getattr(snapshot, group) for group in
                    ("surface", "soil", "precipitation", "gwdo", "cloud", "metadata", "receipt")
                    if hasattr(snapshot, group)}
    wanted = set(names)
    found: dict[str, Any] = {}

    def walk(value: Any, leaf: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                walk(item, str(key))
        elif leaf in wanted and leaf not in found and hasattr(value, "shape"):
            found[leaf] = value

    walk(snapshot, "")
    cp.cuda.Device().synchronize()
    host: dict[str, np.ndarray] = {}
    for name, value in found.items():
        array = cp.asnumpy(value) if isinstance(value, cp.ndarray) else np.asarray(value)
        array = np.array(array, copy=True, order="C")
        if solve_cells is not None and array.ndim >= 1 and int(array.shape[-1]) == int(solve_cells) + 1:
            array = np.ascontiguousarray(array[..., : int(solve_cells)])
        host[name] = array
    return host


def complete_arwen_start_frame(arrays: dict[str, Any], first_call: Mapping[str, Any] | None,
                               f000_completion: Mapping[str, Any] | None) -> dict[str, Any]:
    """The WOOF-ArWen route's f000 completion: q2 counts as carried only when the start file had it."""

    q2 = (f000_completion or {}).get("q2") or {}
    carried = None if not q2 else (q2.get("source") == "start file q2")
    return complete_start_frame(arrays, first_call, analysis=ARWEN_ANALYSIS,
                                placeholders=ARWEN_PLACEHOLDERS, humidity=ARWEN_HUMIDITY,
                                humidity_carried=carried)


# ---------------------------------------------------------------------------
# MPAS suite route (diag_physics pool names)
# ---------------------------------------------------------------------------
MPAS_ANALYSIS = ("u10", "v10", "t2m")
MPAS_HUMIDITY = "q2"
#: The first radiation call's fluxes and cloud fraction, and the boundary layer's clouds of the same call.
MPAS_RADIATION = (
    "cldfrac", "cldfrac_bl", "qc_bl", "qi_bl", "gsw", "glw", "olrtoa",
    "swdnb", "swdnbc", "swupb", "swupbc", "swdnt", "swdntc", "swupt", "swuptc",
    "lwdnb", "lwdnbc", "lwupb", "lwupbc", "lwdnt", "lwdntc", "lwupt", "lwuptc", "lwcf", "swcf",
)
MPAS_PLACEHOLDERS = ("hfx", "qfx", "lh", "hpbl", "ust", "ustm", "th2m", "lai", "grdflx", *MPAS_RADIATION)
MPAS_FIELDS = (*MPAS_ANALYSIS, MPAS_HUMIDITY, *MPAS_PLACEHOLDERS)


# ---------------------------------------------------------------------------
# The start's 2 m temperature and humidity, brought to the model's own terrain
# ---------------------------------------------------------------------------
#: How far (K) a start file's 2 m temperature may stand from the model's lowest level (about 9 m up) before it is
#: taken as the source's surface rather than this column's. Measured on the 116,802-cell Himalaya globe (GFS
#: 2026-11-22 06Z, hrrrv5): cells below 300 m sit within 2 K of their lowest level in 98 per cent of cases, and
#: holding the start's value to 2 K of it made f000 closer to the model's own f001 in every terrain band (mean
#: |f000 - f001|: below 300 m 0.57 K either way; Arctic lowland 1.76 -> 1.70 K; 1.5-3 km 1.87 -> 1.42 K; above 3 km
#: 2.00 -> 1.75 K). 1 K and 3 K did no better.
TWO_METRE_SPREAD_K = 2.0
#: The relative margin about the 2 m humidity band of :func:`two_metre_from_first_call` (MYNN's own 1.05 cap on its
#: 2 m humidity, sf_mynn q2 = min(q2, 1.05*qv1d), on both sides).
HUMIDITY_SPREAD = 0.05
_KAPPA = 287.04 / 1004.5


def _lowest_level(value: Any, cells: int) -> np.ndarray:
    """The lowest model level of a (cells, levels) or (levels, cells) array (a Time axis of one is dropped)."""
    array = np.asarray(value)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 1:
        return array
    if array.shape[0] == cells and array.shape[-1] != cells:
        return array[:, 0]
    if array.shape[-1] == cells:
        return array[0]
    raise ValueError(f"lowest level: shape {array.shape} does not hold {cells} cells")


def _saturation_mixing_ratio(temperature: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    # Tetens, as the init writer's own q2 (drivers.run_cuda_v841_forecast.saturation_mixing_ratio).
    vapour = 611.2 * np.exp(17.27 * (temperature - 273.16) / (temperature - 35.86))
    vapour = np.minimum(vapour, 0.99 * pressure)
    return 0.622 * vapour / (pressure - vapour)


def two_metre_at_model_terrain(arrays: dict[str, Any], *, temperature: str, humidity: str | None,
                               theta: Any, pressure: Any, surface_pressure: Any,
                               spread_k: float = TWO_METRE_SPREAD_K) -> dict[str, Any]:
    """Hold the start frame's 2 m temperature within ``spread_k`` of the model's lowest level; keep its humidity's
    relative humidity at the new temperature. In place; returns the record.

    THE BREAKAGE THIS PREVENTS (render-anywhere item 7, hex 0.6.2, 22 Nov 2026). A start file's 2 m fields are the
    source's surface, interpolated sideways with no regard to the model's terrain, so where a 3 km mesh's mountain
    stands above the source's 13-25 km ground the f000 surface is the valley's: Mount Kinabalu (about 3,100 m) read
    76 F with 13,769 J/kg surface CAPE at f000 and 49 F an hour later, and Everest +12 F then -11 F. The lowest model
    level is the source's atmosphere at the model's own height, so it carries the right temperature there. Any
    longitude, either hemisphere, any terrain height: the rule reads only the column itself.
    """
    start = np.asarray(arrays[temperature])
    shape = start.shape
    flat = start.reshape(-1).astype(np.float64)
    cells = flat.size
    t1 = (_lowest_level(theta, cells).astype(np.float64)
          * (_lowest_level(pressure, cells).astype(np.float64) / 1.0e5) ** _KAPPA)
    psfc = np.asarray(surface_pressure, dtype=np.float64).reshape(-1)
    usable = np.isfinite(flat) & (np.abs(flat) < MISSING_MAGNITUDE) & np.isfinite(t1) & (t1 > 100.0)
    held = np.where(usable, t1 + np.clip(flat - t1, -spread_k, spread_k), flat)
    moved = usable & (np.abs(held - flat) > 1.0e-6)
    record: dict[str, Any] = {
        "applied": True,
        "rule": f"2 m temperature held within {spread_k:g} K of the lowest model level's; 2 m humidity keeps its "
                "relative humidity at the held temperature",
        "scope": "f000 history frame only; the model state is unchanged",
        "cells_moved": int(np.count_nonzero(moved)),
        "largest_change_k": float(np.max(np.abs(held - flat)[moved])) if moved.any() else 0.0,
    }
    arrays[temperature] = np.ascontiguousarray(held.reshape(shape), dtype=start.dtype)
    if humidity is not None and humidity in arrays and moved.any():
        q = np.asarray(arrays[humidity])
        qf = q.reshape(-1).astype(np.float64)
        ok = moved & np.isfinite(qf) & (np.abs(qf) < MISSING_MAGNITUDE) & np.isfinite(psfc) & (psfc > 1.0e3)
        before = _saturation_mixing_ratio(flat, psfc)
        after = _saturation_mixing_ratio(held, psfc)
        relative = np.clip(np.where(ok, qf / np.where(before > 0, before, 1.0), 0.0), 0.0, 1.0)
        out = np.where(ok, relative * after, qf)
        arrays[humidity] = np.ascontiguousarray(out.reshape(q.shape), dtype=q.dtype)
        record["humidity_cells_moved"] = int(np.count_nonzero(ok))
    return record


def two_metre_from_first_call(arrays: dict[str, Any], first_call: Mapping[str, Any] | None, *, temperature: str,
                              humidity: str | None, theta: Any, pressure: Any, surface_pressure: Any,
                              skin: Any = None, vapour: Any = None) -> dict[str, Any]:
    """f000's 2 m temperature and humidity are the model's own first diagnosis of the start state. In place; returns
    the record. ``skin``: the start's skin temperature (default: the frame's ``skintemp`` or ``tsk``). ``vapour``: the
    start's water vapour mixing ratio by level (default: the frame's ``qv``); with the skin it bounds the first call's
    2 m humidity (:data:`HUMIDITY_SPREAD`).

    THE BREAKAGE THIS PREVENTS (render-anywhere item 7, still open after the 2 K hold of
    :func:`two_metre_at_model_terrain`). The f000 frame carried the start file's 2 m fields, the source's surface,
    held within 2 K of the lowest model level, while the same frame's th2m, fluxes and every later hour are the
    model's own surface layer. Over high ground at night the two part by many kelvin: on the Everest cell (7,418 m,
    GFS 2026-11-22 12Z, hrrrv5) f000 read 253.55 K (-19.6 C) where the model's own diagnosis of that same start state
    at step 1 is 246.91 K, and th2m in the same f000 frame said 244 K. The model's surface did not move in those
    steps (skin 235.79 K at f000, 235.82 at step 1, 235.77 at step 10), so the jump was the frame, not the start.
    Measured over the 1,292 Himalaya cells above 5,500 m, the mean f000-to-f001 change of the 2 m temperature is
    1.96 K with the model's own first diagnosis against 4.09 K with the 2 K hold and 4.91 K with the raw start value;
    it is smaller in every height band, the lowlands included (below 300 m 1.36 K against 1.92 K).

    The first physics call runs the forecast's own surface layer on the start state (``woof.hex.f000_first_call``), so
    its ``temperature`` and ``humidity`` words are that diagnosis. Each cell takes them where the first call carries a
    value; a cell it leaves without one (and a run with no first call) keeps the 2 K hold to the lowest level. The
    model state is unchanged; only the f000 history frame changes. The rule reads only each column, so it holds at any
    terrain height, longitude, hemisphere and hour of the day.
    """
    start = np.array(np.asarray(arrays[temperature]), copy=True)
    q_start = None if humidity is None or humidity not in arrays else np.array(np.asarray(arrays[humidity]), copy=True)
    fallback = two_metre_at_model_terrain(arrays, temperature=temperature, humidity=humidity, theta=theta,
                                          pressure=pressure, surface_pressure=surface_pressure)
    record: dict[str, Any] = {
        "applied": True,
        "rule": "2 m temperature and humidity are the forecast's own first diagnosis of the start state (its first "
                "physics call); cells the first call leaves without a value keep the 2 K hold to the lowest level",
        "scope": "f000 history frame only; the model state is unchanged",
        "fallback": fallback,
    }

    def own(name: str, shape: tuple[int, ...], positive: bool) -> tuple[np.ndarray, np.ndarray] | None:
        if first_call is None or name not in first_call:
            return None
        value = np.asarray(first_call[name], dtype=np.float64)
        if value.size != int(np.prod(shape)):
            raise ValueError(f"f000 {name}: first call holds {value.size} values, the frame {int(np.prod(shape))}")
        value = value.reshape(shape)
        ok = ~missing_cells(value)
        if positive:
            with np.errstate(invalid="ignore"):
                ok &= value > 0.0
        return value, ok

    taken = own(temperature, start.shape, True)
    if taken is None:
        record.update(applied=False, reason="no first-call 2 m temperature: the 2 K hold to the lowest level stands",
                      cells_from_first_call=0)
        return record
    value, ok = taken
    # THE BREAKAGE THIS PREVENTS (site release, 10 Dec 2026, woof hex 0.7.6: 96 -> 3 km zoom globe,
    # convection_permitting, GFS 2026-12-08 06Z). On the first step the land model runs before the surface layer's
    # exchange has spun up, and its first 2 m diagnosis tsk - hfx/(rho*cp*chs2) reached 330 K over Sulawesi (start skin
    # 297 K, lowest level 301 K) and 45-57 C over Borneo, New Guinea and Thailand at f000; 79 land cells over 315 K, an
    # hour before the same cells read 30-35 C. A first-call value is taken only where it lies between the start's skin
    # and its lowest level, widened by TWO_METRE_SPREAD_K (the surface layer's own bound, sf_mynn th2); elsewhere the
    # 2 K hold stands. The Everest case above stays the first call's (skin 235.8 K, first call 246.9 K).
    if skin is None:
        skin = arrays.get("skintemp", arrays.get("tsk"))
    if skin is not None:
        cells = start.size
        surface = np.asarray(skin, dtype=np.float64).reshape(-1)
        t1 = (_lowest_level(theta, cells).astype(np.float64)
              * (_lowest_level(pressure, cells).astype(np.float64) / 1.0e5) ** _KAPPA)
        known = np.isfinite(surface) & (surface > 100.0) & np.isfinite(t1) & (t1 > 100.0)
        low = (np.minimum(surface, t1) - TWO_METRE_SPREAD_K).reshape(start.shape)
        high = (np.maximum(surface, t1) + TWO_METRE_SPREAD_K).reshape(start.shape)
        with np.errstate(invalid="ignore"):
            outside = ok & known.reshape(start.shape) & ((value < low) | (value > high))
        ok &= ~outside
        record["cells_outside_start_surface_layer"] = int(np.count_nonzero(outside))
    held = np.asarray(arrays[temperature])
    out = np.where(ok, value, held).astype(held.dtype)
    arrays[temperature] = np.ascontiguousarray(out)
    usable = ok & ~missing_cells(start)
    change = (out.astype(np.float64) - start.astype(np.float64))[usable]
    record.update(cells_from_first_call=int(np.count_nonzero(ok)),
                  cells_without_first_call_value=int(ok.size - np.count_nonzero(ok)),
                  mean_change_k=float(change.mean()) if change.size else 0.0,
                  mean_abs_change_k=float(np.abs(change).mean()) if change.size else 0.0,
                  largest_change_k=float(np.abs(change).max()) if change.size else 0.0)
    if q_start is not None:
        taken_q = own(humidity, q_start.shape, False)
        if taken_q is not None:
            q_value, q_ok = taken_q
            with np.errstate(invalid="ignore"):
                q_ok &= q_value >= 0.0
            # THE BREAKAGE THIS PREVENTS (hex-t2-night, 10 Dec 2026, woof hex 0.7.6 + rows hex-q2-sfcdiag-0706 and
            # hex-f000-t2-0706: the 96 -> 3 km Oklahoma zoom, convection_permitting, 2026-12-08 06Z from the hrrr-gfs
            # blended start). The first call's post-land 2 m humidity, qsfc - qfx/(rho*cqs2), comes from an exchange
            # that has not spun up: at f000 52,290 of 63,861 core land cells sat below both the lowest level's mixing
            # ratio and the skin's saturation value, by 0.93 g/kg on average (core q2 2.29 g/kg against qv1 3.05),
            # and 2 m dewpoint read -4.57 K against 190 ASOS where f001 read -1.14 K and the start file's own q2
            # (HRRR's) about 0. From the GFS start 11,237 cells, 0.32 g/kg. A 2 m mixing ratio lies between the
            # surface's and the lowest level's, and the surface's is at most saturation at the skin; from f001 on
            # the model keeps it there to within 0.1 g/kg. A first-call value is taken only between
            # min(qv1, qsat(skin - 2 K)) * (1 - HUMIDITY_SPREAD) and max(qv1, qsat(skin + 2 K)) * (1 + HUMIDITY_SPREAD)
            # (the 2 K of the temperature band above); elsewhere the start's 2 m humidity, at the held relative
            # humidity, stands.
            if vapour is None:
                vapour = arrays.get("qv")
            if skin is not None and vapour is not None:
                cells = q_start.size
                surface = np.asarray(skin, dtype=np.float64).reshape(-1)
                qv1 = _lowest_level(vapour, cells).astype(np.float64)
                psfc = np.asarray(surface_pressure, dtype=np.float64).reshape(-1)
                known = (np.isfinite(surface) & (surface > 100.0) & np.isfinite(qv1) & (qv1 >= 0.0)
                         & np.isfinite(psfc) & (psfc > 1.0e3))
                with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                    wet = _saturation_mixing_ratio(surface + TWO_METRE_SPREAD_K, psfc)
                    dry = _saturation_mixing_ratio(surface - TWO_METRE_SPREAD_K, psfc)
                    low = (np.minimum(qv1, dry) * (1.0 - HUMIDITY_SPREAD)).reshape(q_start.shape)
                    high = (np.maximum(qv1, wet) * (1.0 + HUMIDITY_SPREAD)).reshape(q_start.shape)
                    q_outside = q_ok & known.reshape(q_start.shape) & ((q_value < low) | (q_value > high))
                q_ok &= ~q_outside
                record["humidity_cells_outside_start_surface_layer"] = int(np.count_nonzero(q_outside))
            q_held = np.asarray(arrays[humidity])
            arrays[humidity] = np.ascontiguousarray(np.where(q_ok, q_value, q_held).astype(q_held.dtype))
            record["humidity_cells_from_first_call"] = int(np.count_nonzero(q_ok))
    return record


def _saturation_at_most(temperature: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """The smaller of the two saturation curves in use: the start programs' (Tetens) and the products' (Bolton)."""
    vapour = np.minimum(611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65)), 0.99 * pressure)
    return np.minimum(_saturation_mixing_ratio(temperature, pressure), 0.622 * vapour / (pressure - vapour))


def two_metre_of_the_start(arrays: dict[str, Any], init: Any, frame_t2: Any, *, temperature: str, humidity: str | None,
                           theta: Any, surface_pressure: Any, potential: str | None = None) -> dict[str, Any]:
    """f000's 2 m temperature is the start's own at the model's ground (``start_two_metre``); after
    :func:`two_metre_from_first_call`, whose values stand where the start has none. In place; returns the record.

    The 2 m humidity stays the first call's, which is nearer the stations' dew point, and is held at saturation at the
    2 m temperature: the two now come from different places, and a dew point above the temperature is no weather.
    ``frame_t2``: the frame's 2 m temperature as the start file gave it. ``potential``: the frame's 2 m potential
    temperature, kept in step with the temperature.
    """
    from .start_two_metre import own

    now = np.asarray(arrays[temperature])
    pressure = np.asarray(surface_pressure, dtype=np.float64).reshape(-1)
    value, why = (None, "the forecast names no start file") if init is None else own(
        init, frame_t2, _lowest_level(theta, now.size))
    record: dict[str, Any] = {"applied": value is not None, "scope": "f000 history frame only; the model state is unchanged"}
    if value is None:
        record["reason"] = why
        record["temperature"] = f"the forecast's first physics call: {why}"
    else:
        known = np.isfinite(value)
        out = np.where(known, value, now.reshape(-1)).astype(now.dtype).reshape(now.shape)
        change = (out.astype(np.float64) - now)[known.reshape(now.shape)]
        record.update(cells=int(known.sum()), cells_without=int((~known).sum()),
                      against_the_first_call_c={"mean": round(float(change.mean()), 2) if change.size else None,
                                                "mean_size": round(float(np.abs(change).mean()), 2) if change.size else None},
                      temperature="the start's own, moved from the source's ground height to the model's")
        arrays[temperature] = np.ascontiguousarray(out)
        if potential is not None and potential in arrays:
            before = np.asarray(arrays[potential])
            warm = (out.reshape(-1) * (1.0e5 / pressure) ** _KAPPA).reshape(before.shape)
            arrays[potential] = np.ascontiguousarray(np.where(known.reshape(before.shape), warm, before), dtype=before.dtype)
    if humidity is not None and humidity in arrays:
        q = np.asarray(arrays[humidity])
        # One unit in the last place down, so that the value written is not rounded up past saturation.
        most = np.nextafter(_saturation_at_most(np.asarray(arrays[temperature], dtype=np.float64).reshape(-1),
                                                pressure).astype(q.dtype), q.dtype.type(0)).reshape(q.shape)
        with np.errstate(invalid="ignore"):
            above = q > most
        arrays[humidity] = np.ascontiguousarray(np.where(above, most, q), dtype=q.dtype)
        record["dew_point_held_to_the_temperature_cells"] = int(np.count_nonzero(above))
        record["humidity"] = "the forecast's first physics call, at most saturation at the 2 m temperature"
    return record


def hour_0_line(record: Mapping[str, Any], cells: int) -> str:
    """What a forecast's log says of its hour 0."""
    held = record.get("dew_point_held_to_the_temperature_cells")
    left = record.get("cells_without")
    return (f"HOUR 0 2 m temperature: {record['temperature']}"
            + (f" ({left:,} cells outside the source take the first physics call's)" if left else "")
            + ("" if held is None else f"; dew point: the first physics call's, held to the temperature in {held:,} of "
                                       f"{cells:,} cells"))
