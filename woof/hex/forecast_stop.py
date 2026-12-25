"""What a run says when the forecast goes unstable: when, where, how strong, and the step to try next.

THE BREAKAGE THIS PREVENTS (0.7.13): a forecast that blew up ended on ``v8.4.1 CUDA validation flag refused the outer step
before publish: flag=1, time_seconds=17280.0`` (a Python traceback on the MPAS suites), and the region, global and ensemble
status said ``the forecast stage exited 1``. Neither names the hour, the place or anything to change.

Both routes take the winds of the step whose check failed (:func:`of_checked_step`), or measure the state still on the
card where no check kept them (:func:`measure`), write ``forecast-stopped.json`` beside the frames
(:func:`stop`) and raise :class:`ForecastStopped`, whose text is the one sentence every outer command repeats
(:func:`words`). The checks themselves are unchanged.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import MpasPortError

NAME = "forecast-stopped.json"
#: Vertical wind, m/s, over which a state counts as unstable when another check (an output field, a scheme) stopped the
#: run first. Under the driver's own 200 m/s refusal; the strongest storms observed hold about 50 to 60 m/s.
UNSTABLE_VERTICAL_M_S = 100.0


class ForecastStopped(MpasPortError, FloatingPointError):
    """The forecast went unstable. A failed run (exit 1), not a refused request (exit 2)."""

    exit_code = 1

    def __init__(self, sentence: str, report: Mapping[str, Any] | None = None) -> None:
        super().__init__(sentence)
        self.report = dict(report or {})


def next_step(dt: float) -> float:
    """The step to try after ``dt``: the longest at or under three quarters of it that divides an hour evenly."""
    limit = 0.75 * float(dt)
    for seconds in range(int(math.floor(limit)), 0, -1):
        if 3600 % seconds == 0:
            return float(seconds)
    return 3600.0 / math.ceil(3600.0 / limit)


def _place(lat: float, lon: float) -> str:
    lon = (float(lon) + 180.0) % 360.0 - 180.0
    return f"{abs(lat):.2f}{'N' if lat >= 0 else 'S'} {abs(lon):.2f}{'E' if lon >= 0 else 'W'}"


def _speed(value: float) -> str:
    return "over 1,000 m/s" if abs(value) > 1000.0 else f"{abs(value):.0f} m/s"


def _peak(cp: Any, field: Any, solve: int | None) -> tuple[float, int, int, int, int, int]:
    """(signed value, level, column) of the largest finite magnitude, then (count, level, column) of the elements that
    hold no number. Level by level on the card, so a nearly full card needs one level's scratch, read back once."""
    rows = []
    for level in range(int(field.shape[0])):
        row = field[level] if solve is None else field[level, :solve]
        good = cp.isfinite(row)
        size = cp.where(good, cp.abs(row), -1.0)
        at = cp.argmax(size)
        rows.append(cp.stack([size[at].astype("d"), cp.where(good[at], row[at], 0.0).astype("d"), at.astype("d"),
                              (~good).sum().astype("d"), cp.argmin(good).astype("d")]))
    table = cp.stack(rows)
    table = table.get() if hasattr(table, "get") else table
    best = int(table[:, 0].argmax())
    bad = [index for index in range(len(table)) if table[index, 3] > 0]
    first = bad[0] if bad else -1
    return (float(table[best, 1]), best, int(table[best, 2]), int(table[:, 3].sum()), first,
            int(table[first, 4]) if bad else -1)


def measure(atmosphere: Any, cp: Any, *, solve_cells: int | None = None, solve_edges: int | None = None) -> dict[str, Any]:
    """The strongest vertical and horizontal wind the card still holds, where, and how much of it is not a number."""
    w, level, cell, bad_w, bad_level, bad_cell = _peak(cp, atmosphere.saved.vertical_velocity, solve_cells)
    u, _, _, bad_u, _, _ = _peak(cp, atmosphere.saved.normal_velocity, solve_edges)
    if abs(w) < UNSTABLE_VERTICAL_M_S and bad_w:
        level, cell = bad_level, bad_cell    # the finite winds around the hole are ordinary: name the hole
    return _found(atmosphere, w, level, cell, u, bad_w + bad_u)


def of_checked_step(atmosphere: Any, winds: Mapping[str, Any]) -> dict[str, Any] | None:
    """The same from the winds the check of one step kept (``cuda_solve_region_v841.FieldEnvelope`` of
    ``vertical_velocity`` and ``normal_velocity``); of ``atmosphere`` only the mesh and the heights are read.

    THE BREAKAGE THIS PREVENTS (0.7.15): a check is read while the next step runs, so the state on the card is then up
    to one step further. The message named the checked step's hour with the later state's place and winds."""
    w, u = winds.get("vertical_velocity"), winds.get("normal_velocity")
    if not hasattr(w, "strongest") or not hasattr(u, "strongest"):
        return None
    at = w.hole if w.holes and not abs(w.strongest) >= UNSTABLE_VERTICAL_M_S else w[3]
    level, cell = divmod(int(at), w.columns)
    return _found(atmosphere, _finite(w.strongest), level, cell, _finite(u.strongest), w.holes + u.holes)


def _finite(value: float) -> float:
    return math.copysign(1.0e30, value) if math.isinf(value) else float(value)


def _found(atmosphere: Any, w: float, level: int, cell: int, u: float, bad: int) -> dict[str, Any]:
    mesh, zgrid = atmosphere.mesh, atmosphere.vertical.zgrid
    return {"lat": round(math.degrees(float(mesh.lat_cell[cell])), 3), "lon": round(math.degrees(float(mesh.lon_cell[cell])), 3),
            "cell": int(cell), "level": int(level), "height_m": round(float(zgrid[min(level, int(zgrid.shape[0]) - 1), cell])),
            "vertical_wind_m_s": round(w, 2), "wind_m_s": round(abs(u), 2), "values_not_a_number": int(bad)}


def unstable(found: Mapping[str, Any]) -> bool:
    return bool(found["values_not_a_number"]) or abs(found["vertical_wind_m_s"]) >= UNSTABLE_VERTICAL_M_S


def sentence(report: Mapping[str, Any]) -> str:
    hour, dt = float(report["forecast_hour"]), float(report["dt_seconds"])
    text = f"the forecast went unstable at forecast hour {hour:.2f} (step {int(report['step'])})"
    if report.get("lat") is not None:
        updraft = "downdraft" if report["vertical_wind_m_s"] < 0 else "updraft"
        text += (f" near {_place(report['lat'], report['lon'])}, {report['height_m'] / 1000.0:.1f} km above sea level: "
                 f"strongest {updraft} {_speed(report['vertical_wind_m_s'])}, strongest wind {_speed(report['wind_m_s'])}")
    text += f". The step was {dt:g} s; try --dt {float(report['next_dt_seconds']):g}"
    return text + ". The frames written before it are complete."


def stop(out: Any, error: BaseException, *, step: int, dt: float, model_seconds: float, atmosphere: Any = None,
         cp: Any = None, solve_cells: int | None = None, solve_edges: int | None = None,
         winds: Mapping[str, Any] | None = None) -> BaseException:
    """The error to raise for ``error``: a :class:`ForecastStopped` with its record written, or ``error`` itself when the
    model state is sound and something else stopped the run. ``dt`` is the step the user can set. ``winds``: what the
    check of ``step`` kept (:func:`of_checked_step`); without it the state on the card is measured."""
    if isinstance(error, (ForecastStopped, MemoryError)) or (type(error).__module__ or "").startswith("cupy"):
        return error
    report: dict[str, Any] = {"schema": "gpuwm-hex.forecast-stopped/v1", "step": int(step),
                              "forecast_hour": float(model_seconds) / 3600.0, "model_seconds": float(model_seconds),
                              "dt_seconds": float(dt), "next_dt_seconds": next_step(dt),
                              "check": f"{type(error).__name__}: {error}"[:2000]}
    try:
        found = None if atmosphere is None or winds is None else of_checked_step(atmosphere, winds)
        if found is None and atmosphere is not None:
            found = measure(atmosphere, cp, solve_cells=solve_cells, solve_edges=solve_edges)
    except Exception as failure:  # the place is an extra: the check that stopped the run is the cause either way
        found, report["place_unread"] = None, f"{type(failure).__name__}: {failure}"[:400]
    if not numerical(error) and (found is None or not unstable(found)):
        return error
    report.update(found or {})
    report["sentence"] = sentence(report)
    try:
        Path(out).mkdir(parents=True, exist_ok=True)
        with open(Path(out) / NAME, "x", encoding="utf-8") as handle:   # ranks: the first to stop names the place
            handle.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    except OSError:
        pass
    return ForecastStopped(report["sentence"], report)


def exit_hook(out: Any, where: Any, record: Any = None):
    """An ExitStack exit callback: replace the error that ends a forecast loop with its :func:`stop`.

    ``where(error)`` returns stop()'s keywords; ``record(report)`` puts the report in the run's own receipt."""
    def leave(kind: Any, error: Any, trace: Any) -> bool:
        if isinstance(error, Exception):
            said = stop(out, error, **where(error))
            if said is not error:
                if record is not None:
                    record(said.report)
                raise said from error
        return False
    return leave


def numerical(error: BaseException | None) -> bool:
    """Whether a floating-point check is what ended the run, through any wrapper raised over it."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, FloatingPointError):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


def at_door(out: Any, error: BaseException, *, dt: float | None = None) -> ForecastStopped | None:
    """The forecast command's own look at a run that raised: the stop it recorded (a rank or class process's too), or,
    when only a numerical check's text came back, its step and hour without the place. None for any other error."""
    if isinstance(error, ForecastStopped):
        return error
    found = read(out)
    if found is not None:
        return ForecastStopped(str(found["sentence"]), found)
    if not numerical(error) or not dt:
        return None
    import re
    text, cause = str(error), error.__cause__ or error.__context__
    text = text if cause is None else f"{text} {cause}"
    step, clock = re.search(r"\bstep (\d+)", text), re.search(r"time_seconds=([0-9.]+)", text)
    if step is None and clock is None:
        return None
    seconds = float(step.group(1)) * float(dt) if step else float(clock.group(1).rstrip(".")) + float(dt)
    said = stop(out, error if isinstance(error, FloatingPointError) else FloatingPointError(text),
                step=round(seconds / float(dt)), dt=float(dt), model_seconds=seconds)
    return said if isinstance(said, ForecastStopped) else None


def read(out: Any) -> dict[str, Any] | None:
    try:
        value = json.loads((Path(out) / NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) and value.get("sentence") else None


def forget(out: Any) -> None:
    """A new run in this folder starts without an earlier run's record."""
    if out is not None:
        try:
            os.unlink(Path(out) / NAME)
        except OSError:
            pass


def words(where: Any) -> str | None:
    """The sentence of a forecast that stopped, for an outer command's status: ``where`` is the forecast's folder or its
    command line (its ``--out``). The step to try is named the way those commands take it. None when it did not stop so."""
    if isinstance(where, Sequence) and not isinstance(where, (str, bytes)):
        argv = [str(item) for item in where]
        where = argv[argv.index("--out") + 1] if "--out" in argv[:-1] else None
    found = None if where is None else read(where)
    return None if found is None else str(found["sentence"]).replace("try --dt ", "try --forecast-arg=--dt=")
