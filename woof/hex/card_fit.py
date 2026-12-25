"""Global mesh predictions and process-scoped whole-run measurements.

Memory comes from device_admission. Runtime extrapolates, by cell-steps, a
whole run measured on the same physics route, card and card count, and is
explicitly not a measurement of the new geometry.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

from .errors import MpasPortError
from . import host_fit


#: Headroom over the measured whole-run curve. The curve passes through each
#: run's sampled peak, which a 1 s sampler can miss by a subsecond spike, and
#: runs between two measured sizes are interpolated. 10 % puts every measured
#: run of today's build 10-12 % under its prediction (tests/test_global_vr_mesh_plan.py
#: test_shipped_curve_lands_10_to_15_percent_over_every_measured_run).
WHOLE_RUN_MARGIN = 0.10


def whole_run_curve(rows: Sequence[Mapping[str, Any]], count: int, *,
                    base_mib: Any, below_shape_mib: Any = None) -> dict[str, Any] | None:
    """Peak MiB from this card's measured whole runs, plus WHOLE_RUN_MARGIN.

    THE BREAKAGE IT PREVENTS (WOOF run-controls, 2026-10-24): the nearest run
    at or below a size was held CONSTANT below the smallest run, so an
    80 -> 5 km zoom globe of 128,942 cells was priced at 25,272 MiB (the
    216,189-cell run) and peaked at 13,036 MiB; a 52,618-cell globe was priced
    the same and peaked at 7,472 MiB. Quotes, refusals and card leases were
    sized 2-3.4x too big. Before that, the largest floor over every run priced
    the 581,895-cell globe at 68.0 GB against 44,450 MiB (feasibility defect 3).

    Two or more runs: straight between neighbouring measured runs (peaks made
    non-decreasing in cells), the first segment's slope below the smallest and
    the last segment's slope past the largest. One run: below its size, the
    ``below_shape_mib(cells, run)`` curve (a profile's plain suite, route_floor;
    ``run`` None prices the plan's card) scaled by the run's ratio to it at the
    run's own size, card and card memory, else device_admission's own slope
    through it; cell-linear above
    (the old anchor's conservative side). Derived between and past the
    measured sizes, not measured there.

    THE BREAKAGE THE SHAPE ARM PREVENTS (mesh-gen-fast, RTX 4090,
    2026-10-29): the hrrr-like-aerosol default has one one-card run (286,530
    cells, 44,989 MiB) and device_admission's WOOF-ArWen slope through it is ~49 KB
    per cell, so it left a ~33 GiB intercept: 124,855 cells were priced at
    41,960.5 MiB required, 60,000 at 38,300 and 40,000 at 37,094, and no
    custom mesh worth running was admitted on a 24 GB card. The plain suite's
    own curve falls ~84 KB per cell toward its measured small runs (40,962
    cells: 12,664 MiB), and a profile only adds per-cell fields to it.
    """
    if not rows:
        return None
    by_cells: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        cells = int(row["cells"])
        if cells not in by_cells or row["peak_process_vram_mib"] > by_cells[cells]["peak_process_vram_mib"]:
            by_cells[cells] = row
    points = sorted(by_cells.values(), key=lambda row: row["cells"])
    xs = [float(row["cells"]) for row in points]
    ys: list[float] = []
    for row in points:
        ys.append(max([float(row["peak_process_vram_mib"]), *ys[-1:]]))
    x = float(count)
    if len(points) == 1:
        anchor_shape = here_shape = None
        if x <= xs[0] and below_shape_mib is not None:
            # The ratio like for like: the plain suite on the run's own card and card memory; the shape on the plan's.
            anchor_shape = below_shape_mib(int(xs[0]), points[0])
            here_shape = below_shape_mib(count, None)
        if x <= xs[0] and anchor_shape and here_shape and anchor_shape > 0 and here_shape > 0:
            ratio = ys[0] / anchor_shape
            curve = here_shape * ratio
            basis = (f"one measured whole run: below its size the plain suite's curve times the run's ratio to it "
                     f"on its own card and card memory at its size ({ys[0]:,.0f} / {anchor_shape:,.0f} MiB = {ratio:.4f})")
        elif x <= xs[0]:
            curve = ys[0] + float(base_mib(count)) - float(base_mib(int(xs[0])))
            basis = "one measured whole run: device_admission's slope through it below its size"
        else:
            curve = ys[0] * x / xs[0]
            basis = "one measured whole run: cell-linear past its size"
    elif x > xs[-1] and xs[-2] > 0.75 * xs[-1] and xs[0] <= 0.75 * xs[-1]:
        # Past the largest run when its neighbour is close: the steepest of the last segment and the chords into the
        # largest run from the runs with at most three quarters of its cells.  THE BREAKAGE IT PREVENTS (uniform
        # MPAS-physics globes on one 96 GB card, 2026-11-15): two runs a few per cent apart (654,432 and 700,362
        # cells, whose peaks differ by run-to-run spread as much as by size) make a last segment of 0.028 MiB a cell,
        # a third of what the route holds between 60 and 29 km, and would admit a 22 km globe one card cannot fit.
        # A curve whose last two runs are spread out keeps its last segment, as before.
        slope = max([(ys[-1] - ys[-2]) / (xs[-1] - xs[-2]),
                     *((ys[-1] - y) / (xs[-1] - xi) for xi, y in zip(xs, ys) if xi <= 0.75 * xs[-1])])
        curve = ys[-1] + slope * (x - xs[-1])
        basis = "the steepest chord into the largest run past it (its neighbour is close)"
    else:
        segment = next((i for i in range(1, len(xs)) if x <= xs[i]), len(xs) - 1)
        x0, x1, y0, y1 = xs[segment - 1], xs[segment], ys[segment - 1], ys[segment]
        curve = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        basis = ("straight between the measured whole runs" if xs[0] <= x <= xs[-1] else
                 "the first measured segment's slope below the smallest run" if x < xs[0] else
                 "the last measured segment's slope past the largest run")
    nearest = min(points, key=lambda row: abs(math.log(x / float(row["cells"]))))
    floor = max(0.0, curve) * (1.0 + WHOLE_RUN_MARGIN)
    return {"observation": dict(nearest), "observations": [row["id"] if "id" in row else row.get("receipt_sha256")
                                                           for row in points],
            "curve_mib": round(curve, 3), "margin_fraction": WHOLE_RUN_MARGIN,
            "floor_mib": round(floor, 3),
            "basis": f"{basis}, plus {WHOLE_RUN_MARGIN:.0%}; derived at other sizes, not measured there"}


#: THE BREAKAGE IT PREVENTS (box VRFS, 8 x RTX 5090, woof hex 0.4.9, 2026-10-28): the plan priced every globe from
#: the whole runs in card-fit-observations.v1.json whatever physics it would run, and every run there was an ArWen-
#: route run (hex 0.4.3 and 0.4.4, before MPAS physics became the default in 0.4.6).  The 119,691-cell 96 -> 3 km zoom
#: globe on the default MPAS physics was priced at a 13,821 MiB peak and peaked at 19,187 MiB; the 286,530-cell one was
#: priced at 31,865 MiB and ran one card out of memory at its first microphysics step needing at least 33,580 MiB.  The
#: plan also had no card count: priced against two cards' memory (--vram-gib 64), the 417,810-cell globe "fit" and
#: ran both cards out of memory at the first physics step.  So a plan is priced from the whole runs of the physics it
#: runs (route and suite) and, per card, at the card count it runs on (``cards``).
#:
#: Statuses a whole-run row may carry: a completed run (its sampled per-card peak) and a run that stopped out of
#: memory (``at_least_mib``: what the card held plus the request that failed, a floor on the real need).
CURVE_STATUSES = ("complete", "out_of_memory")

#: Statuses a row's minutes are read from: completed runs, and ``runtime`` rows, whole runs measured for their minutes
#: only, whose peak no memory curve takes (CURVE_STATUSES leaves them out).
#:
#: THE BREAKAGE THEY PREVENT (woof hex 0.7.1 to 0.7.7): neither gfs_v17, the global default from GFS, nor tempo_edmf had
#: a timed row, so a plan quoted their minutes from the ArWen route's other suites (a 60 km globe on one 96 GB card at
#: arwen_mpas_column's 21.5 s a forecast hour, where gfs_v17 runs 3.28).  As ``complete`` rows their peaks would also
#: have entered the ArWen route's memory curve, which prices that route's other suites on the card.  And a ``runtime``
#: row prices its own suite alone: lent to another suite, gfs_v17's binary32 rate would quote a morrison globe at a
#: sixth of the rate it has been quoted at, and its cold startup would be taken off another suite's whole run.
RUNTIME_STATUSES = ("complete", "runtime")

#: THE BREAKAGE IT PREVENTS (hex 0.4.10 review, 2026-10-29): the default under 10 km is convection_permitting with the
#: hrrr-like-aerosol profile (physics-default.v1.json: aerosol Thompson, three more transported scalars nc/nifa/nwfa, the aerosol workspace), but the plan priced plain
#: convection_permitting, so on the r700 zoom globe it printed "convection_permitting ... 28,715 MiB per card" for a
#: forecast that ran the aerosol profile.  A profile is priced from its own whole runs (rows carry ``profile``), and
#: never below its plain suite's price (a profile only adds fields).  Rows with no ``profile`` are the plain suite.


def _shipped_document() -> dict[str, Any]:
    return json.loads((Path(__file__).with_name("data") / "card-fit-observations.v1.json").read_text(encoding="utf-8"))


def shipped_observations() -> list[dict[str, Any]]:
    return list(_shipped_document()["observations"])


def card_speed(card: str) -> float | None:
    """How fast a card runs a forecast, for a ratio between two cards (``card_speed`` of the observations file); None for
    a card with no row."""
    row = _shipped_document()["card_speed"]["cards"].get(str(card))
    return None if row is None else math.sqrt(float(row["memory_gb_s"]) * float(row["multiprocessors"]))


def release_factor(row: Mapping[str, Any]) -> float:
    """What later releases took off this run's hourly rate (``release_speed`` of the observations file), 1.0 for none."""
    for item in _shipped_document()["release_speed"]["routes"]:
        if (item["route"] == row.get("route") and str(row.get("door_version") or "").startswith(item["door_version"])):
            return float(item["factor"])
    return 1.0


#: THE BREAKAGE CARD CAPACITY PREVENTS (hex 0.4.10 review, eight-card system 2026-10-29): a run's peak is the memory its
#: processes held, and a hex process holds more on a card with room to spare: device_memory_release keeps idle pool
#: sets while 15 % of the card is free, and several schemes size their tiles from the free memory (RRTMG, MYNN, GF).
#: The 2-card aerosol r700 row (30,813 MiB, measured on 96 GB cards) priced 2 x RTX 5090 at 33,894 MiB per card and
#: refused it, where the same run held to a 5090's 32,607 MiB ran (card-fit-observations: the card_capacity_mib row).
#: So at each size a plan takes the runs measured with the card memory nearest its own card's from above (else the
#: most below); a row's capacity is ``card_capacity_mib`` when the run was held to less than its card, else its card's.


def row_capacity_mib(row: Mapping[str, Any]) -> float:
    """The device memory a measured run had on each card: ``card_capacity_mib``, else its card's nameplate."""
    if row.get("card_capacity_mib") is not None:
        return float(row["card_capacity_mib"])
    from .mesh_point import CARD_ALIASES

    for key, _generator, nameplate in CARD_ALIASES.values():
        if key == str(row.get("card")):
            return float(nameplate)
    return math.inf


#: How far below a plan's card memory a held run still counts as measured on that card: a card's nameplate and the
#: total its driver reports differ (an RTX 4090: 24,576 vs 24,564 MiB).
HELD_CAPACITY_TOLERANCE = 0.01


def _by_capacity(points: Sequence[dict[str, Any]], capacity_mib: float) -> tuple[list[dict[str, Any]], list[float]]:
    """At each size, the completed runs measured with the smallest card memory at or above ``capacity_mib`` (else
    the largest below it); out-of-memory floors are kept whatever card they ran on (a floor on the need anywhere).
    A run held below its card (``card_capacity_mib``) never prices a card with more memory than it had: it is a
    measurement of that memory only, and a hex process holds more where there is room (THE BREAKAGE IT PREVENTS,
    mesh-gen-fast 2026-10-29: the 124,859-cell aerosol run held to a 4090's 24,564 MiB peaked at 18,916 MiB, which
    a 5090 or a 96 GB card would have taken as its price at that size).
    Returns the kept points and the capacities the completed ones were measured with."""
    groups: dict[int, list[dict[str, Any]]] = {}
    kept = [row for row in points if row["status"] != "complete"]
    for row in points:
        if row["status"] == "complete":
            held = row.get("card_capacity_mib")
            if held is not None and float(held) < float(capacity_mib) * (1.0 - HELD_CAPACITY_TOLERANCE):
                continue
            groups.setdefault(int(row["cells"]), []).append(row)
    used: set[float] = set()
    for rows in groups.values():
        capacities = {row_capacity_mib(row) for row in rows}
        above = sorted(value for value in capacities if value >= capacity_mib)
        pick = above[0] if above else max(capacities)
        used.add(pick)
        kept += [row for row in rows if row_capacity_mib(row) == pick]
    return kept, sorted(used)


def run_physics(suite: str | None = None, route: str | None = None, *, profile: str | None = None,
                finest_dx_m: float | None = None) -> tuple[str, str, str | None]:
    """The (route, suite, profile) a plan prices: as named, else the hex default the forecast will take on a mesh of
    this finest spacing (physics_default: the storm physics and its profile under 10 km)."""
    from . import physics_default
    from .physics_suites import mpas_suite_names

    if suite is None:
        if route not in (None, "mpas"):
            return str(route), physics_default.arwen_suite(), None
        rule = physics_default.default_rule(finest_dx_m)
        return "mpas", str(rule["suite"]), (profile if profile is not None else rule.get("profile"))
    if route is None:
        route = "mpas" if suite in mpas_suite_names() else "arwen"
    return str(route), str(suite), profile


def _rank_rows(rows: Sequence[Mapping[str, Any]], levels: int) -> list[dict[str, Any]]:
    """Whole-run rows as curve points: columns per card (at ``levels``-level equivalence) against the per-card peak
    (an out-of-memory row's floor)."""
    out = []
    for row in rows:
        cards = max(1, int(row.get("cards", 1)))
        peak = row["peak_process_vram_mib"] if row["status"] == "complete" else row["at_least_mib"]
        columns = float(row["cells"]) / cards * float(row["levels"]) / float(levels)
        out.append({**row, "cells": int(math.ceil(columns)), "peak_process_vram_mib": float(peak),
                    "global_cells": int(row["cells"]), "cards": cards})
    return out


def _arwen_suite_has_runs(suite: str | None) -> bool:
    """Whether ``suite`` has measured one-card whole runs of its own on the WOOF-ArWen route (the door's price)."""
    from .device_admission import ARWEN_ROUTE_RUN_PEAKS, admission_suite

    priced = admission_suite(suite)
    return priced is not None and any(peak.suite == priced and peak.ranks == 1 for peak in ARWEN_ROUTE_RUN_PEAKS)


def route_floor(observations: Sequence[Mapping[str, Any]], columns: int, *, card: str, levels: int, route: str,
                suite: str, cards: int, base_mib: Any, other_suites: bool = False,
                profile: str | None = None, capacity_mib: float | None = None) -> dict[str, Any] | None:
    """The whole-run floor of one card's peak, from the runs of this physics in this card regime, or None.

    The WOOF-ArWen route keeps its rule: this card's completed runs at this level count (its device_admission row is a
    per-card WOOF-ArWen measurement), of this suite only when it has measured runs of its own (:func:`_arwen_suite_has_runs`).  Every other route is priced only from its own runs, since device_admission's rows
    are WOOF-ArWen rows: this suite's (with ``other_suites``, the route's other suites' when this one has none), at this
    level count (else scaled by levels), on this card when it has two or more, else on every card; one card
    (``cards`` 1) and same-host ranks (``cards`` > 1, a rank's peak against its columns ``cells / cards``) are
    separate regimes, since a rank holds more than one card's loop at the same columns.  The curve is the completed
    runs' curve, never below the curve through the completed runs and the out-of-memory floors.  A ``profile`` (an
    experiment profile over the suite, e.g. hrrr-like-aerosol) takes only the runs that carried it; ``None`` takes
    only the plain suite's runs.  With ``capacity_mib`` (the card memory the plan prices), each size takes the runs
    measured with the card memory nearest it from above, else the most below (``_by_capacity``)."""
    multi = int(cards) > 1
    rows = [row for row in observations
            if str(row.get("route", "arwen")) == route and row["status"] in CURVE_STATUSES
            and (int(row.get("cards", 1)) > 1) == multi]
    notes = []
    if route == "arwen":
        chosen = [row for row in rows if row["card"] == card and row["levels"] == levels
                  and row["status"] == "complete"]
        if _arwen_suite_has_runs(suite):
            # THE BREAKAGE IT PREVENTS (woof hex 0.7.7, the site's rrfs_v2_dev zoom order, 12 Dec 2026): this rule
            # took the card's ArWen runs of ANY suite, so on a 32 GB card the 650 km core (284,384 cells) was priced
            # from one arwen_mpas_column run of hex 0.4.4 (128,942 cells, 13,036 MiB) carried cell-linear through zero
            # cells: 33,383 MiB, while the forecast door asked 20,146 for the same member; rrfs_v2_dev's own runs (a
            # 96 GB card held 35,933 MiB at that size) are what both now ask from.
            # A suite with measured one-card runs of its own (device_admission.ARWEN_ROUTE_RUN_PEAKS, which predict
            # holds every ArWen plan to) is priced from them, never from another suite's.
            chosen = [row for row in chosen if row.get("suite") == suite]
    else:
        chosen = [row for row in rows if row.get("suite") == suite and row.get("profile") == profile]
        if not chosen and other_suites:
            chosen = rows
            if rows:
                notes.append(f"no whole run of {suite}: the {route} route's other suites")
        exact = [row for row in chosen if row["levels"] == levels]
        if not exact and chosen:
            notes.append(f"no whole run at {levels} levels: runs at other level counts scaled by levels")
        chosen = exact or chosen
        here = [row for row in chosen if row["card"] == card]
        if len(here) < 2 and len(here) < len(chosen):
            notes.append("fewer than two runs on this card: runs on every card")
        else:
            chosen = here
    if not chosen:
        return None
    points = _rank_rows(chosen, levels)
    capacities = sorted({row_capacity_mib(row) for row in points if row["status"] == "complete"})
    if capacity_mib is not None:
        before = len(points)
        points, capacities = _by_capacity(points, float(capacity_mib))
        if len(points) < before:
            notes.append(f"at each size the runs measured with the card memory nearest {float(capacity_mib):,.0f} MiB "
                         f"({', '.join(f'{value:,.0f}' for value in capacities)} MiB)")
    finished = [row for row in points if row["status"] == "complete"]
    below_shape = None
    if profile is not None and route != "arwen":
        # A profile with one run in this regime is shaped below it by its plain suite's curve (whole_run_curve).
        def below_shape(at_columns: int, run: Mapping[str, Any] | None) -> float | None:
            # ``run``: the profile's own run (its card and card memory); None: the plan's card and memory.
            plain = route_floor(observations, int(math.ceil(at_columns)), levels=levels, route=route, suite=suite,
                                cards=cards, base_mib=base_mib,
                                card=card if run is None else str(run["card"]),
                                capacity_mib=capacity_mib if run is None else row_capacity_mib(run))
            return None if plain is None else float(plain["curve_mib"])
    curves = [whole_run_curve(rows, columns, base_mib=base_mib, below_shape_mib=below_shape)
              for rows in (finished, points) if rows]
    curve = max(curves, key=lambda value: value["curve_mib"])
    curve["capacities_mib"] = capacities
    # The columns per card the runs behind the curve were measured at (outside them the curve is derived).
    curve["columns_range"] = [min(int(row["cells"]) for row in points), max(int(row["cells"]) for row in points)]
    curve["regime"] =f"same-host ranks, {columns:,} columns per card" if multi else "one card"
    curve["physics"] = {"route": route, "suite": suite, **({"profile": profile} if profile is not None else {})}
    curve["out_of_memory_floors"] = [row.get("id") for row in points if row["status"] == "out_of_memory"]
    if notes:
        curve["basis"] += "; " + "; ".join(notes)
    return curve


def rank_excess(observations: Sequence[Mapping[str, Any]], *, route: str) -> dict[str, Any] | None:
    """The largest measured ratio of a same-host rank's peak to its own physics' one-card curve at its columns.

    For a suite no multi-card run has measured: its one-card curve at a rank's columns, times this ratio, so a rank
    is never priced as one card's loop (measured 2026-10-28: a 143,265-column rank peaked 1.23x the one-card curve)."""
    from . import device_admission as admission

    worst = None
    for row in observations:
        if (str(row.get("route", "arwen")) != route or int(row.get("cards", 1)) <= 1
                or row["status"] != "complete"):
            continue
        columns = int(math.ceil(float(row["cells"]) / int(row["cards"])))
        model = admission.model_for_card(admission.KNOWN_CARDS[str(row["card"])], "global", levels=int(row["levels"]))
        single = route_floor(observations, columns, card=row["card"], levels=int(row["levels"]), route=route,
                             suite=str(row.get("suite")), cards=1, profile=row.get("profile"),
                             capacity_mib=row_capacity_mib(row),
                             base_mib=lambda cells, model=model: model.predict_bytes(cells) / admission.MIB)
        if single is None or single["curve_mib"] <= 0:
            continue
        ratio = float(row["peak_process_vram_mib"]) / single["curve_mib"]
        if worst is None or ratio > worst["ratio"]:
            worst = {"ratio": round(ratio, 4), "observation": row.get("id"), "columns": columns,
                     "one_card_curve_mib": single["curve_mib"]}
    return worst


def profile_excess(observations: Sequence[Mapping[str, Any]], *, route: str, suite: str,
                   profile: str) -> dict[str, Any] | None:
    """The largest measured ratio of a run of ``profile`` to its plain suite's curve at the same columns and card
    regime: what a profile with no run in some regime is priced at over its plain suite there.

    Only like for like where it can be: a profile run is set against plain runs measured with the same card memory
    (``row_capacity_mib``), since a roomy card's peak carries kept idle pool sets and free-sized tiles a tight card's
    does not (eight-card system 2026-10-29: 96 GB aerosol rows against 32 GB plain rows read 1.18x).  With no such pair, the
    ratios across card sizes, labelled."""
    from . import device_admission as admission

    worst = like = None
    for row in observations:
        if (str(row.get("route", "arwen")) != route or row.get("suite") != suite or row.get("profile") != profile
                or row["status"] != "complete"):
            continue
        cards = max(1, int(row.get("cards", 1)))
        columns = int(math.ceil(float(row["cells"]) / cards))
        capacity = row_capacity_mib(row)
        model = admission.model_for_card(admission.KNOWN_CARDS[str(row["card"])], "global", levels=int(row["levels"]))
        plain = route_floor(observations, columns, card=row["card"], levels=int(row["levels"]), route=route,
                            suite=suite, cards=cards, capacity_mib=capacity,
                            base_mib=lambda cells, model=model: model.predict_bytes(cells) / admission.MIB)
        if plain is None or plain["curve_mib"] <= 0:
            continue
        ratio = float(row["peak_process_vram_mib"]) / plain["curve_mib"]
        entry = {"ratio": round(ratio, 4), "observation": row.get("id"), "columns": columns, "cards": cards,
                 "plain_curve_mib": plain["curve_mib"], "card_capacity_mib": capacity,
                 "plain_capacities_mib": plain["capacities_mib"]}
        if plain["capacities_mib"] == [capacity] and (like is None or ratio > like["ratio"]):
            like = entry
        if worst is None or ratio > worst["ratio"]:
            worst = entry
    if like is not None:
        return like
    if worst is not None:
        worst["basis"] = "no profile run on the card memory of a plain run: the ratio across card sizes"
    return worst


#: THE BREAKAGE THE RUNTIME KEYS PREVENT (hex 0.4.10 review, eight-card system 2026-10-29): the runtime took only the one-card
#: rows of global-runs' measured_seconds_per_forecast_hour, all ArWen-route x1 globes at the YSU arms' 300 s step, for
#: every route and card count.  The r700 96 -> 3 km zoom globe on 2 RTX PRO 6000s (MPAS route, the 0.4.10 default) was
#: priced 626.66 s for 1 h against 173.4 s measured (+261 %), and 2 and 4 cards both printed 7,517 s for 12 h.  A rate
#: now comes only from a whole run of the same route at the same card count (that suite and profile's own runs first),
#: never another route's.
#: THE BREAKAGE SCALING PREVENTS (hex 0.7.15 plan, 20 December 2026): a 24 h run of a 163,272-cell 96 -> 3 km zoom
#: globe on one RTX 5090 was quoted 6,276.7 s, where a 149,322-cell one at the same 18 s step took 2,112 s: the one run
#: on that card was one forecast hour with its start-up in it, times 24.  And on a 24 GB card the plan printed "no
#: measured rate".  A run too short to tell its start-up from its hours now gives way to a run that does, and a card with
#: no run takes the same suite's run on another card by the two cards' speed (card_speed), said in the basis.
RUNTIME_SHORT_HOURS = 3.0


def _tells_startup_apart(row: Mapping[str, Any]) -> bool:
    return bool(row["startup_separated"]) or row["hours"] is None or float(row["hours"]) > 4 * RUNTIME_SHORT_HOURS


def runtime_rows(observations: Sequence[Mapping[str, Any]], table: Mapping[str, Any], *, card: str,
                 card_name: str) -> list[dict[str, Any]]:
    """Every measured whole-run forecast rate, keyed by route, suite, profile, card and card count.

    From the whole-run observations (fast numerics, RUNTIME_STATUSES) that carry a forecast-stage wall: ``runtime`` (the
    steady per-hour rate and the whole run's wall, so startup is measured apart; ``startup_note``: what the run's startup
    held that a later run's does not) or ``forecast_wall_seconds`` over
    ``hours`` (startup not separated from the hourly rate).  And from global-runs' measured_seconds_per_forecast_hour
    rows (all-in rates per hour of the x1 globes) on this card, the one their ``card_match`` names."""
    from . import device_admission as admission
    from .global_door import row_step

    rows: list[dict[str, Any]] = []
    for row in observations:
        if row.get("status") not in RUNTIME_STATUSES or str(row.get("numerics", "fast")) != "fast":
            continue
        measured = row.get("runtime")
        if measured is not None:
            wall, hours = float(measured["whole_run_seconds"]), float(measured["hours"])
            steady = measured.get("seconds_per_forecast_hour")
            evidence = measured.get("evidence", row.get("evidence"))
            if steady is not None and release_factor(row) != 1.0:
                # The start-up stays as measured; the hours are the ones the release being installed runs.
                startup, steady = wall - hours * float(steady), float(steady) * release_factor(row)
                wall = startup + hours * steady
        elif row.get("forecast_wall_seconds") is not None:
            wall, hours, steady = float(row["forecast_wall_seconds"]), float(row["hours"]), None
            evidence = row.get("evidence")
        else:
            continue
        rate = wall / hours if steady is None else float(steady)
        rows.append({"id": row.get("id"), "route": str(row.get("route", "arwen")), "suite": row.get("suite"),
                     "profile": row.get("profile"), "card": str(row["card"]), "cards": int(row.get("cards", 1)),
                     "cells": float(row["cells"]), "levels": int(row["levels"]),
                     "dt_seconds": float(row["dt_seconds"]), "hours": hours, "wall_seconds": wall,
                     "seconds_per_forecast_hour": rate,
                     "startup_seconds": 0.0 if steady is None else max(0.0, wall - hours * rate),
                     "startup_separated": steady is not None, "evidence": evidence,
                     "startup_note": None if measured is None else measured.get("startup_note"),
                     "own_suite_only": row.get("status") == "runtime"})
    for row in table.get("measured_seconds_per_forecast_hour", []):
        if str(row.get("card_match", row["card"])).lower() not in card_name.lower():
            continue
        mesh = table["meshes"][row["mesh"]]
        physics = table["physics"][row.get("physics", "arwen")]
        # The table's rates were measured at the physics arm's capped step: keep that clock even when a newer engine
        # retires the cap for new forecasts.
        rows.append({"id": f"global-runs {row['mesh']} {row['cards']}-card", "route": str(row.get("route", "arwen")),
                     "suite": row.get("suite"), "profile": None, "card": card, "cards": int(row["cards"]),
                     "cells": float(mesh["cells"]), "levels": admission.MODEL_VERTICAL_LEVELS,
                     "dt_seconds": float(row_step(mesh, physics, engine=frozenset())["dt_seconds"]), "hours": None,
                     "wall_seconds": None, "seconds_per_forecast_hour": float(row["seconds"]), "startup_seconds": 0.0,
                     "startup_separated": False, "evidence": row.get("basis")})
    return rows


def _step_seconds(route: str) -> float:
    """The part of a step that does not depend on the mesh, as measured for the route (fullstep-lts-step-cost)."""
    rows = json.loads((Path(__file__).with_name("data") / "fullstep-lts-step-cost.v1.json").read_text())["routes"]
    return float(rows["mpas-suite" if route == "mpas" else "arwen"]["seconds_per_step"])


def runtime_estimate(rows: Sequence[Mapping[str, Any]], *, cells: float, levels: int, dt_seconds: float,
                     hours: float, route: str, suite: str, profile: str | None, card: str,
                     cards: int) -> dict[str, Any]:
    """The forecast stage's wall for ``hours``, from the nearest measured run (size and step) of this route on this card
    at this card count: this suite and profile's runs, else the suite's runs with another profile, else the route's
    other suites (named in the basis).  Startup plus that run's hourly rate scaled by cell-steps per card (cells,
    levels, steps).  With no run on this card that tells its startup apart, the suite's run on another card, scaled by
    the two cards' speed; at a count nobody timed, the next smaller count's (at least half as many).  None, saying so,
    when there is none of these.

    Startup is the run's own when it was measured apart from the steady hour.  A run measured only as one whole
    stage (a 1 h run is mostly startup) takes the startup of this route's nearest card count that measured it apart:
    host work (imports, kernel pack, init read, partition, the cold first step), measured 77-78 s at 2, 4 and 8 cards
    alike on VRFS.  Without one its whole stage is spread over its hours, which prices a longer run high."""
    cards = int(cards)
    rows = [row for row in rows if row["suite"] == suite or not row.get("own_suite_only")]
    named = f"{route} route ({suite}{' + ' + profile if profile else ''}) on {cards} x {card}"
    speed = card_speed(card)

    def at(count: int) -> tuple[list[Mapping[str, Any]], bool]:
        """The runs a plan at this card count stands on, and whether they are another card's."""
        here = [row for row in rows if row["route"] == route and row["card"] == card and row["cards"] == count]
        own = [row for row in here if row["suite"] == suite]
        if any(_tells_startup_apart(row) for row in own or here):
            return [row for row in own or here if _tells_startup_apart(row)] + (
                [] if not own else [row for row in here if row["suite"] != suite]), False
        elsewhere = [] if speed is None else [
            row for row in rows if row["route"] == route and row["cards"] == count and row["card"] != card
            and row["suite"] == suite and _tells_startup_apart(row) and card_speed(row["card"]) is not None]
        return (elsewhere, True) if elsewhere else (here, False)

    counted = cards
    here, scaled = at(cards)
    if not here:
        # 3 cards were never timed where 2 were: the time of the next smaller count, at least half this many cards, is
        # one the run beats.
        for fewer in range(cards - 1, (cards - 1) // 2, -1):
            here, scaled = at(fewer)
            if any(row["suite"] == suite for row in here):
                counted = fewer
                break
            here = []
    if not here:
        return {"seconds": None, "basis": f"no measured rate for this route/card: no whole run of the {named}"}
    tiers = (([row for row in here if row["suite"] == suite and row["profile"] == profile], None),
             ([row for row in here if row["suite"] == suite],
              f"no run of {suite}{' + ' + profile if profile else ''} here: that suite's runs with another profile"),
             (here, f"no run of {suite} here: the {route} route's other suites"))
    chosen, note = next(tier for tier in tiers if tier[0])
    work = float(cells) * int(levels)
    # Radiation runs by the clock, so a step of 360 s carries far more of it than one of 18 s: the nearest run is the
    # nearest in size and in step.
    reference = dict(min(chosen, key=lambda row: abs(math.log(work / (row["cells"] * row["levels"])))
                         + abs(math.log(float(dt_seconds) / row["dt_seconds"]))))
    ratio = card_speed(reference["card"]) / speed if scaled else 1.0
    basis = (f"EXTRAPOLATED cell-steps per card from a measured whole run of the "
             f"{route} route ({reference['suite'] if scaled else suite + (' + ' + profile if profile else '')}) on "
             f"{counted} x {reference['card'] if scaled else card} ({reference['id']}); "
             "the forecast stage only (excludes mesh, static, init and products); geometry, physics cadence, cache "
             "and contention can change runtime")
    if scaled:
        basis += (f"; SCALED to {card} by the cards' speed, {ratio:.2f} times that run's hours (memory bandwidth and "
                  "multiprocessors; within 15 % on the three pairs of cards timed on one forecast)")
    if counted != cards:
        basis += f"; no run on {cards} cards: the time of {counted}, so {cards} should take less"
    startup, startup_from = reference["startup_seconds"], None
    if reference["startup_separated"]:
        basis += f"; startup {startup:.1f} s measured apart from the steady hourly rate"
        if reference.get("startup_note"):
            basis += f" ({reference['startup_note']})"
    elif reference["hours"] is not None:
        measured = [row for row in rows if row["route"] == route and row["startup_separated"]
                    and row["startup_seconds"] < reference["wall_seconds"]]
        if measured:
            donor = min(measured, key=lambda row: (abs(row["cards"] - cards), row["suite"] != suite,
                                                   row["card"] != card))
            startup, startup_from = donor["startup_seconds"], donor["id"]
            reference["startup_seconds"] = startup
            reference["seconds_per_forecast_hour"] = (reference["wall_seconds"] - startup) / reference["hours"]
            basis += (f"; that run's {reference['hours']:g} h stage less a {startup:.1f} s startup measured apart on "
                      f"{donor['cards']} x {donor['card']} ({donor['id']})")
        else:
            basis += (f"; startup not separated: the rate is that run's whole forecast stage over its "
                      f"{reference['hours']:g} h, so a longer run is priced high")
    else:
        basis += "; the rate is all-in per forecast hour"
    if note:
        basis += "; " + note
    steps = reference["dt_seconds"] / float(dt_seconds)
    per_hour = 3600.0 / float(dt_seconds)
    size = (float(cells) / reference["cells"]) * (int(levels) / reference["levels"])
    # A step has a part no smaller mesh or faster card shortens, the computer's own work between kernels.
    fixed = min(_step_seconds(route), 0.5 * reference["seconds_per_forecast_hour"] * reference["dt_seconds"] / 3600.0)
    fixed_an_hour = fixed * 3600.0 / reference["dt_seconds"]
    hour = (fixed_an_hour + (reference["seconds_per_forecast_hour"] - fixed_an_hour) * size * ratio) * steps
    # Radiation is called by the clock and the rest by the step.  A second run of the suite on that card with another
    # step tells the two apart; one run cannot, and its hour is scaled whole.
    others = [row for row in chosen if row["card"] == reference["card"] and row["suite"] == reference["suite"]
              and _tells_startup_apart(row) and abs(math.log(row["dt_seconds"] / reference["dt_seconds"])) > math.log(2.0)]
    if others:
        second = min(others, key=lambda row: abs(math.log(work / (row["cells"] * row["levels"]))))
        def by_cell(row: Mapping[str, Any]) -> tuple[float, float]:
            count = 3600.0 / row["dt_seconds"]
            return count, (row["seconds_per_forecast_hour"] - fixed * count) / (row["cells"] * row["levels"])
        (n_first, first), (n_second, last) = by_cell(reference), by_cell(second)
        by_step = (first - last) / (n_first - n_second)
        by_clock = first - by_step * n_first
        if by_step > 0 and by_clock >= 0:
            hour = fixed * per_hour + (by_clock + by_step * per_hour) * work * ratio
            basis += f"; steps and radiation told apart with {second['id']}"
    factor, stepping = size * steps, hour * float(hours)
    return {"seconds": round(startup + stepping, 3), "basis": basis, "reference": reference,
            "cell_step_factor": factor, **({"card_ratio": round(ratio, 4)} if scaled else {}),
            **({"measured_cards": counted} if counted != cards else {}), "startup_seconds": round(startup, 3), "startup_from": startup_from,
            "stepping_seconds": round(stepping, 3)}


def _ledger_predict(count: int, *, card: Mapping[str, Any], card_profile: Any, levels: int, dt_seconds: float,
                    hours: float, budget: float, table: Mapping[str, Any] | None,
                    capacity: float | None = None, budget_basis: str | None = None,
                    observations: Sequence[Mapping[str, Any]], suite: str, profile: str | None,
                    cards: int, regional: bool = False, numerics: str | None = None) -> dict[str, Any]:
    """:func:`predict` for a member split one rank per card on the MPAS route: the largest rank priced by the rank
    ledger the forecast door admits it with (:mod:`woof.hex.mpasphys.rank_ledger`), at the largest rank's owned and
    local columns estimated from the cell count (:func:`~woof.hex.mpasphys.rank_ledger.largest_rank`; the plan has no
    partition).  ``required_free_mib`` is at least the ledger's required bytes (what the door asks to be free) and
    ``predicted_peak_mib`` at least its comfortable bytes (what the card shows with room to spare).

    THE BREAKAGE IT PREVENTS (8 x RTX PRO 6000, woof hex 0.6.2, 2026-11-25): this function priced a rank from its
    own whole-run rows, extrapolated past the largest measured rank and through a one-card curve times a rank ratio,
    while the forecast door priced it from the ledger, so the plan said the 24, 15 and 13 km globes need 3, 6 and 7
    cards and they ran on 2, 4 and 6.  The ledger is the price; the numbers live in data/mpas-rank-ledger.v1.json.

    This suite's (and profile's) own several-card whole runs still hold the price up where they were measured: the
    plan never says less than a card of this physics was measured holding at that rank size (zoom globes of 0.4.9
    and 0.4.10 on 2, 4 and 8 cards), plus WHOLE_RUN_MARGIN.  Inside their measured rank sizes the curve between
    them; past the largest, the largest's price (a larger rank holds no less), never their slope; below the
    smallest, the ledger alone.  No one-card curve times a rank ratio and no other suite's runs: that was the drift.
    The measured limited-area row carries its own regional floor.

    A profile (an experiment profile over the suite) has no ledger row: with no several-card run of its own, the
    suite's price times the profile's largest measured excess over its plain suite (:func:`profile_excess`)."""
    from . import device_admission as admission
    from .global_door import load_table
    from .mpasphys.rank_ledger import MIB, largest_rank, margin_fraction, rank_ledger, with_margin

    columns = math.ceil(count / cards)
    shape = largest_rank(count, cards)
    ledger = rank_ledger(shape["local_cells"], levels, suite=suite, owned_cells=shape["owned_cells"],
                         regional_card=card_profile if regional and cards == 2 and profile is None else None)
    # The door asks the ledger's price plus its margin (rank_ledger.margin_fraction, the one-card door's 10 %); a run
    # that would fill its cards to the top is not a default.  Measured whole runs below keep their own margin.
    required = with_margin(int(ledger["required_bytes"])) / MIB
    comfortable = ledger["comfortable_bytes"] / MIB
    basis = (f"the rank ledger at the largest rank's columns ({shape['basis']}), asked with the door's "
             f"{margin_fraction():.0%} margin")
    model = admission.samehost_rank_model(admission.model_for_card(card_profile, configuration="global",
                                                                   levels=int(levels)), ranks=cards)
    where = dict(card=str(card["admission_card"]), levels=int(levels), route="mpas", suite=suite, cards=cards,
                 base_mib=lambda cells: model.predict_bytes(cells) / admission.MIB,
                 capacity_mib=budget if capacity is None else capacity)

    def measured(chosen_profile: str | None) -> dict[str, Any] | None:
        found = route_floor(observations, columns, profile=chosen_profile, **where)
        if found is None or columns < found["columns_range"][0]:
            return None
        largest = found["columns_range"][1]
        if columns > largest:
            found = dict(route_floor(observations, largest, profile=chosen_profile, **where))
            found["basis"] += (f"; past the largest measured rank ({largest:,} columns) held at its price, "
                               "never extrapolated")
        return found

    curve = None if ledger.get("configuration") == "limited-area" else measured(None)
    excess = None
    if profile is not None:
        own = measured(profile)
        if own is None:
            excess = profile_excess(observations, route="mpas", suite=suite, profile=profile)
            ratio = 1.0 if excess is None else max(1.0, float(excess["ratio"]))
            required, comfortable = required * ratio, comfortable * ratio
            basis += (f"; profile {profile} has no several-card run here: the suite's price times its largest "
                      f"measured excess ({ratio:.3f})" if excess is not None else
                      f"; profile {profile} has no measured run: the suite's price")
            if curve is not None:
                scaled = curve["curve_mib"] * ratio
                note = (f"; no run of profile {profile} in this regime: the plain suite's curve times its largest "
                        f"measured excess ({ratio:.3f})" if excess is not None else
                        f"; profile {profile} has no whole run: the plain suite's runs")
                curve = dict(curve, curve_mib=round(scaled, 3), floor_mib=round(scaled * (1.0 + WHOLE_RUN_MARGIN), 3),
                             physics={**curve["physics"], "profile": profile}, basis=curve["basis"] + note,
                             **({"profile_excess": excess} if excess is not None else {}))
        elif curve is None or own["floor_mib"] >= curve["floor_mib"]:
            curve = own
        else:
            curve = dict(curve, physics={**curve["physics"], "profile": profile},
                         basis=curve["basis"] + f"; the plain suite's runs, above profile {profile}'s own here")
    if curve is not None:
        if curve["floor_mib"] > comfortable:
            basis += "; held up to this physics' measured several-card runs (whole_run_floor)"
        comfortable = max(comfortable, float(curve["floor_mib"]))
        # A measured run's floor already carries its WHOLE_RUN_MARGIN; the footprint model's margin is not added on
        # top of it.  THE BREAKAGE IT PREVENTS (woof hex 0.7.6, pricing every card against its idle free reading,
        # 8 Dec 2026): the r700 aerosol zoom globe, measured complete on 2 cards held to an RTX 5090's 32,607 MiB at
        # 27,998 MiB a card (30,798 with its margin), was asked 32,554.6 MiB a card with the model's 1,756.8 MiB more
        # and refused on 2 x RTX 5090 (31,642.6 MiB free each), where the door's own ledger asks 26,393 MiB.  The plan
        # still never asks less than the door's ledger with its margin, nor less than a measured peak and its 10 %.
        required = max(required, float(curve["floor_mib"]))
    comfortable, required, fast_memory = _with_fast_memory(
        comfortable, required, suite, "limited-area" if regional else "global", numerics=numerics, card=card_profile,
        budget_mib=budget)[:3]
    table = load_table() if table is None else table
    runtime = runtime_estimate(
        runtime_rows(observations, table, card=str(card["admission_card"]), card_name=card_profile.name),
        cells=count, levels=int(levels), dt_seconds=dt_seconds, hours=hours, route="mpas", suite=suite,
        profile=profile, card=str(card["admission_card"]), cards=cards)
    return {
        "schema": "gpuwm-hex.card-fit/v1", "cells": count, "levels": levels,
        "dt_seconds": dt_seconds, "hours": hours, "cards": cards, "columns_per_card": columns,
        "largest_rank": {key: shape[key] for key in ("owned_cells", "local_cells", "estimated")},
        "physics": {"route": "mpas", "suite": suite, **({"profile": profile} if profile is not None else {})},
        "predicted_peak_mib": round(comfortable, 3),
        "base_predicted_peak_mib": round(ledger["comfortable_bytes"] / MIB, 3),
        "whole_run_floor": curve, "rank_ledger": ledger, "profile_excess": excess,
        "required_free_mib": round(required, 3), "rank_need_mib": round(ledger["required_bytes"] / MIB, 3),
        "margin": margin_fraction(), "budget_mib": budget, "budget_basis": budget_basis,
        "fits": required <= budget, "model": {"method": "rank ledger", "row": ledger["row"], "basis": basis},
        "runtime": runtime,
        "scope": ("per card, the forecast door's rank ledger for the largest rank estimated from the cell count; "
                  "launch prices the real partition against actual free memory"),
        "host_memory": host_fit.plan_host_memory(count, route="mpas", suite=suite, profile=profile, cards=cards),
        **({} if fast_memory is None else {"fast_memory": fast_memory}),
    }


#: Whole runs of ``--fullstep-local-timestep`` (the shadow: the fixed step with the LTS transport observer) on graded
#: globes, one card, through ``mesh-plan --global-mesh ... --run``: the forecast stage's process peak read from the
#: run's own receipt (global-vr-receipt.json, ``stages[forecast].peak_process_vram_mib``).
#:
#: THE BREAKAGE THEY PREVENT (woof hex 0.7.0 candidate, 29 Nov 2026): the plan priced the shadow as the fixed step,
#: and below its smallest run the fixed-step curve of the GFS cold-start recipe (convection_permitting +
#: hrrr-like-aerosol) is one 96 GB run's ratio to the plain suite carried down to every size, so a 32 GB card was
#: asked 23,720 MiB for the 14,088-cell 240 -> 60 km globe that peaked at 3,416 MiB.  A smaller card refused or
#: queued that run for no measured reason.
_LTS_CASE = ("GFS 2026-11-25 12Z, 1 h, history every 60 min, fast numerics, the rehearsal's centre 41.5N 93.0W; "
             "mesh-plan --global-mesh --point --generate --run --forecast-arg=--fullstep-local-timestep, "
             "woof hex 0.7.0 candidate on woof 3.0.8 (engine ceeb813561 unless named)")
_LTS_AEROSOL = dict(route="mpas", suite="convection_permitting", profile="hrrr-like-aerosol", levels=55,
                    status="complete", numerics="fast")
_LTS_ARWEN = dict(route="arwen", suite="arwen_mpas_column", levels=55, status="complete", numerics="fast")
FULLSTEP_LTS_RUNS: tuple[dict[str, Any], ...] = (
    dict(_LTS_AEROSOL, id="lts-shadow-vr240-60-r800-14090-55l-170sm-mpas-aerosol-1card-1h-f1817459b", cells=14090,
         card="32gib-170sm", peak_process_vram_mib=3416.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359); a start proof from an install of the "
                  f"f1817459b wheel (engine d01a817552); {_LTS_CASE}"),
    dict(_LTS_AEROSOL, id="lts-shadow-vr240-60-r800-14090-55l-170sm-mpas-aerosol-1card-1h", cells=14090,
         card="32gib-170sm", peak_process_vram_mib=4264.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359); {_LTS_CASE}"),
    dict(_LTS_AEROSOL, id="lts-shadow-vr120-30-r1500-56610-55l-170sm-mpas-aerosol-1card-1h", cells=56610,
         card="32gib-170sm", peak_process_vram_mib=9846.0,
         evidence=f"120 km background, 30 km over 1500 km (spec 1eb133f3f879); {_LTS_CASE}"),
    dict(_LTS_ARWEN, id="lts-shadow-vr240-60-r800-14090-55l-170sm-arwen-1card-1h", cells=14090,
         card="32gib-170sm", peak_process_vram_mib=10656.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359), --physics-suite arwen_mpas_column; "
                  f"{_LTS_CASE}"),
    dict(_LTS_ARWEN, id="lts-shadow-vr120-30-r1500-56610-55l-170sm-arwen-1card-1h", cells=56610,
         card="32gib-170sm", peak_process_vram_mib=12366.0,
         evidence=f"120 km background, 30 km over 1500 km (spec 1eb133f3f879), --physics-suite arwen_mpas_column; "
                  f"{_LTS_CASE}"),
    dict(_LTS_AEROSOL, id="lts-shadow-vr240-60-r800-14090-55l-170sm-mpas-aerosol-1card-1h-branch", cells=14090,
         card="32gib-170sm", peak_process_vram_mib=4266.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359), the same leg from an install with this "
                  f"price and the plan-time pin (its frames equal the one above in every variable); {_LTS_CASE}"),
    dict(_LTS_AEROSOL, id="lts-shadow-vr60-15-r800-180994-55l-170sm-mpas-aerosol-1card-1h", cells=180994,
         card="32gib-170sm", peak_process_vram_mib=20434.0,
         evidence=f"60 km background, 15 km over 800 km (spec c71f8fbd3230); the fixed-step price (52,251 MiB) "
                  f"refused one card, so the plan ran with --vram-gib 96; {_LTS_CASE}"),
    dict(_LTS_AEROSOL, id="lts-shadow-vr60-15-r1800-227074-55l-170sm-mpas-aerosol-1card-1h", cells=227074,
         card="32gib-170sm", peak_process_vram_mib=23992.0,
         evidence=f"60 km background, 15 km over 1800 km (spec 1914a36323f2, the global-vr doc's mesh); the "
                  f"fixed-step price (65,113 MiB) refused one card, so the plan ran with --vram-gib 96; {_LTS_CASE}"),
    dict(_LTS_ARWEN, id="lts-shadow-vr60-15-r800-180994-55l-170sm-arwen-1card-1h", cells=180994,
         card="32gib-170sm", peak_process_vram_mib=21518.0,
         evidence=f"60 km background, 15 km over 800 km (spec c71f8fbd3230), --physics-suite arwen_mpas_column; "
                  f"{_LTS_CASE}"),
    dict(_LTS_ARWEN, id="lts-shadow-vr60-15-r1800-227074-55l-170sm-arwen-1card-1h", cells=227074,
         card="32gib-170sm", peak_process_vram_mib=22016.0,
         evidence=f"60 km background, 15 km over 1800 km (spec 1914a36323f2), --physics-suite arwen_mpas_column; "
                  f"{_LTS_CASE}"),
    dict(_LTS_AEROSOL, id="lts-shadow-vr240-60-r800-14090-55l-70sm-mpas-aerosol-1card-1h", cells=14090,
         card="16gib-70sm", peak_process_vram_mib=3252.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359); {_LTS_CASE}"),
    dict(_LTS_AEROSOL, id="lts-shadow-vr120-30-r1500-56610-55l-70sm-mpas-aerosol-1card-1h", cells=56610,
         card="16gib-70sm", peak_process_vram_mib=6906.0,
         evidence=f"120 km background, 30 km over 1500 km (spec 1eb133f3f879); {_LTS_CASE}"),
    dict(_LTS_ARWEN, id="lts-shadow-vr240-60-r800-14090-55l-70sm-arwen-1card-1h", cells=14090,
         card="16gib-70sm", peak_process_vram_mib=4424.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359), --physics-suite arwen_mpas_column; "
                  f"{_LTS_CASE}"),
    dict(_LTS_ARWEN, id="lts-shadow-vr120-30-r1500-56610-55l-70sm-arwen-1card-1h", cells=56610,
         card="16gib-70sm", peak_process_vram_mib=7218.0,
         evidence=f"120 km background, 30 km over 1500 km (spec 1eb133f3f879), --physics-suite arwen_mpas_column; "
                  f"{_LTS_CASE}"),
)


#: Whole runs of the FIXED step (no LTS flag) on the same graded globes, one card, through ``mesh-plan --global-mesh
#: ... --run``: the forecast stage's process peak read from the run's own receipt (global-vr-receipt.json,
#: ``stages[forecast].peak_process_vram_mib``).  Priced by :func:`fixed_step_floor` (the plan) and
#: :func:`door_run_floor_mib` (the forecast door's ask on the ArWen route).
_FIXED_CASE = ("GFS 2026-11-25 12Z, 1 h, history every 60 min, fast numerics, the rehearsal's centre 41.5N 93.0W; "
               "mesh-plan --global-mesh --point --generate --run (the fixed step), woof hex 0.7.0 candidate "
               "bdd8db1b0's forecast and pricing files on woof 3.0.8 (engine 7c749ed3cf)")
_FIXED_AEROSOL = dict(_LTS_AEROSOL)
_FIXED_ARWEN = dict(_LTS_ARWEN)
FIXED_STEP_RUNS: tuple[dict[str, Any], ...] = (
    dict(_FIXED_ARWEN, id="fixed-vr240-60-r800-14090-55l-170sm-arwen-1card-1h", cells=14090, card="32gib-170sm",
         peak_process_vram_mib=10656.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359), --physics-suite arwen_mpas_column; the "
                  f"door asked 5,183 MiB; {_FIXED_CASE}"),
    dict(_FIXED_ARWEN, id="fixed-vr120-30-r1500-56610-55l-170sm-arwen-1card-1h", cells=56610, card="32gib-170sm",
         peak_process_vram_mib=12364.0,
         evidence=f"120 km background, 30 km over 1500 km (spec 1eb133f3f879), --physics-suite arwen_mpas_column; the "
                  f"door asked 8,418 MiB; {_FIXED_CASE}"),
    dict(_FIXED_ARWEN, id="fixed-vr60-15-r800-180994-55l-170sm-arwen-1card-1h", cells=180994, card="32gib-170sm",
         peak_process_vram_mib=22116.0,
         evidence=f"60 km background, 15 km over 800 km (spec c71f8fbd3230), --physics-suite arwen_mpas_column; the "
                  f"door asked 14,875 MiB; {_FIXED_CASE}"),
    dict(_FIXED_ARWEN, id="fixed-vr60-15-r1800-227074-55l-170sm-arwen-1card-1h", cells=227074, card="32gib-170sm",
         peak_process_vram_mib=25554.0,
         evidence=f"60 km background, 15 km over 1800 km (spec 1914a36323f2), --physics-suite arwen_mpas_column; the "
                  f"door asked 17,224 MiB; {_FIXED_CASE}"),
    dict(_FIXED_AEROSOL, id="fixed-vr240-60-r800-14090-55l-170sm-mpas-aerosol-1card-1h", cells=14090,
         card="32gib-170sm", peak_process_vram_mib=4266.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359); the plan asked 23,720 MiB; {_FIXED_CASE}"),
    dict(_FIXED_AEROSOL, id="fixed-vr120-30-r1500-56610-55l-170sm-mpas-aerosol-1card-1h", cells=56610,
         card="32gib-170sm", peak_process_vram_mib=9856.0,
         evidence=f"120 km background, 30 km over 1500 km (spec 1eb133f3f879); the plan asked 29,350 MiB; "
                  f"{_FIXED_CASE}"),
    dict(_FIXED_AEROSOL, id="fixed-vr60-15-r800-180994-55l-170sm-mpas-aerosol-1card-1h", cells=180994,
         card="32gib-170sm", peak_process_vram_mib=20408.0,
         evidence=f"60 km background, 15 km over 800 km (spec c71f8fbd3230); the plan asked 52,251 MiB and refused one "
                  f"card, so it ran with --vram-gib 96 (the plan's budget only); {_FIXED_CASE}"),
    dict(_FIXED_AEROSOL, id="fixed-vr60-15-r1800-227074-55l-170sm-mpas-aerosol-1card-1h", cells=227074,
         card="32gib-170sm", peak_process_vram_mib=23966.0,
         evidence=f"60 km background, 15 km over 1800 km (spec 1914a36323f2, the global-vr doc's mesh); the plan asked "
                  f"65,113 MiB and refused one card, so it ran with --vram-gib 96 (the plan's budget only); "
                  f"{_FIXED_CASE}"),
    dict(_FIXED_ARWEN, id="fixed-vr240-60-r800-14090-55l-70sm-arwen-1card-1h", cells=14090, card="16gib-70sm",
         peak_process_vram_mib=5394.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359), --physics-suite arwen_mpas_column; the "
                  f"door asked 2,380 MiB; {_FIXED_CASE}"),
    dict(_FIXED_ARWEN, id="fixed-vr120-30-r1500-56610-55l-70sm-arwen-1card-1h", cells=56610, card="16gib-70sm",
         peak_process_vram_mib=7218.0,
         evidence=f"120 km background, 30 km over 1500 km (spec 1eb133f3f879), --physics-suite arwen_mpas_column; the "
                  f"door asked 7,314 MiB; {_FIXED_CASE}"),
    dict(_FIXED_AEROSOL, id="fixed-vr240-60-r800-14090-55l-70sm-mpas-aerosol-1card-1h", cells=14090,
         card="16gib-70sm", peak_process_vram_mib=3254.0,
         evidence=f"240 km background, 60 km over 800 km (spec 954217b3c359); {_FIXED_CASE}"),
    dict(_FIXED_AEROSOL, id="fixed-vr120-30-r1500-56610-55l-70sm-mpas-aerosol-1card-1h", cells=56610,
         card="16gib-70sm", peak_process_vram_mib=6894.0,
         evidence=f"120 km background, 30 km over 1500 km (spec 1eb133f3f879); {_FIXED_CASE}"),
)


#: How far over its largest measured run a plan's predicted cell count still counts as that run's size: the generator's
#: dry-run count and the built mesh differ by a few cells (14,088 / 14,090, 180,986 / 180,994, 227,090 / 227,074).
LTS_SIZE_TOLERANCE = 0.01


def fullstep_lts_floor(cells: int, *, route: str, suite: str | None, profile: str | None, levels: int,
                       capacity_mib: float) -> dict[str, Any] | None:
    """The full-step shadow's one-card floor from its own measured runs (:data:`FULLSTEP_LTS_RUNS`), or None.

    The rows are this route's at this level count, of this suite with this profile (a plain suite takes its
    profiles' runs too: a profile only adds fields), measured with card memory at or above ``capacity_mib`` (a hex
    process holds more where there is room, so a run on a larger card bounds a smaller one, never the reverse), at
    each size those measured with the card memory nearest it from above, and completed runs at two sizes or more
    among them.  The curve is straight between neighbouring measured sizes (each size at its largest run, peaks made
    non-decreasing in cells, an out-of-memory run at what it was short of), so it is every measured run at its own
    size; below the smallest run it is that run's peak (fewer cells never cost more there), past the largest the last
    segment's slope (derived, and labelled so).  The floor is the curve plus :data:`WHOLE_RUN_MARGIN`.  None (the
    fixed-step price stands) for another route, suite, profile, level count or numerics mode, or a card larger than
    every run's."""
    return _measured_floor(FULLSTEP_LTS_RUNS, cells, route=route, suite=suite, profile=profile, levels=levels,
                           capacity_mib=capacity_mib, plain_takes_profiles=True, label="the full-step shadow's own runs")


def fixed_step_runs(observations: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The fixed step's measured one-card whole runs: :data:`FIXED_STEP_RUNS`, the one-card rows of the shipped
    whole-run observations (``observations``, else card-fit-observations.v1.json), completed or out of memory, and
    the whole-run peaks of the one-card compact rows (data/compact-memory.v1.json, global meshes), each on the card it
    was measured on.  The compact rows are the door's own measurements on that card: without them a 16 GB card was
    priced past its own 56,610-cell run from runs on 32 and 96 GB cards, which hold more where there is room."""
    from .compact_memory import measured_rows
    from .device_admission import KNOWN_CARDS

    shipped = shipped_observations() if observations is None else observations
    compact = []
    for profile in measured_rows():
        if profile.get("configuration") != "global":
            continue
        keys = [key for key, card in KNOWN_CARDS.items()
                if card.multiprocessors == profile["card_sm"] and profile["card_name_contains"] in card.name]
        if len(keys) != 1:
            continue
        for sample in profile["samples"]:
            compact.append({"id": f"compact {profile['route']}/{profile['suite']} {keys[0]} {sample['cells']}",
                            "route": profile["route"], "suite": profile["suite"], "profile": None,
                            "levels": int(profile["levels"]), "numerics": profile.get("numerics", "fast"),
                            "status": "complete", "card": keys[0], "cells": int(sample["cells"]),
                            "peak_process_vram_mib": float(sample["peak_bytes"]) / 2**20})
    return [*(dict(row) for row in FIXED_STEP_RUNS),
            *(dict(row, route=str(row.get("route", "arwen"))) for row in shipped
              if int(row.get("cards", 1)) == 1 and row.get("status") in CURVE_STATUSES),
            *compact]


def fixed_step_floor(cells: int, *, route: str, suite: str | None, profile: str | None, levels: int,
                     capacity_mib: float, observations: Sequence[Mapping[str, Any]] | None = None
                     ) -> dict[str, Any] | None:
    """The fixed step's one-card floor from its own measured runs (:func:`fixed_step_runs`), or None.

    The rule of :func:`fullstep_lts_floor` (straight between neighbouring measured sizes, at each size the runs
    measured with the card memory nearest the plan's from above, a run held below its card never pricing a larger
    one, plus :data:`WHOLE_RUN_MARGIN`), on this suite's runs with exactly this profile (the plain suite takes only
    its own runs here).  It applies only where :data:`FIXED_STEP_RUNS` holds two sizes or more of this physics at
    this card memory; the shipped observations then join as further measured sizes.  None, and the curve price
    stands, elsewhere: another route, suite, profile, level count or numerics mode, or a card larger than every
    run's."""
    where = dict(route=route, suite=suite, profile=profile, levels=levels, capacity_mib=capacity_mib,
                 plain_takes_profiles=False, label="the fixed step's own runs", own_class_first=True)
    if _measured_floor(FIXED_STEP_RUNS, cells, **where) is None:
        return None
    return _measured_floor(fixed_step_runs(observations), cells, **where)


#: The suite the MPAS route's general whole-run rows were measured on (device_admission.RouteRunPeak ``suite`` None:
#: "the general curve (measured on convection_permitting)").
GENERAL_ROUTE_SUITE = "convection_permitting"


def card_fixed_mib(card: str, levels: int) -> float:
    """The part of a one-card peak that is a property of the card, not of the run: the CUDA per-context local-memory
    backing store (widest launched frame x the card's resident threads) and the RRTMG shortwave workspace at the
    card's radiation chunk width.  These are the two card-scaled terms device_admission derives one card's row from
    another's by (``_derived_model``); every other term of a run's peak is the run's own (the mesh, the suite, the
    levels).  RTX 5090 (170 SM) 3,542.6 MiB, RTX PRO 6000 (188 SM) 3,732.8 MiB, RTX 5070 Ti (70 SM) 1,612.7 MiB at
    55 levels."""
    from . import device_admission as admission
    from .mesh_point import admission_profile

    profile = admission_profile(str(card))
    return (admission.WIDEST_LAUNCHED_LOCAL_FRAME_BYTES * int(profile.resident_threads)
            + admission.shortwave_workspace_bytes(profile, int(levels))) / admission.MIB


def _card_key_for_multiprocessors(multiprocessors: int) -> str | None:
    from .device_admission import KNOWN_CARDS

    keys = [key for key, card in KNOWN_CARDS.items() if int(card.multiprocessors) == int(multiprocessors)]
    return keys[0] if len(keys) == 1 else None


def one_card_runs(observations: Sequence[Mapping[str, Any]] | None = None, *, route: str,
                  suite: str) -> list[dict[str, Any]]:
    """Every measured one-card whole run of a plain ``suite`` on ``route``, on every card: the plan's whole runs
    (:func:`fixed_step_runs`: FIXED_STEP_RUNS, the shipped observations' one-card rows, the compact rows' samples)
    and the forecast door's own (device_admission.MPAS_ROUTE_RUN_PEAKS, its one-member curve; rows with no suite are
    :data:`GENERAL_ROUTE_SUITE`'s).  Runs with a profile are left out: a profile is priced over its suite as before.
    ``observations`` given: those runs' one-card rows only (a caller pricing from runs of its own)."""
    from .device_admission import MPAS_ROUTE_RUN_PEAKS

    if observations is not None:
        return [dict(row, route=str(row.get("route", "arwen"))) for row in observations
                if int(row.get("cards", 1)) == 1 and str(row.get("route", "arwen")) == route
                and row.get("suite") == suite and row.get("profile") is None]
    rows = [row for row in fixed_step_runs()
            if row["route"] == route and row.get("suite") == suite and row.get("profile") is None]
    if route == "mpas":
        for peak in MPAS_ROUTE_RUN_PEAKS:
            named = GENERAL_ROUTE_SUITE if peak.suite is None else peak.suite
            card = _card_key_for_multiprocessors(peak.multiprocessors)
            if named != suite or peak.ranks != 1 or card is None:
                continue
            rows.append({"id": f"forecast door row {peak.cells:,} cells {peak.levels} levels {card} "
                               f"({peak.receipt.split(';')[0]})",
                         "route": "mpas", "suite": suite, "profile": None, "levels": int(peak.levels),
                         "numerics": "fast", "status": "out_of_memory" if peak.lower_bound else "complete",
                         "card": card, "cells": int(peak.cells), "peak_process_vram_mib": float(peak.peak_mib),
                         **({"at_least_mib": float(peak.peak_mib)} if peak.lower_bound else {}),
                         "evidence": peak.receipt})
    return rows


def one_card_peak(cells: int, *, card: str, levels: int, route: str, suite: str, capacity_mib: float,
                  observations: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any] | None:
    """One card's whole-run floor for a plain suite, priced ONCE from every card's measured runs: each run's peak less
    its own card's fixed term (:func:`card_fixed_mib`), one curve through them in cells, then this card's fixed term
    added back, plus :data:`WHOLE_RUN_MARGIN`.  Two card classes are priced the same run apart only by their fixed
    terms.  None where no run of this route and suite was measured (the per-card curve stands).

    THE BREAKAGE IT PREVENTS (a site plan-only read, 10 Dec 2026): the plan priced each card class from that
    class's own rows, so the AR + core zoom globe (301,346 columns, convection_permitting, 55 levels, one card) was
    53,138 MiB on a 32 GB card and 32,646 MiB on a 96 GB card, although the larger card has the larger fixed term:
    the 32 GB price was one strict-numerics run (119,691 cells, 19,187 MiB) carried cell-linear to 2.5 times its
    size, and the 96 GB price the five fast runs on that card.  hrrrv5 was 73,143 MiB on both, a slope into an
    out-of-memory floor that is only the 32 GB card's capacity (163,842 cells), carried past the largest run, where
    the forecast door's own 655,362-cell run held 86,834 MiB.  The site's meter and admission showed two fits for
    one run.

    Which runs: this route and suite with no profile, at this level count (else every level count, cells scaled by
    levels), in either numerics mode (the arrays are the same: a strict run is a point at its own size, never carried
    cell-linear past it as the 32 GB price was); a run held below its card
    (``card_capacity_mib``) never prices a card with more memory than it had.  At each size the largest peak (an
    out-of-memory run at what it was short of), made non-decreasing in cells.  An out-of-memory floor is dropped when
    a run of this physics completed at no fewer cells on a card with no more memory and held less than the floor:
    the two cannot both describe the same build.  The line: straight between neighbouring measured sizes, past the
    largest the steepest of the last segment and the chords into the largest from runs with at most three quarters
    of its cells (device_admission route_run_curve_mib); one size alone, cell-linear above it.  Below the smallest
    measured size the smallest run's peak less its card's fixed term, scaled by cells, as the forecast door prices a
    suite below its smallest run (a line carried down from the first segment keeps an intercept that the aerosol
    default's own small runs measure under: 4,266 MiB at 14,090 cells on a 32 GB card, 3,254 on a 16 GB card).  A
    run on a roomy card holds more (idle pool sets, free-sized tiles), so a small card priced from it is priced high,
    never low."""
    measured = [row for row in one_card_runs(observations, route=route, suite=suite) if row["status"] in CURVE_STATUSES]
    exact = [row for row in measured if int(row["levels"]) == int(levels)]
    note = None
    if not exact and measured:
        note = f"no whole run at {levels} levels: runs at other level counts scaled by levels"
    measured = exact or measured
    # A held run (card_capacity_mib) prices no card with more memory than it had, but it retires a floor on any card:
    # it completed in that memory.
    completed = [row for row in measured if row["status"] == "complete"]
    runs = [row for row in measured
            if not (row["status"] == "complete" and row.get("card_capacity_mib") is not None
                    and float(row["card_capacity_mib"]) < float(capacity_mib) * (1.0 - HELD_CAPACITY_TOLERANCE))]
    if not runs:
        return None
    superseded = [row for row in runs if row["status"] != "complete" and any(
        int(done["cells"]) * int(done["levels"]) >= int(row["cells"]) * int(row["levels"])
        and row_capacity_mib(done) <= row_capacity_mib(row)
        and float(done["peak_process_vram_mib"]) < float(row["at_least_mib"]) for done in completed)]
    runs = [row for row in runs if row not in superseded]
    points: dict[int, tuple[float, dict[str, Any]]] = {}
    for row in runs:
        size = int(math.ceil(float(row["cells"]) * float(row["levels"]) / float(levels)))
        peak = float(row["peak_process_vram_mib"] if row["status"] == "complete" else row["at_least_mib"])
        value = peak - card_fixed_mib(str(row["card"]), int(row["levels"]))
        if size not in points or value > points[size][0]:
            points[size] = (value, row)
    xs = sorted(points)
    ys: list[float] = []
    for size in xs:
        ys.append(max([points[size][0], *ys[-1:]]))
    x = float(cells)
    if x < xs[0]:
        curve = ys[0] * x / xs[0]
        rests = [xs[0]]
        basis = "below the smallest measured run, that run's peak (less its card's fixed term) scaled by cells"
    elif len(xs) == 1:
        curve = ys[0] * x / xs[0]
        rests = [xs[0]]
        basis = "one measured size: cell-linear past it"
    elif x > xs[-1]:
        slope = max([(ys[-1] - ys[-2]) / (xs[-1] - xs[-2]),
                     *((ys[-1] - y) / (xs[-1] - xi) for xi, y in zip(xs, ys) if xi <= 0.75 * xs[-1])])
        curve = ys[-1] + slope * (x - xs[-1])
        rests = [xs[-1]]
        basis = "past the largest measured run, the steepest chord into it (derived)"
    else:
        segment = next((i for i in range(1, len(xs)) if x <= xs[i]), 1)
        x0, x1, y0, y1 = xs[segment - 1], xs[segment], ys[segment - 1], ys[segment]
        curve = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        rests = [x0, x1]
        basis = "straight between the measured runs on either side"
    fixed = card_fixed_mib(str(card), int(levels))
    curve = max(0.0, curve) + fixed
    cards_measured = sorted({str(row["card"]) for row in runs})
    basis = (f"one curve for {suite} on the {route} route from the measured one-card runs on every card "
             f"({', '.join(cards_measured)}), each less its card's fixed term, plus this card's fixed term "
             f"({fixed:,.1f} MiB): {basis}, plus {WHOLE_RUN_MARGIN:.0%}")
    if note:
        basis += "; " + note
    if superseded:
        basis += ("; out-of-memory floors under a later completed run on no more memory dropped: "
                  + ", ".join(str(row.get("id")) for row in superseded))
    return {"curve_mib": round(curve, 3), "floor_mib": round(curve * (1.0 + WHOLE_RUN_MARGIN), 3),
            "margin_fraction": WHOLE_RUN_MARGIN, "card_fixed_mib": round(fixed, 3),
            "curve_less_card_fixed_mib": round(curve - fixed, 3),
            "points_mib": [[size, round(y, 1)] for size, y in zip(xs, ys)],
            "rests_on": [str(points[size][1].get("id")) for size in rests],
            "observations": [str(row.get("id")) for row in runs],
            "out_of_memory_floors": [str(row.get("id")) for row in runs if row["status"] != "complete"],
            "superseded_out_of_memory_floors": [str(row.get("id")) for row in superseded],
            "columns_range": [xs[0], xs[-1]], "capacities_mib": sorted({row_capacity_mib(row) for row in runs}),
            "regime": "one card", "physics": {"route": route, "suite": suite}, "basis": basis}


def door_run_floor_mib(cells: int, *, route: str, suite: str | None, levels: int, capacity_mib: float,
                       fullstep_lts: str | None) -> dict[str, Any] | None:
    """What the forecast door's one-card ask is never under on the WOOF-ArWen route: the measured one-card runs of this
    mode (``fullstep_lts`` ``shadow``: the larger of :data:`FULLSTEP_LTS_RUNS` and the fixed step's; ``fixed``:
    :func:`fixed_step_runs`) at the card's own memory (``capacity_mib``), as :func:`fullstep_lts_floor` and
    :func:`fixed_step_floor` read them, else the runs on the largest card below it; None for another mode or where
    fewer than two sizes were run.

    THE BREAKAGE IT PREVENTS (woof hex 0.7.0 candidate, 29 Nov 2026): on the WOOF-ArWen route (``arwen_mpas_column``) the
    door asked a 32 GB card for 5,183 / 8,418 / 14,875 / 17,224 MiB at 14,090 / 56,610 / 180,994 / 227,074 cells,
    where the fixed step's runs held 10,656 / 12,364 / 22,116 / 25,554 MiB (the shadow's 10,656 / 12,366 / 21,518 /
    22,016), and a 16 GB card for 2,380 MiB at 14,090 cells where the run held 5,394: a card with room between the
    ask and the peak was admitted for a run that could run out of memory."""
    if fullstep_lts == "shadow":
        # The shadow adds an observer to the fixed step: never under either one's runs.
        own: Sequence[Mapping[str, Any]] = (*FULLSTEP_LTS_RUNS, *FIXED_STEP_RUNS)

        def floor(capacity: float) -> dict[str, Any] | None:
            found = [value for value in (
                fullstep_lts_floor(cells, route=route, suite=suite, profile=None, levels=levels, capacity_mib=capacity),
                fixed_step_floor(cells, route=route, suite=suite, profile=None, levels=levels, capacity_mib=capacity))
                if value is not None]
            return max(found, key=lambda value: float(value["curve_mib"])) if found else None
    elif fullstep_lts == "fixed":
        own = FIXED_STEP_RUNS

        def floor(capacity: float) -> dict[str, Any] | None:
            return fixed_step_floor(cells, route=route, suite=suite, profile=None, levels=levels,
                                    capacity_mib=capacity)
    else:
        return None
    found = floor(float(capacity_mib))
    if found is None:
        # A card larger than every run's: the runs on the largest card below it (a floor, never a ceiling).
        below = [row_capacity_mib(row) for row in own if row_capacity_mib(row) < float(capacity_mib)]
        if below:
            found = floor(max(below))
    return found


#: What a suite's one-card run holds under active local time stepping, as a share of its fixed step's.  gfs_v17: each
#: step class keeps a GFS host of its own; the 192 to 3 km globe (40,418 cells, four classes, 6 h, RTX 5090, 21 Dec
#: 2026) held 23,740 MiB where its fixed step held 14,304.
ACTIVE_LTS_SHARE: dict[str, float] = {"gfs_v17": 23740.0 / 14304.0}


def active_lts_share(suite: str | None, fullstep_lts: str | None) -> float:
    """The factor a plan and the forecast door put on the fixed step's ask for a run of ``suite`` in this full-step
    local time stepping mode (1.0: no measured difference).

    THE BREAKAGE IT PREVENTS (0.7.15): the pair was priced as its fixed step (14,276 MiB for that globe), so a 16 GB
    card was admitted to a run that holds 23.7 GB."""
    return ACTIVE_LTS_SHARE.get(str(suite), 1.0) if fullstep_lts == "active" else 1.0


def _measured_floor(runs: Sequence[Mapping[str, Any]], cells: int, *, route: str, suite: str | None,
                    profile: str | None, levels: int, capacity_mib: float, plain_takes_profiles: bool,
                    label: str, own_class_first: bool = False) -> dict[str, Any] | None:
    from . import numerics

    rows = [row for row in runs
            if row["route"] == route and int(row["levels"]) == int(levels) and row.get("suite") == suite
            and row.get("numerics", "fast") == numerics.mode()
            and ((profile is None and plain_takes_profiles) or row.get("profile") == profile)
            and row_capacity_mib(row) >= float(capacity_mib) * (1.0 - HELD_CAPACITY_TOLERANCE)]
    if own_class_first:
        # The smallest card memory whose own runs reach this size prices it from its runs alone (and those of
        # smaller memories still at or above the plan's); larger cards' runs only past every such reach.  THE
        # BREAKAGE IT PREVENTS (29 Nov 2026): taken size by size, a 16 GB card's 180,994-cell ArWen globe was priced
        # from a 32 GB card's run there (22,116 MiB) between its own runs at 163,842 and 192,256 cells (12,610 and
        # 12,960 MiB on that card), so a run its own card holds was refused.
        for reach in sorted({row_capacity_mib(row) for row in rows if row["status"] == "complete"}):
            sizes = sorted({int(row["cells"]) for row in rows
                            if row["status"] == "complete" and row_capacity_mib(row) == reach})
            if len(sizes) >= 2 and float(cells) <= sizes[-1] * (1.0 + LTS_SIZE_TOLERANCE):
                rows = [row for row in rows if row["status"] != "complete" or row_capacity_mib(row) <= reach]
                break
    # At each size, the completed runs measured with the card memory nearest the plan's from above (a 32 GB card's
    # run held 10,656 MiB on the ArWen route where a 16 GB card's held 4,424 at the same mesh).
    nearest: dict[int, float] = {}
    for row in rows:
        if row["status"] == "complete":
            size = int(row["cells"])
            nearest[size] = min(nearest.get(size, math.inf), row_capacity_mib(row))
    rows = [row for row in rows if row["status"] != "complete" or row_capacity_mib(row) == nearest[int(row["cells"])]]
    # The runs as points: the largest peak at each size (an out-of-memory run at what it was short of), made
    # non-decreasing in cells.
    peaks: dict[int, float] = {}
    for row in rows:
        size = int(row["cells"])
        peak = float(row["peak_process_vram_mib"] if row["status"] == "complete" else row["at_least_mib"])
        peaks[size] = max(peaks.get(size, 0.0), peak)
    completed = sorted({int(row["cells"]) for row in rows if row["status"] == "complete"})
    if len(completed) < 2:
        return None
    xs = sorted(peaks)
    ys: list[float] = []
    for size in xs:
        ys.append(max([peaks[size], *ys[-1:]]))
    x = float(cells)
    if x <= xs[0]:
        curve = ys[0]
    elif x >= xs[-1]:
        curve = ys[-1] + (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) * (x - xs[-1])
    else:
        i = next(i for i in range(1, len(xs)) if x <= xs[i])
        curve = ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    smallest, largest = completed[0], completed[-1]
    count = sum(row["status"] == "complete" for row in rows)
    return {"curve_mib": round(curve, 3), "floor_mib": round(curve * (1.0 + WHOLE_RUN_MARGIN), 3),
            "margin_fraction": WHOLE_RUN_MARGIN, "points_mib": [[size, round(y, 1)] for size, y in zip(xs, ys)],
            "observations": [row["id"] for row in rows], "columns_range": [smallest, largest],
            "regime": "one card", "physics": {"route": route, "suite": suite,
                                              **({"profile": profile} if profile is not None else {})},
            "basis": (f"{label} ({count} completed, {smallest:,} to {largest:,} cells, "
                      f"{levels} levels, card memory "
                      f"{', '.join(sorted({f'{row_capacity_mib(row):,.0f}' for row in rows}))} MiB): straight "
                      f"between neighbouring measured sizes, plus {WHOLE_RUN_MARGIN:.0%}"
                      + (f"; past the largest run ({largest:,} cells) the last segment's slope, derived"
                         if x > largest else ""))}


def regional_single_card(cells, card_profile, *, levels, suite, physics=(), budget_mib,
                         total_mib=None, run_margin=None, numerics=None, profile="*"):
    """The two forecast-entry gates' price for a single regional MPAS context."""
    from . import device_admission as admission
    from . import fast_memory
    from .mpasphys.memory_admission import single_context_model

    columns = math.ceil(cells)
    free = math.floor(budget_mib * admission.MIB)
    total = math.floor((budget_mib if total_mib is None else total_mib) * admission.MIB)
    configuration = "limited-area"
    compact = (single_context_model(card_profile, levels, columns, configuration=configuration,
                                    suite=suite, physics=physics) if physics is not None else None)
    local = admission.model_for_card(card_profile, configuration, levels)
    rank = admission.model_for_card(card_profile, "global", levels)

    fast_factor, fast_row = admission.planned_fast_memory(suite, configuration, numerics=planned_numerics(numerics),
                                                          profile=profile)
    fast_row = None if fast_row is None else fast_row.for_card(card_profile)

    def price(columns, margin, models, fast_row=fast_row):
        base = max(admission.route_required_free_bytes(columns, model, route="mpas", suite=suite,
                                                       run_margin=margin) for model in models)
        return admission.apply_fwd_speed_memory(base, fast_factor, fast_row, run_margin=margin, cells=columns,
                                                levels=levels)

    models = (compact,) if compact else (local, rank)
    required = price(columns, run_margin, models)
    # The forecast door keeps small work areas where only their memory is too much (fast_memory.give_back).
    small_row = None if fast_row is None or not fast_memory.automatic() else fast_row.small()
    for form in fast_memory.forms(fast_row)[1:]:
        if required > free:
            fast_row = form
            required = price(columns, run_margin, models, form)
    small = small_row is not None and fast_row.work_areas == "small"
    peak = (admission.apply_fwd_speed_memory(math.ceil(compact.predict_bytes(columns)), fast_factor, fast_row,
                                             run_margin=0.0, cells=columns, levels=levels) if compact else price(columns, 0.0, models, fast_row))
    upper = compact.peak_knots[-1][0] if compact else max(columns, local.max_cells(free), rank.max_cells(free))
    lower = compact.peak_knots[0][0] if compact else 1

    def price_for_fit(columns):
        return price(columns, run_margin, models, small_row or fast_row)

    def price_below_row(columns):
        return price(columns, run_margin, (local, rank), small_row or fast_row)

    return {
        "predicted_mib": round(peak / admission.MIB, 1),
        "margin_mib": round((required - peak) / admission.MIB, 1),
        "required_free_mib": round(required / admission.MIB, 1),
        "fits": required <= free,
        **({"work_areas": "small"} if small and required <= free else {}),
        "cells_that_fit": admission.max_fitting_cells(price_for_fit, free, upper,
                                                     lower=lower, below_price=price_below_row),
        **admission.pool_pressure_verdict(price_for_fit, required, free, total, upper,
                                        lower=lower, below_price=price_below_row),
        "short_by_mib": round(max(0, required - free) / admission.MIB, 1),
        "row_measured": bool(compact) or bool(local.measured and rank.measured),
        "row": compact.provenance if compact else admission.row_key(configuration, card_profile),
    }


def card_budget_mib(card: Mapping[str, Any], budget_mib: float | None) -> tuple[float, str, float]:
    """What each card of a plan's row is priced against, its basis, and the card memory its measured runs are chosen by.

    The budget is ``--vram-gib`` when given, else the free memory the forecast door read on an idle card of this class
    (:func:`woof.hex.mesh_point.card_usable_mib`, else the nameplate labelled as such), on every card of every row, the
    same basis the one-card regional row uses (:func:`woof.hex.mesh_point.device_verdict`).  The card memory that picks
    which measured runs price a size (``capacity_mib``, :func:`_by_capacity`) stays the nameplate: a measured row's
    capacity is its card's nameplate or its ``card_capacity_mib``.

    THE BREAKAGE IT PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026): one-card regional rows were moved to the idle
    free reading, while every row of ``card_fit.predict`` (global plans, the 2-, 4- and 8-card rows of ``mesh-plan
    --plan-only``) still compared a card's need with its nameplate (16,303 MiB on a 16 GB card where the door reads
    15,610.5 MiB free), so a row said N cards fit where the forecast door then refuses each card.
    """
    from .mesh_point import card_usable_mib

    nameplate = float(card["nameplate_mib"])
    if budget_mib is not None:
        return float(budget_mib), "--vram-gib", float(budget_mib)
    if card.get("usable_mib") is not None:
        return float(card["usable_mib"]), str(card.get("usable_basis") or "the card's usable memory"), nameplate
    usable, basis = card_usable_mib(str(card["admission_card"]), nameplate)
    return float(usable), basis, nameplate


def predict(cells: float, *, card: Mapping[str, Any], levels: int,
            dt_seconds: float, hours: float, budget_mib: float | None = None,
            table: Mapping[str, Any] | None = None,
            observations: Sequence[Mapping[str, Any]] | None = None,
            suite: str | None = None, route: str | None = None, cards: int = 1,
            profile: str | None = None, finest_dx_m: float | None = None,
            fullstep_lts: str | None = None, regional: bool = False,
            numerics: str | None = None) -> dict[str, Any]:
    """One card's peak and verdict for a globe of ``cells`` run on ``cards`` same-host cards of this kind, on the
    physics named (``suite``/``route``/``profile``; none named is the hex default for a mesh of ``finest_dx_m``).  ``fullstep_lts``: the full-step LTS mode the forecast runs
    (``shadow`` is priced from its own measured runs where they apply, :func:`fullstep_lts_floor`).  ``numerics``:
    the mode the forecast will run (None: this process's); a WOOF-ArWen suite whose state a switch changes is priced in
    the state the run will hold (``device_admission.planned_state_words``: gfs_v17 in binary32 by default, binary64
    under strict numerics or with the default held off), as the forecast and global doors price it."""
    from . import device_admission as admission
    from .global_door import load_table

    if not all(math.isfinite(float(v)) and float(v) > 0
               for v in (cells, levels, dt_seconds, hours)):
        raise MpasPortError("card-fit requires finite positive cells, levels, timestep and hours")
    budget, budget_basis, capacity = card_budget_mib(card, budget_mib)
    if not math.isfinite(budget) or budget <= 0:
        raise MpasPortError("card-fit memory budget must be finite and positive")
    if int(cards) != cards or int(cards) < 1:
        raise MpasPortError(f"card-fit prices one or more cards, got {cards!r}")
    cards = int(cards)
    route, suite, profile = run_physics(suite, route, profile=profile, finest_dx_m=finest_dx_m)
    run_numerics = planned_numerics(numerics)
    # The key the door prices this suite's measured runs under, in the state the run will hold (gfs_v17's binary32
    # default, its binary64 state under strict numerics or with the default held off): never the plain key for a
    # run that takes the switched state, never the switched key for a run that does not.
    state = admission.planned_state_words(suite, numerics=run_numerics) if route == "arwen" else None
    priced = suite if state is None else str(state["priced_as"])
    count = math.ceil(cells)
    columns = math.ceil(count / cards)
    from .mesh_point import admission_profile

    card_profile = admission_profile(str(card["admission_card"]), requested=card.get("requested"))
    # Runs a caller names price the plan alone; none named, every shipped and door run (one_card_runs).
    named_runs = observations
    if observations is None:
        observations = shipped_observations()
    if cards > 1 and route == "mpas":
        return _ledger_predict(count, card=card, card_profile=card_profile, levels=int(levels), dt_seconds=dt_seconds,
                               hours=hours, budget=budget, capacity=capacity, budget_basis=budget_basis, table=table,
                               observations=observations, suite=suite,
                               profile=profile, cards=cards, regional=regional and not fullstep_lts,
                               numerics=run_numerics)
    model = admission.model_for_run(card_profile, configuration="global", levels=int(levels),
                                    route=route, suite=suite, cells=columns) if cards == 1 and profile is None else admission.model_for_card(
                                        card_profile, configuration="global", levels=int(levels))
    if cards > 1:
        model = admission.samehost_rank_model(model, ranks=cards)
    base_peak = model.predict_bytes(columns) / admission.MIB
    required = model.required_bytes(columns) / admission.MIB
    margin = required - base_peak
    calibration = None
    predicted_peak = base_peak
    base_mib = lambda cells: model.predict_bytes(cells) / admission.MIB  # noqa: E731
    where = dict(card=str(card["admission_card"]), levels=int(levels), route=route, suite=suite, base_mib=base_mib,
                 capacity_mib=capacity)

    def physics_curve(chosen_profile: str | None) -> dict[str, Any] | None:
        # This suite (and profile) in this regime; then (ranks) its one-card curve times the largest measured rank
        # excess; then, for a plain suite only, the route's other suites.  A suite is never priced from another
        # suite while it has runs of its own.
        found = route_floor(observations, columns, cards=cards, profile=chosen_profile, **where)
        if found is None and cards > 1 and route != "arwen":
            excess = rank_excess(observations, route=route)
            single = route_floor(observations, columns, cards=1, profile=chosen_profile, **where)
            if excess is not None and single is not None:
                scaled = single["curve_mib"] * max(1.0, excess["ratio"])
                found = dict(single, curve_mib=round(scaled, 3),
                             floor_mib=round(scaled * (1.0 + WHOLE_RUN_MARGIN), 3),
                             regime=f"same-host ranks, {columns:,} columns per card", rank_excess=excess,
                             basis=(single["basis"] + f"; no multi-card run of this physics: its one-card curve at "
                                    f"a rank's columns times the largest measured rank excess ({excess['ratio']:.3f})"))
        if found is None and route != "arwen" and chosen_profile is None:
            found = route_floor(observations, columns, cards=cards, other_suites=True, **where)
        return found

    from .compact_memory import CompactFootprintModel
    # Earlier rows measured a different allocator policy. Applying their
    # peaks over this qualified whole-run model would undo its correction.
    curve = None
    if not isinstance(model, CompactFootprintModel):
        # A plain MPAS-route suite on one card: one curve from every card's runs, this card's fixed term added
        # (one_card_peak); else this card's own rows as before.
        if route == "mpas" and cards == 1 and profile is None:
            curve = one_card_peak(count, card=str(card["admission_card"]), levels=int(levels), route=route,
                                  suite=suite, capacity_mib=capacity, observations=named_runs)
        if curve is None:
            curve = physics_curve(None)
    if profile is not None and route != "arwen":
        # A profile only adds fields to its suite (aerosol Thompson: nc/nifa/nwfa and its workspace), so it is never
        # priced under the plain suite; with runs of its own it is priced from them where they are higher.
        own = physics_curve(profile)
        if own is None:
            excess = profile_excess(observations, route=route, suite=suite, profile=profile)
            if curve is not None and excess is not None:
                scaled = curve["curve_mib"] * max(1.0, excess["ratio"])
                curve = dict(curve, curve_mib=round(scaled, 3), floor_mib=round(scaled * (1.0 + WHOLE_RUN_MARGIN), 3),
                             physics={**curve["physics"], "profile": profile}, profile_excess=excess,
                             basis=(curve["basis"] + f"; no run of profile {profile} in this regime: the plain "
                                    f"suite's curve times its largest measured excess ({excess['ratio']:.3f})"))
            elif curve is not None:
                curve = dict(curve, physics={**curve["physics"], "profile": profile},
                             basis=curve["basis"] + f"; profile {profile} has no whole run: the plain suite's runs")
        elif curve is None or own["floor_mib"] >= curve["floor_mib"]:
            curve = own
        else:
            curve = dict(curve, physics={**curve["physics"], "profile": profile},
                         basis=curve["basis"] + f"; the plain suite's runs, above profile {profile}'s own here")
    # Never lower device_admission: the curve is a floor on its peak.
    if curve is not None and curve["floor_mib"] > predicted_peak:
        predicted_peak = curve["floor_mib"]
        calibration = curve
    required = predicted_peak + margin
    if route != "mpas" and profile is None:
        # THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 to 0.7.3): on the ArWen route a plan asked the door's own price
        # (device_admission's measured runs of its suite) only for suites with fixed-step runs on one card, so a
        # gfs_v17 plan was priced from the route's other suites alone: 20,655 MiB on a 96 GB card at 163,842 cells,
        # where the door asks 47,559 MiB. The plan never asks less than the forecast door will ask for this suite: on
        # one card its one-card price, on several the price of the card holding the largest rank (its local columns
        # estimated from the cell count, as the MPAS route's plan does).
        from .device_admission import ROUTE_RUN_MARGIN, arwen_shared_card_floor_bytes, arwen_suite_floor_bytes
        if cards == 1:
            suite_floor = arwen_suite_floor_bytes(columns, int(levels), priced, card=card_profile,
                                                  numerics=run_numerics)
        else:
            # Each rank process copies the whole mesh's gfs_v17 drag coordinate at step 1 (mesh_cells).
            from .mpasphys.rank_ledger import largest_rank
            suite_floor = arwen_shared_card_floor_bytes([largest_rank(int(cells), cards)["local_cells"]],
                                                        int(levels), priced, card=card_profile,
                                                        numerics=run_numerics, mesh_cells=count)
        if suite_floor is not None and suite_floor / admission.MIB > required:
            required = suite_floor / admission.MIB
            predicted_peak = max(predicted_peak, required / (1.0 + ROUTE_RUN_MARGIN))
    admitted = admission_required_mib(card_profile, columns, int(levels), suite) \
        if route == "mpas" and cards == 1 and profile is None else None
    if calibration is not None and admitted is not None:
        # THE BREAKAGE THIS PREVENTS (render-anywhere items 5 and 12, five hrrrv5 globes on the RTX 5090, 22 Nov
        # 2026): the plan added the footprint model's whole margin on top of a whole-run curve that already carries
        # its own 10 per cent, and quoted 18 to 21 per cent over what the forecast's admission then asked (29,699
        # against 24,773 MiB at Singapore-Sabah), so a run could be put on a bigger machine than it needs. The plan
        # now asks what the forecast will ask: the admission's own price for this card, suite and size
        # (memory_admission.rank_requirements, the forecast door's), never below the measured runs' curve and its
        # 10 per cent.
        required = max(admitted, float(calibration["floor_mib"]))
    door = None

    def held_to(floor: Mapping[str, Any], mode: str, also: float = 0.0) -> dict[str, Any]:
        # A mode's own measured runs price it here, never under device admission's own ask, never under what the
        # forecast door will ask at its start (the MPAS route's rank_requirements; on the ArWen route the door's ask,
        # which is itself never under these runs, door_run_floor_mib, nor under the suite's own runs), never under a
        # measured run (``also``: the fixed step's measured floor under the shadow, which adds an observer to it).
        nonlocal predicted_peak, required, calibration, door
        if route == "mpas":
            door = admission_required_mib(card_profile, columns, int(levels), suite,
                                          qualified=profile is None and mode == "fixed")
        else:
            from .device_admission import ROUTE_RUN_MARGIN, arwen_suite_floor_bytes
            suite_floor = arwen_suite_floor_bytes(columns, int(levels), priced, card=card_profile,
                                                  numerics=run_numerics)
            runs_floor = door_run_floor_mib(columns, route=route, suite=suite, levels=int(levels), capacity_mib=capacity,
                                            fullstep_lts=mode)
            # The door prices the shadow with the card's own row (forecast_door.resolve_admission_model).
            door_model = model if mode == "fixed" else admission.model_for_card(card_profile, configuration="global",
                                                                                levels=int(levels))
            door = max(door_model.required_bytes(columns) / admission.MIB,
                       0.0 if suite_floor is None else suite_floor / admission.MIB,
                       0.0 if runs_floor is None else float(runs_floor["curve_mib"]) * (1.0 + ROUTE_RUN_MARGIN))
        before = {"predicted_peak_mib": round(predicted_peak, 3), "required_free_mib": round(required, 3),
                  "whole_run_floor": calibration}
        new_peak = max(base_peak, float(floor["floor_mib"]), also)
        new_required = max(float(floor["floor_mib"]), also, model.required_bytes(columns) / admission.MIB,
                           0.0 if door is None else door)
        if count > int(floor["columns_range"][1]) * (1.0 + LTS_SIZE_TOLERANCE):
            # Past the largest run its line is derived: it may raise the price before it, never lower it.
            new_peak, new_required = max(new_peak, predicted_peak), max(new_required, required)
            floor = dict(floor, basis=floor["basis"] + "; never under the price before it there")
        predicted_peak, required, calibration = new_peak, new_required, floor
        return before

    step_floor = curve_price = lts_floor = fixed_step = None
    if fullstep_lts in (None, "shadow") and cards == 1:
        # THE BREAKAGE IT PREVENTS (woof hex 0.7.0 candidate, 29 Nov 2026), both ways on one card: the ArWen route
        # (arwen_mpas_column) was priced under what its fixed-step runs held on graded globes below the one 32 GB run
        # its curve had (8,353 MiB asked at 14,090 cells), so a run it admitted could run out of memory; and the GFS
        # cold-start recipe on 32 GB cards carried one 96 GB run's ratio to the plain suite down to every smaller
        # size (23,720 MiB asked at 14,090 cells), so small cards refused or queued runs for no measured reason.
        # FIXED_STEP_RUNS are those runs; the rule is the shadow's (fullstep_lts_floor).
        step_floor = fixed_step_floor(count, route=route, suite=suite, profile=profile, levels=int(levels),
                                      capacity_mib=capacity, observations=observations)
        if step_floor is not None:
            curve_price = held_to(step_floor, "fixed")
    if fullstep_lts == "shadow" and cards == 1:
        lts_floor = fullstep_lts_floor(count, route=route, suite=suite, profile=profile, levels=int(levels),
                                       capacity_mib=capacity)
        if lts_floor is not None:
            fixed_step = held_to(lts_floor, "shadow",
                                 0.0 if step_floor is None else float(step_floor["floor_mib"]))
    share = active_lts_share(suite, fullstep_lts)
    if share > 1.0:
        predicted_peak, required = predicted_peak * share, required * share
        admitted = None if admitted is None else admitted * share
    fast_memory = None
    if route == "mpas":
        # the state the measured runs were made in: the fixed step, or rate classes with runs of their own
        rate_classes = fullstep_lts == "active" and profile in (None, admission.RATE_CLASSES)
        plain = cards == 1 and (fullstep_lts is None or rate_classes)
        predicted_peak, required, fast_memory, fast_price = _with_fast_memory(
            predicted_peak, required, suite, "limited-area" if regional else "global", numerics=run_numerics,
            card=card_profile,
            budget_mib=budget, cells=count if plain else None, levels=int(levels),
            profile=(admission.RATE_CLASSES if rate_classes else admission.ANY_PROFILE if regional and profile is None
                     else profile))
        admitted, door = (None if value is None else fast_price(value) for value in (admitted, door))
    table = load_table() if table is None else table
    runtime = runtime_estimate(
        runtime_rows(observations, table, card=str(card["admission_card"]), card_name=card_profile.name),
        cells=count, levels=int(levels), dt_seconds=dt_seconds, hours=hours, route=route, suite=suite,
        profile=profile, card=str(card["admission_card"]), cards=cards)
    return {
        "schema": "gpuwm-hex.card-fit/v1", "cells": count, "levels": levels,
        "dt_seconds": dt_seconds, "hours": hours, "cards": cards, "columns_per_card": columns,
        "physics": {"route": route, "suite": suite, **({"profile": profile} if profile is not None else {})},
        "predicted_peak_mib": round(predicted_peak, 3),
        "base_predicted_peak_mib": round(base_peak, 3),
        "whole_run_floor": calibration,
        "required_free_mib": round(required, 3), "budget_mib": budget, "budget_basis": budget_basis,
        "forecast_admission_mib": None if admitted is None else round(admitted, 3),
        "fits": required <= budget, "model": model.as_dict(), "runtime": runtime,
        "scope": ("per card, at the card count given, from the whole runs of the physics named; memory terms "
                  "outside the measured levels and sizes are derived; launch rechecks actual free memory"),
        **({} if state is None else {"physics_state": state}),
        **({} if fast_memory is None else {"fast_memory": fast_memory}),
        **_step_one_copy(count, int(levels), priced if route == "arwen" else None,
                         None if cards == 1 else [_largest_rank_columns(count, cards)]),
        "host_memory": host_fit.plan_host_memory(count, route=route, suite=priced, profile=profile, cards=cards),
        **({} if curve_price is None and fixed_step is None else {
            "forecast_admission_mib": None if door is None else round(door, 3)}),
        **({} if curve_price is None else {
            "fixed_step_runs": {"priced_from": "its own measured runs (fixed_step_floor)", "floor": step_floor,
                                "curve_price": curve_price}}),
        **({} if fixed_step is None else {
            "fullstep_lts": {"mode": fullstep_lts, "priced_from": "its own measured runs (fullstep_lts_floor)",
                             "fixed_step_price": fixed_step}}),
    }


def _largest_rank_columns(cells: int, cards: int) -> int:
    """The largest rank's local columns of ``cells`` split over ``cards`` (the plan's rank price reads the same)."""
    from .mpasphys.rank_ledger import largest_rank

    return int(largest_rank(int(cells), int(cards))["local_cells"])


def _step_one_copy(cells: int, levels: int, priced: str | None,
                   local_cells: Sequence[int] | None = None) -> dict[str, Any]:
    """A plan's record of gfs_v17's step-1 copy of the drag coordinate, which its card price carries on woof before
    3.0.18 (``device_admission.gfs_v17_step_one_copy_bytes``: one interface field of the whole mesh, once per rank
    process on each card; ``local_cells``: the largest rank's columns when the plan splits the mesh over cards);
    empty for every other suite and engine."""
    from .device_admission import MIB, gfs_v17_step_one_copy_bytes, gfs_v17_step_one_copy_price_words

    size = gfs_v17_step_one_copy_bytes(int(cells), int(levels), priced)
    if not size:
        return {}
    added, words = gfs_v17_step_one_copy_price_words(int(cells), int(levels), priced, local_cells=local_cells)
    return {"step_one_copy": {"mib": round(size / MIB, 3), "added_mib": round(added / MIB, 3), "words": words}}


def plan_memory_lines(fit: Mapping[str, Any]) -> list[str]:
    """A plan's printed words for the state its card price is in (:func:`predict`'s ``physics_state``), the step-1
    copy that price carries (``step_one_copy``) and the host memory it names (``host_memory``,
    :func:`woof.hex.host_fit.plan_host_memory`)."""
    lines = []
    state = fit.get("physics_state")
    if state:
        lines.append(f"  state            priced as {state['priced_as']}: {state['state']}, {state['why']}")
    copy = fit.get("step_one_copy")
    if copy:
        lines.append(f"  step-1 copy      {copy['words']}")
    host = fit.get("host_memory")
    if host:
        if host.get("figure_mib") is None:
            lines.append(f"  host memory      not priced: {host['basis']}")
        else:
            lines.append(f"  host memory      {host['figure_mib']:,.0f} MiB, {host['basis']}; covers "
                         f"{host['covers']} (the pool's host_mib: the process tree's summed resident memory)")
    return lines


def planned_numerics(numerics: str | None = None) -> str:
    """The numerics mode a planned forecast runs: ``numerics`` as named, else this process's (``woof.hex.numerics``);
    strict when ``GPUWM_WRF_EXACT=1`` (an exact run, which needs strict)."""
    import os

    from . import numerics as _numerics

    mode = _numerics.mode() if numerics is None else _numerics.normalise(numerics, "numerics")
    return "strict" if str(os.environ.get("GPUWM_WRF_EXACT", "") or "").strip() == "1" else mode


def forecast_numerics(flags: Sequence[str]) -> str | None:
    """The ``--numerics`` a forecast's own words name (``--forecast-arg=--numerics=strict``), else None (the plan's
    process mode, which the forecast inherits)."""
    words = [str(item) for item in flags]
    named = None
    for index, item in enumerate(words):
        if item.startswith("--numerics="):
            named = item.split("=", 1)[1]
        elif item == "--numerics" and index + 1 < len(words):
            named = words[index + 1]
    return None if named is None else str(named).strip().lower()


def _with_fast_memory(peak: float, required: float, suite: str | None, configuration: str, *,
                      budget_mib: float, numerics: str | None = None, card: Any = None, cells: int | None = None,
                      levels: int | None = None, profile: str | None = "*",
                      ) -> tuple[float, float, dict[str, Any] | None, Callable[[float], float]]:
    """A plan's peak and required MiB in the state the run will take: the measured row of the binary32 default where
    the shape has one, unchanged without a row, under strict numerics or with the default held off. ``cells`` and
    ``levels``: one run alone on its card. With small work areas where ``budget_mib`` does not hold the full ones, as the
    forecast door takes them. Last, the function that prices any other required MiB the same way."""
    from . import device_admission as admission, fast_memory

    factor, row = admission.planned_fast_memory(suite, configuration, numerics=numerics, profile=profile)
    if row is None:
        return peak, required, None, float
    row = row.for_card(card)

    def price(value: float, run_margin: float | None = None) -> float:
        return admission.apply_fwd_speed_memory(math.ceil(value * admission.MIB), factor, row, run_margin=run_margin,
                                                cells=cells, levels=levels) / admission.MIB

    for form in fast_memory.forms(row)[1:]:
        if price(required) > budget_mib:
            row = form                                                          # ``price`` reads the name
    fast = {**row.record(cells, levels), "configuration": configuration, "receipt": row.receipt}
    return price(peak, 0.0), price(required), fast, price


def admission_required_mib(card_profile: Any, columns: int, levels: int, suite: str | None,
                           qualified: bool = True) -> float | None:
    """What the forecast door's MPAS device admission asks of one card for one member of ``columns`` cells, in MiB
    (the same function the door prices the run with), or None when it cannot be priced here.  ``qualified``: False
    for a run the door prices with the card's legacy row, not a compact row (memory_admission.qualified_defaults: an
    experiment profile such as the GFS recipe's hrrr-like-aerosol, or a full-step LTS mode).

    THE BREAKAGE ``qualified`` PREVENTS (woof hex 0.7.0 candidate, 29 Nov 2026): the plan read the compact row for
    the GFS recipe and the shadow at 56,610 cells (10,162 MiB on a 32 GB card, 7,314 on a 16 GB card) where the door
    asked 11,335 MiB with the legacy row, so the plan put runs on cards the door then refused."""
    try:
        from . import device_admission as admission
        from .mpasphys.memory_admission import rank_requirements

        need = rank_requirements([int(columns)], [0], {0: card_profile}, int(levels), single_context=True,
                                 configuration="global", suite=suite, qualified=bool(qualified),
                                 environ={})  # the plan adds the fast price itself, in the state the run will take
        return float(need[0]) / admission.MIB
    except Exception:  # noqa: BLE001 - the plan then keeps its curve and margin
        return None


#: The card counts a plan tries when one card does not hold the run (one host's same-host ranks).
CARD_COUNTS = (1, 2, 3, 4, 5, 6, 7, 8)


def by_card_count(cells: float, **kwargs: Any) -> dict[str, Any]:
    """The per-card price at every count in :data:`CARD_COUNTS`, and the fewest cards that hold the run."""
    rows = []
    for count in CARD_COUNTS:
        fit = predict(cells, cards=count, **kwargs)
        rows.append({"cards": count, "columns_per_card": fit["columns_per_card"],
                     "predicted_peak_mib": fit["predicted_peak_mib"],
                     "required_free_mib": fit["required_free_mib"], "fits": fit["fits"],
                     "rests_on": rests_on(fit)})
        floor = fit.get("whole_run_floor") or {}
        if floor.get("card_fixed_mib") is not None:
            rows[-1].update(card_fixed_mib=floor["card_fixed_mib"],
                            curve_less_card_fixed_mib=floor["curve_less_card_fixed_mib"])
    fewest = next((row["cards"] for row in rows if row["fits"]), None)
    return {"by_cards": rows, "fewest_cards_that_fit": fewest,
            "budget_mib": fit["budget_mib"], "budget_basis": fit.get("budget_basis")}


def rests_on(fit: Mapping[str, Any]) -> list[str]:
    """The measured runs (or measured rows) a price rests on, by name: the runs either side of it on the whole-run
    curve that set it, the rank ledger's row for a split member, the forecast door's own ask where that is higher,
    else the footprint row.  So a memory row on the site can say which run it stands on."""
    floor = fit.get("whole_run_floor") or {}
    named: list[str] = []
    if floor.get("rests_on"):
        named += [str(value) for value in floor["rests_on"]]
    elif floor.get("observation"):
        named.append(str(floor["observation"].get("id") or floor["observation"].get("receipt_sha256")))
    elif floor.get("observations"):
        named += [str(value) for value in floor["observations"][-2:]]
    ledger = fit.get("rank_ledger") or {}
    if ledger.get("row"):
        named.append(f"rank ledger row {ledger['row']}")
    admitted = fit.get("forecast_admission_mib")
    if admitted is not None and float(admitted) >= float(fit["required_free_mib"]) - 0.5 and \
            (not floor or float(admitted) > float(floor.get("floor_mib", 0.0)) + 0.5):
        named.append("the forecast door's own ask (device_admission whole-run rows)")
    if not named:
        model = fit.get("model") or {}
        named.append(str(model.get("provenance") or model.get("row") or "the footprint model")[:200])
    return named


def comparison(prediction: Mapping[str, Any], measured: Mapping[str, Any]) -> dict[str, Any]:
    """A per-card prediction against the stage's largest card.

    THE BREAKAGE IT PREVENTS (hex 0.4.10 review, eight-card system 2026-10-29): the stage's peak is summed over every card its
    processes hold, so a 2-card run's receipt compared a 28,722 MiB per-card prediction with 60,722 MiB (both cards)
    and said the plan was 52.7 % under.  The error is taken against the largest card (``peak_card_vram_mib``), the
    stage total kept beside it."""
    total = measured.get("peak_process_vram_mib")
    peak = measured.get("peak_card_vram_mib", total)
    wall = measured["wall_seconds"]
    expected = prediction["runtime"]["seconds"]
    return {
        "predicted_peak_mib": prediction["predicted_peak_mib"],
        "measured_peak_process_vram_mib": total,
        "measured_peak_card_vram_mib": peak,
        "memory_error_percent": None if peak is None or peak <= 0 else
            round(100 * (prediction["predicted_peak_mib"] / peak - 1), 3),
        "predicted_forecast_seconds": expected, "measured_forecast_seconds": wall,
        "runtime_error_percent": None if expected is None else round(100 * (expected / wall - 1), 3),
        "instrument": "1 s compute-process samples of the stage process group, per card (the largest card) and summed; subsecond peaks can be missed; wall includes process startup and JIT",
    }


def _process_group(group: int) -> tuple[set[int], float, int]:
    pids: set[int] = set()
    ticks = 0.0
    threads = 0
    hz = os.sysconf("SC_CLK_TCK")
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) == group:
                pids.add(int(entry.name))
                ticks += (int(fields[11]) + int(fields[12])) / hz
                threads += int(fields[17])
        except (OSError, ValueError, IndexError):
            continue
    return pids, ticks, threads


def _gpu_memory_by_card(pids: set[int]) -> dict[str, float] | None:
    """MiB the processes ``pids`` hold on each card (by GPU UUID), or None when they hold none or nothing answers."""
    try:
        result = subprocess.run(
            [*__import__('woof.gpu_smi', fromlist=['command']).command(), "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
        if result.returncode:
            return None
        cards: dict[str, float] = {}
        for line in result.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) == 3 and int(parts[1]) in pids:
                cards[parts[0]] = cards.get(parts[0], 0.0) + float(parts[2])
        return cards or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None



class BackgroundStage:
    """A door stage started beside the foreground ones (the zoom globe's source fetch and decode beside its mesh
    and static, U-H6).

    No per-second sampling and no signal handlers: those belong to the foreground :func:`run_stage`. The child is
    reaped only in :meth:`finish`, so a foreground stage's RUSAGE_CHILDREN delta never counts this one's CPU; its own
    CPU comes from wait4, and its wall ends when it exits (waitid WNOWAIT), not when the door gets round to it."""

    def __init__(self, argv: Sequence[str], *, name: str, directory: Path,
                 env: Mapping[str, str] | None = None):
        import datetime
        import threading

        directory.mkdir(parents=True, exist_ok=True)
        self.name, self.argv = name, [str(a) for a in argv]
        self.log = directory / f"{name}.log"
        self._output = self.log.open("w")
        self._output.write("argv: " + repr(self.argv) + "\n")
        self._output.flush()
        self.started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._started = time.monotonic()
        self._ended: float | None = None
        self.process = subprocess.Popen(self.argv, stdout=self._output, stderr=subprocess.STDOUT,
                                        env=None if env is None else dict(env), start_new_session=True)
        self._watcher = threading.Thread(target=self._watch, name=f"stage-{name}", daemon=True)
        self._watcher.start()
        self._result: dict[str, Any] | None = None

    def _watch(self) -> None:
        try:
            os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOWAIT)
        except ChildProcessError:
            pass
        self._ended = time.monotonic()

    def finish(self) -> dict[str, Any]:
        """Wait for the stage, reap it and return its row (the shape :func:`run_stage` returns)."""
        if self._result is not None:
            return self._result
        self._watcher.join()
        _pid, status, usage = os.wait4(self.process.pid, 0)
        code = os.waitstatus_to_exitcode(status)
        self.process.returncode = code
        self._output.close()
        wall = (self._ended or time.monotonic()) - self._started
        cpu = usage.ru_utime + usage.ru_stime
        self._result = {
            "stage": self.name, "argv": self.argv, "returncode": code, "started_utc": self.started_utc,
            "wall_seconds": round(wall, 3), "cpu_seconds": round(cpu, 3),
            "average_cpu_cores": round(cpu / max(wall, .001), 3), "peak_process_vram_mib": None,
            "log": str(self.log), "background": True}
        return self._result

    def cancel(self) -> None:
        """Stop the stage (the door failed before it needed it) and reap it."""
        if self._result is not None:
            return
        if self._ended is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        self.finish()


def start_stage(argv: Sequence[str], *, name: str, directory: Path,
                env: Mapping[str, str] | None = None) -> BackgroundStage:
    """Start a door stage beside the foreground ones; :meth:`BackgroundStage.finish` joins it."""
    return BackgroundStage(argv, name=name, directory=directory, env=env)


def run_stage(argv: Sequence[str], *, name: str, directory: Path,
              env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Run an existing door with logs; never substitute whole-card usage."""
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / f"{name}.log"
    samples = directory / f"{name}.samples.csv"
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = None
    max_threads = 0
    last_ticks = 0.0
    last_time = started
    single_seconds = 0.0
    longest_single = 0.0
    card_peaks: dict[str, float] = {}
    with log.open("w") as output, samples.open("w", newline="") as stream:
        output.write("argv: " + repr(list(argv)) + "\n")
        output.flush()
        writer = csv.writer(stream)
        writer.writerow(["elapsed_seconds", "cpu_cores", "threads", "process_vram_mib", "pids"])
        process = subprocess.Popen(list(argv), stdout=output, stderr=subprocess.STDOUT,
                                   env=None if env is None else dict(env), start_new_session=True)
        def interrupted(signum, _frame):
            from .run_stop import RunStopped
            raise RunStopped(signum)

        previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            while True:
                now = time.monotonic()
                pids, ticks, threads = _process_group(process.pid)
                by_card = _gpu_memory_by_card(pids)
                gpu = sum(by_card.values()) if by_card else None
                if gpu is not None:
                    peak = max(peak or 0, gpu)
                    for uuid, used in by_card.items():
                        card_peaks[uuid] = max(card_peaks.get(uuid, 0.0), used)
                cores = max(0, ticks - last_ticks) / max(now - last_time, .001)
                if .7 <= cores <= 1.3 and gpu is None:
                    single_seconds += now - last_time
                else:
                    longest_single = max(longest_single, single_seconds)
                    single_seconds = 0
                max_threads = max(max_threads, threads)
                writer.writerow([round(now - started, 3), round(cores, 3), threads, gpu, " ".join(map(str, sorted(pids)))])
                stream.flush()
                last_ticks, last_time = ticks, now
                if process.poll() is not None:
                    break
                time.sleep(1)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.monotonic() - started
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    return {
        "stage": name, "argv": list(argv), "returncode": process.returncode,
        "wall_seconds": round(wall, 3), "cpu_seconds": round(cpu, 3),
        "average_cpu_cores": round(cpu / wall, 3), "maximum_sampled_threads": max_threads,
        "peak_process_vram_mib": peak, "peak_card_vram_mib": max(card_peaks.values()) if card_peaks else None,
        "peak_vram_mib_by_card": card_peaks, "log": str(log), "samples": str(samples),
        "longest_single_core_cpu_only_seconds": round(max(longest_single, single_seconds), 3),
        "parallelism_environment": {key: (env or os.environ).get(key) for key in
                                    ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }
