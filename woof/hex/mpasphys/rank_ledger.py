# SPDX-License-Identifier: Apache-2.0
"""What ONE rank of an MPAS-route member holds on its own card, term by term.

THE BREAKAGE THIS PREVENTS (8 x RTX PRO 6000, woof hex 0.6.2, 2026-11-25).  A rank alone on its card was priced
from a curve drawn through runs of two different kinds: whole members on one card (one context, no ranks) and one
failed-allocation estimate of a rank of the 10 km globe.  Past 655,362 columns that curve's slope was the difference
between those two, 0.436 MiB a column, about five times what one card's curve holds, and the result was then
multiplied by a rank ratio (1.203) and a margin (1.10).  So:

* the 15 km globe (x1.2621442) on two cards was refused as "card 0 needs 487,536,348,137 bytes" for a rank of
  1,319,249 columns, while the whole 2,621,442 columns on one card were priced at 265,911,841,909 bytes: half the
  mesh at 1.8 times the price of all of it;
* below 655,362 columns the same curve was too LOW: the 24 km globe (x1.1024002) on 2, 4 and 8 cards was priced
  65,300, 35,403 and 18,496 MiB a card and the cards held 74,914, 42,508 and 23,338 MiB; the 13 km globe on 6 and 8
  cards 73,777 and 56,712 MiB against 88,099 and 69,456 MiB.  A box lease or a co-tenant sized from those prices was
  up to 14 GiB short.

WHAT IT IS INSTEAD.  A ledger (``data/mpas-rank-ledger.v1.json``): each row is one physics suite on one build, each
term is a group of arrays with the extent it scales with (the card, the rank's owned columns, or its local columns,
halo included) and the measured bytes per unit.  Two terms are read from numbers every run writes into its own
receipts (the resident physics fields a rank uploads, the output diagnostics buffers), so they can be checked on
any run; the rest is what the measured cards held beyond those, as one line in the rank's local columns.  The rows
carry the measured runs they were fitted on, rank by rank, and :func:`fit_measured` recomputes the terms from them.

TWO SIZES.  A rank process caches the work arrays its physics phases give back and returns them only when the card
is short (``woof.hex.device_memory_release``), so the card shows more than the run needs while it has room.  The
ledger therefore gives a rank's ``comfortable_bytes`` (what its card shows with room to spare: what a lease or a
co-tenant must leave it) and its ``required_bytes`` (comfortable less the cached work arrays a run was measured to
complete without).  The door refuses below ``required_bytes`` and says so when it admits below
``comfortable_bytes``.  ``required_bytes`` is the squeeze one run demonstrated (the 15 km globe on four 96 GB cards),
not a proven floor: a run that returns every cached block at every boundary has not been measured.

NO MARGIN ON THE RECEIPT-BACKED ROW.  Its line is fitted on ranks whose pool never returned a block, so each card's
last sample is its high-water and no sampler can have missed it, and its intercept is raised over every measured
card.  The rows of older builds have no pool receipts and cards sampled every 0.5 to 2 s: they keep the 10 %
``unsampled_allowance`` the curve they replace carried.

Ranks here are one rank process per card.  Several ranks sharing one card keep their own measured row
(``memory_admission.cotenant_card_bytes``), and one member alone on one card its one-card curve.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

MIB = 1024**2
DATA = Path(__file__).resolve().parents[1] / "data" / "mpas-rank-ledger.v1.json"

#: The extents a term scales with.
PER_CARD, PER_OWNED, PER_LOCAL = "card", "owned column", "local column"


@lru_cache(maxsize=1)
def table() -> dict[str, Any]:
    """The shipped ledger rows."""

    return json.loads(DATA.read_text())


def _level_factor(term: Mapping[str, Any], levels: int, row_levels: int) -> float:
    """How a term follows the level count.  ``"levels": "scale"`` (arrays with a level dimension, from the
    allocation census, and the resident physics fields): in proportion, more or fewer; ``"fixed"`` (arrays with
    none): not at all; unmarked (the fitted remainder, the diagnostics buffers): more levels cost proportionally
    more, fewer are not priced below the measured runs."""

    ratio = int(levels) / int(row_levels)
    how = term.get("levels")
    if how == "scale":
        return ratio
    if how == "fixed":
        return 1.0
    return max(1.0, ratio)


def _term_bytes(term: Mapping[str, Any], *, local: int, owned: int, scale: float) -> float:
    if term["per"] == PER_CARD:
        return float(term["bytes"])
    return float(term["bytes"]) * (owned if term["per"] == PER_OWNED else local) * scale


def price_row(row: Mapping[str, Any], local_cells: int, levels: int, owned_cells: int | None = None) -> dict[str, Any]:
    """One row's ledger for a rank of ``local_cells`` columns (halo included), ``owned_cells`` of them its own.

    Each per-column term follows the level count as it is marked (:func:`_level_factor`): the census's arrays with
    a level dimension in proportion, its arrays with none not at all, the rest never below the measured runs.
    ``owned_cells`` unknown: every local column is counted as owned (the larger price)."""

    local = int(local_cells)
    owned = local if owned_cells is None else int(owned_cells)
    if not 0 < owned <= local:
        raise ValueError(f"a rank owns 1 to its {local} local columns, got {owned}")
    scale = max(1.0, int(levels) / int(row["levels"]))
    entries, comfortable, required = [], 0.0, 0.0
    for term in row["terms"]:
        factor = _level_factor(term, int(levels), int(row["levels"]))
        size = _term_bytes(term, local=local, owned=owned, scale=factor)
        kept = bool(term.get("returned_under_pressure"))
        comfortable += size
        required += 0.0 if kept else size
        entries.append({"name": term["name"], "per": term["per"],
                        "count": 1 if term["per"] == PER_CARD else (owned if term["per"] == PER_OWNED else local),
                        "bytes_each": round(float(term["bytes"]) * (1.0 if term["per"] == PER_CARD else factor), 3),
                        "bytes": int(round(size)), "returned_under_pressure": kept, "from": term["from"]})
    allowance = float(row.get("unsampled_allowance", 0.0))
    if allowance:
        extra = allowance * required
        comfortable += extra
        required += extra
        entries.append({"name": (f"allowance for peaks between samples ({allowance:.0%} of the terms above: this row's "
                                 f"cards were sampled every 0.5 to 2 s and its build wrote no pool receipt)"),
                        "per": PER_CARD, "count": 1, "bytes_each": round(extra, 3), "bytes": int(round(extra)),
                        "returned_under_pressure": False, "from": row["id"]})
    return {"method": "rank ledger", "row": row["id"], "local_cells": local, "owned_cells": owned,
            "levels": int(levels), "level_scale": round(scale, 4), "entries": entries,
            "comfortable_bytes": int(round(comfortable)), "required_bytes": int(round(required))}


def _general(local: int, levels: int, owned: int | None, suite: str | None = None) -> dict[str, Any]:
    """The larger price of the general rows; a suite with a general row of its own is priced from its own rows.

    THE BREAKAGE IT PREVENTS (hex 0.7.0 refit, 26 Nov 2026): once the mesoscale_reference row was refitted on ranks
    after the halo-release fix, the convection_permitting row (two small 2-card ranks of hex 0.4.14, plus 10 %)
    extrapolated to 15 km ranks priced mesoscale_reference 4 to 10 GB above what its own measured ranks held."""

    rows = [row for row in table()["rows"] if row["general"]]
    own = [row for row in rows if suite is not None and suite in row["suites"]]
    return max((price_row(row, local, levels, owned) for row in (own or rows)),
               key=lambda priced: (priced["required_bytes"], priced["comfortable_bytes"]))


def _regional_row(card: Any, local_cells: int, levels: int, suite: str | None) -> Mapping[str, Any] | None:
    """The two-rank limited-area row for this card and run's measured range."""
    if card is None:
        return None
    row = next((row for row in table().get("regional_rows", ())
                if suite in row["suites"] and int(levels) == row["levels"]
                and row["card_name_contains"] in card.name and row["card_sm"] == card.multiprocessors
                and row["card_threads_per_sm"] == card.max_threads_per_sm
                and row["smallest_measured_local_columns"] <= local_cells <= row["largest_measured_local_columns"]),
               None)
    if row is None:
        return None
    from .. import numerics
    from ..compact_memory import default_workspace_policy
    from ..speed_words import LIMITER_BATCH
    from ..turbo_controls import fast_dycore_enabled, fast_io_enabled

    if (numerics.is_strict() or not default_workspace_policy() or os.environ.get(LIMITER_BATCH)
            or fast_dycore_enabled() or fast_io_enabled()
            or os.environ.get("WOOF_HEX_REGIONAL_RING_LBC", "1") != "1"):
        return None
    return row


def rank_ledger(local_cells: int, levels: int, *, suite: str | None = None,
                owned_cells: int | None = None, regional_card: Any = None) -> dict[str, Any]:
    """The ledger that prices one rank alone on its card.

    Every suite is priced on the general rows (the larger of them at this size).  A suite with measured splits of
    its own is also priced from its own row and the larger price is charged: at and above its smallest measured
    rank from the row itself; below it from the general price raised by the suite's excess over the general rows
    at that smallest measured size, so the price is continuous there and no intercept is extrapolated down to
    small ranks nobody measured. When ``regional_card`` identifies a default limited-area two-process split,
    select its measured row inside that row's range."""

    local = int(local_cells)
    regional = _regional_row(regional_card, local, levels, suite)
    if regional is not None:
        return dict(price_row(regional, local, levels, owned_cells), suite=suite, suite_measured=True,
                    configuration="limited-area")
    best = _general(local, int(levels), owned_cells, suite)
    for row in table()["rows"]:
        if row["general"] or suite is None or suite not in row["suites"] or row.get("route", "mpas") != "mpas":
            continue
        smallest = int(row["smallest_measured_local_columns"])
        if local >= smallest:
            own = price_row(row, local, levels, owned_cells)
        else:
            # the ratio on the row's own vertical grid, so the price never falls as levels are added
            at_row = price_row(row, smallest, int(row["levels"]))
            at_general = _general(smallest, int(row["levels"]), None)
            ratio = max(1.0, at_row["required_bytes"] / at_general["required_bytes"])
            excess = int(round(best["required_bytes"] * (ratio - 1.0)))
            own = dict(best, entries=list(best["entries"]), row=f"{best['row']} x {row['id']}",
                       comfortable_bytes=best["comfortable_bytes"] + excess,
                       required_bytes=best["required_bytes"] + excess)
            own["entries"].append({
                "name": (f"{suite} over the general rows (x{ratio:.4f} of what the rank needs: its measured excess "
                         f"at its smallest measured rank, {smallest:,} columns)"),
                "per": PER_CARD, "count": 1, "bytes_each": float(excess), "bytes": excess,
                "returned_under_pressure": False, "from": row["id"]})
        if own["required_bytes"] > best["required_bytes"]:
            best = own
    # Whether any row was measured on this suite: one that was not is priced from the general rows as they are,
    # and its record says so (a heavier suite's ranks hold more than this price until a row of its own is added).
    measured = suite is not None and any(suite in row["suites"] for row in table()["rows"])
    return dict(best, suite=suite, suite_measured=measured)


def rank_card_bytes(local_cells: int, levels: int, *, suite: str | None = None,
                    owned_cells: int | None = None) -> int:
    """Bytes a card must have free for one rank of ``local_cells`` columns: the ledger's ``required_bytes``."""

    return int(rank_ledger(local_cells, levels, suite=suite, owned_cells=owned_cells)["required_bytes"])


def words(ledger: Mapping[str, Any]) -> str:
    """A ledger in one clause, for a refusal."""

    largest = sorted(ledger["entries"], key=lambda entry: -entry["bytes"])[:3]
    parts = "; ".join(f"{entry['name']} {entry['bytes'] / MIB:,.0f} MiB" for entry in largest)
    other = "" if ledger.get("suite_measured", True) else " (no measured ranks of this suite: the general rows)"
    return (f"{ledger['local_cells']:,} local columns of which {ledger['owned_cells']:,} its own, {ledger['levels']} "
            f"levels{other}; largest terms: {parts}; with room to spare the card would show "
            f"{ledger['comfortable_bytes'] / MIB:,.0f} MiB")


# ---------------------------------------------------------------------------------------------------------------
# the fit: the shipped terms recomputed from the shipped measured runs
# ---------------------------------------------------------------------------------------------------------------
def _ranks(row: Mapping[str, Any], *, numerics: str = "fast") -> list[dict[str, Any]]:
    return [dict(rank, run=run["run"]) for run in row["measured_runs"] if run["numerics"] == numerics
            for rank in run["ranks"]]


def fit_measured(row: Mapping[str, Any]) -> dict[str, float]:
    """The receipt-backed row's terms from its measured runs (``measured_runs``: every rank's owned and local
    columns, its card's peak, the two receipt numbers and how often its pool returned cached blocks).

    * resident physics fields, bytes per owned column: the largest ``initial_upload_bytes / owned`` of any rank;
    * output diagnostics buffers, bytes per local column: the largest ``diagnostics_buffer_bytes / local``;
    * the rest of a card's peak (dynamics state, tendencies, mesh tables, physics work arrays, and the cached work
      arrays) as one line in local columns: the least-squares slope over the ranks whose pool never returned a
      block (their card shows everything the run ever held at once), and the intercept raised until no measured
      card of any run is above the line;
    * the cached work arrays a run completes without, bytes per local column: the run that returned cached blocks
      on every rank and has the largest ranks is the measured squeeze; its fullest card's distance under the line,
      per local column.
    """

    process = float(row["process_bytes"])
    ranks = _ranks(row)
    resident = max(rank["initial_upload_bytes"] / rank["owned_cells"] for rank in ranks)
    diagnostics = max(rank["diagnostics_buffer_bytes"] / rank["local_cells"] for rank in ranks)

    def rest(rank: Mapping[str, Any]) -> float:
        return (rank["card_peak_mib"] * MIB - process - resident * rank["owned_cells"]
                - diagnostics * rank["local_cells"])

    roomy_max = int(row.get("roomy_max_releases", 0))
    roomy = [rank for rank in ranks if rank["pool_releases"] <= roomy_max]
    n = float(len(roomy))
    sx = sum(float(rank["local_cells"]) for rank in roomy)
    sy = sum(rest(rank) for rank in roomy)
    sxx = sum(float(rank["local_cells"]) ** 2 for rank in roomy)
    sxy = sum(rank["local_cells"] * rest(rank) for rank in roomy)
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    intercept = (sy - slope * sx) / n
    intercept += max(rest(rank) - (intercept + slope * rank["local_cells"]) for rank in ranks)
    squeezed = [run for run in row["measured_runs"] if run["numerics"] == "fast"
                and all(rank["pool_releases"] > roomy_max for rank in run["ranks"])]
    tightest = max(squeezed, key=lambda run: max(rank["local_cells"] for rank in run["ranks"]))
    fullest = max(tightest["ranks"], key=lambda rank: rank["card_peak_mib"])
    # A squeezed run fills its card whatever it needs; what it demonstrably needs is no more than the free memory
    # it ran in (``squeezed_card_free_mib``: an empty card's free memory where the row names it).
    cap = row.get("squeezed_card_free_mib")
    if cap:
        # every rank of that run filled its card: the largest rank is the one whose need the free memory bounds
        fullest = max(tightest["ranks"], key=lambda rank: rank["local_cells"])
    squeezed = dict(fullest, card_peak_mib=min(fullest["card_peak_mib"], cap)) if cap else fullest
    cached = (intercept + slope * fullest["local_cells"] - rest(squeezed)) / fullest["local_cells"]
    if not 0.0 < cached < slope:
        raise ValueError("the squeezed run does not sit under the roomy runs' line")
    named = census_bytes(row)
    beyond = slope - cached - sum(named.values())
    if beyond < 0.0:
        raise ValueError("the allocation census names more bytes a column than the measured line holds")
    return {"resident physics fields": resident, "output diagnostics buffers": diagnostics,
            "state and work arrays, per local column": slope - cached, "state and work arrays, per card": intercept,
            "state and work arrays, per local column, beyond the census": beyond, **named,
            "cached work arrays": cached, "squeezed_run": tightest["run"], "squeezed_rank": fullest["rank"]}


def census_bytes(row: Mapping[str, Any]) -> dict[str, float]:
    """The row's allocation census (``census``: bytes a local column of the live CuPy arrays a measured rank held
    at its high-water, by whether they have a level dimension, less the two receipt terms), as fit names; empty
    for a row without one."""

    census = row.get("census")
    if not census:
        return {}
    return {"census arrays with a level dimension": float(census["level_arrays_bytes_per_local_column"]),
            "census arrays with no level dimension": float(census["flat_arrays_bytes_per_local_column"])}


def fit_points(points: Sequence[Sequence[float]], process_bytes: float) -> dict[str, float]:
    """A row with no receipts: the line through its two measured rank sizes (local columns, card peak MiB)."""

    (x0, y0), (x1, y1) = sorted((float(x), float(y)) for x, y in points)
    slope = (y1 - y0) / (x1 - x0)
    return {"per local column": slope * MIB, "per card": (y0 - slope * x0) * MIB - float(process_bytes)}


def fit_upper_points(points: Sequence[Sequence[float]], padding: int) -> dict[str, float]:
    """Fit between the two outer measurements and raise the intercept over every observed peak."""
    ordered = sorted(points)
    fitted = fit_points((ordered[0], ordered[-1]), 0)
    slope = fitted["per local column"]
    return {"per local column": slope,
            "per card": max(peak * MIB - slope * local for local, peak in ordered),
            "peak padding": float(padding)}


def refit(row: Mapping[str, Any]) -> dict[str, Any]:
    """``row`` with its terms' bytes recomputed from its measured runs or points (after a run is added to it)."""

    out = json.loads(json.dumps(row))
    if row.get("route") == "arwen":
        fitted = fit_arwen(row)
        out.update({key: round(value, 3) for key, value in fitted.items()})
        return out
    if "measured_runs" in row:
        fitted = fit_measured(row)
        values = {"process": float(row["process_bytes"]), **fitted}
    elif "peak_padding_bytes" in row:
        values = fit_upper_points(row["measured_points"], row["peak_padding_bytes"])
    else:
        fitted = fit_points(row["measured_points"], row["process_bytes"])
        values = {"process": float(row["process_bytes"]), **fitted}
    for term in out["terms"]:
        term["bytes"] = round(values[term["fit"]], 3)
    return out


# ---------------------------------------------------------------------------------------------------------------
# a plan has no partition: the largest rank of N cards from the mesh's cell count, and the fewest cards that hold it
# ---------------------------------------------------------------------------------------------------------------
import math  # noqa: E402  (this section is appended whole; the functions above are edited apart)

#: The largest rank of the forecast door's own partition (METIS k-way, seed 841, three halo rings), from the mesh's cell
#: count alone: a rank owns at most ``owned_over_share`` times an even share of the cells, and holds at most
#: ``halo_per_sqrt_owned`` halo columns per square root of the columns it owns (the halo is three rings along the rank's
#: boundary, which grows like its perimeter).  Both are the largest over every rank of the real partitions in
#: ``tests/data/mpas-real-partitions.v1.json`` (24 km on 1 to 8 cards, 15 km on 1 to 8, 13 km on 4, 6 and 8), rounded up,
#: so no rank of a measured partition holds more than the estimate (:func:`fit_partition_shape` recomputes them).
#:
#: THE BREAKAGE IT PREVENTS (2026-11-25): the plan door (``card_fit.predict`` with ``cards`` > 1 on the MPAS route)
#: priced a rank from its own whole-run rows and said the 24, 15 and 13 km globes need 3, 6 and 7 RTX PRO 6000 cards;
#: they ran on 2, 4 and 6, and the forecast door, priced by this ledger, admits them there.
PARTITION_SHAPE = {"owned_over_share": 1.000475, "halo_per_sqrt_owned": 12.6984}


def fit_partition_shape(meshes: Mapping[str, Any]) -> dict[str, float]:
    """:data:`PARTITION_SHAPE` from real partitions (``meshes`` as in ``tests/data/mpas-real-partitions.v1.json``):
    the largest owned share over an even one and the largest halo per square root of owned columns, over every rank
    of every split (one card has no halo), rounded up to the digits shipped."""

    over, halo = 1.0, 0.0
    for mesh in meshes.values():
        cells = int(mesh["cells"])
        for count, split in mesh["ranks"].items():
            if int(count) < 2:
                continue
            for rank in split["partitions"]:
                owned = int(rank["n_owned_cells"])
                over = max(over, owned * int(count) / cells)
                halo = max(halo, (int(rank["n_local_cells"]) - owned) / owned ** 0.5)
    return {"owned_over_share": math.ceil(over * 1e6) / 1e6, "halo_per_sqrt_owned": math.ceil(halo * 1e4) / 1e4}


def largest_rank(cells: int, cards: int) -> dict[str, Any]:
    """The owned and local columns of the largest rank when a mesh of ``cells`` columns is split over ``cards``
    cards, estimated from :data:`PARTITION_SHAPE` (for a plan, before the partition is built).  One card: the
    whole mesh, no halo."""

    cells, cards = int(cells), int(cards)
    if cells < 1 or cards < 1:
        raise ValueError(f"a split needs a mesh and a card, got {cells} cells on {cards} cards")
    if cards == 1:
        return {"owned_cells": cells, "local_cells": cells, "cards": 1, "estimated": False}
    owned = min(cells, math.ceil(cells / cards * PARTITION_SHAPE["owned_over_share"]))
    local = min(cells, owned + math.ceil(PARTITION_SHAPE["halo_per_sqrt_owned"] * owned ** 0.5))
    return {"owned_cells": owned, "local_cells": local, "cards": cards, "estimated": True,
            "basis": (f"the largest rank of the door's partition estimated from the cell count: at most "
                      f"x{PARTITION_SHAPE['owned_over_share']} an even share owned, "
                      f"{PARTITION_SHAPE['halo_per_sqrt_owned']} halo columns per square root of that "
                      "(the largest of the real partitions the ledger was checked on)")}


#: The card counts a plan tries: one host's same-host ranks.
PLAN_MAX_CARDS = 8


def margin_fraction(run_margin: float | None = None) -> float:
    """The share over a rank's price a door keeps free: the one-card door's ``ROUTE_RUN_MARGIN`` (10 %) unless the run
    names ``--memory-margin``. THE BREAKAGE THIS PREVENTS: 15 km on three 96 GB cards and 15 km at 127 levels on eight
    were admitted by default at the very top of their cards (96.5 to 97.0 GB held, cached blocks evicted 41 to 43
    times a rank; the L127 run's cards filled), while one card kept 10 % over its peak; a run that fills its cards to
    the top dies on its first extra product pass, history frame or physics step, so it is never a default."""
    from .. import device_admission as admission

    return admission.ROUTE_RUN_MARGIN if run_margin is None else float(run_margin)


def with_margin(required_bytes: int, run_margin: float | None = None) -> int:
    """What a door asks a card to have free for a rank priced ``required_bytes``: the price plus the margin."""
    return int(math.ceil(int(required_bytes) * (1.0 + margin_fraction(run_margin))))


def override_fraction(required_bytes: int, free_bytes: int) -> float | None:
    """The largest ``--memory-margin`` (to three places, rounded down) that admits a rank priced ``required_bytes`` on a
    card with ``free_bytes`` free, or None when even no margin does not."""
    if int(required_bytes) <= 0 or int(free_bytes) < int(required_bytes):
        return None
    return math.floor((int(free_bytes) / int(required_bytes) - 1.0) * 1000.0) / 1000.0


def cards_needed(cells: int, levels: int, suite: str | None, card_free_bytes: int | Sequence[int], *,
                 max_cards: int = PLAN_MAX_CARDS, card: Any = None,
                 run_margin: float | None = None, regional: bool = False) -> dict[str, Any]:
    """The fewest cards (one rank per card) on which the largest rank of a mesh of ``cells`` columns fits.

    ``card_free_bytes``: what every card has free, or the free bytes of each card a host has (the run takes the
    freest; every one of the N cards must hold the largest rank).  Two or more cards: each count's largest rank
    (:func:`largest_rank`) priced by :func:`rank_ledger` (``required_bytes``; ``comfortable_bytes`` beside it).  One
    card: the one-member curve the forecast door prices one card with
    (``device_admission.route_required_free_bytes`` on the MPAS route, its margin included), not the ledger.
    What fast mode holds is added where the run will take it, as its door does: with full work areas on a count of
    cards that holds them (one card: also with the radiation's narrow batches), else with small ones (``work_areas`` of
    the row; :mod:`woof.hex.fast_memory`).
    ``card``: the card profile for the one-card price (default the reference card).  ``cards`` is None when no
    count up to ``max_cards`` holds it.  Every count's price is in ``by_cards``."""

    from .. import device_admission as admission

    if isinstance(card_free_bytes, (int, float)):
        free = [int(card_free_bytes)] * int(max_cards)
    else:
        free = sorted((int(value) for value in card_free_bytes), reverse=True)[:int(max_cards)]
    if not free:
        raise ValueError("cards_needed needs at least one card's free memory")
    from .. import fast_memory

    def priced(count, shape, small, narrow=False):
        def state(required, margin=0.0, alone=None):
            return fast_memory.with_fast(required, suite, regional=regional, run_margin=margin, small=small,
                                         narrow=narrow, card=card, cells=alone, levels=int(levels))

        if count == 1:
            model = admission.model_for_card(card, "global", levels=int(levels))
            required = state(admission.route_required_free_bytes(int(cells), model, route="mpas", suite=suite), None,
                             int(cells))
            row = {"cards": 1, **shape, "required_bytes": required, "comfortable_bytes": required,
                   "priced_by": "one-card curve (device_admission.route_required_free_bytes, its margin included)"}
        else:
            ledger = rank_ledger(shape["local_cells"], int(levels), suite=suite, owned_cells=shape["owned_cells"],
                                 regional_card=card if regional and count == 2 else None)
            row = {"cards": count, **shape, "required_bytes": state(ledger["required_bytes"]),
                   "comfortable_bytes": state(ledger["comfortable_bytes"]), "priced_by": "rank ledger",
                   "ledger": ledger}
        row["free_bytes"] = free[count - 1]
        if count == 1:
            row["fits"] = row["required_bytes"] <= row["free_bytes"]
        else:
            # The same margin the one-card door keeps (margin_fraction): a split that fills its cards is not a default.
            row["admit_bytes"] = with_margin(row["required_bytes"], run_margin)
            row["fits"] = row["admit_bytes"] <= row["free_bytes"]
            row["fits_with_override"] = row["required_bytes"] <= row["free_bytes"]
            row["override_margin"] = override_fraction(row["required_bytes"], row["free_bytes"])
        return row

    shrinks = fast_memory.automatic() and fast_memory.planned(suite, "limited-area" if regional else "global")[1]
    rows, chosen = [], None
    for count in range(1, len(free) + 1):
        shape = largest_rank(cells, count)
        row = priced(count, shape, False)
        if shrinks and not row["fits"] and count == 1 and shrinks.narrow_runs and fast_memory.radiation_open():
            row = priced(count, shape, False, True)
        if shrinks and not row["fits"]:
            row = {**priced(count, shape, True), "work_areas": "small"}
        rows.append(row)
        if row["fits"] and chosen is None:
            chosen = count
    return {"method": "rank ledger", "cells": int(cells), "levels": int(levels), "suite": suite, "cards": chosen,
            "by_cards": rows,
            "margin": margin_fraction(run_margin),
            "basis": ("the fewest cards whose largest rank's required bytes, plus the door's margin, fit each card's "
                      "free memory: one card from the one-member curve, a split from the rank ledger "
                      "(woof.hex.mpasphys.rank_ledger, data/mpas-rank-ledger.v1.json) at the largest rank's "
                      "estimated owned and local columns")}


# ---------------------------------------------------------------------------------------------------------------
# ArWen-route process ranks (the column-physics suites run through the ArWen same-host driver, e.g. tempo_edmf)
# ---------------------------------------------------------------------------------------------------------------
#: Device copies of the scalar block a rank holds per species, level and local column (old and new time level,
#: tendency, the transport's source and stage blocks, the prognostic container, two resident pool buffers), 4 bytes
#: each: the allocation census of a 24 km rank (26 Nov 2026) counted 8 blocks shaped [species, levels, columns].
SPECIES_BLOCK_COPIES = 8


def limiter_scratch_bytes(levels: int, local_cells: int, local_edges: int, species_per_pass: int) -> int:
    """The monotonic limiter's scratch for one pass: one species' transport workspace
    (``cuda_transport_v841.transport_workspace_bytes``) for each species the pass carries."""

    from ..cuda_transport_v841 import transport_workspace_bytes
    return int(species_per_pass) * int(transport_workspace_bytes(int(levels), int(local_cells), int(local_edges)))


def arwen_rows() -> list[dict[str, Any]]:
    return [row for row in table()["rows"] if row.get("route") == "arwen"]


def _arwen_parts(row: Mapping[str, Any], local: int, edges: int, levels: int, species: int, width: int):
    per_level = float(row["bytes_per_local_column_level"])
    return [
        ("rank process (CUDA context and kernel images)", float(row["process_bytes"])),
        ("the part that does not grow with the mesh (fitted)", float(row["per_card_bytes"])),
        ("state and work arrays, per local column and level (fitted)", per_level * local * levels),
        (f"scalar blocks: {SPECIES_BLOCK_COPIES} copies of {species} species x {levels} levels x {local:,} columns",
         4.0 * SPECIES_BLOCK_COPIES * species * levels * local),
        (f"monotonic limiter scratch: {width} species a pass", float(limiter_scratch_bytes(levels, local, edges, width))),
    ]


def fit_arwen(row: Mapping[str, Any]) -> dict[str, float]:
    """The WOOF-ArWen row's two fitted terms (per local column and level, per card) through its two measured ranks: each
    rank's held bytes less its process, scalar-block and limiter terms, as a line in local columns x levels."""

    points = []
    for run in row["measured_runs"]:
        named = (float(row["process_bytes"])
                 + 4.0 * SPECIES_BLOCK_COPIES * run["species"] * run["levels"] * run["local_cells"]
                 + limiter_scratch_bytes(run["levels"], run["local_cells"], run["local_edges"],
                                         run["species_per_pass"]))
        points.append((float(run["local_cells"]) * run["levels"], run["held_mib"] * MIB - named))
    (x0, y0), (x1, y1) = sorted(points)[:1] + sorted(points)[-1:]
    slope = (y1 - y0) / (x1 - x0)
    intercept = y0 - slope * x0
    if slope <= 0.0 or intercept < 0.0:
        raise ValueError("the WOOF-ArWen row's measured ranks do not make a positive line")
    return {"bytes_per_local_column_level": slope, "per_card_bytes": intercept}


def arwen_rank_ledger(local_cells: int, local_edges: int, levels: int, *, suite: str | None, species: int | None,
                      species_per_pass: int) -> dict[str, Any] | None:
    """What one ArWen-route process rank holds on its own card, or None when no row covers ``suite``.

    The price follows the init's level count (every per-column term in proportion), the suite's species count (the
    scalar blocks) and the limiter's species a pass (its scratch), each a named term."""

    rows = [row for row in arwen_rows() if suite is not None and suite in row["suites"]]
    if not rows:
        return None
    row = rows[0]
    count = int(species) if species else int(row["species"])
    parts = _arwen_parts(row, int(local_cells), int(local_edges), int(levels), count, max(1, int(species_per_pass)))
    total = int(round(sum(size for _, size in parts)))
    return {"method": "rank ledger (WOOF-ArWen route)", "row": row["id"], "suite": suite, "local_cells": int(local_cells),
            "local_edges": int(local_edges), "levels": int(levels), "species": count,
            "species_per_pass": max(1, int(species_per_pass)),
            "entries": [{"name": name, "bytes": int(round(size))} for name, size in parts],
            "required_bytes": total, "comfortable_bytes": total}
