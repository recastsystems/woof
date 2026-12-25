"""``woof hex global --members``: a global ensemble, resident on the card.

    woof hex global --row global-120km --source gefs --members 1-30 --cycle latest --work-dir RUN

WHAT WAS MISSING (B5, the 2026-10-16 global operations gap list): the global
door ran one state.  An ensemble of global members meant one door command per
member, each paying its own process, imports, mesh bind, kernel load and
device-stack construction (measured on the 120 km row, warm kernel cache:
22.5 s of the 32 s forecast door), and one init after another.

WHAT THIS DOES, composing doors that exist:

  init      every member's ``init-source --member N`` runs as its own process,
            ``--init-jobs`` at a time (downloads and the Rust init overlap);
  forecast  members run in GROUPS RESIDENT ON ONE CARD through the forecast
            door's own roster (``forecast --members``, :mod:`woof.hex.multi_member`):
            one process binds the mesh and loads the kernels once, every member
            of the group keeps private state, a private stream and private
            history, and the card interleaves their kernels.  Groups run back to
            back on each card, one queue per card over ``--devices`` (default:
            the visible card).  The group size is ``--members-per-card``, or
            the smaller of the co-tenancy table's limit for this mesh and card
            (``device_admission.CO_TENANCY_ROWS``) and how many members the
            card's free memory holds, priced as the roster admission prices
            them (full solo floor plus stochastic arrays per member); a group
            the card still refuses before construction is split in two and retried.
            Groups on one card are pipelined (:mod:`woof.hex.card_handoff`): the
            next group's process does its imports, init reads and host
            preparation while the current one integrates, and builds on the card
            the moment the current one releases it, before that one's host-only tail.
            The groups run beside the inits: each member's forecast starts once its own init is written
            (:class:`ForecastsBeside`, :func:`run_forecasts` on a member queue), not after the last init
            (``--no-prepare-ahead`` waits for the last one).
  the rest  products, export and score run per member on its own history.  Each member's maps are
            drawn hour by hour while its group integrates (a first look per member, first_look.py),
            and its full products pass then draws only what the live draws left.

Each member's history lands in ``RUN/ensemble/gNN/memNNN/`` and the plan
(``global-plan.json``) lists it; ``ensemble.json`` maps every member to its
init, group, card, forecast folder and outcome.

A member resident with others writes the same bytes it writes alone: the
roster gives each member private module state (the forecast door's own
resident-member proof); the one-member command, ``--member N``, is the
reference this is checked against.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence

from .card_handoff import GATE_ENV, TICKET_ENV
from .device_admission import GLOBE_MESH_KINDS, MESH_KIND_ENV
from .errors import MpasPortError
from .netcdf_lock import NETCDF

SCHEMA = "gpuwm-hex.global-ensemble/v1"
REFUSED_GROUP = "co-tenancy refuses"
#: Members' live draws (products processes) that run at once on the host; auto is one per 8 cores.
LIVE_DRAWS = os.environ.get("WOOF_HEX_ENSEMBLE_LIVE_DRAWS", "auto")


class EnsembleDoorError(MpasPortError):
    """The ensemble path refuses, and says why."""


# -- graceful recovery (WOOF 2026-10-26, the recorded run: one member's products refused at f15 and the door threw
# away the nine good members). Each per-member stage is retried once; a member that still fails is recorded in
# ensemble.json "missing" with its own reason and the ensemble goes on with the others. The door refuses only when
# no member is left. WOOF_FAULT_PLAN (test-only; the WOOF worker passes it for injected runs) fails named units.
FAULT_ENV = "WOOF_FAULT_PLAN"
MEMBER_RETRIES = 1
_FAULT_PLAN = None
_FAULT_TEXT = {
    "exit": "FAULT INJECTION: exited 1",
    "transient": "FAULT INJECTION: Connection reset by peer",
    "nonfinite": "FAULT INJECTION: history q2 is not finite at f{hour:03d}",
    "hang": "FAULT INJECTION: no progress (stall)",
    "http500": "FAULT INJECTION: HTTP 500",
    "gpu": "FAULT INJECTION: CUDA_ERROR_ILLEGAL_ADDRESS: an illegal memory access was encountered (Xid 13)",
}


def member_number(run_id) -> int | None:
    digits = "".join(ch for ch in str(run_id)[-4:] if ch.isdigit())
    return int(digits) if digits else None


def fault_point(unit: str, run_id, hour=None) -> str | None:
    """The injected failure for this unit, or None. Each plan item fails its unit ``times`` times."""
    global _FAULT_PLAN
    if _FAULT_PLAN is None:
        try:
            plan = json.loads(os.environ.get(FAULT_ENV) or "[]")
        except ValueError:
            plan = []
        _FAULT_PLAN = [item for item in (plan if isinstance(plan, list) else []) if isinstance(item, dict)]
    number = member_number(run_id)
    for item in _FAULT_PLAN:
        want = item.get("member")
        if item.get("unit") != unit or int(item.get("times") or 0) <= 0:
            continue
        if want not in (None, "*") and str(want) != str(number):
            continue
        item["times"] = int(item["times"]) - 1
        at = item.get("hour") if isinstance(item.get("hour"), int) else (hour or 0)
        return _FAULT_TEXT.get(str(item.get("kind") or "exit"), _FAULT_TEXT["exit"]).format(hour=at)
    return None


#: Notes a door prints on its way that are never why it stopped, though their words can look like it.
_NOT_A_REASON = ("woof hex: prep cache",)


def failure_reason(text: str) -> str:
    """A stage's own reason: the door's last word when it ended on one (``woof hex: ...``), else its last line that
    refuses, errs or fails, else its last line.

    THE BREAKAGE THIS PREVENTS (hex 0.7.8 release check, 16 Dec 2026): five members refused their start, and the door gave
    as the reason "prep cache skipped rust-topology-errors: ... bytes free", a harmless note that holds the word "error";
    the line that said why came after it and was never shown."""
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith(_NOT_A_REASON)]
    if lines and lines[-1].startswith("woof hex: "):
        return lines[-1][:400]
    for line in reversed(lines):
        low = line.lower()
        if any(word in low for word in ("refused", "error", "not finite", "failed", "fault injection", "exited")):
            return line[:400]
    return lines[-1][:400] if lines else ""


def _log_reason(path) -> str:
    try:
        return failure_reason(Path(path).read_text(encoding="utf-8", errors="replace")[-20000:])
    except (OSError, TypeError):
        return ""


def _forecast_reason(member) -> str:
    """Why a member's forecast ended: the sentence of one that went unstable (forecast_stop), else its log's reason."""
    from .forecast_stop import words
    return words(member.get("forecast")) or _log_reason(member.get("forecast_log")) or member.get("forecast_error") or ""


def _captured_door(argv, env, log: Path) -> int:
    """_run_door with the stage's output (its subprocesses' too) captured at the file-descriptor level into ``log``,
    then echoed to the door's own output, so a failed member stage has its own reason."""
    from .global_door import _run_door

    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b"")
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    py = sys.stdout, sys.stderr
    try:
        # Both the descriptors (subprocesses, native code) and Python's own streams append to the one log.
        with open(log, "ab") as stream, open(log, "a", encoding="utf-8", buffering=1) as text:
            os.dup2(stream.fileno(), 1)
            os.dup2(stream.fileno(), 2)
            sys.stdout = sys.stderr = text
            try:
                return _run_door(argv, env)
            except Exception as error:  # a stage that raises is a failed stage with that reason
                print(f"{argv[0]} failed: {type(error).__name__}: {error}", flush=True)
                return 1
            finally:
                text.flush()
                sys.stdout, sys.stderr = py
    finally:
        sys.stdout, sys.stderr = py
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])
        try:
            sys.stdout.write(log.read_text(encoding="utf-8", errors="replace")[-200000:])
            sys.stdout.flush()
        except OSError:
            pass


def history_hours(folder) -> int:
    """History frames a member's forecast folder holds (its hours made, the start included)."""
    try:
        return sum(1 for _ in Path(folder).rglob("*history*.nc"))
    except (OSError, TypeError):
        return 0


def forecast_devices(requested: str | None, environment=None, error=EnsembleDoorError) -> list[str]:
    """Resolve logical device selections inside the inherited CUDA allocation.

    Child processes receive physical identifiers, since setting their CUDA
    visibility to a logical index would discard the parent's pool allocation.
    """
    environment = os.environ if environment is None else environment
    mask = environment.get("CUDA_VISIBLE_DEVICES")
    visible = None if mask is None else [item.strip() for item in mask.split(",")]
    if visible is not None and (not all(visible) or "-1" in visible or len(set(visible)) != len(visible)):
        raise error("CUDA_VISIBLE_DEVICES exposes no valid unique GPU allocation")
    selected = [item.strip() for item in requested.split(",")] if requested else visible or ["0"]
    cards = []
    for item in selected:
        if visible is None or not requested:
            card = item
        elif item.isdecimal() and int(item) < len(visible):
            card = visible[int(item)]
        elif item.startswith(("GPU-", "MIG-")) and item in visible:
            card = item
        else:
            raise error(f"--devices {item!r} is outside CUDA_VISIBLE_DEVICES={mask!r}; "
                        "launching it would escape the assigned GPU allocation")
        if not card or card == "-1" or card in cards:
            raise error("--devices must select valid unique GPUs within the assigned allocation")
        cards.append(card)
    return cards


def validate_member_bindings(members, error=EnsembleDoorError):
    """Shared inputs require distinct model realizations, not duplicate controls."""
    bindings = {}
    for member in members:
        p = member["provenance"]
        # Members on one start with different physics are different forecasts.
        # So are members on one start whose edges are other members of a global ensemble (--boundary-member 1-4).
        key = (p["source"], p["source_cycle"], p["source_member"], p["lead_hours"], _physics_of(member), member.get("edges"))
        bindings.setdefault(key, []).append(member)
    for group in bindings.values():
        if sum(not (m["stochastic"]["sppt"] or m["stochastic"]["skeb"]) for m in group) > 1:
            raise error("repeated source input needs independent SPPT/SKEB members; multiple unperturbed "
                        "members would repeat one forecast and understate spread")


def parse_members(spec: str) -> list[int]:
    """``1-30``, ``0,1,2`` or a mix; every member once, in order."""

    found: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = (int(x) for x in part.split("-", 1))
            if high < low:
                raise EnsembleDoorError(f"--members range {part!r} runs backwards")
            found.extend(range(low, high + 1))
        else:
            found.append(int(part))
    if not found or len(set(found)) != len(found):
        raise EnsembleDoorError(f"--members {spec!r} must name each member once")
    return found


def member_plan(value: Mapping[str, Any], members: Sequence[int], lags=None) -> list[dict[str, Any]]:
    """Source cycles and leads are distinct inputs at one common valid time."""
    from .init_sources import Cycle, load_table, resolve_source
    from .lagged_members import expand_lags, forecast_window

    work = Path(value["paths"]["work"])
    base = list(value["commands"]["init"])
    source = resolve_source(load_table(), value["source"], value.get("accepted_licences", ()))
    selected = members if source.get("members") else [None]
    expanded = expand_lags(source, Cycle.parse(value["cycle"]), selected, lags or [0])
    if not source.get("members"):
        # Generated identities name independent stochastic model realizations,
        # never provider members which the deterministic row does not publish.
        expanded = [{**p, "generated_member": number} for p in expanded for number in members]
    rows = []
    for index, provenance in enumerate(expanded, 1):
        number = provenance["source_member"]
        identity = provenance.get("generated_member", number)
        run_id = f"mem{identity:03d}" if lags is None else f"mem{index:03d}"
        init_dir = work / "members" / run_id / "init"
        if not source.get("members") and len(members) > 1:
            stamp = Cycle.parse(provenance["source_cycle"]).when.strftime("%Y%m%d%H")
            init_dir = work / "inits" / f"{stamp}-f{provenance['lead_hours']:03d}"
        if value.get("vertical", {}).get("explicit_binding"):
            init_dir /= value["vertical"]["sha256"][:12]
        argv = list(base)
        argv[argv.index("--out-dir") + 1] = str(init_dir)
        argv[argv.index("--cycle") + 1] = provenance["source_cycle"]
        if number is not None:
            argv += ["--member", str(number)]
        if provenance["lead_hours"]:
            argv += ["--lead-hours", str(provenance["lead_hours"])]
        rows.append({"member": number, "run_id": run_id, "init_dir": str(init_dir),
                     "init": str(init_dir / "init.nc"), "init_argv": argv, "provenance": provenance,
                     **forecast_window(provenance, value.get("hours", 24))})
    return rows


#: Run in a child process, so the planning process never holds a CUDA context on a card its groups need.
#: It reads what the forecast door's roster admission reads: memGetInfo with a context open, and the
#: card shape (SM count, resident threads) the footprint row is priced from.
_CARD_PROBE = r"""
import json, cupy
from woof.hip_runtime import device_attribute
r = cupy.cuda.runtime
cards = []
for d in range(r.getDeviceCount()):
    with cupy.cuda.Device(d):
        free, total = r.memGetInfo()
    p = r.getDeviceProperties(d)
    name = p.get("name", b"")
    name = name.decode("utf-8", "replace") if isinstance(name, (bytes, bytearray)) else str(name)
    cards.append({"name": name, "free": int(free), "total": int(total), "sms": int(p["multiProcessorCount"]),
                  "threads": device_attribute(cupy, "MaxThreadsPerMultiProcessor", d)})
print(json.dumps(cards))
"""


def _probe_cards(devices: str | None) -> list[dict[str, Any]]:
    env = dict(os.environ)
    if devices:
        env["CUDA_VISIBLE_DEVICES"] = devices
    try:
        out = subprocess.run([sys.executable, "-c", _CARD_PROBE], capture_output=True, text=True,
                             timeout=120, env=env)
        cards = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else []
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, TypeError, AttributeError):
        return []  # no readable card here: the forecast door admits at bind
    return cards if isinstance(cards, list) else []


def _forecast_flag(argv: Sequence[str], flag: str) -> str | None:
    for at, token in enumerate(argv):
        if token == flag and at + 1 < len(argv):
            return argv[at + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def member_priced_suite(argv: Sequence[str], route: str) -> str | None:
    """The suite a member's price reads its measured whole runs under: the MPAS suite on the MPAS route; on the WOOF-ArWen
    route the ``--physics-suite`` the forecast takes, under the key the forecast door's own admission uses
    (``device_admission.admission_suite``).

    THE BREAKAGE IT PREVENTS (woof hex 0.7.7, found with the rrfs_v2_dev zoom price, 13 Dec 2026): ArWen-route members
    were priced with no suite, so from the footprint row alone, where the forecast door prices one member alone from
    the suite's own runs (device_admission.ARWEN_ROUTE_RUN_PEAKS). On the 60 km globe (163,842 cells) a 96 GB card was
    planned 4 gfs_v17 members at 15,815 MiB each, though one member alone held 37,713 MiB of such a card; tempo_edmf
    and rrfs_v2_dev the same. A zoom globe's members run one a card by the co-tenancy table, so its packing did not
    move; its price for each member did."""
    from .device_admission import admission_suite
    from .multi_member import argv_physics_suite

    if route == "mpas":
        return argv_physics_suite(argv)
    named = _forecast_flag(argv, "--physics-suite")
    if named is None:
        from .physics_default import arwen_suite
        named = arwen_suite()
    return admission_suite(named)


def admission_configuration(mesh_kind: str, route: str) -> str:
    """The footprint configuration a member's roster admission prices it on: a globe is ``global``; a regional cull
    (``point-cull``) on the WOOF-ArWen route is ``limited-area`` (the forecast door's own choice for a run with an
    ``--lbc-dir``); the MPAS route's roster admission (``multi_member.admit_suite_group``) reads the ``global`` row
    for any mesh and is priced from its measured whole runs.  A VR globe (``vr-globe``) has no boundaries and is priced
    as a globe on either route."""
    return "limited-area" if mesh_kind not in GLOBE_MESH_KINDS and route != "mpas" else "global"


def memory_group_limit(value: Mapping[str, Any], args: argparse.Namespace,
                       mesh_kind: str = "global") -> int | None:
    """Members per group the smallest visible card holds, priced exactly as the roster admission prices them.

    Same sum as the roster admissions (``multi_member._run_members``, ``multi_member.admit_suite_group``): each
    member's solo floor on the route it runs (``device_admission.route_required_free_bytes`` on this card's
    footprint row and the run's headroom; the MPAS route never below its measured whole runs) plus its
    stochastic arrays (``forecast_door.stochastic_array_bytes`` of the member's own options), against the
    card's free bytes, through ``device_admission.co_tenancy_limits``.  None when no card can be read here
    (the forecast door still admits, and a refused group still splits).
    """

    from . import forecast_door as door
    from .device_admission import (card_profile_from_attributes, co_tenancy_limits, model_for_card,
                                   mpas_member_increment_bytes, route_required_free_bytes)
    from .multi_member import argv_physics_route, argv_physics_suite, argv_physics_table_key

    cards = _probe_cards(getattr(args, "devices", None))
    if not cards:
        return None
    argv = list(value["commands"]["forecast"])
    # Each member is priced on the route it runs: the MPAS route (the hex default) holds far more than the
    # ArWen-route rows (U-H4: 30 km MPAS members planned 2 per RTX PRO 6000 at the ArWen price and ran out of memory).
    route = argv_physics_route(argv)
    suite = argv_physics_suite(argv) if route == "mpas" else None
    priced = member_priced_suite(argv, route)
    headroom = _forecast_flag(argv, "--headroom-mib")
    margin = None if headroom is None else int(round(float(headroom) * door.MIB))
    cells = int(value["mesh"]["cells"])
    levels = int(value.get("vertical", {}).get("n_vert_levels", 55))
    # Each member's stochastic arrays as its route resolves them (the RRFS rows' preset adds a pattern process).
    table_key = argv_physics_table_key(argv) if route == "mpas" else None
    additional = [door.stochastic_array_bytes(cells, member.get("stochastic"), levels=levels, table_key=table_key)
                  for member in value.get("members") or []]
    limits = []
    for card in cards:
        profile = card_profile_from_attributes(card["name"], {"MultiProcessorCount": card["sms"],
                                                              "MaxThreadsPerMultiProcessor": card["threads"]})
        model = model_for_card(profile, admission_configuration(mesh_kind, route),
                               rollback_armed="--stop-on-refusal" in argv)
        solo = route_required_free_bytes(cells, model, margin, route=route, suite=priced)
        increment = mpas_member_increment_bytes(cells, levels, suite=suite, mesh_kind=mesh_kind, route=route)
        table, memory = co_tenancy_limits(
            mesh_kind=mesh_kind, cells=cells, levels=levels, card_bytes=int(card["total"]),
            free_bytes=int(card["free"]), solo_required_bytes=solo,
            member_additional_bytes=additional,
            member_increment_bytes=None if increment is None else min(increment, solo), suite=suite)
        limits.append(min(table, memory))
    return max(1, min(limits))


def group_limit(value: Mapping[str, Any], args: argparse.Namespace, mesh_kind: str = "global") -> int:
    """``--members-per-card``, else the smaller of the co-tenancy table's limit and what the card's memory holds.

    THE BREAKAGE THIS PREVENTS (RTX 5090, 60 km GEFS members 1-2, 2026-10-20): the table alone gave 3
    per 32 GB card, the roster admission charged 19.65 GB per member (solo floor + stochastic arrays) and
    refused every first group, which was split and rerun.
    """

    if getattr(args, "members_per_card", None) not in (None, "auto"):
        limit = int(args.members_per_card)
        if limit < 1:   # 0.7.3: no upper bound; the co-tenancy memory price decides (it was 1 to 4, unsourced)
            raise EnsembleDoorError("--members-per-card is at least 1")
        return limit
    from .device_admission import co_tenancy_table
    from .global_door import _visible_cards

    memory = _visible_cards()
    if not memory:
        return 1
    # A row measured on one MPAS suite packs that suite's members only (device_admission.CoTenancyRow.suite).
    from .multi_member import argv_physics_route, argv_physics_suite

    argv = ((value.get("commands") or {}).get("forecast")) or []
    suite = argv_physics_suite(argv) if argv and argv_physics_route(argv) == "mpas" else None
    table = co_tenancy_table(mesh_kind=mesh_kind, cells=int(value["mesh"]["cells"]),
                             levels=int(value.get("vertical", {}).get("n_vert_levels", 55)),
                             card_bytes=min(memory), suite=suite)
    if table == 1:
        return 1
    priced = memory_group_limit(value, args, mesh_kind)
    return table if priced is None else max(1, min(table, priced))


#: Extra columns one rank of a member split over several cards holds beyond its share of the mesh (its halo
#: rings and the seam packets), as a fraction of that share, on the ArWen route.  Priced high on purpose until
#: measured rows replace it: a rank that does not fit fails at its first step, a rank priced a little high only
#: costs a card.  The MPAS route reads the rank ledger's partition estimate instead (:func:`cards_per_member`).
RANK_HALO_SHARE = 0.10


def cards_per_member(value: Mapping[str, Any], args: argparse.Namespace,
                     cards: list[dict[str, Any]] | None = None, mesh_kind: str = "global") -> int:
    """Cards one member runs on: ``--cards-per-member``, else the fewest cards whose per-rank price fits the
    smallest visible card.

    THE BREAKAGE THIS PREVENTS (8x RTX 5090 fit, 2026-10-27): a 30 km MPAS-route member peaks at 75,069 MiB
    on one card (``device_admission.MPAS_ROUTE_RUN_PEAKS``), more than twice a 32 GB card, and the ensemble
    door only ever put a member on ONE card (``forecast_argv`` strips ``--samehost-devices``), so a 30 km
    global ensemble could
    not run on any 32 GB card at all.  The forecast door already runs one member over several cards in one
    process (the same-host rank threads, ``mpasphys.samehost_v842`` on the MPAS route); this picks how many.

    The price of one rank is the member's own route price (``device_admission.route_required_free_bytes``, the
    MPAS route never below its measured whole runs) at the rank's share of the columns plus
    :data:`RANK_HALO_SHARE` (on the MPAS route the rank ledger at the largest rank's estimated owned and local
    columns, as the plan door prices it), against the card's TOTAL memory: the card count is a property of the shape and
    the card model, not of what another lease holds on the box at the moment (the forecast door's own
    admission still checks the free memory when it binds).  1 whenever a member fits one card.
    """

    requested = getattr(args, "cards_per_member", None)
    resident = getattr(args, "members_per_card", None)
    if requested in (None, "", "auto") and resident not in (None, "", "auto") and int(resident) > 1:
        return 1  # several members resident on ONE card were asked for: a member fits one card
    if cards is None:
        cards = _probe_cards(getattr(args, "devices", None))
    visible = max(1, len(cards)) if cards else len(forecast_devices(getattr(args, "devices", None)))
    if requested not in (None, "", "auto"):
        count = int(requested)
        if not 1 <= count <= visible:
            raise EnsembleDoorError(f"--cards-per-member is 1 to the {visible} cards this door can use, got {count}")
        return count
    if not cards:
        return 1
    from . import forecast_door as door
    from .device_admission import (card_profile_from_attributes, model_for_card, mpas_rank_card_bytes,
                                   route_required_free_bytes)
    from .multi_member import argv_physics_route, argv_physics_suite

    argv = list(value["commands"]["forecast"])
    route = argv_physics_route(argv)
    suite = argv_physics_suite(argv) if route == "mpas" else None
    priced = member_priced_suite(argv, route)
    levels = int(value.get("vertical", {}).get("n_vert_levels", 55))
    headroom = _forecast_flag(argv, "--headroom-mib")
    margin = None if headroom is None else int(round(float(headroom) * door.MIB))
    cells = int(value["mesh"]["cells"])
    smallest = min(cards, key=lambda card: int(card["total"]))
    profile = card_profile_from_attributes(smallest["name"], {"MultiProcessorCount": smallest["sms"],
                                                               "MaxThreadsPerMultiProcessor": smallest["threads"]})
    model = model_for_card(profile, admission_configuration(mesh_kind, route),
                           rollback_armed="--stop-on-refusal" in argv)
    total = int(smallest["total"])
    if route_required_free_bytes(cells, model, margin, route=route, suite=priced) <= total:
        return 1
    from .mpasphys.rank_ledger import largest_rank, with_margin

    for count in range(2, len(cards) + 1):
        if route == "mpas":
            # A rank alone on its card: the rank ledger the forecast door admits it with, at the largest rank's
            # owned and local columns (woof.hex.mpasphys.rank_ledger.largest_rank, fitted on the door's real
            # partitions, whose halos are 0.6 to 3.2 % of a rank, not RANK_HALO_SHARE).
            shape = largest_rank(cells, count)
            rank = mpas_rank_card_bytes(shape["local_cells"], levels, model, margin, suite=suite,
                                        owned_cells=shape["owned_cells"])
            # The several-card doors' margin over a rank's price (rank_ledger.margin_fraction), or the member's own
            # --memory-margin: a member that would fill its cards to the top is not a default.
            explicit = _forecast_flag(argv, "--memory-margin")
            rank = with_margin(rank, None if explicit is None else float(explicit))
        else:
            share = -(-int(cells * (1.0 + RANK_HALO_SHARE)) // count)
            rank = route_required_free_bytes(share, model, margin, route=route)
        if rank <= total:
            return count
    # Not even every visible card holds it: one card each, and the forecast door's own admission refuses by name.
    return 1


def card_slots(cards: Sequence[str], per_member: int) -> list[str]:
    """The card sets members run on: consecutive runs of ``per_member`` cards (``"0,1,2"``), one queue each.
    Cards left over after the last whole set run nothing (named in the forecast stage's record)."""

    if per_member <= 1:
        return list(cards)
    return [",".join(cards[at:at + per_member]) for at in range(0, len(cards) - per_member + 1, per_member)]


def _set_flag(argv: list[str], flag: str, value: str) -> None:
    if flag in argv:
        argv[argv.index(flag) + 1] = value
    else:
        argv += [flag, value]


def member_forecast_argv(value: Mapping[str, Any], member: Mapping[str, Any], out: Path, scratch: Path,
                         ranks: int) -> list[str]:
    """One member alone, over ``ranks`` cards (the forecast door's same-host ranks), with exactly the arguments its
    roster record would give it (``multi_member.roster_members``): init, start, length, history start, source
    label and the member's own stochastic identity, so the member is the same member it is on one card."""

    argv = list(value["commands"]["forecast"])
    if "--samehost-devices" in argv:
        at = argv.index("--samehost-devices")
        del argv[at:at + 2]
    _set_flag(argv, "--init", str(member["init"]))
    if member.get("lbc_dir"):   # a regional member's own boundaries
        _set_flag(argv, "--lbc-dir", str(member["lbc_dir"]))
    _set_flag(argv, "--out", str(out / member["run_id"]))
    if "--icechunk-store" in argv:
        at = argv.index("--icechunk-store") + 1
        argv[at] = argv[at].rstrip("/") + "/" + member["run_id"]
    _set_flag(argv, "--scratch", str(scratch / member["run_id"]))
    _set_flag(argv, "--start-time", str(member["start_time"]))
    _set_flag(argv, "--hours", f"{float(member['hours']):g}")
    _set_flag(argv, "--history-from-minutes", f"{float(member.get('history_from_minutes') or 0):g}")
    _set_flag(argv, "--init-source", member.get("init_source") or json.dumps(member["provenance"], sort_keys=True))
    _set_flag(argv, "--stochastic", json.dumps(member["stochastic"], sort_keys=True))
    return [*argv, "--samehost-devices", ",".join(str(index) for index in range(ranks))]


#: Host bytes one member's forecast process holds, per mesh cell, by route, with headroom.  Measured (hex fit/hex-5090
#: = rel/hex-0.4.9 + this branch, RTX 5090, MPAS physics convection_permitting, 2026-10-27): whole-run VmHWM 4.22 GB
#: at 40,962 cells (120 km, one rank) and 8.46 GB at 99,898 cells (multi-zoom, fixed step) = 72 KB/cell + 1.3 GB.
#: Used only to hold back the PIPELINED next process on a card set while the host lacks the memory
#: (see ``worker`` in run_forecasts).
HOST_BYTES_PER_CELL = {"mpas": 80 * 1024, "arwen": 60 * 1024}
#: The interpreter, CUDA context and kernel images of one forecast process.
HOST_BYTES_FLOOR = 2 << 30
#: Each same-host rank past the first: 6.68 GB for 2 ranks against 4.22 GB for 1 at 120 km (measured as above).
HOST_BYTES_PER_EXTRA_RANK = 5 << 29


def member_host_bytes(value: Mapping[str, Any], ranks: int = 1) -> int:
    from .multi_member import argv_physics_route
    route = argv_physics_route(list(value["commands"]["forecast"]))
    cells = int(value["mesh"]["cells"])
    return (HOST_BYTES_FLOOR + cells * HOST_BYTES_PER_CELL.get(route, HOST_BYTES_PER_CELL["mpas"])
            + max(0, int(ranks) - 1) * HOST_BYTES_PER_EXTRA_RANK)


def _init_done(member: Mapping[str, Any], value: Mapping[str, Any]) -> bool:
    try:
        receipt = json.loads((Path(member["init_dir"]) / "init-source-receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    expected = member.get("provenance", {})
    return (Path(member["init"]).is_file() and (receipt.get("init") or {}).get("path") == member["init"]
            and receipt.get("member") == member["member"] and str(receipt.get("source")) == str(value["source"])
            and receipt.get("cycle") == expected.get("source_cycle")
            and receipt.get("lead_hours", 0) == expected.get("lead_hours", 0)
            and receipt.get("valid_time", receipt.get("cycle")) == expected.get("valid_time"))


def percentile_argv(args) -> list[str]:
    """The products door's percentile switch, forwarded when the ensemble door was given it."""
    return ["--ensemble-percentiles"] if getattr(args, "ensemble_percentiles", False) else []


def brand_argv(args) -> list[str]:
    """What the ensemble's soundings take from the ensemble door: its ``--brand``, its ``--points`` and the place it
    was asked for (``--point``)."""
    from .point_products import requested_argv
    return ([f"--brand={args.brand}"] if getattr(args, "brand", None) else []) + (
        [f"--points={args.points}"] if getattr(args, "points", None) else []) + requested_argv(
        getattr(args, "point", None))


#: The ensemble words ``global`` reads only with --members or --lagged, with their defaults: those that change what the
#: user gets (refused on a single run) and those that only place the work (said, and the run goes on). --stochastic,
#: --sppt and --skeb also shape a single run there.
_GLOBAL_RESULT_WORDS = (("--stochastic-seed", "stochastic_seed", None),
                        ("--ensemble-percentiles", "ensemble_percentiles", False))
_GLOBAL_PLACING_WORDS = (("--members-per-card", "members_per_card", "auto"),
                         ("--cards-per-member", "cards_per_member", "auto"), ("--init-jobs", "init_jobs", "auto"),
                         ("--prepare-ahead", "prepare_ahead", None))


def _unread(args, words) -> list[str]:
    """The ``words`` given to a run without --members or --lagged, which reads none of them."""
    if getattr(args, "members", None) or getattr(args, "lagged", None) is not None:
        return []
    return [flag for flag, dest, default in words if getattr(args, dest, default) not in (default, None)]


def ensemble_words_note(args) -> str | None:
    """One line for the words that change no result of a single run, or None; the run goes on."""
    given = _unread(args, _GLOBAL_PLACING_WORDS)
    if not given:
        return None
    return (f"{', '.join(given)} {'acts' if len(given) == 1 else 'act'} only with --members; this single run goes on "
            "without" + ("; --devices names the cards a single run uses" if "--cards-per-member" in given else ""))


def ensemble_words_refusal(args) -> str | None:
    """Why ``global`` refuses an ensemble word that this run would never read, or None.

    THE BREAKAGE THIS PREVENTS (hex 0.7.8 release check, 16 Dec 2026): ``global`` took --ensemble-percentiles, its help
    promised the maps, and the run ended rc 0 without them or a word; the other words of the group were accepted and
    never read on a run of one member."""
    given = _unread(args, _GLOBAL_RESULT_WORDS)
    if given:
        return f"{', '.join(given)} {'shapes' if len(given) == 1 else 'shape'} an ensemble; give --members SPEC too" + (
            '; a single stochastic run takes its seed inside --stochastic, as {"seed": 7}' if "--stochastic-seed" in given else "")
    if getattr(args, "ensemble_percentiles", False):
        stage, skipped = getattr(args, "stage", "all"), set(getattr(args, "skip", None) or [])
        if stage not in ("plan", "all", "products") or "products" in skipped:
            return ("--ensemble-percentiles draws the ensemble's maps after the products stage, and this run leaves that "
                    "stage out (--stage or --skip); leave one of them out")
    return None


#: The stage word that leaves a global ensemble's own maps out (``global --members ... --skip ensemble-products``).
ENSEMBLE_MAPS_STAGE = "ensemble-products"


def draws_ensemble_maps(args, stages: Sequence[str], members: Sequence[Mapping[str, Any]] | None) -> bool:
    """Whether a global run ends with the ensemble's own maps: more than one member, its products stage in the run, and
    no ``--skip ensemble-products``.

    THE BREAKAGE THIS PREVENTS (20 Dec 2026): ``global --members 1-30`` ended with every member's maps and no mean,
    spread or chance map, and named no second command; the regional and zoom-globe ensembles drew theirs."""
    if ENSEMBLE_MAPS_STAGE in set(getattr(args, "skip", None) or ()) or "products" not in stages:
        return False
    return len(members or ()) > 1 or bool(percentile_argv(args))


def ensemble_maps(value: Mapping[str, Any], members: Sequence[Mapping[str, Any]], args, status,
                  env: Mapping[str, str]) -> dict[str, Any]:
    """``products --ensemble RUN`` after the members' own stages (every ``global --members`` run, with
    --ensemble-percentiles when the door was given it), into RUN/ensemble-products. It raises nothing: a failure is in
    the returned row, and the members' forecasts and maps stay as they are. Maps of these very forecasts are kept;
    older ones are set aside."""
    work = Path(value["paths"]["work"])
    folder, receipt = work / "ensemble-products", work / "ensemble-products" / "ensemble-products.json"
    log = work / "logs" / "ensemble-products.log"
    began = time.monotonic()

    def percentiles() -> str | None:
        try:
            return json.loads(receipt.read_text(encoding="utf-8")).get("percentiles")
        except (OSError, ValueError):
            return None

    set_aside = None
    ran = [m for m in members if (m.get("missing") or {}).get("stage") not in ("init", "forecast")]
    if len(ran) < 2 and not percentile_argv(args):
        reason = f"{len(ran)} of {len(members)} members has a forecast, and ensemble maps compare members"
        status.skip(ENSEMBLE_MAPS_STAGE, reason)
        return {"returncode": 0, "skipped": True, "reason": reason, "percentiles": None, "manifest": None}
    if receipt.is_file():
        drawn = receipt.stat().st_mtime
        newest = max((Path(m["forecast"]).stat().st_mtime for m in members
                      if m.get("forecast") and Path(m["forecast"]).is_dir()), default=0.0)
        if newest <= drawn and (percentiles() is not None or not percentile_argv(args)):
            status.skip("ensemble-products", f"{folder} already holds this ensemble's maps")
            return {"returncode": 0, "skipped": True, "percentiles": percentiles(), "reason": None, "log": str(log)}
        set_aside = folder.with_name(f"{folder.name}.before-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(drawn))}")
        folder.rename(set_aside)
    status.stage("ensemble-products")
    card = {}
    if getattr(args, "devices", None):
        card = {"CUDA_VISIBLE_DEVICES": forecast_devices(args.devices)[0]}
    rc = _cli(["products", "--ensemble", str(work), *percentile_argv(args), *brand_argv(args)], log, {**env, **card})
    manifests = sorted(folder.glob("*/ensemble-manifest.json"))
    return {"returncode": rc, "log": str(log), "reason": (_log_reason(log) or f"exit {rc}") if rc else None,
            "percentiles": percentiles(), "manifest": str(manifests[0]) if manifests and not rc else None,
            "set_aside": str(set_aside) if set_aside else None, "seconds": round(time.monotonic() - began, 1)}


def _cli(argv: Sequence[str], log: Path, env: Mapping[str, str]) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        return subprocess.run([sys.executable, "-m", "woof.hex.cli", *argv], stdout=stream,
                              stderr=subprocess.STDOUT, env={**os.environ, **env}).returncode


def _signal_on_ticket(ticket: Path, started: threading.Event, done: threading.Event) -> None:
    """Set ``started`` once the group's process holds its card (its ticket exists) or has exited."""
    while not done.is_set() and not ticket.is_file():
        done.wait(0.25)
    started.set()


#: Bytes one prefetch read takes, and the threads one member's init is read with.
PREFETCH_CHUNK = 16 << 20
PREFETCH_THREADS = 8


def warm_page_cache(paths: Sequence[str | Path]) -> threading.Thread:
    """Read files into the page cache on several threads, in the background.

    THE COST THIS REMOVES, MEASURED (RTX 5090, global-60km, 1.5 GB GEFS init.nc, cold cache, 2026-10-20): the
    forecast's serial netCDF reads of the init spent 60.4 s of wall on 7.4 CPU-s (prep.init_vertical) and
    48.9 s on 12.2 CPU-s (prep.init_state), waiting on small random reads while the card sat at 0 %.  The
    reads stay serial netCDF (libnetcdf is not thread safe); the bytes they need are already in memory.
    """

    def read(path: Path, start: int, stop: int) -> None:
        try:
            with path.open("rb", buffering=0) as stream:
                offset = start
                while offset < stop:
                    data = os.pread(stream.fileno(), min(PREFETCH_CHUNK, stop - offset), offset)
                    if not data:
                        return
                    offset += len(data)
        except OSError:
            return  # a cache warm-up only; the reader reports any real error itself

    def run() -> None:
        jobs = []
        for name in paths:
            path = Path(name)
            try:
                size = path.stat().st_size
            except OSError:
                continue
            step = max(PREFETCH_CHUNK, -(-size // PREFETCH_THREADS))
            jobs += [(path, start, min(size, start + step)) for start in range(0, size, step)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=PREFETCH_THREADS,
                                                   thread_name_prefix="hex-prefetch") as pool:
            list(pool.map(lambda job: read(*job), jobs))

    thread = threading.Thread(target=run, name="hex-prefetch", daemon=True)
    thread.start()
    return thread


#: Peak resident bytes of one member's rw_mpas_init per mesh cell (55 levels), with headroom.
#: Measured 2026-10-16 (unified image): x1.40962 (120 km GEFS) peak RSS 1,223 MiB (30 KiB per cell; 60 km x1.163842 4,857 MiB).
INIT_BYTES_PER_CELL = 64 * 1024


def _available_host_bytes() -> int | None:
    if sys.platform == "win32":
        from .windows_host import host_memory
        return host_memory()[1]
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def init_jobs(requested: Any, value: Mapping[str, Any], todo: int, reserve_bytes: int = 0) -> int:
    """Member inits built at once: ``--init-jobs N``, or ``auto`` = bounded by cores and host RAM.

    THE BREAKAGE THIS PREVENTS, MEASURED (home RTX 5090 host, unified image 2026-10-16, 6 GEFS members at
    120 km): a fixed 4 left two of six members waiting on a 24-core box.  Each rw_mpas_init runs
    multi-threaded phases (rayon) beside single-threaded ones, so ``auto`` allows one init per four
    cores, and no more than host RAM holds at INIT_BYTES_PER_CELL per mesh cell each.
    """

    if requested not in (None, "", "auto"):
        jobs = int(requested)
        if jobs < 1:
            raise EnsembleDoorError("--init-jobs is a positive integer or auto")
        return jobs
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    jobs = max(1, min(todo, max(1, cores // 4)))
    available = _available_host_bytes()
    if available is not None and reserve_bytes:
        available = max(0, available - int(reserve_bytes))
    cells = int((value.get("mesh") or {}).get("cells") or 0)
    if available is not None and cells > 0:
        levels = int(value.get("vertical", {}).get("n_vert_levels", 55))
        bytes_per_cell = (INIT_BYTES_PER_CELL * max(55, levels) + 54) // 55
        jobs = max(1, min(jobs, available // (cells * bytes_per_cell)))
    return jobs


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def run_inits(value: Mapping[str, Any], members: list[dict[str, Any]], args, status, env,
              ready=None, reserve_bytes: int = 0) -> dict[str, Any]:
    """Every member's init, ``--init-jobs`` at a time.  ``ready`` (:func:`prepares_ahead`): called in this thread with
    each member whose init is written, the moment it is (a member already built first), so its forecast can start
    while the others' inits run; each member then carries ``init_started_utc`` and ``init_finished_utc``.
    ``reserve_bytes``: host bytes held back from ``--init-jobs auto`` for the forecasts running beside the inits."""
    unique = {m["init"]: m for m in members}
    todo = [m for m in unique.values() if args.rebuild_init or not _init_done(m, value)]
    pending = {m["init"] for m in todo}
    for member in members:
        member["init_skipped"] = member["init"] not in pending
    status.stage("init", step_count=len(todo))
    if not todo:
        status.note(f"every member's init is already built for {value['source']} {value['cycle']}")
    done = 0
    failed = []
    jobs = init_jobs(getattr(args, "init_jobs", "auto"), value, len(todo), reserve_bytes)

    def bound_to(member):
        return [bound for bound in members if bound["init"] == member["init"]]

    def run(member):
        began = _utc_now()
        rc = _cli(member["init_argv"], Path(member["init_dir"]).parent / "init.log", env)
        if ready is not None:
            for bound in bound_to(member):
                bound.update(init_started_utc=began, init_finished_utc=_utc_now())
        return rc

    if ready is not None:
        for member in members:
            if member["init_skipped"]:
                ready(member)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run, m): m for m in todo}
        for future in concurrent.futures.as_completed(futures):
            member = futures[future]
            rc = future.result()
            for bound in members:
                if bound["init"] == member["init"]:
                    bound["init_returncode"] = rc
            if ready is not None and rc == 0:
                for bound in bound_to(member):
                    ready(bound)
            done += 1
            status.step(done, note=f"{member['run_id']} init exited {member['init_returncode']}")
            if member["init_returncode"] != 0:
                failed.append(member["run_id"])
    retried = []
    for run_id in sorted(failed):
        member = next(m for m in todo if m["run_id"] == run_id)
        log = Path(member["init_dir"]).parent / "init.log"
        first = _log_reason(log)
        for attempt in range(2, 2 + MEMBER_RETRIES):
            status.note(f"{run_id} init retry {attempt - 1} of {MEMBER_RETRIES} after: {first}")
            began = time.monotonic()
            rc = run(member) if ready is not None else _cli(member["init_argv"], log, env)
            retried.append({"run_id": run_id, "stage": "init", "attempt": attempt, "of": 1 + MEMBER_RETRIES, "rc": rc,
                            "reason": first, "seconds": round(time.monotonic() - began, 1), "recovered": rc == 0})
            for bound in members:
                if bound["init"] == member["init"]:
                    bound["init_returncode"] = rc
            if rc == 0:
                if ready is not None:
                    for bound in bound_to(member):
                        ready(bound)
                break
    lost = sorted({m["run_id"] for m in members if m.get("init_returncode", 0) != 0})
    for member in members:
        if member.get("init_returncode", 0) != 0:
            member["missing"] = {"stage": "init", "reason": _log_reason(Path(member["init_dir"]).parent / "init.log")
                                 or f"init exited {member['init_returncode']}", "attempts": 1 + MEMBER_RETRIES}
    if lost and len(lost) == len(members):
        raise EnsembleDoorError(
            f"the init of every member failed ({', '.join(lost)}; logs: members/<run_id>/init.log)")
    return {"built": len(todo), "skipped": len(unique) - len(todo), "jobs": jobs,
            "source_inputs": len(unique), "bound_members": len(members), "retried": retried, "missing": lost}


def member_case(value: Mapping[str, Any], member: Mapping[str, Any]) -> str:
    """The case folder a member's maps go into: the products door's own name (mesh row and start), named on both the
    first look and the full pass so the two write one tree."""
    from .global_door import runtime_mesh_name
    from .products_door import case_token
    # A regional cull runs under its own registered row name (the regional door's products case); a globe under the
    # global door's runtime name for its mesh.
    name = value["mesh"].get("runtime_name") or runtime_mesh_name(value["mesh"]["id"])
    return case_token(None, Path(value["paths"]["grid"]), str(member["start_time"]), name)


def member_labels(member: Mapping[str, Any], count: int, args) -> list[str]:
    """The label flags of a member's maps. Every member draws the same titles; the credit names the member so two
    members' maps differ on the picture, not only by folder."""
    from .products_door import label_argv
    from .point_products import requested_argv
    return ["--source-label", f"Hex forecast, member {member['run_id']} of {count}", *label_argv(args),
            *requested_argv(getattr(args, "point", None))]


def live_draw_gate(count: int) -> threading.Semaphore:
    """How many members' live draws run at once: WOOF_HEX_ENSEMBLE_LIVE_DRAWS, else one per 8 host cores."""
    if LIVE_DRAWS not in ("", "auto"):
        return threading.Semaphore(max(1, int(LIVE_DRAWS)))
    return threading.Semaphore(max(1, min(count, (os.cpu_count() or 4) // 8)))


def member_looks(value: Mapping[str, Any], group: Sequence[dict[str, Any]], out: Path, count: int, args,
                 gate: threading.Semaphore) -> dict[str, Any]:
    """One first look per member of a group (first_look.py), started before the group's forecast process.

    THE BREAKAGE THIS PREVENTS (a hex global-120km ensemble, 2 members, GFS 2026-10-24 00Z,
    6 h): the ensemble door ran no first look, so no member had a map until the whole forecast and every member's
    full products pass had ended; the site's live revision stayed empty and all 610 maps arrived at the end. Each
    member's look follows its own forecast folder (``<out>/<run_id>``) and draws into the tree and case of the
    member's full pass, with that pass's labels; its receipt and logs live in the member's own folder, since the
    members of a group share one forecast parent.

    A member may carry ``look_case`` and ``look_labels``: the case and label words of a door whose full pass names
    them otherwise (the regional ensemble's, ``regional_ensemble._look_words``); without them the look draws with this
    door's own (:func:`member_case`, :func:`member_labels`)."""
    from .first_look import FirstLook
    work = Path(value["paths"]["work"])
    looks = {}
    for m in group:
        own = work / "members" / m["run_id"]
        own.mkdir(parents=True, exist_ok=True)
        labels = m["look_labels"] if m.get("look_labels") is not None else member_labels(m, count, args)
        # ``look_args``: words every member's look draws with besides its labels (the zoom-globe ensemble's --region
        # views, which its full pass would otherwise draw only for the hours no look took).
        looks[m["run_id"]] = FirstLook(out / m["run_id"], grid=value["paths"]["grid"], init=m["init"],
                                       start_time=str(m["start_time"]), out=own / "products",
                                       case=m.get("look_case") or member_case(value, m),
                                       extra=[*labels, *value.get("look_args", ())],
                                       log=own / "first-look.log", receipt=own / "live-frames.json", gate=gate)
        looks[m["run_id"]].start()
    return looks


def forecast_argv(value: Mapping[str, Any], roster: Path, out: Path, scratch: Path, first_init: str) -> list[str]:
    argv = list(value["commands"]["forecast"])
    argv[argv.index("--init") + 1] = first_init
    argv[argv.index("--out") + 1] = str(out)
    argv[argv.index("--scratch") + 1] = str(scratch)
    if "--samehost-devices" in argv:  # a card per group here, never one member over several cards
        at = argv.index("--samehost-devices")
        del argv[at:at + 2]
    return [*argv, "--members", str(roster)]


def forecast_prefix(folder: Path) -> str:
    """The group prefix of the next forecast try in ``folder``: "" first, then "t2-", "t3-", ...  THE BREAKAGE THIS
    PREVENTS (real case, 2026-12-07): a third ``--stage forecast`` in one run folder parsed
    "2-" as a number and stopped with "invalid literal for int() with base 10: '2-'"."""
    prefix, attempt = "", 1
    while (folder / f"{prefix}g01").exists():
        attempt += 1
        prefix = f"t{attempt}-"
    return prefix


def forecasts_to_try_again(members: list[dict[str, Any]], attempt: int) -> list[dict[str, Any]]:
    """The members whose forecast is tried again as ``attempt`` (2 is the first retry): every one that stopped, within
    :data:`MEMBER_RETRIES`; after those, once more the ones whose last try went on from a checkpoint, which then start
    from hour 0 (:func:`woof.hex.member_resume.resume_point`), so a checkpoint that cannot be used loses no member."""
    failed = [m for m in members if m.get("forecast_returncode") != 0]
    again = failed if attempt <= 1 + MEMBER_RETRIES else [m for m in failed if m.get("restart_from")]
    for m in again:
        _shorter_step_after_a_loss(m)
    return again


def _stopped_record(member: Mapping[str, Any]) -> dict[str, Any] | None:
    """The forecast-stopped record of a member's last try (its own folder, or its group's), or None."""
    from . import forecast_stop

    where = member.get("forecast")
    if isinstance(where, Sequence) and not isinstance(where, (str, bytes)):
        argv = [str(item) for item in where]
        where = argv[argv.index("--out") + 1] if "--out" in argv[:-1] else None
    if not where:
        return None
    for folder in (Path(str(where)) / str(member.get("run_id", "")), Path(str(where))):
        found = forecast_stop.read(folder)
        if found is not None:
            return found
    return None


def _shorter_step_after_a_loss(member: dict[str, Any]) -> None:
    """A member whose try lost stability is tried again on a shorter step (``shorter_step``, the step the stop record
    names), as a single forecast goes back on a shorter one (woof.hex.forecast_resume). Not under strict numerics or
    with GPUWM_HEX_RECOVERY off.

    THE BREAKAGE THIS PREVENTS: a member that went unstable was tried again on the same step, lost stability at the same
    place and was lost from the ensemble."""
    from . import forecast_resume, numerics

    if str(os.environ.get(forecast_resume.RECOVERY, "on")).strip().lower() in ("0", "off", "no", "false"):
        return
    if numerics.mode() == "strict":
        return
    found = _stopped_record(member)
    if found is None:
        return
    from .forecast_stop import next_step

    step = found.get("next_dt_seconds") or next_step(float(found["dt_seconds"]))
    member["shorter_step"] = float(step)
    member["lost_stability"] = str(found.get("sentence") or "")


def _shorter_step(argv: list[str], group: Sequence[Mapping[str, Any]]) -> float | None:
    """Put the shorter step of a group's retry (:func:`_shorter_step_after_a_loss`) on its forecast command; the step,
    or None. A strict forecast command keeps its own step."""
    steps = {m.get("shorter_step") for m in group}
    if len(steps) != 1:
        return None
    step = steps.pop()
    strict = "--numerics=strict" in argv or any(a == "--numerics" and b == "strict" for a, b in zip(argv, argv[1:]))
    if not step or strict:
        return None
    _set_flag(argv, "--dt", f"{float(step):g}")
    return float(step)


def _bind_stochastic(m: dict[str, Any], args, whole: list[dict[str, Any]]) -> None:
    """The member's own random stream, sized by the whole ensemble (a retried or repeated member draws the same one).

    ``ordered_members`` on the member: how many the order names, those left out when it was planned included. THE BREAKAGE
    THIS PREVENTS (0.7.15): of two members one was refused at the plan (HRRR for 60 h, a cycle GEFS does not post), and the
    other then ran without its random physics."""
    from .stochastic import ensemble_seed, member_number, member_options
    selected = getattr(args, "stochastic", None)
    overrides = {} if selected is None else json.loads(selected)
    if "member" in overrides:
        raise EnsembleDoorError('ensemble stochastic member identity comes from the source roster')
    if m.get("roster_stochastic") is not None:
        # A roster row names its own stochastic identity (woof.hex.zoom_roster.stochastic_options): null is
        # no stochastic physics, a row's seed is its own.
        m["stochastic"] = dict(m["roster_stochastic"])
        return
    identity = m["member"] if m["member"] is not None and not m["provenance"]["lag_hours"] else member_number(m["run_id"])
    stochastic_seed = ensemble_seed(overrides.pop("seed", None), getattr(args, "stochastic_seed", None),
                                    start_time=m["start_time"])
    m["stochastic"] = member_options(identity, seed=stochastic_seed,
        source_members=len({item["member"] for item in whole}),
        ensemble_size=max(len(whole), int(m.get("ordered_members") or 0)), **overrides)


def _physics_of(member: Mapping[str, Any]) -> str:
    """The suite a member of a mixed-physics ensemble runs (--member-physics); "" when the ensemble has one physics."""
    return str(member.get("forecast_physics") or "")


def _plan_of(member: Mapping[str, Any], value: Mapping[str, Any]) -> Mapping[str, Any]:
    """The plan a member's forecast words and size are read from: its own when it has physics of its own."""
    return member.get("forecast_value") or value


def run_forecasts(value: Mapping[str, Any], members: "list[dict[str, Any]] | queue.Queue[dict[str, Any]]", args,
                  status, env, live: bool = False, ensemble: list[dict[str, Any]] | None = None,
                  group_size: int | None = None, prefix: str = "", mesh_kind: str = "global",
                  closed: threading.Event | None = None) -> dict[str, Any]:
    """``live``: the products stage follows, so each member's maps are drawn while its group integrates.
    ``ensemble``: the whole ensemble when ``members`` is a retry of some of them (each member's stochastic identity is
    sized by the whole ensemble, so a retried member is the same member); ``group_size`` and ``prefix`` (its group
    folders) for a retry, which runs each member alone so one bad member cannot fail the others again.

    ``members`` may instead be a :class:`queue.Queue` that members arrive on while the others are still being prepared
    (:func:`prepares_ahead`): the caller puts each member on it once its start (and a region's boundaries)
    is written, and sets ``closed`` once no member will be added; ``ensemble`` is then required and names every member
    the caller plans to put (it sizes the stochastic identities and the progress count).  Groups form from the members
    that have arrived: a card that runs no group takes what has arrived, up to the group size; a card still running
    one waits for a full group, so resident members still share the card.  The door returns once ``closed`` is set,
    the queue is empty and every member that arrived has run.  The members are the ones put, in arrival order, each
    with ``forecast_started_utc`` and ``forecast_finished_utc`` (its group's process)."""
    feed = members if isinstance(members, queue.Queue) else None
    if feed is not None:
        if closed is None or ensemble is None:
            raise EnsembleDoorError("a member queue needs the closed event and the whole planned ensemble")
        members = []        # the members that have arrived, in arrival order
    from . import member_resume
    work = Path(value["paths"]["work"])
    whole = ensemble or members
    run_env = {**os.environ, **env}
    count = len(whole) if feed is not None else len(members)
    gate = live_draw_gate(count) if live else None
    devices = forecast_devices(args.devices)
    # A member with physics of its own (``forecast_value``, ``forecast_physics``: --member-physics) runs that plan's
    # forecast words on the shared mesh; a group holds members of one physics, since a roster is one forecast command.
    plans = {_physics_of(m): _plan_of(m, value) for m in whole} or {"": value}
    ranks = max(cards_per_member(plan, args, mesh_kind=mesh_kind) for plan in plans.values())
    limits: dict[str, int] = {}

    def limit_of(m: Mapping[str, Any]) -> int:
        """Members of this one's physics that share a card."""
        kind = _physics_of(m)
        if kind not in limits:
            limits[kind] = 1 if ranks > 1 else (group_size or group_limit(_plan_of(m, value), args, mesh_kind))
        return limits[kind]

    def by_physics(ones: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """The members in groups of one physics, no larger than a card holds, in the order they came."""
        kinds: dict[str, list[dict[str, Any]]] = {}
        for one in ones:
            kinds.setdefault(_physics_of(one), []).append(one)
        return [same[at:at + limit_of(same[0])] for same in kinds.values()
                for at in range(0, len(same), limit_of(same[0]))]

    cards = card_slots(devices, ranks)
    if not cards:
        raise EnsembleDoorError(f"a member needs {ranks} cards and this door can use {len(devices)}")
    host_need = max(member_host_bytes(plan, ranks) for plan in plans.values())
    pending: "queue.Queue[list[dict[str, Any]]]" = queue.Queue()
    groups: list[dict[str, Any]] = []
    lock = threading.Lock()
    counter = [0]
    status.stage("forecast", step_count=count)
    finished = [0]
    arrived: list[dict[str, Any]] = []      # from the feed, in no group yet
    before = member_resume.attempts(work / "ensemble")
    records: dict[str, dict[str, Any]] = {}     # each member's roster record

    def bind_member(m: dict[str, Any]) -> None:
        """The member's random stream, its roster record and what identifies its forecast (member_resume.signature)."""
        _bind_stochastic(m, args, whole)
        records[m["run_id"]] = {
            "run_id": m["run_id"], "init": m["init"], "stochastic": m["stochastic"],
            **{key: m[key] for key in ("start_time", "hours", "history_from_minutes")},
            # A regional member reads its own boundaries; a globe has none.
            **({"lbc_dir": m["lbc_dir"]} if m.get("lbc_dir") else {}),
            "init_source": m.get("init_source") or json.dumps(m["provenance"], sort_keys=True)}
        m["signature"] = member_resume.signature(_plan_of(m, value)["commands"]["forecast"], records[m["run_id"]],
                                                 run_env)

    def kept_from_before(m: dict[str, Any]) -> bool:
        """Whether an earlier command already made this member's whole forecast: it is then not run again."""
        bind_member(m)
        done = member_resume.finished_before(m, before)
        if done is None:
            return False
        receipt = work / "members" / m["run_id"] / "live-frames.json"
        m.update(group=done["group"], card=done.get("card"), forecast=str(Path(done["out"]) / m["run_id"]),
                 forecast_returncode=0, forecast_log=done.get("log"), forecast_kept=True,
                 live_frames=str(receipt) if receipt.is_file() else None)
        finished[0] += 1
        status.step(finished[0], note=f"{m['run_id']}: its forecast is already made ({m['forecast']}); not run again")
        return True

    if feed is None:
        for group in by_physics([m for m in members if not kept_from_before(m)]):
            pending.put(group)

    def drain() -> None:
        while True:
            try:
                member = feed.get_nowait()
            except queue.Empty:
                return
            members.append(member)
            if not kept_from_before(member):
                arrived.append(member)

    def take(idle: bool) -> list[dict[str, Any]] | None:
        """The next group from the members that have arrived: a full group, or what has arrived when the card runs
        nothing or no member will be added; None while a busy card's group is still filling."""
        with lock:
            drain()
            if closed.is_set():
                drain()     # the caller puts its last member before it sets closed
            ready = by_physics(arrived)
            group = next((g for g in ready if len(g) >= limit_of(g[0])), None)
            if group is None and ready and (idle or (closed.is_set() and feed.empty())):
                group = ready[0]
            if group is None:
                return None
            chosen = {id(m) for m in group}
            arrived[:] = [m for m in arrived if id(m) not in chosen]
            return group

    def drained() -> bool:
        """Every member has run (call with ``lock`` held)."""
        if feed is None:
            return finished[0] >= len(members)
        return closed.is_set() and feed.empty() and not arrived and finished[0] >= len(members)

    def run_group(card: str, group: list[dict[str, Any]], started: threading.Event) -> None:
        try:
            _run_group(card, group, started)
        except BaseException as error:
            # A group that cannot even be launched still finishes, failed, so the card's queue drains.
            with lock:
                unfinished = [member for member in group if "forecast_returncode" not in member]
                for member in unfinished:
                    member.update(card=card, forecast_returncode=None,
                                  forecast_error=f"{type(error).__name__}: {error}")
                finished[0] += len(unfinished)
                groups.append({"members": [m["run_id"] for m in group], "card": card,
                               "error": f"{type(error).__name__}: {error}"})
        finally:
            started.set()

    def _run_group(card: str, group: list[dict[str, Any]], started: threading.Event) -> None:
        plan = _plan_of(group[0], value)
        group_env = {**env, **(group[0].get("forecast_env") or {})}
        with lock:
            counter[0] += 1
            name = f"{prefix}g{counter[0]:02d}"
        warm_page_cache([m["init"] for m in group])
        out, scratch = work / "ensemble" / name, work / "scratch" / name
        roster = work / "ensemble" / f"{name}.roster.json"
        roster.parent.mkdir(parents=True, exist_ok=True)
        scratch.parent.mkdir(parents=True, exist_ok=True)
        # Each member goes on from its last checkpoint when an earlier attempt left one (woof.hex.member_resume).
        known = member_resume.attempts(roster.parent)
        due, note = member_resume.own_checkpoints(
            plan["commands"]["forecast"], max(float(m["hours"]) for m in group), cells=(plan.get("mesh") or {}).get("cells"),
            levels=(plan.get("vertical") or {}).get("n_vert_levels"), members=len(group), folder=roster.parent, environment=run_env)
        for m in group:
            point = member_resume.resume_point(m, known)
            m["restart_from"] = str(point) if point is not None else None
            if point is not None:
                note = "; ".join(filter(None, [note, f"{m['run_id']} goes on from {point.name}"]))
        if note:
            with lock:
                status.note(f"{name}: {note}")
        if ranks > 1:
            # One member over the card set: the forecast door's same-host ranks (a roster cannot span cards).
            argv = member_forecast_argv(plan, group[0], out, scratch, ranks)
            if due:
                _set_flag(argv, "--checkpoint-hours", due)
            if group[0]["restart_from"]:
                _set_flag(argv, "--restart-from", group[0]["restart_from"])
        else:
            roster.write_text(json.dumps([
                {**records[m["run_id"]], **({"checkpoint_hours": due} if due else {}),
                 **({"restart_from": m["restart_from"]} if m["restart_from"] else {})}
                for m in group], indent=2) + "\n", encoding="utf-8")
            argv = forecast_argv(plan, roster, out, scratch, group[0]["init"])
        step = _shorter_step(argv, group)
        if step is not None:
            with lock:
                status.note(f"{name}: {', '.join(m['run_id'] for m in group)} lost stability and is tried again with "
                            f"steps of {step:g} s")
        log = work / "ensemble" / f"{name}.log"
        member_resume.record_attempt(roster.parent, name, out, group, card=card, log=log)
        ticket = work / "ensemble" / f"{name}.card-ticket.json"
        ticket.unlink(missing_ok=True)
        began = time.monotonic()
        began_utc = _utc_now() if feed is not None else None
        done = threading.Event()
        threading.Thread(target=_signal_on_ticket, args=(ticket, started, done), daemon=True).start()
        # A member that goes on from a checkpoint has no live look: its full maps pass draws its whole run.
        looks = (member_looks(plan, [m for m in group if not m["restart_from"]], out, count, args, gate)
                 if gate is not None else {})
        watched = {m["run_id"]: out / m["run_id"] for m in group} if due else {}
        newest = member_resume.NewestOnly(watched, {m["run_id"]: str(m["start_time"]) for m in group})
        try:
            injected = next((text for m in group for text in [fault_point("forecast", m["run_id"])] if text), None)
            if injected:
                log.write_text(injected + "\n", encoding="utf-8")
                rc = 1
            else:
                with newest:
                    rc = _cli(argv, log, {**group_env, "CUDA_VISIBLE_DEVICES": card,
                                          # On a member queue every group shares its card with the groups
                                          # that follow, a member that started alone included: it takes the
                                          # full groups' layout (the compact one needs kernels of its own).
                                          "WOOF_HEX_MEMBER_MEMORY": "shared-card" if len(group) > 1 or (
                                              feed is not None and count > 1) else "compact",
                                          # the roster admission prices the members on the kind of mesh planned here
                                          MESH_KIND_ENV: mesh_kind,
                                          GATE_ENV: str(gate_path(card)),
                                          TICKET_ENV: str(ticket)})
        finally:
            done.set()
            # The forecast has ended: each look lets a draw in progress land; what it rendered, its member's full
            # pass keeps (products --live-frames).
            for m in group:
                look = looks.get(m["run_id"])
                if look is not None:
                    m["first_look"] = look.finish()
                    receipt = look.receipt()
                    m["live_frames"] = str(receipt) if receipt else None
        # The frames a resumed member made before its checkpoint stand beside the ones it made after it.
        carried = {m["run_id"]: member_resume.carry_frames(m, m["restart_from"], out / m["run_id"], known)
                   for m in group if m["restart_from"]}
        member_resume.record_attempt(roster.parent, name, out, group, card=card, log=log, returncode=rc)
        if rc == 0 and due:
            for m in group:
                member_resume.drop_checkpoints(m, member_resume.attempts(roster.parent))
        row = {"group": name, "card": card, "cards_per_member": ranks, "members": [m["run_id"] for m in group],
               **({"physics_suite": _physics_of(group[0])} if _physics_of(group[0]) else {}),
               **({"checkpoint_hours": due} if due else {}),
               **({"resumed_from": {m["run_id"]: m["restart_from"] for m in group if m["restart_from"]},
                   "frames_carried": carried} if carried else {}),
               "returncode": rc,
               "seconds": round(time.monotonic() - began, 1), "log": str(log), "out": str(out)}
        if began_utc is not None:
            row.update(started_utc=began_utc, finished_utc=_utc_now())
            for member in group:
                member.update(forecast_started_utc=row["started_utc"], forecast_finished_utc=row["finished_utc"])
        try:
            row["card_handoff"] = json.loads(ticket.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            row["card_handoff"] = None
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        if rc != 0 and REFUSED_GROUP in text and len(group) > 1:
            # Refused before construction (the roster's folders are removed): split and queue again.
            row["split"] = True
            half = len(group) // 2
            pending.put(group[:half])
            pending.put(group[half:])
            with lock:
                status.note(f"{name}: card {card} refused {len(group)} resident members; split in two")
        else:
            for member in group:
                member.update(group=name, card=card, forecast=str(out / member["run_id"]), forecast_returncode=rc,
                              forecast_log=str(log))
            with lock:
                finished[0] += len(group)
                status.step(finished[0], note=f"{name} on card {card}: {', '.join(row['members'])} exited {rc} "
                                              f"in {row['seconds']} s")
        with lock:
            groups.append(row)

    def gate_path(card: str) -> Path:
        return work / "ensemble" / f".card-{card}.gate"

    def worker(card: str) -> None:
        # Groups on one card are PIPELINED (woof.hex.card_handoff): the next group's process starts as soon
        # as this one holds the card, does its imports and host preparation while this one integrates, and
        # builds on the device only once this one has released the card.  At most one group waits.
        running: list[threading.Thread] = []
        try:
            while True:
                try:
                    group = pending.get_nowait()
                except queue.Empty:
                    group = take(not any(item.is_alive() for item in running)) if feed is not None else None
                if group is None:
                    with lock:
                        if drained():
                            return
                    time.sleep(0.5)  # a split group may still be queued by another card, or a member arrive
                    continue
                # Host-RAM admission for the PIPELINED start: the next group's process prepares on the host while
                # this card's current group still holds its own host memory.  THE BREAKAGE THIS PREVENTS (eight-card system,
                # 8x RTX 5090, 251 GB host, 2026-10-27): hex 60 km forecast children at 21-29 GB each were the
                # cgroup OOM killer's victims 30 times in one night.  Waits only while another group of this card
                # is still running (a first group always starts) and never longer than that group runs.
                while any(item.is_alive() for item in running):
                    available = _available_host_bytes()
                    if available is None or available >= host_need:
                        break
                    time.sleep(2.0)
                started = threading.Event()
                thread = threading.Thread(target=run_group, args=(card, group, started),
                                          name=f"hex-card-{card}", daemon=True)
                thread.start()
                running.append(thread)
                started.wait()
        finally:
            for thread in running:
                thread.join()

    threads = [threading.Thread(target=worker, args=(card,), daemon=True) for card in cards]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failed = [m["run_id"] for m in members if m.get("forecast_returncode") != 0]
    limit = max(limits.values(), default=None) or limit_of({})
    return {"members_per_group": limit, "cards_per_member": ranks, "cards": cards,
            "cards_unused": [card for card in devices if not any(card in slot.split(",") for slot in cards)],
            "host_bytes_per_member": host_need, "groups": groups, "failed": failed}


def restore_forecasts(value, members):
    """A postprocessing-only invocation uses the recorded member outputs, never init folders."""
    work = Path(value["paths"]["work"])
    try:
        prior = json.loads((work / "ensemble.json").read_text(encoding="utf-8"))
        if any(prior.get(key) != value[key] for key in ("source", "cycle")) or prior.get("row") != value["row"]["id"]:
            raise ValueError("the recorded ensemble belongs to a different row, source or cycle")
        saved = {m["run_id"]: m for m in prior["members"]}
        for member in members:
            row = saved[member["run_id"]]
            forecast = Path(row["forecast"])
            if (row["member"] != member["member"] or row.get("provenance") != member["provenance"]
                    or any(row.get(key) != member.get(key) for key in ("start_time", "hours", "history_from_minutes"))
                    or not forecast.is_dir() or not forecast.resolve().is_relative_to((work / "ensemble").resolve())):
                raise ValueError(f"no matching forecast folder for {member['run_id']}")
            member.update({key: row[key] for key in ("forecast", "group", "card", "forecast_returncode", "live_frames")
                           if key in row})
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise EnsembleDoorError(f"cannot resume member postprocessing from {work / 'ensemble.json'}: {error}; run the forecast stage first") from None


class LockedStatus:
    """A run's status writer shared by the preparation and the forecasts running beside it: one call at a time, so
    the two threads' events and status.json writes never interleave."""

    def __init__(self, status):
        self._status = status
        self._lock = threading.Lock()

    def __getattr__(self, name):
        attribute = getattr(self._status, name)
        if not callable(attribute):
            return attribute

        def call(*args, **kwargs):
            with self._lock:
                return attribute(*args, **kwargs)
        return call


def prepares_ahead(args) -> bool:
    """Whether the members' forecasts start while other members are still being prepared: yes, unless the command says
    ``--no-prepare-ahead`` or recentres the members (``--recenter-on`` reads every member's start at once).

    THE COST THIS REMOVES (a 14-member region, 131 to 523 s of preparation a member): the card stood idle from the first
    member's start to the last one's."""
    asked = getattr(args, "prepare_ahead", None)
    return getattr(args, "recenter_on", None) is None if asked is None else bool(asked)


class ForecastsBeside:
    """The forecast group queue (:func:`run_forecasts` on a member queue) running in its own thread while the members
    are still being prepared (:func:`prepares_ahead`, the default).

    :meth:`put` hands it a member whose start (and a region's boundaries) is written: a copy goes on the queue, so the
    forecast thread never writes a dict the preparing thread reads or saves; :meth:`close` says no member will be
    added; :meth:`join` waits for the last group, copies each member's forecast outcome back onto the caller's member
    and returns run_forecasts' result (``prepared_ahead: true``).  ``ensemble`` is every member the caller may put: it
    sizes the stochastic identities as the whole planned ensemble.  ``reserve_bytes`` is the host memory one forecast
    process per card holds (:func:`member_host_bytes`), held back from the preparation's own job count."""

    def __init__(self, value: Mapping[str, Any], args, status, env, ensemble: list[dict[str, Any]],
                 live: bool = False, mesh_kind: str = "global", prefix: str = ""):
        self.feed: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self.closed = threading.Event()
        self.status = status if isinstance(status, LockedStatus) else LockedStatus(status)
        self.reserve_bytes = member_host_bytes(value) * max(1, len(forecast_devices(args.devices)))
        self.began = time.monotonic()
        self.result: dict[str, Any] | None = None
        self.error: BaseException | None = None
        self._pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        self._thread = threading.Thread(target=self._run, args=(value, args, env, ensemble, live, mesh_kind, prefix),
                                        name="hex-forecasts-beside", daemon=True)
        self._thread.start()

    def _run(self, value, args, env, ensemble, live, mesh_kind, prefix) -> None:
        try:
            self.result = run_forecasts(value, self.feed, args, self.status, env, live=live, ensemble=ensemble,
                                        prefix=prefix, mesh_kind=mesh_kind, closed=self.closed)
        except BaseException as error:  # raised again by join, in the caller's thread
            self.error = error

    def put(self, member: dict[str, Any]) -> None:
        own = dict(member)
        self._pairs.append((member, own))
        self.feed.put(own)

    def close(self) -> None:
        self.closed.set()

    def join(self) -> dict[str, Any]:
        self.closed.set()
        self._thread.join()
        for member, own in self._pairs:
            member.update(own)
        if self.error is not None:
            raise self.error
        self.result["prepared_ahead"] = True
        return self.result


def run_ensemble(value: dict[str, Any], args: argparse.Namespace, stages: list[str], status,
                 env: Mapping[str, str], mesh_kind: str = "global") -> dict[str, Any]:
    from .global_door import _run_door

    work = Path(value["paths"]["work"])
    members = value["members"]
    if "forecast" not in stages and any(name in stages for name in ("products", "export", "score")):
        restore_forecasts(value, members)
    record: dict[str, Any] = {"schema": SCHEMA, "row": value["row"]["id"], "source": value["source"],
                              "cycle": value["cycle"], "members": members, "stages": {}, "missing": [],
                              "recovery": []}

    def lose(member, stage, reason, **extra):
        member.setdefault("missing", {"stage": stage, "reason": reason, **extra})
        record["missing"].append({"run_id": member["run_id"], "stage": stage, "reason": reason, **extra})

    def save() -> None:
        (work / "ensemble.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    prefix = forecast_prefix(work / "ensemble")     # a repeated command's groups stand beside the earlier ones
    # Each member's forecast starts once its own init is written, while the other members' inits are still running
    # (ForecastsBeside), instead of after the last init; --no-prepare-ahead waits for the last one.
    beside = None
    try:
        for name in stages:
            started = time.monotonic()
            if name == "init":
                if prepares_ahead(args) and "forecast" in stages:
                    beside = ForecastsBeside(value, args, status, env, ensemble=members, live="products" in stages,
                                             mesh_kind=mesh_kind, prefix=prefix)
                    try:
                        record["stages"]["init"] = run_inits(value, members, args, beside.status, env, ready=beside.put,
                                                             reserve_bytes=beside.reserve_bytes)
                    finally:
                        beside.close()
                else:
                    record["stages"]["init"] = run_inits(value, members, args, status, env)
                record["recovery"] += record["stages"]["init"].get("retried", [])
                for member in members:
                    if member.get("missing"):
                        record["missing"].append({"run_id": member["run_id"], **member["missing"]})
            elif name == "forecast":
                ready = [m for m in members if not m.get("missing")]
                if beside is not None:
                    result = beside.join()
                    started = beside.began
                else:
                    result = run_forecasts(value, ready, args, status, env, live="products" in stages,
                                           ensemble=members, mesh_kind=mesh_kind, prefix=prefix)
                record["stages"]["forecast"] = result
                for attempt in range(2, 3 + MEMBER_RETRIES):
                    failed = forecasts_to_try_again(ready, attempt)
                    if not failed:
                        break
                    reasons = {m["run_id"]: _forecast_reason(m)
                               or f"forecast exited {m.get('forecast_returncode')}" for m in failed}
                    for m in failed:
                        for key in ("forecast_returncode", "forecast_error", "group", "card", "forecast"):
                            m.pop(key, None)
                    status.note(f"forecast retry {attempt - 1} of {MEMBER_RETRIES}, each member alone: "
                                + ", ".join(m["run_id"] for m in failed))
                    began = time.monotonic()
                    again = run_forecasts(value, failed, args, status, env, live="products" in stages, ensemble=members,
                                          group_size=1, prefix=f"{prefix}r{attempt - 1}", mesh_kind=mesh_kind)
                    seconds = round(time.monotonic() - began, 1)
                    record["stages"].setdefault("forecast_retries", []).append(again)
                    for m in failed:
                        record["recovery"].append({"run_id": m["run_id"], "stage": "forecast", "attempt": attempt,
                                                   "of": 1 + MEMBER_RETRIES, "rc": m.get("forecast_returncode"),
                                                   "reason": reasons[m["run_id"]], "seconds": seconds,
                                                   "recovered": m.get("forecast_returncode") == 0})
                for m in ready:
                    if m.get("forecast_returncode") != 0:
                        lose(m, "forecast", _forecast_reason(m)
                             or f"forecast exited {m.get('forecast_returncode')}",
                             attempts=1 + MEMBER_RETRIES, hours=history_hours(m.get("forecast")))
                result["failed"] = [m["run_id"] for m in members if m.get("missing")]
                if all(m.get("missing") for m in members):
                    raise EnsembleDoorError(
                        f"the forecast of every member failed (logs: ensemble/gNN.log): "
                        + "; ".join(f"{x['run_id']}: {x['reason']}" for x in record["missing"][:4]))
            elif name in ("products", "export", "score"):
                status.stage(name, step_count=len(members))
                if name == "score":
                    words = (f"each of the {len(members)} members is compared with observations and other forecasts, one "
                             "after the other; each says what it downloads at the top of its score.log")
                    status.note(words)
                    print(f"[global] score: {words}", flush=True)
                for index, member in enumerate(members, 1):
                    if member.get("missing") and member["missing"].get("stage") in ("init", "forecast"):
                        status.step(index, note=f"{member['run_id']} {name} skipped: its {member['missing']['stage']} is missing")
                        continue
                    forecast = member["forecast"]
                    out = work / "members" / member["run_id"]
                    if name == "products":
                        # The case is named, so the member's first look and this pass write one tree; the hours
                        # the look rendered are kept (--live-frames) and this pass draws the rest.
                        argv = ["products", forecast, "--out", str(out / "products"),
                                "--case", member_case(value, member), *member_labels(member, len(members), args)]
                        if member.get("live_frames"):
                            argv += ["--live-frames", member["live_frames"]]
                    elif name == "export":
                        argv = ["export", forecast, "--out", str(out / "export"),
                                "--window", "global" if mesh_kind == "global" else "mesh",
                                "--field-set", args.export_field_set, "--overwrite",
                                *(["--grib2"] if getattr(args, "grib2", False) else [])]
                    else:
                        config = out / "observation-scorecard.config.json"
                        config.write_text(json.dumps({**value["score_config"], "init": member["init"]}, indent=2)
                                          + "\n", encoding="utf-8")
                        argv = ["score", forecast, "--config", str(config)]
                    stage_log = out / f"{name}.log"
                    first = None
                    for attempt in range(1, 2 + MEMBER_RETRIES):
                        began = time.monotonic()
                        injected = fault_point(name, member["run_id"])
                        if injected:
                            stage_log.parent.mkdir(parents=True, exist_ok=True)
                            stage_log.write_text(injected + "\n", encoding="utf-8")
                            print(f"{member['run_id']} {name}: {injected}", flush=True)
                            rc = 1
                        else:
                            rc = _captured_door(argv, env, stage_log)
                        if name == "score" and rc == 130:
                            # Ctrl-C: `score` has said what it stopped and what it kept. Taken for a failed member it
                            # was tried again, and then the next member was scored.
                            raise KeyboardInterrupt
                        if name == "score" and rc == 3:
                            from .observation_scorecard import completed_scorecard
                            completed = completed_scorecard(forecast, config)
                            if completed is not None:
                                member["scorer_returncode"] = rc
                                member["score_status"] = completed["status"]
                                member["measured_metrics"] = completed["measured_metrics"]
                                status.note(completed["note"])
                                rc = 0
                        reason = _log_reason(stage_log) if rc != 0 else ""
                        if attempt > 1:
                            record["recovery"].append({"run_id": member["run_id"], "stage": name, "attempt": attempt,
                                                       "of": 1 + MEMBER_RETRIES, "rc": rc, "reason": first,
                                                       "seconds": round(time.monotonic() - began, 1),
                                                       "recovered": rc == 0})
                        if rc == 0:
                            break
                        first = first or reason or f"{name} exited {rc}"
                        status.note(f"{member['run_id']} {name} exited {rc}: {reason}"
                                    + (f"; retry {attempt} of {MEMBER_RETRIES}" if attempt <= MEMBER_RETRIES else ""))
                    member[f"{name}_returncode"] = rc
                    status.step(index, note=f"{member['run_id']} {name} exited {rc}")
                    if rc != 0:
                        # The member's other outputs stay: its forecast (and, for products, its export) is still
                        # in the ensemble's products unless its own reason says its data is bad from some hour.
                        lose(member, name, reason or f"{name} exited {rc}", attempts=1 + MEMBER_RETRIES)
                if name != "score" and all(m.get(f"{name}_returncode", 1) != 0 for m in members):
                    raise EnsembleDoorError(f"{name} failed for every member: "
                                            + "; ".join(f"{x['run_id']}: {x['reason']}" for x in record["missing"][:4]))
            else:
                continue  # mesh and static are the one-state stages, run by the caller
            record["stages"].setdefault(name, {})["seconds"] = round(time.monotonic() - started, 1)
            save()
    finally:
        save()
    if mesh_kind == "global" and draws_ensemble_maps(args, stages, members):
        record["stages"]["ensemble-products"] = ensemble_maps(value, members, args, status, env)
        save()
    return record


def add_ensemble_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lagged", default=None, help="earlier source-cycle offsets in hours, e.g. 0,6,12,18; Cartesian product with --members")
    parser.add_argument("--stochastic", default=None, metavar="JSON",
                        help="member options; default SPPT+SKEB on for every ensemble of more than one member")
    parser.add_argument("--stochastic-seed", type=int, default=None,
                        help="seed of the members' random physics (default: made from the forecast's start time, so "
                             "another day draws other patterns and the same order repeats)")
    parser.add_argument("--sppt", action=argparse.BooleanOptionalAction, default=None,
                        help="stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); "
                             "overrides the sppt key of --stochastic")
    parser.add_argument("--skeb", action=argparse.BooleanOptionalAction, default=None,
                        help="stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); "
                             "overrides the skeb key of --stochastic")
    parser.add_argument("--members", default=None, metavar="SPEC",
                        help="source members, or generated stochastic identities for a deterministic source, e.g. 1-30: each member's init, "
                             "then the members resident on the card in groups (see --members-per-card)")
    parser.add_argument("--members-per-card", default="auto", metavar="N|auto",
                        help="resident members per group, 1 or more; the card's priced memory refuses what does not fit (default: the co-tenancy table's limit, capped by what the card's memory holds)")
    parser.add_argument("--cards-per-member", default="auto", metavar="N|auto",
                        help="cards one member runs on (the forecast door's same-host ranks; default auto: 1 when a "
                             "member fits one card, else the fewest cards whose per-rank price fits)")
    parser.add_argument("--init-jobs", default="auto", metavar="N|auto",
                        help="member inits built at once (default auto: one per four cores, bounded by host RAM)")
    parser.add_argument("--ensemble-percentiles", action="store_true", default=False,
                        help="experimental, off by default: with --members, draw the ensemble maps with the 10th, "
                             "25th, 50th (median), 75th and 90th percentiles across the members of precipitation, "
                             "10 m wind and gust (products --ensemble --ensemble-percentiles)")
    parser.add_argument("--prepare-ahead", action=argparse.BooleanOptionalAction, default=None,
                        help="with --members, each member's forecast starts as soon as its own start (and a region's "
                             "boundaries) is written, while the other members are still being prepared (default on; "
                             "groups form from the members ready, and the preparation's host memory is priced as with "
                             "--init-jobs, less one forecast per card). --no-prepare-ahead starts the first forecast "
                             "after the last member's preparation, as --recenter-on always does. On mesh-plan, "
                             "zoom ensembles already queue ready members with or without this flag")


# =====================================================================================================================
# The zoom-globe ensemble (experimental, opt-in): ``mesh-plan --global-mesh --generate --run --members SPEC``
# =====================================================================================================================
#
#     woof hex mesh-plan --global-mesh --generate --run --point 35.5,-97.5 --fine-dx-m 3000 --radius-km 150 \
#         --background-km 96 --source gefs --members 0-4 --cycle 2026-12-09T00 --hours 3 \
#         --history-every-minutes 60 --physics-suite hrrrv5 --card 32gb --out-dir RUN [--cards 8]
#
# WHAT WAS MISSING (shelf engine asks E2a, 10 Dec 2026): the zoom-globe door ran one state (``--member N``), so a GEFS
# downscale, a time-lagged ensemble or a storm ensemble on a variable-resolution globe was one door command per member,
# each generating the same mesh and static, building the same RRFS fork static and GSL drag statistics, and never
# sharing a card queue.  The ensemble doors were ``global --members`` (registered uniform rows) and ``regional
# --members`` (point culls).
#
# WHAT THIS DOES, composing doors that exist (the one-member zoom door is unchanged without --members):
#   plan      the member spec (woof.hex.member_spec: the grammar of the row that declares members, which is the source
#             row, or a blend's inside or outside row) crossed with --lagged; every member's clock checked by the row's
#             own template (lagged_members.expand_lags) before any download or mesh; a refused member is missing at
#             "plan".  A row with no members takes plain numbers as generated stochastic identities on its one start.
#   decode    every start's fetch and decode (init-source --stop-after decode) beside the ONE mesh and static,
#             --init-jobs at a time;
#   init      each start on the mesh (init-source --from-decoded).  The first start builds the RRFS fork static and the
#             GSL drag statistics, which depend on the mesh and geography alone; every other start at the same valid
#             time reads that static (--static) and every member's forecast reads that drag file;
#   forecast  the global ensemble's group queue (run_forecasts, co-tenancy kind "vr-globe") over the cards
#             (--cards N: N card queues), each member's maps drawn hour by hour while it runs (first look); with a
#             queue-form run_forecasts a member starts as soon as its own start exists (prepare-ahead);
#   products  each member's full products pass on its views (refined-core, refined-context, global and any --region),
#             started as soon as its own forecast ends;
#   ensemble  ``products --ensemble`` once per view (mean, spread, min, max, exceedance probability, paintball,
#             postage stamps, PMM), into RUN/ensemble-products/<view>.
# RUN/ensemble.json (schema gpuwm-hex.zoom-ensemble/v1) is written after every stage; a member lost at any stage is
# listed in ``missing`` as the region door lists it ({key, stage, reason}) and the others go on; the door refuses only
# when every member is missing.

ZOOM_SCHEMA = "gpuwm-hex.zoom-ensemble/v1"
#: The co-tenancy kind of a variable-resolution globe (device_admission.VR_GLOBE_MESH_KIND, ask E2c's rows).  THE
#: BREAKAGE IT PREVENTS: named "global", a zoom globe read the quasi-uniform rows (3 members on a 32 GB card up to
#: 655,362 cells), priced from uniform whole runs, while a 92,818-cell 96 -> 3 km hrrrv5 member alone peaks 26,374 MiB
#: (RTX 5090, 10 Dec 2026).  With no row of this kind the table's limit is 1 member a card.
ZOOM_MESH_KIND = "vr-globe"
#: The views of a zoom globe's products, each of which gets its own ensemble maps.
ZOOM_VIEWS = ("refined-core", "refined-context", "global")
ZOOM_STAGES = ("decode", "init", "forecast", "products", "ensemble-products")
#: The ensemble words mesh-plan takes (add_ensemble_arguments), with their defaults: given without --members each
#: would be accepted and never read.
_ZOOM_SHAPING = (("--lagged", "lagged", None), ("--members-per-card", "members_per_card", "auto"),
                 ("--cards-per-member", "cards_per_member", "auto"), ("--init-jobs", "init_jobs", "auto"),
                 ("--stochastic", "stochastic", None), ("--sppt", "sppt", None), ("--skeb", "skeb", None),
                 ("--stochastic-seed", "stochastic_seed", None), ("--prepare-ahead", "prepare_ahead", None),
                 ("--ensemble-percentiles", "ensemble_percentiles", False),
                 ("--member-physics", "member_physics", None))


def drop_spent_halves(init_dir: Path) -> int:
    """Delete what the two halves of a finished blended start were made from (``inside/``, ``outside/``: downloads,
    intermediates, each half's own start); their receipts stay.  Bytes freed.

    THE BREAKAGE THIS PREVENTS (measured 16 Dec 2026, a 93,000-cell zoom): a start of 1.3 GB left 9 GB beside it, so
    sixteen members filled a machine's disk with files nothing reads again.  A region's members drop theirs already."""
    freed = 0
    if not (init_dir / "init.nc").is_file():
        return freed
    for half in ("inside", "outside"):
        for path in list((init_dir / half).rglob("*")):
            if path.is_file() and not path.is_symlink() and path.suffix not in (".json", ".log"):
                freed += path.stat().st_size if path.stat().st_nlink == 1 else 0
                path.unlink()
    return freed


class ZoomEnsembleRefusal(EnsembleDoorError):
    """The zoom-globe ensemble refuses, before any download or mesh where it can, and says why."""


class _Locked:
    """A status writer several preparation threads and card queues report to at once."""

    def __init__(self, inner, lock):
        self._inner, self._lock = inner, lock

    def __getattr__(self, name):
        method = getattr(self._inner, name)
        if not callable(method):
            return method

        def call(*args, **kwargs):
            with self._lock:
                return method(*args, **kwargs)
        return call


def zoom_ensemble_door(arguments: argparse.Namespace) -> "ZoomEnsemble | None":
    """The zoom-globe ensemble ``mesh-plan`` was asked for, or None (no ``--members``: the one-member door, unchanged).

    Refuses an ensemble word given without ``--members`` (accepted and never read), and ``--members`` on a road that
    runs no ensemble: a plan only, a limited-area mesh, a run without --generate --run."""
    if getattr(arguments, "roster", None) is not None:
        return _zoom_roster_door(arguments)
    if getattr(arguments, "members", None) is None:
        given = [flag for flag, dest, default in _ZOOM_SHAPING if getattr(arguments, dest, default) != default]
        if getattr(arguments, "prepare_only", False):
            given.append("--prepare-only")
        alone = [flag for flag, dest in (("--lattice", "lattice"), ("--no-products", "no_products"))
                 if getattr(arguments, dest, None)]
        if alone:
            raise ZoomEnsembleRefusal(f"{', '.join(alone)} belongs to a member roster (--roster ROSTER.json)")
        if given:
            raise ZoomEnsembleRefusal(
                f"{', '.join(given)} shape a zoom-globe ensemble and apply only with --members SPEC; one member's "
                "stochastic physics is given to its forecast (--sppt)")
        return None
    spec = arguments.members
    if not getattr(arguments, "global_mesh", False) or getattr(arguments, "plan_only", False):
        raise ZoomEnsembleRefusal(
            f"--members '{spec}' runs an ensemble on a zoom globe: give --global-mesh --generate --run --out-dir. "
            "--plan-only prices one member (drop --members); a limited-area region's ensemble is "
            "`woof hex regional --members`")
    if not getattr(arguments, "generate", False) or not getattr(arguments, "run", False):
        raise ZoomEnsembleRefusal(f"--members '{spec}' is a run: give --generate --run --out-dir (without them the "
                                  "door prices one member and stops)")
    if getattr(arguments, "member", None) is not None:
        raise ZoomEnsembleRefusal(f"--members '{spec}' excludes --member {arguments.member}: name the member in the "
                                  "spec, or drop --members to run one member")
    if getattr(arguments, "staged", None):
        raise ZoomEnsembleRefusal(f"--members '{spec}': --staged holds one start's files, and each member fetches "
                                  "its own; run the members without --staged")
    if getattr(arguments, "cards", None) is not None and int(arguments.cards) < 1:
        raise ZoomEnsembleRefusal(f"--cards is one or more cards, got {arguments.cards}")
    from .mesh_plan_door import samehost_cards
    if samehost_cards([str(item) for item in getattr(arguments, "forecast_arg", None) or ()]) is not None:
        raise ZoomEnsembleRefusal(
            f"--members '{spec}' with --samehost-devices: the ensemble places its members on cards "
            "itself; give --cards N (the cards the ensemble uses) and --cards-per-member M (cards one member spans)")
    for flag, dest in (("--members-per-card", "members_per_card"), ("--cards-per-member", "cards_per_member"),
                       ("--init-jobs", "init_jobs")):
        value = getattr(arguments, dest, "auto")
        if value in (None, "", "auto"):
            continue
        if not (str(value).strip().isdigit() and int(value) >= 1):
            raise ZoomEnsembleRefusal(f"{flag} is a positive integer or auto, got {value!r}")
    from .stochastic import object_options
    try:
        object_options(getattr(arguments, "stochastic", None))
    except ValueError as error:
        raise ZoomEnsembleRefusal(str(error)) from None
    if getattr(arguments, "member_physics", None) and getattr(arguments, "_member_physics_first", None) is None:
        if getattr(arguments, "physics_suite", None) or any(
                str(item).split("=", 1)[0] == "--physics-suite" for item in getattr(arguments, "forecast_arg", None) or ()):
            raise ZoomEnsembleRefusal("--member-physics names each member's suite, and --physics-suite names one for "
                                      "all; pass one")
        # The door's one-member checks (cycle admission, step) read the first suite; the others are priced beside it.
        first = str(arguments.member_physics).split(",")[0].rpartition("=")[2].strip()
        arguments.physics_suite = arguments._member_physics_first = first
    return ZoomEnsemble(arguments)


def _zoom_roster_door(arguments: argparse.Namespace) -> "ZoomEnsemble":
    """``--roster ROSTER.json`` (experimental, opt-in): the hex rows of a ``gpuwm.roster.v1`` roster as the members of
    one zoom-globe ensemble (woof.hex.zoom_roster).  The roster names the place, the core, the suite, the cycle and
    every member's start, perturbation, stochastic physics and hours; the door's own words for them are refused."""
    from .member_pool import MemberPoolError, lattice_for
    from .zoom_roster import RosterRefusal, apply_to_arguments, load

    try:
        doc = getattr(arguments, "_roster_doc", None) or load(arguments.roster)
        arguments._roster_doc = doc
        apply_to_arguments(doc, arguments)
        lattice = lattice_for(doc, getattr(arguments, "lattice", None),
                              needed=bool(getattr(arguments, "no_products", False)))
    except (RosterRefusal, MemberPoolError) as error:
        raise ZoomEnsembleRefusal(str(error)) from None
    named = f"--roster {arguments.roster}"
    if not getattr(arguments, "global_mesh", False) or getattr(arguments, "plan_only", False):
        raise ZoomEnsembleRefusal(f"{named} runs an ensemble on a zoom globe: give --global-mesh --generate --run "
                                  "--out-dir")
    if not getattr(arguments, "generate", False) or not getattr(arguments, "run", False):
        raise ZoomEnsembleRefusal(f"{named} is a run: give --generate --run --out-dir")
    if getattr(arguments, "staged", None):
        raise ZoomEnsembleRefusal(f"{named}: --staged holds one start's files, and each member fetches its own")
    if getattr(arguments, "cards", None) is not None and int(arguments.cards) < 1:
        raise ZoomEnsembleRefusal(f"--cards is one or more cards, got {arguments.cards}")
    from .mesh_plan_door import samehost_cards
    if samehost_cards([str(item) for item in getattr(arguments, "forecast_arg", None) or ()]) is not None:
        raise ZoomEnsembleRefusal(f"{named} with --samehost-devices: give --cards N and "
                                  "--cards-per-member M")
    for flag, dest in (("--members-per-card", "members_per_card"), ("--cards-per-member", "cards_per_member"),
                       ("--init-jobs", "init_jobs")):
        value = getattr(arguments, dest, "auto")
        if value not in (None, "", "auto") and not (str(value).strip().isdigit() and int(value) >= 1):
            raise ZoomEnsembleRefusal(f"{flag} is a positive integer or auto, got {value!r}")
    zoom = ZoomEnsemble(arguments)
    zoom.roster = doc
    zoom.lattice = lattice
    return zoom


def zoom_member_side(table: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """``(the row whose members --members names, the init-source word that selects one)`` for a zoom ensemble's
    source row: an ensemble row itself (``--member``); a blend's inside row when it declares members (``--member``),
    else its outside row (``--outside-member``); ``(row, None)`` for a row with no members anywhere, whose ensemble is
    generated stochastic identities on its one start."""
    if row.get("members"):
        return dict(row), "--member"
    if row.get("blend"):
        from .blend_start import BlendRefusal, blend_rows
        try:
            outside, inside = blend_rows(table, row)
        except BlendRefusal as error:
            raise ZoomEnsembleRefusal(str(error)) from None
        if inside.get("members"):
            return dict(inside), "--member"
        if outside.get("members"):
            return dict(outside), "--outside-member"
    return dict(row), None


def blend_outside_run(outside: Mapping[str, Any], inside_cycle: Any, lead: int, named: str | None,
                      number: int | None) -> dict[str, Any]:
    """The outside half's own run for a blended member whose inside half is ``inside_cycle`` at ``lead`` hours: the one
    ``--boundary-cycle`` names, else the inside's own hour where the outside source starts then, else its newest start
    before it.  Refused where the outside source posts no hour valid at the member's start."""
    from datetime import timedelta
    from .init_sources import Cycle, template_context
    from .regional_door import admit_boundary_cycle

    if named:
        when = Cycle.parse(named)
    else:
        posted = (outside.get("posting") or {}).get("cycle_hours") or range(24)
        when = next(Cycle(inside_cycle.when - timedelta(hours=back)) for back in range(25)
                    if back == 24 or (inside_cycle.when - timedelta(hours=back)).hour in posted)
    admit_boundary_cycle(outside, when)
    hours = int((inside_cycle.when + timedelta(hours=lead) - when.when).total_seconds() // 3600)
    if hours < 0:
        raise ZoomEnsembleRefusal(f"the outside run {when.when:%Y-%m-%dT%H} of {outside['id']} is later than the start")
    template_context(when, dict(outside), number, hours)
    return {"row": outside["id"], "cycle": when.when.strftime("%Y-%m-%dT%H"), "lead_hours": hours}


def init_source_words() -> set[str]:
    """Every option word this build's ``init-source`` takes."""
    from .cli import build_parser

    top = build_parser("init-source")
    sub = next(action for action in top._actions if isinstance(action, argparse._SubParsersAction))
    return {word for action in sub.choices["init-source"]._actions for word in action.option_strings}


class ZoomEnsemble:
    """One zoom-globe ensemble run: its plan, its member preparation beside the mesh, its forecasts, its maps."""

    def __init__(self, arguments: argparse.Namespace):
        self.arguments = arguments
        self.root = Path(arguments.out_dir).expanduser().absolute()
        self.lock = threading.RLock()
        self.members: list[dict[str, Any]] = []
        self.inputs: dict[str, dict[str, Any]] = {}
        self.missing: list[dict[str, Any]] = []
        self.stages: dict[str, Any] = {}
        self.shared: dict[str, Any] = {"producer_static": None, "gsl_drag_file": None, "from_start": None}
        self.products: dict[str, Any] = {"ensemble_manifest": None, "views": {}}
        self.static_ready = threading.Event()
        self.shared_ready = threading.Event()
        self.cancelled = threading.Event()
        self.running: set = set()
        self.pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.futures: list = []
        self.feed: "queue.Queue | None" = None
        self.info: dict[str, Any] = {}
        self.status: Any = None
        self.env: dict[str, str] = {}
        self.mesh_paths: dict[str, Any] = {}
        # A roster run (--roster, woof.hex.zoom_roster): the roster, the init words every start shares, and the members
        # whose start is derived from other starts (a perturbation), made once their starts exist.
        self.roster: dict[str, Any] | None = None
        self.lattice: Any = None        # the pool's grid (woof.hex.member_pool.Lattice); None: the roster names no box
        self.common: list[str] = []
        self.prefix: list[str] = []
        self.derived_done: set = set()
        self.pairs: list[dict[str, Any]] = []
        # Members with physics of their own (--member-physics, a roster row's physics): the init words of a suite's
        # start, the mesh-only files each suite's first start built, and each suite's (forecast plan, environment).
        self.init_words: Any = lambda suite: []
        self.sharing: dict[str, dict[str, Any]] = {}
        self.plans: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}

    # -- members with physics of their own --------------------------------------------------------------------------
    def suites(self) -> list[str]:
        """The members' suites in the order they first appear; empty when the ensemble runs one physics."""
        return list(dict.fromkeys(m["physics_suite"] for m in self.members
                                  if m.get("physics_suite") and not m.get("refused")))

    @staticmethod
    def _start_kind(member: Mapping[str, Any]) -> str:
        """The suite a member's start is built for, when members mix physics: the suite itself where its init has a
        producer or species of its own (hrrrv5), "" for MPAS-A's suites, which read one start."""
        from .physics_default import init_flags

        suite = member.get("physics_suite")
        return str(suite) if suite and init_flags([f"--physics-suite={suite}"]) else ""

    def _common_for(self, item: Mapping[str, Any]) -> list[str]:
        """The init words every start shares, with the suite words of this start's own physics when members mix it."""
        common = list(self.common)
        if not self.suites():
            return common
        for word in ("--physics-suite", "--geog"):
            while word in common:
                at = common.index(word)
                del common[at:at + 2]
        return [*common, *(str(a) for a in self.init_words(item.get("physics") or ""))]

    def _sharing(self, item: Mapping[str, Any]) -> tuple[bool, dict[str, Any], threading.Event]:
        """Whether this start is the first of its physics, with the mesh-only files that first start builds and the
        event set once it has: a producer's fork static fits the starts of its own suite alone."""
        kind = item.get("physics") or ""
        first = next(i for i in self.inputs.values() if (i.get("physics") or "") == kind)
        if first is next(iter(self.inputs.values())):
            return first["id"] == item["id"], self.shared, self.shared_ready
        with self.lock:
            own = self.sharing.setdefault(kind, {"shared": {"producer_static": None, "gsl_drag_file": None,
                                                            "from_start": None}, "ready": threading.Event()})
        return first["id"] == item["id"], own["shared"], own["ready"]

    # -- the plan -------------------------------------------------------------------------------------------------
    def plan(self, table: Mapping[str, Any], row: Mapping[str, Any], issued, lead: int) -> list[dict[str, Any]]:
        """Every member's key, row, member, clock and start folder, before any download or mesh."""
        from .init_sources import Cycle, InitSourceRefusal, resolve_source
        from .lagged_members import expand_lags, forecast_window, parse_lags
        from .member_spec import MemberRef, parse_member_spec, with_lags

        if self.roster is not None:
            return self.plan_roster(table)
        arguments = self.arguments
        spec = str(arguments.members)
        start, word = zoom_member_side(table, row)
        if row.get("blend") and word is not None and "--outside-member" not in init_source_words():
            raise ZoomEnsembleRefusal(
                f"--members '{spec}' through the blend {row['id']}: this build's init-source starts a blend from no "
                f"ensemble member (blend_start refuses --member and has no --outside-member), so every member would "
                f"be refused at its init")
        if word == "--outside-member" and getattr(arguments, "outside_member", None) is not None:
            raise ZoomEnsembleRefusal(
                f"--outside-member {arguments.outside_member} with --members '{spec}': the members are {start['id']}'s "
                "(the blend's outside row); name them in --members")
        admit = halves = None
        if row.get("blend"):
            # Each member through the blend is admitted as the one-member door admits it (blend_start.blend_members:
            # the half that has members takes the member, an ensemble half without one is refused), before the mesh.
            from . import blend_start
            admit = getattr(blend_start, "blend_members", None)
            halves = blend_start.blend_rows(table, row)
        try:
            lags = parse_lags(arguments.lagged)
            if word is None:
                # A row with no members: plain numbers are generated stochastic identities on its one start.
                refs = with_lags([MemberRef(row=row["id"], number=None, tag=f"mem{number:03d}")
                                  for number in parse_members(spec)], lags)
            else:
                refs = with_lags(parse_member_spec(spec, start, dict(table)), lags)
        except (InitSourceRefusal, EnsembleDoorError) as error:
            raise ZoomEnsembleRefusal(str(error)) from None
        hours = float(arguments.hours)
        members = []
        for ref in refs:
            own = ref.row == start["id"] or (word is None and ref.row == row["id"])
            member: dict[str, Any] = {"key": ref.key, "run_id": ref.key, "member": ref.number if own else None,
                                      "member_tag": ref.tag, "lag_hours": int(ref.lag_hours),
                                      "word": word if own and ref.number is not None else None}
            try:
                init_row = dict(row) if own else resolve_source(dict(table), ref.row)
                # Through a blend the start hour and the lags are the inside source's (HRRR starts every hour); the
                # outside source starts from a run of its own (blend_outside_run below), as in the one-member door.
                # THE BREAKAGE THIS PREVENTS: read against the outside source, --source hrrr-gfs --cycle 15 UTC
                # --members 1-3 was refused whole ("lag 0 selects an unpublished cycle") at 20 of the day's 24 hours,
                # while the same single forecast was accepted, and --lagged 0,3 lost the members 3 hours back.
                blended = own and halves is not None
                clock = halves[1] if blended else (start if word is not None else row) if own else init_row
                number = None if blended and word == "--outside-member" else member["member"]
                provenance = expand_lags(clock, issued, [number], [member["lag_hours"]], int(lead))[0]
                provenance["source_member"] = member["member"]
                if own and admit is not None:
                    import copy as _copy
                    asked = _copy.copy(arguments)
                    if member["word"] == "--member":
                        asked.member = member["member"]
                    elif member["word"] == "--outside-member":
                        asked.outside_member = member["member"]
                    admit(row, halves[1], halves[0], asked)
                if blended:
                    member["outside"] = blend_outside_run(
                        halves[0], Cycle.parse(provenance["source_cycle"]), int(provenance["lead_hours"]),
                        getattr(arguments, "boundary_cycle", None), member["member"] if word == "--outside-member"
                        else getattr(arguments, "outside_member", None))
                    if (not getattr(arguments, "boundary_cycle", None)
                            and Cycle.parse(member["outside"]["cycle"]) != Cycle.parse(provenance["source_cycle"])):
                        member["boundary_cycle"] = member["outside"]["cycle"]
            except (InitSourceRefusal, MpasPortError) as error:
                member.update(row=ref.row, refused=str(error))
                members.append(member)
                continue
            provenance["source"] = init_row["id"]
            provenance["member_tag"] = ref.tag
            if word is None and own:
                provenance["generated_member"] = int(ref.tag[3:])
            cycle = Cycle.parse(provenance["source_cycle"]).when.strftime("%Y-%m-%dT%H")
            member.update(row=init_row["id"], source_cycle=cycle, lead_hours=int(provenance["lead_hours"]),
                          valid_time=provenance["valid_time"], provenance=provenance,
                          init_source=f"{init_row['id']} {cycle}" + (f" f{provenance['lead_hours']:03d}"
                                                                    if provenance["lead_hours"] else "")
                          + (f" {ref.tag}" if member["member"] is not None else ""),
                          **forecast_window(provenance, hours))
            members.append(member)
        planned = [m for m in members if not m.get("refused")]
        if not planned:
            raise ZoomEnsembleRefusal(f"every member of --members '{spec}' was refused: "
                                      + "; ".join(f"{m['key']}: {m['refused']}" for m in members[:6]))
        if getattr(arguments, "member_physics", None):
            from .regional_ensemble import member_physics
            dealt = member_physics(arguments.member_physics, [m["key"] for m in members], ZoomEnsembleRefusal)
            for member in members:
                member["physics_suite"] = dealt[member["key"]]
        # One start per distinct source input: generated identities on one start share it.
        for member in planned:
            ident = (member["row"], member["source_cycle"], member["lead_hours"], member["member"], member["word"])
            kind = self._start_kind(member)
            name = (f"{member['row']}-{member['source_cycle']}-f{member['lead_hours']:03d}"
                    + (f"-{member['member_tag']}" if member["member"] is not None else "")
                    + (f"-outside{member['boundary_cycle']}" if member.get("boundary_cycle") else "")
                    + (f"-{kind}" if kind else ""))
            item = self.inputs.setdefault(name, {"id": name, "ident": ident, "members": [], "seconds": {},
                                                 "start_time": member["start_time"], "physics": kind or None,
                                                 "boundary_cycle": member.get("boundary_cycle")})
            item["members"].append(member["key"])
            member["input"] = name
        for item in self.inputs.values():
            folder = (self.root / "members" / item["members"][0] if len(item["members"]) == 1
                      else self.root / "inits" / item["id"])
            item["init_dir"] = str(folder / "init")
            item["logs"] = str(folder / "logs")
            for member in planned:
                if member["input"] == item["id"]:
                    member["init_dir"] = item["init_dir"]
                    member["init"] = str(folder / "init" / "init.nc")
        # Repeated input: identical forecasts unless each member is perturbed (validate_member_bindings' rule).
        from .stochastic import object_options
        options = object_options(getattr(arguments, "stochastic", None))
        perturbed = bool(options.get("sppt", len(planned) > 1) or options.get("skeb", len(planned) > 1))
        forecasts = {(m["input"], m.get("physics_suite")) for m in planned}     # one start with one physics is one forecast
        if not perturbed and len(forecasts) < len(planned):
            raise ZoomEnsembleRefusal(
                "repeated source input needs independent SPPT/SKEB members; with --stochastic turning both off, "
                "members on one start would repeat one forecast and understate spread")
        self.members = members
        for member in members:
            if member.get("refused"):
                self.lose(member["key"], "plan", member["refused"])
        self.info.update(source=row["id"], label=row.get("label"), spec=spec, lagged=arguments.lagged,
                         member_word=word, members_row=start["id"], cycle=arguments.cycle, lead_hours=int(lead),
                         hours=hours)
        print(f"zoom ensemble: {len(planned)} member(s) of {row['id']} on {len(self.inputs)} start(s)"
              + (f"; refused {', '.join(m['key'] for m in members if m.get('refused'))}"
                 if len(planned) < len(members) else ""), flush=True)
        return members

    # -- a roster's plan (--roster) ------------------------------------------------------------------------------
    def plan_roster(self, table: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Every hex row of the roster as a member, its start (one per distinct source input), and for a perturbed
        row the donor member and donor mean it is made from; refused rows are missing at "plan"."""
        from .zoom_roster import plan_rows

        doc = self.roster
        members = plan_rows(doc, table)
        planned = [m for m in members if not m.get("refused")]
        if not planned:
            raise ZoomEnsembleRefusal("every hex row of the roster was refused: "
                                      + "; ".join(f"{m['key']}: {m['refused']}" for m in members[:6]))

        def item_for(name: str, ident: tuple, start_time: str, role: str, boundary: str | None, folder: Path,
                     physics: str = ""):
            item = self.inputs.setdefault(name, {"id": name, "ident": ident, "members": [], "derived": [],
                                                 "seconds": {}, "start_time": start_time, "role": role,
                                                 "boundary_cycle": boundary, "physics": physics or None})
            item["init_dir"] = str(folder / "init")
            item["logs"] = str(folder / "logs")
            return item

        for member in planned:
            boundary = member.get("boundary_cycle")
            ident = (member["row"], member["source_cycle"], member["lead_hours"], member["member"], member["word"])
            name = (f"{member['row']}-{member['source_cycle']}-f{member['lead_hours']:03d}"
                    + (f"-{member['word'].strip('-')}{member['member']}" if member["member"] is not None else "")
                    + (f"-outside{boundary}" if boundary else ""))
            kind = self._start_kind(member)
            name += f"-{kind}" if kind else ""
            item = item_for(name, ident, member["start_time"], "start", boundary, self.root / "inits" / name, kind)
            perturbation = member.get("perturbation")
            member["input"] = name
            if perturbation is None:
                item["members"].append(member["key"])
                member["init_dir"] = item["init_dir"]
                member["init"] = str(Path(item["init_dir"]) / "init.nc")
                continue
            item["derived"].append(member["key"])
            member["base_input"] = name
            folder = self.root / "members" / member["key"] / "init"
            member["init_dir"] = str(folder)
            member["init"] = str(folder / "init.nc")
            if perturbation["kind"] != "anomaly":
                continue
            donor = perturbation["row"]
            tag = (f"m{perturbation['member']:02d}" if perturbation["member"] is not None
                   else f"eof{perturbation['pattern']}")
            # The anomaly is added level for level, so the donors are put on the levels of the member's own physics.
            stem = (f"donor-{donor}-{perturbation['cycle']}-f{perturbation['lead_hours']:03d}"
                    + (f"-{kind}" if kind else ""))
            first, last = perturbation["members"]
            member_item = item_for(f"{stem}-{tag}", (donor, perturbation["cycle"], perturbation["lead_hours"],
                                                     perturbation["member"], "--member"),
                                   member["start_time"], "donor", None, self.root / "donors" / f"{stem}-{tag}", kind)
            member_item["pattern"] = perturbation["pattern"]
            member_item["perturbation"] = perturbation
            member_item["derived"].append(member["key"])
            mean_item = item_for(f"{stem}-mean", (donor, perturbation["cycle"], perturbation["lead_hours"], first,
                                                  "--member"),
                                 member["start_time"], "donor-mean", None, self.root / "donors" / f"{stem}-mean", kind)
            mean_item["mean_of"] = list(range(int(first), int(last) + 1))
            mean_item["derived"].append(member["key"])
            member["donor_input"], member["mean_input"] = member_item["id"], mean_item["id"]
        # A pair: one centre, one donor member and mean, one scale, opposite signs.
        anomaly = [m for m in planned if (m.get("perturbation") or {}).get("kind") == "anomaly"]
        for plus in anomaly:
            for minus in anomaly:
                p, q = plus["perturbation"], minus["perturbation"]
                if (p["sign"] == 1 and q["sign"] == -1 and plus["base_input"] == minus["base_input"]
                        and plus["donor_input"] == minus["donor_input"] and p["scale"] == q["scale"]):
                    self.pairs.append({"plus": plus["key"], "minus": minus["key"], "checked": None})
        self.members = members
        for member in members:
            if member.get("refused"):
                self.lose(member["key"], "plan", member["refused"])
            self._write_member_record(member)
        self.info.update(source=(doc.get("centre") or {}).get("hex", {}).get("source"), label=doc.get("roster"),
                         spec=f"roster {doc.get('roster')}", roster={"name": doc.get("roster"), "cycle": doc["cycle"],
                         "schema": doc.get("schema"), "rows": [r.get("id") for r in doc["rows"]],
                         "hex_rows": [m["key"] for m in members],
                         "other_engines": [r.get("id") for r in doc["rows"] if r.get("engine") != "hex"]},
                         cycle=doc["cycle"], lead_hours=0, hours=float(getattr(self.arguments, "hours", 0)))
        print(f"zoom roster: {len(planned)} hex member(s) of {doc.get('roster')} on "
              f"{sum(1 for i in self.inputs.values() if i['role'] == 'start')} start(s) and "
              f"{sum(1 for i in self.inputs.values() if i['role'] != 'start')} donor start(s)"
              + (f"; refused {', '.join(m['key'] for m in members if m.get('refused'))}"
                 if len(planned) < len(members) else ""), flush=True)
        return members

    def _write_member_record(self, member: Mapping[str, Any]) -> None:
        if self.roster is None:
            return
        from .member_pool import write_record
        # A member that ran is filed "succeeded" once its hours are in its pool, not when its forecast ends.
        waits = member.get("outcome") == "ran" and self.lattice is not None and not member.get("pool")
        write_record(self.roster, {**member, "outcome": None} if waits else member,
                     self.root / "members" / member["key"])

    def _item_argv(self, item: dict[str, Any]) -> list[str]:
        row, cycle, lead, number, word = item["ident"]
        common = self._common_for(item)
        if self.roster is not None and "--boundary-cycle" in common:
            # Each roster start names its own outside run.
            at = common.index("--boundary-cycle")
            del common[at:at + 2]
        return [*self.prefix, "init-source", "--source", row, "--cycle", cycle,
                *(["--lead-hours", str(lead)] if lead else []), "--out-dir", item["init_dir"], *common,
                *([word, str(number)] if word and number is not None else []),
                *(["--boundary-cycle", item["boundary_cycle"]] if item.get("boundary_cycle") else [])]

    def _derive_ready(self) -> None:
        """Make every derived start whose inputs are all prepared (called as each input finishes)."""
        if self.roster is None:
            return
        while True:
            with self.lock:
                todo = None
                for member in self.members:
                    if not member.get("init_dir") or member["key"] in self.derived_done or member.get("refused"):
                        continue
                    if member.get("perturbation") is None:
                        continue
                    needed = [member["base_input"], member.get("donor_input"), member.get("mean_input")]
                    states = [self.inputs[name].get("outcome") for name in needed if name]
                    if any(state is None for state in states):
                        continue
                    self.derived_done.add(member["key"])
                    todo = (member, needed, states)
                    break
            if todo is None:
                return
            member, needed, states = todo
            if any(state != "prepared" for state in states):
                bad = [name for name, state in zip([n for n in needed if n], states) if state != "prepared"]
                self.lose(member["key"], "init", f"its start is made from {', '.join(bad)}, which did not prepare")
                self._write_member_record(member)
                self._feed_pair(member)
                continue
            self._derive(member)

    def _derive(self, member: dict[str, Any]) -> None:
        from .zoom_roster import anomaly_start, lower_boundary_start

        perturbation = member["perturbation"]
        centre = Path(self.inputs[member["base_input"]]["init_dir"]) / "init.nc"
        out = Path(member["init"])
        began = time.monotonic()
        try:
            if perturbation["kind"] == "anomaly":
                donor = self.inputs[member["donor_input"]]
                if donor.get("chosen"):
                    perturbation["chosen"] = donor["chosen"]
                    perturbation["member"] = donor["chosen"]["member"]
                receipt = anomaly_start(centre, Path(donor["init_dir"]) / "init.nc",
                                        Path(self.inputs[member["mean_input"]]["init_dir"]) / "init.nc", out,
                                        sign=perturbation["sign"], scale=perturbation["scale"])
            else:
                receipt = lower_boundary_start(centre, out, soil_moisture_scale=perturbation["soil_moisture_scale"],
                                               sst_offset_k=perturbation["sst_offset_k"])
        except Exception as error:
            receipt = {"outcome": "refused", "refusals": [f"{type(error).__name__}: {error}"]}
        receipt["seconds"] = round(time.monotonic() - began, 1)
        member["perturbation_receipt"] = receipt
        member.setdefault("stages", {})["derive"] = receipt["seconds"]
        if receipt.get("outcome") != "made":
            self.lose(member["key"], "init", "the perturbed start was refused: " + "; ".join(receipt["refusals"]))
        else:
            # Its own init receipt: the forecast's provenance names the start it was made from.
            (out.parent / "roster-start.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n",
                                                          encoding="utf-8")
        self._write_member_record(member)
        self._feed_pair(member)
        self.save()

    def _lost(self, key: str) -> bool:
        return any(m["key"] == key for m in self.missing)

    def _ready(self, members: Sequence[dict[str, Any]]) -> None:
        """Derived members whose start is made (and checked): on the forecast queue now, or when run() opens it."""
        with self.lock:
            for item in members:
                if self._lost(item["key"]):
                    continue
                item["derived_ready"] = True
                if self.feed is not None and not item.get("fed"):
                    item["fed"] = True
                    self.feed.put(item)

    def _feed_pair(self, member: dict[str, Any]) -> None:
        """A derived member goes to the forecast queue once made; a pair's members once both are made and the pair
        passes its check (zoom_roster.pair_check), else both are missing."""
        from .zoom_roster import pair_check

        pair = next((p for p in self.pairs if member["key"] in (p["plus"], p["minus"])), None)
        if pair is None:
            self._ready([member])
            return
        with self.lock:
            plus, minus = self.member(pair["plus"]), self.member(pair["minus"])
            done = all(m["key"] in self.derived_done and ("perturbation_receipt" in m or self._lost(m["key"]))
                       for m in (plus, minus))
            if not done or pair["checked"] is not None:
                return
            pair["checked"] = "checking"
        if self._lost(plus["key"]) or self._lost(minus["key"]):
            # One member alone would move the ensemble's mean off the centre: the pair goes together.
            gone = plus if self._lost(plus["key"]) else minus
            other = minus if gone is plus else plus
            pair["checked"] = {"outcome": f"{gone['key']} missing", "refusals": [f"{gone['key']} is missing"]}
            if not self._lost(other["key"]):
                self.lose(other["key"], "init", f"its pair member {gone['key']} is missing; one member of a pair "
                                                "alone moves the ensemble mean off the centre")
                self._write_member_record(other)
            return
        centre = Path(self.inputs[plus["base_input"]]["init_dir"]) / "init.nc"
        try:
            check = pair_check(centre, Path(plus["init"]), Path(minus["init"]), plus["perturbation_receipt"],
                               minus["perturbation_receipt"])
        except Exception as error:
            check = {"refusals": [f"{type(error).__name__}: {error}"]}
        pair["checked"] = check
        for item in (plus, minus):
            item["perturbation_receipt"]["pair"] = {"with": minus["key"] if item is plus else plus["key"], **check}
            self._write_member_record(item)
        if check["refusals"]:
            for item in (plus, minus):
                self.lose(item["key"], "init", "the pair was refused: " + "; ".join(check["refusals"]))
            return
        self._ready([plus, minus])

    def _prepare_mean(self, item: dict[str, Any], attempt: int) -> tuple[str, str] | None:
        """The donor mean's decode: every perturbed member's decode, then their mean on the donor's own grid, written
        as this start's decode (its receipt names the members it is the mean of)."""
        from .zoom_roster import mean_intermediate

        logs = Path(item["logs"])
        suffix = "" if attempt == 1 else f"-try{attempt}"
        row, cycle, lead, first, word = item["ident"]
        decodes = Path(item["init_dir"]).parent / "decodes"
        results: dict[int, Any] = {}

        def one(number: int):
            folder = decodes / f"m{number:02d}"
            argv = self._item_argv({**item, "ident": (row, cycle, lead, number, word), "init_dir": str(folder)})
            return number, self._stage([*argv, "--stop-after", "decode"], f"init-source-decode-m{number:02d}{suffix}",
                                       logs)

        jobs = max(1, min(8, len(item["mean_of"])))
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="zoom-mean") as pool:
            for number, result in pool.map(one, item["mean_of"]):
                results[number] = result
        failed = [n for n, r in results.items() if r["returncode"]]
        if failed:
            return "decode", f"the donor mean's member decodes failed: {failed[:6]}"
        receipts = {n: json.loads((decodes / f"m{n:02d}" / "init-source-receipt.json").read_text(encoding="utf-8"))
                    for n in results}
        mets = [Path(receipts[n]["decode"]["met"]) for n in sorted(results)]
        folder = Path(item["init_dir"])
        folder.mkdir(parents=True, exist_ok=True)
        made = mean_intermediate(mets, folder / Path(mets[0]).name)
        receipt = dict(receipts[first])
        receipt["decode"] = {**receipt["decode"], "met": made["met"], "met_sha256": made["met_sha256"],
                             "met_bytes": Path(made["met"]).stat().st_size}
        receipt["pseudo_member"] = {"kind": "donor-mean", "of": sorted(results), "fields": made["fields"],
                                    "about": "the mean of the members' decoded files on the donor's own grid; the "
                                             f"--member {first} words only key this decode"}
        (folder / "init-source-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                                         encoding="utf-8")
        item["seconds"]["decode"] = round(sum(r["wall_seconds"] for r in results.values()), 1)
        item["mean"] = {"of": sorted(results), "fields": made["fields"], "met_sha256": made["met_sha256"]}
        # The first member's decode stays (its receipt's products are the init's); the others' files go.
        for number in sorted(results)[1:]:
            shutil.rmtree(decodes / f"m{number:02d}", ignore_errors=True)
        return None

    # -- the record ---------------------------------------------------------------------------------------------
    def member(self, key: str) -> dict[str, Any]:
        return next(m for m in self.members if m["key"] == key)

    def lose(self, key: str, stage: str, reason: str) -> None:
        with self.lock:
            member = self.member(key)
            member["outcome"] = "missing"
            self.missing = [m for m in self.missing if m["key"] != key]
            self.missing.append({"key": key, "stage": stage, "reason": str(reason)[:600]})

    def alive(self) -> list[dict[str, Any]]:
        lost = {m["key"] for m in self.missing if m["stage"] not in ("products", "pool")}
        return [m for m in self.members if m["key"] not in lost]

    def record(self) -> dict[str, Any]:
        keep = ("key", "run_id", "row", "member", "member_tag", "source_cycle", "lead_hours", "lag_hours", "valid_time",
                "start_time", "hours", "history_from_minutes", "provenance", "init_source", "input", "init_dir", "init",
                "forecast", "products", "stochastic", "group", "card", "stages", "outcome", "roster_row",
                "perturbation", "perturbation_receipt", "outside", "keep_for_lag", "pool", "hour_48_written")
        rows = []
        for member in self.members:
            row = {key: member.get(key) for key in keep}
            if member.get("physics_suite"):
                row["physics_suite"] = member["physics_suite"]
            # A roster's record is read while it runs: a member not lost and not over is never called missing in it.
            row["outcome"] = member.get("outcome") or ("missing" if self.roster is None else "preparing")
            row["stages"] = dict(member.get("stages") or {})
            rows.append(row)
        if self.roster is not None:
            for row in rows:
                if row.get("perturbation_receipt"):
                    row["perturbation_receipt"] = {k: v for k, v in row["perturbation_receipt"].items()
                                                   if k not in ("anomaly_sha256",)}
        return {"schema": ZOOM_SCHEMA, **self.info, "members": rows, "missing": list(self.missing),
                **({"pairs": [dict(p) for p in self.pairs]} if self.roster is not None else {}),
                "stages": dict(self.stages), "shared": dict(self.shared),
                **({"shared_by_physics": {kind: dict(own["shared"]) for kind, own in self.sharing.items()}}
                   if self.sharing else {}), "products": dict(self.products),
                "starts": [{k: v for k, v in item.items() if k not in ("ident", "argv")}
                           for item in self.inputs.values()]}

    def save(self) -> Path:
        with self.lock:
            path = self.root / "ensemble.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_name("ensemble.json.tmp")
            pending.write_text(json.dumps(self.record(), indent=2, default=str) + "\n", encoding="utf-8")
            pending.replace(path)
            return path

    # -- decode beside the mesh, then init ------------------------------------------------------------------------
    def start(self, prefix: Sequence[Any], common: Sequence[Any], env: Mapping[str, str]) -> "ZoomEnsemble":
        """Start every start's fetch and decode now (beside the mesh and static), each followed by its init once the
        static exists (:meth:`static_built`).  ``common``: the init-source words every start shares."""
        from .run_status import StatusWriter

        self.env = dict(env)
        self.status = _Locked(StatusWriter(self.root, "zoom-ensemble", stages=ZOOM_STAGES, row=self.info.get("source")),
                              self.lock)
        self.prefix, self.common = [str(a) for a in prefix], [str(a) for a in common]
        for item in self.inputs.values():
            self._sharing(item)
            row, cycle, lead, number, word = item["ident"]
            if self.roster is not None:
                item["argv"] = self._item_argv(item)
                continue
            item["argv"] = [*[str(a) for a in prefix], "init-source", "--source", row, "--cycle", cycle,
                            *(["--lead-hours", str(lead)] if lead else []), "--out-dir", item["init_dir"],
                            *self._common_for(item), *([word, str(number)] if word and number is not None else [])]
        cells = int(self.info.get("predicted_cells") or 0)
        sizing = {"mesh": {"cells": cells}, "vertical": {"n_vert_levels": int(self.info.get("levels") or 55)}}
        import inspect
        if "reserve_bytes" in inspect.signature(init_jobs).parameters:
            # The starts are built while forecasts run beside them: one forecast process per card queue is held back
            # from --init-jobs auto (member_host_bytes on the route the members run).
            queues = int(self.info.get("cards") or 1) // max(1, int(self.info.get("cards_per_member") or 1))
            route = str(self.info.get("route") or "mpas")
            reserve = (HOST_BYTES_FLOOR + cells * HOST_BYTES_PER_CELL.get(route, HOST_BYTES_PER_CELL["mpas"])) * max(
                1, queues)
            jobs = init_jobs(getattr(self.arguments, "init_jobs", "auto"), sizing, len(self.inputs),
                             reserve_bytes=reserve)
        else:
            jobs = init_jobs(getattr(self.arguments, "init_jobs", "auto"), sizing, len(self.inputs))
        self.stages["prepare"] = {"jobs": jobs, "starts": len(self.inputs)}
        self.status.stage("decode", step_count=len(self.inputs))
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="zoom-prep")
        self.futures = [self.pool.submit(self._prepare, item) for item in self.inputs.values()]
        self.save()
        return self

    def static_built(self, grid: Path, static: Path, vertical: Path) -> None:
        """The mesh and static exist: the starts may be put on the mesh."""
        self.mesh_paths = {"grid": Path(grid), "static": Path(static), "vertical": Path(vertical)}
        self.static_ready.set()

    def cancel(self) -> None:
        """The door failed before the members needed their starts: stop every preparation."""
        self.cancelled.set()
        self.static_ready.set()
        self.shared_ready.set()
        with self.lock:
            stages = list(self.running)
            for own in self.sharing.values():
                own["ready"].set()
        for stage in stages:
            stage.cancel()
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)

    def _stage(self, argv: list[str], name: str, folder: Path, reap_after: threading.Event | None = None):
        """One init-source process; a decode is reaped only once the static exists, so the foreground mesh and static
        stages' own CPU counts never take a member's decode (card_fit.BackgroundStage)."""
        from .card_fit import start_stage

        stage = start_stage(argv, name=name, directory=folder, env=self.env)
        with self.lock:
            self.running.add(stage)
        try:
            stage._watcher.join()
            if reap_after is not None:
                reap_after.wait()
            return stage.finish()
        finally:
            with self.lock:
                self.running.discard(stage)

    def _prepare(self, item: dict[str, Any]) -> None:
        first, _, shared_ready = self._sharing(item)
        stage, reason = "decode", "not started"
        try:
            for attempt in range(1, 2 + MEMBER_RETRIES):
                if self.cancelled.is_set():
                    return
                if attempt > 1:
                    shutil.rmtree(item["init_dir"], ignore_errors=True)
                failed = self._prepare_once(item, first, attempt)
                if failed is None:
                    if self.cancelled.is_set():
                        return
                    if self.roster is not None:
                        item["spent_bytes"] = drop_spent_halves(Path(item["init_dir"]))
                    with self.lock:
                        item["outcome"] = "prepared"
                        for key in item["members"]:
                            self.member(key).setdefault("stages", {}).update(
                                decode=item["seconds"].get("decode"), init=item["seconds"].get("init"))
                            if self.feed is not None:
                                self.feed.put(self.member(key))
                    return
                stage, reason = failed
                item.setdefault("retried", []).append({"attempt": attempt, "stage": stage, "reason": reason})
                self.status.note(f"{item['id']} {stage} failed (attempt {attempt} of {1 + MEMBER_RETRIES}): {reason}")
            for key in item["members"]:
                self.lose(key, stage, reason)
            item["outcome"] = "missing"
        except BaseException as error:  # a preparation thread never dies silently: its members are missing
            for key in item["members"]:
                self.lose(key, "init", f"{type(error).__name__}: {error}")
            item["outcome"] = "missing"
        finally:
            if first:
                shared_ready.set()
            try:
                self._derive_ready()
            except BaseException as error:  # a derive never takes the preparation thread down silently
                self.status.note(f"derived starts after {item['id']}: {type(error).__name__}: {error}")
            with self.lock:
                done = sum(1 for other in self.inputs.values() if other.get("outcome"))
            if self.status is not None:
                self.status.step(done, note=f"{item['id']} {item.get('outcome')}")
            self.save()

    def _prepare_once(self, item: dict[str, Any], first: bool, attempt: int) -> tuple[str, str] | None:
        logs = Path(item["logs"])
        suffix = "" if attempt == 1 else f"-try{attempt}"
        if item.get("pattern") and item["ident"][3] is None:
            # A donor member named by its pattern (eofK): woof's shared selector chooses it now.
            from .zoom_roster import choose_member
            try:
                chosen = choose_member(self.roster, item["perturbation"], self.root / "donors")
            except Exception as error:
                return "decode", f"the donor member of pattern {item['pattern']} was not chosen: {error}"
            row, cycle, lead, _, word = item["ident"]
            item["ident"] = (row, cycle, lead, int(chosen["member"]), word)
            item["chosen"] = chosen
            item["argv"] = self._item_argv(item)
        if item.get("role") == "donor-mean":
            failed = self._prepare_mean(item, attempt)
            if failed is not None:
                return failed
            decoded = {"returncode": 0}
        else:
            decoded = self._stage([*item["argv"], "--stop-after", "decode"], f"init-source-decode{suffix}", logs,
                                  reap_after=self.static_ready)
            item["seconds"]["decode"] = decoded["wall_seconds"]
        if self.cancelled.is_set():
            return None
        if decoded["returncode"]:
            return "decode", _log_reason(decoded["log"]) or f"init-source-decode exited {decoded['returncode']}"
        self.static_ready.wait()
        _, files, shared_ready = self._sharing(item)
        if not first:
            shared_ready.wait()
        if self.cancelled.is_set():
            return None
        static = self.mesh_paths["static"]
        shared = files.get("producer_static")
        if shared and item["start_time"] == files.get("start_time"):
            static = Path(shared)
        built = self._stage([*item["argv"], "--from-decoded", "--grid", str(self.mesh_paths["grid"]),
                             "--static", str(static), "--vertical-spec", str(self.mesh_paths["vertical"])],
                            f"init-source{suffix}", logs)
        item["seconds"]["init"] = built["wall_seconds"]
        item["static"] = str(static)
        if built["returncode"] or not Path(item["init_dir"], "init.nc").is_file():
            return "init", _log_reason(built["log"]) or f"init-source exited {built['returncode']}"
        if first:
            # The mesh-only files the first start's producer built: the fork static (RRFS producer suites) and the
            # GSL drag statistics, read by every other start and every member's forecast.
            folder = Path(item["init_dir"])
            statics = sorted(folder.glob("*.rrfs-static.nc"))
            drag = folder / "ugwp_oro_data.nc"
            with self.lock:
                files.update(from_start=item["id"], start_time=item["start_time"],
                             producer_static=str(statics[0]) if len(statics) == 1 else None,
                             gsl_drag_file=str(drag) if drag.is_file() else None)
        return None

    def wait_prepared(self) -> None:
        for future in self.futures:
            future.result()
        if self.pool is not None:
            self.pool.shutdown(wait=True)

    # -- the forecasts, the members' maps and the ensemble maps -------------------------------------------------------
    def run(self, value: dict[str, Any]) -> dict[str, Any]:
        """Forecast every prepared member through the group queue, draw each member's views as its forecast ends, then
        the ensemble maps of every view.  ``value``: the run_forecasts value (paths, forecast command, mesh,
        vertical, source, cycle, row)."""
        import copy as _copy
        import inspect

        arguments = self.arguments
        if getattr(arguments, "prepare_only", False):
            # --prepare-only: every start (and a roster's derived starts with their checks) is made on this host's
            # cores and the door stops before it asks for a card; the record names each start and its seconds.
            self.wait_prepared()
            self.stages["prepare_only"] = True
            made = [m["key"] for m in self.members if not m.get("refused") and m["key"] not in
                    {x["key"] for x in self.missing}]
            for member in self.members:
                if member["key"] in made:
                    member["outcome"] = "prepared"
                    self._write_member_record(member)
            self.save()
            line = (f"{len(made)} of {len(self.members)} members have their start (--prepare-only: no forecast)"
                    + (f"; missing {', '.join(m['key'] + ' (' + m['stage'] + ')' for m in self.missing)}"
                       if self.missing else ""))
            self.status.done(line)
            print(f"zoom ensemble: {line}; record {self.root / 'ensemble.json'}", flush=True)
            return {"record": str(self.root / "ensemble.json"), "members": len(self.members), "prepared": made,
                    "missing": list(self.missing), "prepare_only": True}
        args = _copy.copy(arguments)
        cards = getattr(arguments, "cards", None)
        args.devices = ",".join(str(index) for index in range(int(cards))) if cards else None
        args.cards_per_member = str(self.info.get("cards_per_member") or 1)
        status = self.status
        planned = [m for m in self.members if not m.get("refused")]
        for member in planned:
            member["ordered_members"] = len(self.members)       # sizes its random physics (_bind_stochastic)
            if member.get("physics_suite") in self.plans:
                own, own_env = self.plans[member["physics_suite"]]
                member.update(forecast_physics=member["physics_suite"], forecast_value=own, forecast_env=own_env)
        queue_form = "closed" in inspect.signature(run_forecasts).parameters
        # The members' maps are drawn beside the forecasts at the card queues' pace: one live draw (first look) and one
        # full maps pass per card queue, each on its share of the cores.  THE BREAKAGE THIS PREVENTS (36 members on 8
        # RTX PRO 6000s, 192 cores, queue box, 10 Dec 2026): up to 24 live draws and 24 maps passes ran at once, each
        # renderer on all 176 of the job's threads, load average 3,753, and the cards sat at 0-18 % while 29 of 36
        # forecasts waited on the host.  The forecasts keep the caller's own thread count.
        try:
            cores = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cores = os.cpu_count() or 1
        queues = max(1, len(forecast_devices(args.devices)) // max(1, int(args.cards_per_member)))
        draw_threads = max(2, cores // (2 * queues))
        products_jobs = max(1, min(len(planned), queues))
        self.env.setdefault("RAYON_NUM_THREADS", os.environ.get("RAYON_NUM_THREADS") or str(cores))
        draw_env = {**self.env, "RAYON_NUM_THREADS": str(draw_threads)}
        global LIVE_DRAWS
        saved = (os.environ.get("RAYON_NUM_THREADS"), LIVE_DRAWS)
        os.environ["RAYON_NUM_THREADS"] = str(draw_threads)        # the live draws inherit the door's environment
        if LIVE_DRAWS in ("", "auto"):
            LIVE_DRAWS = str(queues)
        self.stages["drawing"] = {"card_queues": queues, "live_draws": int(LIVE_DRAWS), "maps_passes": products_jobs,
                                  "threads_per_draw": draw_threads, "cores": cores}
        self.draw_env = draw_env
        drawing = concurrent.futures.ThreadPoolExecutor(max_workers=products_jobs, thread_name_prefix="zoom-products")
        drawn: dict[str, concurrent.futures.Future] = {}
        # --no-products, with --roster: the members' maps and this door's own ensemble maps are not drawn; the pooled
        # ensemble is drawn from the members' pools.
        own_maps = not (self.roster is not None and getattr(arguments, "no_products", False))
        seen: set[str] = set()
        forecasts_over = threading.Event()

        def draw_finished() -> None:
            # Each member's full products pass starts the moment its own forecast has ended.
            while True:
                over = forecasts_over.is_set()
                with self.lock:
                    ready = [m for m in self.members if m.get("forecast_returncode") == 0 and m["key"] not in seen]
                    seen.update(m["key"] for m in ready)
                    # The record says a member ran the moment its forecast ends, not when the last one does: THE
                    # BREAKAGE THIS PREVENTS (queue box, 10 Dec 2026): a 5-member 3 h run stopped at its card's
                    # wind-down had three finished forecasts with maps, and ensemble.json still called all five missing.
                    for member in ready:
                        member["outcome"] = "ran"
                if ready:
                    self.save()
                if self.roster is not None:
                    self._hour_48()
                for member in ready:
                    if own_maps:
                        drawn[member["key"]] = drawing.submit(self._member_products, value, member, len(planned))
                if over and not ready:
                    return
                time.sleep(1.0)

        poller = threading.Thread(target=draw_finished, name="zoom-products-poll", daemon=True)
        poller.start()
        began = time.monotonic()
        prefix = forecast_prefix(Path(value["paths"]["work"]) / "ensemble")
        pool = self._pool_beside(value, args)
        try:
            if pool is not None:
                pool.start()
            if queue_form:
                closed = threading.Event()
                with self.lock:
                    self.feed = queue.Queue()
                    for item in self.inputs.values():
                        if item.get("outcome") == "prepared":
                            for key in item["members"]:
                                self.feed.put(self.member(key))
                    for member in self.members:
                        if member.get("derived_ready") and not member.get("fed"):
                            member["fed"] = True
                            self.feed.put(member)

                def close_when_prepared() -> None:
                    self.wait_prepared()
                    closed.set()
                threading.Thread(target=close_when_prepared, name="zoom-prep-close", daemon=True).start()
                result = run_forecasts(value, self.feed, args, status, self.env, live=own_maps, ensemble=planned,
                                       mesh_kind=ZOOM_MESH_KIND, closed=closed, prefix=prefix)
            else:
                self.wait_prepared()
                ready = [m for m in self.alive() if not m.get("refused")]
                if not ready:
                    raise ZoomEnsembleRefusal("no member has a start; every member is missing: "
                                              + "; ".join(f"{m['key']} ({m['stage']}): {m['reason']}"
                                                          for m in self.missing[:6]))
                result = run_forecasts(value, ready, args, status, self.env, live=own_maps, ensemble=planned,
                                       mesh_kind=ZOOM_MESH_KIND, prefix=prefix)
            self.stages["prepare"]["seconds"] = round(time.monotonic() - began, 1)
            retry = None
            for attempt in range(2, 3 + MEMBER_RETRIES):
                failed = forecasts_to_try_again([m for m in planned if "forecast_returncode" in m], attempt)
                if not failed:
                    break
                reasons = {m["key"]: _forecast_reason(m)
                           or f"forecast exited {m.get('forecast_returncode')}" for m in failed}
                for member in failed:
                    for key in ("forecast_returncode", "forecast_error", "group", "card", "forecast"):
                        member.pop(key, None)
                status.note("forecast retry, each member alone: " + ", ".join(m["key"] for m in failed))
                again = run_forecasts(value, failed, args, status, self.env, live=own_maps, ensemble=planned,
                                      group_size=1, prefix=f"{prefix}r{attempt - 1}-", mesh_kind=ZOOM_MESH_KIND)
                again["first_reasons"] = reasons
                if retry is not None:
                    again.update(groups=[*retry["groups"], *again["groups"]],
                                 first_reasons={**reasons, **retry["first_reasons"]})
                retry = again
            groups = {row["group"]: row["seconds"] for row in result["groups"] + ((retry or {}).get("groups") or [])
                      if "group" in row}
            for member in planned:
                if "forecast_returncode" not in member:
                    continue
                member.setdefault("stages", {})["forecast"] = groups.get(member.get("group"))
                if member.get("forecast_returncode") == 0:
                    with self.lock:
                        member["outcome"] = "ran"
                else:
                    self.lose(member["key"], "forecast",
                              _forecast_reason(member)
                              or f"forecast exited {member.get('forecast_returncode')} with "
                                 f"{history_hours(member.get('forecast'))} frames")
            self.stages["forecast"] = {k: result.get(k) for k in ("members_per_group", "cards_per_member", "cards",
                                                                   "cards_unused", "groups")}
            self.stages["forecast"].update(queue_form=queue_form, retry=retry,
                                           seconds=round(time.monotonic() - began, 1))
            if self.roster is not None:
                self._hour_48(force=True)
                self.stages["first_hour_noise"] = self._first_hour_noise()
                self._file_pools(pool)
            self.save()
        finally:
            if pool is not None:
                pool.stop()
            forecasts_over.set()
            if saved[0] is None:
                os.environ.pop("RAYON_NUM_THREADS", None)
            else:
                os.environ["RAYON_NUM_THREADS"] = saved[0]
            LIVE_DRAWS = saved[1]
        if not any(m.get("outcome") == "ran" for m in self.members):
            poller.join()
            drawing.shutdown(wait=True)
            raise ZoomEnsembleRefusal("the forecast of every member failed: "
                                      + "; ".join(f"{m['key']} ({m['stage']}): {m['reason']}" for m in self.missing[:6]))
        poller.join()
        began = time.monotonic()
        ensemble = (self._ensemble_products(self._view_windows(drawn)) if own_maps else
                    {"skipped": "--no-products: the ensemble is drawn from the members' pools"})
        drawing.shutdown(wait=True)
        for future in drawn.values():
            future.result()
        self.stages["products"] = {"jobs": products_jobs, "seconds_after_forecasts": round(time.monotonic() - began, 1)}
        self.stages["ensemble-products"] = ensemble
        self.save()
        ran = [m["key"] for m in self.members if m.get("outcome") == "ran"]
        line = (f"{len(ran)} of {len(self.members)} members ran"
                + (f"; missing {', '.join(m['key'] + ' (' + m['stage'] + ')' for m in self.missing)}"
                   if self.missing else ""))
        status.done(line)
        print(f"zoom ensemble: {line}; record {self.root / 'ensemble.json'}", flush=True)
        return {"record": str(self.root / "ensemble.json"), "members": len(self.members), "ran": ran,
                "missing": list(self.missing), "ensemble_products": dict(self.products)}

    def _member_products(self, value: Mapping[str, Any], member: dict[str, Any], count: int) -> None:
        """One member's full products pass on its own views, keeping the hours its first look has drawn."""
        arguments = self.arguments
        out = self.root / "members" / member["run_id"] / "products"
        argv = ["products", member["forecast"], "--out", str(out), "--case", member_case(value, member),
                *member_labels(member, count, arguments), "--jobs", str(getattr(arguments, "jobs", 8))]
        for region in getattr(arguments, "region", None) or ():
            argv += ["--region", region]
        if member.get("live_frames"):
            argv += ["--live-frames", member["live_frames"]]
        log = self.root / "members" / member["run_id"] / "products.log"
        began = time.monotonic()
        rc = 1
        for attempt in range(1, 2 + MEMBER_RETRIES):
            rc = _cli(argv, log if attempt == 1 else log.with_name(f"products-try{attempt}.log"),
                      getattr(self, "draw_env", None) or self.env)
            if rc == 0:
                break
        seconds = round(time.monotonic() - began, 1)
        manifests = sorted(out.glob("*/products-manifest.json"))
        with self.lock:
            member.setdefault("stages", {})["products"] = seconds
            member["products"] = str(manifests[0]) if len(manifests) == 1 else None
            member["products_returncode"] = rc
            if rc != 0 or member["products"] is None:
                # Its forecast stays in the ensemble maps (outcome "ran"); its own maps are missing, with the reason.
                self.missing = [m for m in self.missing if m["key"] != member["key"]]
                self.missing.append({"key": member["key"], "stage": "products",
                                     "reason": (_log_reason(log) or f"products exited {rc}")[:600]})
        self.status.note(f"{member['key']} products exited {rc} in {seconds} s")
        self.save()

    def _pool_beside(self, value: Mapping[str, Any], args):
        """The writer of every roster member's pool beside the forecasts (woof.hex.member_pool), or None."""
        if self.roster is None or self.lattice is None:
            return None
        from .member_pool import PoolBeside

        return PoolBeside(self.root, self.roster, [m for m in self.members if not m.get("refused")],
                          grid=Path(value["paths"]["grid"]), lattice=self.lattice, env=self.env,
                          card=forecast_devices(args.devices)[0])

    def _file_pools(self, pool) -> None:
        """Every hour written, then each member's pool and record filed."""
        lost = [m["key"] for m in self.missing if m["stage"] != "products"]
        filed = pool.finish(lost) if pool is not None else {}
        for member in self.members:
            if member["key"] in filed:
                member["pool"] = filed[member["key"]]
                if member["pool"].get("error") and member["key"] not in lost:
                    with self.lock:
                        self.missing = [m for m in self.missing if not (m["key"] == member["key"]
                                                                        and m["stage"] == "pool")]
                        self.missing.append({"key": member["key"], "stage": "pool",
                                             "reason": member["pool"]["error"][:600]})
            elif pool is None:
                member["pool"] = {"skipped": "no pool: the roster names no regional.domain, or this woof writes none"}
            self._write_member_record(member)

    def _hour_48(self, force: bool = False) -> None:
        """Each roster member's product end (the roster's cycle + its hours) is reported the moment its frame is
        written, before a 54 h member's last six hours run."""
        now = time.monotonic()
        if not force and now - getattr(self, "_hour_48_at", 0.0) < 30.0:
            return
        self._hour_48_at = now
        import datetime as _dt

        issued = _dt.datetime.strptime(str(self.roster["cycle"]), "%Y-%m-%dT%H")
        end = issued + _dt.timedelta(hours=float(self.roster["hours"]))
        stamps = (end.strftime("%Y-%m-%d_%H.%M.%S"), end.strftime("%Y-%m-%d_%H:%M:%S"))
        for member in self.members:
            if member.get("refused") or member.get("hour_48_written"):
                continue
            found = [p for stamp in stamps for folder in (self.root / "ensemble").glob(f"*/{member['run_id']}")
                     for p in folder.rglob(f"*history*{stamp}*")]
            if found:
                member["hour_48_written"] = {"utc": _utc_now(), "file": found[0].name}
                self.status.note(f"{member['key']}: the product's last hour is written ({found[0].name})")
                self._write_member_record(member)
                self.save()

    def _first_hour_noise(self) -> dict[str, Any]:
        """The design's first-hour check: domain-mean absolute surface pressure change over the first hour of each
        perturbed member against the control's (a centre row with no perturbation and no stochastic physics)."""
        import numpy as np

        def change(member):
            if member.get("forecast_returncode") != 0 or member.get("history_from_minutes"):
                return None
            from netCDF4 import Dataset
            frames = sorted(Path(member["forecast"]).rglob("*history*.nc"))
            if len(frames) < 2:
                return None
            with NETCDF, Dataset(member["init"]) as start, Dataset(frames[1]) as hour:
                if "surface_pressure" not in hour.variables:
                    return None
                p0 = np.asarray(start["surface_pressure"][0], dtype=np.float64)
                p1 = np.asarray(hour["surface_pressure"][0], dtype=np.float64)
                return float(np.mean(np.abs(p1 - p0)))
        control = next((m for m in self.members if not m.get("refused") and m.get("perturbation") is None
                        and (m.get("roster_stochastic") or {}).get("sppt") is False
                        and (m.get("roster_stochastic") or {}).get("skeb") is False
                        and (m.get("start_words") or {}).get("from") == "centre"), None)
        out: dict[str, Any] = {"control": control["key"] if control else None, "members": {}, "limit": 1.2}
        try:
            base = change(control) if control else None
        except Exception as error:
            return {**out, "skipped": f"{type(error).__name__}: {error}"}
        out["control_mean_abs_dps_pa"] = base
        for member in self.members:
            if member.get("perturbation") is None or member.get("refused"):
                continue
            try:
                value = change(member)
            except Exception as error:
                out["members"][member["key"]] = {"skipped": f"{type(error).__name__}: {error}"}
                continue
            out["members"][member["key"]] = {"mean_abs_dps_pa": value,
                                             "ratio": (value / base) if value is not None and base else None}
        return out

    def _view_windows(self, drawn: Mapping[str, concurrent.futures.Future]) -> dict[str, str]:
        """The converter window of every view, read from the first drawn member's own products manifest, so the
        ensemble maps sit on the lattice its members' maps were drawn on."""
        for member in self.members:
            future = drawn.get(member["key"])
            if future is None:
                continue
            future.result()
            if not member.get("products"):
                continue
            try:
                manifest = json.loads(Path(member["products"]).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            windows = {}
            for view in manifest.get("views") or ():
                name, window = view.get("view"), view.get("window")
                if name and window and not str(name).startswith("tropical-cyclone") and not view.get("rc"):
                    windows[str(name)] = str(window)
            if windows:
                return {name: windows[name] for name in (*ZOOM_VIEWS, *sorted(set(windows) - set(ZOOM_VIEWS)))
                        if name in windows}
        return {"refined-core": "mesh"}

    def _ensemble_products(self, windows: Mapping[str, str]) -> dict[str, Any]:
        """``products --ensemble RUN`` once per view, side by side, into RUN/ensemble-products/<view>."""
        self.save()
        self.status.stage("ensemble-products", step_count=len(windows))
        began = time.monotonic()

        def one(name: str, window: str):
            out = self.root / "ensemble-products" / name
            log = self.root / "logs" / f"ensemble-products-{name}.log"
            started = time.monotonic()
            # The soundings are drawn once, from the finest view's columns.
            rc = _cli(["products", "--ensemble", str(self.root), "--ensemble-out", str(out),
                       "--ensemble-window", window, *percentile_argv(self.arguments), *brand_argv(self.arguments),
                       *([] if name == next(iter(windows)) else ["--no-points"])], log, self.env)
            manifest = out / "d01" / "ensemble-manifest.json"
            return name, {"window": window, "returncode": rc, "log": str(log),
                          "manifest": str(manifest) if manifest.is_file() else None,
                          "reason": _log_reason(log) if rc else None, "seconds": round(time.monotonic() - started, 1)}

        views = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(windows))) as pool:
            for name, row in pool.map(lambda item: one(*item), windows.items()):
                views[name] = row
                self.status.note(f"ensemble maps {name} exited {row['returncode']} in {row['seconds']} s")
        with self.lock:
            self.products["views"] = views
            core = views.get("refined-core") or next(iter(views.values()), {})
            self.products["ensemble_manifest"] = core.get("manifest")
        return {"seconds": round(time.monotonic() - began, 1),
                "views": {name: row["returncode"] for name, row in views.items()}}
