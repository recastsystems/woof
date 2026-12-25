"""``woof hex regional --members SPEC [--lagged H,...]``: a regional ensemble in one command.

    woof hex regional --point 41.5,-75.0 --radius-km 220 --fine-dx-m 3000 --background-km 96 \\
        --source rrfs-ens --cycle 2026-12-07T00 --members all,rrfs,hrrr --lagged 0,6 --hours 6 \\
        --physics-suite hrrrv5 --work-dir RUN

WHAT WAS MISSING (REFS member scouts, 2026-12-07): the regional door ran one state (``--member N``); an ensemble of
regional members was one door command per member, each building the same mesh again, and their forecasts never shared
a card.  The global door has had ``--members`` since B5 (:mod:`woof.hex.global_ensemble`); the regional door had none.

WHAT THIS DOES, composing doors that exist and changing none of them:

  plan      the member spec (:mod:`woof.hex.member_spec`, grammar of the start row's members plus deterministic rows whose
            map holds the region) crossed with ``--lagged``; every member's own regional-door plan is made here, before
            any download or mesh, and a member the door refuses is recorded as missing with the door's own sentence;
  mesh      built ONCE in ``RUN/mesh`` by the regional door's own mesh stage; every member's ``mesh/`` is a folder of
            links to it with a private copy of the two files a member writes (its runtime rows, stamped from its init,
            and the cull receipt naming its own boundary folder), so the door reports "mesh already generated";
  prep      each member's intermediate, init and boundaries through the regional door itself, one process per member
            in ``RUN/members/<key>`` (``--member``/``--lead-hours``/``--source-cache``), ``--init-jobs`` at a time;
  forecast  members resident on the card in groups through the forecast door's roster (``forecast --members``), the
            global ensemble's own group queue (:func:`woof.hex.global_ensemble.run_forecasts`, mesh kind ``point-cull``)
            with ``WOOF_HEX_MESH_ROWS`` set; each member keeps its own init and boundary folder.  With
            ``--prepare-ahead`` (the default) the forecasts run beside the preparation: each member goes
            on the group queue the moment its boundary receipt is written (:func:`_stage_prep_ahead`);
            When the products stage follows, every member's hours are drawn while its group integrates (a first look
            per member, global_ensemble.member_looks, into ``RUN/members/<key>/products`` with the full pass's case
            and labels; its receipt ``RUN/members/<key>/live-frames.json`` is written before the first frame);
  products  every member's maps (the products door; with the look's receipt, ``--live-frames``, it keeps the hours drawn
            live and draws the rest), then ``ensemble-products`` (``products --ensemble RUN``) when this build has it.

``RUN/ensemble.json`` (schema ``gpuwm-hex.regional-ensemble/v1``) is written after every stage: every member's key, row,
GRIB member, source cycle, lead, lag, boundaries, work folder, init, boundary folder, forecast folder, products, stochastic
identity, group, card, live look receipt (``live_frames``), outcome and stage times, and the missing members with
their stage and reason.  A member that is refused or fails goes into ``missing`` and the others run; the door refuses
only when every member is missing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import copy
import io
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

from .errors import MpasPortError

SCHEMA = "gpuwm-hex.regional-ensemble/v1"
RECEIPT_SCHEMA = "gpuwm-hex.regional-ensemble-receipt/v1"
#: The member preparation stages, each run by the regional door in the member's own folder.
PREP_STAGES = ("intermediate", "init", "lbc")
#: What a member can fail at with its forecast in place: its own maps, and its pool in a mixed set (--roster).
AFTER_FORECAST = ("products", "pool")
#: ``recentre`` runs only with --recenter-on (woof.hex.recentre): every member's start and first boundary frame on the
#: supplied analysis, after the boundaries and before the forecasts.
STAGES = ("mesh", *PREP_STAGES, "recentre", "forecast", "products", "ensemble-products")
#: Options that shape the ensemble and are never handed to a member's own door.
ENSEMBLE_DESTS = frozenset({"members", "lagged", "members_per_card", "cards_per_member", "init_jobs", "stochastic",
                             "stochastic_seed", "sppt", "skeb", "prepare_ahead", "member_physics", "roster", "lattice",
                             "cards", "shared_edges"})
#: A roster names each member's length, and places its members on the cards itself (woof.hex.regional_roster).
ROSTER_DESTS = frozenset({"hours", "samehost_devices", "start_condensate"})
#: Options the ensemble sets per member, or that would name one member's folder for all of them.
MEMBER_DESTS = frozenset({"work_dir", "source", "member", "lead_hours", "cycle", "boundary_source", "boundary_cycle",
                          "boundary_member", "stage", "skip", "no_products", "source_cache", "recenter_on", "recenter_humidity",
                          "help", "handler", "command"})
#: Host bytes one member's preparation holds at its peak (the intermediate door's compose and decode, then the
#: init); bounds ``--init-jobs auto`` by host RAM.  Measured on the real case (REFS 2026-12-07 00Z, 3 km r220 region,
#: a 122 GB shared host): a REFS member's intermediate stage peaked 11,230,932 KB resident (the member compose, 7 times), a GEFS,
#: RRFS or HRRR member's whole preparation under 3.7 GB; 16 GiB holds the largest with a quarter to spare.
PREP_HOST_BYTES = 16 << 30
#: The same for a REFS member that takes the companion's cloud and precipitation (the default): the engine prices one valid time of a REFS member composed with the
#: deterministic run's cloud and precipitation at 26,999,978,536 bytes (its ``compose_price`` line, real case);
#: two of those at once on a shared 122 GB host were killed (exit -9) mid-compose.
PREP_HOST_BYTES_COMPANION = 32 << 30


class RegionalEnsembleRefusal(MpasPortError):
    """The regional ensemble cannot proceed, and the message names what would break."""


# ---------------------------------------------------------------------------
# the door's own words
# ---------------------------------------------------------------------------
def ensemble_requested(args: argparse.Namespace) -> bool:
    """Whether the regional door was given an ensemble option (it then runs this module)."""
    return any((getattr(args, "roster", None) is not None,
                getattr(args, "members", None) is not None, getattr(args, "lagged", None) is not None,
                getattr(args, "members_per_card", "auto") not in (None, "auto"),
                getattr(args, "cards_per_member", "auto") not in (None, "auto"),
                getattr(args, "init_jobs", "auto") not in (None, "auto"),
                getattr(args, "stochastic", None) is not None,
                getattr(args, "stochastic_seed", None) is not None,
                getattr(args, "sppt", None) is not None, getattr(args, "skeb", None) is not None,
                bool(getattr(args, "prepare_ahead", False)), bool(getattr(args, "member_physics", None))))


def regional_parser() -> argparse.ArgumentParser:
    """The ``regional`` door's own parser (the one ``woof hex regional`` parses with)."""
    from .cli import build_parser

    top = build_parser("regional")
    sub = next(action for action in top._actions if isinstance(action, argparse._SubParsersAction))
    return sub.choices["regional"]


def _option(action: argparse.Action) -> str:
    return next((o for o in action.option_strings if o.startswith("--")), action.option_strings[0])


def namespace_argv(args: argparse.Namespace, parser: argparse.ArgumentParser,
                   exclude: frozenset[str] = frozenset()) -> list[str]:
    """The door words that give ``args`` again: every option whose value differs from its default.

    Values are written ``--opt=VALUE`` so a value that starts with ``-`` (a southern point, a forecast flag) reads
    as a value.  An option this cannot write back is refused by name rather than dropped."""

    argv: list[str] = []
    for action in parser._actions:
        if not action.option_strings or action.dest in exclude or isinstance(action, argparse._HelpAction):
            continue
        if not hasattr(args, action.dest):
            continue
        value = getattr(args, action.dest)
        if value == action.default:
            continue
        name = _option(action)
        if isinstance(action, argparse.BooleanOptionalAction):
            argv.append(name if value else "--no-" + name[2:])
        elif isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            argv.append(name)
        elif isinstance(action, argparse._AppendAction):
            argv += [f"{name}={item}" for item in value or ()]
        elif isinstance(action, argparse._StoreAction):
            if value is None:
                continue
            if action.nargs in ("+", "*") or isinstance(action.nargs, int):
                argv += [name, *(str(item) for item in value)]
            else:
                argv.append(f"{name}={value}")
        else:
            raise RegionalEnsembleRefusal(
                f"{name} cannot be handed to each member's regional door; run the members one at a time with --member")
    return argv


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------
def _stamp_cycle(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H")


def _member_boundary(args, ref, start_row: Mapping[str, Any], row: Mapping[str, Any]) -> str | None:
    """The boundary row a member's door is given: ``--boundary-source`` where the member's row admits it; else the
    start row's default for the start row's members and the member's own row (its own later leads) for a
    deterministic member taken as an extra member."""
    from .init_sources import _norm

    asked = getattr(args, "boundary_source", None)
    selectable = (row.get("boundaries") or {}).get("selectable")
    if asked:
        if not selectable or any(_norm(asked) == _norm(name) for name in selectable):
            return asked
        if row["id"] == start_row["id"]:
            # THE BREAKAGE THIS PREVENTS (2026-12-07): `--source rrfs-ens --members
            # 3,rrfs,hrrr --boundary-source hrrr` gave m003 its own REFS edges without a word, though the one-member door
            # refuses hrrr edges for rrfs-ens; the docs say --boundary-source applies as for one member.
            raise RegionalEnsembleRefusal(f"--boundary-source {asked}: {row['id']} members cannot use {asked} "
                                          f"boundaries; choose {', '.join(selectable)}")
        return row["id"]
    if row["id"] == start_row["id"]:
        return None
    if selectable and row["id"] not in selectable:
        return None
    return row["id"]


def _norm_id(name: str, table: Mapping[str, Any]) -> str:
    """The row id a boundary name (id or alias) resolves to."""
    from .regional_door import resolve_regional_source

    return resolve_regional_source(name, table)[1]["id"]


def _boundary_row(args, start_row: Mapping[str, Any], table: Mapping[str, Any]):
    """The boundary row ``--boundary-member SPEC`` reads in: ``--boundary-source`` or the start row's default edges;
    None when the option is unset."""
    from .regional_door import RegionalRefusal, resolve_regional_source

    if getattr(args, "boundary_member", None) is None:
        return None
    name = (getattr(args, "boundary_source", None) or (start_row.get("boundaries") or {}).get("default")
            or start_row["id"])
    try:
        return resolve_regional_source(name, table)[1]
    except RegionalRefusal as error:
        raise RegionalEnsembleRefusal(str(error)) from None


def _boundary_members(args, refs, edges: Mapping[str, Any] | None):
    """``{key: member}`` for ``--boundary-member SPEC`` (regional_door.ensemble_boundary_members) over ``refs``, the
    members whose edges come from the boundary row; ``{}`` when the option is unset.  A spec that does not pair with
    them is refused for the ensemble as a whole, before any mesh.

    THE BREAKAGE THIS PREVENTS (2026-12-07): with ``--members all,rrfs,hrrr --lagged
    0,6 --boundary-source gefs --boundary-member 1-7`` the rrfs extras keep their own edges, so the two members the
    user named for them were dropped without a word, and ``1-5`` (one per member that takes GEFS edges) was refused
    as "5 members of gefs for 7 start members"."""
    from .regional_door import RegionalRefusal, ensemble_boundary_members

    token = getattr(args, "boundary_member", None)
    if token is None or edges is None:
        return {}
    if not refs:
        raise RegionalEnsembleRefusal(f"--boundary-member {token}: no member of --members '{args.members}' takes its "
                                      f"edges from {edges['id']}, so the member would be ignored")
    try:
        return ensemble_boundary_members(refs, token, edges)
    except RegionalRefusal as error:
        raise RegionalEnsembleRefusal(str(error)) from None


def _with_the_halves_members(row: Mapping[str, Any], table) -> dict[str, Any]:
    """``row``, a blend with the members of its half that is an ensemble (``--member`` of one region reads them the same way,
    ``regional_door.blend_halves``): GEFS's for ``hrrr-gefs``, REFS's for ``refs-gfs``.  Two ensembles stay as they are:
    each member would need ``--outside-member`` too, which a roster names.

    THE BREAKAGE THIS PREVENTS (to 0.7.15): ``--source hrrr-gefs --members 1-8`` read 1 to 8 as members generated from one
    start, and every one was refused: "source 'gefs' is an ensemble; pass --member"."""
    from .init_sources import resolve_source
    from .regional_door import resolve_regional_source
    if not row.get("blend"):
        return dict(row)
    inside = resolve_source(table, row["blend"]["inside"], coverage="limited_area").get("members")
    outside = resolve_regional_source(row["blend"]["outside"], table)[1].get("members")
    return dict(row) if (inside is None) == (outside is None) else {**row, "members": inside or outside}


def member_requests(args: argparse.Namespace, run: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``(start row, [member request])``: each member's key, row, GRIB member, clocks and the regional-door words of
    its own folder.  Refusals of the spec as a whole are raised; a member whose clocks cannot be read is returned with
    its ``refused`` sentence."""
    from .init_sources import Cycle, InitSourceRefusal
    from .lagged_members import parse_lags
    from .member_spec import parse_member_spec, with_lags
    from .regional_door import RegionalRefusal, _ruc_soil_row, load_row, resolve_regional_source

    spec = str(args.members)
    if getattr(args, "member", None) is not None:
        raise RegionalEnsembleRefusal(f"--members '{spec}' excludes --member {args.member}: name the member in the "
                                      "spec, or drop --members to run one member")
    if any(getattr(args, name, None) is not None for name in
           ("parent_grid", "parent_static", "parent_init", "parent_history_dir", "parent_start")):
        raise RegionalEnsembleRefusal(f"--members '{spec}' starts every member from a source cycle; a region cut from "
                                      "a kept hex run (--parent-*) is one state")
    if not getattr(args, "cycle", None):
        raise RegionalEnsembleRefusal(f"--members '{spec}' needs --cycle, the cycle every member's start is valid at "
                                      "(a lagged member starts from an earlier cycle's lead at that time)")
    try:
        issued = datetime.strptime(args.cycle, "%Y-%m-%dT%H")
    except ValueError:
        raise RegionalEnsembleRefusal(f"--cycle {args.cycle!r} is not YYYY-MM-DDTHH") from None
    row_name = args.source or load_row(args.row, args.table)[0]["init_source"]
    try:
        table, start_row = resolve_regional_source(row_name)
        start_row = _ruc_soil_row(args, table, start_row)
        refs = parse_member_spec(spec, _with_the_halves_members(start_row, table), table, generated=True)
        lags = parse_lags(args.lagged) if args.lagged is not None else [0]
        refs = with_lags(refs, lags)
    except (InitSourceRefusal, RegionalRefusal) as error:
        raise RegionalEnsembleRefusal(str(error)) from None
    outside_run = getattr(args, "boundary_cycle", None)
    if outside_run and not start_row.get("blend"):
        raise RegionalEnsembleRefusal(f"--boundary-cycle does not apply to --members '{spec}': each member reads the "
                                      "boundaries of its own source cycle")
    edges = _boundary_row(args, start_row, table)
    takers = []
    lead0 = int(getattr(args, "lead_hours", None) or 0)
    valid = issued + timedelta(hours=lead0)
    requests = []
    for ref in refs:
        row = _ruc_soil_row(args, table, resolve_regional_source(ref.row, table)[1])
        source_cycle = issued - timedelta(hours=int(ref.lag_hours))
        lead = lead0 + int(ref.lag_hours)
        request = {"key": ref.key, "row": row["id"], "member": ref.number, "member_tag": ref.tag,
                   "generated_member": ref.generated,
                   "source_cycle": _stamp_cycle(source_cycle), "lead_hours": lead, "lag_hours": int(ref.lag_hours),
                   "valid_time": valid.strftime("%Y-%m-%d_%H:%M:%S"),
                   "boundary_source": _member_boundary(args, ref, start_row, row),
                   "work_dir": str(run / "members" / ref.key)}
        # THE BREAKAGE THIS PREVENTS (to 0.7.15): at an hour the outside source does not run (HRRR 21Z inside GFS), one region
        # started with --boundary-cycle and its ensemble was refused, by a sentence that named that same option. All
        # members start at one hour, so the outside run named there serves each of them, lagged ones too.
        if outside_run and row.get("blend"):
            request["boundary_cycle"] = outside_run
        takes = request["boundary_source"] or ((start_row.get("boundaries") or {}).get("default") or start_row["id"]
                                               if row["id"] == start_row["id"] else row["id"])
        if edges is not None and _norm_id(takes, table) == edges["id"]:
            takers.append(ref)
        posted = (row.get("posting") or {}).get("cycle_hours")
        if posted and source_cycle.hour not in posted:
            request["refused"] = (f"{row['id']}: lag {ref.lag_hours} selects the {_stamp_cycle(source_cycle)} cycle, "
                                  f"which {row['id']} does not publish (cycles at UTC hours {posted})")
        requests.append(request)
    # --boundary-member: a member whose edges come from the boundary row takes its pair; a member whose row keeps
    # other edges (a deterministic extra) is not counted in the pairing.
    paired = _boundary_members(args, takers, edges)
    for request in requests:
        if paired.get(request["key"]) is not None:
            request["boundary_member"] = paired[request["key"]]
    return start_row, requests


def member_argv(args: argparse.Namespace, request: Mapping[str, Any], base: Sequence[str],
                parser: argparse.ArgumentParser) -> list[str]:
    """The regional-door words of one member: the ensemble's own words, its source, cycle, lead, member, boundaries
    and folder."""
    start = request.get("door") or request      # a roster member blended over its outside run (regional_roster)
    argv = ["regional", *base, f"--source={start['row']}", f"--cycle={start['source_cycle']}",
            f"--work-dir={request['work_dir']}"]
    if start["lead_hours"]:
        argv.append(f"--lead-hours={start['lead_hours']}")
    if start["member"] is not None:
        argv.append(f"--member={start['member']}")
    if request.get("boundary_source"):
        argv.append(f"--boundary-source={request['boundary_source']}")
    if request.get("boundary_cycle"):       # a roster row names its boundary run
        argv.append(f"--boundary-cycle={request['boundary_cycle']}")
    if request.get("hours") is not None:    # and its own length
        argv.append(f"--hours={request['hours']}")
    if request.get("start_condensate"):     # asked of the members whose row has a companion to lend it
        argv.append(f"--start-condensate={request['start_condensate']}")
    if request.get("boundary_member") is not None:
        argv.append(f"--boundary-member={request['boundary_member']}")
    if request.get("physics"):
        argv.append(f"--forecast-arg=--physics-suite={request['physics']}")
    if any("--source-cache" in action.option_strings for action in parser._actions):
        # The fetch cache the members share: the one asked for (several runs of one cycle share it), else RUN's own.
        cache = getattr(args, "source_cache", None) or Path(request["work_dir"]).parent.parent / "source-cache"
        argv.append(f"--source-cache={Path(cache).expanduser().absolute()}")
    return argv


def member_physics(spec: str | None, keys: Sequence[str], error: type[Exception] | None = None) -> dict[str, str]:
    """``{key: suite}`` for ``--member-physics SUITE[,SUITE...]``: the suites dealt to the members in turn, in their
    order; ``KEY=SUITE`` gives one member its own and the rest take the plain suites in turn.  ``{}`` when unset."""
    error = error or RegionalEnsembleRefusal
    if not spec:
        return {}
    named, plain = {}, []
    for word in str(spec).split(","):
        key, equals, suite = word.strip().rpartition("=")
        if not suite.strip() or (equals and not key.strip()):
            raise error(f"--member-physics {spec!r}: {word.strip()!r} is not SUITE or MEMBER=SUITE")
        if equals:
            named[key.strip()] = suite.strip()
        else:
            plain.append(suite.strip())
    unknown = [key for key in named if key not in keys]
    if unknown:
        raise error(f"--member-physics names {', '.join(unknown)}; the members are {', '.join(keys)}")
    if not plain and set(keys) - set(named):
        raise error(f"--member-physics gives no physics to {', '.join(k for k in keys if k not in named)}: name each "
                    "member, or add a suite without a member name for the rest")
    dealt = iter(plain[at % len(plain)] for at in range(len(keys))) if plain else iter(())
    return {key: named[key] if key in named else next(dealt) for key in keys}


def _parse_member(parser: argparse.ArgumentParser, argv: Sequence[str]) -> argparse.Namespace:
    """The member's words parsed by the regional door's own parser; a word it refuses is the member's refusal."""
    from .cli import _fold_stochastic_switches, join_negative_coordinates

    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            namespace = parser.parse_args(join_negative_coordinates(list(argv[1:])))
    except SystemExit:
        lines = [line for line in errors.getvalue().splitlines() if line.strip()]
        raise RegionalEnsembleRefusal(lines[-1] if lines else "the regional door refused the member's words") from None
    namespace.command = "regional"
    _fold_stochastic_switches(namespace)
    return namespace


def share_starts(planned: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    """``{key: [keys]}``: the member that prepares each distinct start and boundary series, with the members that read
    it (itself first).  Generated members of a deterministic row start from the same file and differ by their
    stochastic streams alone, so the start is fetched, decoded and interpolated once: every later member of a start
    names the first in ``start_from`` and reads that member's folder (``start_dir``).  A suite whose start is its own
    (hrrrv5: RUC's soil levels, the producer's vertical grid) shares it only with members of that suite.  A roster's
    member is prepared by its own row's words (its outside run, its boundaries' cycle), so it shares none."""
    from .regional_door import _init_suite_argv
    owners: dict[tuple, dict[str, Any]] = {}
    shared: dict[str, list[str]] = {}
    for request in planned:
        ident = (*(request.get(name) for name in ("row", "member", "source_cycle", "lead_hours", "boundary_source",
                                                  "boundary_member")),
                 request["key"] if request.get("roster_row") else None,
                 *(_init_suite_argv(request["plan"]) if request.get("physics") else ()))
        owner = owners.setdefault(ident, request)
        shared.setdefault(owner["key"], []).append(request["key"])
        if owner is not request:
            request.update(start_from=owner["key"], start_dir=owner["work_dir"])
            request["plan"] = copy.deepcopy(request["plan"])
            request["plan"]["paths"]["init"] = owner["plan"]["paths"]["init"]
    return shared


def _refuse_repeated_forecasts(args, planned: Sequence[Mapping[str, Any]]) -> None:
    """Members on one start with SPPT and SKEB both off are one forecast run several times: refused before any
    download (global_ensemble.validate_member_bindings, the forecast stage's own check)."""
    from .global_ensemble import validate_member_bindings

    rows = [{"run_id": request["key"], "member": request["member"], "provenance": _provenance(request),
             "forecast_physics": request.get("physics"), "edges": _edges_member(request)} for request in planned]
    _member_stochastic(args, rows, rows)
    validate_member_bindings(rows, RegionalEnsembleRefusal)


def plan_members(args: argparse.Namespace) -> dict[str, Any]:
    """Every member's request and its own regional-door plan, before any download or mesh."""
    from .regional_door import plan

    run = Path(args.work_dir).expanduser().absolute()
    # The group words are read by the forecast and prep stages, an hour into a run; a wrong one is refused here, before
    # any download or mesh.  THE BREAKAGE THIS PREVENTS (2026-12-07): `--members-per-card
    # x` planned, prepared every member, then stopped at the forecast stage on a ValueError traceback; `--init-jobs 0`
    # was refused only after the shared mesh was built.
    for flag, dest in (("--members-per-card", "members_per_card"), ("--cards-per-member", "cards_per_member"),
                       ("--init-jobs", "init_jobs")):
        value = getattr(args, dest, "auto")
        if value in (None, "", "auto"):
            continue
        if not (str(value).strip().isdigit() and int(value) >= 1):
            raise RegionalEnsembleRefusal(f"{flag} is a positive integer or auto, got {value!r}")
    # --stochastic is read when the members' forecasts are planned, after the mesh and every member's preparation; a
    # value that is not a JSON object is refused here instead (2026-12-08: a bare 'Expecting value' after ~2.5 min).
    from .stochastic import object_options
    try:
        object_options(getattr(args, "stochastic", None))
    except ValueError as error:
        raise RegionalEnsembleRefusal(str(error)) from None
    if getattr(args, "prepare_ahead", False) and getattr(args, "recenter_on", None) is not None:
        # THE BREAKAGE THIS PREVENTS: the recentre stage reads every member's start at once, after the last
        # preparation; a member whose forecast started beside the others' preparation would run unrecentred under a
        # command that says it was recentred.
        raise RegionalEnsembleRefusal("--prepare-ahead starts each member's forecast when its own preparation ends; "
                                      "--recenter-on recentres every member after the last one is prepared; pass one")
    parser = regional_parser()
    roster = getattr(args, "roster", None) is not None
    base = namespace_argv(args, parser, ENSEMBLE_DESTS | MEMBER_DESTS | (ROSTER_DESTS if roster else frozenset()))
    if roster:
        from .regional_roster import member_requests as roster_requests
        start_row, requests = roster_requests(args, run)
    else:
        start_row, requests = member_requests(args, run)
    suites = member_physics(getattr(args, "member_physics", None), [request["key"] for request in requests])
    if suites and any(str(item).split("=", 1)[0] == "--physics-suite" for item in args.forecast_arg or ()):
        raise RegionalEnsembleRefusal("--member-physics names each member's suite, and --forecast-arg=--physics-suite "
                                      "names one for all; pass one")
    for request in requests:
        request["physics"] = suites.get(request["key"])
    shape = None
    for request in requests:
        if request.get("refused"):
            continue
        request["argv"] = member_argv(args, request, base, parser)
        try:
            namespace = _parse_member(parser, request["argv"])
            value = plan(namespace)
        except MpasPortError as error:
            request["refused"] = str(error)
            continue
        mine = {key: value.get(key) for key in ("point_deg", "radius_km", "fine_dx_m", "background_km", "drawn_shape",
                                                "mesh_row", "mesh_generator_argv", "forecast_args", "hours")}
        mine["vertical_spec"] = value["paths"]["vertical_spec"]
        if request["physics"]:
            # The members share the mesh and the length; each has its own suite's words.
            mine["forecast_args"] = [item for item in mine["forecast_args"] or ()
                                     if item != f"--physics-suite={request['physics']}"]
        if roster:      # a member that starts earlier runs longer; the product's hours are every member's
            mine.pop("hours")
        if shape is None:
            shape = mine
        elif mine != shape:
            request["refused"] = ("its regional plan names another mesh, vertical grid, physics or length than the "
                                  "ensemble's first member; every member of one ensemble runs on one mesh")
            continue
        request["plan"] = value
        if request["physics"]:
            request["row"] = value["source"]["id"]               # its own suite may need the row with deeper soil
    planned = [request for request in requests if not request.get("refused")]
    if not planned:
        raise RegionalEnsembleRefusal(
            f"every member of --members '{args.members}' was refused: "
            + "; ".join(f"{request['key']}: {request['refused']}" for request in requests[:6]))
    starts = share_starts(planned)
    _refuse_repeated_forecasts(args, planned)
    if getattr(args, "recenter_on", None) is not None and len(starts) < 2:
        raise RegionalEnsembleRefusal(
            f"--recenter-on moves the members' mean onto an analysis, and --members '{args.members}' starts every "
            "member from one state; start from the analysis itself, or add starts (--lagged, an ensemble --source)")
    from .recentre import check_arguments as check_recentre
    check_recentre(args, start_time=planned[0]["plan"].get("start_time"))     # before any download or mesh
    if roster:
        # Boundaries are made once per boundary run: a member that shares them prepares its start alone.
        from .regional_roster import edge_groups
        shared = edge_groups([request for request in planned if not request.get("blended")])
        for request in planned:
            if request["key"] in shared:
                request["edges_from"] = shared[request["key"]]
                request["argv"].append("--shared-edges")
                request["plan"]["shared_edges"] = True
    outsides = _outside_makers(args, run, [request for request in planned if request.get("blended")], base, parser)
    return {"run": str(run), "start_row": start_row["id"], "label": start_row.get("label"),
            "members": requests, "shape": shape, **({"outsides": outsides} if outsides else {})}


def _outside_makers(args, run: Path, blended: Sequence[dict[str, Any]], base, parser) -> list[dict[str, Any]]:
    """One preparation per outside run for the members blended over it (regional_roster.over_outside): the region's
    start from that run and its boundaries, in ``RUN/outsides/<n>/``, read by every member that names it."""
    from .regional_door import plan

    makers: dict[str, dict[str, Any]] = {}
    for request in blended:
        key = json.dumps([request["door"], request["hours"]], sort_keys=True)
        if key not in makers:
            name = f"outside-{len(makers) + 1}"
            maker = {"key": name, "door": request["door"], "hours": request["hours"], "boundary_source": None,
                     "work_dir": str(run / "outsides" / name)}
            maker["argv"] = member_argv(args, maker, base, parser)
            maker["plan"] = plan(_parse_member(parser, maker["argv"]))
            makers[key] = maker
        request["edges_from"] = makers[key]["work_dir"]
    return list(makers.values())


# ---------------------------------------------------------------------------
# the shared mesh
# ---------------------------------------------------------------------------
def _receipt_path(mesh: Path) -> Path:
    receipts = sorted(mesh.glob("*.point-generate.json"))
    if len(receipts) != 1:
        raise RegionalEnsembleRefusal(f"{mesh} holds {len(receipts)} point-generate receipts; the members read the "
                                      "cull, its rows file and its vertical from exactly one")
    return receipts[0]


def _follow_a_copied_run(shared: Path, member: Path, record: str) -> None:
    """A member's rows and links that name the shared mesh of the run its folder was copied from name this run's
    (regional_door.own_mesh_folder: the breakage, and the same repair for a region of its own)."""
    from .regional_door import rows_without_an_absent_parent, say_moved_to

    for link in member.iterdir():
        if link.is_symlink() and (shared / link.name).exists() and Path(os.readlink(link)) != (shared / link.name).absolute():
            link.unlink()           # made again by the caller, to this run's file
    try:
        before = json.loads((member / record).read_text(encoding="utf-8"))["ensemble"]["shared_mesh"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    rows = member / "mesh-rows.json"
    if before != str(shared.absolute()) and rows.is_file():
        say_moved_to(rows, before, str(shared.absolute()))
        rows_without_an_absent_parent(rows)


def link_member_mesh(shared: Path, member: Path, edges_from: Path | None = None) -> Path:
    """``member`` (a member's ``mesh/``) as links to the shared mesh, with the two files a member writes made its own:
    the runtime rows (the init stage stamps them from the member's init) and the cull receipt, whose boundary folder
    is the member's (the boundary stage writes there), or ``edges_from``'s (another member's ``mesh/``) when that member
    makes the boundaries both read.  Everything else is read only and shared."""
    receipt_path = _receipt_path(shared)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    shared_lbc = Path(receipt["cull"]["lbc_dir"])
    member.mkdir(parents=True, exist_ok=True)
    _follow_a_copied_run(shared, member, receipt_path.name)
    for entry in sorted(shared.iterdir()):
        target = member / entry.name
        if entry.name == shared_lbc.name or entry == receipt_path:
            continue
        if entry.name == "mesh-rows.json":
            if not target.is_file():
                shutil.copyfile(entry, target)
            continue
        if not (target.exists() or target.is_symlink()):
            target.symlink_to(entry.absolute())
    own = json.loads(json.dumps(receipt))
    own["cull"]["lbc_dir"] = str((edges_from or member).absolute() / shared_lbc.name)
    own.setdefault("ensemble", {})["shared_mesh"] = str(shared.absolute())
    (member / receipt_path.name).write_text(json.dumps(own, indent=2) + "\n", encoding="utf-8")
    return member


# ---------------------------------------------------------------------------
# the record
# ---------------------------------------------------------------------------
def _edges_member(request: Mapping[str, Any]) -> int | None:
    """The member a member's edges read, as its own door planned them: the boundary member of a split member series
    (--boundary-member, or the start's member number on another ensemble's edges), the start's member when the edges
    are its own series, None for edges from a row without members (or a member never planned)."""
    plan = request.get("plan")
    if not plan:
        return request.get("member") if request.get("boundary_source") in (None, request["row"]) else None
    if "boundary_member" in plan:
        return plan["boundary_member"]
    if plan.get("split_boundary"):
        # No --boundary-member: a boundary row that reads members reads the start's (regional_door.member_rows).
        edges = (plan.get("boundary_source") or {}).get("id")
        return plan.get("member") if edges in (plan.get("member_rows") or ()) else None
    return plan.get("member")


def _edges_row(plan: Mapping[str, Any] | None, member: int | None) -> dict[str, Any] | None:
    """What a member's edges are, as its own door planned them (HRRR past its cycle's last hour: GFS)."""
    return {"source": (plan.get("boundary_source") or {}).get("id"), "member": member, "cycle": plan.get("boundary_cycle"),
            "lead_hours": plan.get("boundary_lead_hours")} if plan else None


class Record:
    """``RUN/ensemble.json`` and ``RUN/regional-ensemble-receipt.json``, written after every stage."""

    def __init__(self, run: Path, planned: Mapping[str, Any], args: argparse.Namespace):
        self.run = run
        self.roster = getattr(args, "_roster_doc", None)
        self.path = run / "ensemble.json"
        self.receipt_path = run / "regional-ensemble-receipt.json"
        first = next(m for m in planned["members"] if m.get("plan"))["plan"]
        from .global_door import forecast_arg_physics

        region = ({"shape": first["drawn_shape"]} if first.get("drawn_shape")
                  else {"mesh_row": first["mesh_row"]} if first.get("mesh_row") else {"point": first["point_deg"]})
        region.update(radius_km=first["radius_km"], fine_dx_m=first["fine_dx_m"],
                      background_km=first.get("background_km"), mesh=None)
        prior = self._prior()
        self.data: dict[str, Any] = {
            "schema": SCHEMA, "source": planned["start_row"], "label": planned.get("label"), "spec": args.members,
            "lagged": args.lagged, "start_time": first["start_time"], "hours": first["hours"], "region": region,
            "physics_suite": forecast_arg_physics(first.get("forecast_args") or []).get("suite"),
            **({"member_physics": args.member_physics} if getattr(args, "member_physics", None) else {}),
            "members": [], "missing": [], "stages": dict(prior.get("stages") or {}),
            "products": dict(prior.get("products") or {"ensemble_manifest": None})}
        if self.roster is not None:
            rows = self.roster["rows"]
            self.data["roster"] = {"name": self.roster.get("roster"), "cycle": self.roster["cycle"],
                                   "schema": self.roster.get("schema"), "rows": [r.get("id") for r in rows],
                                   "hex_rows": [m["key"] for m in planned["members"]],
                                   "other_engines": [r.get("id") for r in rows if r.get("engine") != "hex"]}
            self.data.update(start_time=f"{self.roster['cycle'].replace('T', '_')}:00:00",
                             hours=self.roster["hours"])
        if prior.get("region", {}).get("mesh"):
            self.data["region"]["mesh"] = prior["region"]["mesh"]
        held = {m["key"]: m for m in prior.get("members") or [] if m.get("source_cycle")}
        kept = set()
        for request in planned["members"]:
            row = {key: request.get(key) for key in ("key", "row", "member", "member_tag", "source_cycle", "lead_hours",
                                                     "lag_hours", "valid_time", "boundary_source", "work_dir")}
            # A member generated from a deterministic row's one start: its identity, and the member whose folder
            # holds the start and boundaries it reads (None when they are its own).
            row.update({key: request.get(key) for key in ("generated_member", "start_from", "start_dir")})
            row["boundary_member"] = _edges_member(request)
            row["edges"] = _edges_row(request.get("plan"), row["boundary_member"])
            if request.get("physics"):
                row["physics_suite"] = request["physics"]
            if self.roster is not None:
                row.update({key: request.get(key) for key in ("roster_row", "member_index", "start_words", "outside",
                                                              "blend", "blended", "boundary_cycle", "edges_from",
                                                              "start_time", "init_source",
                                                              "hours", "history_from_minutes", "roster_stochastic",
                                                              "keep_for_lag", "provenance", "refused")})
            before = held.get(request["key"])
            same = before is not None and all(before.get(k) == row[k] for k in ("row", "member", "source_cycle",
                                                                                 "lead_hours"))
            # ``live_frames``: the member's live look receipt (RUN/members/<key>/live-frames.json), which a products
            # stage run by a later invocation hands its full pass (--live-frames) so the hours drawn live are kept.
            for key in ("init", "lbc_dir", "forecast", "products", "stochastic", "group", "card", "stages", "outcome",
                        "live_frames", *(("pool",) if self.roster is not None else ())):
                row[key] = (before or {}).get(key) if same else None
            row["stages"] = dict(row["stages"] or {})
            # A roster's record is read while it runs: a member not lost and not over is never called missing in it.
            row["outcome"] = row["outcome"] or ("missing" if self.roster is None else "preparing")
            self.data["members"].append(row)
            if same:
                kept.add(row["key"])
        # A member lost at any stage stays lost across the door's invocations (a run made stage by stage is one
        # ensemble); the stage that lost it tries it again (:meth:`retry`).  THE BREAKAGE THIS PREVENTS (real case,
        # ArWen route, 2026-12-07): six members whose forecasts failed were dropped from ``missing`` when the
        # products stage reopened the record, so they were drawn from a one-frame forecast and named nowhere.
        for entry in prior.get("missing") or []:
            if any(m["key"] == entry.get("key") for m in self.data["members"]) and (
                    entry.get("stage") in (*PREP_STAGES, "mesh")
                    or (entry.get("key") in kept and entry.get("stage") != "plan")):     # every order is planned anew
                self.data["missing"].append(entry)
        self.receipt: dict[str, Any] = {"schema": RECEIPT_SCHEMA, "ensemble": str(self.path),
                                        "invocations": list(self._prior_receipt().get("invocations") or [])}

    def _prior(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if data.get("schema") == SCHEMA else {}
        except (OSError, ValueError):
            return {}

    def _prior_receipt(self) -> dict[str, Any]:
        try:
            return json.loads(self.receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def member(self, key: str) -> dict[str, Any]:
        return next(m for m in self.data["members"] if m["key"] == key)

    def lose(self, key: str, stage: str, reason: str) -> None:
        member = self.member(key)
        # A member whose own maps failed keeps its forecast, and stays in the ensemble's maps.
        if stage not in AFTER_FORECAST:
            member["outcome"] = "missing"
        self.data["missing"] = [m for m in self.data["missing"] if m["key"] != key]
        self.data["missing"].append({"key": key, "stage": stage, "reason": str(reason)[:600]})

    def keep(self, key: str) -> None:
        self.data["missing"] = [m for m in self.data["missing"] if m["key"] != key]
        if self.roster is not None and self.member(key)["outcome"] in ("preparing", "missing"):
            self.member(key)["outcome"] = "prepared"

    def retry(self, stages: Sequence[str]) -> list[str]:
        """Members lost at one of ``stages`` are tried again by the stage now running (a rerun of a stage is how a
        member it lost recovers); those lost earlier stay lost.  Returns the keys given back."""
        again = [m["key"] for m in self.data["missing"] if m.get("stage") in stages]
        self.data["missing"] = [m for m in self.data["missing"] if m.get("stage") not in stages]
        return again

    def alive(self) -> list[dict[str, Any]]:
        """The members with a forecast, or with one still to come.

        THE BREAKAGE THIS PREVENTS (24 Dec 2026): a region whose members' own maps all failed stopped before the
        ensemble's maps, and a member whose pool failed got no maps of its own, though every forecast was there."""
        lost = {m["key"] for m in self.data["missing"] if m.get("stage") not in AFTER_FORECAST}
        return [m for m in self.data["members"] if m["key"] not in lost]

    def save(self) -> None:
        for path, data in ((self.path, self.data), (self.receipt_path, self.receipt)):
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
            temporary.replace(path)


# ---------------------------------------------------------------------------
# the stages
# ---------------------------------------------------------------------------
def _start_downloads(planned, status) -> list[str]:
    """Every roster member's downloads, and its table boundaries' decode, beside the shared mesh (the one-member door
    starts its own the same way, :func:`regional_door._start_source_prefetch`); each member's preparation joins its own
    (:func:`_join_downloads`).  Returns the members whose downloads were started.

    THE WAIT THIS REMOVES: an ensemble built its mesh first and only then started the first member's download, though
    no download reads the mesh; a quick ensemble waits for nothing else in its first minute."""
    from . import regional_door

    started = []
    for request in [*(planned.get("outsides") or ()), *planned["members"]]:
        if not request.get("plan") or _prepared(request):       # a run given again: its starts are made
            continue
        namespace = _parse_member(regional_parser(), request["argv"])
        value = request["plan"]
        work = Path(value["paths"]["work"])
        (work / "logs").mkdir(parents=True, exist_ok=True)
        (work / "regional-plan.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        for series in _series(request):
            regional_door._start_one_prefetch(namespace, series, status)
        started.append(request["key"])
    return started


def _series(request) -> list[dict[str, Any]]:
    """The downloads a prepared member makes itself: its own door's series, or, blended over an outside run, the inside
    source's files alone, in the folder the blend looks for them."""
    from . import regional_door

    blended = request.get("blended")
    if not blended:
        return regional_door._met_series(request["plan"])
    inside = Path(request["plan"]["paths"]["init"]).parent / "blend" / "inside"
    value = {"paths": {**request["plan"]["paths"], "met": str(inside), "grib": str(inside / "grib")},
             "source": {"id": blended["inside"], "intermediate_row": blended["intermediate_row"]},
             "cycle": blended["cycle"], "lead_hours": blended["lead_hours"], "boundary_interval_hours": 1,
             "member": blended["member"], "member_rows": [] if blended["member"] is None else [blended["inside"]],
             **({"start_condensate": blended["start_condensate"]} if blended["start_condensate"] else {}),
             **({"source_cache": request["plan"]["source_cache"]} if request["plan"].get("source_cache") else {})}
    return [{**value, "hours": regional_door._start_series_hours(value)}]


def _blend_member(args, request, log: Path, env) -> int:
    """A member's start over its outside run's (``init-source --outside-init``, the region door's own blend stage):
    the inside source on a cut of the region inside its map, tapered into the outside start."""
    from . import regional_door
    from .global_ensemble import _cli

    plan, blended = request["plan"], request["blended"]
    init = Path(plan["paths"]["init"])
    if init.is_file():
        return 0
    cull = regional_door._generated(plan)["cull"]
    folder = init.parent / "blend"
    argv = ["init-source", "--source", blended["source"], "--cycle", blended["cycle"], "--out-dir", str(folder),
            "--grid", cull["grid"], "--static", cull["static"], "--outside-init",
            str(Path(request["edges_from"]) / "init" / "init.nc"), "--jobs", str(int(getattr(args, "workers", None) or 8))]
    for flag, value in (("--lead-hours", blended["lead_hours"] or None), ("--member", blended["member"]),
                        ("--outside-member", blended["outside_member"]),
                        ("--start-condensate", blended["start_condensate"]), ("--source-cache", plan.get("source_cache")),
                        ("--geog", None if args.geog is None else Path(args.geog).expanduser().absolute())):
        if value is not None:
            argv += [flag, str(value)]
    suite = regional_door._init_suite_argv(plan)
    if "--physics-suite" in suite:
        argv += ["--physics-suite", suite[suite.index("--physics-suite") + 1]]
    code = _cli(argv, log, env)
    if code != 0 or not (folder / "init.nc").is_file():
        return code or 1
    for path in sorted(folder.glob("init.nc*"), reverse=True):      # the start last: a whole init.nc has its records
        if path.is_file():
            path.replace(init.parent / path.name)
    shutil.rmtree(folder / "inside", ignore_errors=True)
    regional_door._sync_mesh_rows_to_init(Path(plan["paths"]["mesh"]) / "mesh-rows.json", init)
    return 0


def _join_downloads(request, status) -> None:
    """A member's downloads beside the mesh, ended before its own door looks for their files (a download that failed is
    made again by the door, as it always was)."""
    from . import regional_door

    for series in _series(request):
        regional_door._join_source_prefetch(Path(series["paths"]["met"]), status)


def _stop_downloads(planned) -> None:
    """The run is leaving before its preparation: what it started beside the mesh ends with it."""
    from . import regional_door

    for request in [*(planned.get("outsides") or ()), *planned["members"]]:
        for series in _series(request) if request.get("plan") else ():
            leftover = regional_door._PREFETCHES.pop(str(series["paths"]["met"]), None)
            if leftover is not None:
                leftover.cancel()


def _stage_mesh(args, planned, record: Record, status) -> dict[str, Any]:
    from . import regional_door

    run = Path(planned["run"])
    first = next(m for m in planned["members"] if m.get("plan"))
    namespace = _parse_member(regional_parser(), first["argv"])
    namespace.stage = "mesh"        # the shared mesh starts no member's download
    value = copy.deepcopy(first["plan"])
    value["paths"] = dict(value["paths"], work=str(run), mesh=str(run / "mesh"),
                          init=str(run / "mesh-stage" / "init.nc"))
    started = time.monotonic()
    result = regional_door._stage_mesh(namespace, value, status)
    if result["returncode"] != 0:
        raise RegionalEnsembleRefusal(f"the shared mesh stage exited {result['returncode']}; no member can run "
                                      f"without it (see {run / 'mesh'})")
    generated = regional_door._generated(value)
    # The GSL drag statistics beside the cull's grid, made once here: every member's forecast reads the same file
    # (regional_door._orographic_statistics), and members prepared at once would otherwise each build it.
    oro = regional_door._orographic_statistics(namespace, value, status)
    for request in planned["members"]:
        if oro is None and request.get("plan") and request.get("physics"):     # a later member's suite may read it
            oro = regional_door._orographic_statistics(
                namespace, {**value, "forecast_args": request["plan"]["forecast_args"]}, status)
    record.data["region"]["mesh"] = generated["cull"]["row"]
    linked = []
    for request in planned["members"]:
        if request.get("plan"):
            _link_request(planned, request)
            linked.append(request["key"])
    return {"returncode": 0, "reused": bool(result.get("reused")), "cull": generated["cull"],
            "orographic_statistics": None if oro is None else str(oro), "linked": linked,
            "seconds": round(time.monotonic() - started, 2)}


def prep_host_bytes(requests: Sequence[Mapping[str, Any]], condensate: str | None = None) -> int:
    """Host bytes each preparation is priced at: the companion's price when any of these starts takes the companion's
    cloud and precipitation (a REFS member's do unless ``--start-condensate source`` is given)."""
    from .packaged_intermediate import lending_rows
    if condensate == "companion":
        return PREP_HOST_BYTES_COMPANION
    lending = lending_rows() if condensate != "source" else frozenset()
    return (PREP_HOST_BYTES_COMPANION if any(request.get("row") in lending for request in requests)
            else PREP_HOST_BYTES)


def _link_request(planned, request) -> Path:
    """A member's ``mesh/``, its boundaries in its own folder or in the member's that makes them for it."""
    run, maker = Path(planned["run"]), request.get("edges_from")
    # (an outside run's folder is named whole: RUN / "members" / an absolute path is that path)
    return link_member_mesh(run / "mesh", Path(request["work_dir"]) / "mesh",
                            *(() if maker is None else (run / "members" / maker / "mesh",)))


def prep_jobs(requested: Any, todo: int, host_bytes: int = PREP_HOST_BYTES, reserve_bytes: int = 0) -> int:
    """Members prepared at once: ``--init-jobs N``, or auto = one per four cores, bounded by host RAM at
    ``host_bytes`` each (:data:`PREP_HOST_BYTES`, or :data:`PREP_HOST_BYTES_COMPANION` for companion condensate),
    after ``reserve_bytes`` held back for the forecasts that run beside the preparation (``--prepare-ahead``)."""
    from .global_ensemble import _available_host_bytes

    if requested not in (None, "", "auto"):
        jobs = int(requested)
        if jobs < 1:
            raise RegionalEnsembleRefusal("--init-jobs is a positive integer or auto")
        return min(jobs, max(1, todo))
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    jobs = max(1, min(todo, cores // 4))
    available = _available_host_bytes()
    if available is not None:
        jobs = max(1, min(jobs, max(0, available - int(reserve_bytes)) // host_bytes))
    return jobs


def _member_receipt(work: Path) -> dict[str, Any]:
    try:
        return json.loads((work / "regional-receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _stage_prep(args, planned, record: Record, stages: Sequence[str], status, env, ready=None,
                reserve_bytes: int = 0) -> dict[str, Any]:
    """Each member's intermediate, init and boundaries by the regional door in its own folder, several at once.

    ``ready`` (``--prepare-ahead``): called in this thread with each member's request the moment its start and its
    boundary receipt are written (a member already prepared first), in the order the members finish, so its forecast
    starts while the others are prepared; each member then records its ``clock`` (``prep_started_utc``,
    ``prep_finished_utc``).  ``reserve_bytes``: host bytes held back from ``--init-jobs auto`` for those forecasts."""
    from .global_ensemble import _cli, _log_reason, _utc_now

    # A member lost in an earlier preparation is tried again (a rerun of these stages is how a lost fetch recovers);
    # one lost to the plan or a later stage is not.
    retry = {m["key"] for m in record.data["missing"] if m.get("stage") in PREP_STAGES}
    wanted = {m["key"] for m in record.alive()} | retry
    # One preparation for each distinct start: the members that read another member's start wait for its owner's.
    readers: dict[str, list[Mapping[str, Any]]] = {}
    for request in planned["members"]:
        if request.get("plan"):
            readers.setdefault(request.get("start_from") or request["key"], []).append(request)
    todo = [request for request in planned["members"] if request.get("plan") and not request.get("start_from")
            and any(reader["key"] in wanted for reader in readers[request["key"]])]
    # A member whose start and boundaries are already in its folder is not prepared again.  THE BREAKAGE THIS
    # PREVENTS (real case, 2026-12-07): rerunning the preparation to recover one lost member fetched and composed all
    # fourteen again (about 200 s each), because a prepared member drops its source files once its boundaries exist.
    again = {request["key"] for request in todo if any(r["key"] in retry for r in readers[request["key"]])}
    from .regional_door import _boundaries_reach
    # THE BREAKAGE THIS PREVENTS (0.7.15, 23 Dec 2026): GEFS member 2 made for 3 h and ordered again for 6 h in its folder
    # kept its edges to 3 h, and the forecast was started for 3 h while ensemble.json said 6.
    held = [request for request in todo if request["key"] not in again and _prepared(request)
            and _boundaries_reach(_lbc_dir(request), request["plan"])]
    for request in held:
        for reader in readers[request["key"]]:
            _fill_paths(record.member(reader["key"]), reader)
            if record.roster is not None:
                record.keep(reader["key"])
    todo = [request for request in todo if request not in held]
    for request in todo:
        if request["key"] in again:
            # A lost preparation may have left half-written intermediates, which the intermediate door refuses to
            # reuse ("met holds intermediate hours; pass a fresh --out-dir", real case, 2026-12-07: a member whose
            # compose the host killed could never be prepared again).  Its downloads stay.
            _drop_spent_inputs(Path(request["work_dir"]), names=PARTIAL_INPUTS)
    for request in todo:
        if not (Path(request["work_dir"]) / "mesh").is_dir():
            _link_request(planned, request)
    words = (["--stage", stages[0]] if len(stages) == 1 else
             [item for name in regional_door_stages() if name not in stages and name != "mesh"
              for item in ("--skip", name)])
    jobs = prep_jobs(getattr(args, "init_jobs", "auto"), len(todo),
                     prep_host_bytes(todo, getattr(args, "start_condensate", None)), reserve_bytes)
    status.stage(stages[0], step_count=len(todo))
    started = time.monotonic()
    done = [0]
    clocks: dict[str, dict[str, str]] = {}
    if ready is not None:
        for request in held:
            for reader in readers[request["key"]]:
                if reader["key"] in wanted:
                    ready(reader)
    # The members that make boundaries others read go first (edges_from: a roster's members on one boundary run).
    outsides = list(planned.get("outsides") or ())
    if outsides and not set(PREP_STAGES) <= set(stages) and any(request.get("blended") for request in todo):
        raise RegionalEnsembleRefusal("this region reaches past the map of a member's start source, so that member is "
                                      "blended over an outside run and prepared whole; run the preparation stages "
                                      "together (leave --stage out, or skip none of " + ", ".join(PREP_STAGES) + ")")
    makers = {request["edges_from"] for request in todo if request.get("edges_from")}
    todo.sort(key=lambda request: request["key"] not in makers)
    waiting: list[Any] = []     # prepared starts whose boundaries another member is still making

    def settle(last: bool = False) -> None:
        """Hand on every waiting member whose boundaries are there.  ``last``: the preparation is over and some are
        not, because the member that made them was lost: the next member makes them in its place, in the folder all of
        them read, and is run whole."""
        while waiting:
            for request in [item for item in waiting if _prepared(item)]:
                waiting.remove(request)
                if ready is not None:
                    ready(request)
            if not (last and waiting):
                return
            request = waiting[0]
            if request.get("blended"):      # its outside run prepared, and yet no boundaries: nothing else makes them
                waiting.remove(request)
                record.lose(request["key"], "lbc", "the boundaries of its outside run were not made")
                continue
            log = Path(request["work_dir"]) / "logs" / "ensemble-boundaries.log"
            status.note(f"{request['key']}: makes the boundaries {request['edges_from']} did not")
            own = [word for word in request["argv"] if word != "--shared-edges"]
            rc = _cli([*own, *words], log, env)
            record.save()
            if rc != 0 or not _prepared(request):
                waiting.remove(request)
                record.lose(request["key"], "lbc", _member_reason(log, Path(request["work_dir"]))
                            or f"the boundaries it shares were not made (exit {rc})")

    def one(request):
        log = Path(request["work_dir"]) / "logs" / f"ensemble-{'-'.join(stages)}.log"
        began = time.monotonic()
        began_utc = _utc_now()
        if request.get("blended"):
            failed = outside_ready[request["edges_from"]].result()
            _join_downloads(request, status)
            if failed:
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text(f"woof hex: its outside run was not prepared: {failed}\n", encoding="utf-8")
            rc = 2 if failed else _blend_member(args, request, log, env)
            clocks[request["key"]] = {"prep_started_utc": began_utc, "prep_finished_utc": _utc_now()}
            return request, rc, round(time.monotonic() - began, 1), log
        shares = bool(request.get("edges_from")) and "lbc" in stages
        if request.get("roster_row"):
            _join_downloads(request, status)
        rc = (0 if shares and len(stages) == 1 else
              _cli([*request["argv"][:], *words, *(["--skip", "lbc"] if shares else [])], log, env))
        clocks[request["key"]] = {"prep_started_utc": began_utc, "prep_finished_utc": _utc_now()}
        return request, rc, round(time.monotonic() - began, 1), log

    def outside(maker) -> str:
        """An outside run's start and boundaries, once; why it failed, or ""."""
        if _prepared(maker):
            return ""
        _link_request(planned, maker)
        _join_downloads(maker, status)
        log = Path(maker["work_dir"]) / "logs" / f"ensemble-{'-'.join(stages)}.log"
        rc = _cli([*maker["argv"], *words], log, env)
        status.note(f"{maker['key']} ({maker['door']['row']} {maker['door']['source_cycle']}) "
                    f"{'+'.join(stages)} exited {rc}")
        if rc == 0 and _prepared(maker):
            _drop_spent_inputs(Path(maker["work_dir"]))
            return ""
        return _member_reason(log, Path(maker["work_dir"])) or f"exited {rc}"

    rows = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        # First in the queue, so a member never waits for an outside run no thread is left to make.
        outside_ready = {maker["work_dir"]: pool.submit(outside, maker) for maker in outsides}
        # With ``ready`` the members are taken as they finish; without, in plan order (as published).
        finishing = (pool.map(one, todo) if ready is None else
                     (future.result() for future in
                      concurrent.futures.as_completed([pool.submit(one, request) for request in todo])))
        for request, rc, seconds, log in finishing:
            done[0] += 1
            key = request["key"]
            mine = readers[key]
            receipt = _member_receipt(Path(request["work_dir"]))
            for reader in mine:
                member = record.member(reader["key"])
                for name, timing in (receipt.get("stages") or {}).items():
                    if name in PREP_STAGES and isinstance(timing, dict) and "seconds" in timing:
                        member["stages"][name] = timing["seconds"]
                _fill_paths(member, reader)
            rows[key] = {"returncode": rc, "seconds": seconds, "log": str(log)}
            if len(mine) > 1:
                rows[key]["start_read_by"] = [reader["key"] for reader in mine]
            if rc == 0:
                for reader in mine:
                    record.keep(reader["key"])
                if "lbc" in stages:
                    rows[key]["spent_bytes"] = _drop_spent_inputs(Path(request["work_dir"]))
            if rc != 0:
                failed = next((name for name in PREP_STAGES if (receipt.get("stages") or {}).get(name, {}).get(
                    "outcome") in ("failed", "running")), stages[0])
                reason = (receipt.get("refused") or receipt.get("failed")
                          or _member_reason(log, Path(request["work_dir"])) or f"the {failed} stage exited {rc}")
                for reader in mine:
                    if reader["key"] in wanted:
                        record.lose(reader["key"], failed, reason)
            status.step(done[0], note=f"{key} {'+'.join(stages)} exited {rc} in {seconds} s")
            if ready is not None:
                for reader in mine:
                    record.member(reader["key"])["clock"] = dict(clocks.get(key) or {})
            record.save()
            if rc == 0 and request.get("edges_from"):
                waiting.append(request)
            elif ready is not None and rc == 0 and _prepared(request):
                for reader in mine:
                    if reader["key"] in wanted:
                        ready(reader)
            settle()
        settle(last=True)
    return {"jobs": jobs, "members": rows, "already_prepared": [request["key"] for request in held],
            "seconds": round(time.monotonic() - started, 1)}


#: The first words of a door's or the engine's own refusal line.
REFUSAL_PREFIXES = ("woof hex: ", "woof: ")


#: A door line that starts like a refusal but is not one: the engine's version banner, in each of its three forms
#: (``-- installed wheel at``, ``-- editable source at``, ``-- source tree at``).  THE BREAKAGE THIS PREVENTS
#: (2026-12-07): with no network both members of an editable install were recorded with the
#: banner "gpuwm 3.0.12 -- editable source at ...", the one form the pattern missed.
_NOT_A_REASON = re.compile(r" -- (?:installed wheel|editable source|source tree) at |VERSION IS BORROWED")
#: The last line of a Python traceback: ``SomeError: what happened`` or ``package.module.Missing: what happened``.
_ERROR_LINE = re.compile(r"^(?:(?:[A-Za-z_]\w*\.)+[A-Z]\w*|[A-Za-z_]\w*(?:Error|Exception|Refusal|Refused)\w*): \S")
#: The member door's stage logs, which hold the engine's own error when the door printed only an exit code.
STAGE_LOGS = ("met/*.log", "lbc-met/*.log", "init/*.log", "logs/*.log")


def _last_line(path: Path, pattern: re.Pattern, skip: re.Pattern | None = None) -> str:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace")[-40000:].splitlines()
    except (OSError, TypeError):
        return ""
    for line in reversed(lines):
        if pattern.search(line) and not (skip and skip.search(line)):
            return line.strip()
    return ""


def _member_reason(log: Path, work: Path | None = None) -> str:
    """Why a member's preparation stopped, in the words of whatever stopped it.

    In order: the last line the member door or the engine printed as its refusal (``woof hex: ...``, never the
    engine's version banner); the last error line of the member's own stage logs, newest first (the engine compose
    writes its error there and the door prints only its exit code); the last error line of the door log; else the
    shared reader's pick.  THE BREAKAGES THIS PREVENTS (real case, 2026-12-07): a member refused by the engine's
    memory price was recorded as "COMPOSE rrfs-ens over the 369 x 279 box, 7 hours", a progress line printed after
    it; and three members whose compose the host killed (exit -9, written only to ``met/source-intermediate.log``) were
    recorded with the engine's version banner."""
    from .global_ensemble import _log_reason

    refusal = re.compile("^(?:" + "|".join(re.escape(p) for p in REFUSAL_PREFIXES) + ")")
    reason = _last_line(log, refusal, _NOT_A_REASON)
    if reason:
        return reason
    if work is not None:
        logs = sorted({p for pattern in STAGE_LOGS for p in Path(work).glob(pattern) if p != Path(log)},
                      key=lambda p: p.stat().st_mtime, reverse=True)
        for path in logs:
            reason = _last_line(path, _ERROR_LINE, _NOT_A_REASON)
            if reason:
                return reason
    return _last_line(log, _ERROR_LINE, _NOT_A_REASON) or _log_reason(log)


#: A member's downloaded and decoded source, spent once its start and boundaries are written.
SPENT_INPUTS = ("met", "lbc-met", "grib")


#: What a lost preparation leaves that its next attempt must not find (its downloads are kept for it).
PARTIAL_INPUTS = ("met", "lbc-met")


def _drop_spent_inputs(work: Path, names: Sequence[str] = SPENT_INPUTS) -> int:
    """Delete a prepared member's source files and intermediates (its init and boundary files stay); bytes freed.

    THE BREAKAGE THIS PREVENTS (real case, 2026-12-07): one HRRR member's intermediates were 13 GB and an RRFS
    member's GRIB and intermediates 4.4 GB, kept beside starts of 0.4 GB; fourteen members filled the scratch disk
    other runs share.  Rerunning ``--stage intermediate`` fetches and decodes them again."""
    freed = 0
    for name in names:
        folder = work / name
        if folder.is_dir() and not folder.is_symlink():
            freed += sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
            shutil.rmtree(folder, ignore_errors=True)
    return freed


def _prepared(request: Mapping[str, Any]) -> bool:
    """Whether a member's start and finished boundaries are in its folder (what its forecast reads)."""
    paths: dict[str, Any] = {}
    _fill_paths(paths, request)
    return bool(paths.get("init") and Path(paths["init"]).is_file() and paths.get("lbc_dir")
                and (Path(paths["lbc_dir"]) / "lbc-door-receipt.json").is_file())


def _start_dir(request: Mapping[str, Any]) -> Path:
    """The member folder that holds a member's start and boundaries: its own, or the one it shares."""
    return Path(request.get("start_dir") or request["work_dir"])


def _fill_paths(member: dict[str, Any], request: Mapping[str, Any]) -> None:
    """A member's start and boundary folder, from its own plan and its own cull receipt."""
    member["init"] = request["plan"]["paths"]["init"]
    try:
        member["lbc_dir"] = json.loads(_receipt_path(_start_dir(request) / "mesh").read_text(
            encoding="utf-8"))["cull"]["lbc_dir"]
    except (OSError, ValueError, KeyError, RegionalEnsembleRefusal):
        member["lbc_dir"] = None
    try:        # the plan its preparation ran, which may have found a newer GFS cycle than the plan made before it
        made = json.loads((_start_dir(request) / "regional-plan.json").read_text(encoding="utf-8"))
        member["edges"] = _edges_row(made, member.get("boundary_member"))
    except (OSError, ValueError):
        pass


def _lbc_dir(request: Mapping[str, Any]) -> Path:
    paths: dict[str, Any] = {}
    _fill_paths(paths, request)
    return Path(paths["lbc_dir"])


def regional_door_stages() -> tuple[str, ...]:
    from .regional_door import STAGES as DOOR_STAGES
    return DOOR_STAGES


def _capture_forecast_argv(args, request) -> list[str]:
    """The forecast-door words the regional door gives this member's forecast stage (its own --init, --lbc-dir,
    --init-source, start and length), taken from the door itself so the two never drift apart."""
    from . import regional_door

    namespace = _parse_member(regional_parser(), request["argv"])
    value = json.loads((_start_dir(request) / "regional-plan.json").read_text(encoding="utf-8"))
    # The start and the edges are the ones made; the length, the frames and the forecast's own words are this order's.
    value.update({name: request["plan"][name] for name in ("hours", "stop_time", "history_every_minutes", "forecast_args")
                  if name in request["plan"]})
    captured: list[list[str]] = []

    class Quiet:
        @staticmethod
        def note(text: str) -> None:
            pass

    original = regional_door._cli
    regional_door._cli = lambda argv, status: captured.append([str(item) for item in argv]) or 0
    try:
        regional_door._stage_forecast(namespace, value, Quiet)
    finally:
        regional_door._cli = original
    if not captured:
        raise RegionalEnsembleRefusal(f"{request['key']}: the regional door wrote no forecast command")
    return captured[0]


#: Forecast-door flags that differ from member to member; every other flag is the group's.
PER_MEMBER_FLAGS = ("--init", "--lbc-dir", "--init-source", "--start-time", "--hours", "--out", "--scratch",
                    "--orographic-statistics")


def _flag(argv: Sequence[str], name: str) -> str | None:
    from .global_ensemble import _forecast_flag
    return _forecast_flag(argv, name)


def _shared_flags(argv: Sequence[str]) -> list[str]:
    out, skip = [], False
    for token in argv:
        if skip:
            skip = False
            continue
        if token in PER_MEMBER_FLAGS:
            skip = True
            continue
        if token.split("=", 1)[0] in PER_MEMBER_FLAGS:
            continue
        out.append(token)
    return out


def _ensemble_args(args):
    """The ensemble's own arguments as the global group queue reads them: ``--devices`` are the cards it may use."""
    ensemble = copy.copy(args)
    ensemble.devices = getattr(args, "samehost_devices", None)
    return ensemble


def _stage_recentre(args, record: Record, status, env) -> dict[str, Any]:
    """Every member that ran, recentred in place on ``--recenter-on`` (woof.hex.recentre): one process on the card,
    reading only ensemble.json and the paths in it.  It is all members or none: a member left unrecentred would run
    while the command line says it was recentred, so a refusal stops the ensemble (exit 2) before any forecast."""
    from .cli import run_stage

    record.save()
    argv = ["recentre", "--analysis", str(Path(args.recenter_on).expanduser().absolute()),
            "--ensemble", str(record.run), "--recenter-humidity", args.recenter_humidity or "relative"]
    status.note("woof hex " + " ".join(argv))
    code = run_stage(argv, env)
    if code != 0:
        raise RegionalEnsembleRefusal(f"the recentre stage exited {code} (its line above names why); no member runs "
                                      "unrecentred under --recenter-on")
    return {"returncode": 0, "receipt": str(record.run / "recentre-receipt.json")}


def _stage_forecast(args, planned, record: Record, status, env, live: bool = False) -> dict[str, Any]:
    """Every prepared member's forecast on the group queue.  ``live`` (the products stage follows in this invocation):
    each member's maps are drawn hour by hour while its group integrates, by a first look per member
    (global_ensemble.member_looks) into the tree, case and labels of its full pass (:func:`_look_words`)."""
    from .global_ensemble import EnsembleDoorError, forecast_prefix, run_forecasts, validate_member_bindings
    from .recentre import sha256 as file_sha256

    run = Path(planned["run"])
    requests = {r["key"]: r for r in planned["members"] if r.get("plan")}
    record.retry(("forecast", *AFTER_FORECAST))
    ready, argvs, recentred = [], {}, {}
    wanted = file_sha256(Path(args.recenter_on).expanduser()) if getattr(args, "recenter_on", None) else None
    for member in record.alive():
        request = requests.get(member["key"])
        if request is None:
            continue
        argv = _member_forecast_argv(args, record, request, member, wanted, recentred)
        if argv is None:
            continue
        argvs[member["key"]] = argv
        ready.append(member)
    if not ready:
        _refuse_no_member(record)
    shapes = _GroupShapes(args, planned, record, env)
    for member in list(ready):
        if not shapes.admit(member, argvs[member["key"]]):
            ready.remove(member)
    if not ready:
        _refuse_no_member(record)
    value, rows_file, levels = shapes.first["value"], shapes.first["rows_file"], shapes.first["levels"]
    members = [shapes.roster(member, argvs[member["key"]], recentred) for member in ready]
    if live:
        grid = _products_grid(planned)
        for roster, member in zip(members, ready):
            roster.update(_look_words(args, planned, record, member, grid))
    ensemble_args = _ensemble_args(args)
    expected = [{"run_id": key, "member": request["member"], "forecast_physics": request.get("physics"),
                 "edges": _edges_member(request), "provenance": _provenance(request),
                 "roster_stochastic": record.member(key).get("roster_stochastic")} for key, request in requests.items()]
    _member_stochastic(args, expected, _ordered(planned))
    _member_stochastic(args, members, _ordered(planned))
    validate_member_bindings(members, RegionalEnsembleRefusal)
    group_env = shapes.first["env"]
    prefix = forecast_prefix(run / "ensemble")
    started = time.monotonic()
    with _pool_beside(args, record, value, ensemble_args, group_env) as pool:
        try:
            # THE BREAKAGE THIS PREVENTS (a production run, woof hex 0.7.8, REFS 17 Dec 06Z m001-m003,
            # 220 km region, 6 h): live=False here, so no member had a map until the forecast's last output time; the
            # 2,006 maps came from a 330 s products stage after a 705 s run.
            result = run_forecasts(value, members, ensemble_args, status, group_env, live=live, ensemble=expected,
                                   prefix=prefix, mesh_kind="point-cull")
        except EnsembleDoorError as error:
            raise RegionalEnsembleRefusal(str(error)) from None
        recorded = _record_forecasts(value, members, ensemble_args, status, group_env, record, result, prefix,
                                     rows_file, levels, started, sized_by=expected, live=live)
        recorded.update(pool.close())
    return recorded


class _pool_beside:
    """A roster's member pools beside its forecasts (:class:`woof.hex.member_pool.PoolBeside`); nothing for an ensemble
    of one source row's members (``--members``), whose run is unchanged."""

    def __init__(self, args, record: "Record", value, ensemble_args, env):
        self.record, self.beside = record, None
        lattice = getattr(args, "_pool_lattice", None)
        if record.roster is None or lattice is None:
            return
        from .global_ensemble import forecast_devices
        from .member_pool import PoolBeside

        members = [m for m in record.data["members"] if not m.get("refused")]
        for member in members:
            if not member.get("init"):      # its start is where its own plan puts it, whether or not it is made yet
                member["init"] = str(Path(member["work_dir"]) / "init" / "init.nc")
        self.beside = PoolBeside(record.run, record.roster, members, grid=Path(value["paths"]["grid"]),
                                 lattice=lattice, env=env, card=forecast_devices(ensemble_args.devices)[0])

    def __enter__(self):
        if self.beside is not None and self.beside.process is None:
            self.beside.start()
        return self

    def close(self) -> dict[str, Any]:
        """Every hour written, and each member's pool and record filed."""
        if self.beside is None:
            return {}
        lost = [m["key"] for m in self.record.data["missing"]]
        for key, pool in self.beside.finish(lost).items():
            self.record.member(key)["pool"] = pool
            if pool.get("error") and key not in lost:
                self.record.data["missing"].append({"key": key, "stage": "pool", "reason": pool["error"][:600]})
        write_roster_records(self.record)
        return {"pool": {"log": str(self.beside.log), "receipt": str(self.beside.run / "member-pool.json")}}

    def __exit__(self, *exc):
        if self.beside is not None:
            self.beside.stop()


def write_roster_records(record: "Record") -> None:
    """``members/<id>/roster-member.json`` of every row, in the form woof files a regional member's."""
    if record.roster is None:
        return
    from .member_pool import write_record

    for member in record.data["members"]:
        write_record(record.roster, {**member, "outcome": member.get("outcome") if member.get("forecast")
                                     or any(m["key"] == member["key"] for m in record.data["missing"]) else None},
                     Path(member["work_dir"]))


def prepare_ahead(args, stages: Sequence[str]) -> bool:
    """Whether this invocation prepares the members and runs their forecasts at once (the default;
    ``--no-prepare-ahead`` does not): only when it runs both the preparation and the forecast, with no recentre between
    them."""
    from .global_ensemble import prepares_ahead

    return (prepares_ahead(args) and "forecast" in stages and "recentre" not in stages
            and any(name in PREP_STAGES for name in stages))


def _forecast_host_reserve(args, planned) -> int:
    """Host bytes one forecast process per card holds (global_ensemble.member_host_bytes on the shared cull), held
    back from the preparation's ``--init-jobs auto`` while forecasts run beside it; 0 when the cull cannot be read."""
    from .global_ensemble import forecast_devices, member_host_bytes
    from .mesh_rows import _dimensions

    try:
        grid = json.loads(_receipt_path(Path(planned["run"]) / "mesh").read_text(encoding="utf-8"))["cull"]["grid"]
        cells = int(_dimensions(Path(grid))["nCells"])
        forecast = ["forecast", *[str(item) for item in (planned.get("shape") or {}).get("forecast_args") or ()]]
        cards = len(forecast_devices(getattr(args, "samehost_devices", None)))
    except (OSError, ValueError, KeyError, TypeError, MpasPortError):
        return 0
    return member_host_bytes({"commands": {"forecast": forecast}, "mesh": {"cells": cells}}) * max(1, cards)


def _stage_prep_ahead(args, planned, record: Record, prep: Sequence[str], status, env, live: bool = False):
    """The default (``--no-prepare-ahead`` turns it off): every member's preparation (:func:`_stage_prep`) and the
    forecast group queue at once.  Each member goes on the queue (:class:`global_ensemble.ForecastsBeside`, which runs
    :func:`global_ensemble.run_forecasts` on a member queue) the moment its start and boundary receipt are written, so
    the first forecasts run while later members are still fetched, decoded and interpolated, instead of after the last
    member's preparation.  The checks are the forecast stage's own, member by member: the first member that arrives
    names the group's forecast flags, runtime rows and levels; a later member that differs is lost by name.  Each
    member's stochastic identity is sized by every member planned to run (the forecast stage sizes it by those
    prepared; the two agree whenever every member is prepared).  Host memory: the preparation's ``--init-jobs auto``
    is priced at :data:`PREP_HOST_BYTES` as without the flag, after one forecast process per card is held back.

    ``live`` (the products stage follows in this invocation): each member's maps are drawn while its group
    integrates, as in :func:`_stage_forecast`.

    Returns ``(the preparation's result, the forecast's result)``; every member records its ``clock``."""
    from .global_ensemble import (EnsembleDoorError, ForecastsBeside, LockedStatus, forecast_prefix,
                                  validate_member_bindings)

    run = Path(planned["run"])
    status = LockedStatus(status)
    record.retry(("forecast", *AFTER_FORECAST))
    again = {m["key"] for m in record.data["missing"] if m.get("stage") in PREP_STAGES}
    alive = {m["key"] for m in record.alive()} | again
    expected = [{"run_id": request["key"], "member": record.member(request["key"])["member"],
                 "forecast_physics": request.get("physics"), "edges": _edges_member(request),
                 "roster_stochastic": record.member(request["key"]).get("roster_stochastic"),
                 "provenance": _provenance(record.member(request["key"]))}
                for request in planned["members"] if request.get("plan") and request["key"] in alive]
    _member_stochastic(args, expected, _ordered(planned))
    validate_member_bindings(expected, RegionalEnsembleRefusal)    # before any download, not after the last one
    ensemble_args = _ensemble_args(args)
    prefix = forecast_prefix(run / "ensemble")
    shapes = _GroupShapes(args, planned, record, env)
    group: dict[str, Any] = {"beside": None, "pool": None}
    members: list[dict[str, Any]] = []
    recentred: dict[str, Any] = {}

    def arrive(request) -> None:
        member = record.member(request["key"])
        argv = _member_forecast_argv(args, record, request, member, None, recentred)
        if argv is None:
            return
        if not shapes.admit(member, argv):
            return
        if group["beside"] is None:
            group.update(shapes.first)
            group["beside"] = ForecastsBeside(group["value"], ensemble_args, status, group["env"], ensemble=expected,
                                              live=live, mesh_kind="point-cull", prefix=prefix)
            group["pool"] = _pool_beside(args, record, group["value"], ensemble_args, group["env"]).__enter__()
        roster = shapes.roster(member, argv, recentred)
        if live:
            roster.update(_look_words(args, planned, record, member, _products_grid(planned)))
        _member_stochastic(args, [roster], _ordered(planned))
        members.append(roster)
        group["beside"].put(roster)

    try:
        prepared = _stage_prep(args, planned, record, prep, status, env, ready=arrive,
                               reserve_bytes=_forecast_host_reserve(args, planned))
    except BaseException:
        if group["pool"] is not None:
            group["pool"].__exit__()
        raise
    finally:
        if group["beside"] is not None:
            group["beside"].close()
    prepared["prepared_ahead"] = True
    beside = group["beside"]
    if beside is None:
        _refuse_no_member(record)
    with group["pool"] as pool:
        try:
            result = beside.join()
        except EnsembleDoorError as error:
            raise RegionalEnsembleRefusal(str(error)) from None
        forecast = _record_forecasts(group["value"], members, ensemble_args, status, group["env"], record, result,
                                     prefix, group["rows_file"], group["levels"], beside.began, sized_by=expected,
                                     live=live)
        forecast.update(pool.close())
    forecast["prepared_ahead"] = True
    return prepared, forecast


def _member_forecast_argv(args, record: Record, request, member, wanted, recentred) -> list[str] | None:
    """One member's forecast-door words, or None when its start, boundaries or recentre are not there (the member is
    then recorded as lost, with the stage and reason)."""
    from .recentre import recentred_on

    if not (member.get("init") and member.get("lbc_dir")):
        _fill_paths(member, request)
    lbc_receipt = Path(member["lbc_dir"] or "/nonexistent") / "lbc-door-receipt.json"
    if not (member.get("init") and Path(member["init"]).is_file() and lbc_receipt.is_file()):
        record.lose(member["key"], "lbc" if member.get("init") and Path(member["init"]).is_file() else "init",
                    "its prepared start or boundaries are not in its folder; run the prep stages first")
        return None
    recentred[member["key"]] = recentred_on(member, wanted)
    if wanted and recentred[member["key"]] is None:
        record.lose(member["key"], "forecast", f"--recenter-on {args.recenter_on}: its start is not the one a "
                    "recentre on that analysis wrote; run --stage recentre first")
        return None
    try:
        return _capture_forecast_argv(args, request)
    except (MpasPortError, OSError, ValueError) as error:
        record.lose(member["key"], "forecast", str(error))
        return None


def _refuse_no_member(record: Record):
    record.save()
    raise RegionalEnsembleRefusal("no member has a prepared start and boundaries; every member is missing: "
                                  + "; ".join(f"{m['key']}: {m['reason']}" for m in record.data["missing"][:6]))


def _lose_flags(record: Record, member, argv) -> None:
    record.lose(member["key"], "forecast", "its forecast flags differ from the ensemble's first member's "
                f"({' '.join(_shared_flags(argv))})")


def _same_levels(record: Record, member, levels: int) -> bool:
    """Whether a member's start has the group's levels; a member whose start does not is recorded as lost."""
    from .regional_door import _init_levels

    own = _init_levels(Path(member["init"]))
    if own is not None and own != levels:
        record.lose(member["key"], "forecast", f"its start has {own} levels and the group's {levels}")
        return False
    return True


class _GroupShapes:
    """The forecast plan, runtime rows and levels the members of one physics share, made from the first of them that is
    ready.  An ensemble with one physics has one; with --member-physics each suite has its own on the shared mesh."""

    def __init__(self, args, planned, record: Record, env):
        self.args, self.planned, self.record, self.env = args, planned, record, env
        self.kinds: dict[str, dict[str, Any]] = {}
        self.first: dict[str, Any] = {}

    def admit(self, member, argv: Sequence[str]) -> bool:
        """Whether the member runs on the shape of its physics; one that differs is recorded as lost, by name."""
        kind = member.get("physics_suite") or ""
        shape = self.kinds.get(kind)
        if shape is None:
            value, rows_file, levels = _group_value(self.args, self.planned, self.record, argv, member["init"], kind)
            shape = self.kinds[kind] = {"shared": _shared_flags(argv), "value": value, "rows_file": rows_file,
                                        "levels": levels, "env": _group_env(self.env, rows_file)}
            self.first = self.first or shape
        elif _shared_flags(argv) != shape["shared"]:
            _lose_flags(self.record, member, argv)
            return False
        return _same_levels(self.record, member, shape["levels"])

    def roster(self, member, argv, recentred) -> dict[str, Any]:
        """The member as the group queue reads it, with its physics' own plan when the ensemble mixes them."""
        row = _roster_member(member, argv, recentred)
        kind = member.get("physics_suite")
        if kind:
            shape = self.kinds[kind]
            row.update(forecast_physics=kind, forecast_value=shape["value"], forecast_env=shape["env"])
        return row


def _group_value(args, planned, record: Record, first: Sequence[str], first_init,
                 physics: str = "") -> tuple[dict[str, Any], Path, int]:
    """The forecast plan the group queue reads, from the first member's forecast words and start; the shared runtime
    rows stamped from that start, and its levels.  ``physics``: the suite of a mixed-physics group, whose rows are a
    copy of the shared ones, since a suite's start can have levels of its own."""
    from .mesh_rows import _dimensions
    from .regional_door import _init_levels, _sync_mesh_rows_to_init

    run = Path(planned["run"])
    # One runtime row file for the group (the roster binds one mesh): the shared rows stamped from the first init;
    # every member's own stamped rows must say the same levels, or it cannot share the group's binding.
    rows_file = run / "mesh" / "mesh-rows.json"
    if physics and rows_file.is_file():
        own = rows_file.with_name(f"mesh-rows.{re.sub(r'[^A-Za-z0-9_.-]', '-', physics)}.json")
        shutil.copyfile(rows_file, own)
        rows_file = own
    stamped = _sync_mesh_rows_to_init(rows_file, Path(first_init))
    levels = _init_levels(Path(first_init)) or int(stamped.get("n_levels") or 55)
    grid = _flag(first, "--grid")
    cull_row = _flag(first, "--mesh")
    value = {"paths": {"work": str(run), "grid": grid}, "commands": {"forecast": list(first)},
             "mesh": {"cells": int(_dimensions(Path(grid))["nCells"]), "id": cull_row, "runtime_name": cull_row,
                      "kind": "point-cull"},
             "vertical": {"n_vert_levels": int(levels)}, "source": planned["start_row"],
             "cycle": getattr(args, "cycle", None), "row": {"id": record.data["region"].get("mesh")}}
    return value, rows_file, levels


def _provenance(member) -> dict[str, Any]:
    if member.get("provenance"):        # a roster row's own (its source names the start and the boundary run)
        return dict(member["provenance"])
    return {"source": member["row"], "source_cycle": member["source_cycle"], "source_member": member["member"],
            "lead_hours": member["lead_hours"], "lag_hours": member["lag_hours"], "valid_time": member["valid_time"]}


def _roster_member(member, argv, recentred) -> dict[str, Any]:
    """A member as the group queue reads it: its own start, boundaries, clocks and provenance."""
    return {"run_id": member["key"], "member": member["member"], "init": member["init"],
            "lbc_dir": member["lbc_dir"],
            "init_source": (member["init_source"] if member.get("blended") else _flag(argv, "--init-source"))
                           + (f"; recentred on {recentred[member['key']]}"
                                                           if recentred.get(member["key"]) else ""),
            "start_time": _flag(argv, "--start-time"), "hours": float(_flag(argv, "--hours")),
            "history_from_minutes": member.get("history_from_minutes") or 0, "provenance": _provenance(member),
            "edges": member.get("boundary_member"),
            **({"roster_stochastic": member["roster_stochastic"]} if member.get("roster_stochastic") is not None else {})}


def _ordered(planned) -> list[dict[str, Any]]:
    """Every member of the order, for ``_member_stochastic``'s size.

    THE BREAKAGE THIS PREVENTS (0.7.15): of two members one was lost at the preparation, or refused when the order was
    planned (HRRR for 60 h beside a GEFS member), and the other then ran without its random physics: the same member was
    another forecast, depending on what became of its partner."""
    return [{"member": request["member"]} for request in planned["members"]]


def _member_stochastic(args, members, sized_by) -> None:
    """Each member's stochastic identity, sized by ``sized_by`` (every member of the order, :func:`_ordered`)."""
    from .stochastic import ensemble_seed, member_number, member_options, object_options

    try:
        options = object_options(getattr(args, "stochastic", None))
    except ValueError as error:
        raise RegionalEnsembleRefusal(str(error)) from None
    if "member" in options:
        raise RegionalEnsembleRefusal("ensemble stochastic member identity comes from the member roster")
    own_seed = options.pop("seed", None)
    for m in members:
        if m.get("roster_stochastic") is not None:      # a roster row names its own: null runs none
            m["stochastic"] = dict(m["roster_stochastic"])
            continue
        seed = ensemble_seed(own_seed, getattr(args, "stochastic_seed", None), start_time=m["provenance"]["valid_time"])
        identity = (m["member"] if m["member"] is not None and not m["provenance"]["lag_hours"]
                    else member_number(m["run_id"]))
        m["stochastic"] = member_options(identity, seed=seed, source_members=len({x["member"] for x in sized_by}),
                                         ensemble_size=len(sized_by), **options)
        m["ordered_members"] = len(sized_by)        # the queue sets the stream again (global_ensemble._bind_stochastic)


def _group_env(env, rows_file: Path) -> dict[str, str]:
    return {**env, "WOOF_HEX_MESH_ROWS": os.pathsep.join(filter(None, [str(rows_file),
                                                                        os.environ.get("WOOF_HEX_MESH_ROWS")]))}


def _record_forecasts(value, members, ensemble_args, status, group_env, record: Record, result, prefix: str,
                      rows_file: Path, levels: int, started: float, sized_by=None, live: bool = False) -> dict[str, Any]:
    """Each failed member again alone, then every member's forecast, group, card, outcome and live look receipt
    (``live_frames``, None when no live draw rendered a frame) into the record.  ``sized_by``: the ensemble the
    stochastic identities are sized by (default ``members``); ``live``: the retry draws live as the first try did."""
    from .global_ensemble import (EnsembleDoorError, MEMBER_RETRIES, forecasts_to_try_again, history_hours,
                                  run_forecasts)

    try:
        retry = None
        for attempt in range(2, 3 + MEMBER_RETRIES):
            failed = forecasts_to_try_again(members, attempt)
            if not failed:
                break
            reasons = {m["run_id"]: _forecast_reason(m) for m in failed}
            for m in failed:
                for key in ("forecast_returncode", "forecast_error", "group", "card", "forecast", "live_frames",
                            "first_look"):
                    m.pop(key, None)
            status.note("forecast retry, each member alone: " + ", ".join(m["run_id"] for m in failed))
            again = run_forecasts(value, failed, ensemble_args, status, group_env, live=live,
                                  ensemble=members if sized_by is None else sized_by,
                                  group_size=1, prefix=f"{prefix}r{attempt - 1}-", mesh_kind="point-cull")
            again["first_reasons"] = reasons
            if retry is not None:
                again.update(groups=[*retry["groups"], *again["groups"]],
                             first_reasons={**reasons, **retry["first_reasons"]})
            retry = again
    except EnsembleDoorError as error:
        raise RegionalEnsembleRefusal(str(error)) from None
    seconds = {row["group"]: row["seconds"] for row in result["groups"] + ((retry or {}).get("groups") or [])
               if "group" in row}
    for m in members:
        member = record.member(m["run_id"])
        member.update(forecast=m.get("forecast"), group=m.get("group"), card=m.get("card"),
                      stochastic={key: m["stochastic"].get(key) for key in ("sppt", "skeb", "seed", "member")},
                      live_frames=m.get("live_frames"))
        member["stages"]["forecast"] = seconds.get(m.get("group"))
        if m.get("forecast_started_utc"):     # --prepare-ahead: the member's group's own clock
            member.setdefault("clock", {}).update(forecast_started_utc=m["forecast_started_utc"],
                                                  forecast_finished_utc=m["forecast_finished_utc"])
        if m.get("forecast_returncode") == 0:
            member["outcome"] = "ran"
            record.keep(m["run_id"])
        else:
            record.lose(m["run_id"], "forecast", _forecast_reason(m)
                        or f"forecast exited {m.get('forecast_returncode')} with {history_hours(m.get('forecast'))} "
                        "frames")
    return {"members_per_group": result["members_per_group"], "cards": result["cards"],
            "cards_per_member": result["cards_per_member"], "groups": result["groups"], "retry": retry,
            "mesh_rows": str(rows_file), "levels": levels, "seconds": round(time.monotonic() - started, 1)}


def _forecast_reason(member: Mapping[str, Any]) -> str:
    """Why a member's forecast stopped: the last error line of its own traceback (``<forecast>/member-traceback.log``),
    else of its group's log, else the shared reader's pick.  THE BREAKAGE THIS PREVENTS (2026-12-07): a member lost to
    a missing NetCDF bridge was recorded as "# this line repeats; a second clone into it just errors.", a line of the
    remedy text printed under the error."""
    from .global_ensemble import _log_reason

    for path in (Path(member["forecast"]) / "member-traceback.log" if member.get("forecast") else None,
                 member.get("forecast_log")):
        reason = _last_line(path, _ERROR_LINE, _NOT_A_REASON) if path else ""
        if reason:
            return reason
    return _log_reason(member.get("forecast_log")) or member.get("forecast_error") or ""


def _member_brand(args, value) -> list[str]:
    """``--brand`` for one member's maps: a labelled row's member words (:func:`regional_door.member_brand_argv`), and
    for a deterministic extra (``rrfs``, ``hrrr``, ``rrfs-l06``, ...) the row's own model words, the region's spacing
    and its own cycle and lead (``WOOF Hex · Region 3 km · Init HRRR 6 Dec 2026 18Z +6h``).

    THE BREAKAGE THIS PREVENTS (real case 2026-12-07): the rrfs, hrrr and lagged
    extras read the run brand ``Region 2.5 km · Init 7 Dec 2026 00Z``, so four of the fourteen members named neither
    their model nor, for the -l06 ones, their cycle.  Only ``--members`` takes this path; a one-member region keeps
    its brand word for word."""
    from datetime import datetime

    from .regional_door import member_brand_argv

    brand = member_brand_argv(args, value)
    if brand or getattr(args, "brand", None) or value.get("parent"):
        return brand
    from .init_sources import load_table, resolve_source
    from .products_door import _source_short_name, default_brand

    try:
        row = resolve_source(load_table(), value["source"]["id"], coverage="limited_area")
        cycle = datetime.strptime(value["cycle"], "%Y-%m-%dT%H").strftime("%Y-%m-%d_%H:%M:%S")
        spacing = float(value["fine_dx_m"]) / 1000.0
    except Exception:  # noqa: BLE001 - the words are a label; the receipt holds the record
        return []
    source = _source_short_name(str(row.get("display_name") or "")) or str(row["id"]).upper()
    text = default_brand(shape="region", spacing_km=spacing, source=source, start=cycle)
    lead = int(value.get("lead_hours") or 0)
    return ["--brand", text + (f" +{lead}h" if lead else "")]


def _products_grid(planned) -> str:
    """The grid every member's maps are drawn on: the shared cull's, as the first planned member's cull receipt
    names it."""
    first = next(m for m in planned["members"] if m.get("plan"))
    return json.loads(_receipt_path(Path(first["work_dir"]) / "mesh").read_text(encoding="utf-8"))["cull"]["grid"]


def member_products_case(record: Record, grid: str, member: Mapping[str, Any]) -> str:
    """The case folder of one member's maps (the cull's registered row and the member's start), named by both its live
    look beside the forecast and its full products pass, so the two write one tree (``RUN/members/<key>/products/
    <case>``) and the full pass keeps the hours the look made."""
    from .global_ensemble import member_case

    mesh = record.data["region"]["mesh"]
    return member_case({"paths": {"grid": grid}, "mesh": {"id": mesh, "runtime_name": mesh}},
                       {"start_time": member["valid_time"]})


def member_products_labels(args, planned, member: Mapping[str, Any]) -> list[str]:
    """The label words of one member's maps, on its live look and its full pass alike: the door's own labels and the
    member's brand (:func:`_member_brand`).

    Each member's maps name its own start (``Init REFS m004 6 Dec 2026 18Z +6h``), as the one-member door's do.
    THE BREAKAGE THIS PREVENTS (real case 2026-12-07): every member's maps, soundings and meteograms read
    "Region 2.5 km · Init 7 Dec 2026 00Z", lagged members included, so the fourteen members could not be told apart and
    the 18Z members named the wrong cycle."""
    from .products_door import label_argv

    plans = {r["key"]: r["plan"] for r in planned["members"] if r.get("plan")}
    brand = _member_brand(args, plans[member["key"]]) if member["key"] in plans else []
    if brand and member.get("generated_member") is not None:
        # Generated members share one start, so its words alone would title them all alike.
        brand[-1] += f" · Member {int(member['generated_member'])}"
    from .point_products import requested_argv
    return label_argv(args) + brand + requested_argv(getattr(args, "point", None))


def _look_words(args, planned, record: Record, member: Mapping[str, Any], grid: str) -> dict[str, Any]:
    """What a member's live look (global_ensemble.member_looks) draws with in place of the global door's words: the
    case and labels of the member's full products pass.  Its tree is already the pass's: the look writes to
    ``<paths.work>/members/<run_id>/products``, which for the group value is ``RUN/members/<key>/products``.
    THE BREAKAGE THIS PREVENTS: a look drawn with the global words ("Hex forecast, member m001 of 3", the member's
    start as the forecast flags write it) would title the live hours unlike the rest, and a case the pass does not name
    would make the pass ignore the receipt and draw every hour again."""
    return {"look_case": member_products_case(record, grid, member),
            "look_labels": member_products_labels(args, planned, member)}


def _stage_products(args, planned, record: Record, status, env) -> dict[str, Any]:
    """Every member's maps through the products door, into ``RUN/members/<key>/products``.  A member whose forecast
    made its hours live (``live_frames`` in the record) hands its receipt to the pass (``--live-frames``), which keeps
    those hours' maps and draws the rest, the soundings and the whole-run maps."""
    from argparse import Namespace

    from .forecast_door import history_files, products_command_for_this_install
    from .global_ensemble import _cli, _log_reason

    record.retry(("products",))
    todo = [m for m in record.alive() if m.get("forecast") and Path(m["forecast"]).is_dir()]
    if not todo:
        return {"skipped": "no member has a forecast"}
    grid = _products_grid(planned)
    status.stage("products", step_count=len(todo))

    def one(member):
        forecast = Path(member["forecast"])
        out = Path(member["work_dir"]) / "products"
        request = Namespace(out=forecast, grid=Path(grid), init=Path(member["init"]),
                            start_time=member["valid_time"])
        labels = member_products_labels(args, planned, member)
        command = products_command_for_this_install(request, history_files(forecast), labels)[1:]
        command[command.index("--out") + 1] = str(out)
        command += ["--case", member_products_case(record, grid, member)]
        if member.get("live_frames") and Path(member["live_frames"]).is_file():
            command += ["--live-frames", str(member["live_frames"])]
        log = Path(member["work_dir"]) / "logs" / "ensemble-products.log"
        began = time.monotonic()
        rc = _cli(command, log, env)
        return member, rc, round(time.monotonic() - began, 1), log, out

    jobs = max(1, min(len(todo), (os.cpu_count() or 8) // 8))
    rows, done = {}, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for member, rc, seconds, log, out in pool.map(one, todo):
            done += 1
            manifests = sorted(out.glob("*/products-manifest.json"))
            member["products"] = str(manifests[0]) if len(manifests) == 1 else None
            member["stages"]["products"] = seconds
            rows[member["key"]] = {"returncode": rc, "seconds": seconds, "log": str(log),
                                   "manifest": member["products"]}
            if rc != 0 or member["products"] is None:
                record.lose(member["key"], "products", _log_reason(log) or f"products exited {rc}")
            status.step(done, note=f"{member['key']} products exited {rc} in {seconds} s")
            record.save()
    return {"jobs": jobs, "members": rows}


def _stage_ensemble_products(args, planned, record: Record, status, env) -> dict[str, Any]:
    """``products --ensemble RUN`` (the ensemble maps and scoring manifest), when this build's products door has it."""
    from .cli import build_parser
    from .global_ensemble import _cli, _log_reason, brand_argv, percentile_argv

    top = build_parser("products")
    sub = next(a for a in top._actions if isinstance(a, argparse._SubParsersAction)).choices["products"]
    if not any("--ensemble" in action.option_strings for action in sub._actions):
        return {"skipped": "this build's products door has no --ensemble (the ensemble product stage is not in it)"}
    run = Path(planned["run"])
    log = run / "logs" / "ensemble-products.log"
    began = time.monotonic()
    set_aside = _set_aside_stale_ensemble_products(run, record)
    rc = _cli(["products", "--ensemble", str(run), *percentile_argv(args), *brand_argv(args)], log, env)
    manifests = sorted((run / "ensemble-products").glob("*/ensemble-manifest.json"))
    record.data["products"]["ensemble_manifest"] = str(manifests[0]) if manifests else None
    return {"returncode": rc, "log": str(log), "seconds": round(time.monotonic() - began, 1),
            "reason": _log_reason(log) if rc else None, "set_aside": set_aside}


def _set_aside_stale_ensemble_products(run: Path, record: Record) -> str | None:
    """Move ``RUN/ensemble-products`` to ``RUN/ensemble-products.before-<UTC>`` when a member forecast is newer than
    its receipt, so the stage draws the ensemble as it now is; the old maps are kept, never deleted.

    THE BREAKAGE THIS PREVENTS (real case, 2026-12-07): after three lost members were prepared and forecast again, the
    ensemble stage was refused ("already holds this ensemble's maps") and the ensemble maps stayed those of one member."""
    folder = run / "ensemble-products"
    receipt = folder / "ensemble-products.json"
    if not receipt.is_file():
        return None
    drawn = receipt.stat().st_mtime
    newest = max((Path(m["forecast"]).stat().st_mtime for m in record.alive()
                  if m.get("forecast") and Path(m["forecast"]).is_dir()), default=0.0)
    if newest <= drawn:
        return None
    target = run / f"ensemble-products.before-{datetime.fromtimestamp(drawn, timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    folder.rename(target)
    return str(target)


# ---------------------------------------------------------------------------
# the door
# ---------------------------------------------------------------------------
def selected_stages(args) -> list[str]:
    stage = getattr(args, "stage", "all")
    skip = set(getattr(args, "skip", None) or ())
    if getattr(args, "no_products", False):
        skip |= {"products", "ensemble-products"}
    if getattr(args, "recenter_on", None) is None:
        skip |= {"recentre"}
    if stage in ("all", None):
        chosen = [name for name in STAGES if name not in skip]
        # The ensemble maps are drawn after the members' own (contract 2.4); a run that skips those draws neither.
        return [name for name in chosen if name != "ensemble-products" or "products" in chosen]
    if stage not in STAGES:
        raise RegionalEnsembleRefusal(f"--stage {stage} is not a stage of a regional ensemble ({', '.join(STAGES)})")
    if stage == "recentre" and getattr(args, "recenter_on", None) is None:
        # THE BREAKAGE (2026-12-07): `regional --members 1-3 --stage recentre` with no
        # --recenter-on wrote the run's ensemble.json and then stopped on a TypeError traceback (Path(None)).
        raise RegionalEnsembleRefusal("--stage recentre recentres the members on an analysis; give --recenter-on "
                                      "INIT.nc (a hex init on the members' mesh at their start time)")
    return [stage]


def run_regional_ensemble(args: argparse.Namespace) -> int:
    from .run_status import StatusWriter, utc_now

    asked = ["regional", *namespace_argv(args, regional_parser(), frozenset({"help", "handler", "command"}))]
    if getattr(args, "roster", None) is not None:
        from .member_pool import lattice_for
        from .regional_roster import apply_to_arguments, read
        roster = read(args)
        apply_to_arguments(roster, args)
        args._pool_lattice = lattice_for(roster, getattr(args, "lattice", None),
                                         needed=bool(getattr(args, "no_products", False)))
        if args.stage != "plan" and "forecast" in selected_stages(args):
            from .global_ensemble import forecast_devices
            forecast_devices(args.samehost_devices)     # cards this process was not given are refused here, not after
            #                                             every member's preparation
    if getattr(args, "members", None) is None:
        given = [flag for flag, on in (("--lagged", args.lagged is not None),
                                       ("--members-per-card", args.members_per_card not in (None, "auto")),
                                       ("--cards-per-member", args.cards_per_member not in (None, "auto")),
                                       ("--init-jobs", args.init_jobs not in (None, "auto")),
                                       ("--stochastic, --sppt or --skeb", args.stochastic is not None
                                        or args.sppt is not None or args.skeb is not None),
                                       ("--stochastic-seed", args.stochastic_seed is not None),
                                       ("--prepare-ahead", getattr(args, "prepare_ahead", False)),
                                       ("--member-physics", getattr(args, "member_physics", None))) if on]
        raise RegionalEnsembleRefusal(
            f"{', '.join(given)} shape an ensemble and apply with --members SPEC; one member's stochastic physics is "
            "given to its forecast (--sppt)")
    planned = plan_members(args)
    run = Path(planned["run"])
    if args.stage == "plan":
        print(json.dumps({**planned, "members": [{k: v for k, v in m.items() if k != "plan"}
                                                 for m in planned["members"]]}, indent=2, default=str))
        return 0
    stages = selected_stages(args)
    run.mkdir(parents=True, exist_ok=True)
    from .regional_door import RegionalRefusal, refuse_another_run
    try:
        for request in planned["members"]:
            if request.get("plan"):
                refuse_another_run(_start_dir(request), request["plan"],
                                   edge_cycle_named=bool(getattr(args, "boundary_cycle", None)))
        # The shared mesh belongs to every member, one that is new in this folder included.
        others = sorted((run / "members").glob("*/regional-plan.json"))
        first = next((request["plan"] for request in planned["members"] if request.get("plan")), None)
        if others and first and any((run / "mesh").glob("*.point-generate.json")):
            held = json.loads(others[0].read_text(encoding="utf-8"))
            refuse_another_run(others[0].parent, {**held, **{name: first.get(name) for name in (
                "point_deg", "drawn_shape", "mesh_row", "radius_km", "fine_dx_m", "background_km")}}, mesh_dir=run / "mesh")
    except RegionalRefusal as error:
        raise RegionalEnsembleRefusal(str(error)) from None
    record = Record(run, planned, args)
    for request in planned["members"]:
        if request.get("refused"):
            record.lose(request["key"], "plan", request["refused"])
    write_roster_records(record)
    invocation = {"argv": asked, "stages": stages, "started_utc": utc_now(), "outcome": "running", "stages_run": {}}
    record.receipt["invocations"].append(invocation)
    record.save()
    status = StatusWriter(run, "regional-ensemble", stages=tuple(stages), row=planned["start_row"])
    if status.log_path is not None:
        print(f"log: {status.log_path}", flush=True)
    env: dict[str, str] = {}
    started = time.monotonic()
    from . import run_screen, run_stop
    stops = run_stop.take(status, command="regional", work=run)
    # THE BREAKAGE THIS PREVENTS (four members at 3 km, 24 Dec 2026): after the mesh the screen said nothing for 18 minutes.
    screen = run_screen.show(status, command="regional", work=run, members=True)
    try:
        prep = [name for name in stages if name in PREP_STAGES]
        ahead = prepare_ahead(args, stages)
        # The members' maps are drawn while their forecasts run when this invocation draws them at all, as the
        # global ensemble door and the one-member regional door do.
        live = "products" in stages
        for name in stages:
            if name in PREP_STAGES and name != prep[0]:
                continue        # the prep stages run together, in one door process per member
            if name == "forecast" and ahead:
                continue        # --prepare-ahead: run beside the preparation
            began = time.monotonic()
            if name == "mesh":
                if record.roster is not None and "intermediate" in stages:
                    _start_downloads(planned, status)
                result = _stage_mesh(args, planned, record, status)
            elif name in PREP_STAGES and ahead:
                result, forecast = _stage_prep_ahead(args, planned, record, prep, status, env, live=live)
                record.data["stages"]["forecast"] = forecast["seconds"]
                invocation["stages_run"]["forecast"] = forecast
                name = "+".join(prep)
            elif name in PREP_STAGES:
                result = _stage_prep(args, planned, record, prep, status, env)
                name = "+".join(prep)
            elif name == "recentre":
                result = _stage_recentre(args, record, status, env)
            elif name == "forecast":
                result = _stage_forecast(args, planned, record, status, env, live=live)
            elif name == "products":
                result = _stage_products(args, planned, record, status, env)
            else:
                result = _stage_ensemble_products(args, planned, record, status, env)
            wall = round(time.monotonic() - began, 1)
            if result.get("prepared_ahead"):
                # The preparation's own wall (its last member's end), and the wall of preparation and forecasts
                # together, the number --prepare-ahead shortens.
                record.data["stages"][name] = result["seconds"]
                record.data["stages"]["prepare_ahead"] = wall
                invocation["stages_run"][name] = {**result, "wall_with_forecasts": wall}
            else:
                record.data["stages"][name] = wall
                invocation["stages_run"][name] = {**result, "seconds": wall}
            # Members lost at an earlier preparation are given back by the preparation, not by the mesh. THE BREAKAGE THIS
            # PREVENTS (0.7.15): after an outage that lost every member the same order stopped here on the old reason.
            if not record.alive() and not (name == "mesh" and prep):
                raise RegionalEnsembleRefusal(
                    f"every member of --members '{args.members}' is missing after the {name} stage: "
                    + "; ".join(f"{m['key']} ({m['stage']}): {m['reason']}" for m in record.data["missing"][:6]))
            record.save()
        alive = [m["key"] for m in record.alive()]
        lost = [f"{m['key']} ({m['stage']})" for m in record.data["missing"] if m.get("stage") not in AFTER_FORECAST]
        partly = [m for m in record.data["missing"] if m.get("stage") in AFTER_FORECAST and m["key"] in alive]
        step = {"products": "products", "pool": "forecast"}
        if len(alive) == sum(step[m["stage"]] in stages for m in partly):   # at the end: the ensemble's maps are drawn
            raise RegionalEnsembleRefusal(
                f"every member's forecast is in {record.run}, but a later step failed for each of them: "
                + "; ".join(f"{m['key']} ({m['stage']}): {m['reason']}" for m in partly[:6]))
        invocation["outcome"] = "done"
        line = (f"{len(alive)} of {len(record.data['members'])} members: {', '.join(stages)}"
                + (f"; missing {', '.join(lost)}" if lost else "")
                + (f"; forecast made, then failed at: {', '.join(m['key'] + ' (' + m['stage'] + ')' for m in partly)}"
                   if partly else "")
                + (f" (reasons in {record.path})" if lost or partly else ""))
        status.done(line)
        drawn = run / "ensemble-products" / "maps"
        print(f"woof hex regional: {line}"
              + (f". Maps: {drawn}" if "ensemble-products" in stages and drawn.is_dir() else ""), flush=True)
        return 0
    except MpasPortError as error:
        invocation.update(outcome="refused", refused=str(error))
        status.refused(str(error))
        raise
    except BaseException as error:
        if stops.record(error):
            invocation.update(outcome="stopped", stopped=status.reason)
        else:
            invocation.update(outcome="failed", error=f"{type(error).__name__}: {error}")
            status.failed(f"{type(error).__name__}: {error}")
        raise
    finally:
        screen.close()
        stops.release()
        if record.roster is not None:
            _stop_downloads(planned)
        invocation.update(seconds=round(time.monotonic() - started, 1), finished_utc=utc_now())
        record.save()


__all__ = ["RegionalEnsembleRefusal", "SCHEMA", "STAGES", "ensemble_requested", "link_member_mesh",
           "member_requests", "namespace_argv", "plan_members", "run_regional_ensemble"]
