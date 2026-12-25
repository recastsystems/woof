"""``woof go CONFIG --recipe member-roster --roster ROSTER.json``: a roster's regional rows as one ensemble (EXPERIMENTAL).

The door owns no model or preparation code.  It reads a ``gpuwm.roster.v1``
roster (:mod:`woof.ensemble.roster`), takes the rows whose engine is
``regional``, and writes them beside CONFIG as the ordinary member-roster
recipe the recipe door already runs: one member per row, each with its own
``[fetch]`` trajectory (``[[ensemble.member_fetches]]``), its physics arm and
lower boundary (``[[ensemble.member_variants]]``), and, for an anomaly row,
the ``anomaly`` key naming the member's ``gpuwm.member-anomaly.v1``
declaration (:mod:`woof.ensemble.roster_anomaly`, applied by the ordinary
mapped preparation at the start and every edge time it names).  Members of
one run share the domain, the clock and the lattice.  Every member keeps its
collector fields in a pool folder (``member_pool``), which the door files as
``members/<row id>/pool/`` with ``members/<row id>/roster-member.json`` once
the run ends, for the pooled collector (:mod:`woof.ensemble.pool`).

A plain member count on a 3 to 4 km domain inside HRRR's grid is one of these rosters too (:func:`plain_roster`).
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re

from woof.ensemble import roster as R

PLAN_SCHEMA = "gpuwm.roster-plan.v1"
FEATURE = "arwen-roster-v1"


class RosterRefusal(ValueError):
    """A roster row this door will not run, by name."""


def add_arguments(parser):
    parser.add_argument("--roster", type=Path, default=None, metavar="ROSTER.json",
                        help="EXPERIMENTAL: run the regional rows of a gpuwm.roster.v1 member roster as this "
                             "ensemble's members (implies --recipe member-roster): a roster file, or a "
                             "shipped table's name (storm-scale-N, N up to 64) stamped with this "
                             "config's start, area and length")
    parser.add_argument("--roster-rows", default=None, metavar="ID,ID",
                        help="only these regional rows of --roster (default: every regional row)")
    parser.add_argument("--roster-donor", type=Path, default=None, metavar="donor.json",
                        help="a prepared gpuwm.donor-fields.v1 store for the roster's anomaly rows "
                             "(default: fetched beside the expanded config)")


#: Members on one card when ``--members-per-card`` is auto: the measured ordinary-member default
#: (woof.ensemble.packing_policy.DEFAULT_ORDINARY_MEMBER_CAP; two area-A members on one card ran about 70 s
#: per model hour each against 35 s alone on 2026-12-10).
_AUTO_MEMBERS_PER_CARD = 2


#: The rosters shipped with the engine (woof/data/roster-<name>.json), named instead of a file:
#: ``--roster storm-scale-16``.  In data/ itself: an engine-hotfix row installs a new file only into a folder the
#: release already has.
PACKAGED_ROSTERS = Path(__file__).resolve().parents[1] / "data"


def _packaged_path(name):
    return PACKAGED_ROSTERS / f"roster-{name}.json"


#: Any size of the storm-scale set: ``storm-scale-N``.  8 and 16 are the shipped files; another N takes its first N
#: rows, and past 16 the rows :func:`_more_rows` writes, for any count.
_STORM_SCALE = re.compile(r"storm-scale-([1-9][0-9]*)")
#: Lengths and grids a plain member count is built this way for (:func:`plain_roster`): the ECMWF edges a row takes
#: start 6 h earlier and reach 90 h, and the starts are 3 km analyses.
PLAIN_HOURS, PLAIN_DX_M = 84, 4000.0
#: The [fetch] sources whose plain ensembles are built this way: the models the set's own starts and edges come from.
PLAIN_SOURCES = ("hrrr", "hrrr-prs", "hrrr-native", "gfs", "gfs-pressure", "rrfs")


def _more_rows(first, count):
    """Rows ``first`` to ``count`` of a storm-scale set past the shipped sixteen, in the same terms: GEFS patterns 4 to
    9, toward and away, then HRRR and RRFS starts under stochastic physics alone, each with the next physics pair."""
    arms = ("nssl2m-mynn", "thompson-ysu", "morrison-ysu", "thompson-myj", "nssl2m-ysu", "morrison-myj", None)
    words = {"nssl2m": "NSSL two-moment", "thompson": "Thompson", "morrison": "Morrison"}
    rows = []
    for number in range(first, count + 1):
        k = number - first
        arm = arms[k % len(arms)]
        row = {"id": f"m{number}", "engine": "regional", "start": "centre",
               "stochastic": {"sppt": True, "skeb": True, "seed": number}}
        if k < 12:
            pattern, sign = 4 + k // 2, 1 if k % 2 == 0 else -1
            row["perturbation"] = {"kind": "anomaly", "donor": "gefs", "member": f"eof{pattern}", "sign": sign,
                                   "scale": 1.0, "at": ["start", "boundaries"]}
            label = f"HRRR start nudged {'toward' if sign > 0 else 'away from'} GEFS pattern {pattern}"
        elif k % 2:
            row["start"] = {"initialSource": "rrfs-gfs", "cycle": "C"}
            row["boundary"] = {"source": "gfs-pressure", "cycle": "C-6"}
            label = "RRFS start with stochastic physics"
        else:
            label = "HRRR start with stochastic physics"
        if arm is not None:
            row["physics"] = arm
            micro, pbl = arm.split("-")
            label += f", {words[micro]} and {pbl.upper()}"
        rows.append({"id": row.pop("id"), "label": label, **row})
    return rows


def _row_needs(row):
    """``{(source, hours before the start)}``: the analyses and edge runs one storm-scale row reads."""
    from woof.initial_source import initial_source_inside
    back = lambda token: int(str(token)[2:] or 0)           # "C" or "C-6"
    start = {"initialSource": "hrrr-gfs", "cycle": "C"} if row["start"] == "centre" else row["start"]
    edges = row.get("boundary") or {"source": "gfs-pressure", "cycle": "C-6"}
    needs = {(initial_source_inside(start["initialSource"]), back(start["cycle"])), (edges["source"], back(edges["cycle"]))}
    if (row.get("perturbation") or {}).get("donor") == "gefs":
        needs.add(("gefs", 6))
    return needs


def _posted(source, cycle, *, now=None, probe=None):
    """Whether ``source`` has a run at ``cycle``: its archive's dates, and for a cycle past its posting time the server's
    own answer.  An unheard server, or a run of the last half day (the fetch waits for it), counts as there."""
    from woof import fetch_routes
    from woof.fetch import probe_cycle_window
    if source == "gefs" and cycle < datetime(2020, 9, 24):
        return False            # GEFS v12's half-degree files begin 23 Sep 2020
    try:
        fetch_routes.publication_era(fetch_routes.route_for(source), cycle)
    except (ValueError, KeyError):
        return False
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    if now - cycle < timedelta(hours=12):
        return True
    try:
        return (probe or probe_cycle_window)(source, cycle, (0,))["available"] is not False
    except (OSError, ValueError):
        return True


def storm_scale_document(count, *, posted=None):
    """The storm-scale table of ``count`` members: the shipped rows in order, then :func:`_more_rows`.

    ``posted(source, hours before the start)`` says which runs exist: a row that reads one that does not is passed over
    for the next, so a past case from before RRFS has HRRR starts in those places.  None keeps every row."""
    if count < 1:
        raise RosterRefusal(f"a storm-scale set has at least one member, not {count}")
    shipped = PACKAGED_ROSTERS / "roster-storm-scale-16.json"
    document = json.loads(shipped.read_text(encoding="utf-8"))
    rows = document["rows"] + _more_rows(len(document["rows"]) + 1, 2 * max(count, len(document["rows"])))
    kept = [row for row in rows if posted is None or all(posted(*need) for need in sorted(_row_needs(row)))]
    if len(kept) < count:
        raise RosterRefusal(f"the start has the runs of {len(kept)} storm-scale members, not {count}")
    document.update(roster=f"storm-scale-{count}", rows=kept[:count],
                    label=f"Storm-scale WOOF-ArWen ensemble of {count}; the cycle, domain and length are stamped from the "
                          "run's own config")
    return document


def _packaged_document(name, *, posted=None):
    """A shipped roster's document by name, or any storm-scale size's; None for a name that is neither."""
    match = _STORM_SCALE.fullmatch(str(name))
    path = _packaged_path(name)
    if path.is_file() and posted is None:
        return json.loads(path.read_text(encoding="utf-8"))
    return storm_scale_document(int(match.group(1)), posted=posted) if match else None


def plain_roster(args, raw, config, count, *, probe=None):
    """``(document, why)``: the storm-scale set a plain member count runs as, or ``(None, reason)`` for the source's own
    ladder (:mod:`woof.ensemble.wofs_recipe`).

    A plain count is ``--members N`` with no recipe and no ladder control.  On a 3 to 4 km domain inside HRRR's grid it is
    built as the storm-scale set is: HRRR and RRFS starts of the hour, GEFS patterns on the start and the edges,
    stochastic physics, ECMWF edges, a 6 h earlier start and a second physics.

    THE BREAKAGE THIS CLOSES (20 Dec 2026 list): a plain ensemble was the source's own runs up to 24 h old, then copies
    of them with a uniform wind offset of at most 0.5 m/s and small soil and sea changes."""
    from woof.domain_wizard import source_coverage_refusal
    from woof.ensemble import wofs_recipe as W
    from woof.ensemble.door import stochastic_switches
    if count < 2:
        return None, "one member"
    chosen = {"wind_amplitude": W.DEFAULT_WIND_AMPLITUDE, "physics_arms": W.DEFAULT_PHYSICS, "no_surface_fill": False,
              "max_lag_hours": W.DEFAULT_MAX_LAG_HOURS, "ensemble_seed": W.DEFAULT_SEED, "family_weights": None,
              "restart_roster": None, "member": None, "trajectories": None}
    set_by_hand = [name for name, value in chosen.items() if getattr(args, name, None) not in (None, value)]
    if set_by_hand or stochastic_switches(args):
        return None, "ladder or stochastic controls are given"
    fetch, clock = raw.get("fetch") or {}, _config_clock(config)
    if str(fetch.get("source")) not in PLAIN_SOURCES or fetch.get("member") or fetch.get("forecast_start_hour"):
        return None, f"{fetch.get('source')} members"
    if fetch.get("initial_source") not in (None, *PLAIN_SOURCES, "hrrr-gfs", "rrfs-gfs"):
        return None, f"a start from {fetch.get('initial_source')}"
    if raw.get("storm_nests") or raw.get("devices"):
        return None, "nests or a domain split across cards"
    domain, hours = _config_frame(config)
    if domain is None or clock is None or hours is None or not 1 <= hours <= PLAIN_HOURS:
        return None, "more than one domain, or a length that is not 1 to 84 whole hours"
    if clock[0].hour % 6 or clock[0].minute or clock[0].second:
        return None, "a start between the 00, 06, 12 and 18 UTC runs"
    from woof.experiment import load_experiment
    run = load_experiment(config).domains[0].run
    if float(run.dx) > PLAIN_DX_M or source_coverage_refusal(
            raw["projection"], int(run.nx), int(run.ny), source="hrrr-prs", root_dx_m=float(run.dx)):
        return None, "a grid coarser than 4 km or outside HRRR's"
    start, answers, silent = clock[0].replace(tzinfo=None), {}, []

    def ask(source, cycle, leads):
        """One run's publication. THE BREAKAGE THIS PREVENTS (24 Dec 2026): without a network every run was asked for three
        times with pauses, 80 s before the first line, and ``--no-probe`` ("ask no host") asked all the same."""
        from woof.fetch import probe_cycle_window
        from woof.fetch_endpoints import settled_object_answer
        if getattr(args, "no_probe", False):
            return {"available": None}
        once = lambda url: settled_object_answer(url, backoff_s=())
        answer = probe_cycle_window(source, cycle, leads, **({"probe": once} if silent else {}))
        if answer["available"] is None and answer.get("checks"):
            silent.append(source)            # not heard, and asked again already: the next runs are asked once
        return answer

    def posted(source, hours_before):
        key = (source, hours_before)
        if key not in answers:
            answers[key] = _posted(source, start - timedelta(hours=hours_before), probe=probe or ask)
        return answers[key]

    if not posted("hrrr-native", 0):
        return None, f"no HRRR run at {start:%Y-%m-%dT%H}Z"
    try:
        return storm_scale_document(count, posted=posted), None
    except RosterRefusal as refusal:
        return None, str(refusal)


def packaged_roster(name, cycle, *, domain=None, hours=None, document=None):
    """A shipped roster table stamped at ``cycle`` (its rows name times as C, C-6, ...).

    ``domain`` (lat, lon, widthKm, heightKm) and ``hours`` stamp the run's own area and length over the table's: a
    shipped table run with the table's own area would build its GEFS donor patterns over that area, not the run's,
    and with the table's 48 h it would rewrite a shorter config to 48 h.  A row with its own length (a member started
    earlier, which runs longer to the same end) keeps its offset from the table's length.  ``document`` is the table
    itself when the caller made it (:func:`plain_roster`).
    """
    document = _packaged_document(name) if document is None else deepcopy(document)
    if document is None:
        return None
    document["cycle"] = cycle.strftime("%Y-%m-%dT%H")
    if domain is not None:
        document["regional"]["domain"] = dict(domain)
    if hours is not None and int(hours) != int(document["hours"]):
        offset = int(hours) - int(document["hours"])
        document["hours"] = int(hours)
        for row in document["rows"]:
            if "hours" in row:
                row["hours"] = int(row["hours"]) + offset
        # The donor's pattern window: a last lead at the table's end moves to the run's end, and a first lead the
        # shorter run does not reach starts at the run's start.
        for table in (document.get("donors") or {}).values():
            select = table.get("select") or {}
            if "leadsHours" in select:
                first, last = (int(v) for v in select["leadsHours"])
                last = int(hours) if last >= int(hours) - offset else min(last, int(hours))
                select["leadsHours"] = [first if first < last else 0, last]
    return R.validate(document)


def _config_frame(config):
    """The one-domain config's area as a roster domain, and its length in whole hours; None for what it lacks."""
    from woof.experiment import load_experiment
    experiment = load_experiment(config)
    seconds = float(getattr(experiment, "run_seconds", 0.0) or 0.0)
    whole = round(seconds / 3600.0)
    hours = int(whole) if seconds > 0 and abs(seconds / 3600.0 - whole) < 1e-9 else None
    projection = getattr(experiment, "projection", None)
    domains = list(getattr(experiment, "domains", ()) or ())
    run = getattr(domains[0], "run", None) if len(domains) == 1 else None
    if projection is None or run is None:
        return None, hours
    return {"lat": round(float(projection.ref_lat), 4), "lon": round(float(projection.ref_lon), 4),
            "widthKm": round(float(run.nx) * float(run.dx) / 1000.0, 3),
            "heightKm": round(float(run.ny) * float(run.dy) / 1000.0, 3)}, hours


def _roster_argument(args, log=print):
    """``--roster`` as a file, or a shipped roster's name stamped at the config's start and written beside it."""
    path, document = Path(args.roster), getattr(args, "_roster_document", None)
    if path.is_file() or path.suffix == ".json" or (document is None and _packaged_document(path.name) is None):
        return R.load(path)
    import tomllib
    config = Path(args.config).resolve()
    raw = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    start = (raw.get("experiment") or {}).get("start_time")
    if start is None:
        raise RosterRefusal(f"--roster {path.name} is stamped at the config's start, and {config.name} names none")
    start = start if hasattr(start, "strftime") else datetime.fromisoformat(str(start))
    domain, hours = _config_frame(config)
    roster = packaged_roster(path.name, start, domain=domain, hours=hours, document=document)
    stamped = config.with_name(f"{config.stem}.{path.name}-{start:%Y%m%d%H}.json")
    stamped.write_text(json.dumps(roster.document, indent=1) + "\n", encoding="utf-8")
    area = (f", {domain['widthKm']:g} x {domain['heightKm']:g} km at {domain['lat']:g}, {domain['lon']:g}"
            if domain else "")
    log(f"roster: shipped roster {path.name} stamped at {start:%Y-%m-%dT%H}Z, {roster.hours} h{area} "
        f"-> {stamped.name}")
    args.roster = str(stamped)
    return R.load(stamped)


def visible_cards(environ=None):
    """The physical card ordinals this process may use, or None when no card is visible (a CPU preparation)."""
    import os
    import subprocess
    environ = os.environ if environ is None else environ
    listed = environ.get("CUDA_VISIBLE_DEVICES")
    if listed is not None:
        tokens = [token.strip() for token in listed.split(",") if token.strip()]
        return tuple(tokens) or None
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    count = sum(1 for line in out.splitlines() if line.startswith("GPU "))
    return tuple(str(n) for n in range(count)) or None


def named_cards(cards, visible):
    """``--cards`` as ordinals of the visible cards (``all``: every one), refused by name."""
    count = len(visible)
    if cards in (None, "all"):
        return tuple(range(count))
    try:
        ordinals = tuple(int(token) for token in str(cards).split(",") if token.strip())
    except ValueError:
        raise RosterRefusal(f"--cards takes all or visible ordinals such as 0,1, not {cards!r}") from None
    if not ordinals or len(set(ordinals)) != len(ordinals) or any(n < 0 or n >= count for n in ordinals):
        raise RosterRefusal(f"--cards {cards} names cards this process cannot see (it sees {count})")
    return ordinals


def card_plan(members, cards="all", members_per_card="auto", *, visible=None):
    """Where a roster's members step: ``(device ordinals or None, members per card, receipt)``.

    ``--cards`` names visible ordinals (``all`` or ``0,1``); ``--members-per-card`` is the most members one card
    takes (``auto``: two).  The members are spread over the named cards before any card takes a second one:
    a card takes ``min(N, ceil(members / cards))``.  Breakage it prevents: the recipe packer fills card 0 to
    its cap before card 1, so two roster rows ran on one card of two (the 2026-12-10 B200 launch), and the
    flags were read only by checkpoint branches.  The ordinals are this process's visible cards.
    """
    import math
    members = int(members)
    spec = str(members_per_card if members_per_card is not None else "auto").strip().lower()
    if spec == "auto":
        most = _AUTO_MEMBERS_PER_CARD
    else:
        try:
            most = int(spec)
        except ValueError:
            raise RosterRefusal(f"--members-per-card takes auto or a whole number, not {members_per_card!r}") from None
        if most < 1:
            raise RosterRefusal("--members-per-card must be at least 1")
    receipt = {"members": members, "members_per_card_asked": spec, "cards_asked": str(cards)}
    if visible is None:
        receipt.update(cards=None, members_per_card=most, note="no card visible: the preparation needs none")
        return None, most, receipt
    ordinals = named_cards(cards, visible)
    per_card = max(1, min(most, math.ceil(members / len(ordinals))))
    used = ordinals[:math.ceil(members / per_card)]
    waves = math.ceil(members / (per_card * len(used)))
    receipt.update(cards=list(used), members_per_card=per_card, waves=waves,
                   placement={str(card): [m for m in range(members) if m // per_card % len(used) == i]
                              for i, card in enumerate(used)})
    return used, per_card, receipt


#: The parser's defaults of the card flags: a flag at its default asks nothing.
_CARDS_DEFAULT, _PER_CARD_DEFAULT = "all", "auto"
#: go flags only a checkpoint branch launch reads: ``(flag, attribute, default)``.
_BRANCH_FLAGS = (("--member-sharing", "member_sharing", "auto"), ("--branch-hours", "branch_hours", 1.),
                 ("--branch-surface", "branch_surface", False))


def place_ordinary_members(args, request, *, visible=visible_cards):
    """``--cards`` and ``--members-per-card`` on an ordinary ensemble: its request with the cards and the most members
    a card takes at once.

    THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): the flags were read by checkpoint branches and rosters only, so
    ``--cards 0`` was dropped without a word and members landed on every visible card.  With neither flag the request
    is returned as it is and the packer places members by free memory.  A checkpoint-only flag is refused by name."""
    named = [flag for flag, name, default in _BRANCH_FLAGS if getattr(args, name, default) not in (None, default)]
    if named:
        raise RosterRefusal(f"{' and '.join(named)} belong to checkpoint branches: add --branch-from PARENTS.json, "
                            "or leave them out")
    cards = getattr(args, "cards", None)
    per_card = getattr(args, "members_per_card", None)
    cards_named = cards not in (None, _CARDS_DEFAULT)
    cap_named = per_card is not None and str(per_card).strip().lower() != _PER_CARD_DEFAULT
    if not (cards_named or cap_named) or getattr(args, "_roster_plan", None) is not None:
        return request
    if request is None:
        raise RosterRefusal("--cards and --members-per-card place the members of an ensemble, and this run is one "
                            "forecast: choose its card with CUDA_VISIBLE_DEVICES=N, or spread its domain over several "
                            "with [devices] in the config")
    from woof.ensemble.request import EnsembleRequest
    seen = visible()
    placed = {}
    if cap_named:
        ids, most, _ = card_plan(request.members, cards, per_card, visible=seen)
        placed["max_ordinary_members_per_device"] = most
        if ids is not None:
            placed["member_device_ids"] = list(ids)
    elif seen is not None:
        placed["member_device_ids"] = list(named_cards(cards, seen))
    return EnsembleRequest.from_mapping({**request.receipt(), **placed})


def _physics(roster, row, raw):
    from woof.ensemble.wofs_recipe import PHYSICS_ARMS, THOMPSON_BASE_PHYSICS_ARMS, member_physics
    name = row.get("physics")
    default = (roster.document.get("regional") or {}).get("physics")
    if name is None or name == default or name == "base":
        return {}
    arms = {**dict(PHYSICS_ARMS), **dict(THOMPSON_BASE_PHYSICS_ARMS)}
    if name not in arms:
        raise RosterRefusal(f"row {row['id']}: physics {name!r} is not a regional physics arm; the arms are "
                            f"{sorted(k for k in arms if k != 'base')} or the roster's own {default!r}")
    return member_physics(raw, arms[name])


def _surface(row):
    perturbation = row.get("perturbation") or {}
    if perturbation.get("kind") != "lower-boundary":
        return {}
    surface = {}
    if "soilMoistureScale" in perturbation:
        surface["soil_moisture_scale"] = float(perturbation["soilMoistureScale"])
    if "sstOffsetK" in perturbation:
        surface["sst_offset_k"] = float(perturbation["sstOffsetK"])
    return surface


#: Sources a roster ``analysis`` start reads from local files, and the supplement roles those files also fill
#: (a woof hex export frame carries its own in-band surface).  A new analysis source is a row here.
ANALYSIS_STARTS = {"hex-global": {"supplements": ("hex_in_band_surface",)}}


def _analysis_inputs(row, start, directory):
    """The row's local analysis files as a gpuwm-initial-source-v1 inventory beside its expanded config."""
    from woof.initial_source import write_initial_inputs
    source = start["initialSource"]
    if source not in ANALYSIS_STARTS:
        raise RosterRefusal(f"row {row['id']}: an analysis start reads local files of {sorted(ANALYSIS_STARTS)}, "
                            f"not {source}")
    files = start["analysis"] if isinstance(start["analysis"], list) else [start["analysis"]]
    missing = [path for path in files if not Path(path).is_file()]
    if missing:
        raise RosterRefusal(f"row {row['id']}: its analysis files are not there: {missing}")
    try:
        return write_initial_inputs(source, files, Path(directory) / "rows" / row["id"] / "initial-inputs.json",
                                    supplements={role: files for role in ANALYSIS_STARTS[source]["supplements"]})
    except ValueError as error:
        raise RosterRefusal(f"row {row['id']}: its analysis files are not a {source} start: {error}") from None


def _start(roster, row):
    """``(kind, words)`` of a row's start: ``initial`` (an analysis under another model's edges) or ``own``."""
    start = row["start"]
    if start == "centre":
        start = dict(roster.document["centre"]["regional"])
    if "initialSource" in start:
        if start.get("cycleLagHours"):
            raise RosterRefusal(
                f"row {row['id']}: a lagged analysis start (initialSource with cycleLagHours) reads an analysis "
                "source at a forecast lead, which the initial-source route does not take in this build; "
                "name the earlier run in cycle and its forecast hour in leadHours")
        return "initial", start
    return "own", start


def _boundary(roster, row, kind, start):
    if kind == "initial":
        if "boundary" in row:
            return dict(row["boundary"])
        if row["start"] == "centre":
            centre = roster.document["centre"]["regional"]
            return {"source": centre["source"], "cycle": centre.get("boundaryCycle", centre["cycle"])}
        raise RosterRefusal(f"row {row['id']}: an initialSource start names its edges in boundary")
    boundary = row.get("boundary") or {"source": start["source"], "cycle": start["cycle"]}
    if boundary["source"] != start["source"]:
        raise RosterRefusal(f"row {row['id']}: a model's own start ({start['source']}) takes that model's own "
                            f"edges, not {boundary['source']}; name the analysis with initialSource to pair them")
    # The run that made the start: cycle itself (a leadHours start reads that run's forecast), or cycleLagHours before it.
    lag = int(start.get("cycleLagHours") or 0)
    if roster.time(boundary["cycle"]) != roster.time(start["cycle"]) - timedelta(hours=lag):
        raise RosterRefusal(f"row {row['id']}: its edges come from the run that made its start "
                            f"({start['source']} {roster.stamp(start['cycle'])} less {lag} h)")
    return boundary


def row_start_time(roster, row):
    """When the row's member starts (its run's cycle plus ``leadHours``)."""
    kind, start = _start(roster, row)
    return roster.start_time(start)


def _fetch(roster, row, base_fetch, hours, anomaly_path, expanded_dir, raw, experiment, *, rows_dir=None):
    kind, start = _start(roster, row)
    boundary = _boundary(roster, row, kind, start)
    start_time = roster.start_time(start)
    lead = int(start.get("leadHours") or 0)
    if kind == "initial":
        boundary_time = roster.time(boundary["cycle"])
        lag = int((start_time - boundary_time).total_seconds() // 3600)
        if lag < 0:
            raise RosterRefusal(f"row {row['id']}: its edge run {roster.stamp(boundary['cycle'])} is later than its start")
        fetch = {key: value for key, value in base_fetch.items()
                 if key not in ("member", "anomaly", "boundary_cycle_offset_hours", "boundary_lead_offset_hours",
                                "boundary_cycle_fixed", "initial_source", "forecast_start_hour",
                                "initial_member", "initial_lead_hours", "initial_inputs")}
        if base_fetch.get("source") != boundary["source"]:
            # CONFIG's cadence, crop box and product are its own source's (a HRRR config's hourly files and box refused
            # GFS edges); this source's own replace them.
            fetch = {**_source_fetch(boundary["source"], raw, experiment),
                     **{key: value for key, value in fetch.items() if key in ("out", "engine", "processors")}}
        fetch.update(source=boundary["source"], cycle=start_time.strftime("%Y-%m-%dT%H"), hours=int(hours),
                     initial_source=start["initialSource"], boundary_cycle_fixed=True)
        if start.get("member") is not None:
            # One member of an ensemble analysis inside (refs-gfs: an rrfs-ens member under GFS outside).
            fetch["initial_member"] = start["member"]
        if _member_source(boundary["source"]):
            # A REFS row's own edges (boundary rrfs-ens) are its start member's own leads.  Breakage it
            # prevents: the edge fetch took the route's default member (m001) whatever member the row
            # started from, so m002-m005 ran inside m001's edges.
            if start.get("member") is None:
                raise RosterRefusal(f"row {row['id']}: edges from {boundary['source']} come from one of its "
                                    "members; name it in start.member (m001-m005)")
            fetch["member"] = str(start["member"])
        if "leadHours" in start:
            # The start is the named run's forecast valid at the member's start, not the analysis of that hour. It is
            # part of the member's [fetch], so of its downloads, its preparation and its restart identity.
            fetch["initial_lead_hours"] = lead
        if start.get("analysis") is not None:
            # A start read from local files (a woof hex export of an analysis run): absolute, as the
            # member's config is written again in its own folder.
            fetch["initial_inputs"] = str(_analysis_inputs(row, start, rows_dir or expanded_dir).resolve())
        if lag:
            fetch["boundary_cycle_offset_hours"] = -lag
            fetch["boundary_lead_offset_hours"] = lag
    else:
        lag = int(start.get("cycleLagHours") or 0) or lead
        cycle = start_time - timedelta(hours=lag)
        fetch = {**_source_fetch(start["source"], raw, experiment),
                 "cycle": cycle.strftime("%Y-%m-%dT%H"), "hours": int(hours),
                 **({"forecast_start_hour": lag} if lag else {})}
        if "out" in base_fetch:
            fetch["out"] = base_fetch["out"]
        if start.get("member") is not None:
            fetch["member"] = str(start["member"])
    # Edges come every ``cadence`` hours: a length between two of them reads on to the next, and the run ends on time.
    cadence = max(1, int(fetch.get("cadence") or 1))
    fetch["hours"] = -(-int(fetch["hours"]) // cadence) * cadence
    if anomaly_path is not None:
        # Absolute: each member's config is written again in its own folder.
        fetch["anomaly"] = str(Path(anomaly_path).resolve())
    # The member's trajectory is the run that makes its edges (its identity binds the shared downloads).
    trajectory = ({"source": boundary["source"], "cycle": roster.stamp(boundary["cycle"])} if kind == "initial"
                  else {"source": fetch["source"], "cycle": fetch["cycle"]})
    if fetch.get("member") is not None:
        # Two REFS rows of one cycle are two trajectories, not one shared download.
        trajectory["member"] = fetch["member"]
    return fetch, trajectory, boundary


def _source_fetch(source, raw, experiment):
    """What a ``[fetch]`` table takes from its source alone: the source, its forcing cadence and its crop box."""
    from woof.ensemble.recipe_door import _crop_box
    from woof.source_adapters import get_source_adapter
    adapter = get_source_adapter(source)
    cadence, area = adapter.forcing_interval_seconds, _crop_box(raw, experiment, source)
    return {"source": source,
            **({} if cadence is None or adapter.acquisition_owner else {"cadence": max(1, int(cadence) // 3600)}),
            **({} if area is None else {"area": area})}


def _member_source(source):
    """Does SOURCE publish members, so that its edges come from one of them (rrfs-ens)?"""
    from woof.source_adapters import get_source_adapter
    try:
        return bool(get_source_adapter(source).member_set)
    except ValueError:
        return False


def _stochastic(rows):
    settings = {json.dumps({"sppt": bool((row.get("stochastic") or {}).get("sppt")),
                            "skebs": bool((row.get("stochastic") or {}).get("skeb"))}, sort_keys=True)
                for row in rows}
    if len(settings) > 1:
        raise RosterRefusal("rows of one regional run share one stochastic setting (SPPT and SKEB on every member "
                            "or on none); these rows differ: " + ", ".join(
                                f"{row['id']} {row.get('stochastic')}" for row in rows)
                            + ". Run them as two roster runs with --roster-rows")
    chosen = json.loads(next(iter(settings)))
    return {key: True for key, on in chosen.items() if on} or None


def selected_rows(roster, rows=None):
    """The regional rows ``--roster-rows`` names (default every regional row), refused by name."""
    selected = roster.rows_for("regional")
    if rows:
        wanted = [token.strip() for token in str(rows).split(",") if token.strip()]
        unknown = [token for token in wanted if token not in {row["id"] for row in selected}]
        if unknown:
            raise RosterRefusal(f"--roster-rows names {unknown}, which are not regional rows of {roster.name} "
                                f"(regional rows: {[row['id'] for row in selected]})")
        selected = [row for row in selected if row["id"] in wanted]
    if not selected:
        raise RosterRefusal(f"roster {roster.name} has no regional rows for this engine")
    return selected


def _stochastic_key(row):
    stochastic = row.get("stochastic") or {}
    return (bool(stochastic.get("sppt")), bool(stochastic.get("skeb")))


def row_groups(roster, rows):
    """The rows as runs: ``[(start, (sppt, skeb), rows)]`` in roster order.

    The members of one run share its start and its stochastic switches, so a roster whose rows start at two
    cycles (the 6 h earlier members) or mix stochastic and plain rows (the sixteen run on 2026-12-10) is
    several runs.  :func:`run_groups` runs them from one command.
    """
    groups = {}
    for row in rows:
        groups.setdefault((row_start_time(roster, row), _stochastic_key(row)), []).append(row)
    return [(start, key, members) for (start, key), members in groups.items()]


def _anomaly_rows(rows):
    return [row for row in rows if (row.get("perturbation") or {}).get("kind") == "anomaly"]


def _same_domain(roster, experiment, config):
    """Refuse a config whose d01 is not the roster's regional domain.

    THE BREAKAGE THIS PREVENTS: the GEFS donor is cropped and its patterns are chosen over the roster's
    ``regional.domain``, while the members run on the config's grid.  A config 270 km off the roster's
    domain passed the dry run, and its members would have been perturbed with patterns chosen over another box.
    The grid spacing is not judged: the donor and its patterns do not depend on it.
    """
    import math
    domain = roster.document["regional"]["domain"]
    projection = experiment.projection
    run = experiment.domains[0].run
    lat1, lon1 = math.radians(float(projection.ref_lat)), math.radians(float(projection.ref_lon))
    lat2, lon2 = math.radians(float(domain["lat"])), math.radians(float(domain["lon"]))
    centre_km = 2 * 6371.0 * math.asin(math.sqrt(
        math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2))
    width_km, height_km = float(run.nx) * float(run.dx) / 1000.0, float(run.ny) * float(run.dy) / 1000.0
    run_dx_km = float(run.dx) / 1000.0
    reach_km = max(3 * run_dx_km, 0.05 * min(float(domain["widthKm"]), float(domain["heightKm"])))
    if (centre_km > reach_km
            or not 0.9 <= width_km / float(domain["widthKm"]) <= 1.25
            or not 0.9 <= height_km / float(domain["heightKm"]) <= 1.25):
        raise RosterRefusal(
            f"{config.name} is a {width_km:.0f} x {height_km:.0f} km grid at {math.degrees(lat1):.2f}, "
            f"{math.degrees(lon1):.2f}, and the roster's regional domain is "
            f"{float(domain['widthKm']):g} x {float(domain['heightKm']):g} km at {float(domain['lat']):.2f}, "
            f"{float(domain['lon']):.2f}, {centre_km:.0f} km apart: the members' large-scale "
            "patterns are chosen over the roster's domain. Write the config from the roster's domain "
            "(woof domain) or the roster's domain from the config")


def plan(roster, config, *, rows=None, donor=None, dry_run=False, log=print, cards="all", members_per_card="auto",
         visible=None):
    """Write the expanded member-roster config and the roster plan; returns ``(config, plan)``.

    ``cards``, ``members_per_card`` and ``visible`` place the members (:func:`card_plan`); ``visible`` None
    is a process that sees no card.
    """
    import tomllib
    from woof.experiment import load_experiment
    from woof.toml_document import emit_experiment_toml
    config = Path(config).resolve()
    raw = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    experiment = load_experiment(config)
    if not isinstance(raw.get("fetch"), dict):
        raise RosterRefusal("a roster run fetches each member's own trajectory; this config has no [fetch] table "
                            "(write it with woof domain)")
    if (raw.get("ensemble") or {}):
        raise RosterRefusal(f"{config.name} already has an [ensemble] table; --roster writes the members itself")
    if len(experiment.domains) != 1:
        raise RosterRefusal("roster members share one regional domain; this config has a domain tree")
    _same_domain(roster, experiment, config)
    selected = selected_rows(roster, rows)
    start = experiment.start_time.replace(tzinfo=timezone.utc) if experiment.start_time.tzinfo is None \
        else experiment.start_time.astimezone(timezone.utc)
    for row in selected:
        begins = row_start_time(roster, row)
        if begins != start:
            raise RosterRefusal(f"row {row['id']} starts at {begins:%Y-%m-%dT%H}Z and {config.name} starts at "
                                f"{start:%Y-%m-%dT%H}Z; the members of one run share one start: run it with "
                                f"--roster-rows {row['id']} on a config at its cycle (woof go --cycle)")
    hours = max(roster.row_hours(row) for row in selected)
    run_hours = float(experiment.run_seconds) / 3600.0
    if abs(run_hours - hours) > 1e-9:
        raise RosterRefusal(f"the rows run {hours} h and {config.name} runs {run_hours:g} h; write the config "
                            f"for {hours} h (woof domain --hours {hours})")
    stochastic = _stochastic(selected)
    expanded_dir = config.parent / f"{config.stem}.roster-{roster.name}"
    expanded_dir.mkdir(parents=True, exist_ok=True)
    selection = donor_path = None
    anomalies = _anomaly_rows(selected)
    if anomalies:
        donors = {row["perturbation"]["donor"] for row in anomalies}
        if donors != {"gefs"}:
            raise RosterRefusal(f"regional anomaly rows take the gefs donor in this build; rows name {sorted(donors)}")
        donor_path = Path(donor).resolve() if donor else expanded_dir / "donors" / "gefs" / "donor.json"
        perturbed = max(roster.row_hours(row) for row in anomalies)
        if dry_run and donor is not None and not donor_path.is_file():
            raise RosterRefusal(f"--roster-donor {donor_path} names a file that is not there")
        if dry_run and not donor_path.is_file():
            # A dry run downloads nothing: the plan names the rows whose GEFS pattern the run itself fetches.
            log(f"roster: the run fetches GEFS {roster.stamp(roster.document['donors']['gefs']['cycle'])}Z for the "
                f"start and edge patterns of {', '.join(row['id'] for row in anomalies)}")
            donor_path = None
        elif not donor_path.is_file():
            R.prepare_gefs_donor(roster, donor_path.parent, extra_hours=max(0, hours - perturbed), log=log)
    if donor_path is not None:
        store = R.DonorStore(donor_path)
        table = roster.document["donors"]["gefs"]
        first = int((roster.time(table["validAt"]) - roster.time(table["cycle"])).total_seconds() // 3600)
        if store.cycle != roster.time(table["cycle"]) or min(store.leads) > first or max(store.leads) < first + hours:
            raise RosterRefusal(f"the donor store {donor_path} holds GEFS {store.document['cycle']}Z "
                                f"f{min(store.leads):03d}-f{max(store.leads):03d}; this run needs GEFS "
                                f"{roster.stamp(table['cycle'])}Z f{first:03d}-f{first + hours:03d}")
        # As many patterns as the rows name (eof3 asks for three): with a
        # fixed two, a pattern-3 pair was refused and the roster could not
        # run as one process (the 2026-12-10 box patched k=3 by hand).
        wanted = [int(match.group(1)) for row in anomalies
                  if (match := R._EOF.fullmatch(str(row["perturbation"]["member"])))]
        selection = R.roster_selection(roster, donor_path, k=max([2, *wanted]))
        (expanded_dir / "selection.json").write_text(json.dumps(selection, indent=1) + "\n", encoding="utf-8")
        log("roster: donor patterns " + ", ".join(
            f"eof{p['pattern']} = {p['member']} ({p['variance_share']:.1%})" for p in selection["patterns"]))
    fetches, trajectories, variants, members = [], [], [], []
    for index, row in enumerate(selected):
        anomaly_path = None
        perturbation = row.get("perturbation") or {}
        if perturbation.get("kind") == "anomaly" and selection is not None:
            member = R.resolve_member(perturbation["member"], selection)
            anomaly_path = R.write_member_anomaly(
                donor_path, member, int(perturbation["sign"]), float(perturbation["scale"]),
                expanded_dir / "rows" / row["id"] / "anomaly.json", at=tuple(perturbation["at"]),
                selection={k: v for k, v in selection.items() if k != "patterns"} | {
                    "patterns": [{key: value for key, value in p.items() if key != "projections"}
                                 for p in selection["patterns"]]}, row=row["id"], moisture_bound="pair")
        fetch, trajectory, boundary = _fetch(roster, row, raw["fetch"], hours, anomaly_path, config.parent,
                                             raw, experiment, rows_dir=expanded_dir)
        variant = {"name": row["id"], "physics": _physics(roster, row, raw), "surface": _surface(row)}
        if anomaly_path is not None:
            variant["anomaly"] = R.anomaly_identity(anomaly_path)["declaration_sha256"]
        elif perturbation.get("kind") == "anomaly":
            # Planned, not fetched: the declared pattern keeps this member distinct from its plus or minus twin.
            variant["anomaly"] = hashlib.sha256(json.dumps(perturbation, sort_keys=True).encode()).hexdigest()
        if any(_stochastic_key(row)):
            # The row's own number, so its noise is the same whichever run and place it steps in (seeds.variant_seed).
            # With the member's start time in it, as WRF's rand_seed has: the number alone gave each member the same noise
            # in every forecast cycle, so its errors never averaged out over many days.
            begin = roster.start_time(_start(roster, row)[1])
            variant["seed"] = int(f"{begin:%Y%m%d%H}") * 1_000_000 + int(row["stochastic"]["seed"])
        fetches.append(fetch)
        trajectories.append(trajectory)
        variants.append(variant)
        members.append({"member_index": index, "row": row["id"], "label": row.get("label"),
                        "engine": "regional", "start": _start(roster, row)[1], "boundary": boundary,
                        "perturbation": row.get("perturbation"),
                        "anomaly": None if anomaly_path is None else str(anomaly_path),
                        "stochastic": row.get("stochastic"), "physics": row.get("physics"),
                        "hours": roster.row_hours(row), "keepForLag": bool(row.get("keepForLag")),
                        "fetch": fetch})
    ensemble = {"members": len(selected), "recipe": "member-roster", "member_pool": True,
                "trajectories": trajectories, "member_variants": variants, "member_fetches": fetches}
    devices, per_card, placement = card_plan(len(selected), cards, members_per_card, visible=visible)
    if devices is not None:
        ensemble["member_device_ids"] = list(devices)
    ensemble["max_ordinary_members_per_device"] = per_card
    log("roster: members per card " + json.dumps({key: placement[key] for key in placement
                                                   if key in ("cards", "members_per_card", "waves", "placement")}))
    if stochastic:
        ensemble["stochastic"] = stochastic
    changed = deepcopy(raw)
    changed["ensemble"] = ensemble
    diagnostics = (roster.document.get("regional") or {}).get("diagnostics") or {}
    if diagnostics:
        # The roster's history diagnostics (the lightning threat the pooled products read): on 2026-12-10 they
        # were added to every member's config by hand.
        changed.setdefault("shared", {}).update(
            {key: (float(value) if key == "prec_acc_dt" else int(value)) for key, value in diagnostics.items()})
    target = config.parent / f"{config.stem}.roster-{roster.name}.toml"
    target.write_text(emit_experiment_toml(changed), encoding="utf-8")
    wps = config.with_suffix(".namelist.wps")
    if wps.is_file():
        # The ordinary door reads the namelist beside the config, by its name.
        (target.with_suffix(".namelist.wps")).write_bytes(wps.read_bytes())
    document = {"schema": PLAN_SCHEMA, "feature": FEATURE, "roster": roster.name,
                "roster_sha256": roster.sha256, "roster_path": None if roster.path is None else str(roster.path),
                "cycle": roster.document["cycle"], "start": start.strftime("%Y-%m-%dT%H"), "hours": hours,
                "config": str(config), "cards": placement,
                "expanded_config": str(target), "lattice": {"kind": "regional-domain", "grid": "this run's d01",
                                                           "regrid": "none (pass-through)"},
                "stochastic": stochastic, "donor": None if donor_path is None else str(donor_path),
                "selection": selection, "members": members,
                "note": "members of one run share the domain, clock and lattice; a 48 h row in a 54 h run "
                        "uses its first 48 h"}
    (expanded_dir / "roster-plan.json").write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    return target, document


def expand(args, *, log=print):
    """The go door's hook: ``args.config`` becomes the expanded member-roster config."""
    path = getattr(args, "roster", None)
    if path is None:
        if getattr(args, "roster_rows", None) or getattr(args, "roster_donor", None):
            raise RosterRefusal("--roster-rows and --roster-donor take a --roster")
        return None
    recipe = getattr(args, "recipe", None)
    if recipe not in (None, "member-roster"):
        raise RosterRefusal(f"--roster runs the member-roster recipe, not --recipe {recipe}")
    if getattr(args, "members", None) is not None or getattr(args, "trajectories", None) is not None:
        raise RosterRefusal("--roster names every member; drop --members and --trajectories")
    if getattr(args, "_roster_document", None) is not None and (
            getattr(args, "dry_run", False) or getattr(args, "readiness", False)):
        # A plain count's dry run or readiness answer leaves nothing beside CONFIG, as the ladder's does.
        from woof.ensemble.wofs_recipe import _expansion_wrote
        config = Path(args.config).resolve()
        ours = tuple(config.stem + word for word in ("-g", ".roster-", ".storm-scale-"))
        held = {path.name for path in config.parent.iterdir()}
        try:
            return _expand(args, log)
        finally:
            _expansion_wrote(*(path for path in config.parent.iterdir()
                               if path.name not in held and path.name.startswith(ours)))
    return _expand(args, log)


def _expand(args, log):
    if getattr(args, "readiness", False):
        import sys
        def log(line):                  # the document has standard output to itself
            print(line, file=sys.stderr, flush=True)
    try:
        roster = _roster_argument(args, log=log)
    except R.RosterError as error:
        raise RosterRefusal(str(error)) from None
    groups = row_groups(roster, selected_rows(roster, getattr(args, "roster_rows", None)))
    if getattr(args, "readiness", False):
        args._roster_groups_code = answer_readiness(args, roster, [row for _, _, rows in groups for row in rows])
        return {"roster": roster.name, "groups": len(groups)}
    if len(groups) == 1 and _config_clock(args.config) != (groups[0][0], max(
            roster.row_hours(row) for row in groups[0][2])):
        # One run, but not at the config's own start or length (--roster-rows m7, the 6 h earlier member):
        # run_groups writes its config at the row's start, as for several runs.
        args._roster_groups_code = run_groups(args, roster, groups, log=log)
        return {"roster": roster.name, "groups": 1}
    if len(groups) > 1:
        # Several runs (two starts, or stochastic and plain rows): one child run each, side by side on their
        # own cards, then one pooled product over every member.
        args._roster_groups_code = run_groups(args, roster, groups, log=log)
        return {"roster": roster.name, "groups": len(groups)}
    target, document = plan(roster, args.config, rows=getattr(args, "roster_rows", None),
                            donor=getattr(args, "roster_donor", None),
                            dry_run=bool(getattr(args, "dry_run", False) or getattr(args, "readiness", False)),
                            log=log, cards=getattr(args, "cards", "all"),
                            members_per_card=getattr(args, "members_per_card", "auto"),
                            visible=visible_cards())
    log(f"roster: {roster.name} {document['cycle']}Z, {len(document['members'])} regional member(s) "
        f"({', '.join(m['row'] for m in document['members'])}) -> {target.name}")
    args.config = str(target)
    args.recipe = None
    args._roster_plan = document
    return document


def answer_readiness(args, roster, rows):
    """``--readiness`` for a roster: every row's download window in one document (``woof.go_cli.members_readiness``).

    Several starts are several launches, and each answered for itself in its own log; a poll read nothing."""
    from types import SimpleNamespace
    import tomllib
    from woof import go_cli
    from woof.experiment import load_experiment
    config = Path(args.config).resolve()
    raw, experiment = tomllib.loads(config.read_text(encoding="utf-8-sig")), load_experiment(config)
    windows = []
    for index, row in enumerate(rows):
        fetch, _, _ = _fetch(roster, row, raw["fetch"], roster.row_hours(row), None, config.parent, raw, experiment)
        cycle = datetime.fromisoformat(fetch["cycle"]) + timedelta(hours=int(fetch.get("boundary_cycle_offset_hours", 0)))
        windows.append((SimpleNamespace(index=index, trajectory=SimpleNamespace(
            source=fetch["source"], cycle=cycle.replace(tzinfo=timezone.utc), member=fetch.get("member"))), fetch))
    posting = go_cli._recipe_posting(args)
    flag = posting.pop("transport", None)
    document, code = go_cli.members_readiness(
        "storm-scale" if getattr(args, "_roster_document", None) is not None else "member-roster",
        datetime.fromisoformat(roster.document["cycle"]).replace(tzinfo=timezone.utc), windows, raw, posting, flag,
        no_probe=bool(getattr(args, "no_probe", False)))
    return go_cli._print_members_readiness(document, code)


def _sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _run_record(run_dir):
    """A run's own account of its members (``ensemble-run.json``), or {} where it wrote none."""
    for path in (Path(run_dir) / "run" / "ensemble-run.json", Path(run_dir) / "ensemble-run.json"):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def file_members(run_dir, document, *, log=print, ended_well=True):
    """After a roster run: ``members/<row>/pool/`` and ``members/<row>/roster-member.json`` for every row.

    ``ended_well`` False: the run failed, and only the members it recorded as completed count. A member whose forecast failed is filed as ``failed`` and its fields stay where the run writes them (``held`` in its
    record), so `woof resume` goes on with them. THE BREAKAGE THIS PREVENTS (24 Dec 2026): a run that goes on without a
    member ends as finished, and the failed member's half forecast would have been filed as a whole one."""
    run_dir = Path(run_dir)
    ran = _run_record(run_dir)
    done = ran.get("members_completed", None if ended_well else ())
    errors = {int(index): row.get("error") for row in ran.get("failed_members") or () for index in row["member_ids"]}
    # The collector writes <run>/member-pool/<domain>/<member>/pool.json (pool.write_member_frames).
    found = {}
    for index_path in sorted(run_dir.rglob("member-pool/*/*/pool.json")):
        try:
            found.setdefault(int(json.loads(index_path.read_text(encoding="utf-8"))["member_index"]),
                             index_path.parent)
        except (OSError, ValueError, KeyError):
            continue
    if not found:
        raise RosterRefusal(f"{run_dir} holds no member pool; the run did not keep its members' fields")
    out = run_dir / "members"
    out.mkdir(exist_ok=True)
    filed = []
    for member in document["members"]:
        source = found.get(member["member_index"], run_dir / "absent")
        target = out / member["row"]
        target.mkdir(exist_ok=True)
        finished = done is None or member["member_index"] in done
        if finished and source.is_dir() and not (target / "pool").exists():
            source.rename(target / "pool")
        pool = target / "pool"
        receipt = None
        if member.get("anomaly"):
            candidate = Path(member["anomaly"]).with_name("anomaly-receipt.json")
            if candidate.is_file():
                receipt = json.loads(candidate.read_text(encoding="utf-8"))
        index = pool / "pool.json"
        record = {"schema": R.MEMBER_RECORD_SCHEMA, "row": member["row"], "label": member.get("label"),
                  "engine": "regional", "roster": document["roster"], "roster_sha256": document["roster_sha256"],
                  "cycle": document["cycle"], "run_start": document.get("start"),
                  "member_index": member["member_index"],
                  "start": member["start"], "boundary": member["boundary"], "fetch": member["fetch"],
                  "perturbation": member.get("perturbation"), "perturbation_receipt": receipt,
                  "stochastic": member.get("stochastic"), "physics": member.get("physics"),
                  "hours": member["hours"], "keepForLag": member["keepForLag"],
                  "pool": {"path": "pool", "index_sha256": _sha256(index)} if index.is_file() else None,
                  "outcome": "failed" if not finished else "succeeded" if index.is_file() else "no pool"}
        if not finished:
            record.update(pool=None, error=errors.get(member["member_index"]),
                          held=Path(os.path.relpath(source, target)).as_posix() if source.is_dir() else None)
        # In one step: the hourly maps of a set of runs read it while this run writes it.
        pending = target / "roster-member.json.pending"
        pending.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        pending.replace(target / "roster-member.json")
        filed.append(record["outcome"])
    log(f"roster: filed {len(filed)} member(s) under {out}: {filed}")
    return out


def file_after_run(args, *, log=print):
    """``woof go --roster`` after a run that returned 0: file the members of its newest run folder."""
    document = getattr(args, "_roster_plan", None)
    if document is None or getattr(args, "dry_run", False) or getattr(args, "prepare_only", False)             or getattr(args, "readiness", False):
        return None
    config = Path(args.config)
    case_root = Path(args.outdir) if getattr(args, "outdir", None) is not None else (
        config.parent / f"{config.stem}-go")
    receipts = sorted(case_root.rglob("ensemble-recipe.json"), key=lambda path: path.stat().st_mtime)
    if not receipts:
        log(f"roster: no ensemble-recipe.json under {case_root}; members not filed")
        return None
    return file_members(receipts[-1].parent, document, log=log)


def file_resumed(args, *, log=print):
    """``woof go <expanded roster config> --restart-roster`` after a resume that returned 0: file its members as
    :func:`file_after_run` files a fresh run, from the plan the expansion wrote beside the config.

    THE BREAKAGE THIS PREVENTS (restart check): a roster process started again from its sealed restart finished
    its members but filed none (no ``members/<row>/roster-member.json``), so the worker's door counted them as lost."""
    plan = Path(args.config).with_suffix("") / "roster-plan.json"
    if getattr(args, "_roster_plan", None) is None and plan.is_file():
        args._roster_plan = json.loads(plan.read_text(encoding="utf-8"))
    seal = getattr(args, "restart_roster", None)
    if seal is None:
        return file_after_run(args, log=log)
    document = getattr(args, "_roster_plan", None)
    if document is None or any(getattr(args, flag, False)
                               for flag in ("dry_run", "prepare_only", "readiness")):
        return None
    # Continuation writes into the seal directory. The recipe door puts
    # the receipt immediately above its 'run' subdirectory. A newer
    # sibling under the same case root may belong to another forecast.
    root = Path(seal).resolve().parent
    if root.name == "run" and (root.parent / "ensemble-recipe.json").is_file():
        root = root.parent
    if not (root / "ensemble-recipe.json").is_file():
        log(f"roster: no ensemble-recipe.json for {seal}; members not filed")
        return None
    return file_members(root, document, log=log)


GROUPS_SCHEMA = "gpuwm.roster-run.v1"
#: Flags a group's child run takes from this command line with their values; the door writes its own
#: --roster-rows, --roster-donor, --cards, --members-per-card and --outdir for each child.
_OWN_FLAGS = {"--roster-rows": 1, "--roster-donor": 1, "--cards": 1, "--members-per-card": 1, "--outdir": 1,
              "--members": 1, "--cycle": 1, "--source": 1, "--init": 1, "--center": 1, "--hours": 1, "--extent-km": 1,
              "--spacing-km": 1, "--levels": 1}


def _own_name(name: str) -> str:
    """The name ``woof go`` itself gives an option typed under another command's name for it."""
    from woof.cli_help import SAME_OPTION
    return next((held for names in SAME_OPTION if name in names for held in names if held in _OWN_FLAGS), name)


def _config_clock(config):
    """``(start, hours)`` of a config's [experiment] table (UTC), or None when it names neither."""
    import tomllib
    raw = tomllib.loads(Path(config).read_text(encoding="utf-8-sig"))
    table = raw.get("experiment") or {}
    start, seconds = table.get("start_time"), table.get("run_seconds")
    if start is None or seconds is None:
        return None
    start = start if hasattr(start, "strftime") else datetime.fromisoformat(str(start))
    start = start.replace(tzinfo=timezone.utc) if start.tzinfo is None else start.astimezone(timezone.utc)
    return start, int(round(float(seconds) / 3600.0))


def _retimed(raw, start, hours):
    """``raw`` (a config's TOML) moved to ``start`` and ``hours``: the run's clock and its [fetch] window."""
    from datetime import datetime as _datetime
    changed = deepcopy(raw)
    moved = []

    def walk(table):
        if isinstance(table, dict):
            if "start_time" in table and "run_seconds" in table:
                value = table["start_time"]
                table["start_time"] = (start.replace(tzinfo=None) if isinstance(value, _datetime)
                                       else start.strftime("%Y-%m-%dT%H:%M:%S"))
                table["run_seconds"] = float(hours) * 3600.0
                moved.append(table)
            for value in table.values():
                walk(value)
    walk(changed)
    if len(moved) != 1:
        raise RosterRefusal(f"the config names its start and length in {len(moved)} tables; the roster door "
                            "moves exactly one (start_time and run_seconds)")
    changed["fetch"]["cycle"] = start.strftime("%Y-%m-%dT%H")
    # This window is the config's own source's; each member's download has its own table, checked by itself. A run of the
    # members started six hours earlier is six hours longer, and past 42 hours that ran beyond HRRR's last lead (48),
    # so the whole set was refused although those members take only their start from HRRR.
    from woof.domain_wizard import _named_cycle_horizon
    last = _named_cycle_horizon(str(changed["fetch"].get("source")), changed["fetch"]["cycle"])
    changed["fetch"]["hours"] = int(hours) if last is None else min(int(hours), int(last))
    return changed


def _child_argv(args, config, rows, *, donor, per_card, outdir):
    """The child's ``woof go`` line: this command's own flags, with the group's config and rows."""
    import sys
    argv = list(sys.argv[1:])
    tail = []
    # `woof ensemble` is the same launch by another name (woof.ensemble.wofs_recipe.prepare_launch).
    command = next((word for word in argv if word in ("go", "ensemble")), None)
    if command is not None:
        after = argv[argv.index(command) + 1:]
        skip = 0
        for index, token in enumerate(after):
            if skip:
                skip -= 1
                continue
            name = _own_name(token.split("=", 1)[0])
            if name in _OWN_FLAGS:
                skip = 0 if "=" in token else _OWN_FLAGS[name]
                continue
            if name == "--roster":
                skip = 0 if "=" in token else 1
                continue
            # As paths: ./case.toml, or a\\case.toml typed with a slash, is the same file. It was handed on beside the
            # group's own config, and every run stopped with "unrecognized arguments".
            if Path(token) in (Path(args.config), Path(getattr(args, "_launch_config", None) or args.config)):
                continue
            tail.append(token)
    else:
        tail = [flag for flag, on in (("--prepare-only", getattr(args, "prepare_only", False)),
                                      ("--dry-run", getattr(args, "dry_run", False)),
                                      ("--readiness", getattr(args, "readiness", False)),
                                      ("--keep-member-files", getattr(args, "keep_member_files", None)),
                                      ("--no-memory-gate", getattr(args, "no_memory_gate", False))) if on]
    if getattr(args, "edge_hold", None) is not None and not any(
            token.split("=", 1)[0] == "--edge-hold" for token in tail):
        tail += ["--edge-hold", str(args.edge_hold)]
    line = [sys.executable, "-m", "woof", "go", str(config), "--roster", str(Path(args.roster).resolve()),
            "--roster-rows", ",".join(row["id"] for row in rows), "--members-per-card", str(per_card),
            "--cards", "all", *tail]
    if donor is not None:
        line += ["--roster-donor", str(donor)]
    if outdir is not None:
        line += ["--outdir", str(outdir)]
    return line


def run_groups(args, roster, groups, *, log=print, launch=None, visible=None, poll_seconds=5.0):
    """Run each group of rows as its own roster run, side by side on its own cards; returns the exit code.

    On cards each card's pair (members per card, two by default) is its own run on its own card, started when the
    card is free, so a pair steps as soon as its own members are prepared; an odd member shares a card another run
    left a place on.  With no card each group is one run, one after another.  Every group's members are filed as usual; then one
    ``gpuwm.pooled-products.v1`` set over all members is drawn by valid time from the roster's cycle, with the
    totals of a member from an earlier start counted from the roster's cycle (:mod:`woof.ensemble.pool`).

    A member whose forecast fails does not cost the others their maps: while at least half of the members, and at least
    two, finish, the hours it did not reach are drawn from those that did ("9 of 10 members"), and the command ends as
    finished (exit code 0) with a note that names it. THE BREAKAGE THIS PREVENTS (24 Dec 2026): one failed run of eight
    left the other seven, forecast to their end, without a map of any later hour.
    ``launch(argv, env, log_path)`` returns a process with ``poll()``; tests pass their own.
    """
    import subprocess
    import time
    import tomllib
    from woof.toml_document import emit_experiment_toml
    config = Path(args.config).resolve()
    raw = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    if not isinstance(raw.get("fetch"), dict):
        raise RosterRefusal("a roster run fetches each member's own trajectory; this config has no [fetch] table "
                            "(write it with woof domain)")
    if getattr(args, "cycle", None) is not None:
        # Each run's config is the roster's own start (C, C-6); --cycle would re-time them all to one cycle.
        raise RosterRefusal("--cycle re-times one config, and this roster runs at two starts or with mixed stochastic "
                            "physics as several runs: write the config at the cycle (woof domain --cycle) and run "
                            "--roster on it")
    # What each run would refuse is refused here: --data-dir passed this door, 1.4 GB of the donor were downloaded, and
    # then every run ended on it.
    from woof.go_cli import GoRefusal, _refuse_recipe_unconsumed
    try:
        _refuse_recipe_unconsumed(args)
    except GoRefusal as refused:
        raise RosterRefusal(str(refused)) from refused
    dry = bool(getattr(args, "dry_run", False) or getattr(args, "readiness", False))
    prepare_only = bool(getattr(args, "prepare_only", False))
    root = config.parent / f"{config.stem}.roster-{roster.name}"
    (root / "logs").mkdir(parents=True, exist_ok=True)
    if not dry and not prepare_only and (root / "pooled").is_dir():
        # THE BREAKAGE THIS PREVENTS: an hour that is drawn is kept, so the same command given again kept the maps of the
        # launch before it, "9 of 10 members" included, and drew only the hours those had not reached.
        number = next(n for n in range(1, 10000) if not (root / f"pooled-{n}").exists())
        (root / "pooled").rename(root / f"pooled-{number}")
        log(f"roster: the maps of the launch before this one are now in {root / f'pooled-{number}'}")
    anomalies = [row for _, _, rows in groups for row in _anomaly_rows(rows)]
    donor = getattr(args, "roster_donor", None)
    # The donor is built beside the runs that need none (the plain, lower-boundary and earlier-start pairs step
    # while GEFS downloads); a run with an anomaly row starts once it is there.
    donor_build = None
    if anomalies and donor is None:
        donor = root / "donors" / "gefs" / "donor.json"
        if dry and not donor.is_file():
            donor = None    # each run's own dry run names the rows whose pattern the run fetches (plan)
        elif not donor.is_file():
            import threading
            longest = max(max(roster.row_hours(row) for row in rows) for _, _, rows in groups
                          if _anomaly_rows(rows))
            donor_build = {"error": None}

            def build():
                try:
                    R.prepare_gefs_donor(roster, donor.parent, log=log,
                                         extra_hours=max(0, longest - max(roster.row_hours(r) for r in anomalies)))
                except Exception as error:  # noqa: BLE001 - reported as the runs it holds back
                    donor_build["error"] = f"{type(error).__name__}: {error}"
            donor_build["thread"] = threading.Thread(target=build, name="roster-donor", daemon=True)
            donor_build["thread"].start()
    visible = visible_cards() if visible is None else visible
    spec = getattr(args, "members_per_card", "auto")
    total = len(selected := [row for _, _, rows in groups for row in rows])
    _, per_card, _ = card_plan(total, getattr(args, "cards", "all"), spec, visible=visible)
    cards = None if visible is None else named_cards(getattr(args, "cards", "all"), visible)
    # On cards, every card's pair is its own run on that card: it prepares there and steps as soon as its own two
    # members are prepared, beside the other pairs (one process's members wait for its slowest preparation).  On no
    # card (a CPU preparation) each group is one run, so its members share their downloads and decode.
    outdir = getattr(args, "outdir", None)
    plans = []
    for index, (start, switches, rows) in enumerate(groups, 1):
        group = f"g{index}-{start:%d%HZ}" + ("-stoch" if any(switches) else "")
        hours = max(roster.row_hours(row) for row in rows)
        chunks = ([rows] if cards is None else [rows[k:k + per_card] for k in range(0, len(rows), per_card)])
        for number, chunk in enumerate(chunks, 1):
            name = group if len(chunks) == 1 else f"{group}-c{number}"
            child = config.with_name(f"{config.stem}-{name}.toml")
            child.write_text(emit_experiment_toml(_retimed(raw, start, hours)), encoding="utf-8")
            wps = config.with_suffix(".namelist.wps")
            if wps.is_file():
                child.with_suffix(".namelist.wps").write_bytes(wps.read_bytes())
            # The folder this command reads the run's members from, passed to the run as --outdir.  Without
            # it the run, given --roster, writes under its expanded config's name
            # (<child>.roster-<name>-go) and the pooled maps found no member under <child>-go.
            child_out = Path(outdir) / name if outdir is not None else child.with_name(f"{child.stem}-go")
            plans.append({"group": name, "start": start.strftime("%Y-%m-%dT%H"), "hours": hours,
                          "stochastic": {"sppt": switches[0], "skeb": switches[1]},
                          "rows": [row["id"] for row in chunk], "config": str(child),
                          "places": 0 if cards is None else len(chunk),
                          "needs_donor": bool(_anomaly_rows(chunk)),
                          "log": str(root / "logs" / f"{name}.log"),
                          "outdir": str(child_out), "started": None,
                          "argv": _child_argv(args, child, chunk, donor=donor, per_card=per_card,
                                              outdir=child_out)})
    log(f"roster: {roster.name} as {len(plans)} runs from one command: " + "; ".join(
        f"{p['group']} ({', '.join(p['rows'])})" for p in plans))

    def start_child(plan_row, assigned):
        env = dict(os.environ)
        if assigned is not None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(visible[c] for c in assigned)
        plan_row["cards"] = None if assigned is None else [visible[c] for c in assigned]
        plan_row["started"] = time.time()
        log(f"roster: {plan_row['group']} starts on cards {plan_row['cards']}: {' '.join(plan_row['argv'][2:])}")
        if launch is not None:
            return launch(plan_row["argv"], env, Path(plan_row["log"]))
        stream = open(plan_row["log"], "ab")
        return subprocess.Popen(plan_row["argv"], env=env, stdout=stream, stderr=subprocess.STDOUT,
                                cwd=str(config.parent))

    # Free places per card.  A run takes one card; an odd member goes where another run left a place free.
    places = None if cards is None else {card: per_card for card in cards}

    def take_probe(row):
        return [card for card in cards if places[card] >= row["places"]] or None

    def take(row):
        need = row["places"]
        fits = [card for card in cards if places[card] >= need]
        if not fits:
            return None
        partial = [card for card in fits if places[card] < per_card]
        card = (partial if need < per_card and partial else fits)[0]
        places[card] -= need
        return {card: need}

    hourly = None if (dry or prepare_only) else _HourlyPool(roster, plans, root, log=log)
    pending, running = list(plans), {}

    def donor_state():
        if donor_build is None:
            return "ready"
        if donor_build["thread"].is_alive():
            return "building"
        return "failed" if donor_build["error"] else "ready"

    # A stop of this command (SIGTERM, as the worker sends) stops every run it started.
    import signal
    import threading as _threading
    previous = None

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    if _threading.current_thread() is _threading.main_thread():
        previous = signal.signal(signal.SIGTERM, stop)
    try:
        while pending or running or (donor_build is not None and donor_build["thread"].is_alive()):
            state = donor_state()
            for row in list(pending):
                if row["needs_donor"] and state == "failed":
                    row["exit_code"], row["refused"] = 1, f"the GEFS donor was not built: {donor_build['error']}"
                    log(f"roster: {row['group']} not started: {row['refused']}")
                    pending.remove(row)
                    continue
                if row["needs_donor"] and state != "ready":
                    continue  # waits for the donor; the runs behind it that need none go first
                if places is None:
                    if running:
                        break  # no card: the preparations run one group at a time on the CPU
                    running[row["group"]] = (start_child(row, None), None, row)
                else:
                    taken = take(row)
                    if taken is None:
                        break
                    running[row["group"]] = (start_child(row, list(taken)), taken, row)
                pending.remove(row)
            if not running and pending and donor_state() != "building" and places is not None                 and all(take_probe(row) is None for row in pending):
                break
            for name, (process, assigned, row) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                row["exit_code"] = int(code)
                row["seconds"] = round(time.time() - row["started"], 1)
                log(f"roster: {name} ended with exit {code} after {row['seconds']} s (log {row['log']})")
                if dry and Path(row["log"]).is_file():
                    # The plan is what a dry run is for: each run's own is printed here, not left in its log file.
                    for line in Path(row["log"]).read_text(encoding="utf-8", errors="replace").splitlines():
                        log(f"  {name}: {line}")
                if assigned is not None:
                    for card, count in assigned.items():
                        places[card] += count
                del running[name]
            if hourly is not None:
                hourly.poll()
            if running or (donor_build is not None and donor_build["thread"].is_alive()):
                time.sleep(poll_seconds)
    finally:
        for name, (process, assigned, row) in list(running.items()):
            if hasattr(process, "terminate") and process.poll() is None:
                log(f"roster: stopping {name}")
                process.terminate()
        for name, (process, assigned, row) in list(running.items()):
            if hasattr(process, "wait"):
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    process.kill()
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    failed = [row["group"] for row in plans if row.get("exit_code")]
    receipt = {"schema": GROUPS_SCHEMA, "feature": FEATURE, "roster": roster.name, "roster_sha256": roster.sha256,
               "cycle": roster.document["cycle"], "hours": roster.hours, "members_per_card": per_card,
               "cards": None if cards is None else [visible[c] for c in cards],
               "donor": None if donor is None else str(donor), "groups": plans, "failed": failed}
    code = 1 if failed else 0
    lost, note = {}, None
    # A source that posts late (exit 75) ends the set, as it ends one run: the command is given again once it has posted.
    late = [row for row in plans if row.get("exit_code") == 75]
    drawable = not dry and not prepare_only and not late
    if late and not dry and not prepare_only:
        log(f"roster: a source of {', '.join(rid for row in late for rid in row['rows'])} had not posted in time: give the "
            f"same command again once it has (see {late[0]['log']})")
    if drawable:
        from woof.ensemble.execution import may_lose
        lost, rows = _members_not_finished(roster, plans, log=log), [rid for row in plans for rid in row["rows"]]
        if lost:
            gone = [rid for rid in rows if rid in lost]
            note = (f"{len(rows) - len(gone)} of {len(rows)} members finished; {', '.join(gone)} did not. ")
            drawable = len(gone) <= may_lose(len(rows))
            note += (f"The maps of the hours {'it' if len(gone) == 1 else 'they'} did not reach are drawn from the others"
                     if drawable else "That is too few for maps of the later hours")
            receipt.update(members_not_completed=gone, note=note,
                           failed_members=[{"row": rid, "error": lost[rid]} for rid in gone])
    if drawable:
        try:
            receipt["pooled"] = _pool_groups(roster, plans, root, config, log=log, hourly=hourly, lost=lost)
            if all(any(rid in lost for rid in row["rows"]) for row in plans if row.get("exit_code")):
                code = 0                          # each run that failed is told by its failed member
            # The maps of all members lie beside the config, not under --outdir, which holds each run's own: say where.
            log(f"ensemble: maps of all members together: {root / 'pooled' / 'maps'}; "
                f"each run's own: {', '.join(str(_case_root(row)) for row in plans)}")
        except (OSError, ValueError, RuntimeError) as error:
            receipt["pooled"] = {"refused": str(error)}
            log(f"roster: pooled products not drawn: {error}")
            code = 1
    (root / "roster-run.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    if note is not None:
        log(f"roster: {note}")
        for rid, why in lost.items():
            log(f"roster: {rid} did not finish: {why}")
        again = _again(getattr(args, "roster", None), plans, root, lost)
        if again:
            log("roster: these commands run what failed again and draw every hour from all members:")
            for line in again:
                log(f"  {line}")
    if failed and code:
        log(f"roster: {len(failed)} of {len(plans)} runs failed: {failed}; see {root / 'logs'}")
    return code


def _case_root(row):
    return Path(row["outdir"]) if row.get("outdir") else Path(row["config"]).with_name(Path(row["config"]).stem + "-go")


def _of_this_launch(row, pattern):
    """Files under a run's folder written since it was started, oldest first: an earlier launch's run folders stay
    beside it, and their members are not this set's."""
    if row.get("started", 0.0) is None:
        return []                                 # not started yet: whatever is there is an earlier launch's
    since, found = float(row.get("started", 0.0)) - 5.0, []
    for path in _case_root(row).rglob(pattern):
        try:
            found.append((path.stat().st_mtime, str(path)))
        except FileNotFoundError:                 # filed meanwhile (file_members moves a member's folder)
            continue
    return [Path(path) for when, path in sorted(found) if when >= since]


def _plan_document(roster, row):
    """The plan a run of the set wrote for its own rows, or None before it did."""
    config = Path(row["config"])
    path = config.with_name(f"{config.stem}.roster-{roster.name}") / "roster-plan.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _filed(row):
    """``{row id: (its member folder, its record)}`` of the members a run has filed in this launch, the newest of each."""
    records = [(path.parent, json.loads(path.read_text(encoding="utf-8")))
               for path in _of_this_launch(row, "members/*/roster-member.json")]
    return {record["row"]: (folder, record) for folder, record in records}


def _members_not_finished(roster, plans, *, log=print):
    """``{row id: why}`` of the set's members whose forecasts did not finish, once every run has ended.

    A run that failed did not file its members, so they are filed here: of a pair on one card the other member went on to
    its end, and its fields count."""
    lost = {}
    for row in plans:
        if row.get("exit_code"):
            document = _plan_document(roster, row)
            folders = _of_this_launch(row, "ensemble-recipe.json")
            if document is not None and folders:
                try:
                    file_members(folders[-1].parent, document, log=log, ended_well=False)
                except (RosterRefusal, OSError, ValueError) as error:
                    log(f"roster: {row['group']}: {error}")
        filed = _filed(row)
        for rid in row["rows"]:
            record = filed[rid][1] if rid in filed else {}
            if record.get("outcome") == "failed" or row.get("exit_code") and record.get("outcome") != "succeeded":
                lost[rid] = record.get("error") or row.get("refused") or f"see {row['log']}"
    return lost


def _again(roster_path, plans, root, lost):
    """The commands that run the failed members again and then draw the whole set, for those whose runs can go on."""
    words = []
    for row in plans:
        seals = _of_this_launch(row, "ensemble-restart.json")
        if seals and any(rid in lost for rid in row["rows"]):
            folder = seals[-1].parent
            folder = folder.parent if (folder.parent / "ensemble-recipe.json").is_file() else folder
            words.append(f"woof resume {row['config']} --outdir {folder}")
    if not words:
        return []
    # The folders the members lie in once resumed. THE BREAKAGE THIS PREVENTS: with too few members left for maps
    # members.json was never written, and the command printed here ended on a file that was not there.
    listing = root / "members-again.json"
    members = []
    for row in plans:
        filed = _filed(row)
        members += [{"pool": str(filed[rid][0]), "id": rid} if rid in filed else {"id": rid, "finished": False}
                    for rid in row["rows"]]
    listing.write_text(json.dumps({"members": members}, indent=1) + "\n", encoding="utf-8")
    return [*words, f"woof ensemble-products --members {listing} --lattice {roster_path} "
                              f"--out {root / 'pooled-again'}"]


class _HourlyPool:
    """The pooled products of every run's members, hour by hour while the runs step.

    Each run's collector writes its members' fields per hour (``member-pool/<domain>/<member>/``); an hour is drawn
    once every member of every run has written it, so the product's maps follow the slowest member, as one run's
    own collector does.  Totals count from the roster's cycle (an earlier start's rain at C is subtracted).
    """

    def __init__(self, roster, plans, root, *, log=print):
        self.roster, self.plans, self.out, self.log = roster, plans, root / "pooled", log
        self.drawn, self.frames, self.failed = set(), [], None

    def members(self, *, filed=False):
        from woof.ensemble import pool as P
        members = []
        for row in self.plans:
            plan_document = _plan_document(self.roster, row)
            if plan_document is None:
                return None
            lag = int((self.roster.cycle - datetime.strptime(plan_document["start"], "%Y-%m-%dT%H").replace(
                tzinfo=timezone.utc)).total_seconds() // 3600)
            found = {}
            if not filed:
                for path in _of_this_launch(row, "member-pool/*/*/pool.json"):
                    try:
                        index = int(json.loads(path.read_text(encoding="utf-8"))["member_index"])
                    except (OSError, ValueError, KeyError):
                        continue
                    rows = {m["member_index"]: m["row"] for m in plan_document["members"]}
                    if index in rows:
                        found[rows[index]] = path.parent
            # A run that ended has filed its members. THE BREAKAGE THIS PREVENTS: from then on this found no pool for them,
            # and no later hour was drawn while the other runs still stepped.
            found.update({rid: folder / "pool" for rid, (folder, _) in _filed(row).items() if (folder / "pool").is_dir()})
            for member in plan_document["members"]:
                folder = found.get(member["row"])
                if folder is None or not (folder / "pool.json").is_file():
                    return None
                # The row's label too, as its filed record carries it. THE BREAKAGE THIS PREVENTS: an hour drawn here named
                # its members by id alone and the filed members by id and label, so after a failed hourly draw
                # _pool_groups could not add the remaining hours to this output and their maps were lost.
                members.append(P.MemberPool(folder, identity=member["row"], lag_hours=lag, label=member.get("label")))
        return members

    def poll(self, *, filed=False):
        from woof.ensemble import pool as P
        if self.failed is not None:
            return
        members = ()
        try:
            members = self.members(filed=filed)
            if not members:
                return
            start, end = self.roster.cycle, self.roster.cycle + timedelta(hours=self.roster.hours)
            ready = sorted(set.intersection(*(set(m.frames) for m in members)))
            for valid in ready:
                if valid in self.drawn or not start <= valid <= end:
                    continue
                # One hour into the roster's one pooled output: the spool is resumed and the receipt's
                # frames merged (a fresh collection per hour was refused from the second hour on, "ensemble
                # manifest already exists").
                receipt = P.collect(members, self.out, start=start, hours=self.roster.hours, origin=start,
                                    only=[valid], log=self.log)
                self.drawn.add(valid)
                self.frames = sorted(receipt["frames"], key=lambda f: f["valid_time"])
                receipt["frames"] = self.frames
                (self.out / "pooled-products.json").write_text(json.dumps(receipt, indent=1) + "\n",
                                                                encoding="utf-8")
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            if isinstance(error, FileNotFoundError) and not filed and (
                    not members or any(not (member.path / "pool.json").is_file() for member in members)):
                return                            # a run ended and filed its members meanwhile: the next look finds them there
            self.failed = str(error)
            self.log(f"roster: hourly pooled products stopped: {error}")


def _pool_groups(roster, plans, root, config, *, log=print, hourly=None, lost=()):
    """Every group's filed members as one pooled product, by valid time from the roster's cycle.

    ``lost`` (row ids): members whose forecasts failed. The hours they did not reach are drawn from the others."""
    from woof.ensemble import pool as P
    members = []
    labels = {row["id"]: row.get("label") for row in roster.rows} if lost else {}
    for row in plans:
        newest = _filed(row)
        missing = [rid for rid in row["rows"] if rid not in newest and rid not in lost]
        if missing:
            raise ValueError(f"group {row['group']} filed no member for rows {missing} under {_case_root(row)}")
        for rid in row["rows"]:
            folder, record = newest.get(rid, (None, {}))
            if rid in lost and not record.get("held") and record.get("outcome") != "succeeded":
                members.append({"id": rid, "label": record.get("label") or labels.get(rid), "finished": False})
            else:
                members.append({"pool": str(folder), "id": rid})
    listing = root / "members.json"
    listing.write_text(json.dumps({"members": members}, indent=1) + "\n", encoding="utf-8")
    if hourly is not None and hourly.failed is None and not lost:
        # The hours the runs had not all written while they stepped, from the filed pools.
        hourly.poll(filed=True)
        if hourly.failed is None:
            return {"members": str(listing), "out": str(root / "pooled"), "frames": len(hourly.frames),
                    "hourly": True, "drawn_while_stepping": sorted(v.isoformat() for v in hourly.drawn)}
    pooled = P.load_members(listing)
    only = None
    if (root / "pooled" / "d01" / "ensemble-manifest.json").is_file():
        # Hours drawn while the runs stepped stand; the rest are drawn into the same output.
        end = roster.cycle + timedelta(hours=roster.hours)
        only = sorted(v for v in set.intersection(*(set(m.frames) for m in pooled if m.finished))
                      if roster.cycle <= v <= end)
    receipt = P.collect(pooled, root / "pooled", start=roster.cycle, hours=roster.hours, log=log, only=only)
    return {"members": str(listing), "out": str(root / "pooled"), "frames": len(receipt["frames"]),
            "rebased": receipt.get("accumulations"),
            **({"members_left_out": sorted(lost)} if lost else {})}
