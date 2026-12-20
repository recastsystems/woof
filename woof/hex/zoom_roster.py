"""A member roster through the zoom-globe ensemble door (experimental, opt-in).

    woof hex mesh-plan --global-mesh --generate --run --roster ROSTER.json --card KEY --cards N --out-dir RUN

WHAT WAS MISSING (the storm-scale ensemble, 10 Dec 2026): the zoom-globe ensemble door (``--members``) ran members of
ONE source row (its members, or generated stochastic identities on its one start, crossed with lags).  A storm-scale
ensemble is built differently: its members start from the newest radar-fed analysis inside the core and differ by
outside state (GFS or IFS), by a large-scale perturbation taken from a global ensemble (a member minus the ensemble's
mean, added to the analysis with a sign and a scale), by the lower boundary, by the analysis's age and by stochastic
physics.  The site writes the members as a table, ``gpuwm.roster.v1`` (one row per member, both engines in one
file); this module reads the rows whose engine is ``hex`` and runs every one of them as a member of ONE zoom-globe
ensemble: one mesh and static, every start beside them, one card queue, one record.

EACH ROW KIND IS DATA OVER ONE PATH (no per-member code path):

  start          ``centre`` (the roster's ``centre.hex``: today hrrr-gfs, HRRR inside, GFS outside, or
                 another start by one header field) or a named row and cycle (``{source, cycle, boundaryCycle,
                 member, outsideMember, leadHours}``; any blend row of the table, hrrr-ifs included) with
                 ``cycleLagHours``.  A start earlier than the roster's cycle runs from its own analysis and writes
                 history from the roster's cycle (its hours 6-54 are the product's 0-48).
  perturbation   ``anomaly``: start = centre + sign x scale x (init(donor member) - init(donor mean)), both donor inits
                 built on the zoom mesh by the init's own path; the donor mean is a pseudo-member (the mean of the
                 donor's perturbed members' decoded files, on the donor's own grid, initialised like any member);
                 ``member`` is N or eofK (woof's shared selector, :func:`woof.ensemble.roster.select_members`).
                 Moves potential temperature, vapour, edge-normal wind (and their reconstructed and 10 m / 2 m
                 diagnostics); mass and pressure are rebuilt by the init's own discrete hydrostatic relation
                 (woof.hex.init_balance's stencil) as an increment on the centre; condensate, soil, surface, sea,
                 snow, ice and land are the centre's bytes.
                 ``lower-boundary``: soil moisture x ``soilMoistureScale`` (bounded by the soil class's porosity) and
                 ``sstOffsetK`` on open water.
  stochastic     ``{sppt, skeb, seed}`` per row, or null (no stochastic physics).
  physics, hours, keepForLag
                 per row.

Every derived start carries a receipt (``members/<id>/roster-member.json``) with the checks of the design's section 2:
vapour moved by ratio (never below zero) and held at saturation (clipped cells and vapour removed reported per level),
anomaly bounds
(capped, refused past 0.5 % of a field's points), hydrostatic consistency against the centre (<= 1.01 x the centre's
own largest column residual), untouched fields byte-equal, the pair's mean equal to the centre before clipping, and
zero in, zero out.  A row this engine cannot run is refused by name at plan, before any download.
"""

from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import math
import os
import shutil
import struct
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .errors import MpasPortError
from .netcdf_lock import NETCDF

ROSTER_SCHEMA = "gpuwm.roster.v1"
MEMBER_SCHEMA = "gpuwm-hex.roster-member/v1"
POOL_SCHEMA = "gpuwm-hex.roster-pool/v1"
ENGINE = "hex"
ENGINES = ("hex", "regional", "reuse")
#: The worker's feature name for this door (hex_doors.ROSTER_FEATURE).
FEATURE = "hex-roster-v1"
#: A roster donor name -> the init-sources row that serves its members.  A new donor is a line here.
DONOR_ROWS = {"gefs": "gefs", "ecmwf-ens": "ifs-ens", "refs": "rrfs-ens"}
#: Anomaly bounds (the design's section 2: woof's PHYSICAL_BOUNDS, both engines): temperature K, vapour kg/kg,
#: wind m/s, surface pressure Pa.  Height (200 m) has no field on the model's height levels; its role is held by
#: the top-pressure and surface-pressure bounds.
BOUNDS = {"temperature": 5.0, "qv": 0.005, "wind": 15.0, "surface_pressure": 2000.0}
#: A field whose capped share passes this refuses the member: a donor or alignment fault.
REFUSE_SHARE = 0.005
#: The vapour offset the ratio is formed with, (member + Q0) / (mean + Q0) (kg/kg, 0.01 g/kg): in moist air the plain
#: ratio, in air drier than this a ratio near one. THE BREAKAGE IT PREVENTS (r600, 2026-12-10T18, GEFS p07 about the
#: mean): the plain ratio reached 466 aloft, where the mean holds next to no vapour, and the minus member's stratosphere
#: was moistened to saturation (13 % of a level's vapour then removed by the ceiling).
VAPOUR_OFFSET = 1e-5
#: The ratio's bound: a member's vapour is at most this many times the centre's, or that fraction of it. THE BREAKAGE IT
#: PREVENTS (the same case): the ratio's tails reached 119 (a dry slot in the donor member mirrored by the minus member
#: as a moist one), and the minus member's air at 7-9 km was moistened to saturation (12.9 % of a level's vapour then
#: removed by the ceiling, cloud made in the first step). |ratio| past 3 was 0.45 % of points (6.3 % of the worst
#: level); it is an amplitude bound, reported, not a refusal.
VAPOUR_RATIO_BOUND = 3.0
#: The member's largest hydrostatic column residual may be at most this many times the centre's own.
HYDROSTATIC_RATIO = 1.01
#: The pair's mean equals the centre on every perturbed field to this relative tolerance (before clipping), with each
#: field's floor (the relative error of a value near zero is read against it).
PAIR_RELATIVE = 1e-6
PAIR_FLOOR = {"theta": 1.0, "u": 1.0, "qv": 1e-6}
#: Fields a perturbation moves additively, by kind: theta and its diagnostics by the temperature anomaly, the wind
#: and its diagnostics by the wind anomaly, vapour by the vapour anomaly.
ANOMALY_FIELDS = {"theta": "temperature", "u": "wind", "uReconstructZonal": "wind", "uReconstructMeridional": "wind",
                  "u10": "wind", "v10": "wind", "t2m": "temperature", "qv": "qv", "q2": "qv"}
#: Fields left as the centre's bytes by every anomaly row (checked byte for byte after the start is written).
UNTOUCHED = ("qc", "qr", "qi", "qs", "qg", "qh", "nc", "ni", "nr", "ns", "ng", "nifa", "nwfa", "volg", "tke", "qir", "qib",
             "smois", "sh2o", "tslb", "skintemp", "sst", "tmn", "snow", "snowh", "snowc", "xice", "seaice",
             "landmask", "ivgtyp", "isltyp", "ter", "w", "rho_base", "theta_base", "pressure_base", "zgrid", "zz")
CONDENSATE = ("qc", "qr", "qi", "qs", "qg", "qh")
#: Porosity (SMCMAX) of the STATSGO soil classes 1-19 (WRF SOILPARM.TBL, STAS; public-domain WRF data): the upper
#: bound a scaled soil moisture is held to.  Class 14 is water (no soil moisture is moved there).
POROSITY_STAS = (0.339, 0.421, 0.434, 0.476, 0.484, 0.439, 0.404, 0.464, 0.465, 0.406, 0.468, 0.468, 0.439,
                 1.0, 0.20, 0.421, 0.468, 0.200, 0.339)
WATER_FIELDS = ("sst", "skintemp", "tmn")


class RosterRefusal(MpasPortError):
    """A roster (or one of its rows) this engine cannot run, refused by name."""


# ---------------------------------------------------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------------------------------------------------
def _shared():
    """woof's shared roster module (schema, validator, member selector), or None when this install lacks it."""
    try:
        from woof.ensemble import roster as shared
    except ImportError:
        return None
    return shared


def _cycle(text: Any, what: str) -> _dt.datetime:
    if not isinstance(text, str):
        raise RosterRefusal(f"{what} is {text!r}; the site resolves every cycle to YYYY-MM-DDTHH before the job")
    try:
        return _dt.datetime.strptime(text, "%Y-%m-%dT%H").replace(tzinfo=_dt.timezone.utc)
    except ValueError:
        raise RosterRefusal(f"{what} is {text!r}, not YYYY-MM-DDTHH (the site resolves 'C-6' and the like before "
                            "the job)") from None


def _label(when: _dt.datetime) -> str:
    return when.strftime("%Y-%m-%dT%H")


def check(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The roster's header and rows as this engine reads them, each fault named by its field."""
    if not isinstance(doc, Mapping):
        raise RosterRefusal("a roster is a JSON object")
    if doc.get("schema") != ROSTER_SCHEMA:
        raise RosterRefusal(f"schema is {doc.get('schema')!r}; this door reads {ROSTER_SCHEMA}")
    _cycle(doc.get("cycle"), "cycle")
    hours = doc.get("hours")
    if not isinstance(hours, (int, float)) or not hours > 0:
        raise RosterRefusal(f"hours is {hours!r}; a positive number of hours")
    place = doc.get("place") or {}
    for key, limit in (("lat", 90.0), ("lon", 180.0)):
        value = place.get(key)
        if not isinstance(value, (int, float)) or abs(value) > limit:
            raise RosterRefusal(f"place.{key} is {value!r}")
    rows = doc.get("rows")
    if not isinstance(rows, list) or not rows:
        raise RosterRefusal("rows is empty; a roster names its members")
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise RosterRefusal(f"rows[{index}] is not an object")
        ident = row.get("id")
        if not isinstance(ident, str) or not ident.strip() or "/" in ident or ident.startswith("."):
            raise RosterRefusal(f"rows[{index}].id is {ident!r}; a short name (it names the member's folder)")
        if ident in seen:
            raise RosterRefusal(f"rows[{index}].id {ident!r} repeats; every member has its own id")
        seen.add(ident)
        engine = row.get("engine")
        if engine not in ENGINES:
            raise RosterRefusal(f"rows[{index}] ({ident}).engine is {engine!r}; one of {', '.join(ENGINES)}")
    if any(row.get("engine") == ENGINE for row in rows):
        block = doc.get("hex") or {}
        for key in ("coreRadiusKm", "fineDxM", "backgroundKm"):
            value = block.get(key)
            if not isinstance(value, (int, float)) or not value > 0:
                raise RosterRefusal(f"hex.{key} is {value!r}; the zoom globe's shape is the roster's")
        if not isinstance(block.get("physics"), str):
            raise RosterRefusal("hex.physics names the suite the zoom globe runs (hrrrv5)")
        centre = (doc.get("centre") or {}).get("hex")
        if any(row.get("start", "centre") == "centre" for row in rows if row.get("engine") == ENGINE):
            if not isinstance(centre, Mapping) or not centre.get("source"):
                raise RosterRefusal("centre.hex.source is missing; a hex row starting from 'centre' reads it")
            _cycle(centre.get("cycle", doc.get("cycle")), "centre.hex.cycle")
    return dict(doc)


def load(path: str | Path) -> dict[str, Any]:
    """The roster at ``path``: read and validated by woof's shared module when this install has it (its validator
    names the bad field), and always by this engine's own reading of the rows it runs."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RosterRefusal(f"--roster {path}: {error}") from None
    shared = _shared()
    if shared is not None and hasattr(shared, "validate"):
        try:
            shared.validate(doc)
        except Exception as error:   # the shared validator's own exception names the field
            raise RosterRefusal(f"--roster {path}: {error}") from None
    return check(doc)


def hex_rows(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(row) for row in doc["rows"] if row.get("engine") == ENGINE]


def window(doc: Mapping[str, Any]) -> str | None:
    """The roster lattice as the products door's converter window (``region:CLAT,CLON,W_KM,H_KM``): the regional
    domain's box, or None when the roster names none."""
    domain = (doc.get("regional") or {}).get("domain") or {}
    try:
        return (f"region:{float(domain['lat']):.4f},{float(domain['lon']):.4f},"
                f"{float(domain['widthKm']):.0f},{float(domain['heightKm']):.0f}")
    except (KeyError, TypeError, ValueError):
        return None


#: The door words the roster names: given beside --roster, each is refused (the roster is the one place they live).
ROSTER_OWNS = (("--point", "point", None), ("--source", "source", None), ("--cycle", "cycle", None),
               ("--boundary-cycle", "boundary_cycle", None), ("--members", "members", None),
               ("--member", "member", None), ("--outside-member", "outside_member", None),
               ("--lagged", "lagged", None), ("--lead-hours", "lead_hours", 0), ("--stochastic", "stochastic", None),
               ("--sppt", "sppt", None), ("--skeb", "skeb", None), ("--from-last-hour", "from_last_hour", False))


def apply_to_arguments(doc: Mapping[str, Any], arguments: Any) -> None:
    """Fill the zoom door's words from the roster's header (once: a second call sees its own words)."""
    if getattr(arguments, "_roster_applied", False):
        return
    given = [flag for flag, dest, default in ROSTER_OWNS if getattr(arguments, dest, default) not in (default, None)]
    if given:
        raise RosterRefusal(f"{', '.join(given)} with --roster: the roster names the place, the starts, the members "
                            "and their physics; drop the words or edit the roster")
    block = doc["hex"]
    centre = (doc.get("centre") or {}).get("hex") or {}
    arguments.point = f"{float(doc['place']['lat'])},{float(doc['place']['lon'])}"
    arguments.radius_km = float(block["coreRadiusKm"])
    arguments.fine_dx_m = float(block["fineDxM"])
    arguments.background_km = float(block["backgroundKm"])
    suite = str(block["physics"])
    named = [str(item) for item in getattr(arguments, "forecast_arg", None) or ()]
    if getattr(arguments, "physics_suite", None) not in (None, suite) or any(
            item.split("=", 1)[0] == "--physics-suite" and item != f"--physics-suite={suite}" for item in named):
        raise RosterRefusal(f"the roster's hex.physics is {suite}; a different --physics-suite was given")
    arguments.physics_suite = suite
    rows = hex_rows(doc)
    arguments.hours = float(max(float(row.get("hours", doc["hours"])) for row in rows)) if rows else float(doc["hours"])
    if int(getattr(arguments, "history_every_minutes", 180) or 180) == 180:
        arguments.history_every_minutes = int(doc.get("historyEveryMinutes", 60))
    # The door's one-member checks (cycle admission, pricing, physics) read the centre; every row is planned and
    # admitted on its own in ZoomEnsemble.plan.
    arguments.source = str(centre.get("source") or (rows[0].get("start") or {}).get("source") if rows else "")
    arguments.cycle = str(centre.get("cycle") or doc["cycle"])
    boundary = centre.get("boundaryCycle") or centre.get("outsideCycle")
    arguments.boundary_cycle = str(boundary) if boundary else None
    arguments._roster_applied = True


# ---------------------------------------------------------------------------------------------------------------------
# the plan: one member per hex row
# ---------------------------------------------------------------------------------------------------------------------
def stochastic_options(row: Mapping[str, Any], size: int) -> dict[str, Any]:
    """The row's stochastic identity (woof.hex.stochastic.member_options): null turns SPPT and SKEB off."""
    from .stochastic import member_number, member_options

    asked = row.get("stochastic")
    identity = member_number(str(row["id"]))
    if asked is None:
        return member_options(identity, sppt=False, skeb=False, source_members=1, ensemble_size=max(1, size))
    if not isinstance(asked, Mapping):
        raise RosterRefusal(f"row {row['id']}: stochastic is {asked!r}; null or {{sppt, skeb, seed}}")
    unknown = set(asked) - {"sppt", "skeb", "seed"}
    if unknown:
        raise RosterRefusal(f"row {row['id']}: stochastic keys {sorted(unknown)} are not read by this engine")
    seed = asked.get("seed", 53)
    if type(seed) is not int:
        raise RosterRefusal(f"row {row['id']}: stochastic.seed is {seed!r}; an integer")
    return member_options(identity, seed=seed, sppt=bool(asked.get("sppt", False)),
                          skeb=bool(asked.get("skeb", False)), source_members=1, ensemble_size=max(1, size))


def resolve_start(doc: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    """The row's start as concrete words: source, cycle, lead, the outside run, members."""
    start = row.get("start", "centre")
    if start == "centre":
        centre = dict((doc.get("centre") or {}).get("hex") or {})
        words = {"source": centre.get("source"), "cycle": centre.get("cycle", doc["cycle"]),
                 "boundaryCycle": centre.get("boundaryCycle") or centre.get("outsideCycle"),
                 "member": centre.get("member"), "outsideMember": centre.get("outsideMember"),
                 "leadHours": centre.get("leadHours", 0), "from": "centre"}
    elif isinstance(start, Mapping):
        words = {"source": start.get("source"), "cycle": start.get("cycle", doc["cycle"]),
                 "boundaryCycle": start.get("boundaryCycle") or start.get("outsideCycle"),
                 "member": start.get("member"), "outsideMember": start.get("outsideMember"),
                 "leadHours": start.get("leadHours", 0), "from": "row"}
        if start.get("initialSource"):
            raise RosterRefusal(f"row {row['id']}: start.initialSource is a regional (WOOF-ArWen) word; a hex start names "
                                "a source row (hrrr-gfs, hrrr-ifs, rrfs-gfs, refs-gfs ...)")
    else:
        raise RosterRefusal(f"row {row['id']}: start is {start!r}; 'centre' or {{source, cycle, ...}}")
    if not words["source"]:
        raise RosterRefusal(f"row {row['id']}: its start names no source")
    when = _cycle(words["cycle"], f"row {row['id']} start.cycle")
    lag = (row.get("cycleLagHours") if isinstance(row.get("cycleLagHours"), int) else
           (start.get("cycleLagHours") if isinstance(start, Mapping) else None))
    if lag is not None:
        if lag < 0:
            raise RosterRefusal(f"row {row['id']}: cycleLagHours {lag} is negative")
        when -= _dt.timedelta(hours=int(lag))
        if words["boundaryCycle"]:
            words["boundaryCycle"] = _label(_cycle(words["boundaryCycle"], f"row {row['id']} start.boundaryCycle")
                                            - _dt.timedelta(hours=int(lag)))
    words["cycle"] = _label(when)
    if words["boundaryCycle"]:
        words["boundaryCycle"] = _label(_cycle(words["boundaryCycle"], f"row {row['id']} start.boundaryCycle"))
    lead = words["leadHours"]
    if type(lead) is not int or lead < 0:
        raise RosterRefusal(f"row {row['id']}: start.leadHours is {lead!r}; a nonnegative integer")
    return words


def plan_rows(doc: Mapping[str, Any], table: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every hex row as a member: ``{key, row, start words, provenance, perturbation, stochastic, hours}``, or
    ``refused`` with the reason, from the table alone (no byte moves)."""
    from .blend_start import BlendRefusal, blend_members, blend_rows
    from .init_sources import Cycle, InitSourceRefusal, admit_cycle, resolve_source, template_context

    issued = _cycle(doc["cycle"], "cycle")
    rows = hex_rows(doc)
    suite = str((doc.get("hex") or {}).get("physics"))
    planned = []
    for row in rows:
        member: dict[str, Any] = {"key": row["id"], "run_id": row["id"], "roster_row": row, "lag_hours": 0}
        try:
            physics = row.get("physics")
            if physics is not None and str(physics) != suite:
                raise RosterRefusal(
                    f"row {row['id']}: physics {physics} beside the roster's {suite}: one zoom roster run forecasts "
                    f"one suite (the init producer and the forecast command are the suite's); give the row its own "
                    "roster run, or drop its physics word")
            words = resolve_start(doc, row)
            source = resolve_source(dict(table), str(words["source"]))
            when = _cycle(words["cycle"], f"row {row['id']} start.cycle")
            lead = int(words["leadHours"])
            valid = when + _dt.timedelta(hours=lead)
            if valid > issued:
                raise RosterRefusal(f"row {row['id']}: its start is valid at {_label(valid)}, after the roster's "
                                    f"cycle {_label(issued)}")
            spinup = int((issued - valid).total_seconds() // 3600)
            word, number = None, None
            if source.get("blend"):
                outside, inside = blend_rows(table, source)
                admit_cycle(inside, Cycle(when))
                outside_issued = _cycle(words["boundaryCycle"] or words["cycle"],
                                        f"row {row['id']} start.boundaryCycle")
                from .regional_door import admit_boundary_cycle
                admit_boundary_cycle(outside, Cycle(outside_issued))
                outside_lead = int((valid - outside_issued).total_seconds() // 3600)
                if outside_lead < 0:
                    raise RosterRefusal(f"row {row['id']}: {outside['id']} outside run {_label(outside_issued)} is "
                                        f"later than the start {_label(valid)}")
                class _Asked:
                    member = words["member"]
                    outside_member = words["outsideMember"]
                    start_condensate = None
                blend_members(source, inside, outside, _Asked)
                template_context(Cycle(outside_issued), outside, words["outsideMember"], outside_lead)
                if words["member"] is not None:
                    word, number = "--member", int(words["member"])
                elif words["outsideMember"] is not None:
                    word, number = "--outside-member", int(words["outsideMember"])
                member["outside"] = {"row": outside["id"], "cycle": _label(outside_issued), "lead_hours": outside_lead}
            else:
                if words["boundaryCycle"]:
                    raise RosterRefusal(f"row {row['id']}: boundaryCycle names a blend's outside run, and "
                                        f"{source['id']} is not a blend")
                admit_cycle(source, Cycle(when))
                template_context(Cycle(when), source, words["member"], lead)
                if words["member"] is not None:
                    word, number = "--member", int(words["member"])
            hours = float(row.get("hours", doc["hours"]))
            if hours <= spinup:
                raise RosterRefusal(f"row {row['id']}: {hours:g} h from {_label(valid)} ends before the roster's "
                                    f"cycle {_label(issued)}")
            provenance = {"source": source["id"], "source_cycle": Cycle(when).start_time, "source_member": number,
                          "lead_hours": lead, "lag_hours": spinup, "valid_time": Cycle(valid).start_time,
                          "member_tag": row["id"], "roster_row": row["id"]}
            if spinup:
                provenance.update(window_start=Cycle(issued).start_time, spinup_hours=spinup)
            member.update(row=source["id"], member=number, word=word, member_tag=row["id"], lag_hours=spinup,
                          source_cycle=_label(when), lead_hours=lead, valid_time=Cycle(valid).start_time,
                          provenance=provenance, start_words=words,
                          boundary_cycle=words["boundaryCycle"] if source.get("blend") else None,
                          start_time=Cycle(valid).start_time, hours=hours, history_from_minutes=60 * spinup,
                          init_source=(f"{source['id']} {_label(when)}" + (f" f{lead:03d}" if lead else "")
                                       + (f" ({row.get('label')})" if row.get("label") else f" (row {row['id']})")),
                          roster_stochastic=stochastic_options(row, len(rows)), keep_for_lag=bool(row.get("keepForLag")))
            member["perturbation"] = plan_perturbation(doc, row, table, valid)
        except (RosterRefusal, InitSourceRefusal, BlendRefusal, MpasPortError) as error:
            member.update(refused=str(error), row=str((row.get("start") or {}).get("source") if isinstance(
                row.get("start"), Mapping) else "centre"))
        planned.append(member)
    return planned


def plan_perturbation(doc: Mapping[str, Any], row: Mapping[str, Any], table: Mapping[str, Any],
                      valid: _dt.datetime) -> dict[str, Any] | None:
    """The row's perturbation as the door prepares it, or None; refused by name where this engine cannot make it."""
    from .init_sources import Cycle, admit_cycle, resolve_source, template_context

    asked = row.get("perturbation")
    if asked is None:
        return None
    if not isinstance(asked, Mapping):
        raise RosterRefusal(f"row {row['id']}: perturbation is {asked!r}")
    kind = asked.get("kind")
    if kind == "lower-boundary":
        unknown = set(asked) - {"kind", "soilMoistureScale", "sstOffsetK"}
        if unknown:
            raise RosterRefusal(f"row {row['id']}: lower-boundary keys {sorted(unknown)} are not read by this engine")
        scale = float(asked.get("soilMoistureScale", 1.0))
        offset = float(asked.get("sstOffsetK", 0.0))
        if not (0.5 <= scale <= 1.5) or not abs(offset) <= 3.0:
            raise RosterRefusal(f"row {row['id']}: soilMoistureScale {scale:g} (0.5-1.5) or sstOffsetK {offset:g} "
                                "(at most 3 K) is outside what a lower-boundary member is")
        return {"kind": kind, "soil_moisture_scale": scale, "sst_offset_k": offset}
    if kind != "anomaly":
        raise RosterRefusal(f"row {row['id']}: perturbation.kind {kind!r}; this engine makes 'anomaly' and "
                            "'lower-boundary'")
    at = list(asked.get("at") or ["start"])
    if at != ["start"]:
        raise RosterRefusal(f"row {row['id']}: perturbation.at {at}: a zoom globe has no edges, its perturbation is "
                            "at the start only (at: [\"start\"]); edges are a regional row's")
    donor_name = str(asked.get("donor"))
    if donor_name not in DONOR_ROWS:
        raise RosterRefusal(f"row {row['id']}: donor {donor_name!r}; this engine reads {', '.join(DONOR_ROWS)}")
    donor_block = (doc.get("donors") or {}).get(donor_name)
    if not isinstance(donor_block, Mapping):
        raise RosterRefusal(f"row {row['id']}: donors.{donor_name} is missing (its cycle and valid time)")
    donor_row = _donor_row(table, donor_name, row)
    cycle = _cycle(donor_block.get("cycle"), f"donors.{donor_name}.cycle")
    at_valid = _cycle(donor_block.get("validAt", _label(valid)), f"donors.{donor_name}.validAt")
    if at_valid != valid:
        raise RosterRefusal(f"row {row['id']}: donors.{donor_name}.validAt {_label(at_valid)} is not the start's "
                            f"valid time {_label(valid)}; an anomaly is added at the time it is valid")
    lead = int((at_valid - cycle).total_seconds() // 3600)
    if lead < 0:
        raise RosterRefusal(f"donors.{donor_name}: validAt is before its cycle")
    admit_cycle(donor_row, Cycle(cycle))
    members = donor_row.get("members") or {}
    perturbed = members.get("perturbed") or {}
    first, last = int(perturbed.get("first", 1)), int(perturbed.get("last", 0))
    if last < first:
        raise RosterRefusal(f"donor {donor_name} ({donor_row['id']}) declares no perturbed members")
    choice = asked.get("member")
    if isinstance(choice, int) and not isinstance(choice, bool):
        if not first <= choice <= last:
            raise RosterRefusal(f"row {row['id']}: member {choice} is outside {donor_row['id']}'s perturbed "
                                f"members {first}..{last}")
        template_context(Cycle(cycle), donor_row, choice, lead)
        number, pattern = choice, None
    elif isinstance(choice, str) and choice.startswith("eof") and choice[3:].isdigit() and int(choice[3:]) >= 1:
        shared = _shared()
        if shared is None or not hasattr(shared, "select_members"):
            raise RosterRefusal(
                f"row {row['id']}: member {choice} is chosen by woof's shared selector "
                "(woof.ensemble.roster.select_members), which this install does not have; name the member (N) or "
                "install the woof that carries it")
        template_context(Cycle(cycle), donor_row, first, lead)
        number, pattern = None, int(choice[3:])
    else:
        raise RosterRefusal(f"row {row['id']}: perturbation.member is {choice!r}; N or eofK")
    sign = asked.get("sign", 1)
    if sign not in (1, -1):
        raise RosterRefusal(f"row {row['id']}: perturbation.sign is {sign!r}; 1 or -1")
    scale = asked.get("scale", 1.0)
    if not isinstance(scale, (int, float)) or not 0.0 <= float(scale) <= 3.0:
        raise RosterRefusal(f"row {row['id']}: perturbation.scale is {scale!r}; 0 to 3")
    return {"kind": "anomaly", "donor": donor_name, "row": donor_row["id"], "cycle": _label(cycle),
            "lead_hours": lead, "member": number, "pattern": pattern, "members": [first, last],
            "sign": int(sign), "scale": float(scale), "select": dict(donor_block.get("select") or {})}


def _donor_row(table: Mapping[str, Any], donor_name: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """The init-sources row of a donor whose members a zoom globe can start from everywhere: a limited-area ensemble
    (REFS covers CONUS) has no state outside its domain, so its anomaly cannot be formed on the whole sphere."""
    from .init_sources import InitSourceRefusal, resolve_source

    name = DONOR_ROWS[donor_name]
    found = next((r for r in table["sources"] if r["id"] == name), None)
    if found is not None and found.get("coverage", "global") == "limited_area":
        raise RosterRefusal(f"row {row['id']}: donor {donor_name} ({name}) covers a limited area; a zoom globe's "
                            "anomaly is formed on the whole sphere, so its donor is a global ensemble (gefs, "
                            "ecmwf-ens); REFS members enter a zoom roster as starts (refs-gfs with member N)")
    try:
        return resolve_source(dict(table), name)
    except InitSourceRefusal as error:
        raise RosterRefusal(f"row {row['id']}: donor {donor_name}: {error}") from None


def choose_member(doc: Mapping[str, Any], perturbation: Mapping[str, Any], work: Path) -> dict[str, Any]:
    """``eofK`` resolved by woof's shared selector (woof.ensemble.roster): the donor's field store over the roster's
    regional box (``work/<donor>-store``, reused when a store of this roster's donor is already there, as the worker's
    roster door may place it), the selection (``roster_selection``, k = 2 or the pattern asked, so both engines read
    the same patterns and no member twice) and the member on pattern K.  Returns the receipt: member, the pattern's
    variance share and projection, the store's digest."""
    shared = _shared()
    if shared is None or not hasattr(shared, "select_members"):
        raise RosterRefusal("woof.ensemble.roster.select_members is not in this install")
    roster = shared.validate(json.loads(json.dumps(doc)))
    donor = str(perturbation["donor"])
    store = Path(work) / f"{donor}-store"
    document = store / "donor.json"
    if not document.is_file():
        if donor != "gefs" or not hasattr(shared, "prepare_gefs_donor"):
            raise RosterRefusal(f"the shared selector prepares the gefs donor store only; no {donor} store at {store}")
        document = Path(shared.prepare_gefs_donor(roster, store, donor=donor))
    pattern = int(perturbation["pattern"])
    selection = shared.roster_selection(roster, document, donor=donor, k=max(2, pattern))
    chosen = shared.resolve_member(f"eof{pattern}", selection)
    entry = next(p for p in selection["patterns"] if p["pattern"] == pattern)
    number = int(str(chosen).lstrip("pmPM"))
    first, last = perturbation["members"]
    if not first <= number <= last:
        raise RosterRefusal(f"the selector chose {chosen}, outside {perturbation['row']}'s members {first}..{last}")
    return {"member": number, "member_id": str(chosen), "pattern": pattern,
            "variance_share": entry.get("variance_share"), "projection": entry.get("projection"),
            "store": str(document), "store_sha256": selection.get("donor_store_sha256"),
            "leads": selection.get("leads"), "fields": selection.get("fields"),
            "box_south_west_north_east": selection.get("box_south_west_north_east"),
            "patterns": [{k: v for k, v in p.items() if k != "projections"} for p in selection["patterns"]]}


# ---------------------------------------------------------------------------------------------------------------------
# the donor mean: a pseudo-member on the donor's own grid (WPS intermediate, record for record)
# ---------------------------------------------------------------------------------------------------------------------
def _records(path: Path) -> list[tuple[int, int]]:
    """(payload offset, payload length) of every Fortran record of a WPS intermediate file."""
    out = []
    size = path.stat().st_size
    with path.open("rb") as stream:
        head = stream.read(4)
        endian = ">" if struct.unpack(">i", head)[0] == 4 else "<"
        stream.seek(0)
        at = 0
        while at < size:
            stream.seek(at)
            (length,) = struct.unpack(f"{endian}i", stream.read(4))
            stream.seek(at + 4 + length)
            (trailing,) = struct.unpack(f"{endian}i", stream.read(4))
            if trailing != length:
                raise RosterRefusal(f"{path}: record marker mismatch at byte {at}")
            out.append((at + 4, length))
            at += 8 + length
    return out


def mean_intermediate(members: Sequence[Path], out: Path) -> dict[str, Any]:
    """The mean of ``members`` (WPS intermediate files of one source, one valid time, the same records in the same
    order) written to ``out``: every header record is the first file's bytes; every field slab (the fifth record of a
    version-5 field group, the record after the projection otherwise) is the members' float64 mean stored as the
    file's float32.  Files whose record layouts differ are refused (another source, lead or decode)."""
    members = [Path(p) for p in members]
    if len(members) < 2:
        raise RosterRefusal("a donor mean needs two or more members")
    layouts = [_records(path) for path in members]
    first = layouts[0]
    for path, layout in zip(members[1:], layouts[1:]):
        if [length for _, length in layout] != [length for _, length in first]:
            raise RosterRefusal(f"{path} has another record layout than {members[0]}; a mean is of one decode")
    from .wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(members[0]) as reader:
        endian = reader.endian
        slabs = []
        for field in reader.iter_fields(load_values=False):
            slabs.append((field.record_offset, field.nx * field.ny, field.field))
    # Each field's slab is its last record; find it in the layout by the field group's first record offset.
    starts = {offset - 4: index for index, (offset, _) in enumerate(first)}
    groups = [starts[offset] for offset, _, _ in slabs] + [len(first)]
    slab_records = {groups[i + 1] - 1: slabs[i] for i in range(len(slabs))}
    dtype = np.dtype(f"{endian}f4")
    handles = [path.open("rb") for path in members]
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_name(out.name + ".part")
    fields = 0
    try:
        with pending.open("wb") as target:
            for index, (offset, length) in enumerate(first):
                marker = struct.pack(f"{endian}i", length)
                handles[0].seek(offset)
                payload = handles[0].read(length)
                if index in slab_records and length == 4 * slab_records[index][1]:
                    total = np.zeros(slab_records[index][1], dtype=np.float64)
                    for handle, layout in zip(handles, layouts):
                        handle.seek(layout[index][0])
                        total += np.frombuffer(handle.read(length), dtype=dtype).astype(np.float64)
                    payload = (total / len(members)).astype(dtype).tobytes()
                    fields += 1
                else:
                    for handle, layout, path in zip(handles[1:], layouts[1:], members[1:]):
                        handle.seek(layout[index][0])
                        if handle.read(length) != payload and index not in slab_records:
                            # Header words differ only in what the decode stamps per member (none today): refuse.
                            raise RosterRefusal(f"{path}: header record {index} differs from {members[0]}'s")
                target.write(marker + payload + marker)
    finally:
        for handle in handles:
            handle.close()
    pending.replace(out)
    return {"members": [str(p) for p in members], "fields": fields, "met": str(out), "met_sha256": _sha256(out)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# the column balance: the init's own discrete hydrostatic relation (woof.hex.init_balance's stencil)
# ---------------------------------------------------------------------------------------------------------------------
def _eos_density(pressure, theta, qv):
    """Dry density from the cold reader's equation of state (inverse of init_balance.cold_pressure)."""
    from .init_balance import CP, P0, RD, RV
    return (pressure / P0) ** ((CP - RD) / CP) * P0 / (RD * theta * (1.0 + RV / RD * qv))


def balanced_columns(*, theta, qv, condensate, zz, rho_base, theta_base, fzm, fzp, rdzu, rdzw0, p_top,
                     iterations: int = 12):
    """(dry density, pressure, surface pressure) of columns in the init's discrete hydrostatic balance with the given
    potential temperature and water, anchored at ``p_top`` on the top mass level (as init_balance anchors it), marched
    down level by level; each level's density solved by fixed-point iteration on its equation of state."""
    from .init_balance import G, cold_pressure

    theta, qv, condensate, zz, rho_base, theta_base = (np.asarray(a, dtype=np.float64) for a in
                                                       (theta, qv, condensate, zz, rho_base, theta_base))
    fzm, fzp, rdzu = (np.asarray(a, dtype=np.float64) for a in (fzm, fzp, rdzu))
    qt = qv + condensate
    pb = cold_pressure(rho_base * zz, theta_base, 0.0)
    levels = theta.shape[1]
    p = np.empty_like(theta)
    rho = np.empty_like(theta)
    p[:, -1] = np.asarray(p_top, dtype=np.float64)
    rho[:, -1] = _eos_density(p[:, -1], theta[:, -1], qv[:, -1])

    def buoyancy(k, density):
        r = density / zz[:, k]
        return -G * (r - rho_base[:, k] + r * qt[:, k])

    for k in range(levels - 1, 0, -1):
        upper = buoyancy(k, rho[:, k])
        guess = rho[:, k]
        for _ in range(iterations):
            pp = (p[:, k] - pb[:, k]) - (fzm[k] * upper + fzp[k] * buoyancy(k - 1, guess)) / rdzu[k]
            pressure = pp + pb[:, k - 1]
            new = _eos_density(pressure, theta[:, k - 1], qv[:, k - 1])
            if np.array_equal(new, guess):
                break
            guess = new
        p[:, k - 1] = pressure
        rho[:, k - 1] = guess
    r = rho / zz
    surface = p[:, 0] + 0.5 * G / rdzw0 * (1.25 * r[:, 0] * (1 + qt[:, 0]) - 0.25 * r[:, 1] * (1 + qt[:, 1]))
    return rho, p, surface


def hydrostatic_residual(*, rho, theta, qv, condensate, zz, rho_base, theta_base, fzm, fzp, rdzu) -> np.ndarray:
    """Each column's largest residual (Pa per metre) of the init's discrete hydrostatic relation, the pressure taken
    from the state's equation of state."""
    from .init_balance import G, cold_pressure

    rho, theta, qv, condensate, zz, rho_base, theta_base = (np.asarray(a, dtype=np.float64) for a in
                                                            (rho, theta, qv, condensate, zz, rho_base, theta_base))
    fzm, fzp, rdzu = (np.asarray(a, dtype=np.float64) for a in (fzm, fzp, rdzu))
    p = cold_pressure(rho, theta, qv)
    pp = p - cold_pressure(rho_base * zz, theta_base, 0.0)
    r = rho / zz
    b = -G * (r - rho_base + r * (qv + condensate))
    residual = (pp[:, :-1] - pp[:, 1:]) * rdzu[1:] + (fzm[1:] * b[:, 1:] + fzp[1:] * b[:, :-1])
    return np.max(np.abs(residual), axis=1)


def saturation_qv(pressure, temperature):
    """Saturation mixing ratio (kg/kg) over liquid above 0 C and over ice below (Bolton / Murphy-Koop forms)."""
    t = np.asarray(temperature, dtype=np.float64)
    tc = t - 273.15
    liquid = 611.2 * np.exp(17.67 * tc / (t - 29.65))
    ice = np.exp(9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t)
    es = np.where(tc >= 0.0, liquid, ice)
    es = np.minimum(es, 0.5 * np.asarray(pressure, dtype=np.float64))
    return 0.622 * es / (np.asarray(pressure, dtype=np.float64) - es)


# ---------------------------------------------------------------------------------------------------------------------
# the derived starts
# ---------------------------------------------------------------------------------------------------------------------
def _read(dataset, name):
    variable = dataset[name]
    variable.set_auto_maskandscale(False)
    values = np.asarray(variable[...])
    return values[0] if variable.dimensions and variable.dimensions[0] == "Time" else values


def _write(dataset, name, values):
    variable = dataset[name]
    variable.set_auto_maskandscale(False)
    values = np.asarray(values).astype(variable.dtype)
    if variable.dimensions and variable.dimensions[0] == "Time":
        variable[0, ...] = values
    else:
        variable[...] = values


def _identity(dataset) -> dict[str, str]:
    out = {}
    for name in ("indexToCellID", "indexToEdgeID", "zgrid", "xtime"):
        if name in dataset.variables:
            out[name] = hashlib.sha256(np.ascontiguousarray(_read(dataset, name)).tobytes()).hexdigest()
    return out


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + ".part")
    shutil.copyfile(source, pending)
    pending.replace(target)


def _cap(values: np.ndarray, bound: float) -> tuple[np.ndarray, int]:
    capped = np.clip(values, -bound, bound)
    return capped, int(np.count_nonzero(capped != values))


def _netcdf_serial(function):
    """Run a derived-start builder under the process-wide netCDF lock (woof.hex.netcdf_lock).

    THE BREAKAGE THIS PREVENTS (hex 0.7.7 fold, G0 on the installed pair, about one run in eight): a zoom ensemble
    derives each member's start in the preparation thread that finished its last input, so two members' anomaly
    starts opened their inits with netCDF4 at once, and the netCDF-C and HDF5 libraries, which are not thread-safe,
    ended the process with a segmentation fault in anomaly_start."""

    @functools.wraps(function)
    def serial(*args, **kwargs):
        from .netcdf_lock import NETCDF
        with NETCDF:
            return function(*args, **kwargs)
    return serial


@_netcdf_serial
def anomaly_start(centre: Path, member: Path, mean: Path, out: Path, *, sign: int, scale: float,
                  bounds: Mapping[str, float] = BOUNDS) -> dict[str, Any]:
    """``out`` = ``centre`` + sign x scale x (``member`` - ``mean``), the three inits on one mesh and vertical grid
    (refused otherwise).  Returns the receipt (anomaly sizes, capped and clipped counts, the balance and the checks).
    Refuses (removing ``out``) a member whose capped share passes REFUSE_SHARE, whose hydrostatic residual
    passes HYDROSTATIC_RATIO x the centre's, or whose untouched fields differ from the centre's."""
    from netCDF4 import Dataset
    from .init_balance import cold_pressure

    began = _dt.datetime.now(_dt.timezone.utc)
    factor = float(sign) * float(scale)
    with NETCDF, Dataset(centre) as c, Dataset(member) as m, Dataset(mean) as a:
        ids = [_identity(item) for item in (c, m, a)]
        for name in ids[0]:
            if name == "xtime":
                continue
            if not (ids[0][name] == ids[1].get(name) == ids[2].get(name)):
                raise RosterRefusal(f"{name} differs between the centre, the donor member and the donor mean: the "
                                    "three inits are not on one mesh and vertical grid")
        valid = [bytes(np.asarray(_read(item, "xtime")).reshape(-1)).decode(errors="replace").strip()
                 for item in (c, m, a)]
        if len(set(valid)) != 1:
            raise RosterRefusal(f"the centre, member and mean are valid at {valid}; an anomaly is added at one time")
        stencil = {name: np.asarray(c[name][:], dtype=np.float64) for name in ("fzm", "fzp", "rdzu")}
        rdzw0 = float(np.asarray(c["rdzw"][:], dtype=np.float64)[0])
        base = {name: _read(c, name).astype(np.float64) for name in ("zz", "rho_base", "theta_base")}
        cond = sum((_read(c, name).astype(np.float64) for name in CONDENSATE if name in c.variables),
                   np.zeros_like(base["zz"]))
        centre_state = {name: _read(c, name).astype(np.float64) for name in ("theta", "qv", "rho", "pressure")}
        anomalies = {}
        formed_digests = {}
        caps = {}
        for name, kind in ANOMALY_FIELDS.items():
            if name not in c.variables or name not in m.variables or name not in a.variables:
                continue
            delta = (_read(m, name).astype(np.float64) - _read(a, name).astype(np.float64)) * factor
            if kind != "qv":
                # The anomaly as formed, before its bound (a pair forms the same one with opposite signs).
                formed_digests[name] = hashlib.sha256(np.ascontiguousarray(delta * float(sign)).tobytes()).hexdigest()
            if kind == "temperature":
                # theta's anomaly bound is the temperature's: dT = dtheta x Exner of the centre.
                exner = (centre_state["pressure"] / 1.0e5) ** (287.0 / 1004.5) if name == "theta" else 1.0
                capped, count = _cap(delta * exner, bounds["temperature"])
                delta = capped / exner
            elif kind == "wind":
                delta, count = _cap(delta, bounds["wind"])
            else:
                # Vapour moves as a ratio (its logarithm takes sign x scale x the log of (member + Q0) / (mean + Q0),
                # VAPOUR_OFFSET), so it never goes below zero and a pair is exact in ln q; the change of the centre's
                # vapour is capped at the bound.
                # THE BREAKAGE THE RATIO PREVENTS (r600 zoom, 2026-12-10T18, GEFS p07 about the GEFS mean on the
                # hrrr-gfs centre): added as a difference, the anomaly drove vapour below zero in up to 4.98 % of a
                # level's cells (dry air aloft, where the anomaly exceeds the vapour there) and the member was refused.
                # recentre.py moves vapour by ratio for the same reason.
                member_q = _read(m, name).astype(np.float64)
                mean_q = _read(a, name).astype(np.float64)
                centre_q = (centre_state["qv"] if name == "qv" else _read(c, name).astype(np.float64))
                formed = centre_q > 0.0
                ln_ratio = np.where(formed, np.log(np.maximum(member_q, 0.0) + VAPOUR_OFFSET)
                                    - np.log(np.maximum(mean_q, 0.0) + VAPOUR_OFFSET), 0.0) * factor
                formed_digests[name] = hashlib.sha256(np.ascontiguousarray(ln_ratio * float(sign)).tobytes()
                                                      ).hexdigest()
                bound = math.log(VAPOUR_RATIO_BOUND)
                bounded = np.abs(ln_ratio) > bound
                largest = float(np.exp(np.max(np.abs(ln_ratio)))) if ln_ratio.size else 1.0
                ln_ratio = np.clip(ln_ratio, -bound, bound)
                change = np.where(formed, centre_q * np.expm1(ln_ratio), 0.0)
                capped, count = _cap(change, bounds["qv"])
                delta = np.where(formed, np.log1p(np.divide(capped, centre_q, out=np.zeros_like(capped),
                                                            where=formed)), 0.0)
                caps[name + "_ratio"] = {"centre_dry_points": int(np.count_nonzero(~formed)),
                                         "points": int(formed.size), "offset_kg_per_kg": VAPOUR_OFFSET,
                                         "largest_ratio_formed": largest, "bound": VAPOUR_RATIO_BOUND,
                                         "bounded_points": int(np.count_nonzero(bounded)),
                                         "bounded_share_worst_level": float(bounded.mean(axis=0).max())
                                         if bounded.ndim == 2 else float(bounded.mean())}
            anomalies[name] = delta
            caps[name] = {"capped": count, "points": int(delta.size), "share": count / max(1, delta.size),
                          "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0}
        top_c = _read(c, "pressure").astype(np.float64)[:, -1]
        top_delta = (_read(m, "pressure").astype(np.float64)[:, -1]
                     - _read(a, "pressure").astype(np.float64)[:, -1]) * factor
        top_delta, top_count = _cap(top_delta, bounds["surface_pressure"])
        caps["pressure_top"] = {"capped": top_count, "points": int(top_delta.size),
                                "share": top_count / max(1, top_delta.size),
                                "max_abs": float(np.max(np.abs(top_delta)))}
        sfc_delta = (_read(m, "surface_pressure").astype(np.float64)
                     - _read(a, "surface_pressure").astype(np.float64)) * factor
        donor_sfc_capped, sfc_count = _cap(sfc_delta, bounds["surface_pressure"])
        caps["surface_pressure"] = {"capped": sfc_count, "points": int(sfc_delta.size),
                                    "share": sfc_count / max(1, sfc_delta.size),
                                    "max_abs": float(np.max(np.abs(donor_sfc_capped)))}
    theta = centre_state["theta"] + anomalies.get("theta", 0.0)
    qv_raw = centre_state["qv"] * np.exp(anomalies.get("qv", 0.0))
    # Vapour: never below zero, never past saturation where the centre was not already past it.
    temperature = theta * (centre_state["pressure"] / 1.0e5) ** (287.0 / 1004.5)
    ceiling = np.maximum(saturation_qv(centre_state["pressure"], temperature), centre_state["qv"])
    # The ratio keeps vapour's sign (a centre's vapour at or below zero, which the producer may leave, is not moved).
    # Saturation is the ceiling: a cloud's air is at it, so a moistening anomaly there is clipped; the cells and the
    # vapour removed are reported per level, not refused (the microphysics holds the same air at saturation in its
    # first step; on the r600 case a level had up to 7.1 % of its cells clipped so, 9.7 % holding condensate).
    qv = np.minimum(qv_raw, ceiling)
    saturated = qv != qv_raw
    clipped_levels = np.count_nonzero(saturated, axis=0)
    cells = qv.shape[0]
    removed = np.where(saturated, qv_raw - qv, 0.0)
    level_vapour = np.maximum(np.abs(centre_state["qv"]).sum(axis=0), 1e-30)
    clip = {"per_level": [int(n) for n in clipped_levels], "worst_share": float(np.max(clipped_levels) / cells),
            "vapour_removed_share_per_level": [round(float(x), 6) for x in removed.sum(axis=0) / level_vapour],
            "rule": "saturation ceiling (liquid above 0 C, ice below), reported; vapour moves by ratio, never below "
                    "zero"}
    # Mass and pressure: every column the anomaly moves is rebuilt whole by the init's own discrete hydrostatic
    # relation from its new potential temperature and water, anchored at the centre's top pressure plus the donors'
    # top-pressure anomaly; a column the anomaly leaves alone keeps the centre's bytes (so scale 0 is the centre).
    moved = np.any(anomalies.get("theta", 0.0) != 0.0, axis=-1) | np.any(qv != centre_state["qv"], axis=-1)         | (top_delta != 0.0)
    moved = np.broadcast_to(moved, (centre_state["theta"].shape[0],)).copy()
    common = dict(condensate=cond, zz=base["zz"], rho_base=base["rho_base"], theta_base=base["theta_base"],
                  rdzw0=rdzw0, **stencil)
    rho = centre_state["rho"].copy()
    pressure = centre_state["pressure"].copy()
    surface = None
    rebuild_check = None
    if np.any(moved):
        index = np.flatnonzero(moved)
        sub = {k: (v[index] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in common.items()}
        rho_m, p_m, ps_m = balanced_columns(theta=theta[index], qv=qv[index], p_top=(top_c + top_delta)[index], **sub)
        rho[index], pressure[index] = rho_m, p_m
        surface = (index, ps_m)
        # How closely the rebuild reproduces the centre itself (its balanced columns: the producer's own relation).
        rho_c, _, _ = balanced_columns(theta=centre_state["theta"][index], qv=centre_state["qv"][index],
                                       p_top=top_c[index], **sub)
        relative = np.max(np.abs(rho_c - centre_state["rho"][index]) / centre_state["rho"][index], axis=1)
        rebuild_check = {"centre_columns_rebuilt_within_1e-5": float(np.mean(relative <= 1e-5)),
                         "centre_rebuild_median_relative": float(np.median(relative)),
                         "centre_rebuild_max_relative": float(np.max(relative))}
    _copy(centre, out)
    receipt: dict[str, Any] = {
        "kind": "anomaly", "centre": str(centre), "member": str(member), "mean": str(mean), "sign": int(sign),
        "scale": float(scale), "bounds": dict(bounds), "capped": caps, "vapour_clipped": clip,
        "columns_rebuilt": int(np.count_nonzero(moved)), "columns": int(moved.size),
        "rebuild_against_centre": rebuild_check,
        # The pair's check (the design: the pair's mean equals the centre before clipping): the float64 anomaly this
        # member added, unsigned, as a digest per field; a pair is the same digest with opposite signs on one centre.
        "anomaly_sha256": dict(sorted(formed_digests.items())),
        "pressure_top_anomaly_sha256": hashlib.sha256(np.ascontiguousarray(top_delta * float(sign)).tobytes()
                                                      ).hexdigest(),
        "centre_sha256_identity": ids[0],
        "started_utc": began.isoformat()}
    try:
        from netCDF4 import Dataset as _D
        with NETCDF, _D(out, "r+") as target:
            for name, delta in anomalies.items():
                if name in ("theta", "qv"):
                    continue
                values = _read(target, name).astype(np.float64)
                values = values * np.exp(delta) if ANOMALY_FIELDS[name] == "qv" else values + delta
                _write(target, name, values)
            _write(target, "theta", theta)
            _write(target, "qv", qv)
            if surface is not None:
                index, ps_m = surface
                _write(target, "rho", rho)
                _write(target, "pressure", pressure)
                if "pressure_p" in target.variables:
                    values = _read(target, "pressure_p").astype(np.float64)
                    values[index] = pressure[index] - _read(target, "pressure_base").astype(np.float64)[index]
                    _write(target, "pressure_p", values)
                if "surface_pressure" in target.variables:
                    values = _read(target, "surface_pressure").astype(np.float64)
                    receipt["surface_pressure_rebuilt_vs_donor"] = {
                        "rebuilt_minus_centre_max_abs_pa": float(np.max(np.abs(ps_m - values[index]))),
                        "donor_anomaly_max_abs_pa": float(np.max(np.abs(donor_sfc_capped))),
                        "rms_difference_pa": float(np.sqrt(np.mean((ps_m - values[index]
                                                                     - donor_sfc_capped[index]) ** 2)))}
                    values[index] = ps_m
                    _write(target, "surface_pressure", values)
            target.setncattr("roster_perturbation", json.dumps(
                {"kind": "anomaly", "sign": int(sign), "scale": float(scale), "member": str(member),
                 "mean": str(mean)}, sort_keys=True))
        receipt["checks"] = start_checks(centre, out)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    refusals = []
    for name, row in caps.items():
        if "share" in row and row["share"] > REFUSE_SHARE:
            refusals.append(f"{name}: {row['capped']} of {row['points']} points capped ({row['share']:.4%})")
    refusals += receipt["checks"]["refusals"]
    receipt["refusals"] = refusals
    receipt["outcome"] = "refused" if refusals else "made"
    if refusals:
        out.unlink(missing_ok=True)
    return receipt


def start_checks(centre: Path, start: Path, *, touched: Iterable[str] = ()) -> dict[str, Any]:
    """The written start against the centre: hydrostatic residual ratio, untouched fields byte-equal."""
    from netCDF4 import Dataset

    touched = set(touched)
    out: dict[str, Any] = {"refusals": []}
    with NETCDF, Dataset(centre) as c, Dataset(start) as s:
        def state(d):
            cond = sum((_read(d, n).astype(np.float64) for n in CONDENSATE if n in d.variables), 0.0)
            return dict(rho=_read(d, "rho"), theta=_read(d, "theta"), qv=_read(d, "qv"), condensate=cond,
                        zz=_read(d, "zz"), rho_base=_read(d, "rho_base"), theta_base=_read(d, "theta_base"),
                        fzm=d["fzm"][:], fzp=d["fzp"][:], rdzu=d["rdzu"][:])
        centre_residual = float(np.max(hydrostatic_residual(**state(c))))
        start_residual = float(np.max(hydrostatic_residual(**state(s))))
        out["hydrostatic"] = {"centre_max_residual": centre_residual, "start_max_residual": start_residual,
                              "ratio": start_residual / centre_residual if centre_residual > 0 else None,
                              "limit": HYDROSTATIC_RATIO}
        if start_residual > HYDROSTATIC_RATIO * centre_residual:
            out["refusals"].append(f"hydrostatic residual {start_residual:.4g} is past {HYDROSTATIC_RATIO} x the "
                                   f"centre's {centre_residual:.4g}")
        differ = []
        for name in UNTOUCHED:
            if name in touched or name not in c.variables:
                continue
            if name not in s.variables or not np.array_equal(_read(c, name), _read(s, name)):
                differ.append(name)
        out["untouched"] = {"checked": [n for n in UNTOUCHED if n in c.variables and n not in touched],
                            "differ": differ}
        if differ:
            out["refusals"].append(f"fields the row leaves alone differ from the centre: {', '.join(differ)}")
    return out


@_netcdf_serial
def lower_boundary_start(centre: Path, out: Path, *, soil_moisture_scale: float, sst_offset_k: float) -> dict[str, Any]:
    """``out`` = ``centre`` with land soil moisture x ``soil_moisture_scale`` (bounded by the soil class's porosity;
    liquid soil moisture moved by the same factor and never above the total) and ``sst_offset_k`` added to open-water
    surface temperatures (sst, skintemp, tmn, and the soil temperature a water cell carries)."""
    from netCDF4 import Dataset

    _copy(centre, out)
    receipt: dict[str, Any] = {"kind": "lower-boundary", "centre": str(centre),
                               "soil_moisture_scale": float(soil_moisture_scale), "sst_offset_k": float(sst_offset_k)}
    touched = []
    try:
        with NETCDF, Dataset(out, "r+") as target:
            land = _read(target, "landmask") == 1
            ice = np.zeros_like(land)
            for name in ("xice", "seaice"):
                if name in target.variables:
                    ice |= _read(target, name) > 0
            if soil_moisture_scale != 1.0:
                soil = _read(target, "isltyp").astype(np.int64)
                porosity = np.asarray(POROSITY_STAS, dtype=np.float64)[np.clip(soil, 1, len(POROSITY_STAS)) - 1]
                moving = land & ~ice & (soil != 14)
                total = _read(target, "smois").astype(np.float64)
                scaled = np.where(moving[:, None], np.minimum(total * soil_moisture_scale,
                                                               np.maximum(porosity[:, None], total)), total)
                held = int(np.count_nonzero(moving[:, None] & (scaled < total * soil_moisture_scale - 1e-12)))
                _write(target, "smois", scaled)
                touched.append("smois")
                if "sh2o" in target.variables:
                    liquid = _read(target, "sh2o").astype(np.float64)
                    ratio = np.divide(scaled, total, out=np.ones_like(total), where=total > 0)
                    _write(target, "sh2o", np.minimum(liquid * ratio, scaled))
                    touched.append("sh2o")
                receipt["soil"] = {"cells": int(np.count_nonzero(moving)), "held_at_porosity": held}
            if sst_offset_k != 0.0:
                water = ~land & ~ice
                for name in WATER_FIELDS:
                    if name in target.variables:
                        values = _read(target, name).astype(np.float64)
                        _write(target, name, np.where(water, values + sst_offset_k, values))
                        touched.append(name)
                if "tslb" in target.variables:
                    values = _read(target, "tslb").astype(np.float64)
                    _write(target, "tslb", np.where(water[:, None], values + sst_offset_k, values))
                    touched.append("tslb")
                receipt["water_cells"] = int(np.count_nonzero(water))
            target.setncattr("roster_perturbation", json.dumps(
                {"kind": "lower-boundary", "soil_moisture_scale": soil_moisture_scale,
                 "sst_offset_k": sst_offset_k}, sort_keys=True))
        receipt["touched"] = touched
        receipt["checks"] = start_checks(centre, out, touched=touched)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    receipt["refusals"] = list(receipt["checks"]["refusals"])
    receipt["outcome"] = "refused" if receipt["refusals"] else "made"
    if receipt["refusals"]:
        out.unlink(missing_ok=True)
    return receipt


def pair_check(centre: Path, plus: Path, minus: Path, receipt_plus: Mapping[str, Any],
               receipt_minus: Mapping[str, Any]) -> dict[str, Any]:
    """A pair (the same anomaly added with opposite signs on one centre): before clipping its mean IS the centre when
    the two members added the same float64 anomaly with opposite signs (the receipts' digests); refused otherwise.
    After clipping and the file's float32 rounding, (plus + minus) / 2 against the centre is reported per field
    (largest relative difference against each field's floor, and the points past PAIR_RELATIVE)."""
    from netCDF4 import Dataset

    out: dict[str, Any] = {"fields": {}, "refusals": []}
    if {int(receipt_plus.get("sign", 0)), int(receipt_minus.get("sign", 0))} != {1, -1}:
        out["refusals"].append("the pair's signs are not + and -")
    if receipt_plus.get("centre_sha256_identity") != receipt_minus.get("centre_sha256_identity"):
        out["refusals"].append("the pair's members stand on different centres")
    for key in ("anomaly_sha256", "pressure_top_anomaly_sha256"):
        if receipt_plus.get(key) != receipt_minus.get(key):
            out["refusals"].append(f"the pair's anomalies differ ({key}): its mean is not the centre")
    out["before_clipping"] = "equal" if not out["refusals"] else "differs"
    with NETCDF, Dataset(centre) as c, Dataset(plus) as p, Dataset(minus) as m:
        for name, floor in PAIR_FLOOR.items():
            a = _read(c, name).astype(np.float64)
            mean = (_read(p, name).astype(np.float64) + _read(m, name).astype(np.float64)) / 2.0
            error = np.abs(mean - a) / np.maximum(np.abs(a), floor)
            out["fields"][name] = {"after_clipping_max_relative": float(np.max(error)),
                                   "after_clipping_past_limit": int(np.count_nonzero(error > PAIR_RELATIVE))}
    return out


def same_start(centre: Path, start: Path) -> dict[str, Any]:
    """Every variable of ``start`` against ``centre``: the names that differ (zero in, zero out)."""
    from netCDF4 import Dataset

    differ = []
    with NETCDF, Dataset(centre) as c, Dataset(start) as s:
        for name in c.variables:
            if name not in s.variables or not np.array_equal(_read(c, name), _read(s, name)):
                differ.append(name)
    return {"variables": None, "differ": differ}


# ---------------------------------------------------------------------------------------------------------------------
# the pool: a member's fields on the roster lattice, masked outside the 3 km core
# ---------------------------------------------------------------------------------------------------------------------
#: The planes the pool keeps per hour (the headline collector's 2-D inputs, ensemble_products.MEMBER_FRAME_FIELDS
#: and gusts).  A new pooled field is a name here.
POOL_FIELDS = ("REFD_MAX", "REFC", "RAINNC", "RAINC", "RAINSH", "UP_HELI_MAX", "UP_HELI_MAX01", "UP_HELI_MAX02",
               "UP_HELI_MAX03", "T2", "Q2", "PSFC", "U10", "V10", "GUST", "WIND_GUST")


def core_mask(latitude, longitude, centre: Sequence[float], radius_km: float) -> np.ndarray:
    """True where a lattice point lies inside the zoom core (great-circle distance from its centre)."""
    lat0, lon0 = (math.radians(float(v)) for v in centre)
    lat = np.radians(np.asarray(latitude, dtype=np.float64))
    lon = np.radians(np.asarray(longitude, dtype=np.float64))
    cosine = np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(lon - lon0)
    distance = 6371.229 * np.arccos(np.clip(cosine, -1.0, 1.0))
    return distance <= float(radius_km)


def write_pool_frame(path: Path, fields: Mapping[str, Any], latitude, longitude, valid: str, inside) -> Path:
    """One hour of a member on the lattice: the POOL_FIELDS planes, NaN outside the core, with XLAT/XLONG and the
    core mask (``HEX_CORE``, 1 inside), on (Time, south_north, west_east) as a WRF history names them."""
    from woof.io.classic_product import ClassicProduct

    pending = path.with_name(path.name + ".pending")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ClassicProduct(pending) as writer:
        writer.createDimension("Time", 1)
        writer.createDimension("south_north", latitude.shape[0])
        writer.createDimension("west_east", latitude.shape[1])
        writer.setncattr("valid_time", valid)
        writer.setncattr("pool", POOL_SCHEMA)
        dims = ("Time", "south_north", "west_east")
        writer.createVariable("XLAT", "float32", dims)[:] = np.asarray(latitude, np.float32)[None]
        writer.createVariable("XLONG", "float32", dims)[:] = np.asarray(longitude, np.float32)[None]
        writer.createVariable("HEX_CORE", "float32", dims)[:] = np.asarray(inside, np.float32)[None]
        for name in POOL_FIELDS:
            values = fields.get(name)
            if values is not None and np.shape(values) == np.shape(latitude):
                plane = np.where(inside, np.asarray(values, np.float32), np.float32(np.nan))
                writer.createVariable(name, "float32", dims)[:] = plane[None]
    pending.replace(path)
    return path


def export_pool(doc: Mapping[str, Any], member: Mapping[str, Any], grid: Path, out: Path, *,
                convert_exe: str | None = None, jobs: int = 4) -> dict[str, Any]:
    """Each hour of ``member`` from the roster's cycle on: converted by the products door's own remap onto the roster
    lattice (:func:`window`), masked outside the core, kept as ``out/frame_d01_<valid>.nc``; returns the pool record."""
    from . import products_door as door
    from . import render_door
    from .ensemble_products import FIELD_SET, frame_time, read_frame

    lattice = window(doc)
    if lattice is None:
        raise RosterRefusal("the roster names no regional.domain; the pool's lattice is its box")
    forecast = Path(member["forecast"])
    histories = door.discover_histories(forecast)
    issued = _dt.datetime.strptime(str(doc["cycle"]), "%Y-%m-%dT%H")
    wanted = []
    for path in histories:
        stamp = door.frame_stamp(path)
        if stamp and _dt.datetime.strptime(stamp[:19].replace("T", "_"), "%Y-%m-%d_%H:%M:%S") >= issued:
            wanted.append(Path(path))
    if not wanted:
        raise RosterRefusal(f"member {member['key']}: no frame at or after the roster's cycle in {forecast}")
    scratch = out.with_name(out.name + ".convert-scratch")
    shutil.rmtree(scratch, ignore_errors=True)
    convert = render_door.resolve_convert_exe(convert_exe)
    render_door.convert_frames(convert, histories=wanted, mesh=Path(grid), scratch=scratch, window=lattice,
                               field_set=FIELD_SET, simulation_start=str(member["start_time"]), nc_format="cdf5",
                               init=Path(member["init"]) if member.get("init") else None, remap="product",
                               jobs=jobs, explicit_jobs=True)
    frames = []
    centre = (float(doc["place"]["lat"]), float(doc["place"]["lon"]))
    radius = float(doc["hex"]["coreRadiusKm"])
    mask = None
    for path in sorted((scratch / "frames").glob("wrfout*")):
        stamp = frame_time(path)
        fields, latitude, longitude = read_frame(path)
        if mask is None:
            mask = core_mask(latitude, longitude, centre, radius)
        frames.append(str(write_pool_frame(out / f"frame_d01_{stamp.replace(':', '_')}.nc", fields, latitude,
                                           longitude, stamp, mask)))
        path.unlink()
    shutil.rmtree(scratch, ignore_errors=True)
    record = {"schema": POOL_SCHEMA, "member": member["key"], "engine": ENGINE, "lattice": lattice,
              "core": {"lat": centre[0], "lon": centre[1], "radius_km": radius,
                       "points_inside": int(np.count_nonzero(mask)) if mask is not None else 0,
                       "points": int(mask.size) if mask is not None else 0},
              "fields": list(POOL_FIELDS), "frames": [Path(f).name for f in frames],
              "start_time": member["start_time"], "roster_cycle": doc["cycle"],
              "hours_from_roster_cycle": len(frames) - 1}
    (out / "pool.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def member_record(doc: Mapping[str, Any], member: Mapping[str, Any]) -> dict[str, Any]:
    """``members/<id>/roster-member.json``: the row, its resolved start words, its perturbation receipt, its
    stochastic identity, its hours and its outcome."""
    return {"schema": MEMBER_SCHEMA, "roster": doc.get("roster"), "cycle": doc.get("cycle"), "engine": ENGINE,
            "row": member.get("roster_row"), "key": member.get("key"),
            "start": {"words": member.get("start_words"), "source": member.get("row"),
                      "source_cycle": member.get("source_cycle"), "lead_hours": member.get("lead_hours"),
                      "valid_time": member.get("valid_time"), "outside": member.get("outside"),
                      "init": member.get("init"), "input": member.get("input")},
            "perturbation": member.get("perturbation"), "perturbation_receipt": member.get("perturbation_receipt"),
            "stochastic": member.get("roster_stochastic"), "hours": member.get("hours"),
            "history_from_minutes": member.get("history_from_minutes"), "keep_for_lag": member.get("keep_for_lag"),
            "forecast": member.get("forecast"), "pool": member.get("pool"),
            "outcome": member.get("outcome") or ("refused" if member.get("refused") else None),
            "refused": member.get("refused"), "hour_48_written": member.get("hour_48_written")}


__all__ = ["ROSTER_SCHEMA", "FEATURE", "RosterRefusal", "load", "check", "hex_rows", "apply_to_arguments", "plan_rows",
           "anomaly_start", "lower_boundary_start", "pair_check", "mean_intermediate", "export_pool", "window",
           "member_record", "balanced_columns", "hydrostatic_residual"]
