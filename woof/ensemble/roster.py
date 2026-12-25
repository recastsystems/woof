"""The member roster of a pooled storm-scale ensemble (``gpuwm.roster.v1``), EXPERIMENTAL.

One JSON document per run names every member of an ensemble that may span
both engines (woof's regional core and woof hex's zoom globe): its start,
its outside or edge state, its perturbation, its stochastic identity, its
physics and its length.  Each engine runs its own rows and ignores the
others; the pooled collector (:mod:`woof.ensemble.pool`) draws one set of
ensemble maps from every member's pool folder.  A new member type is a new
row over this one path, never a new code path.

This module is the shared half both engines import:

* :func:`load` / :func:`validate`: the schema, with a refusal that names the
  bad field (``rows[4].perturbation.sign``);
* the GEFS donor: :func:`prepare_gefs_donor` fetches the 30 perturbed members
  at the knots the roster needs (index byte ranges, no whole-file pulls of
  the large b-file), decodes them with woof's Rust GRIB2 stack, crops them to
  the roster's box and writes them, and their mean (the ``mean`` pseudo-member),
  as a donor field store (``gpuwm.donor-fields.v1``) that any init path reads
  like a member;
* :func:`select_members`: the leading patterns of the donor's spread over the
  regional box at the roster's leads (standardised z500, u850, v850, mslp;
  singular value decomposition on all cores) and the member with the largest
  projection on each;
* :func:`write_member_anomaly`: one member's signed, scaled anomaly
  declaration (``gpuwm.member-anomaly.v1``) that the engines apply at the
  start and, for the regional core, at every edge time.

Nothing here claims calibrated spread: amplitudes are roster values,
reported in each member's receipt and checked against observations.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

SCHEMA = "gpuwm.roster.v1"
ANOMALY_SCHEMA = "gpuwm.member-anomaly.v1"
DONOR_SCHEMA = "gpuwm.donor-fields.v1"
SELECTION_SCHEMA = "gpuwm.roster-selection.v1"
MEMBER_RECORD_SCHEMA = "gpuwm.roster-member.v1"

ENGINES = ("hex", "regional", "reuse")
#: Edge or outside sources a regional row may name for its boundary.
#: rrfs-ens: a REFS member row's own edges, from the row's start member (3.0.17).
REGIONAL_BOUNDARY_SOURCES = ("gfs-pressure", "rrfs", "ifs", "gfs", "rrfs-ens")
#: History diagnostics a roster may switch on for its regional members, and the values it may set.
REGIONAL_DIAGNOSTICS = {"gsd_diagnostics": (0, 1), "nwp_diagnostics": (0, 1), "prec_acc_dt": (0, 15, 30, 60)}
DONORS = ("gefs", "ecmwf-ens", "refs")
SELECT_FIELDS = ("z500", "u850", "v850", "mslp")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_CYCLE = re.compile(r"^(?:C(?:[+-]\d{1,3})?|\d{4}-\d{2}-\d{2}T\d{2})$")
_EOF = re.compile(r"^eof([1-9])$")
#: Physical caps on an applied anomaly, the published recentring pass's own
#: bounds (woof.ensemble.physical_recenter.PHYSICAL_BOUNDS), shared by both
#: engines: K, kg/kg, m/s, m, Pa.
ANOMALY_CAPS = {"TT": 5.0, "SPFH": 0.005, "UU": 15.0, "VV": 15.0, "GHT": 200.0,
                "PSFC": 2000.0, "T2": 5.0, "Q2": 0.005, "U10": 15.0, "V10": 15.0}
#: A member whose anomaly is capped at more than this share of the points of
#: any field is refused: so many capped points name a donor or alignment
#: fault, not a perturbation.
REFUSE_SHARE = 0.005
#: The same rule at an edge time after the start.  The member's anomaly grows
#: with the donor's lead: on the first proof case the GEFS 06Z p20 anomaly
#: reached 26 m/s in v at f42 and 0.53 % of v points were capped at 15 m/s
#: (0.0004 % at f24), the donor's real spread, not a fault; a misaligned donor
#: shows at the start, where this 0.5 % rule still holds.
BOUNDARY_REFUSE_SHARE = 0.05
#: Moisture is kept within [0, saturation] (liquid above 0 C, ice below) and
#: every clipped point is reported per level.  A member is refused when the
#: MEDIAN, over its levels below 100 hPa, of the share of points clipped
#: exceeds this: a unit or donor fault clips most points of most levels, a
#: perturbation clips a few humid or dry layers.  Measured on the first proof
#: case (2026-09-18 12Z, area A, GEFS 06Z p20 +/-): single levels clipped
#: 7-25 % at 150-600 hPa, nearly all at ice saturation where GFS's own state
#: is already above it at 2-20 % of points; DESIGN section 2's 0.5 % per level
#: refused both members at the start, and 25 % per level refused the minus
#: member at f033 (150 hPa, 25.5 %).  On the 2026-11-18 06Z heavy-rain
#: start (GEFS 00Z p11, p19, p04, +/- at the start and every edge to 48 h) the
#: median level of real members clipped up to 24.9 % (p11 minus) and the worst
#: level 36 %, against 25 %: a broken donor (g/kg read as kg/kg, another grid)
#: clips nearly every point of every level, so the refusal sits at 60 %.
MOISTURE_REFUSE_SHARE = 0.60


class RosterError(ValueError):
    """A roster this engine will not run, naming the field at fault."""

    def __init__(self, where, why):
        self.field = where
        super().__init__(f"roster {where}: {why}")


# ---------------------------------------------------------------- schema ---

def _require(condition, where, why):
    if not condition:
        raise RosterError(where, why)


def _number(value, where, *, low=None, high=None, integer=False, positive=False):
    ok = (not isinstance(value, bool) and isinstance(value, (int, float))
          and math.isfinite(float(value)) and (not integer or isinstance(value, int)))
    _require(ok, where, f"must be {'a whole number' if integer else 'a finite number'}, got {value!r}")
    _require(low is None or value >= low, where, f"must be at least {low}, got {value!r}")
    _require(high is None or value <= high, where, f"must be at most {high}, got {value!r}")
    _require(not positive or value > 0, where, f"must be above zero, got {value!r}")
    return value


def _cycle_token(value, where):
    _require(isinstance(value, str) and _CYCLE.fullmatch(value), where,
             f"must be YYYY-MM-DDTHH or C, C-6, C+6 (the roster cycle and an offset), got {value!r}")
    return value


def _keys(table, where, allowed, required=()):
    _require(isinstance(table, dict), where, "must be an object")
    if "..." in table:
        raise RosterError(where, "uses the '...' shorthand of the design note; write the row whole")
    unknown = sorted(set(table) - set(allowed))
    _require(not unknown, f"{where}.{unknown[0]}" if unknown else where,
             f"is not a {where.split('[')[0]} key; the keys are {sorted(allowed)}")
    for key in required:
        _require(key in table, f"{where}.{key}", "is required")


def _start(value, where, engine):
    if value == "centre":
        return
    _require(isinstance(value, dict), where, 'must be "centre" or an object')
    _keys(value, where, ("source", "initialSource", "cycle", "boundaryCycle", "outsideCycle",
                         "member", "cycleLagHours", "leadHours", "analysis"), ("cycle",))
    _require(("source" in value) != ("initialSource" in value), where,
             "names its analysis with exactly one of source (a model's own start) or "
             "initialSource (an analysis under another model's edges)")
    if engine == "hex":
        _require("initialSource" not in value, f"{where}.initialSource",
                 "is a regional pairing; a hex start names a blend row in source")
    for key in ("source", "initialSource"):
        if key in value:
            _require(isinstance(value[key], str) and value[key], f"{where}.{key}", "must be a source id")
    for key in ("cycle", "boundaryCycle", "outsideCycle"):
        if key in value:
            _cycle_token(value[key], f"{where}.{key}")
    if "analysis" in value:
        # EXPERIMENTAL: a start read from local analysis files (a woof hex export of an analysis run)
        # under another model's edges.
        _require(engine == "regional" and "initialSource" in value, f"{where}.analysis",
                 "is a regional start read from local files: name their source in initialSource")
        files = value["analysis"] if isinstance(value["analysis"], list) else [value["analysis"]]
        _require(bool(files) and all(isinstance(f, str) and f for f in files), f"{where}.analysis",
                 "must be a file path or a list of them")
    if "cycleLagHours" in value:
        _number(value["cycleLagHours"], f"{where}.cycleLagHours", low=1, integer=True)
    if "leadHours" in value:
        # cycle names the run and leadHours the forecast hour read from it: the member starts at cycle + leadHours.
        # How far a run reaches is the source's own (HRRR's 00, 06, 12 and 18Z runs reach f048, its others f018), so a
        # lead it does not publish is refused where the start is planned, by the source's own ladder
        # (initial_source, fetch).
        _number(value["leadHours"], f"{where}.leadHours", low=0, integer=True)
        _require("cycleLagHours" not in value, f"{where}.leadHours",
                 "and cycleLagHours both name the start's forecast lead; give one (leadHours counts from cycle)")
        _require("analysis" not in value, f"{where}.leadHours",
                 "reads a run's forecast; an analysis start reads local files valid at its cycle")


def _perturbation(value, where, engine, donors):
    if value is None:
        return
    _require(isinstance(value, dict) and value.get("kind") in ("anomaly", "lower-boundary"),
             f"{where}.kind", 'must be "anomaly" or "lower-boundary"')
    if value["kind"] == "lower-boundary":
        _keys(value, where, ("kind", "soilMoistureScale", "sstOffsetK"))
        _require("soilMoistureScale" in value or "sstOffsetK" in value, where,
                 "names soilMoistureScale or sstOffsetK")
        if "soilMoistureScale" in value:
            _number(value["soilMoistureScale"], f"{where}.soilMoistureScale", low=0.5, high=1.5, positive=True)
        if "sstOffsetK" in value:
            _number(value["sstOffsetK"], f"{where}.sstOffsetK", low=-3.0, high=3.0)
        return
    _keys(value, where, ("kind", "donor", "member", "sign", "scale", "at"),
          ("donor", "member", "sign", "scale", "at"))
    _require(value["donor"] in DONORS, f"{where}.donor", f"must be one of {list(DONORS)}")
    _require(value["donor"] in donors, f"{where}.donor",
             f"names {value['donor']!r}, which the roster's donors table does not declare")
    member = value["member"]
    _require((isinstance(member, str) and (_EOF.fullmatch(member) or _ID.fullmatch(member)))
             or (isinstance(member, int) and not isinstance(member, bool) and member >= 1),
             f"{where}.member", "must be eofK (K = 1..9), a member id or a member number")
    _require(value["sign"] in (1, -1) and not isinstance(value["sign"], bool), f"{where}.sign",
             f"must be 1 or -1, got {value['sign']!r}")
    _number(value["scale"], f"{where}.scale", low=0.0, high=3.0)
    at = value["at"]
    _require(isinstance(at, list) and at and set(at) <= {"start", "boundaries"} and len(set(at)) == len(at),
             f"{where}.at", 'must list "start" and or "boundaries"')
    if engine == "hex":
        _require("boundaries" not in at, f"{where}.at",
                 "a zoom globe has no edges; a hex row's anomaly is at the start only")


def _stochastic(value, where):
    if value is None:
        return
    _keys(value, where, ("sppt", "skeb", "seed"), ("seed",))
    for key in ("sppt", "skeb"):
        if key in value:
            _require(isinstance(value[key], bool), f"{where}.{key}", "must be true or false")
    _number(value["seed"], f"{where}.seed", low=0, high=2**63 - 1, integer=True)


_ROW_KEYS = ("id", "label", "engine", "start", "boundary", "outside", "perturbation", "stochastic",
             "physics", "hours", "keepForLag", "fallback", "from")


def _row(row, where, donors, roster_hours, *, fallback=False):
    _keys(row, where, _ROW_KEYS + (() if not fallback else ()),
          () if fallback else ("id", "engine"))
    if not fallback:
        _require(isinstance(row["id"], str) and _ID.fullmatch(row["id"]), f"{where}.id",
                 "must be a short identifier (letters, digits, . _ -)")
    engine = row.get("engine")
    if fallback and engine is None:
        engine = "inherit"
    else:
        _require(engine in ENGINES, f"{where}.engine", f"must be one of {list(ENGINES)}")
    if "label" in row:
        _require(isinstance(row["label"], str) and 0 < len(row["label"]) <= 80, f"{where}.label",
                 "must be plain words of at most 80 characters")
    if engine == "reuse":
        _keys(row["from"] if isinstance(row.get("from"), dict) else None, f"{where}.from",
              ("cycleLagHours", "row"), ("cycleLagHours", "row"))
        _number(row["from"]["cycleLagHours"], f"{where}.from.cycleLagHours", low=1, high=48, integer=True)
        _require(isinstance(row["from"]["row"], str), f"{where}.from.row", "must name a row id")
        for key in ("start", "boundary", "perturbation", "stochastic", "physics"):
            _require(key not in row, f"{where}.{key}", "a reuse row runs nothing; its member is the earlier run's")
    elif not fallback:
        _require("start" in row, f"{where}.start", "is required")
    if "start" in row:
        _start(row["start"], f"{where}.start", engine)
    if "boundary" in row:
        _require(engine in ("regional", "inherit"), f"{where}.boundary",
                 "only a regional row has edges; a hex row names its outside in its start")
        _keys(row["boundary"], f"{where}.boundary", ("source", "cycle"), ("source", "cycle"))
        _require(row["boundary"]["source"] in REGIONAL_BOUNDARY_SOURCES, f"{where}.boundary.source",
                 f"must be one of {list(REGIONAL_BOUNDARY_SOURCES)}")
        _cycle_token(row["boundary"]["cycle"], f"{where}.boundary.cycle")
    if "perturbation" in row:
        _perturbation(row["perturbation"], f"{where}.perturbation", engine, donors)
    if "stochastic" in row:
        _stochastic(row["stochastic"], f"{where}.stochastic")
    if "physics" in row:
        _require(isinstance(row["physics"], str) and _ID.fullmatch(row["physics"]), f"{where}.physics",
                 "must name a physics suite or arm")
    if "hours" in row:
        _number(row["hours"], f"{where}.hours", low=roster_hours, high=roster_hours + 48, integer=True)
    if "keepForLag" in row:
        _require(isinstance(row["keepForLag"], bool), f"{where}.keepForLag", "must be true or false")
    if "fallback" in row:
        _require(not fallback, f"{where}.fallback", "a fallback has no fallback of its own")
        _row(row["fallback"], f"{where}.fallback", donors, roster_hours, fallback=True)


#: Row keys that name or schedule a member without changing what it computes.
_WORDS_ONLY = ("id", "label", "keepForLag", "fallback", "hours")


def _member_key(row, centre):
    """What a row computes, for refusing a member counted twice: its start resolved, no words."""
    computed = {key: value for key, value in row.items() if key not in _WORDS_ONLY and value is not None}
    if computed.get("start") == "centre" and row.get("engine") in centre:
        computed["start"] = centre[row["engine"]]
    return json.dumps(computed, sort_keys=True)


def validate(document):
    """The validated :class:`Roster` of ``document``, or a :class:`RosterError` naming the field."""
    _keys(document, "document", ("schema", "roster", "cycle", "hours", "place", "centre", "hex",
                                 "regional", "lattice", "donors", "rows", "label"),
          ("schema", "roster", "cycle", "hours", "rows"))
    _require(document["schema"] == SCHEMA, "schema", f"must be {SCHEMA!r}, got {document['schema']!r}")
    _require(isinstance(document["roster"], str) and _ID.fullmatch(document["roster"]), "roster",
             "must be a roster table id such as storm-scale-8")
    _require(isinstance(document["cycle"], str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}", document["cycle"]),
             "cycle", "must be the concrete cycle YYYY-MM-DDTHH")
    hours = _number(document["hours"], "hours", low=1, high=384, integer=True)
    if "place" in document:
        _keys(document["place"], "place", ("lat", "lon", "name"), ("lat", "lon"))
        _number(document["place"]["lat"], "place.lat", low=-90, high=90)
        _number(document["place"]["lon"], "place.lon", low=-180, high=180)
    donors = document.get("donors") or {}
    _require(isinstance(donors, dict), "donors", "must be an object")
    for name, donor in donors.items():
        _require(name in DONORS, f"donors.{name}", f"is not a donor; the donors are {list(DONORS)}")
        _keys(donor, f"donors.{name}", ("cycle", "validAt", "select", "members"), ("cycle", "validAt"))
        _cycle_token(donor["cycle"], f"donors.{name}.cycle")
        _cycle_token(donor["validAt"], f"donors.{name}.validAt")
        if "select" in donor:
            select = donor["select"]
            _keys(select, f"donors.{name}.select", ("fields", "leadsHours", "box"), ("fields", "leadsHours"))
            _require(isinstance(select["fields"], list) and select["fields"]
                     and set(select["fields"]) <= set(SELECT_FIELDS), f"donors.{name}.select.fields",
                     f"must list some of {list(SELECT_FIELDS)}")
            leads = select["leadsHours"]
            _require(isinstance(leads, list) and len(leads) == 2 and all(
                isinstance(v, int) and not isinstance(v, bool) for v in leads) and 0 <= leads[0] <= leads[1] <= hours,
                f"donors.{name}.select.leadsHours", f"must be [first, last] product hours within 0..{hours}")
            if "box" in select:
                _require(select["box"] == "regional.domain", f"donors.{name}.select.box",
                         'must be "regional.domain"')
    rows = document["rows"]
    _require(isinstance(rows, list) and rows, "rows", "must list at least one member")
    seen = set()
    for number, row in enumerate(rows):
        where = f"rows[{number}]"
        _row(row, where, donors, hours)
        _require(row["id"] not in seen, f"{where}.id", f"repeats {row['id']!r}")
        seen.add(row["id"])
    engines = {row["engine"] for row in rows}
    centre = document.get("centre") or {}
    _keys(centre, "centre", ("hex", "regional"))
    if "regional" in engines or "regional" in centre:
        _require("regional" in document, "regional", "is required when a row runs on the regional core")
        regional = document["regional"]
        _keys(regional, "regional", ("domain", "dxKm", "physics", "diagnostics"), ("domain", "dxKm"))
        if "diagnostics" in regional:
            # The run's history diagnostics a product reads (the pooled products read the lightning threat):
            # written into every member's [shared] table, so no member's config is edited by hand.
            diagnostics = regional["diagnostics"]
            _keys(diagnostics, "regional.diagnostics", tuple(REGIONAL_DIAGNOSTICS))
            for key, value in diagnostics.items():
                _require(value in REGIONAL_DIAGNOSTICS[key], f"regional.diagnostics.{key}",
                         f"must be one of {list(REGIONAL_DIAGNOSTICS[key])}")
        _keys(regional["domain"], "regional.domain", ("lat", "lon", "widthKm", "heightKm"),
              ("lat", "lon", "widthKm", "heightKm"))
        _number(regional["domain"]["lat"], "regional.domain.lat", low=-89, high=89)
        _number(regional["domain"]["lon"], "regional.domain.lon", low=-180, high=180)
        _number(regional["domain"]["widthKm"], "regional.domain.widthKm", low=30, high=10000)
        _number(regional["domain"]["heightKm"], "regional.domain.heightKm", low=30, high=10000)
        _number(regional["dxKm"], "regional.dxKm", low=0.5, high=50, positive=True)
    if "regional" in centre:
        _keys(centre["regional"], "centre.regional", ("initialSource", "source", "cycle", "boundaryCycle"),
              ("source", "cycle"))
        _cycle_token(centre["regional"]["cycle"], "centre.regional.cycle")
        if "boundaryCycle" in centre["regional"]:
            _cycle_token(centre["regional"]["boundaryCycle"], "centre.regional.boundaryCycle")
    if "hex" in centre:
        _keys(centre["hex"], "centre.hex", ("source", "cycle", "boundaryCycle", "outsideCycle"), ("source", "cycle"))
        _cycle_token(centre["hex"]["cycle"], "centre.hex.cycle")
    for number, row in enumerate(rows):
        if row.get("start") == "centre":
            _require(row["engine"] in centre, f"rows[{number}].start",
                     f'is "centre", and the roster has no centre.{row["engine"]}')
        if row["engine"] == "reuse":
            _require(row["from"]["row"] in seen, f"rows[{number}].from.row",
                     f"names {row['from']['row']!r}, which is not a row of this roster")
    # Two rows that differ only in their words are one member counted twice.  THE BREAKAGE THIS
    # PREVENTS: a regional row copied under a new id (same start, edges, anomaly and seed) ran as a
    # second member, because its anomaly declaration names its row and so differed by digest.
    members = {}
    for number, row in enumerate(rows):
        key = _member_key(row, centre)
        _require(key not in members, f"rows[{number}]",
                 f"is the same member as {members.get(key)!r} (only its id, label, length or fallback "
                 "differ); give it its own start, edges, perturbation, stochastic seed or physics")
        members[key] = row["id"]
    if "lattice" in document:
        _keys(document["lattice"], "lattice", ("kind", "mask"), ("kind",))
        _require(document["lattice"]["kind"] == "regional-domain", "lattice.kind", 'must be "regional-domain"')
        _require(document["lattice"].get("mask") in (None, "hex-core"), "lattice.mask", 'must be "hex-core" or absent')
    return Roster(json.loads(json.dumps(document)))


def load(path):
    """Read and validate a roster file."""
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise RosterError("file", f"{path} does not exist") from None
    except ValueError as error:
        raise RosterError("file", f"{path} is not JSON: {error}") from None
    roster = validate(document)
    roster.path = path.resolve()
    return roster


def _utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)


@dataclass
class Roster:
    document: dict
    path: Path | None = None

    @property
    def name(self):
        return self.document["roster"]

    @property
    def cycle(self):
        return _utc(self.document["cycle"])

    @property
    def hours(self):
        return int(self.document["hours"])

    @property
    def rows(self):
        return tuple(self.document["rows"])

    def rows_for(self, engine):
        return tuple(row for row in self.rows if row["engine"] == engine)

    def row(self, identity):
        for row in self.rows:
            if row["id"] == identity:
                return row
        raise RosterError("rows", f"has no row {identity!r}")

    def time(self, token):
        """A cycle token (``C``, ``C-6``, ``YYYY-MM-DDTHH``) as a UTC time."""
        if token.startswith("C"):
            return self.cycle + timedelta(hours=int(token[1:] or 0))
        return _utc(token)

    def stamp(self, token):
        return self.time(token).strftime("%Y-%m-%dT%H")

    def start_time(self, start):
        """When a row's start table is valid: its run's cycle, plus ``leadHours`` for a start read from a forecast."""
        return self.time(start["cycle"]) + timedelta(hours=int(start.get("leadHours") or 0))

    def row_hours(self, row):
        return int(row.get("hours", self.hours))

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def regional_box(self, margin_deg=0.0):
        """(south, west, north, east) degrees holding the regional domain, plus ``margin_deg``."""
        domain = self.document["regional"]["domain"]
        lat, lon = float(domain["lat"]), float(domain["lon"])
        half_lat = float(domain["heightKm"]) / 2 / 111.2
        north, south = lat + half_lat, lat - half_lat
        # The widest parallel of a box this size is the one nearest the equator.
        widest = min(abs(north), abs(south)) if north * south > 0 else 0.0
        half_lon = float(domain["widthKm"]) / 2 / (111.2 * math.cos(math.radians(widest)))
        return (max(-90.0, south - margin_deg), lon - half_lon - margin_deg,
                min(90.0, north + margin_deg), lon + half_lon + margin_deg)

    def resolved_row(self, row):
        """The row with its start ``centre`` resolved to the engine's centre table."""
        resolved = dict(row)
        if row.get("start") == "centre":
            resolved["start"] = dict(self.document["centre"][row["engine"]])
            resolved["startWords"] = "centre"
        return resolved


# ------------------------------------------------------------ GEFS donor ---

GEFS_BASE = "https://noaa-gefs-pds.s3.amazonaws.com"
GEFS_MEMBERS = tuple(f"p{n:02d}" for n in range(1, 31))
#: Isobaric levels (hPa) of the donor field store: the pgrb2a 0.5 degree file
#: holds 1000, 925, 850, 700, 500, 250, 200, 100 for every field; the others
#: come from pgrb2b by index byte ranges.
GEFS_LEVELS_HPA = (1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500,
                   450, 400, 350, 300, 250, 200, 150, 100)
_GEFS_3D = {"TT": ("TMP", (0, 0, 0)), "UU": ("UGRD", (0, 2, 2)), "VV": ("VGRD", (0, 2, 3)),
            "RH": ("RH", (0, 1, 1)), "GHT": ("HGT", (0, 3, 5))}
_GEFS_2D = {"PSFC": ("PRES", "surface", (0, 3, 0), 1, 0.0), "T2": ("TMP", "2 m above ground", (0, 0, 0), 103, 2.0),
            "RH2": ("RH", "2 m above ground", (0, 1, 1), 103, 2.0),
            "U10": ("UGRD", "10 m above ground", (0, 2, 2), 103, 10.0),
            "V10": ("VGRD", "10 m above ground", (0, 2, 3), 103, 10.0),
            "MSLP": ("PRMSL", "mean sea level", (0, 3, 1), 101, 0.0)}
#: Fields of the store, in plane order: each 3-D field has one plane per level.
STORE_3D = ("TT", "UU", "VV", "SPFH", "GHT")
STORE_2D = ("PSFC", "T2", "Q2", "U10", "V10", "MSLP")
UNITS = {"TT": "K", "UU": "m s-1", "VV": "m s-1", "SPFH": "kg kg-1", "GHT": "m", "PSFC": "Pa",
         "T2": "K", "Q2": "kg kg-1", "U10": "m s-1", "V10": "m s-1", "MSLP": "Pa"}


def specific_humidity(rh_percent, temperature_k, pressure_pa, xp=np):
    """WRF real's saturation rule (SVP1 0.6112 kPa, SVP2 17.67, SVP3 29.65 K) over liquid."""
    es = 611.2 * xp.exp(17.67 * (temperature_k - 273.15) / (temperature_k - 29.65))
    e = xp.clip(rh_percent, 0.0, 100.0) / 100.0 * es
    e = xp.minimum(e, 0.5 * pressure_pa)
    return 0.622 * e / (pressure_pa - 0.378 * e)


def gefs_specific_humidity(rh_percent, temperature_k, pressure_pa):
    """Specific humidity from a GEFS relative humidity, which NCEP states over ice below -20 C and over a mix up to 0 C.

    It is taken to humidity over liquid first (WPS ``fix_gfs_rh``, as a GFS start's is).  THE BREAKAGE THIS PREVENTS
    (21 Dec 2026): read as over liquid it gave the pattern members 1.17 times the GEFS member's own specific humidity
    at 500 hPa, 1.5 at 300 hPa and 1.76 at 200 hPa (10 Jan 2026 00Z); now within 0.3 % up to 300 hPa and 1.3 % above.
    """
    from woof.ingest.preprocess_backend import _era5_rh_to_water_cpu
    temperature_k = np.asarray(temperature_k, dtype=np.float64)
    liquid = _era5_rh_to_water_cpu(np.asarray(rh_percent, dtype=np.float64), temperature_k).astype(np.float64)
    return specific_humidity(liquid, temperature_k, pressure_pa)


def relative_humidity(q, temperature_k, pressure_pa, xp=np):
    """The exact inverse of :func:`specific_humidity` (vapour pressure over saturation, liquid)."""
    es = 611.2 * xp.exp(17.67 * (temperature_k - 273.15) / (temperature_k - 29.65))
    e = q * pressure_pa / (0.622 + 0.378 * q)
    return 100.0 * e / es


def saturation_q(temperature_k, pressure_pa, xp=np):
    """Saturation specific humidity, over liquid above 0 C and over ice below (DESIGN.md section 2)."""
    liquid = 611.2 * xp.exp(17.67 * (temperature_k - 273.15) / (temperature_k - 29.65))
    ice = 611.2 * xp.exp(21.8745584 * (temperature_k - 273.16) / (temperature_k - 7.66))
    es = xp.where(temperature_k >= 273.15, liquid, ice)
    es = xp.minimum(es, 0.5 * pressure_pa)
    return 0.622 * es / (pressure_pa - 0.378 * es)


def _gefs_url(cycle, member, lead, part):
    folder = "pgrb2ap5" if part == "a" else "pgrb2bp5"
    return (f"{GEFS_BASE}/gefs.{cycle:%Y%m%d}/{cycle:%H}/atmos/{folder}/"
            f"ge{member}.t{cycle:%H}z.pgrb2{part}.0p50.f{lead:03d}")


def _ranged(url, destination, wanted, *, retries=5):
    """Download the index rows ``wanted`` ((variable, level) pairs) of one GRIB2 object."""
    from tools import download_hrrr_native_subset as transport
    if destination.is_file():
        with destination.open("rb") as stream:
            head = stream.read(4)
            stream.seek(-4, os.SEEK_END)
            if head == b"GRIB" and stream.read(4) == b"7777":
                return {"url": url, "cached": True, "bytes": destination.stat().st_size}
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = int(transport._head(url)["content-length"])
    payload, _ = transport._request_bytes(url + ".idx")
    rows = transport._parse_index(payload, size)
    selected = tuple(i for i, row in enumerate(rows) if (row.variable, row.level) in wanted)
    found = {(rows[i].variable, rows[i].level) for i in selected}
    if wanted is not None and found != set(wanted):
        raise ValueError(f"{url}: the index lacks {sorted(set(wanted) - found)}")
    ranges = transport._coalesce(rows, selected, size)
    # Requests, not bytes, bound a donor: on the first eight-card cycle (11 Dec 2026) its 270 member-leads made about
    # 8,900 requests (pgrb2b keeps 60 of 505 records in 24 ranges) through the box's 30 fetch connections and took
    # 229-372 s. Ranges closer than RANGE_GAP_BYTES are asked for in one request (pgrb2b: 24 requests for 12.3 MiB
    # become 1 for 28.8 MiB) and each wanted range is cut back out of it, so the object kept on disk is the same
    # bytes as before.
    spans = []
    for item in ranges:
        if spans and item.start - spans[-1][1] - 1 <= RANGE_GAP_BYTES:
            spans[-1][1] = item.end
            spans[-1][2].append(item)
        else:
            spans.append([item.start, item.end, [item]])
    staging = Path(tempfile.mkdtemp(prefix=".gefs-", dir=destination.parent))
    try:
        parts = [staging / f"{i:03d}.span" for i in range(len(spans))]
        asks = [transport.ByteRange(start, end, items[0].first_row, items[-1].last_row) for start, end, items in spans]
        with ThreadPoolExecutor(max_workers=max(1, min(RANGES_AT_ONCE, len(asks))),
                                thread_name_prefix="gefs-range") as ranged:
            list(ranged.map(lambda pair: transport._download_range(url, pair[0], pair[1], retries),
                            zip(asks, parts)))
        with (staging / "joined").open("wb") as out:
            for (start, _end, items), part in zip(spans, parts):
                data = part.read_bytes()
                for item in items:
                    out.write(data[item.start - start:item.end - start + 1])
        data = (staging / "joined").read_bytes()
        if data[:4] != b"GRIB" or data[-4:] != b"7777":
            raise ValueError(f"{url}: the assembled ranges are not a GRIB2 stream")
        os.replace(staging / "joined", destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {"url": url, "cached": False, "records": len(selected), "bytes": destination.stat().st_size}


def _a_records():
    rows = {(name, f"{level} mb") for name, _ in _GEFS_3D.values()
            for level in (1000, 925, 850, 700, 500, 250, 200, 100)}
    rows |= {("HGT", "300 mb"), ("UGRD", "300 mb"), ("VGRD", "300 mb"), ("UGRD", "400 mb"), ("VGRD", "400 mb")}
    rows |= {(name, level) for name, level, *_ in _GEFS_2D.values()}
    return rows


def _b_records():
    a = _a_records()
    return {(name, f"{level} mb") for name, _ in _GEFS_3D.values() for level in GEFS_LEVELS_HPA
            if (name, f"{level} mb") not in a}


def _decode_member(files, box):
    """One member-lead's store planes (float32) on the cropped donor grid, and the grid axes."""
    from woof.grib2_stack import stack_grib2
    rows = [dict(key=key, discipline=d, category=c, parameter=p, constituent_type=None, aerosol_type=None,
                 level_type=100, levels=None) for key, (_, (d, c, p)) in _GEFS_3D.items()]
    rows += [dict(key=key, discipline=d, category=c, parameter=p, constituent_type=None, aerosol_type=None,
                  level_type=lt, levels=[lv] if lt == 103 else None)
             for key, (_, _, (d, c, p), lt, lv) in _GEFS_2D.items()]
    planes, axes = {}, None
    for part, path in files.items():
        scratch = Path(tempfile.mkdtemp(prefix=".gefs-decode-", dir=path.parent))
        try:
            # The b ranges hold only isobaric rows; every 3-D key has levels in both parts.
            wanted = rows if part == "a" else rows[:len(_GEFS_3D)]
            for field in stack_grib2(path, wanted, scratch / "stack"):
                latitude = np.asarray(field.latitude, dtype=np.float64)
                longitude = np.asarray(field.longitude, dtype=np.float64)
                data = np.array(field.array, dtype=np.float32)
                order = np.argsort(latitude)
                latitude, data = latitude[order], data[:, order, :]
                lon = np.where(longitude > 180.0, longitude - 360.0, longitude)
                lorder = np.argsort(lon)
                lon, data = lon[lorder], data[:, :, lorder]
                south, west, north, east = box
                rows_in = np.flatnonzero((latitude >= south) & (latitude <= north))
                cols_in = np.flatnonzero((lon >= west) & (lon <= east))
                crop = (latitude[rows_in], lon[cols_in])
                if axes is None:
                    axes = crop
                elif not (np.array_equal(axes[0], crop[0]) and np.array_equal(axes[1], crop[1])):
                    raise ValueError("GEFS donor files of one member do not share one grid")
                data = data[:, rows_in[0]:rows_in[-1] + 1, cols_in[0]:cols_in[-1] + 1]
                if field.key in _GEFS_3D:
                    for level, plane in zip(field.levels, data):
                        planes[(field.key, round(float(level) / 100.0))] = plane
                else:
                    planes[(field.key, None)] = data[0]
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    return planes, axes


def _assemble(planes):
    """The store's plane stack from decoded planes, specific humidity from RH and temperature."""
    stack = []
    missing = []
    for key in ("TT", "UU", "VV"):
        for level in GEFS_LEVELS_HPA:
            stack.append(planes.get((key, level)))
            if stack[-1] is None:
                missing.append(f"{key} {level} hPa")
    for level in GEFS_LEVELS_HPA:
        rh, t = planes.get(("RH", level)), planes.get(("TT", level))
        if rh is None or t is None:
            missing.append(f"RH {level} hPa")
            stack.append(None)
            continue
        stack.append(gefs_specific_humidity(rh, t, level * 100.0).astype(np.float32))
    for level in GEFS_LEVELS_HPA:
        stack.append(planes.get(("GHT", level)))
        if stack[-1] is None:
            missing.append(f"HGT {level} hPa")
    psfc, t2, rh2 = planes.get(("PSFC", None)), planes.get(("T2", None)), planes.get(("RH2", None))
    for name, value in (("PSFC", psfc), ("T2", t2), ("RH2", rh2), ("U10", planes.get(("U10", None))),
                        ("V10", planes.get(("V10", None))), ("MSLP", planes.get(("MSLP", None)))):
        if value is None:
            missing.append(name)
    if missing:
        raise ValueError(f"GEFS donor member lacks {', '.join(missing)}")
    q2 = gefs_specific_humidity(rh2, t2, psfc.astype(np.float64)).astype(np.float32)
    stack += [psfc, t2, q2, planes[("U10", None)], planes[("V10", None)], planes[("MSLP", None)]]
    return np.ascontiguousarray(np.stack(stack).astype(np.float32))


def plane_index():
    """``{field: slice}`` of the store's plane axis."""
    out, at, n = {}, 0, len(GEFS_LEVELS_HPA)
    for key in STORE_3D:
        out[key] = slice(at, at + n)
        at += n
    for key in STORE_2D:
        out[key] = slice(at, at + 1)
        at += 1
    return out


def _sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def donor_leads(first, last, step_hours=6):
    """The GEFS forecast hours whose knots hold every hour from ``first`` to ``last``.

    GEFS publishes each third hour to 240 and each sixth after it, so both ends move out to an hour it has; between
    two knots the increment is interpolated.  Breakage it prevents: an ensemble of 1, 2, 4 or 5 hours asked for the
    hour of its own end (f007), which GEFS never publishes, and its members ended with HTTP 404.
    """
    def published(lead, up):
        every = 3 if lead <= 240 else 6
        return -(-lead // every) * every if up else lead // every * every

    first, last = published(int(first), False), published(int(last), True)
    leads = {published(lead, True) for lead in range(first, last + 1, step_hours)}
    return tuple(sorted(lead for lead in leads | {last} if lead <= last))


def prepare_gefs_donor(roster, out_dir, *, donor="gefs", extra_hours=0, members=GEFS_MEMBERS,
                       workers=16, download_root=None, step_hours=6, log=print):
    """Fetch, decode and crop the GEFS donor the roster declares, with its mean, as a donor field store.

    The knots run from the donor's ``validAt`` (the roster cycle) to the end of
    the longest perturbed row (plus ``extra_hours``), every ``step_hours``, at
    hours GEFS publishes (:func:`donor_leads`).
    Returns the store's ``donor.json`` path.
    """
    table = roster.document["donors"][donor]
    cycle, valid = roster.time(table["cycle"]), roster.time(table["validAt"])
    offset = int((valid - cycle).total_seconds() // 3600)
    longest = max([roster.row_hours(row) for row in roster.rows
                   if (row.get("perturbation") or {}).get("donor") == donor] or [roster.hours])
    leads = donor_leads(offset, offset + longest + extra_hours, step_hours)
    box = roster.regional_box(margin_deg=4.0)
    out_dir = Path(out_dir)
    raw_root = Path(download_root or (out_dir / "raw"))
    out_dir.mkdir(parents=True, exist_ok=True)
    a_rows, b_rows = _a_records(), _b_records()
    log(f"roster donor: {donor} {cycle:%Y-%m-%dT%H}Z, {len(members)} members x {len(leads)} leads "
        f"(f{leads[0]:03d}-f{leads[-1]:03d}), box {tuple(round(v, 2) for v in box)}")
    # ONCE PER BOX AND CYCLE (woof.fetch_store).  The breakage it prevents
    # (a 16-member storm-scale run, 10 Dec 2026): a second donor for the same
    # GEFS cycle, box and leads was built under another folder in the middle
    # of sixteen members' fetches, 540 more objects and 5.98 GiB through the
    # box's connection slots, and no member read it.  A donor built on this
    # box is linked into ``out_dir`` (the same bytes, so the same store
    # identity); one being built is waited for; each raw GEFS object is moved
    # once per box whatever the donor around it.
    from woof import fetch_store
    store = fetch_store.store_root(out_dir)
    if store is None:
        return _build_gefs_donor(roster, out_dir, raw_root, donor=donor, cycle=cycle, leads=leads, box=box,
                                 members=members, a_rows=a_rows, b_rows=b_rows, workers=workers, store=None,
                                 log=log)
    identity = _donor_identity(donor=donor, cycle=cycle, leads=leads, box=box, members=members,
                               a_rows=a_rows, b_rows=b_rows)
    built = store / "roster-donor" / "built" / identity
    with fetch_store.locked(built.with_name(identity + ".lock"),
                            name=f"roster donor {donor} {cycle:%Y-%m-%dT%H}Z"):
        if _link_built_donor(built, out_dir):
            log(f"roster donor: {out_dir / 'donor.json'} linked from the one built on this box "
                f"({built}); nothing fetched")
            return out_dir / "donor.json"
        path = _build_gefs_donor(roster, out_dir, raw_root, donor=donor, cycle=cycle, leads=leads, box=box,
                                 members=members, a_rows=a_rows, b_rows=b_rows, workers=workers, store=store,
                                 log=log)
        _publish_built_donor(out_dir, built)
        return path


def _donor_identity(*, donor, cycle, leads, box, members, a_rows, b_rows) -> str:
    """What decides a donor store's bytes: its request and the code that decodes it."""
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps({
        "schema": DONOR_SCHEMA, "donor": donor, "cycle": cycle.isoformat(), "leads": list(leads),
        "box": [round(float(value), 9) for value in box], "members": list(members),
        "a": sorted(map(list, a_rows)), "b": sorted(map(list, b_rows)), "levels": list(GEFS_LEVELS_HPA),
        "code": code}, sort_keys=True).encode()).hexdigest()[:24]


def _donor_files(document) -> list[str]:
    return ["donor.json", *sorted(document.get("files") or {})]


def _link_built_donor(built: Path, out_dir: Path) -> bool:
    """Link a donor built on this box into ``out_dir``; False when there is none (or it is incomplete)."""
    from woof import fetch_store
    try:
        document = json.loads((built / "donor.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    names = _donor_files(document)
    if not all((built / name).is_file() for name in names):
        return False
    for name in names:
        fetch_store._place(built / name, out_dir / name)
    return True


def _publish_built_donor(out_dir: Path, built: Path) -> None:
    from woof import fetch_store
    document = json.loads((out_dir / "donor.json").read_text(encoding="utf-8"))
    staging = built.with_name(built.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    for name in _donor_files(document):
        fetch_store._place(out_dir / name, staging / name)
    shutil.rmtree(built, ignore_errors=True)
    os.replace(staging, built)


#: Wanted ranges of one GEFS object this close (bytes between them) are asked for in one request.
RANGE_GAP_BYTES = 4 << 20
#: Requests one GEFS object's byte ranges make at once (the box's own fetch connection budget still bounds it).
RANGES_AT_ONCE = 8
#: Member-lead downloads at once for a donor (each waits on the network, not the CPU).
DONOR_FETCH_WORKERS = 48
#: Worker processes decoding donor files (at most the machine's cores).
DONOR_DECODE_WORKERS = 32


def _decode_to(files, box, target):
    """Decode one member-lead's two GRIB2 parts and save its stack: the donor's per-file step, in a worker process."""
    planes, axes = _decode_member({key: Path(value) for key, value in files.items()}, box)
    stack = _assemble(planes)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, stack)
    return axes


def _build_gefs_donor(roster, out_dir, raw_root, *, donor, cycle, leads, box, members, a_rows, b_rows,
                      workers, store, log):
    from woof import fetch_store
    jobs = [(member, lead) for member in members for lead in leads]

    def raw(url, path, wanted):
        if store is None:
            return _ranged(url, path, wanted)
        slot = fetch_store.object_slot(store, source="roster-donor", key=url.split("://", 1)[-1],
                                       selection=sorted(map(list, wanted)))
        entry = fetch_store.through(slot, path, lambda: _ranged(url, path, wanted),
                                    name=f"roster donor {path.name}")
        return {**entry, "cached": bool(entry.get("cached") or entry.get("reused"))}

    def fetch(job):
        member, lead = job
        files, fetched = {}, []
        for part, wanted in (("a", a_rows), ("b", b_rows)):
            url = _gefs_url(cycle, member, lead, part)
            path = raw_root / f"{cycle:%Y%m%d%H}" / member / f"f{lead:03d}.{part}.grib2"
            fetched.append(raw(url, path, wanted))
            files[part] = path
        return member, lead, files, fetched

    # Downloads wide in threads (they wait on the network), decodes in worker processes (in threads they share one
    # interpreter: 16 decodes took 4.1 s in 16 threads against 2.0 s in 16 processes, 1.0 s alone). Each member-lead
    # file is the same decode of the same bytes as before, written to the same path, so the donor's bytes do not
    # change. THE BREAKAGE THIS PREVENTS (the first eight-card cycle, 11 Dec 2026): 30 members x 9 leads went through
    # 16 threads that each fetched and decoded in turn, 372 s on an 8-card box, and the eight anomaly-group members
    # of the sixteen could not start until it ended (first steps 537-545 s after the order against 144-226 s).
    fetch_workers = max(1, int(os.environ.get("WOOF_DONOR_FETCH_WORKERS") or max(int(workers), DONOR_FETCH_WORKERS)))
    decode_workers = int(os.environ.get("WOOF_DONOR_DECODE_WORKERS") or min(DONOR_DECODE_WORKERS, os.cpu_count() or 1))
    axes = None
    records = []
    results = []
    with ThreadPoolExecutor(max_workers=fetch_workers, thread_name_prefix="gefs-donor") as pool:
        # A decoder replaced in this process (a test's stand-in, a tool's) is not what a spawned worker would
        # import, so it runs here.
        if decode_workers > 1 and getattr(_decode_member, "__module__", None) == __name__:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            from concurrent.futures.process import BrokenProcessPool
            with ProcessPoolExecutor(max_workers=decode_workers,
                                     mp_context=multiprocessing.get_context("spawn")) as decoders:
                pending = []
                for member, lead, files, fetched in pool.map(fetch, jobs):
                    records.extend(fetched)
                    target = out_dir / member / f"f{lead:03d}.npy"
                    try:
                        pending.append((files, target, decoders.submit(_decode_to, files, box, target)))
                    except BrokenProcessPool:
                        pending.append((files, target, None))
                for files, target, future in pending:
                    # A worker process that could not start or died (a parent with no importable main, a
                    # killed child) leaves its file to this process: the same decode, the same bytes.
                    try:
                        results.append(future.result() if future is not None else _decode_to(files, box, target))
                    except BrokenProcessPool:
                        results.append(_decode_to(files, box, target))
        else:
            for member, lead, files, fetched in pool.map(fetch, jobs):
                records.extend(fetched)
                results.append(_decode_to(files, box, out_dir / member / f"f{lead:03d}.npy"))
    for member_axes in results:
        if axes is None:
            axes = member_axes
        elif not (np.array_equal(axes[0], member_axes[0]) and np.array_equal(axes[1], member_axes[1])):
            raise ValueError("GEFS donor members do not share one grid")
    files = {}
    for lead in leads:
        total = None
        for member in members:
            array = np.load(out_dir / member / f"f{lead:03d}.npy").astype(np.float64)
            total = array if total is None else total + array
            files[f"{member}/f{lead:03d}.npy"] = _sha256(out_dir / member / f"f{lead:03d}.npy")
        mean = (total / len(members)).astype(np.float32)
        target = out_dir / "mean" / f"f{lead:03d}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, mean)
        files[f"mean/f{lead:03d}.npy"] = _sha256(target)
    document = {
        "schema": DONOR_SCHEMA, "source": "gefs", "cycle": cycle.strftime("%Y-%m-%dT%H"),
        "members": list(members), "mean": {"id": "mean", "of": list(members),
                                           "rule": "float64 mean of the listed perturbed members, rounded once to float32"},
        "leads": list(leads), "times": [(cycle + timedelta(hours=lead)).strftime("%Y-%m-%dT%H") for lead in leads],
        "grid": {"kind": "regular-latlon", "latitude": axes[0].tolist(), "longitude": axes[1].tolist(),
                 "box_south_west_north_east": list(box), "resolution_deg": 0.5},
        "levels_hpa": list(GEFS_LEVELS_HPA),
        "planes": {key: [value.start, value.stop] for key, value in plane_index().items()},
        "units": UNITS,
        "humidity": "SPFH and Q2 from GEFS RH (over ice below -20 C, mixed to 0 C) taken to humidity over liquid "
                    "(WPS fix_gfs_rh) and temperature by WRF real's liquid saturation rule",
        "files": files,
        "fetch": {"objects": len(records), "bytes": sum(int(r.get("bytes") or 0) for r in records),
                  "cached": sum(1 for r in records if r.get("cached"))},
    }
    path = out_dir / "donor.json"
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    log(f"roster donor: wrote {path} ({len(files)} member-lead files, "
        f"{document['fetch']['bytes'] / 2**30:.2f} GiB fetched)")
    return path


class DonorStore:
    """A read-only ``gpuwm.donor-fields.v1`` store, its files checked against the document."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.root = self.path.parent
        self.document = json.loads(self.path.read_text(encoding="utf-8"))
        if self.document.get("schema") != DONOR_SCHEMA:
            raise ValueError(f"{self.path} is not a {DONOR_SCHEMA} store")
        self.latitude = np.asarray(self.document["grid"]["latitude"], dtype=np.float64)
        self.longitude = np.asarray(self.document["grid"]["longitude"], dtype=np.float64)
        self.levels_pa = np.asarray(self.document["levels_hpa"], dtype=np.float64) * 100.0
        self.planes = {key: slice(*value) for key, value in self.document["planes"].items()}
        self.cycle = _utc(self.document["cycle"])
        self.leads = tuple(self.document["leads"])
        self._verified = set()

    @property
    def sha256(self):
        return _sha256(self.path)

    def array(self, member, lead):
        name = f"{member}/f{int(lead):03d}.npy"
        if name not in self.document["files"]:
            raise ValueError(f"donor store {self.path} has no {name}")
        if name not in self._verified:
            if _sha256(self.root / name) != self.document["files"][name]:
                raise ValueError(f"donor store file {name} differs from its recorded sha256")
            self._verified.add(name)
        return np.load(self.root / name, mmap_mode="r")

    def field(self, member, lead, key):
        return self.array(member, lead)[self.planes[key]]


# ------------------------------------------------------------- selection ---

def _select_planes(store, member, lead, fields):
    index = list(store.document["levels_hpa"])
    out = []
    for name in fields:
        if name == "mslp":
            out.append(np.asarray(store.field(member, lead, "MSLP")[0], dtype=np.float64))
        else:
            key = {"z": "GHT", "u": "UU", "v": "VV"}[name[0]]
            level = int(name[1:])
            out.append(np.asarray(store.field(member, lead, key)[index.index(level)], dtype=np.float64))
    return out


def select_members(donor, box, fields=SELECT_FIELDS, leads=(), k=2, members=None):
    """The members on the leading ``k`` patterns of the donor's spread over ``box`` at ``leads``.

    ``donor`` is a :class:`DonorStore` (or its path); ``box`` is (south, west,
    north, east) in degrees; ``leads`` are donor lead hours.  Each field is
    standardised by its own spread over members, leads and points (so each
    weighs the same), points are weighted by the square root of the cosine of
    latitude, and the anomaly matrix (members x features) is decomposed by
    singular value decomposition (LAPACK, all cores).  Pattern K's member is
    the one with the largest absolute projection on it that no earlier
    pattern took.  Returns the selection record that receipts carry.
    """
    store = donor if isinstance(donor, DonorStore) else DonorStore(donor)
    members = tuple(members or store.document["members"])
    leads = tuple(int(lead) for lead in leads) or store.leads
    south, west, north, east = box
    rows = np.flatnonzero((store.latitude >= south) & (store.latitude <= north))
    cols = np.flatnonzero((store.longitude >= west) & (store.longitude <= east))
    if rows.size < 2 or cols.size < 2:
        raise ValueError(f"the selection box {box} holds fewer than 2 x 2 donor points")
    weight = np.sqrt(np.cos(np.radians(store.latitude[rows])))[:, None] * np.ones((1, cols.size))
    blocks = []
    for f_index, name in enumerate(fields):
        cube = np.stack([np.stack([_select_planes(store, member, lead, (name,))[0][np.ix_(rows, cols)]
                                   for lead in leads]) for member in members])
        anomaly = cube - cube.mean(axis=0, keepdims=True)
        spread = float(np.sqrt(np.mean(anomaly ** 2)))
        if not spread > 0:
            raise ValueError(f"the donor has no spread in {name} over the box")
        blocks.append((anomaly / spread * weight[None, None]).reshape(len(members), -1))
    matrix = np.concatenate(blocks, axis=1)
    _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    projections = matrix @ vt[:k].T
    variance = singular ** 2 / float(np.sum(singular ** 2))
    taken, patterns = [], []
    for pattern in range(k):
        order = np.argsort(-np.abs(projections[:, pattern]), kind="stable")
        chosen = next(int(i) for i in order if members[int(i)] not in taken)
        taken.append(members[chosen])
        patterns.append({"pattern": pattern + 1, "member": members[chosen],
                         "variance_share": round(float(variance[pattern]), 6),
                         "projection": round(float(projections[chosen, pattern]), 6),
                         "projections": {members[i]: round(float(projections[i, pattern]), 6)
                                         for i in range(len(members))}})
    return {"schema": SELECTION_SCHEMA, "donor": store.document["source"],
            "donor_cycle": store.document["cycle"], "donor_store_sha256": store.sha256,
            "fields": list(fields), "leads": list(leads), "box_south_west_north_east": list(box),
            "points": int(rows.size * cols.size), "members": list(members),
            "rule": "standardised anomalies about the member mean, sqrt(cos lat) weights, SVD; "
                    "member K = largest |projection| on pattern K not taken by an earlier pattern",
            "patterns": patterns}


def resolve_member(choice, selection):
    """A row's ``member`` (eofK, an id, or a number) as a donor member id."""
    match = _EOF.fullmatch(str(choice))
    if match:
        index = int(match.group(1))
        if index > len(selection["patterns"]):
            raise RosterError("perturbation.member", f"asks pattern {index}; the selection holds "
                              f"{len(selection['patterns'])}")
        return selection["patterns"][index - 1]["member"]
    if isinstance(choice, int):
        return f"p{choice:02d}"
    return str(choice)


def roster_selection(roster, donor_path, *, donor="gefs", k=2):
    """:func:`select_members` with the roster's own fields, leads and box."""
    table = roster.document["donors"][donor]
    select = table.get("select") or {"fields": list(SELECT_FIELDS), "leadsHours": [12, roster.hours]}
    store = DonorStore(donor_path)
    offset = int((roster.time(table["validAt"]) - roster.time(table["cycle"])).total_seconds() // 3600)
    first, last = select["leadsHours"]
    leads = tuple(lead for lead in store.leads if first + offset <= lead <= last + offset)
    return select_members(store, roster.regional_box(), select["fields"], leads, k=k)


def write_member_anomaly(donor_path, member, sign, scale, out_path, *, at=("start", "boundaries"),
                         selection=None, row=None, moisture_bound=None):
    """One member's anomaly declaration: ``sign x scale x (member - mean)`` of a donor store.

    The engines read the two member files and form the anomaly themselves, so
    a scale of 0 adds nothing and the sign of a pair is exact.  ``moisture_bound``
    ``"pair"`` bounds humidity by the room both signs have, so the pair's mean is
    the centre (:mod:`woof.ensemble.roster_anomaly`); None writes no key (each
    member clipped alone, as before).
    """
    store = DonorStore(donor_path)
    if member not in store.document["members"]:
        raise RosterError("perturbation.member", f"{member!r} is not a member of the donor store")
    if sign not in (1, -1) or not (0.0 <= float(scale) <= 3.0):
        raise RosterError("perturbation", "sign must be 1 or -1 and scale 0..3")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(store.path, out_path.parent.resolve())
    document = {"schema": ANOMALY_SCHEMA, "donor": {"store": relative, "store_sha256": store.sha256,
                                                    "source": store.document["source"],
                                                    "cycle": store.document["cycle"],
                                                    "member": member, "mean": "mean"},
                "sign": int(sign), "scale": float(scale), "at": list(at),
                "caps": dict(ANOMALY_CAPS), "refuse_share": REFUSE_SHARE,
                "boundary_refuse_share": BOUNDARY_REFUSE_SHARE,
                "moisture_refuse_share": MOISTURE_REFUSE_SHARE,
                "vertical": "linear in ln p onto the target pressure; constant below the lowest donor level; "
                            "tapered to zero between 100 and 50 hPa",
                "horizontal": "bilinear on the donor's regular latitude-longitude grid",
                "time": "linear between donor knots",
                **({"selection": selection} if selection is not None else {}),
                **({"row": row} if row is not None else {}),
                **({"moisture_bound": str(moisture_bound)} if moisture_bound is not None else {})}
    out_path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    return out_path


def anomaly_identity(path):
    """What binds a prepared member to its anomaly: the declaration and donor store digests."""
    path = Path(path).resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != ANOMALY_SCHEMA:
        raise ValueError(f"{path} is not a {ANOMALY_SCHEMA} declaration")
    return {"schema": ANOMALY_SCHEMA, "declaration_sha256": _sha256(path),
            "donor_store_sha256": document["donor"]["store_sha256"],
            "member": document["donor"]["member"], "sign": document["sign"],
            "scale": document["scale"], "at": document["at"]}


__all__ = ["SCHEMA", "RosterError", "Roster", "load", "validate", "donor_leads", "prepare_gefs_donor", "DonorStore",
           "select_members", "roster_selection", "resolve_member", "write_member_anomaly",
           "anomaly_identity", "ANOMALY_CAPS", "specific_humidity", "relative_humidity", "saturation_q"]


def main(argv=None):
    """``python -m woof.ensemble.roster donor ROSTER.json --out DIR [--run-hours N]``: prepare the GEFS donor ahead."""
    import argparse
    parser = argparse.ArgumentParser(prog="python -m woof.ensemble.roster")
    sub = parser.add_subparsers(dest="command", required=True)
    donor = sub.add_parser("donor", help="fetch, decode and crop the roster's GEFS donor and its mean, and choose the members")
    donor.add_argument("roster", type=Path)
    donor.add_argument("--out", type=Path, required=True)
    donor.add_argument("--run-hours", type=int, default=None,
                       help="the length of the run the anomaly rows join (default: their own hours)")
    donor.add_argument("--workers", type=int, default=16)
    check = sub.add_parser("check", help="validate a roster and print its rows")
    check.add_argument("roster", type=Path)
    args = parser.parse_args(argv)
    try:
        roster = load(args.roster)
    except RosterError as error:
        print(error)
        return 2
    if args.command == "check":
        for row in roster.rows:
            print(f"{row['id']:6s} {row['engine']:9s} {row.get('label', '')}")
        return 0
    longest = max([roster.row_hours(row) for row in roster.rows
                   if (row.get("perturbation") or {}).get("donor") == "gefs"] or [roster.hours])
    extra = max(0, int(args.run_hours or longest) - longest)
    path = prepare_gefs_donor(roster, args.out, extra_hours=extra, workers=args.workers)
    named = [int(match.group(1)) for row in roster.rows
             if (match := _EOF.fullmatch(str((row.get("perturbation") or {}).get("member", ""))))]
    selection = roster_selection(roster, path, k=max([2, *named]))
    (args.out / "selection.json").write_text(json.dumps(selection, indent=1) + "\n", encoding="utf-8")
    for pattern in selection["patterns"]:
        print(f"eof{pattern['pattern']}: {pattern['member']} ({pattern['variance_share']:.1%} of the variance)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
