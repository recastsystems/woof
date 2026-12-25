# SPDX-License-Identifier: Apache-2.0
"""From a question to a plan: which experiment answers it, what it costs, and what result would confirm or reject.

The playbook (``data/hillclimb/investigate-playbook.v1.json``) is the only place a kind of question meets a kind of
experiment; this module reads the question's words (or the fields a caller gives instead: an agent sends them
directly), picks the playbook's kind and template, fills the case, region, lead and measure, and writes every step
as the exact command it will run.  No language model is in the loop: a person or an agent reads the plan and edits
it before it runs (``approve``).  Nothing here touches a card.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

QUESTION_SCHEMA = "gpuwm-hex.investigate-question/v1"
PLAN_SCHEMA = "gpuwm-hex.investigate-plan/v1"

#: The case shape this release investigates: gfs_v17 on the 60 km globe, the hill-climb track's shape.
DEFAULT_CASE = {"mesh": "global-60km", "source": "gfs", "suite": "gfs_v17", "history_every_minutes": 180}
#: A global row's mesh: cells, nominal spacing and the gfs_v17 step (data/global-runs.v1.json and docs/gfs-v17.md).
MESHES = {"global-240km": {"mesh": "x1.10242", "cells": 10242, "dx_km": 240, "dt_s": 1200.0},
          "global-120km": {"mesh": "x1.40962", "cells": 40962, "dx_km": 120, "dt_s": 720.0},
          "global-60km": {"mesh": "x1.163842", "cells": 163842, "dx_km": 60, "dt_s": 360.0},
          "global-30km": {"mesh": "x1.655362", "cells": 655362, "dx_km": 30, "dt_s": 180.0}}
LEVELS = 55
#: Starts this playbook may name; any init-source row works through the same path, these are the global ones whose
#: open data this release has read.  "gefs:N" is GEFS member N.
SOURCE_WORDS = {"gfs": "gfs", "ifs": "ifs", "ecmwf": "ifs", "icon": "icon", "dwd": "icon", "aifs": "aifs",
                "era5": "era5", "gefs": "gefs"}
#: ICON's open-data path keeps only the newest cycles (about a day); an older cycle is refused before any download.
SOURCE_REACH_HOURS = {"icon": 30}


class PlanError(RuntimeError):
    """A question that cannot be planned, with the reason named (a refusal, not a crash)."""


DATA = Path(__file__).resolve().parent.parent / "data" / "hillclimb"


def _data(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def playbook() -> dict:
    return _data("investigate-playbook.v1.json")


def places() -> list[dict]:
    return _data("investigate-places.v1.json")["places"]


def rates() -> dict:
    return _data("investigate-rates.v1.json")


def _search(patterns: Sequence[str], text: str) -> str | None:
    """The words of ``text`` the first matching pattern matched (what a reader is shown), or None."""
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(0)
    return None


# ---------------------------------------------------------------------------------------------------- the question

_NUM = r"(\d+(?:\.\d+)?)"


def parse_lead(text: str, cycle: str | None) -> tuple[float | None, str | None]:
    """The lead a question asks about, in hours, and the words it was read from."""
    t = text.lower()
    for pattern, rule in ((r"\bday\s*" + _NUM, "day N is 24 N hours"),
                          (r"\b" + _NUM + r"[ -]?day\b", "N-day is 24 N hours"),
                          (r"\b(?:hour|lead)\s*" + _NUM, "hour N"),
                          (r"\bf(\d{2,3})\b", "fNNN is hour NNN"),
                          (r"\+\s*" + _NUM + r"\s*h\b", "+N h"),
                          (r"\b" + _NUM + r"\s*(?:h|hr|hrs|hours?)\b(?![a-z])", "N hours")):
        m = re.search(pattern, t)
        if m:
            value = float(m.group(1))
            return (value * 24.0 if rule.startswith(("day", "N-day")) else value), f"'{m.group(0)}' ({rule})"
    if cycle:   # a valid time: "the 18th at 00Z", "18th 00z", "00Z on the 18th"
        m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\s*(?:at\s*)?(\d{2})\s*z\b", t)
        day_hour = (int(m.group(1)), int(m.group(2))) if m else None
        if not m:
            m = re.search(r"\b(\d{2})\s*z\s*(?:on\s*)?(?:the\s*)?(\d{1,2})(?:st|nd|rd|th)\b", t)
            day_hour = (int(m.group(2)), int(m.group(1))) if m else None
        if day_hour:
            start = datetime.strptime(cycle, "%Y-%m-%dT%H")
            day, hour = day_hour
            month_start = start.replace(day=1, hour=0)
            valid = month_start.replace(day=day, hour=hour)
            if valid < start:
                valid = (month_start + timedelta(days=32)).replace(day=day, hour=hour)
            return (valid - start).total_seconds() / 3600.0, f"'{m.group(0)}' (valid time)"
    return None, None


def parse_region(text: str) -> tuple[dict | None, str | None]:
    """A region from the question's words: 'at 52N 30W', or the smallest place it names (a city before its state)."""
    t = text.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*°?\s*([ns])[\s,]+(\d+(?:\.\d+)?)\s*°?\s*([ew])\b", t)
    if m:
        lat = float(m.group(1)) * (1 if m.group(2) == "n" else -1)
        lon = float(m.group(3)) * (1 if m.group(4) == "e" else -1)
        return {"circle": {"lat": lat, "lon": lon, "radius_km": 600.0}}, f"'{m.group(0)}'"
    found = [(m.start(), m.end(), name, place) for place in places() for name in place["names"]
             for m in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", t)]
    # "mexico" inside "new mexico" is not a second place, and "southeast texas" is a part of Texas, not the Southeast.
    found = [f for f in found if not any(g is not f and g[0] <= f[0] and f[1] <= g[1] for g in found)
             and not (f[2] in ("northeast", "southeast") and any(g[0] == f[1] + 1 for g in found))]
    if found:
        _, _, name, p = min(found, key=lambda f: (f[3]["radius_km"], f[0]))
        return {"circle": {"lat": p["lat"], "lon": p["lon"], "radius_km": p["radius_km"]}, "name": name}, \
            f"'{name}' (places table)"
    return None, None


#: Words after "in", "over", "near" ... that are not the name of a place.
_NOT_A_PLACE = frozenset("""
this that these those it its a an the my our your his her their there here which what where when all any some each every both most more
analysis analyses forecast forecasts run runs model models start starts hour hours day days time times night morning evening afternoon week
weekend month season year spring summer autumn fall winter today tomorrow yesterday general advance fact detail order part place places area
areas region regions case cases land water sea ocean seas oceans snow rain rainfall ice ground surface air mountains mountain terrain coast
coastline valley country state city world globe earth north south east west northern southern eastern western central middle center centre
pressure temperature temperatures wind winds depth strength intensity size total amount low lows high highs storm storms cyclone front track
january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday
first last next previous about than then zero one two three four five six twelve half between response comparison error errors truth reality
gfs ifs icon aifs era5 gefs ecmwf dwd ncep noaa utc hpa warm cold dry wet end beginning tropics tropical hemisphere latitude latitudes
""".split())


def unknown_place(text: str) -> str | None:
    """A place the question names that the table does not hold, or None.  Asked only when no known place was found.

    THE BREAKAGE THIS PREVENTS (0.7.13): "why was the storm in Oklahoma too weak?" was planned on whichever low of the globe had
    the largest pressure error, and nothing said the place was not known."""
    named = r"[A-Z][\w'.\-]*[a-z][\w'\-]*"
    before = r"(?:in|near|over|around|across|outside|off|at|hit|of|from|for|to|toward|towards)"
    for m in re.finditer(r"\b" + before + r"\s+(?:the\s+)?(" + named + r"(?:\s+" + named + r")*)", text or ""):
        if not {w.lower() for w in m.group(1).split()} <= _NOT_A_PLACE:
            return m.group(1)
    for m in re.finditer(r"\b(?:in|near|over|around|across|outside)\s+(?:the\s+)?([a-z][a-z'\-]{2,})\b", text or ""):
        if m.group(1) not in _NOT_A_PLACE:
            return m.group(1)
    return None


def refers_back(text: str) -> bool:
    """A question that points at what the conversation was about ("this", "it", "that low", "the same")."""
    return bool(re.search(r"\b(this|that|it|the same|there)\b", text.lower())) or not text.strip()


#: The units a measure's amount is in, first choice first; a distance in km is a mesh or a shift, not an amount.
MEASURE_UNITS = {"low_depth": ("hPa",), "high_strength": ("hPa",), "ps_box": ("hPa",), "rain_box": ("mm",),
                 "rain_centroid_lon": ("km", "deg"), "rain_centroid_lat": ("km", "deg"), "t2m_box": ("K",),
                 "wind10_max": ("m/s", "kt"), "wind10_mean": ("m/s", "kt")}


def parse_amount(text: str, measure: str | None = None) -> dict | None:
    """The amount a question gives ("8 hPa too deep"), in the measure's units when it names one."""
    found = []
    for m in re.finditer(_NUM + r"\s*(hpa|mb|mm|k|°c|c|deg|degrees|km|m/s|kt|kts|%)(?![a-z])", text.lower()):
        unit = {"mb": "hPa", "hpa": "hPa", "k": "K", "°c": "K", "c": "K", "degrees": "deg", "kts": "kt"}.get(
            m.group(2), m.group(2))
        found.append({"value": float(m.group(1)), "unit": unit, "words": m.group(0)})
    if not found:
        return None
    for unit in MEASURE_UNITS.get(measure or "", ()):
        hit = next((a for a in found if a["unit"] == unit), None)
        if hit:
            return hit
    return next((a for a in found if a["unit"] != "km"), None if measure else found[0])


def parse_direction(text: str) -> str | None:
    t = text.lower()
    for pattern, word in ((r"too (deep|much|strong|intense|low)|over-?deepen|deepen\w* .*too", "too_deep"),
                          (r"too (shallow|weak|little|high)|under-?deepen|not deep enough", "too_shallow"),
                          (r"\b(shift|mov|displac)\w*\s+(?:to the\s+)?(east|west|north|south)", None),
                          (r"too (warm|hot)", "too_warm"), (r"too (cold|cool)", "too_cold"),
                          (r"too (wet)|too much (rain|snow|precip)", "too_wet"),
                          (r"too (dry)|too little (rain|snow|precip)", "too_dry")):
        m = re.search(pattern, t)
        if m:
            return word or f"shift_{m.group(2)}"
    return None


def parse_sources(text: str) -> list[str]:
    t = text.lower()
    out = []
    for word, row in SOURCE_WORDS.items():
        if re.search(r"\b" + word + r"\b", t) and row not in out:
            out.append(row)
    return out


#: The clause of a what-if that names its edit: from "if", or from a verb that opens the question, to the question after it.
_EDIT_CLAUSE = re.compile(r"(?:\b(?:what\s+)?if\b|^\s*(?:warm|cool|heat|chill|dry|moisten|raise|lower|increase|decrease|add|remove|take away|"
                          r"insert|shift|move)\b).*?(?=[:;?]|,\s*(?:how|what|does|do|would|will|is|where|when)\b|$)", re.S)


def without_the_edit(text: str) -> str:
    """A what-if's words less the clause that names its edit.  THE BREAKAGE THIS PREVENTS (20 Dec 2026): "what if the sea surface were 2 K
    warmer?" was planned on the 2 m temperature, read from "warmer", which is the edit and not what is asked about."""
    return _EDIT_CLAUSE.sub(" ", text, count=1)


def parse_edits(text: str, region: dict | None) -> list[dict]:
    """The edits a what-if names: 'warm the sea surface 2 K', 'dry the low levels by 30 %', 'remove the low'."""
    t = text.lower()
    where = region or None
    edits: list[dict] = []
    amt = parse_amount(t)
    sign = -1.0 if re.search(r"\b(cool|cold|lower|decrease|chill|reduce)\w*", t) else 1.0
    if re.search(r"\bsst\b|sea[- ]surface|ocean temp", t):
        k = amt["value"] if amt and amt["unit"] == "K" else 1.0
        edits.append({"kind": "sst", "delta_k": sign * k, "region": where})
    elif re.search(r"\b(dry|drier|moisten|moister|vapou?r|humid|moisture)\b", t):
        frac = (amt["value"] / 100.0) if amt and amt["unit"] == "%" else 0.3
        scale = 1.0 - frac if re.search(r"\bdr(y|ier)\b|reduce|lower", t) else 1.0 + frac
        edits.append({"kind": "moisture", "scale": round(scale, 3), "region": where,
                      "layer": {"bottom_hpa": 1000, "top_hpa": 700}})
    elif re.search(r"\b(warm|cool|heat|chill)\w*\b", t):
        k = amt["value"] if amt and amt["unit"] == "K" else 1.0
        edits.append({"kind": "thermal", "delta_t_k": sign * k, "region": where,
                      "layer": {"bottom_hpa": 1000, "top_hpa": 500}})
    if re.search(r"\b(remove|take away|delete)\b.*\b(low|vortex|cyclone|storm)\b", t):
        edits.append({"kind": "vortex", "action": "remove"})
    m = re.search(r"\b(shift|move)\w*\b.*?" + _NUM + r"\s*km\s*(east|west|north|south)", t)
    if m:
        km = float(m.group(2))
        east = {"east": km, "west": -km}.get(m.group(3), 0.0)
        north = {"north": km, "south": -km}.get(m.group(3), 0.0)
        edits.append({"kind": "shift", "east_km": east, "north_km": north, "region": where})
    return edits


def parse_question(text: str, fields: Mapping[str, Any] | None = None, case: Mapping[str, Any] | None = None) -> dict:
    """A question as data.  ``fields`` (from an agent, the site or a flag) win over what the words say; every value
    read from the words is listed in ``parsed`` with the words it came from, so a supervisor sees what was assumed."""
    fields = dict(fields or {})
    case = dict(case or {})
    book = playbook()
    q: dict[str, Any] = {"schema": QUESTION_SCHEMA, "text": text or "", "parsed": [], "assumed": [], "fields": fields}
    t = (text or "").lower()

    # outside the templates: said, with the nearest template offered
    for row in book["outside"]["rows"]:
        hit = _search(row["patterns"], t)
        if hit and "kind" not in fields and "template" not in fields:
            q["outside"] = {"why": row["why"], "nearest": row["nearest"], "words": hit}
    # kind
    if fields.get("template"):
        kinds = {k["template"]: k["id"] for k in book["kinds"]}
        q["template"] = fields["template"]
        q["kind"] = fields.get("kind") or kinds.get(fields["template"], fields["template"])
        q["parsed"].append({"field": "template", "from": "given"})
    elif fields.get("kind"):
        row = next((k for k in book["kinds"] if k["id"] == fields["kind"]), None)
        if row is None:
            raise PlanError(f"kind {fields['kind']!r} is not in the playbook ({', '.join(k['id'] for k in book['kinds'])})")
        q["kind"], q["template"] = row["id"], row["template"]
        q["parsed"].append({"field": "kind", "from": "given"})
    else:
        for row in book["kinds"]:
            hit = _search(row["patterns"], t)
            if hit:
                q["kind"], q["template"] = row["id"], row["template"]
                q["parsed"].append({"field": "kind", "value": row["id"], "from": f"the words '{hit}'"})
                break
        else:
            q["kind"], q["template"] = "forecast", "forecast"
            q["assumed"].append("no kind of question was recognised; a forecast and its measure are shown")
    if not fields.get("measure") and q["template"] != "whatif":
        for row in book["unmeasured"]["rows"]:
            hit = _search(row["patterns"], t)
            if hit:
                q["unmeasured"] = {"asks": row["asks"], "words": hit}
                break
    if q.get("outside"):
        q["template"] = q["outside"]["nearest"]
        q["kind"] = next((k["id"] for k in book["kinds"] if k["template"] == q["template"]), q["template"])

    # the case
    q["cycle"] = fields.get("cycle") or case.get("cycle")
    if not q["cycle"]:
        m = re.search(r"(\d{4}-\d{2}-\d{2})[ t_]?(\d{2})\s*z?", t)
        if m:
            q["cycle"] = f"{m.group(1)}T{m.group(2)}"
            q["parsed"].append({"field": "cycle", "value": q["cycle"], "from": f"'{m.group(0)}'"})
    q["source"] = fields.get("source") or case.get("source") or DEFAULT_CASE["source"]
    if fields.get("mesh") or case.get("mesh"):       # else the plan takes the finest its card holds (case_mesh_for)
        q["mesh"] = fields.get("mesh") or case.get("mesh")
    mentioned = parse_sources(t)
    if fields.get("other_sources") is not None:
        q["other_sources"] = list(fields["other_sources"])
    elif mentioned and q["template"] in ("starts", "spread", "forecast"):
        others = [s for s in mentioned if s != q["source"]]
        if q["template"] == "forecast" and mentioned:
            q["source"] = mentioned[0]
            others = []
        if others:
            q["other_sources"] = others
            q["parsed"].append({"field": "other_sources", "value": others, "from": "the centres the question names"})

    # lead
    if fields.get("lead_h") is not None:
        q["lead_h"] = float(fields["lead_h"])
    else:
        lead, words = parse_lead(t, q.get("cycle"))
        if lead is not None:
            q["lead_h"] = lead
            q["parsed"].append({"field": "lead_h", "value": lead, "from": words})
        else:
            q["lead_h"] = float(case.get("hours") or 72.0)
            q["assumed"].append(f"no lead in the question: hour {q['lead_h']:g} (the session's run length)")

    # measure
    rules = book["measures"]["rules"]
    if fields.get("measure"):
        q["measure"] = {"kind": fields["measure"]}
    elif q["template"] == "bias" and re.search(r"\b(t850|850\s*(?:hpa|mb)\s+temp\w*|temp\w* at 850\s*(?:hpa|mb))\b", t):
        q["measure"] = {"kind": "t850"}
        q["parsed"].append({"field": "measure", "value": "t850", "from": "850 hPa temperature"})
    else:
        asked = without_the_edit(t) if q["template"] == "whatif" else t
        for rule in rules:
            hit = _search(rule["patterns"], asked)
            if hit:
                q["measure"] = {"kind": rule["kind"], "feature": rule["feature"]}
                q["parsed"].append({"field": "measure", "value": rule["kind"], "from": f"the words '{hit}'"})
                break
        else:
            q["measure"] = {"kind": "low_depth", "feature": "low"}
            q["assumed"].append("no field named: the central pressure of the low with the largest error")
    q["measure"]["direction"] = fields.get("direction") or parse_direction(t)
    amount = parse_amount(t, q["measure"]["kind"]) if fields.get("amount") is None else fields["amount"]
    if amount:
        q["measure"]["amount"] = amount

    # region
    if fields.get("at"):
        lat, lon = (float(v) for v in str(fields["at"]).split(","))
        q["region"] = {"circle": {"lat": lat, "lon": lon, "radius_km": float(fields.get("radius_km", 600.0))}}
    elif fields.get("box"):
        s, n, w, e = (float(v) for v in str(fields["box"]).split(","))
        q["region"] = {"box": {"south": s, "north": n, "west": w, "east": e}}
    elif fields.get("region"):
        q["region"] = fields["region"]
    else:
        region, words = parse_region(t)
        if not region and unknown_place(text) is not None:
            q["unknown_place"] = unknown_place(text)
        if q["template"] == "bias" and not region:
            for name, bounds in (("northern hemisphere", (20, 90)), ("southern hemisphere", (-90, -20))):
                if name in t:
                    region = {"box": {"south": bounds[0], "north": bounds[1], "west": -180, "east": 180}}
                    words = name + " (benchmark extratropics)"
                    break
        if region:
            q["region"] = region
            q["parsed"].append({"field": "region", "value": region, "from": words})
        elif re.search(r"\b(this|that|the) (low|storm|cyclone|system|high)\b", t) or \
                q["measure"]["kind"] in ("low_depth", "high_strength"):
            q["region"] = {"auto": "worst_low"}       # of the question's own feature: a question about a high takes a high
            it = "high" if q["measure"]["kind"] == "high_strength" else "low"
            if re.search(rf"\b(deepest|strongest|lowest|highest)\b[^.?!]{{0,24}}\b{it}\b", t, re.I):   # the question says which one
                q["region"] = {"auto": "deepest"}
                q["assumed"].append(f"the {it} is not placed: the plan takes the {'strongest' if it == 'high' else 'deepest'} {it} of the forecast "
                                    "at the lead, as asked (a supervisor may name another with --at LAT,LON)")
            else:
                q["assumed"].append(f"the {it} is not placed: the plan takes the {it} whose {'strength' if it == 'high' else 'depth'} at the lead differs "
                                    "most from the analysis (a supervisor may name another with --at LAT,LON)")
        else:
            q["missing"] = ["region"]
    if q["template"] == "whatif":
        q["edits"] = fields.get("edits") or parse_edits(t, q.get("region") if "auto" not in (q.get("region") or {}) else None)
        if not q["edits"]:
            q.setdefault("missing", []).append("edits")
    q["products"] = bool(fields.get("products"))
    q["full_check"] = bool(fields.get("full_check"))
    if q["template"] == "zoom":
        m = re.search(r"\b(\d{1,2})\s*km\b", t)
        q["fine_km"] = float(fields.get("fine_km") or (m.group(1) if m and q["template"] == "zoom" else 15))
    return q


# ---------------------------------------------------------------------------------------------------- the card

def card_class(total_mib: int | None) -> str:
    if total_mib is None:
        return "none"
    for name, floor in (("96gb", 90_000), ("80gb", 76_000), ("48gb", 44_000), ("32gb", 30_000), ("24gb", 22_000)):
        if total_mib >= floor:
            return name
    return "small"


def card_in_hand(index: int | None = None) -> dict:
    """The card class this machine has (total memory read with nvidia-smi); no card is {"class": "none"}.
    The card's model is not written into plans or reports: a class is what a reader is told."""
    import shutil
    import subprocess
    if not shutil.which("nvidia-smi"):
        return {"class": "none", "total_mib": None}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout.split()
        totals = [int(float(v)) for v in out]
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"class": "none", "total_mib": None}
    pick = totals[index or 0] if totals else None
    return {"class": card_class(pick), "total_mib": pick, "cards": len(totals), "host_total_mib": host_in_hand_mib()}


def host_in_hand_mib() -> int | None:
    """This machine's whole host memory (MiB), or the limit of the control group this process is in when that is less."""
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        total = next(int(line.split()[1]) // 1024 for line in lines if line.startswith("MemTotal:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    try:
        own = next(line[3:].strip("/ ") for line in Path("/proc/self/cgroup").read_text().splitlines()
                   if line.startswith("0::"))
    except (OSError, StopIteration):
        return total
    top = Path("/sys/fs/cgroup")
    group = top / own
    while True:
        try:
            limit = (group / "memory.max").read_text().strip()
        except OSError:
            limit = "max"
        if limit.isdigit():
            total = min(total, int(limit) >> 20)
        if group == top or top not in group.parents:
            return total
        group = group.parent


def card_for_class(name: str) -> dict:
    total = {"24gb": 24_564, "32gb": 32_607, "48gb": 46_068, "80gb": 81_559, "96gb": 97_887}.get(name)
    if total is None:
        raise PlanError(f"card class {name!r} is not one of 24gb, 32gb, 48gb, 80gb, 96gb")
    return {"class": name, "total_mib": total, "cards": 1, "assumed": True}


def gradient_price_mib(row: str, chunk: int, *, damped: bool = False) -> int:
    """The gfs_v17 derivative door's own card price for a global row with host offload and the physics in chunks of ``chunk`` columns
    (woof.hex.ad.gfs_v17_door).  ``damped``: the price of the engine's damped reverse (STAB_MEMORY_FACTOR)."""
    from ..ad import gfs_v17_door as G
    cells = MESHES[row]["cells"]
    return int(G.need_card_mib(cells, 3 * cells - 6, LEVELS, chunk, offload=True, reverse=True,
                               stab=G.STAB_MEMORY_FACTOR if damped else 1.0))


def gradient_host_mib(row: str, window_h: float, *, offload: bool, price_mib: int, card_total_mib: int | None,
                      door: str = "sensitivity") -> int:
    """Host memory (MiB) the gradient's window needs on this row and memory route, from the derivative door's price."""
    from .investigate_steps import adjoint_host_mib, lease_card_mib
    m = MESHES[row]
    return adjoint_host_mib(m["cells"], int(round(window_h * 3600.0 / m["dt_s"])), offload=offload, door=door,
                            card_mib=lease_card_mib(price_mib, card_total_mib))


#: The finest mesh a question's gradient is taken on, on every card.  A 60 km window of 3 h has never finished: by the
#: one recorded rate it takes over 7 h, and it needs about 330,000 MiB of host memory.  It is offered when one has
#: finished a real question.
GRADIENT_FINEST_KM = 120


def forecast_rows() -> set[str]:
    """The rows `woof hex global` has.  THE BREAKAGE THIS PREVENTS (20 Dec 2026): a rain question, and any on a 24 GB card, took its
    gradient on global-240km, which the command refuses, so it stopped at the gradient's own forecast after the case's had run."""
    from ..global_door import load_table
    return {row["id"] for row in load_table()["rows"]}


def forecast_need(steps: Sequence[Mapping[str, Any]]) -> tuple[int, str]:
    """The most free card memory (MiB) a forecast of these steps asks for, and its row; (0, "") when none runs on a card."""
    from .investigate_steps import FORECAST_MIB
    return max(((FORECAST_MIB[s["row"]], s["row"]) for s in steps if s.get("card") and not s.get("cached") and s.get("row") in FORECAST_MIB
                and s["kind"] not in ("sensitivity", "param_grad", "maps")), default=(0, ""))


#: The forecasts a question may be asked of, finest first.
CASE_MESHES = ("global-60km", "global-120km")


def case_mesh_for(card: Mapping[str, Any]) -> tuple[str, str]:
    """The row of a question that names none: the finest of CASE_MESHES whose forecast this card holds, and the words that say so when it is
    not the first.  THE BREAKAGE THIS PREVENTS (20 Dec 2026): every question on a 24 GB card was refused, because the plan always took the
    60 km forecast, while the card holds the 120 km one."""
    from .investigate_steps import FORECAST_MIB
    free = int(card["total_mib"]) - 700 if card.get("total_mib") else None
    for row in CASE_MESHES:
        if free is None or FORECAST_MIB[row] <= free:
            return row, "" if row == CASE_MESHES[0] else (
                f"the forecast is taken at {MESHES[row]['dx_km']:g} km: this card has {free:,} MiB for it, and the "
                f"{MESHES[CASE_MESHES[0]]['dx_km']:g} km one asks for {FORECAST_MIB[CASE_MESHES[0]]:,}")
    return row, ""               # none fits: refuse_a_forecast_too_large names the smallest


def refuse_a_forecast_too_large(steps: Sequence[Mapping[str, Any]], card: Mapping[str, Any]) -> None:
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a 24 GB card was planned the 60 km forecast, which asks for a 32 GB card."""
    need, row = forecast_need(steps)
    free = int(card.get("total_mib") or 0) - 700
    if card.get("total_mib") and need > free:
        raise PlanError(f"the {row} forecast asks for {need:,} MiB of card memory and this card has {free:,} MiB for it. Nothing was run")


def gradient_mesh_for(card_total_mib: int | None, case_mesh: str = "global-60km", *, window_h: float | None = None,
                      host_total_mib: int | None = None, door: str = "sensitivity", damped: bool = False,
                      metric: str | None = None) -> dict:
    """Where the gfs_v17 gradient is taken on this machine: the 120 km global row (GRADIENT_FINEST_KM) when a window this long was
    run there for this quantity in this much card memory (gfs_v17_door.WINDOWS_RUN) and its host memory fits, else the next
    coarser row where that holds.  Coarser than the case, it is labelled a coarse-mesh gradient (direction only): never refused silently, and a
    120 km number is never called a 60 km gradient.
    THE BREAKAGE THE HOST RULE PREVENTS: a window that does not fit the machine's host memory ran its forecasts first,
    and the door then refused the window (found 19 Dec 2026 by planning for a 96 GB card)."""
    order = [r for r in ("global-30km", "global-60km", "global-120km", "global-240km") if r in forecast_rows()
             and MESHES[r]["dx_km"] >= max(MESHES[case_mesh]["dx_km"], GRADIENT_FINEST_KM)]
    from ..ad import gfs_v17_door as G
    tried, free = [], None if card_total_mib is None else int(card_total_mib) - 700
    for row in order:
        facts = {"cells": MESHES[row]["cells"], "card_mib": free, "metric": metric}
        run = G.window_run(door, window_h or 0.0, **facts)
        if run is None:
            tried.append({"row": row, "not_run": G.longest_said(door, **facts), "longest": getattr(G.longest_run(door, **facts), "hours", 0.0)})
            continue
        try:
            price = max(gradient_price_mib(row, run.chunk, damped=damped), run.card_mib)
        except Exception as error:   # the door's price could not be read: say so, do not guess
            raise PlanError(f"the gfs_v17 derivative price could not be read ({error})") from None
        host = None if window_h is None else gradient_host_mib(row, window_h, offload=True, price_mib=price,
                                                               card_total_mib=card_total_mib, door=door)
        tried.append({"row": row, "price_mib": price, "host_mib": host})
        if host is not None and host_total_mib is not None and host > host_total_mib:
            continue
        native = row == case_mesh
        return {"row": row, "mesh": MESHES[row]["mesh"], "price_mib": price, "offload": True, "offload_price_mib": price,
                "host_mib": host, "chunk_cols": run.chunk, "run": run.words, "native": native,
                "label": "the case's own mesh" if native else "coarse-mesh gradient, direction only", "tried": tried}
    if not any("price_mib" in t for t in tried):
        longest = max((t["longest"] for t in tried), default=0.0)
        ran = sorted({m for r in G.WINDOWS_RUN if r.door == door for m in r.metrics or ()} - {"theta_m"})
        raise PlanError(f"a gradient window of {window_h or 0:g} h is not run: " + "; ".join(f"{t['row']}: {t['not_run']}" for t in tried)
                        + (f". Plan again with --set window_h={longest:g}" if longest and abs(longest * 2 - round(longest * 2)) < 1e-9 else
                           f". A gradient was run for {', '.join(ran)} (docs/hillclimb-investigate.md). Asking whether another start would have "
                           "caught it takes no gradient" if ran else ""))
    tried = [t for t in tried if "price_mib" in t]
    said = ", ".join("%s %s MiB" % (t["row"], format(t["price_mib"], ","))
                     + (" and %s MiB of host memory" % format(t["host_mib"], ",") if t.get("host_mib") else "")
                     for t in tried)
    machine = f"a card of {card_total_mib:,} MiB" if card_total_mib is not None else "this machine"
    machine += f" beside {host_total_mib:,} MiB of host memory" if host_total_mib is not None else ""
    raise PlanError(f"no global row's gfs_v17 gradient fits {machine} ({said})")


def gradient_is_of(kind: str, case_mesh: str = "global-60km", chooses: str = "where the edits go") -> dict:
    """What a question's gradient is taken of, and, where that is not what the question asks about, the sentence its plan and its
    report say beside the gradient ("" for a question of pressure).
    THE BREAKAGE THIS PREVENTS (20 Dec 2026): a rain question's gradient is of the water vapour, and the plan called it "the qv
    measure" and the report "mean surface pressure": a reader could take it as a gradient of the rain."""
    from . import investigate_measure as M
    metric = playbook()["measures"]["adjoint_metric"].get(kind, "ps")
    of = {"ps": "mean surface pressure", "qv": "mean water vapour in model levels 1 to 15",
          "theta": "mean potential temperature in model levels 1 to 5"}[metric]
    if kind not in M.SHORT:
        return {"metric": metric, "of": of, "words": ""}
    what = M.SHORT[kind]
    return {"metric": metric, "of": of, "words": f"the gradient is of the {of} within 600 km of the place, not of the {what}: it only chooses "
            f"{chooses}, and the {what} itself is measured in the {MESHES[case_mesh]['dx_km']:g} km forecasts"}


def own_test(test: Mapping[str, Any], kind: str) -> dict:
    """The sensitivity template's stated test for a question whose gradient is of another quantity: the question's own measure
    decides, and the gradient gives no sign for it."""
    from . import investigate_measure as M
    if test.get("rule") != "targeted_vs_decoy" or kind not in M.SHORT:
        return dict(test)
    what, of = M.SHORT[kind], gradient_is_of(kind)["of"]
    return {**test, "judged_by": kind,
            "idea": f"the state at the place the gradient chooses, at the window's start, drives the {what} at the lead",
            "confirm": f"The gradient is of the {of}, not of the {what}, so it chooses the place and does not say which way the {what} goes. "
                       f"Confirmed if warming there and cooling there move the {what} in opposite directions in the forecasts, and the change "
                       f"moves it at least {float(test.get('min_ratio', 3.0)):g} times as much as the same change placed where the gradient is near zero.",
            "reject": f"Rejected if warming and cooling move the {what} the same way, or either leaves it as it is, or the decoy moves it by more "
                      f"than 1/{float(test.get('min_ratio', 3.0)):g} of the targeted change."}


def _host_words(grad: Mapping[str, Any]) -> str:
    """What the gradient's window needs of the host, and a finer mesh it was kept from by host memory."""
    if not grad.get("host_mib"):
        return ""
    gib = lambda mib: f"{math.ceil(mib / 1024.0):,} GiB"
    text = f"; it needs about {gib(grad['host_mib'])} of free host memory"
    for row in grad.get("tried", []):
        if row["row"] != grad["row"] and row.get("host_mib"):
            text += f" ({row['row']} would need {gib(row['host_mib'])}, more than this machine has)"
        elif row.get("not_run"):
            text += f"; not on {row['row']}: {row['not_run']}"
    return text


# ---------------------------------------------------------------------------------------------------- costs

def rate(stage: str, *, mesh: str | None = None, card: str | None = None, source: str | None = None,
         measured: Sequence[Mapping[str, Any]] = ()) -> dict:
    """The rate row for a stage: a measurement from this session first, else the table's row for this card class,
    else the table's row for any class (marked projected)."""
    def fits(row):
        return (row.get("stage") == stage and row.get("mesh", mesh) in (mesh, "*") and
                row.get("source", source) in (source, "*"))
    for row in reversed(list(measured)):
        if fits(row) and row.get("card_class", card) == card:
            return {**row, "from": "this session's own measurement"}
    table = rates()["rows"]
    for row in table:
        if fits(row) and row.get("card_class", card) == card:
            return {**row, "from": row.get("measured") or row.get("projected") or "table"}
    for row in table:
        if fits(row):
            return {**row, "from": f"projected from the {row.get('card_class', 'any')} class row "
                                   f"({row.get('measured') or row.get('projected')})", "projected": True}
    return {"stage": stage, "seconds": 60.0, "from": "no rate row: a placeholder minute", "projected": True}


def quote_step(step: Mapping[str, Any], card: str, measured: Sequence[Mapping[str, Any]] = ()) -> dict:
    kind = step["kind"]
    mesh = step.get("row")
    if kind in ("base", "gradient_run", "restart_members", "zoom_run", "recipe_trial"):
        stage = {"zoom_run": "zoom", "restart_members": "restart_member"}.get(kind, "forecast")
        if stage == "forecast" and step.get("background") and not step.get("background_hours"):
            stage = "forecast_state"   # a state file every frame and a checkpoint: measured apart (much slower)
        r = rate(stage, mesh=mesh, card=card, measured=measured)
        hours = float(step.get("hours") or 0)
        count = int(step.get("count", 1))
        card_s = count * (float(r.get("startup_s", 60.0)) + hours * float(r.get("s_per_hour", 10.0)))
        cpu_s = 0.0
        if kind in ("base", "gradient_run", "zoom_run") and not step.get("cached"):
            ri = rate("init", mesh=mesh, source=step.get("source"), measured=measured)
            cpu_s += float(ri.get("seconds", 60.0))
        if step.get("products") and not step.get("cached"):
            rp = rate("products", mesh=mesh, measured=measured)
            cpu_s += float(rp.get("s_per_frame", 5.0)) * (hours * 60.0 / float(step.get("history_every_minutes", 180)) + 1)
        if step.get("cached"):
            card_s = 0.0
        return {"card_s": round(card_s), "cpu_s": round(cpu_s), "rate": r}
    if kind in ("sensitivity", "param_grad"):
        r = rate(kind, mesh=mesh, card=card, measured=measured)
        steps = int(step.get("steps", 2))
        # the door's own check runs the window forward again, check_runs times.  THE BREAKAGE THIS PREVENTS: the quote
        # left the check out, so a 15-step gradient was quoted 58 min where its check alone takes hours, and ask's default
        # budget, twice the quote, would have ended the question inside it (19 Dec)
        runs = r.get("full_check_runs") if step.get("check") == "full" else None
        if runs is None:                      # a damped gradient's check asks one question of two, in fewer runs
            runs = r.get("damped_check_runs") if step.get("damped") else None
        runs = float(r.get("check_runs", 0) if runs is None else runs)
        check_s = steps * runs * float(r.get("check_s_per_step", 0.0))
        gradient_s = float(r.get("startup_s", 300.0)) + steps * float(r.get("s_per_step", 60.0))
        return {"card_s": round(gradient_s + check_s), "cpu_s": 0, "rate": r, "check_s": round(check_s)}
    if kind == "truth":
        rain = step.get("source") == "mrms"
        r = rate("rain_truth", measured=measured) if rain else rate("init", mesh=mesh, source=step.get("source"), measured=measured)
        return {"card_s": 0, "cpu_s": 0 if step.get("cached") else round(float(r.get("seconds", 60.0))), "rate": r}
    if kind == "edit_set":
        from .edit_spec import NOISE_AUTO_MEMBERS
        r = rate("forecast", mesh=mesh, card=card, measured=measured)
        members = len(step.get("members", []))
        # The control, each member, and hillclimb edit's noise twin, which it runs beside two or more members.
        n = 1 + members + (1 if members >= NOISE_AUTO_MEMBERS else 0)
        return {"card_s": round(n * (float(r.get("startup_s", 60.0)) + float(step["hours"]) * float(r.get("s_per_hour", 10.0)))),
                "cpu_s": 30 * n, "rate": r}
    r = rate(kind, measured=measured)
    return {"card_s": 0, "cpu_s": round(float(r.get("seconds", 20.0))), "rate": r}


# ---------------------------------------------------------------------------------------------------- the plan

def _fmt(value, values: Mapping[str, Any]):
    if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
        return values[value[1:-1]]
    return value


def check_no_future_data(plan: Mapping[str, Any]) -> dict:
    """Every input a forecast starts from is valid at or before the case's start (``cycle``); an analysis valid
    later is used only as truth.  THE BREAKAGE THIS PREVENTS: a "would another start have caught it" experiment that
    started from a later analysis would know the answer it is asked to find."""
    start = datetime.strptime(plan["case"]["cycle"], "%Y-%m-%dT%H")
    rows, bad = [], []
    for step in plan["steps"]:
        if step["kind"] in ("base", "gradient_run", "zoom_run", "edit_set", "recipe_trial"):
            valid = datetime.strptime(step["cycle"], "%Y-%m-%dT%H") + timedelta(hours=float(step.get("lead_hours", 0)))
            row = {"step": step["id"], "input": f"{step.get('source')} start valid {valid:%Y-%m-%d %HZ}", "role": "start"}
            if valid > start:
                bad.append(row)
            rows.append(row)
        elif step["kind"] == "truth":
            from . import investigate_rain as RAIN
            what = f"{RAIN.WORDS}, {step['hours']:g} h to {step['cycle']}" if step["source"] == RAIN.SOURCE else f"{step['source']} analysis valid {step['cycle']}"
            rows.append({"step": step["id"], "input": what,
                         "role": "truth only: read after the forecast, never an input to one"})
        elif step["kind"] in ("midrun_start", "restart_members"):
            rows.append({"step": step["id"], "input": "the run's own state at the window's start", "role": "start"})
    return {"ok": not bad, "rule": "every forecast input is valid at or before the case's start; later analyses are "
                                   "truth only", "inputs": rows, "breaches": bad}


def refuse_a_window_not_shown(window_h: float, door: str) -> None:
    """A gradient window longer than any the door was run for is refused while planning, before any forecast is run for it: the door
    would refuse it once they are (gfs_v17_door.set_window_rule).  What this card takes is gradient_mesh_for's to say."""
    from ..ad import gfs_v17_door as G
    longest = G.LONGEST_SHOWN[door][0]
    if window_h > longest + 1e-9:
        raise PlanError(f"a gradient window of {window_h:g} h is not run: {G.longest_said(door)}."
                        + (f" Plan again with --set window_h={longest:g}" if longest else ""))


def is_offered(kind: str, measure: str) -> bool:
    """Whether this release plans this kind of question about this measure (the playbook's ``offered`` table)."""
    return measure in playbook()["offered"]["kinds"].get(kind, ())


def offer_words() -> str:
    """What can be asked, in one line: the help text, the agent tools and the changelog say it in these words."""
    offered = playbook()["offered"]
    return "; ".join(f"{offered['asks'][kind]} ({', '.join(offered['words'][m] for m in measures)})" for kind, measures in offered["kinds"].items())


def not_run_words(row: Mapping[str, Any]) -> tuple[str, str]:
    """(why a question of this row is not planned, a command that works; "" where there is none)."""
    return row.get("why") or playbook()["not_run"]["why"], row.get("instead", "")


def refuse_a_question_not_run(q: Mapping[str, Any]) -> None:
    """A question is planned when one like it has run from start to finish and its report answered it; any other is refused by name, before any card time.
    THE BREAKAGE THIS PREVENTS (20 Dec 2026): five of the eight kinds had only been planned in tests, and a rain question, the first of a
    kind that had not been run, was judged by the surface pressure."""
    book = playbook()
    kind = next((k["id"] for k in book["kinds"] if k["template"] == q["template"]), q.get("kind"))
    measure = q["measure"]["kind"]
    if is_offered(kind, measure):
        return
    row = next((r for r in book["not_run"]["rows"] if kind in r.get("kinds", [kind]) and measure in r.get("measures", [measure])),
               {"asks": f"a question of kind {kind} about {measure}"})            # a pair only --kind or --measure can name
    why, instead = not_run_words(row)
    said = f"{q['outside']['why']}. " if q.get("outside") else ""
    if any("no kind of question was recognised" in a for a in q.get("assumed", [])):
        said += "No kind of question was recognised in the words, so a forecast was taken. "
    raise PlanError(f"{said}Not planned: {row['asks']}; {why}. " + (f"{instead}. " if instead else "")
                    + f"What can be asked: {offer_words()} (`woof hex hillclimb investigate templates`)")


def refuse_a_question_it_would_misread(q: Mapping[str, Any]) -> None:
    """A question about something no measure describes, or about a place the table does not hold, is refused by name: planned anyway it
    would answer another question."""
    if q.get("unmeasured"):
        row = q["unmeasured"]
        raise PlanError(f"Not planned: this asks about {row['asks']} ('{row['words']}'), and no measure of this release describes that. "
                        f"What can be asked: {offer_words()}. To ask one of those of the same case, word the question so or give --measure")
    if q.get("unknown_place"):
        raise PlanError(f"Not planned: '{q['unknown_place']}' is not in the table of places. Give the point with --at LAT,LON "
                        "(--radius-km N sets how far around it to look, 600 when left out), or name the state, country or sea it is in")


def judged_by_rain(q: Mapping[str, Any]) -> bool:
    """Whether the rain that fell, not an analysis, is this question's truth: a comparison of starts about an amount of rain."""
    return q["template"] == "starts" and q["measure"]["kind"] == "rain_box"


def refuse_a_rain_not_known(q: Mapping[str, Any], case: Mapping[str, Any]) -> None:
    """A question judged by the rain that fell is refused where no radar mosaic is read, or before its last hour's rain is out.
    THE BREAKAGE THIS PREVENTS: forecasts run for a question whose truth step then finds nothing to judge them by."""
    from . import investigate_rain as RAIN
    from .investigate import default_cycle
    why = RAIN.outside(q.get("region") or {})
    if why:
        raise PlanError(f"whether another start would have caught this rain is judged by the rain that fell: {why}. Nothing has run.")
    now, lead = _utc(), float(case["lead_h"])
    if lead < 1 or lead != int(lead):
        raise PlanError(f"the rain that fell is read in whole hours, and this question ends at hour {lead:g}. Nothing has run.")
    newest = default_cycle("start", lead, now, truth_h=RAIN.POSTED_H)
    if datetime.strptime(case["cycle"], "%Y-%m-%dT%H") > datetime.strptime(newest, "%Y-%m-%dT%H"):
        ahead = datetime.strptime(case["valid"], "%Y-%m-%dT%H") > now
        raise PlanError(f"this question is judged by the rain that fell by the hour it ends at, {case['valid']}Z, which "
                        f"{'is still ahead' if ahead else 'is not all out yet'}. Nothing has run. Take an earlier start: --cycle {newest} is the "
                        f"newest whose rain to hour {lead:g} is known.")


def refuse_an_hour_not_analysed(template: Mapping[str, Any], case: Mapping[str, Any]) -> None:
    """A question judged by the analysis of its last hour is refused while that analysis is not out (the clock of the default cycle,
    :func:`investigate.default_cycle`). A question whose analysis is optional (a forecast) runs, and says that nothing was compared.
    THE BREAKAGE THIS PREVENTS: with a --cycle whose last hour is still ahead, "what caused this" and "would another start have caught
    it" ran their forecasts and then failed at the analysis step."""
    if not any(s.get("kind") == "truth" and not s.get("optional") for s in template["steps"]):
        return
    from .investigate import default_cycle
    now = _utc()
    newest = default_cycle("cause", float(case["lead_h"]), now)      # "cause": a question about an error, whose hour has to be past
    if datetime.strptime(case["cycle"], "%Y-%m-%dT%H") <= datetime.strptime(newest, "%Y-%m-%dT%H"):
        return
    ahead = datetime.strptime(case["valid"], "%Y-%m-%dT%H") > now
    raise PlanError(f"this question is judged by the analysis of the hour it ends at, {case['valid']}Z, which "
                    f"{'is still ahead' if ahead else 'has not been posted yet'}. Nothing has run. Either take an earlier start: --cycle {newest} is the "
                    f"newest whose hour {case['lead_h']:g} has been analysed. Or ask for the forecast alone: \"how deep is the low near LAT LON at "
                    f"{case['lead_h']:g} h?\" runs from {case['cycle']}Z now and compares nothing.")


def make_plan(question: Mapping[str, Any], *, session: Any = None, card: Mapping[str, Any] | None = None,
              hex_command: Sequence[str] = ("woof hex",), overrides: Mapping[str, Any] | None = None) -> dict:
    """The plan for one question: steps (each with its exact command where it is one), its quote, its stated test,
    the inputs and their valid times, cheaper alternatives, the follow-up rule.  Status "proposed"."""
    book = playbook()
    q = dict(question)
    template_id = q["template"]
    template = book["templates"].get(template_id)
    if template is None:
        raise PlanError(f"template {template_id!r} is not in the playbook")
    card = dict(card or card_in_hand())
    values: dict[str, Any] = dict(template.get("defaults", {}))
    values.update(overrides or {})
    cycle = q.get("cycle")
    if not cycle:
        raise PlanError("no cycle: give --cycle YYYY-MM-DDTHH (or ask inside a session whose case names one)")
    lead = float(q.get("lead_h") or 72.0)
    window = float(values.get("window_h", 3.0))
    door = "param-grad" if any(s.get("kind") == "param_grad" for s in template["steps"]) else "sensitivity"
    if any(s.get("kind") in ("sensitivity", "param_grad") for s in template["steps"]):
        refuse_a_window_not_shown(window, door)
    values.update({"source": q.get("source", "gfs"), "lead_h": lead, "hours": lead,
                   "window_h": window, "window_start_h": max(0.0, lead - window)})
    if q.get("other_sources") is not None:
        values["other_sources"] = q["other_sources"]
    hist = int(DEFAULT_CASE["history_every_minutes"])
    # a lead or window start that is not on the history cadence moves the cadence down to a divisor of both
    for minutes in (180, 60, 30):
        if all(abs((h * 60.0) / minutes - round((h * 60.0) / minutes)) < 1e-9 for h in (lead, values["window_start_h"])):
            hist = minutes
            break
    mesh, coarser = (q["mesh"], "") if q.get("mesh") else case_mesh_for(card)
    if coarser and coarser not in q.get("assumed", []):       # an edited plan is made again from the same question
        q["assumed"] = [*q.get("assumed", []), coarser]
    dx = f"{MESHES[mesh]['dx_km']:g} km"
    case = {"mesh": mesh, "cycle": cycle, "source": values["source"],
            "suite": DEFAULT_CASE["suite"], "lead_h": lead, "history_every_minutes": hist,
            "valid": (datetime.strptime(cycle, "%Y-%m-%dT%H") + timedelta(hours=lead)).strftime("%Y-%m-%dT%H")}
    by_rain = judged_by_rain(q)
    if by_rain:
        refuse_a_rain_not_known(q, case)
    else:
        refuse_an_hour_not_analysed(template, case)
    if any(s.get("kind") == "gradient_run" for s in template["steps"]):      # before the window's own refusal, which names a shorter window
        refuse_a_forecast_too_large([{"kind": "base", "row": case["mesh"], "card": True}], card)
    reach = SOURCE_REACH_HOURS.get(case["source"])
    steps: list[dict] = []
    n = 0

    def add(step: dict) -> dict:
        nonlocal n
        n += 1
        step = {"id": f"s{n}", **step}
        steps.append(step)
        return step

    if by_rain:          # before the forecasts, so a gap in the radars' rain stops the question before any card time
        from . import investigate_rain as RAIN
        hours = min(24.0, lead)
        add({"kind": "truth", "row": case["mesh"], "source": RAIN.SOURCE, "cycle": case["valid"], "hours": hours, "region": q["region"], "card": False,
             "about": f"the {hours:g} h of {RAIN.WORDS} to the lead, averaged over the mesh's cells: truth only"})

    grad = None
    for spec in template["steps"]:
        kind = spec["kind"]
        if kind == "truth" and by_rain:
            continue
        if kind == "base":
            sources = values.get(spec["each"], []) if spec.get("each") else [_fmt(spec.get("source", "{source}"), values)]
            for src in sources:
                member = None
                if ":" in str(src):
                    src, member = str(src).split(":", 1)
                if src in SOURCE_REACH_HOURS:
                    age = (_utc() - datetime.strptime(cycle, "%Y-%m-%dT%H")).total_seconds() / 3600.0
                    if age > SOURCE_REACH_HOURS[src]:
                        q.setdefault("refused_sources", []).append(
                            {"source": src, "why": f"{src}'s open data keeps about {SOURCE_REACH_HOURS[src]} h of "
                                                   f"cycles; {cycle} is {age:.0f} h old"})
                        continue
                hours = float(_fmt(spec.get("hours", "{lead_h}"), values))
                bg = bool(spec.get("background"))
                if bg:
                    from .investigate_steps import forecast_door_has
                    bg_hours = forecast_door_has("--background-hours")
                add({"kind": "base", "row": case["mesh"], "source": src, "member": member, "cycle": cycle,
                     "background_hours": bool(bg and bg_hours),
                     "hours": hours, "history_every_minutes": hist,
                     "checkpoint_at": (float(_fmt(spec["checkpoint_at"], values)) if spec.get("checkpoint_at") else None),
                     # the standard product set (thousands of maps: 1,392 to 1,707 s for a 72 h 60 km run, 18 Dec)
                     # only when asked (--products); every report draws its own maps
                     "background": bool(spec.get("background")),
                     "products": bool(q.get("products")) and src == case["source"] and not member,
                     "card": True, "about": f"{dx} gfs_v17 forecast from the {src}{':' + member if member else ''} start"})
        elif kind == "truth":
            if spec.get("optional") and datetime.strptime(case["valid"], "%Y-%m-%dT%H") > _utc():
                continue                  # the hour has not been analysed yet: the forecast is compared with nothing, and says so
            for src in values.get("truth_sources") or spec.get("sources") or ["gfs"]:
                add({"kind": "truth", "row": case["mesh"], "source": src, "cycle": case["valid"], "card": False,
                     "optional": bool(spec.get("optional")),
                     "about": f"the {src} analysis valid at the lead, on the same mesh: truth only"})
        elif kind == "gradient_run":
            from ..ad import gfs_v17_door as G
            damped = G.window_damped(window)
            grad = gradient_mesh_for(card.get("total_mib"), case["mesh"], window_h=window,
                                     host_total_mib=card.get("host_total_mib"), door=door, damped=damped,
                                     metric=book["measures"]["adjoint_metric"].get(q["measure"]["kind"], "ps"))
            if grad["native"]:
                continue   # the case's own run is the gradient's run
            add({"kind": "gradient_run", "row": grad["row"], "source": case["source"], "cycle": cycle,
                 "hours": float(_fmt(spec["hours"], values)), "history_every_minutes": hist, "card": True,
                 "about": f"the same start on the {grad['row']} mesh, where the machine holds the gfs_v17 adjoint: "
                          "the gradient's own forecast"})
        elif kind == "midrun_start":
            at = float(_fmt(spec["at"], values))
            add({"kind": "midrun_start", "row": (grad or {}).get("row", case["mesh"]), "at_h": at, "card": False,
                 "about": f"the run's state at hour {at:g} written as a start, so the adjoint window ends at the lead"})
        elif kind in ("sensitivity", "param_grad"):
            row = (grad or {}).get("row", case["mesh"])
            steps_n = int(round(window * 3600.0 / MESHES[row]["dt_s"]))
            metric = book["measures"]["adjoint_metric"].get(q["measure"]["kind"], "ps")
            of = gradient_is_of(q["measure"]["kind"], case["mesh"],
                                "where the edits go" if kind == "sensitivity" else "which multiplier is changed")
            add({"kind": kind, "row": row, "steps": steps_n, "window_h": window, "metric": metric, "gradient_of": of,
                 **({"check": "full" if q.get("full_check") else "one"} if kind == "sensitivity" else {}),
                 **({"damped": True} if grad and damped else {}),
                 "levels": book["measures"]["adjoint_levels"].get(metric), "card": True,
                 "gradient": grad or {"row": row, "native": True, "label": "the case's own mesh"},
                 "about": (f"the gfs_v17 adjoint of the {metric} measure over hours {values['window_start_h']:g} to "
                           f"{lead:g} ({steps_n} steps of {MESHES[row]['dt_s']:g} s on {row}; "
                           f"{(grad or {}).get('label', 'the case mesh')}){_host_words(grad or {})}"
                           + (f"; {of['words']}" if of["words"] else ""))})
        elif kind == "aim_edits":
            add({"kind": "aim_edits", "card": False, "delta_k": float(values.get("edit_delta_k", 1.0)),
                 "about": "the edits placed from the gradient: the strongest place, the same change with the opposite "
                          "sign, and a decoy where the gradient is near zero"})
        elif kind == "confirm_edits":
            members = values.get("members") or spec.get("members")
            add({"kind": "restart_members", "row": case["mesh"], "members": list(members), "count": len(members) + 1,
                 "at_h": values["window_start_h"], "hours": window, "cycle": cycle, "card": True,
                 "about": f"{len(members)} members resumed from the {dx} run at hour {values['window_start_h']:g} "
                          "with the aimed edits, and the same restart with no edit as their control"})
        elif kind == "recipe_trial":
            add({"kind": "recipe_trial", "row": case["mesh"], "source": case["source"], "cycle": cycle, "hours": lead,
                 "history_every_minutes": hist, "card": True, "step": float(values.get("multiplier_step", 0.1)),
                 "about": f"the {dx} forecast again with one physics multiplier changed by the step the gradient points to"})
        elif kind == "edit_set":
            add({"kind": "edit_set", "row": case["mesh"], "source": case["source"], "cycle": cycle, "hours": lead,
                 "members": [{"name": f"m{i + 1}", "edits": [e]} for i, e in enumerate(q.get("edits", [])[:5])],
                 "card": True, "about": "a control and the asked edits, through hillclimb edit"})
        elif kind == "zoom_run":
            add({"kind": "zoom_run", "row": "zoom", "source": case["source"], "cycle": cycle, "hours": lead,
                 "fine_km": float(q.get("fine_km") or spec.get("fine_km", 15)),
                 "background_km": float(spec.get("background_km", 60)),
                 "radius_km": float(values.get("zoom_radius_km", 1500)), "card": True,
                 "about": "a zoom globe about the region, through woof hex mesh-plan --global-mesh --run"})
        elif kind == "bench_score":
            add({"kind": "bench_score", "split": spec.get("split", "dev"), "card": False,
                 "about": "the frozen dev cases' control runs scored for this field, region and lead (no card)"})
        elif kind == "measure":
            add({"kind": "measure", "card": False, "about": "the measure on every run and truth"})
        elif kind == "maps":
            add({"kind": "maps", "maps": spec.get("maps", []), "card": False,
                 "about": "maps through the Rust renderer"})
        else:
            raise PlanError(f"template {template_id} names a step kind {kind!r} this release does not run")

    # session reuse: a run this session already holds is not run again
    if session is not None:
        for step in steps:
            if step["kind"] in ("base", "gradient_run", "truth"):
                hit = session.find_run(step)
                if hit:
                    step["cached"] = True
                    step["reuses"] = str(hit)
    measured = session.measured_rates() if session is not None else []
    rows, card_s, cpu_s, projected = [], 0, 0, []
    for step in steps:
        qv = quote_step(step, card.get("class", "none"), measured)
        step["quote"] = {"card_s": qv["card_s"], "cpu_s": qv["cpu_s"], "rate_from": qv["rate"].get("from"),
                         **({"check_s": qv["check_s"]} if "check_s" in qv else {})}
        card_s += qv["card_s"]
        cpu_s += qv["cpu_s"]
        if qv["rate"].get("projected"):
            projected.append(step["id"])
        rows.append({"step": step["id"], "kind": step["kind"], **step["quote"]})
    test = own_test(template["test"], q["measure"]["kind"])
    compared = test.get("rule") != "describe" or any(s["kind"] == "truth" for s in steps)
    if not compared:
        test["confirm"] = (f"Nothing is tested: the forecast and its measure are reported. {case['valid']}Z has not been analysed yet, so nothing is "
                           "compared with an analysis.")
    alternatives = []
    for alt in template.get("alternatives", []):
        about = alt["about"]
        if by_rain and "truth_sources" in alt["set"]:
            continue                                                  # a choice of analyses, and none is read
        if alt["id"] == "no-decoy" and test.get("judged_by"):
            about = "the two signed members only (cheaper; the test then reads only whether they move it in opposite directions)"
        alternatives.append({"id": alt["id"], "about": about, "set": alt["set"]})
    plan = {
        "schema": PLAN_SCHEMA, "created_utc": _utc().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "question": q, "kind": q["kind"], "template": template_id, "title": template["title"],
        "why": _why(q, template, compared, dx), "case": case, "card": {k: v for k, v in card.items() if k != "name"},
        "values": values, "steps": steps,
        "quote": {"total_s": card_s + cpu_s, "card_s": card_s, "cpu_s": cpu_s, "rows": rows, "projected": projected,
                  "words": _quote_words(card_s, cpu_s, card.get("class"), projected),
                  "parts": quote_parts(steps), "split": split_words(quote_parts(steps))},
        "test": test, "alternatives": alternatives, "follow_up": template.get("follow_up"),
        "status": "proposed", "approval": None,
    }
    if q.get("outside"):
        plan["outside"] = q["outside"]
    refuse_a_forecast_too_large(steps, card)
    plan["no_future_data"] = check_no_future_data(plan)
    if not plan["no_future_data"]["ok"]:
        raise PlanError("the plan would start a forecast from data valid after the case's start: "
                        + "; ".join(b["input"] for b in plan["no_future_data"]["breaches"]))
    if q.get("missing"):
        plan["status"] = "needs-input"
        plan["needs"] = q["missing"]
    return plan


def _why(q: Mapping[str, Any], template: Mapping[str, Any], compared: bool = True, dx: str = "60 km") -> str:
    said = next((p["from"] for p in q.get("parsed", []) if p["field"] in ("kind", "template")), None)
    said = f"The question's kind ({q['kind']}) was read from {said}" if said else \
        f"No kind of question was recognised; the playbook's default ({q['template']}) was taken"
    of = gradient_is_of(q["measure"]["kind"])
    cause = ("An adjoint names what in the state drives the measure, and which way; edits placed by it, "
             f"against a decoy, show whether that is real in the full {dx} model.")
    if of["words"]:
        cause = (f"An adjoint names what in the state drives the {of['of']}; edits placed there, against a decoy, show whether the "
                 f"measure itself responds in the full {dx} model.")
    words = {"cause": cause,
             "starts": "Running the same model from other centres' starts separates an error that came in with the "
                       "start from one the model makes from any start.",
             "physics": "The multiplier gradient points to the physics term the measure is most sensitive to; one "
                        "changed option run beside the control shows whether it moves the error.",
             "spread": "A small set of starts shows the range a start's uncertainty allows.",
             "bias": "One case is never a verdict; the available dev controls are scored against the selected reference.",
             "whatif": "A control and edited starts, run alike, show what the asked change does.",
             "zoom": "The same start on a zoom globe shows whether resolution changes the measure.",
             "forecast": "A forecast from the asked start" + (", measured against the analysis." if compared else
                                                              ". The hour it ends at has not been analysed yet.")}
    return f"{said}. {words.get(q['template'], template['title'])}"


#: the steps that run the edits, members or options a question tries
TRIAL_KINDS = ("restart_members", "edit_set", "recipe_trial")


def quote_parts(steps: Sequence[Mapping[str, Any]]) -> dict:
    """The quote's seconds by what they buy: the forecasts, the gradient, the gradient's check, the trial runs (card and
    processors together) and the rest."""
    parts = {"forecasts": 0, "gradient": 0, "check": 0, "trials": 0, "rest": 0}
    for step in steps:
        quote, kind = step["quote"], step["kind"]
        spent = quote["card_s"] + quote["cpu_s"]
        if kind in ("sensitivity", "param_grad"):
            parts["check"] += quote.get("check_s", 0)
            parts["gradient"] += spent - quote.get("check_s", 0)
        else:
            parts["trials" if kind in TRIAL_KINDS else "forecasts" if kind in ("base", "gradient_run", "zoom_run")
                  else "rest"] += spent
    return parts


def split_words(parts: Mapping[str, float]) -> str:
    """The parts in one line, those that cost nothing left out."""
    names = {"forecasts": "the forecasts", "gradient": "the gradient", "check": "the gradient's check",
             "trials": "the trial edits", "rest": "maps, measures and the rest"}
    return ", ".join(f"{names[k]} {_mins(parts[k])}" for k in names if parts.get(k))


def _mins(s: float) -> str:
    return f"{s / 3600.0:.1f} h" if s >= 10_800 else f"{s / 60.0:.0f} min" if s >= 90 else f"{s:.0f} s"


def _quote_words(card_s: float, cpu_s: float, card: str | None, projected: Sequence[str]) -> str:
    mins = _mins
    # the words a person reads name no card: the class is in the plan's structured fields (card.class, quote.rows)
    text = f"about {mins(card_s + cpu_s)} ({mins(card_s)} on the machine's card, {mins(cpu_s)} on its processors)"
    if projected:
        text += f"; steps {', '.join(projected)} are estimates not yet measured on this kind of machine"
    return text
