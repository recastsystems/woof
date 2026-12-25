"""The start model's name, and the credit its data asks for, on every map of a run.

WHAT BREAKAGE THIS PREVENTS (21 Dec 2026): every map said "source: WOOF <version>" whatever the run started from, so
two maps of one storm, one started from HRRR and one from ECMWF, could not be told apart, and a map made from
ECMWF, ERA5, DWD or Canadian data did not carry the credit those licences ask for wherever a result is shown.

The writer of a history file states both as global attributes (:func:`start_label_attrs`); the maps' source line reads
them back (:func:`file_start_line`), so a file drawn later, or on another machine, says the same.
"""
from __future__ import annotations

import os
from collections.abc import Mapping

START_MODEL_ATTRIBUTE = "GPUWM_START_MODEL"
START_CREDIT_ATTRIBUTE = "GPUWM_START_CREDIT"

_ECMWF = "\u00a9 {year} ECMWF, CC BY 4.0, modified"
_COPERNICUS = "Contains modified Copernicus Climate Change Service information {year}"
_DWD = "Data: Deutscher Wetterdienst, modified"
_CANADA = "Data source: Environment and Climate Change Canada, modified"

#: Start of a source id -> the credit of its publisher. Data of the US government asks for none. The Earth-2 rows
#: carry their own in the model table, which their door puts in ``WOOF_SOURCE_CREDIT``.
CREDITS = {
    "ecmwf-": _ECMWF, "aifs": _ECMWF, "era5": _COPERNICUS, "icon-": _DWD, "gem-": _CANADA,
}

#: Source ids whose adapter title does not name a start model as a map should say it. None: the id says how the input
#: was read, not what model made it, so no name is printed.
_NAMES = {"mapped": None, "wrf": None, "ngen-csv": None, "hex-global": "Hex",
          "gfs-pressure": "GFS", "hrrr-native": "HRRR", "rap-native": "RAP", "rap-native-na": "RAP", "icon-global": "ICON global", "icon-d2": "ICON-D2"}

#: The longest line a model's name or one publisher's credit may add to a map's source line.
_MAX_CHARS = 96
#: Between the credits of a run whose start and edges come from two publishers.
_BETWEEN = " \u00b7 "


def start_model(source: str | None) -> str | None:
    """``ECMWF IFS`` for ``ecmwf-open-data``: the source's own title without its parenthesis."""
    if not source:
        return None
    source = str(source).strip().lower()
    if source in _NAMES:
        return _NAMES[source]
    from woof.source_adapters import get_source_adapter
    try:
        title = get_source_adapter(source).display_name
    except (KeyError, ValueError):
        return None
    return title.split(" (")[0].strip() or None


def start_credit(source: str | None, year: int) -> str | None:
    """The credit line the publisher of ``source`` asks for, or None; a run's own credit wins."""
    from woof.rustwx import SOURCE_CREDIT_ENV
    named = " ".join(os.environ.get(SOURCE_CREDIT_ENV, "").replace("|", ",").split())
    if named:
        return named
    source = str(source or "").strip().lower()
    for prefix, credit in CREDITS.items():
        if source.startswith(prefix):
            return credit.format(year=year)
    return None


def separate_start(inputs) -> str | None:
    """The source the start of a prepared run was read from, where that is not the source of its edges.

    Breakage it prevents: a run that started from HRRR with GFS at its edges was labelled "GFS start" on every map,
    because the run's own ``source`` is the one its edges come from. The preparation's receipt names the other.
    """
    identity = getattr(inputs, "cache_identity", None)
    for holder in (getattr(inputs, "proof", None), getattr(inputs, "source_identity", None),
                   identity.get("source_identity") if isinstance(identity, Mapping) else None):
        receipt = holder.get("initial_source") if isinstance(holder, Mapping) else None
        if isinstance(receipt, Mapping) and receipt.get("source"):
            return str(receipt["source"])
    return None


def start_label_attrs(source: str | None, start_time, initial_source: str | None = None) -> dict[str, str]:
    """The history file's global attributes; none for a source that names no model and asks for no credit.

    ``source`` is the run's, which its edges come from too; ``initial_source`` is the start's own where that is
    another (:func:`separate_start`). The start gives the name; both publishers get their credit.
    """
    attrs = {}
    name = start_model(initial_source or source)
    if name:
        attrs[START_MODEL_ATTRIBUTE] = name
    credits = dict.fromkeys(filter(None, (start_credit(one, start_time.year) for one in (initial_source, source))))
    if credits:
        attrs[START_CREDIT_ATTRIBUTE] = _BETWEEN.join(credits)
    return attrs


def _printable(text) -> str:
    text = " ".join(str(text).replace("|", ",").split())
    return text if text.isprintable() and len(text) <= _MAX_CHARS else ""


def _credits(attributes) -> tuple[str, ...]:
    """The credits a file states, one per publisher."""
    stated = str(attributes.get(START_CREDIT_ATTRIBUTE, "")).split(_BETWEEN)
    return tuple(filter(None, map(_printable, stated)))


def start_line(attributes) -> str:
    """``ECMWF IFS start · © 2026 ECMWF, CC BY 4.0, modified`` from a file's attributes; empty when it has none."""
    name = _printable(attributes.get(START_MODEL_ATTRIBUTE, ""))
    credit = _BETWEEN.join(_credits(attributes))
    return " \u00b7 ".join(part for part in (f"{name} start" if name else "", credit) if part)


def with_start_line(label: str, attributes) -> str:
    """``label`` followed by the file's start line, without repeating a credit the label already ends with."""
    from woof.rustwx import with_source_credit
    line = start_line(attributes)
    if not line:
        return with_source_credit(label)
    named = with_source_credit(label)
    credit = _BETWEEN.join(_credits(attributes))
    if named == label:
        return f"{label} \u00b7 {line}"
    # The run's own credit, set by the door or the host, stands for the file's.
    name = line[:-len(credit)].rstrip(" \u00b7") if credit else line
    return with_source_credit(f"{label} \u00b7 {name}") if name else named


def label_of_starts(label: str, starts) -> str | None:
    """``label`` for one map made from several files or members, whose start attributes are ``starts``.

    ``WOOF 3.0.20 \u00b7 HRRR and RRFS start``, then each publisher's credit once; None when none of them names a start.
    """
    def each(key):
        return list(dict.fromkeys(text for text in (_printable(row.get(key, "")) for row in starts) if text))

    names = each(START_MODEL_ATTRIBUTE)
    credits = list(dict.fromkeys(credit for row in starts for credit in _credits(row)))
    if not (names or credits):
        return None
    said = " and ".join(part for part in (", ".join(names[:-1]), *names[-1:]) if part)
    from woof.rustwx import with_source_credit
    label = " \u00b7 ".join(part for part in (label, f"{said} start" if said else "") if part)
    named = with_source_credit(label)
    return named if named != label else " \u00b7 ".join((label, *credits))


def ensemble_label(starts) -> str | None:
    """The source line of an ensemble's maps: the renderer's own words and :func:`label_of_starts`, or None."""
    if not any(starts):
        return None
    from woof.render import _plain_source_label
    return label_of_starts(_plain_source_label(), starts)


__all__ = ["CREDITS", "START_CREDIT_ATTRIBUTE", "START_MODEL_ATTRIBUTE", "ensemble_label", "label_of_starts", "separate_start",
           "start_credit", "start_label_attrs", "start_line", "start_model", "with_start_line"]
