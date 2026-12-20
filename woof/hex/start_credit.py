"""The credit a start's licence asks for, on everything a run shows.

A row of the init-source table names the line its licence asks for on every map (``map_credit``, ``{year}`` the
start's year) and the whole notice for a receipt (``attribution``). This module is the one place that reads them:

* a door that starts from a row sets the line for itself and every child (:func:`credit_start`), in
  ``$WOOF_HEX_SOURCE_CREDIT``. A host that set its own line first keeps it;
* a command that draws asks :func:`for_maps` with the run's init and histories, so a run drawn later, by another
  command or on another day, still carries the line: the run's own records name its start.

THE BREAKAGE THIS PREVENTS (19 Dec 2026): ``woof hex products`` on a finished run started from CC BY 4.0 weights made
maps with no credit, because only the door that started the run knew the row; a forecast started from GFS by a parent
that started from IFS carried ECMWF's line; and ensemble maps never carried a line at all.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

#: The line every map ends its source words with. A host sets it for a whole run; else the doors do.
SOURCE_CREDIT_ENV = "WOOF_HEX_SOURCE_CREDIT"
#: The row the doors' own line was set for; absent beside a line the host named.
CREDIT_ROW_ENV = "WOOF_HEX_SOURCE_CREDIT_ROW"
#: The record the init-source door writes beside the init.
INIT_RECORD = "init-source-receipt.json"
#: The key of the forecast's and the export's receipts that holds this.
RECORD_KEY = "source_credit"


def _read(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def table_row(name: Any) -> dict[str, Any] | None:
    """The init-source row of this id or alias, without the door's licence or status gates (the door applies those)."""

    if not isinstance(name, str) or not name.strip():
        return None
    try:
        from .init_sources import _norm, load_table
        rows = load_table()["sources"]
    except Exception:  # an install whose table does not load refuses in the door itself, by name
        return None
    wanted = _norm(name)
    return next((r for r in rows if wanted in {_norm(n) for n in (r["id"], *r.get("aliases", ()))}), None)


def words(row: Any, cycle: Any = None) -> str | None:
    """The row's line for a start of ``cycle``, or None when its licence asks for none."""

    credit = row.get("map_credit") if isinstance(row, dict) else None
    if not credit:
        return None
    year = str(cycle or "")[:4]
    year = year if year.isdigit() and len(year) == 4 else str(datetime.now(timezone.utc).year)
    return " ".join(str(credit).replace("{year}", year).split())


def credit_start(name: Any, cycle: Any = None) -> None:
    """A door that starts from row ``name`` sets the line for itself and its children.

    The host's line wins. A line another door set for another row is replaced, and removed when this row asks for
    none: a GFS run ordered by a command that itself started from IFS is not ECMWF's."""

    given = os.environ.get(SOURCE_CREDIT_ENV, "").strip()
    if given and not os.environ.get(CREDIT_ROW_ENV):
        return
    row = table_row(name)
    if row is None:
        return
    line = words(row, cycle)
    if line:
        os.environ[SOURCE_CREDIT_ENV], os.environ[CREDIT_ROW_ENV] = line, row["id"]
    elif given:
        os.environ.pop(SOURCE_CREDIT_ENV, None)
        os.environ.pop(CREDIT_ROW_ENV, None)


def init_record(init: Any) -> dict[str, Any] | None:
    """What the start beside ``init`` asks for: ``{"row", "credit", "attribution"}`` (the last two None when its
    licence asks for none), or None when no record there names a row."""

    if init is None:
        return None
    receipt = _read(Path(init).with_name(INIT_RECORD))
    written = receipt.get("row") if isinstance(receipt.get("row"), dict) else {}
    name = receipt.get("source") or written.get("id")
    if not isinstance(name, str) or not name:
        return None
    # A record of an earlier version carries its row as that version had it, without a line: the table names it now.
    row = written if written.get("map_credit") else {**written, **(table_row(name) or {})}
    cycle = receipt.get("source_cycle") or receipt.get("cycle")
    return {"row": name, "credit": words(row, cycle), "attribution": row.get("attribution") or None}


def run_record(histories: Iterable[Any] = (), run: Any = None) -> dict[str, Any] | None:
    """The same, from the run's own record beside its histories: the forecast receipt, or the request an MPAS suite
    run writes. Its init's record when the init is still there, else the row its ``init.source`` words name."""

    from .products_door import forecast_receipt, source_row
    folders = [Path(run)] if run is not None else []
    for history in list(histories or ())[:1]:
        folders += list(Path(history).parents)[:2]
    for folder in folders:
        receipt = forecast_receipt(folder)
        held = receipt.get(RECORD_KEY)
        if isinstance(held, dict):
            return held
        init = receipt.get("init") if isinstance(receipt.get("init"), dict) else {}
        found = init_record(init.get("path"))
        if found is not None:
            return found
        row = source_row(init.get("source"))
        if row is not None:
            start = (receipt.get("schedule") or {}).get("start_time")
            return {"row": row["id"], "credit": words(row, start), "attribution": row.get("attribution") or None}
    return None


def asks(record: dict[str, Any] | None) -> dict[str, Any] | None:
    """The record when its licence asks for something, else None: what a receipt writes."""

    return record if record and (record.get("credit") or record.get("attribution")) else None


def for_maps(init: Any = None, histories: Iterable[Any] = (), run: Any = None) -> str:
    """The line a map of this run ends its source words with, or "".

    The host's line first; then what the run's own records name, then the line the door that is running set."""

    given = " ".join(os.environ.get(SOURCE_CREDIT_ENV, "").split())
    if given and not os.environ.get(CREDIT_ROW_ENV):
        return given
    record = init_record(init) or run_record(histories, run)
    if record is not None:
        return str(record.get("credit") or "")
    return given


def joined(lines: Iterable[str | None]) -> str:
    """Several starts' lines as one, each named once, in order (a map that compares two runs)."""

    return " · ".join(dict.fromkeys(line for line in lines if line))


def on_source(text: str, credit: str | None = None) -> str:
    """``text`` with the line after it: a CF plane's ``source`` attribute, an ensemble map's source words. The
    renderer prints both whole, and splits a long one at the `` · ``."""

    line = for_maps() if credit is None else credit
    return f"{text} · {line}" if line else text


__all__ = ["SOURCE_CREDIT_ENV", "CREDIT_ROW_ENV", "RECORD_KEY", "table_row", "words", "credit_start", "init_record",
           "run_record", "asks", "for_maps", "joined", "on_source"]
