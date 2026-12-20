# SPDX-License-Identifier: Apache-2.0
"""The bench's rules for a hillclimb recipe, checked before any card is taken: each refusal names what it prevents.

* only options of the engine's option table (the hillclimb catalogue generated from it);
* no future data: no option or start that reads a file, a URL, an analysis or observations valid after the start;
* no nudging: no option that relaxes the model state toward data during the forecast (FDDA, IAU, re-centring,
  surface-update series, analysis increments);
* no state edits after the start, and none at all on the "model" track (a start edit belongs to the "start" track).
"""

from __future__ import annotations

import re
from typing import Any

#: Words that mark an option as feeding data into the run, or relaxing the state toward data. THE BREAKAGE THIS
#: PREVENTS: a recipe that nudges toward analyses valid during the forecast, or reads them, scores the analysis it
#: was given, not the model.
_DATA_WORDS = re.compile(r"(nudg|fdda|(^|[._-])iau($|[._-])|increment|analysis|recentre|recenter|"
                         r"surface[-_]?update|sst[-_]?update|surface[-_]?series|observation|assimil|lbc[-_]?dir|"
                         r"boundary[-_]?dir|restart|(^|[._-])init($|[._-])|(^|[._-])obs($|[._-])|start[-_]?file)",
                         re.I)
_PATHLIKE = re.compile(r"(^/|^~|^\.{1,2}/|://|\.nc$|\.grib2?$|\.json$|\.npz$|\\)")

#: Start sources the frozen case set carries for every case (open archives that reach back to December 2024).
FROZEN_START_SOURCES = ("gfs", "ifs", "ifs-gfs-top")


def check(recipe: Any, catalogue: dict | None) -> list[str]:
    """Refusal strings for a recipe (empty: it passes). ``recipe`` is a woof.hex.hillclimb.recipe.Recipe."""

    refusals: list[str] = []
    options = dict(getattr(recipe, "options", None) or {})
    if catalogue is None and options:
        refusals.append("the recipe sets options but no option catalogue is installed (woof.hex.hillclimb.options): "
                        "only options of the engine's option table may be set")
    for oid, value in sorted(options.items()):
        row = (catalogue or {}).get(oid)
        if catalogue is not None and row is None:
            refusals.append(f"option {oid!r} is not in the engine's option table (hillclimb catalogue)")
            continue
        cls = (row or {}).get("class")
        if cls == "data-in":
            refusals.append(f"option {oid!r} feeds data into the run (class data-in): no future data, no nudging")
            continue
        if _DATA_WORDS.search(oid):
            refusals.append(f"option {oid!r} names data, nudging or a restart: no future data, no nudging, no state "
                            "change after the start")
            continue
        if isinstance(value, str) and _PATHLIKE.search(value.strip()):
            refusals.append(f"option {oid!r} = {value!r} names a file or URL: a recipe reads no input of its own "
                            "(no future data)")
    track = getattr(recipe, "track", None) or getattr(recipe, "competition", None) or "model"
    start = getattr(recipe, "start", None)
    edits = getattr(recipe, "edits", None)
    if track == "model" and edits:
        refusals.append("a state edit on the model track: the model track starts every case from the case's own "
                        "start; an edited start belongs to the start track")
    if start:
        source = getattr(recipe, "start_source", None) or (start or {}).get("source") or "gfs"
        if source not in FROZEN_START_SOURCES:
            refusals.append(f"start source {source!r} has no open archive back to the case set's cycles "
                            f"(the frozen set carries {', '.join(FROZEN_START_SOURCES)})")
        correction = getattr(recipe, "correction", None) or (start or {}).get("correction")
        if correction:
            window = correction.get("window_end_h", 0)
            if float(window) > 0:
                refusals.append("the start correction's observation window ends after the start (window_end_h > 0): "
                                "only observations before t0")
        for e in edits or []:
            at = e.get("at_h", e.get("restart_at", 0)) if isinstance(e, dict) else 0
            if at and float(at) != 0.0:
                refusals.append(f"an edit at +{at} h: no state edit after the start")
    try:
        from . import edit as _edit  # the state-edit module, when its branch is present
    except ImportError:
        _edit = None
    if _edit is not None and edits:
        for e in edits:
            for msg in _edit.validate_edit(e, track="start"):
                refusals.append(f"edit refused: {msg}")
    return refusals
