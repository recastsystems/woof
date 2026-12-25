"""The programs a run draws with: asked before its first step, and what a finished forecast lacks without them.

THE BREAKAGE THIS PREVENTS (a machine with an older C library, 21 Dec 2026): the sounding program was built against a
newer one and did not start, so every hour's sounding write failed and each run ended as a failure at its last step,
with its model work done. A program that only draws never decides whether a forecast succeeded: a run says before its
first step which one does not load and why (:func:`launch_check`), ends as a success with its files kept, and names
what is missing in its last lines and in ``products-missing.json`` in the forecast folder. ``woof hex products
FORECAST`` draws it later from the files on disk; the model does not run again. Same record as woof's
(``woof.products_missing``).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex

RECORD = "products-missing.json"
SCHEMA = "gpuwm.products-missing/v1"


def launch_check(say=print) -> list[str]:
    """One line for each program the run draws with that does not load on this system.

    A program that is not installed is not named here: its own stage stages it on demand, or refuses by name."""

    from . import engines
    lines = []
    for spec, makes in ((engines.CONVERT, "maps, soundings or meteograms"), (engines.RENDERER, "maps"),
                        (engines.POINTS, "point soundings or meteograms"), (engines.SOUNDINGS, "any-point soundings")):
        why = engines.does_not_load(engines.installed(spec))
        if why is not None:
            lines.append(f"{spec.name} {why}; this run will draw no {makes}. The forecast runs and its files are kept")
            say(f"DRAWING {lines[-1]}", flush=True)
    return lines


def row(products: str, why, hours=None) -> dict:
    out = {"products": products, "why": " ".join(str(why).split())}
    if hours:
        out["hours"] = list(hours)
    return out


def of_manifest(manifest: dict) -> list[dict]:
    """What one products pass could not draw, from its manifest."""

    rows = []
    views = manifest.get("views") or []
    failed = set(manifest.get("failed_views") or ())
    for view in views:
        if view.get("view") not in failed or (view.get("soundings_missing") and not view.get("refusal")
                                              and not (view.get("counts") or {}).get("failed")):
            continue
        count = (view.get("counts") or {}).get("failed")
        rows.append(row(f"maps ({view['view']})", view.get("refusal")
                        or (f"{count} map(s) failed; the view's render manifest names each" if count
                            else f"the view's render exited {view.get('rc')}")))
    points = manifest.get("points") or {}
    if points.get("rc"):
        rows.append(row("point soundings and meteograms", points.get("refusal") or f"rw_hex_points exited {points['rc']}"))
    lines = {view.get("soundings_missing") or view.get("soundings_unavailable") for view in views} - {None}
    if lines:
        rows.append(row("any-point soundings", "; ".join(sorted(lines))))
    return rows


def command(forecast, out=None, case=None) -> str:
    argv = ["woof", "hex", "products", str(forecast)]
    if out is not None and Path(out) != Path(forecast) / "products":
        argv += ["--out", str(out)]
    return shlex.join([*argv, *(["--case", str(case)] if case else [])])


def write(forecast, rows, draw: str | None = None) -> None:
    """The record beside the forecast's frames; without rows an earlier pass's record goes."""

    path = Path(forecast) / RECORD
    try:
        if not rows:
            path.unlink(missing_ok=True)
            return
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_text(json.dumps({"schema": SCHEMA, "forecast": "complete",
                                    "missing": [{**item, "draw": draw} for item in rows]}, indent=2) + "\n",
                        encoding="utf-8")
        os.replace(part, path)
    except OSError as error:
        print(f"PRODUCTS could not write {path}: {error}", flush=True)


def read(forecast) -> list[dict]:
    try:
        return list(json.loads((Path(forecast) / RECORD).read_text(encoding="utf-8"))["missing"])
    except (OSError, ValueError, KeyError, TypeError):
        return []


def sentence(rows) -> str:
    draws = list(dict.fromkeys(item["draw"] for item in rows if item.get("draw")))
    return ("the forecast is complete and its files are kept; not drawn: "
            + "; ".join(f"{item['products']} ({item['why']})" for item in rows) + "."
            + ("" if not draws else " Draw them from the finished run, without running the model again: "
               + "; ".join(draws)))


def finished_without(forecast, code, *, out=None, case=None, why: str | None = None) -> dict:
    """What a door that ran the forecast makes of a products step that ended with ``code``: the run is a success, its
    missing products are named, and the receipt carries them (``products_missing``)."""

    rows = read(forecast)
    if not rows:
        draw = command(forecast, out, case)
        rows = [{**row("maps, soundings and meteograms", why or f"the products step exited {code}"), "draw": draw}]
        write(forecast, rows, draw)
    words = sentence(rows)
    print(f"PRODUCTS {words}", flush=True)
    return {"products_missing": rows, "words": words}


__all__ = ["RECORD", "SCHEMA", "command", "finished_without", "launch_check", "of_manifest", "read", "row", "sentence",
           "write"]
