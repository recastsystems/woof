"""The points a run draws a sounding and a meteogram at, and how often: what every door that ends in the product stage
takes and passes on (``--points``, ``--sounding-every-hours``, and the place the run was asked for).

THE BREAKAGES THIS PREVENTS (0.7.13): soundings were drawn every 6 hours, so a 3-hour storm run had one for its start
alone, and no run command could change that. A region asked for at a point drew no sounding there once any listed city
lay inside it: a 220 km region about 41.5 N 75.0 W drew New York and Philadelphia, 121 and 173 km away.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

#: The name of the place a run was asked for (``--point LAT,LON``), in its soundings and folders.
REQUESTED_POINT = "Requested point"
#: A listed city this close to the place asked for is that place, and keeps its name.
SAME_PLACE_KM = 3.0


def add_point_arguments(parser) -> None:
    """``--points`` and ``--sounding-every-hours`` on a door that ends in the product stage (:func:`point_argv`)."""

    parser.add_argument(
        "--points", default=None, metavar="'Name@LAT,LON;...'",
        help="the places a sounding and a meteogram are drawn at. Default: the place the run was asked for, then the "
             "listed cities on its mesh or inside its fine region, nearest first; a world set on a uniform globe")
    parser.add_argument(
        "--sounding-every-hours", type=positive_hours, default=None, metavar="H",
        help="draw a sounding every H hours. Default: every stored hour")


def positive_hours(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0.0):
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number of hours")
    return value


def point_argv(args) -> list[str]:
    """The ``woof hex products`` flags a door forwards for its point pictures."""

    argv: list[str] = []
    if getattr(args, "points", None):
        argv += ["--points", str(args.points)]
    if getattr(args, "sounding_every_hours", None) is not None:
        argv += ["--sounding-every-hours", f"{float(args.sounding_every_hours):g}"]
    return argv


def requested_argv(point) -> list[str]:
    """``--requested-point=LAT,LON`` for the place a door was asked for, or nothing.  One token, so a latitude south of
    the equator is not read as an option."""

    if point is None:
        return []
    if isinstance(point, str):
        point = [float(part) for part in point.split(",")[:2]]
    lat, lon = (float(value) for value in point)
    return [f"--requested-point={lat!r},{lon!r}"]


def parse_requested(text: str) -> tuple[float, float]:
    try:
        lat, lon = (float(part) for part in str(text).split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not LAT,LON") from None
    if not (abs(lat) <= 90.0 and abs(lon) <= 360.0):
        raise argparse.ArgumentTypeError(f"{text!r} is not a latitude and a longitude")
    return lat, lon


def requested_point(args, out_case: Path | None = None) -> tuple[float, float] | None:
    """The place the run was asked for: ``--requested-point``, else the one the point record of an earlier pass into the
    same case names, so ``woof hex products RUN`` by hand draws the places the run's own pass did."""

    given = getattr(args, "requested_point", None)
    if given is not None:
        return given
    if out_case is None:
        return None
    try:
        kept = json.loads((Path(out_case) / "points" / "points.json").read_text(encoding="utf-8"))["requested_point"]
        return float(kept[0]), float(kept[1])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def centre_first(points, name: str, lat: float, lon: float) -> list[tuple[str, float, float]]:
    """``points`` with the place ``name`` at its head.  A listed city within :data:`SAME_PLACE_KM` of it is that place:
    it moves to the head under its own name."""
    from .products_door import great_circle_km

    points = list(points)
    for index, city in enumerate(points):
        if great_circle_km(lat, lon, city[1], city[2]) <= SAME_PLACE_KM:
            return [city, *points[:index], *points[index + 1:]]
    return [(name, lat, lon), *points]


def cadence_hours(leads_seconds, asked: float | None = None) -> float:
    """Hours between a run's soundings: what was asked for, else every stored hour.

    A run that stores more often than hourly draws the whole hours (all of its frames when it is shorter than one
    hour); a run that stores less often draws every frame it has."""

    if asked is not None:
        return float(asked)
    leads = sorted({int(round(value)) for value in leads_seconds})
    steps = [b - a for a, b in zip(leads, leads[1:])]
    if steps and min(steps) < 3600 and leads[-1] >= 3600:
        return 1.0
    common = 0
    for lead in leads:
        common = math.gcd(common, abs(lead))
    return common / 3600.0 if common else 1.0


# ---------------------------------------------------------------------------
# hour by hour, while the forecast runs
# ---------------------------------------------------------------------------
#: The frames the forecast has closed up to the one a live draw draws (first_look), for the meteogram: that draw's
#: soundings are of its own frame alone.
LIVE_POINT_SERIES_ENV = "WOOF_HEX_LIVE_POINT_SERIES"
#: The word an ``rw_hex_points`` that takes ``--meteogram-history`` carries in its ``--abi`` line.
METEOGRAM_HISTORY = "METEOGRAM-HISTORY"
RECORD = "points.json"


def abi_words(points_exe) -> set[str]:
    """The words of an ``rw_hex_points``'s ``--abi`` line, none when it cannot be asked."""
    try:
        probe = subprocess.run([str(points_exe), "--abi"], capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return set()
    return set((probe.stdout or "").split("\n", 1)[0].split("\t"))


def live_series(histories, environ=None) -> list[Path]:
    """The earlier closed frames a live draw's meteogram also covers, in time order; [] outside a live draw."""
    environ = os.environ if environ is None else environ
    if environ.get("WOOF_HEX_LIVE_DRAW") != "1":
        return []
    own = {Path(p).name for p in histories}
    return [Path(p) for p in environ.get(LIVE_POINT_SERIES_ENV, "").split(os.pathsep)
            if p and Path(p).name not in own]


def _kept(path: Path) -> dict:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _hours(meteogram: dict) -> int:
    return len(meteogram.get("lead_hours") or ())


def _dump(record: dict) -> str:
    """The record as JSON with one sounding and one meteogram a line."""
    lines = []
    for key, value in record.items():
        if key in ("soundings", "meteograms"):
            rows = ",\n    ".join(json.dumps(row, ensure_ascii=False) for row in value)
            lines.append(f'  {json.dumps(key)}: [\n    {rows}\n  ]')
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


def place(raw: Path, out_case: Path, start: str, receipt: dict | None, *, requested=None, live: bool = False
          ) -> tuple[list[str], dict]:
    """File one pass's point pictures and profiles under ``<case>/points`` and bring ``points.json`` up to date.

    ``<case>/points/<sounding|meteogram>-<point>/<day>/<file>``.  Every file the record names is named by its path from
    the record's own folder.  THE BREAKAGE THIS PREVENTS (0.7.13): the record named the pictures in the pass's scratch
    folder, which the pass then deleted.

    A live draw adds its hour to the record, and leaves a meteogram that already covers more hours as it is: two hours'
    draws may end in either order."""
    from .render_door import atomic_write_text, folder_lock

    raw, points = Path(raw), Path(out_case) / "points"
    points.mkdir(parents=True, exist_ok=True)
    receipt = dict(receipt or {})
    placed: list[str] = []
    with folder_lock(points, RECORD):
        kept = _kept(points / RECORD) if live else {}
        if kept.get("init") != receipt.get("init"):
            kept = {}
        longer = {row.get("point"): row for row in kept.get("meteograms") or ()}
        stale = {row.get("point") for row in receipt.get("meteograms") or ()
                 if _hours(longer.get(row.get("point")) or {}) > _hours(row)}
        where: dict[str, str] = {}
        for path in sorted(raw.rglob("*")):
            m = _POINT_FILE.match(path.name)
            if m is None or not path.is_file():
                continue
            kind, slug, ymd = m.group(1), m.group(2), m.group(3)
            if kind == "meteogram" and slug in stale:
                continue
            day = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}" if kind == "sounding" else start[:10]
            name = f"{kind}-{slug}/{day}/{path.name}"
            (points / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(points / name))
            where[path.name] = name
            if path.suffix == ".png":
                placed.append(f"points/{name}")
        for row in (*(receipt.get("soundings") or ()), *(receipt.get("meteograms") or ())):
            for key in ("png", "profile", "sharppy"):
                if row.get(key):
                    row[key] = where.get(_file_name(row[key]), row[key])
        rows = {(row.get("point"), row.get("valid")): row
                for row in (*(kept.get("soundings") or ()), *(receipt.get("soundings") or ()))}
        order = {row.get("point"): index for index, row in enumerate(receipt.get("meteograms") or ())}
        receipt["soundings"] = sorted(rows.values(), key=lambda row: (
            str(row.get("valid")), order.get(row.get("point"), len(order))))
        meteograms = {row.get("point"): row for row in receipt.get("meteograms") or ()}
        meteograms.update({point: longer[point] for point in stale})
        receipt["meteograms"] = [*meteograms.values(),
                                 *(row for point, row in longer.items() if point not in meteograms)]
        if requested is not None:
            receipt["requested_point"] = [float(value) for value in requested]
        receipt["files"] = "paths from this file's folder"
        atomic_write_text(points / RECORD, _dump(receipt))
    return placed, receipt


_POINT_FILE = re.compile(r"(sounding|meteogram)_(.+?)_(\d{8})_(\d{2,4})(?:_f\d+(?:h\d{2}m)?)?\.(?:png|json|txt)$")


def _file_name(path) -> str:
    return re.split(r"[\\/]", str(path))[-1]
