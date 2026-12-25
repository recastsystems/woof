"""``woof hex sounding RUN --point LAT,LON``: the full sounding window at any place, from what a run already stored.

Every run stores the whole column of every grid it draws, every output hour (woof.hex.column_store), so a sounding
anywhere needs no history file and no new forecast. THE GAP THIS FILLS (0.7.13): nothing in this package read that
store and no page said it could be read; ``woof soundings`` on a global run's folder ended in a Python error.

The point is drawn from the finest grid that covers it (``columns-index.json``: a zoom globe's fine region before the
continent, the continent before the globe) by the engine's own ``woof soundings`` (:mod:`woof.soundings`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .point_products import positive_hours


def _point(text: str) -> str:
    """``LAT,LON``, ``NAME@LAT,LON`` (as ``--points``) or ``NAME=LAT,LON``, in the engine's spelling."""
    from woof.soundings import point
    try:
        name, at, place = text.rpartition("@")
        value = point(f"{name}={place}" if at else text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return f"{value['label']}={value['lat']},{value['lon']}"


def _no_store(run: Path) -> str:
    return (f"{run} holds no stored columns (columns-index.json with its .wcol files), which a run writes with its maps. "
            "A forecast run with --no-products or WOOF_COLUMNS=off has none: woof hex products draws both from its "
            "history files.")


def run_sounding(args: argparse.Namespace) -> int:
    from .column_store import engine_writer
    from .netcdf_lock import engine_soundings
    soundings = engine_soundings()
    from .engine_pin import gpuwm_requirement

    run = Path(args.run).expanduser()
    if not run.exists():
        print(f"woof hex sounding: there is no folder {run}", file=sys.stderr)
        return 2
    if not hasattr(soundings, "views"):
        print(f"woof hex sounding: this woof cannot read a run of several grids; install a newer one "
              f"(pip install -U '{gpuwm_requirement()}')", file=sys.stderr)
        return 2
    engine_writer()
    settings = {}
    for value in args.setting:
        key, sep, word = value.partition("=")
        if not sep:
            print(f"woof hex sounding: --setting takes KEY=VALUE, not {value!r}", file=sys.stderr)
            return 2
        settings[key] = word
    out = Path(args.out).expanduser() if args.out else (run if run.is_dir() else run.parent) / "soundings"
    try:
        if not soundings.views(run):
            print(f"woof hex sounding: {_no_store(run)}", file=sys.stderr)
            return 2
        manifest = soundings.render_run(run, points=args.point, out=out, modes=("mean",), domain=args.grid,
                                        interval_minutes=max(1, round(args.every_hours * 60)), settings=settings,
                                        threads=args.threads)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"woof hex sounding: {error}", file=sys.stderr)
        return 2
    document = json.loads(Path(manifest).read_text(encoding="utf-8"))
    for row in document["pictures"]:
        picture = Path(row["png"])
        print(picture if picture.is_absolute() else Path(manifest).parent / picture)
    grids = sorted({row["view"] for row in document["pictures"]})
    print(f"{len(document['pictures'])} sounding(s) from {', '.join(grids)}; each picture has its levels and indices "
          "beside it as .json")
    for row in document.get("not_drawn", ()):
        print(f"not drawn: {row['point'] or 'every point'}: {row['reason']}")
    return 0


def add_sounding_parser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "sounding", aliases=["soundings"],
        help="draw the full sounding window at any place, from a run's stored columns",
        description="The full sounding window (skew-T, hodograph, parcels, indices) at any place and every stored hour of "
                    "a finished or running forecast, from the columns the run stored with its maps: no history file is "
                    "read. Each place is drawn from the finest grid that covers it.")
    parser.add_argument("run", metavar="RUN", help="the run's folder (or any folder in it that holds columns-index.json)")
    parser.add_argument("--point", action="append", required=True, type=_point, metavar="LAT,LON",
                        help="the place: LAT,LON or NAME@LAT,LON; repeat for more")
    parser.add_argument("--every-hours", type=positive_hours, default=1.0, metavar="H",
                        help="hours between soundings (default: 1, every stored hour of an hourly run)")
    parser.add_argument("--grid", metavar="NAME", help="draw from this grid (global, north-america, refined-core, ...) "
                        "instead of the finest one that covers the place")
    parser.add_argument("--out", metavar="DIR", help="where the pictures go (default: RUN/soundings)")
    parser.add_argument("--setting", action="append", default=[], metavar="KEY=VALUE",
                        help="a setting of the sounding window, such as theme=light or sm=user; repeat")
    parser.add_argument("--threads", type=int, default=4, help="processor threads (default 4)")
    parser.set_defaults(handler=run_sounding)
