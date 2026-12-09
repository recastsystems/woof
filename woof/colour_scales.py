"""The colour scales of a run's maps: held for the run, or set by the user.

HELD FOR THE RUN (the default).  The renderer chooses the colour scale of a
map whose scale follows its field (2 m temperature on a nest, an isobaric
temperature outside its standard ladder, a surface wind past its ladder's
top) ONCE, from the first frame it draws, and draws every later frame of the
run on the same scale.  The scales are kept in ``<run folder>/colour-scales/``
(one JSON file per product and grid), so every renderer process of a run
reads them: the frames drawn as they land, the first-frame render, the
end-of-run batch and a retry.  Grids of 250 km or less share one scale per
product, so the nests' loops compare colour for colour.  Nothing waits for a
later frame, so maps drawn while the forecast runs need nothing more.  A later
frame whose field leaves the held range takes the end colours under the
colour bar's arrows; the bar states the range.

THE DEFECT THIS CLOSES: from 3.0.2 each frame chose its own 2 m temperature
range, so a loop of a narrow-range nest (a 333 m nest of the 1 Feb 2026
Florida freeze) switched between the standard -60..120 F scale and a
shortened one, and one temperature changed colour from frame to frame.

SET BY THE USER (opt-in).  ``--scale PRODUCT=MIN:MAX[:STEP]`` draws a product
on a fixed range in the units its colour bar shows (the standard colours
spread over the range, arrows at both ends); ``--scale PRODUCT=standard``
keeps the product's standard scale with nothing fitted; ``--scale
all=standard`` does that for every product.  Repeat the option for more
products.  ``woof render``, ``woof go``, ``woof run`` and ``woof
downscale`` take it; ``RUSTWX_SCALES`` is the environment spelling (terms
separated by ``;``), and the Python calls
:func:`woof.render.render_wrfouts_rust` and
:func:`woof.render.render_series_rust` take ``scales=[...]``.
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path

#: The renderer's environment name for user scales
#: (``rustwx_products::plot_design::SCALES_ENV``).
SCALES_ENV = "RUSTWX_SCALES"

#: The renderer's environment name for the folder a run holds its scales in
#: (``rustwx_products::plot_design::SCALE_HOLD_ENV``).
SCALE_HOLD_ENV = "RUSTWX_SCALE_HOLD"

#: The held scales' folder inside a run folder.
HOLD_FOLDER = "colour-scales"

#: The most bands a user range may be cut in (the renderer's own limit).
MAX_BANDS = 1000

_PRODUCT = re.compile(r"[A-Za-z0-9_.:/-]+")

HELP = ("draw PRODUCT on a fixed colour scale, in the units its colour bar "
        "shows: PRODUCT=MIN:MAX (about 20 bands), PRODUCT=MIN:MAX:STEP, or "
        "PRODUCT=standard for its standard scale with nothing fitted "
        "(all=standard: every product).  Repeat for more products, e.g. "
        "--scale 2m_temperature=25:55:1.  Without it a map whose scale "
        "follows its field is held, for the whole run, on the scale its "
        "first frame set (<run folder>/colour-scales)")


def parse_scale(text: str) -> str:
    """One ``--scale`` term, checked; its canonical spelling.

    Refuses, by the value it names, anything the renderer would refuse:
    no ``=``, a product name with other characters, a range that is not
    two or three numbers, a maximum not above the minimum, a step that is
    not positive, wider than the range, or cuts more than 1000 bands,
    ``all`` with a range.
    """

    term = str(text).strip()
    product, sep, value = term.partition("=")
    product, value = product.strip(), value.strip()
    if not sep:
        raise ValueError(f"--scale {term!r}: give PRODUCT=MIN:MAX[:STEP] or "
                         "PRODUCT=standard")
    if not product or not _PRODUCT.fullmatch(product):
        raise ValueError(f"--scale {term!r}: {product!r} is not a product name")
    if value.lower() == "standard":
        return f"{product}=standard"
    if product == "all":
        raise ValueError(f"--scale {term!r}: all takes only `standard` "
                         "(products have different units)")
    parts = [part.strip() for part in value.split(":")]
    if len(parts) not in (2, 3):
        raise ValueError(f"--scale {term!r}: {value!r} is not MIN:MAX, "
                         "MIN:MAX:STEP or standard")
    names = ("minimum", "maximum", "step")
    numbers = []
    for name, part in zip(names, parts):
        try:
            number = float(part)
        except ValueError:
            number = math.nan
        if not math.isfinite(number):
            raise ValueError(f"--scale {term!r}: the {name} {part!r} is not a number")
        numbers.append(number)
    low, high = numbers[0], numbers[1]
    if not high > low:
        raise ValueError(f"--scale {term!r}: the maximum {parts[1]} is not "
                         f"above the minimum {parts[0]}")
    if len(numbers) == 3:
        step = numbers[2]
        if not step > 0:
            raise ValueError(f"--scale {term!r}: the step {parts[2]} is not positive")
        bands = (high - low) / step
        if bands > MAX_BANDS + 1e-9:
            raise ValueError(f"--scale {term!r}: a step of {parts[2]} cuts "
                             f"{bands:.0f} bands; at most {MAX_BANDS}")
        if bands < 1 - 1e-9:
            raise ValueError(f"--scale {term!r}: the step {parts[2]} is wider "
                             f"than the range {parts[0]}..{parts[1]}")
    return f"{product}={':'.join(parts)}"


def _argument(text: str) -> str:
    try:
        return parse_scale(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def add_argument(parser) -> None:
    """``--scale``, repeatable, on a door that draws maps."""

    parser.add_argument("--scale", action="append", default=None,
                        type=_argument, dest="scale",
                        metavar="PRODUCT=MIN:MAX[:STEP]|PRODUCT=standard",
                        help=HELP)


def canonical(scales) -> list[str]:
    """``scales`` (terms, or one ``;``-separated string) checked, in order.

    The same product twice is refused, as the renderer refuses it.
    """

    if scales is None:
        return []
    if isinstance(scales, str):
        scales = [term for term in scales.split(";") if term.strip()]
    terms = [parse_scale(term) for term in scales]
    seen: set[str] = set()
    for term in terms:
        product = term.partition("=")[0]
        if product in seen:
            raise ValueError(f"--scale names {product!r} more than once")
        seen.add(product)
    return terms


def products(scales) -> list[str]:
    """The product names ``scales`` set (``all`` excluded)."""

    return [term.partition("=")[0] for term in canonical(scales)
            if term.partition("=")[0] != "all"]


def environment(env: dict, *, scales=None, hold=None) -> dict:
    """``env`` with the renderer told the user's scales and the run's hold.

    ``scales`` None leaves any inherited :data:`SCALES_ENV` (a ``woof
    go --scale`` above this render) as it is.  ``hold`` is the run folder's
    scale folder; an explicit :data:`SCALE_HOLD_ENV` in ``env`` is kept.
    """

    env = dict(env)
    terms = canonical(scales)
    if terms:
        env[SCALES_ENV] = ";".join(terms)
    if hold is not None and not env.get(SCALE_HOLD_ENV):
        env[SCALE_HOLD_ENV] = str(Path(hold))
    return env


def hold_folder(run_dir) -> Path:
    """Where a run folder keeps its held scales."""

    return Path(run_dir) / HOLD_FOLDER


#: The held scales a downscaled child takes from its parent run: the ones
#: every grid of 250 km or less shares (``<product>.small-grids.json``).
SHARED_SMALL_GRID_SUFFIX = ".small-grids.json"


def parent_hold_folder(parent_frame) -> Path | None:
    """The held scales of the run that wrote ``parent_frame``, or None.

    A forecast's frames sit in ``<run>/chain/run/wrfout`` and its maps in
    ``<run>/chain/png``; a downscaled child's frames sit in its ``--out``
    with its maps in ``<out>/png``.  The nearest ``png/colour-scales``
    folder at most three levels above the frame is that run's.
    """

    folder = Path(parent_frame).resolve().parent
    for candidate in (folder, *list(folder.parents)[:3]):
        hold = candidate / "png" / HOLD_FOLDER
        if hold.is_dir():
            return hold
    return None


def seed_from_parent(parent_frame, child_render_dir) -> list[Path]:
    """Give a downscaled child its parent run's shared small-grid scales.

    Breakage it prevents (the reporter's 1 Feb 2026 Florida freeze, 333 m
    child of a 1 km nest): a child is a run of its own, so it chose its own
    2 m temperature scale (0..75 F) while its 1 km parent held 20..95 F,
    and the parent's and child's loops, shown side by side or overlaid,
    gave one temperature two colours.  The child now starts from the
    parent's held ``*.small-grids.json`` scales, so a nest and the finer
    grid cut from it compare colour for colour; a parent with no small
    grid (nothing held there) leaves the child to choose its own, and a
    scale the child already holds is kept.  ``--scale`` still wins over
    both.  Returns the files written.
    """

    source = parent_hold_folder(parent_frame)
    if source is None:
        return []
    target = hold_folder(child_render_dir)
    written = []
    for held in sorted(source.glob("*" + SHARED_SMALL_GRID_SUFFIX)):
        destination = target / held.name
        if destination.exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        partial = target / f".{held.name}.{os.getpid()}.seed"
        partial.write_bytes(held.read_bytes())
        try:
            os.link(partial, destination)
        except FileExistsError:
            pass
        else:
            written.append(destination)
        finally:
            partial.unlink(missing_ok=True)
    return written


def environment_error() -> str | None:
    """Why :data:`SCALES_ENV` in this process's environment is refused, or None.

    Breakage it prevents: the renderer refuses a malformed value before it
    does anything, its ``--help`` probe included, so a malformed
    ``RUSTWX_SCALES`` reached the user as "the renderer ... failed its
    contract check ... corrupt, stale, or built for another platform".
    """

    value = os.environ.get(SCALES_ENV)
    if not value:
        return None
    try:
        canonical(value)
    except ValueError as error:
        return f"{SCALES_ENV}={value!r} is refused: {error}"
    return None


def check_environment() -> None:
    """Refuse, by name, a malformed :data:`SCALES_ENV` (``ValueError``)."""

    problem = environment_error()
    if problem is not None:
        raise ValueError(problem)


def install(args) -> None:
    """A door's ``--scale`` terms into this process's environment.

    Every render this process starts (the frames drawn as they land, the
    first frame, the end-of-run batch) inherits them.  No ``--scale``
    leaves the environment as it is; on a door that draws maps a malformed
    :data:`SCALES_ENV` it would hand on is refused here, by name, exit 2,
    before anything runs (every map of the run would fail on it).
    """

    terms = canonical(getattr(args, "scale", None))
    if terms:
        os.environ[SCALES_ENV] = ";".join(terms)
        return
    if hasattr(args, "scale"):
        problem = environment_error()
        if problem is not None:
            import sys

            command = getattr(args, "command", None)
            print(f"woof {command}: {problem}" if command else f"woof: {problem}",
                  file=sys.stderr)
            raise SystemExit(2)


def active_terms() -> list[str]:
    """The user scales this process's renders will use (the environment's)."""

    try:
        return canonical(os.environ.get(SCALES_ENV) or None)
    except ValueError:
        return []


def unused_notice(scales, written) -> str | None:
    """A note naming each ``--scale`` product no picture was drawn for.

    ``written`` are the pictures' paths; the product is a folder of the
    picture layout (``<domain>/<product>/<day>/``) or, in the flat layout,
    part of the file name.
    """

    names = products(scales)
    if not names:
        return None
    pictures = [Path(path) for path in written]
    unused = [name for name in names
              if not any(name in path.parts or f"_{name}" in path.name
                         for path in pictures)]
    if not unused:
        return None
    return ("--scale names " + ", ".join(repr(name) for name in unused)
            + ", which this render drew no picture of (a product name is a "
            "folder name under the domain, e.g. 2m_temperature)")
