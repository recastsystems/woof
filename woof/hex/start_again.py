"""A start is made again for a land model with other soil layers, by the start door itself.

A forecast can name a land model its start was not made for: RUC steps nine soil layers and the plain start has Noah's four.
The start is then made again from the source file it was made from.

THE BREAKAGE THIS PREVENTS (found 22 Dec 2026, rrfs_v2_dev on `global`, `country` and any start made without the suite): the
start program was run again with a hand-kept list of its options. The list had no word for the options and steps that came
later, so the new start had no cloud water, rain, ice, snow or graupel at all, a skin temperature taken over the coast from
the wrong side (up to 40 K off), and none of the door's later steps (the source soil's own water, lake temperatures, snow
depth, the weight of the condensate). `woof hex init` now makes it, with the choices its record holds and the new land
model, so it is the start that command makes. One that cannot be made whole stops with the command to make it directly.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

#: The start program's options that are the caller's own choices, by the door's names for them.
CHOICES = ("nfglevels", "nfgsoillevels", "extrap-airtemp", "use-spechumd", "theta-adv-order", "coef-3rd-order",
           "virtual-factor", "deep-soil-moisture", "landuse-table", "frac-seaice", "tsk-seaice-threshold", "oned-underflow")
#: What a start took from its source by the record's words for it, and what is lost where a new start does not.
TAKEN = {"first_guess_hydrometeors": ("applied", "the source's cloud water, rain, ice, snow and graupel"),
         "masked_skintemp": ("applied", "skin temperature from the cell's own kind of surface"),
         "condensate_balance": ("enabled", "the weight of cloud and rain in the pressure"),
         # Fetched when a start is made: a forecast on a machine without a network cannot fetch it again.
         "observed_lakes": ("applied", "the observed temperature and ice of the Great Lakes"),
         "observed_snow": ("applied", "the observed snow on the ground over the US")}


class NotWhole(ValueError):
    """The start cannot be made again with everything it had; the text is the reason."""


def soil_choices(arguments: Any) -> dict[str, Any]:
    """The start door's soil options as given, for the start's record."""
    return {name: (str(value) if isinstance(value, Path) else value)
            for name in ("soil_remap", "soil_donor", "soil_contract", "deep_soil_keep_above_m", "deep_soil_model",
                         "deep_soil_donor") if (value := getattr(arguments, name, None)) is not None}


def _recorded(described: Mapping[str, Any] | None, what: str) -> Path | None:
    """The file a record names, or None where it names none. Another file under that name would give another start."""
    from .file_digest import sha256_file
    if not described:
        return None
    path = Path(described["path"])
    if not path.is_file():
        raise NotWhole(f"its {what} {path} has been removed")
    if described.get("sha256") and sha256_file(path) != described["sha256"]:
        raise NotWhole(f"its {what} {path} has changed since")
    return path


def _soil_words(record: Mapping[str, Any], land_surface: str) -> list[str]:
    done, deep = record.get("cold_soil_remap") or {}, record.get("deep_soil_remap")
    chosen = record.get("soil_choices")
    if chosen is None:  # a version before 0.7.15: what its receipts say
        if land_surface == "noah" and done.get("mode") != "off" and not done.get("donor"):
            raise NotWhole("its record does not name the soil analysis a Noah start takes its water from")
        if deep:
            raise NotWhole("its record does not say from which depth its soil came from another source")
        chosen = {"soil_remap": done.get("mode"), "soil_donor": done.get("donor"), "soil_contract": done.get("contract")}
    donor = chosen.get("soil_donor")
    if land_surface == "noah" and donor and not Path(donor).is_file():
        raise NotWhole(f"its soil analysis {donor} has been removed")
    return [word for name, value in chosen.items() if value is not None
            for word in ("--" + name.replace("_", "-"), str(value))]


def _vertical_words(record: Mapping[str, Any], flags: Mapping[str, str]) -> list[str]:
    inputs = record.get("inputs") or {}
    source = record.get("vertical_source") or {}
    try:
        grid, spec = _recorded(inputs.get("grid"), "grid"), _recorded(inputs.get("vertical_spec"), "vertical grid's table")
        gone = None
    except NotWhole as error:
        grid = spec = None
        gone = error
    if grid is not None and spec is not None:
        kept = ((source.get("summary") or {}).get("vertical_cache") or {}).get("dir")
        return ["--grid", str(grid), "--vertical-spec", str(spec), *(["--vertical-cache", kept] if kept else [])]
    # A start made on a file with the vertical grid in it, or whose grid or table is gone: the file the program read. The
    # constructed one is shared by the starts of a mesh, which set its clock, so its digest is no test.
    words = []
    for role in ("capsule", "reference"):
        path = _recorded(inputs.get(role), role) or Path(flags["--" + role])
        if not path.is_file():
            raise gone or NotWhole(f"its vertical grid {path} has been removed")
        words += ["--" + role, str(path)]
    return words


def words(record: Mapping[str, Any], land_surface: str, physics: Mapping[str, Any] | None = None) -> list[str]:
    """The words of `woof hex init` for the start ``record`` describes, on ``land_surface``'s soil layers: by the run's
    suite where ``physics`` names one the door starts, so its aerosols go in where a direct start's do, before the
    condensate's weight moves the pressure. ``--out`` is the caller's."""
    if record.get("blend"):
        # init-source writes a blend's record from its outside half's: everything below would make that half alone.
        raise NotWhole("it is a blend of two sources, and its record says only how the outside one was made")
    argv = list(record.get("engine_argv") or ())
    flags = dict(zip(argv[1::2], argv[2::2]))
    inputs = record.get("inputs") or {}
    lacking = [name for name in ("--static", "--capsule", "--reference", *("--" + name for name in CHOICES))
               if name not in flags]
    if lacking or not inputs.get("met"):
        raise NotWhole("its record does not say how it was made")
    made = ["--met", str(_recorded(inputs["met"], "source file"))]
    static = Path(flags["--static"])
    _recorded({"path": static, **{k: v for k, v in (inputs.get("static") or {}).items() if k == "sha256"}}, "static file")
    made += ["--static", str(static), *_vertical_words(record, flags)]
    for role, flag, what in (("sfc_met", "--sfc-met", "surface file"), ("seaice_met", "--seaice-met", "sea-ice file")):
        path = _recorded(inputs.get(role), what)
        made += [flag, str(path)] if path is not None else []
    if "--start-time" in flags:
        made += ["--start-time", flags["--start-time"]]
    for name in CHOICES:
        made += ["--" + name, flags["--" + name]]
    for role, flag in (("first_guess_hydrometeors", "--first-guess-hydrometeors"), ("masked_skintemp", "--masked-skintemp")):
        asked = (record.get(role) or {}).get("requested")
        made += [flag, asked] if asked else []
    balanced = (record.get("condensate_balance") or {}).get("enabled")
    made += ["--condensate-balance", "yes" if balanced else "no"] if balanced is not None else []
    return [*made, *_soil_words(record, land_surface),
            *(_suite_words(physics or {}, land_surface) or ["--land-surface", land_surface])]


def _suite_words(physics: Mapping[str, Any], land_surface: str) -> list[str]:
    from .errors import MpasPortError
    from .gfs_v17_start import is_gfs_v17
    from .init_physics import init_selection
    suite = physics.get("suite")
    if not suite or is_gfs_v17(physics):  # gfs_v17 makes its own start out of this one
        return []
    picks = [f"{key}={value}" for key, value in (physics.get("overrides") or {}).items()]
    try:
        selection = init_selection(suite, None, overrides=picks or None)
    except (MpasPortError, KeyError, ValueError):
        return []  # a choice only the forecast door reads (a namelist's)
    if selection.get("producer") is not None or selection["land_surface"] != land_surface:
        return []
    return ["--physics-suite", suite, *(word for pick in picks for word in ("--physics", pick))]


def directly(physics: Mapping[str, Any], land_surface: str) -> str:
    """The words that make a start for this run's physics at once."""
    suite = physics.get("suite")
    if not suite:
        return f"--land-surface {land_surface}"
    return " ".join([f"--physics-suite {suite}",
                     *(f"--physics {key}={value}" for key, value in (physics.get("overrides") or {}).items())])


def refusal(source: Path, have: int, land: Mapping[str, Any], physics: Mapping[str, Any], reason: str) -> str:
    return (f"the start {source} has {have} soil levels and {land['land_surface_scheme']} needs {land['n_soil_levels']}; it "
            f"cannot be made again whole: {reason}. Run the `woof hex init` or `woof hex init-source` command that made it "
            f"again with {directly(physics, land['land_surface_scheme'])}, and start from that file")


def make(record: Mapping[str, Any], asked: Sequence[str], folder: Path, *, start_time: str,
         engine: Any = None) -> tuple[Path, dict[str, Any]]:
    """The start of ``record`` made in ``folder`` with ``asked``, its `words` for another land model: the file and the start
    door's own record of it."""
    from . import start_corrections
    from .published_static import ENV
    if "--start-time" not in asked:
        asked = [*asked, "--start-time", start_time]
    out = Path(folder) / "init.nc"
    command: Sequence[str] = [sys.executable, "-m", "woof.hex.cli", "init", *asked, "--out", str(out),
                              *(["--engine", str(engine)] if engine else [])]
    # A published globe keeps the form of the start; one without a record of it was made from the file as stored.
    form = (record.get("published_static") or {}).get("form", "stored")
    # The edge files beside it were made with the repairs it took; a start from before them took none.
    repairs = ",".join((record.get(start_corrections.RECEIPT) or {}).get("applied") or ()) or "none"
    done = subprocess.run(command, capture_output=True, text=True,
                          env={**os.environ, ENV: form, start_corrections.ENV: repairs})
    if done.returncode or not out.is_file():
        said = [line.strip() for line in (done.stderr or done.stdout or "").splitlines() if line.strip()]
        first = max((i for i, line in enumerate(said) if line.startswith("woof hex")), default=len(said) - 1)  # its refusal
        raise NotWhole("woof hex init stopped: " + (" ".join(said[first:]).removeprefix("woof hex: ") if said else
                                                     f"return code {done.returncode}"))
    made = json.loads(Path(f"{out}.provenance.json").read_text(encoding="utf-8"))
    for name, (key, what) in TAKEN.items():
        got = made.get(name) or {}
        if (record.get(name) or {}).get(key) and not got.get(key):
            why = got.get("gap") or got.get("reason") or next(iter(got.get("errors") or ()), None)
            raise NotWhole(f"the new start lacks {what}, which this one has" + (f" ({why})" if why else ""))
    if made.get("published_static"):
        made["published_static"]["chosen_by"] = "the start that is made again"
    return out, made
