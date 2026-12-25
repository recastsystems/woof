"""What a history file says of the run that wrote it: the program, its versions, the physics and the time step.

Two writers read this module. The default global route (``write_snapshot_netcdf``) puts :func:`frame_header` in every
frame. The MPAS route writes the reference build's own attributes, in its order, and outside exact mode
:func:`native_header` puts the run's words in place of the ones that name the reference build.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Mapping, Sequence

PROGRAM = "woof hex"


def program_versions() -> dict[str, str]:
    """``gpuwm_hex_version`` and ``gpuwm_version``: the installed releases (``unknown`` where a source tree has none)."""
    from . import __version__
    try:
        engine = version("recast-woof")
    except PackageNotFoundError:
        engine = "unknown"
    return {"gpuwm_hex_version": str(__version__), "gpuwm_version": engine}


def command_line(argv: Sequence[str] | None = None) -> str:
    """The command that started the run, as CF's ``history`` wants it. A path keeps its last name only: a file that is
    handed on does not carry the folders of the machine that made it."""
    argv = list(sys.argv if argv is None else argv)
    words = []
    for word in argv[1:]:
        name, equals, value = str(word).partition("=")
        if equals and name.startswith("--"):
            words.append(name + "=" + _last_name(value))
        else:
            words.append(_last_name(str(word)))
    return " ".join([PROGRAM, *words])


def _last_name(text: str) -> str:
    return os.path.basename(text.rstrip("/\\").replace("\\", "/")) or text if ("/" in text or "\\" in text) else text


def duration_text(start: datetime, final: datetime) -> str:
    """MPAS's own spelling of a run length, ``D_HH:MM:SS``."""
    seconds = int(round((final - start).total_seconds()))
    days, seconds = divmod(max(0, seconds), 86400)
    return f"{days}_{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _numerics() -> str:
    from . import numerics
    return numerics.mode()


def frame_header(host: Mapping[str, Any] | None = None, *, dt_seconds: float | None = None) -> dict[str, Any]:
    """The default global route's header: names as an MPAS history spells them (``config_dt``,
    ``config_physics_suite``, ``config_microp_scheme``, ...), read from what this run resolved."""
    host = host or {}
    versions = program_versions()
    out: dict[str, Any] = {
        "source": f"{PROGRAM} {versions['gpuwm_hex_version']} with woof {versions['gpuwm_version']}: MPAS-A dynamics "
                  "on GPUs",
        **versions, "numerics": _numerics()}
    if dt_seconds is not None:
        out["config_dt"] = float(dt_seconds)
    physics = host.get("physics")
    convection = (host.get("convection") or {}).get("scheme") if isinstance(host.get("convection"), Mapping) else None
    if physics is not None:
        suite = getattr(physics, "suite", None)
        if suite:
            out["config_physics_suite"] = str(suite)
        for name, scheme in dict(getattr(physics, "selectors", None) or {}).items():
            # "auto" is a rule, not a scheme: the file names what the rule chose for this mesh.
            if name == "config_convection_scheme" and str(scheme) == "auto" and convection:
                scheme = convection
            out[str(name)] = str(scheme)
    elif convection:
        out["config_convection_scheme"] = str(convection)
    return out


def native_header(config: Any, *, start: datetime, final: datetime, argv: Sequence[str] | None = None) -> dict[str, Any]:
    """What an MPAS-route run outside exact mode says in place of the reference build's words; ``{}`` in exact mode.

    THE BREAKAGE THIS PREVENTS (0.7.13, a default regional run of 6 h): its files said ``source = "MPAS"``,
    ``git_version = "v8.4.2-dirty"``, ``history = "mpirun -n 1 ./atmosphere_model"`` and ``config_run_duration =
    "5_00:00:00"``, so a reader took them for a five-day run of the processor build."""
    if getattr(config, "mode", "exact") == "exact":
        return {}
    versions = program_versions()
    out: dict[str, Any] = {
        "source": f"{PROGRAM} {versions['gpuwm_hex_version']}",
        "git_version": f"{PROGRAM}-{versions['gpuwm_hex_version']}",
        "history": command_line(argv)[:512],
        "config_run_duration": duration_text(start, final),
        **versions, "numerics": _numerics(), "physics_mode": str(config.mode)}
    corrections = sorted(getattr(config, "corrections", ()) or ())
    out["physics_corrections"] = (" ".join(corrections) or "none")[:512]
    skipped = sorted(getattr(config, "correct_skip", ()) or ())
    if skipped:
        out["physics_corrections_left_out"] = " ".join(skipped)[:512]
    return out


__all__ = ["PROGRAM", "command_line", "duration_text", "frame_header", "native_header", "program_versions"]
