"""``--grib2``: a hex forecast as WMO GRIB2 files, by the engine's own exporter.

``woof hex export`` writes each frame of a forecast on a regular grid as a WRF-shaped NetCDF file. With ``--grib2`` the
same frames are then read by ``rw_grib2export``, the exporter behind ``woof export-grib2``, which the engine package
installs: one ``wrfsfc`` file (surface, column and single-level fields) and one ``wrfprs`` file (pressure levels) a valid
time, with a ``manifest.json`` naming every message and every field left out, with its reason. The files of each grid go
to ``<out>/<view>/grib2/``. A ``--field-set surface`` export has no levels, so it gives ``wrfsfc`` alone.

``woof hex global --grib2`` hands the option to its export stage, and ``woof hex forecast --grib2`` runs the export
when the forecast has ended.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

FOLDER = "grib2"
HELP = ("also write GRIB2: one wrfsfc and one wrfprs file a valid time, with a manifest, by the engine's exporter "
        "(`woof export-grib2`)")


def add_argument(parser: argparse.ArgumentParser, *, more: str = "") -> None:
    parser.add_argument("--grib2", action="store_true", help=HELP + more)


def exporter() -> Path:
    """The engine's exporter, or its own words on how to get it. Asked before a long run or a conversion starts."""
    from woof.grib2_live import find_exporter

    from .errors import MpasPortError
    try:
        return find_exporter()
    except (RuntimeError, OSError) as error:
        raise MpasPortError(f"--grib2: {error}") from error


def converter_field_set(field_set: str, grib2: bool, convert_exe: Path) -> str:
    """The set the converter is asked for: with ``--grib2`` the one that adds the surface fields a GRIB2 file carries
    (2 m potential temperature, friction velocity, roughness, snow cover, ground heat flux, vegetation) to ``full`` or
    ``surface``, where the history holds them; a converter older than 0.7.15 has the plain sets only."""
    from .render_door import engine_accepts
    if not grib2 or not engine_accepts(convert_exe, "grib2-surface"):
        return field_set
    return {"full": "grib2", "surface": "grib2-surface"}[field_set]


def write_grids(rows: Sequence[Mapping[str, Any]], out: Path, *, field_set: str, invoke=None) -> list[dict[str, Any]]:
    """Export the delivered frames of each grid; one record a grid for the receipt. A failed export raises: the NetCDF
    files are delivered by then and stay."""
    from woof import grib2_export, grib2_live

    from .errors import MpasPortError
    exe = exporter() if invoke is None else None
    invoke = invoke or (lambda request: grib2_export.invoke(exe, request))
    by_view: dict[str, list[str]] = {}
    for row in rows:
        by_view.setdefault(str(row["view"]), []).append(str(row["frame"]))
    done = []
    for view, frames in by_view.items():
        folder = Path(out) / view / FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        request = {**grib2_live.request_for(sorted(frames), folder),
                   "fields": "surface" if field_set == "surface" else "standard"}
        code = int(invoke(request))
        files = sorted(folder.glob("*.grib2"))
        if code or not files:
            raise MpasPortError(f"--grib2: the exporter ended with {code} and {len(files)} files in {folder}; the NetCDF "
                                f"files of {view} are written")
        done.append({"view": view, "folder": str(folder), "files": len(files),
                     "bytes": sum(path.stat().st_size for path in files), "manifest": str(folder / "manifest.json")})
        print(f"EXPORT GRIB2 {view}: {len(files)} files, {done[-1]['bytes']} bytes in {folder}", flush=True)
    return done


def after_forecast(out: Path, *, detached: bool, run=None) -> int:
    """``forecast --grib2``: export the finished run into ``<out>/export``, as its own process with no card."""
    from .card_lease import CPU_ONLY

    out = Path(out)
    command = ["export", str(out), "--out", str(out / "export"), "--grib2", "--overwrite"]
    argv, log = [sys.executable, "-m", "woof.hex.cli", *command], out / "export.log"
    environment = {**os.environ, **CPU_ONLY}
    print("EXPORT $ woof hex " + " ".join(command), flush=True)
    if not detached:
        return int((run or subprocess.call)(argv, env=environment))
    with log.open("ab") as stream:
        child = (run or subprocess.Popen)(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                          env=environment, start_new_session=True)
    print(f"EXPORT detached pid={child.pid} log={log} out={out / 'export'}", flush=True)
    return 0


def omitted(manifest: Path) -> dict[str, str]:
    """{field: why the file has none of it} of an export's first frame, from its manifest."""
    frames = json.loads(Path(manifest).read_text(encoding="utf-8")).get("frames") or [{}]
    return {row["id"]: row["reason"] for row in frames[0].get("omitted") or []}
