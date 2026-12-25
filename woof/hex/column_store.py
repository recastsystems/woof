"""The any-point column store of a hex run: every output hour, from the converted lat-lon frames.

Every run (WOOF-ArWen and hex) writes the tiled compact column store for every output hour, so a
sounding at any point and any hour costs nothing extra. The store is rw-store version 2 (``RWSTORE2``, written by
the engine's ``rw_soundings --columns`` through :func:`woof.soundings.write_columns`; an engine before 2.9.7 writes
the same tiles as ``GPWMCOL1``, which every reader of the store also reads). It needs the 3-D fields, so it is
written from the converted frames of either field set: the render door's (``--field-set full``, its default) and
the export door's. The surface set carries the column too (T, P, PB, QVAPOR, PH, PHB, U, V and W, rw-mpas
``field_set_allows``, in every woof this package runs on, 2.9.7 and newer), so a surface export writes its store.

Files: ``<out>/<domain>/<YYYYMMDDTHHMMSSZ>.wcol``, the frames on whole hours plus the last frame when the run ends
off the hour. ``WOOF_COLUMNS=off`` writes none. An hour whose store write fails is written once more; an hour that
fails twice is named, hour and cause, in the receipt's one ``missing`` line (:func:`missing_line`), and the door
that wrote the store ends with that line and a failed exit status: a run never ends successfully with hours that
have no sounding unless it asked for none.

Point forecasts: an engine with ``rw_soundings`` ABI ``columns-surface-v1`` writes every file with the surface section
(precipitation, sea-level pressure, cloud, gust, CAPE and the rest, from the converted frame by the map renderer's
own functions, the same on the MPAS-physics and ArWen-physics routes), and :func:`write_series` folds a view's hourly
files into ``<out>/<domain>/series.wser`` when the view is finished (the products pass's columns index, the export
door's end), so a whole meteogram at a point is three small reads.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})[_:](\d{2})[_:](\d{2})")

#: What ``rw_soundings --columns`` reads from a converted frame (the module notes), the ground among them.
COLUMN_FIELDS = ("HGT", "T", "P", "PB", "QVAPOR", "PH", "PHB", "U", "V", "W")
#: The ground-level fields ``rw_soundings --columns`` reads beside the columns: a sounding starts from them. A run
#: without a surface layer (the ``none`` suite) writes no 2 m or 10 m fields, so its frames carry none of the last four.
SURFACE_FIELDS = ("PSFC", "T2", "Q2", "U10", "V10")


def absent_fields(frame: Path) -> list[str]:
    """The fields of :data:`COLUMN_FIELDS` and :data:`SURFACE_FIELDS` a converted frame lacks, from its header; ``[]``
    when it cannot be read here (the writer then names the defect itself)."""
    try:
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF
        with NETCDF, Dataset(str(frame)) as dataset:
            names = set(dataset.variables)
    except Exception:  # noqa: BLE001
        return []
    return [name for name in (*COLUMN_FIELDS, *SURFACE_FIELDS) if name not in names]


def left_out_reason(absent) -> str:
    """Why frames lacking ``absent`` have no sounding: said once, never a failure of the door."""
    heights = [name for name in COLUMN_FIELDS if name in absent]
    ground = [name for name in SURFACE_FIELDS if name in absent]
    if heights:
        return (f"the frames carry no column heights ({', '.join(heights)}): the column store is written when "
                "--init is given")
    return (f"the frames carry no {', '.join(ground)}, which a sounding starts from (a run without a surface layer "
            "writes no 2 m or 10 m fields); the maps are drawn")


def engine_writer() -> str | None:
    """Point woof's sounding renderer at the ``rw_soundings`` this distribution resolves, and say which.

    woof reads ``$WOOF_SOUNDINGS`` before its own ladder (a checkout build, its libexec, its staged bundle, its
    on-demand fetch). When it is unset, this sets it to this distribution's own rungs of
    :data:`woof.hex.engines.SOUNDINGS`: ``$WOOF_HEX_RW_SOUNDINGS``, else the copy the wheel bundles in
    woof/hex/libexec (the rung every other bundled engine is read from, before woof's). Returns the path in force,
    or None when this distribution supplies none (a source checkout): woof's own ladder speaks, as before.

    THE BREAKAGE THIS PREVENTS (hex 0.6.2 and the 0.7.0 candidate, a stock pip install with no Rust): no wheel
    carried rw_soundings and woof's on-demand fetch found none, so every ``woof hex render`` rendered its maps and
    exited 1, "DOOR soundings missing for N hour(s): ... RendererUnavailable: the sounding renderer (rw_soundings)
    is not built or not found".
    """
    from .engines import SOUNDINGS, bundled_candidate
    current = os.environ.get(SOUNDINGS.gpuwm_env)
    if current:
        return current
    chosen = next((os.environ[name] for name in SOUNDINGS.env_names if os.environ.get(name)), None)
    if chosen is None:
        bundled = bundled_candidate(SOUNDINGS)
        if not bundled.is_file():
            return None
        chosen = str(bundled)
    os.environ[SOUNDINGS.gpuwm_env] = chosen
    return chosen


def column_frames(frames_meta: list[dict]) -> list[dict]:
    """The converted frames a column store can be written from: those the converter reports none of
    :data:`COLUMN_FIELDS` absent from.

    THE BREAKAGE THIS PREVENTS (woof hex 0.6.2, the README's ``woof hex render`` with the grid file as ``--mesh``
    and no ``--init``): the frames had no terrain (HGT) and no base geopotential (PHB, which the converter takes from
    the init's zgrid alone), the store was attempted anyway, and a render that produced every map ended
    ``COLUMNS ... failed=1: RuntimeError: column store not written: variable not found in WRF file: HGT``."""
    return [meta for meta in frames_meta
            if not set(COLUMN_FIELDS) & set(meta.get("absent_wrf_fields") or ())]


def enabled(environ=None) -> bool:
    value = (os.environ if environ is None else environ).get("WOOF_COLUMNS", "").strip().lower()
    return value not in ("0", "off", "false", "no")


def chosen(frames: list[Path], every_minutes: int = 60) -> list[Path]:
    """The frames on the cadence, plus the last one."""
    frames = sorted(frames, key=lambda p: p.name)
    keep = []
    for f in frames:
        m = _STAMP.search(f.name)
        if m is None or every_minutes <= 0 or ((int(m[2]) * 60 + int(m[3])) % every_minutes == 0 and int(m[4]) == 0):
            keep.append(f)
    if frames and frames[-1] not in keep:
        keep.append(frames[-1])
    return keep


_FRAME = re.compile(r"^wrfout_(d\d{2})_(\d{4})-(\d{2})-(\d{2})_(\d{2})[_:](\d{2})[_:](\d{2})$")


def frame_hour(frame: Path) -> str:
    """The valid time a converted frame's name carries (``2026-11-24 06:00Z``, seconds when not whole), else its name:
    the hour a missing sounding is named by."""
    m = _FRAME.match(Path(frame).name)
    if m is None:
        return Path(frame).name
    return f"{m[2]}-{m[3]}-{m[4]} {m[5]}:{m[6]}" + (f":{m[7]}" if m[7] != "00" else "") + "Z"


def missing_line(receipt: dict | None) -> str | None:
    """The one plain line a door ends with when its store lacks hours: every hour still without a sounding after two
    tries and why (``receipt["failed"]``), or None (every hour written, or ``WOOF_COLUMNS=off``)."""
    failed = (receipt or {}).get("failed") or []
    if not failed:
        return None
    return (f"soundings missing for {len(failed)} hour(s): "
            + "; ".join(f"{row.get('hour') or row.get('frame')}: {row.get('error')}" for row in failed))


def stored(frame: Path, out: Path) -> Path | None:
    """The store file a frame's columns already sit in under ``out`` (``<out>/<domain>/<YYYYMMDDTHHMMSSZ>.wcol``,
    rw-store's own name for the frame's domain and valid time), else None. rw-store writes each file beside and renames
    it in, so a file there is whole."""
    m = _FRAME.match(Path(frame).name)
    if m is None:
        return None
    path = Path(out) / m[1] / f"{m[2]}{m[3]}{m[4]}T{m[5]}{m[6]}{m[7]}Z.wcol"
    return path if path.is_file() and path.stat().st_size > 0 else None


def write_series(out: Path, *, say=print) -> dict:
    """Each fixed grid's point-forecast time series under a view's store ``out`` (``<out>/<dNN>/series.wser``,
    :func:`woof.soundings.write_series`): called once the view's frames are all stored. Returns a receipt (rows per
    grid, seconds) or why none was written; never raises (readers use the hourly files).

    A live draw (WOOF_HEX_LIVE_DRAW=1, set by the live drawers on each draw while the forecast runs: first_look.py
    and the WOOF worker's) is not the view's end and folds nothing; the products pass after the forecast writes each
    series once. THE BREAKAGE THIS PREVENTS (a recorded run, 24 h 128 -> 2 km zoom globe, 97 frames,
    2026-11-15): every live draw rewrote each view's whole series on every core after the frame's last map, the
    globe's growing from 0.3 GB and 10 s to 4.6 GB and 55 s by the 32nd frame, so each draw held its slot longer as
    the run went; draws side by side raced on the same file ("series not written: ... No such file or directory")."""
    started = time.monotonic()
    if not enabled():
        return {"files": 0, "skipped": "WOOF_COLUMNS=off"}
    if os.environ.get("WOOF_HEX_LIVE_DRAW") == "1":
        return {"files": 0, "skipped": "a live draw: the products pass writes the series"}
    if not Path(out).is_dir():
        return {"files": 0, "skipped": "no column store"}
    try:
        from .netcdf_lock import engine_soundings
        engine_series = engine_soundings().write_series
    except (ImportError, AttributeError) as error:
        return {"files": 0, "skipped": f"the engine has no series writer ({error})"}
    engine_writer()
    try:
        rows = engine_series(out, threads=os.cpu_count() or 4)
    except Exception as error:  # a series never fails the door
        receipt = {"files": 0, "error": f"{type(error).__name__}: {error}"[:300],
                   "seconds": round(time.monotonic() - started, 3)}
        say(f"SERIES none out={out}: {receipt['error']}", flush=True)
        return receipt
    written = [r for r in rows if r.get("path")]
    receipt = {"files": len(written), "rows": rows, "bytes": int(sum(r.get("bytes", 0) for r in written)),
               "out": str(out), "seconds": round(time.monotonic() - started, 3)}
    say(f"SERIES files={receipt['files']} bytes={receipt['bytes']} out={out} seconds={receipt['seconds']}"
        + "".join(f" skip[{r['domain']}]={r['skipped']}" for r in rows if r.get("skipped")), flush=True)
    return receipt


def write(frames: list[Path], out: Path, *, field_set: str = "full", say=print) -> dict:
    """Write the store for these converted frames under ``out``; returns a receipt (files, bytes, seconds) or the
    reason none was written.

    A frame whose store file is already in ``out`` keeps it (``kept``). THE BREAKAGE THIS PREVENTS (LAM-vs-zoom
    measurement 2026-10-27, defect 3): a zoom globe's products pass draws
    its whole-run maps over every frame, so it converts every frame again and wrote every frame's store again over the
    ones its live loop had written: 162 s after a 3 h forecast at 3 km (the global and refined-context stores), about
    15 to 20 min after a 24 h one, on one core while the card waited."""
    started = time.monotonic()
    if not enabled():
        return {"files": 0, "skipped": "WOOF_COLUMNS=off"}
    # No refusal of the surface set: it carries every field a sounding reads (the module notes). The refusal that
    # stood here named a breakage that was not true of any engine this door runs on, and kept a surface export (the
    # WOOF site's, every ensemble member's) from writing the store its own frames make.
    picked = chosen([Path(f) for f in frames])
    if not picked:
        return {"files": 0, "skipped": "no frames"}
    kept = [f for f in picked if stored(f, out) is not None]
    todo = [f for f in picked if f not in kept]
    # A frame without the fields a sounding is formed from has none, and the maps it has fields for stand: it is left
    # out and said once, not tried twice and failed. THE BREAKAGE THIS PREVENTS (woof hex 0.7.13, the `none` suite,
    # a 1 h 3 km region and a 1 h 120 km globe, 21 Dec 2026): the frames had no T2, Q2, U10 or V10, every hour's
    # write failed ("variable not found in WRF file: T2"), and the products ended with exit 1, every map drawn.
    absent = {frame: absent_fields(frame) for frame in todo}
    left = [{"frame": str(f), "hour": frame_hour(f), "absent": absent[f]} for f in todo if absent[f]]
    todo = [f for f in todo if not absent[f]]
    reason = left_out_reason({name for row in left for name in row["absent"]}) if left else None
    if reason:
        say(f"COLUMNS left out {len(left)} hour(s): {reason}", flush=True)
    if not todo:
        if not left:
            say(f"COLUMNS files=0 kept={len(kept)} out={out} seconds={round(time.monotonic() - started, 3)}",
                flush=True)
        return {"files": 0, "kept": len(kept), "bytes": 0, "out": str(out),
                "seconds": round(time.monotonic() - started, 3), "failed": [],
                **({"left_out": left, "skipped": reason} if left else {})}
    try:
        from .netcdf_lock import engine_soundings
        write_columns = engine_soundings().write_columns
    except (ImportError, AttributeError) as error:
        return {"files": 0, "kept": len(kept), "skipped": f"the engine has no column store writer ({error})"}
    writer = engine_writer()
    from .engines import does_not_load
    unavailable = does_not_load(writer)
    rows, failed, retried = [], [], []
    for frame in todo:
        if unavailable is not None:
            break
        # THE BREAKAGE THIS PREVENTS (a live cycle, 2026-11-23: 12 whole-globe stores at once on a 384-core box;
        # 17 of 164 writes aborted "has overflowed its stack" and every one worked when run again): an hour that
        # failed once was given up on, and the door ended successfully without its soundings.
        try:
            rows += write_columns(frame, out)
            continue
        except Exception as error:
            if type(error).__name__ == "RendererUnavailable":
                # No sounding program on this install, or one that does not load: no hour of the run can have a store.
                unavailable = str(error).split("[[explain]]")[0].strip()
                break
            first = f"{type(error).__name__}: {error}"[:300]
        say(f"COLUMNS retry {frame_hour(frame)}: {first}", flush=True)
        try:
            rows += write_columns(frame, out)
            retried.append({"frame": str(frame), "hour": frame_hour(frame), "first_error": first})
        except Exception as error:  # named in the receipt's missing line; the door's exit says it
            failed.append({"frame": str(frame), "hour": frame_hour(frame),
                           "error": f"{type(error).__name__}: {error}"[:300], "first_error": first})
    receipt = {"files": len(rows), "kept": len(kept), "bytes": int(sum(r.get("bytes", 0) for r in rows)),
               "out": str(out), "field_set": field_set, "seconds": round(time.monotonic() - started, 3),
               "failed": failed, "retried": retried, "writer": writer, **({"left_out": left} if left else {})}
    if unavailable is not None:
        receipt["unavailable"] = (unavailable if "rw_soundings" in unavailable
                                  else f"the sounding program (rw_soundings) {unavailable}")
        say(f"COLUMNS none: {receipt['unavailable']}", flush=True)
    receipt["missing"] = missing_line(receipt)
    say(f"COLUMNS files={receipt['files']} kept={len(kept)} bytes={receipt['bytes']} out={out} "
        f"seconds={receipt['seconds']}" + (f" retried={len(retried)}" if retried else "")
        + (f" failed={len(failed)}" if failed else ""), flush=True)
    if receipt["missing"]:
        say(f"COLUMNS {receipt['missing']}", flush=True)
    return receipt
