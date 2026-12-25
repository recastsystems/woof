"""The physics tables the two engines share: one copy on the disk, fetched together, with their size said first.

woof keeps its tables under its own folders (``~/.woof/tables``, ``~/.cache/woof/gfs_v17``) and this package under
``~/.cache/gpuwm-hex/physics-resources``, and both name them by SHA-256.

THE BREAKAGES THIS ENDS (woof hex 0.7.13): a global forecast and then an ``hrrrv5`` region downloaded and stored the
same 973 MB of TEMPO tables twice, and the first ``gfs_v17`` forecast fetched two aerosol files of 1 GB each one after
the other, with neither size nor progress.
"""
from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Mapping


def _say(text: str) -> None:
    print(f"woof hex: {text}", file=sys.stderr, flush=True)


def _offline() -> bool:
    return os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "on", "true", "yes")


def adopt(rows: Iterable[Mapping[str, Any]], *, log: Callable[[str], None] | None = None) -> list[str]:
    """Put a table that is already on this machine where it is wanted; returns the names adopted.

    A row names ``name``, ``bytes``, ``sha256``, ``target`` and ``held`` (paths the other engine would keep it at).  Only
    a file whose bytes match the pin is taken, as a hard link where the disk allows it, so nothing is stored twice."""
    from .mpasphys.resources_build import sha256_file
    from .pinned_fetch import link_or_copy, size_words
    adopted: list[tuple[str, int, Path]] = []
    for row in rows:
        target = Path(row["target"])
        if target.is_file():
            continue
        for held in row["held"]:
            held = Path(held)
            try:
                if held.stat().st_size != row["bytes"] or sha256_file(held) != row["sha256"]:
                    continue
                link_or_copy(held, target)
            except OSError:
                continue
            adopted.append((row["name"], row["bytes"], held.parent))
            break
    if adopted:
        (log or _say)(f"{', '.join(name for name, _, _ in adopted)} ({size_words(sum(size for _, size, _ in adopted))}) "
                      f"{'is' if len(adopted) == 1 else 'are'} already on this machine in "
                      f"{', '.join(dict.fromkeys(str(folder) for _, _, folder in adopted))}: used, not downloaded again")
    return [name for name, _, _ in adopted]


def engine_table_paths(name: str) -> list[Path]:
    """Where woof keeps a TEMPO table of this name."""
    try:
        from woof.tempo_assets import tempo_table_root
        return [Path(tempo_table_root()) / name]
    except ImportError:
        return []


def hex_table_path(name: str, sha256: str, cache: Path | None = None) -> Path:
    """Where this package's RRFS suites keep a table."""
    from .mpasphys.resources_build import default_cache
    return (Path(cache) if cache is not None else default_cache()) / "rrfs-tables" / sha256 / name


def ensure_tempo_tables() -> Path:
    """woof's TEMPO tables, verified: the ones an ``hrrrv5`` forecast already brought are used before a download."""
    tempo_assets = import_module("woof.tempo_assets")
    pinned = getattr(tempo_assets, "TEMPO_TABLE_ASSETS", ())
    if pinned:
        root = Path(tempo_assets.tempo_table_root())
        adopt([{"name": asset.filename, "bytes": asset.bytes, "sha256": asset.sha256, "target": root / asset.filename,
                "held": [hex_table_path(asset.filename, asset.sha256)]} for asset in pinned])
    return tempo_assets.ensure_tempo_tables()


# ---------------------------------------------------------------- gfs_v17


def _folders(*names: str) -> list[Path]:
    return [Path(value).expanduser() for value in (os.environ.get(name, "").strip() for name in names) if value]


def _in(folder: Path, entry: Mapping[str, Any]) -> bool:
    return any((folder / name).is_file() for name in (entry["runtime_name"], *entry.get("aliases", ())))


def gfs_v17_wanted(year: int, months: Iterable[int]) -> list[dict[str, Any]]:
    """The gfs_v17 tables of a start in ``year`` whose aerosol comes from ``months`` that are not on this machine yet.

    Rows as :func:`woof.hex.mpasphys.resources_build.fetch_pinned` takes them, from the engine's own manifest.  A folder
    the environment names (``WOOF_GFS_RADIATION_DATA``, ``WOOF_GFS_PHOTOCHEM_DIR``, ``WOOF_GFS_MERRA2_DIR``) is the
    engine's to resolve: what it covers is left out."""
    from woof.core import gfs_radiation_fix as grf
    if not hasattr(grf, "load_radiation_fix_manifest"):
        return []
    manifest = grf.load_radiation_fix_manifest()
    dest = Path(grf.default_gfs_v17_cache_dir())
    own = _folders("WOOF_GFS_RADIATION_DATA", "WOOF_GFS_FIX_DIR")
    entries = [] if own else list(manifest["radiation_files"])
    by_year = getattr(grf, "co2_by_year_entry", lambda *_, **__: None)(year, manifest=manifest)
    if by_year is not None and not own:
        entries.append(by_year)
    if not own and not _folders("WOOF_GFS_PHOTOCHEM_DIR"):
        entries += manifest["photochem_files"]
    aerosol = _folders("WOOF_GFS_MERRA2_DIR") + own
    wanted_months = {int(month) for month in months}
    entries += [entry for entry in manifest["merra2_files"]
                if int(entry["month"]) in wanted_months and not any(_in(folder, entry) for folder in aerosol)]
    base = os.environ.get("WOOF_GFS_RADIATION_URL_BASE", "").strip()
    return [{"name": entry["runtime_name"], "sha256": entry["sha256"], "bytes": entry["bytes"],
             "url": base.rstrip("/") + "/" + entry["noaa_key"] if base else entry["url"],
             "target": dest / entry["runtime_name"]}
            for entry in entries if not (dest / entry["runtime_name"]).is_file()]


def fetch_gfs_v17(year: int, months: Iterable[int], *, log: Callable[[str], None] | None = None) -> int:
    """Download what :func:`gfs_v17_wanted` lists, all of it at once; returns the bytes brought.

    The engine verifies the files afterwards and stages whatever this left to it (a mirror folder, a refused download).
    Off where the engine's own fetch is off (``WOOF_OFFLINE``, ``WOOF_GFS_RADIATION_AUTO_FETCH=0``)."""
    say = log or _say
    base = os.environ.get("WOOF_GFS_RADIATION_URL_BASE", "").strip()
    if (_offline() or os.environ.get("WOOF_GFS_RADIATION_AUTO_FETCH", "").strip().lower() in ("0", "off", "false", "no")
            or (base and not base.lower().startswith(("http://", "https://")))):
        return 0
    rows = gfs_v17_wanted(year, months)
    if not rows:
        return 0
    from .file_lock import held
    from .mpasphys.resources_build import PhysicsResourceError, fetch_pinned
    from .pinned_fetch import size_words
    folder = Path(rows[0]["target"]).parent
    size = sum(row["bytes"] for row in rows)
    aerosol = sum(row["bytes"] for row in rows if row["name"].startswith("merra2"))
    say(f"gfs_v17: downloading {len(rows)} table{'s' if len(rows) > 1 else ''}, {size_words(size)}, once, into {folder}"
        + (f" ({size_words(aerosol)} of it is NASA's aerosol climatology for the start's months)" if aerosol else ""))
    try:
        with held(folder / ".hex-fetch.lock"):
            fetch_pinned(rows, log=say, progress="gfs_v17 tables")
    except PhysicsResourceError as error:
        say(f"gfs_v17: {error}; what came is kept, and the engine's own download is tried")
        return 0
    return size


def gfs_v17_state() -> dict[str, Any]:
    """What a ``gfs_v17`` forecast reads and what of it is on this machine, without a download or a hash.

    ``small`` and ``tempo`` hold (files missing, files in all, bytes missing), ``months`` the aerosol months here and
    ``month_bytes`` what one of them takes (a start reads two)."""
    tempo_assets = import_module("woof.tempo_assets")
    from woof.core import gfs_radiation_fix as grf
    manifest = grf.load_radiation_fix_manifest()
    dest = Path(grf.default_gfs_v17_cache_dir())
    own = _folders("WOOF_GFS_RADIATION_DATA", "WOOF_GFS_FIX_DIR")

    def here(entry, folders):
        return (dest / entry["runtime_name"]).is_file() or any(_in(folder, entry) for folder in folders)

    small = [(entry["bytes"], here(entry, own + (_folders("WOOF_GFS_PHOTOCHEM_DIR") if group == "photochem_files" else [])))
             for group in ("radiation_files", "photochem_files") for entry in manifest[group]]
    root = Path(tempo_assets.tempo_table_root())
    tempo = [(asset.bytes, (root / asset.filename).is_file() or hex_table_path(asset.filename, asset.sha256).is_file())
             for asset in tempo_assets.TEMPO_TABLE_ASSETS]
    aerosol = _folders("WOOF_GFS_MERRA2_DIR") + own

    def count(rows):
        return (sum(not found for _, found in rows), len(rows), sum(size for size, found in rows if not found))
    return {"folder": str(dest), "tempo_folder": str(root), "small": count(small), "tempo": count(tempo),
            "months": sorted(int(entry["month"]) for entry in manifest["merra2_files"] if here(entry, aerosol)),
            "month_bytes": max(entry["bytes"] for entry in manifest["merra2_files"])}
