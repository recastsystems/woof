"""Deterministic manifest, verification, resolution, and on-demand staging for GFS v17 NOAA fix files.

All 17 RRTMGP/CO2/solar/GOCART-optics files, 2 photochemistry forcing .f77 files, and 12 monthly
MERRA-2 aerosol climatology files live in the fetched tier (``woof/data/gfs_v17/radiation_fix_manifest.v1.json``)
so ``woof`` and ``recast-woof-data`` wheels stay below PyPI's 100 MB cap and redistribute no NOAA fix files.

Kept separate from ``woof/core/gfs_radiation.py`` so the forward radiation module stays byte for byte as the
generated radiation twin pins it by sha256 (``woof/ad/gfs_v17/radiation/twin.py``).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from woof.fetch_endpoints import TRANSIENT_ATTEMPTS, TRANSIENT_WAIT_LIMIT_S, retry_delay
from woof.filesystem_paths import replace_file_with_retry

GFS_RADIATION_MANIFEST_SCHEMA = "gpuwm-gfs-v17-radiation-fix-v1"
GFS_RADIATION_OPTICS_FILES = (
    "optics_BC.dat", "optics_DU.dat", "optics_OC.dat", "optics_SS.dat", "optics_SU.dat",
)
GFS_RADIATION_FILES = (
    "rrtmgp-data-lw-g128-210809.nc", "rrtmgp-data-sw-g112-210809.nc",
    "rrtmgp-cloud-optics-coeffs-lw.nc", "rrtmgp-cloud-optics-coeffs-sw.nc",
    "solarconstant_noaa_an.txt", "co2monthlycyc.txt",
) + tuple(f"co2historicaldata_{y}.txt" for y in range(2020, 2026)) + GFS_RADIATION_OPTICS_FILES
GFS_PHOTOCHEM_FILES = (
    "ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77",
    "global_h2o_pltc.f77",
)
_CORE_RADIATION_FILES = frozenset((
    "rrtmgp-data-lw-g128-210809.nc", "rrtmgp-data-sw-g112-210809.nc",
    "rrtmgp-cloud-optics-coeffs-lw.nc", "rrtmgp-cloud-optics-coeffs-sw.nc",
    "solarconstant_noaa_an.txt",
) + GFS_RADIATION_OPTICS_FILES)
_AER_TIME = (15.5, 45.0, 74.5, 105.0, 135.5, 166.0, 196.5, 227.5, 258.0, 288.5, 319.0, 349.5, 380.5)


def manifest_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "gfs_v17" / "radiation_fix_manifest.v1.json"


def load_radiation_fix_manifest(path: str | Path | None = None) -> dict:
    target = manifest_path() if path is None else Path(path)
    doc = json.loads(target.read_text(encoding="utf-8"))
    if doc.get("schema") != GFS_RADIATION_MANIFEST_SCHEMA:
        raise ValueError(f"{target}: expected schema {GFS_RADIATION_MANIFEST_SCHEMA!r}, got {doc.get('schema')!r}")
    return doc


def default_gfs_v17_cache_dir() -> Path:
    """Default cache folder for all fetched GFS v17 NOAA fix files: ``<WOOF_CACHE_DIR or ~/.cache/gpuwm>/gfs_v17``."""
    root = os.environ.get("WOOF_CACHE_DIR", "").strip()
    base = Path(root).expanduser() if root else Path.home() / ".cache" / "woof"
    return base / "gfs_v17"


def default_radiation_cache_dir() -> Path:
    return default_gfs_v17_cache_dir()


def hex_radiation_cache_dir() -> Path:
    root = os.environ.get("WOOF_HEX_CACHE_ROOT", "").strip()
    base = Path(root).expanduser() if root else Path.home() / ".cache" / "woof hex"
    return base / "gfs-fix" / "radiation"


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_entry(runtime_name: str, *, manifest: dict | None = None) -> dict | None:
    doc = load_radiation_fix_manifest() if manifest is None else manifest
    for group in ("radiation_files", "photochem_files", "merra2_files", "wheel_files", "co2_by_year_files"):
        for entry in doc.get(group, ()):
            if entry.get("runtime_name") == runtime_name or runtime_name in entry.get("aliases", ()):
                return entry
    return None


def _refusal_context(entry: dict | None, runtime_name: str, cache_dir: Path, env_var: str) -> str:
    url = entry["url"] if entry and entry.get("url") else "https://noaa-nws-global-pds.s3.amazonaws.com/fix/"
    return (
        f"file={runtime_name}, url={url}, cache={cache_dir}, "
        f"override_env={env_var}"
    )


def verify_fix_file(path: str | Path, runtime_name: str, *, manifest: dict | None = None,
                    env_var: str = "WOOF_GFS_RADIATION_DATA") -> str:
    p = Path(path)
    entry = manifest_entry(runtime_name, manifest=manifest)
    ctx = _refusal_context(entry, runtime_name, p.parent, env_var)
    if not p.is_file():
        raise FileNotFoundError(f"GFS v17 fix file missing ({ctx})")
    if entry is None:
        return str(p)
    expected_bytes = entry.get("bytes")
    actual_bytes = p.stat().st_size
    if expected_bytes is not None and actual_bytes != expected_bytes:
        raise ValueError(
            f"GFS v17 fix file size mismatch at {p}: got {actual_bytes} B, expected {expected_bytes} B ({ctx})"
        )
    expected_sha = entry.get("sha256")
    if expected_sha:
        actual_sha = _file_sha256(p)
        if actual_sha != expected_sha:
            raise ValueError(
                f"GFS v17 fix file SHA-256 mismatch at {p}: got {actual_sha}, expected {expected_sha} ({ctx})"
            )
    return str(p)


def _offline() -> bool:
    return os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "on", "true", "yes")


def _auto_fetch_enabled() -> bool:
    if _offline():
        return False
    if os.environ.get("WOOF_GFS_RADIATION_AUTO_FETCH", "").strip().lower() in ("0", "off", "false", "no"):
        return False
    return True


def _skip_verify() -> bool:
    return os.environ.get("WOOF_GFS_RADIATION_SKIP_VERIFY", "").strip().lower() in ("1", "true", "yes")


def resolve_radiation_data_dir(explicit: str | Path | None = None) -> str:
    """Read-only folder resolution for GFS v17 radiation tables (local env wins, else ``~/.cache/woof/gfs_v17``)."""
    if explicit:
        return os.path.abspath(str(explicit))
    for env_name in ("WOOF_GFS_RADIATION_DATA", "WOOF_GFS_FIX_DIR"):
        env = os.environ.get(env_name, "").strip()
        if env:
            return os.path.abspath(os.path.expanduser(env))
    for cache in (default_gfs_v17_cache_dir(), default_gfs_v17_cache_dir() / "radiation", hex_radiation_cache_dir()):
        if (cache / "rrtmgp-data-lw-g128-210809.nc").is_file():
            return str(cache)
    return str(default_gfs_v17_cache_dir())


def _find_in_dir(folder: Path, runtime_name: str, aliases=()) -> Path | None:
    for cand in (runtime_name, *aliases):
        p = folder / cand
        if p.is_file():
            return p
    return None


def resolve_fix_file(data_dir: str | Path, runtime_name: str, *, verify: bool = True,
                     env_var: str = "WOOF_GFS_RADIATION_DATA") -> str:
    """Resolve ``runtime_name`` (or NOAA alias) in ``data_dir`` and verify size/SHA-256."""
    entry = manifest_entry(runtime_name) if manifest_path().is_file() else None
    aliases = tuple(entry.get("aliases", ())) if entry else ()
    folder = Path(data_dir)
    chosen = _find_in_dir(folder, runtime_name, aliases) or (folder / runtime_name)
    if not chosen.is_file():
        ctx = _refusal_context(entry, runtime_name, folder, env_var)
        raise FileNotFoundError(f"GFS v17 fix file missing ({ctx})")
    if verify and not _skip_verify() and entry is not None:
        verify_fix_file(chosen, runtime_name, env_var=env_var)
    return str(chosen)


_CO2_PREFIX = "co2historicaldata_"


def _co2_year(runtime_name: str) -> int:
    return int(runtime_name[len(_CO2_PREFIX):-len(".txt")])


def co2_history_file(data_dir: str | Path, year: int, *, minyear: int = 1957, verify: bool = True,
                     env_var: str = "WOOF_GFS_RADIATION_DATA") -> str:
    """The CO2 history table gas_update reads for ``year`` (ico2 2, ictm 1): the newest year at or before ``year``
    in ``data_dir``, under its runtime name or its NOAA name, checked by size and sha256 as :func:`resolve_fix_file`
    checks it.  THE BREAKAGE THIS PREVENTS: the readers opened ``co2historicaldata_<year>.txt`` only, so a folder of
    NOAA-named tables that passed verification walked down to a 1956 file that does not exist."""
    folder = Path(data_dir)
    doc = load_radiation_fix_manifest() if manifest_path().is_file() else {}
    for yr in range(int(year), int(minyear) - 1, -1):
        name = f"{_CO2_PREFIX}{yr:04d}.txt"
        entry = manifest_entry(name, manifest=doc) if doc else None
        if _find_in_dir(folder, name, tuple(entry.get("aliases", ())) if entry else ()) is not None:
            return resolve_fix_file(folder, name, verify=verify, env_var=env_var)
    newest = next((e for e in reversed(doc.get("radiation_files", ()))
                   if e["runtime_name"].startswith(_CO2_PREFIX)), None)
    ctx = _refusal_context(newest, f"{_CO2_PREFIX}<year at or before {int(year)}>.txt", folder, env_var)
    raise FileNotFoundError(f"GFS v17 fix file missing: no CO2 history table at or before {int(year)} ({ctx})")


def merra2_months_for_date(year: int, month: int, day: int, hour: int = 0) -> tuple[int, int]:
    import datetime as _dt
    doy = (_dt.date(int(year), int(month), int(day)) - _dt.date(int(year), 1, 1)).days + 1
    rday = float(doy) + float(hour) / 24.0
    if rday < _AER_TIME[0]:
        return 12, 1
    for i in range(12):
        if _AER_TIME[i] <= rday < _AER_TIME[i + 1]:
            return i + 1, (i + 1) % 12 + 1
    return 12, 1


def _source_for_entry(entry: dict, url_base: str | None = None):
    base = (url_base if url_base is not None else os.environ.get("WOOF_GFS_RADIATION_URL_BASE", "")).strip()
    if base:
        if base.lower().startswith("file://"):
            folder = Path(url2pathname(urlparse(base).path))
            for cand in (entry["runtime_name"], *entry.get("aliases", ()), entry["noaa_key"]):
                p = folder / cand
                if p.is_file():
                    return p, None
            return folder / entry["runtime_name"], None
        if "://" not in base:
            folder = Path(base).expanduser()
            for cand in (entry["runtime_name"], *entry.get("aliases", ()), entry["noaa_key"]):
                p = folder / cand
                if p.is_file():
                    return p, None
            return folder / entry["runtime_name"], None
        return None, base.rstrip("/") + "/" + entry["noaa_key"]
    return None, entry["url"]


def _stage_entry(entry: dict, dest_dir: Path, *, url_base: str | None = None, verify: bool = True,
                 urlopen_fn=None, env_var: str = "WOOF_GFS_RADIATION_DATA",
                 allow_network: bool | None = None) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / entry["runtime_name"]
    if target.is_file():
        if verify and not _skip_verify():
            verify_fix_file(target, entry["runtime_name"], env_var=env_var)
        return target
    local, url = _source_for_entry(entry, url_base=url_base)
    if local is None:
        can_fetch = _auto_fetch_enabled() if allow_network is None else bool(allow_network)
        if not can_fetch:
            ctx = _refusal_context(entry, entry["runtime_name"], dest_dir, env_var)
            raise FileNotFoundError(
                f"GFS v17 fix file missing and network fetch disabled ({ctx})"
            )
    if local is not None and not local.is_file():
        ctx = _refusal_context(entry, entry["runtime_name"], local.parent, env_var)
        raise FileNotFoundError(f"GFS v17 fix file missing in local mirror {local} ({ctx})")

    def write(partial: Path) -> None:
        if local is not None:
            shutil.copyfile(local, partial)
            return
        opener = urlopen_fn or urllib.request.urlopen
        req = urllib.request.Request(url, headers={"User-Agent": "gpuwm-gfs-v17-fix/1"})
        # The server closed a request without an answer in two release gates (2026-12-23), and a first run stopped there.
        # Asked again as every other download of this package is; the caller checks size and sha256 as before.
        for attempt in range(1, TRANSIENT_ATTEMPTS + 1):
            try:
                with opener(req, timeout=300) as resp, open(partial, "wb") as out:
                    shutil.copyfileobj(resp, out, length=1 << 20)
                    promised, got = int((getattr(resp, "headers", None) or {}).get("Content-Length") or 0), out.tell()
                if got < promised:
                    raise ConnectionResetError(f"{got} of {promised} bytes arrived")
                return
            except Exception as error:
                wait = retry_delay(error, attempt, wait_limit_s=TRANSIENT_WAIT_LIMIT_S)
                if wait is None or attempt == TRANSIENT_ATTEMPTS:
                    raise
                print(f"{entry['runtime_name']}: the download was cut off ({error}); asking again in {wait:.0f} s", file=sys.stderr)
                time.sleep(wait)

    return _publish_verified(target, write, entry["runtime_name"], verify=verify, env_var=env_var)


def _publish_verified(target: Path, write, runtime_name: str, *, verify: bool, env_var: str) -> Path:
    """Fill a temporary file that only this writer names (``write(path)``), check it by size and sha256, then move it
    onto ``target`` in one step: a reader sees no file or the whole checked table, never a part.  THE BREAKAGE THIS
    PREVENTS: the temporary file was named by process id alone, so two threads staging the same table wrote one file,
    and one failed once the other had moved it into place."""
    partial = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
    try:
        write(partial)
        if verify and not _skip_verify():
            verify_fix_file(partial, runtime_name, env_var=env_var)
        # Not a bare os.replace: on Windows the second of two writers publishing at once was refused with
        # PermissionError 13 (public ci 48102746724, cpu windows-2025); the helper renames with POSIX semantics and
        # backs off, and both writers hold the same checked bytes.
        replace_file_with_retry(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return target


def _needed_co2_name(radiation_entries: list[dict], folder: Path, year: int | None) -> str | None:
    """Return the CO2 yearly file the readers take in ``folder`` for ``year``: the newest present year at or before
    ``year`` (:func:`co2_history_file`), or the newest present year when ``year`` is not given.  A later year is not
    eligible: the readers walk down from the forecast year, so a folder holding only later years cannot serve it."""
    co2_entries = [e for e in radiation_entries if e["runtime_name"].startswith(_CO2_PREFIX)]
    for e in reversed(co2_entries):
        if year is not None and _co2_year(e["runtime_name"]) > int(year):
            continue
        if _find_in_dir(folder, e["runtime_name"], e.get("aliases", ())) is not None:
            return e["runtime_name"]
    return None


def co2_by_year_entry(year: int | None, *, manifest: dict | None = None) -> dict | None:
    """The pinned CO2 history table a run of ``year`` reads when ``year`` is older than every always-staged table
    (radiation_files): the newest of co2_by_year_files at or before ``year``; None for a newer year or none.
    THE BREAKAGE THIS PREVENTS (4 Dec 2026): the manifest pinned 2020-2025 only, so every gfs_v17 forecast of a year
    before 2020 (a cfs start of 2 Dec 2019, an ERA5 or GDEX archive start) stopped at its first radiation call with
    "no CO2 history table at or before 2019", though NOAA keeps a table for every year from 1956."""
    if year is None:
        return None
    doc = load_radiation_fix_manifest() if manifest is None else manifest
    staged = [_co2_year(e["runtime_name"]) for e in doc.get("radiation_files", ())
              if e["runtime_name"].startswith(_CO2_PREFIX)]
    if staged and int(year) >= min(staged):
        return None
    older = [e for e in doc.get("co2_by_year_files", ()) if _co2_year(e["runtime_name"]) <= int(year)]
    return max(older, key=lambda e: _co2_year(e["runtime_name"])) if older else None


def _stage_co2_by_year(entry: dict, dest_dir: Path, year: int, **staging) -> Path:
    """Stage the by-year CO2 history table a run before 2020 reads, and say so.

    One line when the table is staged (not when it was already in the cache):
    the run's own year chose a table the release does not carry, so the reader
    is told which one came in.  Breakage it closes (3.0.11 fresh-install walk):
    a 2018 gfs_v17 run staged co2historicaldata_2018.txt with no line, and the
    table was named only in the physics provenance JSON.
    """
    target = Path(dest_dir) / entry["runtime_name"]
    present = target.is_file()
    staged = _stage_entry(entry, Path(dest_dir), env_var="WOOF_GFS_RADIATION_DATA", **staging)
    if not present:
        print(f"note: gfs_v17 radiation: staged the CO2 history table {entry['runtime_name']} "
              f"for a {int(year)} start into {Path(dest_dir)}", file=sys.stderr, flush=True)
    return staged


def stage_gfs_v17_fix_files(*, months=(), year: int | None = None, dest: str | Path | None = None,
                            include_radiation: bool = True, include_photochem: bool = True,
                            url_base: str | None = None, verify: bool = True, urlopen_fn=None,
                            allow_network: bool | None = None) -> dict[str, list[Path]]:
    """Stage all 19 small GFS v17 fix files (17 RRTMGP/CO2/solar/optics + 2 photochem .f77) plus the
    requested MERRA-2 month pair into ``<WOOF_CACHE_DIR or ~/.cache/gpuwm>/gfs_v17/`` in one call.

    If ``WOOF_GFS_RADIATION_DATA`` / ``WOOF_GFS_PHOTOCHEM_DIR`` / ``WOOF_GFS_MERRA2_DIR`` already point to
    verified local files (including partial local folders carrying only the active CO2 year(s)), those existing
    local files are reused without fetching unused historical CO2 years.
    ``WOOF_OFFLINE=1`` never fetches from the network and refuses missing files naming file, URL, cache, env var.
    """
    manifest = load_radiation_fix_manifest()
    dest_dir = default_gfs_v17_cache_dir() if dest is None else Path(dest).expanduser()
    rad_override = os.environ.get("WOOF_GFS_RADIATION_DATA", "").strip() or os.environ.get("WOOF_GFS_FIX_DIR", "").strip()
    pc_override = os.environ.get("WOOF_GFS_PHOTOCHEM_DIR", "").strip() or rad_override
    merra_override = os.environ.get("WOOF_GFS_MERRA2_DIR", "").strip() or rad_override

    out: dict[str, list[Path]] = {"radiation": [], "photochem": [], "merra2": []}
    if include_radiation:
        override_dir = Path(rad_override).expanduser() if rad_override else None
        override_has_co2 = (
            _needed_co2_name(manifest["radiation_files"], override_dir, year) is not None
            if override_dir is not None and override_dir.is_dir() else False
        )
        for entry in manifest["radiation_files"]:
            rname = entry["runtime_name"]
            if override_dir is not None:
                p = _find_in_dir(override_dir, rname, entry.get("aliases", ()))
                if p is not None:
                    if verify and not _skip_verify():
                        verify_fix_file(p, rname, env_var="WOOF_GFS_RADIATION_DATA")
                    out["radiation"].append(p)
                    continue
                # Partial local override folder (e.g. only 2023-2025 CO2 or no co2monthlycyc.txt):
                # do not demand unused historical CO2 years or optional co2monthlycyc.txt when the run's CO2 is present.
                if override_has_co2 and (rname.startswith("co2historicaldata_") or rname == "co2monthlycyc.txt"):
                    continue
            out["radiation"].append(_stage_entry(
                entry, dest_dir, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
                env_var="WOOF_GFS_RADIATION_DATA", allow_network=allow_network,
            ))
        by_year = co2_by_year_entry(year, manifest=manifest)
        if by_year is not None:
            p = None
            if override_dir is not None and override_dir.is_dir():
                p = _find_in_dir(override_dir, by_year["runtime_name"], by_year.get("aliases", ()))
            out["radiation"].append(p if p is not None else _stage_co2_by_year(
                by_year, dest_dir, year, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
                allow_network=allow_network,
            ))
    if include_photochem:
        for entry in manifest["photochem_files"]:
            if pc_override:
                p = _find_in_dir(Path(pc_override).expanduser(), entry["runtime_name"], entry.get("aliases", ()))
                if p is not None:
                    if verify and not _skip_verify():
                        verify_fix_file(p, entry["runtime_name"], env_var="WOOF_GFS_PHOTOCHEM_DIR")
                    out["photochem"].append(p)
                    continue
            out["photochem"].append(_stage_entry(
                entry, dest_dir, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
                env_var="WOOF_GFS_PHOTOCHEM_DIR", allow_network=allow_network,
            ))
    by_month = {int(e["month"]): e for e in manifest["merra2_files"]}
    for m in dict.fromkeys(int(x) for x in months):
        if m not in by_month:
            raise ValueError(f"MERRA-2 month must be 1..12, got {m!r}")
        entry = by_month[m]
        if merra_override:
            p = _find_in_dir(Path(merra_override).expanduser(), entry["runtime_name"], entry.get("aliases", ()))
            if p is not None:
                if verify and not _skip_verify():
                    verify_fix_file(p, entry["runtime_name"], env_var="WOOF_GFS_MERRA2_DIR")
                out["merra2"].append(p)
                continue
        out["merra2"].append(_stage_entry(
            entry, dest_dir, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
            env_var="WOOF_GFS_MERRA2_DIR", allow_network=allow_network,
        ))
    return out


def stage_radiation_data(dest: str | Path | None = None, *, months=(), include_wheel_files: bool = True,
                         include_photochem: bool = True, url_base: str | None = None,
                         verify: bool = True, urlopen_fn=None) -> list[Path]:
    res = stage_gfs_v17_fix_files(
        months=months, dest=dest, include_radiation=include_wheel_files,
        include_photochem=include_photochem, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
    )
    return res["radiation"] + res["photochem"] + res["merra2"]


def ensure_radiation_data_dir(explicit: str | Path | None = None, *, year: int | None = None,
                              auto_fetch: bool | None = None, url_base: str | None = None,
                              verify: bool = True, urlopen_fn=None) -> str:
    """Return a verified folder holding the needed RRTMGP/CO2/solar/optics files.

    When an explicit folder or ``WOOF_GFS_RADIATION_DATA`` / ``WOOF_GFS_FIX_DIR`` is set, every
    manifest file present in that folder is verified by size and SHA-256, and only the core tables
    plus a CO2 file covering ``year`` (or any available CO2 year) are required: partial local
    folders (e.g. CO2 2023-2025 only) work without demanding unused historical CO2 years. If the
    override folder is missing a required core/CO2 file and network fetch is allowed, falls back to
    staging the complete verified set into ``~/.cache/woof/gfs_v17/`` (copying valid files from the
    override first).
    """
    manifest = load_radiation_fix_manifest()
    override = explicit or os.environ.get("WOOF_GFS_RADIATION_DATA", "").strip() or os.environ.get("WOOF_GFS_FIX_DIR", "").strip()
    if override:
        folder = Path(str(override)).expanduser().resolve()
        missing_core: list[dict] = []
        for entry in manifest["radiation_files"]:
            rname = entry["runtime_name"]
            present = _find_in_dir(folder, rname, entry.get("aliases", ()))
            if present is not None:
                if verify and not _skip_verify():
                    verify_fix_file(present, rname, env_var="WOOF_GFS_RADIATION_DATA")
            elif rname in _CORE_RADIATION_FILES:
                missing_core.append(entry)
        has_co2 = _needed_co2_name(manifest["radiation_files"] + manifest.get("co2_by_year_files", []),
                                   folder, year) is not None
        if not missing_core and has_co2:
            return str(folder)
        can_fetch = _auto_fetch_enabled() if auto_fetch is None else bool(auto_fetch)
        if not can_fetch:
            if missing_core:
                e = missing_core[0]
            else:
                co2_entries = [e for e in manifest["radiation_files"] if e["runtime_name"].startswith("co2historicaldata_")]
                e = co2_entries[-1]
            ctx = _refusal_context(e, e["runtime_name"], folder, "WOOF_GFS_RADIATION_DATA")
            raise FileNotFoundError(f"GFS v17 fix file missing ({ctx})")
        # Override is missing required files; populate complete cache reusing any verified local files.
        dest = default_gfs_v17_cache_dir()
        for entry in manifest["radiation_files"]:
            rname = entry["runtime_name"]
            present = _find_in_dir(folder, rname, entry.get("aliases", ()))
            if present is not None:
                dest.mkdir(parents=True, exist_ok=True)
                target = dest / rname
                if not target.is_file():
                    _publish_verified(target, lambda p, src=present: shutil.copyfile(src, p), rname,
                                      verify=verify, env_var="WOOF_GFS_RADIATION_DATA")
            _stage_entry(
                entry, dest, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
                env_var="WOOF_GFS_RADIATION_DATA", allow_network=auto_fetch,
            )
        by_year = co2_by_year_entry(year, manifest=manifest)
        if by_year is not None:
            _stage_co2_by_year(by_year, dest, year, url_base=url_base, verify=verify,
                               urlopen_fn=urlopen_fn, allow_network=auto_fetch)
        return str(dest)
    dest = default_gfs_v17_cache_dir()
    for entry in manifest["radiation_files"]:
        _stage_entry(
            entry, dest, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
            env_var="WOOF_GFS_RADIATION_DATA", allow_network=auto_fetch,
        )
    by_year = co2_by_year_entry(year, manifest=manifest)
    if by_year is not None:
        _stage_co2_by_year(by_year, dest, year, url_base=url_base, verify=verify,
                           urlopen_fn=urlopen_fn, allow_network=auto_fetch)
    return str(dest)


def resolve_photochem_file(runtime_name: str, *, folder: str | Path | None = None,
                           auto_fetch: bool | None = None, url_base: str | None = None,
                           verify: bool = True, urlopen_fn=None) -> Path:
    """Locate one GFS v17 photochemistry .f77 file, verifying SHA-256 and staging into ``~/.cache/woof/gfs_v17/``."""
    entry = manifest_entry(runtime_name)
    if entry is None:
        raise ValueError(f"unknown GFS v17 photochemistry forcing file: {runtime_name!r}")
    candidates: list[Path] = []
    for raw in (
        folder,
        os.environ.get("WOOF_GFS_PHOTOCHEM_DIR", "").strip() or None,
        os.environ.get("WOOF_GFS_RADIATION_DATA", "").strip() or None,
        os.environ.get("WOOF_GFS_FIX_DIR", "").strip() or None,
        default_gfs_v17_cache_dir(),
        hex_radiation_cache_dir(),
        Path(__file__).resolve().parents[1] / "data" / "gfs_photochem",
    ):
        if raw:
            p = Path(str(raw)).expanduser()
            if p not in candidates:
                candidates.append(p)
    for cand_dir in candidates:
        p = cand_dir / runtime_name
        if p.is_file():
            if verify and not _skip_verify():
                verify_fix_file(p, runtime_name, env_var="WOOF_GFS_PHOTOCHEM_DIR")
            return p
    dest = Path(folder).expanduser() if folder is not None else default_gfs_v17_cache_dir()
    return _stage_entry(
        entry, dest, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
        env_var="WOOF_GFS_PHOTOCHEM_DIR", allow_network=auto_fetch,
    )


def resolve_merra2_file(month: int, *, merra2_dir=None, data_dir=None, auto_fetch: bool | None = None,
                        url_base: str | None = None, verify: bool = True, urlopen_fn=None) -> Path:
    mi = int(month)
    if not (1 <= mi <= 12):
        raise ValueError(f"MERRA-2 month must be 1..12, got {month!r}")
    name = f"merra2.aerclim.2003-2014.m{mi:02d}.nc"
    entry = manifest_entry(name)
    names = (name, f"aeroclim.m{mi:02d}.nc")
    candidates: list[Path] = []
    for raw in (
        merra2_dir,
        os.environ.get("WOOF_GFS_MERRA2_DIR", "").strip() or None,
        data_dir,
        os.environ.get("WOOF_GFS_RADIATION_DATA", "").strip() or None,
        os.environ.get("WOOF_GFS_FIX_DIR", "").strip() or None,
        default_gfs_v17_cache_dir(),
        default_gfs_v17_cache_dir() / "radiation",
        hex_radiation_cache_dir(),
    ):
        if raw:
            p = Path(str(raw)).expanduser()
            if p not in candidates:
                candidates.append(p)
    for folder in candidates:
        for cand_name in names:
            p = folder / cand_name
            if p.is_file():
                if verify and not _skip_verify():
                    verify_fix_file(p, name, env_var="WOOF_GFS_MERRA2_DIR")
                return p
    dest = default_gfs_v17_cache_dir()
    return _stage_entry(
        entry, dest, url_base=url_base, verify=verify, urlopen_fn=urlopen_fn,
        env_var="WOOF_GFS_MERRA2_DIR", allow_network=auto_fetch,
    )


def radiation_data_status(data_dir=None, merra2_dir=None, *, months=(5, 6)) -> dict:
    manifest = load_radiation_fix_manifest()
    resolved_dir = Path(resolve_radiation_data_dir(data_dir))
    rad_present, rad_missing = [], []
    for entry in manifest["radiation_files"]:
        (_ := _find_in_dir(resolved_dir, entry["runtime_name"], entry.get("aliases", ())))
        (rad_present if _ is not None else rad_missing).append(entry["runtime_name"])
    pc_present, pc_missing = [], []
    for entry in manifest["photochem_files"]:
        try:
            resolve_photochem_file(entry["runtime_name"], auto_fetch=False, verify=False)
            pc_present.append(entry["runtime_name"])
        except FileNotFoundError:
            pc_missing.append(entry["runtime_name"])
    merra_present, merra_missing = [], []
    for m in months:
        try:
            resolve_merra2_file(int(m), merra2_dir=merra2_dir, data_dir=resolved_dir, auto_fetch=False, verify=False)
            merra_present.append(int(m))
        except FileNotFoundError:
            merra_missing.append(int(m))
    return {
        "schema": manifest["schema"],
        "data_dir": str(resolved_dir),
        "cache_dir": str(default_gfs_v17_cache_dir()),
        "radiation_present": rad_present,
        "radiation_missing": rad_missing,
        "photochem_present": pc_present,
        "photochem_missing": pc_missing,
        "merra2_present_months": merra_present,
        "merra2_missing_months": merra_missing,
        "ready": not rad_missing and not pc_missing and not merra_missing,
    }


def _cli(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(
        prog="python -m woof.core.gfs_radiation_fix",
        description="Inspect or stage all GFS v17 NOAA fix files (17 RRTMGP/optics + 2 photochem + MERRA-2).",
    )
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--months", type=int, nargs="*", default=[])
    parser.add_argument("--all-months", action="store_true")
    parser.add_argument("--dest", default=None)
    parser.add_argument("--url-base", default=None)
    args = parser.parse_args(argv)
    months = list(range(1, 13)) if args.all_months else list(args.months)
    if args.stage:
        res = stage_gfs_v17_fix_files(months=months, dest=args.dest, url_base=args.url_base, verify=True)
        print(json.dumps({k: [str(p) for p in v] for k, v in res.items()}, indent=2))
        return 0
    print(json.dumps(radiation_data_status(months=months or [5, 6]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
