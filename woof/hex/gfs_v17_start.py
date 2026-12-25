"""The gfs_v17 start door (experimental, opt-in): the ordinary hex init plus every field GFS v17 starts from.

Called from :func:`woof.hex.init_physics.prepare_forecast_init` only when the run's suite is ``gfs_v17``; every other
suite goes the way it went before, byte for byte.  The ordinary init door has already fetched the GFS analysis the
start is made from (``gfs.tHHz.pgrb2.0p25.f000`` as the primary product, ``gfs.tHHz.sfcanl.nc`` as the soil donor) and
recorded both in ``init-source-receipt.json`` beside the init; this door reads that receipt, copies the init to the
forecast's physics-init file and has the engine's ``woof.gfs_v17_start`` write, on the card:

* NSST, sea ice, snow, soil, the GFS land/soil/vegetation and albedo fields, roughness and surface diagnostics from the
  surface analysis, remapped surface-type aware to the mesh;
* prognostic ozone ``o3mr`` on the mesh's levels from the analysis O3MR (decoded by the engine's Rust decoder);
* the Noah-MP prognostic state by the GFS cold start (the 2024 analyses carry none), and ``sgs_tke`` zero,

all into ``<physics-init>.gfs_v17.nc`` beside the forecast's init, which is the ordinary init copied unchanged.

That is the gfs and gfs-rrfs start (their row in ``woof/hex/gfs_v17_rows/gfs.py`` is ``passthrough``).  An init made
from any other source goes through :mod:`woof.hex.gfs_v17_builder`: its row hands over the source's own surface, soil
and ozone, the builder makes a surface donor shaped like the GFS surface analysis (with the named substitutes for
what the source lacks) and an ozone file, and the same engine program reads them in place of the GFS files.

The orographic statistics the drag suite reads are the mesh's own (``*.ugwp_oro_data.nc`` and the init's var2d / con /
oa / ol, written by the ordinary static step); the ozone and water-vapour photochemistry forcing and the MERRA-2 aerosol
climatology are latitude/time tables their schemes interpolate on the card, not mesh fields.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

SUITE = "gfs_v17"
COMPANION_CACHE_SCHEMA = "gpuwm-hex.gfs-v17-start-cache/v2"
COMPANION_CACHE_ENV = "WOOF_HEX_GFS_V17_CACHE"


def is_gfs_v17(physics) -> bool:
    return bool(physics) and physics.get("suite") == SUITE


def _gfs_v17_cache_enabled() -> bool:
    """The start-field cache: off by default; WOOF_HEX_GFS_V17_CACHE=1, or GPUWM_FWD_SPEED=1 with that unset, turns it on."""
    raw = os.environ.get(COMPANION_CACHE_ENV)
    if raw is not None and raw.strip():
        return raw.strip().lower() not in ("0", "false", "no", "off")
    from .turbo_controls import fwd_speed_enabled
    return bool(fwd_speed_enabled())


def _sha256_file(path: Path) -> str:
    try:
        from .file_digest import sha256_file
        return sha256_file(path)
    except Exception:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        return h.hexdigest()


#: The record of a moving member's analysis, beside its init (``<member>.init.nc`` + this suffix).
MEMBER_SOURCES_SUFFIX = ".init-source-receipt.json"


def analysis_sources(init: Path) -> dict:
    """The pgrb2 and sfcanl the ordinary door fetched for this init, from its init-source-receipt.json."""
    # A moving member's init has its own record beside it (several members share one folder, each on its own mesh):
    # woof.hex.moving_members.write_member_sources.  Every other init reads the init door's receipt in its folder.
    receipt_path = Path(str(init) + MEMBER_SOURCES_SUFFIX)
    if not receipt_path.is_file():
        receipt_path = Path(init).with_name("init-source-receipt.json")
    if not receipt_path.is_file():
        raise ValueError(f"the gfs_v17 start needs the GFS analysis this init was made from; {receipt_path} is absent "
                         "(start with `woof hex init --source gfs`)")
    receipt = json.loads(receipt_path.read_text())
    found = {}
    for product in receipt.get("products", []):
        name = Path(product.get("file") or "").name
        if ".pgrb2." in name:
            found["pgrb"] = Path(product["file"])
            found["pgrb_url"] = product.get("url")
            found["pgrb_index_url"] = product.get("index_url")
        elif name.endswith("sfcanl.nc"):
            found["sfcanl"] = Path(product["file"])
    missing = {"pgrb", "sfcanl"} - set(found)
    if missing:
        raise ValueError(f"the gfs_v17 start needs the GFS {' and '.join(sorted(missing))} analysis; "
                         f"{receipt_path} records none")
    for key in ("pgrb", "sfcanl"):
        path = found[key]
        if not path.is_file():
            raise ValueError(f"the gfs_v17 start needs {path} ({key}); it has been removed")
    found["cycle"] = receipt.get("cycle")
    grid = receipt_grid(receipt)
    if grid is not None:
        found["grid"] = grid
    return found


def receipt_grid(receipt: dict) -> Path | None:
    """The mesh grid an init receipt names: ``init-source``'s own ``--grid``, or the ``grid`` the regional door
    records beside a region's init (woof.hex.regional_door.write_start_source_receipt); None when it names none."""
    argv = receipt.get("init_argv") or []
    if "--grid" in argv:
        return Path(argv[argv.index("--grid") + 1])
    return Path(receipt["grid"]) if receipt.get("grid") else None


def orography_files(grid: Path, mesh_name: str | None = None) -> list[Path]:
    """The mesh's orographic statistics the GFS v17 drag reads: the GSL generator's ls/ss sets and the cell's own
    highest terrain (elvmax, the drag's blocking height), built from the 30" terrain once per mesh: one file, or two
    where the ls/ss sets are a published file (woof.hex.ugwp_oro.cell_maximum_for).

    THE BREAKAGE THIS PREVENTS: without them the GFS v17 GSL drag would run on zero statistics (no blocking below
    elvmax, no small-scale or form drag) and look like a drag run while carrying none."""
    from .ugwp_oro import cell_maximum_for, default_path, ensure, statistics_for
    grid = Path(grid)
    mesh = grid.name.split(".grid.nc")[0]
    # Chosen by the mesh identity each file records (woof.hex.ugwp_oro.statistics_for), never by name or time stamp.
    # The forecast's own mesh name first (the file its forecast door reads beside the grid), then the grid's.
    names = tuple(dict.fromkeys(n for n in (mesh_name, mesh, f"hex-{mesh}-native") if n))
    oro = statistics_for(grid, names)
    if oro is None:
        oro = default_path(grid, mesh)
        ensure(grid, oro)
    return list(dict.fromkeys((Path(oro), cell_maximum_for(grid, oro))))


#: Tries of each analysis-ozone request (the index and every O3MR byte range) before the start stops, and the
#: first wait between tries in seconds (doubled each try, at most 15 s).
O3MR_FETCH_ATTEMPTS = 4
O3MR_RETRY_BASE_S = 1.0


class _ShortRange(ValueError):
    """A byte range answered with fewer bytes than it asked for (a connection cut short): tried again."""


def _o3mr_retrying(attempt):
    """``attempt()``, repeated on a transient network failure: a reset, a timeout, a short read, HTTP 408/425/429/5xx.

    THE BREAKAGE THIS PREVENTS: a plain ``woof hex global --row global-60km`` run from ``--source gfs`` (GFS
    4 Dec 2026 00Z) stopped at its gfs_v17 start with "<urlopen error [Errno 104] Connection reset by peer>": one of
    the 41 O3MR range requests was reset by the server, and each request was tried once.  Any other answer (HTTP 404,
    a server that ignores the range) stops at once, as before."""
    import http.client
    import time
    import urllib.error

    for number in range(O3MR_FETCH_ATTEMPTS):
        try:
            return attempt()
        except (OSError, http.client.HTTPException, _ShortRange) as error:
            if isinstance(error, urllib.error.HTTPError) and not (error.code in (408, 425, 429) or error.code >= 500):
                raise
            if number + 1 == O3MR_FETCH_ATTEMPTS:
                raise
            time.sleep(min(O3MR_RETRY_BASE_S * 2 ** number, 15.0))


def fetch_o3mr(sources, out: Path) -> Path:
    """The analysis O3MR records (41 isobaric levels), by byte range from the same public pgrb2 the init was decoded
    from.  The ordinary door fetches only the records its Vtable decodes, and O3MR is not one of them.

    With ``WOOF_OFFLINE=1`` nothing is fetched: a missing ``out`` stops the start before any connection, naming the
    file it needs and where it would have come from."""
    import urllib.request
    if out.is_file() and out.stat().st_size > 0:
        return out
    url, index_url = sources.get("pgrb_url"), sources.get("pgrb_index_url")
    local = sources.get("pgrb")
    if not index_url and local is not None and Path(local).is_file() and Path(local).stat().st_size > 0:
        # No index recorded means the init door fetched the WHOLE pgrb2 (a record subset needs an index), so its
        # O3MR records are already on disk; the engine's --pgrb decoder reads O3MR out of a whole pgrb2.
        # THE BREAKAGE THIS PREVENTS: every plain gfs_v17 run from --source gfs-rrfs (whose object fetches the whole
        # file) stopped at the start naming no pgrb2 URL (rented box, 4 Dec 2026 00Z, 60 km).
        return Path(local)
    if os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        raise FileNotFoundError(
            f"gfs_v17 start: the analysis ozone (the O3MR records on isobaric levels, GRIB2) is not at {out} and "
            f"WOOF_OFFLINE=1 forbids fetching it from {url or 'the analysis'} (index {index_url or 'none recorded'}); "
            "put those records at that path, or run the start once without WOOF_OFFLINE")
    if not url or not index_url:
        raise ValueError("the gfs_v17 start needs the analysis O3MR; the init receipt names no pgrb2 URL to fetch it from")
    lines = _o3mr_retrying(lambda: urllib.request.urlopen(index_url, timeout=60).read()).decode().splitlines()
    ranges = []
    for i, line in enumerate(lines):
        parts = line.split(":")
        if len(parts) > 4 and parts[3] == "O3MR" and parts[4].endswith(" mb"):
            end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
            ranges.append((int(parts[1]), end))
    if not ranges:
        raise ValueError(f"{index_url} lists no O3MR on isobaric levels")

    def _fetch_one(span: tuple[int, int | str]) -> bytes:
        return _o3mr_retrying(lambda: _fetch_once(span))

    def _fetch_once(span: tuple[int, int | str]) -> bytes:
        start_b, end_b = span
        request = urllib.request.Request(url, headers={"Range": f"bytes={start_b}-{end_b}"})
        resp = urllib.request.urlopen(request, timeout=120)
        status = getattr(resp, "status", None)
        if status is None and hasattr(resp, "getcode"):
            status = resp.getcode()
        if status is not None and int(status) != 206:
            raise ValueError(f"O3MR range bytes={start_b}-{end_b} returned HTTP {status}, expected 206 Partial Content")
        headers = getattr(resp, "headers", None)
        if headers is not None:
            cr = headers.get("Content-Range") if hasattr(headers, "get") else None
            if cr is not None:
                prefix = f"bytes {start_b}-{end_b}/" if isinstance(end_b, int) else f"bytes {start_b}-"
                if not str(cr).startswith(prefix):
                    raise ValueError(f"O3MR range bytes={start_b}-{end_b} returned mismatched Content-Range {cr!r}")
        data = resp.read()
        if isinstance(end_b, int):
            expected = end_b - start_b + 1
            if len(data) != expected:
                raise _ShortRange(f"O3MR range bytes={start_b}-{end_b} returned {len(data)} B, expected {expected} B")
        elif not data:
            raise _ShortRange(f"O3MR range bytes={start_b}- returned 0 B")
        return data

    if len(ranges) == 1:
        chunks = [_fetch_one(ranges[0])]
    else:
        workers = min(16, len(ranges))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hex-o3mr-fetch") as pool:
            chunks = list(pool.map(_fetch_one, ranges))

    tmp = out.with_name(f"{out.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        with open(tmp, "wb") as fh:
            for chunk in chunks:
                fh.write(chunk)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


FIX_BUCKET = "https://noaa-nws-global-pds.s3.amazonaws.com/fix/orog/20240917/C768/sfc"


#: Size and sha256 of the six C768 soil-colour tiles in NOAA's fix set (fix/orog/20240917/C768/sfc), read
#: 1 Dec 2026 from noaa-nws-global-pds. THE BREAKAGE THIS PREVENTS: the tiles were fetched with no check, so a
#: truncated or replaced file would have given Noah-MP a wrong soil colour on every land cell without a word.
SOIL_COLOR_PINS = {
    1: (7086297, "4c78e1054da662dc0e14d106c725e775b92dcde1d06279c49706c0ab32f99a24"),
    2: (7086297, "84b54a5462f33efe4825bd25a4a7349761052a6c355b77ad663c78dbc4a979a3"),
    3: (7086297, "18e03a959152736cc1b73f2296aa906ff420fdd4c2ca2021d8c105099a94ad6d"),
    4: (7086297, "86ba901f16e664e3cfac3dd82997e6db4ce7e6b2209eb87d538edd07e382974f"),
    5: (7086297, "df53d4e541750c3a1abe715a9a5fe7b3fd98df39bf096b81e67e2b7ef4d4f140"),
    6: (7086297, "cfbe16b3bc3e6c0fe5ff80fed652acd31c2a67c3318d81a949f4d2ed2907616c"),
}


def soil_color_tiles() -> list[Path]:
    """GFS's soil colour (Noah-MP reads it in GFS v17; the surface analysis does not carry it): the six C768 tiles of
    NOAA's public fix set, fetched once into the hex cache and checked by size and sha256 (``SOIL_COLOR_PINS``).
    With ``WOOF_OFFLINE=1`` nothing is fetched; a missing or wrong tile stops the start, naming the file, its URL
    and the folder it looked in."""
    import urllib.request
    from .assets import hex_cache_root
    root = hex_cache_root()
    folder = root / "gfs-fix" / "orog" / "20240917" / "C768" / "sfc"
    folder.mkdir(parents=True, exist_ok=True)
    offline = os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")

    def _check(path: Path, size: int, digest: str) -> str | None:
        if path.stat().st_size != size:
            return f"{path.stat().st_size} B, expected {size} B"
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        return None if h.hexdigest() == digest else f"sha256 {h.hexdigest()}, expected {digest}"

    def _ensure_tile(tile: int) -> Path:
        name = f"C768.mx025.soil_color.tile{tile}.nc"
        path = folder / name
        url = f"{FIX_BUCKET}/{name}"
        size, digest = SOIL_COLOR_PINS[tile]
        if not path.is_file() or path.stat().st_size == 0:
            if offline:
                raise FileNotFoundError(f"gfs_v17 start: soil-colour tile {name} is not in {folder} and WOOF_OFFLINE=1 "
                                        f"forbids fetching it from {url}")
            tmp = path.with_name(f"{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")

            def _fetch() -> None:
                with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as fh:
                    fh.write(response.read())

            try:
                # Tried again on a transient failure, as the O3MR ranges are. THE BREAKAGE IT PREVENTS: the 0.7.10
                # release door's two-rank gfs_v17 run stopped at "Remote end closed connection without response" when
                # the server dropped one of the six parallel tile requests (tile 2), each tried once.
                _o3mr_retrying(_fetch)
                bad = _check(tmp, size, digest)
                if bad:
                    tmp.unlink(missing_ok=True)
                    raise ValueError(f"gfs_v17 start: soil-colour tile {name} fetched from {url} is wrong ({bad}); "
                                     f"nothing was written to {folder}")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            bad = _check(path, size, digest)
            if bad:
                raise ValueError(f"gfs_v17 start: soil-colour tile {path} is wrong ({bad}); delete it to fetch it "
                                 f"again from {url}")
        return path

    with ThreadPoolExecutor(max_workers=6, thread_name_prefix="hex-soil-tile") as pool:
        return list(pool.map(_ensure_tile, range(1, 7)))


def _parse_cycle_ymd_h(date_str: str) -> tuple[int, int, int, int]:
    """Parse (year, month, day, hour) from ISO or MPAS cycle strings (e.g. 2024-05-21T00 or 2024-05-21_00:00:00)."""
    import re
    m = re.match(r"^\s*(\d{4})-(\d{2})-(\d{2})(?:[T_ ](\d{2}))?", str(date_str or ""))
    if not m:
        raise ValueError(f"cannot parse cycle date {date_str!r} for MERRA-2 radiation staging")
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0)


def stage_gfs_v17_fix_files(date_str: str, *, log=None) -> list[Path]:
    """Stage all 19 small NOAA GFS v17 fix files (17 RRTMGP/CO2/solar/optics + 2 photochem .f77)
    plus the cycle's bracketing MERRA-2 month pair into ``<WOOF_CACHE_DIR or ~/.cache/gpuwm>/gfs_v17/``
    before any GPU card is held.

    ``WOOF_GFS_RADIATION_DATA`` / ``WOOF_GFS_PHOTOCHEM_DIR`` / ``WOOF_GFS_MERRA2_DIR`` still win for
    local copies; ``WOOF_OFFLINE=1`` never fetches from the network.
    """
    say = log or (lambda text: print(text, file=sys.stderr, flush=True))
    y, m, d, h = _parse_cycle_ymd_h(date_str)
    from woof.core import gfs_radiation_fix as grf
    n1, n2 = grf.merra2_months_for_date(y, m, d, h)
    # THE BREAKAGE THIS ENDS (woof hex 0.7.13): the first gfs_v17 forecast fetched the two aerosol files of the start's
    # months, 1.0 GB each, one after the other over one connection, and said neither their size nor how far it was.
    from . import table_store
    if not table_store.fetch_gfs_v17(y, (n1, n2), log=say):
        say(f"gfs_v17 tables: checking the radiation, photochemistry and aerosol (months {n1:02d} and {n2:02d}) tables in "
            f"{grf.default_gfs_v17_cache_dir()}")
    # THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 release doors, 8 Dec 2026): a plain `woof hex global --source gfs`
    # run (gfs_v17, the default) stopped in its static step with "TimeoutError: The read operation timed out" while
    # the engine fetched the cycle's two MERRA-2 months (2 x 1.02 GB) into an empty cache; each file was tried once.
    # A transient network failure (reset, timeout, short read, HTTP 408/425/429/5xx) now tries the staging again, as
    # the O3MR fetch does; the engine keeps the files already verified, and any other error stops at once.
    staged = _o3mr_retrying(lambda: grf.stage_gfs_v17_fix_files(months=(n1, n2), year=y, verify=True))
    return staged["radiation"] + staged["photochem"] + staged["merra2"]


def stage_radiation_merra2(date_str: str, *, log=None) -> list[Path]:
    """Backwards-compatible alias for :func:`stage_gfs_v17_fix_files`."""
    return stage_gfs_v17_fix_files(date_str, log=log)


def companion_path(destination) -> Path:
    """Where the gfs_v17 start fields live: ``<physics-init>.gfs_v17.nc`` beside the forecast's init (the init itself
    is the ordinary one, unchanged).  The gfs_v17 driver reads its fields from here."""
    destination = Path(destination)
    return destination.with_name(destination.name + ".gfs_v17.nc")


def engine_met_intermediate() -> Path:
    """The engine's GRIB decoder (met_intermediate) by the engine's own bridge ladder: WOOF_MET_INTERMEDIATE,
    the installed wheel's libexec/bridges, a checkout's own build, the staged bridges.

    THE BREAKAGE THIS PREVENTS (1 Dec 2026): the start read <woof package>/libexec/bridges/met_intermediate only,
    so with woof imported from a source checkout (no libexec) every gfs_v17 start stopped with a
    FileNotFoundError on that path, though the decoder was installed and named by WOOF_MET_INTERMEDIATE."""
    from woof.bridges import find_bridge
    found = find_bridge("met_intermediate")
    if found is None:
        raise FileNotFoundError("the gfs_v17 start needs the engine's met_intermediate decoder and found none (not in "
                                "WOOF_MET_INTERMEDIATE, the woof wheel's libexec/bridges, a checkout build or the "
                                "staged bridges); reinstall woof or run woof fetch-bridges")
    return Path(found)


def _companion_cache_dir() -> Path:
    from .assets import hex_cache_root
    root = hex_cache_root()
    return root / "gfs-v17-start-cache"


def _companion_cache_key(*, init: Path, sfcanl: Path, o3_grib: Path, date: str, table: Path,
                         orography: list[Path], tiles: list[Path], met_intermediate: Path,
                         precision: str = "double") -> str:
    """Exact content-bound cache key for a complete verified gfs_v17 companion."""
    import woof.gfs_v17_start as eng_start
    material = {
        "schema": COMPANION_CACHE_SCHEMA,
        "date": str(date),
        "precision": str(precision),
        "indexed_remap": os.environ.get("WOOF_GFS_V17_START_INDEXED", "1").strip().lower(),
        "numerics": os.environ.get("WOOF_HEX_NUMERICS", ""),
        "init_sha256": _sha256_file(init),
        "sfcanl_sha256": _sha256_file(sfcanl),
        "o3_grib_sha256": _sha256_file(o3_grib),
        "table_sha256": _sha256_file(table),
        "orography_sha256": [_sha256_file(p) for p in orography],
        "tiles_sha256": [_sha256_file(p) for p in tiles],
        "decoder_sha256": _sha256_file(met_intermediate),
        "engine_module_sha256": _sha256_file(Path(eng_start.__file__).resolve()),
        "kernel_sha256": _sha256_file(Path(eng_start.KERNELS).resolve()),
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()


def _try_restore_companion(cache_key: str, start: Path, receipt_path: Path) -> bool:
    """Restore an immutable digest-named companion into ``start``, hashing the ACTUAL copied bytes."""
    entry_dir = _companion_cache_dir() / cache_key
    cached_manifest = entry_dir / "manifest.json"
    if not cached_manifest.is_file():
        return False
    tmp_nc = start.with_name(f"{start.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    tmp_rec = receipt_path.with_name(f"{receipt_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        manifest = json.loads(cached_manifest.read_text(encoding="utf-8"))
        if manifest.get("schema") != COMPANION_CACHE_SCHEMA or manifest.get("cache_key") != cache_key:
            return False
        expected_sha = manifest.get("companion_sha256")
        payload_name = manifest.get("payload_file")
        if not expected_sha or not payload_name or "/" in str(payload_name) or "\\" in str(payload_name):
            return False
        cached_nc = entry_dir / str(payload_name)
        if not cached_nc.is_file():
            return False
        # Copy first, then hash the actual copied private file (prevents TOCTOU replacement!)
        shutil.copyfile(cached_nc, tmp_nc)
        if _sha256_file(tmp_nc) != expected_sha:
            return False
        receipt = dict(manifest["receipt"])
        receipt["producer_out"] = receipt.get("out")
        receipt["out"] = str(start)
        receipt["cache_hit"] = True
        receipt["cache_key"] = cache_key
        tmp_rec.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
        tmp_nc.replace(start)
        tmp_rec.replace(receipt_path)
        return True
    except Exception:
        start.unlink(missing_ok=True)
        return False
    finally:
        tmp_nc.unlink(missing_ok=True)
        tmp_rec.unlink(missing_ok=True)


def _store_companion(cache_key: str, start: Path, receipt: dict) -> None:
    """Atomically publish an immutable digest-named companion payload and one manifest pointer."""
    try:
        entry_dir = _companion_cache_dir() / cache_key
        entry_dir.mkdir(parents=True, exist_ok=True)
        token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
        tmp_nc = entry_dir / f".payload.{token}.nc"
        tmp_mf = entry_dir / f".manifest.{token}.json"
        try:
            shutil.copyfile(start, tmp_nc)
            comp_sha = _sha256_file(tmp_nc)
            payload_name = f"payload-{comp_sha}.nc"
            payload_path = entry_dir / payload_name
            if not payload_path.is_file():
                tmp_nc.replace(payload_path)
            else:
                tmp_nc.unlink(missing_ok=True)
            manifest = {
                "schema": COMPANION_CACHE_SCHEMA,
                "cache_key": cache_key,
                "companion_sha256": comp_sha,
                "payload_file": payload_name,
                "receipt": receipt,
            }
            tmp_mf.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
            tmp_mf.replace(entry_dir / "manifest.json")
        finally:
            tmp_nc.unlink(missing_ok=True)
            tmp_mf.unlink(missing_ok=True)
    except OSError:
        pass


def _inject_o3mr_if_absent(start: Path, target: Path) -> None:
    from netCDF4 import Dataset
    with Dataset(start) as src, Dataset(target, "a") as dst:
        if "o3mr" not in dst.variables:
            o3 = src.variables["o3mr"]
            var = dst.createVariable("o3mr", o3.dtype, o3.dimensions)
            var.setncatts({k: o3.getncattr(k) for k in o3.ncattrs() if k != "_FillValue"})
            var[...] = o3[...]


def _call_ordinary(ordinary, working: Path, destination: Path, physics, start_time, *, source_init: Path):
    """Invoke ordinary physics init in-place on ``working`` when supported (single copy), else fallback."""
    try:
        params = inspect.signature(ordinary).parameters
    except (TypeError, ValueError):
        params = {}
    kwargs = {}
    if "in_place" in params:
        kwargs["in_place"] = True
    if "source_init" in params:
        kwargs["source_init"] = source_init
    return ordinary(working, destination, physics, start_time, **kwargs)


def init_source(init: Path) -> str | None:
    """The init-source row the init was made from (its receipt's ``source``), or None for an init without one."""
    receipt_path = Path(init).with_name("init-source-receipt.json")
    if not receipt_path.is_file():
        return None
    return json.loads(receipt_path.read_text()).get("source")


def _is_passthrough(source: str | None) -> bool:
    """The GFS analysis itself (gfs, gfs-rrfs, or an init with no recorded source): the start reads the GFS pgrb2
    and sfcanl as it always has.  Every other source goes through woof.hex.gfs_v17_builder."""
    if source is None:
        return True
    from .gfs_v17_builder import row_for
    return row_for(source).passthrough


def start_failure_text(returncode: int, stderr: str | None, log: Path) -> str:
    """The line a failed gfs_v17 start raises: its exit status, the signal that ended it, and its last error line.

    A start killed by a signal (the kernel's out-of-memory killer sends SIGKILL) writes no error line, so the exit
    status is the only cause there is; before, it read 'the gfs_v17 start failed: (no message)'."""
    import signal

    lines = [line for line in (stderr or "").strip().splitlines() if line.strip()]
    cause = next((line for line in reversed(lines) if not line.startswith(" ") and ":" in line
                  and "exception was" not in line), lines[-1] if lines else None)
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        status = f"ended by {name}"
        if -returncode == int(signal.SIGKILL):
            status += " (the host may have run out of memory: the kernel's out-of-memory killer sends SIGKILL)"
    else:
        status = f"exit status {returncode}"
    return (f"the gfs_v17 start failed: {status}" + (f": {cause}" if cause else ", no error message")
            + f" (whole log: {log})")


#: A per-cell sea-surface temperature change (K, a .npy over the start's cells) added on open water to the gfs_v17
#: start's ocean temperatures.  THE BREAKAGE THIS PREVENTS (hillclimb edit 5-day 60 km set, 18 Dec 2026): the gfs_v17
#: start takes its sea from the GFS surface analysis, not from the init's sst and skintemp, so a +2 K Gulf patch
#: written into the init left the run identical to its control (0 hPa difference at 24, 72 and 120 h).
SEA_PATCH_ENV = "WOOF_HEX_START_SEA_PATCH"
SEA_FIELDS = ("gfs_tsfco", "gfs_tref", "gfs_tsfc")


def apply_sea_patch(start: Path, patch: str | None) -> dict | None:
    """Add the patch's per-cell change to the start's ocean skin, foundation and surface temperatures on open water
    (the start's own land-sea mask, slmsk 0), and return what moved; None when no patch is named."""
    if not patch:
        return None
    import numpy as np
    from netCDF4 import Dataset
    delta = np.load(patch).astype(np.float64)
    moved = {}
    with Dataset(start, "r+") as ds:
        mask = None
        if "gfs_slmsk" in ds.variables:
            mask = np.rint(np.asarray(ds["gfs_slmsk"][...], np.float64)).reshape(-1) == 0
        for name in SEA_FIELDS:
            if name not in ds.variables:
                continue
            var = ds[name]
            values = np.asarray(var[...], np.float64)
            flat = values.reshape(-1, values.shape[-1]) if values.ndim > 1 else values[None, :]
            if flat.shape[-1] != delta.size:
                raise ValueError(f"{SEA_PATCH_ENV}: {patch} has {delta.size} cells; {name} has {flat.shape[-1]}")
            change = np.where(mask, delta, 0.0) if mask is not None and mask.size == delta.size else delta
            flat = flat + change[None, :]
            var[...] = flat.reshape(values.shape).astype(var.dtype)
            moved[name] = {"cells": int(np.count_nonzero(change)), "max_abs_K": float(np.abs(change).max())}
    return {"patch": str(patch), "fields": moved}


#: A run's own land and sea-ice state beside an init made from one of its frames (hillclimb investigate's mid-run start).
RUN_SURFACE_FILE = "run-surface.npz"
#: An ice cell's skin is taken out of the frame's mean over ice and water only where ice covers at least this much of it
RUN_SURFACE_LEAST_ICE = 0.5


def apply_run_surface(start: Path, surface: Path, table_path: Path, month: int) -> dict | None:
    """The start's soil temperature and water, snow, land skin and sea-ice skin set to a run's own at the start's hour
    (``surface``, written with the mid-run init), and Noah-MP's state made again from them by its cold start.  None when
    there is no such file, so every other start is unchanged.  Cells whose surface type differs from the start's keep the
    start's values and are counted.

    THE BREAKAGE THIS PREVENTS (120 km, 19 Dec 2026): a window at hour 69, 21Z, opened on the land of the run's own 00Z
    analysis: against the run's frame the land skin was 7.8 K off (rms over 11,458 cells) and the top soil layer 3.7 K."""
    surface = Path(surface)
    if not surface.is_file():
        return None
    import numpy as np
    from netCDF4 import Dataset
    from woof import gfs_v17_start as engine
    with np.load(surface) as z:
        run = {k: np.asarray(z[k], np.float64) for k in z.files}
    table = engine.read_noahmp_table(table_path)
    with Dataset(start, "r+") as d:
        d.set_auto_mask(False)
        get = lambda name: np.asarray(d[name][:], np.float64).reshape(-1)
        n = get("gfs_slmsk").size
        if run["tsk"].size != n:
            raise ValueError(f"{surface} has {run['tsk'].size} cells; the gfs_v17 start has {n}")
        kind = np.rint(get("gfs_slmsk"))
        ice_now = run["ice_fraction"].reshape(-1)
        land = (kind == 1) & (run["xland"].reshape(-1) < 1.5) & (ice_now < 0.02)
        sea_ice = (kind == 2) & (ice_now >= RUN_SURFACE_LEAST_ICE)
        tsk = run["tsk"].reshape(-1)
        before = {"tsfcl": get("gfs_tsfcl"), "stc": np.stack([get(f"gfs_stc{k}") for k in range(1, 5)]),
                  "smc": np.stack([get(f"gfs_smc{k}") for k in range(1, 5)]),
                  "slc": np.stack([get(f"gfs_slc{k}") for k in range(1, 5)]),
                  "snowd": get("gfs_snowd"), "weasd": get("gfs_weasd")}
        stc = np.where(land, run["soil_temperature"].reshape(n, -1).T[:4], before["stc"])
        smc = np.where(land, run["soil_water"].reshape(n, -1).T[:4], before["smc"])
        # the frame holds the total soil water, not how much of it is liquid: a thawed layer is all liquid, a frozen one
        # keeps the start's liquid share (all liquid where the start's layer was thawed: Noah-MP freezes it in its step)
        share = np.where(before["smc"] > 0.0, before["slc"] / np.maximum(before["smc"], 1e-12), 1.0)
        slc = np.where(land, smc * np.where(stc >= engine.CON_T0C, 1.0, np.clip(share, 0.0, 1.0)), before["slc"])
        after = {"tsfcl": np.where(land, tsk, before["tsfcl"]), "stc": stc, "slc": slc,
                 "snowd": np.where(land, 1000.0 * run["snow_depth_m"].reshape(-1), before["snowd"]),
                 "weasd": np.where(land, run["snow_water_mm"].reshape(-1), before["weasd"])}
        is_land = kind == 1
        vtype, stype = get("gfs_vtype").astype(np.int32), get("gfs_stype").astype(np.int32)
        after["smc"], after["slc"], clamped = engine.clamp_soil_to_porosity(smc, after["slc"], vtype, stype, is_land, table)
        made = engine.noahmp_cold_start(
            {"landfrac": get("gfs_landfrac"), "tsfcl": after["tsfcl"], "snowd": np.where(is_land, after["snowd"], 0.0),
             "canopy": get("gfs_canopy"), "weasd": np.where(is_land, after["weasd"], 0.0), "vtype": vtype, "stype": stype,
             "tg3": get("gfs_tg3"), "stc": after["stc"], "smc": after["smc"], "slc": after["slc"]}, table, int(month))
        if made["errflg"]:
            raise RuntimeError("Noah-MP cold start from the run's own land: snow-layer logic failed on a column")
        after.update(stc=made["stc"], smc=made["smc"], slc=made["slc"], weasd=made["weasd"])

        def put(name, values, where):
            old = np.asarray(d[name][:], np.float64)
            mask = where if old.ndim == 1 else where[:, None]
            d[name][:] = np.where(mask, values, old)
        for k in range(4):
            put(f"gfs_stc{k + 1}", after["stc"][k], land)
            put(f"gfs_smc{k + 1}", after["smc"][k], land)
            put(f"gfs_slc{k + 1}", after["slc"][k], land)
        for name in ("tsfcl", "snowd", "weasd"):
            put("gfs_" + name, after[name], land)
        put("gfs_tsfc", tsk, land)
        for name in engine.NOAHMP_SCALARS:
            put("gfs_" + name, made[name], land)
        for name, _ in engine.NOAHMP_LAYERED:
            put("gfs_" + name, made[name].T, land)
        frac, water = get("gfs_fice"), get("gfs_tsfco")
        sea_ice &= frac >= RUN_SURFACE_LEAST_ICE
        ice_skin = np.minimum((tsk - (1.0 - frac) * water) / np.maximum(frac, 1e-6), engine.CON_T0C)
        before["tisfc"] = get("gfs_tisfc")
        put("gfs_tisfc", ice_skin, sea_ice)
        put("gfs_tsfc", tsk, sea_ice)
    rms = lambda a, b, m: float(np.sqrt(np.mean((a - b)[m] ** 2))) if m.any() else 0.0
    return {"source": str(surface), "land_cells_set": int(land.sum()), "land_cells_left": int((is_land & ~land).sum()),
            "ice_cells_set": int(sea_ice.sum()), "ice_cells_left": int(((kind == 2) & ~sea_ice).sum()),
            "soil_cells_held_to_porosity": int(clamped),
            "moved_rms_K": {"land skin": rms(after["tsfcl"], before["tsfcl"], land),
                            "top soil layer": rms(after["stc"][0], before["stc"][0], land),
                            "ice skin": rms(ice_skin, before["tisfc"], sea_ice)},
            "not_in_the_frame": "the ocean's warm layer and cool skin, canopy water and liquid soil water under frozen ground"}


def missing_analysis(init, physics) -> str | None:
    """Why the gfs_v17 start cannot be made from ``init`` as its folder stands, or None. The question
    :func:`prepare_gfs_v17_init` asks first, for a preflight to ask before a card is taken.

    THE BREAKAGE THIS PREVENTS (0.7.15): an init whose folder has no ``init-source-receipt.json`` passed the preflight
    with no problems, and the run stopped on that file once it had its card."""
    if not is_gfs_v17(physics) or not Path(init).is_file():
        return None
    try:
        if _is_passthrough(init_source(init)):
            analysis_sources(init)
    except ValueError as error:
        return str(error)
    return None


def prepare_gfs_v17_init(init, destination, physics, start_time, *, engine_python=None, ordinary=None, mesh=None):
    init, destination = Path(init), Path(destination)
    if destination.exists():
        raise ValueError(f"physics initialization destination already exists: {destination}")
    source = init_source(init)
    passthrough = _is_passthrough(source)
    if passthrough:
        sources = analysis_sources(init)
        date = start_time or sources["cycle"]
    else:
        receipt_in = json.loads(init.with_name("init-source-receipt.json").read_text())
        grid_in = receipt_grid(receipt_in)
        sources = {"grid": grid_in} if grid_in is not None else {}
        date = start_time or receipt_in.get("valid_time") or receipt_in.get("cycle")
    if not date:
        raise ValueError("the gfs_v17 start needs the initial state's valid time")
    import woof
    engine_root = Path(woof.__file__).resolve().parent
    met_intermediate = engine_met_intermediate()
    table = engine_root / "data" / "gfs_v17" / "noahmptable.tbl"
    if passthrough:
        o3_grib = fetch_o3mr(sources, sources["pgrb"].with_name(sources["pgrb"].name + ".o3mr.grib2"))
        sfcanl, ozone_argv, sources_report = sources["sfcanl"], ["--pgrb", str(o3_grib)], None
        print(f"gfs_v17 start from {source or 'gfs'}: the GFS analysis itself (pgrb2 ozone, sfcanl surface), "
              "no substitutes", file=sys.stderr, flush=True)
    else:
        from .gfs_v17_builder import build_inputs
        built = build_inputs(source, init, destination, date, receipt=receipt_in)
        o3_grib, sfcanl, ozone_argv, sources_report = built.ozone_file, built.donor, built.ozone_argv, built.report
    receipt_path = destination.with_name(destination.name + ".gfs_v17_start.json")
    start = companion_path(destination)
    if "grid" not in sources:
        raise ValueError("the gfs_v17 start needs the mesh's orographic statistics; the init receipt names no --grid")
    oro_paths = orography_files(sources["grid"], mesh)
    tile_paths = soil_color_tiles()
    program = (["-m", "woof.hex.cuda_backend.packed_engine", "woof.gfs_v17_start"] if engine_python is None
               else ["-m", "woof.gfs_v17_start"])   # another interpreter may have no hex
    argv = [engine_python or sys.executable, *program, "--init", str(init), "--out", str(start),
            "--sfcanl", str(sfcanl), *ozone_argv,
            "--met-intermediate", str(met_intermediate), "--date", date, "--noahmp-table", str(table),
            "--receipt", str(receipt_path)]
    for path in oro_paths:
        argv.extend(("--orography", str(path)))
    for path in tile_paths:
        argv.extend(("--soil-color-tile", str(path)))
    fix_paths = stage_gfs_v17_fix_files(date)

    cache_key = None
    cache_hit = False
    if _gfs_v17_cache_enabled() and (engine_python is None or Path(engine_python).resolve() == Path(sys.executable).resolve()):
        try:
            cache_key = _companion_cache_key(
                init=init, sfcanl=sfcanl, o3_grib=o3_grib, date=date, table=table,
                orography=oro_paths, tiles=tile_paths, met_intermediate=met_intermediate, precision="double",
            )
            cache_hit = _try_restore_companion(cache_key, start, receipt_path)
        except Exception:
            cache_key = None
            cache_hit = False

    if not cache_hit:
        completed = subprocess.run(argv, capture_output=True, text=True)
        log = destination.with_name(destination.name + ".gfs_v17_start.log")
        log.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
        if completed.returncode:
            start.unlink(missing_ok=True)
            raise ValueError(start_failure_text(completed.returncode, completed.stderr, log))
        if cache_key is not None and start.is_file() and receipt_path.is_file():
            try:
                _store_companion(cache_key, start, json.loads(receipt_path.read_text(encoding="utf-8")))
            except Exception:
                pass

    # The water table in balance with the start's deepest soil layer (woof.hex.gfs_v17_water_table): the cold start's
    # 2.5 m on every land cell wetted the 1-2 m layer of dry columns from the first step (ICON start of 4 Dec 2026 00Z:
    # land mean 0.340 to 0.385 in 6 h) and drained wet ones.  After the cache, so a restored start is balanced too.
    from .gfs_v17_water_table import balance_start, first_line
    # A start made from a run's own frame takes the run's land (after the cache, whose copy is the analysis's own, and
    # before the water table, which is balanced against the soil water).  No file beside the init: nothing is read.
    month = int("".join(c for c in str(date) if c.isdigit())[4:6])
    run_surface = apply_run_surface(start, init.with_name(RUN_SURFACE_FILE), table, month)
    water_table = balance_start(start, table)
    print(first_line(water_table), file=sys.stderr, flush=True)
    # A sea-surface temperature patch (woof hex hillclimb edit's sst edit; experimental, off by default), after the
    # cache so a restored start is patched too and the cached copy stays the analysis's own. Unset, nothing is read.
    sea_patch = apply_sea_patch(start, os.environ.get(SEA_PATCH_ENV))

    # Single-copy private working init: copy original init ONCE into a private working file,
    # inject analysis o3mr if absent, augment in place via ordinary(..., in_place=True, source_init=init),
    # and promote the result atomically to destination (fixing both double whole-init copying and
    # the no-op branch where ordinary returned the temporary working path before it was unlinked).
    ordinary_receipt = None
    if ordinary is None:
        tmp_dst = destination.with_name(f"{destination.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
        try:
            shutil.copyfile(init, tmp_dst)
            tmp_dst.replace(destination)
        finally:
            tmp_dst.unlink(missing_ok=True)
    else:
        working = destination.with_name(f"{destination.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.o3mr-staged.nc")
        working.unlink(missing_ok=True)
        try:
            shutil.copyfile(init, working)
            _inject_o3mr_if_absent(start, working)
            result_path, ordinary_receipt = _call_ordinary(
                ordinary, working, destination, physics, start_time, source_init=init
            )
            if not destination.exists():
                result_p = Path(result_path)
                if result_p.exists() and result_p != init:
                    result_p.replace(destination)
                elif working.exists():
                    working.replace(destination)
        finally:
            working.unlink(missing_ok=True)
    receipt = json.loads(receipt_path.read_text())
    receipt.update(source_init=str(init), suite=SUITE, argv=argv, start_fields=str(start),
                   radiation_fix_files=[str(p) for p in fix_paths], companion_cache_hit=cache_hit,
                   water_table=water_table)
    if sea_patch is not None:
        receipt["sea_patch"] = sea_patch
    if run_surface is not None:
        receipt["run_surface"] = run_surface
    if ordinary_receipt is not None:
        receipt['ordinary_physics_init'] = ordinary_receipt
    receipt["gfs_v17_sources"] = sources_report if sources_report is not None else {
        "source": source or "gfs", "passthrough": True, "substitutes": {}}
    destination.with_name(destination.name + ".provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return destination, receipt


def limited_area_start_cells(mesh, n_columns: int):
    """The start file's cell for each of one card's ``n_columns`` host columns, and the mesh's cell count, for a
    limited-area mesh; None when the host holds exactly the mesh's columns (a global mesh: nothing to register).

    A limited-area host holds the mesh's ``nCells`` columns and one garbage column last, a copy of the donor cell
    (``cuda_regional_forecast_v841.pad_regional_physics_column``). The gfs_v17 start beside the init holds the
    mesh's cells only, in the mesh's original order (``cell_order_original`` when the preparation reordered it). The
    garbage column reads the donor's start, as a limited-area rank and a local time-step class already do
    (``samehost_rank_group_v841.op_construct``, ``gfs_v17_lts.class_cells``); the mesh width stays ``nCells``.
    """
    import numpy as np

    total = int(mesh.dimensions["nCells"])
    if int(n_columns) == total:
        return None
    if int(n_columns) != total + 1:
        raise ValueError(f"gfs_v17 on a limited-area mesh: the host holds {int(n_columns)} columns, the mesh "
                         f"{total} cells and one garbage column")
    original = mesh.arrays.get("cell_order_original")
    order = (np.arange(total, dtype=np.int64) if original is None
             else np.asarray(original, dtype=np.int64).reshape(-1))
    donor = int((getattr(mesh, "attrs", None) or {}).get("regional_garbage_donor_cell", total - 1))
    return np.append(order, order[donor]), total


def register_one_card_limited_area(host) -> dict | None:
    """Register the gfs_v17 start's cells for one card's limited-area host, just before its backend is built.

    THE BREAKAGE THIS PREVENTS: the one-card driver registered the start with no cells, and the host read the
    start's first ``ncol`` values, one more than the file holds (the garbage column), so every limited-area gfs_v17
    forecast on one card stopped at construction on "cannot reshape array of size 51671 into shape (1, 51672)"
    (3 km Iowa region, 18 Dec 2026). None for a global mesh, another suite or a host with no start registered.
    """
    if host.get("regional") is None:
        return None
    try:
        from woof.core import gfs_v17_host
    except ImportError:
        return None
    path = gfs_v17_host.registered_start_file()
    if path is None:
        return None
    found = limited_area_start_cells(host["prepared"].mesh, int(host["constructor_values"]["n_columns"]))
    if found is None:
        return None
    cells, total = found
    gfs_v17_host.register_start_file(path, cells=cells, nmesh=total)
    # The drag's resolution row from the mesh's own cell areas, the array limited-area ranks register
    # (samehost_forecast_v841._whole_mesh_cell_area), not from the host's columns with the garbage copy in the mean.
    import numpy as np
    from woof.core import gfs_v17_whole_mesh

    mesh = host["prepared"].mesh
    area = getattr(mesh, "areaCell", None)
    if area is None:
        area = (getattr(mesh, "arrays", None) or {}).get("areaCell")
    if area is not None:
        gfs_v17_whole_mesh.register(cell_area=np.array(area, dtype=np.float64, copy=True))
    return {"start": str(path), "columns": int(cells.size), "mesh_cells": int(total),
            "garbage_reads_cell": int(cells[-1]), "mesh_cell_areas": area is not None}
