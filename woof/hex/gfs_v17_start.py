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


def analysis_sources(init: Path) -> dict:
    """The pgrb2 and sfcanl the ordinary door fetched for this init, from its init-source-receipt.json."""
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
    argv = receipt.get("init_argv") or []
    if "--grid" in argv:
        found["grid"] = Path(argv[argv.index("--grid") + 1])
    return found


def orography_files(grid: Path, mesh_name: str | None = None) -> list[Path]:
    """The mesh's orographic statistics the GFS v17 drag reads: MPAS PR #1408's (var2d con oa ol + elvmax, the
    drag's blocking height) and the GSL generator's ls/ss sets.  Both are built from the 30" terrain once per mesh.

    THE BREAKAGE THIS PREVENTS: without them the GFS v17 GSL drag would run on zero statistics (no blocking below
    elvmax, no small-scale or form drag) and look like a drag run while carrying none."""
    from . import kim_gwd_static
    from .ugwp_oro import default_path, ensure, statistics_for
    grid = Path(grid)
    mesh = grid.name.split(".grid.nc")[0]
    kim = kim_gwd_static.ensure(grid)
    # Chosen by the mesh identity each file records (woof.hex.ugwp_oro.statistics_for), never by name or time stamp.
    # The forecast's own mesh name first (the file its forecast door reads beside the grid), then the grid's.
    names = tuple(dict.fromkeys(n for n in (mesh_name, mesh, f"hex-{mesh}-native") if n))
    oro = statistics_for(grid, names)
    if oro is None:
        oro = default_path(grid, mesh)
        ensure(grid, oro)
    return [Path(kim), oro]


def fetch_o3mr(sources, out: Path) -> Path:
    """The analysis O3MR records (41 isobaric levels), by byte range from the same public pgrb2 the init was decoded
    from.  The ordinary door fetches only the records its Vtable decodes, and O3MR is not one of them.

    With ``WOOF_OFFLINE=1`` nothing is fetched: a missing ``out`` stops the start before any connection, naming the
    file it needs and where it would have come from."""
    import urllib.request
    if out.is_file() and out.stat().st_size > 0:
        return out
    url, index_url = sources.get("pgrb_url"), sources.get("pgrb_index_url")
    if os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        raise FileNotFoundError(
            f"gfs_v17 start: the analysis ozone (the O3MR records on isobaric levels, GRIB2) is not at {out} and "
            f"WOOF_OFFLINE=1 forbids fetching it from {url or 'the analysis'} (index {index_url or 'none recorded'}); "
            "put those records at that path, or run the start once without WOOF_OFFLINE")
    if not url or not index_url:
        raise ValueError("the gfs_v17 start needs the analysis O3MR; the init receipt names no pgrb2 URL to fetch it from")
    lines = urllib.request.urlopen(index_url, timeout=60).read().decode().splitlines()
    ranges = []
    for i, line in enumerate(lines):
        parts = line.split(":")
        if len(parts) > 4 and parts[3] == "O3MR" and parts[4].endswith(" mb"):
            end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
            ranges.append((int(parts[1]), end))
    if not ranges:
        raise ValueError(f"{index_url} lists no O3MR on isobaric levels")

    def _fetch_one(span: tuple[int, int | str]) -> bytes:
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
                raise ValueError(f"O3MR range bytes={start_b}-{end_b} returned {len(data)} B, expected {expected} B")
        elif not data:
            raise ValueError(f"O3MR range bytes={start_b}- returned 0 B")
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
    root = Path(os.environ.get("WOOF_HEX_CACHE_ROOT") or Path.home() / ".cache" / "woof hex")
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
            try:
                with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as fh:
                    fh.write(response.read())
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
    say(f"gfs_v17 fix files: ensuring 19 radiation/photochem tables + MERRA-2 months ({n1:02d}, {n2:02d}) "
        f"in {grf.default_gfs_v17_cache_dir()}")
    staged = grf.stage_gfs_v17_fix_files(months=(n1, n2), year=y, verify=True)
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
    root = Path(os.environ.get("WOOF_HEX_CACHE_ROOT") or Path.home() / ".cache" / "woof hex")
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


def prepare_gfs_v17_init(init, destination, physics, start_time, *, engine_python=None, ordinary=None, mesh=None):
    init, destination = Path(init), Path(destination)
    if destination.exists():
        raise ValueError(f"physics initialization destination already exists: {destination}")
    sources = analysis_sources(init)
    date = start_time or sources["cycle"]
    if not date:
        raise ValueError("the gfs_v17 start needs the initial state's valid time")
    import woof
    engine_root = Path(woof.__file__).resolve().parent
    met_intermediate = engine_met_intermediate()
    table = engine_root / "data" / "gfs_v17" / "noahmptable.tbl"
    o3_grib = fetch_o3mr(sources, sources["pgrb"].with_name(sources["pgrb"].name + ".o3mr.grib2"))
    receipt_path = destination.with_name(destination.name + ".gfs_v17_start.json")
    start = companion_path(destination)
    if "grid" not in sources:
        raise ValueError("the gfs_v17 start needs the mesh's orographic statistics; the init receipt names no --grid")
    oro_paths = orography_files(sources["grid"], mesh)
    tile_paths = soil_color_tiles()
    argv = [engine_python or sys.executable, "-m", "woof.gfs_v17_start", "--init", str(init), "--out", str(start),
            "--sfcanl", str(sources["sfcanl"]), "--pgrb", str(o3_grib),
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
                init=init, sfcanl=sources["sfcanl"], o3_grib=o3_grib, date=date, table=table,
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
            lines = [line for line in completed.stderr.strip().splitlines() if line.strip()]
            cause = next((line for line in reversed(lines) if not line.startswith(" ") and ":" in line
                          and "exception was" not in line), lines[-1] if lines else "(no message)")
            raise ValueError(f"the gfs_v17 start failed: {cause} (whole log: {log})")
        if cache_key is not None and start.is_file() and receipt_path.is_file():
            try:
                _store_companion(cache_key, start, json.loads(receipt_path.read_text(encoding="utf-8")))
            except Exception:
                pass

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
                   radiation_fix_files=[str(p) for p in fix_paths], companion_cache_hit=cache_hit)
    if ordinary_receipt is not None:
        receipt['ordinary_physics_init'] = ordinary_receipt
    destination.with_name(destination.name + ".provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return destination, receipt
