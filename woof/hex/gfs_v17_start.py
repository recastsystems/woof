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

import json
import subprocess
import sys
from pathlib import Path

SUITE = "gfs_v17"


def is_gfs_v17(physics) -> bool:
    return bool(physics) and physics.get("suite") == SUITE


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
    import os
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
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "wb") as fh:
        for start, end in ranges:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            fh.write(urllib.request.urlopen(request, timeout=120).read())
    tmp.replace(out)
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
    import hashlib
    import os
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

    tiles = []
    for tile in range(1, 7):
        name = f"C768.mx025.soil_color.tile{tile}.nc"
        path = folder / name
        url = f"{FIX_BUCKET}/{name}"
        size, digest = SOIL_COLOR_PINS[tile]
        if not path.is_file() or path.stat().st_size == 0:
            if offline:
                raise FileNotFoundError(f"gfs_v17 start: soil-colour tile {name} is not in {folder} and WOOF_OFFLINE=1 "
                                        f"forbids fetching it from {url}")
            tmp = path.with_name(name + ".part")
            with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as fh:
                fh.write(response.read())
            bad = _check(tmp, size, digest)
            if bad:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"gfs_v17 start: soil-colour tile {name} fetched from {url} is wrong ({bad}); "
                                 f"nothing was written to {folder}")
            tmp.replace(path)
        else:
            bad = _check(path, size, digest)
            if bad:
                raise ValueError(f"gfs_v17 start: soil-colour tile {path} is wrong ({bad}); delete it to fetch it "
                                 f"again from {url}")
        tiles.append(path)
    return tiles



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
    argv = [engine_python or sys.executable, "-m", "woof.gfs_v17_start", "--init", str(init), "--out", str(start),
            "--sfcanl", str(sources["sfcanl"]), "--pgrb", str(o3_grib),
            "--met-intermediate", str(met_intermediate), "--date", date, "--noahmp-table", str(table),
            "--receipt", str(receipt_path)]
    if "grid" not in sources:
        raise ValueError("the gfs_v17 start needs the mesh's orographic statistics; the init receipt names no --grid")
    for path in orography_files(sources["grid"], mesh):
        argv.extend(("--orography", str(path)))
    for path in soil_color_tiles():
        argv.extend(("--soil-color-tile", str(path)))
    fix_paths = stage_gfs_v17_fix_files(date)
    completed = subprocess.run(argv, capture_output=True, text=True)
    log = destination.with_name(destination.name + ".gfs_v17_start.log")
    log.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
    if completed.returncode:
        start.unlink(missing_ok=True)
        lines = [line for line in completed.stderr.strip().splitlines() if line.strip()]
        cause = next((line for line in reversed(lines) if not line.startswith(" ") and ":" in line
                      and "exception was" not in line), lines[-1] if lines else "(no message)")
        raise ValueError(f"the gfs_v17 start failed: {cause} (whole log: {log})")
    # THE BREAKAGE THIS PREVENTS (1 Dec 2026): the forecast init was the raw init copied, so the
    # suite's species row had no tke_edmf or o3mr plane and every gfs_v17 forecast was refused at its start.  The
    # forecast init is the ordinary physics init (the row's planes, as every suite gets them) made from the init with
    # the analysis ozone of the start fields put on it; the companion file holds every other GFS field.
    import shutil
    ordinary_receipt = None
    if ordinary is None:
        shutil.copyfile(init, destination)
    else:
        staged = destination.with_name(destination.name + ".o3mr-staged.nc")
        staged.unlink(missing_ok=True)
        shutil.copyfile(init, staged)
        try:
            from netCDF4 import Dataset
            with Dataset(start) as src, Dataset(staged, "a") as dst:
                if "o3mr" not in dst.variables:
                    o3 = src.variables["o3mr"]
                    var = dst.createVariable("o3mr", o3.dtype, o3.dimensions)
                    var.setncatts({k: o3.getncattr(k) for k in o3.ncattrs() if k != "_FillValue"})
                    var[...] = o3[...]
            _, ordinary_receipt = ordinary(staged, destination, physics, start_time)
        finally:
            staged.unlink(missing_ok=True)
    receipt = json.loads(receipt_path.read_text())
    receipt.update(source_init=str(init), suite=SUITE, argv=argv, start_fields=str(start),
                   radiation_fix_files=[str(p) for p in fix_paths])
    if ordinary_receipt is not None:
        receipt['ordinary_physics_init'] = ordinary_receipt
    destination.with_name(destination.name + ".provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return destination, receipt
