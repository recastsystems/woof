"""The KIM drag's orographic statistics (MPAS-Model PR #1408) for any hex mesh: ``<mesh>.gwd-kim2026.nc``.

THE BREAKAGE THIS PREVENTS: the KIM drag (``config_gwdo_scheme='bl_kim_gwdo'``, MPAS PR #1409; selected by
name with ``gwdo_version=kim2026``, never the default) blocks the flow below the maximum sub-grid orography ``elvmax`` and
gives no drag at all where ``elvmax <= 50 m`` (bl_gwdo.F90:416).  No init a hex door writes carries
``elvmax`` (MPAS-A v8.4.2's init_atmosphere has none), so without this file every cell is no-drag and the
run looks like a drag run while carrying none.  The forecast refuses a KIM run with no ``elvmax``
(kim_gwdo_2026.gwdo_from_MPAS); this module makes the field so it never has to.

The file is ``rw_mpas_static --gwd-only --gwd-recipe kim2026`` on the run's mesh: MPAS PR #1408's whole
recipe (elvmax plus its revised var2d, con, oa1-4 and ol1-4, cell scaling 2.0), proven 0 of 28,182 words
different from native init_atmosphere v8.4.2 + PR #1408 on x1.2562.  The forecast reads
it after the init (hydration takes the last source that carries a field), so the KIM drag sees PR #1408's
statistics the way MPAS with both PRs would; a run on any other drag never reads it.

It is a product of the mesh and the 30-arc-second terrain and land use alone, so it is built once per mesh
(multi-core Rust), kept in the hex cache under the mesh's topology digest with a receipt, and reused; a file
``<mesh>.gwd-kim2026.nc`` beside the mesh file with a matching receipt is used too.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from .errors import MpasPortError

SCHEMA = "gpuwm-hex.kim-gwd-static/v1"
MANIFEST_SCHEMA = "gpuwm-hex.kim-gwd-static-manifest/v1"
RECIPE = "kim2026"
FILE_SUFFIX = ".gwd-kim2026.nc"
FIELDS = ("var2d", "con", "oa1", "oa2", "oa3", "oa4", "ol1", "ol2", "ol3", "ol4", "elvmax")
STATIC_DIR_ENV = "WOOF_HEX_KIM_GWD_DIR"
URL_BASE_ENV = "WOOF_HEX_KIM_GWD_URL_BASE"


class KimGwdStaticError(MpasPortError):
    """The statistics could not be built; the message names what is missing.

    A refusal like every door's (MpasPortError, itself a RuntimeError): the console prints its sentence and exits 2,
    and a composing door records it as refused.  As a bare RuntimeError a fresh install's stop reached the user as a
    traceback under "failed: KimGwdStaticError"."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def mesh_digest(mesh_file: str | Path) -> str:
    """The mesh's topology digest (latCell, lonCell, nEdgesOnCell, cellsOnCell): the same for a mesh's grid,
    static and init, so a door that builds on the grid and a forecast that names only the init share one file.

    A file that is not NetCDF is keyed by its bytes.  A NetCDF file whose read fails (a full temp folder or disk, an
    unreadable file) is refused naming the read error: keyed by its bytes it got another digest than its own mesh, and
    the drag statistics beside it were then refused as another mesh's ("Move that file away") while the read error
    was never printed."""
    try:
        import numpy as np
        from woof.netcdf_bridge import open_dataset
        dataset = open_dataset(Path(mesh_file))
        digest = hashlib.sha256(b"mpas-topology-v1")
        for name, dtype in (("latCell", "<f8"), ("lonCell", "<f8"), ("nEdgesOnCell", "<i4"), ("cellsOnCell", "<i4")):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(np.asarray(dataset.variables[name][:], dtype=dtype)).tobytes())
        return digest.hexdigest()
    except Exception as error:  # a file that is not NetCDF is keyed by its bytes instead
        if _is_netcdf(Path(mesh_file)) and _is_read_failure(error):
            import tempfile
            raise KimGwdStaticError(
                f"reading the mesh {mesh_file} failed ({type(error).__name__}: {str(error).strip() or 'no message'}); "
                f"the mesh's identity is read from its cells. If the temp folder ({tempfile.gettempdir()}) or the "
                "disk is full, free space (or point TMPDIR at a folder with room) and run again") from None
        return _sha256(Path(mesh_file))


def _is_netcdf(path: Path) -> bool:
    """True for a NetCDF classic/64-bit/CDF-5 or NetCDF-4 (HDF5) file, by its first bytes."""
    try:
        with open(path, "rb") as stream:
            head = stream.read(8)
    except OSError:
        return False
    return head[:3] == b"CDF" or head == b"\x89HDF\r\n\x1a\n"


def _is_read_failure(error: BaseException) -> bool:
    """An OSError or the NetCDF bridge's own decode/file error (not a missing topology variable)."""
    if isinstance(error, OSError):
        return True
    try:
        from woof.netcdf_bridge import NetcdfDecodeError
    except ImportError:
        return False
    return isinstance(error, NetcdfDecodeError)


def default_path(mesh_file: str | Path) -> Path:
    mesh_file = Path(mesh_file)
    stem = mesh_file.name.split(".nc")[0]
    return mesh_file.parent / f"{stem}{FILE_SUFFIX}"


def _cache_path(mesh_file: Path, digest: str) -> Path:
    from .assets import hex_cache_root
    return hex_cache_root() / "kim-gwd" / f"mesh-{digest[:24]}{FILE_SUFFIX}"


def load_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Load the pinned standard-mesh kim2026 static manifest (``woof/hex/data/kim-gwd-static.v1.json``)."""
    target = Path(__file__).resolve().parent / "data" / "kim-gwd-static.v1.json" if path is None else Path(path)
    doc = json.loads(target.read_text(encoding="utf-8"))
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise KimGwdStaticError(f"{target}: unexpected kim-gwd manifest schema {doc.get('schema')!r}")
    return doc


def manifest_entry(digest: str, *, manifest: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Return the pinned manifest entry for ``mesh_sha256 == digest``, or None."""
    try:
        doc = load_manifest() if manifest is None else manifest
    except (OSError, ValueError, KimGwdStaticError):
        return None
    for row in doc.get("meshes", ()):
        if row.get("mesh_sha256") == digest:
            return dict(row)
    return None


def _matches_manifest(out: Path, digest: str) -> bool:
    entry = manifest_entry(digest)
    if entry is None or not out.is_file():
        return False
    return out.stat().st_size == int(entry["bytes"]) and _sha256(out) == entry["output_sha256"]


def _matches(out: Path, digest: str) -> bool:
    if not out.is_file():
        return False
    try:
        receipt = json.loads(out.with_name(out.name + ".json").read_text(encoding="utf-8"))
        if (receipt.get("mesh_sha256") == digest
                and receipt.get("output_sha256") == _sha256(out)
                and receipt.get("recipe") == RECIPE):
            return True
    except (OSError, ValueError):
        pass
    return _matches_manifest(out, digest)


def _stage_from_url_base(mesh_file: Path, digest: str, target: Path, *, log=None, urlopen_fn=None) -> Path | None:
    """Stage a pinned kim2026 static file from a local/LAN ``WOOF_HEX_KIM_GWD_URL_BASE`` (no public mirror)."""
    import shutil
    import urllib.request
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    base = os.environ.get(URL_BASE_ENV, "").strip()
    if not base:
        return None
    entry = manifest_entry(digest)
    if entry is None:
        return None
    filename = entry["filename"]
    say = log or (lambda text: print(text, file=sys.stderr, flush=True))
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{os.getpid()}.part")
    try:
        if base.lower().startswith("file://"):
            src = Path(url2pathname(urlparse(base).path)) / filename
            if not src.is_file():
                return None
            shutil.copyfile(src, partial)
        elif "://" not in base:
            src = Path(base).expanduser() / filename
            if not src.is_file():
                return None
            shutil.copyfile(src, partial)
        else:
            url = base.rstrip("/") + "/" + filename
            opener = urlopen_fn or urllib.request.urlopen
            req = urllib.request.Request(url, headers={"User-Agent": "gpuwm-hex-kim-gwd/1"})
            with opener(req, timeout=180) as resp, open(partial, "wb") as out_fh:
                shutil.copyfileobj(resp, out_fh, length=1 << 20)
        if partial.stat().st_size != int(entry["bytes"]) or _sha256(partial) != entry["output_sha256"]:
            raise KimGwdStaticError(
                f"staged kim2026 static {filename} from {base} failed pinned size/SHA-256 verification"
            )
        os.replace(partial, target)
        record = {
            "schema": SCHEMA, "recipe": RECIPE, "mesh": str(mesh_file), "mesh_sha256": digest,
            "output": str(target), "output_sha256": entry["output_sha256"], "fields": list(FIELDS),
            "staged_from": base, "mesh_name": entry.get("mesh_name"),
        }
        target.with_name(target.name + ".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        say(f"kim2026 GWD statistics: staged {target} from {base}")
        return target
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def _describe_on_demand_refusal(gb: Any, artifact: str) -> str:
    """Exact reason ``woof.bridges.fetch_on_demand(artifact)`` returned False.

    Distinguishes a failed HTTP download (which already records the release URL and
    HTTP status in ``on_demand_failure``) from ``on_demand_fetch_offered(...) == False``
    (e.g., a git source checkout carrying ``tools/rustwx`` and an unpinned
    ``bridge-pins.json`` with ``release: null``) so refusals never fail silently.
    """
    failure = gb.on_demand_failure(artifact)
    if failure:
        return f" (on-demand bridge fetch failed: {failure})"

    reasons: list[str] = []
    if getattr(gb, "_INSPECTION_ONLY", False):
        reasons.append("inspection_only mode is active")
    if not gb.fetched_on_demand(artifact):
        reasons.append(f"{artifact} is not marked on_demand in woof.bridge_assets")
    crate = getattr(gb, "RUSTWX_CRATE_RELATIVE", "tools/rustwx")
    if gb.sources_present(crate):
        reasons.append(
            f"source checkout has {crate} present so on_demand_fetch_offered=False "
            "(build rw_mpas_static from source or set WOOF_HEX_RW_MPAS_STATIC)"
        )
    try:
        from woof import bridge_assets as _ba
    except ImportError as error:
        reasons.append(f"woof.bridge_assets not importable: {error}")
    else:
        try:
            pins = _ba.load_pins()
        except _ba.BridgeAssetError as error:
            reasons.append(f"bridge-pins.json error: {error}")
        else:
            if pins.release is None:
                reasons.append(
                    "bridge-pins.json has release=null (unpinned dev tree; "
                    "release bridge asset is not published/pinned here)"
                )
            else:
                platform = _ba.host_platform()
                bundle = pins.bundle_for(platform) if platform else None
                if bundle is None:
                    reasons.append(
                        f"bridge-pins.json release={pins.release} has no bundle for platform {platform!r}"
                    )
                else:
                    url = _ba.bundle_url(pins, bundle)
                    reasons.append(
                        f"release={pins.release} bundle={url} was not offered by on_demand_fetch_offered"
                    )
    detail = "; ".join(reasons) if reasons else "on_demand_fetch_offered returned False with no failure recorded"
    return f" (on-demand bridge fetch not attempted: {detail})"


FETCH_COMMAND = "woof fetch-bridges --partial --artifact rw_mpas_static"


def _bridge_bundle_name() -> str:
    """This install's pinned bridges archive (``gpuwm-bridges-v<release>-<platform>.zip``), or a generic name."""

    try:
        from woof import bridge_assets as _ba
        pins = _ba.load_pins()
        bundle = pins.bundle_for(_ba.host_platform())
        if bundle is not None:
            return bundle.filename
    except Exception:  # a refusal must still print when the pins cannot be read
        pass
    return "the gpuwm-bridges-v<version>-<platform>.zip of the installed woof release"


def missing_builder_text(out: str | Path, exe: str | Path | None, fetch_note: str = "",
                         ladder_note: str = "") -> str:
    """The refusal when no ``rw_mpas_static`` here takes ``--gwd-recipe``.

    THE BREAKAGE THIS PREVENTS: on a fresh install (empty HOME, before the engine release's bridge assets are
    public) a gfs_v17 or KIM-drag run stopped with a message about a binary's flags; the user was not told which
    file was missing or the one command that makes it.  It names the file first, then the command that fetches its
    builder, the offline form of that command, and the two settings that stand in for it.
    """

    out = Path(out)
    bundle = _bridge_bundle_name()
    found = (f"{exe} has no --gwd-recipe (it predates MPAS PR #1408's statistics, so it cannot write elvmax and the "
             f"drag would be zero everywhere)" if exe is not None else "no rw_mpas_static was found")
    return (
        f"the KIM drag (gfs_v17's drag, or --physics gwdo_version=kim2026) needs the kim2026 orographic statistics "
        f"file {out.name} for this mesh (built once into {out.parent}), and no rw_mpas_static here can build it: "
        f"{found}.\n"
        f"Fetch the builder, then run the same command again:\n"
        f"  {FETCH_COMMAND}\n"
        f"Offline, or before this release's assets are published, from a folder holding {bundle}:\n"
        f"  {FETCH_COMMAND} --from DIR\n"
        f"Or set WOOF_HEX_RW_MPAS_STATIC to an rw_mpas_static that takes --gwd-recipe, or put a built "
        f"{out.name} in the folder {STATIC_DIR_ENV} names. A suite other than gfs_v17 can run the v8.4.2 drag "
        f"instead with --physics gwdo_version=v842."
        + (f"\nWhy the builder was not fetched automatically:{fetch_note}" if fetch_note else "")
        + (f"\nWhere rw_mpas_static was looked for: {ladder_note}" if ladder_note else ""))


def _has_recipe(exe: Path | None) -> bool:
    """Whether this rw_mpas_static takes ``--gwd-recipe``."""

    if exe is None:
        return False
    probe = subprocess.run([str(exe), "--help"], capture_output=True, text=True)
    return "--gwd-recipe" in probe.stdout + probe.stderr


def build(mesh_file: str | Path, out: str | Path, geog: str | Path | None = None, *,
          log=None) -> dict[str, Any]:
    """``rw_mpas_static --gwd-only --gwd-recipe kim2026`` on ``mesh_file``; writes ``out`` and its receipt."""
    from . import engines
    mesh_file, out = Path(mesh_file), Path(out)
    say = log or (lambda text: print(text, file=sys.stderr, flush=True))
    ladder_note = ""
    try:
        exe: Path | None = engines.resolve(engines.STATIC)
    except engines.EngineRefusal as error:
        # No rw_mpas_static at all on the ladder: the same fetch below can still supply the builder.
        exe, ladder_note = None, str(error)
    def _probe_candidates(extra=()):
        seen: list[Path] = []
        for group in (engines.gpuwm_candidates(engines.STATIC), extra):
            for c in group:
                p = Path(c)
                if p not in seen:
                    seen.append(p)
        return next((p for p in seen if p.is_file() and _has_recipe(p)), None)

    fetch_note = ""
    if not _has_recipe(exe):
        # The wheel bundles its own rw_mpas_static (engine-bridges.json, for binary64 statics) and the ladder
        # reads it first; it predates the recipe.  The engine's own builder (gpuwm >= 3.0.6 carries
        # --gwd-recipe kim2026) writes only the GWD fields here, so it is used for this file alone.
        found_builder = _probe_candidates()
        if found_builder is None:
            # On a fresh HOME / fresh install, rw_mpas_static is an on-demand bridge artifact in woof
            # (woof.bridge_assets.BUNDLED_ARTIFACTS, on_demand=True). Stage it via woof.bridges.fetch_on_demand
            # (verified by size + SHA-256 into ~/.woof/bridges/v<ver>/), matching mapped_intermediate.py.
            # Never swallow exceptions from woof.bridges here; only treat an absent woof package as not installed.
            try:
                from woof import bridges as _gb
            except ImportError as error:
                fetch_note = f" (on-demand bridge fetch unavailable: {error})"
            else:
                if _gb.fetch_on_demand("rw_mpas_static"):
                    extra = list(engines._directory_candidates(engines.STATIC))
                    art = _gb.find_artifact("WOOF_RW_MPAS_STATIC", _gb.executable_name("rw_mpas_static"))
                    if art is not None:
                        extra.insert(0, Path(art))
                    found_builder = _probe_candidates(extra)
                else:
                    fetch_note = _describe_on_demand_refusal(_gb, "rw_mpas_static")
        if found_builder is not None:
            exe = found_builder
    if not _has_recipe(exe):
        raise KimGwdStaticError(missing_builder_text(out, exe, fetch_note, ladder_note))
    out.parent.mkdir(parents=True, exist_ok=True)
    # a name of its own: two first runs on one machine build the same cached file at the same time
    partial = out.with_name(f".{out.name}.{os.getpid()}.{secrets.token_hex(4)}.partial")
    argv = [str(exe), "--grid", str(mesh_file), "--out", str(partial), "--gwd-only", "--gwd-recipe", RECIPE,
            "--receipt", str(partial) + ".receipt.json"]
    if geog is not None:
        argv += ["--geog", str(geog)]
    started = time.monotonic()
    result = subprocess.run(argv, capture_output=True, text=True)
    seconds = round(time.monotonic() - started, 1)
    if result.returncode != 0:
        partial.unlink(missing_ok=True)
        raise KimGwdStaticError(f"rw_mpas_static --gwd-recipe {RECIPE} exited {result.returncode}:\n"
                                f"{engines.refusal_text(result.stderr, result.stdout)}")
    native = json.loads(Path(str(partial) + ".receipt.json").read_text(encoding="utf-8"))
    Path(str(partial) + ".receipt.json").unlink(missing_ok=True)
    os.replace(partial, out)
    record = {"schema": SCHEMA, "recipe": RECIPE, "mesh": str(mesh_file), "mesh_sha256": mesh_digest(mesh_file),
              "output": str(out), "output_sha256": _sha256(out), "fields": list(FIELDS),
              "builder": str(exe), "builder_sha256": _sha256(exe), "argv": argv[1:], "seconds": seconds,
              "parallelism": "rw_mpas_static rayon pool (all cores)", "builder_receipt": native}
    receipt = partial.with_name(partial.name + ".json")
    receipt.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(receipt, out.with_name(out.name + ".json"))
    say(f"kim2026 GWD statistics: built {out} in {seconds} s")
    return record


def ensure(mesh_file: str | Path, geog: str | Path | None = None, *, log=None) -> Path:
    """The PR #1408 statistics for ``mesh_file``: reused when a receipt names the same mesh, else built."""
    mesh_file = Path(mesh_file).resolve()
    if not mesh_file.is_file():
        raise KimGwdStaticError(f"the mesh file {mesh_file} the KIM statistics are built on does not exist")
    digest = mesh_digest(mesh_file)
    beside = default_path(mesh_file)
    cached = _cache_path(mesh_file, digest)
    search_paths = []
    env_dir = os.environ.get(STATIC_DIR_ENV, "").strip()
    if env_dir:
        search_paths.append(Path(env_dir).expanduser() / f"mesh-{digest[:24]}{FILE_SUFFIX}")
    search_paths.extend((cached, beside))
    for out in search_paths:
        if _matches(out, digest):
            return out
    staged = _stage_from_url_base(mesh_file, digest, cached, log=log)
    if staged is not None:
        return staged
    if geog is None:
        from .mesh_point import PointPlanRefusal, resolve_geog
        try:
            geog = resolve_geog(None)
        except PointPlanRefusal:
            geog = None  # rw_mpas_static's own ladder names what it is missing
    # The cache root is the one setting that says where the file lives (WOOF_HEX_CACHE_ROOT, else the user's
    # cache folder); a built copy kept elsewhere is named by WOOF_HEX_KIM_GWD_DIR, read above.  A second, hidden
    # read of the home cache under a different cache root is not made.
    build(mesh_file, cached, geog, log=log)
    return cached


def mesh_file_of(arguments: Any) -> Path | None:
    """The file carrying the run's mesh topology: --grid, else --static, else --init."""
    for name in ("grid", "static", "init"):
        value = getattr(arguments, name, None)
        if value is not None and Path(value).is_file():
            return Path(value)
    return None


def forecast_args_select_kim(argv: Sequence[str]) -> bool:
    """Does a planned forecast argv run the KIM drag (MPAS suite route, correct mode, suite YSU drag)?"""
    items = [str(a).split("=", 1)[1] if str(a).startswith("--forecast-arg=") else str(a) for a in argv]
    from .physics_default import ensure as _default_physics
    items = _default_physics(items)  # a forecast that names no physics runs the default MPAS suite
    physics, suite, mode, backend = [], None, "correct", None
    i = 0
    while i < len(items):
        flag, eq, value = items[i].partition("=")
        if flag in ("--physics", "--physics-suite", "--physics-mode", "--physics-backend"):
            if not eq:
                value = items[i + 1] if i + 1 < len(items) else ""
                i += 1
            if flag == "--physics":
                physics.append(value)
            elif flag == "--physics-suite":
                suite = value
            elif flag == "--physics-mode":
                mode = value
            else:
                backend = value
        i += 1
    named = {k.strip().casefold(): v.strip().strip("\"'") for k, _, v in (p.partition("=") for p in physics)}
    if suite == "gfs_v17":
        return True
    if named.get("config_gwdo_scheme") == "bl_kim_gwdo":
        return True
    if named.get("config_gwdo_scheme") not in (None, "suite"):
        return False
    if suite is None and backend != "mpasphys":
        return False
    from .mpasphys.gwdo_version import default_version, normalise, LATEST
    version = normalise(named["gwdo_version"]) if "gwdo_version" in named else default_version(mode)
    if version != LATEST:
        return False
    from .physics_suites import load_table
    suites = (load_table().get("mpas_suites") or {}).get("suites", {})
    return (suites.get(suite or "mesoscale_reference") or {}).get("config_gwdo_scheme") == "bl_ysu_gwdo"


def prepare_for_forecast(forecast_argv: Sequence[str], mesh_file: str | Path, geog: str | Path | None = None,
                         *, log=None) -> Path | None:
    """At a door's prepare stage: build the KIM statistics the planned forecast will read, before any card."""
    if not forecast_args_select_kim(forecast_argv):
        return None
    return ensure(mesh_file, geog, log=log)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="python -m woof.hex.kim_gwd_static", description=__doc__.split("\n\n")[0])
    parser.add_argument("--mesh", type=Path, required=True, help="grid, static or init carrying the mesh")
    parser.add_argument("--geog", type=Path)
    args = parser.parse_args(argv)
    try:
        print(ensure(args.mesh, args.geog))
    except KimGwdStaticError as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
