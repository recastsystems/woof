"""Acquire TEMPO's lookup tables, pinned by size and SHA-256.

TEMPO (NCAR/TEMPO, Apache-2.0) reads four lookup tables at init.  The
port's kernels pin TEMPO 9adf9ef (tempo_v3.0.3, the RRFS v2 pin); the
tables are TEMPO's published tempo_v3.1.0 release assets, whose table
builder is unchanged in substance from 9adf9ef: tables built from the pinned
source agree with them to 2.2e-12 relative (compiler rounding), see
docs/TEMPO-PORT.md.  A root holding other bytes is refused without
overwrite, as for the Thompson tables.

Root: ``WOOF_TEMPO_TABLE_ROOT`` or ``~/.woof/tables/tempo-v3``.  Source:
``WOOF_TEMPO_TABLE_SOURCE_ROOT`` (a directory holding the set), else the
release URL base (``WOOF_TEMPO_TABLE_ASSET_URL_BASE`` overrides it).
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import threading

from woof.core.thompson_contract import TableAsset, validate_table_assets
from woof.table_assets import (
    TableAssetError, classify_assets, classify_for_staging, fetch_asset_from_dir, fetch_asset_from_url,
    hold_tables,
)
from woof.tables import table_errors

TEMPO_TABLE_ROOT_ENV = "WOOF_TEMPO_TABLE_ROOT"
TEMPO_TABLE_SOURCE_ROOT_ENV = "WOOF_TEMPO_TABLE_SOURCE_ROOT"
TEMPO_TABLE_ASSET_URL_BASE_ENV = "WOOF_TEMPO_TABLE_ASSET_URL_BASE"
TEMPO_RELEASE_URL_BASE = "https://github.com/NCAR/TEMPO/releases/download/tempo_v3.1.0"

TEMPO_TABLE_ASSETS = (
    TableAsset("ccn_activate.bin", 35_288,
               "f2b8d3916560f9046f89f8ac5f32c5292a1800498fd75301e422f147c82a3dbd"),
    TableAsset("freeze_water_data_tempo_v3", 254_944_800,
               "4624120418c25b9c84865c7ab3e15fc4185437e947f23e308fd5f8f51d19aa54"),
    TableAsset("qr_acr_qg_data_tempo_v3", 674_697_960,
               "537d784eb479ca98c82b0c7f33530b3fff984a8c1181c7b08c5e1f1d5d6ee926"),
    TableAsset("qr_acr_qs_data_tempo_v3", 43_764_192,
               "09e1037a6dd79bb848b344332d9b33e53df15d356c222a3080eed6f5f5882ceb"),
)

#: The rain-snow collection table built with TEMPO's corrected snow moments (NCAR/TEMPO ace0eae,
#: "Fix flipped snow moment calculation", released with v3.3.0).  With ``bm_s = 2`` (TEMPO's value) the mass
#: moment IS the second moment; v3.0.3 to v3.2.5 put it through a temperature fit instead, in the column and
#: in the builder of this one table, so every snow moment (number, fall speed, riming, melting, echo) was
#: built on a second moment up to a quarter too small near 0 C.  Fast numerics runs the corrected moments with
#: this table; strict numerics keeps TEMPO v3.2.5 as released, with :data:`TEMPO_TABLE_ASSETS`.  The builder
#: itself is the same file in both releases, and the other three tables read no snow moment.
TEMPO_SNOW_MOMENTS_URL_BASE = "https://github.com/NCAR/TEMPO/releases/download/tempo_v3.3.0"
TEMPO_SNOW_MOMENTS_ASSET = TableAsset(
    "qr_acr_qs_data_tempo_v3", 43_764_192,
    "eda7daadf134774b522c6c5bfc59d491d5c1c92d591744e7afac8e07fdcd52a5")
#: Its folder under the TEMPO table root, which also holds links to the other three tables.
TEMPO_SNOW_MOMENTS_DIR = "snow-moments-v3.3.0"
#: ``upstream`` keeps the released v3.2.5 moments and table in fast numerics too (comparison runs).
TEMPO_SNOW_MOMENTS_ENV = "WOOF_TEMPO_SNOW_MOMENTS"

_VERIFIED_ROOTS: dict[str, tuple] = {}
_VERIFIED_LOCK = threading.Lock()


def _signature(root: Path) -> tuple | None:
    """Stat-only identity of the installed TEMPO set: one ``stat`` per file.

    Pin metadata plus size, mtime_ns, ctime_ns, inode and device of every
    asset.  A replaced, rewritten, truncated or removed file changes it, so
    the in-process cache falls through to full SHA-256 verification.
    """
    try:
        signature = []
        for asset in TEMPO_TABLE_ASSETS:
            info = (root / asset.filename).stat()
            signature.append((asset.filename, asset.bytes, asset.sha256,
                              info.st_size, info.st_mtime_ns, info.st_ctime_ns,
                              info.st_ino, info.st_dev))
        return tuple(signature)
    except OSError:
        return None


def _verified_in_process(root: Path, key: str) -> bool:
    """True when this process already verified ``root`` and nothing moved."""
    signature = _signature(root)
    if signature is None:
        return False
    with _VERIFIED_LOCK:
        return _VERIFIED_ROOTS.get(key) == signature


def tempo_table_root() -> Path:
    override = os.environ.get(TEMPO_TABLE_ROOT_ENV, "").strip()
    if override:
        return Path(override)
    return Path.home() / ".woof" / "tables" / "tempo-v3"


@table_errors("tempo")
def ensure_tempo_tables(root=None, *, source_dir=None) -> Path:
    """Verify or acquire the complete TEMPO table set.

    Once a process verifies ``root``, later calls return on the stat-only
    signature without taking the exclusive ``fetch-tables`` lock or
    re-hashing the 973 MB table set.  When every pinned file is already
    staged on disk, first-use verification runs lock-free (staging installs
    files atomically via ``os.replace`` after size + SHA-256 verification),
    so concurrent multi-GPU ranks never serialize on one ``fetch-tables``
    lock.  Missing or mismatched files take ``hold_tables(root)`` so only
    one writer stages into ``root``.  In the user's own table folder a table
    shorter than its pin is fetched again; other wrong bytes are refused
    without overwrite.
    """
    root = Path(root) if root is not None else tempo_table_root()
    key = str(root.resolve())
    if _verified_in_process(root, key):
        return root
    # Fast lock-free read-only verification when all pinned files already
    # exist on disk.  A writer only publishes a final filename via atomic
    # os.replace after verifying size + SHA-256, so a complete valid snapshot
    # whose stat signature is unchanged across classify_assets cannot observe
    # half-written bytes.
    before = _signature(root)
    if before is not None:
        _valid, invalid, absent = classify_assets(root, TEMPO_TABLE_ASSETS)
        if not invalid and not absent and _signature(root) == before:
            with _VERIFIED_LOCK:
                _VERIFIED_ROOTS[key] = before
            return root
    with hold_tables(root):
        signature = _signature(root)
        with _VERIFIED_LOCK:
            if signature is not None and _VERIFIED_ROOTS.get(key) == signature:
                return root
        _valid, invalid, absent = classify_for_staging(root, TEMPO_TABLE_ASSETS)
        if invalid:
            raise TableAssetError(
                "TEMPO table root holds different bytes; refusing without "
                "overwrite: " + "; ".join(invalid))
        if not absent:
            after = _signature(root)
            if after is not None:
                with _VERIFIED_LOCK:
                    _VERIFIED_ROOTS[key] = after
            return root
        source = source_dir or os.environ.get(TEMPO_TABLE_SOURCE_ROOT_ENV, "").strip() or None
        base = (os.environ.get(TEMPO_TABLE_ASSET_URL_BASE_ENV, "").strip().rstrip("/")
                or TEMPO_RELEASE_URL_BASE)
        root.mkdir(parents=True, exist_ok=True)
        for asset in absent:
            print(f"woof: TEMPO first use: staging {asset.filename} into {root} "
                  "(size + SHA-256 verified before install)", file=sys.stderr, flush=True)
            if source is not None:
                fetch_asset_from_dir(root, asset, Path(source))
            else:
                fetch_asset_from_url(root, asset, base + "/" + asset.filename)
        validate_table_assets(root, TEMPO_TABLE_ASSETS)
        after = _signature(root)
        if after is not None:
            with _VERIFIED_LOCK:
                _VERIFIED_ROOTS[key] = after
        print(f"woof: TEMPO tables at {root} verified (size + SHA-256)", file=sys.stderr)
        return root


#: Resolved table root -> the corrected set's folder, or None where it could not be had (said once).
_CORRECTED: dict[str, Path | None] = {}


def _corrected_signature(folder: Path) -> tuple | None:
    try:
        return tuple((folder / asset.filename).stat().st_size for asset in TEMPO_TABLE_ASSETS)
    except OSError:
        return None


def corrected_snow_tables(root) -> Path | None:
    """The folder holding TEMPO's tables with the corrected rain-snow table, staged under ``root`` at first use.

    None when ``WOOF_TEMPO_SNOW_MOMENTS=upstream``, and when the table cannot be staged (no network, a
    read-only root and home): the caller then runs TEMPO's released moments with the table made for them, and
    one line says so.  The moments and this table belong together, so a run never mixes the two.
    """
    if os.environ.get(TEMPO_SNOW_MOMENTS_ENV, "").strip().lower() == "upstream":
        return None
    root = Path(root)
    key = str(root.resolve())
    with _VERIFIED_LOCK:
        if key in _CORRECTED and (_CORRECTED[key] is None
                                  or _corrected_signature(_CORRECTED[key]) is not None):
            return _CORRECTED[key]
    found, reasons = None, []
    for home in dict.fromkeys((root, tempo_table_root())):
        try:
            found = _stage_corrected(root, home / TEMPO_SNOW_MOMENTS_DIR)
            break
        except (OSError, TableAssetError, RuntimeError, ValueError) as reason:
            reasons.append(f"{home}: {reason}")
    if found is None:
        print("woof: TEMPO's corrected rain-snow table could not be staged, so this run keeps TEMPO "
              "v3.2.5's own snow moments and table (" + "; ".join(reasons)[:400] + ")",
              file=sys.stderr, flush=True)
    with _VERIFIED_LOCK:
        _CORRECTED[key] = found
    return found


def _stage_corrected(root: Path, folder: Path) -> Path:
    asset = TEMPO_SNOW_MOMENTS_ASSET
    others = [a for a in TEMPO_TABLE_ASSETS if a.filename != asset.filename]

    def ready() -> bool:
        if _corrected_signature(folder) is None:
            return False
        _valid, invalid, absent = classify_assets(folder, (asset,))
        return (not invalid and not absent
                and all((folder / a.filename).stat().st_size == (root / a.filename).stat().st_size
                        for a in others))

    if ready():
        return folder
    with hold_tables(folder):
        if ready():
            return folder
        folder.mkdir(parents=True, exist_ok=True)
        _valid, invalid, absent = classify_assets(folder, (asset,))
        if invalid:
            (folder / asset.filename).unlink()
            absent = [asset]
        if absent:
            source = os.environ.get(TEMPO_TABLE_SOURCE_ROOT_ENV, "").strip()
            local = Path(source) / TEMPO_SNOW_MOMENTS_DIR if source else None
            print(f"woof: TEMPO first use: staging the corrected {asset.filename} (44 MB) into {folder} "
                  "(size + SHA-256 verified before install)", file=sys.stderr, flush=True)
            if local is not None and (local / asset.filename).is_file():
                fetch_asset_from_dir(folder, asset, local)
            else:
                fetch_asset_from_url(folder, asset, TEMPO_SNOW_MOMENTS_URL_BASE + "/" + asset.filename)
        for other in others:
            target, origin = folder / other.filename, (root / other.filename).resolve()
            if target.exists() or target.is_symlink():
                target.unlink()
            for place in (os.link, os.symlink, shutil.copyfile):
                try:
                    place(origin, target)
                    break
                except OSError:
                    continue
            else:
                raise OSError(f"{other.filename} could not be linked or copied into {folder}")
    if not ready():
        raise TableAssetError(f"{folder} does not hold the verified corrected table set")
    return folder


# --- Names of 3.0.19, kept for programs that import them ---
from woof import fetch_guard  # noqa: E402,F401
