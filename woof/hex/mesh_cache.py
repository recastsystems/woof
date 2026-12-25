"""Mesh cache: a region's mesh stage (``mesh-plan --generate``) reused on its exact plan.

THE BREAKAGE THIS PREVENTS (WOOF gate row hex-region-refs-m001, a REFS member on a 3 km region, woof hex 0.7.8,
16 Dec 2026): every run of a region built its mesh again (parent grid, halo static, cull, vertical: 40 s on a customer
box, 65 s on a loaded one, 16 s on a home node) before anything else could read it, although nothing in it depends on
the cycle, the member or the source: two runs of that region on a home node (17 Dec 2026) wrote every mesh file with
the same sha256.

THE KEY is the plan: the ``mesh-plan`` words but the output folder, the woof hex code (one digest over its Python
sources), the mesh and static engines (each binary's sha256), the vertical declaration's bytes and the geography's
inventory (every file's name, size and modification time, as listed; its bytes are hashed only by the static leg).

AN ENTRY holds every file the stage wrote but its logs, and a manifest of each file's bytes and sha256; the receipts'
absolute paths are stored with the output folder as a placeholder. A HIT copies each file into the run's mesh folder,
hashing it on the way, writes the receipts with that folder, and admits the copy only when every file's sha256 is the
manifest's; any other outcome removes what it copied and the stage generates as before. A MISS generates as before and
then stores the entry (a temporary folder renamed into place, so a reader never sees half an entry).

WHERE: ``WOOF_HEX_MESH_CACHE`` (a folder, or ``off`` to generate every time), else ``mesh/`` under the cache root
(``$WOOF_HEX_CACHE_ROOT``, else ``$XDG_CACHE_HOME/gpuwm-hex``, else ``~/.cache/gpuwm-hex``; docs/caches.md).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid
from typing import Any, Sequence

SCHEMA = "gpuwm-hex.mesh-cache-entry/v1"
KEY_SCHEMA = "gpuwm-hex.mesh-cache-key/v1"
ENV = "WOOF_HEX_MESH_CACHE"
PLACEHOLDER = "@@GPUWM_HEX_MESH_DIR@@"
#: Files read and written with the output folder replaced (the stage's receipts and row file name it).
_TEXT_SUFFIXES = (".json",)
#: Not part of an entry: the stage's own logs (per run), and a partial file of a writer that stopped.
_SKIPPED_DIRS = ("logs",)
_CHUNK = 8 << 20


def cache_dir(environ=None) -> Path | None:
    """The cache folder, or None when WOOF_HEX_MESH_CACHE=off (the stage generates as before)."""
    environ = os.environ if environ is None else environ
    text = environ.get(ENV, "").strip()
    if text.lower() in ("off", "0", "none", "no", "false"):
        return None
    if text:
        return Path(text).expanduser().absolute()
    from .assets import hex_cache_root
    return Path(hex_cache_root(environ)).expanduser().absolute() / "mesh"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_digest() -> str:
    """One digest over woof hex's Python sources (names and bytes): any change to the code that writes a mesh, its
    admission or its receipts is a new key."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _geography(root: Path) -> str:
    """The geography's inventory: every file's name, size and modification time, following dataset links as the
    static's builder does; hidden entries are left out (static_cache.geography's rule)."""
    root = Path(root).resolve(strict=True)
    rows = []

    def walk(folder: Path, relative: Path, seen: frozenset):
        actual = folder.resolve(strict=True)
        if actual in seen:
            return
        for child in sorted(folder.iterdir()):
            if child.name.startswith("."):
                continue
            name = relative / child.name
            if child.is_dir():
                walk(child, name, seen | {actual})
            elif child.is_file():
                stat = child.stat()
                rows.append(f"{name.as_posix()}\t{stat.st_size}\t{stat.st_mtime_ns}")

    walk(root, Path(), frozenset())
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def _value(argv: Sequence[str], flag: str) -> str | None:
    words = [str(item) for item in argv]
    for index, word in enumerate(words):
        if word == flag and index + 1 < len(words):
            return words[index + 1]
        if word.startswith(flag + "="):
            return word.split("=", 1)[1]
    return None


def plan_key(argv: Sequence[str], *, memo: Path | None = None) -> dict[str, Any]:
    """The key document of a ``mesh-plan ... --generate --out-dir DIR`` command (its sha256 names the entry)."""
    from .engines import MESH, STATIC, resolve
    from .mesh_point import resolve_geog
    from .static_cache import digest

    words = [str(item) for item in argv]
    out = _value(words, "--out-dir")
    plan = [PLACEHOLDER if out is not None and word == out else word for word in words]
    engines = {}
    for name, spec, explicit in (("mesh", MESH, _value(words, "--mesh-exe")), ("static", STATIC, None)):
        path = resolve(spec, explicit)
        engines[name] = digest(path, memo)
    vertical = _value(words, "--vertical-spec")
    geog = _value(words, "--geog")
    return {"schema": KEY_SCHEMA, "argv": plan, "code": _code_digest(), "engines": engines,
            "vertical_spec_sha256": _sha256(Path(vertical)) if vertical else None,
            "geography": _geography(resolve_geog(Path(geog) if geog else None))}


def key_sha256(document: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _files(out_dir: Path) -> list[Path]:
    found = []
    for path in sorted(Path(out_dir).rglob("*")):
        relative = path.relative_to(out_dir)
        if relative.parts[0] in _SKIPPED_DIRS or not path.is_file() or path.is_symlink():
            continue
        if path.name.endswith((".part", ".partial", ".tmp")):
            continue
        found.append(relative)
    return found


def _copy_hashing(source: Path, destination: Path, *, text_from: str | None = None, text_to: str | None = None) -> str:
    """Copy ``source`` to ``destination`` (a text file with ``text_from`` replaced by ``text_to``) and return the
    sha256 of the bytes written."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    if text_from is not None:
        data = source.read_bytes().replace(text_from.encode(), text_to.encode())
        destination.write_bytes(data)
        digest.update(data)
        return digest.hexdigest()
    with source.open("rb") as reader, destination.open("wb") as writer:
        for block in iter(lambda: reader.read(_CHUNK), b""):
            digest.update(block)
            writer.write(block)
    return digest.hexdigest()


def store(cache: Path, key: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Store a freshly generated mesh folder under its key; an entry already there is kept (same key, same bytes)."""
    started = time.monotonic()
    name = key_sha256(key)
    entry = Path(cache) / name
    if (entry / "entry.json").is_file():
        return {"stored": False, "key": name, "reason": "already held"}
    out_dir = Path(out_dir).absolute()
    if not list(out_dir.glob("*.point-generate.json")):
        # A stage that wrote no plan receipt is not a mesh: stored, it would be "reused" as an empty folder.
        return {"stored": False, "key": name, "reason": "no point-generate receipt in the folder"}
    partial = Path(cache) / f".{name}.{uuid.uuid4().hex}.partial"
    files = []
    try:
        for relative in _files(out_dir):
            source = out_dir / relative
            text = source.suffix in _TEXT_SUFFIXES
            sha = _copy_hashing(source, partial / "files" / relative,
                                text_from=str(out_dir) if text else None, text_to=PLACEHOLDER if text else None)
            files.append({"path": relative.as_posix(), "text": text, "sha256": sha,
                          "bytes": (partial / "files" / relative).stat().st_size,
                          "run_sha256": sha if not text else _sha256(source)})
        document = {"schema": SCHEMA, "key": key, "key_sha256": name, "files": files,
                    "stored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (partial / "entry.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            os.replace(partial, entry)
        except OSError:
            if not (entry / "entry.json").is_file():
                raise
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return {"stored": True, "key": name, "files": len(files), "seconds": round(time.monotonic() - started, 3)}


def fetch(cache: Path, key: dict[str, Any], out_dir: Path) -> dict[str, Any] | None:
    """The entry's files in ``out_dir``, every one checked against its manifest sha256; None on a miss, or when a
    file does not check (what was copied is removed and the stage generates as before)."""
    started = time.monotonic()
    name = key_sha256(key)
    entry = Path(cache) / name
    try:
        document = json.loads((entry / "entry.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (document.get("schema") != SCHEMA or document.get("key") != key
            or not any(item["path"].endswith(".point-generate.json") for item in document.get("files", ()))):
        return None
    out_dir = Path(out_dir).absolute()
    written: list[Path] = []
    try:
        for item in document["files"]:
            destination = out_dir / item["path"]
            if destination.exists():
                raise FileExistsError(destination)
            written.append(destination)
            stored = _copy_hashing(entry / "files" / item["path"], destination,
                                   text_from=PLACEHOLDER if item["text"] else None,
                                   text_to=str(out_dir) if item["text"] else None)
            # A receipt is checked as stored (the placeholder in place of the folder) and then as written here.
            check = (_sha256(entry / "files" / item["path"]) if item["text"] else stored)
            if check != item["sha256"]:
                raise ValueError(f"{entry / 'files' / item['path']}: sha256 differs from the entry's manifest")
    except (OSError, ValueError) as error:
        for path in written:
            path.unlink(missing_ok=True)
        return {"hit": False, "key": name, "refused": str(error)}
    except BaseException:                   # Ctrl-C: half a mesh in the run's folder would stop the same command
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return {"hit": True, "key": name, "files": len(written), "seconds": round(time.monotonic() - started, 3)}


__all__ = ["ENV", "PLACEHOLDER", "cache_dir", "fetch", "key_sha256", "plan_key", "store"]
