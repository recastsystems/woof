"""One fetcher for large first-use files that are pinned to exact bytes.

Why it exists.  On 3 Dec 2026 a fresh rented machine needed the 2.28 GB
land-cover file for high-resolution terrain.  The engine knew one place to
get it (one public server), took it on one stream at about 4 MB/s, and on a
second machine that server refused it outright (HTTP 403, "unusual
traffic").  The file had to be carried by hand, and the two hand copies
then wrote into the same file at once.

What it does, for every file a row of ``pinned-files.v1.toml`` names:

* several sources per file, tried in order: the copies named in
  ``WOOF_STATIC_MIRRORS`` first (a folder or URL on this network), then
  the table's sources.  Every source must serve the same bytes: a file is
  only used when its size and SHA-256 match the row;
* each source is read over many ranged streams by the Rust fetch backbone
  (``rw_fetch asset``), in chunks that survive a stopped process: the
  next try, from the same source or another one, fetches only the chunks
  that are missing;
* a file already in place with no record of where it came from (carried
  by hand) is checked against the pin and used;
* when every source fails, the refusal names each source with what it
  answered (HTTP status or network fault) and the one thing that fixes it
  by hand.

Python only orders the sources and words the messages; the bytes move and
are hashed in Rust.  Where the Rust backbone is not installed the same
sources are tried with the engine's Python transport (one stream), and a
line says so.
"""

from __future__ import annotations

import os
import shlex
import time
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

#: Extra copies to try before the table's sources: whitespace-separated
#: folders (holding the file under its own name) or base URLs.
MIRRORS_ENV = "WOOF_STATIC_MIRRORS"

TABLE_PATH = (Path(__file__).resolve().parent / "data" / "static_sources"
              / "pinned-files.v1.toml")
TABLE_SCHEMA = "gpuwm-pinned-files-v1"


@dataclass(frozen=True)
class Source:
    url: str
    #: Ranged streams this host is asked for at once; ``None`` takes the
    #: engine's default (16, under the box-wide connection cap).
    streams: int | None = None
    note: str = ""


@dataclass(frozen=True)
class PinnedFile:
    id: str
    file_name: str
    bytes: int
    sha256: str
    sources: tuple[Source, ...]
    md5: str | None = None
    licence: str = ""
    describes: str = ""


@lru_cache(maxsize=None)
def pinned_files(path: Path = TABLE_PATH) -> dict[str, PinnedFile]:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema") != TABLE_SCHEMA:
        raise ValueError(f"{path}: schema is {raw.get('schema')!r}, "
                         f"expected {TABLE_SCHEMA!r}")
    rows: dict[str, PinnedFile] = {}
    for entry in raw.get("file", ()):
        sources = tuple(
            Source(url=str(item["url"]),
                   streams=(None if item.get("streams") is None
                            else int(item["streams"])),
                   note=str(item.get("note", "")))
            for item in entry.get("source", ()))
        row = PinnedFile(
            id=str(entry["id"]), file_name=str(entry["file_name"]),
            bytes=int(entry["bytes"]), sha256=str(entry["sha256"]),
            md5=entry.get("md5"), licence=str(entry.get("licence", "")),
            describes=str(entry.get("describes", "")), sources=sources)
        if (len(row.sha256) != 64 or row.bytes <= 0 or not row.sources
                or row.id in rows):
            raise ValueError(f"{path}: row {row.id!r} needs a positive size, "
                             "a 64-digit SHA-256, at least one source and a "
                             "unique id")
        rows[row.id] = row
    return rows


def pinned_file(file_id: str) -> PinnedFile:
    try:
        return pinned_files()[file_id]
    except KeyError:
        raise KeyError(f"no pinned file {file_id!r} in {TABLE_PATH}; rows: "
                       f"{sorted(pinned_files())}") from None


def mirror_sources(file_name: str, environ=None) -> tuple[Source, ...]:
    """The copies ``WOOF_STATIC_MIRRORS`` names, as sources for one file."""
    value = (os.environ if environ is None else environ).get(MIRRORS_ENV, "")
    found = []
    for entry in value.split():
        if "://" in entry:
            url = entry if entry.endswith("/" + file_name) else (
                entry.rstrip("/") + "/" + file_name)
            found.append(Source(url=url, note=f"named in {MIRRORS_ENV}"))
            continue
        path = Path(entry).expanduser()
        candidate = path if path.name == file_name else path / file_name
        found.append(Source(url=candidate.resolve().as_uri(),
                            note=f"named in {MIRRORS_ENV}"))
    return tuple(found)


@dataclass
class Attempt:
    url: str
    outcome: str
    seconds: float


@dataclass
class FetchResult:
    path: Path
    url: str
    bytes: int
    sha256: str
    seconds: float
    #: "cached" (already there and recorded), "adopted" (already there,
    #: carried by hand, checked against the pin now) or "fetched".
    how: str
    resumed_bytes: int = 0
    streams: int = 0
    attempts: list[Attempt] = field(default_factory=list)

    def line(self, label: str) -> str:
        size = f"{self.bytes / 1e9:.2f} GB"
        if self.how != "fetched":
            return f"{label}: {size} {self.how} at {self.path}"
        moved = self.bytes - self.resumed_bytes
        rate = moved / max(self.seconds, 1e-9) / 1e6
        resumed = (f", {self.resumed_bytes / 1e9:.2f} GB resumed from an "
                   "earlier try" if self.resumed_bytes else "")
        return (f"{label}: {size} fetched in {self.seconds:.1f} s "
                f"({rate:.1f} MB/s on {self.streams or 1} stream(s){resumed}) "
                f"from {self.url}")


class PinnedFetchError(RuntimeError):
    """Every source of one pinned file failed."""

    def __init__(self, message: str, *, remedy: str, attempts: list[Attempt]):
        super().__init__(message + "\n" + remedy)
        self.message = message
        self.remedy = remedy
        self.attempts = attempts


def hand_fix(row: PinnedFile, dest: Path) -> str:
    """The one thing that fixes a failed fetch by hand."""
    dest = Path(dest)
    first = row.sources[0].url if row.sources else "the publisher"
    return (
        f"to fix it by hand: put the file at {dest} ({row.bytes:,} bytes, "
        f"SHA-256 {row.sha256}); for example "
        f"`scp OTHER-MACHINE:{shlex.quote(str(dest))} "
        f"{shlex.quote(str(dest))}` from a machine that has it, or open "
        f"{first} in a browser and move the file there.  Or name a copy "
        f"with {MIRRORS_ENV}=\"<folder or URL>\".  Then run the same "
        "command again: the file is checked against its pin and used.")


def _sha256(path: Path) -> str:
    from woof.geog_assets import GeogFetchError, sha256_file
    try:
        return sha256_file(path)
    except GeogFetchError:
        # rw_fetch is not installed: hash here so a hand-carried file is
        # still checked rather than refused for want of the tool.
        import hashlib
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        return digest.hexdigest()


def _rust_backbone():
    from woof import rustwx_fetch
    try:
        binary = rustwx_fetch.find_fetch_bin()
    except FileNotFoundError:
        return None
    if binary is None:
        return None
    ok, _ = rustwx_fetch.probe_fetch_bin(binary)
    return binary if ok else None


def _rust_transport(binary, source: Source, row: PinnedFile, dest: Path,
                    progress) -> dict:
    from woof import rustwx_fetch
    env = dict(os.environ)
    if source.streams is not None:
        env[rustwx_fetch.STREAMS_ENV] = str(source.streams)
    command = [os.fspath(binary), "asset", "--url", source.url,
               "--output", os.fspath(dest), "--bytes", str(row.bytes),
               "--sha256", row.sha256]
    reported = [0.0]

    def on_progress(received, total):
        now = time.monotonic()
        if now - reported[0] >= 10.0:
            reported[0] = now
            progress(f"{row.id}: {received / 1e9:.2f} of "
                     f"{(total or row.bytes) / 1e9:.2f} GB")

    return rustwx_fetch._run(command, what="asset", env=env,
                             on_progress=on_progress)


def _python_transport(source: Source, row: PinnedFile, dest: Path) -> dict:
    from woof.static import highres_fetch
    record = highres_fetch.fetch_file(
        source.url, dest, expected_bytes=row.bytes,
        expected_sha256=row.sha256, expected_md5=row.md5)
    return {"bytes": record.bytes, "sha256": record.sha256,
            "resumed_bytes": 0, "streams_used": 1}


def _reason(error: BaseException) -> str:
    text = " ".join(str(error).split())
    return text[:400] + ("..." if len(text) > 400 else "")


def fetch_pinned(row: PinnedFile, dest: Path, *, progress=print,
                 transport=None, environ=None) -> FetchResult:
    """Make ``dest`` hold exactly ``row``'s bytes, from the first source
    that serves them.

    The caller holds whatever lock keeps a second process of its own door
    off ``dest``; the Rust transport also locks its partial file, so two
    doors never write one file.  ``transport(source, row, dest)`` replaces
    the byte mover in tests.
    """
    dest = Path(dest)
    started = time.monotonic()
    if dest.is_file():
        size = dest.stat().st_size
        if size == row.bytes and _sha256(dest) == row.sha256:
            return FetchResult(path=dest, url=dest.as_uri(), bytes=size,
                               sha256=row.sha256, how="adopted",
                               seconds=time.monotonic() - started)
        progress(f"{row.id}: {dest} holds {size:,} bytes that are not the "
                 "pinned file; it is replaced only once the pinned file "
                 "has arrived whole")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The bytes arrive under a staging name and replace ``dest`` only when
    # they hash to the pin, so a failed fetch never costs the file in place.
    # The name is fixed, so a later try resumes the chunks an earlier one
    # left (``<staging>.rwpart``).
    staging = dest.with_name(dest.name + ".incoming")
    if staging.is_file():
        # A whole file an earlier call stopped short of moving into place.
        if (staging.stat().st_size == row.bytes
                and _sha256(staging) == row.sha256):
            os.replace(staging, dest)
            return FetchResult(path=dest, url=staging.as_uri(),
                               bytes=row.bytes, sha256=row.sha256,
                               how="adopted",
                               seconds=time.monotonic() - started)
        staging.unlink()
    sources = (*mirror_sources(row.file_name, environ), *row.sources)
    binary = None
    if transport is None:
        binary = _rust_backbone()
        if binary is None:
            from woof import native_package

            progress(f"{row.id}: the Rust fetch backbone (rw_fetch) is not "
                     "installed here, so each source is read on one stream; "
                     f"`{native_package.stage_command('rw_fetch')}` installs it")
    attempts: list[Attempt] = []
    for index, source in enumerate(sources):
        begun = time.monotonic()
        try:
            if transport is not None:
                record = transport(source, row, staging)
            elif binary is not None:
                record = _rust_transport(binary, source, row, staging, progress)
            else:
                record = _python_transport(source, row, staging)
        except Exception as error:  # noqa: BLE001 - every source is reported
            attempts.append(Attempt(source.url, _reason(error),
                                    time.monotonic() - begun))
            progress(f"{row.id}: {source.url} failed: {attempts[-1].outcome}; "
                     + ("trying the next source" if index + 1 < len(sources)
                        else "no source left"))
            continue
        if (record.get("sha256") != row.sha256
                or int(record.get("bytes", -1)) != row.bytes):
            attempts.append(Attempt(source.url, "served bytes that are not "
                                    "the pinned file", time.monotonic() - begun))
            staging.unlink(missing_ok=True)
            continue
        os.replace(staging, dest)
        # The Python transport's own record of the staging name is stale now.
        staging.with_name(staging.name + ".sha256.json").unlink(missing_ok=True)
        attempts.append(Attempt(source.url, "ok", time.monotonic() - begun))
        return FetchResult(
            path=dest, url=source.url, bytes=row.bytes, sha256=row.sha256,
            how="fetched", seconds=time.monotonic() - begun,
            resumed_bytes=int(record.get("resumed_bytes", 0) or 0),
            streams=int(record.get("streams_used", 1) or 1),
            attempts=attempts)
    tried = "; ".join(f"[{n}] {a.url} -> {a.outcome}"
                      for n, a in enumerate(attempts, 1))
    raise PinnedFetchError(
        f"could not download {row.file_name} ({row.bytes / 1e9:.2f} GB) from "
        f"any of its {len(attempts)} source(s): {tried}",
        remedy=hand_fix(row, dest), attempts=attempts)
