# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the hillclimb benchmark core: the case table, the bench root, hashing and fetching.

EXPERIMENTAL, opt-in: nothing here runs unless a ``woof hex hillclimb bench|verify`` word is called; no forecast
path imports it.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable
import urllib.request
from ..netcdf_lock import NETCDF

DATA = Path(__file__).resolve().parent.parent / "data" / "hillclimb"
CASES_FILE = DATA / "cases.v1.json"
SCORER_FILE = DATA / "scorer.v1.json"
MANIFEST_FILE = DATA / "manifest.v1.json"
USER_AGENT = "gpuwm-hex-hillclimb/1"


class BenchError(RuntimeError):
    """A hillclimb bench word refuses, and says why (exit 2)."""


# ----------------------------------------------------------------------------------------------------------------- json

def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


#: NetCDF global attributes that carry no content: MPAS writes a fresh random ``file_id`` into every file it
#: creates, so two builds of the same init differ in it alone (measured: c-2025010600's init built twice, every
#: variable equal, file_id different).
VOLATILE_NC_ATTRS = frozenset({"file_id", "gpuwm_provenance"})
#: ``gpuwm_provenance`` names the install path of the binary that wrote the file (``rw_mpas_init from
#: <one environment>/site-packages/...`` against ``<another>/...``): the same start built on two machines, every
#: variable equal, differed in it alone (measured on c-2025112512, a 32 GB card's host against a rented box).


#: The content digest's rule; a stored digest made under another rule is computed again.
NC_DIGEST_RULE = 2


def nc_content_digest(path: Path) -> str:
    """sha256 over a NetCDF file's content: dimensions, variables (name, dtype, shape, attributes, bytes) and global
    attributes except the volatile ones; equal content gives an equal digest whatever the file's random ids."""

    import netCDF4
    import numpy as np

    h = hashlib.sha256()
    with NETCDF, netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        d.set_auto_scale(False)
        for k in sorted(d.ncattrs()):
            if k not in VOLATILE_NC_ATTRS:
                h.update(f"g:{k}={d.getncattr(k)!r}\n".encode())
        for name, dim in sorted(d.dimensions.items()):
            h.update(f"d:{name}={len(dim)}\n".encode())
        for name in sorted(d.variables):
            v = d[name]
            a = np.ascontiguousarray(v[:])
            h.update(f"v:{name}|{a.dtype.str}|{a.shape}|".encode())
            for k in sorted(v.ncattrs()):
                h.update(f"{k}={v.getncattr(k)!r};".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def tree_digest(root: Path, exclude_parts: tuple[str, ...] = ()) -> dict:
    """sha256 over the sorted (relative path, file sha256) list of a package tree; caches and bytecode left out, and
    any path with a part in ``exclude_parts``."""

    rows = []
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if exclude_parts and any(part in exclude_parts for part in p.relative_to(root).parts):
            continue
        rows.append(f"{p.relative_to(root).as_posix()}\t{sha256_file(p)}")
    return {"files": len(rows), "sha256": sha256_text("\n".join(rows))}


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------------------------- cases

def load_cases(path: Path = CASES_FILE) -> dict:
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    if table.get("schema") != "gpuwm-hex.hillclimb-cases/1":
        raise BenchError(f"{path}: not a hillclimb case table (schema {table.get('schema')!r})")
    return table


def load_scorer(path: Path = SCORER_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cases_table_sha256() -> str:
    return sha256_file(CASES_FILE)


def case_by_id(case_id: str, table: dict | None = None) -> dict:
    table = table or load_cases()
    for case in all_cases(table):
        if case["id"] == case_id:
            return case
    raise BenchError(f"no case {case_id!r} in {CASES_FILE.name}; `woof hex hillclimb bench cases` lists them")


def all_cases(table: dict | None = None) -> list[dict]:
    table = table or load_cases()
    out = list(table["cases"])
    for block in table.get("blocks", []) or []:
        out.extend(block.get("cases", []))
    return out


def select_cases(spec: str, table: dict | None = None, *, allow_test: bool = False) -> list[dict]:
    """``dev``, ``test``, ``all`` or comma-separated case ids; test cases only when ``allow_test``."""

    table = table or load_cases()
    cases = all_cases(table)
    if spec in ("dev", "test", "all") or spec.startswith("split:"):
        split = spec.split(":", 1)[-1]
        chosen = [c for c in cases if split == "all" or c["split"] == split]
    else:
        ids = [s.strip() for s in spec.split(",") if s.strip()]
        chosen = [case_by_id(i, table) for i in ids]
    if not chosen:
        raise BenchError(f"case selection {spec!r} names no case")
    if not allow_test:
        locked = [c["id"] for c in chosen if c["split"] != "dev"]
        if locked:
            # THE BREAKAGE THIS PREVENTS: a locked test case scored during a climb leaks the test set into the
            # recipe search; its scores come only from `hillclimb bench submit` (one final submission a recipe).
            raise BenchError(f"{', '.join(locked)} {'is' if len(locked) == 1 else 'are'} in the locked test set; "
                             "test scores come only from `woof hex hillclimb bench submit RECIPE`")
    return chosen


def cycle_datetime(case: dict) -> _dt.datetime:
    return _dt.datetime.strptime(case["cycle"], "%Y-%m-%dT%H").replace(tzinfo=_dt.timezone.utc)


def valid_time(case: dict, lead_h: float) -> _dt.datetime:
    return cycle_datetime(case) + _dt.timedelta(hours=float(lead_h))


# ----------------------------------------------------------------------------------------------------------------- lock

class dir_lock:
    """An exclusive lock on ``<dir>/.lock`` across processes (fcntl). THE BREAKAGE THIS PREVENTS: two processes
    preparing the same frozen case (a bench fetch and a start-mode build, 18 Dec 2026) each removed the other's
    half-built work folder."""

    def __init__(self, directory: Path):
        self.path = Path(directory) / ".lock"

    def __enter__(self):
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a+")
        fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
        self.f.close()
        return False


# ----------------------------------------------------------------------------------------------------------------- root

def bench_root(root: str | Path | None = None) -> Path:
    if root:
        return Path(root).expanduser().resolve()
    env = os.environ.get("WOOF_HEX_HILLCLIMB_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "woof hex" / "hillclimb"


# ---------------------------------------------------------------------------------------------------------------- fetch

def http_get(url: str, out: Path, *, byte_range: tuple[int, int] | None = None, retries: int = 8,
             timeout: float = 120.0) -> Path:
    """Fetch a URL (or an inclusive byte range of it) to ``out`` atomically."""

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            if byte_range is not None:
                req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            if byte_range is not None:
                want = byte_range[1] - byte_range[0] + 1
                got = tmp.stat().st_size
                if got != want:
                    raise BenchError(f"{url} range {byte_range}: {got} bytes, expected {want}")
            os.replace(tmp, out)
            return out
        except Exception as error:  # noqa: BLE001 - every transport error is retried, then named
            last = error
            # backing off up to a minute: NCAR GDEX resets long archive downloads under load (18 Dec 2026: two
            # truth packs failed after four quick tries)
            time.sleep(min(60.0, 3.0 * 2 ** attempt))
    raise BenchError(f"fetch failed after {retries} tries: {url}: {last}")


def http_text(url: str, timeout: float = 60.0, retries: int = 4) -> str:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as error:  # noqa: BLE001
            last = error
            time.sleep(2.0 * (attempt + 1))
    raise BenchError(f"fetch failed after {retries} tries: {url}: {last}")


class Ledger:
    """The input manifest being built or checked: one row per fetched input (URL, byte range, bytes, sha256)."""

    def __init__(self, pinned: dict | None = None):
        self.rows: dict[str, dict] = {}
        self.pinned = pinned or {}

    def record(self, key: str, url: str, path: Path, byte_range: Iterable[int] | None = None,
               derived: bool = False) -> dict:
        row = {"url": url, "bytes": Path(path).stat().st_size, "sha256": sha256_file(Path(path))}
        if byte_range is not None:
            row["range"] = list(byte_range)
        if derived:
            row["derived"] = True
        pin = self.pinned.get(key)
        if pin is not None and pin.get("sha256") != row["sha256"]:
            raise BenchError(f"input {key} ({url}) has sha256 {row['sha256']}, the frozen manifest pins "
                             f"{pin.get('sha256')}: the source changed under the benchmark")
        self.rows[key] = row
        return row
