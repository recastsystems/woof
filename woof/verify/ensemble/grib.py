"""GRIB2 by .idx byte ranges, decoded by the engine's own Rust grib2_dump bridge (no Python GRIB decoder)."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

UA = {"User-Agent": "gpuwm-verify-ensemble/1"}


#: Tries of one request, and the wait before each new try (seconds, doubling): about two minutes in all.
#: THE BREAKAGE THIS PREVENTS (Cape roster case 1 at its real size, 18 Dec 2026): on a loaded line S3 and IEM reset
#: connections several times in a row; four tries 2, 4 and 6 s apart (12 s in all) gave up, and one byte range of one
#: RRFS member ended a 65-minute scoring run (another run ended at IEM's station list after 77 s).
TRIES = 7
FIRST_WAIT_S = 2.0


def get(url, headers=None, tries=TRIES, timeout=120):
    """The body of ``url`` (None for HTTP 404). Any other failure (HTTP 429 or 5xx, a reset or dropped connection, a
    timeout) is tried again on a new connection, 2, 4, 8, 16, 32 and 64 s apart, and raised after the last try."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == tries - 1:
                raise
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
        time.sleep(FIRST_WAIT_S * 2 ** k)
    return None


def dump_binary() -> str:
    # The wheel's own bridge first: it is built with the PNG codec MRMS needs. A staged ~/.woof/bridges copy can be
    # an older build without it (it answers "PNG decoding not available"), so it comes after.
    given = os.environ.get("WOOF_GRIB2_DUMP")
    if given:
        return given
    import importlib.metadata
    import woof
    roots = [Path(woof.__file__).parent]
    try:
        roots.append(Path(importlib.metadata.distribution("recast-woof").locate_file("woof")))
    except importlib.metadata.PackageNotFoundError:
        pass
    for root in roots:
        path = root / "libexec" / "bridges" / "grib2_dump"
        if path.exists():
            return str(path)
    try:
        from woof import bridges
        found = bridges.find_bridge("grib2_dump")
        if found:
            return str(found)
    except Exception:  # noqa: BLE001 - then PATH
        pass
    found = shutil.which("grib2_dump")
    if found:
        return found
    raise RuntimeError("grib2_dump (woof's Rust GRIB2 bridge) not found; set WOOF_GRIB2_DUMP")


def decode(message: bytes) -> tuple[np.ndarray, dict]:
    """One GRIB2 message -> float64 values in file order, and its metadata row."""
    return decode_many([message])[0]


def decode_many(messages: list) -> list:
    """Several GRIB2 messages in one grib2_dump call (it decodes on all cores): [(values, metadata row)]."""
    with tempfile.TemporaryDirectory(prefix="vens-grib-") as tmp:
        src = Path(tmp) / "m.grib2"
        src.write_bytes(b"".join(messages))
        out = Path(tmp) / "out"
        proc = subprocess.run([dump_binary(), str(src), str(out), *map(str, range(len(messages)))],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"grib2_dump: {proc.stderr.strip()[:300]}")
        lines = (out / "metadata.tsv").read_text().splitlines()
        head = lines[0].split("\t")
        result = []
        for line in lines[1:]:
            meta = dict(zip(head, line.split("\t")))
            result.append((np.fromfile(out / meta["filename"], "<f8"), meta))
        return result


def idx_lines(url: str):
    text = get(url + ".idx")
    if text is None:
        return None
    rows = []
    for line in text.decode().splitlines():
        parts = line.split(":")
        if len(parts) > 2:
            rows.append((int(parts[1]), line))
    return rows


def fetch(url: str, patterns: dict) -> dict:
    """{name: message bytes} for the first .idx line containing each pattern (a str or a list of str, all must match)."""
    rows = idx_lines(url)
    if rows is None:
        return {}
    want = []
    for name, pat in patterns.items():
        pats = [pat] if isinstance(pat, str) else list(pat)
        for n, (offset, line) in enumerate(rows):
            if all(p in line for p in pats):
                end = rows[n + 1][0] - 1 if n + 1 < len(rows) else None
                want.append((offset, end, name))
                break
    # Neighbouring messages come in one request (gaps under 256 KB are read through).
    want.sort()
    out = {}
    k = 0
    while k < len(want):
        first, end, _ = want[k]
        group = [want[k]]
        while k + 1 < len(want) and end is not None and want[k + 1][0] - end < 262_144:
            k += 1
            group.append(want[k])
            end = want[k][1]
        data = get(url, headers={"Range": f"bytes={first}-{'' if end is None else end}"})
        if data:
            for offset, stop, name in group:
                out[name] = data[offset - first:(None if stop is None else stop - first + 1)]
        k += 1
    return out
