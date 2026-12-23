"""Observation files that were written to their end."""
from __future__ import annotations

import sys
import zipfile
import zlib
from pathlib import Path
from typing import Iterable, List, Set, Tuple

_NAMED: Set[Tuple[str, int]] = set()        # files already named in this process, with their size


def why_not_whole(path: Path) -> str:
    """Why an .npz cannot be read to its end, or "" when it can (every part is read against its own check sum)."""
    try:
        if path.stat().st_size == 0:
            return "it is empty"
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
        return f"{bad} in it is damaged" if bad else ""
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError, NotImplementedError) as exc:
        return f"{type(exc).__name__}: {exc}"


def whole(paths: Iterable[Path]) -> List[Path]:
    """The given files without the .npz that cannot be read; each of those is named once in the run's output.

    THE BREAKAGE THIS PREVENTS: one empty or cut-short observation file (a download that broke off) ended the whole
    analysis with BadZipFile or EOFError, although every other observation was there."""
    out: List[Path] = []
    for p in map(Path, paths):
        why = why_not_whole(p) if p.suffix == ".npz" and p.is_file() else ""
        if not why:
            out.append(p)
            continue
        key = (str(p), p.stat().st_size)
        if key not in _NAMED:
            _NAMED.add(key)
            print(f"woof rda: {p} cannot be read ({why}); the analysis goes on without it", file=sys.stderr, flush=True)
    return out
