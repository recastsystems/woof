"""No test or tool is keyed to the RRFS fork binary that compiled Noah-MP v5.0.

THE BREAKAGE THIS PREVENTS (hex 0.7.8): the fork reference binary 0b822cc7 (ref/rrfs/native/51879f7a...) compiled
Noah-MP v5.0, which is not read, built or kept (licences.md).  A witness, replay bank, authority record or tool that
accepts only that binary, or reads its folder, can be neither rerun nor trusted once it is gone, and keeps the binary
alive.  Every such record was recaptured on, or re-keyed to, the fork built with the clean-room licence stub
(ee7e3f7a).  This test fails if a full key to the old binary or a path into its folder comes back.  A note that names
the old binary by its short prefix, to say what was retired, is not a key.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RETIRED_BINARY = "0b822cc7e2d76455a056f8914609cdc740b10ec5722fe0b7a22a3955f8087739"
RETIRED_FOLDER = "51879f7aa26b3292f1e8464691e308ca1dfbae36de8c88fdf467b775cdd947d0"
SUFFIXES = {".py", ".json", ".rs", ".sh", ".f90", ".F90", ".F", ".toml", ".txt", ".md", ".yaml", ".yml"}


def test_no_test_or_tool_is_keyed_to_the_noahmp_linked_fork_binary():
    offenders = []
    for top in ("tests", "tools"):
        for path in sorted((ROOT / top).rglob("*")):
            if (not path.is_file() or path.suffix not in SUFFIXES or "__pycache__" in path.parts
                    or "/target/" in path.as_posix() or path.resolve() == Path(__file__).resolve()):
                continue
            text = path.read_text(errors="replace")
            for key in (RETIRED_BINARY, RETIRED_FOLDER):
                if key in text:
                    offenders.append(f"{path.relative_to(ROOT)}: {key[:8]}")
    assert offenders == [], offenders
