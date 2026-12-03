"""The gfs_v17 suite's code, data, tests and tools in this distribution name no machine's folders.

THE BREAKAGE THIS PREVENTS: the GFS v17 port was written on a few lab
machines, and the engine's first integration tip carried 20 such lines in 14
files.  Here, the KIM drag statistics read a second copy from the home cache
behind a set WOOF_HEX_CACHE_ROOT, and a GFS forecast tool defaulted its
engine checkout to a folder in the user's home.  On any other machine those
defaults point nowhere, and in a public tree they name private folders.
Every location comes from the package's own mechanisms: a named environment
variable or flag, a path relative to the tree, or the cache folder
(``WOOF_HEX_CACHE_ROOT``, else ``~/.cache/gpuwm-hex``).  This test reads
every tracked text file of the suite here and fails on the line that brings
one back.  The engine carries the same scan over its own gfs_v17 files.

It catches per-user homes, Windows and WSL profiles, shared machine roots
(a work or scratch folder at the file system root), a host named by its number
or a private network address, and home-relative folders other than a
dot-folder cache.

The lab's own host and folder names are not spelled in this file, whole or
in pieces: a shipped test that carries them publishes them.  They live in the
project's private pattern file, and the release scans read every file of the
tree with it.

Offending strings in this file are assembled from fragments, so the scan
can read this file too.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

#: The gfs_v17 suite's files in this distribution: its start door, the KIM drag statistics, the suite and
#: history tables, their docs and tests, and the GFS tools.
_SCOPE = re.compile(r"(gfs|kim|physics-suites|physics_suites|livetape)", re.IGNORECASE)

#: Recorded evidence and verification records are history, not code or defaults.
_OUT_OF_SCOPE = re.compile(r"^(evidence|verification|demos)/")

_S = "/"
_BS = chr(92)
_MARKERS = (
    (re.compile(r"(?<![\w.$}])" + _S + r"(home|Users|root)" + _S + r"[A-Za-z_][\w.-]*"), "home directory"),
    (re.compile(r"(?i)\b[a-z]:(?:" + re.escape(_BS) + r"+|/)Users(?:" + re.escape(_BS) + r"+|/)"),
     "Windows user profile"),
    (re.compile(r"(?<![\w.$}])" + _S + "mnt" + _S + r"[a-z]" + _S), "WSL-mounted drive"),
    (re.compile(r"(?<![\w.$}~-])" + _S + r"(work|workspace|scratch|nvme\w*|srv|data\d*)" + _S + r"[A-Za-z]"),
     "machine scratch root"),
    (re.compile(r"\bnode-[0-9]\b"), "numbered host or private address"),
    (re.compile(r"\b192\.168\.\d"), "numbered host or private address"),
    (re.compile("Down" + "loads" + _S), "delivery folder"),
    (re.compile(r"(?<![\w])~" + _S + r"(?!\.)[A-Za-z]"), "home-relative folder"),
    (re.compile(r"\$\{?HOME\}?" + _S + r"(?!\.)[A-Za-z]"), "home-relative folder"),
    (re.compile(r"Path\.home\(\)(?![^\n]*\.(cache|woof))"), "home folder that is not a cache"),
)


def violations(text: str) -> list[tuple[int, str, str]]:
    """``[(line number, kind, line)]`` for one file's text."""

    found = []
    for number, line in enumerate(text.splitlines(), 1):
        for pattern, kind in _MARKERS:
            if pattern.search(line):
                found.append((number, kind, line.strip()[:160]))
                break
    return found


def in_scope(rel: str) -> bool:
    return bool(_SCOPE.search(rel)) and not _OUT_OF_SCOPE.match(rel)


def _tracked_files() -> list[str]:
    if (REPO / ".git").exists():
        try:
            listed = subprocess.run(["git", "-C", str(REPO), "ls-files"], check=True,
                                    capture_output=True, text=True).stdout.splitlines()
            return [rel for rel in listed if rel]
        except (OSError, subprocess.CalledProcessError):
            pass
    return [p.relative_to(REPO).as_posix() for p in REPO.rglob("*") if p.is_file()]


def _suite_files() -> list[str]:
    return sorted(rel for rel in _tracked_files() if in_scope(rel) and (REPO / rel).is_file())


@pytest.mark.parametrize(
    ("line", "kind"),
    (
        ("B=" + _S + "work" + _S + "sea-ice-and-ocean-flux", "machine scratch root"),
        ("REF = '" + _S + "home" + _S + "somebody" + _S + "ref.bin'", "home directory"),
        ("p = 'C:" + _BS * 2 + "Users" + _BS * 2 + "somebody'", "Windows user profile"),
        ("cd " + _S + "mnt" + _S + "c" + _S + "x", "WSL-mounted drive"),
        ("# run on 192." + "168.0.7", "numbered host or private address"),
        ("OUT=$S/Down" + "loads" + _S + "x", "delivery folder"),
        ("CASE=~" + _S + "cases/c55", "home-relative folder"),
        ("CASE=$HOME" + _S + "cases/c55", "home-relative folder"),
        ("root = Path.home() / 'cases'", "home folder that is not a cache"),
    ),
)
def test_every_machine_path_shape_is_caught(line, kind):
    assert [(n, k) for n, k, _ in violations("ok\n" + line + "\n")] == [(2, kind)]


def test_the_package_mechanisms_are_not_flagged():
    benign = "\n".join([
        "base = Path(root).expanduser() if root else Path.home() / '.cache' / 'woof hex'",
        "staged into ~/.cache/woof/gfs_v17/ (override with WOOF_CACHE_DIR)",
        "B=${GFSV17_WORK:?set GFSV17_WORK to a scratch folder}",
        "ENG=$(cd \"$(dirname \"$0\")/../..\" && pwd)",
        "OUT=/tmp/gfs-ref",
        "prefix = /usr/local/lib",
        "data = REPO / 'woof' / 'data' / 'gfs_v17'",
        "cache = $HOME/.cache/gpuwm",
    ])
    assert violations(benign) == []


def test_the_scope_reads_the_suite_and_not_unrelated_files():
    assert in_scope("src/hexcore/gfs_v17_start.py")
    assert in_scope("src/hexcore/kim_gwd_static.py")
    assert in_scope("src/hexcore/data/profiles/mpas-physics-suites.v1.json")
    assert in_scope("tests/test_kim_gwd_release_kit.py")
    assert in_scope("tools/run_real_gfs_cuda_forecast.py")
    assert not in_scope("evidence/gfs-run/receipt.json")
    assert not in_scope("src/hexcore/engines.py")


def test_the_suite_files_name_no_machine_folder():
    files = _suite_files()
    # The suite is over fifty files here; a scope that matches nothing would pass vacuously.
    assert len(files) > 50, f"scope matched only {len(files)} files: {files[:10]}"
    found = []
    for rel in files:
        raw = (REPO / rel).read_bytes()
        if b"\0" in raw[:8192]:
            continue
        for number, kind, line in violations(raw.decode("utf-8", "replace")):
            if Path(__file__).resolve() == (REPO / rel).resolve():
                continue
            found.append(f"{rel}:{number}: {kind}: {line}")
    assert not found, (
        "gfs_v17 files name a machine's folder; use a named environment variable, a path relative to the tree, "
        "or the cache folder instead:\n" + "\n".join(found))
