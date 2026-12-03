"""The gfs_v17 suite's code, data, tests and reference tools name no machine's folders.

THE BREAKAGE THIS PREVENTS: the GFS v17 port was written on a few lab
machines, and its first integration tip carried 20 such lines in 14 files
(reference-tool build scripts reading a lab scratch folder, a test reading a
fixture from one machine's home, a start-door comment naming a host).  On
any other machine those defaults point nowhere, and in a public tree they
name private folders.  Every location now comes from the package's own
mechanisms: a named environment variable, a path relative to the tree, or
the cache folder (``WOOF_CACHE_DIR``, else ``~/.cache/gpuwm``).  This test
reads every tracked text file of the suite and fails on the line that
brings one back.

The release snapshot's own scan (``test_release_snapshot_machine_paths``)
catches per-user homes in what ships; this one is narrower in files and
wider in shapes: it also catches shared machine roots (``/work/...``,
``/scratch/...``), lab host and folder names, and home-relative folders
other than a dot-folder cache, in reference tools the snapshot excludes.

Offending strings in this file are assembled from fragments, so the scan
can read this file too.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from tools.release_exclusions import private_test_controls

REPO = Path(__file__).resolve().parents[1]

#: The gfs_v17 suite's files: its modules, kernels, data, tests, docs and the
#: reference tools that compare it with NOAA's Fortran.
_SCOPE = re.compile(
    r"(^|/)("
    r"[^/]*gfs[^/]*"                 # gfs_*, *_gfs*, gfsv17*, gfs_v17* files and folders
    r"|samf_ccpp[^/]*|samf_shal[^/]*|samf_regen\.py|samf_translate\.py"
    r"|satmedmf_ccpp_oracle/(gfsv17|build_gfsv17)[^/]*"
    r"|ugwpv1[^/]*|nsst[^/]*"
    r"|tempo_(gfs|profile|substep)[^/]*|test_tempo_(gfs|substep|semi_lagrangian)[^/]*"
    r"|column_scratch[^/]*|test_column_scratch\.py"
    r")(/|$)", re.IGNORECASE)

#: Recorded evidence and receipts are history, not code or defaults.
_OUT_OF_SCOPE = re.compile(r"^(evidence|proof|receipts|handoffs|docs/internal|work)/")

_S = "/"
_BS = chr(92)
_MARKERS = (
    (re.compile(r"(?<![\w.$}])" + _S + r"(home|Users|root)" + _S + r"[A-Za-z_][\w.-]*"), "home directory"),
    (re.compile(r"(?i)\b[a-z]:(?:" + re.escape(_BS) + r"+|/)Users(?:" + re.escape(_BS) + r"+|/)"),
     "Windows user profile"),
    (re.compile(r"(?<![\w.$}])" + _S + "mnt" + _S + r"[a-z]" + _S), "WSL-mounted drive"),
    (re.compile(r"(?<![\w.$}~-])" + _S + r"(work|workspace|scratch|nvme\w*|srv|data\d*)" + _S + r"[A-Za-z]"),
     "machine scratch root"),
    (re.compile(r"\b(weather-" + "node|node-[0-9]\\b|192\\.168\\.\\d)"), "lab host"),
    (re.compile("(agent-" + "scratch|firewx_" + "atlas|gpu-" + "mutex|pool-" + "v3|gfsv17-" + "bulk|gpuwm-" + "work"
                + "|Down" + "loads" + _S + ")"), "lab folder"),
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


#: The scans themselves: each one's self-tests spell every machine-path shape on purpose.  (Recast WOOF) hex's twin of
#: this scan sits in this tree at components/hex/tests/; read by this one, its shape table (``Path.home() / 'cases'``)
#: was reported as a machine folder (1.2.0 trial Stage 1).
_SCAN_FILES = frozenset({Path(__file__).resolve(),
                         (REPO / "components" / "hex" / "tests" / "test_gfs_v17_no_machine_paths.py").resolve()})


def _suite_files() -> list[str]:
    return sorted(rel for rel in _tracked_files() if in_scope(rel) and (REPO / rel).is_file())


@pytest.mark.parametrize(
    ("line", "kind"),
    (
        ("B=" + _S + "work" + _S + "sice-ref", "machine scratch root"),
        ("REF = '" + _S + "home" + _S + "somebody" + _S + "ref.bin'", "home directory"),
        ("p = 'C:" + _BS * 2 + "Users" + _BS * 2 + "somebody'", "Windows user profile"),
        ("cd " + _S + "mnt" + _S + "c" + _S + "x", "WSL-mounted drive"),
        ("# run on 192." + "168.0.7", "lab host"),
        ("OUT=$S/agent-" + "scratch/x", "lab folder"),
        ("CASE=~" + _S + "cases/c55", "home-relative folder"),
        ("CASE=$HOME" + _S + "cases/c55", "home-relative folder"),
        ("root = Path.home() / 'cases'", "home folder that is not a cache"),
    ),
)
def test_every_machine_path_shape_is_caught(line, kind):
    assert [(n, k) for n, k, _ in violations("ok\n" + line + "\n")] == [(2, kind)]


# A lab host's own name comes from the private markers (work/, never shipped): a shipped test that spelled one
# published it (the private-vocabulary gate's tree scan, 1 Dec 2026).  A published snapshot has none and skips.
_SITE_HOST = private_test_controls().get("site_host", "")


@pytest.mark.skipif(not _SITE_HOST, reason="no private markers in this checkout (a published snapshot)")
def test_a_lab_host_by_name_is_caught():
    assert [(n, k) for n, k, _ in violations("ok\n# run on " + _SITE_HOST + "\n")] == [(2, "lab host")]


def test_the_package_mechanisms_are_not_flagged():
    benign = "\n".join([
        "base = Path(root).expanduser() if root else Path.home() / '.cache' / 'woof'",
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
    assert in_scope("woof/gfs_v17_start.py")
    assert in_scope("woof/core/kernels/gfs_rrtmgp.cu")
    assert in_scope("tools/gfsv17_sice_ocean_ref/identity.sh")
    assert in_scope("tools/noahmp_gfs/chain_ref.sh")
    assert in_scope("tools/samf_shal_ref/build.sh")
    assert in_scope("tests/test_gfs_group.py")
    assert not in_scope("evidence/gfs-run/receipt.json")
    assert not in_scope("woof/core/mynn.py")


def test_the_suite_files_name_no_machine_folder():
    files = _suite_files()
    # The suite is over a hundred files; a scope that matches nothing would pass vacuously.
    assert len(files) > 100, f"scope matched only {len(files)} files: {files[:10]}"
    found = []
    for rel in files:
        raw = (REPO / rel).read_bytes()
        if b"\0" in raw[:8192]:
            continue
        for number, kind, line in violations(raw.decode("utf-8", "replace")):
            if (REPO / rel).resolve() in _SCAN_FILES:
                continue
            found.append(f"{rel}:{number}: {kind}: {line}")
    assert not found, (
        "gfs_v17 files name a machine's folder; use a named environment variable, a path relative to the tree, "
        "or the cache folder instead:\n" + "\n".join(found))
