"""The GFS v17 code, docs, tests and reference tools cite only public sources and no machine.

THE BREAKAGE THIS FILE PREVENTS: the GFS v17 port's comments attributed its radiation, convection and sea-ice settings
to a configuration whose licence does not allow commercial use (not a public file of GFS v17's configuration), and its
reference-tool scripts carried a home folder.  A shipped attribution to a source we may not ship under cannot be
defended, and a machine path names a person's machine.  This scan reads every text file of the package (gpuwm/), the
GFS v17 docs, tests and reference tools, CHANGELOG.md and NOTICE for:

1. the words that name the restricted source, its case and the folders it was studied in (matched by the sha256 of
   each lower-cased word, so this file does not spell them);
2. a setting attributed to that source's configuration;
3. (GFS v17 files only) a home folder or a capitalised delivery folder followed by a path separator.

The release snapshot reads every public file for the same names (tools/release_exclusions.py
RESTRICTED_SOURCE_MARKERS, from the private markers file).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

RESTRICTED_WORDS = frozenset({
    "4c407e83541d0f90800b8fc715c31dd0160de0cfc5df7ec786d926c9b0132cba",
    "c3d868b4b378b7b2a0dac1d3f20e89adb4a79a140d25d3e6f96d5d41d25f3d03",
    "2b9168427e852f85417ad280eaf780e830796b33364e2a114c8a67f05e3971d9",
    "cd87c9e63e05d983612a86a3179741cacb34027cb621b735f9bd010c07d1a452",
    "3a92817b6fd149241adc71397defb1d3bb22375b2b916a2fa7abb8552ff08229",
})
WORD = re.compile(rb"[a-z0-9][a-z0-9_.-]*[a-z0-9]")
ATTRIBUTION = (
    re.compile(rb"NOAA(?:'s)? MPAS (?:GFS v17 )?target"),
    re.compile(rb"\bGFS v17 case\b"),
    re.compile(rb"\bcase'?s? (?:input\.nml|namelist|fhzero)\b"),
)
MACHINE = (
    re.compile(rb"(?i)\b[a-z]:[\\/]{1,2}users[\\/]{1,2}[a-z0-9._-]+"),
    re.compile(rb"(?<![\w.])/(?:home|Users)/(?!runner\b|user\b|username\b|you\b|me\b)[A-Za-z0-9._-]+/"),
    re.compile(rb"(?<![A-Za-z0-9_])Down" rb"loads(?:/|\\{1,2})"),
)
TEXT_SUFFIXES = frozenset({".py", ".md", ".json", ".txt", ".cu", ".cuh", ".c", ".h", ".cpp", ".rs", ".toml", ".cfg",
                           ".sh", ".f90", ".f", ".yaml", ".yml", ".nml", ".csv", ".in", ".xml", ".rst"})
#: The GFS v17 port's own docs, tests and reference tools (globs under the repository root).
GFS_FILES = (
    "docs/gfs-v17.md", "docs/samf-ccpp.md", "licenses/NOTICE-*",
    "tests/test_gfs*.py", "tests/test_samf*.py", "tests/test_noahmp_gfs*.py", "tests/test_nsst*.py",
    "tests/test_ugwp*.py", "tests/test_tempo_gfs*.py", "tests/check_gfs_v17_start.py", "tests/samf_ccpp_case.py",
    "tools/gfs*/**/*", "tools/gfsv17*/**/*", "tools/samf*/**/*", "tools/samf_shal_reftest.py",
    "tools/noahmp_gfs/**/*", "tools/tempo_ref/gfs/**/*",
)


def _is_text(path: Path) -> bool:
    return (path.is_file() and path.suffix.lower() in TEXT_SUFFIXES and "__pycache__" not in path.parts
            and path.stat().st_size < 16 * 1024 * 1024)


def _gfs_files():
    seen = set()
    for pattern in GFS_FILES:
        for path in sorted(REPO.glob(pattern)):
            if path not in seen and (_is_text(path) or path.suffix == ".sh" or path.name.startswith("NOTICE")):
                if path.is_file():
                    seen.add(path)
                    yield path


def _package_files():
    for name in ("CHANGELOG.md", "NOTICE"):
        if (REPO / name).is_file():
            yield REPO / name
    for path in sorted((REPO / "woof").rglob("*")):
        if _is_text(path):
            yield path


def _hits(paths, rules, words=True):
    me = Path(__file__).resolve()
    found = []
    for path in paths:
        if path.resolve() == me:
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        rel = path.relative_to(REPO).as_posix()
        if words:
            for word in set(WORD.findall(data.lower())):
                if hashlib.sha256(word).hexdigest() in RESTRICTED_WORDS:
                    found.append(f"{rel}: restricted name")
        for pattern in rules:
            for match in pattern.finditer(data):
                found.append(f"{rel}: {match.group().decode('utf-8', 'replace')}")
    return found


def test_the_package_names_no_restricted_source_and_attributes_no_setting_to_it():
    assert _hits(_package_files(), ATTRIBUTION) == []


def test_the_gfs_v17_docs_tests_and_tools_cite_public_sources_and_no_machine():
    files = list(_gfs_files())
    assert len(files) > 40, "the GFS v17 file families moved: update GFS_FILES"
    assert _hits(files, ATTRIBUTION + MACHINE) == []
