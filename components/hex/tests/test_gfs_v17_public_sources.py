"""gfs_v17's settings come from public NOAA configuration, and nothing in the tree cites a source we may not use.

THE BREAKAGE THIS FILE PREVENTS: a gfs_v17 namelist value marked "set for this suite" with no public file behind it
(13 were, until 1 Dec 2026) cannot be checked by an agency that runs the suite, and a value traced to a source whose
licence does not allow commercial use cannot ship.  These tests hold three things:

1. every gfs_v17 namelist value names a public file of GFS v17's configuration (NOAA-EMC/global-workflow, the
   ufs-weather-model regression tests, ufsatm's GFS_typedefs defaults and suite files, ccpp-physics, or the CCPP SCM
   namelist), or says it is our setting;
2. the values re-derived from those files on 1 Dec 2026 stay as derived (two changed: cdmbgwd, which GFS v17's drag
   never reads, and the sfclay_compute pair, which no scheme of the suite reads);
3. no text file of the tree names the restricted repository or the folders it was studied in (matched by the
   sha256 of each word, so this file does not spell them), or attributes a setting to that model's configuration.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from woof.hex import physics_suites

TREE = Path(__file__).resolve().parents[1]

PUBLIC_SOURCES = ("NCAR/ccpp-scm 23afadd400e5", "ufsatm 88bf5f91", "global-workflow be3c205",
                  "ufs-weather-model f268a330", "ccpp-physics 8b1a0085")

#: Re-derived on 1 Dec 2026 from global-workflow be3c205 and ufs-weather-model f268a330 (the row names file and line).
REDERIVED = {
    "dt_inner": 300.0,
    "lthailaware": False,
    "lradar": False,
    "progsigma": False,
    "iopt_diag": 2,
    "sfclay_compute_flux": False,
    "sfclay_compute_diag": False,
    "min_seaice": 0.15,
    "cdmbgwd": [10.0, 3.5, 1.0, 1.0],
    "do_rrtmgp": True,
    "tracers": ["qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr"],
    "fhzero": 1.0,
    "ldiag3d": False,
    "levels_operations": 127,
    "levels_default_60km": 55,
}
OUR_SETTINGS = {"fhzero", "levels_default_60km"}

#: sha256 of the lower-cased words that name the restricted repository, its case and the folders it was studied in.
RESTRICTED_WORDS = frozenset({
    "4c407e83541d0f90800b8fc715c31dd0160de0cfc5df7ec786d926c9b0132cba",
    "c3d868b4b378b7b2a0dac1d3f20e89adb4a79a140d25d3e6f96d5d41d25f3d03",
    "2b9168427e852f85417ad280eaf780e830796b33364e2a114c8a67f05e3971d9",
    "cd87c9e63e05d983612a86a3179741cacb34027cb621b735f9bd010c07d1a452",
    "3a92817b6fd149241adc71397defb1d3bb22375b2b916a2fa7abb8552ff08229",
})
WORD = re.compile(rb"[a-z0-9][a-z0-9_.-]*[a-z0-9]")
#: A setting attributed to that model's configuration rather than to a public file.
ATTRIBUTION = (
    re.compile(rb"NOAA(?:'s)? MPAS (?:GFS v17 )?target"),
    re.compile(rb"\bGFS v17 case\b"),
    re.compile(rb"\bcase'?s? (?:input\.nml|namelist|fhzero)\b"),
)
SCANNED_DIRS = ("src", "docs", "tests", "tools")
SCANNED_FILES = ("CHANGELOG.md", "README.md", "NOTICE", "pyproject.toml", "setup.py")
TEXT_SUFFIXES = frozenset({".py", ".md", ".json", ".txt", ".cu", ".cuh", ".c", ".h", ".cpp", ".rs", ".toml", ".cfg",
                           ".ini", ".sh", ".f90", ".f", ".yaml", ".yml", ".nml", ".csv", ".rst", ".in", ".xml"})


def _row():
    return next(row for row in physics_suites.load_table()["suites"] if row["name"] == "gfs_v17")


def test_every_gfs_v17_value_names_a_public_file_or_says_it_is_ours():
    table = _row()["gfs_v17_namelist"]
    unsourced = []
    for word, entry in table.items():
        source = str(entry["source"])
        if source.startswith("our setting"):
            continue
        if "set for this suite" in source or not any(name in source for name in PUBLIC_SOURCES):
            unsourced.append(f"{word}: {source[:100]}")
    assert unsourced == []


def test_the_rederived_values_stay_as_derived():
    table = _row()["gfs_v17_namelist"]
    def plain(value):
        return list(value) if isinstance(value, (list, tuple)) else value
    assert {word: plain(table[word]["value"]) for word in REDERIVED} == REDERIVED
    for word in OUR_SETTINGS:
        assert table[word]["source"].startswith("our setting"), word
    for word in set(REDERIVED) - OUR_SETTINGS:
        assert not table[word]["source"].startswith("our setting"), word


def test_cdmbgwd_is_global_workflows_value_for_the_60_km_mesh():
    drag = pytest.importorskip("woof.core.ugwpv1_gsldrag")
    mean_dx = math.sqrt(4.0 * math.pi * drag.GFS_PHYSCONS["rerth"] ** 2 / 163842)   # x1.163842
    cres, _tauamp, _factor, cdmbgwd_gsl = drag.gfs_resolution_row(mean_dx)
    assert cres == "C192"
    assert list(cdmbgwd_gsl) == REDERIVED["cdmbgwd"]


def _text_files():
    me = Path(__file__).resolve()
    for name in SCANNED_FILES:
        path = TREE / name
        if path.is_file():
            yield path
    for top in SCANNED_DIRS:
        for path in sorted((TREE / top).rglob("*")):
            if (path.is_file() and path.suffix.lower() in TEXT_SUFFIXES and "__pycache__" not in path.parts
                    and path.resolve() != me and path.stat().st_size < 16 * 1024 * 1024):
                yield path


def test_no_file_names_the_restricted_source_or_attributes_a_setting_to_it():
    hits = []
    for path in _text_files():
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        rel = path.relative_to(TREE).as_posix()
        for word in set(WORD.findall(data.lower())):
            if hashlib.sha256(word).hexdigest() in RESTRICTED_WORDS:
                hits.append(f"{rel}: restricted name")
        for pattern in ATTRIBUTION:
            for match in pattern.finditer(data):
                hits.append(f"{rel}: {match.group().decode()}")
    assert hits == []
