# SPDX-License-Identifier: Apache-2.0
"""The woof versions this release supports are one file, and the code and the pages say the same thing.

THE BREAKAGE THIS PREVENTS: 0.7.7 stated its engine in five places that had drifted apart. The manual said it described
"gpuwm 3.0.14" while 3.0.15 was published, the reference chapter said an engine not yet measured "is never resolved
onto" while the range took any 3.x, and the two features that need a newer woof than the minimum were named in none.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from woof.hex import doctor, engine_pin, init_sources

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REFERENCE = ROOT / "docs" / "manual" / "09-reference.md"


def _page(path: Path) -> str:
    if not path.is_file():
        pytest.skip(f"{path.name} is not in this tree")
    return path.read_text(encoding="utf-8")


def test_the_minimum_the_range_and_the_list_agree():
    tested = engine_pin.supported_versions()
    assert engine_pin.GPUWM_INSTALL_MINIMUM == engine_pin.ENGINE_SUPPORT["install_minimum"] == tested[0]
    assert list(tested) == sorted(tested, key=engine_pin._key)
    assert engine_pin.gpuwm_requirement().startswith(f"woof>={tested[0]},<")
    ceiling = engine_pin._key(engine_pin.gpuwm_ceiling())
    for version in (*tested, "3.1.99", "3.2.0"):   # no 3.x is shut out
        assert engine_pin._key(version) < ceiling
    for row in engine_pin.ENGINE_SUPPORT["features"]:
        assert engine_pin._key(row["needs"]) <= engine_pin._key(tested[-1]), row["id"]


@pytest.mark.parametrize("path", [README, REFERENCE], ids=["README", "manual 9.6"])
def test_the_pages_quote_the_sentence(path):
    assert engine_pin.support_sentence() in re.sub(r"\s+", " ", _page(path))


def test_the_manual_quotes_the_feature_table():
    assert engine_pin.support_table() in _page(REFERENCE)


def test_every_check_that_names_a_version_takes_it_from_the_file(monkeypatch):
    needs = engine_pin.feature_needs
    rows = [row for row in init_sources.load_table()["sources"] if row.get("ruc_soil_needs_gpuwm")]
    assert rows and {row["ruc_soil_needs_gpuwm"] for row in rows} == {needs("icon-ruc-soil")}
    least = {row["id"]: row["generation"]["engine_minimum"] for row in init_sources.load_table()["sources"]
             if row.get("generation", {}).get("engine_minimum")}
    assert {"earth2-weathernext2", "earth2-weathernext-cyclones"} <= set(least)
    assert set(least.values()) == {needs("weathernext2-start")}, least

    import importlib.util

    from woof.hex.cuda_suite_physics_v841 import unnumbered_convective_ice
    from woof.hex.ensemble_products import _percentiles_absent

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "woof.core.fed_numbers" else real(name, *a))
    monkeypatch.setattr(engine_pin, "installed_version", lambda: "3.0.15")
    for text, feature in ((unnumbered_convective_ice({"mp_physics": 50, "cu_physics": 3}), "p3-convective-number"),
                          (_percentiles_absent(), "ensemble-percentiles")):
        assert f"woof {needs(feature)} or later" in text and "this install has woof 3.0.15" in text
    with pytest.raises(KeyError):
        needs("no-such-feature")


def test_the_file_is_true_of_the_installed_engine():
    """On each engine the suite runs on: what the file calls missing is missing, and what it calls present is there."""
    from importlib import import_module
    from importlib.util import find_spec

    installed = engine_pin.installed_version()
    if installed is None:
        pytest.skip("no woof distribution is installed")
    from woof.ensemble import batch_products

    land = find_spec("woof.core.noahmp_gfs")
    present = {"p3-convective-number": find_spec("woof.core.fed_numbers") is not None,
               "gfs-v17-land-heat": land is not None and "def land_heat(" in Path(land.origin).read_text(encoding="utf-8"),
               "ensemble-percentiles": hasattr(batch_products, "PERCENTILE_LEVELS"),
               "roster-patterns": find_spec("woof.ensemble.roster") is not None}
    start = init_sources.resolve_source(init_sources.load_table(), "earth2-weathernext2")
    present["ad-preset-6h"] = "6h" in getattr(import_module("woof.ad.gfs_v17.stabilize"), "STAB_PRESETS", {})
    present["weathernext2-start"] = init_sources.generated_engine_refusal(start) is None
    missing = {row["id"] for row in engine_pin.features_missing_on(installed)}
    assert {name for name, there in present.items() if not there} == missing & set(present), installed


@pytest.mark.parametrize("version, words", [
    ("3.1.0", ("tested with this release, which ran its tests and a forecast on woof 3.1.0",
                "10 differ from the bytes of woof 3.0.14 that the seam manifest holds.")),
    ("3.1.0+local.1", ("woof 3.1.0+local.1: tested with this release, which ran its tests and a forecast on woof 3.1.0",)),
    ("3.2.0", ("nothing is refused for that",)),
])
def test_doctor_names_the_installed_engine(version, words):
    finding = doctor._check_engine_support(version)
    assert finding.status == doctor.INFO and not finding.required and not finding.remedy
    for fragment in words:
        assert fragment in finding.detail, finding.detail


@pytest.mark.parametrize("version", ["3.0.14", "3.0.19", "3.0.20"])
def test_an_older_engine_is_a_gap_and_no_forecast_starts_beside_it(monkeypatch, capsys, version):
    """THE BREAKAGE THIS PREVENTS (0.7.15): `pip install recast-woof==3.0.19` after woof hex puts an older engine back with a
    warning, and the default globe ran partly in binary64 without a word."""
    from woof.hex import cli

    finding = doctor._check_engine_support(version)
    assert finding.status == doctor.MISSING and finding.required
    assert finding.remedy == "pip install -U 'recast-woof>=3.1.0,<4'"
    monkeypatch.setattr(engine_pin, "older_than_minimum", lambda: version)
    for command in ("global", "regional", "forecast", "mesh-plan"):
        assert cli.main([command]) == 2
        said = capsys.readouterr().err
        assert f"needs woof 3.1.0 or later, and woof {version} is installed" in said and f"{command} was not started" in said
        assert "pip install -U 'recast-woof>=3.1.0,<4'" in said and len(said.strip().splitlines()) == 1
    for quiet in (["doctor"], ["global", "--help"], [], ["--version"]):
        assert cli._engine_too_old(quiet) is None


def test_only_an_installed_older_gpuwm_counts(tmp_path, monkeypatch):
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        here = Path(str(distribution("woof").locate_file("")))
    except PackageNotFoundError:
        pytest.skip("no woof distribution is installed")
    monkeypatch.setattr(engine_pin, "installed_root", lambda: here)
    monkeypatch.setattr(engine_pin, "installed_version", lambda: "3.0.19")
    assert engine_pin.older_than_minimum() == "3.0.19"
    monkeypatch.setattr(engine_pin, "installed_root", lambda: tmp_path)      # a source tree in front of it
    assert engine_pin.older_than_minimum() is None
    monkeypatch.setattr(engine_pin, "installed_root", lambda: here)
    for version in (None, "3.1.0", "3.1.0+x.1", "3.2.0"):
        monkeypatch.setattr(engine_pin, "installed_version", lambda version=version: version)
        assert engine_pin.older_than_minimum() is None


def test_this_woof_is_read_as_the_engine_it_carries(monkeypatch):
    """(WOOF) 1.2.10 is not a gpuwm version: read as one, doctor named five features as missing."""
    monkeypatch.setattr(engine_pin, "installed_version", lambda: "1.2.10")
    finding = doctor._check_engine_support("1.2.10")
    assert finding.evidence["too_old_for"] == [] and not finding.remedy
    assert f"gpuwm {engine_pin.CARRIED_GPUWM}" in finding.detail


def _engine_tree(tmp_path: Path, moved: tuple[str, ...], kept: tuple[str, ...]) -> tuple[Path, dict[str, str]]:
    """A fake installed woof whose ``moved`` files differ from the manifest and whose ``kept`` files match it."""
    from hashlib import sha256

    root = tmp_path / "site-packages"
    manifest = {}
    for relative in (*moved, *kept):
        pinned = f"pinned {relative}\n".encode()
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"moved " + pinned if relative in moved else pinned)
        manifest[relative] = sha256(pinned).hexdigest()
    return root, manifest


def _both_lines(monkeypatch, root, manifest, version):
    monkeypatch.setattr(engine_pin, "seam_manifest", lambda: manifest)
    monkeypatch.setattr(engine_pin, "installed_root", lambda: root)
    monkeypatch.setattr(doctor, "_distribution_version", lambda name: version)
    monkeypatch.setattr(doctor, "_engine_folded_into", lambda: None)
    findings = doctor.check_physics_seam()
    seam = next(f for f in findings if f.subject.startswith("woof seam bytes"))
    support = next(f for f in findings if f.subject == "woof versions this release supports")
    return seam, support


@pytest.mark.parametrize("version", ["3.1.0"])
def test_the_seam_line_and_the_versions_line_read_together(tmp_path, monkeypatch, version):
    """THE BREAKAGE THIS PREVENTS (0.7.8 final pass, 16 Dec 2026): doctor on gpuwm 3.0.16 printed "The seam manifest
    was last measured on gpuwm 3.0.14" beside "gpuwm 3.0.16: tested with this release", and a reader took the first
    for 3.0.16 being untested.  Read together, the two lines now say the manifest holds 3.0.14's bytes, that this
    release ran on the installed engine, and that it measured that engine's seam files one by one."""
    row = engine_pin.engine(version)
    assert row is not None and row.moved
    root, manifest = _engine_tree(tmp_path, row.moved, ("docs/mpas-seam.md", "woof/core/kernels/noahmp_glacier.cu"))
    seam, support = _both_lines(monkeypatch, root, manifest, version)
    wanted = engine_pin.wanted_version()
    count = len(row.moved)
    assert seam.status == doctor.INFO and not seam.required
    assert "last measured" not in seam.detail, seam.detail
    assert f"The seam manifest holds the bytes of woof {wanted}" in seam.detail, seam.detail
    assert (f"{count} of {count + 2} of its checkable files differ on this engine, the same {count} this release "
            f"measured file by file on the published woof {version}") in seam.detail, seam.detail
    assert f"woof {version} is one of the engines this release's tests and a forecast ran on" in seam.detail
    assert f"woof {version}: tested with this release, which ran its tests and a forecast on woof {version}" \
        in support.detail, support.detail
    assert f"{count} differ from the bytes of woof {wanted} that the seam manifest holds" in support.detail
    assert seam.evidence["ran_on"] is True and seam.evidence["measured_row"] == list(row.moved)


def test_an_engine_this_release_never_ran_on_is_named_so_on_both_lines(tmp_path, monkeypatch):
    moved = ("woof/config.py", "woof/core/physics.py")
    root, manifest = _engine_tree(tmp_path, moved, ("docs/mpas-seam.md",))
    seam, support = _both_lines(monkeypatch, root, manifest, "3.1.99")
    assert "this release has no file-by-file measurement of woof 3.1.99" in seam.detail, seam.detail
    assert "tests and a forecast ran on" not in seam.detail
    assert "woof 3.1.99: not one this release was tested with" in support.detail, support.detail


def test_bytes_other_than_the_measured_row_are_not_called_that_row(tmp_path, monkeypatch):
    moved = ("woof/config.py",)
    root, manifest = _engine_tree(tmp_path, moved, ("docs/mpas-seam.md", "woof/core/physics.py"))
    seam, _ = _both_lines(monkeypatch, root, manifest, "3.0.17")
    assert "which is not the set of 8 this release measured file by file on the published woof 3.0.17" \
        in seam.detail, seam.detail
    assert "the same" not in seam.detail


def test_doctor_names_an_engine_under_the_minimum():
    assert f"older than this release's minimum, {engine_pin.gpuwm_floor()}" in doctor._check_engine_support("3.0.13").detail


def test_the_file_is_the_schema_the_reader_expects():
    document = json.loads(engine_pin.SUPPORT_FILE.read_text(encoding="utf-8"))
    assert document["schema"] == "gpuwm-hex.engine-support/v1"
    assert all(set(row) == {"version", "published"} for row in document["supported"])
    assert all(set(row) == {"id", "feature", "needs", "older"} for row in document["features"])


def test_every_published_engine_it_supports_is_a_measured_row():
    """THE BREAKAGE (0.7.8 final pass, HX3, 15 Dec 2026): the support file named published gpuwm 3.0.15 while the
    measured table stopped at 3.0.14, so the release check found no measurement for the engine pip installs by
    default, and doctor could not name its moved seam files."""
    for row in engine_pin.ENGINE_SUPPORT["supported"]:
        if row["published"]:
            measured = engine_pin.engine(row["version"])
            assert measured is not None and measured.on_pypi, row["version"]


def test_an_installed_published_engine_is_named_by_its_row():
    installed = engine_pin.installed_version()
    published = {row["version"] for row in engine_pin.ENGINE_SUPPORT["supported"] if row["published"]}
    if installed not in published:
        pytest.skip(f"woof {installed} is not a published engine this release lists")
    inspection = engine_pin.inspect_seam(engine_pin.installed_root())
    row = engine_pin.engine(installed)
    assert inspection.absent == () and inspection.moved == row.moved
    assert engine_pin.version_from_moved(inspection.moved) in (installed, None)
    record = engine_pin.measured_row_record(inspection)
    assert record["declared_engine_version"] == installed and record["moved_from_pin"] == list(row.moved)
