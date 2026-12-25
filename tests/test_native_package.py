"""woof reads its native programs from ``recast-woof-rda`` of exactly its own version.

Through 3.0.19 they were inside woof's Linux and Windows wheels.  What has to
hold since: one ``pip install recast-woof`` brings them, an upgrade from 3.0.19 reads
the new ones, and an install where they are missing or of another version says
so and names the pip line, instead of running older programs.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import tomllib

import pytest

from woof import bridge_assets, bridges, data_assets, native_package, rustwx

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = bridges.executable_name("grib2_dump")


def _source_tree() -> None:
    if not (ROOT / "recast-woof-rda" / "setup.py").is_file():
        pytest.skip("needs the source tree")


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A pip install of gpuwm 9.9.9: no sources, nothing staged."""

    if bridge_assets.host_platform() is None:
        pytest.skip("no programs are published for this system")

    root = tmp_path / "site-packages"
    (root / "woof").mkdir(parents=True)
    monkeypatch.setattr(native_package, "_ROOT", root)
    monkeypatch.setattr(bridges, "_package_parent", lambda: root)
    monkeypatch.setattr(bridges, "crate_dir", lambda: root / "tools" / "grib1_bridge")
    # The isobaric and obs-regrid libraries are looked for in the Rust workspace's own target first
    # (woof.rustwx.crate_dir): in a checkout whose natives were built in place, as the public CPU job
    # builds them, those were found and nothing was refused.
    monkeypatch.setattr(rustwx, "crate_dir", lambda: root / "tools" / "rustwx")
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: tmp_path / "home" / "bridges")
    monkeypatch.setattr(bridges, "legacy_bridge_dir", lambda: tmp_path / "home" / "old")
    monkeypatch.setattr(data_assets, "_required_version", lambda name: "9.9.9")
    monkeypatch.setattr(native_package, "_pip_has_programs_for_this_system", lambda: True)
    for variable in (*bridges.BRIDGE_ENV.values(),
                     *(row.env_var for row in bridge_assets.BUNDLED_ARTIFACTS)):
        monkeypatch.delenv(variable, raising=False)
    # Only what this fixture installs is importable under the package's name.
    monkeypatch.delitem(sys.modules, "recast_woof_native", raising=False)
    # An editable recast-woof-rda (the nightly job has one) is found by a hook of
    # its own and not through sys.path.
    monkeypatch.setattr(sys, "path", [str(root)])
    monkeypatch.setattr(sys, "meta_path", [
        finder for finder in sys.meta_path
        if not str(getattr(finder, "__module__", "")).startswith("__editable__")])
    native_package.installed.cache_clear()
    yield root
    native_package.installed.cache_clear()


def _install(site: Path, version: str, *, programs: bool = True) -> Path:
    package = site / "recast_woof_native"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "VERSION").write_text(version + "\n", encoding="utf-8")
    if programs:
        (package / "bridges").mkdir()
        (package / "bridges" / "BUNDLE.json").write_text("{}", encoding="utf-8")
        (package / "bridges" / PROGRAM).write_bytes(b"program of " + version.encode())
    import importlib

    importlib.invalidate_caches()
    return package / "bridges"


def _command(text: str) -> str:
    return next(line.strip() for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#"))


def test_the_installed_package_of_this_version_is_read(site):
    directory = _install(site, "9.9.9")
    assert bridges.packaged_bridge_dir() == directory
    assert native_package.installed().problem is None
    assert native_package.remedy(PROGRAM, "grib2_dump") is None


def test_a_missing_package_is_named_with_the_line_that_brings_it(site):
    assert not bridges.packaged_bridge_dir().exists()
    said = bridges.bridge_remedy("grib2_dump")
    assert "recast-woof-rda is not installed" in said
    assert _command(said) == "pip install recast-woof-rda==9.9.9"


def test_a_package_of_another_version_is_never_read(site):
    """Its programs start and answer, against arguments the Python of this version no longer passes."""

    other = _install(site, "9.9.8")
    packaged = bridges.packaged_bridge_dir()
    assert packaged != other and not packaged.exists()
    assert "9.9.9" in str(packaged), "a list of searched paths says which version was wanted"
    assert all(other not in candidate.parents for candidate in bridges.bridge_candidates("grib2_dump"))
    said = bridges.bridge_remedy("grib2_dump")
    assert "recast-woof-rda 9.9.8 is installed" in said and "9.9.9" in said
    assert _command(said) == "pip install recast-woof-rda==9.9.9"


def test_the_wheel_without_programs_is_named_on_a_system_that_has_them(site):
    _install(site, "9.9.9", programs=False)
    said = bridges.bridge_remedy("grib2_dump")
    assert "systems without prebuilt programs" in said
    assert _command(said) == "pip install --force-reinstall --no-deps recast-woof-rda==9.9.9"


def test_a_program_lost_from_the_package_is_put_back(site):
    (_install(site, "9.9.9") / PROGRAM).unlink()
    said = bridges.bridge_remedy("grib2_dump")
    assert f"{PROGRAM} is missing from it" in said
    assert _command(said) == "pip install --force-reinstall --no-deps recast-woof-rda==9.9.9"


@pytest.mark.parametrize("version", [None, "9.9.8"])
def test_every_refusal_names_the_package_and_its_pip_line(site, version):
    """The render, reader and writer refusals, not only the decoders'."""

    if version is not None:
        _install(site, version)
        native_package.installed.cache_clear()
    from woof import doctor, isobaric_bridge, obs_regrid_bridge, render
    from woof.static import geog_stack

    line = "pip install recast-woof-rda==9.9.9"
    said = [str(render._unresolvable_renderer_refusal("it is not built")),
            render.matplotlib_workaround_notice("matplotlib"),
            geog_stack.geog_unavailable_detail(),
            bridges.install_aware_one_line_hint("cargo", "tools/none", "rw_fetch"),
            bridges.install_aware_build_hint("cargo", "tools/none", "rw_fetch")]
    for resolve in (isobaric_bridge.resolve_isobaric_bridge,
                    obs_regrid_bridge.resolve_obsregrid_bridge):
        with pytest.raises(FileNotFoundError) as refused:
            resolve()
        said.append(str(refused.value))
    for text in said:
        assert line in text, text
        assert "fetch-bridges" not in text.split(line)[0], text
    assert "recast-woof-rda" in said[0].split(line)[0]

    rows = doctor._with_the_package_line([
        doctor._native_package_check(),
        doctor.Check("a program", "missing", "gone",
                     bridges.artifact_remedy(env_var="X", filename=PROGRAM,
                                             subject="it", artifact="grib2_dump"),
                     action="woof fetch-bridges"),
        doctor.Check("a tool it leaves out", "missing", "gone",
                     "woof fetch-bridges --partial --artifact rw_soundings",
                     action="woof fetch-bridges --partial --artifact rw_soundings")])
    assert [row.action for row in rows] == [
        line, line, "woof fetch-bridges --partial --artifact rw_soundings"]


def test_a_data_folder_in_the_wheel_is_not_taken_for_the_sources(site):
    """The wheel ships files under tools/arwen-tui, and no Cargo.toml."""

    from woof import tui_cli

    (site / "tools" / "arwen-tui").mkdir(parents=True)
    said = bridges.artifact_remedy(
        env_var=tui_cli.TUI_ENV,
        filename=bridges.executable_name(tui_cli.TUI_NAME),
        subject="the Rust terminal workspace",
        crate_relative=tui_cli.TUI_CRATE_RELATIVE, artifact=tui_cli.TUI_NAME)
    assert _command(said) == "pip install recast-woof-rda==9.9.9"


def test_a_tool_the_package_leaves_out_keeps_its_own_command(site):
    assert native_package.stage_command("rw_soundings") == "woof fetch-bridges"
    assert native_package.stage_cause("rw_soundings") == ""


def test_the_files_an_older_gpuwm_wheel_left_are_not_looked_at(site):
    """3.0.19 kept them in woof/libexec/bridges.  pip removes them on the upgrade; a copy it could not remove (a
    program that was running on Windows) must not answer for the new version."""

    left = site / "woof" / "libexec" / "bridges"
    left.mkdir(parents=True)
    (left / PROGRAM).write_bytes(b"3.0.19")
    directory = _install(site, "9.9.9")
    candidates = bridges.bridge_candidates("grib2_dump")
    assert directory / PROGRAM in candidates
    assert all(left not in candidate.parents for candidate in candidates)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the running system's C library")
@pytest.mark.parametrize("libc, has", [("glibc 2.28", True), ("glibc 2.39", True), ("glibc 2.17", False),
                                       ("", False), (None, False)])
def test_pip_is_not_named_where_it_has_no_programs(site, monkeypatch, libc, has):
    """RHEL 7 and musl: pip installs the wheel without programs again and the reader is back at the refusal."""

    monkeypatch.undo()
    monkeypatch.setattr(os, "confstr", lambda name: libc)
    assert native_package._pip_has_programs_for_this_system() is has


def test_a_staged_checkout_reads_its_own_build(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    staged = native_package.checkout_bridge_dir(root)
    staged.mkdir(parents=True)
    (staged / "BUNDLE.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(native_package, "_ROOT", root)
    monkeypatch.setattr(native_package, "_is_checkout", lambda path: path == root)
    assert bridges.packaged_bridge_dir() == staged


def test_gpuwm_pins_its_own_version_of_the_package_everywhere():
    """With a marker pip would take an older woof, whose wheels hold the programs, where the marker is false."""

    _source_tree()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pins = [line for line in project["dependencies"] if re.match(r"recast-woof-rda\b", line)]
    assert pins == [f"recast-woof-rda=={project['version']}"]
    version = (ROOT / "recast-woof-rda/recast_woof_native/VERSION").read_text(encoding="utf-8").strip()
    assert version == project["version"]


def test_the_package_declares_its_programs_and_the_repositorys_terms():
    _source_tree()
    document = tomllib.loads((ROOT / "recast-woof-rda/pyproject.toml").read_text(encoding="utf-8"))
    assert document["project"]["name"] == native_package.NATIVE_DISTRIBUTION
    version = (ROOT / "recast-woof-rda/recast_woof_native/VERSION").read_text(encoding="utf-8").strip()
    # (WOOF) the programs share the distribution with WOOF-RDA, which runs on woof of the same version
    assert f"recast-woof=={version}" in document["project"]["dependencies"]
    assert (ROOT / "recast-woof-rda/woof_rda/VERSION").read_text(encoding="utf-8").strip() == version
    assert document["project"]["license-files"] == ["LICENSE", "NOTICE", "licenses/**/*"]
    assert set(document["tool"]["setuptools"]["package-data"][native_package.NATIVE_PACKAGE]) == {
        "VERSION", f"{native_package.NATIVE_SUBDIR}/*"}


def test_gpuwm_itself_declares_no_program():
    _source_tree()
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    assert not [pattern for patterns in data.values() for pattern in patterns if "libexec" in pattern
                and not (pattern == "libexec/*" and patterns is data["woof.hex"])]    # (WOOF) hex helpers, in a site build alone
