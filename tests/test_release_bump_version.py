"""Every declaration of the release version moves together and agrees.

THE BREAKAGE THIS PREVENTS: opening 2.7.4 moved ``pyproject.toml`` and the
data package's ``VERSION`` and missed the terminal crate, so the release
contract set refused the candidate on the terminal/engine version test and
the cut needed a second commit. ``tools/release/bump_version.py`` rewrites
all four declaring files and opens the changelog section in one step; the
tests here run it on a copy of the real files and hold the real tree to
``--check``. The tool is a script under tools/release, so it is loaded by
path here, like the launcher template.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL = REPO_ROOT / "tools" / "release" / "bump_version.py"


def _load():
    spec = importlib.util.spec_from_file_location("bump_version", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_tree(tmp_path: Path) -> Path:
    module = _load()
    for relative in {r for r, _, _ in (*module.DECLARATIONS, *module.DATA_DECLARATIONS)} | {
            module.CHANGELOG, module.DATA_RECORD, "recast-woof-data/pyproject.toml", "recast-woof-data/README.md"}:
        source = REPO_ROOT / relative
        if not source.is_file():
            pytest.skip(f"the bump test needs the source tree ({relative})")
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    # The copy holds none of the tables, so its data record describes what the copy does hold.
    record = tmp_path / module.DATA_RECORD
    record.write_text(json.dumps({**module.data_record(tmp_path), "content_sha256": module.data_content(tmp_path)}),
                      encoding="utf-8")
    return tmp_path


def test_the_real_tree_declares_one_version_everywhere():
    module = _load()
    if not (REPO_ROOT / "pyproject.toml").is_file():
        pytest.skip("the bump check needs the source tree")
    assert module.disagreements(REPO_ROOT) == []


def test_bumping_moves_every_declaration_and_opens_the_changelog(tmp_path):
    module = _load()
    root = _copy_tree(tmp_path)
    before = module.declared(root)[0][1]
    to = "99.0.1"
    assert to != before
    touched = module.bump(root, to)
    assert module.disagreements(root) == []
    assert {version for _, version in module.declared(root)} == {to}
    assert set(touched) == {r for r, _, _ in module.DECLARATIONS} | {module.CHANGELOG}
    changelog = (root / module.CHANGELOG).read_text(encoding="utf-8")
    assert changelog.startswith("# Changelog")
    assert changelog.splitlines()[2] == f"## {to} (unreleased)"
    assert f"## {before}" in changelog  # the previous section stays
    # The tables did not change, so the data package keeps the version that is published, and so does its pin.
    data = module.data_record(REPO_ROOT)["version"]
    assert module.data_versions(root) == [(r, data) for r, _, _ in module.DATA_DECLARATIONS]
    assert f'"recast-woof-data=={data}"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"gpuwm-kernels=={to}"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"recast-woof-rda=={to}"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"gpuwm-kernels-startup=={to}"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    # The terminal's lockfile entry moved, and only that entry.
    lock = (root / "tools/arwen-tui/Cargo.lock").read_text(encoding="utf-8")
    assert f'name = "arwen-tui"\nversion = "{to}"' in lock
    assert lock.count(to) == 1


def test_changed_data_gets_the_new_version_and_unchanged_data_keeps_its_own(tmp_path):
    """One release of the data is 0.18 GiB of the 10 GiB PyPI gives a project, and 3.0.18's and 3.0.19's differ in
    nothing but the number; 0.155 GiB was left. And a changed table under a version that is published is two different
    files with one name: PyPI refuses the upload after the release is out."""
    module = _load()
    root = _copy_tree(tmp_path)
    kept = module.data_record(root)["version"]
    table = root / "recast-woof-data/woof_data/data/rrtmgp/table.nc"
    table.parent.mkdir(parents=True)
    table.write_bytes(b"new table")
    lead = module.declared(root)[0][1]
    assert module.disagreements(root) == [
        f"recast-woof-data holds other files than recast-woof-data {kept} was recorded with; "
        f"bump_version.py --to {lead} gives the changed data a version of its own"]
    touched = module.bump(root, "99.1.0")
    assert module.DATA_RECORD in touched and "recast-woof-data/woof_data/VERSION" in touched
    assert module.disagreements(root) == []
    assert {version for _, version in module.data_versions(root)} == {"99.1.0"}
    assert '"recast-woof-data==99.1.0"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    # The next release leaves that data alone, and build output beside it is not data.
    (root / "recast-woof-data/woof_data.egg-info").mkdir()
    (root / "recast-woof-data/woof_data.egg-info/PKG-INFO").write_text("x")
    (root / "recast-woof-data/woof_data/data/thompson/tables").mkdir(parents=True)
    (root / "recast-woof-data/woof_data/data/thompson/tables/freezeH2O.dat").write_bytes(b"staged by hand")
    touched = module.bump(root, "99.1.1")
    assert module.DATA_RECORD not in touched
    assert {version for _, version in module.data_versions(root)} == {"99.1.0"}
    assert module.disagreements(root) == []


def test_the_data_version_the_pin_and_the_record_must_agree(tmp_path):
    module = _load()
    root = _copy_tree(tmp_path)
    kept = module.data_record(root)["version"]
    (root / "recast-woof-data/woof_data/VERSION").write_text("1.2.3\n", encoding="utf-8")
    assert module.disagreements(root) == [
        f"recast-woof-data/woof_data/VERSION says recast-woof-data 1.2.3, {module.DATA_RECORD} says {kept}"]


def test_bumping_repins_the_vendor_manifest_digest_of_the_terminal_lock(tmp_path):
    """Opening 2.7.5, 2.7.6 and 2.8.0 each left the manifest naming the old lock.

    The shared UI vendor manifest pins the SHA-256 of the terminal crate's
    Cargo.lock, and the bump rewrites that lock's version line, so
    tests/test_vendored_cargo_registry.py refused the new line until a
    second commit re-pinned the digest by hand.
    """
    import hashlib

    module = _load()
    root = _copy_tree(tmp_path)
    source = REPO_ROOT / module.VENDOR_MANIFEST
    if not source.is_file():
        pytest.skip("the bump test needs the vendor manifest")
    manifest = root / module.VENDOR_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, manifest)
    before = manifest.read_bytes().decode("utf-8")
    touched = module.bump(root, "99.0.4")
    assert module.VENDOR_MANIFEST in touched
    digest = hashlib.sha256((root / module.TERMINAL_LOCK).read_bytes()).hexdigest()
    after = manifest.read_bytes().decode("utf-8")
    assert f'"arwen-tui": "{digest}"' in after
    # Only that digest moved: every other line of the manifest is as it was.
    changed = [pair for pair in zip(before.splitlines(), after.splitlines()) if pair[0] != pair[1]]
    assert len(changed) == 1 and '"arwen-tui"' in changed[0][0]
    assert len(before.splitlines()) == len(after.splitlines())
    # A second pass at the same number has nothing to re-pin.
    assert module.VENDOR_MANIFEST not in module.bump(root, "99.0.4")


def test_bumping_regenerates_the_binary_notice_and_then_the_zarr_notice(tmp_path):
    """The Zarr reader's notice reproduces the binary notice whole.

    The bump moves the terminal lock, the binary notice pins that lock's
    digest, and the Zarr notice carries a copy of the binary notice. Run the
    other way round, or not at all, the Zarr notice ships the copy from before
    the bump: it went out through 2.8.4 with the binary notice of 2026-09-08.
    The generators are stand-ins here; they need cargo and the vendored trees.
    """
    module = _load()
    root = _copy_tree(tmp_path)
    stub = ("import pathlib, sys\n"
            "with open('generators.log', 'a', encoding='utf-8') as stream:\n"
            "    stream.write(pathlib.Path(sys.argv[0]).name + '\\n')\n")
    for relative in (module.NOTICE_TOOL, module.ZARR_NOTICE_TOOL):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(stub.encode("utf-8"))
    for relative in (*module.NOTICES, *module.ZARR_NOTICES, module.ZARR_LOCK):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(b"stand-in\n")
    log = root / "generators.log"

    touched = module.bump(root, "99.0.5")
    assert log.read_text(encoding="utf-8").split() == [
        Path(module.NOTICE_TOOL).name, Path(module.ZARR_NOTICE_TOOL).name]
    assert touched.index(module.NOTICES[0]) < touched.index(module.ZARR_NOTICES[0])
    assert set(module.NOTICES) | set(module.ZARR_NOTICES) <= set(touched)

    # A partial copy without the Zarr workspace has no Zarr notice to keep in step.
    (root / module.ZARR_LOCK).unlink()
    log.unlink()
    touched = module.bump(root, "99.0.6")
    assert log.read_text(encoding="utf-8").split() == [Path(module.NOTICE_TOOL).name]
    assert set(module.NOTICES) <= set(touched)
    assert not set(module.ZARR_NOTICES) & set(touched)


def test_bumping_again_does_not_open_a_second_changelog_section(tmp_path):
    module = _load()
    root = _copy_tree(tmp_path)
    module.bump(root, "99.0.2")
    touched_again = module.bump(root, "99.0.3")
    assert module.CHANGELOG in touched_again
    # A second pass at the same number rewrites the declarations and leaves the section alone.
    assert module.CHANGELOG not in module.bump(root, "99.0.3")
    changelog = (root / module.CHANGELOG).read_text(encoding="utf-8")
    assert changelog.count("## 99.0.3 (unreleased)") == 1
    assert changelog.count("## 99.0.2 (unreleased)") == 1


def test_check_names_the_file_that_disagrees(tmp_path):
    module = _load()
    root = _copy_tree(tmp_path)
    cargo = root / "tools/arwen-tui/Cargo.toml"
    current = module.declared(root)[0][1]
    text = cargo.read_text(encoding="utf-8")
    cargo.write_text(text.replace(f'version = "{current}"', 'version = "0.0.1"', 1), encoding="utf-8")
    assert module.disagreements(root) == [
        f"tools/arwen-tui/Cargo.toml says 0.0.1, pyproject.toml says {current}"
    ]
    assert module.main(["--check", "--root", str(root)]) == 1


def test_a_malformed_target_is_refused():
    module = _load()
    with pytest.raises(SystemExit):
        module.bump(REPO_ROOT, "2.7")


def test_readme_links_into_the_tagged_tree_name_this_release(tmp_path):
    """2.8.1 through 2.9.0 shipped a README whose tagged links said v2.8.0.

    The NOTICE link then showed the 2.8.0 notice, without the maths-library
    notices the 2.9.0 wheel carries, and the stage contract and changelog were
    three weeks old. ``--check`` names each stale link, and the bump moves
    every one to the version it opens.
    """
    module = _load()
    root = _copy_tree(tmp_path)
    for relative in module.TAG_LINK_FILES:
        source = REPO_ROOT / relative
        if not source.is_file():
            pytest.skip(f"the link test needs the source tree ({relative})")
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    lead = module.declared(root)[0][1]
    readme = root / "README.md"
    links = [link for link in module.tag_links(root) if link[0] == "README.md"]
    assert len(links) >= 10  # NOTICE, PROVENANCE, LICENSE, the changelog, the manuals
    stale = readme.read_text(encoding="utf-8").replace(f"/blob/v{lead}/NOTICE", "/blob/v1.0.0/NOTICE")
    readme.write_text(stale, encoding="utf-8")
    assert any("README.md:" in line and "v1.0.0" in line for line in module.disagreements(root))
    to = "99.0.1"
    touched = module.bump(root, to)
    assert set(module.TAG_LINK_FILES) <= set(touched)
    assert module.disagreements(root) == []
    assert {version for _, _, version in module.tag_links(root)} == {to}
    assert f"/blob/v{to}/NOTICE" in readme.read_text(encoding="utf-8")


def test_check_names_a_relative_readme_link_the_pypi_page_cannot_resolve(tmp_path):
    """The 2.9.3 PyPI page carried eleven README links such as docs/public/SOURCES.md.

    The README is the PyPI long description, where a relative target is a 404.
    ``--check`` names each one with the tagged link to use, and the real README
    carries none.
    """
    module = _load()
    assert module.relative_links(REPO_ROOT) == []
    root = _copy_tree(tmp_path)
    lead = module.declared(root)[0][1]
    readme = root / "README.md"
    readme.write_text("See the [source table](docs/public/SOURCES.md) and "
                      "[setup](https://github.com/recastsystems/arwen/blob/v%s/docs/public/SETUP.md).\n"
                      '<img src="docs/img/a.png"> [top](#install)\n' % lead, encoding="utf-8")
    wrong = [line for line in module.disagreements(root) if line.startswith("README.md:")]
    assert len(wrong) == 2, wrong
    assert "README.md:1 links docs/public/SOURCES.md relatively" in wrong[0]
    assert f"/blob/v{lead}/docs/public/SOURCES.md" in wrong[0]
    assert "README.md:2 links docs/img/a.png relatively" in wrong[1]


def test_wheel_doc_links_name_the_installed_release():
    """Refusal and help texts sent a pinned install to ``main``'s documents."""
    from woof.docs_links import release_ref, tree_url

    assert release_ref("2.9.1") == "v2.9.1"
    # (WOOF 1.1.7) WOOF's links name WOOF's repository (post_rename: woof/docs_links.py REPOSITORY_URL)
    assert tree_url("blob", "2.9.1") == "https://github.com/recastsystems/woof/blob/v2.9.1/"
    for untagged in ("0+unknown", "2.9.1.dev0", "2.9.1rc1"):
        assert release_ref(untagged) == "main"


def test_install_lines_name_the_release_being_cut(tmp_path):
    """The sealed 3.0.3 candidate's README told a user to install ``gpuwm==3.0.2``.

    The public index did not have 3.0.2, so the README's install failed as
    written ("No matching distribution found"); the 3.0.2 candidate had said
    ``==3.0.1`` until the cut battery's front page caught it, and the setup
    guide still said ``==2.9.2``. ``--check`` names every ``pip install`` pin
    of woof, the release notes link and the integration kit link that do not
    name ``pyproject.toml``'s version, and the bump moves them. The other
    packages' pins and the desktop downloads keep their own versions.
    """
    module = _load()
    assert [pin for pin in module.release_pins(REPO_ROOT)
            if pin[2] != module.declared(REPO_ROOT)[0][1]] == []
    root = _copy_tree(tmp_path)
    lead = module.declared(root)[0][1]
    (root / "docs" / "public").mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text(
        "| [Windows desktop](https://github.com/recastsystems/arwen/releases/download/v2.9.0/"
        "WOOF-ArWen-Desktop-1.0.10-Windows-x64.zip) |\n"
        "| [Integration kit](https://github.com/recastsystems/arwen/releases/download/v1.0.0/"
        "WOOF-ArWen-1.0.0-Integration-Kit.zip) |\n"
        "[release notes](https://github.com/recastsystems/arwen/releases/tag/v1.0.0)\n"
        "python -m pip install 'recast-woof[all-cu12]==1.0.0'\n", encoding="utf-8")
    (root / "docs" / "amd-backend.md").write_text(
        "python -m pip install 'recast-woof==1.0.0' 'woof hex==0.5.0' 'recast-woof-data==7.7.7'\n", encoding="utf-8")
    (root / "docs" / "public" / "SETUP.md").write_text(
        "`recast-woof[render]==1.0.0` and\n'recast-woof[all-cu12]==%s'\n" % lead, encoding="utf-8")
    wrong = [line for line in module.disagreements(root) if "names 1.0.0" in line]
    assert wrong == [
        f"README.md:4: a pip install of woof names 1.0.0, pyproject.toml says {lead}",
        f"docs/amd-backend.md:1: a pip install of woof names 1.0.0, pyproject.toml says {lead}",
        f"docs/public/SETUP.md:1: a pip install of woof names 1.0.0, pyproject.toml says {lead}",
        f"README.md:3: the release notes link names 1.0.0, pyproject.toml says {lead}",
        f"README.md:2: the integration kit link names 1.0.0, pyproject.toml says {lead}",
    ]
    assert module.main(["--check", "--root", str(root)]) == 1
    to = "99.0.7"
    touched = module.bump(root, to)
    assert {"README.md", "docs/amd-backend.md", "docs/public/SETUP.md"} <= set(touched)
    assert module.disagreements(root) == []
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert f"download/v{to}/ArWen-{to}-Integration-Kit.zip" in readme
    assert f"releases/tag/v{to})" in readme and f"'recast-woof[all-cu12]=={to}'" in readme
    assert "download/v2.9.0/ArWen-Desktop-1.0.10-Windows-x64.zip" in readme
    amd = (root / "docs" / "amd-backend.md").read_text(encoding="utf-8")
    assert amd == f"python -m pip install 'recast-woof=={to}' 'woof hex==0.5.0' 'recast-woof-data==7.7.7'\n"
    assert module.main(["--check", "--root", str(root)]) == 0
