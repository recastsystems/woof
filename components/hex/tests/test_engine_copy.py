"""The source copy the map-program recipes build from (tools/engine_copy.py), and the lists it is held to
(tools/engine_lists.py)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import engine_copy  # noqa: E402
import engine_lists  # noqa: E402

CRATE = "tools/rustwx/crates/maps/src/lib.rs"
PATCH = """What it adds.
Base: woof 0123456789012345678901234567890123456789 (3.0.20)

--- a/tools/rustwx/crates/maps/src/lib.rs
+++ b/tools/rustwx/crates/maps/src/lib.rs
@@ -1,4 +1,5 @@
 const TABLE: &str = include_str!("../../../../../woof/data/table.json");
 fn one() {}
 fn two() {}
+fn added() {}
 fn three() {}
"""

#: (WOOF) The recipes copy a gpuwm checkout and patch it; gpuwm-hex's repository holds the patches, this tree does not.
pytestmark = pytest.mark.skipif(not (ROOT / "engine-patches").is_dir(), reason="the patches are in the gpuwm-hex repository")

needs_patch = pytest.mark.skipif(shutil.which("patch") is None, reason="needs the patch program")


@pytest.fixture
def engine(tmp_path):
    source = tmp_path / "woof"
    for name in engine_copy.TREES:
        (source / "tools" / name).mkdir(parents=True)
    for path, text in {
            CRATE: "\n".join(PATCH.split("@@ -1,4 +1,5 @@\n")[1].replace("+fn added() {}\n", "").replace("\n ", "\n")[1:]
                             .split("\n")),
            "woof/data/table.json": "{}", "woof/data/unread.json": "{}", "pyproject.toml": "[project]\n",
            "tools/rustwx/target/release/old": "output", "tools/rustwx/vendor/c/src/target/mod.rs": "// source\n"}.items():
        (source / path).parent.mkdir(parents=True, exist_ok=True)
        (source / path).write_text(text)
    (tmp_path / "maps.patch").write_text(PATCH)
    return source


@needs_patch
def test_the_copy_is_patched_and_the_checkout_is_not(engine, tmp_path):
    before = (engine / CRATE).read_text()
    dest = tmp_path / "copy"
    (dest / "left").mkdir(parents=True)                 # an earlier, half-made copy
    engine_copy.main([str(engine), str(dest), str(tmp_path / "maps.patch")])
    assert (dest / CRATE).read_text() == before.replace("fn three", "fn added() {}\nfn three")
    assert (engine / CRATE).read_text() == before
    assert (dest / "woof/data/table.json").is_file() and not (dest / "woof/data/unread.json").exists()
    assert (dest / "tools/rustwx/vendor/c/src/target/mod.rs").is_file()
    assert not (dest / "tools/rustwx/target").exists() and not (dest / "left").exists()


@needs_patch
@pytest.mark.parametrize("moved, word", [("fn two() { changed() }", "FAILED"),
                                         ("fn two() {}\nfn added() {}", "previously applied")])
def test_a_source_that_moved_the_same_lines_stops_the_build(engine, tmp_path, moved, word):
    """One line off (patch would take that with fuzz), and a source that has the change already."""
    text = (engine / CRATE).read_text().replace("fn two() {}", moved)
    (engine / CRATE).write_text(text)
    with pytest.raises(SystemExit) as stopped:
        engine_copy.main([str(engine), str(tmp_path / "copy"), str(tmp_path / "maps.patch")])
    said = str(stopped.value)
    assert "maps.patch does not apply" in said and "Base: woof 0123456789" in said and word in said
    assert (tmp_path / "copy" / CRATE).read_text() == text


@pytest.mark.parametrize("name", ["converter.patch", "renderer.patch"])
def test_each_patch_names_the_commit_it_is_cut_against(name):
    head = (ROOT / "engine-patches" / name).read_text(encoding="utf-8").split("\ndiff --git ")[0]
    assert re.search(r"^Base: woof [0-9a-f]{40} \(\d+\.\d+\.\d+\)$", head, re.M)


def _sources(root, names, columns):
    for file, text in (("rw-mpas/src/history.rs", 'const SECOND_NAMES: &[(&str, &str)] = &[\n    %s,\n];\n' % ", ".join(
                           f'("{new}", "{old}")' for old, new in names.items())),
                       ("rw-columns/src/lib.rs", 'pub const COLUMN_FIELDS: &[&str] = &[\n    %s,\n];\n' % ", ".join(
                           f'"{name}"' for name in columns))):
        path = root / "tools/rustwx/crates" / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def test_a_name_or_a_column_the_programs_do_not_know_is_named(tmp_path):
    names = engine_lists.python_value("mpas_names.py", "NAMES")
    columns = engine_lists.python_value("store_columns.py", "COLUMN_FIELDS")
    _sources(tmp_path, names, columns)
    assert engine_lists.differences(tmp_path) == []
    fewer = {old: new for old, new in names.items() if old != "t2"}
    _sources(tmp_path, {**fewer, "x": "y"}, columns[:-1])
    said = engine_lists.differences(tmp_path)
    assert said[:2] == ["t2m and t2 are one field in woof.hex.mpas_names only",
                        "y and x are one field in rw-mpas SECOND_NAMES only"]
    assert len(said) == 3 and "COLUMN_FIELDS" in said[2]


@pytest.mark.parametrize("recipe", ["build_s2s_diagnostics.sh", "build_chemistry_converter.sh"])
def test_a_recipe_stops_before_it_compiles_when_the_source_does_not_take_the_patch(engine, tmp_path, recipe):
    cargo = tmp_path / "bin" / "cargo"
    cargo.parent.mkdir()
    cargo.write_text("#!/bin/sh\necho compiled >&2\nexit 9\n")
    cargo.chmod(0o755)
    done = subprocess.run(["bash", str(ROOT / "tools" / recipe), str(engine), str(tmp_path / "out")], capture_output=True,
                          text=True, env={"PATH": f"{cargo.parent}:/usr/bin:/bin"})
    assert done.returncode and "does not apply" in done.stderr and "compiled" not in done.stderr


def test_the_renderer_patch_keeps_the_line_ends_of_the_files_it_changes():
    """THE BREAKAGE THIS PREVENTS: git writes text as LF, some woof files have CRLF, and the committed patch failed on
    them ("different line endings") while the working copy it was cut in passed."""
    patch = (ROOT / "engine-patches/renderer.patch").read_bytes()
    context = [line for line in patch.split(b"\n") if line.startswith(b" ")]
    # woof's files hold both endings, some in one file: a normalized patch has none with CRLF.
    assert any(line.endswith(b"\r") for line in context) and any(not line.endswith(b"\r") for line in context)
