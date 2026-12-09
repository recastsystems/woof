"""The card test archive carries every repository file its tests reach that an installed package does not.

Breakage this prevents: the 3.0.12 card archive was listed by hand and lacked tools/battery/must_run_gates.txt and
the helper modules the ranked nesting and health ledger tests import inside their test functions, so the
multi-card tests could not run from it alone on a machine with only the package installed.  Collecting the tests
did not show it (those imports run only when a test runs).  tools/battery/pack_card_tests.py builds the archive
from a static closure and ``--check`` names what an archive lacks.
"""
import importlib.util
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("pack_card_tests", ROOT / "tools" / "battery" / "pack_card_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_listed_card_test_is_a_test_file_of_the_tree():
    tool = _tool()
    listed = tool.listed_tests(tool.Tree())
    assert listed, "tools/battery/card_kit_files.txt lists no test"
    for path in listed:
        assert path.startswith("tests/test_") and path.endswith(".py"), path
        assert (ROOT / path).is_file(), path


def test_the_closure_carries_the_helpers_and_the_manifest_and_nothing_installed():
    tool = _tool()
    tree = tool.Tree()
    files = tool.closure(tree, tool.listed_tests(tree))
    for needed in ("tools/battery/must_run_gates.txt", "tools/battery/no_silent_skip.py",
                   "tilestream/test_moving_nest.py", "tilestream/test_nest_executor.py",
                   "tests/test_milbrandt_nest_edge_gpu.py", "tests/test_model_stability_gpu.py",
                   "tests/_staged_geog.py"):
        assert needed in files, needed
    assert not [f for f in files if tool.installed(f)], "the archive must not carry what the overlay installs"


@pytest.mark.parametrize("dropped", ["tilestream/test_moving_nest.py", "tools/battery/must_run_gates.txt",
                                     "tests/test_model_stability_gpu.py"])
def test_check_names_a_file_the_archive_lacks(tmp_path, dropped):
    tool = _tool()
    tree = tool.Tree()
    files = tool.closure(tree, tool.listed_tests(tree))
    whole = tmp_path / "whole.tar"
    tool.write(tree, files, whole)
    assert tool.check(tree, whole) == []
    short = tmp_path / "short.tar"
    tool.write(tree, [f for f in files if f != dropped], short)
    assert tool.check(tree, short) == [dropped]
    with tarfile.open(short) as tar:
        assert dropped not in tar.getnames()
