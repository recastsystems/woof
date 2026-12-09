"""The helper notice's scorer line names the engine's public commit, not the private one it was sealed from.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 seal, 3 Dec 2026): run against the private engine source, the tool wrote
the private commit into the scorer line, a commit the public repository does not have; publish.yml builds the scorer
against the public tag of the declared floor.  CPU tier: throwaway git repositories, no cargo.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("helper_licences_pc", ROOT / "tools" / "helper_licences.py")
helper_licences = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper_licences)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def _engine(tmp_path: Path, version: str = "9.9.9") -> Path:
    repo = tmp_path / "engine"
    (repo / "tools/rustwx").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "pyproject.toml").write_text(f'[project]\nname = "woof"\nversion = "{version}"\n')
    (repo / "tools/rustwx/Cargo.lock").write_text("lock\n")
    (repo / "private.txt").write_text("private\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "private source")
    return repo


def _public_snapshot(repo: Path, tag: str) -> str:
    """A commit with the same tools/rustwx tree and the private file left out, tagged as the publish packet tags."""
    private = _git(repo, "rev-parse", "HEAD")
    _git(repo, "rm", "-q", "private.txt")
    _git(repo, "commit", "-q", "-m", "public snapshot")
    public = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", tag, public)
    _git(repo, "checkout", "-q", private)
    return public


def test_the_scorer_line_takes_the_public_tag_of_the_engine_version(tmp_path):
    repo = _engine(tmp_path)
    private = _git(repo, "rev-parse", "HEAD")
    public = _public_snapshot(repo, "v9.9.9")
    commit, lock = helper_licences.public_identity(repo)
    assert commit == public != private
    assert lock == helper_licences.identity(repo)[1]


def test_without_a_public_tag_the_checkout_keeps_its_own_commit_and_says_so(tmp_path, capsys):
    repo = _engine(tmp_path)
    private = _git(repo, "rev-parse", "HEAD")
    assert helper_licences.public_identity(repo)[0] == private
    assert "no public tag v9.9.9" in capsys.readouterr().err


def test_a_named_public_commit_is_taken_and_one_with_another_rustwx_tree_is_refused(tmp_path):
    repo = _engine(tmp_path)
    public = _public_snapshot(repo, "other-name")
    assert helper_licences.public_identity(repo, public)[0] == public
    private = _git(repo, "rev-parse", "HEAD")
    (repo / "tools/rustwx/Cargo.lock").write_text("moved\n")
    _git(repo, "commit", "-q", "-am", "rustwx moved")
    moved = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", private)
    with pytest.raises(SystemExit, match="another tools/rustwx tree"):
        helper_licences.public_identity(repo, moved)
