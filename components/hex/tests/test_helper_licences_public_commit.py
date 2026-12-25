"""The helper notice names the scorer's engine by what the public repository holds, not by a private commit.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 seal, 3 Dec 2026): run against the private engine source, the tool wrote
the private commit into the scorer line, a commit the public repository does not have; publish.yml builds the scorer
against the public tag of the declared floor.  CPU tier: throwaway git repositories, no cargo.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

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


def test_the_scorer_line_is_the_same_from_the_private_source_and_the_public_tag(tmp_path):
    repo = _engine(tmp_path)
    private = _git(repo, "rev-parse", "HEAD")
    ours = helper_licences.scorer_identity(repo)
    _git(repo, "rm", "-q", "private.txt")
    _git(repo, "commit", "-q", "-m", "public snapshot")
    public = _git(repo, "rev-parse", "HEAD")
    assert public != private and helper_licences.scorer_identity(repo) == ours
    assert ours[0] == f"woof v9.9.9, tools/rustwx tree {_git(repo, 'rev-parse', 'HEAD:tools/rustwx')}"
    assert private not in ours[0] and ours[1] == helper_licences.identity(repo)[1]


def test_another_rustwx_tree_is_another_line(tmp_path):
    repo = _engine(tmp_path)
    ours = helper_licences.scorer_identity(repo)
    (repo / "tools/rustwx/lib.rs").write_text("moved\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "rustwx moved")
    theirs = helper_licences.scorer_identity(repo)
    assert theirs[0] != ours[0] and theirs[1] == ours[1]
