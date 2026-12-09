#!/usr/bin/env python3
"""Pack test files for a card machine that has the package installed and not this repository.

A run on rented cards installs the published wheel, lays a branch's gpuwm/ and tilestream/ files over it, and runs
test files from an archive.  The archive has to carry every repository file those tests reach that an install does
not: helper modules imported as modules (tests/*.py, tilestream/test_*.py), the battery plugins the root conftest
loads by path, and the files those modules open by a repository path (tools/battery/must_run_gates.txt).

Breakage this prevents: the 3.0.12 card archive was listed by hand.  It lacked tools/battery/must_run_gates.txt
(the no-silent-skip plugin refuses a session without it) and the helper modules the ranked nesting and health
ledger tests import inside their test functions (tilestream/test_moving_nest.py and its neighbours,
tests/test_milbrandt_nest_edge_gpu.py, tests/test_model_stability_gpu.py), so its multi-card tests could not run
from it alone.  Collecting the tests does not show that: those imports run only when a test runs.  So the closure
is static: every import of every packed module, resolved against the tree, and every string in them that names a
file of the tree.

    python tools/battery/pack_card_tests.py --out card-tests.tar [--rev REV] [TEST ...]
    python tools/battery/pack_card_tests.py --check card-tests.tar [--rev REV]

With no TEST, the files listed in tools/battery/card_kit_files.txt.  ``--rev`` reads the tree at a commit (git
show); without it, the working tree.  ``--check`` recomputes the closure of the archive's test files and fails
naming each file the archive lacks.
"""
from __future__ import annotations

import argparse
import ast
import io
import posixpath
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIST = "tools/battery/card_kit_files.txt"

#: What every pytest session in this repository loads whatever the test files are: the configuration, both
#: conftests, and the two battery plugins tests/conftest.py loads BY PATH (no import statement names them).
ALWAYS = ("pyproject.toml", "conftest.py", "tests/conftest.py", "tools/__init__.py", "tools/tree_under_test.py",
          "tools/battery/no_silent_skip.py", "tools/battery/no_silent_deselection.py")


def installed(path: str) -> bool:
    """True for a file the installed package carries (or the branch overlay replaces): every gpuwm/ file, and every
    tilestream/ file except the test modules, which the wheel leaves out."""
    if path.startswith("woof/"):
        return True
    if path.startswith("tilestream/"):
        return not posixpath.basename(path).startswith(("test_", "conftest"))
    return False


class Tree:
    """The repository's files, from the working tree or from one commit."""

    def __init__(self, rev: str | None = None, root: Path = ROOT):
        self.rev, self.root = rev, root
        if rev is None:
            self._files = None
        else:
            out = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "--name-only", rev],
                                 check=True, capture_output=True, text=True).stdout
            self._files = set(out.splitlines())

    def exists(self, path: str) -> bool:
        if self._files is not None:
            return path in self._files
        return (self.root / path).is_file()

    def read(self, path: str) -> bytes:
        if self.rev is None:
            return (self.root / path).read_bytes()
        return subprocess.run(["git", "-C", str(self.root), "show", f"{self.rev}:{path}"],
                              check=True, capture_output=True).stdout


def _module_files(tree: Tree, dotted: str) -> list[str]:
    base = dotted.replace(".", "/")
    found = [p for p in (base + ".py", base + "/__init__.py") if tree.exists(p)]
    parts = dotted.split(".")
    for i in range(1, len(parts)):                     # the packages a dotted import runs through
        init = "/".join(parts[:i]) + "/__init__.py"
        if tree.exists(init):
            found.append(init)
    return found


def _imports(tree: Tree, path: str, source: bytes) -> set[str]:
    """Repository files one module's imports reach (anywhere in the module, function bodies included)."""
    try:
        node = ast.parse(source, filename=path)
    except SyntaxError:
        return set()
    package = posixpath.dirname(path).replace("/", ".")
    out: set[str] = set()
    for n in ast.walk(node):
        names: list[str] = []
        if isinstance(n, ast.Import):
            names = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                head = package.split(".")[:len(package.split(".")) - (n.level - 1)] if package else []
                mod = ".".join(head + ([n.module] if n.module else []))
            else:
                mod = n.module or ""
            names = [mod] + [f"{mod}.{a.name}" if mod else a.name for a in n.names]
        for name in names:
            if not name:
                continue
            out.update(_module_files(tree, name))
            if "." not in name and posixpath.dirname(path) == "tests":
                # tests/ is on sys.path in every session: `from test_x import y` is tests/test_x.py
                out.update(_module_files(tree, "tests." + name))
    return out


def _named_files(tree: Tree, source: bytes) -> set[str]:
    """Files of the tree a module names by a repository-relative path literal (a manifest it opens)."""
    try:
        node = ast.parse(source)
    except SyntaxError:
        return set()
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            s = n.value.strip()
            if "/" in s and "\n" not in s and " " not in s and len(s) < 300 and tree.exists(s):
                out.add(s)
    return out


def closure(tree: Tree, tests: list[str]) -> list[str]:
    """Every file the archive must carry for ``tests``: they, ALWAYS, and what they reach that is not installed."""
    todo = list(dict.fromkeys(list(ALWAYS) + tests))
    seen: set[str] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        if not tree.exists(path):
            raise FileNotFoundError(f"{path}: not in the tree")
        seen.add(path)
        if not path.endswith(".py"):
            continue
        source = tree.read(path)
        for found in _imports(tree, path, source) | _named_files(tree, source):
            if found not in seen and not installed(found):
                todo.append(found)
    return sorted(seen)


def listed_tests(tree: Tree) -> list[str]:
    text = tree.read(LIST).decode("utf-8")
    return [line.split("#", 1)[0].strip() for line in text.splitlines() if line.split("#", 1)[0].strip()]


def write(tree: Tree, files: list[str], out: Path) -> None:
    with tarfile.open(out, "w") as tar:
        for path in files:
            data = tree.read(path)
            info = tarfile.TarInfo(path)
            info.size, info.mode, info.mtime = len(data), 0o644, int(time.time())
            tar.addfile(info, io.BytesIO(data))


def check(tree: Tree, archive: Path) -> list[str]:
    """The files the archive lacks: the closure of its own test files, less what it carries."""
    with tarfile.open(archive) as tar:
        names = {m.name for m in tar.getmembers() if m.isfile()}
    tests = sorted(n for n in names if n.startswith("tests/") and posixpath.basename(n).startswith("test_"))
    if not tests:
        return ["the archive holds no tests/test_*.py file"]
    return [f for f in closure(tree, tests) if f not in names]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path, help="write the archive here")
    g.add_argument("--check", type=Path, metavar="ARCHIVE", help="fail if ARCHIVE lacks a file its tests reach")
    ap.add_argument("--rev", default=None, help="read the tree at this commit instead of the working tree")
    ap.add_argument("tests", nargs="*", help=f"test files (default: {LIST})")
    args = ap.parse_args(argv)
    tree = Tree(args.rev)
    if args.check:
        missing = check(tree, args.check)
        for path in missing:
            print(f"pack_card_tests --check: {args.check} lacks {path}")
        if missing:
            return 1
        print(f"pack_card_tests --check: {args.check} carries every file its tests reach")
        return 0
    files = closure(tree, args.tests or listed_tests(tree))
    write(tree, files, args.out)
    size = sum(len(tree.read(p)) for p in files)
    print(f"pack_card_tests: {len(files)} files, {size} bytes -> {args.out}")
    for path in files:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
