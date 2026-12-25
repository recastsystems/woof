"""Every page a reader is sent to ships in the source distribution, and the sdist builds the same wheel.

Measured on the 3.0.8 candidate's sdist (built from 0fceed500e): it carried neither CHANGELOG.md, which the
README links, nor 27 more pages the README, the CHANGELOG and the package's own text name -- among them the
NetCDF format contract that ``woof doctor`` and ``woof adapt`` cite (docs/intermediate-format.md) and the pages
the ``--storm-nests`` and ``--smoke-radiation`` help lines send a user to.  tests/test_sdist_carries_named_docs.py
reads only the newest CHANGELOG section and the README's relative links, and the README's links are absolute
links to the public repository at the release tag, so it read none of the README's.

This walk starts from the following sources:

* the README: every link into the public repository at a tag (which must be this release's tag) and every
  relative link;
* the GFS v17 and adjoint guides: relative links, including their local evidence files;
* the CHANGELOG, every section: ``docs/...`` paths and links;
* the text the shipped Python can show: every string literal that is not a docstring (a refusal, a help line,
  a doctor finding, a registry row) naming a ``docs/...md`` page;
* every shipped page those sources send a reader to, and every shipped page those pages name in turn: their plain
  ``docs/...md`` references.  Measured on the 3.0.8 candidate: docs/adjoint.md, which the CHANGELOG names, sends
  its reader to docs/adjoint-five-tests.md and docs/adjoint-linear-window.md in plain text, and the sdist carried
  neither; the walk above read only the CHANGELOG, the README and the code, so it never saw them.

Each named page must be in the file list setuptools builds with MANIFEST.in applied, or be one of the pages in
``NOT_SHIPPED``, each of which is checked against the reason it gives.  The last test asks that every file the
wheel's build collects from the tree is also in that file list, which is what makes the wheel built from the
sdist the same wheel, file for file, as the one built from the tree.
"""

from __future__ import annotations

import ast
import posixpath
import re
import tomllib
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "pyproject.toml"

DOC_PATH = re.compile(r"(?<![\w/.-])(docs/[A-Za-z0-9_./-]+\.md)\b")
TAG_LINK = re.compile(r"github\.com/recastsystems/arwen/blob/(v[0-9][^/\s]*)/([^)#\s\"'`>]+)")
#: Recast WOOF's public repository.  WOOF's README links its pages there at this release's tag: it is also the text of
#: the PyPI page, where a relative link leads to a page that does not exist (seven did on 1.2.11's).
WOOF_TAG_LINK = re.compile(r"github\.com/recastsystems/woof/(?:blob|tree)/(v[0-9][^/\s]*)/([^)#\s\"'`>]+)")
RELATIVE_LINK = re.compile(r"\]\((?!https?://|#|mailto:)([^)#\s]+)")
#: A page path written right after another package's name is that package's page (woof.ad.torch's table names
#: woof hex's own guide), not this sdist's.
OTHER_PACKAGE = re.compile(r"(?:woof hex|hex|woof global|gpuwm-global|woof-nam)'s $")
#: The words the packet's attribution scan refuses in a built asset.  Assembled from pieces, so this file, which
#: the public tree carries, does not itself spell them.
ATTRIBUTION = re.compile("|".join(("cl" "aude", "anth" "ropic", "cop" "ilot", "chat" "gpt", "open" "ai")),
                         re.IGNORECASE)

#: Named pages that do not ship in the sdist, and why.  Each reason is one of five, and a test checks it:
#: "attribution" (the page's own text carries words the packet's attribution scan refuses in a built asset; a
#: reader reaches it on the public repository), "draft" (a draft of an outward text, worked on in the repository,
#: where the claim-backing gate and the resolved-scale receipt read it; a PyPI asset is permanent, so MANIFEST.in
#: excludes it, and RELEASE-EXCLUDE.txt keeps it off the public repository, where an unsent announcement was
#: readable at v3.0.19), "removed" (the page is gone from the tree; only an older
#: CHANGELOG section names it, and the public export unlinks a missing page), "private" (RELEASE-EXCLUDE.txt
#: keeps the page out of the public tree; only a verification harness or a repository-only gate names it,
#: never a refusal, a help line or a finding), "internal" (the page is a working record of a port: it names
#: people, machines and folders outside the repository, so the public export drops it whole and the packet's
#: private-name scan refuses an sdist that carries it; no front page names it, and the shipped files that still
#: do are exactly INTERNAL_CITERS, so no new text starts sending a reader there).
#: Recast WOOF: its README and CHANGELOG are its own, so the engine's "removed" rows (pages only the engine's older
#: CHANGELOG sections name) and its "attribution" row for the MCP server page (WOOF's tree does not carry it and
#: nothing names it) are not WOOF's to declare.  A fifth reason is WOOF's: "woof-excluded", a page the assembly's
#: WOOF-EXCLUDE.txt drops from WOOF's tree, so it is absent here, and only a PRIVATE_CITERS file names it.
NOT_SHIPPED: dict[str, str] = {
    "docs/TEMPO-PORT.md": "internal",
    "docs/public/ANNOUNCEMENT-DRAFT.md": "private",
    "docs/internal/plans/2026-07-16-gpuwm-phase5.md": "private",
    "docs/internal/specs/2026-07-16-phase5-nesting-architecture.md": "private",
    "docs/internal/specs/2026-07-13-gpuwm-design.md": "private",
    "docs/internal/specs/P6-LES-DECISIONS-RATIFIED-2026-08-05.md": "private",
}

#: Plain references, in pages that shipped before 3.0.8, to pages the sdist has never carried: (page named, page
#: naming it), as the page walk first read them on the 3.0.8 candidate.  Every citing line predates 3.0.7's cut
#: (git blame, 26 Nov 2026); the private ones are release-excluded working records.  The list only shrinks: a gap
#: not on it fails the walk, and an entry whose gap is gone fails until it is removed here.
OLDER_PAGE_GAPS: frozenset[tuple[str, str]] = frozenset({
    ("docs/PROVENANCE-clean-snicar-layers.md", "docs/SNOW-PAPERS.md"),
    ("docs/dev/decode-vendor-design.md", "docs/manual/06-pipeline.md"),
    ("docs/dev/decode-vendor-design.md", "docs/native-mapped-source-authoring.md"),
    ("docs/native-20crv3-source-adapter-spec.md", "docs/public/DATA.md"),
    ("docs/ruc-mosaic-and-clm-lake.md", "docs/public/CONFIGURATION.md"),
    ("docs/internal/receipts/les/nested-les-scored-2026-08-02.md", "docs/public/LES.md"),
    ("docs/internal/receipts/les/p2-nz-tier-2026-08-04/P2-DEVICE-ACCEPTANCE.md", "docs/public/LES.md"),
    ("docs/internal/specs/2026-08-04-p2-nz-tier-acceptance.md", "docs/public/LES.md"),
    ("docs/internal/specs/P6-LES-DECISIONS-RATIFIED-2026-08-05.md", "docs/les/ATTEMPT1-EXPECTATIONS.md"),
    ("docs/internal/specs/P6-LES-DECISIONS-RATIFIED-2026-08-05.md", "docs/les/ATTEMPT1-INGEST-FINDING.md"),
})


def _older(path: str, where: str) -> bool:
    return (path, where.split(":")[0]) in OLDER_PAGE_GAPS

#: The shipped files that name an "internal" page.  tools/build_registry.py's TEMPO row carries the page as its
#: "record"; the row's bytes are part of the registry's identity, which prepared runs and the registry history
#: hold, so the pointer is not rewritten inside a release.
INTERNAL_CITERS: dict[str, frozenset[str]] = {
    "docs/TEMPO-PORT.md": frozenset({"tools/build_registry.py"}),
}

#: The only files that may name a "private" page: verification harnesses that print their provenance, and the
#: repository-only gate that reads the internal specification beside the announcement draft.
PRIVATE_CITERS = frozenset({
    "woof/verify/nest_gates.py",
    "woof/verify/cases/les_tornado_dodgecity_20160524.py",
    "woof/verify/cases/les_tornado_mayfield_20211210.py",
    "tools/report_resolved_scale_disclaimer.py",
})


def _require_source_tree() -> None:
    if not (PYPROJECT.is_file() and (REPO_ROOT / "MANIFEST.in").is_file() and (REPO_ROOT / "README.md").is_file()):
        pytest.skip("the sdist reference walk needs the source tree")


def _version() -> str:
    with PYPROJECT.open("rb") as stream:
        return tomllib.load(stream)["project"]["version"]


def _readme_refs() -> list[tuple[str, str]]:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    refs = [(path, f"README.md (tag link at {tag})")
            for tag, path in TAG_LINK.findall(text) + WOOF_TAG_LINK.findall(text)]
    refs += [(path, "README.md (relative link)") for path in RELATIVE_LINK.findall(text)]
    return refs


RELEASE_GUIDES = ("docs/gfs-v17.md", "docs/adjoint.md")


def _guide_refs() -> list[tuple[str, str]]:
    refs = []
    for name in RELEASE_GUIDES:
        text = (REPO_ROOT / name).read_text(encoding="utf-8")
        refs.append((name, "release guide"))
        for link in RELATIVE_LINK.findall(text):
            target = posixpath.normpath(posixpath.join(posixpath.dirname(name), link))
            refs.append((target, name))
        refs.extend((path, name) for _tag, path in TAG_LINK.findall(text))
    return refs


def _changelog_sections() -> list[tuple[int, str]]:
    """``(first line number, text)`` of each section, newest first."""

    lines = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8").splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")] + [len(lines)]
    return [(starts[k] + 1, "".join(lines[starts[k]:starts[k + 1]])) for k in range(len(starts) - 1)]


def _changelog_refs() -> list[tuple[str, str, bool]]:
    """``(path, where, newest)`` for every page any CHANGELOG section names."""

    refs = []
    for index, (first, section) in enumerate(_changelog_sections()):
        for offset, line in enumerate(section.splitlines()):
            found = DOC_PATH.findall(line) + [path for _tag, path in TAG_LINK.findall(line)]
            found += RELATIVE_LINK.findall(line)
            refs += [(path, f"CHANGELOG.md:{first + offset}", index == 0) for path in found]
    return refs


def _docstring_nodes(tree: ast.AST) -> set[int]:
    nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                nodes.add(id(first.value))
    return nodes


#: Recast WOOF folds gpuwm-hex's package as woof/hex and its docs/ folder as components/hex/docs, so a page the
#: folded hex code or one of hex's own pages names as ``docs/<page>.md`` is hex's page at
#: components/hex/docs/<page>.md when that page exists.
HEX_PACKAGE = "woof/hex/"
HEX_DOCS = "components/hex/docs/"


def _page_for(citer: str, path: str) -> str:
    if citer.startswith((HEX_PACKAGE, HEX_DOCS)):
        folded = HEX_DOCS + path[len("docs/"):]
        if (REPO_ROOT / folded).is_file():
            return folded
    return path


def _shipped(path: str, listed: set[str]) -> bool:
    """A page is shipped when the sdist lists it; a link to a folder (``licenses/``) when it lists a file in it."""

    if path.endswith("/"):
        return any(name.startswith(path) for name in listed)
    return path in listed


def _code_refs(listed: set[str]) -> list[tuple[str, str]]:
    refs = []
    for name in sorted(listed):
        if not name.endswith(".py"):
            continue
        source = (REPO_ROOT / name).read_text(encoding="utf-8", errors="replace")
        if "docs/" not in source:
            continue
        with warnings.catch_warnings():   # a shipped file's own escape-sequence warnings are not this test's
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source, filename=name)
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                refs += [(_page_for(name, path), f"{name}:{node.lineno}") for path in DOC_PATH.findall(node.value)]
    return refs


def _page_refs(listed: set[str], named: set[str]) -> list[tuple[str, str]]:
    """``(path, where)`` for every plain ``docs/...md`` reference in a shipped page a reader is sent to.

    Starts from the shipped pages in ``named`` (what the README, the CHANGELOG and the code name) and follows the
    references of every shipped page it reaches, so a page two steps from the README is read too."""

    refs = []
    todo = sorted(path for path in named if path.endswith(".md") and path in listed)
    seen: set[str] = set()
    while todo:
        page = todo.pop()
        if page in seen:
            continue
        seen.add(page)
        for number, line in enumerate((REPO_ROOT / page).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for match in DOC_PATH.finditer(line):
                if OTHER_PACKAGE.search(line[:match.start()]):
                    continue
                path = _page_for(page, match.group(1))
                refs.append((path, f"{page}:{number}"))
                if path in listed and path not in seen:
                    todo.append(path)
    return refs


def _sdist_listing(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """The sdist's file list: MANIFEST.in over setuptools' defaults, plus the readme and the declared licence
    files, which the build adds from ``[project]`` (the README links LICENSE and NOTICE)."""

    from tests.test_sdist_carries_no_tests import _sdist_files

    with PYPROJECT.open("rb") as stream:
        project = tomllib.load(stream)["project"]
    extra = {project["readme"]}
    for pattern in project.get("license-files", []):
        extra |= {path.relative_to(REPO_ROOT).as_posix() for path in REPO_ROOT.glob(pattern) if path.is_file()}
    return _sdist_files(monkeypatch) | extra


def _released_away(path: str) -> bool:
    import importlib.util

    spec = importlib.util.spec_from_file_location("_release_exclusions", REPO_ROOT / "tools" / "release_exclusions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.matches(path, module.read_exclusions(REPO_ROOT)) is not None


def test_the_readme_links_this_release() -> None:
    _require_source_tree()
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    tags = {tag for tag, _path in TAG_LINK.findall(text) + WOOF_TAG_LINK.findall(text)}
    assert tags <= {"v" + _version()}, f"the README links the public repository at {sorted(tags)}, not v{_version()}"
    assert WOOF_TAG_LINK.findall(text), "the README links no page of this release; the walk below would read none"
    relative = RELATIVE_LINK.findall(text)
    assert not relative, f"these README links lead nowhere on the PyPI page, which shows the same text: {relative}"


def test_every_page_a_reader_is_sent_to_ships_in_the_sdist(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_source_tree()
    listed = _sdist_listing(monkeypatch)
    refs = _readme_refs() + _guide_refs()
    refs += [(path, where) for path, where, _newest in _changelog_refs()]
    refs += _code_refs(listed)
    pages = _page_refs(listed, {path for path, _where in refs})
    assert len(pages) > 50, f"the page walk found only {len(pages)} references; it is not reading the pages"
    gaps = {(path, where.split(":")[0]) for path, where in pages if path not in listed}
    gone = sorted(OLDER_PAGE_GAPS - gaps)
    assert not gone, f"older gaps no longer found (drop them from OLDER_PAGE_GAPS): {gone}"
    refs += [(path, where) for path, where in pages if not _older(path, where)]
    assert len(refs) > 100, f"the walk found only {len(refs)} references; it is not reading what it claims to"
    absent = sorted({(path, where) for path, where in refs
                     if not _shipped(path, listed) and path not in NOT_SHIPPED})
    assert not absent, (
        f"{len(absent)} reference(s) to pages the sdist lacks (add them to MANIFEST.in, or fix the text):\n  "
        + "\n  ".join(f"{path}  <- {where}" for path, where in absent[:60]))
    # README.md and LICENSE ride along through setuptools' own defaults; the walk must see them shipped.
    assert {"README.md", "LICENSE", "CHANGELOG.md", "docs/adjoint.md", "docs/ad-torch.md"} <= listed


def test_no_changelog_link_points_at_a_page_that_is_gone() -> None:
    """A link is a promise that the page is there.  The 3.0.8 candidate's CHANGELOG linked two pages removed from
    the tree (a nowcast quick start and a page setting the system beside another forecast system) from its 2.x
    history; a plain mention of a removed page in an older section is history, a link is a dead end."""

    _require_source_tree()
    dead = []
    for number, line in enumerate((REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8").splitlines(), 1):
        targets = RELATIVE_LINK.findall(line) + [path for _tag, path in TAG_LINK.findall(line)]
        dead += [f"CHANGELOG.md:{number}: {target}" for target in targets if not (REPO_ROOT / target).exists()]
    assert not dead, "links to pages that are not in the tree:\n  " + "\n  ".join(dead)


def test_each_page_left_out_is_left_out_for_its_stated_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_source_tree()
    listed = _sdist_listing(monkeypatch)
    readme = {path for path, _where in _readme_refs()}
    changelog = _changelog_refs()
    code = _code_refs(listed)
    named = readme | {path for path, _w, _n in changelog} | {path for path, _w in code}
    pages = [(path, where) for path, where in _page_refs(listed, named)
             if not _older(path, where) and not where.startswith("CHANGELOG.md:")]
    named |= {path for path, _w in pages}
    wrong = []
    for path, reason in sorted(NOT_SHIPPED.items()):
        if path not in named:
            wrong.append(f"{path}: nothing names it any more; drop it from NOT_SHIPPED")
        if path in listed:
            wrong.append(f"{path}: the sdist carries it; drop it from NOT_SHIPPED")
        page = REPO_ROOT / path
        if reason == "attribution":
            if not (page.is_file() and ATTRIBUTION.search(page.read_text(encoding="utf-8", errors="replace"))):
                wrong.append(f"{path}: carries no attribution words; ship it")
        elif reason == "draft":
            if not (REPO_ROOT / "RELEASE-EXCLUDE.txt").is_file():
                # A public snapshot: the export kept the draft out, so it must be absent.
                if page.exists():
                    wrong.append(f"{path}: an unsent draft is in this public tree")
                continue
            if not page.is_file():
                wrong.append(f"{path}: a draft is gone from the tree; drop it from NOT_SHIPPED")
            if f"exclude {path}" not in (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
                wrong.append(f"{path}: MANIFEST.in does not exclude the draft")
            if not _released_away(path):
                wrong.append(f"{path}: RELEASE-EXCLUDE.txt does not keep the draft off the public repository")
        elif reason == "removed":
            if page.exists():
                wrong.append(f"{path}: is in the tree; ship it")
            live = [w for p, w, newest in changelog if p == path and newest]
            live += [w for p, w in code if p == path] + (["README.md"] if path in readme else [])
            live += [w for p, w in pages if p == path]
            if live:
                wrong.append(f"{path}: a removed page is named by live text: {live}")
        elif reason == "internal":
            front = [w for p, w, newest in changelog if p == path and newest] + (["README.md"] if path in readme else [])
            front += [w for p, w in pages if p == path]
            if front:
                wrong.append(f"{path}: an internal page is named by a front page: {front}")
            citers = frozenset(w.split(":")[0] for p, w in code if p == path)
            if citers != INTERNAL_CITERS.get(path, frozenset()):
                wrong.append(f"{path}: named by {sorted(citers)}, declared {sorted(INTERNAL_CITERS.get(path, ()))}")
        elif reason == "private":
            if not (REPO_ROOT / "RELEASE-EXCLUDE.txt").is_file():
                # A public snapshot: the export already kept the page out, so it must be absent.
                if page.exists():
                    wrong.append(f"{path}: a private page is in this public tree")
            elif not _released_away(path):
                wrong.append(f"{path}: RELEASE-EXCLUDE.txt does not keep it out of the public tree")
            citers = sorted({w.split(":")[0] for p, w in code if p == path} - PRIVATE_CITERS)
            others = [w for p, w, _n in changelog if p == path] + (["README.md"] if path in readme else [])
            others += [w for p, w in pages if p == path]
            if citers or others:
                wrong.append(f"{path}: a private page is named by text a user reads: {citers + others}")
        elif reason == "woof-excluded":
            if page.exists():
                wrong.append(f"{path}: is in WOOF's tree; ship it or drop it in WOOF-EXCLUDE.txt")
            citers = sorted({w.split(":")[0] for p, w in code if p == path} - PRIVATE_CITERS)
            others = [w for p, w, _n in changelog if p == path] + (["README.md"] if path in readme else [])
            if citers or others:
                wrong.append(f"{path}: a page WOOF leaves out is named by text a user reads: {citers + others}")
        else:
            wrong.append(f"{path}: unknown reason {reason!r}")
    assert not wrong, "\n".join(wrong)


def test_the_sdist_carries_every_file_the_wheel_collects(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wheel built from the sdist is the wheel built from the tree, file for file.

    The cut builds the pure wheel FROM the sdist (``python -m build``) and the platform wheels from the tree
    (``python -m build --wheel``).  A module or package-data file the tree's build collects but the sdist lacks
    is in one and not the other; a prune one level too wide in MANIFEST.in is the way that happens.
    """

    _require_source_tree()
    listed = _sdist_listing(monkeypatch)
    import runpy

    import setuptools
    from setuptools.config import expand

    # The wheel's own build_py: setup.py's class, which drops development modules and release-excluded files.
    captured: dict = {}
    with monkeypatch.context() as patch:
        patch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))
        runpy.run_path(str(REPO_ROOT / "setup.py"), run_name="setup_under_test")
    build_py = captured["cmdclass"]["build_py"]

    with PYPROJECT.open("rb") as stream:
        config = tomllib.load(stream)["tool"]["setuptools"]
    find = config["packages"]["find"]
    distribution = setuptools.dist.Distribution({
        "name": "woof",
        "packages": expand.find_packages(include=find.get("include", ["*"]), exclude=find.get("exclude", []),
                                         root_dir=str(REPO_ROOT)),
        "package_data": config["package-data"],
        "exclude_package_data": config.get("exclude-package-data", {}),
    })
    distribution.script_name = "setup.py"   # find_package_modules leaves the setup script out by this name
    command = build_py(distribution)
    command.finalize_options()
    monkeypatch.chdir(REPO_ROOT)
    collected = set()
    for package in distribution.packages:
        directory = package.replace(".", "/")
        collected |= {Path(filename).as_posix() for _p, _m, filename in command.find_package_modules(package, directory)}
    for _package, src_dir, _build_dir, filenames in command.get_data_files_without_manifest():
        collected |= {Path(src_dir, name).as_posix() for name in filenames}
    # The staged bridges are the platform wheel's payload and are pruned from every sdist on purpose
    # (tests/test_sdist_excludes_staged_bridges.py); nothing else may differ.
    collected = {name for name in collected if not name.startswith("woof/libexec/bridges/")}
    assert len(collected) > 1000, f"the wheel's build collected only {len(collected)} files from the tree"
    missing = sorted(collected - listed)
    assert not missing, (
        f"{len(missing)} file(s) the wheel collects from the tree are not in the sdist, so the wheel built from "
        "the sdist lacks them:\n  " + "\n  ".join(missing[:30]))
