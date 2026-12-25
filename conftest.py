"""Repository-root conftest: arm the pre-commit line-ending hook.

WHY THIS FILE EXISTS.  ``tools/git_hooks/pre_commit_line_endings.py``
refuses a commit that would give an authored file a carriage return, and
it stopped nothing at all, because arming it meant reading an
``--install`` flag documented only inside its own docstring and nothing
in the repository ran it.  Measured on 2026-08-29: ``.git/hooks/pre-commit``
did not exist in this clone, no ``core.hooksPath`` was set, no
``.pre-commit-config.yaml``, and the two incidents the hook was written
for were both committed straight through it --
``tests/test_offline_child.py`` rewritten to CRLF across all 673 lines
with a real 79-line addition buried inside the whole-file diff (repaired
by 39ef138c5), and
``tools/rustwx/crates/rw-mpas/src/bin/fp32_floor_probe.rs`` born with 525
carriage returns (repaired by abb5ff270).

"Fixed means default" is a project law, so the hook arms itself.  pytest
is the arming point because it is the one command every lane in this
repository runs, and a conftest at the ROOT is loaded for any test under
it -- so a fresh clone is armed by its first test run, with nobody
remembering anything.

It is deliberately quiet on success and it does NOT make itself true:
``tests/test_line_ending_stability.py::test_the_pre_commit_hook_is_armed``
asks the filesystem separately and fails if this did not take.  A hook
that is quietly not there is the exact defect being fixed, so failing to
arm has to be visible rather than absent.
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import warnings

_HOOK = (pathlib.Path(__file__).resolve().parent
         / "tools" / "git_hooks" / "pre_commit_line_endings.py")


def _is_checkout() -> bool:
    """THIS repository's working tree, so its hooks are ours to arm.

    Asked FIRST and answered in silence, because an unpacked sdist
    carries this file and `tools/git_hooks/` with it -- setuptools' sdist
    default file set sweeps every .py under the project root -- and there
    is no repository there to have a pre-commit hook.  Warning in that
    case would put a RuntimeWarning on every `pytest` run of an installed
    source distribution and say nothing true.

    The toplevel comparison is the ownership check: an sdist unpacked
    INSIDE some other project's git repository still answers "yes" to
    ``rev-parse``, and arming there would write a pre-commit hook into a
    git directory we do not own.  Only when the working tree's root IS
    the directory holding this conftest is the hooks directory ours.  A
    linked woof worktree passes (its root carries this file) and arms
    the shared hooks path, which is the intended one-per-clone shape.
    """
    here = pathlib.Path(__file__).resolve().parent
    try:
        toplevel = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=here, capture_output=True, check=True,
        ).stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.CalledProcessError):
        return False
    if not toplevel:
        return False
    try:
        return pathlib.Path(toplevel).resolve().samefile(here)
    except OSError:
        return False


def _arm() -> None:
    if not _HOOK.is_file() or not _is_checkout():
        return  # an sdist, or a tree older than the hook: nothing to arm
    spec = importlib.util.spec_from_file_location("_pre_commit_line_endings",
                                                  _HOOK)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        armed, story = module.ensure_installed()
    except Exception as failure:      # not a checkout, no git, read-only .git
        armed, story = False, "%s: %s" % (type(failure).__name__, failure)
    if not armed:
        warnings.warn(
            "the pre-commit line-ending hook is NOT armed (%s).  Commits "
            "in this clone are not checked for CRLF flips; see "
            "tools/git_hooks/pre_commit_line_endings.py." % story,
            RuntimeWarning, stacklevel=1)


_arm()


# Recast WOOF: a case that fails only because it read an input this tree leaves out is reported as a skip that
# names the input and the rule (tests/_woof_snapshot.py says when, and why nothing else is skipped).  Here at the
# root so the tests/ and tilestream/ suites both see it.
_SNAPSHOT = pathlib.Path(__file__).resolve().parent / "tests" / "_woof_snapshot.py"
_snapshot = None


def _snapshot_module():
    global _snapshot
    if _snapshot is None and _SNAPSHOT.is_file():
        spec = importlib.util.spec_from_file_location("_woof_snapshot", _SNAPSHOT)
        _snapshot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_snapshot)
    return _snapshot


try:
    import pytest
except ImportError:  # imported outside a pytest run
    pytest = None

if pytest is not None:
    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(item, call):
        report = yield
        if report.failed and call.excinfo is not None and _snapshot_module() is not None:
            reason = _snapshot.skip_reason(call.excinfo.value)
            if reason is not None:
                _path, lineno, _name = item.location
                report.outcome = "skipped"
                report.longrepr = (str(item.path), (lineno or 0) + 1, f"Skipped: {reason}")
        return report

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(collector):
        """The same for a test file that imports a left-out module at its top: gpuwm 3.0.18's Stage 1 list names the
        desktop front end's tests, and one of them failing to import ended the whole collection."""
        report = yield
        if report.failed and getattr(report, "call", None) is not None and _snapshot_module() is not None:
            reason = report.call.excinfo is not None and _snapshot.skip_reason(report.call.excinfo.value)
            if reason:
                report.outcome = "skipped"
                report.longrepr = (str(collector.path), 1, f"Skipped: {reason}")
        return report


def _metadata_for_a_checkout_run_from_its_folder() -> None:
    """Give a checkout run from its folder the metadata an install would have.

    THE BREAKAGE: a machine that runs the tree from ``PYTHONPATH`` (the test
    machines since 21 Dec 2026, 08:34Z) has no ``woof`` distribution, so
    every test that reads the installed version, extras or console scripts
    stopped at ``PackageNotFoundError`` before testing anything, while the
    same tree passed on a machine with an editable install.  When no
    ``woof`` distribution is installed, this writes the one the tree's own
    ``pyproject.toml`` declares (name, version, requirements, extras,
    console scripts) into a temporary folder at the end of ``sys.path``,
    for this process only; an installed ``woof`` is left as it is.
    """
    import atexit
    import importlib.metadata
    import shutil
    import sys
    import tempfile
    import tomllib

    try:
        importlib.metadata.distribution("recast-woof")
        return
    except importlib.metadata.PackageNotFoundError:
        pass
    pyproject = pathlib.Path(__file__).resolve().parent / "pyproject.toml"
    if not pyproject.is_file():
        return
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    lines = ["Metadata-Version: 2.4", f"Name: {project['name']}",
             f"Version: {project['version']}"]
    if "requires-python" in project:
        lines.append(f"Requires-Python: {project['requires-python']}")
    lines += [f"Requires-Dist: {line}" for line in project.get("dependencies", ())]
    for extra, requirements in project.get("optional-dependencies", {}).items():
        lines.append(f"Provides-Extra: {extra}")
        for line in requirements:
            requirement, _, marker = line.partition(";")
            marker = (f"({marker.strip()}) and " if marker.strip() else "")
            lines.append(f'Requires-Dist: {requirement.strip()}; {marker}extra == "{extra}"')
    folder = pathlib.Path(tempfile.mkdtemp(prefix="gpuwm-checkout-metadata-"))
    atexit.register(shutil.rmtree, folder, True)
    info = folder / f"{project['name']}-{project['version']}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")
    groups = {"console_scripts": project.get("scripts", {}),
              **project.get("entry-points", {})}
    (info / "entry_points.txt").write_text("".join(
        f"[{group}]\n" + "".join(f"{name} = {target}\n" for name, target in rows.items()) + "\n"
        for group, rows in groups.items() if rows), encoding="utf-8")
    sys.path.append(str(folder))
    importlib.invalidate_caches()


_metadata_for_a_checkout_run_from_its_folder()
