"""No woof hex tool reads Noah-MP v5 sources.

THE BREAKAGE THIS PREVENTS (hex 0.7.7 referee kit review, 12 Dec 2026): licences.md says Noah-MP v5 (MPAS
physics_noahmp, UCAR terms) is not read, yet three tools opened files there: the licence stub generator
(tools/native_physics_reference/backend/make_licence_stubs.py read every Fortran file under physics_noahmp for its
module and routine interfaces), the referee inventory (oracle/derived.py read NoahmpIOVarType.F90 and
NoahmpIOVarInitMod.F90) and the oracle manifest (oracle/prepare_build.py hashed those two files).  The generator is
gone and the manifest refuses by name; the inventory is now derived from MPAS's own Registry and driver use sites
(0.7.8; tests/test_noahmp_inventory_from_mpas.py).  This test fails if any tools/**/*.py names a file inside
physics_noahmp, and runs the inventory on a tree whose physics_noahmp files would record any open.

The user's own opt-in build stays: ``woof hex physics-resources build --licence-opt-in ucar-noahmp`` compiles the
user's MPAS checkout on the user's machine.  Its sites are named below by function (OPT_IN_SITES); each of them
runs only when noahmp is not stubbed.  Nothing of Noah-MP v5 is shipped: no publish or include list names a
physics_noahmp path, and no shipped file lies inside physics_noahmp or is a generated NoahmpIO wrapper.
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
NPR = TOOLS / "native_physics_reference"


def _literals(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
                docstrings.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.value


#: The user's opt-in build (--licence-opt-in ucar-noahmp): (file, function) pairs that name physics_noahmp paths
#: so the compiler builds the user's own checkout.  Every one runs only when noahmp is not stubbed.
OPT_IN_SITES = {
    ("tools/native_physics_reference/backend/build.py", "main"),
    ("tools/native_physics_reference/backend/rrfs/sources.py", "physics_sources"),
    ("tools/native_physics_reference/backend/noahmp_io.py", "generate_noahmp_io"),
    ("tools/native_physics_reference/backend/rrfs/noahmp_io.py", "generate_noahmp_io"),
}


def _sites(path: Path):
    """(enclosing function name or '', string literal) for every non-docstring literal."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
                docstrings.add(id(first.value))

    def walk(node, function):
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
            if isinstance(child, ast.Constant) and isinstance(child.value, str) and id(child) not in docstrings:
                yield function, child.value
            yield from walk(child, name)
    yield from walk(tree, "")


def test_no_tool_names_a_file_inside_physics_noahmp():
    offenders, seen = [], set()
    for path in sorted(TOOLS.rglob("*.py")):
        if "/target/" in path.as_posix() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        for function, text in _sites(path):
            # A group name ("physics_noahmp/") or the directory to leave out is not a read; a path into it is.
            head, sep, tail = text.partition("physics_noahmp/")
            if sep and tail.strip():
                if (relative, function) in OPT_IN_SITES:
                    seen.add((relative, function))
                else:
                    offenders.append(f"{relative} ({function or 'module'}): {text[:80]!r}")
    assert offenders == [], offenders
    assert seen == OPT_IN_SITES, f"an opt-in site no longer names Noah-MP paths; drop it here: {OPT_IN_SITES - seen}"


def test_no_publish_or_include_list_names_a_noahmp_path():
    offenders = []
    for path in sorted(TOOLS.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"))
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if any(n in ("include", "includes", "publish", "published", "PUBLISH", "INCLUDE") for n in names):
                for leaf in ast.walk(node.value):
                    if isinstance(leaf, ast.Constant) and isinstance(leaf.value, str) and (
                            "physics_noahmp" in leaf.value or "NoahmpTable" in leaf.value):
                        offenders.append(f"{path.relative_to(ROOT)}: {leaf.value!r}")
    assert offenders == [], offenders


def test_nothing_shipped_is_a_noahmp_file_or_a_generated_noahmp_io_wrapper():
    shipped = [p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
               and "/target/" not in p.as_posix() and ".git" not in p.parts]
    inside = [str(p.relative_to(ROOT)) for p in shipped if "physics_noahmp" in p.relative_to(ROOT).parts]
    wrappers = [str(p.relative_to(ROOT)) for p in shipped
                if p.name.lower().startswith("native_noahmp_io") or p.name == "NoahmpTable.TBL"
                or p.name.startswith("NoahmpIOVar")]
    assert inside == [] and wrappers == [], (inside, wrappers)


def _load(name: str, path: Path):
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(path.parent))


@pytest.fixture
def noahmp_tree(tmp_path):
    held = tmp_path / "src/core_atmosphere/physics/physics_noahmp/drivers/mpas"
    held.mkdir(parents=True)
    for name in ("NoahmpIOVarType.F90", "NoahmpIOVarInitMod.F90", "NoahmpDriverMainMod.F90"):
        (held / name).write_text("module sentinel\nend module sentinel\n")
    opened = []

    def hook(event, args):
        if event == "open" and args and "physics_noahmp" in str(args[0]):
            opened.append(str(args[0]))
    sys.addaudithook(hook)   # audit hooks stay for the process; this one only records into its own list
    yield tmp_path, opened


def test_the_stub_generator_is_gone():
    """make_licence_stubs.py read Noah-MP's sources; 0.7.7 removes it (the stubs are clean-room, from MPAS's BSD
    driver files)."""
    assert not (NPR / "backend/make_licence_stubs.py").exists()


def test_the_referee_inventory_is_derived_without_opening_noahmp(noahmp_tree):
    """The inventory comes from MPAS's Registry and driver use sites (0.7.8); physics_noahmp is never opened."""
    root, opened = noahmp_tree
    physics = root / "src/core_atmosphere/physics"
    (root / "src/core_atmosphere/Registry.xml").write_text(
        '<registry><var name="acsnom" type="real" dimensions="nCells Time"/></registry>\n')
    (physics / "mpas_atmphys_vars.F").write_text(" module mpas_atmphys_vars\n end module mpas_atmphys_vars\n")
    (physics / "mpas_atmphys_manager.F").write_text(" module mpas_atmphys_manager\n end module mpas_atmphys_manager\n")
    (physics / "mpas_atmphys_lsm_noahmpinit.F").write_text(" module init\n end module init\n")
    (physics / "mpas_atmphys_lsm_noahmpfinalize.F").write_text(" module finalize\n end module finalize\n")
    (physics / "mpas_atmphys_driver_lsm_noahmp.F").write_text(
        " module driver\n contains\n subroutine s(diag,its,ite)\n integer,intent(in):: its,ite\n integer:: i\n"
        " real(kind=RKIND),dimension(:),pointer:: acsnom\n call mpas_pool_get_array(diag,'acsnom',acsnom)\n"
        " do i = its,ite\n    mpas_noahmp%acsnom(i) = acsnom(i)\n enddo\n end subroutine s\n end module driver\n")
    derived = _load("derived_under_test", NPR / "oracle/derived.py")
    (component,) = derived.noahmp_components(root, "NoahmpIO", "NoahmpIO", "inout")
    assert (component["actual"], component["cell_axis"]) == ("NoahmpIO%acsnom", 1)
    assert opened == []
