"""The route inventory is regenerable, and it cannot miss a route.

An inventory that silently drops a construction path would let the FTZ
receipt claim coverage it does not have, so the injection test below plants
one site of each of four kinds in a throwaway checkout and requires all four
back, the option tuple each one passes included.  A hand-maintained list
would pass the regeneration half and fail this one.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.ftz_receipt import route_inventory as ri  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "tools" / "ftz_receipt" / "receipt" / "route_inventory.json"


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(root), check=True,
                   capture_output=True, text=True)


def test_committed_inventory_regenerates_byte_identically():
    assert COMMITTED.exists(), f"{COMMITTED} is not committed"
    regenerated = ri.render(ri.build_inventory(ROOT))
    assert regenerated == COMMITTED.read_text(encoding="utf-8"), (
        "route_inventory.json drifted from the tree; regenerate with "
        "python -m tools.ftz_receipt.route_inventory")


def test_every_record_carries_file_symbol_constructor_and_options():
    document = json.loads(COMMITTED.read_text(encoding="utf-8"))
    assert document["schema"] == ri.SCHEMA_ID
    assert document["sites"], "inventory is empty"
    keys = [site["site"] for site in document["sites"]]
    assert len(keys) == len(set(keys)), "two records share one site key"
    by_file: dict[str, dict[str, int]] = {}
    for site in document["sites"]:
        assert (ROOT / site["file"]).exists(), site["file"]
        # Pinned by symbol: no coordinate that an edit elsewhere can move.
        assert "line" not in site and "column" not in site, site["site"]
        assert site["site"] == ri.site_id(site["file"], site["qualname"],
                                          site["ordinal"])
        assert len(site["call_sha256"]) == 64
        assert site["constructor_kind"] in set(
            ri.CONSTRUCTOR_KINDS.values())
        assert isinstance(site["takes_caller_options"], bool)
        if site["takes_caller_options"]:
            # Either a literal tuple, or the expression text that produced it.
            assert site["options"] is not None or (
                site["options_expression"] is not None
                or not site["options_argument_present"])
        else:
            assert site["options"] is None
        if site["file"] not in by_file:
            by_file[site["file"]] = ri.site_lines(
                site["file"],
                (ROOT / site["file"]).read_text(encoding="utf-8"))
        line = by_file[site["file"]][site["site"]]
        text = (ROOT / site["file"]).read_text(
            encoding="utf-8").splitlines()[line - 1].strip()
        assert text == site["text"], f"{site['site']} changed"


SCOPES = '''\
import cupy as cp

TOP = cp.RawModule(code="",
                   options=("--ftz=false",))


def outer(module=cp.RawModule(code="", options=("-std=c++17",))):
    def inner():
        return cp.RawKernel("", "k", options=("--fmad=false",))
    first = cp.RawModule(code="", options=())
    second = cp.RawModule(code="", options=())
    return inner, first, second


class Loader:
    def build(self):
        return cp.ElementwiseKernel("T x", "T y", "y = x", "copy")
'''


def test_sites_are_keyed_by_qualified_name_and_ordinal():
    """Python's own scoping: a default argument runs in the module body."""
    sites = ri.scan_source("pkg/scopes.py", SCOPES)
    assert [(site["site"], site["enclosing"]) for site in sites] == [
        ("pkg/scopes.py::<module>#0", None),
        ("pkg/scopes.py::<module>#1", None),
        ("pkg/scopes.py::Loader.build#0", "build"),
        ("pkg/scopes.py::outer#0", "outer"),
        ("pkg/scopes.py::outer#1", "outer"),
        ("pkg/scopes.py::outer.<locals>.inner#0", "inner"),
    ]
    assert ri.site_lines("pkg/scopes.py", SCOPES) == {
        "pkg/scopes.py::<module>#0": 3,
        "pkg/scopes.py::<module>#1": 7,
        "pkg/scopes.py::outer.<locals>.inner#0": 9,
        "pkg/scopes.py::outer#0": 10,
        "pkg/scopes.py::outer#1": 11,
        "pkg/scopes.py::Loader.build#0": 17,
    }
    # The same two-line call indented into another block hashes the same;
    # one more space inside it does not.
    top = ('TOP = cp.RawModule(code="",\n'
           '                   options=("--ftz=false",))')
    assert top in SCOPES
    nested = SCOPES.replace(top, "if True:\n" + textwrap.indent(top, "    "))
    reformatted = SCOPES.replace(top, top.replace("code=", "code= "))
    assert len({SCOPES, nested, reformatted}) == 3
    assert ri.scan_source("pkg/scopes.py", nested)[0]["call_sha256"] == (
        sites[0]["call_sha256"])
    assert ri.scan_source("pkg/scopes.py", reformatted)[0][
        "call_sha256"] != sites[0]["call_sha256"]


def test_locate_finds_a_committed_site_where_it_sits_today():
    document = json.loads(COMMITTED.read_text(encoding="utf-8"))
    site = document["sites"][0]
    line = ri.locate(site, ROOT)
    text = (ROOT / site["file"]).read_text(encoding="utf-8").splitlines()
    assert text[line - 1].strip() == site["text"]


def test_option_tuples_are_not_one_global_string():
    """The receipt's per-route claims rest on the tuples differing."""
    document = json.loads(COMMITTED.read_text(encoding="utf-8"))
    distinct = {json.dumps(t)
                for t in document["distinct_literal_option_tuples"]}
    assert len(distinct) > 1, (
        "a single option tuple across all sites would make the per-route "
        "receipt meaningless")


def test_image_only_load_is_not_a_source_compile():
    assert ri.scan_source("woof/image.py", "cp.RawModule(path=image)") == []
    # Adding source, compiler options, unpacked keywords or a positional
    # argument must put a constructor back in the audited census.
    for call in ('cp.RawModule(path=image, code=source)',
                 'cp.RawModule(path=image, options=options)',
                 'cp.RawModule(path=image, **kwargs)',
                 'cp.RawModule(source, path=image)'):
        assert len(ri.scan_source("woof/image.py", call)) == 1


SYNTHETIC = '''\
import cupy as cp
from cupy.cuda.compiler import compile_using_nvrtc


def make_raw_module():
    return cp.RawModule(code="__global__ void k() {}",
                        options=("-std=c++17", "--ftz=false"))


def make_nvrtc():
    return compile_using_nvrtc("__global__ void k() {}",
                               ("-std=c++17", "-arch=compute_90"))


def make_reduction():
    return cp.ReductionKernel("T x", "int32 y", "x != (T)0 ? 1 : 0",
                              "a | b", "y = a", "0", "synthetic_probe")


def make_elementwise():
    return cp.ElementwiseKernel("T x", "T y", "y = x", "synthetic_column",
                                options=("-fmad=false",))
'''


@pytest.fixture()
def injected_checkout(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "synthetic_routes.py").write_text(
        SYNTHETIC, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    return root


def test_injected_sites_of_all_four_kinds_are_reported(injected_checkout):
    document = ri.build_inventory(injected_checkout)
    kinds = {site["constructor_kind"] for site in document["sites"]}
    assert kinds == {"cupy.RawModule",
                     "cupy.cuda.compiler.compile_using_nvrtc",
                     "cupy.ReductionKernel",
                     "cupy.ElementwiseKernel"}, (
        f"inventory missed a route kind; reported {sorted(kinds)}")
    by_kind = {site["constructor_kind"]: site for site in document["sites"]}
    assert by_kind["cupy.RawModule"]["options"] == [
        "-std=c++17", "--ftz=false"]
    assert by_kind["cupy.cuda.compiler.compile_using_nvrtc"]["options"] == [
        "-std=c++17", "-arch=compute_90"]
    # A reduction that passes no options is recorded as passing none, not as
    # a kind that could not have.
    assert by_kind["cupy.ReductionKernel"]["takes_caller_options"] is True
    assert by_kind["cupy.ReductionKernel"]["options_argument_present"] is False
    assert by_kind["cupy.ReductionKernel"]["options"] is None
    # The tuple a CuPy-generated kernel passes through its options keyword is
    # the site's tuple; the inventory once filed every such site as
    # option-less and lost this one.
    assert by_kind["cupy.ElementwiseKernel"]["options_argument_present"] is True
    assert by_kind["cupy.ElementwiseKernel"]["options"] == ["-fmad=false"]


def test_inventory_reports_a_site_it_would_otherwise_skip(injected_checkout):
    """Control: removing the injected file must drop exactly those sites."""
    before = len(ri.build_inventory(injected_checkout)["sites"])
    (injected_checkout / "pkg" / "synthetic_routes.py").write_text(
        "x = 1\n", encoding="utf-8")
    after = len(ri.build_inventory(injected_checkout)["sites"])
    assert before == 4 and after == 0, (before, after)


def test_release_inventory_does_not_require_excluded_campaign_sources(
    injected_checkout,
):
    root = injected_checkout
    (root / "campaign").mkdir()
    (root / "campaign" / "private_probe.py").write_text(
        SYNTHETIC, encoding="utf-8")
    (root / "RELEASE-EXCLUDE.txt").write_text(
        "# Private campaign files are absent from the public tree.\n"
        "campaign/**\n", encoding="utf-8")
    _git(root, "add", "-A")
    private = ri.build_inventory(root)
    assert len(private["sites"]) == 4
    assert all(site["file"] == "pkg/synthetic_routes.py"
               for site in private["sites"])
    _git(root, "rm", "-f", "--", "campaign/private_probe.py")
    assert ri.build_inventory(root) == private


def test_scan_records_non_literal_option_expressions():
    """A tuple built at run time is recorded as an expression, not dropped."""
    text = ('import cupy as cp\n'
            'def f(options):\n'
            '    return cp.RawModule(code="", options=tuple(options))\n')
    sites = ri.scan_source("scratch.py", text)
    assert len(sites) == 1
    assert sites[0]["options"] is None
    assert sites[0]["options_are_literal"] is False
    assert sites[0]["options_expression"] == "tuple(options)"


# ---- a site is pinned by what it is, not by where it sits -----------------
#
# Breakage (3.0.15, E4): the inventory keyed each site by its line number, so
# an edit that added two lines ABOVE the RawModule site in
# tests/test_nssl2_cccn_gpu.py moved it from line 57 to 59, the regenerated
# inventory differed from the committed one, and Stage 1 went red with no
# compile site changed.  These tests run the tool's own --check on a copy of
# that file in a throwaway checkout.  An edit elsewhere in the file must leave
# the inventory unchanged; a change to a site itself -- its options, its own
# source, a site added or removed -- must still turn the check red.

E4_SITE_FILE = "tests/test_nssl2_cccn_gpu.py"
INVENTORY_REL = Path("tools") / "ftz_receipt" / "receipt" / "route_inventory.json"


def _compile_calls(text: str) -> list[tuple[ast.stmt, ast.Call]]:
    """(top-level statement, call) for every compile call, in source order.

    Found here with ``ast`` directly, not with the tool under test, so the
    edits below are placed by an independent reading of the file.
    """
    found = []
    for top in ast.parse(text).body:
        for node in ast.walk(top):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            tail = (func.attr if isinstance(func, ast.Attribute)
                    else func.id if isinstance(func, ast.Name) else None)
            if tail in ri.CONSTRUCTOR_KINDS:
                found.append((top, node))
    return sorted(found, key=lambda item: (item[1].lineno,
                                           item[1].col_offset))


def _checkout_with(tmp_path: Path, relpath: str, text: str) -> Path:
    """A git checkout holding one file, with its inventory generated."""
    root = tmp_path / "checkout"
    target = root / relpath
    target.parent.mkdir(parents=True)
    target.write_text(text, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    assert ri.main(["--root", str(root)]) == 0
    assert ri.main(["--root", str(root), "--check"]) == 0
    return root


def _committed(root: Path) -> str:
    return (root / INVENTORY_REL).read_text(encoding="utf-8")


def _insert_before_line(text: str, number: int, block: str) -> str:
    lines = text.splitlines(keepends=True)
    return "".join(lines[:number - 1]) + block + "".join(lines[number - 1:])


UNRELATED_TEST = (
    "def test_an_unrelated_check_added_above_the_site():\n"
    "    \"\"\"An edit elsewhere in the file: it compiles nothing.\"\"\"\n"
    "    assert sum((1, 1)) == 2\n"
    "\n"
    "\n")


def test_lines_added_above_a_site_leave_the_inventory_unchanged(tmp_path):
    """The E4 edit: lines land above a test file's RawModule site."""
    original = (ROOT / E4_SITE_FILE).read_text(encoding="utf-8")
    root = _checkout_with(tmp_path, E4_SITE_FILE, original)
    before = _committed(root)
    top, call = _compile_calls(original)[0]
    start = min([top.lineno] + [item.lineno for item in
                                getattr(top, "decorator_list", [])])
    edited = _insert_before_line(original, start, UNRELATED_TEST)
    (root / E4_SITE_FILE).write_text(edited, encoding="utf-8")
    # The site really moved: every compile call sits five lines lower.
    moved = [node.lineno for _top, node in _compile_calls(edited)]
    assert moved == [node.lineno + UNRELATED_TEST.count("\n")
                     for _top, node in _compile_calls(original)]
    assert moved[0] != call.lineno
    assert ri.main(["--root", str(root), "--check"]) == 0, (
        "lines added above a compile site changed the route inventory")
    assert ri.render(ri.build_inventory(root)) == before


def test_a_function_moved_within_the_file_leaves_the_inventory_unchanged(
        tmp_path):
    """Reordering whole functions moves every site and changes none."""
    original = (ROOT / E4_SITE_FILE).read_text(encoding="utf-8")
    root = _checkout_with(tmp_path, E4_SITE_FILE, original)
    before = _committed(root)
    top, _call = _compile_calls(original)[0]
    start = min([top.lineno] + [item.lineno for item in
                                getattr(top, "decorator_list", [])])
    lines = original.splitlines(keepends=True)
    block = "".join(lines[start - 1:top.end_lineno])
    rest = "".join(lines[:start - 1]) + "".join(lines[top.end_lineno:])
    edited = rest.rstrip("\n") + "\n\n\n" + block
    (root / E4_SITE_FILE).write_text(edited, encoding="utf-8")
    assert [n.lineno for _t, n in _compile_calls(edited)] != [
        n.lineno for _t, n in _compile_calls(original)]
    assert ri.main(["--root", str(root), "--check"]) == 0
    assert ri.render(ri.build_inventory(root)) == before


def test_a_change_to_a_sites_options_turns_the_check_red(tmp_path):
    original = (ROOT / E4_SITE_FILE).read_text(encoding="utf-8")
    root = _checkout_with(tmp_path, E4_SITE_FILE, original)
    _top, call = _compile_calls(original)[0]
    option = next(kw.value for kw in call.keywords if kw.arg == "options")
    assert option.lineno == option.end_lineno
    lines = original.splitlines(keepends=True)
    line = lines[option.lineno - 1]
    segment = ast.get_source_segment(original, option)
    assert line.count(segment) >= 1
    head = line[:option.col_offset]
    tail = line[option.end_col_offset:]
    lines[option.lineno - 1] = (
        f"{head}tuple({segment}) + ('--ftz=true',){tail}")
    (root / E4_SITE_FILE).write_text("".join(lines), encoding="utf-8")
    assert ri.main(["--root", str(root), "--check"]) == 1, (
        "a site's options changed and the inventory check stayed green")


ON_A_CONTINUATION_LINE = '''\
import cupy as cp

FIRST = "extern \\"C\\" __global__ void first() {}"
SECOND = "extern \\"C\\" __global__ void second() {}"


def build():
    return cp.RawModule(
        code=FIRST,
        options=("-std=c++17", "--ftz=false"))
'''


def test_a_change_to_a_sites_own_source_turns_the_check_red(tmp_path):
    """The call's first line and its options are unchanged; its code is not.

    A record keyed on the call's first line and its option tuple alone
    misses this edit: the source it compiles moved to another kernel on a
    continuation line of the same call.
    """
    root = _checkout_with(tmp_path, "pkg/continuation.py",
                          ON_A_CONTINUATION_LINE)
    edited = ON_A_CONTINUATION_LINE.replace("code=FIRST,", "code=SECOND,")
    assert edited != ON_A_CONTINUATION_LINE
    (root / "pkg" / "continuation.py").write_text(edited, encoding="utf-8")
    assert ri.main(["--root", str(root), "--check"]) == 1, (
        "the source a site compiles changed and the check stayed green")


def test_a_site_added_or_removed_turns_the_check_red(tmp_path):
    original = (ROOT / E4_SITE_FILE).read_text(encoding="utf-8")
    root = _checkout_with(tmp_path, E4_SITE_FILE, original)
    target = root / E4_SITE_FILE
    top, _call = _compile_calls(original)[0]
    start = min([top.lineno] + [item.lineno for item in
                                getattr(top, "decorator_list", [])])
    added = _insert_before_line(
        original, start,
        "def _one_more_module(cp):\n"
        "    return cp.RawModule(code='', options=('--ftz=true',))\n\n\n")
    target.write_text(added, encoding="utf-8")
    assert ri.main(["--root", str(root), "--check"]) == 1, (
        "a new compile site went unlisted")
    lines = original.splitlines(keepends=True)
    removed = ("".join(lines[:start - 1]) + "".join(lines[top.end_lineno:]))
    assert len(_compile_calls(removed)) == len(_compile_calls(original)) - 1
    target.write_text(removed, encoding="utf-8")
    assert ri.main(["--root", str(root), "--check"]) == 1, (
        "a removed compile site stayed listed")
