"""No fast or fused form without a proof: this file finds them in the source, ``fast_forms.py`` says what proves each."""
import ast
import re
from pathlib import Path

import pytest
from fast_forms import FORMS, NOT_FORMS

TESTS = Path(__file__).resolve().parent
PACKAGE = TESTS.parent / "woof"
SOURCE = {".cu", ".cuh", ".py", ".diff"}
NAMED = re.compile(r"(^|_)(fast|fused|f32|fp32|binary32|arwen_plus|scalar_pack|fusion)(_|\.|$)")
KERNEL = re.compile(r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?void\s+(\w+)\s*\(")
FAST_KERNEL = re.compile(r"(^|_)(fast|fused|f32|packed|arwen)(_|$)")
SWITCH = re.compile(r"[\"']((?:WOOF|GPUWM)_\w*(?:FAST|FUSE|F32|BINARY32|REUSE|SCRATCH|SPEED)\w*|ARWEN_PLUS\w*)[\"']")
DEFINE = re.compile(r"^\s*#\s*(?:el)?if(?:n?def)?\s+(\w*(?:FAST|FUSED|F32|BINARY32)\w*)(?<!_CUH)\b", re.M)       # a second text inside one kernel file


def found():
    """Every file, kernel and switch in the package whose name says it is a fast form."""
    files = {path: path.relative_to(PACKAGE).as_posix() for path in PACKAGE.rglob("*")
             if path.suffix in SOURCE and path.relative_to(PACKAGE).parts[0] != "hex"}     # (WOOF) hex answers in its own suite
    named = {name for path, name in files.items() if NAMED.search(path.name) or "kernels/fast/" in name}
    others = set()
    for path, name in files.items():
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".py":
            others |= set(SWITCH.findall(text))
        else:
            others |= set(DEFINE.findall(text))
        if name not in named:
            others |= {kernel for kernel in KERNEL.findall(text) if FAST_KERNEL.search(kernel)}
    return named | others


def test_every_fast_form_in_the_source_is_in_the_table():
    held = [name for form in FORMS.values() for name in form.holds] + list(NOT_FORMS)
    twice = sorted({name for name in held if held.count(name) > 1})
    assert not twice, f"answered for by two rows of tests/fast_forms.py: {twice}"
    new = sorted(found() - set(held))
    assert not new, (f"{new}: a fast form nobody answers for.  Add it to tests/fast_forms.py with a test that runs it and the form "
                     f"it replaces on the same columns and takes its branches (test_scheme_fast_columns_gpu.py shows how)")
    gone = sorted(set(held) - found())
    assert not gone, f"in tests/fast_forms.py but no longer in the source: {gone}"


@pytest.mark.parametrize("name", FORMS)
def test_a_form_has_a_proof_of_its_kind(name):
    form = FORMS[name]
    assert form.runs in ("plain", "scheme", "asked")
    assert form.proof or form.open, "neither a proof nor a word on what is missing"
    if form.runs != "asked":
        assert form.proof and not form.open, "a form that runs unasked is proven, or it does not run unasked"
    for kind, where in form.proof:
        file, function = where.split("::")
        text = (TESTS / file).read_text(encoding="utf-8")
        tree = ast.parse(text)
        tests = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        assert function in tests, f"{where} does not exist"
        body = _with_helpers(tests, function)
        if kind == "columns":
            assert "faults(" in body or ".mean(" in body, f"{where} does not judge a mean difference beside a size"
        elif kind == "words":
            assert re.search(r"array_equal|tobytes|uint32|view\(", body), f"{where} does not compare bit for bit"
        else:
            assert kind == "native" and re.search(r"load|read|fixture|oracle|DATA", body, re.I), f"{where} reads no native numbers"


def _with_helpers(functions, name, seen=None):
    """The text of a test and of the functions of its file it calls."""
    seen = set() if seen is None else seen
    if name in seen or name not in functions:
        return ""
    seen.add(name)
    text = ast.unparse(functions[name])
    return text + "".join(_with_helpers(functions, called, seen) for called in set(re.findall(r"\b(\w+)\(", text)))


def test_a_ready_made_suite_brings_its_own_columns():
    """The suite test takes its cases from the registry, so a new template is a new case and not a new line here."""
    text = (TESTS / "test_suite_physics_fast_columns_gpu.py").read_text(encoding="utf-8")
    assert "physics_registry()" in text and re.search(r"\[.templates.\]\.items\(\)", text)


def test_the_branches_of_a_form_are_taken_or_explained():
    """The receipt is of today's branches, and a side of a condition no column took says why none can."""
    import json
    import fast_form_branches as branches
    receipt = json.loads(branches.RECEIPT.read_text())
    again = "run `python tests/fast_form_branches.py` on a card"
    files = branches.held()
    assert sorted(receipt) == sorted(files), f"forms with kernel text and no receipt, or the reverse: {again}"
    stale = [name for name in files if receipt[name]["conditions"] != branches.digest(name)]
    assert not stale, f"{stale}: the branches changed after they were counted: {again}"
    from fast_forms import UNEXPLAINED
    bare = {name: [side for side, reason in row["open"].items() if len(reason) < 12] for name, row in receipt.items()}
    more = {name: sides[:3] for name, sides in bare.items() if len(sides) > UNEXPLAINED.get(name, 0)}
    assert not more, f"more sides that no column takes and nobody explains than before, the first of each file: {more}"
