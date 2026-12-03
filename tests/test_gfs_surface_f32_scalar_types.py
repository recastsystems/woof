"""The binary32 GFS v17 surface entries take exactly the scalar types their Python callers pass.

THE BREAKAGE THIS PREVENTS: CuPy hands each launch argument to the driver by address, and the driver reads as many
bytes as the kernel's parameter type says. In 3.0.8 the generated gfs_generic_post_f32 kept ``double dtf`` (a string
replacement silently missed) while GfsSurfaceF32.generic_post passes ``np.float32(dtf)``: the kernel read the float's
4 bytes plus 4 zero bytes as a double (about 5.5e-315, 0 in float), so under WOOF_GFS_V17_FP32_POOL=1 the gflux
and ep running totals never grew. CPU only: reads the generated source and the caller code, no card.
"""
from __future__ import annotations

import ast
import inspect
import re
import textwrap

import pytest

g = pytest.importorskip("woof.core.gfs_surface_f32")

_NP_TO_C = {"int32": "int", "float32": "float", "float64": "double", "int64": "long long"}
_ENTRY = re.compile(r"__global__ void (\w+)\s*\((.*?)\)\s*\{", re.S)


def _c_kind(param: str) -> str:
    p = " ".join(param.replace("__restrict__", " ").split())
    if "*" in p:
        return "ptr"
    return p.rsplit(" ", 1)[0].replace("const ", "")


def _py_kind(node: ast.expr) -> str:
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "np"):
        return _NP_TO_C.get(node.func.attr, "np." + node.func.attr)
    if isinstance(node, ast.Constant):
        return "python-" + type(node.value).__name__
    return "ptr"


def _surface_entries() -> dict[str, list[str]]:
    flat = re.sub(r"\\[ \t]*\r?\n", " ", g._build_surface_f32_source())
    i = flat.index("#define GS_ENTRIES(T, SFX)")
    body = re.sub(r"\bT\b", "float", flat[i:flat.index("\n", i)].replace("##SFX", "f32"))
    entries = {m.group(1): [_c_kind(p) for p in m.group(2).split(",")] for m in _ENTRY.finditer(body)}
    # the GPUWM_FWD_SPEED=1 build adds boxed entries after the macro; they are checked against their callers too
    fast = re.sub(r"\\[ \t]*\r?\n", " ", g._build_surface_f32_source(fast_fwd=True))
    tail = fast[fast.index("#define GS_ENTRIES(T, SFX)"):]
    tail = tail[tail.index("\n"):]
    for m in _ENTRY.finditer(tail):
        entries.setdefault(m.group(1), [_c_kind(p) for p in m.group(2).split(",")])
    return entries


def _surface_calls() -> dict[str, list[str]]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(g.GfsSurfaceF32)))
    calls = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_launch"
                and node.args and isinstance(node.args[0], ast.Constant)):
            # _launch prepends (S, n) as (pointer, np.int64)
            calls[node.args[0].value + "_f32"] = ["ptr", "long long"] + [_py_kind(a) for a in node.args[1:]]
    return calls


def test_every_surface_f32_entry_matches_its_caller():
    entries, calls = _surface_entries(), _surface_calls()
    assert len(calls) == 11, sorted(calls)
    bad = {name: (entries.get(name), kinds) for name, kinds in calls.items() if entries.get(name) != kinds}
    assert not bad, f"entry types (kernel, caller) differ: {bad}"


def test_generic_post_f32_takes_float_dtf():
    assert _surface_entries()["gfs_generic_post_f32"] == ["ptr", "long long", "int", "int", "float", "float", "float"]


def test_nsst_f32_entry_matches_its_caller():
    m = _ENTRY.search(g._build_nsst_f32_source()[-2000:])
    assert m and m.group(1) == "gfs_nsst_pass_ptr_f32"
    kernel = [_c_kind(p) for p in m.group(2).split(",")]
    tree = ast.parse(textwrap.dedent(inspect.getsource(g.GfsNsstF32.run_pass)))
    launch = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "_fn"]
    assert len(launch) == 1
    caller = [_py_kind(a) for a in launch[0].args[2].elts]
    assert kernel == caller


def test_missing_replacement_text_fails_loudly():
    with pytest.raises(RuntimeError, match="not found"):
        g._must_replace("double dtf, float h0facu", "double h0facu, double h0facs", "x", "test")


def test_leftover_double_scalar_in_an_entry_fails_loudly():
    src = ("#define GS_ENTRIES(T, SFX) \\\n"
           "extern \"C\" __global__ void gfs_generic_post_##SFX(T* S, long long n, double dtf, float h0facu) { }\n")
    with pytest.raises(RuntimeError, match="double dtf"):
        g._check_f32_entry_scalars(src)
