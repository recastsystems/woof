"""Every hand-written fast or fused form of the forecast engine, found in the source, beside the run that measured it.

``discover`` reads ``src/hexcore`` and returns each module that holds a fast form: one that asks which numerics the run
has, or that names a kernel in the way the fast kernels are named. ``tests/data/fast_forms.v1.json`` holds one row per
module: the form it replaces, the suites that run it, and either the measurement (which prepared case, how many branch
sides were taken, how far the result leaned to one side) or the word ``open`` with what is missing. The row carries a
hash of the module's kernel text, so a changed kernel needs a new measurement.

    python tools/fast_forms.py list            the forms, one line each
    python tools/fast_forms.py check           what the registry lacks (exit 1 when anything)
    python tools/fast_forms.py seal PATH...    write the present text hash of these rows, after measuring them again

A row is proven only when all three hold: every branch side was taken or is explained, the mean does not lean, and neither
form leaves a species where the other has none more often than the reverse.

THE BREAKAGE THIS PREVENTS (gpuwm 3.0.20): a fused plume kernel left out two pieces of WRF's code and its test passed,
because no column of the test grew such a plume.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "tests" / "data" / "fast_forms.v1.json"
SWITCH = re.compile(r"HEX_NUMERICS_FAST|\bfast_physics_enabled\b|\bfwd_speed_enabled\b|\bfast_dycore_enabled\b|\bis_strict\(\)"
                    r"|[=!]= ?[\"']strict[\"']|\bdefault_text\(|\bfast_text\(")
KERNEL = re.compile(r"__global__[^;{(]*?\bvoid\s+(\w+)\s*\(")
NAME = re.compile(r"fast|hoist|fused|fuse|smem|indirect|packed|batch|lanes|split|_sm_|w5|hyb|ring")
#: Modules whose own name says they rewrite, fuse or reorder an ordinary form; most hold text edits and no kernel of their own.
MODULE = re.compile(r"fast|fus(?:ed|ion)|hoist|lanes|tinymass|allfloat|phase|lagged|substep|pair_add|copies|writeback|glue_plan"
                    r"|_lts|lts_|^moving_\w+_cuda|_math|math_|sediment|low_reflectivity|refl_start|binary32|subcycle|winds_cell|cuda_shape|smoke_")
C_TEXT = re.compile(r"\b(?:float|double|int|const|if|for|mpas_\w+|r6_\w+)\b[^\n]*[;({]")
#: Reverse mode has its own transpose tests, and the forward forecast never runs these modules.
OUTSIDE = ("ad/",)


def _strings(tree: ast.AST) -> list[str]:
    """The string constants of a module that are not docstrings."""
    doc = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            doc.add(id(body[0].value))
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc]


def _code(tree: ast.AST) -> str:
    """The module as code alone: no comments and no docstrings."""
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def kernel_text_hash(strings: list[str]) -> str:
    """The hash of what a module hands the compiler: its string constants that hold C text, in order."""
    text = "\0".join(s for s in strings if ";" in s or "{" in s)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def read(path: Path) -> dict | None:
    """The fast form a module holds, or None."""
    source = path.read_text(encoding="utf-8")
    by_name = bool(MODULE.search(path.stem))
    if not (by_name or SWITCH.search(source) or "__global__" in source):
        return None
    tree = ast.parse(source)
    strings = _strings(tree)
    kernels = sorted({k for s in strings for k in KERNEL.findall(s)})
    named = [k for k in kernels if NAME.search(k)]
    switch = sorted({m.group(0) for m in SWITCH.finditer(_code(tree))})
    if not (named or switch or (by_name and any(C_TEXT.search(s) for s in strings))):
        return None
    return {"kernels": kernels, "fast_kernels": named, "switches": switch, "text": kernel_text_hash(strings)}


def discover(root: Path = ROOT) -> dict[str, dict]:
    """{path under src/hexcore: what it holds} for every module with a fast form."""
    base = root.parents[1] / "woof" / "hex" if root == ROOT else root / "src" / "hexcore"      # (WOOF)
    found = {}
    for path in sorted(base.rglob("*.py")):
        name = path.relative_to(base).as_posix()
        if name.startswith(OUTSIDE):
            continue
        row = read(path)
        if row:
            found[name] = row
    return found


def registry(path: Path = REGISTRY) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


#: A lean of the mean is rounding below this many last-place steps of the field, or below this part of what the call changed.
LEAN_ULP, LEAN_SHARE = 0.02, 1e-5
#: Columns where one form leaves a species that the other form removes to nothing, against the opposite case, as a sign test.
#: A one-step nudge of every input gives 0 to 3 here. A fused removal gives 7 to 100, while its mean stays below any lean limit
#: (TEMPO and Thompson leaving cloud water, 21 December 2026).
PRESENCE_Z = 5.0


def problems(found: dict[str, dict], held: dict) -> list[str]:
    """What stops the registry from vouching for the source, one line each."""
    rows, out = held["forms"], []
    for name in sorted(set(found) - set(rows)):
        out.append(f"{name}: a fast form with no row. Measure it against the form it replaces and add one.")
    for name in sorted(set(rows) - set(found)):
        out.append(f"{name}: a row whose module holds no fast form any more. Remove it.")
    for name in sorted(set(rows) & set(found)):
        row = rows[name]
        if row["text"] != found[name]["text"]:
            out.append(f"{name}: its kernel text changed since it was measured. Measure it again, then seal the row.")
        if not row.get("replaces") or row.get("suites") is None:
            out.append(f"{name}: the row does not say what the form replaces or which suites run it.")
        verdict = row.get("verdict")
        if verdict == "proven":
            m = row.get("measured") or {}
            if not (m.get("case") and m.get("columns")):
                out.append(f"{name}: called proven with no case or column count.")
            if not m.get("sides") or m.get("taken", 0) + len(m.get("not_taken", {})) < m["sides"]:
                out.append(f"{name}: called proven, but {m.get('taken')} of {m.get('sides')} branch sides were taken and "
                           f"{len(m.get('not_taken', {}))} are explained.")
            if abs(m.get("lean_ulp", 1.0)) > LEAN_ULP and abs(m.get("lean_share", 1.0)) > LEAN_SHARE:
                out.append(f"{name}: called proven, but its mean leans by {m.get('lean_ulp')} last-place steps.")
            if abs(m.get("presence_z", 99.0)) > PRESENCE_Z:
                out.append(f"{name}: called proven, but no presence test within {PRESENCE_Z} is recorded ({m.get('presence_z')}).")
        elif verdict in ("no-science", "by-design"):
            if not row.get("why"):
                out.append(f"{name}: called {verdict} with no reason.")
        elif verdict in ("rounding", "open"):
            if not row.get("missing"):
                out.append(f"{name}: called {verdict} without saying what is missing.")
        else:
            out.append(f"{name}: verdict {verdict!r} is none of proven, rounding, open, by-design, no-science.")
    return out


def main(argv: list[str]) -> int:
    found = discover()
    if argv[:1] == ["list"]:
        for name, row in found.items():
            print(f"{name:62s} {len(row['fast_kernels']):3d} fast of {len(row['kernels']):3d} kernels  {row['text']}")
        return 0
    held = registry()
    if argv[:1] == ["check"]:
        lines = problems(found, held)
        print("\n".join(lines) or f"{len(found)} fast forms, every one with its row")
        return int(bool(lines))
    if argv[:1] == ["seal"] and argv[1:]:
        for name in argv[1:]:
            held["forms"][name]["text"] = found[name]["text"]
        REGISTRY.write_text(json.dumps(held, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
