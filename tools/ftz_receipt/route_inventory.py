"""Enumerate every device-code compile site in the public tree.

A route is one construction path from Python source text to a compiled CUDA
module.  The receipt's per-route claims are only as complete as this
inventory, so the inventory is derived -- never typed -- from an AST walk over
``git ls-files`` minus ``RELEASE-EXCLUDE.txt``, and it records the option tuple each caller supplies rather
than a single global flags string.  There is no global flags string: the
sites below pass different tuples, and some of them (the shipped
``cp.ReductionKernel`` sites among them) supply no options at all.

Usage::

    python -m tools.ftz_receipt.route_inventory --check
    python -m tools.ftz_receipt.route_inventory --out <path>

``--check`` regenerates in memory and fails on any drift from the committed
``receipt/route_inventory.json``, naming each site that was added, removed
or changed.

A site is pinned by what it is, never by where it sits.  Its key, ``site``,
is ``<file>::<qualname>#<ordinal>``: the Python qualified name of the
function or class whose body holds the call (``<module>`` at top level,
``outer.<locals>.inner`` for a nested function, ``Class.method`` for a
method) and the call's position among the compile sites of that same body.
``call_sha256`` hashes the call's own source text, dedented, so a change on
a continuation line of the call -- the code it compiles, an option element --
is a change to the record even when the first line and the literal tuple
are not.  No line or column is recorded.  While ``line`` was part of every
record (3.0.15), an edit that added two lines above the RawModule site in
``tests/test_nssl2_cccn_gpu.py`` moved it from line 57 to 59, the
regenerated inventory differed from the committed one, and Stage 1 went red
with no compile site changed.  :func:`locate` gives a site's current line
when a reader needs one.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

SCHEMA_ID = "gpuwm.ftz-route-inventory/v2"

#: Written into the inventory so a reader of the JSON knows what a record is
#: keyed on without opening this file.
ANCHORING_NOTE = (
    "a site is <file>::<qualname>#<ordinal>: the qualified name of the "
    "function or class whose body holds the call (<module> at top level) "
    "and its position among that body's compile sites; call_sha256 hashes "
    "the call's own dedented source text. No line or column is recorded, so "
    "lines added, removed or moved elsewhere in a file leave the inventory "
    "unchanged, while a site's options, its own source, or a site added or "
    "removed changes it")

#: Attribute/name tails that construct or invoke a device-code compile.  The
#: walk matches on the tail so ``cp.RawModule``, ``cupy.RawModule`` and a
#: bare ``RawModule`` imported by name are all one kind.
CONSTRUCTOR_KINDS = {
    "RawModule": "cupy.RawModule",
    "RawKernel": "cupy.RawKernel",
    "ElementwiseKernel": "cupy.ElementwiseKernel",
    "ReductionKernel": "cupy.ReductionKernel",
    "compile_using_nvrtc": "cupy.cuda.compiler.compile_using_nvrtc",
}

#: Where the caller-supplied option tuple lives per kind: (positional index or
#: None, keyword name or None).  Every kind takes an ``options`` keyword:
#: ``ReductionKernel`` declares it and ``ElementwiseKernel`` accepts it among
#: its keyword arguments, and the fused dycore column kernels pass
#: ``-fmad=false`` through exactly that keyword.  Recording those two kinds as
#: option-less, as this table once did, filed a site that supplies a tuple
#: under "no caller options"; a site's tuple is read from its call, never
#: assumed from its kind.
OPTION_ARG = {
    "cupy.RawModule": (None, "options"),
    "cupy.RawKernel": (None, "options"),
    "cupy.cuda.compiler.compile_using_nvrtc": (1, "options"),
    "cupy.ElementwiseKernel": (None, "options"),
    "cupy.ReductionKernel": (None, "options"),
}


def require_same_tree(entry_file: str | Path) -> None:
    """Refuse when this module was imported from another tree than the script.

    Breakage it prevents (D1, 2026-10-05): ``claim_census.py`` run by file
    name resolved ``tools.ftz_receipt`` through an editable install of a
    different checkout, took that checkout's git top level as its default
    root and overwrote an untracked census file there.  The helper's code
    and its default root must come from the tree the script lives in.
    """
    own = Path(__file__).resolve().parents[2]
    entry = Path(entry_file).resolve().parents[2]
    if own != entry:
        raise SystemExit(
            f"ftz_receipt: {Path(entry_file).name} lives in {entry} but "
            f"imported its helpers from {own}; refusing so that nothing is "
            f"read from or written into the other tree. Run it as "
            f"`python -m tools.ftz_receipt.<tool>` from {entry}.")


def repo_root(start: Path | None = None) -> Path:
    """Return the git top level containing ``start`` (default: this file)."""
    base = (start or Path(__file__).resolve().parent)
    out = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                         cwd=str(base), capture_output=True, text=True,
                         check=True)
    return Path(out.stdout.strip())


def tracked_python_files(root: Path) -> list[str]:
    """Tracked public ``*.py`` paths, with the release's exclusions applied."""
    out = subprocess.run(["git", "ls-files", "--", "*.py"], cwd=str(root),
                         capture_output=True, text=True, check=True)
    manifest = root / "RELEASE-EXCLUDE.txt"
    exclusions = [line.strip() for line in
                  manifest.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.lstrip().startswith("#")
                  ] if manifest.exists() else []
    return sorted(p for p in out.stdout.splitlines() if p.strip()
                  and not any(fnmatch.fnmatchcase(p, pattern)
                              for pattern in exclusions))


def _callee_tail(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    return "<expr>"


def _option_argument(call: ast.Call, kind: str) -> ast.AST | None:
    index, keyword = OPTION_ARG[kind]
    if keyword is not None:
        for kw in call.keywords:
            if kw.arg == keyword:
                return kw.value
    if index is not None and len(call.args) > index:
        return call.args[index]
    return None


def _literal_options(node: ast.AST | None,
                     text: str) -> tuple[list[str | None] | None,
                                         list[str] | None]:
    """Split an options argument into per-element literals and expressions.

    A dynamic element (``f"-arch=compute_{arch}"`` at
    ``woof/core/rrtmg_lw.py``) becomes ``None`` in the value list while its
    source text is kept, so a consumer can bind the static elements and
    supply the dynamic one the same way the production site does.  Returns
    ``(None, None)`` when the argument is not a sequence display at all.
    """
    if node is None:
        return None, None
    if not isinstance(node, (ast.Tuple, ast.List)):
        return None, None
    values: list[str | None] = []
    expressions: list[str] = []
    for element in node.elts:
        expressions.append(ast.get_source_segment(text, element) or "")
        try:
            value = ast.literal_eval(element)
        except (ValueError, TypeError, SyntaxError):
            values.append(None)
            continue
        values.append(value if isinstance(value, str) else None)
    return values, expressions


def _surface(path: str) -> str:
    """Which surface a site lives on: the shipped package, tests, or tools."""
    head = path.split("/", 1)[0]
    if head == "woof":
        return "package"
    if head in ("tests", "tools"):
        return head
    return "other"


def _calls_by_owner(tree: ast.AST) -> list[tuple[ast.Call, str]]:
    """Every call in ``tree`` with the qualified name of the body it runs in.

    The scoping is Python's own (``__qualname__``): a function's decorators,
    defaults and annotations, and a class's decorators and bases, are
    evaluated in the enclosing body, so a call there belongs to that body.
    Lambdas and comprehensions are not owners; their calls belong to the
    enclosing def.  Top level is ``<module>``.
    """
    found: list[tuple[ast.Call, str]] = []

    def child_qualname(owner: str, owner_is_function: bool, name: str) -> str:
        if not owner:
            return name
        return f"{owner}.<locals>.{name}" if owner_is_function else (
            f"{owner}.{name}")

    # An explicit stack, not recursion: a long generated expression nests
    # deeper than Python's recursion limit and ast.parse accepts it.
    stack: list[tuple[ast.AST, str, bool]] = [(tree, "", False)]
    while stack:
        node, owner, owner_is_function = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            outer = [*node.decorator_list, node.args]
            if node.returns is not None:
                outer.append(node.returns)
            stack.extend((child, owner, owner_is_function) for child in outer)
            inner = child_qualname(owner, owner_is_function, node.name)
            stack.extend((child, inner, True) for child in node.body)
            continue
        if isinstance(node, ast.ClassDef):
            outer = [*node.decorator_list, *node.bases, *node.keywords]
            stack.extend((child, owner, owner_is_function) for child in outer)
            inner = child_qualname(owner, owner_is_function, node.name)
            stack.extend((child, inner, False) for child in node.body)
            continue
        if isinstance(node, ast.Call):
            found.append((node, owner or "<module>"))
        stack.extend((child, owner, owner_is_function)
                     for child in ast.iter_child_nodes(node))
    return found


def _innermost(qualname: str) -> str | None:
    """The innermost def/class name of a qualname, ``None`` at top level."""
    if qualname == "<module>":
        return None
    return [part for part in qualname.split(".") if part != "<locals>"][-1]


def call_source(text: str, call: ast.Call) -> str:
    """The call's own source text, dedented and with trailing blanks cut.

    Padding the first line to its column before dedenting keeps the
    relative indentation of a multi-line call, so the same call at another
    indentation reads the same.
    """
    segment = ast.get_source_segment(text, call, padded=True) or ""
    return "\n".join(line.rstrip()
                     for line in textwrap.dedent(segment).splitlines())


def site_id(path: str, qualname: str, ordinal: int) -> str:
    return f"{path}::{qualname}#{ordinal}"


def _scan(path: str, text: str) -> list[tuple[dict, int]]:
    """Each compile site's record with the line it starts on."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.splitlines()
    found: list[tuple[ast.Call, str, str]] = []
    for node, qualname in _calls_by_owner(tree):
        tail = _callee_tail(node.func)
        kind = CONSTRUCTOR_KINDS.get(tail or "")
        if kind is None:
            continue
        # Opening an existing PTX/cubin image performs no source compilation.
        # Keep ambiguous/mixed constructors in the census; only the exact
        # path-only API is outside this source/options inventory.
        if (kind == "cupy.RawModule" and not node.args
                and [keyword.arg for keyword in node.keywords] == ["path"]):
            continue
        found.append((node, qualname, kind))
    found.sort(key=lambda item: (item[0].lineno, item[0].col_offset,
                                 item[0].end_lineno or 0,
                                 item[0].end_col_offset or 0))
    ordinals: dict[str, int] = {}
    located: list[tuple[dict, int]] = []
    for node, qualname, kind in found:
        ordinal = ordinals.get(qualname, 0)
        ordinals[qualname] = ordinal + 1
        option_node = _option_argument(node, kind)
        options, option_elements = _literal_options(option_node, text)
        if option_node is None:
            option_expr = None
        else:
            option_expr = ast.get_source_segment(text, option_node)
        record = {
            "site": site_id(path, qualname, ordinal),
            "file": path,
            "qualname": qualname,
            "ordinal": ordinal,
            "surface": _surface(path),
            "constructor": _dotted(node.func),
            "constructor_kind": kind,
            "enclosing": _innermost(qualname),
            "takes_caller_options": OPTION_ARG[kind] != (None, None),
            "options_argument_present": option_node is not None,
            "options_expression": option_expr,
            "options": options,
            "options_element_expressions": option_elements,
            "options_are_literal": options is not None and all(
                item is not None for item in options),
            "text": lines[node.lineno - 1].strip() if node.lineno <= len(lines)
                    else "",
            "call_sha256": hashlib.sha256(
                call_source(text, node).encode("utf-8")).hexdigest(),
        }
        located.append((record, node.lineno))
    return located


def _order(record: dict) -> tuple:
    return (record["file"], record["qualname"], record["ordinal"])


def scan_source(path: str, text: str) -> list[dict]:
    """Return one record per compile site in ``text``, keyed by symbol."""
    return sorted((record for record, _line in _scan(path, text)), key=_order)


def site_lines(path: str, text: str) -> dict[str, int]:
    """``site`` key -> the line the call starts on, in this text."""
    return {record["site"]: line for record, line in _scan(path, text)}


def locate(site: dict, root: Path | None = None) -> int:
    """The line a recorded site starts on in the working tree today.

    For a reader that has to show a coordinate (the probe writes
    ``file:line`` into the receipt); the inventory itself carries none.
    """
    root = root or Path(__file__).resolve().parents[2]
    text = (root / site["file"]).read_text(encoding="utf-8")
    lines = site_lines(site["file"], text)
    if site["site"] not in lines:
        raise LookupError(f"{site['site']} is not in {site['file']} today; "
                          f"regenerate the route inventory")
    return lines[site["site"]]


def build_inventory(root: Path) -> dict:
    """Walk the tracked Python tree and return the inventory document."""
    records: list[dict] = []
    for rel in tracked_python_files(root):
        try:
            text = (root / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        records.extend(scan_source(rel, text))
    records.sort(key=_order)
    by_kind: dict[str, int] = {}
    by_surface: dict[str, dict[str, int]] = {}
    for record in records:
        by_kind[record["constructor_kind"]] = (
            by_kind.get(record["constructor_kind"], 0) + 1)
        bucket = by_surface.setdefault(record["surface"], {})
        bucket[record["constructor_kind"]] = (
            bucket.get(record["constructor_kind"], 0) + 1)
    distinct = sorted({
        json.dumps(r["options"]) for r in records
        if r["options_are_literal"]})
    return {
        "schema": SCHEMA_ID,
        "generator": "tools/ftz_receipt/route_inventory.py",
        "scope": "git ls-files -- *.py minus RELEASE-EXCLUDE.txt globs",
        "anchoring_note": ANCHORING_NOTE,
        "constructor_kinds": sorted(set(CONSTRUCTOR_KINDS.values())),
        "site_count": len(records),
        "site_count_by_kind": dict(sorted(by_kind.items())),
        "site_count_by_surface": {
            surface: dict(sorted(counts.items()))
            for surface, counts in sorted(by_surface.items())},
        "distinct_literal_option_tuples": [
            json.loads(item) for item in distinct],
        "sites": records,
    }


def render(document: dict) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def default_output(root: Path) -> Path:
    return root / "tools" / "ftz_receipt" / "receipt" / "route_inventory.json"


def load_inventory(root: Path | None = None) -> dict:
    """Read the committed inventory."""
    root = root or repo_root()
    return json.loads(default_output(root).read_text(encoding="utf-8"))


def find_site(inventory: dict, *, file: str, constructor_kind: str,
              enclosing: str | None = None,
              qualname: str | None = None) -> dict:
    """Return the one site matching the description, or raise.

    Consumers address a production site by what it IS rather than by a line
    number, so an unrelated edit above it does not silently repoint them at
    a different compile.  ``enclosing`` is the innermost def or class name;
    ``qualname`` the full qualified name when that is ambiguous.
    """
    matches = [site for site in inventory["sites"]
               if site["file"] == file
               and site["constructor_kind"] == constructor_kind
               and (enclosing is None or site["enclosing"] == enclosing)
               and (qualname is None or site.get("qualname") == qualname)]
    if len(matches) != 1:
        raise LookupError(
            f"expected exactly one {constructor_kind} site in {file}"
            + (f" within {enclosing}" if enclosing else "")
            + (f" ({qualname})" if qualname else "")
            + f"; found {len(matches)}")
    return matches[0]


def site_differences(committed: dict, current: dict) -> list[str]:
    """Each site added, removed or changed between two inventories."""
    before = {site.get("site"): site for site in committed.get("sites", [])}
    after = {site["site"]: site for site in current["sites"]}
    problems = []
    if committed.get("schema") != current["schema"]:
        problems.append(f"schema {committed.get('schema')!r} is not "
                        f"{current['schema']!r}; regenerate")
        return problems
    for key in sorted(after.keys() - before.keys(), key=str):
        problems.append(f"unlisted compile site {key}: {after[key]['text']}")
    for key in sorted(before.keys() - after.keys(), key=str):
        problems.append(f"listed compile site no longer present {key}")
    for key in sorted(before.keys() & after.keys(), key=str):
        changed = sorted(field for field in before[key].keys()
                         | after[key].keys()
                         if before[key].get(field) != after[key].get(field))
        if changed:
            problems.append(f"compile site {key} changed: "
                            f"{', '.join(changed)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None,
                        help="repository root (default: this file's git top "
                             "level)")
    parser.add_argument("--out", default=None,
                        help="output path (default: the committed receipt)")
    parser.add_argument("--check", action="store_true",
                        help="compare against the committed receipt and exit "
                             "non-zero on drift")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else repo_root()
    document = build_inventory(root)
    text = render(document)
    out = Path(args.out) if args.out else default_output(root)
    if args.check:
        if not out.exists():
            print(f"route inventory missing: {out}", file=sys.stderr)
            return 1
        current = out.read_text(encoding="utf-8")
        if current != text:
            print(f"route inventory out of date: {out}", file=sys.stderr)
            try:
                committed = json.loads(current)
            except ValueError:
                committed = {}
            for problem in site_differences(committed, document):
                print(f"  {problem}", file=sys.stderr)
            return 1
        print(f"route inventory current: {document['site_count']} sites")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({document['site_count']} sites)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
