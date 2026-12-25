"""Find architecture-dependent floating instruction choices in CUDA sources.

This is a compiler diagnostic, not a proof of output identity. It compares
multiply, add, subtract, division and fused multiply-add instructions at each
source location in each entry point. Equal total FMA counts are insufficient:
moving a contraction to another source line still fails the comparison.

The source inventory also names Python CUDA literals and compiler construction
sites. Generated units can be supplied as captures of the actual compiler
inputs. An unresolved template is reported explicitly rather than counted as a
compiled source. PTX differs legitimately when libdevice inlining or loop
unrolling changes, so reported differences require source review or word replay.

Run with CUDA hidden. NVRTC compilation opens no GPU::

    CUDA_VISIBLE_DEVICES= python -m tools.cuda_rounding_check --json out.json
    CUDA_VISIBLE_DEVICES= python -m tools.cuda_rounding_check --unit smag2d

The default command fails on compile errors and floating instruction deltas.
Use --report-only for a diagnostic sweep that records unresolved differences.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import shutil
from typing import Iterable

# As the test that reads the baseline runs (tests/conftest.py): a plain process is in fast numerics, whose text or options
# differ in 59 of the 494 units (read 23 Dec 2026). P3's and GBM's rows were written so once and had to be written again.
if __name__ == "__main__" and not os.environ.get("GPUWM_NUMERICS", "").strip():
    os.environ["GPUWM_NUMERICS"] = "strict"

from tools.literal_division_census import Unit, compile_ptx, production_units
from tools.cuda_rounding_dataflow import ptx_dataflow_signatures, dataflow_differences
from tools.cuda_rounding_native import compile_sass, sass_floating_signatures, sass_dataflow_signatures

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHITECTURES = (120, 100, 89, 80, 90)
_CUDA_DECLARATION = re.compile(r"\b__(?:global|device)__\b")
_ENTRY = re.compile(r"\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)\s*\(")
_LOC = re.compile(r"^\s*\.loc\s+(\d+)\s+(\d+)\s+(\d+)(.*)$")
_INLINE = re.compile(r"inlined_at\s+(\d+)\s+(\d+)\s+(\d+)")
_FLOAT_OP = re.compile(
    r"^\s*(?:@\S+\s+)?((?:fma|mad|mul|add|sub|div|rcp|sqrt)"
    r"(?:\.[\w]+)*\.f(?:32|64))\s")
_PINNED = re.compile(r"\b__(?:f|d)(?:add|sub|mul|div|sqrt|ma[f]?)_rn\s*\(")
_CONSTRUCTORS = {"RawKernel", "RawModule", "compile_using_nvrtc",
                 "compile_program", "createProgram", "ElementwiseKernel",
                 "ReductionKernel"}


def source_statement_lines(source: str) -> dict[int, int]:
    """Group line-info locations belonging to the same CUDA statement.

    NVRTC can attach a ternary's multiply to its first or second source line
    depending on the target. That debug-location movement is not a rounding
    difference. Statement boundaries keep independent multiply-add expressions
    distinct while making a multiline statement one comparison location.
    """
    clean = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"',
                   lambda match: "".join("\n" if ch == "\n" else " " for ch in match[0]),
                   source, flags=re.S)
    mapping, start = {}, None
    for number, line in enumerate(clean.splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        for character in line:
            if character.isspace():
                continue
            if start is None:
                start = number
            mapping.setdefault(number, start)
            if character in ";{}":
                start = None
    return mapping


@dataclass(frozen=True, order=True)
class Location:
    function: str
    file_number: int
    line: int
    column: int
    inline_chain: tuple[tuple[int, int, int], ...]


def floating_signatures(ptx: str, source: str | None = None) -> dict[Location, Counter]:
    """Floating arithmetic by function and full source/inlining location.

    Register numbers and instruction scheduling are deliberately ignored.
    Opcode, precision, rounding and FTZ are retained. Instructions lacking
    source locations are kept at line zero, so missing line information cannot
    silently produce an empty passing result.
    """
    signatures: dict[Location, Counter] = {}
    function = "<global>"
    loc = (0, 0, 0, ())
    statement_lines = source_statement_lines(source) if source is not None else {}
    for text in ptx.splitlines():
        match = _ENTRY.search(text)
        if match:
            function = match.group(1)
            loc = (0, 0, 0, ())
        match = _LOC.match(text)
        if match:
            file_number, line, column = int(match[1]), int(match[2]), int(match[3])
            chain = tuple(tuple(int(x) for x in item)
                          for item in _INLINE.findall(match[4]))
            if source is not None:
                # Columns are debug attribution within one statement, not
                # distinct arithmetic sites. Preserve call-site statements.
                if file_number == 1:
                    line = statement_lines.get(line, line)
                    column = 0
                chain = tuple((file, statement_lines.get(line, line), 0)
                              if file == 1 else (file, line, column)
                              for file, line, column in chain)
            loc = (file_number, line, column, chain)
            continue
        match = _FLOAT_OP.match(text)
        if match:
            key = Location(function, *loc)
            signatures.setdefault(key, Counter())[match[1]] += 1
    return signatures


def signature_differences(left: dict[Location, Counter],
                          right: dict[Location, Counter]) -> list[dict]:
    """Report local deltas, including zero-sided and unlocated arithmetic."""
    differences = []
    for site in sorted(set(left) | set(right)):
        before, after = left.get(site, Counter()), right.get(site, Counter())
        if before != after:
            differences.append({
                "function": site.function, "file_number": site.file_number,
                "assembled_line": site.line, "column": site.column,
                "inline_chain": [list(item) for item in site.inline_chain],
                "left": dict(sorted(before.items())),
                "right": dict(sorted(after.items())),
                "contraction_changed": any(
                    before[key] != after[key]
                    for key in set(before) | set(after)
                    if key.startswith(("fma.", "mad.", "FFMA", "DFMA"))),
            })
    return differences


def _literal_value(node: ast.AST, bindings: dict) -> object:
    if isinstance(node, ast.Name):
        return bindings[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_literal_value(value, bindings) for value in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal_value(node.left, bindings) + _literal_value(node.right, bindings)
    if isinstance(node, ast.JoinedStr):
        result = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                result.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                item = _literal_value(value.value, bindings)
                if value.conversion == 114:
                    item = repr(item)
                elif value.conversion == 115:
                    item = str(item)
                specification = (_literal_value(value.format_spec, bindings)
                                 if value.format_spec is not None else "")
                result.append(format(item, specification))
            else:
                raise ValueError("source is assembled at run time")
        return "".join(result)
    raise ValueError("source is assembled at run time")


#: The field Python 3.12 added to nodes 3.11 already parses: PEP 695's type parameters on function and class
#: definitions.  A 3.11 parse has no such field, so its ``ast.dump`` left out the ``type_params=[]`` the 3.12
#: form shows.
_FIELD_ADDED_IN_3_12 = {"FunctionDef": "type_params", "AsyncFunctionDef": "type_params",
                        "ClassDef": "type_params"}


def _dump_as_3_12(node) -> str:
    """``ast.dump(node, include_attributes=False)`` as Python 3.12 writes it, on Python 3.11.

    The same walk as 3.12's ``ast.dump`` with no indent: every field by name, a field the node lacks left
    out, an optional field holding None left out, empty lists shown, and the PEP 695 ``type_params`` of a
    function or class definition shown as ``[]`` (no 3.11 source can have type parameters).
    """
    if isinstance(node, ast.AST):
        cls = type(node)
        added = _FIELD_ADDED_IN_3_12.get(cls.__name__)
        fields = cls._fields + ((added,) if added and added not in cls._fields else ())
        args = []
        for name in fields:
            try:
                value = getattr(node, name)
            except AttributeError:
                if name != added:
                    continue
                value = []
            if value is None and getattr(cls, name, ...) is None:
                continue
            args.append(f"{name}={_dump_as_3_12(value)}")
        return f"{cls.__name__}({', '.join(args)})"
    if isinstance(node, list):
        return "[" + ", ".join(_dump_as_3_12(item) for item in node) + "]"
    return repr(node)


def _ast_sha256(node: ast.AST) -> str:
    """sha256 of a node's AST dump, the same on every Python this repository runs.

    Python 3.13 made ``ast.dump`` leave out empty list fields unless
    ``show_empty=True``, so the same source hashed differently under 3.12 and
    3.14: a baseline written under one interpreter failed the audit binding
    under the other for 232 unchanged compile sites, and the ten-character
    unit keys taken from these hashes no longer matched their sites.  The
    3.12 form (every field shown) is the recorded one.  Python 3.11, the
    public CI's interpreter and the floor of ``requires-python``, has no
    ``type_params`` field, so its dump of every function differed too: the
    public cpu job failed the audit binding on all 268 compile sites of
    3.0.11 with no source changed.  There the 3.12 form is written by hand.
    """
    if sys.version_info < (3, 12):
        return hashlib.sha256(_dump_as_3_12(node).encode()).hexdigest()
    extra = {"show_empty": True} if sys.version_info >= (3, 13) else {}
    return hashlib.sha256(ast.dump(node, include_attributes=False, **extra).encode()).hexdigest()


#: Recast WOOF: the engine's spelling of a renamed module (the package woof -> gpuwm, settings WOOF_ -> GPUWM_,
#: the brand WOOF-ArWen -> ArWen), the three name rules the assembly's rename applies to the engine's Python.
_WOOF_WORD = re.compile(r"(?<![\w-])woof\b")
_WOOF_SETTING = re.compile(r"(?<![A-Za-z0-9_])WOOF_")
_WOOF_BRAND = re.compile(r"\b(?:(a) )?WOOF-ArWen\b")


def _engine_spelling(source: str) -> str:
    """Recast WOOF: a renamed module read back as the engine wrote it, for the site and literal hashes.

    The baseline's compile-site hashes (an AST dump of the call and of its factory) and literal digests are the
    engine's, and the unit keys of the compiled audit are cut from them.  WOOF's rename moves only names in these
    modules (an import of woof.core, a WOOF_ setting, a module path in a CUDA comment), so each hash is taken on
    the module read back in the engine's spelling: an edit of arithmetic, options or any other byte still changes
    it.  File digests (python_compiler_files, cuda_files) stay on the bytes WOOF ships; the assembly re-pins those.
    """
    source = _WOOF_WORD.sub("gpuwm", source)
    source = _WOOF_SETTING.sub("GPUWM_", source)
    return _WOOF_BRAND.sub(lambda m: "an ArWen" if m.group(1) else "ArWen", source)


def _folded_component(package: Path, path: Path) -> bool:
    """Recast WOOF: woof/hex is gpuwm-hex folded into the package; the engine's audit binds the engine's sources
    (its tree holds hex as a separate package), so hex's files are not part of this inventory."""
    return path.relative_to(package).parts[:1] == ("hex",)


def inventory(root: Path) -> dict:
    """Name every CUDA file, literal and compile site without importing CuPy."""
    package = Path(root) / "woof"
    cuda_files, literals, constructors, compiler_files = [], [], [], []
    for path in sorted(package.rglob("*")):
        if _folded_component(package, path):
            continue
        if path.suffix in (".cu", ".cuh"):
            source = path.read_text(encoding="utf-8")
            cuda_files.append({"file": path.relative_to(root).as_posix(),
                               "sha256": hashlib.sha256(source.encode()).hexdigest(),
                               "lines": len(source.splitlines()),
                               "pinned_intrinsics": len(_PINNED.findall(source))})
    for path in sorted(package.rglob("*.py")):
        if _folded_component(package, path):
            continue
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(path))
        label = path.relative_to(root).as_posix()
        # Recast WOOF: each node's twin in the engine's spelling, whose dump is the hash the baseline records
        pairs = list(zip(ast.walk(tree), ast.walk(ast.parse(_engine_spelling(source), filename=str(path)))))
        if any(type(a) is not type(b) for a, b in pairs) or len(pairs) != sum(1 for _ in ast.walk(tree)):
            raise ValueError(f"{label}: the engine's spelling changes the module's structure")
        engine = {id(a): b for a, b in pairs}
        if (_CUDA_DECLARATION.search(source)
                or any(re.search(r"\b" + re.escape(name) + r"\s*\(", source)
                       for name in _CONSTRUCTORS)):
            compiler_files.append({"file": label,
                                   "sha256": hashlib.sha256(source.encode()).hexdigest()})
        bindings = {}
        # Only module assignments are safe to resolve statically. Reusing a
        # local name from another function would silently invent a source.
        for statement in tree.body:
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                targets = (statement.targets if isinstance(statement, ast.Assign)
                           else [statement.target])
                try:
                    value = _literal_value(statement.value, bindings)
                except (KeyError, ValueError, TypeError):
                    continue
                for target in targets:
                    if isinstance(target, ast.Name):
                        bindings[target.id] = value
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and _CUDA_DECLARATION.search(node.value)):
                literals.append({"file": label, "line": node.lineno,
                                 "sha256": hashlib.sha256(_WOOF_WORD.sub("gpuwm", node.value).encode()).hexdigest(),
                                 "pinned_intrinsics": len(_PINNED.findall(node.value)),
                                 "source": node.value})
            if not isinstance(node, ast.Call):
                continue
            name = (node.func.attr if isinstance(node.func, ast.Attribute)
                    else node.func.id if isinstance(node.func, ast.Name) else "")
            if name not in _CONSTRUCTORS:
                continue
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            source_node = keywords.get("code", keywords.get("source"))
            if source_node is None and node.args:
                source_node = node.args[0]
            option_node = keywords.get("options")
            if option_node is None and name in ("compile_program", "compile_using_nvrtc"):
                option_node = node.args[1] if len(node.args) > 1 else None
            record = {"file": label, "line": node.lineno, "constructor": name,
                      "source_expression": ast.unparse(source_node) if source_node else "",
                      "status": "unresolved",
                      "call_sha256": _ast_sha256(engine[id(node)])}
            scopes = [scope for scope in ast.walk(tree)
                      if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                      and scope.lineno <= node.lineno <= scope.end_lineno]
            scope = min(scopes, key=lambda item: item.end_lineno - item.lineno) if scopes else None
            record["factory"] = scope.name if scope else "<module>"
            record["factory_sha256"] = _ast_sha256(engine[id(scope if scope else node)])
            local_bindings = dict(bindings)
            if scope is not None:
                # Resolve local literal assignments in source order. Unknown
                # assignments remove a binding, preventing stale guesses.
                for statement in scope.body:
                    if statement.lineno >= node.lineno:
                        break
                    if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                        continue
                    targets = (statement.targets if isinstance(statement, ast.Assign)
                               else [statement.target])
                    try:
                        value = _literal_value(statement.value, local_bindings)
                    except (KeyError, ValueError, TypeError):
                        for target in targets:
                            if isinstance(target, ast.Name):
                                local_bindings.pop(target.id, None)
                        continue
                    for target in targets:
                        if isinstance(target, ast.Name):
                            local_bindings[target.id] = value
            if name == "ElementwiseKernel" and len(node.args) >= 4:
                try:
                    record["elementwise"] = {
                        "in_params": _literal_value(node.args[0], local_bindings),
                        "out_params": _literal_value(node.args[1], local_bindings),
                        "operation": _literal_value(node.args[2], local_bindings),
                        "name": _literal_value(node.args[3], local_bindings),
                        "preamble": _literal_value(keywords["preamble"], local_bindings) if "preamble" in keywords else "",
                        "options": list(_literal_value(option_node, local_bindings) if option_node else ()),
                    }
                except (KeyError, ValueError, TypeError):
                    record.pop("elementwise", None)
            try:
                code = _literal_value(source_node, local_bindings)
                options = _literal_value(option_node, local_bindings) if option_node else ()
                if not isinstance(code, str) or not _CUDA_DECLARATION.search(code):
                    raise ValueError("not a complete CUDA literal")
                if not isinstance(options, tuple) or not all(isinstance(x, str) for x in options):
                    raise ValueError("options are assembled at run time")
                record.update(status="resolved_literal", source=code, options=list(options),
                              sha256=hashlib.sha256(code.encode()).hexdigest())
            except (KeyError, ValueError, TypeError):
                pass
            constructors.append(record)
    return {"cuda_files": cuda_files, "python_cuda_literals": literals,
            "python_compiler_files": compiler_files,
            "compile_sites": constructors,
            "counts": {"cuda_files": len(cuda_files), "python_cuda_literals": len(literals),
                       "python_compiler_files": len(compiler_files),
                       "compile_sites": len(constructors),
                       "resolved_literal_sites": sum(x["status"] == "resolved_literal"
                                                      for x in constructors)}}


def source_units(root: Path, *, captures: Path | None = None) -> tuple[list[Unit], dict]:
    """Existing exact-source factories, resolved literals and runtime captures.

    The inventory preserves unresolved constructors. A capture binds every
    source byte and effective option; it is required for dynamic template
    coverage. Captures are JSON containing {units:[{key,source,options}]}.
    """
    stock = production_units(root)
    # These files are components, not the sources their runtime compiles.
    # Their real factories are included by composed_units. Compiling a
    # fragment without its defines/libm creates false coverage and errors.
    # acm2pbl.cu takes its constants, block size and arithmetic macros from
    # woof/core/acm2pbl.py's module_source; alone it fails with ACM_RIC undefined.
    # The units after "urban_bep_bem" are compiled by their own factories
    # (headers, integer tiers, macros or no shared preamble); alone each
    # fails to compile (EEPS_NZ, gfk_*, GB_LITERAL_*, SL_EXP, an unspliced
    # #include, the reservoir header, the snow tables, TD_KMAX, the
    # preamble's own macros).  composed_units compiles what runs.
    fragments = {"acm2pbl", "p3", "p3_zdiag", "fast_sbm", "rrtmg_lw", "rrtmg_sw", "terrain_drag", "urban_bep_bem",
                 "eeps", "etanew", "gbmpbl", "mynnsfc_b66187f", "nextgen_cfe", "nextgen_reservoirs",
                 "snow_lap", "snow_papers", "terrain_drag_gwdo480", "vortex_init",
                 "rrtmg_lw_chain", "rrtmg_lw_chain_coalesced", "rrtmg_lw_zbatched",
                 "rrtmg_lw_taugb02_10_11_12", "rrtmg_lw_taugb03_05",
                 "rrtmg_lw_taugb06_09", "rrtmg_lw_taugb13_16",
                 # Appended to a whole module and compiled with it, never alone: the
                 # GPUWM_RRTMG_FAST shortwave and longwave kernels (rrtmg_fast.sw_fast_source /
                 # lw_fast_source) and the default cloudy-columns McICA walk, compiled after
                 # rrtmg_mcica_wrf.cu (rrtmg_mcica._mcica_cloudy_module).  composed_units
                 # compiles each as it runs.
                 "rrtmg_fast_lw", "rrtmg_fast_sw", "rrtmg_mcica_cloudy",
                 # The dycore switches' fragments (woof.core.dycore_fast.unit_source appends
                 # each to its ordinary unit); composed_units compiles them as they run.
                 "smag_deform_fast", "pd_advection_fast", "dycore_slow_fast", "eos_fast",
                 # GPUWM_OPEN_PD_FCT's fragment (woof.core.open_pd_fct.unit_source appends it to
                 # pd_advection); composed_units compiles it as it runs.
                 "open_pd_fct",
                 # Appended to rrtmg_mcica_wrf.cu (rrtmg_mcica._mcica_overlap_kernel) and to the divided
                 # pd_advection and lbc_state units (scalar_pack.unit_source); composed_units has both.
                 "rrtmg_mcica_overlap", "scalar_pack",
                 # The 3.0.12 nest and relaxation kernels, composed after lbc_state.cu
                 # (woof.core.lbc_nest_units) and nest.cu (woof.core.nest_interp's FORCE
                 # module); composed_units compiles them as they run.
                 "lbc_nest", "nest_force",
                 # GFS v17 (experimental, opt-in): woof.core.gfs_radiation_inputs._module and
                 # woof.gfs_v17_start._module compile these without the shared preamble, with their own
                 # REAL defines (and, strict, the glibc_flt64.cuh header); composed_units takes both from
                 # the factories themselves, one unit per precision.
                 "gfs_radiation_inputs", "gfs_v17_start"}
    direct = {"rrtmg_legacy_prep", "rrtmg_legacy_adapter", "rrtmg_mcica_wrf", "ruc_spp"}
    stock = [unit for unit in stock
             if unit.key not in {"kernels:" + name for name in fragments | direct}]
    source_inventory = inventory(root)
    seen = {(unit.source, unit.options) for unit in stock}
    for record in source_inventory["compile_sites"]:
        if record["status"] != "resolved_literal":
            continue
        # A template whose constants are filled in at import is not a compile request; composed_units
        # takes the finished text (woof.ensemble.gust).
        if re.search(r"@[A-Z][A-Z0-9_]*@", record["source"]):
            continue
        options = tuple(record["options"])
        # The literal RawModule and RawKernel route adds FTZ at runtime.
        if record["constructor"] in ("RawModule", "RawKernel"):
            options += ("-ftz=true", "--device-as-default-execution-space")
        identity = (record["source"], options)
        if identity in seen:
            continue
        key = f"literal:{record['file']}:{record['line']}"
        stock.append(Unit(key, record["source"], options,
                          [(1, record["file"], record["line"])]))
        seen.add(identity)
    if captures is not None:
        data = json.loads(Path(captures).read_text(encoding="utf-8"))
        source_inventory["captures"] = []
        for record in data["units"]:
            if not record["source"].strip():
                source_inventory["captures"].append({"key": record["key"], "status": "empty_compiler_probe"})
                continue
            options = tuple(record["options"])
            identity = (record["source"], options)
            if identity in seen:
                source_inventory["captures"].append({"key": record["key"], "status": "duplicate_source_options"})
                continue
            stock.append(Unit("captured:" + record["key"], record["source"], options))
            source_inventory["captures"].append({"key": record["key"], "status": "compiled_source",
                                                  "source_sha256": hashlib.sha256(record["source"].encode()).hexdigest()})
            seen.add(identity)
    return stock, source_inventory


def composed_units(root: Path) -> list[Unit]:
    """Runtime compositions that cannot be compiled as standalone CUDA files.

    These factories run on the CPU. Their imported package must be the tree
    being checked, so a nearby installed wheel cannot supply another source.
    """
    root = Path(root).resolve()

    def module(name):
        value = importlib.import_module("woof.core." + name)
        if not Path(value.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"source factory {name} was imported outside the checked tree")
        return value

    from woof.core.kernels import module_source
    kdir = root / "woof" / "core" / "kernels"
    lw = module("rrtmg_lw")
    sw = module("rrtmg_sw")
    _, sw_defines = sw._pack_cuda_tables(sw.load_sw_tables())
    terrain = module("terrain_drag")
    bem = module("urban_bem")
    mosaic = module("noah_mosaic")
    acm2 = module("acm2pbl")
    nt = module("ntiedtke_fused")
    sfc = module("noah_sfcdiags")
    p3 = module("p3_device")
    fsbm = module("fast_sbm_cuda")
    # The direct FAST_SBM compiler resolves these quoted headers through -I.
    # Expand them here so the receipt binds their bytes without a host path.
    fsbm_source = (kdir / "fast_sbm.cu").read_text(encoding="utf-8")
    fsbm_source = re.sub(r'^#include "([^"]+)"$',
                         lambda match: (kdir / match[1]).read_text(encoding="utf-8"),
                         fsbm_source, flags=re.MULTILINE)
    units = [
        Unit("composed:noah_sfcdiags", sfc._source(), ()),
        Unit("composed:fast_sbm", fsbm_source, tuple(fsbm.CUDA_OPTIONS)),
        Unit("composed:p3_reflectivity", p3.p3_reflectivity_source(kernel_dir=kdir),
             tuple(p3.DEFAULT_OPTIONS)),
        Unit("composed:rrtmg_lw", lw._gpu_source(), ("-std=c++17", "--ftz=false")),
        Unit("composed:rrtmg_sw", sw_defines + (kdir / "rrtmg_sw.cu").read_text(encoding="utf-8"),
             ("-std=c++17", "--ftz=false")),
        Unit("composed:acm2pbl", acm2.module_source(), tuple(acm2.MODULE_OPTIONS)),
        Unit("composed:terrain_drag", terrain.module_source(), tuple(terrain.MODULE_OPTIONS)),
        Unit("composed:urban_bem", bem.module_source(), tuple(bem.MODULE_OPTIONS)),
        Unit("composed:noah_mosaic", module_source("noah_mosaic", kernel_dir=kdir),
             tuple(mosaic.MOSAIC_NVRTC_OPTIONS)),
        Unit("composed:noah_mosaic_ucm", mosaic.mosaic_ucm_source(),
             tuple(mosaic.MOSAIC_NVRTC_OPTIONS)),
        Unit("composed:ntiedtke_fused", nt.source_plan()[0], ("-std=c++17",)),
        Unit("composed:nest", module_source("nest", kernel_dir=kdir),
             ("-std=c++17", "-fmad=false")),
    ]
    for name in ("rrtmg_legacy_prep", "rrtmg_legacy_adapter", "rrtmg_mcica_wrf"):
        units.append(Unit("direct:" + name,
                          (kdir / f"{name}.cu").read_text(encoding="utf-8"),
                          ("-std=c++17", "--ftz=false")))
    # The default cloudy-columns McICA module and GPUWM_RRTMG_FAST's two modules (opt-in), each
    # assembled the way its compile site assembles it.
    fast = module("rrtmg_fast")
    units += [
        Unit("direct:rrtmg_mcica_cloudy",
             (kdir / "rrtmg_mcica_wrf.cu").read_text(encoding="utf-8") + "\n"
             + (kdir / "rrtmg_mcica_cloudy.cu").read_text(encoding="utf-8"),
             ("-std=c++17", "--ftz=false")),
        Unit("direct:rrtmg_mcica_overlap",
             (kdir / "rrtmg_mcica_wrf.cu").read_text(encoding="utf-8") + "\n"
             + (kdir / "rrtmg_mcica_overlap.cu").read_text(encoding="utf-8"),
             ("-std=c++17", "--ftz=false")),
        Unit("composed:rrtmg_lw_fast", fast.lw_fast_source(lw._gpu_source()),
             ("-std=c++17", "--ftz=false")),
        Unit("composed:rrtmg_sw_fast",
             fast.sw_fast_source(sw_defines + (kdir / "rrtmg_sw.cu").read_text(encoding="utf-8")),
             ("-std=c++17", "--ftz=false")),
    ]
    # The opt-in dycore and Thompson units, composed and compiled outside the shared loader with
    # the ordinary units' RawModule-route options (woof.core.dycore_fast, thompson_fast_pow).
    dyfast, fastpow = module("dycore_fast"), module("thompson_fast_pow")
    units += [Unit(f"composed:{name}", dyfast.unit_source(name),
                   tuple(dyfast.FAST_UNIT_OPTIONS) + RAW_MODULE_ROUTE_OPTIONS[1:])
              for name in ("pd_advection_fast", "smag_deform_fast", "dycore_slow_fast", "eos_fast")]
    # ArWen+'s packed scalars, at the limiter's three to a launch (woof.core.scalar_pack._kernel).
    pack = module("scalar_pack")
    units.append(Unit(f"composed:scalar_pack[{pack.LIMITER_MAX}]", pack.unit_source(),
                      tuple(dyfast.FAST_UNIT_OPTIONS) + (f"-DPACK_N={pack.LIMITER_MAX}",)
                      + RAW_MODULE_ROUTE_OPTIONS[1:]))
    open_fct = module("open_pd_fct")
    units.append(Unit(f"composed:{open_fct.UNIT}", open_fct.unit_source(),
                      tuple(dyfast.FAST_UNIT_OPTIONS) + RAW_MODULE_ROUTE_OPTIONS[1:]))
    units += [Unit(f"composed:{name}", fastpow.unit_source(name),
                   tuple(fastpow.OPTIONS) + RAW_MODULE_ROUTE_OPTIONS[1:])
              for name in (fastpow.UNIT, fastpow.F32_UNIT)]
    # The 3.0.12 lateral-boundary and FORCE units (default outside strict numerics), the
    # GPUWM_NEST_FAST_INTERP module and WOOF_REGIONAL_FAST_LIBM's nest edge module (opt-in).
    lbc_nest, nest_interp, transition = (module("lbc_nest_units"), module("nest_interp"),
                                         module("microphysics_transition"))
    units.append(Unit(f"composed:{lbc_nest.UNIT}", lbc_nest.unit_source(),
                      tuple(lbc_nest.OPTIONS) + RAW_MODULE_ROUTE_OPTIONS[1:]))
    for fast in (False, True):
        source, options = nest_interp.force_module_source(fast)
        units.append(Unit("composed:nest_force" + ("_fast_interp" if fast else ""), source,
                          tuple(options)))
    units.append(Unit("composed:nest_microphysics_fast", transition.fast_edge_source(),
                      tuple(transition.FAST_EDGE_OPTIONS) + RAW_MODULE_ROUTE_OPTIONS[1:]))
    ruc = module("ruc_spp")
    units.append(Unit("direct:ruc_spp", (kdir / "ruc_spp.cu").read_text(encoding="utf-8"),
                      tuple(ruc.MODULE_OPTIONS)))

    def package(name):
        value = importlib.import_module("woof." + name)
        if not Path(value.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"source factory {name} was imported outside the checked tree")
        return value

    # Units each factory compiles itself (see source_units' fragments), in
    # this process's numerics (fast unless GPUWM_NUMERICS says strict).
    from woof.core.kernels import module_options, module_source_int_defines
    from woof.numerics import is_strict
    eta, gbm, sl = module("etanew"), module("gbmpbl"), module("mynnsfc_b66187f")
    cfe, reservoirs = package("hydro.cfe"), package("hydro.reservoirs")
    gust = package("ensemble.gust")
    units.append(Unit("composed:ensemble_gust", gust.SOURCE, tuple(gust.KERNEL_OPTIONS) + RAW_MODULE_ROUTE_OPTIONS))
    papers = (kdir / "snow_papers.cu").read_text(encoding="utf-8")
    # woof.hydro.cfe._compile_cfe and woof.hydro.reservoirs.compile_unit.
    strict_ieee = ("--fmad=false", "--prec-div=true", "--prec-sqrt=true") if is_strict() else ()
    units += [
        # EEPS compiles one image per column depth; 50 levels is one tier.
        Unit("composed:eeps[EEPS_NZ=50]",
             module_source_int_defines("eeps", (("EEPS_NZ", 50),), kernel_dir=kdir),
             tuple(module_options("eeps"))),
        Unit("composed:etanew", eta.module_source(), tuple(eta.module_options())),
        Unit("composed:gbmpbl", gbm.compile_source(cooperative=True), tuple(gbm.MODULE_OPTIONS)),
        Unit("composed:gbmpbl_paired", gbm.compile_source(cooperative=False),
             tuple(gbm.MODULE_OPTIONS)),
        Unit("composed:mynnsfc_b66187f", sl.module_source(), tuple(sl.OPTIONS)),
        Unit("composed:nextgen_cfe", cfe._cfe_source()[1],
             ("-std=c++17", "--ftz=false") + strict_ieee),
        Unit("composed:nextgen_reservoirs", reservoirs.kernel_source(None),
             ("--std=c++17", "--ftz=false") + strict_ieee),
        Unit("composed:snow_papers", papers, ("-std=c++17", "--ftz=false")),
        Unit("composed:snow_lap", papers + "\n" + (kdir / "snow_lap.cu").read_text(encoding="utf-8"),
             ("-std=c++17", "--ftz=false")),
        Unit("composed:terrain_drag_gwdo480", terrain.gwdo480_module_source(),
             tuple(terrain.MODULE_OPTIONS)),
        # woof/tc/vortex.py: the bare file through cupy.RawModule, whose
        # route adds -ftz=true.
        Unit("composed:vortex_init", (kdir / "vortex_init.cu").read_text(encoding="utf-8"),
             ("--std=c++17", "-ftz=true", "--device-as-default-execution-space")),
    ]
    # GFS v17 (experimental, opt-in): the source and options each factory hands cupy.RawModule, read
    # by running the factory itself against a recording RawModule, one unit per precision it builds.
    radiation_inputs, start = module("gfs_radiation_inputs"), package("gfs_v17_start")
    for label, fast in (("fast", True), ("strict", False)):
        source, options = raw_module_request(radiation_inputs._module, fast, cupy_holder=radiation_inputs)
        units.append(Unit(f"composed:gfs_radiation_inputs[{label}]", source,
                          options + RAW_MODULE_ROUTE_OPTIONS))
    for precision in ("double", "float"):
        source, options = raw_module_request(start._module, precision)
        units.append(Unit(f"composed:gfs_v17_start[{precision}]", source,
                          options + RAW_MODULE_ROUTE_OPTIONS))
    return units


#: What CuPy's RawModule route appends after a module's own options (cupy.cuda.compiler
#: _compile_with_cache_cuda adds -ftz=true; the literal sites above are compiled the same way).
RAW_MODULE_ROUTE_OPTIONS = ("-ftz=true", "--device-as-default-execution-space")


def raw_module_request(factory, *arguments, cupy_holder=None) -> tuple[str, tuple[str, ...]]:
    """The (source, options) one ``cupy.RawModule`` call in ``factory(*arguments)`` receives.

    The factory runs with a recording stand-in for CuPy (its module attribute ``cp`` when
    ``cupy_holder`` is given, else the ``cupy`` import) and without the kernel manifest, so no
    device is opened and nothing is compiled; the unit is the compile request that runs.
    """
    import types
    # The submodule itself: the package exports a function of the same name.
    kernel_manifest = importlib.import_module("woof.certify.kernel_manifest")

    requests = []

    def raw_module(code=None, options=(), **_keywords):
        requests.append((code, tuple(options)))
        return object()

    stand_in = types.SimpleNamespace(RawModule=raw_module)
    saved_import = sys.modules.get("cupy")
    saved_record = kernel_manifest.record_module
    saved_holder = getattr(cupy_holder, "cp", None) if cupy_holder is not None else None
    sys.modules["cupy"] = stand_in
    kernel_manifest.record_module = lambda *args, **kwargs: None
    if cupy_holder is not None:
        cupy_holder.cp = stand_in
    try:
        factory(*arguments)
    finally:
        if saved_import is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = saved_import
        kernel_manifest.record_module = saved_record
        if cupy_holder is not None:
            cupy_holder.cp = saved_holder
    if len(requests) != 1:
        raise RuntimeError(f"{factory.__module__}.{factory.__name__} made {len(requests)} RawModule requests, not one")
    source, options = requests[0]
    if not isinstance(source, str) or not _CUDA_DECLARATION.search(source):
        raise RuntimeError(f"{factory.__module__}.{factory.__name__} handed RawModule no CUDA source")
    return source, options


def _terminated(operation: str) -> str:
    """CuPy's template closes an operation with ``;``, so a factory may end
    its operation without one (microphysics_transition._carry_number_field);
    the probe adds it only then, keeping every other probe's bytes."""
    text = operation.rstrip()
    return operation if text.endswith((";", "}")) else operation + ";"


def elementwise_operation_unit(key, kernel, options=()) -> Unit:
    """Compile an operation in a typed scalar entry without opening a device.

    This preserves the factory's floating expressions. It is an operation
    probe, not a capture of CuPy's indexing wrapper or reduction schedule.
    Exact generated compiler inputs come from capture_compiler_sources.
    """
    parameters, setup, stores = [], [], []
    for parameter in kernel.in_params + kernel.out_params:
        name, ctype = parameter.name, parameter.ctype
        if parameter.raw:
            parameters.append(("const " if parameter.is_const else "") + ctype + "* " + name)
        elif parameter.is_const:
            parameters.append(ctype + " " + name)
        else:
            parameters.append(ctype + "* output_" + name)
            setup.append(ctype + " " + name + ";")
            stores.append("output_" + name + "[i] = " + name + ";")
    # Every further type letter an operation names is 32-bit too, as T is.
    letters = sorted({p.ctype for p in kernel.in_params + kernel.out_params
                      if re.fullmatch(r"[A-Z]", p.ctype)} - {"T"})
    source = ("typedef float T;\n" + "".join(f"typedef float {x};\n" for x in letters) + kernel.preamble
              + '\nextern "C" __global__ void operation_probe('
              + ", ".join(parameters) + ") {\n"
              + "const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
              + "\n".join(setup) + "\n" + _terminated(kernel.operation) + "\n"
              + "\n".join(stores) + "\n}\n")
    return Unit("operation:" + key, source, tuple(options) + ("-std=c++17", "-ftz=true"))


def operation_units(root: Path) -> list[Unit]:
    """All arithmetic variants of current ElementwiseKernel factories."""
    import itertools
    def module(name):
        value = importlib.import_module("woof.core." + name)
        if not Path(value.__file__).resolve().is_relative_to(Path(root).resolve()):
            raise RuntimeError(f"operation factory {name} is outside the checked tree")
        return value
    dycore, moist, morrison = (module(name) for name in ("dycore", "moist", "morrison"))
    units = [elementwise_operation_unit("morrison", morrison._prepare_fields)]
    import cupy as cp
    for record in inventory(Path(root))["compile_sites"]:
        if "elementwise" not in record:
            continue
        values = record["elementwise"]
        if "_ind" in values["operation"]:
            # Exact CuPy indexers are handled by run-source captures.
            continue
        kernel = cp.ElementwiseKernel(values["in_params"], values["out_params"], values["operation"],
                                      values["name"], preamble=values["preamble"],
                                      options=tuple(values["options"]))
        unit = elementwise_operation_unit(f"{record['file']}:{record['factory']}[{record['call_sha256'][:10]}]", kernel,
                                          tuple(values["options"]))
        if unit.source not in {item.source for item in units}:
            units.append(unit)
    for mapped in (False, True):
        units.append(elementwise_operation_unit(f"omega[map={int(mapped)}]",
                                                dycore._omega_column_kernel(mapped), ("-fmad=false",)))
        for reciprocal in (False, True):
            units.append(elementwise_operation_unit(
                f"momentum[map={int(mapped)},reciprocal={int(reciprocal)}]",
                dycore._couple_momentum_kernel(mapped, reciprocal), ("-fmad=false",)))
    for flags in itertools.product((False, True), repeat=4):
        units.append(elementwise_operation_unit("scalar_update[" + ",".join(str(int(x)) for x in flags) + "]",
                                                moist._update_scalar_kernel(*flags), ("-fmad=false",)))
    # Validation factories generate integer flags. Their predicate and size
    # specializations are still inventoried and target-compiled.
    mynn, ruc = module("mynn_pbl_gpu"), module("ruc_gpu")
    for count in (1, 16):
        for predicate in mynn._VALIDATION_PREDICATES:
            kernel = mynn._validation_batch_kernel.__wrapped__(predicate, count)
            units.append(Unit(f"factory:mynn_validation[{predicate},{count}]", kernel.code,
                              tuple(kernel.options) + ("-ftz=true",)))
        kernel = ruc._validation_scan_kernel.__wrapped__(count)
        units.append(Unit(f"factory:ruc_validation[{count}]", kernel.code,
                          tuple(kernel.options) + ("-ftz=true",)))
    return units


@contextmanager
def capture_compiler_sources(destination: Path, compiler=None):
    """Capture the actual CUDA inputs of a real run, including cache hits.

    Arithmetic options and sources are passed through unchanged. Cache
    requests carry the RawKernel/RawModule route's implicit FTZ. The final
    NVRTC program hook also records direct compiles and generated CuPy kernels.
    A capture describes the exercised configuration, not every engine option.
    The hooks are removed on exit, including when the run raises an exception.
    """
    if compiler is None:
        from cupy.cuda import compiler
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    original_cache = compiler._compile_with_cache_cuda
    original_program = compiler._NVRTCProgram.compile
    units, lock = {}, threading.Lock()

    def record(source, options, route):
        options = tuple(str(option) for option in options)
        if not any(option.lstrip("-").startswith("ftz=") for option in options):
            options += (("-ftz=true",) if route == "cache_request" else ("-ftz=false",))
        if route == "cache_request" and "--device-as-default-execution-space" not in options:
            options += ("--device-as-default-execution-space",)
        # One actual source/options pair is one unit. Keep architecture in
        # the capture for evidence; the target comparator replaces it later.
        identity = hashlib.sha256((source + "\0" + repr(options)).encode()).hexdigest()
        with lock:
            units[identity] = {"key": identity[:16], "source": source,
                               "options": list(options), "route": route,
                               "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
            destination.write_text(json.dumps({"units": list(units.values())}, indent=1) + "\n",
                                   encoding="utf-8")

    @functools.wraps(original_cache)
    def cached(source, options, *args, **kwargs):
        record(source, options, "cache_request")
        return original_cache(source, options, *args, **kwargs)

    @functools.wraps(original_program)
    def program(self, options=(), log_stream=None):
        record(self.src, options, "nvrtc_compile")
        return original_program(self, options, log_stream)

    compiler._compile_with_cache_cuda = cached
    compiler._NVRTCProgram.compile = program
    try:
        yield
    finally:
        compiler._compile_with_cache_cuda = original_cache
        compiler._NVRTCProgram.compile = original_program


def _options(unit: Unit, arch: int) -> tuple[str, ...]:
    from woof.cuda_subnormals import effective_options
    options = tuple(option for option in unit.options
                    if not option.startswith(("-arch=", "--gpu-architecture=")))
    options = effective_options(unit.source, options)
    if not any(option.lstrip("-").startswith("ftz=") for option in options):
        options += ("-ftz=true",)
    if "--device-as-default-execution-space" not in options:
        options += ("--device-as-default-execution-space",)
    return options + ("-lineinfo", f"-arch=compute_{arch}")


def compare_unit(unit: Unit, arches: Iterable[int] = DEFAULT_ARCHITECTURES,
                 *, keep_ptx: Path | None = None, nvrtc_library: Path | None = None,
                 nvdisasm: Path | None = None, native_only: bool = False,
                 native_temp_ledger: Path | None = None) -> dict:
    """Compile and compare the same source/options on every requested target."""
    arches = tuple(arches)
    if len(arches) < 2:
        raise ValueError("rounding comparison requires at least two targets")
    if native_only and (nvrtc_library is None or nvdisasm is None):
        raise ValueError("native-only comparison requires the NVRTC library and nvdisasm")
    signatures, dataflow, native, native_dataflow = {}, {}, {}, {}
    compiled, errors, native_errors = {}, {}, {}
    for arch in arches:
        try:
            ptx = "" if native_only else compile_ptx(unit.source, _options(unit, arch))
            signatures[arch] = {} if native_only else floating_signatures(ptx, unit.source)
            dataflow[arch] = {} if native_only else ptx_dataflow_signatures(ptx, source_statement_lines(unit.source))
            compiled[str(arch)] = {"ptx_sha256": None if native_only else hashlib.sha256(ptx.encode()).hexdigest(),
                                  "ptx_status": "not_requested" if native_only else "compiled",
                                  "floating_sites": len(signatures[arch]),
                                  "options": list(_options(unit, arch))}
            if keep_ptx is not None:
                path = Path(keep_ptx)
                path.mkdir(parents=True, exist_ok=True)
                key = re.sub(r"[^a-zA-Z0-9_.-]", "_", unit.key)
                if not native_only:
                    (path / f"{key}.compute_{arch}.ptx").write_text(ptx, encoding="utf-8")
            if nvrtc_library is not None and nvdisasm is not None:
                try:
                    native_options = tuple(option.replace(f"-arch=compute_{arch}", f"-arch=sm_{arch}")
                                           for option in _options(unit, arch))
                    sass, binary = compile_sass(unit.source, native_options, nvrtc_library=nvrtc_library,
                                               nvdisasm=nvdisasm, return_metadata=True,
                                               deletion_ledger=native_temp_ledger)
                    native[arch] = {Location(*key): value for key, value in
                                    sass_floating_signatures(sass, source_statement_lines(unit.source)).items()}
                    native_dataflow[arch] = sass_dataflow_signatures(sass, source_statement_lines(unit.source))
                    compiled[str(arch)]["sass_sha256"] = hashlib.sha256(sass.encode()).hexdigest()
                    compiled[str(arch)]["native_options"] = list(native_options)
                    compiled[str(arch)].update(binary)
                    if keep_ptx is not None:
                        (path / f"{key}.sm_{arch}.sass").write_text(sass, encoding="utf-8")
                except Exception as exc:
                    native_errors[str(arch)] = str(exc)[:2000]
        except Exception as exc:
            errors[str(arch)] = str(exc)[:2000]
    reference = 120 if 120 in signatures else next(iter(signatures), None)
    differences, expression_differences, native_differences, native_expression_differences = {}, {}, {}, {}
    for arch, signature in signatures.items():
        if arch == reference:
            continue
        rows = signature_differences(signatures[reference], signature)
        for row in rows:
            label, line = unit.locate(row["assembled_line"])
            row["file"], row["line"] = label, line
            source_lines = unit.source.splitlines()
            row["source"] = (source_lines[row["assembled_line"] - 1]
                             if 0 < row["assembled_line"] <= len(source_lines) else "")
            row["explicit_rounding_on_line"] = bool(_PINNED.search(row["source"]))
        differences[str(arch)] = rows
        expression_differences[str(arch)] = dataflow_differences(dataflow[reference], dataflow[arch])
        if reference in native and arch in native:
            native_differences[str(arch)] = signature_differences(native[reference], native[arch])
            native_expression_differences[str(arch)] = dataflow_differences(
                native_dataflow[reference], native_dataflow[arch])
    return {"unit": unit.key, "source_sha256": hashlib.sha256(unit.source.encode()).hexdigest(),
            "reference_arch": reference, "compiled": compiled, "errors": errors,
            "differences": differences, "dataflow_differences": expression_differences,
            "native_differences": native_differences, "native_errors": native_errors,
            "native_dataflow_differences": native_expression_differences,
            "dataflow_limits": "Register-definition DAGs do not solve branch joins or memory aliases; changed DAGs require review/replay.",
            "opcode_status": "different" if any(differences.values()) else "same_signatures",
            "status": ("compile_failed" if errors or native_errors else "different"
                       if (any(differences.values()) or any(expression_differences.values())
                           or any(native_differences.values()) or any(native_expression_differences.values()))
                       else "same_signatures")}


def audit_inventory(data: dict) -> dict:
    """Source-bound regression inventory, excluding unstable line numbers.

    The compile factory's AST and its module bytes bind generated arithmetic
    too. A changed or added source cannot silently inherit an old exception.
    """
    result = {}
    for category in ("cuda_files", "python_cuda_literals", "python_compiler_files", "compile_sites"):
        rows = []
        for row in data[category]:
            if category == "compile_sites":
                rows.append({key: row[key] for key in (
                    "file", "constructor", "factory", "call_sha256", "factory_sha256", "status")})
            else:
                rows.append({"file": row["file"], "sha256": row["sha256"]})
        result[category] = sorted(rows, key=lambda row: json.dumps(row, sort_keys=True))
    return result


def audit_record(row: dict) -> dict:
    """Compact signatures retain diagnostics without calling them identity.

    Native IEEE division implementations and source attribution can differ
    despite fixed arithmetic. Unresolved DAG/CFG differences stay explicit.
    They are frozen regression evidence, not reviewed numerical exceptions.
    """
    record = {"source_sha256": row["source_sha256"], "errors": row["errors"],
              "native_errors": row["native_errors"], "assessment": "static_diagnostic_only"}
    for key in ("differences", "dataflow_differences", "native_differences", "native_dataflow_differences"):
        value = row.get(key, {})
        record[key] = {
            "sha256": hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "sites": {arch: len(sites) for arch, sites in value.items()},
        }
    record["options"] = {arch: details["options"] for arch, details in row["compiled"].items()}
    record["coverage"] = "compiled" if not (row["errors"] or row["native_errors"]) else "compile_failed"
    return record


def baseline_manifest(data: dict) -> dict:
    return {"schema": 1,
            "meaning": "Frozen source and target-compiler diagnostics. This is not cross-card numerical certification.",
            "architectures": data["architectures"],
            # The signatures are this compiler's: another NVRTC schedules and contracts differently.
            "nvrtc_version": data.get("nvrtc_version"),
            "inventory": audit_inventory(data["inventory"]),
            "units": {row["unit"]: audit_record(row) for row in data["units"]}}


NATIVE_FIELDS = ("native_errors", "native_differences", "native_dataflow_differences")


def updated_baseline(previous: dict, data: dict, *, native: bool, complete: bool) -> dict:
    """The recorded baseline with this run's units and the current inventory written over it.

    Rows this run did not compile are kept as recorded, unless ``complete`` (the run compiled every
    unit), when a non-captured row the tree no longer compiles is dropped. A run without the native
    disassembler keeps a replaced row's recorded native fields only where its source and options are
    unchanged, since the native result is a function of those; a new or changed unit is then left
    with its native half not recorded, which the native audit reports until a native run fills it.
    """
    if previous["architectures"] != data["architectures"]:
        raise ValueError("an updated baseline must keep the recorded target sequence "
                         f"{previous['architectures']}, not {data['architectures']}")
    recorded, current = previous.get("nvrtc_version"), data.get("nvrtc_version")
    if not complete and recorded and current and list(recorded) != list(current):
        raise ValueError("a partial update keeps rows recorded with NVRTC "
                         f"{'.'.join(map(str, recorded))} and cannot add rows compiled with "
                         f"{'.'.join(map(str, current))}; use the recorded compiler or rerun every unit")
    manifest = baseline_manifest(data)
    units = {} if complete else dict(previous["units"])
    if complete:
        units.update({key: row for key, row in previous["units"].items() if key.startswith("captured:")})
    for key, record in manifest["units"].items():
        old = previous["units"].get(key)
        if not native:
            same = (old is not None and old["source_sha256"] == record["source_sha256"]
                    and old["options"] == record["options"])
            for field in NATIVE_FIELDS:
                # audit_record's form of a field no native compile filled
                record[field] = old[field] if same else (
                    {} if field == "native_errors"
                    else {"sha256": hashlib.sha256(b"{}").hexdigest(), "sites": {}})
            record["coverage"] = ("compiled" if not (record["errors"] or record["native_errors"])
                                  else "compile_failed")
        units[key] = record
    return dict(previous, inventory=manifest["inventory"], units=dict(sorted(units.items())),
                nvrtc_version=current or recorded)


def inventory_changes(current: dict, baseline: dict) -> list[str]:
    """Changed sources fail before a compiler result can inherit a baseline."""
    differences = []
    for category in sorted(set(current) | set(baseline)):
        expected = {json.dumps(row, sort_keys=True) for row in baseline.get(category, [])}
        actual = {json.dumps(row, sort_keys=True) for row in current.get(category, [])}
        differences.extend(f"{category}: {row}" for row in sorted(actual ^ expected))
    return differences


def public_inventory(data: dict) -> dict:
    """Keep the report bounded by omitting duplicate source text."""
    return {key: ([{k: v for k, v in row.items() if k != "source"} for row in value]
                  if isinstance(value, list) else value)
            for key, value in data.items()}


def _nvrtc_version() -> list[int] | None:
    """Installed NVRTC major/minor version without opening a CUDA device."""
    try:
        from cupy.cuda import nvrtc
        return list(nvrtc.getVersion())
    except Exception:
        return None


def select_units(units: list[Unit], patterns: list[str], *, operations: bool) -> list[Unit]:
    """The units a --unit filter names; every pattern has to name at least one.

    A pattern that named nothing used to drop out silently while another pattern matched: a native
    regeneration that listed an ElementwiseKernel operation unit without --operations recorded every
    other unit and left that row's native half empty, which the native audit then reported as changed.
    """
    unmatched = [pattern for pattern in patterns if not any(pattern in unit.key for unit in units)]
    if unmatched:
        hint = "" if operations else " (operation: units are audited only with --operations)"
        raise ValueError(f"requested unit filter matched no source: {', '.join(unmatched)}{hint}")
    return [unit for unit in units if any(pattern in unit.key for pattern in patterns)]


def _compare_job(payload):
    unit, arches, options = payload
    return compare_unit(unit, arches, **options)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--compiler-info", action="store_true", help="report NVRTC targets without opening a device")
    parser.add_argument("--unit", action="append", default=[], help="unit key substring, repeatable")
    parser.add_argument("--arch", type=int, action="append", help="NVRTC target, repeatable")
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--composed", action="store_true", help="include CPU runtime source factories")
    parser.add_argument("--operations", action="store_true", help="include typed operation probes for ElementwiseKernel variants")
    parser.add_argument("--keep-ptx", type=Path)
    parser.add_argument("--nvrtc-library", type=Path, help="NVRTC shared library for native cubin compilation")
    parser.add_argument("--nvdisasm", type=Path, help="native disassembler; requires --nvrtc-library")
    parser.add_argument("--native-only", action="store_true", help="compile native cubins without repeating PTX diagnostics")
    parser.add_argument("--workers", type=int, default=1, help="bounded CPU compiler processes (default: one)")
    parser.add_argument("--native-temp-ledger", type=Path, help="append owned temporary cubin deletions with sizes and hashes")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--write-baseline", type=Path, help="save frozen diagnostics for review; never a numerical certification")
    parser.add_argument("--update-baseline", type=Path,
                        help="write this run's units and the current inventory over a recorded baseline, keeping "
                             "the rows it did not compile (and, without --nvdisasm, unchanged rows' native half)")
    parser.add_argument("--reuse-audit", type=Path,
                        help="reuse same-source/options/target receipts from this compiler installation")
    args = parser.parse_args(argv)
    if args.compiler_info:
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
            raise RuntimeError("hide CUDA devices before querying the CPU compiler")
        try:
            from cupy.cuda import nvrtc
            print(json.dumps({"version": list(nvrtc.getVersion()),
                              "supported_architectures": list(nvrtc.getSupportedArchs())}))
        except Exception as exc:
            print(json.dumps({"unavailable": str(exc)}))
        return 0
    if args.json is None:
        parser.error("--json is required for an audit")
    if bool(args.nvrtc_library) != bool(args.nvdisasm):
        parser.error("native compilation requires both --nvrtc-library and --nvdisasm")
    if args.workers < 1:
        parser.error("--workers must be positive and capped to the available CPU quota")
    if args.inventory_only:
        data = {"inventory": public_inventory(inventory(args.root)), "units": []}
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
            raise RuntimeError("hide CUDA devices before this CPU compiler sweep")
        units, source_inventory = source_units(args.root, captures=args.captures)
        # Fragment replacement is required, not an optional coverage mode.
        units.extend(composed_units(args.root))
        if args.operations:
            units.extend(operation_units(args.root))
        if args.unit:
            units = select_units(units, args.unit, operations=args.operations)
        current_nvrtc = _nvrtc_version()
        data = {"inventory": public_inventory(source_inventory), "units": [],
                "architectures": args.arch or list(DEFAULT_ARCHITECTURES),
                "nvrtc_version": current_nvrtc,
                "interpretation": "Compiler signatures are diagnostics; equal signatures do not prove word identity."}
        options = {"keep_ptx": args.keep_ptx, "nvrtc_library": args.nvrtc_library,
                   "nvdisasm": args.nvdisasm, "native_only": args.native_only,
                   "native_temp_ledger": args.native_temp_ledger}
        reused = {}
        if args.reuse_audit:
            previous = json.loads(args.reuse_audit.read_text(encoding="utf-8"))
            if previous["architectures"] != data["architectures"]:
                raise ValueError("reused compiler receipts must have the same target sequence")
            previous_nvrtc = previous.get("nvrtc_version")
            nvrtc_matches = (
                previous_nvrtc is None
                or current_nvrtc is None
                or list(previous_nvrtc) == list(current_nvrtc)
            )
            if nvrtc_matches:
                for row in previous["units"]:
                    if row["errors"] or row["native_errors"]:
                        continue
                    reused[row["unit"]] = row

        def record(row, *, persist: bool = True):
            data["units"].append(row)
            comparison = row["native_differences"] if args.native_only else row["differences"]
            counts = {arch: len(sites) for arch, sites in comparison.items()}
            print(f"{row['unit']}: {row['status']} {counts}", flush=True)
            if persist:
                # A detached interrupted sweep retains every completed receipt.
                args.json.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

        pending_units = []
        reused_count = 0
        for unit in units:
            row = reused.get(unit.key)
            if (row is not None
                    and row["source_sha256"] == hashlib.sha256(unit.source.encode()).hexdigest()
                    and all(row["compiled"].get(str(arch), {}).get("options") == list(_options(unit, arch))
                            for arch in data["architectures"])
                    and (not args.nvdisasm or all("sass_sha256" in row["compiled"].get(str(arch), {})
                                                 for arch in data["architectures"]))):
                row = dict(row, receipt_reused=True)
                record(row, persist=False)
                reused_count += 1
            else:
                pending_units.append(unit)
        if reused_count:
            args.json.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        if args.workers == 1:
            for unit in pending_units:
                record(compare_unit(unit, data["architectures"], **options))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(_compare_job, (unit, data["architectures"], options)) for unit in pending_units]
                for future in as_completed(futures):
                    record(future.result())
        data["units"].sort(key=lambda row: row["unit"])
    args.json.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    if args.write_baseline:
        args.write_baseline.write_text(json.dumps(baseline_manifest(data), indent=1, sort_keys=True) + "\n",
                                      encoding="utf-8")
    if args.update_baseline:
        if args.inventory_only:
            parser.error("--update-baseline needs compiled units, not --inventory-only")
        previous = json.loads(args.update_baseline.read_text(encoding="utf-8"))
        merged = updated_baseline(previous, data, native=bool(args.nvdisasm),
                                  complete=not args.unit and args.operations and args.captures is None)
        args.update_baseline.write_text(json.dumps(merged, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    failed = any(row["status"] != "same_signatures" for row in data["units"])
    return 1 if failed and not args.report_only else 0


if __name__ == "__main__":
    sys.exit(main())
