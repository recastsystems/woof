"""Every leaf of the gfs_v17 host's checkpoint state has a declared class for a rank (woof.core.gfs_v17_rank_state).

What this prevents: on two cards the gfs_v17 host state carried five column counts and a drag coordinate formed from
each rank's own columns, and no place said which leaves may differ between ranks; the rank driver found them one run
at a time, each only after every history file was written. These tests read the host's source, the pool template
and the scheme metadata on the CPU and fail when

* the pool gains a leaf without a column axis that the host writes and no table of the module names;
* a count of the host's own columns is set that the module does not list (or a listed one is no longer set);
* a reduction over columns appears in the host that is not declared, or a declared whole-mesh reduction reads
  anything but the whole mesh's columns (``woof.core.gfs_v17_whole_mesh``);
* ``export_state`` gains a key the module does not class.

A write whose pool name is computed at run time is held to the functions listed in ``COMPUTED_NAME_WRITERS``.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

import woof
from woof.core import gfs_v17_rank_state as rs

PKG = Path(woof.__file__).resolve().parent
HOSTS = ("core/gfs_v17_host.py", "core/gfs_v17_pool_f32.py", "core/gfs_v17_bind.py")
HOST_CLASSES = {"core/gfs_v17_host.py": "GfsV17Host", "core/gfs_v17_pool_f32.py": "GfsV17HostF32"}

#: Calls that reduce an array over an axis of columns (or decide something from all of them).
REDUCERS = {"mean", "average", "sum", "max", "min", "amax", "amin", "any", "all", "median", "std", "var", "prod",
            "argmax", "argmin", "count_nonzero", "nonzero", "flatnonzero", "unique", "sort", "argsort", "cumsum",
            "norm", "ptp", "percentile", "quantile", "nanmean", "nanmax", "nanmin", "nansum", "dot"}

#: Every reduction in the host's three modules: (file, function, call) -> the whole-mesh reader its operand must
#: come from. Each feeds a value every column of the forecast reads (the drag's coordinate and resolution row),
#: so a rank must form it from the whole mesh's columns.
#: (The drag coordinate's reduction left the hosts: gfs_v17_whole_mesh.drag_sigma forms it from a registered whole mesh,
#: or from static heights with a rank refused, test_gfs_v17_drag_sigma.py.)
WHOLE_MESH_REDUCTIONS = {
    ("core/gfs_v17_bind.py", "GfsV17Bindings._drag_from_pool", "mean"): "cell_area",
    ("core/gfs_v17_pool_f32.py", "GfsV17BindingsF32.ugwpv1_gsldrag", "mean"): "cell_area",
}

#: Functions that write the pool under a name computed at run time, and where the names come from. The names of
#: "template" and "payload" are the pool's own; "metadata" names are scheme arguments, the surface map's fields and
#: the start file's fields, which the data tests below hold to column arrays and the declared settings.
COMPUTED_NAME_WRITERS = {
    ("core/gfs_v17_host.py", "GfsV17Host.__init__"): "template",
    ("core/gfs_v17_host.py", "GfsV17Host.restore_state"): "payload",
    ("core/gfs_v17_host.py", "GfsV17Host._load_start"): "metadata",
    ("core/gfs_v17_host.py", "GfsV17Host._reset"): "metadata",
    ("core/gfs_v17_host.py", "GfsV17Host.after_microphysics"): "metadata",
    ("core/gfs_v17_pool_f32.py", "_put_f32"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17HostF32.__init__"): "template",
    ("core/gfs_v17_pool_f32.py", "GfsV17HostF32.__init__.put_f32"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17HostF32.restore_state"): "payload",
    ("core/gfs_v17_pool_f32.py", "GfsV17HostF32._load_start"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17HostF32._reset"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17BindingsF32.suite_interstitial_1"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17BindingsF32._generic_post_land"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17BindingsF32.dcyc2t3"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17BindingsF32.satmedmfvdifq"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17BindingsF32.samf_chain"): "metadata",
    ("core/gfs_v17_pool_f32.py", "GfsV17BindingsF32._sfc.bound"): "metadata",
    ("core/gfs_v17_bind.py", "put"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings.suite_interstitial_1"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings._generic_post_land"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings.dcyc2t3"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings.satmedmfvdifq"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings.samf_chain"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings.mp_tempo"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings.mp_generic_post"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings.maximum_hourly_diagnostics"): "metadata",
    ("core/gfs_v17_bind.py", "GfsV17Bindings._sfc.bound"): "metadata",
    ("core/gfs_v17_bind.py", "_pahi_from_pah"): "metadata",
}


# -- reading the source ------------------------------------------------------------------------------------------
def _is_pool(node) -> bool:
    if isinstance(node, ast.Name):
        return node.id in ("f", "fields")
    return isinstance(node, ast.Attribute) and node.attr in ("f", "fields")


def _pool_key(node):
    """The key node of ``pool[key]``, ``pool[key][...]`` and deeper subscripts; None for anything else."""
    while isinstance(node, ast.Subscript):
        if _is_pool(node.value):
            return node.slice
        node = node.value
    return None


def _functions(tree) -> dict:
    """``{id(node): qualified name of the innermost def}`` for every node of ``tree``."""
    out = {}

    def go(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                go(child, f"{prefix}.{child.name}" if prefix else child.name)
            else:
                out[id(child)] = prefix
                go(child, prefix)
    go(tree, "")
    return out


def _literal_loops(tree) -> list:
    """``(first line, last line, loop variable, [strings])`` for every ``for`` over a literal tuple or list: the
    strings a loop variable takes (``for std, val in (("name", 1.0), ...)`` gives ``std`` its names)."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.For) or not isinstance(node.iter, (ast.Tuple, ast.List)):
            continue
        targets = [node.target.id] if isinstance(node.target, ast.Name) else \
            [e.id if isinstance(e, ast.Name) else None for e in getattr(node.target, "elts", [])]
        taken = {}
        for element in node.iter.elts:
            parts = element.elts if isinstance(element, (ast.Tuple, ast.List)) else [element]
            for position, part in enumerate(parts):
                if position < len(targets) and targets[position] and isinstance(part, ast.Constant) \
                        and isinstance(part.value, str):
                    taken.setdefault(targets[position], []).append(part.value)
        for name, strings in taken.items():
            out.append((node.lineno, node.end_lineno, name, strings))
    return out


def _pool_writes(tree):
    """``({name: [functions]}, {functions that write a computed name})`` of every pool write in ``tree``: an
    assignment to ``pool[name]`` or a part of it, ``pool[name].fill``, and the pool writers ``put``."""
    where = _functions(tree)
    loops = _literal_loops(tree)
    named, computed = {}, set()
    for node in ast.walk(tree):
        keys = []
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                for element in (target.elts if isinstance(target, ast.Tuple) else [target]):
                    key = _pool_key(element)
                    if key is not None:
                        keys.append(key)
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "fill" and _pool_key(fn.value) is not None:
                keys.append(_pool_key(fn.value))
            if isinstance(fn, ast.Attribute) and fn.attr == "__setitem__" and _is_pool(fn.value) and node.args:
                keys.append(node.args[0])
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            if name in ("put", "_put_f32", "put_f32") and node.args:
                if _is_pool(node.args[0]) and len(node.args) >= 2:
                    keys.append(node.args[1])
                elif not _is_pool(node.args[0]):
                    keys.append(node.args[0])
        for key in keys:
            function = where.get(id(node), "")
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                named.setdefault(key.value, []).append(function)
                continue
            taken = [strings for first, last, variable, strings in loops
                     if isinstance(key, ast.Name) and variable == key.id and first <= node.lineno <= last]
            if taken:
                for strings in taken:
                    for value in strings:
                        named.setdefault(value, []).append(function)
            else:
                computed.add(function)
    return named, computed


def _tree(rel):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)      # kernel sources in plain strings
        return ast.parse((PKG / rel).read_text())


def _function(tree, qualname):
    node = tree
    for part in qualname.split("."):
        node = next(child for child in ast.walk(node)
                    if isinstance(child, (ast.FunctionDef, ast.ClassDef)) and child.name == part)
    return node


def _root_name(node):
    """The name an expression hangs from: ``pi`` of ``pi[0].mean()``."""
    while not isinstance(node, ast.Name):
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred)):
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        else:
            return None
    return node.id


@pytest.fixture(scope="module")
def template():
    return json.loads((PKG / "data/gfs_v17_pool_template.json").read_text())


@pytest.fixture(scope="module")
def written():
    """{name: [(file, function)]} of every pool name the three modules write, and the computed-name writers."""
    named, computed = {}, set()
    for rel in HOSTS:
        names, functions = _pool_writes(_tree(rel))
        for name, sites in names.items():
            named.setdefault(name, []).extend((rel, site) for site in sites)
        computed |= {(rel, function) for function in functions}
    return named, computed


# -- the template ------------------------------------------------------------------------------------------------
def test_template_leaves_are_all_classed(template):
    from collections import Counter
    classes = rs.template_classes()
    assert None not in classes.values()
    count = Counter(classes.values())
    # 386 settings of the template: 4 are counts of the host's columns, 11 are written from the model time
    assert len(template["scalars"]) == 386
    assert count[rs.RANK_COUNT] == 4 and count[rs.WHOLE_MESH] == 3
    without_columns = [k for k, (dims, _dtype) in template["arrays"].items() if "col" not in dims]
    assert len(without_columns) == 21
    assert Counter(classes[f"arrays/{k}"] for k in without_columns) == {rs.SETTING: 15, rs.CLOCK: 3, rs.WHOLE_MESH: 3}


def test_the_template_column_count_appears_only_in_the_declared_counts(template):
    """The template was written from a run of ``dims['col']`` columns: a setting or an extent that holds that
    number counts columns."""
    columns = template["dims"]["col"]
    holding = {f"scalars/{k}" for k, v in template["scalars"].items()
               if not isinstance(v, bool) and v == columns}
    assert holding == set(rs.RANK_COLUMN_COUNTS) - {"ncol"}
    other_dims = {k: v for k, v in template["dims"].items() if k != "col"}
    assert columns not in other_dims.values()
    for name, (dims, _dtype) in template["arrays"].items():
        if "col" not in dims:
            assert all(template["dims"][d] != columns for d in dims), name


@pytest.mark.parametrize("rel", sorted(HOST_CLASSES))
def test_both_constructors_set_exactly_the_declared_counts(rel):
    """``__init__`` writes ``self.ncol`` into the pool under the declared names and no other."""
    init = _function(_tree(rel), HOST_CLASSES[rel] + ".__init__")
    from_columns = set()
    for node in ast.walk(init):
        if isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
            for element in node.iter.elts:
                if isinstance(element, ast.Tuple) and len(element.elts) == 2 \
                        and isinstance(element.elts[0], ast.Constant) \
                        and "ncol" in ast.unparse(element.elts[1]):
                    from_columns.add(element.elts[0].value)
        if isinstance(node, ast.Assign) and ast.unparse(node.value) in ("self.ncol", "ncol", "int(ncol)"):
            for target in node.targets:
                key = _pool_key(target)
                if isinstance(key, ast.Constant):
                    from_columns.add(key.value)
    assert {f"scalars/{k}" for k in from_columns} == set(rs.RANK_COLUMN_COUNTS) - {"ncol"}


# -- what the host writes ----------------------------------------------------------------------------------------
def test_every_written_leaf_without_a_column_axis_is_declared(template, written):
    named, _computed = written
    scalars = set(template["scalars"])
    with_columns = {k for k, (dims, _dtype) in template["arrays"].items() if "col" in dims}
    without_columns = set(template["arrays"]) - with_columns
    declared_scalars = ({p.split("/", 1)[1] for p in rs.RANK_COLUMN_COUNTS if "/" in p}
                        | set(rs.CLOCK_SCALARS) | set(rs.HOST_SET_SETTINGS))
    declared_arrays = set(rs.WHOLE_MESH_ARRAYS) | set(rs.CLOCK_ARRAYS)
    undeclared = {}
    for name, sites in named.items():
        if name in with_columns or name in rs.EXTRA_COLUMN_ARRAYS:
            continue
        if name in scalars and name in declared_scalars:
            continue
        if name in without_columns and name in declared_arrays:
            continue
        undeclared[name] = sorted(set(sites))
    assert not undeclared, (
        "the gfs_v17 host writes pool leaves without a column axis that woof.core.gfs_v17_rank_state does not "
        f"class (a rank would hold its own value of each): {undeclared}")


def test_every_declared_leaf_is_still_written(written):
    """A table entry nothing writes any more is removed with the code (no orphaned declarations)."""
    named, _computed = written
    declared = ({p.split("/", 1)[1] for p in rs.RANK_COLUMN_COUNTS if "/" in p} | set(rs.CLOCK_SCALARS)
                | set(rs.HOST_SET_SETTINGS) | set(rs.WHOLE_MESH_ARRAYS) | set(rs.CLOCK_ARRAYS)
                | set(rs.EXTRA_COLUMN_ARRAYS))
    assert declared - set(named) == set()


def test_computed_name_writes_stay_in_the_declared_functions(written):
    _named, computed = written
    assert computed == set(COMPUTED_NAME_WRITERS), (
        "pool writes under a computed name moved: say where the names come from in COMPUTED_NAME_WRITERS "
        f"(new {sorted(computed - set(COMPUTED_NAME_WRITERS))}, gone {sorted(set(COMPUTED_NAME_WRITERS) - computed)})")


def test_metadata_names_reach_only_columns_and_declared_settings(template):
    """The names a computed write can take: a scheme's written arguments, the surface map's fields and the start
    file's fields. One without a horizontal dimension is a declared setting; none is one of the pool's arrays
    without a column axis."""
    schemes = json.loads((PKG / "data/gfs_v17_ccpp_meta.json").read_text())["schemes"]
    without_horizontal = {a["standard_name"] for d in schemes.values() for a in d["args"]
                          if a["intent"] in ("out", "inout") and "horizontal" not in str(a["dimensions"])}
    without_horizontal -= {"ccpp_error_message", "ccpp_error_code"}
    assert without_horizontal <= set(rs.HOST_SET_SETTINGS) | set(rs.CLOCK_SCALARS), without_horizontal
    without_columns = {k for k, (dims, _dtype) in template["arrays"].items() if "col" not in dims}
    surface = json.loads((PKG / "data/gfs_v17_surface_map.json").read_text())["schemes"]
    surface_names = {a["standard_name"] for fields in surface.values() for a in fields.values()}
    assert not surface_names & (without_columns | set(template["scalars"]))
    host = _tree("core/gfs_v17_host.py")
    companion = next(node.value for node in host.body if isinstance(node, ast.Assign)
                     and getattr(node.targets[0], "id", None) == "_COMPANION")
    start_names = {ast.literal_eval(value)[0] for value in companion.values}
    assert start_names and not start_names & (without_columns | set(template["scalars"]))


# -- reductions over columns -------------------------------------------------------------------------------------
def test_every_reduction_over_columns_reads_the_whole_mesh():
    found = {}
    for rel in HOSTS:
        tree = _tree(rel)
        where = _functions(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in REDUCERS:
                found.setdefault((rel, where.get(id(node), ""), node.func.attr), []).append(node)
    assert set(found) == set(WHOLE_MESH_REDUCTIONS), (
        "a reduction over the host's columns is a value each rank would form from its own columns: declare it in "
        f"WHOLE_MESH_REDUCTIONS and read the whole mesh (new {sorted(set(found) - set(WHOLE_MESH_REDUCTIONS))}, "
        f"gone {sorted(set(WHOLE_MESH_REDUCTIONS) - set(found))})")
    for (rel, qualname, _call), nodes in found.items():
        reader = WHOLE_MESH_REDUCTIONS[(rel, qualname, _call)]
        function = _function(_tree(rel), qualname)
        for node in nodes:
            operand = _root_name(node.func.value)
            assert operand is not None, (rel, qualname, ast.unparse(node))
            sources = [a.value for a in ast.walk(function) if isinstance(a, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == operand for t in a.targets)]
            assert sources, (rel, qualname, operand)
            for source in sources:
                text = ast.unparse(source)
                assert isinstance(source, ast.Call) and text.startswith(f"gfs_v17_whole_mesh.{reader}("), (
                    f"{rel} {qualname}: {operand} is reduced over columns but comes from {text!r}, not from "
                    f"gfs_v17_whole_mesh.{reader}: on a rank that is the rank's own columns")


# -- the payload -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rel", sorted(HOST_CLASSES))
def test_export_state_keys_are_classed(rel):
    export = _function(_tree(rel), HOST_CLASSES[rel] + ".export_state")
    keys = set()
    for node in ast.walk(export):
        if isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "schema" for k in node.keys):
            keys = {k.value for k in node.keys}
    assert keys and keys - {"scalars", "arrays"} <= set(rs.PAYLOAD), keys - set(rs.PAYLOAD)
    coupler = _tree("core/gfs_v17_ocean_coupler.py")
    mark = next(ast.literal_eval(node.value) for node in coupler.body if isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", None) == "COUPLED_KEY")
    assert mark in rs.PAYLOAD


def _payload(template, columns, levels=5, *, coordinate=None, schema="gpuwm.gfs_v17_host/v1"):
    """A payload of the host's shape for ``columns`` columns, from the template (not the host: no card)."""
    dims = dict(template["dims"], col=columns, lev=levels, levi=levels + 1)
    scalars = dict(template["scalars"])
    for path in rs.RANK_COLUMN_COUNTS:
        if "/" in path:
            scalars[path.split("/", 1)[1]] = columns
    arrays = {}
    for name, (names, dtype) in template["arrays"].items():
        shape = tuple(dims[d] for d in names)
        arrays[name] = np.zeros(shape, dtype=np.int32 if dtype.startswith("int") else np.float64)
    if coordinate is not None:
        for name in rs.WHOLE_MESH_ARRAYS[1:]:
            arrays[name][...] = coordinate
    return {"schema": schema, "ncol": columns, "nlev": levels, "dt": 360.0, "kdt": 3, "radiation_ran": False,
            "olr": np.zeros(columns), "views": ["specific_humidity"], "scalars": scalars, "arrays": arrays}


def test_compare_ranks_passes_ranks_that_hold_the_same_words(template):
    ranks = [_payload(template, n, coordinate=np.linspace(1.0, 0.0, 6)) for n in (7, 9, 11)]
    assert rs.compare_ranks(ranks, (7, 9, 11)) == []
    before_radiation = [dict(p, olr=None) for p in ranks]
    assert rs.compare_ranks(before_radiation, (7, 9, 11)) == []


def test_compare_ranks_names_a_coordinate_formed_from_a_ranks_own_columns(template):
    """The defect of 1 Dec 2026: each rank's own mean interface pressure gave it its own coordinate."""
    ranks = [_payload(template, n, coordinate=np.linspace(1.0, 0.0, 6) * (1.0 + 1e-4 * rank))
             for rank, n in enumerate((7, 9))]
    problems = rs.compare_ranks(ranks, (7, 9))
    assert sorted(path for path, _what in problems) == [
        "arrays/sigma_pressure_hybrid_coordinate_b_coefficient", "arrays/sigma_pressure_hybrid_vertical_coordinate"]
    assert all(what.startswith(rs.WHOLE_MESH) for _path, what in problems)


def test_compare_ranks_names_an_undeclared_leaf_a_wrong_count_and_a_missing_leaf(template):
    a, b = _payload(template, 7), _payload(template, 9)
    a["scalars"]["columns_of_this_rank"] = 7
    b["scalars"]["columns_of_this_rank"] = 9
    b["scalars"]["horizontal_loop_extent"] = 7
    b["arrays"]["mean_surface_pressure_of_the_rank"] = np.array([1.0e5])
    problems = dict(rs.compare_ranks([a, b], (7, 9)))
    assert problems["scalars/columns_of_this_rank"] == "no declared class"
    assert "rank 1 holds 7, not its 9 columns" in problems["scalars/horizontal_loop_extent"]
    assert problems["arrays/mean_surface_pressure_of_the_rank"].startswith("absent on rank(s) [0]")
    assert len(problems) == 3
