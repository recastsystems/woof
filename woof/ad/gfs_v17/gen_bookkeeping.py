# SPDX-License-Identifier: Apache-2.0
"""Deterministic Python AST source-to-source AD generator for the 13 gfs_v17 bookkeeping & hand-over twins.

Reads the exact forward Python/CuPy source of:
  - ``woof/core/gfs_v17_bind.py`` (the 11 bookkeeping slots + ``_make_ice_number_tempo``)
  - ``woof/core/gfs_state.py`` (``from_column_state`` and ``tendencies``)
  - the lines around the step's after-microphysics kernels: ``woof/core/tempo.py`` (``apply``),
    ``woof/core/mpas_column_suite.py`` (``MpasColumnPhysics.run_phase2``), ``woof/core/gfs_v17_host.py``
    (``GfsV17Host.after_microphysics``) and ``GfsV17Bindings.mp_generic_post`` (``generated/after_microphysics_gen.py``)

Parses each pinned forward function into a Python AST, lowers active CuPy expressions to SSA with static
activity propagation and automatic helper inlining, and emits standalone tangent-linear (TL) and reverse-mode
adjoint (AD) Python modules under ``woof/ad/gfs_v17/generated/`` carrying:
  - generator identity (``woof.ad.gfs_v17.gen_bookkeeping``)
  - forward file path and SHA-256 digest
  - per-function forward source SHA-256 digests matching :mod:`woof.ad.gfs_v17.pins`

House switch/branch rules applied mechanically by the AST differentiator:
  - ``cp.maximum(a, b)`` / ``cp.minimum(a, b)``: branch held on trajectory (``a > b`` / ``a < b``)
  - ``cp.where(cond, a, b)``: ``cond`` held passive; point-zero sign-cleaning guard
    ``cp.where(x == 0, 0.0, y)`` differentiates the smooth branch ``y``
  - ``cp.trunc(x)``, ``cp.rint(x)``, integer/bool casts, ``cp.arange``, ``cp.zeros*``, ``cp.ones*``:
    passive (derivative zero)
  - Static fixed fields (cell area, land mask, orographic statistics, grid-scale weights, sunshine
    threshold mask, ``kpbl`` index) are declared passive; all prognostic/flux/tendency fields are active.

Usage::
    python -m woof.ad.gfs_v17.gen_bookkeeping --write
    python -m woof.ad.gfs_v17.gen_bookkeeping --check
"""
from __future__ import annotations

import ast
import copy
import hashlib
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]  # gpuwm/
GEN_DIR = HERE / "generated"
BIND_PATH = PKG / "core" / "gfs_v17_bind.py"
STATE_PATH = PKG / "core" / "gfs_state.py"
GENERATOR_NAME = "woof.ad.gfs_v17.gen_bookkeeping"

# Static fixed / integer / diagnostic-mask CCPP standard names that carry zero derivative.
PASSIVE_FIELDS = frozenset({
    "area_type",
    "cell_area",
    "sea_land_ice_mask",
    "grid_size_related_coefficient_used_in_scale_sensitive_schemes",
    "grid_size_related_coefficient_used_in_scale_sensitive_schemes_complement",
    "instantaneous_cosine_of_zenith_angle",
    "surface_downwelling_shortwave_flux",
    "duration_of_sunshine",
    "land_area_fraction_for_microphysics",
    "flag_convective_tracer_transport_interstitial",
    "vertical_index_at_top_of_atmosphere_boundary_layer",
    "statistical_measures_of_subgrid_orography_collection_array",
    "convexity_of_subgrid_orography",
    "asymmetry_of_subgrid_orography",
    "fraction_of_grid_box_with_subgrid_orography_higher_than_critical_height",
    "angle_from_east_of_maximum_subgrid_orographic_variations",
    "anisotropy_of_subgrid_orography",
    "slope_of_subgrid_orography",
    "maximum_subgrid_orography",
    "standard_deviation_of_subgrid_orography_small_scale",
    "convexity_of_subgrid_orography_small_scale",
    "asymmetry_of_subgrid_orography_small_scale",
    "fraction_of_grid_box_with_subgrid_orography_higher_than_critical_height_small_scale",
    "vertically_diffused_tracer_index_of_ozone",
})

# View-alias fields in gfs_state.from_column_state that point into tracer_concentration (already aliased by DerivPool).
POOL_VIEW_ALIASES = frozenset({
    "physics_timestep_initial_specific_humidity",
    "specific_humidity",
})

PASSIVE_CP_FUNCS = frozenset({
    "rint", "trunc", "floor", "ceil", "round", "arange", "ones", "ones_like",
    "zeros", "zeros_like", "empty", "empty_like", "full", "full_like",
    "asarray", "asnumpy", "array", "isnan", "isfinite",
})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_func_node(tree: ast.Module, name: str, class_name: str | None = None) -> ast.FunctionDef:
    if class_name is not None:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == name:
                        return item
    else:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
    raise KeyError(f"Function {class_name + '.' if class_name else ''}{name} not found")


def _is_const_zero(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and node.value == 0


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_ellipsis(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is Ellipsis


def _expr_str(node: ast.AST) -> str:
    return ast.unparse(node)


def _slice_str(sl: ast.AST) -> str:
    if isinstance(sl, ast.Tuple):
        return ", ".join(ast.unparse(e) for e in sl.elts)
    return ast.unparse(sl)


# ---------------------------------------------------------------------------- AST AD Compiler (SSA + TL + AD)

@dataclass
class _Op:
    """One recorded SSA operation inside a block for reverse-mode AD emission."""
    kind: str
    out: str | None
    args: tuple[Any, ...]


class _ADCompiler:
    """Source-to-source Python/CuPy AST differentiator emitting both TL and AD Python code."""

    def __init__(
        self,
        *,
        helpers: dict[str, ast.FunctionDef] | None = None,
        pool_mode: str = "slot",  # "slot" | "state_in" | "state_out"
        passive_fields: frozenset[str] = PASSIVE_FIELDS,
        nlev_expr: str = "_nlev(f)",
        ncol_expr: str = "_ncol(f, _pool)",
        value_casts: bool = False,
    ):
        # value_casts: ``cp.asarray(x, dtype)``, ``x.astype(dtype)`` and ``x.reshape(...)`` of an ACTIVE x carry its
        # derivative (a cast's rounding is taken as the identity, the house rule for a rounding; a reshape is linear).
        # Off for the bookkeeping slots and the hand-over, whose generated text it would not change today but whose
        # forward never casts an active value; on for the precipitation hand-over (generate_after_microphysics).
        self.value_casts = value_casts
        self.helpers = helpers or {}
        self.pool_mode = pool_mode
        self.passive_fields = passive_fields
        self.nlev_expr = nlev_expr
        self.ncol_expr = ncol_expr
        self._tmp_id = 0
        self._loop_id = 0
        self._cond_id = 0

    def _fresh(self, prefix: str = "v") -> str:
        self._tmp_id += 1
        return f"_{prefix}{self._tmp_id}"

    def _rewrite_node(self, node: ast.AST) -> ast.AST:
        node = copy.deepcopy(node)

        class _Rewriter(ast.NodeTransformer):
            def __init__(self, comp: _ADCompiler):
                self.c = comp

            def visit_Attribute(self, n: ast.Attribute) -> ast.AST:
                n = self.generic_visit(n)
                if isinstance(n.value, ast.Name) and n.value.id == "self":
                    if n.attr == "nlev":
                        return ast.parse(self.c.nlev_expr, mode="eval").body
                    if n.attr == "ncol":
                        return ast.parse(self.c.ncol_expr, mode="eval").body
                return n

            def visit_Name(self, n: ast.Name) -> ast.AST:
                if n.id == "_RETAB":
                    return ast.parse("B._RETAB", mode="eval").body
                if n.id in ("CON_ROCP", "CON_G", "TRACERS", "ENGINE_NAMES", "_PER_MASS"):
                    return ast.parse(f"GS.{n.id}", mode="eval").body
                return n

            def visit_Call(self, n: ast.Call) -> ast.AST:
                n = self.generic_visit(n)
                if isinstance(n.func, ast.Name):
                    if n.func.id == "scalar":
                        n.func.id = "_s"
                    elif n.func.id in ("dtype", "d") and self.c.pool_mode in ("state_in", "state_out") and len(n.args) == 1:
                        return ast.Call(func=ast.Name(id="float", ctx=ast.Load()), args=n.args, keywords=[])
                    elif n.func.id == "_cols" and self.c.pool_mode == "state_in":
                        return ast.Call(func=ast.Name(id="_c", ctx=ast.Load()), args=[n.args[0]], keywords=[])
                    elif n.func.id == "need":
                        return ast.Call(func=ast.Name(id="_pf_shadow", ctx=ast.Load()), args=[ast.Name(id="_sh", ctx=ast.Load()), n.args[0], n.args[1]], keywords=[])
                    elif n.func.id == "get":
                        return ast.Call(func=ast.Name(id="_pf_opt", ctx=ast.Load()), args=[ast.Name(id="_sh", ctx=ast.Load()), n.args[0], n.args[1]], keywords=[])
                return n

        return _Rewriter(self).visit(node)

    def _is_passive_field_expr(self, key_expr: str) -> bool:
        if (key_expr.startswith("'") and key_expr.endswith("'")) or (key_expr.startswith('"') and key_expr.endswith('"')):
            return key_expr[1:-1] in self.passive_fields
        return False

    # ---- Lowering an expression into SSA statements (for BOTH TL and AD) ----

    def _lower_expr(
        self,
        node: ast.AST,
        *,
        active_vars: dict[str, bool],
        pool_alias: dict[str, str],
        ops: list[_Op],
        primal_lines: list[str],
        tl_lines: list[str],
    ) -> tuple[str, bool]:
        if isinstance(node, ast.Constant):
            return repr(node.value), False

        if isinstance(node, ast.Name):
            name = node.id
            if name == "_RETAB":
                return "B._RETAB", False
            if name in ("CON_ROCP", "CON_G", "TRACERS", "ENGINE_NAMES", "_PER_MASS"):
                return f"GS.{name}", False
            if name in pool_alias:
                key_expr = pool_alias[name]
                if self._is_passive_field_expr(key_expr):
                    return name, False
                v = self._fresh("r")
                primal_lines.append(f"{v} = _pf_shadow(_sh, f, {key_expr})")
                tl_lines.append(f"_d_{v} = _dp({key_expr})")
                ops.append(_Op("pool_read", v, (key_expr, None)))
                return v, True
            return name, active_vars.get(name, False)

        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                if node.attr == "nlev":
                    return self.nlev_expr, False
                if node.attr == "ncol":
                    return self.ncol_expr, False
            return _expr_str(self._rewrite_node(node)), False

        if isinstance(node, ast.Call):
            return self._lower_call(
                node, active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
            )

        if isinstance(node, ast.UnaryOp):
            vx, ax = self._lower_expr(
                node.operand, active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
            )
            if isinstance(node.op, ast.USub):
                if not ax:
                    return f"(-{vx})", False
                v = self._fresh("neg")
                primal_lines.append(f"{v} = -{vx}")
                tl_lines.append(f"_d_{v} = -_d_{vx}")
                ops.append(_Op("neg", v, (vx,)))
                return v, True
            if isinstance(node.op, ast.UAdd):
                return vx, ax
            if isinstance(node.op, ast.Not):
                return f"(not {vx})", False
            return _expr_str(self._rewrite_node(node)), False

        if isinstance(node, ast.BinOp):
            vl, al = self._lower_expr(
                node.left, active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
            )
            vr, ar = self._lower_expr(
                node.right, active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
            )
            op = node.op
            if isinstance(op, (ast.BitAnd, ast.BitOr, ast.FloorDiv, ast.Mod)):
                return f"({vl} {_binop_sym(op)} {vr})", False
            if not al and not ar:
                v = self._fresh("p")
                primal_lines.append(f"{v} = ({vl} {_binop_sym(op)} {vr})")
                return v, False
            v = self._fresh("b")
            sym = _binop_sym(op)
            primal_lines.append(f"{v} = {vl} {sym} {vr}")
            if isinstance(op, ast.Add):
                tl_lines.append(f"_d_{v} = " + (f"_d_{vl} + _d_{vr}" if (al and ar) else (f"_d_{vl}" if al else f"_d_{vr}")))
                ops.append(_Op("add", v, (vl, al, vr, ar)))
                return v, True
            if isinstance(op, ast.Sub):
                tl_lines.append(f"_d_{v} = " + (f"_d_{vl} - _d_{vr}" if (al and ar) else (f"_d_{vl}" if al else f"-_d_{vr}")))
                ops.append(_Op("sub", v, (vl, al, vr, ar)))
                return v, True
            if isinstance(op, ast.Mult):
                if al and ar:
                    tl_lines.append(f"_d_{v} = _d_{vl} * {vr} + {vl} * _d_{vr}")
                elif al:
                    tl_lines.append(f"_d_{v} = _d_{vl} * {vr}")
                else:
                    tl_lines.append(f"_d_{v} = {vl} * _d_{vr}")
                ops.append(_Op("mul", v, (vl, al, vr, ar)))
                return v, True
            if isinstance(op, ast.Div):
                if al and ar:
                    tl_lines.append(f"_d_{v} = _d_{vl} / {vr} - {vl} * _d_{vr} / ({vr} * {vr})")
                elif al:
                    tl_lines.append(f"_d_{v} = _d_{vl} / {vr}")
                else:
                    tl_lines.append(f"_d_{v} = -{vl} * _d_{vr} / ({vr} * {vr})")
                ops.append(_Op("div", v, (vl, al, vr, ar)))
                return v, True
            if isinstance(op, ast.Pow):
                if ar:
                    raise NotImplementedError("Active exponent in ** not supported")
                tl_lines.append(f"_d_{v} = ({vr}) * ({v} / {vl}) * _d_{vl}")
                ops.append(_Op("pow_c", v, (vl, vr)))
                return v, True
            raise NotImplementedError(f"Unsupported BinOp {type(op)}")

        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return _expr_str(self._rewrite_node(node)), False

        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id == "f":
                key_expr = _expr_str(self._rewrite_node(node.slice))
                if self._is_passive_field_expr(key_expr):
                    v = self._fresh("pf")
                    primal_lines.append(f"{v} = _pf_shadow(_sh, f, {key_expr})")
                    return v, False
                v = self._fresh("r")
                primal_lines.append(f"{v} = _pf_shadow(_sh, f, {key_expr})")
                tl_lines.append(f"_d_{v} = _dp({key_expr})")
                ops.append(_Op("pool_read", v, (key_expr, None)))
                return v, True
            if self.pool_mode == "state_in" and isinstance(node.value, ast.Name) and node.value.id in ("atmosphere", "scalars"):
                src_name = node.value.id
                key_expr = _expr_str(self._rewrite_node(node.slice))
                v = self._fresh("in")
                d_src = "datm" if src_name == "atmosphere" else "dscal"
                primal_lines.append(f"{v} = _c({src_name}[{key_expr}])")
                tl_lines.append(f"_d_{v} = _z({d_src}, {src_name}, {key_expr})")
                ops.append(_Op("ext_in", v, (src_name, key_expr)))
                return v, True
            if isinstance(node.value, ast.Name) and node.value.id in pool_alias:
                key_expr = pool_alias[node.value.id]
                idx_expr = _slice_str(self._rewrite_node(node.slice))
                if self._is_passive_field_expr(key_expr):
                    v = self._fresh("ps")
                    primal_lines.append(f"{v} = _pf_shadow(_sh, f, {key_expr})[{idx_expr}]")
                    return v, False
                v = self._fresh("rs")
                primal_lines.append(f"{v} = _pf_shadow(_sh, f, {key_expr})[{idx_expr}]")
                tl_lines.append(f"_d_{v} = _dp({key_expr})[{idx_expr}]")
                ops.append(_Op("pool_read", v, (key_expr, idx_expr)))
                return v, True
            vb, ab = self._lower_expr(
                node.value, active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
            )
            idx_expr = _slice_str(self._rewrite_node(node.slice))
            if not ab:
                v = self._fresh("sub")
                primal_lines.append(f"{v} = {vb}[{idx_expr}]")
                return v, False
            v = self._fresh("sub")
            primal_lines.append(f"{v} = {vb}[{idx_expr}]")
            tl_lines.append(f"_d_{v} = _d_{vb}[{idx_expr}]")
            ops.append(_Op("subscript", v, (vb, idx_expr, _is_none_broadcast(node.slice), _is_advanced_index(node.slice))))
            return v, True

        return _expr_str(self._rewrite_node(node)), False

    def _lower_call(
        self,
        node: ast.Call,
        *,
        active_vars: dict[str, bool],
        pool_alias: dict[str, str],
        ops: list[_Op],
        primal_lines: list[str],
        tl_lines: list[str],
    ) -> tuple[str, bool]:
        if isinstance(node.func, ast.Name) and node.func.id in ("need", "get"):
            key_expr = _expr_str(self._rewrite_node(node.args[1]))
            if self._is_passive_field_expr(key_expr):
                v = self._fresh("pf")
                fn = "_pf_opt" if node.func.id == "get" else "_pf_shadow"
                primal_lines.append(f"{v} = {fn}(_sh, f, {key_expr})")
                return v, False
            v = self._fresh("r")
            primal_lines.append(f"{v} = _pf_shadow(_sh, f, {key_expr})")
            tl_lines.append(f"_d_{v} = d({key_expr})")
            ops.append(_Op("pool_read", v, (key_expr, None)))
            return v, True

        if isinstance(node.func, ast.Name) and node.func.id == "_cols" and self.pool_mode == "state_in":
            return self._lower_expr(
                node.args[0], active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
            )

        if isinstance(node.func, ast.Name) and node.func.id in ("dtype", "d") and self.pool_mode in ("state_in", "state_out"):
            return f"float({_expr_str(self._rewrite_node(node.args[0]))})", False

        if isinstance(node.func, ast.Name) and node.func.id in self.helpers:
            return self._inline_helper(
                self.helpers[node.func.id], node.args,
                active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
            )

        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "copy" and not node.args:
                vb, ab = self._lower_expr(
                    node.func.value, active_vars=active_vars, pool_alias=pool_alias,
                    ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                )
                v = self._fresh("cp")
                primal_lines.append(f"{v} = {vb}.copy()")
                if not ab:
                    return v, False
                tl_lines.append(f"_d_{v} = _d_{vb}.copy()")
                ops.append(_Op("copy", v, (vb,)))
                return v, True
            if self.value_casts and attr in ("astype", "reshape"):
                vb, ab = self._lower_expr(
                    node.func.value, active_vars=active_vars, pool_alias=pool_alias,
                    ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                )
                call = copy.deepcopy(node)
                call.func.value = ast.Name(id=vb, ctx=ast.Load())
                v = self._fresh("cast" if attr == "astype" else "rs")
                primal_lines.append(f"{v} = {_expr_str(self._rewrite_node(call))}")
                if not ab:
                    return v, False
                if attr == "astype":
                    tl_lines.append(f"_d_{v} = _d_{vb}")
                    ops.append(_Op("cast", v, (vb,)))
                else:
                    shape_args = ", ".join(_expr_str(self._rewrite_node(a)) for a in node.args)
                    tl_lines.append(f"_d_{v} = _d_{vb}.reshape({shape_args})")
                    ops.append(_Op("reshape", v, (vb,)))
                return v, True
            if attr == "astype":
                v = self._fresh("cast")
                primal_lines.append(f"{v} = {_expr_str(self._rewrite_node(node))}")
                return v, False
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "cp":
                if self.value_casts and attr == "asarray" and node.args:
                    vx, ax = self._lower_expr(
                        node.args[0], active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    call = copy.deepcopy(node)
                    call.args[0] = ast.Name(id=vx, ctx=ast.Load())
                    v = self._fresh("cast")
                    primal_lines.append(f"{v} = {_expr_str(self._rewrite_node(call))}")
                    if not ax:
                        return v, False
                    tl_lines.append(f"_d_{v} = _d_{vx}")
                    ops.append(_Op("cast", v, (vx,)))
                    return v, True
                if attr in PASSIVE_CP_FUNCS:
                    v = self._fresh("cp")
                    primal_lines.append(f"{v} = {_expr_str(self._rewrite_node(node))}")
                    return v, False
                if attr in ("maximum", "minimum"):
                    va, aa = self._lower_expr(
                        node.args[0], active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    vb, ab = self._lower_expr(
                        node.args[1], active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    if not aa and not ab:
                        v = self._fresh("mm")
                        primal_lines.append(f"{v} = cp.{attr}({va}, {vb})")
                        return v, False
                    v = self._fresh("mm")
                    m = self._fresh("m")
                    cmp_op = ">" if attr == "maximum" else "<"
                    primal_lines.append(f"{v} = cp.{attr}({va}, {vb})")
                    if aa and ab:
                        primal_lines.append(f"{m} = ({va} {cmp_op} {vb})")
                        tl_lines.append(f"_d_{v} = cp.where({m}, _d_{va}, _d_{vb})")
                        ops.append(_Op("where_mask", v, (m, va, True, vb, True)))
                    elif aa:
                        # Active va strictly inside (va > vb for max, va < vb for min); boundary held at 0
                        primal_lines.append(f"{m} = ({va} {cmp_op} {vb})")
                        tl_lines.append(f"_d_{v} = cp.where({m}, _d_{va}, 0.0)")
                        ops.append(_Op("where_mask", v, (m, va, True, vb, False)))
                    else:
                        # Active vb strictly inside (vb > va for max, vb < va for min); boundary held at 0
                        primal_lines.append(f"{m} = ({vb} {cmp_op} {va})")
                        tl_lines.append(f"_d_{v} = cp.where({m}, _d_{vb}, 0.0)")
                        ops.append(_Op("where_mask", v, (m, vb, True, va, False)))
                    return v, True
                if attr == "where":
                    cond_node, a_node, b_node = node.args
                    if (isinstance(cond_node, ast.Compare) and len(cond_node.ops) == 1
                            and isinstance(cond_node.ops[0], ast.Eq)
                            and _is_const_zero(cond_node.comparators[0])
                            and _is_const_zero(a_node)):
                        return self._lower_expr(
                            b_node, active_vars=active_vars, pool_alias=pool_alias,
                            ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                        )
                    vc, _ = self._lower_expr(
                        cond_node, active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    va, aa = self._lower_expr(
                        a_node, active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    vb, ab = self._lower_expr(
                        b_node, active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    if not aa and not ab:
                        v = self._fresh("wh")
                        primal_lines.append(f"{v} = cp.where({vc}, {va}, {vb})")
                        return v, False
                    v = self._fresh("wh")
                    primal_lines.append(f"{v} = cp.where({vc}, {va}, {vb})")
                    if aa and ab:
                        tl_lines.append(f"_d_{v} = cp.where({vc}, _d_{va}, _d_{vb})")
                    elif aa:
                        tl_lines.append(f"_d_{v} = cp.where({vc}, _d_{va}, 0.0)")
                    else:
                        tl_lines.append(f"_d_{v} = cp.where({vc}, 0.0, _d_{vb})")
                    ops.append(_Op("where_mask", v, (vc, va, aa, vb, ab)))
                    return v, True
                if attr == "log":
                    vx, ax = self._lower_expr(
                        node.args[0], active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    v = self._fresh("lg")
                    primal_lines.append(f"{v} = cp.log({vx})")
                    if not ax:
                        return v, False
                    tl_lines.append(f"_d_{v} = _d_{vx} / {vx}")
                    ops.append(_Op("log", v, (vx,)))
                    return v, True
                if attr == "exp":
                    vx, ax = self._lower_expr(
                        node.args[0], active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    v = self._fresh("ex")
                    primal_lines.append(f"{v} = cp.exp({vx})")
                    if not ax:
                        return v, False
                    tl_lines.append(f"_d_{v} = {v} * _d_{vx}")
                    ops.append(_Op("exp", v, (vx,)))
                    return v, True
                if attr == "sqrt":
                    vx, ax = self._lower_expr(
                        node.args[0], active_vars=active_vars, pool_alias=pool_alias,
                        ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                    )
                    v = self._fresh("sq")
                    primal_lines.append(f"{v} = cp.sqrt({vx})")
                    if not ax:
                        return v, False
                    tl_lines.append(f"_d_{v} = 0.5 * _d_{vx} / {v}")
                    ops.append(_Op("sqrt", v, (vx,)))
                    return v, True

        return _expr_str(self._rewrite_node(node)), False

    def _inline_helper(
        self,
        fn: ast.FunctionDef,
        arg_nodes: list[ast.AST],
        *,
        active_vars: dict[str, bool],
        pool_alias: dict[str, str],
        ops: list[_Op],
        primal_lines: list[str],
        tl_lines: list[str],
    ) -> tuple[str, bool]:
        local_active = dict(active_vars)
        local_map: dict[str, str] = {}
        for param, arg in zip(fn.args.args, arg_nodes):
            va, aa = self._lower_expr(
                arg, active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
            )
            pname = self._fresh(f"h_{param.arg}")
            primal_lines.append(f"{pname} = {va}")
            if aa:
                tl_lines.append(f"_d_{pname} = _d_{va}")
                ops.append(_Op("copy", pname, (va,)))
            local_map[param.arg] = pname
            local_active[pname] = aa

        def _rename(n: ast.AST) -> ast.AST:
            n = copy.deepcopy(n)
            class _R(ast.NodeTransformer):
                def visit_Name(self, x: ast.Name) -> ast.AST:
                    if x.id in local_map:
                        return ast.Name(id=local_map[x.id], ctx=x.ctx)
                    return x
            return _R().visit(n)

        for st in fn.body:
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                tname = st.targets[0].id
                val_node = _rename(st.value)
                vv, av = self._lower_expr(
                    val_node, active_vars=local_active, pool_alias=pool_alias,
                    ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                )
                lname = self._fresh(f"h_{tname}")
                primal_lines.append(f"{lname} = {vv}")
                if av:
                    tl_lines.append(f"_d_{lname} = _d_{vv}")
                    ops.append(_Op("copy", lname, (vv,)))
                local_map[tname] = lname
                local_active[lname] = av
            elif isinstance(st, ast.Return):
                ret_node = _rename(st.value)
                return self._lower_expr(
                    ret_node, active_vars=local_active, pool_alias=pool_alias,
                    ops=ops, primal_lines=primal_lines, tl_lines=tl_lines
                )
            else:
                raise NotImplementedError(f"Unsupported statement in helper {fn.name}: {ast.dump(st)}")
        raise RuntimeError(f"Helper {fn.name} had no return")

    # ---- Statement-level compilation of a block ----

    def compile_block(
        self,
        stmts: list[ast.stmt],
        *,
        active_vars: dict[str, bool],
        pool_alias: dict[str, str],
        indent: int = 0,
    ) -> tuple[list[str], list[str], list[str]]:
        pad = " " * indent
        tl_out: list[str] = []
        ad_fwd: list[str] = []
        ad_rev_blocks: list[list[str]] = []

        for st in stmts:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            if isinstance(st, (ast.Import, ast.ImportFrom, ast.Delete)):
                continue

            if isinstance(st, ast.Raise):
                line = pad + _expr_str(self._rewrite_node(st))
                tl_out.append(line)
                ad_fwd.append(line)
                continue
            if isinstance(st, ast.Return):
                if self.pool_mode == "slot":
                    tl_out.append(pad + "return")
                    ad_fwd.append(pad + "return")
                continue

            if (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Name) and st.value.func.id == "put"):
                key_expr = _expr_str(self._rewrite_node(st.value.args[1]))
                if self._is_passive_field_expr(key_expr):
                    continue
                # Fast-path passive zero/one constant put (e.g. cp.zeros(...), cp.zeros_like(q), cp.ones(...))
                val_node = st.value.args[2]
                if (isinstance(val_node, ast.Call) and isinstance(val_node.func, ast.Attribute)
                        and isinstance(val_node.func.value, ast.Name) and val_node.func.value.id == "cp"
                        and val_node.func.attr in ("zeros", "zeros_like", "ones", "ones_like")):
                    tl_out.append(pad + f"_dp({key_expr})[...] = 0.0")
                    ad_rev_blocks.append(self._emit_rev_ops([_Op("pool_write", None, (key_expr, None, None, False, False))], indent))
                    continue
                p_lines, t_lines, ops = [], [], []
                vv, av = self._lower_expr(
                    val_node, active_vars=active_vars, pool_alias=pool_alias,
                    ops=ops, primal_lines=p_lines, tl_lines=t_lines
                )
                for l in p_lines:
                    tl_out.append(pad + l)
                    ad_fwd.append(pad + l)
                for l in t_lines:
                    tl_out.append(pad + l)
                if av:
                    tl_out.append(pad + f"_dp({key_expr})[...] = _d_{vv}")
                    ops.append(_Op("pool_write", None, (key_expr, None, vv, True, False)))
                else:
                    tl_out.append(pad + f"_dp({key_expr})[...] = 0.0")
                    ops.append(_Op("pool_write", None, (key_expr, None, vv, False, False)))
                ad_rev_blocks.append(self._emit_rev_ops(ops, indent))
                continue

            if isinstance(st, ast.Assign):
                self._compile_assign(st, active_vars, pool_alias, indent, tl_out, ad_fwd, ad_rev_blocks)
                continue

            if isinstance(st, ast.If):
                if (isinstance(st.test, ast.Compare) and len(st.test.ops) == 1
                        and isinstance(st.test.ops[0], ast.Is)
                        and isinstance(st.test.comparators[0], ast.Constant)
                        and st.test.comparators[0].value is None):
                    continue
                if (isinstance(st.test, ast.Compare) and len(st.test.ops) == 1
                        and isinstance(st.test.ops[0], ast.IsNot)
                        and isinstance(st.test.left, ast.Name) and st.test.left.id in pool_alias):
                    k = pool_alias[st.test.left.id]
                    cond_expr = f"({k} in _dp.shapes or {k} in f)"
                    ad_cond_expr = f"({k} in _ap.shapes or {k} in f)"
                else:
                    cond_expr = _expr_str(self._rewrite_node(st.test))
                    ad_cond_expr = cond_expr

                self._cond_id += 1
                cvar = f"_c{self._cond_id}"
                av_t, pa_t = dict(active_vars), dict(pool_alias)
                tl_b, af_b, ar_b = self.compile_block(st.body, active_vars=av_t, pool_alias=pa_t, indent=indent + 4)
                av_e, pa_e = dict(active_vars), dict(pool_alias)
                tl_e, af_e, ar_e = self.compile_block(st.orelse, active_vars=av_e, pool_alias=pa_e, indent=indent + 4)
                for k, v in av_t.items():
                    active_vars[k] = active_vars.get(k, False) or v
                for k, v in av_e.items():
                    active_vars[k] = active_vars.get(k, False) or v

                if tl_b or tl_e:
                    tl_out.append(pad + f"if {cond_expr}:")
                    tl_out.extend(tl_b if tl_b else [pad + "    pass"])
                    if tl_e:
                        tl_out.append(pad + "else:")
                        tl_out.extend(tl_e)
                ad_fwd.append(pad + f"{cvar} = bool({ad_cond_expr})")
                if af_b or af_e:
                    ad_fwd.append(pad + f"if {cvar}:")
                    ad_fwd.extend(af_b if af_b else [pad + "    pass"])
                    if af_e:
                        ad_fwd.append(pad + "else:")
                        ad_fwd.extend(af_e)
                rev_if: list[str] = []
                if ar_b or ar_e:
                    rev_if.append(pad + f"if {cvar}:")
                    rev_if.extend(ar_b if ar_b else [pad + "    pass"])
                    if ar_e:
                        rev_if.append(pad + "else:")
                        rev_if.extend(ar_e)
                if rev_if:
                    ad_rev_blocks.append(rev_if)
                continue

            if isinstance(st, ast.For):
                # Static unroll of small literal tuple loops (e.g. `for acc_name, inst in ((..., du), (..., dv)):`)
                # so pool aliases inside tuple elements keep their exact pool-alias tracking!
                if isinstance(st.iter, ast.Tuple) and len(st.iter.elts) <= 8:
                    unrolled: list[ast.stmt] = []
                    for elt in st.iter.elts:
                        subst: dict[str, ast.AST] = {}
                        if isinstance(st.target, ast.Name):
                            subst[st.target.id] = elt
                        elif isinstance(st.target, ast.Tuple) and isinstance(elt, ast.Tuple) and len(st.target.elts) == len(elt.elts):
                            for tn, ev in zip(st.target.elts, elt.elts):
                                if isinstance(tn, ast.Name):
                                    subst[tn.id] = ev
                        if subst:
                            for bs in st.body:
                                unrolled.append(_subst_ast_names(bs, subst))
                    if unrolled:
                        tl_u, af_u, ar_u = self.compile_block(unrolled, active_vars=active_vars, pool_alias=pool_alias, indent=indent)
                        tl_out.extend(tl_u)
                        ad_fwd.extend(af_u)
                        if ar_u:
                            ad_rev_blocks.append(ar_u)
                        continue
                target_str = _expr_str(st.target)
                iter_str = _expr_str(self._rewrite_node(st.iter))
                self._loop_id += 1
                lvar = f"_loop{self._loop_id}"

                aug_vars = _find_augassign_names(st.body)
                av_b, pa_b = dict(active_vars), dict(pool_alias)
                tl_b, af_b, ar_b = self.compile_block(st.body, active_vars=av_b, pool_alias=pa_b, indent=indent + 4)
                for k, v in av_b.items():
                    active_vars[k] = active_vars.get(k, False) or v

                if tl_b:
                    tl_out.append(pad + f"for {target_str} in {iter_str}:")
                    tl_out.extend(tl_b)

                # Capture only loop-assigned vars actually referenced by code (outside string keys) in ar_b!
                inner_conds = _find_cond_vars(af_b)
                ar_idents = _code_idents_lines(ar_b)
                loop_assigned = [v for v in _find_assigned_vars(af_b) if v in ar_idents]
                snap_names = _dedup(_target_names(st.target) + sorted(aug_vars) + inner_conds + loop_assigned)
                ad_fwd.append(pad + f"{lvar} = []")
                ad_fwd.append(pad + f"for {target_str} in {iter_str}:")
                for c in inner_conds:
                    ad_fwd.append(pad + f"    {c} = False")
                for vname in loop_assigned:
                    if vname not in _target_names(st.target) and vname not in aug_vars and vname not in inner_conds:
                        ad_fwd.append(pad + f"    {vname} = None")
                if af_b:
                    ad_fwd.extend(af_b)
                snap_tuple = "(" + ", ".join(snap_names) + (",)" if len(snap_names) == 1 else ")")
                ad_fwd.append(pad + f"    {lvar}.append({snap_tuple})")

                if ar_b:
                    rev_for: list[str] = []
                    rev_for.append(pad + f"for {snap_tuple} in reversed({lvar}):")
                    rev_for.extend(ar_b)
                    ad_rev_blocks.append(rev_for)
                continue

            if isinstance(st, ast.AugAssign):
                line = pad + _expr_str(self._rewrite_node(st))
                tl_out.append(line)
                ad_fwd.append(line)
                continue

            raise NotImplementedError(f"Unsupported statement: {ast.dump(st)}")

        ad_rev: list[str] = []
        for blk in reversed(ad_rev_blocks):
            ad_rev.extend(blk)
        return tl_out, ad_fwd, ad_rev

    def _compile_assign(
        self,
        st: ast.Assign,
        active_vars: dict[str, bool],
        pool_alias: dict[str, str],
        indent: int,
        tl_out: list[str],
        ad_fwd: list[str],
        ad_rev_blocks: list[list[str]],
    ) -> None:
        pad = " " * indent
        tgt = st.targets[0]

        if isinstance(tgt, ast.Name) and tgt.id in ("f", "s"):
            if tgt.id == "f" and isinstance(st.value, ast.Attribute) and st.value.attr == "fields":
                return
            if tgt.id == "s" and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                return

        if isinstance(tgt, ast.Tuple):
            line = pad + _expr_str(self._rewrite_node(st))
            tl_out.append(line)
            ad_fwd.append(line)
            return

        if (isinstance(tgt, ast.Name) and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Name) and st.value.func.id in ("need", "get")):
            key_expr = _expr_str(self._rewrite_node(st.value.args[1]))
            pool_alias[tgt.id] = key_expr
            active_vars[tgt.id] = not self._is_passive_field_expr(key_expr)
            if self._is_passive_field_expr(key_expr):
                fn = "_pf_opt" if st.value.func.id == "get" else "_pf_shadow"
                line = pad + f"{tgt.id} = {fn}(_sh, f, {key_expr})"
                tl_out.append(line)
                ad_fwd.append(line)
            return

        if isinstance(tgt, ast.Subscript):
            if isinstance(tgt.value, ast.Name) and tgt.value.id == "f":
                key_expr = _expr_str(self._rewrite_node(tgt.slice))
                skey = _const_str(tgt.slice)
                if skey in self.passive_fields or skey in POOL_VIEW_ALIASES:
                    return
                p_lines, t_lines, ops = [], [], []
                vv, av = self._lower_expr(
                    st.value, active_vars=active_vars, pool_alias=pool_alias,
                    ops=ops, primal_lines=p_lines, tl_lines=t_lines
                )
                for l in p_lines:
                    tl_out.append(pad + l)
                    ad_fwd.append(pad + l)
                for l in t_lines:
                    tl_out.append(pad + l)
                tl_out.append(pad + f"_sh[{key_expr}] = {vv}")
                ad_fwd.append(pad + f"_sh[{key_expr}] = {vv}")
                if av:
                    tl_out.append(pad + f"_dp({key_expr})[...] = _d_{vv}")
                    ops.append(_Op("pool_write", None, (key_expr, None, vv, True, skey == "surface_air_pressure")))
                else:
                    tl_out.append(pad + f"_dp({key_expr})[...] = 0.0")
                    ops.append(_Op("pool_write", None, (key_expr, None, vv, False, False)))
                ad_rev_blocks.append(self._emit_rev_ops(ops, indent))
                return

            if isinstance(tgt.value, ast.Name) and tgt.value.id in pool_alias:
                key_expr = pool_alias[tgt.value.id]
                if self._is_passive_field_expr(key_expr):
                    return
                idx_expr = None if _is_ellipsis(tgt.slice) else _slice_str(self._rewrite_node(tgt.slice))
                p_lines, t_lines, ops = [], [], []
                vv, av = self._lower_expr(
                    st.value, active_vars=active_vars, pool_alias=pool_alias,
                    ops=ops, primal_lines=p_lines, tl_lines=t_lines
                )
                for l in p_lines:
                    tl_out.append(pad + l)
                    ad_fwd.append(pad + l)
                for l in t_lines:
                    tl_out.append(pad + l)
                if idx_expr is None:
                    tl_out.append(pad + f"_dp({key_expr})[...] = {'_d_' + vv if av else '0.0'}")
                else:
                    tl_out.append(pad + f"_dp({key_expr})[{idx_expr}] = {'_d_' + vv if av else '0.0'}")
                ops.append(_Op("pool_write", None, (key_expr, idx_expr, vv, av, False)))
                ad_rev_blocks.append(self._emit_rev_ops(ops, indent))
                return

            if isinstance(tgt.value, ast.Name):
                arr_name = tgt.value.id
                idx_expr = _slice_str(self._rewrite_node(tgt.slice))
                p_lines, t_lines, ops = [], [], []
                vv, av = self._lower_expr(
                    st.value, active_vars=active_vars, pool_alias=pool_alias,
                    ops=ops, primal_lines=p_lines, tl_lines=t_lines
                )
                for l in p_lines:
                    tl_out.append(pad + l)
                    ad_fwd.append(pad + l)
                for l in t_lines:
                    tl_out.append(pad + l)
                if self.pool_mode == "state_out" and arr_name == "out":
                    tl_out.append(pad + f"dout[{idx_expr}] = _d_{vv}")
                    ops.append(_Op("ext_out", None, (idx_expr, vv)))
                    ad_rev_blocks.append(self._emit_rev_ops(ops, indent))
                    return
                tl_out.append(pad + f"{arr_name}[{idx_expr}] = {vv}")
                ad_fwd.append(pad + f"{arr_name}[{idx_expr}] = {vv}")
                if av:
                    active_vars[arr_name] = True
                    tl_out.append(pad + f"_d_{arr_name}[{idx_expr}] = _d_{vv}")
                    ops.append(_Op("local_set", None, (arr_name, idx_expr, vv)))
                    ad_rev_blocks.append(self._emit_rev_ops(ops, indent))
                return

        if isinstance(tgt, ast.Name):
            tname = tgt.id
            if tname in pool_alias:
                del pool_alias[tname]
            p_lines, t_lines, ops = [], [], []
            vv, av = self._lower_expr(
                st.value, active_vars=active_vars, pool_alias=pool_alias,
                ops=ops, primal_lines=p_lines, tl_lines=t_lines
            )
            for l in p_lines:
                tl_out.append(pad + l)
                ad_fwd.append(pad + l)
            for l in t_lines:
                tl_out.append(pad + l)
            # If reassigning an already-active variable (e.g. `ni_mp = cp.maximum(0.0, ni_mp + ...)`),
            # emit an SSA copy so the reverse pass does NOT clobber the earlier value's primal!
            tl_out.append(pad + f"{tname} = {vv}")
            ad_fwd.append(pad + f"{tname} = {vv}")
            active_vars[tname] = av
            if av:
                tl_out.append(pad + f"_d_{tname} = _d_{vv}")
                ops.append(_Op("assign", tname, (vv,)))
                ad_rev_blocks.append(self._emit_rev_ops(ops, indent))
            elif self.pool_mode == "state_in" and tname == "q":
                tl_out.append(pad + f"_d_{tname} = cp.zeros_like({tname}, dtype=dtype)")
                active_vars[tname] = True
            return

        raise NotImplementedError(f"Unsupported assign target: {ast.dump(st)}")

    def _emit_rev_ops(self, ops: list[_Op], indent: int) -> list[str]:
        pad = " " * indent
        lines: list[str] = []
        for op in reversed(ops):
            k = op.kind
            out = op.out
            if k == "pool_write":
                key_expr, idx_expr, vv, av = op.args[:4]
                own_guard = op.args[4] if len(op.args) > 4 else False
                if own_guard:
                    lines.append(pad + f"if {key_expr} in _ap.own:")
                    p2 = pad + "    "
                else:
                    p2 = pad
                if idx_expr is None:
                    if av:
                        lines.append(p2 + f"_g = _ap({key_expr})[...].copy()")
                        lines.append(p2 + f"_ap({key_expr})[...] = 0.0")
                        lines.append(p2 + f"_adj[{vv!r}] = _ad_acc(_adj.get({vv!r}), _g)")
                    else:
                        lines.append(p2 + f"_ap({key_expr})[...] = 0.0")
                else:
                    if av:
                        lines.append(p2 + f"_g = _ap({key_expr})[{idx_expr}].copy()")
                        lines.append(p2 + f"_ap({key_expr})[{idx_expr}] = 0.0")
                        lines.append(p2 + f"_adj[{vv!r}] = _ad_acc(_adj.get({vv!r}), _g)")
                    else:
                        lines.append(p2 + f"_ap({key_expr})[{idx_expr}] = 0.0")
            elif k == "pool_read":
                key_expr, idx_expr = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                if idx_expr is None:
                    lines.append(pad + f"    _ap({key_expr})[...] += _unb(_g, _ap({key_expr}).shape)")
                else:
                    lines.append(pad + f"    _ap({key_expr})[{idx_expr}] += _unb(_g, _ap({key_expr})[{idx_expr}].shape)")
            elif k == "ext_in":
                src_name, key_expr = op.args
                dst = "aatm" if src_name == "atmosphere" else "ascal"
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    {dst}[{key_expr}] = _ad_acc({dst}.get({key_expr}), _unb(_g, _c({src_name}[{key_expr}]).shape))")
            elif k == "ext_out":
                key_expr, vv = op.args
                lines.append(pad + f"_g = aout.get({key_expr})")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vv!r}] = _ad_acc(_adj.get({vv!r}), _g)")
            elif k == "assign":
                (vv,) = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vv!r}] = _ad_acc(_adj.get({vv!r}), _g)")
            elif k == "local_set":
                arr_name, idx_expr, vv = op.args
                lines.append(pad + f"_arr_g = _adj.get({arr_name!r})")
                lines.append(pad + "if _arr_g is not None:")
                lines.append(pad + f"    _g = _arr_g[{idx_expr}].copy()")
                lines.append(pad + f"    _arr_g[{idx_expr}] = 0.0")
                lines.append(pad + f"    _adj[{vv!r}] = _ad_acc(_adj.get({vv!r}), _g)")
            elif k == "cast":
                (vb,) = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vb!r}] = _ad_acc(_adj.get({vb!r}), _g)")
            elif k == "reshape":
                (vb,) = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vb!r}] = _ad_acc(_adj.get({vb!r}), _g.reshape({vb}.shape))")
            elif k == "copy":
                (vb,) = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vb!r}] = _ad_acc(_adj.get({vb!r}), _g)")
            elif k == "neg":
                (vx,) = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vx!r}] = _ad_acc(_adj.get({vx!r}), -_g)")
            elif k == "add":
                vl, al, vr, ar = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                if al:
                    lines.append(pad + f"    _adj[{vl!r}] = _ad_acc(_adj.get({vl!r}), _g)")
                if ar:
                    lines.append(pad + f"    _adj[{vr!r}] = _ad_acc(_adj.get({vr!r}), _g)")
            elif k == "sub":
                vl, al, vr, ar = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                if al:
                    lines.append(pad + f"    _adj[{vl!r}] = _ad_acc(_adj.get({vl!r}), _g)")
                if ar:
                    lines.append(pad + f"    _adj[{vr!r}] = _ad_acc(_adj.get({vr!r}), -_g)")
            elif k == "mul":
                vl, al, vr, ar = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                if al:
                    lines.append(pad + f"    _adj[{vl!r}] = _ad_acc(_adj.get({vl!r}), _g * {vr})")
                if ar:
                    lines.append(pad + f"    _adj[{vr!r}] = _ad_acc(_adj.get({vr!r}), _g * {vl})")
            elif k == "div":
                vl, al, vr, ar = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                if al:
                    lines.append(pad + f"    _adj[{vl!r}] = _ad_acc(_adj.get({vl!r}), _g / {vr})")
                if ar:
                    lines.append(pad + f"    _adj[{vr!r}] = _ad_acc(_adj.get({vr!r}), -_g * {vl} / ({vr} * {vr}))")
            elif k == "pow_c":
                vl, vr = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vl!r}] = _ad_acc(_adj.get({vl!r}), _g * ({vr}) * ({out} / {vl}))")
            elif k == "where_mask":
                m, va, aa, vb, ab = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                if aa:
                    lines.append(pad + f"    _adj[{va!r}] = _ad_acc(_adj.get({va!r}), cp.where({m}, _g, 0.0))")
                if ab:
                    lines.append(pad + f"    _adj[{vb!r}] = _ad_acc(_adj.get({vb!r}), cp.where({m}, 0.0, _g))")
            elif k == "log":
                (vx,) = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vx!r}] = _ad_acc(_adj.get({vx!r}), _g / {vx})")
            elif k == "exp":
                (vx,) = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vx!r}] = _ad_acc(_adj.get({vx!r}), _g * {out})")
            elif k == "sqrt":
                (vx,) = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                lines.append(pad + f"    _adj[{vx!r}] = _ad_acc(_adj.get({vx!r}), 0.5 * _g / {out})")
            elif k == "subscript":
                vb, idx_expr, is_none_bcast, is_adv = op.args
                lines.append(pad + f"_g = _adj.pop({out!r}, None)")
                lines.append(pad + "if _g is not None:")
                if is_none_bcast:
                    lines.append(pad + f"    _adj[{vb!r}] = _ad_acc(_adj.get({vb!r}), cp.sum(_g, axis=0))")
                else:
                    lines.append(pad + f"    _ab = _adj.get({vb!r})")
                    lines.append(pad + f"    if _ab is None: _ab = cp.zeros_like({vb}, dtype=getattr(_ap, 'dtype', cp.float64))")
                    if is_adv:
                        lines.append(pad + f"    cp.add.at(_ab, ({idx_expr}), _g)")
                    else:
                        lines.append(pad + f"    _ab[{idx_expr}] += _unb(_g, _ab[{idx_expr}].shape)")
                    lines.append(pad + f"    _adj[{vb!r}] = _ab")
            else:
                raise NotImplementedError(f"Unknown reverse op {k}")
        return lines


def _binop_sym(op: ast.operator) -> str:
    return {
        ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
        ast.Pow: "**", ast.BitAnd: "&", ast.BitOr: "|",
        ast.FloorDiv: "//", ast.Mod: "%",
    }[type(op)]


def _is_none_broadcast(sl: ast.AST) -> bool:
    if isinstance(sl, ast.Tuple):
        return any(isinstance(e, ast.Constant) and e.value is None for e in sl.elts)
    return isinstance(sl, ast.Constant) and sl.value is None


def _is_advanced_index(sl: ast.AST) -> bool:
    if isinstance(sl, ast.Tuple):
        return any(isinstance(e, ast.Name) for e in sl.elts)
    return False


def _find_augassign_names(stmts: list[ast.stmt]) -> set[str]:
    out: set[str] = set()
    for s in stmts:
        for n in ast.walk(s):
            if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                out.add(n.target.id)
    return out


def _target_names(tgt: ast.AST) -> list[str]:
    if isinstance(tgt, ast.Name):
        return [tgt.id]
    if isinstance(tgt, (ast.Tuple, ast.List)):
        res: list[str] = []
        for e in tgt.elts:
            res.extend(_target_names(e))
        return res
    return []


def _find_cond_vars(lines: list[str]) -> list[str]:
    out: list[str] = []
    for l in lines:
        s = l.strip()
        if s.startswith("_c") and " = bool(" in s:
            name = s.split("=", 1)[0].strip()
            if name not in out:
                out.append(name)
    return out


def _find_assigned_vars(lines: list[str]) -> list[str]:
    """Simple SSA/local variables assigned inside a loop body that reverse sweep might read."""
    out: list[str] = []
    for l in lines:
        s = l.strip()
        if " = " in s and not s.startswith(("_sh[", "if ", "for ", "elif ")):
            lhs = s.split(" = ", 1)[0].strip()
            if lhs.isidentifier() and not lhs.startswith("_c") and lhs not in out:
                out.append(lhs)
    return out


def _dedup(xs: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _subst_ast_names(node: ast.AST, subst: dict[str, ast.AST]) -> ast.AST:
    node = copy.deepcopy(node)
    class _Sub(ast.NodeTransformer):
        def visit_Name(self, n: ast.Name) -> ast.AST:
            if isinstance(n.ctx, ast.Load) and n.id in subst:
                return copy.deepcopy(subst[n.id])
            return n
    return _Sub().visit(node)


def _code_idents_lines(lines: list[str] | tuple[str, ...]) -> set[str]:
    import re
    str_re = re.compile(r"'[^']*'|\"[^\"]*\"")
    ident_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
    out: set[str] = set()
    for l in lines:
        out |= set(ident_re.findall(str_re.sub(" ", l)))
    return out


def _prune_dead_primals(lines: list[str], extra_live_lines: list[str] | tuple[str, ...] = ()) -> list[str]:
    """TBR (To-Be-Recorded) backward liveness pass: prune primal-only assignments never read by any derivative,
    control-flow guard, index expression, or reverse-sweep line."""
    import re
    ident_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
    str_re = re.compile(r"'[^']*'|\"[^\"]*\"")

    def _lhs_primal_var(line: str) -> str | None:
        s = line.strip()
        if not s or s.startswith(("if ", "elif ", "else:", "for ", "raise ", "return", "pass", "d(", "a(", "_dp(", "_ap(", "dout[", "_sh[", "_adj[", "aatm[", "ascal[", "cp.")):
            return None
        if "+=" in s or "-=" in s or "*=" in s or "/=" in s:
            return None
        if " = " not in s:
            return None
        lhs = s.split(" = ", 1)[0].strip()
        if not lhs.isidentifier():
            return None
        if lhs.startswith(("_d_", "_c", "_loop", "_adj", "_g")):
            return None
        return lhs

    def _code_idents(line: str) -> set[str]:
        return set(ident_re.findall(str_re.sub(" ", line)))

    kept = [True] * len(lines)
    # Mark every non-primal line (TL/AD/control-flow/loop-append/etc.) as unconditionally live
    is_primal = [_lhs_primal_var(l) is not None for l in lines]
    # Note: loop append lines `_loopN.append((...))` should NOT force dead primals to stay live;
    # we prune dead primals from loop tuples AFTER computing liveness from non-append lines!
    live: set[str] = set()
    for l in extra_live_lines:
        live |= _code_idents(l)
    for i, l in enumerate(lines):
        if not is_primal[i] and ".append((" not in l:
            live |= _code_idents(l)

    # Backward fixpoint
    changed = True
    while changed:
        changed = False
        for i in range(len(lines) - 1, -1, -1):
            if not is_primal[i]:
                continue
            lhs = _lhs_primal_var(lines[i])
            if lhs in live:
                if not kept[i]:
                    pass
                rhs = lines[i].split(" = ", 1)[1]
                new_ids = _code_idents(rhs) - live
                if new_ids:
                    live |= new_ids
                    changed = True

    out: list[str] = []
    for i, l in enumerate(lines):
        if is_primal[i]:
            lhs = _lhs_primal_var(l)
            if lhs not in live:
                continue
        out.append(l)

    # Fix any control-flow header (`if ...:` / `else:` / `for ...:`) whose body became empty
    fixed: list[str] = []
    for i, l in enumerate(out):
        fixed.append(l)
        s = l.strip()
        if s.endswith(":") and s.startswith(("if ", "else:", "elif ", "for ")):
            cur_ind = len(l) - len(l.lstrip())
            nxt_ind = (len(out[i + 1]) - len(out[i + 1].lstrip())) if i + 1 < len(out) else -1
            if nxt_ind <= cur_ind:
                fixed.append(" " * (cur_ind + 4) + "pass")
    return fixed


# ---------------------------------------------------------------------------- Slot metadata & code generation

_INTERSTITIAL_SPECS = [
    (
        "GetPrsFv3Gen", "get_prs_fv3", "get_prs_fv3", (),
        ("air_pressure_at_interface", "geopotential_at_interface", "physics_timestep_initial_air_temperature",
         "physics_timestep_initial_specific_humidity"),
        ("air_pressure_at_interface", "geopotential_at_interface", "physics_timestep_initial_air_temperature",
         "physics_timestep_initial_specific_humidity"),
        ("air_pressure_difference_between_midlayers",
         "geopotential_difference_between_midlayers_divided_by_midlayer_virtual_temperature"),
        "max(0, q) in the virtual temperature: q <= 0 held",
    ),
    (
        "SuiteInterstitial1Gen", "GFS_suite_interstitial_1", "suite_interstitial_1", (),
        (),
        ("surface_air_pressure",),
        ("surface_air_pressure_diag",
         "process_split_cumulative_tendency_of_x_wind",
         "process_split_cumulative_tendency_of_y_wind",
         "process_split_cumulative_tendency_of_air_temperature",
         "process_split_cumulative_tendency_of_tracers"),
        "none (the scale-aware weight is of the cell area, a fixed field)",
    ),
    (
        "SuiteInterstitial2Gen", "GFS_suite_interstitial_2", "suite_interstitial_2", (),
        ("land_area_fraction_for_microphysics", "sea_ice_area_fraction_of_sea_area_fraction",
         "surface_upwelling_longwave_flux_over_land", "surface_upwelling_longwave_flux_over_ice",
         "surface_upwelling_longwave_flux_over_water"),
        ("sea_ice_area_fraction_of_sea_area_fraction",
         "surface_upwelling_longwave_flux_over_land", "surface_upwelling_longwave_flux_over_ice",
         "surface_upwelling_longwave_flux_over_water",
         "surface_downwelling_longwave_flux", "surface_air_pressure",
         "cumulative_surface_downwelling_longwave_flux_multiplied_by_timestep",
         "cumulative_surface_upwelling_longwave_flux_multiplied_by_timestep",
         "cumulative_surface_pressure_multiplied_by_timestep"),
        "dynamic_int2",
        "the sunshine-duration count (a held threshold on the shortwave flux; its derivative is the identity)",
    ),
    (
        "GetPhiFv3Gen", "get_phi_fv3", "get_phi_fv3", (),
        ("geopotential_difference_between_midlayers_divided_by_midlayer_virtual_temperature",
         "air_temperature", "specific_humidity"),
        ("geopotential_difference_between_midlayers_divided_by_midlayer_virtual_temperature",
         "air_temperature", "specific_humidity"),
        ("geopotential_difference_between_midlayers_divided_by_midlayer_virtual_temperature",
         "geopotential_at_interface", "geopotential"),
        "max(0, q) in the virtual temperature: q <= 0 held",
    ),
    (
        "SuiteInterstitial3Gen", "GFS_suite_interstitial_3", "suite_interstitial_3", (),
        ("flag_convective_tracer_transport_interstitial", "vertical_index_at_top_of_atmosphere_boundary_layer",
         "dimensionless_exner_function",
         "grid_size_related_coefficient_used_in_scale_sensitive_schemes",
         "grid_size_related_coefficient_used_in_scale_sensitive_schemes_complement"),
        ("tracer_concentration", "dimensionless_exner_function", "air_temperature"),
        "dynamic_int3",
        "the critical-RH clamp to [0, 1] and its PBL-top level (kpbl, held); the progsigma resets (zero derivative)",
    ),
    (
        "SuiteInterstitial4Gen", "GFS_suite_interstitial_4", "suite_interstitial_4",
        ("_make_ice_number_tempo", "_RETAB"),
        ("physics_timestep_initial_specific_humidity", "air_pressure",
         "air_temperature_save_from_convective_parameterization", "ice_water_mixing_ratio_save",
         "tracer_concentration"),
        ("physics_timestep_initial_specific_humidity", "air_pressure",
         "air_temperature_save_from_convective_parameterization", "ice_water_mixing_ratio_save",
         "tracer_concentration"),
        ("tracer_concentration",),
        "the new ice number's floor max(0, .) (a floored value is held), TEMPO's effective-radius table bin "
        "(held; the interpolation weight in temperature is differentiated)",
    ),
    (
        "PblGenericPreGen", "GFS_PBL_generic_pre", "pbl_generic_pre", (),
        (),
        ("tracer_concentration",),
        ("vertically_diffused_tracer_concentration",),
        "none",
    ),
    (
        "PblGenericPostGen", "GFS_PBL_generic_post", "pbl_generic_post", (),
        ("surface_upward_sensible_heat_flux_reduction_factor", "instantaneous_surface_upward_sensible_heat_flux"),
        ("tendency_of_vertically_diffused_tracer_concentration",
         "tendency_of_air_temperature", "tendency_of_x_wind", "tendency_of_y_wind",
         "process_split_cumulative_tendency_of_air_temperature",
         "process_split_cumulative_tendency_of_x_wind",
         "process_split_cumulative_tendency_of_y_wind",
         "process_split_cumulative_tendency_of_tracers",
         "surface_upward_sensible_heat_flux_reduction_factor",
         "instantaneous_surface_x_momentum_flux",
         "instantaneous_surface_y_momentum_flux",
         "instantaneous_surface_upward_sensible_heat_flux",
         "instantaneous_surface_upward_latent_heat_flux"),
        "dynamic_pbl_post",
        "none",
    ),
    (
        "GwdGenericPreGen", "GFS_GWD_generic_pre", "gwd_generic_pre", (),
        (), (), (),
        "none: every output is unpacked from the fixed orographic statistics (no derivative)",
    ),
    (
        "GwdGenericPostGen", "GFS_GWD_generic_post", "gwd_generic_post", (),
        (),
        ("air_temperature", "x_wind", "y_wind", "tracer_concentration",
         "tendency_of_air_temperature", "tendency_of_x_wind", "tendency_of_y_wind",
         "tendency_of_tracer_concentration",
         "process_split_cumulative_tendency_of_air_temperature",
         "process_split_cumulative_tendency_of_x_wind",
         "process_split_cumulative_tendency_of_y_wind",
         "process_split_cumulative_tendency_of_tracers",
         "instantaneous_x_stress_due_to_gravity_wave_drag",
         "instantaneous_y_stress_due_to_gravity_wave_drag"),
        "dynamic_gwd_post",
        "none",
    ),
    (
        "PhotochemistryPostGen", "GFS_photochemistry_post", "photochemistry_post", (),
        (),
        ("air_temperature", "x_wind", "y_wind", "tracer_concentration",
         "tendency_of_air_temperature", "tendency_of_x_wind", "tendency_of_y_wind",
         "tendency_of_tracer_concentration"),
        ("air_temperature", "x_wind", "y_wind", "tracer_concentration"),
        "none",
    ),
]


def _runtime_helpers_code() -> str:
    return textwrap.dedent('''\
        def _s(f, name, default=None):
            return B.scalar(f, name, default)


        def _nlev(f):
            for k in ("physics_timestep_initial_air_temperature", "air_temperature", "dimensionless_exner_function"):
                a = f.get(k)
                if a is not None and hasattr(a, "shape") and len(a.shape) >= 2:
                    return int(a.shape[0])
            a = f.get("air_pressure_at_interface")
            if a is not None:
                return int(a.shape[0]) - 1
            raise KeyError("cannot infer nlev from recorded pool")


        def _ncol(f, pool=None):
            for k in ("physics_timestep_initial_air_temperature", "air_temperature",
                      "dimensionless_exner_function", "air_pressure_at_interface",
                      "vertical_index_at_top_of_atmosphere_boundary_layer"):
                a = f.get(k)
                if a is not None and hasattr(a, "shape") and len(a.shape) >= 1:
                    return int(a.shape[-1])
            for k, v in f.items():
                if k != "flag_convective_tracer_transport_interstitial" and hasattr(v, "shape") and len(v.shape) >= 1:
                    return int(v.shape[-1])
            if pool is not None and hasattr(pool, "shapes"):
                for k, shp in pool.shapes.items():
                    if k != "flag_convective_tracer_transport_interstitial" and shp and len(shp) >= 1:
                        return int(shp[-1])
            raise KeyError("cannot infer ncol from recorded pool")


        def _pf_shadow(sh, f, key):
            if key in sh:
                return sh[key]
            return B.get(f, key)


        def _pf_opt(sh, f, key):
            return _pf_shadow(sh, f, key)


        def _sh_ref(sh, f, key):
            if key not in sh:
                base = B.get(f, key)
                if base is not None:
                    sh[key] = base.copy()
                else:
                    import cupy as cp
                    sh[key] = cp.zeros((_nlev(f) + 1, _ncol(f)), dtype=getattr(f.get("air_temperature"), "dtype", cp.float64))
            return sh[key]


        def _unb(g, shape):
            import cupy as cp
            if not hasattr(g, "ndim"):
                return g
            while g.ndim > len(shape):
                g = cp.sum(g, axis=0)
            for ax, (gs, ts) in enumerate(zip(g.shape, shape)):
                if ts == 1 and gs != 1:
                    g = cp.sum(g, axis=ax, keepdims=True)
            return g


        def _ad_acc(prev, g, shape=None):
            if shape is not None:
                g = _unb(g, shape)
            return g if prev is None else prev + g
    ''')


def _dynamic_methods_code(tag: str) -> str:
    if tag == "dynamic_int2":
        return textwrap.dedent('''\
            def outputs_for(self, f):
                if bool(_s(f, "flag_for_diagnostics")):
                    return (
                        "surface_upwelling_longwave_flux",
                        "cumulative_surface_downwelling_longwave_flux_multiplied_by_timestep",
                        "cumulative_surface_upwelling_longwave_flux_multiplied_by_timestep",
                        "cumulative_surface_pressure_multiplied_by_timestep",
                        "cloud_top_entrainment_instability_value",
                    )
                return ("cloud_top_entrainment_instability_value",)

            def inputs_for(self, f):
                return self.inputs if bool(_s(f, "flag_for_diagnostics")) else ()
        ''')
    if tag == "dynamic_int3":
        return textwrap.dedent('''\
            def outputs_for(self, f):
                out = [
                    "convective_transportable_tracers",
                    "critical_relative_humidity",
                    "air_temperature_save_from_convective_parameterization",
                    "ice_water_mixing_ratio_save",
                ]
                if bool(_s(f, "flag_for_aerosol_physics")):
                    out.append("cloud_condensed_water_mixing_ratio_save")
                return tuple(out)
        ''')
    if tag == "dynamic_pbl_post":
        return textwrap.dedent('''\
            def outputs_for(self, f):
                out = [
                    "tendency_of_tracer_concentration",
                    "process_split_cumulative_tendency_of_air_temperature",
                    "process_split_cumulative_tendency_of_x_wind",
                    "process_split_cumulative_tendency_of_y_wind",
                    "process_split_cumulative_tendency_of_tracers",
                    "tendency_of_air_temperature_due_to_PBL",
                    "tendency_of_specific_humidity_concentration_due_to_PBL",
                ]
                if bool(_s(f, "flag_for_diagnostics")):
                    out += [
                        "cumulative_surface_x_momentum_flux_for_diag_multiplied_by_timestep",
                        "cumulative_surface_y_momentum_flux_for_diag_multiplied_by_timestep",
                        "instantaneous_surface_x_momentum_flux_for_diag",
                        "instantaneous_surface_y_momentum_flux_for_diag",
                        "instantaneous_surface_upward_sensible_heat_flux_for_diag",
                        "instantaneous_surface_upward_latent_heat_flux_for_diag",
                        "cumulative_surface_upward_sensible_heat_flux_for_diag_multiplied_by_timestep",
                        "cumulative_surface_upward_latent_heat_flux_for_diag_multiplied_by_timestep",
                    ]
                return tuple(out)
        ''')
    if tag == "dynamic_gwd_post":
        return textwrap.dedent('''\
            def outputs_for(self, f):
                out = (
                    "air_temperature", "x_wind", "y_wind", "tracer_concentration",
                    "process_split_cumulative_tendency_of_air_temperature",
                    "process_split_cumulative_tendency_of_x_wind",
                    "process_split_cumulative_tendency_of_y_wind",
                    "process_split_cumulative_tendency_of_tracers",
                )
                if bool(_s(f, "flag_for_diagnostics")):
                    out += (
                        "time_integral_of_x_stress_due_to_gravity_wave_drag",
                        "time_integral_of_y_stress_due_to_gravity_wave_drag",
                    )
                return out
        ''')
    raise ValueError(tag)


def generate_interstitials() -> str:
    bind_bytes = BIND_PATH.read_bytes()
    bind_sha = _sha256_bytes(bind_bytes)
    bind_tree = ast.parse(bind_bytes.decode("utf-8"))
    from woof.ad.gfs_v17 import pins as P

    ice_helper = _extract_func_node(bind_tree, "_make_ice_number_tempo")
    method_digests: dict[str, dict[str, str]] = {}

    parts: list[str] = [
        "# SPDX-License-Identifier: Apache-2.0\n",
        f"# GENERATED by {GENERATOR_NAME} from woof/core/gfs_v17_bind.py\n",
        f"# forward_file_sha256: {bind_sha}\n",
        "# DO NOT EDIT BY HAND; regenerate with: python -m woof.ad.gfs_v17.gen_bookkeeping --write\n",
        '"""Generated exact tangent-linear and adjoint of the 11 gfs_v17 bookkeeping slots."""\n',
        "from __future__ import annotations\n\n",
        "import math\n\n",
        "from woof.core import gfs_v17_bind as B\n",
        "from ..interstitials import SlotTwin\n\n",
        f"GENERATOR = {GENERATOR_NAME!r}\n",
        'FORWARD_FILE = "woof/core/gfs_v17_bind.py"\n',
        f"FORWARD_SHA256 = {bind_sha!r}\n\n",
        _runtime_helpers_code(),
        "\n",
    ]

    cls_names: list[str] = []
    for cls_name, slot, method_name, extra_fwd, reads, inputs, outputs, switches in _INTERSTITIAL_SPECS:
        fwd_items = (f"GfsV17Bindings.{method_name}",) + extra_fwd
        method_digests[slot] = {item: P.digest(item) for item in fwd_items}
        fn = _extract_func_node(bind_tree, method_name, class_name="GfsV17Bindings")
        comp = _ADCompiler(helpers={"_make_ice_number_tempo": ice_helper}, pool_mode="slot")
        tl_lines, ad_fwd, ad_rev = comp.compile_block(fn.body, active_vars={}, pool_alias={}, indent=8)

        if slot == "GFS_GWD_generic_pre":
            tl_lines, ad_fwd, ad_rev = ["        return None"], [], ["        return None"]
        else:
            tl_lines = _prune_dead_primals(tl_lines)
            ad_fwd = _prune_dead_primals(ad_fwd, extra_live_lines=ad_rev)

        cls_names.append(cls_name)
        parts.append(f"class {cls_name}(SlotTwin):\n")
        parts.append(f"    generator = {GENERATOR_NAME!r}\n")
        parts.append("    forward_file = FORWARD_FILE\n")
        parts.append(f"    forward_sha256 = {bind_sha!r}\n")
        parts.append(f"    slot = {slot!r}\n")
        parts.append(f"    forward = {fwd_items!r}\n")
        parts.append(f"    reads = {reads!r}\n")
        parts.append(f"    inputs = {inputs!r}\n")
        if isinstance(outputs, tuple):
            parts.append(f"    outputs = {outputs!r}\n")
        parts.append(f"    switches = {switches!r}\n\n")
        if isinstance(outputs, str):
            parts.append(textwrap.indent(_dynamic_methods_code(outputs), "    ") + "\n")

        parts.append("    def tl(self, f, d):\n")
        parts.append("        import cupy as cp\n")
        parts.append("        _dp = d\n")
        parts.append("        _pool = d\n")
        parts.append("        _sh = {}\n")
        if tl_lines:
            parts.append("\n".join(tl_lines) + "\n\n")
        else:
            parts.append("        return None\n\n")

        parts.append("    def ad(self, f, a):\n")
        parts.append("        import cupy as cp\n")
        parts.append("        _ap = a\n")
        parts.append("        _pool = a\n")
        parts.append("        _sh = {}\n")
        parts.append("        _adj = {}\n")
        if ad_fwd:
            parts.append("\n".join(ad_fwd) + "\n")
        if ad_rev:
            parts.append("\n".join(ad_rev) + "\n")
        if not ad_fwd and not ad_rev:
            parts.append("        return None\n")
        parts.append("\n\n")

    parts.append(f"FORWARD_METHOD_SHA256 = {method_digests!r}\n\n")
    parts.append(f"TWINS = {{t.slot: t for t in ({', '.join(cls_names)})}}\n")
    return "".join(parts)


def generate_handover() -> str:
    state_bytes = STATE_PATH.read_bytes()
    state_sha = _sha256_bytes(state_bytes)
    state_tree = ast.parse(state_bytes.decode("utf-8"))
    from woof.ad.gfs_v17 import pins as P

    fn_in = _extract_func_node(state_tree, "from_column_state")
    fn_out = _extract_func_node(state_tree, "tendencies")

    in_stmts = [s for s in fn_in.body if not (
        (isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id in ("f", "present"))
        or isinstance(s, ast.Return)
    )]
    in_stmts = _normalize_state_in_ast(in_stmts)
    comp_in = _ADCompiler(pool_mode="state_in")
    in_tl, in_af, in_ar = comp_in.compile_block(in_stmts, active_vars={}, pool_alias={}, indent=4)
    in_tl = _prune_dead_primals(in_tl)
    in_af = _prune_dead_primals(in_af, extra_live_lines=in_ar)

    out_stmts = _normalize_state_out_ast(fn_out.body)
    comp_out = _ADCompiler(pool_mode="state_out")
    out_tl, out_af, out_ar = comp_out.compile_block(out_stmts, active_vars={}, pool_alias={}, indent=4)
    out_tl = _prune_dead_primals(out_tl)
    out_af = _prune_dead_primals(out_af, extra_live_lines=out_ar)

    method_digests = {
        "gfs_state_in": {"gfs_state.from_column_state": P.digest("gfs_state.from_column_state")},
        "gfs_state_out": {"gfs_state.tendencies": P.digest("gfs_state.tendencies")},
    }

    code = [
        "# SPDX-License-Identifier: Apache-2.0\n",
        f"# GENERATED by {GENERATOR_NAME} from woof/core/gfs_state.py\n",
        f"# forward_file_sha256: {state_sha}\n",
        "# DO NOT EDIT BY HAND; regenerate with: python -m woof.ad.gfs_v17.gen_bookkeeping --write\n",
        '"""Generated exact tangent-linear and adjoint of woof.core.gfs_state.{from_column_state,tendencies}."""\n',
        "from __future__ import annotations\n\n",
        "from woof.core import gfs_state as GS\n",
        "from woof.core import gfs_v17_bind as B\n\n",
        f"GENERATOR = {GENERATOR_NAME!r}\n",
        'FORWARD_FILE = "woof/core/gfs_state.py"\n',
        f"FORWARD_SHA256 = {state_sha!r}\n",
        f"FORWARD_METHOD_SHA256 = {method_digests!r}\n",
        'ATM_KEYS = ("temperature", "u", "v", "pressure", "p_interface", "z_interface", "exner")\n',
        'FORWARD_IN = ("gfs_state.from_column_state",)\n',
        'FORWARD_OUT = ("gfs_state.tendencies",)\n\n',
        textwrap.dedent('''\
            def _c(a, _dt=None):
                import cupy as cp
                _dt = cp.float64 if _dt is None else _dt
                a = cp.asarray(a)
                return a.reshape(a.shape[0], -1).astype(_dt) if a.ndim == 3 else a.astype(_dt)


            def _z(dsrc, src, key):
                return _c(dsrc[key]) if key in dsrc else 0.0 * _c(src[key])


            def _pf_shadow(sh, f, key):
                if key in sh:
                    return sh[key]
                return f[key]


            def _sh_ref(sh, f, key):
                if key not in sh:
                    sh[key] = f[key].copy()
                return sh[key]


            def _unb(g, shape):
                import cupy as cp
                if not hasattr(g, "ndim"):
                    return g
                while g.ndim > len(shape):
                    g = cp.sum(g, axis=0)
                for ax, (gs, ts) in enumerate(zip(g.shape, shape)):
                    if ts == 1 and gs != 1:
                        g = cp.sum(g, axis=ax, keepdims=True)
                return g


            def _ad_acc(prev, g, shape=None):
                if shape is not None:
                    g = _unb(g, shape)
                return g if prev is None else prev + g


            def _carried(scalars):
                out = []
                for n, name in enumerate(GS.TRACERS):
                    key = GS.ENGINE_NAMES.get(name, name)
                    if key in scalars:
                        out.append((n, name, key))
                return out
        '''),
        "\n",
        "def state_in_tl(atmosphere, scalars, datm, dscal, d) -> None:\n",
        "    import cupy as cp\n",
        "    dtype = getattr(d, 'dtype', cp.float64)\n",
        "    _dp = d\n",
        "    f = {}\n",
        "    _sh = {}\n",
        "\n".join(in_tl) + "\n\n\n",
        "def state_in_ad(atmosphere, scalars, a) -> tuple[dict, dict]:\n",
        "    import cupy as cp\n",
        "    dtype = getattr(a, 'dtype', cp.float64)\n",
        "    _ap = a\n",
        "    f = {}\n",
        "    _sh = {}\n",
        "    _adj = {}\n",
        "    aatm = {}\n",
        "    ascal = {}\n",
        "\n".join(in_af) + "\n",
        "\n".join(in_ar) + "\n",
        "    for _k in ATM_KEYS:\n",
        "        if _k not in aatm:\n",
        "            aatm[_k] = cp.zeros_like(_c(atmosphere[_k], dtype), dtype=dtype)\n",
        "    for _n, _name, _key in _carried(scalars):\n",
        "        if _key not in ascal:\n",
        "            ascal[_key] = cp.zeros_like(_c(scalars[_key], dtype), dtype=dtype)\n",
        "    return aatm, ascal\n\n\n",
        "def state_out_tl(state, d, dt: float) -> dict:\n",
        "    import cupy as cp\n",
        "    _dp = d\n",
        "    f = state.fields\n",
        "    _sh = {}\n",
        "    dout = {}\n",
        "\n".join(out_tl) + "\n",
        "    return dout\n\n\n",
        "def state_out_ad(state, aout: dict, a, dt: float) -> None:\n",
        "    import cupy as cp\n",
        "    _ap = a\n",
        "    f = state.fields\n",
        "    _sh = {}\n",
        "    _adj = {}\n",
        "\n".join(out_af) + "\n",
        "\n".join(out_ar) + "\n\n\n",
        textwrap.dedent('''\
            class _HandoverGen:
                generator = GENERATOR
                forward_file = FORWARD_FILE
                forward_sha256 = FORWARD_SHA256
                reads = inputs = outputs = ()
                switches = "none (smooth algebra)"


            class StateInGen(_HandoverGen):
                slot = "gfs_state_in"
                forward = FORWARD_IN


            class StateOutGen(_HandoverGen):
                slot = "gfs_state_out"
                forward = FORWARD_OUT


            TWINS = {"gfs_state_in": StateInGen, "gfs_state_out": StateOutGen}
        '''),
    ]
    return "".join(code)


def _normalize_state_in_ast(stmts: list[ast.stmt]) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    i = 0
    while i < len(stmts):
        s = stmts[i]
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "rv":
            for_node = next(x for x in stmts[i:] if isinstance(x, ast.For) and "TRACERS" in ast.unparse(x.iter))
            qn_assign = next(
                x for x in for_node.body
                if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Subscript)
                and isinstance(x.targets[0].value, ast.Name) and x.targets[0].value.id == "q"
            )
            assert isinstance(qn_assign.value, ast.IfExp)
            moist_expr = ast.unparse(qn_assign.value.body)
            dry_expr = ast.unparse(qn_assign.value.orelse)
            # the vapour mixing ratio of the moist conversion as the forward takes it: clamped at zero when the
            # forward clamps it (cp.maximum, its branch held on the trajectory), the plain scalar otherwise
            before_loop = stmts[i:stmts.index(for_node)]
            rv_value = ('cp.maximum(scalars["qv"], 0.0)'
                        if any("cp.maximum" in ast.unparse(x) for x in before_loop) else 'scalars["qv"]')
            norm_src = textwrap.dedent(f"""\
                if "qv" in scalars:
                    rv = {rv_value}
                for n, name, key in _carried(scalars):
                    r = scalars[key]
                    if name in _PER_MASS and "qv" in scalars:
                        q[n] = {moist_expr}
                    else:
                        q[n] = {dry_expr}
            """)
            out.extend(ast.parse(norm_src).body)
            i = stmts.index(for_node) + 1
            continue
        out.append(s)
        i += 1
    return out


def _normalize_state_out_ast(stmts: list[ast.stmt]) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for s in stmts:
        if isinstance(s, ast.Return):
            continue
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id in ("f", "d"):
            continue
        if (isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "out"
                and isinstance(s.value, ast.Dict)):
            for k, v in zip(s.value.keys, s.value.values):
                out.append(ast.Assign(
                    targets=[ast.Subscript(value=ast.Name(id="out", ctx=ast.Load()), slice=k, ctx=ast.Store())],
                    value=v,
                ))
            continue
        if isinstance(s, ast.For):
            new_body = []
            for bs in s.body:
                if isinstance(bs, ast.If):
                    new_orelse = []
                    for os_ in bs.orelse:
                        if (isinstance(os_, ast.Assign) and isinstance(os_.targets[0], ast.Tuple)
                                and isinstance(os_.value, ast.Tuple)):
                            for t, v in zip(os_.targets[0].elts, os_.value.elts):
                                new_orelse.append(ast.Assign(targets=[t], value=v))
                        else:
                            new_orelse.append(os_)
                    bs = ast.If(test=bs.test, body=bs.body, orelse=new_orelse)
                new_body.append(bs)
            s = ast.For(target=s.target, iter=s.iter, body=new_body, orelse=s.orelse)
        out.append(s)
    return out


# ------------------------------------------------------------------------- the step after the microphysics
TEMPO_PATH = PKG / "core" / "tempo.py"
SUITE_PATH = PKG / "core" / "mpas_column_suite.py"
HOST_PATH = PKG / "core" / "gfs_v17_host.py"
#: the forward functions the precipitation hand-over is generated from (woof.ad.gfs_v17.pins items)
AM_FORWARD = ("py:woof.core.tempo:apply", "py:woof.core.mpas_column_suite:MpasColumnPhysics.run_phase2",
              "py:woof.core.gfs_v17_host:GfsV17Host.after_microphysics")
#: the step scratch woof.core.tempo.apply writes TEMPO's surface amounts into, and run_phase2 hands to the host
_AM_SCRATCH = ("rainncv", "snowncv", "graupelncv", "sr")
_AM_SURFACE_NAMES = ("rain", "ice", "snow", "graupel", "total")


def _parse_stmt(text: str) -> ast.stmt:
    return ast.parse(text).body[0]


def _is_put(st: ast.stmt) -> bool:
    return (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name)
            and st.value.func.id == "put")


def _am_tempo_statements(tree: ast.Module) -> tuple[list[ast.stmt], tuple[str, ...]]:
    """woof.core.tempo.apply's lines from TEMPO's surface amounts to the step scratch (the GFS branch of ``sr``):
    ``x = sfc[key]`` becomes a read of ``key``; ``scratch[...] = e`` the value ``scratch = e`` (its store's rounding
    is taken as the identity, the house rule).  Returns the statements and the surface keys read, in order."""
    fn = _extract_func_node(tree, "apply")
    found: dict[str, ast.stmt] = {}
    keys: list[str] = []

    def take(body, in_gfs):
        for st in body:
            if isinstance(st, ast.If) and isinstance(st.test, ast.Name) and st.test.id == "gfs":
                take(st.body, True)
                continue
            if not isinstance(st, ast.Assign) or len(st.targets) != 1:
                continue
            tgt = st.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id in _AM_SURFACE_NAMES:
                assert tgt.id not in found, f"tempo.apply assigns {tgt.id} twice"
                v = st.value
                if isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name) and v.value.id == "sfc":
                    key = _const_str(v.slice)
                    assert key is not None
                    keys.append(key)
                    found[tgt.id] = _parse_stmt(f"{tgt.id} = need(f, {key!r}, s)")
                else:
                    found[tgt.id] = st
            elif (isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in _AM_SCRATCH
                  and _is_ellipsis(tgt.slice) and (tgt.value.id != "sr" or in_gfs)):
                name = tgt.value.id
                assert name not in found, f"tempo.apply writes {name} twice"
                v = st.value
                if isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name) and v.value.id == "sfc":
                    key = _const_str(v.slice)
                    assert key is not None
                    keys.append(key)
                    found[name] = _parse_stmt(f"{name} = need(f, {key!r}, s)")
                else:
                    found[name] = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=v, lineno=st.lineno)

    take(fn.body, False)
    missing = [n for n in _AM_SURFACE_NAMES + _AM_SCRATCH if n not in found]
    assert not missing, f"tempo.apply no longer forms {missing}: the hand-over cannot be generated"
    order = sorted(found.values(), key=lambda s_: s_.lineno)
    return order, tuple(keys)


def _am_phase2_arguments(tree: ast.Module) -> list[tuple[str, ast.expr]]:
    """The keyword arguments MpasColumnPhysics.run_phase2 passes to the host's after_microphysics, with
    ``diagnostics.x`` read as the scratch ``x`` woof.core.tempo.apply wrote (never None there, so a
    ``None if diagnostics.x is None else e`` is ``e``)."""
    fn = _extract_func_node(tree, "run_phase2", class_name="MpasColumnPhysics")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "after_microphysics"]
    assert len(calls) == 1, f"run_phase2 calls after_microphysics {len(calls)} times"

    class _Norm(ast.NodeTransformer):
        def visit_IfExp(self, n):
            t = n.test
            if (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Is)
                    and isinstance(t.left, ast.Attribute) and isinstance(t.left.value, ast.Name)
                    and t.left.value.id == "diagnostics"):
                assert t.left.attr in _AM_SCRATCH, t.left.attr
                return self.visit(n.orelse)
            raise NotImplementedError(f"run_phase2 hand-over: {ast.unparse(n)}")

        def visit_Attribute(self, n):
            if isinstance(n.value, ast.Name) and n.value.id == "diagnostics":
                assert n.attr in _AM_SCRATCH, n.attr
                return ast.Name(id=n.attr, ctx=ast.Load())
            return self.generic_visit(n)

    return [(kw.arg, _Norm().visit(copy.deepcopy(kw.value))) for kw in calls[0].keywords]


def _am_host_statements(tree: ast.Module, passed: tuple[str, ...]) -> tuple[list[ast.stmt], tuple[str, ...]]:
    """GfsV17Host.after_microphysics up to its last argument write (``put`` of the snowfall ratio): the clamps and the
    pool writes of the precipitation the kernel reads.  An argument the forecast passes reads ``need(f, arg)``; a
    ``a if x is None else b`` takes the branch the forecast's call takes.  Returns the statements and the written
    pool fields."""
    fn = _extract_func_node(tree, "after_microphysics", class_name="GfsV17Host")
    params = {a.arg for a in fn.args.kwonlyargs}
    assert set(passed) <= params, (passed, params)

    class _Norm(ast.NodeTransformer):
        def visit_IfExp(self, n):
            t = n.test
            if (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Is)
                    and isinstance(t.left, ast.Name) and t.left.id in params):
                return self.visit(n.orelse if t.left.id in passed else n.body)
            raise NotImplementedError(f"after_microphysics hand-over: {ast.unparse(n)}")

    body = [st for st in fn.body if not isinstance(st, (ast.Import, ast.ImportFrom))
            and not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant))]
    last = max(i for i, st in enumerate(body) if _is_put(st)
               and _const_str(st.value.args[1]) == "ratio_of_snowfall_to_rainfall")
    out: list[ast.stmt] = [_parse_stmt(f"{p} = need(f, {p!r}, s)") for p in passed]
    writes: list[str] = []
    for st in body[:last + 1]:
        if (isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name) and st.targets[0].id in ("cp", "f")
                and isinstance(st.value, ast.Attribute) and isinstance(st.value.value, ast.Name)
                and st.value.value.id == "self"):
            continue
        assert isinstance(st, ast.Assign) or _is_put(st), f"after_microphysics: {ast.unparse(st)}"
        if _is_put(st):
            writes.append(_const_str(st.value.args[1]))
        out.append(_Norm().visit(copy.deepcopy(st)))
    return out, tuple(writes)


def _am_mp_post_statements(tree: ast.Module) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """GfsV17Bindings.mp_generic_post's lines on the pool around its kernel: before it the time step and the
    tendencies applied to the state (tend_opt_mp 1); after it the writes made from the pool alone (the prognostic
    area's copy of the vapour tendency).  The kernel's arguments and results are its generated twin's."""
    fn = _extract_func_node(tree, "mp_generic_post", class_name="GfsV17Bindings")
    k = next(i for i, st in enumerate(fn.body) if isinstance(st, ast.Assign)
             and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Attribute)
             and st.value.func.attr == "mp_generic_post_tempo")
    pre = [st for st in fn.body[:k] if (isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name)
                                        and st.targets[0].id in ("dtp", "s"))
           or (isinstance(st, ast.For) and isinstance(st.iter, ast.Tuple))]
    assert sum(isinstance(st, ast.For) for st in pre) == 1, "mp_generic_post: the tendency loop moved"
    pool_only = {"f", "s", "n", "need", "put", "scalar", "bool"}
    post = [st for st in fn.body[k + 1:] if isinstance(st, ast.If)
            and {x.id for x in ast.walk(st) if isinstance(x, ast.Name)} <= pool_only]
    return pre, post


def _am_function(name: str, mode: str, stmts: list[ast.stmt], preamble: tuple[str, ...] = ()) -> str:
    comp = _ADCompiler(pool_mode="slot", value_casts=True)
    tl_lines, ad_fwd, ad_rev = comp.compile_block(stmts, active_vars={}, pool_alias={}, indent=4)
    head = ["    import cupy as cp"]
    if mode == "tl":
        head += ["    _dp = d", "    _pool = d", "    _sh = {}"]
        body = _prune_dead_primals(tl_lines)
        sig = f"def {name}(f, d) -> None:"
    else:
        head += ["    _ap = a", "    _pool = a", "    _sh = {}", "    _adj = {}"]
        body = _prune_dead_primals(ad_fwd, extra_live_lines=ad_rev) + ad_rev
        sig = f"def {name}(f, a) -> None:"
    head += [f"    {p}" for p in preamble]
    return "\n".join([sig] + head + body) + "\n\n\n"


def generate_after_microphysics() -> str:
    from woof.ad.gfs_v17 import pins as P
    srcs = {"woof/core/tempo.py": TEMPO_PATH, "woof/core/mpas_column_suite.py": SUITE_PATH,
            "woof/core/gfs_v17_host.py": HOST_PATH, "woof/core/gfs_v17_bind.py": BIND_PATH}
    shas = {k: _sha256_bytes(p.read_bytes()) for k, p in srcs.items()}
    trees = {k: ast.parse(p.read_text(encoding="utf-8")) for k, p in srcs.items()}

    tempo_stmts, surface = _am_tempo_statements(trees["woof/core/tempo.py"])
    kws = _am_phase2_arguments(trees["woof/core/mpas_column_suite.py"])
    arguments = tuple(k for k, _ in kws)
    handover = tempo_stmts + [ast.Assign(targets=[ast.Name(id=k, ctx=ast.Store())], value=v, lineno=0)
                              for k, v in kws] + [_parse_stmt(f"put(f, {k!r}, {k})") for k in arguments]
    host, writes = _am_host_statements(trees["woof/core/gfs_v17_host.py"], arguments)
    pre, post = _am_mp_post_statements(trees["woof/core/gfs_v17_bind.py"])
    bind_items = ("GfsV17Bindings.mp_generic_post",)
    digests = {item: P.digest(item) for item in AM_FORWARD + bind_items}

    ncol = ("ncol = _ncol(f, _pool)",)
    nmap = ("n = B.local_to_standard('GFS_MP_generic_post')",)
    parts = [
        "# SPDX-License-Identifier: Apache-2.0\n",
        f"# GENERATED by {GENERATOR_NAME} from " + ", ".join(srcs) + "\n",
        "".join(f"# forward_file_sha256 {k}: {v}\n" for k, v in shas.items()),
        "# DO NOT EDIT BY HAND; regenerate with: python -m woof.ad.gfs_v17.gen_bookkeeping --write\n",
        '"""Generated exact tangent-linear and adjoint of the lines around the gfs_v17 step\'s after-microphysics kernels.\n\n'
        "* ``handover``: TEMPO's surface amounts of the step to the host's arguments (woof.core.tempo.apply's step\n"
        "  scratch, then MpasColumnPhysics.run_phase2's binary64 metres); the scratch's rounding is the identity.\n"
        "* ``host_arguments``: GfsV17Host.after_microphysics's clamps of those arguments and its pool writes of the\n"
        "  precipitation GFS_MP_generic_post reads (``max(x, 0)``: the branch is held, at a tie the zero side).\n"
        "* ``mp_post_state`` / ``mp_post_after``: GfsV17Bindings.mp_generic_post's tendencies applied to the state before\n"
        "  its kernel (tend_opt_mp 1) and its pool-only write after it.\n\n"
        'Each pair acts on a derivative pool (woof.ad.gfs_v17.pool.DerivPool) with ``f`` the recorded values."""\n',
        "from __future__ import annotations\n\n",
        "import math\n\n",
        "from woof.core import gfs_v17_bind as B\n\n",
        f"GENERATOR = {GENERATOR_NAME!r}\n",
        f"FORWARD_FILE_SHA256 = {shas!r}\n",
        f"FORWARD_METHOD_SHA256 = {digests!r}\n",
        f"SURFACE = {surface!r}\n",
        f"ARGUMENTS = {arguments!r}\n",
        f"HOST_WRITES = {writes!r}\n\n",
        _runtime_helpers_code(),
        "\n",
        _am_function("handover_tl", "tl", handover, ncol),
        _am_function("handover_ad", "ad", handover, ncol),
        _am_function("host_arguments_tl", "tl", host),
        _am_function("host_arguments_ad", "ad", host),
        _am_function("mp_post_state_tl", "tl", pre, nmap),
        _am_function("mp_post_state_ad", "ad", pre, nmap),
        _am_function("mp_post_after_tl", "tl", post, nmap),
        _am_function("mp_post_after_ad", "ad", post, nmap),
    ]
    return "".join(parts).rstrip("\n") + "\n"


def generate_all() -> dict[Path, str]:
    return {
        GEN_DIR / "__init__.py": (
            "# SPDX-License-Identifier: Apache-2.0\n"
            f'"""Generated gfs_v17 bookkeeping & hand-over twins (generator: {GENERATOR_NAME})."""\n'
        ),
        GEN_DIR / "interstitials_gen.py": generate_interstitials(),
        GEN_DIR / "handover_gen.py": generate_handover(),
        GEN_DIR / "after_microphysics_gen.py": generate_after_microphysics(),
    }


def write_all() -> list[Path]:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for path, text in generate_all().items():
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def check_all() -> list[str]:
    mismatches = []
    for path, want in generate_all().items():
        if not path.is_file():
            mismatches.append(f"{path}: missing")
            continue
        got = path.read_text(encoding="utf-8")
        if got != want:
            mismatches.append(f"{path}: out of date with forward source")
    return mismatches


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--write" in argv:
        paths = write_all()
        for p in paths:
            print("wrote", p)
        return 0
    if "--check" in argv or not argv:
        bad = check_all()
        if bad:
            for b in bad:
                print("MISMATCH:", b, file=sys.stderr)
            return 1
        print("OK: all generated bookkeeping & hand-over twins match forward source")
        return 0
    print("usage: python -m woof.ad.gfs_v17.gen_bookkeeping [--write|--check]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
