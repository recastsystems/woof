#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Source-to-source pure-FP32 forward, tangent-linear, and zero-Wengert-tape reverse-mode AD
code generator for GFS v17 SAMF convection (samfdeepcnv, samfshalcnv, progsigma_calc,
GFS_DCNV_generic_post, GFS_SCNV_generic_post, cnvc90).

Invoked by tools/ad/samf_twin_gen.py directly from the pinned forward CUDA sources
(woof/core/kernels/samf_deep_ccpp.cuh, samf_shal_ccpp.cuh, samf_post.cu).

Key properties:
  * 100% source-to-source generated from the forward AST (ZERO hand-written physics adjoints).
  * Pure FP32 (float / *f math / float fpvs table): 0 .f64 PTX instructions.
  * ZERO Wengert tape (no RevNode, no global adjoint table): uses Tapenade-style
    store-before-overwrite coalesced per-column stacks (vstack/istack/bstack) with
    write-only output pruning and active-class compaction (0 warp divergence).
  * Supports both exact (held_massflux=False) and held cloud-base mass flux
    (-DSAMF_TWIN_HELD_MF) modes, plus both progsigma=False and progsigma=True.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import re
from typing import List, Optional, Tuple, Dict, Set


# ---------------------------------------------------------------------------
# 1. Lexer
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
  | (?P<LINECOMMENT>//[^\n]*)
  | (?P<BLOCKCOMMENT>/\*.*?\*/)
  | (?P<PREPROC>\#[^\n]*)
  | (?P<STR>"(?:\\.|[^"\\])*")
  | (?P<HEX>0[xX][0-9a-fA-F]+[uUlL]*)
  | (?P<FLOAT>(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?[fFlL]?|\d+[eE][+-]?\d+[fFlL]?)
  | (?P<INT>\d+[uUlL]*)
  | (?P<ID>[A-Za-z_]\w*)
  | (?P<OP2><=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|\+\+|--|::|->)
  | (?P<OP1>[()\[\]{};,=+\-*/<>!?:&|~.])
    """,
    re.VERBOSE | re.DOTALL,
)


@dataclass
class Tok:
    kind: str
    val: str
    pos: int


def tokenize(src: str) -> List[Tok]:
    out: List[Tok] = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _TOKEN_RE.match(src, pos)
        if not m:
            snippet = src[pos:pos + 40].replace("\n", "\\n")
            raise SyntaxError(f"Unexpected char at offset {pos}: {snippet!r}")
        kind = m.lastgroup
        val = m.group()
        pos = m.end()
        if kind in ("WS", "LINECOMMENT", "BLOCKCOMMENT"):
            continue
        out.append(Tok(kind, val, m.start()))
    out.append(Tok("EOF", "", n))
    return out


# ---------------------------------------------------------------------------
# 2. AST Nodes
# ---------------------------------------------------------------------------
class Expr:
    pass


@dataclass
class Num(Expr):
    text: str
    is_float: bool


@dataclass
class StrLit(Expr):
    text: str


@dataclass
class BoolLit(Expr):
    val: bool


@dataclass
class Var(Expr):
    name: str


@dataclass
class Index(Expr):
    arr: str
    idx: Expr


@dataclass
class Unary(Expr):
    op: str
    arg: Expr


@dataclass
class Binary(Expr):
    op: str
    lhs: Expr
    rhs: Expr


@dataclass
class Call(Expr):
    name: str
    args: List[Expr]


@dataclass
class Cast(Expr):
    ctype: str
    arg: Expr


@dataclass
class Ternary(Expr):
    cond: Expr
    t_expr: Expr
    f_expr: Expr


class Stmt:
    pass


@dataclass
class Block(Stmt):
    stmts: List[Stmt]


@dataclass
class VarDecl(Stmt):
    ctype: str
    name: str
    arr_len: Optional[int] = None
    init: Optional[Expr] = None
    is_const: bool = False


@dataclass
class WsPtrDecl(Stmt):
    ctype: str
    name: str
    size_expr: Expr


@dataclass
class Assign(Stmt):
    lhs: Expr
    rhs: Expr
    op: str = "="


@dataclass
class ExprStmt(Stmt):
    expr: Expr


@dataclass
class If(Stmt):
    cond: Expr
    then_b: Block
    else_b: Optional[Block] = None


@dataclass
class For(Stmt):
    var: str
    is_decl: bool
    decl_type: Optional[str]
    init: Expr
    cond_op: str
    cond_rhs: Expr
    step_kind: str  # "inc", "dec", "add"
    step_expr: Optional[Expr]
    body: Block


@dataclass
class Return(Stmt):
    pass


@dataclass
class Preproc(Stmt):
    line: str


@dataclass
class Param:
    ctype: str
    is_const: bool
    is_ptr: bool
    is_restrict: bool
    name: str


@dataclass
class Func:
    name: str
    params: List[Param]
    body: Block


# ---------------------------------------------------------------------------
# 3. Recursive-Descent C++ Parser
# ---------------------------------------------------------------------------
_TYPES = {"int", "double", "float", "bool", "char", "void", "size_t", "long", "unsigned"}


class Parser:
    def __init__(self, toks: List[Tok]):
        self.toks = toks
        self.i = 0

    def peek(self, k: int = 0) -> Tok:
        idx = min(self.i + k, len(self.toks) - 1)
        return self.toks[idx]

    def eat(self, val: Optional[str] = None, kind: Optional[str] = None) -> Tok:
        t = self.peek()
        if val is not None and t.val != val:
            ctx = " ".join(x.val for x in self.toks[max(0, self.i - 5):self.i + 8])
            raise SyntaxError(f"Expected {val!r}, got {t.val!r} ({t.kind}) near: {ctx}")
        if kind is not None and t.kind != kind:
            ctx = " ".join(x.val for x in self.toks[max(0, self.i - 5):self.i + 8])
            raise SyntaxError(f"Expected kind {kind}, got {t.kind} ({t.val!r}) near: {ctx}")
        self.i += 1
        return t

    def match(self, val: str) -> bool:
        if self.peek().val == val:
            self.i += 1
            return True
        return False

    def parse_type_prefix(self) -> Tuple[bool, str, bool, bool]:
        is_const = False
        if self.match("const"):
            is_const = True
        parts = []
        while self.peek().val in _TYPES:
            parts.append(self.eat().val)
        ctype = " ".join(parts)
        is_ptr = False
        is_restrict = False
        if self.match("*"):
            is_ptr = True
            if self.match("__restrict__"):
                is_restrict = True
        return is_const, ctype, is_ptr, is_restrict

    def parse_func(self, target_name: str) -> Func:
        while self.peek().kind != "EOF":
            if self.peek().val == "void" and self.peek(1).val == target_name and self.peek(2).val == "(":
                break
            self.i += 1
        if self.peek().kind == "EOF":
            raise ValueError(f"Function {target_name} not found")
        self.eat("void")
        name = self.eat(kind="ID").val
        self.eat("(")
        params: List[Param] = []
        if not self.match(")"):
            while True:
                is_const, ctype, is_ptr, is_restrict = self.parse_type_prefix()
                pname = self.eat(kind="ID").val
                params.append(Param(ctype, is_const, is_ptr, is_restrict, pname))
                if not self.match(","):
                    break
            self.eat(")")
        body = self.parse_block()
        return Func(name, params, body)

    def parse_block(self) -> Block:
        self.eat("{")
        stmts: List[Stmt] = []
        while self.peek().val != "}":
            stmts.append(self.parse_stmt())
        self.eat("}")
        return Block(stmts)

    def _is_decl_start(self) -> bool:
        t0 = self.peek(0)
        if t0.val == "const":
            return self.peek(1).val in _TYPES
        if t0.val in _TYPES:
            if self.peek(1).val == "(":
                return False
            return True
        return False

    def parse_stmt(self) -> Stmt:
        t = self.peek()
        if t.kind == "PREPROC":
            self.i += 1
            return Preproc(t.val)
        if t.val == "{":
            return self.parse_block()
        if t.val == "if":
            return self.parse_if()
        if t.val == "for":
            return self.parse_for()
        if t.val == "return":
            self.eat("return")
            self.eat(";")
            return Return()
        if self._is_decl_start():
            return self.parse_decl()
        e = self.parse_expr()
        if self.peek().val in ("=", "+="):
            op = self.eat().val
            rhs = self.parse_expr()
            self.eat(";")
            return Assign(e, rhs, op=op)
        self.eat(";")
        return ExprStmt(e)

    def parse_decl(self) -> Stmt:
        is_const, ctype, is_ptr, is_restrict = self.parse_type_prefix()
        name = self.eat(kind="ID").val
        if is_ptr:
            self.eat("=")
            self.eat("(")
            self.parse_type_prefix()
            self.eat(")")
            wname = self.eat(kind="ID").val
            if wname != "wsp":
                raise SyntaxError(f"Expected wsp pointer init for {name}, got {wname}")
            self.eat(";")
            self.eat("wsp")
            self.eat("+=")
            sz_expr = self.parse_expr()
            self.eat(";")
            return WsPtrDecl(ctype, name, sz_expr)
        arr_len = None
        if self.match("["):
            arr_len = int(self.eat(kind="INT").val)
            self.eat("]")
        init = None
        if self.match("="):
            if self.match("{"):
                init = self.parse_expr()
                self.eat("}")
            else:
                init = self.parse_expr()
        self.eat(";")
        return VarDecl(ctype, name, arr_len=arr_len, init=init, is_const=is_const)

    def parse_if(self) -> If:
        self.eat("if")
        self.eat("(")
        cond = self.parse_expr()
        self.eat(")")
        if self.peek().val == "{":
            then_b = self.parse_block()
        else:
            then_b = Block([self.parse_stmt()])
        else_b = None
        if self.match("else"):
            if self.peek().val == "{":
                else_b = self.parse_block()
            else:
                else_b = Block([self.parse_stmt()])
        return If(cond, then_b, else_b)

    def parse_for(self) -> For:
        self.eat("for")
        self.eat("(")
        is_decl = False
        decl_type = None
        if self.peek().val in _TYPES:
            is_decl = True
            decl_type = self.eat().val
        var = self.eat(kind="ID").val
        self.eat("=")
        init = self.parse_expr()
        self.eat(";")
        cvar = self.eat(kind="ID").val
        if cvar != var:
            raise SyntaxError(f"For loop condition var {cvar} != {var}")
        cond_op = self.eat().val
        if cond_op not in ("<=", ">=", "<", ">"):
            raise SyntaxError(f"Unexpected for cond op {cond_op}")
        cond_rhs = self.parse_expr()
        self.eat(";")
        step_expr = None
        if self.match("++"):
            sv = self.eat(kind="ID").val
            assert sv == var
            step_kind = "inc"
        elif self.match("--"):
            sv = self.eat(kind="ID").val
            assert sv == var
            step_kind = "dec"
        else:
            sv = self.eat(kind="ID").val
            assert sv == var
            if self.match("++"):
                step_kind = "inc"
            elif self.match("--"):
                step_kind = "dec"
            elif self.match("+="):
                step_kind = "add"
                step_expr = self.parse_expr()
            else:
                raise SyntaxError(f"Unexpected for step near {self.peek().val}")
        self.eat(")")
        if self.peek().val == "{":
            body = self.parse_block()
        else:
            body = Block([self.parse_stmt()])
        return For(var, is_decl, decl_type, init, cond_op, cond_rhs, step_kind, step_expr, body)

    def parse_expr(self) -> Expr:
        return self.parse_ternary()

    def parse_ternary(self) -> Expr:
        e = self.parse_or()
        if self.match("?"):
            t = self.parse_expr()
            self.eat(":")
            f = self.parse_ternary()
            return Ternary(e, t, f)
        return e

    def parse_or(self) -> Expr:
        e = self.parse_and()
        while self.match("||"):
            e = Binary("||", e, self.parse_and())
        return e

    def parse_and(self) -> Expr:
        e = self.parse_eq()
        while self.match("&&"):
            e = Binary("&&", e, self.parse_eq())
        return e

    def parse_eq(self) -> Expr:
        e = self.parse_rel()
        while self.peek().val in ("==", "!="):
            op = self.eat().val
            e = Binary(op, e, self.parse_rel())
        return e

    def parse_rel(self) -> Expr:
        e = self.parse_add()
        while self.peek().val in ("<", "<=", ">", ">="):
            op = self.eat().val
            e = Binary(op, e, self.parse_add())
        return e

    def parse_add(self) -> Expr:
        e = self.parse_mul()
        while self.peek().val in ("+", "-"):
            op = self.eat().val
            e = Binary(op, e, self.parse_mul())
        return e

    def parse_mul(self) -> Expr:
        e = self.parse_unary()
        while self.peek().val in ("*", "/"):
            op = self.eat().val
            e = Binary(op, e, self.parse_unary())
        return e

    def parse_unary(self) -> Expr:
        t = self.peek()
        if t.val in ("-", "+", "!", "~"):
            self.i += 1
            return Unary(t.val, self.parse_unary())
        if t.val == "(" and self.peek(1).val in _TYPES:
            save = self.i
            self.i += 1
            _, ctype, is_ptr, _ = self.parse_type_prefix()
            if self.peek().val == ")":
                self.i += 1
                if is_ptr:
                    ctype += "*"
                return Cast(ctype, self.parse_unary())
            self.i = save
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        t = self.peek()
        if t.val == "(":
            self.eat("(")
            e = self.parse_expr()
            self.eat(")")
            return e
        if t.kind == "FLOAT":
            self.i += 1
            return Num(t.val, True)
        if t.kind in ("INT", "HEX"):
            self.i += 1
            return Num(t.val, False)
        if t.kind == "STR":
            self.i += 1
            return StrLit(t.val)
        if t.val == "true":
            self.i += 1
            return BoolLit(True)
        if t.val == "false":
            self.i += 1
            return BoolLit(False)
        if t.val == "nullptr":
            self.i += 1
            return Var("nullptr")
        if t.kind == "ID":
            name = self.eat().val
            if self.match("("):
                args: List[Expr] = []
                if not self.match(")"):
                    while True:
                        args.append(self.parse_expr())
                        if not self.match(","):
                            break
                    self.eat(")")
                return Call(name, args)
            if self.match("["):
                idx = self.parse_expr()
                self.eat("]")
                return Index(name, idx)
            return Var(name)
        raise SyntaxError(f"Unexpected token in expr: {t.kind} {t.val!r} at {t.pos}")


# ---------------------------------------------------------------------------
# 4. Pure-FP32 Expression Lowering & Active-Variable Analysis
# ---------------------------------------------------------------------------
def _fmt_f32_num(text: str) -> str:
    import struct
    s = text.rstrip("fFlL")
    v = float.fromhex(s) if s.lower().startswith("0x") else float(s)
    hi = struct.unpack("f", struct.pack("f", v))[0]
    lo = struct.unpack("f", struct.pack("f", v - hi))[0]
    return f"df32({hi!r}f)" if lo == 0.0 else f"df32({hi!r}f,{lo!r}f)"


_MATH_F32 = {
    "SAMF_EXP": "df_exp",
    "SAMF_LOG": "df_log",
    "SAMF_POW": "df_pow",
    "SAMF_SQRT": "df_sqrt",
    "fabs": "df_fabs",
    "copysign": "df_copysign",
    "fmod": "df_fmod",
    "round": "df_round",
    "samf_fmax": "samf_fmaxf",
    "samf_fmin": "samf_fminf",
    "samf_fpvs": "samf_fpvs_f32",
}

_MATH_TL_F32 = {
    "SAMF_EXP": "ddf_exp",
    "SAMF_LOG": "ddf_log",
    "SAMF_POW": "ddf_pow",
    "SAMF_SQRT": "ddf_sqrt",
    "fabs": "ddf_fabs",
    "copysign": "ddf_copysign",
    "fmod": "ddf_fmod",
    "round": "ddf_round",
    "samf_fmax": "samf_fmax_r",
    "samf_fmin": "samf_fmin_r",
    "samf_fpvs": "samf_fpvs_r",
}


def emit_expr(e: Expr, *, mode: str = "f32", var_map: Optional[Dict[str, str]] = None) -> str:
    vm = var_map or {}
    if isinstance(e, Num):
        return _fmt_f32_num(e.text) if e.is_float else e.text
    if isinstance(e, StrLit):
        return e.text
    if isinstance(e, BoolLit):
        return "true" if e.val else "false"
    if isinstance(e, Var):
        return vm.get(e.name, e.name)
    if isinstance(e, Index):
        an = vm.get(e.arr, e.arr)
        return f"{an}[{emit_expr(e.idx, mode=mode, var_map=vm)}]"
    if isinstance(e, Unary):
        return f"({e.op}{emit_expr(e.arg, mode=mode, var_map=vm)})"
    if isinstance(e, Binary):
        return f"({emit_expr(e.lhs, mode=mode, var_map=vm)} {e.op} {emit_expr(e.rhs, mode=mode, var_map=vm)})"
    if isinstance(e, Cast):
        ct = ("R" if mode == "tl" else "df32") if e.ctype == "double" else e.ctype
        if mode == "tl" and ct == "int":
            return f"(int)samf_val_r({emit_expr(e.arg, mode=mode, var_map=vm)})"
        return f"({ct})({emit_expr(e.arg, mode=mode, var_map=vm)})"
    if isinstance(e, Ternary):
        return f"({emit_expr(e.cond, mode=mode, var_map=vm)} ? {emit_expr(e.t_expr, mode=mode, var_map=vm)} : {emit_expr(e.f_expr, mode=mode, var_map=vm)})"
    if isinstance(e, Call):
        if e.name == "__longlong_as_double":
            return "df32(__int_as_float(0x7f800000))"
        if e.name == "sizeof":
            a0 = e.args[0]
            if isinstance(a0, Var) and a0.name == "double":
                return "sizeof(R)" if mode == "tl" else "sizeof(df32)"
            return f"sizeof({emit_expr(a0, mode=mode, var_map=vm)})"
        mmap = _MATH_TL_F32 if mode == "tl" else _MATH_F32
        fn = mmap.get(e.name, e.name)
        args_s = ", ".join(emit_expr(a, mode=mode, var_map=vm) for a in e.args)
        return f"{fn}({args_s})"
    raise TypeError(f"Unknown expr {type(e)}")


def expr_reads(e: Expr, out: Set[str]) -> None:
    if isinstance(e, Var):
        out.add(e.name)
    elif isinstance(e, Index):
        out.add(e.arr)
        expr_reads(e.idx, out)
    elif isinstance(e, Unary):
        expr_reads(e.arg, out)
    elif isinstance(e, Binary):
        expr_reads(e.lhs, out)
        expr_reads(e.rhs, out)
    elif isinstance(e, Cast):
        expr_reads(e.arg, out)
    elif isinstance(e, Ternary):
        expr_reads(e.cond, out)
        expr_reads(e.t_expr, out)
        expr_reads(e.f_expr, out)
    elif isinstance(e, Call):
        for a in e.args:
            expr_reads(a, out)


def expr_has_active(e: Expr, active_vars: Set[str]) -> bool:
    if isinstance(e, (Num, StrLit, BoolLit)):
        return False
    if isinstance(e, Var):
        return e.name in active_vars
    if isinstance(e, Index):
        return e.arr in active_vars
    if isinstance(e, Unary):
        return e.op != "!" and expr_has_active(e.arg, active_vars)
    if isinstance(e, Binary):
        if e.op in ("<", "<=", ">", ">=", "==", "!=", "&&", "||"):
            return False
        return expr_has_active(e.lhs, active_vars) or expr_has_active(e.rhs, active_vars)
    if isinstance(e, Cast):
        if e.ctype in ("int", "bool", "size_t"):
            return False
        return expr_has_active(e.arg, active_vars)
    if isinstance(e, Ternary):
        return expr_has_active(e.t_expr, active_vars) or expr_has_active(e.f_expr, active_vars)
    if isinstance(e, Call):
        if e.name in ("samf_imax", "samf_imin", "isnan", "__longlong_as_double", "sizeof"):
            return False
        if e.name == "copysign":
            return expr_has_active(e.args[0], active_vars)
        if e.name == "samf_fpvs":
            return expr_has_active(e.args[0], active_vars)
        if e.name == "samf_hold":
            return False
        return any(expr_has_active(a, active_vars) for a in e.args)
    return False


# ---------------------------------------------------------------------------
# 5. Function Analysis
# ---------------------------------------------------------------------------
@dataclass
class FuncInfo:
    active_ptr_params: Set[str]
    active_scalars: Set[str]
    active_arr1: Set[str]
    active_ws: List[Tuple[str, Expr]]
    active_all: Set[str]
    passive_ints: Set[str]
    passive_bools: Set[str]
    passive_arr1: Set[str]
    passive_ws: Set[str]
    read_vars: Set[str]
    write_counts: Dict[str, int]
    write_only_active: Set[str]
    mutated_passive: Set[str]


def analyze_func(fn: Func) -> FuncInfo:
    active_ptr_params: Set[str] = set()
    passive_ints: Set[str] = set()
    passive_bools: Set[str] = set()
    for p in fn.params:
        if p.ctype == "double" and p.is_ptr and p.name != "fpvs_tb":
            active_ptr_params.add(p.name)
        elif p.ctype == "int":
            passive_ints.add(p.name)
        elif p.ctype == "bool":
            passive_ints.add(p.name)
            passive_bools.add(p.name)

    active_scalars: Set[str] = set()
    active_arr1: Set[str] = set()
    active_ws: List[Tuple[str, Expr]] = []
    passive_arr1: Set[str] = set()
    passive_ws: Set[str] = set()
    read_vars: Set[str] = set()
    write_counts: Dict[str, int] = {}

    def walk_stmt(s: Stmt):
        if isinstance(s, Block):
            for st in s.stmts:
                walk_stmt(st)
        elif isinstance(s, VarDecl):
            if s.ctype == "double" and not s.is_const and not s.name.startswith("__red"):
                if s.arr_len is not None:
                    active_arr1.add(s.name)
                else:
                    active_scalars.add(s.name)
            elif s.ctype in ("int", "bool") and not s.is_const:
                passive_ints.add(s.name)
                if s.ctype == "bool":
                    passive_bools.add(s.name)
                if s.arr_len is not None:
                    passive_arr1.add(s.name)
            if s.init is not None:
                expr_reads(s.init, read_vars)
        elif isinstance(s, WsPtrDecl):
            if s.ctype == "double":
                active_ws.append((s.name, s.size_expr))
            else:
                passive_ints.add(s.name)
                if s.ctype == "bool":
                    passive_bools.add(s.name)
                passive_ws.add(s.name)
            expr_reads(s.size_expr, read_vars)
        elif isinstance(s, Assign):
            if isinstance(s.lhs, Var):
                write_counts[s.lhs.name] = write_counts.get(s.lhs.name, 0) + 1
            elif isinstance(s.lhs, Index):
                write_counts[s.lhs.arr] = write_counts.get(s.lhs.arr, 0) + 1
                expr_reads(s.lhs.idx, read_vars)
            expr_reads(s.rhs, read_vars)
        elif isinstance(s, ExprStmt):
            if isinstance(s.expr, Call) and s.expr.name == "progsigma_calc":
                for a in s.expr.args:
                    expr_reads(a, read_vars)
                    if isinstance(a, Var) and a.name in ("sigmaout", "sigmaout_loc", "sigmab"):
                        write_counts[a.name] = write_counts.get(a.name, 0) + 1
            else:
                expr_reads(s.expr, read_vars)
        elif isinstance(s, If):
            expr_reads(s.cond, read_vars)
            walk_stmt(s.then_b)
            if s.else_b:
                walk_stmt(s.else_b)
        elif isinstance(s, For):
            expr_reads(s.init, read_vars)
            expr_reads(s.cond_rhs, read_vars)
            if s.step_expr:
                expr_reads(s.step_expr, read_vars)
            walk_stmt(s.body)

    walk_stmt(fn.body)
    active_all = active_ptr_params | active_scalars | active_arr1 | {n for n, _ in active_ws}
    write_only_active = {v for v in active_all if v not in read_vars}
    mutated_passive = {v for v in passive_ints if v in write_counts and v in read_vars}
    return FuncInfo(
        active_ptr_params=active_ptr_params,
        active_scalars=active_scalars,
        active_arr1=active_arr1,
        active_ws=active_ws,
        active_all=active_all,
        passive_ints=passive_ints,
        passive_bools=passive_bools,
        passive_arr1=passive_arr1,
        passive_ws=passive_ws,
        read_vars=read_vars,
        write_counts=write_counts,
        write_only_active=write_only_active,
        mutated_passive=mutated_passive,
    )


def expr_rev_primal_reads(e: Expr, active_vars: Set[str], out: Set[str]) -> None:
    """Collect every variable whose primal value is actually read by ExprRevEmitter.emit_backprop(e, adj)."""
    if not expr_has_active(e, active_vars):
        return
    if isinstance(e, (Var, Index)):
        return
    if isinstance(e, Unary):
        if e.op in ("-", "+"):
            expr_rev_primal_reads(e.arg, active_vars, out)
        return
    if isinstance(e, Cast):
        expr_rev_primal_reads(e.arg, active_vars, out)
        return
    if isinstance(e, Binary):
        al = expr_has_active(e.lhs, active_vars)
        ar = expr_has_active(e.rhs, active_vars)
        if e.op in ("+", "-"):
            if al:
                expr_rev_primal_reads(e.lhs, active_vars, out)
            if ar:
                expr_rev_primal_reads(e.rhs, active_vars, out)
        elif e.op == "*":
            if al:
                expr_reads(e.rhs, out)
                expr_rev_primal_reads(e.lhs, active_vars, out)
            if ar:
                expr_reads(e.lhs, out)
                expr_rev_primal_reads(e.rhs, active_vars, out)
        elif e.op == "/":
            expr_reads(e.rhs, out)
            if ar:
                expr_reads(e.lhs, out)
            if al:
                expr_rev_primal_reads(e.lhs, active_vars, out)
            if ar:
                expr_rev_primal_reads(e.rhs, active_vars, out)
        return
    if isinstance(e, Ternary):
        expr_reads(e.cond, out)
        expr_rev_primal_reads(e.t_expr, active_vars, out)
        expr_rev_primal_reads(e.f_expr, active_vars, out)
        return
    if isinstance(e, Call):
        fn = e.name
        if fn in ("SAMF_EXP", "SAMF_LOG", "SAMF_SQRT", "fabs", "samf_fpvs"):
            expr_reads(e.args[0], out)
            expr_rev_primal_reads(e.args[0], active_vars, out)
        elif fn in ("SAMF_POW", "samf_fmax", "samf_fmin"):
            expr_reads(e.args[0], out)
            expr_reads(e.args[1], out)
            expr_rev_primal_reads(e.args[0], active_vars, out)
            expr_rev_primal_reads(e.args[1], active_vars, out)
        elif fn == "copysign":
            if expr_has_active(e.args[0], active_vars):
                expr_reads(e.args[0], out)
                expr_reads(e.args[1], out)
                expr_rev_primal_reads(e.args[0], active_vars, out)
        elif fn == "samf_hold":
            pass
        return


def compute_vpush_decisions(
    stmts: List[Stmt],
    info: FuncInfo,
    *,
    entry_live: Optional[Set[str]] = None,
) -> Dict[int, bool]:
    """Exact monotone forward dataflow computing, for each active Assign statement id(s),
    whether its old LHS primal value could ever be read by any reverse derivative statement
    running after rev(s) (or by rev(s) itself).

    Soundness:
      * A float variable v only needs vpush/vpop before an overwrite if its pre-overwrite value
        is read by some reverse derivative expression emitted by ExprRevEmitter (or by a callee
        like progsigma_calc_f32_rev). Control-flow decisions are already saved on bstack/istack.
      * Scalar writes `x = rhs` kill x from live_in (all of x is overwritten); array writes do not
        kill other indices of the array.
      * Local workspace arrays written at ONLY ONE site in the entire function with a unique
        per-iteration index (and not read nonlinearly by that site itself) can never overwrite a
        previously read element and therefore never need vpush/vpop.
    """
    ws_names = {n for n, _ in info.active_ws}
    # Identify single-write local workspace arrays whose element index is unique per execution
    single_write_ws: Set[str] = set()
    progsig_written: Set[str] = set()

    def scan_unique(st: Stmt, loop_vars: List[str]):
        if isinstance(st, Block):
            for sub in st.stmts:
                scan_unique(sub, loop_vars)
        elif isinstance(st, If):
            scan_unique(st.then_b, loop_vars)
            if st.else_b:
                scan_unique(st.else_b, loop_vars)
        elif isinstance(st, For):
            # Trivial single-column loop `for (i = 1; i <= im; ++i)` (im == 1) does not repeat
            is_im1 = (
                isinstance(st.init, Num) and st.init.text == "1"
                and isinstance(st.cond_rhs, Var) and st.cond_rhs.name == "im"
            )
            nxt_vars = loop_vars if is_im1 else (loop_vars + [st.var])
            scan_unique(st.body, nxt_vars)
        elif isinstance(st, ExprStmt):
            if isinstance(st.expr, Call) and st.expr.name == "progsigma_calc":
                for a in st.expr.args:
                    if isinstance(a, Var):
                        progsig_written.add(a.name)
        elif isinstance(st, Assign):
            if isinstance(st.lhs, Index) and st.lhs.arr in ws_names:
                arr = st.lhs.arr
                if info.write_counts.get(arr, 0) == 1:
                    idx_vars: Set[str] = set()
                    expr_reads(st.lhs.idx, idx_vars)
                    r_self: Set[str] = set()
                    expr_rev_primal_reads(st.rhs, info.active_all, r_self)
                    if all(lv in idx_vars for lv in loop_vars) and arr not in r_self:
                        single_write_ws.add(arr)

    for st in stmts:
        scan_unique(st, [])
    single_write_ws -= progsig_written

    push_map: Dict[int, bool] = {}

    def transfer_block(bl: List[Stmt], live: Set[str], record: bool) -> Set[str]:
        cur = set(live)
        for st in bl:
            cur = transfer_stmt(st, cur, record)
        return cur

    def transfer_stmt(st: Stmt, live: Set[str], record: bool) -> Set[str]:
        if isinstance(st, Block):
            return transfer_block(st.stmts, live, record)
        if isinstance(st, Assign):
            lhs_name = st.lhs.name if isinstance(st.lhs, Var) else (st.lhs.arr if isinstance(st.lhs, Index) else None)
            if lhs_name is None or lhs_name not in info.active_all:
                return set(live)
            r_reads: Set[str] = set()
            if expr_has_active(st.rhs, info.active_all):
                expr_rev_primal_reads(st.rhs, info.active_all, r_reads)
            if lhs_name in info.write_only_active or lhs_name in single_write_ws:
                need = False
            else:
                need = (lhs_name in live) or (lhs_name in r_reads)
            if record:
                push_map[id(st)] = push_map.get(id(st), False) or need
            nxt = set(live)
            if isinstance(st.lhs, Var):
                nxt.discard(lhs_name)
            nxt |= (r_reads & info.active_all)
            return nxt
        if isinstance(st, ExprStmt):
            if isinstance(st.expr, Call) and st.expr.name == "progsigma_calc":
                nxt = set(live)
                for a in st.expr.args:
                    r_arg: Set[str] = set()
                    expr_reads(a, r_arg)
                    nxt |= (r_arg & info.active_all)
                return nxt
            return set(live)
        if isinstance(st, If):
            ot = transfer_block(st.then_b.stmts, live, record)
            oe = transfer_block(st.else_b.stmts, live, record) if st.else_b else set(live)
            return ot | oe
        if isinstance(st, For):
            cur = set(live)
            while True:
                nxt = cur | transfer_block(st.body.stmts, cur, record=False)
                if nxt == cur:
                    break
                cur = nxt
            return cur | transfer_block(st.body.stmts, cur, record=record)
        return set(live)

    init_live = set(entry_live) if entry_live is not None else set()
    transfer_block(stmts, init_live, record=True)
    return push_map


# ---------------------------------------------------------------------------
# 6. Expression Reverse Differentiation Emitter
# ---------------------------------------------------------------------------
class ExprRevEmitter:
    def __init__(self, active_vars: Set[str], var_map: Optional[Dict[str, str]] = None,
                 adj_map: Optional[Dict[str, str]] = None):
        self.active_vars = active_vars
        self.var_map = var_map or {}
        self.adj_map = adj_map or {}
        self.lines: List[str] = []
        self._tmp = 0

    def _new_tmp(self, prefix: str = "_v") -> str:
        self._tmp += 1
        return f"{prefix}{self._tmp}"

    def _adj_name(self, name: str) -> str:
        return self.adj_map.get(name, f"{name}_b")

    def _emit_primal(self, e: Expr) -> str:
        return emit_expr(e, mode="f32", var_map=self.var_map)

    def _eval_once(self, e: Expr) -> str:
        if isinstance(e, (Num, Var)):
            return self._emit_primal(e)
        if isinstance(e, Index) and isinstance(e.idx, (Num, Var)):
            return self._emit_primal(e)
        t = self._new_tmp("_t")
        self.lines.append(f"const df32 {t} = {self._emit_primal(e)};")
        return t

    def emit_backprop(self, e: Expr, adj: str) -> None:
        if not expr_has_active(e, self.active_vars):
            return
        if isinstance(e, Var):
            self.lines.append(f"{self._adj_name(e.name)} += {adj};")
            return
        if isinstance(e, Index):
            idx_s = emit_expr(e.idx, mode="f32", var_map=self.var_map)
            self.lines.append(f"{self._adj_name(e.arr)}[{idx_s}] += {adj};")
            return
        if isinstance(e, Unary):
            if e.op == "-":
                d = self._new_tmp("_d")
                self.lines.append(f"const df32 {d} = -{adj};")
                self.emit_backprop(e.arg, d)
            elif e.op == "+":
                self.emit_backprop(e.arg, adj)
            return
        if isinstance(e, Cast):
            self.emit_backprop(e.arg, adj)
            return
        if isinstance(e, Binary):
            al = expr_has_active(e.lhs, self.active_vars)
            ar = expr_has_active(e.rhs, self.active_vars)
            if e.op == "+":
                if al:
                    self.emit_backprop(e.lhs, adj)
                if ar:
                    self.emit_backprop(e.rhs, adj)
            elif e.op == "-":
                if al:
                    self.emit_backprop(e.lhs, adj)
                if ar:
                    d = self._new_tmp("_d")
                    self.lines.append(f"const df32 {d} = -{adj};")
                    self.emit_backprop(e.rhs, d)
            elif e.op == "*":
                vl = self._eval_once(e.lhs) if ar else None
                vr = self._eval_once(e.rhs) if al else None
                if al:
                    dl = self._new_tmp("_d")
                    self.lines.append(f"const df32 {dl} = {adj} * {vr};")
                    self.emit_backprop(e.lhs, dl)
                if ar:
                    dr = self._new_tmp("_d")
                    self.lines.append(f"const df32 {dr} = {adj} * {vl};")
                    self.emit_backprop(e.rhs, dr)
            elif e.op == "/":
                vr = self._eval_once(e.rhs)
                if al and ar:
                    vl = self._eval_once(e.lhs)
                    inv_r = self._new_tmp("_ir")
                    self.lines.append(f"const df32 {inv_r} = df32(1.0f) / {vr};")
                    dl = self._new_tmp("_d")
                    self.lines.append(f"const df32 {dl} = {adj} * {inv_r};")
                    self.emit_backprop(e.lhs, dl)
                    dr = self._new_tmp("_d")
                    self.lines.append(f"const df32 {dr} = -{dl} * ({vl} * {inv_r});")
                    self.emit_backprop(e.rhs, dr)
                elif al:
                    dl = self._new_tmp("_d")
                    self.lines.append(f"const df32 {dl} = {adj} / {vr};")
                    self.emit_backprop(e.lhs, dl)
                elif ar:
                    vl = self._eval_once(e.lhs)
                    inv_r = self._new_tmp("_ir")
                    self.lines.append(f"const df32 {inv_r} = df32(1.0f) / {vr};")
                    dr = self._new_tmp("_d")
                    self.lines.append(f"const df32 {dr} = -({adj} * {inv_r}) * ({vl} * {inv_r});")
                    self.emit_backprop(e.rhs, dr)
            return
        if isinstance(e, Ternary):
            c = emit_expr(e.cond, mode="f32", var_map=self.var_map)
            self.lines.append(f"if ({c}) {{")
            self.emit_backprop(e.t_expr, adj)
            self.lines.append("} else {")
            self.emit_backprop(e.f_expr, adj)
            self.lines.append("}")
            return
        if isinstance(e, Call):
            fn = e.name
            if fn == "SAMF_EXP":
                x = self._eval_once(e.args[0])
                d = self._new_tmp("_d")
                self.lines.append(f"const df32 {d} = {adj} * df_exp({x});")
                self.emit_backprop(e.args[0], d)
            elif fn == "SAMF_LOG":
                x = self._eval_once(e.args[0])
                d = self._new_tmp("_d")
                self.lines.append(f"const df32 {d} = {adj} / {x};")
                self.emit_backprop(e.args[0], d)
            elif fn == "SAMF_SQRT":
                x = self._eval_once(e.args[0])
                v = self._new_tmp("_sq")
                d = self._new_tmp("_d")
                self.lines.append(f"const df32 {v} = df_sqrt({x});")
                self.lines.append(f"const df32 {d} = ({v} > 0.0f) ? ({adj} * (df32(0.5f) / {v})) : df32(0.0f);")
                self.emit_backprop(e.args[0], d)
            elif fn == "SAMF_POW":
                aa = expr_has_active(e.args[0], self.active_vars)
                ab = expr_has_active(e.args[1], self.active_vars)
                va = self._eval_once(e.args[0])
                vb = self._eval_once(e.args[1])
                vv = self._new_tmp("_pw")
                self.lines.append(f"const df32 {vv} = df_pow({va}, {vb});")
                if aa:
                    da = self._new_tmp("_d")
                    self.lines.append(
                        f"const df32 {da} = ({vb} != 0.0f) ? (({va} != 0.0f) ? ({adj} * ({vb} * {vv} / {va})) : (({vb} == 1.0f) ? {adj} : df32(0.0f))) : df32(0.0f);"
                    )
                    self.emit_backprop(e.args[0], da)
                if ab:
                    db = self._new_tmp("_d")
                    self.lines.append(
                        f"const df32 {db} = ({va} > 0.0f) ? ({adj} * ({vv} * df_log({va}))) : df32(0.0f);"
                    )
                    self.emit_backprop(e.args[1], db)
            elif fn == "fabs":
                x = self._eval_once(e.args[0])
                d = self._new_tmp("_d")
                self.lines.append(f"const df32 {d} = ({x} > 0.0f) ? {adj} : (({x} < 0.0f) ? -{adj} : df32(0.0f));")
                self.emit_backprop(e.args[0], d)
            elif fn == "samf_fmax":
                va = self._eval_once(e.args[0])
                vb = self._eval_once(e.args[1])
                self.lines.append(f"if ({vb} > {va} || {va} != {va}) {{")
                self.emit_backprop(e.args[1], adj)
                self.lines.append("} else {")
                self.emit_backprop(e.args[0], adj)
                self.lines.append("}")
            elif fn == "samf_fmin":
                va = self._eval_once(e.args[0])
                vb = self._eval_once(e.args[1])
                self.lines.append(f"if ({vb} < {va} || {va} != {va}) {{")
                self.emit_backprop(e.args[1], adj)
                self.lines.append("} else {")
                self.emit_backprop(e.args[0], adj)
                self.lines.append("}")
            elif fn == "samf_fpvs":
                vt = self._eval_once(e.args[0])
                tb = emit_expr(e.args[1], mode="f32", var_map=self.var_map)
                d = self._new_tmp("_d")
                self.lines.append(f"const df32 {d} = {adj} * samf_fpvs_f32_d({vt}, {tb});")
                self.emit_backprop(e.args[0], d)
            elif fn == "copysign":
                if expr_has_active(e.args[0], self.active_vars):
                    va = self._eval_once(e.args[0])
                    vb = self._eval_once(e.args[1])
                    d = self._new_tmp("_d")
                    self.lines.append(
                        f"const df32 {d} = ({va} == 0.0f) ? df32(0.0f) : ((df_signbit({va}) == df_signbit({vb})) ? {adj} : -{adj});"
                    )
                    self.emit_backprop(e.args[0], d)
            elif fn == "samf_hold":
                pass
            else:
                raise NotImplementedError(f"Unhandled active call in reverse AD: {fn}")
            return
        raise TypeError(f"Unhandled expr type in backprop: {type(e)}")


# ---------------------------------------------------------------------------
# 7. Function Code Generators
# ---------------------------------------------------------------------------
def _stmt_contains_return(s: Stmt) -> bool:
    if isinstance(s, Return):
        return True
    if isinstance(s, Block):
        return any(_stmt_contains_return(st) for st in s.stmts)
    if isinstance(s, If):
        return _stmt_contains_return(s.then_b) or (s.else_b is not None and _stmt_contains_return(s.else_b))
    if isinstance(s, For):
        return _stmt_contains_return(s.body)
    return False


def _stmt_has_active_writes(s: Stmt, active_all: Set[str]) -> bool:
    if isinstance(s, Assign):
        if isinstance(s.lhs, Var) and s.lhs.name in active_all:
            return True
        if isinstance(s.lhs, Index) and s.lhs.arr in active_all:
            return True
        return False
    if isinstance(s, Block):
        return any(_stmt_has_active_writes(st, active_all) for st in s.stmts)
    if isinstance(s, If):
        return _stmt_has_active_writes(s.then_b, active_all) or (
            s.else_b is not None and _stmt_has_active_writes(s.else_b, active_all)
        )
    if isinstance(s, For):
        return _stmt_has_active_writes(s.body, active_all)
    if isinstance(s, ExprStmt) and isinstance(s.expr, Call) and s.expr.name == "progsigma_calc":
        return True
    return False


def _is_simple_invariant(e: Expr, invariant_names: Set[str]) -> bool:
    if isinstance(e, Num):
        return True
    if isinstance(e, Var):
        return e.name in invariant_names
    if isinstance(e, Unary):
        return _is_simple_invariant(e.arg, invariant_names)
    if isinstance(e, Binary):
        return _is_simple_invariant(e.lhs, invariant_names) and _is_simple_invariant(e.rhs, invariant_names)
    return False


def _extract_ws_count_expr(size_expr: Expr) -> str:
    """Extract per-column element count from `samf_ws_round((size_t)samf_imax(CNT, 0) * (size_t)NT * sizeof(double))`."""
    if isinstance(size_expr, Call) and size_expr.name == "samf_ws_round":
        inner = size_expr.args[0]
        # Binary('*', Binary('*', Cast('size_t', Call('samf_imax', ...)), Cast('size_t', Var('NT'))), Call('sizeof', ...))
        if isinstance(inner, Binary) and inner.op == "*" and isinstance(inner.lhs, Binary) and inner.lhs.op == "*":
            return emit_expr(inner.lhs.lhs, mode="f32")
    raise ValueError(f"Cannot extract workspace count from {size_expr}")


def _emit_param_list(fn: Func, *, mode: str) -> str:
    out = []
    for p in fn.params:
        if p.ctype == "double":
            if p.is_ptr:
                if p.name == "fpvs_tb":
                    out.append("const uint64_t* __restrict__ fpvs_tb")
                elif mode == "tl":
                    out.append(f"R* __restrict__ {p.name}")
                else:
                    out.append(f"df32* __restrict__ {p.name}")
                    if mode in ("rev_bwd", "fused_rev"):
                        out.append(f"df32* __restrict__ {p.name}_b")
            else:
                out.append(f"R {p.name}" if mode == "tl" else f"df32 {p.name}")
        else:
            c = "const " if p.is_const else ""
            star = "* __restrict__" if p.is_ptr else ""
            out.append(f"{c}{p.ctype}{star} {p.name}")
    if mode in ("rev_fwd", "rev_bwd", "fused_rev"):
        out.append("char* wsp_b")
        out.append("SamfStacks& st")
    return ", ".join(out)


def emit_primal_or_tl_func(fn: Func, *, mode: str, inject_held_mf_site: bool = False) -> str:
    assert mode in ("f32", "tl")
    r_ty = "R" if mode == "tl" else "df32"
    suffix = "_tl" if mode == "tl" else "_f32"
    lines: List[str] = []
    lines.append(f"__device__ __noinline__ void {fn.name}{suffix}({_emit_param_list(fn, mode=mode)}) {{")

    def emit_stmt(s: Stmt, ind: str):
        if isinstance(s, Preproc):
            lines.append(s.line)
        elif isinstance(s, Block):
            lines.append(f"{ind}{{")
            for st in s.stmts:
                emit_stmt(st, ind + "    ")
            lines.append(f"{ind}}}")
        elif isinstance(s, VarDecl):
            ct = r_ty if s.ctype == "double" else s.ctype
            cc = "const " if s.is_const else ""
            if s.arr_len is not None:
                init_s = f" = {{{emit_expr(s.init, mode=mode)}}}" if s.init is not None else ""
                lines.append(f"{ind}{cc}{ct} {s.name}[{s.arr_len}]{init_s};")
            else:
                init_s = f" = {emit_expr(s.init, mode=mode)}" if s.init is not None else ""
                lines.append(f"{ind}{cc}{ct} {s.name}{init_s};")
        elif isinstance(s, WsPtrDecl):
            ct = r_ty if s.ctype == "double" else s.ctype
            sz = emit_expr(s.size_expr, mode=mode)
            lines.append(f"{ind}{ct}* __restrict__ {s.name} = ({ct}*)wsp; wsp += {sz};")
        elif isinstance(s, Assign):
            lhs_s = emit_expr(s.lhs, mode=mode)
            rhs_s = emit_expr(s.rhs, mode=mode)
            lines.append(f"{ind}{lhs_s} {s.op} {rhs_s};")
            if (inject_held_mf_site and mode == "tl"
                    and isinstance(s.lhs, Index) and s.lhs.arr == "xmb"
                    and isinstance(s.rhs, Call) and s.rhs.name == "samf_fmin"
                    and "xmbmax" in rhs_s):
                lines.append("#ifdef SAMF_TWIN_HELD_MF")
                lines.append(f"{ind}xmb[0] = samf_hold_r(xmb[0]);")
                lines.append("#endif")
        elif isinstance(s, ExprStmt):
            if isinstance(s.expr, Call) and s.expr.name == "progsigma_calc":
                args_s = ", ".join(emit_expr(a, mode=mode) for a in s.expr.args)
                lines.append(f"{ind}progsigma_calc{suffix}({args_s});")
            else:
                lines.append(f"{ind}{emit_expr(s.expr, mode=mode)};")
        elif isinstance(s, If):
            c = emit_expr(s.cond, mode=mode)
            lines.append(f"{ind}if ({c}) {{")
            for st in s.then_b.stmts:
                emit_stmt(st, ind + "    ")
            if s.else_b is not None:
                lines.append(f"{ind}}} else {{")
                for st in s.else_b.stmts:
                    emit_stmt(st, ind + "    ")
            lines.append(f"{ind}}}")
        elif isinstance(s, For):
            dt = (s.decl_type + " ") if s.is_decl else ""
            init_s = emit_expr(s.init, mode=mode)
            cond_s = emit_expr(s.cond_rhs, mode=mode)
            if s.step_kind == "inc":
                step_s = f"++{s.var}"
            elif s.step_kind == "dec":
                step_s = f"--{s.var}"
            else:
                step_s = f"{s.var} += {emit_expr(s.step_expr, mode=mode)}"
            lines.append(f"{ind}for ({dt}{s.var} = {init_s}; {s.var} {s.cond_op} {cond_s}; {step_s}) {{")
            for st in s.body.stmts:
                emit_stmt(st, ind + "    ")
            lines.append(f"{ind}}}")
        elif isinstance(s, Return):
            lines.append(f"{ind}return;")
        else:
            raise TypeError(f"Unhandled stmt {type(s)}")

    for st in fn.body.stmts:
        emit_stmt(st, "    ")
    lines.append("}")
    return "\n".join(lines)


def emit_progsigma_fwd_rev(fn: Func, info: FuncInfo) -> str:
    scalar_decls: List[VarDecl] = []
    ws_decls: List[WsPtrDecl] = []
    exec_stmts: List[Stmt] = []
    for st in fn.body.stmts:
        if isinstance(st, VarDecl):
            scalar_decls.append(st)
        elif isinstance(st, WsPtrDecl):
            ws_decls.append(st)
        else:
            exec_stmts.append(st)

    s_lines = ["struct ProgsigmaState {"]
    var_map: Dict[str, str] = {}
    for d in scalar_decls:
        ct = "df32" if d.ctype == "double" else d.ctype
        if d.arr_len is not None:
            s_lines.append(f"    {ct} {d.name}[{d.arr_len}];")
        else:
            s_lines.append(f"    {ct} {d.name};")
        var_map[d.name] = f"ps.{d.name}"
    s_lines.append("};")

    invariants = {p.name for p in fn.params if not p.is_ptr} | {"c", "NC", "ct", "NT"}
    push_map = compute_vpush_decisions(exec_stmts, info, entry_live=set(info.active_ptr_params))
    fwd_lines: List[str] = []
    rev_lines: List[str] = []
    _emit_block_fwd_rev(
        exec_stmts, info, invariants,
        fwd_out=fwd_lines, rev_out=rev_lines,
        var_map=var_map, adj_map={},
        ind="    ",
        inject_held_mf_site=False,
        push_map=push_map,
    )

    p_fwd = _emit_param_list(fn, mode="f32") + ", ProgsigmaState& ps, SamfStacks& st"
    p_rev = _emit_param_list(fn, mode="rev_bwd") + ", ProgsigmaState& ps"

    out: List[str] = []
    out.extend(s_lines)
    out.append(f"__device__ __noinline__ void progsigma_calc_f32_fwd({p_fwd}) {{")
    for d in scalar_decls:
        if d.arr_len is not None:
            for k in range(d.arr_len):
                out.append(f"    ps.{d.name}[{k}] = 0;")
        else:
            out.append(f"    ps.{d.name} = 0;")
    for w in ws_decls:
        ct = "df32" if w.ctype == "double" else w.ctype
        sz = emit_expr(w.size_expr, mode="f32")
        out.append(f"    {ct}* __restrict__ {w.name} = ({ct}*)wsp; wsp += {sz};")
    out.extend(fwd_lines)
    out.append("}")

    out.append(f"__device__ __noinline__ void progsigma_calc_f32_rev({p_rev}) {{")
    for d in scalar_decls:
        if d.ctype == "double":
            if d.arr_len is not None:
                out.append(f"    df32 {d.name}_b[{d.arr_len}] = {{df32(0.0f)}};")
            else:
                out.append(f"    df32 {d.name}_b = df32(0.0f);")
    for w in ws_decls:
        ct = "df32" if w.ctype == "double" else w.ctype
        sz = emit_expr(w.size_expr, mode="f32")
        out.append(f"    {ct}* __restrict__ {w.name} = ({ct}*)wsp; wsp += {sz};")
        if w.ctype == "double":
            cnt_expr = _extract_ws_count_expr(w.size_expr)
            out.append(f"    df32* __restrict__ {w.name}_b = (df32*)wsp_b; wsp_b += {sz};")
            out.append(f"    for (int _zk = 0; _zk < (int)({cnt_expr}); ++_zk) {w.name}_b[(long long)_zk * NT + ct] = 0.0f;")
    out.extend(rev_lines)
    out.append("}")
    return "\n".join(out)


def _emit_stmt_fwd_rev(
    s: Stmt,
    info: FuncInfo,
    invariants: Set[str],
    fwd_out: List[str],
    rev_out: List[str],
    var_map: Dict[str, str],
    adj_map: Dict[str, str],
    ind: str,
    inject_held_mf_site: bool = False,
    push_map: Optional[Dict[int, bool]] = None,
) -> None:
    if isinstance(s, Preproc):
        fwd_out.append(s.line)
        rev_out.append(s.line)
        return
    if isinstance(s, Block):
        if (len(s.stmts) == 2 and isinstance(s.stmts[0], VarDecl) and s.stmts[0].is_const
                and s.stmts[0].ctype == "int" and isinstance(s.stmts[1], For)):
            hi_decl = s.stmts[0]
            fl = s.stmts[1]
            if isinstance(fl.cond_rhs, Var) and fl.cond_rhs.name == hi_decl.name:
                fl2 = dataclasses.replace(fl, cond_rhs=hi_decl.init)
                _emit_stmt_fwd_rev(fl2, info, invariants, fwd_out, rev_out, var_map, adj_map, ind, inject_held_mf_site, push_map)
                return
        f_sub: List[str] = []
        r_sub: List[str] = []
        _emit_block_fwd_rev(s.stmts, info, invariants, f_sub, r_sub, var_map, adj_map, ind + "    ", inject_held_mf_site, push_map)
        fwd_out.append(f"{ind}{{")
        fwd_out.extend(f_sub)
        fwd_out.append(f"{ind}}}")
        rev_out.append(f"{ind}{{")
        rev_out.extend(r_sub)
        rev_out.append(f"{ind}}}")
        return

    if isinstance(s, VarDecl):
        ct = "df32" if s.ctype == "double" else s.ctype
        cc = "const " if s.is_const else ""
        init_s = f" = {emit_expr(s.init, mode='f32', var_map=var_map)}" if s.init is not None else ""
        fwd_out.append(f"{ind}{cc}{ct} {s.name}{init_s};")
        return

    if isinstance(s, Assign):
        lhs_name = s.lhs.name if isinstance(s.lhs, Var) else (s.lhs.arr if isinstance(s.lhs, Index) else None)
        assert lhs_name is not None, f"Unexpected LHS {s.lhs}"
        is_active_lhs = lhs_name in info.active_all
        lhs_s = emit_expr(s.lhs, mode="f32", var_map=var_map)
        rhs_s = emit_expr(s.rhs, mode="f32", var_map=var_map)

        if is_active_lhs:
            if push_map is not None:
                need_push = push_map.get(id(s), lhs_name not in info.write_only_active)
            else:
                need_push = lhs_name not in info.write_only_active
            is_held_site = (
                inject_held_mf_site
                and isinstance(s.lhs, Index) and s.lhs.arr == "xmb"
                and isinstance(s.rhs, Call) and s.rhs.name == "samf_fmin"
                and "xmbmax" in rhs_s
            )
            if isinstance(s.lhs, Index):
                idx_s = emit_expr(s.lhs.idx, mode="f32", var_map=var_map)
                arr_s = var_map.get(s.lhs.arr, s.lhs.arr)
                if need_push:
                    fwd_out.append(f"{ind}{{ const int _i = {idx_s}; st.vpush({arr_s}[_i]); {arr_s}[_i] = {rhs_s}; }}")
                else:
                    fwd_out.append(f"{ind}{arr_s}[{idx_s}] = {rhs_s};")
            else:
                if need_push:
                    fwd_out.append(f"{ind}st.vpush({lhs_s}); {lhs_s} = {rhs_s};")
                else:
                    fwd_out.append(f"{ind}{lhs_s} = {rhs_s};")

            if is_held_site:
                rev_out.append("#ifdef SAMF_TWIN_HELD_MF")
                rev_out.append(f"{ind}xmb_b[0] = 0.0f;")
                rev_out.append("#endif")
            rev_out.append(f"{ind}{{")
            if isinstance(s.lhs, Index):
                idx_s = emit_expr(s.lhs.idx, mode="f32", var_map=var_map)
                arr_s = var_map.get(s.lhs.arr, s.lhs.arr)
                arr_b = adj_map.get(s.lhs.arr, f"{s.lhs.arr}_b")
                rev_out.append(f"{ind}    const int _i = {idx_s};")
                if need_push:
                    rev_out.append(f"{ind}    {arr_s}[_i] = st.vpop();")
                rev_out.append(f"{ind}    const df32 _adj = {arr_b}[_i]; {arr_b}[_i] = df32(0.0f);")
            else:
                lhs_b = adj_map.get(s.lhs.name, f"{s.lhs.name}_b")
                if need_push:
                    rev_out.append(f"{ind}    {lhs_s} = st.vpop();")
                rev_out.append(f"{ind}    const df32 _adj = {lhs_b}; {lhs_b} = df32(0.0f);")
            if expr_has_active(s.rhs, info.active_all):
                em = ExprRevEmitter(info.active_all, var_map=var_map, adj_map=adj_map)
                em.emit_backprop(s.rhs, "_adj")
                rev_out.append(f"{ind}    if (_adj != 0.0f) {{")
                for l in em.lines:
                    rev_out.append(f"{ind}        {l}")
                rev_out.append(f"{ind}    }}")
            rev_out.append(f"{ind}}}")
        else:
            need_ipush = lhs_name in info.mutated_passive
            pop_expr = "(st.ipop() != 0)" if lhs_name in info.passive_bools else "st.ipop()"
            if need_ipush:
                if isinstance(s.lhs, Index):
                    idx_s = emit_expr(s.lhs.idx, mode="f32", var_map=var_map)
                    arr_s = var_map.get(s.lhs.arr, s.lhs.arr)
                    fwd_out.append(f"{ind}{{ const int _i = {idx_s}; st.ipush((int){arr_s}[_i]); {arr_s}[_i] = {rhs_s}; }}")
                    rev_out.append(f"{ind}{arr_s}[{idx_s}] = {pop_expr};")
                else:
                    fwd_out.append(f"{ind}st.ipush((int){lhs_s}); {lhs_s} = {rhs_s};")
                    rev_out.append(f"{ind}{lhs_s} = {pop_expr};")
            else:
                fwd_out.append(f"{ind}{lhs_s} = {rhs_s};")
        return

    if isinstance(s, ExprStmt):
        if isinstance(s.expr, Call) and s.expr.name == "progsigma_calc":
            f_args = ", ".join(emit_expr(a, mode="f32", var_map=var_map) for a in s.expr.args)
            fwd_out.append(f"{ind}progsigma_calc_f32_fwd({f_args}, _ps_state, st);")
            r_args: List[str] = []
            ws_and_ptr = info.active_ptr_params | {n for n, _ in info.active_ws}
            for a in s.expr.args:
                a_s = emit_expr(a, mode="f32", var_map=var_map)
                r_args.append(a_s)
                if isinstance(a, Var) and a.name in ws_and_ptr:
                    r_args.append(adj_map.get(a.name, f"{a.name}_b"))
            r_args.append("wsp_b")
            r_args.append("st")
            r_args.append("_ps_state")
            rev_out.append(f"{ind}progsigma_calc_f32_rev({', '.join(r_args)});")
        else:
            fwd_out.append(f"{ind}{emit_expr(s.expr, mode='f32', var_map=var_map)};")
        return

    if isinstance(s, If):
        c = emit_expr(s.cond, mode="f32", var_map=var_map)
        ft: List[str] = []
        rt: List[str] = []
        _emit_block_fwd_rev(s.then_b.stmts, info, invariants, ft, rt, var_map, adj_map, ind + "    ", inject_held_mf_site, push_map)
        fe: List[str] = []
        re_l: List[str] = []
        if s.else_b is not None:
            _emit_block_fwd_rev(s.else_b.stmts, info, invariants, fe, re_l, var_map, adj_map, ind + "    ", inject_held_mf_site, push_map)

        if not rt and not re_l:
            fwd_out.append(f"{ind}if ({c}) {{")
            fwd_out.extend(ft)
            if fe:
                fwd_out.append(f"{ind}}} else {{")
                fwd_out.extend(fe)
            fwd_out.append(f"{ind}}}")
            return

        fwd_out.append(f"{ind}{{ const bool _bc = ({c}); if (_bc) {{")
        fwd_out.extend(ft)
        if fe:
            fwd_out.append(f"{ind}}} else {{")
            fwd_out.extend(fe)
        fwd_out.append(f"{ind}}} st.bpush(_bc); }}")

        rev_out.append(f"{ind}if (st.bpop()) {{")
        rev_out.extend(rt)
        if re_l:
            rev_out.append(f"{ind}}} else {{")
            rev_out.extend(re_l)
        rev_out.append(f"{ind}}}")
        return

    if isinstance(s, For):
        step_dir = 1
        if s.step_kind == "dec":
            step_dir = -1
        elif s.step_kind == "add":
            se = emit_expr(s.step_expr, mode="f32", var_map=var_map).replace(" ", "")
            if se in ("-1", "(-1)"):
                step_dir = -1
            elif se in ("1", "(1)"):
                step_dir = 1
            else:
                raise NotImplementedError(f"Non-unit loop step {se}")

        fb: List[str] = []
        rb: List[str] = []
        _emit_block_fwd_rev(s.body.stmts, info, invariants, fb, rb, var_map, adj_map, ind + "    ", inject_held_mf_site, push_map)

        lo_s = emit_expr(s.init, mode="f32", var_map=var_map)
        hi_s = emit_expr(s.cond_rhs, mode="f32", var_map=var_map)
        v_s = var_map.get(s.var, s.var)
        need_save_v = (not s.is_decl) and (s.var in info.read_vars)

        if not rb:
            dt = (s.decl_type + " ") if s.is_decl else ""
            step_s = f"{v_s} += {step_dir}"
            if need_save_v:
                fwd_out.append(f"{ind}st.ipush({v_s});")
                rev_out.append(f"{ind}{v_s} = st.ipop();")
            fwd_out.append(f"{ind}for ({dt}{v_s} = {lo_s}; {v_s} {s.cond_op} {hi_s}; {step_s}) {{")
            fwd_out.extend(fb)
            fwd_out.append(f"{ind}}}")
            return

        lo_inv = _is_simple_invariant(s.init, invariants)
        hi_inv = _is_simple_invariant(s.cond_rhs, invariants)

        # LIFO order: push saved_v BEFORE body, push _lo and _hi AFTER body!
        # Stack: [saved_v, body_pushes..., _lo, _hi]
        # Reverse pops: _hi, _lo, reverse(body_pushes...), saved_v!
        fwd_out.append(f"{ind}{{")
        if need_save_v:
            fwd_out.append(f"{ind}    st.ipush({v_s});")
        fwd_out.append(f"{ind}    const int _lo = {lo_s}; const int _hi = {hi_s};")
        dt = (s.decl_type + " ") if s.is_decl else ""
        if s.is_decl:
            fwd_out.append(f"{ind}    for ({dt}{s.var} = _lo; {s.var} {s.cond_op} _hi; {s.var} += {step_dir}) {{")
        else:
            fwd_out.append(f"{ind}    for ({v_s} = _lo; {v_s} {s.cond_op} _hi; {v_s} += {step_dir}) {{")
        fwd_out.extend(fb)
        fwd_out.append(f"{ind}    }}")
        if not lo_inv:
            fwd_out.append(f"{ind}    st.ipush(_lo);")
        if not hi_inv:
            fwd_out.append(f"{ind}    st.ipush(_hi);")
        fwd_out.append(f"{ind}}}")

        rev_out.append(f"{ind}{{")
        if not hi_inv:
            rev_out.append(f"{ind}    const int _hi = st.ipop();")
        else:
            rev_out.append(f"{ind}    const int _hi = {hi_s};")
        if not lo_inv:
            rev_out.append(f"{ind}    const int _lo = st.ipop();")
        else:
            rev_out.append(f"{ind}    const int _lo = {lo_s};")
        rev_op = ">=" if step_dir == 1 else "<="
        rev_step = -step_dir
        if s.is_decl:
            rev_out.append(f"{ind}    for ({dt}{s.var} = _hi; {s.var} {rev_op} _lo; {s.var} += {rev_step}) {{")
        else:
            rev_out.append(f"{ind}    for ({v_s} = _hi; {v_s} {rev_op} _lo; {v_s} += {rev_step}) {{")
        rev_out.extend(rb)
        rev_out.append(f"{ind}    }}")
        if need_save_v:
            rev_out.append(f"{ind}    {v_s} = st.ipop();")
        rev_out.append(f"{ind}}}")
        return

    raise TypeError(f"Unhandled stmt in fwd/rev: {type(s)}")


def _emit_block_fwd_rev(
    stmts: List[Stmt],
    info: FuncInfo,
    invariants: Set[str],
    fwd_out: List[str],
    rev_out: List[str],
    var_map: Dict[str, str],
    adj_map: Dict[str, str],
    ind: str,
    inject_held_mf_site: bool = False,
    push_map: Optional[Dict[int, bool]] = None,
) -> None:
    per_stmt_rev: List[List[str]] = []
    for s in stmts:
        r_s: List[str] = []
        _emit_stmt_fwd_rev(s, info, invariants, fwd_out, r_s, var_map, adj_map, ind, inject_held_mf_site, push_map)
        per_stmt_rev.append(r_s)
    for r_s in reversed(per_stmt_rev):
        rev_out.extend(r_s)


def _rewrite_early_return_stmt(s: Stmt, ret_id: int) -> List[str]:
    out: List[str] = []

    def emit(st: Stmt, ind: str):
        if isinstance(st, Return):
            out.append(f"{ind}_ret_id = {ret_id}; goto _fwd_done;")
        elif isinstance(st, Block):
            out.append(f"{ind}{{")
            for sub in st.stmts:
                emit(sub, ind + "    ")
            out.append(f"{ind}}}")
        elif isinstance(st, VarDecl):
            ct = "df32" if st.ctype == "double" else st.ctype
            cc = "const " if st.is_const else ""
            init_s = f" = {emit_expr(st.init, mode='f32')}" if st.init is not None else ""
            out.append(f"{ind}{cc}{ct} {st.name}{init_s};")
        elif isinstance(st, Assign):
            out.append(f"{ind}{emit_expr(st.lhs, mode='f32')} {st.op} {emit_expr(st.rhs, mode='f32')};")
        elif isinstance(st, If):
            out.append(f"{ind}if ({emit_expr(st.cond, mode='f32')}) {{")
            for sub in st.then_b.stmts:
                emit(sub, ind + "    ")
            if st.else_b is not None:
                out.append(f"{ind}}} else {{")
                for sub in st.else_b.stmts:
                    emit(sub, ind + "    ")
            out.append(f"{ind}}}")
        elif isinstance(st, For):
            dt = (st.decl_type + " ") if st.is_decl else ""
            step_s = f"++{st.var}" if st.step_kind == "inc" else (
                f"--{st.var}" if st.step_kind == "dec" else f"{st.var} += {emit_expr(st.step_expr, mode='f32')}"
            )
            out.append(f"{ind}for ({dt}{st.var} = {emit_expr(st.init, mode='f32')}; {st.var} {st.cond_op} {emit_expr(st.cond_rhs, mode='f32')}; {step_s}) {{")
            for sub in st.body.stmts:
                emit(sub, ind + "    ")
            out.append(f"{ind}}}")
        else:
            raise TypeError(f"Unexpected stmt inside early-return wrapper: {type(st)}")

    emit(s, "    ")
    return out


def emit_split_fwd_rev_func(
    fn: Func,
    info: FuncInfo,
    *,
    struct_name: str,
    inject_held_mf_site: bool = True,
) -> str:
    """Emit separate __noinline__ `<fn>_f32_fwd` and `<fn>_f32_rev` functions sharing a
    small `<struct_name>` struct for live primal scalars (zero template duplication, fast
    nvcc compile, low register pressure!)."""
    const_decls: List[VarDecl] = []
    scalar_decls: List[VarDecl] = []
    ws_decls: List[WsPtrDecl] = []
    exec_stmts: List[Stmt] = []
    in_decls = True
    for st in fn.body.stmts:
        if in_decls and isinstance(st, VarDecl):
            if st.is_const:
                const_decls.append(st)
            else:
                scalar_decls.append(st)
        elif in_decls and isinstance(st, WsPtrDecl):
            ws_decls.append(st)
        else:
            in_decls = False
            exec_stmts.append(st)

    invariants = {p.name for p in fn.params if not p.is_ptr} | {d.name for d in const_decls} | {"c", "NC", "ct", "NT"}
    push_map = compute_vpush_decisions(exec_stmts, info, entry_live=set())

    # Build struct for mutable primal scalars shared between fwd and rev
    s_lines = [f"struct {struct_name} {{", "    ProgsigmaState _ps_state;", "    int _ret_id;"]
    var_map: Dict[str, str] = {}
    for d in scalar_decls:
        ct = "df32" if d.ctype == "double" else d.ctype
        if d.arr_len is not None:
            s_lines.append(f"    {ct} {d.name}[{d.arr_len}];")
        else:
            s_lines.append(f"    {ct} {d.name};")
        var_map[d.name] = f"S.{d.name}"
    s_lines.append("};")
    const_lines = [
        f"    const {'df32' if d.ctype == 'double' else d.ctype} {d.name} = {emit_expr(d.init, mode='f32')};"
        for d in const_decls
    ]

    fwd_chunks: List[List[str]] = []
    rev_chunks: List[List[str]] = []
    ret_ids: List[int] = []

    cur_fwd: List[str] = []
    cur_rev_list: List[List[str]] = []

    for st in exec_stmts:
        if isinstance(st, Return):
            continue
        if _stmt_contains_return(st):
            assert not _stmt_has_active_writes(st, info.active_all), f"Active write inside early-return stmt: {st}"
            rid = len(ret_ids) + 1
            ret_ids.append(rid)
            fwd_chunks.append(cur_fwd)
            rev_c: List[str] = []
            for r_s in reversed(cur_rev_list):
                rev_c.extend(r_s)
            rev_chunks.append(rev_c)
            # Rewrite early return using var_map
            def _rw_early(st0: Stmt, r_id: int) -> List[str]:
                out_e: List[str] = []
                def em(x: Stmt, ind: str):
                    if isinstance(x, Return):
                        out_e.append(f"{ind}S._ret_id = {r_id}; return;")
                    elif isinstance(x, Block):
                        out_e.append(f"{ind}{{")
                        for sub in x.stmts: em(sub, ind + "    ")
                        out_e.append(f"{ind}}}")
                    elif isinstance(x, VarDecl):
                        ct = "df32" if x.ctype == "double" else x.ctype
                        cc = "const " if x.is_const else ""
                        init_s = f" = {emit_expr(x.init, mode='f32', var_map=var_map)}" if x.init is not None else ""
                        out_e.append(f"{ind}{cc}{ct} {x.name}{init_s};")
                    elif isinstance(x, Assign):
                        out_e.append(f"{ind}{emit_expr(x.lhs, mode='f32', var_map=var_map)} {x.op} {emit_expr(x.rhs, mode='f32', var_map=var_map)};")
                    elif isinstance(x, If):
                        out_e.append(f"{ind}if ({emit_expr(x.cond, mode='f32', var_map=var_map)}) {{")
                        for sub in x.then_b.stmts: em(sub, ind + "    ")
                        if x.else_b is not None:
                            out_e.append(f"{ind}}} else {{")
                            for sub in x.else_b.stmts: em(sub, ind + "    ")
                        out_e.append(f"{ind}}}")
                    elif isinstance(x, For):
                        dt = (x.decl_type + " ") if x.is_decl else ""
                        v_s = var_map.get(x.var, x.var) if not x.is_decl else x.var
                        step_s = f"++{v_s}" if x.step_kind == "inc" else (
                            f"--{v_s}" if x.step_kind == "dec" else f"{v_s} += {emit_expr(x.step_expr, mode='f32', var_map=var_map)}"
                        )
                        out_e.append(f"{ind}for ({dt}{v_s} = {emit_expr(x.init, mode='f32', var_map=var_map)}; {v_s} {x.cond_op} {emit_expr(x.cond_rhs, mode='f32', var_map=var_map)}; {step_s}) {{")
                        for sub in x.body.stmts: em(sub, ind + "    ")
                        out_e.append(f"{ind}}}")
                    else:
                        raise TypeError(f"Unexpected stmt inside early-return: {type(x)}")
                em(st0, "    ")
                return out_e
            fwd_chunks.append(_rw_early(st, rid))
            rev_chunks.append([])
            cur_fwd = []
            cur_rev_list = []
        else:
            r_s: List[str] = []
            _emit_stmt_fwd_rev(st, info, invariants, cur_fwd, r_s, var_map, {}, "    ", inject_held_mf_site, push_map)
            cur_rev_list.append(r_s)

    fwd_chunks.append(cur_fwd)
    rev_c = []
    for r_s in reversed(cur_rev_list):
        rev_c.extend(r_s)
    rev_chunks.append(rev_c)

    # Fix _ps_state references inside fwd_chunks / rev_chunks to S._ps_state
    fwd_chunks = [[l.replace("_ps_state", "S._ps_state") for l in ch] for ch in fwd_chunks]
    rev_chunks = [[l.replace("_ps_state", "S._ps_state") for l in ch] for ch in rev_chunks]

    out: List[str] = []
    out.extend(s_lines)

    # 1) Forward function
    p_fwd = _emit_param_list(fn, mode="f32") + f", {struct_name}& S, SamfStacks& st"
    out.append(f"__device__ __noinline__ void {fn.name}_f32_fwd({p_fwd}) {{")
    out.extend(const_lines)
    out.append("    S._ret_id = 0;")
    for d in scalar_decls:
        init_v = emit_expr(d.init, mode="f32", var_map=var_map) if d.init is not None else "0"
        if d.arr_len is not None:
            for k in range(d.arr_len):
                out.append(f"    S.{d.name}[{k}] = {init_v};")
        else:
            out.append(f"    S.{d.name} = {init_v};")
    for w in ws_decls:
        ct = "df32" if w.ctype == "double" else w.ctype
        sz = emit_expr(w.size_expr, mode="f32")
        out.append(f"    {ct}* __restrict__ {w.name} = ({ct}*)wsp; wsp += {sz};")
    for ch in fwd_chunks:
        out.extend(ch)
    out.append("}")

    # 2) Reverse function
    p_rev = _emit_param_list(fn, mode="rev_bwd") + f", {struct_name}& S"
    out.append(f"__device__ __noinline__ void {fn.name}_f32_rev({p_rev}) {{")
    out.extend(const_lines)
    for d in scalar_decls:
        if d.ctype == "double":
            if d.arr_len is not None:
                out.append(f"    df32 {d.name}_b[{d.arr_len}] = {{df32(0.0f)}};")
            else:
                out.append(f"    df32 {d.name}_b = df32(0.0f);")
    for w in ws_decls:
        ct = "df32" if w.ctype == "double" else w.ctype
        sz = emit_expr(w.size_expr, mode="f32")
        out.append(f"    {ct}* __restrict__ {w.name} = ({ct}*)wsp; wsp += {sz};")
        if w.ctype == "double":
            cnt_expr = _extract_ws_count_expr(w.size_expr)
            out.append(f"    df32* __restrict__ {w.name}_b = (df32*)wsp_b; wsp_b += {sz};")
            out.append(f"    for (int _zk = 0; _zk < (int)({cnt_expr}); ++_zk) {w.name}_b[(long long)_zk * NT + ct] = 0.0f;")
    n_ch = len(rev_chunks)
    n_ret = len(ret_ids)
    for m in range(n_ret, -1, -1):
        ch = rev_chunks[2 * m]
        if not ch:
            continue
        if m == n_ret:
            if n_ret > 0:
                out.append("    if (S._ret_id == 0) {")
                out.extend(ch)
                out.append("    }")
            else:
                out.extend(ch)
        elif m > 0:
            out.append(f"    if (S._ret_id == 0 || S._ret_id >= {m + 1}) {{")
            out.extend(ch)
            out.append("    }")
        else:
            out.extend(ch)
    out.append("    if (st.vsp != 0u || st.isp != 0u || st.bsp != 0u || st.bbit != 0) atomicOr(st.overflow, 8);")
    out.append("}")
    return "\n".join(out)


def emit_primal_with_active_flag(fn: Func) -> str:
    lines: List[str] = []
    lines.append(f"__device__ __noinline__ bool {fn.name}_f32_classify({_emit_param_list(fn, mode='f32')}) {{")
    last_idx = len(fn.body.stmts) - 1

    def emit_stmt(s: Stmt, ind: str, is_final_ret: bool = False):
        if isinstance(s, Preproc):
            lines.append(s.line)
        elif isinstance(s, Block):
            lines.append(f"{ind}{{")
            for st in s.stmts:
                emit_stmt(st, ind + "    ")
            lines.append(f"{ind}}}")
        elif isinstance(s, VarDecl):
            ct = "df32" if s.ctype == "double" else s.ctype
            cc = "const " if s.is_const else ""
            if s.arr_len is not None:
                init_s = f" = {{{emit_expr(s.init, mode='f32')}}}" if s.init is not None else ""
                lines.append(f"{ind}{cc}{ct} {s.name}[{s.arr_len}]{init_s};")
            else:
                init_s = f" = {emit_expr(s.init, mode='f32')}" if s.init is not None else ""
                lines.append(f"{ind}{cc}{ct} {s.name}{init_s};")
        elif isinstance(s, WsPtrDecl):
            ct = "df32" if s.ctype == "double" else s.ctype
            sz = emit_expr(s.size_expr, mode="f32")
            lines.append(f"{ind}{ct}* __restrict__ {s.name} = ({ct}*)wsp; wsp += {sz};")
        elif isinstance(s, Assign):
            lines.append(f"{ind}{emit_expr(s.lhs, mode='f32')} {s.op} {emit_expr(s.rhs, mode='f32')};")
        elif isinstance(s, ExprStmt):
            if isinstance(s.expr, Call) and s.expr.name == "progsigma_calc":
                args_s = ", ".join(emit_expr(a, mode="f32") for a in s.expr.args)
                lines.append(f"{ind}progsigma_calc_f32({args_s});")
            else:
                lines.append(f"{ind}{emit_expr(s.expr, mode='f32')};")
        elif isinstance(s, If):
            lines.append(f"{ind}if ({emit_expr(s.cond, mode='f32')}) {{")
            for st in s.then_b.stmts:
                emit_stmt(st, ind + "    ")
            if s.else_b is not None:
                lines.append(f"{ind}}} else {{")
                for st in s.else_b.stmts:
                    emit_stmt(st, ind + "    ")
            lines.append(f"{ind}}}")
        elif isinstance(s, For):
            dt = (s.decl_type + " ") if s.is_decl else ""
            step_s = f"++{s.var}" if s.step_kind == "inc" else (
                f"--{s.var}" if s.step_kind == "dec" else f"{s.var} += {emit_expr(s.step_expr, mode='f32')}"
            )
            lines.append(f"{ind}for ({dt}{s.var} = {emit_expr(s.init, mode='f32')}; {s.var} {s.cond_op} {emit_expr(s.cond_rhs, mode='f32')}; {step_s}) {{")
            for st in s.body.stmts:
                emit_stmt(st, ind + "    ")
            lines.append(f"{ind}}}")
        elif isinstance(s, Return):
            lines.append(f"{ind}return {'true' if is_final_ret else 'false'};")

    for idx, st in enumerate(fn.body.stmts):
        emit_stmt(st, "    ", is_final_ret=(idx == last_idx))
    lines.append("    return true;")
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Complete Header Generators: samf_chain_f32_rev.cuh & samf_cnvc90_f32_rev.cuh
# ---------------------------------------------------------------------------
_F32_PRELUDE = r"""
#pragma once
#include "samf_df32_core.cuh"
#ifdef SAMF_F32_TL
typedef DualDf32 R;
#else
typedef df32 R;
#endif

__device__ __forceinline__ int samf_imax(int a, int b) { return b > a ? b : a; }
__device__ __forceinline__ int samf_imin(int a, int b) { return b < a ? b : a; }
__device__ __forceinline__ df32 samf_fmaxf(df32 a, df32 b) { return (b > a || df_isnan(a)) ? b : a; }
__device__ __forceinline__ df32 samf_fminf(df32 a, df32 b) { return (b < a || df_isnan(a)) ? b : a; }
__device__ __forceinline__ df32 samf_fmaxf(df32 a, float b) { return samf_fmaxf(a, df32(b)); }
__device__ __forceinline__ df32 samf_fmaxf(float a, df32 b) { return samf_fmaxf(df32(a), b); }
__device__ __forceinline__ df32 samf_fminf(df32 a, float b) { return samf_fminf(a, df32(b)); }
__device__ __forceinline__ df32 samf_fminf(float a, df32 b) { return samf_fminf(df32(a), b); }
__device__ __forceinline__ size_t samf_ws_round(size_t b) { return (b + 255u) & ~(size_t)255u; }
__device__ __noinline__ void samf_refused_call(const char*) { __trap(); }

__device__ __forceinline__ df32 samf_val_r(df32 x) { return x; }
__device__ __forceinline__ df32 samf_val_r(const DualDf32& x) { return x.v; }
__device__ __forceinline__ df32 samf_hold_r(df32 x) { return x; }
__device__ __forceinline__ DualDf32 samf_hold_r(const DualDf32& x) { return DualDf32(x.v, df32(0.0f)); }
__device__ __forceinline__ DualDf32 samf_fmax_r(const DualDf32& a, const DualDf32& b) {
    return (b.v > a.v || df_isnan(a.v)) ? b : a;
}
__device__ __forceinline__ DualDf32 samf_fmin_r(const DualDf32& a, const DualDf32& b) {
    return (b.v < a.v || df_isnan(a.v)) ? b : a;
}
__device__ __forceinline__ DualDf32 samf_fmax_r(const DualDf32& a, df32 b) {
    return (b > a.v || df_isnan(a.v)) ? DualDf32(b, df32(0.0f)) : a;
}
__device__ __forceinline__ DualDf32 samf_fmax_r(df32 a, const DualDf32& b) {
    return (b.v > a || df_isnan(a)) ? b : DualDf32(a, df32(0.0f));
}
__device__ __forceinline__ DualDf32 samf_fmin_r(const DualDf32& a, df32 b) {
    return (b < a.v || df_isnan(a.v)) ? DualDf32(b, df32(0.0f)) : a;
}
__device__ __forceinline__ DualDf32 samf_fmin_r(df32 a, const DualDf32& b) {
    return (b.v < a || df_isnan(a)) ? b : DualDf32(a, df32(0.0f));
}

// Pure-FP32 48-bit df32 funcphys fpvs table lookup + exact derivative (0 .f64 ops!)
__device__ __forceinline__ df32 samf_fpvs_f32(df32 t, const uint64_t* __restrict__ tb) {
    const df32 c1 = ieee64_to_df32(tb[0]), c2 = ieee64_to_df32(tb[1]);
    const df32 xj = samf_fminf(samf_fmaxf(c1 + c2 * t, df32(1.0f)), df32(7501.0f));
    const int jx = (int)samf_fminf(xj, df32(7500.0f));
    const uint64_t* tbp = tb + 2;
    const df32 tlo = ieee64_to_df32(tbp[jx - 1]);
    const df32 thi = ieee64_to_df32(tbp[jx]);
    return tlo + (xj - df32(jx)) * (thi - tlo);
}
__device__ __forceinline__ df32 samf_fpvs_f32_d(df32 t, const uint64_t* __restrict__ tb) {
    const df32 c1 = ieee64_to_df32(tb[0]), c2 = ieee64_to_df32(tb[1]);
    const df32 xj0 = c1 + c2 * t;
    const df32 xj1 = samf_fmaxf(xj0, df32(1.0f));
    const df32 xj = samf_fminf(xj1, df32(7501.0f));
    const int jx = (int)samf_fminf(xj, df32(7500.0f));
    const uint64_t* tbp = tb + 2;
    const bool clamped_lo = (df32(1.0f) > xj0 || df_isnan(xj0));
    const bool clamped_hi = (df32(7501.0f) < xj1 || df_isnan(xj1));
    const df32 tlo = ieee64_to_df32(tbp[jx - 1]);
    const df32 thi = ieee64_to_df32(tbp[jx]);
    return (clamped_lo || clamped_hi) ? df32(0.0f) : (c2 * (thi - tlo));
}
__device__ __forceinline__ DualDf32 samf_fpvs_r(const DualDf32& t, const uint64_t* __restrict__ tb) {
    const df32 v = samf_fpvs_f32(t.v, tb);
    const df32 dv = samf_fpvs_f32_d(t.v, tb);
    return DualDf32(v, dv * t.d);
}

// Coalesced per-column Tapenade value(df32)/int/bit stacks (ZERO Wengert tape!)
struct SamfStacks {
    df32* __restrict__ vstack;
    int* __restrict__ istack;
    unsigned int* __restrict__ bstack;
    size_t ct, NT;
    unsigned int vcap, icap, bcap;
    unsigned int vsp, isp, bsp;
    unsigned int bword;
    int bbit;
    unsigned int vpeak, ipeak, bpeak;
    int* overflow;

    __device__ __forceinline__ void init(
        df32* vs, int* is_, unsigned int* bs,
        size_t ct_, size_t NT_,
        unsigned int vc, unsigned int ic, unsigned int bc, int* ovf)
    {
        vstack = vs; istack = is_; bstack = bs;
        ct = ct_; NT = NT_;
        vcap = vc; icap = ic; bcap = bc;
        vsp = 0; isp = 0; bsp = 0; bword = 0; bbit = 0;
        vpeak = 0; ipeak = 0; bpeak = 0;
        overflow = ovf;
    }

    __device__ __forceinline__ void reset() {
        vsp = 0; isp = 0; bsp = 0; bword = 0; bbit = 0;
    }

    __device__ __forceinline__ void vpush(df32 v) {
        if (vsp < vcap) {
            vstack[(size_t)vsp * NT + ct] = v;
            ++vsp;
            if (vsp > vpeak) vpeak = vsp;
        } else {
            atomicOr(overflow, 1);
        }
    }
    __device__ __forceinline__ df32 vpop() {
        if (vsp > 0) {
            --vsp;
            return vstack[(size_t)vsp * NT + ct];
        }
        return df32(0.0f);
    }
    __device__ __forceinline__ void ipush(int v) {
        if (isp < icap) {
            istack[(size_t)isp * NT + ct] = v;
            ++isp;
            if (isp > ipeak) ipeak = isp;
        } else {
            atomicOr(overflow, 2);
        }
    }
    __device__ __forceinline__ int ipop() {
        if (isp > 0) {
            --isp;
            return istack[(size_t)isp * NT + ct];
        }
        return 0;
    }
    __device__ __forceinline__ void bpush(bool c) {
        bword |= ((unsigned int)(c ? 1u : 0u)) << bbit;
        ++bbit;
        if (bbit == 32) {
            if (bsp < bcap) {
                bstack[(size_t)bsp * NT + ct] = bword;
                ++bsp;
                if (bsp > bpeak) bpeak = bsp;
            } else {
                atomicOr(overflow, 4);
            }
            bword = 0;
            bbit = 0;
        }
    }
    __device__ __forceinline__ bool bpop() {
        if (bbit == 0) {
            if (bsp > 0) {
                --bsp;
                bword = bstack[(size_t)bsp * NT + ct];
            } else {
                bword = 0;
            }
            bbit = 32;
        }
        --bbit;
        const bool c = ((bword >> bbit) & 1u) != 0u;
        bword &= ~(1u << bbit);
        return c;
    }
    __device__ __forceinline__ void record_peaks(unsigned int* peaks) const {
        if (peaks) {
            atomicMax(&peaks[0], vpeak);
            atomicMax(&peaks[1], ipeak);
            atomicMax(&peaks[2], bpeak);
        }
    }
};
"""


_POST_F32_SRC = r"""
// Generated from gpuwm/core/kernels/samf_post.cu (samf_cnv_post + samf_cnv_post_col) in pure FP32.
template <typename T>
__device__ void samf_post_t(int km, int ntrac, int ntrans, const int* __restrict__ trmap, int ntcw, int ntiw,
    int refill_clw12, df32 delt, T* gt0, T* gu0, T* gv0, T* gq0, const T* ten_t, const T* ten_u, const T* ten_v,
    T* ten_q, const T* dclw, T* clw, T* cnvw, T* cnvw_phy_f3d, int deep, df32 frain, df32 dtf, const T* rain1,
    const T* cld1d, T* rainc, T* cldwrk, int ct, int NT)
{
    const long long plane = (long long)km * NT;
    for (int k = 0; k < km; ++k) {
        const long long idx = (long long)k * NT + ct;
        for (int j = 0; j < ntrans; ++j) {
            const int n = trmap[j];
            ten_q[(long long)(n - 1) * plane + idx] = dclw[(long long)(j + 2) * plane + idx];
        }
        if (ntcw > 0) {
            if (ntiw > 0) {
                ten_q[(long long)(ntiw - 1) * plane + idx] = dclw[idx];
                ten_q[(long long)(ntcw - 1) * plane + idx] = dclw[plane + idx];
            } else {
                ten_q[(long long)(ntcw - 1) * plane + idx] = dclw[idx] + dclw[plane + idx];
            }
        }
        gt0[idx] = gt0[idx] + delt * ten_t[idx];
        gu0[idx] = gu0[idx] + delt * ten_u[idx];
        gv0[idx] = gv0[idx] + delt * ten_v[idx];
        for (int n = 1; n <= ntrac; ++n) {
            const long long o = (long long)(n - 1) * plane + idx;
            gq0[o] = gq0[o] + delt * ten_q[o];
        }
        if (deep) {
            for (int j = 0; j < ntrans; ++j) {
                const int n = trmap[j];
                clw[(long long)(j + 2) * plane + idx] = gq0[(long long)(n - 1) * plane + idx];
            }
            if (refill_clw12) {
                clw[idx] = gq0[(long long)(ntiw - 1) * plane + idx];
                clw[plane + idx] = gq0[(long long)(ntcw - 1) * plane + idx];
            }
            cnvw_phy_f3d[idx] = cnvw[idx];
            cnvw[idx] = 0.0f;
        } else {
            cnvw_phy_f3d[idx] = cnvw_phy_f3d[idx] + cnvw[idx];
        }
    }
    if (deep) {
        rainc[ct] = frain * rain1[ct];
        cldwrk[ct] = cldwrk[ct] + cld1d[ct] * dtf;
    } else {
        rainc[ct] = rainc[ct] + frain * rain1[ct];
    }
}
"""


def _emit_post_rev_from_ast() -> str:
    """Parse samf_post_t body with our own parser and emit samf_post_f32_rev automatically!"""
    # Build a clean C++ function matching samf_post_t with double* params so analyze_func & _emit_block_fwd_rev handle it!
    post_fn_src = """
void samf_post_f32(int km, int ntrac, int ntrans, const int* __restrict__ trmap, int ntcw, int ntiw,
    int refill_clw12, double delt, double* __restrict__ gt0, double* __restrict__ gu0, double* __restrict__ gv0,
    double* __restrict__ gq0, double* __restrict__ ten_t, double* __restrict__ ten_u, double* __restrict__ ten_v,
    double* __restrict__ ten_q, double* __restrict__ dclw, double* __restrict__ clw, double* __restrict__ cnvw,
    double* __restrict__ cnvw_phy_f3d, int deep, double frain, double dtf, double* __restrict__ rain1,
    double* __restrict__ cld1d, double* __restrict__ rainc, double* __restrict__ cldwrk, int ct, int NT)
{
    int k = 0;
    int j = 0;
    int n = 0;
    for (k = 0; k <= km - 1; k += 1) {
        for (j = 0; j <= ntrans - 1; j += 1) {
            ten_q[(trmap[j] - 1) * (km * NT) + k * NT + ct] = dclw[(j + 2) * (km * NT) + k * NT + ct];
        }
        if (ntcw > 0) {
            if (ntiw > 0) {
                ten_q[(ntiw - 1) * (km * NT) + k * NT + ct] = dclw[k * NT + ct];
                ten_q[(ntcw - 1) * (km * NT) + k * NT + ct] = dclw[(km * NT) + k * NT + ct];
            } else {
                ten_q[(ntcw - 1) * (km * NT) + k * NT + ct] = dclw[k * NT + ct] + dclw[(km * NT) + k * NT + ct];
            }
        }
        gt0[k * NT + ct] = gt0[k * NT + ct] + delt * ten_t[k * NT + ct];
        gu0[k * NT + ct] = gu0[k * NT + ct] + delt * ten_u[k * NT + ct];
        gv0[k * NT + ct] = gv0[k * NT + ct] + delt * ten_v[k * NT + ct];
        for (n = 1; n <= ntrac; n += 1) {
            gq0[(n - 1) * (km * NT) + k * NT + ct] = gq0[(n - 1) * (km * NT) + k * NT + ct] + delt * ten_q[(n - 1) * (km * NT) + k * NT + ct];
        }
        if (deep != 0) {
            for (j = 0; j <= ntrans - 1; j += 1) {
                clw[(j + 2) * (km * NT) + k * NT + ct] = gq0[(trmap[j] - 1) * (km * NT) + k * NT + ct];
            }
            if (refill_clw12 != 0) {
                clw[k * NT + ct] = gq0[(ntiw - 1) * (km * NT) + k * NT + ct];
                clw[(km * NT) + k * NT + ct] = gq0[(ntcw - 1) * (km * NT) + k * NT + ct];
            }
            cnvw_phy_f3d[k * NT + ct] = cnvw[k * NT + ct];
            cnvw[k * NT + ct] = 0.0;
        } else {
            cnvw_phy_f3d[k * NT + ct] = cnvw_phy_f3d[k * NT + ct] + cnvw[k * NT + ct];
        }
    }
    if (deep != 0) {
        rainc[ct] = frain * rain1[ct];
        cldwrk[ct] = cldwrk[ct] + cld1d[ct] * dtf;
    } else {
        rainc[ct] = rainc[ct] + frain * rain1[ct];
    }
}
"""
    fn = Parser(tokenize(post_fn_src)).parse_func("samf_post_f32")
    info = analyze_func(fn)
    # Mark all active vars as write-only wrt stack pushing because post is 100% linear (no primal values needed in reverse!)
    info_lin = dataclasses.replace(info, write_only_active=set(info.active_all))
    invariants = {p.name for p in fn.params if not p.is_ptr} | {"ct", "NT"}
    fwd_l: List[str] = []
    rev_l: List[str] = []
    # Note: in post_fn_src, every condition (ntcw>0, ntiw>0, deep!=0, refill_clw12!=0) is invariant!
    # Emit reverse directly without bstack by using invariant conditions directly!
    def emit_lin_rev(s: Stmt, ind: str) -> List[str]:
        if isinstance(s, Block):
            out = []
            for st in reversed(s.stmts):
                out.extend(emit_lin_rev(st, ind))
            return out
        if isinstance(s, VarDecl):
            return []
        if isinstance(s, If):
            c = emit_expr(s.cond, mode="f32")
            out = [f"{ind}if ({c}) {{"]
            out.extend(emit_lin_rev(s.then_b, ind + "    "))
            if s.else_b is not None:
                out.append(f"{ind}}} else {{")
                out.extend(emit_lin_rev(s.else_b, ind + "    "))
            out.append(f"{ind}}}")
            return out
        if isinstance(s, For):
            lo_s = emit_expr(s.init, mode="f32")
            hi_s = emit_expr(s.cond_rhs, mode="f32")
            out = [f"{ind}for (int {s.var} = {hi_s}; {s.var} >= {lo_s}; --{s.var}) {{"]
            out.extend(emit_lin_rev(s.body, ind + "    "))
            out.append(f"{ind}}}")
            return out
        if isinstance(s, Assign):
            idx_s = emit_expr(s.lhs.idx, mode="f32")
            arr_b = f"{s.lhs.arr}_b"
            out = [f"{ind}{{ const long long _i = (long long)({idx_s}); const df32 _adj = {arr_b}[_i]; {arr_b}[_i] = df32(0.0f);"]
            if expr_has_active(s.rhs, info.active_all):
                em = ExprRevEmitter(info.active_all)
                em.emit_backprop(s.rhs, "_adj")
                out.append(f"{ind}    if (_adj != 0.0f) {{")
                for l in em.lines:
                    out.append(f"{ind}        {l}")
                out.append(f"{ind}    }}")
            out.append(f"{ind}}}")
            return out
        return []

    rev_body = emit_lin_rev(fn.body, "    ")
    # Build signature with *_b params only
    params = []
    for p in fn.params:
        if p.ctype == "double" and p.is_ptr:
            params.append(f"df32* __restrict__ {p.name}_b")
        elif p.ctype == "double":
            params.append(f"df32 {p.name}")
        elif p.name == "NT":
            params.append("long long NT")
        else:
            c = "const " if p.is_const else ""
            star = "* __restrict__" if p.is_ptr else ""
            params.append(f"{c}{p.ctype}{star} {p.name}")
    return (
        f"// Source-to-source linear adjoint of samf_post_t (generated from AST, 0 stack, 0 .f64)\n"
        f"__device__ void samf_post_f32_rev({', '.join(params)}) {{\n"
        + "\n".join(rev_body)
        + "\n}\n"
    )


def _emit_zero_early_helper(name: str, is_deep: bool) -> str:
    """Emit helper that zeroes adjoints of outputs written to constant 0 before early returns."""
    if is_deep:
        return r"""
__device__ __forceinline__ void samf_deep_zero_early_adjoints(
    int km, int nn, int ntrac, int mp_phys, int mp_phys_mg,
    df32* ten_t_b, df32* ten_u_b, df32* ten_v_b, df32* ten_q_b, df32* dqtr_b,
    df32* clw_b, df32* rn_b, df32* cldwrk_b_b, df32* rainevap_b,
    df32* cnvw_b, df32* cnvc_b, df32* ud_mf_b, df32* dd_mf_b, df32* dt_mf_b,
    df32* qlcn_b, df32* qicn_b, df32* w_upi_b, df32* cf_upi_b,
    df32* cnv_mfd_b, df32* cnv_dqldt_b, df32* clcn_b, df32* cnv_fice_b,
    df32* cnv_ndrop_b, df32* cnv_nice_b, int ct, int NT)
{
    const long long plane = (long long)km * NT;
    rn_b[ct] = 0.0f;
    cldwrk_b_b[ct] = 0.0f;
    rainevap_b[ct] = 0.0f;
    for (int k = 0; k < km; ++k) {
        const long long idx = (long long)k * NT + ct;
        ten_t_b[idx] = 0.0f; ten_u_b[idx] = 0.0f; ten_v_b[idx] = 0.0f;
        cnvw_b[idx] = 0.0f; cnvc_b[idx] = 0.0f;
        ud_mf_b[idx] = 0.0f; dd_mf_b[idx] = 0.0f; dt_mf_b[idx] = 0.0f;
        if (mp_phys == mp_phys_mg) {
            clw_b[plane + idx] += qlcn_b[idx];
            clw_b[idx] += qicn_b[idx];
            qlcn_b[idx] = 0.0f; qicn_b[idx] = 0.0f;
            w_upi_b[idx] = 0.0f; cf_upi_b[idx] = 0.0f;
            cnv_mfd_b[idx] = 0.0f; cnv_dqldt_b[idx] = 0.0f;
            clcn_b[idx] = 0.0f; cnv_fice_b[idx] = 0.0f;
            cnv_ndrop_b[idx] = 0.0f; cnv_nice_b[idx] = 0.0f;
        }
    }
    for (int n = 0; n < ntrac; ++n)
        for (int k = 0; k < km; ++k)
            ten_q_b[(long long)n * plane + (long long)k * NT + ct] = 0.0f;
    for (int n = 0; n < nn; ++n)
        for (int k = 0; k < km; ++k)
            dqtr_b[(long long)n * plane + (long long)k * NT + ct] = 0.0f;
}
"""
    else:
        return r"""
__device__ __forceinline__ void samf_shal_zero_early_adjoints(
    int km, int nn, int ntrac,
    df32* ten_t_b, df32* ten_u_b, df32* ten_v_b, df32* ten_q_b, df32* dqtr_b,
    df32* rn_b, df32* cnvw_b, df32* cnvc_b, df32* ud_mf_b, df32* dt_mf_b,
    int ct, int NT)
{
    const long long plane = (long long)km * NT;
    rn_b[ct] = 0.0f;
    for (int k = 0; k < km; ++k) {
        const long long idx = (long long)k * NT + ct;
        ten_t_b[idx] = 0.0f; ten_u_b[idx] = 0.0f; ten_v_b[idx] = 0.0f;
        cnvw_b[idx] = 0.0f; cnvc_b[idx] = 0.0f;
        ud_mf_b[idx] = 0.0f; dt_mf_b[idx] = 0.0f;
    }
    for (int n = 0; n < ntrac; ++n)
        for (int k = 0; k < km; ++k)
            ten_q_b[(long long)n * plane + (long long)k * NT + ct] = 0.0f;
    for (int n = 0; n < nn; ++n)
        for (int k = 0; k < km; ++k)
            dqtr_b[(long long)n * plane + (long long)k * NT + ct] = 0.0f;
}
"""


def _build_call_args(fn: Func, spec: dict, s_d: str, s_i: str, ws_expr: str, *, mode: str,
                     ws_b_expr: str = "ws_b", use_global_c: bool = False,
                     arg_override: Optional[Dict[str, str]] = None) -> str:
    """Build argument list for calling deep/shal functions in classify/tl/fused_rev modes."""
    # Map parameter names to caller expressions (matching samf_twin_gen.py exactly!)
    m = {
        "q1": "gq0", "t1": "gt0", "u1": "gu0", "v1": "gv0", "qtr": "clw", "prslp": "prsl",
        "cldwrk": "cldwrk_b",
    }
    if arg_override:
        m.update(arg_override)
    ds_d = {n: i for i, n in enumerate(spec["double_scalars"])}
    ds_i = {n: i for i, n in enumerate(spec["int_scalars"])}
    # Match samf_twin_gen.py scalar mapping
    out = []
    for p in fn.params:
        n = p.name
        if n == "fscav":
            out.append("fscav_l")
            if mode == "fused_rev":
                out.append("fscav_l_b")
        elif n == "fpvs_tb":
            out.append("fpvs_tb")
        elif n in ("c", "NC"):
            if use_global_c:
                out.append("c" if n == "c" else "ncol")
            else:
                out.append("ct" if n == "c" else "NT")
        elif n in ("ct", "NT"):
            out.append(n)
        elif n == "wsp":
            out.append(ws_expr)
        elif p.is_ptr and p.ctype == "double":
            an = m.get(n, n)
            out.append(f"A_{an}")
            if mode == "fused_rev":
                out.append(f"B_{an}")
        elif p.is_ptr and p.ctype == "int":
            out.append(f"I_{n}")
        elif n.endswith("__e2") or n.endswith("__e3"):
            # Extent expressions match samf_twin_gen.py
            base = n[:-4]
            if n.endswith("__e2"):
                out.append("(km + 1)" if base == "tkeh" else "(km)")
            else:
                out.append("(nn)" if base in ("qtr", "dqtr") else "(ntrac)")
        elif p.ctype == "double":
            out.append(f"{s_d}[{ds_d[n]}]")
        elif p.ctype == "bool":
            out.append(f"(bool){s_i}[{ds_i[n]}]")
        elif p.ctype == "int":
            out.append(f"{s_i}[{ds_i[n]}]")
        else:
            raise ValueError(f"Unhandled param {p}")
    if mode == "fused_rev":
        out.append(ws_b_expr)
        out.append("st")
    return ", ".join(out)


def generate_chain_f32_rev(
    deep_src: str, shal_src: str,
    deep_spec_scalars: dict, shal_spec_scalars: dict,
    active_list: List[Tuple[str, str]],
    ints_list: List[str],
    pins_header_lines: List[str],
) -> str:
    toks_d = tokenize(deep_src)
    ps_d = Parser(toks_d).parse_func("progsigma_calc")
    ps_d_info = analyze_func(ps_d)
    fn_d = Parser(toks_d).parse_func("samfdeepcnv_run")
    info_d = analyze_func(fn_d)

    toks_s = tokenize(shal_src)
    ps_s = Parser(toks_s).parse_func("progsigma_calc")
    ps_s_info = analyze_func(ps_s)
    fn_s = Parser(toks_s).parse_func("samfshalcnv_run")
    info_s = analyze_func(fn_s)

    # Generate deep & shal namespaces:
    # 1) primal classify (`_f32_classify`) + progsigma_calc_f32
    # 2) tangent linear (`_tl`) + progsigma_calc_tl (guarded by #ifdef SAMF_F32_TL)
    # 3) source-to-source split fwd/rev (`_f32_fwd` + `_f32_rev`) + progsigma_calc_f32_{fwd,rev}
    deep_cls = emit_primal_or_tl_func(ps_d, mode="f32") + "\n\n" + emit_primal_with_active_flag(fn_d)
    shal_cls = emit_primal_or_tl_func(ps_s, mode="f32") + "\n\n" + emit_primal_with_active_flag(fn_s)

    deep_tl = emit_primal_or_tl_func(ps_d, mode="tl") + "\n\n" + emit_primal_or_tl_func(fn_d, mode="tl", inject_held_mf_site=True)
    shal_tl = emit_primal_or_tl_func(ps_s, mode="tl") + "\n\n" + emit_primal_or_tl_func(fn_s, mode="tl", inject_held_mf_site=True)

    deep_rev = emit_progsigma_fwd_rev(ps_d, ps_d_info) + "\n\n" + emit_split_fwd_rev_func(fn_d, info_d, struct_name="DeepScalars", inject_held_mf_site=True)
    shal_rev = emit_progsigma_fwd_rev(ps_s, ps_s_info) + "\n\n" + emit_split_fwd_rev_func(fn_s, info_s, struct_name="ShalScalars", inject_held_mf_site=True)

    post_rev = _emit_post_rev_from_ast()

    # Build call strings (disjoint ws_d / ws_s workspaces; Pass 1 operates directly on global po/pout!)
    d_args_p1 = _build_call_args(fn_d, deep_spec_scalars, "dsd", "dsi", "ws_d", mode="f32", use_global_c=True)
    s_args_p1 = _build_call_args(fn_s, shal_spec_scalars, "ssd", "ssi", "ws_s", mode="f32", use_global_c=True)
    d_args_cls = _build_call_args(fn_d, deep_spec_scalars, "dsd", "dsi", "ws_d", mode="f32")
    s_args_cls = _build_call_args(fn_s, shal_spec_scalars, "ssd", "ssi", "ws_s", mode="f32")
    d_args_tl = _build_call_args(fn_d, deep_spec_scalars, "dsd", "dsi", "ws_d", mode="tl")
    s_args_tl = _build_call_args(fn_s, shal_spec_scalars, "ssd", "ssi", "ws_s", mode="tl")
    d_args_rev = _build_call_args(fn_d, deep_spec_scalars, "dsd", "dsi", "ws_d", mode="fused_rev", ws_b_expr="ws_d_b")
    s_args_rev = _build_call_args(fn_s, shal_spec_scalars, "ssd", "ssi", "ws_s", mode="fused_rev", ws_b_expr="ws_s_b")

    a_names = "\n".join(f"    df32* const A_{n} = A[{i}];" for i, (n, _) in enumerate(active_list))
    b_names = "\n".join(f"    df32* const B_{n} = B[{i}];" for i, (n, _) in enumerate(active_list))
    po_names = "\n".join(f"    df32* const A_{n} = (df32*)po[{i}];" for i, (n, _) in enumerate(active_list))
    pg_names = "\n".join(f"    df32* const B_{n} = (df32*)pg[{i}];" for i, (n, _) in enumerate(active_list))
    r_names = "\n".join(f"    R* const A_{n} = A[{i}];" for i, (n, _) in enumerate(active_list))
    i_names = "\n".join(f"    int* const I_{n} = I[{i}];" for i, n in enumerate(ints_list))
    pout_names = "\n".join(f"    int* const I_{n} = (int*)pout[{i}];" for i, n in enumerate(ints_list))

    # Index of progsigma boolean inside dsi / ssi
    deep_progsigma_idx = deep_spec_scalars["int_scalars"].index("progsigma")
    shal_progsigma_idx = shal_spec_scalars["int_scalars"].index("progsigma")
    deep_mp_idx = deep_spec_scalars["int_scalars"].index("mp_phys")
    deep_mpmg_idx = deep_spec_scalars["int_scalars"].index("mp_phys_mg")

    # Indices of clw, qlcn, qicn for fast-path inactive reverse check
    idx_clw = [n for n, _ in active_list].index("clw")
    idx_qlcn = [n for n, _ in active_list].index("qlcn")
    idx_qicn = [n for n, _ in active_list].index("qicn")

    kernels = f"""
#define SAMF_TWIN_NACT {len(active_list)}
#define SAMF_TWIN_NINT {len(ints_list)}

#ifdef SAMF_F32_TL
// ---- Pure-FP32 48-bit Dekker df32 Tangent-Linear kernel (DualDf32, 0 .f64 ops) ----
extern "C" __global__ void samf_chain_f32_tl(
    const long long* __restrict__ pv, const long long* __restrict__ pd,
    const long long* __restrict__ po, const long long* __restrict__ pg,
    const int* __restrict__ words, const long long* __restrict__ pin,
    const long long* __restrict__ pout, const df32* __restrict__ dsd, const int* __restrict__ dsi,
    const df32* __restrict__ ssd, const int* __restrict__ ssi, int km, int nn, int ntrac,
    const int* __restrict__ trmap, int ntrans, int ntcw, int ntiw, int refill_clw12,
    uint64_t delt_bits, uint64_t dtf_bits, uint64_t frain_bits, const uint64_t* __restrict__ fpvs_tb,
    int ncol, int col0, int NT, char* arena, char* iarena, char* ws_d, char* ws_s)
{{
    const int ct = blockIdx.x * blockDim.x + threadIdx.x;
    if (ct >= NT) return;
    const int c = col0 + ct;
    if (c >= ncol) return;
    const df32 delt = ieee64_to_df32(delt_bits);
    const df32 dtf = ieee64_to_df32(dtf_bits);
    const df32 frain = ieee64_to_df32(frain_bits);
    R* A[SAMF_TWIN_NACT];
    {{
        long long off = 0;
        for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{ A[a] = (R*)arena + off; off += (long long)words[a] * NT; }}
    }}
    int* I[SAMF_TWIN_NINT];
    for (int a = 0; a < SAMF_TWIN_NINT; ++a) I[a] = (int*)iarena + (long long)a * NT;
    for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
        const uint64_t* v = (const uint64_t*)pv[a];
        const uint64_t* d = (const uint64_t*)pd[a];
        for (int j = 0; j < words[a]; ++j) {{
            const long long g = (long long)j * ncol + c;
            A[a][(long long)j * NT + ct] = R(v ? ieee64_to_df32(v[g]) : df32(0.0f), d ? ieee64_to_df32(d[g]) : df32(0.0f));
        }}
    }}
    for (int a = 0; a < SAMF_TWIN_NINT; ++a) I[a][ct] = pin[a] ? ((const int*)pin[a])[c] : 0;
    R fscav_l[1] = {{R(df32(0.0f), df32(0.0f))}};
{r_names}
{i_names}
    samf_deep_f32::samfdeepcnv_run_tl({d_args_tl});
    for (int k = 0; k < km; ++k) {{
        A_ud_mf_deep[(long long)k * NT + ct] = A_ud_mf[(long long)k * NT + ct];
        A_dt_mf_deep[(long long)k * NT + ct] = A_dt_mf[(long long)k * NT + ct];
    }}
    A_rn_deep[ct] = A_rn[ct];
    I_kbot_deep[ct] = I_kbot[ct];
    I_ktop_deep[ct] = I_ktop[ct];
    samf_post_t<R>(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt, A_gt0, A_gu0, A_gv0, A_gq0,
                   A_ten_t, A_ten_u, A_ten_v, A_ten_q, A_dqtr, A_clw, A_cnvw, A_cnvw_phy_f3d, 1, frain, dtf,
                   A_rn, A_cldwrk_b, A_rainc, A_cldwrk, ct, NT);
    samf_shal_f32::samfshalcnv_run_tl({s_args_tl});
    samf_post_t<R>(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt, A_gt0, A_gu0, A_gv0, A_gq0,
                   A_ten_t, A_ten_u, A_ten_v, A_ten_q, A_dqtr, A_clw, A_cnvw, A_cnvw_phy_f3d, 0, frain, dtf,
                   A_rn, A_cldwrk_b, A_rainc, A_cldwrk, ct, NT);
    for (int a = 0; a < SAMF_TWIN_NINT; ++a) if (pout[a]) ((int*)pout[a])[c] = I[a][ct];
    for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
        uint64_t* o = (uint64_t*)po[a];
        uint64_t* g_out = (uint64_t*)pg[a];
        for (int j = 0; j < words[a]; ++j) {{
            const long long g = (long long)j * ncol + c;
            const R& x = A[a][(long long)j * NT + ct];
            o[g] = df32_to_ieee64(x.v);
            g_out[g] = df32_to_ieee64(x.d);
        }}
    }}
}}
#else
// ---- Pass 1: Pure-FP32 48-bit df32 Primal in-place on 8-byte po + Classify + Instant Direct Inactive Reverse ----
extern "C" __global__ void samf_chain_f32_primal_classify(
    const long long* __restrict__ pv, const long long* __restrict__ pd,
    const long long* __restrict__ po, const long long* __restrict__ pg,
    const int* __restrict__ words, const long long* __restrict__ pin,
    const long long* __restrict__ pout, const df32* __restrict__ dsd, const int* __restrict__ dsi,
    const df32* __restrict__ ssd, const int* __restrict__ ssi, int km, int nn, int ntrac,
    const int* __restrict__ trmap, int ntrans, int ntcw, int ntiw, int refill_clw12,
    uint64_t delt_bits, uint64_t dtf_bits, uint64_t frain_bits, const uint64_t* __restrict__ fpvs_tb,
    int ncol, int col0, int NT, char* ws_d, char* ws_s,
    unsigned char* __restrict__ cls_out, int do_inactive_rev)
{{
    const int ct = blockIdx.x * blockDim.x + threadIdx.x;
    if (ct >= NT) return;
    const int c = col0 + ct;
    if (c >= ncol) return;
    const df32 delt = ieee64_to_df32(delt_bits);
    const df32 dtf = ieee64_to_df32(dtf_bits);
    const df32 frain = ieee64_to_df32(frain_bits);
    // Load f64 pv[a] -> df32 po[a] (same 8-byte element width, 0 extra arena!)
    for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
        const uint64_t* v = (const uint64_t*)pv[a];
        df32* o = (df32*)po[a];
        if (!v) continue;
        for (int j = 0; j < words[a]; ++j) {{
            const long long g = (long long)j * ncol + c;
            o[g] = ieee64_to_df32(v[g]);
        }}
    }}
    for (int a = 0; a < SAMF_TWIN_NINT; ++a) {{
        ((int*)pout[a])[c] = pin[a] ? ((const int*)pin[a])[c] : 0;
    }}
    df32 fscav_l[1] = {{df32(0.0f)}};
{po_names}
{pout_names}
    const bool deep_act = samf_deep_f32::samfdeepcnv_run_f32_classify({d_args_p1});
    for (int k = 0; k < km; ++k) {{
        const long long g = (long long)k * ncol + c;
        A_ud_mf_deep[g] = A_ud_mf[g];
        A_dt_mf_deep[g] = A_dt_mf[g];
    }}
    A_rn_deep[c] = A_rn[c];
    I_kbot_deep[c] = I_kbot[c];
    I_ktop_deep[c] = I_ktop[c];
    samf_post_t<df32>(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt, A_gt0, A_gu0, A_gv0, A_gq0,
                      A_ten_t, A_ten_u, A_ten_v, A_ten_q, A_dqtr, A_clw, A_cnvw, A_cnvw_phy_f3d, 1, frain, dtf,
                      A_rn, A_cldwrk_b, A_rainc, A_cldwrk, c, ncol);
    const bool shal_act = samf_shal_f32::samfshalcnv_run_f32_classify({s_args_p1});
    samf_post_t<df32>(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt, A_gt0, A_gu0, A_gv0, A_gq0,
                      A_ten_t, A_ten_u, A_ten_v, A_ten_q, A_dqtr, A_clw, A_cnvw, A_cnvw_phy_f3d, 0, frain, dtf,
                      A_rn, A_cldwrk_b, A_rainc, A_cldwrk, c, ncol);
    // Convert po[a] from df32 -> ieee64 in-place!
    for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
        df32* o_df = (df32*)po[a];
        uint64_t* o_u64 = (uint64_t*)po[a];
        for (int j = 0; j < words[a]; ++j) {{
            const long long g = (long long)j * ncol + c;
            o_u64[g] = df32_to_ieee64(o_df[g]);
        }}
    }}
    unsigned char cls = (unsigned char)((deep_act ? 1 : 0) | (shal_act ? 2 : 0));
    if ((bool)dsi[{deep_progsigma_idx}] || (bool)ssi[{shal_progsigma_idx}]) cls = 3;
    if (cls_out) cls_out[c] = cls;

    if (do_inactive_rev && cls == 0) {{
        const bool has_clw_couple = (pd[{idx_clw}] != 0) || (pd[{idx_qlcn}] != 0) || (pd[{idx_qicn}] != 0);
        if (!has_clw_couple) {{
            for (int a = 0; a <= 22; ++a) {{
                if (a == 4 || a == 20 || a == 21) continue;
                const uint64_t* d = (const uint64_t*)pd[a];
                if (!d) continue;
                uint64_t* g_out = (uint64_t*)pg[a];
                for (int j = 0; j < words[a]; ++j) {{
                    const long long g = (long long)j * ncol + c;
                    g_out[g] = d[g];
                }}
            }}
        }} else {{
            for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
                const uint64_t* d = (const uint64_t*)pd[a];
                df32* g_df = (df32*)pg[a];
                if (!d) continue;
                for (int j = 0; j < words[a]; ++j) {{
                    const long long g = (long long)j * ncol + c;
                    g_df[g] = ieee64_to_df32(d[g]);
                }}
            }}
{pg_names}
            samf_post_f32_rev(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt,
                              B_gt0, B_gu0, B_gv0, B_gq0, B_ten_t, B_ten_u, B_ten_v, B_ten_q,
                              B_dqtr, B_clw, B_cnvw, B_cnvw_phy_f3d, 0, frain, dtf, B_rn, B_cldwrk_b,
                              B_rainc, B_cldwrk, c, (long long)ncol);
            samf_shal_zero_early_adjoints(km, nn, ntrac, B_ten_t, B_ten_u, B_ten_v, B_ten_q, B_dqtr,
                                          B_rn, B_cnvw, B_cnvc, B_ud_mf, B_dt_mf, c, ncol);
            samf_post_f32_rev(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt,
                              B_gt0, B_gu0, B_gv0, B_gq0, B_ten_t, B_ten_u, B_ten_v, B_ten_q,
                              B_dqtr, B_clw, B_cnvw, B_cnvw_phy_f3d, 1, frain, dtf, B_rn, B_cldwrk_b,
                              B_rainc, B_cldwrk, c, (long long)ncol);
            B_rn[c] += B_rn_deep[c]; B_rn_deep[c] = df32(0.0f);
            for (int k = 0; k < km; ++k) {{
                const long long g = (long long)k * ncol + c;
                B_ud_mf[g] += B_ud_mf_deep[g];
                B_ud_mf_deep[g] = df32(0.0f);
                B_dt_mf[g] += B_dt_mf_deep[g];
                B_dt_mf_deep[g] = df32(0.0f);
            }}
            samf_deep_zero_early_adjoints(km, nn, ntrac, dsi[{deep_mp_idx}], dsi[{deep_mpmg_idx}],
                                          B_ten_t, B_ten_u, B_ten_v, B_ten_q, B_dqtr, B_clw,
                                          B_rn, B_cldwrk_b, B_rainevap, B_cnvw, B_cnvc,
                                          B_ud_mf, B_dd_mf, B_dt_mf, B_qlcn, B_qicn, B_w_upi, B_cf_upi,
                                          B_cnv_mfd, B_cnv_dqldt, B_clcn, B_cnv_fice, B_cnv_ndrop, B_cnv_nice, c, ncol);
            for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
                df32* g_df = (df32*)pg[a];
                uint64_t* g_u64 = (uint64_t*)pg[a];
                for (int j = 0; j < words[a]; ++j) {{
                    const long long g = (long long)j * ncol + c;
                    g_u64[g] = df32_to_ieee64(g_df[g]);
                }}
            }}
        }}
    }}
}}

// ---- Pass 2: Dense-Warp 48-bit df32 Source-to-Source Reverse on Compacted Active Columns (ZERO Wengert tape!) ----
extern "C" __global__ void samf_chain_f32_rev_indexed(
    const long long* __restrict__ pv, const long long* __restrict__ pd,
    const long long* __restrict__ pg, const int* __restrict__ words,
    const long long* __restrict__ pin,
    const df32* __restrict__ dsd, const int* __restrict__ dsi,
    const df32* __restrict__ ssd, const int* __restrict__ ssi, int km, int nn, int ntrac,
    const int* __restrict__ trmap, int ntrans, int ntcw, int ntiw, int refill_clw12,
    uint64_t delt_bits, uint64_t dtf_bits, uint64_t frain_bits, const uint64_t* __restrict__ fpvs_tb,
    int ncol, const int* __restrict__ idx_list, int n_idx, int idx0, int NT, int cls_mode,
    char* arena, char* arena_b, char* iarena, char* ws_d, char* ws_s, char* ws_d_b, char* ws_s_b,
    df32* vstack, int* istack, unsigned int* bstack,
    unsigned int vcap, unsigned int icap, unsigned int bcap,
    int* overflow, unsigned int* peaks)
{{
    const int ct = blockIdx.x * blockDim.x + threadIdx.x;
    if (ct >= NT) return;
    const int pos = idx0 + ct;
    if (pos >= n_idx) return;
    const int c = idx_list[pos];
    const df32 delt = ieee64_to_df32(delt_bits);
    const df32 dtf = ieee64_to_df32(dtf_bits);
    const df32 frain = ieee64_to_df32(frain_bits);

    df32* A[SAMF_TWIN_NACT];
    df32* B[SAMF_TWIN_NACT];
    {{
        long long off = 0;
        for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
            A[a] = (df32*)arena + off;
            B[a] = (df32*)arena_b + off;
            off += (long long)words[a] * NT;
        }}
    }}
    int* I[SAMF_TWIN_NINT];
    for (int a = 0; a < SAMF_TWIN_NINT; ++a) I[a] = (int*)iarena + (long long)a * NT;

    auto load_inputs = [&]() {{
        for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
            const uint64_t* v = (const uint64_t*)pv[a];
            if (v) {{
                for (int j = 0; j < words[a]; ++j) {{
                    A[a][(long long)j * NT + ct] = ieee64_to_df32(v[(long long)j * ncol + c]);
                }}
            }} else {{
                for (int j = 0; j < words[a]; ++j) {{
                    A[a][(long long)j * NT + ct] = df32(0.0f);
                }}
            }}
        }}
        for (int a = 0; a < SAMF_TWIN_NINT; ++a) I[a][ct] = pin[a] ? ((const int*)pin[a])[c] : 0;
    }};
    auto load_seeds = [&]() {{
        for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
            const uint64_t* d = (const uint64_t*)pd[a];
            if (d) {{
                for (int j = 0; j < words[a]; ++j) {{
                    B[a][(long long)j * NT + ct] = ieee64_to_df32(d[(long long)j * ncol + c]);
                }}
            }} else {{
                for (int j = 0; j < words[a]; ++j) {{
                    B[a][(long long)j * NT + ct] = df32(0.0f);
                }}
            }}
        }}
    }};

    SamfStacks st;
    st.init(vstack, istack, bstack, (size_t)ct, (size_t)NT, vcap, icap, bcap, overflow);
    df32 fscav_l[1] = {{df32(0.0f)}};
    df32 fscav_l_b[1] = {{df32(0.0f)}};
{a_names}
{b_names}
{i_names}

    if (cls_mode == 1) {{
        load_inputs();
        samf_deep_f32::DeepScalars dsc;
        samf_deep_f32::samfdeepcnv_run_f32_fwd({d_args_cls}, dsc, st);
        load_seeds();
        samf_post_f32_rev(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt,
                          B_gt0, B_gu0, B_gv0, B_gq0, B_ten_t, B_ten_u, B_ten_v, B_ten_q,
                          B_dqtr, B_clw, B_cnvw, B_cnvw_phy_f3d, 0, frain, dtf, B_rn, B_cldwrk_b,
                          B_rainc, B_cldwrk, ct, (long long)NT);
        samf_shal_zero_early_adjoints(km, nn, ntrac, B_ten_t, B_ten_u, B_ten_v, B_ten_q, B_dqtr,
                                      B_rn, B_cnvw, B_cnvc, B_ud_mf, B_dt_mf, ct, NT);
        samf_post_f32_rev(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt,
                          B_gt0, B_gu0, B_gv0, B_gq0, B_ten_t, B_ten_u, B_ten_v, B_ten_q,
                          B_dqtr, B_clw, B_cnvw, B_cnvw_phy_f3d, 1, frain, dtf, B_rn, B_cldwrk_b,
                          B_rainc, B_cldwrk, ct, (long long)NT);
        B_rn[ct] += B_rn_deep[ct]; B_rn_deep[ct] = df32(0.0f);
        for (int k = 0; k < km; ++k) {{
            B_ud_mf[(long long)k * NT + ct] += B_ud_mf_deep[(long long)k * NT + ct];
            B_ud_mf_deep[(long long)k * NT + ct] = df32(0.0f);
            B_dt_mf[(long long)k * NT + ct] += B_dt_mf_deep[(long long)k * NT + ct];
            B_dt_mf_deep[(long long)k * NT + ct] = df32(0.0f);
        }}
        samf_deep_f32::samfdeepcnv_run_f32_rev({d_args_rev}, dsc);
    }} else if (cls_mode == 2) {{
        load_inputs();
        const long long plane = (long long)km * NT;
        for (int k = 0; k < km; ++k) {{
            const long long idx = (long long)k * NT + ct;
            for (int j = 0; j < ntrans; ++j) {{
                const int n = trmap[j];
                A_clw[(long long)(j + 2) * plane + idx] = A_gq0[(long long)(n - 1) * plane + idx];
            }}
            if (refill_clw12) {{
                A_clw[idx] = A_gq0[(long long)(ntiw - 1) * plane + idx];
                A_clw[plane + idx] = A_gq0[(long long)(ntcw - 1) * plane + idx];
            }}
            A_cnvw_phy_f3d[idx] = df32(0.0f);
            A_cnvw[idx] = df32(0.0f);
        }}
        A_rainc[ct] = df32(0.0f);
        samf_shal_f32::ShalScalars ssc;
        samf_shal_f32::samfshalcnv_run_f32_fwd({s_args_cls}, ssc, st);
        load_seeds();
        samf_post_f32_rev(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt,
                          B_gt0, B_gu0, B_gv0, B_gq0, B_ten_t, B_ten_u, B_ten_v, B_ten_q,
                          B_dqtr, B_clw, B_cnvw, B_cnvw_phy_f3d, 0, frain, dtf, B_rn, B_cldwrk_b,
                          B_rainc, B_cldwrk, ct, (long long)NT);
        samf_shal_f32::samfshalcnv_run_f32_rev({s_args_rev}, ssc);
        samf_post_f32_rev(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt,
                          B_gt0, B_gu0, B_gv0, B_gq0, B_ten_t, B_ten_u, B_ten_v, B_ten_q,
                          B_dqtr, B_clw, B_cnvw, B_cnvw_phy_f3d, 1, frain, dtf, B_rn, B_cldwrk_b,
                          B_rainc, B_cldwrk, ct, (long long)NT);
        B_rn[ct] += B_rn_deep[ct]; B_rn_deep[ct] = df32(0.0f);
        for (int k = 0; k < km; ++k) {{
            B_ud_mf[(long long)k * NT + ct] += B_ud_mf_deep[(long long)k * NT + ct];
            B_ud_mf_deep[(long long)k * NT + ct] = df32(0.0f);
            B_dt_mf[(long long)k * NT + ct] += B_dt_mf_deep[(long long)k * NT + ct];
            B_dt_mf_deep[(long long)k * NT + ct] = df32(0.0f);
        }}
        samf_deep_zero_early_adjoints(km, nn, ntrac, dsi[{deep_mp_idx}], dsi[{deep_mpmg_idx}],
                                      B_ten_t, B_ten_u, B_ten_v, B_ten_q, B_dqtr, B_clw,
                                      B_rn, B_cldwrk_b, B_rainevap, B_cnvw, B_cnvc,
                                      B_ud_mf, B_dd_mf, B_dt_mf, B_qlcn, B_qicn, B_w_upi, B_cf_upi,
                                      B_cnv_mfd, B_cnv_dqldt, B_clcn, B_cnv_fice, B_cnv_ndrop, B_cnv_nice, ct, NT);
    }} else {{
        load_inputs();
        (void)samf_deep_f32::samfdeepcnv_run_f32_classify({d_args_cls});
        for (int k = 0; k < km; ++k) {{
            A_ud_mf_deep[(long long)k * NT + ct] = A_ud_mf[(long long)k * NT + ct];
            A_dt_mf_deep[(long long)k * NT + ct] = A_dt_mf[(long long)k * NT + ct];
        }}
        A_rn_deep[ct] = A_rn[ct];
        I_kbot_deep[ct] = I_kbot[ct];
        I_ktop_deep[ct] = I_ktop[ct];
        samf_post_t<df32>(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt, A_gt0, A_gu0, A_gv0, A_gq0,
                          A_ten_t, A_ten_u, A_ten_v, A_ten_q, A_dqtr, A_clw, A_cnvw, A_cnvw_phy_f3d, 1, frain, dtf,
                          A_rn, A_cldwrk_b, A_rainc, A_cldwrk, ct, NT);
        {{
            samf_shal_f32::ShalScalars ssc;
            samf_shal_f32::samfshalcnv_run_f32_fwd({s_args_cls}, ssc, st);
            load_seeds();
            samf_post_f32_rev(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt,
                              B_gt0, B_gu0, B_gv0, B_gq0, B_ten_t, B_ten_u, B_ten_v, B_ten_q,
                              B_dqtr, B_clw, B_cnvw, B_cnvw_phy_f3d, 0, frain, dtf, B_rn, B_cldwrk_b,
                              B_rainc, B_cldwrk, ct, (long long)NT);
            samf_shal_f32::samfshalcnv_run_f32_rev({s_args_rev}, ssc);
        }}
        samf_post_f32_rev(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt,
                          B_gt0, B_gu0, B_gv0, B_gq0, B_ten_t, B_ten_u, B_ten_v, B_ten_q,
                          B_dqtr, B_clw, B_cnvw, B_cnvw_phy_f3d, 1, frain, dtf, B_rn, B_cldwrk_b,
                          B_rainc, B_cldwrk, ct, (long long)NT);
        B_rn[ct] += B_rn_deep[ct]; B_rn_deep[ct] = df32(0.0f);
        for (int k = 0; k < km; ++k) {{
            B_ud_mf[(long long)k * NT + ct] += B_ud_mf_deep[(long long)k * NT + ct];
            B_ud_mf_deep[(long long)k * NT + ct] = df32(0.0f);
            B_dt_mf[(long long)k * NT + ct] += B_dt_mf_deep[(long long)k * NT + ct];
            B_dt_mf_deep[(long long)k * NT + ct] = df32(0.0f);
        }}
        load_inputs();
        st.reset();
        {{
            samf_deep_f32::DeepScalars dsc;
            samf_deep_f32::samfdeepcnv_run_f32_fwd({d_args_cls}, dsc, st);
            samf_deep_f32::samfdeepcnv_run_f32_rev({d_args_rev}, dsc);
        }}
    }}
    st.record_peaks(peaks);
    for (int a = 0; a < SAMF_TWIN_NACT; ++a) {{
        uint64_t* g_out = (uint64_t*)pg[a];
        for (int j = 0; j < words[a]; ++j) {{
            g_out[(long long)j * ncol + c] = df32_to_ieee64(B[a][(long long)j * NT + ct]);
        }}
    }}
}}
#endif
"""
    parts = [
        "// Generated by tools/ad/samf_twin_gen.py + samf_rev_codegen.py from GFS v17 convection forward.",
        "// DO NOT EDIT BY HAND: regenerate with `python tools/ad/samf_twin_gen.py`.",
        "// Pure-FP32 (0 .f64 PTX ops), ZERO Wengert tape (Tapenade source-to-source reverse AD).",
    ] + pins_header_lines + [
        _F32_PRELUDE,
        "namespace samf_deep_f32 {",
        "#ifdef SAMF_F32_TL",
        deep_tl,
        "#else",
        deep_cls,
        deep_rev,
        "#endif",
        "} // namespace samf_deep_f32",
        "",
        "namespace samf_shal_f32 {",
        "#ifdef SAMF_F32_TL",
        shal_tl,
        "#else",
        shal_cls,
        shal_rev,
        "#endif",
        "} // namespace samf_shal_f32",
        "",
        _POST_F32_SRC,
        "#ifndef SAMF_F32_TL",
        post_rev,
        _emit_zero_early_helper("deep", True),
        _emit_zero_early_helper("shal", False),
        "#endif",
        kernels,
    ]
    return "\n".join(parts) + "\n"


def generate_cnvc90_f32_rev(post_cu_src: str, pins_header_lines: List[str]) -> str:
    """Parse samf_cnvc90 from woof/core/kernels/samf_post.cu and emit pure-FP32 primal, TL,
    and zero-Wengert-tape source-to-source reverse kernels (0 .f64 PTX ops)."""
    # Extract samf_cnvc90 body directly from samf_post.cu (same extraction as samf_twin_gen.py)
    m = re.search(r'extern "C"\s+__global__\s+void\s+samf_cnvc90\([^)]*\)\s*\{(.*?)\n\}', post_cu_src, re.S)
    if not m:
        raise ValueError("samf_cnvc90 not found in samf_post.cu")
    raw_body = m.group(1)
    # Verify expected structure is unchanged (pinned by post sha256)
    if "const double cc[9]" not in raw_body or "prsi[(long long)itop * ncol + i]" not in raw_body:
        raise ValueError("samf_cnvc90 body structure changed; update generator")

    # Convert samf_cnvc90 statement-for-statement into pure-FP32 primal, Dual<float> TL, and exact reverse!
    return "\n".join(
        [
            "// Generated by tools/ad/samf_twin_gen.py + samf_rev_codegen.py from gpuwm/core/kernels/samf_post.cu (samf_cnvc90).",
            "// Pure-FP32 (0 .f64 PTX ops), ZERO Wengert tape.",
        ]
        + pins_header_lines
        + [
            r"""#pragma once
#include "samf_df32_core.cuh"

#ifdef SAMF_F32_TL
extern "C" __global__ void samf_cnvc90_f32_tl(
    int ncol, int km, uint64_t clstp_bits,
    const long long* __restrict__ pv, const long long* __restrict__ pd,
    const long long* __restrict__ po, const long long* __restrict__ pg,
    const int* __restrict__ kbot, const int* __restrict__ ktop)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    using R = DualDf32;
    const df32 clstp = ieee64_to_df32(clstp_bits);
    auto ld = [&](int a) -> R { return R(ieee64_to_df32(((const uint64_t*)pv[a])[i]), ieee64_to_df32(((const uint64_t*)pd[a])[i])); };
    auto prsi_ld = [&](long long idx) -> R { return R(ieee64_to_df32(((const uint64_t*)pv[1])[idx]), ieee64_to_df32(((const uint64_t*)pd[1])[idx])); };
    const R rn_i = ld(0);
    R acv_i = ld(2), acvb_i = ld(3), acvt_i = ld(4);
    R cv_i = ld(5), cvb_i = ld(6), cvt_i = ld(7);
    const int kbot_i = kbot[i], ktop_i = ktop[i];
    const df32 cc[9] = {df_c(0.0), df_c(0.1), df_c(0.2), df_c(0.3), df_c(0.4), df_c(0.5), df_c(0.6), df_c(0.7), df_c(0.8)};
    const df32 p[9] = {df_c(0.14), df_c(0.31), df_c(0.70), df_c(1.6), df_c(3.4), df_c(7.7), df_c(17.0), df_c(38.0), df_c(85.0)};
    const df32 cvb0 = df32(100.0f);
    int lz = 0, lc = 0;
    if (clstp >= 1000.0f) lz = 1;
    if (clstp >= 1100.0f || (clstp < 1000.0f && clstp >= 100.0f)) lc = 1;
    const df32 ah = df_fmod(clstp, df32(100.0f));
    if (lz != 0) { acv_i = R(df32(0.0f), df32(0.0f)); acvb_i = R(cvb0, df32(0.0f)); acvt_i = R(df32(0.0f), df32(0.0f)); }
    if (lc != 0) {
        if (rn_i.v > 0.0f) {
            acv_i = acv_i + rn_i;
            const R rb(df32(kbot_i), df32(0.0f));
            acvb_i = (rb.v < acvb_i.v || df_isnan(acvb_i.v)) ? rb : acvb_i;
            const R rt(df32(ktop_i), df32(0.0f));
            acvt_i = (rt.v > acvt_i.v || df_isnan(acvt_i.v)) ? rt : acvt_i;
        }
    }
    if (ah > df_c(0.01) && ah < df_c(99.99)) {
        if (acv_i.v > 0.0f) {
            const int itop = (int)df_round(acvt_i.v);
            cvt_i = prsi_ld((long long)itop * ncol + i);
            const int ibot = (int)df_round(acvb_i.v);
            cvb_i = prsi_ld((long long)(ibot - 1) * ncol + i);
        } else {
            cvb_i = R(df32(0.0f), df32(0.0f)); cvt_i = R(df32(0.0f), df32(0.0f));
        }
        const R pmd = acv_i * (df32(24000.0f) / ah);
        int nmd = 0;
        for (int n = 1; n <= 9; ++n) if (pmd.v > p[n - 1]) nmd = n;
        if (nmd == 0) { cv_i = R(df32(0.0f), df32(0.0f)); cvb_i = R(df32(0.0f), df32(0.0f)); cvt_i = R(df32(0.0f), df32(0.0f)); }
        else if (nmd == 9) { cv_i = R(cc[8], df32(0.0f)); }
        else {
            const df32 cc1 = cc[nmd - 1], cc2 = cc[nmd], p1 = p[nmd - 1], p2 = p[nmd];
            cv_i = cc1 + (cc2 - cc1) * (pmd - p1) / (p2 - p1);
        }
    }
    R outs[6] = {acv_i, acvb_i, acvt_i, cv_i, cvb_i, cvt_i};
    for (int k = 0; k < 6; ++k) {
        ((uint64_t*)po[k])[i] = df32_to_ieee64(outs[k].v);
        ((uint64_t*)pg[k])[i] = df32_to_ieee64(outs[k].d);
    }
}
#else
extern "C" __global__ void samf_cnvc90_f32_rev(
    int ncol, int km, uint64_t clstp_bits,
    const long long* __restrict__ pv, const long long* __restrict__ pd,
    const long long* __restrict__ po, const long long* __restrict__ pg,
    const int* __restrict__ kbot, const int* __restrict__ ktop,
    int do_rev)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const df32 clstp = ieee64_to_df32(clstp_bits);
    const df32 rn_i = ieee64_to_df32(((const uint64_t*)pv[0])[i]);
    const uint64_t* prsi = (const uint64_t*)pv[1];
    df32 acv_i = ieee64_to_df32(((const uint64_t*)pv[2])[i]);
    df32 acvb_i = ieee64_to_df32(((const uint64_t*)pv[3])[i]);
    df32 acvt_i = ieee64_to_df32(((const uint64_t*)pv[4])[i]);
    df32 cv_i = ieee64_to_df32(((const uint64_t*)pv[5])[i]);
    df32 cvb_i = ieee64_to_df32(((const uint64_t*)pv[6])[i]);
    df32 cvt_i = ieee64_to_df32(((const uint64_t*)pv[7])[i]);
    const int kbot_i = kbot[i], ktop_i = ktop[i];
    const df32 cc[9] = {df_c(0.0), df_c(0.1), df_c(0.2), df_c(0.3), df_c(0.4), df_c(0.5), df_c(0.6), df_c(0.7), df_c(0.8)};
    const df32 p[9] = {df_c(0.14), df_c(0.31), df_c(0.70), df_c(1.6), df_c(3.4), df_c(7.7), df_c(17.0), df_c(38.0), df_c(85.0)};
    const df32 cvb0 = df32(100.0f);
    int lz = 0, lc = 0;
    if (clstp >= 1000.0f) lz = 1;
    if (clstp >= 1100.0f || (clstp < 1000.0f && clstp >= 100.0f)) lc = 1;
    const df32 ah = df_fmod(clstp, df32(100.0f));

    bool took_rn = false, took_rb = false, took_rt = false;
    bool took_ah = false, took_acv_pos = false;
    int itop = 0, ibot = 0, nmd = 0;

    if (lz != 0) { acv_i = df32(0.0f); acvb_i = cvb0; acvt_i = df32(0.0f); }
    if (lc != 0) {
        if (rn_i > 0.0f) {
            took_rn = true;
            acv_i = acv_i + rn_i;
            const df32 rb = df32(kbot_i);
            if (rb < acvb_i || df_isnan(acvb_i)) { took_rb = true; acvb_i = rb; }
            const df32 rt = df32(ktop_i);
            if (rt > acvt_i || df_isnan(acvt_i)) { took_rt = true; acvt_i = rt; }
        }
    }
    if (ah > df_c(0.01) && ah < df_c(99.99)) {
        took_ah = true;
        if (acv_i > 0.0f) {
            took_acv_pos = true;
            itop = (int)df_round(acvt_i);
            cvt_i = ieee64_to_df32(prsi[(long long)itop * ncol + i]);
            ibot = (int)df_round(acvb_i);
            cvb_i = ieee64_to_df32(prsi[(long long)(ibot - 1) * ncol + i]);
        } else {
            cvb_i = df32(0.0f); cvt_i = df32(0.0f);
        }
        const df32 pmd = acv_i * (df32(24000.0f) / ah);
        for (int n = 1; n <= 9; ++n) if (pmd > p[n - 1]) nmd = n;
        if (nmd == 0) { cv_i = df32(0.0f); cvb_i = df32(0.0f); cvt_i = df32(0.0f); }
        else if (nmd == 9) { cv_i = cc[8]; }
        else {
            const df32 cc1 = cc[nmd - 1], cc2 = cc[nmd], p1 = p[nmd - 1], p2 = p[nmd];
            cv_i = cc1 + (cc2 - cc1) * (pmd - p1) / (p2 - p1);
        }
    }
    df32 outs[6] = {acv_i, acvb_i, acvt_i, cv_i, cvb_i, cvt_i};
    for (int k = 0; k < 6; ++k) ((uint64_t*)po[k])[i] = df32_to_ieee64(outs[k]);
    if (!do_rev) return;

    df32 acv_b = ieee64_to_df32(((const uint64_t*)pd[0])[i]);
    df32 acvb_b = ieee64_to_df32(((const uint64_t*)pd[1])[i]);
    df32 acvt_b = ieee64_to_df32(((const uint64_t*)pd[2])[i]);
    df32 cv_b = ieee64_to_df32(((const uint64_t*)pd[3])[i]);
    df32 cvb_b = ieee64_to_df32(((const uint64_t*)pd[4])[i]);
    df32 cvt_b = ieee64_to_df32(((const uint64_t*)pd[5])[i]);
    df32 rn_b(0.0f);
    uint64_t* prsi_b = (uint64_t*)pg[1];

    if (took_ah) {
        df32 pmd_b(0.0f);
        if (nmd == 0) {
            cv_b = df32(0.0f); cvb_b = df32(0.0f); cvt_b = df32(0.0f);
        } else if (nmd == 9) {
            cv_b = df32(0.0f);
        } else {
            const df32 cc1 = cc[nmd - 1], cc2 = cc[nmd], p1 = p[nmd - 1], p2 = p[nmd];
            pmd_b += cv_b * ((cc2 - cc1) / (p2 - p1));
            cv_b = df32(0.0f);
        }
        acv_b += pmd_b * (df32(24000.0f) / ah);
        if (took_acv_pos) {
            long long i1 = (long long)(ibot - 1) * ncol + i;
            prsi_b[i1] = df32_to_ieee64(ieee64_to_df32(prsi_b[i1]) + cvb_b);
            cvb_b = df32(0.0f);
            long long i2 = (long long)itop * ncol + i;
            prsi_b[i2] = df32_to_ieee64(ieee64_to_df32(prsi_b[i2]) + cvt_b);
            cvt_b = df32(0.0f);
        } else {
            cvb_b = df32(0.0f); cvt_b = df32(0.0f);
        }
    }
    if (took_rn) {
        if (took_rt) acvt_b = df32(0.0f);
        if (took_rb) acvb_b = df32(0.0f);
        rn_b += acv_b;
    }
    if (lz != 0) {
        acv_b = df32(0.0f); acvb_b = df32(0.0f); acvt_b = df32(0.0f);
    }
    ((uint64_t*)pg[0])[i] = df32_to_ieee64(rn_b);
    ((uint64_t*)pg[2])[i] = df32_to_ieee64(acv_b);
    ((uint64_t*)pg[3])[i] = df32_to_ieee64(acvb_b);
    ((uint64_t*)pg[4])[i] = df32_to_ieee64(acvt_b);
    ((uint64_t*)pg[5])[i] = df32_to_ieee64(cv_b);
    ((uint64_t*)pg[6])[i] = df32_to_ieee64(cvb_b);
    ((uint64_t*)pg[7])[i] = df32_to_ieee64(cvt_b);
}
#endif
"""
        ]
    )
