# SPDX-License-Identifier: Apache-2.0
"""Source-to-source reverse-mode pure-FP32 CUDA AD compiler for satmedmf_column_gfsv17.cuh.

Generates ZERO-Wengert-tape, ZERO-.f64-PTX-op compiled forward+reverse CUDA functions directly from
woof/core/kernels/satmedmf_column_gfsv17.cuh:
  - sm_mfpbltq_primal / sm_mfpbltq_fwd_rev (with zero-alloc fast early-exit when !cnvflg)
  - sm_mfscuq_primal / sm_mfscuq_fwd_rev (with zero-alloc fast early-exit when !cnvflg)
  - sm_satmedmfvdifq_run_s2s_ad:
      * Exact analytical Thomas tridiagonal adjoints (sm_tridi_s2s_fwd/_rev)
      * Exact register-mode 20-substep TKE adjoint (sm_tke_substep_s2s_fwd/_rev)
      * Monotone guard-loop early-break (exact 9x fewer iterations in zlup/zldn)
      * Dataflow per-iteration pure-register re-materialization (ZERO global stack traffic
        for all independent write-once loops!)
      * Per-tracer checkpointing for tracer RHS & hole-filling loops
      * Zero-clobber scoped loop variables (0 loop-counter stack pushes!)
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass

def _df32_lit(text: str) -> str:
    s = text.rstrip('fFlL')
    v = float.fromhex(s) if s.lower().startswith('0x') else float(s)
    hi = struct.unpack('f', struct.pack('f', v))[0]
    lo = struct.unpack('f', struct.pack('f', v - hi))[0]
    return f'df32({hi!r}f)' if lo == 0.0 else f'df32({hi!r}f,{lo!r}f)'

# --------------------------------------------------------------------------- Expression AST & Parser
@dataclass
class Expr:
    pass

@dataclass
class NumLit(Expr):
    text: str
    is_float: bool

@dataclass
class BoolLit(Expr):
    val: bool

@dataclass
class Var(Expr):
    name: str

@dataclass
class Member(Expr):
    obj: str
    attr: str

@dataclass
class Index(Expr):
    name: str
    args: list[Expr]

@dataclass
class Cast(Expr):
    ty: str
    expr: Expr

@dataclass
class Unary(Expr):
    op: str
    expr: Expr

@dataclass
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr

@dataclass
class Call(Expr):
    fn: str
    tmpl: str | None
    args: list[Expr]


_TOK_RE = re.compile(
    r"\s*(?:"
    r"(0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+[fFlL]?)"
    r"|(\d+\.\d*(?:[eE][+-]?\d+)?[fFlL]?|\.\d+(?:[eE][+-]?\d+)?[fFlL]?|\d+[eE][+-]?\d+[fFlL]?)"
    r"|(\d+)"
    r"|(<=|>=|==|!=|&&|\|\|)"
    r"|([A-Za-z_][A-Za-z0-9_]*)"
    r"|([()\[\],.<>+\-*/!])"
    r")"
)


class ExprParser:
    def __init__(self, text: str):
        self.toks: list[tuple[str, str]] = []
        pos, n = 0, len(text)
        while pos < n:
            if text[pos].isspace():
                pos += 1
                continue
            m = _TOK_RE.match(text, pos)
            if not m:
                raise SyntaxError(f"Unexpected char in expr at {pos}: {text[pos:pos+30]!r}")
            pos = m.end()
            if m.group(1) or m.group(2):
                self.toks.append(("FLOAT", m.group(1) or m.group(2)))
            elif m.group(3):
                self.toks.append(("INT", m.group(3)))
            elif m.group(4):
                self.toks.append(("OP", m.group(4)))
            elif m.group(5):
                self.toks.append(("ID", m.group(5)))
            elif m.group(6):
                self.toks.append(("SYM", m.group(6)))
        self.pos = 0

    def peek(self, off: int = 0) -> tuple[str, str]:
        idx = self.pos + off
        return self.toks[idx] if idx < len(self.toks) else ("EOF", "")

    def consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if expected is not None and tok[1] != expected:
            raise SyntaxError(f"Expected {expected!r}, got {tok!r} at pos {self.pos}")
        self.pos += 1
        return tok

    def parse(self) -> Expr:
        e = self.parse_or()
        if self.peek()[0] != "EOF":
            raise SyntaxError(f"Trailing tokens: {self.toks[self.pos:]}")
        return e

    def parse_or(self) -> Expr:
        e = self.parse_and()
        while self.peek()[1] == "||":
            self.consume("||")
            e = BinOp("||", e, self.parse_and())
        return e

    def parse_and(self) -> Expr:
        e = self.parse_eq()
        while self.peek()[1] == "&&":
            self.consume("&&")
            e = BinOp("&&", e, self.parse_eq())
        return e

    def parse_eq(self) -> Expr:
        e = self.parse_rel()
        while self.peek()[1] in ("==", "!="):
            op = self.consume()[1]
            e = BinOp(op, e, self.parse_rel())
        return e

    def parse_rel(self) -> Expr:
        e = self.parse_add()
        while self.peek()[1] in ("<", "<=", ">", ">="):
            op = self.consume()[1]
            e = BinOp(op, e, self.parse_add())
        return e

    def parse_add(self) -> Expr:
        e = self.parse_mul()
        while self.peek()[1] in ("+", "-"):
            op = self.consume()[1]
            e = BinOp(op, e, self.parse_mul())
        return e

    def parse_mul(self) -> Expr:
        e = self.parse_unary()
        while self.peek()[1] in ("*", "/"):
            op = self.consume()[1]
            e = BinOp(op, e, self.parse_unary())
        return e

    def parse_unary(self) -> Expr:
        tk = self.peek()
        if tk[1] in ("-", "!", "+"):
            op = self.consume()[1]
            sub = self.parse_unary()
            return sub if op == "+" else Unary(op, sub)
        if tk[1] == "(":
            if self.peek(1)[0] == "ID" and self.peek(1)[1] in ("double", "float", "int", "bool") and self.peek(2)[1] == ")":
                self.consume("(")
                ty = self.consume()[1]
                self.consume(")")
                return Cast(ty, self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        kind, val = self.peek()
        if kind == "FLOAT":
            self.consume()
            t = val if val[-1] in "fFlL" else val + "f"
            return NumLit(t, True)
        if kind == "INT":
            self.consume()
            return NumLit(val, False)
        if kind == "ID":
            self.consume()
            if val == "true":
                return BoolLit(True)
            if val == "false":
                return BoolLit(False)
            if self.peek()[1] == ".":
                self.consume(".")
                attr = self.consume()[1]
                return Member(val, attr)
            tmpl = None
            if self.peek()[1] == "<" and val in ("sm_max", "sm_min"):
                self.consume("<")
                tmpl = self.consume()[1]
                self.consume(">")
            if self.peek()[1] == "(":
                self.consume("(")
                args: list[Expr] = []
                if self.peek()[1] != ")":
                    args.append(self.parse_or())
                    while self.peek()[1] == ",":
                        self.consume(",")
                        args.append(self.parse_or())
                self.consume(")")
                if val.startswith("sm_") or tmpl is not None:
                    return Call(val, tmpl, args)
                return Index(val, args)
            return Var(val)
        if val == "(":
            self.consume("(")
            e = self.parse_or()
            self.consume(")")
            return e
        raise SyntaxError(f"Unexpected token {kind}:{val!r} at pos {self.pos}")


def parse_expr(text: str) -> Expr:
    return ExprParser(text.strip()).parse()


# --------------------------------------------------------------------------- Statement AST & Parser
@dataclass
class Stmt:
    pass

@dataclass
class Assign(Stmt):
    lhs: Expr
    rhs: Expr

@dataclass
class ForStmt(Stmt):
    var: str
    lo: Expr
    op: str
    hi: Expr
    step: int
    body: list[Stmt]
    is_tke_substep: bool = False

@dataclass
class IfStmt(Stmt):
    cond: Expr
    then_body: list[Stmt]
    else_body: list[Stmt]

@dataclass
class IfReturn(Stmt):
    cond: Expr

@dataclass
class CallStmt(Stmt):
    fn: str
    args: list[Expr]

@dataclass
class ViewDecl:
    ty: str
    name: str
    raw_expr: str
    alloc_size: str | None
    dims: str
    is_scalar_im1: bool = False
    is_param: bool = False
    param_name: str | None = None

@dataclass
class FuncAST:
    name: str
    params: list[tuple[str, str]]
    consts: list[tuple[str, str]]
    locals_scalar: list[tuple[str, str]]
    views: list[ViewDecl]
    body: list[Stmt]


_VIEW_ALLOC_RE = re.compile(r"^SMView<(double|int|bool)>\s+(\w+)\(ws\.alloc<\1>\((.+?)\),\s*(.+)\);$")
_VIEW_PARAM_RE = re.compile(r"^SMView<(double|int|bool)>\s+(\w+)\((raw_\w+),\s*(.+)\);$")
_FOR_RE = re.compile(r"^for\((\w+)=(.+?);\s*\1(<=|>=)(.+?);\s*\1\+=\(?(-?1)\)?\)\s*\{$")


def _strip_comment(line: str) -> str:
    line = re.sub(r"/\*.*?\*/", "", line)
    idx = line.find("//")
    if idx != -1:
        line = line[:idx]
    return line.strip()


def _parse_single_stmt(s: str) -> Stmt:
    s = s.strip()
    if s.startswith("if(") and not s.endswith("{"):
        depth, end_c = 0, -1
        for i in range(2, len(s)):
            if s[i] == "(": depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end_c = i
                    break
        assert end_c != -1, f"Bad single-line if: {s}"
        cond = parse_expr(s[3:end_c])
        rest = s[end_c + 1:].strip()
        if rest == "return;":
            return IfReturn(cond)
        return IfStmt(cond, [_parse_single_stmt(rest)], [])
    assert s.endswith(";"), f"Expected ';' at end: {s}"
    s_no = s[:-1].strip()
    if s_no.startswith(("sm_tridi", "sm_mfpbltq", "sm_mfscuq")):
        expr = parse_expr(s_no)
        assert isinstance(expr, Call)
        return CallStmt(expr.fn, expr.args)
    depth, eq_pos = 0, -1
    for i, ch in enumerate(s_no):
        if ch == "(": depth += 1
        elif ch == ")": depth -= 1
        elif ch == "=" and depth == 0:
            eq_pos = i
            break
    assert eq_pos != -1, f"Cannot parse statement: {s}"
    return Assign(parse_expr(s_no[:eq_pos]), parse_expr(s_no[eq_pos + 1:]))


def _parse_block(lines: list[str], pos: int) -> tuple[list[Stmt], int]:
    stmts: list[Stmt] = []
    n = len(lines)
    while pos < n:
        s = lines[pos]
        if s == "}" or s.startswith("} else"):
            return stmts, pos
        if s == "return;":
            pos += 1
            continue
        if s.startswith("for("):
            m = _FOR_RE.match(s)
            assert m, f"Bad for header: {s}"
            var, lo_s, op, hi_s, step_s = m.groups()
            body, pos = _parse_block(lines, pos + 1)
            assert lines[pos] == "}"
            pos += 1
            stmts.append(ForStmt(var, parse_expr(lo_s), op, parse_expr(hi_s), int(step_s), body))
            continue
        if s.startswith("if(") and s.endswith("{"):
            cond_str = s[3:-1].strip()
            assert cond_str.endswith(")")
            if "ldiag3d" in cond_str:
                depth = 1
                pos += 1
                while pos < n and depth > 0:
                    depth += lines[pos].count("{") - lines[pos].count("}")
                    pos += 1
                continue
            cond = parse_expr(cond_str[:-1])
            then_body, pos = _parse_block(lines, pos + 1)
            else_body: list[Stmt] = []
            cur_else_target = else_body
            while pos < n and lines[pos].startswith("} else"):
                hdr = lines[pos]
                if hdr == "} else {":
                    eb, pos = _parse_block(lines, pos + 1)
                    assert lines[pos] == "}"
                    pos += 1
                    cur_else_target.extend(eb)
                    break
                elif hdr.startswith("} else if(") and hdr.endswith("{"):
                    c2_str = hdr[len("} else if("):-1].strip()
                    assert c2_str.endswith(")")
                    c2 = parse_expr(c2_str[:-1])
                    tb2, pos = _parse_block(lines, pos + 1)
                    next_else: list[Stmt] = []
                    cur_else_target.append(IfStmt(c2, tb2, next_else))
                    cur_else_target = next_else
                else:
                    raise SyntaxError(f"Unexpected else header: {hdr}")
            else:
                assert lines[pos] == "}"
                pos += 1
            stmts.append(IfStmt(cond, then_body, else_body))
            continue
        stmts.append(_parse_single_stmt(s))
        pos += 1
    return stmts, pos


def parse_function(source: str, fn_name: str) -> FuncAST:
    marker = f"__device__ void {fn_name}("
    i0 = source.index(marker)
    while True:
        nl = source.index("\n", i0)
        sig_line = source[i0:nl].strip()
        if sig_line.endswith("{"):
            break
        i0 = source.index(marker, nl)
    depth = 1
    raw_lines: list[str] = []
    for ln in source[nl + 1:].splitlines():
        s = _strip_comment(ln)
        depth += s.count("{") - s.count("}")
        if depth == 0:
            break
        raw_lines.append(ln)

    p_inner = sig_line[len(marker):sig_line.rindex(")")]
    params: list[tuple[str, str]] = []
    for part in p_inner.split(","):
        part = part.strip()
        m = re.match(r"^(.+?)\s+(\w+)$", part)
        assert m, f"Bad param: {part!r}"
        params.append((m.group(1).strip(), m.group(2).strip()))

    consts: list[tuple[str, str]] = []
    locals_scalar: list[tuple[str, str]] = []
    views: list[ViewDecl] = []
    stmt_lines: list[str] = []

    for raw in raw_lines:
        s = _strip_comment(raw)
        if not s or s == "SMFrame frame(ws);":
            continue
        if s.startswith("const double "):
            m = re.match(r"^const double\s+(\w+)\s*=\s*(.+);$", s)
            assert m
            consts.append((m.group(1), m.group(2)))
            continue
        if not stmt_lines:
            m_sc = re.match(r"^(double|int|bool)\s+(\w+);$", s)
            if m_sc:
                ty = "float" if m_sc.group(1) == "double" else m_sc.group(1)
                locals_scalar.append((ty, m_sc.group(2)))
                continue
            m_va = _VIEW_ALLOC_RE.match(s)
            if m_va:
                ty = "float" if m_va.group(1) == "double" else m_va.group(1)
                alloc_sz, dims = m_va.group(3), m_va.group(4)
                is_sc = (alloc_sz == "(im)*(1)*(1)" and dims.replace(" ", "") == "im,1,1,1,1,1")
                views.append(ViewDecl(ty, m_va.group(2), "", alloc_sz, dims, is_scalar_im1=is_sc))
                continue
            m_vp = _VIEW_PARAM_RE.match(s)
            if m_vp:
                ty = "float" if m_vp.group(1) == "double" else m_vp.group(1)
                views.append(ViewDecl(ty, m_vp.group(2), m_vp.group(3), None, m_vp.group(4), is_param=True, param_name=m_vp.group(3)))
                continue
        stmt_lines.append(s)

    joined = "\n".join(stmt_lines)
    for vd in views:
        if vd.is_scalar_im1 and re.search(rf"\b{re.escape(vd.name)}\.p\b", joined):
            vd.is_scalar_im1 = False

    body, end_pos = _parse_block(stmt_lines, 0)
    assert end_pos == len(stmt_lines)

    for st in body:
        if isinstance(st, ForStmt) and st.var == "n" and isinstance(st.hi, Var) and st.hi.name == "ndt":
            if len(st.body) == 1 and isinstance(st.body[0], ForStmt) and st.body[0].var == "k":
                st.is_tke_substep = True

    return FuncAST(fn_name, params, consts, locals_scalar, views, body)


# --------------------------------------------------------------------------- Codegen
class S2SCodegen:
    def __init__(self, ast: FuncAST, active_param_ptrs: set[str]):
        self.ast = ast
        self.active_param_ptrs = active_param_ptrs
        self.var_ty: dict[str, str] = {}
        self.active_vars: set[str] = set()
        self.view_map: dict[str, ViewDecl] = {v.name: v for v in ast.views}

        for pty, pname in ast.params:
            if pty == "double": self.var_ty[pname] = "float"
            elif pty.rstrip("&").strip() == "int": self.var_ty[pname] = "int"
            elif pty.rstrip("&").strip() == "bool": self.var_ty[pname] = "bool"
            elif pty == "int": self.var_ty[pname] = "int"
            elif pty == "bool": self.var_ty[pname] = "bool"
        for cname, _ in ast.consts:
            self.var_ty[cname] = "float"
        for ty, name in ast.locals_scalar:
            self.var_ty[name] = ty
            if ty == "float":
                self.active_vars.add(name)
        for v in ast.views:
            self.var_ty[v.name] = v.ty
            if v.ty == "float" and (not v.is_param or v.param_name in active_param_ptrs):
                self.active_vars.add(v.name)

        self.top_const_floats: set[str] = set()
        written_counts: dict[str, int] = {}
        self._count_writes(ast.body, written_counts)
        for st in ast.body:
            if isinstance(st, Assign) and isinstance(st.lhs, Var) and self.var_ty.get(st.lhs.name) == "float":
                if written_counts.get(st.lhs.name, 0) == 1 and not self._expr_active(st.rhs):
                    self.top_const_floats.add(st.lhs.name)
                    self.active_vars.discard(st.lhs.name)
            elif not isinstance(st, Assign):
                break

        self._tmp_id = 0
        self._remat_indep: dict[int, set[str]] = {}
        self._remat_f2_tracer: dict[int, set[str]] = {}
        self._remat_rtg_tracer: set[int] = set()
        self.use_static_views = (ast.name == "sm_satmedmfvdifq_run")
        self._static_off: dict[str, str] = {}
        self._static_aoff: dict[str, str] = {}
        self._static_ws_total = "0"
        self._static_aws_total = "0"
        self._view_n2_l2: dict[str, tuple[str, str]] = {}
        if self.use_static_views:
            self._build_static_view_offsets()
        self._analyze_dataflow()

    @staticmethod
    def _eval_alloc_poly(alloc_expr: str) -> tuple[int, int, int, int]:
        def ev(km_v: int, nt_v: int) -> int:
            return int(eval(alloc_expr, {"__builtins__": {}}, {"im": 1, "km": km_v, "ntrac": nt_v}))
        c0 = ev(0, 0)
        ckm = ev(1, 0) - c0
        cnt = ev(0, 1) - c0
        ckn = ev(1, 1) - ev(1, 0) - ev(0, 1) + c0
        for tk, tn in ((55, 10), (64, 12), (40, 5)):
            assert ev(tk, tn) == c0 + ckm * tk + cnt * tn + ckn * tk * tn, f"Non-bilinear alloc: {alloc_expr}"
        return (c0, ckm, cnt, ckn)

    @staticmethod
    def _fmt_poly(base: str, poly: tuple[int, int, int, int]) -> str:
        c0, ckm, cnt, ckn = poly
        parts: list[str] = [base] if base else []
        if c0: parts.append(f"({c0})" if c0 < 0 else str(c0))
        if ckm: parts.append("km" if ckm == 1 else f"({ckm})*km")
        if cnt: parts.append("ntrac" if cnt == 1 else f"({cnt})*ntrac")
        if ckn: parts.append("_kmn" if ckn == 1 else f"({ckn})*_kmn")
        return " + ".join(parts) if parts else "0"

    def _build_static_view_offsets(self) -> None:
        ws_cur = [0, 0, 0, 0]
        aws_cur = [0, 0, 0, 0]
        for v in self.ast.views:
            parts = [p.strip() for p in v.dims.split(",")]
            n2 = parts[1] if len(parts) > 1 else "1"
            l2 = parts[4] if len(parts) > 4 else "1"
            self._view_n2_l2[v.name] = (n2, l2)
            if v.is_param or v.is_scalar_im1:
                continue
            poly = self._eval_alloc_poly(v.alloc_size)
            self._static_off[v.name] = self._fmt_poly("_ws0", tuple(ws_cur))
            for k in range(4): ws_cur[k] += poly[k]
            if v.name in self.active_vars:
                self._static_aoff[v.name] = self._fmt_poly("_aws0", tuple(aws_cur))
                for k in range(4): aws_cur[k] += poly[k]
        self._static_ws_total = self._fmt_poly("", tuple(ws_cur))
        self._static_aws_total = self._fmt_poly("", tuple(aws_cur))

    def _view_ptr(self, name: str, adj: bool = False) -> str:
        if not self.use_static_views:
            return f"{'a_' if adj else ''}{name}.p"
        v = self.view_map[name]
        if v.is_param:
            return f"a_{v.raw_expr}" if adj else v.raw_expr
        if adj:
            return f"(aws.base + (size_t)({self._static_aoff[name]}) * 32ULL)"
        raw_p = f"(ws.base + (size_t)({self._static_off[name]}) * 32ULL)"
        return raw_p if v.ty == "float" else f"reinterpret_cast<{v.ty}*>({raw_p})"

    def _emit_view_access(self, name: str, arg_strs: list[str], adj: bool = False) -> str:
        if not self.use_static_views or name not in self.view_map:
            return f"{'a_' if adj else ''}{name}({','.join(arg_strs)})"
        v = self.view_map[name]
        if v.is_scalar_im1:
            return f"{'a_' if adj else ''}{name}.v"
        n2, l2 = self._view_n2_l2[name]
        if len(arg_strs) == 1:
            idx_s = "0"
        elif len(arg_strs) == 2:
            idx_s = arg_strs[1] if l2 == "0" else f"(({arg_strs[1]}) - ({l2}))"
        elif len(arg_strs) == 3:
            j_part = arg_strs[1] if l2 == "0" else f"(({arg_strs[1]}) - ({l2}))"
            idx_s = f"({j_part} + ({n2}) * (({arg_strs[2]}) - 1))"
        else:
            raise ValueError(f"Unsupported dim count for {name}: {arg_strs}")
        if v.is_param:
            ptr = f"a_{v.raw_expr}" if adj else v.raw_expr
            return f"sm_at({ptr}, {idx_s})"
        if adj:
            return f"sm_at(aws.base, ({self._static_aoff[name]}) + {idx_s})"
        base_s = "ws.base" if v.ty == "float" else f"reinterpret_cast<{v.ty}*>(ws.base)"
        return f"sm_at({base_s}, ({self._static_off[name]}) + {idx_s})"

    def _count_writes(self, stmts: list[Stmt], counts: dict[str, int]) -> None:
        for st in stmts:
            if isinstance(st, Assign):
                nm = st.lhs.name if isinstance(st.lhs, (Var, Index)) else ""
                counts[nm] = counts.get(nm, 0) + 1
            elif isinstance(st, ForStmt):
                self._count_writes(st.body, counts)
            elif isinstance(st, IfStmt):
                self._count_writes(st.then_body, counts)
                self._count_writes(st.else_body, counts)

    def _expr_reads(self, e: Expr, s: set[str]) -> None:
        if isinstance(e, Var): s.add(e.name)
        elif isinstance(e, Index):
            s.add(e.name)
            for a in e.args: self._expr_reads(a, s)
        elif isinstance(e, (Cast, Unary)): self._expr_reads(e.expr, s)
        elif isinstance(e, BinOp): self._expr_reads(e.left, s); self._expr_reads(e.right, s)
        elif isinstance(e, Call):
            for a in e.args: self._expr_reads(a, s)

    def _stmt_use_def(self, stmts: list[Stmt]) -> tuple[set[str], set[str], set[str]]:
        use, must_def, may_def = set(), set(), set()
        for st in stmts:
            if isinstance(st, Assign):
                r: set[str] = set()
                self._expr_reads(st.rhs, r)
                if isinstance(st.lhs, Index):
                    for a in st.lhs.args: self._expr_reads(a, r)
                    use |= (r - must_def)
                    may_def.add(st.lhs.name)
                elif isinstance(st.lhs, Var):
                    use |= (r - must_def)
                    must_def.add(st.lhs.name)
                    may_def.add(st.lhs.name)
            elif isinstance(st, ForStmt):
                r = set(); self._expr_reads(st.lo, r); self._expr_reads(st.hi, r)
                use |= (r - must_def)
                bu, _, bmay = self._stmt_use_def(st.body)
                use |= (bu - must_def - {st.var})
                may_def |= bmay | {st.var}
            elif isinstance(st, IfStmt):
                r = set(); self._expr_reads(st.cond, r)
                use |= (r - must_def)
                tu, tmd, tmay = self._stmt_use_def(st.then_body)
                eu, emd, emay = self._stmt_use_def(st.else_body)
                use |= ((tu | eu) - must_def)
                must_def |= (tmd & emd)
                may_def |= (tmay | emay)
            elif isinstance(st, IfReturn):
                r = set(); self._expr_reads(st.cond, r)
                use |= (r - must_def)
            elif isinstance(st, CallStmt):
                r = set()
                for a in st.args:
                    if isinstance(a, Member): r.add(a.obj); may_def.add(a.obj)
                    else: self._expr_reads(a, r)
                use |= (r - must_def)
        return use, must_def, may_def

    def _has_array_self_read(self, stmts: list[Stmt], arr_name: str, outer_var: str) -> bool:
        bad = False
        def walk_e(e: Expr):
            nonlocal bad
            if isinstance(e, Index):
                if e.name == arr_name and not any(isinstance(a, Var) and a.name == outer_var for a in e.args):
                    bad = True
                for a in e.args: walk_e(a)
            elif isinstance(e, (Cast, Unary)): walk_e(e.expr)
            elif isinstance(e, BinOp): walk_e(e.left); walk_e(e.right)
            elif isinstance(e, Call):
                for a in e.args: walk_e(a)
        for st in stmts:
            if isinstance(st, Assign):
                walk_e(st.rhs)
                if isinstance(st.lhs, Index):
                    for a in st.lhs.args: walk_e(a)
            elif isinstance(st, ForStmt):
                walk_e(st.lo); walk_e(st.hi)
                if self._has_array_self_read(st.body, arr_name, outer_var): return True
            elif isinstance(st, IfStmt):
                walk_e(st.cond)
                if self._has_array_self_read(st.then_body, arr_name, outer_var): return True
                if self._has_array_self_read(st.else_body, arr_name, outer_var): return True
        return bad

    def _contains_call(self, stmts: list[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, CallStmt): return True
            if isinstance(st, ForStmt) and (st.is_tke_substep or self._contains_call(st.body)): return True
            if isinstance(st, IfStmt) and (self._contains_call(st.then_body) or self._contains_call(st.else_body)): return True
        return False

    def _contains_for(self, stmts: list[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, ForStmt):
                if st.var == "i" and isinstance(st.hi, Var) and st.hi.name == "im":
                    if self._contains_for(st.body): return True
                else:
                    return True
            elif isinstance(st, IfStmt):
                if self._contains_for(st.then_body) or self._contains_for(st.else_body): return True
        return False

    def _monotone_guard_flag(self, st: ForStmt) -> str | None:
        if len(st.body) != 1 or not isinstance(st.body[0], IfStmt): return None
        ifs = st.body[0]
        if ifs.else_body or not isinstance(ifs.cond, Var): return None
        flag = ifs.cond.name
        if self.var_ty.get(flag) != "bool" or flag in self.view_map: return None
        only_false, found_false = True, False
        def check(ss: list[Stmt]):
            nonlocal only_false, found_false
            for s in ss:
                if isinstance(s, Assign) and isinstance(s.lhs, Var) and s.lhs.name == flag:
                    if isinstance(s.rhs, BoolLit) and s.rhs.val is False: found_false = True
                    else: only_false = False
                elif isinstance(s, ForStmt): check(s.body)
                elif isinstance(s, IfStmt): check(s.then_body); check(s.else_body)
        check(ifs.then_body)
        return flag if (only_false and found_false) else None

    def _analyze_dataflow(self) -> None:
        if self.ast.name != "sm_satmedmfvdifq_run":
            return
        stmts = self.ast.body
        n = len(stmts)
        uses, mdefs, maydefs = [], [], []
        for st in stmts:
            u, md, my = self._stmt_use_def([st])
            uses.append(u); mdefs.append(md); maydefs.append(my)

        outs = {v.name for v in self.ast.views if v.is_param}
        live_after: list[set[str]] = [set() for _ in range(n)]
        cur = set(outs)
        for i in range(n - 1, -1, -1):
            live_after[i] = set(cur)
            cur = uses[i] | (cur - mdefs[i])

        ins = {v.name for v in self.ast.views if v.is_param} | {nm for _, nm in self.ast.params}
        live_in: list[set[str]] = [set(ins) for _ in range(n)]
        for i in range(1, n):
            live_in[i] = live_in[i - 1] | maydefs[i - 1]

        for i, st in enumerate(stmts):
            if isinstance(st, ForStmt) and not st.is_tke_substep and st.var != "i":
                if self._contains_call(st.body): continue
                ov_arrays = [x for x in (maydefs[i] & live_in[i]) if x in self.view_map and not self.view_map[x].is_scalar_im1]
                if ov_arrays: continue
                live_out_sc = [x for x in (maydefs[i] & live_after[i]) if x not in self.view_map or self.view_map[x].is_scalar_im1]
                if any(self.var_ty.get(x) == "float" for x in live_out_sc): continue
                live_out_arr = [x for x in (maydefs[i] & live_after[i]) if x in self.view_map and not self.view_map[x].is_scalar_im1]
                if any(self._has_array_self_read(st.body, arr, st.var) for arr in live_out_arr): continue
                ov_sc_views = [x for x in (maydefs[i] & live_in[i]) if x in self.view_map and self.view_map[x].is_scalar_im1 and x in live_after[i]]
                if ov_sc_views: continue
                self._remat_indep[i] = set(live_out_sc)
            elif (isinstance(st, IfStmt) and not st.else_body and len(st.then_body) == 1
                  and isinstance(st.then_body[0], ForStmt)):
                fst = st.then_body[0]
                if fst.var == "n" and self.emit_expr_f32(fst.lo) == "2" and self.emit_expr_f32(fst.hi) == "ntrac1":
                    if self._contains_call(fst.body): continue
                    ov_arrays = [x for x in (maydefs[i] & live_in[i]) if x in self.view_map and not self.view_map[x].is_scalar_im1]
                    live_out_sc = [x for x in (maydefs[i] & live_after[i]) if x not in self.view_map or self.view_map[x].is_scalar_im1]
                    if ov_arrays == ["f2"] and not any(self.var_ty.get(x) == "float" for x in live_out_sc):
                        self._remat_f2_tracer[i] = set(live_out_sc)
                    elif ov_arrays == ["rtg"] and not live_out_sc and "rtg" not in uses[i + 1 if i + 1 < n else i]:
                        # Pure output tracer accumulation (stmt[175]: rtg += (f2 - q1) * rdt)
                        self._remat_rtg_tracer.add(i)

    def _expr_active(self, e: Expr) -> bool:
        if isinstance(e, (NumLit, BoolLit, Member)): return False
        if isinstance(e, (Var, Index)): return e.name in self.active_vars
        if isinstance(e, Cast): return False if e.ty in ("int", "bool") else self._expr_active(e.expr)
        if isinstance(e, Unary): return False if e.op == "!" else self._expr_active(e.expr)
        if isinstance(e, BinOp):
            if e.op in ("<", "<=", ">", ">=", "==", "!=", "&&", "||"): return False
            return self._expr_active(e.left) or self._expr_active(e.right)
        if isinstance(e, Call):
            if e.tmpl in ("int", "bool"): return False
            return any(self._expr_active(a) for a in e.args)
        return False

    def emit_expr_f32(self, e: Expr, rename: dict[str, str] | None = None) -> str:
        if isinstance(e, NumLit): return _df32_lit(e.text) if e.is_float else e.text
        if isinstance(e, BoolLit): return "true" if e.val else "false"
        if isinstance(e, Var): return rename.get(e.name, e.name) if rename else e.name
        if isinstance(e, Member):
            if e.attr == "p" and self.use_static_views and e.obj in self.view_map:
                return self._view_ptr(e.obj, adj=False)
            return f"{e.obj}.{e.attr}"
        if isinstance(e, Index):
            arg_strs = [self.emit_expr_f32(a, rename) for a in e.args]
            return self._emit_view_access(e.name, arg_strs, adj=False)
        if isinstance(e, Cast):
            ty = "df32" if e.ty == "double" else e.ty
            return f"({ty})({self.emit_expr_f32(e.expr, rename)})"
        if isinstance(e, Unary): return f"({e.op}{self.emit_expr_f32(e.expr, rename)})"
        if isinstance(e, BinOp):
            return f"({self.emit_expr_f32(e.left, rename)} {e.op} {self.emit_expr_f32(e.right, rename)})"
        if isinstance(e, Call):
            args = ",".join(self.emit_expr_f32(a, rename) for a in e.args)
            if e.tmpl:
                t = "df32" if e.tmpl == "double" else e.tmpl
                return f"{e.fn}<{t}>({args})"
            return f"{e.fn}({args})"
        raise ValueError(f"Unknown expr: {e}")

    def _lhs_adj(self, lhs: Expr, rename: dict[str, str] | None = None) -> str:
        if isinstance(lhs, Var): return f"a_{lhs.name}"
        if isinstance(lhs, Index):
            arg_strs = [self.emit_expr_f32(a, rename) for a in lhs.args]
            return self._emit_view_access(lhs.name, arg_strs, adj=True)
        raise ValueError(f"Bad lhs: {lhs}")

    def _emit_rev_expr(self, e: Expr, out_fwd: list[str], out_rev: list[str], adj_name: str, rename: dict[str, str] | None = None) -> str:
        if not self._expr_active(e):
            return self.emit_expr_f32(e, rename)
        if isinstance(e, Var):
            out_rev.append(f"a_{e.name} += {adj_name};")
            return e.name
        if isinstance(e, Index):
            arg_strs = [self.emit_expr_f32(a, rename) for a in e.args]
            out_rev.append(f"{self._emit_view_access(e.name, arg_strs, adj=True)} += {adj_name};")
            return self._emit_view_access(e.name, arg_strs, adj=False)
        if isinstance(e, Cast):
            return self._emit_rev_expr(e.expr, out_fwd, out_rev, adj_name, rename)
        if isinstance(e, Unary):
            assert e.op == "-"
            self._tmp_id += 1
            ga = f"_g{self._tmp_id}"
            sub_rev: list[str] = []
            va = self._emit_rev_expr(e.expr, out_fwd, sub_rev, ga, rename)
            v = f"_v{self._tmp_id}"
            out_fwd.append(f"df32 {v} = -{va};")
            out_rev.extend(sub_rev)
            out_rev.append(f"df32 {ga} = -{adj_name};")
            return v
        if isinstance(e, Call):
            fn = e.fn
            if fn in ("sm_add", "sm_sub"):
                a, b = e.args
                a_act, b_act = self._expr_active(a), self._expr_active(b)
                self._tmp_id += 1
                tid = self._tmp_id
                v = f"_v{tid}"
                sub_a, sub_b = [], []
                ga = adj_name
                gb = adj_name if fn == "sm_add" else f"_gb{tid}"
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename) if a_act else self.emit_expr_f32(a, rename)
                vb = self._emit_rev_expr(b, out_fwd, sub_b, gb, rename) if b_act else self.emit_expr_f32(b, rename)
                op_c = "sm_add" if fn == "sm_add" else "sm_sub"
                out_fwd.append(f"df32 {v} = {op_c}({va}, {vb});")
                if b_act:
                    out_rev.extend(sub_b)
                    if fn == "sm_sub": out_rev.append(f"df32 {gb} = -{adj_name};")
                if a_act:
                    out_rev.extend(sub_a)
                return v
            if fn == "sm_mul":
                a, b = e.args
                a_act, b_act = self._expr_active(a), self._expr_active(b)
                self._tmp_id += 1
                tid = self._tmp_id
                v, ga, gb = f"_v{tid}", f"_ga{tid}", f"_gb{tid}"
                sub_a, sub_b = [], []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename) if a_act else self.emit_expr_f32(a, rename)
                vb = self._emit_rev_expr(b, out_fwd, sub_b, gb, rename) if b_act else self.emit_expr_f32(b, rename)
                out_fwd.append(f"df32 {v} = sm_mul({va}, {vb});")
                if b_act:
                    out_rev.extend(sub_b)
                    out_rev.append(f"df32 {gb} = {adj_name} * {va};")
                if a_act:
                    out_rev.extend(sub_a)
                    out_rev.append(f"df32 {ga} = {adj_name} * {vb};")
                return v
            if fn == "sm_div":
                a, b = e.args
                a_act, b_act = self._expr_active(a), self._expr_active(b)
                self._tmp_id += 1
                tid = self._tmp_id
                v, invb, ga, gb = f"_v{tid}", f"_ib{tid}", f"_ga{tid}", f"_gb{tid}"
                sub_a, sub_b = [], []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename) if a_act else self.emit_expr_f32(a, rename)
                vb = self._emit_rev_expr(b, out_fwd, sub_b, gb, rename) if b_act else self.emit_expr_f32(b, rename)
                out_fwd.append(f"df32 {v} = sm_div({va}, {vb});")
                if b_act:
                    out_rev.extend(sub_b)
                    out_rev.append(f"df32 {gb} = sm_div(sm_mul(-{v}, {adj_name}), {vb});")
                if a_act:
                    out_rev.extend(sub_a)
                    out_rev.append(f"df32 {ga} = sm_div({adj_name}, {vb});")
                return v
            if fn == "sm_sqrt":
                a = e.args[0]
                self._tmp_id += 1
                tid = self._tmp_id
                v, ga = f"_v{tid}", f"_ga{tid}"
                sub_a = []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename)
                out_fwd.append(f"df32 {v} = sm_sqrt({va});")
                out_rev.extend(sub_a)
                out_rev.append(f"df32 {ga} = ({v} > 0.0f) ? ({adj_name} * sm_div(df32(0.5f), {v})) : df32(0.0f);")
                return v
            if fn == "sm_exp":
                a = e.args[0]
                self._tmp_id += 1
                tid = self._tmp_id
                v, ga = f"_v{tid}", f"_ga{tid}"
                sub_a = []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename)
                out_fwd.append(f"df32 {v} = sm_exp({va});")
                out_rev.extend(sub_a)
                out_rev.append(f"df32 {ga} = {adj_name} * {v};")
                return v
            if fn == "sm_log":
                a = e.args[0]
                self._tmp_id += 1
                tid = self._tmp_id
                v, ga = f"_v{tid}", f"_ga{tid}"
                sub_a = []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename)
                out_fwd.append(f"df32 {v} = sm_log({va});")
                out_rev.extend(sub_a)
                out_rev.append(f"df32 {ga} = ({va} > 0.0f) ? ({adj_name} * sm_div(df32(1.0f), {va})) : df32(0.0f);")
                return v
            if fn == "sm_abs":
                a = e.args[0]
                self._tmp_id += 1
                tid = self._tmp_id
                v, ga = f"_v{tid}", f"_ga{tid}"
                sub_a = []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename)
                out_fwd.append(f"df32 {v} = sm_abs({va});")
                out_rev.extend(sub_a)
                out_rev.append(f"df32 {ga} = ({va} > 0.0f) ? {adj_name} : (({va} < 0.0f) ? -{adj_name} : df32(0.0f));")
                return v
            if fn == "sm_pow":
                a, b = e.args
                a_act, b_act = self._expr_active(a), self._expr_active(b)
                self._tmp_id += 1
                tid = self._tmp_id
                v, ga, gb = f"_v{tid}", f"_ga{tid}", f"_gb{tid}"
                sub_a, sub_b = [], []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename) if a_act else self.emit_expr_f32(a, rename)
                vb = self._emit_rev_expr(b, out_fwd, sub_b, gb, rename) if b_act else self.emit_expr_f32(b, rename)
                out_fwd.append(f"df32 {v} = sm_pow({va}, {vb});")
                if b_act:
                    out_rev.extend(sub_b)
                    out_rev.append(f"df32 {gb} = ({va} > 0.0f) ? ({adj_name} * sm_mul({v}, sm_log({va}))) : df32(0.0f);")
                if a_act:
                    out_rev.extend(sub_a)
                    out_rev.append(
                        f"df32 {ga} = ({vb} != 0.0f) ? (({va} != 0.0f) ? ({adj_name} * sm_div(sm_mul({vb}, {v}), {va})) "
                        f": (({vb} == 1.0f) ? {adj_name} : df32(0.0f))) : df32(0.0f);"
                    )
                return v
            if fn == "sm_powi":
                a, m_e = e.args
                self._tmp_id += 1
                tid = self._tmp_id
                v, ga = f"_v{tid}", f"_ga{tid}"
                sub_a = []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename)
                vm = self.emit_expr_f32(m_e, rename)
                out_fwd.append(f"df32 {v} = sm_powi({va}, {vm});")
                out_rev.extend(sub_a)
                out_rev.append(f"df32 {ga} = {adj_name} * sm_powi_d({va}, {vm});")
                return v
            if fn == "sm_fpvs":
                a, tbl = e.args
                self._tmp_id += 1
                tid = self._tmp_id
                v, ga = f"_v{tid}", f"_ga{tid}"
                sub_a = []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename)
                vt = self.emit_expr_f32(tbl, rename)
                out_fwd.append(f"df32 {v} = sm_fpvs({va}, {vt});")
                out_rev.extend(sub_a)
                out_rev.append(f"df32 {ga} = {adj_name} * sm_fpvs_d({va}, {vt});")
                return v
            if fn in ("sm_max", "sm_min"):
                a, b = e.args
                a_act, b_act = self._expr_active(a), self._expr_active(b)
                self._tmp_id += 1
                tid = self._tmp_id
                v, tk, ga, gb = f"_v{tid}", f"_tk{tid}", f"_ga{tid}", f"_gb{tid}"
                sub_a, sub_b = [], []
                va = self._emit_rev_expr(a, out_fwd, sub_a, ga, rename) if a_act else self.emit_expr_f32(a, rename)
                vb = self._emit_rev_expr(b, out_fwd, sub_b, gb, rename) if b_act else self.emit_expr_f32(b, rename)
                cmp_op = ">" if fn == "sm_max" else "<"
                out_fwd.append(f"bool {tk} = ({va} {cmp_op} {vb} || {va} != {va});")
                out_fwd.append(f"df32 {v} = {tk} ? {va} : {vb};")
                if b_act:
                    out_rev.extend(sub_b)
                    out_rev.append(f"df32 {gb} = {tk} ? df32(0.0f) : {adj_name};")
                if a_act:
                    out_rev.extend(sub_a)
                    out_rev.append(f"df32 {ga} = {tk} ? {adj_name} : df32(0.0f);")
                return v
        raise ValueError(f"Unsupported active expr in reverse: {e}")

    def _emit_assign_rev_core(self, st: Assign, indent: str, restore_expr: str | None, rename: dict[str, str] | None = None) -> list[str]:
        lines: list[str] = []
        lhs = st.lhs
        nm = lhs.name if isinstance(lhs, (Var, Index)) else ""
        ty = self.var_ty.get(nm, "float")
        lhs_s = self.emit_expr_f32(lhs, rename)

        if nm in self.top_const_floats:
            return []
        if restore_expr is not None:
            lines.append(f"{indent}{lhs_s} = {restore_expr};")
        if ty in ("int", "bool") or nm not in self.active_vars:
            return lines

        adj_l = self._lhs_adj(lhs, rename)
        if not self._expr_active(st.rhs):
            lines.append(f"{indent}{adj_l} = df32(0.0f);")
            return lines

        out_fwd: list[str] = []
        out_rev: list[str] = []
        self._emit_rev_expr(st.rhs, out_fwd, out_rev, "_adj", rename)
        lines.append(f"{indent}{{ df32 _adj = {adj_l}; {adj_l} = df32(0.0f);")
        lines.append(f"{indent}  if (_adj != 0.0f) {{")
        for l in out_fwd:
            lines.append(f"{indent}    {l}")
        for l in reversed(out_rev):
            lines.append(f"{indent}    {l}")
        lines.append(f"{indent}  }}")
        lines.append(f"{indent}}}")
        return lines

    def emit_loopfree_reg_fwd_rev(self, stmts: list[Stmt], indent: str, rename: dict[str, str]) -> list[str]:
        """Emit pure-register forward+reverse for a loop-free statement block (ZERO global HBM stack ops!).
        Also shadows all local scratch float scalars so NVCC keeps them strictly in registers!"""
        decls: list[str] = []
        fwd_lines: list[str] = []
        rev_lines: list[str] = []

        # Collect local scratch float/int/bool vars written inside this block (not in view_map, not read before write)
        use_v, _, may_def = self._stmt_use_def(stmts)
        local_sc_decls: list[str] = []
        for nm in sorted(may_def):
            if nm not in self.view_map and nm not in self.top_const_floats and nm not in rename and nm not in use_v:
                ty = self.var_ty.get(nm)
                if ty == "float":
                    local_sc_decls.append(f"{indent}  df32 {nm} = df32(0.0f), a_{nm} = df32(0.0f);")
                elif ty == "int":
                    local_sc_decls.append(f"{indent}  int {nm} = 0;")
                elif ty == "bool":
                    local_sc_decls.append(f"{indent}  bool {nm} = false;")

        def gen_pair(ss: list[Stmt], ind: str, ren: dict[str, str]) -> tuple[list[str], list[str]]:
            f_out: list[str] = []
            r_list: list[list[str]] = []
            for st in ss:
                if isinstance(st, Assign):
                    nm = st.lhs.name if isinstance(st.lhs, (Var, Index)) else ""
                    ty = self.var_ty.get(nm, "float")
                    lhs_s = self.emit_expr_f32(st.lhs, ren)
                    rhs_s = self.emit_expr_f32(st.rhs, ren)
                    if nm in self.top_const_floats:
                        f_out.append(f"{ind}{lhs_s} = {rhs_s};")
                        continue
                    self._tmp_id += 1
                    sv = f"_sv{self._tmp_id}"
                    init_v = "df32(0.0f)" if ty == "float" else ("0" if ty == "int" else "false")
                    decls.append(f"{indent}  {'df32' if ty == 'float' else ty} {sv} = {init_v};")
                    f_out.append(f"{ind}{sv} = {lhs_s}; {lhs_s} = {rhs_s};")
                    r_list.append(self._emit_assign_rev_core(st, ind, sv, ren))
                elif isinstance(st, ForStmt):
                    assert st.var == "i" and isinstance(st.hi, Var) and st.hi.name == "im"
                    sub_f, sub_r = gen_pair(st.body, ind, dict(ren, i="1"))
                    f_out.extend(sub_f)
                    r_list.append(sub_r)
                elif isinstance(st, IfStmt):
                    self._tmp_id += 1
                    sb = f"_sb{self._tmp_id}"
                    decls.append(f"{indent}  bool {sb} = false;")
                    tf, tr = gen_pair(st.then_body, ind + "  ", ren)
                    ef, er = gen_pair(st.else_body, ind + "  ", ren) if st.else_body else ([], [])
                    f_out.append(f"{ind}{sb} = ({self.emit_expr_f32(st.cond, ren)});")
                    f_out.append(f"{ind}if ({sb}) {{")
                    f_out.extend(tf)
                    if ef:
                        f_out.append(f"{ind}}} else {{")
                        f_out.extend(ef)
                    f_out.append(f"{ind}}}")
                    rb = [f"{ind}if ({sb}) {{"] + tr
                    if er:
                        rb.append(f"{ind}}} else {{")
                        rb.extend(er)
                    rb.append(f"{ind}}}")
                    r_list.append(rb)
                else:
                    raise ValueError(f"Unexpected stmt in loopfree reg block: {st}")
            r_out: list[str] = []
            for blk in reversed(r_list):
                r_out.extend(blk)
            return f_out, r_out

        fwd_lines, rev_lines = gen_pair(stmts, indent + "  ", rename)
        return [f"{indent}{{"] + local_sc_decls + decls + fwd_lines + rev_lines + [f"{indent}}}"]

    def emit_stmt_primal(self, st: Stmt, indent: str, rename: dict[str, str] | None = None) -> list[str]:
        rename = rename or {}
        if isinstance(st, Assign):
            return [f"{indent}{self.emit_expr_f32(st.lhs, rename)} = {self.emit_expr_f32(st.rhs, rename)};"]
        if isinstance(st, IfReturn):
            return [f"{indent}if ({self.emit_expr_f32(st.cond, rename)}) return;"]
        if isinstance(st, ForStmt):
            if st.var == "i" and isinstance(st.hi, Var) and st.hi.name == "im":
                r2 = dict(rename, i="1")
                out: list[str] = []
                for s in st.body:
                    out.extend(self.emit_stmt_primal(s, indent, r2))
                return out
            self._tmp_id += 1
            lv = f"_{st.var}{self._tmp_id}"
            r2 = dict(rename, **{st.var: lv})
            flag = self._monotone_guard_flag(st)
            hdr = f"{indent}for (int {lv} = {self.emit_expr_f32(st.lo, rename)}; {lv} {st.op} {self.emit_expr_f32(st.hi, rename)}; {lv} += {st.step}) {{"
            out = [hdr]
            if flag is not None:
                out.append(f"{indent}  if (!{flag}) break;")
                for s in st.body[0].then_body:
                    out.extend(self.emit_stmt_primal(s, indent + "  ", r2))
            else:
                for s in st.body:
                    out.extend(self.emit_stmt_primal(s, indent + "  ", r2))
            out.append(f"{indent}}}")
            return out
        if isinstance(st, IfStmt):
            out = [f"{indent}if ({self.emit_expr_f32(st.cond, rename)}) {{"]
            for s in st.then_body:
                out.extend(self.emit_stmt_primal(s, indent + "  ", rename))
            if st.else_body:
                out.append(f"{indent}}} else {{")
                for s in st.else_body:
                    out.extend(self.emit_stmt_primal(s, indent + "  ", rename))
            out.append(f"{indent}}}")
            return out
        raise ValueError(f"Unexpected stmt in primal: {st}")

    def emit_stmts_fwd(self, stmts: list[Stmt], indent: str, rename: dict[str, str] | None = None) -> list[str]:
        rename = rename or {}
        out: list[str] = []
        for st in stmts:
            if isinstance(st, Assign):
                nm = st.lhs.name if isinstance(st.lhs, (Var, Index)) else ""
                ty = self.var_ty.get(nm, "float")
                lhs_s = self.emit_expr_f32(st.lhs, rename)
                if nm not in self.top_const_floats:
                    if ty == "float": out.append(f"{indent}stk.push_f({lhs_s});")
                    elif ty == "int": out.append(f"{indent}stk.push_i({lhs_s});")
                    elif ty == "bool": out.append(f"{indent}stk.push_b({lhs_s});")
                out.append(f"{indent}{lhs_s} = {self.emit_expr_f32(st.rhs, rename)};")
            elif isinstance(st, ForStmt):
                if st.is_tke_substep:
                    if self.use_static_views:
                        out.append(
                            f"{indent}{{ SMView<df32> _vtke({self._view_ptr('tke')},1,km,1,1,1,1), _vprod({self._view_ptr('prod')},1,km-1,1,1,1,1), "
                            f"_vele({self._view_ptr('ele')},1,km,1,1,1,1), _vtkmnz({self._view_ptr('tkmnz')},1,km-1,1,1,1,1), _vdiss({self._view_ptr('diss')},1,km-1,1,1,1,1); "
                            f"sm_tke_substep_s2s_fwd(km1, ndt, dt2, ce0, _vtke, _vprod, _vele, _vtkmnz, _vdiss, stk); }}"
                        )
                    else:
                        out.append(f"{indent}sm_tke_substep_s2s_fwd(km1, ndt, dt2, ce0, tke, prod, ele, tkmnz, diss, stk);")
                    continue
                if st.var == "i" and isinstance(st.hi, Var) and st.hi.name == "im":
                    out.extend(self.emit_stmts_fwd(st.body, indent, dict(rename, i="1")))
                    continue
                self._tmp_id += 1
                lv = f"_{st.var}{self._tmp_id}"
                r2 = dict(rename, **{st.var: lv})
                flag = self._monotone_guard_flag(st)
                if flag is not None:
                    out.append(f"{indent}{{ int _mcnt = 0;")
                    out.append(f"{indent}  for (int {lv} = {self.emit_expr_f32(st.lo, rename)}; {lv} {st.op} {self.emit_expr_f32(st.hi, rename)}; {lv} += {st.step}) {{")
                    out.append(f"{indent}    if (!{flag}) break;")
                    out.extend(self.emit_stmts_fwd(st.body[0].then_body, indent + "    ", r2))
                    out.append(f"{indent}    ++_mcnt;")
                    out.append(f"{indent}  }}")
                    out.append(f"{indent}  stk.push_i(_mcnt); }}")
                    continue
                hdr = f"{indent}for (int {lv} = {self.emit_expr_f32(st.lo, rename)}; {lv} {st.op} {self.emit_expr_f32(st.hi, rename)}; {lv} += {st.step}) {{"
                out.append(hdr)
                out.extend(self.emit_stmts_fwd(st.body, indent + "  ", r2))
                out.append(f"{indent}}}")
            elif isinstance(st, IfStmt):
                out.append(f"{indent}{{ bool _c = ({self.emit_expr_f32(st.cond, rename)}); if (_c) {{")
                out.extend(self.emit_stmts_fwd(st.then_body, indent + "  ", rename))
                if st.else_body:
                    out.append(f"{indent}}} else {{")
                    out.extend(self.emit_stmts_fwd(st.else_body, indent + "  ", rename))
                out.append(f"{indent}}} stk.push_b(_c); }}")
            elif isinstance(st, CallStmt):
                out.extend(self._emit_call_fwd(st, indent))
        return out

    def _emit_call_fwd(self, st: CallStmt, indent: str) -> list[str]:
        vp = lambda nm, a=False: self._view_ptr(nm, a)
        va = lambda nm, *args: self._emit_view_access(nm, list(args), False)
        if st.fn == "sm_tridit":
            return [f"{indent}sm_tridi_s2s_fwd(km, 1, 0, {vp('al')}, {vp('ad')}, {vp('au')}, {vp('f1')}, nullptr, {vp('au')}, {vp('f1')}, nullptr, ws, stk);"]
        if st.fn == "sm_tridin":
            return [f"{indent}sm_tridi_s2s_fwd(km, 1, ntrac1, {vp('al')}, {vp('ad')}, {vp('au')}, {vp('f1')}, {vp('f2')}, {vp('au')}, {vp('f1')}, {vp('f2')}, ws, stk);"]
        if st.fn == "sm_tridi2":
            return [f"{indent}sm_tridi_s2s_fwd(km, 1, 1, {vp('al')}, {vp('ad')}, {vp('au')}, {vp('f1')}, {vp('f2')}, {vp('au')}, {vp('f1')}, {vp('f2')}, ws, stk);"]
        if st.fn == "sm_mfpbltq":
            return [
                f"{indent}{{ bool _run_mfp = {va('pcnvflg','1')}; stk.push_b(_run_mfp); if (_run_mfp) {{",
                f"{indent}  stk.push_i({va('kpbl','1')}); stk.push_f({va('hpbl','1')});",
                f"{indent}  for (int _k = 1; _k <= km; ++_k) {{ stk.push_f({va('buou','1','_k')}); stk.push_f({va('xmf','1','_k')}); stk.push_f({va('tcko','1','_k')}); stk.push_f({va('ucko','1','_k')}); stk.push_f({va('vcko','1','_k')}); }}",
                f"{indent}  for (int _k = 1; _k <= km-1; ++_k) stk.push_f({va('xlamue','1','_k')});",
                f"{indent}  for (int _n = 1; _n <= ntrac1; ++_n) for (int _k = 1; _k <= km; ++_k) stk.push_f({va('qcko','1','_k','_n')});",
                f"{indent}  sm_mfpbltq_primal({', '.join(self.emit_expr_f32(a) for a in st.args)});",
                f"{indent}}} }}",
            ]
        if st.fn == "sm_mfscuq":
            return [
                f"{indent}{{ bool _run_mfs = {va('scuflg','1')}; stk.push_b(_run_mfs); if (_run_mfs) {{",
                f"{indent}  stk.push_i({va('mrad','1')});",
                f"{indent}  for (int _k = 1; _k <= km; ++_k) {{ stk.push_f({va('buod','1','_k')}); stk.push_f({va('xmfd','1','_k')}); stk.push_f({va('tcdo','1','_k')}); stk.push_f({va('ucdo','1','_k')}); stk.push_f({va('vcdo','1','_k')}); }}",
                f"{indent}  for (int _k = 1; _k <= km-1; ++_k) stk.push_f({va('xlamde','1','_k')});",
                f"{indent}  for (int _n = 1; _n <= ntrac1; ++_n) for (int _k = 1; _k <= km; ++_k) stk.push_f({va('qcdo','1','_k','_n')});",
                f"{indent}  sm_mfscuq_primal({', '.join(self.emit_expr_f32(a) for a in st.args)});",
                f"{indent}}} }}",
            ]
        raise ValueError(f"Unknown call: {st}")

    def _emit_call_rev(self, st: CallStmt, indent: str) -> list[str]:
        vp = lambda nm, a=False: self._view_ptr(nm, a)
        va = lambda nm, *args: self._emit_view_access(nm, list(args), False)
        if st.fn == "sm_tridit":
            return [f"{indent}sm_tridi_s2s_rev(km, 1, 0, {vp('al')}, {vp('ad')}, {vp('au')}, {vp('f1')}, nullptr, {vp('al',True)}, {vp('ad',True)}, {vp('au',True)}, {vp('f1',True)}, nullptr, ws, stk);"]
        if st.fn == "sm_tridin":
            return [f"{indent}sm_tridi_s2s_rev(km, 1, ntrac1, {vp('al')}, {vp('ad')}, {vp('au')}, {vp('f1')}, {vp('f2')}, {vp('al',True)}, {vp('ad',True)}, {vp('au',True)}, {vp('f1',True)}, {vp('f2',True)}, ws, stk);"]
        if st.fn == "sm_tridi2":
            return [f"{indent}sm_tridi_s2s_rev(km, 1, 1, {vp('al')}, {vp('ad')}, {vp('au')}, {vp('f1')}, {vp('f2')}, {vp('al',True)}, {vp('ad',True)}, {vp('au',True)}, {vp('f1',True)}, {vp('f2',True)}, ws, stk);"]
        if st.fn == "sm_mfpbltq":
            p_args = ", ".join(vp(x) for x in ["pcnvflg","zl","zm","q1","t1","u1","v1","plyr","pix","thlx","thvx","gdx","hpbl","kpbl","vpert","buou","wush","tkemean","vez0fun","xmf","tcko","qcko","ucko","vcko","xlamue"])
            a_args = ", ".join(vp(x, True) for x in ["zl","zm","q1","t1","u1","v1","plyr","pix","thlx","thvx","gdx","hpbl","vpert","buou","wush","tkemean","vez0fun","xmf","tcko","qcko","ucko","vcko","xlamue"])
            return [
                f"{indent}if (stk.pop_b()) {{",
                f"{indent}  for (int _n = ntrac1; _n >= 1; --_n) for (int _k = km; _k >= 1; --_k) {va('qcko','1','_k','_n')} = stk.pop_f();",
                f"{indent}  for (int _k = km-1; _k >= 1; --_k) {va('xlamue','1','_k')} = stk.pop_f();",
                f"{indent}  for (int _k = km; _k >= 1; --_k) {{ {va('vcko','1','_k')} = stk.pop_f(); {va('ucko','1','_k')} = stk.pop_f(); {va('tcko','1','_k')} = stk.pop_f(); {va('xmf','1','_k')} = stk.pop_f(); {va('buou','1','_k')} = stk.pop_f(); }}",
                f"{indent}  {va('hpbl','1')} = stk.pop_f(); {va('kpbl','1')} = stk.pop_i(); {va('pcnvflg','1')} = true;",
                f"{indent}  sm_mfpbltq_fwd_rev(im, im, km, kmpbl, ntcw, ntrac1, dt2, {p_args}, bl_upfr,",
                f"{indent}      {a_args}, ws, aws, stk);",
                f"{indent}}}",
            ]
        if st.fn == "sm_mfscuq":
            p_args = ", ".join(vp(x) for x in ["scuflg","zl","zm","q1","t1","u1","v1","plyr","pix","thlx","thvx","thlvx","gdx","thetae","krad","mrad","radmin","buod","wush","tkemean","vez0fun","xmfd","tcdo","qcdo","ucdo","vcdo","xlamde"])
            a_args = ", ".join(vp(x, True) for x in ["zl","zm","q1","t1","u1","v1","plyr","pix","thlx","thvx","thlvx","gdx","thetae","radmin","buod","wush","tkemean","vez0fun","xmfd","tcdo","qcdo","ucdo","vcdo","xlamde"])
            return [
                f"{indent}if (stk.pop_b()) {{",
                f"{indent}  for (int _n = ntrac1; _n >= 1; --_n) for (int _k = km; _k >= 1; --_k) {va('qcdo','1','_k','_n')} = stk.pop_f();",
                f"{indent}  for (int _k = km-1; _k >= 1; --_k) {va('xlamde','1','_k')} = stk.pop_f();",
                f"{indent}  for (int _k = km; _k >= 1; --_k) {{ {va('vcdo','1','_k')} = stk.pop_f(); {va('ucdo','1','_k')} = stk.pop_f(); {va('tcdo','1','_k')} = stk.pop_f(); {va('xmfd','1','_k')} = stk.pop_f(); {va('buod','1','_k')} = stk.pop_f(); }}",
                f"{indent}  {va('mrad','1')} = stk.pop_i(); {va('scuflg','1')} = true;",
                f"{indent}  sm_mfscuq_fwd_rev(im, im, km, kmscu, ntcw, ntrac1, dt2, {p_args}, bl_dnfr,",
                f"{indent}      {a_args}, ws, aws, stk);",
                f"{indent}}}",
            ]
        raise ValueError(f"Unknown call: {st}")

    def emit_stmts_rev(self, stmts: list[Stmt], indent: str, rename: dict[str, str] | None = None) -> list[str]:
        rename = rename or {}
        out: list[str] = []
        for st in reversed(stmts):
            if isinstance(st, Assign):
                nm = st.lhs.name if isinstance(st.lhs, (Var, Index)) else ""
                ty = self.var_ty.get(nm, "float")
                rest = None if nm in self.top_const_floats else ("stk.pop_f()" if ty == "float" else ("stk.pop_i()" if ty == "int" else "stk.pop_b()"))
                out.extend(self._emit_assign_rev_core(st, indent, rest, rename))
            elif isinstance(st, ForStmt):
                if st.is_tke_substep:
                    if self.use_static_views:
                        out.append(
                            f"{indent}{{ SMView<df32> _vtke({self._view_ptr('tke')},1,km,1,1,1,1), _vprod({self._view_ptr('prod')},1,km-1,1,1,1,1), "
                            f"_vele({self._view_ptr('ele')},1,km,1,1,1,1), _vtkmnz({self._view_ptr('tkmnz')},1,km-1,1,1,1,1), _vdiss({self._view_ptr('diss')},1,km-1,1,1,1,1), "
                            f"_avtke({self._view_ptr('tke',True)},1,km,1,1,1,1), _avprod({self._view_ptr('prod',True)},1,km-1,1,1,1,1), "
                            f"_avele({self._view_ptr('ele',True)},1,km,1,1,1,1), _avtkmnz({self._view_ptr('tkmnz',True)},1,km-1,1,1,1,1), _avdiss({self._view_ptr('diss',True)},1,km-1,1,1,1,1); "
                            f"sm_tke_substep_s2s_rev(km1, ndt, dt2, ce0, _vtke, _vprod, _vele, _vtkmnz, _vdiss, _avtke, _avprod, _avele, _avtkmnz, _avdiss, stk); }}"
                        )
                    else:
                        out.append(f"{indent}sm_tke_substep_s2s_rev(km1, ndt, dt2, ce0, tke, prod, ele, tkmnz, diss, a_tke, a_prod, a_ele, a_tkmnz, a_diss, stk);")
                    continue
                if st.var == "i" and isinstance(st.hi, Var) and st.hi.name == "im":
                    out.extend(self.emit_stmts_rev(st.body, indent, dict(rename, i="1")))
                    continue
                self._tmp_id += 1
                lv = f"_{st.var}{self._tmp_id}"
                r2 = dict(rename, **{st.var: lv})
                flag = self._monotone_guard_flag(st)
                if flag is not None:
                    lo_s = self.emit_expr_f32(st.lo, rename)
                    out.append(f"{indent}{{ int _mcnt = stk.pop_i();")
                    out.append(f"{indent}  for (int _mi = _mcnt - 1; _mi >= 0; --_mi) {{")
                    out.append(f"{indent}    int {lv} = ({lo_s}) + _mi * ({st.step});")
                    out.extend(self.emit_stmts_rev(st.body[0].then_body, indent + "    ", r2))
                    out.append(f"{indent}  }} }}")
                    continue
                if st.step == 1:
                    hdr = f"{indent}for (int {lv} = {self.emit_expr_f32(st.hi, rename)}; {lv} >= {self.emit_expr_f32(st.lo, rename)}; {lv} += -1) {{"
                else:
                    hdr = f"{indent}for (int {lv} = {self.emit_expr_f32(st.hi, rename)}; {lv} <= {self.emit_expr_f32(st.lo, rename)}; {lv} += 1) {{"
                out.append(hdr)
                out.extend(self.emit_stmts_rev(st.body, indent + "  ", r2))
                out.append(f"{indent}}}")
            elif isinstance(st, IfStmt):
                out.append(f"{indent}if (stk.pop_b()) {{")
                out.extend(self.emit_stmts_rev(st.then_body, indent + "  ", rename))
                if st.else_body:
                    out.append(f"{indent}}} else {{")
                    out.extend(self.emit_stmts_rev(st.else_body, indent + "  ", rename))
                out.append(f"{indent}}}")
            elif isinstance(st, CallStmt):
                out.extend(self._emit_call_rev(st, indent))
        return out

    def _emit_shadow_decls(self, stmts: list[Stmt], live_out: set[str], indent: str, with_adj: bool, rename: dict[str, str] | None = None) -> tuple[list[str], list[str]]:
        """Return (shadow_decls, leaked_use_scalars) for local scalars written in stmts."""
        rename = rename or {}
        use_v, _, may_def = self._stmt_use_def(stmts)
        decls: list[str] = []
        leaked: list[str] = []
        for nm in sorted(may_def):
            if nm in self.view_map or nm in self.top_const_floats or nm in rename or nm in live_out:
                continue
            if nm in use_v:
                leaked.append(nm)
                continue
            ty = self.var_ty.get(nm)
            if ty == "float":
                decls.append(f"{indent}df32 {nm} = df32(0.0f){', a_' + nm + ' = df32(0.0f)' if with_adj else ''};")
            elif ty == "int":
                decls.append(f"{indent}int {nm} = 0;")
            elif ty == "bool":
                decls.append(f"{indent}bool {nm} = false;")
        return decls, leaked

    def emit_decls(self, with_adj: bool, indent: str = "    ") -> list[str]:
        lines: list[str] = []
        for cname, cexpr in self.ast.consts:
            lines.append(f"{indent}const df32 {cname} = {self.emit_expr_f32(ExprParser(cexpr).parse())};")
        for ty, name in self.ast.locals_scalar:
            cty = "df32" if ty == "float" else ty
            init = "df32(0.0f)" if ty == "float" else ("0" if ty == "int" else "false")
            lines.append(f"{indent}{cty} {name} = {init};")
            if with_adj and name in self.active_vars:
                lines.append(f"{indent}df32 a_{name} = df32(0.0f);")
        if self.use_static_views:
            for v in self.ast.views:
                if v.is_scalar_im1:
                    lines.append(f"{indent}SMScalar<{'df32' if v.ty == 'float' else v.ty}> {v.name};")
                    if with_adj and v.name in self.active_vars:
                        lines.append(f"{indent}SMScalar<df32> a_{v.name};")
            lines.append(f"{indent}const int _kmn = km * ntrac;")
            lines.append(f"{indent}const int _ws0 = ws.offset;")
            lines.append(f"{indent}const int _ws_loc_n = {self._static_ws_total};")
            lines.append(f"{indent}ws.offset += _ws_loc_n; if (ws.offset > ws.highwater) ws.highwater = ws.offset;")
            lines.append(f"{indent}for (int _z = 0; _z < _ws_loc_n; ++_z) sm_at(ws.base, _ws0 + _z) = df32(0.0f);")
            if with_adj:
                lines.append(f"{indent}const int _aws0 = aws.offset;")
                lines.append(f"{indent}const int _aws_loc_n = {self._static_aws_total};")
                lines.append(f"{indent}aws.offset += _aws_loc_n; if (aws.offset > aws.highwater) aws.highwater = aws.offset;")
                lines.append(f"{indent}for (int _z = 0; _z < _aws_loc_n; ++_z) sm_at(aws.base, _aws0 + _z) = df32(0.0f);")
            return lines
        for v in self.ast.views:
            if v.is_param:
                lines.append(f"{indent}SMView<{'df32' if v.ty == 'float' else v.ty}> {v.name}({v.raw_expr}, {v.dims});")
                if with_adj and v.name in self.active_vars:
                    lines.append(f"{indent}SMView<df32> a_{v.name}(a_{v.raw_expr}, {v.dims});")
            elif v.is_scalar_im1:
                lines.append(f"{indent}SMScalar<{'df32' if v.ty == 'float' else v.ty}> {v.name};")
                if with_adj and v.name in self.active_vars:
                    lines.append(f"{indent}SMScalar<df32> a_{v.name};")
            else:
                lines.append(f"{indent}SMView<{'df32' if v.ty == 'float' else v.ty}> {v.name}(ws.alloc<{'df32' if v.ty == 'float' else v.ty}>({v.alloc_size}), {v.dims});")
                if with_adj and v.name in self.active_vars:
                    lines.append(f"{indent}SMView<df32> a_{v.name}(aws.alloc<df32>({v.alloc_size}), {v.dims});")
        return lines

    def emit_primal_func(self) -> str:
        sig_params = ", ".join(
            f"{('df32' if t == 'double' else ('df32*' if t == 'double*' else t))} {n}"
            for t, n in self.ast.params
        )
        lines = [f"__device__ __noinline__ void {self.ast.name}_primal({sig_params}) {{"]
        if self.ast.name in ("sm_mfpbltq", "sm_mfscuq"):
            lines.append("    if (!sm_at(raw_cnvflg, 0)) return;")
        lines.append("    SMFrame frame(ws);")
        lines.extend(self.emit_decls(with_adj=False))
        for st in self.ast.body:
            lines.extend(self.emit_stmt_primal(st, "    "))
        lines.append("}")
        return "\n".join(lines)

    def emit_fwd_rev_func(self, fn_suffix: str = "_fwd_rev") -> str:
        p_list: list[str] = []
        for t, n in self.ast.params:
            if t == "SMWorkspace&": continue
            nt = "df32" if t == "double" else ("df32*" if t == "double*" else t)
            p_list.append(f"{nt} {n}")
        for t, n in self.ast.params:
            if t == "double*" and n in self.active_param_ptrs:
                p_list.append(f"df32* a_{n}")
        p_list.extend(["SMWorkspace& ws", "SMWorkspace& aws", "S2SStack& stk"])

        qual = "__forceinline__" if self.use_static_views else "__noinline__"
        lines = [f"__device__ {qual} void {self.ast.name}{fn_suffix}({', '.join(p_list)}) {{"]
        if self.ast.name in ("sm_mfpbltq", "sm_mfscuq"):
            lines.append("    if (!sm_at(raw_cnvflg, 0)) return;")
        lines.append("    SMFrame frame(ws);")
        lines.append("    SMFrame aframe(aws);")
        lines.extend(self.emit_decls(with_adj=True))

        stages: list[tuple[list[Stmt], IfReturn | None]] = []
        cur: list[Stmt] = []
        for st in self.ast.body:
            if isinstance(st, IfReturn):
                stages.append((cur, st))
                cur = []
            else:
                cur.append(st)
        stages.append((cur, None))

        va = lambda nm, *args: self._emit_view_access(nm, list(args), False)
        if len(stages) == 1:
            top_stmts = stages[0][0]
            remat_leaked: dict[int, list[str]] = {}
            for idx, st in enumerate(top_stmts):
                if idx in self._remat_indep:
                    live_out = self._remat_indep[idx]
                    s_decls, leaked = self._emit_shadow_decls([st], live_out, "      ", with_adj=False)
                    remat_leaked[idx] = leaked
                    for nm in sorted(live_out | set(leaked)):
                        ty = self.var_ty.get(nm)
                        if ty == "float": lines.append(f"    stk.push_f({nm});")
                        elif ty == "int": lines.append(f"    stk.push_i({nm});")
                        elif ty == "bool": lines.append(f"    stk.push_b({nm});")
                    lines.append("    {")
                    lines.extend(s_decls)
                    lines.extend(self.emit_stmt_primal(st, "      "))
                    lines.append("    }")
                elif idx in self._remat_f2_tracer:
                    live_out = self._remat_f2_tracer[idx]
                    s_decls, leaked = self._emit_shadow_decls([st], live_out, "      ", with_adj=False)
                    remat_leaked[idx] = leaked
                    for nm in sorted(live_out | set(leaked)):
                        ty = self.var_ty.get(nm)
                        if ty == "float": lines.append(f"    stk.push_f({nm});")
                        elif ty == "int": lines.append(f"    stk.push_i({nm});")
                        elif ty == "bool": lines.append(f"    stk.push_b({nm});")
                    lines.append(f"    if (ntrac1 >= 2) {{ for (int _n = 2; _n <= ntrac1; ++_n) for (int _k = 1; _k <= km; ++_k) stk.push_f({va('f2', '1', '_k + (_n - 1) * km')}); }}")
                    lines.append("    {")
                    lines.extend(s_decls)
                    lines.extend(self.emit_stmt_primal(st, "      "))
                    lines.append("    }")
                elif idx in self._remat_rtg_tracer:
                    s_decls, leaked = self._emit_shadow_decls([st], set(), "      ", with_adj=False)
                    remat_leaked[idx] = leaked
                    for nm in sorted(leaked):
                        ty = self.var_ty.get(nm)
                        if ty == "float": lines.append(f"    stk.push_f({nm});")
                        elif ty == "int": lines.append(f"    stk.push_i({nm});")
                        elif ty == "bool": lines.append(f"    stk.push_b({nm});")
                    lines.append("    {")
                    lines.extend(s_decls)
                    lines.extend(self.emit_stmt_primal(st, "      "))
                    lines.append("    }")
                else:
                    lines.extend(self.emit_stmts_fwd([st], "    "))
            lines.append("    // --- REVERSE SWEEP ---")
            for idx in range(len(top_stmts) - 1, -1, -1):
                st = top_stmts[idx]
                if idx in self._remat_indep:
                    assert isinstance(st, ForStmt)
                    self._tmp_id += 1
                    lv1 = f"_{st.var}{self._tmp_id}"
                    r1 = {st.var: lv1}
                    if st.step == 1:
                        hdr = f"    for (int {lv1} = {self.emit_expr_f32(st.hi)}; {lv1} >= {self.emit_expr_f32(st.lo)}; {lv1} += -1) {{"
                    else:
                        hdr = f"    for (int {lv1} = {self.emit_expr_f32(st.hi)}; {lv1} <= {self.emit_expr_f32(st.lo)}; {lv1} += 1) {{"
                    lines.append(hdr)
                    if (len(st.body) == 1 and isinstance(st.body[0], ForStmt)
                            and st.body[0].var != "i" and self._monotone_guard_flag(st.body[0]) is None):
                        st2 = st.body[0]
                        self._tmp_id += 1
                        lv2 = f"_{st2.var}{self._tmp_id}"
                        r2 = dict(r1, **{st2.var: lv2})
                        if st2.step == 1:
                            hdr2 = f"      for (int {lv2} = {self.emit_expr_f32(st2.hi, r1)}; {lv2} >= {self.emit_expr_f32(st2.lo, r1)}; {lv2} += -1) {{"
                        else:
                            hdr2 = f"      for (int {lv2} = {self.emit_expr_f32(st2.hi, r1)}; {lv2} <= {self.emit_expr_f32(st2.lo, r1)}; {lv2} += 1) {{"
                        lines.append(hdr2)
                        if not self._contains_for(st2.body):
                            lines.extend(self.emit_loopfree_reg_fwd_rev(st2.body, "        ", r2))
                        else:
                            sd, _ = self._emit_shadow_decls(st2.body, self._remat_indep[idx], "          ", with_adj=True, rename=r2)
                            lines.append("        {")
                            lines.extend(sd)
                            lines.extend(self.emit_stmts_fwd(st2.body, "          ", r2))
                            lines.extend(self.emit_stmts_rev(st2.body, "          ", r2))
                            lines.append("        }")
                        lines.append("      }")
                    else:
                        if not self._contains_for(st.body):
                            lines.extend(self.emit_loopfree_reg_fwd_rev(st.body, "      ", r1))
                        else:
                            sd, _ = self._emit_shadow_decls(st.body, self._remat_indep[idx], "        ", with_adj=True, rename=r1)
                            lines.append("      {")
                            lines.extend(sd)
                            lines.extend(self.emit_stmts_fwd(st.body, "        ", r1))
                            lines.extend(self.emit_stmts_rev(st.body, "        ", r1))
                            lines.append("      }")
                    lines.append("    }")
                    for nm in reversed(sorted(self._remat_indep[idx] | set(remat_leaked.get(idx, [])))):
                        ty = self.var_ty.get(nm)
                        if ty == "float": lines.append(f"    {nm} = stk.pop_f();")
                        elif ty == "int": lines.append(f"    {nm} = stk.pop_i();")
                        elif ty == "bool": lines.append(f"    {nm} = stk.pop_b();")
                elif idx in self._remat_f2_tracer:
                    assert isinstance(st, IfStmt) and len(st.then_body) == 1 and isinstance(st.then_body[0], ForStmt)
                    fst = st.then_body[0]
                    self._tmp_id += 1
                    lvn = f"_n{self._tmp_id}"
                    rn = {"n": lvn}
                    lines.append("    if (ntrac1 >= 2) {")
                    lines.append(f"      for (int {lvn} = ntrac1; {lvn} >= 2; {lvn} += -1) {{")
                    lines.append(f"        {{ int _is = ({lvn} - 1) * km; for (int _k = km; _k >= 1; --_k) {va('f2', '1', '_k + _is')} = stk.pop_f(); }}")
                    if not self._contains_for(fst.body):
                        lines.extend(self.emit_loopfree_reg_fwd_rev(fst.body, "        ", rn))
                    else:
                        sd, _ = self._emit_shadow_decls(fst.body, self._remat_f2_tracer[idx], "          ", with_adj=True, rename=rn)
                        lines.append("        {")
                        lines.extend(sd)
                        lines.extend(self.emit_stmts_fwd(fst.body, "          ", rn))
                        lines.extend(self.emit_stmts_rev(fst.body, "          ", rn))
                        lines.append("        }")
                    lines.append("      }")
                    lines.append("    }")
                    for nm in reversed(sorted(self._remat_f2_tracer[idx] | set(remat_leaked.get(idx, [])))):
                        ty = self.var_ty.get(nm)
                        if ty == "float": lines.append(f"    {nm} = stk.pop_f();")
                        elif ty == "int": lines.append(f"    {nm} = stk.pop_i();")
                        elif ty == "bool": lines.append(f"    {nm} = stk.pop_b();")
                elif idx in self._remat_rtg_tracer:
                    assert isinstance(st, IfStmt) and len(st.then_body) == 1 and isinstance(st.then_body[0], ForStmt)
                    fst = st.then_body[0]
                    self._tmp_id += 1
                    lvn = f"_n{self._tmp_id}"
                    rn = {"n": lvn}
                    lines.append("    if (ntrac1 >= 2) {")
                    lines.append(f"      for (int {lvn} = ntrac1; {lvn} >= 2; {lvn} += -1) {{")
                    # fst.body is [Assign(is, ...), ForStmt(k=1..km, inner)]
                    assert len(fst.body) == 2 and isinstance(fst.body[0], Assign) and isinstance(fst.body[1], ForStmt)
                    kfst = fst.body[1]
                    self._tmp_id += 1
                    lvk = f"_k{self._tmp_id}"
                    rk = dict(rn, **{kfst.var: lvk})
                    lines.append(f"        int is = {self.emit_expr_f32(fst.body[0].rhs, rn)};")
                    lines.append(f"        for (int {lvk} = {self.emit_expr_f32(kfst.hi, rn)}; {lvk} >= {self.emit_expr_f32(kfst.lo, rn)}; {lvk} += -1) {{")
                    lines.extend(self.emit_loopfree_reg_fwd_rev(kfst.body, "          ", rk))
                    lines.append("        }")
                    lines.append("      }")
                    lines.append("    }")
                    for nm in reversed(sorted(remat_leaked.get(idx, []))):
                        ty = self.var_ty.get(nm)
                        if ty == "float": lines.append(f"    {nm} = stk.pop_f();")
                        elif ty == "int": lines.append(f"    {nm} = stk.pop_i();")
                        elif ty == "bool": lines.append(f"    {nm} = stk.pop_b();")
                else:
                    lines.extend(self.emit_stmts_rev([st], "    "))
        else:
            lines.append("    int _ret_stage = 99;")
            for idx, (st_list, ret_st) in enumerate(stages):
                if idx > 0:
                    lines.append("    if (_ret_stage == 99) {")
                    ind = "      "
                else:
                    ind = "    "
                lines.extend(self.emit_stmts_fwd(st_list, ind))
                if ret_st is not None:
                    lines.append(f"{ind}if ({self.emit_expr_f32(ret_st.cond)}) _ret_stage = {idx};")
                if idx > 0:
                    lines.append("    }")
            lines.append("    // --- REVERSE SWEEP ---")
            for idx in range(len(stages) - 1, -1, -1):
                st_list, _ = stages[idx]
                if idx > 0:
                    lines.append(f"    if (_ret_stage >= {idx}) {{")
                    ind = "      "
                else:
                    ind = "    "
                lines.extend(self.emit_stmts_rev(st_list, ind))
                if idx > 0:
                    lines.append("    }")

        lines.append("}")
        return "\n".join(lines)


def generate_s2s_column_ad(column_source: str) -> str:
    ast_mfp = parse_function(column_source, "sm_mfpbltq")
    ast_mfs = parse_function(column_source, "sm_mfscuq")
    ast_run = parse_function(column_source, "sm_satmedmfvdifq_run")

    mfp_active = {n for t, n in ast_mfp.params if t == "double*"}
    mfs_active = {n for t, n in ast_mfs.params if t == "double*"}
    run_active = {n for t, n in ast_run.params if t == "double*" and n != "raw_dtend"}

    cg_mfp = S2SCodegen(ast_mfp, mfp_active)
    cg_mfs = S2SCodegen(ast_mfs, mfs_active)
    cg_run = S2SCodegen(ast_run, run_active)

    return "\n\n".join([
        cg_mfp.emit_primal_func(),
        cg_mfp.emit_fwd_rev_func("_fwd_rev"),
        cg_mfs.emit_primal_func(),
        cg_mfs.emit_fwd_rev_func("_fwd_rev"),
        cg_run.emit_fwd_rev_func("_s2s_ad"),
    ])
