#!/usr/bin/env python3
"""Mechanical Fortran -> CUDA transcription of the ccpp-physics SAMF convection schemes.

WOOF-ArWen contribution, Apache-2.0.  The Fortran it reads (ufs-community/ccpp-physics, Apache-2.0,
Copyright 2017 NOAA, UCAR/NCAR CU/CIRES) is transcribed statement for statement: one CUDA thread
runs one column with the scheme's own horizontal extent im = 1, so every `do i=1,im` loop runs once
and every column-dimensioned array (first dimension im) is addressed by the thread's column.

Arithmetic follows the UFS build: gfortran -O2 -fdefault-real-8 -fdefault-double-8 (every default
REAL is binary64; conv_wp = kind_phys unless SAMFCNV_32BIT), no FMA contraction on x86-64.  The
translator types every expression the way gfortran does (integer, binary32, binary64), casts where
Fortran converts, expands x**2 and x**3 as gfortran's powi does ((x*x), ((x*x)*x)), and calls the
math library through SAMF_EXP / SAMF_LOG / SAMF_POW so the strict build can bind them to the
glibc-faithful device routines.

Usage: samf_translate.py OUT.cuh --wp {d,f} --defreal {d,f} --prefix NAME SRC.f [SRC2.f90 ...]
Only the subroutines named by --routines are emitted (default: every subroutine except *_init and
progomega_calc, whose CFL sub-stepping couples columns and is refused by the wrapper).
"""
from __future__ import annotations

import argparse
import re
import sys

# ----------------------------------------------------------------------------- source reading

def read_statements(path):
    """Return a list of (lineno, text) logical statements, lower-cased outside strings."""
    raw = open(path, encoding="utf-8", errors="replace").read().split("\n")
    fixed = path.endswith(".f") or path.endswith(".F")
    out = []
    cur = None
    cur_ln = 0

    def strip_comment(s):
        res = []
        q = None
        for ch in s:
            if q:
                res.append(ch)
                if ch == q:
                    q = None
                continue
            if ch in "'\"":
                q = ch
                res.append(ch)
                continue
            if ch == "!":
                break
            res.append(ch)
        return "".join(res)

    if fixed:
        for ln, line in enumerate(raw, 1):
            if not line.strip():
                continue
            if "	" in line[:6]:
                # gfortran tab format: a tab in the label field starts the statement field (a following nonzero
                # digit makes it a continuation line)
                j = line.index("	")
                rest = line[j + 1:]
                if rest[:1] in tuple("123456789"):
                    line = " " * 5 + rest
                else:
                    line = " " * 6 + rest
            line = line.replace("	", " ")
            if line[0] in "cC*!":
                continue
            if line.lstrip().startswith("!"):
                continue
            body = line[:72]
            tail = line[72:].strip()
            if tail and not tail.startswith("!") and tail != "&":
                print(f"note: {path}:{ln}: text past column 72 dropped as gfortran does: {tail!r}", file=sys.stderr)
            if line.startswith("#"):
                continue
            cont = len(body) > 5 and body[5] not in " 0"
            text = strip_comment(body[6:]) if len(body) > 6 else ""
            if cont:
                if cur is None:
                    raise SystemExit(f"{path}:{ln}: continuation without statement")
                cur += " " + text.strip()
            else:
                if cur is not None:
                    out.append((cur_ln, cur))
                cur = text.strip()
                cur_ln = ln
        if cur is not None:
            out.append((cur_ln, cur))
    else:
        pending = ""
        pend_ln = 0
        for ln, line in enumerate(raw, 1):
            s = line.strip()
            if not s or s.startswith("!") or s.startswith("#"):
                continue
            s = strip_comment(s).strip()
            if not s:
                continue
            if pending:
                if s.startswith("&"):
                    s = s[1:]
                s = pending + " " + s
            else:
                pend_ln = ln
            if s.endswith("&"):
                pending = s[:-1]
                continue
            pending = ""
            out.append((pend_ln, s))
    res = []
    for ln, s in out:
        s = s.strip()
        if not s:
            continue
        # lower-case outside quotes
        parts = re.split(r"('[^']*'|\"[^\"]*\")", s)
        s = "".join(p if (p.startswith("'") or p.startswith('"')) else p.lower() for p in parts)
        # split on ';' outside quotes (rare)
        res.append((ln, s))
    return res

# ----------------------------------------------------------------------------- tokens / AST

TOK = re.compile(r"""
    (?P<ws>\s+)
  | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?(?:_[a-z_][a-z0-9_]*)?)
  | (?P<dotop>\.(?:and|or|not|eqv|neqv|true|false|gt|ge|lt|le|eq|ne)\.)
  | (?P<op>\*\*|==|/=|<=|>=|=>|[-+*/(),:<>=%])
  | (?P<name>[a-z_][a-z0-9_]*)
  | (?P<str>'[^']*'|"[^"]*")
""", re.X)

def tokenize(s):
    toks = []
    pos = 0
    while pos < len(s):
        m = TOK.match(s, pos)
        if not m:
            raise SyntaxError(f"cannot tokenize at {s[pos:pos+30]!r} in {s!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        val = m.group(kind)
        if kind == "num":
            # a number immediately followed by a dot-operator like 1.and. is not used in this code
            pass
        toks.append((kind, val))
    return toks

class P:
    def __init__(self, toks):
        self.t = toks
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def eat(self, val=None):
        tok = self.peek()
        if val is not None and tok[1] != val:
            raise SyntaxError(f"expected {val!r} got {tok!r}")
        self.i += 1
        return tok

    def done(self):
        return self.i >= len(self.t)

    # precedence: eqv < or < and < not < rel < add < unary < mul < pow
    def expr(self):
        return self.eqv()

    def eqv(self):
        a = self.lor()
        while self.peek()[1] in (".eqv.", ".neqv."):
            op = self.eat()[1]
            b = self.lor()
            a = ("bin", op, a, b)
        return a

    def lor(self):
        a = self.land()
        while self.peek()[1] == ".or.":
            self.eat()
            a = ("bin", ".or.", a, self.land())
        return a

    def land(self):
        a = self.lnot()
        while self.peek()[1] == ".and.":
            self.eat()
            a = ("bin", ".and.", a, self.lnot())
        return a

    def lnot(self):
        if self.peek()[1] == ".not.":
            self.eat()
            return ("un", ".not.", self.lnot())
        return self.rel()

    RELMAP = {".gt.": ">", ".ge.": ">=", ".lt.": "<", ".le.": "<=", ".eq.": "==", ".ne.": "/=",
              ">": ">", ">=": ">=", "<": "<", "<=": "<=", "==": "==", "/=": "/="}

    def rel(self):
        a = self.add()
        if self.peek()[1] in self.RELMAP:
            op = self.RELMAP[self.eat()[1]]
            b = self.add()
            a = ("bin", op, a, b)
        return a

    def add(self):
        if self.peek()[1] in ("+", "-"):
            op = self.eat()[1]
            x = self.mul()
            a = ("un", op, x)
        else:
            a = self.mul()
        while self.peek()[1] in ("+", "-"):
            op = self.eat()[1]
            a = ("bin", op, a, self.mul())
        return a

    def mul(self):
        a = self.pw()
        while self.peek()[1] in ("*", "/"):
            op = self.eat()[1]
            a = ("bin", op, a, self.pw())
        return a

    def pw(self):
        a = self.prim()
        if self.peek()[1] == "**":
            self.eat()
            # right assoc; exponent may carry a unary sign
            if self.peek()[1] in ("+", "-"):
                op = self.eat()[1]
                b = ("un", op, self.pw())
            else:
                b = self.pw()
            a = ("bin", "**", a, b)
        return a

    def prim(self):
        kind, val = self.peek()
        if kind == "num":
            self.eat()
            return ("num", val)
        if kind == "dotop" and val in (".true.", ".false."):
            self.eat()
            return ("lit", val)
        if kind == "op" and val == "(":
            self.eat()
            e = self.expr()
            self.eat(")")
            return ("paren", e)
        if kind == "name":
            self.eat()
            if self.peek()[1] == "(":
                self.eat()
                args = []
                if self.peek()[1] != ")":
                    while True:
                        args.append(self.arg())
                        if self.peek()[1] == ",":
                            self.eat()
                            continue
                        break
                self.eat(")")
                return ("call", val, args)
            return ("var", val)
        if kind == "str":
            self.eat()
            return ("str", val)
        raise SyntaxError(f"unexpected {self.peek()} in {self.t}")

    def arg(self):
        # section ':' or keyword arg name=expr or expr
        if self.peek()[1] == ":":
            self.eat()
            if self.peek()[1] in (",", ")"):
                return ("sect", None, None)
            hi = self.expr()
            return ("sect", None, hi)
        if self.peek()[0] == "name" and self.peek(1)[1] == "=":
            name = self.eat()[1]
            self.eat("=")
            return ("kw", name, self.expr())
        e = self.expr()
        if self.peek()[1] == ":":
            self.eat()
            if self.peek()[1] in (",", ")"):
                return ("sect", e, None)
            return ("sect", e, self.expr())
        return e

def parse_expr(s):
    p = P(tokenize(s))
    e = p.expr()
    if not p.done():
        raise SyntaxError(f"trailing tokens {p.t[p.i:]} in {s!r}")
    return e

# ----------------------------------------------------------------------------- symbols

class Sym:
    def __init__(self, name):
        self.name = name
        self.type = None        # 'i','l','r'
        self.kind = None        # for 'r': 'kp','wp','def','sp','dp'
        self.dims = None        # None scalar; list of (lo, hi) expr strings or (None,None) assumed
        self.dummy = False
        self.intent = None
        self.optional = False
        self.param = None       # parameter value expression (AST)
        self.char = False

def split_top(s, sep=","):
    out, depth, cur, q = [], 0, [], None
    for ch in s:
        if q:
            cur.append(ch)
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [x.strip() for x in out]

DECL_RE = re.compile(r"^(integer|real|logical|character|double\s+precision)\b(.*)$")

class Routine:
    def __init__(self, name, args):
        self.name = name
        self.args = args
        self.syms = {}
        self.body = []      # list of (ln, stmt)
        self.is_function = False
        self.result = None

    def sym(self, n):
        if n not in self.syms:
            self.syms[n] = Sym(n)
        return self.syms[n]

def parse_routines(stmts):
    routines = []
    cur = None
    in_body = False
    for ln, s in stmts:
        m = re.match(r"^subroutine\s+([a-z0-9_]+)\s*\((.*)\)\s*$", s)
        if m:
            cur = Routine(m.group(1), [a.strip() for a in m.group(2).split(",") if a.strip()])
            for a in cur.args:
                cur.sym(a).dummy = True
            routines.append(cur)
            in_body = False
            continue
        if re.match(r"^end\s*subroutine", s) or (cur is not None and s == "end"):
            cur = None
            continue
        m = re.match(r"^(?:real(?:\([^)]*\))?\s+|integer\s+|logical\s+)?function\s+([a-z0-9_]+)\s*\((.*)\)(?:\s*result\s*\(([a-z0-9_]+)\))?", s)
        if m:
            cur = Routine(m.group(1), [a.strip() for a in m.group(2).split(",") if a.strip()])
            cur.is_function = True
            cur.result = m.group(3) or m.group(1)
            for a in cur.args:
                cur.sym(a).dummy = True
            routines.append(cur)
            in_body = False
            continue
        if re.match(r"^end\s*function", s):
            cur = None
            continue
        if cur is None:
            continue
        if s.startswith("use ") or s == "implicit none" or s.startswith("implicit "):
            continue
        dm = DECL_RE.match(s)
        if dm and not in_body:
            parse_decl(cur, s)
            continue
        if s.startswith("parameter") and re.match(r"^parameter\s*\(", s):
            inner = s[s.index("(") + 1: s.rindex(")")]
            for item in split_top(inner):
                n, v = item.split("=", 1)
                sy = cur.sym(n.strip())
                sy.param = parse_expr(v.strip())
            continue
        if s.startswith("save") or s.startswith("data "):
            raise SystemExit(f"line {ln}: unsupported {s}")
        in_body = True
        cur.body.append((ln, s))
    return routines

def parse_decl(r, s):
    # type spec
    m = re.match(r"^(integer|real|logical|character|double\s+precision)\s*(\([^)]*\))?\s*(.*)$", s)
    tname, tparen, rest = m.group(1), m.group(2), m.group(3)
    attrs = []
    if "::" in rest:
        head, ents = rest.split("::", 1)
        attrs = [a.strip() for a in split_top(head.lstrip(","))]
        attrs = [a for a in attrs if a]
    else:
        ents = rest.lstrip(",")
    kind = None
    if tname == "real":
        if tparen:
            kv = tparen[1:-1].replace(" ", "")
            kv = kv.split("=")[-1]
            kind = {"kind_phys": "kp", "conv_wp": "wp", "kind_dbl_prec": "dp", "kind_sngl_prec": "sp",
                    "r8": "dp", "r4": "sp", "8": "dp", "4": "sp"}.get(kv)
            if kind is None:
                raise SystemExit(f"unknown real kind {kv} in {s}")
        else:
            kind = "def"
    elif tname.startswith("double"):
        tname, kind = "real", "dp"
    dims_attr = None
    intent = None
    optional = False
    param = False
    for a in attrs:
        if a.startswith("dimension"):
            dims_attr = a[a.index("(") + 1: a.rindex(")")]
        elif a.startswith("intent"):
            intent = a[a.index("(") + 1: a.rindex(")")].strip()
        elif a == "optional":
            optional = True
        elif a == "parameter":
            param = True
        elif a in ("public", "private", "save", "target", "pointer", "allocatable"):
            if a in ("allocatable", "pointer"):
                raise SystemExit(f"unsupported attribute {a} in {s}")
        else:
            raise SystemExit(f"unknown attribute {a} in {s}")
    for ent in split_top(ents):
        if not ent:
            continue
        val = None
        if "=" in ent and not ent.startswith("("):
            ent, val = ent.split("=", 1)
            ent = ent.strip()
        mm = re.match(r"^([a-z0-9_]+)\s*(?:\((.*)\))?\s*(?:\*\s*\(?[*0-9a-z_]+\)?)?$", ent.strip())
        if not mm:
            raise SystemExit(f"cannot parse entity {ent!r} in {s}")
        n = mm.group(1)
        sy = r.sym(n)
        sy.type = {"integer": "i", "real": "r", "logical": "l", "character": "c"}[tname]
        sy.kind = kind
        sy.char = tname == "character"
        if intent:
            sy.intent = intent
        if optional:
            sy.optional = True
        dimstr = mm.group(2) or dims_attr
        if dimstr is not None:
            dims = []
            for d in split_top(dimstr):
                if d == ":":
                    dims.append((None, None))
                elif ":" in d:
                    lo, hi = d.split(":", 1)
                    dims.append((lo.strip(), hi.strip()))
                else:
                    dims.append(("1", d.strip()))
            sy.dims = dims
        if param and val is not None:
            sy.param = parse_expr(val.strip())

# ----------------------------------------------------------------------------- emission

RANK = {"i": 0, "f": 1, "d": 2}

class Emitter:
    def __init__(self, routine, cfg, routines):
        self.r = routine
        self.cfg = cfg
        self.routines = {x.name: x for x in routines}
        self.lines = []
        self.ind = 1
        self.tmp = 0
        self.loops = []
        self.params = []
        self.locals = []
        self.ifs = []
        self.callargs = set()
        for _ln, _s in routine.body:
            _m = re.match(r"^(?:if\s*\(.*\)\s*)?call\s+[a-z0-9_]+\s*\((.*)\)$", _s)
            if _m:
                for _a in split_top(_m.group(1)):
                    self.callargs.add(_a.strip())

    # --- types
    def rt(self, kind):
        if kind in ("kp", "dp"):
            return "d"
        if kind == "sp":
            return "f"
        if kind == "wp":
            return self.cfg.wp
        if kind == "def":
            return self.cfg.defreal
        raise ValueError(kind)

    def ctype(self, t):
        return {"i": "int", "l": "bool", "f": "float", "d": "double"}[t]

    def symtype(self, sy):
        if sy.type == "r":
            return self.rt(sy.kind)
        if sy.type == "i":
            return "i"
        if sy.type == "l":
            return "l"
        raise ValueError(f"symbol {sy.name} type {sy.type}")

    def is_col_array(self, sy):
        if sy.dims is None:
            return False
        if sy.name in self.cfg.noncol:
            return False
        if sy.dims[0] == (None, None):
            return True
        return sy.dims[0][1] == "im"

    # --- expressions: returns (code, type)
    def cast(self, code, frm, to):
        if frm == to:
            return code
        if to == "l" or frm == "l":
            raise TypeError(f"logical cast {code} {frm}->{to}")
        if to == "i":
            return f"((int)({code}))"
        return f"(({self.ctype(to)})({code}))"

    def num(self, v):
        m = re.match(r"^([0-9.]+)(?:([eEdD])([+-]?\d+))?(?:_([a-z_0-9]+))?$", v)
        mant, el, ex, kind = m.group(1), m.group(2), m.group(3), m.group(4)
        isreal = "." in mant or el is not None
        if not isreal:
            if kind:
                raise SyntaxError(v)
            return (mant, "i")
        if kind:
            t = self.rt({"kind_phys": "kp", "conv_wp": "wp", "r8": "dp", "r4": "sp", "kind_dbl_prec": "dp",
                         "krealfp": "kp", "kp": "kp", "dp": "dp", "sp": "sp"}[kind])
        elif el and el in "dD":
            t = "d"
        else:
            t = self.cfg.defreal
        txt = mant
        if txt.startswith("."):
            txt = "0" + txt
        if txt.endswith("."):
            txt = txt + "0"
        if "." not in txt:
            txt = txt + ".0"
        if ex is not None:
            txt += "e" + ex
        if t == "f":
            txt += "f"
        return (txt, t)

    def reg1(self, sy):
        """A local rank-1 column array never passed to a call: one register per thread."""
        return (not sy.dummy and sy.dims is not None and len(sy.dims) == 1 and self.is_col_array(sy)
                and sy.name not in self.callargs)

    def index_of(self, sy, idx_codes, nm):
        """Linear index into array sy from Fortran subscript codes (ints)."""
        if self.reg1(sy):
            return "0"
        dims = sy.dims
        if len(idx_codes) != len(dims):
            raise SyntaxError(f"rank mismatch {sy.name} {idx_codes}")
        col = self.is_col_array(sy)
        start = 1 if col else 0
        lin = None
        ext_prod = None
        for j in range(start, len(dims)):
            d, code = dims[j], idx_codes[j]
            lo = self.dimlo(sy, d)
            off = f"(({code})-({lo}))"
            term = off if ext_prod is None else f"{off}*({ext_prod})"
            lin = term if lin is None else f"{lin}+{term}"
            ext = self.dimext(sy, j, d)
            ext_prod = ext if ext_prod is None else f"({ext_prod})*({ext})"
        if not col:
            return lin
        cs, cc = ("NC", "c") if self.storage(sy) == "ptr" else ("NT", "ct")
        if lin is None:
            return cc
        return f"({lin})*{cs}+{cc}"

    def dimlo(self, sy, d):
        if d == (None, None):
            return "1"
        return self.expr(parse_expr(d[0]))[0]

    def dimext(self, sy, j, d):
        if d == (None, None):
            return f"{sy.name}__e{j+1}"
        lo = self.expr(parse_expr(d[0]))[0]
        hi = self.expr(parse_expr(d[1]))[0]
        return f"(({hi})-({lo})+1)"

    def storage(self, sy):
        if sy.dummy:
            return "ptr" if self.r.name == self.cfg.top else "ws"
        if sy.dims is not None:
            return "ws"
        return "reg"

    def expr(self, e):
        k = e[0]
        if k == "num":
            return self.num(e[1])
        if k == "lit":
            return ("true" if e[1] == ".true." else "false", "l")
        if k == "paren":
            c, t = self.expr(e[1])
            return (f"({c})", t)
        if k == "var":
            n = e[1]
            sy = self.r.syms.get(n)
            if sy is None:
                raise NameError(f"{self.r.name}: unknown variable {n}")
            if sy.dims is not None:
                raise SyntaxError(f"whole array {n} in scalar context")
            t = self.symtype(sy)
            return (self.vname(n), t)
        if k == "un":
            op = e[1]
            c, t = self.expr(e[2])
            if op == ".not.":
                return (f"(!{c})", "l")
            return (f"({op}{c})", t)
        if k == "bin":
            return self.binop(e)
        if k == "call":
            return self.call(e)
        raise SyntaxError(f"bad expr {e}")

    def vname(self, n):
        sy = self.r.syms[n]
        if sy.dummy and sy.dims is None and sy.intent in ("out", "inout") and not self.r.is_function:
            return f"(*{n})" if self.cfg.scalar_out_ptr else n
        return n

    def binop(self, e):
        op, a, b = e[1], e[2], e[3]
        if op in (".and.", ".or.", ".eqv.", ".neqv."):
            ca, ta = self.expr(a)
            cb, tb = self.expr(b)
            cop = {".and.": "&&", ".or.": "||", ".eqv.": "==", ".neqv.": "!="}[op]
            return (f"({ca} {cop} {cb})", "l")
        if op == "**":
            ca, ta = self.expr(a)
            if b[0] == "num" and re.match(r"^\d+$", b[1]):
                n = int(b[1])
                if n == 2:
                    return (f"(({ca})*({ca}))", ta)
                if n == 3:
                    return (f"((({ca})*({ca}))*({ca}))", ta)
                raise SyntaxError(f"integer power {n}")
            cb, tb = self.expr(b)
            t = ta if RANK[ta] >= RANK[tb] else tb
            if t == "i":
                raise SyntaxError("int**int")
            fn = "SAMF_POWF" if t == "f" else "SAMF_POW"
            return (f"{fn}({self.cast(ca, ta, t)}, {self.cast(cb, tb, t)})", t)
        ca, ta = self.expr(a)
        cb, tb = self.expr(b)
        if op in (">", ">=", "<", "<=", "==", "/="):
            t = ta if RANK.get(ta, 0) >= RANK.get(tb, 0) else tb
            cop = "!=" if op == "/=" else op
            return (f"({self.cast(ca, ta, t)} {cop} {self.cast(cb, tb, t)})", "l")
        t = ta if RANK[ta] >= RANK[tb] else tb
        if op == "/" and t == "f" and self.is_constant(b):
            # A binary32 division by a compile-time constant.  Under -ftz=true (CuPy appends it to every
            # RawModule) NVVM compiles a plain x / C for compute_100 and compute_120 as x * RN(1/C), which
            # is not the quotient the Fortran computes; __fdiv_rn is never rewritten, on any card family.
            return (f"__fdiv_rn({self.cast(ca, ta, t)}, {self.cast(cb, tb, t)})", t)
        return (f"({self.cast(ca, ta, t)} {op} {self.cast(cb, tb, t)})", t)

    def is_constant(self, e):
        """A compile-time constant: numbers and scalar parameters under arithmetic, signs and parentheses."""
        k = e[0]
        if k == "num":
            return True
        if k == "paren":
            return self.is_constant(e[1])
        if k == "un":
            return e[1] in ("-", "+") and self.is_constant(e[2])
        if k == "var":
            sy = self.r.syms.get(e[1])
            return sy is not None and sy.param is not None and sy.dims is None
        if k == "bin":
            return e[1] in ("+", "-", "*", "/", "**") and self.is_constant(e[2]) and self.is_constant(e[3])
        return False

    def kind_arg(self, args):
        pos = [a for a in args if a[0] != "kw"]
        kws = {a[1]: a[2] for a in args if a[0] == "kw"}
        kind = kws.get("kind")
        if kind is None and len(pos) > 1:
            kind = pos[1]
        if kind is None:
            return pos[0], None
        kn = kind[1]
        return pos[0], {"kind_phys": "kp", "conv_wp": "wp", "kind_dbl_prec": "dp", "kind_sngl_prec": "sp",
                        "r8": "dp", "r4": "sp", "krealfp": "kp"}[kn]

    def call(self, e):
        n, args = e[1], e[2]
        sy = self.r.syms.get(n)
        if sy is not None and sy.dims is not None:
            # array element
            codes = []
            for a in args:
                if a[0] == "sect":
                    raise SyntaxError(f"section of {n} in scalar context")
                c, t = self.expr(a)
                if t != "i":
                    raise TypeError(f"non-integer subscript {c} of {n}")
                codes.append(c)
            idx = self.index_of(sy, codes, n)
            return (f"{n}[{idx}]", self.symtype(sy))
        # intrinsics
        if n in ("real", "float", "dble", "sngl"):
            if n == "real":
                x, kind = self.kind_arg(args)
                t = self.rt(kind) if kind else self.cfg.defreal
            elif n == "float":
                x, t = args[0], self.cfg.defreal
            elif n == "dble":
                x, t = args[0], "d"
            else:
                x, t = args[0], "f"
            c, tc = self.expr(x)
            return (self.cast(c, tc, t), t)
        if n == "int":
            c, tc = self.expr(args[0])
            return (f"((int)({c}))", "i")
        if n == "nint":
            c, tc = self.expr(args[0])
            fn = "roundf" if tc == "f" else "round"
            return (f"((int){fn}({c}))", "i")
        if n in ("max", "min"):
            cs = [self.expr(a) for a in args]
            t = max((tt for _, tt in cs), key=lambda x: RANK[x])
            fn = {("max", "i"): "samf_imax", ("min", "i"): "samf_imin", ("max", "f"): "samf_fmaxf",
                  ("min", "f"): "samf_fminf", ("max", "d"): "samf_fmax", ("min", "d"): "samf_fmin"}[(n, t)]
            acc = self.cast(cs[0][0], cs[0][1], t)
            for c, tc in cs[1:]:
                acc = f"{fn}({acc}, {self.cast(c, tc, t)})"
            return (acc, t)
        if n == "abs":
            c, t = self.expr(args[0])
            fn = {"i": "abs", "f": "fabsf", "d": "fabs"}[t]
            return (f"{fn}({c})", t)
        if n in ("sqrt", "exp", "log"):
            c, t = self.expr(args[0])
            if t == "i":
                raise TypeError(n)
            fn = {"sqrt": "SAMF_SQRT", "exp": "SAMF_EXP", "log": "SAMF_LOG"}[n] + ("F" if t == "f" else "")
            return (f"{fn}({c})", t)
        if n == "sign":
            ca, ta = self.expr(args[0])
            cb, tb = self.expr(args[1])
            if ta == "i":
                return (f"(({cb}) >= 0 ? abs({ca}) : -abs({ca}))", "i")
            fn = "copysignf" if ta == "f" else "copysign"
            return (f"{fn}({ca}, {self.cast(cb, tb, ta)})", ta)
        if n == "mod":
            ca, ta = self.expr(args[0])
            cb, tb = self.expr(args[1])
            if ta == "i" and tb == "i":
                return (f"(({ca}) % ({cb}))", "i")
            raise TypeError("real mod")
        if n == "present":
            v = args[0]
            return (f"({v[1]} != nullptr)", "l")
        if n == "fpvs":
            c, t = self.expr(args[0])
            return (f"samf_fpvs({self.cast(c, t, 'd')}, fpvs_tb)", "d")
        if n == "minval" or n == "maxval":
            return self.hoist_reduce(n, args[0])
        if n in self.routines and self.routines[n].is_function:
            callee = self.routines[n]
            codes = []
            for a, pn in zip(args, callee.args):
                ps = callee.syms[pn]
                if ps.dims is not None:
                    codes.append(a[1])
                else:
                    c, t = self.expr(a)
                    codes.append(self.cast(c, t, self.symtype(ps)))
            rs = callee.syms[callee.result]
            return (f"{n}({', '.join(codes)})", self.symtype(rs))
        raise NameError(f"{self.r.name}: unknown function {n}")

    def hoist_reduce(self, n, a):
        # minval(x(i,:)) over the second dimension only
        if a[0] != "call":
            raise SyntaxError("reduce")
        arr = self.r.syms[a[1]]
        sub = a[2]
        if len(sub) != 2 or sub[1] != ("sect", None, None):
            raise SyntaxError(f"unsupported reduction {a}")
        t = self.symtype(arr)
        self.tmp += 1
        v = f"__red{self.tmp}"
        kv = f"__rk{self.tmp}"
        ext = self.dimext(arr, 1, arr.dims[1])
        lo = self.dimlo(arr, arr.dims[1])
        cmp_ = "<" if n == "minval" else ">"
        ic, _ = self.expr(sub[0])
        el = f"{arr.name}[{self.index_of(arr, [ic, kv], arr.name)}]"
        init = "__longlong_as_double(0x7ff0000000000000LL)" if n == "minval" else "__longlong_as_double((long long)0xfff0000000000000ULL)"
        if t == "f":
            init = f"(float)({init})"
        self.pre.append(f"{self.ctype(t)} {v} = {init};")
        self.pre.append(f"for (int {kv} = {lo}; {kv} <= ({lo})+({ext})-1; ++{kv}) {{ if ({el} {cmp_} {v}) {v} = {el}; }}")
        return (v, t)

    # --- statements
    def emit(self, s):
        self.lines.append("    " * self.ind + s)

    def stmt(self, ln, s):
        self.pre = []
        out = self._stmt(ln, s)
        for p in self.pre:
            self.emit(p)
        for o in out:
            if o == "__INDENT__":
                self.ind += 1
            elif o == "__DEDENT__":
                self.ind -= 1
            else:
                self.emit(o)

    def _stmt(self, ln, s):
        tag = f"  /* L{ln} */" if self.cfg.lines else ""
        if re.match(r"^if\s*\(", s):
            cond, rest = self.split_paren(s[2:].lstrip())
            if rest.strip() == "then":
                c, t = self.expr(parse_expr(cond))
                self.ifs.append(0)
                return [f"if ({c}) {{{tag}", "__INDENT__"]
            c, t = self.expr(parse_expr(cond))
            inner = []
            saved_pre = self.pre
            self.pre = []
            body = self._stmt(ln, rest.strip())
            pre_inner = self.pre
            self.pre = saved_pre
            return [f"if ({c}) {{{tag}", "__INDENT__"] + pre_inner + body + ["__DEDENT__", "}"]
        m = re.match(r"^else\s*if\s*\((.*)\)\s*then$", s)
        if m:
            cond, rest = self.split_paren(s[s.index("("):])
            c, t = self.expr(parse_expr(cond))
            if self.pre:
                # a hoisted reduction must run in the else branch, before its test
                pre, self.pre = self.pre, []
                self.ifs[-1] += 1
                return ["__DEDENT__", "} else {", "__INDENT__"] + pre + [f"if ({c}) {{{tag}", "__INDENT__"]
            return ["__DEDENT__", f"}} else if ({c}) {{{tag}", "__INDENT__"]
        if s == "else":
            return ["__DEDENT__", "} else {", "__INDENT__"]
        if re.match(r"^end\s*if$", s):
            extra = self.ifs.pop()
            out = ["__DEDENT__", "}"]
            for _ in range(extra):
                out += ["__DEDENT__", "}"]
            return out
        m = re.match(r"^do\s+while\s*\((.*)\)$", s)
        if m:
            c, t = self.expr(parse_expr(m.group(1)))
            self.loops.append("}")
            return [f"while ({c}) {{{tag}", "__INDENT__"]
        m = re.match(r"^do\s+([a-z0-9_]+)\s*=\s*(.*)$", s)
        if m:
            v = m.group(1)
            parts = split_top(m.group(2))
            lo = self.cast(*self.expr(parse_expr(parts[0])), "i")
            hi = self.cast(*self.expr(parse_expr(parts[1])), "i")
            step = 1
            if len(parts) > 2:
                st = parts[2].replace(" ", "")
                step = int(st)
            self.tmp += 1
            h = f"__hi{self.tmp}"
            vv = self.vname(v)
            self.loops.append("} }")
            if step > 0:
                return [f"{{ const int {h} = {hi}; for ({vv} = {lo}; {vv} <= {h}; {vv} += {step}) {{{tag}", "__INDENT__"]
            return [f"{{ const int {h} = {hi}; for ({vv} = {lo}; {vv} >= {h}; {vv} += ({step})) {{{tag}", "__INDENT__"]
        if re.match(r"^end\s*do$", s):
            return ["__DEDENT__", self.loops.pop()]
        if s == "return":
            return ["return;"]
        if s == "cycle":
            return ["continue;"]
        if s == "exit":
            return ["break;"]
        if s.startswith("write") or s.startswith("print"):
            return []
        m = re.match(r"^select\s+case\s*\((.*)\)$", s)
        if m:
            raise SyntaxError("select case")
        m = re.match(r"^call\s+([a-z0-9_]+)\s*\((.*)\)$", s)
        if m:
            return self.call_stmt(m.group(1), m.group(2), tag)
        # assignment
        lhs, rhs = self.split_assign(s)
        return self.assign(lhs, rhs, tag)

    def split_paren(self, s):
        assert s[0] == "("
        depth = 0
        for j, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return s[1:j], s[j + 1:]
        raise SyntaxError(s)

    def split_assign(self, s):
        depth = 0
        for j, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "=" and depth == 0 and s[j + 1:j + 2] != "=" and s[j - 1] not in "<>/=":
                return s[:j].strip(), s[j + 1:].strip()
        raise SyntaxError(f"not an assignment: {s}")

    def assign(self, lhs, rhs, tag):
        le = parse_expr(lhs)
        name = le[1]
        sy = self.r.syms.get(name)
        if sy is None:
            raise NameError(f"{self.r.name}: assignment to unknown {name}")
        if sy.char:
            return []
        if name in ("errflg",):
            return []
        # array assignment?
        whole = (le[0] == "var" and sy.dims is not None) or (
            le[0] == "call" and any(a[0] == "sect" for a in le[2]))
        if whole:
            return self.array_assign(le, sy, parse_expr(rhs), tag)
        lc, lt = self.expr(le)
        rc, rt_ = self.expr(parse_expr(rhs))
        if lt == "l":
            return [f"{lc} = {rc};{tag}"]
        return [f"{lc} = {self.cast(rc, rt_, lt)};{tag}"]

    def array_assign(self, le, sy, re_, tag):
        # loops over the free dimensions of the lhs; bare arrays and ':' sections on the rhs take the same indices
        dims = sy.dims
        if le[0] == "var":
            subs = [("sect", None, None)] * len(dims)
        else:
            subs = le[2]
        loopvars = []
        idx = []
        out = []
        for j, (d, a) in enumerate(zip(dims, subs)):
            if a[0] == "sect":
                self.tmp += 1
                v = f"__a{self.tmp}"
                lo = self.dimlo(sy, d)
                ext = self.dimext(sy, j, d)
                if j == 0 and self.is_col_array(sy):
                    loopvars.append((v, "1", "1"))   # im = 1
                else:
                    loopvars.append((v, lo, f"({lo})+({ext})-1"))
                idx.append(("v", v, j))
            else:
                c, t = self.expr(a)
                idx.append(("c", c, j))
        free = [x for x in idx if x[0] == "v"]

        def subst(e):
            # replace bare arrays / sections with element refs using the loop vars in order
            if e[0] == "var":
                s2 = self.r.syms.get(e[1])
                if s2 is not None and s2.dims is not None:
                    if len(s2.dims) != len(free):
                        raise SyntaxError(f"conformability {e[1]} vs {sy.name}")
                    return ("call", e[1], [("var", fv[1]) for fv in free])
                return e
            if e[0] == "call":
                s2 = self.r.syms.get(e[1])
                if s2 is not None and s2.dims is not None and any(a[0] == "sect" for a in e[2]):
                    it = iter(free)
                    newargs = []
                    for a in e[2]:
                        if a[0] == "sect":
                            newargs.append(("var", next(it)[1]))
                        else:
                            newargs.append(a)
                    return ("call", e[1], newargs)
                return ("call", e[1], [subst(a) if a[0] != "kw" else ("kw", a[1], subst(a[2])) for a in e[2]])
            if e[0] in ("bin",):
                return ("bin", e[1], subst(e[2]), subst(e[3]))
            if e[0] == "un":
                return ("un", e[1], subst(e[2]))
            if e[0] == "paren":
                return ("paren", subst(e[1]))
            return e

        r2 = subst(re_)
        # temporarily declare loop vars as ints
        for v, lo, hi in loopvars:
            s3 = self.r.sym(v)
            s3.type = "i"
        codes = [x[1] for x in idx]
        lidx = self.index_of(sy, codes, sy.name)
        rc, rt_ = self.expr(r2)
        lt = self.symtype(sy)
        body = f"{sy.name}[{lidx}] = {self.cast(rc, rt_, lt) if lt != 'l' else rc};"
        for v, lo, hi in reversed(loopvars):
            body = f"for (int {v} = {lo}; {v} <= {hi}; ++{v}) {{ {body} }}"
        for v, lo, hi in loopvars:
            del self.r.syms[v]
        return [body + tag]

    def call_stmt(self, name, argstr, tag):
        if name in self.cfg.refuse_calls:
            return [f"samf_refused_call(\"{name}\");{tag}"]
        callee = self.routines.get(name)
        if callee is None:
            raise NameError(f"call to unknown {name}")
        args = [parse_expr_arg(a) for a in split_top(argstr)]
        if len(args) != len(callee.args):
            raise SyntaxError(f"call {name}: {len(args)} args vs {len(callee.args)}")
        codes = []
        for a, pn in zip(args, callee.args):
            ps = callee.syms[pn]
            if ps.char:
                continue
            if ps.dims is not None:
                if a[0] != "var":
                    raise SyntaxError(f"call {name}: array arg {a}")
                asy = self.r.syms[a[1]]
                if asy.dims is None:
                    raise SyntaxError(f"call {name}: scalar passed to array {pn}")
                codes.append(a[1])
                if self.storage(asy) == "ptr" and self.is_col_array(asy):
                    raise SyntaxError(f"call {name}: dummy column array {a[1]} passed on (stride differs)")
                continue
            c, t = self.expr(a)
            pt = self.symtype(ps)
            if ps.intent in ("out", "inout"):
                codes.append(f"&{c}" if self.cfg.scalar_out_ptr else c)
            else:
                codes.append(self.cast(c, t, pt) if pt != "l" else c)
        return [f"{name}({', '.join(codes)}, ct, NT, wsp);{tag}"]

    # --- routine
    def routine(self):
        r = self.r
        cfg = self.cfg
        params = []
        for a in r.args:
            sy = r.syms[a]
            if sy.char or a == "errflg":
                continue
            t = self.symtype(sy)
            if sy.dims is not None:
                ct = {"l": "int", "i": "int", "f": "float", "d": "double"}[t]
                params.append(f"{ct}* __restrict__ {a}")
                self.params.append({"name": a, "ctype": ct, "array": True, "rank": len(sy.dims),
                                    "col": self.is_col_array(sy), "optional": sy.optional, "intent": sy.intent})
                for j, d in enumerate(sy.dims):
                    if d == (None, None) and j > 0:
                        params.append(f"int {a}__e{j+1}")
                        self.params.append({"name": f"{a}__e{j+1}", "ctype": "int", "array": False, "extent_of": a, "dim": j + 1})
            elif sy.intent in ("out", "inout"):
                params.append(f"{self.ctype(t)}* {a}" if cfg.scalar_out_ptr else f"{self.ctype(t)}& {a}")
                self.params.append({"name": a, "ctype": self.ctype(t), "array": False, "ref": True})
            else:
                params.append(f"{self.ctype(t)} {a}")
                self.params.append({"name": a, "ctype": self.ctype(t), "array": False})
        top = r.name == cfg.top
        if top:
            params += ["const double* __restrict__ fpvs_tb", "int c", "int NC", "int ct", "int NT", "char* wsp"]
        else:
            params += ["int ct", "int NT", "char* wsp"]
        ret = "void"
        if r.is_function:
            ret = self.ctype(self.symtype(r.syms[r.result]))
        head = f"__device__ __noinline__ {ret} {r.name}({', '.join(params)})"
        self.lines.append(head + " {")
        # constants first (parameters), in declaration order
        declared = set(r.args)
        for n, sy in r.syms.items():
            if n in declared or sy.char:
                continue
            if sy.param is not None and sy.dims is None:
                continue
            if sy.dims is not None:
                continue
            if r.is_function and n == r.result:
                pass
            t = self.symtype(sy) if sy.type else None
            if t is None:
                raise NameError(f"{r.name}: undeclared {n}")
            init = "false" if t == "l" else "0"
            self.emit(f"{self.ctype(t)} {n} = {init};")
        for n, sy in r.syms.items():
            if sy.param is not None and sy.dims is None:
                c, t = self.expr(sy.param)
                st = self.symtype(sy) if sy.type else t
                if not sy.type:
                    raise NameError(f"untyped parameter {n}")
                self.emit(f"const {self.ctype(st)} {n} = {self.cast(c, t, st) if st != 'l' else c};")
        # local arrays carved from the workspace
        for n, sy in r.syms.items():
            if n in declared or sy.dims is None:
                continue
            if sy.param is not None:
                raise SyntaxError(f"array parameter {n}")
            if not self.is_col_array(sy):
                raise SyntaxError(f"{r.name}: local non-column array {n}")
            t = self.symtype(sy)
            ct = {"l": "int", "i": "int", "f": "float", "d": "double"}[t]
            if self.reg1(sy):
                self.emit(f"{ct} {n}[1] = {{0}};")
                continue
            ext = "1"
            for j in range(1, len(sy.dims)):
                ext = f"({ext})*({self.dimext(sy, j, sy.dims[j])})"
            self.locals.append({"name": n, "ctype": ct, "dims": [list(d) for d in sy.dims[1:]]})
            self.emit(f"{ct}* __restrict__ {n} = ({ct}*)wsp; wsp += samf_ws_round((size_t)samf_imax({ext}, 0) * (size_t)NT * sizeof({ct}));")
        if top:
            self.emit("(void)c; (void)NC;")
        for ln, s in r.body:
            try:
                self.stmt(ln, s)
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"{r.name} line {ln}: {s}\n  -> {exc!r}")
        if r.is_function:
            self.emit(f"return {r.result};")
        self.lines.append("}")
        if top:
            self.lines.append(self.kernel())
        return "\n".join(self.lines)

    def kernel(self):
        decl = []
        call = []
        for p in self.params:
            if p.get("ref"):
                raise SyntaxError(f"top-level scalar output {p['name']}")
            if p["array"]:
                decl.append(f"{p['ctype']}* __restrict__ {p['name']}")
            else:
                decl.append(f"{p['ctype']} {p['name']}")
            call.append(p["name"])
        decl += ["const double* __restrict__ fpvs_tb", "int ncol", "int col0", "int NC", "int NT", "char* ws"]
        kn = self.cfg.kernel or (self.r.name + "_kernel")
        return (f'extern "C" __global__ void {kn}({", ".join(decl)}) {{\n'
                f"    const int ct = blockIdx.x * blockDim.x + threadIdx.x;\n"
                f"    if (ct >= NT) return;\n"
                f"    const int c = col0 + ct;\n"
                f"    if (c >= ncol) return;\n"
                f"    {self.r.name}({', '.join(call)}, fpvs_tb, c, NC, ct, NT, ws);\n}}")

def parse_expr_arg(a):
    a = a.strip()
    if re.match(r"^[a-z_][a-z0-9_]*\s*=[^=]", a):
        raise SyntaxError(f"keyword call arg {a}")
    return parse_expr(a)

PRELUDE = r"""
// ---- generated by samf_translate.py; do not edit by hand ----
#ifndef SAMF_PRELUDE
#define SAMF_PRELUDE
__device__ __forceinline__ int samf_imax(int a, int b) { return b > a ? b : a; }
__device__ __forceinline__ int samf_imin(int a, int b) { return b < a ? b : a; }
// gfortran MAX/MIN: m = a; if (b > m || isnan(m)) m = b
__device__ __forceinline__ double samf_fmax(double a, double b) { return (b > a || a != a) ? b : a; }
__device__ __forceinline__ double samf_fmin(double a, double b) { return (b < a || a != a) ? b : a; }
__device__ __forceinline__ float samf_fmaxf(float a, float b) { return (b > a || a != a) ? b : a; }
__device__ __forceinline__ float samf_fminf(float a, float b) { return (b < a || a != a) ? b : a; }
__device__ __forceinline__ size_t samf_ws_round(size_t b) { return (b + 255u) & ~(size_t)255u; }
__device__ __noinline__ void samf_refused_call(const char*) { __trap(); }
// funcphys fpvs: table lookup with linear interpolation (ccpp-physics physics/tools/funcphys.f90)
// fpvs_tb[0] = c1xpvs, fpvs_tb[1] = c2xpvs, fpvs_tb[2 + j-1] = tbpvs(j), j = 1..7501
__device__ __forceinline__ double samf_fpvs(double t, const double* __restrict__ tb) {
    const double c1 = tb[0], c2 = tb[1];
    const double xj = samf_fmin(samf_fmax(c1 + c2 * t, 1.0), 7501.0);
    const int jx = (int)samf_fmin(xj, 7500.0);
    const double* tbp = tb + 2;
    return tbp[jx - 1] + (xj - (double)jx) * (tbp[jx] - tbp[jx - 1]);
}
#endif
"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("srcs", nargs="+")
    ap.add_argument("--wp", default="d")
    ap.add_argument("--defreal", default="d")
    ap.add_argument("--top", required=True)
    ap.add_argument("--routines", default="")
    ap.add_argument("--noncol", default="fscav")
    ap.add_argument("--refuse-calls", default="progomega_calc")
    ap.add_argument("--lines", action="store_true")
    ap.add_argument("--no-prelude", action="store_true")
    ap.add_argument("--kernel", default="")
    ap.add_argument("--sidecar", default="")
    cfg = ap.parse_args()
    cfg.noncol = set(x for x in cfg.noncol.split(",") if x)
    cfg.refuse_calls = set(x for x in cfg.refuse_calls.split(",") if x)
    cfg.scalar_out_ptr = False
    routines = []
    for src in cfg.srcs:
        routines += parse_routines(read_statements(src))
    want = [x for x in cfg.routines.split(",") if x] or [r.name for r in routines
                                                           if not r.name.endswith("_init") and r.name != "progomega_calc"
                                                           and not r.name.startswith("interp_profile")]
    byname = {r.name: r for r in routines}
    # resolve conv_wp etc. for each emitter; emit callees before callers
    order = [n for n in want if n != cfg.top] + [cfg.top]
    chunks = [] if cfg.no_prelude else [PRELUDE]
    all_locals = {}
    for n in order:
        em = Emitter(byname[n], cfg, routines)
        chunks.append(em.routine())
        all_locals[n] = em.locals
        if n == cfg.top and cfg.sidecar:
            import json
            json.dump({"routine": n, "kernel": cfg.kernel or n + "_kernel", "params": em.params,
                       "wp": cfg.wp, "defreal": cfg.defreal, "locals": all_locals}, open(cfg.sidecar, "w"), indent=1)
    open(cfg.out, "w").write("\n\n".join(chunks) + "\n")
    print(f"wrote {cfg.out}: {sum(len(c.splitlines()) for c in chunks)} lines, routines {order}")

if __name__ == "__main__":
    main()
