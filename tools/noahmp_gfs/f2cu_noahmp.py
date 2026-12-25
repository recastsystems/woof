#!/usr/bin/env python3
"""Mechanical transcription of the GFS (ccpp-physics) Noah-MP land model into CUDA C++.

Source: ufs-community/ccpp-physics (Apache-2.0), physics/SFC_Models/Land/Noahmp/
  module_sf_noahmplsm.F90, module_sf_noahmp_glacier.F90, noahmpdrv.F90 (noahmpdrv_run,
  transfer_mp_parameters, penman), and SFC_Layer/UFS/sfc_diff.f (subroutine stability).
This is NOT the UCAR-licensed Noah-MP v5 (NCAR/noahmp); that code is never read.

Rules (gfortran -O2 -fdefault-real-8 -fdefault-double-8 on x86-64, the way UFS builds physics):
* every REAL is real_t (double in strict builds, float with -DNMP_FP32); REAL*8 / kind=8 stay double;
* operation order is Fortran's: each binary operation becomes one C++ binary operation, left to right,
  parenthesised exactly as the Fortran parse tree;
* x**n (integer constant n) is gfortran's powi expansion (x*x, (x*x)*x, (x*x)*(x*x), ...);
  x**2.0 -> x*x, x**1.0 -> x, x**(-1.0) -> 1/x, x**0.5 and every other real power -> pow();
* MIN/MAX are left folds with gfortran's NaN handling; NINT rounds half away from zero;
* module option variables (opt_*) and the driver's iopt_* words become compile-time macros
  NMP_OPT_* fed from the suite's option table, so the compiler removes the branches GFS does not take;
* module tables (noahmp_tables) live in one device struct reached through the state argument;
* the engine's land heat correction (LAND_HEAT below) is an edit of the Fortran text made before it is parsed,
  under the option word NMP_OPT_HEAT: 1 takes it, 0 is the pinned source as written.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field

# ------------------------------------------------------------------------------------------------
# lexing
# ------------------------------------------------------------------------------------------------

DEFINES = {"CCPP"}


def preprocess(text: str) -> list[str]:
    out, stack, active = [], [], True
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|else|endif|define|undef)\b\s*(\w*)", s)
            if not m:
                out.append("")
                continue
            kw, nm = m.group(1), m.group(2)
            if kw in ("ifdef", "ifndef", "if"):
                stack.append(active)
                cond = (nm in DEFINES) if kw != "ifndef" else (nm not in DEFINES)
                if kw == "if":
                    cond = False
                active = active and cond
            elif kw == "else":
                parent = stack[-1]
                active = parent and not active
            elif kw == "endif":
                active = stack.pop()
            out.append("")
            continue
        out.append(line if active else "")
    return out


def strip_comment(line: str) -> str:
    q = None
    for i, ch in enumerate(line):
        if q:
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        elif ch == "!":
            return line[:i]
    return line


def logical_lines_free(lines: list[str]):
    """Join free-form continuation lines; split ';'.  Yields (lineno, text)."""
    buf, start = "", None
    for ln, raw in enumerate(lines, 1):
        s = strip_comment(raw).rstrip()
        if not s.strip():
            continue
        t = s.strip()
        if buf:
            if t.startswith("&"):
                t = t[1:]
            buf += " " + t
        else:
            buf, start = t, ln
        if buf.endswith("&"):
            buf = buf[:-1]
            continue
        for part in split_semis(buf):
            if part.strip():
                yield start, part.strip()
        buf = ""


def fixed_to_free(lines: list[str]) -> list[str]:
    out = []
    for raw in lines:
        if raw[:1] in ("c", "C", "*", "!"):
            out.append("")
            continue
        if len(raw) > 5 and raw[5] not in (" ", "0") and raw[:5].strip() == "":
            # continuation of previous line
            j = len(out) - 1
            while j >= 0 and not out[j].strip():
                j -= 1
            prev = strip_comment(out[j]).rstrip()
            out[j] = prev if prev.endswith("&") else prev + " &"
            out.append("      " + raw[6:])
        else:
            out.append(raw)
    return out


def split_semis(s: str):
    parts, cur, q, depth = [], "", None, 0
    for ch in s:
        if q:
            cur += ch
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        if ch == ";" and depth == 0:
            parts.append(cur)
            cur = ""
            continue
        cur += ch
    parts.append(cur)
    return parts


# ------------------------------------------------------------------------------------------------
# expressions
# ------------------------------------------------------------------------------------------------

TOK_RE = re.compile(r"""
    (?P<num>(\d+\.\d*|\.\d+|\d+)([eEdD][+-]?\d+)?(_\w+)?)
  | (?P<dop>\.(eq|ne|lt|le|gt|ge|and|or|not|eqv|neqv|true|false)\.)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<str>'[^']*'|"[^"]*")
  | (?P<op>\*\*|//|==|/=|<=|>=|=>|::|[-+*/(),:<>=%])
  | (?P<ws>\s+)
""", re.X | re.I)


def tokenize(s: str):
    toks, i = [], 0
    while i < len(s):
        m = TOK_RE.match(s, i)
        if not m:
            raise SyntaxError(f"cannot tokenize at {s[i:i+30]!r} in {s!r}")
        i = m.end()
        k = m.lastgroup
        if k == "ws":
            continue
        v = m.group(k)
        if k == "num":
            # a number followed by a dot-operator: '1.eq.' lexes '1.' then 'eq.' -> fix up
            if v.endswith(".") and re.match(r"(eq|ne|lt|le|gt|ge|and|or|eqv|neqv)\.", s[i:], re.I):
                v = v[:-1]
                i -= 1
        toks.append((k, v))
    return toks


@dataclass
class Num:
    text: str
    t: str          # 'i' int, 'r' real_t, 'd' double


@dataclass
class Bool:
    v: bool


@dataclass
class Str:
    v: str


@dataclass
class Name:
    n: str


@dataclass
class Ref:          # n(args) : array element, section, or call
    n: str
    args: list


@dataclass
class Comp:         # base%field[(args)]
    base: object
    field: str
    args: list | None


@dataclass
class Rng:
    lo: object
    hi: object


@dataclass
class Un:
    op: str
    e: object


@dataclass
class Bin:
    op: str
    l: object
    r: object


class Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def take(self, v=None):
        tok = self.peek()
        if v is not None and (tok[1] is None or tok[1].lower() != v):
            raise SyntaxError(f"expected {v} got {tok} in {self.t}")
        self.i += 1
        return tok

    def done(self):
        return self.i >= len(self.t)

    def expr(self):
        return self.eqv()

    def eqv(self):
        l = self.orx()
        while self.peek()[1] and self.peek()[1].lower() in (".eqv.", ".neqv."):
            op = self.take()[1].lower()
            l = Bin("==" if op == ".eqv." else "!=", l, self.orx())
        return l

    def orx(self):
        l = self.andx()
        while self.peek()[1] and self.peek()[1].lower() == ".or.":
            self.take()
            l = Bin("||", l, self.andx())
        return l

    def andx(self):
        l = self.notx()
        while self.peek()[1] and self.peek()[1].lower() == ".and.":
            self.take()
            l = Bin("&&", l, self.notx())
        return l

    def notx(self):
        if self.peek()[1] and self.peek()[1].lower() == ".not.":
            self.take()
            return Un("!", self.notx())
        return self.rel()

    RELS = {".eq.": "==", ".ne.": "!=", ".lt.": "<", ".le.": "<=", ".gt.": ">", ".ge.": ">=",
            "==": "==", "/=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}

    def rel(self):
        l = self.add()
        v = self.peek()[1]
        if v and v.lower() in self.RELS:
            self.take()
            return Bin(self.RELS[v.lower()], l, self.add())
        return l

    def add(self):
        if self.peek()[1] in ("+", "-"):
            op = self.take()[1]
            l = self.mul()
            l = Un(op, l) if op == "-" else l
        else:
            l = self.mul()
        while self.peek()[1] in ("+", "-"):
            op = self.take()[1]
            l = Bin(op, l, self.mul())
        return l

    def mul(self):
        l = self.power()
        while self.peek()[1] in ("*", "/"):
            op = self.take()[1]
            l = Bin(op, l, self.power())
        return l

    def power(self):
        b = self.primary()
        if self.peek()[1] == "**":
            self.take()
            # right assoc; the exponent may carry a unary sign
            if self.peek()[1] in ("+", "-"):
                op = self.take()[1]
                e = self.power()
                e = Un("-", e) if op == "-" else e
            else:
                e = self.power()
            return Bin("**", b, e)
        return b

    def primary(self):
        k, v = self.take()
        if k == "num":
            return make_num(v)
        if k == "dop":
            lv = v.lower()
            if lv == ".true.":
                return Bool(True)
            if lv == ".false.":
                return Bool(False)
            raise SyntaxError(v)
        if k == "str":
            return Str(v[1:-1])
        if v == "(":
            e = self.expr()
            self.take(")")
            return e
        if k == "name":
            n = v.lower()
            node = Name(n)
            if self.peek()[1] == "(":
                self.take("(")
                node = Ref(n, self.arglist())
            while self.peek()[1] == "%":
                self.take()
                f = self.take()[1].lower()
                args = None
                if self.peek()[1] == "(":
                    self.take("(")
                    args = self.arglist()
                node = Comp(node, f, args)
            return node
        raise SyntaxError(f"unexpected {k} {v}")

    def arglist(self):
        args = []
        if self.peek()[1] == ")":
            self.take()
            return args
        while True:
            # section / keyword
            if self.peek()[1] == ":":
                self.take()
                hi = None if self.peek()[1] in (",", ")") else self.expr()
                args.append(Rng(None, hi))
            elif self.peek()[0] == "name" and self.peek(1)[1] == "=" :
                kw = self.take()[1].lower()
                self.take("=")
                args.append(("kw", kw, self.expr()))
            else:
                e = self.expr()
                if self.peek()[1] == ":":
                    self.take()
                    hi = None if self.peek()[1] in (",", ")") else self.expr()
                    e = Rng(e, hi)
                args.append(e)
            v = self.take()[1]
            if v == ")":
                return args
            if v != ",":
                raise SyntaxError(f"bad arglist sep {v}")


def make_num(v: str) -> Num:
    lv = v.lower()
    kind = None
    if "_" in lv:
        lv, kind = lv.split("_", 1)
    if re.fullmatch(r"\d+", lv):
        return Num(lv, "i")
    t = "r"
    if "d" in lv:
        t = "d" if False else "r"   # d-exponent literals are double; with real-8 default they equal real
        lv = lv.replace("d", "e")
    if kind == "8":
        t = "d"
    return Num(lv, t)


def parse_expr(s: str):
    p = Parser(tokenize(s))
    e = p.expr()
    if not p.done():
        raise SyntaxError(f"trailing tokens in {s!r}: {p.t[p.i:]}")
    return e


# ------------------------------------------------------------------------------------------------
# program model
# ------------------------------------------------------------------------------------------------

@dataclass
class Sym:
    name: str
    t: str                      # 'r','d','i','l','c','T:<type>'
    dims: list | None = None    # [(lo_ast, hi_ast)], hi may be None (assumed size)
    param: object = None
    init: object = None
    data: list | None = None
    dummy: bool = False
    intent: str | None = None
    optional: bool = False
    module: str | None = None
    assumed: bool = False


@dataclass
class Unit:
    kind: str
    name: str
    args: list
    rtype: str | None
    module: str
    stmts: list = field(default_factory=list)
    syms: dict = field(default_factory=dict)
    result: str | None = None
    stmtfns: dict = field(default_factory=dict)


@dataclass
class Module:
    name: str
    syms: dict = field(default_factory=dict)
    types: dict = field(default_factory=dict)   # type name -> {field: Sym}
    uses: list = field(default_factory=list)    # (module, only-set or None)
    units: dict = field(default_factory=dict)


TSPEC_RE = re.compile(
    r"^(real\s*\*\s*8|real\s*\([^)]*\)|real|integer\s*\([^)]*\)|integer|logical|double\s+precision|"
    r"character\s*\([^)]*\)|character\s*\*\s*\d+|character|type\s*\(\s*\w+\s*\))", re.I)


def top_index(s, sub):
    depth, q = 0, None
    for i, ch in enumerate(s):
        if q:
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and s.startswith(sub, i):
            return i
    return -1


DECL_RE = re.compile(
    r"^(real\s*\*\s*8|real\s*\([^)]*\)|real|integer(\s*\([^)]*\))?|logical|double\s+precision|"
    r"character\s*\([^)]*\)|character(\s*\*\s*\d+)?|type\s*\(\s*\w+\s*\))\s*(,.*?)?(::)?\s*(.*)$", re.I)


def split_top(s, sep=","):
    out, depth, cur, q = [], 0, "", None
    for ch in s:
        if q:
            cur += ch
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
            continue
        cur += ch
    if cur.strip():
        out.append(cur)
    return [x.strip() for x in out]


def base_type(tspec: str) -> str:
    t = re.sub(r"\s+", "", tspec.lower())
    if t.startswith("real*8") or t in ("doubleprecision",) or re.match(r"real\(kind=8\)|real\(8\)", t):
        return "d"
    if t.startswith("real"):
        return "r"
    if t.startswith("integer"):
        return "i"
    if t.startswith("logical"):
        return "l"
    if t.startswith("character"):
        return "c"
    m = re.match(r"type\((\w+)\)", t)
    if m:
        return "T:" + m.group(1)
    raise SyntaxError(tspec)


def parse_dims(text):
    dims = []
    for d in split_top(text):
        if d == ":":
            dims.append((Num("1", "i"), None))
        elif ":" in d:
            lo, hi = d.split(":", 1)
            dims.append((parse_expr(lo), parse_expr(hi) if hi.strip() else None))
        elif d.strip() == "*":
            dims.append((Num("1", "i"), None))
        else:
            dims.append((Num("1", "i"), parse_expr(d)))
    return dims


def try_decl(text: str, scope: dict, modname: str | None):
    m = TSPEC_RE.match(text)
    if not m:
        return False
    tspec = m.group(1)
    rest = text[m.end():]
    k = top_index(rest, "::")
    if k >= 0:
        attrs_txt, ents_txt = rest[:k].strip(), rest[k + 2:]
        if attrs_txt and not attrs_txt.startswith(","):
            return False
    else:
        if not rest[:1].isspace() or rest.strip().startswith(",") or not rest.strip():
            return False
        if re.match(r"^\s*function", rest, re.I):
            return False
        attrs_txt, ents_txt = "", rest
    t = base_type(tspec)
    attrs = [a.strip().lower() for a in split_top(attrs_txt.lstrip(","))] if attrs_txt else []
    is_param = "parameter" in attrs
    optional = "optional" in attrs
    dims = None
    intent = None
    for a in attrs:
        if a.startswith("dimension"):
            dims = parse_dims(a[a.index("(") + 1:a.rindex(")")])
        if a.startswith("intent"):
            intent = re.sub(r"\s+", "", a[a.index("(") + 1:a.rindex(")")])
    for ent in split_top(ents_txt):
        init = None
        nm = ent
        if "=" in ent and not ent.lstrip().startswith("("):
            nm, init = ent.split("=", 1)
        nm = nm.strip()
        edims = dims
        mm = re.match(r"^(\w+)\s*\((.*)\)$", nm)
        if mm:
            nm = mm.group(1)
            edims = parse_dims(mm.group(2))
        mm = re.match(r"^(\w+)\s*\*\s*\d+$", nm)
        if mm:
            nm = mm.group(1)
        nm = nm.lower()
        sym = scope.get(nm) or Sym(nm, t)
        sym.t = t
        if edims is not None:
            sym.dims = edims
        sym.intent = intent or sym.intent
        sym.optional = optional or sym.optional
        sym.module = modname
        if init is not None:
            init = init.strip()
            if init.startswith("(/"):
                vals = [parse_expr(x) for x in split_top(init[2:-2])]
                if is_param:
                    sym.param = vals
                else:
                    sym.data = vals
            elif is_param:
                sym.param = parse_expr(init)
            else:
                sym.init = parse_expr(init)
        scope[nm] = sym
    return True


def read_source(path: str, fixed: bool = False):
    text = land_water(land_heat(open(path, encoding="latin-1").read()))
    lines = preprocess(text)
    if fixed:
        lines = fixed_to_free(lines)
    return list(logical_lines_free(lines))


# ------------------------------------------------------------------------------------------------
# the engine's land heat correction, option word opt_heat (NMP_OPT_HEAT)
# ------------------------------------------------------------------------------------------------
# THE DEFECT: with GFS v17's words (opt_crs 2, opt_trs 2) short vegetation in full sun heats to 65-85 C and stops
# transpiring.  NOAA's own compiled source does the same on the same column (tests/fixtures/noahmp_gfs, column 40:
# skin 341.6 K, canopy resistance 5.7e7 s/m).  The correction takes the form NOAA's source already uses for the same
# quantity elsewhere:
#   canres     is Noah's Jarvis form (sflx.f canres, "sfc temperature at 1st level above ground"; this routine's
#              own header names the canopy air temperature) and was handed the leaf temperature tv.  It now takes the
#              lowest-level air temperature sfctmp, as sflx.f does.  Its temperature factor is 0 at 323 K, so a leaf at
#              50 C closed the canopy for good.
# thermalz0 stays as NOAA wrote it.  It leaves out the vegetation damping (1 - fraction)**2 that sfc_diff.f applies to
# the same formula; with the damping the skin runs cooler but the 2 m temperature is further from the stations (60 km,
# GFS 8 Dec 2026 12Z, docs/gfs-v17.md).
#   the wind   that carries the heat away is held at 1 m/s in calm air, so under a high sun the surface runs 20 K above
#              the air (GFS 8 Dec 2026 12Z, 60 km: 45 C at 2 m in north-east Brazil under 36 C at the lowest level).
#              Rising air brings its own wind.  The same module's other surface layer (sfcdif2) already adds it, 1.2
#              times the free-convection velocity of a 1,000 m boundary layer (its wwst, hpbl and beta); opt_sfc 3,
#              which GFS v17 runs, leaves it out.  It is added here from the heat flux h of the pass before, and only
#              where that flux is upward.
#: each pass of either loop: the wind speed with the free-convection wind in it (h > 0.1 W/m2 keeps the derivative finite)
FREE_CONVECTION_WIND = (
    "      ugst = ur\n"
    "      if (opt_heat == 1 .and. h > 0.1) then\n"
    "        ugst = sqrt(ur*ur + 1.2*1.2*(grav/270.0*1000.0*h/(rhoair*cpair))**(2./3.))\n"
    "      end if\n")
#: name, the Fortran lines of module_sf_noahmplsm.F90 as written, the same lines with the correction
LAND_HEAT = (
    ("the option word",
     "  integer :: opt_trs  !< options for thermal roughness scheme\n",
     "  integer :: opt_trs  !< options for thermal roughness scheme\n"
     "  integer :: opt_heat !< land heat correction (1 on, 0 the source as written)\n"),
    ("canres: the temperature it is handed",
     "  real (kind=kind_phys) :: hcv          !canopy heat capacity j/m2/k, C.He added \n",
     "  real (kind=kind_phys) :: hcv          !canopy heat capacity j/m2/k, C.He added \n"
     "  real (kind=kind_phys) :: tcrs         !temperature handed to canres (k)\n"),
    ("canres: sunlit and shaded",
     "        if (opt_crs == 2) then  ! jarvis\n"
     "         call  canres (parameters,ep_2, epsm1,parsun,tv    ,btran ,eah    ,sfcprs, & !in\n"
     "                       rssun ,psnsun,iloc  ,jloc   )          !out\n"
     "\n"
     "         call  canres (parameters,ep_2, epsm1,parsha,tv    ,btran ,eah    ,sfcprs, & !in\n",
     "        if (opt_crs == 2) then  ! jarvis\n"
     "         tcrs = tv\n"
     "         if (opt_heat == 1) tcrs = sfctmp\n"
     "         call  canres (parameters,ep_2, epsm1,parsun,tcrs  ,btran ,eah    ,sfcprs, & !in\n"
     "                       rssun ,psnsun,iloc  ,jloc   )          !out\n"
     "\n"
     "         call  canres (parameters,ep_2, epsm1,parsha,tcrs  ,btran ,eah    ,sfcprs, & !in\n"),
    ("calm air over the canopy: the wind's declaration",
     "  real (kind=kind_phys) :: wstar        !friction velocity n vertical direction (m/s) (only for sfcdif2)\n",
     "  real (kind=kind_phys) :: wstar        !friction velocity n vertical direction (m/s) (only for sfcdif2)\n"
     "  real (kind=kind_phys) :: ugst         !wind speed with the free-convection wind (m/s)\n"
     "  real (kind=kind_phys) :: ucgst        !canopy wind speed with the free-convection wind (m/s)\n"),
    ("calm air over the canopy: each pass of the loop",
     "      loop1: do iter = 1, niterc    !  begin stability iteration\n",
     "      loop1: do iter = 1, niterc    !  begin stability iteration\n"
     + FREE_CONVECTION_WIND +
     "      ucgst = uc*(ugst/ur)\n"),
    ("calm air over the canopy: the surface layer",
     "         call sfcdif3(parameters,iloc    ,jloc    ,iter    ,sfctmp  ,qair    ,ur      , & !in \n"
     "                        zlvl    ,tah     ,thsfc_loc,prslkix,prsik1x ,prslk1x ,z0m     , & !in \n",
     "         call sfcdif3(parameters,iloc    ,jloc    ,iter    ,sfctmp  ,qair    ,ugst    , & !in \n"
     "                        zlvl    ,tah     ,thsfc_loc,prslkix,prsik1x ,prslk1x ,z0m     , & !in \n"),
    ("calm air over the canopy: the resistances",
     "         ramc = max(1.,1./(cm*ur))\n         rahc = max(1.,1./(ch*ur))\n",
     "         ramc = max(1.,1./(cm*ugst))\n         rahc = max(1.,1./(ch*ugst))\n"),
    ("calm air over the canopy: the leaf boundary layer",
     "       call ragrb(parameters,iter   ,vaie   ,rhoair ,hg     ,tah    , & !in\n"
     "                  zpd    ,z0mg   ,z0hg   ,hcan   ,uc     , & !in\n",
     "       call ragrb(parameters,iter   ,vaie   ,rhoair ,hg     ,tah    , & !in\n"
     "                  zpd    ,z0mg   ,z0hg   ,hcan   ,ucgst  , & !in\n"),
    ("calm air over bare ground: the wind's declaration",
     "  real (kind=kind_phys) :: wstar      !friction velocity n vertical direction (m/s) (only for sfcdif2)\n",
     "  real (kind=kind_phys) :: wstar      !friction velocity n vertical direction (m/s) (only for sfcdif2)\n"
     "  real (kind=kind_phys) :: ugst       !wind speed with the free-convection wind (m/s)\n"),
    ("calm air over bare ground: each pass of the loop",
     "      loop3: do iter = 1, niterb  ! begin stability iteration\n",
     "      loop3: do iter = 1, niterb  ! begin stability iteration\n" + FREE_CONVECTION_WIND),
    ("calm air over bare ground: the surface layer",
     "          call sfcdif3(parameters,iloc    ,jloc    ,iter    ,sfctmp  ,qair    ,ur      , & !in \n",
     "          call sfcdif3(parameters,iloc    ,jloc    ,iter    ,sfctmp  ,qair    ,ugst    , & !in \n"),
    ("calm air over bare ground: the resistances",
     "          ramb = max(1.,1./(cm*ur))\n          rahb = max(1.,1./(ch*ur))\n",
     "          ramb = max(1.,1./(cm*ugst))\n          rahb = max(1.,1./(ch*ugst))\n"),
)


# ------------------------------------------------------------------------------------------------
# the engine's land water correction, option word iopt_water (NMP_OPT_WATER)
# ------------------------------------------------------------------------------------------------
# THE DEFECT: noahmpdrv.F90 line 1526 turns the land's total latent heat into water with one heat, con_hvap (2.5e6).  The
# land model made that heat with its own: 2.844e6 where the ground or the canopy is frozen, 2.5104e6 elsewhere.  So the air
# was handed 1.1376 times the water that snow and frozen soil lost, and 1.0042 times it elsewhere; NOAA's own compiled
# source does so on every column of tests/fixtures/noahmp_gfs.  The water the land model took out of its canopy, plants and
# ground is in the same routine (ecan, etran, edir); that is what the air is handed.
#: name, the Fortran lines of noahmpdrv.F90 as written, the same lines with the correction
LAND_WATER = (
    ("the option word",
     "  real (kind=kind_phys)                            :: evaporation_canopy    !   out | canopy evaporation [mm/s]\n",
     "  real (kind=kind_phys)                            :: evaporation_canopy    !   out | canopy evaporation [mm/s]\n"
     "  integer :: iopt_water  ! land water correction (1 on, 0 the source as written)\n"),
    ("the water handed to the air",
     "      evap(i) = evap(i) / density / con_hvap\n",
     "      evap(i) = evap(i) / density / con_hvap\n"
     "      if (iopt_water == 1) evap(i) = (evaporation_canopy + transpiration + evaporation_soil) / density\n"),
)


def land_water(text: str) -> str:
    """noahmpdrv.F90 with :data:`LAND_WATER`; any other source as it is.  Every edit must match once."""
    if "subroutine noahmpdrv_run" not in text.lower():
        return text
    for what, old, new in LAND_WATER:
        if text.count(old) != 1:
            raise SystemExit(f"f2cu_noahmp: land water correction '{what}': its Fortran stands {text.count(old)} "
                             "times in this source, 1 expected")
        text = text.replace(old, new)
    return text


def land_heat(text: str) -> str:
    """module_sf_noahmplsm.F90 with :data:`LAND_HEAT`; any other source as it is.  Every edit must match once."""
    if "module module_sf_noahmplsm" not in text.lower():
        return text
    for what, old, new in LAND_HEAT:
        if text.count(old) != 1:
            raise SystemExit(f"f2cu_noahmp: land heat correction '{what}': its Fortran stands {text.count(old)} "
                             "times in this source, 1 expected")
        text = text.replace(old, new)
    return text


HDR_RE = re.compile(
    r"^(?:(recursive|pure|elemental)\s+)?(?:(real\s*\*\s*8|real\s*\([^)]*\)|real|integer|logical|double\s+precision)\s+)?"
    r"(subroutine|function)\s+(\w+)\s*(?:\((.*?)\))?\s*(?:result\s*\(\s*(\w+)\s*\))?\s*$", re.I)


def load_program(files: list[tuple[str, bool]], keep_units: dict | None = None):
    """Parse modules/units.  keep_units: {module: set(names)} to restrict (others skipped)."""
    modules: dict[str, Module] = {}
    for path, fixed in files:
        cur_mod = None
        cur_unit = None
        depth_unit = 0
        in_type = None
        in_contains = False
        for ln, s in read_source(path, fixed):
            ls = s.lower()
            if cur_unit is None:
                m = re.match(r"^module\s+(\w+)\s*$", ls)
                if m and not ls.startswith("module procedure"):
                    cur_mod = Module(m.group(1))
                    modules[cur_mod.name] = cur_mod
                    in_contains = False
                    continue
                if re.match(r"^end\s*module\b", ls):
                    cur_mod = None
                    continue
                if ls == "contains":
                    in_contains = True
                    continue
                m = HDR_RE.match(s)
                if m:
                    name = m.group(4).lower()
                    args = [a.strip().lower() for a in split_top(m.group(5) or "") if a.strip()]
                    rtype = base_type(m.group(2)) if m.group(2) else None
                    modname = cur_mod.name if cur_mod else "_global"
                    if modname not in modules:
                        modules[modname] = Module(modname)
                    cur_unit = Unit(m.group(3).lower()[:3] if False else
                                    ("fn" if m.group(3).lower() == "function" else "sub"),
                                    name, args, rtype, modname)
                    cur_unit.result = (m.group(6) or name).lower()
                    cur_unit.span = ln
                    continue
                if cur_mod is None:
                    continue
                # module specification part
                if in_type is not None:
                    if re.match(r"^end\s*type\b", ls):
                        in_type = None
                        continue
                    if not try_decl(s, cur_mod.types[in_type], None):
                        raise SyntaxError(f"{path}:{ln}: in type: {s}")
                    continue
                m = re.match(r"^type\s+(\w+)\s*$", ls) or re.match(r"^type\s*::\s*(\w+)\s*$", ls)
                if m:
                    in_type = m.group(1)
                    cur_mod.types[in_type] = {}
                    continue
                m = re.match(r"^use\s+(\w+)\s*(?:,\s*only\s*:\s*(.*))?$", ls)
                if m:
                    only = None
                    if m.group(2):
                        only = {x.strip().split("=>")[0].strip() for x in m.group(2).split(",")}
                    cur_mod.uses.append((m.group(1), only))
                    continue
                if ls.startswith(("implicit", "public", "private", "save", "namelist")) or ls in ("public", "private"):
                    continue
                if try_decl(s, cur_mod.syms, cur_mod.name):
                    continue
                if ls.startswith("data "):
                    apply_data(s, cur_mod.syms)
                    continue
                raise SyntaxError(f"{path}:{ln}: module spec: {s}")
            else:
                if re.match(r"^end\s*(subroutine|function)\b", ls) or (ls == "end" and depth_unit == 0):
                    mod = modules[cur_unit.module]
                    if keep_units is None or cur_unit.name in keep_units.get(cur_unit.module, set()) \
                            or keep_units.get(cur_unit.module) == "*":
                        mod.units[cur_unit.name] = cur_unit
                    cur_unit = None
                    continue
                cur_unit.stmts.append((ln, s))
    return modules


def apply_data(s, scope):
    body = s[4:].strip()
    for names, vals in re.findall(r"([^/]+)/([^/]*)/\s*,?", body):
        nlist = [n.strip().lower() for n in split_top(names) if n.strip()]
        vlist = [parse_expr(v.strip()) for v in split_top(vals)]
        if len(nlist) == 1:
            scope[nlist[0]].data = vlist
        else:
            for nm, v in zip(nlist, vlist):
                scope[nm].data = [v]


# ------------------------------------------------------------------------------------------------
# emitter
# ------------------------------------------------------------------------------------------------

CT = {"r": "real_t", "d": "double", "i": "int", "l": "bool"}

INTRINSICS = {"any", "all", "min", "max", "abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan", "atan", "asin",
              "acos", "tanh", "atan2", "nint", "int", "real", "float", "dble", "sign", "mod", "huge",
              "tiny", "epsilon", "maxval", "minval", "present", "sngl", "amax1", "amin1", "alog",
              "alog10", "sum", "size", "dmax1", "dmin1", "dsqrt", "dexp", "dlog", "dabs", "floor",
              "aint", "ceiling"}

DROP_CALLS = {"wrf_message", "wrf_error_fatal", "flush", "wrf_debug"}


class Ctx:
    """Per-unit emission context."""

    def __init__(self, prog, unit: Unit):
        self.prog = prog
        self.u = unit
        self.mod = prog.modules[unit.module]
        self.tmp = 0
        self.decl_extra: list[str] = []


class Program:
    def __init__(self, modules: dict[str, Module], opt_macros: dict, state_modules: dict, entry_points,
                 ns_of: dict):
        self.modules = modules
        self.opt_macros = opt_macros          # (module, var) or var -> macro
        self.state_modules = state_modules    # module -> field prefix in state struct (tables)
        self.entry_points = entry_points
        self.ns_of = ns_of
        self.used_units: list[tuple[str, str]] = []
        self.warnings: list[str] = []

    # ---- name resolution -------------------------------------------------------------------
    def resolve_mod(self, modname, n, seen=None):
        seen = seen or set()
        if modname in seen or modname not in self.modules:
            return None
        seen.add(modname)
        m = self.modules[modname]
        if n in m.syms:
            return ("sym", modname, m.syms[n])
        if n in m.units:
            return ("unit", modname, m.units[n])
        for um, only in m.uses:
            if only is not None and n not in only:
                continue
            r = self.resolve_mod(um, n, seen)
            if r:
                return r
        return None

    def resolve(self, ctx: Ctx, n):
        if n in ctx.u.syms:
            return ("local", None, ctx.u.syms[n])
        r = self.resolve_mod(ctx.u.module, n)
        if r:
            return r
        # unit-level use statements
        for um, only in getattr(ctx.u, "uses", []):
            if only is not None and n not in only:
                continue
            r = self.resolve_mod(um, n)
            if r:
                return r
        return None

    def type_fields(self, tname):
        for m in self.modules.values():
            if tname in m.types:
                return m.types[tname]
        raise KeyError(tname)


def num_lit(e: Num, want=None):
    if e.t == "i":
        return e.text
    txt = e.text
    if re.fullmatch(r"\d+", txt):
        txt += ".0"
    if txt.startswith("."):
        txt = "0" + txt
    if re.match(r"^\d+\.(e|$)", txt):
        txt = txt.replace(".", ".0", 1)
    if e.t == "d":
        return f"{txt}"
    return f"RL({txt})"


def is_const_int(e):
    return isinstance(e, Num) and e.t == "i"


def powi_expr(b: str, n: int) -> str:
    if n == 0:
        return "RL(1.0)"
    neg = n < 0
    n = abs(n)
    # gcc powi_as_mults: binary method on the optimal table for small n
    chains = {1: "{x}", 2: "({x}*{x})", 3: "(({x}*{x})*{x})", 4: "(({x}*{x})*({x}*{x}))"}
    if n in chains:
        s = chains[n].format(x="_pb")
    else:
        s = f"nmp_powi(_pb,{n})"
    body = f"([&](){{ auto _pb = ({b}); return {s}; }}())"
    return f"(RL(1.0)/{body})" if neg else body


class Emitter:
    def __init__(self, prog: Program, ctx: Ctx):
        self.p = prog
        self.c = ctx

    # ---- types -------------------------------------------------------------------------------
    def sym_of(self, n):
        r = self.p.resolve(self.c, n)
        return r

    def etype(self, e):
        if isinstance(e, Num):
            return e.t
        if isinstance(e, Bool):
            return "l"
        if isinstance(e, Str):
            return "c"
        if isinstance(e, Name):
            if e.n in self.c.u.stmtfns:
                return "r"
            if self.c.u.kind == "fn" and e.n == self.c.u.result:
                return self.c.u.rtype or "r"
            r = self.sym_of(e.n)
            if r and r[0] in ("local", "sym"):
                t = r[2].t
                return t
            if r and r[0] == "unit":
                return r[2].rtype or "r"
            if e.n in self.opt_names():
                return "i"
            raise NameError(f"{self.c.u.name}: unknown name {e.n}")
        if isinstance(e, Ref):
            if e.n in self.c.u.stmtfns:
                return "r"
            if e.n in self.p.builtins:
                return self.p.builtins[e.n][1]
            r = self.sym_of(e.n)
            if r and r[0] in ("local", "sym"):
                return r[2].t
            if r and r[0] == "unit":
                return r[2].rtype or "r"
            return self.intrinsic_type(e)
        if isinstance(e, Comp):
            f = self.comp_field(e)
            return f.t
        if isinstance(e, Un):
            return "l" if e.op == "!" else self.etype(e.e)
        if isinstance(e, Bin):
            if e.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"):
                return "l"
            a, b = self.etype(e.l), self.etype(e.r)
            if e.op == "**":
                return a if a != "i" else (b if b != "i" else "i")
            return maxt(a, b)
        raise TypeError(e)

    def opt_names(self):
        return set()

    def intrinsic_type(self, e: Ref):
        n = e.n
        args = [a for a in e.args if not isinstance(a, tuple)]
        if n in ("nint", "int", "floor", "ceiling", "size"):
            return "i"
        if n in ("real", "float", "sngl"):
            for a in e.args:
                if isinstance(a, tuple) and a[1] == "kind":
                    return "d" if isinstance(a[2], Num) and a[2].text == "8" else "r"
            if len(args) > 1 and isinstance(args[1], Num) and args[1].text == "8":
                return "d"
            if n in ("int", "nint"):
                return "i"
            return "r"
        if n in ("dble",):
            return "d"
        if n in ("present",):
            return "l"
        if n in ("min", "max", "amax1", "amin1", "dmax1", "dmin1"):
            t = "i"
            for a in args:
                t = maxt(t, self.etype(a))
            return t
        if n in ("abs", "sign", "mod", "dabs", "aint"):
            return self.etype(args[0])
        if n in ("huge", "tiny", "epsilon"):
            return self.etype(args[0])
        if n in ("maxval", "minval", "sum"):
            return self.etype(Name(args[0].n) if isinstance(args[0], Ref) else args[0])
        if n in INTRINSICS:
            t = self.etype(args[0])
            return "r" if t == "i" else t
        raise NameError(f"{self.c.u.name}: unknown function {n}")

    def comp_field(self, e: Comp):
        base = e.base
        if isinstance(base, Name):
            r = self.sym_of(base.n)
            if not r:
                raise NameError(base.n)
            t = r[2].t
        else:
            raise NotImplementedError("nested components")
        if not t.startswith("T:"):
            raise TypeError(f"{base.n} is not a derived type")
        fields = self.p.type_fields(t[2:])
        if e.field not in fields:
            raise NameError(f"type {t[2:]} has no field {e.field}")
        return fields[e.field]

    # ---- references ----------------------------------------------------------------------------
    def var_c(self, n):
        """C spelling of a variable (scalar or array base)."""
        r = self.sym_of(n)
        if r is None:
            raise NameError(f"{self.c.u.name}: unknown {n}")
        kind, mod, sym = r
        if kind == "local":
            dm = getattr(self.p, "drv_opt", {})
            if self.c.u.name == "noahmpdrv_run" and n in dm:
                return dm[n]
            if sym.dummy and sym.optional and not sym.dims:
                return f"(*{cname(n)})"
            return cname(n)
        if kind == "sym":
            mac = self.p.opt_macros.get((mod, n))
            if mac:
                return mac
            if sym.param is not None:
                return f"{self.p.ns_of[mod]}::{cname(n)}"
            pre = self.p.state_modules.get(mod)
            if pre is not None:
                return f"ms.{pre}->{cname(n)}"
            raise NameError(f"module variable {mod}.{n} has no home in the device state")
        raise NameError(n)

    def dims_of(self, n):
        r = self.sym_of(n)
        return r[2].dims if r else None

    def index_c(self, dims, args, base_c, comp=False):
        if len(args) != len(dims):
            raise IndexError(f"{self.c.u.name}: rank mismatch for {base_c}: {len(args)} vs {len(dims)}")
        terms = []
        stride = None
        for k, ((lo, hi), a) in enumerate(zip(dims, args)):
            lo_c = self.e(lo)
            idx = f"(({self.e(a)})-({lo_c}))"
            if stride is None:
                terms.append(idx)
                stride = f"(({self.e(hi)})-({lo_c})+1)" if hi is not None else "_EXT1"
            else:
                terms.append(f"{idx}*{stride}")
                stride = f"{stride}*(({self.e(hi)})-({lo_c})+1)" if hi is not None else None
        if any(t for t in terms if "_EXT1" in t):
            ext = self.c.u.ext1
            terms = [t.replace("_EXT1", ext) for t in terms]
        return f"{base_c}[{' + '.join(terms)}]"

    # ---- expression emission ------------------------------------------------------------------
    def e(self, x) -> str:
        if isinstance(x, Num):
            return num_lit(x)
        if isinstance(x, Bool):
            return "true" if x.v else "false"
        if isinstance(x, Str):
            return '""'
        if isinstance(x, Name):
            if x.n in self.c.u.stmtfns:
                raise SyntaxError("statement function without args")
            if self.c.u.kind == "fn" and x.n == self.c.u.result:
                return "_result"
            if x.n in self.p.builtins:
                return f"{self.p.builtins[x.n][0]}(ms)"
            r = self.sym_of(x.n)
            if r and r[0] == "unit":
                return self.call_fn(r, [])
            return self.var_c(x.n)
        if isinstance(x, Comp):
            f = self.comp_field(x)
            base = self.var_c(x.base.n)
            if x.args is None:
                return f"{base}.{cname(x.field)}"
            return self.index_c(f.dims, x.args, f"{base}.{cname(x.field)}", comp=True)
        if isinstance(x, Ref):
            if x.n in self.c.u.stmtfns:
                return f"{x.n}_sf({', '.join(self.e(a) for a in x.args)})"
            if x.n in self.p.builtins:
                return f"{self.p.builtins[x.n][0]}(ms, {', '.join(self.e(a) for a in x.args)})"
            r = self.sym_of(x.n)
            if r and r[0] in ("local", "sym") and r[2].dims:
                if any(isinstance(a, Rng) for a in x.args):
                    raise SyntaxError(f"section {x.n} in scalar context")
                return self.index_c(r[2].dims, x.args, self.var_c(x.n))
            if r and r[0] == "unit":
                return self.call_fn(r, x.args)
            return self.intrinsic(x)
        if isinstance(x, Un):
            if x.op == "!":
                return f"(!{self.e(x.e)})"
            return f"(-{self.e(x.e)})"
        if isinstance(x, Bin):
            if x.op == "**":
                return self.pow(x)
            if (x.op == "-" and isinstance(x.l, Num) and x.l.t != "i" and float(x.l.text) == 1.0
                    and isinstance(x.r, Ref) and x.r.n == "exp" and len(x.r.args) == 1
                    and fold_intrinsic(self, "exp", x.r.args[0]) is None):
                # 1 - exp(a): binary64 keeps the source form word for word; binary32 uses -expm1(a), which does not
                # cancel to 0 for small a (GFS's canopy snow interception, 1-exp(-snow*dt/maxsno), needs it)
                return f"nmp_1mexp({self.e(x.r.args[0])})"
            l, r = self.e(x.l), self.e(x.r)
            if x.op == "/" and self.etype(x.l) == "i" and self.etype(x.r) == "i":
                return f"({l}/{r})"
            return f"({l}{x.op}{r})"
        raise TypeError(x)

    def pow(self, x: Bin):
        b, ex = x.l, x.r
        tb, te = self.etype(b), self.etype(ex)
        bc = self.e(b)
        neg = False
        exv = ex
        if isinstance(ex, Un) and ex.op == "-" and isinstance(ex.e, Num):
            neg, exv = True, ex.e
        if isinstance(exv, Num) and exv.t == "i":
            n = int(exv.text) * (-1 if neg else 1)
            if tb == "i":
                return f"nmp_ipow({bc},{n})"
            return powi_expr(bc, n)
        if isinstance(exv, Num) and exv.t in ("r", "d"):
            v = float(exv.text.replace("d", "e"))
            v = -v if neg else v
            if v == 2.0:
                return f"([&](){{ auto _pb = ({bc}); return _pb*_pb; }}())"
            if v == 1.0:
                return f"({bc})"
            if v == -1.0:
                return f"(RL(1.0)/({bc}))"
            if v == 0.0:
                return "RL(1.0)"
        ec = self.e(ex)
        if tb == "i":
            bc = f"(real_t)({bc})"
        if te == "i":
            ec = f"(real_t)({ec})"
        if tb == "d" or te == "d":
            return f"nmp_pow((double)({bc}),(double)({ec}))"
        return f"nmp_pow((real_t)({bc}),(real_t)({ec}))"

    def intrinsic(self, x: Ref):
        n = x.n
        pos = [a for a in x.args if not isinstance(a, tuple)]
        kw = {a[1]: a[2] for a in x.args if isinstance(a, tuple)}
        if n in ("real", "float", "int", "nint", "sngl", "dble", "floor", "aint") and len(pos) > 1:
            if isinstance(pos[1], Name) and pos[1].n == "kind_phys":
                pos = pos[:1]
        A = [self.e(a) for a in pos] if n not in ("maxval", "minval", "sum", "present", "size", "any", "all") else []
        T = [self.etype(a) for a in pos] if n not in ("maxval", "minval", "sum", "present", "size", "any", "all") else []
        if n in ("min", "max", "amax1", "amin1", "dmax1", "dmin1"):
            op = "<" if n in ("min", "amin1", "dmin1") else ">"
            rt = "i"
            for t in T:
                rt = maxt(rt, t)
            cast = CT[rt]
            acc = f"({cast})({A[0]})"
            for a in A[1:]:
                acc = f"nmp_{'min' if op == '<' else 'max'}<{cast}>({acc},({cast})({a}))"
            return acc
        if n in ("abs", "dabs"):
            return f"abs({A[0]})" if T[0] == "i" else f"fabs({A[0]})"
        if n in ("sqrt", "dsqrt", "exp", "dexp", "log", "dlog", "alog", "log10", "alog10", "sin", "cos",
                 "tan", "atan", "asin", "acos", "tanh"):
            fn = {"dsqrt": "sqrt", "dexp": "exp", "dlog": "log", "alog": "log", "alog10": "log10"}.get(n, n)
            a = A[0] if T[0] != "i" else f"(real_t)({A[0]})"
            folded = fold_intrinsic(self, fn, pos[0])
            if folded is not None:
                return folded
            if fn == "sqrt":
                return f"sqrt({a})"
            return f"nmp_{fn}({a})"
        if n == "atan2":
            return f"atan2({A[0]},{A[1]})"
        if n == "nint":
            return f"nmp_nint({A[0]})"
        if n in ("int",):
            return f"(int)({A[0]})"
        if n == "floor":
            return f"(int)floor({A[0]})"
        if n == "aint":
            return f"trunc({A[0]})"
        if n in ("real", "float", "sngl", "dble"):
            k = kw.get("kind") if kw else (pos[1] if len(pos) > 1 else None)
            if n == "dble" or (isinstance(k, Num) and k.text == "8"):
                return f"(double)({A[0]})"
            return f"(real_t)({A[0]})"
        if n == "sign":
            if T[0] == "i":
                return f"(({A[1]})>=0 ? abs({A[0]}) : -abs({A[0]}))"
            return f"copysign(fabs({A[0]}),({CT[T[0]]})({A[1]}))"
        if n == "mod":
            if T[0] == "i" and T[1] == "i":
                return f"(({A[0]})%({A[1]}))"
            return f"fmod({A[0]},{A[1]})"
        if n in ("huge", "tiny", "epsilon"):
            t = CT[T[0]]
            return f"nmp_{n}<{t}>()"
        if n in ("any", "all"):
            ue = self.c.ue
            ex = pos[0]
            lo, hi = ue.section_range(ex)
            body = ue.elemental(ex, "_kk", lo)
            if n == "any":
                return (f"([&](){{ for (int _kk = {lo}; _kk <= {hi}; ++_kk) if ({body}) return true; "
                        f"return false; }}())")
            return (f"([&](){{ for (int _kk = {lo}; _kk <= {hi}; ++_kk) if (!({body})) return false; "
                    f"return true; }}())")
        if n in ("maxval", "minval", "sum"):
            arr = pos[0]
            if isinstance(arr, Name):
                d0 = self.dims_of(arr.n)
                arr = Ref(arr.n, [Rng(d0[0][0], d0[0][1])])
            if not isinstance(arr, Ref) or not any(isinstance(a, Rng) for a in arr.args):
                raise NotImplementedError(f"{n} of {arr}")
            lo_hi = [a for a in arr.args if isinstance(a, Rng)][0]
            dims = self.dims_of(arr.n)
            lo = self.e(lo_hi.lo) if lo_hi.lo is not None else self.e(dims[0][0])
            hi = self.e(lo_hi.hi) if lo_hi.hi is not None else self.e(dims[0][1])
            t = CT[self.etype(Name(arr.n))]
            elt = self.index_c(dims, [ElemWrap("_kk", "i") if isinstance(a, Rng) else a for a in arr.args],
                               self.var_c(arr.n))
            if n == "sum":
                return (f"([&](){{ {t} _acc = 0; for (int _kk = {lo}; _kk <= {hi}; ++_kk) _acc = _acc + {elt}; "
                        f"return _acc; }}())")
            op = ">" if n == "maxval" else "<"
            return (f"([&](){{ {t} _acc = -nmp_huge<{t}>(); "
                    f"for (int _kk = {lo}; _kk <= {hi}; ++_kk) {{ {t} _v = {elt}; if (_v {op} _acc) _acc = _v; }} "
                    f"return _acc; }}())").replace("-nmp_huge", "-nmp_huge" if n == "maxval" else "+nmp_huge")
        if n == "present":
            return f"({cname(pos[0].n)} != nullptr)"
        if n == "size":
            d = self.dims_of(pos[0].n)
            return f"((({self.e(d[0][1])})-({self.e(d[0][0])}))+1)"
        raise NameError(f"{self.c.u.name}: unsupported intrinsic {n}")

    # ---- calls ---------------------------------------------------------------------------------
    def call_fn(self, r, args):
        _, mod, unit = r
        return self.call(unit, mod, args, as_expr=True)

    def call(self, unit: Unit, mod: str, args, as_expr=False):
        self.p.used_units.append((mod, unit.name))
        UnitEmitter(self.p, unit).scan_decls()
        dummies = unit.args
        actual = list(args)
        # keyword args
        if any(isinstance(a, tuple) for a in actual):
            pos = [a for a in actual if not isinstance(a, tuple)]
            kws = {a[1]: a[2] for a in actual if isinstance(a, tuple)}
            actual = pos + [kws.get(d) for d in dummies[len(pos):]]
        out = ["ms"]
        pre = []
        for k, d in enumerate(dummies):
            ds = unit.syms.get(d)
            if ds is None:
                raise NameError(f"{unit.name}: dummy {d} undeclared")
            a = actual[k] if k < len(actual) else None
            if ds.t == "c":
                continue
            if a is None:
                if ds.optional:
                    out.append("nullptr")
                    continue
                raise ValueError(f"call {unit.name}: missing arg {d}")
            if ds.dims:
                out.append(self.array_actual(a))
            elif ds.optional:
                ac = self.e(a)
                if isinstance(a, (Name, Ref, Comp)) and self.is_lvalue(a):
                    out.append(f"&({ac})")
                else:
                    tname = f"_t{self.c.tmp}"
                    self.c.tmp += 1
                    self.c.decl_extra.append(f"{CT[ds.t]} {tname};")
                    pre.append(f"{tname} = {ac};")
                    out.append(f"&{tname}")
            else:
                ac = self.e(a)
                if ds.intent == "in" or (ds.intent is None and not UnitEmitter(self.p, unit).assigned(d)):
                    out.append(ac)
                else:
                    if isinstance(a, (Name, Ref, Comp)) and self.is_lvalue(a):
                        out.append(ac)
                    else:
                        tname = f"_t{self.c.tmp}"
                        self.c.tmp += 1
                        self.c.decl_extra.append(f"{CT[ds.t] if not ds.t.startswith('T:') else ds.t[2:]} {tname};")
                        pre.append(f"{tname} = {ac};")
                        out.append(tname)
        fname = f"{self.p.ns_of[mod]}::{cname(unit.name)}"
        call = f"{fname}({', '.join(out)})"
        if pre:
            if as_expr:
                return f"([&](){{ {' '.join(pre)} return {call}; }}())"
            return " ".join(pre) + " " + call
        return call

    def is_value_dummy(self, unit, d):
        return False

    def is_lvalue(self, a):
        if isinstance(a, Name):
            r = self.sym_of(a.n)
            if r and r[0] in ("local", "sym") and r[2].param is None:
                mac = self.p.opt_macros.get((r[1], a.n)) if r[0] == "sym" else None
                return mac is None
            return False
        if isinstance(a, Ref):
            r = self.sym_of(a.n)
            return bool(r and r[0] in ("local", "sym") and r[2].dims)
        if isinstance(a, Comp):
            return True
        return False

    def array_actual(self, a):
        if isinstance(a, Name):
            r = self.sym_of(a.n)
            if not r[2].dims:
                raise TypeError(f"scalar {a.n} passed to array dummy")
            return self.var_c(a.n)
        if isinstance(a, Comp):
            f = self.comp_field(a)
            base = f"{self.var_c(a.base.n)}.{cname(a.field)}"
            if a.args is None:
                return base
            idx = [x.lo if isinstance(x, Rng) and x.lo is not None else
                   (f.dims[k][0] if isinstance(x, Rng) else x) for k, x in enumerate(a.args)]
            return "&" + self.index_c(f.dims, idx, base)
        if isinstance(a, Ref):
            r = self.sym_of(a.n)
            dims = r[2].dims
            idx = [x.lo if isinstance(x, Rng) and x.lo is not None else
                   (dims[k][0] if isinstance(x, Rng) else x) for k, x in enumerate(a.args)]
            return "&" + self.index_c(dims, idx, self.var_c(a.n))
        raise TypeError(f"array actual {a}")


def maxt(a, b):
    order = {"i": 0, "r": 1, "d": 2, "l": -1}
    if a == "l" or b == "l":
        return "l"
    return a if order.get(a, 1) >= order.get(b, 1) else b


def cname(n):
    reserved = {"int", "float", "double", "char", "long", "short", "auto", "register", "default", "new",
                "delete", "this", "class", "union", "struct", "template", "typename", "case", "switch",
                "signed", "unsigned", "const", "volatile", "static", "extern", "inline", "true", "false",
                "or", "and", "not", "xor", "small", "near", "far", "min", "max", "abs", "exp", "log", "pow",
                "sqrt", "rc", "ms", "k", "void", "this", "friend", "operator", "private", "public", "protected",
                "virtual", "try", "catch", "throw", "goto", "do", "while", "for", "if", "else", "return", "break",
                "continue", "sizeof", "typedef", "enum", "bool", "asm", "export", "mutable", "explicit",
                "namespace", "using", "wchar_t", "round", "trunc", "floor", "fabs", "fmod", "sin", "cos", "tan"}
    return n + "_" if n in reserved and n not in ("k",) else n


# ------------------------------------------------------------------------------------------------
# statements
# ------------------------------------------------------------------------------------------------

class UnitEmitter:
    def __init__(self, prog: Program, unit: Unit):
        self.p = prog
        self.u = unit
        self.ctx = Ctx(prog, unit)
        self.em = Emitter(prog, self.ctx)
        self.ctx.ue = self
        self.lines: list[str] = []
        self.loop_names: list[str | None] = []
        self.labels_used: set[str] = set()

    # -- declarations ------------------------------------------------------------------------
    def scan_decls(self):
        u = self.u
        if getattr(u, "_body", None) is not None:
            return u._body
        u._body = self._scan_decls()
        return u._body

    def _scan_decls(self):
        body = []
        u = self.u
        u.uses = []
        for ln, s in u.stmts:
            ls = s.lower()
            m = re.match(r"^use\s+(\w+)\s*(?:,\s*only\s*:\s*(.*))?$", ls)
            if m:
                only = None
                if m.group(2):
                    only = {x.strip().split("=>")[0].strip() for x in m.group(2).split(",")}
                u.uses.append((m.group(1), only))
                continue
            if ls.startswith(("implicit", "save ", "save")) and not re.match(r"^save\w", ls):
                if ls.startswith("save"):
                    continue
                continue
            if try_decl(s, u.syms, None):
                continue
            m = re.match(r"^parameter\s*\((.*)\)\s*$", s, re.I)
            if m:
                for ent in split_top(m.group(1)):
                    nm, v = ent.split("=", 1)
                    u.syms[nm.strip().lower()].param = parse_expr(v)
                continue
            if ls.startswith("data "):
                apply_data(s, u.syms)
                continue
            body.append((ln, s))
        for a in u.args:
            if a in u.syms:
                u.syms[a].dummy = True
        if u.kind == "fn" and u.result not in u.syms:
            u.syms[u.result] = Sym(u.result, u.rtype or "r")
        elif u.kind == "fn" and u.rtype:
            u.syms[u.result].t = u.rtype
        # statement functions: name(args) = expr where name undeclared-array or declared scalar
        rest = []
        for ln, s in body:
            m = re.match(r"^(\w+)\s*\(([\w\s,]*)\)\s*=\s*(.*)$", s)
            if m and not rest:
                nm = m.group(1).lower()
                sym = u.syms.get(nm)
                if sym is not None and not sym.dims:
                    u.stmtfns[nm] = ([x.strip().lower() for x in m.group(2).split(",")], parse_expr(m.group(3)))
                    continue
            rest.append((ln, s))
        u.ext1 = "im"
        return rest

    def decl_lines(self):
        out = []
        u = self.u
        for nm, s in u.syms.items():
            if s.dummy or s.t == "c":
                continue
            if u.kind == "fn" and nm == u.result:
                continue
            if u.name == "noahmpdrv_run" and nm in getattr(self.p, "drv_opt", {}):
                continue
            if nm in self.p.drop_locals.get(u.name, set()):
                continue
            ctype = CT.get(s.t) or s.t[2:]
            if s.param is not None:
                if isinstance(s.param, list):
                    vals = ", ".join(self.em.e(v) for v in s.param)
                    out.append(f"const {ctype} {cname(nm)}[{len(s.param)}] = {{{vals}}};")
                else:
                    out.append(f"const {ctype} {cname(nm)} = ({ctype})({self.em.e(s.param)});")
                continue
            if s.dims:
                n = self.const_extent(s.dims)
                init = ""
                if s.data:
                    vals = ", ".join(self.em.e(v) for v in s.data)
                    if len(s.data) == 1 and n > 1:
                        vals = ", ".join([self.em.e(s.data[0])] * n)
                    init = f" = {{{vals}}}"
                elif s.init is not None:
                    init = " = {" + ", ".join([self.em.e(s.init)] * n) + "}"
                out.append(f"{ctype} {cname(nm)}[{n}]{init};")
            else:
                init = ""
                if s.init is not None:
                    init = f" = {self.em.e(s.init)}"
                elif s.data:
                    init = f" = {self.em.e(s.data[0])}"
                elif ctype in ("real_t", "double", "int"):
                    init = " = 0"
                elif ctype == "bool":
                    init = " = false"
                out.append(f"{ctype} {cname(nm)}{init};")
        return out

    def const_extent(self, dims):
        n = 1
        for lo, hi in dims:
            n *= self.const_int(hi) - self.const_int(lo) + 1
        return n

    def const_int(self, e):
        v = self.p.const_eval(self.ctx, e)
        if not isinstance(v, int):
            raise ValueError(f"{self.u.name}: non-constant extent {e}")
        return v

    def assigned(self, name):
        nm = re.escape(name)
        pat = re.compile(r"(?<![=<>/\w%])" + nm + r"\s*(\([^=]*?\))?\s*=(?!=)", re.I)
        callpat = re.compile(r"call\s+\w+\s*\((.*[^\w%])?" + nm + r"(?!\w)", re.I)
        dopat = re.compile(r"^\s*(\w+\s*:\s*)?do\s+" + nm + r"\s*=", re.I)
        for ln, st in self.u.stmts:
            low = st.lower()
            if re.match(r"^\s*(real|integer|logical|type|character|double)", low):
                continue
            if pat.search(st) or callpat.search(st) or dopat.match(st):
                return True
        return False

    def proto(self):
        u = self.u
        ps = ["NmpState& ms"]
        dm = getattr(self.p, "drv_opt", {}) if u.name == "noahmpdrv_run" else {}
        for a in u.args:
            if a in dm:
                continue
            s = u.syms.get(a)
            if s is None:
                raise NameError(f"{u.name}: undeclared dummy {a}")
            if s.t == "c":
                continue
            ctype = CT.get(s.t) or s.t[2:]
            if s.dims:
                const = "const " if s.intent == "in" else ""
                ps.append(f"{const}{ctype}* __restrict__ {cname(a)}")
            elif s.optional:
                const = "const " if s.intent == "in" else ""
                ps.append(f"{const}{ctype}* {cname(a)}")
            elif s.intent == "in" or (s.intent is None and not self.assigned(a)):
                ps.append(f"const {ctype}& {cname(a)}")
            else:
                ps.append(f"{ctype}& {cname(a)}")
        if getattr(self, "col_loop", None):
            ps.append("int _col")
        rt = CT.get(u.rtype or "r") if u.kind == "fn" else "void"
        return f"__device__ {rt} {cname(u.name)}({', '.join(ps)})"

    # -- body ------------------------------------------------------------------------------------
    def emit(self):
        body = self.scan_decls()
        tree = build_tree(body)
        code = []
        self.block(tree, code, 1)
        decls = self.decl_lines()
        sf = []
        for nm, (args, ex) in self.u.stmtfns.items():
            ps = ", ".join(f"real_t {cname(a)}" for a in args)
            # shadow locals by lambda params
            sf.append(f"auto {nm}_sf = [&]({ps}) -> real_t {{ return {self.em.e(ex)}; }};")
        out = [self.proto() + " {"]
        if self.u.kind == "fn":
            out.append(f"  {CT.get(self.u.rtype or 'r')} _result = 0;")
        out += ["  " + d for d in decls]
        out += ["  " + d for d in self.ctx.decl_extra]
        out += ["  " + d for d in sf]
        out += code
        if self.u.kind == "fn":
            out.append("  return _result;")
        out.append("}")
        return "\n".join(out)

    def block(self, nodes, out, ind):
        for nd in nodes:
            self.node(nd, out, ind)

    def node(self, nd, out, ind):
        pad = "  " * ind
        k = nd[0]
        if k == "if":
            first = True
            for cond, body in nd[1]:
                if cond is None:
                    out.append(pad + "} else {")
                else:
                    c = self.em.e(parse_expr(cond))
                    out.append(pad + (f"if ({c}) {{" if first else f"}} else if ({c}) {{"))
                first = False
                self.block(body, out, ind + 1)
            out.append(pad + "}")
        elif k == "do" and getattr(self, "col_loop", None) and ind == 1                 and nd[2].lower() == self.col_loop[0] and nd[4].strip().lower() == self.col_loop[1]:
            out.append(pad + f"{cname(nd[2].lower())} = _col;")
            out.append(pad + "{")
            self.block(nd[6], out, ind + 1)
            out.append(pad + "}")
        elif k == "do":
            name, var, lo, hi, step, body = nd[1:]
            self.loop_names.append(name)
            v = self.em.e(parse_expr(var))
            lo_c, hi_c = self.em.e(parse_expr(lo)), self.em.e(parse_expr(hi))
            st = self.em.e(parse_expr(step)) if step else "1"
            n = f"_n{len(self.loop_names)}_{ind}"
            out.append(pad + "{")
            out.append(pad + f"  int {n} = (({hi_c}) - ({lo_c}) + ({st})) / ({st});")
            out.append(pad + f"  for ({v} = {lo_c}; {n} > 0; --{n}, {v} += ({st})) {{")
            self.block(body, out, ind + 2)
            if name:
                out.append(pad + f"    _cycle_{name}:;")
            out.append(pad + "  }")
            out.append(pad + "}")
            if name:
                out.append(pad + f"_exit_{name}:;")
            self.loop_names.pop()
        elif k == "dowhile":
            name, cond, body = nd[1:]
            self.loop_names.append(name)
            out.append(pad + f"while ({self.em.e(parse_expr(cond))}) {{")
            self.block(body, out, ind + 1)
            if name:
                out.append(pad + f"  _cycle_{name}:;")
            out.append(pad + "}")
            if name:
                out.append(pad + f"_exit_{name}:;")
            self.loop_names.pop()
        elif k == "select":
            sel = self.em.e(parse_expr(nd[1]))
            first = True
            for cases, body in nd[2]:
                if cases is None:
                    out.append(pad + ("} else {" if not first else "{"))
                else:
                    conds = []
                    for c in split_top(cases):
                        if ":" in c:
                            lo, hi = c.split(":")
                            parts = []
                            if lo.strip():
                                parts.append(f"({sel}) >= ({self.em.e(parse_expr(lo))})")
                            if hi.strip():
                                parts.append(f"({sel}) <= ({self.em.e(parse_expr(hi))})")
                            conds.append("(" + " && ".join(parts) + ")")
                        else:
                            conds.append(f"(({sel}) == ({self.em.e(parse_expr(c))}))")
                    cc = " || ".join(conds)
                    out.append(pad + (f"if ({cc}) {{" if first else f"}} else if ({cc}) {{"))
                first = False
                self.block(body, out, ind + 1)
            out.append(pad + "}")
        elif k == "stmt":
            ln, s = nd[1], nd[2]
            try:
                for line in self.simple(s):
                    out.append(pad + line)
            except Exception as exc:  # noqa: BLE001
                raise type(exc)(f"{self.u.name} line {ln}: {s}: {exc}") from exc
        elif k == "label":
            out.append(pad + f"L_{nd[1]}:;")
            self.block([nd[2]], out, ind)
        else:
            raise ValueError(k)

    def simple(self, s):
        ls = s.lower()
        m = re.match(r"^(\d+)\s+(.*)$", s)
        if m:
            return [f"L_{m.group(1)}:;"] + self.simple(m.group(2))
        if ls in ("continue",):
            return [";"]
        if ls == "return":
            return ["return _result;" if self.u.kind == "fn" else "return;"]
        m = re.match(r"^exit(\s+(\w+))?$", ls)
        if m:
            nm = m.group(2)
            if nm and (not self.loop_names or self.loop_names[-1] != nm):
                return [f"goto _exit_{nm};"]
            return ["break;"]
        m = re.match(r"^cycle(\s+(\w+))?$", ls)
        if m:
            nm = m.group(2)
            if nm and (not self.loop_names or self.loop_names[-1] != nm):
                return [f"goto _cycle_{nm};"]
            return ["continue;"]
        m = re.match(r"^go\s*to\s+(\d+)$", ls)
        if m:
            return [f"goto L_{m.group(1)};"]
        if re.match(r"^(write|print)\b", ls) or ls.startswith("flush"):
            return []
        if re.match(r"^stop\b", ls):
            return ["NMP_STOP();"]
        m = re.match(r"^call\s+(\w+)\s*(\((.*)\))?\s*$", s, re.I)
        if m:
            nm = m.group(1).lower()
            if nm in DROP_CALLS:
                return ["NMP_STOP();"] if "fatal" in nm else []
            args = Parser(tokenize("(" + (m.group(3) or "") + ")")) if m.group(2) else None
            if args:
                args.take("(")
                al = args.arglist()
            else:
                al = []
            r = self.p.resolve(self.ctx, nm)
            if not r or r[0] != "unit":
                raise NameError(f"call to unknown {nm}")
            return [self.em.call(r[2], r[1], al) + ";"]
        # assignment
        lhs, rhs = split_assign(s)
        if lhs is None:
            raise SyntaxError(f"unhandled statement: {s}")
        L = parse_expr(lhs)
        lname = L.n if isinstance(L, (Name, Ref)) else (L.base.n if isinstance(L, Comp) else None)
        r = self.p.resolve(self.ctx, lname) if lname else None
        if r and r[0] in ("local", "sym") and r[2].t == "c":
            return []           # character assignment (errmsg)
        if isinstance(L, Name) and r and r[0] == "sym" and self.p.opt_macros.get((r[1], L.n)):
            return []           # option words are compile-time constants
        if rhs.strip().startswith("(/") and rhs.strip().endswith("/)"):
            vals = [parse_expr(x) for x in split_top(rhs.strip()[2:-2])]
            shape = self.lhs_shape(L)
            lo, hi, mk = shape
            lt = self.em.etype(Name(L.n)) if isinstance(L, Ref) else "r"
            cv = ", ".join(f"({CT[lt]})({self.em.e(v)})" for v in vals)
            return [f"{{ const {CT[lt]} _ac[{len(vals)}] = {{{cv}}}; "
                    f"for (int _e = {lo}; _e <= {hi}; ++_e) {mk('_e')} = _ac[_e - ({lo})]; }}"]
        R = parse_expr(rhs)
        if isinstance(L, Name):
            r = self.p.resolve(self.ctx, L.n)
            if r and r[0] in ("local", "sym") and r[2].dims and len(r[2].dims) > 1:
                return self.assign_flat(L, R, r[2])
        return self.assign(L, R)

    def assign_flat(self, L, R, sym):
        em = self.em
        n = 1
        for lo, hi in sym.dims:
            n *= self.const_int(hi) - self.const_int(lo) + 1

        def rec(x):
            if isinstance(x, Name):
                r = self.p.resolve(self.ctx, x.n)
                if r and r[0] in ("local", "sym") and r[2].dims:
                    return f"{em.var_c(x.n)}[_e]"
                return em.e(x)
            if isinstance(x, Bin):
                return f"({rec(x.l)}{x.op}{rec(x.r)})"
            if isinstance(x, Un):
                return f"({x.op}{rec(x.e)})"
            return em.e(x)
        return [f"for (int _e = 0; _e < {n}; ++_e) {em.var_c(L.n)}[_e] = {rec(R)};"]

    def assign(self, L, R):
        em = self.em
        # array-valued LHS?
        shape = self.lhs_shape(L)
        if shape is None:
            lt = em.etype(L) if not (isinstance(L, Name) and self.u.kind == "fn" and L.n == self.u.result) \
                else (self.u.rtype or "r")
            lc = em.e(L)
            rc = em.e(R)
            if lt in ("r", "d", "i") and em.etype(R) != lt:
                rc = f"({CT[lt]})({rc})"
            return [f"{lc} = {rc};"]
        lo, hi, make_lhs = shape
        if hi is None:
            ext = self.rhs_extent(R)
            hi = f"(({lo}) + ({ext}) - 1)"
        body_l = make_lhs("_e")
        body_r = self.elemental(R, "_e", lo)
        lt = em.etype(L if not isinstance(L, Ref) else Name(L.n)) if not isinstance(L, Comp) else em.comp_field(L).t
        return [f"for (int _e = {lo}; _e <= {hi}; ++_e) {body_l} = ({CT.get(lt, 'real_t')})({body_r});"]

    def lhs_shape(self, L):
        em = self.em
        if isinstance(L, Name):
            r = self.p.resolve(self.ctx, L.n)
            if r and r[0] in ("local", "sym") and r[2].dims:
                dims = r[2].dims
                if len(dims) != 1:
                    raise NotImplementedError("whole multi-dim assignment")
                lo, hi = em.e(dims[0][0]), em.e(dims[0][1])
                return lo, hi, lambda v: em.index_c(dims, [ElemWrap(v, "i")], em.var_c(L.n))
            return None
        if isinstance(L, Comp):
            f = em.comp_field(L)
            if f.dims and L.args is None:
                lo, hi = em.e(f.dims[0][0]), em.e(f.dims[0][1])
                base = f"{em.var_c(L.base.n)}.{cname(L.field)}"
                return lo, hi, lambda v: em.index_c(f.dims, [ElemWrap(v, "i")], base)
            if f.dims and any(isinstance(a, Rng) for a in L.args):
                raise NotImplementedError("component section")
            return None
        if isinstance(L, Ref):
            r = self.p.resolve(self.ctx, L.n)
            if not (r and r[2].dims):
                raise NameError(f"assignment to non-array ref {L.n}")
            dims = r[2].dims
            secs = [k for k, a in enumerate(L.args) if isinstance(a, Rng)]
            if not secs:
                return None
            if len(secs) != 1:
                raise NotImplementedError("multi-section assignment")
            k = secs[0]
            a = L.args[k]
            lo = em.e(a.lo) if a.lo is not None else em.e(dims[k][0])
            if a.hi is not None:
                hi = em.e(a.hi)
            elif dims[k][1] is not None:
                hi = em.e(dims[k][1])
            else:
                hi = None
            def mk(v, L=L, k=k, dims=dims):
                args = list(L.args)
                args[k] = ElemWrap(v, "i")
                return em.index_c(dims, args, em.var_c(L.n))
            return lo, hi, mk
        return None

    def section_range(self, R):
        em = self.em
        found = []

        def rec(x):
            if found:
                return
            if isinstance(x, Ref):
                r = self.p.resolve(self.ctx, x.n)
                if r and r[0] in ("local", "sym") and r[2].dims:
                    for k, a in enumerate(x.args):
                        if isinstance(a, Rng):
                            lo = a.lo if a.lo is not None else r[2].dims[k][0]
                            hi = a.hi if a.hi is not None else r[2].dims[k][1]
                            found.append((em.e(lo), em.e(hi)))
                            return
                for a in x.args:
                    if not isinstance(a, tuple):
                        rec(a)
            elif isinstance(x, Name):
                r = self.p.resolve(self.ctx, x.n)
                if r and r[0] in ("local", "sym") and r[2].dims:
                    found.append((em.e(r[2].dims[0][0]), em.e(r[2].dims[0][1])))
            elif isinstance(x, Bin):
                rec(x.l)
                rec(x.r)
            elif isinstance(x, Un):
                rec(x.e)
        rec(R)
        if not found:
            raise ValueError("no section")
        return found[0]

    def rhs_extent(self, R):
        em = self.em
        found = []

        def rec(x):
            if found:
                return
            if isinstance(x, Name):
                r = self.p.resolve(self.ctx, x.n)
                if r and r[0] in ("local", "sym") and r[2].dims:
                    d = r[2].dims[0]
                    found.append(f"(({em.e(d[1])})-({em.e(d[0])})+1)")
            elif isinstance(x, Ref):
                r = self.p.resolve(self.ctx, x.n)
                if r and r[0] in ("local", "sym") and r[2].dims:
                    for k, a in enumerate(x.args):
                        if isinstance(a, Rng) and a.lo is not None and a.hi is not None:
                            found.append(f"(({em.e(a.hi)})-({em.e(a.lo)})+1)")
                            return
                        if isinstance(a, Rng) and r[2].dims[k][1] is not None:
                            d = r[2].dims[k]
                            found.append(f"(({em.e(d[1])})-({em.e(d[0])})+1)")
                            return
                for a in x.args:
                    if not isinstance(a, tuple):
                        rec(a)
            elif isinstance(x, Bin):
                rec(x.l)
                rec(x.r)
            elif isinstance(x, Un):
                rec(x.e)
        rec(R)
        if not found:
            raise ValueError("cannot size array assignment")
        return found[0]

    def elemental(self, R, v, lhs_lo):
        """Render R elementwise; array refs aligned so that element 0 of each section = lhs_lo."""
        em = self.em

        def rec(x):
            if isinstance(x, Name):
                r = self.p.resolve(self.ctx, x.n)
                if r and r[0] in ("local", "sym") and r[2].dims:
                    dims = r[2].dims
                    return em.index_c(dims, [ElemWrap(f"({v}-({lhs_lo})+({em.e(dims[0][0])}))", "i")],
                                      em.var_c(x.n)).replace(f"(({v}", f"(({v}")
                return em.e(x)
            if isinstance(x, Comp):
                f = em.comp_field(x)
                if f.dims and x.args is None:
                    base = f"{em.var_c(x.base.n)}.{cname(x.field)}"
                    return em.index_c(f.dims, [ElemWrap(f"({v}-({lhs_lo})+({em.e(f.dims[0][0])}))", "i")], base)
                return em.e(x)
            if isinstance(x, Ref):
                r = self.p.resolve(self.ctx, x.n)
                if r and r[0] in ("local", "sym") and r[2].dims and any(isinstance(a, Rng) for a in x.args):
                    dims = r[2].dims
                    args = []
                    for k, a in enumerate(x.args):
                        if isinstance(a, Rng):
                            lo = em.e(a.lo) if a.lo is not None else em.e(dims[k][0])
                            args.append(ElemWrap(f"({v}-({lhs_lo})+({lo}))", "i"))
                        else:
                            args.append(a)
                    return em.index_c(dims, args, em.var_c(x.n))
                if r and r[0] == "unit":
                    return em.e(x)
                if not r:
                    # intrinsic over elemental args
                    sub = Ref(x.n, [ElemWrap(rec(a)) if not isinstance(a, tuple) else a for a in x.args])
                    return self.intrinsic_elem(sub, x)
                return em.e(x)
            if isinstance(x, Bin):
                if x.op == "**":
                    return em.pow(Bin("**", ElemWrap(rec(x.l), em.etype(x.l)), x.r))
                return f"({rec(x.l)}{x.op}{rec(x.r)})"
            if isinstance(x, Un):
                return f"({x.op}{rec(x.e)})"
            return em.e(x)
        return rec(R)

    def intrinsic_elem(self, sub, orig):
        em = self.em
        # temporarily treat ElemWrap as opaque expressions with known type
        return em.intrinsic(Ref(orig.n, [a for a in sub.args]))


@dataclass
class ElemWrap:
    code: str
    t: str = "r"


# hook ElemWrap into emitter
_orig_e = Emitter.e
_orig_etype = Emitter.etype


def _e(self, x):
    if isinstance(x, ElemWrap):
        return x.code
    return _orig_e(self, x)


def _etype(self, x):
    if isinstance(x, ElemWrap):
        return x.t
    return _orig_etype(self, x)


Emitter.e = _e
Emitter.etype = _etype


def split_assign(s):
    depth, q = 0, None
    for i, ch in enumerate(s):
        if q:
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "=" and depth == 0:
            nxt = s[i + 1:i + 2]
            prv = s[i - 1:i]
            if nxt == "=" or prv in ("<", ">", "/", "="):
                continue
            return s[:i].strip(), s[i + 1:].strip()
    return None, None


def build_tree(stmts):
    pos = 0

    def block(terms):
        nonlocal pos
        out = []
        while pos < len(stmts):
            ln, s = stmts[pos]
            ls = s.lower().strip()
            lsn = re.sub(r"^\w+\s*:\s*(?=(do|select|if)\b)", "", ls)
            name_m = re.match(r"^(\w+)\s*:\s*(do|select|if)\b", ls)
            cname_ = name_m.group(1) if name_m else None
            lab = re.match(r"^(\d+)\s+(.*)$", ls)
            if any(re.match(t, lsn) for t in terms):
                return out
            if re.match(r"^if\s*\(.*\)\s*then$", lsn):
                pos += 1
                branches = [(extract_paren(s[s.lower().index("if"):]), None)]
                body = block([r"^else", r"^end\s*if"])
                branches[-1] = (branches[-1][0], body)
                while True:
                    ln2, s2 = stmts[pos]
                    l2 = s2.lower().strip()
                    if re.match(r"^else\s*if", l2):
                        pos += 1
                        cond = extract_paren(s2[re.search(r"if", s2, re.I).start():])
                        body = block([r"^else", r"^end\s*if"])
                        branches.append((cond, body))
                    elif re.match(r"^else\b", l2):
                        pos += 1
                        body = block([r"^end\s*if"])
                        branches.append((None, body))
                    else:
                        pos += 1   # end if
                        break
                out.append(("if", branches))
                continue
            m = re.match(r"^do\s+(\w+)\s*=\s*(.*)$", lsn)
            if m:
                pos += 1
                parts = split_top(s[s.index("=") + 1:])
                var = m.group(1)
                lo, hi = parts[0], parts[1]
                step = parts[2] if len(parts) > 2 else None
                body = block([r"^end\s*do", r"^enddo"])
                pos += 1
                out.append(("do", cname_, var, lo, hi, step, body))
                continue
            m = re.match(r"^do\s+while\s*(\(.*\))\s*$", lsn)
            if m:
                pos += 1
                body = block([r"^end\s*do", r"^enddo"])
                pos += 1
                cond = extract_paren(s[re.search(r"while", s, re.I).start():])
                out.append(("dowhile", cname_, cond, body))
                continue
            m = re.match(r"^select\s+case\s*(\(.*\))\s*$", lsn)
            if m:
                pos += 1
                sel = extract_paren(s[re.search(r"case", s, re.I).start():])
                cases = []
                while True:
                    ln2, s2 = stmts[pos]
                    l2 = s2.lower().strip()
                    if re.match(r"^end\s*select", l2):
                        pos += 1
                        break
                    mm = re.match(r"^case\s*default", l2)
                    if mm:
                        pos += 1
                        cases.append((None, block([r"^case\b", r"^end\s*select"])))
                        continue
                    mm = re.match(r"^case\s*\((.*)\)", s2.strip(), re.I)
                    if mm:
                        pos += 1
                        cases.append((mm.group(1), block([r"^case\b", r"^end\s*select"])))
                        continue
                    raise SyntaxError(f"select: {s2}")
                out.append(("select", sel, cases))
                continue
            if re.match(r"^if\s*\(", lsn):
                cond = extract_paren(s[s.lower().index("if"):])
                rest = s[s.lower().index("if"):]
                rest = rest[rest.index("(") + len(cond) + 2:].strip()
                pos += 1
                out.append(("if", [(cond, [("stmt", ln, rest)])]))
                continue
            pos += 1
            out.append(("stmt", ln, s))
        return out

    tree = block([r"^\Z_never"])
    return tree


def extract_paren(s):
    i = s.index("(")
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return s[i + 1:j]
    raise SyntaxError(s)


# ------------------------------------------------------------------------------------------------
# constants, program assembly
# ------------------------------------------------------------------------------------------------

def const_eval(prog: Program, ctx: Ctx | None, e, modname=None):
    """Integer/real constant folding for extents and PARAMETERs (Python ints / floats)."""
    if isinstance(e, Num):
        return int(e.text) if e.t == "i" else float(e.text)
    if isinstance(e, Name):
        if e.n in prog.dim_subst:
            return prog.dim_subst[e.n]
        r = None
        if ctx is not None:
            r = prog.resolve(ctx, e.n)
        elif modname:
            r = prog.resolve_mod(modname, e.n)
        if r and r[0] in ("local", "sym") and r[2].param is not None and not isinstance(r[2].param, list):
            sub_ctx = ctx if r[0] == "local" else None
            return const_eval(prog, sub_ctx, r[2].param, r[1] if r[0] == "sym" else modname)
        raise ValueError(f"not constant: {e.n}")
    if isinstance(e, Un):
        v = const_eval(prog, ctx, e.e, modname)
        return -v
    if isinstance(e, Bin):
        a, b = const_eval(prog, ctx, e.l, modname), const_eval(prog, ctx, e.r, modname)
        if e.op == "+":
            return a + b
        if e.op == "-":
            return a - b
        if e.op == "*":
            return a * b
        if e.op == "/":
            return a // b if isinstance(a, int) and isinstance(b, int) else a / b
    raise ValueError(f"not constant: {e}")


Program.const_eval = lambda self, ctx, e: const_eval(self, ctx, e)


HELPERS = r"""
#ifndef NMP_REAL_DEFINED
#define NMP_REAL_DEFINED
#ifdef NMP_FP32
typedef float real_t;
#else
typedef double real_t;
#endif
#define RL(x) ((real_t)(x))
template <typename T> __device__ __forceinline__ T nmp_min(T a, T b) { return (b < a || a != a) ? b : a; }
template <typename T> __device__ __forceinline__ T nmp_max(T a, T b) { return (b > a || a != a) ? b : a; }
__device__ __forceinline__ int nmp_nint(double x) { return (int)round(x); }
__device__ __forceinline__ int nmp_nint(float x) { return (int)roundf(x); }
__device__ __forceinline__ int nmp_ipow(int b, int n) { int r = 1; for (int k = 0; k < n; ++k) r *= b; return r; }
template <typename T> __device__ __forceinline__ T nmp_powi(T x, int n) {
  // gcc __builtin_powi expansion (binary method) for n > 4
  T r = (T)1; T b = x; bool first = true;
  while (n) { if (n & 1) { r = first ? b : r * b; first = false; } n >>= 1; if (n) b = b * b; }
  return r;
}
template <typename T> __device__ __forceinline__ T nmp_huge();
template <> __device__ __forceinline__ double nmp_huge<double>() { return 1.7976931348623157e308; }
template <> __device__ __forceinline__ float nmp_huge<float>() { return 3.40282347e38f; }
template <> __device__ __forceinline__ int nmp_huge<int>() { return 2147483647; }
template <typename T> __device__ __forceinline__ T nmp_tiny();
template <> __device__ __forceinline__ double nmp_tiny<double>() { return 2.2250738585072014e-308; }
template <> __device__ __forceinline__ float nmp_tiny<float>() { return 1.17549435e-38f; }
template <typename T> __device__ __forceinline__ T nmp_epsilon();
template <> __device__ __forceinline__ double nmp_epsilon<double>() { return 2.220446049250313e-16; }
template <> __device__ __forceinline__ float nmp_epsilon<float>() { return 1.1920929e-07f; }
// libm: strict binary64 uses the engine's glibc-equal exp/log/pow (glibc_flt64.cuh, prepended by the host);
// log10 is fdlibm's construction on that log; the rest are CUDA's.  Fast and binary32 builds use CUDA's libm.
#if defined(NMP_FP32) || defined(NMP_FAST) || !defined(NMP_GLIBC64)
__device__ __forceinline__ double nmp_exp(double x) { return ::exp(x); }
__device__ __forceinline__ double nmp_log(double x) { return ::log(x); }
__device__ __forceinline__ double nmp_pow(double x, double y) { return ::pow(x, y); }
__device__ __forceinline__ double nmp_log10(double x) { return ::log10(x); }
#else
__device__ __forceinline__ double nmp_exp(double x) { return glibc_exp(x); }
__device__ __forceinline__ double nmp_log(double x) { return glibc_log(x); }
__device__ __forceinline__ double nmp_pow(double x, double y) { return glibc_pow(x, y); }
__device__ __forceinline__ double nmp_log10(double x) {
  // fdlibm e_log10 (Sun Microsystems, freely distributable): log10(x) = k*log10(2) + log(m)/ln(10)
  const double ivln10 = 4.34294481903251816668e-01, log10_2hi = 3.01029995663611771306e-01,
               log10_2lo = 3.69423907715893078616e-13, two54 = 1.80143985094819840000e+16;
  long long bits = __double_as_longlong(x);
  int hx = (int)(bits >> 32); unsigned lx = (unsigned)bits; int k = 0;
  if (hx < 0x00100000) {
    if (((hx & 0x7fffffff) | lx) == 0) return -two54 / 0.0;
    if (hx < 0) return (x - x) / 0.0;
    k -= 54; x *= two54; bits = __double_as_longlong(x); hx = (int)(bits >> 32);
  }
  if (hx >= 0x7ff00000) return x + x;
  k += (hx >> 20) - 1023;
  int i = (int)(((unsigned)k & 0x80000000u) >> 31);
  hx = (hx & 0x000fffff) | ((0x3ff - i) << 20);
  double y = (double)(k + i);
  x = __longlong_as_double(((long long)hx << 32) | (bits & 0xffffffffLL));
  double z = y * log10_2lo + ivln10 * glibc_log(x);
  return z + y * log10_2hi;
}
#endif
__device__ __forceinline__ float nmp_exp(float x) { return ::expf(x); }
__device__ __forceinline__ double nmp_1mexp(double x) { return RL(1.0) - nmp_exp(x); }
__device__ __forceinline__ float nmp_1mexp(float x) { return -::expm1f(x); }
__device__ __forceinline__ float nmp_log(float x) { return ::logf(x); }
__device__ __forceinline__ float nmp_pow(float x, float y) { return ::powf(x, y); }
__device__ __forceinline__ float nmp_log10(float x) { return ::log10f(x); }
template <typename T> __device__ __forceinline__ T nmp_tanh(T x) { return ::tanh(x); }
template <typename T> __device__ __forceinline__ T nmp_atan(T x) { return ::atan(x); }
template <typename T> __device__ __forceinline__ T nmp_tan(T x) { return ::tan(x); }
template <typename T> __device__ __forceinline__ T nmp_acos(T x) { return ::acos(x); }
template <typename T> __device__ __forceinline__ T nmp_cos(T x) { return ::cos(x); }
template <typename T> __device__ __forceinline__ T nmp_sin(T x) { return ::sin(x); }
template <typename T> __device__ __forceinline__ T nmp_asin(T x) { return ::asin(x); }
__device__ int nmp_stop_flag;
#define NMP_STOP() atomicExch(&nmp_stop_flag, 1)
#endif
"""


def build(args):
    files = [
        (args.lsm, False), (args.glacier, False), (args.drv, False), (args.tables, False),
        (args.sfcdiff, True),
    ]
    keep = {
        "module_sf_noahmplsm": "*", "noahmp_glacier_routines": "*", "noahmpdrv": {"noahmpdrv_run",
        "transfer_mp_parameters", "penman"}, "sfc_diff": {"stability"}, "noahmp_tables": set(),
    }
    modules = load_program(files, keep)
    ck = Module("ccpp_kinds")
    for nm in ("kind_phys", "kind_dbl_prec", "kind_dyn"):
        ck.syms[nm] = Sym(nm, "i", param=Num("8", "i"))
    modules["ccpp_kinds"] = ck
    ns_of = {m: "nmp_" + {"module_sf_noahmplsm": "lsm", "noahmp_glacier_globals": "glg",
                          "noahmp_glacier_routines": "gla", "noahmpdrv": "drv", "noahmp_tables": "tab",
                          "sfc_diff": "sfd", "module_sf_noahmp_glacier": "gli"}.get(m, m) for m in modules}
    opt = {}
    for mname, m in modules.items():
        for n, s in m.syms.items():
            if (n.startswith("opt_") or n == "dveg") and s.param is None and s.t == "i":
                opt[(mname, n)] = "NMP_OPT_DVEG" if n == "dveg" else "NMP_" + n.upper()
    state_modules = {"noahmp_tables": "tb", "module_sf_noahmplsm": "tb"}
    prog = Program(modules, opt, state_modules, None, ns_of)
    prog.builtins = {"fpvs": ("nmp_fpvs", "r")}
    prog.dim_subst = {"nsnow": 3, "nsoil": 4, "nband": 2, "km": 4, "lsnowl": -2}
    prog.drop_locals = {}
    # the driver's iopt_* words map to the same macros
    drv_opt = {"idveg": "NMP_OPT_DVEG", "iopt_crs": "NMP_OPT_CRS", "iopt_btr": "NMP_OPT_BTR",
               "iopt_run": "NMP_OPT_RUN", "iopt_sfc": "NMP_OPT_SFC", "iopt_frz": "NMP_OPT_FRZ",
               "iopt_inf": "NMP_OPT_INF", "iopt_rad": "NMP_OPT_RAD", "iopt_alb": "NMP_OPT_ALB",
               "iopt_snf": "NMP_OPT_SNF", "iopt_tbot": "NMP_OPT_TBOT", "iopt_stc": "NMP_OPT_STC",
               "iopt_trs": "NMP_OPT_TRS", "iopt_diag": "NMP_OPT_DIAG", "iopt_rsf": "NMP_OPT_RSF",
               "iopt_soil": "NMP_OPT_SOIL", "iopt_pedo": "NMP_OPT_PEDO", "iopt_crop": "NMP_OPT_CROP",
               "iopt_gla": "NMP_OPT_GLA", "iopt_z0m": "NMP_OPT_Z0M", "iopt_water": "NMP_OPT_WATER"}
    prog.drv_opt = drv_opt
    # emission worklist
    entry = [("noahmpdrv", "noahmpdrv_run")]
    done, order, bodies = set(), [], {}
    work = list(entry)
    while work:
        mod, name = work.pop()
        if (mod, name) in done:
            continue
        done.add((mod, name))
        unit = modules[mod].units[name]
        ue = UnitEmitter(prog, unit)
        if name == "noahmpdrv_run":
            ue.col_loop = ("i", "im")
        prog.used_units = []
        try:
            bodies[(mod, name)] = ue.emit()
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {mod}.{name}: {exc}", file=sys.stderr)
            raise
        order.append((mod, name, ue))
        for mu in prog.used_units:
            if mu not in done:
                work.append(mu)
    return prog, modules, order, bodies


def emit_module_consts(prog, modules, mname):
    m = modules[mname]
    dummy = Unit("sub", "_module_" + mname, [], None, mname)
    ctx = Ctx(prog, dummy)
    em = Emitter(prog, ctx)
    out = []
    for n, s in m.syms.items():
        if s.param is None or s.t == "c":
            continue
        ct = CT.get(s.t, "real_t")
        if isinstance(s.param, list):
            continue
        out.append(f"constexpr {ct} {cname(n)} = ({ct})({em.e(s.param)});")
    return out


def emit_struct(prog, modules, fields: dict, name, modname):
    dummy = Unit("sub", "_struct_" + name, [], None, modname)
    ctx = Ctx(prog, dummy)
    out = [f"struct {name} {{"]
    for n, s in fields.items():
        ct = CT.get(s.t) or s.t[2:]
        if s.t == "c":
            continue
        if s.dims:
            ext = 1
            for lo, hi in s.dims:
                ext *= const_eval(prog, None, hi, modname) - const_eval(prog, None, lo, modname) + 1
            out.append(f"  {ct} {cname(n)}[{ext}];")
        else:
            out.append(f"  {ct} {cname(n)};")
    out.append("};")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lsm", required=True)
    ap.add_argument("--glacier", required=True)
    ap.add_argument("--drv", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--sfcdiff", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout-out")
    args = ap.parse_args()
    prog, modules, order, bodies = build(args)
    out = ["// GENERATED by tools/noahmp_gfs/f2cu_noahmp.py from ufs-community/ccpp-physics (Apache-2.0).",
           "// Do not edit: regenerate.  Source files and their sha256 are in noahmp_gfs_sources.json.",
           HELPERS]
    # parameter type
    tfields = modules["module_sf_noahmplsm"].types["noahmp_parameters"]
    out += emit_struct(prog, modules, tfields, "noahmp_parameters", "module_sf_noahmplsm")
    # tables struct: noahmp_tables variables + psi tables + fpvs table
    tabf = {n: s for n, s in modules["noahmp_tables"].syms.items() if s.param is None and s.t != "c"}
    lsm_state = {n: s for n, s in modules["module_sf_noahmplsm"].syms.items()
                 if s.param is None and (("module_sf_noahmplsm", n) not in prog.opt_macros)}
    allf = dict(tabf)
    allf.update(lsm_state)
    out += emit_struct(prog, modules, allf, "NmpTables", "noahmp_tables")
    out.append("struct NmpFpvs { double c1xpvs, c2xpvs; double tbpvs[7501]; };")
    out.append("struct NmpState { const NmpTables* tb; const NmpFpvs* fp; };")
    out.append("__device__ __forceinline__ real_t nmp_fpvs(NmpState& ms, real_t t) {")
    out.append("  const NmpFpvs* f = ms.fp;")
    out.append("  real_t xj = nmp_min<real_t>(nmp_max<real_t>((real_t)f->c1xpvs + (real_t)f->c2xpvs*t, RL(1.0)), (real_t)7501);")
    out.append("  int jx = (int)(nmp_min<real_t>(xj, RL(7501) - RL(1.0)));")
    out.append("  return (real_t)f->tbpvs[jx-1] + (xj - jx)*((real_t)f->tbpvs[jx] - (real_t)f->tbpvs[jx-1]);")
    out.append("}")
    # module constants per namespace
    for mname in modules:
        consts = emit_module_consts(prog, modules, mname)
        if consts:
            out.append(f"namespace {prog.ns_of[mname]} {{")
            out += consts
            out.append("}")
    # prototypes then bodies
    for mod, name, ue in order:
        out.append(f"namespace {prog.ns_of[mod]} {{ {ue.proto()}; }}")
    for mod, name, ue in reversed(order):
        out.append(f"namespace {prog.ns_of[mod]} {{")
        out.append(bodies[(mod, name)])
        out.append("}")
    # ---- kernel wrapper for noahmpdrv_run: one thread a column
    drv = modules["noahmpdrv"].units["noahmpdrv_run"]
    fields, call, layout = [], [], []
    for a_ in drv.args:
        if a_ in prog.drv_opt:
            continue
        s_ = drv.syms[a_]
        if s_.t == "c":
            continue
        ct = CT[s_.t]
        if s_.dims:
            const = "const " if s_.intent == "in" else ""
            fields.append(f"  {const}{ct}* {cname(a_)};")
            call.append(f"A->{cname(a_)}")
            layout.append({"name": a_, "kind": "array", "ctype": ct, "rank": len(s_.dims), "intent": s_.intent,
                           "optional": s_.optional})
        elif s_.intent in ("out", "inout"):
            fields.append(f"  {ct}* {cname(a_)};")
            call.append(f"*A->{cname(a_)}")
            layout.append({"name": a_, "kind": "scalar_ptr", "ctype": ct, "intent": s_.intent})
        else:
            fields.append(f"  {ct} {cname(a_)};")
            call.append(f"A->{cname(a_)}")
            layout.append({"name": a_, "kind": "scalar", "ctype": ct, "intent": s_.intent})
    out.append("struct NmpDrvArgs {")
    out += fields
    out.append("};")
    out.append('extern "C" __global__ void noahmpdrv_run_kernel(const NmpTables* tb, const NmpFpvs* fp, '
               'const NmpDrvArgs* A) {')
    out.append("  int col = blockIdx.x * blockDim.x + threadIdx.x;")
    out.append("  if (col >= A->im) return;")
    out.append("  NmpState ms; ms.tb = tb; ms.fp = fp;")
    out.append(f"  nmp_drv::noahmpdrv_run(ms, {', '.join(call)}, col + 1);")
    out.append("}")
    open(args.out, "w", newline="\n").write("\n".join(out) + "\n")
    if args.layout_out:
        import json
        tl = []
        for n_, s_ in allf.items():
            dims = [[const_eval(prog, None, lo, "noahmp_tables" if n_ in tabf else "module_sf_noahmplsm"),
                     const_eval(prog, None, hi, "noahmp_tables" if n_ in tabf else "module_sf_noahmplsm")]
                    for lo, hi in (s_.dims or [])]
            cnt = 1
            for lo, hi in dims:
                cnt *= hi - lo + 1
            tl.append({"name": n_, "ctype": CT.get(s_.t), "count": cnt, "dims": dims,
                       "module": "noahmp_tables" if n_ in tabf else "module_sf_noahmplsm"})
        json.dump({"drv_args": layout, "tables": tl}, open(args.layout_out, "w"), indent=1)
    print(f"wrote {args.out}: {len(order)} units")



# ------------------------------------------------------------------------------------------------
# compile-time folding of intrinsic calls on constant arguments (gfortran folds them with MPFR,
# correctly rounded; a runtime libm call would differ in the last place for some arguments)
# ------------------------------------------------------------------------------------------------

def _const_real(em, e):
    """Python float value of a constant real expression (literals and PARAMETERs), else None."""
    try:
        if isinstance(e, Num):
            return float(e.text)
        if isinstance(e, Name):
            r = em.p.resolve(em.c, e.n)
            if r and r[0] in ("local", "sym") and r[2].param is not None and not isinstance(r[2].param, list):
                return _const_real(em, r[2].param)
            return None
        if isinstance(e, Un) and e.op == "-":
            v = _const_real(em, e.e)
            return None if v is None else -v
        if isinstance(e, Bin) and e.op in "+-*/":
            a, b = _const_real(em, e.l), _const_real(em, e.r)
            if a is None or b is None:
                return None
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[e.op]
    except (ValueError, ZeroDivisionError):
        return None
    return None


def fold_intrinsic(em, fn, arg):
    import decimal
    v = _const_real(em, arg)
    if v is None:
        return None
    ctx = decimal.Context(prec=60)
    d = decimal.Decimal(v)
    if fn == "exp":
        r = float(ctx.exp(d))
    elif fn == "log":
        r = float(ctx.ln(d))
    elif fn == "log10":
        r = float(ctx.log10(d))
    elif fn == "sqrt":
        r = float(ctx.sqrt(d))
    else:
        return None
    return f"RL({r.hex()})"


if __name__ == "__main__":
    main()
