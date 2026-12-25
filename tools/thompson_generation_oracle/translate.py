"""Translate a pinned Thompson numerical generation into a CUDA column.

The source generation is metadata. The parser rejects unknown statements;
it keeps Fortran array bounds, real kinds, expression order and loop order.
Initialization values are read back from that generation's Fortran init.
No math implementation is generated: CUDA uses WOOF's existing routines.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("lake_translation", ROOT / "tools/lake_wrf461_oracle/translate.py")
lake = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = lake
spec.loader.exec_module(lake)

TABLE_SHAPES = {
    **dict.fromkeys(("tcg_racg", "tmr_racg", "tcr_gacr", "tmg_gacr", "tnr_racg", "tnr_gacr"), [37, 37, 37, 37]),
    **dict.fromkeys(("tcs_racs1", "tmr_racs1", "tcs_racs2", "tmr_racs2", "tcr_sacr1", "tms_sacr1", "tcr_sacr2", "tms_sacr2", "tnr_racs1", "tnr_racs2", "tnr_sacr1", "tnr_sacr2"), [37, 9, 37, 37]),
    **dict.fromkeys(("tpi_qrfz", "tni_qrfz", "tpg_qrfz", "tnr_qrfz"), [37, 37, 45, 55]),
    **dict.fromkeys(("tpi_qcfz", "tni_qcfz"), [37, 100, 45, 55]),
    **dict.fromkeys(("tps_iaus", "tni_iaus", "tpi_ide"), [64, 55]),
    **dict.fromkeys(("t_efrw", "t_efsw"), [100, 100]),
    **dict.fromkeys(("tpc_wev", "tnc_wev", "tnr_rev"), [100, 37, 100]),
    "tnccn_act": [7, 9, 7, 5, 4],
}
ROUTINES = ("rslf", "rsif", "icedemott", "icekoop", "eff_aero", "activ_ncloud", "mp_thompson", "calc_effectrad", "calc_refl10cm")

RADAR_FIELDS = {
    **{n: ("double", ["50"], "") for n in ("xxds", "xdts", "xxdg", "xdtg")},
    "simpson": ("double", ["51"], ""),
    **{n: ("double", [], "") for n in ("k_w", "pi5", "lamda4")},
    **{n: ("cd", [], "") for n in ("m_w_0", "m_i_0")},
    "nrbins": ("int", [], "50"),
    "lamda_radar": ("double", [], "0.10"),
    "melt_outside_s": ("double", [], "0.9d0"),
    "melt_outside_g": ("double", [], "0.9d0"),
}
RADAR_STRINGS = ("mixingrulestring_s", "matrixstring_s", "inclusionstring_s", "hoststring_s", "hostmatrixstring_s", "hostinclusionstring_s", "mixingrulestring_g", "matrixstring_g", "inclusionstring_g", "hoststring_g", "hostmatrixstring_g", "hostinclusionstring_g")


def statements(path):
    active, stack, carry, start = True, [], "", 0
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if line.startswith("#"):
            if line.startswith("#if"):
                stack.append((active, False))
                active = False
            elif line.startswith("#else"):
                parent, take = stack[-1]
                active = parent and not take
            elif line.startswith("#endif"):
                active, _ = stack.pop()
            continue
        if not active:
            continue
        line = line.split("!", 1)[0].strip().lower()
        if not line:
            continue
        if not carry:
            start = lineno
        carry += " " + line.lstrip("&").rstrip("&").strip()
        if not line.endswith("&"):
            for part in lake.split(carry.strip(), ";"):
                yield start, part
            carry = ""
    assert not carry and not stack


def declaration(line):
    if "::" not in line:
        if re.match(r"(?:real|integer|logical|double precision)\s+\w", line):
            m = re.match(r"(double precision|real|integer|logical)\s+(.*)", line)
            line = m[1] + "::" + m[2]
        else:
            return None
    out = lake.declaration(line)
    if line.startswith("double precision") or "kind=r8size" in line.replace(" ", ""):
        for v in out:
            v.typ = "double"
    return out


def parse_source(path):
    module, routines, current, module_zone = {}, {}, None, True
    for n, line in statements(path):
        if line == "contains":
            module_zone = False
        start = re.match(r"(?:(real|double precision)\s+)?(subroutine|function)\s+(\w+)\s*(?:\((.*)\))?$", line)
        if start:
            current = dict(name=start[3], ret="float" if start[2] == "function" else "void", args=lake.split(start[4]) if start[4] else [], vars={}, body=[])
            routines[current["name"]] = current
            continue
        if line.startswith(("end subroutine", "end function")):
            current = None
            continue
        if line.startswith(("module ", "end module", "contains", "implicit ", "use ")):
            continue
        if line.startswith("character"):
            if "::" in line and current is not None:
                for name in lake.split(line.split("::", 1)[1]):
                    current["vars"][name.strip()] = lake.Variable(name.strip(), "int", [])
            continue
        decl = declaration(line)
        if decl is not None:
            if current is None and not module_zone:
                continue
            target = module if current is None else current["vars"]
            for v in decl:
                target[v.name] = v
        elif current is not None:
            current["body"].append((n, line))
    for name, shape in TABLE_SHAPES.items():
        module[name].dims = [str(v) for v in shape]
    for name, value in {"re_qc_bg": "2.49e-6", "re_qi_bg": "4.99e-6", "re_qs_bg": "9.99e-6"}.items():
        module[name] = lake.Variable(name, "float", [], initial=value, const=True)
    for name, (typ, dims, initial) in RADAR_FIELDS.items():
        module[name] = lake.Variable(name, typ, dims, initial=initial, const=bool(initial))
    for name in RADAR_STRINGS:
        module[name] = lake.Variable(name, "int", [], initial="0", const=True)
    return module, {k: routines[k] for k in ROUTINES}


def referenced(module, routines):
    text = " ".join(line for r in routines.values() for _, line in r["body"])
    names = set(re.findall(r"\b[a-z_]\w*\b", text)) & set(module)
    while True:
        more = set(re.findall(r"\b[a-z_]\w*\b", " ".join(module[k].initial + " " + " ".join(module[k].dims) for k in names))) & set(module)
        if more <= names:
            return names
        names |= more


class Expression(lake.Expression):
    def parse(self, minimum=0):
        # Reuse the checked Fortran parser. Array and intrinsic lowering is
        # supplied below; expressions retain their original grouping.
        return super().parse(minimum)


def expr(source, symbols, slices=None):
    source = re.sub(r"'([a-z])'", lambda m: str(ord(m[1])), source)
    source = re.sub(r"any\s*\(\s*(\w+)\s*\.eqv\.\s*\.true\.\s*\)", r"tc_any(\1,kts,kte)", source)
    value = lake.expr(source, symbols, slices)
    # Lower array calls recursively. All dimensions are known, including
    # the live kts:kte bounds of a column's private arrays.
    def lower_arrays(text):
        for name, var in sorted(symbols.items(), key=lambda p: -len(p[0])):
            if not var.dims:
                continue
            pattern = re.compile(r"\b" + re.escape(name) + r"\(")
            while match := pattern.search(text):
                begin, depth, end = match.end(), 1, match.end()
                while depth:
                    depth += (text[end] == "(") - (text[end] == ")")
                    end += 1
                args = lake.split(text[begin:end-1])
                if len(args) != len(var.dims):
                    raise ValueError((name, args, var.dims))
                index, stride = "0", "1"
                for arg, dim in zip(args, var.dims):
                    lo, hi = lake.bounds(dim)
                    index += f"+({arg}-({lake.expr(lo, symbols)}))*({stride})"
                    stride += f"*(({lake.expr(hi, symbols)})-({lake.expr(lo, symbols)})+1)"
                text = text[:match.start()] + name + "[" + index + "]" + text[end:]
        return text
    value = lower_arrays(value)
    value = re.sub(r"\blake_(div|pow|min|max|abs)\b", r"tc_\1", value)
    value = re.sub(r"\bcopysign\b", "tc_sign", value)
    # Keep a REAL parameter exponent REAL even when its value is an
    # integer. gfortran calls powf for x**3.0 and multiplies for x**3;
    # those operations have different float32 words on source columns.
    value = re.sub(r"\b(exp|dexp|alog|dlog|log|alog10|dlog10|sqrt|dsqrt|dabs|dmin1|dmax1|datan|atan|datan2|atan2|sngl|dfloat|present|any|sign)\s*\(", lambda m: "tc_" + {"dexp":"exp", "alog":"log", "dlog":"log", "alog10":"log10", "dlog10":"log10", "dsqrt":"sqrt", "dabs":"abs", "dmin1":"min", "dmax1":"max", "datan":"atan", "datan2":"atan2"}.get(m[1], m[1]) + "(", value)
    return value


def body_line(n, line, symbols, function):
    label = re.match(r"^(\d+)\s+(.*)", line)
    prefix = ""
    if label:
        prefix, line = "label_" + label[1] + ": ;\n", label[2]
    if line == "continue":
        return prefix
    if re.match(r"go\s*to\s+\d+", line):
        return prefix + "goto label_" + re.findall(r"\d+", line)[0] + ";"
    if line.startswith(("write", "print", "call wrf_")):
        return prefix + "// diagnostic only"
    if line == "return":
        return prefix + ("return result;" if function else "return;")
    if function and re.match(function + r"\s*=", line):
        return prefix + "result = " + expr(line.split("=", 1)[1], symbols) + ";"
    if line.startswith("call "):
        return prefix + expr(line[5:], symbols) + ";"
    if line.startswith(("if ", "if(", "else if", "elseif")):
        is_else, start = line.startswith("else"), line.index("(")
        depth, end = 0, 0
        for i in range(start, len(line)):
            depth += (line[i] == "(") - (line[i] == ")")
            if depth == 0:
                end = i
                break
        cond = expr(line[start+1:end], symbols)
        tail = line[end+1:].strip()
        lead = "} else if" if is_else else "if"
        return prefix + lead + "(" + cond + ") {" + ("" if tail == "then" else " " + body_line(n, tail, symbols, function) + " }")
    if line.startswith("do "):
        var, vals = line[3:].split("=", 1)
        var, vals = var.strip(), lake.split(vals)
        step = vals[2] if len(vals) == 3 else "1"
        op = ">=" if step.startswith("-") else "<="
        return prefix + f"for({var}={expr(vals[0], symbols)}; {var}{op}{expr(vals[1], symbols)}; {var}+={expr(step, symbols)}) {{"
    if line in ("enddo", "end do", "endif", "end if"):
        return prefix + "}"
    if line == "else":
        return prefix + "} else {"
    if line in ("cycle", "exit"):
        return prefix + {"cycle": "continue;", "exit": "break;"}[line]
    if line.startswith(("implicit", "data ")):
        return prefix
    if "=" in line:
        lhs, rhs = line.split("=", 1)
        base = lhs.strip().split("(")[0]
        if base in symbols and symbols[base].dims and (":" in lhs or "(" not in lhs):
            variable = symbols[base]
            if len(variable.dims) != 1:
                raise ValueError((n, "multidimensional whole-array assignment", line))
            lo, hi = lake.bounds(variable.dims[0])
            match = re.search(r"\(([^)]*):([^)]*)\)", lhs)
            if match:
                lo, hi = match[1].strip() or lo, match[2].strip() or hi
            return prefix + f"for(int _slice={expr(lo,symbols)};_slice<={expr(hi,symbols)};++_slice) " + expr(base + "(_slice)",symbols) + " = " + expr(rhs.strip(),symbols) + ";"
        return prefix + expr(lhs.strip(), symbols) + " = " + expr(rhs.strip(), symbols) + ";"
    raise ValueError((n, line))


def dump_init(source, directory):
    module, routines = parse_source(source)
    names = sorted(referenced(module, routines) - set(TABLE_SHAPES) - set(RADAR_STRINGS) - {"re_qc_bg", "re_qi_bg", "re_qs_bg"})
    names = [n for n in names if module[n].typ != "char"]
    code = ["subroutine dump_generation_coefficients()", "open(91,file='coefficients.bin',access='stream',form='unformatted',status='replace')"]
    code += ["write(91) " + name for name in names]
    code += ["close(91)", "end subroutine dump_generation_coefficients"]
    text = source.read_text()
    position = text.lower().rindex("end module module_mp_thompson")
    (directory / "module_mp_thompson-dump.F").write_text(text[:position] + "\n" + "\n".join(code) + "\n" + text[position:])
    driver = (ROOT / "tools/thompson_wrf461_oracle/dump_aux_tables.F90").read_text()
    driver = driver.replace("thompson_init,", "dump_generation_coefficients, thompson_init,")
    driver = driver.replace("  open(71", "  call dump_generation_coefficients()\n  open(71")
    (directory / "dump_coefficients.F90").write_text(driver)
    (directory / "coefficient-schema.json").write_text(json.dumps({n: vars(module[n]) for n in names}, indent=2))


#: Source lines where the freezing and melting of a whole species starts and where its number update starts.
LAST_LINES = (3604, 3635)


def rounded_at_the_end(text):
    """The freezing and melting of a whole species (first of LAST_LINES) and the terminal update of temperature, vapour,
    cloud, ice and rain, with each product rounded on its own as WRF rounds it.  A plain run compiles this column with
    fused multiply-adds, and what is left of a cloud frozen below -38 C is the rounding of these products."""
    level = r"\[0\+\(k-\(kts\)\)\*\(1\)\]"
    start, update = (text.index(f"// source:{line}\n") for line in LAST_LINES)
    whole, after = text[start:update], text[update:]
    factor = rf"\w+{level}|xri|xrc|xnc|\(-ni1d{level}\)|\(\(lfus2?\*ocp{level}\)\*xr[ic]\)"
    whole, taken = re.subn(rf"\(({factor})\*(odt|dt)\)", r"__fmul_rn(\1,\2)", whole)
    after, updated = re.subn(rf"\(((?:qi|ni|qr|nr)ten{level})\*dt\)", r"__fmul_rn(\1,dt)", after)
    if (taken, updated) != (16, 4):
        raise ValueError(("terminal products", taken, updated))
    return text[:start] + whole + after


def generate(source, directory, output, corrected=True):
    import numpy as np
    module, routines = parse_source(source)
    schema = json.loads((directory / "coefficient-schema.json").read_text())
    raw, offset, values = (directory / "coefficients.bin").read_bytes(), 0, {}
    # Integer dimensions are PARAMETERs in this module and precede arrays
    # in dependency order. Resolve them from the declarations themselves.
    dimenv = {"kts": 1, "kte": 64}
    unresolved = {n: v.initial for n, v in module.items() if v.typ == "int" and v.const and v.initial}
    while unresolved:
        progress = False
        for name, initial in list(unresolved.items()):
            try:
                dimenv[name] = eval(initial, {"__builtins__": {}}, dimenv)
            except NameError:
                continue
            del unresolved[name]
            progress = True
        if not progress:
            raise ValueError(unresolved)
    for name, v in schema.items():
        count = 1
        for dim in v["dims"]:
            lo, hi = lake.bounds(dim)
            count *= eval(hi, {"__builtins__": {}}, dimenv) - eval(lo, {"__builtins__": {}}, dimenv) + 1
        dtype = {"float": "<f4", "double": "<f8", "int": "<i4", "bool": "<i4", "cd": "<f8"}[v["typ"]]
        if v["typ"] == "cd":
            count *= 2
        a = np.frombuffer(raw, dtype, count, offset)
        values[name] = a.tolist()
        offset += a.nbytes
    if offset != len(raw):
        raise ValueError((offset, len(raw)))
    lines = ["// Generated Thompson numerical generation; source and init values are pinned.", "struct ThompsonColumn {", "int nz;"]
    for name in sorted(referenced(module, routines) | set(TABLE_SHAPES)):
        v = module[name]
        if name in TABLE_SHAPES:
            lines.append(f"const {v.typ}* {name};")
        elif name in values:
            def literal(x):
                if v.typ == "bool":
                    return "true" if x else "false"
                if v.typ == "int":
                    return str(x)
                return float(x).hex() + ("f" if v.typ == "float" else "")
            vs = values[name]
            if v.typ == "cd":
                lines.append(f"cd {name} = {{" + ",".join(float(x).hex() for x in vs) + "};")
            elif v.dims:
                # Constants are static device data, rather than a copy in
                # each thread's local column storage.
                lines.insert(1, f"__device__ __constant__ {v.typ} tc_{name}[{len(vs)}] = {{" + ",".join(map(literal, vs)) + "};")
                lines.append(f"const {v.typ}* {name} = tc_{name};")
            else:
                lines.append(f"static constexpr {v.typ} {name} = {literal(vs[0])};")
        else:
            lines.append(f"static constexpr {v.typ} {name} = {expr(v.initial, module)};")
    lines.append("__device__ void rayleigh_soak_wetgraupel(double x,double a,double b,double fm,double mo,cd mw,cd mi,double lambda,double& cback,int,int,int,int,int,int) { cback = refl_rayleigh_soak_wetgraupel(x,a,b,fm,mo,mw,mi,pi5,lamda4); }")
    for routine in routines.values():
        symbols = module | routine["vars"]
        args = []
        for name in routine["args"]:
            v = routine["vars"][name]
            typ = v.typ + ("*" if v.dims else "&" if routine["ret"] == "void" and v.intent == "inout" else "")
            args.append(typ + " " + name)
        lines.append("__device__ __forceinline__ " + routine["ret"] + " " + routine["name"] + "(" + ",".join(args) + ") {")
        function = routine["name"] if routine["ret"] != "void" else None
        if function:
            lines.append(routine["ret"] + " result;")
        for name, v in routine["vars"].items():
            if name in routine["args"]:
                continue
            if v.dims:
                cap = 1
                for dim in v.dims:
                    lo, hi = lake.bounds(dim)
                    cap *= eval(hi, {"__builtins__": {}}, dimenv) - eval(lo, {"__builtins__": {}}, dimenv) + 1
                initial = ""
                if v.initial:
                    if not v.initial.startswith("(/") or not v.initial.endswith("/)"):
                        raise ValueError((name, v.initial))
                    initial = " = {" + ",".join(expr(x,symbols) for x in lake.split(v.initial[2:-2])) + "}"
                capacity = ("THOMPSON_COLUMN_KMAX+1" if any("kte+1" in d for d in v.dims)
                            else "THOMPSON_COLUMN_KMAX" if any("kte" in d for d in v.dims)
                            else str(cap))
                lines.append(f"{v.typ} {name}[{capacity}]{initial};")
            else:
                initial = " = " + expr(v.initial, symbols) if v.initial else ""
                lines.append(f"{v.typ} {name}{initial};")
        for n, line in routine["body"]:
            try:
                body = body_line(n, line, symbols, function)
            except Exception as e:
                raise ValueError((routine["name"], n, line)) from e
            if body:
                lines.append(f"// source:{n}\n{body}")
        if function:
            lines.append("return result;")
        lines.append("}")
    lines.append("};")
    text = rounded_at_the_end("\n".join(lines) + "\n")
    output.write_text(correct_44(text) if corrected else text)


_K = "[0+(k-(kts))*(1)]"
#: One row per process: what it gives (+) and takes (-), as species and rate.
PROCESSES = (
    ("wau", "c-prr_wau r+prr_wau"), ("rcw", "c-prr_rcw r+prr_rcw"), ("wfz", "c-pri_wfz i+pri_wfz"),
    ("ssc", "c-prs_scw s+prs_scw"), ("gsc", "c-prg_scw g+prg_scw"), ("gcw", "c-prg_gcw g+prg_gcw"),
    ("rfi", "r-pri_rfz i+pri_rfz"), ("rfg", "r-prg_rfz g+prg_rfz"), ("inu", "v-pri_inu i+pri_inu"),
    ("iha", "v-pri_iha i+pri_iha"), ("ide", "v-pri_ide i+pri_ide"), ("isd", "v-prs_ide s+prs_ide"),
    ("sde", "v-prs_sde s+prs_sde"), ("gde", "v-prg_gde g+prg_gde"), ("iau", "i-prs_iau s+prs_iau"),
    ("sci", "i-prs_sci s+prs_sci"), ("sml", "s-prr_sml r+prr_sml"), ("gml", "g-prr_gml r+prr_gml"),
    ("shm", "s-prs_ihm i+prs_ihm"), ("ghm", "g-prg_ihm i+prg_ihm"), ("rci", "r-prr_rci i-pri_rci g+prg_rci"),
    ("rcs", "r+prr_rcs s+prs_rcs g+prg_rcs"), ("rcg", "r+prr_rcg g+prg_rcg"))
#: The processes that can run either way.  The others only ever take what is marked -.
EITHER_WAY = {"ide", "sde", "gde", "rcs", "rcg"}
_AMOUNT = {"v": "qv", "c": "rc", "r": "rr", "i": "ri", "s": "rs", "g": "rg"}


def closed_limiter(words="rcon", arrays=("prr_sml", "prr_gml"), counts_graupel=True):
    """The closed limiter's text: a bound for every species, a factor for every process.

    ``words``: the prefix of the three helper functions.  ``arrays``: the rates the column keeps per level (None: all).
    ``counts_graupel``: the scheme predicts graupel's number.
    """
    def rate(name):
        return name + (_K if arrays is None or name in arrays else "")
    moves = {name: [(m[0], m[1], m[2:]) for m in row.split()] for name, row in PROCESSES}
    takes = {name: [m for m in row if m[1] == "-" or name in EITHER_WAY] for name, row in moves.items()}
    def lines(*text):
        """Rates named as #name become the column's own words; a line about a number the scheme lacks is left out."""
        return [re.sub(r"#(\w+)", lambda m: rate(m[1]), x) for x in text if counts_graupel or not re.search(r"#png_|n_g\b", x)]

    out = ["{",
           "// repair, not WRF's: one factor for each process, so that what leaves one species is what the others get",
           "// vapour: neither past ice saturation nor below it",
           *lines("const double vapour=#pri_inu+#pri_iha+#pri_ide+#prs_ide+#prs_sde+#prg_gde;"),
           f"const double room=(qv{_K}-qvsi{_K})*(double)rho{_K}*odts;",
           "const double sat=vapour==0.0 ? 1.0 : (vapour*room<=0.0 ? 0.0 : "
           "(fabs(vapour)>fabs(room) ? room/vapour : 1.0));",
           *lines("#pri_inu*=sat; #pri_iha*=sat; #pri_ide*=sat; #prs_ide*=sat; #prs_sde*=sat; #prg_gde*=sat;"),
           *lines(*(["#pni_inu*=sat; #pni_iha*=sat; #pni_ide*=sat; #png_gde*=sat;"] if counts_graupel else
                    ["#pni_inu*=sat; #pni_iha*=sat; #pni_ide*=sat;"]))]
    for s, amount in _AMOUNT.items():
        terms = [f"{words}_taken({'-' if sign == '-' else ''}{rate(r)})"
                 for name, _ in PROCESSES for sp, sign, r in takes[name] if sp == s]
        have = f"{amount}{_K}" + (f"*(double)rho{_K}" if s == "v" else "")
        out.append(f"const double b_{s}={words}_bound({have}*(double)odts,{'+'.join(terms)});")
    for name, _ in PROCESSES:
        parts = [f"{words}_share({'-' if sign == '-' else ''}{rate(r)},b_{sp})" for sp, sign, r in takes[name]]
        if name in ("shm", "ghm"):
            parts.append("b_c")                 # splintering follows the cloud water that is collected
        text = parts[0]
        for part in parts[1:]:
            text = f"fmin({text},{part})"
        out.append(f"const double f_{name}={text};")
    ones = f"const double n_r=1.0/{words}_or_one(b_r), n_i=1.0/{words}_or_one(b_i)"
    out += [
        "// Numbers: a species whose mass runs out in the call has lost the drops or crystals its rates took, so its",
        "// own bound does not slow the number that leaves it, as in WRF; the number present bounds each rate once.",
        ones + (f", n_g=1.0/{words}_or_one(b_g);" if counts_graupel else ";")]
    for name, _ in PROCESSES:
        out.append(" ".join(f"{r}*=f_{name};" for r in dict.fromkeys(rate(r) for _, _, r in moves[name])))
    out += lines(
        "#pnr_wau*=f_wau; " + ("#png_scw*=f_gsc; " if counts_graupel else "") + "#pni_inu*=f_inu; #pni_iha*=f_iha; "
        + ("#png_gde*=f_gde; " if counts_graupel else "") + "#pnr_sml*=f_sml; #pnr_gml*=f_gml;",
        "#pni_rfz*=f_rfi*n_r;",
        f"#pnr_rfz=fmin((double)(nr{_K}*odts),#pnr_rfz*(f_rfg*n_r));",
        f"#pni_ide=fmax((double)(-ni{_K}*odts),#pni_ide*f_ide);",
        f"#pni_iau=fmin((double)((ni{_K}*.95f)*odts),#pni_iau*(f_iau*n_i));",
        "#pni_sci*=f_sci*n_i; #pni_rci*=f_rci*n_i;",
        f"#pnr_rci=fmin((double)(nr{_K}*odts),#pnr_rci*(f_rci*n_r));",
        f"#pnr_rcs=fmin((double)(nr{_K}*odts),#pnr_rcs*(f_rcs*n_r));" + (" #png_rcs=#pnr_rcs;" if counts_graupel else ""),
        "// positive takes drops, negative gives the drops of melting graupel",
        f"#pnr_rcg=fmin((double)(nr{_K}*odts),#pnr_rcg*(#pnr_rcg>0.0 ? f_rcg*n_r : f_rcg));",
        f"#png_rcg=fmin((double)(ng{_K}*odts),#png_rcg*(f_rcg*n_g));",
        "#pri_ihm=#prs_ihm+#prg_ihm;",
        "#pni_ihm=#pri_ihm/xm0i;") + ["}"]
    return "\n".join(out) + "\n"


def closed_words(macro, words, tool):
    """The three helper functions of the closed limiter."""
    return f"""#ifdef {macro}
// The closed limiter's words ({tool}): what a rate takes, the share of it that is
// there, and the share a process may use.
static __device__ __forceinline__ double {words}_taken(double rate) {{ return rate<0.0 ? -rate : 0.0; }}
static __device__ __forceinline__ double {words}_bound(double have,double taken) {{ return taken>have ? have/taken : 1.0; }}
static __device__ __forceinline__ double {words}_share(double rate,double bound) {{ return rate<0.0 ? bound : 1.0; }}
static __device__ __forceinline__ double {words}_or_one(double bound) {{ return bound>0.0 ? bound : 1.0; }}
#endif
"""


def _statement(s, line):
    """Where one source line's statement starts and ends."""
    mark = f"// source:{line}\n"
    if s.count(mark) != 1:
        raise ValueError(f"source line {line} moved")
    start = s.index(mark) + len(mark)
    return start, s.index("\n", start) + 1


#: What WRF 4.4's column gets wrong and this package's default corrects, each behind its macro (woof.core.kernels defines them
#: outside strict numerics).  THE BREAKAGE EACH PREVENTS: the limiter scales a collection's members apart, so graupel gets more
#: than rain, ice and snow give; and rain falls through the density worked out after the step's heating, so what the column
#: loses is not what reaches the ground.
CLOSED_44, DRY_AIR_44 = "THOMPSON44_CLOSED_WATER", "THOMPSON44_FALL_BY_DRY_AIR"
#: The bounds WRF puts on single rates, by source line: the closed limiter bounds all of them together.
SINGLE_BOUNDS_44 = {
    2020: "prr_wau", 2034: "prr_rcw", 2232: "prs_scw", 2317: "prr_rcs", 2318: "prs_rcs", 2319: "prg_rcs", 2324: "pnr_rcs",
    2330: "prs_rcs", 2342: "prg_rcg", 2346: "pnr_rcg", 2349: "prr_rcg", 2407: "pnr_rfz", 2415: "pri_wfz", 2462: "pri_ide",
    2464: "pni_ide", 2481: "prs_iau", 2483: "pni_iau", 2496: "prs_sde", 2507: "prg_gde", 2535: "prr_rci", 2588: "prs_sde",
    2606: "prg_gde"}
#: Melting is held positive in both forms; only its upper bound is the closed limiter's.
MELTING_44 = {2580: "prr_sml", 2598: "prr_gml"}
DENSITY_AGAIN_44 = (2908, 3177, 3259)
#: THE BREAKAGE EACH PREVENTS (woof/correct_mode.py WB14, WB15): snow and graupel melt by the heat the air brings less the heat
#: their vapour takes, and WRF gives the second in kg of vapour per kg of air where kg per m3 belongs, so at 500 hPa ice stays
#: dry in air that should melt it and at sea level it melts in air too dry for it; and cloud water falls in one pass, so in a
#: long step a thin layer of fog hands on more water than it holds.
MELT_44, HELD_44 = "THOMPSON44_MELTS_BY_VAPOUR_DENSITY", "THOMPSON44_CLOUD_FALL_HELD"


def melt_and_cloud_fall(s, melt, falls, macros):
    """Offer the vapour density (source line ``melt``) and the held cloud fall (``falls``: the two fall speeds) beside WRF's
    statements; an anchor that moved fails the generation."""
    start, stop = _statement(s, melt)
    text = s[start:stop]
    if not text.startswith(f"delqvs{_K} = tc_max(0.0f,(") or not text.endswith(");\n"):
        raise ValueError(f"source line {melt} no longer sets the vapour the melting takes")
    s = s[:start] + f"#ifdef {macros[0]}\n{text[:-2]}*rho{_K};\n#else\n{text}#endif\n" + s[stop:]
    for line, name in falls.items():
        start, stop = _statement(s, line)
        text = s[start:stop]
        if not text.startswith(f"{name}{_K} = "):
            raise ValueError(f"source line {line} no longer sets {name}")
        s = (s[:stop] + f"#ifdef {macros[1]}\n// repair, not WRF's: a layer hands down no more than it holds\n"
             f"{name}{_K} = tc_min({name}{_K},tc_div(dzq{_K},dt));\n#endif\n" + s[stop:])
    return s


def correct_44(s):
    """Offer the closed limiter and the kept density beside WRF 4.4's statements; an anchor that moved fails the generation."""
    def guard(line, rate, macro, other=""):
        nonlocal s
        start, stop = _statement(s, line)
        text = s[start:stop]
        if not text.startswith(rate + _K):
            raise ValueError(f"source line {line} no longer sets {rate}")
        s = s[:start] + f"#ifndef {macro}\n{text}" + (f"#else\n{other}" if other else "") + "#endif\n" + s[stop:]
    for line, rate in SINGLE_BOUNDS_44.items():
        guard(line, rate, CLOSED_44)
    for line, rate in MELTING_44.items():
        guard(line, rate, CLOSED_44, f"{rate}{_K} = tc_max(0.e0,{rate}{_K});\n")
    for line in DENSITY_AGAIN_44:
        guard(line, "rho", DRY_AIR_44)
    first, last = s.index("// source:2634\n"), s.index("// source:2724\n")
    s = (s[:first] + f"#ifdef {CLOSED_44}\n{closed_limiter('tc', None, False)}#else\n{s[first:last]}#endif\n" + s[last:])
    start, _ = _statement(s, 2891)
    s = (s[:start] + f"#ifdef {CLOSED_44}\n"
         "// repair, not WRF's: cloud water taken up by snow and graupel at or above 0 C joins the ice, and its melting\n"
         "// is charged in full, so it gives its heat of fusion\n"
         f"tten{_K} = (tten{_K}+((((lfus*ocp{_K})*((prs_scw{_K}+prg_gcw{_K})))*orho)*((1-ifdry))));\n#endif\n" + s[start:])
    gas = "static constexpr float r = 0x1.1f0a3e0000000p+8f;\n"      # 287.04, read by the density alone
    if s.count(gas) != 1:
        raise ValueError("the gas constant moved")
    s = s.replace(gas, f"#ifdef {DRY_AIR_44}\nstatic constexpr float r = 287.0f;  // the model's own\n#else\n{gas}#endif\n")
    s = melt_and_cloud_fall(s, 1837, {3348: "vtck", 3350: "vtnck"}, (MELT_44, HELD_44))
    at = s.index("struct ThompsonColumn")
    return s[:at] + closed_words(CLOSED_44, "tc", "tools/thompson_generation_oracle/translate.py") + s[at:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("dump-init", "generate"))
    ap.add_argument("source", type=Path)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    if a.action == "dump-init":
        dump_init(a.source, a.directory)
    else:
        generate(a.source, a.directory, a.output)
