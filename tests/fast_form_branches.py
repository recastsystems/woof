"""Which branches of the fast forms the column tests take, counted on the card, and the receipt that says so.

A test that compares two forms proves only the branches its inputs take.  THE BREAKAGE THIS PREVENTS (21 Dec 2026): the
fused MYNN plume kernel left out what WRF does with a dry plume, and its test passed because no column of it grew one.

``tests/data/fast_form_branches.json`` holds, for each file with kernel text of a fast form, the digest of its conditions and
every side of a condition no column took, with the reason.  ``test_every_fast_form_is_proven.py`` holds the two together: a
fast form with a new branch needs a new receipt, and a side nothing takes needs a reason or a column.  On a card::

    python tests/fast_form_branches.py                    # runs the column tests, prints what is new, writes the receipt
    python tests/fast_form_branches.py --from A.json B.json    # writes it from outcomes counted before

Every ``if``, ``while``, ``for`` and ``?:`` of a unit is wrapped in a function that stores a byte for each outcome.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
PACKAGE = TESTS.parent / "woof"
RECEIPT = TESTS / "data" / "fast_form_branches.json"
CUDA = re.compile(r"__device__|__global__|__forceinline__")

#: Functions of the math libraries: their other sides are infinities, not-a-numbers and arguments the schemes do not have.
LIBRARY = re.compile(r"^(g64_|gfkx?_|glibc|mynn_glibc|(exp|log)(_inline)?$|pow$|top12$|checkint|zeroinfnan|specialcase|__ieee|scalbn|"
                     r".*_(expf?|powf?|logf?|log10f?|log1pf?|log2f?|cbrtf?|sinf?|cosf?|tanhf?|atanf?|atan2f?|hypot|tgamma|lgamma)$)")

DECL = ("\n__device__ unsigned char __cov_buf[%d];\n"
        "__device__ __forceinline__ bool __cov(int n, bool c){ __cov_buf[2*n+(c?1:0)]=1; return c; }\n")
KEEP = []          # (label, sites, module)


def blank(src):
    """src with comments, strings and preprocessor lines blanked, same length."""
    out = list(src); i = 0; n = len(src)
    def wipe(a, b):
        for q in range(a, b):
            if out[q] != "\n":
                out[q] = " "
    line_start = True
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i); j = n if j < 0 else j; wipe(i, j); i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2); j = n if j < 0 else j + 2; wipe(i, j); i = j
        elif c in "\"'" and not (c == "'" and i and src[i-1].isalnum()):
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            wipe(i, j + 1); i = j + 1
        elif c == "#" and src[src.rfind("\n", 0, i) + 1:i].strip() == "":
            j = i
            while True:
                e = src.find("\n", j); e = n if e < 0 else e
                if e < n and src[e-1] == "\\":
                    j = e + 1; continue
                break
            wipe(i, e); i = e
        else:
            i += 1
    return "".join(out)


def match_paren(t, i):
    d = 0
    for j in range(i, len(t)):
        if t[j] == "(":
            d += 1
        elif t[j] == ")":
            d -= 1
            if d == 0:
                return j
    raise ValueError("unbalanced")


def ternary_start(t, q):
    """Start of the condition of the ``?`` at q."""
    d = 0; j = q - 1
    while j >= 0:
        c = t[j]
        if c in ")]":
            d += 1
        elif c in "([":
            if d == 0:
                return j + 1
            d -= 1
        elif d == 0:
            if c in ";{},?:" and not (c == ":" and (t[j-1] == ":" or t[j+1] == ":")):
                return j + 1
            if c == "=" and t[j-1] not in "=<>!+-*/|&^" and t[j+1] != "=":
                return j + 1
            if c == "=" and t[j-1] in "+-*/|&^" and t[j+1] != "=":
                return j + 1
            if t[j:j+6] == "return" and not (t[j-1].isalnum() or t[j-1] == "_") and not (t[j+6].isalnum() or t[j+6] == "_"):
                return j + 6
        j -= 1
    return 0


def functions(t):
    """[(start, end, name)] of every function body of blanked text, members of a struct, class or namespace included."""
    out = []; stack = []; head = 0; start = None
    for m in re.finditer(r"[{};]", t):
        c = m.group(0); opaque = bool(stack) and stack[-1] != "scope"
        if c == "{":
            h = t[head:m.start()]
            if opaque:
                stack.append("body"); continue
            bare = h.strip()
            if re.search(r"extern\s*$", bare) or (re.search(r"\b(struct|class|union|namespace)\b", h) and not bare.endswith(")") and "=" not in h):
                stack.append("scope"); head = m.end(); continue
            stack.append("body"); start = (m.start(), head)
        elif c == "}":
            if not stack:
                head = m.end(); continue
            kind = stack.pop()
            if kind == "body" and (not stack or stack[-1] == "scope"):
                at, hd = start; h = t[hd:at]
                g = re.findall(r"([A-Za-z_]\w*)\s*\(", re.sub(r"__launch_bounds__\s*\([^)]*\)", " ", h))
                g = [x for x in g if x not in ("__attribute__", "__align__", "if", "for", "while", "decltype", "bool", "sizeof")
                     and not x.isupper()]           # a macro's name in capitals is no function's
                if h.rstrip().endswith((")", "const")) and g and "constexpr" not in h and "__host__" not in h:
                    out.append((at, m.start(), g[0]))
                head = m.end()
            elif not opaque or kind == "scope":
                head = m.end()
        elif not opaque:
            head = m.end()
    return out


def instrument(src):
    t = blank(src); fns = functions(t); sites = []; ins = []
    def inside(p):
        for a, b, n in fns:
            if a < p < b:
                return n
        return None
    def add(a, b, kind, p):
        fn = inside(p)
        if fn is None:
            return
        n = len(sites)
        sites.append([fn, src.count("\n", 0, p) + 1, kind, " ".join(src[a:b].split())[:110]])
        ins.append((a, 0, f" __cov({n},static_cast<bool>(")); ins.append((b, 1, "))"))
    for m in re.finditer(r"\b(if|while)\s*\(", t):
        a = m.end() - 1; b = match_paren(t, a); cond = t[a+1:b]
        if ";" in cond or re.match(r"\s*(const\s+)?(auto|int|float|double|real|bool)\s+\w+\s*=", cond):
            continue
        add(a + 1, b, m.group(1), m.start())
    for m in re.finditer(r"\bfor\s*\(", t):
        a = m.end() - 1; b = match_paren(t, a); s1 = None; d = 0; semis = []
        for j in range(a + 1, b):
            if t[j] in "([{":
                d += 1
            elif t[j] in ")]}":
                d -= 1
            elif t[j] == ";" and d == 0:
                semis.append(j)
        if len(semis) == 2 and t[semis[0]+1:semis[1]].strip():
            add(semis[0] + 1, semis[1], "for", m.start())
    for m in re.finditer(r"\?", t):
        q = m.start(); a = ternary_start(t, q)
        if t[a:q].strip():
            add(a, q, "?:", q)
    # function entries
    for a, b, n in fns:
        sites.append([n, 0, "fn", "entered"]); ins.append((a + 1, 0, f" __cov({len(sites)-1},true); ")); ins.append((a + 1, 1, ""))
    if not sites:
        return src, sites
    # the innermost wrap first at equal positions: closers before openers, wider openers first
    text = []; last = 0
    opens = {}; closes = {}
    for i in range(0, len(ins), 2):
        a, b = ins[i][0], ins[i+1][0]
        opens.setdefault(a, []).append((b, ins[i][2])); closes.setdefault(b, []).append((a, ins[i+1][2]))
    for p in sorted(set(opens) | set(closes)):
        text.append(src[last:p]); last = p
        for a, s in sorted(closes.get(p, []), reverse=True):
            text.append(s)
        for b, s in sorted(opens.get(p, []), reverse=True):
            text.append(s)
    text.append(src[last:]); body = "".join(text)
    # after the last leading #include/#define block is hard to find in composed text: put the declaration first
    return DECL % (2 * len(sites) + 2) + body, sites


INC = re.compile(r"^[ \t]*#[ \t]*include[^\n]*$", re.M)


QUOTED = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"[ \t]*$', re.M)


def expanded(src, options):
    """src with each quoted include an ``-I`` folder holds put in its place, once (every such header is ``#pragma once``)."""
    opts = [str(o) for o in options]
    dirs = [o[2:] or opts[n + 1] for n, o in enumerate(opts) if o.startswith("-I")]
    seen = set()

    def one(m):
        for d in dirs:
            p = os.path.join(d, m.group(1))
            if os.path.exists(p):
                if os.path.realpath(p) in seen:
                    return ""
                seen.add(os.path.realpath(p))
                return QUOTED.sub(one, open(p, encoding="utf-8").read())
        return m.group(0)
    return QUOTED.sub(one, src)


def preprocessed(src, options):
    """src with its own conditionals settled and macros expanded, so that every site is text this build holds."""
    import subprocess
    defs, opts = [], list(options)
    for n, o in enumerate(opts):
        if o == "-D":
            defs.append("-D" + opts[n + 1])
        elif o.startswith("-D"):
            defs.append(o)
    r = subprocess.run(["cpp", "-P", "-undef", "-nostdinc", "-D__cplusplus=201703L", "-D__CUDACC__=1", "-D__CUDACC_RTC__=1", "-D__NVCC__=1",
                        "-D__CUDA_ARCH__=890", *defs, "-x", "c++", "-"], input=INC.sub(lambda m: "GPUCOV_INCLUDE " + m.group(0).split("include", 1)[1].strip(), src), capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("cpp: " + r.stderr[-300:])
    # an include stays where the source's own conditionals leave it
    return re.sub(r"(?m)^\s*GPUCOV_INCLUDE\s+(\S+).*$", r"#include \1", r.stdout)


def install(root):
    """Instrument every unit compiled in this process; ``root`` keeps the site lists by image hash."""
    import hashlib
    import cupy
    from cupy.cuda import compiler, function
    os.makedirs(root, exist_ok=True)
    raw = compiler._compile_using_nvrtc_no_warning
    real = function.Module
    sha = lambda image: hashlib.sha256(image.encode() if isinstance(image, str) else bytes(image)).hexdigest()

    def patched(source, options=(), *a, **k):
        text = source.decode() if isinstance(source, bytes) else source
        if "__cov_buf" in text or "__global__" not in text or "template <typename T>\n__global__" in text:
            return raw(source, options, *a, **k)
        label = "+".join(re.findall(r'__global__[^(;]*?(\w+)\s*\(', blank(text))[:400])
        try:
            new, sites = instrument(preprocessed(expanded(text, options), options))
            out = raw(new, options, *a, **k)
        except Exception as e:
            with open(os.path.join(root, "failed.txt"), "a") as f:
                f.write(json.dumps({"kernels": label[:200], "why": str(e)[-900:]}) + "\n")
            print("gpucov: not instrumented:", label[:120], str(e)[-300:].replace("\n", " "), flush=True)
            return raw(source, options, *a, **k)
        image = out[0] if isinstance(out, tuple) else out
        defines = [str(o) for o in options if str(o).startswith("-D") and "FINGERPRINT" not in str(o)]
        label += " {" + " ".join(defines) + "}" if defines else ""
        json.dump({"kernels": label, "options": [str(o) for o in options], "sites": sites}, open(os.path.join(root, sha(image) + ".json"), "w"))
        return out
    compiler._compile_using_nvrtc_no_warning = patched

    class Module(real):
        def load(self, image):
            super().load(image)
            try:
                p = os.path.join(root, sha(image) + ".json")
                if os.path.exists(p):
                    KEEP.append((json.load(open(p)), self))
            except Exception as e:
                print("gpucov:", e)
    function.Module = Module
    cupy.cuda.function.Module = Module


def collect(path):
    """Merge this process's outcomes into ``path``: {first kernels: {"fn|kind|cond#n": [false seen, true seen]}}."""
    import cupy as cp
    prev = json.load(open(path)) if os.path.exists(path) else {}
    for meta, mod in KEEP:
        sites = meta["sites"]
        try:
            g = mod.get_global_var("__cov_buf")
            b = cp.ndarray((2 * len(sites) + 2,), dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(int(g), 2 * len(sites) + 2, None), 0)).get()
        except Exception as e:
            print("gpucov: not read:", meta["kernels"][:80], str(e)[:200], flush=True)
            prev.setdefault("errors", {})[meta["kernels"][:80]] = str(e)[:200]; continue
        p = prev.setdefault(meta["kernels"], {}); count = {}
        for n, (fn, line, kind, cond) in enumerate(sites):
            base = f"{fn}|{kind}|{cond}"; count[base] = count.get(base, 0) + 1; key = f"{base}#{count[base]}"
            q = p.get(key, [0, 0]); p[key] = [q[0] | int(b[2*n]), q[1] | int(b[2*n+1])]
    json.dump(prev, open(path, "w"), indent=0)




if os.environ.get("WOOF_BRANCHES_ROOT") and __name__ != "__main__":        # as a pytest plugin, and in a test's own child
    import atexit
    install(os.environ["WOOF_BRANCHES_ROOT"])
    atexit.register(lambda: collect(os.environ["WOOF_BRANCHES_OUT"]))


def pytest_sessionfinish(session, exitstatus):
    if os.environ.get("WOOF_BRANCHES_ROOT"):
        collect(os.environ["WOOF_BRANCHES_OUT"])


# -- the receipt ---------------------------------------------------------------------------------------------------------
def texts(name):
    """The kernel text ``name`` (a file from gpuwm/) adds, and the functions of it that are the form's own."""
    import ast
    path = PACKAGE / name
    source = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        source = "\n".join(node.value for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Constant)
                           and isinstance(node.value, str) and CUDA.search(node.value) and "{" in node.value)
        return source, {fn for _, _, fn in functions(blank(source))}
    if path.suffix != ".diff":
        return source, {fn for _, _, fn in functions(blank(source))}
    from woof.core.regional_speed import apply_fast_diff
    base = (PACKAGE / "core/kernels" / path.name[:-len(".diff")]).read_text(encoding="utf-8")
    laid = apply_fast_diff(path.name[:-len(".diff")], base)
    bodies = lambda text: {fn: " ".join(blank(text)[a:b].split()) for a, b, fn in functions(blank(text))}
    old, new = bodies(base), bodies(laid)
    own = {fn for fn in new if old.get(fn) != new[fn]}
    return source, own or set(new)              # a diff of macros alone changes every function


def digest(name):
    """Of the conditions in the form's own functions: a new or changed branch needs a count, while a changed number is
    what the column tests judge."""
    source, own = texts(name)
    if name.endswith(".diff"):
        from woof.core.regional_speed import apply_fast_diff
        unit = Path(name).name[:-len(".diff")]
        source = apply_fast_diff(unit, (PACKAGE / "core/kernels" / unit).read_text(encoding="utf-8"))
    sites = {(fn, kind, " ".join(condition.split())) for fn, _, kind, condition in instrument(source)[1] if fn in own}
    return hashlib.sha256(repr(sorted(sites)).encode()).hexdigest()[:16]


def open_sides(name, counted):
    """``(number of condition sides, those no column took)`` of the form in the file ``name``."""
    own, sides = texts(name)[1], {}
    for unit, outcomes in counted.items():
        if unit == "errors":
            continue
        for key, (no, yes) in outcomes.items():
            fn, kind, _ = key.split("|", 2)
            if fn in own and not LIBRARY.match(fn):
                seen = sides.setdefault(key, [0, 0])
                seen[0] |= no
                seen[1] |= yes
    entered = {key.split("|")[0] for key, seen in sides.items() if key.split("|")[1] == "fn" and seen[1]}
    total, missing = 0, {f"{fn}: never called" for fn in own - entered if not LIBRARY.match(fn)}
    for key, (no, yes) in sides.items():
        fn, kind, condition = key.split("|", 2)
        if kind == "fn" or fn not in entered:
            continue
        total += 2
        if no or yes:       # one never asked lies under a side that is listed here, or below a variant's early return
            missing |= {f"{fn}: {condition}: never {side}" for side, seen in (("false", no), ("true", yes)) if not seen}
    return total, sorted(missing)


def held():
    """The files of the table's forms that run unasked and bring kernel text of their own (the converter's is other units')."""
    from fast_forms import FORMS
    return [name for form in FORMS.values() if form.runs != "asked" for name in form.holds
            if "." in name and name != "fp32_source.py" and texts(name)[1]]


#: Sides no column can take whatever it holds, by file, function and condition: a reason written once for all of a kind.
WHY = [
    (r"", r".*", r"(i|j|k|idx|id|col|tid)(\[\w+\])? >= n\w*( \|\| (i|j|k|idx|id|col|tid) >= n\w*)*#\d+: never true$",
     "the launch grid ends with the array here, so no thread falls outside it"),
    (r"arwen_plus_mixing", r"arwen_plus_diff6_mass_batch4|ap_d6_\w+", r"", "no code calls apply_diff6_rows_batched"),
    (r"ruc_fused_sfctmp", r"ruc_heat_ice_step", r"never called",
     "sea ice's heat, which the fused form alone has: test_ruc_heat_books.py::test_sea_ice_gains_what_enters_it runs it on the processor"),
    (r"ruc_fused_sfctmp", r"ruc_heat_soil_step", r"!ruc_heat_bare\(", "a solve that does not settle: the run stops on it"),
]


def why(name, side):
    fn, _, rest = side.partition(": ")
    return next((reason for file, function, condition, reason in WHY
                 if re.search(file, name) and re.fullmatch(function, fn) and re.search(condition, rest)), "")


def written(counted, before):
    """The receipt of ``counted``, with the reasons ``before`` gave for the sides that are still open, or :data:`WHY`."""
    out = {}
    for name in held():
        total, missing = open_sides(name, counted)
        reasons = before.get(name, {}).get("open", {})
        out[name] = {"conditions": digest(name), "sides": total, "open": {side: reasons.get(side) or why(name, side) for side in missing}}
    return out


def main(argv):
    import subprocess
    import tempfile
    from fast_forms import FORMS
    counted = {}
    if argv[:1] == ["--from"]:
        for path in argv[1:]:
            for unit, outcomes in json.loads(Path(path).read_text()).items():
                known = counted.setdefault(unit, {})
                for key, value in outcomes.items():
                    if unit != "errors":
                        no, yes = known.get(key, (0, 0))
                        known[key] = [no | value[0], yes | value[1]]
    else:
        files = sorted({where.split("::")[0] for form in FORMS.values() for kind, where in form.proof if form.runs != "asked"})
        with tempfile.TemporaryDirectory() as folder:       # its caches too: a kernel compiled without the counter has none
            out = Path(folder, "outcomes.json")
            env = {**os.environ, "WOOF_BRANCHES_ROOT": folder + "/sites", "WOOF_BRANCHES_OUT": str(out),
                   "CUPY_CACHE_DIR": folder + "/cupy", "XDG_CACHE_HOME": folder + "/cache", "WOOF_KERNEL_IMAGES_FETCH": "0",
                   "PYTHONPATH": f"{TESTS}{os.pathsep}{TESTS.parent}"}
            for file in files:
                print(file, flush=True)
                subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "fast_form_branches", str(TESTS / file)],
                               env=env, cwd=TESTS.parent, check=False)
            counted = json.loads(out.read_text())
    before = json.loads(RECEIPT.read_text()) if RECEIPT.exists() else {}
    receipt = written(counted, before)
    RECEIPT.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    for name, row in receipt.items():
        new = [side for side, reason in row["open"].items() if not reason]
        print(f"{name}: {row['sides']} sides, {len(row['open'])} open, {len(new)} without a reason")
        for side in new:
            print("   ", side)
    print(f"written: {RECEIPT}.  A side without a reason needs a column that takes it, or the reason why none can.")


if __name__ == "__main__":
    sys.path[:0] = [str(TESTS), str(TESTS.parent)]
    main(sys.argv[1:])
