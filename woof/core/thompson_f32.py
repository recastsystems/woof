"""Opt-in binary32 Thompson (mp_physics=8, classic WRF 4.6.1 generation): ``WOOF_THOMPSON_F32=1``.

EXPERIMENTAL, off by default.  The classic Thompson unit (kernels/thompson.cu) keeps WRF's
REAL*8 collection and freezing tables and its REAL*8 rate arithmetic: 140 ``const double*``
table parameters and about 6,400 FP64 instructions in its PTX.  Cards whose FP64 runs at
1/64 of FP32 (RTX 5090, RTX PRO 6000, B300 class) pay for each of them.

With the switch on:

* the unit is compiled as a separate virtual unit, ``thompson_f32``, whose source is the
  ordinary unit with every ``double`` made ``float`` and every unsuffixed floating literal
  made a ``float`` literal (the table ABI is binary32), so the ordinary unit, its cache
  entries and its manifest rows are untouched;
* the launch wrapper hands each kernel a binary32 copy of every float64 table it is given
  (made once per table on its card and kept while the table lives); every other argument
  is passed as it is (the state is already binary32).

What it changes: Thompson's rates and its table lookups round to binary32.  It runs the limiter the
same run runs without it: every binary32 unit is rewritten from the source the ordinary route compiles,
so in a fast run at WOOF-ArWen's doors that is the closed limiter (woof.core.thompson_closed), and with
``WOOF_THOMPSON_CLOSED=0`` WRF's.  It is refused under strict numerics and ``GPUWM_WRF_EXACT=1``; the
WRF 4.4 generated column route (thompson_column) is not touched.
With the switch off nothing here runs and the forecast is byte-identical.

THE BREAKAGE THIS PREVENTS (3.0.16 cut): the aerosol-aware units were rewritten from the
ordinary files as written, so a run with the switch kept WRF's limiter, which creates water
(woof.core.thompson_closed), where the run without it did not; on one aerosol column test rain number
was 6.2 percent off the default route.  They are now composed from the closed form first
(:func:`_closed_form`).
"""
from __future__ import annotations

import re
import threading
from contextlib import contextmanager

ENV = "WOOF_THOMPSON_F32"
UNIT = "thompson"
F32_UNIT = "thompson_f32"


#: An unsuffixed decimal floating literal (C/C++): 1.0, .5, 2., 1e-3, 3.5E+04.
_FLOAT_LITERAL = re.compile(
    r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")
_DOUBLE = re.compile(r"\bdouble\b")



AEROSOL_F32_UNITS = frozenset((
    "thompson_aerosol_warm_f32",
    "thompson_aerosol_cold_f32",
    "thompson_aerosol_sat_f32",
    "thompson_aerosol_sed_f32",
    "thompson_aerosol_state_f32",
))


def enabled() -> bool:
    """True when ``WOOF_THOMPSON_F32=1`` (or ``WOOF_FWD_SPEED_ALL=1`` with it not set to 0).

    Refused under strict numerics, WRF-exact, or while an adjoint launch observer is active.
    """
    from woof.core import regional_speed
    by = regional_speed.requested_by(ENV)
    if by is None:
        return False
    if by == regional_speed.BY_DEFAULT:
        return regional_speed.fast_default_holds(ENV)
    regional_speed.refuse_under_wrf_exact(f"{by}=1")
    from woof import numerics
    if numerics.mode() == "strict":
        raise ValueError(f"{by}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    from woof.core import launch_observer
    if launch_observer.OBSERVER is not None:
        # A launch observer is the regional adjoint's tape (and its checks): its Thompson rules
        # are the ordinary unit's, and thompson_f32 has none.
        raise ValueError(f"{by}=1 has no adjoint and is refused while a launch observer is attached; unset it")
    return True


_HEX_FLOAT_LITERAL = re.compile(
    r"(?<![\w.])(0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+)(?![\w.])"
)


def _literal_to_float(match: re.Match) -> str:
    text = match.group(1)
    value = float(text)
    if value != 0.0 and not (1.1754943508222875e-38 <= abs(value) <= 3.4028234663852886e+38):
        raise ValueError(f"{ENV}: literal {text} has no binary32 normal value")
    return text + "f"


def _literal_to_float_clamped(match: re.Match) -> str:
    """The aerosol units' literals: a subnormal one becomes 0, one beyond binary32 its largest
    value (the aerosol sources hold such guards; the classic unit holds none and refuses one)."""
    text = match.group(1)
    value = float(text)
    if value != 0.0 and abs(value) < 1.1754943508222875e-38:
        return "0.0f"
    if abs(value) > 3.4028234663852886e+38:
        return "-3.4028234e+38f" if value < 0 else "3.4028234e+38f"
    return text + "f"


def _hex_literal_to_float(match: re.Match) -> str:
    return match.group(1) + "f"


def _strip_comments_and_rewrite_f32(source: str) -> str:
    out = []
    i = 0
    n = len(source)
    code_start = 0

    def flush_code(end_idx: int):
        if end_idx <= code_start:
            return
        chunk = source[code_start:end_idx]
        chunk = _DOUBLE.sub("float", chunk)
        chunk = _HEX_FLOAT_LITERAL.sub(_hex_literal_to_float, chunk)
        chunk = _FLOAT_LITERAL.sub(_literal_to_float_clamped, chunk)
        out.append(chunk)

    while i < n:
        ch = source[i]
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            flush_code(i)
            j = source.find("\n", i)
            if j < 0:
                j = n
            out.append(source[i:j])
            i = j
            code_start = i
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            flush_code(i)
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(source[i:j])
            i = j
            code_start = i
            continue
        if ch in ('"', "'"):
            flush_code(i)
            q = ch
            j = i + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == q:
                    j += 1
                    break
                j += 1
            out.append(source[i:j])
            i = j
            code_start = i
            continue
        i += 1
    flush_code(n)
    return "".join(out)



#: The step of a replayed graph (woof.core.physics_graph): two module words and their setters,
#: prepended to every binary32 unit.  With ``thompson_graph_dt_active`` 0 (every eager call) a
#: kernel takes the ``dt`` it is passed; a graph sets it to 1 as its first node and back to 0 as
#: its last, so a replay reads the step from ``thompson_graph_dt`` instead of the scalar the
#: capture recorded.
_GRAPH_DT_GLOBALS = """
__device__ float thompson_graph_dt = 0.0f;
__device__ int thompson_graph_dt_active = 0;
extern "C" __global__ void thompson_set_graph_dt(float v) { thompson_graph_dt = v; }
extern "C" __global__ void thompson_set_graph_dt_active(int active) { thompson_graph_dt_active = active; }
"""

#: The closed limiter's bound picks on compute capability 12.0 (woof.core.thompson_closed, SPEED) read
#: binary64 bit patterns in inline PTX.  A binary32 unit takes their portable branch (fmax and ==, which
#: they equal on every input): the PTX of a binary64 word does not compile on a binary32 operand.
_SM120_PICKS = re.compile(r"__CUDA_ARCH__\s*==\s*1200")

_KERNEL_HEADER = re.compile(r'(extern\s+"C"\s+__global__[^{]*\{)')
_DT_PARAMETER = re.compile(r"\bfloat\s+dt\b")
_DEFINE = re.compile(r"#define\s+([A-Za-z0-9_]+)\s+((?:[^\n]*\\\n)*[^\n]*)")


def _inject_graph_dt_override(source: str) -> str:
    """Every kernel with a ``float dt`` parameter (spelled out, or inside a parameter macro)
    starts with ``if (thompson_graph_dt_active) dt = thompson_graph_dt;``."""
    dt_macros = {m.group(1) for m in _DEFINE.finditer(source)
                 if _DT_PARAMETER.search(m.group(2))}

    def repl(m):
        header = m.group(1)
        if _DT_PARAMETER.search(header) or any(
                re.search(rf"\b{re.escape(mac)}\b", header) for mac in dt_macros):
            return header + "\n    if (thompson_graph_dt_active) dt = thompson_graph_dt;\n"
        return header
    return _GRAPH_DT_GLOBALS + "\n" + _KERNEL_HEADER.sub(repl, source)


#: Compiles an aerosol-aware unit of another generation (the operational HRRR's WRF 3.9 fork, the hail-aware
#: scheme) with the replayed graph's step words, as every binary32 unit has them.  woof.core.kernels
#: .module_source_int_defines reads it.
#: THE BREAKAGE THIS PREVENTS (3.0.20, the HRRR suite's nest): those kernels took the step as a scalar, so a graph held
#: one step length and the adaptive clock made a new graph at every change.  Each kept about 6 MB; a 3-1 km nest filled a
#: 16 GB card after 3 h 13 min of forecast.
GRAPH_STEP_DEFINE = ("THOMPSON_AA_GRAPH_STEP", 1)

_GRAPH_DT_STATE: dict = {}
_GRAPH_DT_LOCKS: dict = {}
_GRAPH_DT_LAST: dict = {}
_TABLE_LOCK = threading.Lock()


@contextmanager
def graph_step(dt: float, units: tuple[str, ...]):
    """The step words of one microphysics call: written, read and released in turn by the ranks of one card.

    THE BREAKAGE THIS PREVENTS (mp_physics = 28, a card named twice in ``[devices]``): each rank launches on its own
    stream and the words are one per card, so a rank read a step length, and tables, the other had not written yet: up to
    0.63 K and 0.47 g/kg off one card after two steps, with nothing delayed in three of four runs."""
    import cupy as cp
    card, stream = int(cp.cuda.Device().id), cp.cuda.get_current_stream()
    with _TABLE_LOCK:
        lock = _GRAPH_DT_LOCKS.setdefault(card, threading.RLock())
    with lock:
        last = _GRAPH_DT_LAST.get(card)
        if last is not None and last[0] != stream.ptr:
            stream.wait_event(last[1])
        try:
            yield sync_graph_dt(dt, units)
        finally:
            _GRAPH_DT_LAST[card] = (stream.ptr, stream.record())


def _unit_kernel(unit: str, func: str):
    from woof.core import thompson_fast_pow
    if unit == thompson_fast_pow.F32_UNIT:
        return thompson_fast_pow.get_kernel(func, unit)
    if unit in AEROSOL_F32_UNITS:
        # the module the current call launches: the active generation's
        from woof.core.thompson_aerosol_launch import aerosol_kernel
        return aerosol_kernel(unit[:-4], func)
    from woof.core.kernels import get_kernel as _get
    return _get(unit, func)


def classic_unit() -> str:
    """The binary32 unit the classic adapter's launches reach (with WOOF_THOMPSON_FAST_POW,
    its algebraic-power form)."""
    from woof.core import thompson_fast_pow
    return thompson_fast_pow.F32_UNIT if thompson_fast_pow.enabled() else F32_UNIT


def sync_graph_dt(dt: float, units: tuple[str, ...]):
    """The step in every unit's ``thompson_graph_dt`` and in one device word (returned), written
    on the current stream only when the step changes.  The word is held per card."""
    import cupy as cp
    import numpy as np
    dev_id = int(cp.cuda.Device().id)
    st = _GRAPH_DT_STATE.get(dev_id)
    if st is None:
        st = _GRAPH_DT_STATE[dev_id] = {
            "dt_dev": cp.empty((1,), dtype=cp.float32), "last_dt": None, "synced": set()}
    dt_f = float(np.float32(dt))
    if st["last_dt"] != dt_f:
        st["dt_dev"].fill(np.float32(dt_f))
        st["last_dt"] = dt_f
        st["synced"].clear()
    from woof.core.thompson_aerosol_launch import active_hail_aware, active_thompson_version
    generation = (active_thompson_version(), active_hail_aware())
    for unit in units:
        if (unit, generation) not in st["synced"]:
            _unit_kernel(unit, "thompson_set_graph_dt")((1,), (1,), (np.float32(dt_f),))
            st["synced"].add((unit, generation))
    return st["dt_dev"]


def set_graph_dt_active(units: tuple[str, ...], active: int) -> None:
    """``thompson_graph_dt_active`` of every unit (a graph's first and last nodes)."""
    import numpy as np
    for unit in units:
        _unit_kernel(unit, "thompson_set_graph_dt_active")((1,), (1,), (np.int32(active),))


def _closed_form(file_name: str, text: str) -> str:
    """``text`` (the ordinary ``file_name``) as the ordinary route compiles it in this process: with
    Thompson's closed limiter where it holds (woof.core.thompson_closed), under the same test that
    woof.core.kernels._unit_text and _extra_header_text apply to the ordinary units."""
    from woof.core import micro_w30, thompson_closed
    if micro_w30.enabled() or thompson_closed.enabled():
        text = thompson_closed.patched(file_name, text)
    from woof.core.pass_bound import bounded
    return bounded(text)


def rewrite_source(source: str) -> str:
    """The binary32 form of the classic Thompson unit's source (tables, rates, literals).

    ``source`` is the unit as the ordinary route composes it (woof.core.kernels.module_source, which
    carries the closed limiter where it holds)."""
    out = _SM120_PICKS.sub("0", source)
    out = _DOUBLE.sub("float", out)
    out = _FLOAT_LITERAL.sub(_literal_to_float, out)
    out = _inject_graph_dt_override(out)
    return "// GPUWM_THOMPSON_F32=1: binary32 tables, rates and literals\n" + out


def rewrite_aerosol_source(unit_name: str, kernel_dir) -> str:
    """The binary32 form of an aerosol-aware Thompson unit (``mp_physics = 28``; 3.0.12).

    The unit's source and the shared ``thompson_aerosol_common.cuh`` with every ``double``
    made ``float``, floating literals made binary32, the binary64 round-to-nearest words and
    libm calls made their binary32 forms, ``thompson_aa_add/sub/mul/div`` made plain operators
    (so multiply-adds contract, but where :func:`_remainders_rounded` says), and the binary64 software libm header
    replaced by CUDA's binary32 libm.  ``common.cuh`` is prepended unchanged.  The unit and the shared header are first
    composed as the ordinary route composes them (:func:`_closed_form`: the closed limiter where it
    holds) and take the corrections the ordinary route gives them (:func:`woof.core.kernels.fast_fix_text`), so the
    switch changes the rounding and not the limiter.  The ordinary units are untouched.
    """
    from pathlib import Path
    kdir = Path(kernel_dir)
    common = (kdir / "common.cuh").read_text(encoding="utf-8")
    aa_common = _closed_form("thompson_aerosol_common.cuh",
                             (kdir / "thompson_aerosol_common.cuh").read_text(encoding="utf-8"))
    unit_src = _closed_form(f"{unit_name}.cu", (kdir / f"{unit_name}.cu").read_text(encoding="utf-8"))
    fast_libm_shim = """
// GPUWM_THOMPSON_F32=1: CUDA's binary32 libm in place of the software binary64 words
#define gfk_exp expf
#define gfk_log logf
#define gfk_pow powf
#define gfk_d2f_rn(x) ((float)(x))
#define glibc_exp expf
#define glibc_log logf
#define glibc_pow powf
__device__ __forceinline__ float thompson_aa_d2f(float y) { return y; }
__device__ __forceinline__ float thompson_aa_expf(float x) { return expf(x); }
__device__ __forceinline__ float thompson_aa_logf(float x) { return logf(x); }
__device__ __forceinline__ float thompson_aa_powf(float x, float y) { return powf(x, y); }
__device__ __forceinline__ float thompson_aa_log10f(float x) { return log10f(x); }
__device__ __forceinline__ float thompson_aa_exp(float x) { return expf(x); }
__device__ __forceinline__ float thompson_aa_log(float x) { return logf(x); }
__device__ __forceinline__ float thompson_aa_pow(float x, float y) { return powf(x, y); }
__device__ __forceinline__ float thompson_aa_log10(float x) { return log10f(x); }
__device__ __forceinline__ float thompson_aa_hypot(float x, float y) { return hypotf(x, y); }
__device__ __forceinline__ float thompson_aa_log1p(float x) { return log1pf(x); }
__device__ __forceinline__ float thompson_aa_atan2(float y, float x) { return atan2f(y, x); }
"""
    if unit_name == "thompson_aerosol_sat":
        unit_src = unit_src.replace("thompson_aa_bound_rain_number", "thompson_aa_sat_bound_rain_number")
    body = _strip_comments_and_rewrite_f32(aa_common + "\n" + unit_src)
    for pat, repl in [
        (r"\b__dmul_rn\s*\(", "__fmul_rn("),
        (r"\b__dadd_rn\s*\(", "__fadd_rn("),
        (r"\b__dsub_rn\s*\(", "__fsub_rn("),
        (r"\b__ddiv_rn\s*\(", "__fdiv_rn("),
        (r"\b__dsqrt_rn\s*\(", "__fsqrt_rn("),
        (r"\b__double2float_rn\s*\(", "(float)("),
        (r"\b__fma_rn\s*\(", "__fmaf_rn("),
        (r"\bfabs\s*\(", "fabsf("),
        (r"\bfmax\s*\(", "fmaxf("),
        (r"\bfmin\s*\(", "fminf("),
        (r"\bsqrt\s*\(", "sqrtf("),
        (r"\bexp\s*\(", "expf("),
        (r"\blog\s*\(", "logf("),
        (r"\blog10\s*\(", "log10f("),
        (r"\bpow\s*\(", "powf("),
        (r"\bhypot\s*\(", "hypotf("),
        (r"\batan2\s*\(", "atan2f("),
        (r"\bsin\s*\(", "sinf("),
        (r"\bcos\s*\(", "cosf("),
        (r"\bfloor\s*\(", "floorf("),
        (r"\bceil\s*\(", "ceilf("),
        (r"\brint\s*\(", "rintf("),
    ]:
        body = re.sub(pat, repl, body)
    # thompson_aa_add/sub/mul/div as plain operators (multiply-adds may contract)
    body = body.replace("return __fadd_rn(a, b);", "return a + b;")
    body = body.replace("return __fsub_rn(a, b);", "return a - b;")
    body = body.replace("return __fmul_rn(a, b);", "return a * b;")
    body = body.replace("return __fdiv_rn(a, b);", "return a / b;")
    body = _remainders_rounded(unit_name, body)
    body = _inject_graph_dt_override(body)
    from woof.core.kernels import fast_fix_text
    return common + "\n" + fast_libm_shim + "\n" + fast_fix_text(unit_name) + body


#: Where WRF's rounding of a product decides whether a species a step has used up is wholly gone: by unit, the kernel,
#: the products kept rounded in it, and how many there are.
_REMAINDERS = {
    "thompson_aerosol_sed": ("thompson_aa_final_phase_cleanup", r"thompson_aa_mul\(", 23),            # :3943-3973
    "thompson_aerosol_state": ("thompson_aa_terminal_rain_ice", r"thompson_aa_mul\((?=\w+ten\[)", 4),   # :4023-4053
}


def _remainders_rounded(unit_name: str, body: str) -> str:
    """``body`` with the products of :data:`_REMAINDERS` rounded on their own, as WRF rounds them.

    THE BREAKAGE THIS PREVENTS (21 Dec 2026): all cloud below -38 C freezes at the end of a step, and what is left of it
    is the rounding of ``qc + qcten*DT`` after ``qcten - xrc*odt``.  Compiled into fused multiply-adds, cloud of 1e-12 to
    1e-10 kg/kg was left in 36 of 100 frozen cells at an 18 s step, and the next step froze it again with its droplets.
    WRF's column leaves it in 6 of 100, and so do these products now.  The working
    cloud is applied with the same rounding (woof.core.microphysics_aerosol._MP28_AXPY_SRC)."""
    if unit_name not in _REMAINDERS:
        return body
    kernel, product, expected = _REMAINDERS[unit_name]
    start = body.index(f"void {kernel}(")
    end = body.index('extern "C"', start)
    text, count = re.subn(product, "__fmul_rn(", body[start:end])
    if count != expected:
        raise ValueError(f"{kernel} has {count} of these products, {expected} expected: kernels/{unit_name}.cu moved")
    return body[:start] + text + body[end:]


_AEROSOL_MODULES: dict = {}


def aerosol_module(module: str):
    """The binary32 form of the aerosol-aware unit ``module`` (``<module>_f32``) on the current
    card, composed by :func:`rewrite_aerosol_source` and compiled here, outside the shared kernel
    loader (whose bytes the strict word proofs pin), with the ordinary unit's options."""
    import cupy as cp
    key = (module, int(cp.cuda.Device().id))
    compiled = _AEROSOL_MODULES.get(key)
    if compiled is None:
        with _ROUTER_LOCK:
            compiled = _AEROSOL_MODULES.get(key)
            if compiled is None:
                from woof.core.kernels import MODULE_KEY_ROOT, _KDIR, module_options
                source = rewrite_aerosol_source(module, _KDIR)
                options = tuple(module_options(module))
                manifest_key = f"{MODULE_KEY_ROOT}:{module}_f32"
                from woof.kernel_compile_notice import observe_module_compile
                with observe_module_compile(manifest_key):
                    compiled = cp.RawModule(code=source, options=options)
                    compiled.compile()
                from woof.certify.kernel_manifest import record_module
                record_module(manifest_key, source=source, options=options, module=compiled)
                _AEROSOL_MODULES[key] = compiled
    return compiled


def aerosol_get_kernel(module: str, func: str):
    return _Binary32Launch(aerosol_module(module).get_function(func))


# --- launches ---------------------------------------------------------------------------------

_F32_TABLES: dict = {}


def _binary32_table(array):
    """A binary32 copy of a float64 device table, made once per (card, address, shape) and kept."""
    import cupy as cp
    key = (int(array.device.id), int(array.data.ptr), array.shape, array.strides)
    stream = cp.cuda.get_current_stream()
    entry = _F32_TABLES.get(key)
    if entry is None or entry[0] is not array:
        with _TABLE_LOCK:
            entry = _F32_TABLES.get(key)
            if entry is None or entry[0] is not array:
                order = "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
                with cp.cuda.using_allocator(cp.get_default_memory_pool().malloc):
                    copy = cp.array(array, dtype=cp.float32, order=order)
                # The streams that may read the copy: its writer, and each other once it has waited for the write.
                entry = _F32_TABLES[key] = (array, copy, stream.record(), {stream.ptr})
    if stream.ptr not in entry[3]:
        stream.wait_event(entry[2])
        entry[3].add(stream.ptr)
    return entry[1]


def release_tables() -> None:
    _F32_TABLES.clear()


class _Binary32Launch:
    """Call a ``thompson_f32`` kernel with every float64 device table replaced by its binary32 copy."""

    __slots__ = ("_kernel",)

    def __init__(self, kernel):
        self._kernel = kernel

    def __call__(self, grid, block, args, *rest, **kwargs):
        import cupy as cp
        import numpy as np
        converted = []
        for value in args:
            if isinstance(value, cp.ndarray) and value.dtype == np.float64:
                value = _binary32_table(value)
            elif isinstance(value, (np.float64, float)) and not isinstance(value, bool):
                value = np.float32(value)
            converted.append(value)
        return self._kernel(grid, block, tuple(converted), *rest, **kwargs)

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def get_kernel(func: str):
    from woof.core.kernels import get_kernel as _get
    return _Binary32Launch(_get(F32_UNIT, func))


_ROUTER_LOCK = threading.Lock()


def route_launches() -> None:
    """Give the classic adapter's launches the units the switches name (binary32, algebraic powers); thompson.py's bytes stay.

    Every caller of a launch in ``woof.core.thompson`` calls this first.  THE BREAKAGE THIS PREVENTS: the start's cloud
    sizes are launched before the first microphysics, so the first forecast of a process took them from the ordinary unit
    and every later one from the binary32 unit; the two parted in the last bits from the first radiation on.
    """
    from woof.core import thompson_fast_pow
    if enabled() or thompson_fast_pow.enabled():
        install_launch_router()


def install_launch_router() -> None:
    """Route the classic adapter's ``get_kernel("thompson", ...)`` to the binary32 unit while the switch is on.

    Installed once per process, the first time an enabled run reaches Thompson; it reads the switch
    on every launch, so with the switch off it hands out the ordinary kernels.  thompson.py's bytes
    stay as frozen (tests/test_mp8_frozen.py pins them).  The two moist-theta adapter tiers
    (``thompson_adapter_prepare``/``finish`` with GPUWM_USE_THETA_M) are loaded through
    ``get_kernel_int_defines`` and keep the ordinary unit.
    """
    from woof.core import thompson as _thompson
    with _ROUTER_LOCK:
        if getattr(_thompson.get_kernel, "_thompson_f32_router", False):
            return
        ordinary = _thompson.get_kernel

        def router(name, func, *rest):
            if name == UNIT and not rest:
                from woof.core import thompson_fast_pow
                fast_pow = thompson_fast_pow.enabled()
                if enabled():
                    if fast_pow:
                        # Both switches: the binary32 unit of the algebraic-power source.
                        return _Binary32Launch(thompson_fast_pow.get_kernel(
                            func, thompson_fast_pow.F32_UNIT))
                    return get_kernel(func)
                if fast_pow:
                    return thompson_fast_pow.get_kernel(func)
            return ordinary(name, func, *rest)

        router._thompson_f32_router = True
        router._ordinary = ordinary
        _thompson.get_kernel = router
