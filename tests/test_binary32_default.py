"""A run with nothing set computes in binary32; strict numerics compiles the text on disk, byte for byte.

THE BREAKAGE THIS PREVENTS: through 3.0.19 the default forecast ran WRF's binary64 words in its physics (software
glibc functions, binary64 intermediates), at 1/64 of the binary32 rate on cards of compute capability 12.0.  Only
strict numerics has a use for them.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

from woof import fp32, fp32_source
from woof.core import arwen_plus, regional_speed as rs
from woof.core import kernels

KERNELS = Path(kernels.__file__).resolve().parent

#: Units whose text the pass cannot turn into binary32, and why.  None is a forecast's.  A default run that selected one
#: would keep the ordinary text of that unit and say so in one line.
STILL_BINARY64 = {
    "ftz_probe": "asks the card how it rounds a binary64 word to binary32; no forecast loads it",
    "temf_sfclay": "its log10 works on the bits of a binary64 word",
}

_WIDE = re.compile(r"\bdouble\b|\b__d(?:add|sub|mul|div|sqrt|rcp)_r[nzud]\b|\b__fma_r[nzud]\b"
                   r"|\b__double_as_longlong\b|\b__longlong_as_double\b|\b__double2\w+\b")


@pytest.fixture(autouse=True)
def _a_forecasts_door(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(fp32, "_HELD", [])
    for name in (*rs.RECORDED_ENVS, fp32.ENV, arwen_plus.ENV, *arwen_plus.PARTS, "GPUWM_WRF_EXACT", "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "1")


def _units():
    return sorted(p.stem for p in KERNELS.glob("*.cu"))


def _binary32_text(unit):
    source = kernels.module_source(unit)
    return source, fp32_source.rewrite(source)


# --- what is on ----------------------------------------------------------------------------------------------------

def test_every_member_of_the_umbrella_is_a_default():
    assert set(rs.ALL_FAST_MEMBERS) - {rs.MASTER_ENV} - set(rs.FAST_DEFAULT_ENVS) == set()
    assert set(rs.ALL_SUBSWITCH_ENVS) <= set(rs.FAST_DEFAULT_ENVS)


@pytest.mark.parametrize("name", rs.FAST_DEFAULT_ENVS)
def test_each_part_is_on_and_a_named_zero_turns_that_part_off(name, monkeypatch):
    assert rs.requested_by(name) == rs.BY_DEFAULT
    monkeypatch.setenv(name, "0")
    assert rs.requested_by(name) is None
    others = [other for other in rs.FAST_DEFAULT_ENVS if other != name]
    assert all(rs.requested_by(other) == rs.BY_DEFAULT for other in others)


def test_kernels_are_compiled_in_binary32_and_two_switches_keep_the_old_words(monkeypatch):
    assert fp32.active()
    monkeypatch.setenv(fp32.ENV, "0")
    assert not fp32.active()
    monkeypatch.delenv(fp32.ENV)
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "0")
    assert not fp32.active()


# --- strict numerics and the adjoint keep the text ------------------------------------------------------------------

@pytest.mark.parametrize("how", ["strict", "wrf_exact", "adjoint", "outside_the_doors"])
def test_the_text_on_disk_is_compiled_unchanged(how, monkeypatch):
    if how == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    elif how == "wrf_exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    elif how == "adjoint":
        fp32.hold_binary64("the regional adjoint")
    else:
        monkeypatch.delenv(rs.FAST_DEFAULTS_ENV)
    assert not fp32.active()
    source = "__device__ double twice(double x) { return 2.0 * x; }\n"
    assert fp32.source_for(source) is source


@pytest.mark.parametrize("variable, value", [("GPUWM_NUMERICS", "strict"), ("GPUWM_WRF_EXACT", "1")])
def test_binary32_asked_for_by_name_is_refused_under_strict(variable, value, monkeypatch):
    monkeypatch.setenv(variable, value)
    monkeypatch.setenv(fp32.ENV, "1")
    with pytest.raises(ValueError, match="refused under strict"):
        fp32.active()


# --- no binary64 on a default path ----------------------------------------------------------------------------------

@pytest.mark.parametrize("unit", _units())
def test_no_engine_unit_holds_a_binary64_word_on_a_default_run(unit):
    try:
        _source, text = _binary32_text(unit)
    except fp32_source.BitCodeLeft:
        assert unit in STILL_BINARY64, f"{unit} stays in binary64 on a default run"
        return
    assert unit not in STILL_BINARY64, f"{unit} is binary32 now: take it out of STILL_BINARY64"
    body = fp32_source.strip_comments(text.replace(fp32_source.PRELUDE, ""))
    left = sorted(set(_WIDE.findall(body)))
    assert not left, f"{unit}: {left}"


# --- the list of measured kernels ----------------------------------------------------------------------------------

def test_a_unit_is_rewritten_only_when_every_kernel_in_it_was_measured(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (3.0.20 before its cut): every unit was rewritten unless somebody had found it wrong,
    and the wrong ones were found one by one in forecasts."""
    from woof.fp32_named import BESIDE, MEASURED, NOT_LAUNCHED
    assert not MEASURED & NOT_LAUNCHED and not (MEASURED | NOT_LAUNCHED) & set(fp32.WRONG_IN_BINARY32)
    listed = kernels.module_source("ruc")
    assert fp32.source_for(listed) is not listed
    grown = listed + 'extern "C" __global__ void a_new_kernel(float* a) { double t = a[0]; a[0] = (float)(t * t); }\n'
    assert fp32.source_for(grown) is grown
    monkeypatch.setenv(fp32.ENV, fp32.EVERY_UNIT)
    assert fp32.source_for(grown) is not grown
    monkeypatch.setenv(fp32.ENV, "1")
    assert fp32.source_for(grown) is grown and fp32.active()


def test_another_program_adds_its_own_names_and_never_a_wrong_one(monkeypatch):
    """woof hex holds a list of its own and gives it to each of its processes: its kernels are then rewritten, a unit
    with one kernel on no list is not, and a kernel that is wrong in binary32 stays as written whoever names it."""
    from woof import fp32_named
    monkeypatch.delenv("WOOF_BINARY32", raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(fp32, "_ALSO", set())
    monkeypatch.setattr(fp32, "active", lambda: True)
    unit = "extern \"C\" __global__ void {}(double* a) {{ a[0] = a[0] * 0.1; }}\n"
    mine, other, wrong = unit.format("hex_only_column"), unit.format("nobodys_column"), unit.format("ice_step")
    assert not {"hex_only_column", "nobodys_column"} & fp32_named.MEASURED
    assert fp32.source_for(mine) == mine and not fp32.takes("hex_only_column")
    fp32.also_named(["hex_only_column", "ice_step"])
    assert "double" not in fp32.source_for(mine) and fp32.takes("hex_only_column")
    assert fp32.source_for(mine + other) == mine + other
    assert fp32.source_for(wrong) == wrong
    with pytest.raises(TypeError):
        fp32.also_named("hex_only_column")


def test_every_listed_kernel_is_one_the_package_has():
    from woof.fp32_named import BESIDE, MEASURED, NOT_LAUNCHED
    root = KERNELS.parents[1]
    text = "\n".join(p.read_text(encoding="utf-8") for pattern in ("*.cu", "*.cuh", "*.py") for p in root.rglob(pattern)
                     if p.name != "fp32_named.py")
    words = set(re.findall(r"\w+", text))
    # a name a macro or a launcher puts together is held by its stem
    lost = sorted(k for k in MEASURED | BESIDE | NOT_LAUNCHED if k not in words and not any(
        k.startswith(w) for w in words if len(w) >= 8 and "_" in w))
    assert not lost, lost


# --- units that are wrong in binary32 -------------------------------------------------------------------------------

@pytest.mark.parametrize("kernel", sorted(fp32.WRONG_IN_BINARY32))
def test_a_unit_that_is_wrong_in_binary32_is_compiled_as_written(kernel, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (3.0.20 before its cut): a global run was not finite after its first step, open water
    at the freezing point grew ice, the wave model's clock stood still."""
    monkeypatch.setenv(fp32.ENV, fp32.EVERY_UNIT)
    root = KERNELS.parents[1]
    held = [p for p in (*root.rglob("*.cu"), *root.rglob("*.cuh")) if "ad" not in p.relative_to(root).parts
            and re.search(rf"__global__[^;{{]*\bvoid\s+{kernel}\s*\(", p.read_text(encoding="utf-8"))]
    assert held, f"no unit defines {kernel}: take it out of WRONG_IN_BINARY32"
    for path in held:
        source = path.read_text(encoding="utf-8")
        assert fp32.source_for(source) is source, path.name


@pytest.mark.parametrize("unit", ["satmedmf", "satmedmf_gfsv17", "satmedmf_gfsv17_tempo"])
def test_tke_edmf_runs_the_binary64_column_its_setting_names(unit, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (22 Dec 2026): ``satmedmf_precision = "double"``, the default, was narrowed to binary32
    by the default run.  On 3,072 built columns the heating was 0.005 K a day low on average (17 standard errors) and 0.12
    K a day off in the mean square, against 0.0002 for the column as written."""
    monkeypatch.setenv(fp32.ENV, "1")
    source = kernels.module_source(unit)
    assert fp32.source_for(source) is source


def test_the_ruc_snow_closure_is_compiled_as_written_and_the_ordinary_ruc_unit_is_not(monkeypatch):
    monkeypatch.setenv(fp32.ENV, "1")
    closure = kernels.module_source_int_defines("ruc", (("GPUWM_RUC_SNOW_CLOSURE", 1),))
    assert fp32.source_for(closure) is closure
    ordinary = kernels.module_source("ruc")
    assert fp32.source_for(ordinary) is not ordinary


# --- the pass itself ------------------------------------------------------------------------------------------------

def _rewritten(source):
    return fp32_source.rewrite(source).replace(fp32_source.PRELUDE, "")


def test_a_software_libm_function_becomes_the_cards_binary32_one():
    text = _rewritten("__device__ float gfk_exp(float x) { double t = (double)x; return (float)(t * 0x1.71547652b82fep+0); }\n"
                      "extern \"C\" __global__ void k(float* a) { a[0] = gfk_exp(a[0]); }\n")
    assert "return expf((float)(x));" in text and "double" not in text


def test_a_hosts_binary64_words_keep_their_eight_bytes():
    """A kernel argument the host passes as binary64, an array of them or a struct holding one keeps the host's layout.
    Read as binary32 it would be half of another word, with no error."""
    text = _rewritten("struct S { double g; float h; };\n"
                      "extern \"C\" __global__ void k(double dt, const double* table, S s, float* a) { a[0] = dt * table[1] * s.g; }\n")
    assert "gpuwm_w64 dt" in text and "const gpuwm_w64* table" in text and "gpuwm_w64 g" in text


def test_a_bit_trick_something_still_calls_is_not_turned_into_binary32():
    source = ("__device__ float g(float x) { double k = x + 0x1.8p52; return (float)__double_as_longlong(k); }\n"
              "extern \"C\" __global__ void k(float* a) { a[0] = g(a[0]); }\n")
    with pytest.raises(fp32_source.BitCodeLeft, match="g"):
        fp32_source.rewrite(source)


@pytest.mark.parametrize("source", [
    "__device__ unsigned long long bits(double x) { union { double d; unsigned long long u; } v; v.d = x; return v.u; }\n",
    "typedef union {double f; uint64_t u;} b64;\n__device__ int bits(double x) { b64 v; v.f = x; return (int)(v.u >> 52); }\n"])
def test_a_union_over_a_binary64_words_bits_is_not_turned_into_binary32(source):
    with pytest.raises(fp32_source.BitCodeLeft):
        fp32_source.rewrite(source + 'extern "C" __global__ void k(float* a) { a[0] = (float)bits((double)a[0]); }\n')


def test_a_unit_the_pass_cannot_convert_runs_as_written_and_is_named(capsys, monkeypatch):
    monkeypatch.setenv(fp32.ENV, fp32.EVERY_UNIT)
    monkeypatch.setattr(rs, "_SLOW_PATHS", {})
    monkeypatch.setattr(fp32, "_CACHE", {})
    monkeypatch.setattr(fp32, "_REPORT", {})
    source = ("__device__ float g(float x) { double k = x + 0x1.8p52; return (float)__double_as_longlong(k); }\n"
              "extern \"C\" __global__ void named_kernel(float* a) { a[0] = g(a[0]); }\n")
    assert fp32.source_for(source) is source
    assert "named_kernel" in capsys.readouterr().err
    assert fp32.record()["units_left_in_binary64"]


def test_a_unit_whose_binary32_form_does_not_compile_runs_as_written_and_is_named(capsys, monkeypatch):
    monkeypatch.setenv(fp32.ENV, fp32.EVERY_UNIT)
    monkeypatch.setattr(rs, "_SLOW_PATHS", {})
    for name in ("_CACHE", "_GIVEN", "_REPORT"):
        monkeypatch.setattr(fp32, name, {})
    source = "extern \"C\" __global__ void other_kernel(float* a) { double t = a[0]; a[0] = (float)(t * t); }\n"
    text = fp32.source_for(source)
    assert text != source and fp32.record()["units_rewritten"] == 1

    class CompileException(Exception):
        pass
    assert fp32.as_written(text, RuntimeError("out of memory")) is None       # only the compiler's own refusal
    assert fp32.as_written(text, CompileException("k.cu(3): error: no operator")) == source
    said = capsys.readouterr().err
    assert "other_kernel" in said and "no operator" in said and said.count("\n") == 1
    assert fp32.source_for(source) is source and fp32.record()["units_left_in_binary64"] == ["other_kernel"]
    assert fp32.as_written(source, CompileException("k.cu(3): error: no operator")) is None


def test_inline_ptx_on_binary64_words_gives_way_to_the_plain_branch():
    text = _rewritten("__device__ double pos(double x) {\n#if __CUDA_ARCH__ == 1200\n    double r;\n"
                      "    asm(\"mov.b64 %0, %1;\" : \"=d\"(r) : \"d\"(x));\n    return r;\n#else\n"
                      "    return fmax(0.0, x);\n#endif\n}\n"
                      "extern \"C\" __global__ void k(float* a) { a[0] = pos(a[0]); }\n")
    assert "asm" not in text and "fmaxf(0.0f, x)" in text


def test_a_work_array_counted_in_slots_keeps_eight_byte_slots():
    """Columns share it in interleaved lanes: half a slot's step would write one column over another."""
    text = _rewritten("template<class T> struct View { double* ptr; int n;\n"
                      " __device__ T& at(int i) const { return *reinterpret_cast<T*>(ptr + (size_t)i * 32); } };\n"
                      "extern \"C\" __global__ void k(double* ws, float* a) { View<double> v{ws + threadIdx.x, 4}; v.at(1) = a[0]; }\n")
    assert "gpuwm_w64* ptr" in text and "gpuwm_w64* ws" in text


def test_a_name_for_a_pointer_to_binary64_words_and_a_null_one():
    """The GFS TKE boundary layer names its table's type and hands on a null array; its binary32 form did not
    compile, and that suite ran in binary64 (3.0.20's wizard matrix, p33)."""
    text = _rewritten("using table_t = const double*;\ntypedef double* work_t;\n"
                      "__device__ void f() { double* none = (double*)nullptr; }")
    assert "using table_t = const gpuwm_w64*;" in text and "typedef gpuwm_w64* work_t;" in text
    assert "(float*)nullptr" in text and "gpuwm_w64*)nullptr" not in text


@pytest.mark.parametrize("name", ["satmedmf", "satmedmf_gfsv17", "satmedmf_gfsv17_tempo"])
def test_the_gfs_tke_boundary_layer_compiles_in_binary32(name):
    pytest.importorskip("cupy.cuda.compiler")
    from cupy.cuda import nvrtc  # re-exported by cupy.cuda, not an importable submodule
    try:
        nvrtc.getVersion()
    except Exception as error:  # noqa: BLE001 - a machine without NVRTC, not a kernel that fails to compile
        pytest.skip(f"no NVRTC here: {error}")
    from woof.nvrtc_cache_key import compile_program
    text = fp32_source.rewrite(kernels.module_source(name))
    # through the keyed helper (A160), and a unit that does not compile fails here rather than skipping
    ptx = compile_program(text, ("-std=c++17", "--gpu-architecture=compute_89"), name="unit.cu")
    ptx = ptx if isinstance(ptx, str) else ptx.decode("utf-8", "replace")
    assert ".f64" not in ptx.replace(".reg .f64", "")


def test_a_view_of_the_hosts_work_array_keeps_its_slots_and_a_pointer_list_its_words():
    """The older Thompson column (also the first frame's reflectivity with gsd_diagnostics) lays a view over a binary64
    work array; the ocean diagnostics point at four host arrays in one statement.  Neither compiled in binary32."""
    text = _rewritten("template <typename T> struct Col { T* p; size_t s; };\nstruct Arena { double* d; size_t s;\n"
                      "__device__ Col<double> D() { Col<double> c = {d + 4 * s, s}; return c; } };")
    assert "Col<gpuwm_w64> D()" in text and "Col<gpuwm_w64> c = {" in text and "gpuwm_w64* d;" in text
    text = _rewritten('extern "C" __global__ void k(const double* a, const double* b, float* o) {\n'
                      " const double *A=a+f(1,2),*B=b+3; o[0]=float(A[0]+B[0]);\n}")
    assert "const auto *A=a+f(1,2);" in text and "const auto *B=b+3;" in text


def test_a_declaration_that_names_an_argument_differently_keeps_its_definition():
    """The GFDL radiation announces its routines with other argument names.  The pass took the two for an overload pair and
    kept the announcement: the unit compiled, and its module did not load."""
    text = _rewritten("__device__ double f(double* from, int n);\n__device__ double f(double* a, int count) { return a[count]; }")
    assert "return a[count];" in text


def test_a_kernel_written_by_a_macro_over_a_template_keeps_the_hosts_words_and_computes_in_binary32():
    """The GFS photochemistry: every default run of it took the binary64 text, because the template took one word for the
    host's array and for its own arithmetic."""
    text = _rewritten(
        "template <typename R> __device__ R lg(R x);\n"
        "template <> __device__ double lg<double>(double x) { return log(x); }\n"
        "template <> __device__ float lg<float>(float x) { return logf(x); }\n"
        "template <typename R> __device__ void col(R dt, const R* a, R* out) { out[0] = R(lg<R>(a[0]) * dt); }\n"
        "#define ENTRY(NAME, R) \\\nextern \"C\" __global__ void NAME(R dt, const R* a, R* out) { col<R>(dt, a, out); }\n"
        "ENTRY(k_f64, double)\nENTRY(k_f32, float)\n")
    assert "ENTRY(k_f64, gpuwm_w64)" in text and "ENTRY(k_f32, float)" in text
    assert "col<gpuwm_calc<R>::type>(dt, a, out)" in text and "const GpuwmQ0* a, GpuwmQ1* out" in text
    assert text.count("lg<float>(float x)") == 1


def test_strict_numerics_entries_leave_the_default_form_of_a_unit():
    text = _rewritten('extern "C" __global__ void fsbm_tile_f64(double* a) { a[0] = f<double>(a); }\n'
                      'extern "C" __global__ void fsbm_tile_f32(float* a) { a[0] = f<float>(a); }\n'
                      "GS_ENTRIES(double, f64)\nGS_ENTRIES(float, f32)\n")
    assert "fsbm_tile_f64" not in text and "fsbm_tile_f32" in text
    assert "GS_ENTRIES(float, f32)" in text and "f64)" not in text


def test_two_overloads_that_differ_by_the_word_become_one():
    text = _rewritten("__device__ float f(float a) { return a; }\n__device__ double f(double a) { return a + 1.0; }\n"
                      "extern \"C\" __global__ void k(float* a) { a[0] = f(a[0]); }\n")
    assert text.count("float f(float a)") == 1 and "return a; }" in text


def test_a_null_passed_for_a_binary64_array_keeps_a_type():
    text = _rewritten("__device__ void f(float a, double* out) { if (out) *out = a; }\n"
                      "extern \"C\" __global__ void k(float* a, double* b) { f(a[0], nullptr); f(a[0], b); }\n")
    assert "(float*)nullptr" in text


# --- ArWen+ is the default ------------------------------------------------------------------------------------------

def _settle(monkeypatch, reasons):
    monkeypatch.setattr(arwen_plus, "unsupported", lambda exp: list(reasons))
    monkeypatch.setattr(arwen_plus, "_SAID", set())
    monkeypatch.setattr(arwen_plus, "_SETTLED", [])
    arwen_plus.settle_default(object())


def test_with_nothing_set_a_held_configuration_takes_arwen_plus(monkeypatch, capsys):
    _settle(monkeypatch, [])
    assert arwen_plus.requested() and not arwen_plus.asked()
    assert capsys.readouterr().err == ""
    monkeypatch.delenv(arwen_plus.ENV, raising=False)


def test_another_configuration_runs_the_binary32_parts_and_one_line_says_why(monkeypatch, capsys):
    _settle(monkeypatch, ["mp_physics = 10"])
    said = capsys.readouterr().err
    assert not arwen_plus.requested()
    assert said.count("\n") == 1 and "WOOF-ArWen+ is not used by this run: mp_physics = 10" in said
    assert all(rs.requested_by(name) == rs.BY_DEFAULT for name in rs.FAST_DEFAULT_ENVS)
    assert arwen_plus.default_record() == {"on": False, "why": ["mp_physics = 10"]}


@pytest.mark.parametrize("variable, value", [(arwen_plus.ENV, "0"), (rs.FAST_DEFAULTS_ENV, "0"), ("GPUWM_NUMERICS", "strict"),
                                             ("GPUWM_WRF_EXACT", "1")])
def test_each_way_to_the_old_path_leaves_arwen_plus_off_without_a_word(variable, value, monkeypatch, capsys):
    monkeypatch.setenv(variable, value)
    _settle(monkeypatch, [])
    assert not arwen_plus.requested() and capsys.readouterr().err == ""


def test_the_memory_estimate_counts_the_planes_the_default_will_hold(monkeypatch):
    monkeypatch.setattr(arwen_plus, "unsupported", lambda exp: [])
    with arwen_plus.priced_for(object()):
        assert arwen_plus.requested()
    assert not arwen_plus.requested()


# --- tables a digest holds -------------------------------------------------------------------------------

def test_a_table_builder_is_compiled_as_it_is_written(monkeypatch):
    source = "#define OSAS_TABLE_BUILD 1\n#define GPUWM_TABLE_BUILD 1\nextern \"C\" __global__ void t(double* x) { x[0] = 1.0; }"
    assert fp32.source_for(source) is source
    asked = []
    monkeypatch.setattr(kernels, "load_module_int_defines", lambda name, defines: asked.append((name, defines)))
    monkeypatch.setattr(kernels, "load_module", lambda name: asked.append((name, None)))
    fp32.table_builder("bmj")
    fp32.table_builder("cu_osas", (("OSAS_TABLE_BUILD", 1),))
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    fp32.table_builder("bmj")
    fp32.table_builder("cu_osas", (("OSAS_TABLE_BUILD", 1),))
    assert asked == [("bmj", (fp32.TABLE_BUILD,)), ("cu_osas", (("OSAS_TABLE_BUILD", 1), fp32.TABLE_BUILD)),
                     ("bmj", None), ("cu_osas", (("OSAS_TABLE_BUILD", 1),))]


@requires_gpu
@pytest.mark.parametrize("word", (None, "0"))
def test_every_table_a_digest_holds_passes_it_on_a_default_run(monkeypatch, word):
    """THE BREAKAGE: a default forecast with the old GFS cumulus scheme stopped at its first cumulus call, and one with
    the GFS TKE boundary layer would have on a machine that had not made its table yet; with WOOF_BINARY32=0 one with
    Betts-Miller-Janjic stopped before its first step."""
    from woof.core import column_cumulus, column_cumulus_r8, satmedmf
    if word is not None:
        monkeypatch.setenv(fp32.ENV, word)
    assert fp32.active() is (word is None)
    monkeypatch.setattr(column_cumulus_r8, "_TABLE_CACHE", {})
    monkeypatch.setattr(column_cumulus, "_TABLE_CACHE", {})
    column_cumulus_r8.gfs_funcphys_tables("cu_osas")
    spec = column_cumulus.column_kernel_spec(2)
    assert spec.tables
    column_cumulus.column_tables(spec)
    satmedmf.build_table()


@requires_gpu
def test_a_level_a_rounding_above_the_ground_gets_the_grounds_value():
    """The breakage this prevents: the card's binary32 logarithm put a model level 0.05 Pa above the surface below it,
    so the level was in no bracket, its cloud water was a NaN and the run from GFS stopped (3.0.20's rehearsal)."""
    import cupy as cp
    from woof.ingest.vert import wrf_vert_interp_gpu
    ground = np.arange(50000.0, 105000.0, 0.0625, dtype=np.float32)
    ground = ground[: ground.size // 1000 * 1000].reshape(-1, 1000)
    source = np.stack([ground - step for step in (2000, 5000, 9000, 14000)] + [np.full_like(ground, 4000.0)])
    values = np.zeros_like(source)
    for below in (0.0078125, 0.015625, 0.0234375, 0.046875):
        target = np.stack([ground - np.float32(below), ground - 1000, ground - 3000]).astype(np.float32)
        got = wrf_vert_interp_gpu(values, np.ones_like(ground), source, ground, target, extrap="constant")
        assert int((~cp.isfinite(got)).sum()) == 0
        assert float(abs(got[0] - 1).max()) < 1e-3


@requires_gpu
def test_every_check_a_run_makes_on_its_card_passes_on_the_default_path():
    """THE BREAKAGE: the radiation drivers prove subnormals and the random draws on the card before their first call and
    stop the run when a bit differs, so a rewrite that moves one bit there stops every legacy RRTMG forecast."""
    from woof.core import rrtmg_legacy, rrtmg_legacy_device, rrtmg_lw, rrtmg_mcica
    assert fp32.active()
    rrtmg_mcica.mcica_gpu_preflight(force=True)
    rrtmg_legacy_device.gpu_preflight(force=True)
    rrtmg_legacy.adapter_gpu_preflight(force=True)
    rrtmg_lw.gpu_preflight(force=True)


# --- the replayed aerosol Thompson call -----------------------------------------------------------------------------

@pytest.mark.parametrize("unit", ["thompson_aerosol_warm", "thompson_aerosol_cold", "thompson_aerosol_sat",
                                  "thompson_aerosol_sed", "thompson_aerosol_state"])
@pytest.mark.parametrize("generation", ["fork", "hail"])
def test_the_forks_and_the_hail_kernels_read_a_replayed_graphs_step(unit, generation):
    """THE BREAKAGE: they took the step as a scalar, so the adaptive clock made a new graph at every change of step and
    each kept about 6 MB of card memory; the HRRR suite on a 3-1 km nest ran out of 16 GB after 3 h 13 min."""
    import inspect
    from woof.core import microphysics_aerosol, thompson_aerosol_launch as launch
    from woof.core.thompson_f32 import GRAPH_STEP_DEFINE
    defines = launch.WRF39_DEFINES if generation == "fork" else launch.HAIL_DEFINES
    plain = kernels.module_source_int_defines(unit, defines)
    given = kernels.module_source_int_defines(unit, (*defines, GRAPH_STEP_DEFINE))
    assert "thompson_graph_dt" not in plain
    takes_step = [head for head in re.findall(r'extern\s+"C"\s+__global__[^{]*\{', plain) if re.search(r"\bfloat\s+dt\b", head)]
    assert given.count("if (thompson_graph_dt_active) dt = thompson_graph_dt;") >= len(takes_step)
    assert 'void thompson_set_graph_dt(float v)' in given
    run = inspect.getsource(microphysics_aerosol)
    assert "float(dt) if" not in run[run.index("_MP28_GRAPH.run("):run.index("_MP28_GRAPH.run(") + 1200]


# --- arithmetic CuPy does itself --------------------------------------------------------------------------------------

@requires_gpu
def test_the_dry_morrison_reflectivity_is_one_binary32_kernel():
    """THE BREAKAGE: the reflectivity of a Morrison or NSSL forecast was worked out in binary64 by CuPy, level by level;
    the text rewrite of woof's kernels cannot see CuPy's own."""
    import cupy as cp
    from woof.core import refl
    rng = np.random.default_rng(7)
    shape = (12, 9, 11)
    def mass(): return (10.0 ** rng.uniform(-11, -2, shape)).astype(np.float32)
    def number(): return (10.0 ** rng.uniform(-3, 7, shape)).astype(np.float32)
    host = [(10.0 ** rng.uniform(-6, -1.7, shape)).astype(np.float32), mass(), number(), mass(), number(), mass(), number(),
            rng.uniform(200, 310, shape).astype(np.float32), rng.uniform(5e3, 1.0e5, shape).astype(np.float32)]
    host[2][0, 0, :4] = (0.0, -1.0, np.inf, np.nan)
    host[1][0, 0, :4] = 1.0e-3
    words = dict(xam_r=522.0, xam_s=52.4, xam_g=209.4)
    want = np.empty(shape, np.float32)
    refl.launch_refl10cm_morrison_dry(*host, want, **words)
    got = cp.empty(shape, cp.float32)
    assert fp32.active()
    refl.launch_refl10cm_morrison_dry(*map(cp.asarray, host), got, **words)
    got = got.get()
    assert np.isnan(want[0, 0, :4]).all() and np.array_equal(np.isnan(got), np.isnan(want))
    assert np.nanmax(np.abs(got - want)) < 2.0e-3          # dBZ


@requires_gpu
def test_the_longwave_cap_takes_the_climatology_rows_it_is_given():
    """THE BREAKAGE: binary32 rows stopped every forecast with RRTMGP longwave; the kernel that joins them to the column
    reads eight-byte words."""
    import cupy as cp
    from woof.core import rrtmgp
    assert fp32.active()
    _, _, top, rows = rrtmgp._above_model_rows("lw", 5, 5.0e3, 1.0, xp=cp)
    assert top.dtype == rows.dtype == np.float64
