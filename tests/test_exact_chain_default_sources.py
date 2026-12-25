"""Independent 2.8.9 source identities for mode-selected default physics."""
import hashlib
from pathlib import Path
import pytest
from woof.core import kernels

BASE_SOURCES = {
    # RE-PINNED for 3.0.20: the three NSSL units below moved on purpose (8d7d2ff47c, 8fa535d40c, 634f5f7c9b, 6181318cb6: the
    # exact unit's corrections, rain and cloud ice at the ground, shedding held to what was collected).
    # The CCN override and the graupel number bound each have their
    # own macro. The production fast path enables the latter whenever
    # frozen fields are present. Check the original source separately.
    'nssl2_nucond_default.cu': '38d4f42e989e75728791331c22c9290efdc3acf74e91b03226d022b73a078cc6',
    'nssl2_default.cu': '37173f1bcc9ec0fd6c6f4afe060c0d984bcd14abc5d4841d05aa62e6ac85d3ea',
    'nssl2_fused_gs_default.cu': '58188012e94f09df136911e911d1231603fbf42ba7b251d2149f45be50799459',
    'nssl2_driver_support_default.cu': '761ea636e4b0ade3fefc7f2634d24f6c12119df324db5e71967ec080ac83ab75',
    'nssl2_diagnostics_default.cu': 'a95ae9e0bc3dd20a13865cfa6d1148d2a78ee5d7c17c9c1bca9a0c8dbdf19868',
    # ysu_default.cu since b00a0b9ecb1: ae709149b5a reworded a measured-on
    # comment (an export hit) and the calm-column early exit was removed
    # (bl_ysu_run has none: a calm column runs the whole scheme in WRF).
    # RE-PINNED for 3.0.8 (1617): ysu_default.cu moved by the differentiation-tool
    # hooks; forward output identity: OPT-IN-FOLDS-2026-11-25/FOLD-kernels-two-arch.md. Was f56e3ec7.
    "ysu_default.cu": "a707e08230d605193406ed43ad43c8c534d3e5b5aa449871f32aeb5688c3a730",
    # RE-PINNED for 3.0.8 (1617): ysu_topo_default.cuh moved by the differentiation-tool
    # hooks; forward output identity: OPT-IN-FOLDS-2026-11-25/FOLD-kernels-two-arch.md. Was 031efb13.
    "ysu_topo_default.cuh": "af4d04e40a27cb2192a255f255f03237e7f3a8676945612c04a2980b42008b8a",
    # Kessler is ONE unit in both modes since the 2.9.1 exact-chain merge
    # (d5e98e3ba59: "kessler_default.cu ... not carried"): kessler.cu with
    # the glibc_flt32 header is bitwise WRF 4.6.1 (9ccf3e922b5), so no
    # mode-selected default blob exists for it.
}

# The 2.8.9 sources with variable CCN and the graupel bound disabled.
DEFAULT_COMPILED = {
    'nssl2_nucond_default.cu': 'ea80562e412b1d4d46c3ad4c957c32fad91abcb3e1499eaf71af0c1e6624bb12',
    'nssl2_driver_support_default.cu': 'f4d7e1cb607d874956a24f7fdf034aec916d0fcebf55ff95fe0396643553aeb4',
}


def _without_macro(data: bytes, macro: bytes) -> bytes:
    """``data`` as compiled with ``macro`` undefined (its #else arms kept)."""
    out, state, depth = [], None, 0
    for line in data.splitlines(keepends=True):
        stripped = line.strip()
        if state is None:
            if stripped == b"#ifdef " + macro:
                state, depth = "if", 0
            else:
                out.append(line)
            continue
        if stripped.startswith(b"#if"):
            depth += 1
        elif stripped == b"#endif" and depth:
            depth -= 1
        elif stripped == b"#endif":
            state = None
            continue
        elif stripped == b"#else" and depth == 0:
            state = "else"
            continue
        if state == "else":
            out.append(line)
    assert state is None, f"unterminated #ifdef {macro.decode()}"
    return b"".join(out)


@pytest.mark.parametrize("filename", sorted(DEFAULT_COMPILED))
def test_base_blob_is_intact_outside_nssl_extensions(filename):
    root = Path(kernels.__file__).parent
    data = _without_macro((root / filename).read_bytes(), b"NSSL2_VARIABLE_CCCN")
    data = _without_macro(data, b"NSSL2_GRAUPEL_INTERCEPT")
    assert hashlib.sha256(data).hexdigest() == DEFAULT_COMPILED[filename]


@pytest.mark.parametrize("filename", sorted(BASE_SOURCES))
def test_selected_default_source_is_the_independent_base_blob(filename):
    root = Path(kernels.__file__).parent
    if filename == "nssl2_default.cu":
        source = (root / "nssl2.cu").read_text()
        for old, new in (("gfk_pow(", "powf("), ("gfk_exp(", "expf("), ("gfk_log(", "logf(")):
            source = source.replace(old, new)
        data = source.encode()
    else:
        data = (root / filename).read_bytes()
    assert hashlib.sha256(data).hexdigest() == BASE_SOURCES[filename]


def test_kessler_is_one_unit_in_both_modes(monkeypatch):
    import woof.wrf_exact as exact
    root = Path(kernels.__file__).parent
    assert not (root / "kessler_default.cu").exists()
    assert "kessler" not in kernels._DEFAULT_SOURCE_MODULES
    for enabled in (False, True):
        monkeypatch.setattr(exact, "ENABLED", enabled)
        assert kernels._unit_text("kessler") == (root / "kessler.cu").read_text()

@pytest.mark.parametrize("name", ("ysu",))
def test_ysu_module_keeps_the_default_source_in_both_modes(name, monkeypatch):
    import woof.wrf_exact as exact
    root = Path(kernels.__file__).parent
    monkeypatch.setattr(exact, "ENABLED", False)
    assert kernels._unit_text(name) == (root / (name + "_default.cu")).read_text()
    expected = ("glibc_flt32.cuh", "ysu_topo_default.cuh") if name == "ysu" else ()
    assert kernels._extra_header_text(name) == "".join((root / h).read_text() for h in expected)
    assert kernels.module_options(name) == (("-std=c++17", "--fmad=false") if name == "ysu" else ("-std=c++17",))
    monkeypatch.setattr(exact, "ENABLED", True)
    assert kernels._unit_text(name) == (root / (name + "_default.cu")).read_text()
    assert "--fmad=false" in kernels.module_options(name)
    strict = kernels.module_source(name)
    if name == "ysu":
        assert "real ysu_max(" in strict and "real ysu_get_pblh(" in strict


def test_strict_ysu_header_has_one_divisor_helper():
    header = (Path(kernels.__file__).parent / "ysu_480_topo.cuh").read_text()
    assert header.count("real ysu_pos(") == 1

@pytest.mark.parametrize("name", ('nssl2_nucond', 'nssl2', 'nssl2_fused_gs', 'nssl2_driver_support', 'nssl2_diagnostics'))
def test_nssl_default_keeps_base_source_and_strict_receives_its_own_headers(name, monkeypatch):
    import woof.wrf_exact as exact
    root = Path(kernels.__file__).parent
    monkeypatch.setattr(exact, "ENABLED", False)
    filename = name + ("_default.cu" if name in kernels._DEFAULT_SOURCE_MODULES else ".cu")
    assert kernels._unit_text(name) == (root / filename).read_text()
    expected = "#define gfk_pow powf\n#define gfk_exp expf\n#define gfk_log logf\n" if name == "nssl2" else ""
    assert kernels._extra_header_text(name) == expected
    monkeypatch.setattr(exact, "ENABLED", True)
    assert kernels._unit_text(name) == (root / (name + ".cu")).read_text()
    assert kernels._extra_header_text(name) == "".join((root / h).read_text() for h in ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"))
