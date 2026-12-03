"""GFS v17 SAMF shallow convection: GPU kernel against the Fortran scheme.

The fixture (tests/data/samf_shal_c55_fixture.npz) holds 132 real columns of
the 60 km case (2024-05-21 09Z frame; land, open sea, sea ice, tropics deep,
polar night, high terrain; 60 where the scheme fires) and the outputs of
ccpp-physics 8b1a00854f samfshalcnv_run built twice with the UFS GNU flags:
conv_wp binary64 (the default GFS build) and NOAA's single-precision SAMF
build (ufs-weather-model SAMFCNV_32BIT=ON: the SAMF files compiled with
-DSAMFCNV_USE_SP and single default reals; conv_wp binary32).  Rebuild:
tools/samf_shal_ref/build.sh (and SINGLE=1), then tools/samf_shal_reftest.py
fixture, or fixture-input and fixture-refs for the reference sets alone.

THE BREAKAGE THE FIXTURE TESTS PREVENT: the first fixture's "32-bit" set was
the binary64 build compiled a second time (-DSAMFCNV_32BIT is the CMake
option's name; mo_conv_kind.F90 reads SAMFCNV_USE_SP), so the binary32
word-for-word test compared a binary32 kernel with binary64 words and could
pass on no card (59 of 132 rain words differed on a 24 GB sm_89 and a 32 GB
sm_120 card alike), while the kernel was in fact NOAA's single-precision
build word for word.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from woof.core import gfs_funcphys as fp
from woof.core.samf_shallow import SamfShallowSettings, _check_supported

FIXTURE = Path(__file__).resolve().parent / "data" / "samf_shal_c55_fixture.npz"
FIELDS = ("rn", "ten_t", "ten_u", "ten_v", "ten_q1", "dqtr", "cnvw", "cnvc", "ud_mf", "dt_mf")


def test_fpvs_table_endpoints():
    c1, c2, tb = fp.gpvs()
    assert tb.size == 7501
    assert c2 == 1.0 / ((330.0 - 180.0) / 7500)
    # fpvsx at the triple point is psat (tr = 1: pow(1, x) * exp(0))
    assert fp.fpvsx(fp.CON_TTP) == fp.CON_PSAT
    assert np.all(np.diff(tb) > 0)


def test_refuses_options_gfs_v17_does_not_run():
    for name in ("hwrf_samfshal", "progsigma", "progomega"):
        with pytest.raises(ValueError, match=name):
            _check_supported(SamfShallowSettings(**{name: True}))
    _check_supported(SamfShallowSettings())


# What samfshalcnv assigns from conv_wp expressions alone: binary32 words in the single-precision build.
SINGLE_WORDS = ("rn", "ten_t", "ten_u", "ten_v", "ten_q1", "dqtr", "dt_mf")


def test_fixture_single_reference_is_the_single_precision_build():
    z = np.load(FIXTURE)
    fired = z["ref_kcnv"] == 2
    assert fired.sum() >= 50
    np.testing.assert_array_equal(z["ref32_kcnv"], z["ref_kcnv"])
    for k in SINGLE_WORDS:
        single, double = z["ref32_" + k], z["ref_" + k]
        assert np.array_equal(single, single.astype(np.float32)), f"ref32_{k} holds words binary32 cannot"
        assert not np.array_equal(double, double.astype(np.float32)), f"ref_{k}: the property tells nothing"
    for k in FIELDS:
        assert (z["ref32_" + k] != z["ref_" + k]).any(), f"ref32_{k} is the binary64 build's output"
    # the two builds are the same scheme: close, never equal
    assert np.abs(z["ref32_rn"] - z["ref_rn"]).max() <= 1e-3 * np.abs(z["ref_rn"]).max()


def test_reference_tool_refuses_an_output_of_the_wrong_build(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "samf_shal_reftest", Path(__file__).resolve().parents[1] / "tools" / "samf_shal_reftest.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    z = np.load(FIXTURE)
    ncol, km = z["in_psp"].size, z["in_t1"].shape[0]

    def write(path, bits):
        with open(path, "wb") as f:
            np.zeros(3 * ncol, "<i4").tofile(f)
            np.zeros(ncol + 3 * ncol * km + ncol * km * (tool.NTRAC + tool.NN) + 4 * ncol * km, "<f8").tofile(f)
            np.zeros(1, "<i4").tofile(f)
            if bits is not None:
                np.array([bits], "<i4").tofile(f)
        return tool.read_out(str(path), ncol, km)

    assert write(tmp_path / "d", 64)["conv_wp_bits"] == 64
    tool.require_build("--ref", write(tmp_path / "d", 64), 64)
    tool.require_build("--ref32", write(tmp_path / "s", 32), 32)
    with pytest.raises(SystemExit, match="binary64"):
        tool.require_build("--ref32", write(tmp_path / "d", 64), 32)      # the first fixture's mistake
    with pytest.raises(SystemExit, match="older than this check"):
        tool.require_build("--ref32", write(tmp_path / "o", None), 32)
    script = (Path(__file__).resolve().parents[1] / "tools" / "samf_shal_ref" / "build.sh").read_text()
    assert "-DSAMFCNV_USE_SP" in script and "-fno-default-real-8" in script
    assert "*SAMFCNV_32BIT*)" in script and "exit 2" in script


def test_word_for_word_arms_refuse_a_fast_process(monkeypatch):
    from woof import numerics
    from woof.core import samf_shallow as ss
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    for precision in ("strict", "fast32-strict"):
        with pytest.raises(ValueError, match="strict numerics"):
            ss.SamfShallow(55, precision=precision)
    ss._require_strict_process("fast")
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    for precision in ss.WORD_FOR_WORD:
        ss._require_strict_process(precision)


def test_word_for_word_arms_compile_without_flush_to_zero(monkeypatch):
    """CuPy's RawModule appends -ftz=true after its caller's options, so an arm that asks for --ftz=false
    there does not get it; the word-for-word arms go through the engine's direct route."""
    cp = pytest.importorskip("cupy")
    from woof.core import kernels
    from woof.core import samf_shallow as ss
    calls = []

    class _Module:
        def get_function(self, name):
            return name

    def direct(source, *, module_key, filename, device):
        calls.append(("direct", module_key, filename, device, "__fdiv_rn" in source))
        return _Module()

    def raw(code, options=(), **kw):
        calls.append(("raw", tuple(options)))
        return _Module()

    monkeypatch.setattr(kernels, "compile_no_ftz", direct)
    monkeypatch.setattr(cp, "RawModule", raw)
    import importlib
    monkeypatch.setattr(importlib.import_module("woof.certify.kernel_manifest"), "record_module",
                        lambda *a, **k: None)
    for precision in ss.WORD_FOR_WORD:
        assert "--ftz=false" in ss._unit(precision)[1] and "--fmad=false" in ss._unit(precision)[1]
        assert ss._module.__wrapped__(precision, 0) == "samf_shal_run"
    assert calls == [("direct", "gfs_v17:samf_shallow:strict", "samf_shal.cu", 0, True),
                     ("direct", "gfs_v17:samf_shallow:fast32-strict", "samf_shal.cu", 0, True)]
    del calls[:]
    assert ss._module.__wrapped__("fast") == "samf_shal_run"
    assert calls == [("raw", ("-std=c++17", "--fmad=true"))]


@pytest.mark.parametrize("precision", ["fast", "fast32-strict"])
def test_binary32_arms_hold_no_division_a_flushing_compile_rewrites(precision):
    """A146: under -ftz=true NVRTC compiles a binary32 x / C for compute_100/120 as x * RN(1/C).  The
    kernel had three (the 9 km and 75 km resolution factors and the TKE range of the entrainment
    factor); compiled as RawModule compiles them, the binary32 arms must hold none, on either
    architecture.  Needs NVRTC, no card."""
    try:
        from cupy.cuda import nvrtc
        nvrtc.getVersion()
    except Exception as exc:
        pytest.skip(f"CuPy's NVRTC is not importable here ({exc})")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.literal_division_census import Unit, census_unit, rewrite_sites
    from woof.core import samf_shallow as ss
    source, options = ss._unit(precision)
    flushing = tuple(o for o in options if "ftz" not in o)          # RawModule's -ftz=true wins
    unit = Unit(f"samf_shallow:{precision}", source, flushing, [])
    row = census_unit(unit)
    assert row["div_rn_f32"], "the census compiled no binary32 division: it read nothing"
    assert row["constant_divisor_sites"] == [], row["constant_divisor_sites"]
    assert rewrite_sites(unit)["rewritten_sites"] == []


def _run(precision):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    from woof.core.samf_shallow import SamfShallow
    z = dict(np.load(FIXTURE))
    km = z["in_t1"].shape[0]
    g = {k[3:]: cp.asarray(v) for k, v in z.items() if k.startswith("in_")}
    ncol = g["psp"].size
    kbot = cp.zeros(ncol, dtype=cp.int32)
    ktop = cp.zeros(ncol, dtype=cp.int32)
    out = SamfShallow(km, precision=precision).run(
        delt=float(z["delt"]), kbot=kbot, ktop=ktop, **g)
    got = {k: cp.asnumpy(v) for k, v in out.items()}
    for k in ("kcnv", "cnvw", "cnvc", "ud_mf", "dt_mf"):
        got[k] = cp.asnumpy(g[k])
    got["kbot"], got["ktop"] = cp.asnumpy(kbot), cp.asnumpy(ktop)
    return z, got


def test_strict_matches_default_gfs_build_word_for_word():
    z, got = _run("strict")
    for k in ("kcnv", "kbot", "ktop"):
        np.testing.assert_array_equal(got[k], z["ref_" + k])
    for k in FIELDS:
        assert np.array_equal(got[k].view(np.uint64), z["ref_" + k].view(np.uint64)), k
    assert (z["ref_kcnv"] == 2).sum() > 0


def test_fast32_strict_matches_samfcnv_32bit_build():
    z, got = _run("fast32-strict")
    for k in ("kcnv", "kbot", "ktop"):
        np.testing.assert_array_equal(got[k], z["ref32_" + k])
    for k in FIELDS:
        np.testing.assert_allclose(got[k], z["ref32_" + k], rtol=0, atol=0, err_msg=k)
        assert np.array_equal(got[k].view(np.uint64), z["ref32_" + k].view(np.uint64)), k


def test_fast_path_within_binary32_tolerance_of_gfs():
    z, got = _run("fast")
    scale = lambda a: max(float(np.abs(a).max()), 1e-30)
    for k in ("ten_t", "ten_q1", "rn"):
        ref = z["ref_" + k]
        # relative to the field's own range: the binary32 scheme's spread
        assert np.abs(got[k] - ref).max() <= 2e-2 * scale(ref), k
