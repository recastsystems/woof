"""The regional adjoint's single-precision choice: what is chosen, what is compiled, what the gates judge.

Breakage this prevents: single precision running for a user who did not ask
for it; ``auto`` choosing it on a card that is fast in double; a kernel built
"in single" that still computes in double (on a 1/64-rate card that is the
whole cost it exists to remove) or that rounds a double literal to zero; and a
gate that passes a single-precision gradient that is not the derivative.
"""
import re
import subprocess
import sys

import pytest

from woof.ad.regional import gates, precision
from woof.ad.regional.precision import W, single_source


def test_a_gradient_is_single_on_a_card_slow_in_double_with_no_choice_given(monkeypatch):
    """The sensitivity of a 576 km storm domain took 45 s and 31 GB of the card in double, the default, and takes 15 s
    and 22 GB in single for the same maps: with nothing said, a GeForce or RTX PRO card now takes single."""
    from woof.ad.regional.session import gradient_precision
    monkeypatch.delenv(precision.ENV, raising=False)
    assert gradient_precision(rate=64) == gradient_precision(rate=32) == "f32"
    assert gradient_precision(rate=2) == "f64"                 # a data-centre card: double costs it a factor of 2
    assert gradient_precision("f64", rate=64) == "f64" and gradient_precision("f32", rate=2) == "f32"
    monkeypatch.setenv(precision.ENV, "f64")
    assert gradient_precision(rate=64) == "f64"
    monkeypatch.setenv(precision.ENV, "half")
    with pytest.raises(ValueError, match="WOOF_AD_GRAD_PREC='half'"):
        gradient_precision(rate=64)


def test_the_commands_name_the_default_they_take():
    import argparse
    from woof.ad import cli
    p = argparse.ArgumentParser(prog="woof")
    cli.register_cli(p.add_subparsers(dest="command"))
    subs = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction)).choices
    words = {n: next(a.help for a in subs[n]._actions if a.dest == "ad_grad_prec") for n in ("sensitivity",
                                                                                             "adjoint-test")}
    assert "then auto." in words["sensitivity"] and "then f64," in words["adjoint-test"]


def test_the_gates_measure_in_double_and_the_environment_is_read_only_without_a_choice(monkeypatch):
    monkeypatch.delenv(precision.ENV, raising=False)
    assert precision.resolve() == "f64" == precision.resolve("f64") == precision.current()
    monkeypatch.setenv(precision.ENV, "f32")
    assert precision.resolve() == "f32"
    assert precision.resolve("f64") == "f64"
    monkeypatch.setenv(precision.ENV, "half")
    with pytest.raises(ValueError, match="WOOF_AD_GRAD_PREC='half'.*auto, f32, f64"):
        precision.resolve()
    with pytest.raises(ValueError, match="one of auto, f32, f64"):
        precision.resolve("single")


@pytest.mark.parametrize("rate,word", [(2, "f64"), (3, "f64"), (16, "f32"), (32, "f32"), (64, "f32")])
def test_auto_is_single_only_on_a_card_slow_in_double(rate, word):
    assert precision.resolve("auto", rate=rate) == word


def test_the_arithmetic_in_force_nests_and_comes_back():
    with precision.use("f32"):
        assert (W.name, W.ctype, W.itemsize, W.node_bytes, W.suffix) == ("f32", "float", 4, 16, ":f32")
        assert W.scalar(0.1).dtype.itemsize == 4
        with precision.use("f64"):
            assert (W.name, W.ctype, W.itemsize, W.node_bytes, W.suffix) == ("f64", "double", 8, 24, "")
        assert W.name == "f32"
    assert W.name == "f64"
    with pytest.raises(ValueError, match="auto"):
        with precision.use("auto"):
            pass


def test_single_source_turns_types_and_literals_and_leaves_the_rest():
    src = ('// a double 1.0 in a comment\n/* 2.0 double */\nconst double a = 1.0, b = .5, c = 1.e-3, d = 0x1p-3, '
           'e = 2.0f;\nint n = 10, m = 0x1F, k = idx1.x; const /*f64*/ double* t; double u = /*f64*/ 1.0;\n'
           '#define CP_D 1004.5\nprintf("%f double 1.0");')
    out = single_source(src)
    assert "// a double 1.0 in a comment" in out and "/* 2.0 double */" in out and '"%f double 1.0"' in out
    assert "const float a = 1.0f, b = .5f, c = 1.e-3f, d = 0x1p-3f, e = 2.0f;" in out
    assert "int n = 10, m = 0x1F, k = idx1.x;" in out
    assert "const /*f64*/ double* t; float u = /*f64*/ 1.0;" in out
    assert "#define CP_D 1004.5f" in out


@pytest.mark.parametrize("literal", ["1.e-300", "1.e300", "1e-46"])
def test_a_literal_single_precision_cannot_hold_is_refused_not_rounded(literal):
    with pytest.raises(ValueError, match=f"unit.cu: the literal {re.escape(literal)} has no single"):
        single_source(f"double tiny = {literal};", name="unit.cu")
    assert single_source(f"double t = {literal};", literals={literal: "1.e-30f"}) == "float t = 1.e-30f;"
    assert single_source("double t = 1.17549435e-38;") == "float t = 1.17549435e-38f;"


def test_the_double_build_compiles_the_source_it_always_compiled():
    src = "double a = 1.0;"
    assert precision.unit_source(src) is src
    with precision.use("f32"):
        assert precision.unit_source(src) == "float a = 1.0f;"


def _hand_written_units():
    from woof.ad.regional.families.acoustic_adv import (acoustic_col_ad, acoustic_simple_ad, acoustic_uv_ad,
                                                         advection_ad, pd_advection_ad)
    from woof.ad.regional.families.diff_lbc import handlers as diff_lbc
    from woof.ad.regional.families.dycore_core import handlers as dycore
    from woof.ad.regional.families.elementwise_glue import handlers as elementwise
    from woof.ad.regional.families.pbl_sfclay_noah import handlers as pbl
    from woof.ad.regional.families.rrtmgp_rad import handlers as rrtmgp
    return {"acoustic_simple_ad": acoustic_simple_ad._get_mod, "acoustic_uv_ad": acoustic_uv_ad._get_mod,
            "advection_ad": advection_ad._get_mod, "pd_advection_ad": pd_advection_ad._get_mod,
            "pd_advection_ad+held": pd_advection_ad._get_held_mod,
            "acoustic_col_ad": lambda: acoustic_col_ad._get_mod(50),
            "diff6_lbc_ad.cu": lambda: diff_lbc._load_mod("diff6_lbc_ad.cu"),
            "smag2d_ad.cu": lambda: diff_lbc._load_mod("smag2d_ad.cu"),
            "kernels_bwd": lambda: dycore._get_bwd_kernel("k"), "kernels_jvp": lambda: dycore._get_jvp_kernel("k"),
            "elementwise_glue": elementwise._get_fused_ew_mod,
            "rrtmgp_ad_kernels.cu": lambda: rrtmgp._get_mod("rrtmgp_ad_kernels.cu"),
            "rrtmgp_rte_ad.cu": lambda: rrtmgp._get_mod("rrtmgp_rte_ad.cu", (("RTE_MAX_NLAY", 128),)),
            "ysu_held_ad": pbl._get_ysu_held_ad_kernel, "noah_sfcdiags_ad": lambda: pbl._sfcdiags_fn("k")}


#: Kernels of those units that call sinf or cosf: CUDA's own single-precision routine reduces an argument above
#: 105,615 radians with one integer-to-double product.  Nothing else in them is double.
_TRIGONOMETRY = {f"acoustic_col_ad::advance_w_phi{m}{d}" for m in ("", "_msf") for d in ("_bwd_p1", "_jvp")} | {
    "rrtmgp_ad_kernels.cu::rls_calc_coszen_hrang_bwd", "rrtmgp_ad_kernels.cu::rls_calc_coszen_hrang_jvp"}
_REDUCTION = re.compile(r"cvt\.rn\.f64\.s64|mul\.rn\.f64|cvt\.rn(\.ftz)?\.f32\.f64")


def test_every_hand_written_unit_in_single_precision_has_no_double_instruction(monkeypatch):
    """NVRTC's own PTX, for the two architectures the kernels were measured on; no card needed."""
    cp = pytest.importorskip("cupy")
    import importlib
    nvrtc = importlib.import_module("cupy_backends.cuda.libs.nvrtc")
    try:
        nvrtc.getVersion()
    except Exception:  # noqa: BLE001 - no NVRTC library on this host
        pytest.skip("no NVRTC library on this host")
    from woof import cuda_subnormals
    from woof.nvrtc_cache_key import compile_program
    manifest = importlib.import_module("woof.certify.kernel_manifest")
    built = []

    class _Module:
        def __init__(self, code=None, options=(), **kw):
            self.code, self.options = code, tuple(options)

        def compile(self):
            built.append(self)

        def get_function(self, name):
            return name

    monkeypatch.setattr(cp, "RawModule", _Module)
    monkeypatch.setattr(manifest, "record_module", lambda *a, **k: None)
    monkeypatch.setattr(cuda_subnormals, "install", lambda *a, **k: None)
    found = {}
    for name, load in _hand_written_units().items():
        del built[:]
        with precision.use("f32"):
            load()
        if not built:                      # a build kept by an earlier test of this process
            continue
        try:
            ptx = compile_program(built[0].code, built[0].options + ("-arch=compute_89",))
        except Exception as error:  # noqa: BLE001
            pytest.fail(f"{name}: {str(error)[-3000:]}")
        ptx = ptx.decode() if isinstance(ptx, bytes) else ptx
        kernel = "?"
        for line in ptx.splitlines():
            m = re.match(r"\.visible \.entry (\w+)", line)
            kernel = m.group(1) if m else kernel
            op = re.match(r"\s+(\w[\w.]*\.f64[\w.]*)\s", line)
            if op and not (f"{name}::{kernel}" in _TRIGONOMETRY and _REDUCTION.fullmatch(op.group(1))):
                found.setdefault(f"{name}::{kernel}", []).append(line.strip())
    assert not found, {k: v[:4] for k, v in found.items()}


def test_every_kernel_kept_in_double_is_a_registered_one_with_its_reason():
    pytest.importorskip("cupy")
    from woof.ad.regional import session
    handlers, _jvp, _out = session.load_handlers()
    for kernel, why in precision.DOUBLE_ONLY.items():
        assert kernel in handlers, kernel
        assert len(why) > 20, kernel
        assert precision.uses_double(kernel)
    assert not precision.uses_double("flux_div_scalar")


def test_a_kernel_test_in_single_is_judged_in_single_roundings():
    eps = 2.0 ** -23
    far = gates.kernel_dot_test(1.0, 1.0 + 100 * eps, 10.0, "f32")
    assert not far["holds"] or far["held_by"] == "relative"
    wrong = gates.kernel_dot_test(1.0, 1.01, 10.0, "f32")
    assert not wrong["holds"]
    near = gates.kernel_dot_test(1.0, 1.0 + 300 * eps, 1000.0, "f32")
    assert near["holds"] and near["held_by"] == "rounding"
    assert not gates.kernel_dot_test(1.0, 1.0 + 300 * eps, 1000.0)["holds"]       # double: eight orders tighter


def test_a_kernel_gradient_is_judged_by_what_its_inputs_resolve_only_where_they_resolve_less():
    """Breakage this prevents: a lossy single kernel passed on a wide bar meant for one whose derivative
    single-precision inputs do not fix (the boundary layer), or that one failed for a difference its inputs make."""
    import numpy as np
    a = {3: np.linspace(1.0, 2.0, 40)}
    off = lambda r: {3: a[3] * (1.0 + r)}
    assert gates.single_against_double(off(5e-4), a)["holds"]
    assert not gates.single_against_double(off(5e-3), a)["holds"]
    held = gates.single_against_double(off(5e-3), a, None, [off(2e-3), off(-8e-3)])
    assert held["holds"] and abs(held["resolution"][3] - 8e-3) < 1e-9
    assert gates.single_against_double(off(1.5e-2), a, None, [off(2e-3), off(-8e-3)])["holds"]
    assert not gates.single_against_double(off(1.7e-2), a, None, [off(2e-3), off(-8e-3)])["holds"]
    assert not gates.single_against_double({3: a[3] * np.nan}, a, None, [off(8e-3)])["holds"]


def test_the_summary_says_which_kernel_was_judged_by_its_inputs():
    row = {"holds": True, "relative": 1e-6, "against_double": {"by_input": {1: 2e-3, 8: 4e-3}, "worst": 4e-3,
                                                               "worst_input": 8, "resolution": {1: 1e-2, 8: 5e-3}}}
    lines = gates.summary_lines({"case": "c", "case_note": "", "woof": "", "card": "", "precision": "f32",
                                 "windows": {}, "kernels": {"ysu_column": row}, "passed": True, "seconds": 1.0,
                                 "kernel_differences": {"ysu_column": {"outcome": "not judged"}}})
    text = "\n".join(lines)
    assert "ysu_column: over that limit" in text and "4.0e-03 against 5.0e-03 (argument 8)" in text
    assert "0 pass, 0 fail [], 1 not judged" in text and lines[-1].startswith("verdict: PASS")


def test_a_window_whose_single_gradient_is_not_the_double_one_fails():
    import numpy as np
    a = {"thp": np.ones((2, 3)), "qv": np.zeros((2, 3))}
    same = gates.window_against_double({"thp": np.ones((2, 3)) * (1 + 1e-6), "qv": np.zeros((2, 3))}, a)
    assert same["worst"] < 2e-6 and same["finite"]
    off = gates.window_against_double({"thp": 1.05 * np.ones((2, 3)), "qv": np.zeros((2, 3))}, a)
    assert off["worst"] > gates.SINGLE_WINDOW_AGREEMENT and not off["holds"] and same["holds"]
    near, far = ({"thp": r * np.ones((2, 3)), "qv": np.zeros((2, 3))} for r in (1.03, 1.02))
    assert gates.window_against_double({"thp": 1.05 * np.ones((2, 3)), "qv": np.zeros((2, 3))}, a, (), (near,))["holds"]
    assert not gates.window_against_double({"thp": 1.05 * np.ones((2, 3)), "qv": np.zeros((2, 3))}, a, (), (far,))["holds"]
    # one start of several that moves the double gradient that far does not excuse the difference; two do
    wrong = {"thp": 1.05 * np.ones((2, 3)), "qv": np.zeros((2, 3))}
    assert not gates.window_against_double(wrong, a, (), (near, far, far, far, far))["holds"]
    assert gates.window_against_double(wrong, a, (), (near, near, far, far, far))["holds"]
    lost = gates.window_against_double({"thp": np.ones((2, 3)), "qv": np.full((2, 3), 1e-9)}, a)
    assert lost["worst"] == float("inf")
    noted = gates.window_against_double({"thp": np.ones((2, 3)), "qv": np.full((2, 3), 1e-9)}, a, aside=("qv",))
    assert noted["worst"] == 0.0 and noted["aside"] == ["qv"] and noted["fields"]["qv"]["relative_l2"] == float("inf")
    win = {"g1": {}, "g3": {}, "g4": {"repeat": {"holds": True}, "zero_seed": {"holds": True}}}
    assert gates._verdict({"windows": {"1": {**win, "single_window": same}}})
    assert not gates._verdict({"windows": {"1": {**win, "single_window": off}}})


def test_the_kernel_differences_fail_on_a_steady_offset_and_not_on_noise():
    judge = gates.judge_kernel_differences
    assert judge([1.4, 1.1, 1.01, 1.001, 0.999, 0.9, 2.0, 5.0])[0] == "pass"
    assert judge([0.95, 0.9501, 0.9499, 0.9500, 0.94, 0.8, 1.7, -3.0])[0] == "fail"
    assert judge([1.4, 1.2, 0.7, 1.3, 0.2, -1.0, 9.0, 5.0])[0] == "not judged"
    # two sizes that read 1 came first: what follows is rounding (wrf_smag_flux_s on an RTX 4090)
    assert judge([0.5601, 0.9569, 0.9966, 0.9989, 0.9702, 0.9761, 0.9680, 0.5205])[0] == "not judged"
    # one size near 1, or two on the way past it, do not excuse a steady offset
    assert judge([0.5601, 0.9569, 0.9989, 0.9702, 0.9761, 0.9680, 0.9700, 0.5205])[0] == "fail"
    assert judge([0.90, 0.985, 1.01, 1.03, 1.0301, 1.0299, 1.03, 1.03])[0] == "fail"
    nan = float("nan")
    assert judge([nan] * 8)[0] == "not judged"
    win = {"g1": {}, "g3": {}, "g4": {"repeat": {"holds": True}, "zero_seed": {"holds": True}}}
    assert not gates._verdict({"windows": {"1": win}, "kernel_differences": {"k": {"outcome": "fail"}}})


@pytest.mark.parametrize("door", [("sensitivity", "storm32", "--steps", "1", "--measure", "thp"),
                                  ("adjoint-test", "storm32")])
def test_both_doors_take_the_word_and_refuse_another(door):
    proc = subprocess.run([sys.executable, "-m", "woof", *door, "--ad-grad-prec", "half"],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 2
    assert "--ad-grad-prec" in proc.stderr and "auto" in proc.stderr


def test_the_kernel_self_test_refuses_the_word():
    proc = subprocess.run([sys.executable, "-m", "woof", "adjoint-test", "--kernels", "--ad-grad-prec", "f32"],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 2
    assert "--ad-grad-prec belongs to a regional case" in proc.stdout


@pytest.mark.parametrize("door", [("sensitivity", "storm32", "--steps", "1", "--measure", "thp"),
                                  ("adjoint-test", "storm32")])
def test_a_bad_environment_word_is_refused_before_the_case_is_built(door):
    import os
    proc = subprocess.run([sys.executable, "-m", "woof", *door], capture_output=True, text=True, timeout=300,
                          env={**os.environ, precision.ENV: "half"})
    assert proc.returncode == 2
    assert "WOOF_AD_GRAD_PREC='half'" in proc.stdout and "Traceback" not in proc.stderr
