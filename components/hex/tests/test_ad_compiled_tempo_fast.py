# SPDX-License-Identifier: Apache-2.0
"""--compiled-tempo zero-tape and --compiled-tempo-smooth (EXPERIMENTAL, opt-in, off by default;
woof.hex.ad.compiled.tempo_fast): the words, their refusals, the pinned splice of the zero-tape sedimentation reverse,
and that the default changes nothing. No GPU; the card checks are test_ad_compiled_tempo_fast_gpu.py."""
from __future__ import annotations

import argparse
import ctypes
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import woof.hex
from woof.hex import ad_doors as d
from woof.hex.ad.compiled import door as cd
from woof.hex.ad.compiled import tempo_fast as T

TREE = Path(__file__).resolve().parents[1]


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="woof hex")
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args(list(argv))


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_the_words_are_off_by_default_and_labelled_experimental(door):
    args = _parse(door, "--out", "x")
    assert args.compiled_tempo is None and args.compiled_tempo_smooth is None
    assert T.options_of(args).changes_nothing and not T.asked(args)
    T.refuse(args, door)   # nothing asked: nothing refused
    parser = argparse.ArgumentParser(prog="woof hex")
    sub = parser.add_subparsers(dest="command")
    d.add_ad_parsers(sub)
    text = " ".join(sub.choices[door].format_help().split())
    assert "--compiled-tempo {generated,zero-tape}" in text and "--compiled-tempo-smooth [Q]" in text
    assert text.count("EXPERIMENTAL, with --compiled-model regional-moist") == 2
    assert "SMOOTHED TEMPO" in text and "not TEMPO's" in text


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
@pytest.mark.parametrize("words", [("--compiled-tempo", "zero-tape"), ("--compiled-tempo", "generated"),
                                   ("--compiled-tempo-smooth",), ("--compiled-tempo-smooth", "1e-5")])
def test_the_window_route_refuses_each_word_by_name(door, words):
    args = _parse(door, "--out", "x", *words)
    with pytest.raises(T.TempoOptionRefusal, match="run only with --reverse compiled --compiled-model regional-moist"):
        T.refuse(args, door)
    with pytest.raises(cd.CompiledRefusal, match="Nothing ran"):
        cd.refuse(args, door)


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_the_dry_dycore_step_refuses_the_words_it_has_no_tempo_for(tmp_path, door, monkeypatch):
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    monkeypatch.setattr(cd, "_grid_cells", lambda grid: 40962)
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    base = ["--out", str(tmp_path / "o"), "--reverse", "compiled", "--dycore-only", "--grid", str(grid),
            "--init", str(init)]
    cd.refuse(_parse(door, *base), door)   # the dry step itself is admitted as before
    for words in (("--compiled-tempo", "zero-tape"), ("--compiled-tempo-smooth",)):
        with pytest.raises(cd.CompiledRefusal, match="the dry dynamical core step .* runs no TEMPO"):
            cd.refuse(_parse(door, *base, *words), door)


def test_on_the_regional_moist_model_the_words_are_read_and_a_bad_scale_is_refused():
    ok = SimpleNamespace(reverse="compiled", compiled_model="regional-moist", compiled_tempo="zero-tape",
                         compiled_tempo_smooth=5e-6)
    T.refuse(ok, "adjoint-test")
    opts = T.options_of(ok)
    assert opts == T.CompiledTempoOptions("zero-tape", 5e-6) and not opts.changes_nothing
    rec = opts.receipt()
    assert rec["compiled_tempo_experimental"] and "not TEMPO" in rec["compiled_tempo_gradient_of"]
    for q in (0.0, -1e-6, math.nan, math.inf):
        bad = SimpleNamespace(**{**vars(ok), "compiled_tempo_smooth": q})
        with pytest.raises(T.TempoOptionRefusal, match="positive amount in kg/kg"):
            T.refuse(bad, "sensitivity")


def test_smooth_alone_takes_the_default_scale():
    args = _parse("adjoint-test", "--out", "x", "--compiled-tempo-smooth")
    assert args.compiled_tempo_smooth == T.SMOOTH_DEFAULT_Q == 5e-6
    assert T.options_of(args).reverse == "generated"
    assert T.smooth_scales(5e-6) == {"qc": 5e-6, "qr": 5e-6, "qi": 1e-5, "qs": 5e-6, "qg": 5e-6}
    assert T.smooth_scales(3e-5)["qi"] == 3e-5


def test_the_default_leaves_the_model_untouched():
    """With no word given the door's call changes nothing: the model keeps its own phase-two object."""
    phase2 = object()
    model = SimpleNamespace(phase2=phase2)
    rec = T.apply(model, T.CompiledTempoOptions())
    assert model.phase2 is phase2
    assert rec["compiled_tempo"] == "generated" and rec["compiled_tempo_smooth_q"] is None
    assert rec["compiled_tempo_experimental"] is False


def test_a_model_without_tempo_is_refused():
    with pytest.raises(T.TempoOptionRefusal, match="runs no TEMPO phase two"):
        T.apply(SimpleNamespace(phase2=None), T.CompiledTempoOptions("zero-tape"))


_FAKE = """
namespace ads_f {
__device__ __noinline__ void semilagrangian_sedimentation(int a) {
  if (a) { a = 1; }
}
}
__device__ __forceinline__ void rev_sl_sedi_step(int b) {
  MiniTapeCtx& M = g_mt[threadIdx.x];
  { M.reset(4); }
}
extern "C" __global__ void k1() {
  g_mt[threadIdx.x].bind(tag_buf, p_buf, av_buf, slab_ops, slab_p, slab_av, tid);
  rev_sl_sedi_step(1);
  if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
  after();
}
"""


def test_the_splice_replaces_the_pinned_reverse_and_removes_the_mini_tape():
    found = T.generated_texts(_FAKE)
    pins = {k: found[k] for k in ("forward_sl_sha256", "replaced_rev_sha256", "tape_binds", "tape_overflow_checks")}
    assert pins["tape_binds"] == 1 and pins["tape_overflow_checks"] == 1
    out = T.splice_zero_tape(_FAKE, pins)
    assert T.ZERO_TAPE_REV_SL_SEDI.strip() in out
    assert "MiniTapeCtx& M" not in out and ".bind(" not in out and ".ovf)" not in out
    assert "after();" in out and "rev_sl_sedi_step(1);" in out
    assert "void semilagrangian_sedimentation(int a)" in out   # the forward is not touched


@pytest.mark.parametrize("change", ["forward", "reverse", "binds"])
def test_any_other_generated_text_is_refused_by_name(change):
    found = T.generated_texts(_FAKE)
    pins = {k: found[k] for k in ("forward_sl_sha256", "replaced_rev_sha256", "tape_binds", "tape_overflow_checks")}
    src = {"forward": _FAKE.replace("a = 1;", "a = 2;"), "reverse": _FAKE.replace("M.reset(4)", "M.reset(5)"),
           "binds": _FAKE + "\nvoid k2() { g_mt[threadIdx.x].bind(x); }\n"}[change]
    with pytest.raises(T.TempoOptionRefusal, match="not the text its hand reverse .* was checked against"):
        T.splice_zero_tape(src, pins)
    with pytest.raises(T.TempoOptionRefusal, match="no single rev_sl_sedi_step"):
        T.splice_zero_tape(_FAKE.replace("rev_sl_sedi_step(int b)", "other(int b)"), pins)


def test_the_pins_are_the_engines_generated_text():
    """THE BREAKAGE: an engine whose generator changed the forward sedimentation or the reverse it replaces. When the
    installed engine carries the generator, the pinned text is its text (else the option is refused there, by name)."""
    gen = pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")
    try:
        src, _ = gen.generate_fast_f32_source(check=True)
    except Exception as error:   # an engine without the TEMPO headers: the option refuses there; nothing to compare
        pytest.skip(f"the engine cannot generate the TEMPO twin here: {error}")
    found = T.generated_texts(src)
    assert {k: found[k] for k in T.PINS} == T.PINS
    out = T.splice_zero_tape(src)
    assert out.count("void rev_sl_sedi_step(") == 1 and "g_mt[threadIdx.x].bind(" not in out


def test_the_gate_derivative_is_the_derivative_of_the_gate():
    """The closed form the reverse kernel uses, d(q r^3/(1+r^3))/dq = r^3 (r^3+4)/(r^3+1)^2, against a centred
    difference, and the forms in the kernel source."""
    assert "q * (r3 / (r3 + 1.0f))" in T.SMOOTH_SOURCE and "(r3 * (r3 + 4.0f)) / (den * den)" in T.SMOOTH_SOURCE
    assert "lim * tanhf((th_phy[i] - th0[i]) / lim)" in T.SMOOTH_SOURCE
    qs = 5e-6
    for q in (1e-9, 1e-7, 2e-6, 5e-6, 1e-5, 1e-3):
        f = lambda x: x * (x / qs) ** 3 / (1.0 + (x / qs) ** 3)   # noqa: E731
        r3 = (q / qs) ** 3
        h = q * 1e-5
        assert math.isclose(r3 * (r3 + 4.0) / (r3 + 1.0) ** 2, (f(q + h) - f(q - h)) / (2 * h), rel_tol=1e-6)


def test_the_module_imports_without_a_card_and_carries_the_tempo_notice():
    text = (Path(T.__file__)).read_text(encoding="utf-8")
    assert "NCAR TEMPO v3.2.5" in text and "Apache-2.0" in text and "Juang and Hong" in text
    notices = (TREE / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    assert "src/hexcore/ad/compiled/tempo_fast.py" in notices
    for word in ("cupy", "woof"):
        assert f"\nimport {word}" not in text and f"\nfrom {word}" not in text   # imported inside functions only


def test_once_the_regional_moist_model_is_on_the_door_its_run_applies_the_words():
    """THE BREAKAGE: the two words are in the door's _READS, so a merged door whose regional moist run never calls
    tempo_fast.apply would read them and drop them without a word. Skipped until --compiled-model regional-moist
    (the regional moist model) is on the door; from then on some module of the compiled door must make that call."""
    if "regional-moist" not in getattr(cd, "MODEL_CHOICES", ()):
        pytest.skip("--compiled-model regional-moist is not on this door yet")
    pkg = Path(cd.__file__).resolve().parent
    callers = [p.name for p in pkg.glob("*.py") if p.name != "tempo_fast.py"
               and "tempo_fast.apply(" in p.read_text(encoding="utf-8")]
    assert callers, "no module of woof.hex.ad.compiled calls tempo_fast.apply(model, tempo_fast.options_of(args))"


# ---------------------------------------------------------------------------------------------------------------
# the smoothed TEMPO's numbers: the rain number floor and the ice number share (WOOF-RDA 1.2.5's), without a card.
# SMOOTH_SOURCE is built by the host compiler and NumPy stands in for CuPy, around a stand-in scheme whose rain fall
# depends on rain per drop, as TEMPO's does (its sensitivity to nr goes as 1 / nr), and whose ice and crystal number
# feed each other.
# ---------------------------------------------------------------------------------------------------------------
_SHIM = """#include <math.h>
#define __global__
struct Dim {int x;}; static Dim blockIdx{0}, blockDim{1}, threadIdx{0};
"""


@pytest.fixture()
def host_kernels(tmp_path):
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    wraps, kinds = [], {}
    for name, text in re.findall(r'extern "C" __global__ void (\w+)\(([^)]*)\)', T.SMOOTH_SOURCE):
        params = [" ".join(q.split()) for q in text.split(",")]
        names = [re.search(r"(\w+)$", q).group(1) for q in params]
        kinds[name] = ["p" if "*" in q else ("i" if " int " in f" {q} " else "f") for q in params]
        wraps.append(f'extern "C" void h_{name}(int n_, {", ".join(params)}) '
                     f'{{ for (threadIdx.x = 0; threadIdx.x < n_; ++threadIdx.x) {name}({", ".join(names)}); }}')
    assert sorted(kinds) == sorted(T.SMOOTH_KERNELS)
    lib = tmp_path / "smooth.so"
    subprocess.run([cxx, "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(lib), "-x", "c++",
                    "-"], input=_SHIM + T.SMOOTH_SOURCE + "\n".join(wraps), text=True, check=True)
    so = ctypes.CDLL(str(lib))

    def launcher(name):
        def launch(grid, block, args):
            for a, k in zip(args, kinds[name], strict=True):
                if k == "p":
                    assert a.dtype == np.float32 and a.flags.c_contiguous, name
            c = [ctypes.c_void_p(a.ctypes.data) if k == "p" else
                 (ctypes.c_int(int(a)) if k == "i" else ctypes.c_float(float(a)))
                 for a, k in zip(args, kinds[name], strict=True)]
            getattr(so, "h_" + name)(ctypes.c_int(int(args[0])), *c)
        return launch
    return {name: launcher(name) for name in kinds}


class _StandIn:
    """A phase two with TEMPO's two number dependencies, and its exact reverse: rain out = qr + 1e-4 log(nr / 1e3)
    (d/dnr = 1e-4 / nr, the fall term's form); qi and ni feed each other linearly; theta passes."""
    nz, dt, mp_tend_lim, rt, tw = 2, 20.0, 10.0, None, None

    def forward(self, theta, pressure, z, w, sp, **kw):
        self.seen = {k: np.array(v, dtype=np.float64) for k, v in sp.items()}
        n = self.seen["nr"]
        out = dict(sp, qr=(sp["qr"] + 1e-4 * np.log(n / 1e3)).astype(np.float32),
                   qi=(0.9 * self.seen["qi"] - 2e-14 * self.seen["ni"]).astype(np.float32),
                   ni=(-4.0 * self.seen["ni"] + 3e11 * self.seen["qi"]).astype(np.float32))
        return {"theta": theta, "theta0": theta, "theta_phy": theta, "species": out, "surface": None,
                "inside": np.ones_like(theta)}

    def ad(self, rec, a_theta, a, a_sfc=None):
        n = self.seen["nr"]
        return {"theta": a_theta, "species": dict(
            a, nr=(a["nr"] + a["qr"] * 1e-4 / n).astype(np.float32),
            qi=(0.9 * a["qi"].astype(np.float64) + 3e11 * a["ni"]).astype(np.float32),
            ni=(-2e-14 * a["qi"].astype(np.float64) - 4.0 * a["ni"]).astype(np.float32))}


@pytest.fixture()
def smoothed(host_kernels, monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", np)   # the module imports cupy inside its functions
    monkeypatch.setattr(T, "_smooth_kernels", lambda: host_kernels)
    return T.SmoothedTempoPhase2(_StandIn(), T.SMOOTH_DEFAULT_Q)


def _column(**given):
    n = len(next(iter(given.values())))
    sp = {k: np.zeros((1, n), np.float32) for k in ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")}
    sp["qv"] += 1e-2
    sp["nr"] += 1e3
    for k, v in given.items():
        sp[k] = np.atleast_2d(np.asarray(v, dtype=np.float32))
    return np.full((1, n), 300.0, np.float32), sp


def _step(sm, th, sp):
    return sm.forward(th, th, th, th, sp)


def test_near_dropless_trace_rain_gives_a_bounded_rain_number_reverse(smoothed):
    """THE BREAKAGE (LAST-MILE 16 Dec 2026, WOOF-RDA 1.2.5's finding): the smooth gate covered the mixing ratios only,
    and the fall term's reverse goes as 1 / nr, so trace rain with almost no drops blew the gradient up. At the point
    of a real analysis (1.2e-7 kg/kg of rain, 2.3e-6 drops per kg) the rain number's sensitivity was 1e-4 / 2.3e-6 =
    43; the floor makes it under 1e-5. The same rain with 2,000 drops per kg keeps its sensitivity."""
    th, sp = _column(qr=[1.2e-7, 1.2e-7], nr=[2.3e-6, 2.0e3])
    rec = _step(smoothed, th, sp)
    seed = {k: np.zeros_like(v) for k, v in sp.items()}
    seed["qr"] = np.ones_like(th)
    a = smoothed.ad(rec, np.zeros_like(th), seed)["species"]
    assert np.isfinite(a["qr"]).all() and np.isfinite(a["nr"]).all()
    assert abs(float(a["nr"][0, 0])) < 1e-5, a["nr"]
    assert float(a["nr"][0, 1]) == pytest.approx(1e-4 / 2.0e3, rel=1e-3)
    assert rec["nr_floor"] is not None and float(smoothed.base.seen["nr"][0, 0]) > 1e-2   # the drops TEMPO saw


def test_real_rain_keeps_its_number(smoothed):
    q = np.geomspace(1e-7, 1e-2, 400)
    fewest = q / (T.RAIN_FLOOR_DROP_MASS / 10.0)          # the fewest drops TEMPO itself keeps for this rain
    th, sp = _column(qr=q, nr=fewest)
    _step(smoothed, th, sp)
    assert np.abs(smoothed.base.seen["nr"] / sp["nr"] - 1.0).max() < 0.0051


def test_the_scheme_sees_crystals_of_their_own_mass_and_none_are_lost(smoothed):
    """THE BREAKAGE (WOOF-RDA 1.2.5, the second spike source): the gate sent 2 % of trace ice into TEMPO with all of
    its crystals, crystals 50 times too light. ni now enters in qi's shares, and the rest is added back after."""
    qi = np.geomspace(1e-7, 1e-3, 60)
    th, sp = _column(qi=qi, ni=np.full(60, 1.0e6))
    rec = _step(smoothed, th, sp)
    seen = smoothed.base.seen
    assert np.allclose(seen["qi"] / seen["ni"], sp["qi"] / sp["ni"], rtol=1e-5, atol=0.0)   # ratios of 1e-13 to 1e-9
    passed = rec["species"]["ni"] - (-4.0 * seen["ni"] + 3e11 * seen["qi"])
    assert np.allclose(seen["ni"] + passed, sp["ni"], rtol=1e-4)


def test_no_rain_no_ice_and_missing_drops_keep_their_path_and_stay_finite(smoothed):
    th, sp = _column(qr=[0.0, 0.0, -1e-9, 1e-12, 1e-4], nr=[1.0, 5.0, 5.0, 0.0, 0.0],
                     qi=[0.0, -1e-9, 0.0, 0.0, 0.0], ni=[5.0, 7.0, 0.0, 0.0, 0.0])
    rec = _step(smoothed, th, sp)
    seen = smoothed.base.seen
    assert seen["nr"][0, :3].tolist() == [1.0, 5.0, 5.0] and seen["ni"][0, :2].tolist() == [5.0, 7.0]
    back = smoothed.ad(rec, np.zeros_like(th), {k: np.ones_like(v) for k, v in sp.items()})["species"]
    assert all(np.isfinite(v).all() for v in back.values())


@pytest.mark.parametrize("name", ["qr", "nr", "qi", "ni"])
def test_the_smoothed_reverse_is_the_transpose_of_its_forward(smoothed, name):
    """The gate, the share and the floor reverses together against centred differences of the same forward."""
    rng = np.random.default_rng(3)
    m = 400
    qr = 10.0 ** rng.uniform(-7.5, -3, m)
    qi = 10.0 ** rng.uniform(-7.5, -3.5, m)
    th, sp = _column(qr=qr, nr=qr / T.RAIN_FLOOR_DROP_MASS * 10.0 ** rng.uniform(-2, 3, m), qi=qi,
                     ni=10.0 ** rng.uniform(4, 7, m))
    rec = _step(smoothed, th, sp)
    y = {k: np.zeros_like(v) for k, v in sp.items()}
    y["qr"], y["nr"] = rng.normal(size=th.shape).astype(np.float32), (rng.normal(size=th.shape) * 1e-7).astype(np.float32)
    y["qi"], y["ni"] = (rng.normal(size=th.shape) * 1e6).astype(np.float32), (rng.normal(size=th.shape) * 1e-6).astype(np.float32)
    a = smoothed.ad(rec, np.zeros_like(th), y)["species"][name].astype(np.float64)
    up, dn = (dict(sp, **{name: (sp[name] * np.float32(1 + s * 1e-3)).astype(np.float32)}) for s in (1, -1))
    fu, fd = (_step(smoothed, th, s)["species"] for s in (up, dn))
    diff = sum((fu[k].astype(np.float64) - fd[k]) * y[k] for k in ("qr", "nr", "qi", "ni"))
    got = a * (up[name].astype(np.float64) - dn[name])
    assert np.sqrt(((diff - got) ** 2).sum() / (diff ** 2).sum()) < 5e-3
