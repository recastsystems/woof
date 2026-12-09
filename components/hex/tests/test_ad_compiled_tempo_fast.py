# SPDX-License-Identifier: Apache-2.0
"""--compiled-tempo zero-tape and --compiled-tempo-smooth (EXPERIMENTAL, opt-in, off by default;
woof.hex.ad.compiled.tempo_fast): the words, their refusals, the pinned splice of the zero-tape sedimentation reverse,
and that the default changes nothing. No GPU; the card checks are test_ad_compiled_tempo_fast_gpu.py."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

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
