# SPDX-License-Identifier: Apache-2.0
"""--compiled-dycore-kernels hoisted (EXPERIMENTAL, off by default): the level-hoisted binary32 reverses of
woof.hex.ad.compiled.kernels.mpas_v841_hoisted and their primal-read table. No GPU: the word, its refusals, the
default, the shipped kernels and the table's rows against the rule registry. The card checks (the dot test against the
stock tangent, the gradient against the stock reverse, the table's poison test) are
test_ad_compiled_hoisted_gpu.py."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

import woof.hex
from woof.hex import ad_doors as d

PKG = Path(woof.hex.__file__).resolve().parent / "ad" / "compiled"


@pytest.fixture
def opened(monkeypatch):
    from woof.hex.ad.compiled import door as cd
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    monkeypatch.setattr(cd, "_grid_cells", lambda grid: 40962)
    return cd


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="woof hex")
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args(list(argv))


def _covered(tmp_path: Path, door: str, *extra: str) -> argparse.Namespace:
    grid, init = tmp_path / "g.grid.nc", tmp_path / "init.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    return _parse(door, "--out", str(tmp_path / "o"), "--reverse", "compiled", "--dycore-only",
                  "--grid", str(grid), "--init", str(init), *extra)


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_off_by_default_and_the_default_route_unchanged(tmp_path, door, opened):
    """No word: the stock reverses and the gradient type the engine chose before (None: f64)."""
    args = _covered(tmp_path, door)
    assert args.compiled_dycore_kernels is None
    assert opened.dycore_kernels_of(args) == "stock"
    assert opened.engine_grad_precision_of(args) is None
    assert d.compiled_route(args, door) is True
    args = _covered(tmp_path, door, "--compiled-dycore-kernels", "stock", "--ad-grad-prec", "f64")
    assert d.compiled_route(args, door) is True and opened.engine_grad_precision_of(args) == "f64"


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_hoisted_is_admitted_with_binary32(tmp_path, door, opened):
    for extra in ([], ["--ad-grad-prec", "f32"], ["--ad-grad-prec", "auto"]):
        args = _covered(tmp_path, door, "--compiled-dycore-kernels", "hoisted", "--reverse-precision", "f32", *extra)
        assert d.compiled_route(args, door) is True
        assert opened.dycore_kernels_of(args) == "hoisted"
    args = _covered(tmp_path, door, "--compiled-dycore-kernels", "hoisted", "--reverse-precision", "f32")
    assert opened.engine_grad_precision_of(args) == "f32"     # no --ad-grad-prec: f32 is taken


HOISTED_REFUSALS = [
    (["--compiled-dycore-kernels", "hoisted"], "needs --reverse-precision f32 (it is f64)"),
    (["--compiled-dycore-kernels", "hoisted", "--reverse-precision", "f64"], "needs --reverse-precision f32"),
    (["--compiled-dycore-kernels", "hoisted", "--reverse-precision", "f32", "--ad-grad-prec", "f64"],
     "needs a gradient type of f32"),
    (["--compiled-dycore-kernels", "hoisted", "--reverse-precision", "f32", "--cards", "0,1"],
     "runs on one card only"),
]


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
@pytest.mark.parametrize("words,said", HOISTED_REFUSALS)
def test_hoisted_refused_by_name_before_any_card(tmp_path, door, words, said, opened):
    """THE BREAKAGE: the hoisted reverses are binary32 kernels adding into binary32 gradients; with a binary64 step or
    gradient type they decline every launch, and the multi-rank reverse takes no kernel choice, so the run would be
    the stock reverse with a receipt that said hoisted."""
    with pytest.raises(d.AdDoorError) as caught:
        d.compiled_route(_covered(tmp_path, door, *words), door)
    assert said in str(caught.value) and "Nothing ran" in str(caught.value)


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_the_word_is_refused_on_the_window_route(door):
    with pytest.raises(d.AdDoorError, match="--compiled-dycore-kernels runs only with --reverse compiled"):
        d.compiled_route(_parse(door, "--out", "x", "--compiled-dycore-kernels", "hoisted"), door)
    with pytest.raises(SystemExit):
        _parse(door, "--out", "x", "--compiled-dycore-kernels", "fast")


def test_auto_picking_f64_is_refused_before_anything_is_built(tmp_path, monkeypatch, opened):
    """--ad-grad-prec auto resolves on the card; where it picks f64 the hoisted run is refused before the build."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy (tier 3 on a CPU runner)
    from woof.hex.ad.compiled import engine as E

    def boom(*a, **k):
        raise AssertionError("the dycore was built")
    monkeypatch.setattr(opened, "_build", boom)
    monkeypatch.setattr(opened, "_use_card", lambda args: 0)
    monkeypatch.setattr(E, "resolve_grad_precision", lambda word, precision="f32": "f64")
    args = _covered(tmp_path, "adjoint-test", "--compiled-dycore-kernels", "hoisted", "--reverse-precision", "f32",
                    "--ad-grad-prec", "auto")
    with pytest.raises(d.AdDoorError, match="picks f64 on this card"):
        opened.run_adjoint_test(args)


def test_the_help_labels_it_experimental_and_off():
    parser = argparse.ArgumentParser(prog="woof hex")
    sub = parser.add_subparsers(dest="command")
    d.add_ad_parsers(sub)
    for door in ("adjoint-test", "sensitivity"):
        text = " ".join(sub.choices[door].format_help().split())
        assert "--compiled-dycore-kernels {stock,hoisted}" in text
        assert "EXPERIMENTAL, off by default" in text and "not bit-repeatable" in text, door


def test_the_engine_refuses_hoisted_outside_binary32():
    """The engine refuses before it opens: nothing is registered and no card memory is taken."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy (tier 3 on a CPU runner)
    from woof.hex.ad.compiled import engine as E
    assert E.DYCORE_KERNELS == ("stock", "hoisted")
    for kw in ({"precision": "f64", "grad_precision": "f32"}, {"precision": "f32", "grad_precision": "f64"},
               {"precision": "f32", "grad_precision": "f32", "use_fast_gather": False}):
        with pytest.raises(ValueError, match="dycore_kernels 'hoisted' needs precision f32 and gradient type f32"):
            E.NativeCompiledAdjointEngine(registry={}, dycore_kernels="hoisted", **kw)
    with pytest.raises(ValueError, match="dycore_kernels 'fast'"):
        E.NativeCompiledAdjointEngine(registry={}, precision="f32", dycore_kernels="fast")


def _cu() -> str:
    return (PKG / "kernels" / "mpas_v841_hoisted_ad.cu").read_text(encoding="utf-8")


def test_the_hoisted_kernels_ship_binary32_with_no_restrict():
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy (tier 3 on a CPU runner)
    from woof.hex.ad.compiled.kernels import mpas_v841_hoisted as H
    text = _cu()
    defined = re.findall(r'extern "C" __global__ void (\w+)\(', text)
    assert sorted(defined) == sorted(H.HOISTED_KERNELS.values())
    assert len(H.HOISTED_KERNELS) == 10
    assert "theta_finish_corrected_chunk_v841_f32" not in H.HOISTED_KERNELS   # slower than its gather (refused)
    code = "\n".join(line.split("//")[0] for line in text.splitlines())
    assert "double" not in code and "__restrict__" not in text
    assert H.COMPILE_OPTIONS == ("--std=c++17", "--fmad=true")


def test_every_row_names_a_ruled_kernel_and_its_array_arguments():
    """Each kernel of both tables has a compiled rule, and each primal-read index is one of that rule's array
    arguments. THE BREAKAGE: a row for a renamed kernel or a shifted argument would keep the wrong input (or none)."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy (tier 3 on a CPU runner)
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad
    from woof.hex.ad.compiled.kernels import mpas_v841_hoisted as H
    registry = mpas_dycore_ad.load_registry()
    for kname in set(H.HOISTED_KERNELS) | set(H.PRIMAL_READ_INDICES):
        assert kname in registry, kname
    for kname, reads in H.PRIMAL_READ_INDICES.items():
        entry = registry[kname]
        args = set(entry.active_in_indices) | set(entry.active_out_indices)
        assert reads <= args, (kname, sorted(reads - args))


def test_nothing_outside_the_compiled_package_imports_the_hoisted_kernels():
    src = Path(woof.hex.__file__).resolve().parent
    users = sorted(p.relative_to(src).as_posix() for p in src.rglob("*.py")
                   if "mpas_v841_hoisted" in p.read_text(encoding="utf-8"))
    assert users == ["ad/compiled/engine.py", "ad/compiled/kernels/mpas_v841_hoisted.py"], users
