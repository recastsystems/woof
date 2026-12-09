# SPDX-License-Identifier: Apache-2.0
"""The compiled reverse's experimental options together on --compiled-model regional-moist (all off by default):
--compiled-dycore-kernels hoisted reaches the regional model's step engine, and --compiled-tempo /
--compiled-tempo-smooth reach its TEMPO. No card; the card checks are test_ad_compiled_regional_options_gpu.py."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pytest

from woof.hex import ad_doors as d

PKG = Path(d.__file__).resolve().parent / "ad" / "compiled"


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="woof hex")
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args(list(argv))


def _mesh(path: Path) -> Path:
    """A tiny limited-area MPAS-like file: 4 cells, a lateral-boundary zone on the last two."""
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(str(path), "w") as ds:
        ds.createDimension("nCells", 4)
        ds.createDimension("maxEdges", 3)
        ds.createDimension("nEdges", 5)
        ds.createDimension("nVertLevels", 2)
        coc = ds.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))
        coc[:] = np.array([[2, 3, 4], [1, 3, 4], [1, 2, 4], [1, 2, 3]])
        ne = ds.createVariable("nEdgesOnCell", "i4", ("nCells",))
        ne[:] = 3
        dc = ds.createVariable("dcEdge", "f8", ("nEdges",))
        dc[:] = 3000.0
        ds.sphere_radius = 6371229.0
        bm = ds.createVariable("bdyMaskCell", "i4", ("nCells",))
        bm[:] = np.array([0, 0, 1, 7])
    return path


@pytest.fixture
def regional(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    grid, init = _mesh(tmp_path / "r.grid.nc"), _mesh(tmp_path / "init.nc")

    def make(door: str, *extra: str) -> argparse.Namespace:
        return _parse(door, "--out", str(tmp_path / "o"), "--reverse", "compiled", "--compiled-model",
                      "regional-moist", "--grid", str(grid), "--init", str(init), *extra)
    return make


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_every_option_together_is_admitted_on_the_regional_model(door, regional):
    from woof.hex.ad.compiled import door as cd
    from woof.hex.ad.compiled import regional_moist_door as rd
    args = regional(door, "--compiled-dycore-kernels", "hoisted", "--compiled-tempo", "zero-tape",
                    "--compiled-tempo-smooth", "--inner-physics", "simplified")
    assert d.compiled_route(args, door) is True
    assert cd.dycore_kernels_of(args) == "hoisted" and rd.grad_precision_of(args) == "f32"


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_hoisted_with_a_binary64_gradient_is_refused_by_name_before_anything_is_built(door, regional, monkeypatch):
    """THE BREAKAGE: the step engine takes the hoisted reverses only with binary32 gradients; without this refusal
    the door ran the whole forward window and then stopped in the first reverse."""
    from woof.hex.ad.compiled import regional_moist_door as rd

    def boom(*a, **k):
        raise AssertionError("the model was built")
    monkeypatch.setattr(rd, "_build", boom)
    args = regional(door, "--compiled-dycore-kernels", "hoisted", "--ad-grad-prec", "f64")
    with pytest.raises(d.AdDoorError, match="hoisted needs a gradient type of f32") as caught:
        d.compiled_route(args, door)
    assert "Nothing ran" in str(caught.value)
    with pytest.raises(d.AdDoorError, match="hoisted needs a gradient type of f32"):
        (d.run_adjoint_test if door == "adjoint-test" else d.run_sensitivity)(args)
    # the default kernels with a binary64 gradient stay admitted, as before
    assert d.compiled_route(regional(door, "--ad-grad-prec", "f64"), door) is True


def test_the_regional_model_hands_the_kernels_word_to_its_step_engine():
    """THE BREAKAGE: the word is in the door's _READS, so a regional model that did not hand it to its step engine
    would run the stock reverse while the receipt said hoisted."""
    pytest.importorskip("cupy")   # the model module imports CuPy (no card is used)
    from woof.hex.ad.compiled.regional import RegionalMoistCompiledModel
    import inspect
    assert inspect.signature(RegionalMoistCompiledModel.__init__).parameters["dycore_kernels"].default == "stock"
    tree = ast.parse((PKG / "regional.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "CardTapeStepEngine"]
    assert calls and all(any(k.arg == "dycore_kernels" for k in c.keywords) for c in calls)


def test_the_step_engine_makes_the_three_hoisted_calls():
    """CardTapeStepEngine overrides the host-offload recording; without these three calls --compiled-dycore-kernels
    hoisted would build its kernels and never dispatch them on the regional model."""
    text = (PKG / "card_tape.py").read_text(encoding="utf-8")
    for call in ("self._primal_reads(kname)", "self._pruned_input(a, tk)", "self._poisoned_array(sa)",
                 "self._hoisted_bwd(kname, rev_args, cots, t_k0)"):
        assert call in text, call
    assert text.index("self._hoisted_bwd(") < text.index("fast_gather.dispatch_fast_gather_bwd(")


def test_the_door_builds_the_model_with_both_options():
    text = (PKG / "regional_moist_door.py").read_text(encoding="utf-8")
    assert "tempo_fast.apply(model, tempo_fast.options_of(args))" in text
    assert '"dycore_kernels": kernels' in text


def test_close_gives_a_zero_tape_phase_two_its_memory_back(monkeypatch):
    """The zero-tape phase two keeps its scratch between steps (its release() is a no-op by design); the model's
    close() calls its close(), and a generated phase two with no close() is released as before."""
    from types import SimpleNamespace
    pytest.importorskip("cupy")   # the model module imports CuPy (no card is used)
    from woof.hex.ad.compiled import regional as R
    pool = SimpleNamespace(free_all_blocks=lambda: None)
    monkeypatch.setattr(R, "cp", SimpleNamespace(get_default_memory_pool=lambda: pool))
    said = []

    class WithClose:
        def release(self):
            said.append("release")

        def close(self):
            said.append("close")

    class Generated:
        def release(self):
            said.append("release")
    for phase2, want in ((WithClose(), ["close"]), (Generated(), ["release"])):
        said.clear()
        model = SimpleNamespace(_engine=None, phase2=phase2, _ring_pre=[], _ring_mid=[], _ring_rates=[],
                                _ring_steps=0)
        R.RegionalMoistCompiledModel.close(model)
        assert said == want
