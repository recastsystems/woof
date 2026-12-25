"""Every kernel of a move is compiled as it is written, in binary64, in the process of a default forecast.

THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a default forecast turns the engine's binary32 pass (woof.fp32) on for
its whole process, a move is made in that process, and the pass rewrote the move's binary64 kernels to binary32 without a
word.  Cloud ice, snow and graupel columns came out turning back by up to 4e-7 of their mass, and a plain moving run
stopped at its first move ("positive cumulative reversal exceeds FP64 arithmetic allowance").

No card and no CuPy: a stand-in takes what each module asks CuPy to compile."""
import ast
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import woof.hex

ROOT = Path(woof.hex.__file__).parent
COMPILES = ("RawKernel", "RawModule")
FLOAT32, FLOAT64 = np.dtype("float32").str, np.dtype("float64").str
#: module -> its kernel makers with the arguments a move gives them.
MAKERS = {
    "moving_vertical_cuda": [("_kernel",), ("_interface_kernel",), ("_layer_kernel",), ("_rate_kernels",),
                             ("_profile_kernels",)],
    "moving_momentum_cuda": [("_kernels",)],
    "moving_balance_cuda": [("_kernel", 55), ("_budget_dot_kernel",), ("_pb_kernel",)],
    "moving_math_cuda": [("kernels",)],
    "moving_velocity_cuda": [("_kernel", FLOAT32), ("_kernel", FLOAT64)],
    "moving_saturation_cuda": [("_kernel",), ("_adjust_kernel",)],
    "moving_surface_cuda": [("_kernel",)],
    "moving_horizontal_cuda": [("_kernel",)],
    "moving_advection_cuda": [("_kernel", FLOAT32, 15), ("_kernel", FLOAT64, 15)],
    "moving_pool_projection_cuda": [("_kernel",)],
    "mpasphys.moving_rates_batch_v842": [("_pack_kernel", 4), ("_pack_kernel", 8)],
    "csr_product": [("_kernel",)],
}


class StandIn(ModuleType):
    """``cupy`` as a kernel maker sees it: it keeps the text and the options and compiles nothing."""

    def __init__(self):
        super().__init__("cupy")
        self.units = []
        self.cuda = SimpleNamespace(Device=lambda: SimpleNamespace(id=0))

    def _keep(self, code, options):
        caller = sys._getframe(2)
        self.units.append((Path(caller.f_code.co_filename).name, caller.f_lineno, code, tuple(options)))
        return SimpleNamespace(get_function=lambda name: name)

    def RawKernel(self, code, name, options=(), **_):
        return self._keep(code, options)

    def RawModule(self, code, options=(), **_):
        return self._keep(code, options)


@pytest.fixture
def units(monkeypatch):
    cupy = StandIn()
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    for name, makers in MAKERS.items():
        module = importlib.import_module("woof.hex." + name)
        if name == "csr_product":
            monkeypatch.setattr(module, "_kernels", {})
        for maker, *arguments in makers:
            make = getattr(module, maker)
            make = getattr(make, "__wrapped__", make)         # never the process's own compiled kernels
            make(*([cupy] if name == "csr_product" else arguments))
    return cupy.units


def _compile_points():
    """(file, first line, last line) of every compile in a module that runs at a move."""
    files = [*ROOT.glob("moving_*.py"), *ROOT.glob("mpasphys/moving_*.py"), ROOT / "csr_product.py"]
    for path in sorted(files):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in COMPILES:
                yield path.name, node.lineno, node.end_lineno


def test_this_file_reaches_every_compile_of_a_move(units):
    reached = {(name, line) for name, line, _, _ in units}
    missed = [(name, first) for name, first, last in _compile_points()
              if not any(name == at and first <= line <= last for at, line in reached)]
    assert not missed, f"add their makers to MAKERS: {missed}"


def test_a_default_run_compiles_every_unit_of_a_move_as_written(units, monkeypatch):
    fp32 = pytest.importorskip("woof.fp32")
    from woof import fp32_source
    monkeypatch.setattr(fp32, "active", lambda: True)                       # a default forecast's process
    monkeypatch.setenv("WOOF_BINARY32", "all")        # gpuwm 3.0.20 rewrites the units it names; here every one it could
    rewritten = [(name, line) for name, line, text, options in units if fp32.source_for(text, options) != text]
    assert not rewritten
    # The pass does take the same texts without the mark: this test would see one that lost it.
    wide = [text for _, _, text, _ in units if "double" in text]
    assert len(wide) >= 20 and any(fp32_source.MARKER in fp32.source_for(text, ("--fmad=false",)) for text in wide)


def test_fast_numerics_leaves_the_multiply_adds_of_a_move_separate(units, monkeypatch):
    engine = pytest.importorskip("woof.numerics")
    from woof.hex import numerics
    monkeypatch.setattr(engine, "mode", lambda: "fast")
    for name, line, text, options in units:
        if "double" in text:
            assert "--fmad=false" in engine.effective_options(options), (name, line)
            assert "--fmad=false" in numerics.options(options, numerics="fast"), (name, line)
