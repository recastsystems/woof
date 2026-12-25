"""The lateral-boundary kernels of the 3.0.12 nest and relaxation speed-ups, composed beside ``lbc_state``.

One unit, ``lbc_nest``: the ordinary ``lbc_state`` unit's source, then

- ``state_specified_relaxation_one_pass``: ``state_specified_relaxation`` rewritten
  (:func:`one_pass_source`) to form the held relaxation and apply it in one pass, writing what a
  held call into a zeroed buffer followed by an apply call writes (the specified rows
  ``specified + 0``, the relaxed frame ``tend + held``);
- ``kernels/lbc_nest.cu``: the resident FORCE's parent ring coupling and the inflow seeding's
  one-launch increment.

It is composed and compiled HERE, not in ``kernels/lbc_state.cu`` or the shared kernel loader: the
WRF 4.7.1 small-step oracle and the frozen-module pins seal those bytes, and these kernels run only
outside strict numerics (the callers keep the ordinary forms there).  It compiles through the loader's
direct NVRTC helper with the options the ordinary unit's RawModule route ends with
(``-std=c++17 -ftz=true``), as ``woof.core.dycore_fast``'s composed units do, so the shared helpers
and the rewritten kernel's arithmetic compile as the ordinary unit's.
"""
from __future__ import annotations

import threading
from pathlib import Path

UNIT = "lbc_nest"
#: Effective compile options of the composed unit (see the module docstring).
OPTIONS = ("-std=c++17", "-ftz=true")

_KDIR = Path(__file__).resolve().parent / "kernels"
_MODULES = {}
_LOCK = threading.Lock()

_KERNEL_HEAD = 'extern "C" __global__\nvoid state_specified_relaxation('
_ONE_PASS_EDITS = (
    # The held call starts from the zeroed buffer; here from zero.
    ("    real result = field_tend[idx];\n",
     "    real result = 0.0f;\n"),
    # Specified rows: the apply call writes specified + held, the held word being +0.
    ("        result = clear_specified ? 0.0f : specified;\n",
     "        field_tend[idx] = __fadd_rn(specified, 0.0f);\n        return;\n"),
    # Every other frame cell: the apply call writes tend + held.
    ("    if (add_held) result = __fadd_rn(result, held[idx]);\n    field_tend[idx] = result;\n",
     "    field_tend[idx] = __fadd_rn(field_tend[idx], result);\n"),
)


def one_pass_source(lbc_state_source: str) -> str:
    """``state_specified_relaxation_one_pass``: the ordinary kernel with the three edits above.

    Same parameters (``held``, ``clear_specified`` and ``add_held`` are not read).  Raises when an
    anchor moved, so a changed ordinary kernel cannot leave a stale one-pass form.
    """
    start = lbc_state_source.index(_KERNEL_HEAD)
    brace = lbc_state_source.index("{", start)
    depth, i = 0, brace
    while True:
        ch = lbc_state_source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    kernel = lbc_state_source[start:i + 1]
    for anchor, replacement in _ONE_PASS_EDITS:
        if kernel.count(anchor) != 1:
            raise RuntimeError(
                f"state_specified_relaxation moved: expected one {anchor.strip()!r}, "
                f"found {kernel.count(anchor)}")
        kernel = kernel.replace(anchor, replacement)
    kernel = kernel.replace("void state_specified_relaxation(",
                            "void state_specified_relaxation_one_pass(", 1)
    return ("\n// The one-pass held relaxation (gpuwm/core/lbc_nest_units.py:one_pass_source).\n"
            + kernel + "\n")


def unit_source() -> str:
    """The exact source of the composed unit."""
    from woof.core.kernels import module_source
    base = module_source("lbc_state")
    return (base + one_pass_source(base) + "\n"
            + (_KDIR / "lbc_nest.cu").read_text(encoding="utf-8"))


def get_kernel(func: str):
    """``func`` from the composed unit, compiled once per card."""
    import cupy as cp
    from woof import numerics
    # Keyed on the numerics mode too: the compile hook drops no-contraction
    # options in fast mode, so a module is one mode's.
    key = (int(cp.cuda.Device().id), numerics.mode())
    module = _MODULES.get(key)
    if module is None:
        with _LOCK:
            module = _MODULES.get(key)
            if module is None:
                from woof.core.kernels import _load_module_preserving_subnormals
                module = _load_module_preserving_subnormals(UNIT, unit_source(), OPTIONS)
                _MODULES[key] = module
    from woof.core import launch_observer
    return launch_observer.observed(module.get_function(func), f"woof.core.lbc_nest_units:{UNIT}", func)
