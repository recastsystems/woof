# SPDX-License-Identifier: Apache-2.0
"""The arithmetic of the regional adjoint: double (the default) or single (experimental, opt-in).

The forecast that is recorded is the engine's own single-precision forward
whatever is chosen here.  ``precision`` sets the arithmetic of the derivative:
every tangent-linear and adjoint kernel, the gradient buffers the recorder
keeps, and the seams' array operations.

``"f64"`` (the default)
    Double precision, as every release before 3.0.16 ran it.  The kernel
    sources and the gradients are the same bytes with or without this module.
``"f32"``
    Single precision.  Each hand-written kernel is compiled from the same
    source with every ``double`` turned into ``float`` and every literal into a
    single-precision one (:func:`single_source`; ``#ifdef AD_SINGLE`` marks the
    few places where the same derivative is written without a cancellation
    single precision cannot carry); each generated kernel is compiled with
    ``AD_REAL=float``.  Gradient buffers are single precision, so they take
    half the card memory.  A kernel named in :data:`DOUBLE_ONLY`
    keeps its double-precision build, and its gradients are converted at its
    edge: the table says why for each.
``"auto"``
    ``"f32"`` on a card whose double-precision rate is 1/16 of its
    single-precision rate or less (the GeForce and RTX PRO cards: 1/32 or 1/64),
    ``"f64"`` on any other (the data-centre cards with a 1/2 rate).

``Adjoint(state, cfg, precision="f32")``, ``sensitivity(..., precision="f32")``,
``woof sensitivity CASE --ad-grad-prec f32``, ``woof adjoint-test CASE
--ad-grad-prec f32``; with no choice given, ``WOOF_AD_GRAD_PREC`` is read, then
``"f64"``.  Documentation: docs/adjoint.md, "Single-precision derivative".
"""
from __future__ import annotations

import contextlib
import os
import re

import numpy as np

__all__ = ["CHOICES", "DOUBLE_ONLY", "ENV", "LOW_DOUBLE_RATE", "W", "current", "resolve", "single_source",
           "unit_source", "use", "uses_double"]

#: what ``precision=`` and ``--ad-grad-prec`` take
CHOICES = ("auto", "f32", "f64")
#: read when no choice is given
ENV = "WOOF_AD_GRAD_PREC"
#: ``auto`` takes single precision when the card's single rate is at least this many times its double rate
LOW_DOUBLE_RATE = 16

#: Kernels whose derivative stays in double precision under ``"f32"``: kernel -> why (measured).
DOUBLE_ONLY: dict[str, str] = {
    "thompson_final_phase_cleanup_with_columns":
        "where a species sits at its smallest allowed mass (1e-12 kg/kg) the derivative is the small remainder of terms "
        "many orders larger: in single precision such a cell read +512 where the derivative is -131 (one launch of a "
        "3 km storm, white cotangents), and the double launch costs a fraction of a millisecond",
}

_DTYPES = {"f32": np.dtype(np.float32), "f64": np.dtype(np.float64)}
_CTYPES = {"f32": "float", "f64": "double"}
_FORCE = ["f64"]


def current() -> str:
    """The arithmetic in force for the handler running now: ``"f32"`` or ``"f64"``."""
    return _FORCE[0]


@contextlib.contextmanager
def use(name: str):
    """Run the body in ``name`` (``"f32"`` or ``"f64"``); the arithmetic before it comes back after."""
    if name not in _DTYPES:
        raise ValueError(f"precision must be f32 or f64 here, not {name!r}")
    prev = _FORCE[0]
    _FORCE[0] = name
    try:
        yield W
    finally:
        _FORCE[0] = prev


#: Defined in the single build of a hand-written unit only: where the double form of a derivative subtracts terms
#: that cancel, ``#ifdef AD_SINGLE`` holds the same derivative with the cancellation done on paper.
SINGLE_OPTIONS = ("-DAD_SINGLE=1",)
#: The tape header's options for a unit built with ``AD_REAL=float``: its all-single forms; the table that finds the
#: last store to an output word at once, where the double build walks the list of stores (the boundary layer writes
#: some 400 a column); and the tape's pushes as calls.  The tape keeps the double build's layout.  Measured on the
#: boundary layer's adjoint (48 x 48 x 50, one RTX 5070 Ti): double 408 ms, the all-single forms alone 288, with the
#: table and the calls 170; the header's four-plane layout (``AD_TAPE_SOA``) was three times slower than the 288.
AD_SINGLE_OPTIONS = ("-DAD_PURE_FP32=1", "-DAD_FAST_STORE_TABLE=1", "-DAD_NOINLINE_PUSH=1")
#: Text put before such a unit.  The header's all-single digamma names a trait the header declares 690 lines
#: further down; declared here first, the header compiles and stays the bytes its other users pin.
AD_SINGLE_PREAMBLE = "namespace ad { template <typename T> struct ad_wide_scalar; }\n"


class _Working:
    """The arithmetic in force, read at each use (``W.dtype``, ``W.scalar(x)``, ``W.ctype``)."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return _FORCE[0]

    @property
    def dtype(self) -> np.dtype:
        return _DTYPES[_FORCE[0]]

    @property
    def ctype(self) -> str:
        """``float`` or ``double``: the C type of a kernel built for this arithmetic."""
        return _CTYPES[_FORCE[0]]

    @property
    def itemsize(self) -> int:
        return _DTYPES[_FORCE[0]].itemsize

    @property
    def node_bytes(self) -> int:
        """Bytes of one ``ad::RevNode`` of the tape header (woof/ad/headers/ad_dual_rev.cuh)."""
        return 16 if _FORCE[0] == "f32" else 24

    @property
    def suffix(self) -> str:
        """Appended to a compiled module's record name: nothing in double, so those names do not move."""
        return "" if _FORCE[0] == "f64" else ":f32"

    @property
    def ad_options(self) -> tuple[str, ...]:
        """What a generated unit's options add: nothing in double, :data:`AD_SINGLE_OPTIONS` in single."""
        return () if _FORCE[0] == "f64" else AD_SINGLE_OPTIONS

    def scalar(self, value):
        """``value`` as a launch scalar of this arithmetic."""
        return _DTYPES[_FORCE[0]].type(value)


W = _Working()


def uses_double(kernel: str) -> bool:
    """Whether ``kernel``'s derivative stays in double precision when ``"f32"`` is asked for."""
    return kernel in DOUBLE_ONLY


def single_to_double_rate() -> int:
    """How many times faster this card is in single than in double precision (its own device attribute)."""
    import cupy as cp
    rt = cp.cuda.runtime
    return int(rt.deviceGetAttribute(rt.cudaDevAttrSingleToDoublePrecisionPerfRatio, int(rt.getDevice())))


def resolve(choice: str | None = None, *, rate: int | None = None) -> str:
    """``"f32"`` or ``"f64"`` for ``choice`` (None: ``WOOF_AD_GRAD_PREC``, then ``"f64"``).

    ``rate`` is the card's single-to-double rate, asked of the card only for ``"auto"``.
    """
    word = (os.environ.get(ENV, "") if choice is None else str(choice)).strip().lower() or "f64"
    if word not in CHOICES:
        where = f"{ENV}=" if choice is None else "precision "
        raise ValueError(f"{where}{word!r}: it is one of {', '.join(CHOICES)}")
    if word != "auto":
        return word
    return "f32" if (single_to_double_rate() if rate is None else int(rate)) >= LOW_DOUBLE_RATE else "f64"


# -- the single-precision build of a double-precision CUDA source -------------------------------------

#: Put directly before a ``double`` or a literal that stays double in the single-precision build: an
#: array the forward itself holds in double precision.
KEEP = "/*f64*/"

_TOKEN = re.compile(r"""
    (?P<keep>/\*f64\*/)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
  | (?P<hexfloat>0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)[pP][-+]?\d+[fFlL]?)
  | (?P<hexint>0[xX][0-9a-fA-F]+[uUlL]*)
  | (?P<float>(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?[fFlL]?|\d+[eE][-+]?\d+[fFlL]?)
  | (?P<word>[A-Za-z_]\w*)
  | (?P<int>\d\w*)
  | (?P<other>.)
""", re.S | re.X)

_FLT_MAX = float(np.finfo(np.float32).max)
_FLT_MIN = float(np.finfo(np.float32).tiny)


def single_source(source: str, *, literals: dict[str, str] | None = None, name: str = "source") -> str:
    """``source`` with every ``double`` a ``float`` and every floating literal a single-precision one.

    A comment, a string and a token after ``/*f64*/`` are left alone.  A
    literal no normal single-precision number holds (``1.e-300``) is refused,
    naming it, unless ``literals`` gives its single-precision replacement:
    rounding it to zero or infinity would change what the kernel tests.
    """
    literals = literals or {}
    out, keep = [], False
    for m in _TOKEN.finditer(source):
        kind, text = m.lastgroup, m.group()
        if kind == "keep":
            keep = True
            out.append(text)
            continue
        if kind == "word" and text == "double":
            out.append(text if keep else "float")
        elif kind in ("float", "hexfloat") and text[-1] not in "fFlL" and not keep:
            if text in literals:
                out.append(literals[text])
            else:
                value = abs(float.fromhex(text) if kind == "hexfloat" else float(text))
                with np.errstate(over="ignore"):
                    single = float(np.float32(value))       # 1.17549435e-38 is the smallest normal number
                if value != 0.0 and not _FLT_MIN <= single <= _FLT_MAX:
                    raise ValueError(f"{name}: the literal {text} has no single-precision value; name its "
                                     "replacement, or keep it double with " + KEEP)
                out.append(text + "f")
        else:
            out.append(text)
        if kind != "other" or not text.isspace():
            keep = False
    return "".join(out)


def unit_source(source: str, *, literals: dict[str, str] | None = None, name: str = "source") -> str:
    """The text to compile for the arithmetic in force: ``source`` itself in double, :func:`single_source` in single."""
    return source if _FORCE[0] == "f64" else single_source(source, literals=literals, name=name)


def load_unit(cache: dict, key, source: str, options, record: str, *, literals: dict[str, str] | None = None,
              backend: str = "nvrtc"):
    """The compiled module of a double-precision CUDA source in the arithmetic in force (one per arithmetic).

    ``record`` is the module's name in the kernel manifest, where a
    single-precision build is listed under the same name with ``:f32`` after it.
    """
    mod = cache.get((key, _FORCE[0]))
    if mod is None:
        import cupy as cp
        from woof.certify.kernel_manifest import record_module
        src = unit_source(source, literals=literals, name=record)
        options = tuple(options) + (() if _FORCE[0] == "f64" else SINGLE_OPTIONS)
        mod = cp.RawModule(code=src, options=options, backend=backend)
        mod.compile()
        record_module(record + W.suffix, source=src, options=options, module=mod)
        cache[(key, _FORCE[0])] = mod
    return mod
