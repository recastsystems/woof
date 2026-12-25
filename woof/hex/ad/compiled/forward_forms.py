# SPDX-License-Identifier: Apache-2.0
"""Which forward kernels the compiled reverse meets, and in what form, on hex 0.7.0's default dry step.

The compiled reverse has one rule per kernel of the dry v841 step as it stood before the 0.7.0 speed fold. The fold
changed the default step's launches without changing a word of its output:

- two kernels became re-tilings of a ruled kernel: the same arguments, then a trailing launch word, and the same
  operations on every output word (``KERNEL_ALIASES``). The canonical kernel's rules are theirs: the tangent rules
  loop over their own index space (``TRANSPORT_ELEMENT_LOOP``, or one thread per edge under a bound), and the gather
  reverses choose their own launch.
- two kernels fuse several ruled kernels into one (``acoustic_damp_and_ru_chunk_v841``: the divergence damping of
  substep s-1 inside substep s's momentum update; ``acoustic_column_solve_fused_v841``: the column solve in one
  kernel). The forward's own switches give the separate kernels again (``UNFUSED_FORWARD_WORDS``), and the compiled
  route sets them while it observes a step (``unfused_forward``) and puts back what was there when it leaves.

THE BREAKAGE THIS PREVENTS: merged onto 0.7.0 without these, the observed step launched four kernels with no rule;
their tangents were never set, the gradient was wrong and the door read FAIL with them listed as kernels without a
compiled rule. No forward source, default or output word changes here: the forecast never enters ``unfused_forward``.
"""
from __future__ import annotations

import contextlib
import os
import threading
from typing import Iterator

#: forward kernel -> (the ruled kernel it re-tiles, how many of its leading arguments are that kernel's arguments)
KERNEL_ALIASES: dict[str, tuple[str, int]] = {
    # one thread per (interface, cell), the tracers looped inside; transport_vertical_flux loops tracer, interface, cell
    "transport_vertical_flux_hoist": ("transport_vertical_flux", 9),
    # eight levels a thread (trailing lpt); acoustic_ru_v841 runs a whole column a thread
    "acoustic_ru_chunk_v841": ("acoustic_ru_v841", 19),
}

#: the forward's switches back to the separate kernels (woof.hex.cuda_driver, woof.hex.cuda_acoustic_v841): "0" gives
#: the kernels the fused ones replace, with the same output words
UNFUSED_FORWARD_WORDS: dict[str, str] = {
    "WOOF_HEX_FUSED_DAMP_RU": "0",
    "WOOF_HEX_FUSED_COL_SOLVE": "0",
    # the scalar transport computes one of the species that are zero everywhere and copies its result to the others.
    # THE BREAKAGE THIS PREVENTS: that copy has no rule, so every such species but the first lost the derivative of
    # its transport (a start with no cloud, rain, ice, snow or graupel); "0" transports each species, same output words
    "WOOF_HEX_TRANSPORT_ZERO_REUSE": "0",
    # the transport's launch size is held. THE BREAKAGE THIS PREVENTS: with every species transported the pass has a new
    # width, the forward tries five sizes three times each on it, and the 30 trial launches were stored on the tape
    "WOOF_HEX_HOIST_LPT": "8",
}

_LOCK = threading.Lock()
_DEPTH = 0
_SAVED: dict[str, str | None] = {}


def canonical_kernel(kname: str) -> str:
    """The ruled kernel whose rules ``kname`` takes (itself when it is not a re-tiling)."""
    alias = KERNEL_ALIASES.get(kname)
    return alias[0] if alias is not None else kname


@contextlib.contextmanager
def unfused_forward() -> Iterator[None]:
    """Inside the block the dry step launches its separate kernels; on leaving the last open block (ranks observed
    from several threads each open one) the process environment holds again exactly what it held before."""
    global _DEPTH, _SAVED
    with _LOCK:
        if _DEPTH == 0:
            _SAVED = {word: os.environ.get(word) for word in UNFUSED_FORWARD_WORDS}
            os.environ.update(UNFUSED_FORWARD_WORDS)
        _DEPTH += 1
    try:
        yield
    finally:
        with _LOCK:
            _DEPTH -= 1
            if _DEPTH == 0:
                for word, value in _SAVED.items():
                    if value is None:
                        os.environ.pop(word, None)
                    else:
                        os.environ[word] = value
                _SAVED = {}
