"""Small elementwise steps of a model step, several arrays to a launch (kernels/joined_planes.cu).

A step of the HRRR physics issued about 1,100 launches, some 450 of them CuPy calls on one two-dimensional array or one
edge strip each.  On a domain of up to about 50,000 columns the host's launches, not the card, set the time of a step.
Each function here does what a run of such calls did, word for word, in one launch, and returns True; it returns False,
having done nothing, when the arrays are not plain contiguous binary32 ones, under ``GPUWM_WRF_EXACT=1``, and while a
launch observer (the adjoint's) is attached, and the caller then makes the calls one by one.
"""
from __future__ import annotations

try:  # woof.core.physics imports this module, and the card sizing of `woof domain`
    # imports physics (the YSU reuse plan) on hosts with no CuPy; only a launch needs it.
    import cupy as cp
except Exception:  # pragma: no cover - CPU-only host
    cp = None
import numpy as np

from woof.core import launch_observer
from woof.wrf_exact import ENABLED as WRF_EXACT

#: kernels/joined_planes.cu's JOIN_MAX.
MOST = 48

_BLOCK = 256
_LIST = np.dtype(("V", 8 * MOST))
_RULES = np.dtype(("V", 4 * MOST))


def allowed() -> bool:
    return not WRF_EXACT and launch_observer.OBSERVER is None


def _plain(array, size=None) -> bool:
    return (isinstance(array, cp.ndarray) and array.dtype == np.float32 and array.flags.c_contiguous
            and (size is None or array.size == size))


def _kernel(name: str):
    from woof.core.kernels import get_kernel
    return get_kernel("joined_planes", name)


def _list(arrays):
    words = np.zeros(MOST, dtype=np.uint64)
    words[:len(arrays)] = [array.data.ptr for array in arrays]
    return words.view(_LIST)


def _lists(*columns):
    """The columns as kernel lists, their count and size, or None when one of their arrays is not plain."""
    if not columns[0] or len(columns[0]) > MOST or not allowed():
        return None
    size = columns[0][0].size
    if not all(_plain(array, size) for column in columns for array in column):
        return None
    return [_list(column) for column in columns], np.int32(len(columns[0])), np.int32(size)


def _grid(size, count):
    return ((int(size) + _BLOCK - 1) // _BLOCK, int(count))


def copy(targets, sources) -> bool:
    """``target[...] = source`` for each pair."""
    found = _lists(targets, sources)
    if found is None:
        return False
    lists, count, size = found
    _kernel("joined_copy")(_grid(size, count), (_BLOCK,), (*lists, count, size))
    return True


def blend(targets, others, share, where) -> bool:
    """``target[...] = where(where, target * share + (1 - share) * other, target)`` for each pair."""
    found = _lists(targets, others)
    if found is None:
        return False
    lists, count, size = found
    if not (_plain(share, int(size)) and where.dtype == np.bool_ and where.flags.c_contiguous
            and where.size == int(size)):
        return False
    _kernel("joined_blend")(_grid(size, count), (_BLOCK,), (*lists, share, where, count, size))
    return True


def accumulate(targets, sources, dt) -> bool:
    """``target += source * dt`` for each pair."""
    found = _lists(targets, sources)
    if found is None:
        return False
    lists, count, size = found
    _kernel("joined_accumulate")(_grid(size, count), (_BLOCK,), (*lists, np.float32(dt), count, size))
    return True


def zero_out(fields, rules, least, skip) -> bool:
    """microphysics_zero_out's ring and interior rules on each field (rules: kernels/joined_planes.cu)."""
    found = _lists(fields)
    if found is None or any(field.shape != fields[0].shape for field in fields):
        return False
    (volumes,), count, size = found
    words = np.zeros(MOST, dtype=np.int32)
    words[:len(rules)] = rules
    nz, ny, nx = fields[0].shape
    _kernel("joined_zero_out")(_grid(size, count), (_BLOCK,), (
        volumes, words.view(_RULES), np.float32(least), count, np.int32(skip),
        np.int32(nz), np.int32(ny), np.int32(nx)))
    return True


def pad(out, source, low: int, *, edge: bool) -> bool:
    """``source`` in the core of ``out``, its nearest cells (``edge``) or zero around it."""
    if not (allowed() and _plain(out) and _plain(source)):
        return False
    ny, nx = source.shape[-2:]
    levels = source.size // (ny * nx)
    _kernel("joined_pad")(_grid((ny + 2 * low + 1) * (nx + 2 * low + 1), levels), (_BLOCK,), (
        out, source, np.int32(levels), np.int32(ny), np.int32(nx), np.int32(low), np.int32(edge)))
    return True


def unpad(out, source, low: int) -> bool:
    """``out`` from the core of the padded ``source``."""
    if not (allowed() and _plain(out) and _plain(source)):
        return False
    ny, nx = out.shape[-2:]
    levels = out.size // (ny * nx)
    _kernel("joined_unpad")(_grid(ny * nx, levels), (_BLOCK,), (
        out, source, np.int32(levels), np.int32(ny), np.int32(nx), np.int32(low)))
    return True


def flag_word(flags, word) -> bool:
    """Bit n of the one-word ``word`` is ``flags[n] != 0`` (int32 flags, at most 32)."""
    if not allowed():
        return False
    _kernel("joined_flag_word")((1,), (1,), (flags, word, np.int32(flags.size)))
    return True
