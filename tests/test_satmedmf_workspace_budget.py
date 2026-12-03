"""SA-TKE-EDMF launch width follows the card's free memory (gpuwm 3.0.7).

Breakage the fixed 512 MiB budget caused: 2,436 columns a launch at 64
levels and 7 tracers, so 421 launches (and 421 host reads of the overflow
check) for 1,024,002 columns, most multiprocessors idle in each.  Columns
are independent, so the width must never change a word of the output.
"""
import hashlib

import numpy as np
import pytest

import woof.core.satmedmf as satmedmf
from conftest import requires_gpu


def _per_column(k=64, nt=7):
    capacity = (220 + 16 * nt) * k + 4096
    return capacity * 8 + ((20 + 2 * nt) * k + 23) * 8


def test_budget_follows_free_memory_between_floor_and_ceiling():
    floor = satmedmf.WORKSPACE_FLOOR_BYTES
    ceiling = satmedmf.WORKSPACE_CEILING_BYTES
    assert floor == 512 * 1024 * 1024
    assert satmedmf._workspace_budget_bytes(free_bytes=0) == floor
    assert satmedmf._workspace_budget_bytes(free_bytes=1 << 30) == floor
    middle = 8 * 1024**3
    assert satmedmf._workspace_budget_bytes(free_bytes=middle) == int(
        middle * satmedmf.WORKSPACE_FREE_FRACTION)
    assert satmedmf._workspace_budget_bytes(free_bytes=1 << 40) == ceiling


def test_no_card_keeps_the_floor(monkeypatch):
    monkeypatch.setattr(satmedmf, "_free_device_bytes", lambda: None)
    assert satmedmf._workspace_budget_bytes() == satmedmf.WORKSPACE_FLOOR_BYTES


def test_a_large_card_launches_thousands_of_columns_not_hundreds_of_launches():
    budget = satmedmf._workspace_budget_bytes(free_bytes=64 * 1024**3)
    chunk = budget // _per_column()
    launches = -(-1_024_002 // chunk)
    assert chunk >= 18_000, chunk
    assert launches <= 60, launches


@pytest.mark.gpu
@requires_gpu
def test_launch_width_never_changes_a_word():
    import cupy as cp
    from tools.satmedmf_ccpp_oracle.check import columns

    host = columns(ncolumns=2048, nlevels=64, ntrac=7)
    device = {key: cp.asarray(value, order="F") for key, value in host.items()}
    per_column = _per_column()

    def run(budget):
        original = satmedmf._workspace_budget_bytes
        satmedmf._workspace_budget_bytes = lambda **_: budget
        try:
            out = satmedmf.run_device(device, dt=60.0)
        finally:
            satmedmf._workspace_budget_bytes = original
        digest = hashlib.sha256()
        for key in sorted(out):
            digest.update(key.encode())
            digest.update(cp.ascontiguousarray(out[key]).get().tobytes())
        return digest.hexdigest()

    narrow = run(37 * per_column)          # 56 launches, the last one short
    wide = run(4096 * per_column)          # one launch
    assert narrow == wide
    assert np.isfinite(satmedmf.run_columns(host)["tdt"]).all()


@pytest.mark.gpu
@requires_gpu
def test_a_refused_workspace_narrows_the_launch_and_changes_no_word(monkeypatch):
    """A card that refuses the first workspace (its free memory in pieces) is
    asked again for half the width: same words, and the run goes on."""
    import cupy as cp
    from tools.satmedmf_ccpp_oracle.check import columns

    host = columns(ncolumns=2048, nlevels=64, ntrac=7)
    device = {key: cp.asarray(value, order="F") for key, value in host.items()}
    per_column = _per_column()
    monkeypatch.setattr(satmedmf, "_workspace_budget_bytes", lambda **_: 4096 * per_column)

    def digest(out):
        h = hashlib.sha256()
        for key in sorted(out):
            h.update(key.encode())
            h.update(cp.ascontiguousarray(out[key]).get().tobytes())
        return h.hexdigest()

    whole = digest(satmedmf.run_device(device, dt=60.0))
    real_empty = cp.empty
    refused = []
    # The launch workspace is one cached byte buffer per card
    # (satmedmf._get_workspace); refuse any wider than 512 columns, as a
    # fragmented pool would, and drop the cache so the second run must ask.
    column_bytes = satmedmf.workspace_capacity(64, 7) * 8
    satmedmf.release_workspace()

    def stingy(shape, *args, **kwargs):
        dtype = kwargs.get("dtype", args[0] if args else None)
        if (isinstance(shape, int) and dtype is cp.uint8
                and shape > 512 * column_bytes):
            refused.append(shape // column_bytes)
            raise cp.cuda.memory.OutOfMemoryError(shape, 0)
        return real_empty(shape, *args, **kwargs)

    monkeypatch.setattr(cp, "empty", stingy)
    try:
        narrowed = digest(satmedmf.run_device(device, dt=60.0))
    finally:
        monkeypatch.setattr(cp, "empty", real_empty)
        satmedmf.release_workspace()
    assert refused, "the stand-in never refused: the test would not exercise the narrowing"
    assert narrowed == whole


@pytest.mark.gpu
@requires_gpu
def test_the_last_warp_wide_refusal_is_raised(monkeypatch):
    """Halving stops at one warp of columns: a card that cannot give even that
    stops the run with the allocator's own out-of-memory error."""
    import cupy as cp
    real_empty = cp.empty
    satmedmf.release_workspace()

    def refuse(shape, *args, **kwargs):
        dtype = kwargs.get("dtype", args[0] if args else None)
        if isinstance(shape, int) and dtype is cp.uint8:
            raise cp.cuda.memory.OutOfMemoryError(shape, 0)
        return real_empty(shape, *args, **kwargs)

    monkeypatch.setattr(cp, "empty", refuse)
    try:
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            satmedmf._allocate_workspace(4096, 4096, satmedmf.workspace_capacity(64, 7))
    finally:
        monkeypatch.setattr(cp, "empty", real_empty)
        satmedmf.release_workspace()
