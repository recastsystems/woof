"""The longwave march's per-thread columns follow the run's own depth, not the deepest column the engine can run (CPU tier).

THE BREAKAGE THIS PREVENTS (0.7.15's candidate beside gpuwm 3.0.20): the engine's limit went from 128 to 1,280 layers, and hex
sized the march's local arrays from it. Every thread then asked for 20,480 bytes of stack where 2,048 do, about 3.7 GiB (by arithmetic) on a
24 GB card that no memory price held, on every suite whose longwave takes more than 64 layers.
"""
import re

import pytest

from woof.hex.mpasphys import rrtmg_lw_v842 as lw


def width(layers):
    found = set(re.findall(r"#define RLW_MAXLAY (\d+)", lw.module_source(layers)))
    assert len(found) == 1
    return int(found.pop())


@pytest.mark.parametrize("layers,held", [(0, 128), (59, 128), (72, 128), (128, 128), (129, 129), (200, 200)])
def test_the_march_holds_the_runs_own_depth(layers, held):
    assert width(layers) == held


def test_a_deeper_engine_limit_does_not_widen_the_stack(monkeypatch):
    monkeypatch.setattr(lw._legacy, "MAX_RADIATION_LAYERS", 4096)
    assert width(72) == 128


def test_a_wider_engine_batch_does_not_widen_hexs():
    """The columns of one batch are hex's own number, the one its memory prices were measured with."""
    import inspect
    assert lw.LW_BATCH_COLUMNS == 4096
    assert "LW_BATCH_COLUMN_CHUNK_CEILING" not in inspect.getsource(lw)


def test_the_one_kernel_march_ends_where_its_text_ends():
    """The engine's word for the deepest one-kernel march is read by hex; it must be the size in the kernel's own text."""
    from woof.core import rrtmg_fast
    if "RLW_FAST_MAXLAY" not in lw.module_source():
        pytest.skip("this process's numerics hold no one-kernel march")
    assert set(re.findall(r"#define RLW_FAST_MAXLAY (\d+)", lw.module_source())) == {str(rrtmg_fast.LW_FUSED_MAXLAY)}
