"""The fused RUC's address uploads read words no later call can change (woof/core/ruc_fused.py, _upload, step).

Every domain of one shape on one stream shares the workspace (the three 1 km nests of a storm-following run), and its
address tables are pinned host arrays a copy reads when the card reaches it, not when it is queued.  step() waits on
the workspace's ``staged`` event, recorded behind every upload, before it rewrites them.
"""

from types import SimpleNamespace

import numpy as np

from conftest import requires_gpu


@requires_gpu
def test_a_queued_upload_keeps_its_own_words():
    import cupy as cp

    from woof.core import ruc_fused

    # The stream is held busy for a quarter of a second, so the first upload waits behind it as it would behind a
    # step the host has run ahead of; the second call rewrites the shared host words only after waiting on staged,
    # as step() does.
    hold = cp.RawKernel(r'''
    extern "C" __global__ void hold(long long cycles) {
        long long start = clock64();
        while (clock64() - start < cycles) { }
    }''', "hold")
    rate = cp.cuda.Device().attributes["ClockRate"] * 1000
    stream = cp.cuda.Stream(non_blocking=True)
    w = SimpleNamespace(staged=cp.cuda.Event(disable_timing=True))
    first, second = cp.zeros(8, dtype=cp.uint64), cp.zeros(8, dtype=cp.uint64)
    words = ruc_fused._pinned((8,), np.uint64)
    with stream:
        hold((1,), (1,), (np.int64(rate // 4),))
        words[...] = np.arange(8, dtype=np.uint64) + 100
        ruc_fused._upload(w, first, words, stream)
        assert not w.staged.done
        w.staged.synchronize()
        words[...] = np.arange(8, dtype=np.uint64) + 900
        ruc_fused._upload(w, second, words, stream)
    stream.synchronize()
    assert first.get().tolist() == list(range(100, 108))
    assert second.get().tolist() == list(range(900, 908))


def test_every_rewrite_of_the_address_tables_follows_the_wait():
    """step() gathers the three tables only after ``w.staged.synchronize()``."""

    import ast
    from pathlib import Path

    from woof.core import ruc_fused

    tree = ast.parse(Path(ruc_fused.__file__).read_text(encoding="utf-8"))
    uploads = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_upload"]
    assert len(uploads) == 1, "one _upload, the one that records staged"
    waits, writes = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "synchronize":
            if isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "staged":
                waits.append(node.lineno)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute)
                        and target.value.attr in ("ihost", "ohost", "chost")):
                    writes.append(node.lineno)
    assert waits and writes
    assert min(writes) > min(waits), (waits, writes)
