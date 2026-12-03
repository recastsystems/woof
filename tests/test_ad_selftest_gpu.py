"""woof.ad's four gates on a card: the self-test, small and at the release-cut size.

Breakage this prevents: a change to the AD header, the generated kernels, the
launcher, the checkpoint driver or woof's own coriolis/diffusion kernels that
makes a derivative wrong (G2, G3), its primal drift from the engine (G1), the
gradient unrepeatable (G4), a checkpointed gradient differ from the
stored-everything one, or a racing scatter mode or a tape overflow pass
silently.  The release-cut row (tests/gpu_pin_set.txt) captures fresh states
from a 48 x 48 x 40 forecast and runs a 6-call window with 1, 3 and 6 slots.
"""
import json
import os

from conftest import requires_gpu


def _check(receipt):
    from woof.ad import selftest
    print("\n".join(selftest.summary_lines(receipt)))
    out = os.environ.get("WOOF_AD_SELFTEST_RECEIPT")
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh, indent=1, default=float)
    assert receipt["passed"], receipt["failures"]


@requires_gpu
def test_selftest_on_shipped_states():
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    from woof.ad import selftest
    _check(selftest.run(states="shipped", window_steps=4, slots=(1, 2)))


@requires_gpu
def test_selftest_release_size():
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    from woof.ad import selftest
    _check(selftest.run(states="run", grid=48, forecast_steps=30, window_steps=6, slots=(1, 3)))
