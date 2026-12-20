"""A lake column's step does not depend on what its working storage held.

The breakage this prevents (gpuwm 3.0.17, 17 Dec 2026): WRF's SnowCompaction
reads ``imelt`` of a snow layer that ShalLakeHydrology created after
PhaseChange_Lake had set ``imelt`` for the layers that existed
(module_sf_lake.F; an unset local in WRF).  On the card the lake's locals live
in an arena shared by every launch, so the new layer took whatever its slot
held from an earlier launch, another column's words in a tiled run.  When that
word was 1 the layer compacted as if melting.  Two identical 6-tile (98 x 115)
runs of a 3 km HRRR case on an RTX 5090 parted at 15:08Z at one Lake Erie
column under snow on ice, in its snow depth and new layer first, then in its
fluxes and 2 m air, and from there over its tile.

The fixture is that column, the step at 15:07:20Z of the 292 x 230 x 50
hrrr_v4_gsd41 case started from HRRR 10 Dec 2025 14Z (42.02 N 82.59 W, lake
ice fraction 1, 1.68 kg m-2 of snow at 273.16 K): its snow depth crosses
0.01 m in this step and a snow layer is born.
"""
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

FIXTURE = Path(__file__).resolve().parent / "data" / "lake_new_snow_layer" / "column.npz"
SNL_ROW, SNOWDP_ROW = 3, 1


def _step(arena_word: int):
    import cupy as cp
    from woof.core.kernels import get_kernel
    from woof.core.lake import lake_arena, launch_lake_columns

    with np.load(FIXTURE) as fx:
        forcing = cp.asarray(fx["forcing"])
        state = cp.asarray(fx["state"])
        static = cp.asarray(fx["static"])
        dt = np.float32(fx["dt"])
        threshold = np.float32(fx["xice_threshold"])
    n = int(state.shape[1])
    output = cp.zeros((9, n), cp.float32)
    errors = cp.zeros(n, cp.int32)
    arena = lake_arena(n)
    # What an earlier launch can leave in the slots: here every word reads
    # as the integer ``arena_word``.
    arena.view(cp.int32).fill(arena_word)
    launch_lake_columns(get_kernel("lake", "lake_step_columns"), n,
                        (n, forcing, state, static, output, dt, threshold, errors), arena)
    assert not int(errors.max().item())
    return cp.asnumpy(state), cp.asnumpy(output)


@pytest.mark.gpu
@requires_gpu
def test_a_snow_layer_born_in_the_step_does_not_read_an_earlier_launchs_words():
    with np.load(FIXTURE) as fx:
        before = fx["state"]
    clean_state, clean_output = _step(0)
    # The fixture still exercises the path: no snow layer before the step,
    # one after it.
    assert before[SNL_ROW, 0] == 0.0 and clean_state[SNL_ROW, 0] == -1.0
    assert before[SNOWDP_ROW, 0] < 0.01 <= clean_state[SNOWDP_ROW, 0]
    for word in (1, 2, -1, 0x5A5A5A5A):
        state, output = _step(word)
        np.testing.assert_array_equal(state.view(np.uint32), clean_state.view(np.uint32),
                                      err_msg=f"state after an arena of {word:#x} words")
        np.testing.assert_array_equal(output.view(np.uint32), clean_output.view(np.uint32),
                                      err_msg=f"output after an arena of {word:#x} words")
