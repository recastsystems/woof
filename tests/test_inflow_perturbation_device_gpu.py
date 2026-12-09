"""The inflow seeding's device path (one launch per face, a draw held on the card per refresh, the four
inward means read back in one transfer) against the host form it replaces: the same words."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import requires_gpu

from woof.core import inflow_perturbation as ip
from test_inflow_perturbation import _TableState, _force_pair, _tables

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.fixture(autouse=True)
def _default_paths(monkeypatch):
    """Take the default (fast numerics) paths without switching the process's numerics.

    The battery runs strict numerics (tests/conftest.py), where these paths stand down.  Switching
    the mode inside the process would leave kernels compiled in one mode for later tests of the other,
    so the tests read the mode as fast only where these paths ask; every kernel compiles with the
    same options in both arms of each comparison.
    """
    from woof import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def _bits(cp, array):
    return cp.asnumpy(array).view(np.uint32)


@pytest.mark.parametrize("face", ["west", "east", "south", "north"])
def test_one_launch_increment_is_the_elementwise_words(face, monkeypatch):
    cp = pytest.importorskip("cupy")
    nz, ny, nx, width = 7, 41, 37, 5
    state = _TableState(cp, nz, ny, nx)
    rng = np.random.default_rng(11)
    length = ny if face in ("west", "east") else nx
    delta = rng.normal(0.0, 0.3, (nz, length)).astype(np.float32)
    delta[4:] = 0.0
    one, ref = _tables(cp, nz, ny, nx, width), _tables(cp, nz, ny, nx, width)
    assert ip._real_cupy() is not None              # the one-launch path runs
    ip.add_coupled_theta(one, face, cp.asarray(delta), state, spec_zone=1, relax_zone=4)
    monkeypatch.setattr(ip, "_real_cupy", lambda: None)
    ip.add_coupled_theta(ref, face, delta, state, spec_zone=1, relax_zone=4)
    for side in ("west", "east", "south", "north"):
        np.testing.assert_array_equal(_bits(cp, one["theta"][side][0]),
                                      _bits(cp, ref["theta"][side][0]), err_msg=side)


def test_the_held_draw_scales_to_the_host_words():
    cp = pytest.importorskip("cupy")
    generator, _node, _fields = _force_pair(cp, "inflow")
    for refresh in (0, 0, 3):
        for face, theta_max in (("west", 0.0123), ("north", 1.75e-3)):
            got = generator._scaled_delta(face, refresh, theta_max, 3)
            pattern = ip.draw_unit_pattern(generator.seed, generator.grid_id, face, refresh,
                                           generator.nz, generator._n_blocks[face])
            want = (theta_max * ip.expand_blocks(pattern, generator._face_length[face])
                    ).astype(np.float32)
            want[3:] = np.float32(0.0)
            np.testing.assert_array_equal(cp.asnumpy(got).view(np.uint32), want.view(np.uint32))
    assert generator._unit_draws[0] == 3


@pytest.mark.parametrize("mode", ["inflow", "outflow"])
def test_force_hook_writes_the_host_form_words(mode, monkeypatch):
    cp = pytest.importorskip("cupy")
    assert ip._real_cupy() is not None              # the device path runs
    fast_gen, node, fast_fields = _force_pair(cp, mode)
    ref_gen, _node, ref_fields = _force_pair(cp, mode)
    for _ in range(3):
        fast_gen.apply_at_force(node, fast_fields)
    with monkeypatch.context() as m:
        m.setattr(ip, "_real_cupy", lambda: None)
        for _ in range(3):
            ref_gen.apply_at_force(node, ref_fields)
    assert fast_gen.injection_receipt() == ref_gen.injection_receipt()
    assert fast_gen.injection_receipt()["last_force"]
    for side in ("west", "east", "south", "north"):
        np.testing.assert_array_equal(_bits(cp, fast_fields["theta"][side][0]),
                                      _bits(cp, ref_fields["theta"][side][0]), err_msg=side)


def test_proof_modes_keep_the_host_form(monkeypatch):
    pytest.importorskip("cupy")
    from woof import numerics
    assert ip._real_cupy() is not None
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert ip._real_cupy() is None
