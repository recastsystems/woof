"""``relax_theta_inflow_only`` on the card: outflow cells of the relaxed rows keep the model's theta.

The one-pass relaxation of a specified (not nested) domain, with every side's normal wind leaving the
domain on the lower half of the levels and entering it on the upper half.  With the key the relaxed
outflow cells take ``tend + 0`` (no pull toward the frames); every other word is the flag-off word.
Without the flag every word is WRF's zone as before.
"""
from __future__ import annotations

import numpy as np
import pytest
from conftest import requires_gpu

from test_lbc_fused_relaxation_gpu import _boundary, _state, _tendency

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.fixture(autouse=True)
def _fast_paths(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def _winds(cp, state):
    """Outward on levels below nz // 2 and inward above, on every side."""
    nz, ny, nxs = state.u.shape
    nx = nxs - 1
    x = np.arange(nxs, dtype=np.float32) - nx / 2.0
    y = np.arange(ny + 1, dtype=np.float32) - ny / 2.0
    sign = np.where(np.arange(nz) < nz // 2, 1.0, -1.0).astype(np.float32)
    u = sign[:, None, None] * np.sign(x)[None, None, :] * 5.0 * np.ones((1, ny, 1), np.float32)
    v = sign[:, None, None] * np.sign(y)[None, :, None] * 5.0 * np.ones((1, 1, nx), np.float32)
    state.u[...] = cp.asarray(u.astype(np.float32))
    state.v[...] = cp.asarray(v.astype(np.float32))
    return sign


def _relaxed(nz, ny, nx, spec_zone=1, relax_zone=4):
    """Masks of the relaxed rows (spec_zone .. relax_zone - 1), any side."""
    d = np.minimum(np.minimum(np.arange(ny)[:, None], ny - 1 - np.arange(ny)[:, None]),
                   np.minimum(np.arange(nx)[None, :], nx - 1 - np.arange(nx)[None, :]))
    return np.broadcast_to((d >= spec_zone) & (d < relax_zone), (nz, ny, nx))


def test_outflow_cells_keep_the_model_theta():
    name = "theta"
    cp = pytest.importorskip("cupy")
    from types import SimpleNamespace
    from woof.ingest.lateral_bc import (_weights, apply_specified_relaxation,
                                         keep_outflow_theta_unrelaxed)
    rng = np.random.default_rng(11)
    run, state = _state(cp, rng)
    sign = _winds(cp, state)
    target = getattr(state, {"theta": "thp", "phi": "php"}.get(name, name))
    width = 5
    boundary = _boundary(cp, rng, target.shape, width)
    fcx, gcx = _weights(width, 1, 4, 3.0, 0.0)
    weights = (cp.asarray(fcx), cp.asarray(gcx))
    common = dict(dtbc=np.float32(1.5), dt=3.0, spec_zone=1, relax_zone=4, spec_exp=0.0)
    start = _tendency(cp, rng, target.shape)

    def one_pass(flag):
        out = start.copy()
        apply_specified_relaxation(target, out, boundary, **common, apply_relax=True,
                                   state=state, field_name=name, weights=weights,
                                   clear_specified=2, divide_msf=True)
        if flag:
            keep_outflow_theta_unrelaxed(state, SimpleNamespace(spec_zone=1, relax_zone=4), out, start)
        return cp.asnumpy(out)

    off, on = one_pass(False), one_pass(True)
    nz, ny, nx = target.shape
    relaxed = _relaxed(nz, ny, nx)
    outflow = relaxed & (sign[:, None, None] > 0)
    plain = (cp.asnumpy(start) + np.float32(0.0)).astype(np.float32)
    # Outflow cells of the relaxed rows: the start tendency, unrelaxed.
    np.testing.assert_array_equal(on[outflow].view(np.uint32), plain[outflow].view(np.uint32))
    assert not np.array_equal(off[outflow], plain[outflow])      # WRF's zone pulls them
    # Every other word (inflow cells, specified rows, interior) is WRF's.
    np.testing.assert_array_equal(on[~outflow].view(np.uint32), off[~outflow].view(np.uint32))
    assert (relaxed & (sign[:, None, None] < 0)).any()
