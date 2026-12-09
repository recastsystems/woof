"""The moving balance's budget on the card (WOOF_HEX_MOVING_BUDGET_GPU, on under the GPUWM_FWD_SPEED umbrella since
0.7.6, experimental): the column budgets summed on the card move the balanced columns' binary64 words in their last
bits (a different summation order), and the four diagnostics read on the card agree with the host's. GPU; the same
columns as tests/test_moving_balance_cuda.py."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(os.environ.get('HEX_TEST_CUDA') != '1', reason='CUDA lease required')]


@pytest.mark.parametrize('nl,nc', [(55, 129), (55, 4097), (129, 1)])
def test_the_card_budget_keeps_the_words_and_the_diagnostics(nl, nc, monkeypatch):
    from woof.hex import moving_balance_cuda as cuda, numerics
    from woof.hex.moving_balance import project_columns, source_pressure_acceleration
    monkeypatch.setattr(numerics, 'is_strict', lambda: False)
    z = np.arange(nl)[:, None] * 400. + 200.
    r = np.broadcast_to(1.2 * np.exp(-z / 8500), (nl, nc)).copy() * (1. + np.arange(nc)[None, :] * 0.0001)
    h = r * (300. + .004 * z)
    ref = SimpleNamespace(rho_base=.98 * r, rho_theta_base=.99 * h, exner_base=(287 * .99 * h / 1e5) ** .4)
    zz = 1. + .01 * np.sin(z / 3000. + np.arange(nc)[None, :])
    v = SimpleNamespace(zz=zz, dzw=np.full(nl, 400.), rdzu=np.full(nl, 1 / 400.), fzm=np.full(nl, .5),
                        fzp=np.full(nl, .5))
    q = .01 * np.exp(-z / 3000.) * np.ones_like(r)
    pb = zz * 287 * ref.rho_theta_base * ref.exner_base
    acc = source_pressure_acceleration(dict(rho=r, pressure_perturbation=1e5 * (287 * zz * h / 1e5) ** 1.4 - pb,
                                            density_perturbation=r - ref.rho_base, scalars=q[None]), v, [0])
    noisy_r = r * (1 + .002 * np.sin(z / 2000.)); noisy_r *= (v.dzw @ r) / (v.dzw @ noisy_r)
    noisy_h = h * (1 + .002 * np.cos(z / 2000.)); noisy_h *= (v.dzw @ h) / (v.dzw @ noisy_h)
    args = (noisy_r, noisy_h, r * q, acc, v, ref)
    monkeypatch.delenv('WOOF_HEX_MOVING_BUDGET_GPU', raising=False)
    monkeypatch.delenv('GPUWM_FWD_SPEED', raising=False)
    host = project_columns(*args, backend='cuda')
    monkeypatch.setenv('GPUWM_FWD_SPEED', '1')
    card = project_columns(*args, backend='cuda')
    for got, want in zip(card[:2], host[:2]):
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=0)
    assert card[2]['iterations'] == host[2]['iterations']
    for key in ('mass', 'heat', 'rho_change', 'heat_change'):
        assert card[2][key] == pytest.approx(host[2][key], rel=1e-6, abs=1e-15), key
