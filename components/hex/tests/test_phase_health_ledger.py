"""Phase-mode health ledger (on by default): which mode each WOOF_HEX_DEFER_HEALTH_LEDGER value selects, and
that a recorded status word refuses at the phase's own drain, before the caller goes on (GPU part)."""

import pytest

from woof.hex import turbo_controls as tc


@pytest.mark.parametrize("raw, phase, commit", [
    (None, True, False),
    ("", True, False),
    ("0", False, False),
    ("off", False, False),
    ("1", False, True),
    ("on", False, True),
])
def test_modes(monkeypatch, raw, phase, commit):
    if raw is None:
        monkeypatch.delenv("WOOF_HEX_DEFER_HEALTH_LEDGER", raising=False)
    else:
        monkeypatch.setenv("WOOF_HEX_DEFER_HEALTH_LEDGER", raw)
    assert tc.phase_health_ledger_enabled() is phase
    assert tc.defer_health_ledger_enabled() is commit


def test_phase_drain_refuses_before_the_caller_continues():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    from woof.core import health_ledger as hl

    ledger = hl.HealthLedger(capacity=8, label="test-phase")
    good = cp.zeros(4, dtype=cp.float32)
    bad = cp.asarray([0.0, float("nan")], dtype=cp.float32)
    with hl.deferring(ledger):
        assert hl.check_finite(good, site="good", message="good went non-finite") is True
    ledger.drain()  # healthy: no raise
    with hl.deferring(ledger):
        # deferred: the site itself answers "finite"; the phase drain must refuse
        assert hl.check_finite(bad, site="bad", message="bad went non-finite") is True
    with pytest.raises(FloatingPointError, match="bad went non-finite"):
        ledger.drain()
