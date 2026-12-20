"""A joined host that exits non-zero stops the lead's ranks (woof hex 0.7.6: the lead's ranks spun at 100 % CPU for
ten minutes after the joined host refused and exited 1)."""
from types import SimpleNamespace

from woof.hex import multihost


def _session(tmp_path):
    session = object.__new__(multihost.LaunchSession)
    session.failures = {}
    session._failure_callbacks = []
    session._links = {}
    session._finished = False
    log = tmp_path / "host1.log"
    log.write_text("ForecastDoorRefusal: the mesh bind refused\n")
    session.logs = {1: str(log)}
    session.hosts = (SimpleNamespace(name="boxA"), SimpleNamespace(name="boxB"))
    return session


def test_a_failed_host_calls_the_lead_abort(tmp_path):
    session = _session(tmp_path)
    reasons = []
    session.on_failure(reasons.append)
    session._watch(1, SimpleNamespace(wait=lambda: 1))
    assert len(reasons) == 1 and "host 1 (boxB) exited with code 1" in reasons[0]
    assert "mesh bind refused" in reasons[0]


def test_a_failure_before_registration_is_delivered_at_once(tmp_path):
    session = _session(tmp_path)
    session._watch(1, SimpleNamespace(wait=lambda: -9))
    reasons = []
    session.on_failure(reasons.append)
    assert len(reasons) == 1 and "exited with code -9" in reasons[0]


def test_a_clean_exit_calls_nothing(tmp_path):
    session = _session(tmp_path)
    reasons = []
    session.on_failure(reasons.append)
    session._watch(1, SimpleNamespace(wait=lambda: 0))
    assert reasons == []
