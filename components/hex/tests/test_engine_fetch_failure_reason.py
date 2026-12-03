"""A failed on-demand fetch names woof's own reason in hex's refusal.

THE BREAKAGE (woof hex 0.7.0 candidate on the gpuwm 3.0.8 candidate): a site served another build's bridges zip,
woof's partial fetch of rw_mpas_init_v831 failed (Content-Range size mismatch) and
``woof.bridges.on_demand_failure()`` held that reason, but ``woof.hex.engines.resolve`` told the user only
"rw_mpas_init_v831 not found", so the download's cause (wrong build, HTTP 404, SHA-256 mismatch) was hidden.
"""
import sys
import types

import pytest

from woof.hex import engines

SPEC = engines.INIT_RRFS


def _fake_gpuwm(monkeypatch, tmp_path, *, on_demand=True, fetch=None, failure=None):
    staged = tmp_path / "bridges" / engines.executable_name(SPEC.name)
    bridges = types.SimpleNamespace(
        fetched_on_demand=lambda name: on_demand,
        fetch_on_demand=fetch or (lambda name: False),
    )
    if failure is not None:
        bridges.on_demand_failure = lambda name: failure
    package = types.ModuleType("woof")
    package.bridges = bridges
    monkeypatch.setitem(sys.modules, "woof", package)
    monkeypatch.setitem(sys.modules, "woof.bridges", bridges)
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec: tmp_path / "nothing" / spec.name)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: (staged,))
    monkeypatch.setattr(engines.shutil, "which", lambda name: None)
    for name in (*SPEC.env_names, SPEC.gpuwm_env):
        monkeypatch.delenv(name, raising=False)


def _refusal(monkeypatch, tmp_path, **fake):
    _fake_gpuwm(monkeypatch, tmp_path, **fake)
    with pytest.raises(engines.EngineRefusal) as caught:
        engines.resolve(SPEC)
    return str(caught.value)


def _line_with(message, text):
    lines = [line for line in message.splitlines() if text in line]
    assert len(lines) == 1, message
    return lines[0]


def test_gpuwm_recorded_reason_reaches_the_refusal(monkeypatch, tmp_path):
    reason = ("staging it from this release's bundle failed (Content-Range size mismatch:\n"
              "  served 194,043,724 bytes, pinned 201,000,000); an offline site sets WOOF_BRIDGE_ASSET_URL_BASE")
    message = _refusal(monkeypatch, tmp_path, failure=reason)
    assert message.startswith(f"{SPEC.name} not found")
    line = _line_with(message, "Content-Range size mismatch")
    assert SPEC.name in line
    assert engines.FETCH_COMMAND in line
    assert "served 194,043,724 bytes, pinned 201,000,000" in line
    assert message.index(line) < message.index("Looked at:")


def test_a_fetch_that_raises_names_its_text(monkeypatch, tmp_path):
    def fetch(name):
        raise OSError("HTTP status 404 for rw_mpas_bridges-linux-x86_64.zip")

    message = _refusal(monkeypatch, tmp_path, fetch=fetch)
    line = _line_with(message, "HTTP status 404 for rw_mpas_bridges-linux-x86_64.zip")
    assert "OSError" in line
    assert SPEC.name in line
    assert engines.FETCH_COMMAND in line


def test_no_fetch_line_when_the_engine_is_not_fetched_on_demand(monkeypatch, tmp_path):
    message = _refusal(monkeypatch, tmp_path, on_demand=False, failure="should not be read")
    assert "on-demand fetch" not in message
    assert "should not be read" not in message


def test_no_fetch_line_when_gpuwm_recorded_no_reason(monkeypatch, tmp_path):
    message = _refusal(monkeypatch, tmp_path, failure=None)
    assert "on-demand fetch" not in message
    assert message.startswith(f"{SPEC.name} not found")


def test_the_reason_is_told_once(monkeypatch, tmp_path):
    _refusal(monkeypatch, tmp_path, failure="sha256 mismatch")
    monkeypatch.setitem(sys.modules["woof"].bridges.__dict__, "on_demand_failure", lambda name: None)
    assert "sha256 mismatch" not in _refusal(monkeypatch, tmp_path, failure=None)
