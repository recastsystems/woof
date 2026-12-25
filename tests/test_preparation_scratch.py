"""A finished run does not keep the source fields only its preparation read."""

import hashlib
from types import SimpleNamespace

import pytest

from woof import preparation_scratch


@pytest.fixture(autouse=True)
def _default(monkeypatch):
    monkeypatch.delenv(preparation_scratch.KEEP_ENV, raising=False)


def _prepared(run_dir):
    root = run_dir / "chain" / "hrrr-root-prep"
    bridge = root / "native" / "native-bridge"
    lines = []
    for hour in range(3):
        path = bridge / f"f{hour:03d}" / "T.bin"
        path.parent.mkdir(parents=True)
        path.write_bytes(bytes([hour]) * 1000)
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  f{hour:03d}/T.bin\n")
    (bridge / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    cache = root / "native" / "prepared-cache" / "header.json"
    cache.parent.mkdir()
    cache.write_text("{}", encoding="utf-8")
    return root, bridge


def test_the_fields_go_and_what_a_restart_reads_stays(tmp_path):
    root, bridge = _prepared(tmp_path)
    assert not preparation_scratch.decoded_source_dropped(root)
    assert preparation_scratch.drop_decoded_source(root) == 3000
    assert [path.name for path in bridge.iterdir()] == ["SHA256SUMS"]
    assert (root / "native" / "prepared-cache" / "header.json").is_file()
    assert preparation_scratch.decoded_source_dropped(root)
    assert preparation_scratch.drop_decoded_source(root) == 0


def test_an_unsealed_preparation_and_a_kept_one_are_left_alone(tmp_path, monkeypatch):
    root, bridge = _prepared(tmp_path / "kept")
    monkeypatch.setenv(preparation_scratch.KEEP_ENV, "1")
    assert preparation_scratch.drop_decoded_source(root) == 0
    monkeypatch.delenv(preparation_scratch.KEEP_ENV)
    (bridge / "SHA256SUMS").unlink()
    assert preparation_scratch.drop_decoded_source(root) == 0
    assert len(list(bridge.rglob("T.bin"))) == 3
    assert preparation_scratch.drop_decoded_source(tmp_path / "nothing") == 0
    assert not preparation_scratch.decoded_source_dropped(tmp_path / "nothing")


def test_the_chain_drops_them_after_its_forecast_and_before_its_maps(tmp_path, monkeypatch, capsys):
    from woof import runplan

    root, bridge = _prepared(tmp_path)
    seen = []
    monkeypatch.setattr(runplan, "_finish_render",
                        lambda plan, observer: seen.append(sorted(p.name for p in bridge.iterdir())))
    monkeypatch.setattr(runplan, "_chain_summary", lambda chain, observer=None: {"chain": str(chain)})
    plan = SimpleNamespace(run_options={}, config_intent=None)
    runplan._chain_render(plan, forecast_dir=tmp_path / "chain" / "run", run_dir=tmp_path, observer=None)
    assert seen == [["SHA256SUMS"]]
    assert "decoded source fields" in capsys.readouterr().err
