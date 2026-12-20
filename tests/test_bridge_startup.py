"""A stale first choice must stop the command before it starts any work."""

import ctypes
import hashlib
import json
import signal
from pathlib import Path
from unittest.mock import Mock

import pytest

from woof import bridge_assets, bridges, capabilities, cli, netcdf_bridge, provenance_gate
from woof.ingest import cpu_backend
from woof.io import nc_writer_bridge


CPU = "gpuwm_preprocess_cpu"
COVERAGE = "gpuwm_lake_state_coverage_f64"
READER = "rw_netcdf"


@pytest.fixture(autouse=True)
def _default_sigint():
    # A runner that starts tests with SIGINT ignored makes woof print its one-line SIGINT warning to stderr.
    previous = signal.signal(signal.SIGINT, signal.SIG_DFL)
    yield
    signal.signal(signal.SIGINT, previous)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    package = tmp_path / "package"
    shared = tmp_path / "shared"
    package.mkdir()
    shared.mkdir()
    monkeypatch.setattr(bridges, "_package_parent", lambda: tmp_path)
    monkeypatch.setattr(bridges, "packaged_bridge_dir", lambda: package)
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: shared)
    monkeypatch.setattr(bridges, "legacy_bridge_dir", lambda: shared)
    monkeypatch.setattr(bridge_assets, "load_pins", lambda: bridge_assets.BridgePins(None, {}))
    monkeypatch.setattr(netcdf_bridge, "netcdf_candidates", lambda: bridges.artifact_candidates(
        netcdf_bridge.NETCDF_ENV, bridges.executable_name(READER),
        crate_relative=bridges.RUSTWX_CRATE_RELATIVE))
    for row in bridge_assets.BUNDLED_ARTIFACTS:
        monkeypatch.delenv(row.env_var, raising=False)

    def load(path):
        # ABI 1 both before and after the new entry point. A string in the
        # file alone does not prove the dynamic loader can find the export.
        library = Mock()
        library.gpuwm_preprocess_cpu_abi_version.return_value = 1
        library.gpuwm_ncwrite_abi_version.return_value = 0
        if Path(path).parent == shared:
            del library.gpuwm_lake_state_coverage_f64
        return library

    monkeypatch.setattr(ctypes, "CDLL", load)
    monkeypatch.setattr(provenance_gate, "announce", lambda command: None)
    monkeypatch.setattr(capabilities, "require_for_command", lambda command: None)
    monkeypatch.setattr(cli, "_dispatch", lambda args: 17)
    return package, shared


def _start():
    return cli.main(["run", "forecast.toml", "--outdir", "forecast"])


def _refused(capsys, path, missing):
    assert _start() == 2
    message, = capsys.readouterr().err.splitlines()
    assert str(path) in message and missing in message
    assert "Reinstall" in message and "woof" in message


def test_old_shared_cpu_is_refused_before_dispatch(folders, capsys):
    _, shared = folders
    old = shared / cpu_backend._library_names()[0]
    old.write_bytes(COVERAGE.encode())
    _refused(capsys, old, COVERAGE)


def test_direct_cpu_loader_checks_lake_exports(folders):
    _, shared = folders
    old = shared / cpu_backend._library_names()[0]
    old.touch()
    with pytest.raises(bridges.StaleBridgeError, match=COVERAGE):
        cpu_backend.CpuPreprocessBackend(old)


def test_packaged_cpu_wins_and_its_manifest_is_checked(folders, capsys):
    package, shared = folders
    cpu = package / cpu_backend._library_names()[0]
    cpu.write_bytes(b"good")
    (shared / cpu.name).touch()
    (package / "BUNDLE.json").write_text(json.dumps({
        "schema": "gpuwm-wheel-bridge-bundle-v1",
        "platform": bridge_assets.host_platform(),
        "artifacts": [{"artifact": CPU, "filename": cpu.name, "kind": "library",
                       "bytes": 4, "sha256": hashlib.sha256(b"good").hexdigest()}]}))
    assert _start() == 17
    assert not capsys.readouterr().err
    cpu.write_bytes(b"edit")
    _refused(capsys, cpu, "BUNDLE.json")


def test_wrong_writer_version_is_refused(folders, capsys):
    package, _ = folders
    writer = package / nc_writer_bridge.library_names()[0]
    writer.touch()
    _refused(capsys, writer, "ABI 0")


def test_reader_cannot_skip_a_stale_first_choice(folders, capsys):
    package, shared = folders
    reader = package / bridges.executable_name(READER)
    reader.write_bytes(b"obsolete")
    reader.chmod(0o755)
    (shared / reader.name).write_bytes(bridges.BRIDGE_ABI_MARKERS[READER])
    with pytest.raises(netcdf_bridge.NetcdfDecodeError, match=READER):
        netcdf_bridge.find_netcdf_bin()
    _refused(capsys, reader, "source_soil_recovery")


def test_reader_with_old_schema_but_no_record_support(folders, monkeypatch, capsys):
    _, shared = folders
    reader = shared / bridges.executable_name(READER)
    reader.write_bytes(bridges.BRIDGE_ABI_MARKERS[READER])
    abi = (netcdf_bridge.INVENTORY_SCHEMA + " " + netcdf_bridge.DUMP_SCHEMA).encode()
    reply = Mock(stdout=abi + b" " + reader.read_bytes())
    monkeypatch.setattr(netcdf_bridge.subprocess, "run", Mock(return_value=reply))
    _refused(capsys, reader, "stored_words_record_v1")


def test_compatible_shared_reader_is_announced(folders, monkeypatch, capsys):
    _, shared = folders
    reader = shared / bridges.executable_name(READER)
    reader.write_bytes(bridges.BRIDGE_ABI_MARKERS[READER])
    abi = (netcdf_bridge.INVENTORY_SCHEMA + " " + netcdf_bridge.DUMP_SCHEMA).encode()
    reply = Mock(stdout=abi + b" " + reader.read_bytes() + b" stored_words_record_v1 "
                 b"stored_words_v1 dump_window_v1 dump_sample_window_v1 dump_sample_window_masked_v1")
    monkeypatch.setattr(netcdf_bridge.subprocess, "run", Mock(return_value=reply))
    assert _start() == 17
    assert str(reader) in capsys.readouterr().err


def test_bad_release_pin_blocks_loading_and_refresh(folders, monkeypatch, capsys):
    _, shared = folders
    cpu = shared / cpu_backend._library_names()[0]
    cpu.touch()
    platform = "linux-x86_64"
    pin = bridge_assets.BinaryPin(CPU, cpu.name, 0, "a" * 64)
    bundle = bridge_assets.BundlePin(platform, "bundle.zip", 1, "b" * 64, (pin,))
    pins = bridge_assets.BridgePins("v1", {platform: bundle})
    monkeypatch.setattr(bridge_assets, "host_platform", lambda: platform)
    monkeypatch.setattr(bridge_assets, "load_pins", lambda: pins)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: pytest.fail("loaded unverified bytes"))
    monkeypatch.setattr(bridge_assets, "refresh_staged_bundle", lambda **kw: pytest.fail("refresh"))
    _refused(capsys, cpu, "checksum")


def test_missing_override_names_the_setting_even_with_a_good_package(folders, monkeypatch, capsys):
    package, shared = folders
    cpu = package / cpu_backend._library_names()[0]
    cpu.touch()
    missing = shared / cpu.name
    monkeypatch.setenv(cpu_backend.CPU_BRIDGE_ENV, str(missing))
    assert _start() == 2
    message, = capsys.readouterr().err.splitlines()
    assert str(missing) in message and f"Unset {cpu_backend.CPU_BRIDGE_ENV}" in message


def test_planning_does_not_require_a_working_library(folders):
    _, shared = folders
    (shared / cpu_backend._library_names()[0]).touch()
    assert cli.main(["go", "forecast.toml", "--dry-run"]) == 17
