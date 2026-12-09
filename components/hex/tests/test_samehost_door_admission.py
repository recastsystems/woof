"""The public device flag and rank admission without CUDA contexts."""

import ctypes
import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("command", ["regional", "forecast"])
def test_devices_is_an_alias_for_samehost_devices(command):
    from woof.hex.cli import build_parser

    parser = build_parser()
    argv = [command, "--work-dir", "case"] if command == "regional" else [command]
    short = parser.parse_args([*argv, "--devices", "0,1"])
    long = parser.parse_args([*argv, "--samehost-devices", "0,1"])
    assert short.samehost_devices == long.samehost_devices == "0,1"


def test_mpas_refuses_the_busy_named_card_before_opening_a_context(tmp_path, monkeypatch):
    from woof.hex import forecast_door, mesh_rows
    from woof.hex.device_admission import CardProfile, MIB
    from woof.hex.drivers import samehost_forecast_v841
    from woof.hex.mpasphys import memory_admission

    free_mib = {2: 29_000, 1: 14_000}

    def open_context(device):
        pytest.fail(f"opened CUDA context for card {device} before admission")

    def lookup_uuid(uuid, handle):
        handle._obj.value = {b"GPU-fixture-a": 2, b"GPU-fixture-b": 1}[uuid]
        return 0

    def read_memory(handle, result):
        observed.append(handle.value)
        result._obj.total = 32_000 * MIB
        result._obj.free = free_mib[handle.value] * MIB
        return 0

    observed = []
    nvml = SimpleNamespace(nvmlInit_v2=lambda: 0, nvmlShutdown=lambda: 0,
                           nvmlDeviceGetHandleByUUID=lookup_uuid, nvmlDeviceGetMemoryInfo=read_memory)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: nvml)
    if importlib.util.find_spec("woof.hex.partition_p2p_ipc_v841"):
        monkeypatch.setattr("woof.hex.partition_p2p_ipc_v841.CudaIpcAdapter.get_device_uuid",
                            lambda self, device: ("fixture-a", "fixture-b")[device])
    runtime = SimpleNamespace(is_hip=False, getDeviceCount=lambda: 2,
                              getDeviceProperties=lambda device: {"name": b"fixture card"})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        runtime=runtime, Device=open_context)))
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.delenv("WOOF_HEX_NO_LOCAL_GPU", raising=False)
    monkeypatch.setattr(mesh_rows, "_dimensions", lambda path: {"nCells": 270_000, "nVertLevels": 55})
    monkeypatch.setattr(forecast_door, "read_card_profile", lambda device: CardProfile(f"fixture card {device}", 132))
    layouts = [SimpleNamespace(n_local_cells=137_000, n_owned_cells=135_000)] * 2
    monkeypatch.setattr(samehost_forecast_v841, "request_options", lambda arguments, request: dict(
        layouts=layouts, layouts_path=tmp_path / "layouts", part_path=tmp_path / "part"))

    def estimates(*args, basis, **kwargs):
        basis.update({device: {"method": "rank ledger"} for device in range(2)})
        return {0: 10_000 * MIB, 1: 20_000 * MIB}

    monkeypatch.setattr(memory_admission, "rank_requirements", estimates)
    arguments = SimpleNamespace(init=tmp_path / "init.nc", out=tmp_path, samehost_devices="0,1")
    with pytest.raises(ValueError, match=r"on card 1 \(fixture card 1\).*22,000 MiB.*14,000 MiB.*cards 0,1"):
        memory_admission.admit(arguments)

    assert observed == [2, 1]
    record = json.loads((tmp_path / "device-memory-admission.json").read_text())
    assert record["free_memory_source"] == "NVML before CUDA context"
    assert record["required_free_bytes"] == {"0": 11_000 * MIB, "1": 22_000 * MIB}

    free_mib[1] = 20_500
    arguments.memory_margin = 0.0
    record = memory_admission.admit(arguments)
    assert record["memory_margin_explicit"]
    assert record["required_free_bytes"][1] == 20_000 * MIB


def test_mpas_oversized_split_recommends_the_next_card_count(tmp_path, monkeypatch):
    from woof.hex import forecast_door, mesh_rows
    from woof.hex.device_admission import CardProfile, MIB
    from woof.hex.drivers import samehost_forecast_v841
    from woof.hex.mpasphys import memory_admission

    capacity = 81_559 * MIB
    if importlib.util.find_spec("woof.hex.samehost_admission"):
        monkeypatch.setattr("woof.hex.samehost_admission.cuda_card_memory",
                            lambda cp, devices: {device: (capacity, capacity) for device in devices})

    def open_context(device):
        pytest.fail(f"opened CUDA context for card {device} before admission")

    runtime = SimpleNamespace(is_hip=False)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime,
                                                                                Device=open_context)))
    monkeypatch.setattr(mesh_rows, "_dimensions", lambda path: {"nCells": 737_580, "nVertLevels": 59})
    monkeypatch.setattr(forecast_door, "read_card_profile", lambda device: CardProfile("H100 fixture", 132))
    layouts = [SimpleNamespace(n_local_cells=371_985, n_owned_cells=368_790)] * 2
    monkeypatch.setattr(samehost_forecast_v841, "request_options", lambda arguments, request: dict(
        layouts=layouts, layouts_path=tmp_path / "layouts", part_path=tmp_path / "part"))

    arguments = SimpleNamespace(init=tmp_path / "init.nc", out=tmp_path, samehost_devices="0,1",
                                native_admission_suite="hrrrv5")
    with pytest.raises(ValueError, match=r"on card 0 \(H100 fixture\).*81,559 MiB is free.*estimates 3 cards"):
        memory_admission.admit(arguments)

    record = json.loads((tmp_path / "device-memory-admission.json").read_text())
    assert all(value > capacity for value in record["required_free_bytes"].values())
