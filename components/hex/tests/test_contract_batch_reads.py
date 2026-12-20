"""DA recouple reads: the contract fields decoded in one bridge run and copied on host threads are the same words."""
from __future__ import annotations

import numpy as np
import pytest


def test_contract_reads_batched_and_single_give_the_same_words(tmp_path, monkeypatch):
    from woof.hex import jedi_contract as contract
    rng = np.random.default_rng(4)
    n_cells, n_edges, n_levels = 97, 290, 6
    names = ("qv", "qc")
    fields = {"rho": rng.random((n_levels, n_cells), dtype=np.float32) + 0.5,
              "theta": rng.random((n_levels, n_cells), dtype=np.float32) + 280,
              "u": rng.standard_normal((n_levels, n_edges)).astype(np.float32),
              "w": rng.standard_normal((n_levels + 1, n_cells)).astype(np.float32),
              "qv": rng.random((n_levels, n_cells), dtype=np.float32) * 1e-2,
              "qc": np.full((n_levels, n_cells), np.float32(1e-41))}
    path = tmp_path / "uncoupled.nc"
    try:
        contract.write_uncoupled_state(path, fields, scalar_names=names,
                                       n_cells=n_cells, n_edges=n_edges, n_levels=n_levels)
    except Exception as error:  # noqa: BLE001 - no NetCDF bridge on this host
        pytest.skip(f"NetCDF writer unavailable: {error}")
    monkeypatch.setenv("WOOF_HEX_CONTRACT_BATCH_READS", "1")
    batched = contract.read_contract_fields(path, contract.RECOUPLED_INPUTS, scalar_names=names)
    monkeypatch.setenv("WOOF_HEX_CONTRACT_BATCH_READS", "0")
    single = contract.read_contract_fields(path, contract.RECOUPLED_INPUTS, scalar_names=names)
    assert list(batched) == list(single)
    for name in single:
        assert batched[name].dtype == single[name].dtype == np.float32
        assert batched[name].flags.c_contiguous
        assert batched[name].tobytes() == single[name].tobytes(), name


def test_recouple_receipt_hash_is_the_files_hash(tmp_path, monkeypatch):
    import hashlib
    from woof.hex import jedi_contract as contract
    path = tmp_path / "a.bin"
    path.write_bytes(np.random.default_rng(1).integers(0, 255, 9_000_001, dtype=np.uint8).tobytes())
    assert contract._sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    import inspect
    source = inspect.getsource(contract.recouple_da_cycling)
    assert "analysis_digest.result() if analysis_digest is not None" in source


def _analysis(tmp_path, seed=4, name="uncoupled.nc"):
    from woof.hex import jedi_contract as contract
    rng = np.random.default_rng(seed)
    n_cells, n_edges, n_levels = 97, 290, 6
    fields = {"rho": rng.random((n_levels, n_cells), dtype=np.float32) + 0.5,
              "theta": rng.random((n_levels, n_cells), dtype=np.float32) + 280,
              "u": rng.standard_normal((n_levels, n_edges)).astype(np.float32),
              "w": rng.standard_normal((n_levels + 1, n_cells)).astype(np.float32),
              "qv": rng.random((n_levels, n_cells), dtype=np.float32) * 1e-2,
              "qc": np.full((n_levels, n_cells), np.float32(1e-41)),
              "qr": rng.random((n_levels, n_cells), dtype=np.float32) * 1e-4}
    path = tmp_path / name
    try:
        contract.write_uncoupled_state(path, fields, scalar_names=("qv", "qc", "qr"),
                                       n_cells=n_cells, n_edges=n_edges, n_levels=n_levels)
    except Exception as error:  # noqa: BLE001 - no NetCDF bridge on this host
        pytest.skip(f"NetCDF writer unavailable: {error}")
    return path


@pytest.fixture
def clean_prefetch():
    from woof.hex import jedi_contract as contract
    contract.forget_prefetched()
    yield contract
    contract.forget_prefetched()


def test_prefetched_analysis_gives_the_same_words_and_is_taken_once(tmp_path, monkeypatch, clean_prefetch):
    contract = clean_prefetch
    path = _analysis(tmp_path)
    names = ("qv", "qc")  # the file also holds qr: decoded beside, not handed out
    monkeypatch.setenv("WOOF_HEX_CONTRACT_BATCH_READS", "0")
    single = contract.read_contract_fields(path, contract.RECOUPLED_INPUTS, scalar_names=names)
    monkeypatch.setenv("WOOF_HEX_CONTRACT_BATCH_READS", "1")
    opened = []
    real_open = contract._rust_open
    monkeypatch.setattr(contract, "_rust_open", lambda p: opened.append(p) or real_open(p))
    contract.prefetch_contract_fields(path)
    assert len(contract._PREFETCHED) == 1
    fetched = contract.read_contract_fields(path, contract.RECOUPLED_INPUTS, scalar_names=names)
    assert len(opened) == 1  # the prefetch's own open: the reader took its Dataset
    assert not contract._PREFETCHED
    assert list(fetched) == list(single)
    for name in single:
        assert fetched[name].tobytes() == single[name].tobytes(), name
    again = contract.read_contract_fields(path, contract.RECOUPLED_INPUTS, scalar_names=names)
    assert len(opened) == 2  # taken once: the next read opens and decodes the file itself
    assert all(again[name].tobytes() == single[name].tobytes() for name in single)


def test_a_file_that_moved_is_never_served(tmp_path, monkeypatch, clean_prefetch):
    import os
    contract = clean_prefetch
    monkeypatch.setenv("WOOF_HEX_CONTRACT_BATCH_READS", "1")
    path = _analysis(tmp_path)
    contract.prefetch_contract_fields(path)
    other = _analysis(tmp_path, seed=9, name="other.nc")
    os.replace(other, path)
    expected_path = _analysis(tmp_path, seed=9, name="expected.nc")
    got = contract.read_contract_fields(path, contract.RECOUPLED_INPUTS, scalar_names=("qv",))
    want = contract.read_contract_fields(expected_path, contract.RECOUPLED_INPUTS, scalar_names=("qv",))
    assert all(got[name].tobytes() == want[name].tobytes() for name in want)


@pytest.mark.parametrize("env", [{"WOOF_HEX_DA_ANALYSIS_PREFETCH": "0"}, {"WOOF_HEX_CONTRACT_BATCH_READS": "0"}])
def test_prefetch_switched_off_starts_nothing(tmp_path, monkeypatch, clean_prefetch, env):
    contract = clean_prefetch
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    contract.prefetch_contract_fields(_analysis(tmp_path))
    assert not contract._PREFETCHED


def test_a_failed_prefetch_leaves_the_read_to_the_reader(tmp_path, monkeypatch, clean_prefetch):
    contract = clean_prefetch
    monkeypatch.setenv("WOOF_HEX_CONTRACT_BATCH_READS", "1")
    path = _analysis(tmp_path)
    real_open = contract._rust_open
    calls = []

    def failing_once(p):
        calls.append(p)
        if len(calls) == 1:
            raise OSError("decode failed")
        return real_open(p)

    monkeypatch.setattr(contract, "_rust_open", failing_once)
    contract.prefetch_contract_fields(path)
    got = contract.read_contract_fields(path, contract.RECOUPLED_INPUTS, scalar_names=("qv",))
    assert len(calls) == 2 and set(got) == {"rho", "theta", "qv", "u", "w"}


def test_restart_route_starts_the_analysis_decode_before_the_carrier_load():
    import inspect
    from woof.hex.mpasphys import checkpoint_v842
    source = inspect.getsource(checkpoint_v842.resolve_route)
    assert source.index("prefetch_contract_fields(Path(arguments.da_analysis))") < source.index("load_carrier(path)")


@pytest.mark.parametrize("value, on", [(None, True), ("1", True), ("0", False), ("off", False)])
def test_switch(monkeypatch, value, on):
    from woof.hex import jedi_contract as contract
    if value is None:
        monkeypatch.delenv("WOOF_HEX_CONTRACT_BATCH_READS", raising=False)
    else:
        monkeypatch.setenv("WOOF_HEX_CONTRACT_BATCH_READS", value)
    assert contract._batched_contract_reads_on() is on
