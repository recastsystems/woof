"""The mp=28 restart identity names the table set the selected generation reads.

Under ``thompson_version = "wrf_39_noaa"`` (the RRFS and HRRR physics rows) the
microphysics reads the fork's own process tables and never the four v4.6.1
caches.  The identity used to hash the v4.6.1 caches regardless, so on a fresh
install, where a run stages only what it selects, the first forecast from
``woof go --source rrfs-ens`` stopped before step 0 with "active Thompson
table identity is invalid".  CPU only: the tables here are small stand-ins
pinned in place of the real assets.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.core import thompson_contract
from woof.core.thompson_aerosol_contract import (
    AEROSOL_TABLE_FILE, AEROSOL_TABLE_PATH_ENV, AEROSOL_TABLE_SET_ID,
    resolve_aerosol_table_root, resolve_ccn_activation_path)
from woof.core.thompson_contract import TableAsset
from woof.io import restart
from woof.physics_compat import (
    THOMPSON_FORK_TABLE_ROOT_ENV, THOMPSON_TABLE_ROOT_ENV)


def _packaged_ccn() -> Path:
    try:
        path = resolve_ccn_activation_path(None, resolve_aerosol_table_root(None))
    except Exception as exc:  # pragma: no cover - install without the blob
        pytest.skip(f"CCN_ACTIVATE.BIN not available: {exc}")
    if not path.is_file():  # pragma: no cover
        pytest.skip("CCN_ACTIVATE.BIN not available")
    return path


@pytest.fixture
def fresh_fork_install(tmp_path, monkeypatch):
    """A v4.6.1 root holding only CCN_ACTIVATE.BIN, and a staged fork root."""
    classic = tmp_path / "thompson"
    classic.mkdir()
    shutil.copyfile(_packaged_ccn(), classic / AEROSOL_TABLE_FILE)
    fork = tmp_path / "thompson-wrf39-noaa"
    fork.mkdir()
    assets = []
    for name in ("qr_acr_qg.dat", "qr_acr_qs.dat", "freezeH2O.dat",
                 thompson_contract.AUXILIARY_TABLE_FILE):
        payload = f"fork stand-in {name}".encode()
        (fork / name).write_bytes(payload)
        assets.append(TableAsset(name, len(payload),
                                 hashlib.sha256(payload).hexdigest()))
    assets = tuple(assets)
    monkeypatch.setattr(thompson_contract, "FORK_TABLE_ASSETS", assets)
    monkeypatch.setenv(THOMPSON_TABLE_ROOT_ENV, str(classic))
    monkeypatch.setenv(THOMPSON_FORK_TABLE_ROOT_ENV, str(fork))
    monkeypatch.delenv(AEROSOL_TABLE_PATH_ENV, raising=False)
    return SimpleNamespace(classic=classic, fork=fork, assets=assets)


def test_fork_identity_reads_the_fork_tables_without_the_v461_caches(
        fresh_fork_install):
    cfg = SimpleNamespace(mp_physics=28, thompson_version="wrf_39_noaa")
    record = restart._thompson_aerosol_setup_identity(cfg)
    classic = record["classic_tables"]
    assert classic["table_set"] == thompson_contract.FORK_TABLE_SET_ID
    assert classic["reference_source"] == thompson_contract.FORK_REFERENCE_SOURCE
    assert [(a["filename"], a["bytes"], a["sha256"]) for a in classic["assets"]] == [
        (a.filename, a.bytes, a.sha256) for a in fresh_fork_install.assets]
    assert record["aerosol_tables"]["table_set"] == AEROSOL_TABLE_SET_ID
    # No v4.6.1 cache was needed or written.
    assert sorted(p.name for p in fresh_fork_install.classic.iterdir()) == [
        AEROSOL_TABLE_FILE]


def test_fork_identity_refuses_different_fork_bytes(fresh_fork_install):
    victim = fresh_fork_install.fork / "freezeH2O.dat"
    payload = bytearray(victim.read_bytes())
    payload[0] ^= 0xFF
    victim.write_bytes(bytes(payload))
    cfg = SimpleNamespace(mp_physics=28, thompson_version="wrf_39_noaa")
    with pytest.raises(restart.RestartManifestError,
                       match="fork table identity is invalid"):
        restart._thompson_aerosol_setup_identity(cfg)


def test_v461_identity_still_needs_the_v461_caches(fresh_fork_install):
    cfg = SimpleNamespace(mp_physics=28, thompson_version="wrf_461")
    with pytest.raises(restart.RestartManifestError,
                       match="active Thompson table identity is invalid"):
        restart._thompson_aerosol_setup_identity(cfg)


def test_v461_identity_is_unchanged_with_or_without_the_config(monkeypatch):
    """A config naming v4.6.1 gives exactly the record the default gives."""
    from woof.physics_compat import thompson_table_root
    try:
        thompson_contract.validate_table_assets(thompson_table_root())
    except Exception as exc:
        pytest.skip(f"v4.6.1 tables not staged here: {exc}")
    cfg = SimpleNamespace(mp_physics=28, thompson_version="wrf_461")
    assert restart._thompson_aerosol_setup_identity(cfg) == \
        restart._thompson_aerosol_setup_identity()


def test_the_fork_adapter_requires_no_v461_cache_beside_its_ccn_table():
    """Both fork calls load CCN_ACTIVATE.BIN without the v4.6.1 caches; v4.6.1 still requires them."""
    import ast
    import inspect

    from woof.core import microphysics_aerosol

    tree = ast.parse(inspect.getsource(microphysics_aerosol))
    calls = {}
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        for node in ast.walk(function):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "load_aerosol_device_tables"):
                keywords = {kw.arg: ast.unparse(kw.value) for kw in node.keywords}
                calls.setdefault(function.name, []).append(
                    keywords.get("require_classic_assets"))
    assert calls["_apply_thompson_fork_call"] == ["False"]
    assert calls["_apply_thompson_aerosol_call"] == ["not wrf39"]


def test_the_ccn_table_loads_from_a_root_without_the_v461_caches(fresh_fork_install):
    from woof.core.thompson_aerosol_contract import load_validated_aerosol_tables

    tables = load_validated_aerosol_tables(
        fresh_fork_install.classic, require_classic_assets=False)
    assert tables.arrays["tnccn_act"].size > 0
    with pytest.raises(FileNotFoundError, match="missing Thompson table asset"):
        load_validated_aerosol_tables(fresh_fork_install.classic)
