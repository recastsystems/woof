"""The map label's engine version is read at run time and set by the launcher.

rw_wrfbatch draws its default label ``WOOF <version>`` from GPUWM_ENGINE_VERSION
in its environment; woof.rustwx.renderer_env() sets that from the executing
package. These tests hold the launch side and the build inputs: every native
launch named here passes renderer_env(), a stale inherited value never labels
this install's maps, and no native build reads pyproject.toml, so a
version-only release reuses the native binaries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRFBATCH = ROOT / "tools" / "rustwx" / "crates" / "rw-wrfbatch"


def _executing(monkeypatch, value):
    from woof import provenance_gate
    monkeypatch.setattr(provenance_gate, "executing_version", lambda *a, **k: value)


def test_renderer_env_sets_the_executing_version(monkeypatch):
    from woof import rustwx
    monkeypatch.delenv("GPUWM_ENGINE_VERSION", raising=False)
    _executing(monkeypatch, "9.8.7")
    assert rustwx.renderer_env()["GPUWM_ENGINE_VERSION"] == "9.8.7"


def test_renderer_env_replaces_an_inherited_version(monkeypatch):
    from woof import rustwx
    monkeypatch.setenv("GPUWM_ENGINE_VERSION", "2.9.0")
    _executing(monkeypatch, "9.8.7")
    assert rustwx.renderer_env()["GPUWM_ENGINE_VERSION"] == "9.8.7"


def test_renderer_env_drops_an_inherited_version_when_its_own_is_unknown(monkeypatch):
    from woof import rustwx
    from woof.provenance import UNKNOWN_VERSION
    monkeypatch.setenv("GPUWM_ENGINE_VERSION", "2.9.0")
    _executing(monkeypatch, UNKNOWN_VERSION)
    assert "GPUWM_ENGINE_VERSION" not in rustwx.renderer_env()


def _recorder(calls, stdout=""):
    def fake_run(cmd, **kwargs):
        calls.append(([str(c) for c in cmd], kwargs))
        return types.SimpleNamespace(returncode=0, stdout=stdout)
    return fake_run


def test_storm_diagnostics_launches_rw_netcdf_with_renderer_env(monkeypatch, tmp_path):
    from woof import netcdf_bridge, rustwx, storm_diagnostics
    monkeypatch.setattr(netcdf_bridge, "find_netcdf_bin", lambda: tmp_path / "rw_netcdf")
    monkeypatch.setattr(rustwx, "renderer_env", lambda: {"GPUWM_ENGINE_VERSION": "9.8.7", "MARK": "1"})
    calls = []
    monkeypatch.setattr(storm_diagnostics.subprocess, "run", _recorder(calls, "storm_diagnostics_v1\n"))
    wrf = tmp_path / "wrfout_d01_2026-10-08_18_00_00"
    wrf.write_bytes(b"")
    listing = tmp_path / "inputs.txt"
    listing.write_text(f"{wrf}\n", encoding="utf-8")
    args = argparse.Namespace(input_list=listing, out=tmp_path / "out", heights="500,1000",
                              gravity=9.81, jobs=2, render=False, label="Storm diagnostics")
    assert storm_diagnostics.main(args) == 0
    work = [kw for cmd, kw in calls if "storm-diagnostics" in cmd]
    assert len(work) == 1
    assert work[0].get("env") == {"GPUWM_ENGINE_VERSION": "9.8.7", "MARK": "1"}


@pytest.mark.parametrize("command", [None, "verify", "verify-nfdrs", "climatology", "compare"])
def test_fire_danger_state_launches_rw_fire_indices_with_renderer_env(monkeypatch, tmp_path, command):
    from woof import fire_danger_state, rustwx
    monkeypatch.setattr(rustwx, "renderer_env", lambda: {"GPUWM_ENGINE_VERSION": "9.8.7", "MARK": "1"})
    monkeypatch.setattr(fire_danger_state, "binary", lambda: tmp_path / "rw_fire_indices")
    calls = []
    monkeypatch.setattr(fire_danger_state.subprocess, "run", _recorder(calls))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"daily": [], "products": []}), encoding="utf-8")
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"receipt": str(receipt), "output": str(tmp_path / "out.nc")}),
                       encoding="utf-8")
    if command is None:
        fire_danger_state.run(request, render=False)
    else:
        monkeypatch.setattr(sys, "argv", ["fire_danger_state", command, str(request)])
        fire_danger_state.main()
        assert calls[0][0][1] == command
    assert len(calls) == 1
    assert calls[0][1].get("env") == {"GPUWM_ENGINE_VERSION": "9.8.7", "MARK": "1"}


def test_no_native_build_reads_the_python_version():
    from woof import bridge_assets
    for crate, paths in bridge_assets.NATIVE_BUILD_INPUTS.items():
        assert "pyproject.toml" not in paths, crate
    build = (WRFBATCH / "build.rs").read_text(encoding="utf-8")
    assert "pyproject" not in build
    assert "GPUWM_ENGINE_VERSION" not in build
    compiled_in = re.compile(r'env!\(\s*"GPUWM_ENGINE_VERSION"\s*\)')
    for path in sorted(WRFBATCH.rglob("*.rs")):
        assert not compiled_in.search(path.read_text(encoding="utf-8")), path


def test_default_label_reads_the_runtime_variable_with_a_bare_fallback():
    contracts = (WRFBATCH / "src" / "cli_contracts.rs").read_text(encoding="utf-8")
    assert 'std::env::var("GPUWM_ENGINE_VERSION")' in contracts
    assert 'String::from("WOOF")' in contracts
    assert '"\\tengine=runtime"' in contracts
    labels = (WRFBATCH / "tests" / "render_labels.rs").read_text(encoding="utf-8")
    assert '.env_remove("GPUWM_ENGINE_VERSION")' in labels
    assert '("unset-public",None,Some("WOOF"))' in labels
